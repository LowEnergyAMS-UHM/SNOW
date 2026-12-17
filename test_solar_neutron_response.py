"""   Tests for solar_neutron_response.     """

import csv
from datetime import datetime, timezone

import matplotlib
import numpy as np
import pytest

matplotlib.use("Agg")

import solar_neutron_response as model


@pytest.fixture(scope="session")
def relative_response():
    return model.load_physics()


@pytest.fixture(autouse=True)
def restore_runtime_settings():
    saved = (
        model.ALPHA,
        model.VERTICAL_DEPTH_GCM2,
        model.USE_CURVED_AIRMASS,
        model.EVENT_TIME,
        model.RESPONSE_MODEL,
        model.E_MIN_MEV,
    )
    yield
    (
        model.ALPHA,
        model.VERTICAL_DEPTH_GCM2,
        model.USE_CURVED_AIRMASS,
        model.EVENT_TIME,
        model.RESPONSE_MODEL,
        model.E_MIN_MEV,
    ) = saved


def use_artamonov(alpha=3.8, map_depth=1000.0):
    model.use_response_model("artamonov")
    model.ALPHA = alpha
    model.VERTICAL_DEPTH_GCM2 = map_depth
    return model.load_physics()


def direct_artamonov_response(depth, angle_deg, alpha=3.8):
    # A direct evaluation of the A1-A3 integral at the exact angle without the angle lookup.
    depths, energy, yields = model.load_artamonov_table(
        model.resolve_file(model.ARTAMONOV_FILE)
    )
    energy_grid = np.logspace(np.log10(300.0), np.log10(10000.0), model.N_ENERGY)
    log_response = [
        np.log10(model.artamonov_response_at_depth(angle_deg, energy_grid, alpha, energy, y))
        for y in yields
    ]
    return 10.0 ** model.interp_log_response_in_depth(depth, depths, log_response)


def test_subsolar_geometry():
    lat, lon = model.subsolar_point(
        datetime(2024, 12, 21, 12, 0, tzinfo=timezone.utc)
    )
    assert lat == pytest.approx(-23.44, abs=0.3)
    assert abs(model.wrap180(lon)) < 5.0

    equinox_lat, _ = model.subsolar_point(
        datetime(2024, 3, 20, 12, 0, tzinfo=timezone.utc)
    )
    assert abs(equinox_lat) < 1.0


def test_subsolar_longitude_moves_west_about_15_degrees_per_hour():
    _, lon0 = model.subsolar_point(
        datetime(2024, 6, 1, 10, 0, tzinfo=timezone.utc)
    )
    _, lon1 = model.subsolar_point(
        datetime(2024, 6, 1, 11, 0, tzinfo=timezone.utc)
    )
    assert model.wrap180(lon1 - lon0) == pytest.approx(-15.0, abs=0.5)


def test_solar_mu_is_one_at_subsolar_point():
    lat, lon = model.subsolar_point(model.EVENT_TIME)
    assert model.solar_mu(lat, lon, lat, lon) == pytest.approx(1.0, abs=1e-12)


def test_neutron_decay_survival():
    energies = np.array([50.0, 100.0, 500.0, 1000.0, 5000.0])
    survival = model.neutron_decay_survival(energies)
    assert np.all((survival > 0.0) & (survival < 1.0))
    assert np.all(np.diff(survival) > 0.0)

    mass, lifetime = 939.56542052, 879.4
    au_m, c_m_s = 1.495978707e11, 2.99792458e8
    gamma = 1.0 + 100.0 / mass
    beta = np.sqrt(1.0 - 1.0 / gamma**2)
    expected = np.exp(-(au_m / (beta * c_m_s)) / (gamma * lifetime))
    assert survival[1] == pytest.approx(expected, abs=1e-12)


def test_response_is_monotone_and_normalized(relative_response):
    mu = np.cos(np.radians(np.linspace(0.0, 85.0, 500)))
    response = relative_response(model.VERTICAL_DEPTH_GCM2, mu)
    assert np.all(np.diff(response) < 0.0)
    assert response[0] == pytest.approx(1.0, abs=1e-12)


def test_shibata_interpolation_reproduces_a_table_node():
    energy, depth, transmission = model.load_shibata_table(
        model.resolve_file(model.SHIBATA_FILE)
    )
    slopes = model.deep_end_slopes(depth, transmission)
    energy_index = np.argmin(np.abs(energy - 300.0))
    depth_index = np.argmin(np.abs(depth - 500.0))
    interpolated = model.interp_shibata_T(
        np.array([energy[energy_index]]),
        depth[depth_index],
        energy,
        depth,
        transmission,
        slopes,
    )[0]
    assert interpolated == pytest.approx(
        transmission[energy_index, depth_index], rel=1e-6
    )


def test_deep_end_attenuation_lengths_are_physically_bounded():
    # Below 300 MeV the attenuation length must be shorter than at 1 GeV.
    # The 300-450 MeV values are about 3% higher so they are excluded here.
    energy, depth, transmission = model.load_shibata_table(
        model.resolve_file(model.SHIBATA_FILE)
    )
    slopes = model.deep_end_slopes(depth, transmission)
    assert np.all(slopes < 0.0)
    length = -1.0 / (slopes * np.log(10.0))
    length_1gev = length[energy == 1000.0][0]
    assert np.all(length[energy < 300.0] < length_1gev)
    assert length[0] == pytest.approx(45.0, abs=2.0)
    assert length_1gev == pytest.approx(108.0, abs=2.0)


def test_artamonov_table_matches_published_nodes():
    depths, energy, yields = model.load_artamonov_table(
        model.resolve_file(model.ARTAMONOV_FILE)
    )
    assert list(depths) == [500.0, 700.0, 1000.0]
    assert yields.shape == (3, 8, 5)
    assert energy[[0, -1]] == pytest.approx([300.0, 10000.0])
    at_500_mev = np.argmin(np.abs(energy - 500.0))
    assert yields[0, at_500_mev, -1] == 0.0104
    assert yields[2, at_500_mev, 0] == 0.000875
    at_1_gev = np.argmin(np.abs(energy - 1000.0))
    assert list(yields[1, at_1_gev]) == [3.01e-2, 2.14e-2, 1.59e-2, 6.03e-3, 2.94e-3]


def test_artamonov_lookup_matches_direct_evaluation():
    relative_response = use_artamonov()
    overhead = direct_artamonov_response(1000.0, 0.0)
    for depth, angle in ((850.0, 37.3), (600.0, 52.71), (1020.0, 22.57)):
        assert relative_response(depth, np.cos(np.radians(angle))) == pytest.approx(
            direct_artamonov_response(depth, angle) / overhead, rel=1e-6
        )
    response = relative_response(1000.0, np.cos(np.radians(model.ARTAMONOV_ANGLES_DEG)))
    np.testing.assert_allclose(
        100.0 * response, [100.0, 74.205, 42.211, 12.801, 5.8374], rtol=5e-4
    )


def test_artamonov_coverage_and_normalization():
    relative_response = use_artamonov()
    mu_60, mu_61 = np.cos(np.radians([60.0, 61.0]))
    assert np.isfinite(relative_response(500.0, mu_60))
    assert np.isfinite(relative_response(1000.0, mu_60))
    assert np.isnan(relative_response(1000.0, mu_61))
    assert np.isfinite(relative_response(model.SEA_LEVEL_DEPTH_GCM2, 1.0))
    assert np.isnan(relative_response(1040.0, 1.0))
    assert np.isnan(relative_response(499.0, 1.0))
    assert relative_response(1000.0, 1.0) == 1.0
    assert relative_response(700.0, 1.0) > 1.0

    subsolar_lat, subsolar_lon = model.subsolar_point(model.EVENT_TIME)
    latitudes = np.full((1, 3), subsolar_lat)
    longitudes = np.array([[subsolar_lon, subsolar_lon + 75.0, subsolar_lon + 180.0]])
    response, _, _ = model.response_map(
        model.EVENT_TIME, model.wrap180(longitudes), latitudes, relative_response
    )
    assert response[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert np.isnan(response[0, 1])
    assert response[0, 2] == 0.0


def test_load_physics_rejects_settings_outside_the_model_range():
    with pytest.raises(ValueError, match="map depth"):
        use_artamonov(map_depth=1100.0)
    model.VERTICAL_DEPTH_GCM2 = 1000.0
    model.E_MIN_MEV = 200.0
    with pytest.raises(ValueError, match="minimum energy"):
        model.load_physics()


def test_curved_airmass_is_default_and_exactly_vertical_at_zenith():
    assert model.USE_CURVED_AIRMASS is True
    assert model.relative_air_mass(1.0) == 1.0
    assert model.slant_depth(1030.0, 1.0) == 1030.0


def test_curved_airmass_is_finite_at_horizon_and_near_secant_at_50_degrees():
    mu_50 = np.cos(np.radians(50.0))
    curved = model.relative_air_mass(mu_50)
    secant = 1.0 / mu_50
    assert abs(curved - secant) / secant < 2e-3

    horizon = model.relative_air_mass(np.cos(np.radians(90.0)))
    assert 30.0 < horizon < 45.0


def test_response_map_is_zero_at_night_and_at_most_one(relative_response):
    subsolar_lat, subsolar_lon = model.subsolar_point(model.EVENT_TIME)
    latitudes = np.array([[subsolar_lat, -subsolar_lat]])
    longitudes = np.array([[subsolar_lon, model.wrap180(subsolar_lon + 180.0)]])
    response, _, _ = model.response_map(
        model.EVENT_TIME,
        longitudes,
        latitudes,
        relative_response,
    )
    assert response[0, 0] == pytest.approx(1.0, abs=1e-12)
    assert response[0, 1] == 0.0
    assert np.all((response >= 0.0) & (response <= 1.0))


def test_standard_atmosphere_depth_decreases_with_altitude():
    sea_level = model.standard_atmosphere_depth(0.0)
    south_pole_altitude = model.standard_atmosphere_depth(2820.0)
    assert sea_level == pytest.approx(1033.23, abs=0.1)
    assert 700.0 < south_pole_altitude < 760.0
    assert south_pole_altitude < sea_level


def test_high_altitude_station_is_more_sensitive_at_equal_solar_angle(
    relative_response,
):
    mu = np.cos(np.radians(40.0))
    sea_depth = model.standard_atmosphere_depth(0.0)
    high_depth = model.standard_atmosphere_depth(2820.0)
    assert relative_response(high_depth, mu) > relative_response(sea_depth, mu)


def test_cli_selects_curved_by_default_and_can_select_secant():
    model.apply_cli_overrides([])
    assert model.USE_CURVED_AIRMASS is True

    args = model.apply_cli_overrides(["--airmass", "secant"])
    assert args.airmass == "secant"
    assert model.USE_CURVED_AIRMASS is False
    assert model.relative_air_mass(0.5) == 2.0


def test_cli_overrides_alpha_depth_and_time():
    model.apply_cli_overrides(
        [
            "--alpha", "3.0",
            "--map-depth", "600",
            "--time", "2005-09-07 17:40",
        ]
    )
    assert model.ALPHA == 3.0
    assert model.VERTICAL_DEPTH_GCM2 == 600.0
    assert model.EVENT_TIME == datetime(2005, 9, 7, 17, 40, tzinfo=timezone.utc)

    model.apply_cli_overrides(["--response-model", "artamonov"])
    assert (model.RESPONSE_MODEL, model.E_MIN_MEV, model.VERTICAL_DEPTH_GCM2) == ("artamonov", 300.0, 1000.0)
    model.apply_cli_overrides(["--response-model", "artamonov", "--energy-min-mev", "500", "--map-depth", "700"])
    assert (model.E_MIN_MEV, model.VERTICAL_DEPTH_GCM2) == (500.0, 700.0)
    model.apply_cli_overrides([])
    assert (model.RESPONSE_MODEL, model.E_MIN_MEV, model.VERTICAL_DEPTH_GCM2) == ("shibata", 50.0, 1030.0)


def test_event_run_tag_contains_readable_utc_date_time_and_alpha():
    event_time = datetime(2003, 10, 28, 9, 51, tzinfo=timezone.utc)
    assert model.event_run_tag(event_time, 3.8) == (
        "2003-10-28_0951UTC_alpha3.8"
    )
    model.use_response_model("artamonov")
    assert model.event_run_tag(event_time, 3.8) == (
        "2003-10-28_0951UTC_alpha3.8_artamonov_E300MeV_X1000"
    )


def test_station_csv_has_response_and_reference_fields(
    tmp_path, relative_response
):
    records = model.calculate_station_responses(model.EVENT_TIME, relative_response)
    out_csv = tmp_path / "stations.csv"
    model.write_station_csv(out_csv, records)

    with out_csv.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert model.STATION_RESPONSE_FIELD in reader.fieldnames
    assert "reference_depth_gcm2" in reader.fieldnames
    assert len(rows) == len(model.STATIONS)
    south_pole = next(row for row in rows if row["abbrev"] == "SOPO")
    assert float(south_pole["lat_deg"]) == -90.0
    assert {row["coverage"] for row in rows} == {"evaluated", "night"}
    assert all(row["response_model"] == "shibata" for row in rows)
    assert all(float(row["energy_min_mev"]) == model.E_MIN_MEV for row in rows)


@pytest.mark.parametrize("event_index, n_evaluated", [(2, 1), (3, 0)])
def test_artamonov_outputs_with_one_or_no_evaluated_station(
    tmp_path, event_index, n_evaluated
):
    event = model.HISTORICAL_SOLAR_NEUTRON_EVENTS[event_index]
    relative_response = use_artamonov(alpha=event["alpha"])
    model.EVENT_TIME = event["time"]
    records = model.calculate_station_responses(event["time"], relative_response)
    assert sum(row["coverage"] == "evaluated" for row in records) == n_evaluated
    assert any(row["coverage"] == "outside_coverage" for row in records)

    out_csv = tmp_path / "stations.csv"
    model.write_station_csv(out_csv, records)
    with out_csv.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        blank = row[model.STATION_RESPONSE_FIELD] == ""
        assert blank == (row["coverage"] == "outside_coverage")
        assert row["response_model"] == "artamonov"

    ordered = model.plot_station_responses(records, tmp_path / "chart.png")
    assert [row["coverage"] for row in ordered[:n_evaluated]] == ["evaluated"] * n_evaluated
    assert ordered[-1]["coverage"] == "outside_coverage"
    assert model.plot_station_response_map(
        records, tmp_path / "map.png", dt_utc=event["time"]
    ) == n_evaluated
    assert (tmp_path / "chart.png").stat().st_size > 0
    assert (tmp_path / "map.png").stat().st_size > 0


def test_station_response_plot_is_sorted_and_written(tmp_path, relative_response):
    records = model.calculate_station_responses(model.EVENT_TIME, relative_response)
    out_png = tmp_path / "station-response.png"
    ordered = model.plot_station_responses(records, out_png)

    values = [row[model.STATION_RESPONSE_FIELD] for row in ordered]
    assert values == sorted(values, reverse=True)
    assert out_png.exists()
    assert out_png.stat().st_size > 0


def test_station_response_map_is_written(tmp_path, relative_response):
    records = model.calculate_station_responses(model.EVENT_TIME, relative_response)
    out_png = tmp_path / "station-response-map.png"
    positive_count = model.plot_station_response_map(
        records, out_png, dt_utc=model.EVENT_TIME
    )

    assert positive_count == sum(
        row[model.STATION_RESPONSE_FIELD] > 0.0 for row in records
    )
    assert out_png.exists()
    assert out_png.stat().st_size > 0
