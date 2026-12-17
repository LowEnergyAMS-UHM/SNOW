"""
Angular-response benchmark in comparison with Artamonov et al. (2016), JGR 121, 117,
doi:10.1002/2015JA021993, Appendix A, Tables A1-A3 (1000, 700 and 500 g/cm^2).

Both models use J(E) being directly proportional to E^(-alpha), with P_surv(E) over the energy range of 0.3-10 GeV and are normalized to their own overhead response.
Shibata + NM64: R(theta) = Integral of ( J(E) P_surv T(E, X(theta)) S(E) dE ).
Reference: R(theta) = Integral of ( J(E) P_surv Y_theta(E) dE ), where Y_theta is the tabulated 6NM64 yield.

"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
from scipy.stats import spearmanr

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
import solar_neutron_response as model  # noqa: E402  (also sets the plot style)

OUT = Path(__file__).resolve().parent / "angular_benchmark_output"
OUT.mkdir(exist_ok=True)

C_MODEL, C_REF = "#2a78d6", "#eb6834"
LABEL_MODEL, LABEL_REF = "Shibata + NM64", "Artamonov et al. (2016)"


def plain_number(y, _pos):
    return f"{y:g}"


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}")
    plt.close(fig)


# Table A1: 6NM64 yield (counts m^2) per unit solar neutron flux at 1 AU, for a depth of 1000 g/cm^2.
ANGLES_DEG = model.ARTAMONOV_ANGLES_DEG
art_depths, table_energy_mev, art_yields = model.load_artamonov_table(model.resolve_file(model.ARTAMONOV_FILE))
table_yield = art_yields[art_depths == 1000.0][0]
np.savetxt(OUT / "artamonov2016_tableA1_1000gcm2.csv", np.column_stack([table_energy_mev / 1000.0, table_yield]),
           delimiter=",", header="E_GeV,Y0,Y15,Y30,Y45,Y60", comments="", fmt="%.6g")


# Here, we calculate the responses at the tabulated angles.

DEPTH_GCM2 = 1000.0
ALPHA = 3.8
# Shibata (1994), Fig. 5 was digitized up to this depth.
# Beyond it, the transmission is extrapolated using a linear fit in log space.
SHIBATA_DIGITIZED_MAX_GCM2 = 1100.0
energy_mev = np.geomspace(table_energy_mev[0], table_energy_mev[-1], 700)

nm_energy, nm_yield = model.load_nm64_yield(model.resolve_file(model.NM64_FILE))
atm_energy, depths, transmission = model.load_shibata_table(model.resolve_file(model.SHIBATA_FILE))
slopes = model.deep_end_slopes(depths, transmission)
model.USE_CURVED_AIRMASS = True


def slant(angle_deg):
    return float(model.slant_depth(DEPTH_GCM2, np.cos(np.deg2rad(angle_deg))))


def model_response(angle_deg):
    return model.response_at_depth(slant(angle_deg), energy_mev, ALPHA, nm_energy, nm_yield,
                                   atm_energy, depths, transmission, slopes, include_decay=True)


R_model = np.array([model_response(a) for a in ANGLES_DEG])
R_ref = np.array([model.artamonov_response_at_depth(a, energy_mev, ALPHA, table_energy_mev, table_yield)
                  for a in ANGLES_DEG])
pct_model = 100.0 * R_model / R_model[0]
pct_ref = 100.0 * R_ref / R_ref[0]

np.testing.assert_allclose(pct_model, [100, 72.21, 24.13, 2.273, 0.01123], rtol=5e-4)
np.testing.assert_allclose(pct_ref, [100, 74.20, 42.21, 12.80, 5.837], rtol=5e-4)

results = pd.DataFrame({
    "zenith_deg": ANGLES_DEG,
    "slant_depth_gcm2": [slant(a) for a in ANGLES_DEG],
    "transmission_extrapolated": [slant(a) > SHIBATA_DIGITIZED_MAX_GCM2 for a in ANGLES_DEG],
    "shibata_pct_of_overhead": pct_model,
    "artamonov2016_pct_of_overhead": pct_ref,
    "ratio_artamonov_to_shibata": pct_ref / pct_model,
})
results.to_csv(OUT / "angular_benchmark_results.csv", index=False, float_format="%.6g")


# Figure 1: Response integrated over the neutron spectrum as a function of zenith angle.
# The shaded region marks depths beyond the Shibata data.

dense_deg = np.arange(0.0, 60.0 + 0.25, 0.5)
pct_model_dense = 100.0 * np.array([model_response(a) for a in dense_deg]) / R_model[0]
# We find the angle where the slant depth exceeds the digitized range, first with a coarse grid and then with a finer one.
z_table_edge = dense_deg[np.argmax([slant(a) > SHIBATA_DIGITIZED_MAX_GCM2 for a in dense_deg])]
z_fine = np.linspace(z_table_edge - 0.5, z_table_edge, 501)
z_table_edge = z_fine[np.argmax([slant(a) > SHIBATA_DIGITIZED_MAX_GCM2 for a in z_fine])]
print(f"Slant depth exceeds {SHIBATA_DIGITIZED_MAX_GCM2:.0f} g/cm^2 beyond z = {z_table_edge:.2f} deg")

fig, ax = plt.subplots(figsize=(4.6, 3.7))
ax.axvspan(z_table_edge, 62, color="0.92", lw=0, zorder=0)
ax.axhline(1.0, color="0.45", lw=1.0, ls=":", zorder=1)

ax.plot(dense_deg, pct_model_dense, color=C_MODEL, ls="-", zorder=3)
ax.plot(ANGLES_DEG, pct_model, ls="none", marker="o", color=C_MODEL, mec="k", zorder=4)
ax.plot(ANGLES_DEG, pct_ref, ls="--", lw=1.6, marker="s", color=C_REF, mec="k", zorder=4)

ax.plot([], [], color=C_MODEL, ls="-", marker="o", mec="k", label=LABEL_MODEL)
ax.plot([], [], color=C_REF, ls="--", lw=1.6, marker="s", mec="k", label=LABEL_REF)
ax.legend(loc="lower left", handlelength=2.6)

ax.set_yscale("log")
ax.set_xlim(-2, 62)
ax.set_ylim(5e-3, 200)
ax.xaxis.set_major_locator(FixedLocator(ANGLES_DEG))
ax.xaxis.set_minor_locator(FixedLocator(np.arange(0, 61, 5)))
ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
ax.yaxis.set_major_formatter(FuncFormatter(plain_number))
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
ax.yaxis.set_minor_formatter(NullFormatter())
ax.set_xlabel(r"Solar zenith angle ($^\circ$)")
ax.set_ylabel("Response relative to overhead (%)")
save(fig, "fig_angular_response_benchmark")


# Figure 2: Angular attenuation at each energy. Shibata + NM64 compares T(E, X(theta)) / T(E, X_0), while the reference uses Y_theta / Y_0.
# And also, the spectrum, neutron survival probability and NM64 yield cancel in the ratios.

T_vertical = model.interp_shibata_T(energy_mev, DEPTH_GCM2, atm_energy, depths, transmission, slopes)
energy_gev = energy_mev / 1000.0

fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharex=True, sharey=True)
for ax, column, letter in zip(axes.flat, range(1, 5), "abcd"):
    angle = ANGLES_DEG[column]
    T_slant = model.interp_shibata_T(energy_mev, slant(angle), atm_energy, depths, transmission, slopes)
    ax.plot(energy_gev, T_slant / T_vertical, color=C_MODEL, ls="-", label=LABEL_MODEL)
    ax.plot(table_energy_mev / 1000.0, table_yield[:, column] / table_yield[:, 0], ls="--", lw=1.6, marker="s",
            color=C_REF, mec="k", label=LABEL_REF)
    ax.text(0.05, 0.05, rf"({letter}) $\theta = {angle:g}^\circ$", transform=ax.transAxes, va="bottom")

ax = axes[0, 0]
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.25, 12)
ax.set_ylim(1e-5, 3)
ax.xaxis.set_major_formatter(FuncFormatter(plain_number))
ax.xaxis.set_minor_formatter(NullFormatter())
ax.yaxis.set_major_locator(LogLocator(base=10, numticks=10))
ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
ax.yaxis.set_minor_formatter(NullFormatter())
axes[0, 0].legend(loc="center right", handlelength=2.6)

fig.supxlabel("Neutron kinetic energy (GeV)", fontsize=12, y=0.03)
fig.supylabel(r"Yield relative to overhead, $Y_\theta / Y_0$", fontsize=12, x=0.02)
fig.subplots_adjust(hspace=0.06, wspace=0.06)
save(fig, "fig_angular_response_vs_energy")


# We compare station rankings for the historical events considering stations within 60 degrees of the subsolar point.
# Both models are evaluated as in the response maps at the actual station depths and over 0.3-10 GeV.
# Below 1000 g/cm^2, the Artamonov response continues the 700-1000 g/cm^2 trend down to sea level.

def relative_response_for(response_model, alpha, e_min_mev=table_energy_mev[0]):
    model.use_response_model(response_model)
    model.E_MIN_MEV, model.VERTICAL_DEPTH_GCM2, model.ALPHA = e_min_mev, DEPTH_GCM2, alpha
    return model.load_physics()


def station_responses(event_time, shibata, reference):
    # Responses of both models at the stations within 60 degrees of the subsolar point at their altitude derived depths.
    subsolar = model.subsolar_point(event_time)
    names, zeniths, r_model, r_ref = [], [], [], []
    for _name, abbrev, lat, lon, _size, alt_m in model.STATIONS:
        mu = float(model.solar_mu(lat, lon, *subsolar))
        zenith = float(np.degrees(np.arccos(mu)))
        if zenith > ANGLES_DEG[-1]:
            continue
        depth = model.standard_atmosphere_depth(alt_m)
        names.append(abbrev)
        zeniths.append(zenith)
        r_model.append(float(shibata(depth, mu)))
        r_ref.append(float(reference(depth, mu)))
    return names, zeniths, np.array(r_model), np.array(r_ref)


rows, station_rows = [], []
for event in model.HISTORICAL_SOLAR_NEUTRON_EVENTS:
    alpha = event["alpha"]
    shibata, reference = relative_response_for("shibata", alpha), relative_response_for("artamonov", alpha)
    names, zeniths, r_model, r_ref = station_responses(event["time"], shibata, reference)
    order_model = [names[i] for i in np.argsort(-r_model)]
    order_ref = [names[i] for i in np.argsort(-r_ref)]
    rankable = len(names) >= 2
    rows.append({
        "event": f"{event['time']:%Y-%m-%d}",
        "alpha": alpha,
        "n_stations_within_60deg": len(names),
        "top3_shibata": " ".join(order_model[:3]),
        "top3_artamonov": " ".join(order_ref[:3]),
        "same_best": order_model[:1] == order_ref[:1] if rankable else np.nan,
        "same_top3": order_model[:3] == order_ref[:3] if rankable else np.nan,
        "spearman": spearmanr(r_model, r_ref)[0] if len(names) >= 3 else np.nan,
        "runner_up_ratio_shibata": np.sort(r_model)[-2] / r_model.max() if rankable else np.nan,
        "runner_up_ratio_artamonov": np.sort(r_ref)[-2] / r_ref.max() if rankable else np.nan,
    })
    if rankable:
        for abbrev, zenith, a, b in zip(names, zeniths, r_model, r_ref):
            station_rows.append({
                "event": f"{event['time']:%Y-%m-%d}", "alpha": alpha, "station": abbrev, "zenith_deg": zenith,
                "shibata_rel_best": a / r_model.max(), "artamonov_rel_best": b / r_ref.max(),
            })

ranking = pd.DataFrame(rows)
ranking.to_csv(OUT / "historical_event_station_ranking.csv", index=False, float_format="%.4g")
stations = pd.DataFrame(station_rows)
stations.to_csv(OUT / "historical_event_station_responses.csv", index=False, float_format="%.4g")
ranked = ranking[ranking["n_stations_within_60deg"] >= 2]
n_events, n_same_best, n_same_top3 = len(ranked), int(ranked["same_best"].sum()), int(ranked["same_top3"].sum())
print(f"{n_same_best}/{n_events} same best station, {n_same_top3}/{n_events} same top three")


# Figure 3: Station responses relative to the highest response station.
# Each panel shows one event, with stations ordered by the Shibata + NM64 ranking.

events = list(stations.groupby("event", sort=False))
n_cols = 2
n_rows = -(-len(events) // n_cols)
# Keeping the station spacing consistent across panels by sizing each row according to the panel with the most stations.
slots = [max(len(g) for _, g in events[r * n_cols:(r + 1) * n_cols]) for r in range(n_rows)]

fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.2, 5.2), sharex=True,
                         gridspec_kw={"height_ratios": slots, "hspace": 0.42, "wspace": 0.42})
for k, (ax, (event, group)) in enumerate(zip(axes.flat, events)):
    group = group.sort_values("shibata_rel_best", ascending=False)
    y = np.arange(1, len(group) + 1)
    ax.hlines(y, group["shibata_rel_best"], group["artamonov_rel_best"], color="0.55", lw=1.1, zorder=2)
    ax.plot(group["artamonov_rel_best"], y, ls="none", marker="s", ms=6.5, color=C_REF, mec="k", mew=0.9, zorder=3)
    ax.plot(group["shibata_rel_best"], y, ls="none", marker="o", ms=4.8, color=C_MODEL, mec="k", mew=0.9, zorder=4)
    ax.set_yticks(y, [f"{s}  {z:.0f}$^\\circ$" for s, z in zip(group["station"], group["zenith_deg"])], fontsize=9.5)
    ax.set_ylim(slots[k // n_cols] + 0.6, 0.4)
    ax.tick_params(axis="y", which="both", left=False, right=False)
    date = pd.Timestamp(event)
    ax.set_title(f"({'abcdefgh'[k]}) {date:%Y %b} {date.day},  $\\alpha$ = {group['alpha'].iloc[0]:.1f}",
                 loc="left", fontsize=10.5, pad=4)
    ax.grid(axis="x", which="major", color="0.88", lw=0.8)
    ax.set_axisbelow(True)
for ax in axes.flat[len(events):]:
    ax.set_visible(False)

ax = axes.flat[0]
ax.set_xscale("log")
ax.set_xlim(1e-4, 1.6)
ax.xaxis.set_major_locator(LogLocator(base=10, numticks=10))
ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10), numticks=100))
ax.xaxis.set_minor_formatter(NullFormatter())
fig.subplots_adjust(top=0.9, bottom=0.1)
fig.supxlabel("Response relative to best-placed station", fontsize=12, y=0.025)

handles = [
    plt.Line2D([], [], ls="none", marker="o", ms=4.8, color=C_MODEL, mec="k", mew=0.9, label=LABEL_MODEL),
    plt.Line2D([], [], ls="none", marker="s", ms=6.5, color=C_REF, mec="k", mew=0.9, label=LABEL_REF),
]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2,
           handletextpad=0.3, columnspacing=1.5)
save(fig, "fig_station_ranking_historical_events")


# We repeat the station ranking for assumed spectral indices of 3, 4 and 5, with every other setting as above,
# and compare the best station of each model with its best station at the reported index of each event.

robustness_rows = []
for assumed_alpha in (3.0, 4.0, 5.0):
    shibata, reference = relative_response_for("shibata", assumed_alpha), relative_response_for("artamonov", assumed_alpha)
    for event, row in zip(model.HISTORICAL_SOLAR_NEUTRON_EVENTS, rows):
        if row["n_stations_within_60deg"] < 2:
            continue
        names, _zeniths, r_model, r_ref = station_responses(event["time"], shibata, reference)
        best_model, best_ref = names[np.argmax(r_model)], names[np.argmax(r_ref)]
        reported_best_model, reported_best_ref = row["top3_shibata"].split()[0], row["top3_artamonov"].split()[0]
        robustness_rows.append({
            "event_time_utc": f"{event['time']:%Y-%m-%d %H:%M}",
            "reported_alpha": event["alpha"],
            "assumed_alpha": assumed_alpha,
            "n_stations_within_60deg": len(names),
            "best_shibata_reported_alpha": reported_best_model,
            "best_artamonov_reported_alpha": reported_best_ref,
            "best_shibata_assumed_alpha": best_model,
            "best_artamonov_assumed_alpha": best_ref,
            "same_best": best_model == best_ref,
            "shibata_best_preserved": best_model == reported_best_model,
            "artamonov_best_preserved": best_ref == reported_best_ref,
        })

robustness = pd.DataFrame(robustness_rows)
robustness.to_csv(OUT / "historical_event_alpha_robustness.csv", index=False, float_format="%.4g")
for assumed_alpha, group in robustness.groupby("assumed_alpha"):
    n = len(group)
    print(f"alpha = {assumed_alpha:g}: {group['same_best'].sum()}/{n} same best station, best station at the reported "
          f"alpha kept in {group['shibata_best_preserved'].sum()}/{n} (Shibata) and "
          f"{group['artamonov_best_preserved'].sum()}/{n} (Artamonov)")


# Model comparisons for a range of spectral indices, at nearly equal slant depths, and for the event of 24 May 1990.
# Responses are relative to each model's overhead response at DEPTH_GCM2.

def relative(response, depth, angle_deg):
    return float(response(depth, np.cos(np.deg2rad(angle_deg))))


# The Artamonov depth attenuation length between 700 and 1000 g/cm^2, 300 / ln(R(700) / R(1000)) is taken over the tabulated angles.
alpha_rows = []
for alpha in (2.0, 2.7, 3.8, 4.9, 7.0):
    shibata, reference = relative_response_for("shibata", alpha), relative_response_for("artamonov", alpha)
    shibata_full_band = relative_response_for("shibata", alpha, model.MODEL_DEFAULTS["shibata"][0])
    depth_attenuation = [300.0 / np.log(relative(reference, 700.0, a) / relative(reference, 1000.0, a)) for a in ANGLES_DEG]
    alpha_rows.append({
        "alpha": alpha,
        "shibata_pct_30deg": 100.0 * relative(shibata, DEPTH_GCM2, 30.0),
        "shibata_pct_60deg": 100.0 * relative(shibata, DEPTH_GCM2, 60.0),
        "artamonov2016_pct_30deg": 100.0 * relative(reference, DEPTH_GCM2, 30.0),
        "artamonov2016_pct_60deg": 100.0 * relative(reference, DEPTH_GCM2, 60.0),
        "artamonov2016_depth_attenuation_min_gcm2": min(depth_attenuation),
        "artamonov2016_depth_attenuation_max_gcm2": max(depth_attenuation),
        "shibata_50MeV_pct_30deg": 100.0 * relative(shibata_full_band, DEPTH_GCM2, 30.0),
        "shibata_50MeV_pct_60deg": 100.0 * relative(shibata_full_band, DEPTH_GCM2, 60.0),
    })
pd.DataFrame(alpha_rows).to_csv(OUT / "response_vs_alpha.csv", index=False, float_format="%.4g")

# If the response depended on slant depth alone, these depth and angle pairs would give nearly equal responses.
shibata, reference = relative_response_for("shibata", ALPHA), relative_response_for("artamonov", ALPHA)
pd.DataFrame([
    {"vertical_depth_gcm2": depth, "zenith_deg": angle,
     "slant_depth_gcm2": float(model.slant_depth(depth, np.cos(np.deg2rad(angle)))),
     "shibata_rel_overhead": relative(shibata, depth, angle),
     "artamonov2016_rel_overhead": relative(reference, depth, angle)}
    for depth, angle in ((1000.0, 0.0), (700.0, 45.0), (500.0, 60.0))
]).to_csv(OUT / "equal_slant_depth_comparison.csv", index=False, float_format="%.4g")

# 24 May 1990 (alpha = 2.9): vertical depths [g/cm^2] and solar zenith angles [deg] of the neutron monitors within 60 degrees
# listed by Artamonov et al. (2016), Sect. 2.4, with responses relative to Mexico.
MAY_1990_STATIONS = {
    "Mexico": (790.0, 32.5), "Climax": (680.0, 30.2), "Calgary": (895.0, 34.2), "Inuvik": (1023.0, 47.8),
    "Deep River": (1020.0, 52.1), "Newark": (1030.0, 52.7), "Mt. Washington": (820.0, 56.3), "Durham": (1029.0, 56.6),
}
shibata, reference = relative_response_for("shibata", 2.9), relative_response_for("artamonov", 2.9)
mexico = MAY_1990_STATIONS["Mexico"]
may_1990 = pd.DataFrame([
    {"station": name, "vertical_depth_gcm2": depth, "zenith_deg": angle,
     "shibata_rel_mexico": relative(shibata, depth, angle) / relative(shibata, *mexico),
     "artamonov2016_rel_mexico": relative(reference, depth, angle) / relative(reference, *mexico)}
    for name, (depth, angle) in MAY_1990_STATIONS.items()
])
may_1990["ratio_artamonov_to_shibata"] = may_1990["artamonov2016_rel_mexico"] / may_1990["shibata_rel_mexico"]
may_1990.to_csv(OUT / "may1990_station_comparison.csv", index=False, float_format="%.4g")

