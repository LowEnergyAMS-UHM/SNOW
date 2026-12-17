# SNOW: Solar Neutron Observability Worldmap

SNOW (Solar Neutron Observability Worldmap) computes the
expected neutron monitor (NM64) response to a solar neutron event over the
sunlit hemisphere, for a given event time and power-law spectral index. Two
response models are available.

## Response models

### Shibata + NM64 (default)

For incident kinetic energy E and slant atmospheric depth X,

    R(X) = \int J(E) P_surv(E) T(E, X) S(E) dE,    J(E) \propto E^{-\alpha}

where `P_surv` is the neutron beta-decay survival over 1 AU, `T` is the
atmospheric transmission of [Shibata (1994)](https://doi.org/10.1029/93JA03175), digitized in
`shibata_attenuation.txt`, and `S` is the NM64 yield of [Clem and Dorman (2000)](https://doi.org/10.1023/A:1026508915269),
in `nm64_efficiency.txt`. Because R depends only on X, we tabulate it once and every later calculation is a lookup.
For slant depths we use the [Kasten and Young (1989)](https://doi.org/10.1364/AO.28.004735) curved atmosphere air mass.

### Artamonov et al. (2016)

With `--response-model artamonov`, for solar zenith angle θ and vertical
depth X0,

    R(θ, X0) = \int J(E) P_surv(E) Y(E, θ, X0) dE

where `Y` is the 6NM64 yield of
[Artamonov et al. (2016)](https://doi.org/10.1002/2015JA021993), Tables A1-A3,
in `artamonov2016_yield.txt`. It comes from full cascade simulations and
includes atmospheric transport and detector registration, as such neither T nor S
enters this model. The tables give it at X0 = 500, 700 and 1000 g cm^-2 and
θ = 0, 15, 30, 45 and 60 degrees. We interpolate log Y linearly in θ and in
log E, integrate over E, and interpolate log R linearly in X0.

### Both models

Each model's responses are relative to its own response to an overhead source
at the reference vertical depth. We take each station's vertical depth from its altitude through the
ICAO standard atmosphere.

| | Shibata + NM64 | Artamonov |
|---|---|---|
| Default energy band | 50-10000 MeV | 300-10000 MeV |
| Default reference depth | 1030 g cm^-2 | 1000 g cm^-2 |
| Solar zenith angle | up to the horizon | 0-60 degrees |
| Station vertical depth | any | 500 g cm^-2 down to sea level (1033.2 g cm^-2) |

The Artamonov band starts at 300 MeV which is the lowest energy in all three tables.
Tables A2 and A3 also list 50 and 100 MeV which we do not use.

## Files

| File | Content |
|------|---------|
| `solar_neutron_response.py` | Models, maps, station tables and animation |
| `generate_historical_events.py` | Outputs for the ten historical events |
| `test_solar_neutron_response.py` | pytest checks of geometry, physics and outputs |
| `shibata_attenuation.txt` | Atmospheric transmission table T(E, X) |
| `nm64_efficiency.txt` | NM64 yield S(E) |
| `artamonov2016_yield.txt` | 6NM64 yield Y(E, θ, X0) of Artamonov et al. (2016) |
| `analysis/angular_benchmark_artamonov2016.py` | Angular-response benchmark against Artamonov et al. (2016) |
| `analysis/spectral_index_dependence.py` | Dependence of the response on the spectral index |

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

We made the manuscript figures with the pinned versions, which reproduce them
exactly. Newer matplotlib releases can give the same results with slightly
different figure margins.
Cartopy downloads the Natural Earth coastlines on first use.

## Usage examples

```bash
python solar_neutron_response.py               # default event: maps, station CSV/plots, GIF
python solar_neutron_response.py --alpha 3.5 --map-depth 600 --time "2005-09-07 17:40" --airmass secant
python solar_neutron_response.py --time "2005-09-07 17:17" --alpha 3.8 --response-model artamonov
python solar_neutron_response.py --time "2005-09-07 17:17" --alpha 3.8 --response-model shibata --energy-min-mev 300 --map-depth 1000
python generate_historical_events.py           # -> historical_solar_neutron_events_v3/
python generate_historical_events.py --response-model artamonov
python -m pytest -q test_solar_neutron_response.py
python analysis/angular_benchmark_artamonov2016.py # -> analysis/angular_benchmark_output/
python analysis/spectral_index_dependence.py       # -> analysis/spectral_index_output/
```

`solar_neutron_response.py` options:

| Option | Default | Meaning |
|---|---|---|
| `--time "YYYY-MM-DD HH:MM"` | 2005-09-07 17:40 | UTC event time |
| `--alpha` | 4.0 | Spectral index, dN/dE ~ E^-alpha |
| `--response-model` | `shibata` | `shibata` or `artamonov` |
| `--energy-min-mev` | 50 (shibata), 300 (artamonov) | Lowest primary energy in MeV; the upper limit is 10000 MeV |
| `--map-depth` | 1030 (shibata), 1000 (artamonov) | Vertical depth of the map and the overhead reference, in g cm^-2 |
| `--airmass` | `curved` | `curved` or `secant`; used only by the Shibata model |

`solar_neutron_response.py` writes the linear and log response maps, the
station CSV, the station bar chart, the station map and the 24-hour GIF for one
event. `generate_historical_events.py` writes the same static outputs, without
the GIF, for all ten historical events, each with its own time and alpha, and a
manifest CSV. Its only option is `--response-model`.

The fourth command runs the default model with the Artamonov energy band and
reference depth, so its station values can be compared directly with the third.
`--energy-min-mev` and `--map-depth` default to the selected model's values. A
value outside the model's range stops the run with an error.

Output names contain the version, UTC event time and spectral index, e.g.
`neutrons_geo_physical_v3_2005-09-07_1717UTC_alpha3.8.png`. Any other model,
energy band or reference depth is added to the name, e.g.
`..._alpha3.8_artamonov_E300MeV_X1000.png`, and the historical outputs then go
to `historical_solar_neutron_events_v3_artamonov_E300MeV_X1000/`.
Every static figure is saved as PNG and PDF.

In the station CSV, `coverage` is `evaluated`, `night` (response 0) or
`outside_coverage` (blank response). The last occurs only in the Artamonov
model, for sunlit stations beyond 60 degrees. The CSV also records the response
model and energy band. On the maps, daylight outside the model coverage is
light blue. In the animation, night has its own dark grey.

Station labels are the NMDB station codes (https://www.nmdb.eu).

## Manuscript figures

| Figure | File | Script |
|--------|------|--------|
| 2a | `neutron_physical_visibility_v3_2005-09-07_1717UTC_alpha3.8` | `generate_historical_events.py` |
| 2b | `neutrons_geo_physical_v3_2005-09-07_1717UTC_alpha3.8` | `generate_historical_events.py` |
| 3a | `station_response_map_v3_2005-09-07_1717UTC_alpha3.8` | `generate_historical_events.py` |
| 3b | `station_response_v3_2005-09-07_1717UTC_alpha3.8` | `generate_historical_events.py` |
| 4 | `fig_angular_response_benchmark` | `analysis/angular_benchmark_artamonov2016.py` |
| 5a | `neutrons_geo_physical_v3_2005-09-07_1717UTC_alpha3.8_artamonov_E300MeV_X1000` | `generate_historical_events.py --response-model artamonov` |
| 5b | `station_response_v3_2005-09-07_1717UTC_alpha3.8_artamonov_E300MeV_X1000` | `generate_historical_events.py --response-model artamonov` |
| 6a | `02_response_vs_zenith` | `analysis/spectral_index_dependence.py` |
| 6b | `04_visibility_edge_vs_alpha` | `analysis/spectral_index_dependence.py` |

## Historical ground-based solar-neutron events

For each detection we use the reported UTC flare or event time and the
magnitude of its fitted power-law index, taken from [Watanabe (2005)](https://www.icrr.u-tokyo.ac.jp/can/icrc2005/Proceedings/Vol-11/11037-jap-watanabe-K-abs3-sh11-oral.pdf) and [Sako et al. (2006)](https://doi.org/10.1086/509145), and tabulated in [Lario et al. (2012)](https://doi.org/10.1029/2011SW000732)


| UTC event time | alpha | Flare | Reported detector |
|---|---:|---:|---|
| 1982-06-03 11:43 | 4.0 | X8.0 | Jungfraujoch |
| 1990-05-24 20:48 | 2.9 | X9.3 | Climax |
| 1991-03-22 22:44 | 2.7 | X9.4 | Haleakala |
| 1991-06-04 03:37 | 4.9 | X12.0 | Norikura |
| 2000-11-24 14:51 | 4.2 | X2.3 | Chacaltaya |
| 2001-08-25 16:23 | 3.1 | X5.3 | Chacaltaya |
| 2003-10-28 09:51 | 3.8 | X17.4 | Tsumeb |
| 2003-11-02 17:03 | 7.0 | X8.3 | Chacaltaya |
| 2003-11-04 19:29 | 3.9 | X28.0 | Haleakala / Mexico |
| 2005-09-07 17:17 | 3.8 | X17.0 | Chacaltaya / Mexico City / Sierra Negra |

## Model limitations

- We evaluate the NM64 yield at the incident neutron energy and do not follow spectrum changes through the atmosphere.
- For oblique incidence we apply the vertical Shibata transmission at the slant
  depth. We digitized Shibata's Fig. 5 only down to 1100 g cm^-2; the
  1200-1400 g cm^-2 columns and anything deeper are our log-linear
  extrapolations (`X_slant_gcm2` > 1100 in the station CSV).
- The Artamonov tables stop at 60 degrees and we do not extrapolate them in angle. Within 60 degrees the Artamonov response does not fall to 1% of overhead (at 1000 g cm^-2 it is still 3.4-8.5% at 60 degrees for alpha = 2.7-7), so maps show no 1% contour.
- Below the deepest Artamonov table (1000 g cm^-2) we continue the 700-1000 g cm^-2 trend of log R down to sea level. These stations have `X0_gcm2` > 1000 in the station CSV.
- We derive station depths from altitude alone. Real mean station pressure can differ by a few percent, and by more at cold polar sites.

## Credit

A. Dass & B. De, Space Particle Group, University of Hawaiʻi at Mānoa. Questions and improvements can be emailed to dassabhi@hawaii.edu
