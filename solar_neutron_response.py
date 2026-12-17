"""
Expected NM64 response to a solar neutron event over the sunlit hemisphere.

R(X) = Integral of ( J(E) P_surv(E) T(E,X) S(E) dE ), where J(E) is the source spectrum, which is directly proportional E^(-alpha).
Also, P_surv(E) accounts for neutron decay during its journey from the Sun to Earth,
T(E,X) is the atmospheric transmission from Shibata (1994) at slant depth X, and
S(E) is the NM64 yield from Clem & Dorman (2000).
As the response depends only on X, it can be calculated once and stored as a lookup table for use in all the maps.

With RESPONSE_MODEL = "artamonov", T(E,X) S(E) is replaced by the 6NM64 yield Y(E, theta, X0) of Artamonov et al. (2016),
tabulated in solar zenith angle theta and vertical depth X0. Its lookup covers theta <= 60 degrees and
X0 = 500 g/cm^2 down to sea level; outside this range the response is undefined.

"""

import argparse
import calendar
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patheffects as patheffects
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, NullFormatter

import cartopy.crs as ccrs
import cartopy.feature as cfeature
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter


plt.rcParams.update({
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.labelsize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 10,
    "legend.frameon": False,
    "axes.linewidth": 1.5,
    "lines.linewidth": 2.0,
    "lines.markersize": 7,
    "lines.markeredgewidth": 1.4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.size": 6,
    "ytick.major.size": 6,
    "xtick.minor.size": 3.5,
    "ytick.minor.size": 3.5,
    "xtick.major.width": 1.4,
    "ytick.major.width": 1.4,
    "xtick.minor.width": 1.0,
    "ytick.minor.width": 1.0,
    "xtick.major.pad": 5,
    "ytick.major.pad": 5,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_BLUE = "#2a78d6"     # neutron-monitor stations
C_ORANGE = "#eb6834"   # 1% response contour
C_SUN = "#f2c12e"      # subsolar point
STATION_CMAP = "viridis"
MAP_FIGSIZE = (7.2, 4.6)


# User settings

NM64_FILE = "nm64_efficiency.txt"
SHIBATA_FILE = "shibata_attenuation.txt"
ARTAMONOV_FILE = "artamonov2016_yield.txt"

EVENT_TIME = datetime(2005, 9, 7, 17, 40, 0, tzinfo=timezone.utc)

# Source spectrum: dN/dE follows a power law with index ALPHA, i.e. dN/dE is directly proportional E^(-ALPHA)
ALPHA = 4.0

# Previously reported Ground-based solar neutron detections: (Watanabe 2005; Sako et al. 2006).
# Event times are given in UTC, and alpha is the absolute value of the fitted spectral index.
HISTORICAL_SOLAR_NEUTRON_EVENTS = (
    {"time": datetime(1982, 6, 3, 11, 43, tzinfo=timezone.utc),
     "alpha": 4.0, "flare_class": "X8.0", "source_location": "S09E72",
     "reported_detector": "Jungfraujoch"},
    {"time": datetime(1990, 5, 24, 20, 48, tzinfo=timezone.utc),
     "alpha": 2.9, "flare_class": "X9.3", "source_location": "N36W76",
     "reported_detector": "Climax"},
    {"time": datetime(1991, 3, 22, 22, 44, tzinfo=timezone.utc),
     "alpha": 2.7, "flare_class": "X9.4", "source_location": "S26E28",
     "reported_detector": "Haleakala"},
    {"time": datetime(1991, 6, 4, 3, 37, tzinfo=timezone.utc),
     "alpha": 4.9, "flare_class": "X12.0", "source_location": "N30E70",
     "reported_detector": "Norikura"},
    {"time": datetime(2000, 11, 24, 14, 51, tzinfo=timezone.utc),
     "alpha": 4.2, "flare_class": "X2.3", "source_location": "N22W07",
     "reported_detector": "Chacaltaya"},
    {"time": datetime(2001, 8, 25, 16, 23, tzinfo=timezone.utc),
     "alpha": 3.1, "flare_class": "X5.3", "source_location": "S17E34",
     "reported_detector": "Chacaltaya"},
    {"time": datetime(2003, 10, 28, 9, 51, tzinfo=timezone.utc),
     "alpha": 3.8, "flare_class": "X17.4", "source_location": "S16E08",
     "reported_detector": "Tsumeb"},
    {"time": datetime(2003, 11, 2, 17, 3, tzinfo=timezone.utc),
     "alpha": 7.0, "flare_class": "X8.3", "source_location": "S14W56",
     "reported_detector": "Chacaltaya"},
    {"time": datetime(2003, 11, 4, 19, 29, tzinfo=timezone.utc),
     "alpha": 3.9, "flare_class": "X28.0", "source_location": "S19W83",
     "reported_detector": "Haleakala / Mexico"},
    {"time": datetime(2005, 9, 7, 17, 17, tzinfo=timezone.utc),
     "alpha": 3.8, "flare_class": "X17.0", "source_location": "S06E89",
     "reported_detector": "Chacaltaya / Mexico City / Sierra Negra"},
)

# Response model: "shibata" applies the Shibata (1994) transmission at the slant depth together with the NM64 yield,
# while "artamonov" uses the Artamonov et al. (2016) 6NM64 yield, tabulated in zenith angle and vertical depth.
RESPONSE_MODEL = "shibata"

# Energy grid [MeV]: Shibata table starts at 50 MeV, NM64 table ends at 10 GeV.
E_MIN_MEV = 50.0
E_MAX_MEV = 10000.0
N_ENERGY = 700
E0_SPECTRUM_MEV = 1000.0   # reference energy for the power law, which gets cancelled after normalization

INCLUDE_NEUTRON_DECAY = True

# We use the Kasten & Young (1989) curved-atmosphere air mass formula when True, else we use the simple secant law approximation when False.
USE_CURVED_AIRMASS = True

# Vertical depth [g/cm^2] of the detector is used for map shading and as the overhead reference (at sea level ~1030).
VERTICAL_DEPTH_GCM2 = 1030.0

# Default lowest primary energy [MeV] and map/reference vertical depth [g/cm^2] of each response model.
# Artamonov starts at 300 MeV, the lowest energy common to its three depth tables, and is referenced to its 1000 g/cm^2 table.
MODEL_DEFAULTS = {"shibata": (E_MIN_MEV, VERTICAL_DEPTH_GCM2), "artamonov": (300.0, 1000.0)}

# For depths beyond the table, "extrapolate" extends log10(T) using a linear fit in X to the deepest EXTRAP_FIT_DEPTHS columns at each energy.
# Any other setting keeps T fixed at the last tabulated depth.
BEYOND_TABLE = "extrapolate"
EXTRAP_FIT_DEPTHS = 4

# Response is looked up over a range of slant depths, with the maximum lookup depth of 12000 g/cm^2 corresponds roughly to a zenith angle of 85 degrees.
X_LOOKUP_MAX_GCM2 = 12000.0
N_LOOKUP = 1500

# The Artamonov response is looked up from 0 to 60 degrees in steps of 0.05 degrees in a grid that contains every tabulated angle.
N_ARTAMONOV_LOOKUP = 1201

LON_STEP_DEG = 0.5
LAT_STEP_DEG = 0.5

# Logarithmic map shading, with wider spacing at low response (2 decade steps in the tail), and finer spacing near the maximum (1 decade near the peak).
GEO_LOG_LEVELS = [-12, -10, -8, -6, -4, -3, -2, -1, 0]
GEO_COLORS = ["0.30", "0.39", "0.48", "0.57", "0.66", "0.76", "0.87", "1.00"]
GEO_NIGHT_COLOR = "0.20"
GEO_FLOOR = 1e-30

# Daylight outside the response model's coverage is shown in this colour on every map.
NO_COVERAGE_COLOR = "#c9dff2"

LINEAR_LEVELS = [0.00, 0.02, 0.05, 0.10, 0.20, 0.40, 0.70, 1.01]
LINEAR_COLORS = ["0.25", "0.35", "0.45", "0.55", "0.68", "0.82", "1.00"]


def config_tag():
    # Empty for the default Shibata settings
    # Other settings add the response model, lowest energy and reference depth.
    if (RESPONSE_MODEL, E_MIN_MEV, VERTICAL_DEPTH_GCM2) == ("shibata", *MODEL_DEFAULTS["shibata"]):
        return ""
    return f"_{RESPONSE_MODEL}_E{E_MIN_MEV:g}MeV_X{VERTICAL_DEPTH_GCM2:g}"


def event_run_tag(dt_utc=None, alpha=None):
    dt_utc = dt_utc or EVENT_TIME
    alpha = ALPHA if alpha is None else alpha
    return f"{dt_utc:%Y-%m-%d_%H%M}UTC_alpha{alpha:g}{config_tag()}"


# Input Tables

def resolve_file(filename):
    return Path(__file__).resolve().parent / filename


def load_nm64_yield(path):
    E, S = np.loadtxt(path, comments="#", unpack=True)
    return E, S


def load_shibata_table(path):
    # We load the Shibata table and return the energies E [MeV], depths [g/cm^2], and transmission values T(E, X). 
    # Missing entries marked -1 are filled by log-linear interpolation in depth along each energy row.
    rows = [line for line in Path(path).read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    depths = np.array([float(x) for x in rows[0].split()[1:]])
    data = np.array([[float(x) for x in line.split()] for line in rows[1:]])
    E, T = data[:, 0], data[:, 1:]

    T_filled = T.copy()
    for i, row in enumerate(T):
        good = row > 0
        T_filled[i] = 10.0 ** np.interp(depths, depths[good], np.log10(row[good]))
    return E, depths, T_filled


# Zenith angles [deg] of the yield columns in ARTAMONOV_FILE.
ARTAMONOV_ANGLES_DEG = np.array([0.0, 15.0, 30.0, 45.0, 60.0])


def load_artamonov_table(path):
    # We load the Artamonov et al. (2016) table and return the vertical depths [g/cm^2], energies E [MeV], and yields Y[depth, energy, angle].
    data = np.loadtxt(path, comments="#")
    depths = np.unique(data[:, 0])
    E = 1000.0 * data[data[:, 0] == depths[0], 1]
    Y = np.array([data[data[:, 0] == d, 2:] for d in depths])
    return depths, E, Y


def deep_end_slopes(depth_tab, T_tab, n_fit=EXTRAP_FIT_DEPTHS):
    # We fit the slope d log10(T)/dX over the n_fit deepest columns for per energy.
    # The attenuation length is calculated from this slope as -1/(slope ln 10).
    X = depth_tab[-n_fit:]
    Y = np.log10(np.maximum(T_tab[:, -n_fit:], 1e-300))
    Xc = X - X.mean()
    return (Y - Y.mean(axis=1, keepdims=True)) @ Xc / np.sum(Xc**2)


# Solar Geometry

def wrap180(lon):
    return (lon + 180.0) % 360.0 - 180.0


def subsolar_point(dt_utc):
    # We calculate the Subsolar latitude and longitude in degrees using the NOAA approximation.
    dt_utc = dt_utc.astimezone(timezone.utc)
    day = dt_utc.timetuple().tm_yday
    hour = dt_utc.hour + dt_utc.minute / 60.0 + dt_utc.second / 3600.0

    days_in_year = 366.0 if calendar.isleap(dt_utc.year) else 365.0
    gamma = 2.0 * np.pi / days_in_year * (day - 1.0 + (hour - 12.0) / 24.0)

    # Equation of time (in min)
    eot = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2.0 * gamma)
        - 0.040849 * np.sin(2.0 * gamma)
    )

    # Declination (in rad)
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2.0 * gamma)
        + 0.000907 * np.sin(2.0 * gamma)
        - 0.002697 * np.cos(3.0 * gamma)
        + 0.001480 * np.sin(3.0 * gamma)
    )

    subsolar_lon = wrap180((720.0 - hour * 60.0 - eot) / 4.0)
    return np.degrees(decl), subsolar_lon


def solar_mu(lat_deg, lon_deg, subsolar_lat_deg, subsolar_lon_deg):
    # We calculate mu = cos(theta) of the solar zenith angle, where values of mu <= 0 represent the night side.
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    ss_lat = np.radians(subsolar_lat_deg)
    ss_lon = np.radians(subsolar_lon_deg)
    mu = (np.sin(lat) * np.sin(ss_lat)
          + np.cos(lat) * np.cos(ss_lat) * np.cos(lon - ss_lon))
    return np.clip(mu, -1.0, 1.0)


def relative_air_mass(mu):
    # We calculate the Air mass relative to vertical for mu > 0.
    # We use either the secant approximation (1/mu), or Kasten & Young (1989, Appl. Opt. 28, 4735) Formula, which is normalized to exactly 1 at zenith.
    mu = np.asarray(mu, dtype=float)
    if not USE_CURVED_AIRMASS:
        return 1.0 / mu

    z_deg = np.degrees(np.arccos(np.clip(mu, -1.0, 1.0)))
    air_mass = 1.0 / (mu + 0.50572 * (96.07995 - z_deg) ** (-1.6364))
    air_mass_at_zenith = 1.0 / (1.0 + 0.50572 * 96.07995 ** (-1.6364))
    return air_mass / air_mass_at_zenith


def slant_depth(X0_gcm2, mu):
    return X0_gcm2 * relative_air_mass(mu)


def standard_atmosphere_depth(altitude_m):
    # We estimate the vertical atmospheric depth in g/cm^2 using the ICAO Standard Troposphere Model, valid below 11 km.
    P0_hPa = 1013.25
    T0_K = 288.15
    L_K_per_m = 0.0065
    exponent = 5.25588            # Exponent from the dry-air constants: g M / (R L)
    hPa_to_gcm2 = 1033.23 / P0_hPa

    P_hPa = P0_hPa * (1.0 - L_K_per_m * altitude_m / T0_K) ** exponent
    return P_hPa * hPa_to_gcm2


# Physics Model

def interp_nm64_yield(E_eval, E_tab, S_tab):
    # We interpolate S(E) in log-log space and use the nearest tabulated value outside the energy range.
    logS_tab = np.log10(S_tab)
    logS = np.interp(np.log10(np.asarray(E_eval, dtype=float)),
                     np.log10(E_tab), logS_tab,
                     left=logS_tab[0], right=logS_tab[-1])
    return 10.0 ** logS


def interp_shibata_T(E_eval, X_gcm2, E_tab, depth_tab, T_tab, slopes):
    # log10(T) is interpolated linearly in X and in log10(E).
    # Energies outside the table are held at the nearest tabulated value, while depths beyond the table are handled according to BEYOND_TABLE.
    E_clamped = np.clip(np.asarray(E_eval, dtype=float), E_tab[0], E_tab[-1])
    logT_tab = np.log10(np.maximum(T_tab, 1e-300))
    X = float(X_gcm2)

    if X > depth_tab[-1] and BEYOND_TABLE == "extrapolate":
        logT_at_X = logT_tab[:, -1] + slopes * (X - depth_tab[-1])
    else:
        X_clamped = np.clip(X, depth_tab[0], depth_tab[-1])
        logT_at_X = np.array([np.interp(X_clamped, depth_tab, logT_tab[i, :])
                              for i in range(len(E_tab))])

    logT = np.interp(np.log10(E_clamped), np.log10(E_tab), logT_at_X)
    return 10.0 ** np.clip(logT, -300.0, 0.0)


def neutron_decay_survival(E_kin_MeV):
    # We calculate the probability that a neutron of kinetic energy E survives the journey from the Sun to Earth i.e. 1 AU
    E = np.asarray(E_kin_MeV, dtype=float)
    m_n_MeV = 939.56542052
    tau_n_s = 879.4
    AU_m = 1.495978707e11
    c_m_s = 2.99792458e8

    gamma = 1.0 + E / m_n_MeV
    beta = np.sqrt(1.0 - 1.0 / gamma**2)
    return np.exp(-(AU_m / c_m_s) / (gamma * beta * tau_n_s))


def response_at_depth(X_gcm2, E_grid, alpha, E_nm64, S_nm64,
                      E_shibata, depth_shibata, T_shibata, slopes,
                      include_decay=True):
    # Integrating J(E), P_surv(E), T(E,X), and S(E), over dE to obtain the response at slant depth X.
    J = (E_grid / E0_SPECTRUM_MEV) ** (-alpha)
    Pdecay = neutron_decay_survival(E_grid) if include_decay else np.ones_like(E_grid)
    Aatm = interp_shibata_T(E_grid, X_gcm2, E_shibata, depth_shibata, T_shibata, slopes)
    Snm = interp_nm64_yield(E_grid, E_nm64, S_nm64)
    return np.trapezoid(J * Pdecay * Aatm * Snm, E_grid)


def build_response_lookup(E_grid, alpha, E_nm64, S_nm64,
                          E_shibata, depth_shibata, T_shibata, slopes,
                          include_decay=True):
    # We tabulate log10 R(X) over a range of slant depths, i.e. on a slant-depth grid.
    X_lookup = np.linspace(depth_shibata[0], X_LOOKUP_MAX_GCM2, N_LOOKUP)
    R_lookup = np.array([
        response_at_depth(X, E_grid, alpha, E_nm64, S_nm64,
                          E_shibata, depth_shibata, T_shibata, slopes,
                          include_decay=include_decay)
        for X in X_lookup
    ])
    return X_lookup, np.log10(np.maximum(R_lookup, 1e-300))


def response_at(X_gcm2, X_lookup, logR_lookup):
    Xc = np.clip(X_gcm2, X_lookup[0], X_lookup[-1])
    return 10.0 ** np.interp(Xc, X_lookup, logR_lookup)


def artamonov_yield(E_eval, angle_deg, E_tab, Y_tab):
    # At one tabulated depth, log10(Y) is interpolated linearly in zenith angle at each energy node and then linearly in log10(E).
    log_Y = np.array([np.interp(angle_deg, ARTAMONOV_ANGLES_DEG, row) for row in np.log10(Y_tab)])
    return 10.0 ** np.interp(np.log10(E_eval), np.log10(E_tab), log_Y)


def artamonov_response_at_depth(angle_deg, E_grid, alpha, E_tab, Y_tab, include_decay=True):
    # Integrating J(E), P_surv(E), and the Artamonov yield Y(E, angle) over dE at one tabulated depth.
    # The yield already includes the atmospheric transport and the detector registration.
    J = (E_grid / E0_SPECTRUM_MEV) ** (-alpha)
    Pdecay = neutron_decay_survival(E_grid) if include_decay else np.ones_like(E_grid)
    return np.trapezoid(J * Pdecay * artamonov_yield(E_grid, angle_deg, E_tab, Y_tab), E_grid)


def build_artamonov_lookup(E_grid, alpha, E_tab, Y_tab, include_decay=True):
    # We tabulate log10 R over a fine grid of zenith angles at each table depth.
    angles = np.linspace(0.0, ARTAMONOV_ANGLES_DEG[-1], N_ARTAMONOV_LOOKUP)
    R_lookup = np.array([[artamonov_response_at_depth(angle, E_grid, alpha, E_tab, Y, include_decay)
                          for angle in angles] for Y in Y_tab])
    return angles, np.log10(R_lookup)


def interp_log_response_in_depth(X0_gcm2, depths, logR):
    # log10 R is interpolated linearly in vertical depth between the tables, and the deepest segment is continued below the last table.
    k = int(np.clip(np.searchsorted(depths, X0_gcm2) - 1, 0, len(depths) - 2))
    t = (X0_gcm2 - depths[k]) / (depths[k + 1] - depths[k])
    return (1.0 - t) * logR[k] + t * logR[k + 1]


# The Artamonov coverage spans zenith angles up to 60 degrees and vertical depths from 500 g/cm^2 down to sea level.
# COVERAGE_TOL allows for floating point round-off at these limits, in degrees and g/cm^2.
SEA_LEVEL_DEPTH_GCM2 = standard_atmosphere_depth(0.0)
COVERAGE_TOL = 1e-9


def artamonov_response_at(X0_gcm2, mu, depths, angles, logR_lookup):
    # Response at vertical depth X0 and mu = cos(theta), which is NaN outside the Artamonov coverage.
    zenith = np.degrees(np.arccos(np.clip(mu, -1.0, 1.0)))
    covered = ((zenith <= angles[-1] + COVERAGE_TOL)
               & (depths[0] - COVERAGE_TOL <= X0_gcm2 <= SEA_LEVEL_DEPTH_GCM2 + COVERAGE_TOL))
    R = 10.0 ** np.interp(zenith, angles, interp_log_response_in_depth(X0_gcm2, depths, logR_lookup))
    return np.where(covered, R, np.nan)


def load_physics():
    # Here, we load the input tables of RESPONSE_MODEL and build its response lookup.
    # It returns relative_response(X0, mu), the response at vertical depth X0 [g/cm^2] for a sunlit mu > 0,
    # relative to the same model's response to a source directly overhead at VERTICAL_DEPTH_GCM2.
    # The relative response is NaN where the model has no coverage.
    E_grid = np.logspace(np.log10(E_MIN_MEV), np.log10(E_MAX_MEV), N_ENERGY)

    if RESPONSE_MODEL == "artamonov":
        depths, E_table, Y = load_artamonov_table(resolve_file(ARTAMONOV_FILE))
        angles, logR_lookup = build_artamonov_lookup(E_grid, ALPHA, E_table, Y, include_decay=INCLUDE_NEUTRON_DECAY)

        def response(X0_gcm2, mu):
            return artamonov_response_at(X0_gcm2, mu, depths, angles, logR_lookup)
    else:
        E_nm64, S_nm64 = load_nm64_yield(resolve_file(NM64_FILE))
        E_table, depth_shibata, T_shibata = load_shibata_table(resolve_file(SHIBATA_FILE))
        slopes = deep_end_slopes(depth_shibata, T_shibata)
        X_lookup, logR_lookup = build_response_lookup(
            E_grid, ALPHA, E_nm64, S_nm64,
            E_table, depth_shibata, T_shibata, slopes,
            include_decay=INCLUDE_NEUTRON_DECAY,
        )

        def response(X0_gcm2, mu):
            return response_at(slant_depth(X0_gcm2, mu), X_lookup, logR_lookup)

    if not E_table[0] <= E_MIN_MEV < E_MAX_MEV:
        raise ValueError(f"minimum energy {E_MIN_MEV:g} MeV is outside the {RESPONSE_MODEL} model range "
                         f"({E_table[0]:g}-{E_MAX_MEV:g} MeV)")
    R_ref = float(response(VERTICAL_DEPTH_GCM2, 1.0))
    if not np.isfinite(R_ref):
        raise ValueError(f"map depth {VERTICAL_DEPTH_GCM2:g} g/cm^2 is outside the {RESPONSE_MODEL} model coverage")

    def relative_response(X0_gcm2, mu):
        return response(X0_gcm2, mu) / R_ref
    return relative_response


def response_map(dt_utc, LON, LAT, relative_response):
    # Here, we calculate the response relative to the overhead reference, setting the night-side response to zero.
    ss_lat, ss_lon = subsolar_point(dt_utc)
    mu = solar_mu(LAT, LON, ss_lat, ss_lon)

    r = np.zeros_like(mu, dtype=float)
    day = mu > 0.0
    r[day] = relative_response(VERTICAL_DEPTH_GCM2, mu[day])
    return r, ss_lat, ss_lon


# Neutron monitors: (name, NMDB code, lat, lon, marker size, NMDB altitude [m]).
# The altitude sets each station's vertical depth via standard_atmosphere_depth.
STATIONS = [
    ("Thule", "THUL", 76.5, -68.7, 70, 26),
    ("Oulu", "OULU", 65.05, 25.47, 90, 15),
    ("Apatity", "APTY", 67.55, 33.33, 90, 181),
    ("Moscow", "MOSC", 55.47, 37.32, 65, 200),
    ("Athens", "ATHN", 37.98, 23.78, 65, 260),
    ("Rome", "ROME", 41.90, 12.50, 65, 0),
    ("Tsumeb", "TSMB", -19.20, 17.58, 85, 1240),
    ("Hermanus", "HRMS", -34.43, 19.22, 65, 26),
    ("Mexico", "MXCO", 19.33, -99.18, 65, 2274),
    ("South Pole", "SOPO", -90.0, 0.0, 150, 2820),
    ("Terre Adelie", "TERA", -66.67, 140.02, 65, 32),
    ("McMurdo", "MCMU", -77.85, 166.67, 65, 48),
    ("Newark", "NEWK", 39.68, -75.75, 110, 50),
    ("Calgary", "CALG", 51.08, -114.13, 80, 1123),
    ("Nain", "NAIN", 56.55, -61.68, 80, 46),
    ("Haleakala", "HLEA", 20.71, -156.26, 90, 3052),
]

# The position of SOPO is shifted on the map for visibility, but all our calculations use its actual latitude of -90 degrees.
STATION_DISPLAY_LAT = {"SOPO": -80.0}


# Plotting Functions

STATION_LABEL_LEFT = {"OULU", "ROME", "MCMU"}
LABEL_HALO = [patheffects.withStroke(linewidth=1.6, foreground="white")]

# We convert Typographic points to Longitude degrees for a map that is about 6.6 inches wide, with 72 typographic points per inch.
DEG_PER_PT = 360.0 / (6.6 * 72.0)


def save_figure(fig, out_png):
    out_png = Path(out_png)
    fig.savefig(out_png)
    fig.savefig(out_png.with_suffix(".pdf"))


def new_map_axes(figsize=MAP_FIGSIZE):
    proj = ccrs.PlateCarree()
    fig, ax = plt.subplots(figsize=figsize, subplot_kw={"projection": proj})
    ax.set_extent([-180, 180, -85, 85], crs=proj)
    ax.spines["geo"].set_linewidth(1.5)
    return fig, ax, proj


def draw_graticule(ax, proj):
    for lat in np.arange(-60, 90, 30):
        ax.plot([-180, 180], [lat, lat], color="0.55", linewidth=0.3, alpha=0.6,
                transform=proj, zorder=5)
    for lon in np.arange(-180, 181, 60):
        ax.plot([lon, lon], [-85, 85], color="0.55", linewidth=0.3, alpha=0.6,
                transform=proj, zorder=5)

    ax.set_xticks(np.arange(-180, 181, 60), crs=proj)
    ax.set_xticks(np.arange(-180, 181, 20), minor=True, crs=proj)
    ax.set_yticks(np.arange(-60, 61, 30), crs=proj)
    ax.set_yticks(np.arange(-80, 81, 10), minor=True, crs=proj)
    ax.xaxis.set_major_formatter(LongitudeFormatter())
    ax.yaxis.set_major_formatter(LatitudeFormatter())
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.xaxis.set_zorder(40)
    ax.yaxis.set_zorder(40)


def style_colorbar(cbar, label, log_minor=False):
    cbar.outline.set_linewidth(1.5)
    cbar.set_label(label, fontsize=12)
    cbar.ax.tick_params(which="both", direction="in", top=True, bottom=True)
    cbar.ax.tick_params(which="major", length=3.5)
    cbar.ax.tick_params(which="minor", length=2.0)
    if log_minor:
        cbar.ax.xaxis.set_minor_locator(
            LogLocator(base=10, subs=(1.0,), numticks=100))
        cbar.ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        cbar.ax.minorticks_off()


def station_label(ax, proj, abbrev, lon, lat, marker_s=40.0, size=7.5):
    left = abbrev in STATION_LABEL_LEFT
    offset = 1.5 + DEG_PER_PT * np.sqrt(marker_s) / 2.0
    ax.text(lon - offset if left else lon + offset, lat, abbrev, fontsize=size,
            ha="right" if left else "left", va="center", color="black",
            transform=proj, zorder=27, path_effects=LABEL_HALO)


def add_event_title(ax, dt_utc, pad=6):
    ax.set_title(f"{dt_utc:%Y-%m-%d %H:%M} UTC", fontsize=12, pad=pad)


def draw_subsolar(ax, proj, ss_lon, ss_lat, s=95):
    return ax.scatter(ss_lon, ss_lat, s=s, c=C_SUN, marker="*",
                      edgecolors="black", linewidths=0.9, transform=proj,
                      zorder=30)


def draw_coastlines(ax):
    ax.coastlines(resolution="110m", color="black", linewidth=0.8, zorder=4)
    ax.add_feature(cfeature.BORDERS, edgecolor="black", linewidth=0.4,
                   linestyle=":", zorder=4)


def draw_stations(ax, proj):
    for name, abbrev, lat, lon, size, alt_m in STATIONS:
        display_lat = STATION_DISPLAY_LAT.get(abbrev, lat)
        ax.scatter(lon, display_lat, s=0.6 * size, c=C_BLUE, edgecolors="black",
                   linewidths=0.8, transform=proj, zorder=25)
        station_label(ax, proj, abbrev, lon, display_lat, marker_s=0.6 * size)


def add_no_coverage_legend(ax):
    patch = Patch(facecolor=NO_COVERAGE_COLOR, edgecolor="0.3", label="No model coverage")
    ax.legend(handles=[patch], loc="upper left", frameon=True, framealpha=0.85, edgecolor="none", fontsize=9)


def draw_no_coverage(ax, proj, LON, LAT, response):
    # Daylight where the response is NaN is filled with NO_COVERAGE_COLOR below the response shading.
    # The low fill level makes it cover every grid cell that touches a NaN point so that no gap is left.
    no_coverage = np.isnan(response)
    if no_coverage.any():
        ax.contourf(LON, LAT, no_coverage.astype(float), levels=[1e-6, 2.0], colors=[NO_COVERAGE_COLOR],
                    transform=proj, zorder=0.5)
        add_no_coverage_legend(ax)


def map_grid(step_lon=LON_STEP_DEG, step_lat=LAT_STEP_DEG):
    lons = np.arange(-180.0, 180.0 + step_lon, step_lon)
    lats = np.arange(-85.0, 85.0 + step_lat, step_lat)
    return np.meshgrid(lons, lats)


# Command Line

def use_response_model(name):
    # We select the response model together with its default energy band and reference depth.
    global RESPONSE_MODEL, E_MIN_MEV, VERTICAL_DEPTH_GCM2
    RESPONSE_MODEL = name
    E_MIN_MEV, VERTICAL_DEPTH_GCM2 = MODEL_DEFAULTS[name]


def apply_cli_overrides(argv=None):
    # We update the model settings from the commandline arguments.
    # The lowest energy and the map depth default to the values of the selected response model.
    global ALPHA, VERTICAL_DEPTH_GCM2, USE_CURVED_AIRMASS, EVENT_TIME, E_MIN_MEV

    p = argparse.ArgumentParser(description="Solar-neutron NM64 visibility maps.")
    p.add_argument("--response-model", choices=tuple(MODEL_DEFAULTS), default="shibata",
                   help="shibata (default) or artamonov")
    p.add_argument("--alpha", type=float, default=ALPHA,
                   help="spectral index, dN/dE ~ E^-alpha")
    p.add_argument("--energy-min-mev", type=float, default=None,
                   help="lowest primary energy [MeV]; default 50 (shibata) or 300 (artamonov)")
    p.add_argument("--map-depth", dest="map_depth", type=float, default=None,
                   help="vertical depth [g/cm^2] of the map/reference detector; default 1030 (shibata) or 1000 (artamonov)")
    p.add_argument("--time", default=None, help="UTC event time 'YYYY-MM-DD HH:MM'")
    p.add_argument("--airmass", choices=("curved", "secant"),
                   default="curved" if USE_CURVED_AIRMASS else "secant")
    args = p.parse_args(argv)

    use_response_model(args.response_model)
    if args.energy_min_mev is not None:
        E_MIN_MEV = args.energy_min_mev
    if args.map_depth is not None:
        VERTICAL_DEPTH_GCM2 = args.map_depth
    ALPHA = args.alpha
    USE_CURVED_AIRMASS = args.airmass == "curved"
    if args.time is not None:
        EVENT_TIME = datetime.strptime(
            args.time, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
    return args


# Station Responses

STATION_RESPONSE_FIELD = "response_relative_to_overhead_reference"
STATION_CSV_FIELDS = (
    "station", "abbrev", "lat_deg", "lon_deg", "altitude_m", "X0_gcm2",
    "mu", "solar_zenith_deg", "X_slant_gcm2", "reference_depth_gcm2",
    STATION_RESPONSE_FIELD, "coverage", "response_model", "energy_min_mev", "energy_max_mev",
)


def calculate_station_responses(dt_utc, relative_response):
    # We calculate the response at each station by using its altitude-derived atmospheric depth, relative to the overhead reference at VERTICAL_DEPTH_GCM2.
    ss_lat, ss_lon = subsolar_point(dt_utc)
    records = []

    for name, abbrev, lat, lon, _size, alt_m in STATIONS:
        mu_i = float(solar_mu(lat, lon, ss_lat, ss_lon))
        X0_i = float(standard_atmosphere_depth(alt_m))
        if mu_i > 0.0:
            X_i = float(slant_depth(X0_i, mu_i))
            relative_i = float(relative_response(X0_i, mu_i))
            coverage = "evaluated" if np.isfinite(relative_i) else "outside_coverage"
        else:
            X_i = np.inf
            relative_i = 0.0
            coverage = "night"

        records.append({
            "station": name,
            "abbrev": abbrev,
            "lat_deg": lat,
            "lon_deg": lon,
            "altitude_m": alt_m,
            "X0_gcm2": X0_i,
            "mu": mu_i,
            "solar_zenith_deg": float(np.degrees(np.arccos(mu_i))),
            "X_slant_gcm2": X_i,
            "reference_depth_gcm2": VERTICAL_DEPTH_GCM2,
            STATION_RESPONSE_FIELD: relative_i,
            "coverage": coverage,
            "response_model": RESPONSE_MODEL,
            "energy_min_mev": E_MIN_MEV,
            "energy_max_mev": E_MAX_MEV,
        })
    return records


def write_station_csv(path, records):
    # Responses outside the model coverage are written as blank fields.
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=STATION_CSV_FIELDS)
        writer.writeheader()
        for row in records:
            response = row[STATION_RESPONSE_FIELD]
            writer.writerow({**row, STATION_RESPONSE_FIELD: "" if np.isnan(response) else response})


# Lowest response shown on the station bar chart. It applies to the plot only and smaller finite responses are marked
# by a downward-pointing triangle at the bottom of the axis.
PLOT_RESPONSE_LIMIT = 1e-10


def plot_station_responses(records, out_png):
    # We plot the Log bar chart of the evaluated station responses in descending order, followed by the night
    # and the outside-coverage stations, which have no bar and are labelled. It returns that order.
    evaluated = sorted((row for row in records if row["coverage"] == "evaluated"),
                       key=lambda row: row[STATION_RESPONSE_FIELD], reverse=True)
    ordered = (evaluated + [row for row in records if row["coverage"] == "night"]
               + [row for row in records if row["coverage"] == "outside_coverage"])
    labels = [row["abbrev"] for row in ordered]
    responses = [row[STATION_RESPONSE_FIELD] for row in evaluated]
    shown = [i for i, value in enumerate(responses) if value >= PLOT_RESPONSE_LIMIT]
    below = [i for i, value in enumerate(responses) if value < PLOT_RESPONSE_LIMIT]

    # The axis starts a decade below the smallest response and not below PLOT_RESPONSE_LIMIT.
    bottom = max(PLOT_RESPONSE_LIMIT, min(responses, default=1.0) / 10.0)
    top = max(responses + [10.0 * bottom])

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(shown, [responses[i] for i in shown], width=0.72, color=C_BLUE, edgecolor="black",
           linewidth=1.0, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(bottom, top * (top / bottom) ** 0.05)
    ax.set_ylabel(
        "NM64 response relative to overhead\n"
        f"(reference depth {VERTICAL_DEPTH_GCM2:g} g cm$^{{-2}}$)"
    )
    ax.set_xlabel("Neutron-monitor station")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.tick_params(axis="x", which="both", top=False, bottom=False,
                   labelsize=9.5, labelrotation=45)
    for tick in ax.get_xticklabels():
        tick.set_horizontalalignment("right")
        tick.set_rotation_mode("anchor")

    decades = np.log10(top / bottom)
    subs = (1.0,) if decades > 8 else np.arange(2, 10)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=subs, numticks=100))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", which="major", color="0.88", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)

    # Markers and labels are placed in axes coordinates, just above the bottom of the axis.
    base = ax.get_xaxis_transform()
    below_marker = dict(ls="none", marker="v", ms=8, mfc=C_BLUE, mec="black", mew=1.0)
    ax.plot(below, [0.035] * len(below), transform=base, zorder=4, **below_marker)
    bar_text = {"night": "night", "outside_coverage": "no coverage"}
    for i, row in enumerate(ordered):
        if row["coverage"] in bar_text:
            ax.text(i, 0.02, bar_text[row["coverage"]], transform=base,
                    ha="center", va="bottom", rotation=90, fontsize=8.5,
                    zorder=4)
    if below:
        ax.legend(handles=[Line2D([], [], **below_marker,
                                  label=f"Positive response below $10^{{{np.log10(PLOT_RESPONSE_LIMIT):.0f}}}$")],
                  loc="upper right", handletextpad=0.3)

    add_event_title(ax, EVENT_TIME)
    save_figure(fig, out_png)
    plt.close(fig)
    return ordered


def plot_station_response_map(records, out_png, dt_utc=None):
    # Here, we show the stations on a day/night map, with marker size and colour representing their response.
    # Also, it returns the number of stations on the sunlit side.
    dt_utc = dt_utc or EVENT_TIME
    ss_lat, ss_lon = subsolar_point(dt_utc)

    lon_grid, lat_grid = map_grid(2.0, 2.0)
    mu_grid = solar_mu(lat_grid, lon_grid, ss_lat, ss_lon)

    positive = [row for row in records if row["coverage"] == "evaluated"]
    night = [row for row in records if row["coverage"] == "night"]
    outside = [row for row in records if row["coverage"] == "outside_coverage"]

    fig, ax, proj = new_map_axes()
    ax.contourf(lon_grid, lat_grid, mu_grid, levels=[-1.01, 0.0, 1.01],
                colors=["0.78", "#fff6d5"], transform=proj, zorder=1)
    ax.contour(lon_grid, lat_grid, mu_grid, levels=[0.0], colors="0.30",
               linewidths=1.2, linestyles="--", transform=proj, zorder=3)
    draw_coastlines(ax)
    draw_graticule(ax, proj)

    # Marker sizes follow log response with fewer than two distinct responses all markers have the same size.
    responses = np.array([row[STATION_RESPONSE_FIELD] for row in positive])
    log_response = np.log10(responses)
    if len(positive) > 1 and np.ptp(log_response) > 0.0:
        sizes = 40.0 + 120.0 * ((log_response - log_response.min()) / np.ptp(log_response))
    else:
        sizes = np.full(len(positive), 100.0)

    if positive:
        vmin, vmax = responses.min(), responses.max()
        if vmin == vmax:
            vmin, vmax = vmin / 2.0, vmax * 2.0
        station_scatter = ax.scatter(
            [row["lon_deg"] for row in positive],
            [STATION_DISPLAY_LAT.get(row["abbrev"], row["lat_deg"]) for row in positive],
            c=responses, s=sizes, cmap=STATION_CMAP,
            norm=LogNorm(vmin=vmin, vmax=vmax),
            edgecolors="black", linewidths=0.9, transform=proj, zorder=25,
        )
    ax.scatter(
        [row["lon_deg"] for row in night],
        [STATION_DISPLAY_LAT.get(row["abbrev"], row["lat_deg"]) for row in night],
        s=40, c="0.15", marker="x", linewidths=1.6, transform=proj, zorder=26,
    )
    ax.scatter(
        [row["lon_deg"] for row in outside],
        [STATION_DISPLAY_LAT.get(row["abbrev"], row["lat_deg"]) for row in outside],
        s=40, c=NO_COVERAGE_COLOR, edgecolors="0.15", linewidths=1.2, transform=proj, zorder=26,
    )

    marker_size = {row["abbrev"]: 40.0 for row in night + outside}
    marker_size.update(zip([row["abbrev"] for row in positive], sizes))
    for row in records:
        display_lat = STATION_DISPLAY_LAT.get(row["abbrev"], row["lat_deg"])
        station_label(ax, proj, row["abbrev"], row["lon_deg"], display_lat,
                      marker_s=marker_size[row["abbrev"]])

    draw_subsolar(ax, proj, ss_lon, ss_lat)

    if positive:
        cbar = fig.colorbar(station_scatter, ax=ax, orientation="horizontal",
                            pad=0.09, fraction=0.05, aspect=40)
        style_colorbar(
            cbar,
            "Station NM64 response relative to overhead "
            f"({VERTICAL_DEPTH_GCM2:g} g cm$^{{-2}}$)",
            log_minor=True,
        )

    handles = [
        Line2D([], [], ls="none", marker="o", ms=8, mfc=plt.get_cmap(STATION_CMAP)(0.7),
               mec="black", mew=0.9, label="Sun above horizon"),
        Line2D([], [], ls="none", marker="x", ms=7, mew=1.6, color="0.15",
               label="Night: response = 0"),
        Line2D([], [], ls="none", marker="*", ms=9, mfc=C_SUN, mec="black",
               mew=0.9, label="Subsolar point"),
    ]
    if outside:
        handles.insert(2, Line2D([], [], ls="none", marker="o", ms=6.5, mfc=NO_COVERAGE_COLOR, mec="0.15",
                                 mew=1.2, label="No model coverage"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncol=len(handles), handletextpad=0.3, columnspacing=1.8, borderaxespad=0.3)

    add_event_title(ax, dt_utc, pad=24)
    save_figure(fig, out_png)
    plt.close(fig)
    return len(positive)


# Static Outputs

def main(physics=None, output_dir="."):
    # It generates the linear response map along with the station CSV, response chart and station map.
    relative_response = physics or load_physics()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tag = event_run_tag(EVENT_TIME, ALPHA)
    out_png = output_dir / f"neutron_physical_visibility_v3_{tag}.png"
    out_csv = output_dir / f"station_physical_response_v3_{tag}.csv"
    out_station_png = output_dir / f"station_response_v3_{tag}.png"
    out_station_map_png = output_dir / f"station_response_map_v3_{tag}.png"

    LON, LAT = map_grid()
    shade, ss_lat, ss_lon = response_map(EVENT_TIME, LON, LAT, relative_response)
    print(f"{EVENT_TIME:%Y-%m-%d %H:%M} UTC, alpha = {ALPHA:g}, "
          f"subsolar point ({ss_lat:.2f}, {ss_lon:.2f}) deg")

    station_records = calculate_station_responses(EVENT_TIME, relative_response)
    write_station_csv(out_csv, station_records)
    plot_station_responses(station_records, out_station_png)
    plot_station_response_map(station_records, out_station_map_png, dt_utc=EVENT_TIME)

    fig, ax, proj = new_map_axes()
    cf = ax.contourf(LON, LAT, shade, levels=LINEAR_LEVELS, colors=LINEAR_COLORS,
                     transform=proj, zorder=1)
    draw_no_coverage(ax, proj, LON, LAT, shade)
    draw_coastlines(ax)
    draw_graticule(ax, proj)
    draw_subsolar(ax, proj, ss_lon, ss_lat)
    draw_stations(ax, proj)

    cbar = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.09,
                        fraction=0.05, aspect=40)
    style_colorbar(cbar, "Relative expected NM64 response (1 = overhead source)")
    add_event_title(ax, EVENT_TIME)
    save_figure(fig, out_png)
    plt.close(fig)

    return {
        "physical_map": out_png,
        "station_csv": out_csv,
        "station_chart": out_station_png,
        "station_map": out_station_map_png,
    }


def plot_geo_style(dt_utc=None, out_png=None, physics=None, output_dir="."):
    # It generates a Log-scale response map, with the 1% response contour.
    # It also prints the solar zenith angle corresponding to each response level.
    dt_utc = dt_utc or EVENT_TIME
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if out_png is None:
        out_png = output_dir / f"neutrons_geo_physical_v3_{event_run_tag(dt_utc, ALPHA)}.png"
    relative_response = physics or load_physics()

    LON, LAT = map_grid()
    r, ss_lat, ss_lon = response_map(dt_utc, LON, LAT, relative_response)
    mu = solar_mu(LAT, LON, ss_lat, ss_lon)

    # We mask the night side so that the background colour remains visible. Daylight outside the model coverage stays NaN.
    logr = np.clip(np.log10(np.maximum(r, GEO_FLOOR)), GEO_LOG_LEVELS[0], 0.0)
    logr[mu <= 0.0] = np.nan

    fig, ax, proj = new_map_axes()
    ax.set_facecolor(GEO_NIGHT_COLOR)
    cf = ax.contourf(LON, LAT, logr, levels=GEO_LOG_LEVELS, colors=GEO_COLORS,
                     transform=proj, zorder=1)
    draw_no_coverage(ax, proj, LON, LAT, r)
    ax.contour(LON, LAT, mu, levels=[0.0], colors="black", linewidths=1.2,
               linestyles="--", transform=proj, zorder=6)
    # The 1% contour is drawn only if the response falls below 1% within the covered daylight.
    if np.nanmin(logr) < -2.0:
        ax.contour(LON, LAT, logr, levels=[-2.0], colors=C_ORANGE, linewidths=2.0,
                   transform=proj, zorder=6)
    draw_coastlines(ax)
    draw_graticule(ax, proj)
    draw_subsolar(ax, proj, ss_lon, ss_lat)
    draw_stations(ax, proj)

    cbar = fig.colorbar(cf, ax=ax, orientation="horizontal", pad=0.09,
                        fraction=0.05, aspect=40, ticks=GEO_LOG_LEVELS)
    style_colorbar(cbar, "log$_{10}$ relative NM64 response   (0 = overhead source)")
    add_event_title(ax, dt_utc)
    save_figure(fig, out_png)
    plt.close(fig)

    sza = np.linspace(0.0, 89.9, 20000)
    rr = relative_response(VERTICAL_DEPTH_GCM2, np.cos(np.radians(sza)))
    print("contour  solar zenith angle")
    for lv in GEO_LOG_LEVELS[:-1]:
        if np.nanmin(rr) > 10.0 ** lv:
            print(f"  1e{lv:<4d}  not reached within the model coverage")
        else:
            print(f"  1e{lv:<4d}  {sza[np.nanargmin(np.abs(rr - 10.0 ** lv))]:5.1f} deg")
    return Path(out_png)


# Animation over one full UTC day

ANIM_CADENCE_MIN = 30
ANIM_HOURS = 24
ANIM_STEP_DEG = 0.5
ANIM_FPS = 6
GEO_STYLE = True   # We use the log scale (GEO_LOG_LEVELS) when True, and the linear scale when False.


def make_animation(out_gif=None, physics=None, output_dir="."):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if out_gif is None:
        out_gif = output_dir / f"neutron_visibility_animation_v3_{event_run_tag(EVENT_TIME, ALPHA)}.gif"
    relative_response = physics or load_physics()

    anim_start = EVENT_TIME.replace(hour=0, minute=0, second=0, microsecond=0)
    LON, LAT = map_grid(ANIM_STEP_DEG, ANIM_STEP_DEG)
    n_frames = int(ANIM_HOURS * 60 / ANIM_CADENCE_MIN)
    times = [anim_start + timedelta(minutes=ANIM_CADENCE_MIN * i) for i in range(n_frames)]

    if GEO_STYLE:
        levels = [float(x) for x in GEO_LOG_LEVELS]
        colors = GEO_COLORS
        cbar_label = "log$_{10}$ relative NM64 response   (0 = overhead source)"
    else:
        levels = LINEAR_LEVELS
        colors = LINEAR_COLORS
        cbar_label = "Relative expected NM64 response (1 = overhead source)"

    def frame_field(dt_utc):
        # We keep the same reference for every frame and do not normalize each frame to its own maximum.
        r, ss_lat, ss_lon = response_map(dt_utc, LON, LAT, relative_response)
        no_coverage = np.isnan(r)
        if GEO_STYLE:
            night = r == 0.0
            r = np.clip(np.log10(np.maximum(r, GEO_FLOOR)), levels[0], 0.0)
            r[night] = night_value
        r[no_coverage] = no_coverage_value
        return r, ss_lat, ss_lon

    # Two extra bins below the response levels hold the daylight outside the model coverage and on the log scale, the night side.
    # We can't use the colormap's "bad" colour: cartopy masks the cells that cross the dateline and would draw them in that colour too.
    no_coverage_value, night_value = levels[0] - 1.5, levels[0] - 0.5
    cmap = ListedColormap([NO_COVERAGE_COLOR, GEO_NIGHT_COLOR] + list(colors))
    norm = BoundaryNorm([levels[0] - 2.0, levels[0] - 1.0] + list(levels), ncolors=cmap.N)

    fig, ax, proj = new_map_axes(figsize=(7.2, 4.15))
    fig.set_layout_engine("constrained")

    field0, ss_lat0, ss_lon0 = frame_field(times[0])
    mesh = ax.pcolormesh(LON, LAT, field0, cmap=cmap, norm=norm,
                         shading="auto", transform=proj, zorder=1)
    draw_coastlines(ax)
    draw_graticule(ax, proj)
    sun = draw_subsolar(ax, proj, ss_lon0, ss_lat0)
    draw_stations(ax, proj)
    if np.any(field0 == no_coverage_value):
        add_no_coverage_legend(ax)

    def stamp_for(dt_utc):
        return (f"{dt_utc:%Y-%m-%d %H:%M} UTC   $\\alpha$ = {ALPHA:g}   "
                f"$X_0$ = {VERTICAL_DEPTH_GCM2:g} g cm$^{{-2}}$")

    stamp = ax.text(0.012, 0.025, stamp_for(times[0]), transform=ax.transAxes,
                    ha="left", va="bottom", fontsize=10, zorder=50,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=0.85,
                              pad=2.5))

    # The colour bar shows only the response levels.
    response_scale = plt.cm.ScalarMappable(norm=BoundaryNorm(levels, ncolors=len(colors)), cmap=ListedColormap(colors))
    cbar = fig.colorbar(response_scale, ax=ax, orientation="horizontal", pad=0.02,
                        fraction=0.05, aspect=40, boundaries=levels,
                        ticks=levels)
    style_colorbar(cbar, cbar_label)

    def update(i):
        field, ss_lat, ss_lon = frame_field(times[i])
        mesh.set_array(field.ravel())
        sun.set_offsets([[ss_lon, ss_lat]])
        stamp.set_text(stamp_for(times[i]))
        return mesh, sun, stamp

    anim = animation.FuncAnimation(fig, update, frames=n_frames, blit=False)
    anim.save(out_gif, writer=animation.PillowWriter(fps=ANIM_FPS), dpi=150)
    plt.close(fig)
    return anim


def generate_historical_event_plots(output_dir=None):
    # It generates the maps, station plots and CSV files for each event, along with a CSV listing all generated files.
    # Settings other than the default Shibata ones are written to a separate directory.
    global EVENT_TIME, ALPHA

    output_dir = Path(output_dir or f"historical_solar_neutron_events_v3{config_tag()}")
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_time, saved_alpha = EVENT_TIME, ALPHA
    manifest_rows = []

    try:
        for event in HISTORICAL_SOLAR_NEUTRON_EVENTS:
            EVENT_TIME = event["time"]
            ALPHA = event["alpha"]
            physics = load_physics()
            outputs = main(physics=physics, output_dir=output_dir)
            outputs["geo_map"] = plot_geo_style(dt_utc=EVENT_TIME, physics=physics,
                                                output_dir=output_dir)
            manifest_rows.append({
                "event_time_utc": EVENT_TIME.strftime("%Y-%m-%d %H:%M"),
                "alpha": ALPHA,
                "flare_class": event["flare_class"],
                "source_location": event["source_location"],
                "reported_detector": event["reported_detector"],
                "response_model": RESPONSE_MODEL,
                "energy_min_mev": E_MIN_MEV,
                "energy_max_mev": E_MAX_MEV,
                "reference_depth_gcm2": VERTICAL_DEPTH_GCM2,
                **{name: Path(path).name for name, path in outputs.items()},
            })
    finally:
        EVENT_TIME, ALPHA = saved_time, saved_alpha

    manifest_path = output_dir / "historical_events_manifest.csv"
    manifest_fields = (
        "event_time_utc", "alpha", "flare_class", "source_location",
        "reported_detector", "response_model", "energy_min_mev", "energy_max_mev",
        "reference_depth_gcm2", "physical_map", "geo_map", "station_chart",
        "station_map", "station_csv",
    )
    with manifest_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=manifest_fields)
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest_path, manifest_rows


if __name__ == "__main__":
    apply_cli_overrides()
    physics = load_physics()
    main(physics)
    plot_geo_style(physics=physics)
    make_animation(physics=physics)
