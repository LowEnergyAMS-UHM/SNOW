"""
Dependence of the normalized response on the spectral index (alpha) of the source spectrum, i.e. dN/dE is directly proportional to E^(-alpha).

"""

import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter

PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))
import solar_neutron_response as model  # noqa: E402  (also sets the plot style)

plt.rcParams.update({"xtick.minor.visible": True, "ytick.minor.visible": True})

OUT_DIR = Path(__file__).resolve().parent / "spectral_index_output"
FIGSIZE = (5.2, 4.0)

CB_COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7",
             "#56B4E9", "#000000", "#F0E442"]
CB_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "<"]

# Historical values range from 2.7 to 7.0
# alpha = 2.0 is included for comparison.
ALPHAS = [2.0, 2.7, 3.0, 3.8, 4.0, 4.9, 6.0, 7.0]


def log_axis(axis, sparse=False):
    # With sparse=True, we label every other decade and show the intervening decades as minor ticks.
    if sparse:
        axis.set_major_locator(LogLocator(base=100, numticks=100))
        axis.set_minor_locator(LogLocator(base=10, numticks=100))
    else:
        axis.set_major_locator(LogLocator(base=10, numticks=100))
        axis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10),
                                          numticks=100))
    axis.set_minor_formatter(NullFormatter())


def save(fig, stem):
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}")
    plt.close(fig)


class AlphaModel:
    # The response model rebuilt at a given alpha.

    _E_nm64, _S_nm64 = model.load_nm64_yield(model.resolve_file(model.NM64_FILE))
    _E_sh, _d_sh, _T_sh = model.load_shibata_table(model.resolve_file(model.SHIBATA_FILE))
    _slopes = model.deep_end_slopes(_d_sh, _T_sh)
    _E_grid = np.logspace(np.log10(model.E_MIN_MEV), np.log10(model.E_MAX_MEV), model.N_ENERGY)

    def __init__(self, alpha):
        self.alpha = alpha
        self.X_lookup, self.logR_lookup = model.build_response_lookup(
            self._E_grid, alpha,
            self._E_nm64, self._S_nm64,
            self._E_sh, self._d_sh, self._T_sh, self._slopes,
            include_decay=model.INCLUDE_NEUTRON_DECAY,
        )
        self.R_ref = float(model.response_at(model.VERTICAL_DEPTH_GCM2,
                                          self.X_lookup, self.logR_lookup))

    def rel_response_at_depth(self, X_gcm2):
        return model.response_at(X_gcm2, self.X_lookup, self.logR_lookup) / self.R_ref

    def rel_response_vs_zenith(self, z_deg, X0=model.VERTICAL_DEPTH_GCM2):
        X = model.slant_depth(X0, np.cos(np.radians(z_deg)))
        return model.response_at(X, self.X_lookup, self.logR_lookup) / self.R_ref

    def energy_integrand(self, X_gcm2):
        # It returns the energy grid and integrand J(E) P_surv(E) T(E,X) S(E) at slant depth X.
        E = self._E_grid
        J = (E / model.E0_SPECTRUM_MEV) ** (-self.alpha)
        Pdec = model.neutron_decay_survival(E) if model.INCLUDE_NEUTRON_DECAY else np.ones_like(E)
        Aatm = model.interp_shibata_T(E, X_gcm2, self._E_sh, self._d_sh, self._T_sh, self._slopes)
        Snm = model.interp_nm64_yield(E, self._E_nm64, self._S_nm64)
        return E, J * Pdec * Aatm * Snm

    def median_energy(self, X_gcm2):
        # We integrate over E using the trapezoidal rule, accounting for the unequal bin widths.
        E, w = self.energy_integrand(X_gcm2)
        cdf = np.concatenate([[0.0], np.cumsum(0.5 * (w[1:] + w[:-1]) * np.diff(E))])
        cdf /= cdf[-1]
        return float(np.interp(0.5, cdf, E))

    def visibility_edge_deg(self, threshold, X0=model.VERTICAL_DEPTH_GCM2):
        # Here, we find the zenith angle at which the normalized response drops below the threshold.
        z = np.linspace(0.0, 89.0, 3000)
        below = np.where(self.rel_response_vs_zenith(z, X0) < threshold)[0]
        return float(z[below[0]]) if below.size else float("nan")

    def station_responses(self, dt_utc=None):
        return model.calculate_station_responses(
            dt_utc or model.EVENT_TIME, lambda X0, mu: self.rel_response_at_depth(model.slant_depth(X0, mu)))


def main():
    OUT_DIR.mkdir(exist_ok=True)
    models = {a: AlphaModel(a) for a in ALPHAS}
    X0 = model.VERTICAL_DEPTH_GCM2
    field = model.STATION_RESPONSE_FIELD
    station = {a: {r["abbrev"]: r for r in models[a].station_responses()} for a in ALPHAS}
    day_stations = [s for s, r in station[ALPHAS[0]].items() if r["mu"] > 0]

    lines = [f"Reference vertical depth X0 = {X0:g} g/cm^2, "
             f"beta decay included: {model.INCLUDE_NEUTRON_DECAY}", ""]

    lines += ["(1) Overhead response R_ref (unnormalized; cancels in all ratios)",
              f"{'alpha':>6} | {'R_ref (raw)':>14}"]
    lines += [f"{a:>6.1f} | {models[a].R_ref:>14.4e}" for a in ALPHAS]
    lines.append("")

    lines += ["(2) Median neutron energy of the overhead response integrand",
              f"{'alpha':>6} | {'median E [MeV]':>15}"]
    lines += [f"{a:>6.1f} | {models[a].median_energy(X0):>15.1f}" for a in ALPHAS]
    lines.append("")

    thr = [1e-2, 1e-3, 1e-4, 1e-6, 1e-9, 1e-12]
    lines += ["(3) Solar zenith angle [deg] where R/R_ref falls below threshold",
              f"{'alpha':>6} | " + " | ".join(f"z@{t:>.0e}" for t in thr)]
    for a in ALPHAS:
        lines.append(f"{a:>6.1f} | "
                     + " | ".join(f"{models[a].visibility_edge_deg(t):>8.2f}" for t in thr))
    lines.append("")

    zchecks = [0, 20, 40, 60, 75]
    lines += ["(4) R/R_ref at fixed solar zenith angles",
              f"{'alpha':>6} | " + " | ".join(f"{z:>3d}deg" for z in zchecks)]
    for a in ALPHAS:
        vals = models[a].rel_response_vs_zenith(np.array(zchecks, dtype=float), X0)
        lines.append(f"{a:>6.1f} | " + " | ".join(f"{v:>7.1e}" for v in vals))
    lines.append("")

    lines += [f"(5) Sunlit-station R/R_ref at {model.EVENT_TIME:%Y-%m-%d %H:%M} UTC "
              "(altitude-derived depths)",
              f"{'station':>8} | " + " | ".join(f"a={a:g}" for a in ALPHAS)]
    for s in day_stations:
        lines.append(f"{s:>8} | " + " | ".join(f"{station[a][s][field]:>8.2e}" for a in ALPHAS))

    summary = "\n".join(lines) + "\n"
    (OUT_DIR / "spectral_index_summary.txt").write_text(summary)
    print(summary)

    colors = plt.cm.viridis(np.linspace(0, 0.9, len(ALPHAS)))

    # 1: R/R_ref vs slant depth
    fig, ax = plt.subplots(figsize=FIGSIZE)
    Xg = np.linspace(model.VERTICAL_DEPTH_GCM2, 8000, 600)
    ax.axvline(model.VERTICAL_DEPTH_GCM2, color="0.45", ls=":", lw=1.2, zorder=1)
    for a, c in zip(ALPHAS, colors):
        ax.semilogy(Xg, models[a].rel_response_at_depth(Xg), color=c,
                    label=rf"$\alpha$ = {a:g}", zorder=3)
    ax.set_xlabel(r"Slant atmospheric depth, $X$ (g cm$^{-2}$)")
    ax.set_ylabel(r"Normalized response, $R(X)/R_\mathrm{ref}$")
    ax.set_ylim(1e-16, 2)
    log_axis(ax.yaxis, sparse=True)
    ax.legend(ncol=2, loc="upper right", handlelength=1.8, columnspacing=1.0)
    save(fig, "01_response_vs_depth")

    # 2: R/R_ref vs solar zenith angle
    fig, ax = plt.subplots(figsize=(3.05, 3.2))
    z = np.linspace(0, 88, 800)
    for a, c in zip(ALPHAS, colors):
        ax.semilogy(z, models[a].rel_response_vs_zenith(z, X0), color=c,
                    label=rf"$\alpha$ = {a:g}")
    ax.set_xlabel(r"Solar zenith angle ($^\circ$)")
    ax.set_ylabel(r"Normalized response, $R/R_\mathrm{ref}$")
    ax.set_xlim(0, 88)
    ax.set_ylim(1e-16, 2)
    log_axis(ax.yaxis, sparse=True)
    ax.legend(ncol=2, loc="lower left", handlelength=1.8, columnspacing=1.0)
    save(fig, "02_response_vs_zenith")

    # 3: energy integrand of the overhead response
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for a, c in zip(ALPHAS, colors):
        E, w = models[a].energy_integrand(X0)
        ax.loglog(E, w / np.max(w), color=c, label=rf"$\alpha$ = {a:g}")
    ax.set_xlabel(r"Neutron kinetic energy, $E$ (MeV)")
    ax.set_ylabel("Response integrand (peak-normalized)")
    ax.set_ylim(1e-4, 2)
    log_axis(ax.xaxis)
    log_axis(ax.yaxis)
    ax.legend(ncol=2, loc="lower left", handlelength=1.8, columnspacing=1.0)
    save(fig, "03_energy_integrand")

    # 4: visibility-edge zenith angle vs alpha
    fig, ax = plt.subplots(figsize=(3.05, 3.2))
    for k, t in enumerate([1e-2, 1e-4, 1e-6, 1e-9]):
        edges = [models[a].visibility_edge_deg(t, X0) for a in ALPHAS]
        ax.plot(ALPHAS, edges, color=CB_COLORS[k], marker=CB_MARKERS[k],
                mec="k", label=rf"Threshold $10^{{{int(np.log10(t))}}}$")
    ax.set_xlabel(r"Spectral index, $\alpha$")
    ax.set_ylabel(r"Visibility-edge solar zenith angle ($^\circ$)")
    ax.legend(ncol=1, loc="center", bbox_to_anchor=(0.5, 0.32),
              handlelength=1.8, columnspacing=1.0, labelspacing=0.3)
    save(fig, "04_visibility_edge_vs_alpha")

    # 5: station R/R_ref vs alpha
    fig, ax = plt.subplots(figsize=FIGSIZE)
    for k, s in enumerate(day_stations):
        ax.semilogy(ALPHAS, [station[a][s][field] for a in ALPHAS],
                    color=CB_COLORS[k % len(CB_COLORS)],
                    marker=CB_MARKERS[k % len(CB_MARKERS)], mec="k", label=s)
    ax.set_xlabel(r"Spectral index, $\alpha$")
    ax.set_ylabel("NM64 response relative to overhead")
    log_axis(ax.yaxis, sparse=True)
    ax.set_title(f"{model.EVENT_TIME:%Y-%m-%d %H:%M} UTC", fontsize=12)
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    save(fig, "05_station_response_vs_alpha")


if __name__ == "__main__":
    main()
