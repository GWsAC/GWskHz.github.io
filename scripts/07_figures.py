"""Figures 1-3 of the paper: mr_curves.png, lambda_m.png, allowed_region.png.

Usage: python scripts/07_figures.py            # from the paper's data in data/
       python scripts/07_figures.py --own      # from output/ (scripts 05 --benchmark and 06 first)
Writes the PNGs to output/.
"""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib as mpl
from twofluid import A_from_m_sigma, A_331

DATA = os.path.join(HERE, "..", "data"); OUT = os.path.join(HERE, "..", "output"); os.makedirs(OUT, exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument("--own", action="store_true"); args = ap.parse_args()
SRC = OUT if args.own else DATA

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
SMALL = plt.rcParams["legend.fontsize"]

# ---- Figures 1 and 2: 3-3-1 benchmark, SLy -------------------------------------------------------------
mr = pd.read_csv(os.path.join(SRC, "mr_curves_331_benchmark.csv"))
mr = mr[mr.error.isna()] if "error" in mr else mr
fs = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1]
cols = ["black"] + [mpl.colormaps["Blues"](v) for v in np.linspace(0.35, 0.95, 5)]
flab = {0.0: "no DM", 1e-5: r"$10^{-5}$", 1e-4: r"$10^{-4}$", 1e-3: r"$10^{-3}$", 1e-2: r"$10^{-2}$", 0.1: r"$10^{-1}$"}
def branch(f):
    g = mr[np.isclose(mr.f_target, f)].sort_values("rho_cB"); return g.iloc[: g.M.values.argmax() + 1]

fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.3))
for f, c in zip(fs, cols):
    g = branch(f)
    a.plot(g.R_B, g.M_B, color=c, lw=2.2 if f == 0 else 1.2, ls="-" if f == 0 else (0, (3, 2)), zorder=2 if f == 0 else 3)
    if f > 0: b.plot(g.R_D, g.M, color=c, lw=1.4, label=flab[f])
a.set_xlabel("Baryonic radius $R_B$ (km)"); a.set_ylabel(r"Baryonic mass $M_B$ ($M_\odot$)")
b.set_xlabel("DM halo radius $R_D$ (km)"); b.set_ylabel(r"Total mass $M$ ($M_\odot$)"); b.set_xscale("log")
b.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
a.set_title("Baryonic star: same for every DM fraction"); b.set_title("DM forms a halo around it")
a.text(0.04, 0.05, "no DM (solid) and all\nfractions (dashed) overlap", transform=a.transAxes, ha="left", va="bottom",
       fontsize=SMALL, color="0.35")
b.legend(title="DM fraction", loc="center left", bbox_to_anchor=(1.01, 0.5), handlelength=1.4)
for ax, l in [(a, "a"), (b, "b")]:
    ax.margins(0.04); ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
fig.savefig(os.path.join(OUT, "mr_curves.png")); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.8))
sc_ = dict(zip(fs, cols))
for f in [0.0, 1e-4, 1e-3, 1e-2]:
    g = branch(f); ax.plot(g.M, g.Lambda, color=sc_[f], lw=2.0 if f == 0 else 1.4)
    if f >= 1e-3:
        ax.text(0.62, 10**np.interp(0.62, g.M, np.log10(g.Lambda))*3, f"$f={flab[f][1:-1]}$", color=sc_[f],
                fontsize=SMALL, va="bottom")
g0 = branch(0.0)
ax.annotate(r"no DM and $f=10^{-4}$", xy=(0.8, 10**np.interp(0.8, g0.M, np.log10(g0.Lambda))), xytext=(0.3, 30),
            fontsize=SMALL, va="center", arrowprops=dict(arrowstyle="-", lw=0.6, color="0.3"))
ax.errorbar([1.4], [190], yerr=[[120], [390]], fmt="o", color="0.45", ms=4, capsize=3, zorder=5)
ax.text(1.4, 40, "GW170817", color="0.45", fontsize=SMALL, va="top", ha="center")
ax.text(0.97, 0.97, "3-3-1 benchmark\nm = 16.5 MeV, $\\lambda_1$ = 1", transform=ax.transAxes, ha="right", va="top",
        fontsize=SMALL, color="0.35")
ax.set_yscale("log"); ax.set_xlabel(r"Total mass $M$ ($M_\odot$)"); ax.set_ylabel(r"Tidal deformability $\Lambda$")
ax.yaxis.set_major_locator(mpl.ticker.LogLocator(numticks=12))
ax.set_title(r"A $10^{-3}$ DM halo violates GW170817"); ax.margins(0.04)
fig.savefig(os.path.join(OUT, "lambda_m.png")); plt.close(fig)

# ---- Figure 3: allowed region ---------------------------------------------------------------------------
lim = pd.read_csv(os.path.join(SRC, "fmax_vs_A_3eos.csv"))
fits = {}
for e, g in lim.groupby("eos"):
    g = g[np.isfinite(g.f_max_Lt) & (g.f_max_Lt > 1e-7)]
    fits[e] = np.polyfit(np.log10(g.A_gcm3), np.log10(g.f_max_Lt), 1)
fmax = lambda m, s, e="SLy": 10**np.polyval(fits[e], np.log10(A_from_m_sigma(m, s)))
ms = np.logspace(0, np.log10(60), 120)
scol = {0.1: mpl.colormaps["Blues"](0.45), 1: mpl.colormaps["Blues"](0.7), 10: mpl.colormaps["Blues"](0.95)}
fig, ax = plt.subplots(figsize=(2.85, 2.8))
ax.axvspan(15.6, 17.4, color="0.88", zorder=0)
band = np.array([[fmax(m*1e-3, 1, e) for e in ["SLy", "APR4", "MPA1"]] for m in ms])
ax.fill_between(ms, band.min(1), band.max(1), color=scol[1], alpha=0.25, lw=0)
for s in [0.1, 1, 10]:
    fm = [fmax(m*1e-3, s) for m in ms]; ax.plot(ms, fm, color=scol[s], lw=1.6)
    ax.text(63, fm[-1], f"{s:g} cm$^2$/g", color=scol[s], va="center", fontsize=SMALL)
f331 = [10**np.polyval(fits["SLy"], np.log10(A_331(m*1e-3))) for m in ms]
ax.plot(ms, f331, color="black", lw=1.2, ls="--")
ax.text(4.2, 1.3e-7, r"3-3-1, $\lambda_1$ = 1", color="black", va="bottom", fontsize=SMALL)
ax.text(1.15, 2e-2, "excluded:\n" + r"$\tilde\Lambda > 720$", fontsize=SMALL, color="0.25", va="top")
ax.set_xscale("log"); ax.set_yscale("log")
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
ax.set_xlabel("Boson mass $m$ (MeV)"); ax.set_ylabel(r"Maximum DM fraction $f_{\rm DM}$")
ax.set_title("GW170817 limit on the DM fraction"); ax.set_xlim(1, 60); ax.set_ylim(1e-7, 3e-2)
fig.savefig(os.path.join(OUT, "allowed_region.png")); plt.close(fig)
print("wrote output/mr_curves.png, output/lambda_m.png, output/allowed_region.png")
