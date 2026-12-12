"""Binary tidal deformability of GW170817 and the limit f_max on the DM fraction (Section 3.4, Eq. fmax).

For each scanned (EOS, A, f), Lambda(M) is interpolated on the stable branch and Lambda-tilde is computed for
chirp mass 1.186 Msun with m1 = 1.365-1.60 Msun (same f in both stars); the smallest value over the mass
ratio is compared with Lambda-tilde <= 720. f_max(A) is then fitted as a power law and mapped to (m, sigma/m).

Usage: python scripts/06_tidal_limits.py            # uses the paper's scan in data/
       python scripts/06_tidal_limits.py --own      # uses output/scan_*.csv from script 05
Writes output/fmax_vs_A_3eos.csv and output/lambda_tilde_table.csv.
"""
import os, sys, glob, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np, pandas as pd
from scipy.optimize import brentq
from twofluid import A_from_m_sigma, A_331, sigma_over_m_331

DATA = os.path.join(HERE, "..", "data"); OUT = os.path.join(HERE, "..", "output"); os.makedirs(OUT, exist_ok=True)
MC, LT_MAX = 1.186, 720.0          # Abbott et al. 2019 (PRX 9, 011001): chirp mass, 90% low-spin upper limit

def load(own):
    files = sorted(glob.glob(os.path.join(OUT, "scan_*.csv"))) if own else \
            [os.path.join(DATA, "scan_SLy_APR4.csv"), os.path.join(DATA, "scan_MPA1.csv")]
    files = [f for f in files if not f.endswith("_quick.csv")]
    sc = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return sc[sc.error.isna()] if "error" in sc else sc

def lam_tilde(m1, m2, L1, L2):
    return 16/13 * ((m1 + 12*m2)*m1**4*L1 + (m2 + 12*m1)*m2**4*L2) / (m1 + m2)**5

def fmax_of(g, col, lim):
    g = g[g.f > 0].sort_values("f"); ok = g[col].values <= lim
    if ok.all(): return np.inf
    if not ok[0]: return g.f.values[0]
    i = np.argmax(~ok)
    return 10**np.interp(np.log10(lim), np.log10(g[col].values[i-1:i+1]), np.log10(g.f.values[i-1:i+1]))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--own", action="store_true"); args = ap.parse_args()
    sc = load(args.own)
    m2_of = lambda m1: brentq(lambda m2: (m1*m2)**0.6/(m1 + m2)**0.2 - MC, 0.5, m1)
    pairs = [(m1, m2_of(m1)) for m1 in np.linspace(1.365, 1.60, 12)]
    rows = []
    for (eos, A, f), g in sc.groupby(["eos", "A_gcm3", "f_target"]):
        g = g.sort_values("rho_cB"); g = g.iloc[: g.M.values.argmax() + 1]
        if g.M.min() > 1.15 or g.M.max() < 1.6: continue
        L = lambda M: 10**np.interp(M, g.M, np.log10(g.Lambda))
        LT = [lam_tilde(m1, m2, L(m1), L(m2)) for m1, m2 in pairs]
        rows.append(dict(eos=eos, A_gcm3=A, f=f, Lt_min=min(LT), Lt_eq=LT[0], L14=L(1.4)))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(OUT, "lambda_tilde_table.csv"), index=False)
    print("Pure neutron stars, Lambda-tilde (equal masses):",
          t[t.f == 0].groupby("eos").Lt_eq.first().round(0).to_dict())
    lim = pd.DataFrame([dict(eos=e, A_gcm3=A, f_max_Lt=fmax_of(g, "Lt_min", LT_MAX))
                        for (e, A), g in t.groupby(["eos", "A_gcm3"])])
    lim.to_csv(os.path.join(OUT, "fmax_vs_A_3eos.csv"), index=False)
    print("\nf_max = F (m/10 MeV)^a [(sigma/m)/(1 cm2/g)]^b:")
    for e, g in lim.groupby("eos"):
        g = g[np.isfinite(g.f_max_Lt) & (g.f_max_Lt > 1e-7)]
        p = np.polyfit(np.log10(g.A_gcm3), np.log10(g.f_max_Lt), 1)
        F = 10**np.polyval(p, np.log10(A_from_m_sigma(0.010, 1.0)))
        resid = np.abs(np.log10(g.f_max_Lt) - np.polyval(p, np.log10(g.A_gcm3))).max()
        print(f"  {e:5s}: F = {F:.2e}, a = {2.5*p[0]:.2f}, b = {-0.5*p[0]:.2f}  (max residual {resid:.2f} dex)")
    print("\n3-3-1 benchmark (lambda_1 = 1), interpolated f_max:")
    for m in [0.0156, 0.0165, 0.0174]:
        A = A_331(m); vals = []
        for e in ["SLy", "APR4", "MPA1"]:
            g = lim[lim.eos == e].sort_values("A_gcm3")
            vals.append(f"{e} {10**np.interp(np.log10(A), np.log10(g.A_gcm3), np.log10(g.f_max_Lt)):.2e}")
        print(f"  m = {m*1e3:.1f} MeV (sigma/m = {sigma_over_m_331(m):.2f} cm2/g): " + ", ".join(vals))
