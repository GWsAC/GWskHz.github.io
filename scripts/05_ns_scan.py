"""Parameter scan of DM-admixed neutron stars (Section 3): for each nuclear EOS, DM EOS parameter A,
baryonic central density and target DM fraction f, solve the two-fluid TOV equations with tidal deformability.

Usage:
  python scripts/05_ns_scan.py --eos SLy APR4 MPA1 --workers 4       # full scan, about 1-2 h on 2 cores per EOS
  python scripts/05_ns_scan.py --eos SLy --quick                      # 3 x 3 x 3 test grid, about 1 minute
  python scripts/05_ns_scan.py --benchmark                            # M-R curves at the 3-3-1 benchmark (Fig. 1, 2)
Writes output/scan_<EOS>.csv or output/mr_curves_331_benchmark.csv.
The paper's own results are in data/ (scan_SLy_APR4.csv, scan_MPA1.csv, mr_curves_331_benchmark.csv).
"""
import os, sys, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
import scan_lib
from twofluid import A_331

OUT = os.path.join(HERE, "..", "output"); os.makedirs(OUT, exist_ok=True)
GEV4 = 1.78266e-24 / 1.97327e-14**3
CM2G = (1 / 1.97327e-14)**2 * 1.78266e-24

def paper_A_grid():
    """The 10 values of A (g/cm^3) used in the paper: 0.2 dex beyond the range m^4/(9 lam),
    lam = sqrt(128 pi m^3 sigma/m), for m = 1-100 MeV and sigma/m = 0.1-10 cm^2/g (a range definition only;
    the physical mapping A(m, sigma/m) is twofluid.A_from_m_sigma)."""
    A = [(m*1e-3)**4 / (9*np.sqrt(128*np.pi*(m*1e-3)**3*s*CM2G)) * GEV4 for m in [1, 3, 10, 30, 100] for s in [0.1, 1, 10]]
    return np.logspace(np.log10(min(A)) - 0.2, np.log10(max(A)) + 0.2, 10)

RHO = {"SLy": np.logspace(14.75, 15.2, 9), "APR4": np.logspace(14.75, 15.2, 9), "MPA1": np.logspace(14.6, 15.05, 9)}
F_GRID = np.logspace(-7, -0.7, 11)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--eos", nargs="+", default=["SLy"], choices=list(RHO))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    a = ap.parse_args()
    if a.benchmark:
        A_b = A_331(0.0165)                              # m = 16.5 MeV, lambda_1 = 1
        jobs = [("SLy", A_b, r, f) for r in np.logspace(14.55, 15.45, 20) for f in [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1]]
        with ProcessPoolExecutor(a.workers) as ex:
            df = pd.DataFrame(list(ex.map(scan_lib.task, jobs, chunksize=4)))
        df.to_csv(os.path.join(OUT, "mr_curves_331_benchmark.csv"), index=False)
        print(f"benchmark A = {A_b:.3e} g/cm3; {len(df)} models written")
        sys.exit()
    A_grid = paper_A_grid()
    for eos in a.eos:
        A_use, rho_use, f_use = A_grid, RHO[eos], F_GRID
        if a.quick:
            A_use, rho_use, f_use = A_grid[[0, 5, 9]], RHO[eos][[0, 4, 8]], F_GRID[[2, 5, 8]]
        jobs = [(eos, A, r, f) for A in A_use for r in rho_use for f in f_use]
        jobs += [(eos, A_use[0], r, 0.0) for r in rho_use]          # pure neutron stars (reference)
        print(f"{eos}: {len(jobs)} models on {a.workers} workers")
        with ProcessPoolExecutor(a.workers) as ex:
            df = pd.DataFrame(list(ex.map(scan_lib.task, jobs, chunksize=4)))
        name = f"scan_{eos}{'_quick' if a.quick else ''}.csv"
        df.to_csv(os.path.join(OUT, name), index=False)
        print(f"  wrote output/{name}; failed models: {df.get('error', pd.Series(dtype=str)).notna().sum()}")
