"""Portal coupling g3 needed for Omega h^2 = 0.12 (Section 2.4): freeze-in from h -> ss, dark thermalization,
then entropy-conserving cannibal phase and 4->2 freeze-out. The 4->2 rate is varied by a factor 16 either way.

Usage: python scripts/04_relic_portal.py
Writes output/relic_portal_requirement.csv. Runtime: a few minutes.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np, pandas as pd
from scipy.optimize import brentq
import dark_boltzmann as db

OUT = os.path.join(HERE, "..", "output"); os.makedirs(OUT, exist_ok=True)

def omega(m, g3, lam1=1.0, sv_scale=1.0):
    R, Y_fi = db.energy_yield(m, g3)                  # energy injected by freeze-in, down to T = 5 GeV
    orig = db.sv3
    db.sv3 = lambda mm, ll: orig(mm, ll) * sv_scale
    try:
        sol, r, Tp_of, T_start = db.cannibal(m, lam1, R)
    finally:
        db.sv3 = orig
    return db.omega_h2(np.exp(sol.y[0, -1]), m), db.omega_h2(Y_fi, m)

rows = []
for m in [0.0156, 0.0165, 0.0174]:
    for scale in [1.0, 1 / 16, 16.0]:
        lg = brentq(lambda l: np.log(omega(m, 10**l, sv_scale=scale)[0] / 0.12), -10.5, -7)
        g3 = 10**lg; om_fi = omega(m, g3, sv_scale=scale)[1]
        rows.append(dict(m_MeV=m*1e3, sv3_scale=scale, g3_GeV=g3, lam_hs_equiv=2*g3/246.22,
                         Omega_pure_freezein=om_fi))
        print(f"m = {m*1e3:.1f} MeV, <sigma v^3> x {scale:g}: g3 = {g3:.2e} GeV (lambda_hs = {2*g3/246.22:.1e})")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "relic_portal_requirement.csv"), index=False)
