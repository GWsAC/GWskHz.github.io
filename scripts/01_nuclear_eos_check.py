"""Validate the nuclear EOSs: maximum mass, R_1.4 and Lambda_1.4 of pure neutron stars (Section 3.3).

Usage: python scripts/01_nuclear_eos_check.py
Writes output/nuclear_eos_check.csv. Runtime: about 1 minute.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np, pandas as pd
from eos_nuclear import PiecewisePolytrope
from twofluid import GeoNuclear, BosonEOS, solve

OUT = os.path.join(HERE, "..", "output"); os.makedirs(OUT, exist_ok=True)
dm_unused = BosonEOS(A_gcm3=1e10)          # no dark matter: central DM pressure 0
rows = []
for name in ["SLy", "APR4", "MPA1", "H4"]:
    nuc = GeoNuclear(PiecewisePolytrope(name))
    curve = []
    for rho in np.logspace(14.45, 15.5, 60):
        o = solve(nuc, dm_unused, nuc.P_of_rho(rho), 0.0)
        curve.append((rho, o["M"], o["R_B"], o["Lambda"]))
    c = np.array(curve)
    i = c[:, 1].argmax(); c = c[: i + 1]                     # stable branch
    R14 = np.interp(1.4, c[:, 1], c[:, 2]); L14 = 10**np.interp(1.4, c[:, 1], np.log10(c[:, 3]))
    rows.append(dict(eos=name, M_max=c[:, 1].max(), R_1p4_km=R14, Lambda_1p4=L14))
    print(f"{name:5s}: M_max = {c[:, 1].max():.3f} Msun, R_1.4 = {R14:.2f} km, Lambda_1.4 = {L14:.0f}")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "nuclear_eos_check.csv"), index=False)
