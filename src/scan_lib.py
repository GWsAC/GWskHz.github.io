"""Helpers for the parameter scan: root-find the central DM pressure that gives a target DM fraction."""

import numpy as np, sys, json
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eos_nuclear import PiecewisePolytrope
from twofluid import *
from scipy.optimize import brentq
EOS = {"SLy": GeoNuclear(PiecewisePolytrope("SLy")), "APR4": GeoNuclear(PiecewisePolytrope("APR4")), "MPA1": GeoNuclear(PiecewisePolytrope("MPA1")), "H4": GeoNuclear(PiecewisePolytrope("H4"))}
def solve_f(nuc, dm, rho_cB, f_target, lo=-14, hi=0):
    PBc = nuc.P_of_rho(rho_cB)
    def run(lx): return solve(nuc, dm, PBc, 10**lx * PBc, rmax=1e10)
    def g(lx):
        o = run(lx); return np.log10(o["M_D"]/o["M"]) - np.log10(f_target)
    if g(lo) > 0 or g(hi) < 0: return None
    lx = brentq(g, lo, hi, xtol=1e-6)
    return run(lx) | {"logx": lx}
def task(args):
    eos, A, rho, f = args
    try:
        o = solve_f(EOS[eos], BosonEOS(A_gcm3=A), rho, f) if f > 0 else solve(EOS[eos], BosonEOS(A_gcm3=A), EOS[eos].P_of_rho(rho), 0.0)
    except Exception as e:
        o = {"error": str(e)}
    if o is None: o = {"error": "bracket"}
    return dict(eos=eos, A_gcm3=A, rho_cB=rho, f_target=f, **{k: (float(v) if v is not None and not isinstance(v, str) else v) for k, v in o.items()})

def resolve(args):
    eos, A, rho, f, logx = args
    nuc = EOS[eos]; dm = BosonEOS(A_gcm3=A)
    try:
        if f == 0: o = solve(nuc, dm, nuc.P_of_rho(rho), 0.0)
        elif np.isfinite(logx): o = solve(nuc, dm, nuc.P_of_rho(rho), 10**logx * nuc.P_of_rho(rho), rmax=1e10) | {"logx": logx}
        else: o = solve_f(nuc, dm, rho, f)
    except Exception as e:
        o = {"error": str(e)}
    if o is None: o = {"error": "no bracket"}
    return dict(eos=eos, A_gcm3=A, rho_cB=rho, f_target=f, **{k: (float(v) if v is not None and not isinstance(v, str) else v) for k, v in o.items()})
