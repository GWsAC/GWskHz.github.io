"""Particle-physics numbers of Section 2: cross-section, mass range, invisible Higgs width,
portal limits (kappa_eta, kappa_V) and free streaming.

Usage: python scripts/02_particle_physics.py
Runtime: a few seconds.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import numpy as np
from scipy.optimize import brentq
import dark_boltzmann as db

HBARC_CM, GEV_G = 1.97327e-14, 1.78266e-24
CM2G = (1 / HBARC_CM)**2 * GEV_G            # 1 cm^2/g in GeV^-3
MH, VW, MT, GAMMA_SM, BR_MAX = 125.1, 246.22, 172.5, 4.1e-3, 0.107

print("== Self-scattering (Section 2.2) ==")
def m_of_sigma(som, pref):                   # sigma/m = pref * lam1^2 / m^3, lam1 = 1, returns MeV
    return (pref / (som * CM2G))**(1 / 3) * 1e3
correct, lan2006 = 9 / (32 * np.pi), 1 / (4 * np.pi)
print(f"ratio Lan2006 / correct cross-section = {lan2006 / correct:.3f}")
lo, hi = 2.05e3 / CM2G, 2.57e4 / CM2G        # their window, converted to cm^2/g
print(f"2006 window {lo:.2f}-{hi:.2f} cm2/g -> m = {m_of_sigma(hi, lan2006):.1f}-{m_of_sigma(lo, lan2006):.1f} MeV "
      f"(their formula), {m_of_sigma(hi, correct):.1f}-{m_of_sigma(lo, correct):.1f} MeV (Eq. sigma331)")
print(f"dwarf window 3.7-5.2 cm2/g -> m = {m_of_sigma(5.2, correct):.1f}-{m_of_sigma(3.7, correct):.1f} MeV")

print("\n== Invisible Higgs decays (Section 2.3) ==")
G_max = BR_MAX / (1 - BR_MAX) * GAMMA_SM
g3_max = np.sqrt(G_max * 8 * np.pi * MH)
k_max = g3_max * 2 * VW / MH**2
print(f"BR < {BR_MAX}: Gamma(h->ss) < {G_max*1e3:.2f} MeV, |g3| < {g3_max:.2f} GeV, kappa_eta < {k_max:.3f}")
print(f"g3 per unit kappa = m_h^2/(2 v_W) = {MH**2/(2*VW):.1f} GeV")
for k in [0.85, 0.95, 1.0, 1.05]:
    g3 = k * MH**2 / (2 * VW); G = g3**2 / (8 * np.pi * MH)
    print(f"  kappa = {k:4.2f}: g3 = {g3:4.1f} GeV, Gamma = {G*1e3:3.0f} MeV, BR_inv = {G/(G+GAMMA_SM):.3f}")

print("\n== Gauge-sector check (Dependence on the quark assignment) ==")
def kV_max(v, eps=k_max):
    """Largest kappa_V = (O_eta v + O_rho u)/v_W for a unit vector h with O_eta <= eps v/v_W."""
    a = v / VW
    return eps * a**2 + np.sqrt(1 - (eps * a)**2) * np.sqrt(1 - a**2)
for nsig in [2, 3]:
    kmin = 1.035 - nsig * 0.031                       # ATLAS 2022: kappa_V = 1.035 +- 0.031
    v = brentq(lambda v: kV_max(v) - kmin, 1.0, VW - 1e-6)
    print(f"  kappa_V > {kmin:.3f} ({nsig} sigma): v < {v:.0f} GeV -> top Yukawa via eta > {np.sqrt(2)*MT/v:.2f}"
          f"  (sqrt(4 pi) = {np.sqrt(4*np.pi):.2f})")

print("\n== Free streaming (Section 2.4) ==")
m, T_fo, x_fo = 0.0165, 2.26e-2, 0.1119            # 4->2 freeze-out at the benchmark (script 04)
for T, lab in [(1e-6, "T = 1 keV"), (0.8e-9, "matter-radiation equality")]:
    a_ratio = (db.gs(T_fo) / db.gs(T))**(1 / 3) * T_fo / T
    v_s = np.sqrt(3 * x_fo / a_ratio**2)
    T_w = (db.gs(T) / 106.75)**(1 / 3) * T; v_w = min(3.151 * T_w / 5.3e-6, 1.0)
    print(f"  {lab}: scalar ~ {v_s:.1e} c, 5.3 keV thermal WDM ~ {v_w:.1e} c")
