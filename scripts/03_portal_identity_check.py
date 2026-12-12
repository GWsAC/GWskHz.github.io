"""Numerical check of the exact portal identity g_hss = m^2 O_eta / (2 v) (Eq. g3exact, Appendix A).

The full neutral-scalar potential of Eq. (35) of Lan & Long (2006) is differentiated by finite differences in
extended precision (numpy.longdouble; the potential is quartic, so central differences with h = 1 GeV are exact
up to round-off). For random couplings, every CP-even eigenstate's coupling to s^2 is compared with the identity.

Usage: python scripts/03_portal_identity_check.py
Writes output/portal_identity_check.csv. Runtime: about 1 minute.
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "output"); os.makedirs(OUT, exist_ok=True)
LD = np.longdouble
VW = 246.22

def V(x, p):
    """Neutral part of the potential. x = (xi_eta, zeta_eta, xi_rho, zeta_rho, xi_chi, zeta_chi,
    xi'_eta, zeta'_eta, xi'_chi, zeta'_chi); eta^0 has vev v, rho^0 vev u, chi^0 vev w."""
    v, u, w = (LD(p[k]) for k in "vuw"); L = {k: LD(a) for k, a in p["lam"].items()}
    m1, m2, m3 = (LD(a) for a in p["mu2"])
    xe, ze, xr, zr, xc, zc, xpe, zpe, xpc, zpc = (LD(a) for a in x)
    two = LD(2)
    e0 = (v + xe, ze); ep = (xpe, zpe); r0 = (u + xr, zr); c0 = (xpc, zpc); cp = (w + xc, zc)
    ab2 = lambda a: (a[0]**2 + a[1]**2) / two
    dot = lambda a, b: ((a[0]*b[0] + a[1]*b[1]) / two, (a[0]*b[1] - a[1]*b[0]) / two)   # a^* b
    ee = ab2(e0) + ab2(ep); rr = ab2(r0); cc = ab2(c0) + ab2(cp)
    ce = tuple(dot(c0, e0)[i] + dot(cp, ep)[i] for i in range(2))   # chi^dagger eta (neutral parts)
    # rho^dagger eta and rho^dagger chi have no neutral overlap, so the lambda_7 and lambda_9 terms vanish here
    return (m1*ee + m2*rr + m3*cc + L[1]*ee**2 + L[2]*rr**2 + L[3]*cc**2 + ee*(L[4]*rr + L[5]*cc)
            + L[6]*rr*cc + L[8]*(ce[0]**2 + ce[1]**2) + L[10]*(2*ce[0])**2)

def mu2(p):
    """mu_i^2 from the minimum conditions [Eq. (38) of Lan & Long 2006]."""
    v, u, w = p["v"], p["u"], p["w"]; L = p["lam"]
    return (-(L[1]*v**2 + L[4]*u**2/2 + L[5]*w**2/2),
            -(L[2]*u**2 + L[4]*v**2/2 + L[6]*w**2/2),
            -(L[3]*w**2 + L[5]*v**2/2 + L[6]*u**2/2))

E = np.eye(10); EVEN = [0, 2, 4]; S = 7          # s = zeta'_eta
def analyse(p, h=1.0):
    p["mu2"] = mu2(p); f = lambda dx: V(dx, p)
    H = lambda i, j: float((f(E[i]*h + E[j]*h) - f(E[i]*h - E[j]*h) - f(-E[i]*h + E[j]*h) + f(-E[i]*h - E[j]*h)) / (4*h*h))
    Me = np.array([[H(i, j) for j in EVEN] for i in EVEN])
    me2, O = np.linalg.eigh(Me)
    d2s = lambda dx: (f(dx + E[S]*h) - 2*f(dx) + f(dx - E[S]*h)) / (h*h)
    ga = np.array([float((d2s(E[k]*h) - d2s(-E[k]*h)) / (2*h)) / 2 for k in EVEN])    # V ⊃ g_a xi_a s^2
    return me2, O, ga @ O

rng = np.random.default_rng(11)
rows = []
for _ in range(200):
    L = {i: rng.uniform(-3, 3) for i in range(1, 11)}; L[8] = 1e-9
    v = rng.uniform(30, 240); u = np.sqrt(VW**2 - v**2); w = rng.uniform(800, 5000)
    me2, O, g = analyse(dict(v=v, u=u, w=w, lam=L))
    for k in range(3):
        if abs(me2[k]) > 1e2:
            rows.append(dict(v=v, w=w, m2=me2[k], O_eta=O[0, k], g_num=g[k], g_identity=me2[k]*O[0, k]/(2*v)))
d = pd.DataFrame(rows)
d["rel_dev"] = (d.g_num - d.g_identity) / np.maximum(np.abs(d.g_identity), 1.0)
d.to_csv(os.path.join(OUT, "portal_identity_check.csv"), index=False)
print(f"{len(d)} eigenstates: median |rel. dev.| = {np.median(np.abs(d.rel_dev)):.1e}, "
      f"95th percentile = {np.percentile(np.abs(d.rel_dev), 95):.1e}")

# benchmark of Lan & Long (2006): lambda_1 = lambda_5 = lambda_6 = 1, lambda_4 = 2, u = v = 175 GeV
L = {i: 1.0 for i in range(1, 11)}; L[4] = 2.0; L[8] = 1e-9; L[10] = 0.0
me2, O, g = analyse(dict(v=175.0, u=175.0, w=3000.0, lam=L))
print("2006 benchmark (w = 3 TeV): CP-even masses =", np.round(np.sqrt(np.abs(me2)), 1), "GeV")
