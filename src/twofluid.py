"""Two-fluid (gravity-only) TOV equations with tidal deformability, geometric units (G = c = 1), lengths in km.

Baryons: eos_nuclear.PiecewisePolytrope (Read et al. 2009).
Dark matter: self-interacting scalar condensate in the strong-coupling limit (Colpi, Shapiro & Wasserman 1986):
    P = A (sqrt(1 + eps/(3A)) - 1)^2 .
Conventions used in the paper (real scalar s, V ⊃ lambda_s s^4 / 4!):
    lambda_C = lambda_s / 4,   A = m^4 / (9 lambda_C) = 4 m^4 / (9 lambda_s),
    sigma    = lambda_s^2 / (128 pi m^2)            (identical particles),
    3-3-1:   lambda_s = 6 lambda_1  ->  A = 2 m^4 / (27 lambda_1).
Use A_from_m_sigma() or A_331() to get A in g/cm^3 and pass it as BosonEOS(A_gcm3=A).
"""
import numpy as np
from scipy.integrate import solve_ivp
G_cgs, C_cgs, MSUN_G = 6.67430e-8, 2.99792458e10, 1.98847e33
KGEO = G_cgs / C_cgs**2 * 1e10          # (g/cm^3) -> km^-2
MSUN_KM = G_cgs * MSUN_G / C_cgs**2 / 1e5
HBARC_CM, GEV_G = 1.97327e-14, 1.78266e-24
GEV4_GCM3 = GEV_G / HBARC_CM**3          # 1 GeV^4 in g/cm^3
CM2G_GEVm3 = (1 / HBARC_CM)**2 * GEV_G   # 1 cm^2/g in GeV^-3

def lam_s_from_sigma(m_GeV, sigma_over_m_cm2g):
    """Real-scalar quartic lambda_s (V ⊃ lambda_s s^4/4!) from sigma = lambda_s^2/(128 pi m^2)."""
    return np.sqrt(128 * np.pi * m_GeV**3 * sigma_over_m_cm2g * CM2G_GEVm3)

def A_from_m_sigma(m_GeV, sigma_over_m_cm2g):
    """Condensate EOS parameter A in g/cm^3 for a real scalar of mass m and cross-section sigma/m."""
    return 4 * m_GeV**4 / (9 * lam_s_from_sigma(m_GeV, sigma_over_m_cm2g)) * GEV4_GCM3

def A_331(m_GeV, lam1=1.0):
    """A in g/cm^3 for the 3-3-1 scalar, lambda_s = 6 lambda_1."""
    return 2 * m_GeV**4 / (27 * lam1) * GEV4_GCM3

def sigma_over_m_331(m_GeV, lam1=1.0):
    """sigma/m in cm^2/g for the 3-3-1 scalar: sigma = 9 lambda_1^2/(32 pi m^2)."""
    return 9 * lam1**2 / (32 * np.pi * m_GeV**3) / CM2G_GEVm3

class BosonEOS:
    """Condensate EOS. Give A_gcm3 directly, or m_GeV with the Colpi coupling lam_C (= lambda_s/4)."""
    def __init__(self, m_GeV=None, lam_C=None, A_gcm3=None):
        if A_gcm3 is None:
            A_gcm3 = m_GeV**4 / (9 * lam_C) * GEV4_GCM3
        self.A = A_gcm3 * KGEO           # geometric, km^-2
    def eps_of_P(self, P):
        return 3 * self.A * ((1 + np.sqrt(P / self.A))**2 - 1)
    def P_of_eps(self, e):
        return self.A * (np.sqrt(1 + e / (3 * self.A)) - 1)**2
    def cs2_of_P(self, P):
        s = 1 + np.sqrt(P / self.A)
        return (s - 1) / (3 * s)
    def eps_plus_P_over_cs2(self, P):     # finite as P -> 0
        s = 1 + np.sqrt(P / self.A)
        e = 3 * self.A * (s**2 - 1)
        return (e + P) * 3 * s / (s - 1) if P > 0 else 0.0

class GeoNuclear:
    """Wraps a cgs PiecewisePolytrope into geometric units."""
    def __init__(self, eos):
        self.e = eos; self.Psurf = eos.P_of_rho(1e4) * KGEO
    def eps_of_P(self, P):
        return self.e.eps_of_P(P / KGEO) * KGEO
    def P_of_rho(self, rho):
        return self.e.P_of_rho(rho) * KGEO
    def eps_plus_P_over_cs2(self, P):
        e = self.eps_of_P(P); return (e + P) / self.e.cs2_of_P(P / KGEO)

def k2_of(C, y):
    """Love number k2 (Hinderer 2008), evaluated in 60-digit decimal arithmetic:
    the closed form cancels catastrophically for C << 1 (dilute DM halos)."""
    from decimal import Decimal as D, getcontext
    getcontext().prec = 60
    C, y = D(repr(float(C))), D(repr(float(y)))
    num = D(8)/5 * C**5 * (1-2*C)**2 * (2 + 2*C*(y-1) - y)
    den = (2*C*(6 - 3*y + 3*C*(5*y-8)) + 4*C**3*(13 - 11*y + C*(3*y-2) + 2*C**2*(1+y))
           + 3*(1-2*C)**2*(2 - y + 2*C*(y-1))*(1-2*C).ln())
    return float(num / den)

def solve(nuc, dm, PBc, PDc, r0=1e-5, rmax=1e8, rtol=1e-8):
    """Returns dict with R_B, R_D (km), M_B, M_D (Msun), M, Lambda, k2. PBc/PDc in km^-2 (0 = absent)."""
    PDsurf = PDc * 1e-14 if PDc > 0 else 0.0
    active = [PBc > 0, PDc > 0]
    def rhs(s, Y):
        r = np.exp(s); PB, PD, mB, mD, y = Y
        eB = nuc.eps_of_P(PB) if active[0] and PB > nuc.Psurf else 0.0
        eD = dm.eps_of_P(PD) if active[1] and PD > 0 else 0.0
        PB_ = PB if eB > 0 else 0.0; PD_ = PD if eD > 0 else 0.0
        m = mB + mD; P = PB_ + PD_; e = eB + eD
        el = 1.0 / (1 - 2*m/r)
        nup = 2 * el * (m + 4*np.pi*r**3*P) / r**2
        term = (nuc.eps_plus_P_over_cs2(PB_) if eB > 0 else 0.0) + (dm.eps_plus_P_over_cs2(PD_) if eD > 0 else 0.0)
        Q = 4*np.pi*el*(5*e + 9*P + term) - 6*el/r**2 - nup**2
        F = el * (1 - 4*np.pi*r**2*(e - P))
        return [-r*(eB+PB_)*nup/2, -r*(eD+PD_)*nup/2, 4*np.pi*r**3*eB, 4*np.pi*r**3*eD,
                -(y**2 + y*F + r**2*Q)]
    evB = lambda s, Y: Y[0] - nuc.Psurf if active[0] else 1.0
    evD = lambda s, Y: Y[1] - PDsurf if active[1] else 1.0
    for ev in (evB, evD): ev.terminal = True; ev.direction = -1
    e0 = (nuc.eps_of_P(PBc) if active[0] else 0) + (dm.eps_of_P(PDc) if active[1] else 0)
    eB0 = nuc.eps_of_P(PBc) if active[0] else 0; eD0 = dm.eps_of_P(PDc) if active[1] else 0
    Y = [PBc, PDc, 4/3*np.pi*r0**3*eB0, 4/3*np.pi*r0**3*eD0, 2.0]
    s = np.log(r0); R = {0: None, 1: None}
    while any(active):
        sol = solve_ivp(rhs, [s, np.log(rmax)], Y, events=[evB, evD], rtol=rtol, atol=[1e-40, 1e-40, 1e-30, 1e-30, 1e-10],
                        method="LSODA")
        if sol.status != 1:
            raise RuntimeError("no surface found: " + sol.message)
        hit = 0 if len(sol.t_events[0]) else 1
        s = sol.t_events[hit][0]; Y = list(sol.y_events[hit][0])
        R[hit] = np.exp(s); active[hit] = False; Y[hit] = 0.0
    Rout = max(v for v in R.values() if v is not None)
    M = Y[2] + Y[3]; C = M / Rout; yR = Y[4]
    k2 = k2_of(C, yR)
    return dict(R_B=R[0], R_D=R[1], R_out=Rout, M_B=Y[2]/MSUN_KM, M_D=Y[3]/MSUN_KM, M=M/MSUN_KM,
                C=C, y=yR, k2=k2, Lambda=2/3*k2/C**5)
