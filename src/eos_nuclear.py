
"""Nuclear-matter EOS: piecewise polytropes of Read, Lackey, Owen & Friedman (2009, PRD 79, 124032).
Units: cgs with pressure and energy density expressed as mass densities (P = p/c^2, eps = e/c^2) in g/cm^3.
Crust: 4-piece SLy fit (Read et al. Table II). Core: 3 pieces (Table III), dividing densities 10^14.7, 10^15.0 g/cm^3.
"""
import numpy as np
C = 2.99792458e10
# crust (K in P/c^2 units, i.e. g/cm^3 * (g/cm^3)^-Gamma), upper rest-mass density of each piece
CRUST = [(6.80110e-9, 1.58425, 2.44034e7),
         (1.06186e-6, 1.28733, 3.78358e11),
         (5.32697e1, 0.62223, 2.62780e12),
         (3.99874e-8, 1.35692, None)]
CORE_PARAMS = {"SLy": (34.384, 3.005, 2.988, 2.851),
               "APR4": (34.269, 2.830, 3.445, 3.348),
               "MPA1": (34.495, 3.446, 3.572, 2.887),
               "H4": (34.669, 2.909, 2.246, 2.144)}
RHO1, RHO2 = 10**14.7, 10**15.0

class PiecewisePolytrope:
    def __init__(self, name):
        logp1, g1, g2, g3 = CORE_PARAMS[name]
        self.name = name
        P1 = 10**logp1 / C**2
        K1 = P1 / RHO1**g1; K2 = P1 / RHO1**g2; K3 = K2 * RHO2**(g2 - g3)
        Kc, Gc, _ = CRUST[3]
        rho_t = (Kc / K1)**(1.0 / (g1 - Gc))          # crust-core joining density
        self.rho_t = rho_t
        Ks = [p[0] for p in CRUST] + [K1, K2, K3]
        Gs = [p[1] for p in CRUST] + [g1, g2, g3]
        rb = [CRUST[0][2], CRUST[1][2], CRUST[2][2], rho_t, RHO1, RHO2]   # upper bounds of pieces 0..5
        self.K, self.G, self.rho_b = np.array(Ks), np.array(Gs), np.array(rb)
        self.P_b = self.K[:-1] * self.rho_b**self.G[:-1]
        a = [0.0]
        for i in range(1, len(Ks)):
            r = rb[i-1]
            eps_prev = (1 + a[i-1]) * r + Ks[i-1] / (Gs[i-1] - 1) * r**Gs[i-1]
            a.append(eps_prev / r - 1 - Ks[i] / (Gs[i] - 1) * r**(Gs[i] - 1))
        self.a = np.array(a)
    def _piece_rho(self, rho):
        return np.searchsorted(self.rho_b, rho)
    def _piece_P(self, P):
        return np.searchsorted(self.P_b, P)
    def P_of_rho(self, rho):
        i = self._piece_rho(rho); return self.K[i] * rho**self.G[i]
    def eps_of_rho(self, rho):
        i = self._piece_rho(rho)
        return (1 + self.a[i]) * rho + self.K[i] / (self.G[i] - 1) * rho**self.G[i]
    def rho_of_P(self, P):
        i = self._piece_P(P); return (P / self.K[i])**(1.0 / self.G[i])
    def eps_of_P(self, P):
        return self.eps_of_rho(self.rho_of_P(P))
    def cs2_of_P(self, P):
        """c_s^2/c^2 = dP/deps = Gamma P / (eps + P)"""
        i = self._piece_P(P)
        return self.G[i] * P / (self.eps_of_P(P) + P)
