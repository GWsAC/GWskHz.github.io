
"""Dark-sector Boltzmann equations for a real scalar s with V ⊃ (lam1/4) s^4 and a Higgs portal g3 h s^2.
Clock: SM temperature T. Variables: Y = n'/s_SM, R = rho'/s_SM. Dark sector in kinetic equilibrium at (T', mu')
(Maxwell-Boltzmann). Sources: h -> s s decays (number 2 Gamma n_h <m/E>, energy Gamma m_h n_h).
Number-changing: 4 -> 2 and 2 -> 4 with <sigma v^3> = sqrt(3) lam_s^4 / (6144 pi m^8), lam_s = 6 lam1,
dn/dt = -<sigma v^3> (n^4 - n^2 n_eq^2)  (threshold amplitude |M| = lam_s^2/m^2).
"""
import numpy as np
from scipy.special import kve
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
MPL, MH = 1.2209e19, 125.1
_T  = np.array([1e4, 200, 100, 30, 10, 3, 1, 0.3, 0.2, 0.15, 0.1, 0.03, 0.01, 1e-3, 3e-4, 1e-4, 1e-7])
_gs = np.array([106.75,106.75,100,90,86.25,75.75,69.0,61.75,40,22,17.25,14.25,10.75,10.75,7.0,3.91,3.91])
_ge = np.array([106.75,106.75,100,90,86.25,75.75,69.0,61.75,40,22,17.25,14.25,10.75,10.75,7.0,3.36,3.36])
def gs(T): return np.interp(np.log(T), np.log(_T[::-1]), _gs[::-1])
def ge(T): return np.interp(np.log(T), np.log(_T[::-1]), _ge[::-1])
def dlngs(T, h=1e-3): return (np.log(gs(T*np.exp(h))) - np.log(gs(T*np.exp(-h))))/(2*h)
def s_SM(T): return 2*np.pi**2/45*gs(T)*T**3
def Hub(T): return np.sqrt(4*np.pi**3*ge(T)/45)*T**2/MPL
def K1oK2(x): return kve(1, x)/kve(2, x)
def mean_E(Tp, m): x = m/Tp; return m*K1oK2(x) + 3*Tp
def ln_neq(Tp, m): x = m/Tp; return np.log(m**2*Tp/(2*np.pi**2)) + np.log(kve(2, x)) - x
def Tprime(Ebar, m):
    d = Ebar/m - 1.0
    if d < 1e-6: return max(d, 1e-30)*m/1.5                 # non-relativistic limit E = m + 3T/2
    if d > 1e6: return Ebar/3.0                              # ultra-relativistic limit
    return brentq(lambda t: mean_E(t, m) - Ebar, 1e-7*m, Ebar, xtol=1e-15*m, rtol=1e-12)
def sv3(m, lam1): lam_s = 6*lam1; return np.sqrt(3)*lam_s**4/(6144*np.pi*m**8)
def solve(m, lam1, g3, T0=2e3, T1=1e-5, number_changing=True, rtol=1e-8):
    G = g3**2/(8*np.pi*MH)*np.sqrt(max(0, 1-4*m**2/MH**2))
    S = sv3(m, lam1)
    def rhs(lnT, y):
        T = np.exp(lnT); lnY, lnR = y; Y, R = np.exp(lnY), np.exp(lnR)
        s = s_SM(T); H = Hub(T); dtdlnT = -(1 + dlngs(T)/3)/H
        xh = MH/T
        if xh < 700:
            pref = G*MH**2*T/(2*np.pi**2)*np.exp(-xh)
            dn_inj = 2*pref*kve(1, xh); drho_inj = pref*MH*kve(2, xh)
        else:
            dn_inj = drho_inj = 0.0
        n = Y*s; Ebar = R/Y; Tp = Tprime(Ebar, m); P = n*Tp
        C = 0.0
        if number_changing:
            lnneq = ln_neq(Tp, m)
            C = -S*n**2*(n**2 - np.exp(2*lnneq))
        dY = (dn_inj + C)/s*dtdlnT
        dR = (-3*H*P + drho_inj)/s*dtdlnT
        return [dY/Y, dR/R]
    y0 = [np.log(1e-40), np.log(1e-40*3*T0)]
    sol = solve_ivp(rhs, [np.log(T0), np.log(T1)], y0, method="LSODA", rtol=rtol, atol=1e-10)
    return sol, G
def omega_h2(Y, m): return 2.742e8*m*Y


def dark_entropy(Tp, m):
    """MB, mu=0: s' = (rho + P)/T' per unit volume, g = 1."""
    lnn = ln_neq(Tp, m); n = np.exp(lnn)
    return n*(mean_E(Tp, m) + Tp)/Tp
def energy_yield(m, g3, T_stop=5.0):
    """rho'/s_SM at T_stop from freeze-in alone (energy is independent of number-changing processes)."""
    sol, G = solve(m, 1.0, g3, T1=T_stop, number_changing=False)
    return np.exp(sol.y[1, -1]), np.exp(sol.y[0, -1])
def cannibal(m, lam1, R_stop, T_stop=5.0, T_end=1e-6):
    """Dark sector in chemical equilibrium after T_stop: r = s'/s_SM conserved; then 4->2 freeze-out."""
    s_stop = s_SM(T_stop); rho = R_stop*s_stop
    Tp0 = (np.pi**2*rho/3)**0.25          # massless MB: rho = 3 T'^4/pi^2 (T' >> m here)
    r = dark_entropy(Tp0, m)/s_stop
    S = sv3(m, lam1)
    def Tp_of(T):
        target = r*s_SM(T)
        return np.exp(brentq(lambda l: np.log(dark_entropy(np.exp(l), m)) - np.log(target), np.log(m*1e-4), np.log(1e4*m + 10*Tp0)))
    def rhs(lnT, y):
        T = np.exp(lnT); s = s_SM(T); H = Hub(T); dtdlnT = -(1 + dlngs(T)/3)/H
        n = np.exp(y[0])*s; neq = np.exp(ln_neq(Tp_of(T), m))
        return [-S*n**2*(n**2 - neq**2)/s*dtdlnT/np.exp(y[0])]
    # start where T'/m ~ 3 (still deep in equilibrium)
    if Tp_of(T_stop)/m <= 3:
        T_start = T_stop
    else:
        T_start = np.exp(brentq(lambda lT: np.log(Tp_of(np.exp(lT))/m/3), np.log(T_end*10), np.log(T_stop)))
    y0 = [ln_neq(Tp_of(T_start), m) - np.log(s_SM(T_start))]
    sol = solve_ivp(rhs, [np.log(T_start), np.log(T_end)], y0, method="Radau", rtol=1e-8, atol=1e-10)
    return sol, r, Tp_of, T_start
