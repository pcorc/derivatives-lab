import numpy as np
from math import log, sqrt, exp
from scipy.special import ndtr
from scipy import optimize

def zx(z, rho):
    if abs(z) < 1e-7:
        return 1.0 - rho*z/2 + (2 - 3*rho*rho)*z*z/12
    s = sqrt(1 - 2*rho*z + z*z)
    x = log((s + z - rho)/(1 - rho)) if z >= -1 else log((1 + rho)/(s - z + rho))
    return z / x

def hagan(K, F, T, a, b, rho, nu):
    fk = F*K
    L = log(F/K)
    fkb = fk**((1-b)/2)
    z = nu/a*fkb*L
    den = fkb*(1 + (1-b)**2/24*L*L + (1-b)**4/1920*L**4)
    corr = 1 + ((1-b)**2/24*a*a/fk**(1-b) + rho*b*nu*a/(4*fkb) + (2-3*rho*rho)/24*nu*nu)*T
    return a/den*zx(z, rho)*corr

def atm(F, T, a, b, rho, nu):
    return hagan(F, F, T, a, b, rho, nu)

def black(F, K, T, r, s, right="call"):
    d1 = (log(F/K) + 0.5*s*s*T)/(s*sqrt(T)); d2 = d1 - s*sqrt(T)
    c = exp(-r*T)*(F*ndtr(d1) - K*ndtr(d2))
    return c if right == "call" else c - exp(-r*T)*(F - K)

def bvega(F, K, T, r, s):
    d1 = (log(F/K) + 0.5*s*s*T)/(s*sqrt(T))
    return exp(-r*T)*F*exp(-0.5*d1*d1)/sqrt(2*np.pi)*sqrt(T)

def bdelta(F, K, T, r, s, right="call"):
    d1 = (log(F/K) + 0.5*s*s*T)/(s*sqrt(T))
    return exp(-r*T)*(ndtr(d1) if right == "call" else ndtr(d1) - 1)

def risks(F, K, T, r, a, b, rho, nu, right="call"):
    sB = hagan(K, F, T, a, b, rho, nu)
    V = black(F, K, T, r, sB, right)
    vB = bvega(F, K, T, r, sB)
    hF, ha, hr, hn = 1e-4*F, 1e-4*a, 1e-4, 1e-4
    dsdF = (hagan(K, F+hF, T, a, b, rho, nu) - hagan(K, F-hF, T, a, b, rho, nu))/(2*hF)
    dsda = (hagan(K, F, T, a+ha, b, rho, nu) - hagan(K, F, T, a-ha, b, rho, nu))/(2*ha)
    datm_dF = (atm(F+hF, T, a, b, rho, nu) - atm(F-hF, T, a, b, rho, nu))/(2*hF)
    datm_da = (atm(F, T, a+ha, b, rho, nu) - atm(F, T, a-ha, b, rho, nu))/(2*ha)
    bd = bdelta(F, K, T, r, sB, right)
    d_alpha = bd + vB*dsdF
    d_atm = d_alpha + vB*dsda*(-datm_dF/datm_da)
    d_bart = d_alpha + vB*dsda*rho*nu/F**b
    dVda = vB*dsda
    v_hagan = dVda/datm_da
    v_prop = vB*sB/atm(F, T, a, b, rho, nu)
    Vr = lambda rr: black(F, K, T, r, hagan(K, F, T, a, b, rr, nu), right)
    Vn = lambda nn: black(F, K, T, r, hagan(K, F, T, a, b, rho, nn), right)
    rr = (Vr(rho+hr) - Vr(rho-hr))/(2*hr); nr = (Vn(nu+hn) - Vn(nu-hn))/(2*hn)
    return dict(sB=sB, V=V, black=bd, alpha=d_alpha, atm=d_atm, bart=d_bart, v_hagan=v_hagan, v_black=vB,
                v_alpha=dVda, v_prop=v_prop, rho_risk=rr, nu_risk=nr)

def alpha_from_atm(s_atm, F, T, b, rho, nu):
    c3 = (1-b)**2*T/(24*F**(2-2*b)); c2 = rho*b*nu*T/(4*F**(1-b)); c1 = 1 + (2-3*rho*rho)*nu*nu*T/24
    c0 = -s_atm*F**(1-b)
    return np.roots([c3, c2, c1, c0]), (c3, c2, c1, c0)

def held_atm_risks(F, K, T, r, a, b, rho, nu, right="call"):
    s_atm = atm(F, T, a, b, rho, nu)
    def solve(rr, nn):
        g = lambda al: atm(F, T, al, b, rr, nn) - s_atm
        return optimize.brentq(g, a*0.5, a*1.5, xtol=1e-16)
    h = 1e-4
    Vr = lambda rr: black(F, K, T, r, hagan(K, F, T, solve(rr, nu), b, rr, nu), right)
    Vn = lambda nn: black(F, K, T, r, hagan(K, F, T, solve(rho, nn), b, rho, nn), right)
    return (Vr(rho+h)-Vr(rho-h))/(2*h), (Vn(nu+h)-Vn(nu-h))/(2*h)

if __name__ == "__main__":
    S1 = (100.0, 1.0, 0.03, 0.2, 1.0, -0.5, 0.5); S2 = (0.05, 2.0, 0.0, 0.03, 0.5, -0.3, 0.4)
    for name, (F, T, r, a, b, rho, nu), Ks in (("S1", S1, (80., 100., 120.)), ("S2", S2, (.04, .05, .06))):
        for K in Ks:
            d = risks(F, K, T, r, a, b, rho, nu)
            print(name, K, {k: round(v, 12) for k, v in d.items()})
            print("   atm-held rho/nu risks", held_atm_risks(F, K, T, r, a, b, rho, nu))
            dp = risks(F, K, T, r, a, b, rho, nu, "put")
            print("   put deltas", dp["black"], dp["alpha"], dp["atm"], dp["bart"], " call-put alpha:", d["alpha"]-dp["alpha"], exp(-r*T))
    F, T, r, a, b, rho, nu = S2
    print("S2 atm", repr(atm(F, T, a, b, rho, nu)))
    for m in (1-1e-4, 1-1e-6, 1+1e-6, 1+1e-4):
        print("  near-ATM", m, repr(hagan(F*m, F, T, a, b, rho, nu)))
    roots, c = alpha_from_atm(atm(F, T, a, b, rho, nu), F, T, b, rho, nu)
    print("cubic", c, roots)
    print("symmetry", repr(hagan(80., 100., 1., .2, 1., 0., .3)), repr(hagan(125., 100., 1., .2, 1., 0., .3)))
    # SB-G8 gamma, theta at S1 K 100 alpha-fixed
    F, T, r, a, b, rho, nu = S1
    hF = 1e-4*F
    g = (risks(F+hF, 100., T, r, a, b, rho, nu)["alpha"] - risks(F-hF, 100., T, r, a, b, rho, nu)["alpha"])/(2*hF)
    hT = 1e-5
    th = -(black(F, 100., T+hT, r, hagan(100., F, T+hT, a, b, rho, nu)) - black(F, 100., T-hT, r, hagan(100., F, T-hT, a, b, rho, nu)))/(2*hT)
    print("S1 K100 gamma", g, "theta", th, "price", risks(F, 100., T, r, a, b, rho, nu)["V"])
