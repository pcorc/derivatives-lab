"""Probe 4: SABR delta conventions and Hagan risks via complex-step derivatives (independent of
any FD bump scheme), plus identities."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sabr_ref import hagan, hagan_atm, black76_c, alpha_from_atm

H = 1e-30
def cs(fun, x):  # complex-step derivative
    return float(np.imag(fun(x + 1j * H)) / H)

def risks(F, K, T, r, a, b, rho, nu, right):
    sB = float(hagan(K, F, T, a, b, rho, nu))
    V = float(np.real(black76_c(F, K, T, r, sB, right)))
    dVdF = cs(lambda x: black76_c(x, K, T, r, sB, right), F)          # sticky-strike (Black) delta
    vegaB = cs(lambda s: black76_c(F, K, T, r, s, right), sB)          # dV/dsigma_B
    dsdF = cs(lambda x: hagan(K, x, T, a, b, rho, nu), F)
    dsda = cs(lambda x: hagan(K, F, T, x, b, rho, nu), a)
    dsdr = cs(lambda x: hagan(K, F, T, a, b, x, nu), rho)
    dsdn = cs(lambda x: hagan(K, F, T, a, b, rho, x), nu)
    datm_dF = cs(lambda x: hagan_atm(x, T, a, b, rho, nu), F)
    datm_da = cs(lambda x: hagan_atm(F, T, x, b, rho, nu), a)
    datm_dr = cs(lambda x: hagan_atm(F, T, a, b, x, nu), rho)
    datm_dn = cs(lambda x: hagan_atm(F, T, a, b, rho, x), nu)
    sATM = hagan_atm(F, T, a, b, rho, nu)
    d_alpha = dVdF + vegaB * dsdF
    dadF_atm = -datm_dF / datm_da
    d_atm = d_alpha + vegaB * dsda * dadF_atm
    d_bart = d_alpha + vegaB * dsda * rho * nu / F**b
    vega_alpha = vegaB * dsda
    vega_hagan = vega_alpha / datm_da                 # per 1.00 of sigma_ATM (exact rescale)
    vega_hagan_apx = vegaB * sB / sATM                # paper's approximation
    rho_risk = vegaB * dsdr                           # alpha fixed
    nu_risk = vegaB * dsdn
    rho_risk_atm = vegaB * (dsdr - dsda * datm_dr / datm_da)   # sigma_ATM held fixed
    nu_risk_atm = vegaB * (dsdn - dsda * datm_dn / datm_da)
    return dict(sigma_B=sB, price=V, delta_black=dVdF, delta_alpha=d_alpha, delta_atm=d_atm,
                delta_bartlett=d_bart, vega_black=vegaB, vega_alpha=vega_alpha, vega_hagan=vega_hagan,
                vega_hagan_apx=vega_hagan_apx, rho_risk=rho_risk, nu_risk=nu_risk,
                rho_risk_atm=rho_risk_atm, nu_risk_atm=nu_risk_atm, dsigma_dF=dsdF)

sets = {
    "S1 equity beta=1: F=100,T=1,r=.03,a=.2,b=1,rho=-.5,nu=.5":
        (100.0, 1.0, 0.03, 0.2, 1.0, -0.5, 0.5),
    "S2 MS-09 rates: F=.05,T=2,r=0,a=.03,b=.5,rho=-.3,nu=.4":
        (0.05, 2.0, 0.0, 0.03, 0.5, -0.3, 0.4),
}
for name, (F, T, r, a, b, rho, nu) in sets.items():
    print("\n" + name)
    Ks = [0.8 * F, F, 1.2 * F]
    for K in Ks:
        for right in ("call", "put"):
            d = risks(F, K, T, r, a, b, rho, nu, right)
            print(f" K={K:.6g} {right}: " + ", ".join(f"{k}={v:.12g}" for k, v in d.items()))
    # parity of deltas
    for K in Ks:
        c = risks(F, K, T, r, a, b, rho, nu, "call"); p = risks(F, K, T, r, a, b, rho, nu, "put")
        print(f" parity K={K:.4g}: " + ", ".join(f"{k}:{c[k]-p[k]-np.exp(-r*T):+.1e}" for k in
              ("delta_black", "delta_alpha", "delta_atm", "delta_bartlett")),
              " vega c-p:", f"{c['vega_hagan']-p['vega_hagan']:+.1e}", f"rho_risk c-p {c['rho_risk']-p['rho_risk']:+.1e}")

# identities
F, T, r = 100.0, 1.0, 0.03
d = risks(F, 90.0, T, r, 0.2, 1.0, -0.5, 0.5, "call")
print("\nbeta=1: delta_atm - delta_alpha =", d["delta_atm"] - d["delta_alpha"])
d = risks(F, 90.0, T, r, 0.2, 1.0, -0.5, 1e-12, "call")
print("beta=1, nu->0: delta_alpha - delta_black =", d["delta_alpha"] - d["delta_black"], " dsigma/dF", d["dsigma_dF"])
d = risks(F, 90.0, T, r, 0.2, 1.0, 0.0, 0.5, "call")
print("rho=0: delta_bartlett - delta_alpha =", d["delta_bartlett"] - d["delta_alpha"])
# vega_hagan at ATM equals vega_black exactly (dsigma_B/dalpha = dsigma_ATM/dalpha at K=F)
d = risks(F, F, T, r, 0.2, 1.0, -0.5, 0.5, "call")
print("ATM: vega_hagan - vega_black =", d["vega_hagan"] - d["vega_black"])
d = risks(0.05, 0.05, 2.0, 0.0, 0.03, 0.5, -0.3, 0.4, "call")
print("ATM S2: vega_hagan - vega_black =", d["vega_hagan"] - d["vega_black"])
# FD check of the complex-step at a central-bump size an implementation would use
F, K, T, r, a, b, rho, nu = 100.0, 80.0, 1.0, 0.03, 0.2, 1.0, -0.5, 0.5
from sabr_ref import black76
def V(F_, a_=a, rho_=rho, nu_=nu):
    return float(black76(F_, K, T, r, float(hagan(K, F_, T, a_, b, rho_, nu_)), "call"))
ref = risks(F, K, T, r, a, b, rho, nu, "call")
for h in (1e-2, 1e-3, 1e-4, 1e-5):
    hF = h * F
    fd = (V(F + hF) - V(F - hF)) / (2 * hF)
    print(f"FD delta_alpha h={h:g}F: err {fd-ref['delta_alpha']:+.2e};", end=" ")
    fdr = (V(F, rho_=rho + h) - V(F, rho_=rho - h)) / (2 * h)
    fdn = (V(F, nu_=nu + h) - V(F, nu_=nu - h)) / (2 * h)
    print(f"rho_risk err {fdr-ref['rho_risk']:+.2e}; nu_risk err {fdn-ref['nu_risk']:+.2e}")
