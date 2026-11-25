"""Probe 1: Hagan formula goldens, ATM limit, z/x(z) stability, alpha cubic (MS-09)."""
import numpy as np
from sabr_ref import hagan, hagan_dec, hagan_atm, atm_cubic, alpha_from_atm, _zx_stable, _zx_naive
from decimal import Decimal as D

np.set_printoptions(precision=15)

# --- MS-09 identity: beta=1, nu=0 -> sigma_B = alpha at all K -------------------------------
K = np.array([0.5, 0.8, 1.0, 1.25, 2.0]) * 100
v = hagan(K, 100.0, 1.0, 0.25, 1.0, -0.4, 0.0)
print("beta=1,nu=0:", v, "max|v-alpha|", np.max(np.abs(v - 0.25)))
# note: nu=0 makes z=0 -> series branch -> 1

# --- MS-09 near-ATM continuity, f=.05,T=2,beta=.5,rho=-.3,nu=.4,alpha=.03 ---------------------
f, T, a, b, rho, nu = 0.05, 2.0, 0.03, 0.5, -0.3, 0.4
atm = hagan_atm(f, T, a, b, rho, nu)
print("ATM formula", repr(atm), " decimal ref at K=f:", hagan_dec(f, f, T, a, b, rho, nu))
for dk in [1e-4, 1e-6, 1e-8, 1e-10, 1e-12, 0.0, -1e-12, -1e-8, -1e-6, -1e-4]:
    Kk = f * (1 + dk)
    st = float(hagan(Kk, f, T, a, b, rho, nu))
    nv = float(hagan(Kk, f, T, a, b, rho, nu, zx=_zx_naive)) if dk != 0 else float('nan')
    ref = hagan_dec(Kk, f, T, a, b, rho, nu)
    print(f"K=f(1{dk:+.0e}) stable {st:.16f} naive {nv:.16f} dec {ref:.16f} "
          f"err_st {st-ref:+.2e} err_naive {nv-ref:+.2e}")
# the MS-09 quoted near-ATM values .136779/.136769/.136769/.136760: try K = f*(1 -+ 1e-3,1e-5)?
for Kk in [0.0499, 0.04999, 0.05001, 0.0501, 0.04999999, 0.05000001]:
    print("K", Kk, f"{float(hagan(Kk, f, T, a, b, rho, nu)):.7f}")

# --- alpha cubic --------------------------------------------------------------------------------
c = atm_cubic(atm, f, T, b, rho, nu)
print("cubic coeffs", c)
al, roots = alpha_from_atm(atm, f, T, b, rho, nu)
print("roots", roots, "selected", repr(al), "err", al - a)

# --- z/x(z) accuracy sweep vs decimal ------------------------------------------------------------
def zx_dec(z, rho):
    z, rho = D(repr(z)), D(repr(rho))
    one = D(1)
    x = (((one - 2 * rho * z + z * z).sqrt() + z - rho) / (one - rho)).ln()
    return float(z / x)

worst_st, worst_nv = {}, {}
for rho_ in [-0.999, -0.7, -0.3, 0.0, 0.3, 0.7, 0.999]:
    for z in [1e-9, -1e-9, 1e-7, 9.99e-7, 1.001e-6, -1.001e-6, 1e-5, -1e-5, 1e-3, -1e-3, 0.1, -0.1, 1.0,
              -1.0, 5.0, -5.0, 30.0, -30.0, -300.0, 300.0, -3000.0]:
        ref = zx_dec(z, rho_)
        st = float(_zx_stable(np.array(z), rho_))
        nv = float(_zx_naive(np.array(z), rho_))
        worst_st[(rho_)] = max(worst_st.get(rho_, 0), abs(st / ref - 1))
        worst_nv[(rho_)] = max(worst_nv.get(rho_, 0), abs(nv / ref - 1) if np.isfinite(nv) else np.inf)
print("max rel err z/x stable:", {k: f"{v:.1e}" for k, v in worst_st.items()})
print("max rel err z/x naive :", {k: f"{v:.1e}" for k, v in worst_nv.items()})
# series cut at 1e-6: truncation error ~ |z|^3 c
for rho_ in [-0.999, 0.0, 0.999]:
    z = 0.999e-6
    print("series vs dec at z=1e-6", rho_, abs(float(_zx_stable(np.array(z), rho_)) / zx_dec(z, rho_) - 1))
