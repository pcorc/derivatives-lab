"""G4: Heston calibration identifiability (per-slice vs joint) and a small synthetic recovery check.
IV-space residuals, independent pricer (Lewis alpha=1/2, composite GL), brentq IV.
"""
import math
import time
import numpy as np
from scipy.optimize import least_squares
from hlib import heston_call_gl, heston_call_quad, iv_call, bs_vega

TRUE = np.array([2.0, 0.04, 0.5, -0.7, 0.03])   # kappa, theta, xi, rho, v0
NAMES = ("kappa", "theta", "xi", "rho", "v0")
S, r, q = 100.0, 0.03, 0.01
Z = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])


def grid(taus):
    out = []
    for T in taus:
        F = S * math.exp((r - q) * T)
        out.append((T, F * np.exp(Z * 0.2 * math.sqrt(T))))
    return out


def model_iv(p, g, U=250.0, n_panels=250):
    kap, th, xi, rho, v0 = p
    ivs = []
    for T, K in g:
        c = heston_call_gl(S, K, T, r, q, kap, th, xi, rho, v0, U=U, n_panels=n_panels)
        ivs.extend(iv_call(ci, S, ki, T, r, q) for ci, ki in zip(c, K))
    return np.array(ivs)


# accuracy of the light GL rule vs quad at the true params (T = 0.1 short end)
g0 = grid([0.1])
c_l = heston_call_gl(S, g0[0][1], 0.1, r, q, *TRUE, U=250.0, n_panels=250)
c_q = np.array([heston_call_quad(S, k, 0.1, r, q, *TRUE) for k in g0[0][1]])
print("light GL vs quad at T=0.1: max |diff| %.2e" % np.max(np.abs(c_l - c_q)))


def jac(p, g, h=1e-6):
    J = []
    for i in range(5):
        e = np.zeros(5); e[i] = h * max(1.0, abs(p[i]))
        J.append((model_iv(p + e, g) - model_iv(p - e, g)) / (2 * e[i]))
    return np.array(J).T


for label, taus in (("single slice T=0.5", [0.5]), ("single slice T=0.1", [0.1]),
                    ("joint 5 slices T=.1,.25,.5,1,2", [0.1, 0.25, 0.5, 1.0, 2.0])):
    g = grid(taus)
    J = jac(TRUE, g)
    sv = np.linalg.svd(J, compute_uv=False)
    # parameter scaling: relative for positive params, absolute for rho
    scale = np.array([TRUE[0], TRUE[1], TRUE[2], 1.0, TRUE[4]])
    Js = J * scale
    svs = np.linalg.svd(Js, compute_uv=False)
    print(f"\n{label}: n={J.shape[0]} quotes; cond(J) = {sv[0]/sv[-1]:.3e}; cond(J scaled) = {svs[0]/svs[-1]:.3e}")
    for sig_eps in (0.0025, 0.005):
        cov = sig_eps**2 * np.linalg.inv(J.T @ J)
        se = np.sqrt(np.diag(cov))
        rel = se / np.abs(TRUE)
        print(f"   SE at iid IV noise {sig_eps*100:.2f} vol pts: " +
              ", ".join(f"{n} {s:.3g} ({rr*100:.1f}%)" for n, s, rr in zip(NAMES, se, rel)))
    corr = np.linalg.inv(J.T @ J); d = np.sqrt(np.diag(corr)); corr = corr / np.outer(d, d)
    print("   corr(kappa,theta) %.4f corr(kappa,v0) %.4f corr(theta,v0) %.4f corr(xi,rho) %.4f" % (
        corr[0, 1], corr[0, 4], corr[1, 4], corr[2, 3]))

# synthetic recovery (joint), 3 seeds x noise 0.25 vol pt, 2 starts each
LB = np.array([0.01, 1e-4, 0.01, -0.999, 1e-4]); UB = np.array([20.0, 1.0, 3.0, 0.999, 1.0])
g = grid([0.1, 0.25, 0.5, 1.0, 2.0])
iv_true = model_iv(TRUE, g)
starts = [np.array([1.0, 0.06, 0.8, -0.3, 0.05]), np.array([4.0, 0.02, 0.3, -0.9, 0.02])]
t0 = time.time()
for seed in (11, 12, 13):
    rng = np.random.default_rng(seed)
    iv_mkt = iv_true + 0.0025 * rng.standard_normal(iv_true.size)
    best = None
    for x0 in starts:
        res = least_squares(lambda p: model_iv(p, g) - iv_mkt, x0, bounds=(LB, UB), x_scale=np.array([1, .01, .1, .1, .01]),
                            xtol=1e-10, ftol=1e-12, gtol=1e-12, max_nfev=200)
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    rmse = math.sqrt(2 * best.cost / iv_mkt.size)
    J = best.jac; se = np.sqrt(np.diag(np.linalg.inv(J.T @ J))) * rmse
    print(f"seed {seed}: fit {np.round(p, 5)}  RMSE {rmse*100:.3f} vp  |p-true|/SE "
          + " ".join(f"{abs(a-b)/s:.2f}" for a, b, s in zip(p, TRUE, se))
          + f"  rho err {p[3]-TRUE[3]:+.4f}  v0 rel {p[4]/TRUE[4]-1:+.3%}  theta rel {p[1]/TRUE[1]-1:+.3%}")
print(f"recovery wall time {time.time()-t0:.1f}s")
