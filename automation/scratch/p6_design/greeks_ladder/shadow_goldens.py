"""Shadow Greeks goldens (GV-05) and the trailing spot-vol beta estimator. numpy/scipy only."""
import numpy as np
import bsm_oracle as O

# ---------------- closed forms vs total derivatives along sigma(S)
S0, K, T, r, q, s0 = 100.0, 100.0, 0.25, 0.05, 0.02, 0.20
for cp in (1, -1):
    for beta in (-0.8, -2.0, 0.5):
        g = O.greeks(S0, K, T, r, s0, q, cp)
        d_sh = float(g["delta"] + beta / S0 * g["vega"])
        g_sh = float(g["gamma"] + 2 * beta / S0 * g["vanna"] + (beta / S0) ** 2 * g["volga"])
        lin = lambda S: O.bs(S, K, T, r, s0 + beta * (S - S0) / S0, q, cp)
        lg = lambda S: O.bs(S, K, T, r, s0 + beta * np.log(S / S0), q, cp)
        h = 1e-3
        fd1 = float((lin(S0 + h) - lin(S0 - h)) / (2 * h))
        fd2 = float((lin(S0 + h) - 2 * lin(S0) + lin(S0 - h)) / h ** 2)
        fd2_log = float((lg(S0 + h) - 2 * lg(S0) + lg(S0 - h)) / h ** 2)
        print(f"cp {cp:+d} beta {beta:+.1f}: delta {float(g['delta']):.10f} vega {float(g['vega']):.8f} "
              f"vanna {float(g['vanna']):.8f} volga {float(g['volga']):.8f} gamma {float(g['gamma']):.10f}")
        print(f"     delta_sh {d_sh:.10f} (FD lin {fd1:.10f}, diff {d_sh - fd1:+.2e}); gamma_sh {g_sh:.10f} "
              f"(FD lin {fd2:.10f}, diff {g_sh - fd2:+.2e}); log-form FD {fd2_log:.10f} vs gamma_sh - beta*vega/S^2 "
              f"{g_sh - beta * float(g['vega']) / S0 ** 2:.10f}")

# ---------------- GV-05: eta coefficient includes Volga*(s/S)*dS*eta
# expand V(S0+dS, s0 + beta dS/S0 + eta) to 2nd order; the dS*eta coefficient
cp, beta = 1, -0.8
g = O.greeks(S0, K, T, r, s0, q, cp)
coef_true = float(g["vanna"] + beta / S0 * g["volga"])
f = lambda dS, eta: O.bs(S0 + dS, K, T, r, s0 + beta * dS / S0 + eta, q, cp)
h, e = 1e-2, 1e-4
mixed = float((f(h, e) - f(h, -e) - f(-h, e) + f(-h, -e)) / (4 * h * e))
print(f"\nGV-05 dS*eta coefficient: vanna + (s/S) volga = {coef_true:.8f}, FD = {mixed:.8f}; spec's vanna alone = {float(g['vanna']):.8f}")

# ---------------- trailing beta (rolling OLS with intercept), point-in-time
rng = np.random.default_rng(12345)
n, w, beta_true = 1000, 60, -0.8
ret = 0.01 * rng.standard_normal(n)
eta = 0.005 * rng.standard_normal(n)
dsig = 0.0002 + beta_true * ret + eta            # small drift (intercept)


def trailing_beta(x, y, w, min_obs=None):
    min_obs = w if min_obs is None else min_obs
    out = np.full(x.size, np.nan)
    for t in range(x.size):
        lo = max(0, t - w + 1)
        xs, ys = x[lo:t + 1], y[lo:t + 1]
        if xs.size < min_obs:
            continue
        xm = xs - xs.mean()
        out[t] = np.dot(xm, ys - ys.mean()) / np.dot(xm, xm)
    return out


b = trailing_beta(ret, dsig, w)
print("\ntrailing beta: first valid index", int(np.flatnonzero(np.isfinite(b))[0]), "(w-1 =", w - 1, ")")
valid = b[np.isfinite(b)]
se_th = 0.005 / (0.01 * np.sqrt(w - 2))
print(f"  mean {valid.mean():.4f}, sd {valid.std():.4f} (theory approx {se_th:.4f}); max |b - s|/se_th "
      f"{np.max(np.abs(valid - beta_true)) / se_th:.2f}")
# exact recovery when eta = 0
b0 = trailing_beta(ret, 0.0002 + beta_true * ret, w)
print("  noiseless max |b - s| =", np.nanmax(np.abs(b0 - beta_true)))
# future perturbation invariance at t0
t0 = 500
ret2, dsig2 = ret.copy(), dsig.copy()
ret2[t0 + 1:] *= 3.0
dsig2[t0 + 1:] += 0.05
b2 = trailing_beta(ret2, dsig2, w)
print("  future-perturbation: max |b[:t0+1] - b2[:t0+1]| =", np.nanmax(np.abs(b[:t0 + 1] - b2[:t0 + 1])),
      "; b[t0+1] changed by", abs(b[t0 + 1] - b2[t0 + 1]))
# a full-sample (look-ahead) beta for contrast
xm = ret - ret.mean()
print("  full-sample beta", np.dot(xm, dsig - dsig.mean()) / np.dot(xm, xm))

# ---------------- shadow gamma on a strike lattice: sign of corr(Gamma_sh, Gamma) across strikes
Ks = np.linspace(80, 120, 41)
g = O.greeks(S0, Ks, 30 / 365, r, s0, q, 1)
for beta in (-0.8, -2.0, -4.0):
    gsh = g["gamma"] + 2 * beta / S0 * g["vanna"] + (beta / S0) ** 2 * g["volga"]
    print(f"beta {beta}: corr(Gamma_sh, Gamma) over K 80..120 (tau 30/365) = {np.corrcoef(gsh, g['gamma'])[0, 1]:.4f}; "
          f"min Gamma_sh {gsh.min():.5f} at K={Ks[np.argmin(gsh)]:.1f}")
