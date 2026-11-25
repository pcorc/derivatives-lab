"""Euler-fOU exact discrete variance vs continuous; ensemble MC; Prop 3.1 scaling; V(t) slopes; E8 R^2 on sims."""
import sys, time
import numpy as np
from scipy import special as sp
sys.path.insert(0, r"<scratch>\p6_design\roughvol")
from rvlib import gam, fgn_dh, fou_paths, ols  # noqa: E402

print("== Euler fOU: stationary variance of the discrete scheme vs continuous 1/2 nu^2 Gamma(2H+1) alpha^-2H")
def var_euler_stationary(H, nu, alpha, dt, kmax=2_000_000):
    a = alpha * dt
    rho = 1 - a
    k = np.arange(kmax)
    g = gam(k, H)
    s = g[0] + 2 * np.sum(g[1:] * rho ** k[1:])
    return nu ** 2 * dt ** (2 * H) * s / (1 - rho ** 2)
def var_euler_at(H, nu, alpha, dt, n):
    a = alpha * dt
    b = (1 - a) ** np.arange(n)
    from scipy import linalg
    col = gam(np.arange(n), H)
    return nu ** 2 * dt ** (2 * H) * b @ linalg.matmul_toeplitz((col, col), b)
for H in (0.14, 0.30):
    for alpha in (0.05, 0.5):
        vc = 0.5 * 0.09 * sp.gamma(2 * H + 1) * alpha ** (-2 * H)
        out = []
        for dt in (1.0, 0.1, 0.01):
            vd = var_euler_stationary(H, 0.3, alpha, dt)
            out.append(f"dt={dt}: {vd:.6f} ({vd/vc-1:+.4%})")
        print(f"H={H} alpha={alpha}: continuous {vc:.6f}; Euler stationary " + "; ".join(out))
# ensemble MC at a late fixed time
H, alpha, dt = 0.30, 0.5, 0.05
n = int(40 / dt)
vd_n = var_euler_at(H, 0.3, alpha, dt, n)
rng = np.random.default_rng(2024)
X = fou_paths(int(n * dt), H, 0.3, 0.0, alpha, 0.0, rng, steps_per_day=int(1 / dt), n_paths=4000)
xe = X[:, -1]
v = xe.var(ddof=1)
print(f"ensemble MC H={H} alpha={alpha} dt={dt} t={n*dt}: exact discrete Var at step n={vd_n:.6f}, "
      f"continuous={0.5*0.09*sp.gamma(2*H+1)*alpha**(-2*H):.6f}, MC={v:.6f} SE~{v*np.sqrt(2/3999):.6f} z={(v-vd_n)/(v*np.sqrt(2/3999)):+.2f}")

print("== Prop 3.1: sup_t |X_t - X_0 - nu W_t| on T=3500 days (common fGn), H=.14, nu=.3, X0=m")
rng = np.random.default_rng(5)
dW = fgn_dh(3500, 0.14, rng)[0]
W = np.concatenate([[0], np.cumsum(dW)])
for alpha in (5e-4, 5e-5, 5e-6, 0.0):
    X = np.empty(3501); X[0] = -5.0
    for i in range(3500):
        X[i + 1] = X[i] + 0.3 * dW[i] + alpha * (-5.0 - X[i])
    print(f"alpha={alpha}: sup dist={np.max(np.abs(X - X[0] - 0.3 * W)):.3e}")

print("== V(t) slope: RFSV daily sims (H=.14 nu=.3 m=X0=-5 alpha=5e-4 T=3500), RV=sigma^2, overlapping windows t=1..100")
def vt_slope(rv, tmax=100):
    cs = np.concatenate([[0.0], np.cumsum(rv)])
    ts = np.arange(1, tmax + 1)
    V = np.array([np.var(cs[t:] - cs[:-t], ddof=1) for t in ts])
    return ols(np.log(ts), np.log(V))[0][1]
sl = []
for s in range(10):
    X = fou_paths(3500, 0.14, 0.3, -5.0, 5e-4, -5.0, np.random.default_rng(400 + s))[0][1:]
    sl.append(vt_slope(np.exp(2 * X)))
print("RFSV slopes:", np.round(sl, 3), "mean", np.mean(sl).round(3), "range", np.min(sl).round(3), np.max(sl).round(3))
sl_iid = [vt_slope(np.exp(np.random.default_rng(800 + s).normal(-10, 1.0, 3500))) for s in range(200)]
sl_iid_g = [vt_slope(np.random.default_rng(1800 + s).normal(1.0, 0.2, 3500)) for s in range(200)]
print(f"iid lognormal (sd log 1) slopes: mean {np.mean(sl_iid):.4f} sd {np.std(sl_iid, ddof=1):.4f} min {np.min(sl_iid):.4f} max {np.max(sl_iid):.4f}")
print(f"iid gaussian slopes: mean {np.mean(sl_iid_g):.4f} sd {np.std(sl_iid_g, ddof=1):.4f} min {np.min(sl_iid_g):.4f} max {np.max(sl_iid_g):.4f}")

print("== E8 on sims: empirical autocov of log sigma vs D^2H (D=1..100), R^2 and slope/(-1/2 nu^2)")
r2s, sls = [], []
for s in range(20):
    x = fou_paths(3500, 0.14, 0.3, -5.0, 5e-4, -5.0, np.random.default_rng(600 + s))[0][1:]
    z = x - x.mean()
    D = np.arange(1, 101)
    acv = np.array([np.mean(z[:-d] * z[d:]) for d in D])
    b, se, r2 = ols(D ** 0.28, acv)
    r2s.append(r2); sls.append(b[1] / (-0.5 * 0.09))
print(f"R2 min {np.min(r2s):.4f} median {np.median(r2s):.4f}; slope ratio mean {np.mean(sls):.3f} sd {np.std(sls,ddof=1):.3f}")
r2l = []
for s in range(20):
    x = fou_paths(3500, 0.14, 0.3, -5.0, 5e-4, -5.0, np.random.default_rng(600 + s))[0][1:]
    z = x - x.mean()
    D = np.arange(1, 101)
    acv = np.array([np.mean(z[:-d] * z[d:]) for d in D])
    ok = acv > 0
    r2l.append(ols(np.log(D[ok]), np.log(acv[ok]))[2])
print(f"(log-log alternative R2 median {np.median(r2l):.4f})")

print("== fracdiff d=0.4 of simulated log sigma: share of ACF lags 1..50 outside Bartlett bands")
def fracdiff(x, d=0.4):
    n = x.size
    pi = np.empty(n); pi[0] = 1.0
    for j in range(1, n):
        pi[j] = pi[j - 1] * (j - 1 - d) / j
    return np.array([pi[: t + 1] @ x[t::-1] for t in range(n)])
def acf(x, L):
    z = x - x.mean()
    return np.array([z[:-k] @ z[k:] for k in range(1, L + 1)]) / (z @ z)
out_lev, out_fd = [], []
for s in range(5):
    x = fou_paths(3500, 0.14, 0.3, -5.0, 5e-4, -5.0, np.random.default_rng(700 + s))[0][1:]
    e = fracdiff(x)[100:]
    a = acf(e, 50)
    se = np.sqrt((1 + 2 * np.concatenate([[0], np.cumsum(a[:-1] ** 2)])) / e.size)
    out_fd.append(np.mean(np.abs(a) > 1.96 * se))
    al = acf(x, 50)
    out_lev.append(al[[0, 9, 49]])
print("fracdiff share outside bands per seed:", np.round(out_fd, 3), "; level ACF at lags 1,10,50:", np.round(out_lev, 3).tolist())
