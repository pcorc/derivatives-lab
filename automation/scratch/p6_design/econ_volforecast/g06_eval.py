"""G06: forecast-evaluation goldens: QLIKE forms, Diebold-Mariano (uniform / Bartlett, HLN), Mincer-
Zarnowitz with HAC Wald; MC size checks; rolling-origin sanity. numpy/scipy only (vf_oracle for GARCH)."""
import numpy as np
from scipy import stats
from vf_oracle import simulate_garch11, filter_garch11, filter_ewma

np.set_printoptions(precision=12)

# ---------------- QLIKE
def qlike_norm(proxy, fc):
    x = proxy / fc
    return x - np.log(x) - 1.0


def qlike_patton(proxy, fc):
    return proxy / fc + np.log(fc)


p = np.array([1.0e-4, 2.0e-4, 0.5e-4, 3.0e-4])
f1 = np.array([1.2e-4, 1.5e-4, 0.8e-4, 2.0e-4])
f2 = np.array([0.9e-4, 2.5e-4, 0.4e-4, 2.6e-4])
print("QLIKE normalized f1:", qlike_norm(p, f1), " mean", qlike_norm(p, f1).mean())
print("QLIKE normalized f2:", qlike_norm(p, f2), " mean", qlike_norm(p, f2).mean())
d_norm = qlike_norm(p, f1) - qlike_norm(p, f2)
d_pat = qlike_patton(p, f1) - qlike_patton(p, f2)
print("loss differential normalized vs Patton form, max diff:", np.max(np.abs(d_norm - d_pat)))
print("QLIKE(x, x) =", qlike_norm(p, p), " ; QLIKE with proxy 0:", qlike_norm(np.array([0.0]), np.array([1e-4])),
      " Patton form at proxy 0:", qlike_patton(np.array([0.0]), np.array([1e-4])))
print("MSE f1:", np.mean((p - f1) ** 2), " f2:", np.mean((p - f2) ** 2))


# ---------------- Diebold-Mariano
def acov(d, k):
    n = d.size
    m = d.mean()
    return np.sum((d[k:] - m) * (d[:n - k] - m)) / n


def dm(l1, l2, h=1, kernel="uniform", hln=True):
    d = np.asarray(l1, float) - np.asarray(l2, float)
    n = d.size
    L = h - 1
    g0 = acov(d, 0)
    if kernel == "uniform":
        lrv = g0 + 2 * sum(acov(d, k) for k in range(1, L + 1))
    else:
        lrv = g0 + 2 * sum((1 - k / (L + 1)) * acov(d, k) for k in range(1, L + 1))
    stat = d.mean() / np.sqrt(lrv / n)
    if hln:
        stat *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        pval = 2 * stats.t.sf(abs(stat), n - 1)
    else:
        pval = 2 * stats.norm.sf(abs(stat))
    return stat, pval, lrv


def dm_loop(l1, l2, h):
    d = [a - b for a, b in zip(l1, l2)]
    n = len(d)
    m = sum(d) / n
    gam = []
    for k in range(h):
        gam.append(sum((d[t] - m) * (d[t - k] - m) for t in range(k, n)) / n)
    v = gam[0] + 2 * sum(gam[1:])
    return m / (v / n) ** 0.5


t = np.arange(1, 13, dtype=float)
L1 = 1.0 + 0.3 * np.sin(1.7 * t) + 0.05 * t
L2 = 1.0 + 0.25 * np.cos(1.1 * t)
for h in (1, 2, 3):
    for ker in ("uniform", "bartlett"):
        s, pv, v = dm(L1, L2, h, ker, hln=False)
        sh, pvh, _ = dm(L1, L2, h, ker, hln=True)
        print(f"DM hand n=12 h={h} {ker:8s}: lrv {v:.12f} DM {s:.12f} (p_N {pv:.6f})  HLN {sh:.12f} (p_t11 {pvh:.6f})")
    print(f"   loop uniform DM h={h}: {dm_loop(L1, L2, h):.12f}")

# MC size of DM under equal predictive accuracy: two equally good noisy forecasts of an iid proxy, h=1 and h=5
rng = np.random.default_rng([2026, 61])
R, n = 4000, 200
rej = {("uniform", 1, True): 0, ("uniform", 5, True): 0, ("bartlett", 5, True): 0, ("uniform", 5, False): 0}
for _ in range(R):
    e = rng.standard_normal(n + 4)
    # MA(4) loss differential, as from 5-step overlapping forecasts
    d1 = rng.standard_normal(n)
    dd = np.convolve(e, np.ones(5) / np.sqrt(5), mode="valid")[:n]
    for key in rej:
        ker, h, hln = key
        dsr = d1 if h == 1 else dd
        _, pv, lrv = dm(dsr, np.zeros(n), h, ker, hln)
        rej[key] += (pv < 0.05)
for key, v in rej.items():
    print(f"DM size {key}: {v/R:.4f} (nominal .05, se {np.sqrt(.05*.95/R):.4f})")


# ---------------- Mincer-Zarnowitz with HAC Wald
def ols_hac(y, X, L):
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, L + 1):
        G = Xu[l:].T @ Xu[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    return b, XtXi @ S @ XtXi


def mz(proxy, fc, L):
    X = np.column_stack([np.ones(fc.size), fc])
    b, V = ols_hac(proxy, X, L)
    dlt = b - np.array([0.0, 1.0])
    W = dlt @ np.linalg.solve(V, dlt)
    return b, np.sqrt(np.diag(V)), W, stats.chi2.sf(W, 2)


fc_h = np.array([1.0, 1.2, 0.8, 1.5, 1.1, 0.9, 1.3, 1.0, 1.4, 0.7]) * 1e-4
px_h = np.array([0.8, 1.6, 0.5, 2.1, 0.9, 1.2, 1.1, 0.6, 1.9, 0.4]) * 1e-4
for L in (0, 2):
    b, se, W, pw = mz(px_h, fc_h, L)
    print(f"MZ hand (n=10, Bartlett L={L}): a {b[0]:.12e} b {b[1]:.12f} se {se} Wald {W:.10f} p {pw:.6f}")

# MZ size with the TRUE conditional variance as forecast and eps^2 as proxy (GARCH data), h=1
rng = np.random.default_rng([2026, 62])
R = 400
rej = 0
bs = []
for i in range(R):
    r, s2 = simulate_garch11(1e-6, 0.08, 0.90, 2000, rng)
    b, se, W, pw = mz(r ** 2, s2, int(np.floor(4 * (2000 / 100) ** (2 / 9))))
    rej += pw < 0.05
    bs.append(b[1])
print(f"MZ Wald size (true sigma2 vs eps^2, n=2000, NW94 lags): {rej/R:.3f} (nominal .05, se {np.sqrt(.05*.95/R):.3f});"
      f" mean b {np.mean(bs):.4f} sd {np.std(bs):.4f}")

# ---------------- rolling-origin sanity: GARCH (true params, no refit) vs EWMA on GARCH data; H=1 and H=5
rng = np.random.default_rng([2026, 63])
r, s2true = simulate_garch11(1e-6, 0.08, 0.90, 3000, rng)
W0 = 1000
for H in (1, 5):
    origins = np.arange(W0 - 1, r.size - H)          # origin index t: data r[0..t] known
    lg, le = [], []
    P = 0.98
    vbar = 1e-6 / 0.02
    for t0 in origins:
        win = r[t0 - W0 + 1:t0 + 1]                    # trailing window, includes r[t0]
        sg = filter_garch11(win, 1e-6, 0.08, 0.90)
        s_next = 1e-6 + 0.08 * win[-1] ** 2 + 0.90 * sg[-1]
        tv_g = H * vbar + (s_next - vbar) * (1 - P ** H) / (1 - P)
        se_ = filter_ewma(win, 0.94)
        tv_e = H * (0.94 * se_[-1] + 0.06 * win[-1] ** 2)
        proxy = np.sum(r[t0 + 1:t0 + 1 + H] ** 2)
        lg.append(qlike_patton(proxy, tv_g)); le.append(qlike_patton(proxy, tv_e))
    lg, le = np.array(lg), np.array(le)
    s, pv, _ = dm(lg, le, H, "bartlett" if H > 1 else "uniform", hln=True)
    print(f"rolling origin H={H}: n_origins {origins.size}  mean QLIKE(Patton) GARCH {lg.mean():.6f} EWMA {le.mean():.6f}"
          f"  DM(HLN) {s:.3f} p {pv:.4g}")
