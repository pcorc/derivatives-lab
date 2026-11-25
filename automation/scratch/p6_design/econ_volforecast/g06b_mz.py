"""G06b: Mincer-Zarnowitz size, OLS-in-levels vs GLS (Patton-Sheppard: proxy/fc on [1/fc, 1]), and
DM Bartlett with a larger lag. True conditional variance as forecast, eps^2 proxy (GARCH data)."""
import numpy as np
from scipy import stats
from vf_oracle import simulate_garch11


def ols_hac(y, X, L):
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, L + 1):
        G = Xu[l:].T @ Xu[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    return b, XtXi @ S @ XtXi


def wald(b, V, b0):
    d = b - b0
    return d @ np.linalg.solve(V, d)


for n in (2000, 10000):
    rng = np.random.default_rng([2026, 64, n])
    R = 400
    L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    rej_ols = rej_gls = 0
    bo, bg = [], []
    for _ in range(R):
        r, s2 = simulate_garch11(1e-6, 0.08, 0.90, n, rng)
        y = r ** 2
        b, V = ols_hac(y, np.column_stack([np.ones(n), s2]), L)
        rej_ols += stats.chi2.sf(wald(b, V, np.array([0.0, 1.0])), 2) < 0.05
        bo.append(b[1])
        bb, VV = ols_hac(y / s2, np.column_stack([1.0 / s2, np.ones(n)]), L)
        rej_gls += stats.chi2.sf(wald(bb, VV, np.array([0.0, 1.0])), 2) < 0.05
        bg.append(bb[1])
    print(f"n={n} L={L} R={R}: MZ-OLS size {rej_ols/R:.3f} (mean b {np.mean(bo):.4f}, median {np.median(bo):.4f});"
          f" MZ-GLS size {rej_gls/R:.3f} (mean b {np.mean(bg):.4f}); se of size {np.sqrt(.05*.95/R):.3f}")

# DM Bartlett with NW94 lags (max(h-1, rule)) on MA(4) differential, n = 200
rng = np.random.default_rng([2026, 65])
R, n = 4000, 200


def dm_bart(d, L, hln_h=None):
    n = d.size
    m = d.mean()
    g = [np.sum((d[k:] - m) * (d[:n - k] - m)) / n for k in range(L + 1)]
    lrv = g[0] + 2 * sum((1 - k / (L + 1)) * g[k] for k in range(1, L + 1))
    s = m / np.sqrt(lrv / n)
    if hln_h:
        h = hln_h
        s *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
        return 2 * stats.t.sf(abs(s), n - 1)
    return 2 * stats.norm.sf(abs(s))


for L in (4, 8, 12):
    rej = 0
    for _ in range(R):
        e = rng.standard_normal(n + 4)
        dd = np.convolve(e, np.ones(5) / np.sqrt(5), mode="valid")[:n]
        rej += dm_bart(dd, L, 5) < 0.05
    print(f"DM Bartlett L={L} (HLN h=5) on MA(4) d, n={n}: size {rej/R:.4f}")
