"""Follow-ups: fracdiff demeaning effect; V(t) iid slope spread vs N."""
import sys
import numpy as np
sys.path.insert(0, r"<scratch>\p6_design\roughvol")
from rvlib import fou_paths, ols  # noqa: E402


def fracdiff(x, d=0.4):
    n = x.size
    pi = np.empty(n); pi[0] = 1.0
    for j in range(1, n):
        pi[j] = pi[j - 1] * (j - 1 - d) / j
    return np.array([pi[: t + 1] @ x[t::-1] for t in range(n)])


def acf(x, L):
    z = x - x.mean()
    return np.array([z[:-k] @ z[k:] for k in range(1, L + 1)]) / (z @ z)


def bart(a, n):
    return np.sqrt((1 + 2 * np.concatenate([[0], np.cumsum(a[:-1] ** 2)])) / n)


for s in range(5):
    x = fou_paths(3500, 0.14, 0.3, -5.0, 5e-4, -5.0, np.random.default_rng(700 + s))[0][1:]
    for label, y in (("raw (mean -5)", x), ("demeaned", x - x.mean())):
        e = fracdiff(y)
        for burn in (0, 100):
            ee = e[burn:]
            a = acf(ee, 50)
            se = bart(a, ee.size)
            print(f"seed {s} {label:14s} burn={burn:3d}: acf lags1,2,5,10,50={np.round(a[[0,1,4,9,49]],3)} share outside={np.mean(np.abs(a)>1.96*se):.2f}")
# white-noise reference: share outside for iid
sh = []
for s in range(200):
    e = np.random.default_rng(10000 + s).standard_normal(3400)
    a = acf(e, 50)
    sh.append(np.mean(np.abs(a) > 1.96 * bart(a, e.size)))
print(f"iid N=3400: share outside Bartlett bands, lags 1..50: mean {np.mean(sh):.3f}, q95 {np.quantile(sh,.95):.3f}")


def vt_slope(rv, tmax=100):
    cs = np.concatenate([[0.0], np.cumsum(rv)])
    ts = np.arange(1, tmax + 1)
    V = np.array([np.var(cs[t:] - cs[:-t], ddof=1) for t in ts])
    return ols(np.log(ts), np.log(V))[0][1]


for N in (3500, 20000, 100000):
    sl = [vt_slope(np.exp(np.random.default_rng(20000 + s).normal(-10, 1.0, N))) for s in range(100)]
    print(f"iid lognormal N={N}: V(t) slope mean {np.mean(sl):.4f} sd {np.std(sl,ddof=1):.4f} max|1-slope| {np.max(np.abs(np.array(sl)-1)):.4f}")
