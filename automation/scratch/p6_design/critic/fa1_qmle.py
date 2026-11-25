"""Feasibility probe: contract VF4 QMLE (SLSQP natural params, RMS-scaled, ftol=1e-10, maxiter=500,
objective = +inf on non-finite) -- convergence flags with sum vs mean objective, scipy versions;
robust vs non-robust SE recovery coverage on independent_seeds-style generators. No dlab import."""
import sys, time
import numpy as np
import scipy
from scipy import optimize, signal
from scipy.stats import norm

print("numpy", np.__version__, "scipy", scipy.__version__)


def backcast(x):
    tau = min(75, x.size)
    w = 0.94 ** np.arange(tau)
    w /= w.sum()
    return float(np.sum(x[:tau] ** 2 * w))


def sig2(x, om, a, g, b, bc):
    e2 = np.concatenate([[bc], x[:-1] ** 2])
    neg = np.concatenate([[0.5 * bc], x[:-1] ** 2 * (x[:-1] < 0)])
    s, _ = signal.lfilter([1.0], [1.0, -b], om + a * e2 + g * neg, zi=[b * bc])
    return s


def terms(x, th, gjr):
    if gjr:
        om, a, g, b = th
    else:
        om, a, b = th
        g = 0.0
    s = sig2(x, om, a, g, b, backcast(x))
    return -0.5 * (np.log(2 * np.pi) + np.log(s) + x ** 2 / s)


def simulate(rng, om, a, g, b, n, burn=500):
    z = rng.standard_normal(n + burn)
    s2 = om / (1 - a - 0.5 * g - b)
    e = np.empty(n + burn)
    for t in range(n + burn):
        e[t] = np.sqrt(s2) * z[t]
        s2 = om + (a + g * (e[t] < 0)) * e[t] ** 2 + b * s2
    return e[burn:]


def qmle(r, gjr, objective="sum", ftol=1e-10, use_inf=True):
    s = float(np.sqrt(np.mean(r ** 2)))
    x = r / s
    n = x.size

    def f(th):
        v = terms(x, th, gjr)
        if not np.all(np.isfinite(v)):
            return np.inf if use_inf else 1e10
        val = -np.sum(v)
        return val / n if objective == "mean" else val
    if gjr:
        bounds = [(1e-12, None), (0, 1), (-1, 1), (0, 1)]
        A = np.array([[0, 1, 0.5, 1], [0, 1, 1, 0]])
        cons = [optimize.LinearConstraint(A[0:1], -np.inf, 1 - 1e-6),
                optimize.LinearConstraint(A[1:2], 0, np.inf)]
    else:
        bounds = [(1e-12, None), (0, 1), (0, 1)]
        cons = [optimize.LinearConstraint(np.array([[0, 1, 1]]), -np.inf, 1 - 1e-6)]
    starts = []
    for P in (0.90, 0.97, 0.995):
        for sh in (0.05, 0.10, 0.20):
            a = sh * P
            b = P - a
            om = 1 - P
            starts.append(np.array([om, a, 0.0, b]) if gjr else np.array([om, a, b]))
            if gjr:
                starts.append(np.array([om, a / 2, a, P - 1.5 * a]))
    lls = [f(t) for t in starts]
    order = np.argsort(lls)[:2]
    best = None
    for i in order:
        res = optimize.minimize(f, starts[i], method="SLSQP", bounds=bounds, constraints=cons,
                                options={"ftol": ftol, "maxiter": 500})
        if best is None or (res.success and (not best.success or res.fun < best.fun)):
            best = res
    th = best.x.copy()
    th[0] *= s * s
    return th, best, s, x


def ses(x, th_scaled, gjr):
    k = th_scaled.size
    h = 1e-4 * np.maximum(np.abs(th_scaled), 1e-3)
    f = lambda t: np.sum(terms(x, t, gjr))
    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ei[i] = h[i]
            ej = np.zeros(k); ej[j] = h[j]
            H[i, j] = H[j, i] = (f(th_scaled + ei + ej) - f(th_scaled + ei - ej)
                                 - f(th_scaled - ei + ej) + f(th_scaled - ei - ej)) / (4 * h[i] * h[j])
    Hi = np.linalg.inv(-H)
    G = np.column_stack([(terms(x, th_scaled + np.eye(k)[i] * h[i], gjr)
                          - terms(x, th_scaled - np.eye(k)[i] * h[i], gjr)) / (2 * h[i]) for i in range(k)])
    Vr = Hi @ (G.T @ G) @ Hi
    return np.sqrt(np.diag(Hi)), np.sqrt(np.diag(Vr))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "conv"
    if mode == "conv":
        rng = np.random.default_rng(0)
        r = simulate(rng, 1e-6, 0.08, 0.0, 0.90, 5000)
        for obj in ("sum", "mean"):
            for ftol in (1e-10, 1e-12):
                t0 = time.time()
                th, res, s, x = qmle(r, False, obj, ftol)
                print(f"GARCH obj={obj} ftol={ftol:g}: success={res.success} status={res.status} "
                      f"msg={res.message!r} nit={res.nit} th={th} ({time.time()-t0:.2f}s)")
        rng = np.random.default_rng(1)
        r = simulate(rng, 1e-6, 0.03, 0.09, 0.90, 5000)
        for obj in ("sum", "mean"):
            th, res, s, x = qmle(r, True, obj, 1e-10)
            print(f"GJR obj={obj}: success={res.success} msg={res.message!r} nit={res.nit} th={th}")
        # failure counts over many seeds
        for obj in ("sum", "mean"):
            fails = []
            for sd in range(40):
                r = simulate(np.random.default_rng(100 + sd), 1e-6, 0.08, 0.0, 0.90, 5000)
                th, res, s, x = qmle(r, False, obj, 1e-10)
                if not res.success:
                    fails.append((sd, res.message))
            print(f"GARCH 40 seeds obj={obj}: not-success {len(fails)}: {fails[:3]}")
    elif mode == "cover":
        true = np.array([1e-6, 0.08, 0.90])
        zr, zn = [], []
        ss = np.random.SeedSequence(20261122).spawn(60)
        t0 = time.time()
        for child in ss:
            r = simulate(np.random.default_rng(child), *true[:2], 0.0, true[2], 5000)
            th, res, s, x = qmle(r, False, "mean", 1e-10)
            th_s = th.copy(); th_s[0] /= s * s
            nr, rb = ses(x, th_s, False)
            D = np.array([s * s, 1, 1])
            zn.append((th - true) / (nr * D)); zr.append((th - true) / (rb * D))
        zn, zr = np.array(zn), np.array(zr)
        zb = norm.ppf(1 - 0.01 / 6)
        print(f"60 seeds in {time.time()-t0:.1f}s; zB(3,.01)={zb:.3f}")
        for nm, Z in (("nonrobust", zn), ("robust", zr)):
            print(nm, "2SE cover", np.mean(np.abs(Z) <= 2, axis=0), "zB joint", np.mean(np.all(np.abs(Z) <= zb, axis=1)),
                  "max|z|", np.abs(Z).max(axis=0).round(2))
        print("first 3 (independent_seeds(3)) robust z:", zr[:3].round(2))
