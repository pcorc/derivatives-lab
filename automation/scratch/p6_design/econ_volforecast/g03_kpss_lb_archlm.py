"""G03: KPSS (asymptotic table by MC), Ljung-Box and ARCH-LM hand examples (two implementations each)
and Monte Carlo size checks. numpy/scipy only."""
import numpy as np
from scipy import stats

# ---------------- KPSS
KPSS_TABLE = {"c": ([0.347, 0.463, 0.574, 0.739], [0.10, 0.05, 0.025, 0.01]),
              "ct": ([0.119, 0.146, 0.176, 0.216], [0.10, 0.05, 0.025, 0.01])}


def kpss(x, reg="c", lags=0):
    x = np.asarray(x, float)
    n = x.size
    if reg == "c":
        e = x - x.mean()
    else:
        W = np.column_stack([np.ones(n), np.arange(1, n + 1, dtype=float)])
        b, *_ = np.linalg.lstsq(W, x, rcond=None)
        e = x - W @ b
    s = e @ e
    for i in range(1, lags + 1):
        s += 2.0 * (1.0 - i / (lags + 1.0)) * (e[i:] @ e[:-i])
    s /= n
    S = np.cumsum(e)
    eta = (S @ S) / n**2
    stat = eta / s
    crit, pv = KPSS_TABLE[reg]
    p = np.interp(stat, crit, pv)  # decreasing p in stat; np.interp needs ascending x
    return stat, p


def kpss_loop(x, reg="c", lags=0):
    n = len(x)
    if reg == "c":
        m = sum(x) / n
        e = [xi - m for xi in x]
    else:
        tt = np.arange(1, n + 1, dtype=float)
        tb, xb = tt.mean(), np.mean(x)
        b1 = np.sum((tt - tb) * (x - xb)) / np.sum((tt - tb) ** 2)
        b0 = xb - b1 * tb
        e = [x[i] - b0 - b1 * tt[i] for i in range(n)]
    g = [sum(e[t] * e[t - j] for t in range(j, n)) / n for j in range(lags + 1)]
    lrv = g[0] + 2 * sum((1 - j / (lags + 1)) * g[j] for j in range(1, lags + 1))
    S, acc = 0.0, 0.0
    for t in range(n):
        acc += e[t]
        S += acc * acc
    return S / n**2 / lrv


xh = np.sin(np.arange(1, 41) * 0.7) + 0.05 * np.arange(1, 41)
for reg in ("c", "ct"):
    for L in (0, 2, 4):
        s1, p1 = kpss(xh, reg, L)
        s2 = kpss_loop(xh, reg, L)
        print(f"KPSS hand ({reg}, lags={L}): stat {s1:.12f} loop {s2:.12f} interp p {p1:.4f}")

# MC of the asymptotic table (iid N(0,1), lags = 0 -> long-run variance = variance)
rng = np.random.default_rng([20261124, 31])
T, B, NB = 1000, 2000, 50
for reg in ("c", "ct"):
    st = []
    for _ in range(NB):
        X = rng.standard_normal((B, T))
        if reg == "c":
            E = X - X.mean(1, keepdims=True)
        else:
            W = np.column_stack([np.ones(T), np.arange(1, T + 1, dtype=float)])
            Q, _ = np.linalg.qr(W)
            E = X - (X @ Q) @ Q.T
        S = np.cumsum(E, axis=1)
        st.append(np.einsum("ij,ij->i", S, S) / T**2 / (np.einsum("ij,ij->i", E, E) / T))
    st = np.concatenate(st)
    M = st.size
    crit, pv = KPSS_TABLE[reg]
    for c, p in zip(crit, pv):
        emp = np.mean(st > c)
        print(f"KPSS {reg} T={T} M={M}: P(eta>{c}) MC {emp:.4f} (se {np.sqrt(emp*(1-emp)/M):.4f}) table {p}")

# Hobijn-Franses-Ooms (1998) automatic bandwidth as used by statsmodels nlags="auto"
def hfo_lags(e):
    n = e.size
    covlags = int(np.power(n, 2.0 / 9.0))
    s0 = e @ e / n
    s1 = 0.0
    for i in range(1, covlags + 1):
        rp = (e[i:] @ e[: n - i]) / (n / 2.0)
        s0 += rp
        s1 += i * rp
    shat = s1 / s0
    g = 1.1447 * np.power(shat * shat, 1.0 / 3.0)
    return int(g * np.power(n, 1.0 / 3.0))


print("HFO auto lags on hand series (c):", hfo_lags(xh - xh.mean()))


# ---------------- Ljung-Box / Box-Pierce
def ljung_box(x, h, model_df=0):
    x = np.asarray(x, float)
    n = x.size
    d = x - x.mean()
    den = d @ d
    rho = np.array([(d[k:] @ d[:-k]) / den for k in range(1, h + 1)])
    Q = n * (n + 2) * np.sum(rho**2 / (n - np.arange(1, h + 1)))
    BP = n * np.sum(rho**2)
    return Q, stats.chi2.sf(Q, h - model_df), BP, stats.chi2.sf(BP, h - model_df), rho


def ljung_box_corr(x, h):
    x = np.asarray(x, float)
    n = x.size
    d = x - x.mean()
    full = np.correlate(d, d, mode="full")[n - 1:] / (d @ d)
    Q = 0.0
    for k in range(1, h + 1):
        Q += full[k] ** 2 / (n - k)
    return n * (n + 2) * Q


xl = np.cos(np.arange(1, 51) * 1.3) + 0.3 * np.sin(np.arange(1, 51) * 0.2)
for h in (1, 5, 10):
    Q, p, BP, pbp, rho = ljung_box(xl, h)
    print(f"LB hand h={h}: Q {Q:.12f} (corr-impl {ljung_box_corr(xl, h):.12f}) p {p:.6e}  BP {BP:.10f} p {pbp:.6e}")
print("rho_1..3 hand:", ljung_box(xl, 3)[4])


# ---------------- ARCH-LM (Engle 1982): e^2 on const + q lags; LM = nobs_reg * R^2
def arch_lm(e, q):
    e2 = np.asarray(e, float) ** 2
    n = e2.size
    y = e2[q:]
    X = np.column_stack([np.ones(n - q)] + [e2[q - i:n - i] for i in range(1, q + 1)])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    u = y - X @ b
    R2 = 1 - (u @ u) / np.sum((y - y.mean()) ** 2)
    nobs = n - q
    LM = nobs * R2
    F = (R2 / q) / ((1 - R2) / (nobs - q - 1))
    return LM, stats.chi2.sf(LM, q), F, stats.f.sf(F, q, nobs - q - 1), nobs


def arch_lm_normal_eq(e, q):
    e2 = np.asarray(e, float) ** 2
    n = e2.size
    y = e2[q:]
    X = np.column_stack([np.ones(n - q)] + [e2[q - i:n - i] for i in range(1, q + 1)])
    b = np.linalg.solve(X.T @ X, X.T @ y)
    yhat = X @ b
    R2 = np.sum((yhat - y.mean()) ** 2) / np.sum((y - y.mean()) ** 2)
    return (n - q) * R2


eh = np.sin(np.arange(1, 61) * 0.9) * (1 + 0.5 * np.cos(np.arange(1, 61) * 0.15))
for q in (1, 4):
    LM, p, F, pF, nobs = arch_lm(eh, q)
    print(f"ARCH-LM hand q={q}: LM {LM:.12f} (normal-eq {arch_lm_normal_eq(eh, q):.12f}) p {p:.6e} F {F:.10f} pF {pF:.6e} nobs {nobs}")

# ---------------- MC size checks (iid normal): LB(10) and ARCH-LM(5) at 5%
rng = np.random.default_rng([20261124, 32])
R, T = 4000, 1000
rej_lb = rej_lm = rej_lm_F = 0
for _ in range(R):
    z = rng.standard_normal(T)
    rej_lb += ljung_box(z, 10)[1] < 0.05
    LM, p, F, pF, _n = arch_lm(z, 5)
    rej_lm += p < 0.05
    rej_lm_F += pF < 0.05
for name, r in (("LB(10)", rej_lb), ("ARCH-LM(5) chi2", rej_lm), ("ARCH-LM(5) F", rej_lm_F)):
    f = r / R
    print(f"size {name}: {f:.4f} (se {np.sqrt(.05*.95/R):.4f}) nominal 0.05")
