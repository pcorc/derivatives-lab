"""G10: RNG-free ADF goldens (n/c/ct, fixed lags and AIC/BIC/t-stat autolag on a common sample, then the
chosen lag refit on its full sample), EG on a deterministic pair. Same MacKinnon tables as g02."""
import numpy as np
from scipy.stats import norm
from g02_tables import crit, pval   # tables only (no MC)

t = np.arange(1, 201, dtype=float)
inc = np.sin(1.7 * t) + 0.3 * np.cos(0.4 * t) + 0.05 * np.sin(0.05 * t * t)
y = np.cumsum(inc)                      # unit-root-like deterministic series, n = 200


def adf_design(x, lags, reg, nobs_override=None):
    dx = np.diff(x)
    nobs = dx.size - lags if nobs_override is None else nobs_override
    end = dx.size
    start = end - nobs
    cols = [x[start:end]]                     # y_{t-1}
    for i in range(1, lags + 1):
        cols.append(dx[start - i:end - i])
    if reg in ("c", "ct"):
        cols.append(np.ones(nobs))
    if reg == "ct":
        cols.append(np.arange(1, nobs + 1, dtype=float))
    return np.column_stack(cols), dx[start:end]


def ols(Z, yy):
    b, *_ = np.linalg.lstsq(Z, yy, rcond=None)
    e = yy - Z @ b
    n, k = Z.shape
    s2 = e @ e / (n - k)
    cov = s2 * np.linalg.inv(Z.T @ Z)
    return b, np.sqrt(np.diag(cov)), e @ e, n, k


def adf(x, lags, reg):
    Z, yy = adf_design(x, lags, reg)
    b, se, ssr, n, k = ols(Z, yy)
    stat = b[0] / se[0]
    return stat, n, float(pval(stat, reg, 1)), crit(reg, 1, n)


def autolag(x, maxlag, reg, method):
    nobs_common = np.diff(x).size - maxlag
    ic = {}
    tvals = {}
    for L in range(0, maxlag + 1):
        Z, yy = adf_design(x, L, reg, nobs_override=nobs_common)
        b, se, ssr, n, k = ols(Z, yy)
        llf = -n / 2 * (np.log(2 * np.pi) + np.log(ssr / n) + 1)
        ic[L] = (-2 * llf + 2 * k) if method == "AIC" else (-2 * llf + k * np.log(n))
        tvals[L] = b[L] / se[L] if L > 0 else np.nan     # t of the last lagged difference
    if method in ("AIC", "BIC"):
        return min(ic, key=ic.get), ic
    for L in range(maxlag, 0, -1):                       # general-to-specific
        if abs(tvals[L]) >= norm.ppf(0.95):
            return L, tvals
    return 0, tvals


n = y.size
maxlag = int(np.ceil(12 * (n / 100) ** 0.25))
print("n", n, "maxlag ceil(12 (n/100)^(1/4)) =", maxlag)
for reg in ("n", "c", "ct"):
    for L in (0, 2):
        s, nobs, p, cv = adf(y, L, reg)
        print(f"ADF {reg} lags={L}: stat {s:.12f} nobs {nobs} p {p:.8f} crit {{{', '.join(f'{k}: {v:.6f}' for k,v in cv.items())}}}")
    for m in ("AIC", "BIC", "t-stat"):
        best, _ = autolag(y, maxlag, reg, m)
        s, nobs, p, cv = adf(y, best, reg)
        print(f"   autolag {m}: usedlag {best} -> stat {s:.12f} nobs {nobs} p {p:.8f}")

# EG on a deterministic pair: x = y (above), z = 2 + 1.5 x + stationary wiggle
w = 0.8 * np.sin(0.9 * t) + 0.4 * np.cos(2.3 * t)
z = 2.0 + 1.5 * y + w
X = np.column_stack([np.ones(n), y])
b, *_ = np.linalg.lstsq(X, z, rcond=None)
u = z - X @ b
for L in (0, 1):
    Zd, yy = adf_design(u, L, "n")
    bb, se, *_ = ols(Zd, yy)
    st = bb[0] / se[0]
    print(f"EG lags={L}: beta {b[1]:.12f} stat {st:.12f} p(N=2,c) {float(pval(st, 'c', 2)):.6e} "
          f"crit(N=2, nobs-1={n-1}) {{{', '.join(f'{k}: {v:.6f}' for k,v in crit('c', 2, n - 1).items())}}}")
