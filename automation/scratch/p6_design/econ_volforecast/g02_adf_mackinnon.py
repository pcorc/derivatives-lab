"""G02: MacKinnon (1994) p-value and (2010) critical-value response surfaces (N=1 'n','c','ct'; N=2
'c' for Engle-Granger), written from the published tables, validated against an independent Monte
Carlo of the Dickey-Fuller t distribution. numpy/scipy only; dlab imported read-only at the end only to
measure the existing statarb _engle_granger."""
import sys
import time
import numpy as np
from scipy.stats import norm

# ---- MacKinnon (2010) finite-sample critical values: b0 + b1/T + b2/T^2 + b3/T^3
CRIT2010 = {
    ("n", 1): {"1%": (-2.56574, -2.2358, -3.627, 0.0), "5%": (-1.94100, -0.2686, -3.365, 31.223),
               "10%": (-1.61682, 0.2656, -2.714, 25.364)},
    ("c", 1): {"1%": (-3.43035, -6.5393, -16.786, -79.433), "5%": (-2.86154, -2.8903, -4.234, -40.040),
               "10%": (-2.56677, -1.5384, -2.809, 0.0)},
    ("ct", 1): {"1%": (-3.95877, -9.0531, -28.428, -134.155), "5%": (-3.41049, -4.3904, -9.036, -45.374),
                "10%": (-3.12705, -2.5856, -3.925, -22.380)},
    ("c", 2): {"1%": (-3.89644, -10.9519, -33.527, 0.0), "5%": (-3.33613, -6.1101, -6.823, 0.0),
               "10%": (-3.04445, -4.2412, -2.720, 0.0)},
}
# ---- MacKinnon (1994) p-value approximation: p = Phi(poly(tau)); small-p below tau_star, large-p above
P1994 = {
    ("n", 1): dict(star=-1.04, mn=-19.04, mx=np.inf, small=(0.6344, 1.2378, 0.032496),
                   large=(0.4797, 0.93557, -0.06999, 0.033066)),
    ("c", 1): dict(star=-1.61, mn=-18.83, mx=2.74, small=(2.1659, 1.4412, 0.038269),
                   large=(1.7339, 0.93202, -0.12745, -0.010368)),
    ("ct", 1): dict(star=-2.89, mn=-16.18, mx=0.70, small=(3.2512, 1.6047, 0.049588),
                    large=(2.5261, 0.61654, -0.37956, -0.060285)),
    ("c", 2): dict(star=-2.62, mn=-18.86, mx=0.92, small=(2.92, 1.5012, 0.039796),
                   large=(2.1945, 0.64695, -0.29198, -0.042377)),
}


def crit(reg, N, T):
    out = {}
    for lev, b in CRIT2010[(reg, N)].items():
        out[lev] = b[0] + b[1] / T + b[2] / T**2 + b[3] / T**3
    return out


def pval(stat, reg, N):
    d = P1994[(reg, N)]
    stat = np.asarray(stat, float)
    poly_s = sum(c * stat**i for i, c in enumerate(d["small"]))
    poly_l = sum(c * stat**i for i, c in enumerate(d["large"]))
    p = np.where(stat <= d["star"], norm.cdf(poly_s), norm.cdf(poly_l))
    p = np.where(stat > d["mx"], 1.0, p)
    p = np.where(stat < d["mn"], 0.0, p)
    return p


# ---- continuity at tau_star and consistency of p(asymptotic crit) with the level
print("== consistency: p-value at the asymptotic critical value (should be the level) ==")
for key in CRIT2010:
    reg, N = key
    for lev, b in CRIT2010[key].items():
        print(key, lev, "tau_inf", b[0], "p", float(pval(b[0], reg, N)))
    d = P1994[key]
    ps = sum(c * d["star"]**i for i, c in enumerate(d["small"]))
    pl = sum(c * d["star"]**i for i, c in enumerate(d["large"]))
    print(key, "jump at tau_star in Phi-arg:", ps - pl, " p:", norm.cdf(ps), norm.cdf(pl))


# ---- Monte Carlo of the DF t statistic (lag 0, iid N(0,1) increments)
def df_tstats(reg, T, B, rng):
    dy = rng.standard_normal((B, T))
    y = np.cumsum(dy, axis=1)
    ylag = np.concatenate([np.zeros((B, 1)), y[:, :-1]], axis=1)  # y_{t-1}, y_0 = 0
    if reg == "n":
        Z, D, k = ylag, dy, 1
    else:
        cols = [np.ones(T)]
        if reg == "ct":
            cols.append(np.arange(1, T + 1, dtype=float))
        W = np.column_stack(cols)                       # T x m
        Q, _ = np.linalg.qr(W)
        Z = ylag - (ylag @ Q) @ Q.T
        D = dy - (dy @ Q) @ Q.T
        k = 1 + W.shape[1]
    szz = np.einsum("ij,ij->i", Z, Z)
    rho = np.einsum("ij,ij->i", Z, D) / szz
    e = D - rho[:, None] * Z
    s2 = np.einsum("ij,ij->i", e, e) / (T - k)
    return rho / np.sqrt(s2 / szz)


def eg_tstats(T, B, rng):
    y = np.cumsum(rng.standard_normal((B, T)), axis=1)
    x = np.cumsum(rng.standard_normal((B, T)), axis=1)
    yc = y - y.mean(1, keepdims=True)
    xc = x - x.mean(1, keepdims=True)
    beta = np.einsum("ij,ij->i", xc, yc) / np.einsum("ij,ij->i", xc, xc)
    u = yc - beta[:, None] * xc                          # OLS residual with constant
    du = np.diff(u, axis=1)
    ul = u[:, :-1]
    szz = np.einsum("ij,ij->i", ul, ul)
    rho = np.einsum("ij,ij->i", ul, du) / szz
    e = du - rho[:, None] * ul
    s2 = np.einsum("ij,ij->i", e, e) / (T - 1 - 1)
    return rho / np.sqrt(s2 / szz)


T = 500
B = 4000
NB = 50
seed = 20261124
for reg in ("n", "c", "ct"):
    rng = np.random.default_rng([seed, {"n": 1, "c": 2, "ct": 3}[reg]])
    t0 = time.time()
    st = np.concatenate([df_tstats(reg, T, B, rng) for _ in range(NB)])
    M = st.size
    cr = crit(reg, 1, T)
    print(f"\n== DF '{reg}', N=1, T={T}, M={M} reps ({time.time()-t0:.1f}s) ==")
    for lev, q in (("1%", 0.01), ("5%", 0.05), ("10%", 0.10)):
        emp = np.quantile(st, q)
        # SE of the empirical quantile via binomial band mapped through the empirical cdf
        lo, hi = np.quantile(st, [q - 2 * np.sqrt(q * (1 - q) / M), q + 2 * np.sqrt(q * (1 - q) / M)])
        print(f"  {lev}: MC quantile {emp:.4f} [2se band {lo:.4f},{hi:.4f}]  MacKinnon2010(T) {cr[lev]:.4f}")
    for tau in (-4.0, -3.5, -3.0, -2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
        emp = np.mean(st <= tau)
        se = np.sqrt(emp * (1 - emp) / M)
        print(f"  P(tau<={tau:5.2f}): MC {emp:.4f} (se {se:.4f})  MacKinnon1994 {float(pval(tau, reg, 1)):.4f}"
              f"  z={(float(pval(tau, reg, 1))-emp)/max(se,1e-12):+.2f}")

rng = np.random.default_rng([seed, 9])
t0 = time.time()
st = np.concatenate([eg_tstats(T, B, rng) for _ in range(NB)])
M = st.size
cr = crit("c", 2, T)
print(f"\n== Engle-Granger N=2 (constant in stage 1), T={T}, M={M} ({time.time()-t0:.1f}s) ==")
for lev, q in (("1%", 0.01), ("5%", 0.05), ("10%", 0.10)):
    emp = np.quantile(st, q)
    lo, hi = np.quantile(st, [q - 2 * np.sqrt(q * (1 - q) / M), q + 2 * np.sqrt(q * (1 - q) / M)])
    print(f"  {lev}: MC {emp:.4f} [2se {lo:.4f},{hi:.4f}]  MacKinnon2010(T) {cr[lev]:.4f}  existing _EG_CRIT asym")
for tau in (-4.5, -4.0, -3.5, -3.0, -2.5, -2.0, -1.0, 0.0):
    emp = np.mean(st <= tau)
    se = np.sqrt(emp * (1 - emp) / M)
    print(f"  P(tau<={tau:5.2f}): MC {emp:.4f} (se {se:.4f})  MacKinnon1994 N=2 {float(pval(tau, 'c', 2)):.4f}"
          f"  z={(float(pval(tau, 'c', 2))-emp)/max(se,1e-12):+.2f}")

print("\n== finite-sample crit values used in tests ==")
for TT in (100, 250, 500, 1000):
    print(TT, {k: round(v, 5) for k, v in crit("c", 1, TT).items()}, " EG N=2:",
          {k: round(v, 5) for k, v in crit("c", 2, TT).items()})


# ---- independent ADF (any lag, 'n'/'c'/'ct') and equivalence with the existing statarb _engle_granger
def adf(x, lags, reg):
    x = np.asarray(x, float)
    dx = np.diff(x)
    nobs = dx.size - lags
    cols = [x[lags:-1]]
    for i in range(1, lags + 1):
        cols.append(dx[lags - i:-i])
    if reg in ("c", "ct"):
        cols.append(np.ones(nobs))
    if reg == "ct":
        cols.append(np.arange(1, nobs + 1, dtype=float))
    Z = np.column_stack(cols)
    yy = dx[lags:]
    b, *_ = np.linalg.lstsq(Z, yy, rcond=None)
    e = yy - Z @ b
    s2 = e @ e / (nobs - Z.shape[1])
    cov = s2 * np.linalg.inv(Z.T @ Z)
    return b[0] / np.sqrt(cov[0, 0]), nobs, e, Z


rng = np.random.default_rng(7)
u = np.zeros(300)
eps = rng.standard_normal(300)
for i in range(1, 300):
    u[i] = 0.9 * u[i - 1] + eps[i]
for lags in (0, 1, 3):
    t_mine, nobs, _, _ = adf(u, lags, "n")
    print(f"ADF('n', lags={lags}) on AR(1) phi=.9 seed 7, n=300: t={t_mine:.12f} nobs={nobs}")
sys.path.insert(0, r"<repo>\src")
try:
    from dlab.statarb.hedge_ratios import _engle_granger  # read-only measurement of existing code
    for lags in (1, 3):
        print("  existing _engle_granger lags", lags, _engle_granger(u, lags=lags)["adf_stat"],
              " mine", adf(u, lags, "n")[0])
except Exception as exc:  # pragma: no cover
    print("dlab import failed", exc)

# AIC lag selection on the common sample (statsmodels autolag semantics)
maxlag = int(np.ceil(12 * (300 / 100) ** 0.25))
print("maxlag ceil(12(n/100)^(1/4)) at n=300:", maxlag, " floor variant:", int(np.floor(12 * (300 / 100) ** 0.25)))
