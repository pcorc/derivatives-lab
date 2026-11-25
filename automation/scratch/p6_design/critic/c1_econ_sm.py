# Critic: recompute econometrics goldens with statsmodels 0.14.2 (anaconda, read-only oracle).
import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, kpss, coint, acf as sm_acf
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.adfvalues import mackinnonp, mackinnoncrit
from statsmodels.stats.outliers_influence import variance_inflation_factor
import inspect

np.set_printoptions(precision=12)
print("=== G-OLS")
t = np.arange(1, 21, dtype=float)
x1 = t / 10; x2 = np.cos(t)
y = 1 + 0.5 * x1 - 0.3 * x2 + 0.4 * np.sin(2.3 * t) + 0.1 * (-1.0) ** t
X = np.column_stack([np.ones(20), x1, x2])
r = sm.OLS(y, X).fit()
print("beta", r.params, "R2", r.rsquared, r.rsquared_adj)
print("classical", r.bse)
print("HC0", sm.OLS(y, X).fit(cov_type="HC0").bse)
print("HC1", sm.OLS(y, X).fit(cov_type="HC1").bse)
for L in (1, 2, 3):
    rr = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": L, "use_correction": False, "kernel": "bartlett"})
    print("NW L", L, rr.bse)
rr = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 2, "use_correction": True, "kernel": "bartlett"})
print("NW L2 corr", rr.bse)
g = np.repeat(np.arange(5), 4)
rc = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g, "use_correction": True})
print("cluster CR1", rc.bse)
rc0 = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g, "use_correction": False})
print("cluster raw", rc0.bse)
print("VIF", [variance_inflation_factor(X, j) for j in (1, 2)])
print("cond (sm)", r.condition_number)
# defaults check
print("HAC default use_correction:", inspect.signature(sm.regression.linear_model.RegressionResults.get_robustcov_results))

print("=== G-ADF-DET")
tt = np.arange(1, 201, dtype=float)
yy = np.cumsum(np.sin(1.7 * tt) + 0.3 * np.cos(0.4 * tt) + 0.05 * np.sin(0.05 * tt ** 2))
for reg in ("n", "c", "ct"):
    for L in (2, 0):
        res = adfuller(yy, maxlag=L, regression=reg, autolag=None)
        print(reg, L, res[0], res[1], res[3], res[4])
for al in ("AIC", "BIC", "t-stat"):
    res = adfuller(yy, maxlag=15, regression="c", autolag=al)
    print("autolag", al, res[0], res[1], "usedlag", res[2], "nobs", res[3])
res = adfuller(yy, regression="c", autolag="AIC")
print("default maxlag autolag AIC:", res[2], res[3])

print("=== G-MACK")
print("crit c N1 T250", mackinnoncrit(1, "c", 250))
print("crit c N2 T250", mackinnoncrit(2, "c", 250))
print("crit c N2 199", mackinnoncrit(2, "c", 199))
print("crit c N1 inf", mackinnoncrit(1, "c", np.inf), mackinnoncrit(2, "c", np.inf), mackinnoncrit(1, "n", np.inf), mackinnoncrit(1, "ct", np.inf))
for N, reg in ((1, "n"), (1, "c"), (1, "ct"), (2, "c"), (2, "ct")):
    cv = mackinnoncrit(N, reg, np.inf)
    ps = [mackinnonp(c, regression=reg, N=N) for c in cv]
    print("self-consistency", N, reg, ps)

print("=== G-EG-DET")
z = 2 + 1.5 * yy + 0.8 * np.sin(0.9 * tt) + 0.4 * np.cos(2.3 * tt)
for L in (0, 1):
    res = coint(z, yy, trend="c", maxlag=L, autolag=None)
    print("coint lag", L, res)

print("=== G-KPSS")
tk = np.arange(1, 41, dtype=float)
xk = np.sin(0.7 * tk) + 0.05 * tk
import warnings
warnings.simplefilter("ignore")
for reg in ("c", "ct"):
    for L in (0, 2, 4):
        s = kpss(xk, regression=reg, nlags=L)
        print("kpss", reg, L, s[0], s[1])
    s = kpss(xk, regression=reg, nlags="auto")
    print("kpss auto", reg, s[0], s[1], "lags", s[2])
    s = kpss(xk, regression=reg, nlags="legacy")
    print("kpss legacy", reg, s[2])

print("=== G-LB")
tl = np.arange(1, 51, dtype=float)
xl = np.cos(1.3 * tl) + 0.3 * np.sin(0.2 * tl)
lb = acorr_ljungbox(xl, lags=[1, 5, 10], boxpierce=True)
print(lb)
print("acf", sm_acf(xl, nlags=3, fft=False))
lbd = acorr_ljungbox(xl, boxpierce=False)
print("LB default lags rows:", len(lbd))

print("=== G-ARCHLM")
ta = np.arange(1, 61, dtype=float)
e = np.sin(0.9 * ta) * (1 + 0.5 * np.cos(0.15 * ta))
for q in (1, 4):
    print("het_arch", q, het_arch(e, nlags=q))
print("het_arch sig", inspect.signature(het_arch))
print("ljungbox sig", inspect.signature(acorr_ljungbox))
print("kpss sig", inspect.signature(kpss))
print("adfuller sig", inspect.signature(adfuller))
print("coint sig", inspect.signature(coint))
