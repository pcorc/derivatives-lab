"""Architect cross-section re-check of Phase 6 reader goldens (numpy/scipy only; no dlab)."""
import numpy as np
from scipy import special, stats, integrate

out = {}
# 1. GARCH unconditional / half-life
w, a, b = 1e-6, .08, .90
out["vbar"] = w / (1 - a - b)
out["half_life"] = np.log(.5) / np.log(a + b)
out["ann_vol"] = np.sqrt(252 * out["vbar"])

# 2. 5-step backcast recursion (tau = 5)
eps = np.array([0.01, -0.02, 0.015, -0.005, 0.03])
wts = 0.94 ** np.arange(5); wts /= wts.sum()
bc = float(wts @ eps**2)
s2 = np.empty(5); s2[0] = w + (a + b) * bc
for t in range(1, 5):
    s2[t] = w + a * eps[t-1]**2 + b * s2[t-1]
out["bc"] = bc; out["garch_s2"] = s2.tolist()
ll = -0.5 * np.sum(np.log(2*np.pi) + np.log(s2) + eps**2 / s2)
out["garch_ll"] = ll
# GJR (1e-6, .04, g .10, .88)
aa, g, bb = .04, .10, .88
s = np.empty(5); s[0] = w + (aa + bb) * bc + g * bc / 2
for t in range(1, 5):
    s[t] = w + (aa + g * (eps[t-1] < 0)) * eps[t-1]**2 + bb * s[t-1]
out["gjr_s2"] = s.tolist()

# 3. OLS hand example
t = np.arange(1, 21, dtype=float)
x1, x2 = t / 10, np.cos(t)
y = 1 + 0.5*x1 - 0.3*x2 + 0.4*np.sin(2.3*t) + 0.1*(-1.0)**t
X = np.column_stack([np.ones(20), x1, x2])
beta, *_ = np.linalg.lstsq(X, y, rcond=None)
e = y - X @ beta
XtXi = np.linalg.inv(X.T @ X)
n, k = X.shape
hc0 = XtXi @ (X.T * e**2) @ X @ XtXi
def nw(L):
    sc = X * e[:, None]
    S = sc.T @ sc
    for l in range(1, L+1):
        G = sc[l:].T @ sc[:-l]
        S += (1 - l/(L+1)) * (G + G.T)
    return XtXi @ S @ XtXi
out["ols_beta"] = beta.tolist()
out["se_hc0"] = np.sqrt(np.diag(hc0)).tolist()
out["se_nw2"] = np.sqrt(np.diag(nw(2))).tolist()
out["se_cl"] = np.sqrt(np.diag(e@e/(n-k) * XtXi)).tolist()

# 4. RFSV kernel mass and c(H)
H = .14
out["W_K1000_d20"] = special.betainc(.5 - H, .5 + H, 50 / 51)
out["cH"] = np.exp(special.gammaln(1.5-H) - special.gammaln(H+.5) - special.gammaln(2-2*H))

# 5. Table C.1 delta = 1/24
def f(th, H):
    A = 2*H + 2
    return ((1+th)**A - 2 - 2*th**A + abs(1-th)**A) / ((2*H+1)*(2*H+2)*th**2)
D = np.arange(1, 101, dtype=float)
m = 0.3**2 * D**(2*H) * np.array([f((1/24)/d, H) for d in D])
sl, ic = np.polyfit(np.log(D), np.log(m), 1)
out["tableC1_d24"] = (np.exp(ic/2), sl/2)

# 6. Laplace call S=K=100, T=1, r=.03, q=.01, sigma=1.4 (s=1.4)
S, K, T, r, q, sig = 100., 100., 1., .03, .01, 1.4
sv = sig*np.sqrt(T); beta_l = sv/np.sqrt(2); mu = np.log(1 - beta_l**2)
F = S*np.exp((r-q)*T); DF = np.exp(-r*T); kk = np.log(K/F)
if kk >= mu:
    call = DF*K*beta_l*np.exp(-(kk-mu)/beta_l)/(2*(1-beta_l))
else:
    put = DF*K*beta_l*np.exp((kk-mu)/beta_l)/(2*(1+beta_l))
    call = put + DF*(F-K)
out["laplace_call_s14"] = call

# 7. bridge session count and ratio
n = np.busday_count("2026-11-25", "2026-12-25", holidays=["2026-11-26"])  # (asof, expiry]
out["sessions_1124_1224"] = int(n)
out["bridge_ratio_21"] = 252*(30/365)/21
out["fri_mon"] = int(np.busday_count("2026-11-21", "2026-11-24"))

# 8. shadow delta, beta -0.8
S, K, T, r, q, sig = 100., 100., .25, .05, .02, .2
d1 = (np.log(S/K) + (r-q+.5*sig**2)*T)/(sig*np.sqrt(T))
delta = np.exp(-q*T)*stats.norm.cdf(d1)
vega = S*np.exp(-q*T)*stats.norm.pdf(d1)*np.sqrt(T)
out["delta_sh"] = delta + (-0.8/S)*vega

# 9. QLIKE normalized mean
h = np.array([1, 2, .5, 3])*1e-4; f1 = np.array([1.2, 1.5, .8, 2.0])*1e-4
out["qlike_norm_f1"] = float(np.mean(h/f1 - np.log(h/f1) - 1))

# 10. DM h = 1 HLN
tt = np.arange(1, 13, dtype=float)
L1 = 1 + .3*np.sin(1.7*tt) + .05*tt; L2 = 1 + .25*np.cos(1.1*tt)
d = L1 - L2; nn = d.size; dm = d - d.mean()
g0 = dm@dm/nn
DM = d.mean()/np.sqrt(g0/nn); hh = 1
out["dm_hln_h1"] = DM*np.sqrt((nn + 1 - 2*hh + hh*(hh-1)/nn)/nn)

# 11. truncated-t nu=4 rescale
out["tt_rescale"] = 1/np.sqrt(0.97)
a_pre = np.sqrt(97.0); A = a_pre*np.sqrt(2)
out["tt_kept_mass"] = A*(A**2+6)/(A**2+4)**1.5

# 12. ADF det lags=2 regression 'c'
tt = np.arange(1, 201, dtype=float)
yy = np.cumsum(np.sin(1.7*tt) + .3*np.cos(.4*tt) + .05*np.sin(.05*tt**2))
dy = np.diff(yy); p = 2
Y = dy[p:]; cols = [yy[p:-1]] + [dy[p-i:-i] for i in range(1, p+1)] + [np.ones(Y.size)]
Z = np.column_stack(cols)
cf, *_ = np.linalg.lstsq(Z, Y, rcond=None); ee = Y - Z@cf
cov = ee@ee/(Y.size - Z.shape[1]) * np.linalg.inv(Z.T@Z)
out["adf_c_l2"] = cf[0]/np.sqrt(cov[0, 0]); out["adf_nobs"] = Y.size

# 13. tau_min
out["tau_min"] = 1/525600

# 14. MZ hand a, b
fc = np.array([1, 1.2, .8, 1.5, 1.1, .9, 1.3, 1, 1.4, .7])*1e-4
px = np.array([.8, 1.6, .5, 2.1, .9, 1.2, 1.1, .6, 1.9, .4])*1e-4
Xm = np.column_stack([np.ones(10), fc]); bm, *_ = np.linalg.lstsq(Xm, px, rcond=None)
out["mz_ab"] = bm.tolist()

# 15. std-t E|z| nu=5
nu = 5.
out["std_t_Eabs5"] = 2*np.sqrt(nu-2)*np.exp(special.gammaln((nu+1)/2)-special.gammaln(nu/2))/((nu-1)*np.sqrt(np.pi))

for k_, v_ in out.items():
    print(k_, v_)
