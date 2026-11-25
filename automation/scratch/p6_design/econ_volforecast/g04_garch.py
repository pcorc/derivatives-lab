"""G04: GARCH-family goldens with the independent oracle vf_oracle.py (no dlab)."""
import time
import numpy as np
from scipy import stats, integrate
from scipy.special import gammaln
from vf_oracle import (backcast, filter_garch11, filter_gjr11, filter_gjr_loop, filter_garch_pq, filter_ewma,
                       ll_normal_terms, ll_t_terms, Spec, fit, standard_errors, simulate_garch11, std_t)

np.set_printoptions(precision=15)
print("=== 1. hand 5-step recursions ===")
eps = np.array([0.01, -0.02, 0.015, -0.005, 0.03])
bc = backcast(eps)
w = 0.94 ** np.arange(5); w /= w.sum()
print("backcast (tau=min(75,n)=5):", bc, " manual", np.sum(w * eps**2))
s2 = filter_garch11(eps, 1e-6, 0.08, 0.90)
s2l = filter_garch_pq(eps, 1e-6, [0.08], [0.90])
print("GARCH(1,1) sigma2 (lfilter):", s2)
print("   loop max abs diff", np.max(np.abs(s2 - s2l)))
print("   sigma2_1 = omega + (alpha+beta) bc:", 1e-6 + 0.98 * bc)
g = filter_gjr11(eps, 1e-6, 0.04, 0.10, 0.88)
gl = filter_gjr_loop(eps, 1e-6, 0.04, 0.10, 0.88)
print("GJR(1,1) (w=1e-6,a=.04,g=.10,b=.88) sigma2:", g, " loop diff", np.max(np.abs(g - gl)))
e = filter_ewma(eps, 0.94)
print("EWMA(0.94) sigma2:", e, "(sigma2_1 = bc)")
print("ARCH(1) (w=2e-5,a=.5):", filter_garch11(eps, 2e-5, 0.5, 0.0))
print("Gaussian loglik GARCH hand:", np.sum(ll_normal_terms(eps, s2)))
print("Std-t(nu=6) loglik GARCH hand:", np.sum(ll_t_terms(eps, s2, 6.0)))

# fixed (non-backcast) explicit sigma2_0 variant: sigma2_1 = omega + alpha*eps0^2 + beta*sigma2_0 with given values
print("\n=== 2. scale equivariance and x100 conventions (ERRATA GV-10) ===")
rng = np.random.default_rng(11)
r, _ = simulate_garch11(1e-6, 0.08, 0.90, 2000, rng)
sp = Spec("garch11")
th = np.array([1e-6, 0.08, 0.90])
ll_dec = np.sum(sp.loglik_terms(r, th))
for c in (100.0, 1.0 / np.sqrt(np.mean(r**2))):
    ll_c = np.sum(sp.loglik_terms(r * c, np.array([1e-6 * c * c, 0.08, 0.90])))
    print(f"scale c={c:.6g}: ll(c r; c^2 w) - ll(r; w) = {ll_c-ll_dec:.10f}  expected -n ln c = {-r.size*np.log(c):.10f}")
gj = Spec("gjr11")
thg = np.array([1e-6, 0.03, 0.09, 0.90])
d1 = np.sum(gj.loglik_terms(r * 100, np.array([1e-2, 0.03, 0.09, 0.90]))) - np.sum(gj.loglik_terms(r, thg))
print("GJR x100: delta ll", d1, " -n ln 100 =", -r.size * np.log(100))
st = Spec("garch11", dist="t")
d2 = np.sum(st.loglik_terms(r * 100, np.array([1e-2, .08, .9, 7.0]))) - np.sum(st.loglik_terms(r, np.array([1e-6, .08, .9, 7.0])))
print("std-t x100: delta ll", d2)

print("\n=== 3. unconditional variance, half-life, total variance ===")
w0, a0, b0 = 1e-6, 0.08, 0.90
P = a0 + b0
vbar = w0 / (1 - P)
print("sigma_bar^2", vbar, " daily vol", np.sqrt(vbar), " annualized (A=252) vol", np.sqrt(252 * vbar))
print("half-life ln0.5/ln(P)", np.log(0.5) / np.log(P))
s2next = 2 * vbar
H = np.arange(1, 253)
path = vbar + P ** (H - 1) * (s2next - vbar)
tv_closed = H * vbar + (s2next - vbar) * (1 - P ** H) / (1 - P)
print("E_t sigma2_{t+h} at h=1,2,10,21,63,252:", path[[0, 1, 9, 20, 62, 251]])
print("total variance closed form vs cumsum max diff:", np.max(np.abs(np.cumsum(path) - tv_closed)))
print("TV(21) =", tv_closed[20], " TV(252) =", tv_closed[251], " (252*vbar =", 252 * vbar, ")")
print("bridge sigma: A/n * TV -> annualized vol at n=21:", np.sqrt(252 / 21 * tv_closed[20]), " n=252:",
      np.sqrt(tv_closed[251]))
# GJR persistence with symmetric law kappa- = 1/2
print("GJR(w=1e-6, a=.03, g=.09, b=.90): persistence", 0.03 + 0.5 * 0.09 + 0.90,
      " sigma_bar^2", 1e-6 / (1 - (0.03 + 0.045 + 0.9)))

print("\n=== 4. EWMA weights ===")
lam = 0.94
k = np.arange(1, 1001)
wts = (1 - lam) * lam ** (k - 1)
for nn in (10, 75, 250):
    print(f"sum_{{k<= {nn}}} w_k = {wts[:nn].sum():.15f}  1-lam^n = {1-lam**nn:.15f}")
print("1/(1-lam) =", 1 / (1 - lam), " centre of mass lam/(1-lam) =", lam / (1 - lam),
      " weight half-life ln .5/ln lam =", np.log(.5) / np.log(lam))

print("\n=== 5. NIC GJR slope ratio ===")
a, gm, b = 0.03, 0.09, 0.90
vb = 1e-6 / (1 - a - gm / 2 - b)
nic = lambda e_: 1e-6 + (a + gm * (e_ < 0)) * e_**2 + b * vb
h = 1e-4
for e_ in (0.01, 0.02):
    sl = (nic(-e_ + h) - nic(-e_ - h)) / (2 * h)
    sr = (nic(e_ + h) - nic(e_ - h)) / (2 * h)
    print(f"|slope(-{e_})|/|slope(+{e_})| = {abs(sl)/abs(sr):.12f}  (a+g)/a = {(a+gm)/a:.12f}")

print("\n=== 6. Forecast formula vs simulation (1e5 paths, Bonferroni over horizons) ===")
hs = np.array([2, 5, 10, 20, 60])
Hmax = 60
for name, law in (("normal", "n"), ("std-t nu=5", "t")):
    rng = np.random.default_rng([2026, 6, 0 if law == "n" else 1])
    M = 100_000
    s2c = np.full(M, s2next)
    acc = np.empty((Hmax, M))
    for hh in range(Hmax):
        acc[hh] = s2c
        z = rng.standard_normal(M) if law == "n" else std_t(rng, 5.0, M)
        e2 = s2c * z * z
        s2c = w0 + a0 * e2 + b0 * s2c
    mc = acc.mean(1)
    se = acc.std(1, ddof=1) / np.sqrt(M)
    zz = (mc[hs - 1] - path[hs - 1]) / se[hs - 1]
    zb = stats.norm.ppf(1 - 0.01 / (2 * hs.size))
    print(f"GARCH {name}: z at h={list(hs)}: {np.round(zz, 2)} (Bonferroni z_B(6,.01) = {zb:.3f})")

print("\n=== 7. GJR with skewed innovations: kappa- = E[z^2 1(z<0)] vs P(z<0) (ERRATA GV-07) ===")
alpha_sn = -4.0
dlt = alpha_sn / np.sqrt(1 + alpha_sn**2)
m_sn = dlt * np.sqrt(2 / np.pi)
sd_sn = np.sqrt(1 - m_sn**2)
f = lambda x: stats.skewnorm.pdf(x * sd_sn + m_sn, alpha_sn) * sd_sn  # density of standardized z
Pneg = integrate.quad(f, -np.inf, 0)[0]
kneg = integrate.quad(lambda x: x * x * f(x), -np.inf, 0)[0]
mean_z = integrate.quad(lambda x: x * f(x), -np.inf, np.inf)[0]
var_z = integrate.quad(lambda x: x * x * f(x), -np.inf, np.inf)[0]
print(f"standardized skew-normal a=-4: mean {mean_z:.2e} var {var_z:.12f} P(z<0) {Pneg:.6f} E[z^2 1(z<0)] {kneg:.6f}")
wg, ag, gg, bg = 1e-6, 0.03, 0.09, 0.90
pers_k, pers_p = ag + kneg * gg + bg, ag + Pneg * gg + bg
rng = np.random.default_rng([2026, 7])
M = 100_000
s20 = 1e-6 / (1 - pers_k) * 1.5
s2c = np.full(M, s20)
acc = np.empty((Hmax, M))
for hh in range(Hmax):
    acc[hh] = s2c
    z = (stats.skewnorm.rvs(alpha_sn, size=M, random_state=rng) - m_sn) / sd_sn
    e2 = s2c * z * z
    s2c = wg + (ag + gg * (z < 0)) * e2 + bg * s2c
mc = acc.mean(1)
se = acc.std(1, ddof=1) / np.sqrt(M)
vb_k = wg / (1 - pers_k)
vb_p = wg / (1 - pers_p)
fk = vb_k + pers_k ** (np.arange(1, Hmax + 1) - 1) * (s20 - vb_k)
fp = vb_p + pers_p ** (np.arange(1, Hmax + 1) - 1) * (s20 - vb_p)
print(f"persistence kappa- {pers_k:.6f} vs P(z<0) {pers_p:.6f}; sigma_bar^2 {vb_k:.6e} vs {vb_p:.6e}")
for hh in (2, 10, 60):
    print(f"  h={hh}: MC {mc[hh-1]:.6e} (se {se[hh-1]:.1e})  formula kappa- {fk[hh-1]:.6e} (z {(mc[hh-1]-fk[hh-1])/se[hh-1]:+.2f})"
          f"  formula P(z<0) {fp[hh-1]:.6e} (z {(mc[hh-1]-fp[hh-1])/se[hh-1]:+.2f})")

print("\n=== 8. std-t E|z| and kappa- ===")
for nu in (5.0, 8.0):
    c = np.sqrt((nu - 2) / nu)
    fz = lambda x: stats.t.pdf(x / c, nu) / c
    eab = integrate.quad(lambda x: abs(x) * fz(x), -np.inf, np.inf)[0]
    form = 2 * np.sqrt(nu - 2) * np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / ((nu - 1) * np.sqrt(np.pi))
    kn = integrate.quad(lambda x: x * x * fz(x), -np.inf, 0)[0]
    print(f"nu={nu}: E|z| quad {eab:.12f} formula {float(np.real(form)):.12f}  kappa- {kn:.12f}")
print("normal E|z| sqrt(2/pi) =", np.sqrt(2 / np.pi))
