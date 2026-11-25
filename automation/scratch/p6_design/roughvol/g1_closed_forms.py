"""Phase 6 roughvol design: independent closed-form goldens (numpy/scipy only, no dlab import)."""
import numpy as np
from scipy import special as sp, integrate, optimize

np.set_printoptions(precision=10)
P = print

# ---------------------------------------------------------------- E1 K_q
P("== E1 K_q = 2^(q/2) Gamma((q+1)/2)/sqrt(pi)")
for q in (0.5, 1, 1.5, 2, 3):
    kq = 2 ** (q / 2) * np.exp(sp.gammaln((q + 1) / 2)) / np.sqrt(np.pi)
    # independent: E|Z|^q by quad
    qq = integrate.quad(lambda z: abs(z) ** q * np.exp(-z * z / 2) / np.sqrt(2 * np.pi), -np.inf, np.inf,
                        epsabs=1e-14, epsrel=1e-13)[0]
    P(f"q={q}: K_q={kq:.12f}  quad={qq:.12f}")

# ---------------------------------------------------------------- E15 fGn
P("== E15 fGn autocov gamma(k) and rho(1)")
def gam(k, H):
    k = np.abs(np.asarray(k, float))
    return 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
for H in (0.10, 0.14, 0.30, 0.53):
    P(f"H={H}: gamma(0..5)={gam(np.arange(6), H)}  rho1 formula={2**(2*H-1)-1:.12f}")
# fBM cov from E15 directly vs gamma: Cov(W1-W0, W3-W2)
H = 0.14
cov = lambda t, s: 0.5 * (t ** (2 * H) + s ** (2 * H) - abs(t - s) ** (2 * H))
direct = cov(3, 1) - cov(3, 0) - cov(2, 1) + cov(2, 0)
P(f"H=.14 Cov(W1-W0,W3-W2) direct={direct:.15f} gamma(2)={gam(2, H):.15f}")
P(f"fBM cov(t=2,s=5,H=.14)={cov(2,5):.12f}; with spacing h: Var(W_h)=h^2H, h=1/24: {(1/24)**(2*H):.12f}")

# ---------------------------------------------------------------- E11 kernel
P("== E11 kernel: W(x)=I_{x/(1+x)}(1/2-H,1/2+H)")
def W(x, H):
    x = np.asarray(x, float)
    return sp.betainc(0.5 - H, 0.5 + H, x / (1 + x))
def Wc(x, H):  # complement 1-W(x) computed without cancellation
    x = np.asarray(x, float)
    return sp.betainc(0.5 + H, 0.5 - H, 1 / (1 + x))
for H in (0.10, 0.14, 0.30, 0.45):
    tot = integrate.quad(lambda u: 1 / ((u + 1) * u ** (H + 0.5)), 0, 1, limit=200)[0] + \
          integrate.quad(lambda u: 1 / ((u + 1) * u ** (H + 0.5)), 1, np.inf, limit=200)[0]
    P(f"H={H}: quad int={tot:.15f} pi/cos(H pi)={np.pi/np.cos(H*np.pi):.15f} rel={tot/(np.pi/np.cos(H*np.pi))-1:.2e}")
for H in (0.10, 0.14):
    P(f"H={H}: tail beyond r=1: {Wc(1.0, H):.10f}")
    r95 = optimize.brentq(lambda r: W(r, H) - 0.95, 1, 1e4, xtol=1e-12)
    P(f"   r for retained mass 0.95: {r95:.6f}  -> K at Delta=20: {r95*20:.2f}")
    for D in (1, 5, 20):
        P(f"   Delta={D}: retained mass K=1000: {W(1000/D, H):.10f}  tail={Wc(1000/D,H):.6e};  K=500: {W(500/D,H):.10f}")
# bucket masses Delta=1 and Delta=20, H=0.14, against per-bucket quad
H = 0.14
c0 = np.cos(H * np.pi) / np.pi
for D in (1, 5, 20):
    k = np.arange(0, 6)
    wb = W((k + 1) / D, H) - W(k / D, H)
    wq = np.array([c0 * integrate.quad(lambda u: 1 / ((u + 1) * u ** (H + 0.5)), kk / D, (kk + 1) / D,
                                       epsabs=0, epsrel=1e-13, limit=200)[0] for kk in k])
    P(f"Delta={D}: w_0..5 betainc={wb}")
    P(f"            max rel diff vs quad={np.max(np.abs(wb/wq-1)):.2e}")
# precision of large-k buckets: difference vs complement
D = 1
k = np.array([10, 100, 999, 5000])
wdiff = W((k + 1) / D, H) - W(k / D, H)
wcomp = Wc(k / D, H) - Wc((k + 1) / D, H)
wq = np.array([c0 * integrate.quad(lambda u: 1 / ((u + 1) * u ** (H + 0.5)), kk, kk + 1,
                                   epsabs=0, epsrel=1e-13)[0] for kk in k])
P(f"large k (D=1) k={k}: rel err diff-form={np.abs(wdiff/wq-1)}, complement-form={np.abs(wcomp/wq-1)}")
# H -> 0 limit kernel (MRW)
P(f"H->0: betainc(0.5,0.5, 1/2) = {sp.betainc(0.5,0.5,0.5):.12f} (W(1) at H=0), exact 2/pi*asin(sqrt(.5))={2/np.pi*np.arcsin(np.sqrt(.5)):.12f}")
# H -> 1/2: kernel mass concentrates at u=0
for H in (0.45, 0.49, 0.499):
    P(f"H={H}: W(1/1) (Delta=1 bucket 0) = {W(1.0, H):.8f}")

# ---------------------------------------------------------------- E12 c(H)
P("== E12 c(H) = Gamma(3/2-H)/(Gamma(H+1/2)Gamma(2-2H))")
def cH(H):
    return np.exp(sp.gammaln(1.5 - H) - sp.gammaln(H + 0.5) - sp.gammaln(2 - 2 * H))
for H in (0.05, 0.10, 0.14, 0.30, 0.5 - 1e-4):
    # independent: c = c_H^2/(2H) * ... check via MvN kernel: Var[W_{t+D}|F_t] / D^{2H} = c_H^2 int_0^1 s^{2H-1} ds
    # with c_H^2 = 2H Gamma(3/2-H)/(Gamma(H+1/2)Gamma(2-2H)); independent check: c_H^2 * int_kernel^2 == 1
    g = 0.5 - H
    # MvN: W^H_t = c_H [ int_{-inf}^t ((t-s)^{H-1/2} - (-s)_+^{H-1/2}) dW_s ]; Var(W_1)=1 normalization:
    # int_0^1 (1-s)^{2H-1} ds + int_0^inf ((1+s)^{H-1/2} - s^{H-1/2})^2 ds
    i1 = 1 / (2 * H)
    i2 = integrate.quad(lambda s: ((1 + s) ** (H - 0.5) - s ** (H - 0.5)) ** 2, 0, 1, limit=200)[0] + \
         integrate.quad(lambda s: ((1 + s) ** (H - 0.5) - s ** (H - 0.5)) ** 2, 1, np.inf, limit=200)[0]
    cH2 = 1 / (i1 + i2)
    c_indep = cH2 / (2 * H)
    P(f"H={H}: c(H)={cH(H):.10f}  independent MvN c_H^2/(2H)={c_indep:.10f}")

# ---------------------------------------------------------------- integrated-variance forecast golden
P("== total-variance target over (t,t+D]: constant history s0, sum_j exp(s0 + 2 c nu^2 j^2H)")
s0 = np.log(1e-4); nu = 0.3
for H in (0.10, 0.14):
    for D in (1, 5, 20):
        j = np.arange(1, D + 1)
        tv = np.sum(np.exp(s0 + 2 * cH(H) * nu ** 2 * j ** (2 * H)))
        pt = np.exp(s0 + 2 * cH(H) * nu ** 2 * D ** (2 * H))
        P(f"H={H} D={D}: total var={tv:.12e}  point sigma^2_(t+D)={pt:.12e}  naive D*exp(s0)={D*1e-4:.1e}")

# ---------------------------------------------------------------- E10 spectral
P("== E10 fOU autocov: spectral vs corrected closed form (u^{2H-2}, H>1/2)")
def cov_spec(D, H, nu, a):
    K = nu ** 2 * sp.gamma(2 * H + 1) * np.sin(np.pi * H) / (2 * np.pi)
    f = lambda x: x ** (1 - 2 * H) / (a * a + x * x)
    # [0,1]: algebraic weight x^(1-2H) handles the endpoint (singular for H>1/2)
    g0 = lambda x: np.cos(D * x) / (a * a + x * x)
    v0 = integrate.quad(g0, 0, 1, weight="alg", wvar=(1 - 2 * H, 0.0), limit=400)[0]
    if D == 0:
        v = v0 + integrate.quad(f, 1, np.inf, limit=400, epsabs=0, epsrel=1e-12)[0]
    else:
        v = v0 + integrate.quad(f, 1, np.inf, weight="cos", wvar=D, limlst=200, epsabs=1e-15)[0]
    return 2 * K * v
def var_cf(H, nu, a):
    return 0.5 * nu ** 2 * sp.gamma(2 * H + 1) * a ** (-2 * H)
def cov_cf(D, H, nu, a, expo):
    pre = H * (2 * H - 1) * nu ** 2 / (2 * a ** (2 * H))
    ad = a * D
    i1 = integrate.quad(lambda u: np.exp(u) * u ** expo, 0, ad, limit=200)[0] if ad > 0 else 0.0
    i2 = integrate.quad(lambda u: np.exp(-u) * u ** expo, ad, np.inf, limit=200)[0]
    return pre * (np.exp(-ad) * sp.gamma(2 * H - 1) + np.exp(-ad) * i1 + np.exp(ad) * i2)
for (H, a) in ((0.53, 0.5), (0.7, 0.3)):
    nu = 0.3
    row = []
    for D in (0, 1, 5, 20, 100):
        cs = cov_spec(D, H, nu, a)
        cc = cov_cf(D, H, nu, a, 2 * H - 2)
        cp = cov_cf(D, H, nu, a, 2 - 2 * H)
        row.append((D, cs, cc, cp))
    P(f"H={H}, alpha={a}, nu=0.3, Var closed={var_cf(H, nu, a):.10f}")
    for D, cs, cc, cp in row:
        P(f"   D={D}: spectral={cs:.8f} corrected CF={cc:.8f} printed CF(u^(2-2H))={cp:.6f}")
for (H, a, D) in ((0.14, 0.5, 5), (0.14, 0.05, 100), (0.30, 0.2, 20), (0.14, 0.5, 0), (0.14, 0.5, 1)):
    P(f"H={H} alpha={a} D={D} nu=.3: spectral cov={cov_spec(D, H, 0.3, a):.8f}  Var CF={var_cf(H,0.3,a):.8f}")
# large-lag asymptote sign: Cov ~ 1/2 nu^2 alpha^-2 H(2H-1) Gamma(2H+1)?? report ratio
for (H, a) in ((0.14, 0.5), (0.30, 0.2)):
    D = 200.0
    cs = cov_spec(D, H, 0.3, a)
    asym = 0.5 * 0.09 * a ** -2 * H * (2 * H - 1) * D ** (2 * H - 2) * 2  # CKM: nu^2/2 * sum... check ratio
    asym_ckm = 0.5 * 0.09 * a ** -2 * (2 * H) * (2 * H - 1) * D ** (2 * H - 2)
    P(f"H={H} a={a} D=200: cov={cs:.4e} ; 1/2 nu^2 a^-2 2H(2H-1) D^(2H-2)={asym_ckm:.4e} ratio={cs/asym_ckm:.4f}")
# alpha->0 E8 limit
P("E8 limit (Var-Cov)/(1/2 nu^2 D^2H) at H=.14 nu=.3")
for a in (1e-2, 1e-3, 1e-4):
    vals = []
    for D in (1, 5, 20):
        vals.append((var_cf(0.14, 0.3, a) - cov_spec(D, 0.14, 0.3, a)) / (0.5 * 0.09 * D ** 0.28))
    P(f"   alpha={a}: D=1,5,20 ratios={np.array(vals)}")
# FSV H=.53 alpha=.5 m2 curve vs RFSV H=.14 alpha->0 m2 line (Fig 3.4 shape)
P("Fig 3.4: m2(D)=2(Var-Cov): FSV H=.53 a=.5 nu=.3 vs RFSV nu^2 D^0.28 (nu=.3)")
for D in (1, 2, 5, 10, 30, 100):
    fsv = 2 * (var_cf(0.53, 0.3, 0.5) - cov_spec(D, 0.53, 0.3, 0.5))
    P(f"   D={D}: FSV m2={fsv:.6f}  RFSV m2={0.09*D**0.28:.6f}")

# ---------------------------------------------------------------- Appendix C
P("== Appendix C f(theta), Table C.1")
def f_theta(th, H):
    a = 2 * H + 2
    return ((1 + th) ** a - 2 - 2 * th ** a + np.abs(1 - th) ** a) / ((2 * H + 1) * (2 * H + 2) * th ** 2)
def f_quad(th, H):
    g = lambda r: (th - abs(r)) / th ** 2 * 0.5 * (abs(1 + r) ** (2 * H) + abs(1 - r) ** (2 * H) - 2 * abs(r) ** (2 * H))
    return integrate.quad(g, -th, 0, epsabs=0, epsrel=1e-13, limit=200)[0] + \
           integrate.quad(g, 0, th, epsabs=0, epsrel=1e-13, limit=200)[0]
H = 0.14
for th in (1e-4, 1e-2, 1 / 24, 0.1, 1 / 3, 0.5, 1.0, 2.0):
    ser = 1 - 2 * th ** (2 * H) / ((2 * H + 1) * (2 * H + 2))
    P(f"theta={th:.6g}: f closed={f_theta(th,H):.12f} quad={f_quad(th,H):.12f} small-theta series={ser:.9f}")
P(f"f(1) formula (2^(2H+2)-4)/((2H+1)(2H+2)) = {(2**(2*H+2)-4)/((2*H+1)*(2*H+2)):.10f}")
# exact series around 0: (1+t)^a + (1-t)^a - 2 = sum_{k>=1} 2 C(a,2k) t^{2k}
def f_series(th, H, n=30):
    a = 2 * H + 2
    s = 0.0
    for k in range(1, n):
        s += 2 * sp.binom(a, 2 * k) * th ** (2 * k)
    return (s - 2 * th ** a) / ((2 * H + 1) * (2 * H + 2) * th ** 2)
for th in (1e-6, 1e-4, 1e-2):
    P(f"theta={th}: series form={f_series(th,H):.15f}  naive closed={f_theta(th,H):.15f} diff={f_series(th,H)-f_theta(th,H):.2e}")
def table(H, alpha, delta, grid):
    D = np.asarray(grid, float)
    if delta == 0:
        m = alpha ** 2 * D ** (2 * H)
    else:
        m = alpha ** 2 * D ** (2 * H) * f_theta(delta / D, H)
    X = np.column_stack([np.ones_like(D), np.log(D)])
    b, s = np.linalg.lstsq(X, np.log(m), rcond=None)[0]
    return np.exp(b / 2), s / 2
for name, grid in (("1..100", np.arange(1, 101)), ("1..30", np.arange(1, 31))):
    for delta in (0, 1 / 24, 1 / 3, 1.0):
        a_, h_ = table(0.14, 0.3, delta, grid)
        P(f"grid {name} delta={delta:.6f}: alpha_hat={a_:.6f}  H_hat={h_:.6f}  bias H={h_-0.14:+.6f}")
# ---------------------------------------------------------------- RV measurement-noise bias (project extension)
P("== RV-noise bias: log RV = log IV + eps, Var(eps)=psi1(M/2) (Gaussian returns, M intraday returns)")
for M in (78, 288, 13):
    ve = sp.polygamma(1, M / 2)           # Var log(chi2_M/M)
    me = sp.digamma(M / 2) - np.log(M / 2)  # E log(chi2_M/M)
    for gname, grid in (("1..30", np.arange(1, 31)), ("1..100", np.arange(1, 101))):
        D = grid.astype(float)
        m = 0.09 * D ** 0.28 + 2 * ve / 4    # log sigma scale: eps/2
        X = np.column_stack([np.ones_like(D), np.log(D)])
        b, s = np.linalg.lstsq(X, np.log(m), rcond=None)[0]
        P(f"M={M}: Var(eps)={ve:.6f} E(eps)={me:.6f}; grid {gname}: H_hat={s/2:.6f} (bias {s/2-0.14:+.6f}) nu_hat={np.exp(b/2):.6f}")

# ---------------------------------------------------------------- fracdiff and Bartlett
P("== fracdiff weights d=0.4")
d = 0.4
pi = [1.0]
for j in range(1, 101):
    pi.append(pi[-1] * (j - 1 - d) / j)
pi = np.array(pi)
pig = sp.gamma(np.arange(101) - d) / (sp.gamma(-d) * sp.gamma(np.arange(101) + 1))
P(f"pi_0..6={pi[:7]}; gamma-form max rel diff over 0..100={np.max(np.abs(pi/pig-1)):.2e}")
P(f"partial sum 0..100 = {pi.sum():.12f}; closed Gamma(101-d)/(Gamma(1-d)Gamma(101))={np.exp(sp.gammaln(101-d)-sp.gammaln(1-d)-sp.gammaln(101)):.12f}")
P("== Bartlett SE fixture: rho_hat=(0.5,0.25,0.125), N=100")
rh = np.array([0.5, 0.25, 0.125]); N = 100
for k in (1, 2, 3):
    se = np.sqrt((1 + 2 * np.sum(rh[: k - 1] ** 2)) / N)
    se_wrong = np.sqrt((1 + 2 * (1 + np.sum(rh[: k - 1] ** 2))) / N)
    P(f"k={k}: SE={se:.10f} (with rho_0 included: {se_wrong:.10f})")

# ---------------------------------------------------------------- V(t) expected slope on iid input
P("== V(t): exact expected sample variance of overlapping t-sums of iid (sigma^2=1), regress log E[V] on log t")
for Nn in (3500, 5000):
    ts = np.arange(1, 101)
    EV = []
    for t in ts:
        n = Nn - t + 1
        # Var(Sbar) = (1/n^2) sum_i sum_k max(0, t-|i-k|)
        lag = np.arange(-(t - 1), t)
        cnt = n - np.abs(lag)
        cnt = np.where(cnt > 0, cnt, 0)
        vs = np.sum(cnt * (t - np.abs(lag))) / n ** 2
        EV.append(n / (n - 1) * (t - vs))
    EV = np.array(EV)
    X = np.column_stack([np.ones(100), np.log(ts)])
    P(f"N={Nn}: slope of log E[V(t)] on log t, t=1..100 = {np.linalg.lstsq(X, np.log(EV), rcond=None)[0][1]:.6f}; E[V(100)]/100={EV[-1]/100:.6f}")
