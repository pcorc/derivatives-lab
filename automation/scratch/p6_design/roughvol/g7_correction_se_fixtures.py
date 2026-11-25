"""E12 correction bias (exact), OLS-reported SE vs MC sd of H_hat, rolling-window H_hat sd, YW/HAR fixtures,
simulated realized/forecast ratio for the variance forecast and the total-variance target."""
import sys
import numpy as np
from scipy import linalg
sys.path.insert(0, r"<scratch>\p6_design\roughvol")
from rvlib import fgn_dh, m_offset, ols, kernel_left, cH  # noqa: E402


def mse_unit(w, D, H):
    K = w.size
    j = np.arange(K)
    col = j.astype(float) ** (2 * H)
    return np.sum(w * (D + j) ** (2 * H)) - 0.5 * w @ linalg.matmul_toeplitz((col, col), w)


H, nu = 0.14, 0.3
print("== E12 paper correction vs exact unconditional ratio E[sigma^2_{t+D}]/forecast = exp(2 nu^2 D^2H (MSE_unit - c))")
for D in (1, 5, 20):
    w = kernel_left(H, D, 1000)
    mu = mse_unit(w, D, H)
    print(f"D={D}: MSE_unit/D^2H={mu/D**(2*H):.5f} c={cH(H):.5f} ratio={np.exp(2*nu**2*(mu-cH(H)*D**(2*H))):.6f}")

print("== MC check (point-sampled fBM log sigma, known H,nu, K=1000 full history): mean realized/forecast")
rng = np.random.default_rng(424242)
n_paths, N = 400, 1300
inc = nu * fgn_dh(N - 1, H, rng, n_paths=n_paths)
ls = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)], axis=1) - 5.0
s = 2 * ls
for D in (1, 5, 20):
    w = kernel_left(H, D, 1000)
    k = 1000 + 50   # origin with full 1000-lag history
    ratios = []
    for kk in range(k, N - D, 25):
        shat = s[:, kk - np.arange(1000)] @ w
        fc = np.exp(shat + 2 * cH(H) * nu ** 2 * D ** (2 * H))
        ratios.append(np.exp(s[:, kk + D]) / fc)
    r = np.array(ratios).ravel()
    print(f"D={D}: mean ratio={r.mean():.5f} (naive SE {r.std(ddof=1)/np.sqrt(n_paths):.5f}, per-origin samples correlated)")

print("== total-variance target, constant history: closed form vs per-horizon kernel sum (H=.14 nu=.3 s0=log 1e-4)")
s0 = np.log(1e-4)
for D in (5, 20):
    tv = sum(np.exp(s0 + 2 * cH(H) * nu ** 2 * j ** (2 * H)) for j in range(1, D + 1))
    hist = np.full(1000, s0)
    tv2 = sum(np.exp(kernel_left(H, j, 1000) @ hist + 2 * cH(H) * nu ** 2 * j ** (2 * H)) for j in range(1, D + 1))
    print(f"D={D}: closed {tv:.15e} kernel {tv2:.15e} rel {tv2/tv-1:.1e}")

print("== reported OLS SE of H_hat (=SE(zeta_2)/2) vs MC sd over seeds, T=3500")
for Hh in (0.10, 0.14, 0.30):
    est, ses = [], []
    for sd in range(200):
        x = np.concatenate([[0.0], np.cumsum(0.3 * fgn_dh(3499, Hh, np.random.default_rng(77000 + sd))[0])])
        m2 = m_offset(x, [2.0], list(range(1, 31)))[0]
        b, se, r2 = ols(np.log(np.arange(1, 31)), np.log(m2))
        est.append(b[1] / 2); ses.append(se[1] / 2)
    print(f"H={Hh}: MC sd={np.std(est, ddof=1):.5f}  median reported OLS SE={np.median(ses):.5f}  ratio={np.std(est, ddof=1)/np.median(ses):.2f}")

print("== trailing-window H_hat spread (H=.14, nu=.3) by window length")
for L in (300, 500, 1000, 2000):
    est = []
    for sd in range(200):
        x = np.concatenate([[0.0], np.cumsum(0.3 * fgn_dh(L - 1, 0.14, np.random.default_rng(88000 + sd))[0])])
        m2 = m_offset(x, [2.0], list(range(1, 31)))[0]
        est.append(ols(np.log(np.arange(1, 31)), np.log(m2))[0][1] / 2)
    est = np.array(est)
    print(f"L={L}: mean err {est.mean()-0.14:+.4f} sd {est.std(ddof=1):.4f} P(H_hat outside (0.02,0.45))={np.mean((est<=0.02)|(est>=0.45)):.3f}")

print("== Yule-Walker fixtures")
phi = np.array([0.5, -0.3])
# true AR(2) ACF: rho1 = phi1/(1-phi2), rho2 = phi1 rho1 + phi2
r1 = phi[0] / (1 - phi[1]); r2 = phi[0] * r1 + phi[1]
print(f"AR(2) true rho1={r1:.15f} rho2={r2:.15f}; YW on true ACF -> {np.linalg.solve(np.array([[1, r1],[r1, 1]]), np.array([r1, r2]))}")
y = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1, 2], float)
z = y - y.mean(); n = y.size
acv = np.array([z[: n - k] @ z[k:] for k in range(4)]) / n
for p in (1, 2, 3):
    ph = np.linalg.solve(linalg.toeplitz(acv[:p]), acv[1: p + 1])
    sig2 = acv[0] - ph @ acv[1: p + 1]
    print(f"fixture y={y.astype(int).tolist()}: biased acov={acv[:p+1]} YW p={p}: phi={ph} innov var (biased)={sig2:.12f}")
# iterated D-step forecast from the fixture, p=2
ph = np.linalg.solve(linalg.toeplitz(acv[:2]), acv[1:3])
hist = [z[-1], z[-2]]
fc = []
for _ in range(3):
    nx = ph[0] * hist[0] + ph[1] * hist[1]
    fc.append(nx + y.mean()); hist = [nx, hist[0]]
print(f"iterated YW(2) forecasts D=1,2,3 = {np.array(fc)}")

print("== HAR regressors on y = 0..29 at t=29")
y = np.arange(30.0)
for name, (n5, n20) in (("paper (6,21 terms)", (6, 21)), ("corsi (5,22 terms)", (5, 22))):
    print(f"{name}: daily={y[29]} weekly mean={y[30-n5:30].mean()} monthly mean={y[30-n20:30].mean()}; "
          f"paper-literal divisors (1/5,1/20) on these windows: {y[30-n5:30].sum()/5}, {y[30-n20:30].sum()/20}")
