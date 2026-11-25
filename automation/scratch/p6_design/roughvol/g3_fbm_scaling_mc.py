"""Own Davies-Harte fGn + own m(q,Delta) estimator: eigenvalue scan, lag-1 corr, closed-loop H recovery."""
import numpy as np
from scipy import special as sp, linalg
import time

def gam(k, H):
    k = np.abs(np.asarray(k, float))
    return 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))

def dh_eigs(n, H):
    g = gam(np.arange(n + 1), H)
    c = np.concatenate([g, g[-2:0:-1]])          # length 2n
    return np.fft.fft(c).real

def fgn_dh(n, H, rng, n_paths=1):
    lam = dh_eigs(n, H)
    if lam.min() < 0:
        raise ValueError("negative eigenvalue")
    m = lam.size
    z = rng.standard_normal((n_paths, 2, m))
    w = np.sqrt(lam / m) * (z[:, 0] + 1j * z[:, 1])
    y = np.fft.fft(w, axis=-1)
    return y.real[:, :n]

def m_offset(x, q_grid, d_grid):
    out = np.empty((len(q_grid), len(d_grid)))
    for jd, D in enumerate(d_grid):
        vals = np.zeros(len(q_grid))
        for j in range(D):
            inc = np.abs(np.diff(x[j::D]))
            vals += np.array([np.mean(inc ** q) for q in q_grid])
        out[:, jd] = vals / D
    return out

def m_overlap(x, q_grid, d_grid):
    out = np.empty((len(q_grid), len(d_grid)))
    for jd, D in enumerate(d_grid):
        inc = np.abs(x[D:] - x[:-D])
        out[:, jd] = [np.mean(inc ** q) for q in q_grid]
    return out

def ols(xv, yv):
    X = np.column_stack([np.ones_like(xv), xv])
    beta, res, *_ = np.linalg.lstsq(X, yv, rcond=None)
    r = yv - X @ beta
    n = len(yv)
    s2 = r @ r / (n - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    r2 = 1 - (r @ r) / np.sum((yv - yv.mean()) ** 2)
    return beta, np.sqrt(np.diag(cov)), r2

print("== Davies-Harte min eigenvalue / max eigenvalue")
for n in (100, 4096, 84000):
    row = []
    for H in (0.02, 0.05, 0.10, 0.14, 0.30, 0.45, 0.53, 0.70, 0.95):
        lam = dh_eigs(n, H)
        row.append(f"H={H}:{lam.min():.3e}")
    print(f"n={n}: " + " ".join(row))

print("== lag-1 correlation, n=200000, H=0.14, seed 12345")
rng = np.random.default_rng(12345)
x = fgn_dh(200000, 0.14, rng)[0]
x0 = x - x.mean()
r1 = (x0[1:] @ x0[:-1]) / (x0 @ x0)
print(f"rho1_hat={r1:.5f} theory={2**(2*0.14-1)-1:.5f}  approx SE(rho1) ~ {np.sqrt((1-r1**2)**2/200000 * 1):.5f} (iid-like bound)")
# sample autocov vs E15 at lags 0..3 with batch SE (100 x 2000)
xs = fgn_dh(2000, 0.14, np.random.default_rng(7), n_paths=400)
acv = np.array([[np.mean(p[:2000 - k] * p[k:]) for k in range(4)] for p in xs])
print("sample autocov lags 0..3 (mean, SE over 400 paths of 2000):", acv.mean(0), acv.std(0, ddof=1) / np.sqrt(400), "theory", gam(np.arange(4), 0.14))

print("== Cholesky vs DH covariance: max |empirical cov - theory| over 20000 paths n=16")
n = 16
C = linalg.toeplitz(gam(np.arange(n), 0.14))
L = np.linalg.cholesky(C)
zc = np.random.default_rng(1).standard_normal((20000, n)) @ L.T
zd = fgn_dh(n, 0.14, np.random.default_rng(2), n_paths=20000)
print("chol:", np.abs(np.cov(zc.T) - C).max(), " DH:", np.abs(np.cov(zd.T) - C).max(), " (SE of a cov entry ~ sqrt(2/20000)=", np.sqrt(2/20000), ")")
# Cholesky near H->0
for H in (0.02, 0.01, 0.005):
    C = linalg.toeplitz(gam(np.arange(3500), H))
    ev = np.linalg.eigvalsh(C)
    print(f"H={H}, n=3500 Toeplitz min eig={ev.min():.3e} cond={ev.max()/ev.min():.3e}")

print("== closed loop: 100 seeds, T=3500 points, nu=0.3, offset-averaged m(q,D), D=1..30")
q_grid = [0.5, 1, 1.5, 2, 3]
d_grid = list(range(1, 31))
ld = np.log(d_grid)
t0 = time.time()
for H in (0.10, 0.14, 0.30):
    Hs, nus, r2min, zq_spread, maxrel = [], [], [], [], []
    mq1 = []
    for s in range(100):
        rng = np.random.default_rng(1000 + s)
        inc = 0.3 * fgn_dh(3499, H, rng)[0]
        x = np.concatenate([[0.0], np.cumsum(inc)]) - 5.0   # log sigma path, length 3500
        mo = m_offset(x, q_grid, d_grid)
        mv = m_overlap(x, q_grid, d_grid)
        maxrel.append(np.max(np.abs(mv / mo - 1)))
        zetas = []
        r2s = []
        for iq, q in enumerate(q_grid):
            b, se, r2 = ols(ld, np.log(mo[iq]))
            zetas.append(b[1]); r2s.append(r2)
            if q == 2:
                Hs.append(b[1] / 2); nus.append(np.exp(b[0] / 2))
        zetas = np.array(zetas)
        zq_spread.append(np.ptp(zetas / np.array(q_grid)))
        r2min.append(min(r2s))
        mq1.append(mo[:, 0] / (np.array([2 ** (q / 2) * np.exp(sp.gammaln((q + 1) / 2)) / np.sqrt(np.pi) for q in q_grid]) * 0.3 ** np.array(q_grid)))
    Hs = np.array(Hs); err = Hs - H
    print(f"H={H}: mean err={err.mean():+.5f} (SE {err.std(ddof=1)/10:.5f}) sd={err.std(ddof=1):.5f} max|err|={np.abs(err).max():.4f} "
          f"share|err|<=0.02: {np.mean(np.abs(err)<=0.02):.2f}; nu_hat mean={np.mean(nus):.4f} sd={np.std(nus,ddof=1):.4f}; "
          f"min R2 over q,seeds={np.min(r2min):.4f}; zeta_q/q spread median={np.median(zq_spread):.4f} max={np.max(zq_spread):.4f}; "
          f"offset-vs-overlap max rel={np.max(maxrel):.2e}; m(q,1)/(K_q nu^q) mean={np.mean(mq1,0)}")
print(f"elapsed {time.time()-t0:.1f}s")
