"""Own numpy/scipy helpers for the Phase 6 roughvol design checks (never imports dlab)."""
import numpy as np
from scipy import special as sp


def gam(k, H):
    k = np.abs(np.asarray(k, float))
    return 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))


def dh_eigs(n, H):
    g = gam(np.arange(n + 1), H)
    c = np.concatenate([g, g[-2:0:-1]])
    return np.fft.fft(c).real


def fgn_dh(n, H, rng, n_paths=1, h=1.0):
    """Exact fGn with spacing h (variance h^{2H}); Wood-Chan circulant embedding, Re part."""
    lam = dh_eigs(n, H)
    if lam.min() < 0:
        raise ValueError("negative eigenvalue")
    m = lam.size
    z = rng.standard_normal((n_paths, 2, m))
    w = np.sqrt(np.maximum(lam, 0) / m) * (z[:, 0] + 1j * z[:, 1])
    y = np.fft.fft(w, axis=-1)
    return y.real[:, :n] * h ** H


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
    beta = np.linalg.lstsq(X, yv, rcond=None)[0]
    r = yv - X @ beta
    n = len(yv)
    s2 = r @ r / (n - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    r2 = 1 - (r @ r) / np.sum((yv - yv.mean()) ** 2)
    return beta, np.sqrt(np.diag(cov)), r2


def fit_H(log_sigma, d_grid=range(1, 31)):
    d_grid = list(d_grid)
    m2 = m_offset(log_sigma, [2.0], d_grid)[0]
    b, se, r2 = ols(np.log(d_grid), np.log(m2))
    return b[1] / 2, np.exp(b[0] / 2)


def Wc(x, H):
    """1 - W(x): normalized kernel mass beyond u = x (complement form, no cancellation)."""
    return sp.betainc(0.5 + H, 0.5 - H, 1 / (1 + np.asarray(x, float)))


def kernel_left(H, D, K):
    k = np.arange(K)
    w = Wc(k / D, H) - Wc((k + 1) / D, H)
    return w / w.sum()


def cH(H):
    return np.exp(sp.gammaln(1.5 - H) - sp.gammaln(H + 0.5) - sp.gammaln(2 - 2 * H))


def fou_paths(n_days, H, nu, m, alpha, x0, rng, steps_per_day=1, n_paths=1):
    """Euler-drift fOU on log sigma with exact fGn increments at spacing 1/steps_per_day (days)."""
    n = n_days * steps_per_day
    dt = 1.0 / steps_per_day
    dW = fgn_dh(n, H, rng, n_paths=n_paths, h=dt)
    X = np.empty((n_paths, n + 1))
    X[:, 0] = x0
    a = alpha * dt
    for i in range(n):
        X[:, i + 1] = X[:, i] + nu * dW[:, i] + a * (m - X[:, i])
    return X
