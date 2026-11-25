"""Independent numpy/scipy helpers for the P7 surface / calibration design probes (no dlab imports)."""
import math
import numpy as np
from scipy.special import ndtr, gammaln


def black(F, K, T, sigma, DF, call=True):
    """Black-76 present value DF*E[(F_T-K)^+] (call) / put."""
    F, K, T, sigma, DF = np.broadcast_arrays(*(np.asarray(x, float) for x in (F, K, T, sigma, DF)))
    s = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    c = DF * (F * ndtr(d1) - K * ndtr(d2))
    p = DF * (K * ndtr(-d2) - F * ndtr(-d1))
    call = np.broadcast_to(np.asarray(call), c.shape)
    return np.where(call, c, p)


def black_vega(F, K, T, sigma, DF):
    s = sigma * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    return DF * F * np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) * np.sqrt(T)


def iv_bisect(price, F, K, T, DF, call=True, lo=1e-6, hi=5.0, n_iter=200):
    """Vectorized bisection Black-76 IV (independent of dlab). NaN outside (intrinsic, upper)."""
    price, F, K, T, DF = np.broadcast_arrays(*(np.asarray(x, float) for x in (price, F, K, T, DF)))
    call = np.broadcast_to(np.asarray(call), price.shape)
    a = np.full(price.shape, lo)
    b = np.full(price.shape, hi)
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        v = black(F, K, T, m, DF, call)
        up = v < price
        a = np.where(up, m, a)
        b = np.where(up, b, m)
        if np.all(b - a <= 1e-15 * b):
            break
    out = 0.5 * (a + b)
    lower = np.where(call, DF * np.maximum(F - K, 0), DF * np.maximum(K - F, 0))
    upper = np.where(call, DF * F, DF * K)
    bad = ~((price > lower) & (price < upper))
    return np.where(bad, np.nan, out)


def merton_price(S, K, T, r, q, sigma, lam, muj, delta, call=True, kmax=120):
    """Merton (1976) series, log-space Poisson weights over lambda' T (independent)."""
    K = np.asarray(K, float)
    m = math.exp(muj + 0.5 * delta * delta)
    lp = lam * m * T
    k = np.arange(kmax + 1)
    lw = -lp + k * math.log(lp) - gammaln(k + 1) if lp > 0 else np.where(k == 0, 0.0, -np.inf)
    w = np.exp(lw)
    sk = np.sqrt(sigma**2 + k * delta**2 / T)
    rk = r - lam * (m - 1.0) + k * math.log(m) / T
    F = S * np.exp((rk - q) * T)            # forward under r_k
    DFk = np.exp(-rk * T)
    px = black(F[:, None], K[None, :], T, sk[:, None], DFk[:, None], call)
    return (w[:, None] * px).sum(axis=0)


# ---------------- Heston (independent: Lewis 2001 single integral, u - i/2 contour) -----------
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def heston_cf_logret(u, T, kappa, theta, xi, rho, v0):
    """E[exp(i u x)], x = ln(S_T/F) under Q (Gatheral / Albrecher form, complex u allowed)."""
    u = np.asarray(u, complex)
    beta = kappa - rho * xi * 1j * u
    d = np.sqrt(beta * beta + xi * xi * (u * u + 1j * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    D = (beta - d) / (xi * xi) * (1 - e) / (1 - g * e)
    C = kappa * theta / (xi * xi) * ((beta - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
    return np.exp(C + D * v0)


def heston_call_lewis(S, K, T, r, q, kappa, theta, xi, rho, v0, umax=None, npanel=40):
    """Lewis: C = S e^{-qT} - sqrt(S K) e^{-(r+q)T/2}/pi * Int_0^inf Re[e^{iuk} phi(u - i/2)]/(u^2+1/4) du,
    k = ln(F/K) ... written with F: C = DF*(F - sqrt(F K)/pi * Int Re[e^{i u ln(F/K)} phi(u - i/2)]/(u^2 + 1/4) du).
    Composite Gauss-Legendre on (0, umax] with npanel panels of 64 nodes."""
    K = np.atleast_1d(np.asarray(K, float))
    DF = math.exp(-r * T)
    F = S * math.exp((r - q) * T)
    if umax is None:
        umax = max(200.0, 60.0 / math.sqrt(max(v0, theta) * T))
    edges = np.concatenate([[0.0], np.geomspace(1e-3, umax, npanel)])
    a, b = edges[:-1], edges[1:]
    u = (0.5 * (b - a))[:, None] * _GL_X[None, :] + (0.5 * (a + b))[:, None]
    w = (0.5 * (b - a))[:, None] * _GL_W[None, :]
    u, w = u.ravel(), w.ravel()
    phi = heston_cf_logret(u - 0.5j, T, kappa, theta, xi, rho, v0)
    kk = np.log(F / K)
    integrand = np.real(np.exp(1j * np.outer(kk, u)) * phi[None, :]) / (u * u + 0.25)[None, :]
    I = integrand @ w
    return DF * (F - np.sqrt(F * K) / math.pi * I)
