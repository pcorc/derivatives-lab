"""Independent SABR reference (numpy + decimal only; no dlab imports).

hagan(K, f, T, alpha, beta, rho, nu)        -- Hagan 2002 eq. (2.17a) / spec (S2), stable z/x(z)
hagan_dec(...)                               -- same formula in 50-digit Decimal (reference)
atm_cubic(sig_atm, f, T, beta, rho, nu)      -- coefficients of the alpha cubic
"""
from decimal import Decimal as D, getcontext
import numpy as np

getcontext().prec = 60


def _zx_stable(z, rho):
    """z / x(z), x(z) = ln[(sqrt(1-2 rho z+z^2)+z-rho)/(1-rho)], cancellation-free.
    Works with complex z (complex-step) too."""
    z = np.asarray(z)
    s = np.sqrt(1.0 - 2.0 * rho * z + z * z)
    # arg - 1 = (s - 1 + z)/(1 - rho); s - 1 = (z^2 - 2 rho z)/(s + 1)
    small = np.abs(z) < 1e-6
    zz = np.where(small, 1.0, z)
    ss = np.where(small, 1.0, s)
    inner = ((zz * zz - 2.0 * rho * zz) / (ss + 1.0) + zz) / (1.0 - rho)
    x = np.log1p(inner)
    # for very negative z use (1-rho^2)/(s-(z-rho)) form of s+z-rho
    neg = (np.real(zz) < -1.0)
    arg_neg = (1.0 - rho * rho) / (ss - (zz - rho)) / (1.0 - rho)
    x = np.where(neg, np.log(arg_neg), x)
    ratio = zz / x
    series = 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho * rho) / 12.0 * z * z
    return np.where(small, series, ratio)


def _zx_naive(z, rho):
    z = np.asarray(z, dtype=float)
    x = np.log((np.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho))
    return z / x


def hagan(K, f, T, alpha, beta, rho, nu, zx=_zx_stable):
    K = np.asarray(K)
    fK = f * K
    lfk = np.log(f / K)
    omb = 1.0 - beta
    fkb = fK ** (omb / 2.0)
    denom = fkb * (1.0 + omb**2 / 24.0 * lfk**2 + omb**4 / 1920.0 * lfk**4)
    z = nu / alpha * fkb * lfk
    corr = 1.0 + (omb**2 / 24.0 * alpha**2 / fkb**2 + rho * beta * nu * alpha / (4.0 * fkb)
                  + (2.0 - 3.0 * rho**2) / 24.0 * nu**2) * T
    return alpha / denom * zx(z, rho) * corr


def hagan_dec(K, f, T, alpha, beta, rho, nu):
    K, f, T, alpha, beta, rho, nu = (D(repr(float(v))) for v in (K, f, T, alpha, beta, rho, nu))
    one = D(1)
    fK = f * K
    lfk = (f / K).ln()
    omb = one - beta
    fkb = (omb / 2 * fK.ln()).exp()
    denom = fkb * (one + omb**2 / 24 * lfk**2 + omb**4 / 1920 * lfk**4)
    z = nu / alpha * fkb * lfk
    if z == 0:
        zx = one
    else:
        x = (((one - 2 * rho * z + z * z).sqrt() + z - rho) / (one - rho)).ln()
        zx = z / x
    corr = one + (omb**2 / 24 * alpha**2 / fkb**2 + rho * beta * nu * alpha / (4 * fkb)
                  + (2 - 3 * rho**2) / 24 * nu**2) * T
    return float(alpha / denom * zx * corr)


def hagan_atm(f, T, alpha, beta, rho, nu):
    omb = 1 - beta
    fb = f ** omb
    return alpha / fb * (1 + (omb**2 / 24 * alpha**2 / fb**2 + rho * beta * alpha * nu / (4 * fb)
                              + (2 - 3 * rho**2) / 24 * nu**2) * T)


def atm_cubic(sig, f, T, beta, rho, nu):
    omb = 1 - beta
    fb = f ** omb
    c3 = omb**2 * T / (24 * fb**2)
    c2 = rho * beta * nu * T / (4 * fb)
    c1 = 1 + (2 - 3 * rho**2) * nu**2 * T / 24
    c0 = -sig * fb
    return np.array([c3, c2, c1, c0])


def alpha_from_atm(sig, f, T, beta, rho, nu):
    c = atm_cubic(sig, f, T, beta, rho, nu)
    # strip leading zeros (beta = 1 -> quadratic; beta=1, rho*nu=0 -> linear)
    while abs(c[0]) == 0.0 and len(c) > 1:
        c = c[1:]
    r = np.roots(c)
    real = r[np.abs(r.imag) <= 1e-12 * np.maximum(1.0, np.abs(r))].real
    pos = real[real > 0]
    return (float(pos.min()) if pos.size else np.nan), r


# ---------------- Black-76 ---------------------------------------------------
from scipy.stats import norm
from scipy.special import ndtr


def black76(F, K, T, r, sig, right="call"):
    w = 1.0 if right == "call" else -1.0
    s = sig * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    return np.exp(-r * T) * w * (F * ndtr(w * d1) - K * ndtr(w * d2))


def black76_c(F, K, T, r, sig, right="call"):
    """complex-step friendly Black-76 (uses scipy.special.ndtr which supports complex? no) ->
    implement N via erfc for complex"""
    from scipy.special import erfc
    w = 1.0 if right == "call" else -1.0
    s = sig * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    N = lambda x: 0.5 * erfc(-x / np.sqrt(2.0))
    return np.exp(-r * T) * w * (F * N(w * d1) - K * N(w * d2))
