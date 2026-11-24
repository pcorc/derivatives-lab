"""Independent generalized-BSM golden oracle for the Phase 3 tests (contract §0.5; never imports dlab).

Every "independent closed form" golden of Phase 3 (exposure, translate, scenarios, Taylor, revaluation,
attribution) is regenerated from this module or from in-test scipy, never from ``dlab.greeks.bsm`` or
``dlab.models``. It is a deliberately plain textbook transcription, written separately from dlab's
engine (scipy ``ndtr`` for N, an explicit exp for the density, no shared helpers), and validated in
``tests/infra/test_p3_oracle.py`` against central finite differences of its own price, the erfc oracle
``tests/greeks/_bsm_oracle.py``, put-call / PDE identities and printed benchmarks.

Model (generalized Black-Scholes-Merton, cost of carry b = r - q, tau = T years to expiry):
    d1 = [ln(S/K) + (b + sigma^2/2) tau] / (sigma sqrt(tau)),  d2 = d1 - sigma sqrt(tau)
    w = +1 for a call, -1 for a put
    V       = w [S e^{-q tau} N(w d1) - K e^{-r tau} N(w d2)]
    delta   = w e^{-q tau} N(w d1)                                   dV/dS
    gamma   = e^{-q tau} n(d1) / (S sigma sqrt(tau))                 d2V/dS2
    vega    = S e^{-q tau} n(d1) sqrt(tau)                           dV/dsigma (per 1.00 sigma)
    theta   = -S e^{-q tau} n(d1) sigma / (2 sqrt(tau))
              + w [q S e^{-q tau} N(w d1) - r K e^{-r tau} N(w d2)]  dV/dt = -dV/dtau, per calendar year
    rho     = w K tau e^{-r tau} N(w d2)                             dV/dr, q fixed
    epsilon = -w S tau e^{-q tau} N(w d1)                            dV/dq, r fixed
    rho_b   = -tau V  (= rho + epsilon)                              dV/dr, b fixed (ERRATA GV-02)
    vanna   = -e^{-q tau} n(d1) d2 / sigma                           d2V/dS dsigma
    volga   = vega d1 d2 / sigma                                     d2V/dsigma2
    charm   = w q e^{-q tau} N(w d1)
              - e^{-q tau} n(d1) (2 b tau - d2 sigma sqrt(tau)) / (2 tau sigma sqrt(tau))
                                                                     d(delta)/dt per year
    veta    = vega [q + b d1/(sigma sqrt(tau)) - (1 + d1 d2)/(2 tau)]  d(vega)/dt per year
    speed   = -gamma/S [1 + d1/(sigma sqrt(tau))]                    d(gamma)/dS
    zomma   = gamma (d1 d2 - 1) / sigma                              d(gamma)/dsigma
    color   = gamma [q + b d1/(sigma sqrt(tau)) + (1 - d1 d2)/(2 tau)]  d(gamma)/dt per year
    ultima  = vega/sigma^2 [d1 d2 (d1 d2 - 1) - d1^2 - d2^2]          d3V/dsigma3
    theta_tt = d2V/dt2 = -d(theta)/dtau by a central tau difference, h = min(1e-5, tau/10)
               (ERRATA GP-10/GP-15); ``theta_tt_pde`` is the exact form r theta - b S charm
               - 1/2 sigma^2 S^2 color, obtained by differentiating the BSM PDE in tau (used as a
               cross-check of the difference).

Units: raw calculus (dlab.core.result.GREEK_UNITS conventions): price units per unit of the variable;
every time Greek is d/dt per calendar year (t = calendar time, tau = T - t).

Domain: S >= 0, K > 0, tau >= 0, sigma >= 0, finite r and q; +/-inf or a value outside the domain
raises ValueError (``right`` must be "call" / "put", scalar or array). NaN propagates. ``price``
returns the exact limits on the degenerate cells: tau = 0 -> payoff max(w(S - K), 0); sigma = 0 or
S = 0 with tau > 0 -> discounted forward intrinsic max(w(S e^{-q tau} - K e^{-r tau}), 0). Greeks
are defined on the regular domain only (tau > 0, sigma > 0, S > 0) and are NaN elsewhere.

Shapes: all-scalar inputs give Python floats; any array input gives a broadcast float64 ndarray
(shape (1,) stays (1,)).

``implied_vol(price, S, K, T, r, q, right)`` inverts ``price`` by Brent on [0, 10] per element:
exactly 0.0 when the price equals the sigma = 0 bound, NaN outside [bound, price(sigma = 10)).

Sources: Phase 3 interface contract §0.5 (oracle), §12.4 (golden-value rule); Haug, The Complete
Guide to Option Pricing Formulas (2007) §2.1-§2.3 (generalized BSM Greeks); ERRATA GV-02 (rho_b),
GP-10, GP-15 (central tau differences), GP claims M1/M3/M4 (charm, dV/dq, put-call identities).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

__all__ = [
    "GREEK_NAMES", "d1d2", "price", "delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b",
    "vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima", "theta_tt",
    "theta_tt_pde", "greeks", "implied_vol",
]

#: the GreekVector field names this oracle provides (dlab.core.result.GREEK_FIELDS order)
GREEK_NAMES: tuple[str, ...] = (
    "delta", "gamma", "vega", "theta", "rho", "epsilon",
    "vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima",
)

_SQ2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------------------------- #
# input handling
# --------------------------------------------------------------------------------------------- #
def _sign(right: Any) -> np.ndarray:
    arr = np.asarray(right)
    if arr.dtype.kind not in "US":
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    ok = (arr == "call") | (arr == "put")
    if not np.all(ok):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return np.where(arr == "call", 1.0, -1.0)


def _prep(S, K, T, r, sigma, q, right):
    names = ("S", "K", "T", "r", "sigma", "q")
    arrs = []
    scalar = np.ndim(right) == 0
    for name, x in zip(names, (S, K, T, r, sigma, q)):
        a = np.asarray(x, dtype=float)
        if a.ndim:
            scalar = False
        if np.any(np.isinf(a)):
            raise ValueError(f"{name} must not be +/-inf")
        arrs.append(a)
    S, K, T, r, sigma, q = arrs
    with np.errstate(invalid="ignore"):
        for name, a, bad in (("S", S, S < 0), ("K", K, K <= 0), ("T", T, T < 0), ("sigma", sigma, sigma < 0)):
            if np.any(bad):
                raise ValueError(f"{name} is outside the oracle's domain")
    w = _sign(right)
    return scalar, np.broadcast_arrays(S, K, T, r, sigma, q, w)


def _out(x: np.ndarray, scalar: bool):
    x = np.asarray(x, dtype=float)
    return float(x) if scalar else x.copy()


def _core(S, K, T, r, sigma, q, w):
    """Regular-domain intermediates; irregular cells use dummy inputs and are masked by callers."""
    reg = (T > 0) & (sigma > 0) & (S > 0) & np.isfinite(K) & np.isfinite(r) & np.isfinite(q)
    Ts = np.where(reg, T, 1.0)
    ss = np.where(reg, sigma, 1.0)
    Ss = np.where(reg, S, 1.0)
    Ks = np.where(reg, K, 1.0)
    rs = np.where(reg, r, 0.0)
    qs = np.where(reg, q, 0.0)
    rt = np.sqrt(Ts)
    v = ss * rt
    b = rs - qs
    d1 = (np.log(Ss / Ks) + (b + 0.5 * ss * ss) * Ts) / v
    d2 = d1 - v
    dq = np.exp(-qs * Ts)
    dr = np.exp(-rs * Ts)
    n1 = np.exp(-0.5 * d1 * d1) / _SQ2PI
    N1 = ndtr(w * d1)
    N2 = ndtr(w * d2)
    return dict(reg=reg, S=Ss, K=Ks, T=Ts, r=rs, q=qs, sigma=ss, w=w, rt=rt, v=v, b=b, d1=d1, d2=d2,
                dq=dq, dr=dr, n1=n1, N1=N1, N2=N2)


def _all(S, K, T, r, sigma, q, w) -> dict[str, np.ndarray]:
    c = _core(S, K, T, r, sigma, q, w)
    S_, K_, T_, r_, q_, s_ = c["S"], c["K"], c["T"], c["r"], c["q"], c["sigma"]
    w_, rt, v, b, d1, d2 = c["w"], c["rt"], c["v"], c["b"], c["d1"], c["d2"]
    dq, dr, n1, N1, N2 = c["dq"], c["dr"], c["n1"], c["N1"], c["N2"]
    value = w_ * (S_ * dq * N1 - K_ * dr * N2)
    gam = dq * n1 / (S_ * v)
    veg = S_ * dq * n1 * rt
    out = {
        "value": value,
        "delta": w_ * dq * N1,
        "gamma": gam,
        "vega": veg,
        "theta": -S_ * dq * n1 * s_ / (2.0 * rt) + w_ * (q_ * S_ * dq * N1 - r_ * K_ * dr * N2),
        "rho": w_ * K_ * T_ * dr * N2,
        "epsilon": -w_ * S_ * T_ * dq * N1,
        "rho_b": -T_ * value,
        "vanna": -dq * n1 * d2 / s_,
        "volga": veg * d1 * d2 / s_,
        "charm": w_ * q_ * dq * N1 - dq * n1 * (2.0 * b * T_ - d2 * v) / (2.0 * T_ * v),
        "veta": veg * (q_ + b * d1 / v - (1.0 + d1 * d2) / (2.0 * T_)),
        "speed": -gam / S_ * (1.0 + d1 / v),
        "zomma": gam * (d1 * d2 - 1.0) / s_,
        "color": gam * (q_ + b * d1 / v + (1.0 - d1 * d2) / (2.0 * T_)),
        "ultima": veg / s_**2 * (d1 * d2 * (d1 * d2 - 1.0) - d1 * d1 - d2 * d2),
    }
    reg = c["reg"]
    return {k: np.where(reg, x, np.nan) for k, x in out.items()}


# --------------------------------------------------------------------------------------------- #
# public functions
# --------------------------------------------------------------------------------------------- #
def d1d2(S, K, T, r, sigma, q=0.0):
    """(d1, d2) on the regular domain (NaN elsewhere)."""
    scalar, (S, K, T, r, sigma, q, w) = _prep(S, K, T, r, sigma, q, "call")
    with np.errstate(all="ignore"):
        c = _core(S, K, T, r, sigma, q, w)
        d1 = np.where(c["reg"], c["d1"], np.nan)
        d2 = np.where(c["reg"], c["d2"], np.nan)
    return _out(d1, scalar), _out(d2, scalar)


def price(S, K, T, r, sigma, q=0.0, right="call"):
    """Generalized-BSM value per unit of underlying, with the exact tau = 0 / sigma = 0 / S = 0 limits."""
    scalar, (S, K, T, r, sigma, q, w) = _prep(S, K, T, r, sigma, q, right)
    with np.errstate(all="ignore"):
        reg = (T > 0) & (sigma > 0) & (S > 0)
        reg_value = _all(S, K, T, r, sigma, q, w)["value"]
        fwd_intrinsic = np.maximum(w * (S * np.exp(-q * T) - K * np.exp(-r * T)), 0.0)
        payoff = np.maximum(w * (S - K), 0.0)
        out = np.where(reg, reg_value, np.where(T == 0, payoff, fwd_intrinsic))
        anynan = np.isnan(S) | np.isnan(K) | np.isnan(T) | np.isnan(r) | np.isnan(sigma) | np.isnan(q)
        out = np.where(anynan, np.nan, out)  # any missing input -> missing value
    return _out(out, scalar)


def _price_scalar(s: float, k: float, t: float, r: float, sig: float, q: float, w: float) -> float:
    """Scalar fast path of ``price`` for the IV root finder (same formulas, inputs pre-validated)."""
    if t == 0.0:
        return max(w * (s - k), 0.0)
    dq, dr = math.exp(-q * t), math.exp(-r * t)
    if sig == 0.0 or s == 0.0:
        return max(w * (s * dq - k * dr), 0.0)
    v = sig * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * sig * sig) * t) / v
    d2 = d1 - v
    return w * (s * dq * float(ndtr(w * d1)) - k * dr * float(ndtr(w * d2)))


def _greek(name):
    def fn(S, K, T, r, sigma, q=0.0, right="call"):
        scalar, arrs = _prep(S, K, T, r, sigma, q, right)
        with np.errstate(all="ignore"):
            x = _all(*arrs)[name]
        return _out(x, scalar)
    fn.__name__ = name
    fn.__qualname__ = name
    fn.__doc__ = (f"Raw {name} of the generalized BSM value (see the module docstring); "
                  "NaN off the regular domain.")
    return fn


delta = _greek("delta")
gamma = _greek("gamma")
vega = _greek("vega")
theta = _greek("theta")
rho = _greek("rho")
epsilon = _greek("epsilon")
rho_b = _greek("rho_b")
vanna = _greek("vanna")
volga = _greek("volga")
charm = _greek("charm")
veta = _greek("veta")
speed = _greek("speed")
zomma = _greek("zomma")
color = _greek("color")
ultima = _greek("ultima")


def _theta_tt_arrays(S, K, T, r, sigma, q, w):
    with np.errstate(all="ignore"):
        h = np.minimum(1e-5, T / 10.0)
        hp = np.where(T > 0, h, 1.0)
        up = _all(S, K, T + hp, r, sigma, q, w)["theta"]
        dn = _all(S, K, np.where(T > 0, T - hp, 1.0), r, sigma, q, w)["theta"]
        x = -(up - dn) / (2.0 * hp)
        reg = (T > 0) & (sigma > 0) & (S > 0)
    return np.where(reg, x, np.nan)


def theta_tt(S, K, T, r, sigma, q=0.0, right="call"):
    """d2V/dt2 = -d(theta)/dtau by a central tau difference, h = min(1e-5, tau/10) (per year^2)."""
    scalar, arrs = _prep(S, K, T, r, sigma, q, right)
    return _out(_theta_tt_arrays(*arrs), scalar)


def theta_tt_pde(S, K, T, r, sigma, q=0.0, right="call"):
    """Exact d2V/dt2 = r theta - b S charm - 1/2 sigma^2 S^2 color (BSM PDE differentiated in tau)."""
    scalar, (S, K, T, r, sigma, q, w) = _prep(S, K, T, r, sigma, q, right)
    with np.errstate(all="ignore"):
        g = _all(S, K, T, r, sigma, q, w)
        x = r * g["theta"] - (r - q) * S * g["charm"] - 0.5 * sigma**2 * S**2 * g["color"]
    return _out(x, scalar)


def greeks(S, K, T, r, sigma, q=0.0, right="call") -> dict[str, Any]:
    """Every quantity at once: value, the 14 GREEK_NAMES, rho_b and theta_tt."""
    scalar, arrs = _prep(S, K, T, r, sigma, q, right)
    with np.errstate(all="ignore"):
        g = _all(*arrs)
        g["theta_tt"] = _theta_tt_arrays(*arrs)
    g["value"] = np.asarray(price(S, K, T, r, sigma, q, right), dtype=float)
    keys = ("value", *GREEK_NAMES, "rho_b", "theta_tt")
    return {k: _out(g[k], scalar) for k in keys}


def implied_vol(value, S, K, T, r, q=0.0, right="call", *, sigma_hi: float = 10.0):
    """Brent inversion of ``price`` on [0, sigma_hi] per element.

    Exactly 0.0 when ``value`` equals the sigma = 0 bound; NaN below it, at or above
    price(sigma_hi), at tau = 0 or for any NaN input. The root reprices ``value`` to ~1e-15 S; the
    sigma error is that price rounding divided by vega (<= 2e-13 relative at vega > 1e-2, but 3e-8
    on a deep-ITM cell with vega 4e-6), so compare low-vega IVs through prices, not sigma.
    """
    scalar, (S, K, T, r, _, q, w) = _prep(S, K, T, r, 0.0, q, right)
    P = np.asarray(value, dtype=float)
    scalar = scalar and P.ndim == 0
    shape = np.broadcast_shapes(P.shape, S.shape)
    P, S, K, T, r, q, w = (np.broadcast_to(a, shape) for a in (P, S, K, T, r, q, w))
    out = np.full(shape, np.nan)
    for idx in np.ndindex(shape):
        p, s, k, t, rr, qq, ww = (float(a[idx]) for a in (P, S, K, T, r, q, w))
        if any(math.isnan(x) for x in (p, s, k, t, rr, qq)) or t <= 0.0:
            continue

        def f(sig, s=s, k=k, t=t, rr=rr, qq=qq, ww=ww, p=p):
            return _price_scalar(s, k, t, rr, sig, qq, ww) - p

        lo = f(0.0)
        if lo == 0.0:
            out[idx] = 0.0
            continue
        hi = f(sigma_hi)
        if not (lo < 0.0 < hi):
            continue
        out[idx] = brentq(f, 0.0, sigma_hi, xtol=1e-15, rtol=4.0 * np.finfo(float).eps, maxiter=500)
    return _out(out, scalar)
