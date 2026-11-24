"""Generalized Black-Scholes(-Merton) European pricer — Model 1 (thin front end).

Purpose
    Closed-form European call/put price and raw-calculus Greeks under geometric Brownian motion
    with continuous carry b = r - q, fully vectorized (numpy broadcasting over S, K, T, r, sigma,
    q and an optional array of rights). Stocks (q = 0), indices (q = dividend yield), futures
    (``black76_price``, or q = r), FX / Garman-Kohlhagen (q = r_foreign).

    ALL of the math (equations, Greeks to third order, degenerate limits and their table, input
    policy) lives in :mod:`dlab.greeks.bsm`, the single owner of closed-form generalized-BSM
    math; this module keeps the Phase 1 API and delegates.

API
    price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, higher_order=False)
        greeks=True: delta gamma vega theta rho epsilon + extras["rho_b"] (= -T V, b-fixed rho);
        higher_order=True (needs greeks=True): also vanna volga charm veta speed zomma color
        ultima. measure "Q", model_id "black_scholes".
    black76_price(F, K, T, r, sigma, right="call", greeks=False, *, higher_order=False)
        Black-76 on the forward: delta / gamma are d/dF, theta at fixed F, rho at fixed F = -T V.
        measure "Q", model_id "black76".
    d1(S, K, T, r, sigma, q=0.0), d2(...): floored helpers (sigma, T >= 1e-12).

Equations (w = +1 call, -1 put; v = sigma sqrt(T); phi, N = standard normal pdf, cdf)
    d1 = [ln(S/K) + (r - q) T] / v + v/2,   d2 = d1 - v
    V     = w [S e^{-qT} N(w d1) - K e^{-rT} N(w d2)]
    delta = w e^{-qT} N(w d1)               gamma = e^{-qT} phi(d1) / (S v)
    vega  = S e^{-qT} phi(d1) sqrt(T)       rho   = w K T e^{-rT} N(w d2)   (q fixed)
    theta = dV/dt = -S e^{-qT} phi(d1) sigma / (2 sqrt T)
                    + w [q S e^{-qT} N(w d1) - r K e^{-rT} N(w d2)]
    (higher orders: see dlab.greeks.bsm)

Units
    T in years (ACT/365F); r, q, sigma annualized decimals. Greeks are raw calculus and opt-in
    (``greeks=True``): vega per 1.00 of sigma, rho per 1.00 of r with q held fixed, epsilon per
    1.00 of q, theta per calendar year (theta = dV/dt = -dV/dT). Display scaling lives in
    ``dlab.greeks.units``.

Degenerate limits (full table in dlab.greeks.bsm)
    * sigma <= 1e-12 (any T >= 0) and S = 0: forward moneyness, I = 1[w x > 0] with
      x = ln(S/K) + (r - q) T evaluated accurately (sign(r - q) at T = 0, S = K); half convention
      only at a true forward kink -- x == 0 or not resolvable in floats, |x| <= 16 eps
      (|ln S/K| + |(r - q) T|), e.g. K = S e^{(r-q)T} computed in floats -- where gamma is NaN
      (owner decision R2; was 0 in Phase 1) and vega is its sigma -> 0+ limit
      S e^{-qT} sqrt(T) phi(0). Phase 1 decided such cells by the sign of the rounded gap.
    * T <= 1e-12 with sigma > 0: spot moneyness at T = 0 (payoff, delta w 1[w(S - K) > 0]);
      at S = K theta and gamma diverge and are NaN (R2; gamma was 0 in Phase 1).
    Dirac / divergent cells are listed in ``diagnostics["warnings"]`` when ``greeks=True``.

Input policy
    ValueError for S < 0, K <= 0, T < 0, sigma < 0, +/-inf in any input (D-inf), None or
    non-numeric input, an unknown ``right``, ``greeks`` / ``higher_order`` flags that are not
    bools. NaN propagates cell by cell. A value beyond the float range (e.g. e^{-rT} for
    r T < -709.78) is NaN with ``diagnostics["n_overflow"]`` and a warning, never inf. Return
    shapes follow owner decision R1: all inputs 0-d -> Python floats, else ndarrays of the
    broadcast shape (Phase 1 returned 0-d arrays for scalar input).

Sources: Black & Scholes (1973) eq. (13); Merton (1973) generalized carry; Black (1976);
    SPEC_DERIVATIVES_LAB §3.1; SPEC_black_scholes_1973 v1 §3.7 / v2 §6.1; SPEC_GREEK_PNL_ATTRIBUTION
    §6 A1, §9.3 #2; catalog BS.C02, BS.C03, MS.C05, GV.C01, GP.C01; ERRATA BS-14, MS-13, GP-14,
    MS-15 (Black-76 rho = -T V), MS-20, MS-21, GV-02 (rho labels); Phase 2 contract §0 (R1, R2), §4.

Limitations
    * The degenerate thresholds are absolute: sigma <= 1e-12 is treated as sigma = 0 and
      T <= 1e-12 (about 30 microseconds) as T = 0, so a T in (0, 1e-12] with sigma > 0 returns
      the undiscounted payoff and T = 0 Greeks.
    * Dirac cells (owner decision R2) are NaN; a PDE residual there is NaN by design.
    * Continuity across the sigma / T thresholds holds off a neighbourhood of the kinks
      (|ln(S/K) + (r - q) T| >> 1e-12 sqrt(T); |ln(S/K)| >> 1e-6 sigma), see dlab.greeks.bsm.
    * d1 is evaluated as [ln(S/K) + (r - q) T] / v + v / 2 (huge sigma: call -> S e^{-qT},
      put -> K e^{-rT}); its last bits differ from Phase 1's [ln(S/K) + (r - q + sigma^2/2) T] / v
      (<= 4.4 eps x natural scale on a normal grid, equally accurate).
    * ``rho`` holds q fixed; the futures (b-fixed) rho -T V is ``greeks.extras["rho_b"]``
      (ERRATA MS-15) and is the ``rho`` of ``black76_price``.
"""
from __future__ import annotations

from ..core.result import PricingResult
from ..greeks import bsm as _bsm

__all__ = ["price", "black76_price", "d1", "d2"]


def _order(greeks: bool, higher_order: bool) -> int:
    higher_order = _bsm._check_flag(higher_order, "higher_order")
    greeks = _bsm._check_flag(greeks, "greeks")
    if higher_order and not greeks:
        raise ValueError("higher_order=True needs greeks=True (Greeks are opt-in)")
    return 3 if higher_order else 1


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right="call",
    greeks: bool = False,
    *,
    higher_order: bool = False,
) -> PricingResult:
    """European option price under generalized BSM. Returns PricingResult (measure "Q",
    model_id "black_scholes"); raw-calculus Greeks attached only when ``greeks=True``
    (first order + epsilon + extras["rho_b"]; ``higher_order=True`` adds the second- and
    third-order Greeks).

    Degenerate cells (sigma <= 1e-12 or S = 0: forward-moneyness limits; T <= 1e-12: payoff and
    spot-moneyness limits) are handled in closed form; see dlab.greeks.bsm. Raises ValueError for
    out-of-domain, infinite, None or non-numeric inputs."""
    return _bsm.price(S, K, T, r, sigma, q, right, greeks, order=_order(greeks, higher_order))


def black76_price(F, K, T, r, sigma, right="call", greeks: bool = False, *,
                  higher_order: bool = False) -> PricingResult:
    """Black-76 European option on a forward / futures price F: V = e^{-rT} w [F N(w d1) -
    K N(w d2)]. Greeks: delta, gamma w.r.t. F; theta at fixed F; rho at fixed F (= -T V);
    epsilon None. measure "Q", model_id "black76". See dlab.greeks.bsm.black76."""
    return _bsm.black76(F, K, T, r, sigma, right, greeks, order=_order(greeks, higher_order))


def d1(S, K, T, r, sigma, q=0.0):
    """d1 of generalized BSM. sigma and T are floored at 1e-12 (no limit handling); same input
    policy as :func:`price` (ValueError for K <= 0, sigma < 0, T < 0, S < 0, inf or None); S = 0
    gives -inf without a RuntimeWarning."""
    return _bsm.d1(S, K, T, r, sigma, q)


def d2(S, K, T, r, sigma, q=0.0):
    """d2 = d1 - sigma sqrt(T) of generalized BSM (floors and input policy as :func:`d1`)."""
    return _bsm.d2(S, K, T, r, sigma, q)
