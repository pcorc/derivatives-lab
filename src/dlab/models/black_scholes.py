"""Generalized Black-Scholes(-Merton) European pricer — Model 1.

Purpose
    Closed-form European call/put price and raw-calculus Greeks under geometric Brownian motion
    with continuous carry b = r - q, fully vectorized (numpy broadcasting over S, K, T, r, sigma,
    q). Stocks (q = 0), indices (q = dividend yield), futures / Black-76 (q = r), FX /
    Garman-Kohlhagen (q = r_foreign).

Equations (w = +1 call, -1 put; v = sigma sqrt(T); phi, N = standard normal pdf, cdf)
    d1 = [ln(S/K) + (r - q) T] / v + v/2,   d2 = d1 - v
    V     = w [S e^{-qT} N(w d1) - K e^{-rT} N(w d2)]
    delta = w e^{-qT} N(w d1)               gamma = e^{-qT} phi(d1) / (S v)
    vega  = S e^{-qT} phi(d1) sqrt(T)       rho   = w K T e^{-rT} N(w d2)
    theta = dV/dt = -S e^{-qT} phi(d1) sigma / (2 sqrt T) + w [q S e^{-qT} N(w d1) - r K e^{-rT} N(w d2)]

Units
    T in years (ACT/365F); r, q, sigma annualized decimals. Greeks are raw calculus and opt-in
    (``greeks=True``): vega per 1.00 of sigma, rho per 1.00 of r with q held fixed, theta per
    calendar year (theta = dV/dt = -dV/dT). Display scaling lives in ``dlab.greeks.units``.

Degenerate limits (docs/conventions.md §2, §5)
    * sigma -> 0 (sigma <= 1e-12, any T >= 0) and S = 0: FORWARD moneyness. With the discounted
      forward gap g = S e^{-qT} - K e^{-rT} and I = 1[w g > 0] (I = 1/2 at a forward kink):
          V = (w g)^+,  delta = w e^{-qT} I,  gamma = 0,  vega = 0,
          theta = w (q S e^{-qT} - r K e^{-rT}) I,  rho = w K T e^{-rT} I.
      These are the sigma -> 0+ limits of the live formulas, so the BS PDE
      theta + (r - q) S delta + 1/2 sigma^2 S^2 gamma - r V = 0 holds at sigma = 0 and nothing jumps
      across the threshold. Ties of the float gap (g == 0) are broken by the forward log-moneyness
      x = ln(S/K) + (r - q) T (the float gap rounds to 0 at S = K for T ~ 1e-15), and at T = 0
      with S = K, where x = 0 too, by its T -> 0+ limit sign(r - q): I = 1[w (r - q) > 0]. So at
      sigma = 0, S = K the Greeks are continuous in T down to T = 0 (old code: delta w/2 and
      theta w (qS - rK)/2 at T = 0 against w and w (q - r) S just above it). The half value is kept
      only at a true forward kink (x == 0 with T > 0, or S = K with r == q): delta, theta and rho
      take their sigma -> 0+ limit (the half value); vega is its sigma -> 0+ limit
      S e^{-qT} sqrt(T) phi(0) (the one-sided derivative dV/dsigma at 0+, finite); gamma diverges
      there and is reported as 0 with a ``diagnostics["warnings"]`` entry. S = 0 lands in this
      branch for every T: call 0, put K e^{-rT}, call delta 0, put delta -e^{-qT}.
    * T -> 0 with sigma > 0 (T <= 1e-12): SPOT moneyness, values taken at T = 0. With
      I = 1[w (S - K) > 0] (1/2 at S = K): V = (w (S - K))^+ (the payoff), delta = w I,
      gamma = vega = rho = 0, theta = w (q S - r K) I off the strike (the T -> 0+ limit). Exactly at
      S = K theta diverges like -S sigma phi(0) / (2 sqrt T) and is returned as NaN; gamma also
      diverges there (a Dirac mass) and is reported as 0 with a diagnostic warning
      (MS-20: vega -> 0).

Input policy
    ValueError for S < 0, K <= 0, T < 0, sigma < 0 (elementwise over arrays) or an unknown
    ``right`` (dlab._util.validate), and for any input given as None (or a list holding None):
    ``np.asarray(None, float)`` is NaN, so None would otherwise price silently to NaN. A NaN in any
    input gives NaN price and Greeks in that cell, without raising or warning.

Diagnostics
    ``n_zero_vol_limit``: non-NaN cells with sigma <= 1e-12; ``n_zero_spot_limit``: non-NaN cells
    with S = 0 (both priced by the forward-moneyness branch; a cell with S = 0 and sigma = 0 counts
    in both); ``n_expiry_limit``: cells with sigma > 1e-12, S > 0 and T <= 1e-12. With
    ``greeks=True``, ``warnings`` lists the Dirac / divergent cells described above.

Sources: Black & Scholes (1973) eq. (13); Merton (1973) generalized carry; SPEC_DERIVATIVES_LAB
    §3.1; SPEC_black_scholes_1973 v1 §3.7 / v2 §6.1; SPEC_GREEK_PNL_ATTRIBUTION §6 A1, §9.3 #2;
    ERRATA BS-14, MS-13, GP-14 (sigma = 0 forward-moneyness Greeks, PDE at sigma = 0, no jump at
    the threshold), MS-20 (T -> 0: vega -> 0, gamma diverges at the strike), MS-21 (theta sign:
    an ATM put with r = 10%, sigma = 10%, T = 1 legitimately has theta = +0.398).

Limitations
    * The degenerate thresholds are absolute: sigma <= 1e-12 is treated as sigma = 0 (price error
      below S sqrt(T) * 4e-13) and T <= 1e-12 (about 30 microseconds) as T = 0, so a T in
      (0, 1e-12] with sigma > 0 returns the undiscounted payoff and T = 0 Greeks.
    * Dirac cells (OPEN OWNER DECISION, Phase 1 review r1[2]): gamma is reported as a finite 0 where
      it is a Dirac mass / diverges (sigma = 0 at the forward-ATM kink; T = 0 at S = K with
      sigma > 0), because the legacy suite pins gamma == 0 at T = 0 (test_pricing_core). In the
      T = 0, S = K, sigma > 0 cell theta, which diverges too, is NaN while gamma is 0, so the two
      divergent terms of the PDE are treated differently and the PDE residual there is NaN. Both
      cells are flagged in ``diagnostics["warnings"]`` when ``greeks=True``; the alternatives
      (NaN or +inf gamma in both cells) await the owner.
    * Infinite inputs (sigma = inf, T = inf, r = +/-inf) are not part of the input policy and are
      not specially handled. d1 is evaluated as (ln(S/K) + (r - q + sigma^2/2) T) / v, so sigma^2
      overflows for sigma beyond about 1e154 and the price is then a wrong finite number, not the
      sigma -> inf limit (call S e^{-qT}, put K e^{-rT}); such sigma are outside any meaningful
      input range and are not guarded.
    * ``rho`` holds q fixed; the futures (b-fixed) rho -T V is not returned here (ERRATA MS-15).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .._util.validate import check_lognormal_inputs, check_right
from ..core.market import _check_not_none
from ..core.result import GreekVector, PricingResult

_TINY = 1e-12
_PHI0 = 1.0 / np.sqrt(2.0 * np.pi)


def _prep(S, K, T, r, sigma, q):
    _check_not_none(S=S, K=K, T=T, r=r, sigma=sigma, q=q)
    S, K, T, r, sigma, q = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    )
    return S, K, T, r, sigma, q


def _d1d2(S, K, T, r, sigma, q):
    sqT = np.sqrt(np.maximum(T, _TINY))
    vsq = np.maximum(sigma, _TINY) * sqT
    with np.errstate(divide="ignore"):  # S = 0 -> d1 = -inf, the correct limit
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vsq
    d2 = d1 - vsq
    return d1, d2, sqT


def _indicator(gap, w):
    """1[w gap > 0], 1/2 where gap == 0, NaN where gap is NaN."""
    return 0.5 * (1.0 + w * np.sign(gap))


def _forward_sign(gap_f, flat, S, K, T, r, q):
    """sign of the forward gap in the sigma = 0 branch, with ties broken by their T -> 0+ limit.

    Where the float gap is exactly 0 the sign of x = ln(S/K) + (r - q) T is used (the gap rounds to
    0 at S = K for T ~ 1e-15 although x = (r - q) T is not 0); at T = 0 (x = 0 at S = K) the
    T -> 0+ limit sign(r - q) is used. 0 remains only at a true forward kink."""
    sgn = np.sign(gap_f)
    tie = flat & (sgn == 0.0)
    if np.any(tie):
        one = np.ones_like(S)
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.log(np.where(tie, S, one) / np.where(tie, K, one)) + (r - q) * T
        x = np.where((x == 0.0) & (T == 0.0), r - q, x)
        sgn = np.where(tie, np.sign(x), sgn)
    return sgn


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    greeks: bool = False,
) -> PricingResult:
    """European option price under generalized BSM. Returns PricingResult;
    greeks (analytic, raw calculus) attached only when ``greeks=True``.

    Degenerate cells (sigma <= 1e-12 or S = 0: forward-moneyness limits; T <= 1e-12: payoff and
    spot-moneyness limits) are handled in closed form; see the module docstring. Raises ValueError
    for out-of-domain inputs and for any input given as None."""
    check_right(right)
    S, K, T, r, sigma, q = _prep(S, K, T, r, sigma, q)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma)
    w = 1.0 if right == "call" else -1.0

    nan_in = np.isnan(S) | np.isnan(K) | np.isnan(T) | np.isnan(r) | np.isnan(sigma) | np.isnan(q)
    with np.errstate(invalid="ignore"):
        zero_vol = ~nan_in & (sigma <= _TINY)
        zero_spot = ~nan_in & (S == 0.0)
        flat = zero_vol | zero_spot                       # forward-moneyness (sigma -> 0) limit
        expired = ~nan_in & ~flat & (T <= _TINY)          # spot-moneyness (T -> 0) limit
    live = ~(flat | expired | nan_in)

    df_r, df_q = np.exp(-r * T), np.exp(-q * T)

    # ---- live formula, evaluated on benign stand-ins outside its domain (no warnings) ----
    one = np.ones_like(S)
    Sl, Kl = np.where(live, S, one), np.where(live, K, one)
    Tl, sl = np.where(live, T, one), np.where(live, sigma, one)
    sqT = np.sqrt(Tl)
    v = sl * sqT
    d1 = (np.log(Sl / Kl) + (r - q + 0.5 * sl**2) * Tl) / v
    d2 = d1 - v
    Nd1, Nd2 = norm.cdf(w * d1), norm.cdf(w * d2)
    px_live = w * (S * df_q * Nd1 - K * df_r * Nd2)

    # ---- sigma -> 0 (and S = 0): forward moneyness ----
    gap_f = S * df_q - K * df_r
    sgn_f = _forward_sign(gap_f, flat, S, K, T, r, q)
    ind_f = _indicator(sgn_f, w)
    px_flat = np.maximum(w * gap_f, 0.0)

    # ---- T -> 0 with sigma > 0: spot moneyness, evaluated at T = 0 ----
    gap_e = S - K
    ind_e = _indicator(gap_e, w)
    px_exp = np.maximum(w * gap_e, 0.0)

    nan = np.full_like(S, np.nan)
    px = np.where(nan_in, nan, np.where(flat, px_flat, np.where(expired, px_exp, px_live)))

    diagnostics = {
        "model": "black_scholes",
        "n_zero_vol_limit": int(np.count_nonzero(zero_vol)),
        "n_zero_spot_limit": int(np.count_nonzero(zero_spot)),
        "n_expiry_limit": int(np.count_nonzero(expired)),
    }

    gv = None
    if greeks:
        phi = norm.pdf(d1)
        delta_l = w * df_q * Nd1
        gamma_l = df_q * phi / (Sl * v)
        vega_l = S * df_q * phi * sqT
        theta_l = -S * df_q * phi * sl / (2.0 * sqT) + w * (q * S * df_q * Nd1 - r * K * df_r * Nd2)
        rho_l = w * K * T * df_r * Nd2

        zero = np.zeros_like(S)
        kink_f = flat & (sgn_f == 0.0)  # true forward kink only (ties broken in _forward_sign)
        with np.errstate(invalid="ignore"):  # "+ 0.0" turns the -0.0 of OTM cells into +0.0
            delta_f = w * df_q * ind_f + 0.0
            vega_f = np.where(kink_f, S * df_q * np.sqrt(T) * _PHI0, zero)
            theta_f = w * (q * S * df_q - r * K * df_r) * ind_f + 0.0
            rho_f = w * K * T * df_r * ind_f + 0.0

            strike_e = expired & (gap_e == 0.0)
            delta_e = w * ind_e + 0.0
            theta_e = np.where(strike_e, np.nan, w * (q * S - r * K) * ind_e + 0.0)

        def pick(f_val, e_val, l_val):
            return np.where(nan_in, nan, np.where(flat, f_val, np.where(expired, e_val, l_val)))

        gv = GreekVector(
            delta=pick(delta_f, delta_e, delta_l),
            gamma=pick(zero, zero, gamma_l),
            vega=pick(vega_f, zero, vega_l),
            theta=pick(theta_f, theta_e, theta_l),
            rho=pick(rho_f, zero, rho_l),
        )
        warns = []
        if np.any(kink_f):
            warns.append(
                "sigma=0 at the forward-ATM kink (S e^{-qT} == K e^{-rT}): delta/theta/rho use the "
                "half convention (their sigma->0+ limits), vega is its sigma->0+ limit "
                "S e^{-qT} sqrt(T) phi(0), gamma (divergent) is reported as 0"
            )
        if np.any(strike_e):
            warns.append(
                "T=0 at S=K with sigma>0: theta diverges and is NaN; gamma (a Dirac mass) is "
                "reported as 0; delta uses the half convention"
            )
        if warns:
            diagnostics["warnings"] = warns
    return PricingResult(price=px, greeks=gv, diagnostics=diagnostics)


def d1(S, K, T, r, sigma, q=0.0):
    """d1 of generalized BSM. sigma and T are floored at 1e-12 (no limit handling); same input
    policy as :func:`price` (ValueError for K <= 0, sigma < 0, T < 0, S < 0 or None); S = 0 gives
    -inf without a RuntimeWarning."""
    S, K, T, r, sigma, q = _prep(S, K, T, r, sigma, q)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma)
    a, _, _ = _d1d2(S, K, T, r, sigma, q)
    return a


def d2(S, K, T, r, sigma, q=0.0):
    """d2 = d1 - sigma sqrt(T) of generalized BSM (floors and input policy as :func:`d1`)."""
    S, K, T, r, sigma, q = _prep(S, K, T, r, sigma, q)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma)
    _, b, _ = _d1d2(S, K, T, r, sigma, q)
    return b
