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
    price_generalized(S, K, discount_factor, total_variance, right="call", carry_factor=1.0,
                      greeks=False, *, tau=None)                          [R-exact, Eq. 38 / 40]
        Merton (1973) Eq. 38 / 40 on a discount factor P (number or DiscountCurve), an integrated
        variance T_eff (number or VarianceSpec) and a carry factor c. measure "Q", model_id
        "black_scholes:generalized". See "Generalized form" below.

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

Generalized form (``price_generalized``; Merton 1973 Eq. 38 / 40; Phase 5 contract §6.1, M3)
    Inputs: P = ``discount_factor`` (> 0; a DiscountCurve gives P = curve.df(tau)), T_eff =
    ``total_variance`` (>= 0; a VarianceSpec gives T_eff = spec.total_variance(tau)), c =
    ``carry_factor`` (> 0: e^{-q tau}, or (S - PV)/S from DividendSchedule.escrowed_spot(S, tau,
    curve) / S), ``tau`` (None or a scalar clock > 1e-12 years). T_eff is the variance of ln(S/P)
    to expiry (ERRATA ME-23: sigma^2 + delta^2 - 2 rho sigma delta with stochastic bond prices).
        x = S c / (K P),   d1 = ln x / sqrt(T_eff) + sqrt(T_eff) / 2,   d2 = d1 - sqrt(T_eff)
        V = w [S c N(w d1) - K P N(w d2)]   (= K P y(x, T_eff), y = [x erfc(h1) - erfc(h2)] / 2,
        h1,2 = -(ln x +- T_eff / 2) / sqrt(2 T_eff); Eq. 40)
    Single owner of the math: ``bsm.price`` is called on the unit clock, T = 1 with r1 = -ln P,
    sigma1 = sqrt(T_eff), q1 = -ln c, whatever ``tau`` is, so the price and the choice of bsm's
    zero-variance branch (sigma1 <= 1e-12, i.e. T_eff <= 1e-24) depend on (S, K, P, T_eff, c)
    only (review R3-F5: on the tau clock the branch test sqrt(T_eff / tau) <= 1e-12 priced a
    T_eff = 1e-20 cell at 3.79e-9 for tau <= 1e3 and at 0 for tau = 1e6). The flat equivalents of
    the clock, T* = tau (1.0 without one), r* = -ln P / T*, sigma* = sqrt(T_eff / T*),
    q* = -ln c / T*, are reported in the diagnostics. Limits follow bsm: T_eff = 0 gives the
    discounted forward intrinsic max(0, w (S c - K P)); S = 0 gives call 0, put K P.
    Greeks (opt-in): always delta = w c N(w d1), gamma = c phi(d1) / (S sqrt T_eff) and the
    extras dV_dDF = -w K N(w d2), dV_dTeff = S c phi(d1) / (2 sqrt T_eff), dV_dcarry = w S N(w d1)
    (ERRATA ME-23 definitions). With ``tau``: also the flat-equivalent standard Greeks at
    (tau, r*, sigma*, q*): vega = dV/dsigma* = 2 sigma* tau dV_dTeff, rho = dV/dr* (q* fixed) =
    -tau P dV_dDF, epsilon = -tau c dV_dcarry, theta = BS theta at the flat equivalents, i.e. the
    constant-zero-rate roll (``diagnostics["theta_convention"]``). They are the exact rescalings
    of bsm's unit-clock Greeks (P, T_eff, c are the same at both clocks): vega = sqrt(tau) vega1,
    rho = tau rho1, epsilon = tau epsilon1, theta = theta1 / tau. Without ``tau`` vega, theta,
    rho and epsilon are None (they need a clock). bsm's ``rho_b`` extra is not carried.
    T_eff = 0 (or T_eff <= 1e-24, or S = 0): the extras are set explicitly from bsm's forward side
    I in {0, 1/2, 1} (1/2 only at the unresolvable forward kink x = 1): dV_dDF = -w K I,
    dV_dcarry = w S I, dV_dTeff = 0 off the kink and NaN with a ``diagnostics["warnings"]`` entry
    at the kink (the 1/sqrt(T_eff) divergence, owner decision R2); no RuntimeWarning.
    Units: dV_dDF price per 1.00 of discount factor; dV_dTeff price per 1.00 of total variance
    (decimal^2); dV_dcarry price per 1.00 of carry factor (``diagnostics["sensitivity_units"]``).
    Diagnostics: per-cell DF, T_eff, carry, r_eq, sigma_eq, q_eq; tau, T_star; bsm's limit counts.
    Signature departure from the functional head (contract §0.3): the spec's Eq. 38 argument
    order (DF and T_eff replace T, r, sigma; carry after right) with keyword-only ``tau``.
    Limitations: theta is the flat-equivalent roll, not a curve roll (deferred); ``tau`` must
    exceed 1e-12 years (bsm's expiry threshold; the clock only scales the flat equivalents and
    the clock Greeks, which are not meaningful below it); the live extras are bsm's unit-clock
    rho / epsilon / vega divided by P, c and 2 sigma1 (relative error a few ulp times |ln P|).

Sources (generalized form): Merton (1973) Eq. 35-40; SPEC_MERTON_1973 §3.5, §6.1; catalog
    ME.C03, ME.C04; ERRATA ME-23 (T_eff and the generalized Greeks), ME-13 (tail accuracy c = 64),
    ME-10 (homogeneity), M7 (Eq. 38 / 40 verified correct); Phase 5 contract §0.3 M3, §6.1.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array, finalize
from .._util.validate import check_finite_or_nan
from ..core.curves import DiscountCurve, VarianceSpec
from ..core.result import GreekVector, PricingResult
from ..greeks import bsm as _bsm

__all__ = ["price", "black76_price", "d1", "d2", "price_generalized"]

#: bsm's expiry / zero-vol threshold (``dlab.greeks.bsm._TINY``): price_generalized refuses a clock
#: tau at or below it and takes bsm's zero-variance branch at sqrt(T_eff) <= it (unit clock)
_TAU_MIN = 1e-12
_GEN_MODEL = "black_scholes:generalized"
_GEN_UNITS = {
    "dV_dDF": "dV/dP (P = discount factor to expiry): price per 1.00 of discount factor",
    "dV_dTeff": ("dV/dT_eff (T_eff = total variance of ln(S/P) to expiry): price per 1.00 of "
                 "total variance (decimal^2)"),
    "dV_dcarry": ("dV/dc (c = carry factor e^{-q tau} or (S - PV)/S): price per 1.00 of carry "
                  "factor"),
}
_GEN_UNITS_CLOCK = {
    "vega": ("dV/dsigma_eq, sigma_eq = sqrt(T_eff / tau) (flat-equivalent sigma; = 2 sigma_eq tau "
             "dV_dTeff): price per 1.00 of volatility"),
    "rho": ("dV/dr_eq with q_eq fixed, P = e^{-r_eq tau} (flat-equivalent zero rate; = -tau P "
            "dV_dDF): price per 1.00 of rate (continuous)"),
    "epsilon": ("dV/dq_eq with r_eq fixed, c = e^{-q_eq tau} (= -tau c dV_dcarry): price per 1.00 "
                "of yield (continuous)"),
    "theta": ("dV/dt at fixed r_eq, sigma_eq, q_eq (flat-equivalent constant-zero-rate roll): "
              "price per calendar year"),
}
_GEN_DIAG_KEYS = ("DF", "T_eff", "carry", "r_eq", "sigma_eq", "q_eq")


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


# --------------------------------------------------------------------------------------------- #
# Merton (1973) Eq. 38 / 40: generalized inputs (discount factor, total variance, carry factor)
# --------------------------------------------------------------------------------------------- #
def _gen_tau(tau: Any) -> float | None:
    """None or a finite scalar clock > 1e-12 years (bsm's expiry threshold)."""
    if tau is None:
        return None
    if isinstance(tau, (bool, np.bool_)) or np.ndim(tau) != 0:
        raise ValueError(f"tau must be None or a scalar > 0 (years), got {tau!r}")
    t = as_float_array(tau, "tau")
    check_finite_or_nan(tau=t)
    tv = float(t)
    if not tv > 0.0:
        raise ValueError(f"tau must be > 0 (years to expiry), got {tv!r}")
    if not tv > _TAU_MIN:
        raise ValueError(f"tau must exceed {_TAU_MIN:g} years (bsm's expiry threshold: the clock "
                         f"Greeks and flat equivalents are not resolvable below it), got {tv!r}; "
                         "pass tau=None for a clock-free price")
    return tv


def _gen_positive(x: Any, name: str, *, allow_zero: bool = False) -> np.ndarray:
    a = as_float_array(x, name)
    check_finite_or_nan(**{name: a})
    with np.errstate(invalid="ignore"):
        bad = (a < 0.0) if allow_zero else (a <= 0.0)
        if np.any(bad):
            raise ValueError(f"{name} must be {'>= 0' if allow_zero else '> 0'}")
    return a


def price_generalized(S, K, discount_factor, total_variance, right="call", carry_factor=1.0,
                      greeks: bool = False, *, tau=None) -> PricingResult:
    """Merton (1973) Eq. 38 / 40: European price on (discount factor, total variance, carry).

    V = w [S c N(w d1) - K P N(w d2)], d1 = ln(S c / (K P)) / sqrt(T_eff) + sqrt(T_eff) / 2.
    ``discount_factor`` P > 0 (array, or a DiscountCurve evaluated at ``tau``);
    ``total_variance`` T_eff >= 0 (array, or a VarianceSpec evaluated at ``tau``);
    ``carry_factor`` c > 0 (e^{-q tau} or the escrowed-spot ratio); ``tau`` None or a scalar
    > 1e-12 years (required with a curve or a variance spec; enables the flat-equivalent vega,
    rho, epsilon and theta). The math is ``dlab.greeks.bsm`` at the flat equivalents (module
    docstring, "Generalized form"). Greeks are opt-in; the extras dV_dDF, dV_dTeff, dV_dcarry are
    always attached with ``greeks=True``. measure "Q", model_id "black_scholes:generalized".
    Shapes follow R1; NaN propagates cell by cell; +/-inf and out-of-domain inputs raise
    ValueError naming the argument."""
    greeks = _bsm._check_flag(greeks, "greeks")
    tau_v = _gen_tau(tau)
    if isinstance(discount_factor, DiscountCurve):
        if tau_v is None:
            raise ValueError("tau is required when discount_factor is a DiscountCurve "
                             "(P = curve.df(tau))")
        DF = np.asarray(discount_factor.df(tau_v), dtype=np.float64)
    else:
        DF = _gen_positive(discount_factor, "discount_factor")
    if isinstance(total_variance, VarianceSpec):
        if tau_v is None:
            raise ValueError("tau is required when total_variance is a VarianceSpec "
                             "(T_eff = spec.total_variance(tau))")
        Teff = _gen_positive(total_variance.total_variance(tau_v), "total_variance", allow_zero=True)
    else:
        Teff = _gen_positive(total_variance, "total_variance", allow_zero=True)
    c = _gen_positive(carry_factor, "carry_factor")
    scalar = all_scalar(S, K, DF, Teff, c, right)

    T_star = 1.0 if tau_v is None else tau_v
    with np.errstate(invalid="ignore", divide="ignore"):
        # bsm on the unit clock (price independent of tau; review R3-F5)
        r1, sig1, q1 = -np.log(DF), np.sqrt(Teff), -np.log(c)
        # the flat equivalents of the clock (diagnostics; == r1, sig1, q1 without tau)
        r_eq, sig_eq, q_eq = r1 / T_star, np.sqrt(Teff / T_star), q1 / T_star
    base = _bsm.price(S, K, 1.0, r1, sig1, q1, right, greeks)
    shape = np.shape(base.price)
    Sa = np.broadcast_to(as_float_array(S, "S"), shape)
    Ka = np.broadcast_to(as_float_array(K, "K"), shape)
    DFb, Tb, cb = (np.broadcast_to(x, shape) for x in (DF, Teff, c))
    sb, rb, qb = (np.broadcast_to(x, shape) for x in (sig_eq, r_eq, q_eq))
    s1b = np.broadcast_to(sig1, shape)

    diag: dict[str, Any] = {"model": _GEN_MODEL}
    for key in ("n_zero_vol_limit", "n_zero_spot_limit", "n_expiry_limit", "n_overflow",
                "greeks_order"):
        if key in base.diagnostics:
            diag[key] = base.diagnostics[key]
    warns = list(base.diagnostics.get("warnings", []))
    for key, val in zip(_GEN_DIAG_KEYS, (DFb, Tb, cb, rb, sb, qb)):
        diag[key] = np.array(val, dtype=np.float64)
    diag["tau"] = tau_v
    diag["T_star"] = T_star

    gv = None
    if greeks:
        gv, kink_warn = _gen_greeks(base.greeks, Sa, Ka, DFb, Tb, cb, s1b, tau_v)
        if kink_warn:
            warns.append("T_eff = 0 at the forward kink (S c == K P within rounding): dV_dTeff "
                         "diverges like 1/sqrt(T_eff) and is NaN (owner decision R2); dV_dDF and "
                         "dV_dcarry use the half convention")
        units = dict(_GEN_UNITS)
        if tau_v is not None:
            units.update(_GEN_UNITS_CLOCK)
            diag["theta_convention"] = "flat_equivalent_constant_zero_rate_roll"
        diag["sensitivity_units"] = units
    if warns:
        diag["warnings"] = warns
    res = PricingResult(np.asarray(base.price, dtype=np.float64), gv, diagnostics=diag,
                        measure="Q", model_id=_GEN_MODEL)
    return finalize(res, scalar, shape=shape, diagnostics_keys=_GEN_DIAG_KEYS)


def _gen_greeks(g, S, K, DF, Teff, c, sig, tau: float | None):
    """Delta / gamma (always), the DF / T_eff / carry extras, and with a clock ``tau`` the
    flat-equivalent vega, theta, rho, epsilon, from bsm's unit-clock Greeks ``g`` (T = 1,
    sigma1 = ``sig`` = sqrt(T_eff)): the clock Greeks are their exact rescalings vega1 sqrt(tau),
    theta1 / tau, rho1 tau, epsilon1 tau."""
    shape = S.shape
    arr = {n: np.broadcast_to(np.asarray(getattr(g, n), dtype=np.float64), shape)
           for n in ("delta", "gamma", "vega", "theta", "rho", "epsilon")}
    nan_in = np.isnan(S) | np.isnan(K) | np.isnan(DF) | np.isnan(Teff) | np.isnan(c)
    with np.errstate(invalid="ignore"):
        flat = ~nan_in & ((sig <= _TAU_MIN) | (S == 0.0))      # bsm's forward-moneyness branch
    live = ~nan_in & ~flat
    kink = flat & np.isnan(arr["gamma"])                       # bsm's Dirac cell (R2)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        # live cells (unit clock): bsm rho = w K P N(w d2), epsilon = -w S c N(w d1),
        # vega = S c phi(d1)
        d_df = -arr["rho"] / np.where(live, DF, 1.0)
        d_c = -arr["epsilon"] / np.where(live, c, 1.0)
        sig_safe = np.where(sig > 0.0, sig, 1.0)
        d_te = arr["vega"] / (2.0 * sig_safe)
        # flat cells: bsm delta = w e^{-q1} I = w c I with I in {0, 1/2, 1}; w I recovered exactly
        wI = np.round(2.0 * arr["delta"] / np.where(flat, c, 1.0)) / 2.0
    dV_dDF = np.where(live, d_df, np.where(flat, -K * wI + 0.0, np.nan))
    dV_dcarry = np.where(live, d_c, np.where(flat, S * wI + 0.0, np.nan))
    flat_te = np.where(sig > 0.0, d_te, np.where(kink, np.nan, 0.0))
    dV_dTeff = np.where(live, d_te, np.where(flat, flat_te, np.nan))
    extras ={"dV_dDF": dV_dDF, "dV_dTeff": dV_dTeff, "dV_dcarry": dV_dcarry}
    if tau is None:
        kw = dict.fromkeys(("vega", "theta", "rho", "epsilon"))
    else:   # unit clock -> tau clock at the same P, T_eff, c (sigma* = sigma1 / sqrt(tau), ...)
        kw = {"vega": arr["vega"] * math.sqrt(tau), "theta": arr["theta"] / tau,
              "rho": arr["rho"] * tau, "epsilon": arr["epsilon"] * tau}
    gv = GreekVector(delta=np.array(arr["delta"]), gamma=np.array(arr["gamma"]),
                     vega=None if kw["vega"] is None else np.array(kw["vega"]),
                     theta=None if kw["theta"] is None else np.array(kw["theta"]),
                     rho=None if kw["rho"] is None else np.array(kw["rho"]),
                     extras=extras,
                     epsilon=None if kw["epsilon"] is None else np.array(kw["epsilon"]))
    kink_warn = bool(np.any(kink & (Teff == 0.0)))
    return gv, kink_warn
