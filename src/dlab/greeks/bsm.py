"""Closed-form generalized Black-Scholes-Merton price and Greeks to third order (single owner).

Purpose
    The one place in dlab where the closed-form generalized-BSM math lives: European price, every
    raw-calculus Greek up to third order, the degenerate limits (sigma -> 0, T -> 0, S = 0) and
    Black-76 on the forward. ``dlab.models.black_scholes`` delegates all of its math here.
    Fully vectorized: S, K, T, r, sigma, q broadcast with numpy rules, and ``right`` may be
    ``"call"`` / ``"put"`` or an array-like of those strings broadcast with the other inputs, so a
    mixed book needs no masking.

Public API
    price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, order=1) -> PricingResult
    greeks(S, K, T, r, sigma, q=0.0, right="call", *, order=1) -> GreekVector
    black76(F, K, T, r, sigma, right="call", greeks=False, *, order=1) -> PricingResult
    d1(S, K, T, r, sigma, q=0.0), d2(...)                           (floored helpers)
    ORDER_FIELDS: {1: first-order fields, 2: + vanna volga charm veta, 3: every field}
    order 1: delta gamma vega theta rho epsilon (+ extras["rho_b"]); order 2 adds vanna volga
    charm veta; order 3 adds speed zomma color ultima. Fields above the requested order are None.

Equations (w = +1 call, -1 put; tau = T; b = r - q; v = sigma sqrt(tau); e_q = e^{-q tau},
e_r = e^{-r tau}; phi, N = standard normal pdf, cdf; phi = phi(d1); note K e_r phi(d2) = S e_q phi)
    d1 = [ln(S/K) + (b + sigma^2/2) tau] / v,   d2 = d1 - v
         (evaluated as x / v + v / 2 with x = ln(S/K) + b tau: no sigma^2 overflow; within
         4.4 eps x natural scale of the Phase 1 form on a 200k-cell normal grid, same accuracy
         against 50-digit mpmath)
    V       = w [S e_q N(w d1) - K e_r N(w d2)]
    delta   = w e_q N(w d1)                         gamma = e_q phi / (S v)
    vega    = S e_q phi sqrt(tau)
    theta   = -S e_q phi sigma / (2 sqrt tau) + w [q S e_q N(w d1) - r K e_r N(w d2)]
    rho     = w K tau e_r N(w d2)        (q fixed: b moves with r)
    epsilon = -w S tau e_q N(w d1)       (dV/dq, r fixed)
    rho_b   = rho + epsilon = -tau V     (b fixed; futures / Black-76 rho; extras["rho_b"])
    vanna   = -e_q phi d2 / sigma                    volga = vega d1 d2 / sigma
    charm   = w q e_q N(w d1) - e_q phi (2 b tau - d2 v) / (2 tau v)
    veta    = vega [q + b d1 / v - (1 + d1 d2) / (2 tau)]
    speed   = -(gamma / S) (1 + d1 / v)              zomma = gamma (d1 d2 - 1) / sigma
    color   = gamma [q + b d1 / v + (1 - d1 d2) / (2 tau)]
    ultima  = (vega / sigma^2) (d1^2 d2^2 - d1^2 - d2^2 - d1 d2)     (ERRATA GV-16: no singularity)
    Derivation: dd1/dsigma = -d2/sigma, dd2/dsigma = -d1/sigma, dd1/dS = 1/(S v),
    dd1/dtau = (2 b tau - d2 v) / (2 tau v). Every time Greek is d/dt = -d/dtau per calendar year.
    Each closed form was checked against central finite differences of the price (Richardson,
    b != r, calls and puts); the tests in dlab/tests/greeks/ hold that check on a 5x5x5x3 grid.
    Black-76 (``black76``): V = e_r w [F N(w d1) - K N(w d2)] is the q = r, S = F case, so delta,
    gamma, speed are d/dF, theta / charm / veta / color are at fixed F, and rho = -tau V (F fixed;
    ERRATA MS-15); epsilon is not defined (None).

Units
    tau in years (ACT/365F); r, q, sigma annualized decimals. Raw calculus only: vega per 1.00 of
    sigma, rho per 1.00 of r, epsilon per 1.00 of q, theta / charm / veta / color per calendar year.
    Display scaling lives in ``dlab.greeks.units`` (never here). vega_kind is "sigma".

Degenerate limits (thresholds _TINY = 1e-12; values in the order: off the kink | at the kink)
    Branch selection per cell (NaN in any input -> every output NaN, no warning):
      * FLAT (forward moneyness): sigma <= 1e-12 (any T >= 0) or S = 0. Gap g = S e_q - K e_r,
        indicator I = 1[w x > 0] with the forward moneyness x = ln(S/K) + b tau (sign x = sign g),
        evaluated accurately (log1p near S = K). I = 1/2 at a true forward kink: x == 0, or x not
        resolvable in floats, |x| <= 16 eps (|ln S/K| + |b tau|) (about 5x the rounding-error bound
        of x; ``_forward_side``), so a K built as S e^{b tau} in floats is a kink and no cell gets a
        side decided by rounding noise. The band is relative, so S = K with tiny T > 0 keeps the
        side sign(r - q); at T = 0 with S = K the T -> 0+ limit sign(r - q) is used (Phase 1 rule),
        a kink only when r == q. S = 0 is always off the kink. The price is (w g)^+ in every FLAT
        cell (at a kink |g| is at the rounding level).
      * EXPIRED (spot moneyness): sigma > 1e-12, S > 0, T <= 1e-12; values are taken at T = 0,
        I = 1[w (S - K) > 0], I = 1/2 at S = K (the strike cell).
      * LIVE: everything else (closed forms above).
    Values (vega0 = S e_q sqrt(T) phi(0); R2 = owner decision: Dirac / divergent cells are NaN;
    "~ x" gives the rate at which the live value diverges or vanishes):

      FLAT     off the forward kink    at the forward kink (sigma -> 0+ at that point)
      price    (w g)^+                 0
      delta    w e_q I                 w e_q / 2
      gamma    0                       NaN (Dirac, R2; ~ 1/sigma)
      vega     0                       vega0 (one-sided dV/dsigma at 0+)
      theta    w(q S e_q - r K e_r) I  w(q S e_q - r K e_r) / 2
      rho      w K T e_r I             w K T e_r / 2
      epsilon  -w S T e_q I            -w S T e_q / 2
      rho_b    -T V                    0
      vanna    0                       e_q phi(0) sqrt(T) / 2
      volga    0                       0 (= -vega sigma T / 4 -> 0)
      charm    w q e_q I               w q e_q / 2 if r == q, else NaN (the kink moves with t
                                       when b != 0: ~ b / sigma)
      veta     0                       vega0 (q + b/2) - S e_q phi(0) / (2 sqrt T) for T > 0;
                                       NaN at T = 0 (~ -T^-1/2)
      speed    0                       NaN (~ 1/sigma)
      zomma    0                       NaN (~ 1/sigma^2)
      color    0                       NaN (~ 1/sigma)
      ultima   0                       -vega0 T / 4

      EXPIRED  off the strike (S != K)  at the strike (S = K)
      price    (w (S - K))^+            0
      delta    w I                      w / 2
      gamma    0                        NaN (Dirac, R2; ~ T^-1/2)
      vega     0                        0 (MS-20; ~ T^1/2)
      theta    w (q S - r K) I          NaN (~ -S sigma phi(0) / (2 sqrt T))
      rho, epsilon, rho_b   0           0
      vanna    0                        0 (GV-03: bounded, ~ T^1/2)
      volga    0                        0
      charm    w q I                    NaN (~ T^-1/2)
      veta     0                        NaN (~ T^-1/2)
      speed    0                        NaN (~ T^-1/2)
      zomma    0                        NaN (~ T^-1/2)
      color    0                        NaN (~ T^-3/2)
      ultima   0                        0

    Off the kinks every phi(d1) term vanishes faster than any power of 1/sigma (or 1/T), so the
    zeros above are the limits of the live formulas; charm, theta, rho, epsilon keep their N(.)
    terms. Continuity across the thresholds therefore holds only where the live d1 just above
    them is already far in the tail: across sigma = 1e-12 for |x| >> 1e-12 sqrt(T) (about
    |x| > 4e-11 sqrt(T) for |d1| > 40; between the kink band and that, e.g. |x| ~ 1e-15, the FLAT
    cell has vega 0 while the live cell at sigma = 1.0001e-12 has vega ~ vega0), and across
    T = 1e-12 for |ln(S/K)| >> sigma 1e-6 (S within ~1e-6 sigma of K at T just above 1e-12 has a
    live delta near 1/2 against the EXPIRED 0 / 1). Tests: test_bsm_limits.py (|x| > 1e-6).
    The PDE theta + b S delta + 1/2 sigma^2 S^2 gamma - r V = 0 holds in every finite cell (at
    sigma = 0 the gamma term is 0). Where the live
    divergence coefficient happens to vanish (e.g. color at the forward kink when
    q + b/2 + 1/(2T) = 0, charm at S = K, T -> 0 when b = -sigma^2/2) the limit is finite, but the
    cell is still reported NaN (a measure-zero set; never a plausible wrong number).
    ``price(..., greeks=True)`` lists the kink / strike cells in ``diagnostics["warnings"]``;
    ``greeks()`` returns the same NaN cells without diagnostics.

Input policy
    ValueError for S < 0, K <= 0, T < 0, sigma < 0, for +/-inf in any numeric input (D-inf; r and q
    included), for None (or a list holding None) and non-numeric input, for an unknown ``right``
    (scalar or any array element; an empty ``right`` broadcasts with empty inputs), for an invalid
    ``order`` and for a ``greeks`` flag that is not a bool (``greeks="no"`` is truthy). Booleans
    in the numeric inputs (a Python / numpy bool, a bool array, a list holding a bool) raise ValueError
    naming the argument (``_util.arrays.as_real_array``; D-inf "bools are refused where a number is
    required", Phase 6 contract §0.2, review R2-DIST-5; until Phase 6 they were taken as 0 / 1).
    NaN propagates to NaN in its own cell, without warnings. Finite inputs whose value is beyond
    the float range (e^{-rT} or e^{-qT} > 1.8e308, e.g. r T < -709.78; or a Greek such as speed
    at S = 1e-300) give NaN for that value plus a diagnostic, never inf and no RuntimeWarning.
    Return shapes follow R1 (dlab._util.arrays): every input 0-d -> Python floats; otherwise
    ndarrays of the broadcast shape (shape (1,) stays (1,)); the per-cell extras["rho_b"] follows
    the same rule.

Diagnostics (``price``)
    model "black_scholes" (``black76``: "black76"), measure "Q"; counts ``n_zero_vol_limit``
    (non-NaN cells with sigma <= 1e-12), ``n_zero_spot_limit`` (S = 0; ``black76``:
    ``n_zero_forward_limit``), ``n_expiry_limit`` (sigma > 1e-12, S > 0, T <= 1e-12),
    ``n_overflow`` (cells with a value beyond the float range, reported NaN; those cells are not
    counted in the limit counts when e^{-rT} / e^{-qT} overflow); ``greeks_order`` with
    ``greeks=True``; ``warnings`` (Dirac / divergent cells with ``greeks=True``; overflow cells
    always).

Sources: Black & Scholes (1973) eq. (13); Merton (1973) generalized carry; Black (1976);
    SPEC_DERIVATIVES_LAB §3.1; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2 (catalog GV.C01);
    SPEC_GREEK_PNL_ATTRIBUTION §3.3, §6 A1, §9.3 (GP.C01); SPEC_black_scholes_1973 (BS.C02,
    BS.C03); SPEC_MODELS (MS.C05); ERRATA GP-01, GP-02, GP-14, GP-17, GP-18, GV-01, GV-02 (rho
    label: q fixed; rho_b = -tau V), GV-03 (vanna bounded, divergence rates), GV-16 (ultima
    form), GV-18 (sigma -> 0 kink at the forward), GV-19, BS-14, MS-13, MS-15 (Black-76 rho),
    MS-20, MS-21; Phase 2 interface contract §0 (R1, R2), §1 (D-inf, D-measure), §4; Phase 2
    review fix round (M1 kink band, m1-m3, m6).

Limitations
    * The degenerate thresholds are absolute: sigma <= 1e-12 is treated as sigma = 0 and
      T <= 1e-12 (about 30 microseconds) as T = 0 (price error below S sqrt(T) 4e-13). Just above
      them, at the kinks, the higher-order Greeks are huge but finite (they approach the Dirac).
    * At the forward kink the finite entries (vega, vanna, veta, ultima) are the one-sided limits
      sigma -> 0+ at that exact point; they are not derivatives of the sigma = 0 price surface,
      which is 0 a hair away when b != 0 (same convention as Phase 1 vega).
    * The FLAT kink band is |x| <= 16 eps (|ln S/K| + |b T|): a strike within that relative
      distance of the forward is reported as the kink (half convention, gamma NaN, warning) even
      if its exact x is (barely) nonzero; elsewhere the side is the exact one.
    * Huge sigma is handled (d1 = x / v + v / 2: call -> S e_q, put -> K e_r; phi(d1) = 0 terms
      are 0), as are S / K beyond the float range (ln S - ln K) and S / K underflowing to 0 (the
      S -> 0 limits). sigma sqrt(T) itself overflowing (sigma ~ 1e308) gives a NaN price with
      the overflow diagnostic; |r| T ~ 1e300 gives the e^{-rT} = 0 limit or (r < 0) the
      overflow NaN.
    * ``d1`` / ``d2`` floor sigma and T at 1e-12 and have no limit handling.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import ndtr

from .._util.arrays import all_scalar, as_real_array, finalize, to_output
from .._util.validate import check_finite_or_nan, check_lognormal_inputs
from ..core.result import FIRST_ORDER, GREEK_FIELDS, GreekVector, PricingResult

__all__ = ["price", "greeks", "black76", "d1", "d2", "ORDER_FIELDS"]

_TINY = 1e-12
_EPS = float(np.finfo(float).eps)
_NORMAL_MIN = float(np.finfo(float).tiny)  # smallest normal float
_FLOAT_MAX = float(np.finfo(float).max)
_KINK_C = 16.0      # forward-kink band |x| <= _KINK_C eps (|ln S/K| + |b T|); see _forward_side
_SQRT2PI = np.sqrt(2.0 * np.pi)          # == scipy.stats norm's pdf constant (Phase 1 numbers)
_PHI0 = 1.0 / np.sqrt(2.0 * np.pi)
_RIGHTS = ("call", "put")

#: Greek fields computed per ``order``
ORDER_FIELDS: dict[int, tuple[str, ...]] = {
    1: FIRST_ORDER,
    2: FIRST_ORDER + ("vanna", "volga", "charm", "veta"),
    3: GREEK_FIELDS,
}


# --------------------------------------------------------------------------- input handling

def _check_order(order: Any) -> int:
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) \
            or int(order) not in ORDER_FIELDS:
        raise ValueError(f"order must be 1, 2 or 3, got {order!r}")
    return int(order)


def _check_flag(value: Any, name: str) -> bool:
    """A Python / numpy bool, else ValueError (a truthy string such as 'no' must not switch on)."""
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return bool(value)


def _right_sign(right: Any) -> np.ndarray:
    """+1.0 for 'call', -1.0 for 'put'; ``right`` is a string or an array-like of strings."""
    if isinstance(right, str):
        if right not in _RIGHTS:
            raise ValueError(f"right must be 'call' or 'put', got {right!r}")
        return np.asarray(1.0 if right == "call" else -1.0)
    try:
        arr = np.asarray(right)
    except (TypeError, ValueError):
        arr = None
    if arr is not None and arr.size == 0:           # right=[] with empty inputs broadcasts
        return np.zeros(arr.shape)
    if arr is None or arr.dtype.kind not in "UO":
        ok = False
    elif arr.dtype.kind == "U":                      # vectorized check (fast for large books)
        is_call = arr == "call"
        ok = bool(np.all(is_call | (arr == "put")))
    else:
        ok = all(isinstance(e, str) and e in _RIGHTS for e in arr.ravel())
    if not ok:
        text = repr(right)
        raise ValueError("right must be 'call' or 'put' (or an array-like of those strings), got "
                         f"{text if len(text) <= 80 else text[:77] + '...'}")
    return np.where(arr == "call", 1.0, -1.0)


def _prepare(S, K, T, r, sigma, q, right):
    """Validate (None, non-numeric, D-inf, domain, right) and broadcast. Returns the R1 flag, the
    broadcast shape, the float arrays and w."""
    scalar = all_scalar(S, K, T, r, sigma, q, right)
    w = _right_sign(right)
    S, K, T, r, sigma, q = (as_real_array(x, n) for x, n in       # bools refused (D-inf; review R2-DIST-5)
                            ((S, "S"), (K, "K"), (T, "T"), (r, "r"), (sigma, "sigma"), (q, "q")))
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma, r=r, q=q)
    S, K, T, r, sigma, q, w = np.broadcast_arrays(S, K, T, r, sigma, q, w)
    return scalar, S.shape, S, K, T, r, sigma, q, w


def _log_ratio(S, K):
    """ln(S/K) for S >= 0, K > 0 without spurious under/overflow: the log of the ratio where the
    ratio is a normal float (bit-identical to Phase 1), else ln S - ln K (S / K underflowing to a
    subnormal or 0, or overflowing to inf; S = 0 gives -inf). No RuntimeWarning."""
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        ratio = S / K
        out = np.log(ratio)
        odd = ~((ratio >= _NORMAL_MIN) & (ratio <= _FLOAT_MAX))
        if np.any(odd):
            out = np.where(odd, np.log(S) - np.log(K), out)
    return out


def _forward_side(flat, S, K, T, r, q):
    """Side of the forward kink in the sigma = 0 branch: +1 / -1 for S e^{-qT} >/< K e^{-rT}, and
    0 at a true forward kink (where I = 1/2 and the R2 entries apply).

    The side is the sign of the forward moneyness x = ln(S/K) + (r - q) T, never of the float gap
    S e^{-qT} - K e^{-rT} (whose sign is rounding noise within a few ulp of the kink). x is
    evaluated accurately: L = log1p((S - K)/K) for S/K in [1/2, 2] (S - K is exact there,
    Sterbenz), else _log_ratio; then x = L + (r - q) T. Forward error analysis (u = eps/2, inputs
    exact floats): |L err| <= ~4u |L| (one rounding of (S - K)/K, log1p's condition number <= 1.45
    on [-1/2, 1], <= 1 ulp from log1p / log; outside [1/2, 2] |L| >= ln 2 absorbs the absolute u
    of fl(S/K)), |bT err| <= 2u |bT|, plus u |x| for the sum: |x err| <= 3 eps (|L| + |bT|).
    A cell is a kink when |x| <= C eps (|L| + |bT|) with C = 16 (about 5x that bound), so every
    resolved side is the side of the EXACT x of the float inputs, and only an unresolvable cell is
    a kink. The band is relative: S = K gives L = 0 exactly, so x = (r - q) T is resolved however
    small (T ~ 1e-15 keeps the side sign(r - q)); S = K, T = 0 (x = 0 exactly) uses the T -> 0+
    limit sign(r - q) (Phase 1 rule) and is a kink only when r == q. S = 0 is always -1."""
    sgn = np.zeros(S.shape)
    pos = flat & (S > 0.0)
    if np.any(pos):
        Sp, Kp = np.where(pos, S, 1.0), np.where(pos, K, 1.0)
        Tp = np.where(pos, T, 0.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            ratio = Sp / Kp
            near = (ratio >= 0.5) & (ratio <= 2.0)
            L = np.where(near, np.log1p((Sp - Kp) / Kp), _log_ratio(Sp, Kp))
            bT = (r - q) * Tp
            x = L + bT
            tol = _KINK_C * _EPS * (np.abs(L) + np.abs(bT))
            side = np.where((np.abs(x) > tol) | np.isinf(x), np.sign(x), 0.0)
        side = np.where((Tp == 0.0) & (Sp == Kp), np.sign(r - q), side)
        sgn = np.where(pos, side, sgn)
    return np.where(flat & (S == 0.0), -1.0, sgn)


# --------------------------------------------------------------------------- the math

def _evaluate(S, K, T, r, sigma, q, w, want_greeks: bool, order: int,
              forward: bool = False) -> tuple:
    """Price, Greeks (dict of the ``order`` fields), rho_b and diagnostics on broadcast arrays.

    ``forward=True`` (Black-76) only changes the wording of the kink warning."""
    nan_in = np.isnan(S) | np.isnan(K) | np.isnan(T) | np.isnan(r) | np.isnan(sigma) | np.isnan(q)
    with np.errstate(over="ignore", invalid="ignore"):
        df_r, df_q = np.exp(-r * T), np.exp(-q * T)
    # e^{-rT} or e^{-qT} beyond the float range (e.g. r = -800): the cell's value is not
    # representable -> NaN with a diagnostic (never inf); stand-in 1.0 keeps the arithmetic quiet
    ovf_df = np.isinf(df_r) | np.isinf(df_q)
    any_ovf_df = bool(ovf_df.any())
    if any_ovf_df:
        df_r, df_q = np.where(ovf_df, 1.0, df_r), np.where(ovf_df, 1.0, df_q)
        void = nan_in | ovf_df
    else:
        void = nan_in
    with np.errstate(invalid="ignore"):
        zero_vol = ~void & (sigma <= _TINY)
        zero_spot = ~void & (S == 0.0)
        flat = zero_vol | zero_spot                       # forward-moneyness (sigma -> 0) limit
        expired = ~void & ~flat & (T <= _TINY)            # spot-moneyness (T -> 0) limit
    live = ~(flat | expired | void)
    any_flat, any_exp = bool(flat.any()), bool(expired.any())
    special = any_flat or any_exp or bool(void.any())

    # ---- live formula, evaluated on benign stand-ins outside its domain ----
    if special:
        one = np.ones_like(S)
        Sl, Kl = np.where(live, S, one), np.where(live, K, one)
        Tl, sl = np.where(live, T, one), np.where(live, sigma, one)
    else:
        Sl, Kl, Tl, sl = S, K, T, sigma
    # under/overflow and inf * 0 inside the live formulas are expected far in the tails (huge
    # sigma, S / K at the float range); the results are repaired below (phi = 0 terms -> 0) or
    # reported (n_overflow), so numpy's RuntimeWarnings are silenced here
    quiet = dict(over="ignore", invalid="ignore", divide="ignore", under="ignore")
    with np.errstate(**quiet):
        sqT = np.sqrt(Tl)
        v = sl * sqT
        d1 = (_log_ratio(Sl, Kl) + (r - q) * Tl) / v + 0.5 * v    # stable for huge sigma
        d2 = d1 - v
        Nd1, Nd2 = ndtr(w * d1), ndtr(w * d2)
        px_live = w * (S * df_q * Nd1 - K * df_r * Nd2)

    nan = np.full_like(S, np.nan) if special else None
    zero = np.zeros_like(S)

    if any_flat:   # ---- sigma -> 0 (and S = 0): forward moneyness ----
        gap_f = S * df_q - K * df_r
        sgn_f = _forward_side(flat, S, K, T, r, q)
        ind_f = 0.5 * (1.0 + w * sgn_f)                  # 1[w x > 0], 1/2 at a kink
        px_flat = np.maximum(w * gap_f, 0.0)
        kink_f = flat & (sgn_f == 0.0)                    # true (unresolvable) forward kink only
    else:
        px_flat, kink_f = zero, np.zeros(S.shape, dtype=bool)
    if any_exp:    # ---- T -> 0 with sigma > 0: spot moneyness, evaluated at T = 0 ----
        gap_e = S - K
        ind_e = 0.5 * (1.0 + w * np.sign(gap_e))
        px_exp = np.maximum(w * gap_e, 0.0)
        strike_e = expired & (gap_e == 0.0)
    else:
        px_exp, strike_e = zero, np.zeros(S.shape, dtype=bool)

    def pick(f_val, e_val, l_val):
        if not special:
            return l_val
        return np.where(void, nan, np.where(flat, f_val, np.where(expired, e_val, l_val)))

    dirac = kink_f | strike_e                             # the only cells with intended NaN
    over = ovf_df.copy() if any_ovf_df else np.zeros(S.shape, dtype=bool)

    def sanitize(val):
        """Values beyond the float range (inf, or inf * 0 / inf - inf NaN outside a Dirac cell)
        become NaN and are counted in ``over``."""
        fin = np.isfinite(val)
        if fin.all():
            return val
        bad = ~fin & ~void & ~dirac
        if bad.any():
            over[bad] = True
            val = np.where(bad, np.nan, val)
        return val

    px = sanitize(pick(px_flat, px_exp, px_live))
    diag: dict[str, Any] = {
        "n_zero_vol_limit": int(np.count_nonzero(zero_vol)),
        "n_zero_spot_limit": int(np.count_nonzero(zero_spot)),
        "n_expiry_limit": int(np.count_nonzero(expired)),
    }
    warns = []
    if not want_greeks:
        _overflow_report(over, diag, warns)
        return px, None, None, diag

    b = r - q
    with np.errstate(**quiet):
        phi = np.exp(-d1 * d1 / 2.0) / _SQRT2PI
        # phi(d1) == 0 (|d1| > 38.6): every phi-proportional term is 0 in the limit (phi decays
        # faster than any power of d1, sigma, 1/S); its polynomial factor may have overflowed
        pz = live & (phi == 0.0)
        if pz.any():
            def zp(t):
                return np.where(pz & ~np.isfinite(t), 0.0, t)
        else:
            def zp(t):
                return t
        gamma_l = df_q * phi / (Sl * v)
        vega_l = S * df_q * phi * sqT
        live_vals = {
            "delta": w * df_q * Nd1,
            "gamma": zp(gamma_l),
            "vega": zp(vega_l),
            "theta": (zp(-S * df_q * phi * sl / (2.0 * sqT))
                      + w * (q * S * df_q * Nd1 - r * K * df_r * Nd2)),
            "rho": w * K * T * df_r * Nd2,
            "epsilon": -w * S * T * df_q * Nd1,
        }
        if order >= 2:
            live_vals["vanna"] = zp(-df_q * phi * d2 / sl)
            live_vals["volga"] = zp(vega_l * d1 * d2 / sl)
            live_vals["charm"] = (w * q * df_q * Nd1
                                  - zp(df_q * phi * (2.0 * b * Tl - d2 * v) / (2.0 * Tl * v)))
            live_vals["veta"] = zp(vega_l * (q + b * d1 / v - (1.0 + d1 * d2) / (2.0 * Tl)))
        if order >= 3:
            live_vals["speed"] = zp(-gamma_l / Sl * (1.0 + d1 / v))
            live_vals["zomma"] = zp(gamma_l * (d1 * d2 - 1.0) / sl)
            live_vals["color"] = zp(gamma_l * (q + b * d1 / v + (1.0 - d1 * d2) / (2.0 * Tl)))
            live_vals["ultima"] = zp(vega_l / sl**2
                                     * (d1 * d1 * d2 * d2 - d1 * d1 - d2 * d2 - d1 * d2))

    flat_vals: dict[str, Any] = {}
    exp_vals: dict[str, Any] = {}
    if any_flat:
        with np.errstate(invalid="ignore", over="ignore"):  # "+ 0.0": -0.0 of OTM cells -> +0.0
            sqT0 = np.sqrt(np.where(T > 0.0, T, 1.0))
            vega0 = S * df_q * np.sqrt(T) * _PHI0
            flat_vals = {
                "delta": w * df_q * ind_f + 0.0,
                "gamma": np.where(kink_f, np.nan, zero),
                "vega": np.where(kink_f, vega0, zero),
                "theta": w * (q * S * df_q - r * K * df_r) * ind_f + 0.0,
                "rho": w * K * T * df_r * ind_f + 0.0,
                "epsilon": -w * S * T * df_q * ind_f + 0.0,
                "vanna": np.where(kink_f, 0.5 * df_q * _PHI0 * np.sqrt(T), zero),
                "volga": zero,
                "charm": np.where(kink_f & (b != 0.0), np.nan, w * q * df_q * ind_f + 0.0),
                "veta": np.where(kink_f, np.where(T > 0.0, vega0 * (q + 0.5 * b)
                                                  - S * df_q * _PHI0 / (2.0 * sqT0), np.nan),
                                 zero),
                "speed": np.where(kink_f, np.nan, zero),
                "zomma": np.where(kink_f, np.nan, zero),
                "color": np.where(kink_f, np.nan, zero),
                "ultima": np.where(kink_f, -0.25 * vega0 * T, zero),
            }
    if any_exp:
        with np.errstate(invalid="ignore", over="ignore"):
            nan_at_k = np.where(strike_e, np.nan, zero)
            exp_vals = {
                "delta": w * ind_e + 0.0,
                "gamma": nan_at_k,
                "vega": zero,
                "theta": np.where(strike_e, np.nan, w * (q * S - r * K) * ind_e + 0.0),
                "rho": zero, "epsilon": zero, "vanna": zero, "volga": zero,
                "charm": np.where(strike_e, np.nan, w * q * ind_e + 0.0),
                "veta": nan_at_k, "speed": nan_at_k, "zomma": nan_at_k, "color": nan_at_k,
                "ultima": zero,
            }
    g: dict[str, np.ndarray] = {}
    for name in ORDER_FIELDS[order]:
        g[name] = sanitize(pick(flat_vals.get(name, zero), exp_vals.get(name, zero),
                                live_vals[name]))
    with np.errstate(invalid="ignore", over="ignore"):
        rho_b = (np.where(expired, 0.0, -T * px) if any_exp else -T * px) + 0.0
    rho_b = sanitize(rho_b)

    if np.any(kink_f):
        if forward:
            msg = ("sigma=0 at the forward kink (F == K): gamma (a Dirac mass) is NaN; delta and "
                   "theta use the half convention (their sigma->0+ limits) and rho = -T V; vega is "
                   "its sigma->0+ limit e^{-rT} F sqrt(T) phi(0)")
        else:
            msg = ("sigma=0 at the forward-ATM kink (S e^{-qT} == K e^{-rT}, within rounding): "
                   "gamma (a Dirac mass) is NaN; delta, theta, rho and epsilon use the half "
                   "convention (their sigma->0+ limits); vega is its sigma->0+ limit "
                   "S e^{-qT} sqrt(T) phi(0)")
        if order >= 2:
            msg += ("; vanna, volga and veta are their sigma->0+ limits (veta NaN at T=0); charm "
                    "is NaN where r != q (the kink moves with t)")
        if order >= 3:
            msg += "; speed, zomma and color diverge (NaN); ultima is its sigma->0+ limit"
        warns.append(msg)
    if np.any(strike_e):
        msg = ("T=0 at S=K with sigma>0: gamma (a Dirac mass) and theta diverge and are NaN; "
               "delta uses the half convention; vega = rho = epsilon = 0")
        if order >= 2:
            msg += "; charm and veta diverge (NaN); vanna = volga = 0"
        if order >= 3:
            msg += "; speed, zomma and color diverge (NaN); ultima = 0"
        warns.append(msg)
    diag["greeks_order"] = order
    _overflow_report(over, diag, warns)
    return px, g, rho_b, diag


def _overflow_report(over, diag, warns) -> None:
    n = int(np.count_nonzero(over))
    diag["n_overflow"] = n
    if n:
        warns.append(f"{n} cell(s) have a price or Greek outside the float range (|value| > "
                     "1.8e308, e.g. e^{-rT} or e^{-qT} overflowing, or a third-order Greek at S "
                     "near 0); those values are NaN (cells with e^{-rT} / e^{-qT} overflowing "
                     "are NaN throughout)")
    if warns:
        diag["warnings"] = warns


def _build(px, g, rho_b, diag, scalar, shape, model_id) -> PricingResult:
    gv = None
    if g is not None:
        gv = GreekVector(**g, extras={"rho_b": rho_b})
    res = PricingResult(px, gv, diagnostics={"model": model_id, **diag}, measure="Q",
                        model_id=model_id)
    return finalize(res, scalar, shape=shape)


# --------------------------------------------------------------------------- public functions

def price(S, K, T, r, sigma, q=0.0, right="call", greeks: bool = False, *,
          order: int = 1) -> PricingResult:
    """Generalized-BSM European price (closed form and limits); raw Greeks when ``greeks=True``.

    ``order`` (1, 2 or 3; only with ``greeks=True``) selects the Greek fields (module docstring;
    ``ORDER_FIELDS``); ``extras["rho_b"]`` = -T V is always attached with Greeks. Returns a
    PricingResult with measure "Q" and model_id "black_scholes". Shapes follow R1."""
    greeks = _check_flag(greeks, "greeks")
    order = _check_order(order)
    if order > 1 and not greeks:
        raise ValueError("order > 1 selects higher-order Greeks and needs greeks=True")
    scalar, shape, S, K, T, r, sigma, q, w = _prepare(S, K, T, r, sigma, q, right)
    px, g, rho_b, diag = _evaluate(S, K, T, r, sigma, q, w, greeks, order)
    return _build(px, g, rho_b, diag, scalar, shape, "black_scholes")


def greeks(S, K, T, r, sigma, q=0.0, right="call", *, order: int = 1) -> GreekVector:
    """Raw-calculus generalized-BSM Greeks of ``order`` (1, 2 or 3) as a GreekVector.

    Same inputs, limits and R1 shapes as :func:`price`; fields above ``order`` are None and
    ``extras["rho_b"]`` = -T V (b-fixed rho). Dirac / divergent cells are NaN (no diagnostics here;
    ``price(..., greeks=True)`` reports them in ``diagnostics["warnings"]``)."""
    return price(S, K, T, r, sigma, q, right, True, order=order).greeks


def black76(F, K, T, r, sigma, right="call", greeks: bool = False, *,
            order: int = 1) -> PricingResult:
    """Black-76 European option on a forward / futures price F (generalized BSM with S = F, q = r).

    V = e^{-rT} w [F N(w d1) - K N(w d2)], d1 = [ln(F/K) + sigma^2 T / 2] / (sigma sqrt T).
    Greeks (``greeks=True``): delta / gamma / speed are d/dF, theta / charm / veta / color are
    d/dt at fixed F, rho = -T V (F fixed; ERRATA MS-15) and also ``extras["rho_b"]``; epsilon is
    None (no carry input). Limits as :func:`price` with forward moneyness F vs K. measure "Q",
    model_id "black76". Input policy: F >= 0 (F = 0 gives the limit prices), K > 0, T >= 0,
    sigma >= 0, D-inf on every input ("forward F" named), NaN propagates."""
    greeks = _check_flag(greeks, "greeks")
    order = _check_order(order)
    if order > 1 and not greeks:
        raise ValueError("order > 1 selects higher-order Greeks and needs greeks=True")
    Fa = as_real_array(F, "F")
    check_finite_or_nan(**{"forward F": Fa})
    with np.errstate(invalid="ignore"):
        if np.any(Fa < 0.0):
            raise ValueError("forward F must be >= 0 (F = 0 returns the limit prices)")
    scalar = all_scalar(F, K, T, r, sigma, right)
    ra = as_real_array(r, "r")
    _, shape, S, K, T, r, sigma, q, w = _prepare(Fa, K, T, ra, sigma, ra, right)
    px, g, rho_b, diag = _evaluate(S, K, T, r, sigma, q, w, greeks, order, forward=True)
    diag["n_zero_forward_limit"] = diag.pop("n_zero_spot_limit")
    if g is not None:
        g["rho"] = rho_b.copy()        # F fixed: dV/dr = -T V
        g["epsilon"] = None
    return _build(px, g, rho_b, diag, scalar, shape, "black76")


def _d12(S, K, T, r, sigma, q):
    scalar, shape, S, K, T, r, sigma, q, _ = _prepare(S, K, T, r, sigma, q, "call")
    sqT = np.sqrt(np.maximum(T, _TINY))
    vsq = np.maximum(sigma, _TINY) * sqT
    v = sigma * np.sqrt(T)
    with np.errstate(over="ignore", invalid="ignore"):   # S = 0 -> d1 = -inf, the correct limit
        # same stable form as price: x / v + v / 2 (v / vsq == 1 unless a floor is active)
        a = (_log_ratio(S, K) + (r - q) * T) / vsq + 0.5 * v * (v / vsq)
    return scalar, shape, a, a - vsq


def d1(S, K, T, r, sigma, q=0.0):
    """d1 of generalized BSM. sigma and T are floored at 1e-12 (no limit handling); same input
    policy as :func:`price`; S = 0 gives -inf without a RuntimeWarning. R1 shapes."""
    scalar, shape, a, _ = _d12(S, K, T, r, sigma, q)
    return to_output(a, scalar, shape=None if scalar else shape)


def d2(S, K, T, r, sigma, q=0.0):
    """d2 = d1 - sigma sqrt(T) of generalized BSM (floors and input policy as :func:`d1`)."""
    scalar, shape, _, b = _d12(S, K, T, r, sigma, q)
    return to_output(b, scalar, shape=None if scalar else shape)
