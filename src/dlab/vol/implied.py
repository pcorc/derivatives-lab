"""Black-Scholes-Merton implied volatility: vectorized, safeguarded, no-arbitrage guarded.

Purpose
    Invert the generalized BSM price for sigma, elementwise over broadcast arrays of
    (price, S, K, T, r, q, right). Implied vol is the QUOTING CONVENTION for an option's price,
    not a forecast (core-concepts.md §6): the result inherits the measure of the input price
    (a traded quote or a model price). Prices outside the model-free no-arbitrage band return
    NaN plus a reason code instead of a garbage root.

Equations (A = S e^{-qT}, B = K e^{-rT}, s = sigma sqrt(T), x = ln(A/B) = ln(F/K))
    No-arbitrage band (ERRATA MS-12):
        calls  (A - B)^+ <= C < A          puts  (B - A)^+ <= P < B
    Reduction to one normalized problem: by put-call parity the out-of-the-money (OTM) time value
        tv = price - lower bound
    is the OTM option's price for both rights, and tv / sqrt(AB) = b(-|x|, s) with
        b(x, s) = e^{x/2} N(x/s + s/2) - e^{-x/2} N(x/s - s/2),   x <= 0,  0 < b < e^{x/2}
        db/ds   = phi(x/s) e^{-s^2/8}                (normalized vega)
    The solver runs Newton on  g(s) = ln b(s) - ln beta,  beta = tv / sqrt(AB).  ln b is concave
    and increasing in s (checked with 60-digit mpmath second differences on x in [-150, 0],
    s in [1e-3, 50]), so Newton converges monotonically after at most one overshoot; a
    per-element bracket [lo, hi] (initialized at the inflection point s_c = sqrt(2|x|)) is kept
    and a bisection step is taken whenever the Newton iterate leaves the bracket or the step
    fails to halve. While no upper end is known (hi = inf) iterates are clipped to s = 50, so g is
    always evaluated there before a root is declared out of range. Elements that do not converge
    in ``max_iter`` vectorized iterations are handed to a scalar ``scipy.optimize.brentq`` on the
    same g(s).
    ln b is evaluated in log space (deep out-of-the-money prices never underflow; prices down to
    ~1e-300 are solved in relative terms) by three branches, each free of cancellation in its
    region (h = x/s, t = s/2, d1 = h + t, Y = N/phi):
        d1 >= 0                   ln b = x/2 + ln[N(d1) - N(d2) - (e^{|x|} - 1) N(d2)]
                                  (erf difference; the product in log space via erfcx when
                                  N(d2) underflows or e^{|x|} overflows)
        d1 < 0, s < 0.42, |x|<=2  ln b = -(h^2 + t^2)/2 - ln sqrt(2 pi) + ln[Y(h+t) - Y(h-t)],
                                  the difference by its Taylor series in t through t^13
                                  (Jaeckel 2015 small-t expansion)
        d1 < 0 otherwise          ln b = -h^2/2 - t^2/2 + ln(0.5 [erfcx(-d1/sqrt2) - erfcx(-d2/sqrt2)])
    The erfcx difference alone loses ~eps/s relative near the money (Phase 1 review: up to
    ~5e5 eps in ln b at s = 1e-6); the small-t series removes that. Measured against 60-digit
    mpmath on 6,000 random (x, s) with s in [1e-6, 50], |x| in [1e-10, 1400]: <= 5.4 eps
    max(1, |ln b|) in every branch.
    The log-moneyness is x = ln(S/K) + (r - q)T with ln(S/K) = log1p((S - K)/K) near the money
    (S - K exact), so x keeps relative accuracy; ln S - ln K beyond the normal double range.
    Raw vega (reported in ``info``) = sqrt(AB) sqrt(T) db/ds = S e^{-qT} phi(d1) sqrt(T).

Near-bound rule (ERRATA BS-10, MS-12)
    * price exactly at the lower bound -> sigma = 0, code ``at_lower_bound``. For an
      in-the-money bound (A - B or B - A, a difference of two rounded numbers) "exactly" allows
      the bound's own rounding error, 4 eps max(A, B), on the low side only; an OTM bound is 0
      and is exact. Any price above the bound and below the upper allowance is solved (the old
      1e-12 snap to 0 is gone).
    * price at or above the upper bound -> NaN, code ``above_upper_bound``. The bound A or B is itself
      a rounded exponential, so "at" allows 4 eps of it below: a price equal to the bound up to
      rounding carries no information on sigma (its root, s ~ 16-17, is an artefact of the last bits).
      Where the band is narrower than that, min(A, B) < 4 eps max(A, B) for an ITM option, every
      price above the lower bound gets this code.
    * where vega <= 1e-6 S the sigma round trip is ill-posed (d sigma = d price / vega); the
      solution is accepted once |BS(sigma_hat) - price| <= 1e-12 S and flagged ``low_vega``.

Units
    price, S, K in currency; T in years (ACT/365F); r, q continuously compounded decimals;
    sigma annualized decimal (per 1.00). ``info["vega"]`` is dV/dsigma per 1.00 of sigma.

Measure
    The result carries no measure label of its own: implied vol is the quoting convention of the
    input price and inherits that price's measure (``traded`` for a market quote,
    ``Q-model:<id>`` for a model price). Callers that need the label carry it with the price.

Reason codes (``return_info=True``; see ``REASON_CODES``)
    ok, low_vega, at_lower_bound (finite results); below_lower_bound, above_upper_bound,
    near_upper_bound, expired, nan_input, overflow, no_convergence (NaN results).

Input policy
    ValueError for S < 0, K <= 0, T < 0, an unknown ``right`` (string or array element), a tol
    that is not a finite number in (0, 1e-4], and a max_iter that is not an integer >= 1 (bools
    rejected). NaN or infinite inputs give NaN with code ``nan_input``. A discounted leg
    S e^{-qT} or K e^{-rT} that overflows double precision gives NaN with code ``overflow``.
    T = 0 gives NaN (``expired``: sigma is unidentified at expiry). S = 0 makes the band a single
    point, so a price on it returns 0 (``at_lower_bound``) and anything else is outside the band.

Return shape
    A Python float whenever the broadcast result has one element (all-scalar input, or
    one-element arrays): the pre-Phase-1 rule, kept until the Phase 2 owner decision on one
    library-wide rule (docs/conventions.md §5). Otherwise an ndarray of the broadcast shape.

Sources: SPEC_DERIVATIVES_LAB §3.7 and §9 bounds bullet (corrected by ERRATA MS-12, MS-16);
    SPEC_black_scholes_1973 v1 §9.4 IV round trip (corrected by ERRATA BS-10);
    IMPLEMENTATION_PLAN §4 ``vol.implied`` row (Newton on normalized price with Brent fallback,
    array S/T/r/q, return_info, >= 50x faster); Jaeckel (2015) "Let's be rational" for the
    normalized-Black reduction, the inflection point s_c and the small-t expansion (its
    coefficients re-derived from Y' = 1 + hY and checked against mpmath; the rational initial
    guesses and the large-|h| asymptotic branch of that paper are NOT implemented); Numerical
    Recipes rtsafe for the safeguard rule.

Limitations
    * Accuracy is bounded by the conditioning of the problem in double precision. For an OTM
      price p (time value = p) the sigma error stays within a few times
          eps [(1 + |ln beta|) p + |dp/dx| (|ln S/K| + |(r - q)T|)] / vega,
      i.e. the rounding of the price, of the log-space target ln beta, and of the two terms of
      the log-moneyness (worst 4.9x over 36,000 random cells priced with 60-digit mpmath,
      including near-ATM, s down to 1e-5 and s up to 40). Near the money this is a few
      eps price / vega; it grows when ln(S/K) and (r - q)T nearly cancel, which is sensitivity to
      the inputs r, q, T, not solver error. In-the-money prices add the rounding of the forward
      intrinsic, eps max(A, B) / vega: near the vega threshold (vega ~ 1e-6 S) that is ~1e-10.
      On the plan grid the worst sigma error is ~7e-12.
    * In-the-money time value below the rounding of the price (about eps * max(A, B)) is not
      recoverable: such prices return a low-vega sigma (or 0 at the bound) that reproduces the
      price to 1e-12 S, not the sigma that generated it; when max(A, B) > ~4,500 S (K/S or
      e^{(r-q)T} that extreme) the reproduction is limited to the price's own rounding,
      a few eps max(A, B).
    * Total volatility s = sigma sqrt(T) is searched up to 50; a price that no s <= 50
      reproduces returns NaN ``near_upper_bound``. At realistic moneyness such a price is within
      rounding of the upper bound and is already ``above_upper_bound``; a price further from the
      bound needs s > 50 only for |ln(F/K)| > ~850 (S or K near the edge of the double range).
    * European BSM only: no American or discrete-dividend inversion (the normal / Bachelier
      inversion is the separate ``implied_normal_vol``, below). Each element is an independent
      inversion; no smile smoothing.

Normal implied volatility (Phase 8; ``implied_normal_vol``, ``NORMAL_REASON_CODES``)       [M]
    implied_normal_vol(price, F, K, T, right="call", *, discount_factor=1.0, return_info=False,
                       tol=1e-12, max_iter=100)
    Inverts DF times the undiscounted Bachelier forward price c = w (F - K) Phi(w d) + sigma_T phi(d),
    sigma_T = sigma_n sqrt(T), d = (F - K)/sigma_T, for sigma_n in price units per sqrt(year)
    (ACT/365F). Forward space: F, K any finite reals, DF = ``discount_factor`` > 0 the only carry
    input (ERRATA BA-18: the inversion works on price / DF).
    Reduction (contract BA7): v = price/DF - max(x, 0), x = w (F - K), is the OTM time value for both
    rights, and v = f(s) = s phi(a) h(a) with s = sigma_T, a = |x|/s, h = 1 - a R(a) (R the Mills
    ratio; ``dlab.models.bachelier`` evaluates h without cancellation, imported inside the function).
    * At the money (|F - K| <= 1e-14 max(1, |F|, |K|), and also |x| <= 1e-14 v sqrt(2 pi) so that
      the moneyness a = |x|/sigma_T the closed form ignores is negligible; review fix R1-BA-01, a
      refinement of contract BA7): closed form sigma_n = v sqrt(2 pi / T) (BA-18), method "atm".
      A cell inside the absolute band with sigma_T of the band's order goes to Newton.
    * Otherwise safeguarded Newton on G(s) = ln f(s) - ln v, G' = 1/(s h(a)); ln f never underflows,
      so time values down to the subnormal range are solved in relative terms. ln f is concave in s
      (u = s h(a) has u' = 1 - a^2 + a^3 R(a) > 0 by the Mills-ratio bound R > a/(1 + a^2)), so Newton
      converges monotonically after at most one overshoot. The closed bracket
      [v sqrt(2 pi), (v + |x|/2) sqrt(2 pi)] in s always holds the root (f(s) <= s phi(0) and
      f(s) >= s phi(0) - |x|/2), so no geometric expansion and no upper cap are needed (the normal
      price is unbounded in sigma_n). Initial guess: the deep-OTM asymptote
      ln v = ln(s^3 / (sqrt(2 pi) x^2)) - x^2/(2 s^2) inverted by three fixed-point passes, clipped
      into the bracket (else the ATM-scaled lower end v sqrt(2 pi)). A bisection step (geometric when
      the bracket spans more than a factor 4) replaces a Newton step that leaves the bracket or fails
      to halve; elements still open after ``max_iter`` iterations go to a scalar Brent fallback on G
      over the verified bracket (method "brent"). No Jaeckel (2017) rational guess (its coefficients
      are not transcribed here; no golden depends on the initial guess).
    Codes (``NORMAL_REASON_CODES``): ok; low_vega (solved, but the round trip is ill-conditioned: the
    predicted relative sigma error eps |price/DF| / (sigma_T phi(d)) exceeds 1e-6, i.e. deep in the
    money beyond |d| ~ 6.4 where the time value is below the rounding of the intrinsic value, or the
    time value is subnormal; the price is still reproduced to its rounding); at_lower_bound (price
    == DF max(x, 0), allowing 1e-14 max(1, |F|, |K|) below and, in the money only, 4 eps |price/DF|
    above, the rounding of the price, so 0.2 on F 1.2, K 1.0 is at the bound although
    fl(1.2) - fl(1.0) < fl(0.2); review fix R1-BA-03: sigma 0.0. A larger representation error of a
    typed F or K, e.g. 0.3 on F 100.3, K 100, is not absorbed: solved and coded low_vega);
    below_lower_bound (further
    below: NaN); expired (T == 0: NaN); nan_input (NaN input: NaN); no_convergence (NaN; also an
    |F - K| or price/DF beyond the double range).
    ``info`` keys as ``implied_vol``: code, iterations (Newton iterations plus Brent evaluations),
    method ("atm", "newton", "brent", "bound", "none"), vega (dV/dsigma_n = DF sqrt(T) phi(d) at the
    solution, price per 1.00 of sigma_n), price_residual (DF c(sigma_hat) - price).
    Return shapes follow owner decision R1 over (price, F, K, T, discount_factor, right) and the info
    arrays (all-0-d input: Python scalars; any ndim >= 1: arrays, (1,) stays (1,)), unlike
    ``implied_vol`` (unchanged; owner question 24 default). D-inf: +/-inf raises ValueError naming
    the argument; bools refused; T < 0 and discount_factor <= 0 raise. No measure label.
    Limitation: deep in the money (|d| > ~6) sigma is recovered only to the accuracy the time value
    carries against the intrinsic (relative eps |x| / (sigma_T phi(d))); beyond ~6.4 the code is
    low_vega.
    Sources: SPEC_bachelier_1900 §3.4, §6.2, §9.3; catalog BA.C04; Phase 8 interface contract §0.3
    BA7, §2.1; ERRATA BA-18.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, erfcx, erfinv, ndtr

from .._util.validate import check_lognormal_inputs, check_right

__all__ = ["implied_vol", "REASON_CODES", "implied_normal_vol", "NORMAL_REASON_CODES"]

REASON_CODES: dict[str, str] = {
    "ok": "solved; vega > 1e-6 S so sigma is well determined",
    "low_vega": ("solved with vega <= 1e-6 S: sigma is ill-posed, but |BS(sigma) - price| <= 1e-12 S "
                 "(or the price's own rounding, ~eps max(S e^-qT, K e^-rT), if larger)"),
    "at_lower_bound": "price equals the lower no-arbitrage bound: sigma = 0",
    "below_lower_bound": "price below (S e^-qT - K e^-rT)+ (call) / (K e^-rT - S e^-qT)+ (put): NaN",
    "above_upper_bound": "price >= S e^-qT (call) / K e^-rT (put), up to the bound's rounding (4 eps): NaN",
    "near_upper_bound": ("no sigma with s = sigma sqrt(T) <= 50 reproduces the price (only for "
                         "|ln(F/K)| > ~850; otherwise such a price is above_upper_bound): NaN"),
    "expired": "T == 0: sigma is not identified at expiry: NaN",
    "nan_input": "NaN or infinite input: NaN",
    "overflow": "S e^-qT or K e^-rT is not representable in double precision (|qT|, |rT| > ~709): NaN",
    "no_convergence": "Newton and the Brent fallback both failed to meet the tolerance: NaN",
}

_EPS = float(np.finfo(float).eps)
_TINY = float(np.finfo(float).tiny)
_HUGE = float(np.finfo(float).max)
_SQRT2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
_S_MAX = 50.0            # cap on total volatility s = sigma*sqrt(T)
_LOW_VEGA = 1e-6         # vega <= _LOW_VEGA * S  -> sigma ill-posed
_PRICE_ATOL = 1e-12      # low-vega acceptance: |BS - p| <= _PRICE_ATOL * S
_TOL_MAX = 1e-4          # largest accepted relative tolerance on sigma
_BOUND_ULP = 4.0 * _EPS  # rounding allowance of a no-arbitrage bound, relative to its largest leg
_T_SMALL = 0.21          # small-t branch for t = s/2 < 2 eps^(1/16) ~ 0.21 (Jaeckel 2015) ...
_X_SMALL = 2.0           # ... and |x| <= 2 (beyond it the erfcx difference is accurate)


# ---------------------------------------------------------------------------
# normalized Black function
# ---------------------------------------------------------------------------

def _y_diff_small_t(h: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Y(h + t) - Y(h - t) with Y = N/phi, by its Taylor series in t through t^13.

    Y' = 1 + h Y =: a, so every odd derivative Y^(k)(h)/k! is a polynomial in (a, h^2); these are
    the coefficients of Jaeckel (2015, "Let's be rational", small-t expansion of the normalised
    Black call), checked against 50-digit mpmath derivatives for k = 1..13 at h in {-0.3, -1.7,
    -5, -9.5}. Used for h = x/s < 0 with t = s/2 < 0.21 and |x| <= 2, where the series is accurate
    to a few eps and the erfcx difference would cancel.
    """
    a = 1.0 + h * (_SQRT_PI_OVER_2 * erfcx(-h / _SQRT2))
    w = t * t
    h2 = h * h
    c6 = (-89055.0 + 135135.0 * a + h2 * (-82845.0 + 270270.0 * a + h2 * (
        -20370.0 + 135135.0 * a + h2 * (-1926.0 + 25740.0 * a + h2 * (
            -75.0 + 2145.0 * a + h2 * (-1.0 + 78.0 * a + a * h2)))))) / 6227020800.0
    c5 = (-6555.0 + 10395.0 * a + h2 * (-4680.0 + 17325.0 * a + h2 * (
        -840.0 + 6930.0 * a + h2 * (-52.0 + 990.0 * a + h2 * (-1.0 + 55.0 * a + a * h2))))) / 39916800.0
    c4 = (-561.0 + 945.0 * a + h2 * (-285.0 + 1260.0 * a + h2 * (
        -33.0 + 378.0 * a + h2 * (-1.0 + 36.0 * a + a * h2)))) / 362880.0
    c3 = (-57.0 + 105.0 * a + h2 * (-18.0 + 105.0 * a + h2 * (-1.0 + 21.0 * a + a * h2))) / 5040.0
    c2 = (-7.0 + 15.0 * a + h2 * (-1.0 + 10.0 * a + a * h2)) / 120.0
    c1 = (-1.0 + 3.0 * a + a * h2) / 6.0
    return 2.0 * t * (a + w * (c1 + w * (c2 + w * (c3 + w * (c4 + w * (c5 + w * c6))))))


def _log_b(x: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ln b(x, s) and d ln b / ds for x <= 0, s > 0 (see module docstring).

    Three branches, each free of the cancellation of the others' region:
    * d1 >= 0: x/2 + ln[erf difference - (e^{|x|} - 1) N(d2)] (no cancellation; the second term
      vanishes at x = 0 and is formed in log space when N(d2) underflows);
    * d1 < 0, s < 0.42, |x| <= 2: small-t Taylor series of Y(h+t) - Y(h-t) (``_y_diff_small_t``);
    * d1 < 0 otherwise: erfcx difference in log space (deep OTM never underflows).
    A difference that rounds to <= 0 (b far below the smallest double) gives ln b = -inf, which
    the solver treats as "below the root"; it is never a root (ln beta >= ~-1500).
    """
    d1 = x / s + 0.5 * s
    lnb = np.empty_like(s)
    dlnb = np.empty_like(s)
    low = d1 < 0.0
    small = low & (s < 2.0 * _T_SMALL) & (x >= -_X_SMALL)
    mid = low & ~small
    if np.any(small):
        h, t = x[small] / s[small], 0.5 * s[small]
        e = _y_diff_small_t(h, t)                      # b = e^{-(h^2+t^2)/2} / sqrt(2 pi) * e
        pos = e > 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            lnb[small] = np.where(pos, -0.5 * (h * h + t * t) - _LOG_SQRT_2PI + np.log(e), -np.inf)
            dlnb[small] = np.where(pos, 1.0 / e, np.inf)
    if np.any(mid):
        d1m = d1[mid]
        e = erfcx(-d1m / _SQRT2) - erfcx(-(d1m - s[mid]) / _SQRT2)
        xs = x[mid] / s[mid]
        pos = e > 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            lnb[mid] = np.where(pos, -0.5 * xs * xs - 0.125 * s[mid] ** 2 + np.log(0.5 * e), -np.inf)
            dlnb[mid] = np.where(pos, _SQRT_2_OVER_PI / e, np.inf)
    high = ~low
    if np.any(high):
        xh, sh = x[high], s[high]
        d1h = d1[high]
        d2h = d1h - sh
        ax = -xh
        # b = e^{x/2} [dn - (e^{|x|} - 1) N(d2)]: d2 < 0 <= d1, so N(d1) - N(d2) via erf has no
        # cancellation, and the second term vanishes at x = 0. The product is taken directly
        # while both factors are representable, and in log space (ln N(d2) through erfcx) when
        # N(d2) underflows or e^{|x|} overflows (|x| > ~700 with d2 < -37: the term still matters).
        dn = 0.5 * (erf(d1h / _SQRT2) - erf(d2h / _SQRT2))
        n2 = ndtr(d2h)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
            direct = np.expm1(ax) * n2
            use_log = ~(n2 >= 1e-300) | ~np.isfinite(direct)
            if np.any(use_log):
                ln_e = ax + np.log1p(-np.exp(-ax))                       # ln(e^{|x|} - 1)
                ln_n2 = -0.5 * d2h * d2h + np.log(0.5 * erfcx(-d2h / _SQRT2))
                direct = np.where(use_log, np.exp(ln_e + ln_n2), direct)
            inner = dn - direct
            pos = inner > 0.0
            lnb_h = np.where(pos, 0.5 * xh + np.log(inner), -np.inf)
            xs = xh / sh
            lnbp = -_LOG_SQRT_2PI - 0.5 * xs * xs - 0.125 * sh * sh
            lnb[high] = lnb_h
            dlnb[high] = np.where(pos, np.exp(lnbp - lnb_h), np.inf)
    return lnb, dlnb


def _initial_guess(x: np.ndarray, lnbeta: np.ndarray):
    """Starting point and initial bracket (lo, hi) for each element.

    The inflection point s_c = sqrt(2|x|) of b splits the problem: b(s_c) = e^{x/2}/2 -
    e^{-x/2} N(-s_c). Below it a deep-OTM asymptote ln b ~ ln(s^3 / (sqrt(2 pi) x^2)) - x^2/(2 s^2)
    is inverted by two fixed-point passes; above it the large-s asymptote
    erf(s / (2 sqrt 2)) = (beta + sinh(|x|/2)) / cosh(x/2) (exact at x = 0) is inverted. Both
    are floored by the Newton step on ln b taken from s_c. ln b(s_c) and its slope come from
    ``_log_b`` itself, so the initial bracket is consistent with the function being solved and
    nothing overflows for |x| up to the double range (~1450).
    """
    ax = -x
    sc = np.sqrt(2.0 * ax)
    has_sc = sc > 0.0                                  # x = 0: s_c = 0 and b(s_c) = 0
    lnbc, dlnbc = _log_b(x, np.where(has_sc, sc, 1.0))
    lnbc = np.where(has_sc, lnbc, -np.inf)
    lower = lnbeta < lnbc

    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        # (beta + sinh(|x|/2)) / cosh(|x|/2), written so that it cannot overflow
        arg = np.tanh(0.5 * ax) + np.exp(lnbeta) / np.cosh(0.5 * ax)
        arg = np.minimum(np.where(np.isfinite(arg), arg, 1.0), 1.0 - _EPS)
        s_up = np.maximum(2.0 * _SQRT2 * erfinv(arg), sc)

        s_lo = ax / np.sqrt(np.maximum(-2.0 * lnbeta, 1e-300))
        for _ in range(2):
            rhs = -2.0 * (lnbeta - np.log(s_lo**3 / (math.sqrt(2.0 * math.pi) * ax * ax)))
            cand = ax / np.sqrt(rhs)
            s_lo = np.where(np.isfinite(cand) & (cand > 0.0), cand, s_lo)
        # One Newton step on ln b from s_c: by concavity of ln b it never overshoots the root,
        # so it is a safe floor for either asymptotic guess.
        s1 = sc + (lnbeta - lnbc) / dlnbc
    s1 = np.where(np.isfinite(s1), s1, 0.0)
    s_lo = np.minimum(np.maximum(s_lo, s1), sc)
    s_up = np.maximum(s_up, s1)

    s0 = np.where(lower, s_lo, s_up)
    s0 = np.where(np.isfinite(s0) & (s0 > 0.0), s0, np.where(lower, 0.5 * sc, np.maximum(sc, 1.0)))
    lo = np.where(lower, 0.0, sc)
    hi = np.where(lower, sc, np.inf)
    return s0, lo, hi


# ---------------------------------------------------------------------------
# solvers
# ---------------------------------------------------------------------------

def _newton(x, lnbeta, s, lo, hi, tol, max_iter):
    """Vectorized safeguarded Newton on g(s) = ln b(x, s) - ln beta.

    Returns (s, lo, hi, iterations, converged, overflow); ``overflow`` marks elements whose root
    lies beyond s = _S_MAX: g(_S_MAX) < 0 has actually been evaluated (|ln(F/K)| > ~850 only: at
    realistic moneyness the band check has already removed such prices). While the bracket is open (no s with
    g >= 0 seen yet, hi = inf) every iterate is clipped to _S_MAX, so the search always evaluates
    g there before giving up.
    """
    n = x.size
    it = np.zeros(n, dtype=np.int64)
    conv = np.zeros(n, dtype=bool)
    over = np.zeros(n, dtype=bool)
    dx_old = np.full(n, np.inf)
    act = np.arange(n)
    for _ in range(max_iter):
        if act.size == 0:
            break
        xa, sa, lnba = x[act], s[act], lnbeta[act]
        lnb, dlnb = _log_b(xa, sa)
        g = lnb - lnba
        it[act] += 1
        la, ha = lo[act], hi[act]
        isnan = np.isnan(g)
        neg = g < 0.0
        la = np.where(neg, sa, la)
        ha = np.where(~neg & ~isnan, sa, ha)

        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            newton = sa - g / dlnb
        fin_hi = np.isfinite(ha)
        geo = (la > 0.0) & (ha > 4.0 * la)
        with np.errstate(invalid="ignore", over="ignore"):
            bis = np.where(fin_hi, np.where(geo, np.sqrt(la * ha), 0.5 * (la + ha)),
                           2.0 * np.maximum(sa, la))
        use_bis = (~np.isfinite(newton) | (newton <= la) | (newton >= ha)
                   | (np.abs(newton - sa) > 0.5 * np.abs(dx_old[act])))
        s_raw = np.where(use_bis, bis, newton)
        # open bracket: never step past _S_MAX; a clipped step is not a convergence signal
        clipped = ~fin_hi & (s_raw > _S_MAX)
        s_new = np.where(clipped, _S_MAX, s_raw)
        step = s_new - sa

        small_g = np.abs(g) <= 4.0 * _EPS * np.maximum(1.0, np.abs(lnba))
        # g < 0 evaluated at the cap itself: no root with s <= _S_MAX
        ovf = ~small_g & ~fin_hi & neg & (sa >= _S_MAX)
        done = ~ovf & (small_g | (~clipped & (np.abs(step) <= tol * s_new))
                       | (fin_hi & (ha - la <= tol * ha)))

        s[act] = np.where(small_g, sa, s_new)
        lo[act], hi[act] = la, ha
        dx_old[act] = step
        conv[act] = done
        over[act] = ovf
        act = act[~(done | ovf)]
    return s, lo, hi, it, conv, over


def _brent_one(x, lnbeta, lo, hi, s, tol):
    """Scalar fallback: brentq on g(s) over a verified sign-changing bracket.

    Returns (s, nfev, beyond): the root, or NaN when no sign change was found, and ``beyond`` =
    True when that is because g(_S_MAX) < 0 was evaluated (root above the search range)."""
    xa = np.array([x])
    nfev = 0

    def g(t):
        nonlocal nfev
        nfev += 1
        val = float(_log_b(xa, np.array([t]))[0][0]) - lnbeta
        return max(val, -1e300) if not math.isnan(val) else val

    a = lo if lo > 0.0 else (s if np.isfinite(s) and s > 0.0 else 1.0)
    for _ in range(200):
        ga = g(a)
        if ga < 0.0 or a < 1e-300:
            break
        a *= 0.25
    b = hi if np.isfinite(hi) else min(max(a, 1.0), _S_MAX)
    for _ in range(200):
        gb = g(b)
        if gb >= 0.0 or b >= _S_MAX:
            break
        b = min(2.0 * b, _S_MAX)
    if not (ga < 0.0 <= gb):
        return math.nan, nfev, bool(gb < 0.0 and b >= _S_MAX)
    if gb == 0.0:
        return b, nfev, False
    try:
        root = brentq(g, a, b, xtol=max(tol * a, 1e-300), rtol=4.0 * _EPS, maxiter=500)
    except (RuntimeError, ValueError):
        return math.nan, nfev, False
    return root, nfev, False


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def _right_mask(right):
    if isinstance(right, str):
        check_right(right)
        return np.asarray(right == "call")
    ra = np.asarray(right)
    if ra.dtype.kind == "O":
        ra = np.array([str(v) for v in ra.ravel()], dtype=str).reshape(ra.shape)
    elif ra.dtype.kind != "U":
        raise ValueError("right must be 'call', 'put' or an array of those strings")
    for v in np.unique(ra):  # validate the distinct values only (no per-element Python loop)
        check_right(str(v))
    return ra == "call"


def _check_tol(tol) -> float:
    msg = f"tol must be a finite number in (0, {_TOL_MAX:g}] (relative tolerance on sigma), got {tol!r}"
    if isinstance(tol, (bool, np.bool_, str, bytes)) or np.ndim(tol) != 0:
        raise ValueError(msg)
    try:
        tol = float(tol)
    except (TypeError, ValueError):
        raise ValueError(msg) from None
    if not 0.0 < tol <= _TOL_MAX:  # also rejects NaN and inf
        raise ValueError(msg)
    return tol


def _check_max_iter(max_iter) -> int:
    if (isinstance(max_iter, (bool, np.bool_)) or not isinstance(max_iter, (int, np.integer))
            or max_iter < 1):
        raise ValueError(f"max_iter must be an integer >= 1 (not a bool), got {max_iter!r}")
    return int(max_iter)


def implied_vol(price, S, K, T, r, q=0.0, right="call", *, return_info: bool = False,
                tol: float = 1e-12, max_iter: int = 100):
    """Black-Scholes-Merton implied volatility, vectorized over broadcast inputs.

    Parameters
    ----------
    price, S, K, T, r, q : array_like, broadcast together
        Option price, spot, strike, year fraction, rate and dividend yield (continuous).
    right : "call", "put" or array_like of those strings (broadcast with the others).
    return_info : bool, keyword-only
        If True return ``(iv, info)`` where ``info`` has per-element ``code`` (see
        ``REASON_CODES``), ``iterations`` (vectorized Newton iterations plus Brent function
        evaluations), ``method`` ("newton", "brent", "bound" or "none"), ``vega`` (dV/dsigma per
        1.00 sigma at the solution) and ``price_residual`` (BS(sigma_hat) - price).
    tol : float, keyword-only
        Relative tolerance on total volatility s = sigma sqrt(T) (equivalently on sigma) for the
        Newton step / bracket width: a finite number in (0, 1e-4]. Default 1e-12; the last
        Newton step is quadratic, so the delivered accuracy is usually at the rounding level of
        the input.
    max_iter : int, keyword-only
        Vectorized Newton iterations before the scalar Brent fallback: an integer >= 1, not a
        bool (default 100).

    Returns
    -------
    A Python float when the broadcast result has exactly one element (all-scalar input, or
    one-element arrays such as ``K=[100.0]``: the pre-Phase-1 rule, kept until the Phase 2 owner
    decision on one library-wide return-shape rule, docs/conventions.md §5); otherwise an
    ndarray of the broadcast shape (an empty input gives an empty array). With
    ``return_info=True`` the ``info`` entries follow the same rule. NaN where no finite sigma
    exists (outside the no-arbitrage band, T = 0, NaN input, overflow, no convergence).

    The result carries no measure label: an implied vol is the quoting convention of its input
    price and inherits that price's measure (a traded quote, or ``Q-model:<id>`` for a model
    price). ``info["vega"]`` is dV/dsigma per 1.00 of sigma.
    """
    tol = _check_tol(tol)
    max_iter = _check_max_iter(max_iter)

    is_call = _right_mask(right)
    arrs = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (price, S, K, T, r, q)), is_call)
    shape = arrs[0].shape
    p, S_, K_, T_, r_, q_ = (a.ravel() for a in arrs[:6])
    call = arrs[6].ravel()
    check_lognormal_inputs(S=S_, K=K_, T=T_)

    n = p.size
    iv = np.full(n, np.nan)
    code = np.full(n, "nan_input", dtype="<U17")
    method = np.full(n, "none", dtype="<U6")
    iters = np.zeros(n, dtype=np.int64)
    vega = np.full(n, np.nan)
    resid = np.full(n, np.nan)

    finite = np.isfinite(p) & np.isfinite(S_) & np.isfinite(K_) & np.isfinite(T_) \
        & np.isfinite(r_) & np.isfinite(q_)
    expired = finite & (T_ == 0.0)
    code[expired] = "expired"
    live = finite & (T_ > 0.0)

    with np.errstate(over="ignore", invalid="ignore"):
        A = S_ * np.exp(-q_ * T_)
        B = K_ * np.exp(-r_ * T_)
    # |qT| or |rT| beyond ~709 (or S, K near the double limits): a discounted leg is not
    # representable, so neither is the band; never return a number for it
    df_ovf = live & ~(np.isfinite(A) & np.isfinite(B))
    code[df_ovf] = "overflow"
    live &= ~df_ovf

    with np.errstate(over="ignore", invalid="ignore"):
        lower = np.where(call, np.maximum(A - B, 0.0), np.maximum(B - A, 0.0))
        upper = np.where(call, A, B)
        itm = np.where(call, A > B, B > A)
        slack = np.where(itm, _BOUND_ULP * np.maximum(A, B), 0.0)
        below = live & (p < lower - slack)
        at_lb = live & ~below & (p <= lower)
        above = live & ~below & ~at_lb & (p >= upper - _BOUND_ULP * upper)
    solve = live & ~below & ~at_lb & ~above

    code[below] = "below_lower_bound"
    code[above] = "above_upper_bound"
    code[at_lb] = "at_lower_bound"
    iv[at_lb] = 0.0
    method[at_lb] = "bound"
    vega[at_lb] = 0.0
    resid[at_lb] = lower[at_lb] - p[at_lb]

    idx = np.flatnonzero(solve)
    if idx.size:
        Ai, Bi, Ti, Si, Ki = A[idx], B[idx], T_[idx], S_[idx], K_[idx]
        with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
            # ln(S/K): near the money log1p((S - K)/K), where S - K is exact (Sterbenz), keeps
            # x accurate relative to itself (ln of the rounded ratio would carry an absolute
            # eps/2, i.e. a sigma error ~ eps K N(d2) / vega >> eps price / vega at small s);
            # elsewhere ln(S/K), or ln S - ln K once the ratio leaves the normal double range
            # (|ln S/K| > ~708)
            ratio = Si / Ki
            ln_sk = np.where((ratio >= 0.5) & (ratio <= 2.0), np.log1p((Si - Ki) / Ki),
                             np.where((ratio >= _TINY) & (ratio <= _HUGE), np.log(ratio),
                                      np.log(Si) - np.log(Ki)))
        x = -np.abs(ln_sk + (r_[idx] - q_[idx]) * Ti)
        half_lnAB = 0.5 * (np.log(Ai) + np.log(Bi))
        tv = p[idx] - lower[idx]
        lnbeta = np.log(tv) - half_lnAB

        s0, lo, hi = _initial_guess(x, lnbeta)
        s, lo, hi, it, conv, over = _newton(x, lnbeta, s0.copy(), lo, hi, tol, max_iter)
        meth = np.where(conv, "newton", "none").astype("<U6")
        for j in np.flatnonzero(~conv & ~over):
            root, nfev, beyond = _brent_one(float(x[j]), float(lnbeta[j]), float(lo[j]),
                                            float(hi[j]), float(s[j]), tol)
            it[j] += nfev
            if np.isfinite(root):
                s[j], conv[j], meth[j] = root, True, "brent"
            elif beyond:
                over[j] = True

        s_ok = np.where(np.isfinite(s) & (s > 0.0), s, 1.0)
        lnb, _ = _log_b(x, s_ok)
        with np.errstate(over="ignore", invalid="ignore"):
            res_i = np.exp(lnb + half_lnAB) - tv
            vg = np.exp(half_lnAB - _LOG_SQRT_2PI - 0.5 * (x / s_ok) ** 2 - 0.125 * s_ok**2) * np.sqrt(Ti)
        low_vega = vg <= _LOW_VEGA * Si
        price_ok = np.abs(res_i) <= _PRICE_ATOL * Si
        # converged and well-conditioned, or (converged or not) low-vega with the price
        # reproduced; a non-finite residual or vega is never accepted
        good = (~over & np.isfinite(s) & np.isfinite(res_i) & np.isfinite(vg)
                & ((conv & ~low_vega) | (low_vega & price_ok)))

        c = np.where(over, "near_upper_bound", "no_convergence").astype("<U17")
        c = np.where(good & low_vega, "low_vega", c)
        c = np.where(good & ~low_vega, "ok", c)
        code[idx] = c
        iv[idx] = np.where(good, s / np.sqrt(Ti), np.nan)
        method[idx] = np.where(good & (meth == "none"), "newton", meth)
        iters[idx] = it
        vega[idx] = np.where(good, vg, np.nan)
        resid[idx] = np.where(good, res_i, np.nan)

    if n == 1:  # pre-Phase-1 rule: any one-element result collapses to a Python float
        out = float(iv[0])
        if not return_info:
            return out
        info = {"code": str(code[0]), "iterations": int(iters[0]), "method": str(method[0]),
                "vega": float(vega[0]), "price_residual": float(resid[0])}
        return out, info
    out = iv.reshape(shape)
    if not return_info:
        return out
    info = {"code": code.reshape(shape), "iterations": iters.reshape(shape),
            "method": method.reshape(shape), "vega": vega.reshape(shape),
            "price_residual": resid.reshape(shape)}
    return out, info


# ---------------------------------------------------------------------------
# Phase 8: normal (Bachelier) implied volatility (module docstring, "Normal implied volatility")
# ---------------------------------------------------------------------------

NORMAL_REASON_CODES: tuple[str, ...] = ("ok", "low_vega", "at_lower_bound", "below_lower_bound", "expired",
                                        "nan_input", "no_convergence")

_SQRT_2PI = math.sqrt(2.0 * math.pi)
_N_BOUND_REL = 1e-14      # below / at the lower bound and the ATM band, relative to max(1, |F|, |K|)
_N_LOW_VEGA = 1e-6        # low_vega: predicted relative sigma error from the rounding of the price
_N_FP_PASSES = 3          # fixed-point passes of the deep-OTM initial guess
_N_ATM_MONEYNESS = 1e-14  # ATM closed form only when also |x| <= this * v sqrt(2 pi) (R1-BA-01)
_N_ROUND_ITM = 4.0 * _EPS  # ITM: a time value <= this * |p / DF| is at the lower bound (R1-BA-03)


def _check_bool_flag(value, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return bool(value)


def _normal_newton(ax, lnv, s, lo, hi, tol, max_iter, log_tv):
    """Vectorized safeguarded Newton on G(s) = ln f(s) - ln v inside the finite bracket [lo, hi]."""
    n = ax.size
    it = np.zeros(n, dtype=np.int64)
    conv = np.zeros(n, dtype=bool)
    dx_old = np.full(n, np.inf)
    act = np.arange(n)
    for _ in range(max_iter):
        if act.size == 0:
            break
        sa, la, ha = s[act], lo[act], hi[act]
        lnf, dlnf, _ = log_tv(ax[act], sa)
        g = lnf - lnv[act]
        it[act] += 1
        neg = g < 0.0
        la = np.where(neg, sa, la)
        ha = np.where(~neg & ~np.isnan(g), sa, ha)
        with np.errstate(all="ignore"):
            newton = sa - g / dlnf
            bis = np.where(ha > 4.0 * la, np.sqrt(la * ha), 0.5 * (la + ha))
            use_bis = (~np.isfinite(newton) | (newton <= la) | (newton >= ha)
                       | (np.abs(newton - sa) > 0.5 * np.abs(dx_old[act])))
            s_new = np.where(use_bis, bis, newton)
            step = s_new - sa
            small_g = np.abs(g) <= 4.0 * _EPS * np.maximum(1.0, np.abs(lnv[act]))
            done = small_g | (np.abs(step) <= tol * s_new) | (ha - la <= tol * ha)
        s[act] = np.where(small_g, sa, s_new)
        lo[act], hi[act] = la, ha
        dx_old[act] = step
        conv[act] = done
        act = act[~done]
    return s, lo, hi, it, conv


def _normal_brent_one(ax: float, lnv: float, lo: float, hi: float, tol: float, log_tv):
    """Scalar Brent fallback on G over the bracket [lo, hi]; returns (root or NaN, function evaluations)."""
    nfev = 0
    xa = np.array([ax])

    def g(t):
        nonlocal nfev
        nfev += 1
        val = float(log_tv(xa, np.array([t]))[0][0]) - lnv
        return max(val, -1e300) if not math.isnan(val) else val

    ga, gb = g(lo), g(hi)
    if not (ga <= 0.0 <= gb):
        return math.nan, nfev
    if ga == 0.0:
        return lo, nfev
    if gb == 0.0:
        return hi, nfev
    try:
        root = brentq(g, lo, hi, xtol=max(tol * lo, 1e-300), rtol=4.0 * _EPS, maxiter=500)
    except (RuntimeError, ValueError):
        return math.nan, nfev
    return root, nfev


def implied_normal_vol(price, F, K, T, right="call", *, discount_factor=1.0, return_info: bool = False,
                       tol: float = 1e-12, max_iter: int = 100):
    """Normal (Bachelier) implied volatility sigma_n (price units per sqrt(year)) of a forward-space price.

    ``price`` is DF times the undiscounted Bachelier price on forward F and strike K (any finite reals), expiry T
    (years, >= 0) and ``right`` ("call" / "put" or an array of them); ``discount_factor`` DF > 0 (keyword;
    ERRATA BA-18: the inversion works on price / DF). Method, codes and limitations: module docstring, "Normal
    implied volatility", and ``NORMAL_REASON_CODES``. With ``return_info=True`` returns ``(sigma_n, info)``,
    ``info`` keys code, iterations, method, vega (dV/dsigma_n at the solution), price_residual (as
    ``implied_vol``). Return shapes follow owner decision R1 over the inputs and the info arrays (all-0-d input:
    Python scalars; any ndim >= 1: arrays of the broadcast shape, (1,) stays (1,)). No measure label (the vol
    inherits the price's). Raises ValueError naming the argument for +/-inf, bools, None or non-numeric input,
    T < 0, discount_factor <= 0, an unknown right, a tol outside (0, 1e-4], a max_iter that is not an integer
    >= 1 and a return_info that is not a bool."""
    from .._util.arrays import all_scalar, as_real_array
    from .._util.validate import check_finite_or_nan
    from ..models import bachelier as _bach

    tol = _check_tol(tol)
    max_iter = _check_max_iter(max_iter)
    return_info = _check_bool_flag(return_info, "return_info")
    w0 = _bach._right_sign(right)
    scalar = all_scalar(price, F, K, T, discount_factor, right)
    named = {"price": price, "F": F, "K": K, "T": T, "discount_factor": discount_factor}
    arr = {k: as_real_array(val, k) for k, val in named.items()}
    check_finite_or_nan(**arr)
    with np.errstate(invalid="ignore"):
        if np.any(arr["T"] < 0.0):
            raise ValueError("T must be >= 0 (time to expiry in years), got a negative value")
        if np.any(arr["discount_factor"] <= 0.0):
            raise ValueError("discount_factor must be > 0, got a non-positive value")
    b = np.broadcast_arrays(arr["price"], arr["F"], arr["K"], arr["T"], arr["discount_factor"], w0)
    shape = b[0].shape
    p, Fv, Kv, Tv, DF, w = (np.array(a, dtype=np.float64).ravel() for a in b)

    n = p.size
    iv = np.full(n, np.nan)
    code = np.full(n, "nan_input", dtype="<U17")
    method = np.full(n, "none", dtype="<U6")
    iters = np.zeros(n, dtype=np.int64)
    vega = np.full(n, np.nan)
    resid = np.full(n, np.nan)

    finite = ~(np.isnan(p) | np.isnan(Fv) | np.isnan(Kv) | np.isnan(Tv) | np.isnan(DF))
    code[finite & (Tv == 0.0)] = "expired"
    live = finite & (Tv > 0.0)
    with np.errstate(all="ignore"):
        diff = Fv - Kv
        x = w * diff
        intr = np.maximum(x, 0.0)
        scale = np.maximum(1.0, np.maximum(np.abs(Fv), np.abs(Kv)))
        v = p / DF - intr
    nonrep = live & ~(np.isfinite(v) & np.isfinite(x))      # |F - K| or price / DF beyond the double range
    code[nonrep] = "no_convergence"
    live &= ~nonrep
    below = live & (v < -_N_BOUND_REL * scale)
    with np.errstate(all="ignore"):
        # in the money v = p / DF - x cancels: a time value within a few ulps of |p / DF| is below the rounding
        # of the price itself and is the intrinsic as typed (review fix R1-BA-03; e.g. 0.2 on F 1.2, K 1.0). Out
        # of the money the intrinsic is exactly 0, so any positive price there is a real time value.
        in_round = (x > 0.0) & (v <= _N_ROUND_ITM * np.abs(p / DF))
    at_lb = live & ~below & ((v <= 0.0) | in_round)
    code[below] = "below_lower_bound"
    code[at_lb] = "at_lower_bound"
    iv[at_lb] = 0.0
    method[at_lb] = "bound"
    vega[at_lb] = 0.0
    with np.errstate(all="ignore"):
        resid[at_lb] = DF[at_lb] * intr[at_lb] - p[at_lb]
    pos = live & ~below & ~at_lb
    with np.errstate(all="ignore"):
        # the closed form ignores the moneyness a = |x| / sigma_T (relative error ~ sqrt(pi/2) a): take it only
        # when |x| is also negligible against the ATM sigma_T, else Newton (review fix R1-BA-01)
        atm = pos & (np.abs(diff) <= _N_BOUND_REL * scale) & (np.abs(x) <= _N_ATM_MONEYNESS * (v * _SQRT_2PI))
    solve = pos & ~atm

    s_all = np.full(n, np.nan)          # the solution sigma_T
    conv_all = np.zeros(n, dtype=bool)
    with np.errstate(all="ignore"):
        s_all[atm] = v[atm] * _SQRT_2PI           # BA-18: sigma_T = (p / DF) sqrt(2 pi) at the money
    conv_all[atm] = True
    method[atm] = "atm"

    idx = np.flatnonzero(solve)
    if idx.size:
        ax = np.abs(x[idx])
        vi = v[idx]
        with np.errstate(all="ignore"):
            lnv = np.log(vi)
            lo = vi * _SQRT_2PI                      # f(s) <= s phi(0)
            hi = (vi + 0.5 * ax) * _SQRT_2PI         # f(s) >= s phi(0) - |x|/2
            # deep-OTM asymptote f ~ s^3 phi(|x|/s) / x^2, inverted by fixed-point passes on s
            s_g = ax / np.sqrt(np.maximum(-2.0 * (lnv - np.log(ax)), 1e-300))
            for _ in range(_N_FP_PASSES):
                rhs = -2.0 * (lnv - np.log(s_g ** 3 / (_SQRT_2PI * ax * ax)))
                cand = ax / np.sqrt(rhs)
                s_g = np.where(np.isfinite(cand) & (cand > 0.0), cand, s_g)
            s0 = np.where(np.isfinite(s_g) & (s_g > lo) & (s_g < hi), s_g, lo)
        s, lo, hi, it, conv = _normal_newton(ax, lnv, s0.copy(), lo.copy(), hi.copy(), tol, max_iter,
                                             _bach._log_time_value)
        meth = np.where(conv, "newton", "none").astype("<U6")
        for j in np.flatnonzero(~conv):
            root, nfev = _normal_brent_one(float(ax[j]), float(lnv[j]), float(lo[j]), float(hi[j]), tol,
                                           _bach._log_time_value)
            it[j] += nfev
            if np.isfinite(root):
                s[j], conv[j], meth[j] = root, True, "brent"
        s_all[idx] = s
        conv_all[idx] = conv
        method[idx] = meth
        iters[idx] = it

    done = np.flatnonzero(atm | solve)
    if done.size:
        sd = s_all[done]
        ok = conv_all[done] & np.isfinite(sd) & (sd > 0.0)
        ss = np.where(ok, sd, 1.0)
        lnf, _, a = _bach._log_time_value(np.abs(x[done]), ss)
        with np.errstate(all="ignore"):
            res_d = DF[done] * (intr[done] + np.exp(lnf)) - p[done]
            log_phi = -0.5 * a * a - math.log(_SQRT_2PI)
            sqT = np.sqrt(Tv[done])
            vg = DF[done] * sqT * np.exp(log_phi)
            # predicted relative sigma error from the rounding of p / DF: eps |p / DF| / (sigma_T phi(d))
            log_cond = np.log(_EPS * np.abs(p[done] / DF[done])) - np.log(ss) - log_phi
            ill = (log_cond > math.log(_N_LOW_VEGA)) | (v[done] < _TINY)
        code[done] = np.where(ok, np.where(ill, "low_vega", "ok"), "no_convergence")
        iv[done] = np.where(ok, sd / sqT, np.nan)
        vega[done] = np.where(ok, vg, np.nan)
        resid[done] = np.where(ok, res_d, np.nan)

    if scalar:
        out = float(iv[0])
        if not return_info:
            return out
        info = {"code": str(code[0]), "iterations": int(iters[0]), "method": str(method[0]),
                "vega": float(vega[0]), "price_residual": float(resid[0])}
        return out, info
    out = iv.reshape(shape)
    if not return_info:
        return out
    info = {"code": code.reshape(shape), "iterations": iters.reshape(shape), "method": method.reshape(shape),
            "vega": vega.reshape(shape), "price_residual": resid.reshape(shape)}
    return out, info
