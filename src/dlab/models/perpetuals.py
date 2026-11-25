"""Merton (1973) perpetual closed forms: American put (Eq. 49-52) and its continuous-yield extension,
perpetual call on a constant dollar dividend (Eq. 46), perpetual callable warrant (Eq. 58-62).

Purpose
    Closed-form values (and opt-in raw-calculus Greeks) of the tau = infinity contracts of Merton,
    "Theory of Rational Option Pricing" (1973), Part II, vectorized with numpy broadcasting:

    perpetual_american_put(S, K, r, sigma, greeks=False)            Eq. 52           [R-exact]
    perpetual_american_put_q(S, K, r, sigma, q=0.0, greeks=False)   yield q          [X]
    perpetual_exponent(r, q, sigma, right="put")                    generalized root
    perpetual_call_constant_dividend(S, K, r, sigma, d, greeks=False)  Eq. 46        [R-exact]
    callable_warrant_perpetual(S, K, call_price)                    Eq. 62 + ME-05   [R-exact]

    Replication before innovation (contract M2): ``perpetual_american_put`` is the paper's q = 0
    formula; ``perpetual_american_put_q`` is the project extension (generalized gamma root) in its
    own function and equals Eq. 52 at q = 0. The Merton perpetual callable warrant here has no
    dilution; the Black-Scholes (1973) dilution warrants live in ``dlab.structural.warrants``.

Equations (gamma = 2 r / sigma^2; L = ln(S/K))
    Eq. 52 (perpetual American put, no payout; Eq. 49 ODE 1/2 sigma^2 S^2 G'' + r S G' - r G = 0)
        C* = gamma K / (1 + gamma);  G = K - S for S <= C* (exercise now),
        G = [K/(1 + gamma)] [(1 + gamma) S / (gamma K)]^{-gamma} for S > C*.
        Evaluated in log space as G = exp(ln K - log1p(gamma) - gamma [L + log1p(1/gamma)]), with
        L = log1p((S - K)/K) near S = K: algebraically the spec's exp(ln(K/(1+gamma)) - gamma [ln S
        + ln(1+gamma) - ln gamma - ln K]) but without its cancellation (ln(1+gamma) - ln gamma at
        large gamma loses ~ log10(gamma) digits: 9.1e-13 relative at sigma 1 %, 1.6e-10 at 0.1 %).
        Greeks (continuation side; dG/dgamma = -G ln(S/C*) by the envelope theorem, dG/dC* = 0):
        delta = -gamma G / S, gamma_S = gamma (gamma + 1) G / S^2, vega = 4 r G ln(S/C*) / sigma^3,
        rho = -2 G ln(S/C*) / sigma^2, theta = 0 (perpetual). Exercise region: delta -1, the
        others 0. High contact: G(C*) = K - C*, G'(C*+) = -1.
    [X] continuous yield q (perpetual_american_put_q, perpetual_exponent)
        g = the negative root of 1/2 sigma^2 g^2 + (r - q - sigma^2/2) g - r = 0 (put; r > 0);
        the call root is the one > 1 (needs q > 0). Roots by the cancellation-free quadratic form
        (as ``finite_difference._perpetual_boundary``); at q = 0 the quadratic factors as
        (g - 1)(sigma^2 g / 2 + r), so the put root is -gamma.
        S* = K g/(g - 1); V = K - S for S <= S*, else (K - S*)(S/S*)^g
          = exp(ln K - log1p(-g) + g [L + log1p(-1/g)]) (the Eq. 52 kernel with gamma = -g).
        Greeks: delta = g V / S, gamma_S = g (g - 1) V / S^2; with Phi_g = sigma^2 g + r - q -
        sigma^2/2 (= -sqrt(disc) for the put root): dg/dsigma = -sigma g (g - 1)/Phi_g,
        dg/dr = -(g - 1)/Phi_g, dg/dq = g/Phi_g; vega, rho, epsilon = V ln(S/S*) dg/d(.)
        (envelope theorem); theta = 0.
    Eq. 46 (perpetual call, constant dollar dividend rate d; ODE 1/2 sigma^2 S^2 W'' + (r S - d) W'
        - r W = 0, W(0) = 0, W ~ S - d/r)
        x = 2 d / (sigma^2 S);  W = S Q(gamma + 1, x) - (d/r) Q(gamma, x),
        Q = scipy.special.gammaincc (regularized upper incomplete gamma). This is the paper's
        Kummer-function display rewritten through the Euler integral (ERRATA ME-01); the Kummer /
        confluent-hypergeometric route and its Kummer-transform fallback are banned here (ME-01,
        ME-12: negative prices, 44 orders of magnitude off at S = 0.5, overflow to NaN; enforced by
        tests/merton73/test_eq46_hygiene.py). Valid only when K > d/r (Eq. 13: no early exercise);
        the value does not depend on K. Greeks: delta = Q(gamma + 1, x), gamma_S = x^{gamma+1}
        e^{-x} / (Gamma(gamma + 1) S) (in logs), theta = 0.
    Eq. 62 (perpetual callable warrant; the issuer may call at ``call_price``, the paper's K)
        S_bar = call_price + K;  F = call_price S / (call_price + K) for S <= S_bar,
        F = S - K for S > S_bar (ERRATA ME-05: the issuer calls at once and the holder converts);
        call-provision value C_prov = S - F; noncallable perpetual warrant = S (Theorem 3).

Units
    S, K, prices, boundaries: currency. r, q, sigma: annualized decimals (continuous). d: currency
    per year (a dollar dividend RATE, not a yield). call_price: currency. Greeks are raw calculus
    (``dlab.core.result.GREEK_UNITS``): vega per 1.00 of sigma, rho per 1.00 of r (q fixed),
    epsilon per 1.00 of q, theta per calendar year (identically 0 for a perpetual).

Results
    ``PricingResult``, measure "Q", model_ids "merton73:perpetual_put", "merton73:perpetual_put_q",
    "merton73:perpetual_call_const_div", "merton73:callable_warrant". Shapes follow owner decision
    R1 (all-0-d input -> Python floats; else arrays of the broadcast shape). Per-cell diagnostics
    (boundaries, exponents, bool flags, regions) follow R1 too; ``diagnostics["flags"]`` is the
    tuple of flag names set in any cell, ``n_<flag>`` counts cells, ``warnings`` lists R2 cells.

Input policy
    ValueError naming the argument for S < 0, K <= 0, sigma < 0, d < 0, call_price < 0, +/-inf in
    any numeric input (D-inf), None / non-numeric input, a non-bool ``greeks``. NaN propagates
    cell by cell. Domain (contract M7): r <= 0 raises for the puts and Eq. 46 (no finite optimal
    boundary / no positive gamma); Eq. 52 at sigma = 0 returns the deterministic limit (K - S)^+
    with flag ``sigma_zero_limit`` (also when 2r/sigma^2 overflows), gamma NaN plus a warning at
    S = K (R2 kink); the [X] q-put and Eq. 46 raise for sigma = 0. Eq. 46 raises when K <= d/r
    (Eq. 13 fails: early exercise may be optimal and no dlab closed form applies). At S = C*
    (S*) the reported gamma is the continuation-side limit, flag ``gamma_one_sided_at_boundary``
    (a smooth-pasting kink is a gamma jump, not a Dirac: M7, R2).

Sources: Merton (1973) Eqs. 13, 46, 49-52, 58-62, Theorem 3; SPEC_MERTON_1973 §3.7, §3.8, §3.10,
    §6.4, §6.5, §6.7, §9.2, §9.4, §9.5; catalog ME.C05, ME.C06, ME.C09, ME.C17; ERRATA ME-01, ME-05,
    ME-10, ME-12, ME-17, ME-20, ME-25, M2 and M10 (verified correct); Phase 5 contract §0.3 M1, M2,
    M5, M7, §0.5, §6.2.

Limitations
    * Eq. 52 / Eq. 46 are the q = 0 paper formulas; the continuous-yield put is the separate [X]
      function. A perpetual call with a yield q > 0 ([X]) is deferred (contract §13).
    * Eq. 46 has no vega / rho (None): they need d/dgamma of the incomplete gamma function.
      Values below the smallest normal float (about 2.2e-308, S far below d/r) are flushed to 0
      (gammaincc returns rounding-level subnormals there).
    * Eq. 46 low-sigma accuracy (review R3-F6): far below d/r the two terms S Q(gamma + 1, x)
      and (d/r) Q(gamma, x) agree to leading order (S x / gamma = d/r), so at small sigma (gamma
      and x both large) the relative accuracy of W degrades: measured against a
      cancellation-free continued-fraction reference at S = 0.7 d/r (d 3, r 5%): 4e-14 at sigma
      30%, 5e-13 at sigma 5% (S = 0.5 d/r), 2.7e-11 at sigma 2%, 7.9e-10 at sigma 1%, 1.4e-8 at
      sigma 0.5%. The absolute error stays at rounding level (below 1e-20 S in those cells: the
      values themselves are tiny, W = 6.5e-129 at sigma 0.5%). GV-ME-07's 2e-12 relative is a
      sigma 30% statement. The gammaincc form is mandated (contract M5: the hyp1f1 / hyperu
      forms are banned); a cancellation-free evaluation is not implemented.
    * The [X] q-put raises at sigma = 0 (its deterministic limit depends on the sign of r - q and
      is not implemented); 2r/sigma^2 overflowing (sigma below ~1e-154) makes the q-put root
      non-finite: NaN with diagnostic ``root_not_finite``.
    * Eq. 62 has no Greeks (piecewise linear in S: dF/dS = call_price/(call_price + K) below S_bar,
      1 above).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import gammaincc, gammaln

from .._util.arrays import all_scalar, as_float_array, finalize, to_output
from .._util.validate import check_finite_or_nan, check_lognormal_inputs, check_right
from ..core.result import GreekVector, PricingResult
from ..greeks.bsm import _check_flag

__all__ = [
    "perpetual_american_put", "perpetual_american_put_q", "perpetual_exponent",
    "perpetual_call_constant_dividend", "callable_warrant_perpetual",
]

_TINY_NORMAL = float(np.finfo(float).tiny)
_PUT_ID = "merton73:perpetual_put"
_PUTQ_ID = "merton73:perpetual_put_q"
_EQ46_ID = "merton73:perpetual_call_const_div"
_EQ62_ID = "merton73:callable_warrant"


# --------------------------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------------------------- #
def _arrays(**named: Any) -> dict[str, np.ndarray]:
    """``as_float_array`` for every named input (None / non-numeric -> ValueError naming it)."""
    return {n: as_float_array(v, n) for n, v in named.items()}


def _bcast(*arrays: np.ndarray) -> tuple[tuple[int, ...], list[np.ndarray]]:
    out = np.broadcast_arrays(*arrays)
    return out[0].shape, [np.array(a, dtype=np.float64) for a in out]


def _require_positive_rate(r: np.ndarray, what: str) -> None:
    with np.errstate(invalid="ignore"):
        if np.any(r <= 0.0):
            raise ValueError(f"rate r must be > 0 for {what} (r <= 0: no finite optimal exercise "
                             "boundary / the closed form does not exist; contract M7)")


def _require_positive_sigma(sigma: np.ndarray, what: str) -> None:
    with np.errstate(invalid="ignore"):
        if np.any(sigma <= 0.0):
            raise ValueError(f"volatility sigma must be > 0 for {what} (sigma = 0 is not "
                             "supported by this closed form)")


def _log_ratio(S: np.ndarray, K: np.ndarray) -> np.ndarray:
    """ln(S/K) for S > 0, K > 0: log1p((S - K)/K) for S/K in [1/2, 2] (S - K exact, Sterbenz),
    else ln of the ratio (ln S - ln K where the ratio leaves the normal float range). No warning."""
    with np.errstate(divide="ignore", over="ignore", under="ignore", invalid="ignore"):
        ratio = S / K
        near = (ratio >= 0.5) & (ratio <= 2.0)
        normal = (ratio >= _TINY_NORMAL) & np.isfinite(ratio)
        far = np.where(normal, np.log(np.where(normal, ratio, 1.0)), np.log(S) - np.log(K))
        return np.where(near, np.log1p((S - K) / K), far)


def _flags(diag: dict[str, Any], names: tuple[str, ...]) -> None:
    """``diagnostics["flags"]``: the names among ``names`` whose bool array is set anywhere, and
    an ``n_<name>`` count per name."""
    set_ = []
    for n in names:
        cnt = int(np.count_nonzero(diag[n]))
        diag[f"n_{n}"] = cnt
        if cnt:
            set_.append(n)
    diag["flags"] = tuple(set_)


def _put_kernel(S: np.ndarray, K: np.ndarray, m: np.ndarray,
                log_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Perpetual-put value in the continuation region for exponent -m (m = gamma > 0, or -g):
    V = (K - S*)(S/S*)^{-m}, S* = m K/(1 + m), evaluated as
    exp(ln K - log1p(m) - m [ln(S/K) + ln(K/S*)]) with ln(K/S*) = log1p(1/m), or log1p(m) - ln m
    when 1/m overflows (``log_m`` = ln m computed in logs, so m underflowing to 0 still gives the
    m -> 0+ limit V = K). Returns (V, ln(S/S*))."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        inv = 1.0 / m
        l_bk = np.where(np.isfinite(inv), np.log1p(inv), np.log1p(m) - log_m)       # ln(K/S*)
        lss = _log_ratio(S, K) + l_bk                                                # ln(S/S*)
        V = np.exp(np.log(K) - np.log1p(m) - m * lss)
    return V, lss


# --------------------------------------------------------------------------------------------- #
# Eq. 52: perpetual American put
# --------------------------------------------------------------------------------------------- #
def perpetual_american_put(S, K, r, sigma, greeks: bool = False) -> PricingResult:
    """Merton (1973) Eq. 52: the perpetual American put (no payout) [R-exact].

    gamma = 2r/sigma^2, C* = gamma K/(1 + gamma); G = K - S for S <= C* (flag ``exercise_now``),
    else [K/(1 + gamma)] [(1 + gamma) S/(gamma K)]^{-gamma} (log space, module docstring).
    Greeks (opt-in, continuation side): delta -gamma G/S, gamma gamma(gamma+1) G/S^2,
    vega 4 r G ln(S/C*)/sigma^3, rho -2 G ln(S/C*)/sigma^2, theta 0; exercise region delta -1,
    others 0; at S = C* the continuation-side gamma with flag ``gamma_one_sided_at_boundary``.
    r <= 0 raises ValueError; sigma = 0 (or 2r/sigma^2 beyond the float range) gives the
    deterministic limit (K - S)^+ with flag ``sigma_zero_limit`` (gamma NaN at S = K, R2).
    Diagnostics: ``exercise_boundary`` C*, ``gamma_exponent`` gamma, bool arrays per flag.
    measure "Q", model_id "merton73:perpetual_put"."""
    greeks = _check_flag(greeks, "greeks")
    scalar = all_scalar(S, K, r, sigma)
    a = _arrays(S=S, K=K, r=r, sigma=sigma)
    check_lognormal_inputs(S=a["S"], K=a["K"], sigma=a["sigma"], r=a["r"])
    _require_positive_rate(a["r"], "the perpetual American put (Eq. 52)")
    shape, (S_, K_, r_, s_) = _bcast(a["S"], a["K"], a["r"], a["sigma"])
    nan_in = np.isnan(S_) | np.isnan(K_) | np.isnan(r_) | np.isnan(s_)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        gam = 2.0 * r_ / s_**2
        lim = ~nan_in & ~np.isfinite(gam)                    # sigma = 0 or gamma overflow
        Cs = np.where(lim, K_, gam * K_ / (1.0 + gam))
    ex = ~nan_in & (S_ <= Cs)
    cont = ~nan_in & ~ex
    live = cont & ~lim
    gs = np.where(live, gam, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_g = np.where(live, np.log(2.0 * np.where(live, r_, 0.5)) - 2.0 * np.log(
            np.where(live, s_, 1.0)), 0.0)                   # ln gamma without underflow
    G_live, lss = _put_kernel(np.where(live, S_, 1.0), np.where(live, K_, 1.0), gs, log_g)
    price = np.where(ex, K_ - S_, np.where(lim, np.maximum(K_ - S_, 0.0), G_live))
    price = np.where(nan_in, np.nan, price)
    boundary = ex & (S_ == Cs) & ~lim
    kink = lim & (S_ == K_)                   # sigma = 0: the kink of (K - S)^+ (C* = K there)

    diag: dict[str, Any] = {"model": _PUT_ID, "exercise_boundary": np.where(nan_in, np.nan, Cs),
                            "gamma_exponent": np.where(nan_in, np.nan, gam),
                            "exercise_now": ex, "gamma_one_sided_at_boundary": boundary,
                            "sigma_zero_limit": lim}
    _flags(diag, ("exercise_now", "gamma_one_sided_at_boundary", "sigma_zero_limit"))
    warns: list[str] = []
    gv = None
    if greeks:
        zero = np.zeros(shape)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            d_live = -gs * G_live / np.where(live, S_, 1.0)
            g_live = gs * (gs + 1.0) * G_live / np.where(live, S_, 1.0) ** 2
            s_safe = np.where(live, s_, 1.0)
            vega_live = 4.0 * np.where(live, r_, 0.0) * G_live * lss / s_safe**3
            rho_live = -2.0 * G_live * lss / s_safe**2
            # boundary cell: continuation-side gamma gamma (gamma + 1)(K - C*)/C*^2
            Cb = np.where(boundary, Cs, 1.0)
            g_bnd = np.where(boundary, gam, 0.0) * (np.where(boundary, gam, 0.0) + 1.0) \
                * (K_ - Cb) / Cb**2
        # sigma = 0 limit: delta -1 below K, 0 above, -1/2 at the kink; gamma 0 (NaN at the kink)
        d_lim = np.where(S_ < K_, -1.0, np.where(S_ > K_, 0.0, -0.5))
        delta = np.where(lim, d_lim, np.where(ex, -1.0, d_live))
        gamma = np.where(lim, np.where(kink, np.nan, 0.0),
                         np.where(boundary, g_bnd, np.where(ex, 0.0, g_live)))
        vega = np.where(lim | ex, 0.0, vega_live)
        rho = np.where(lim | ex, 0.0, rho_live)
        nanm = np.where(nan_in, np.nan, 0.0)
        gv = GreekVector(delta=delta + nanm, gamma=gamma + nanm, vega=vega + nanm,
                         theta=zero + nanm, rho=rho + nanm)
        if np.any(kink):
            warns.append(f"{int(np.count_nonzero(kink))} cell(s) at sigma = 0 with S = K: the "
                         "deterministic limit (K - S)^+ has a kink there, gamma is NaN (R2) and "
                         "delta takes the half convention -1/2")
    if warns:
        diag["warnings"] = warns
    res = PricingResult(price, gv, diagnostics=diag, measure="Q", model_id=_PUT_ID)
    return finalize(res, scalar, shape=shape,
                    diagnostics_keys=("exercise_boundary", "gamma_exponent", "exercise_now",
                                      "gamma_one_sided_at_boundary", "sigma_zero_limit"))


# --------------------------------------------------------------------------------------------- #
# [X] generalized root and the continuous-yield perpetual put
# --------------------------------------------------------------------------------------------- #
def _roots(r: np.ndarray, q: np.ndarray, sigma: np.ndarray, right: str) -> tuple[np.ndarray, np.ndarray]:
    """Put root (< 0) or call root (> 1) of 1/2 s^2 g^2 + (r - q - s^2/2) g - r = 0 by the
    cancellation-free form; also returns sqrt(disc) (Phi_g = -sqrt(disc) at the put root)."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        a = 0.5 * sigma**2
        b = r - q - 0.5 * sigma**2
        c = -r
        sq = np.sqrt(b * b - 4.0 * a * c)
        qq = -0.5 * (b + np.where(b >= 0.0, sq, -sq))
        r1, r2 = qq / a, c / qq
        g = np.minimum(r1, r2) if right == "put" else np.maximum(r1, r2)
        # at q = 0 the quadratic factors as (g - 1)(a g + r): the put root is -2r/s^2 exactly
        if right == "put":
            g = np.where(q == 0.0, -2.0 * r / sigma**2, g)
    return g, sq


def perpetual_exponent(r, q, sigma, right="put"):
    """Generalized perpetual exponent g: the root of 1/2 sigma^2 g^2 + (r - q - sigma^2/2) g - r = 0
    that bounds the perpetual American value ([X]; Eq. 52 is g = -2r/sigma^2 at q = 0).

    ``right="put"``: the negative root (needs r > 0); ``"call"``: the root > 1 (needs q > 0). The
    exercise boundary is K g/(g - 1) (equal to the FDM private ``_perpetual_boundary``). sigma > 0
    required. Shapes follow R1; NaN propagates; ValueError naming the argument otherwise."""
    right = check_right(right)
    scalar = all_scalar(r, q, sigma)
    a = _arrays(r=r, q=q, sigma=sigma)
    check_lognormal_inputs(sigma=a["sigma"], r=a["r"], q=a["q"])
    if right == "put":
        _require_positive_rate(a["r"], "the perpetual put exponent")
    else:
        with np.errstate(invalid="ignore"):
            if np.any(a["q"] <= 0.0):
                raise ValueError("dividend yield q must be > 0 for the perpetual call exponent "
                                 "(q <= 0: the perpetual call is never exercised, no root > 1)")
    _require_positive_sigma(a["sigma"], "the perpetual exponent")
    shape, (r_, q_, s_) = _bcast(a["r"], a["q"], a["sigma"])
    g, _ = _roots(r_, q_, s_, right)
    return to_output(g, scalar, shape=None if scalar else shape)


def perpetual_american_put_q(S, K, r, sigma, q=0.0, greeks: bool = False) -> PricingResult:
    """[X] Perpetual American put with a continuous yield q (generalized root; contract M2).

    g = ``perpetual_exponent(r, q, sigma, "put")`` < 0, S* = K g/(g - 1); V = K - S for S <= S*
    (flag ``exercise_now``), else (K - S*)(S/S*)^g. Equals Eq. 52 at q = 0. Greeks (opt-in):
    delta g V/S, gamma g(g - 1) V/S^2, vega / rho / epsilon = V ln(S/S*) dg/d(sigma, r, q)
    (envelope theorem; module docstring), theta 0; exercise region delta -1, others 0; S = S*
    continuation-side gamma, flag ``gamma_one_sided_at_boundary``. r <= 0 and sigma = 0 raise.
    Diagnostics ``root`` g, ``exercise_boundary`` S*. measure "Q", model_id
    "merton73:perpetual_put_q"."""
    greeks = _check_flag(greeks, "greeks")
    scalar = all_scalar(S, K, r, sigma, q)
    a = _arrays(S=S, K=K, r=r, sigma=sigma, q=q)
    check_lognormal_inputs(S=a["S"], K=a["K"], sigma=a["sigma"], r=a["r"], q=a["q"])
    _require_positive_rate(a["r"], "the perpetual American put with yield q")
    _require_positive_sigma(a["sigma"], "the [X] perpetual put with yield q (documented "
                                        "limitation; Eq. 52 handles sigma = 0 at q = 0)")
    shape, (S_, K_, r_, s_, q_) = _bcast(a["S"], a["K"], a["r"], a["sigma"], a["q"])
    nan_in = np.isnan(S_) | np.isnan(K_) | np.isnan(r_) | np.isnan(s_) | np.isnan(q_)
    g, sq = _roots(r_, q_, s_, "put")
    bad_root = ~nan_in & ~(np.isfinite(g) & (g < 0.0))
    ok = ~nan_in & ~bad_root
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        Ss = np.where(ok, K_ * g / (g - 1.0), np.nan)
    ex = ok & (S_ <= Ss)
    live = ok & ~ex
    m = np.where(live, -g, 1.0)
    with np.errstate(divide="ignore"):
        V_live, lss = _put_kernel(np.where(live, S_, 1.0), np.where(live, K_, 1.0), m, np.log(m))
    price = np.where(ex, K_ - S_, np.where(live, V_live, np.nan))
    boundary = ex & (S_ == Ss)

    diag: dict[str, Any] = {"model": _PUTQ_ID, "root": np.where(ok, g, np.nan),
                            "exercise_boundary": Ss, "exercise_now": ex,
                            "gamma_one_sided_at_boundary": boundary, "root_not_finite": bad_root}
    _flags(diag, ("exercise_now", "gamma_one_sided_at_boundary", "root_not_finite"))
    gv = None
    if greeks:
        gl = np.where(live, g, -1.0)
        Sl = np.where(live, S_, 1.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            phi_g = -np.where(live, sq, 1.0)                 # sigma^2 g + r - q - sigma^2/2
            sl = np.where(live, s_, 1.0)
            dg = {"vega": -sl * gl * (gl - 1.0) / phi_g, "rho": -(gl - 1.0) / phi_g,
                  "epsilon": gl / phi_g}
            gb = np.where(boundary, g, 0.0)
            Sb = np.where(boundary, Ss, 1.0)
            g_bnd = gb * (gb - 1.0) * (K_ - Sb) / Sb**2
            delta = np.where(ex, -1.0, gl * V_live / Sl)
            gamma = np.where(boundary, g_bnd, np.where(ex, 0.0, gl * (gl - 1.0) * V_live / Sl**2))
            sens = {k: np.where(ex, 0.0, V_live * lss * v) for k, v in dg.items()}
        nanm = np.where(ok, 0.0, np.nan)
        gv = GreekVector(delta=delta + nanm, gamma=gamma + nanm, vega=sens["vega"] + nanm,
                         theta=np.zeros(shape) + nanm, rho=sens["rho"] + nanm,
                         epsilon=sens["epsilon"] + nanm)
    if np.any(bad_root):
        diag["warnings"] = [f"{int(np.count_nonzero(bad_root))} cell(s): the generalized root is "
                            "not finite (2r/sigma^2 beyond the float range); price NaN"]
    res = PricingResult(price, gv, diagnostics=diag, measure="Q", model_id=_PUTQ_ID)
    return finalize(res, scalar, shape=shape,
                    diagnostics_keys=("root", "exercise_boundary", "exercise_now",
                                      "gamma_one_sided_at_boundary", "root_not_finite"))


# --------------------------------------------------------------------------------------------- #
# Eq. 46: perpetual call on a constant dollar dividend
# --------------------------------------------------------------------------------------------- #
def perpetual_call_constant_dividend(S, K, r, sigma, d, greeks: bool = False) -> PricingResult:
    """Merton (1973) Eq. 46: perpetual call on a stock paying a constant dollar dividend rate d
    [R-exact], valid when K > d/r (Eq. 13; else ValueError: no closed form applies).

    x = 2d/(sigma^2 S), gamma = 2r/sigma^2: W = S Q(gamma + 1, x) - (d/r) Q(gamma, x) with
    Q = ``scipy.special.gammaincc`` (contract M5; ERRATA ME-01, ME-12). d = 0 gives W = S
    (Theorem 3), S = 0 gives 0; the value does not depend on K. Greeks (opt-in): delta
    Q(gamma + 1, x), gamma x^{gamma+1} e^{-x}/(Gamma(gamma + 1) S), theta 0; vega, rho, epsilon
    None. r > 0, sigma > 0, d >= 0 required. Diagnostics ``gamma_exponent``, ``d_over_r``.
    Homogeneous only with d scaled too (ERRATA ME-10). measure "Q", model_id
    "merton73:perpetual_call_const_div"."""
    greeks = _check_flag(greeks, "greeks")
    scalar = all_scalar(S, K, r, sigma, d)
    a = _arrays(S=S, K=K, r=r, sigma=sigma, d=d)
    check_lognormal_inputs(S=a["S"], K=a["K"], sigma=a["sigma"], r=a["r"])
    check_finite_or_nan(d=a["d"])
    with np.errstate(invalid="ignore"):
        if np.any(a["d"] < 0.0):
            raise ValueError("dividend rate d must be >= 0 (currency per year)")
    _require_positive_rate(a["r"], "the perpetual constant-dividend call (Eq. 46)")
    _require_positive_sigma(a["sigma"], "the perpetual constant-dividend call (Eq. 46)")
    shape, (S_, K_, r_, s_, d_) = _bcast(a["S"], a["K"], a["r"], a["sigma"], a["d"])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        dr = d_ / r_
        if np.any(K_ <= dr):
            i = int(np.flatnonzero((K_ <= dr).ravel())[0])
            raise ValueError(
                f"Eq. 46 needs K > d/r (Merton Eq. 13: no early exercise); got K = "
                f"{float(K_.ravel()[i])!r} <= d/r = {float(dr.ravel()[i])!r}. Early exercise may be "
                "optimal and no dlab closed form applies (no dlab engine prices a perpetual call "
                "on a continuous dollar dividend flow); a numerical approximation is "
                "dlab.models.exercise.escrowed_binomial_price on a long finite T with a discrete "
                "dividend schedule")
    nan_in = np.isnan(S_) | np.isnan(K_) | np.isnan(r_) | np.isnan(s_) | np.isnan(d_)
    gam = 2.0 * r_ / s_**2
    nodiv = ~nan_in & (d_ == 0.0)                       # Theorem 3: W = S
    zero_s = ~nan_in & ~nodiv & (S_ == 0.0)             # x = inf: W = 0
    live = ~nan_in & ~nodiv & ~zero_s
    Sl = np.where(live, S_, 1.0)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        x = 2.0 * np.where(live, d_, 1.0) / (s_**2 * Sl)
        gl = np.where(live, gam, 1.0)
        q1 = gammaincc(gl + 1.0, x)
        W_live = Sl * q1 - np.where(live, dr, 0.0) * gammaincc(gl, x)
        W_live = np.where(W_live < _TINY_NORMAL, 0.0, W_live)      # subnormal rounding: flush
    price = np.where(nodiv, S_, np.where(zero_s, 0.0, np.where(live, W_live, np.nan)))

    diag: dict[str, Any] = {"model": _EQ46_ID, "gamma_exponent": np.where(nan_in, np.nan, gam),
                            "d_over_r": np.where(nan_in, np.nan, dr)}
    gv = None
    if greeks:
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            lx = np.log(np.where(np.isfinite(x) & (x > 0.0), x, 1.0))
            g_live = np.exp((gl + 1.0) * lx - x - gammaln(gl + 1.0)) / Sl
            g_live = np.where(np.isfinite(x), g_live, 0.0)
        delta = np.where(nodiv, 1.0, np.where(zero_s, 0.0, q1))
        gamma = np.where(nodiv | zero_s, 0.0, g_live)
        nanm = np.where(nan_in, np.nan, 0.0)
        gv = GreekVector(delta=delta + nanm, gamma=gamma + nanm, theta=np.zeros(shape) + nanm)
    res = PricingResult(price, gv, diagnostics=diag, measure="Q", model_id=_EQ46_ID)
    return finalize(res, scalar, shape=shape, diagnostics_keys=("gamma_exponent", "d_over_r"))


# --------------------------------------------------------------------------------------------- #
# Eq. 62: perpetual callable warrant
# --------------------------------------------------------------------------------------------- #
def callable_warrant_perpetual(S, K, call_price) -> PricingResult:
    """Merton (1973) Eq. 58-62: perpetual warrant (strike K) the issuer may call at ``call_price``
    [R-exact, ERRATA ME-05 domain].

    S_bar = call_price + K; F = call_price S/(call_price + K) for S <= S_bar (region
    "continuation"), F = S - K for S > S_bar (region "called": the issuer calls at once and the
    holder converts). Diagnostics: ``S_bar``, ``region`` ("continuation" / "called" / "undefined"
    for NaN), ``callable_value`` C_prov = S - F, ``noncallable_value`` S (Theorem 3), ``n_called``.
    No Greeks. Homogeneous with S, K and call_price scaled together (ERRATA ME-10). S >= 0, K > 0,
    call_price >= 0. measure "Q", model_id "merton73:callable_warrant". Distinct from the
    Black-Scholes (1973) dilution warrants in ``dlab.structural.warrants``."""
    scalar = all_scalar(S, K, call_price)
    a = _arrays(S=S, K=K, call_price=call_price)
    check_lognormal_inputs(S=a["S"], K=a["K"])
    check_finite_or_nan(call_price=a["call_price"])
    with np.errstate(invalid="ignore"):
        if np.any(a["call_price"] < 0.0):
            raise ValueError("call_price must be >= 0 (the issuer's call price, currency)")
    shape, (S_, K_, cp) = _bcast(a["S"], a["K"], a["call_price"])
    nan_in = np.isnan(S_) | np.isnan(K_) | np.isnan(cp)
    S_bar = cp + K_
    called = ~nan_in & (S_ > S_bar)
    with np.errstate(invalid="ignore"):
        F = np.where(called, S_ - K_, cp * S_ / S_bar)
    F = np.where(nan_in, np.nan, F)
    region = np.where(nan_in, "undefined", np.where(called, "called", "continuation"))
    diag: dict[str, Any] = {"model": _EQ62_ID, "S_bar": S_bar, "region": region, "callable_value": S_ - F,
                            "noncallable_value": np.array(S_, dtype=np.float64),
                            "n_called": int(np.count_nonzero(called))}
    res = PricingResult(F, None, diagnostics=diag, measure="Q", model_id=_EQ62_ID)
    return finalize(res, scalar, shape=shape,
                    diagnostics_keys=("S_bar", "region", "callable_value", "noncallable_value"))
