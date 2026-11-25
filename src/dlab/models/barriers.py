"""Merton (1973) down-and-out call: finite maturity with an exponential barrier (Eq. 53-55) and the
perpetual constant-barrier case (Eq. 56-57).

Purpose
    Closed-form value of a European call that is extinguished (value 0, no rebate) the first time
    the stock touches the barrier B[tau] = b K e^{-eta tau} (tau = time to expiry, so the barrier
    grows towards b K at expiry at rate eta), q = 0, vectorized with numpy broadcasting:

    down_and_out_call(S, K, T, r, sigma, *, b, eta=0.0, greeks=False)   Eq. 55   [R-exact]
    perpetual_down_and_out_call(S, K, r, sigma, *, b)                  Eq. 57   [R-exact]

    Both are European prices. For r >= 0 (with q = 0 and B <= K, i.e. b <= 1) the option is
    worth more alive than dead (f >= (S - K)^+, ERRATA ME-04, GV-ME-12), so the same formulas
    price the American down-and-out call (Merton §3.9). For r < 0 that equivalence fails: Eq. 55
    can fall below the exercise value S - K (S 200, K 100, T 1, r -2%, sigma 30%, b .9: 98.1455
    against 100; review R3-F4), so the American option is worth more and Eq. 55 is a European
    price only; such cells carry the flag ``negative_rate_european_only``. The path-engine Monte
    Carlo cross-check is ``dlab.models.paths.knock_out_call_mc`` (builder B1's wiring test).

Equations (BS = Black-Scholes call with q = 0 on (K, T, r, sigma); B = B[T] = b K e^{-eta T})
    Eq. 55, image form (ERRATA ME-03; identical to the paper's erfc display):
        f(S) = BS(S) - (S/B)^{1 - dbar} BS(B^2/S),   dbar = 2 (r - eta)/sigma^2  (dbar < 0 valid)
    which is the paper's
        f = [S erfc(h1) - K e^{-rT} erfc(h2)]/2 - (S/B)^{-dbar} [B erfc(h3) - (S/B) K e^{-rT}
            erfc(h4)]/2,  h1,2 = -[ln(S/K) + (r +- sigma^2/2) T]/sqrt(2 sigma^2 T),
        h3,4 = -[2 ln(B/K) - ln(S/K) + (r +- sigma^2/2) T]/sqrt(2 sigma^2 T).
    The image term is evaluated in log space, exp(a ln(S/B) + ln BS(X)) with a = 1 - dbar and
    X = B^2/S, so (S/B)^a never overflows when eta > r and sigma is small (BS(X) underflows to 0
    there and the image vanishes); f is floored at 0 (rounding-level negatives next to the
    barrier). Greeks by the chain rule on the image form with ``dlab.greeks.bsm`` delta / gamma
    (F = (S/B)^a, Delta_X, Gamma_X at X):
        delta = Delta(S) - (F/S) [a BS(X) - X Delta_X]
        gamma = Gamma(S) - (F/S^2) [a (a - 1) BS(X) - 2 (a - 1) X Delta_X + X^2 Gamma_X]
    Eq. 57 (eta = 0, T = infinity, barrier b K): f(S) = S - b K (S/(b K))^{-gamma}, gamma = 2r/sigma^2
    (concave, elasticity > 1, f >= S - b K). |Eq. 55 - Eq. 57| <= K e^{-r tau} at eta = 0
    (ERRATA ME-04 clarification; the catalog's "~1e-8 at tau 300" is false: 2.3e-5).

Units
    S, K, prices, barrier: currency; T in years (ACT/365F); r, sigma, eta annualized decimals; b
    dimensionless (barrier at expiry as a fraction of K). Greeks raw calculus: delta per unit of
    spot, gamma per unit of spot squared.

Results
    ``PricingResult``, measure "Q", model_ids "merton73:down_and_out",
    "merton73:perpetual_down_and_out". Shapes follow R1. Diagnostics: ``barrier`` (B[T], or b K
    for Eq. 57), ``delta_bar`` (Eq. 55) / ``gamma_exponent`` (Eq. 57), bool arrays
    ``knocked_out`` and ``sigma_zero_limit`` (Eq. 55 also ``image_overflow`` and
    ``negative_rate_european_only``: r < 0 on a live cell with T > 0, where the price is not the
    American one), their ``n_`` counts and the ``flags`` tuple.

Rules (contract M6)
    * q = 0 only (the paper's formula; no q argument). Call only.
    * b = 0: no barrier; ``down_and_out_call`` returns ``dlab.greeks.bsm.price`` exactly (explicit
      branch: the literal formula is NaN there, ERRATA ME-03, ME-22); Eq. 57 returns S.
    * 0 <= b <= 1 else ValueError (ERRATA ME-19: the image solution assumes B <= K; b = 1.2 gives
      9.87 against a payoff of 25). eta >= 0 else ValueError (Merton's eta is the barrier growth
      rate, ERRATA ME-24).
    * S <= B[T] (at or below the barrier at valuation): value 0, delta and gamma 0, flag
      ``knocked_out``. T = 0: the payoff (S - K)^+ for S > b K.
    * sigma <= 1e-12 (bsm's zero-vol threshold): the deterministic limit (S - K e^{-rT})^+ for
      S > B[T] (the deterministic path never meets the barrier before an in-the-money expiry),
      flag ``sigma_zero_limit``. Eq. 57 at sigma = 0 (gamma = infinity): S for S > b K.
    * Eq. 57 needs r > 0 (gamma > 0); r <= 0 raises ValueError.
    * Eq. 55 accepts r < 0 (the image method needs no sign) as a European price; it is not the
      American price there (flag ``negative_rate_european_only``; American engines: contract
      §7.1 router, NUMERICAL_REQUIRED).

Input policy
    ValueError naming the argument for S < 0, K <= 0, T < 0, sigma < 0, b outside [0, 1], eta < 0,
    +/-inf in any numeric input (D-inf), None / non-numeric input, a non-bool ``greeks``. b and eta
    are keyword-only. NaN propagates cell by cell.

Sources: Merton (1973) Eqs. 53-57, footnote 69 (no rebate); SPEC_MERTON_1973 §3.9, §6.6, §9.2,
    §9.4, §9.5; catalog ME.C07, ME.C08; ERRATA ME-03 (image form, b = 0 branch), ME-04 (concavity
    is perpetual-only; Eq. 55 -> 57 gap bounded by K e^{-r tau}), ME-10 (homogeneity), ME-19
    (b > 1 is an error), ME-21 (MC acceptance with Bonferroni bands, B1), ME-22 (b = 0 / 1e-6),
    ME-24 (eta notation), ME-25 (goldens); Phase 5 contract §0.3 M6, §0.5, §6.3.

Limitations
    * Greeks are delta and gamma only; vega, theta, rho and epsilon are None (their FD values are
      available through ``dlab.greeks.numerical.numerical_greeks`` with a callable adapter).
    * No rebates, up-and-out / up-and-in, put barriers or a generalized-carry (q != 0) barrier
      (deferred, contract §13). The barrier is monitored continuously.
    * Next to the barrier the value is a difference of two terms of the size of the vanilla, so it
      carries an absolute rounding error of order eps x BS(S) (at S = B (1 + 1e-9) the value
      8.85e-8 has about 2e-7 relative error in any double-precision evaluation).
    * The finite-tau price is not concave in S (ERRATA ME-04); only Eq. 57 is.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array, finalize
from .._util.validate import check_finite_or_nan, check_lognormal_inputs
from ..core.result import GreekVector, PricingResult
from ..greeks import bsm as _bsm

__all__ = ["down_and_out_call", "perpetual_down_and_out_call"]

_DAO_ID = "merton73:down_and_out"
_PDAO_ID = "merton73:perpetual_down_and_out"
_TINY = 1e-12            # bsm's zero-vol / expiry threshold


def _check_b(b: np.ndarray) -> None:
    check_finite_or_nan(b=b)
    with np.errstate(invalid="ignore"):
        if np.any((b < 0.0) | (b > 1.0)):
            raise ValueError("b must be in [0, 1] (barrier at expiry as a fraction of K; ERRATA "
                             "ME-19: the image solution assumes B <= K, b > 1 is invalid)")


def _flags(diag: dict[str, Any], names: tuple[str, ...]) -> None:
    set_ = []
    for n in names:
        cnt = int(np.count_nonzero(diag[n]))
        diag[f"n_{n}"] = cnt
        if cnt:
            set_.append(n)
    diag["flags"] = tuple(set_)


def down_and_out_call(S, K, T, r, sigma, *, b, eta=0.0, greeks: bool = False) -> PricingResult:
    """Merton (1973) Eq. 55: down-and-out call with barrier B[tau] = b K e^{-eta tau}, q = 0
    [R-exact].

    f = BS(S) - (S/B)^{1 - dbar} BS(B^2/S), dbar = 2(r - eta)/sigma^2, B = b K e^{-eta T}
    (module docstring). b = 0 is ``bsm.price`` exactly; 0 <= b <= 1 and eta >= 0 else ValueError;
    S <= B[T] gives 0 with flag ``knocked_out``; T = 0 gives the payoff; sigma <= 1e-12 the
    deterministic limit (flag ``sigma_zero_limit``). A European price; it equals the American one
    only for r >= 0 (live r < 0 cells carry the flag ``negative_rate_european_only``). Greeks
    (opt-in): delta and gamma by the chain rule with bsm Greeks; vega, theta, rho, epsilon None.
    measure "Q", model_id "merton73:down_and_out"."""
    greeks = _bsm._check_flag(greeks, "greeks")
    scalar = all_scalar(S, K, T, r, sigma, b, eta)
    a = {n: as_float_array(v, n) for n, v in
         (("S", S), ("K", K), ("T", T), ("r", r), ("sigma", sigma), ("b", b), ("eta", eta))}
    check_lognormal_inputs(S=a["S"], K=a["K"], T=a["T"], sigma=a["sigma"], r=a["r"])
    _check_b(a["b"])
    check_finite_or_nan(eta=a["eta"])
    with np.errstate(invalid="ignore"):
        if np.any(a["eta"] < 0.0):
            raise ValueError("eta must be >= 0 (barrier growth rate; ERRATA ME-24)")
    S_, K_, T_, r_, s_, b_, e_ = (np.array(x, dtype=np.float64) for x in np.broadcast_arrays(
        a["S"], a["K"], a["T"], a["r"], a["sigma"], a["b"], a["eta"]))
    shape = S_.shape
    nan_in = (np.isnan(S_) | np.isnan(K_) | np.isnan(T_) | np.isnan(r_) | np.isnan(s_)
              | np.isnan(b_) | np.isnan(e_))

    van = _bsm.price(S_, K_, T_, r_, s_, 0.0, "call", greeks)
    V = np.asarray(van.price, dtype=np.float64)
    B = b_ * K_ * np.exp(-e_ * T_)
    barrier = b_ > 0.0
    ko = ~nan_in & barrier & (S_ <= B)
    lim = ~nan_in & barrier & ~ko & (s_ <= _TINY)            # deterministic limit: image = 0
    img_cells = ~nan_in & barrier & ~ko & ~lim
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        dbar = 2.0 * (r_ - e_) / s_**2
        Bi = np.where(img_cells, B, 1.0)
        Si = np.where(img_cells, S_, 2.0)
        X = Bi * Bi / Si
        ai = np.where(img_cells, 1.0 - dbar, 0.0)
        lsb = np.log(Si / Bi)                                 # > 0 on image cells
    img = _bsm.price(X, np.where(img_cells, K_, 1.0), np.where(img_cells, T_, 1.0),
                     np.where(img_cells, r_, 0.0), np.where(img_cells, s_, 1.0), 0.0, "call",
                     greeks)

    def scaled(val) -> np.ndarray:
        """F * val = exp(a ln(S/B) + ln val) for val >= 0 (0 where val == 0)."""
        v = np.asarray(val, dtype=np.float64)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
            out = np.exp(ai * lsb + np.log(np.where(v > 0.0, v, 1.0)))
        return np.where(img_cells & (v > 0.0), out, 0.0)

    FI = scaled(img.price)
    # the image is bounded by the vanilla; a non-finite one is unreachable numerics: NaN + code
    image_overflow = img_cells & ~np.isfinite(FI)
    with np.errstate(invalid="ignore"):
        f = np.maximum(V - FI, 0.0)
    price = np.where(ko, 0.0, np.where(nan_in | image_overflow, np.nan, f))

    # r < 0: Eq. 55 can fall below S - K, so it is not the American price (review R3-F4)
    with np.errstate(invalid="ignore"):
        eu_only = ~nan_in & ~ko & (r_ < 0.0) & (T_ > 0.0)
    diag: dict[str, Any] = {"model": _DAO_ID, "barrier": np.where(nan_in, np.nan, B),
                            "delta_bar": np.where(nan_in | ~barrier, np.nan, dbar),
                            "knocked_out": ko, "sigma_zero_limit": lim,
                            "image_overflow": image_overflow,
                            "negative_rate_european_only": eu_only}
    _flags(diag, ("knocked_out", "sigma_zero_limit", "image_overflow",
                  "negative_rate_european_only"))
    warns: list[str] = []
    if np.any(image_overflow):
        warns.append(f"{int(np.count_nonzero(image_overflow))} cell(s): the image term "
                     "(S/B)^{1 - dbar} BS(B^2/S) is not finite in floating point; price NaN")
    gv = None
    if greeks:
        FD = scaled(img.greeks.delta)
        FG = scaled(img.greeks.gamma)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            i_delta = (ai * FI - X * FD) / Si
            i_gamma = (ai * (ai - 1.0) * FI - 2.0 * (ai - 1.0) * X * FD + X * X * FG) / Si**2
        dV = np.asarray(van.greeks.delta, dtype=np.float64)
        gV = np.asarray(van.greeks.gamma, dtype=np.float64)
        delta = np.where(ko, 0.0, np.where(img_cells, dV - i_delta, dV))
        gamma = np.where(ko, 0.0, np.where(img_cells, gV - i_gamma, gV))
        nanm = np.where(nan_in | image_overflow, np.nan, 0.0)
        gv = GreekVector(delta=delta + nanm, gamma=gamma + nanm)
        dirac = ~nan_in & ~ko & ~image_overflow & np.isnan(gamma)
        if np.any(dirac):
            warns.append(f"{int(np.count_nonzero(dirac))} cell(s) at the strike at expiry (or at "
                         "the forward kink at sigma = 0): gamma is NaN (Dirac, R2)")
    if warns:
        diag["warnings"] = warns
    res = PricingResult(price, gv, diagnostics=diag, measure="Q", model_id=_DAO_ID)
    return finalize(res, scalar, shape=shape,
                    diagnostics_keys=("barrier", "delta_bar", "knocked_out", "sigma_zero_limit",
                                      "image_overflow", "negative_rate_european_only"))


def perpetual_down_and_out_call(S, K, r, sigma, *, b) -> PricingResult:
    """Merton (1973) Eq. 57: perpetual down-and-out call, constant barrier b K, q = 0 [R-exact].

    f(S) = S - b K (S/(b K))^{-gamma}, gamma = 2r/sigma^2, for S > b K; S <= b K gives 0 (flag
    ``knocked_out``); b = 0 gives S (Theorem 3); sigma = 0 gives S above the barrier (flag
    ``sigma_zero_limit``). r > 0 required. Concave in S with elasticity > 1 (ERRATA ME-04).
    measure "Q", model_id "merton73:perpetual_down_and_out"."""
    scalar = all_scalar(S, K, r, sigma, b)
    a = {n: as_float_array(v, n) for n, v in
         (("S", S), ("K", K), ("r", r), ("sigma", sigma), ("b", b))}
    check_lognormal_inputs(S=a["S"], K=a["K"], sigma=a["sigma"], r=a["r"])
    _check_b(a["b"])
    with np.errstate(invalid="ignore"):
        if np.any(a["r"] <= 0.0):
            raise ValueError("rate r must be > 0 for the perpetual down-and-out call (Eq. 57 "
                             "needs gamma = 2r/sigma^2 > 0)")
    S_, K_, r_, s_, b_ = (np.array(x, dtype=np.float64) for x in np.broadcast_arrays(
        a["S"], a["K"], a["r"], a["sigma"], a["b"]))
    shape = S_.shape
    nan_in = np.isnan(S_) | np.isnan(K_) | np.isnan(r_) | np.isnan(s_) | np.isnan(b_)
    bK = b_ * K_
    barrier = b_ > 0.0
    ko = ~nan_in & barrier & (S_ <= bK)
    with np.errstate(divide="ignore", over="ignore", invalid="ignore", under="ignore"):
        gam = 2.0 * r_ / s_**2
        lim = ~nan_in & barrier & ~ko & ~np.isfinite(gam)
        live = ~nan_in & barrier & ~ko & ~lim
        lr = np.log(np.where(live, S_, 2.0) / np.where(live, bK, 1.0))
        f_live = S_ - bK * np.exp(-np.where(live, gam, 0.0) * lr)
    price = np.where(nan_in, np.nan,
                     np.where(ko, 0.0, np.where(live, f_live, S_)))   # b = 0 or sigma = 0: S
    diag: dict[str, Any] = {"model": _PDAO_ID, "barrier": np.where(nan_in, np.nan, bK),
                            "gamma_exponent": np.where(nan_in, np.nan, gam),
                            "knocked_out": ko, "sigma_zero_limit": lim}
    _flags(diag, ("knocked_out", "sigma_zero_limit"))
    res = PricingResult(price, None, diagnostics=diag, measure="Q", model_id=_PDAO_ID)
    return finalize(res, scalar, shape=shape,
                    diagnostics_keys=("barrier", "gamma_exponent", "knocked_out",
                                      "sigma_zero_limit"))
