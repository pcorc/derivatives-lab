"""Model-free rational-bounds checks (Merton 1973, Part I): the legacy European ladder report and
the Phase 5 bounds battery.

Two parts share this module. (1) ``rational_bounds_report`` (Phase 1, frozen verbatim: its body
and its 11 check names are pinned by the Phase 1 tests); its docstring follows directly. (2) The
Phase 5 battery - ``check_chain``, ``check_snapshot``, ``check_model``, ``check_portfolio``,
``BoundsReport``, ``TolerancePolicy``, ``Finding``, ``CHECK_IDS`` - described in the second half
of this docstring ("Phase 5 bounds battery").

Part 1 - legacy report

Purpose
    Distribution-free no-arbitrage invariants that any rational model output or market mark of
    EUROPEAN options on one underlying and one expiry must satisfy (core-concepts.md §5). Run
    against every model, every calibration and, later, live chain snapshots.

Checks (A = S e^{-qT}, B(K) = K e^{-rT}; strikes sorted ascending, K_1 < ... < K_n)
    needs S and T:
        call_lower_bound   C >= max(0, A - B)          call_upper_bound   C <= A
        put_lower_bound    P >= max(0, B - A)          european_put_call_parity
                           |C - P - (A - B)| <= max(tol, 1e-6 S)   (carry-aware, ERRATA ME-15)
    needs T:
        call_strike_slope  dC/dK >= -e^{-rT}           put_strike_slope   dP/dK <= e^{-rT}
        put_upper_bound    P <= K e^{-rT}
    model-free (no S, no T):
        call_monotone      dC/dK <= 0                  put_monotone       dP/dK >= 0
        call_convex        slope_{i+1} - slope_i >= 0  put_convex         (same for puts)
    with divided-difference slopes slope_i = (C_{i+1} - C_i) / (K_{i+1} - K_i). Convexity is the
    lambda-form of Merton's butterfly condition and is correct on NON-UNIFORM strikes
    (ERRATA ME-11: the old np.diff(C, 2) check flagged the arbitrage-free BSM chain
    K = [80, 81, 100, 101, 130] and missed real butterflies on uneven ladders).

Tolerance semantics (one ``tol``, default 1e-8, absolute)
    * price-level checks (bounds) compare in currency: C >= bound - tol, C <= bound + tol;
    * slope checks compare divided differences (currency per unit of strike, dimensionless):
      dC/dK <= tol, dC/dK >= -e^{-rT} - tol;
    * convexity compares the change in consecutive slopes (dimensionless): >= -tol;
    * parity uses max(tol, 1e-6 S) in currency.

Inputs
    S and T are optional (``None``; a NaN is treated the same). Checks that need a missing input
    are not run and are listed under ``checks_skipped`` (omitting them used to produce false
    violations against NaN). ValueError for duplicate or non-finite strikes, price arrays whose
    length differs from K, a non-1-D K, S < 0 or T < 0.

Returns
    {'passed': bool, 'violations': [names], 'checks_run': [names], 'checks_skipped': [names]}

Sources: Merton (1973) "Theory of Rational Option Pricing", Theorems 1-3, 8-9 and the convexity
    corollary; SPEC_MERTON_1973_RATIONAL_OPTION_PRICING §6.2 (B3, B7, B10 convexity, B16 parity);
    ERRATA ME-11 (divided-difference convexity), ME-15 (carry term in parity),
    ME-09 / ME-14 (dividend-adjusted American brackets, deferred to plan Phase 5).

Limitations
    * European options only. American marks on dividend-paying underlyings legitimately violate
      the European put upper bound and parity; the dividend-adjusted American bracket
      F - S + K P(T) <= G <= F - S e^{-qT} + K (ERRATA ME-09, ME-14) and the full B1-B21
      ``BoundsReport`` battery are plan Phase 5. Do not run this report on American chains.
    * A NaN price makes every check that touches it report a violation (comparisons with NaN are
      False): missing marks are visible, but as violations, not as a separate status.
    * One absolute ``tol`` for all checks; no bid/ask-aware or relative tolerances, no Monte Carlo
      standard-error bands (Phase 5).
    * The parity floor 1e-6 S is fixed and absolute.
    The Phase 5 battery below lifts these limitations; this report is kept unchanged (owner
    question §14 #20 of the Phase 5 contract: frozen, not delegated to ``check_chain``).

Part 2 - Phase 5 bounds battery [M] (Phase 5 interface contract §8; decision M10, M12)

Purpose
    The paper's Part-I theorems as an executable test oracle: every finding is a bug or an
    arbitrage, never a modelling choice (SPEC_MERTON_1973 §9.3). ``check_chain`` runs the chain
    checks on marks (any number of expiries, European or American, lognormal or normal family,
    bid / ask and Monte Carlo standard errors); ``check_snapshot`` adapts an
    ``OptionChainSnapshot``; ``check_model`` evaluates a pricer on a (moneyness x tau x sigma x r x
    q) grid and adds the comparative statics; ``check_portfolio`` is Theorem 7. Each returns a
    JSON-serializable ``BoundsReport``. The checker produces no prices: ``BoundsReport.measure`` is
    the marks' label ("traded" for market marks, the pricer's "Q" / "Q-model:<id>").

Notation: S spot, K strike, tau expiry (years), P = P(tau) discount factor, c = carry factor (S c
is the discounted forward: e^{-q tau}, a supplied factor, or (S - PV(D))/S for discrete
dividends), f / g European call / put, F / G American call / put, w = +1 call / -1 put.

Check set (``CHECK_IDS`` maps each id to its theorem; ERRATA ids in brackets)
    European (lognormal):  B1 f, g >= 0; B3 f >= S c - K P, g >= K P - S c (with B1 the
        Theorem 1 bounds max(0, .), carry [ME-15]); B7 f <= S c; B17 Cor. 1 g <= K P; B16 parity
        |f - g - S c + K P|; B6 df/dK <= 0, dg/dK >= 0; B11 df/dK >= -P, dg/dK <= P; B10 convexity
        on divided-difference slopes s_i = (V_{i+1} - V_i)/(K_{i+1} - K_i): s_{i+1} - s_i >= 0
        [ME-11]. Differences use the finite marks of a ladder (a missing mark never hides a
        violation across its gap).
    American: B1; B2 F >= max(0, S - K), G >= max(0, K - S); B5 F >= f, G >= g (European marks
        supplied); B6; weak B11 dF/dK >= -P*, dG/dK <= P* with P* = max_{t <= tau} P(0, t) (1 at
        non-negative rates; the spec's -1 / 1 is broken by correct prices when r < 0: the
        exercise-time payoff difference K2 - K1 is worth up to (K2 - K1) P*; ERRATA ME-27,
        same correction as MS-28); B10; B4 F(tau_long) >= F(tau_short) at
        common strikes (exact strike equality); dividend-adjusted bracket
        F - S + K P <= G <= F - S c + K (= F - S + K + PV(D)) [ME-09, ME-14], gated per expiry
        on non-negative forward rates and carry (its replication holds K in cash and the stock);
        MS-28 F <= S max_t c(t), G <= K max_t P(t) [MS-28]; B8 (Theorem 2 via the exercise
        router, European marks supplied): where ``dlab.models.exercise.route`` says
        EUROPEAN_EXACT for (right, K, tau, the chain's rates and payouts), F <= f (B8 carries the
        F > f side, B5 the F < f side: together F = f) [ME-06, ME-08, ME-16, ME-26]; a right whose
        European marks are not supplied is not compared (partial skip "no_european_<right>_marks"
        per expiry; when nothing is compared the skip reason names that right before any router
        outcome "no_european_exact_route" of the other); B18 (WARNING
        only, [H]): with r > 0 and non-negative forwards (so never on the ME-26 / curve put gate:
        the router's put route is NUMERICAL_REQUIRED whenever r > 0) and European puts supplied,
        a put with S < K min(1, r/q) - in the money relative to the tau -> 0 limit of the
        exercise boundary (Kim 1990; plain ITM S < K when q = 0, as in Theorem 13) - with
        G - g <= tol is a suspect pricer. The boundary limit matters when q > r: at r 1%, q 6%
        the region starts at K/6 and the lattice premium of a K 130 put is 0.0 (no warning).
        With a DividendSchedule q = 0 after the last ex-date, and an expiry with an ex-date AT
        expiry is skipped (exercise before it is never optimal: G = g legitimately). Skipped
        "european_only": B3, B7, B17 Cor. 1, parity.
    Router inputs (B8, B18): a flat r, a DiscountCurve, or the log-linear DiscountCurve through
        per-expiry discount factors (the gates' assumption between expiries); q (flat yield) or a
        DividendSchedule (``route(dividends=...)``, Eq. 12 per strike). Carry factors given as
        ``carry=`` do not determine the payout path: B8 is then skipped
        ("carry_factors_only ...") and B18 falls back to the r > 0 gate. check_snapshot routes
        each expiry with its own flat r and q (no European marks there, so B8 never runs).
    Normal family (``model_family="normal"``): K <= 0 and S <= 0 allowed; B7, B17 Cor. 1, MS-28
        and the American bracket are skipped "limited_liability"; B8 is skipped "lognormal_only"
        (the router's gates need K > 0, and its negative-rate gates use lognormal put-call
        symmetry); in check_model B9, B17 Cor. 2 "limited_liability", B12' / B13
        "not_DISP_normal_model", B20 "lognormal_only" (Theorem 14 is a BSM comparative static and
        a correct Bachelier call can fall as r rises).
    check_model adds: B12 F(kS, kK; sigma x k in the normal family)/k = F (every currency input
        scaled [ME-10]); B12' and B13 (``homogeneity=True``, D.I.S.P. models only); B21 value
        non-decreasing under a sigma bump (both rights); B20 call non-decreasing under an r bump;
        B9 S - K P(tau_L) <= f(tau_L) <= S at tau_L in grid["tau_long"], gated on q = 0 and r > 0
        [ME-17]; B17 Cor. 2 g(tau_L) <= K P(tau_L) (European, r > 0).

Tolerance and severity ([H]; ``TolerancePolicy``)
    Every comparison is a linear functional sum_k w_k V_k of marks against a bound. tol =
    max(floor, band) in the check's unit: floor = rel_floor scale max(1, sum|w|/2) (currency) or
    rel_floor scale sum|w|/2 (slope, slope_change: the currency floor / dK), rel_floor 1e-10
    (model mode) or 1e-6 (market mode, as ``exposure.quality.parity_quality``), scale = S
    (lognormal) or max(|S|, max |K|) (normal); band = spread_k sum|w_k| hs_k + engine_rel_error
    scale sum|w_k| + z sum|w_k| SE_k with z = Phi^-1(1 - mc_alpha/(2m)), m = the number of
    comparisons with a Monte Carlo leg in the report (Bonferroni [ME-21]); sum|w_k| SE_k bounds
    the SD of the combination whatever the correlation of the legs. Pass if magnitude <= tol,
    WARNING if <= warn_factor tol (10), ERROR otherwise. Non-finite comparisons are counted
    (``diagnostics["n_nonfinite_comparisons"]``), never evaluated; a check with no finite
    comparison is skipped "no_finite_marks".

Units
    Prices, strikes, spots, magnitudes and tolerances of currency checks: currency per unit of
    underlying. Slopes: dimensionless (currency per unit of strike); slope changes:
    dimensionless. Rates, yields: continuously compounded annual decimals; tau: years (ACT/365F).
    ``BoundsReport.units`` states every field.

Sources: Merton (1973) Theorems 1-15, Eqs. 1-20, Corollaries 1-2; SPEC_MERTON_1973 §1.4, §3.2
    (B1-B21), §5, §6.2, §8 Phase 2, §9.3; IMPLEMENTATION_PLAN §1.5, §4 Phase 5; catalog
    ME.C12, ME.C13, ME.C14, ME.C15; Phase 5 interface contract §8; ERRATA ME-06, ME-08, ME-09,
    ME-10, ME-11, ME-14, ME-15, ME-16, ME-17, ME-21, ME-26, ME-27, ME-28, MS-12, MS-16, MS-28;
    Kim (1990) for the tau -> 0 put boundary limit K min(1, r/q) used by the B18 gate (ME-28).

Limitations
    * B8 is only as complete as the router: its conditions are sufficient, so a cell the router
      sends to NUMERICAL_REQUIRED is not compared even when F = f there. B14 is not checkable on
      data; B16 (15)-(16) with a borrowing curve P' is deferred (one curve, M12).
    * B18 is a heuristic: an ex-date just before expiry (not at it), or a put barely inside the
      boundary limit, can leave a premium below the tolerance; it is a WARNING, never an ERROR.
      The boundary limit K min(1, r/q) uses the flat-equivalent r and q of each expiry.
    * With per-expiry discount or carry factors (arrays) the gates and the MS-28 maxima are known
      only at the given expiries; monotonicity between them is assumed (a DiscountCurve is checked
      at its pillars).
    * B4 pairs strikes by exact equality across expiries.
    * check_model calls the pricer with scalar S, T, r, sigma, q and a strike vector (every dlab
      engine takes one: ``finite_difference.price`` broadcasts, one grid per strike). Currency
      inputs other than S, K (and sigma in the normal family) - dollar dividends, barrier levels -
      must be expressed relative to S or K by the wrapper for B12 to apply (ERRATA ME-10).
    * For Monte Carlo pricers B13, B20 and B21 are smoke values only (contract §8.2): a paired SE
      is not available from a PricingResult, and the independent-legs band is vacuous for
      bump-sized differences.
    * The engine error is the caller's budget (``engine_rel_error``, per engine and grid; the
      checker cannot know it). Lattices and PDE grids at fixed steps also need bumps
      h_sigma = h_r = 1e-2 (their price is not smooth in sigma or r at fixed steps).
      tests/diagnostics/test_check_model.py pins measured policies: CRR-201 / 501 3e-4; LR-201
      1e-6 European, 2e-4 / 5e-4 American; FDM auto grid 1e-4 European, 1e-4 / 5e-4 American
      (tau <= 5, never B9: at T 1000 its call is 113.64 > S); BAW 1e-9 (its American call falls
      as r rises in deep-OTM short-dated cells with q > r, 1.1e-9 S per 1e-4 of r, where the
      true value rises). Monte Carlo estimators can fail silently at sigma sqrt(tau) >> 1
      (monte_carlo.price at tau 1000, sigma 40%: a call off S by 1e-3 to 2 with a 1e-16
      stderr), so keep grid["tau_long"] modest for Monte Carlo pricers.
"""
from __future__ import annotations

import inspect
import json
import math
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.special import ndtri

from .._util.arrays import as_float_array
from .._util.rng import DEFAULT_SEED, make_rng
from .._util.validate import check_lognormal_inputs, check_style
from ..core.curves import DiscountCurve, DividendSchedule, NegativeForwardWarning
from ..core.result import PricingResult, validate_measure

__all__ = [
    "rational_bounds_report",
    # Phase 5 bounds battery (contract §8)
    "CHECK_IDS", "SEVERITIES", "MODEL_FAMILIES", "POLICY_MODES", "FINDING_UNITS",
    "TolerancePolicy", "Finding", "BoundsReport",
    "check_chain", "check_snapshot", "check_model", "check_portfolio",
]


def _supplied(x) -> bool:
    return x is not None and not np.isnan(float(x))


def rational_bounds_report(
    K: np.ndarray,
    call_prices: np.ndarray | None = None,
    put_prices: np.ndarray | None = None,
    S: float | None = None,
    T: float | None = None,
    r: float = 0.0,
    q: float = 0.0,
    tol: float = 1e-8,
) -> dict:
    """Check European no-arbitrage invariants across one strike ladder (any order).

    S and T are optional: checks that need them are skipped (listed under ``checks_skipped``)
    when they are ``None`` or NaN. See the module docstring for each check, which inputs it
    needs and the units of ``tol``.

    Returns {'passed': bool, 'violations': [...], 'checks_run': [...], 'checks_skipped': [...]}.
    """
    K = np.asarray(K, dtype=float)
    if K.ndim != 1:
        raise ValueError("K must be a 1-D array of strikes")
    if not np.all(np.isfinite(K)):
        raise ValueError("strikes must be finite")
    order = np.argsort(K, kind="stable")
    K = K[order]
    dK = np.diff(K)
    if np.any(dK == 0.0):
        dup = np.unique(K[1:][dK == 0.0])
        raise ValueError(f"duplicate strikes {dup.tolist()}: aggregate or drop duplicate quotes first")

    def _prices(x, name):
        if x is None:
            return None
        a = np.asarray(x, dtype=float)
        if a.shape != (K.size,):
            raise ValueError(f"{name} must have the same length as K ({K.size}), got shape {a.shape}")
        return a[order]

    C = _prices(call_prices, "call_prices")
    P = _prices(put_prices, "put_prices")

    has_S, has_T = _supplied(S), _supplied(T)
    check_lognormal_inputs(S=S if has_S else None, T=T if has_T else None)
    S_ = float(S) if has_S else np.nan
    T_ = float(T) if has_T else np.nan
    df_r, df_q = np.exp(-r * T_), np.exp(-q * T_)

    violations: list[str] = []
    checks: list[str] = []
    skipped: list[str] = []

    def _check(name, needs_S, needs_T, ok_fn):
        if (needs_S and not has_S) or (needs_T and not has_T):
            skipped.append(name)
            return
        checks.append(name)
        if not bool(ok_fn()):
            violations.append(name)

    if C is not None:
        _check("call_lower_bound C >= max(0, S e^-qT - K e^-rT)", True, True,
               lambda: np.all(C >= np.maximum(S_ * df_q - K * df_r, 0.0) - tol))
        _check("call_upper_bound C <= S e^-qT", True, True, lambda: np.all(C <= S_ * df_q + tol))
        if K.size >= 2:
            dCdK = np.diff(C) / dK
            _check("call_monotone_decreasing_in_K", False, False, lambda: np.all(dCdK <= tol))
            _check("call_strike_slope >= -e^-rT", False, True, lambda: np.all(dCdK >= -df_r - tol))
        if K.size >= 3:
            _check("call_convex_in_K (no butterfly arb)", False, False,
                   lambda: np.all(np.diff(dCdK) >= -tol))
    if P is not None:
        _check("put_lower_bound P >= max(0, K e^-rT - S e^-qT)", True, True,
               lambda: np.all(P >= np.maximum(K * df_r - S_ * df_q, 0.0) - tol))
        _check("put_upper_bound P <= K e^-rT", False, True, lambda: np.all(P <= K * df_r + tol))
        if K.size >= 2:
            dPdK = np.diff(P) / dK
            _check("put_monotone_increasing_in_K", False, False, lambda: np.all(dPdK >= -tol))
            _check("put_strike_slope <= e^-rT", False, True, lambda: np.all(dPdK <= df_r + tol))
        if K.size >= 3:
            _check("put_convex_in_K", False, False, lambda: np.all(np.diff(dPdK) >= -tol))
    if C is not None and P is not None:
        _check("european_put_call_parity", True, True,
               lambda: np.all(np.abs(C - P - (S_ * df_q - K * df_r)) <= max(tol, 1e-6 * S_)))

    return {"passed": not violations, "violations": violations, "checks_run": checks,
            "checks_skipped": skipped}


# ============================================================================================= #
# Phase 5 bounds battery (Phase 5 interface contract §8; tag [M]; severity 10x rule [H]).
# Everything below is new; ``rational_bounds_report`` above is frozen verbatim.
# ============================================================================================= #
SEVERITIES: tuple[str, ...] = ("WARNING", "ERROR")
MODEL_FAMILIES: tuple[str, ...] = ("lognormal", "normal")
POLICY_MODES: tuple[str, ...] = ("model", "market")
FINDING_UNITS: tuple[str, ...] = ("currency", "slope", "slope_change")
_STYLES: tuple[str, ...] = ("european", "american")

#: check_id -> theorem / equation reference (Merton 1973 numbering; ERRATA ids)
CHECK_IDS: Mapping[str, str] = MappingProxyType({
    "B1.nonneg": "Merton (1973) Eqs. 1-2: F, f, G, g >= 0 (limited liability)",
    "B2.american_intrinsic": "Eqs. 3, 17: F >= max(0, S - K), G >= max(0, K - S) (American)",
    "B3.call_lower": ("Theorem 1 with carry (ERRATA ME-15): f >= S c - K P "
                      "(with B1: f >= max(0, S c - K P))"),
    "B3.put_lower": ("Theorem 1 / Section 4 with carry: g >= K P - S c "
                     "(with B1: g >= max(0, K P - S c))"),
    "B4.maturity": "Eq. 4: F(S, tau1; K) >= F(S, tau2; K) for tau1 > tau2 (American only)",
    "B5.american_ge_european": "Eqs. 5, 18: F >= f, G >= g",
    "B6.call_monotone": "Eq. 6: call value non-increasing in K (dF/dK <= 0)",
    "B6.put_monotone": "Section 4: put value non-decreasing in K (dG/dK >= 0)",
    "B7.call_upper": "Eq. 7 with carry (ERRATA ME-15): f <= S c (European; limited liability)",
    "B8.european_exact": ("Theorem 2 via the exercise router: F = f where the route is "
                          "EUROPEAN_EXACT"),
    "B9.long_maturity": ("Theorem 3 (gate q = 0, r > 0; ERRATA ME-17): S - K P(tau) <= f(S, tau) "
                         "<= S at long tau (F(S, inf) = S)"),
    "B10.call_convex": ("Theorem 4: call convex in K (lambda-form on divided-difference slopes; "
                        "ERRATA ME-11)"),
    "B10.put_convex": "Theorem 4 (puts): put convex in K (divided-difference slopes; ERRATA ME-11)",
    "B11.call_slope": ("Theorem 5: dF/dK >= -P(tau) (European); >= -max_t P(0, t), t <= tau "
                       "(American weak form; -1 at non-negative rates)"),
    "B11.put_slope": ("Theorem 5 (puts): dG/dK <= P(tau) (European); <= max_t P(0, t), t <= tau "
                      "(American weak form; 1 at non-negative rates)"),
    "B12.homogeneity": "Theorem 6 (ERRATA ME-10): F(kS, kK; every currency input x k) = k F(S, K)",
    "B12p.homogeneity_pricing": ("Theorem 9 (D.I.S.P.; opt-in): F(kS, kK) = k F(S, K) as a pricing "
                                 "restriction"),
    "B13.convex_in_S": "Theorem 10 (D.I.S.P.; opt-in): F convex in S",
    "B15.portfolio": ("Theorem 7: F(sum w_i S_i; E) <= sum w_i F(S_i; E_i) for w_i >= 0 and "
                      "E >= sum w_i E_i (calls)"),
    "B16.parity": ("Theorem 12 with carry (ERRATA ME-15): European put-call parity "
                   "f - g = S c - K P"),
    "B16.american_bracket": ("Eqs. 19-20, dividend-adjusted (ERRATA ME-09, ME-14): "
                             "F - S + K P <= G <= F - S c + K (= F - S + K + PV(D))"),
    "B17.put_upper": "Corollary 1: g <= K P(tau) (European; limited liability)",
    "B17.put_long_maturity": ("Corollary 2 (r > 0): the perpetual European put is worth 0: "
                              "g(tau_long) <= K P(tau_long)"),
    "B18.american_put_premium": ("Theorem 13 ([H], WARNING only): G > g for in-the-money puts "
                                 "when r > 0"),
    "B20.rate_monotone": ("Theorem 14: call value non-increasing in P(tau), i.e. non-decreasing "
                          "in r"),
    "B21.vega_nonneg": "Theorem 15: value non-decreasing in volatility (vega >= 0)",
    "MS28.american_upper": ("ERRATA MS-28: F <= S max_t c(t), G <= K max_t P(t), t in [0, tau] "
                            "(American)"),
})

#: ids a chain of marks can evaluate (check_chain, check_snapshot), in CHECK_IDS order
_CHAIN_IDS: tuple[str, ...] = (
    "B1.nonneg", "B2.american_intrinsic", "B3.call_lower", "B3.put_lower", "B4.maturity",
    "B5.american_ge_european", "B6.call_monotone", "B6.put_monotone", "B7.call_upper",
    "B8.european_exact", "B10.call_convex", "B10.put_convex", "B11.call_slope", "B11.put_slope",
    "B16.parity", "B16.american_bracket", "B17.put_upper", "B18.american_put_premium",
    "MS28.american_upper")
#: ids that need pricer evaluations at scaled or bumped inputs (check_model only)
_MODEL_IDS: tuple[str, ...] = (
    "B9.long_maturity", "B12.homogeneity", "B12p.homogeneity_pricing", "B13.convex_in_S",
    "B17.put_long_maturity", "B20.rate_monotone", "B21.vega_nonneg")
_EUROPEAN_ONLY = ("B3.call_lower", "B3.put_lower", "B7.call_upper", "B17.put_upper", "B16.parity")
_AMERICAN_ONLY = ("B2.american_intrinsic", "B4.maturity", "B5.american_ge_european",
                  "B16.american_bracket", "MS28.american_upper", "B18.american_put_premium",
                  "B8.european_exact")
_LIMITED_LIABILITY = ("B7.call_upper", "B17.put_upper", "MS28.american_upper",
                      "B16.american_bracket")
_MC_SMOKE = "mc_bump_paired_se_unavailable (smoke only)"
_BRACKET_GATE = ("negative_rate_or_carry (the bracket's cash-and-stock replication needs "
                 "non-negative forward rates and carry)")
_B8_NO_EXACT = ("no_european_exact_route (dlab.models.exercise.route cannot rule out early "
                "exercise at any compared (expiry, strike): Theorem 2 / ME-26 / Eq. 12)")
_B8_LOGNORMAL = ("lognormal_only (the router's gates need K > 0, and its negative-rate gates use "
                 "lognormal put-call symmetry)")
_B8_CARRY = ("carry_factors_only (the router needs a yield q or a DividendSchedule: carry factors "
             "per expiry do not determine the payout path)")
_B18_GATE = ("gate_r_positive_itm (Theorem 13: r > 0, non-negative forward rates, a put in the "
             "money relative to the short-maturity exercise boundary K min(1, r/q), and no "
             "ex-date at expiry)")
#: an ex-date within this many years of an expiry counts as AT expiry (B18 gate)
_EX_AT_EXPIRY_TOL = 1e-12

_UNITS: Mapping[str, str] = MappingProxyType({
    "magnitude": "size of the violation (>= 0) in the finding's unit; for B18 the observed "
                 "American put premium G - g (<= tol_used)",
    "tol_used": "max(floor, band) in the finding's unit: floor = rel_floor * scale * "
                "max(1, sum|w|/2) (currency) or rel_floor * scale * sum|w|/2 (slope, "
                "slope_change); band = spread_k sum|w_k| hs_k + engine_rel_error * scale * "
                "sum|w_k| + z sum|w_k| SE_k",
    "currency": "price units per unit of underlying (option premium per share)",
    "slope": "dimensionless: divided difference dV/dK (currency per unit of strike)",
    "slope_change": "dimensionless: difference of consecutive divided-difference slopes",
    "z_used": "Bonferroni normal quantile Phi^-1(1 - mc_alpha/(2m)), m = comparisons with a "
              "Monte Carlo leg; None without Monte Carlo legs",
    "expiry_index": "index into the caller's taus (check_chain), snapshot.expiries "
                    "(check_snapshot), grid['tau'] (check_model; grid['tau_long'] for B9 and "
                    "B17.put_long_maturity), 0 (check_portfolio)",
    "strike_indices": "indices into the caller's strike array of the expiry (check_chain), the "
                      "expiry's sorted unique strikes (check_snapshot), grid['moneyness'] "
                      "(check_model) or the components (check_portfolio); B4 gives (index of "
                      "the strike in the shorter expiry's strike array, index of the same "
                      "strike in the longer expiry's strike array): its expiry_index is the "
                      "longer expiry, and the detail names both expiry indices",
    "scale": "currency: S (lognormal) or max(|S|, max |K|) (normal family) - the floor's scale",
    "n_warnings": "count of findings with severity WARNING (dimensionless integer)",
    "n_errors": "count of findings with severity ERROR (dimensionless integer)",
})


# --------------------------------------------------------------------------------------------- #
# small validators and kernels
# --------------------------------------------------------------------------------------------- #
def _real(x: Any, name: str) -> float:
    """A finite real scalar (bool, None, str, arrays, NaN and inf raise ValueError naming it)."""
    if (isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, (str, bytes))
            or np.ndim(x) != 0):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite real number, got {x!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


def _bonferroni_z(m: int, alpha: float) -> float:
    """Two-sided Bonferroni quantile over m comparisons: Phi^-1(1 - alpha/(2m)) (ERRATA ME-21)."""
    return float(-ndtri(alpha / (2.0 * m)))


def _floor_tol(unit: str, wsum: Any, scale: Any, rel: float) -> np.ndarray:
    """Model / market floor in the check's unit: rel * scale * max(1, sum|w|/2) for a currency
    comparison (one or two price legs: rel * scale, as exposure.quality.parity_quality); rel *
    scale * sum|w|/2 for slope and slope_change comparisons (the currency floor / dK)."""
    w = np.asarray(wsum, dtype=float)
    factor = np.maximum(1.0, 0.5 * w) if unit == "currency" else 0.5 * w
    return rel * np.asarray(scale, dtype=float) * factor


def _slopes(K: np.ndarray, V: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dK = np.diff(K, axis=-1)
    return np.diff(V, axis=-1) / dK, dK


def _ladder_excess(K: Any, V: Any, *, right: str,
                   bound: Any) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Vectorized strike-ladder kernels (B6, B11, B10) on (..., n) arrays sorted in K.

    Returns {"monotone": (excess, wsum), "slope": (excess, wsum), "convex": (excess, wsum)}
    ("convex" only for n >= 3); excess > 0 is a violation (slope / slope_change units) and wsum =
    sum |w_k| of the price weights. ``bound`` is P(tau) (European) or 1 (American weak form).
    """
    s, dK = _slopes(np.asarray(K, dtype=float), np.asarray(V, dtype=float))
    b = np.asarray(bound, dtype=float)
    w_s = 2.0 / dK
    if right == "call":
        out = {"monotone": (s, w_s), "slope": (-b - s, w_s)}
    else:
        out = {"monotone": (-s, w_s), "slope": (s - b, w_s)}
    if s.shape[-1] >= 2:
        out["convex"] = (-np.diff(s, axis=-1), 2.0 / dK[..., :-1] + 2.0 / dK[..., 1:])
    return out


def _homogeneity_excess(V: Any, V_k: Any, k: Any) -> tuple[np.ndarray, np.ndarray]:
    """B12 kernel: |F(kS, kK)/k - F(S, K)| (currency at the base scale), wsum = 1 + 1/k."""
    kk = np.asarray(k, dtype=float)
    return np.abs(np.asarray(V_k, dtype=float) / kk - np.asarray(V, dtype=float)), 1.0 + 1.0 / kk


def _increase_excess(V_lo: Any, V_hi: Any) -> tuple[np.ndarray, float]:
    """B20 / B21 kernel: the value must not fall when the input rises: excess V_lo - V_hi."""
    return np.asarray(V_lo, dtype=float) - np.asarray(V_hi, dtype=float), 2.0


def _freeze(x: Any) -> Any:
    """Deep read-only, JSON-like copy: mappings -> MappingProxyType (str keys), sequences and
    arrays -> tuples, numpy scalars -> Python, non-finite floats -> None (strict JSON)."""
    if isinstance(x, Mapping):
        out = {}
        for k, v in x.items():
            if not isinstance(k, str):
                raise ValueError(f"diagnostics keys must be str, got {k!r}")
            out[k] = _freeze(v)
        return MappingProxyType(out)
    if isinstance(x, np.ndarray):
        x = x.tolist()
    if isinstance(x, (list, tuple)):
        if x and all(type(v) is float for v in x):          # fast path: a list of floats
            return tuple(v if math.isfinite(v) else None for v in x)
        return tuple(_freeze(v) for v in x)
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if x is None or isinstance(x, str):
        return x
    raise ValueError(f"diagnostics values must be JSON-like (mapping, sequence, number, str, "
                     f"bool, None), got {type(x).__name__}")


def _thaw(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {k: _thaw(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return [_thaw(v) for v in x]
    return x


# --------------------------------------------------------------------------------------------- #
# public types
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class TolerancePolicy:
    """Tolerance and severity policy of the bounds battery (contract §8.1; [H] severity rule).

    tol = max(floor, band) in the check's own unit. floor = rel_floor * scale (scale-invariant;
    ``model_rel_floor`` in mode "model", ``market_rel_floor`` in mode "market", the
    ``parity_quality`` convention); band = ``spread_k`` sum |w_k| hs_k (half-spreads, when bid / ask
    are supplied) + ``engine_rel_error`` * scale * sum |w_k| (a deterministic engine error budget
    per price, set per engine by the caller) + z sum |w_k| SE_k (Monte Carlo legs; z the Bonferroni
    quantile at ``mc_alpha`` over the m comparisons with a Monte Carlo leg). Severity: pass if
    magnitude <= tol, WARNING if <= ``warn_factor`` * tol, ERROR otherwise.
    """

    mode: str = "model"
    model_rel_floor: float = 1e-10
    market_rel_floor: float = 1e-6
    spread_k: float = 1.0
    engine_rel_error: float = 0.0
    mc_alpha: float = 0.01
    warn_factor: float = 10.0

    def __post_init__(self) -> None:
        if not (isinstance(self.mode, str) and self.mode in POLICY_MODES):
            raise ValueError(f"mode must be one of {POLICY_MODES}, got {self.mode!r}")
        for name in ("model_rel_floor", "market_rel_floor", "spread_k", "engine_rel_error"):
            v = _real(getattr(self, name), name)
            if v < 0.0:
                raise ValueError(f"{name} must be >= 0, got {v!r}")
            object.__setattr__(self, name, v)
        a = _real(self.mc_alpha, "mc_alpha")
        if not 0.0 < a < 1.0:
            raise ValueError(f"mc_alpha must be in (0, 1), got {a!r}")
        w = _real(self.warn_factor, "warn_factor")
        if w < 1.0:
            raise ValueError(f"warn_factor must be >= 1, got {w!r}")
        object.__setattr__(self, "mc_alpha", a)
        object.__setattr__(self, "warn_factor", w)

    @property
    def rel_floor(self) -> float:
        """The relative floor of the active mode."""
        return self.model_rel_floor if self.mode == "model" else self.market_rel_floor

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


def _index(x: Any, name: str) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or int(x) < 0:
        raise ValueError(f"{name} must be an int >= 0, got {x!r}")
    return int(x)


@dataclass(frozen=True, kw_only=True)
class Finding:
    """One violated (or, for B18, suspect) comparison. ``magnitude`` >= 0 and ``tol_used`` are in
    ``unit`` ("currency" | "slope" | "slope_change"); see ``BoundsReport.units`` for the index
    conventions."""

    check_id: str
    reference: str
    expiry_index: int
    strike_indices: tuple[int, ...]
    magnitude: float
    unit: str
    tol_used: float
    severity: str
    style: str
    detail: str

    def __post_init__(self) -> None:
        if not (isinstance(self.check_id, str) and self.check_id in CHECK_IDS):
            raise ValueError(f"check_id must be one of CHECK_IDS, got {self.check_id!r}")
        if not isinstance(self.reference, str):
            raise ValueError(f"reference must be a str, got {self.reference!r}")
        object.__setattr__(self, "expiry_index", _index(self.expiry_index, "expiry_index"))
        try:
            si = tuple(self.strike_indices)
        except TypeError:
            raise ValueError(f"strike_indices must be a tuple of ints >= 0, got "
                             f"{self.strike_indices!r}") from None
        object.__setattr__(self, "strike_indices",
                           tuple(_index(i, "strike_indices") for i in si))
        for name in ("magnitude", "tol_used"):
            v = _real(getattr(self, name), name)
            if v < 0.0:
                raise ValueError(f"{name} must be >= 0, got {v!r}")
            object.__setattr__(self, name, v)
        if self.unit not in FINDING_UNITS:
            raise ValueError(f"unit must be one of {FINDING_UNITS}, got {self.unit!r}")
        if self.severity not in SEVERITIES:
            raise ValueError(f"severity must be one of {SEVERITIES}, got {self.severity!r}")
        if self.style not in _STYLES:
            raise ValueError(f"style must be one of {_STYLES}, got {self.style!r}")
        if not isinstance(self.detail, str):
            raise ValueError(f"detail must be a str, got {self.detail!r}")

    def to_dict(self) -> dict[str, Any]:
        d = {f.name: getattr(self, f.name) for f in fields(self)}
        d["strike_indices"] = list(self.strike_indices)
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Finding":
        kw = dict(d)
        kw["strike_indices"] = tuple(kw.get("strike_indices", ()))
        return cls(**kw)


@dataclass(frozen=True, kw_only=True, eq=False)
class BoundsReport:
    """Result of the bounds battery (contract §8.1; SPEC_MERTON_1973 §1.4, §5).

    ``findings`` (violations, most in caller order), ``checks_run`` (ids with at least one
    evaluated comparison, CHECK_IDS order), ``checks_skipped`` ((id, reason) for every id of the
    function's check set that ran nowhere), ``n_warnings`` / ``n_errors``, ``passed`` (no
    findings), the ``policy`` used, ``model_family``, ``style``, ``measure`` (the input marks'
    label, passed through: the checker produces no prices), ``z_used`` (Bonferroni z, None without
    Monte Carlo legs), ``units`` and read-only JSON-like ``diagnostics`` (counts per check,
    partial skips, the floor and scale, and per-function extras). ``to_dict`` / ``from_dict`` /
    ``to_json`` round-trip every field (non-finite diagnostic floats are stored as None).
    """

    findings: tuple[Finding, ...]
    checks_run: tuple[str, ...]
    checks_skipped: tuple[tuple[str, str], ...]
    n_warnings: int
    n_errors: int
    passed: bool
    policy: TolerancePolicy
    model_family: str
    style: str
    measure: str
    z_used: float | None
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        findings = tuple(self.findings)
        if not all(isinstance(f, Finding) for f in findings):
            raise ValueError("findings must be a sequence of Finding")
        run = tuple(self.checks_run)
        for cid in run:
            if cid not in CHECK_IDS:
                raise ValueError(f"checks_run holds an unknown check id {cid!r}")
        skipped = []
        for item in self.checks_skipped:
            cid, reason = tuple(item)
            if cid not in CHECK_IDS or not isinstance(reason, str):
                raise ValueError(f"checks_skipped entries must be (check_id, reason), got {item!r}")
            skipped.append((cid, reason))
        n_w = sum(f.severity == "WARNING" for f in findings)
        n_e = len(findings) - n_w
        for name, want in (("n_warnings", n_w), ("n_errors", n_e)):
            got = getattr(self, name)
            if isinstance(got, (bool, np.bool_)) or not isinstance(got, (int, np.integer)) \
                    or int(got) != want:
                raise ValueError(f"{name} ({got!r}) does not match the findings ({want})")
            object.__setattr__(self, name, int(got))
        if not isinstance(self.passed, (bool, np.bool_)) or bool(self.passed) != (not findings):
            raise ValueError(f"passed ({self.passed!r}) must be True exactly when there are no "
                             "findings")
        if not isinstance(self.policy, TolerancePolicy):
            raise ValueError(f"policy must be a TolerancePolicy, got {type(self.policy).__name__}")
        if self.model_family not in MODEL_FAMILIES:
            raise ValueError(f"model_family must be one of {MODEL_FAMILIES}, got "
                             f"{self.model_family!r}")
        if self.style not in _STYLES:
            raise ValueError(f"style must be one of {_STYLES}, got {self.style!r}")
        z = self.z_used
        if z is not None:
            z = _real(z, "z_used")
            if z <= 0.0:
                raise ValueError(f"z_used must be > 0 or None, got {z!r}")
        if not isinstance(self.units, Mapping) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in self.units.items()):
            raise ValueError("units must be a mapping of str -> str")
        if not isinstance(self.diagnostics, Mapping):
            raise ValueError("diagnostics must be a mapping")
        object.__setattr__(self, "findings", findings)
        object.__setattr__(self, "checks_run", run)
        object.__setattr__(self, "checks_skipped", tuple(skipped))
        object.__setattr__(self, "passed", bool(self.passed))
        object.__setattr__(self, "measure", validate_measure(self.measure))
        object.__setattr__(self, "z_used", z)
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(self.diagnostics))

    def to_dict(self) -> dict[str, Any]:
        """Plain dict / list / scalar form (JSON-ready)."""
        return {
            "findings": [f.to_dict() for f in self.findings],
            "checks_run": list(self.checks_run),
            "checks_skipped": [list(x) for x in self.checks_skipped],
            "n_warnings": self.n_warnings, "n_errors": self.n_errors, "passed": self.passed,
            "policy": self.policy.to_dict(), "model_family": self.model_family,
            "style": self.style, "measure": self.measure, "z_used": self.z_used,
            "units": dict(self.units), "diagnostics": _thaw(self.diagnostics),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "BoundsReport":
        """Inverse of ``to_dict`` (also accepts the parsed ``to_json`` output); validates."""
        return cls(
            findings=tuple(Finding.from_dict(f) for f in d["findings"]),
            checks_run=tuple(d["checks_run"]),
            checks_skipped=tuple(tuple(x) for x in d["checks_skipped"]),
            n_warnings=d["n_warnings"], n_errors=d["n_errors"], passed=d["passed"],
            policy=TolerancePolicy(**dict(d["policy"])), model_family=d["model_family"],
            style=d["style"], measure=d["measure"], z_used=d["z_used"], units=d["units"],
            diagnostics=d["diagnostics"])

    def to_json(self, **kwargs: Any) -> str:
        """Strict JSON (``allow_nan=False``); keyword arguments go to ``json.dumps``."""
        kwargs.setdefault("allow_nan", False)
        return json.dumps(self.to_dict(), **kwargs)


# --------------------------------------------------------------------------------------------- #
# comparison collector: every check adds linear comparisons sum_k w_k V_k against a bound
# --------------------------------------------------------------------------------------------- #
class _Collector:
    """Accumulates comparisons, then applies the policy once (the Bonferroni m is the number of
    comparisons with a Monte Carlo leg over the whole report)."""

    def __init__(self, policy: TolerancePolicy, style: str) -> None:
        self.policy = policy
        self.style = style
        self.batches: list[dict[str, Any]] = []
        self.n_eval: dict[str, int] = {}
        self.n_nonfinite: dict[str, int] = {}
        self.skips: dict[str, str] = {}
        self.partial: list[dict[str, Any]] = []

    def skip(self, cid: str, reason: str) -> None:
        self.skips.setdefault(cid, reason)

    def skip_expiry(self, cid: str, expiry: int, reason: str, whole_reason: str) -> None:
        self.partial.append({"check_id": cid, "expiry_index": int(expiry), "reason": reason})
        self.skips.setdefault(cid, whole_reason)

    @staticmethod
    def _n(x: Any, n: int) -> np.ndarray:
        a = np.asarray(x, dtype=float)
        if a.ndim == 0 or a.size == 1:
            return np.full(n, float(a.reshape(())) if a.ndim == 0 else float(a.reshape(-1)[0]))
        return a.reshape(-1)

    def add(self, cid: str, excess: Any, *, unit: str, wsum: Any, scale: float, legs: np.ndarray,
            expiry: Any, spread: Any = 0.0, se: Any = 0.0, ctx: Mapping[str, Any] | None = None,
            template: str = "", prefix: str = "", kind: str = "bound") -> None:
        """Record n comparisons: ``excess`` (> 0 violates; for kind "premium" the premium itself),
        sum |w_k| (``wsum``), half-spread and SE bands (sum |w_k| hs_k, sum |w_k| SE_k), the
        floor ``scale``, ``legs`` (n, L) strike indices, ``expiry`` index(es) and the detail
        context. Non-finite comparisons are counted, never evaluated."""
        exc = np.asarray(excess, dtype=float).reshape(-1)
        n = exc.size
        self.n_eval.setdefault(cid, 0)
        if n == 0:
            return
        w, sp, sd = self._n(wsum, n), self._n(spread, n), self._n(se, n)
        ok = np.isfinite(exc + w + sp + sd)
        n_ok = int(np.count_nonzero(ok))
        self.n_eval[cid] += n_ok
        if n_ok < n:
            self.n_nonfinite[cid] = self.n_nonfinite.get(cid, 0) + (n - n_ok)
            if n_ok == 0:
                return
            sel = np.flatnonzero(ok)
            exc, w, sp, sd = exc[sel], w[sel], sp[sel], sd[sel]
        else:
            sel = None
        self.batches.append({
            "cid": cid, "exc": exc, "unit": unit, "wsum": w, "spread": sp, "se": sd,
            "scale": float(scale), "sel": sel, "legs": legs, "expiry": expiry, "ctx": ctx or {},
            "template": template, "prefix": prefix, "kind": kind})

    @staticmethod
    def _row(x: Any, i: int) -> Any:
        """Row i of a per-comparison value (arrays of length n, or a scalar for every row)."""
        if np.ndim(x) == 0:
            return x.item() if hasattr(x, "item") else x
        a = np.asarray(x)
        if a.ndim == 2 and a.shape[0] == 1:
            return a[0]
        v = a.reshape(-1)[i] if a.ndim < 2 else a[i]
        return v.item() if hasattr(v, "item") and np.ndim(v) == 0 else v

    def report(self, *, universe: tuple[str, ...], model_family: str, measure: str,
               diagnostics: Mapping[str, Any]) -> BoundsReport:
        pol = self.policy
        rel = pol.rel_floor
        m = int(sum(np.count_nonzero(b["se"] > 0.0) for b in self.batches))
        z = _bonferroni_z(m, pol.mc_alpha) if m > 0 else None
        findings: list[Finding] = []
        for b in self.batches:
            floor = _floor_tol(b["unit"], b["wsum"], b["scale"], rel)
            band = (pol.spread_k * b["spread"] + pol.engine_rel_error * b["scale"] * b["wsum"]
                    + (z * b["se"] if z is not None else 0.0))
            tol = np.maximum(floor, band)
            if b["kind"] == "premium":
                mag = np.maximum(b["exc"], 0.0)
                flag = b["exc"] <= tol
            else:
                mag = np.maximum(b["exc"], 0.0)
                flag = mag > tol
            for i in np.flatnonzero(flag):
                warn = b["kind"] == "premium" or mag[i] <= pol.warn_factor * tol[i]
                o = int(i) if b["sel"] is None else int(b["sel"][i])      # original row
                vals = {k: self._row(v, o) for k, v in b["ctx"].items()}
                detail = b["prefix"] + (b["template"].format(**vals) if b["template"] else "")
                legs = np.atleast_1d(self._row(b["legs"], o))
                findings.append(Finding(
                    check_id=b["cid"], reference=CHECK_IDS[b["cid"]],
                    expiry_index=int(self._row(b["expiry"], o)),
                    strike_indices=tuple(int(j) for j in legs),
                    magnitude=float(mag[i]), unit=b["unit"], tol_used=float(tol[i]),
                    severity="WARNING" if warn else "ERROR", style=self.style, detail=detail))
        run = tuple(c for c in CHECK_IDS if self.n_eval.get(c, 0) > 0)
        skipped = []
        for c in CHECK_IDS:
            if c not in universe or c in run:
                continue
            if c in self.n_eval:                      # attempted, nothing finite
                skipped.append((c, "no_finite_marks"))
            else:
                skipped.append((c, self.skips.get(c, "not_applicable")))
        diag = dict(diagnostics)
        diag.update({
            "n_comparisons": {c: self.n_eval[c] for c in CHECK_IDS if c in self.n_eval},
            "n_nonfinite_comparisons": dict(self.n_nonfinite),
            "n_mc_comparisons": m,
            "partial_skips": list(self.partial),
            "rel_floor": rel,
        })
        n_w = sum(f.severity == "WARNING" for f in findings)
        return BoundsReport(
            findings=tuple(findings), checks_run=run, checks_skipped=tuple(skipped),
            n_warnings=n_w, n_errors=len(findings) - n_w, passed=not findings, policy=pol,
            model_family=model_family, style=self.style, measure=measure, z_used=z,
            units=_UNITS, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# chain inputs
# --------------------------------------------------------------------------------------------- #
class _Chain:
    """Normalized chain: per-expiry arrays in the caller's order (lists of length m)."""

    __slots__ = ("S", "scale", "taus", "Ks", "C", "P", "hsC", "hsP", "seC", "seP", "eC", "eP",
                 "DF", "c", "r_eff", "fwd_ok", "carry_ok", "Pmax", "cmax", "style", "family",
                 "expiry_ids", "prefix", "n_nonfinite_marks", "n_crossed", "n_spread_na",
                 "route_kw", "route_skip", "q_b18", "ex_at_expiry")


def _route_inputs(t: np.ndarray, DF: np.ndarray, disc_kind: str, disc_obj: Any,
                  carry_kind: str, carry_obj: Any,
                  dividends: Any) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Keyword arguments of ``dlab.models.exercise.route`` per expiry (B8): exactly what the chain
    states about rates and payouts on [0, tau]. Per-expiry discount factors become the log-linear
    DiscountCurve through them (the gates' assumption between expiries; its NegativeForwardWarning
    is not the caller's concern here). Carry factors given as ``carry=`` give (None, reason)."""
    if carry_kind == "carry":
        return None, _B8_CARRY
    pay: dict[str, Any] = {"q": float(carry_obj) if carry_kind == "q" else 0.0}
    if carry_kind == "dividends":
        pay["dividends"] = dividends
    if disc_kind == "flat":
        rates: dict[str, Any] = {"r": float(disc_obj)}
    elif disc_kind == "curve":
        rates = {"curve": disc_obj}
    else:
        o = np.argsort(t, kind="stable")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NegativeForwardWarning)
            rates = {"curve": DiscountCurve.from_discount_factors(t[o], DF[o])}
    return [{**rates, **pay} for _ in range(t.size)], None


def _b18_carry(t: np.ndarray, c: np.ndarray, carry_kind: str, carry_obj: Any,
               dividends: Any) -> tuple[np.ndarray, np.ndarray]:
    """B18 inputs per expiry: the flat-equivalent yield q of the boundary limit K min(1, r/q) (0
    for discrete dividends: none is paid after the last ex-date) and whether an ex-date with a
    positive amount falls at expiry."""
    at_exp = np.zeros(t.shape, dtype=bool)
    if carry_kind == "q":
        return np.full(t.shape, float(carry_obj)), at_exp
    if carry_kind == "carry":
        return -np.log(c) / t, at_exp
    if carry_kind == "dividends":
        tex = np.asarray(dividends.times, dtype=float)[np.asarray(dividends.amounts) > 0.0]
        at_exp = np.array([bool(np.any(np.abs(tex - te) <= _EX_AT_EXPIRY_TOL * max(1.0, te)))
                           for te in t], dtype=bool)
    return np.zeros(t.shape), at_exp


def _policy(policy: Any) -> TolerancePolicy:
    if not isinstance(policy, TolerancePolicy):
        raise ValueError(f"policy must be a TolerancePolicy, got {type(policy).__name__}")
    return policy


def _family(model_family: Any) -> str:
    if not (isinstance(model_family, str) and model_family in MODEL_FAMILIES):
        raise ValueError(f"model_family must be one of {MODEL_FAMILIES}, got {model_family!r}")
    return model_family


def _spot(S: Any, family: str) -> float:
    s = _real(S, "S")
    if family == "lognormal" and not s > 0.0:
        raise ValueError(f"S must be > 0 in the lognormal family (model_family='normal' allows "
                         f"S <= 0), got {S!r}")
    return s


def _taus(taus: Any) -> np.ndarray:
    t = np.atleast_1d(as_float_array(taus, "taus"))
    if t.ndim != 1 or t.size == 0:
        raise ValueError(f"taus must be a positive number or a non-empty 1-D array, got shape "
                         f"{np.shape(taus)}")
    if not np.all(np.isfinite(t)) or np.any(t <= 0.0):
        raise ValueError("taus must be finite and > 0 (years to expiry)")
    if np.unique(t).size != t.size:
        raise ValueError("taus must be distinct (one entry per expiry)")
    return t


def _seq(x: Any, name: str, m: int, single: bool) -> list[Any]:
    if single:
        return [x]
    if x is None or isinstance(x, (str, bytes)) or not hasattr(x, "__len__") or len(x) != m:
        raise ValueError(f"{name} must be a sequence with one 1-D array per expiry ({m} "
                         f"expiries, aligned with taus)")
    return list(x)


def _strikes(strikes: Any, m: int, single: bool, family: str) -> list[np.ndarray]:
    out = []
    for e, k in enumerate(_seq(strikes, "strikes", m, single)):
        a = as_float_array(k, "strikes")
        if a.ndim != 1 or a.size == 0:
            raise ValueError(f"strikes[{e}] must be a non-empty 1-D array, got shape {a.shape}")
        if not np.all(np.isfinite(a)):
            raise ValueError(f"strikes[{e}] must be finite")
        if family == "lognormal" and np.any(a <= 0.0):
            raise ValueError(f"strikes[{e}] must be > 0 in the lognormal family "
                             "(model_family='normal' allows K <= 0)")
        s = np.sort(a)
        d = s[1:][np.diff(s) == 0.0]
        if d.size:
            raise ValueError(f"strikes[{e}] has duplicate strikes {np.unique(d).tolist()}: "
                             "aggregate or drop duplicate quotes first")
        out.append(a)
    return out


def _marks(x: Any, name: str, Ks: list[np.ndarray], single: bool, *,
           nonneg: bool = False) -> list[np.ndarray] | None:
    if x is None:
        return None
    out = []
    for e, (v, k) in enumerate(zip(_seq(x, name, len(Ks), single), Ks)):
        a = as_float_array(v, name)
        if a.shape != k.shape:
            raise ValueError(f"{name}[{e}] must be 1-D of length {k.size} (aligned with "
                             f"strikes[{e}]), got shape {a.shape}")
        if np.any(np.isinf(a)):
            raise ValueError(f"{name}[{e}] contains +/-inf (NaN marks a missing value)")
        if nonneg and np.any(a < 0.0):
            raise ValueError(f"{name}[{e}] must be >= 0 (NaN marks a missing value)")
        out.append(a.copy())
    return out


def _resolve_discount(discount: Any, r: Any, t: np.ndarray) -> tuple[np.ndarray, str, Any]:
    if (discount is None) == (r is None):
        raise ValueError("give exactly one of discount (a DiscountCurve, or an array of discount "
                         "factors, one per expiry) and r (a flat continuously compounded rate); "
                         f"got {'neither' if discount is None else 'both'}")
    if r is not None:
        rr = _real(r, "r")
        return np.exp(-rr * t), "flat", rr
    if isinstance(discount, DiscountCurve):
        return np.asarray(discount.df(t), dtype=float).reshape(t.shape), "curve", discount
    if np.ndim(discount) == 0:
        raise ValueError(f"discount must be a DiscountCurve or an array of discount factors (one "
                         f"per expiry); a scalar ({discount!r}) is ambiguous (a discount factor "
                         "or a rate?): pass a one-element array, or r= for a flat rate")
    a = as_float_array(discount, "discount")
    if a.shape != t.shape:
        raise ValueError(f"discount must have one discount factor per expiry ({t.size}), got "
                         f"shape {a.shape}")
    if not np.all(np.isfinite(a)) or np.any(a <= 0.0):
        raise ValueError("discount factors must be finite and > 0")
    return a.copy(), "array", None


def _resolve_carry(carry: Any, q: Any, dividends: Any, S: float, t: np.ndarray, disc_kind: str,
                   disc_obj: Any) -> tuple[np.ndarray, str, Any]:
    given = [n for n, v in (("carry", carry), ("q", q), ("dividends", dividends)) if v is not None]
    if len(given) > 1:
        raise ValueError(f"give at most one of carry, q and dividends, got {given}")
    if not given:
        return np.ones_like(t), "none", None
    if carry is not None:
        if np.ndim(carry) == 0:
            raise ValueError("carry must be an array of carry factors (one per expiry); use q= for "
                             "a flat continuous yield")
        a = as_float_array(carry, "carry")
        if a.shape != t.shape or not np.all(np.isfinite(a)) or np.any(a <= 0.0):
            raise ValueError(f"carry must hold one finite carry factor > 0 per expiry ({t.size})")
        return a.copy(), "carry", None
    if q is not None:
        qq = _real(q, "q")
        return np.exp(-qq * t), "q", qq
    if not isinstance(dividends, DividendSchedule):
        raise ValueError(f"dividends must be a DividendSchedule, got {type(dividends).__name__}")
    if disc_kind == "array":
        raise ValueError("dividends need a DiscountCurve or r to discount each dividend to its pay "
                         "time; an array of per-expiry discount factors cannot")
    pv = np.asarray(dividends.pv(t, disc_obj), dtype=float).reshape(t.shape)
    if not S > 0.0 or np.any(pv >= S):
        raise ValueError("dividends: the PV of the dividends must stay below S (escrowed spot > 0)")
    return (S - pv) / S, "dividends", pv


def _running_ok(t: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Known only at the expiries: (x <= 1 and non-increasing over every expiry up to tau),
    max(1, max x over expiries up to tau). An assumption between expiries (documented)."""
    order = np.argsort(t, kind="stable")
    xs = x[order]
    step = np.r_[True, xs[1:] <= xs[:-1]] & (xs <= 1.0)
    ok_s = np.logical_and.accumulate(step)
    mx_s = np.maximum(1.0, np.maximum.accumulate(xs))
    ok, mx = np.empty_like(ok_s), np.empty_like(mx_s)
    ok[order], mx[order] = ok_s, mx_s
    return ok, mx


def _gates(t: np.ndarray, DF: np.ndarray, c: np.ndarray, disc_kind: str, disc_obj: Any,
           carry_kind: str, carry_obj: Any) -> dict[str, np.ndarray]:
    """Per-expiry r_eff and the rate / carry gates: non-negative forward rates on [0, tau]
    (P(t, tau) <= 1 and P(0, t) <= 1 for every t), non-negative carry, and the maxima of P(t)
    and c(t) over [0, tau] for the MS-28 bounds."""
    r_eff = -np.log(DF) / t
    if disc_kind == "flat":
        fwd_ok = np.full(t.shape, disc_obj >= 0.0)
        Pmax = np.maximum(1.0, DF)
    elif disc_kind == "curve":
        segs = disc_obj.negative_forward_segments
        fwd_ok = np.array([not any(a < te for a, _ in segs) for te in t], dtype=bool)
        pill_t, pill_df = np.asarray(disc_obj.times, float), np.asarray(disc_obj.dfs, float)
        Pmax = np.array([max(1.0, float(DF[e]), *(pill_df[pill_t <= te].tolist()))
                         for e, te in enumerate(t)])
    else:
        fwd_ok, Pmax = _running_ok(t, DF)
    if carry_kind in ("none", "dividends"):
        carry_ok, cmax = np.ones(t.shape, dtype=bool), np.ones(t.shape)
    elif carry_kind == "q":
        carry_ok, cmax = np.full(t.shape, carry_obj >= 0.0), np.maximum(1.0, c)
    else:
        carry_ok, cmax = _running_ok(t, c)
    return {"r_eff": r_eff, "fwd_ok": fwd_ok, "carry_ok": carry_ok, "Pmax": Pmax, "cmax": cmax}


def _half_spreads(bid: list[np.ndarray] | None, ask: list[np.ndarray] | None,
                  Ks: list[np.ndarray], counts: dict[str, int]) -> list[np.ndarray]:
    if bid is None:
        return [np.zeros(k.shape) for k in Ks]
    out = []
    for b, a in zip(bid, ask):
        hs = 0.5 * (a - b)
        na = np.isnan(hs)
        crossed = hs < 0.0
        counts["n_spread_na"] += int(np.count_nonzero(na))
        counts["n_crossed"] += int(np.count_nonzero(crossed))
        out.append(np.where(na | crossed, 0.0, hs))
    return out


def _build_chain(S, strikes, taus, calls, puts, *, discount, r, carry, q, dividends, style,
                 family, call_bid, call_ask, put_bid, put_ask, call_stderr, put_stderr,
                 european_calls, european_puts) -> tuple[_Chain, dict[str, Any]]:
    single = np.ndim(taus) == 0
    t = _taus(taus)
    m = t.size
    Ks = _strikes(strikes, m, single, family)
    C = _marks(calls, "calls", Ks, single)
    P = _marks(puts, "puts", Ks, single)
    if C is None and P is None:
        raise ValueError("calls and puts are both None: give at least one ladder of marks")
    for right, V in (("call", C), ("put", P)):
        b, a = (call_bid, call_ask) if right == "call" else (put_bid, put_ask)
        if (b is None) != (a is None):
            raise ValueError(f"{right}_bid and {right}_ask must be given together")
        se = call_stderr if right == "call" else put_stderr
        if V is None and (b is not None or se is not None):
            raise ValueError(f"{right}_bid / {right}_ask / {right}_stderr need {right}s marks")
    eC_in, eP_in = european_calls, european_puts
    if style == "european" and (eC_in is not None or eP_in is not None):
        name = "european_calls" if eC_in is not None else "european_puts"
        raise ValueError(f"{name} is only used with style='american' (B5, B8, B18)")
    if eC_in is not None and C is None:
        raise ValueError("european_calls need calls (American marks) to compare with")
    if eP_in is not None and P is None:
        raise ValueError("european_puts need puts (American marks) to compare with")
    counts = {"n_spread_na": 0, "n_crossed": 0}
    ch = _Chain()
    ch.S = S
    ch.taus = t
    ch.Ks = Ks
    ch.C, ch.P = C, P
    ch.hsC = _half_spreads(_marks(call_bid, "call_bid", Ks, single, nonneg=True),
                           _marks(call_ask, "call_ask", Ks, single, nonneg=True), Ks, counts)
    ch.hsP = _half_spreads(_marks(put_bid, "put_bid", Ks, single, nonneg=True),
                           _marks(put_ask, "put_ask", Ks, single, nonneg=True), Ks, counts)
    seC = _marks(call_stderr, "call_stderr", Ks, single, nonneg=True)
    seP = _marks(put_stderr, "put_stderr", Ks, single, nonneg=True)
    ch.seC = seC if seC is not None else [np.zeros(k.shape) for k in Ks]
    ch.seP = seP if seP is not None else [np.zeros(k.shape) for k in Ks]
    ch.eC = _marks(eC_in, "european_calls", Ks, single)
    ch.eP = _marks(eP_in, "european_puts", Ks, single)
    DF, disc_kind, disc_obj = _resolve_discount(discount, r, t)
    c, carry_kind, carry_obj = _resolve_carry(carry, q, dividends, S, t, disc_kind, disc_obj)
    g = _gates(t, DF, c, disc_kind, disc_obj, carry_kind, carry_obj)
    ch.DF, ch.c = DF, c
    ch.r_eff, ch.fwd_ok, ch.carry_ok, ch.Pmax, ch.cmax = (g["r_eff"], g["fwd_ok"], g["carry_ok"],
                                                          g["Pmax"], g["cmax"])
    ch.route_kw, ch.route_skip = _route_inputs(t, DF, disc_kind, disc_obj, carry_kind, carry_obj,
                                               dividends)
    ch.q_b18, ch.ex_at_expiry = _b18_carry(t, c, carry_kind, carry_obj, dividends)
    ch.style, ch.family = style, family
    ch.scale = S if family == "lognormal" else max(abs(S), max(float(np.max(np.abs(k)))
                                                               for k in Ks))
    if not ch.scale > 0.0:
        raise ValueError("S and the strikes are all 0: no scale for the tolerance floor")
    ch.expiry_ids = list(range(m))
    ch.prefix = ""
    ch.n_nonfinite_marks = sum(int(np.count_nonzero(~np.isfinite(v)))
                               for arr in (C, P, ch.eC, ch.eP) if arr is not None for v in arr)
    ch.n_crossed, ch.n_spread_na = counts["n_crossed"], counts["n_spread_na"]
    info = {"discount_source": disc_kind, "carry_source": carry_kind,
            "discount_factors": DF, "carry_factors": c,
            "dividend_pv": carry_obj if carry_kind == "dividends" else None}
    return ch, info


# --------------------------------------------------------------------------------------------- #
# the chain checks (shared by check_chain, check_snapshot and check_model)
# --------------------------------------------------------------------------------------------- #
def _style_family_skips(col: _Collector, style: str, family: str) -> None:
    for cid in (_EUROPEAN_ONLY if style == "american" else _AMERICAN_ONLY):
        col.skip(cid, "european_only" if style == "american" else "american_only")
    if family == "normal":
        for cid in _LIMITED_LIABILITY:
            col.skip(cid, "limited_liability")


def _run_chain(col: _Collector, ch: _Chain, parity_out: list | None = None,
               router_out: dict | None = None) -> None:
    S, scale, pre = ch.S, ch.scale, ch.prefix
    american = ch.style == "american"
    lognormal = ch.family == "lognormal"
    _style_family_skips(col, ch.style, ch.family)
    if american and ch.eC is None and ch.eP is None:
        for cid in ("B5.american_ge_european", "B18.american_put_premium", "B8.european_exact"):
            col.skip(cid, "no_european_marks")
    if not lognormal:
        col.skip("B8.european_exact", _B8_LOGNORMAL)
    elif ch.route_kw is None:
        col.skip("B8.european_exact", ch.route_skip or _B8_CARRY)
    b8_on = american and lognormal and ch.route_kw is not None
    # B8 compares an American right only with European marks of the same right: track the rights
    # left out for want of marks and the rights routed (review finding R4-05: the skip reason must
    # not blame the router for a right that was never routed)
    b8_some_eu = ch.eC is not None or ch.eP is not None
    b8_missing: set[str] = set()
    b8_routed: set[str] = set()
    routes: dict[tuple[int, str, float | None], Any] = {}

    def _route(e: int, right: str, k: float) -> Any:
        """exercise.route for (expiry, right, strike); strike-free unless a call has dividends
        (Eq. 12 depends on K). Lazy import: dlab.models loads after dlab.diagnostics."""
        kw = ch.route_kw[e]
        key = (e, right, float(k) if (right == "call" and "dividends" in kw) else None)
        if key not in routes:
            from ..models import exercise
            routes[key] = exercise.route(right, float(k), float(ch.taus[e]), **kw)
        return routes[key]

    def _tally(right: str, decisions: list) -> None:
        if router_out is None:
            return
        side = router_out.setdefault(right, {})
        rules = router_out.setdefault("rules", {})
        for d in decisions:
            side[d.route] = side.get(d.route, 0) + 1
            rules[d.rule] = rules.get(d.rule, 0) + 1

    rights = (("call", ch.C, ch.hsC, ch.seC, ch.eC), ("put", ch.P, ch.hsP, ch.seP, ch.eP))
    for right, V in (("call", ch.C), ("put", ch.P)):
        if V is None:
            miss = "missing_calls" if right == "call" else "missing_puts"
            ids = (("B6.call_monotone", "B11.call_slope", "B10.call_convex", "B3.call_lower",
                    "B7.call_upper") if right == "call" else
                   ("B6.put_monotone", "B11.put_slope", "B10.put_convex", "B3.put_lower",
                    "B17.put_upper", "B18.american_put_premium"))
            for cid in ids + ("B16.parity", "B16.american_bracket"):
                col.skip(cid, miss)
    b4: dict[str, list] = {"call": [], "put": []}
    for e in range(ch.taus.size):
        K0 = ch.Ks[e]
        order = np.argsort(K0, kind="stable")
        K = K0[order]
        idx = order
        tau, DF, c = float(ch.taus[e]), float(ch.DF[e]), float(ch.c[e])
        ei = ch.expiry_ids[e]
        SC, KP = S * c, K * DF
        leg1 = idx[:, None]
        srt: dict[str, Any] = {}
        for right, Vs, hss, ses, eVs in rights:
            if Vs is None:
                continue
            srt[right] = (Vs[e][order], hss[e][order], ses[e][order],
                          None if eVs is None else eVs[e][order])
        # ---- B1 (both styles, both families)
        for right, (V, hs, se, _) in srt.items():
            col.add("B1.nonneg", -V, unit="currency", wsum=1.0, scale=scale, legs=leg1,
                    expiry=ei, spread=hs, se=se, ctx={"K": K, "V": V}, prefix=pre,
                    template=f"{right} K={{K:.6g}} tau={tau:.6g}: value {{V:.10g}} < 0")
        # ---- level bounds
        if not american:
            if "call" in srt:
                V, hs, se, _ = srt["call"]
                bound = SC - KP
                col.add("B3.call_lower", bound - V, unit="currency", wsum=1.0, scale=scale,
                        legs=leg1, expiry=ei, spread=hs, se=se, prefix=pre,
                        ctx={"K": K, "V": V, "b": bound},
                        template=(f"call K={{K:.6g}} tau={tau:.6g}: f {{V:.10g}} < S c - K P = "
                                  "{b:.10g}"))
                if lognormal:
                    col.add("B7.call_upper", V - SC, unit="currency", wsum=1.0, scale=scale,
                            legs=leg1, expiry=ei, spread=hs, se=se, prefix=pre,
                            ctx={"K": K, "V": V},
                            template=(f"call K={{K:.6g}} tau={tau:.6g}: f {{V:.10g}} > S c = "
                                      f"{SC:.10g}"))
            if "put" in srt:
                V, hs, se, _ = srt["put"]
                bound = KP - SC
                col.add("B3.put_lower", bound - V, unit="currency", wsum=1.0, scale=scale,
                        legs=leg1, expiry=ei, spread=hs, se=se, prefix=pre,
                        ctx={"K": K, "V": V, "b": bound},
                        template=(f"put K={{K:.6g}} tau={tau:.6g}: g {{V:.10g}} < K P - S c = "
                                  "{b:.10g}"))
                if lognormal:
                    col.add("B17.put_upper", V - KP, unit="currency", wsum=1.0, scale=scale,
                            legs=leg1, expiry=ei, spread=hs, se=se, prefix=pre,
                            ctx={"K": K, "V": V, "b": KP},
                            template=(f"put K={{K:.6g}} tau={tau:.6g}: g {{V:.10g}} > K P = "
                                      "{b:.10g}"))
            if "call" in srt and "put" in srt:
                (Vc, hc, sc_, _), (Vp, hp, sp_, _) = srt["call"], srt["put"]
                resid = Vc - Vp - (SC - KP)
                col.add("B16.parity", np.abs(resid), unit="currency", wsum=2.0, scale=scale,
                        legs=leg1, expiry=ei, spread=hc + hp, se=sc_ + sp_, prefix=pre,
                        ctx={"K": K, "res": resid},
                        template=(f"K={{K:.6g}} tau={tau:.6g}: f - g - (S c - K P) = {{res:.6g}} "
                                  "(European parity, ME-15)"))
                if parity_out is not None:
                    fin = np.isfinite(resid)
                    parity_out.extend(zip([tau] * int(fin.sum()), K[fin].tolist(),
                                          resid[fin].tolist()))
        else:
            for right, (V, hs, se, eV) in srt.items():
                intr = np.maximum(S - K, 0.0) if right == "call" else np.maximum(K - S, 0.0)
                col.add("B2.american_intrinsic", intr - V, unit="currency", wsum=1.0,
                        scale=scale, legs=leg1, expiry=ei, spread=hs, se=se, prefix=pre,
                        ctx={"K": K, "V": V, "b": intr},
                        template=(f"{right} K={{K:.6g}} tau={tau:.6g}: American {{V:.10g}} < "
                                  "intrinsic {b:.10g}"))
                if eV is not None:
                    col.add("B5.american_ge_european", eV - V, unit="currency", wsum=2.0,
                            scale=scale, legs=leg1, expiry=ei, spread=hs, se=se, prefix=pre,
                            ctx={"K": K, "V": V, "b": eV},
                            template=(f"{right} K={{K:.6g}} tau={tau:.6g}: American {{V:.10g}} "
                                      "< European {b:.10g}"))
                if eV is None and b8_on and b8_some_eu:
                    b8_missing.add(right)
                    col.partial.append({"check_id": "B8.european_exact", "expiry_index": int(ei),
                                        "reason": f"no_european_{right}_marks"})
                if eV is not None and b8_on:
                    b8_routed.add(right)
                    dec = [_route(e, right, k) for k in K]
                    _tally(right, dec)
                    exact = np.array([d.route == "EUROPEAN_EXACT" for d in dec], dtype=bool)
                    if exact.any():
                        col.add("B8.european_exact", (V - eV)[exact], unit="currency",
                                wsum=2.0, scale=scale, legs=leg1[exact], expiry=ei,
                                spread=hs[exact], se=se[exact], prefix=pre,
                                ctx={"K": K[exact], "V": V[exact], "b": eV[exact],
                                     "rule": [d.rule for d, x in zip(dec, exact) if x]},
                                template=(f"{right} K={{K:.6g}} tau={tau:.6g}: American "
                                          "{V:.10g} > European {b:.10g} where the router says "
                                          "EUROPEAN_EXACT (rule {rule})"))
                if lognormal:
                    cap = S * float(ch.cmax[e]) if right == "call" else K * float(ch.Pmax[e])
                    col.add("MS28.american_upper", V - cap, unit="currency", wsum=1.0,
                            scale=scale, legs=leg1, expiry=ei, spread=hs, se=se, prefix=pre,
                            ctx={"K": K, "V": V, "b": np.broadcast_to(cap, K.shape)},
                            template=(f"{right} K={{K:.6g}} tau={tau:.6g}: American {{V:.10g}} "
                                      "> MS-28 bound {b:.10g}"))
            if lognormal and "call" in srt and "put" in srt:
                (F, hc, sc_, _), (G, hp, sp_, _) = srt["call"], srt["put"]
                if not (ch.fwd_ok[e] and ch.carry_ok[e]):
                    col.skip_expiry("B16.american_bracket", ei, "negative_rate_or_carry",
                                    _BRACKET_GATE)
                else:
                    lo = F - S + KP
                    up = F - SC + K
                    for side, exc, b in (("lower", lo - G, lo), ("upper", G - up, up)):
                        col.add("B16.american_bracket", exc, unit="currency", wsum=2.0,
                                scale=scale, legs=leg1, expiry=ei, spread=hc + hp, se=sc_ + sp_,
                                prefix=pre, ctx={"K": K, "G": G, "b": b},
                                template=(f"K={{K:.6g}} tau={tau:.6g}: G {{G:.10g}} outside the "
                                          f"{side} bracket {{b:.10g}} (ME-09)"))
            if "put" in srt and srt["put"][3] is not None:
                G, hp, sp_, g = srt["put"]
                # r > 0 also keeps the put off the router's EUROPEAN_EXACT gates (ME-26 flat
                # r <= min(q, 0); curve P(0, tau) >= 1); the boundary limit K min(1, r/q) is BSM
                # (Kim 1990), so the normal family keeps plain moneyness
                r_e, q_e = float(ch.r_eff[e]), float(ch.q_b18[e])
                lim = min(1.0, r_e / q_e) if (lognormal and q_e > 0.0 and r_e > 0.0) else 1.0
                itm = S < K * lim
                why = ("gate_r_positive" if not (r_e > 0.0 and ch.fwd_ok[e]) else
                       "dividend_at_expiry" if ch.ex_at_expiry[e] else
                       "no_itm_strike" if not np.any(itm) else None)
                if why is None:
                    col.add("B18.american_put_premium", (G - g)[itm], unit="currency", wsum=2.0,
                            scale=scale, legs=leg1[itm], expiry=ei, spread=hp[itm], se=sp_[itm],
                            prefix=pre, kind="premium", ctx={"K": K[itm], "p": (G - g)[itm]},
                            template=(f"put K={{K:.6g}} tau={tau:.6g}: American premium G - g = "
                                      "{p:.6g} not above tol with r > 0, S < K min(1, r/q) "
                                      "(Theorem 13): suspect pricer"))
                else:
                    col.skip_expiry("B18.american_put_premium", ei, why, _B18_GATE)
            elif "put" in srt:
                col.skip("B18.american_put_premium", "no_european_marks")
            for right, (V, hs, se, _) in srt.items():
                b4[right].append((K, np.full(K.shape, tau), V, hs, se, idx,
                                  np.full(K.shape, ei)))
        # ---- strike-ladder differences (both styles; American weak slope bound
        #      max_{t <= tau} P(0, t): 1 at non-negative rates, e^{|r| tau} at a flat r < 0)
        bound = float(ch.Pmax[e]) if american else DF
        for right, (V, hs, se, _) in srt.items():
            ids = (("B6.call_monotone", "B11.call_slope", "B10.call_convex") if right == "call"
                   else ("B6.put_monotone", "B11.put_slope", "B10.put_convex"))
            fin = np.isfinite(V)
            n, nf = K.size, int(np.count_nonzero(fin))
            if n < 2 or nf < 2:
                why = ("single_strike_expiry", "single_strike_expiries") if n < 2 else \
                    ("too_few_finite_marks", "too_few_finite_marks")
                for cid in ids:
                    col.skip_expiry(cid, ei, *why)
                continue
            Kf, Vf, hf, sf, jf = K[fin], V[fin], hs[fin], se[fin], idx[fin]
            ex = _ladder_excess(Kf, Vf, right=right, bound=bound)
            dK = np.diff(Kf)
            leg2 = np.stack([jf[:-1], jf[1:]], axis=1)
            sb, seb = (hf[:-1] + hf[1:]) / dK, (sf[:-1] + sf[1:]) / dK
            ctx2 = {"K1": Kf[:-1], "K2": Kf[1:], "s": np.diff(Vf) / dK}
            for cid, key, what in ((ids[0], "monotone", "monotonicity"),
                                   (ids[1], "slope", f"slope bound {bound:.6g}")):
                col.add(cid, ex[key][0], unit="slope", wsum=ex[key][1], scale=scale, legs=leg2,
                        expiry=ei, spread=sb, se=seb, prefix=pre, ctx=ctx2,
                        template=(f"{right} K=({{K1:.6g}}, {{K2:.6g}}) tau={tau:.6g}: slope "
                                  f"{{s:.10g}} breaks {what}"))
            if n < 3 or nf < 3:
                why = ("two_strike_expiry", "fewer_than_3_strikes") if n < 3 else \
                    ("too_few_finite_marks", "too_few_finite_marks")
                col.skip_expiry(ids[2], ei, *why)
                continue
            d1, d2 = dK[:-1], dK[1:]
            cb = hf[:-2] / d1 + hf[1:-1] * (1.0 / d1 + 1.0 / d2) + hf[2:] / d2
            ceb = sf[:-2] / d1 + sf[1:-1] * (1.0 / d1 + 1.0 / d2) + sf[2:] / d2
            conv, wc = ex["convex"]
            col.add(ids[2], conv, unit="slope_change", wsum=wc, scale=scale,
                    legs=np.stack([jf[:-2], jf[1:-1], jf[2:]], axis=1), expiry=ei, spread=cb,
                    se=ceb, prefix=pre, ctx={"K": Kf[1:-1], "d": -conv},
                    template=(f"{right} around K={{K:.6g}} tau={tau:.6g}: slope change {{d:.6g}} "
                              "< 0 (butterfly, ME-11)"))
    # ---- B8 never compared: say why, per right (earlier reasons, e.g. "no_european_marks", win)
    if b8_on and "B8.european_exact" not in col.n_eval:
        order_rw = [w for w in ("call", "put") if w in b8_missing]
        parts = [f"no_european_{w}_marks (B8 compares American {w}s only with European {w} marks: "
                 f"pass european_{w}s)" for w in order_rw]
        routed = [w for w in ("call", "put") if w in b8_routed]
        if routed:
            parts.append((f"{' and '.join(routed)}: " if order_rw else "") + _B8_NO_EXACT)
        if parts:
            col.skip("B8.european_exact", "; ".join(parts))
    # ---- B4 across expiries at common strikes (American)
    if american:
        if ch.taus.size < 2:
            col.skip("B4.maturity", "single_expiry")
        else:
            n_b4 = 0
            for right, parts in b4.items():
                if not parts:
                    continue
                Kc, tc, Vc, hc, sc_, jc, ec = (np.concatenate(x) for x in zip(*parts))
                fin = np.isfinite(Vc)
                Kc, tc, Vc, hc, sc_, jc, ec = (x[fin] for x in (Kc, tc, Vc, hc, sc_, jc, ec))
                o = np.lexsort((tc, Kc))
                Kc, tc, Vc, hc, sc_, jc, ec = (x[o] for x in (Kc, tc, Vc, hc, sc_, jc, ec))
                same = np.flatnonzero(Kc[1:] == Kc[:-1])
                if same.size == 0:
                    continue
                a, b = same, same + 1
                n_b4 += same.size
                # legs: (position of K in the shorter expiry's strikes, in the longer expiry's);
                # expiry_index: the longer expiry; the detail names both expiry indices (R4-06)
                col.add("B4.maturity", Vc[a] - Vc[b], unit="currency", wsum=2.0, scale=scale,
                        legs=np.stack([jc[a], jc[b]], axis=1), expiry=ec[b],
                        spread=hc[a] + hc[b], se=sc_[a] + sc_[b], prefix=pre,
                        ctx={"K": Kc[a], "t1": tc[a], "t2": tc[b], "v1": Vc[a], "v2": Vc[b],
                             "e1": ec[a].astype(np.int64), "e2": ec[b].astype(np.int64)},
                        template=(f"{right} K={{K:.6g}}: F(tau={{t2:.6g}}, expiry {{e2}}) "
                                  "{v2:.10g} < F(tau={t1:.6g}, expiry {e1}) {v1:.10g}"))
            if n_b4 == 0:
                col.skip("B4.maturity", "no_common_strikes")


def _chain_diagnostics(ch: _Chain, info: Mapping[str, Any], policy: TolerancePolicy,
                       parity: list[tuple[float, float, float]]) -> dict[str, Any]:
    parity = sorted(parity)
    return {
        "scale": ch.scale, "floor": policy.rel_floor * ch.scale, "n_expiries": int(ch.taus.size),
        "n_nonfinite_marks": ch.n_nonfinite_marks, "n_crossed_quotes": ch.n_crossed,
        "n_spread_unavailable": ch.n_spread_na,
        "rates_nonnegative": (ch.fwd_ok & ch.carry_ok).tolist(),
        "parity": {"tau": [p[0] for p in parity], "K": [p[1] for p in parity],
                   "residual": [p[2] for p in parity]},
        **info,
    }


def check_chain(S: Any, strikes: Any, taus: Any, calls: Any = None, puts: Any = None, *,
                discount: Any = None, r: Any = None, carry: Any = None, q: Any = None,
                dividends: Any = None, style: str = "european", model_family: str = "lognormal",
                call_bid: Any = None, call_ask: Any = None, put_bid: Any = None,
                put_ask: Any = None, call_stderr: Any = None, put_stderr: Any = None,
                european_calls: Any = None, european_puts: Any = None,
                policy: TolerancePolicy = TolerancePolicy(),
                measure: str = "traded") -> BoundsReport:
    """Run the Merton (1973) rational-bounds battery on a chain of marks (contract §8.1, §8.2).

    ``S``: spot (> 0 in the lognormal family). ``taus``: a positive number (one expiry; then
    ``strikes`` and every mark argument are single 1-D arrays) or a 1-D array of distinct expiries
    in any order (then ``strikes`` is a sequence of 1-D arrays, one per tau, and every mark
    argument is aligned with it). Strikes may be in any order (sorted internally; duplicates
    raise); findings index the caller's positions. ``calls`` / ``puts``: marks (NaN = missing;
    at least one ladder). Discounting: exactly one of ``discount`` (a DiscountCurve, or one
    discount factor per expiry; a scalar raises: DF or rate?) and ``r`` (flat rate). Carry: at
    most one of ``carry`` (one carry factor c = S_fwd_disc / S per expiry), ``q`` (flat continuous
    yield) and ``dividends`` (a DividendSchedule: c = (S - PV(D)) / S; needs a curve or r).
    ``style`` "european" / "american"; ``model_family`` "lognormal" / "normal" (normal: K <= 0 and
    S <= 0 allowed, limited-liability bounds disabled). Bid / ask give half-spread bands;
    ``*_stderr`` give Monte Carlo bands; ``european_*`` (American style only) feed B5, B8 and
    B18. ``measure``: the marks' label, passed through. Returns a BoundsReport; invalid input
    raises ValueError naming the argument. See the module docstring for the check set.
    ``diagnostics["router"]`` counts the ``dlab.models.exercise.route`` decisions behind B8, per
    right ({route: n}) and per rule ({"rules": {rule: n}}), one per compared strike.
    """
    style = check_style(style)
    family = _family(model_family)
    policy = _policy(policy)
    measure = validate_measure(measure)
    S_ = _spot(S, family)
    ch, info = _build_chain(S_, strikes, taus, calls, puts, discount=discount, r=r, carry=carry,
                            q=q, dividends=dividends, style=style, family=family,
                            call_bid=call_bid, call_ask=call_ask, put_bid=put_bid,
                            put_ask=put_ask, call_stderr=call_stderr, put_stderr=put_stderr,
                            european_calls=european_calls, european_puts=european_puts)
    col = _Collector(policy, style)
    parity: list[tuple[float, float, float]] = []
    router: dict[str, dict[str, int]] = {}
    _run_chain(col, ch, parity, router)
    diag = _chain_diagnostics(ch, info, policy, parity)
    diag["router"] = router
    return col.report(universe=_CHAIN_IDS, model_family=family, measure=measure,
                      diagnostics=diag)


def check_snapshot(snapshot: Any, *, policy: TolerancePolicy = TolerancePolicy(mode="market"),
                   model_family: str = "lognormal") -> BoundsReport:
    """Run ``check_chain`` on an ``OptionChainSnapshot``: mids as marks, bid / ask half-spread
    bands, style from the snapshot, measure "traded" (contract §8.1).

    Per expiry (``snapshot.expiries``, sorted): strikes are the sorted union of the call and put
    strikes (findings index them); r and q must be single-valued within an expiry (discount
    e^{-r tau}); the carry is e^{-q tau}, or F P / S where the snapshot supplies a finite forward
    F for that expiry (one value per expiry, ERRATA VS-23). Default policy: market mode (floor
    1e-6 S, as ``exposure.quality.parity_quality``).
    """
    from ..data.schemas import OptionChainSnapshot   # lazy: data is a sibling package

    if not isinstance(snapshot, OptionChainSnapshot):
        raise ValueError(f"snapshot must be an OptionChainSnapshot, got {type(snapshot).__name__}")
    family = _family(model_family)
    policy = _policy(policy)
    S = _spot(snapshot.S, family)
    taus = np.asarray(snapshot.expiries, dtype=float)
    present = {right: bool(np.any(snapshot.right == right)) for right in ("call", "put")}
    Ks: list[np.ndarray] = []
    quotes: dict[str, dict[str, list[np.ndarray]]] = {
        right: {"mid": [], "bid": [], "ask": []} for right in ("call", "put")}
    DF, carry, r_e, q_e = (np.empty(taus.size) for _ in range(4))
    n_unquoted = 0
    for e, te in enumerate(taus):
        rows = np.flatnonzero(snapshot.tau == te)
        K = np.unique(snapshot.K[rows])
        r_u, q_u = np.unique(snapshot.r[rows]), np.unique(snapshot.q[rows])
        if r_u.size != 1 or q_u.size != 1:
            raise ValueError(f"snapshot: the rows of expiry tau={te!r} carry several r or q "
                             "values; the bounds battery needs one r and one q per expiry")
        r_e[e], q_e[e] = float(r_u[0]), float(q_u[0])
        DF[e] = math.exp(-r_e[e] * float(te))
        carry[e] = math.exp(-q_e[e] * float(te))
        if snapshot.F is not None:
            Fr = snapshot.F[rows]
            Ff = np.unique(Fr[np.isfinite(Fr)])
            if Ff.size > 1:
                raise ValueError(f"snapshot: the rows of expiry tau={te!r} carry several forwards")
            if Ff.size == 1:                       # a supplied forward sets the carry (VS-23)
                carry[e] = float(Ff[0]) * DF[e] / S
                q_e[e] = -math.log(carry[e]) / float(te)
        Ks.append(K)
        for right in ("call", "put"):
            sel = rows[snapshot.right[rows] == right]
            pos = np.searchsorted(K, snapshot.K[sel])
            for field_ in ("mid", "bid", "ask"):
                a = np.full(K.shape, np.nan)
                a[pos] = getattr(snapshot, field_)[sel]
                quotes[right][field_].append(a)
            if present[right]:
                n_unquoted += int(K.size - sel.size)
    qc = quotes["call"] if present["call"] else dict.fromkeys(("mid", "bid", "ask"))
    qp = quotes["put"] if present["put"] else dict.fromkeys(("mid", "bid", "ask"))
    ch, info = _build_chain(
        S, Ks, taus, qc["mid"], qp["mid"], discount=DF, r=None, carry=carry, q=None,
        dividends=None, style=snapshot.style, family=family, call_bid=qc["bid"],
        call_ask=qc["ask"], put_bid=qp["bid"], put_ask=qp["ask"], call_stderr=None,
        put_stderr=None, european_calls=None, european_puts=None)
    # the snapshot's rates are flat per expiry: gate on their signs, not on the expiry sequence
    ch.fwd_ok, ch.carry_ok = r_e >= 0.0, q_e >= 0.0
    ch.Pmax, ch.cmax = np.maximum(1.0, DF), np.maximum(1.0, carry)
    ch.route_kw = [{"r": float(a), "q": float(b)} for a, b in zip(r_e, q_e)]
    ch.route_skip, ch.q_b18 = None, q_e.copy()
    col = _Collector(policy, snapshot.style)
    parity: list[tuple[float, float, float]] = []
    _run_chain(col, ch, parity)
    diag = _chain_diagnostics(ch, info, policy, parity)
    diag.update({"n_unquoted": n_unquoted, "underlying": snapshot.underlying,
                 "discount_source": "snapshot r per expiry",
                 "carry_source": "snapshot q (or a supplied F) per expiry",
                 "expiries": taus, "r": r_e, "q": q_e})
    return col.report(universe=_CHAIN_IDS, model_family=family, measure=snapshot.MEASURE,
                      diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# check_model
# --------------------------------------------------------------------------------------------- #
_GRID_KEYS = ("moneyness", "tau", "sigma", "r", "q")
_DEFAULT_K = (0.3, 3.0)
_DEFAULT_TAU_LONG = (100.0, 1000.0)
_BUMPS = {"S": 1e-4, "sigma": 1e-4, "r": 1e-4}
_MC_BUMPS = {"S": 1e-2, "sigma": 1e-2, "r": 1e-2}


def _grid_vec(x: Any, name: str, *, positive: bool = False,
              allow_empty: bool = False) -> np.ndarray:
    a = np.atleast_1d(as_float_array(x, f"grid['{name}']"))
    if a.ndim != 1 or (a.size == 0 and not allow_empty):
        raise ValueError(f"grid['{name}'] must be a non-empty 1-D array, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"grid['{name}'] must be finite")
    if positive and np.any(a <= 0.0):
        raise ValueError(f"grid['{name}'] must be > 0")
    if np.unique(a).size != a.size:
        raise ValueError(f"grid['{name}'] must be distinct")
    return a.copy()


def _accepts_seed(fn: Callable[..., Any]) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    p = params.get("seed")
    return p is not None and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                        inspect.Parameter.KEYWORD_ONLY)


class _Evaluator:
    """Calls the pricer (common random numbers: the same seed for every evaluation), validates
    the PricingResult, tracks the measure label and whether any result carries a stderr."""

    def __init__(self, pricer: Callable[..., Any], seed: int, pass_seed: bool) -> None:
        self.pricer, self.seed, self.pass_seed = pricer, seed, pass_seed
        self.n_calls = 0
        self.n_nonfinite = 0
        self.measure: str | None = None
        self.mc = False

    def __call__(self, S: float, K: np.ndarray, T: float, r: float, sigma: float, q: float,
                 right: str) -> tuple[np.ndarray, np.ndarray]:
        kw = {"seed": self.seed} if self.pass_seed else {}
        res = self.pricer(float(S), K, float(T), float(r), float(sigma), float(q), right, **kw)
        self.n_calls += 1
        if not isinstance(res, PricingResult):
            raise ValueError(f"pricer must return a PricingResult, got {type(res).__name__}")
        px = np.asarray(res.price, dtype=float)
        if px.size != K.size:
            raise ValueError(f"pricer returned {px.size} prices for {K.size} strikes (it is called "
                             "with a 1-D strike array and must return one price per strike)")
        self.n_nonfinite += int(np.count_nonzero(~np.isfinite(px)))
        if self.measure is None:
            self.measure = res.measure
        elif res.measure != self.measure:
            raise ValueError(f"pricer returned mixed measure labels ({self.measure!r} and "
                             f"{res.measure!r})")
        if res.stderr is None:
            se = np.zeros(K.shape)
        else:
            self.mc = True
            se = np.array(np.broadcast_to(np.asarray(res.stderr, dtype=float), px.shape),
                          dtype=float).reshape(K.shape)
        return px.reshape(K.shape).copy(), se


def check_model(pricer: Callable[..., Any], *, grid: Mapping[str, Any], style: str = "european",
                model_family: str = "lognormal", homogeneity: bool = False,
                policy: TolerancePolicy = TolerancePolicy(), seed: Any = DEFAULT_SEED,
                bumps: Mapping[str, float] | None = None) -> BoundsReport:
    """Run the battery against a pricer on a structured grid (contract §8.1, §8.2; ME.C14).

    ``pricer(S, K, T, r, sigma, q, right[, seed=...]) -> PricingResult`` is called with Python
    float S, T, r, sigma, q, a 1-D strike array K and right "call" / "put", and must return one
    price per strike (``stderr`` marks a Monte Carlo pricer). A pricer with an explicit ``seed``
    parameter receives the same integer seed at every evaluation (common random numbers; ``seed``
    None draws and records one; a Generator raises). ``grid``: "moneyness" (K / S), "tau",
    "sigma", "r", "q" (1-D, distinct) and optional "S" (default 100), "k" (B12 scale factors,
    default (0.3, 3.0)) and "tau_long" (B9 / B17 Cor. 2 maturities, default (100, 1000)).
    For every (sigma, r, q) cell both rights are priced over (tau x moneyness) and run through the
    chain checks (B1-B11, B16, MS-28, B4 for American style); then B12 (every currency input x k:
    S, K, and sigma in the normal family), B12' and B13 (``homogeneity=True``, lognormal only),
    B21 (sigma bump, both rights), B20 (r bump, calls, lognormal only), B9 (calls at tau_long,
    gate q = 0 and r > 0) and B17 Cor. 2 (European puts at tau_long, r > 0). Bumps: "S"
    (relative), "sigma", "r" (absolute); defaults 1e-4, Monte Carlo 1e-2 (MS-10); ``bumps``
    overrides them. For Monte Carlo pricers B13, B20 and B21 are smoke values in
    ``diagnostics["smoke"]`` (reason "mc_bump_paired_se_unavailable (smoke only)"), never passes.
    ``measure`` of the report is the pricer's label. dlab pricers are not imported here.
    """
    if not callable(pricer):
        raise ValueError("pricer must be a callable f(S, K, T, r, sigma, q, right) -> "
                         f"PricingResult, got {type(pricer).__name__}")
    style = check_style(style)
    family = _family(model_family)
    policy = _policy(policy)
    if not isinstance(homogeneity, (bool, np.bool_)):
        raise ValueError(f"homogeneity must be a bool, got {homogeneity!r}")
    if not isinstance(grid, Mapping):
        raise ValueError(f"grid must be a mapping with keys {_GRID_KEYS}, got "
                         f"{type(grid).__name__}")
    missing = [k for k in _GRID_KEYS if k not in grid]
    unknown = [k for k in grid if k not in _GRID_KEYS + ("S", "k", "tau_long")]
    if missing or unknown:
        raise ValueError(f"grid is missing keys {missing} / has unknown keys {unknown}")
    lognormal = family == "lognormal"
    mny = _grid_vec(grid["moneyness"], "moneyness", positive=lognormal)
    taus = _grid_vec(grid["tau"], "tau", positive=True)
    sigmas = _grid_vec(grid["sigma"], "sigma", positive=True)
    rs = _grid_vec(grid["r"], "r")
    qs = _grid_vec(grid["q"], "q")
    S0 = _real(grid.get("S", 100.0), "grid['S']")
    if S0 <= 0.0:
        raise ValueError(f"grid['S'] must be > 0, got {S0!r}")
    ks = _grid_vec(grid.get("k", _DEFAULT_K), "k", positive=True)
    tau_long = _grid_vec(grid.get("tau_long", _DEFAULT_TAU_LONG), "tau_long", positive=True,
                         allow_empty=True)
    if bumps is not None:
        if not isinstance(bumps, Mapping) or any(k not in _BUMPS for k in bumps):
            raise ValueError(f"bumps must be a mapping with keys among {tuple(_BUMPS)}, got "
                             f"{bumps!r}")
        for k, v in bumps.items():
            if _real(v, f"bumps['{k}']") <= 0.0:
                raise ValueError(f"bumps['{k}'] must be > 0, got {v!r}")
    if isinstance(seed, np.random.Generator):
        raise ValueError("seed must be an int (or None): common random numbers replay the same "
                         "seed at every evaluation, which a Generator cannot")
    _, seed_info = make_rng(seed)
    seed_int = int(seed_info["seed"])
    ev = _Evaluator(pricer, seed_int, _accepts_seed(pricer))
    K = S0 * mny
    scale = S0 if lognormal else max(S0, float(np.max(np.abs(K))))
    cells = [(float(s), float(r), float(q)) for s in sigmas for r in rs for q in qs]
    rights = ("call", "put")
    # base evaluations first: whether the pricer is Monte Carlo decides the default bumps
    base = {}
    for ci, (s, r, q) in enumerate(cells):
        for right in rights:
            vals = [ev(S0, K, float(t), r, s, q, right) for t in taus]
            base[ci, right] = (np.stack([v[0] for v in vals]), np.stack([v[1] for v in vals]))
    mc = ev.mc
    h = dict(_MC_BUMPS if mc else _BUMPS)
    if bumps is not None:
        h.update({k: float(v) for k, v in bumps.items()})
    col = _Collector(policy, style)
    # whole-check skips
    if not lognormal:
        for cid in ("B9.long_maturity", "B17.put_long_maturity"):
            col.skip(cid, "limited_liability")
        col.skip("B20.rate_monotone", "lognormal_only (Theorem 14 is a BSM comparative static)")
        for cid in ("B12p.homogeneity_pricing", "B13.convex_in_S"):
            col.skip(cid, "not_DISP_normal_model")
    if not homogeneity:
        for cid in ("B12p.homogeneity_pricing", "B13.convex_in_S"):
            col.skip(cid, "homogeneity_opt_in")
    if mc:
        for cid in ("B13.convex_in_S", "B20.rate_monotone", "B21.vega_nonneg"):
            col.skip(cid, _MC_SMOKE)
    if style == "american":
        col.skip("B17.put_long_maturity", "european_only")
    if tau_long.size == 0:
        for cid in ("B9.long_maturity", "B17.put_long_maturity"):
            col.skip(cid, "no_tau_long")
    col.skip("B9.long_maturity", "gate_q0_r_positive (ERRATA ME-17)")
    col.skip("B17.put_long_maturity", "gate_r_positive (Corollary 2)")
    b12p = homogeneity and lognormal
    b13 = homogeneity and lognormal
    smoke: dict[str, dict[str, float]] = {}

    def _smoke(cid: str, diff: np.ndarray) -> None:
        d = smoke.setdefault(cid, {"n": 0, "n_negative": 0, "min_difference": math.inf})
        fin = diff[np.isfinite(diff)]
        d["n"] += int(fin.size)
        d["n_negative"] += int(np.count_nonzero(fin < 0.0))
        if fin.size:
            d["min_difference"] = min(d["min_difference"], float(fin.min()))

    j_idx = np.arange(K.size)
    leg1 = j_idx[:, None]
    b9_values: list[dict[str, Any]] = []
    b9_gated = 0
    for ci, (s, r, q) in enumerate(cells):
        pre = f"sigma={s:g} r={r:g} q={q:g}: "
        ch = _Chain()
        ch.S, ch.scale, ch.taus = S0, scale, taus
        ch.Ks = [K] * taus.size
        Vc, Sc_ = base[ci, "call"]
        Vp, Sp_ = base[ci, "put"]
        ch.C, ch.P = list(Vc), list(Vp)
        ch.seC, ch.seP = list(Sc_), list(Sp_)
        ch.hsC = ch.hsP = [np.zeros(K.shape)] * taus.size
        ch.eC = ch.eP = None
        ch.DF, ch.c = np.exp(-r * taus), np.exp(-q * taus)
        ch.r_eff = np.full(taus.shape, r)
        ch.fwd_ok, ch.carry_ok = np.full(taus.shape, r >= 0.0), np.full(taus.shape, q >= 0.0)
        ch.Pmax, ch.cmax = np.maximum(1.0, ch.DF), np.maximum(1.0, ch.c)
        ch.route_kw, ch.route_skip = [{"r": r, "q": q}] * taus.size, None
        ch.q_b18, ch.ex_at_expiry = np.full(taus.shape, q), np.zeros(taus.shape, dtype=bool)
        ch.style, ch.family = style, family
        ch.expiry_ids = list(range(taus.size))
        ch.prefix = pre
        _run_chain(col, ch)
        for right in rights:
            V, SE = base[ci, right]
            for j, t in enumerate(taus):
                t = float(t)
                ctx0 = {"K": K, "V": V[j]}
                for k in ks:
                    Vk, SEk = ev(k * S0, k * K, t, r, s * (1.0 if lognormal else k), q, right)
                    exc, w = _homogeneity_excess(V[j], Vk, k)
                    for cid in ("B12.homogeneity",) + (("B12p.homogeneity_pricing",) if b12p
                                                       else ()):
                        col.add(cid, exc, unit="currency", wsum=w, scale=scale, legs=leg1,
                                expiry=j, se=SEk / k + SE[j], prefix=pre,
                                ctx={**ctx0, "Vk": Vk / k},
                                template=(f"{right} K={{K:.6g}} tau={t:.6g} k={k:.6g}: "
                                          "F(kS, kK)/k = {Vk:.12g} vs F = {V:.12g}"))
                if b13:
                    Vm, SEm = ev(S0 * (1.0 - h["S"]), K, t, r, s, q, right)
                    Vu, SEu = ev(S0 * (1.0 + h["S"]), K, t, r, s, q, right)
                    exc = V[j] - 0.5 * (Vm + Vu)
                    if mc:
                        _smoke("B13.convex_in_S", -exc)
                    else:
                        col.add("B13.convex_in_S", exc, unit="currency", wsum=2.0, scale=scale,
                                legs=leg1, expiry=j, se=SE[j] + 0.5 * (SEm + SEu), prefix=pre,
                                ctx={**ctx0, "d": -exc},
                                template=(f"{right} K={{K:.6g}} tau={t:.6g}: F(S) exceeds the "
                                          "chord of F(S(1 -+ h)) by {d:.6g}"))
                Vs, SEs = ev(S0, K, t, r, s + h["sigma"], q, right)
                exc, w = _increase_excess(V[j], Vs)
                if mc:
                    _smoke("B21.vega_nonneg", -exc)
                else:
                    col.add("B21.vega_nonneg", exc, unit="currency", wsum=w, scale=scale,
                            legs=leg1, expiry=j, se=SE[j] + SEs, prefix=pre,
                            ctx={**ctx0, "Vh": Vs},
                            template=(f"{right} K={{K:.6g}} tau={t:.6g}: F(sigma + "
                                      f"{h['sigma']:g}) = {{Vh:.12g}} < F = {{V:.12g}}"))
                if right == "call" and lognormal:
                    Vr, SEr = ev(S0, K, t, r + h["r"], s, q, right)
                    exc, w = _increase_excess(V[j], Vr)
                    if mc:
                        _smoke("B20.rate_monotone", -exc)
                    else:
                        col.add("B20.rate_monotone", exc, unit="currency", wsum=w, scale=scale,
                                legs=leg1, expiry=j, se=SE[j] + SEr, prefix=pre,
                                ctx={**ctx0, "Vh": Vr},
                                template=(f"call K={{K:.6g}} tau={t:.6g}: F(r + {h['r']:g}) = "
                                          "{Vh:.12g} < F = {V:.12g}"))
        if not lognormal or tau_long.size == 0:
            continue
        if q == 0.0 and r > 0.0:
            for L, tl in enumerate(tau_long):
                tl = float(tl)
                Vl, SEl = ev(S0, K, tl, r, s, q, "call")
                lower = S0 - K * math.exp(-r * tl)
                exc = np.maximum(Vl - S0, lower - Vl)
                col.add("B9.long_maturity", exc, unit="currency", wsum=1.0, scale=scale,
                        legs=leg1, expiry=L, se=SEl, prefix=pre, ctx={"K": K, "V": Vl, "b": lower},
                        template=(f"call K={{K:.6g}} tau_long={tl:.6g}: f {{V:.12g}} outside "
                                  f"[S - K P, S] = [{{b:.12g}}, {S0:.12g}] (Theorem 3)"))
                b9_values.append({"sigma": s, "r": r, "q": q, "tau": tl, "K": K,
                                  "call": Vl})
        else:
            b9_gated += 1
        if style == "european" and r > 0.0:
            for L, tl in enumerate(tau_long):
                tl = float(tl)
                Vl, SEl = ev(S0, K, tl, r, s, q, "put")
                cap = K * math.exp(-r * tl)
                col.add("B17.put_long_maturity", Vl - cap, unit="currency", wsum=1.0,
                        scale=scale, legs=leg1, expiry=L, se=SEl, prefix=pre,
                        ctx={"K": K, "V": Vl, "b": cap},
                        template=(f"put K={{K:.6g}} tau_long={tl:.6g}: g {{V:.12g}} > K P = "
                                  "{b:.12g} (Corollary 2)"))
    measure = ev.measure if ev.measure is not None else "Q"
    diag = {
        "scale": scale, "floor": policy.rel_floor * scale, "n_cells": len(cells),
        "n_evaluations": ev.n_calls, "n_nonfinite_prices": ev.n_nonfinite, "mc": mc,
        "bumps": h, "seed": seed_int,
        "seed_passed": ev.pass_seed, "seed_drawn": bool(seed_info["seed_drawn"]),
        "grid": {"S": S0, "moneyness": mny, "tau": taus, "sigma": sigmas, "r": rs, "q": qs,
                 "k": ks, "tau_long": tau_long},
        "smoke": smoke, "b9_values": b9_values, "b9_gated_cells": b9_gated,
    }
    return col.report(universe=_CHAIN_IDS + _MODEL_IDS, model_family=family,
                      measure=validate_measure(measure), diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# check_portfolio (B15)
# --------------------------------------------------------------------------------------------- #
def _vec(x: Any, name: str) -> np.ndarray:
    a = np.atleast_1d(as_float_array(x, name))
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array, got shape {a.shape}")
    if np.any(np.isinf(a)):
        raise ValueError(f"{name} contains +/-inf")
    return a.copy()


def check_portfolio(*, spots: Any, weights: Any, strikes: Any, component_prices: Any,
                    portfolio_strike: Any, portfolio_price: Any, tau: Any, discount: Any = None,
                    r: Any = None, policy: TolerancePolicy = TolerancePolicy(),
                    measure: str = "Q") -> BoundsReport:
    """Merton (1973) Theorem 7 (B15; contract §8.1, decision M12): an option on a portfolio is
    worth no more than the portfolio of options, F(sum w_i S_i; E) <= sum w_i F(S_i; E_i).

    European calls, one expiry ``tau``. ``spots``, ``weights`` (>= 0, positive sum), ``strikes``
    and ``component_prices`` are aligned 1-D arrays (one spot per component); the portfolio call
    has strike ``portfolio_strike`` >= sum w_i E_i (ValueError otherwise) and price
    ``portfolio_price``. Discounting as check_chain (exactly one of ``discount``, a DiscountCurve
    or a one-element DF array, and ``r``); the theorem itself is distribution-free and does not use
    the discount factor (recorded in diagnostics). Tolerance scale: the portfolio spot
    sum w_i S_i. NaN prices leave the check unevaluated ("no_finite_marks").
    """
    policy = _policy(policy)
    measure = validate_measure(measure)
    Sv = _vec(spots, "spots")
    w = _vec(weights, "weights")
    Kv = _vec(strikes, "strikes")
    Fv = _vec(component_prices, "component_prices")
    n = Sv.size
    for name, a in (("weights", w), ("strikes", Kv), ("component_prices", Fv)):
        if a.size != n:
            raise ValueError(f"{name} must have the same length as spots ({n}), got {a.size}")
    if np.any(np.isnan(Sv)) or np.any(Sv <= 0.0):
        raise ValueError("spots must be finite and > 0")
    if np.any(np.isnan(w)) or np.any(w < 0.0) or not w.sum() > 0.0:
        raise ValueError("weights must be finite, >= 0 and have a positive sum (Theorem 7)")
    if np.any(np.isnan(Kv)) or np.any(Kv <= 0.0):
        raise ValueError("strikes must be finite and > 0")
    E = _real(portfolio_strike, "portfolio_strike")
    if np.ndim(portfolio_price) != 0 or isinstance(portfolio_price, (bool, str, bytes)) \
            or portfolio_price is None:
        raise ValueError(f"portfolio_price must be a real number (NaN = missing), got "
                         f"{portfolio_price!r}")
    Fp = float(portfolio_price)
    if math.isinf(Fp):
        raise ValueError("portfolio_price must not be +/-inf (NaN = missing)")
    t = _real(tau, "tau")
    if t <= 0.0:
        raise ValueError(f"tau must be > 0, got {tau!r}")
    DF, disc_kind, _ = _resolve_discount(discount, r, np.array([t]))
    Ebar = float(w @ Kv)
    if E < Ebar * (1.0 - 1e-12):
        raise ValueError(f"portfolio_strike {E!r} < sum(weights * strikes) = {Ebar!r}: Theorem 7 "
                         "compares the option on the portfolio at E >= sum w_i E_i")
    rhs = float(w @ Fv)
    Sp = float(w @ Sv)
    col = _Collector(policy, "european")
    col.add("B15.portfolio", np.array([Fp - rhs]), unit="currency", wsum=1.0 + float(w.sum()),
            scale=Sp, legs=np.arange(n)[None, :], expiry=0, ctx={"V": Fp, "b": rhs},
            template=(f"option on the portfolio (E={E:.6g}, tau={t:.6g}) {{V:.10g}} > portfolio "
                      "of options {b:.10g} (Theorem 7)"))
    diag = {"portfolio_of_options": rhs, "portfolio_spot": Sp, "weighted_strike": Ebar,
            "portfolio_strike": E, "discount_factor": float(DF[0]), "discount_source": disc_kind,
            "scale": Sp, "floor": policy.rel_floor * Sp,
            "note": "Theorem 7 is distribution-free; the discount factor is recorded only"}
    return col.report(universe=("B15.portfolio",), model_family="lognormal", measure=measure,
                      diagnostics=diag)
