"""Early-exercise routing (Merton 1973 Theorem 2, Eqs. 11-13), the free-boundary conditions
(Eqs. 44, 44a, 44b, 45) and the escrowed-dividend CRR lattice [M].

Purpose
    ``route`` decides, from the contract terms and the rate / dividend inputs alone, whether an
    American option is worth exactly its European counterpart (EUROPEAN_EXACT: price it with a
    European closed form), needs a numerical American engine (NUMERICAL_REQUIRED), or has a
    perpetual closed form (PERPETUAL_CLOSED_FORM). It is a pure function: it prices nothing and
    every inequality it evaluates is returned as a ``RouteCheck`` (lhs, rhs, the time t at which it
    was evaluated, passed). The conditions are SUFFICIENT: NUMERICAL_REQUIRED means "early exercise
    cannot be ruled out by these inequalities", not "early exercise is optimal".
    ``FreeBoundaryConditions`` is the value-matching / smooth-pasting specification of an American
    free boundary consumed by American solvers and their tests. ``escrowed_binomial_price`` prices
    European and American options on a stock paying known cash dividends (escrowed-dividend CRR;
    the Phase 5 promise of ``dlab.core.curves`` and TR-P2-14).

Router rules (``RouteResult.rule`` codes; contract §7.1; P(t, s) = discount factor from t to s,
flat: e^{-r (s - t)}, curve: ``DiscountCurve.fwd_df``; a flat ``DiscountCurve`` is treated as its
rate, so flat curves and flat r give the same route and rule)
    theorem2           call, no payouts (q = 0, no dividends): EUROPEAN_EXACT iff
                       max_{t in [0, T)} P(t, T) <= 1 (ERRATA ME-08, ME-16), evaluated at
                       t in {0} U {pillars < T} (log-linear DF: piecewise-constant forwards make
                       P(t, T) monotone between pillars, so the extremes sit there). Flat r: the
                       decision is r >= 0, i.e. ``approximations._call_gate(r, 0)`` (exact on the
                       sign of r; the recorded lhs P(0, T) can round to 1 for |r| T < 1.1e-16).
    me26_flat_gate     continuous yield q, flat r (ERRATA ME-26, which supersedes the catalog
                       ME.C10 wording "r <= 0 never EUROPEAN_EXACT for calls"): call exact iff
                       q <= min(r, 0) (includes r = 0 with q <= 0 and q <= r < 0); put exact iff
                       r <= min(q, 0). One source of truth: ``approximations._call_gate`` (put by
                       symmetry). Puts use this rule (q = 0 included); calls with q != 0.
    band               call r < q < 0 / put q < r < 0 (``approximations._call_band``): the exercise
                       region is a bounded band (ME-26): NUMERICAL_REQUIRED.
    curve_carry_gate   continuous q with a pillar curve (sufficient conditions, reduce to ME-26 when
                       flat): call iff q <= 0 and max_t P(t, T) e^{q (T - t)} <= 1; put iff
                       min_t P(t, T) >= 1 and min_t P(t, T) e^{q (T - t)} >= 1; at {0} U pillars
                       (ln of each function is linear in t between pillars).
    eq12               call with a DividendSchedule (q must be 0; dividends with ex-date in (0, T]
                       and amount > 0): Merton's Eq. 12 at every check time t in {0} U {t_i-, just
                       before each ex-date} U {pillars before the last ex-date}:
                           sum_{j: t_j > t} D_j P(t, pay_j) < K (1 - P(t, T))
                       (at t_i- the dividend going ex at t_i is still to come: t_j >= t_i), then
                       theorem2 from the last ex-date on (P(t, T) <= 1 at the last ex-date and the
                       later pillars). Checking the valuation date alone misroutes (ERRATA ME-06:
                       S 150, K 100, T 1, r 5%, D 3 at .99 passes at t = 0, 4.877 > 2.855, but
                       fails just before .99, 0.0500 < 3; escrowed CRR 55.71 American vs 53.17
                       European). Merton's index t in Eq. 12 is time to EXPIRY; here t is calendar
                       time from valuation. Between check points g(t) = K (1 - P(t, T)) -
                       sum D_j P(t, pay_j) has g'(t) = -f(t) (K P(t, T) + sum D_j P(t, pay_j))
                       with f the (piecewise-constant) forward: g is monotone, so the check points
                       are its extremes. An ex-date at T fails (rhs 0): capture the dividend by
                       exercising just before it.
    eq13               call with a ConstantDollarDividend d > 0 (flat r > 0): EUROPEAN_EXACT iff
                       K > d / r (Eq. 13; M10 verified). r <= 0 -> NUMERICAL_REQUIRED.
                       eq13_curve_not_supported: with a pillar curve (Eq. 13 is a flat-rate result).
    eq11               call with a calendar StrikeSchedule (q = 0, no dividends): strikes K_j in
                       force on [t_j, t_{j+1}) (t_last+1 = T); at each switch t_{j+1}:
                           K_j / K_{j+1} > P(t_{j+1}, t_{j+2})
                       (ERRATA ME-07: calendar indexing, the interval is the one in which the LATER
                       strike applies; Merton indexes by time to expiry), plus theorem2 on [0, T)
                       and, with a pillar curve, max P(t, t_{j+1}) <= 1 within every earlier
                       interval (``theorem2.interval``; holding to the switch must dominate
                       exercising inside the interval: a project addition, reduces to theorem2
                       when flat). ``K`` is not used. strike_schedule_unsupported: puts, q != 0 or
                       dividends with a schedule (NUMERICAL_REQUIRED).
    dividend_data_missing  a NaN dividend amount (ex-date in (0, T]) or a NaN d: NUMERICAL_REQUIRED,
                       reason "dividend data missing" (checked first).
    T = inf            put, no dividends, flat r > 0: PERPETUAL_CLOSED_FORM ``perpetual_put``
                       (Eq. 52 at q = 0, ``perpetuals.perpetual_american_put``; the [X]
                       generalized-root put ``perpetual_american_put_q`` otherwise); call, q = 0,
                       no dividends, flat r > 0: ``theorem3`` (value S); call with a
                       ConstantDollarDividend, flat r > 0 and K > d/r: ``eq46`` (Eq. 46). Anything
                       else (r <= 0, a curve, a schedule, discrete dividends, a perpetual call with
                       q != 0 whose [X] closed form is deferred) is NUMERICAL_REQUIRED
                       (``perpetual_numerical`` or the branch's rule).
    Puts with dividends use the put gate with q = 0: cash dividends only raise the European put
    above intrinsic (p >= K P(t, T) - S + PV(D) >= K - S when P(t, T) >= 1), so the gate stays
    sufficient.

FreeBoundaryConditions (Merton 1973 §3.6; catalog ME.C11)
    PDE (44) with dividend flow D(S) = q S + d and remaining time tau:
        1/2 sigma^2 S^2 V_SS + (r S - q S - d) V_S - r V - V_tau = 0
    (44a) value matching V(C[tau], tau) = +/-(C[tau] - K); (44b) high contact
    V_S(C[tau], tau) = +/-1 (+ call, - put); (45) V = max over boundaries C[.] of the value of the
    boundary-stopped claim, from which (44b) follows (footnote 60: smooth pasting is a theorem);
    C[tau] does not depend on the current S. ``residuals`` measures (44a) by linear interpolation
    on a grid and (44b) as the one-sided continuation-side slope at C (put: to the first node above
    C; call: from the last node below C) minus +/-1.

Escrowed-dividend lattice (``escrowed_binomial_price``; contract §7.3; catalog ME.C19)
    Flat r, q = 0 CRR tree (``binomial._crr_params``) on the escrowed spot
        S~ = S - sum_{0 < t_j <= T} D_j e^{-r pay_j}           (DividendSchedule.pv semantics)
    Node times t_i = i dt, dt = T / steps. At node i the dividends still to be paid are those with
    ex-date t_j > t_i + 1e-15 (a node ON an ex-date is ex-dividend: the cum-dividend exercise
    decision belongs to the previous node). American exercise value at node i:
        +/-(S~_node + sum_remaining D_j e^{-r (pay_j - t_i)} - K)
    and the terminal payoff uses S~_T = S_T (every dividend in (0, T] has gone ex). European style
    converges to Black-Scholes on S~ (escrowed BS; O(1/steps)). ``_p5_oracle.crr_escrow`` uses
    identical rules.

Units
    K, S, strikes, dividends D_j, boundary C: currency. d: currency per year. T, t, times, pay
    times: ACT/365F years from valuation. r, q: decimal per year, continuously compounded. sigma:
    decimal per sqrt(year). ``RouteResult.units`` describes the check fields (the lhs / rhs units
    depend on the check). Prices: currency per unit of underlying.

Labels (contract §0.5)
    ``RouteResult`` and ``FreeBoundaryConditions`` carry no measure (a decision / a specification):
    units only. ``escrowed_binomial_price``: measure "Q", model_id "binomial:crr_escrowed".

Input policy
    ``route``: right "call" / "put"; K > 0 finite; T > 0 finite or math.inf; exactly one of r (a
    finite scalar) or curve (a ``DiscountCurve``); q finite, and q must be 0 when ``dividends`` is
    given; dividends None, a ``DividendSchedule`` or a ``ConstantDollarDividend``; strike_schedule
    None or a ``StrikeSchedule`` whose times are all < T. Anything else raises ValueError naming the
    argument. ``escrowed_binomial_price``: scalars only (an array raises naming the argument);
    contract terms K > 0, T > 0 finite (NaN raises); market inputs S > 0, sigma > 0 and r finite
    (+/-inf raises) with NaN propagating to a NaN price (``diagnostics["note"]``); a NaN dividend
    amount in (0, T] gives a NaN price with ``diagnostics["error"]`` "dividend data missing"; the
    PV of the dividends reaching the spot raises; steps an integer >= 1.

Sources: SPEC_MERTON_1973_RATIONAL_OPTION_PRICING §2.4, §3.2 (B8, B19), §3.6 (Eqs. 44, 44a, 44b,
    45), §6.3, §6.4, §9.5, §10.2; catalog ME.C10, ME.C11, ME.C18, ME.C19; IMPLEMENTATION_PLAN §4
    Phase 5 bullet 6; Phase 5 interface contract §7.1-§7.3 (decisions M4, M9); ``core/curves.py``
    docstring and TR-P2-14 (escrowed lattice); ERRATA ME-06 (Eq. 12 before every ex-date), ME-07
    (Eq. 11 calendar indexing), ME-08 and ME-16 (curve gate max_t P(t, T) <= 1), ME-26 (exact flat
    gates; supersedes ME.C10's r <= 0 wording), ME-02 and ME-25 (long-maturity CRR), MS-22, M10
    (Eq. 13 verified).

Limitations
    - The router's conditions are sufficient, not necessary: NUMERICAL_REQUIRED cases may still have
      no early-exercise premium (e.g. a put with r > 0 far out of the money has a tiny one).
    - Curve gates are evaluated at {0} U pillars (exact for log-linear DF interpolation; another
      interpolation would need a finer set).
    - Eq. 13 with a pillar curve, the perpetual call with q > 0 ([X] closed form), proportional
      dividends and borrow-rate (P') adjustments are not routed (NUMERICAL_REQUIRED).
    - ``dlab.api`` does not call the router (owner question §14 #16): it is a pure function.
    - The escrowed lattice is the escrowed-dividend MODEL (volatility on S~, not on S): the
      standard approximation, which differs from a model with volatility on the cum-dividend
      price (e.g. Haug-Haug-Lewis). Flat rate, scalars only, no Greeks (use
      ``dlab.greeks.numerical.numerical_greeks``), CRR's O(1/steps) odd/even oscillation; the
      ex-date/node convention above shifts an ex-date by up to one step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.arrays import all_scalar, as_float_array, to_output
from .._util.validate import check_right, check_style
from ..core.curves import DiscountCurve, DividendSchedule
from ..core.result import PricingResult
from .approximations import _call_band, _call_gate
from .binomial import _check_count, _crr_params

__all__ = [
    "ROUTES", "ConstantDollarDividend", "StrikeSchedule", "RouteCheck", "RouteResult", "route",
    "FreeBoundaryConditions", "escrowed_binomial_price",
]

ROUTES = ("EUROPEAN_EXACT", "NUMERICAL_REQUIRED", "PERPETUAL_CLOSED_FORM")
_EX, _NUM, _PERP = ROUTES
_EX_EPS = 1e-15          # escrowed lattice: a dividend remains at node t_i iff t_ex > t_i + 1e-15

_ROUTE_UNITS = MappingProxyType({
    "checks.lhs": "per check (see checks[i].name): discount factor, dimensionless (theorem2, "
                  "theorem2.interval, curve_carry_gate*); currency (eq12: PV at t of the dividends "
                  "still to come; eq13: K); strike ratio K_j / K_{j+1} (eq11); decimal per year "
                  "(me26_flat_gate, band: q for a call, r for a put; *.r_positive: r)",
    "checks.rhs": "per check: 1 (theorem2, theorem2.interval, curve_carry_gate*); currency (eq12: "
                  "K (1 - P(t, T)); eq13: d / r); discount factor P(t_{j+1}, t_{j+2}) (eq11); "
                  "decimal per year (me26_flat_gate, band: min(r, 0) for a call, min(q, 0) for a "
                  "put; *.r_positive: 0)",
    "checks.t": "calendar years from valuation (ACT/365F) at which the check is evaluated; an eq12 "
                "check at an ex-date t_i is evaluated just before it (t_i-, the dividend still to "
                "come)",
})
_FB_UNITS = MappingProxyType({
    "K": "currency", "r": "decimal per year (continuous)", "sigma": "decimal per sqrt(year)",
    "q": "decimal per year (continuous dividend yield)",
    "d": "currency per year (constant dollar dividend flow; D(S) = q S + d)",
    "boundary": "currency (stock price C[tau] at the free boundary)",
    "intrinsic": "currency", "pde_residual": "currency per year",
    "residuals.value_matching": "currency (V(C) minus the exercise value at C)",
    "residuals.smooth_pasting": "dimensionless (continuation-side dV/dS at C minus +1 call / -1 "
                                "put)",
})


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _scalar(x: Any, name: str) -> float:
    """One real number (NaN allowed here; callers apply their own domain rules)."""
    if x is None or isinstance(x, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    a = as_float_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar (one option per call), got shape {a.shape}")
    return float(a)


def _finite(x: Any, name: str, *, lo: float | None = None, strict: bool = False,
            what: str = "") -> float:
    """A finite scalar (NaN and +/-inf raise naming the argument), optionally > lo or >= lo."""
    v = _scalar(x, name)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite{what}, got {v!r}")
    if lo is not None and (v <= lo if strict else v < lo):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {lo:g}{what}, got {v!r}")
    return v


# --------------------------------------------------------------------------------------------- #
# value types
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class ConstantDollarDividend:
    """A constant continuous dividend flow ``d`` (currency per year, >= 0; NaN marks missing data,
    which the router routes to NUMERICAL_REQUIRED). Merton (1973) Eq. 13 (finite T) and Eq. 46
    (perpetual call)."""

    d: float

    def __post_init__(self) -> None:
        v = _scalar(self.d, "d")
        if math.isinf(v):
            raise ValueError(f"d (dollar dividend rate) must be finite or NaN (missing), got {v!r}")
        if v < 0.0:
            raise ValueError(f"d (dollar dividend rate) must be >= 0, got {v!r}")
        object.__setattr__(self, "d", v)


@dataclass(frozen=True, kw_only=True)
class StrikeSchedule:
    """Calendar strike schedule of a call: ``strikes[j]`` is in force from ``times[j]`` (years from
    valuation) until the next time (the last one until expiry). times[0] = 0, strictly increasing,
    finite (``route`` also requires every time < T); strikes finite > 0. Stored as tuples of Python
    floats (value type: compares by value)."""

    times: tuple[float, ...]
    strikes: tuple[float, ...]

    def __post_init__(self) -> None:
        t = as_float_array(self.times, "times")
        k = as_float_array(self.strikes, "strikes")
        if t.ndim != 1 or t.size == 0:
            raise ValueError(f"times must be a non-empty 1-d sequence, got {self.times!r}")
        if not np.all(np.isfinite(t)):
            raise ValueError(f"times must be finite (no NaN / inf), got {t.tolist()}")
        if t[0] != 0.0:
            raise ValueError(f"times[0] must be 0 (the strike in force at valuation), got {t[0]!r}")
        if np.any(np.diff(t) <= 0.0):
            raise ValueError(f"times must be strictly increasing, got {t.tolist()}")
        if k.ndim != 1 or k.shape != t.shape:
            raise ValueError(f"strikes must have one entry per time ({t.size}), got "
                             f"{self.strikes!r}")
        if not np.all(np.isfinite(k)) or np.any(k <= 0.0):
            raise ValueError(f"strikes must be finite and > 0, got {k.tolist()}")
        object.__setattr__(self, "times", tuple(float(x) for x in t))
        object.__setattr__(self, "strikes", tuple(float(x) for x in k))


@dataclass(frozen=True, kw_only=True)
class RouteCheck:
    """One inequality evaluated by ``route``: ``passed`` says whether it supports EUROPEAN_EXACT
    (or the perpetual closed form). lhs / rhs units depend on ``name`` (``RouteResult.units``)."""

    name: str
    lhs: float
    rhs: float
    t: float
    passed: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "lhs", float(self.lhs))
        object.__setattr__(self, "rhs", float(self.rhs))
        object.__setattr__(self, "t", float(self.t))
        object.__setattr__(self, "passed", bool(self.passed))


@dataclass(frozen=True, kw_only=True)
class RouteResult:
    """The router's decision: ``route`` (one of ROUTES), the option ``right``, the deciding
    ``rule`` code, a human-readable ``reason`` (citing the inequality values), every ``checks``
    entry evaluated, and ``units`` (read-only). No measure (a decision, not a price)."""

    route: str
    right: str
    rule: str
    reason: str
    checks: tuple[RouteCheck, ...]
    units: Mapping[str, str] = field(hash=False)

    def __post_init__(self) -> None:
        if self.route not in ROUTES:
            raise ValueError(f"route must be one of {ROUTES}, got {self.route!r}")
        object.__setattr__(self, "checks", tuple(self.checks))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))


# --------------------------------------------------------------------------------------------- #
# the router
# --------------------------------------------------------------------------------------------- #
class _Rates:
    """P(t, s) and 1 - P(t, s) from a flat rate or a pillar DiscountCurve (public API only)."""

    def __init__(self, r: float | None, curve: DiscountCurve | None) -> None:
        self.r, self.curve = r, curve

    def P(self, t: float, s: float) -> float:
        if self.curve is None:
            return math.exp(-self.r * (s - t))
        v = float(self.curve.fwd_df(t, s))
        if not math.isfinite(v):
            raise ValueError(f"curve gives a non-finite discount factor P({t:g}, {s:g}) = {v!r} "
                             "(missing pillar data)")
        return v

    def one_minus_P(self, t: float, s: float) -> float:
        """1 - P(t, s) without cancellation for short intervals."""
        if self.curve is None:
            return -math.expm1(-self.r * (s - t))
        return -math.expm1(math.log(self.P(t, s)))

    def pillars_before(self, T: float, start: float = 0.0) -> list[float]:
        """Pillar times p with start < p < T (none for a flat rate)."""
        if self.curve is None:
            return []
        return [float(p) for p in self.curve.times if start < p < T]


def _result(route_: str, right: str, rule: str, reason: str, checks: list) -> RouteResult:
    return RouteResult(route=route_, right=right, rule=rule, reason=reason, checks=tuple(checks),
                       units=_ROUTE_UNITS)


def _first_fail(checks: list) -> RouteCheck | None:
    return next((c for c in checks if not c.passed), None)


def _theorem2_checks(rates: _Rates, T: float, points: list[float], name: str = "theorem2"
                     ) -> list[RouteCheck]:
    """P(t, T) <= 1 at the given points (flat: decided on r >= 0 via approximations._call_gate)."""
    out = []
    for t in points:
        lhs = rates.P(t, T)
        ok = _call_gate(rates.r, 0.0) if rates.curve is None else lhs <= 1.0
        out.append(RouteCheck(name=name, lhs=lhs, rhs=1.0, t=t, passed=ok))
    return out


def _flat_carry(right: str, r: float, q: float) -> tuple[str, str, list]:
    """ME-26 flat gates (and the band regimes) through approximations._call_gate / _call_band."""
    if right == "call":
        band, gate, lhs, rhs = _call_band(r, q), _call_gate(r, q), q, min(r, 0.0)
        text = (f"call: q = {q:g} <= min(r, 0) = {rhs:g}" if gate else
                f"call: q = {q:g} > min(r, 0) = {rhs:g}")
    else:
        band, gate, lhs, rhs = _call_band(q, r), _call_gate(q, r), r, min(q, 0.0)
        text = (f"put: r = {r:g} <= min(q, 0) = {rhs:g}" if gate else
                f"put: r = {r:g} > min(q, 0) = {rhs:g}")
    if band:
        regime = "r < q < 0" if right == "call" else "q < r < 0"
        chk = RouteCheck(name="band", lhs=lhs, rhs=rhs, t=0.0, passed=False)
        return _NUM, "band", [chk, f"ME-26 band regime ({regime}: r = {r:g}, q = {q:g}): the "
                                   "exercise region is a bounded band; a numerical American "
                                   "engine is required"]
    chk = RouteCheck(name="me26_flat_gate", lhs=lhs, rhs=rhs, t=0.0, passed=gate)
    if gate:
        return _EX, "me26_flat_gate", [chk, f"ERRATA ME-26 flat gate holds ({text}): the European "
                                            "value dominates intrinsic at every date, American = "
                                            "European"]
    return _NUM, "me26_flat_gate", [chk, f"ERRATA ME-26 flat gate fails ({text}): early exercise "
                                         "cannot be ruled out"]


def _curve_carry(right: str, rates: _Rates, q: float, T: float) -> tuple[str, list]:
    points = [0.0] + rates.pillars_before(T)
    checks = []
    if right == "call":
        checks.append(RouteCheck(name="curve_carry_gate.q_nonpositive", lhs=q, rhs=0.0, t=0.0,
                                 passed=q <= 0.0))
        for t in points:
            v = rates.P(t, T) * math.exp(q * (T - t))
            checks.append(RouteCheck(name="curve_carry_gate", lhs=v, rhs=1.0, t=t, passed=v <= 1.0))
    else:
        for t in points:
            p = rates.P(t, T)
            checks.append(RouteCheck(name="curve_carry_gate.P", lhs=p, rhs=1.0, t=t,
                                     passed=p >= 1.0))
            v = p * math.exp(q * (T - t))
            checks.append(RouteCheck(name="curve_carry_gate", lhs=v, rhs=1.0, t=t, passed=v >= 1.0))
    return (_EX if _first_fail(checks) is None else _NUM), checks


def _describe(c: RouteCheck) -> str:
    return f"{c.name} at t = {c.t:g}: lhs {c.lhs:.10g} vs rhs {c.rhs:.10g}"


def route(right, K, T, *, r=None, curve=None, q=0.0, dividends=None,
          strike_schedule=None) -> RouteResult:
    """Decide whether an American option equals its European counterpart (Merton 1973 Theorem 2,
    Eqs. 11-13, ERRATA ME-06/07/08/16/26), needs a numerical American engine, or has a perpetual
    closed form. Pure: no pricing. See the module docstring for the rules, units and the input
    policy. Returns a ``RouteResult`` (route, right, rule, reason, checks, units)."""
    right = check_right(right)
    K = _finite(K, "K", lo=0.0, strict=True, what=" (strike, currency)")
    T = _scalar(T, "T")
    if math.isnan(T) or not T > 0.0:
        raise ValueError(f"T must be > 0 (years; finite, or math.inf for a perpetual), got {T!r}")
    q = _finite(q, "q", what=" (continuous dividend yield)")
    if (r is None) == (curve is None):
        raise ValueError("pass exactly one of r (a flat continuously compounded rate) or curve "
                         f"(a DiscountCurve), got {'both' if r is not None else 'neither'}")
    if r is not None:
        r = _finite(r, "r", what=" (flat continuously compounded rate)")
    elif not isinstance(curve, DiscountCurve):
        raise ValueError("curve must be a dlab.core.curves.DiscountCurve (pass a flat rate as "
                         f"r=), got {curve!r}")
    elif curve.kind == "flat":  # a flat curve object is its rate (same routes and rules as r=)
        r = curve.rate
        if not math.isfinite(r):
            raise ValueError(f"curve: the flat rate must be finite, got {r!r}")
        curve = None
    if dividends is not None and not isinstance(dividends, (DividendSchedule,
                                                            ConstantDollarDividend)):
        raise ValueError("dividends must be None, a DividendSchedule or a ConstantDollarDividend, "
                         f"got {dividends!r}")
    if dividends is not None and q != 0.0:
        raise ValueError("q must be 0 when dividends are given (a continuous yield and an "
                         f"explicit dividend model cannot be combined), got q = {q!r}")
    if strike_schedule is not None:
        if not isinstance(strike_schedule, StrikeSchedule):
            raise ValueError(f"strike_schedule must be None or a StrikeSchedule, got "
                             f"{strike_schedule!r}")
        if not strike_schedule.times[-1] < T:
            raise ValueError(f"strike_schedule times must all be < T = {T!r}, got "
                             f"{strike_schedule.times}")
    rates = _Rates(r, curve)

    # ---- dividends: relevant entries, missing data first (rule g) ----
    cdd = isinstance(dividends, ConstantDollarDividend)
    sched: list[tuple[float, float, float]] = []
    if isinstance(dividends, DividendSchedule):
        tex = dividends.times
        rel = tex <= T
        amts = dividends.amounts[rel]
        if np.any(np.isnan(amts)):
            bad = [float(x) for x in tex[rel][np.isnan(amts)]]
            return _result(_NUM, right, "dividend_data_missing",
                           f"dividend data missing: NaN amount at ex-date(s) {bad} in (0, T]; "
                           "early "
                           "exercise cannot be ruled out (route to a numerical engine once the "
                           "amounts are known)", [])
        sched = [(float(a), float(b), float(c)) for a, b, c in
                 zip(tex[rel], amts, dividends.pay_times[rel]) if b > 0.0]
    if cdd and math.isnan(dividends.d):
        return _result(_NUM, right, "dividend_data_missing",
                       "dividend data missing: ConstantDollarDividend d is NaN", [])
    d_flow = dividends.d if cdd else 0.0

    # ---- perpetual (rule f, T = inf) ----
    if math.isinf(T):
        return _route_perpetual(right, K, r, curve, q, sched, d_flow, strike_schedule)

    # ---- strike schedule (rule e) ----
    if strike_schedule is not None:
        if right == "put" or q != 0.0 or sched or d_flow > 0.0:
            return _result(_NUM, right, "strike_schedule_unsupported",
                           "a strike schedule is routed only for calls without payouts (Eq. 11; "
                           "q = 0, no dividends); early exercise cannot be ruled out", [])
        return _route_eq11(right, T, rates, strike_schedule)

    # ---- puts (rule f, finite T): the put gate; dividends only make waiting better ----
    if right == "put":
        if curve is None:
            route_, rule, (chk, text) = _flat_carry("put", r, q)
            if sched or d_flow > 0.0:
                text += " (cash dividends only raise the European put above intrinsic)"
            return _result(route_, right, rule, text, [chk])
        route_, checks = _curve_carry("put", rates, q, T)
        fail = _first_fail(checks)
        text = ("curve put gate holds: min_t P(t, T) >= 1 and min_t P(t, T) e^{q (T - t)} >= 1 at "
                "t in {0} U pillars" if fail is None else
                f"curve put gate fails ({_describe(fail)}): early exercise cannot be ruled out")
        return _result(route_, right, "curve_carry_gate", text, checks)

    # ---- calls ----
    if d_flow > 0.0:
        return _route_eq13(right, K, r, curve, d_flow)
    if sched:
        return _route_eq12(right, K, T, rates, sched)
    if q == 0.0:
        checks = _theorem2_checks(rates, T, [0.0] + rates.pillars_before(T))
        fail = _first_fail(checks)
        if fail is None:
            text = ("Theorem 2: no payouts and P(t, T) <= 1 for every t in [0, T) "
                    + ("(r >= 0)" if curve is None else "(checked at t in {0} U pillars)")
                    + ": American call = European")
            return _result(_EX, right, "theorem2", text, checks)
        text = (f"Theorem 2 needs max_t P(t, T) <= 1 (ERRATA ME-08, ME-16); it fails: "
                + (f"flat r = {r:g} < 0" if curve is None else _describe(fail))
                + ": early exercise cannot be ruled out")
        return _result(_NUM, right, "theorem2", text, checks)
    if curve is None:
        route_, rule, (chk, text) = _flat_carry("call", r, q)
        return _result(route_, right, rule, text, [chk])
    route_, checks = _curve_carry("call", rates, q, T)
    fail = _first_fail(checks)
    text = ("curve call gate holds: q <= 0 and max_t P(t, T) e^{q (T - t)} <= 1 at t in {0} U "
            "pillars" if fail is None else
            f"curve call gate fails ({_describe(fail)}): early exercise cannot be ruled out")
    return _result(route_, right, "curve_carry_gate", text, checks)


def _route_eq12(right: str, K: float, T: float, rates: _Rates,
                sched: list[tuple[float, float, float]]) -> RouteResult:
    ex_times = [t for t, _, _ in sched]
    t_last = ex_times[-1]
    points = sorted({0.0, *ex_times, *rates.pillars_before(t_last)})
    checks = []
    for t in points:
        at_ex = t in ex_times     # evaluated just before the ex-date: its dividend still to come
        lhs = 0.0
        for tj, D, pay in sched:
            if (tj >= t) if at_ex else (tj > t):
                lhs += D * rates.P(t, pay)
        rhs = K * rates.one_minus_P(t, T)
        checks.append(RouteCheck(name="eq12", lhs=lhs, rhs=rhs, t=t, passed=lhs < rhs))
    checks += _theorem2_checks(rates, T, [t_last] + rates.pillars_before(T, start=t_last))
    fail = _first_fail(checks)
    if fail is None:
        return _result(_EX, right, "eq12",
                       f"Eq. 12 holds at t = 0 and just before every ex-date ({len(ex_times)} "
                       "dividend(s); ERRATA ME-06), and Theorem 2 after the last one: American "
                       "call = European", checks)
    if fail.name == "eq12":
        where = "at valuation" if fail.t == 0.0 else (
            f"just before the ex-date t = {fail.t:g}" if fail.t in ex_times
            else f"at t = {fail.t:g}")
        text = (f"Eq. 12 fails {where}: PV of the dividends still to come {fail.lhs:.10g} >= "
                f"K (1 - P(t, T)) = {fail.rhs:.10g} (ERRATA ME-06: checked before every ex-date); "
                "early exercise to capture the dividend cannot be ruled out")
    else:
        text = (f"Theorem 2 fails after the last ex-date ({_describe(fail)}; ERRATA ME-08): early "
                "exercise cannot be ruled out")
    return _result(_NUM, right, "eq12", text, checks)


def _route_eq13(right: str, K: float, r: float | None, curve: DiscountCurve | None,
                d: float) -> RouteResult:
    if curve is not None:
        return _result(_NUM, right, "eq13_curve_not_supported",
                       "Eq. 13 (K > d/r) is a flat-rate result; with a pillar curve the constant "
                       "dollar dividend is routed to a numerical engine", [])
    if not r > 0.0:
        chk = RouteCheck(name="eq13.r_positive", lhs=r, rhs=0.0, t=0.0, passed=False)
        return _result(_NUM, right, "eq13",
                       f"Eq. 13 needs r > 0 (got r = {r:g}): with a dividend flow d = {d:g} early "
                       "exercise cannot be ruled out", [chk])
    chk = RouteCheck(name="eq13", lhs=K, rhs=d / r, t=0.0, passed=K > d / r)
    if chk.passed:
        return _result(_EX, right, "eq13",
                       f"Eq. 13 holds: K = {K:g} > d / r = {d / r:.10g} (M10): American call = "
                       "European", [chk])
    return _result(_NUM, right, "eq13",
                   f"Eq. 13 fails: K = {K:g} <= d / r = {d / r:.10g}: early exercise cannot be "
                   "ruled out", [chk])


def _route_eq11(right: str, T: float, rates: _Rates, sched: StrikeSchedule) -> RouteResult:
    times = sched.times + (T,)
    ks = sched.strikes
    checks = []
    for j in range(len(ks) - 1):
        t1, t2 = times[j + 1], times[j + 2]
        lhs, rhs = ks[j] / ks[j + 1], rates.P(t1, t2)
        checks.append(RouteCheck(name="eq11", lhs=lhs, rhs=rhs, t=t1, passed=lhs > rhs))
    checks += _theorem2_checks(rates, T, [0.0] + rates.pillars_before(T))
    if rates.curve is not None:  # holding to each switch must dominate exercise inside it
        for j in range(len(ks) - 1):
            a, b = times[j], times[j + 1]
            checks += _theorem2_checks(rates, b, [a] + rates.pillars_before(b, start=a),
                                       name="theorem2.interval")
    fail = _first_fail(checks)
    if fail is None:
        return _result(_EX, right, "eq11",
                       "Eq. 11 holds at every strike change (calendar strikes, ERRATA ME-07: "
                       "K_j / K_{j+1} > P(t_{j+1}, t_{j+2})) and Theorem 2 holds: American call = "
                       "European", checks)
    return _result(_NUM, right, "eq11",
                   f"Eq. 11 / Theorem 2 fails ({_describe(fail)}): early exercise cannot be "
                   "ruled out", checks)


def _route_perpetual(right, K, r, curve, q, sched, d_flow, strike_schedule) -> RouteResult:
    if strike_schedule is not None or curve is not None:
        what = "a strike schedule" if strike_schedule is not None else "a pillar curve"
        return _result(_NUM, right, "perpetual_numerical",
                       f"T = inf with {what}: no perpetual closed form is routed", [])
    pos = RouteCheck(name="perpetual.r_positive", lhs=r, rhs=0.0, t=0.0, passed=r > 0.0)
    if right == "put":
        if sched or d_flow > 0.0:
            return _result(_NUM, right, "perpetual_numerical",
                           "perpetual put with dividends: no closed form is routed", [])
        if not pos.passed:
            return _result(_NUM, right, "perpetual_put",
                           f"perpetual put needs r > 0 for a finite optimal boundary (r = {r:g})",
                           [pos])
        form = ("Eq. 52 (perpetuals.perpetual_american_put)" if q == 0.0 else
                "the [X] generalized-root perpetual put (perpetuals.perpetual_american_put_q)")
        return _result(_PERP, right, "perpetual_put", f"T = inf put, r > 0: {form}", [pos])
    if sched:
        return _result(_NUM, right, "perpetual_numerical",
                       "perpetual call with discrete dividends: no closed form is routed", [])
    if d_flow > 0.0:
        if not pos.passed:
            return _result(_NUM, right, "eq46", f"Eq. 46 needs r > 0 (r = {r:g})", [pos])
        chk = RouteCheck(name="eq46", lhs=K, rhs=d_flow / r, t=0.0, passed=K > d_flow / r)
        if chk.passed:
            return _result(_PERP, right, "eq46",
                           f"T = inf call with dividend flow d: K = {K:g} > d / r = "
                           f"{d_flow / r:.10g} (Eq. 13): Eq. 46 "
                           "(perpetuals.perpetual_call_constant_dividend)", [pos, chk])
        return _result(_NUM, right, "eq46",
                       f"K = {K:g} <= d / r = {d_flow / r:.10g}: Eq. 46 does not apply (early "
                       "exercise is optimal somewhere)", [pos, chk])
    if q != 0.0:
        return _result(_NUM, right, "perpetual_numerical",
                       f"perpetual call with q = {q:g}: the [X] closed form is deferred (contract "
                       "§13)", [])
    if not pos.passed:
        return _result(_NUM, right, "theorem3",
                       f"Theorem 3 (perpetual call worth S) needs P(inf) = 0, i.e. r > 0 "
                       f"(r = {r:g})", [pos])
    return _result(_PERP, right, "theorem3",
                   "T = inf call without payouts, r > 0: Theorem 3, the value is S", [pos])


# --------------------------------------------------------------------------------------------- #
# free-boundary conditions (Eqs. 44, 44a, 44b, 45)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class FreeBoundaryConditions:
    """Value-matching / smooth-pasting specification of an American free boundary (Merton 1973
    Eqs. 44a, 44b, 45; PDE 44 with dividend flow D(S) = q S + d). A specification, not a price:
    units only, no measure. See the module docstring."""

    right: str
    K: float
    r: float
    sigma: float
    q: float = 0.0
    d: float = 0.0

    def __post_init__(self) -> None:
        check_right(self.right)
        object.__setattr__(self, "K", _finite(self.K, "K", lo=0.0, strict=True))
        object.__setattr__(self, "r", _finite(self.r, "r"))
        object.__setattr__(self, "sigma", _finite(self.sigma, "sigma", lo=0.0))
        object.__setattr__(self, "q", _finite(self.q, "q"))
        object.__setattr__(self, "d", _finite(self.d, "d", lo=0.0, what=" (currency per year)"))

    @property
    def _w(self) -> float:
        return 1.0 if self.right == "call" else -1.0

    @property
    def exercise_side(self) -> str:
        """Where the exercise region lies relative to C[tau]: "above" (call), "below" (put)."""
        return "above" if self.right == "call" else "below"

    @property
    def value_matching(self) -> str:
        return ("Eq. 44a value matching: V(C[tau], tau) = "
                + ("C[tau] - K (call)" if self.right == "call" else "K - C[tau] (put)")
                + " at the free boundary")

    @property
    def smooth_pasting(self) -> str:
        return ("Eq. 44b high contact (smooth pasting): dV/dS(C[tau], tau) = "
                + ("+1 (call)" if self.right == "call" else "-1 (put)")
                + "; a theorem implied by the optimality condition Eq. 45 (Merton footnote 60)")

    @property
    def boundary_note(self) -> str:
        return "C[tau] does not depend on the current S (Merton footnote 60 / Eq. 45)"

    @property
    def units(self) -> Mapping[str, str]:
        return _FB_UNITS

    def intrinsic(self, S: Any) -> Any:
        """Exercise value max(+/-(S - K), 0) (R1: a scalar gives a float)."""
        a = as_float_array(S, "S")
        return to_output(np.maximum(self._w * (a - self.K), 0.0), a.ndim == 0)

    def pde_residual(self, S: Any, V: Any, V_S: Any, V_SS: Any, V_tau: Any) -> Any:
        """1/2 sigma^2 S^2 V_SS + (r S - q S - d) V_S - r V - V_tau (Eq. 44; currency per year).
        Inputs broadcast; all 0-d gives a float (R1)."""
        args = {n: as_float_array(x, n) for n, x in
                (("S", S), ("V", V), ("V_S", V_S), ("V_SS", V_SS), ("V_tau", V_tau))}
        s, v, vs, vss, vt = np.broadcast_arrays(*args.values())
        res = (0.5 * self.sigma**2 * s * s * vss + (self.r * s - self.q * s - self.d) * vs
               - self.r * v - vt)
        return to_output(res, all_scalar(S, V, V_S, V_SS, V_tau))

    def residuals(self, S_grid: Any, V: Any, boundary: Any) -> tuple[float, float]:
        """(value matching, smooth pasting) at the boundary C = ``boundary`` for values ``V`` on
        the strictly increasing ``S_grid``: V(C) by linear interpolation minus +/-(C - K), and the
        one-sided continuation-side slope at C (put: to the first node above C; call: from the last
        node below C) minus +/-1."""
        x = as_float_array(S_grid, "S_grid")
        v = as_float_array(V, "V")
        if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)) or np.any(np.diff(x) <= 0):
            raise ValueError("S_grid must be a finite, strictly increasing 1-d grid of >= 2 nodes")
        if v.shape != x.shape:
            raise ValueError(f"V must have the shape of S_grid {x.shape}, got {v.shape}")
        C = _finite(boundary, "boundary")
        if not x[0] <= C <= x[-1]:
            raise ValueError(f"boundary {C!r} lies outside S_grid [{x[0]!r}, {x[-1]!r}]")
        vc = float(np.interp(C, x, v))
        vm = vc - self._w * (C - self.K)
        if self.right == "put":   # continuation region S > C
            i = int(np.searchsorted(x, C, side="right"))
            if i >= x.size:
                raise ValueError(f"boundary {C!r}: no continuation-side grid node above it")
            slope = (v[i] - vc) / (x[i] - C)
        else:                     # continuation region S < C
            i = int(np.searchsorted(x, C, side="left")) - 1
            if i < 0:
                raise ValueError(f"boundary {C!r}: no continuation-side grid node below it")
            slope = (vc - v[i]) / (C - x[i])
        return float(vm), float(slope - self._w)


# --------------------------------------------------------------------------------------------- #
# escrowed-dividend CRR lattice
# --------------------------------------------------------------------------------------------- #
def escrowed_binomial_price(S, K, T, r, sigma, right="call", style="american", *,
                            dividends: DividendSchedule, steps=2001) -> PricingResult:
    """European / American option on a stock paying known cash dividends: CRR tree on the escrowed
    spot S~ = S - PV(dividends going ex in (0, T]) with the remaining dividends added back to the
    exercise value (contract §7.3). Flat r, scalars only, no Greeks. ``measure = "Q"``,
    ``model_id = "binomial:crr_escrowed"``; ``diagnostics``: steps, escrowed_spot, n_dividends,
    pv_dividends, dt. See the module docstring for the node conventions and the input policy."""
    check_right(right)
    check_style(style)
    if not isinstance(dividends, DividendSchedule):
        raise ValueError("dividends must be a dlab.core.curves.DividendSchedule, got "
                         f"{dividends!r}")
    steps = _check_count("steps", steps, 1)
    S = _scalar(S, "S")
    K = _finite(K, "K", lo=0.0, strict=True, what=" (strike, currency)")
    T = _finite(T, "T", lo=0.0, strict=True, what=" (years)")
    r = _scalar(r, "r")
    sigma = _scalar(sigma, "sigma")
    for name, v in (("S", S), ("r", r), ("sigma", sigma)):
        if math.isinf(v):
            raise ValueError(f"{name} must be finite or NaN, got {v!r}")
    if S <= 0.0:
        raise ValueError(f"S must be > 0, got {S!r}")
    if sigma <= 0.0:
        raise ValueError(f"sigma must be > 0 for the escrowed lattice, got {sigma!r}")
    rel = dividends.times <= T                    # ex-dates in (0, T] (times > 0 by construction)
    tex = [float(x) for x in dividends.times[rel]]
    amt = [float(x) for x in dividends.amounts[rel]]
    pay = [float(x) for x in dividends.pay_times[rel]]
    diag: dict[str, Any] = {"model": "binomial_crr_escrowed", "steps": steps,
                            "n_dividends": len(tex), "escrowed_spot": math.nan,
                            "pv_dividends": math.nan}
    if any(math.isnan(a) for a in amt):
        diag["error"] = ("dividend data missing: NaN amount at ex-date(s) "
                         f"{[t for t, a in zip(tex, amt) if math.isnan(a)]}; price is NaN")
        return _escrow_result(math.nan, diag)
    if math.isnan(S) or math.isnan(r) or math.isnan(sigma):
        diag["note"] = "NaN input (S, r or sigma): price is NaN"
        return _escrow_result(math.nan, diag)
    pv = 0.0
    for D, tp in zip(amt, pay):
        pv += D * math.exp(-r * tp)
    St = S - pv
    if not St > 0.0:
        raise ValueError(f"dividends: the PV of the dividends going ex in (0, T] ({pv!r}) reaches "
                         f"the spot S = {S!r}; the escrowed spot would be <= 0")
    dt, u, d, p = _crr_params(T, r, 0.0, sigma, steps)   # ValueError outside the CRR band
    diag.update(escrowed_spot=float(St), pv_dividends=float(pv), dt=float(dt))
    w = 1.0 if right == "call" else -1.0
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    V = np.maximum(w * (St * u**j * d ** (steps - j) - K), 0.0)
    american = style == "american"
    if american and tex:
        t_nodes = np.arange(steps) * dt
        pv_rem = np.zeros(steps)
        for te, D, tp in zip(tex, amt, pay):  # still to be paid at node i iff te > t_i + 1e-15
            pv_rem += np.where(te > t_nodes + _EX_EPS, D * np.exp(-r * (tp - t_nodes)), 0.0)
    else:
        pv_rem = None
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            Si = St * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
            add = 0.0 if pv_rem is None else pv_rem[i]
            V = np.maximum(V, w * (Si + add - K))
    return _escrow_result(float(V[0]), diag)


def _escrow_result(px: float, diag: dict) -> PricingResult:
    return PricingResult(float(px), None, diagnostics=diag, measure="Q",
                         model_id="binomial:crr_escrowed")
