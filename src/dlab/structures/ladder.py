"""Quote-ladder pricing of defined-outcome packages: QuoteLadder and LadderPricer (Phase 6 B9).

Purpose
    Price the four FLEX legs of a buffer / cap structure off a ladder of quoted European call prices
    of ONE expiry instead of a vol model (SPEC_DEFINED_OUTCOME_STRUCTURES §5.2; catalog DO.C03,
    DO.C07, DO.C14; plan §4 Phase 6 "PCHIP + dense convexity check; deep leg priced by parity").
    ``QuoteLadder`` is the data object: node calls refused for static arbitrage at the nodes and in
    the interpolant, a PCHIP on call prices, parity puts, the deep-put bounds and no extrapolation.
    ``LadderPricer`` wraps it as a ``PackagePricer`` of kind "quotes" so ``roll.solve_plug``,
    ``mark.mark_structure``, ``bridge.price_structure``, ``scenarios.structure_scenario_grid`` and
    ``sensitivity.compare_engines`` take it unchanged; off the quote state it is BS sticky-strike at
    the frozen ladder implied vols sigma_L(K).

Equations (S = spot, DQ = e^{-qT}, DF = e^{-rT}, nodes K_1 < ... < K_n, n >= 3)
    Node battery (QL2; [M])   ``dlab.diagnostics.check_chain(S, K, T, calls=C, r, q, call_bid,
        call_ask, policy=TolerancePolicy(mode="market"), measure="traded")`` (imported inside the
        constructor): every ERROR finding refuses the ladder (B1.nonneg, B3.call_lower,
        B7.call_upper, B6.call_monotone, B11.call_slope, B10.call_convex; ERRATA ME-11, ME-15).
    Interpolant (QL3; [X], exact)   C_L = ``scipy.interpolate.PchipInterpolator(K, C)``
        (Fritsch-Butland PCHIP, monotone-preserving but neither convexity- nor slope-preserving:
        ERRATA DO-20, DO-28). On [K_i, K_{i+1}] (h_i, local coefficients of the piecewise cubic
        f = y_i + m_i t + c2 t^2 + c3 t^3): f'' is linear, so its extremes are the ends
        f''(K_i+) = 2 c2 = (6 d_i - 4 m_i - 2 m_{i+1})/h_i and f''(K_{i+1}-) = 2 c2 + 6 c3 h_i =
        (-6 d_i + 2 m_i + 4 m_{i+1})/h_i (d_i the secant, m the node slopes); f' is quadratic, so
        its extremes are the ends and the vertex t* = -c2/(3 c3) when 0 < t* < h_i. With
        tol_i = max(1e-6 S, 1/2 max(hs_i, hs_{i+1})) (hs = (ask - bid)/2, 0 without quotes) an
        interval fails
            interp.slope      when min f' + DF < -tol_i / h_i     (dC/dK >= -e^{-rT}, Merton Thm 5)
            interp.convexity  when min f'' h_i^2 < -tol_i         (C convex in K, Thm 4)
            interp.monotone   when max f' > tol_i / h_i           (C non-increasing in K, Eq. 6)
        The check uses the coefficients of the interpolant that prices (exact; no sampling). A
        dense-grid confirmation (DENSE_POINTS per interval) is recorded in diagnostics only
        (it never decides); the same grid and C_L on it form the ``interpolated`` field.
    Refusal (QL3 precedence)   ``LadderArbitrageError.check_id`` is the first failure in the
        order: the node battery (``check_chain`` finding order), then interp.slope,
        interp.convexity, interp.monotone; ``at_K`` / ``magnitude`` / ``tol`` / ``threshold`` /
        ``unit`` refer to that check's worst entry; ``report`` lists EVERY failure (node findings
        first, then the interpolant checks in the precedence, intervals ascending), so the outcome
        never depends on evaluation order.
    Parity puts   P_L(K) = C_L(K) - S DQ + K DF.
    Deep leg (QL4; ERRATA DO-14, DO-26)   role "deep" with K_d < K_min: C(K_d) = S DQ - K_d DF (the
        forward intrinsic: a NEGLIGIBLE DEEP PUT, an assumption, labelled), sigma_L = 0. The deep
        put's arbitrage bounds from put convexity on [0, K_1] with P(0) = 0:
            [max(0, P_1 + (K_d - K_1)(P_2 - P_1)/(K_2 - K_1)), (K_d / K_1) P_1]   (node puts by parity)
        recorded by ``pricing.deep_leg_check`` (kind "quotes"), with ``bounds_exceed_tolerance``
        when the upper bound exceeds DEEP_LEG_ATOL (record, never refuse: owner question 14c).
    No extrapolation (QL4)   C_L(K) / P_L(K) / sigma_L(K) outside [K_min, K_max] raise ValueError
        naming K and the range; the deep leg below K_min is the only exception.
    Sticky strike ([H]; QL5)   sigma_L(K) = ``dlab.vol.implied_vol`` of C_L(K) at the quote state
        (frozen); every state (spot, r, q, T) other than the ladder's prices
        ``dlab.greeks.bsm.price(S', K, T', r', sigma_L(K), q', right)``. At the quote state the
        price is C_L / P_L itself and BS at sigma_L reproduces it (to the implied-vol round trip,
        about 1e-13 S).

Labels (QL5; contract §0.5)
    QuoteLadder (mixed ``measures``): strikes, calls, call_bid, call_ask (nodes) ("traded",);
    node_derivatives and interpolated (values of the interpolant: ``call`` / ``put``)
    ("Q-model-free",); model_id "quote_ladder:pchip".
    LadderPricer, its ``pricer_spec()`` and every result that flows through the PackagePricer seam
    (RollResult, MarkResult, blotter, exposure scenario grids, structure surfaces) carry ONE label,
    "Q-model:quote_ladder_sticky_strike" with model_id "quote_ladder:pchip:sticky_strike", at
    EVERY state: the ``pricer_spec()`` callable is BS sticky-strike at sigma_L (vol_basis "bs_iv",
    vega_kind "sigma"), which reproduces the ladder prices at the quote state and is what exposure
    revalues at bumped S, sigma and tau; the ladder Greeks are BS sticky-strike Greeks [H].
    ``LadderPricer.diagnostics["quote_state"]`` says whether spot / r / q / T still equal the
    ladder's. Mixed price / Greek labels at the seam need Phase 4 type changes (deferred, §14).

Units
    Strikes, spots, prices, bounds, tolerances tol_i and the convexity magnitude f'' h^2: currency
    per share. Node slopes, f', the slope / monotone magnitudes and thresholds (tol_i / h_i):
    currency per currency of strike (dimensionless). r, q: continuous annual decimals; T: ACT/365F
    years; sigma_L: annualized decimal (per 1.00). Node-battery magnitudes and tolerances: the
    ``check_chain`` finding's own unit (``unit`` in each report entry).

Sources: Phase 6 interface contract §10 (QL1-QL6), §0.5, §13.4; SPEC_DEFINED_OUTCOME_STRUCTURES §1.2
    (sticky strike), §3.2 (deep leg), §3.4, §5.2 (QuoteLadder, LadderPricer kind "quotes"), §5.5,
    §6.1 (rational bounds on any user ladder; no extrapolation), §6.3, §8 Phases 2-3, §9 item 10;
    specs/COMPONENT_CATALOG.md DO.C03, DO.C07, DO.C14; IMPLEMENTATION_PLAN §4 Phase 6; Phase 4
    contract S5-S7, S9-S12; ERRATA DO-03, DO-06, DO-12, DO-14, DO-15, DO-17, DO-20, DO-21, DO-26,
    DO-28, GP-27, ME-11, ME-15.

Tags: [M] QuoteLadder / LadderPricer; [X] the exact interpolant check, ``deep_put_bounds``,
    ``QuoteLadder.from_snapshot``; [H] sticky-strike Greeks and off-state pricing.

Limitations
    * One expiry per ladder; European calls only (puts by parity); one constant r, q (multi-expiry
      (K, T) ladders and calibrated surfaces are Phase 7).
    * The interpolant refusal is GLOBAL over the whole ladder (owner question 14b): a realistic
      deep-ITM node-clean ladder (e.g. 0.5-1.5 L at 5%) is refused although the solve only uses
      the region above K_b. PCHIP is not convexity-preserving; convexity-preserving interpolants
      are deferred.
    * The deep leg below K_min rests on a negligible deep put: its bounds are recorded and flagged
      (the upper bound exceeds DEEP_LEG_ATOL for every mock ladder starting above about 0.3 L),
      never refused. Its sigma_L is 0, so a negative absolute vol shock of an exposure scenario
      grid makes that leg's cells NaN (the Phase 3 no-floor rule).
    * Off the quote state the prices and all Greeks are BS sticky-strike at the frozen sigma_L
      [H]: no smile dynamics, no re-interpolation. The seam carries one sticky-strike label even
      at the quote state, where the prices are the model-free interpolated values.
    * ``LadderArbitrageError.tol`` is in price units for the interpolant checks (tol_i; the slope
      and monotone thresholds tol_i / h_i are in ``threshold``) and in the finding's unit for the
      node battery (``check_chain``'s ``tol_used``).
    * ``leg_bump_jacobian`` and ``cap_curve`` stay BS-marks only (they take VolMarks; a
      LadderPricer is not one and is refused there).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.interpolate import PchipInterpolator

from .._util.arrays import as_float_array, to_output
from ..core.result import PricingResult
from ..exposure.pricing import PricerSpec
from ..greeks import bsm as _bsm
from ..vol.implied import implied_vol
from ._schema import CLOCK_ATOL, DEEP_LEG_ATOL, LEG_ROLES, UNITS, StructureError
from .definitions import _real
from .marks import _strikes as _strike_input

__all__ = ("QuoteLadder", "LadderPricer", "LadderArbitrageError")

#: label of the ladder nodes (quotes) and of the interpolated values (QL5)
NODE_LABEL = "traded"
INTERP_LABEL = "Q-model-free"
#: the one label of LadderPricer, its pricer_spec() and every seam output (QL5)
LADDER_MEASURE = "Q-model:quote_ladder_sticky_strike"
LADDER_MODEL_ID = "quote_ladder:pchip:sticky_strike"
#: model id of the QuoteLadder data object (interpolated values)
QUOTE_LADDER_MODEL_ID = "quote_ladder:pchip"
#: the interpolant-check tolerance floor tol_i >= INTERP_REL_TOL x S (QL3)
INTERP_REL_TOL = 1e-6
#: points per interval of the dense-grid confirmation (diagnostics only)
DENSE_POINTS = 20
#: interpolant checks in the QL3 precedence (after the node battery)
INTERP_CHECKS = ("interp.slope", "interp.convexity", "interp.monotone")
#: implied-vol codes whose sigma reproduces the price (finite); every other code gives NaN
_SIGMA_OK = ("ok", "low_vega", "at_lower_bound")
_MIN_NODES = 3
_RIGHTS = ("call", "put")
_REPORT_KEYS = ("check_id", "interval", "K", "magnitude", "tol")


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ro(a: Any) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


# --------------------------------------------------------------------------------------------- #
# the typed refusal (real since the G0 stub; threshold / unit added at G9, keyword-only)
# --------------------------------------------------------------------------------------------- #
def _plain(x: Any) -> Any:
    """Picklable deep copy of mappings and sequences (MappingProxyType does not pickle)."""
    if isinstance(x, Mapping):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_plain(v) for v in x)
    return x


def _ro_entry(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(entry, Mapping):
        raise ValueError(f"report entries must be mappings, got {type(entry).__name__}")
    missing = [k for k in _REPORT_KEYS if k not in entry]
    if missing:
        raise ValueError(f"report entry is missing the keys {missing}")
    return MappingProxyType(dict(entry))


class LadderArbitrageError(StructureError):
    """A quote ladder refused for arbitrage at its nodes or in its interpolant (contract QL2, QL3).

    ``check_id`` is the first failing check in the QL3 precedence (node battery in ``check_chain``
    order, then "interp.slope", "interp.convexity", "interp.monotone"); ``at_K``, ``magnitude``
    (positive violation size in ``unit``), ``threshold`` (the refusal threshold in ``unit``) and
    ``tol`` (the tolerance: price units tol_i for the interpolant checks, the finding's unit for
    the node battery) refer to its worst entry; ``report`` lists every failure as a read-only
    mapping with at least the keys check_id, interval, K, magnitude, tol (the ladder adds
    threshold, unit, value, at_K, K_interval, source). Attributes are keywords, numeric ones
    Python floats; the exception pickles (``StructureError`` protocol)."""

    def __init__(self, *, check_id: str, at_K: float, magnitude: float, tol: float,
                 report: Sequence[Mapping[str, Any]] = (), threshold: float | None = None,
                 unit: str | None = None) -> None:
        if not isinstance(check_id, str) or not check_id:
            raise ValueError(f"check_id must be a non-empty str, got {check_id!r}")
        self.check_id = check_id
        self.at_K = float(at_K)
        self.magnitude = float(magnitude)
        self.tol = float(tol)
        self.threshold = self.tol if threshold is None else float(threshold)
        self.unit = "currency" if unit is None else str(unit)
        self.report = tuple(_ro_entry(e) for e in report)
        msg = (f"quote ladder refused: {check_id} at K = {self.at_K:.10g} (violation "
               f"{self.magnitude:.6g} {self.unit} > threshold {self.threshold:.6g}; tolerance "
               f"{self.tol:.6g}); {len(self.report)} failure(s) reported (ERRATA DO-20, DO-28)")
        self._store(msg, check_id=check_id, at_K=self.at_K, magnitude=self.magnitude,
                    tol=self.tol, report=tuple(_plain(dict(e)) for e in self.report),
                    threshold=self.threshold, unit=self.unit)


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _node_array(x: Any, name: str) -> np.ndarray:
    a = as_float_array(x, name)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite (no NaN or +/-inf at a ladder node), got "
                         f"{_short(a.tolist())}")
    return np.array(a, dtype=np.float64, copy=True)


def _ladder_inputs(obj: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    K = _node_array(obj.strikes, "strikes")
    if K.size < _MIN_NODES:
        raise ValueError(f"strikes must hold at least {_MIN_NODES} nodes (a ladder), got "
                         f"{K.size}")
    if not np.all(K > 0.0):
        raise ValueError(f"strikes must be > 0 (currency per share), got {_short(K.tolist())}")
    if not np.all(np.diff(K) > 0.0):
        raise ValueError(f"strikes must be strictly increasing, got {_short(K.tolist())}")
    C = _node_array(obj.calls, "calls")
    if C.shape != K.shape:
        raise ValueError(f"calls must have the shape of strikes {K.shape}, got {C.shape}")
    if not np.all(C >= 0.0):
        raise ValueError(f"calls must be >= 0 (call prices, currency per share), got "
                         f"{_short(C.tolist())}")
    bid, ask = obj.call_bid, obj.call_ask
    if (bid is None) != (ask is None):
        raise ValueError("call_bid and call_ask must be given together (both or neither), got "
                         f"call_bid {'None' if bid is None else 'given'} and call_ask "
                         f"{'None' if ask is None else 'given'}")
    if bid is None:
        return K, C, None, None
    B = _node_array(bid, "call_bid")
    A = _node_array(ask, "call_ask")
    for arr, nm in ((B, "call_bid"), (A, "call_ask")):
        if arr.shape != K.shape:
            raise ValueError(f"{nm} must have the shape of strikes {K.shape}, got {arr.shape}")
    if not np.all(B >= 0.0):
        raise ValueError(f"call_bid must be >= 0, got {_short(B.tolist())}")
    if not np.all(A >= B):
        raise ValueError(f"call_ask must be >= call_bid at every node, got bid "
                         f"{_short(B.tolist())} and ask {_short(A.tolist())}")
    return K, C, B, A


def _check_name(x: Any, what: str) -> str:
    if not (isinstance(x, str) and x.strip()):
        raise ValueError(f"{what} must be a non-empty string, got {_short(x)}")
    return x


def _check_right(right: Any) -> str:
    if not (isinstance(right, str) and right in _RIGHTS):
        raise ValueError(f"right must be 'call' or 'put' (one scalar right per call), got "
                         f"{_short(right)}")
    return right


def _check_role(role: Any) -> str | None:
    if role is None:
        return None
    if not (isinstance(role, str) and role in LEG_ROLES):
        raise ValueError(f"role must be one of {LEG_ROLES} or None, got {_short(role)}")
    return role


# --------------------------------------------------------------------------------------------- #
# the exact interpolant check (QL3)
# --------------------------------------------------------------------------------------------- #
def _interval_extremes(pchip: PchipInterpolator) -> dict[str, np.ndarray]:
    """Exact per-interval extremes of f'' (ends) and f' (ends and vertex) from the coefficients of
    the piecewise cubic that prices (``PPoly.c``: c3, c2, m, y per interval)."""
    x = np.asarray(pchip.x, dtype=np.float64)
    c3, c2, m0 = (np.asarray(pchip.c[j], dtype=np.float64) for j in range(3))
    h = np.diff(x)
    f2l = 2.0 * c2
    f2r = 2.0 * c2 + 6.0 * c3 * h
    m1 = m0 + h * (2.0 * c2 + 3.0 * c3 * h)                   # f' at the right end
    with np.errstate(divide="ignore", invalid="ignore"):
        ts = np.where(c3 != 0.0, -c2 / (3.0 * c3), np.nan)
    inside = (c3 != 0.0) & (ts > 0.0) & (ts < h)
    ts = np.where(inside, ts, 0.0)
    fv = m0 + ts * (2.0 * c2 + 3.0 * c3 * ts)                 # f' at the vertex
    cand = np.stack([m0, m1, fv])
    where = np.stack([x[:-1], x[1:], x[:-1] + ts])
    lo = np.where(inside, cand[2], np.inf)
    hi = np.where(inside, cand[2], -np.inf)
    cmin = np.stack([cand[0], cand[1], lo])
    cmax = np.stack([cand[0], cand[1], hi])
    jmin = np.argmin(cmin, axis=0)                            # first minimum: left, right, vertex
    jmax = np.argmax(cmax, axis=0)
    cols = np.arange(h.size)
    min_f2 = np.minimum(f2l, f2r)
    return {"K_left": x[:-1], "K_right": x[1:], "h": h, "f2_left": f2l, "f2_right": f2r,
            "min_f2": min_f2, "min_f2_h2": min_f2 * h * h,
            "at_K_min_f2": np.where(f2l <= f2r, x[:-1], x[1:]),
            "fp_min": cmin[jmin, cols], "at_K_fp_min": where[jmin, cols],
            "fp_max": cmax[jmax, cols], "at_K_fp_max": where[jmax, cols],
            "node_derivatives": np.append(m0, m1[-1])}


def _interp_failures(ex: Mapping[str, np.ndarray], tol: np.ndarray, DF: float
                     ) -> list[dict[str, Any]]:
    """Every failing (check, interval) in the QL3 precedence, intervals ascending."""
    h = ex["h"]
    thr = tol / h
    slope = ex["fp_min"] + DF
    rows: dict[str, list[dict[str, Any]]] = {c: [] for c in INTERP_CHECKS}

    def row(cid: str, i: int, at: float, value: float, threshold: float, unit: str
            ) -> dict[str, Any]:
        return {"check_id": cid, "interval": int(i), "K": float(at),
                "magnitude": float(abs(value)), "tol": float(tol[i]),
                "threshold": float(threshold), "unit": unit, "value": float(value),
                "at_K": float(at), "K_interval": (float(ex["K_left"][i]), float(ex["K_right"][i])),
                "source": "interpolant"}

    for i in range(h.size):
        if slope[i] < -thr[i]:
            rows["interp.slope"].append(row("interp.slope", i, ex["at_K_fp_min"][i], slope[i],
                                            thr[i], "slope"))
        if ex["min_f2_h2"][i] < -tol[i]:
            rows["interp.convexity"].append(row("interp.convexity", i, ex["at_K_min_f2"][i],
                                                ex["min_f2_h2"][i], tol[i], "currency"))
        if ex["fp_max"][i] > thr[i]:
            rows["interp.monotone"].append(row("interp.monotone", i, ex["at_K_fp_max"][i],
                                               ex["fp_max"][i], thr[i], "slope"))
    return [r for c in INTERP_CHECKS for r in rows[c]]


def _node_failures(report: Any, K: np.ndarray) -> tuple[list[dict[str, Any]], list[str]]:
    """ERROR findings of the node battery as report entries (``check_chain`` order), and the
    WARNING findings as text (recorded, never refused)."""
    entries: list[dict[str, Any]] = []
    warns: list[str] = []
    for f in report.findings:
        idx = tuple(int(i) for i in f.strike_indices)
        if f.severity != "ERROR":
            warns.append(f"{f.check_id} ({f.severity}) at nodes {idx}: {f.detail}")
            continue
        j = idx[1] if (f.check_id.startswith("B10") and len(idx) == 3) else idx[0]
        at = float(K[j])
        entries.append({"check_id": str(f.check_id), "interval": idx, "K": at,
                        "magnitude": float(f.magnitude), "tol": float(f.tol_used),
                        "threshold": float(f.tol_used), "unit": str(f.unit),
                        "value": float(f.magnitude), "at_K": at,
                        "K_interval": (float(K[idx[0]]), float(K[idx[-1]])),
                        "source": "node_battery", "severity": str(f.severity),
                        "detail": str(f.detail)})
    return entries, warns


def _first_failure(entries: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The worst entry of the first failing check (node battery in its order, then QL3)."""
    if not entries:
        return None
    first = entries[0]["check_id"]           # entries are already in the precedence order
    same = [e for e in entries if e["check_id"] == first]
    return max(same, key=lambda e: e["magnitude"])


# --------------------------------------------------------------------------------------------- #
# QuoteLadder
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class QuoteLadder:
    """[M] A ladder of European call quotes of one expiry, refused for static arbitrage at the
    nodes (QL2) and in its PCHIP interpolant (QL3), with parity puts, deep-put bounds and no
    extrapolation (QL4). See the module docstring for the equations and labels.

    Inputs: ``strikes`` (>= 3, strictly increasing, finite, > 0), ``calls`` (finite, >= 0; the
    node prices, e.g. mids), ``spot`` (> 0), ``r``, ``q`` (finite), ``T`` (> 0, ACT/365F years),
    optional ``call_bid`` / ``call_ask`` (given together; finite, 0 <= bid <= ask: half-spread bands
    of the node battery and of tol_i), ``name``. Arrays are stored as read-only copies.

    Filled at construction: ``node_derivatives`` (PCHIP dC/dK at the nodes), ``interp_check``
    (passed, min_f2_h2 / at_K_convexity, slope_excess = min f' + e^{-rT} / at_K_slope, max_fp /
    at_K_monotone, the per-interval ``tol``, rel_tol, DF), ``interpolated`` (K and C_L on the dense
    confirmation grid), ``measures``, ``model_id`` ("quote_ladder:pchip"), ``units`` and
    ``diagnostics`` (ladder_size, strike_range, node battery summary, ``interp_report``: every
    interval's f'' h^2 and f' extremes, dense-grid minima).
    Raises ``LadderArbitrageError`` (a ValueError) for an arbitrageable ladder and ValueError
    naming the argument for invalid input."""

    strikes: Any
    calls: Any
    spot: float
    r: float
    q: float
    T: float
    call_bid: Any = None
    call_ask: Any = None
    name: str = "quote_ladder"
    node_derivatives: np.ndarray = field(init=False)
    interp_check: Mapping[str, Any] = field(init=False)
    interpolated: Mapping[str, np.ndarray] = field(init=False)
    measures: Mapping[str, tuple[str, ...]] = field(init=False)
    model_id: str = field(init=False)
    units: Mapping[str, str] = field(init=False)
    diagnostics: Mapping[str, Any] = field(init=False)
    _pchip: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        from ..diagnostics import TolerancePolicy, check_chain    # lazy (contract QL2, §11)

        put = object.__setattr__
        S = _real(self.spot, "QuoteLadder.spot", lo=0.0, lo_open=True)
        r = _real(self.r, "QuoteLadder.r")
        q = _real(self.q, "QuoteLadder.q")
        T = _real(self.T, "QuoteLadder.T (years)", lo=0.0, lo_open=True)
        _check_name(self.name, "QuoteLadder.name")
        K, C, B, A = _ladder_inputs(self)
        for nm, v in (("spot", S), ("r", r), ("q", q), ("T", T)):
            put(self, nm, v)
        put(self, "strikes", _ro(K))
        put(self, "calls", _ro(C))
        put(self, "call_bid", None if B is None else _ro(B))
        put(self, "call_ask", None if A is None else _ro(A))
        DF = math.exp(-r * T)

        # QL2: node battery (Phase 5 check_chain, market mode, traded marks)
        quotes = {} if B is None else {"call_bid": B, "call_ask": A}
        battery = check_chain(S, K, T, calls=C, r=r, q=q, **quotes,
                              policy=TolerancePolicy(mode="market"), measure=NODE_LABEL)
        node_entries, node_warnings = _node_failures(battery, K)

        # QL3: the exact interpolant check on the PCHIP that prices
        pchip = PchipInterpolator(K, C, extrapolate=False)
        ex = _interval_extremes(pchip)
        hs = np.zeros(K.size) if B is None else 0.5 * (A - B)
        tol = np.maximum(INTERP_REL_TOL * S, 0.5 * np.maximum(hs[:-1], hs[1:]))
        interp_entries = _interp_failures(ex, tol, DF)
        entries = node_entries + interp_entries
        worst = _first_failure(entries)
        if worst is not None:
            raise LadderArbitrageError(check_id=worst["check_id"], at_K=worst["at_K"],
                                       magnitude=worst["magnitude"], tol=worst["tol"],
                                       threshold=worst["threshold"], unit=worst["unit"],
                                       report=entries)

        # dense-grid confirmation (diagnostics only) and the interpolated values
        t = np.arange(DENSE_POINTS, dtype=np.float64) / DENSE_POINTS
        grid = np.append((K[:-1, None] + ex["h"][:, None] * t[None, :]).ravel(), K[-1])
        dense_call = np.asarray(pchip(grid), dtype=np.float64)
        dense_f1 = np.asarray(pchip(grid, 1), dtype=np.float64)
        dense_f2 = np.asarray(pchip(grid, 2), dtype=np.float64)

        i_conv = int(np.argmin(ex["min_f2_h2"]))
        slope = ex["fp_min"] + DF
        i_slope = int(np.argmin(slope))
        i_mono = int(np.argmax(ex["fp_max"]))
        put(self, "_pchip", pchip)
        put(self, "node_derivatives", _ro(ex["node_derivatives"]))
        put(self, "interp_check", MappingProxyType({
            "passed": True,
            "min_f2_h2": float(ex["min_f2_h2"][i_conv]),
            "at_K_convexity": float(ex["at_K_min_f2"][i_conv]),
            "slope_excess": float(slope[i_slope]),
            "at_K_slope": float(ex["at_K_fp_min"][i_slope]),
            "max_fp": float(ex["fp_max"][i_mono]),
            "at_K_monotone": float(ex["at_K_fp_max"][i_mono]),
            "tol": _ro(tol), "rel_tol": INTERP_REL_TOL, "DF": DF}))
        put(self, "interpolated", MappingProxyType({"K": _ro(grid), "call": _ro(dense_call)}))
        labels: dict[str, tuple[str, ...]] = {"strikes": (NODE_LABEL,), "calls": (NODE_LABEL,)}
        if B is not None:
            labels.update(call_bid=(NODE_LABEL,), call_ask=(NODE_LABEL,))
        labels.update(node_derivatives=(INTERP_LABEL,), interp_check=(INTERP_LABEL,),
                      interpolated=(INTERP_LABEL,))
        put(self, "measures", MappingProxyType(labels))
        put(self, "model_id", QUOTE_LADDER_MODEL_ID)
        put(self, "units", MappingProxyType(_ladder_units()))
        report = {k: _ro(v) for k, v in ex.items() if k != "node_derivatives"}
        report["tol"] = _ro(tol)
        report["slope_threshold"] = _ro(tol / ex["h"])
        report["slope_value"] = _ro(slope)
        put(self, "diagnostics", MappingProxyType({
            "ladder_size": int(K.size),
            "strike_range": (float(K[0]), float(K[-1])),
            "node_battery": MappingProxyType({
                "passed": bool(battery.passed), "n_errors": int(battery.n_errors),
                "n_warnings": int(battery.n_warnings), "warnings": tuple(node_warnings),
                "checks_run": tuple(battery.checks_run), "policy": "market",
                "measure": NODE_LABEL}),
            "interp_report": MappingProxyType(report),
            "dense_points": DENSE_POINTS,
            "dense_min_f2": float(np.min(dense_f2)),
            "dense_min_fp": float(np.min(dense_f1)),
            "dense_max_fp": float(np.max(dense_f1)),
            "quotes": "bid/ask" if B is not None else "none",
        }))

    def __reduce__(self) -> tuple[Any, tuple[Any, ...]]:
        """Pickle as the constructor inputs (the read-only mappings do not pickle); unpickling
        rebuilds the ladder, which is deterministic in them."""
        return (_rebuild_ladder, ({
            "strikes": np.array(self.strikes), "calls": np.array(self.calls), "spot": self.spot,
            "r": self.r, "q": self.q, "T": self.T,
            "call_bid": None if self.call_bid is None else np.array(self.call_bid),
            "call_ask": None if self.call_ask is None else np.array(self.call_ask),
            "name": self.name},))

    # ------------------------------------------------------------------ views
    @property
    def strike_range(self) -> tuple[float, float]:
        """(K_min, K_max): the quoted strike range (no extrapolation outside it)."""
        return float(self.strikes[0]), float(self.strikes[-1])

    @property
    def ladder_size(self) -> int:
        """Number of ladder nodes."""
        return int(self.strikes.size)

    def _range_error(self, Ka: np.ndarray, what: str) -> ValueError:
        lo, hi = self.strike_range
        bad = Ka[~np.isnan(Ka) & ((Ka < lo) | (Ka > hi))]
        return ValueError(f"K = {_short(bad.tolist() if bad.size > 1 else float(bad[0]))} is "
                          f"outside the quoted strike range [K_min, K_max] = [{lo:.10g}, "
                          f"{hi:.10g}] of ladder {self.name!r}: {what} does not extrapolate "
                          "(contract QL4)")

    def _in_range(self, Ka: np.ndarray, what: str) -> None:
        lo, hi = self.strike_range
        if np.any(~np.isnan(Ka) & ((Ka < lo) | (Ka > hi))):
            raise self._range_error(Ka, what)

    def _call_values(self, Ka: np.ndarray) -> np.ndarray:
        """C_L at in-range (or NaN) strikes; NaN propagates."""
        return np.asarray(self._pchip(Ka), dtype=np.float64)

    # ------------------------------------------------------------------ prices
    def call(self, K: Any) -> Any:
        """C_L(K) (R1 over K): the PCHIP of the node calls; K outside [K_min, K_max] raises
        ValueError naming K and the range (QL4); NaN propagates. Label "Q-model-free"."""
        Ka, scalar = _strike_input(K)
        self._in_range(Ka, "QuoteLadder.call")
        return to_output(self._call_values(Ka), scalar, shape=Ka.shape)

    def put(self, K: Any) -> Any:
        """P_L(K) = C_L(K) - S e^{-qT} + K e^{-rT} (parity; R1; same range rule as ``call``)."""
        Ka, scalar = _strike_input(K)
        self._in_range(Ka, "QuoteLadder.put")
        DQ, DF = math.exp(-self.q * self.T), math.exp(-self.r * self.T)
        out = self._call_values(Ka) - self.spot * DQ + Ka * DF
        return to_output(out, scalar, shape=Ka.shape)

    def deep_put_bounds(self, K_d: float) -> tuple[float, float]:
        """[X] Arbitrage bounds of the put at K_d <= K_min from put convexity on [0, K_1] with
        P(0) = 0: (max(0, P_1 + (K_d - K_1)(P_2 - P_1)/(K_2 - K_1)), (K_d / K_1) P_1), node puts by
        parity (currency per share; ERRATA DO-26). The upper bound is the largest deep put the
        quotes allow, so it bounds the error of the forward-intrinsic deep leg."""
        k = _real(K_d, "K_d (deep-leg strike)", lo=0.0, lo_open=True)
        K1 = float(self.strikes[0])
        if not k <= K1:
            raise ValueError(f"K_d must be <= K_min = {K1:.10g} (the bounds extrapolate the put "
                             f"below the lowest quoted strike), got {k!r}")
        DQ, DF = math.exp(-self.q * self.T), math.exp(-self.r * self.T)
        P = self.calls[:2] - self.spot * DQ + self.strikes[:2] * DF
        K2 = float(self.strikes[1])
        lo = max(0.0, float(P[0] + (k - K1) * (P[1] - P[0]) / (K2 - K1)))
        return lo, float(k / K1 * P[0])

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_snapshot(cls, snapshot: Any, expiry: float, *, name: str | None = None
                      ) -> QuoteLadder:
        """[X] The call ladder of one expiry of an ``OptionChainSnapshot``: nodes = the call mids
        sorted by strike, bid / ask kept, spot S, and the snapshot's r and q (single-valued at
        that expiry, else ValueError naming snapshot). ``expiry`` is the expiry's tau in years
        (one of ``snapshot.expiries``, matched within CLOCK_ATOL; else ValueError naming expiry).
        A non-finite call mid, bid or ask at that expiry raises (filter the snapshot first, e.g.
        ``snapshot.subset(...)``); the snapshot's forward F is not used (parity uses r and q)."""
        from ..data.schemas import OptionChainSnapshot              # lazy: a sibling package

        if not isinstance(snapshot, OptionChainSnapshot):
            raise ValueError(f"snapshot must be a dlab.data OptionChainSnapshot, got "
                             f"{type(snapshot).__name__}")
        tau = _real(expiry, "expiry (tau, years)", lo=0.0, lo_open=True)
        taus = np.asarray(snapshot.expiries, dtype=np.float64)
        hit = np.flatnonzero(np.abs(taus - tau) <= CLOCK_ATOL)
        if hit.size != 1:
            raise ValueError(f"expiry {tau!r} is not an expiry of the snapshot (tau values "
                             f"{_short(taus.tolist())}, matched within {CLOCK_ATOL:g} years)")
        t = float(taus[hit[0]])
        rows = np.flatnonzero((np.asarray(snapshot.tau) == t)
                              & (np.asarray(snapshot.right) == "call"))
        rows = rows[np.argsort(np.asarray(snapshot.K)[rows], kind="stable")]
        mid = np.asarray(snapshot.mid, dtype=np.float64)[rows]
        bid = np.asarray(snapshot.bid, dtype=np.float64)[rows]
        ask = np.asarray(snapshot.ask, dtype=np.float64)[rows]
        if not (np.all(np.isfinite(mid)) and np.all(np.isfinite(bid))
                and np.all(np.isfinite(ask))):
            raise ValueError(f"snapshot has a non-finite call mid, bid or ask at expiry {t!r}: a "
                             "ladder node needs a finite quote (filter the snapshot first)")
        r_rows = np.unique(np.asarray(snapshot.r, dtype=np.float64)[rows])
        q_rows = np.unique(np.asarray(snapshot.q, dtype=np.float64)[rows])
        if r_rows.size != 1 or q_rows.size != 1:
            raise ValueError(f"snapshot r and q must be single-valued at expiry {t!r}, got r "
                             f"{_short(r_rows.tolist())} and q {_short(q_rows.tolist())}")
        label = name if name is not None else f"{snapshot.underlying}:tau={t:.10g}"
        return cls(strikes=np.asarray(snapshot.K, dtype=np.float64)[rows], calls=mid,
                   spot=float(snapshot.S), r=float(r_rows[0]), q=float(q_rows[0]), T=t,
                   call_bid=bid, call_ask=ask, name=label)


def _rebuild_ladder(kwargs: dict[str, Any]) -> QuoteLadder:
    return QuoteLadder(**kwargs)


def _ladder_units() -> dict[str, str]:
    price = UNITS["price"]
    return {
        "strikes": UNITS["strike"] + " (ladder nodes)",
        "calls": price + " (node call prices, e.g. mids)",
        "call_bid": price + " (node call bids)",
        "call_ask": price + " (node call asks)",
        "spot": UNITS["spot"],
        "r": UNITS["rate"],
        "q": "continuous dividend yield, decimal",
        "T": UNITS["T"],
        "node_derivatives": "dC/dK of the PCHIP at the nodes (currency per currency of strike)",
        "interp_check": ("min_f2_h2: currency (f'' h^2); slope_excess, max_fp: dC/dK "
                         "(dimensionless); at_K_*: currency per share; tol: currency per share "
                         "(tol_i per interval); DF: e^{-rT}"),
        "interpolated": ("K: currency per share (dense confirmation grid); call: C_L(K), "
                         "currency per share"),
    }


# --------------------------------------------------------------------------------------------- #
# LadderPricer
# --------------------------------------------------------------------------------------------- #
def _sticky_strike_bs(S: Any, K: Any, T: Any, r: Any, sigma: Any, q: Any, right: str
                      ) -> PricingResult:
    """The ``pricer_spec()`` callable: generalized BS at the caller's sigma (the frozen ladder
    sigma_L of each row, plus any scenario vol shift), relabelled with the ladder's sticky-strike
    label (QL5)."""
    res = _bsm.price(S, K, T, r, sigma, q, right)
    return PricingResult(res.price, diagnostics=dict(res.diagnostics or {}),
                         measure=LADDER_MEASURE, model_id=LADDER_MODEL_ID)


class LadderPricer:
    """[M] A ``PackagePricer`` of kind "quotes" over a QuoteLadder (contract §10.1, QL4, QL5).

    ``LadderPricer(*, ladder, name="ladder")``: the quote state is the ladder's (spot, r, q, T);
    ``with_market`` returns a pricer at another state with the SAME ladder (sigma_L frozen:
    sticky strike). Attributes: name, kind "quotes", spot, r, q, T, measure
    "Q-model:quote_ladder_sticky_strike", model_id "quote_ladder:pchip:sticky_strike", vega_kind
    "sigma", vol_basis "bs_iv", has_marks True (the S6 grid runs on the ladder), deep_leg_tol
    DEEP_LEG_ATOL, strike_range (K_min, K_max), quote_state (bool), ladder, diagnostics.
    ``price(K, right, *, role=None)``: at the quote state C_L / P_L; role "deep" below K_min the
    forward intrinsic (call; the put is 0: negligible deep put); off the quote state BS at
    sigma_L(K). ``leg_sigma(K, *, role=None, return_info=False)``: sigma_L(K) (the deep leg below
    K_min: 0.0); a failed inversion gives NaN (codes with ``return_info=True``).
    Strikes outside the range (except that deep leg) raise ValueError naming K and the range."""

    kind = "quotes"
    measure = LADDER_MEASURE
    model_id = LADDER_MODEL_ID
    vega_kind = "sigma"
    vol_basis = "bs_iv"
    has_marks = True
    deep_leg_tol = float(DEEP_LEG_ATOL)

    __slots__ = ("_ladder", "_name", "_spot", "_r", "_q", "_T")

    def __init__(self, *, ladder: QuoteLadder, name: str = "ladder") -> None:
        if not isinstance(ladder, QuoteLadder):
            raise ValueError(f"ladder must be a dlab.structures QuoteLadder, got "
                             f"{type(ladder).__name__}")
        self._ladder = ladder
        self._name = _check_name(name, "LadderPricer.name")
        self._spot, self._r, self._q, self._T = ladder.spot, ladder.r, ladder.q, ladder.T

    # ------------------------------------------------------------------ attributes
    @property
    def ladder(self) -> QuoteLadder:
        return self._ladder

    @property
    def name(self) -> str:
        return self._name

    @property
    def spot(self) -> float:
        return self._spot

    @property
    def r(self) -> float:
        return self._r

    @property
    def q(self) -> float:
        return self._q

    @property
    def T(self) -> float:
        return self._T

    @property
    def strike_range(self) -> tuple[float, float]:
        """(K_min, K_max) of the ladder (contract QL6: ``solve_plug`` keeps its bracket inside)."""
        return self._ladder.strike_range

    @property
    def quote_state(self) -> bool:
        """True when spot, r, q and T all equal the ladder's (prices are then C_L / P_L)."""
        L = self._ladder
        return (self._spot == L.spot and self._r == L.r and self._q == L.q
                and self._T == L.T)

    @property
    def diagnostics(self) -> Mapping[str, Any]:
        L = self._ladder
        return MappingProxyType({
            "quote_state": self.quote_state,
            "ladder_name": L.name, "ladder_size": L.ladder_size, "strike_range": L.strike_range,
            "ladder_state": MappingProxyType({"spot": L.spot, "r": L.r, "q": L.q, "T": L.T}),
            "state": MappingProxyType({"spot": self._spot, "r": self._r, "q": self._q,
                                       "T": self._T}),
            "vol_move": "sticky_strike: sigma_L(K) frozen at the quote state",
            "deep_leg": ("below K_min: forward intrinsic S e^{-qT} - K e^{-rT} (negligible deep "
                         "put), sigma_L 0"),
            "label": LADDER_MEASURE,
        })

    def __repr__(self) -> str:
        return (f"LadderPricer(name={self._name!r}, ladder={self._ladder.name!r}, "
                f"spot={self._spot!r}, r={self._r!r}, q={self._q!r}, T={self._T!r}, "
                f"quote_state={self.quote_state})")

    # ------------------------------------------------------------------ strikes and sigma
    def _split(self, K: Any, role: Any, what: str) -> tuple[np.ndarray, bool, np.ndarray]:
        """(K array, scalar flag, deep mask: role "deep" below K_min); other out-of-range strikes
        raise ValueError naming K and the range."""
        role = _check_role(role)
        Ka, scalar = _strike_input(K)
        lo, _ = self._ladder.strike_range
        deep = (role == "deep") & ~np.isnan(Ka) & (Ka < lo)
        self._ladder._in_range(np.where(deep, np.nan, Ka), what)
        return Ka, scalar, deep

    def _sigma(self, Ka: np.ndarray, deep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """sigma_L at the quote state and the implied-vol codes ("deep_leg" for the deep cells)."""
        L = self._ladder
        flat = Ka.reshape(-1)
        dflat = deep.reshape(-1)
        sig = np.zeros(flat.shape)
        codes = np.full(flat.shape, "deep_leg", dtype="<U17")
        live = np.flatnonzero(~dflat)
        if live.size:
            k = flat[live]                                  # in range or NaN (propagates)
            iv, info = implied_vol(L._call_values(k), L.spot, k, L.T, L.r, L.q, "call",
                                   return_info=True)
            iv = np.asarray(iv, dtype=np.float64).reshape(-1)
            code = np.asarray(info["code"]).reshape(-1).astype("<U17")
            ok = np.isin(code, _SIGMA_OK) & np.isfinite(iv)
            sig[live] = np.where(ok, iv, np.nan)
            codes[live] = code
        return sig.reshape(Ka.shape), codes.reshape(Ka.shape)

    def leg_sigma(self, K: Any, *, role: str | None = None, return_info: bool = False) -> Any:
        """sigma_L(K): the BS implied vol of the ladder call at the quote state (R1; frozen across
        states: sticky strike, [H]). role "deep" below K_min: 0.0. A failed inversion gives NaN;
        ``return_info=True`` returns (sigma, {"code": ...}) with the ``implied_vol`` codes
        ("deep_leg" for the deep cells). K outside the range otherwise raises naming K."""
        if not isinstance(return_info, (bool, np.bool_)):
            raise ValueError(f"return_info must be a bool, got {_short(return_info)}")
        Ka, scalar, deep = self._split(K, role, "LadderPricer.leg_sigma")
        sig, codes = self._sigma(Ka, deep)
        out = to_output(sig, scalar, shape=Ka.shape)
        if not return_info:
            return out
        return out, {"code": str(codes.reshape(-1)[0]) if scalar else codes}

    # ------------------------------------------------------------------ prices
    def price(self, K: Any, right: str, *, role: str | None = None) -> Any:
        """Per-share European price(s) at K (R1 over K; one scalar right; role in LEG_ROLES or
        None). Quote state: C_L(K) or the parity put; role "deep" below K_min: the forward
        intrinsic max(S e^{-qT} - K e^{-rT}, 0) for a call, 0 for a put. Off the quote state:
        ``bsm.price`` at sigma_L(K) (sticky strike), which gives the same deep-leg limits."""
        right = _check_right(right)
        Ka, scalar, deep = self._split(K, role, "LadderPricer.price")
        S, r, q, T = self._spot, self._r, self._q, self._T
        if self.quote_state:
            L = self._ladder
            DQ, DF = math.exp(-q * T), math.exp(-r * T)
            C = L._call_values(Ka)                          # deep cells: NaN, replaced below
            if right == "call":
                fi = np.maximum(S * DQ - Ka * DF, 0.0)
                out = np.where(deep, fi, C)
            else:
                out = np.where(deep, 0.0, C - S * DQ + Ka * DF)
        else:
            sig, _ = self._sigma(Ka, deep)
            out = np.asarray(_bsm.price(S, Ka, T, r, sig, q, right).price, dtype=np.float64)
        return to_output(out, scalar, shape=Ka.shape)

    def deep_put_bounds(self, K_d: float) -> tuple[float, float]:
        """The ladder's deep-put bounds at K_d <= K_min (``QuoteLadder.deep_put_bounds``; quote
        state data: the bounds are a property of the quotes, recorded by ``deep_leg_check``)."""
        return self._ladder.deep_put_bounds(K_d)

    # ------------------------------------------------------------------ seam
    def pricer_spec(self) -> PricerSpec:
        """A callable PricerSpec: BS sticky-strike at the caller's sigma (the snapshot / book
        sigma_L), measure "Q-model:quote_ladder_sticky_strike", model_id
        "quote_ladder:pchip:sticky_strike", vega_kind "sigma", vol_basis "bs_iv" at every state
        (QL5); Greeks are numerical Greeks of that callable (BS sticky-strike, [H])."""
        return PricerSpec(_sticky_strike_bs, model_id=LADDER_MODEL_ID, measure=LADDER_MEASURE,
                          vega_kind="sigma", vol_basis="bs_iv")

    def with_market(self, *, spot: float | None = None, r: float | None = None,
                    q: float | None = None, T: float | None = None) -> LadderPricer:
        """A pricer at another market state with the same ladder (sigma_L frozen: sticky strike,
        S9); unspecified fields keep this pricer's values. spot > 0, r and q finite, T >= 0."""
        out = LadderPricer.__new__(LadderPricer)
        out._ladder, out._name = self._ladder, self._name
        out._spot = (self._spot if spot is None else
                     _real(spot, "LadderPricer.spot", lo=0.0, lo_open=True))
        out._r = self._r if r is None else _real(r, "LadderPricer.r")
        out._q = self._q if q is None else _real(q, "LadderPricer.q")
        out._T = self._T if T is None else _real(T, "LadderPricer.T (years)", lo=0.0)
        return out
