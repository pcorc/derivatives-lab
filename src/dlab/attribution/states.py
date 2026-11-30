"""Factor states at t0 and t1 per held position, and the self-consistent implied vol.

Purpose
    Every revaluation method (full, step-wise, Shapley) and the Taylor moves of an attribution
    period price the same per-position market states: spot S, time to expiry tau, vol sigma, rate
    r and dividend / borrow yield q at t0 and at t1, plus the option marks. ``factor_states``
    reads them once from two ``MarketSnapshot`` objects (one vectorized lookup per field and
    date) into a ``FactorStates`` table of (n,) arrays; ``FactorStates.state(at_t1)`` then gives
    the (m, n) state of any set of factor subsets in one call (the Shapley / step-wise subset
    matrices). ``self_consistent_iv`` backs the Black-Scholes IV out of each mark (SPEC §3.7):
    full revaluation at those IVs reproduces the mark change, so the residual measures only
    Taylor truncation. Tags: factor states and full revaluation [M] (SPEC §3.7, A5,
    established); the self-consistent IV is the spec's [PROPOSED] method, replicated as written.

API
    FACTORS = ("t", "S", "sigma", "r", "q"), FACTOR_COMPONENT        (re-exported from _schema)
    factor_states(book, snap0, snap1, *, policy=PricingPolicy(), tau_source="expiry_at",
                  iv="snapshot", need_marks=False) -> FactorStates
    self_consistent_iv(book, snap, *, tau, policy=PricingPolicy()) -> (sigma, failed, codes)
    FactorStates.state(at_t1 (m, 5) bool) -> {"S", "tau", "sigma", "r", "q"}: (m, n) arrays
    FactorStates.moves() -> {"dS", "dsigma", "dt" (float), "dr", "dq"}
    FactorStates.moved() -> {factor: bool (n,)}
    FactorStates.select(idx_or_mask) -> FactorStates (rows of a sub-book, e.g. the non-expired)

Equations and rules
    dt = snap0.dt_to(snap1) = year_fraction(t0, t1), ACT/365F calendar years (L1); t1 <= t0 raises.
    tau (L7): "expiry_at" (default)  tau_d = year_fraction(t_d, expiry_at), every option row
                                     needs expiry_at (raises naming the ids);
              "roll"                 tau0 = option.expiry (year fraction at t0), tau1 = tau0 - dt.
              An option with tau0 <= 0 raises (a book0 option must be live at t0, §9.3). Rows with
              tau1 <= 0 (expired in the period) are returned: the caller routes them to the
              expiry bucket before pricing (pricing a negative tau raises). At t1 such rows need no
              IV and no mark; sigma1 / mark1 are read when present (else NaN) and never solved
              or flagged.
    S per row from ``spot_of(underlying_id)``; q = div_yield + borrow and r = the snapshot rate
    for option rows; missing spot, or a missing q on an option row, raises naming the ids.
    sigma per row (L4a):
      * "bs_iv" rows: the snapshot BS IV at each date (``iv="snapshot"``), or the IV solved from
        that date's mark (``iv="self_consistent"``, European black_scholes rows only; other
        bs_iv rows keep the snapshot IV and set ``iv_not_self_consistent``).
      * Missing IV (SPEC §6 A4; key absent or value NaN) with ``iv="snapshot"``: a European
        black_scholes row is solved from that date's mark (``iv_from_mark0/1``); without the
        mark it raises naming the ids. Any other spec (American-engine IV inversion is deferred,
        contract §13) raises for an absent key; a stored NaN IV gives sigma NaN with
        ``iv_failed`` and code "nan_snapshot_iv" (NaN data propagates, flagged).
      * model-parameter rows (Merton, Heston, declared callables; vol_basis != "bs_iv"):
        sigma0 = sigma1 = the spec's vol state (Merton diffusion sigma, Heston sqrt(v0)), so
        dsigma = 0 exactly; ``model_state_frozen``. Their snapshot IVs are never read.
      * equity rows: NaN (equity rows use S only; tau, sigma, r and q are NaN there).
    Solves: ``iv, info = vol.implied.implied_vol(mark, S, K, tau, r, q, right, return_info=True)``,
    one vectorized call per date, reshaped to (k,) (the solver collapses one element to a float).
    Codes: "ok"; "low_vega" (finite, ill-posed: ``iv_ill_posed``); "at_lower_bound" (sigma = 0 by
    design: the mark sits on the forward-intrinsic bound; no failure); every NaN result
    (below / above the bounds, expired, nan_input, no convergence, ...) sets ``iv_failed0/1`` and
    keeps its code, never 0.
    marks: option rows read ``option_mark`` (NaN when absent; ``need_marks=True`` raises for an
    absent mark at t0, or at t1 for rows with tau1 > 0); equity marks are the spot ("traded").

Units
    S, marks: currency per unit of underlying; tau, dt: years (ACT/365F); sigma, r, q: annualized
    continuous decimals; flags: bool per row; codes: ``dlab.vol.implied.REASON_CODES`` ("" where
    not solved). ``FactorStates.units`` states every field.

Sources: Phase 3 interface contract §0.2 (L1, L4, L4a, L7, L10, L11), §7 (FactorStates,
    factor_states, self_consistent_iv), §9.3 (IV-failure, IV-from-mark, ill-posed, sigma -> 0 and
    expiry routes); SPEC_GREEK_PNL_ATTRIBUTION §3.1, §3.7, §3.11, §6 A4, A5, §7.2 #5;
    specs/COMPONENT_CATALOG.md GP.C08; ERRATA GP-11 (q is a factor), GP-27 (marks are "traded";
    an IV inherits the label of the price it inverts), HP-28 (a sticky-strike BS-IV move has no
    meaning for a Heston sqrt(v0)).

Limitations
    * IV inversion is Black-Scholes European only; American-engine inversion from marks is
      deferred (contract §13), so an American row with a missing IV raises.
    * One flat rate per snapshot; dividends are a continuous yield (discrete ex-dates deferred).
    * Model-parameter vols are frozen over the period (no recalibration; GP.C20 -> P7).
    * ``FactorStates`` checks shapes, dtypes and labels but not the economics (e.g. a synthetic
      ``dataclasses.replace(states, tau1=states.tau0)`` that nulls the time factor is allowed).
    * The book's own ``as_of`` is not compared with ``snap0.as_of`` here (``attribute`` does it,
      ``check_as_of=True`` by default); rows whose as_of differs are listed in
      ``diagnostics["as_of_mismatch"]``. Under ``tau_source="roll"`` such a row's tau0 is the
      year fraction stored at the book's as_of, i.e. stale: build the book at t0 or use
      ``tau_source="expiry_at"``.
    * ``FactorStates.position_id`` ties the states to the book's ids and row order; it does not
      record the pricing policy. Only the vol basis per row (and, for ``iv="self_consistent"``
      states, whether the revaluation engine is the European black_scholes engine the IVs were
      solved for) is checked against the revaluation policy.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from ..core.snapshot import EMPTY, MarketSnapshot
from ..exposure.book import Book
from ..exposure.pricing import PricingPolicy
from ..vol.implied import implied_vol
from ._schema import FACTOR_COMPONENT, FACTORS

__all__ = ["FACTORS", "FACTOR_COMPONENT", "IV_SOURCES", "STATE_TAU_SOURCES", "FactorStates",
           "factor_states", "self_consistent_iv"]

#: how sigma is obtained for bs_iv rows
IV_SOURCES: tuple[str, ...] = ("snapshot", "self_consistent")
#: attribution tau sources (L7); "auto" / "option.expiry" are single-snapshot exposure sources
STATE_TAU_SOURCES: tuple[str, ...] = ("expiry_at", "roll")

_FLOAT_FIELDS = ("S0", "S1", "tau0", "tau1", "sigma0", "sigma1", "r0", "r1", "q0", "q1", "mark0",
                 "mark1")
_BOOL_FIELDS = ("model_state_frozen", "iv_failed0", "iv_failed1", "iv_from_mark0", "iv_from_mark1",
                "iv_ill_posed", "iv_not_self_consistent")
_STR_FIELDS = ("vol_basis", "iv_codes0", "iv_codes1")
#: (state key, t0 field, t1 field) per factor, in FACTORS order
_PAIRS = (("tau", "tau0", "tau1"), ("S", "S0", "S1"), ("sigma", "sigma0", "sigma1"),
          ("r", "r0", "r1"), ("q", "q0", "q1"))
_CODE_DTYPE = "<U24"
_NAN_IV_CODE = "nan_snapshot_iv"
_MAX_IDS = 10

_UNITS: Mapping[str, str] = MappingProxyType({
    "S0": "currency per unit of underlying (spot at t0)",
    "S1": "currency per unit of underlying (spot at t1)",
    "tau0": "years to expiry at t0 (ACT/365F); NaN on equity rows",
    "tau1": "years to expiry at t1 (ACT/365F; <= 0 when expired in the period); NaN on equity rows",
    "sigma0": "annualized decimal vol at t0: the BS implied vol (bs_iv rows) or the model vol "
              "state (Merton diffusion sigma, Heston sqrt(v0)); NaN on equity rows",
    "sigma1": "annualized decimal vol at t1 (as sigma0; equal to it on model-parameter rows)",
    "r0": "continuous annual decimal rate at t0 (flat per snapshot); NaN on equity rows",
    "r1": "continuous annual decimal rate at t1; NaN on equity rows",
    "q0": "continuous annual decimal yield div_yield + borrow at t0; NaN on equity rows",
    "q1": "continuous annual decimal yield div_yield + borrow at t1; NaN on equity rows",
    "mark0": "traded mark per unit of underlying at t0 (equity rows: the spot); NaN when absent",
    "mark1": "traded mark per unit of underlying at t1 (equity rows: the spot); NaN when absent",
    "dt": "years, ACT/365F calendar (year_fraction(t0, t1))",
    "flags": "bool per row (model_state_frozen, iv_failed0/1, iv_from_mark0/1, iv_ill_posed, "
             "iv_not_self_consistent)",
    "iv_codes": "dlab.vol.implied reason codes of each solve ('' where not solved; "
                "'nan_snapshot_iv' for a NaN snapshot IV that cannot be solved from a mark)",
})


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ids_text(ids: np.ndarray, mask: np.ndarray) -> str:
    vals = list(dict.fromkeys(ids[mask].tolist()))
    shown = ", ".join(repr(v) for v in vals[:_MAX_IDS])
    more = f" (+{len(vals) - _MAX_IDS} more)" if len(vals) > _MAX_IDS else ""
    return f"{shown}{more}"


# ============================================================================ FactorStates

@dataclass(frozen=True)
class FactorStates:
    """Per-position market states at t0 and t1 (all arrays (n,), read-only; see the module).

    S0, S1, tau0, tau1, sigma0, sigma1, r0, r1, q0, q1, mark0, mark1   float64
    dt              period length in ACT/365F years (> 0)
    tau_source      "expiry_at" | "roll";  iv_source: "snapshot" | "self_consistent"
    vol_basis       str per row (contract §1.7; "" for equity rows)
    model_state_frozen  vol_basis != "bs_iv" (sigma0 == sigma1 by construction)
    iv_failed0/1    the solved sigma is NaN at t0 / t1 (or a NaN snapshot IV that cannot be solved)
    iv_from_mark0/1 the snapshot IV was missing and was solved from the mark (SPEC §6 A4)
    iv_ill_posed    a solve returned "low_vega" at t0 or t1
    iv_codes0/1     reason codes ("" where not solved)
    iv_not_self_consistent  bs_iv rows that ``iv="self_consistent"`` could not solve (non BS
                    European specs keep the snapshot IV)
    units, diagnostics
    position_id     str (n,): the ids of the book rows the states belong to (set by
                    ``factor_states``, kept in step by ``select``); the revaluation wrappers
                    raise when it differs from the book's ids (another book, or another row
                    order). None (hand-built states) skips that check.
    """

    S0: np.ndarray
    S1: np.ndarray
    tau0: np.ndarray
    tau1: np.ndarray
    sigma0: np.ndarray
    sigma1: np.ndarray
    r0: np.ndarray
    r1: np.ndarray
    q0: np.ndarray
    q1: np.ndarray
    mark0: np.ndarray
    mark1: np.ndarray
    dt: float
    tau_source: str
    iv_source: str
    vol_basis: np.ndarray
    model_state_frozen: np.ndarray
    iv_failed0: np.ndarray
    iv_failed1: np.ndarray
    iv_from_mark0: np.ndarray
    iv_from_mark1: np.ndarray
    iv_ill_posed: np.ndarray
    iv_codes0: np.ndarray
    iv_codes1: np.ndarray
    iv_not_self_consistent: np.ndarray | None = None
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: dict = field(default_factory=dict)
    position_id: np.ndarray | None = None

    def __post_init__(self) -> None:
        s0 = np.asarray(self.S0)
        if s0.ndim != 1 or s0.shape[0] < 1:
            raise ValueError(f"FactorStates.S0 must be a 1-D array of n >= 1 positions, got shape "
                             f"{s0.shape}")
        n = s0.shape[0]
        set_ = object.__setattr__
        for name in _FLOAT_FIELDS:
            a = as_float_array(getattr(self, name), f"FactorStates.{name}")
            if a.shape != (n,):
                raise ValueError(f"FactorStates.{name} must have shape ({n},) like S0, got "
                                 f"{a.shape}")
            if np.isinf(a).any():
                raise ValueError(f"FactorStates.{name} must be finite or NaN (+/-inf is not a "
                                 "valid state)")
            a = np.array(a, dtype=np.float64)
            a.flags.writeable = False
            set_(self, name, a)
        if self.iv_not_self_consistent is None:
            set_(self, "iv_not_self_consistent", np.zeros(n, dtype=bool))
        for name in _BOOL_FIELDS:
            a = np.asarray(getattr(self, name))
            if a.dtype != bool or a.shape != (n,):
                raise ValueError(f"FactorStates.{name} must be a bool array of shape ({n},), got "
                                 f"dtype {a.dtype}, shape {a.shape}")
            a = np.array(a, dtype=bool)
            a.flags.writeable = False
            set_(self, name, a)
        for name in _STR_FIELDS:
            a = np.asarray(getattr(self, name))
            if a.dtype.kind != "U" or a.shape != (n,):
                raise ValueError(f"FactorStates.{name} must be a str array of shape ({n},), got "
                                 f"dtype {a.dtype}, shape {a.shape}")
            a = np.array(a)
            a.flags.writeable = False
            set_(self, name, a)
        if self.position_id is not None:
            a = np.asarray(self.position_id)
            if a.dtype.kind != "U" or a.shape != (n,):
                raise ValueError(f"FactorStates.position_id must be None or a str array of shape "
                                 f"({n},) (the ids of the book the states were built from), got "
                                 f"dtype {a.dtype}, shape {a.shape}")
            a = np.array(a)
            a.flags.writeable = False
            set_(self, "position_id", a)
        dt = self.dt
        if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, float, np.integer,
                                                                   np.floating)) \
                or not math.isfinite(float(dt)) or float(dt) <= 0.0:
            raise ValueError(f"FactorStates.dt must be a finite number of years > 0 (t1 after t0), "
                             f"got {_short(dt)}")
        set_(self, "dt", float(dt))
        if self.tau_source not in STATE_TAU_SOURCES:
            raise ValueError(f"FactorStates.tau_source must be one of {STATE_TAU_SOURCES}, got "
                             f"{_short(self.tau_source)}")
        if self.iv_source not in IV_SOURCES:
            raise ValueError(f"FactorStates.iv_source must be one of {IV_SOURCES}, got "
                             f"{_short(self.iv_source)}")
        frozen = self.vol_basis != "bs_iv"
        frozen &= self.vol_basis != ""
        if not np.array_equal(frozen, self.model_state_frozen):
            raise ValueError("FactorStates.model_state_frozen must equal (vol_basis not in "
                             "{'bs_iv', ''}) row by row")
        units = dict(_UNITS)
        units.update(dict(self.units))
        set_(self, "units", MappingProxyType(units))
        set_(self, "diagnostics", dict(self.diagnostics))

    # ------------------------------------------------------------------ views
    @property
    def n(self) -> int:
        """Number of positions."""
        return int(self.S0.shape[0])

    def state(self, at_t1: Any) -> dict:
        """States of m factor subsets: ``at_t1`` (m, 5) bool, column j = FACTORS[j], True = that
        factor at its t1 value. Returns {"S", "tau", "sigma", "r", "q"} -> (m, n) float arrays."""
        a = np.asarray(at_t1)
        if a.dtype != bool or a.ndim != 2 or a.shape[1] != len(FACTORS) or a.shape[0] < 1:
            raise ValueError(f"at_t1 must be an (m, {len(FACTORS)}) bool matrix (m >= 1; columns "
                             f"in FACTORS order {FACTORS}), got dtype {a.dtype}, shape {a.shape}")
        out = {}
        for j, (key, f0, f1) in enumerate(_PAIRS):
            out[key] = np.where(a[:, j][:, None], getattr(self, f1)[None, :],
                                getattr(self, f0)[None, :])
        return {k: out[k] for k in ("S", "tau", "sigma", "r", "q")}

    def moves(self) -> dict:
        """Factor moves t0 -> t1: dS, dsigma, dr, dq (n,) arrays and dt (float, years)."""
        return {"dS": self.S1 - self.S0, "dsigma": self.sigma1 - self.sigma0, "dt": self.dt,
                "dr": self.r1 - self.r0, "dq": self.q1 - self.q0}

    def moved(self) -> dict[str, np.ndarray]:
        """{factor: bool (n,)}: True where the factor's t0 and t1 states differ (NaN on both
        sides counts as unchanged, so equity rows move in S only)."""
        out = {}
        for f, (_, f0, f1) in zip(FACTORS, _PAIRS):
            a, b = getattr(self, f0), getattr(self, f1)
            both_nan = np.isnan(a) & np.isnan(b)
            out[f] = ~both_nan & ~(a == b)
        return out

    def select(self, idx_or_mask: Any) -> "FactorStates":
        """The states of a subset of rows (a boolean mask (n,) or unique integer indices)."""
        n = self.n
        a = np.asarray(idx_or_mask)
        if a.dtype == bool:
            if a.shape != (n,):
                raise ValueError(f"select: a boolean mask must have shape ({n},), got {a.shape}")
            take = np.flatnonzero(a)
        elif a.dtype.kind in "iu":
            if a.ndim != 1:
                raise ValueError(f"select: indices must be 1-D, got shape {a.shape}")
            take = a.astype(np.int64)
            if take.size and (take.min() < -n or take.max() >= n):
                raise ValueError(f"select: index out of range for {n} positions")
            take = np.where(take < 0, take + n, take)
            if np.unique(take).size != take.size:
                raise ValueError("select: duplicate indices")
        else:
            raise ValueError(f"select takes a boolean mask or integer indices, got dtype {a.dtype}")
        if take.size == 0:
            raise ValueError("select would give empty states (n >= 1 positions needed)")
        rows = {name: getattr(self, name)[take]
                for name in _FLOAT_FIELDS + _BOOL_FIELDS + _STR_FIELDS}
        if self.position_id is not None:
            rows["position_id"] = self.position_id[take]
        diag = dict(self.diagnostics)
        diag["selected_from"] = n
        return dataclasses.replace(self, diagnostics=diag, **rows)


# ============================================================================ helpers

def _require(book: Any, policy: Any) -> None:
    if not isinstance(book, Book):
        raise ValueError(f"book must be a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(policy, PricingPolicy):
        raise ValueError(f"policy must be a PricingPolicy, got {type(policy).__name__}")


def _require_snapshot(snap: Any, name: str) -> None:
    if not isinstance(snap, MarketSnapshot):
        raise ValueError(f"{name} must be a dlab.core.MarketSnapshot, got {type(snap).__name__}")


def _spec_labels(book: Book, policy: PricingPolicy) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(vol_basis (n,) str, bs_euro (n,) bool, vol_state (n,) float) from the resolved specs."""
    specs = policy.resolve(book)
    n = book.n
    vb = np.full(n, "", dtype=object)
    bs_euro = np.zeros(n, dtype=bool)
    state = np.full(n, np.nan)
    cache: dict[int, tuple[str, bool, float]] = {}
    for i, s in enumerate(specs.tolist()):
        if s is None:
            continue
        hit = cache.get(id(s))
        if hit is None:
            vs = s.vol_state
            hit = (s.vol_basis, (not s.is_callable) and s.model == "black_scholes",
                   math.nan if vs is None else float(vs))
            cache[id(s)] = hit
        vb[i], bs_euro[i], state[i] = hit
    bs_euro &= book.style == "european"
    return vb.astype(str), bs_euro, state


def _solve(mark: np.ndarray, S: np.ndarray, K: np.ndarray, tau: np.ndarray, r: np.ndarray,
           q: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BS implied vol per element: (sigma, failed, codes). tau < 0 is not solved ("expired")."""
    k = mark.shape[0]
    sigma = np.full(k, np.nan)
    codes = np.full(k, "", dtype=_CODE_DTYPE)
    with np.errstate(invalid="ignore"):
        neg = tau < 0.0
    codes[neg] = "expired"
    ok = np.flatnonzero(~neg)
    if ok.size:
        iv, info = implied_vol(mark[ok], S[ok], K[ok], tau[ok], r[ok], q[ok], right[ok],
                               return_info=True)
        sigma[ok] = np.asarray(iv, dtype=np.float64).reshape(ok.size)
        codes[ok] = np.asarray(info["code"]).reshape(ok.size)
    return sigma, np.isnan(sigma), codes


def _marks_for(snap: MarketSnapshot, iids: np.ndarray, rows: np.ndarray, why: str,
               date: str) -> np.ndarray:
    """Marks of ``rows`` (bool (n,)); an absent mark raises naming the instrument ids."""
    if rows.any():
        marks = snap.option_mark
        absent = np.zeros(rows.shape, dtype=bool)
        absent[rows] = ~np.array([i in marks for i in iids[rows].tolist()], dtype=bool)
    else:
        absent = rows
    if absent.any():
        raise ValueError(f"MarketSnapshot.option_mark at {date} has no entry for instrument_id(s) "
                         f"{_ids_text(iids, absent)}: {why}")
    return snap.mark_of(iids, missing="nan")


def _validate_tau(tau: Any, n: int) -> np.ndarray:
    if tau is None:
        raise ValueError("tau must be an (n,) array of years to expiry (NaN where unknown)")
    t = as_float_array(tau, "tau")
    if t.ndim == 0:
        t = np.full(n, float(t))
    if t.shape != (n,):
        raise ValueError(f"tau must have shape ({n},) (one entry per position), got {t.shape}")
    if np.isinf(t).any():
        raise ValueError("tau must be finite or NaN (+/-inf is not a valid time to expiry)")
    return np.array(t, dtype=np.float64)


# ============================================================================ public functions

_DEFAULT_POLICY = PricingPolicy()


def self_consistent_iv(book: Book, snap: MarketSnapshot, *, tau: Any,
                       policy: PricingPolicy = _DEFAULT_POLICY) -> tuple:
    """BS implied vols backed out of the marks of ``snap`` (SPEC §3.7; contract §7).

    Applies to option rows priced by a European ``black_scholes`` spec of ``policy``; every
    other row is outside its scope and gets (NaN, False, ""). ``tau`` (n,) is the time to expiry
    at ``snap`` in years (NaN where unknown). One vectorized ``implied_vol`` call; returns
    (sigma (n,) float, failed (n,) bool, codes (n,) str). failed = the solved sigma is NaN
    (outside the no-arbitrage band, NaN input, expired: tau < 0 is reported "expired" without a
    solve, no convergence). "at_lower_bound" gives sigma = 0 and no failure. An absent mark of an
    in-scope row raises naming the ids; a NaN mark fails with code "nan_input".
    """
    _require(book, policy)
    _require_snapshot(snap, "snap")
    n = book.n
    t = _validate_tau(tau, n)
    _, bs_euro, _ = _spec_labels(book, policy)
    scope = book.is_option & bs_euro
    sigma = np.full(n, np.nan)
    failed = np.zeros(n, dtype=bool)
    codes = np.full(n, "", dtype=_CODE_DTYPE)
    if not scope.any():
        return sigma, failed, codes
    rows = np.flatnonzero(scope)
    marks = _marks_for(snap, book.instrument_id, scope, "the self-consistent IV is solved from "
                       "the mark", "snap")[rows]
    und = book.underlying_id[rows]
    S = snap.spot_of(und)
    q = snap.q_of(und)
    r = np.full(rows.size, snap.rate)
    s, f, c = _solve(marks, S, book.strike[rows], t[rows], r, q, book.right[rows])
    sigma[rows], failed[rows], codes[rows] = s, f, c
    return sigma, failed, codes


def _sigma_at(book: Book, snap: MarketSnapshot, date: str, *, tau: np.ndarray, S: np.ndarray,
              r: np.ndarray, q: np.ndarray, vol_basis: np.ndarray, bs_euro: np.ndarray,
              iv: str) -> tuple[np.ndarray, ...]:
    """sigma, failed, from_mark, codes of the bs_iv rows at one date (model / equity rows NaN)."""
    n = book.n
    opt = book.is_option
    iids = book.instrument_id
    with np.errstate(invalid="ignore"):
        live = opt & (tau > 0.0)
    bs = opt & (vol_basis == "bs_iv")
    sc = bs & bs_euro & live if iv == "self_consistent" else np.zeros(n, dtype=bool)
    read = bs & ~sc
    sigma = np.full(n, np.nan)
    failed = np.zeros(n, dtype=bool)
    codes = np.full(n, "", dtype=_CODE_DTYPE)
    present = np.zeros(n, dtype=bool)
    if read.any():
        ivmap = snap.implied_vol
        present[read] = np.array([i in ivmap for i in iids[read].tolist()], dtype=bool)
        sigma[read] = snap.iv_of(iids[read], missing="nan")
    missing = read & live & (~present | np.isnan(sigma))
    a4 = missing & bs_euro
    hard = missing & ~bs_euro & ~present
    if hard.any():
        raise ValueError(
            f"MarketSnapshot.implied_vol at {date} has no entry for instrument_id(s) "
            f"{_ids_text(iids, hard)}: a missing IV is solved from the mark only for European "
            "black_scholes rows (SPEC §6 A4); IV inversion for other engines is deferred "
            "(contract §13)")
    nan_iv = missing & ~bs_euro & present
    failed |= nan_iv
    codes[nan_iv] = _NAN_IV_CODE
    solve = sc | a4
    if solve.any():
        why = ("its IV is solved from the mark (iv='self_consistent')" if iv == "self_consistent"
               else "its implied vol is missing, so it is solved from the mark (SPEC §6 A4)")
        marks = _marks_for(snap, iids, solve, why, date)
        rows = np.flatnonzero(solve)
        s, f, c = _solve(marks[rows], S[rows], book.strike[rows], tau[rows], r[rows], q[rows],
                         book.right[rows])
        sigma[rows], failed[rows], codes[rows] = s, f, c
    return sigma, failed, a4, codes


def factor_states(book: Book, snap0: MarketSnapshot, snap1: MarketSnapshot, *,
                  policy: PricingPolicy = _DEFAULT_POLICY, tau_source: str = "expiry_at",
                  iv: str = "snapshot", need_marks: bool = False) -> FactorStates:
    """Per-position states at t0 = snap0.as_of and t1 = snap1.as_of (see the module docstring).

    Raises ValueError for t1 <= t0, an unknown ``tau_source`` / ``iv``, an option row without
    expiry_at under ``tau_source="expiry_at"`` (or without a year-fraction expiry under "roll"),
    an option with tau0 <= 0, a missing spot, a missing q on an option row, a missing IV that
    SPEC §6 A4 cannot solve, a missing mark the IV solve needs, and (``need_marks=True``) a
    missing mark at t0, or at t1 on rows still live at t1.
    """
    _require(book, policy)
    _require_snapshot(snap0, "snap0")
    _require_snapshot(snap1, "snap1")
    if tau_source not in STATE_TAU_SOURCES:
        raise ValueError(f"tau_source must be one of {STATE_TAU_SOURCES} (attribution never mixes "
                         f"sources, L7), got {_short(tau_source)}")
    if iv not in IV_SOURCES:
        raise ValueError(f"iv must be one of {IV_SOURCES}, got {_short(iv)}")
    if not isinstance(need_marks, (bool, np.bool_)):
        raise ValueError(f"need_marks must be a bool, got {_short(need_marks)}")
    dt = snap0.dt_to(snap1)                               # raises "t1 must be after t0"
    n = book.n
    opt = book.is_option
    pid, und = book.position_id, book.underlying_id
    vol_basis, bs_euro, vol_state = _spec_labels(book, policy)
    # ---- tau (L7)
    if tau_source == "expiry_at":
        tau0, _ = book.tau_at(snap0.as_of, tau_source="expiry_at")
        tau1, _ = book.tau_at(snap1.as_of, tau_source="expiry_at")
    else:
        lacking = opt & np.isnan(book.expiry)
        if lacking.any():
            raise ValueError("tau_source='roll' needs a year-fraction expiry (tau at t0) on every "
                             f"option row; NaN at position_id {_ids_text(pid, lacking)}")
        tau0 = np.where(opt, book.expiry, np.nan)
        tau1 = tau0 - dt
    with np.errstate(invalid="ignore"):
        dead = opt & ~(tau0 > 0.0)
    if dead.any():
        raise ValueError(f"option(s) expired at or before t0 (tau0 <= 0) at position_id "
                         f"{_ids_text(pid, dead)}: a book0 option must be live at t0 (contract "
                         "§9.3)")
    # ---- spot, rate, yield
    S = []
    for snap, date in ((snap0, "t0"), (snap1, "t1")):
        try:
            S.append(np.asarray(snap.spot_of(und), dtype=np.float64))
        except ValueError as exc:
            raise ValueError(f"{date}: {exc}") from None
    S0, S1 = S
    q0, q1 = np.full(n, np.nan), np.full(n, np.nan)
    rows = np.flatnonzero(opt)
    if rows.size:
        for snap, qa, date in ((snap0, q0, "t0"), (snap1, q1, "t1")):
            try:
                qa[rows] = snap.q_of(und[rows])
            except ValueError as exc:
                raise ValueError(f"{date}: {exc}") from None
    r0 = np.where(opt, snap0.rate, np.nan)
    r1 = np.where(opt, snap1.rate, np.nan)
    # ---- marks ("traded"; equity marks = spot)
    with np.errstate(invalid="ignore"):
        live1 = opt & (tau1 > 0.0)
    need0 = opt & bool(need_marks)
    need1 = live1 & bool(need_marks)
    mark0 = _marks_for(snap0, book.instrument_id, need0, "need_marks=True", "t0")
    mark1 = _marks_for(snap1, book.instrument_id, need1, "need_marks=True", "t1")
    mark0 = np.where(opt, mark0, S0)
    mark1 = np.where(opt, mark1, S1)
    # ---- sigma (L4a, SPEC §6 A4)
    common = {"vol_basis": vol_basis, "bs_euro": bs_euro, "iv": iv}
    sig0, fail0, fm0, codes0 = _sigma_at(book, snap0, "t0", tau=tau0, S=S0, r=r0, q=q0, **common)
    sig1, fail1, fm1, codes1 = _sigma_at(book, snap1, "t1", tau=tau1, S=S1, r=r1, q=q1, **common)
    frozen = opt & (vol_basis != "bs_iv")
    sig0 = np.where(frozen, vol_state, sig0)
    sig1 = np.where(frozen, vol_state, sig1)
    bs = opt & (vol_basis == "bs_iv")
    not_sc = bs & ~bs_euro if iv == "self_consistent" else np.zeros(n, dtype=bool)
    ill = (codes0 == "low_vega") | (codes1 == "low_vega")
    diagnostics = {
        "as_of0": snap0.as_of, "as_of1": snap1.as_of, "source0": snap0.source,
        "source1": snap1.source, "tau_source": tau_source, "iv": iv, "need_marks": bool(need_marks),
        "n_solved0": int(np.count_nonzero(codes0 != "")),
        "n_solved1": int(np.count_nonzero(codes1 != "")),
        "n_expired_in_period": int(np.count_nonzero(opt & ~live1)),
        "as_of_mismatch": pid[book.as_of != snap0.as_of].tolist(),
    }
    return FactorStates(
        S0=S0, S1=S1, tau0=tau0, tau1=tau1, sigma0=sig0, sigma1=sig1, r0=r0, r1=r1, q0=q0, q1=q1,
        mark0=mark0, mark1=mark1, dt=dt, tau_source=tau_source, iv_source=iv,
        vol_basis=vol_basis, model_state_frozen=frozen, iv_failed0=fail0, iv_failed1=fail1,
        iv_from_mark0=fm0, iv_from_mark1=fm1, iv_ill_posed=ill, iv_codes0=codes0,
        iv_codes1=codes1, iv_not_self_consistent=not_sc, diagnostics=diagnostics,
        position_id=np.asarray(pid, dtype=str))
