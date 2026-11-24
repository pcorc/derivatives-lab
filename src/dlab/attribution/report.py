"""Attribution orchestration: ``attribute`` (one period t0 -> t1), edge-case routing, explain diagnostics.

Purpose
    Explain the P&L of a book between two market snapshots (SPEC_GREEK_PNL §1.3 #4-#5): the
    quantity held over the whole period by Taylor terms with a residual and / or by residual-free
    revaluation (step-wise, Shapley, full); every quantity that changed inside the period by event
    buckets (``dlab.attribution.events``); and explicit cash lines, so that
    ΔNAV = Σ actual(held) + Σ event + Σ cash. Every number lands in one long-format
    ``AttributionResult`` row carrying its method, role, component, measure label, model id and
    a uint32 flag mask; edge cases are routed and flagged, never silently mis-attributed (SPEC
    §10.6 #4). ``explain_diagnostics`` summarizes the residuals against owner-set thresholds.

API
    attribute(book0, snap0, snap1, *, config=AttributionConfig(), policy=PricingPolicy(),
              book1=None, trades=(), settlement=None, fund_cash=None, dividends=None,
              seed=DEFAULT_SEED, check_as_of=True) -> AttributionResult
    ExplainThresholds(abs_floor, rel, label="owner-set");  ExplainThresholds.provisional(abs_floor)
    explain_diagnostics(result, thresholds, *, method=None) -> ExplainDiagnostics

Flow (contract §9.2)
    1. Δt = snap0.dt_to(snap1) (ACT/365F; t1 <= t0 raises); the seed is resolved once (L12) and its
       int base drives every pricing of the run (t0, t1, subsets, cross-checks, Greeks, events).
    2. Split every position_id into held / closed / opened / expired quantities and validate the
       trades (``events.split_positions``). ``book1=None`` = no position changes: book0 minus the
       options expiring by t1, expiry rolled to tau1 (``events.roll_book``); trades then raise.
    3. ``factor_states`` on the held sub-book (book0 rows with n_held != 0, quantity n_held).
    4. Primary method + cross-checks (``config.methods``) on the held sub-book:
         taylor    t0 Greeks from ``price_positions(order=2; 1 for Level A and avg)`` on the t0
                   states (and t1 Greeks for avg), ``taylor_terms`` per (measure, vega_kind,
                   missing-Greek pattern) group; equity rows: delta = E·ΔS, every other term 0.0;
                   Level B+ adds Θ_tt = ``bsm_theta_tt`` (BS European policy required).
         stepwise / shapley   ``stepwise_attribution`` / ``shapley_attribution`` (contract §7).
         full      the whole revaluation as ONE explain component "other" = N(V1 - V0) (no factor
                   split: every factor is "unlisted"), so its residual is 0 with a model actual
                   and marks - model with a marks actual.
    5. actual: "model" = ``full_revaluation`` N(V1 - V0); "marks" = N(mark1 - mark0) (equity marks
       are the spot). With "model", a NaN model actual (IV failure, engine failure, NaN snapshot
       IV) falls back to the marks when both marks exist (flag marks_fallback; that position's V0 / V1
       are then its marks everywhere, events included, so the identity stays consistent).
    6. residual = actual - Σ explain per position and method block, reported, never forced to 0.
    7. info rows (never summed): mark_model_gap = N(mark1 - mark0) - model actual for held option
       positions whose both marks are finite (L15); model_revaluation = model N(V1 - V0) for
       short-dated held options (always, also with a marks actual); delta_convexity (avg mode);
       gamma_theta_net and carry (``config.gamma_theta``; §8 with held-option t0 Greeks, realized /
       implied variance in diagnostics["gamma_theta"]). Event rows (§9.4) and cash rows: one
       financing row per fund (0.0 + financing_not_supplied without ``fund_cash``) and a dividend
       row per entry of ``dividends`` (equity positions only; None while equity rows exist ->
       dividends_not_supplied on the equity actual rows).

Routing (contract §9.3; one test each in tests/attribution/test_routing.py)
    expired in period (tau1 <= 0)     excluded from Taylor and revaluation; event "expiry" =
                                      n_exp·M·[payoff(S_settle) - V0]; expired_in_period
    missing settlement                expiry NaN (never S1) + diagnostics; missing_settlement
    short-dated (tau0 < threshold)    Taylor reported + model_revaluation info row; short_dated
    IV failure at t0                  every component NaN (t0 Greeks need sigma0), actual from
                                      marks, residual NaN; iv_failed, marks_fallback
    IV failure at t1 only             Taylor vega / vanna / volga / veta NaN, the other terms
                                      finite; revaluation NaN; actual from marks; same flags
    IV from mark (SPEC §6 A4)         normal path; iv_from_mark.  low_vega solve: iv_ill_posed
    sigma -> 0 / at_lower_bound       normal path (Phase-2 forward-moneyness limits, GP-14)
    Dirac cell (R2)                   that term NaN, residual NaN; dirac_cell
    engine failure                    affected components and the model actual NaN, actual from
                                      marks when present; engine_error (+ marks_fallback)
    Greek not computed                component NaN where its move is nonzero (§6); greek_missing
    model-parameter vol (L4a)         Δσ ≡ 0, vol terms 0.0; model_state_frozen on every row
    stochastic engine                 monte_carlo; per-position SE in diagnostics["stderr"]
    raising: see ``events`` (trades, contract identity, expiring positions, tau0 <= 0), t1 <= t0,
    missing spot / q / bs_iv IV (when A4 cannot apply) / a needed mark (ValueError naming ids), a
    PricingPolicy by_* key that routes no option row of book0 or book1 (a typo; review R3-EXP-01).
    ``check_as_of=False`` is the explicit opt-out of the as_of checks: under tau_source "roll" the
    held rows (``factor_states``) and the closed / opened event rows then all take their stored
    year fraction as the tau at their snapshot (otherwise a stale stored tau raises, review
    R3-EXP-02).
    A spot, or a mark under actual_source="marks", is missing when its key is absent OR holds a
    stored NaN (MarketSnapshot's missing data): both raise for the same rows (spots of held and
    closed / expiring rows at t0, of held and opened rows and options settling at S1 at t1;
    marks of the option rows among them), so no NaN row is ever emitted without a flag. A NaN
    snapshot IV keeps its flagged route (iv_failed); a NaN ``settlement`` entry is the
    missing-settlement route; a NaN ``fund_cash`` or ``dividends`` entry raises naming the id.

Row labels (contract §9.1, §0.4; ERRATA GP-27)
    explain / residual / info rows: the position's pricing measure ("traded" for equity);
    actual: "traded" when it comes from marks, else the pricing measure; event rows closed_trade,
    new_trade and expiry follow the source of the V they contain (pricing measure for a model V,
    "traded" for a mark); intraperiod_trading and fees contain trade prices and fees only and are
    "traded"; cash rows "traded"; model_id = the engine id ("equity" for shares, "cash" for cash
    rows). Every row of a model-parameter position carries model_state_frozen.

Result diagnostics (``AttributionResult.diagnostics``)
    seed (the resolved int base), seed_drawn, seed_from_generator, crn (True), position_seeds
    (stochastic rows); engine_errors ((where, position_id, cell or subset, message), at most 100)
    and n_engine_errors; warnings / n_warnings; stderr {position_id: (SE of V0, SE of V1)} for
    stochastic rows; iv_codes {position_id: (code0, code1)} for held rows with an IV solve;
    taylor_missing (Greeks None and needed); gamma_theta (with ``config.gamma_theta``); expiry
    {position_id: underlying_id, n_expired, S_settle, settle_source, payoff, V0};
    missing_settlement [(position_id, underlying_id)]; nav_identity {delta_nav, rows_total, gap,
    scale, units}; t0, t1, dt, tau_source, iv, actual_source, methods, short_dated_tau,
    book1_derived, split (counts), held (held position ids), n_held.

Explain diagnostics (contract §9.5; SPEC §7.2 #9, catalog GP.C17)
    per held position of one method block: actual, explained = Σ explain, residual, ratio =
    explained / actual (NaN where |actual| <= abs_floor) and outlier = |ε| > max(abs_floor,
    rel·|actual|); summary over rows with finite residual and actual (explicit mask; n_missing
    reported): n, n_outliers, mean, sd (ddof 1), max|ε|, Σε and Σ|ε| / Σ|actual|;
    diagnostics["cross_check"][other method]: |explained - explained_other| per position, its
    maximum, and |Σ explained - Σ explained_other|, over the positions finite in both blocks
    (aligned by position_id; a position absent from, or NaN in, the other block counts in
    n_missing). Only blocks present in the result's rows are compared, so a ``select`` view that
    keeps one method gives that block's statistics with no cross-check. ``ExplainThresholds``
    has no defaults (owner sets production thresholds); ``provisional(abs_floor)`` uses
    rel = 5%.

Units
    Every row value is currency for the whole position (N = n·M applied); Δt years (ACT/365F);
    flags uint32 over ``_schema.FLAGS``; diagnostics state their own units.

Sources: Phase 3 interface contract §0.2 (L1-L4a, L7, L10, L12, L15), §0.4, §9.1-§9.5, §9.7;
    IMPLEMENTATION_PLAN.md §7; SPEC_GREEK_PNL_ATTRIBUTION §1.3, §3.6 (residual), §3.7, §3.8, §5.2,
    §6 A4-A7 (edge cases), §7.2 #3-#9, §8 Phase 3, §10.6; specs/COMPONENT_CATALOG.md GP.C07,
    GP.C14, GP.C16, GP.C17, GP.C20 (events part); ERRATA GP-03, GP-04, GP-11, GP-14, GP-16,
    GP-19, GP-26, GP-27, HP-28. Tags: Taylor / revaluation [M]; Shapley [H]; events, cash lines,
    B+, explain thresholds [X].

Limitations
    * Positions held over the period are attributed on the held quantity n_held; the closed and
      opened parts are valued at trade prices against V0 / V1 (no intraday market states).
    * Model-parameter vols (Merton sigma, Heston v0) are frozen over the period (no
      recalibration, GP.C20 -> P7); with a marks actual any recalibration effect lands in the
      residual.
    * The Taylor residual of a short-dated or large move is large by design (GP-16 / GP-26):
      reported, never corrected; the model_revaluation info row gives the model P&L alongside.
    * Monte Carlo rows carry the SE of the revalued values only (paired SEs deferred, §13).
    * Rows of one position keep its book0 ids (fund, structure); moving a position between funds
      inside a period is not represented.
    * A position with n_held = 0, no trades and no expiry (e.g. a zero-quantity row in both
      books) produces no rows.
    * Method "full" books the whole revaluation as the single explain component "other" (all five
      factors "unlisted"; the flag unlisted_factor_moved is not set for it), so its residual
      meets the contract's revaluation tolerance (§9.2 step 6) instead of equalling the actual.
    * ``explain_diagnostics`` thresholds are provisional until calibrated on history (§13).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.rng import DEFAULT_SEED
from ..core.result import GreekVector
from ..core.snapshot import MarketSnapshot
from ..data.schemas import TradeRow
from ..exposure.book import UNSTRUCTURED, Book
from ..exposure.pricing import PricingPolicy, price_positions, resolve_book_seed, snapshot_states
from ._schema import COMPONENT_ROLE, FLAG_DTYPE, flag_bit
from .events import (PositionSplit, event_values, financing, option_payoff, roll_book,
                     settlement_prices, split_positions)
from .result import CASH_ID, RESULT_UNITS, AttributionConfig, AttributionResult
from .revaluation import full_revaluation, shapley_attribution, stepwise_attribution
from .states import factor_states, self_consistent_iv
from .taylor import AVG_COMPONENTS, LEVEL_COMPONENTS, TRUNCATION, bsm_theta_tt, taylor_terms
from .variance import gamma_theta

__all__ = ["attribute", "ExplainThresholds", "ExplainDiagnostics", "explain_diagnostics",
           "PROVISIONAL_LABEL", "DIAGNOSTICS_UNITS"]

#: label of ``ExplainThresholds.provisional`` (contract §9.5)
PROVISIONAL_LABEL = "provisional (SPEC §7.2 proposal; calibration on history is deferred)"
_CASH_MODEL_ID = "cash"
_MAX_IDS = 10
_DEFAULT_CONFIG = AttributionConfig()
_DEFAULT_POLICY = PricingPolicy()


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ids_text(ids: np.ndarray, mask: np.ndarray) -> str:
    vals = list(dict.fromkeys(ids[mask].tolist()))
    shown = ", ".join(repr(v) for v in vals[:_MAX_IDS])
    return shown + (f" (+{len(vals) - _MAX_IDS} more)" if len(vals) > _MAX_IDS else "")


def _bits(mask: Any, name: str) -> np.ndarray:
    """uint32 array: flag ``name`` where ``mask`` is True."""
    m = np.asarray(mask, dtype=bool)
    return np.where(m, FLAG_DTYPE(flag_bit(name)), FLAG_DTYPE(0)).astype(FLAG_DTYPE)


# ============================================================================ input validation

def _require(x: Any, cls: type, name: str, what: str) -> None:
    if not isinstance(x, cls):
        raise ValueError(f"{name} must be a {what}, got {type(x).__name__}")


def _check_as_of(book: Book, snap: MarketSnapshot, bname: str, sname: str) -> None:
    bad = book.as_of != np.datetime64(snap.as_of, "us")
    if bad.any():
        raise ValueError(f"{bname}.as_of must equal {sname}.as_of = {snap.as_of} (check_as_of=True); differs "
                         f"at position_id {_ids_text(book.position_id, bad)}")


def _check_policy_keys(policy: PricingPolicy, book0: Book, book1: Book | None) -> None:
    """Every by_* key of the policy must route an option row of book0 or of book1 (review R3-EXP-01:
    a typo would leave its rows on the default spec). The period's sub-books (held, closed, opened)
    are priced under the whole policy, so a key may match one book only; a key matching neither
    raises before any pricing, naming it (``PricingPolicy.restricted_to`` cannot help here)."""
    um0 = policy.unmatched_keys(book0)
    if not um0 or book1 is None:
        both = um0
    else:
        um1 = policy.unmatched_keys(book1)
        both = {name: tuple(k for k in keys if k in set(um1.get(name, ()))) for name, keys in um0.items()}
        both = {name: keys for name, keys in both.items() if keys}
    if both:
        desc = "; ".join(f"{name} {list(keys[:_MAX_IDS])}" + (f" (+{len(keys) - _MAX_IDS} more)"
                                                             if len(keys) > _MAX_IDS else "")
                         for name, keys in both.items())
        raise ValueError(f"PricingPolicy keys name no option row of book0 or book1: {desc}. A key that matches "
                         "nothing prices nothing, so a typo would leave its rows on the default spec (by_* specs "
                         "apply to option rows only); fix the ids")


def _real_map(m: Any, name: str, *, nonneg: bool, nan: str | None = None) -> dict[str, float] | None:
    """Validate an id -> amount mapping. ``nan``: None keeps NaN (a documented missing route, e.g.
    settlement); else NaN raises with that hint."""
    if m is None:
        return None
    if not isinstance(m, Mapping):
        raise ValueError(f"{name} must be a mapping id -> amount, got {_short(m)}")
    out: dict[str, float] = {}
    for k, v in m.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"{name} keys must be non-empty str ids, got {_short(k)}")
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name}[{k!r}] must be a real number, got {_short(v)}")
        v = float(v)
        if nan is not None and math.isnan(v):
            raise ValueError(f"{name}[{k!r}] is NaN: {nan}")
        if math.isinf(v):
            raise ValueError(f"{name}[{k!r}] is {v!r}: ±inf is not a valid amount (D-inf; NaN marks a "
                             "missing value)")
        if nonneg and v < 0.0:
            raise ValueError(f"{name}[{k!r}] must be >= 0, got {v!r}")
        out[k] = v
    return out


def _trade_tuple(trades: Any) -> tuple:
    if isinstance(trades, TradeRow):
        return (trades,)
    if trades is None or isinstance(trades, (str, bytes, Mapping)):
        raise ValueError(f"trades must be a sequence of dlab.data.TradeRow, got {_short(trades)}")
    try:
        return tuple(trades)
    except TypeError:
        raise ValueError(f"trades must be a sequence of dlab.data.TradeRow, got {_short(trades)}") from None


def _spec_columns(book: Book | None, policy: PricingPolicy) -> dict[str, np.ndarray]:
    """Per-row labels of the resolved specs (equity: traded / equity / '' / False)."""
    if book is None:
        e = np.empty(0, dtype=str)
        return {"spec": np.empty(0, dtype=object), "measure": e, "model_id": e, "vol_basis": e,
                "stochastic": np.empty(0, dtype=bool), "bs_euro": np.empty(0, dtype=bool)}
    specs = policy.resolve(book)
    table: dict[int, int] = {}
    distinct: list = []
    code = np.empty(book.n, dtype=np.int64)
    for i, s in enumerate(specs.tolist()):                  # one pass: code the distinct specs
        j = table.get(id(s))
        if j is None:
            j = table[id(s)] = len(distinct)
            distinct.append(s)
        code[i] = j

    def lab(fn, dtype):
        return np.array([fn(s) for s in distinct], dtype=dtype)[code]

    return {
        "spec": specs,
        "measure": lab(lambda s: "traded" if s is None else s.measure, str),
        "model_id": lab(lambda s: "equity" if s is None else s.model_id, str),
        "vol_basis": lab(lambda s: "" if s is None else s.vol_basis, str),
        "stochastic": lab(lambda s: s is not None and bool(s.stochastic), bool),
        "bs_euro": lab(lambda s: s is not None and not s.is_callable and s.model == "black_scholes", bool)
        & (book.style == "european"),
    }


def _union_labels(split: PositionSplit, lab0: dict, lab1: dict) -> dict[str, np.ndarray]:
    in0 = split.in_book0
    out = {}
    for k in ("measure", "model_id", "vol_basis", "stochastic"):
        a0, a1 = lab0[k], lab1[k]
        src = np.concatenate([a0, a1])
        out[k] = src[np.where(in0, split.row0, a0.shape[0] + split.row1)]
    return out


# ============================================================================ single-date values

def _stored_nan(mapping: Mapping[str, float], keys: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """bool (P,): the ``rows`` whose key is present in ``mapping`` with a NaN value (an absent key
    is False here: the downstream lookups raise for it). O(len(mapping)) when nothing is NaN."""
    out = np.zeros(rows.shape, dtype=bool)
    if not mapping or not rows.any():
        return out
    nan = np.isnan(np.fromiter(mapping.values(), dtype=np.float64, count=len(mapping)))
    if nan.any():
        bad = [k for k, b in zip(mapping.keys(), nan.tolist()) if b]
        out[rows] = np.isin(keys[rows], np.array(bad, dtype=str))
    return out


def _check_stored_nan(split: PositionSplit, snap0: MarketSnapshot, snap1: MarketSnapshot, *,
                      marks_src: bool) -> None:
    """Raise ValueError naming the ids where a spot (or, with a marks actual, an option mark) the run
    reads is a stored NaN. MarketSnapshot keeps NaN as missing data, and a missing spot or needed
    mark raises (contract §9.3 last row, L10): the row sets mirror those where an ABSENT key raises
    downstream, so the two take one route. Spots: held and closed / expiring rows at t0; held,
    opened and options settling at S1 at t1. Marks (actual_source="marks"): the option rows among
    held and closed / expiring (t0) and held and opened (t1)."""
    held = split.n_held != 0.0
    need0 = split.in_book0 & ((split.n_closed != 0.0) | (split.n_expired != 0.0)) & ~held
    need1 = split.in_book1 & (split.n_opened != 0.0) & ~held
    settle1 = split.expiring & split.expires_at_t1 & (split.n_expired != 0.0)
    opt = split.is_option
    for date, snap, spot_rows, mark_rows in (("t0", snap0, held | need0, held | need0),
                                             ("t1", snap1, held | need1 | settle1, held | need1)):
        bad = _stored_nan(snap.spot, split.underlying_id, spot_rows)
        if bad.any():
            raise ValueError(f"MarketSnapshot.spot at {date} is NaN (missing data) for underlying_id(s) "
                             f"{_ids_text(split.underlying_id, bad)}, needed by position_id(s) "
                             f"{_ids_text(split.position_id, bad)}: a stored NaN raises like an absent key "
                             "(contract §9.3, L10)")
        if marks_src:
            bad = _stored_nan(snap.option_mark, split.instrument_id, mark_rows & opt)
            if bad.any():
                raise ValueError(f"MarketSnapshot.option_mark at {date} is NaN (missing data) for "
                                 f"instrument_id(s) {_ids_text(split.instrument_id, bad)} (position_id(s) "
                                 f"{_ids_text(split.position_id, bad)}): actual_source='marks' values the "
                                 "traded quantity at its mark; a stored NaN raises like an absent key "
                                 "(contract §9.3, L10)")


def _date_values(book: Book, snap: MarketSnapshot, *, policy: PricingPolicy, tau_source: str,
                 iv: str, base: int, date: str, allow_stale_tau: bool) -> dict[str, Any]:
    """Model value per unit of each row of ``book`` at one snapshot, with the sigma rules of
    ``factor_states`` (L4a, SPEC §6 A4, self-consistent IV); used for the closed / expiring (t0)
    and opened (t1) quantities that are not held over the period. ``allow_stale_tau`` (=
    ``not check_as_of``) lets a "roll" row whose book as_of differs from the snapshot use its
    stored fraction, as ``factor_states`` does for the held rows."""
    n = book.n
    ts = "expiry_at" if tau_source == "expiry_at" else "option.expiry"
    st = snapshot_states(book, snap, policy=policy, tau_source=ts, missing="nan",
                         allow_stale_tau=allow_stale_tau)
    miss = st["diagnostics"]["missing"]
    if miss.get("spot"):
        raise ValueError(f"{date}: MarketSnapshot.spot has no entry for underlying_id(s) "
                         f"{', '.join(repr(u) for u in miss['spot'][:_MAX_IDS])}")
    if miss.get("div_yield"):
        raise ValueError(f"{date}: MarketSnapshot.div_yield has no entry for underlying_id(s) "
                         f"{', '.join(repr(u) for u in miss['div_yield'][:_MAX_IDS])}; pass 0.0 explicitly")
    S, tau, r, q = st["S"], st["tau"], st["r"], st["q"]
    sigma = np.array(st["sigma"], dtype=np.float64)
    lab = _spec_columns(book, policy)
    opt = book.is_option
    iids = book.instrument_id
    bs = opt & (st["vol_basis"] == "bs_iv")
    bs_euro = lab["bs_euro"] & opt
    present = np.zeros(n, dtype=bool)
    if bs.any():
        ivmap = snap.implied_vol
        present[bs] = np.array([i in ivmap for i in iids[bs].tolist()], dtype=bool)
    failed = np.zeros(n, dtype=bool)
    from_mark = np.zeros(n, dtype=bool)
    not_sc = np.zeros(n, dtype=bool)
    codes = np.full(n, "", dtype="<U24")
    if iv == "self_consistent":
        solve = bs_euro
        not_sc = bs & ~bs_euro
        reads = not_sc
    else:
        solve = bs & bs_euro & (~present | np.isnan(sigma))
        from_mark = solve.copy()
        reads = bs & ~bs_euro
    hard = reads & ~present
    if hard.any():
        raise ValueError(f"MarketSnapshot.implied_vol at {date} has no entry for instrument_id(s) "
                         f"{_ids_text(iids, hard)}: a missing IV is solved from the mark only for European "
                         "black_scholes rows (SPEC §6 A4); IV inversion for other engines is deferred "
                         "(contract §13)")
    nan_iv = reads & present & np.isnan(sigma)
    failed |= nan_iv
    codes[nan_iv] = "nan_snapshot_iv"
    if solve.any():
        marks = snap.option_mark
        absent = solve & ~np.array([i in marks for i in iids.tolist()], dtype=bool)
        if absent.any():
            why = ("iv='self_consistent' solves the IV from the mark" if iv == "self_consistent"
                   else "its implied vol is missing, so it is solved from the mark (SPEC §6 A4)")
            raise ValueError(f"MarketSnapshot.option_mark at {date} has no entry for instrument_id(s) "
                             f"{_ids_text(iids, absent)}: {why}")
        rows = np.flatnonzero(solve)
        s, f, c = self_consistent_iv(book.select(rows), snap, tau=tau[rows], policy=policy)
        sigma[rows], failed[rows], codes[rows] = s, f, c
    bp = price_positions(book, S=S, tau=tau, r=r, sigma=sigma, q=q, policy=policy, seed=base)
    mark = np.where(opt, snap.mark_of(iids, missing="nan") if opt.any() else np.nan, S)
    return {"value": np.asarray(bp.value, dtype=np.float64), "stderr": np.asarray(bp.stderr),
            "engine_error": np.asarray(bp.flags["engine_error"], dtype=bool), "iv_failed": failed,
            "iv_from_mark": from_mark, "iv_ill_posed": codes == "low_vega",
            "iv_not_self_consistent": not_sc, "mark": mark, "codes": codes, "prices": bp}


def _date_marks(book: Book, snap: MarketSnapshot, date: str) -> np.ndarray:
    """Traded values per unit (option marks, equity spots); an absent mark raises naming ids."""
    opt = book.is_option
    iids = book.instrument_id
    if opt.any():
        marks = snap.option_mark
        absent = opt & ~np.array([i in marks for i in iids.tolist()], dtype=bool)
        if absent.any():
            raise ValueError(f"MarketSnapshot.option_mark at {date} has no entry for instrument_id(s) "
                             f"{_ids_text(iids, absent)}: actual_source='marks' values the traded "
                             "quantity at its mark")
    S = np.asarray(snap.spot_of(book.underlying_id), dtype=np.float64).reshape(book.n)
    if not opt.any():
        return S
    return np.where(opt, snap.mark_of(iids, missing="nan"), S)


# ============================================================================ the Taylor block

def _greek_groups(opt_rows: np.ndarray, gbps: list, fields: tuple[str, ...], measure: np.ndarray,
                  vega_kind: np.ndarray) -> list[tuple[np.ndarray, tuple[bool, ...], str, str]]:
    """Option rows grouped by (measure, vega_kind, missing-Greek pattern over every BookPrices)."""
    if opt_rows.size == 0:
        return []
    miss = np.zeros((opt_rows.size, len(fields)), dtype=bool)
    for bp in gbps:
        miss |= np.vstack([np.asarray(bp.greeks_missing[f], dtype=bool)[opt_rows] for f in fields]).T
    m_lab, m_code = np.unique(measure[opt_rows], return_inverse=True)
    k_lab, k_code = np.unique(vega_kind[opt_rows], return_inverse=True)
    m_code = np.asarray(m_code, dtype=np.int64).ravel()               # .ravel(): numpy 2.0.x inverse shape
    k_code = np.asarray(k_code, dtype=np.int64).ravel()
    bits = miss.astype(np.int64) @ (np.int64(1) << np.arange(len(fields), dtype=np.int64))
    key = (m_code * k_lab.size + k_code) * (np.int64(1) << len(fields)) + bits
    uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
    inv = np.asarray(inv, dtype=np.int64).ravel()
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=uniq.size))]
    out = []
    for g in range(uniq.size):
        j = int(first[g])
        rows = opt_rows[order[bounds[g]:bounds[g + 1]]]
        out.append((rows, tuple(miss[j].tolist()), str(m_lab[m_code[j]]), str(k_lab[k_code[j]])))
    return out


def _greek_vector(bp: Any, rows: np.ndarray, fields: tuple[str, ...], pattern: tuple[bool, ...],
                  kind: str) -> GreekVector:
    kw = {f: (None if absent else np.asarray(getattr(bp.greeks, f), dtype=np.float64)[rows])
          for f, absent in zip(fields, pattern)}
    return GreekVector(**kw, vega_kind=kind)


def _taylor_block(hbook: Book, states: Any, cfg: AttributionConfig, policy: PricingPolicy,
                  base: int) -> dict[str, Any]:
    """Taylor components (nh,) per name, block flags and the t0 Greek prices of the held book."""
    avg = cfg.greek_eval == "avg"
    level = cfg.level
    order = 2 if level in ("B", "B+") else 1
    nh = hbook.n
    zero = np.zeros((1, 5), dtype=bool)
    st0 = {k: v[0] for k, v in states.state(zero).items()}
    g0 = price_positions(hbook, S=st0["S"], tau=st0["tau"], r=st0["r"], sigma=st0["sigma"], q=st0["q"],
                         policy=policy, greeks=True, order=order, seed=base)
    gbps = [g0]
    g1 = None
    if avg:
        st1 = {k: v[0] for k, v in states.state(~zero).items()}
        g1 = price_positions(hbook, S=st1["S"], tau=st1["tau"], r=st1["r"], sigma=st1["sigma"],
                             q=st1["q"], policy=policy, greeks=True, order=1, seed=base)
        gbps.append(g1)
    names = AVG_COMPONENTS if avg else LEVEL_COMPONENTS[level]
    fields = tuple(c for c in names if c != "theta_tt")
    mv = states.moves()
    N = hbook.units
    comps = {c: np.zeros(nh) for c in names}
    conv = np.zeros(nh) if avg else None
    eq = hbook.is_equity
    with np.errstate(invalid="ignore"):
        comps["delta"][eq] = N[eq] * mv["dS"][eq]
        if avg:
            conv[eq] = 0.0
    opt = np.flatnonzero(hbook.is_option)
    theta_tt = None
    if level == "B+" and opt.size:
        theta_tt = np.full(nh, np.nan)
        theta_tt[opt] = bsm_theta_tt(st0["S"][opt], hbook.strike[opt], st0["tau"][opt], st0["r"][opt],
                                     st0["sigma"][opt], st0["q"][opt], hbook.right[opt])
    greek_missing = np.zeros(nh, dtype=bool)
    missing_names: set[str] = set()
    for rows, pattern, meas, kind in _greek_groups(opt, gbps, fields, g0.measure, g0.vega_kind):
        gv0 = _greek_vector(g0, rows, fields, pattern, kind)
        gv1 = _greek_vector(g1, rows, fields, pattern, kind) if avg else None
        tt = taylor_terms(gv0, dS=mv["dS"][rows], dsigma=mv["dsigma"][rows], dt=mv["dt"],
                          dr=mv["dr"][rows], dq=mv["dq"][rows], N=N[rows],
                          level=None if avg else level, greek_eval=cfg.greek_eval, g1=gv1,
                          theta_tt=None if theta_tt is None else theta_tt[rows], measure=meas)
        for c in names:
            comps[c][rows] = np.asarray(tt.components[c], dtype=np.float64)
        if avg:
            conv[rows] = np.asarray(tt.info["delta_convexity"], dtype=np.float64)
        missing_names.update(tt.missing)
        for f, absent in zip(fields, pattern):
            if absent:
                greek_missing[rows] |= np.isnan(comps[f][rows])
    dirac = np.zeros(nh, dtype=bool)
    eng = np.zeros(nh, dtype=bool)
    for bp in gbps:
        dirac |= np.asarray(bp.flags["dirac_cell"], dtype=bool)
        eng |= np.asarray(bp.flags["engine_error"], dtype=bool)
    flags = (_bits(greek_missing, "greek_missing") | _bits(dirac, "dirac_cell")
             | _bits(eng, "engine_error") | _bits(np.full(nh, avg), "uses_t1_information"))
    return {"components": comps, "flags": flags, "g0": g0, "g1": g1, "delta_convexity": conv,
            "missing": tuple(sorted(missing_names)), "dirac": dirac}


# ============================================================================ row assembly

_ROW_KEYS = ("position_id", "instrument_id", "underlying_id", "fund_id", "structure_id", "method",
             "role", "component", "measure", "model_id", "link_id", "value", "flags")


class _Rows:
    """Accumulates result rows as column chunks (concatenated once at the end)."""

    def __init__(self) -> None:
        self.parts: dict[str, list[np.ndarray]] = {k: [] for k in _ROW_KEYS}

    def add(self, *, ids: tuple, method: str, role: Any, component: Any, measure: Any, model_id: Any,
            value: np.ndarray, flags: np.ndarray, link: Any = "") -> None:
        k = int(np.asarray(value).shape[0])
        if k == 0:
            return

        def col(x: Any) -> np.ndarray:
            a = np.asarray(x)
            return np.full(k, x) if a.ndim == 0 else a

        for key, v in zip(_ROW_KEYS[:5], ids):
            self.parts[key].append(col(v))
        for key, v in (("method", method), ("role", role), ("component", component), ("measure", measure),
                       ("model_id", model_id), ("link_id", link)):
            self.parts[key].append(col(v))
        self.parts["value"].append(np.asarray(value, dtype=np.float64))
        self.parts["flags"].append(np.asarray(flags, dtype=FLAG_DTYPE))

    def columns(self) -> dict[str, np.ndarray]:
        out = {}
        for k, chunks in self.parts.items():
            if chunks:
                out[k] = np.concatenate(chunks)
            elif k == "value":
                out[k] = np.empty(0)
            elif k == "flags":
                out[k] = np.empty(0, dtype=FLAG_DTYPE)
            else:
                out[k] = np.empty(0, dtype="<U1")
        out["value"] = out["value"] + 0.0                   # -0.0 -> 0.0 (NaN stays NaN)
        return out


def _ids(split: PositionSplit, u: np.ndarray, repeat: int = 1) -> tuple:
    cols = (split.position_id, split.instrument_id, split.underlying_id, split.fund_id, split.structure_id)
    if repeat == 1:
        return tuple(c[u] for c in cols)
    return tuple(np.repeat(c[u], repeat) for c in cols)


def _block_rows(rows: _Rows, split: PositionSplit, hp: np.ndarray, method: str, comps: Mapping,
                actual: np.ndarray, meas: np.ndarray, meas_actual: np.ndarray, model_id: np.ndarray,
                flags: np.ndarray, actual_flags: np.ndarray) -> np.ndarray:
    """explain rows (components in order), residual and actual per held position (position-major).
    Returns the residual (nh,)."""
    names = list(comps)
    nh = hp.size
    expl = np.column_stack([np.asarray(comps[c], dtype=np.float64) for c in names]) if names \
        else np.zeros((nh, 0))
    with np.errstate(invalid="ignore"):
        explained = expl.sum(axis=1) if names else np.zeros(nh)
        residual = actual - explained
    c = len(names) + 2
    vals = np.column_stack([expl, residual, actual])
    comp = np.array(names + ["residual", "actual"])
    role = np.array(["explain"] * len(names) + ["residual", "actual"])
    mt = np.empty((nh, c), dtype=np.result_type(meas.dtype, meas_actual.dtype))
    mt[:] = meas[:, None]
    mt[:, -1] = meas_actual
    fl = np.repeat(flags[:, None], c, axis=1)
    fl[:, -1] |= actual_flags
    rows.add(ids=_ids(split, hp, c), method=method, role=np.tile(role, nh), component=np.tile(comp, nh),
             measure=mt.ravel(), model_id=np.repeat(model_id, c), value=vals.ravel(), flags=fl.ravel())
    return residual


# ============================================================================ attribute

def attribute(book0: Book, snap0: MarketSnapshot, snap1: MarketSnapshot, *,
              config: AttributionConfig = _DEFAULT_CONFIG, policy: PricingPolicy = _DEFAULT_POLICY,
              book1: Book | None = None, trades: Sequence[TradeRow] = (),
              settlement: Mapping[str, float] | None = None, fund_cash: Mapping[str, float] | None = None,
              dividends: Mapping[str, float] | None = None, seed: Any = DEFAULT_SEED,
              check_as_of: bool = True) -> AttributionResult:
    """Attribute the P&L of ``book0`` from t0 = ``snap0.as_of`` to t1 = ``snap1.as_of``.

    ``book1``: positions at t1 (None = no position changes; then ``trades`` must be empty);
    ``trades``: TradeRow executions in (t0, t1]; ``settlement``: {underlying_id: S_settle} for
    options expiring before t1; ``fund_cash``: {fund_id: cash balance at t0}; ``dividends``:
    {position_id: cash received on the held quantity} (equity positions). ``seed`` is resolved
    once (L12). With ``check_as_of`` each book's as_of must equal its snapshot's (False is the
    explicit opt-out, also for the stored year fractions of "roll" event rows). Returns the
    long-format ``AttributionResult`` (module docstring); raises ValueError on invalid input.
    """
    _require(book0, Book, "book0", "dlab.exposure.book.Book")
    _require(snap0, MarketSnapshot, "snap0", "dlab.core.MarketSnapshot")
    _require(snap1, MarketSnapshot, "snap1", "dlab.core.MarketSnapshot")
    _require(config, AttributionConfig, "config", "dlab.attribution.result.AttributionConfig")
    _require(policy, PricingPolicy, "policy", "dlab.exposure.pricing.PricingPolicy")
    if book1 is not None:
        _require(book1, Book, "book1", "dlab.exposure.book.Book or None")
    if not isinstance(check_as_of, (bool, np.bool_)):
        raise ValueError(f"check_as_of must be a bool, got {_short(check_as_of)}")
    dt = snap0.dt_to(snap1)                                      # raises "t1 must be after t0"
    t0, t1 = np.datetime64(snap0.as_of, "us"), np.datetime64(snap1.as_of, "us")
    trades = _trade_tuple(trades)
    derived = book1 is None
    if derived and trades:
        raise ValueError("book1=None means no position changes over the period, so trades must be empty; "
                         "pass book1 (the positions at t1) together with the trades")
    if check_as_of:
        _check_as_of(book0, snap0, "book0", "snap0")
        if not derived:
            _check_as_of(book1, snap1, "book1", "snap1")
    settlement = _real_map(settlement, "settlement", nonneg=True)          # NaN = missing (§9.3 route)
    dividends = _real_map(dividends, "dividends", nonneg=False,
                          nan="a dividend must be a real amount (omit the key for no dividend, or pass "
                              "dividends=None to flag dividends_not_supplied)")
    cfg = config
    ts = cfg.tau_source
    marks_src = cfg.actual_source == "marks"
    base, seed_info = resolve_book_seed(seed)
    lab0 = _spec_columns(book0, policy)
    if cfg.level == "B+":
        bad = book0.is_option & ~lab0["bs_euro"]
        if bad.any():
            raise ValueError("Taylor level 'B+' needs a European black_scholes spec for every option row (its "
                             "theta_tt is the generalized-BSM bsm_theta_tt; contract §9.1); not at position_id "
                             f"{_ids_text(book0.position_id, bad)}")

    # ---- 2. split
    b1 = roll_book(book0, t1, dt=dt, tau_source=ts) if derived else book1
    _check_policy_keys(policy, book0, b1)
    split = split_positions(book0, b1, trades, t0=t0, t1=t1, tau_source=ts)
    P = split.n
    lab = _union_labels(split, lab0, _spec_columns(b1, policy))
    meas_u, model_u = lab["measure"], lab["model_id"]
    opt_u = split.is_option
    thr = cfg.short_dated_threshold(dt)
    with np.errstate(invalid="ignore"):
        short_u = opt_u & split.in_book0 & (split.tau0 < thr)
    pos_flags = (_bits(opt_u & (lab["vol_basis"] != "bs_iv"), "model_state_frozen")
                 | _bits(lab["stochastic"], "monte_carlo") | _bits(split.expiring, "expired_in_period")
                 | _bits(short_u, "short_dated"))
    # cash inputs are validated before any pricing
    funds = sorted(set(book0.fund_id.tolist()) | (set(b1.fund_id.tolist()) if b1 is not None else set()))
    fin, supplied = financing(fund_cash, funds, rate=snap0.rate, dt=dt)
    div_keys = sorted(dividends) if dividends else []
    div_u = np.searchsorted(split.position_id, div_keys) if div_keys else np.empty(0, dtype=np.int64)
    for k, j in zip(div_keys, div_u.tolist()):
        if j >= P or split.position_id[j] != k:
            raise ValueError(f"dividends[{k!r}]: position_id {k!r} is in neither book0 nor book1")
        if split.kind[j] != "equity":
            raise ValueError(f"dividends[{k!r}]: position_id {k!r} is an option; options receive no "
                             "dividends (their q is in the pricing); pass dividends for equity positions")
    _check_stored_nan(split, snap0, snap1, marks_src=marks_src)
    V0 = np.full(P, np.nan)
    V1 = np.full(P, np.nan)
    v0_marks = np.zeros(P, dtype=bool)
    v1_marks = np.zeros(P, dtype=bool)
    val_flags = np.zeros(P, dtype=FLAG_DTYPE)
    errors: list = []
    seeds: dict = {}
    warnings: list = []
    stderr: dict = {}

    def collect(where: str, diag: dict) -> None:
        seeds.update(diag.get("position_seeds", {}))
        errors.extend((where,) + tuple(e) for e in diag.get("engine_errors", []))
        warnings.extend(diag.get("warnings", []))

    rows = _Rows()
    diagnostics: dict[str, Any] = {}

    # ---- 3.-6. the held sub-book
    hp = np.flatnonzero(split.n_held != 0.0)
    nh = hp.size
    if nh:
        hbook = book0.select(split.row0[hp]).with_quantity(split.n_held[hp])
        states = factor_states(hbook, snap0, snap1, policy=policy, tau_source=ts, iv=cfg.iv,
                               need_marks=marks_src)
        rv_full = full_revaluation(hbook, states, policy=policy, seed=base)
        collect("full", rv_full.diagnostics)
        N = hbook.units
        model_actual = np.asarray(rv_full.full, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            marks_actual = N * (states.mark1 - states.mark0)
        if marks_src:
            actual = marks_actual
            from_marks = np.ones(nh, dtype=bool)
            fallback = np.zeros(nh, dtype=bool)
        else:
            fallback = np.isnan(model_actual) & ~np.isnan(marks_actual)
            actual = np.where(fallback, marks_actual, model_actual)
            from_marks = fallback
        V0[hp] = np.where(from_marks, states.mark0, rv_full.V0)
        V1[hp] = np.where(from_marks, states.mark1, rv_full.V1)
        v0_marks[hp] = from_marks
        v1_marks[hp] = from_marks
        held_flags = (pos_flags[hp] | np.asarray(rv_full.flags, dtype=FLAG_DTYPE)
                      | _bits(fallback, "marks_fallback"))
        val_flags[hp] |= held_flags
        meas_h = meas_u[hp]
        meas_actual = np.where(from_marks, "traded", meas_h)
        model_h = model_u[hp]
        div_flag = _bits(hbook.is_equity & (dividends is None), "dividends_not_supplied")
        stoch = lab["stochastic"][hp]
        for i in np.flatnonzero(stoch).tolist():
            stderr[str(split.position_id[hp[i]])] = (float(rv_full.stderr[0, i]), float(rv_full.stderr[1, i]))
        tay = None
        for m in cfg.methods:
            if m == "taylor":
                tay = _taylor_block(hbook, states, cfg, policy, base)
                collect("taylor", tay["g0"].diagnostics)
                if tay["g1"] is not None:
                    collect("taylor_t1", tay["g1"].diagnostics)
                comps, bflags = tay["components"], tay["flags"]
            elif m == "full":
                comps, bflags = {"other": model_actual}, np.zeros(nh, dtype=FLAG_DTYPE)
            else:
                if m == "stepwise":
                    rv = stepwise_attribution(hbook, states, order=cfg.step_order, split_spot=cfg.split_spot,
                                              policy=policy, seed=base)
                else:
                    rv = shapley_attribution(hbook, states, factors=cfg.factors, policy=policy, seed=base)
                collect(m, rv.diagnostics)
                comps, bflags = rv.components, np.asarray(rv.flags, dtype=FLAG_DTYPE)
            _block_rows(rows, split, hp, m, comps, actual, meas_h, meas_actual, model_h,
                        held_flags | bflags, div_flag)
        # ---- 7. info rows (method = config.method)
        info_flags = held_flags | (tay["flags"] if tay is not None else FLAG_DTYPE(0))
        hopt = hbook.is_option
        if tay is not None and cfg.greek_eval == "avg":
            rows.add(ids=_ids(split, hp), method=cfg.method, role="info", component="delta_convexity",
                     measure=meas_h, model_id=model_h, value=tay["delta_convexity"], flags=info_flags)
        if cfg.gamma_theta and hopt.any():
            g0 = tay["g0"] if tay is not None else price_positions(
                hbook, **{k: v[0] for k, v in states.state(np.zeros((1, 5), dtype=bool)).items()},
                policy=policy, greeks=True, order=1, seed=base)
            o = np.flatnonzero(hopt)
            ok = o[~(states.S0[o] <= 0.0)] if o.size else o
            gt_net, gt_carry = np.full(nh, np.nan), np.full(nh, np.nan)
            rsq, ivar = np.full(nh, np.nan), np.full(nh, np.nan)
            if ok.size:
                g = g0.greeks
                gt = gamma_theta(gamma=np.asarray(g.gamma)[ok], theta=np.asarray(g.theta)[ok],
                                 delta=np.asarray(g.delta)[ok], value=np.asarray(g0.value)[ok],
                                 S0=states.S0[ok], sigma0=states.sigma0[ok], dS=states.S1[ok] - states.S0[ok],
                                 dt=states.dt, r=states.r0[ok], q=states.q0[ok], N=N[ok])
                gt_net[ok], gt_carry[ok] = gt.gamma_theta_net, gt.carry
                rsq[ok], ivar[ok] = gt.realized_sq_return, gt.implied_var
            for comp, val in (("gamma_theta_net", gt_net), ("carry", gt_carry)):
                rows.add(ids=_ids(split, hp[o]), method=cfg.method, role="info", component=comp,
                         measure=meas_h[o], model_id=model_h[o], value=val[o], flags=info_flags[o])
            diagnostics["gamma_theta"] = {
                "position_id": split.position_id[hp[o]], "realized_sq_return": rsq[o], "implied_var": ivar[o],
                "label": "option-only decomposition (GP-03); see dlab.attribution.variance.GAMMA_THETA_LABEL",
                "units": {"realized_sq_return": "dimensionless (ΔS/S0)²", "implied_var": "dimensionless σ0²·Δt"}}
        gap_rows = np.flatnonzero(hopt & np.isfinite(states.mark0) & np.isfinite(states.mark1))
        if gap_rows.size:
            with np.errstate(invalid="ignore"):
                gap = marks_actual[gap_rows] - model_actual[gap_rows]
            rows.add(ids=_ids(split, hp[gap_rows]), method=cfg.method, role="info", component="mark_model_gap",
                     measure=meas_h[gap_rows], model_id=model_h[gap_rows], value=gap, flags=info_flags[gap_rows])
        sd = np.flatnonzero(short_u[hp])
        if sd.size:
            rows.add(ids=_ids(split, hp[sd]), method=cfg.method, role="info", component="model_revaluation",
                     measure=meas_h[sd], model_id=model_h[sd], value=model_actual[sd], flags=info_flags[sd])
        diagnostics["iv_codes"] = {str(p): (str(c0), str(c1)) for p, c0, c1 in
                                   zip(split.position_id[hp].tolist(), states.iv_codes0.tolist(),
                                       states.iv_codes1.tolist()) if c0 or c1}
        if tay is not None:
            diagnostics["taylor_missing"] = tay["missing"]

    # ---- event valuations: V0 of closed / expiring, V1 of opened quantities not held
    need0 = split.in_book0 & ((split.n_closed != 0.0) | (split.n_expired != 0.0)) & (split.n_held == 0.0)
    need1 = split.in_book1 & (split.n_opened != 0.0) & (split.n_held == 0.0)
    for need, book, snap, Vu, vm, date, row in ((need0, book0, snap0, V0, v0_marks, "t0", split.row0),
                                                (need1, b1, snap1, V1, v1_marks, "t1", split.row1)):
        u = np.flatnonzero(need)
        if u.size == 0:
            continue
        sub = book.select(row[u])
        if marks_src:
            Vu[u] = _date_marks(sub, snap, date)
            vm[u] = True
            continue
        dv = _date_values(sub, snap, policy=policy, tau_source=ts, iv=cfg.iv, base=base, date=date,
                          allow_stale_tau=not check_as_of)
        collect(f"events_{date}", dv["prices"].diagnostics)
        val = dv["value"]
        fb = np.isnan(val) & ~np.isnan(dv["mark"])
        Vu[u] = np.where(fb, dv["mark"], val)
        vm[u] = fb
        val_flags[u] |= (_bits(dv["iv_failed"], "iv_failed") | _bits(dv["iv_from_mark"], "iv_from_mark")
                         | _bits(dv["iv_ill_posed"], "iv_ill_posed")
                         | _bits(dv["iv_not_self_consistent"], "iv_not_self_consistent")
                         | _bits(dv["engine_error"], "engine_error") | _bits(fb, "marks_fallback"))
        for j, p in enumerate(u.tolist()):
            if lab["stochastic"][p]:
                key = str(split.position_id[p])
                prev = stderr.get(key, (math.nan, math.nan))
                se = float(dv["stderr"][j])
                stderr[key] = (se, prev[1]) if date == "t0" else (prev[0], se)

    # ---- events
    settle, settle_src = settlement_prices(split, snap1, settlement)
    ev = event_values(split, V0=V0, V1=V1, settle=settle)
    missing_settle = settle_src == "missing"
    ev_flags = pos_flags | val_flags | _bits(missing_settle, "missing_settlement")
    traded_pos = np.flatnonzero(split.n_trades > 0)
    if traded_pos.size:
        u = traded_pos
        for comp in ("closed_trade", "new_trade", "intraperiod_trading", "fees"):
            if marks_src or comp in ("intraperiod_trading", "fees"):
                meas = np.full(u.size, "traded")
            elif comp == "new_trade":
                meas = np.where(v1_marks[u], "traded", meas_u[u])
            else:
                meas = np.where(v0_marks[u], "traded", meas_u[u])
            link = split.close_link[u] if comp == "closed_trade" else \
                (split.open_link[u] if comp == "new_trade" else "")
            rows.add(ids=_ids(split, u), method=cfg.method, role="event", component=comp, measure=meas,
                     model_id=model_u[u], value=ev[comp][u], flags=ev_flags[u], link=link)
    exp_pos = np.flatnonzero(split.expiring)
    if exp_pos.size:
        u = exp_pos
        meas = np.full(u.size, "traded") if marks_src else np.where(v0_marks[u], "traded", meas_u[u])
        rows.add(ids=_ids(split, u), method=cfg.method, role="event", component="expiry", measure=meas,
                 model_id=model_u[u], value=ev["expiry"][u], flags=ev_flags[u])
        pay = option_payoff(split.right[u], split.strike[u], settle[u])
        diagnostics["expiry"] = {
            str(split.position_id[p]): {"underlying_id": str(split.underlying_id[p]),
                                        "n_expired": float(split.n_expired[p]), "S_settle": float(settle[p]),
                                        "settle_source": str(settle_src[p]) or "not_needed",
                                        "payoff": float(pay[j]), "V0": float(V0[p])}
            for j, p in enumerate(u.tolist())}
    diagnostics["missing_settlement"] = [(str(split.position_id[p]), str(split.underlying_id[p]))
                                         for p in np.flatnonzero(missing_settle).tolist()]

    # ---- cash
    F = len(funds)
    fids = np.array(funds, dtype=str)
    rows.add(ids=(np.full(F, CASH_ID), np.full(F, CASH_ID), np.full(F, CASH_ID), fids, np.full(F, UNSTRUCTURED)),
             method=cfg.method, role="cash", component="financing", measure=np.full(F, "traded"),
             model_id=np.full(F, _CASH_MODEL_ID), value=fin,
             flags=_bits(np.full(F, not supplied), "financing_not_supplied"))
    div_total = 0.0
    if div_keys:
        rows.add(ids=_ids(split, div_u), method=cfg.method, role="cash", component="dividend",
                 measure=np.full(div_u.size, "traded"), model_id=np.full(div_u.size, _CASH_MODEL_ID),
                 value=np.array([dividends[k] for k in div_keys]), flags=pos_flags[div_u])
        div_total = math.fsum(dividends.values())

    # ---- the §9.4 identity, reported
    M = split.multiplier
    with np.errstate(invalid="ignore"):
        t1v = np.where(split.n1 != 0.0, split.n1 * M * V1, 0.0)
        t0v = np.where(split.n0 != 0.0, -split.n0 * M * V0, 0.0)
        tex = np.where(split.n_expired != 0.0,
                       split.n_expired * M * option_payoff(np.where(opt_u, split.right, "call"),
                                                           np.where(opt_u, split.strike, 0.0), settle), 0.0)
    terms = np.concatenate([t1v, t0v, split.trade_cash, tex, fin, [div_total]])
    cols = rows.columns()
    prim = (cols["method"] == cfg.method) & np.isin(cols["role"], ("actual", "event", "cash"))
    rhs_terms = cols["value"][prim]
    finite = bool(np.isfinite(terms).all())
    diagnostics["nav_identity"] = {
        "delta_nav": math.fsum(terms.tolist()) if finite else math.nan,
        "rows_total": math.fsum(rhs_terms.tolist()) if np.isfinite(rhs_terms).all() else math.nan,
        "scale": math.fsum(np.abs(terms).tolist()) if finite else math.nan,
        "units": "currency: ΔNAV = Σ_book1 N·V1 - Σ_book0 N·V0 + C_trades + Σ N_exp·payoff + financing + "
                 "dividends, and Σ actual(held) + Σ event + Σ cash of the primary method (contract §9.4)",
    }
    nid = diagnostics["nav_identity"]
    nid["gap"] = nid["delta_nav"] - nid["rows_total"]

    diagnostics.update({
        "seed": base, **seed_info, "crn": True, "position_seeds": seeds,
        "engine_errors": errors[:100], "n_engine_errors": len(errors), "warnings": warnings[:100],
        "n_warnings": len(warnings), "stderr": stderr, "t0": t0, "t1": t1, "dt": dt, "tau_source": ts,
        "iv": cfg.iv, "actual_source": cfg.actual_source, "methods": cfg.methods,
        "short_dated_tau": thr, "book1_derived": derived, "split": dict(split.diagnostics),
        "held": split.position_id[hp], "n_held": int(nh),
    })
    truncation = None
    if cfg.method == "taylor":
        truncation = TRUNCATION["avg" if cfg.greek_eval == "avg" else cfg.level]
    return AttributionResult(**cols, period_start=t0, period_end=t1, dt=dt, day_count="ACT/365F",
                             tau_source=ts, point_in_time=cfg.greek_eval != "avg", config=cfg,
                             truncation=truncation, units=RESULT_UNITS, diagnostics=diagnostics)


# ============================================================================ explain diagnostics

def _nonneg_real(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number >= 0, got {_short(x)}")
    v = float(x)
    if not (math.isfinite(v) and v >= 0.0):
        raise ValueError(f"{name} must be a finite number >= 0, got {v!r}")
    return v


@dataclass(frozen=True)
class ExplainThresholds:
    """Explained-status thresholds |ε| <= max(abs_floor, rel·|actual|) (SPEC §7.2 #9).

    No defaults: production thresholds are the owner's (contract §9.5, owner question §14 #2);
    ``provisional(abs_floor)`` gives rel = 5% with the label ``PROVISIONAL_LABEL``. ``abs_floor``
    is currency; ``rel`` is a fraction of |actual|.
    """

    abs_floor: float
    rel: float
    label: str = "owner-set"

    def __post_init__(self) -> None:
        object.__setattr__(self, "abs_floor", _nonneg_real(self.abs_floor, "abs_floor"))
        object.__setattr__(self, "rel", _nonneg_real(self.rel, "rel"))
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"label must be a non-empty str, got {_short(self.label)}")

    @classmethod
    def provisional(cls, abs_floor: float) -> "ExplainThresholds":
        """rel = 0.05 and the label "provisional (SPEC §7.2 proposal; calibration on history is deferred)"."""
        return cls(abs_floor, 0.05, PROVISIONAL_LABEL)


DIAGNOSTICS_UNITS: Mapping[str, str] = MappingProxyType({
    "actual": "currency for the whole position (N applied): the actual row of the method block",
    "explained": "currency: Σ explain rows of the position in the method block",
    "residual": "currency: the residual row (actual - Σ explain)",
    "ratio": "dimensionless explained / actual; NaN where |actual| <= abs_floor or a value is missing",
    "outlier": "bool: |residual| > max(abs_floor, rel·|actual|) (False where missing)",
    "missing": "bool: residual or actual is NaN (excluded from the summary)",
    "mean": "currency: mean residual over the finite rows", "sd": "currency: sample sd (ddof 1) of the residuals",
    "max_abs": "currency: max |residual|", "total": "currency: Σ residual",
    "abs_ratio": "dimensionless Σ|residual| / Σ|actual| over the finite rows",
    "cross_check": "currency: |explained - explained of another method block| per position, max, and of the sums",
})


@dataclass(frozen=True, eq=False)
class ExplainDiagnostics:
    """Explain statistics of one method block (contract §9.5); arrays (h,) over held positions
    sorted by position_id; summary scalars over the rows with finite residual and actual."""

    method: str
    thresholds: ExplainThresholds
    position_id: np.ndarray
    actual: np.ndarray
    explained: np.ndarray
    residual: np.ndarray
    ratio: np.ndarray
    outlier: np.ndarray
    missing: np.ndarray
    n: int
    n_outliers: int
    n_missing: int
    mean: float
    sd: float
    max_abs: float
    total: float
    abs_ratio: float
    measures: tuple[str, ...]
    units: Mapping[str, str]
    diagnostics: dict

    @property
    def outliers(self) -> tuple[str, ...]:
        """The position ids flagged as outliers."""
        return tuple(self.position_id[self.outlier].tolist())


def _explained(result: AttributionResult, method: str) -> tuple:
    piv = result.pivot(index=("position_id",), method=method, roles=("explain", "residual", "actual"))
    labels = piv.index_labels[:, 0].astype(str)
    g = labels.size
    cols = [j for j, c in enumerate(piv.columns) if COMPONENT_ROLE[c] == "explain"]
    if cols:
        E = piv.values[:, cols]
        present = piv.n_rows[:, cols] > 0
        explained = np.where(present, E, 0.0).sum(axis=1)
    else:
        explained = np.zeros(g)
    residual = piv.column("residual") if "residual" in piv.columns else np.full(g, np.nan)
    actual = piv.column("actual") if "actual" in piv.columns else np.full(g, np.nan)
    return labels, explained, np.array(residual, dtype=np.float64), np.array(actual, dtype=np.float64), piv


def explain_diagnostics(result: AttributionResult, thresholds: ExplainThresholds, *,
                        method: str | None = None) -> ExplainDiagnostics:
    """Explain statistics of one method block (default ``result.config.method``); see the module
    docstring. Raises ValueError for a method that was not run."""
    _require(result, AttributionResult, "result", "dlab.attribution.result.AttributionResult")
    _require(thresholds, ExplainThresholds, "thresholds", "ExplainThresholds (no defaults: the owner sets them)")
    m = result.config.method if method is None else method
    if not isinstance(m, str) or m not in result.config.methods:
        raise ValueError(f"method {_short(m)} was not run in this result; its methods are {result.config.methods}")
    pid, explained, residual, actual, piv = _explained(result, m)
    fin = np.isfinite(residual) & np.isfinite(actual)
    abs_a = np.abs(actual)
    ratio = np.full(pid.size, np.nan)
    ok = fin & np.isfinite(explained) & (abs_a > thresholds.abs_floor)
    ratio[ok] = explained[ok] / actual[ok]
    bound = np.maximum(thresholds.abs_floor, thresholds.rel * np.where(fin, abs_a, 0.0))
    outlier = fin & (np.abs(np.where(fin, residual, 0.0)) > bound)
    e = residual[fin]
    n = int(e.size)
    mean = math.fsum(e.tolist()) / n if n else math.nan
    sd = math.sqrt(math.fsum(((e - mean) ** 2).tolist()) / (n - 1)) if n >= 2 else math.nan
    denom = math.fsum(abs_a[fin].tolist())
    cross: dict[str, Any] = {}
    for other in result.config.methods:
        if other == m:
            continue
        pid2, expl2_raw, _, _, _ = _explained(result, other)
        if pid2.size == 0:                                  # a select() view may drop a block
            continue
        at = {p: j for j, p in enumerate(pid2.tolist())}    # align by position_id
        j2 = np.array([at.get(p, -1) for p in pid.tolist()], dtype=np.int64)
        expl2 = np.full(pid.size, np.nan)
        expl2[j2 >= 0] = expl2_raw[j2[j2 >= 0]]
        both = np.isfinite(explained) & np.isfinite(expl2)
        diff = np.where(both, np.abs(explained - np.where(both, expl2, 0.0)), np.nan)
        cross[other] = {
            "per_position": diff,
            "max_abs_diff": float(np.max(diff[both])) if both.any() else math.nan,
            "total_diff": abs(math.fsum(explained[both].tolist()) - math.fsum(expl2[both].tolist()))
            if both.any() else math.nan,
            "n_missing": int(np.count_nonzero(~both)),
        }
    return ExplainDiagnostics(
        method=m, thresholds=thresholds, position_id=pid, actual=actual, explained=explained,
        residual=residual, ratio=ratio, outlier=outlier, missing=~fin, n=n,
        n_outliers=int(np.count_nonzero(outlier)), n_missing=int(np.count_nonzero(~fin)), mean=mean, sd=sd,
        max_abs=float(np.max(np.abs(e))) if n else math.nan, total=math.fsum(e.tolist()) if n else math.nan,
        abs_ratio=math.fsum(np.abs(e).tolist()) / denom if n and denom > 0.0 else math.nan,
        measures=piv.measures, units=DIAGNOSTICS_UNITS, diagnostics={"cross_check": cross})
