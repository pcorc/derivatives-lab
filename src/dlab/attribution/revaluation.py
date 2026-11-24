"""Revaluation-based (residual-free) P&L attribution: step-wise / Shapley cores and book wrappers.

Purpose
    Split a value change V(F) - V(∅) across named factors by revaluation, with no Taylor
    truncation. A "value function" prices the book with each factor either at its t0 or its t1
    state; the cores combine those revaluations into per-factor components that sum exactly
    (to rounding) to the total change. The cores are factor-agnostic (SPEC_GREEK_PNL §5.6): the
    factors can be the option factors (t, S, sigma, r, q) or any named set (k <= 10). The book
    wrappers apply them to a ``dlab.exposure.book.Book`` and its ``FactorStates``
    (``dlab.attribution.states``), pricing every needed subset of every position in ONE batched
    ``dlab.exposure.pricing.price_positions`` call.

    Full revaluation is the model actual N[V(state1) - V(state0)] (SPEC §3.7) [ESTABLISHED].
    Step-wise revaluation is established practice; its components depend on the order [ESTABLISHED
    telescoping; ordering is a choice]. Shapley revaluation averages the marginal contribution of
    each factor over all k! orderings and is order-independent [H] (heuristic allocation rule).

API
    shapley_core(value_of_subsets, factors) -> dict[str, np.ndarray]
    stepwise_core(value_of_subsets, order) -> dict[str, np.ndarray]
    MAX_CORE_FACTORS = 10
    full_revaluation(book, states, *, policy=PricingPolicy(), seed=DEFAULT_SEED) -> RevalResult
    stepwise_attribution(book, states, *, order=FACTORS, split_spot=False, policy=..., seed=...)
    shapley_attribution(book, states, *, factors=FACTORS, policy=..., seed=...) -> RevalResult
    RevalResult(components, V0, V1, full, stderr, measure, model_id, method, order_or_factors,
                flags, units, diagnostics);  REVAL_METHODS = ("full", "stepwise", "shapley")

Book wrappers (contract §7)
    * Components are currency for the whole position (N = n·M applied), keyed by
      FACTOR_COMPONENT (time, spot, vol, rate, div) in ``order`` / ``factors`` order; arrays (n,)
      (a one-position book gives (1,)). ``full`` = N (V1 - V0); V0, V1 per unit of underlying.
    * Unlisted factors (ERRATA GP-11): a factor outside ``order`` / ``factors`` stays at t0 in
      every subset; whenever the listed set is not all five factors the component "other" =
      N [V1 - V(listed at t1, unlisted at t0)] is added (exactly 0 where no unlisted factor
      moved), so the components always telescope to ``full``; rows where an unlisted factor
      moved carry the flag ``unlisted_factor_moved``.
    * split_spot (step-wise only, "S" in ``order``): the spot step is replaced by
      spot_delta = N·Δ(base)·(S1 - S0), with Δ at the spot step's base state (the factors
      before "S" at t1, the rest at t0: (S0, sigma0, tau1, r0, q0) for the default order), and
      spot_gamma_higher = spot step - spot_delta. Components depend on the order; the total
      does not.
    * Pricing calls: full 2 subsets; step-wise the k + 1 chain subsets (+1 for V1 when k < 5;
      +1 Greek call for split_spot); Shapley all 2^k subsets (+1 for V1 when k < 5): 32 per
      position at the default k = 5. Equity rows depend on S only (their other components are
      exactly 0.0); model-parameter rows (vol_basis != "bs_iv") have sigma0 = sigma1, so their
      vol component is exactly 0.0 (L4a; flag ``model_state_frozen``).
    * Seeds (L12): each wrapper resolves ``seed`` once (``resolve_book_seed``) and passes the int
      base to every pricing call, so every subset and both dates use the same position seeds
      (common random numbers, ``diagnostics["crn"] = True``); replay with
      ``seed=diagnostics["seed"]``.
    * Failures (contract §1.7, §9.3): an engine failure in a subset gives NaN for the affected
      components (Shapley: every component of that position; step-wise: the two adjacent steps)
      and the flag ``engine_error``; a position whose V0 or V1 is NaN (engine failure, IV failure,
      NaN input) gets every component NaN, never a partial telescoping. The call never aborts on
      an engine error. Option rows with tau1 < 0 must be routed (expiry bucket) and removed
      (``book.select`` / ``FactorStates.select``) before calling: pricing a negative tau raises.
    * Flags (uint32 over ``_schema.FLAGS``): engine_error, unlisted_factor_moved, monte_carlo
      (stochastic spec), model_state_frozen, iv_failed, iv_from_mark, iv_ill_posed,
      iv_not_self_consistent (the last five copied from the states), and for split_spot
      dirac_cell / greek_missing where the base delta is a Dirac NaN / not computed.
      iv_not_self_consistent is also set on rows of ``iv="self_consistent"`` states whose IV
      was solved for the European black_scholes engine but which ``policy`` prices with another
      engine (the IV then no longer reproduces the mark; ids in
      ``diagnostics["iv_engine_mismatch"]``).
    * Book / states match (review R2-F4): the states must have the book's size, ids and row order
      (``FactorStates.position_id``; select the same rows from both with ``book.select(idx)`` and
      ``states.select(idx)``) and, per row, the vol basis of ``policy``; otherwise ValueError.

Generic cores (contract §7)
    ``value_of_subsets(masks)`` receives the whole (2^k, k) boolean subset matrix in ONE call. Its
    rows are those of ``itertools.product([False, True], repeat=k)``: row index
    sum_j masks[row, j]·2^(k-1-j), so row 0 = nothing moved, row 2^k - 1 = everything moved and
    column 0 is the slowest-varying. Column j belongs to ``factors[j]`` (``order[j]`` for the
    step-wise core); True means
    "this factor at its t1 state", False "at its t0 state". It returns real values of shape
    (2^k, *batch), e.g. (2^k, n) for n positions, so one batched pricing call covers every
    subset. The matrix is read-only. Factors that the caller does not list are the caller's
    business (they stay at whatever state the value function holds them; contract §7 "other",
    ERRATA GP-11, is built by the book-level wrappers).

    Both cores return a dict keyed by factor name (in ``factors`` / ``order`` order). Each value
    is a float64 ndarray of shape ``batch`` (0-d when the value function returns shape (2^k,);
    (1,) stays (1,)).

Equations (V(A) = value with the factors in A at t1 and all others at t0; F = all k factors)
    Shapley       phi_i = sum_{A ⊆ F\\{i}} |A|! (k - |A| - 1)! / k! · [V(A ∪ {i}) - V(A)]
    Step-wise     step_j = V({o_1..o_j}) - V({o_1..o_{j-1}}),   j = 1..k
    Efficiency    sum_i phi_i = sum_j step_j = V(F) - V(∅)       (exact in exact arithmetic)
    Properties    Shapley: symmetric (equal-effect factors get equal credit), a null factor gets
                  0 (exactly 0.0 when its t0 and t1 states are identical and the value function is
                  deterministic), linear in V, and equal to the mean of the step-wise
                  components over all k! orders. Step-wise: the cross effect of two factors goes
                  to whichever moves later, so permuting the order changes the components but not
                  their sum.

Numerics
    Shapley values are accumulated difference-first: every marginal difference V(A ∪ {i}) - V(A)
    is formed before weighting (weights w(s) = s!(k-s-1)!/k! = 1/(k·C(k-1, s)), one correctly
    rounded division of exact integers), so a null
    factor (bitwise-equal values) gets exactly 0.0 and the efficiency error is a few ulps of the
    marginal differences. Its natural scale is therefore the LARGEST subset value max_A |V(A)|
    (every V(A) enters a difference), not the endpoints: measured ≤ 3e-16·max_A |V(A)| on 1e4
    random BS positions (k = 5) and 1.2e-17·max_A |V(A)| on a deep-OTM short-dated put. The
    tolerance 1e-12·max(|V0|, |V1|)·|N| (ERRATA GP-19 as written in the contract; per position,
    never relative to the P&L, which may be ≈ 0) holds with a wide margin whenever the subset
    values are of the size of the endpoints (every ordinary book), but NOT in general: when an
    intermediate subset is many orders of magnitude larger than both endpoints (deep-OTM,
    short-dated options: for a put K/S = 0.41, tau0 = 0.037, the subset {S, sigma at t1, tau at
    t0} is ~4e9 times V0 and ~3e13 times V1) the absolute error (~5e-66 currency in that case)
    can exceed it. Assert efficiency against
    1e-12·max_A |V(A)|·|N| (review R2-F3; the GP-19 tolerance scale is for the lead to amend).
    Step-wise components use only the k + 1 chain rows {o_1..o_j} of the matrix (their error
    scale is the largest chain value).

Missing values
    NaN from the value function propagates (an engine failure in one subset): a NaN in ANY row
    makes every Shapley component of that batch element NaN (every subset carries a nonzero
    weight in every phi_i); a NaN on the step-wise chain makes only the two adjacent steps NaN,
    and rows off the chain are never read by the step-wise combination. Other batch elements are
    unaffected. ±inf from the value function raises ValueError (D-inf), as does a non-real or
    wrongly shaped result.

Units
    Components carry the units of the value function: currency for the whole position when it
    returns N·V (the book wrappers' convention, N = n·M), per unit of underlying when it returns V.
    RevalResult: components and full in currency (N applied); V0, V1 per unit of underlying;
    stderr (2, n) Monte Carlo standard errors of V0 and V1 per unit (NaN for deterministic
    engines); flags uint32; ``units`` states each field.

Sources: Phase 3 interface contract §0.2 (L4a, L10, L12), §1.7 (engine failures), §7 (generic
    cores and book wrappers; acceptance GP-11, Telescoping / efficiency, Order, Null factor,
    Symmetry, Leading-order agreement, Model-parameter rows, Seeds, Shapes), §9.3 (routes);
    SPEC_GREEK_PNL_ATTRIBUTION §3.7, §3.8, §5.6, §6 A5–A7, §7.2 #3/#6; specs/COMPONENT_CATALOG.md
    GP.C08, GP.C09, GP.C10; ERRATA GP-11 (q as a factor or an explicit "other" step), GP-19
    (tolerance relative to max|V|, not the P&L).

Limitations
    * k <= 10 (2^10 = 1024 revaluations per batch element). The book-level option wrappers use
      k <= 5 (32 revaluations per position).
    * ``stepwise_core`` evaluates the whole 2^k matrix (contract §7: one batched call shared with
      the Shapley core) although only k + 1 rows enter the step-wise components; the book
      wrapper prices only the k + 1 chain subsets.
    * The cores attribute exactly what the value function returns. Telescoping to the full
      revaluation V1 - V0 additionally needs every moving factor to be listed, or an explicit
      "other" component for the unlisted ones (ERRATA GP-11; book wrappers).
    * Shapley is an allocation convention, not a causal decomposition; for factors with strong
      interactions (e.g. spot and vol) it splits each cross effect equally.
    * ``RevalResult.stderr`` is the SE of the revalued values, not of the P&L difference: under
      common random numbers the paired SE is much smaller and the engines do not expose it
      (contract §13). Non-BS engines are priced per position (and per subset for scalar-only
      engines), so Shapley on a large Heston / Monte Carlo book is slow (2^k pricings each).
    * Full revaluation returns no factor components (``components`` is empty): it is the model
      actual; method ``"full"`` explains nothing by itself.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Sequence

import numpy as np

from .._util.rng import DEFAULT_SEED
from ..core.result import validate_measure
from ..exposure.book import Book
from ..exposure.pricing import PricingPolicy, price_positions, resolve_book_seed
from ._schema import FACTOR_COMPONENT, FACTORS, FLAG_DTYPE, flag_bit

__all__ = ["MAX_CORE_FACTORS", "REVAL_METHODS", "shapley_core", "stepwise_core", "RevalResult",
           "full_revaluation", "stepwise_attribution", "shapley_attribution"]

#: methods a RevalResult can carry
REVAL_METHODS: tuple[str, ...] = ("full", "stepwise", "shapley")

#: largest number of factors the generic cores accept (2^10 = 1024 subsets)
MAX_CORE_FACTORS: int = 10


# --------------------------------------------------------------------------------------------- #
# validation and subset bookkeeping (private; reused by the book-level wrappers)
# --------------------------------------------------------------------------------------------- #
def _check_names(names: Any, arg: str) -> tuple[str, ...]:
    """Validate a factor-name sequence: 1..MAX_CORE_FACTORS unique non-empty strings."""
    if names is None or isinstance(names, (str, bytes)):
        raise ValueError(f"{arg} must be a sequence of factor names (e.g. ('t', 'S')), got "
                         f"{names!r}")
    try:
        out = tuple(names)
    except TypeError:
        raise ValueError(f"{arg} must be a sequence of factor names, got {names!r}") from None
    if not 1 <= len(out) <= MAX_CORE_FACTORS:
        raise ValueError(f"{arg} must name between 1 and {MAX_CORE_FACTORS} factors, got "
                         f"{len(out)}")
    for name in out:
        if not isinstance(name, str) or not name:
            raise ValueError(f"{arg} must contain non-empty strings, got {name!r}")
    if len(set(out)) != len(out):
        dup = sorted({n for n in out if out.count(n) > 1})
        raise ValueError(f"{arg} must be unique; duplicated: {dup}")
    return out


def _check_callable(value_of_subsets: Any) -> None:
    if not callable(value_of_subsets):
        raise ValueError(
            f"value_of_subsets must be callable (masks (2^k, k) bool -> values (2^k, *batch)), "
            f"got {type(value_of_subsets).__name__}"
        )


def _subset_matrix(k: int) -> np.ndarray:
    """Read-only (2^k, k) bool matrix: the rows of itertools.product([False, True], repeat=k)."""
    rows = np.arange(1 << k, dtype=np.int64)
    shifts = np.arange(k - 1, -1, -1, dtype=np.int64)
    masks = ((rows[:, None] >> shifts[None, :]) & 1).astype(bool)
    masks.setflags(write=False)
    return masks


def _evaluate(value_of_subsets: Callable[[np.ndarray], Any], masks: np.ndarray) -> np.ndarray:
    """Call the value function once and validate its (2^k, *batch) real result (float64)."""
    m = masks.shape[0]
    raw = value_of_subsets(masks)
    if raw is None:
        raise ValueError("value_of_subsets returned None; it must return values of shape "
                         "(2^k, *batch)")
    arr = np.asarray(raw)
    if arr.dtype.kind not in "iuf":
        raise ValueError(
            f"value_of_subsets must return real numbers, got dtype {arr.dtype} "
            "(complex, bool, object and string results are refused)"
        )
    if arr.ndim < 1 or arr.shape[0] != m:
        raise ValueError(
            f"value_of_subsets must return shape (2^k, *batch) = ({m}, ...) for the {m} subsets, "
            f"got shape {arr.shape}"
        )
    arr = np.asarray(arr, dtype=np.float64)
    if np.isinf(arr).any():
        raise ValueError("value_of_subsets returned +/-inf; values must be finite or NaN (missing)")
    return arr


def _shapley_weights(k: int) -> np.ndarray:
    """w(s) = s! (k - s - 1)! / k! = 1 / (k · C(k-1, s)) for coalition sizes s = 0..k-1.

    The binomial form keeps an exact integer denominator, so each weight is one correctly rounded
    division (identical to the factorial ratio of exact integers).
    """
    return np.array([1.0 / (k * math.comb(k - 1, s)) for s in range(k)])


def _shapley_from_values(values: np.ndarray, k: int) -> np.ndarray:
    """Shapley values (k, *batch) from validated values (2^k, *batch) in product-row order.

    The product rows are the C order of a (2,)*k cube (axis j = factor j), so V(A ∪ {i}) and V(A)
    over every coalition A ⊆ F∖{i} are the two strided halves of the cube along axis i: no index
    copies. Their difference is reshaped to (2^(k-1), *batch) rows in product order of the other
    factors, whose coalition sizes |A| are the row sums of the (k-1)-factor subset matrix.
    """
    batch = values.shape[1:]
    cube = values.reshape((2,) * k + batch)
    w_rows = _shapley_weights(k)[_subset_matrix(k - 1).sum(axis=1)]  # w(|A|) per coalition row
    out = np.empty((k,) + batch, dtype=np.float64)
    for i in range(k):
        lead = (slice(None),) * i
        diff = cube[lead + (1,)] - cube[lead + (0,)]  # V(A ∪ {i}) - V(A), difference first
        out[i] = np.tensordot(w_rows, diff.reshape((1 << (k - 1),) + batch), axes=(0, 0))
    return out


def _chain_rows(k: int) -> np.ndarray:
    """Row indices of the step-wise chain ∅, {o_1}, {o_1, o_2}, ..., F (k + 1 rows)."""
    return np.array([sum(1 << (k - 1 - m) for m in range(j)) for j in range(k + 1)], dtype=np.int64)


def _stepwise_from_values(values: np.ndarray, k: int) -> np.ndarray:
    """Step-wise components (k, *batch) from validated values (2^k, *batch) in product-row order."""
    chain = values[_chain_rows(k)]
    return chain[1:] - chain[:-1]


def _as_dict(names: tuple[str, ...], comps: np.ndarray) -> dict[str, np.ndarray]:
    return {name: np.array(comps[j], dtype=np.float64) for j, name in enumerate(names)}


# --------------------------------------------------------------------------------------------- #
# public cores
# --------------------------------------------------------------------------------------------- #
def shapley_core(value_of_subsets: Callable[[np.ndarray], np.ndarray],
                 factors: Sequence[str]) -> dict[str, np.ndarray]:
    """Shapley attribution of V(F) - V(∅) over ``factors`` (contract §7; SPEC §3.8, §6 A7) [H].

    ``value_of_subsets(masks)`` is called once with the read-only (2^k, k) bool subset matrix
    (rows of ``itertools.product([False, True], repeat=k)``, column j = ``factors[j]``, True = at
    t1) and returns values of shape (2^k, *batch). Returns {factor: phi} with
    phi_i = Σ_{A ⊆ F∖{i}} |A|!(k−|A|−1)!/k! · [V(A∪{i}) − V(A)], each a float64 ndarray of shape
    ``batch``. Σ_i phi_i = V(F) − V(∅) to rounding (efficiency); a non-moving factor gets 0.0.

    Raises ValueError for a non-callable, invalid ``factors`` (not 1..10 unique non-empty
    strings) or a value-function result that is not real, not (2^k, *batch) or contains ±inf.
    NaN propagates to every component of the affected batch element.
    """
    _check_callable(value_of_subsets)
    names = _check_names(factors, "factors")
    k = len(names)
    values = _evaluate(value_of_subsets, _subset_matrix(k))
    return _as_dict(names, _shapley_from_values(values, k))


def stepwise_core(value_of_subsets: Callable[[np.ndarray], np.ndarray],
                  order: Sequence[str]) -> dict[str, np.ndarray]:
    """Step-wise (sequential) attribution of V(F) - V(∅) in ``order`` (contract §7; SPEC §3.8, A6).

    ``value_of_subsets(masks)`` is called once with the read-only (2^k, k) bool subset matrix
    (rows of ``itertools.product([False, True], repeat=k)``, column j = ``order[j]``, True = at
    t1) and returns values of shape (2^k, *batch). Returns {factor: step} in step order, with
    step_j = V({o_1..o_j}) − V({o_1..o_{j−1}}), each a float64 ndarray of shape ``batch``. The
    steps telescope: Σ_j step_j = V(F) − V(∅) to rounding. Components depend on the order; the
    total does not.

    Raises ValueError as ``shapley_core`` (argument name ``order``). NaN on a chain row makes the
    two adjacent steps NaN; rows off the chain are not used.
    """
    _check_callable(value_of_subsets)
    names = _check_names(order, "order")
    k = len(names)
    values = _evaluate(value_of_subsets, _subset_matrix(k))
    return _as_dict(names, _stepwise_from_values(values, k))


# ============================================================================================= #
# book wrappers (part B)
# ============================================================================================= #
_CURRENCY = "currency for the whole position (N = n·M applied)"
_BASE_UNITS = {
    "components": f"{_CURRENCY}: one revaluation component per factor (time, spot, vol, rate, div; "
                  "'other' for unlisted moving factors; spot_delta / spot_gamma_higher with "
                  "split_spot); they telescope to 'full'",
    "V0": "price per unit of underlying at the t0 state (equity: the spot); pricing measure",
    "V1": "price per unit of underlying at the t1 state (equity: the spot); pricing measure",
    "full": f"{_CURRENCY}: N (V1 - V0), the model (full revaluation) P&L",
    "stderr": "price units per unit of underlying, rows (V0, V1): Monte Carlo standard error of "
              "the revalued values (NaN for deterministic engines); NOT the SE of the P&L "
              "difference, which common random numbers make much smaller (paired SE deferred, "
              "contract §13)",
    "measure": "pricing measure label per position ('traded' for equity rows)",
    "model_id": "engine id per position ('equity' for equity rows)",
    "flags": "uint32 bitmask over dlab.attribution._schema.FLAGS (bit i = 1 << i)",
}


@dataclass(frozen=True)
class RevalResult:
    """Book-level revaluation attribution (contract §7; arrays indexed by position).

    components        read-only mapping name -> (n,) currency (N applied), in factor order
    V0, V1            (n,) per-unit values at the t0 and t1 states; full = N (V1 - V0)
    stderr            (2, n) per-unit SE of V0 and V1 (NaN for deterministic engines)
    measure, model_id (n,) str per position (validated measure labels)
    method            "full" | "stepwise" | "shapley";  order_or_factors: factor names used
    flags             (n,) uint32 over FLAGS;  units, diagnostics
    """

    components: Mapping[str, np.ndarray]
    V0: np.ndarray
    V1: np.ndarray
    full: np.ndarray
    stderr: np.ndarray
    measure: np.ndarray
    model_id: np.ndarray
    method: str
    order_or_factors: tuple[str, ...]
    flags: np.ndarray
    units: Mapping[str, str]
    diagnostics: dict

    def __post_init__(self) -> None:
        if self.method not in REVAL_METHODS:
            raise ValueError(f"RevalResult.method must be one of {REVAL_METHODS}, got "
                             f"{self.method!r}")
        meas = np.asarray(self.measure)
        if meas.ndim != 1 or meas.dtype.kind != "U":
            raise ValueError(f"RevalResult.measure must be an (n,) str array, got {meas.dtype} "
                             f"{meas.shape}")
        for m in np.unique(meas).tolist():
            validate_measure(m)
        flags = np.asarray(self.flags)
        if flags.dtype != FLAG_DTYPE or flags.shape != meas.shape:
            raise ValueError(f"RevalResult.flags must be a uint32 array of shape {meas.shape}")
        set_ = object.__setattr__
        set_(self, "components", MappingProxyType(dict(self.components)))
        set_(self, "order_or_factors", tuple(self.order_or_factors))
        set_(self, "units", MappingProxyType(dict(self.units)))


def _check_book_states(book: Any, states: Any,
                       policy: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate book / states / policy; return (specs (n,) object, stochastic (n,) bool,
    iv_engine_mismatch (n,) bool).

    The states must belong to this book in this row order (``states.position_id``; review
    R2-F4) and to this policy's vol bases. ``iv_engine_mismatch`` marks the rows whose sigma was
    solved self-consistently (``iv="self_consistent"``, European black_scholes) but which this
    policy prices with another engine: the IVs then no longer reproduce the marks.
    """
    if not isinstance(book, Book):
        raise ValueError(f"book must be a dlab.exposure.book.Book, got {type(book).__name__}")
    from .states import FactorStates           # function level: states and revaluation never
    if not isinstance(states, FactorStates):   # import each other at module level (§12.1)
        raise ValueError(f"states must be a FactorStates (dlab.attribution.states.factor_states), "
                         f"got {type(states).__name__}")
    if not isinstance(policy, PricingPolicy):
        raise ValueError(f"policy must be a PricingPolicy, got {type(policy).__name__}")
    if states.n != book.n:
        raise ValueError(f"states hold {states.n} positions but the book has {book.n} positions "
                         "(build the states from this book, or select the same rows from both)")
    if states.position_id is not None:
        diff = states.position_id != book.position_id
        if diff.any():
            i = int(np.flatnonzero(diff)[0])
            raise ValueError(f"the states belong to another book or row order: position_id "
                             f"{str(states.position_id[i])!r} in the states vs "
                             f"{str(book.position_id[i])!r} in the book at row {i} (build the "
                             "states from this book, or select the same rows from both: "
                             "book.select(idx) with states.select(idx))")
    specs = policy.resolve(book)
    vb = np.array(["" if s is None else s.vol_basis for s in specs.tolist()], dtype=str)
    bad = vb != states.vol_basis
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise ValueError(f"the states were built under another pricing policy: vol_basis "
                         f"{states.vol_basis[i]!r} in the states vs {vb[i]!r} under this policy at "
                         f"position_id {book.position_id[i]!r} (pass the same policy to "
                         "factor_states and the revaluation)")
    stochastic = np.array([s is not None and bool(s.stochastic) for s in specs.tolist()],
                          dtype=bool)
    if states.iv_source == "self_consistent":
        bs_euro = np.array([s is not None and not s.is_callable and s.model == "black_scholes"
                            for s in specs.tolist()], dtype=bool) & (book.style == "european")
        solved = book.is_option & (states.vol_basis == "bs_iv") & ~states.iv_not_self_consistent
        iv_mismatch = solved & ~bs_euro
    else:
        iv_mismatch = np.zeros(book.n, dtype=bool)
    return specs, stochastic, iv_mismatch


def _check_factor_list(names: Any, arg: str) -> tuple[str, ...]:
    out = _check_names(names, arg)
    unknown = [f for f in out if f not in FACTORS]
    if unknown:
        raise ValueError(f"{arg} must name factors from {FACTORS}; unknown {unknown}")
    return out


def _at_t1(masks: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """(m, k) subset masks over ``names`` -> (m, 5) masks in FACTORS order (unlisted at t0)."""
    out = np.zeros((masks.shape[0], len(FACTORS)), dtype=bool)
    for j, f in enumerate(names):
        out[:, FACTORS.index(f)] = masks[:, j]
    return out


def _price_subsets(book: Book, states: Any, at_t1: np.ndarray, policy: PricingPolicy, base: int,
                   *, greeks: bool = False):
    st = states.state(at_t1)
    return price_positions(book, S=st["S"], tau=st["tau"], r=st["r"], sigma=st["sigma"], q=st["q"],
                           policy=policy, greeks=greeks, order=1, seed=base)


def _flags(states: Any, stochastic: np.ndarray, extra: dict[str, np.ndarray]) -> np.ndarray:
    n = states.n
    out = np.zeros(n, dtype=FLAG_DTYPE)
    marks = {"model_state_frozen": states.model_state_frozen,
             "iv_failed": states.iv_failed0 | states.iv_failed1,
             "iv_from_mark": states.iv_from_mark0 | states.iv_from_mark1,
             "iv_ill_posed": states.iv_ill_posed,
             "iv_not_self_consistent": states.iv_not_self_consistent,
             "monte_carlo": stochastic}
    marks.update(extra)
    for name, mask in marks.items():
        out |= np.where(np.asarray(mask, dtype=bool), FLAG_DTYPE(flag_bit(name)),
                        FLAG_DTYPE(0)).astype(FLAG_DTYPE)
    return out


def _iv_mismatch_flag(states: Any, iv_mm: np.ndarray) -> dict[str, np.ndarray]:
    """iv_not_self_consistent = the states' own flag OR a self-consistent IV that this
    revaluation engine does not reproduce (review R2-F4)."""
    return {"iv_not_self_consistent": states.iv_not_self_consistent | iv_mm}


def _iv_mismatch_diag(book: Book, iv_mm: np.ndarray) -> dict[str, list]:
    return {"iv_engine_mismatch": book.position_id[iv_mm].tolist()}


def _subset_label(row: np.ndarray) -> tuple[str, ...]:
    return tuple(f for f, on in zip(FACTORS, row.tolist()) if on)


def _diagnostics(base: int, info: dict, bp: Any, at_t1: np.ndarray, states: Any,
                 extra: dict) -> dict:
    errors = [(pid, _subset_label(at_t1[cell[0]]) if cell else (), msg)
              for pid, cell, msg in bp.diagnostics["engine_errors"]]
    sub = at_t1.copy()
    sub.flags.writeable = False
    diag = {"seed": base, **info, "crn": True,
            "position_seeds": dict(bp.diagnostics["position_seeds"]),
            "engine_errors": errors, "n_engine_errors": int(bp.diagnostics["n_engine_errors"]),
            "warnings": list(bp.diagnostics["warnings"]),
            "n_warnings": int(bp.diagnostics["n_warnings"]),
            "subsets": sub, "n_pricings": int(at_t1.shape[0]), "dt": states.dt,
            "tau_source": states.tau_source, "iv_source": states.iv_source,
            "stderr_rows": ("V0", "V1")}
    diag.update(extra)
    return diag


def _units(names: Sequence[str]) -> dict:
    u = dict(_BASE_UNITS)
    for c in names:
        u[c] = _CURRENCY
    return u


def _finish(book: Book, bp: Any, comps_unit: dict, V0: np.ndarray, V1: np.ndarray,
            se0: np.ndarray, se1: np.ndarray, *, method: str, names: tuple[str, ...],
            flags: np.ndarray, diag: dict) -> RevalResult:
    """Apply N, the NaN rule (V0 or V1 NaN -> every component NaN) and build the result."""
    N = book.units
    broken = np.isnan(V0) | np.isnan(V1)
    comps = {}
    for c, v in comps_unit.items():
        x = np.array(N * v, dtype=np.float64)
        x[broken] = np.nan
        comps[c] = x
    full = N * (V1 - V0)
    return RevalResult(components=comps, V0=np.array(V0, dtype=np.float64),
                       V1=np.array(V1, dtype=np.float64), full=full,
                       stderr=np.vstack([se0, se1]), measure=bp.measure, model_id=bp.model_id,
                       method=method, order_or_factors=names, flags=flags,
                       units=_units(comps), diagnostics=diag)


def _unlisted_info(states: Any, names: tuple[str, ...]) -> tuple[tuple[str, ...], np.ndarray]:
    unlisted = tuple(f for f in FACTORS if f not in names)
    mv = states.moved()
    moved = np.zeros(states.n, dtype=bool)
    for f in unlisted:
        moved |= mv[f]
    return unlisted, moved


def full_revaluation(book: Book, states: Any, *, policy: PricingPolicy = PricingPolicy(),
                     seed: Any = DEFAULT_SEED) -> RevalResult:
    """Full revaluation N [V(state1) - V(state0)] of every position (SPEC §3.7; contract §7).

    One batched pricing of the two states; ``components`` is empty (no factor decomposition).
    The seed is resolved once (L12). See the module docstring for flags and failures.
    """
    _, stochastic, iv_mm = _check_book_states(book, states, policy)
    base, info = resolve_book_seed(seed)
    at = np.zeros((2, len(FACTORS)), dtype=bool)
    at[1] = True
    bp = _price_subsets(book, states, at, policy, base)
    V0, V1 = bp.value[0], bp.value[1]
    eng = bp.flags["engine_error"].any(axis=0)
    flags = _flags(states, stochastic, {"engine_error": eng, **_iv_mismatch_flag(states, iv_mm)})
    diag = _diagnostics(base, info, bp, at, states, {"unlisted": (), "moved": states.moved(),
                                                     **_iv_mismatch_diag(book, iv_mm)})
    return _finish(book, bp, {}, V0, V1, bp.stderr[0], bp.stderr[1], method="full", names=(),
                   flags=flags, diag=diag)


def stepwise_attribution(book: Book, states: Any, *, order: Sequence[str] = FACTORS,
                         split_spot: bool = False, policy: PricingPolicy = PricingPolicy(),
                         seed: Any = DEFAULT_SEED) -> RevalResult:
    """Step-wise (sequential) revaluation in ``order`` (SPEC §3.8, §6 A6; contract §7).

    step_j = V(o_1..o_j at t1) - V(o_1..o_{j-1} at t1), N applied; unlisted factors stay at t0
    and their joint effect is the "other" component (GP-11). ``split_spot=True`` replaces the
    spot step by spot_delta + spot_gamma_higher (Δ at the spot step's base state). Prices the
    k + 1 chain subsets (+ V1 when k < 5) in one call; the seed is resolved once (L12).
    """
    names = _check_factor_list(order, "order")
    if not isinstance(split_spot, (bool, np.bool_)):
        raise ValueError(f"split_spot must be a bool, got {split_spot!r}")
    if split_spot and "S" not in names:
        raise ValueError("split_spot=True needs 'S' in order (it splits the spot step)")
    _, stochastic, iv_mm = _check_book_states(book, states, policy)
    base, info = resolve_book_seed(seed)
    k = len(names)
    chain = np.zeros((k + 1, k), dtype=bool)
    for j in range(1, k + 1):
        chain[j, :j] = True
    at = _at_t1(chain, names)
    if k < len(FACTORS):
        at = np.vstack([at, np.ones((1, len(FACTORS)), dtype=bool)])
    bp = _price_subsets(book, states, at, policy, base)
    vals = bp.value
    steps = vals[1:k + 1] - vals[:k]
    V0, V1 = vals[0], vals[-1]
    comps: dict[str, np.ndarray] = {}
    extra_flags: dict[str, np.ndarray] = {"engine_error": bp.flags["engine_error"].any(axis=0),
                                          **_iv_mismatch_flag(states, iv_mm)}
    extra_diag: dict[str, Any] = _iv_mismatch_diag(book, iv_mm)
    gbp = None
    for j, f in enumerate(names):
        if f == "S" and split_spot:
            gbp = _price_subsets(book, states, at[j:j + 1], policy, base, greeks=True)
            delta = gbp.greeks.delta[0]
            spot_delta = delta * (states.S1 - states.S0)
            comps["spot_delta"] = spot_delta
            comps["spot_gamma_higher"] = steps[j] - spot_delta
            extra_flags["engine_error"] = extra_flags["engine_error"] | gbp.flags["engine_error"][0]
            extra_flags["dirac_cell"] = gbp.flags["dirac_cell"][0]
            extra_flags["greek_missing"] = np.asarray(gbp.greeks_missing["delta"], dtype=bool)
            extra_diag["spot_step_base"] = names[:j]
            extra_diag["spot_step"] = book.units * steps[j]
        else:
            comps[FACTOR_COMPONENT[f]] = steps[j]
    unlisted, moved = _unlisted_info(states, names)
    if unlisted:
        comps["other"] = V1 - vals[k]
        extra_flags["unlisted_factor_moved"] = moved
    flags = _flags(states, stochastic, extra_flags)
    extra_diag.update({"unlisted": unlisted, "moved": states.moved(), "order": names,
                       "split_spot": bool(split_spot)})
    diag = _diagnostics(base, info, bp, at, states, extra_diag)
    if gbp is not None:
        diag["n_engine_errors"] += int(gbp.diagnostics["n_engine_errors"])
        diag["engine_errors"] += [(pid, names[:names.index("S")], msg)
                                  for pid, _, msg in gbp.diagnostics["engine_errors"]]
    return _finish(book, bp, comps, V0, V1, bp.stderr[0], bp.stderr[-1], method="stepwise",
                   names=names, flags=flags, diag=diag)


def shapley_attribution(book: Book, states: Any, *, factors: Sequence[str] = FACTORS,
                        policy: PricingPolicy = PricingPolicy(),
                        seed: Any = DEFAULT_SEED) -> RevalResult:
    """Shapley revaluation over ``factors`` (k <= 5; SPEC §3.8, §6 A7; contract §7) [H].

    phi_i = Σ_{A ⊆ F∖{i}} |A|!(k−|A|−1)!/k! · [V(A∪{i}) − V(A)], N applied, from ONE batched
    pricing of the (2^k [+1], n) subset states (32 per position at the default k = 5).
    Unlisted factors stay at t0; their joint effect is "other" = N[V1 − V(F)] (GP-11). The
    components are order-independent and telescope to ``full``; the seed is resolved once (L12).
    """
    names = _check_factor_list(factors, "factors")
    _, stochastic, iv_mm = _check_book_states(book, states, policy)
    base, info = resolve_book_seed(seed)
    k = len(names)
    masks = _subset_matrix(k)
    at = _at_t1(masks, names)
    if k < len(FACTORS):
        at = np.vstack([at, np.ones((1, len(FACTORS)), dtype=bool)])
    bp = _price_subsets(book, states, at, policy, base)
    vals = bp.value
    m = 1 << k
    phi = _shapley_from_values(vals[:m], k)
    comps = {FACTOR_COMPONENT[f]: phi[j] for j, f in enumerate(names)}
    V0, V1 = vals[0], vals[-1]
    extra_flags: dict[str, np.ndarray] = {"engine_error": bp.flags["engine_error"].any(axis=0),
                                          **_iv_mismatch_flag(states, iv_mm)}
    unlisted, moved = _unlisted_info(states, names)
    if unlisted:
        comps["other"] = V1 - vals[m - 1]
        extra_flags["unlisted_factor_moved"] = moved
    flags = _flags(states, stochastic, extra_flags)
    diag = _diagnostics(base, info, bp, at, states,
                        {"unlisted": unlisted, "moved": states.moved(), "factors": names,
                         **_iv_mismatch_diag(book, iv_mm)})
    return _finish(book, bp, comps, V0, V1, bp.stderr[0], bp.stderr[-1], method="shapley",
                   names=names, flags=flags, diag=diag)
