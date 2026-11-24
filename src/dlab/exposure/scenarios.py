"""Book revaluation on sticky-strike spot x vol scenarios, with the Taylor error surface.

Purpose
    Full revaluation of a ``Book`` under deterministic spot / vol shocks (a risk matrix / stress
    grid; SPEC_GREEK_PNL §6 A9, DO T3), next to the Taylor estimate of the same moves from the base
    Greeks, so the error surface shows where the Greek explain breaks down. ``revalue_scenarios``
    takes a list of m scenarios (spot_shocks[i], vol_shocks[i]); ``revalue_grid`` takes the tensor
    product of n_s spot and n_v vol shocks and reshapes every cell axis to (n_s, n_v). Both price
    through ``dlab.exposure.pricing`` (the single book revaluation adapter) and compute Taylor
    terms through ``dlab.attribution.taylor.taylor_terms`` (the single Taylor engine): nothing
    here multiplies a Greek by a move by hand except the equity identity E·ΔS.
    Tags: [M] replication of the plan card exposure.scenarios / SPEC A9 (established full
    revaluation + Taylor error surface); per-underlying shocks and the P-label ``shock_source``
    are the HP.C15 mechanism [X].

API
    DEFAULT_SPOT_SHOCKS = linspace(-0.10, 0.10, 9)   relative spot shocks
    DEFAULT_VOL_SHOCKS  = linspace(-0.10, 0.10, 9)   absolute vol shocks (0.10 = 10 vol points)
    revalue_scenarios(book, snapshot, *, spot_shocks, vol_shocks, policy=PricingPolicy(),
                      taylor_level="B", horizon=0.0, group_by=None, shock_source="deterministic",
                      allow_large_vol_shocks=False, chunk_elements=2_000_000, seed=DEFAULT_SEED,
                      tau_source="auto") -> ScenarioResult          (flat (m,) scenario axis)
    revalue_grid(book, snapshot, *, spot_shocks=DEFAULT_SPOT_SHOCKS, vol_shocks=DEFAULT_VOL_SHOCKS,
                 <same keywords>) -> GridResult                    ((n_s, n_v) cell axes)
    spot_shocks: a 1-D sequence (the same relative shock for every underlying, L14) or a mapping
    {underlying_id: 1-D sequence} covering every underlying of the book (per-underlying shocks;
    beta-scaled shocks would mix P into a Q grid and are not offered).

Equations (per position i on underlying u, N_i = n_i M_i; base = the snapshot state)
    S_i' = S_u (1 + ds_u),  dS_i = S_i' - S_u;   sigma_i' = sigma_i + dv (bs_iv rows; sticky-strike:
    the per-contract IV moves in parallel, the skew is frozen, DO-17);  tau_i' = tau_i - horizon;
    r, q held.
    pnl  = Σ_i N_i [V_i(S', sigma', tau') - V_i(base)]                 (equity: N_i dS_i exactly)
    taylor = Σ_i taylor_terms(base Greeks; dS_i, dsigma = dv, dt = horizon, dr = dq = 0, N_i,
             level).total                                              (equity: N_i dS_i)
    error = pnl - taylor (same sign as an attribution residual)
    base_value = Σ_i N_i V_i(base);  stderr_shocked_value = sqrt(Σ_i (N_i se_i)^2) of the shocked
    values (deterministic rows contribute 0; a NaN SE of a stochastic row propagates)
    Truncation (ERRATA GP-16, GP-24, GP-09): with horizon 0, Level B is third order along (S, sigma)
    (error O(|(dS, dv)|^3)); Level A is second order on joint moves (third order only on pure spot
    moves); with horizon > 0 Level B is second order (B+ restores third order in (S, sigma, t)).

Input guards (no silent value)
    * sigma_i + dv < -1e-12 (bs_iv rows): NaN for that position in that cell (pnl and Taylor),
      counted in ``n_invalid`` (no floor); values in [-1e-12, 0) are set to exactly 0.0 and use
      the sigma = 0 limits (documented rounding tolerance). Absolute shocks with no floor mean one
      position with sigma_i < |min dv| makes that whole book column NaN (L10): with
      DEFAULT_VOL_SHOCKS (+-0.10) any book holding a contract below 10 vol has a NaN dv = -0.10
      column; ``n_invalid`` shows the count. Relative vol shocks are deferred (§13, §14 #13).
    * max|dv| >= 1 raises unless ``allow_large_vol_shocks=True`` (likely vol points passed as
      decimals); ds < -1 raises (ds = -1 is S = 0 and uses the limits); NaN / inf / empty / non
      1-D shocks raise.
    * A row with vol_basis != "bs_iv" (Merton sigma, Heston sqrt(v0), declared callables) and any
      dv != 0 raises, naming the vol basis and vega_kind (L11, HP-28): a BS-IV move has no meaning
      for a model-parameter vol. A spot-only grid (every dv exactly 0) runs for every basis.
    * horizon must be finite and >= 0, and tau_i - horizon >= 0 for every option row.
    * Point in time (L7): an option row whose tau is its stored year fraction (tau_source
      "option.expiry": no expiry_at under "auto", or requested explicitly) while ``book.as_of``
      differs from ``snapshot.as_of`` raises, naming the ids (a stale tau; the shared guard of
      ``dlab.exposure.pricing.snapshot_states``, as in ``translate`` / ``exposure``). Rows with
      expiry_at measure tau from the snapshot's as_of and run; ``diagnostics["as_of_mismatch"]``
      lists every row whose as_of differs.
    * Policy keys (review R3-EXP-01): both entry points are whole-book calls, so a PricingPolicy
      by_position / by_instrument / by_underlying key that routes no option row of the book (a
      typo, an equity row's id) raises before any pricing, as in ``price_snapshot``;
      ``PricingPolicy.restricted_to(book)`` makes a superset policy explicit.
    * Level "B+" needs theta_tt and is offered for books whose option rows are all priced by a
      European black_scholes spec (``bsm_theta_tt``; "BS policy only in P3"). theta_tt is a
      central tau difference and is unavailable at tau = 0 (or wherever its stencil cannot be
      formed; ``diagnostics["theta_tt_unavailable"]``): such a row's term N·½·Θ_tt·Δt² is exactly
      0 at horizon 0 (always the case for a tau = 0 row), so B+ equals B there; with horizon > 0
      it is NaN for that position.
    * Engine failures in a cell give NaN for that position in that cell, counted in
      ``n_engine_error`` (with ``diagnostics["engine_errors"]``: position_id, cell index, message);
      the grid never aborts. A failure at the base makes the position NaN in every cell (counted
      in every cell; ``diagnostics["base_engine_errors"]``).
    * A failure of the base Greek call only (the base value is finite, but the engine returns NaN
      Greeks, e.g. a numerical vanna / volga / vega bump that leaves the engine's valid range)
      makes that position's Taylor (and error) NaN in every cell whose level uses a failed Greek,
      including cells whose move product is 0 (a present-but-NaN Greek is never "not needed",
      contract §6); its P&L stays finite and ``n_engine_error`` does not count it. The position
      and the failed Greeks are in ``diagnostics["greek_engine_errors"]`` ((position_id,
      message) pairs; ``n_greek_engine_errors`` counts the positions).
    * Missing Greeks follow the taylor_terms rule (contract §6): a Greek the engine does not
      compute (``greeks="analytic"`` specs) makes the Taylor value NaN only in cells where its move
      product is nonzero (listed in ``diagnostics["taylor_missing"]``), never a silent Level A. A
      Dirac-cell NaN Greek (R2: tau = 0 at S = K) makes that position's Taylor NaN in every cell
      while its P&L stays finite (``diagnostics["dirac_positions"]``).
    * ``diagnostics["taylor_nan_positions"]`` lists every position whose Taylor is NaN in at least
      one cell where its P&L is finite, whatever the cause above, so no Taylor / error NaN is
      unreported (cells NaN because the P&L itself is NaN are counted by ``n_invalid`` /
      ``n_engine_error``).

Chunking and seeds
    Cells are priced in chunks of at most ``chunk_elements`` cell x position elements (one
    ``price_positions`` call per chunk). The seed is resolved once (L12) and its int base passed
    to every call, so a stochastic position uses the same seed in the base and in every cell
    (common random numbers): its centre cell reproduces the base exactly.

Units
    spot_shocks: relative decimal; vol_shocks: absolute decimal of the BS IV (0.01 = 1 vol point);
    horizon: years (ACT/365F); pnl, taylor, error, *_by_group, base_value, stderr_shocked_value:
    currency for the whole position (N = n·M applied), pricing measure; n_invalid, n_engine_error:
    position counts. ``measures`` lists the pricing labels (model values: the pricer's Q label;
    equity: "traded"); ``shock_source`` is "deterministic" or the P label of the scenario
    generator (the revaluation itself stays under the pricing measure; HP.C15 mechanism).

Sources: Phase 3 interface contract §0.2 (L4, L4a, L9, L10, L11, L12, L14), §1.7, §3, §6 (missing
    Greek rule); SPEC_GREEK_PNL_ATTRIBUTION §3.11 (sticky-strike), §6 A9; SPEC_DERIVATIVES_LAB
    §3.12 / §6.12 (scenario_matrix); SPEC_heston_pq_box_rates §3.8 (Q-Greeks x P-scenarios
    mechanism); specs/COMPONENT_CATALOG.md GP.C13, MS.C34, HP.C15, DO.C12; ERRATA GP-09, GP-16,
    GP-24, DO-17, MS-10, HP-28. The existing ``dlab.core.market.scenario_grid`` (meshgrid helper,
    silent 1e-8 vol floor) is unchanged and not used here.

Limitations
    * ``stderr_shocked_value`` is the SE of the shocked book value, not of the P&L cell: under
      common random numbers the shocked - base difference has a much smaller SE, which the engines
      do not expose (paired P&L SEs are deferred, contract §13).
    * Vol shocks are absolute and parallel per contract (sticky-strike); relative shocks, surface
      dynamics (sticky-delta) and shocks to model-parameter vols are deferred (§13).
    * r and q are held; horizon rolls tau only (no carry of spot, no rate / dividend scenario).
    * Non-BS engines are priced per position (scalar-only engines per cell), so large grids on
      binomial / Monte Carlo / Heston books are slow; the Greeks of such rows are numerical
      (``PricerSpec.greeks``).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.rng import DEFAULT_SEED
from ..attribution.taylor import LEVEL_COMPONENTS, TRUNCATION, bsm_theta_tt, taylor_terms
from ..core.result import GreekVector, validate_measure
from ..core.snapshot import MarketSnapshot
from .book import TAU_SOURCES, Book
from .pricing import (PricingPolicy, _check_policy_keys, price_positions, resolve_book_seed,
                      snapshot_states)

__all__ = ["DEFAULT_SPOT_SHOCKS", "DEFAULT_VOL_SHOCKS", "SCENARIO_TAYLOR_LEVELS", "ScenarioResult",
           "GridResult", "revalue_scenarios", "revalue_grid"]

#: relative spot shocks of the default grid (-10% ... +10%)
DEFAULT_SPOT_SHOCKS = np.linspace(-0.10, 0.10, 9)
#: absolute vol shocks of the default grid (-10 ... +10 vol points, as decimals)
DEFAULT_VOL_SHOCKS = np.linspace(-0.10, 0.10, 9)
DEFAULT_SPOT_SHOCKS.flags.writeable = False
DEFAULT_VOL_SHOCKS.flags.writeable = False
#: Taylor levels of the error surface ("none" skips it)
SCENARIO_TAYLOR_LEVELS: tuple[str, ...] = ("A", "B", "B+", "none")

_VOL_TOL = 1e-12            # sigma + dv in [-1e-12, 0) is rounded to exactly 0.0
_MAX_ERRORS = 100
_DEFAULT_POLICY = PricingPolicy()
_CURRENCY = "currency for the whole position (N = n·M applied); pricing measure"


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


# ============================================================================ results

@dataclass(frozen=True)
class ScenarioResult:
    """Revaluation of m scenarios (flat (m,) cell axis); see the module docstring.

    GridResult has the same fields with (n_s, n_v) cell axes.
    """

    spot_shocks: np.ndarray
    vol_shocks: np.ndarray
    horizon: float
    pnl: np.ndarray
    taylor: np.ndarray | None
    error: np.ndarray | None
    taylor_level: str
    group_keys: tuple | None
    group_labels: np.ndarray | None
    pnl_by_group: np.ndarray | None
    taylor_by_group: np.ndarray | None
    error_by_group: np.ndarray | None
    base_value: float
    stderr_shocked_value: np.ndarray
    n_invalid: np.ndarray
    n_engine_error: np.ndarray
    shock_source: str
    measures: tuple[str, ...]
    units: Mapping[str, str]
    diagnostics: dict
    vol_move: str = "sticky_strike"

    def __post_init__(self) -> None:
        if self.vol_move != "sticky_strike":
            raise ValueError(f"vol_move must be 'sticky_strike' (sticky-delta / surface dynamics: "
                             f"P7), got {self.vol_move!r}")
        if self.taylor_level not in SCENARIO_TAYLOR_LEVELS:
            raise ValueError(f"taylor_level must be one of {SCENARIO_TAYLOR_LEVELS}, got "
                             f"{self.taylor_level!r}")
        for m in self.measures:
            validate_measure(m)
        object.__setattr__(self, "measures", tuple(self.measures))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))


@dataclass(frozen=True)
class GridResult(ScenarioResult):
    """Revaluation of the spot x vol tensor grid: every cell array has shape (n_s, n_v) and every
    by-group array (g, n_s, n_v); see the module docstring and ``ScenarioResult``."""


# ============================================================================ validation

def _shock_vector(x: Any, name: str) -> np.ndarray:
    if x is None or isinstance(x, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a 1-D sequence of numbers, got {_short(x)}")
    try:
        a = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 1-D sequence of numbers, got {_short(x)}") from None
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers, got dtype {a.dtype}")
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence, got shape {a.shape}")
    a = np.array(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite (NaN / inf shocks are not scenarios)")
    return a


def _check_spot(a: np.ndarray, name: str) -> None:
    if (a < -1.0).any():
        raise ValueError(f"{name}: relative spot shocks must be >= -1 (ds = -1 is S = 0), got "
                         f"min {float(a.min())!r}")


def _spot_shocks(x: Any, book: Book) -> tuple[np.ndarray, np.ndarray, tuple[str, ...] | None]:
    """(result field, per-position shock table (L, n) or (L, 1), underlyings or None)."""
    if isinstance(x, Mapping):
        unds = sorted(set(book.underlying_id.tolist()))
        missing = [u for u in unds if u not in x]
        if missing:
            raise ValueError(f"spot_shocks has no shocks for underlying_id(s) "
                             f"{', '.join(repr(u) for u in missing[:10])}: per-underlying shocks "
                             "must cover every underlying of the book (no default shock)")
        rows = [_shock_vector(x[u], f"spot_shocks[{u!r}]") for u in unds]
        lengths = {r.size for r in rows}
        if len(lengths) != 1:
            raise ValueError(f"spot_shocks: every underlying needs the same number of shocks, got "
                             f"lengths {sorted(lengths)}")
        table = np.vstack(rows)                                   # (n_u, L)
        _check_spot(table, "spot_shocks")
        pos = np.searchsorted(np.array(unds), book.underlying_id)
        return table, table[pos].T.copy(), tuple(unds)
    a = _shock_vector(x, "spot_shocks")
    _check_spot(a, "spot_shocks")
    return a, a[:, None], None


def _vol_shocks(x: Any, allow_large: bool) -> np.ndarray:
    a = _shock_vector(x, "vol_shocks")
    if not allow_large and float(np.max(np.abs(a))) >= 1.0:
        raise ValueError(f"vol_shocks are absolute decimals of the implied vol (0.01 = 1 vol "
                         f"point); max |dv| = {float(np.max(np.abs(a)))!r} >= 1 looks like vol "
                         "points passed as decimals (pass allow_large_vol_shocks=True if intended)")
    return a


def _check_options(book, snapshot, policy, taylor_level, horizon, group_by, shock_source,
                   allow_large, chunk_elements, tau_source) -> tuple[float, int]:
    if not isinstance(book, Book):
        raise ValueError(f"book must be a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(snapshot, MarketSnapshot):
        raise ValueError(f"snapshot must be a dlab.core.MarketSnapshot, got "
                         f"{type(snapshot).__name__}")
    if not isinstance(policy, PricingPolicy):
        raise ValueError(f"policy must be a PricingPolicy, got {type(policy).__name__}")
    _check_policy_keys(policy, book)            # whole-book entry point (review R3-EXP-01)
    if taylor_level not in SCENARIO_TAYLOR_LEVELS:
        raise ValueError(f"taylor_level must be one of {SCENARIO_TAYLOR_LEVELS}, got "
                         f"{_short(taylor_level)}")
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, float, np.integer,
                                                                         np.floating)):
        raise ValueError(f"horizon must be a number of years >= 0, got {_short(horizon)}")
    h = float(horizon)
    if not math.isfinite(h) or h < 0.0:
        raise ValueError(f"horizon must be finite and >= 0 (years), got {h!r}")
    if group_by is not None:
        if isinstance(group_by, str):
            group_by = (group_by,)
        book.group_codes(tuple(group_by))                         # validates the keys
    if shock_source != "deterministic":
        ok = isinstance(shock_source, str)
        if ok:
            try:
                validate_measure(shock_source)
            except ValueError:
                ok = False
        if not ok or not shock_source.startswith("P"):
            raise ValueError(f"shock_source must be 'deterministic' or the P label of the scenario "
                             f"generator ('P' / 'P-forecast:<model>'), got {_short(shock_source)}")
    if not isinstance(allow_large, (bool, np.bool_)):
        raise ValueError(f"allow_large_vol_shocks must be a bool, got {_short(allow_large)}")
    if isinstance(chunk_elements, (bool, np.bool_)) or not isinstance(
            chunk_elements, (int, np.integer)) or int(chunk_elements) < 1:
        raise ValueError(f"chunk_elements must be an integer >= 1, got {_short(chunk_elements)}")
    if tau_source not in TAU_SOURCES:
        raise ValueError(f"tau_source must be one of {TAU_SOURCES} (single-snapshot sources), got "
                         f"{_short(tau_source)}")
    return h, int(chunk_elements)


def _ids(book: Book, mask: np.ndarray) -> str:
    rows = np.flatnonzero(mask)
    shown = ", ".join(repr(x) for x in book.position_id[rows[:10]].tolist())
    more = f" (+{rows.size - 10} more)" if rows.size > 10 else ""
    return f"{shown}{more}"


# ============================================================================ Taylor groups

def _taylor_groups(book: Book, gbp: Any, level: str, theta_tt: np.ndarray | None,
                   measure: np.ndarray, vega_kind: np.ndarray) -> list[tuple]:
    """Option rows grouped by (measure, vega_kind, missing-Greek pattern): one taylor_terms call
    per group with None for the Greeks the engine did not compute (contract §6 rule)."""
    fields = [c for c in LEVEL_COMPONENTS[level] if c != "theta_tt"]
    opt = np.flatnonzero(book.is_option)
    if opt.size == 0:
        return []
    miss = np.vstack([np.asarray(gbp.greeks_missing[f], dtype=bool) for f in fields]).T  # (n, f)
    m_lab, m_code = np.unique(measure[opt], return_inverse=True)
    k_lab, k_code = np.unique(vega_kind[opt], return_inverse=True)
    m_code = np.asarray(m_code, dtype=np.int64).ravel()            # .ravel(): numpy 2.0.x
    k_code = np.asarray(k_code, dtype=np.int64).ravel()
    bits = miss[opt].astype(np.int64) @ (np.int64(1) << np.arange(len(fields), dtype=np.int64))
    key = (m_code * k_lab.size + k_code) * (1 << len(fields)) + bits
    uniq, inv = np.unique(key, return_inverse=True)
    inv = np.asarray(inv, dtype=np.int64).ravel()
    out = []
    g = gbp.greeks
    for u in range(uniq.size):
        sel = inv == u
        cols = opt[sel]
        first = int(np.flatnonzero(sel)[0])
        meas, kind = str(m_lab[m_code[first]]), str(k_lab[k_code[first]])
        pattern = miss[cols[0]].tolist()
        kw = {}
        for f, absent in zip(fields, pattern):
            kw[f] = None if absent else np.asarray(getattr(g, f))[cols]
        gv = GreekVector(**{f: kw.get(f) for f in ("delta", "gamma", "vega", "theta", "rho")},
                         **{f: kw[f] for f in fields if f not in ("delta", "gamma", "vega", "theta",
                                                                   "rho")},
                         vega_kind=kind)
        tt = None if theta_tt is None else theta_tt[cols]
        out.append((cols, gv, meas, tt))
    return out


# ============================================================================ the engine

def _run(book: Book, snapshot: MarketSnapshot, *, ds_table: np.ndarray, s_idx: np.ndarray,
         dv: np.ndarray, policy: PricingPolicy, taylor_level: str, horizon: float, group_by: Any,
         chunk_elements: int, seed: Any, tau_source: str, grid_shape: tuple[int, ...]) -> dict:
    n = book.n
    m = int(dv.size)
    base, seed_info = resolve_book_seed(seed)
    # point in time (L7; review R2-F2 / R3-EXP-02): snapshot_states raises for an option row priced
    # at its stored year-fraction tau on a snapshot at another as_of (a stale tau), naming the ids
    st = snapshot_states(book, snapshot, policy=policy, tau_source=tau_source)
    opt = book.is_option
    as_of_mismatch = book.as_of != np.datetime64(snapshot.as_of, "us")
    vol_basis = st["vol_basis"]
    specs = policy.resolve(book)
    bs_rows = opt & (vol_basis == "bs_iv")
    # ---- L11 / HP-28: no BS-IV shock on a model-parameter vol
    model_rows = opt & ~bs_rows
    if model_rows.any() and bool(np.any(dv != 0.0)):
        i = int(np.flatnonzero(model_rows)[0])
        s = specs[i]
        raise ValueError(f"vol shocks (dv != 0) move the per-contract BS implied vol; position_id "
                         f"{str(book.position_id[i])!r} has vol_basis {s.vol_basis!r} (vega_kind "
                         f"{s.vega_kind!r}), whose vol is a model parameter (contract L11, ERRATA "
                         "HP-28); run a spot-only grid (vol_shocks=[0.0]) for such books")
    # ---- horizon
    tau = st["tau"]
    tau_h = tau - horizon
    with np.errstate(invalid="ignore"):
        bad = opt & (tau_h < 0.0)
    if bad.any():
        raise ValueError(f"horizon {horizon!r} years exceeds the time to expiry of position_id "
                         f"{_ids(book, bad)} (tau - horizon < 0)")
    # ---- B+ needs theta_tt: BS European rows only
    if taylor_level == "B+":
        not_bs = np.array([s is not None and (s.is_callable or s.model != "black_scholes")
                           for s in specs.tolist()], dtype=bool)
        if (opt & not_bs).any():
            raise ValueError(f"taylor_level 'B+' needs theta_tt, available for European "
                             f"black_scholes rows only (BS policy in P3); not at position_id "
                             f"{_ids(book, opt & not_bs)}")
    S, r, sigma, q = st["S"], st["r"], st["sigma"], st["q"]
    N = book.units
    stochastic = np.array([s is not None and bool(s.stochastic) for s in specs.tolist()],
                          dtype=bool)
    # ---- base values at the snapshot state (the same kind of call as the cells, so the centre
    #      cell of a horizon-0 grid is exactly 0) and the base Greeks
    bp0 = price_positions(book, S=S, tau=tau, r=r, sigma=sigma, q=q, policy=policy, seed=base)
    V_base = bp0.value
    base_err = np.asarray(bp0.flags["engine_error"], dtype=bool)
    position_seeds = dict(bp0.diagnostics["position_seeds"])
    groups: list[tuple] = []
    dirac_positions: list[str] = []
    taylor_missing: set[str] = set()
    greek_errors: list[tuple] = []
    n_greek_errors = 0
    n_greek_warn = 0
    tt_unavailable: list[str] = []
    if taylor_level != "none":
        gbp = price_positions(book, S=S, tau=tau, r=r, sigma=sigma, q=q, policy=policy, greeks=True,
                              order=1 if taylor_level == "A" else 2, seed=base)
        dirac = np.asarray(gbp.flags["dirac_cell"], dtype=bool).reshape(n)
        dirac_positions = book.position_id[dirac].tolist()
        # ---- a Greek call that fails where the value call succeeded (review R2-F1): its NaN
        #      Greeks make that position's Taylor NaN (contract §6: a present-but-NaN Greek is
        #      never "not needed"); name the position and the failed Greeks. Rows whose base
        #      value failed are already in base_engine_errors.
        g_err = np.asarray(gbp.flags["engine_error"], dtype=bool).reshape(n) & ~base_err
        n_greek_errors = int(np.count_nonzero(g_err))
        failed_ids = set(book.position_id[g_err].tolist())
        greek_errors = [(pid, msg) for pid, _, msg in gbp.diagnostics["engine_errors"]
                        if pid in failed_ids]
        n_greek_warn = int(gbp.diagnostics["n_warnings"])
        tt = None
        if taylor_level == "B+":
            # theta_tt by a central tau difference needs tau > 0 (review R2-F5): at tau = 0 (and
            # where the stencil cannot be formed) it is unavailable. Such a row's theta_tt term
            # N·½·Θ_tt·Δt² has the move product Δt² = horizon² = 0 whenever horizon = 0 (always
            # the case for a tau = 0 row: tau - horizon >= 0), so the term is exactly 0 there
            # (contract §6 rule for a Greek not computed); with horizon > 0 it stays NaN.
            tt = np.full(n, np.nan)
            with np.errstate(invalid="ignore"):
                o = np.flatnonzero(opt & (tau > 0.0))
                inputs_ok = (opt & np.isfinite(S) & np.isfinite(tau) & np.isfinite(sigma)
                             & np.isfinite(r) & np.isfinite(q))
            if o.size:
                tt[o] = bsm_theta_tt(S[o], book.strike[o], tau[o], r[o], sigma[o], q[o],
                                     book.right[o])
            unavailable = inputs_ok & np.isnan(tt)
            tt_unavailable = book.position_id[unavailable].tolist()
            if horizon == 0.0:
                tt[unavailable] = 0.0
        groups = _taylor_groups(book, gbp, taylor_level, tt, gbp.measure, gbp.vega_kind)
    # ---- groups of the result
    if group_by is not None:
        keys = (group_by,) if isinstance(group_by, str) else tuple(group_by)
        codes, labels = book.group_codes(keys)
        order = np.argsort(codes, kind="stable")
        sc = codes[order]
        starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
        G = int(labels.shape[0])
    else:
        keys, labels, order, starts, G = None, None, None, None, 0
    pnl = np.empty(m)
    taylor = np.empty(m) if taylor_level != "none" else None
    se_cell = np.empty(m)
    n_invalid = np.zeros(m, dtype=np.int64)
    n_eng = np.zeros(m, dtype=np.int64)
    pnl_g = np.empty((G, m)) if G else None
    tay_g = np.empty((G, m)) if (G and taylor is not None) else None
    errors: list[tuple] = []
    n_errors = 0
    n_warn = 0
    n_rounded = 0
    tay_nan = np.zeros(n, dtype=bool)
    eq = ~opt
    chunk = max(1, chunk_elements // n)
    n_chunks = 0
    for c0 in range(0, m, chunk):
        c1 = min(m, c0 + chunk)
        n_chunks += 1
        ds = ds_table[s_idx[c0:c1]]                                   # (c, n) or (c, 1)
        S_sh = S[None, :] * (1.0 + ds)
        S_sh = np.broadcast_to(S_sh, (c1 - c0, n))
        dS = S_sh - S[None, :]
        dvc = dv[c0:c1][:, None]
        sig_sh = np.where(bs_rows[None, :], sigma[None, :] + dvc, sigma[None, :])
        with np.errstate(invalid="ignore"):
            invalid = bs_rows[None, :] & (sig_sh < -_VOL_TOL)
            rounded = bs_rows[None, :] & (sig_sh < 0.0) & ~invalid
        n_rounded += int(np.count_nonzero(rounded))
        sig_sh = np.where(rounded, 0.0, sig_sh)
        sig_sh = np.where(invalid, np.nan, sig_sh)
        bp = price_positions(book, S=S_sh, tau=tau_h, r=r, sigma=sig_sh, q=q, policy=policy,
                             seed=base)
        position_seeds.update(bp.diagnostics["position_seeds"])
        V = bp.value
        pnl_pos = N[None, :] * (V - V_base[None, :])
        se = bp.stderr
        se_eff = np.where(stochastic[None, :], se, np.where(np.isnan(se), 0.0, se))
        se_cell[c0:c1] = np.sqrt(np.sum((N[None, :] * se_eff) ** 2, axis=1))
        n_invalid[c0:c1] = np.count_nonzero(invalid, axis=1)
        eng = np.asarray(bp.flags["engine_error"], dtype=bool) | base_err[None, :]
        n_eng[c0:c1] = np.count_nonzero(eng, axis=1)
        n_errors += int(bp.diagnostics["n_engine_errors"])
        n_warn += int(bp.diagnostics["n_warnings"])
        for pid, cell, msg in bp.diagnostics["engine_errors"]:
            if len(errors) < _MAX_ERRORS:
                gc = c0 + int(cell[0])
                where = tuple(int(x) for x in np.unravel_index(gc, grid_shape))
                errors.append((pid, where, msg))
        pnl[c0:c1] = np.sum(pnl_pos, axis=1)
        if pnl_g is not None:
            pnl_g[:, c0:c1] = np.add.reduceat(pnl_pos[:, order], starts, axis=1).T
        if taylor is not None:
            tay_pos = np.full((c1 - c0, n), np.nan)
            if eq.any():
                tay_pos[:, eq] = N[None, eq] * dS[:, eq]
            dsig = np.where(bs_rows[None, :], dvc, 0.0)
            for cols, gv, meas, tt in groups:
                tt_kw = {} if tt is None else {"theta_tt": tt}
                res = taylor_terms(gv, dS=dS[:, cols], dsigma=dsig[:, cols], dt=horizon,
                                   N=N[cols], level=taylor_level, measure=meas, **tt_kw)
                tay_pos[:, cols] = res.total
                taylor_missing.update(res.missing)
            tay_pos[invalid] = np.nan
            taylor[c0:c1] = np.sum(tay_pos, axis=1)
            # positions whose Taylor is NaN in a cell where their P&L is finite (every such
            # NaN is explained by dirac_positions, taylor_missing, greek_engine_errors or
            # theta_tt_unavailable; this list guarantees none goes unreported). A NaN position
            # cell makes its cell sum NaN, so the mask is only built for chunks that have one.
            if np.isnan(taylor[c0:c1]).any():
                tay_nan |= np.any(np.isnan(tay_pos) & ~np.isnan(pnl_pos), axis=0)
            if tay_g is not None:
                tay_g[:, c0:c1] = np.add.reduceat(tay_pos[:, order], starts, axis=1).T
    base_engine_errors = [(pid, msg) for pid, _, msg in bp0.diagnostics["engine_errors"]]
    return {
        "pnl": pnl, "taylor": taylor, "se": se_cell, "n_invalid": n_invalid, "n_eng": n_eng,
        "pnl_g": pnl_g, "tay_g": tay_g, "keys": keys, "labels": labels,
        "base_value": float(np.sum(N * V_base)),
        "measures": tuple(sorted(set(bp0.measure.tolist()))),
        "diagnostics": {
            "seed": base, **seed_info, "crn": True, "position_seeds": position_seeds,
            "engine_errors": errors, "n_engine_errors": n_errors,
            "base_engine_errors": base_engine_errors, "n_warnings": n_warn + int(
                bp0.diagnostics["n_warnings"]) + n_greek_warn,
            "greek_engine_errors": greek_errors, "n_greek_engine_errors": n_greek_errors,
            "taylor_nan_positions": book.position_id[tay_nan].tolist(),
            "theta_tt_unavailable": tt_unavailable, "as_of_mismatch": book.position_id[
                as_of_mismatch].tolist(),
            "taylor_missing": sorted(taylor_missing), "dirac_positions": dirac_positions,
            "truncation": TRUNCATION.get(taylor_level), "n_vol_rounded_to_zero": n_rounded,
            "n_chunks": n_chunks, "chunk_cells": chunk, "tau_source": st["tau_source"],
            "vol_basis": vol_basis, "as_of": snapshot.as_of, "snapshot_source": snapshot.source,
            "base_values": V_base,
        },
    }


def _units() -> dict:
    return {
        "spot_shocks": "relative decimal spot shock (0.01 = +1%); (n_u, L) per underlying_id when "
                       "given per underlying (ids in diagnostics['spot_shock_underlyings'])",
        "vol_shocks": "absolute decimal shock of the per-contract BS implied vol (0.01 = 1 vol "
                      "point); sticky-strike",
        "horizon": "years (ACT/365F) by which tau is rolled; the Taylor time move",
        "pnl": f"{_CURRENCY}: Σ N [V(shocked) - V(base)]",
        "taylor": f"{_CURRENCY}: Σ taylor_terms total at the base Greeks",
        "error": f"{_CURRENCY}: pnl - taylor (same sign as an attribution residual)",
        "pnl_by_group": f"{_CURRENCY}; per group (g, cells)",
        "taylor_by_group": f"{_CURRENCY}; per group (g, cells)",
        "error_by_group": f"{_CURRENCY}; per group (g, cells)",
        "base_value": f"{_CURRENCY}: Σ N V(base)",
        "stderr_shocked_value": "currency: sqrt(Σ (N se)^2) of the SHOCKED values (Monte Carlo "
                                "rows; deterministic rows 0); not the SE of the P&L cell",
        "n_invalid": "count of positions with sigma + dv < -1e-12 (NaN cells)",
        "n_engine_error": "count of positions whose cell (or base) failed in the engine",
    }


def _build(cls, run: dict, *, spot_field, vol_field, horizon, taylor_level, shock_source,
           cell_shape, extra_diag) -> ScenarioResult:
    def shp(a):
        return None if a is None else a.reshape(cell_shape)

    def gshp(a):
        return None if a is None else a.reshape((a.shape[0],) + cell_shape)

    pnl = shp(run["pnl"])
    taylor = shp(run["taylor"])
    error = None if taylor is None else pnl - taylor
    pnl_g = gshp(run["pnl_g"])
    tay_g = gshp(run["tay_g"])
    err_g = None if (pnl_g is None or tay_g is None) else pnl_g - tay_g
    diag = run["diagnostics"]
    diag.update(extra_diag)
    return cls(spot_shocks=spot_field, vol_shocks=vol_field, horizon=horizon, pnl=pnl,
               taylor=taylor, error=error, taylor_level=taylor_level, group_keys=run["keys"],
               group_labels=run["labels"], pnl_by_group=pnl_g, taylor_by_group=tay_g,
               error_by_group=err_g, base_value=run["base_value"],
               stderr_shocked_value=shp(run["se"]), n_invalid=shp(run["n_invalid"]),
               n_engine_error=shp(run["n_eng"]), shock_source=shock_source,
               measures=run["measures"], units=_units(), diagnostics=diag)


# ============================================================================ public API

def revalue_scenarios(book: Book, snapshot: MarketSnapshot, *, spot_shocks: Any, vol_shocks: Any,
                      policy: PricingPolicy = _DEFAULT_POLICY, taylor_level: str = "B",
                      horizon: float = 0.0, group_by: Any = None,
                      shock_source: str = "deterministic", allow_large_vol_shocks: bool = False,
                      chunk_elements: int = 2_000_000, seed: Any = DEFAULT_SEED,
                      tau_source: str = "auto") -> ScenarioResult:
    """Revalue m scenarios (spot_shocks[i], vol_shocks[i]) of ``book`` at ``snapshot``.

    spot_shocks: (m,) relative, or {underlying_id: (m,)}; vol_shocks: (m,) absolute decimals.
    Returns a ScenarioResult with (m,) cell arrays and (g, m) group arrays (see the module).
    """
    h, chunk = _check_options(book, snapshot, policy, taylor_level, horizon, group_by, shock_source,
                              allow_large_vol_shocks, chunk_elements, tau_source)
    spot_field, ds_table, unds = _spot_shocks(spot_shocks, book)
    dv = _vol_shocks(vol_shocks, bool(allow_large_vol_shocks))
    L = ds_table.shape[0]
    if L != dv.size:
        raise ValueError(f"spot_shocks and vol_shocks must have the same length (one scenario per "
                         f"index), got {L} and {dv.size}")
    run = _run(book, snapshot, ds_table=ds_table, s_idx=np.arange(L), dv=dv, policy=policy,
               taylor_level=taylor_level, horizon=h, group_by=group_by, chunk_elements=chunk,
               seed=seed, tau_source=tau_source, grid_shape=(L,))
    extra = {} if unds is None else {"spot_shock_underlyings": unds}
    return _build(ScenarioResult, run, spot_field=spot_field, vol_field=dv, horizon=h,
                  taylor_level=taylor_level, shock_source=shock_source, cell_shape=(L,),
                  extra_diag=extra)


def revalue_grid(book: Book, snapshot: MarketSnapshot, *, spot_shocks: Any = DEFAULT_SPOT_SHOCKS,
                 vol_shocks: Any = DEFAULT_VOL_SHOCKS, policy: PricingPolicy = _DEFAULT_POLICY,
                 taylor_level: str = "B", horizon: float = 0.0, group_by: Any = None,
                 shock_source: str = "deterministic", allow_large_vol_shocks: bool = False,
                 chunk_elements: int = 2_000_000, seed: Any = DEFAULT_SEED,
                 tau_source: str = "auto") -> GridResult:
    """Revalue the spot x vol tensor grid of ``book`` at ``snapshot`` (cell (i, j) = spot shock i,
    vol shock j). spot_shocks: (n_s,) relative, or {underlying_id: (n_s,)}; vol_shocks: (n_v,)
    absolute decimals. Returns a GridResult with (n_s, n_v) cell arrays (see the module)."""
    h, chunk = _check_options(book, snapshot, policy, taylor_level, horizon, group_by, shock_source,
                              allow_large_vol_shocks, chunk_elements, tau_source)
    spot_field, ds_table, unds = _spot_shocks(spot_shocks, book)
    dv = _vol_shocks(vol_shocks, bool(allow_large_vol_shocks))
    n_s, n_v = ds_table.shape[0], dv.size
    s_idx = np.repeat(np.arange(n_s), n_v)
    dv_cells = np.tile(dv, n_s)
    run = _run(book, snapshot, ds_table=ds_table, s_idx=s_idx, dv=dv_cells, policy=policy,
               taylor_level=taylor_level, horizon=h, group_by=group_by, chunk_elements=chunk,
               seed=seed, tau_source=tau_source, grid_shape=(n_s, n_v))
    extra = {} if unds is None else {"spot_shock_underlyings": unds}
    return _build(GridResult, run, spot_field=spot_field, vol_field=dv, horizon=h,
                  taylor_level=taylor_level, shock_source=shock_source, cell_shape=(n_s, n_v),
                  extra_diag=extra)
