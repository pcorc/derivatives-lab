"""Exposure translation: delta notional, elasticity, option beta and beta-adjusted notional [X].

Purpose
    Translate option positions into the equity-equivalent views a fund desk reads: the delta
    notional (equivalent holding of the underlying, in currency), the elasticity Omega (the % move
    of the option per % move of the underlying), the option beta Omega * beta_u and the
    beta-adjusted notional (SPEC_black_scholes_1973 §3.6, v2 §3.6 / §7 #2; catalog BS.C13), plus
    the dollar gamma / vega / theta views of each position (BS.C16). The translation is a project
    extension [X] built on the paper's eq. (14) (delta) and eq. (15) (beta_option = Omega
    beta_underlying).

Kernels (pure array math on raw inputs; owner decision R1: all-0-d input gives Python scalars,
any input with ndim >= 1 gives arrays of the broadcast shape, shape (1,) stays (1,))
    delta_notional(delta, *, spot, quantity=1.0, multiplier=1.0)
        = n M delta S                                    (currency; the pricing measure of delta)
        It is ``dlab.greeks.units.delta_dollars`` (the one display table), extended to S = 0, where
        it is n M delta * 0 = 0 for a finite delta (no spot exposure is left). NaN propagates.
    elasticity(value, delta, *, spot, mask_rel=1e-12) -> (omega, masked)
        omega = S delta / V                              (dimensionless)
        masked = not (V > mask_rel S) or S == 0: V underflowed, non-positive (e.g. a numerical
        engine's -1e-17) or NaN, S NaN, or S = 0 (no relative spot move exists). Masked cells
        give omega = NaN and masked = True (ERRATA BS-17: on the paper's test lattice C
        underflows to exactly 0 and Omega would be 0/0). A NaN delta gives omega = NaN with
        masked = False: a missing Greek propagates, it is not a masked denominator.
    Equity rows (V = S, delta = 1) give omega = 1 exactly.

Units
    spot S: currency per unit of underlying; delta: raw dV/dS per unit of underlying
    (dimensionless); value V: currency per unit of underlying; quantity n: signed contracts or
    shares; multiplier M: units of underlying per contract; delta notional: currency
    (n M delta S); omega: dimensionless.

Book level (contract L9: every output is an (n,) array indexed by position, even for n = 1)
    translate_priced(book, prices, *, spot, conventions=ConventionSet()) -> Translation
        The primary, model-agnostic path: any engine's single-state ``BookPrices`` (value and
        Greeks of shape (n,), Greeks computed) plus the spot each row was priced at.
    translate(book, snapshot, *, policy=PricingPolicy(), conventions=ConventionSet(),
              seed=DEFAULT_SEED, tau_source="auto") -> Translation
        Snapshot convenience: ``snapshot_states`` + ``price_positions(greeks=True, order=1)``
        under ``policy`` (one vectorized bsm call for every European black_scholes row, calls and
        puts together), then ``translate_priced``. The seed is resolved once (L12). BS at the
        per-contract implied vol is a documented heuristic for the delta of a traded option.
    Per position i (N_i = n_i M_i; raw Greeks per unit of underlying; S_i the row's spot):
        delta_notional          = n M delta S                  currency; pricing measure
        omega, omega_masked     = elasticity(V, delta, spot=S) dimensionless; pricing measure
        beta_opt                = omega beta_u                 dimensionless; P (beta_measure)
        beta_adjusted_notional  = n M delta S beta_u           currency; P (beta_measure),
                                  computed directly (not omega V), so it is NaN only where beta_u
                                  (or delta) is missing, and finite where omega is masked
        gamma_pnl_1pct          = N 1/2 gamma (0.01 S)^2       currency  (units.gamma_pnl_1pct)
        cash_gamma_1pct         = N gamma S^2 / 100            currency  (units.cash_gamma_1pct;
                                  = 200 x gamma_pnl_1pct, ERRATA MS-11 / GP-12)
        vega_per_vol_point      = to_display(...)["vega"]      currency per vol point
        theta_per_day           = to_display(...)["theta"]     currency per calendar day
        Equity rows use the identities V = S, delta = 1, gamma = vega = theta = 0 whatever the
        BookPrices holds, so omega = 1 exactly and delta_notional = E S (E = n M shares).
    Identity: N V beta_opt = N delta S beta_u = beta_adjusted_notional (unmasked rows).

Display conventions
    Every display number comes from ``dlab.greeks.units`` (the only scaling path). Both dollar
    gammas are always given, so ``conventions.gamma`` is irrelevant here; ``conventions`` sets the
    vol point and time basis of ``vega_per_vol_point`` / ``theta_per_day``. The field names follow
    the D5 defaults (per vol point, per calendar day); with ``ConventionSet(vol_point=1.0)`` or
    ``time_basis=252`` the values follow ``conventions`` and ``units`` states the unit actually
    used. futures_multiplier and rate_unit have no field here.

Totals (``Translation.totals(by=("underlying_id",))``; L10, L11, L13)
    Net = sum, gross = sum of |x| of the per-position values per group of ``by`` (any of the
    label columns position_id, underlying_id, fund_id, structure_id, measure, beta_measure,
    vega_kind, vol_basis; () = the whole book; groups sorted lexicographically). Every summed
    field is currency, so groups may span underlyings. The pricing-measure fields
    (``PRICING_TOTAL_FIELDS``) and the P field (``BETA_TOTAL_FIELDS``) come back in SEPARATE
    dicts ("pricing" and "beta"), never summed together; omega and beta_opt are ratios and are
    not totalled. A NaN contribution makes its group NaN, with ``n_missing`` (no nan-functions).
    ValueError when a group would sum vega_per_vol_point across differing option vol bases (L11,
    HP-28: add "vol_basis" to ``by`` to separate them; equity rows are exempt) or the beta field
    across differing P labels ("P" and "P-forecast:<m>" are different measures).

Missing values and edge rows (no silent value)
    * S = 0 (allowed by MarketSnapshot): the display fields (gamma_pnl_1pct, cash_gamma_1pct,
      vega_per_vol_point, theta_per_day) are NaN, because ``greeks.units`` requires S > 0, and
      the ids go to ``diagnostics["display_spot_zero"]``; delta_notional is 0 (finite delta) and
      omega is masked. A NaN spot makes the display fields NaN too. The vega / theta display
      factors do not involve S, so this mask is applied explicitly rather than left to
      ``to_display``.
    * NaN inputs (spot, value, a Greek) propagate; an engine failure (``BookPrices.flags
      ["engine_error"]``) gives NaN value and Greeks, hence NaN fields and a masked omega,
      counted in ``diagnostics["n_engine_error"]``.
    * A missing beta_u gives NaN beta fields, never 0 (``n_beta_missing``).
    * ``translate`` raises ValueError for an option row whose tau is the stored year fraction
      ("option.expiry") while the book's as_of differs from the snapshot's (a stale tau; the
      guard of ``pricing.snapshot_states``, shared with price_snapshot, exposure and the
      scenarios); rows with ``expiry_at`` are repriced at the snapshot instant and the mismatch
      is listed in ``diagnostics["as_of_mismatch"]``. An American row without an American
      engine raises (L8), and so does a policy by_* key that routes no option row of the book
      (review R3-EXP-01; ``PricingPolicy.restricted_to`` makes a superset policy explicit).
    * ``spot`` is one spot per underlying (review R3-EXP-07): a scalar is accepted only for a
      one-underlying book, and two different finite spots for rows of one underlying_id raise
      (``dlab.exposure.book.check_spot``).
    * Rows of one underlying may carry different betas (beta_u is per row, contract §1.6);
      ``diagnostics["beta_conflicts"]`` lists every such underlying with its distinct
      (beta_u, beta_source, beta_measure) (review R3-EXP-09), and ``totals`` refuses a beta sum
      across differing P labels.

Measures (§0.4; GP-27)
    Pricing-measure fields carry the per-position ``measure`` of the BookPrices (the pricer's Q
    label; "traded" for equity rows; P labels refused). The beta fields carry the BookRow P label
    in ``beta_measure`` ("" where beta_u is absent). ``units`` states the kind, unit and measure of
    every field.

Paper facts and their limits
    Omega > 1 for every call priced by the model (BS 1973; v2 §3.6) - true on the unmasked cells
    of the contract's property grid (min 1.4109). Puts have Omega < 0, and |Omega_put| > 1 does
    NOT hold in general: deep in-the-money puts reach |Omega| = 0.421. Nothing here asserts either;
    the tests do.

Sources: SPEC_black_scholes_1973 §3.4 (eq. 14 delta; eq. 15 beta), §3.6 (exposure translation),
    §6.4; SPEC_black_scholes_1973_v2 §3.6, §7 #2 (delta-adjusted notional = contracts x multiplier
    x delta x S); catalog BS.C13, BS.C16; Phase 3 interface contract §4, §0.2 (L8, L9, L10, L11,
    L12, L13), §0.4 (units, measures); ERRATA BS-08 (the gamma 1% convention lives in
    dlab.greeks.units), BS-17 (mask Omega where C underflows), GP-12 (cash-gamma wording), MS-11
    (cash gamma = 200 x gamma_pnl_1pct), HP-28 (no vega total across vol bases), GP-27 (equity
    and marks "traded"); Phase 3 review R3-EXP-01, -02, -05, -07, -09.

Limitations
    * The mask threshold mask_rel S is a numerical guard, not an economic one: Omega of a nearly
      worthless option is huge and fragile even above the threshold (Omega = 2.5e11 at V = 2e-12,
      S = 1, delta = .5).
    * delta_notional at S = 0 relies on delta being bounded (true for vanilla options and
      equity); it is n M delta S evaluated literally, so a NaN delta stays NaN.
    * Kernels are R1; book-level outputs (Translation) are always arrays (L9).
    * beta_u is a user input (L5): dlab never estimates it, and a beta-adjusted notional is only
      as good as that P-measure estimate; P and Q numbers are never summed together.
    * Omega and beta_opt use the option's model value V; for a stochastic engine V carries Monte
      Carlo noise (its SE is in the BookPrices, not propagated into omega).
    * ``translate_priced`` trusts ``spot`` to be the S the prices were computed at (it checks
      only that it is one spot per underlying); ``translate`` takes it from the snapshot.
    * ``totals`` refuses (rather than NaN-fills) a vega total across vol bases, so a mixed book
      needs "vol_basis" in ``by``; a netted-by-underlying gross is deferred (L13).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array
from .._util.rng import DEFAULT_SEED
from ..core.result import VEGA_KINDS, GreekVector, validate_measure
from ..core.snapshot import MarketSnapshot
from ..greeks import units as _units
from ..greeks.units import ConventionSet
from .book import Book, check_spot
from .pricing import (
    BookPrices,
    PricingPolicy,
    _check_policy_keys,
    _require_policy,
    price_positions,
    resolve_book_seed,
    snapshot_states,
    vol_basis_text,
)

__all__ = ["delta_notional", "elasticity", "Translation", "translate_priced", "translate",
           "PRICING_TOTAL_FIELDS", "BETA_TOTAL_FIELDS", "TOTALS_KEYS"]

#: pricing-measure fields summed by ``Translation.totals`` (currency; the "pricing" dict)
PRICING_TOTAL_FIELDS: tuple[str, ...] = ("delta_notional", "gamma_pnl_1pct", "cash_gamma_1pct",
                                         "vega_per_vol_point", "theta_per_day")
#: P-measure fields summed by ``Translation.totals`` (currency; the "beta" dict)
BETA_TOTAL_FIELDS: tuple[str, ...] = ("beta_adjusted_notional",)
#: columns ``Translation.totals`` may group by
TOTALS_KEYS: tuple[str, ...] = ("position_id", "underlying_id", "fund_id", "structure_id",
                                "measure", "beta_measure", "vega_kind", "vol_basis")

_STR_FIELDS = ("position_id", "underlying_id", "fund_id", "structure_id", "measure",
               "beta_measure", "vega_kind", "vol_basis")
_FLOAT_FIELDS = ("delta_notional", "omega", "beta_opt", "beta_adjusted_notional",
                 "gamma_pnl_1pct", "cash_gamma_1pct", "vega_per_vol_point", "theta_per_day")
_GREEKS_USED = ("delta", "gamma", "vega", "theta")
_DEFAULT_POLICY = PricingPolicy()
_DEFAULT_CONVENTIONS = ConventionSet()
_GAMMA_PNL_UNIT = _units.display_units(ConventionSet(gamma="pnl_1pct"))["gamma_pnl_1pct"]
_CASH_GAMMA_UNIT = _units.display_units(ConventionSet(gamma="cash_1pct"))["cash_gamma_1pct"]
_MAX_IDS = 100


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


# ----------------------------------------------------------------------------- validation

def _reject_bool(x: Any, name: str) -> None:
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got the boolean {x!r}")
    if isinstance(x, (list, tuple, np.ndarray)):
        try:
            kind = np.asarray(x).dtype.kind
        except (TypeError, ValueError):
            return                                   # as_float_array names the argument
        if kind == "b":
            raise ValueError(f"{name} must hold real numbers, got a boolean array")


def _finite_or_nan(x: Any, name: str) -> np.ndarray:
    """Real numbers, finite or NaN (NaN marks a missing value); +/-inf raises (D-inf)."""
    _reject_bool(x, name)
    a = as_float_array(x, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input; NaN marks a "
                         "missing value and propagates), got inf")
    return a


def _nonneg(x: Any, name: str) -> np.ndarray:
    a = _finite_or_nan(x, name)
    if (a < 0).any():
        raise ValueError(f"{name} must be >= 0 (NaN marks a missing value), got "
                         f"{a[a < 0].ravel()[0]!r}")
    return a


def _positive(x: Any, name: str) -> np.ndarray:
    a = _finite_or_nan(x, name)
    if (a <= 0).any():
        raise ValueError(f"{name} must be > 0 (NaN marks a missing value), got "
                         f"{a[a <= 0].ravel()[0]!r}")
    return a


def _shape(**arrays: np.ndarray) -> tuple[int, ...]:
    try:
        return np.broadcast_shapes(*(a.shape for a in arrays.values()))
    except ValueError:
        raise ValueError("inputs do not broadcast to a common shape: "
                         + ", ".join(f"{k} {a.shape}" for k, a in arrays.items())) from None


def _mask_rel(x: Any) -> float:
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError(f"mask_rel must be a finite real scalar >= 0, got {x!r}")
    v = float(as_float_array(x, "mask_rel"))
    if not np.isfinite(v) or v < 0.0:
        raise ValueError(f"mask_rel must be a finite real scalar >= 0, got {x!r}")
    return v


# ----------------------------------------------------------------------------- kernels

def delta_notional(delta: Any, *, spot: Any, quantity: Any = 1.0, multiplier: Any = 1.0) -> Any:
    """n M delta S: the equivalent holding of the underlying, in currency (R1).

    ``delta``: raw dV/dS per unit of underlying (finite or NaN); ``spot`` >= 0 (or NaN);
    ``quantity``: signed contracts / shares (finite or NaN); ``multiplier`` > 0 (or NaN). Equals
    ``dlab.greeks.units.delta_dollars`` wherever S > 0, and n M delta * 0 = 0 at S = 0. Invalid
    input (inf, negative spot, non-positive multiplier, booleans, None, strings, shapes that do
    not broadcast) raises ValueError naming the argument.
    """
    scalar = all_scalar(delta, spot, quantity, multiplier)
    d = _finite_or_nan(delta, "delta")
    S = _nonneg(spot, "spot")
    n = _finite_or_nan(quantity, "quantity")
    M = _positive(multiplier, "multiplier")
    shape = _shape(delta=d, spot=S, quantity=n, multiplier=M)
    at_zero = S == 0.0
    dd = np.asarray(_units.delta_dollars(d, spot=np.where(at_zero, 1.0, S), quantity=n,
                                         multiplier=M), dtype=np.float64)
    with np.errstate(invalid="ignore"):
        out = np.where(at_zero, d * (n * M * S), dd)
    out = np.broadcast_to(out, shape)
    return float(out) if scalar else np.array(out, dtype=np.float64)


def elasticity(value: Any, delta: Any, *, spot: Any, mask_rel: float = 1e-12) -> tuple:
    """(omega, masked): omega = S delta / V; masked where not (V > mask_rel S), V or S is NaN,
    or S = 0.

    ``value``: V per unit of underlying (finite or NaN; a non-positive V is masked, never
    raised, since numerical engines can return -1e-17); ``delta``: raw dV/dS (finite or NaN);
    ``spot`` >= 0 (or NaN); ``mask_rel`` >= 0 (scalar). Masked cells give omega = NaN and
    masked = True (ERRATA BS-17); a NaN delta gives NaN with masked = False. R1: Python
    (float, bool) for all-0-d input, else (float64 ndarray, bool ndarray) of the broadcast shape.
    """
    scalar = all_scalar(value, delta, spot)
    V = _finite_or_nan(value, "value")
    d = _finite_or_nan(delta, "delta")
    S = _nonneg(spot, "spot")
    rel = _mask_rel(mask_rel)
    shape = _shape(value=V, delta=d, spot=S)
    masked = ~(V > rel * S) | (S == 0.0)
    with np.errstate(invalid="ignore"):
        omega = np.where(masked, np.nan, S * d / np.where(masked, 1.0, V))
    omega = np.broadcast_to(omega, shape)
    masked = np.broadcast_to(masked, shape)
    if scalar:
        return float(omega), bool(masked)
    return np.array(omega, dtype=np.float64), np.array(masked, dtype=bool)


# ============================================================================= Translation

def _ro(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


def _str_array(x: Any, name: str) -> np.ndarray:
    a = x if isinstance(x, np.ndarray) else np.asarray(x, dtype=object)
    if a.ndim != 1:
        raise ValueError(f"Translation.{name} must be a 1-D array (one entry per position), got "
                         f"shape {a.shape}")
    if a.dtype.kind == "O":
        for e in a.tolist():
            if not isinstance(e, str):
                raise ValueError(f"Translation.{name} must hold strings, got {_short(e)}")
    elif a.dtype.kind != "U":
        raise ValueError(f"Translation.{name} must hold strings, got dtype {a.dtype}")
    return np.array(a, dtype=str) if a.size else np.array(a, dtype="<U1")


def _check_labels(measure: np.ndarray, beta_measure: np.ndarray) -> None:
    for lab in np.unique(measure).tolist():
        validate_measure(lab)
        if lab.startswith("P"):
            raise ValueError(f"measure {lab!r}: P labels never enter translate's pricing fields "
                             "(model values are Q-family, equity 'traded'; beta views carry "
                             "their own beta_measure)")
    for lab in np.unique(beta_measure).tolist():
        if lab == "":
            continue
        validate_measure(lab)
        if not lab.startswith("P"):
            raise ValueError(f"beta_measure {lab!r}: beta is a real-world quantity ('P' or "
                             "'P-forecast:<model>'; '' where beta_u is absent)")


@dataclass(frozen=True)
class Translation:
    """Per-position exposure translation of a book (all fields (n,) arrays; module docstring).

    ``units`` states the kind, unit and measure of every field; ``diagnostics`` holds n_masked,
    n_beta_missing, display_spot_zero, n_engine_error, n_dirac_cell, greeks_missing (and, from
    ``translate``, the seed, pricing diagnostics, BookPrices, tau sources and as_of checks).
    ``vega_kind`` and ``vol_basis`` (per position, "" for equity) come last.
    """

    position_id: np.ndarray
    underlying_id: np.ndarray
    fund_id: np.ndarray
    structure_id: np.ndarray
    delta_notional: np.ndarray
    omega: np.ndarray
    omega_masked: np.ndarray
    beta_opt: np.ndarray
    beta_adjusted_notional: np.ndarray
    gamma_pnl_1pct: np.ndarray
    cash_gamma_1pct: np.ndarray
    vega_per_vol_point: np.ndarray
    theta_per_day: np.ndarray
    measure: np.ndarray
    beta_measure: np.ndarray
    beta_source: np.ndarray
    units: Mapping[str, str]
    diagnostics: dict
    vega_kind: np.ndarray
    vol_basis: np.ndarray

    def __post_init__(self) -> None:
        n = None
        cols: dict[str, np.ndarray] = {}
        for name in _STR_FIELDS:
            cols[name] = _str_array(getattr(self, name), name)
        for name in _FLOAT_FIELDS:
            a = np.array(getattr(self, name), dtype=np.float64)
            if a.ndim != 1:
                raise ValueError(f"Translation.{name} must be a 1-D float array, got shape "
                                 f"{a.shape}")
            cols[name] = a
        m = np.asarray(self.omega_masked)
        if m.dtype != bool or m.ndim != 1:
            raise ValueError("Translation.omega_masked must be a 1-D bool array")
        cols["omega_masked"] = np.array(m, dtype=bool)
        src = np.asarray(self.beta_source, dtype=object)
        if src.ndim != 1:
            raise ValueError("Translation.beta_source must be a 1-D array (str or None)")
        for e in src.tolist():
            if e is not None and not isinstance(e, str):
                raise ValueError(f"Translation.beta_source must hold strings or None, got "
                                 f"{_short(e)}")
        out = np.empty(src.shape[0], dtype=object)
        out[:] = src.tolist()
        cols["beta_source"] = out
        for name, a in cols.items():
            if n is None:
                n = a.shape[0]
            elif a.shape != (n,):
                raise ValueError(f"Translation fields must share one length n; {name} has shape "
                                 f"{a.shape}, expected ({n},)")
        if not n:
            raise ValueError("a Translation needs n >= 1 positions")
        _check_labels(cols["measure"], cols["beta_measure"])
        if not isinstance(self.units, Mapping):
            raise ValueError("Translation.units must be a mapping field -> unit text")
        if not isinstance(self.diagnostics, dict):
            raise ValueError("Translation.diagnostics must be a dict")
        for name, a in cols.items():
            object.__setattr__(self, name, _ro(a))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))

    @property
    def n(self) -> int:
        """Number of positions."""
        return int(self.position_id.shape[0])

    # ------------------------------------------------------------------ totals
    def totals(self, by: Any = ("underlying_id",)) -> dict:
        """Net (sum) and gross (sum of |x|) per group of ``by`` (module docstring, "Totals").

        Returns a dict: ``by`` (tuple), ``labels`` (g, len(by)) object, ``n_positions`` (g,)
        int64, ``pricing`` {"net", "gross", "n_missing": {field: (g,)} for
        PRICING_TOTAL_FIELDS, "measures": (g,) tuples of the labels contributing}, ``beta``
        {"net", "gross", "n_missing": {"beta_adjusted_notional": (g,)}, "measure": (g,) str, ""
        where the group holds no beta}, ``units``. ValueError for an unknown key, a vega total
        across differing vol bases (L11) or a beta total across differing P labels.
        """
        keys = _check_by(by)
        n = self.n
        codes, labels = _group([getattr(self, k) for k in keys], n)
        G = labels.shape[0]
        _check_vol_bases(self, codes, G, keys, labels)
        beta_measure = _group_beta_measure(self, codes, G, keys, labels)
        n_pos = np.asarray(np.bincount(codes, minlength=G), dtype=np.int64)

        def sums(fields: tuple[str, ...]) -> tuple[dict, dict, dict]:
            net, gross, miss = {}, {}, {}
            for f in fields:
                w = getattr(self, f)
                net[f] = np.bincount(codes, weights=w, minlength=G)
                gross[f] = np.bincount(codes, weights=np.abs(w), minlength=G)
                miss[f] = np.asarray(np.bincount(codes[np.isnan(w)], minlength=G),
                                     dtype=np.int64)
            return net, gross, miss

        p_net, p_gross, p_miss = sums(PRICING_TOTAL_FIELDS)
        b_net, b_gross, b_miss = sums(BETA_TOTAL_FIELDS)
        units = {f"pricing:{f}": f"{self.units[f]}; net = sum, gross = sum of |.| per group"
                 for f in PRICING_TOTAL_FIELDS}
        units.update({f"beta:{f}": f"{self.units[f]}; net = sum, gross = sum of |.| per group"
                      for f in BETA_TOTAL_FIELDS})
        units.update({"labels": f"group key values {keys}, one row per group (sorted)",
                      "n_positions": "count of positions per group",
                      "n_missing": "count of rows whose contribution is NaN (L10)",
                      "pricing:measures": "tuple of the pricing-measure labels contributing",
                      "beta:measure": "the group's single P label ('' without beta)"})
        return {
            "by": keys, "labels": labels, "n_positions": n_pos,
            "pricing": {"net": p_net, "gross": p_gross, "n_missing": p_miss,
                        "measures": _group_sets(codes, G, self.measure)},
            "beta": {"net": b_net, "gross": b_gross, "n_missing": b_miss,
                     "measure": beta_measure},
            "units": units,
        }


def _check_by(by: Any) -> tuple[str, ...]:
    if isinstance(by, str):
        by = (by,)
    try:
        keys = tuple(by)
    except TypeError:
        raise ValueError(f"by must be a tuple of Translation label columns {TOTALS_KEYS}, got "
                         f"{_short(by)}") from None
    for k in keys:
        if not (isinstance(k, str) and k in TOTALS_KEYS):
            raise ValueError(f"by: unknown key {k!r}; totals group by the label columns "
                             f"{TOTALS_KEYS}")
    if len(set(keys)) != len(keys):
        raise ValueError(f"by: repeated key in {keys}")
    return keys


def _group(cols: list[np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    """(codes int64 (n,), labels object (g, k)): groups sorted lexicographically by the key
    values; per key c = unique(col, return_inverse), combined and re-densified key by key
    (code < n, so the mixed-radix product stays far below int64; contract §1.6)."""
    if not cols:
        return np.zeros(n, dtype=np.int64), np.empty((1, 0), dtype=object)
    code = None
    for col in cols:
        uniq, inv = np.unique(col, return_inverse=True)
        inv = np.asarray(inv, dtype=np.int64).ravel()
        if code is None:
            code = inv
        else:
            code = np.asarray(np.unique(code * uniq.size + inv, return_inverse=True)[1],
                              dtype=np.int64).ravel()
    _, first, inv = np.unique(code, return_index=True, return_inverse=True)
    code = np.asarray(inv, dtype=np.int64).ravel()
    labels = np.empty((first.size, len(cols)), dtype=object)
    for j, col in enumerate(cols):
        labels[:, j] = col[first].tolist()
    return code, labels


def _per_group_values(codes: np.ndarray, G: int, values: np.ndarray
                      ) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(group of each distinct (group, value) pair, value index, sorted distinct values)."""
    uniq, inv = np.unique(values, return_inverse=True)
    inv = np.asarray(inv, dtype=np.int64).ravel()
    L = max(int(uniq.size), 1)
    pairs = np.unique(codes * L + inv)
    return pairs // L, pairs % L, uniq.tolist()


def _group_sets(codes: np.ndarray, G: int, values: np.ndarray) -> np.ndarray:
    """(G,) object: the sorted tuple of distinct ``values`` per group."""
    out = np.empty(G, dtype=object)
    out[:] = [()] * G
    if codes.size == 0:
        return out
    g, v, vals = _per_group_values(codes, G, values)
    tab = np.empty(len(vals), dtype=object)
    tab[:] = [(x,) for x in vals]
    cnt = np.bincount(g, minlength=G)
    one = cnt[g] == 1
    out[g[one]] = tab[v[one]]
    if (~one).any():
        gm, vm = g[~one], v[~one]
        starts = np.flatnonzero(np.r_[True, gm[1:] != gm[:-1]])
        for s, e in zip(starts.tolist(), np.r_[starts[1:], gm.size].tolist()):
            out[int(gm[s])] = tuple(vals[j] for j in vm[s:e].tolist())
    return out


def _first_group(mask: np.ndarray, labels: np.ndarray, keys: tuple[str, ...]) -> str:
    i = int(np.flatnonzero(mask)[0])
    return f"{dict(zip(keys, labels[i].tolist()))}" if keys else "the whole book"


def _check_vol_bases(tr: Translation, codes: np.ndarray, G: int, keys: tuple[str, ...],
                     labels: np.ndarray) -> None:
    """L11: no vega_per_vol_point total across differing option vol bases (equity exempt)."""
    opt = tr.vol_basis != ""
    if not opt.any():
        return
    g, _, bases = _per_group_values(codes[opt], G, tr.vol_basis[opt])
    if len(bases) < 2:
        return
    cnt = np.bincount(g, minlength=G)
    mixing = cnt > 1
    if mixing.any():
        vb, vk = tr.vol_basis[opt], tr.vega_kind[opt]
        desc = ", ".join(f"{b} (vega_kind {vk[vb == b][0]}) x{int((vb == b).sum())}"
                         for b in bases)
        raise ValueError(
            f"totals would sum vega_per_vol_point across differing vol bases in "
            f"{int(mixing.sum())} group(s) of by={keys} (first: "
            f"{_first_group(mixing, labels, keys)}): {desc}. A BS-IV vega, a Merton "
            "diffusion-sigma vega and a Heston sqrt(v0) vega are different sensitivities "
            "(contract L11, ERRATA HP-28); add 'vol_basis' to `by` to total them separately")


def _group_beta_measure(tr: Translation, codes: np.ndarray, G: int, keys: tuple[str, ...],
                        labels: np.ndarray) -> np.ndarray:
    """(G,) str: the single P label of each group's beta rows ('' when none); mixed -> raise."""
    has = tr.beta_measure != ""
    out = np.full(G, "", dtype=object)
    if has.any():
        g, v, labs = _per_group_values(codes[has], G, tr.beta_measure[has])
        cnt = np.bincount(g, minlength=G)
        mixing = cnt > 1
        if mixing.any():
            raise ValueError(
                f"totals would sum beta_adjusted_notional across differing P labels {labs} in "
                f"{int(mixing.sum())} group(s) of by={keys} (first: "
                f"{_first_group(mixing, labels, keys)}); P and P-forecast betas are different "
                "measures and are never summed together: add 'beta_measure' to `by`")
        out[g] = np.asarray(labs, dtype=object)[v]
    return out.astype(str)


# ============================================================================= book level

def _require_conventions(conventions: Any) -> ConventionSet:
    if not isinstance(conventions, ConventionSet):
        raise ValueError(f"conventions must be a dlab.greeks.units.ConventionSet, got "
                         f"{type(conventions).__name__}")
    return conventions


def _row_labels(x: Any, name: str, n: int) -> np.ndarray:
    a = np.asarray(x)
    if a.shape != (n,):
        raise ValueError(f"prices.{name} must be an (n,) = ({n},) array of str, got shape "
                         f"{a.shape}")
    if a.dtype.kind == "O":
        for e in a.tolist():
            if not isinstance(e, str):
                raise ValueError(f"prices.{name} must hold strings, got {_short(e)}")
    elif a.dtype.kind != "U":
        raise ValueError(f"prices.{name} must hold strings, got dtype {a.dtype}")
    return np.array(a, dtype=str)


def _ids(book: Book, mask: np.ndarray) -> list[str]:
    return book.position_id[mask].tolist()[:_MAX_IDS]


def _beta_conflicts(book: Book) -> tuple[dict[str, list[tuple[float, str | None, str]]], int]:
    """({underlying_id: sorted distinct (beta_u, beta_source, beta_measure)}, count) for the
    underlyings whose rows carry more than one finite beta specification (review R3-EXP-09).
    beta_u is validated per row (contract §1.6), so this is reported, not refused; rows without
    beta are left out (their beta fields are NaN, L10). At most ``_MAX_IDS`` underlyings and 10
    specifications each are listed; the count covers all."""
    has = ~np.isnan(book.beta_u)
    if not has.any():
        return {}, 0
    rows = np.flatnonzero(has)
    src = np.array(["" if v is None else v for v in book.beta_source[rows].tolist()], dtype=str)
    keys = [book.underlying_id[rows], book.beta_u[rows], src, book.beta_measure[rows]]
    codes = [np.asarray(np.unique(k, return_inverse=True)[1], dtype=np.int64).ravel()
             for k in keys]
    order = np.lexsort(tuple(reversed(codes)))
    u = codes[0][order]
    new = np.ones(order.size, dtype=bool)                 # first row of each distinct spec
    if order.size > 1:
        same = np.ones(order.size - 1, dtype=bool)
        for c in codes:
            cs = c[order]
            same &= cs[1:] == cs[:-1]
        new[1:] = ~same
    n_specs = np.bincount(u[new], minlength=int(u.max()) + 1)
    bad_u = np.flatnonzero(n_specs > 1)
    out: dict[str, list[tuple[float, str | None, str]]] = {}
    for g in bad_u[:_MAX_IDS].tolist():
        first = order[new & (u == g)][:10]
        specs = [(float(book.beta_u[rows[i]]), book.beta_source[rows[i]],
                  str(book.beta_measure[rows[i]])) for i in first.tolist()]
        out[str(book.underlying_id[rows[first[0]]])] = specs
    return out, int(bad_u.size)


def _units_map(conventions: ConventionSet, pairs: list[tuple[str, str]]) -> Mapping[str, str]:
    """Unit texts; ``pairs`` are the sorted (vol_basis, vega_kind) pairs of the option rows."""
    kinds = sorted({k for _, k in pairs}) or ["sigma"]
    disp = {k: _units.display_units(conventions, k) for k in kinds}
    if not pairs:
        vega = disp["sigma"]["vega"]
    elif len(pairs) == 1:
        b, k = pairs[0]
        vega = f"{disp[k]['vega']} [vol_basis {b!r}: {vol_basis_text(b)}]"
    else:
        vega = "per position (vol_basis/vega_kind): " + "; ".join(
            f"[{b}/{k}] {disp[k]['vega']} ({vol_basis_text(b)})" for b, k in pairs)
    theta = disp[kinds[0]]["theta"]
    pm = "pricing measure (per-position `measure`: the pricer's Q label, 'traded' for equity)"
    p = "P measure (per-position `beta_measure`: 'P' or 'P-forecast:<model>'; '' without beta)"
    u = {
        "position_id": "position id (Book column)",
        "underlying_id": "underlying id (Book column)",
        "fund_id": "fund id (Book column; '<no fund>' when absent)",
        "structure_id": "structure id (Book column; '<unstructured>' when absent)",
        "delta_notional": "currency: n*M*delta*S, the equivalent holding of the underlying "
                          f"(0 at S = 0); {pm}",
        "omega": f"dimensionless: elasticity S*delta/V (NaN where masked; equity 1); {pm}",
        "omega_masked": "bool: True where V <= 1e-12*S, V or S is NaN, or S = 0 (ERRATA BS-17)",
        "beta_opt": "dimensionless: option beta omega*beta_u (BS 1973 eq. 15; NaN where beta_u "
                    f"is missing or omega masked); {p}",
        "beta_adjusted_notional": "currency: n*M*delta*S*beta_u computed directly (NaN only "
                                  f"where beta_u or delta is missing); {p}",
        "gamma_pnl_1pct": f"{_GAMMA_PNL_UNIT} (NaN at S = 0); {pm}",
        "cash_gamma_1pct": f"{_CASH_GAMMA_UNIT} (= 200 x gamma_pnl_1pct, ERRATA MS-11; NaN at "
                           f"S = 0); {pm}",
        "vega_per_vol_point": f"{vega} (field name per the D5 default conventions; NaN at "
                              f"S = 0); {pm}",
        "theta_per_day": f"{theta} (field name per the D5 default conventions; NaN at S = 0); "
                         f"{pm}",
        "measure": "pricing measure label per position (validated; never P)",
        "beta_measure": "P label of beta_u per position ('' where beta_u is absent)",
        "beta_source": "provenance text of beta_u (None where absent)",
        "vega_kind": "what the row's vega differentiates ('sigma', 'sqrt_v0', ...; '' equity)",
        "vol_basis": "the row's vol state ('bs_iv', 'model:merton:sigma', "
                     "'model:heston:sqrt_v0', a callable's basis; '' equity; contract L11)",
    }
    return MappingProxyType(u)


def _translate(book: Book, prices: BookPrices, S: np.ndarray, conventions: ConventionSet,
               extra: dict | None) -> Translation:
    n = book.n
    value = np.asarray(prices.value, dtype=np.float64)
    if value.ndim != 1:
        raise ValueError(f"translate_priced takes one market state: BookPrices whose value has "
                         f"shape (n,); got shape {value.shape} (cell axes {value.shape[:-1]}). "
                         "Translate each cell separately")
    if value.shape != (n,):
        raise ValueError(f"prices cover {value.shape[0]} positions but the book has n = {n} "
                         "positions")
    g = prices.greeks
    if g is None:
        raise ValueError("translate_priced needs Greeks: price the book with greeks=True "
                         "(BookPrices.greeks is None)")
    opt = book.is_option
    eq = ~opt
    meas = _row_labels(prices.measure, "measure", n)
    bad = eq & (meas != "traded")
    if bad.any():
        raise ValueError(f"equity rows carry the measure 'traded' (GP-27); got "
                         f"{str(meas[bad][0])!r} at position_id {str(book.position_id[bad][0])!r}")
    vk = np.where(opt, _row_labels(prices.vega_kind, "vega_kind", n), "")
    vb = np.where(opt, _row_labels(prices.vol_basis, "vol_basis", n), "")
    for k in np.unique(vk[opt]).tolist():
        if k not in VEGA_KINDS:
            raise ValueError(f"prices.vega_kind must be one of {VEGA_KINDS} on option rows, "
                             f"got {k!r}")
    for b in np.unique(vb[opt]).tolist():
        if not b or any(c.isspace() for c in b):
            raise ValueError(f"prices.vol_basis must be a non-empty string without whitespace "
                             f"on option rows, got {b!r}")
    _check_labels(meas, np.array([""]))
    # ---- raw Greeks (equity identities whatever the prices hold)
    gm = prices.greeks_missing or {}
    greeks: dict[str, np.ndarray] = {}
    missing: dict[str, list[str]] = {}
    for f in _GREEKS_USED:
        v = getattr(g, f)
        if v is None:
            a = np.full(n, np.nan)
            miss = opt.copy()
        else:
            a = as_float_array(v, f"prices.greeks.{f}")
            if a.shape != (n,):
                raise ValueError(f"prices.greeks.{f} must have shape ({n},), got {a.shape}")
            mm = gm.get(f)
            miss = opt & (np.zeros(n, dtype=bool) if mm is None else np.asarray(mm, dtype=bool))
        greeks[f] = np.where(eq, 1.0 if f == "delta" else 0.0, a)
        if miss.any():
            missing[f] = _ids(book, miss)
    V = np.where(eq, S, value)
    # ---- kernels
    q, M = book.quantity, book.multiplier
    dn = delta_notional(greeks["delta"], spot=S, quantity=q, multiplier=M)
    omega, masked = elasticity(V, greeks["delta"], spot=S)
    beta = book.beta_u
    beta_opt = omega * beta
    beta_adj = dn * beta
    # ---- display views through dlab.greeks.units (S > 0 required there; S = 0 -> NaN, listed)
    #      (vega / theta display factors do not involve S, so the S = 0 / NaN-spot rows are
    #      masked explicitly: a display view of a row without a valid spot is missing)
    with np.errstate(invalid="ignore"):
        zero = S == 0.0
        no_spot = ~(S > 0.0)
    disp_S = np.where(no_spot, np.nan, S)
    gp = _units.gamma_pnl_1pct(greeks["gamma"], spot=disp_S, quantity=q, multiplier=M)
    cg = _units.cash_gamma_1pct(greeks["gamma"], spot=disp_S, quantity=q, multiplier=M)
    dg = _units.to_display(GreekVector(vega=greeks["vega"], theta=greeks["theta"]),
                           spot=disp_S, quantity=q, multiplier=M, conventions=conventions)
    vega_vp = np.where(no_spot, np.nan, dg["vega"])
    theta_day = np.where(no_spot, np.nan, dg["theta"])
    flags = prices.flags or {}

    def count(key: str) -> int:
        a = flags.get(key)
        return 0 if a is None else int(np.count_nonzero(np.asarray(a, dtype=bool)))

    diagnostics: dict[str, Any] = {
        "n_masked": int(np.count_nonzero(masked)),
        "masked": _ids(book, masked),
        "n_beta_missing": int(np.count_nonzero(np.isnan(beta))),
        "display_spot_zero": book.position_id[zero].tolist(),
        "n_engine_error": count("engine_error"),
        "n_dirac_cell": count("dirac_cell"),
        "greeks_missing": missing,
        "conventions": conventions,
        "model_id": np.array(prices.model_id, dtype=str),
    }
    diagnostics["beta_conflicts"], diagnostics["n_beta_conflicts"] = _beta_conflicts(book)
    if extra:
        diagnostics.update(extra)
    return Translation(
        position_id=book.position_id, underlying_id=book.underlying_id, fund_id=book.fund_id,
        structure_id=book.structure_id, delta_notional=dn, omega=omega, omega_masked=masked,
        beta_opt=beta_opt, beta_adjusted_notional=beta_adj, gamma_pnl_1pct=gp,
        cash_gamma_1pct=cg, vega_per_vol_point=vega_vp, theta_per_day=theta_day,
        measure=meas, beta_measure=book.beta_measure, beta_source=book.beta_source,
        units=_units_map(conventions, sorted(set(zip(vb[opt].tolist(), vk[opt].tolist())))),
        diagnostics=diagnostics,
        vega_kind=vk, vol_basis=vb)


def translate_priced(book: Book, prices: BookPrices, *, spot: Any,
                     conventions: ConventionSet = _DEFAULT_CONVENTIONS) -> Translation:
    """Translation of ``book`` from any engine's single-state ``BookPrices`` (module docstring).

    ``prices``: value and Greeks of shape (n,) (``price_positions(..., greeks=True)`` at one
    state), per-position measure / vega_kind / vol_basis labels. ``spot``: scalar or (n,), the S
    each row was priced at (>= 0; NaN marks a missing value). ``conventions`` sets the display
    units of vega_per_vol_point and theta_per_day. Invalid input raises ValueError.
    """
    if not isinstance(book, Book):
        raise ValueError(f"expected a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(prices, BookPrices):
        raise ValueError(f"prices must be a dlab.exposure.pricing.BookPrices, got "
                         f"{type(prices).__name__}")
    c = _require_conventions(conventions)
    S = check_spot(book, spot)
    return _translate(book, prices, S, c, None)


def translate(book: Book, snapshot: MarketSnapshot, *,
              policy: PricingPolicy = _DEFAULT_POLICY,
              conventions: ConventionSet = _DEFAULT_CONVENTIONS, seed: Any = DEFAULT_SEED,
              tau_source: str = "auto") -> Translation:
    """Price ``book`` at ``snapshot`` under ``policy`` (first-order Greeks) and translate it.

    The seed is resolved once (L12; ``diagnostics["seed"]`` replays the call). An option row
    whose tau is its stored year fraction while ``book.as_of`` differs from ``snapshot.as_of``
    raises (stale tau); ``diagnostics["as_of_mismatch"]`` lists every row whose as_of differs.
    ``diagnostics`` adds the pricing diagnostics (``"pricing"``), the BookPrices
    (``"prices"``), ``tau_source`` (n,), ``as_of`` and ``snapshot_source``.
    """
    if not isinstance(book, Book):
        raise ValueError(f"expected a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(snapshot, MarketSnapshot):
        raise ValueError(f"snapshot must be a dlab.core.MarketSnapshot, got "
                         f"{type(snapshot).__name__}")
    c = _require_conventions(conventions)
    _require_policy(policy)
    _check_policy_keys(policy, book)
    base, info = resolve_book_seed(seed)
    st = snapshot_states(book, snapshot, policy=policy, tau_source=tau_source)  # stale tau raises
    bp = price_positions(book, S=st["S"], tau=st["tau"], r=st["r"], sigma=st["sigma"],
                         q=st["q"], policy=policy, greeks=True, order=1, seed=base)
    pdiag = dict(bp.diagnostics)
    pdiag.update(info)
    extra = {"seed": base, **info, "crn": True, "position_seeds": pdiag["position_seeds"],
             "engine_errors": pdiag["engine_errors"], "pricing": pdiag, "prices": bp,
             "tau_source": st["tau_source"], "as_of": snapshot.as_of,
             "snapshot_source": snapshot.source,
             "as_of_mismatch": st["diagnostics"]["as_of_mismatch"],
             "policy_unmatched_keys": st["diagnostics"]["policy_unmatched_keys"]}
    return _translate(book, bp, st["S"], c, extra)
