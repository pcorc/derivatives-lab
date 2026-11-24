"""Book aggregation: net and gross sums of N x Greek per position, underlying, structure and fund.

Purpose
    Roll per-position raw Greeks (from ANY engine) up a reporting hierarchy (contract L3:
    position -> underlying -> structure -> fund; any tuple of Book columns is a level) and show
    the same sums in display units through ``dlab.greeks.units``. ``aggregate`` is the primary,
    engine-agnostic path (Greeks in, tables out); ``exposure`` prices a book at one
    ``MarketSnapshot`` through ``dlab.exposure.pricing`` and aggregates the result.

Equations (N_i = n_i M_i signed units of the underlying; g_i,f raw Greek per unit of underlying)
    c_i,f   = N_i g_i,f                                   per-position contribution
    net_g,f = sum_{i in g} c_i,f;   gross_g,f = sum_{i in g} |c_i,f|   (L13: position-level gross)
    Delta_u = E_u + sum_{i in u} N_i Delta_i, and likewise for every field (equity rows: delta 1,
    every other field 0, whatever the input GreekVector holds; their E_u enters through N).
    Display values: ``units.to_display(greeks, spot=S_i, quantity=n_i, multiplier=M_i,
    conventions)`` per position (vectorized), then the same net / gross sums.
    Sums use ``np.bincount(codes, weights)``: a NaN contribution makes its group NaN (L10; no
    nan-functions anywhere).

Cross-underlying rule
    Raw fields measured in units of the underlying (delta, gamma, vanna, charm, speed, zomma,
    color) and non-currency display keys (delta_units, gamma_units, vanna, charm, speed, zomma,
    color and the futures keys) only add within ONE underlying: in a group holding several
    underlying_ids (``raw_applicable`` False) they are NaN and recorded in
    ``diagnostics["not_applicable"]``. ``CROSS_UNDERLYING_RAW`` fields (vega, theta, rho, rho_b,
    epsilon, volga, veta, ultima: currency per unit of a non-spot factor) and the currency
    display keys ``CROSS_UNDERLYING_KEYS`` are summed for every group: a parallel vol / time /
    rate / dividend shift across underlyings.

Vol basis (L11; ERRATA HP-28)
    Every option row has a vega_kind and a vol_basis ("bs_iv", "model:merton:sigma",
    "model:heston:sqrt_v0" or a callable's declared basis). A group whose option rows carry
    more than one (vol_basis, vega_kind) pair would sum incompatible sigma-derivatives (vega,
    vanna, volga, veta, zomma, ultima): with ``on_mixed_vol="raise"`` (default) the whole call
    raises, naming the bases, kinds and counts; with ``"nan"`` those fields (and their display
    keys) are NaN in each mixing group and listed in ``diagnostics["not_applicable"]``. Equity
    rows are exempt. A built-in basis must agree with its vega_kind (else ValueError). The unit
    texts of the sigma-derivatives name every (vol_basis, vega_kind) present and what each
    differentiates (``pricing.vol_basis_text``; review R3-EXP-05). ``exposure`` runs this check
    from the policy's resolved specs before any pricing (review R3-EXP-06).

Missing values (L10)
    A NaN contribution makes that field NaN (net and gross) in every group containing the row;
    ``n_missing[field]`` counts such rows (display keys under ``"display:<key>"``). A Greek field
    that is None in the input GreekVector (the option rows did not compute it) is NaN on the
    option rows and the identity on equity rows: missing in every group holding an option row,
    exact in equity-only groups, never a partial sum (review R3-EXP-03; such fields are listed
    in ``diagnostics["not_computed"]``). It stays None only when no row computed it, i.e. the
    book has no equity row; its ``n_missing`` then counts the option rows of each group.
    A row with spot 0 or a NaN spot aggregates its raw fields normally, but every one of its
    display values is NaN (``units`` requires S > 0; review R3-EXP-04), counted in n_missing and
    listed in ``diagnostics["display_spot_zero"]`` / ``["display_spot_missing"]``. ``spot`` is
    one spot per underlying (``book.check_spot``; review R3-EXP-07): a scalar only for a
    one-underlying book, and no two finite spots for rows of one underlying_id.

Measures (§0.4; GP-27)
    Each group records the union of its rows' labels (``GroupTable.measures``): the pricer's Q
    label for option rows, "traded" for equity rows. P labels never enter (beta lives in
    translate). There is no cash row (cash carries no exposure; financing is an attribution
    line).

Units
    raw_net / raw_gross[f]: N x raw Greek f (``dlab.core.result.GREEK_UNITS`` times underlying
    units, i.e. currency per unit of the factor for the CROSS_UNDERLYING_RAW fields);
    display_net / display_gross[k]: the ``units.display_units(conventions)`` text of key k.

Sources: Phase 3 interface contract §0.2 (L3, L9, L10, L11, L13), §0.4, §2;
    SPEC_GREEK_PNL_ATTRIBUTION §3.9 (aggregation, vega by expiry), §3.10 (dollar Greeks), §6 A3;
    SPEC_black_scholes_1973 §3.6 / §6.4 (book aggregation, net / gross); SPEC_DERIVATIVES_LAB
    §3.12 / §6.12 (exposure engine); specs/COMPONENT_CATALOG.md GP.C06, BS.C14, MS.C34; ERRATA
    BS-08, MS-11 (gamma_pnl_1pct default; cash gamma = 200 x it), GP-12 (cash gamma label),
    DO-22, HP-28 (sqrt(v0) vega is not a BS vega), GP-27 (labels); Phase 3 review R3-EXP-01,
    -03, -04, -05, -06, -07.

Limitations
    * Gross is the position-level sum of |c| (L13); a netted-by-underlying gross is deferred.
    * Vega by expiry is the generic group key ("underlying_id", "expiry_at"); dedicated bucket
      edges are deferred (contract §13).
    * ``hedge_flow`` is first order in each move (``units.hedge_flow``) and needs a level keyed
      exactly by ("underlying_id",).
    * Display values follow the input ConventionSet only; the raw tables are the persisted truth.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from .._util.rng import DEFAULT_SEED
from ..core.result import GREEK_FIELDS, GREEK_UNITS, VEGA_KINDS, GreekVector, validate_measure
from ..core.snapshot import MarketSnapshot
from ..greeks import units as _units
from ..greeks.units import ConventionSet, HedgeFlow
from .book import COLUMNS, Book, check_spot
from .pricing import (
    VOL_BASIS_VEGA_KIND,
    PricingPolicy,
    _check_order,
    _check_policy_keys,
    _require_policy,
    price_positions,
    resolve_book_seed,
    snapshot_states,
    vol_basis_text,
)

__all__ = [
    "DEFAULT_LEVELS", "CROSS_UNDERLYING_KEYS", "CROSS_UNDERLYING_RAW", "RAW_FIELDS",
    "SIGMA_FIELDS", "ON_MIXED_VOL", "GroupTable", "Exposure", "aggregate", "exposure",
]

#: the default reporting levels (contract §2; L3)
DEFAULT_LEVELS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "position": ("position_id",), "underlying": ("underlying_id",),
    "fund_underlying": ("fund_id", "underlying_id"), "structure": ("fund_id", "structure_id"),
    "fund": ("fund_id",), "book": (),
})
#: currency-denominated display keys, summed for every group (only the active gamma key appears)
CROSS_UNDERLYING_KEYS: tuple[str, ...] = (
    "delta_dollars", "gamma_pnl_1pct", "cash_gamma_1pct", "vega", "theta", "rho", "rho_b",
    "epsilon", "volga", "veta", "ultima")
#: raw fields whose N x g is currency per unit of a non-spot factor, summed for every group
CROSS_UNDERLYING_RAW: tuple[str, ...] = (
    "vega", "theta", "rho", "rho_b", "epsilon", "volga", "veta", "ultima")
#: every raw field aggregated (GreekVector fields + extras["rho_b"])
RAW_FIELDS: tuple[str, ...] = GREEK_FIELDS + ("rho_b",)
#: sigma-derivatives (L11): never summed across differing vol bases
SIGMA_FIELDS: tuple[str, ...] = ("vega", "vanna", "volga", "veta", "zomma", "ultima")
#: accepted values of on_mixed_vol
ON_MIXED_VOL: tuple[str, ...] = ("raise", "nan")

_DISPLAY_SIGMA = tuple(k for k, src in _units.DISPLAY_SOURCES.items() if src in SIGMA_FIELDS)
_EMPTY_TUPLE = np.empty(1, dtype=object)
_EMPTY_TUPLE[0] = ()


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


# ============================================================================ results

@dataclass(frozen=True)
class GroupTable:
    """One level of an Exposure: per-group net / gross sums (arrays indexed by group)."""

    level: str
    keys: tuple[str, ...]
    labels: np.ndarray                                  # (g, len(keys)) object
    n_positions: np.ndarray                             # (g,) int64
    raw_applicable: np.ndarray                          # (g,) bool: exactly one underlying_id
    raw_net: Mapping[str, np.ndarray | None]
    raw_gross: Mapping[str, np.ndarray | None]
    display_net: Mapping[str, np.ndarray | None]
    display_gross: Mapping[str, np.ndarray | None]
    n_missing: Mapping[str, np.ndarray]                 # raw field / "display:<key>" -> (g,)
    measures: np.ndarray                                # (g,) object: tuple of labels
    vol_bases: np.ndarray                               # (g,) object: tuple of option bases
    units: Mapping[str, str]


@dataclass(frozen=True)
class Exposure:
    """Aggregated exposure of a book: one GroupTable per level (see the module docstring)."""

    as_of: Any
    conventions: ConventionSet
    vega_kinds: tuple[str, ...]
    vol_bases: tuple[str, ...]
    measures: tuple[str, ...]
    tables: Mapping[str, GroupTable]
    units: Mapping[str, str]
    diagnostics: dict

    def table(self, level: str) -> GroupTable:
        """The GroupTable of ``level`` (ValueError for an unknown level)."""
        t = self.tables.get(level) if isinstance(level, str) else None
        if t is None:
            raise ValueError(f"unknown level {level!r}; this Exposure has {tuple(self.tables)}")
        return t

    def hedge_flow(self, *, d_spot: Any = None, d_vol_points: Any = None,
                   d_periods: Any = None) -> dict[str, HedgeFlow]:
        """Delta-restoring trade per underlying_id after the given moves (+ = buy):
        ``units.hedge_flow`` on each underlying's summed raw gamma / vanna / charm (quantity =
        multiplier = 1). Each move is a scalar (same for every underlying) or a mapping
        underlying_id -> move; d_spot is in price units of that underlying."""
        t = next((tb for tb in self.tables.values() if tb.keys == ("underlying_id",)), None)
        if t is None:
            raise ValueError("hedge_flow needs a level keyed exactly by ('underlying_id',) "
                             "(DEFAULT_LEVELS has 'underlying')")
        basis_kind = self.diagnostics.get("vega_kind_of_basis", {})
        not_computed = set(self.diagnostics.get("not_computed", ()))
        out: dict[str, HedgeFlow] = {}
        for i, u in enumerate(t.labels[:, 0].tolist()):
            def mv(x: Any, name: str) -> Any:
                if x is None or not isinstance(x, Mapping):
                    return x
                if u not in x:
                    raise ValueError(f"hedge_flow: {name} has no entry for underlying {u!r}")
                return x[u]

            def g(f: str) -> Any:
                arr = t.raw_net[f]
                if arr is None or (f in not_computed and t.n_missing[f][i] > 0):
                    return None                      # not computed: units.hedge_flow names it
                return float(arr[i])

            kinds = {basis_kind.get(b, "sigma") for b in t.vol_bases[i]}
            vk = kinds.pop() if len(kinds) == 1 else "sigma"
            gv = GreekVector(gamma=g("gamma"), vanna=g("vanna"), charm=g("charm"), vega_kind=vk)
            out[u] = _units.hedge_flow(gv, quantity=1.0, multiplier=1.0,
                                       d_spot=mv(d_spot, "d_spot"),
                                       d_vol_points=mv(d_vol_points, "d_vol_points"),
                                       d_periods=mv(d_periods, "d_periods"),
                                       conventions=self.conventions)
        return out


# ============================================================================ input checks

def _check_levels(levels: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(levels, Mapping) or not levels:
        raise ValueError(f"levels must be a non-empty mapping level name -> tuple of Book "
                         f"columns, got {_short(levels)}")
    out = {}
    for name, keys in levels.items():
        if not (isinstance(name, str) and name.strip()):
            raise ValueError(f"levels: level names must be non-empty strings, got {_short(name)}")
        if isinstance(keys, str):
            keys = (keys,)
        try:
            keys = tuple(keys)
        except TypeError:
            raise ValueError(f"levels[{name!r}] must be a tuple of Book columns") from None
        for k in keys:
            if not (isinstance(k, str) and k in COLUMNS):
                raise ValueError(f"levels[{name!r}]: unknown group key {k!r}; keys must be Book "
                                 f"columns {COLUMNS}")
        out[name] = keys
    return out


def _labels(x: Any, name: str, n: int) -> np.ndarray:
    """A str (broadcast) or an (n,) array-like of str -> a unicode array (n,)."""
    if isinstance(x, str):
        return np.full(n, x)
    a = x if isinstance(x, np.ndarray) else np.asarray(x, dtype=object)
    if a.shape != (n,):
        raise ValueError(f"{name} must be a str or an (n,) = ({n},) array of str, got shape "
                         f"{a.shape}")
    if a.dtype.kind == "U":
        return a
    if a.dtype.kind != "O":
        raise ValueError(f"{name} must hold strings, got dtype {a.dtype}")
    for e in a.tolist():
        if not isinstance(e, str):
            raise ValueError(f"{name} must hold strings, got {_short(e)}")
    return a.astype(str)


def _distinct(a: np.ndarray) -> list[str]:
    return np.unique(a).tolist() if a.size else []


def _row_measures(measure: Any, n: int, opt: np.ndarray, book: Book) -> np.ndarray:
    if isinstance(measure, str):
        m = np.where(opt, measure, "traded")
    else:
        m = _labels(measure, "measure", n)
        bad = ~opt & (m != "traded")
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(f"equity rows carry the measure 'traded' (GP-27); got "
                             f"{str(m[i])!r} at position_id {str(book.position_id[i])!r}")
    for lab in _distinct(m[opt]):
        validate_measure(lab)
        if lab.startswith("P"):
            raise ValueError(f"measure {lab!r}: P labels never enter exposure aggregation "
                             "(model values are Q; beta views live in translate)")
    return m


def _row_kinds(vega_kind: Any, greeks: GreekVector, n: int, opt: np.ndarray) -> np.ndarray:
    if vega_kind is None:
        vk = np.full(n, greeks.vega_kind)
    elif isinstance(vega_kind, str):
        if vega_kind != greeks.vega_kind:
            raise ValueError(f"vega_kind {vega_kind!r} differs from greeks.vega_kind "
                             f"{greeks.vega_kind!r} (pass an (n,) array for mixed kinds)")
        vk = np.full(n, vega_kind)
    else:
        vk = _labels(vega_kind, "vega_kind", n)
    for k in _distinct(vk[opt]):
        if k not in VEGA_KINDS:
            raise ValueError(f"vega_kind must be one of {VEGA_KINDS} on option rows, got {k!r}")
    return np.where(opt, vk, "")


def _row_bases(vol_basis: Any, n: int, opt: np.ndarray) -> np.ndarray:
    vb = _labels(vol_basis, "vol_basis", n)
    for b in _distinct(vb[opt]):
        if not b or any(c.isspace() for c in b):
            raise ValueError(f"vol_basis must be a non-empty string without whitespace on "
                             f"option rows, got {b!r}")
    return np.where(opt, vb, "")


def _raw(greeks: GreekVector, n: int, eq: np.ndarray
         ) -> tuple[dict[str, np.ndarray | None], list[str]]:
    """Raw per-row Greeks (n,) with the equity identities; a field that is None in ``greeks``
    (not computed) is NaN on the option rows and the identity on equity rows when the book has
    equity rows (L10: missing only in groups holding option rows), else None. Returns (fields,
    the names of the None fields filled that way)."""
    out: dict[str, np.ndarray | None] = {}
    filled: list[str] = []
    has_eq = bool(eq.any())
    extras = greeks.extras if isinstance(greeks.extras, Mapping) else {}
    for f in RAW_FIELDS:
        v = extras.get("rho_b") if f == "rho_b" else getattr(greeks, f)
        if v is None:
            if has_eq:
                out[f] = np.where(eq, 1.0 if f == "delta" else 0.0, np.nan)
                filled.append(f)
            else:
                out[f] = None
            continue
        a = v if isinstance(v, np.ndarray) and v.dtype == np.float64 else \
            as_float_array(v, f"greeks.{f}")
        try:
            a = np.broadcast_to(a, (n,))
        except ValueError:
            raise ValueError(f"greeks.{f} must be a scalar or an (n,) = ({n},) array, got shape "
                             f"{a.shape}") from None
        if np.isinf(a).any():
            raise ValueError(f"greeks.{f} must be finite or NaN (+/-inf is not a valid input)")
        out[f] = np.where(eq, 1.0 if f == "delta" else 0.0, a)
    return out, filled


def _group_sets(codes: np.ndarray, G: int, lab_codes: np.ndarray,
                lab_values: list[str]) -> np.ndarray:
    """(G,) object array: the sorted tuple of distinct labels per group (() when none).
    ``lab_values`` are sorted and ``lab_codes`` index them."""
    out = _EMPTY_TUPLE[np.zeros(G, dtype=np.int64)]
    if codes.size == 0:
        return out
    L = len(lab_values)
    if L <= 16:                       # occupancy bit patterns: O(n), no sort
        occ = np.zeros((G, L), dtype=bool)
        occ[codes, lab_codes] = True
        pat = occ.astype(np.int64) @ (np.int64(1) << np.arange(L, dtype=np.int64))
        tab = np.empty(1 << L, dtype=object)
        tab[0] = ()
        for p in np.flatnonzero(np.bincount(pat, minlength=1 << L)).tolist():
            tab[p] = tuple(lab_values[j] for j in range(L) if (p >> j) & 1)
        return tab[pat]
    pairs = np.unique(codes * L + lab_codes)
    g, lab = pairs // L, pairs % L
    cnt = np.bincount(g, minlength=G)
    tab = np.empty(L, dtype=object)
    for i, v in enumerate(lab_values):
        tab[i] = (v,)
    one = cnt[g] == 1
    out[g[one]] = tab[lab[one]]
    if (~one).any():
        gm, lm = g[~one], lab[~one]
        starts = np.flatnonzero(np.r_[True, gm[1:] != gm[:-1]])
        for s, e in zip(starts.tolist(), np.r_[starts[1:], gm.size].tolist()):
            out[int(gm[s])] = tuple(lab_values[j] for j in lm[s:e].tolist())
    return out


def _distinct_per_group(codes: np.ndarray, G: int, sub: np.ndarray, card: int) -> np.ndarray:
    """Number of distinct values of the dense code ``sub`` (< card) per group."""
    if codes.size == 0:
        return np.zeros(G, dtype=np.int64)
    if card <= 1:
        return (np.bincount(codes, minlength=G) > 0).astype(np.int64)
    if G * card <= max(4 * codes.size, 1 << 20):          # occupancy scatter: O(n), no sort
        occ = np.zeros(G * card, dtype=bool)
        occ[codes * card + sub] = True
        return np.count_nonzero(occ.reshape(G, card), axis=1).astype(np.int64)
    pairs = np.unique(codes * card + sub)
    return np.bincount(pairs // card, minlength=G).astype(np.int64)


def _bincount(codes: np.ndarray, w: np.ndarray, G: int) -> np.ndarray:
    return np.bincount(codes, weights=w, minlength=G)


def _vol_pairs(book: Book, vk: np.ndarray, vb: np.ndarray, opt: np.ndarray) -> dict[str, Any]:
    """The (vol_basis, vega_kind) pairs of the option rows (L11): sorted pairs, per-option-row
    pair codes, the sorted bases / kinds and the per-option-row basis codes. A built-in basis
    must carry its vega_kind."""
    opt_rows = np.flatnonzero(opt)
    basis_u, basis_codes = np.unique(vb[opt_rows], return_inverse=True)
    kind_u, kind_codes = np.unique(vk[opt_rows], return_inverse=True)
    basis_codes = np.asarray(basis_codes, dtype=np.int64).ravel()
    kind_codes = np.asarray(kind_codes, dtype=np.int64).ravel()
    nk = max(kind_u.size, 1)
    pair_u, pair_codes = np.unique(basis_codes * nk + kind_codes, return_inverse=True)
    pair_codes = np.asarray(pair_codes, dtype=np.int64).ravel()
    pairs = [(str(basis_u[p // nk]), str(kind_u[p % nk])) for p in pair_u.tolist()]
    for b, k in pairs:
        want = VOL_BASIS_VEGA_KIND.get(b)
        if want is not None and k != want:
            bad = opt & (vb == b) & (vk == k)
            raise ValueError(f"vol_basis {b!r} implies vega_kind {want!r}, got {k!r} at "
                             f"position_id {str(book.position_id[np.flatnonzero(bad)[0]])!r}")
    return {"opt_rows": opt_rows, "pairs": pairs, "pair_codes": pair_codes,
            "basis_u": basis_u, "basis_codes": basis_codes, "kinds": kind_u.tolist()}


def _grouping(book: Book, lv: Mapping[str, tuple[str, ...]], vp: dict[str, Any],
              sigma_present: list[str], on_mixed_vol: str
              ) -> dict[str, tuple[np.ndarray, np.ndarray, int, np.ndarray]]:
    """Group codes of every level and the groups mixing vol bases; raises (before any sum or,
    from ``exposure``, before any pricing) when a sigma-derivative would be summed across
    differing bases under on_mixed_vol="raise" (L11, ERRATA HP-28)."""
    pairs, pair_codes, opt_rows = vp["pairs"], vp["pair_codes"], vp["opt_rows"]
    n_pairs = len(pairs)
    grouping: dict[str, tuple[np.ndarray, np.ndarray, int, np.ndarray]] = {}
    for name, keys in lv.items():
        codes, labels = book.group_codes(keys)
        G = labels.shape[0]
        if n_pairs > 1:
            mix = _distinct_per_group(codes[opt_rows], G, pair_codes, n_pairs) > 1
        else:
            mix = np.zeros(G, dtype=bool)
        grouping[name] = (codes, labels, G, mix)
        if mix.any() and sigma_present and on_mixed_vol == "raise":
            counts = np.bincount(pair_codes, minlength=n_pairs)
            desc = ", ".join(f"{b} (vega_kind {k}) x{c}"
                             for (b, k), c in zip(pairs, counts.tolist()))
            raise ValueError(
                f"aggregation would sum sigma-derivatives {sigma_present} across differing vol "
                f"bases at level {name!r} ({int(mix.sum())} group(s)): {desc}. A BS-IV vega, a "
                "Merton diffusion-sigma vega and a Heston sqrt(v0) vega are different "
                "sensitivities (contract L11, ERRATA HP-28); aggregate them separately or pass "
                "on_mixed_vol='nan'")
    return grouping


def _check_args(conventions: Any, on_mixed_vol: Any, levels: Any) -> dict[str, tuple[str, ...]]:
    if not isinstance(conventions, ConventionSet):
        raise ValueError(f"conventions must be a ConventionSet, got {type(conventions).__name__}")
    if not (isinstance(on_mixed_vol, str) and on_mixed_vol in ON_MIXED_VOL):
        raise ValueError(f"on_mixed_vol must be one of {ON_MIXED_VOL}, got {_short(on_mixed_vol)}")
    return _check_levels(levels)


# ============================================================================ aggregate

def aggregate(book: Book, greeks: GreekVector, *, spot: Any, measure: Any, vega_kind: Any = None,
              vol_basis: Any = "bs_iv", levels: Mapping[str, tuple[str, ...]] = DEFAULT_LEVELS,
              conventions: ConventionSet = ConventionSet(),
              on_mixed_vol: str = "raise") -> Exposure:
    """Net / gross sums of N x Greek per group of every level (module docstring).

    greeks: raw per-unit Greeks of every row (fields (n,) arrays or scalars; None = not
    computed), from any engine. spot: scalar or (n,). measure: str (option rows; equity rows
    "traded") or (n,) labels. vega_kind: None (greeks.vega_kind for every option row), a str
    (must equal greeks.vega_kind) or (n,) labels. vol_basis: str or (n,) labels.
    """
    if not isinstance(book, Book):
        raise ValueError(f"expected a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(greeks, GreekVector):
        raise ValueError(f"greeks must be a dlab.core.GreekVector of raw Greeks, got "
                         f"{type(greeks).__name__}")
    lv = _check_args(conventions, on_mixed_vol, levels)
    n = book.n
    opt = book.is_option
    eq = ~opt
    S = check_spot(book, spot)
    meas = _row_measures(measure, n, opt, book)
    vk = _row_kinds(vega_kind, greeks, n, opt)
    vb = _row_bases(vol_basis, n, opt)
    # ---- (vol_basis, vega_kind) pairs of the option rows (L11)
    vp = _vol_pairs(book, vk, vb, opt)
    pairs, opt_rows, basis_u, basis_codes = (vp["pairs"], vp["opt_rows"], vp["basis_u"],
                                             vp["basis_codes"])
    raw, filled = _raw(greeks, n, eq)
    N = book.units
    contrib = {f: (None if a is None else N * a) for f, a in raw.items()}
    # ---- display values per position (units needs S > 0: a row with S = 0 or a NaN spot has
    #      every display value missing, listed in the diagnostics; contract §2 "Spot 0")
    present = {f: raw[f] for f in GREEK_FIELDS if raw[f] is not None}
    extras = {"rho_b": raw["rho_b"]} if raw["rho_b"] is not None else {}
    opt_kinds = vp["kinds"]
    common_kind = opt_kinds[0] if len(opt_kinds) == 1 else "sigma"
    with np.errstate(invalid="ignore"):
        zero = S == 0.0
        no_spot = ~(S > 0.0)
    disp_spot = np.where(no_spot, np.nan, S)
    active = _units.display_units(conventions, common_kind)
    display: dict[str, np.ndarray | None] = {k: None for k in active}
    if present or extras:
        dg = _units.to_display(GreekVector(extras=extras, vega_kind=common_kind, **present),
                               spot=disp_spot, quantity=book.quantity,
                               multiplier=book.multiplier, conventions=conventions)
        for k, v in dg.values.items():
            col = np.broadcast_to(np.asarray(v, dtype=np.float64), (n,))
            # EVERY display value of a row without a valid spot is missing, including the keys
            # whose display factor does not involve S (vega, theta, rho, ...)
            display[k] = np.where(no_spot, np.nan, col) if no_spot.any() else col
    diagnostics: dict[str, Any] = {
        "not_applicable": [],
        "display_spot_zero": book.position_id[zero].tolist(),
        "display_spot_missing": book.position_id[no_spot & ~zero].tolist(),
        "not_computed": filled,
        "vega_kind_of_basis": dict(pairs),
        "levels": dict(lv),
    }
    # ---- per-row codes used by every level
    und_codes, n_und, _ = book._column_codes("underlying_id")
    meas_vals, meas_codes = np.unique(meas, return_inverse=True)
    meas_codes = np.asarray(meas_codes, dtype=np.int64).ravel()
    basis_vals = basis_u.tolist()
    sigma_present = [f for f in SIGMA_FIELDS if contrib[f] is not None]
    # ---- group codes and the mixing pre-pass (raise before any sum)
    grouping = _grouping(book, lv, vp, sigma_present, on_mixed_vol)
    units = _table_units(conventions, active, pairs)
    # ---- precomputed contributions
    prep_raw = {f: (None if c is None else (c, np.abs(c), np.isnan(c)))
                for f, c in contrib.items()}
    prep_disp = {k: (None if v is None else (v, np.abs(v), np.isnan(v)))
                 for k, v in display.items()}
    tables: dict[str, GroupTable] = {}
    for name, keys in lv.items():
        codes, labels, G, mix = grouping[name]
        n_pos = np.asarray(np.bincount(codes, minlength=G), dtype=np.int64)
        if "underlying_id" in keys or "position_id" in keys:     # one underlying per group
            app = np.ones(G, dtype=bool)
        else:
            app = _distinct_per_group(codes, G, und_codes, n_und) == 1
        n_opt = np.asarray(np.bincount(codes[opt_rows], minlength=G), dtype=np.int64)
        raw_net: dict[str, np.ndarray | None] = {}
        raw_gross: dict[str, np.ndarray | None] = {}
        n_missing: dict[str, np.ndarray] = {}
        na_fields: list[str] = []
        mixed_fields: list[str] = []
        for f in RAW_FIELDS:
            pr = prep_raw[f]
            if pr is None:
                raw_net[f] = raw_gross[f] = None
                n_missing[f] = n_opt.copy()
                continue
            c, ac, isn = pr
            net, gross = _bincount(codes, c, G), _bincount(codes, ac, G)
            n_missing[f] = np.asarray(np.bincount(codes[isn], minlength=G), dtype=np.int64)
            if f not in CROSS_UNDERLYING_RAW and not app.all():
                net[~app] = np.nan
                gross[~app] = np.nan
                na_fields.append(f)
            if f in SIGMA_FIELDS and mix.any():
                net[mix] = np.nan
                gross[mix] = np.nan
                mixed_fields.append(f)
            raw_net[f], raw_gross[f] = net, gross
        disp_net: dict[str, np.ndarray | None] = {}
        disp_gross: dict[str, np.ndarray | None] = {}
        for k in display:
            pr = prep_disp[k]
            if pr is None:
                disp_net[k] = disp_gross[k] = None
                n_missing[f"display:{k}"] = n_opt.copy()
                continue
            v, av, isn = pr
            net, gross = _bincount(codes, v, G), _bincount(codes, av, G)
            n_missing[f"display:{k}"] = np.asarray(np.bincount(codes[isn], minlength=G),
                                                   dtype=np.int64)
            if k not in CROSS_UNDERLYING_KEYS and not app.all():
                net[~app] = np.nan
                gross[~app] = np.nan
                na_fields.append(f"display:{k}")
            if k in _DISPLAY_SIGMA and mix.any():
                net[mix] = np.nan
                gross[mix] = np.nan
                mixed_fields.append(f"display:{k}")
            disp_net[k], disp_gross[k] = net, gross
        if na_fields:
            diagnostics["not_applicable"].append(
                {"level": name, "reason": "multi-underlying group (units of the underlying do "
                 "not add across underlyings)", "fields": na_fields,
                 "n_groups": int((~app).sum())})
        if mixed_fields:
            diagnostics["not_applicable"].append(
                {"level": name, "reason": "mixed vol_basis (on_mixed_vol='nan'; L11)",
                 "fields": mixed_fields, "n_groups": int(mix.sum()),
                 "groups": labels[mix].tolist()[:20]})
        tables[name] = GroupTable(
            level=name, keys=keys, labels=labels, n_positions=n_pos, raw_applicable=app,
            raw_net=MappingProxyType(raw_net), raw_gross=MappingProxyType(raw_gross),
            display_net=MappingProxyType(disp_net), display_gross=MappingProxyType(disp_gross),
            n_missing=MappingProxyType(n_missing),
            measures=_group_sets(codes, G, meas_codes, meas_vals.tolist()),
            vol_bases=_group_sets(codes[opt_rows], G, basis_codes, basis_vals),
            units=units)
    same = bool((book.as_of == book.as_of[0]).all())
    as_of = book.as_of[0] if same else None
    if as_of is None:
        diagnostics["as_of_mixed"] = True
    return Exposure(as_of=as_of, conventions=conventions,
                    vega_kinds=tuple(opt_kinds), vol_bases=tuple(basis_vals),
                    measures=tuple(meas_vals.tolist()),
                    tables=MappingProxyType(tables), units=units,
                    diagnostics=diagnostics)


def _sigma_text(base: Any, pairs: list[tuple[str, str]]) -> str:
    """Unit text of a sigma-derivative naming every (vol_basis, vega_kind) of the option rows
    (L11, ERRATA HP-28). ``base(kind)`` gives the key's unit text for one vega_kind."""
    if len(pairs) == 1:
        b, k = pairs[0]
        return f"{base(k)} [vol_basis {b!r}: {vol_basis_text(b)}]"
    parts = "; ".join(f"[{b}/{k}] {base(k)} ({vol_basis_text(b)})" for b, k in pairs)
    return (f"per option row by (vol_basis/vega_kind): {parts}; a group mixing bases is NaN "
            "(on_mixed_vol='nan') or raises (L11)")


def _table_units(conventions: ConventionSet, display_unit_text: Mapping[str, str],
                 pairs: list[tuple[str, str]]) -> Mapping[str, str]:
    by_kind: dict[str, dict] = {}

    def disp(kind: str) -> dict:
        if kind not in by_kind:
            by_kind[kind] = _units.display_units(conventions, kind)
        return by_kind[kind]

    u = {"labels": "group key values (Book columns), one row per group",
         "n_positions": "count of positions in the group",
         "raw_applicable": "True where the group holds exactly one underlying_id",
         "measures": "tuple of the measure labels contributing (option: pricer label; equity: "
                     "traded)",
         "vol_bases": "tuple of the option rows' vol_basis values",
         "n_missing": "count of rows whose contribution is NaN (raw field or 'display:<key>')"}
    for f in RAW_FIELDS:
        base = GREEK_UNITS.get(f, "dV/dr with b = r - q fixed: price units per 1.00 of r")
        scope = ("summed in every group (currency per unit of the factor)" if f in
                 CROSS_UNDERLYING_RAW else "units of the underlying: summed only within one "
                 "underlying (NaN where raw_applicable is False)")
        if f in SIGMA_FIELDS and pairs:
            base = _sigma_text(lambda kind, b=base: b, pairs)
        u[f"raw:{f}"] = f"N x raw Greek ({base}); net = sum, gross = sum of |.|; {scope}"
    for k, text in display_unit_text.items():
        scope = ("summed in every group" if k in CROSS_UNDERLYING_KEYS else
                 "summed only within one underlying (NaN where raw_applicable is False)")
        if k in _DISPLAY_SIGMA and pairs:
            text = _sigma_text(lambda kind, k=k: disp(kind)[k], pairs)
        u[f"display:{k}"] = f"{text}; net = sum, gross = sum of |.|; {scope}"
    return MappingProxyType(u)


# ============================================================================ exposure

def exposure(book: Book, snapshot: MarketSnapshot, *, policy: PricingPolicy = PricingPolicy(),
             order: int = 2, levels: Mapping[str, tuple[str, ...]] = DEFAULT_LEVELS,
             conventions: ConventionSet = ConventionSet(), seed: Any = DEFAULT_SEED,
             tau_source: str = "auto", check_as_of: bool = True,
             on_mixed_vol: str = "raise") -> Exposure:
    """Price ``book`` at ``snapshot`` (``dlab.exposure.pricing``, Greeks to ``order``) and
    aggregate with the per-position measure, vega_kind and vol_basis arrays of the pricing.

    ``check_as_of``: every row's as_of must equal ``snapshot.as_of``; with False, rows with
    expiry_at are re-timed to the snapshot, and a row priced at its stored year-fraction tau
    still raises (a stale tau; ``snapshot_states``). ``seed`` is resolved once (L12). Every
    argument, the policy keys (a by_* key routing no option row raises) and the L11 vol-basis
    mixing are validated before any pricing. ``diagnostics`` adds the pricing diagnostics, the
    BookPrices (``"prices"``), engine-error / Dirac-cell counts, the book value sum N V (NaN
    propagates), ``as_of_mismatch`` and ``policy_unmatched_keys``.
    """
    if not isinstance(book, Book):
        raise ValueError(f"expected a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(snapshot, MarketSnapshot):
        raise ValueError(f"snapshot must be a dlab.core.MarketSnapshot, got "
                         f"{type(snapshot).__name__}")
    if not isinstance(check_as_of, (bool, np.bool_)):
        raise ValueError(f"check_as_of must be a bool, got {_short(check_as_of)}")
    # ---- validate everything before any pricing (contract §1.7; review R3-EXP-06)
    lv = _check_args(conventions, on_mixed_vol, levels)
    _check_order(order)
    _require_policy(policy)
    if check_as_of:
        bad = book.as_of != snapshot.as_of
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(f"book as_of {book.as_of[i]} (position_id "
                             f"{str(book.position_id[i])!r}) differs from snapshot.as_of "
                             f"{snapshot.as_of}; pass check_as_of=False to price anyway")
    _check_policy_keys(policy, book)                       # review R3-EXP-01
    specs = policy.resolve(book)                           # L8 (American rows) raises here
    opt = book.is_option
    vb = np.array(["" if s is None else s.vol_basis for s in specs.tolist()], dtype=str)
    vk = np.array(["" if s is None else s.vega_kind for s in specs.tolist()], dtype=str)
    vp = _vol_pairs(book, vk, vb, opt)
    if len(vp["pairs"]) > 1 and on_mixed_vol == "raise":     # vega is always priced (order >= 1)
        _grouping(book, lv, vp, list(SIGMA_FIELDS), on_mixed_vol)
    base, info = resolve_book_seed(seed)
    st = snapshot_states(book, snapshot, policy=policy, tau_source=tau_source)
    bp = price_positions(book, S=st["S"], tau=st["tau"], r=st["r"], sigma=st["sigma"],
                         q=st["q"], policy=policy, greeks=True, order=order, seed=base)
    ex = aggregate(book, bp.greeks, spot=st["S"], measure=bp.measure, vega_kind=bp.vega_kind,
                   vol_basis=bp.vol_basis, levels=levels, conventions=conventions,
                   on_mixed_vol=on_mixed_vol)
    diag = dict(ex.diagnostics)
    pdiag = dict(bp.diagnostics)
    pdiag.update(info)
    diag.update({
        "seed": base, **info, "crn": True, "pricing": pdiag, "prices": bp,
        "position_seeds": pdiag["position_seeds"], "engine_errors": pdiag["engine_errors"],
        "n_engine_error": int(bp.flags["engine_error"].sum()),
        "n_dirac_cell": int(bp.flags["dirac_cell"].sum()),
        "book_value": float(np.sum(book.units * bp.value)),
        "tau_source": st["tau_source"], "snapshot_source": snapshot.source,
        "as_of_mismatch": st["diagnostics"]["as_of_mismatch"],
        "policy_unmatched_keys": st["diagnostics"]["policy_unmatched_keys"],
    })
    return dataclasses.replace(ex, as_of=snapshot.as_of, diagnostics=diag)
