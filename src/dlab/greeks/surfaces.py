"""Greek surfaces: raw or display Greeks of one option, a Book or a structure over a spot x time / vol grid.

Purpose [M]
    A ``GreekSurface`` is a data object: one Greek (a raw ``GreekVector`` field or a display key of
    ``dlab.greeks.units``) on the mesh x = absolute spot of ONE underlying by y = one of the axes
    ``Y_AXES``. ``option_surface`` prices one option through ``dlab.greeks.bsm.price`` (one vectorized
    call over the whole mesh); ``book_surface`` prices every row of a ``dlab.exposure`` Book through
    ``dlab.exposure.pricing.price_positions`` (the single book revaluation adapter: the BS fast path is
    one bsm call, other engines get their own or numerical Greeks); ``structure_surface`` turns a
    defined-outcome structure into its four-row Book (``dlab.structures.bridge``) and calls
    ``book_surface``. Nothing here re-implements a pricer, and the surfaces never use
    ``core.market``'s meshgrid helper (it floors sigma at 1e-8 silently; GS1). The rendering of the
    Helvia trio and the regime map are Phase 8 (GS5): Phase 6 asserts the GV-08 magnitudes
    numerically.

Axes (GS3; tau always in ACT/365F calendar years)
    x  "spot": the spot of the one underlying (every row's S is replaced; equity rows too).
    y  "tau"       tau = y for every option row (one common expiry required, else ValueError naming
                   ``y_axis``);
       "elapsed"   h = y years elapsed from the base state: tau_i = tau_i(base) - h (h > min tau_i
                   raises naming ``y_grid``); the axis for multi-expiry packages;
       "sessions"  n = y trading sessions: tau = n / A, A = the keyword ``sessions_per_year`` (default
                   ``dlab.core.daycount.SESSIONS_PER_YEAR``), never derived from
                   ``ConventionSet.time_basis``. A labelled trading-time replication mode: the
                   surface records ``diagnostics["basis"] = "trading_time"``, ``"A"`` and the GV-15
                   caveat (the calendar tau of n sessions depends on the dates; a desk book is priced
                   on ACT/365F, ERRATA GV-15, GV-23);
       "vol_shift" dv added to each bs_iv row's implied vol (sticky strike: a parallel shift of each
                   contract's own IV, L4); |dv| >= 1 raises unless ``allow_large_vol_shocks``
                   (likely vol points passed as decimals); sigma + dv < -1e-12 gives NaN cells counted
                   with the reason ``invalid_vol`` (no floor); values in [-1e-12, 0) are set to
                   exactly 0.0; dv != 0 on a row whose vol is a model parameter (Merton diffusion
                   sigma, Heston sqrt(v0)) raises naming its vol_basis (L11, ERRATA HP-28);
       "sigma"     y overrides every bs_iv row's implied vol (a model-parameter row raises, L11).
    Spot and vol moves are sticky strike (L4, S9): each leg keeps its own frozen sigma along the spot
    and time axes (ERRATA DO-17).

tau_min clamp (GS2; [H])
    tau_eff = max(tau, tau_min), tau_min = tau_min_minutes / (DAYS_PER_YEAR * 24 * 60) years
    (ACT/365F minutes; the default 1 minute is 1/525600 = 1.902587519025875e-06 years). Every
    clamped cell is recorded (``tau_clamped`` (n_x, n_y) mask, ``n_clamped``; a Book also lists
    ``diagnostics["clamped_positions"]``). The clamp sits above bsm's 1e-12 degenerate branch, so a
    clamped cell is a live cell at tau_min, finite everywhere. tau < 0 raises.
    ``tau_min_minutes=None`` disables it: the R2 cells of owner decision R2 appear (T = 0 at S = K:
    gamma, theta, charm, veta, speed, zomma, color NaN, reason ``expiry_at_strike``, with bsm's
    warning). Rates near expiry (ERRATA GV-03): at S = K gamma, charm and speed grow like
    tau^-1/2 and color like tau^-3/2, but max_S |charm| and max_S |speed| grow like 1/tau (the
    peak moves towards K as tau -> 0); vanna stays bounded by about phi(1)/sigma (1.3443 at
    sigma .18) and vanishes at S = K. The clamp is what keeps those cells finite.

sigma -> 0 (GS8; ERRATA GV-18; SPEC_GREEKS §7.2 P14's sigma_min floor is not adopted)
    No sigma clamp: the "sigma" and "vol_shift" axes may reach sigma = 0, where bsm's degenerate
    branch gives the forward-moneyness limits (delta in {0, e^{-q tau}}, gamma 0) everywhere except
    at the forward kink S = K e^{-b tau}, b = r - q. Those are the R2 NaN-plus-warning cells, counted
    in ``diagnostics["nan_cells"]`` with the reason ``sigma_zero_kink``. A cell at sigma = 1e-5 is
    the bsm value at 1e-5 (no floor anywhere).

Aggregation (Book and structure; N_i = n_i M_i the Book's signed units)
    raw values       sum_i N_i g_i (np.sum: a NaN row makes the cell NaN, L10; no nan-functions);
    display values   ``dlab.greeks.units.to_display(GreekVector(sum_i N_i g_i, ...), spot=S_cell,
                     quantity=1.0, multiplier=1.0, conventions=conventions)[key]``: the ONLY display
                     scaling (no day count, vol point or percent factor is applied here). The futures
                     keys (``vanna_futures``, ``charm_futures``, ...) need
                     ``conventions.futures_multiplier``. ``option_surface`` is the same with
                     N = quantity x multiplier.
    vol basis (L11)  a sigma-derivative (vega, vanna, volga, veta, zomma, ultima and their display
                     keys) over option rows with more than one (vol_basis, vega_kind) pair raises,
                     as ``exposure.aggregation.aggregate`` does; spot / time fields of such a book
                     are allowed (``vega_kind`` / ``vol_basis`` "mixed").
    labels           the union of the row pricer labels (equity rows "traded"): one label ->
                     ``measure``; several -> ``measures={"values": tuple(sorted(labels))}``.
    gross            surfaces report the net sum only (L13).

Fields
    kind "raw": GreekVector fields (``dlab.core.result.GREEK_FIELDS``) and "rho_b"; units
    ``GREEK_UNITS`` text times the signed units. kind "display": any key that ``conventions``
    produces (``units.display_units``), plus the raw names "delta" and "gamma", which expand to every
    display key built from them (delta_units, delta_dollars, delta_futures; gamma_units, the active
    dollar-gamma key, gamma_futures_1pct) in ``units.DISPLAY_KEYS`` order. The bsm order is the
    highest order any requested field needs (1, 2 or 3).

Units
    x: currency per share of the underlying; y: years (tau, elapsed; ACT/365F), sessions, or decimal
    implied vol (vol_shift, sigma); values: raw Greeks per ``dlab.core.result.GREEK_UNITS`` times the
    signed units N (kind "raw") or the ``units.display_units(conventions, vega_kind)`` text of the key
    (kind "display").

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2 (boundary conditions), §3.3 (units), §4.2 (Helvia
    grid), §5.3 (GreekSurface), §6 A4 (surfaces; multi-expiry packages), §7.2 P14, §8 Phase 1; catalog
    GV.C04, GV.C08; IMPLEMENTATION_PLAN §2.2 greeks/surfaces.py, §4 Phase 6 (tau_min clamp in
    ACT/365F minutes); Phase 6 interface contract §0.3 GS1-GS5, GS8, §9.1; Phase 3 contract L4, L7,
    L10, L11, L13; Phase 4 contract S9, S10; ERRATA GV-03, GV-08, GV-15, GV-17, GV-18, HP-28, DO-17,
    GP-27.

Limitations
    * Sticky strike only (GS5): no sticky-delta / sticky-moneyness surface dynamics, no smile under a
      spot move; regimes and the G3 / G4 flip map are Phase 8; skew-implied spot-vol betas Phase 7.
    * One underlying per surface; a multi-underlying book raises (no beta-weighted spot axis).
    * Non-BS engines in a Book are priced per position (lattices, PDE) or per cell (Merton, Heston,
      Monte Carlo) by ``price_positions`` with numerical Greeks where the engine has none, so their
      surfaces are slow (Heston / FDM surfaces want coarse grids; caching is Phase 7). Their engine
      failures become NaN cells with the reason ``engine_error`` (listed in
      ``diagnostics["engine_errors"]``), never an abort.
    * The "sessions" axis is a replication mode: tau = n / A ignores weekends and holidays (GV-15);
      a desk surface over real dates should use "tau" or "elapsed" with ACT/365F years.
    * ``book_surface`` prices in chunks of at most 2,000,000 cell x position elements; a very large
      book x grid still holds every requested Greek of every chunk in memory.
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
from ..core.daycount import DAYS_PER_YEAR, SESSIONS_PER_YEAR
from ..core.result import GREEK_FIELDS, GREEK_UNITS, VEGA_KINDS, GreekVector, validate_measure
from . import bsm as _bsm
from . import units as _units
from .units import ConventionSet

__all__ = [
    "TAU_MIN_MINUTES_DEFAULT", "Y_AXES", "KINDS", "RAW_FIELDS", "SIGMA_FIELDS", "tau_min_years",
    "GreekSurface", "option_surface", "book_surface", "structure_surface",
]

#: default tau_min clamp: one ACT/365F minute (GS2; [H])
TAU_MIN_MINUTES_DEFAULT = 1.0
#: the y axes (GS3)
Y_AXES = ("tau", "elapsed", "sessions", "vol_shift", "sigma")
#: surface kinds: raw Greeks or display values of dlab.greeks.units
KINDS = ("raw", "display")
#: every raw field a surface can hold (GreekVector fields plus the b-fixed rho, ERRATA GV-02)
RAW_FIELDS = GREEK_FIELDS + ("rho_b",)
#: sigma-derivatives (L11): never summed across differing (vol_basis, vega_kind) pairs
SIGMA_FIELDS = ("vega", "vanna", "volga", "veta", "zomma", "ultima")

_VOL_MOVE = "sticky_strike"
_MINUTES_PER_DAY = 24.0 * 60.0
_TINY = 1e-12                       # bsm's degenerate threshold (sigma, tau)
_VOL_TOL = 1e-12                    # sigma + dv in [-1e-12, 0) is rounding: set to 0.0
_COMMON_EXPIRY_ATOL = 1e-12         # years; option rows closer than this share one expiry
_CHUNK_ELEMENTS = 2_000_000         # cell x position elements per price_positions call
_MAX_ENTRIES = 100
_VEGA_KINDS_SURFACE = tuple(VEGA_KINDS) + ("mixed",)
_ORDER2 = ("vanna", "volga", "charm", "veta")
_RAW_UNITS = {**GREEK_UNITS,
              "rho_b": "dV/dr with b = r - q fixed: price units per 1.00 of r (futures / Black-76 "
                       "rho; ERRATA GV-02)"}
_X_UNITS = "spot: currency per share of the underlying (absolute level of the one underlying)"
_GV15_NOTE = ("trading-time replication mode (GS3): tau = n / A with A = sessions_per_year; real "
              "calendars price on ACT/365F years from dates, and n / A differs from the calendar "
              "year fraction of n sessions (weekends, holidays; ERRATA GV-15, GV-23)")
_NAN_REASONS = ("invalid_vol", "engine_error", "sigma_zero_kink", "expiry_at_strike",
                "greeks_missing", "overflow", "nan")


# --------------------------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _freeze(x: Any) -> Any:
    """Read-only copy: mappings -> MappingProxyType, lists / tuples -> tuples, arrays -> read-only
    copies (nested)."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        a = np.array(x)
        a.flags.writeable = False
        return a
    return x


def _ro(a: Any, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(a, dtype=dtype)
    out.flags.writeable = False
    return out


def _is_bool(x: Any) -> bool:
    if isinstance(x, (bool, np.bool_)):
        return True
    try:
        return np.asarray(x).dtype.kind == "b"
    except (TypeError, ValueError):
        return False


def _scalar(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False,
            what: str = "a finite real number") -> float:
    """A finite real scalar (bools, arrays, NaN and +/-inf refused), optionally bounded below."""
    if _is_bool(x):
        raise ValueError(f"{name} must be {what}, got the boolean {_short(x)}")
    if np.ndim(x) != 0:
        raise ValueError(f"{name} must be a scalar ({what}), got shape {np.shape(x)}")
    v = float(as_float_array(x, name))
    if not np.isfinite(v):
        raise ValueError(f"{name} must be {what}, got {v!r}")
    if lo is not None and (v <= lo if lo_open else v < lo):
        raise ValueError(f"{name} must be {what} {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    return v


def _grid(x: Any, name: str) -> np.ndarray:
    """A 1-D, non-empty, finite float grid (bools refused; order free)."""
    if isinstance(x, str) or _is_bool(x):
        raise ValueError(f"{name} must be a 1-D array of finite numbers, got {_short(x)}")
    a = as_float_array(x, name)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite (NaN / inf are not grid points), got "
                         f"{_short(a.tolist())}")
    return np.array(a, dtype=np.float64)


def _spot_grid(x: Any, name: str) -> np.ndarray:
    """The x axis: absolute spot of one underlying, 1-D, >= 2 points, finite, > 0, increasing."""
    a = _grid(x, name)
    if a.size < 2:
        raise ValueError(f"{name} must hold at least 2 spot levels, got {a.size}")
    if np.any(a <= 0.0):
        raise ValueError(f"{name} must be > 0 (absolute spot levels), got {_short(a.tolist())}")
    if np.any(np.diff(a) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing, got {_short(a.tolist())}")
    return a


def _bool_arg(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _tau_min(minutes: Any, name: str) -> float:
    if minutes is None:
        raise ValueError(f"{name} must be a finite number of minutes > 0, got None")
    v = _scalar(minutes, name, lo=0.0, lo_open=True, what="a finite number of minutes (ACT/365F)")
    return v / (DAYS_PER_YEAR * _MINUTES_PER_DAY)


def tau_min_years(minutes) -> float:
    """tau_min in ACT/365F years: ``minutes / (DAYS_PER_YEAR * 24 * 60)`` (GS2; 1 minute =
    1/525600 = 1.902587519025875e-06 years). ``minutes`` must be a finite real number > 0."""
    return _tau_min(minutes, "minutes")


def _conventions(c: Any) -> ConventionSet:
    if not isinstance(c, ConventionSet):
        raise ValueError(f"conventions must be a dlab.greeks.units.ConventionSet, got "
                         f"{type(c).__name__}")
    return c


def _sessions_per_year(A: Any) -> float:
    return _scalar(A, "sessions_per_year", lo=0.0, lo_open=True,
                   what="a finite number of trading sessions per year")


def _fields(fields: Any, kind: Any, conventions: ConventionSet) -> tuple[tuple[str, ...],
                                                                       tuple[str, ...], int]:
    """(surface keys in order, raw sources needed, bsm order)."""
    if not (isinstance(kind, str) and kind in KINDS):
        raise ValueError(f"kind must be one of {KINDS}, got {_short(kind)}")
    if isinstance(fields, str):
        seq: tuple = (fields,)
    else:
        try:
            seq = tuple(fields)
        except TypeError:
            raise ValueError(f"fields must be a Greek name or a sequence of names, got "
                             f"{_short(fields)}") from None
    if not seq:
        raise ValueError("fields must name at least one Greek")
    keys: list[str] = []
    active = _units.display_units(conventions, "sigma") if kind == "display" else {}
    for f in seq:
        if not isinstance(f, str):
            raise ValueError(f"fields entries must be strings, got {_short(f)}")
        if kind == "raw":
            if f not in RAW_FIELDS:
                raise ValueError(f"fields: {f!r} is not a raw Greek (kind='raw' takes "
                                 f"{RAW_FIELDS})")
            add = [f]
        elif f in active:
            add = [f]
        elif f in ("delta", "gamma"):
            add = [k for k in _units.DISPLAY_KEYS if k in active
                   and _units.DISPLAY_SOURCES[k] == f]
        elif f in _units.DISPLAY_KEYS:
            raise ValueError(f"fields: display key {f!r} is not produced by conventions "
                             f"{conventions!r} (futures keys need futures_multiplier; the dollar-"
                             "gamma key follows conventions.gamma)")
        else:
            raise ValueError(f"fields: unknown display key {f!r} (kind='display' takes "
                             f"{tuple(active)} and the raw names 'delta' / 'gamma')")
        for k in add:
            if k not in keys:
                keys.append(k)
    sources = tuple(dict.fromkeys(k if kind == "raw" else _units.DISPLAY_SOURCES[k]
                                  for k in keys))
    order = 1
    for s in sources:
        if s in _ORDER2:
            order = max(order, 2)
        elif s in GREEK_FIELDS and s not in _bsm.ORDER_FIELDS[2]:
            order = 3
    return tuple(keys), sources, order


def _raw_of(g: GreekVector, src: str) -> Any:
    return g.extras.get("rho_b") if src == "rho_b" else getattr(g, src)


def _y_units(axis: str, A: float | None) -> str:
    if axis == "tau":
        return "tau: years to expiry (ACT/365F), replacing every option row's tau"
    if axis == "elapsed":
        return ("elapsed: years h elapsed from the base state (ACT/365F); each option row's tau "
                "is tau_i - h")
    if axis == "sessions":
        return (f"sessions: trading sessions n to expiry; tau = n / A with A = {A:g} sessions per "
                "year (trading-time replication mode; ERRATA GV-15)")
    if axis == "vol_shift":
        return ("vol_shift: absolute shift dv of each contract's BS implied vol (decimal; 0.01 = "
                "1 vol point), sticky strike")
    return "sigma: BS implied vol (decimal annualized) of every bs_iv row, sticky strike"


def _value_units(key: str, kind: str, conventions: ConventionSet, vega_kind: str,
                 vol_basis: str) -> str:
    if kind == "display":
        vk = vega_kind if vega_kind in VEGA_KINDS else "sigma"
        return _units.display_units(conventions, vk)[key]
    text = (f"{_RAW_UNITS[key]}, times signed units N = n*M of the position (summed over "
            "positions)")
    if key in SIGMA_FIELDS:
        text += f" [vega_kind {vega_kind!r}, vol_basis {vol_basis!r}]"
    return text


def _nan_counts(values: np.ndarray, reasons: np.ndarray) -> dict[str, int]:
    """{reason: number of NaN cells} (reasons: (n_x, n_y) int codes into _NAN_REASONS)."""
    nan = np.isnan(values)
    out: dict[str, int] = {}
    if nan.any():
        codes = reasons[nan]
        for i, name in enumerate(_NAN_REASONS):
            c = int(np.count_nonzero(codes == i))
            if c:
                out[name] = c
    return out


# --------------------------------------------------------------------------------------------- #
# GreekSurface
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class GreekSurface:
    """One Greek on the spot x y mesh (module docstring). Arrays are read-only copies; mappings are
    read-only. Exactly one of ``measure`` (one pricer label) and ``measures`` ({"values": labels},
    several labels) is set. ``vega_kind`` / ``vol_basis`` are "mixed" when the option rows carry
    several (vol_basis, vega_kind) pairs (spot / time fields only, L11)."""

    x_name: str
    x: np.ndarray
    x_units: str
    y_name: str
    y: np.ndarray
    y_units: str
    greek: str
    kind: str
    values: np.ndarray
    units: str
    measure: str | None
    measures: Mapping[str, tuple[str, ...]] | None
    vega_kind: str
    vol_basis: str
    vol_move: str
    tau_min_years: float | None
    tau_clamped: np.ndarray
    n_clamped: int
    conventions: ConventionSet
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        for name in ("x_name", "x_units", "y_units", "greek", "units"):
            v = getattr(self, name)
            if not (isinstance(v, str) and v.strip()):
                raise ValueError(f"GreekSurface.{name} must be a non-empty string, got "
                                 f"{_short(v)}")
        if self.y_name not in Y_AXES:
            raise ValueError(f"GreekSurface.y_name must be one of {Y_AXES}, got "
                             f"{_short(self.y_name)}")
        if not (isinstance(self.kind, str) and self.kind in KINDS):
            raise ValueError(f"GreekSurface.kind must be one of {KINDS}, got {_short(self.kind)}")
        x = _spot_grid(self.x, "GreekSurface.x")
        y = _grid(self.y, "GreekSurface.y")
        vals = as_float_array(self.values, "GreekSurface.values")
        if vals.shape != (x.size, y.size):
            raise ValueError(f"GreekSurface.values must have shape (n_x, n_y) = "
                             f"{(x.size, y.size)}, got {vals.shape}")
        mask = np.asarray(self.tau_clamped)
        if mask.dtype != bool or mask.shape != vals.shape:
            raise ValueError(f"GreekSurface.tau_clamped must be a bool mask of shape "
                             f"{vals.shape}, got dtype {mask.dtype} shape {mask.shape}")
        nc = self.n_clamped
        if _is_bool(nc) or not isinstance(nc, (int, np.integer)) \
                or int(nc) != int(np.count_nonzero(mask)):
            raise ValueError(f"GreekSurface.n_clamped must equal the number of clamped cells "
                             f"({int(np.count_nonzero(mask))}), got {_short(nc)}")
        tm = self.tau_min_years
        if tm is not None:
            tm = _scalar(tm, "GreekSurface.tau_min_years", lo=0.0, lo_open=True)
        elif mask.any():
            raise ValueError("GreekSurface.tau_clamped marks clamped cells but tau_min_years is "
                             "None (no clamp)")
        if (self.measure is None) == (self.measures is None):
            raise ValueError("GreekSurface needs exactly one of measure (one label) and measures "
                             "(several labels), got "
                             f"measure={_short(self.measure)}, measures={_short(self.measures)}")
        measures = None
        if self.measure is not None:
            validate_measure(self.measure)
        else:
            if not isinstance(self.measures, Mapping) or not self.measures:
                raise ValueError(f"GreekSurface.measures must be a non-empty mapping, got "
                                 f"{_short(self.measures)}")
            measures = {}
            for k, labs in self.measures.items():
                labs = tuple(labs) if not isinstance(labs, str) else (labs,)
                if not labs:
                    raise ValueError(f"GreekSurface.measures[{k!r}] is empty")
                measures[k] = tuple(validate_measure(lab) for lab in labs)
            measures = MappingProxyType(measures)
        if self.vega_kind not in _VEGA_KINDS_SURFACE:
            raise ValueError(f"GreekSurface.vega_kind must be one of {_VEGA_KINDS_SURFACE}, got "
                             f"{_short(self.vega_kind)}")
        vb = self.vol_basis
        if not (isinstance(vb, str) and vb and not any(c.isspace() for c in vb)):
            raise ValueError(f"GreekSurface.vol_basis must be a non-empty string without "
                             f"whitespace, got {_short(vb)}")
        if self.vol_move != _VOL_MOVE:
            raise ValueError(f"GreekSurface.vol_move must be {_VOL_MOVE!r} (GS5: sticky strike "
                             f"only), got {_short(self.vol_move)}")
        _conventions(self.conventions)
        if not isinstance(self.diagnostics, Mapping):
            raise ValueError(f"GreekSurface.diagnostics must be a mapping, got "
                             f"{type(self.diagnostics).__name__}")
        set_(self, "x", _ro(x))
        set_(self, "y", _ro(y))
        set_(self, "values", _ro(vals))
        set_(self, "tau_clamped", _ro(mask, bool))
        set_(self, "n_clamped", int(nc))
        set_(self, "tau_min_years", tm)
        set_(self, "measures", measures)
        set_(self, "diagnostics", _freeze(self.diagnostics))


def _labels(labels: set[str]) -> tuple[str | None, Mapping[str, tuple[str, ...]] | None]:
    labs = tuple(sorted(labels))
    if len(labs) == 1:
        return labs[0], None
    return None, {"values": labs}


def _build(keys: tuple[str, ...], kind: str, *, x: np.ndarray, y: np.ndarray, y_axis: str,
           A: float | None, values: Mapping[str, np.ndarray], reasons: np.ndarray,
           labels: set[str], vega_kind: str, vol_basis: str, tau_min: float | None,
           clamped: np.ndarray, conventions: ConventionSet,
           diagnostics: dict[str, Any],
           missing_sources: frozenset[str] = frozenset()) -> Mapping[str, GreekSurface]:
    measure, measures = _labels(labels)
    y_units = _y_units(y_axis, A)
    out: dict[str, GreekSurface] = {}
    n_clamped = int(np.count_nonzero(clamped))
    for key in keys:
        v = values[key]
        diag = dict(diagnostics)
        src = key if kind == "raw" else _units.DISPLAY_SOURCES[key]
        r_key = reasons
        if src in missing_sources:          # a Greek some engine does not compute: NaN everywhere
            r_key = np.where(reasons == _NAN_REASONS.index("nan"),
                             _NAN_REASONS.index("greeks_missing"), reasons)
        diag["nan_cells"] = _nan_counts(v, r_key)
        out[key] = GreekSurface(
            x_name="spot", x=x, x_units=_X_UNITS, y_name=y_axis, y=y, y_units=y_units,
            greek=key, kind=kind, values=v,
            units=_value_units(key, kind, conventions, vega_kind, vol_basis),
            measure=measure, measures=measures, vega_kind=vega_kind, vol_basis=vol_basis,
            vol_move=_VOL_MOVE, tau_min_years=tau_min, tau_clamped=clamped, n_clamped=n_clamped,
            conventions=conventions, diagnostics=diag)
    return MappingProxyType(out)


def _display(sums: Mapping[str, np.ndarray], keys: tuple[str, ...], spot: np.ndarray,
             conventions: ConventionSet, vega_kind: str) -> dict[str, np.ndarray]:
    """Display values of the summed raw Greeks (quantity 1, multiplier 1: N is already in)."""
    fields = {f: sums[f] for f in GREEK_FIELDS if f in sums}
    extras = {"rho_b": sums["rho_b"]} if "rho_b" in sums else {}
    vk = vega_kind if vega_kind in VEGA_KINDS else "sigma"
    dg = _units.to_display(GreekVector(extras=extras, vega_kind=vk, **fields), spot=spot,
                           quantity=1.0, multiplier=1.0, conventions=conventions)
    return {k: np.array(np.broadcast_to(np.asarray(dg[k], dtype=np.float64), spot.shape))
            for k in keys}


# --------------------------------------------------------------------------------------------- #
# y axis of one option
# --------------------------------------------------------------------------------------------- #
def _check_large_dv(dv: np.ndarray, allow: bool, offer_flag: bool) -> None:
    big = np.abs(dv) >= 1.0
    if big.any() and not allow:
        hint = ("; pass allow_large_vol_shocks=True to accept it" if offer_flag else
                " (option_surface takes absolute decimal shifts below 1)")
        raise ValueError(f"y_grid holds a vol shift with |dv| >= 1 ({dv[big][0]!r}): vol shifts "
                         "are absolute decimals of the implied vol (0.01 = 1 vol point), so a "
                         f"shift of 1.00 or more is most likely vol points passed as decimals{hint}")


def _nonneg_y(y: np.ndarray, what: str) -> None:
    if np.any(y < 0.0):
        raise ValueError(f"y_grid must be >= 0 on the {what} axis (tau < 0 is expired), got "
                         f"{y[y < 0.0][0]!r}")


# --------------------------------------------------------------------------------------------- #
# option_surface
# --------------------------------------------------------------------------------------------- #
def option_surface(S_grid, K, T, r, sigma, q=0.0, right="call", *, y_axis="tau", y_grid,
                   quantity=1.0, multiplier=1.0, fields=("delta", "gamma", "vega"),
                   kind="display", conventions=ConventionSet(),
                   tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                   sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]:
    """Surfaces of one European option (generalized BSM) over ``S_grid`` x ``y_grid``.

    K, T (years ACT/365F, the base tau; unused on the "tau" / "sessions" axes), r, sigma (the BS
    implied vol), q: finite scalars; ``right`` "call" / "put"; ``quantity`` signed contracts n and
    ``multiplier`` M (N = n M). One ``dlab.greeks.bsm.price(..., greeks=True, order=k)`` call over
    the (n_x, n_y) mesh at tau_eff = max(tau, tau_min) (GS2). Returns a read-only mapping key ->
    ``GreekSurface`` in the order of ``fields`` (module docstring for axes, fields, units, the
    clamp and the sigma = 0 cells).
    """
    S = _spot_grid(S_grid, "S_grid")
    K = _scalar(K, "K", lo=0.0, lo_open=True, what="a finite strike")
    T = _scalar(T, "T", lo=0.0, what="a finite number of years (ACT/365F)")
    r = _scalar(r, "r", what="a finite rate (decimal annualized)")
    sig0 = _scalar(sigma, "sigma", lo=0.0, what="a finite BS implied vol (decimal)")
    q = _scalar(q, "q", what="a finite yield (decimal annualized)")
    if not (isinstance(right, str) and right in ("call", "put")):
        raise ValueError(f"right must be 'call' or 'put', got {_short(right)}")
    if not (isinstance(y_axis, str) and y_axis in Y_AXES):
        raise ValueError(f"y_axis must be one of {Y_AXES}, got {_short(y_axis)}")
    y = _grid(y_grid, "y_grid")
    n_units = _scalar(quantity, "quantity", what="a finite signed number of contracts")
    mult = _scalar(multiplier, "multiplier", lo=0.0, lo_open=True,
                   what="a finite contract multiplier")
    conv = _conventions(conventions)
    keys, sources, order = _fields(fields, kind, conv)
    tau_min = None if tau_min_minutes is None else _tau_min(tau_min_minutes, "tau_min_minutes")
    A = _sessions_per_year(sessions_per_year)
    n_y = y.size
    # ---- the axis: tau and sigma per y column
    tau_y = np.full(n_y, T)
    sig_y = np.full(n_y, sig0)
    invalid = np.zeros(n_y, dtype=bool)
    rounded = np.zeros(n_y, dtype=bool)
    if y_axis == "tau":
        _nonneg_y(y, "tau")
        tau_y = y.copy()
    elif y_axis == "elapsed":
        _nonneg_y(y, "elapsed")
        if np.any(y > T):
            raise ValueError(f"y_grid: elapsed h = {y[y > T][0]!r} years exceeds T = {T!r} "
                             "(tau = T - h < 0)")
        tau_y = T - y
    elif y_axis == "sessions":
        _nonneg_y(y, "sessions")
        tau_y = y / A
    elif y_axis == "vol_shift":
        _check_large_dv(y, False, False)
        sig_y = sig0 + y
        invalid = sig_y < -_VOL_TOL
        rounded = (sig_y < 0.0) & ~invalid
        sig_y = np.where(rounded, 0.0, np.where(invalid, np.nan, sig_y))
    else:                                                        # "sigma"
        _nonneg_y(y, "sigma")
        sig_y = y.copy()
    # ---- clamp (GS2)
    if tau_min is not None:
        clamped_y = tau_y < tau_min
        tau_eff = np.where(clamped_y, tau_min, tau_y)
    else:
        clamped_y = np.zeros(n_y, dtype=bool)
        tau_eff = tau_y
    shape = (S.size, n_y)
    res = _bsm.price(S[:, None], K, tau_eff[None, :], r, sig_y[None, :], q, right, greeks=True,
                     order=order)
    g = res.greeks
    N = n_units * mult
    sums = {src: np.array(np.broadcast_to(N * np.asarray(_raw_of(g, src), dtype=np.float64),
                                          shape)) for src in sources}
    if kind == "raw":
        values = {k: sums[k] for k in keys}
    else:
        values = _display(sums, keys, np.broadcast_to(S[:, None], shape), conv, "sigma")
    # ---- NaN reasons per cell (R2 cells, invalid vols)
    col = np.full(n_y, _NAN_REASONS.index("overflow" if res.diagnostics.get("n_overflow")
                                          else "nan"), dtype=np.int8)
    col = np.where(tau_eff <= _TINY, _NAN_REASONS.index("expiry_at_strike"), col)
    with np.errstate(invalid="ignore"):
        col = np.where(sig_y <= _TINY, _NAN_REASONS.index("sigma_zero_kink"), col)
    col = np.where(invalid, _NAN_REASONS.index("invalid_vol"), col)
    reasons = np.broadcast_to(col[None, :], shape)
    clamped = np.broadcast_to(clamped_y[None, :], shape)
    diagnostics = {
        "model_id": "black_scholes", "engine_errors": (), "n_engine_errors": 0,
        "not_applicable": (), "basis": "trading_time" if y_axis == "sessions" else "calendar",
        "A": A if y_axis == "sessions" else None,
        "warnings": tuple(res.diagnostics.get("warnings", ())),
        "n_vol_invalid": int(np.count_nonzero(invalid)),
        "n_vol_rounded_to_zero": int(np.count_nonzero(rounded)),
        "greeks_order": order, "tau_eff": tau_eff, "sigma_eff": sig_y,
        "K": K, "T": T, "r": r, "q": q, "sigma": sig0, "right": right, "quantity": n_units,
        "multiplier": mult, "signed_units": N,
        "n_overflow": int(res.diagnostics.get("n_overflow", 0)),
    }
    if y_axis == "sessions":
        diagnostics["gv15_note"] = _GV15_NOTE
    return _build(keys, kind, x=S, y=y, y_axis=y_axis, A=A if y_axis == "sessions" else None,
                  values=values, reasons=reasons, labels={res.measure}, vega_kind="sigma",
                  vol_basis="bs_iv", tau_min=tau_min, clamped=clamped, conventions=conv,
                  diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# book_surface
# --------------------------------------------------------------------------------------------- #
def _ids(book: Any, mask: np.ndarray) -> str:
    ids = book.position_id[mask].tolist()
    shown = ", ".join(repr(i) for i in ids[:10])
    return f"position_id {shown}" + (f" (+{len(ids) - 10} more)" if len(ids) > 10 else "")


def book_surface(book, snapshot, *, spot_grid, y_axis, y_grid, fields=("delta", "gamma", "vega"),
                 kind="display", conventions=ConventionSet(), policy=None,
                 tau_min_minutes=TAU_MIN_MINUTES_DEFAULT, allow_large_vol_shocks=False,
                 seed=DEFAULT_SEED,
                 sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]:
    """Surfaces of a ``dlab.exposure`` Book on one underlying over ``spot_grid`` x ``y_grid``.

    The base state (tau, IVs, r, q per row) comes from ``exposure.pricing.snapshot_states(book,
    snapshot, policy=policy or PricingPolicy(), allow_stale_tau=False)`` (L7: a stale stored tau
    raises); every cell is priced by ``exposure.pricing.price_positions(..., greeks=True,
    order=k)`` with the seed resolved once (common random numbers, L12). Values are sum_i N_i g_i
    (raw) or their ``units.to_display`` values at the cell's spot (display); see the module
    docstring for axes, the clamp, NaN reasons, L11 and labels. A policy by_* key that routes no
    option row raises (a whole-book entry point, as ``price_snapshot``).
    """
    from ..core.snapshot import MarketSnapshot
    from ..exposure.book import Book
    from ..exposure.pricing import (
        PricingPolicy,
        price_positions,
        resolve_book_seed,
        snapshot_states,
    )

    if not isinstance(book, Book):
        raise ValueError(f"book must be a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(snapshot, MarketSnapshot):
        raise ValueError(f"snapshot must be a dlab.core.MarketSnapshot, got "
                         f"{type(snapshot).__name__}")
    if policy is None:
        policy = PricingPolicy()
    elif not isinstance(policy, PricingPolicy):
        raise ValueError(f"policy must be a dlab.exposure PricingPolicy or None, got "
                         f"{type(policy).__name__}")
    S_x = _spot_grid(spot_grid, "spot_grid")
    if not (isinstance(y_axis, str) and y_axis in Y_AXES):
        raise ValueError(f"y_axis must be one of {Y_AXES}, got {_short(y_axis)}")
    y = _grid(y_grid, "y_grid")
    conv = _conventions(conventions)
    keys, sources, order = _fields(fields, kind, conv)
    tau_min = None if tau_min_minutes is None else _tau_min(tau_min_minutes, "tau_min_minutes")
    allow_large = _bool_arg(allow_large_vol_shocks, "allow_large_vol_shocks")
    A = _sessions_per_year(sessions_per_year)
    base, seed_info = resolve_book_seed(seed)
    # ---- one underlying (the x axis is its spot)
    und = sorted(set(book.underlying_id.tolist()))
    if len(und) > 1:
        raise ValueError(f"a Greek surface spans the spot of ONE underlying; the book holds "
                         f"underlying_ids {', '.join(repr(u) for u in und)} (select one "
                         "underlying's rows with Book.select)")
    unmatched = policy.unmatched_keys(book)
    if unmatched:
        raise ValueError(f"policy keys route no option row of the book: {unmatched} (a typo would "
                         "leave rows on the default spec; use PricingPolicy.restricted_to(book))")
    n = book.n
    opt = book.is_option
    specs = policy.resolve(book)
    st = snapshot_states(book, snapshot, policy=policy, allow_stale_tau=False)
    vol_basis = np.asarray(st["vol_basis"], dtype=str)
    vega_kind = np.array(["" if s is None else s.vega_kind for s in specs.tolist()], dtype=str)
    pairs = sorted({(str(b), str(k)) for b, k in zip(vol_basis[opt].tolist(),
                                                     vega_kind[opt].tolist())})
    # ---- L11: no sigma-derivative across differing (vol_basis, vega_kind) pairs
    sigma_requested = [s for s in sources if s in SIGMA_FIELDS]
    if len(pairs) > 1 and sigma_requested:
        counts = {p: int(np.count_nonzero(opt & (vol_basis == p[0]) & (vega_kind == p[1])))
                  for p in pairs}
        desc = ", ".join(f"{b} (vega_kind {k}) x{c}" for (b, k), c in counts.items())
        raise ValueError(f"a surface of sigma-derivatives {sigma_requested} would sum across "
                         f"differing vol_basis / vega_kind pairs: {desc}. A BS-IV vega, a Merton "
                         "diffusion-sigma vega and a Heston sqrt(v0) vega are different "
                         "sensitivities (contract L11, ERRATA HP-28); build one surface per vol "
                         "basis or request spot / time fields only")
    if not pairs:
        vk_s, vb_s = "sigma", "none"
    elif len(pairs) == 1:
        vb_s, vk_s = pairs[0]
    else:
        vk_s, vb_s = "mixed", "mixed"
    bs_rows = opt & (vol_basis == "bs_iv")
    model_rows = opt & ~bs_rows
    tau0 = np.asarray(st["tau"], dtype=np.float64)
    sig0 = np.asarray(st["sigma"], dtype=np.float64)
    with np.errstate(invalid="ignore"):
        expired = opt & (tau0 < 0.0)
    if expired.any():
        raise ValueError(f"tau < 0 at the snapshot for {_ids(book, expired)} (expired options; "
                         "route them out of the book before building a surface)")
    n_y = y.size
    # ---- tau and sigma per (y, row)
    tau_y = np.broadcast_to(tau0[None, :], (n_y, n)).copy()
    sig_y = np.broadcast_to(sig0[None, :], (n_y, n)).copy()
    invalid = np.zeros((n_y, n), dtype=bool)
    rounded = np.zeros((n_y, n), dtype=bool)
    if y_axis in ("tau", "sessions"):
        if opt.any():
            t_opt = tau0[opt]
            if float(t_opt.max() - t_opt.min()) > _COMMON_EXPIRY_ATOL:
                raise ValueError(f"y_axis {y_axis!r} replaces every option row's tau and needs one "
                                 f"common expiry; the option rows' tau spans "
                                 f"[{t_opt.min()!r}, {t_opt.max()!r}] years (use "
                                 "y_axis='elapsed' for a multi-expiry book)")
        _nonneg_y(y, y_axis)
        t_new = y if y_axis == "tau" else y / A
        tau_y[:, opt] = t_new[:, None]
    elif y_axis == "elapsed":
        _nonneg_y(y, "elapsed")
        if opt.any():
            t_min = float(tau0[opt].min())
            if np.any(y > t_min):
                raise ValueError(f"y_grid: elapsed h = {y[y > t_min][0]!r} years exceeds the "
                                 f"shortest option tau {t_min!r} (tau_i - h < 0)")
        tau_y[:, opt] = tau0[None, opt] - y[:, None]
    elif y_axis == "vol_shift":
        _check_large_dv(y, allow_large, True)
        if model_rows.any() and bool(np.any(y != 0.0)):
            i = int(np.flatnonzero(model_rows)[0])
            raise ValueError(f"y_axis 'vol_shift' moves the per-contract BS implied vol; "
                             f"position_id {str(book.position_id[i])!r} has vol_basis "
                             f"{str(vol_basis[i])!r} (vega_kind {str(vega_kind[i])!r}), whose vol "
                             "is a model parameter (contract L11, ERRATA HP-28)")
        shifted = sig0[None, :] + y[:, None]
        with np.errstate(invalid="ignore"):
            invalid = bs_rows[None, :] & (shifted < -_VOL_TOL)
            rounded = bs_rows[None, :] & (shifted < 0.0) & ~invalid
        shifted = np.where(rounded, 0.0, np.where(invalid, np.nan, shifted))
        sig_y = np.where(bs_rows[None, :], shifted, sig_y)
    else:                                                        # "sigma"
        _nonneg_y(y, "sigma")
        if model_rows.any():
            i = int(np.flatnonzero(model_rows)[0])
            raise ValueError(f"y_axis 'sigma' overrides the BS implied vol of bs_iv rows; "
                             f"position_id {str(book.position_id[i])!r} has vol_basis "
                             f"{str(vol_basis[i])!r} (vega_kind {str(vega_kind[i])!r}), whose vol "
                             "is a model parameter (contract L11, ERRATA HP-28)")
        sig_y = np.where(bs_rows[None, :], y[:, None], sig_y)
    # ---- clamp (GS2), per option row
    if tau_min is not None:
        with np.errstate(invalid="ignore"):
            row_clamped = opt[None, :] & (tau_y < tau_min)
        tau_y = np.where(row_clamped, tau_min, tau_y)
    else:
        row_clamped = np.zeros((n_y, n), dtype=bool)
    clamped_y = row_clamped.any(axis=1)
    clamped_positions = book.position_id[row_clamped.any(axis=0)].tolist()
    # ---- price every cell (c = i_x * n_y + j_y), in chunks
    n_x = S_x.size
    m = n_x * n_y
    N = np.asarray(book.units, dtype=np.float64)
    sums = {src: np.empty(m) for src in sources}
    code = np.full(m, _NAN_REASONS.index("nan"), dtype=np.int8)
    missing_rows: dict[str, list[str]] = {}
    engine_errors: list[tuple] = []
    n_engine_errors = 0
    warnings: list[tuple[str, str]] = []
    n_warnings = 0
    n_dirac = 0
    labels: set[str] = set()
    model_ids: set[str] = set()
    chunk = max(1, _CHUNK_ELEMENTS // n)
    n_chunks = 0
    r_row = np.asarray(st["r"], dtype=np.float64)
    q_row = np.asarray(st["q"], dtype=np.float64)
    for c0 in range(0, m, chunk):
        c1 = min(m, c0 + chunk)
        n_chunks += 1
        cells = np.arange(c0, c1)
        ix, jy = cells // n_y, cells % n_y
        S_st = np.broadcast_to(S_x[ix][:, None], (c1 - c0, n))
        bp = price_positions(book, S=S_st, tau=tau_y[jy], r=r_row, sigma=sig_y[jy], q=q_row,
                             policy=policy, greeks=True, order=order, seed=base)
        g = bp.greeks
        for src in sources:
            with np.errstate(invalid="ignore", over="ignore"):
                sums[src][c0:c1] = np.sum(N[None, :] * np.asarray(_raw_of(g, src)), axis=1)
        if n_chunks == 1:
            labels = set(np.asarray(bp.measure).tolist())
            model_ids = set(np.asarray(bp.model_id)[opt].tolist())
            for src in sources:
                miss = np.asarray(bp.greeks_missing[src], dtype=bool) & opt
                if miss.any():
                    missing_rows[src] = book.position_id[miss].tolist()
        err = np.asarray(bp.flags["engine_error"], dtype=bool)
        dirac = np.asarray(bp.flags["dirac_cell"], dtype=bool)
        n_dirac += int(np.count_nonzero(dirac.any(axis=1)))
        sig_c, tau_c = sig_y[jy], tau_y[jy]
        with np.errstate(invalid="ignore"):
            kink = (dirac & (sig_c <= _TINY)).any(axis=1)
            strike = (dirac & (tau_c <= _TINY)).any(axis=1)
        cc = code[c0:c1]
        cc[strike] = _NAN_REASONS.index("expiry_at_strike")
        cc[kink] = _NAN_REASONS.index("sigma_zero_kink")
        cc[err.any(axis=1)] = _NAN_REASONS.index("engine_error")
        cc[invalid[jy].any(axis=1)] = _NAN_REASONS.index("invalid_vol")
        n_engine_errors += int(bp.diagnostics["n_engine_errors"])
        for pid, cell, msg in bp.diagnostics["engine_errors"]:
            if len(engine_errors) < _MAX_ENTRIES:
                gc = c0 + int(cell[0])
                engine_errors.append((pid, (int(gc // n_y), int(gc % n_y)), msg))
        n_warnings += int(bp.diagnostics["n_warnings"])
        for w in bp.diagnostics["warnings"]:
            if len(warnings) < _MAX_ENTRIES:
                warnings.append(w)
    shape = (n_x, n_y)
    sums = {k: v.reshape(shape) for k, v in sums.items()}
    if kind == "raw":
        values = {k: sums[k] for k in keys}
    else:
        values = _display(sums, keys, np.broadcast_to(S_x[:, None], shape), conv, vk_s)
    reasons = code.reshape(shape)
    msgs = [f"{pid}: {w}" for pid, w in warnings]
    n_kink = int(np.count_nonzero(reasons == _NAN_REASONS.index("sigma_zero_kink")))
    n_strike = int(np.count_nonzero(reasons == _NAN_REASONS.index("expiry_at_strike")))
    if n_kink:
        msgs.append(f"R2: {n_kink} cell(s) hold a row at sigma = 0 on its forward kink "
                    "S = K e^{-(r - q) tau}: gamma (a Dirac mass) and the divergent Greeks are NaN "
                    "(ERRATA GV-18)")
    if n_strike:
        msgs.append(f"R2: T=0 at S=K in {n_strike} cell(s) (tau_min_minutes=None): gamma (a Dirac "
                    "mass), theta, charm, veta, speed, zomma and color are NaN")
    not_applicable = tuple({"field": src, "positions": tuple(ids), "reason": "greeks_missing "
                            "(the engine does not compute it; greeks='analytic')"}
                           for src, ids in missing_rows.items())
    diagnostics = {
        "model_ids": tuple(sorted(model_ids)), "engine_errors": tuple(engine_errors),
        "n_engine_errors": n_engine_errors, "not_applicable": not_applicable,
        "basis": "trading_time" if y_axis == "sessions" else "calendar",
        "A": A if y_axis == "sessions" else None, "warnings": tuple(msgs),
        "n_warnings": n_warnings, "n_dirac_cells": n_dirac,
        "n_vol_invalid": int(np.count_nonzero(invalid)),
        "n_vol_rounded_to_zero": int(np.count_nonzero(rounded)),
        "clamped_positions": tuple(clamped_positions), "vol_pairs": tuple(pairs),
        "greeks_order": order, "seed": base, **seed_info, "crn": True, "n_chunks": n_chunks,
        "chunk_cells": chunk, "underlying_id": und[0], "as_of": snapshot.as_of,
        "tau_source": np.asarray(st["tau_source"]), "base_tau": tau0, "base_sigma": sig0,
        "signed_units": N, "position_ids": tuple(book.position_id.tolist()),
        "as_of_mismatch": tuple(st["diagnostics"]["as_of_mismatch"]),
    }
    if y_axis == "sessions":
        diagnostics["gv15_note"] = _GV15_NOTE
    return _build(keys, kind, x=S_x, y=y, y_axis=y_axis, A=A if y_axis == "sessions" else None,
                  values=values, reasons=reasons, labels=labels, vega_kind=vk_s, vol_basis=vb_s,
                  tau_min=tau_min, clamped=np.broadcast_to(clamped_y[None, :], shape),
                  conventions=conv, diagnostics=diagnostics,
                  missing_sources=frozenset(missing_rows))


# --------------------------------------------------------------------------------------------- #
# structure_surface
# --------------------------------------------------------------------------------------------- #
def structure_surface(structure, pricer, *, as_of, spot_grid, y_axis, y_grid,
                      fields=("delta", "gamma", "vega"), kind="display",
                      conventions=ConventionSet(), tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                      sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]:
    """Surfaces of a defined-outcome structure priced by one ``PackagePricer`` (S10: structures are
    Books).

    book = ``structures.bridge.structure_book(structure, as_of=as_of, T=pricer.T)`` (clock check),
    snapshot = ``structure_snapshot(structure, pricer, as_of=as_of)`` (each leg's frozen sigma =
    ``pricer.leg_sigma(K_i)``: sticky strike, DO-17), policy = ``structure_policy(pricer)``; then
    ``book_surface``. The surfaces carry the pricer's label (``pricer.measure``; a disagreement with
    what its ``pricer_spec()`` prices raises) and ``diagnostics["pricer"]``.
    """
    from ..structures.bridge import structure_book, structure_policy, structure_snapshot

    book = structure_book(structure, as_of=as_of, T=pricer.T)
    snapshot = structure_snapshot(structure, pricer, as_of=as_of)
    policy = structure_policy(pricer)
    out = book_surface(book, snapshot, spot_grid=spot_grid, y_axis=y_axis, y_grid=y_grid,
                       fields=fields, kind=kind, conventions=conventions, policy=policy,
                       tau_min_minutes=tau_min_minutes, sessions_per_year=sessions_per_year)
    first = next(iter(out.values()))
    if first.measure != pricer.measure:
        raise ValueError(f"pricer.measure {pricer.measure!r} disagrees with the surface labels "
                         f"{first.measure or first.measures!r} of its pricer_spec() (contract "
                         "§5.1 of Phase 4: an adapter's labels must equal its spec's)")
    info = {"name": getattr(pricer, "name", None), "kind": getattr(pricer, "kind", None),
            "model_id": pricer.model_id, "measure": pricer.measure,
            "vega_kind": pricer.vega_kind, "vol_basis": pricer.vol_basis,
            "spot": float(pricer.spot), "r": float(pricer.r), "q": float(pricer.q),
            "T": float(pricer.T), "structure_id": structure.structure_id,
            "contracts": structure.contracts}
    return MappingProxyType({
        k: dataclasses.replace(s, diagnostics={**s.diagnostics, "pricer": info})
        for k, s in out.items()})


# --------------------------------------------------------------------------------------------- #
# Phase 8 (GR2, [X]): shadow Delta / Gamma surfaces (appended; the functions above are unchanged)
# --------------------------------------------------------------------------------------------- #
#: the shadow surface fields (Phase 8 contract §8.1, GR2)
SHADOW_FIELDS = ("delta_shadow", "gamma_shadow")
__all__ += ["SHADOW_FIELDS", "option_shadow_surface", "book_shadow_surface"]

_SHADOW_SOURCE = {"delta_shadow": "delta", "gamma_shadow": "gamma"}
_SHADOW_INPUTS = ("delta", "gamma", "vega", "vanna", "volga")
_SHADOW_SUFFIX = "_shadow"
_SHADOW_RAW_UNITS = {
    "delta_shadow": "dV/dS along sigma(S) = sigma0 + beta (S - S0)/S0 (total derivative at the cell): price "
                    "units per 1 unit of spot",
    "gamma_shadow": "d2V/dS2 along sigma(S) = sigma0 + beta (S - S0)/S0 (total derivative at the cell): price "
                    "units per (1 unit of spot)^2",
}
_SHADOW_NOTE = ("shadow Greeks (GV-05): Delta_sh = Delta + (s/S) vega, Gamma_sh = Gamma + 2 (s/S) vanna + "
                "(s/S)^2 volga with one spot-vol beta s per underlying; each cell is the local total "
                "derivative along sigma(S) = sigma0 + s (S - S0)/S0 at that cell, while the surface itself "
                "is priced sticky strike (every cell at its frozen sigma); smile-aware sticky-moneyness "
                "surfaces along the spot axis are not implied (owner-gated, deferred)")


def _shadow_beta(beta: Any) -> tuple[float, str, str, str | None, dict[str, Any]]:
    """(beta, beta label, beta_source, rule, provenance) of ``spot_vol_beta`` (GR2 / ID5): a real number
    ("P", "float"), a ``greeks.shadow.SpotVolBeta`` (its latest; "P", "spot_vol_beta") or a duck-typed
    ``vol.surface.SkewBeta`` (``.rule``, ``.beta``, ``.measures["beta"]`` holding exactly the one label
    "Q-model:smile_dynamics:<rule>"; relabelled with it, "skew"). Anything else raises ValueError naming
    spot_vol_beta. ``attribution.identification.identify`` resolves its beta through this function too (one
    rule for GR2 and ID5)."""
    from .shadow import SpotVolBeta

    if beta is None:
        raise ValueError("spot_vol_beta is required for a shadow surface: a real number (labelled 'P'), a "
                         "SpotVolBeta or a SkewBeta with its smile-dynamics rule (ERRATA GV-30)")
    if isinstance(beta, SpotVolBeta):
        v = float(beta.latest)
        if not np.isfinite(v):
            raise ValueError("spot_vol_beta: the SpotVolBeta holds no finite estimate (latest is NaN)")
        return v, validate_measure(beta.measure), "spot_vol_beta", None, {
            "latest_index": int(beta.latest_index), **dict(beta.provenance)}
    if isinstance(beta, (str, bytes)) or _is_bool(beta):
        raise ValueError(f"spot_vol_beta must be a real number, a SpotVolBeta or a SkewBeta, got {_short(beta)}")
    if isinstance(beta, (int, float, np.integer, np.floating)) or (isinstance(beta, np.ndarray)
                                                                  and beta.ndim == 0):
        v = float(as_float_array(beta, "spot_vol_beta"))
        if not np.isfinite(v):
            raise ValueError(f"spot_vol_beta must be finite, got {v!r}")
        return v, "P", "float", None, {"source": "given"}
    if isinstance(beta, (list, tuple, np.ndarray)):
        raise ValueError(f"spot_vol_beta must be ONE beta per underlying (a scalar), got {_short(beta)}")
    rule = getattr(beta, "rule", None)
    measures = getattr(beta, "measures", None)
    if not (isinstance(rule, str) and rule.strip()):
        raise ValueError(f"spot_vol_beta: a skew-implied beta must name its smile-dynamics rule (.rule, a "
                         f"non-empty string; ERRATA GV-30), got {_short(beta)}")
    if not (isinstance(measures, Mapping) and "beta" in measures):
        raise ValueError(f"spot_vol_beta: a skew-implied beta must carry .measures['beta'] (its "
                         f"'Q-model:smile_dynamics:<rule>' label), got {_short(beta)}")
    labs = measures["beta"]
    labs = (labs,) if isinstance(labs, str) else tuple(labs)
    if len(labs) != 1:
        raise ValueError(f"spot_vol_beta.measures['beta'] must hold one label, got {_short(labs)}")
    label = validate_measure(labs[0])
    if label != f"Q-model:smile_dynamics:{rule}":
        # a skew-implied beta is a Q-model quantity, never left labelled "P" (GR2 / ID5; R4-IG-03)
        raise ValueError(f"spot_vol_beta.measures['beta'] must be 'Q-model:smile_dynamics:{rule}' (the label of "
                         f"its own smile-dynamics rule), got {label!r}")
    raw = getattr(beta, "beta", None)
    if raw is None or _is_bool(raw) or np.ndim(raw) != 0:
        raise ValueError(f"spot_vol_beta.beta must be one real number, got {_short(raw)}")
    v = float(as_float_array(raw, "spot_vol_beta.beta"))
    if not np.isfinite(v):
        raise ValueError(f"spot_vol_beta.beta must be finite, got {v!r}")
    return v, label, "skew", rule, {"rule": rule, "tau": getattr(beta, "tau", None),
                                    "K": getattr(beta, "K", None), "skew": getattr(beta, "skew", None)}


def _shadow_keys(fields: Any, kind: Any, conventions: ConventionSet) -> tuple[str, ...]:
    """Surface keys: raw -> subset of SHADOW_FIELDS; display -> '<display key>_shadow' for every display key
    built from delta / gamma (a SHADOW_FIELDS entry expands to all of its keys, in DISPLAY_KEYS order)."""
    if not (isinstance(kind, str) and kind in KINDS):
        raise ValueError(f"kind must be one of {KINDS}, got {_short(kind)}")
    if isinstance(fields, str):
        seq: tuple = (fields,)
    else:
        try:
            seq = tuple(fields)
        except TypeError:
            raise ValueError(f"fields must be a shadow field name or a sequence of names, got "
                             f"{_short(fields)}") from None
    if not seq:
        raise ValueError("fields must name at least one shadow field")
    active = _units.display_units(conventions, "sigma")
    allowed = {k + _SHADOW_SUFFIX: k for k in _units.DISPLAY_KEYS
               if k in active and _units.DISPLAY_SOURCES[k] in ("delta", "gamma")}
    keys: list[str] = []
    for f in seq:
        if not isinstance(f, str):
            raise ValueError(f"fields entries must be strings, got {_short(f)}")
        if kind == "raw":
            if f not in SHADOW_FIELDS:
                raise ValueError(f"fields: {f!r} is not a shadow field (kind='raw' takes {SHADOW_FIELDS})")
            add = [f]
        elif f in SHADOW_FIELDS:
            add = [k for k, d in allowed.items() if _units.DISPLAY_SOURCES[d] == _SHADOW_SOURCE[f]]
        elif f in allowed:
            add = [f]
        else:
            raise ValueError(f"fields: unknown shadow display key {f!r} (kind='display' takes {SHADOW_FIELDS} "
                             f"and {tuple(allowed)})")
        for k in add:
            if k not in keys:
                keys.append(k)
    return tuple(keys)


def _shadow_out(base: Mapping[str, GreekSurface], keys: tuple[str, ...], kind: str, *, beta: float,
                beta_label: str, source: str, rule: str | None, provenance: dict[str, Any],
                conventions: ConventionSet) -> Mapping[str, GreekSurface]:
    """Shadow surfaces from the summed raw (delta, gamma, vega, vanna, volga) surfaces ``base``."""
    from .shadow import shadow_greeks

    ref = base["gamma"]
    labels = (ref.measure,) if ref.measure is not None else tuple(ref.measures["values"])
    q_labels = [lab for lab in labels if lab.startswith("Q")]
    if not q_labels:
        raise ValueError(f"shadow Greeks need a pricing (Q) label on the Greeks, got {labels}")
    shape = ref.values.shape
    SS = np.broadcast_to(ref.x[:, None], shape)
    gv = GreekVector(delta=base["delta"].values, gamma=base["gamma"].values, vega=base["vega"].values,
                     vanna=base["vanna"].values, volga=base["volga"].values, vega_kind="sigma")
    with np.errstate(all="ignore"):
        sh = shadow_greeks(gv, spot=SS, beta=beta, greeks_measure=q_labels[0])
    vals = {"delta_shadow": np.asarray(sh.delta_shadow, dtype=np.float64),
            "gamma_shadow": np.asarray(sh.gamma_shadow, dtype=np.float64)}
    measures = {"values": tuple(dict.fromkeys(labels + (beta_label,)))}
    if kind == "display":
        disp_keys = tuple(k[: -len(_SHADOW_SUFFIX)] for k in keys)
        dv = _display({"delta": vals["delta_shadow"], "gamma": vals["gamma_shadow"]}, disp_keys, SS,
                      conventions, "sigma")
        values = {k: dv[d] for k, d in zip(keys, disp_keys)}
        du = _units.display_units(conventions, "sigma")
        units = {k: f"{du[d]} [shadow, beta = {beta:g} ({source})]" for k, d in zip(keys, disp_keys)}
        src_field = {k: _units.DISPLAY_SOURCES[d] for k, d in zip(keys, disp_keys)}
    else:
        values = {k: vals[k] for k in keys}
        units = {k: f"{_SHADOW_RAW_UNITS[k]}, times signed units N (summed over positions) [shadow, beta = "
                    f"{beta:g} ({source})]" for k in keys}
        src_field = {k: _SHADOW_SOURCE[k] for k in keys}
    out: dict[str, GreekSurface] = {}
    for k in keys:
        b = base[src_field[k]]
        v = values[k]
        diag = dict(b.diagnostics)
        nan_b = int(np.count_nonzero(np.isnan(b.values)))
        nan_v = int(np.count_nonzero(np.isnan(v)))
        counts = dict(b.diagnostics.get("nan_cells", {}))
        if nan_v > nan_b:
            counts["shadow_input_nan"] = nan_v - nan_b
        diag.update({
            "nan_cells": counts, "beta": beta, "beta_label": beta_label, "beta_source": source, "rule": rule,
            "beta_provenance": provenance, "shadow_note": _SHADOW_NOTE,
            "eta_note": sh.diagnostics["gv05_note"], "log_path_note": sh.diagnostics["log_path_note"],
            "greeks_labels": labels,
        })
        out[k] = dataclasses.replace(b, greek=k, kind=kind, values=v, units=units[k], measure=None,
                                     measures=measures, diagnostics=diag)
    return MappingProxyType(out)


def option_shadow_surface(S_grid, K, T, r, sigma, q=0.0, right="call", *, spot_vol_beta, y_axis="tau", y_grid,
                          quantity=1.0, multiplier=1.0, fields=SHADOW_FIELDS, kind="display",
                          conventions=ConventionSet(), tau_min_minutes=TAU_MIN_MINUTES_DEFAULT,
                          sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]:
    """Shadow Delta / Gamma surfaces of one European option (Phase 8 GR2, [X]; ERRATA GV-05, GV-30).

    The raw delta, gamma, vega, vanna, volga of ``option_surface`` (same inputs, axes, clamp; N = quantity x
    multiplier) are combined per cell by ``dlab.greeks.shadow.shadow_greeks`` with ONE spot-vol beta:
    ``spot_vol_beta`` a real number (labelled "P"), a ``SpotVolBeta`` (its latest, "P") or a ``SkewBeta``
    (duck-typed; unwrapped to its float and relabelled ``SkewBeta.measures["beta"]``, i.e.
    "Q-model:smile_dynamics:<rule>", never "P"; rule recorded). kind "raw": fields from ``SHADOW_FIELDS``;
    kind "display": "<display key>_shadow" for every ``units`` display key built from delta / gamma
    (``units.to_display`` on a GreekVector carrying the shadow delta / gamma: the only display scaling).
    Labels: ``measures = {"values": (greeks measure, beta label)}``; diagnostics record beta, beta_label,
    beta_source and rule. Sticky strike along the axes (``vol_move``)."""
    b, label, source, rule, prov = _shadow_beta(spot_vol_beta)
    conv = _conventions(conventions)
    keys = _shadow_keys(fields, kind, conv)
    base = option_surface(S_grid, K, T, r, sigma, q, right, y_axis=y_axis, y_grid=y_grid, quantity=quantity,
                          multiplier=multiplier, fields=_SHADOW_INPUTS, kind="raw", conventions=conv,
                          tau_min_minutes=tau_min_minutes, sessions_per_year=sessions_per_year)
    return _shadow_out(base, keys, kind, beta=b, beta_label=label, source=source, rule=rule, provenance=prov,
                       conventions=conv)


def book_shadow_surface(book, snapshot, *, spot_vol_beta, spot_grid, y_axis, y_grid, fields=SHADOW_FIELDS,
                        kind="display", conventions=ConventionSet(), policy=None,
                        tau_min_minutes=TAU_MIN_MINUTES_DEFAULT, seed=DEFAULT_SEED,
                        sessions_per_year=SESSIONS_PER_YEAR) -> Mapping[str, GreekSurface]:
    """Shadow Delta / Gamma surfaces of a ``dlab.exposure`` Book on ONE underlying (Phase 8 GR2, [X]).

    ``book_surface`` (same snapshot, axes, policy, clamp, seed) gives the summed raw delta, gamma, vega, vanna,
    volga; with one beta per underlying the shadow map is linear, so the book's shadow surface is
    sum_i N_i shadow(g_i) (GR-G10). Equity rows add their delta (vega 0). A book holding more than one
    underlying raises naming ``book``; an option row whose vol basis is not "bs_iv" (a Merton diffusion sigma,
    a Heston sqrt(v0): a BS-IV spot-vol beta does not move it, ERRATA HP-28) raises naming ``book``.
    ``spot_vol_beta``, fields, kind and labels as ``option_shadow_surface`` (the Greeks' labels, e.g. ("Q",
    "traded"), followed by the beta label)."""
    from ..core.snapshot import MarketSnapshot
    from ..exposure.book import Book
    from ..exposure.pricing import PricingPolicy, snapshot_states

    b, label, source, rule, prov = _shadow_beta(spot_vol_beta)
    conv = _conventions(conventions)
    keys = _shadow_keys(fields, kind, conv)
    if not isinstance(book, Book):
        raise ValueError(f"book must be a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(snapshot, MarketSnapshot):
        raise ValueError(f"snapshot must be a dlab.core.MarketSnapshot, got {type(snapshot).__name__}")
    und = sorted(set(book.underlying_id.tolist()))
    if len(und) > 1:
        raise ValueError(f"book holds underlying_ids {', '.join(repr(u) for u in und)}: a shadow surface uses "
                         "one spot-vol beta per underlying on the spot of ONE underlying (select one "
                         "underlying's rows with Book.select)")
    pol = PricingPolicy() if policy is None else policy
    if not isinstance(pol, PricingPolicy):
        raise ValueError(f"policy must be a dlab.exposure PricingPolicy or None, got {type(pol).__name__}")
    st = snapshot_states(book, snapshot, policy=pol, allow_stale_tau=False)
    vb = np.asarray(st["vol_basis"], dtype=str)
    bad = book.is_option & (vb != "bs_iv")
    if bad.any():
        raise ValueError(f"book: {_ids(book, bad)} have vol_basis {sorted(set(vb[bad].tolist()))}; a spot-vol "
                         "beta moves the BS implied vol only, not a model parameter (contract L11, ERRATA "
                         "HP-28): shadow surfaces need bs_iv option rows")
    base = book_surface(book, snapshot, spot_grid=spot_grid, y_axis=y_axis, y_grid=y_grid, fields=_SHADOW_INPUTS,
                        kind="raw", conventions=conv, policy=policy, tau_min_minutes=tau_min_minutes,
                        seed=seed, sessions_per_year=sessions_per_year)
    return _shadow_out(base, keys, kind, beta=b, beta_label=label, source=source, rule=rule, provenance=prov,
                       conventions=conv)
