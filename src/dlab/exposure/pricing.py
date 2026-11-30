"""The single book revaluation adapter: PricerSpec, PricingPolicy, BookPrices and the pricers.

Purpose
    Exposure, scenarios, translation and every attribution method price a ``Book`` through this
    module and only this module. A ``PricingPolicy`` maps each option row to a ``PricerSpec``
    (an engine name of ``dlab.price`` or a user callable, its parameters, how Greeks are
    obtained and the labels the results carry); ``price_positions`` revalues the whole book on
    arrays of market states with the trailing axis = positions, so one call covers a book at one
    date, a scenario grid or every Shapley subset; ``snapshot_states`` reads those states from a
    ``MarketSnapshot`` and ``price_snapshot`` chains the two.

Vol state per model (contract L4a; the sigma an engine receives)
    black_scholes, binomial, finite_difference, baw, bjs, monte_carlo
        sigma = the caller's sigma (the per-contract BS IV of the snapshot);
        vol_basis "bs_iv", vega_kind "sigma"
    merton
        sigma = params["sigma"] (diffusion vol); vol_basis "model:merton:sigma",
        vega_kind "sigma" (the Phase-2 label)
    heston
        no sigma to dlab.price (v0 stays in params); sqrt(v0) in numerical_greeks' sigma slot;
        vol_basis "model:heston:sqrt_v0", vega_kind "sqrt_v0"
    callable
        the caller's sigma (vol_basis "bs_iv", the default) or params["sigma"] (any other
        declared vol_basis); vega_kind as declared
    Model-parameter vol states are constant over a call: every cell, date and subset sees the
    same params (no recalibration; GP.C20 -> P7). Their snapshot IVs are neither required nor
    read, and the caller's sigma is ignored for those rows (NaN allowed there).

Dispatch
    * European rows whose spec is "black_scholes" take the fast path: ONE
      ``dlab.greeks.bsm.price(..., right=<array>, greeks, order)`` call over every such cell.
    * binomial and finite_difference (broadcasting engines) are called once per position with the
      position's cells as arrays; callables likewise (f(S, K, T, r, sigma, q, right, **params) with
      1-D arrays and a "call" / "put" string; a stochastic callable also gets ``seed=``).
    * monte_carlo, baw, bjs, merton and heston are called once per (position, cell) with scalars
      through ``dlab.api.price``; a stochastic spec gets the position seed (L12) in every call.
    Greeks ("auto" | "analytic" | "numerical"): "analytic" takes the engine's own fields only
    (missing fields are NaN and flagged in ``greeks_missing``); "numerical" computes every
    requested field with ``dlab.greeks.numerical.numerical_greeks`` (one call per position, the
    position seed for stochastic specs, model_kwargs = params minus sigma / v0); "auto" takes the
    engine's fields first and the rest numerically. Requested fields: FIRST_ORDER (order 1),
    + vanna volga charm veta (2), + speed zomma color ultima (3). ``extras["rho_b"]`` comes from
    bsm on the fast path, elsewhere rho + epsilon (GV-02) when both exist, else NaN + missing.

Equations
    Equity rows: V = S, delta = 1, every other Greek 0 (rho_b 0); they use S only.
    Position seed (L12): int.from_bytes(blake2b(f"{base}\\x1f{position_id}", 16 bytes), "little"),
    a 128-bit integer independent of position order, identical in every cell / state / subset of
    one call (common random numbers, ``diagnostics["crn"] = True``).

Failures, NaN and flags (no abort, no silent value)
    Validation runs first for the whole call and raises ValueError: a bad book / policy / spec,
    an American row without an American spec (L8), a spec whose exercise style the row cannot
    take, +/-inf in any input, S < 0, tau < 0 on an option row, sigma < 0 on a bs_iv row, inputs
    that do not broadcast to (..., n). After that:
    * a cell with a NaN input the row uses gets NaN value, Greeks and stderr without calling the
      engine (equity rows use S only);
    * a ValueError raised by an engine for one (position, cell) gives NaN value, Greeks and
      stderr for that cell, sets ``flags["engine_error"]`` and appends (position_id,
      cell_index, message) to ``diagnostics["engine_errors"]`` (at most 100 entries;
      ``n_engine_errors`` counts all); a vectorized call that raises is retried cell by cell;
      other exception types propagate;
    * a NaN value from finite inputs, or a NaN Greek from finite inputs in a non-degenerate cell,
      is ``engine_error`` too; a NaN Greek in a degenerate cell (tau <= 1e-12 or sigma <= 1e-12,
      V finite) is ``flags["dirac_cell"]`` (owner decision R2); a field the engine does not
      compute is ``greeks_missing`` (not an error).

Units
    value, Greeks: per unit of underlying (raw calculus, ``dlab.core.result.GREEK_UNITS``);
    stderr: price units; S, K: currency; tau: years (ACT/365F); r, q, sigma: annualized decimals.

Sources: Phase 3 interface contract §0.2 (L4, L4a, L8, L10, L11, L12), §1.7;
    SPEC_GREEK_PNL_ATTRIBUTION §3.9, §5.2; SPEC_DERIVATIVES_LAB §3.12 (dispatch);
    SPEC_heston_pq_box_rates §3.8;
    specs/COMPONENT_CATALOG.md GP.C05, MS.C34; ERRATA GV-02 (rho_b), HP-28 (Heston sqrt(v0) vega
    is not a BS-IV vega), MS-10 (MC spot steps), GP-27 (equity values "traded"); Phase 2
    interface contract §0 (R1, R2, R3), §1 (D-inf, D-measure), §5 (numerical Greeks); Phase 3
    review R3-EXP-01 (policy keys), R3-EXP-02 (stale tau, L1 / L7), R3-EXP-05 (vol-basis texts).

Limitations
    * Engine-control params (steps, n_paths, scheme, n_space, ...) are validated by the engine at
      the first call; an invalid one makes every cell of that spec an ``engine_error`` (flagged,
      listed in the diagnostics). Model-state params (Merton sigma / lam / mu_j / delta, Heston
      kappa / theta / xi / rho / v0), the binomial method and the FDM scheme are validated up
      front.
    * Non-BS engines are called per position (and per cell for the strike-only engines), so a
      book of many binomial / FDM / Heston positions is slow; numbers of one position never
      depend on the rest of the book.
    * Monte Carlo prices carry their engine SE; the SE of a P&L difference under CRN is not
      exposed (paired SEs are deferred, contract §13).
    * Policy keys (review R3-EXP-01; contract §1.7 "unknown ids"). A by_position /
      by_instrument / by_underlying key that routes no option row of the book (a typo, an equity
      row's id, an id absent from the book) raises in the whole-book entry points
      (``price_snapshot``; ``aggregation.exposure`` and ``translate.translate`` too);
      ``PricingPolicy.restricted_to(book)`` makes a superset policy explicit, and
      ``PricingPolicy.unmatched_keys(book)`` lists the keys. ``price_positions`` and
      ``snapshot_states`` are the sub-book building blocks (attribution prices held, closed and
      opened sub-books under the period's policy): they do not raise, they record the keys in
      ``diagnostics["policy_unmatched_keys"]``. by_* specs never apply to equity rows.
    * Point in time (review R3-EXP-02): ``snapshot_states`` (hence ``price_snapshot`` and every
      caller) raises for an option row priced at its stored year-fraction tau on a snapshot at
      another as_of, unless ``allow_stale_tau=True``.
    * Callables receive no ``style``: an American callable must know its exercise style.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .. import api as _api
from .._util.arrays import as_float_array
from .._util.rng import DEFAULT_SEED, make_rng
from ..core.instruments import Option, check_id
from ..core.market import Market
from ..core.result import (
    FIRST_ORDER,
    GREEK_FIELDS,
    GREEK_UNITS,
    VEGA_KINDS,
    GreekVector,
    PricingResult,
    validate_measure,
)
from ..core.snapshot import EMPTY, MarketSnapshot
from ..greeks import bsm as _bsm
from ..greeks.numerical import BumpConfig, numerical_greeks
from .book import TAU_SOURCES, Book

__all__ = [
    "VOL_BASES_BUILTIN", "VOL_BASIS_VEGA_KIND", "RESERVED_PARAMS", "MODELS", "GREEK_MODES",
    "ORDER_FIELDS", "FLAG_KEYS", "PricerSpec", "PricingPolicy", "BookPrices", "resolve_book_seed",
    "position_seed", "price_positions", "snapshot_states", "price_snapshot", "vol_basis_text",
]

#: built-in vol bases (contract L11): BS implied vol, Merton diffusion sigma, Heston sqrt(v0)
VOL_BASES_BUILTIN: tuple[str, ...] = ("bs_iv", "model:merton:sigma", "model:heston:sqrt_v0")
#: PricerSpec.params keys that are set by the adapter (never by the user)
RESERVED_PARAMS: tuple[str, ...] = ("S", "K", "T", "r", "q", "right", "style", "greeks", "seed")
#: engine names a PricerSpec accepts (the dlab.price models)
MODELS: tuple[str, ...] = ("black_scholes", "binomial", "finite_difference", "monte_carlo", "baw",
                           "bjs", "merton", "heston")
#: how a spec obtains Greeks
GREEK_MODES: tuple[str, ...] = ("auto", "analytic", "numerical")
#: Greek fields per order
ORDER_FIELDS: Mapping[int, tuple[str, ...]] = MappingProxyType({
    1: FIRST_ORDER,
    2: FIRST_ORDER + ("vanna", "volga", "charm", "veta"),
    3: GREEK_FIELDS,
})
#: keys of BookPrices.flags
FLAG_KEYS: tuple[str, ...] = ("engine_error", "dirac_cell")

_EUROPEAN_ONLY = frozenset({"black_scholes", "monte_carlo", "merton", "heston"})
_AMERICAN_ONLY = frozenset({"baw", "bjs"})
_BROADCASTING = frozenset({"binomial", "finite_difference"})
_BASIS_OF = {"merton": "model:merton:sigma", "heston": "model:heston:sqrt_v0"}
_MEASURE_OF = {"merton": "Q-model:merton", "heston": "Q-model:heston"}
_BUILTIN_KIND = {"bs_iv": "sigma", "model:merton:sigma": "sigma",
                 "model:heston:sqrt_v0": "sqrt_v0"}
#: the vega_kind each built-in vol basis implies (a callable's declared basis must agree)
VOL_BASIS_VEGA_KIND: Mapping[str, str] = MappingProxyType(dict(_BUILTIN_KIND))
_REQUIRED = {"merton": ("sigma", "lam", "mu_j", "delta"),
             "heston": ("kappa", "theta", "xi", "rho", "v0")}
_ENGINE_ARGS = frozenset({"S", "K", "T", "r", "sigma", "q", "right", "style", "greeks"})
_BINOMIAL_METHODS = ("crr", "lr")
_FDM_SCHEMES = ("explicit", "implicit", "crank_nicolson")
_TINY = 1e-12
_MAX_ENTRIES = 100


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _engine_fn(name: str):
    from ..models import (approximations, binomial, black_scholes, finite_difference, heston,
                          merton, monte_carlo)
    return {"black_scholes": black_scholes.price, "binomial": binomial.price,
            "finite_difference": finite_difference.price, "monte_carlo": monte_carlo.price,
            "baw": approximations.price, "bjs": approximations.price, "merton": merton.price,
            "heston": heston.price}[name]


@functools.lru_cache(maxsize=None)
def _allowed_params(name: str) -> frozenset:
    params = set(inspect.signature(_engine_fn(name)).parameters) - _ENGINE_ARGS
    params.discard("seed")
    if name in _AMERICAN_ONLY:
        params.discard("method")                 # chosen by the model name
    if name == "black_scholes":
        params.discard("higher_order")           # the fast path sets the order itself
    if name == "merton":
        params.add("sigma")                      # the diffusion vol (removed before the call)
    return frozenset(params)


def _real(v: Any, what: str, *, lo: float | None = None, lo_open: bool = False,
          hi: float | None = None, hi_open: bool = False) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer,
                                                               np.floating)):
        raise ValueError(f"{what} must be a real number, got {_short(v)}")
    x = float(v)
    ok = math.isfinite(x)
    if ok and lo is not None:
        ok = x > lo if lo_open else x >= lo
    if ok and hi is not None:
        ok = x < hi if hi_open else x <= hi
    if not ok:
        lo_t = "" if lo is None else f"{'>' if lo_open else '>='} {lo:g}"
        hi_t = "" if hi is None else f"{'<' if hi_open else '<='} {hi:g}"
        rng = " and ".join(t for t in (lo_t, hi_t) if t)
        raise ValueError(f"{what} must be finite{(' and ' + rng) if rng else ''}, got {x!r}")
    return x


# ============================================================================ PricerSpec

@dataclass(frozen=True)
class PricerSpec:
    """How one group of option rows is priced (see the module docstring and contract §1.7).

    model       a ``dlab.price`` model name (``MODELS``) or a callable
                f(S, K, T, r, sigma, q, right, **params) -> prices (array or PricingResult)
    params      forwarded to the engine (read-only copy); merton REQUIRES "sigma" (diffusion
                vol) plus lam, mu_j, delta; heston REQUIRES kappa, theta, xi, rho, v0; keys in
                RESERVED_PARAMS raise; "sigma" raises for every other named model
    greeks      "auto" | "analytic" | "numerical";  bumps: BumpConfig for numerical Greeks
    model_id    derived for names ("binomial:<method>", "finite_difference:<scheme>", else the
                name; a given value overrides); REQUIRED for callables
    measure     derived for names ("Q", "Q-model:merton", "Q-model:heston"; a different value
                raises); REQUIRED for callables: a Q label "Q", "Q-model:<id>" or
                "Q-model-free" (P labels and "traded" are refused: a pricer's values and
                Greeks are model quantities; ERRATA GP-27, review R1-04)
    vega_kind   derived ("sqrt_v0" for heston, else "sigma"); callables default "sigma"
    vol_basis   derived (module table); callables default "bs_iv" (then vega_kind "sigma" and no
                params["sigma"]); any other declared basis requires params["sigma"]
    stochastic  derived (True for monte_carlo); callables default False
    """

    model: Any = "black_scholes"
    params: Mapping[str, Any] = field(default_factory=lambda: EMPTY)
    greeks: str = "auto"
    bumps: BumpConfig | None = None
    model_id: str | None = None
    measure: str | None = None
    vega_kind: str | None = None
    vol_basis: str | None = None
    stochastic: bool | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.params, Mapping):
            raise ValueError(f"PricerSpec.params must be a mapping, got {_short(self.params)}")
        params = dict(self.params)
        for k in params:
            if not isinstance(k, str):
                raise ValueError(f"PricerSpec.params keys must be strings, got {_short(k)}")
        reserved = [k for k in params if k in RESERVED_PARAMS]
        if reserved:
            raise ValueError(f"PricerSpec.params may not contain {reserved[0]!r}: "
                             f"{RESERVED_PARAMS} are set by the pricing adapter (states, "
                             "contract, Greeks flag and the L12 position seed)")
        if not (isinstance(self.greeks, str) and self.greeks in GREEK_MODES):
            raise ValueError(f"PricerSpec.greeks must be one of {GREEK_MODES}, got "
                             f"{_short(self.greeks)}")
        if self.bumps is not None and not isinstance(self.bumps, BumpConfig):
            raise ValueError(f"PricerSpec.bumps must be a dlab.greeks.BumpConfig or None, got "
                             f"{_short(self.bumps)}")
        if isinstance(self.model, str):
            self._init_named(self.model, params)
        elif callable(self.model):
            self._init_callable(params)
        else:
            raise ValueError(f"PricerSpec.model must be one of {MODELS} or a callable, got "
                             f"{_short(self.model)}")
        object.__setattr__(self, "params", MappingProxyType(params))

    # ------------------------------------------------------------------ construction helpers
    def _init_named(self, model: str, params: dict) -> None:
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; choose one of {MODELS} or pass a "
                             "callable f(S, K, T, r, sigma, q, right, **params)")
        if "sigma" in params and model != "merton":
            src = ("params['v0'] (its vol state)" if model == "heston"
                   else "the snapshot's per-contract BS implied vol")
            raise ValueError(f"params['sigma'] is not accepted for model {model!r}: its "
                             f"volatility is {src} (contract L4a)")
        missing = [p for p in _REQUIRED.get(model, ()) if p not in params]
        if missing:
            raise ValueError(f"model {model!r} requires explicit params {missing} (no silent "
                             "defaults; merton's 'sigma' is its diffusion vol, never a BS IV)")
        allowed = _allowed_params(model)
        unknown = [k for k in params if k not in allowed]
        if unknown:
            raise ValueError(f"params {unknown} are not parameters of the {model!r} pricer "
                             f"(allowed: {sorted(allowed)})")
        if model == "merton":
            _real(params["sigma"], "merton params['sigma'] (diffusion vol)", lo=0.0)
            _real(params["lam"], "merton params['lam']", lo=0.0)
            _real(params["delta"], "merton params['delta']", lo=0.0)
            _real(params["mu_j"], "merton params['mu_j']")
        elif model == "heston":
            for p in ("kappa", "theta", "v0"):
                _real(params[p], f"heston params[{p!r}]", lo=0.0, lo_open=True)
            _real(params["xi"], "heston params['xi']", lo=0.0)
            _real(params["rho"], "heston params['rho']", lo=-1.0, lo_open=True, hi=1.0,
                  hi_open=True)
        if model == "binomial":
            method = params.get("method", "crr")
            if method not in _BINOMIAL_METHODS:
                raise ValueError(f"binomial params['method'] must be one of {_BINOMIAL_METHODS}, "
                                 f"got {_short(method)}")
            mid = f"binomial:{method}"
        elif model == "finite_difference":
            scheme = params.get("scheme", "crank_nicolson")
            if scheme not in _FDM_SCHEMES:
                raise ValueError(f"finite_difference params['scheme'] must be one of "
                                 f"{_FDM_SCHEMES}, got {_short(scheme)}")
            mid = f"finite_difference:{scheme}"
        else:
            mid = model
        if self.model_id is not None:
            if not (isinstance(self.model_id, str) and self.model_id.strip()):
                raise ValueError(f"PricerSpec.model_id must be None or a non-empty string, got "
                                 f"{_short(self.model_id)}")
            mid = self.model_id
        derived = {"measure": _MEASURE_OF.get(model, "Q"),
                   "vega_kind": "sqrt_v0" if model == "heston" else "sigma",
                   "vol_basis": _BASIS_OF.get(model, "bs_iv"),
                   "stochastic": model == "monte_carlo"}
        for name, want in derived.items():
            given = getattr(self, name)
            if given is not None and given != want:
                raise ValueError(f"PricerSpec.{name} of model {model!r} is {want!r} (derived); "
                                 f"got {_short(given)}")
            object.__setattr__(self, name, want)
        object.__setattr__(self, "model_id", mid)

    def _init_callable(self, params: dict) -> None:
        if not (isinstance(self.model_id, str) and self.model_id.strip()):
            raise ValueError("PricerSpec.model_id is required for a callable model (a non-empty "
                             "string naming it)")
        if self.measure is None:
            raise ValueError("PricerSpec.measure is required for a callable model (e.g. 'Q' or "
                             "'Q-model:<id>')")
        meas = validate_measure(self.measure)
        if not (meas == "Q" or meas.startswith("Q-")):
            what = ("real-world (P) quantities" if meas.startswith("P") else
                    "traded quotes ('traded' labels observed marks, spots and cash; ERRATA GP-27)")
            raise ValueError(f"PricerSpec.measure {meas!r}: a pricer's values and Greeks are not "
                             f"{what}; a callable model declares its Q label: 'Q', "
                             "'Q-model:<id>' or 'Q-model-free' (contract §0.4)")
        vk = "sigma" if self.vega_kind is None else self.vega_kind
        if not (isinstance(vk, str) and vk in VEGA_KINDS):
            raise ValueError(f"PricerSpec.vega_kind must be one of {VEGA_KINDS}, got {_short(vk)}")
        vb = "bs_iv" if self.vol_basis is None else self.vol_basis
        if not (isinstance(vb, str) and vb and not any(c.isspace() for c in vb)):
            raise ValueError(f"PricerSpec.vol_basis must be a non-empty string without "
                             f"whitespace (e.g. 'bs_iv' or 'model:<id>:<param>'), got {_short(vb)}")
        if vb in _BUILTIN_KIND and vk != _BUILTIN_KIND[vb]:
            raise ValueError(f"PricerSpec.vega_kind {vk!r} contradicts vol_basis {vb!r} (which "
                             f"implies vega_kind {_BUILTIN_KIND[vb]!r})")
        sto = False if self.stochastic is None else self.stochastic
        if not isinstance(sto, (bool, np.bool_)):
            raise ValueError(f"PricerSpec.stochastic must be a bool, got {_short(sto)}")
        if vb == "bs_iv":
            if "sigma" in params:
                raise ValueError("params['sigma'] is not accepted for a callable with vol_basis "
                                 "'bs_iv': its sigma is the snapshot's per-contract BS IV")
        else:
            if "sigma" not in params:
                raise ValueError(f"a callable with vol_basis {vb!r} requires params['sigma'] "
                                 "(its model vol state; contract L4a)")
            _real(params["sigma"], "callable params['sigma'] (model vol state)", lo=0.0)
        for name, val in (("measure", meas), ("vega_kind", vk), ("vol_basis", vb),
                          ("stochastic", bool(sto))):
            object.__setattr__(self, name, val)

    # ------------------------------------------------------------------ derived properties
    @property
    def is_callable(self) -> bool:
        """True for a callable model."""
        return not isinstance(self.model, str)

    @property
    def vol_state(self) -> float | None:
        """The model-parameter vol state (Merton diffusion sigma, Heston sqrt(v0), a declared
        callable's params['sigma']); None for "bs_iv" specs (their sigma is the snapshot IV)."""
        if self.vol_basis == "bs_iv":
            return None
        if not self.is_callable and self.model == "heston":
            return math.sqrt(float(self.params["v0"]))
        return float(self.params["sigma"])

    def _engine_params(self) -> dict:
        p = dict(self.params)
        if self.vol_basis != "bs_iv" and (self.is_callable or self.model == "merton"):
            p.pop("sigma", None)
        return p

    def _numerical_kwargs(self) -> dict:
        p = dict(self.params)
        p.pop("sigma", None)
        p.pop("v0", None)
        return p


# ============================================================================ PricingPolicy

def _spec_map(m: Any, name: str) -> Mapping[str, PricerSpec]:
    if not isinstance(m, Mapping):
        raise ValueError(f"PricingPolicy.{name} must be a mapping id -> PricerSpec, got "
                         f"{_short(m)}")
    out = {}
    for k, v in m.items():
        check_id(k, f"PricingPolicy.{name} key", required=True)
        if not isinstance(v, PricerSpec):
            raise ValueError(f"PricingPolicy.{name}[{k!r}] must be a PricerSpec, got "
                             f"{_short(v)}")
        out[k] = v
    return MappingProxyType(out)


@dataclass(frozen=True)
class PricingPolicy:
    """Which PricerSpec prices which option row: by_position > by_instrument > by_underlying >
    style (european / american). ``american=None`` means no American engine: an American row
    without a more specific spec raises (L8; no silent default)."""

    european: PricerSpec = PricerSpec("black_scholes")
    american: PricerSpec | None = None
    by_position: Mapping[str, PricerSpec] = field(default_factory=lambda: EMPTY)
    by_instrument: Mapping[str, PricerSpec] = field(default_factory=lambda: EMPTY)
    by_underlying: Mapping[str, PricerSpec] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        if not isinstance(self.european, PricerSpec):
            raise ValueError(f"PricingPolicy.european must be a PricerSpec, got "
                             f"{_short(self.european)}")
        if not self.european.is_callable and self.european.model in _AMERICAN_ONLY:
            raise ValueError(f"PricingPolicy.european: model {self.european.model!r} prices "
                             "american exercise only")
        if self.american is not None:
            if not isinstance(self.american, PricerSpec):
                raise ValueError(f"PricingPolicy.american must be a PricerSpec or None, got "
                                 f"{_short(self.american)}")
            if not self.american.is_callable and self.american.model in _EUROPEAN_ONLY:
                raise ValueError(f"PricingPolicy.american: model {self.american.model!r} prices "
                                 "European exercise only (use binomial, finite_difference, baw "
                                 "or bjs)")
        for name in ("by_position", "by_instrument", "by_underlying"):
            object.__setattr__(self, name, _spec_map(getattr(self, name), name))

    def _assign(self, book: Book) -> tuple[list[PricerSpec], np.ndarray, dict]:
        """(distinct specs, per-row index into them (-1 equity, -2 American without a spec),
        unmatched by_* keys {mapping name: sorted tuple}); never raises."""
        n = book.n
        opt = book.is_option
        style = book.style
        eu, am = opt & (style == "european"), opt & (style == "american")
        specs: list[PricerSpec] = []
        seen: dict[int, int] = {}

        def sid(spec: PricerSpec) -> int:
            key = id(spec)
            if key not in seen:
                seen[key] = len(specs)
                specs.append(spec)
            return seen[key]

        idx = np.full(n, -1, dtype=np.int64)
        if eu.any():
            idx[eu] = sid(self.european)
        if am.any():
            idx[am] = sid(self.american) if self.american is not None else -2
        rows = np.flatnonzero(opt)
        unmatched: dict[str, tuple[str, ...]] = {}
        for name, mapping, col in (("by_underlying", self.by_underlying, book.underlying_id),
                                   ("by_instrument", self.by_instrument, book.instrument_id),
                                   ("by_position", self.by_position, book.position_id)):
            if not mapping:
                continue
            used: set[str] = set()
            get = mapping.get
            for i, key in zip(rows.tolist(), col[rows].tolist()):
                s = get(key)
                if s is not None:
                    idx[i] = sid(s)
                    used.add(key)
            if len(used) < len(mapping):
                unmatched[name] = tuple(sorted(k for k in mapping if k not in used))
        order = ("by_position", "by_instrument", "by_underlying")
        return specs, idx, {k: unmatched[k] for k in order if k in unmatched}

    def unmatched_keys(self, book: Book) -> dict[str, tuple[str, ...]]:
        """The by_position / by_instrument / by_underlying keys that name no option row of
        ``book`` ({mapping name: sorted tuple of keys}; {} when every key routes a row). Such a
        spec prices nothing; a typo in a key would leave its rows on the default spec."""
        _require_book(book)
        return self._assign(book)[2]

    def restricted_to(self, book: Book) -> PricingPolicy:
        """This policy without the by_* keys that name no option row of ``book`` (an explicit
        way to price a book with a policy that covers a superset of it)."""
        um = self.unmatched_keys(book)
        if not um:
            return self
        keep = {}
        for name in ("by_position", "by_instrument", "by_underlying"):
            drop = set(um.get(name, ()))
            keep[name] = {k: v for k, v in getattr(self, name).items() if k not in drop}
        return PricingPolicy(european=self.european, american=self.american, **keep)

    def _resolve_index(self, book: Book) -> tuple[list[PricerSpec], np.ndarray, dict]:
        """(distinct specs, per-row index into them (-1 for equity rows), unmatched by_* keys);
        raises for an American row without a spec and for an exercise-style mismatch."""
        specs, idx, unmatched = self._assign(book)
        am = book.is_option & (book.style == "american")
        eu = book.is_option & (book.style == "european")
        pending = idx == -2
        if pending.any():
            raise ValueError("American option rows need an American engine: pass "
                             "PricingPolicy(american=PricerSpec('binomial' | 'finite_difference' "
                             "| 'baw' | 'bjs', ...)) or a by_position / by_instrument / "
                             "by_underlying spec (contract L8: no silent default); missing for "
                             f"{_ids(book, pending)}")
        for j, s in enumerate(specs):
            if s.is_callable:
                continue
            here = idx == j
            if s.model in _EUROPEAN_ONLY and (here & am).any():
                raise ValueError(f"model {s.model!r} prices European exercise only; it is "
                                 f"assigned to American rows {_ids(book, here & am)}")
            if s.model in _AMERICAN_ONLY and (here & eu).any():
                raise ValueError(f"model {s.model!r} prices American exercise only; it is "
                                 f"assigned to European rows {_ids(book, here & eu)}")
        return specs, idx, unmatched

    def resolve(self, book: Book) -> np.ndarray:
        """The PricerSpec of every row (object array (n,); None for equity rows). Raises for an
        American row without a spec and for a spec whose exercise style a row cannot take."""
        _require_book(book)
        specs, idx, _ = self._resolve_index(book)
        out = np.empty(book.n, dtype=object)
        for i, j in enumerate(idx.tolist()):
            out[i] = specs[j] if j >= 0 else None
        return out


_DEFAULT_POLICY = PricingPolicy()


# ============================================================================ BookPrices

@dataclass(frozen=True)
class BookPrices:
    """Per-position prices and Greeks of one book revaluation (arrays (..., n), trailing axis =
    positions; per-position label arrays (n,)). See the module docstring."""

    value: np.ndarray
    greeks: GreekVector | None
    greeks_missing: Mapping[str, np.ndarray] | None
    stderr: np.ndarray
    measure: np.ndarray
    model_id: np.ndarray
    vega_kind: np.ndarray
    vol_basis: np.ndarray
    flags: Mapping[str, np.ndarray]
    diagnostics: dict
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)


def _prices_units(fields: tuple[str, ...]) -> Mapping[str, str]:
    u = {"value": "price per unit of underlying (equity: the spot); measure per position",
         "stderr": "price units (Monte Carlo standard error; NaN for deterministic engines)",
         "rho_b": "dV/dr with b = r - q fixed: price units per 1.00 of r (ERRATA GV-02)"}
    for f in fields:
        u[f] = GREEK_UNITS[f]
    u["flags"] = "bool per cell: engine_error, dirac_cell (R2)"
    return MappingProxyType(u)


# ============================================================================ seeds (L12)

def resolve_book_seed(seed: Any) -> tuple[int, dict]:
    """The one non-negative int base of a call (contract L12) and its resolve info.

    int -> itself; numpy Generator -> int.from_bytes(gen.bytes(16), "little") (consumes 16
    bytes; info seed_from_generator); None -> fresh recorded entropy (info seed_drawn).
    """
    if isinstance(seed, np.random.Generator):
        return (int.from_bytes(seed.bytes(16), "little"),
                {"seed_drawn": False, "seed_from_generator": True})
    if seed is None:
        _, info = make_rng(None)
        return int(info["seed"]), {"seed_drawn": True, "seed_from_generator": False}
    _, info = make_rng(seed)                   # validates: bool, negative, float, str raise
    return int(info["seed"]), {"seed_drawn": False, "seed_from_generator": False}


def position_seed(base: int, position_id: str) -> int:
    """128-bit position seed: int.from_bytes(blake2b(f"{base}\\x1f{position_id}", 16), "little")."""
    digest = hashlib.blake2b(f"{base}\x1f{position_id}".encode("utf-8"), digest_size=16).digest()
    return int.from_bytes(digest, "little")


# ============================================================================ helpers

def _require_book(book: Any) -> None:
    if not isinstance(book, Book):
        raise ValueError(f"expected a dlab.exposure.book.Book, got {type(book).__name__}")


def _require_policy(policy: Any) -> None:
    if not isinstance(policy, PricingPolicy):
        raise ValueError(f"policy must be a PricingPolicy, got {type(policy).__name__}")


def _ids(book: Book, mask_rows: np.ndarray) -> str:
    rows = np.flatnonzero(mask_rows)
    shown = ", ".join(repr(x) for x in book.position_id[rows[:10]].tolist())
    more = f" (+{rows.size - 10} more)" if rows.size > 10 else ""
    return f"position_id {shown}{more}"


def _check_policy_keys(policy: PricingPolicy, book: Book) -> None:
    """Whole-book entry points (price_snapshot, exposure, translate): every by_* key of the policy
    must route at least one option row of ``book`` (contract §1.7 "unknown ids"; review
    R3-EXP-01). The sub-book building blocks (price_positions, snapshot_states) only record the
    unmatched keys in their diagnostics, because attribution prices held / closed / opened
    sub-books under the period's policy."""
    um = policy.unmatched_keys(book)
    if um:
        desc = "; ".join(f"{name} {list(keys[:10])}" + (f" (+{len(keys) - 10} more)"
                                                        if len(keys) > 10 else "")
                         for name, keys in um.items())
        raise ValueError(
            f"PricingPolicy keys name no option row of this book: {desc}. A key that matches "
            "nothing prices nothing, so a typo would leave its rows on the default spec (by_* "
            "specs apply to option rows only). Fix the ids, or pass policy.restricted_to(book) "
            "to price with a policy that deliberately covers a superset of the book")


#: what the derivative of each built-in vol basis is taken with respect to (unit texts, L11)
_BASIS_TEXT = {
    "bs_iv": "the per-contract Black-Scholes implied vol of the snapshot",
    "model:merton:sigma": ("the Merton diffusion vol params['sigma'] (a model parameter, not a "
                           "Black-Scholes implied vol; 'sigma' is its Phase-2 vega_kind label)"),
    "model:heston:sqrt_v0": ("the Heston spot vol sqrt(v0) (a model parameter, not a "
                             "Black-Scholes implied vol; ERRATA HP-28)"),
}


def vol_basis_text(vol_basis: str) -> str:
    """Plain-language text of what a sigma-derivative of rows with ``vol_basis`` differentiates
    (built-in bases; a callable's declared basis is named as such)."""
    return _BASIS_TEXT.get(vol_basis, f"the callable model's declared vol state {vol_basis!r}")


def _check_order(order: Any) -> int:
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) \
            or int(order) not in ORDER_FIELDS:
        raise ValueError(f"order must be 1, 2 or 3, got {_short(order)}")
    return int(order)


def _state(x: Any, name: str) -> np.ndarray:
    if x is None:
        raise ValueError(f"{name} must not be None (pass NaN to mark a missing value)")
    a = as_float_array(x, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input; NaN marks "
                         "a missing value and propagates)")
    return a


class _Run:
    """Mutable bookkeeping of one price_positions call (outputs, errors, warnings, seeds)."""

    def __init__(self, book: Book, m: int, cell_shape: tuple[int, ...], fields: tuple[str, ...],
                 greeks: bool, base: int):
        n = book.n
        self.book, self.cell_shape, self.fields, self.greeks, self.base = (
            book, cell_shape, fields, greeks, base)
        self.value = np.full((m, n), np.nan)
        self.stderr = np.full((m, n), np.nan)
        self.G = {f: np.full((m, n), np.nan) for f in fields}
        self.rho_b = np.full((m, n), np.nan)
        self.missing = {f: np.zeros(n, dtype=bool) for f in fields + ("rho_b",)}
        self.err = np.zeros((m, n), dtype=bool)
        self.errors: list[tuple[str, tuple[int, ...], str]] = []
        self.n_errors = 0
        self.warnings: list[tuple[str, str]] = []
        self.n_warnings = 0
        self.position_seeds: dict[str, int] = {}

    def cell(self, c: int) -> tuple[int, ...]:
        if not self.cell_shape:
            return ()
        return tuple(int(x) for x in np.unravel_index(int(c), self.cell_shape))

    def fail(self, c: int, p: int, message: str) -> None:
        self.value[c, p] = np.nan
        self.stderr[c, p] = np.nan
        for f in self.fields:
            self.G[f][c, p] = np.nan
        self.rho_b[c, p] = np.nan
        self.record_error(c, p, message)

    def record_error(self, c: int, p: int, message: str) -> None:
        if not self.err[c, p]:
            self.err[c, p] = True
            self.n_errors += 1
            if len(self.errors) < _MAX_ENTRIES:
                self.errors.append((str(self.book.position_id[p]), self.cell(c), message))

    def warn(self, p: int, message: Any) -> None:
        self.n_warnings += 1
        if len(self.warnings) < _MAX_ENTRIES:
            self.warnings.append((str(self.book.position_id[p]), str(message)))


def _isolate(fn: Callable[[np.ndarray], Any], k: int,
             fail: Callable[[int, str], None]) -> list[tuple[np.ndarray, Any]]:
    """fn on all k elements at once; on ValueError retry each element alone; ``fail(i, msg)``
    for each element that still raises. Returns [(element indices, result), ...]."""
    if k == 0:
        return []
    allk = np.arange(k)
    try:
        return [(allk, fn(allk))]
    except ValueError as exc:
        if k == 1:
            fail(0, str(exc))
            return []
    out = []
    for i in range(k):
        sel = np.array([i])
        try:
            out.append((sel, fn(sel)))
        except ValueError as exc:
            fail(i, str(exc))
    return out


def _flat(x: Any, k: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    if a.size == 1 and k > 1:
        a = np.full(k, a[0])
    return a


# ============================================================================ engines

def _price_bs(run: _Run, specs: list[PricerSpec], idx: np.ndarray, bs_ids: list[int],
              st: dict[str, np.ndarray], valid: np.ndarray, order: int) -> None:
    """The fast path: one bsm.price call over every black_scholes cell."""
    book = run.book
    rows = np.flatnonzero(np.isin(idx, bs_ids))
    ci, ri = np.nonzero(valid[:, rows])
    if ci.size == 0:
        return
    cols = rows[ri]
    S, T, r = st["S"][ci, cols], st["tau"][ci, cols], st["r"][ci, cols]
    sig, q = st["sig"][ci, cols], st["q"][ci, cols]
    K, right = book.strike[cols], book.right[cols]
    numerical = [j for j in bs_ids if specs[j].greeks == "numerical"]
    want = run.greeks and any(specs[j].greeks != "numerical" for j in bs_ids)

    def call(sel: np.ndarray) -> PricingResult:
        return _bsm.price(S[sel], K[sel], T[sel], r[sel], sig[sel], q[sel], right[sel],
                          greeks=want, order=order if want else 1)

    def fail(i: int, msg: str) -> None:
        run.fail(int(ci[i]), int(cols[i]), msg)

    for sel, res in _isolate(call, ci.size, fail):
        c, p = ci[sel], cols[sel]
        run.value[c, p] = _flat(res.price, sel.size)
        if want and res.greeks is not None:
            for f in run.fields:
                run.G[f][c, p] = _flat(getattr(res.greeks, f), sel.size)
            run.rho_b[c, p] = _flat(res.greeks.extras["rho_b"], sel.size)
    if run.greeks:
        for j in numerical:
            spec = specs[j]
            m_j = idx[cols] == j
            sub = np.flatnonzero(m_j & ~run.err[ci, cols])

            def ng(sel: np.ndarray, sub=sub, spec=spec) -> GreekVector:
                s = sub[sel]
                return numerical_greeks("black_scholes", S[s], K[s], T[s], r[s], sig[s], q[s],
                                        right[s], names=run.fields, bumps=spec.bumps)

            def nfail(i: int, msg: str, sub=sub) -> None:
                run.fail(int(ci[sub[i]]), int(cols[sub[i]]), msg)

            for sel, gv in _isolate(ng, sub.size, nfail):
                s = sub[sel]
                c, p = ci[s], cols[s]
                for f in run.fields:
                    run.G[f][c, p] = _flat(getattr(gv, f), s.size)
                run.rho_b[c, p] = _flat(gv.extras["rho_b"], s.size)


def _price_row(run: _Run, spec: PricerSpec, p: int, st: dict[str, np.ndarray],
               valid: np.ndarray, order: int) -> None:
    """Every non-fast-path engine for one position p over its valid cells."""
    book = run.book
    cells = np.flatnonzero(valid[:, p])
    k = cells.size
    if k == 0:
        return
    pid = str(book.position_id[p])
    pseed: int | None = None
    if spec.stochastic:
        pseed = position_seed(run.base, pid)
        run.position_seeds[pid] = pseed
    S, T, r = st["S"][cells, p], st["tau"][cells, p], st["r"][cells, p]
    sig, q = st["sig"][cells, p], st["q"][cells, p]
    K, right, style = float(book.strike[p]), str(book.right[p]), str(book.style[p])
    mult = float(book.multiplier[p])
    fields = run.fields
    mode = spec.greeks
    want_engine = run.greeks and mode != "numerical" and not spec.is_callable
    eparams = spec._engine_params()
    if pseed is not None:
        eparams["seed"] = pseed

    if spec.is_callable:
        fn = spec.model

        def engine(sel: np.ndarray) -> PricingResult:
            out = fn(S[sel], np.full(sel.size, K), T[sel], r[sel], sig[sel], q[sel], right,
                     **eparams)
            res = out if isinstance(out, PricingResult) else PricingResult(out)
            px = np.asarray(res.price, dtype=np.float64).reshape(-1)
            if px.size != sel.size:
                raise TypeError(f"callable model {spec.model_id!r} returned {px.size} prices "
                                f"for {sel.size} cells (it must broadcast 1-D arrays)")
            return res
        batched = True
    else:
        heston = spec.model == "heston"

        def engine(sel: np.ndarray) -> PricingResult:
            one = sel.size == 1

            def pick(a: np.ndarray) -> Any:
                return float(a[sel[0]]) if one else a[sel]

            opt = Option(right, K, pick(T), style, multiplier=mult)
            mkt = Market(pick(S), pick(r), div_yield=pick(q), sigma=None if heston else pick(sig))
            return _api.price(opt, mkt, model=spec.model, greeks=want_engine, **eparams)
        batched = spec.model in _BROADCASTING

    priced = np.zeros(k, dtype=bool)
    provided: set[str] | None = None

    def fail(i: int, msg: str) -> None:
        run.fail(int(cells[i]), p, msg)

    if batched:
        results = _isolate(engine, k, fail)
    else:
        results = []
        for i in range(k):
            sel = np.array([i])
            try:
                results.append((sel, engine(sel)))
            except ValueError as exc:
                fail(i, str(exc))
    for sel, res in results:
        c = cells[sel]
        run.value[c, p] = _flat(res.price, sel.size)
        if res.stderr is not None:
            run.stderr[c, p] = _flat(res.stderr, sel.size)
        priced[sel] = True
        for w in (res.diagnostics or {}).get("warnings", ()) or ():
            run.warn(p, w)
        if want_engine and res.greeks is not None:
            got = {f for f in fields if getattr(res.greeks, f) is not None}
            provided = got if provided is None else provided & got
            for f in got:
                run.G[f][c, p] = _flat(getattr(res.greeks, f), sel.size)
    if not run.greeks:
        return
    if provided is None:
        provided = set()
    if spec.is_callable:
        num = list(fields) if mode != "analytic" else []
    elif mode == "numerical":
        num = list(fields)
    elif mode == "auto":
        num = [f for f in fields if f not in provided]
    else:
        num = []
    have = set(num) | (provided if mode != "numerical" else set())
    for f in fields:
        if f not in have:
            run.missing[f][p] = True
            run.G[f][cells, p] = np.nan
    ok = np.flatnonzero(priced)
    if num and ok.size:
        model = spec.model
        if spec.is_callable and pseed is not None:
            model = functools.partial(spec.model, seed=pseed)
        nkw = spec._numerical_kwargs()

        def ng(sel: np.ndarray) -> GreekVector:
            s = ok[sel]
            return numerical_greeks(model, S[s], np.full(s.size, K), T[s], r[s], sig[s], q[s],
                                    right, style=None if spec.is_callable else style,
                                    names=tuple(num), bumps=spec.bumps,
                                    seed=DEFAULT_SEED if pseed is None else pseed,
                                    model_kwargs=nkw,
                                    vega_kind=spec.vega_kind if spec.is_callable else None)

        def nfail(i: int, msg: str) -> None:
            run.fail(int(cells[ok[i]]), p, msg)

        for sel, gv in _isolate(ng, ok.size, nfail):
            c = cells[ok[sel]]
            for f in num:
                run.G[f][c, p] = _flat(getattr(gv, f), sel.size)
    if "rho" in have and "epsilon" in have:
        run.rho_b[cells, p] = run.G["rho"][cells, p] + run.G["epsilon"][cells, p]
    else:
        run.missing["rho_b"][p] = True
        run.rho_b[cells, p] = np.nan


# ============================================================================ price_positions

def price_positions(book: Book, *, S: Any, tau: Any, r: Any, sigma: Any, q: Any,
                    policy: PricingPolicy = _DEFAULT_POLICY, greeks: bool = False,
                    order: int = 1, seed: Any = DEFAULT_SEED) -> BookPrices:
    """Revalue every position of ``book`` on market states broadcast to (..., n).

    S, tau, r, sigma, q broadcast to a common shape whose trailing axis is the n positions
    (scalars and (n,) arrays are the usual inputs; a leading cell axis gives scenarios). sigma
    is the per-contract BS IV, used by "bs_iv" rows only. ``seed`` is resolved once (L12). See
    the module docstring for dispatch, Greeks, failures and flags.
    """
    _require_book(book)
    _require_policy(policy)
    if not isinstance(greeks, (bool, np.bool_)):
        raise ValueError(f"greeks must be a bool, got {_short(greeks)}")
    greeks = bool(greeks)
    order = _check_order(order)
    if order > 1 and not greeks:
        raise ValueError("order > 1 selects higher-order Greeks and needs greeks=True")
    base, seed_info = resolve_book_seed(seed)
    n = book.n
    raw = {name: _state(x, name) for name, x in (("S", S), ("tau", tau), ("r", r),
                                                  ("sigma", sigma), ("q", q))}
    try:
        shape = np.broadcast_shapes(*(a.shape for a in raw.values()), (n,))
    except ValueError:
        raise ValueError(f"S, tau, r, sigma, q must broadcast to (..., n) with the trailing "
                         f"axis the n = {n} positions; got shapes "
                         f"{ {k: a.shape for k, a in raw.items()} }") from None
    if shape[-1] != n:
        raise ValueError(f"the trailing axis of S, tau, r, sigma, q must be the n = {n} "
                         f"positions; the inputs broadcast to {shape}")
    cell_shape = tuple(int(x) for x in shape[:-1])
    m = int(np.prod(cell_shape, dtype=np.int64)) if cell_shape else 1
    st = {name: np.broadcast_to(a, shape).reshape(m, n) for name, a in raw.items()}
    specs, idx, unmatched = policy._resolve_index(book)
    opt = book.is_option
    # ---- vol state per row (L4a)
    vb_tab = np.array([s.vol_basis for s in specs] + [""], dtype=object)
    vol_basis = vb_tab[np.where(idx >= 0, idx, len(specs))].astype(str)
    bs_rows = opt & (vol_basis == "bs_iv")
    sig = np.where(bs_rows[None, :], st["sigma"], np.nan)
    for j, s in enumerate(specs):
        if s.vol_basis != "bs_iv":
            sig[:, idx == j] = s.vol_state
    st["sig"] = sig
    # ---- validation (whole call, before any engine)
    with np.errstate(invalid="ignore"):
        bad = (st["S"] < 0.0).any(axis=0)
        if bad.any():
            raise ValueError(f"S must be >= 0 (NaN marks a missing value); negative for "
                             f"{_ids(book, bad)}")
        bad = ((st["tau"] < 0.0).any(axis=0)) & opt
        if bad.any():
            raise ValueError(f"tau must be >= 0 on option rows (route expired options before "
                             f"pricing); negative for {_ids(book, bad)}")
        bad = ((st["sigma"] < 0.0).any(axis=0)) & bs_rows
        if bad.any():
            raise ValueError(f"sigma (the BS implied vol) must be >= 0; negative for "
                             f"{_ids(book, bad)}")
    nan_opt = (np.isnan(st["S"]) | np.isnan(st["tau"]) | np.isnan(st["r"]) | np.isnan(st["q"])
               | np.isnan(sig))
    nanmask = np.where(opt[None, :], nan_opt, np.isnan(st["S"]))
    valid = ~nanmask
    fields = ORDER_FIELDS[order] if greeks else ()
    run = _Run(book, m, cell_shape, fields, greeks, base)
    # ---- equity rows: V = S, identity Greeks
    eq = np.flatnonzero(~opt)
    if eq.size:
        Se = st["S"][:, eq]
        ok = ~np.isnan(Se)
        run.value[:, eq] = Se
        for f in fields:
            run.G[f][:, eq] = np.where(ok, 1.0 if f == "delta" else 0.0, np.nan)
        run.rho_b[:, eq] = np.where(ok, 0.0, np.nan)
    # ---- option rows
    bs_ids = [j for j, s in enumerate(specs) if not s.is_callable and s.model == "black_scholes"]
    if bs_ids:
        _price_bs(run, specs, idx, bs_ids, st, valid, order)
    for j, s in enumerate(specs):
        if j in bs_ids:
            continue
        for p in np.flatnonzero(idx == j).tolist():
            _price_row(run, s, p, st, valid, order)
    # ---- flags: NaN from finite inputs -> engine_error; degenerate NaN Greek -> dirac_cell
    fin = valid & opt[None, :]
    vnan = fin & np.isnan(run.value) & ~run.err
    for c, p in zip(*np.nonzero(vnan)):
        run.record_error(int(c), int(p), "engine returned a NaN value from finite inputs")
    dirac = np.zeros((m, n), dtype=bool)
    if greeks:
        gnan = np.zeros((m, n), dtype=bool)
        for f in fields:
            gnan |= np.isnan(run.G[f]) & ~run.missing[f][None, :]
        gnan &= fin & ~run.err
        with np.errstate(invalid="ignore"):
            degenerate = (st["tau"] <= _TINY) | (sig <= _TINY)
        dirac = gnan & degenerate & ~np.isnan(run.value)
        gerr = gnan & ~dirac
        for c, p in zip(*np.nonzero(gerr)):
            names = [f for f in fields if np.isnan(run.G[f][c, p]) and not run.missing[f][p]]
            run.record_error(int(c), int(p), "engine returned NaN Greeks "
                             f"{names} from finite, non-degenerate inputs")
    # ---- labels per position
    out_shape = cell_shape + (n,)

    def lab(attr: str, eq_value: str) -> np.ndarray:
        tab = np.array([getattr(s, attr) for s in specs] + [eq_value], dtype=object)
        return tab[np.where(idx >= 0, idx, len(specs))].astype(str)

    vega_kind = lab("vega_kind", "")
    gv = None
    missing = None
    if greeks:
        kinds = sorted(set(vega_kind[opt].tolist()))
        common = kinds[0] if len(kinds) == 1 else "sigma"
        gv = GreekVector(**{f: run.G[f].reshape(out_shape) for f in fields},
                         extras={"rho_b": run.rho_b.reshape(out_shape)}, vega_kind=common)
        missing = MappingProxyType({f: run.missing[f] for f in fields + ("rho_b",)})
    diagnostics = {"seed": base, **seed_info, "crn": True,
                   "position_seeds": dict(run.position_seeds),
                   "engine_errors": list(run.errors), "n_engine_errors": run.n_errors,
                   "warnings": list(run.warnings), "n_warnings": run.n_warnings,
                   "greeks_order": order if greeks else None, "cell_shape": cell_shape,
                   "policy_unmatched_keys": unmatched}
    return BookPrices(
        value=run.value.reshape(out_shape), greeks=gv, greeks_missing=missing,
        stderr=run.stderr.reshape(out_shape), measure=lab("measure", "traded"),
        model_id=lab("model_id", "equity"), vega_kind=vega_kind, vol_basis=vol_basis,
        flags=MappingProxyType({"engine_error": run.err.reshape(out_shape),
                                "dirac_cell": dirac.reshape(out_shape)}),
        diagnostics=diagnostics, units=_prices_units(fields))


# ============================================================================ snapshots

def _lookup(mapping: Mapping[str, float], ids: np.ndarray, missing: str, field: str,
            key: str, hint: str, absent_out: list) -> np.ndarray:
    """Vectorized lookup on unique ids; absent ids raise (missing="raise") or give NaN and are
    listed in ``absent_out``."""
    uniq, inv = np.unique(ids, return_inverse=True)
    keys = uniq.tolist()
    absent = [u for u in keys if u not in mapping]
    if absent and missing == "raise":
        shown = ", ".join(repr(a) for a in absent[:10])
        more = f" (+{len(absent) - 10} more)" if len(absent) > 10 else ""
        raise ValueError(f"MarketSnapshot.{field} has no entry for {len(absent)} missing "
                         f"{key}(s): {shown}{more}{hint}")
    absent_out.extend(absent)
    vals = np.array([mapping.get(u, math.nan) for u in keys], dtype=np.float64)
    return vals[np.asarray(inv).ravel()]


def snapshot_states(book: Book, snapshot: MarketSnapshot, *,
                    policy: PricingPolicy = _DEFAULT_POLICY, tau_source: str = "auto",
                    missing: str = "raise", allow_stale_tau: bool = False) -> dict:
    """Market states of every row at ``snapshot``: S, tau, r, sigma, q (n,) float; tau_source,
    vol_basis (n,) str; diagnostics.

    S from the spot of every row's underlying; tau from ``book.tau_at(snapshot.as_of,
    tau_source=...)``; q = div_yield + borrow for option rows only (equity: NaN); sigma = the
    snapshot BS IV for option rows whose spec has vol_basis "bs_iv", the spec's vol state for
    model-parameter rows (their IVs are never read), NaN for equity. A missing key raises
    (``missing="raise"``) or gives NaN and is listed in ``diagnostics["missing"]``.

    Point in time (L1, L7; review R3-EXP-02): an option row whose tau resolves to its stored
    year fraction ("option.expiry") while its as_of differs from ``snapshot.as_of`` would be
    priced at a stale tau, so it raises, naming the rows, unless ``allow_stale_tau=True`` (an
    explicit opt-out). Rows with expiry_at are re-timed to the snapshot instant. Diagnostics:
    ``as_of_mismatch`` (rows whose as_of differs), ``stale_tau`` (rows priced at a stale stored
    fraction; non-empty only with the opt-out) and ``policy_unmatched_keys`` (by_* keys that
    route no option row; recorded, never raised here, because attribution prices sub-books).
    """
    _require_book(book)
    if not isinstance(snapshot, MarketSnapshot):
        raise ValueError(f"snapshot must be a dlab.core.MarketSnapshot, got "
                         f"{type(snapshot).__name__}")
    _require_policy(policy)
    if tau_source not in TAU_SOURCES:
        raise ValueError(f"tau_source must be one of {TAU_SOURCES}, got {_short(tau_source)}")
    if missing not in ("raise", "nan"):
        raise ValueError(f"missing must be 'raise' or 'nan', got {_short(missing)}")
    if not isinstance(allow_stale_tau, (bool, np.bool_)):
        raise ValueError(f"allow_stale_tau must be a bool, got {_short(allow_stale_tau)}")
    n = book.n
    specs, idx, unmatched = policy._resolve_index(book)
    opt = book.is_option
    tau, tsrc = book.tau_at(snapshot.as_of, tau_source=tau_source)
    mismatch = book.as_of != np.datetime64(snapshot.as_of, "us")
    stale = mismatch & opt & (tsrc == "option.expiry")
    if stale.any() and not allow_stale_tau:
        i = int(np.flatnonzero(stale)[0])
        raise ValueError(
            f"stale tau at {_ids(book, stale)}: its tau is the stored year fraction "
            f"(tau_source 'option.expiry') at book as_of {book.as_of[i]}, but the snapshot is at "
            f"as_of {snapshot.as_of}; pricing it there would use a stale tau. Set expiry_at on "
            "the option (tau_source 'auto' / 'expiry_at' re-times it), rebuild the book at the "
            "snapshot's as_of, or pass allow_stale_tau=True to accept it explicitly")
    absent: dict[str, list] = {"spot": [], "div_yield": [], "implied_vol": []}
    S = _lookup(snapshot.spot, book.underlying_id, missing, "spot", "underlying_id", "",
                absent["spot"])
    q = np.full(n, np.nan)
    rows = np.flatnonzero(opt)
    if rows.size:
        und = book.underlying_id[rows]
        hint = "; pass 0.0 explicitly for a non-dividend underlying (there is no default q)"
        dq = _lookup(snapshot.div_yield, und, missing, "div_yield", "underlying_id", hint,
                     absent["div_yield"])
        if snapshot.borrow:
            b = _lookup(snapshot.borrow, und, "nan", "borrow", "underlying_id", "", [])
            dq = dq + np.where(np.isnan(b), 0.0, b)
        q[rows] = dq
    vb_tab = np.array([s.vol_basis for s in specs] + [""], dtype=object)
    vol_basis = vb_tab[np.where(idx >= 0, idx, len(specs))].astype(str)
    sigma = np.full(n, np.nan)
    bs = np.flatnonzero(opt & (vol_basis == "bs_iv"))
    if bs.size:
        sigma[bs] = _lookup(snapshot.implied_vol, book.instrument_id[bs], missing,
                            "implied_vol", "instrument_id",
                            " (pass missing='nan' to get NaN instead)", absent["implied_vol"])
    for j, s in enumerate(specs):
        if s.vol_basis != "bs_iv":
            sigma[idx == j] = s.vol_state
    r = np.full(n, snapshot.rate)
    diagnostics = {"as_of": snapshot.as_of, "tau_source_requested": tau_source,
                   "missing": {k: v for k, v in absent.items() if v}, "source": snapshot.source,
                   "as_of_mismatch": book.position_id[mismatch].tolist(),
                   "stale_tau": book.position_id[stale].tolist(),
                   "policy_unmatched_keys": unmatched}
    return {"S": S, "tau": tau, "r": r, "sigma": sigma, "q": q, "tau_source": tsrc,
            "vol_basis": vol_basis, "diagnostics": diagnostics}


def price_snapshot(book: Book, snapshot: MarketSnapshot, *,
                   policy: PricingPolicy = _DEFAULT_POLICY, greeks: bool = False,
                   order: int = 1, seed: Any = DEFAULT_SEED,
                   tau_source: str = "auto") -> BookPrices:
    """``snapshot_states`` then ``price_positions`` (seed resolved once; missing inputs raise).

    A whole-book entry point: a policy by_* key that routes no option row of ``book`` raises
    (``PricingPolicy.restricted_to`` makes a superset policy explicit), and so does a stale
    stored tau (``snapshot_states``). ``diagnostics`` adds ``tau_source`` (n,), ``as_of``, the
    snapshot ``source``, ``as_of_mismatch`` and ``stale_tau``."""
    _require_book(book)
    _require_policy(policy)
    _check_policy_keys(policy, book)
    base, info = resolve_book_seed(seed)
    st = snapshot_states(book, snapshot, policy=policy, tau_source=tau_source)
    bp = price_positions(book, S=st["S"], tau=st["tau"], r=st["r"], sigma=st["sigma"],
                         q=st["q"], policy=policy, greeks=greeks, order=order, seed=base)
    diag = dict(bp.diagnostics)
    diag.update(info)
    diag["tau_source"] = st["tau_source"]
    diag["as_of"] = snapshot.as_of
    diag["snapshot_source"] = snapshot.source
    diag["as_of_mismatch"] = st["diagnostics"]["as_of_mismatch"]
    diag["stale_tau"] = st["diagnostics"]["stale_tau"]
    return dataclasses.replace(bp, diagnostics=diag)
