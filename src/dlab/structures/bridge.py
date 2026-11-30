"""A defined-outcome structure as a four-row ``dlab.exposure`` Book, priced by the Phase 3 adapter.

Purpose [X]
    Structures are books (contract S10, closing the Phase 3 L6 deferral): no new Instrument type.
    ``structure_book`` writes the four European legs of a ``SetStructure`` as Option rows sharing
    ``structure_id``; ``structure_policy`` / ``structure_snapshot`` give the Phase 3 policy and
    market snapshot of one ``PackagePricer``; ``price_structure`` prices the book with
    ``dlab.exposure.pricing.price_positions`` and returns the per-leg values, the blotter (with
    implied vols under the S7 rules), the package value, the opt-in raw package Greeks and the
    dollar Greeks of ``dlab.exposure.aggregation.aggregate``. This is the single place where the
    roll and the mark get blotter values, IVs and Greeks; the plug solve itself calls the pricer
    adapters directly (``structures.roll``).

Book rows (role order: deep, buffer_start, buffer_end, cap)
    position_id    f"{structure_id or 'structure'}:{role}"
    instrument_id  f"{underlying_id}-{YYYYMMDD}-{C|P}-{format(K, '.10g')}", the date being the UTC
                   date of ``expiry_instant`` (any expiry input type gives the same id; S4)
    quantity       side x contracts (contracts, signed); multiplier CONTRACT_MULTIPLIER; european
    fund_id, structure_id   from the structure (None -> the Book sentinels)
    clock "dates": expiry_at = expiry_instant, expiry = NaN (tau re-derived at as_of, L7);
    clock "term_years": expiry = T, expiry_at = None (a term-years book never carries a calendar
    expiry that disagrees with T).
    Clock guard on both clocks (ClockError "mismatch", within CLOCK_ATOL = 1e-12 years; a book
    stamped at the wrong instant would price a stale tau: stamped at the trade instant, the F5
    base value moves by -91,787.27 USD):
      dates       book.tau_at(as_of) = year_fraction(as_of, expiry_instant) must equal T on
                  every row;
      term_years  T must equal T_term - year_fraction(trade_instant, as_of), the structure's
                  own clock (the book's tau is T by construction, so its post-condition alone
                  could not fail); exact for Clock.as_of = trade_instant + t (us-rounded,
                  <= 1.6e-14 years), so it accepts every resolve_clock stamp.
    An as_of before the trade instant is not refused on either clock (T must then exceed
    T_term, as on the dates clock).

Equations
    V_i = price_positions(book, S = pricer.spot, tau = pricer.T, r, sigma_i, q)   per share
    sigma_i = pricer.leg_sigma(K_i, role=role_i) (bs_iv engines; read only by bs_iv rows)
    package value = math.fsum(side_i V_i)                         per share (per reference share)
    value_usd_i = side_i V_i contracts CONTRACT_MULTIPLIER         USD
    package Greek g = sum_i side_i g_i per share, field by field over GREEK_FIELDS plus
    extras["rho_b"] (other extras are dropped and listed); None stays None; NaN propagates
    dollar Greeks = aggregate(book, leg Greeks, ...).table("structure").display_net, restricted to
    DOLLAR_KEYS (display scaling lives in dlab.greeks.units only; never computed here)
    IV_i = implied_vol(V_i, S, K_i, T, r, q, right_i) with the S7 rule: iv None for the deep leg
    under every engine and whenever the code is low_vega / at_lower_bound or the value is NaN;
    iv_engine_code keeps the raw code; iv_code is "deep_leg_suppressed" for the deep leg.

Units
    Values, package value and raw Greeks per share (raw calculus, ``GREEK_UNITS``; vega names the
    engine's vega_kind: per 1.00 sigma, or per 1.00 sqrt(v0) for Heston, ERRATA HP-28); value_usd
    and dollar Greeks in USD per the ``dlab.greeks.units`` display texts ("dollar_greeks.<key>").

Measures
    Every value, IV and Greek carries the pricer's label ("Q", "Q-model:merton",
    "Q-model:heston"); an IV inverted from a model price inherits it (ERRATA GP-27). One pricer
    prices one structure, so labels never mix; the snapshot's spots are "traded" quotes
    (MarketSnapshot.MARK_MEASURE) and its implied_vol map holds BS IVs only (empty for
    model-parameter pricers, L4a).

Sources: Phase 4 interface contract §0.3 S7, S8, S10, §0.5, §3.1; Phase 3 contract L6, L7, L10,
    L11, §13 (per-object path deferred to P4 structures); SPEC_DEFINED_OUTCOME_STRUCTURES §3.6
    (dollarization), §5.5 (dollar aggregation to be lifted into the exposure engine); catalog
    DO.C10, DO.C12; ERRATA DO-22 (no gamma_usd: gamma_pnl_1pct / cash_gamma_1pct), GP-27 (IV
    labels), HP-28 (Heston sqrt(v0) vega), DO-05 / DO-25 (F5 numbers).

Limitations
    * One pricer per structure: a book mixing vol bases is refused by ``aggregate`` (L11).
    * The pricer is duck-typed against the ``PackagePricer`` protocol attributes this module
      reads (``structures.pricing`` is not imported); its measure / model_id / vega_kind /
      vol_basis must equal what ``price_positions`` reports for ``pricer_spec()``, else
      ValueError.
    * An engine failure on one leg gives NaN (value, IV None, Greeks) and is listed in
      ``diagnostics["engine_errors"]``; ``price_structure`` does not raise on it (callers such as
      the roll post-check do).
    * The structure is priced at the pricer's market (spot, r, q, T); the snapshot carries one
      flat rate and a continuous q (discrete dividends deferred, contract §14).
    * ``structure_snapshot`` carries no T (tau comes from the Book), so it has no clock check of
      its own; pair it with ``structure_book`` at the same as_of (as ``structures.scenarios``
      does).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.daycount import to_utc_instant, year_fraction
from ..core.instruments import check_id
from ..core.result import GREEK_FIELDS, GreekVector
from ..core.snapshot import MarketSnapshot
from ..exposure.aggregation import Exposure, aggregate
from ..exposure.book import Book
from ..exposure.pricing import BookPrices, PricerSpec, PricingPolicy, price_positions
from ..greeks.units import ConventionSet
from ..vol.implied import implied_vol
from ._schema import (
    CLOCK_ATOL,
    CONTRACT_MULTIPLIER,
    DOLLAR_KEYS,
    EMPTY,
    IV_CODE_DEEP_SUPPRESSED,
    LEG_ROLES,
    UNITS,
    ClockError,
)
from .definitions import LegRow, SetStructure, _greek_units, _measure, _real

__all__ = ["structure_book", "structure_policy", "structure_snapshot", "price_structure",
           "StructurePricing"]

_STRUCTURE_LEVEL: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {"structure": ("fund_id", "structure_id")})
_PRICER_ATTRS = ("name", "kind", "spot", "r", "q", "T", "measure", "model_id", "vega_kind",
                 "vol_basis", "leg_sigma", "pricer_spec")
_NO_IV_CODES = ("low_vega", "at_lower_bound")
_LABELS = ("measure", "model_id", "vega_kind", "vol_basis")


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _require_structure(structure: Any) -> None:
    if not isinstance(structure, SetStructure):
        raise ValueError(f"structure must be a dlab.structures SetStructure, got "
                         f"{type(structure).__name__}")


def _require_pricer(pricer: Any) -> None:
    missing = [a for a in _PRICER_ATTRS if not hasattr(pricer, a)]
    if missing:
        raise ValueError(f"pricer must satisfy the PackagePricer protocol; "
                         f"{type(pricer).__name__} lacks {missing}")
    _real(pricer.spot, "pricer.spot", lo=0.0, lo_open=True)
    _real(pricer.r, "pricer.r")
    _real(pricer.q, "pricer.q")
    _real(pricer.T, "pricer.T", lo=0.0)


def _instrument_ids(structure: SetStructure) -> list[str]:
    ymd = np.datetime_as_string(structure.expiry_instant, unit="D").replace("-", "")
    ids = []
    for leg in structure.legs:
        iid = f"{structure.underlying_id}-{ymd}-{'C' if leg.right == 'call' else 'P'}-" \
              f"{format(leg.strike, '.10g')}"
        ids.append(check_id(iid, "instrument_id", required=True))
    return ids


def _position_ids(structure: SetStructure) -> list[str]:
    head = structure.structure_id or "structure"
    return [check_id(f"{head}:{role}", "position_id", required=True) for role in LEG_ROLES]


def _leg_sigmas(structure: SetStructure, pricer: Any) -> np.ndarray:
    """(4,) sigma per leg from ``pricer.leg_sigma(K_i, role=role_i)`` (NaN for model params)."""
    out = np.empty(4)
    for i, leg in enumerate(structure.legs):
        v = np.asarray(pricer.leg_sigma(leg.strike, role=leg.role), dtype=float)
        if v.size != 1:
            raise ValueError(f"pricer.leg_sigma({leg.strike!r}) must return one sigma for a "
                             f"scalar strike (R1), got shape {v.shape}")
        out[i] = float(v.reshape(-1)[0])
    return out


def _signed_sum(sides: np.ndarray, x: Any) -> float:
    """sum_i side_i x_i over the four legs: math.fsum when finite, else NaN / inf propagate."""
    terms = np.asarray(sides, dtype=float) * np.asarray(x, dtype=float).reshape(4)
    if np.all(np.isfinite(terms)):
        return math.fsum(terms.tolist())
    with np.errstate(invalid="ignore"):
        return float(np.sum(terms))


def _package_greeks(g: GreekVector, sides: np.ndarray) -> tuple[GreekVector, tuple[str, ...]]:
    fields = {f: (None if getattr(g, f) is None else _signed_sum(sides, getattr(g, f)))
              for f in GREEK_FIELDS}
    extras: dict[str, Any] = {}
    dropped = []
    for k, v in g.extras.items():
        if k == "rho_b":
            extras["rho_b"] = None if v is None else _signed_sum(sides, v)
        else:
            dropped.append(k)
    return GreekVector(extras=extras, vega_kind=g.vega_kind, **fields), tuple(sorted(dropped))


def _dollar_greeks(exposure: Exposure) -> tuple[Mapping[str, float], tuple[str, ...]]:
    t = exposure.table("structure")
    if t.labels.shape[0] != 1:                                  # one fund / structure group
        raise ValueError(f"a structure book must form one ('fund_id', 'structure_id') group, "
                         f"got {t.labels.shape[0]}")
    out: dict[str, float] = {}
    missing = []
    for k in DOLLAR_KEYS:
        if k not in t.display_net:
            continue
        v = t.display_net[k]
        val = math.nan if v is None else float(np.asarray(v, dtype=float).reshape(-1)[0])
        if math.isnan(val):
            missing.append(k)
        out[k] = val
    return MappingProxyType(out), tuple(missing)


def _labels(prices: BookPrices, pricer: Any) -> dict[str, str]:
    """The pricer's labels as reported by price_positions (one pricer: one value each); they must
    equal the adapter's own attributes (contract §5.1)."""
    out = {}
    for name in _LABELS:
        col = np.asarray(getattr(prices, name)).reshape(-1)
        values = sorted(set(col.tolist()))
        if len(values) != 1:
            raise ValueError(f"price_positions reported mixed {name} {values} for one structure")
        got = values[0]
        if got != getattr(pricer, name):
            raise ValueError(f"pricer.{name} {getattr(pricer, name)!r} disagrees with what "
                             f"price_positions reports for its pricer_spec() ({got!r}); an "
                             "adapter's labels must equal its spec's (contract §5.1)")
        out[name] = str(got)
    return out


def _blotter(structure: SetStructure, values: np.ndarray, sigmas: np.ndarray, pricer: Any,
             labels: Mapping[str, str]) -> tuple[tuple[LegRow, ...], tuple[str, ...]]:
    iv, info = implied_vol(values, pricer.spot, structure.strikes, pricer.T, pricer.r, pricer.q,
                           structure.rights, return_info=True)
    iv = np.asarray(iv, dtype=float).reshape(4)
    codes = tuple(str(c) for c in np.asarray(info["code"]).reshape(4).tolist())
    bs_iv = labels["vol_basis"] == "bs_iv"
    L, ref = structure.level, structure.reference
    rows = []
    for i, leg in enumerate(structure.legs):
        deep = leg.role == "deep"
        keep = not deep and codes[i] not in _NO_IV_CODES and math.isfinite(iv[i]) \
            and math.isfinite(values[i])
        rows.append(LegRow(
            role=leg.role, strike=leg.strike, right=leg.right, side=leg.side,
            ratio_vs_level=leg.strike / L, ratio_vs_reference=leg.strike / ref,
            price=float(values[i]), vol_input=float(sigmas[i]) if bs_iv else math.nan,
            iv=float(iv[i]) if keep else None,
            iv_code=IV_CODE_DEEP_SUPPRESSED if deep else codes[i], iv_engine_code=codes[i],
            value_usd=leg.side * float(values[i]) * structure.contracts * CONTRACT_MULTIPLIER,
            measure=labels["measure"], model_id=labels["model_id"]))
    return tuple(rows), codes


# --------------------------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------------------------- #
def structure_book(structure: SetStructure, *, as_of: Any, T: float) -> Book:
    """The structure as a four-row Book at the UTC instant ``as_of`` (Clock.as_of; an instant is
    required, never re-derived here) with remaining term ``T`` (the pricer's T). See the module
    docstring for the rows and the clocks; a ``T`` that differs from the structure's remaining
    term at ``as_of`` by more than CLOCK_ATOL raises ClockError (kind "mismatch") on both clocks
    (dates: the book's tau at as_of; term_years: T_term - year_fraction(trade_instant, as_of))."""
    _require_structure(structure)
    when = to_utc_instant(as_of, "as_of")
    T = _real(T, "T (remaining years)", lo=0.0)
    T_term, clock = structure.term()
    if clock == "dates":
        expiry, expiry_at = math.nan, structure.expiry_instant
    else:
        # the book carries expiry = T, so its tau equals T at every as_of and the post-condition
        # below cannot catch a stale T: check T against the structure's own clock here
        t = float(year_fraction(structure.trade_instant, when, allow_negative=True))
        if not abs(T - (T_term - t)) <= CLOCK_ATOL:
            raise ClockError(kind="mismatch", clock=clock,
                             values={"T": T, "T_remaining": T_term - t, "T_term": T_term,
                                     "t_elapsed": t, "as_of": when,
                                     "trade_instant": structure.trade_instant})
        expiry, expiry_at = T, None
    book = Book.from_arrays(
        position_id=_position_ids(structure), instrument_id=_instrument_ids(structure),
        underlying_id=structure.underlying_id,
        quantity=(structure.sides * structure.contracts).astype(float), as_of=when,
        kind="option", right=structure.rights, style="european", strike=structure.strikes,
        expiry=expiry, expiry_at=expiry_at, multiplier=CONTRACT_MULTIPLIER,
        fund_id=structure.fund_id, structure_id=structure.structure_id)
    tau, src = book.tau_at(when)
    if not np.all(np.abs(tau - T) <= CLOCK_ATOL):
        i = int(np.argmax(np.abs(tau - T)))
        raise ClockError(kind="mismatch", clock=clock,
                         values={"T": T, "book_tau": float(tau[i]), "tau_source": str(src[i]),
                                 "as_of": when, "expiry_instant": structure.expiry_instant,
                                 "trade_instant": structure.trade_instant})
    return book


def structure_policy(pricer: Any) -> PricingPolicy:
    """``PricingPolicy(european=pricer.pricer_spec())``: every leg priced by the one pricer."""
    if not hasattr(pricer, "pricer_spec"):
        raise ValueError(f"pricer must provide pricer_spec() (PackagePricer protocol), got "
                         f"{type(pricer).__name__}")
    spec = pricer.pricer_spec()
    if not isinstance(spec, PricerSpec):
        raise ValueError(f"pricer.pricer_spec() must return a dlab.exposure PricerSpec, got "
                         f"{type(spec).__name__}")
    return PricingPolicy(european=spec)


def structure_snapshot(structure: SetStructure, pricer: Any, *, as_of: Any,
                       source: str = "dlab.structures") -> MarketSnapshot:
    """The Phase 3 MarketSnapshot of the pricer's market at ``as_of``: spot {u: pricer.spot},
    rate pricer.r, div_yield {u: pricer.q}, and implied_vol {instrument_id_i: sigma_i} when the
    pricer's vol_basis is "bs_iv" (empty for model-parameter pricers, L4a)."""
    _require_structure(structure)
    _require_pricer(pricer)
    u = structure.underlying_id
    iv: dict[str, float] = {}
    if pricer.vol_basis == "bs_iv":
        iv = dict(zip(_instrument_ids(structure), _leg_sigmas(structure, pricer).tolist()))
    return MarketSnapshot(as_of=to_utc_instant(as_of, "as_of"), spot={u: float(pricer.spot)},
                          rate=float(pricer.r), div_yield={u: float(pricer.q)}, implied_vol=iv,
                          source=source)


def price_structure(structure: SetStructure, pricer: Any, *, as_of: Any, greeks: bool = False,
                    order: int = 1, conventions: ConventionSet = ConventionSet()
                    ) -> StructurePricing:
    """Price the structure's four-row Book with one pricer at ``as_of`` (module docstring).

    ``price_positions(book, S=pricer.spot, tau=pricer.T, r=pricer.r, sigma=[leg sigmas],
    q=pricer.q, policy=structure_policy(pricer), greeks, order)``; IVs with the S7 rule; with
    ``greeks=True`` the raw package Greeks (per share) and the dollar Greeks of
    ``aggregate(..., levels={"structure": ("fund_id", "structure_id")}, conventions)``.
    """
    _require_structure(structure)
    _require_pricer(pricer)
    if not isinstance(conventions, ConventionSet):
        raise ValueError(f"conventions must be a dlab.greeks.units.ConventionSet, got "
                         f"{_short(conventions)}")
    T = float(pricer.T)
    book = structure_book(structure, as_of=as_of, T=T)
    sigmas = _leg_sigmas(structure, pricer)
    policy = structure_policy(pricer)
    prices = price_positions(book, S=float(pricer.spot), tau=T, r=float(pricer.r), sigma=sigmas,
                             q=float(pricer.q), policy=policy, greeks=greeks, order=order)
    labels = _labels(prices, pricer)
    sides = structure.sides
    values = np.array(prices.value, dtype=float).reshape(4)
    package_value = _signed_sum(sides, values)
    blotter, codes = _blotter(structure, values, sigmas, pricer, labels)
    pkg, dropped = None, ()
    exposure, dollar, missing = None, None, ()
    if greeks:
        pkg, dropped = _package_greeks(prices.greeks, sides)
        exposure = aggregate(book, prices.greeks, spot=float(pricer.spot),
                             measure=prices.measure, vega_kind=prices.vega_kind,
                             vol_basis=prices.vol_basis, levels=_STRUCTURE_LEVEL,
                             conventions=conventions)
        dollar, missing = _dollar_greeks(exposure)
    tau, src = book.tau_at(book.as_of[0])
    diagnostics = {
        "pricer_name": pricer.name, "pricer_kind": pricer.kind, "as_of": book.as_of[0],
        "T": T, "clock": structure.term()[1], "tau_source": tuple(src.tolist()),
        "leg_sigmas": tuple(sigmas.tolist()), "iv_engine_codes": codes,
        "engine_errors": list(prices.diagnostics.get("engine_errors", [])),
        "n_engine_errors": prices.diagnostics.get("n_engine_errors", 0),
        "engine_error": tuple(np.asarray(prices.flags["engine_error"]).reshape(4).tolist()),
        "dirac_cell": tuple(np.asarray(prices.flags["dirac_cell"]).reshape(4).tolist()),
        "greeks_missing": (None if prices.greeks_missing is None else
                           {k: tuple(np.asarray(v).tolist())
                            for k, v in prices.greeks_missing.items()}),
        "dropped_extras": dropped, "missing_dollar_keys": missing,
    }
    return StructurePricing(
        book=book, prices=prices, values=values, blotter=blotter, package_value=package_value,
        package_greeks=pkg, exposure=exposure, dollar_greeks=dollar, measure=labels["measure"],
        model_id=labels["model_id"], vega_kind=labels["vega_kind"],
        vol_basis=labels["vol_basis"],
        units=_pricing_units(labels["vega_kind"], labels["vol_basis"], conventions),
        diagnostics=diagnostics)


def _pricing_units(vega_kind: str, vol_basis: str, conventions: ConventionSet
                   ) -> dict[str, str]:
    u = {
        "values": f"{UNITS['price']}: per-leg engine values in role order (unsigned)",
        "package_value": f"{UNITS['price']}: math.fsum(side_i x value_i)",
        "blotter": "per-leg LegRow (units on each row)",
        "book": "dlab.exposure Book: four option rows, quantity in signed contracts",
        "prices": "dlab.exposure.pricing.BookPrices: value and Greeks per unit of underlying",
        "exposure": "dlab.exposure Exposure (level 'structure'); see its own units",
    }
    u.update(_greek_units(vega_kind, vol_basis, conventions))
    u["package_greeks"] = u.pop("greeks")
    return u


# --------------------------------------------------------------------------------------------- #
# result
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class StructurePricing:
    """One Book-path pricing of a structure (``price_structure``): leg values (4,) per share,
    blotter, package value, opt-in raw package Greeks and dollar Greeks, the Book, its
    BookPrices and the Exposure, with the pricer's labels (single ``measure``)."""

    book: Book
    prices: BookPrices
    values: np.ndarray
    blotter: tuple[LegRow, ...]
    package_value: float
    package_greeks: GreekVector | None
    exposure: Exposure | None
    dollar_greeks: Mapping[str, float] | None
    measure: str
    model_id: str
    vega_kind: str
    vol_basis: str
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        if not isinstance(self.book, Book) or not isinstance(self.prices, BookPrices):
            raise ValueError("StructurePricing needs a dlab.exposure Book and BookPrices")
        values = np.array(self.values, dtype=float)
        if values.shape != (4,):
            raise ValueError(f"StructurePricing.values must have shape (4,) (role order), got "
                             f"{values.shape}")
        values.flags.writeable = False
        put(self, "values", values)
        rows = tuple(self.blotter)
        if len(rows) != 4 or not all(isinstance(r, LegRow) for r in rows):
            raise ValueError("StructurePricing.blotter must hold four LegRow objects")
        put(self, "blotter", rows)
        v = self.package_value
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer,
                                                                 np.floating)):
            raise ValueError(f"StructurePricing.package_value must be a number, got {_short(v)}")
        put(self, "package_value", float(v))
        if self.package_greeks is not None and not isinstance(self.package_greeks, GreekVector):
            raise ValueError("StructurePricing.package_greeks must be a GreekVector or None")
        if self.exposure is not None and not isinstance(self.exposure, Exposure):
            raise ValueError("StructurePricing.exposure must be an Exposure or None")
        if self.dollar_greeks is not None:
            put(self, "dollar_greeks", MappingProxyType(
                {str(k): float(x) for k, x in dict(self.dollar_greeks).items()}))
        put(self, "measure", _measure(self.measure, "StructurePricing.measure"))
        for name in ("model_id", "vega_kind", "vol_basis"):
            x = getattr(self, name)
            if not (isinstance(x, str) and x):
                raise ValueError(f"StructurePricing.{name} must be a non-empty string, got "
                                 f"{_short(x)}")
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))
