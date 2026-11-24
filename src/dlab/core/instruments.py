"""Instrument layer: ``Option``, ``Equity``, the ``Instrument`` protocol and ``Position``.

Purpose
    ``Option`` is an immutable vanilla contract description (right, strike, expiry in years,
    exercise style, contract multiplier) that Phase 3 extends with keyword-only identity and
    calendar fields: ``instrument_id``, ``underlying_id`` and ``expiry_at`` (the expiry instant,
    UTC). ``Equity`` is a share position's instrument. Both satisfy the ``Instrument`` protocol
    (``underlying_id``, ``multiplier``, ``revalue(snapshot, ...)``), the per-object revaluation
    interface against a ``dlab.core.snapshot.MarketSnapshot``. ``Position`` is a signed holding;
    it is unchanged (contract L6: ids live on ``dlab.data.BookRow`` and the columnar
    ``dlab.exposure.book.Book``, not on Position).

Equations
    tau(t) = year_fraction(t, expiry_at)            ACT/365F calendar years (conventions §1, L1/L7);
                                                     negative after the expiry instant.
    Option.at(t) = Option with expiry = tau(t)      the year fraction every dlab pricer reads.
    Equity value V = S (per share); Greeks are the identities delta = 1, every other field 0, so the
    P&L of E = n M shares over a period is exactly E dS (dividends only through an explicit cash
    line; SPEC_GREEK_PNL §3.9).

Units
    strike, value: currency per unit of underlying (per share); expiry, tau: years (ACT/365F);
    multiplier: units of underlying per contract (100 for listed US equity options, 1 for shares);
    expiry_at: a UTC instant stored as ``numpy.datetime64[us]``.

Validation (``__post_init__``; docs/conventions.md §5)
    Option: right in {call, put}; style in {european, american}; strike and expiry are required
    (None, or a None element in a list, raises: it would otherwise become a silent NaN); strike
    K > 0 and expiry T >= 0 elementwise (scalars or arrays; NaN is accepted and propagates to NaN
    prices); multiplier finite and > 0. Every message starts with "invalid Option: <field>".
    D-inf (Phase 2): +/-inf strike or expiry raises ("invalid Option: strike: strike K must be
    finite or NaN ..."); a non-numeric strike / expiry raises a named ValueError (via
    ``check_lognormal_inputs``) and a non-numeric multiplier the multiplier message.
    Ids (``check_id``; Option, Equity, BookRow, TradeRow): None where optional, else a non-empty
    str without leading or trailing whitespace that does not start with "<" (reserved for the
    sentinels "<unstructured>", "<no fund>" and "<cash>").
    ``expiry_at``: None, or one UTC instant (tz-aware or naive datetime, a datetime64 finer than a
    day, or an ISO string with a time of day) parsed by ``dlab.core.daycount.to_utc_instant``; a
    date-only value raises ("expiry_at must include a time of day (UTC) ..."), and so do NaT and
    non-dates. ``expiry`` and ``expiry_at`` are not cross-checked (expiry is tau at an as_of the
    Option does not know; it may be NaN when expiry_at is set).
    Equity: ``underlying_id`` required (id rule); multiplier a finite real > 0 (bools refused).

Revaluation (``revalue(snapshot, *, model, greeks, **params) -> PricingResult``)
    Option: requires both ids. tau = ``tau_at(snapshot.as_of)`` when ``expiry_at`` is set, else
    ``self.expiry`` (``diagnostics["tau_source"]`` is "expiry_at" or "option.expiry"); tau < 0
    raises. Then ``dlab.api.price(at-tau option, snapshot.market_for(self, sigma=sigma), model,
    greeks, **params)`` with the volatility state of contract §1.7 / L4a:
        black_scholes, binomial, finite_difference, baw, bjs, monte_carlo -> the snapshot BS IV
            ``implied_vol[instrument_id]`` (missing raises naming the id; a ``sigma`` param raises);
        merton  -> the diffusion sigma ``params["sigma"]`` (required, finite, >= 0; removed from the
            forwarded params); the snapshot IV is neither required nor read;
        heston  -> no sigma (v0 stays in params; a ``sigma`` param raises); the snapshot IV is
            neither required nor read.
    Equity: model in {None, "equity"} and no params; price = ``snapshot.spot_of(underlying_id)``
    (NaN propagates, a missing key raises); ``measure="traded"``, ``model_id="equity"``,
    ``stderr=None``; with ``greeks=True`` a fresh GreekVector of real zeros (delta = 1,
    ``extras["rho_b"] = 0``).

Sources: IMPLEMENTATION_PLAN §1.2 ("Option/Market validation"), §2.2 (``instruments.py``), §4
    Phase 3 bullet 1; Phase 3 interface contract §0.2 (L1, L4a, L6, L7), §1.1-§1.3, §1.7 (vol-state table);
    SPEC_GREEK_PNL_ATTRIBUTION §3.9 (equity P&L = E dS), §5.2 (Instrument / Position schema);
    specs/COMPONENT_CATALOG.md GP.C04; ERRATA GP stale-claims table ("Option needs to gain a
    multiplier": false, it already exists) and GP reader flag on the Instrument conventions (dlab
    keeps right "call"/"put" and a year-fraction expiry; the date lives in ``expiry_at``), HP-28
    (a BS-IV move has no meaning for Heston's sqrt(v0)), GP-27 (equity values and marks are
    "traded"); Phase 2 interface contract §1 (D-inf), §9.

Limitations
    * An array strike is priced by every model; an array expiry only by the broadcasting models
      (black_scholes, binomial, finite_difference). ``tau_at`` / ``at`` / ``revalue`` take one
      as_of instant (a scalar tau).
    * ``Option.revalue`` takes ``dlab.api`` model names only; callables and numerical Greeks go
      through the book adapter ``dlab.exposure.pricing`` (PricerSpec / PricingPolicy).
    * Model parameters (Merton sigma, Heston v0) are per call: there is no recalibration between
      snapshots (GP.C20 -> P7).
    * The protocol is the per-object interface only; book-level exposure and attribution cover
      Option and Equity (``INSTRUMENT_TYPES``), other instruments wait for P4 structures (L6).
    * ``Position`` carries no ids or measure metadata (L6, owner question §14 #11).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

import numpy as np

from .._util.arrays import as_float_array
from .._util.validate import check_lognormal_inputs, check_right, check_style
from .daycount import to_utc_instant, year_fraction
from .market import _check_not_none
from .result import GreekVector, PricingResult

if TYPE_CHECKING:                       # pragma: no cover
    from .snapshot import MarketSnapshot

__all__ = ["Option", "Equity", "Position", "Instrument", "INSTRUMENT_TYPES", "check_id",
           "RESERVED_ID_PREFIX", "SNAPSHOT_IV_MODELS"]

Right = Literal["call", "put"]
Style = Literal["european", "american"]

#: ids starting with this prefix are reserved for sentinels: "<unstructured>", "<no fund>", "<cash>"
RESERVED_ID_PREFIX = "<"
#: dlab.api models whose volatility is the snapshot's per-contract BS implied vol (contract §1.7)
SNAPSHOT_IV_MODELS = ("black_scholes", "binomial", "finite_difference", "baw", "bjs",
                      "monte_carlo")
_PARAM_VOL_MODELS = ("merton", "heston")


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def check_id(value: Any, name: str, *, required: bool = False) -> str | None:
    """Validate one id: None (when not ``required``) or a non-empty str without leading or trailing
    whitespace that does not start with "<" (reserved for sentinels). Returns the value; raises
    ValueError naming ``name`` otherwise."""
    if value is None and not required:
        return None
    if (isinstance(value, str) and value and value == value.strip()
            and not value.startswith(RESERVED_ID_PREFIX)):
        return value
    raise ValueError(
        f"{name} must be a non-empty string without leading or trailing whitespace that does not "
        f"start with '{RESERVED_ID_PREFIX}' (reserved for sentinels such as '<cash>')"
        f"{'' if required else ' or None'}, got {_short(value)}")


def _option_check(label: str, check, *args, **kwargs) -> None:
    """Run a shared validator; re-raise its ValueError as 'invalid Option: <label><message>'."""
    try:
        check(*args, **kwargs)
    except ValueError as exc:
        raise ValueError(f"invalid Option: {label}{exc}") from None


def _check_snapshot(snapshot: Any, who: str) -> None:
    from .snapshot import MarketSnapshot

    if not isinstance(snapshot, MarketSnapshot):
        raise ValueError(f"{who} needs a dlab.core.MarketSnapshot, got {type(snapshot).__name__}")


@dataclass(frozen=True, slots=True)
class Option:
    right: Right
    strike: float | np.ndarray
    expiry: float | np.ndarray  # years (tau at the valuation instant)
    style: Style = "european"
    multiplier: float = 100.0
    _: KW_ONLY
    instrument_id: str | None = None
    underlying_id: str | None = None
    expiry_at: Any = None       # UTC instant -> numpy.datetime64[us], or None

    def __post_init__(self) -> None:
        _option_check("", check_right, self.right)    # message starts "right must be ..."
        _option_check("", check_style, self.style)    # message starts "style must be ..."
        _check_not_none("invalid Option: ", strike=self.strike, expiry=self.expiry)
        _option_check("strike: ", check_lognormal_inputs, K=self.strike)
        _option_check("expiry: ", check_lognormal_inputs, T=self.expiry)
        msg = ("invalid Option: multiplier must be a finite positive scalar, "
               f"got {self.multiplier!r}")
        try:
            m = as_float_array(self.multiplier, "multiplier")
        except ValueError:
            raise ValueError(msg) from None
        if m.ndim != 0 or not (np.isfinite(m) and m > 0.0):
            raise ValueError(msg)
        _option_check("", check_id, self.instrument_id, "instrument_id")
        _option_check("", check_id, self.underlying_id, "underlying_id")
        if self.expiry_at is not None:
            try:
                at = to_utc_instant(self.expiry_at, "expiry_at")
            except ValueError as exc:
                raise ValueError(f"invalid Option: {exc}") from None
            object.__setattr__(self, "expiry_at", at)

    def _with_ids(self, instrument_id: str | None, underlying_id: str | None) -> "Option":
        """Copy with new ids, validating only the ids (every other field was validated when this
        Option was built). Equivalent to ``dataclasses.replace(self, instrument_id=...,
        underlying_id=...)`` without re-running the full ``__post_init__`` (about 70 us per
        option; ``BookRow.resolved_instrument`` calls this once per row)."""
        _option_check("", check_id, instrument_id, "instrument_id")
        _option_check("", check_id, underlying_id, "underlying_id")
        new = object.__new__(Option)
        for name in _OPTION_FIELDS:
            object.__setattr__(new, name, getattr(self, name))
        object.__setattr__(new, "instrument_id", instrument_id)
        object.__setattr__(new, "underlying_id", underlying_id)
        return new

    # ------------------------------------------------------------------ calendar
    def tau_at(self, as_of: Any) -> float:
        """Year fraction (ACT/365F) from ``as_of`` (a UTC instant) to ``expiry_at``; negative once
        the option has expired. Raises ValueError when ``expiry_at`` is None."""
        if self.expiry_at is None:
            raise ValueError("Option.tau_at needs expiry_at (the expiry instant); this option only "
                             "carries a year-fraction expiry")
        return float(year_fraction(to_utc_instant(as_of, "as_of"), self.expiry_at,
                                   allow_negative=True))

    def at(self, as_of: Any) -> "Option":
        """This option with ``expiry`` set to ``tau_at(as_of)`` (tau = 0 at the expiry instant is
        allowed and prices the payoff); a negative tau raises ("expired before as_of")."""
        tau = self.tau_at(as_of)
        if tau < 0.0:
            label = f"option {self.instrument_id}" if self.instrument_id else "option"
            raise ValueError(f"{label} expired before as_of: expiry_at {self.expiry_at} is "
                             f"{-tau:.6g} years before {as_of}")
        return dataclasses.replace(self, expiry=tau)

    # ------------------------------------------------------------------ revaluation
    def revalue(self, snapshot: "MarketSnapshot", *, model: str = "black_scholes",
                greeks: bool = False, **params: Any) -> PricingResult:
        """Price this option against ``snapshot`` (see the module docstring for the vol state)."""
        _check_snapshot(snapshot, "Option.revalue")
        for fld in ("instrument_id", "underlying_id"):
            if getattr(self, fld) is None:
                raise ValueError(f"Option.revalue needs {fld} (the snapshot is keyed by ids)")
        if not isinstance(model, str) or model not in SNAPSHOT_IV_MODELS + _PARAM_VOL_MODELS:
            raise ValueError(
                f"unknown model {model!r} for Option.revalue; choose one of "
                f"{', '.join(SNAPSHOT_IV_MODELS + _PARAM_VOL_MODELS)} (callables go through "
                "dlab.exposure.pricing.PricerSpec)")
        if self.expiry_at is not None:
            tau: Any = self.tau_at(snapshot.as_of)
            source = "expiry_at"
            if tau < 0.0:
                raise ValueError(f"option {self.instrument_id} expired before the snapshot as_of: "
                                 f"expiry_at {self.expiry_at} < as_of {snapshot.as_of}")
        else:
            tau, source = self.expiry, "option.expiry"
        fwd = dict(params)
        if model in SNAPSHOT_IV_MODELS:
            if "sigma" in fwd:
                raise ValueError(f"model '{model}' takes its volatility from the snapshot's "
                                 "implied vol; a 'sigma' param is only accepted by merton "
                                 "(diffusion vol)")
            sigma: Any = snapshot.iv_of(self.instrument_id)
        elif model == "merton":
            if "sigma" not in fwd:
                raise ValueError("model 'merton' requires params['sigma'] (the diffusion vol); the "
                                 "snapshot's BS implied vol is never used for it (contract L4a)")
            sigma = fwd.pop("sigma")
            if (isinstance(sigma, (bool, np.bool_)) or not isinstance(
                    sigma, (int, float, np.integer, np.floating))
                    or not math.isfinite(sigma) or sigma < 0.0):
                raise ValueError(f"merton params['sigma'] must be a finite number >= 0, "
                                 f"got {_short(sigma)}")
            sigma = float(sigma)
        else:                            # heston: v0 stays in params, no Market sigma
            if "sigma" in fwd:
                raise ValueError("model 'heston' takes its vol state from params['v0']; a 'sigma' "
                                 "param is not accepted")
            sigma = None
        from .. import api               # local import: dlab.api imports this module

        res = api.price(dataclasses.replace(self, expiry=tau),
                        snapshot.market_for(self, sigma=sigma), model=model, greeks=greeks,
                        **fwd)
        diagnostics = dict(res.diagnostics)
        diagnostics["tau_source"] = source
        diagnostics["instrument_id"] = self.instrument_id
        return dataclasses.replace(res, diagnostics=diagnostics)


_OPTION_FIELDS = tuple(f.name for f in dataclasses.fields(Option))


@dataclass(frozen=True, slots=True)
class Equity:
    """Shares of ``underlying_id`` (value = spot; delta 1, every other Greek 0)."""

    underlying_id: str
    _: KW_ONLY
    instrument_id: str | None = None
    multiplier: float = 1.0

    def __post_init__(self) -> None:
        check_id(self.underlying_id, "Equity.underlying_id", required=True)
        check_id(self.instrument_id, "Equity.instrument_id")
        m = self.multiplier
        if (isinstance(m, (bool, np.bool_))
                or not isinstance(m, (int, float, np.integer, np.floating))
                or not (math.isfinite(m) and m > 0.0)):
            raise ValueError(f"Equity.multiplier must be a finite number > 0, got {_short(m)}")
        object.__setattr__(self, "multiplier", float(m))

    @property
    def key(self) -> str:
        """``instrument_id`` if set, else ``underlying_id``."""
        return self.instrument_id or self.underlying_id

    def revalue(self, snapshot: "MarketSnapshot", *, model: str | None = None,
                greeks: bool = False, **params: Any) -> PricingResult:
        """Spot of the underlying, labelled "traded" (identity Greeks on request)."""
        _check_snapshot(snapshot, "Equity.revalue")
        if model not in (None, "equity"):
            raise ValueError(f"Equity.revalue takes model None or 'equity', got {_short(model)}")
        if params:
            raise ValueError(f"Equity.revalue takes no model params, got {sorted(params)}")
        price = snapshot.spot_of(self.underlying_id)
        g = None
        if greeks:
            g = GreekVector(delta=1.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0,
                            extras={"rho_b": 0.0}, epsilon=0.0, vanna=0.0, volga=0.0, charm=0.0,
                            veta=0.0, speed=0.0, zomma=0.0, color=0.0, ultima=0.0)
        return PricingResult(price, g, None, {"instrument_id": self.key}, measure="traded",
                             model_id="equity")


@runtime_checkable
class Instrument(Protocol):
    """Per-object instrument interface (Option, Equity): ``underlying_id``, ``multiplier`` and
    ``revalue(snapshot, *, model=..., greeks=False, **params) -> PricingResult``."""

    underlying_id: Any
    multiplier: Any

    def revalue(self, snapshot: Any, *, model: Any = ..., greeks: bool = False,
                **params: Any) -> PricingResult: ...


#: the instrument types the book layer (dlab.exposure.book.Book) accepts (contract L6)
INSTRUMENT_TYPES = (Option, Equity)


@dataclass(frozen=True, slots=True)
class Position:
    """A signed holding of an instrument. ``instrument=None`` means shares of
    the underlying itself (the trivial GreekVector: delta=1, all else 0)."""

    quantity: float
    instrument: Option | Equity | None = None
