"""Display layer for Greeks: conventions, dollar Greeks, futures equivalents and hedge flow.

Purpose
-------
Every Greek in dlab is raw calculus (``dlab.core.result``: per 1 unit of spot, per 1.00 of vol,
per calendar year, per 1.00 of r / q). This module is the ONLY place where those numbers are
scaled for people: per vol point, per calendar day or trading session, per 1% or 1 bp of rate,
times position size, in currency or in futures contracts. Display numbers are presentation only:
never persist them, never feed them back into a pricer or an attribution (use ``from_display`` to
get raw Greeks back).

API
---
``ConventionSet(time_basis=365, vol_point=0.01, rate_unit=0.01, gamma="pnl_1pct",
futures_multiplier=None)`` (frozen). Owner decision D5: theta, charm, veta and color are shown per
calendar day (time_basis=365) by default; 252 shows them per trading session. ``vol_point`` is 0.01
(per vol point) or 1.0 (per 1.00 of vol); ``rate_unit`` 0.01 (per 1%) or 1e-4 (per 1 bp);
``gamma`` picks the dollar-gamma convention; ``futures_multiplier`` (m_f, e.g. 50 for ES) adds
futures-equivalent keys and makes ``hedge_flow`` report futures contracts.

``to_display(greeks, *, spot, quantity=1.0, multiplier=1.0, conventions=ConventionSet())`` maps a
raw ``GreekVector`` to a ``DisplayGreeks`` (read-only mapping key -> value; ``.unit(key)`` /
``.units`` give the unit text of every value; ``.vega_kind`` is carried and named in every
vol-derivative unit). ``from_display(display)`` is the exact inverse (raw ``GreekVector``, same
``vega_kind``). ``hedge_flow(greeks, *, quantity, multiplier, d_spot, d_vol_points, d_periods,
conventions)`` gives the delta-restoring trade after factor moves (+ = buy). ``delta_dollars``,
``gamma_pnl_1pct`` and ``cash_gamma_1pct`` are the single-number dollar helpers.
``display_units(conventions, vega_kind)`` lists the unit text of every key a convention produces.

Equations (N = n * M: n signed contracts, M contract multiplier; S spot; vp = vol_point;
A = time_basis; ru = rate_unit; m_f = futures_multiplier; raw Greeks per unit of underlying)
-----------------------------------------------------------------------------------------------

    key                  raw source        display value                    unit
    delta_units          delta             N delta                          underlying units
    delta_dollars        delta             N delta S                        currency
    delta_futures*       delta             N delta / m_f                    futures contracts
    gamma_units          gamma             N gamma                          underlying units per +1.00 spot
    gamma_pnl_1pct  (g)  gamma             N 1/2 gamma (0.01 S)^2           currency (P&L of a 1% move)
    cash_gamma_1pct (c)  gamma             N gamma S^2 / 100                currency (delta units x S, +1%)
    gamma_futures_1pct*  gamma             N gamma 0.01 S / m_f             futures contracts per +1%
    vega                 vega              N vega vp                        currency per vol point
    theta                theta             N theta / A                      currency per day / session
    rho                  rho (q fixed)     N rho ru                         currency per 1% / 1 bp of r
    rho_b                extras["rho_b"]   N rho_b ru                       currency per 1% / 1 bp of r
    epsilon              epsilon           N epsilon ru                     currency per 1% / 1 bp of q
    vanna                vanna             N vanna vp                       underlying units per vol point
    vanna_futures*       vanna             N vanna vp / m_f                 futures contracts per vol point
    volga                volga             N volga vp^2                     display vega per vol point
    charm                charm             N charm / A                      underlying units per day / session
    charm_futures*       charm             N charm / (A m_f)                futures contracts per day / session
    veta                 veta              N veta vp / A                    display vega per day / session
    speed                speed             N speed                          gamma_units per +1.00 spot
    zomma                zomma             N zomma vp                       gamma_units per vol point
    color                color             N color / A                      gamma_units per day / session
    ultima               ultima            N ultima vp^3                    display volga per vol point

    * only when futures_multiplier is set; (g) only with gamma="pnl_1pct" (default), (c) only with
    gamma="cash_1pct".

Dollar gamma: the default ``gamma_pnl_1pct`` is the P&L from convexity alone for a +/-1% spot move
(SPEC_GREEK_PNL_ATTRIBUTION §3.10). The alternative ``cash_gamma_1pct`` = N gamma S^2 / 100 is the
gamma-only change in delta units for a +1% move, times S. It is NOT the change in delta dollars
(that also contains 0.01 N delta S and a 1.01 factor), so its unit text says "change in delta
units x S for +1% (gamma-only)" (ERRATA GP-12). No key, field or attribute uses a bare
"dollar gamma" name that hides which convention it is.

Time: raw time Greeks are d/dt per calendar year (ACT/365F). Per calendar day divides by 365; per
trading session divides by 252, i.e. one session advances the calendar clock by 1/252 year on
average (weekend decay spread over the sessions). For the decay across specific dates use the
year fraction of ``dlab.core.daycount``. Variance-type quantities on a session basis must be
matched on total variance, never mixed with calendar annualization (ERRATA GV-15); this module
only rescales the display of calendar-time derivatives.

Hedge flow (SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.3): with position delta D = N delta,
Flow_x = -(dD/dx) dx / m_f, + = buy. dD/dS = N gamma, dD/dsigma = N vanna, dD/dt = N charm;
dS = d_spot (price units), dsigma = d_vol_points * vp, dt = d_periods / A. Without a futures
multiplier the flow is in units of the underlying (m_f = 1). Example: a short OTM call has
vanna > 0, so N vanna < 0 and a vol rise gives Flow > 0 (the hedger buys).

Infographic (SPEC_GREEK_PNL_ATTRIBUTION §9.4, M = 1, n = 100): printed per-option vega 0.15 is per
vol point, so raw vega = 0.15 / 0.01 = 15 (finding F-2); printed theta -0.08 is per calendar day,
raw = -29.2 per year (F-3, ERRATA GP-05/GP-06, GV-09: the /365 basis, not 252). The "0.15 trap"
(100 x 0.15 x 0.01, the vol-point scaling applied twice) cannot come out of this API:
``to_display`` refuses a ``DisplayGreeks`` and ``from_display`` refuses a ``GreekVector``.

Shapes follow owner decision R1: all inputs 0-d -> Python floats; any input with ndim >= 1 -> float64
arrays of the broadcast shape (via ``dlab._util.arrays``).

Sources: SPEC_GREEK_PNL_ATTRIBUTION §3.1, §3.10, §4.2 (F-2, F-3, F-4), §5.2, §6 A2, §9.4;
SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.1, §3.3, §6 A3; COMPONENT_CATALOG GP.C03, GV.C03, GP.C15
(display numbers); IMPLEMENTATION_PLAN.md §2.2, §3 (``greeks.units``), decision D5;
docs/conventions.md §2, §3; Phase 2 interface contract §6; ERRATA GP-07, GP-12, GP-20, GV-03,
GV-09, GV-15 (and GV-02 / MS-15 for ``rho_b``); Phase 2 substrate review m9 (futures carry
documented), m10 (boolean position inputs, numpy-scalar conventions).

Limitations:
- The GV spec's ``ContractSpec(m_o, m_f, A)`` is folded into the arguments: m_o is ``multiplier``,
  m_f is ``ConventionSet.futures_multiplier``, A is ``ConventionSet.time_basis``; its A = 252
  default is superseded by D5 (calendar day).
- Spot-direction higher orders are shown per +1.00 of spot (``gamma_units``, ``speed``); only the
  dollar-gamma keys use a 1% move. ``zomma`` / ``color`` are changes in ``gamma_units``.
- For ``vega_kind="normal_sigma"`` a "vol point" is 0.01 of the normal vol in price units (the
  unit text says so); use ``vol_point=1.0`` for per-1.00 display.
- ``hedge_flow`` is first order in each move and sums the components; cross terms (e.g. speed,
  zomma, color, or vanna x dt) and the existing delta imbalance are not included.
- ``extras`` entries other than ``rho_b`` (e.g. Monte Carlo Greek standard errors) are not
  displayed. NaN and +/-inf Greek values pass through unchanged (they are outputs); NaN in spot,
  quantity or multiplier marks a missing cell, +/-inf there raises.
- ``from_display`` needs a nonzero position (n M != 0) and refuses mutually inconsistent keys
  that map to the same raw Greek (relative tolerance 1e-9).
- Futures equivalents (``delta_futures``, ``gamma_futures_1pct``, ``vanna_futures``,
  ``charm_futures`` and ``hedge_flow`` in futures contracts) divide by m_f only: they treat one
  futures contract as m_f units of SPOT exposure and ignore carry. A future on the same underlying
  expiring at T_f has spot delta m_f e^{(r - q) T_f}, so the carry-exact futures hedge of a
  position delta D is D / (m_f e^{(r - q) T_f}); the displayed number overstates it by the factor
  e^{(r - q) T_f} (about 1% for r - q = 4% and T_f = 3 months). Apply that factor when sizing a
  real futures hedge.
- Booleans are refused for ``spot``, ``quantity``, ``multiplier`` and the ``hedge_flow`` moves
  (``True`` is not a position size); ``ConventionSet`` numpy scalars are matched at their own
  precision.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array, to_output
from ..core.result import GREEK_FIELDS, VEGA_KINDS, GreekVector

__all__ = [
    "ConventionSet", "DisplayGreeks", "HedgeFlow", "to_display", "from_display", "hedge_flow",
    "delta_dollars", "gamma_pnl_1pct", "cash_gamma_1pct", "display_units",
    "DISPLAY_KEYS", "DISPLAY_SOURCES", "TIME_BASES", "VOL_POINTS", "RATE_UNITS",
    "GAMMA_CONVENTIONS",
]

#: allowed ConventionSet options
TIME_BASES: tuple[int, ...] = (365, 252)
VOL_POINTS: tuple[float, ...] = (0.01, 1.0)
RATE_UNITS: tuple[float, ...] = (0.01, 1e-4)
GAMMA_CONVENTIONS: tuple[str, ...] = ("pnl_1pct", "cash_1pct")

_CONSISTENCY_RTOL = 1e-9


# ---------------------------------------------------------------------------------------------
# ConventionSet
# ---------------------------------------------------------------------------------------------

def _is_real(x: Any) -> bool:
    return (isinstance(x, (int, float, np.integer, np.floating))
            and not isinstance(x, (bool, np.bool_)))


def _member(value: Any, allowed: tuple, name: str) -> Any:
    """The allowed Python value equal to ``value``. A numpy float is compared at its own precision
    (np.float32(0.01) means 0.01), the same on numpy 1.26 and 2.x (NEP 50 changed how a float32
    compares with a Python float)."""
    if _is_real(value):
        for a in allowed:
            ref = np.asarray(a, dtype=value.dtype)[()] if isinstance(value, np.floating) else a
            if value == ref:
                return a
    raise ValueError(f"ConventionSet.{name} must be one of {allowed}, got {value!r}")


@dataclass(frozen=True)
class ConventionSet:
    """Display conventions (immutable). Defaults: owner decision D5 (calendar day).

    time_basis          365 (per calendar day) or 252 (per trading session) for theta, charm,
                        veta, color
    vol_point           0.01 (per vol point) or 1.0 (per 1.00 of vol) for vega and every other
                        vol derivative
    rate_unit           0.01 (per 1%) or 1e-4 (per 1 bp) for rho, rho_b, epsilon
    gamma               "pnl_1pct" (gamma_pnl_1pct, default) or "cash_1pct" (cash_gamma_1pct)
    futures_multiplier  None, or m_f > 0 (e.g. 50 for ES): futures-equivalent keys and hedge flow
                        in futures contracts
    """

    time_basis: int = 365
    vol_point: float = 0.01
    rate_unit: float = 0.01
    gamma: str = "pnl_1pct"
    futures_multiplier: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "time_basis", int(_member(self.time_basis, TIME_BASES,
                                                           "time_basis")))
        object.__setattr__(self, "vol_point", float(_member(self.vol_point, VOL_POINTS,
                                                            "vol_point")))
        object.__setattr__(self, "rate_unit", float(_member(self.rate_unit, RATE_UNITS,
                                                            "rate_unit")))
        if not (isinstance(self.gamma, str) and self.gamma in GAMMA_CONVENTIONS):
            raise ValueError(f"ConventionSet.gamma must be one of {GAMMA_CONVENTIONS}, "
                             f"got {self.gamma!r}")
        mf = self.futures_multiplier
        if mf is not None:
            if not (_is_real(mf) and np.isfinite(mf) and mf > 0):
                raise ValueError("ConventionSet.futures_multiplier must be None or a finite "
                                 f"number > 0 (e.g. 50 for ES), got {mf!r}")
            object.__setattr__(self, "futures_multiplier", float(mf))


_DEFAULT = ConventionSet()


# ---------------------------------------------------------------------------------------------
# Unit text
# ---------------------------------------------------------------------------------------------

_VOL_NAMES = {
    "sigma": "vega_kind='sigma': lognormal / Black-Scholes implied vol",
    "sqrt_v0": "vega_kind='sqrt_v0': Heston spot vol sqrt(v0)",
    "normal_sigma": "vega_kind='normal_sigma': Bachelier normal vol in price units",
}


def _vol(c: ConventionSet, vk: str) -> str:
    if c.vol_point == 0.01:
        return f"per +1 vol point (+0.01 of the vol; {_VOL_NAMES[vk]})"
    return f"per +1.00 of the vol ({_VOL_NAMES[vk]})"


def _time(c: ConventionSet) -> str:
    if c.time_basis == 365:
        return "per calendar day (1/365 year)"
    return "per trading session (1/252 year)"


def _rate(c: ConventionSet) -> str:
    return "per +1% (100 bp)" if c.rate_unit == 0.01 else "per +1 bp (0.0001)"


def _fut(c: ConventionSet) -> str:
    return f"futures contracts (multiplier {c.futures_multiplier:g})"


# ---------------------------------------------------------------------------------------------
# The display table (single source for to_display, from_display, units and helpers)
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Spec:
    key: str
    source: str                                       # GreekVector field, or "rho_b" (extras)
    factor: Callable[[Any, Any, ConventionSet], Any]  # (N, S, conventions) -> multiplier
    unit: Callable[[ConventionSet, str], str]         # (conventions, vega_kind) -> text
    needs: str | None = None                          # "futures" | "pnl_1pct" | "cash_1pct"


_SPECS: tuple[_Spec, ...] = (
    _Spec("delta_units", "delta", lambda N, S, c: N,
          lambda c, vk: "underlying units: position delta n*M*delta (currency P&L per +1.00 move "
                        "in spot)"),
    _Spec("delta_dollars", "delta", lambda N, S, c: N * S,
          lambda c, vk: "currency: delta dollars n*M*delta*S (equivalent notional of the "
                        "underlying)"),
    _Spec("delta_futures", "delta", lambda N, S, c: N / c.futures_multiplier,
          lambda c, vk: f"{_fut(c)}: futures-equivalent delta n*M*delta/m_f", "futures"),
    _Spec("gamma_units", "gamma", lambda N, S, c: N,
          lambda c, vk: "underlying units per +1.00 of spot: change in position delta "
                        "n*M*gamma"),
    _Spec("gamma_pnl_1pct", "gamma", lambda N, S, c: N * 0.5 * (0.01 * S) ** 2,
          lambda c, vk: "currency: P&L from gamma alone for a +/-1% spot move, "
                        "n*M*1/2*gamma*(0.01*S)^2", "pnl_1pct"),
    _Spec("cash_gamma_1pct", "gamma", lambda N, S, c: N * S * S / 100.0,
          lambda c, vk: "currency: change in delta units x S for +1% (gamma-only), "
                        "n*M*gamma*S^2/100 (not the change in delta dollars; ERRATA GP-12)",
          "cash_1pct"),
    _Spec("gamma_futures_1pct", "gamma", lambda N, S, c: N * 0.01 * S / c.futures_multiplier,
          lambda c, vk: f"{_fut(c)}: change in futures-equivalent delta for a +1% spot move "
                        "(gamma-only), n*M*gamma*0.01*S/m_f", "futures"),
    _Spec("vega", "vega", lambda N, S, c: N * c.vol_point,
          lambda c, vk: f"currency {_vol(c, vk)}: n*M*vega*vol_point"),
    _Spec("theta", "theta", lambda N, S, c: N / c.time_basis,
          lambda c, vk: f"currency {_time(c)}: n*M*theta/{c.time_basis} (calendar-time decay, "
                        "all else fixed)"),
    _Spec("rho", "rho", lambda N, S, c: N * c.rate_unit,
          lambda c, vk: f"currency {_rate(c)} rise in r with q fixed (b = r - q moves with r): "
                        "n*M*rho*rate_unit"),
    _Spec("rho_b", "rho_b", lambda N, S, c: N * c.rate_unit,
          lambda c, vk: f"currency {_rate(c)} rise in r with b = r - q fixed (futures / Black-76 "
                        "rho): n*M*rho_b*rate_unit"),
    _Spec("epsilon", "epsilon", lambda N, S, c: N * c.rate_unit,
          lambda c, vk: f"currency {_rate(c)} rise in q with r fixed: n*M*epsilon*rate_unit"),
    _Spec("vanna", "vanna", lambda N, S, c: N * c.vol_point,
          lambda c, vk: f"underlying units {_vol(c, vk)}: change in position delta, "
                        "n*M*vanna*vol_point"),
    _Spec("vanna_futures", "vanna", lambda N, S, c: N * c.vol_point / c.futures_multiplier,
          lambda c, vk: f"{_fut(c)} {_vol(c, vk)}: change in futures-equivalent delta, "
                        "n*M*vanna*vol_point/m_f", "futures"),
    _Spec("volga", "volga", lambda N, S, c: N * c.vol_point ** 2,
          lambda c, vk: f"change in display vega (currency {_vol(c, vk)}) {_vol(c, vk)}: "
                        "n*M*volga*vol_point^2"),
    _Spec("charm", "charm", lambda N, S, c: N / c.time_basis,
          lambda c, vk: f"underlying units {_time(c)}: change in position delta as calendar "
                        f"time passes, n*M*charm/{c.time_basis}"),
    _Spec("charm_futures", "charm",
          lambda N, S, c: N / (c.time_basis * c.futures_multiplier),
          lambda c, vk: f"{_fut(c)} {_time(c)}: change in futures-equivalent delta as calendar "
                        f"time passes, n*M*charm/({c.time_basis}*m_f)", "futures"),
    _Spec("veta", "veta", lambda N, S, c: N * c.vol_point / c.time_basis,
          lambda c, vk: f"change in display vega (currency {_vol(c, vk)}) {_time(c)}: "
                        f"n*M*veta*vol_point/{c.time_basis}"),
    _Spec("speed", "speed", lambda N, S, c: N,
          lambda c, vk: "underlying units per (+1.00 of spot)^2: change in gamma_units per "
                        "+1.00 of spot, n*M*speed"),
    _Spec("zomma", "zomma", lambda N, S, c: N * c.vol_point,
          lambda c, vk: f"change in gamma_units {_vol(c, vk)}: n*M*zomma*vol_point"),
    _Spec("color", "color", lambda N, S, c: N / c.time_basis,
          lambda c, vk: f"change in gamma_units {_time(c)}: n*M*color/{c.time_basis}"),
    _Spec("ultima", "ultima", lambda N, S, c: N * c.vol_point ** 3,
          lambda c, vk: f"change in display volga {_vol(c, vk)}: n*M*ultima*vol_point^3"),
)

_BY_KEY: dict[str, _Spec] = {s.key: s for s in _SPECS}

#: every display key this module can produce (which ones appear depends on the ConventionSet)
DISPLAY_KEYS: tuple[str, ...] = tuple(s.key for s in _SPECS)
#: display key -> the raw Greek it scales (a GreekVector field, or "rho_b" from extras)
DISPLAY_SOURCES: Mapping[str, str] = MappingProxyType({s.key: s.source for s in _SPECS})
_SOURCES: tuple[str, ...] = tuple(dict.fromkeys(s.source for s in _SPECS))
assert set(_SOURCES) == set(GREEK_FIELDS) | {"rho_b"}


def _active(spec: _Spec, c: ConventionSet) -> bool:
    if spec.needs is None:
        return True
    if spec.needs == "futures":
        return c.futures_multiplier is not None
    return spec.needs == c.gamma


def _inactive_reason(spec: _Spec, c: ConventionSet) -> str:
    if spec.needs == "futures":
        return (f"display key {spec.key!r} requires ConventionSet(futures_multiplier=...) "
                "(no futures multiplier is set)")
    return (f"display key {spec.key!r} requires ConventionSet(gamma={spec.needs!r}), "
            f"got gamma={c.gamma!r}")


def display_units(conventions: ConventionSet = _DEFAULT, vega_kind: str = "sigma") -> dict:
    """Unit text of every display key that ``conventions`` produces, for ``vega_kind``."""
    c = _require_conventions(conventions)
    vk = _require_vega_kind(vega_kind)
    return {s.key: s.unit(c, vk) for s in _SPECS if _active(s, c)}


# ---------------------------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------------------------

def _require_conventions(c: Any) -> ConventionSet:
    if not isinstance(c, ConventionSet):
        raise ValueError(f"conventions must be a ConventionSet, got {type(c).__name__}")
    return c


def _require_vega_kind(vk: Any) -> str:
    if not (isinstance(vk, str) and vk in VEGA_KINDS):
        raise ValueError(f"vega_kind must be one of {VEGA_KINDS}, got {vk!r}")
    return vk


def _reject_bool(x: Any, name: str) -> None:
    """A boolean (Python, numpy, or a boolean array / list) is not a number here."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got the boolean {x!r}")
    if isinstance(x, (list, tuple, np.ndarray)):
        try:
            kind = np.asarray(x).dtype.kind
        except (TypeError, ValueError):
            return                                   # left to as_float_array's own message
        if kind == "b":
            raise ValueError(f"{name} must hold real numbers, got a boolean array")


def _finite_or_nan(x: Any, name: str) -> np.ndarray:
    _reject_bool(x, name)
    a = as_float_array(x, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input; NaN marks "
                         "a missing value and propagates), got inf")
    return a


def _positive(x: Any, name: str) -> np.ndarray:
    a = _finite_or_nan(x, name)
    if (a <= 0).any():
        raise ValueError(f"{name} must be > 0 (NaN marks a missing value), got "
                         f"{a[a <= 0].ravel()[0]!r}")
    return a


def _position(spot: Any, quantity: Any, multiplier: Any):
    S = _positive(spot, "spot")
    n =_finite_or_nan(quantity, "quantity")
    M = _positive(multiplier, "multiplier")
    return S, n, M


def _shape(*arrays: np.ndarray) -> tuple[int, ...]:
    try:
        return np.broadcast_shapes(*(a.shape for a in arrays))
    except ValueError:
        raise ValueError("inputs do not broadcast to a common shape: "
                         f"{[a.shape for a in arrays]}") from None


def _meta(a: np.ndarray) -> Any:
    """Metadata (spot, quantity, multiplier) as given: float for 0-d, else the array."""
    return float(a) if a.ndim == 0 else a


def _raw_value(g: GreekVector, source: str) -> Any:
    if source == "rho_b":
        return g.extras.get("rho_b") if isinstance(g.extras, Mapping) else None
    return getattr(g, source)


def _require_raw(greeks: Any, func: str) -> GreekVector:
    if isinstance(greeks, DisplayGreeks):
        raise ValueError(f"{func} takes raw Greeks (a GreekVector); got a DisplayGreeks, which is "
                         "already display-scaled. Scaling it again is the '0.15 trap' "
                         "(SPEC_GREEK_PNL_ATTRIBUTION §9.4); use from_display() to get raw Greeks")
    if not isinstance(greeks, GreekVector):
        raise ValueError(f"{func} takes a GreekVector (raw Greeks), got {type(greeks).__name__}")
    return greeks


# ---------------------------------------------------------------------------------------------
# DisplayGreeks
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False, repr=False)
class DisplayGreeks:
    """Display-scaled Greeks of a position: a read-only mapping key -> value, with units.

    ``values``: display key -> value (keys from ``DISPLAY_KEYS`` that ``conventions`` produces);
    ``units`` (derived, not an argument): display key -> unit text. ``spot``, ``quantity`` (signed
    contracts n) and ``multiplier`` (M) are the position the numbers belong to; ``vega_kind`` names
    the vol that every vol derivative refers to. Construct it directly to enter printed display
    numbers (e.g. a vendor screen) and call ``from_display`` to recover raw Greeks.
    """

    values: Mapping[str, Any]
    spot: Any
    quantity: Any = 1.0
    multiplier: Any = 1.0
    conventions: ConventionSet = _DEFAULT
    vega_kind: str = "sigma"
    units: Mapping[str, str] = field(init=False)

    def __post_init__(self) -> None:
        c = _require_conventions(self.conventions)
        vk = _require_vega_kind(self.vega_kind)
        S, n, M = _position(self.spot, self.quantity, self.multiplier)
        if not isinstance(self.values, Mapping):
            raise ValueError(f"values must be a mapping of display key -> value, got "
                             f"{type(self.values).__name__}")
        clean: dict[str, Any] = {}
        for key, v in self.values.items():
            spec = _BY_KEY.get(key)
            if spec is None:
                raise ValueError(f"unknown display key {key!r}; known keys: {DISPLAY_KEYS}")
            if not _active(spec, c):
                raise ValueError(_inactive_reason(spec, c))
            a = as_float_array(v, f"display value {key!r}")
            clean[key] = float(a) if a.ndim == 0 else a
        object.__setattr__(self, "values", MappingProxyType(clean))
        object.__setattr__(self, "units",
                           MappingProxyType({k: _BY_KEY[k].unit(c, vk) for k in clean}))
        object.__setattr__(self, "spot", _meta(S))
        object.__setattr__(self, "quantity", _meta(n))
        object.__setattr__(self, "multiplier", _meta(M))

    # mapping protocol (read-only)
    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    def __contains__(self, key: object) -> bool:
        return key in self.values

    def __iter__(self) -> Iterator[str]:
        return iter(self.values)

    def __len__(self) -> int:
        return len(self.values)

    def keys(self):
        return self.values.keys()

    def items(self):
        return self.values.items()

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def unit(self, key: str) -> str:
        """Unit text of one display value (KeyError if the key is absent)."""
        return self.units[key]

    def with_units(self) -> dict[str, tuple[Any, str]]:
        """``{key: (value, unit)}`` for every display value."""
        return {k: (v, self.units[k]) for k, v in self.values.items()}

    def __repr__(self) -> str:
        body = ", ".join(f"{k}={v!r} [{self.units[k]}]" for k, v in self.values.items())
        return (f"DisplayGreeks({body}; spot={self.spot!r}, quantity={self.quantity!r}, "
                f"multiplier={self.multiplier!r}, vega_kind={self.vega_kind!r}, "
                f"conventions={self.conventions!r})")


# ---------------------------------------------------------------------------------------------
# raw <-> display
# ---------------------------------------------------------------------------------------------

def to_display(greeks: GreekVector, *, spot: Any, quantity: Any = 1.0, multiplier: Any = 1.0,
               conventions: ConventionSet = _DEFAULT) -> DisplayGreeks:
    """Scale raw Greeks of one option (per unit of underlying) to a position's display Greeks.

    ``quantity`` is the signed number of contracts n, ``multiplier`` the contract multiplier M
    (1 for the SPEC_GREEK_PNL_ATTRIBUTION infographic, 100 for listed US equity options: pass it
    explicitly), ``spot`` > 0. Fields that are None in ``greeks`` are absent from the result
    (never shown as 0). See the module docstring for every key, formula and unit.
    """
    g = _require_raw(greeks, "to_display")
    c = _require_conventions(conventions)
    S, n, M = _position(spot, quantity, multiplier)
    given = {src: _raw_value(g, src) for src in _SOURCES}
    given = {src: v for src, v in given.items() if v is not None}
    raws = {src: as_float_array(v, f"greeks.{src}") for src, v in given.items()}
    scalar = all_scalar(spot, quantity, multiplier, *given.values())
    shape = None if scalar else _shape(S, n, M, *raws.values())
    N = n * M
    values: dict[str, Any] = {}
    with np.errstate(invalid="ignore", over="ignore"):
        for s in _SPECS:
            if s.source in raws and _active(s, c):
                values[s.key] = to_output(raws[s.source] * s.factor(N, S, c), scalar,
                                          shape=shape)
    return DisplayGreeks(values, spot=_meta(S), quantity=_meta(n), multiplier=_meta(M),
                         conventions=c, vega_kind=g.vega_kind)


def _consistent(a: np.ndarray, b: np.ndarray) -> bool:
    with np.errstate(invalid="ignore", over="ignore"):
        ok = ((a == b) | (np.isnan(a) & np.isnan(b))
              | (np.abs(a - b) <= _CONSISTENCY_RTOL * np.maximum(np.abs(a), np.abs(b))))
    return bool(np.all(ok))


def from_display(display: DisplayGreeks) -> GreekVector:
    """Exact inverse of ``to_display``: raw per-unit Greeks from a ``DisplayGreeks``.

    Uses the display object's own spot, quantity, multiplier, conventions and vega_kind. When
    several keys scale the same raw Greek (e.g. ``delta_units`` and ``delta_dollars``) they must
    agree to 1e-9 relative, else ValueError. Raw Greeks without a display key stay None;
    ``rho_b`` goes to ``extras["rho_b"]``.
    """
    if isinstance(display, GreekVector):
        raise ValueError("from_display takes a DisplayGreeks; got a GreekVector, whose values are "
                         "already raw calculus Greeks (dividing them by the display factors again "
                         "would be the '0.15 trap')")
    if not isinstance(display, DisplayGreeks):
        raise ValueError(f"from_display takes a DisplayGreeks, got {type(display).__name__}")
    c = display.conventions
    S = np.asarray(display.spot, dtype=np.float64)
    n = np.asarray(display.quantity, dtype=np.float64)
    M = np.asarray(display.multiplier, dtype=np.float64)
    N = n * M
    if np.any(N == 0):
        raise ValueError("from_display cannot recover per-unit Greeks from a zero position "
                         "(quantity * multiplier == 0 in at least one cell)")
    vals = {k: np.asarray(v, dtype=np.float64) for k, v in display.values.items()}
    scalar = all_scalar(display.spot, display.quantity, display.multiplier,
                        *display.values.values())
    shape = None if scalar else _shape(S, N, *vals.values())
    found: dict[str, list[tuple[str, np.ndarray]]] = {}
    with np.errstate(invalid="ignore", over="ignore"):
        for s in _SPECS:
            if s.key in vals:
                found.setdefault(s.source, []).append((s.key, vals[s.key] / s.factor(N, S, c)))
    out: dict[str, Any] = {}
    for src, cands in found.items():
        key0, base = cands[0]
        for key, other in cands[1:]:
            if not _consistent(base, other):
                raise ValueError(f"inconsistent display values: {key0!r} and {key!r} imply "
                                 f"different raw {src} (relative tolerance "
                                 f"{_CONSISTENCY_RTOL:g})")
        out[src] = to_output(base, scalar, shape=shape)
    extras = {"rho_b": out.pop("rho_b")} if "rho_b" in out else {}
    return GreekVector(extras=extras, vega_kind=display.vega_kind, **out)


# ---------------------------------------------------------------------------------------------
# Dollar-Greek helpers
# ---------------------------------------------------------------------------------------------

def _one(key: str, raw: Any, name: str, spot: Any, quantity: Any, multiplier: Any) -> Any:
    S, n, M = _position(spot, quantity, multiplier)
    x = as_float_array(raw, name)
    scalar = all_scalar(raw, spot, quantity, multiplier)
    shape = None if scalar else _shape(x, S, n, M)
    with np.errstate(invalid="ignore", over="ignore"):
        return to_output(x * _BY_KEY[key].factor(n * M, S, _DEFAULT), scalar, shape=shape)


def delta_dollars(delta: Any, *, spot: Any, quantity: Any = 1.0, multiplier: Any = 1.0) -> Any:
    """n M delta S: equivalent notional of the underlying (currency)."""
    return _one("delta_dollars", delta, "delta", spot, quantity, multiplier)


def gamma_pnl_1pct(gamma: Any, *, spot: Any, quantity: Any = 1.0, multiplier: Any = 1.0) -> Any:
    """n M 1/2 gamma (0.01 S)^2: P&L from gamma alone for a +/-1% spot move (currency)."""
    return _one("gamma_pnl_1pct", gamma, "gamma", spot, quantity, multiplier)


def cash_gamma_1pct(gamma: Any, *, spot: Any, quantity: Any = 1.0, multiplier: Any = 1.0) -> Any:
    """n M gamma S^2 / 100: change in delta units x S for +1% (gamma-only) (ERRATA GP-12)."""
    return _one("cash_gamma_1pct", gamma, "gamma", spot, quantity, multiplier)


# ---------------------------------------------------------------------------------------------
# Hedge flow
# ---------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class HedgeFlow:
    """Delta-restoring trade after factor moves: Flow_x = -(dD/dx) dx / m_f (+ = buy).

    ``spot`` / ``vol`` / ``time``: the flow from each move (None when that move was not given);
    ``total``: their sum; ``unit``: what one unit of flow is; ``moves``: the raw moves used
    (``dS`` in price units, ``dsigma`` in 1.00 of the vol named by ``vega_kind``, ``dt`` in
    calendar years).
    """

    spot: Any
    vol: Any
    time: Any
    total: Any
    unit: str
    vega_kind: str
    conventions: ConventionSet
    moves: Mapping[str, Any]

    @property
    def units(self) -> dict[str, str]:
        """Unit text per reported component (and ``total``)."""
        c = self.conventions
        notes = {
            "spot": "spot move dS in price units",
            "vol": (f"vol move dsigma = d_vol_points x {c.vol_point:g} of the vol "
                    f"({_VOL_NAMES[self.vega_kind]})"),
            "time": (f"calendar-time move dt = d_periods / {c.time_basis} years (one period = "
                     f"one {'calendar day' if c.time_basis == 365 else 'trading session'})"),
        }
        out = {k: f"{self.unit}; from {notes[k]}" for k in ("spot", "vol", "time")
               if getattr(self, k) is not None}
        out["total"] = self.unit
        return out


def hedge_flow(greeks: GreekVector, *, quantity: Any = 1.0, multiplier: Any = 1.0,
               d_spot: Any = None, d_vol_points: Any = None, d_periods: Any = None,
               conventions: ConventionSet = _DEFAULT) -> HedgeFlow:
    """Trade that restores the position delta after the given moves (+ = buy).

    D = n M delta; Flow = -(N gamma dS + N vanna dsigma + N charm dt) / m_f with
    dS = ``d_spot`` (price units), dsigma = ``d_vol_points`` x ``conventions.vol_point``,
    dt = ``d_periods`` / ``conventions.time_basis`` (calendar days or trading sessions).
    m_f = ``conventions.futures_multiplier`` (futures contracts), or 1 (units of the underlying)
    when it is None. Each component is reported separately; first order in each move.
    """
    g = _require_raw(greeks, "hedge_flow")
    c = _require_conventions(conventions)
    n = _finite_or_nan(quantity, "quantity")
    M = _positive(multiplier, "multiplier")
    legs = (("spot", "gamma", d_spot, "d_spot", 1.0, "dS"),
            ("vol", "vanna", d_vol_points, "d_vol_points", c.vol_point, "dsigma"),
            ("time", "charm", d_periods, "d_periods", 1.0 / c.time_basis, "dt"))
    if all(leg[2] is None for leg in legs):
        raise ValueError("hedge_flow needs at least one move: d_spot, d_vol_points or d_periods")
    used: list[Any] = [quantity, multiplier]
    work = []
    for comp, greek, move, move_name, scale, raw_name in legs:
        if move is None:
            continue
        mv = _finite_or_nan(move, move_name)
        gval = getattr(g, greek)
        if gval is None:
            raise ValueError(f"hedge_flow for {move_name} needs greeks.{greek} "
                             f"(dD/d{raw_name[1:]} = n*M*{greek}), which is None")
        ga = as_float_array(gval, f"greeks.{greek}")
        used += [move, gval]
        work.append((comp, ga, mv * scale, raw_name, mv))
    scalar = all_scalar(*used)
    shape = None if scalar else _shape(n, M, *(w[1] for w in work), *(w[2] for w in work))
    mf = c.futures_multiplier if c.futures_multiplier is not None else 1.0
    N = n * M
    comps: dict[str, Any] = {"spot": None, "vol": None, "time": None}
    moves: dict[str, Any] = {}
    total = 0.0
    with np.errstate(invalid="ignore", over="ignore"):
        for comp, ga, dx, raw_name, _ in work:
            flow = -(N * ga) * dx / mf
            total = total + flow
            comps[comp] = to_output(flow, scalar, shape=shape)
            moves[raw_name] = _meta(np.asarray(dx, dtype=np.float64))
    if c.futures_multiplier is not None:
        unit = (f"{_fut(c)} to trade to restore the pre-move position delta; + = buy, "
                "- = sell")
    else:
        unit = "units of the underlying to trade to restore the pre-move position delta; " \
               "+ = buy, - = sell"
    return HedgeFlow(comps["spot"], comps["vol"], comps["time"],
                     to_output(total, scalar, shape=shape), unit, g.vega_kind, c,
                     MappingProxyType(moves))
