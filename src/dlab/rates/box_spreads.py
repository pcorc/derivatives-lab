"""Box-spread implied financing rates: kernels, quotes, QC, the source waterfall, curves and deviations.

Purpose
    Turn quoted box-spread packages (K1 < K2: long the K1 call and K2 put, short the K2 call and K1
    put) into two-sided, point-in-time, measure-labelled financing rates per payoff settlement, build
    bid / mid / ask discount curves from them and report their deviation from other curves.
    [R-exact] payoff and rate identities; [M] assembly, QC, waterfall, curves and deviation.

Equations (D = K2 - K1 per share, B the package price per share, tau ACT/365F years)
    payoff    (S - K1)+ - (S - K2)+ - (K1 - S)+ + (K2 - S)+ = D for every S >= 0 (``box_payoff``)
    rate      r_box = -ln(B / D) / tau, continuous ACT/365F (``box_rate``); B <= 0 or NaN -> NaN
    two sides lend from the package ask (buying the box), borrow from the package bid, mid from the
              package mid; borrow >= lend whenever bid <= ask (BX3)
    legs      ask = C1a - C2b - P1b + P2a, bid = C1b - C2a - P1a + P2b, mid from the leg mids
              (``box_package_from_legs``)
    tau       tau = year_fraction(premium_settlement, payoff_settlement): the premium is financed from
              the instant it is paid to the instant the payoff D is fixed (BX2). Both instants are
              caller-supplied UTC instants carried by every ``BoxQuote``; tau is never measured from
              ``asof`` or from the quote timestamp. One day on a 30-day 5% box is about 17 bp
              (premium T+0 vs T+1: -16.667 bp; AM vs PM payoff: -4.5139 bp; a 2-calendar-day error,
              28 vs 30 days: -33.333 bp; ERRATA HP-10 and its Phase 7 clarification).
    curves    ``DiscountCurve.from_discount_factors(tau_i, B_i / D)`` per side (log-linear DF, the
              ``dlab.core.curves`` interpolation; no new interpolation here). Curve time 0 is the
              points' common premium settlement (BX8).
    deviation spot: delta = r_box - curve.zero(tau) (curve time 0 = the point's premium settlement);
              forward-starting: t_p = year_fraction(curve_origin, premium_settlement),
              t_T = year_fraction(curve_origin, payoff_settlement),
              delta = r_box - curve.forward_rate(t_p, t_T, "continuous").

QC flags (BX4; ERRATA HP-29), per quote at ``asof``
    invalid_price   B <= 0 or non-finite (+/-inf included): NaN rate, excluded (mapped before the
                    kernels, which follow D-inf and raise on +/-inf)
    missing_leg     NaN price or the quote flag "missing_leg": excluded
    crossed         the quote flag "crossed" (a crossed leg row of a snapshot) or, per strike pair, a
                    best bid above the best ask (at different tau: a borrow rate below the lend
                    rate): excluded from blending. Counted per quote (every quote of a crossed pair);
                    ``excluded_counts["crossed_pairs"]`` counts the crossed pairs
    nonpositive_rate  B >= D: flagged, kept unless ``positive_rate_regime=True``
    below_r_min     r < r_min (equivalently B > D e^{-r_min tau}): excluded
    wide            lend-borrow width in rate terms > ``wide_threshold``: flagged only (counted per
                    pair)
    stale           age > ``stale_after_s``: excluded from the firm tier only
    american_early_exercise  an American quote (only with ``allow_american=True``; BX1)
    Quotes with timestamp > asof are ignored and counted (``n_future_dated``; point-in-time). Nothing
    is dropped silently: counts per flag and per exclusion are in each point's diagnostics.

Waterfall (BX5) and pair aggregation (BX6)
    Tier of a quote: source "box_index" -> box_index; source "dealer_run" -> dealer_run; otherwise
    firmness "firm" -> firm (quoted spread book, complex order book, or a leg-combined
    "option_chain" box) and firmness "last_sale" -> last_sale (any other quote has no tier and is
    counted). At each payoff settlement the first tier in ``TIERS`` order with a valid quote wins and
    tiers are never mixed. Within a tier, per strike pair: firm -> best bid (highest price; ties: the
    latest) and best ask (lowest price; ties: the latest), mid at the midpoint of the two prices
    (when both sides exist, else the median of the pair's mid quotes); last_sale -> rate mean with
    weights w = 2^{-age / half_life_s} (bid and ask NaN); box_index -> the latest quote's rate (mid
    only); dealer_run -> median bid price and median ask price (mid as firm). Firm and dealer-run
    tiers use bid / ask / mid quotes only. Each quote's rate uses its own tau before the tier rule
    combines rates (contract §8.1): when the quotes on one side carry different tau (different
    premium settlements at one payoff settlement), the median is the median of their rates, the
    best bid is the lowest borrow rate and the best ask the highest lend rate (at equal tau these
    are the price rules above), a pair is crossed when its borrow rate is below its lend rate, and
    the mid is the mean of the two side rates. A tier whose every strike pair is crossed still wins
    (it has valid quotes; BX4 excludes crossed pairs from blending only): the point has NaN rates,
    status "all_pairs_crossed" and ``diagnostics["next_valid_tier"]`` names the lower tier that
    holds a valid quote (owner-question default; the waterfall does not fall through). Several pairs at one
    settlement: ``pair_aggregation="median"`` (side by side) or ``"tightest"`` (the pair with the
    smallest finite rate width; median when no pair has one).

Style guard (BX1)
    European boxes only by default. American legs carry early-exercise premia, so an American box
    "rate" is not a discount rate: own CRR lattice, 4000 steps (contract BX-G8, ERRATA HP-10
    clarification): K 90/110, T 1, r 5%, q 2%, sigma 20%: American 19.72577925 vs European 19.02458849,
    a -361.94 bp rate bias; K 95/105, T .25, r 5%, q 0: 10.08750296 > D = 10, a negative "rate" at a
    positive r (HP-29's B >= D flag then fires as a style artifact). An American snapshot or quote
    raises ValueError naming ``style`` unless ``allow_american=True``, which flags every affected
    point "american_early_exercise".

Units
    Prices, strikes and D per share (``multiplier`` is carried, never applied); rates decimal per year,
    continuous ACT/365F (``RATE_CONVENTION``); tau ACT/365F years; instants UTC ``datetime64[us]``;
    ages and staleness in seconds. No basis-point scaling here: display conventions (simple ACT/360,
    simple ACT/365, annual, semiannual / "bey") go only through ``dlab.core.curves.convert_rate`` /
    ``df_to_rate`` (BX9).

Measure labels (BX7)
    ``BoxQuote``, ``BoxRatePoint``: "traded" (an algebraic transform of quoted package prices, no
    fit; indicative dealer-run points keep "traded", ``tier="dealer_run"`` carries the firmness).
    ``BoxCurves``: pillars ("traded",), interpolated values ("Q-model-free",). ``DeviationReport``:
    rates ("traded",); deviations ("traded", curve label...), the curve labels given by the caller
    (default "traded").

Shapes and input policy
    ``box_payoff``, ``box_rate`` and ``box_package_from_legs`` follow R1 (all-0-d input -> Python
    floats; any ndim >= 1 -> arrays of the broadcast shape). +/-inf in any numeric input raises
    ValueError naming the argument (D-inf, no exemption); NaN propagates; bools and None are refused.
    Result objects (points, curves, reports) are outside R1: read-only arrays, Python-float scalars,
    read-only mappings, and ``to_record()`` gives plain JSON data (NaN as None, instants as ISO-8601
    UTC text).

Sources: SPEC_heston_pq_box_rates §1.2, §1.4, §3.7, §5 (``BoxQuote``, ``BoxRatePoint``), §6 A8, §7
    (Confirmed 7, Proposed 4-5, Unresolved 2 and 4), §8 Phase 3 (file-based fixtures), §9 Group 4;
    COMPONENT_CATALOG HP.C13 (consumed: ``core.curves``), HP.C14; IMPLEMENTATION_PLAN §1.5, §2.2, §2.4;
    docs/conventions.md §1, §4, §7; Phase 7 contract §0.3 BX1-BX9, §0.5, §8; ERRATA HP-10 (and its
    Phase 7 clarification), HP-15, HP-29.

Limitations
    * No exchange calendar: premium settlement (trade + 1 business day for listed options) and the
      AM / PM payoff instant are the caller's (e.g. ``numpy.busday_offset`` with an explicit holiday
      list). Local exchange times are never converted (pass UTC instants).
    * The T-bill money-market BEY under six months is not implemented (a ``core.curves`` limitation).
    * Proportional economics only: no margin, haircut, tax or dividend-risk decomposition; the
      economic categories of HP §7 are reporting labels only. Literature magnitudes and the sign of
      box minus OIS / SOFR are never test targets (ERRATA HP-15).
    * Leg-combined boxes from option-chain snapshots are very wide (four half-spreads; e.g. 2442 bp at
      30 days for 0.05 per leg on D = 20) and flagged ``wide``; native package quotes are preferred.
    * Quotes with ``tau_source="snapshot_tau"`` (from ``boxes_from_snapshot`` without instants) carry
      the snapshot tau in ``BoxQuote.snapshot_tau`` (an addition to the contract field list) and are
      not representable in the ``BOX_RECORD_FIELDS`` file schema.
    * No live feed adapters and no SQL; ``box_quotes_from_records`` reads plain JSON-decoded records.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .._util.arrays import as_real_array, to_output
from ..core.curves import DiscountCurve
from ..core.daycount import DAYS_PER_YEAR, to_utc_instant, year_fraction
from ..core.result import validate_measure
from ..data.schemas import OptionChainSnapshot

__all__ = [
    "BOX_SOURCES", "FIRMNESS", "QUOTE_SIDES", "TIERS", "ASSEMBLIES", "QC_FLAGS", "TAU_SOURCES",
    "PAIR_AGGREGATIONS", "RATE_CONVENTION", "BOX_RECORD_FIELDS", "STYLES",
    "BoxQuote", "BoxConfig", "BoxRatePoint", "BoxCurves", "DeviationReport",
    "box_payoff", "box_rate", "box_package_from_legs", "box_quotes_from_records", "boxes_from_snapshot",
    "box_rate_points", "box_curves", "theo_deviation",
]

BOX_SOURCES = ("quoted_spread_book", "complex_order_book", "box_index", "dealer_run", "option_chain")
FIRMNESS = ("firm", "last_sale", "indicative")
QUOTE_SIDES = ("bid", "ask", "mid", "trade")
TIERS = ("firm", "last_sale", "box_index", "dealer_run")
ASSEMBLIES = ("native_package", "leg_combined")
QC_FLAGS = ("invalid_price", "crossed", "nonpositive_rate", "below_r_min", "wide", "stale", "missing_leg",
            "american_early_exercise")
TAU_SOURCES = ("cash_flow_instants", "snapshot_tau")
PAIR_AGGREGATIONS = ("median", "tightest")
RATE_CONVENTION = "continuous_act365f"
#: the canonical file schema of one quote record (``box_quotes_from_records``)
BOX_RECORD_FIELDS = ("k1", "k2", "side", "package_price", "source", "firmness", "timestamp",
                     "premium_settlement", "payoff_settlement", "assembly", "style", "multiplier", "flags")
STYLES = ("european", "american")

_US_PER_DAY = 86_400_000_000
_US_PER_S = 1_000_000.0
#: one microsecond in ACT/365F years (the instant resolution)
_ONE_US_YEARS = 1.0 / (DAYS_PER_YEAR * _US_PER_DAY)
_MEASURE = "traded"
_NO_TIER = "none"


# --------------------------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _real(x: Any, name: str) -> np.ndarray:
    """Numeric array with D-inf: None / bool / non-numeric / +-inf raise naming ``name``."""
    a = as_real_array(x, name)
    if np.any(np.isinf(a)):
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid value), got {_short(x)}")
    return a


def _scalar_number(x: Any, name: str, *, allow_nan: bool = False, allow_inf: bool = False) -> float:
    if x is None:
        raise ValueError(f"{name} must not be None")
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if math.isnan(v) and not allow_nan:
        raise ValueError(f"{name} must not be NaN")
    if math.isinf(v) and not allow_inf:
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _choice(x: Any, name: str, allowed: Sequence[str]) -> str:
    if not (isinstance(x, str) and x in allowed):
        raise ValueError(f"{name} must be one of {tuple(allowed)}, got {_short(x)}")
    return x


def _iso(t: np.datetime64) -> str:
    return str(np.datetime_as_string(np.datetime64(t, "us"), unit="us")) + "Z"


def _age_s(asof: np.datetime64, t: np.datetime64) -> float:
    return int((asof - t) // np.timedelta64(1, "us")) / _US_PER_S


def _ro_array(a: Any, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(a, dtype=dtype)
    out.setflags(write=False)
    return out


def _freeze(v: Any) -> Any:
    """Deep read-only copy: mappings -> MappingProxyType, lists / tuples -> tuples, arrays read-only."""
    if isinstance(v, Mapping):
        return MappingProxyType({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, np.ndarray):
        return _ro_array(v, v.dtype)
    return v


def _jsonable(v: Any) -> Any:
    """Plain JSON data: NaN -> None, arrays / tuples -> lists, instants -> ISO-8601 UTC text."""
    if isinstance(v, Mapping):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()] if v.dtype.kind != "M" else [_iso(x) for x in v]
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.datetime64):
        return _iso(v)
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        return None if not math.isfinite(f) else f
    if v is None or isinstance(v, str):
        return v
    raise TypeError(f"cannot serialize {type(v).__name__}")


def _nan_median(values: Sequence[float]) -> float:
    vals = [float(x) for x in values if math.isfinite(x)]
    return float(np.median(vals)) if vals else math.nan


# --------------------------------------------------------------------------------------------- #
# kernels (R1)
# --------------------------------------------------------------------------------------------- #
def box_payoff(S_T: Any, k1: Any, k2: Any) -> Any:
    """Box payoff (S - K1)+ - (S - K2)+ - (K1 - S)+ + (K2 - S)+ (= K2 - K1 for K1 < K2) [R-exact].

    R1 over the broadcast of ``S_T``, ``k1``, ``k2`` (per share). S_T >= 0; k1 < k2 wherever both
    are known; NaN propagates; +/-inf, None or bools raise ValueError naming the argument.
    """
    S = _real(S_T, "S_T")
    a = _real(k1, "k1")
    b = _real(k2, "k2")
    with np.errstate(invalid="ignore"):
        if np.any(S < 0):
            raise ValueError("S_T must be >= 0")
        if np.any(a < 0):
            raise ValueError("k1 must be >= 0")
        if np.any(a >= b):
            raise ValueError("k1 must be < k2 (a box needs K1 < K2)")
    scalar = S.ndim == 0 and a.ndim == 0 and b.ndim == 0
    out = (np.maximum(S - a, 0.0) - np.maximum(S - b, 0.0)
           - np.maximum(a - S, 0.0) + np.maximum(b - S, 0.0))
    return to_output(out, scalar)


def box_rate(B: Any, D: Any, tau: Any) -> Any:
    """Continuous ACT/365F box rate r = -ln(B / D) / tau [R-exact].

    R1 over the broadcast of ``B``, ``D``, ``tau``. NaN in any input propagates; B <= 0 gives NaN
    (never a log of a value <= 0; ``box_rate_points`` flags it ``invalid_price``); D <= 0 or
    tau <= 0 raise ValueError naming the argument; +/-inf in B, D or tau raises naming it (D-inf).
    """
    b = _real(B, "B")
    d = _real(D, "D")
    t = _real(tau, "tau")
    with np.errstate(invalid="ignore"):
        if np.any(d <= 0):
            raise ValueError("D (= K2 - K1) must be > 0")
        if np.any(t <= 0):
            raise ValueError("tau must be > 0 (ACT/365F years between the premium and payoff settlement)")
    scalar = b.ndim == 0 and d.ndim == 0 and t.ndim == 0
    bb, dd, tt = np.broadcast_arrays(b, d, t)
    with np.errstate(invalid="ignore"):
        ok = bb > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(ok, -np.log(np.where(ok, bb, 1.0) / dd) / tt, np.nan)
    return to_output(out, scalar)


def box_package_from_legs(c1_bid: Any, c1_ask: Any, c2_bid: Any, c2_ask: Any, p1_bid: Any, p1_ask: Any,
                          p2_bid: Any, p2_ask: Any) -> tuple[Any, Any, Any]:
    """Executable leg-combined package prices ``(bid, ask, mid)`` per share (BX3) [M].

    ask = C1a - C2b - P1b + P2a (buy the K1 call and K2 put, sell the K2 call and K1 put);
    bid = C1b - C2a - P1a + P2b; mid = C1m - C2m - P1m + P2m from the leg mids (bid + ask)/2. R1 over
    the broadcast of the eight leg quotes; NaN propagates; negative prices, +/-inf, None or bools raise
    ValueError naming the argument.
    """
    names = ("c1_bid", "c1_ask", "c2_bid", "c2_ask", "p1_bid", "p1_ask", "p2_bid", "p2_ask")
    vals = (c1_bid, c1_ask, c2_bid, c2_ask, p1_bid, p1_ask, p2_bid, p2_ask)
    arrs = []
    for n, v in zip(names, vals):
        a = _real(v, n)
        with np.errstate(invalid="ignore"):
            if np.any(a < 0):
                raise ValueError(f"{n} must be >= 0 (an option price)")
        arrs.append(a)
    scalar = all(a.ndim == 0 for a in arrs)
    c1b, c1a, c2b, c2a, p1b, p1a, p2b, p2a = np.broadcast_arrays(*arrs)
    ask = c1a - c2b - p1b + p2a
    bid = c1b - c2a - p1a + p2b
    mid = 0.5 * (c1b + c1a) - 0.5 * (c2b + c2a) - 0.5 * (p1b + p1a) + 0.5 * (p2b + p2a)
    return to_output(bid, scalar), to_output(ask, scalar), to_output(mid, scalar)


# --------------------------------------------------------------------------------------------- #
# value types
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class BoxQuote:
    """One side of one box package (value type; measure "traded").

    ``package_price`` per share (NaN only with the flag "missing_leg"; +/-inf and B <= 0 are accepted
    here and flagged ``invalid_price`` by ``box_rate_points``). ``timestamp`` (quote time),
    ``premium_settlement`` (when the package premium settles; listed options: trade + 1 business day)
    and ``payoff_settlement`` (the AM / PM settlement instant, or the payoff cash date by the
    caller's convention) are UTC instants (datetime64, aware / naive-UTC datetime or ISO text with a
    time of day). ``tau`` = year_fraction(premium_settlement, payoff_settlement) ACT/365F (BX2), or
    ``snapshot_tau`` when ``tau_source == "snapshot_tau"`` (boxes built from a snapshot without
    instants; the instants then agree with it to one microsecond).

    Raises ValueError naming the field for: K1 >= K2, non-finite or None strikes, unknown side /
    source / firmness / assembly / style / tau_source / flag, premium_settlement < timestamp,
    payoff_settlement <= premium_settlement, a non-positive multiplier, and source "option_chain"
    without assembly "leg_combined" and firmness "firm".
    """

    k1: float
    k2: float
    side: str
    package_price: float
    source: str
    firmness: str
    timestamp: np.datetime64
    premium_settlement: np.datetime64
    payoff_settlement: np.datetime64
    assembly: str = "native_package"
    style: str = "european"
    multiplier: float = 100.0
    flags: tuple[str, ...] = ()
    tau_source: str = "cash_flow_instants"
    snapshot_tau: float | None = None

    def __post_init__(self) -> None:
        put = lambda k, v: object.__setattr__(self, k, v)     # noqa: E731 (frozen dataclass)
        k1 = _scalar_number(self.k1, "k1")
        k2 = _scalar_number(self.k2, "k2")
        if k1 < 0:
            raise ValueError(f"k1 must be >= 0, got {k1!r}")
        if not k1 < k2:
            raise ValueError(f"k1 must be < k2 (a box needs K1 < K2), got k1={k1!r}, k2={k2!r}")
        put("k1", k1)
        put("k2", k2)
        _choice(self.side, "side", QUOTE_SIDES)
        _choice(self.source, "source", BOX_SOURCES)
        _choice(self.firmness, "firmness", FIRMNESS)
        _choice(self.assembly, "assembly", ASSEMBLIES)
        _choice(self.style, "style", STYLES)
        _choice(self.tau_source, "tau_source", TAU_SOURCES)
        if self.flags is None or isinstance(self.flags, str) or not isinstance(self.flags, Iterable):
            raise ValueError(f"flags must be a sequence of QC flag names, got {_short(self.flags)}")
        flags: list[str] = []
        for f in self.flags:
            _choice(f, "flags", QC_FLAGS)
            if f not in flags:
                flags.append(f)
        put("flags", tuple(flags))
        price = _scalar_number(self.package_price, "package_price", allow_nan=True, allow_inf=True)
        if math.isnan(price) and "missing_leg" not in flags:
            raise ValueError("package_price is NaN: a missing package price needs the flag 'missing_leg'")
        put("package_price", price)
        mult = _scalar_number(self.multiplier, "multiplier")
        if mult <= 0:
            raise ValueError(f"multiplier must be > 0, got {mult!r}")
        put("multiplier", mult)
        ts = to_utc_instant(self.timestamp, "timestamp")
        prem = to_utc_instant(self.premium_settlement, "premium_settlement")
        pay = to_utc_instant(self.payoff_settlement, "payoff_settlement")
        if prem < ts:
            raise ValueError(f"premium_settlement {_iso(prem)} is before the quote timestamp {_iso(ts)} "
                             "(the premium cannot settle before the trade)")
        if not pay > prem:
            raise ValueError(f"payoff_settlement {_iso(pay)} must be after premium_settlement {_iso(prem)}")
        put("timestamp", ts)
        put("premium_settlement", prem)
        put("payoff_settlement", pay)
        if self.source == "option_chain" and (self.assembly != "leg_combined" or self.firmness != "firm"):
            raise ValueError("source 'option_chain' requires assembly 'leg_combined' and firmness 'firm' "
                             f"(got assembly {self.assembly!r}, firmness {self.firmness!r})")
        if self.tau_source == "snapshot_tau":
            st = _scalar_number(self.snapshot_tau, "snapshot_tau")
            if st <= 0:
                raise ValueError(f"snapshot_tau must be > 0, got {st!r}")
            gap = abs(float(year_fraction(prem, pay)) - st)
            if gap > _ONE_US_YEARS:
                raise ValueError("snapshot_tau disagrees with the settlement instants by more than one "
                                 f"microsecond ({gap!r} years)")
            put("snapshot_tau", st)
        elif self.snapshot_tau is not None:
            raise ValueError("snapshot_tau is only for tau_source 'snapshot_tau' (cash-flow quotes take tau "
                             "from their instants)")

    @property
    def D(self) -> float:
        """Box notional per share, K2 - K1."""
        return self.k2 - self.k1

    @property
    def tau(self) -> float:
        """ACT/365F years from the premium settlement to the payoff settlement (BX2)."""
        if self.tau_source == "snapshot_tau":
            return float(self.snapshot_tau)
        return float(year_fraction(self.premium_settlement, self.payoff_settlement))

    @property
    def measure(self) -> str:
        """Always "traded" (BX7)."""
        return _MEASURE


@dataclass(frozen=True, kw_only=True)
class BoxConfig:
    """QC and waterfall settings (owner question 20 defaults; BX4-BX6).

    ``half_life_s`` (> 0) last-sale weight half-life in seconds; ``stale_after_s`` (> 0 or None for
    never stale) firm-tier staleness limit in seconds; ``wide_threshold`` (>= 0) rate width above which
    a pair is flagged ``wide``; ``r_min`` (finite, may be negative) lowest accepted rate;
    ``positive_rate_regime`` (bool) excludes B >= D quotes; ``pair_aggregation`` in
    ``PAIR_AGGREGATIONS``; ``allow_american`` (bool) admits American quotes, flagged. Invalid values
    raise ValueError naming the field.
    """

    half_life_s: float = 1800.0
    stale_after_s: float | None = 86400.0
    wide_threshold: float = 0.005
    r_min: float = -0.05
    positive_rate_regime: bool = False
    pair_aggregation: str = "median"
    allow_american: bool = False

    def __post_init__(self) -> None:
        put = lambda k, v: object.__setattr__(self, k, v)     # noqa: E731
        h = _scalar_number(self.half_life_s, "half_life_s")
        if h <= 0:
            raise ValueError(f"half_life_s must be > 0, got {h!r}")
        put("half_life_s", h)
        if self.stale_after_s is not None:
            s = _scalar_number(self.stale_after_s, "stale_after_s")
            if s <= 0:
                raise ValueError(f"stale_after_s must be > 0 or None, got {s!r}")
            put("stale_after_s", s)
        w = _scalar_number(self.wide_threshold, "wide_threshold")
        if w < 0:
            raise ValueError(f"wide_threshold must be >= 0, got {w!r}")
        put("wide_threshold", w)
        put("r_min", _scalar_number(self.r_min, "r_min"))
        for name in ("positive_rate_regime", "allow_american"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be a bool, got {_short(getattr(self, name))}")
            put(name, bool(getattr(self, name)))
        _choice(self.pair_aggregation, "pair_aggregation", PAIR_AGGREGATIONS)


@dataclass(frozen=True, kw_only=True, eq=False)
class BoxRatePoint:
    """Two-sided box rates at one payoff settlement (decimal per year, continuous ACT/365F).

    ``rate_bid`` = borrow (from the package bid), ``rate_ask`` = lend (from the package ask),
    ``rate_mid`` from the package mid. ``tier`` is the waterfall tier used ("none" with NaN rates and
    ``diagnostics["status"] = "no_valid_quote"`` when no tier had a valid quote);
    ``premium_settlement`` is the latest premium settlement of the quotes used (all are listed in
    ``diagnostics["premium_settlements"]``) and ``tau`` its ACT/365F year fraction to the payoff
    settlement (or the carried snapshot tau). ``staleness_s``: seconds from the newest quote used to
    asof. ``qc_flags``: every flag raised at this settlement (all tiers), in ``QC_FLAGS`` order;
    counts per flag and per exclusion are in ``diagnostics``. Measure "traded".
    """

    payoff_settlement: np.datetime64
    premium_settlement: np.datetime64
    tau: float
    tau_source: str
    rate_bid: float
    rate_mid: float
    rate_ask: float
    convention: str
    tier: str
    sources_used: tuple[str, ...]
    assembly: tuple[str, ...]
    n_quotes: int
    staleness_s: float
    qc_flags: tuple[str, ...]
    measure: str
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = lambda k, v: object.__setattr__(self, k, v)     # noqa: E731
        validate_measure(self.measure)
        for k in ("tau", "rate_bid", "rate_mid", "rate_ask", "staleness_s"):
            put(k, float(getattr(self, k)))
        put("n_quotes", int(self.n_quotes))
        for k in ("sources_used", "assembly", "qc_flags"):
            put(k, tuple(getattr(self, k)))
        put("diagnostics", _freeze(dict(self.diagnostics)))

    def to_record(self) -> dict:
        """Plain JSON data (measure, both instants as ISO-8601 UTC text, NaN as None)."""
        return _jsonable({
            "payoff_settlement": self.payoff_settlement, "premium_settlement": self.premium_settlement,
            "tau": self.tau, "tau_source": self.tau_source, "rate_bid": self.rate_bid,
            "rate_mid": self.rate_mid, "rate_ask": self.rate_ask, "convention": self.convention,
            "tier": self.tier, "sources_used": self.sources_used, "assembly": self.assembly,
            "n_quotes": self.n_quotes, "staleness_s": self.staleness_s, "qc_flags": self.qc_flags,
            "measure": self.measure, "diagnostics": self.diagnostics,
        })


@dataclass(frozen=True, kw_only=True, eq=False)
class BoxCurves:
    """Bid (borrow), mid and ask (lend) discount curves from box rate points (BX8).

    Each curve is ``DiscountCurve.from_discount_factors(tau_i, exp(-r_i tau_i))`` over the points
    whose rate on that side is finite (None when none is); ``pillars`` are all the points' tau;
    ``origin`` is their common premium settlement (curve time 0). ``measures``: pillars ("traded",),
    interpolated ("Q-model-free",).
    """

    mid: DiscountCurve | None
    bid: DiscountCurve | None
    ask: DiscountCurve | None
    pillars: np.ndarray
    origin: np.datetime64
    measures: Mapping[str, tuple[str, ...]]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "pillars", _ro_array(self.pillars))
        for labels in self.measures.values():
            for lab in labels:
                validate_measure(lab)
        object.__setattr__(self, "measures", _freeze(dict(self.measures)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))

    def to_record(self) -> dict:
        """Plain JSON data: origin, pillars, per-side pillar times and discount factors, measures."""
        sides = {}
        for name in ("bid", "mid", "ask"):
            c = getattr(self, name)
            sides[name] = None if c is None else {"times": c.times, "dfs": c.dfs,
                                                  "extrapolation": c.extrapolation}
        return _jsonable({"origin": self.origin, "pillars": self.pillars, "curves": sides,
                          "convention": RATE_CONVENTION, "measures": self.measures,
                          "diagnostics": self.diagnostics})


@dataclass(frozen=True, kw_only=True, eq=False)
class DeviationReport:
    """Box rates minus curve rates on one basis (continuous ACT/365F), per point and curve.

    ``tau`` (n,), ``rate_*`` (n,), ``delta_*`` (n_curves, n) = r_box - curve rate (row i for
    ``curve_names[i]``). ``measures``: rates ("traded",), deviations ("traded", curve labels...).
    """

    tau: np.ndarray
    curve_names: tuple[str, ...]
    rate_bid: np.ndarray
    rate_mid: np.ndarray
    rate_ask: np.ndarray
    delta_bid: np.ndarray
    delta_mid: np.ndarray
    delta_ask: np.ndarray
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        for k in ("tau", "rate_bid", "rate_mid", "rate_ask", "delta_bid", "delta_mid", "delta_ask"):
            object.__setattr__(self, k, _ro_array(getattr(self, k)))
        object.__setattr__(self, "curve_names", tuple(self.curve_names))
        for labels in self.measures.values():
            for lab in labels:
                validate_measure(lab)
        object.__setattr__(self, "measures", _freeze(dict(self.measures)))
        object.__setattr__(self, "units", _freeze(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))

    def to_record(self) -> dict:
        """Plain JSON data (arrays as lists, NaN as None) with the measures."""
        return _jsonable({k: getattr(self, k) for k in (
            "tau", "curve_names", "rate_bid", "rate_mid", "rate_ask", "delta_bid", "delta_mid",
            "delta_ask", "measures", "units", "diagnostics")})


# --------------------------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------------------------- #
def box_quotes_from_records(records: Iterable[Mapping[str, Any]]) -> tuple[BoxQuote, ...]:
    """``BoxQuote`` objects from plain JSON-decoded records (e.g. ``json.load`` of a file) [M].

    Each record is a mapping with exactly the ``BOX_RECORD_FIELDS`` keys: numbers as JSON numbers
    (``package_price`` null = NaN, which needs the flag "missing_leg"), instants as ISO-8601 UTC text
    with a time of day, ``flags`` a list of QC flag names. A missing or unknown key, or an invalid
    value, raises ValueError naming the record index and the field.
    """
    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise ValueError(f"records must be an iterable of mappings, got {_short(records)}")
    out = []
    want = set(BOX_RECORD_FIELDS)
    for i, rec in enumerate(records):
        where = f"records[{i}]"
        if not isinstance(rec, Mapping):
            raise ValueError(f"{where} must be a mapping, got {_short(rec)}")
        keys = set(rec)
        missing = [k for k in BOX_RECORD_FIELDS if k not in keys]
        if missing:
            raise ValueError(f"{where}: missing field {missing[0]!r}")
        unknown = sorted(str(k) for k in keys - want)
        if unknown:
            raise ValueError(f"{where}: unknown field {unknown[0]!r}")
        kw: dict[str, Any] = {}
        for f in ("timestamp", "premium_settlement", "payoff_settlement"):
            if not isinstance(rec[f], str):
                raise ValueError(f"{where}: field {f!r} must be ISO-8601 UTC text, got {_short(rec[f])}")
            kw[f] = rec[f]
        price = rec["package_price"]
        kw["package_price"] = math.nan if price is None else price
        flags = rec["flags"]
        if not isinstance(flags, (list, tuple)):
            raise ValueError(f"{where}: field 'flags' must be a list, got {_short(flags)}")
        kw["flags"] = tuple(flags)
        for f in ("k1", "k2", "side", "source", "firmness", "assembly", "style", "multiplier"):
            kw[f] = rec[f]
        try:
            out.append(BoxQuote(**kw))
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
    return tuple(out)


# --------------------------------------------------------------------------------------------- #
# snapshot adapter (leg-combined boxes)
# --------------------------------------------------------------------------------------------- #
def _match_tau(key: Any, expiries: np.ndarray, name: str) -> float:
    k = _scalar_number(key, f"{name} key")
    hit = expiries[expiries == k]
    if hit.size == 0:
        raise ValueError(f"{name}: tau {k!r} is not an expiry of the snapshot {expiries.tolist()}")
    return float(hit[0])


def _pair_list(seq: Any, name: str) -> list[tuple[float, float]]:
    if seq is None or isinstance(seq, (str, Mapping)) or not isinstance(seq, Iterable):
        raise ValueError(f"{name} must be 'adjacent', a sequence of (k1, k2) pairs or a mapping tau -> "
                         f"sequence, got {_short(seq)}")
    out = []
    for p in seq:
        try:
            a, b = p
        except (TypeError, ValueError):
            raise ValueError(f"{name}: each pair must be (k1, k2), got {_short(p)}") from None
        a = _scalar_number(a, f"{name} k1")
        b = _scalar_number(b, f"{name} k2")
        if not 0 <= a < b:
            raise ValueError(f"{name}: a pair needs 0 <= k1 < k2, got ({a!r}, {b!r})")
        out.append((a, b))
    return out


def boxes_from_snapshot(snapshot: OptionChainSnapshot, *, premium_settlement: Any = None,
                        payoff_settlement: Any = None, pairs: Any = "adjacent",
                        allow_american: bool = False) -> tuple[BoxQuote, ...]:
    """Leg-combined box quotes (bid, ask, mid) per expiry and strike pair of an option chain [M].

    Package prices follow BX3 (``box_package_from_legs`` for bid / ask; the mid from the snapshot's
    leg mids, C1m - C2m - P1m + P2m). Every quote has source "option_chain", assembly "leg_combined",
    firmness "firm", timestamp = ``snapshot.asof``, the snapshot's style and multiplier.

    ``pairs``: "adjacent" (consecutive strikes of each expiry that have both a call and a put row),
    a sequence of (k1, k2) applied to every expiry, or a mapping tau -> sequence (only those expiries).
    Instants: both given -> ``premium_settlement`` (one UTC instant) and ``payoff_settlement`` (an
    instant for a single expiry or a mapping tau -> instant), tau_source "cash_flow_instants"; both
    None -> premium = asof, payoff = asof + tau (to the microsecond), tau_source "snapshot_tau" with tau
    carried from the snapshot (``BoxQuote.snapshot_tau``); exactly one None raises naming the other.
    A missing leg row or a NaN leg quote gives a NaN side flagged "missing_leg"; a crossed leg row
    (bid > ask) flags the pair's quotes "crossed" (never dropped). An American snapshot raises naming
    ``style`` unless ``allow_american=True``, which flags every quote "american_early_exercise".
    """
    if not isinstance(snapshot, OptionChainSnapshot):
        raise ValueError(f"snapshot must be an OptionChainSnapshot, got {type(snapshot).__name__}")
    if not isinstance(allow_american, (bool, np.bool_)):
        raise ValueError(f"allow_american must be a bool, got {_short(allow_american)}")
    american = snapshot.style == "american"
    if american and not allow_american:
        raise ValueError("style: an American chain gives early-exercise-biased box prices, not a discount "
                         "rate (BX1); pass allow_american=True to build flagged quotes")
    if (premium_settlement is None) != (payoff_settlement is None):
        missing = "payoff_settlement" if payoff_settlement is None else "premium_settlement"
        raise ValueError(f"{missing} is required when the other settlement instant is given (pass both "
                         "cash-flow instants, or neither to carry the snapshot tau)")
    expiries = snapshot.expiries
    # pairs per expiry
    if isinstance(pairs, str):
        if pairs != "adjacent":
            raise ValueError(f"pairs must be 'adjacent', a sequence of (k1, k2) or a mapping, got {pairs!r}")
        plan = {float(t): None for t in expiries}
    elif isinstance(pairs, Mapping):
        plan = {}
        for key, seq in pairs.items():
            plan[_match_tau(key, expiries, "pairs")] = _pair_list(seq, "pairs")
    else:
        lst = _pair_list(pairs, "pairs")
        plan = {float(t): lst for t in expiries}
    asof = snapshot.asof
    if premium_settlement is None:
        prem_all = asof
        pay_of: Any = None
    else:
        prem_all = to_utc_instant(premium_settlement, "premium_settlement")
        if isinstance(payoff_settlement, Mapping):
            pay_of = {_match_tau(k, expiries, "payoff_settlement"): to_utc_instant(v, "payoff_settlement")
                      for k, v in payoff_settlement.items()}
        else:
            one = to_utc_instant(payoff_settlement, "payoff_settlement")
            if len(plan) != 1:
                raise ValueError("payoff_settlement: one instant was given for several expiries; pass a "
                                 "mapping tau -> instant")
            pay_of = {next(iter(plan)): one}
    flags_all: tuple[str, ...] = ("american_early_exercise",) if american else ()
    tau_rows, K_rows, right_rows = snapshot.tau, snapshot.K, snapshot.right
    out: list[BoxQuote] = []
    for t in sorted(plan):
        rows = np.flatnonzero(tau_rows == t)
        legs: dict[tuple[float, str], int] = {(float(K_rows[i]), str(right_rows[i])): int(i) for i in rows}
        if plan[t] is None:
            ks = sorted({k for (k, r) in legs if (k, "call") in legs and (k, "put") in legs})
            pair_seq = list(zip(ks[:-1], ks[1:]))
        else:
            pair_seq = plan[t]
        if not pair_seq:
            continue
        if pay_of is None:
            pay = asof + np.timedelta64(int(round(t * DAYS_PER_YEAR * _US_PER_DAY)), "us")
            extra = {"tau_source": "snapshot_tau", "snapshot_tau": t}
        else:
            if t not in pay_of:
                raise ValueError(f"payoff_settlement: no instant for the expiry tau = {t!r}")
            pay = pay_of[t]
            extra = {}
        for k1, k2 in pair_seq:
            flags = set(flags_all)
            bid_ask = []
            mids = []
            for k, right in ((k1, "call"), (k2, "call"), (k1, "put"), (k2, "put")):
                i = legs.get((k, right))
                if i is None:
                    bid_ask.append((math.nan, math.nan))
                    mids.append(math.nan)
                    continue
                b, a, m = float(snapshot.bid[i]), float(snapshot.ask[i]), float(snapshot.mid[i])
                if b > a:
                    flags.add("crossed")
                bid_ask.append((b, a))
                mids.append(m)
            (c1b, c1a), (c2b, c2a), (p1b, p1a), (p2b, p2a) = bid_ask
            bid, ask, _ = box_package_from_legs(c1b, c1a, c2b, c2a, p1b, p1a, p2b, p2a)
            mid = mids[0] - mids[1] - mids[2] + mids[3]
            quotes = {"bid": bid, "ask": ask, "mid": mid}
            for side in ("bid", "ask", "mid"):
                price = quotes[side]
                f = set(flags)
                if math.isnan(price):
                    f.add("missing_leg")
                out.append(BoxQuote(
                    k1=k1, k2=k2, side=side, package_price=price, source="option_chain", firmness="firm",
                    timestamp=asof, premium_settlement=prem_all, payoff_settlement=pay,
                    assembly="leg_combined", style=snapshot.style, multiplier=snapshot.multiplier,
                    flags=tuple(x for x in QC_FLAGS if x in f), **extra))
    return tuple(out)


# --------------------------------------------------------------------------------------------- #
# QC and the waterfall
# --------------------------------------------------------------------------------------------- #
def _tier_of(q: BoxQuote) -> str:
    if q.source == "box_index":
        return "box_index"
    if q.source == "dealer_run":
        return "dealer_run"
    if q.firmness == "firm":
        return "firm"
    if q.firmness == "last_sale":
        return "last_sale"
    return _NO_TIER


@dataclass
class _QC:
    index: int
    quote: BoxQuote
    tau: float
    rate: float
    age_s: float
    flags: tuple[str, ...]
    excluded: bool               # by the BX4 rules that apply to every tier
    excluded_by: tuple[str, ...]
    stale: bool


def _quote_qc(i: int, q: BoxQuote, asof: np.datetime64, cfg: BoxConfig) -> _QC:
    tau = q.tau
    B, D = q.package_price, q.D
    flags: list[str] = []
    excluded_by: list[str] = []
    rate = math.nan
    if "missing_leg" in q.flags or math.isnan(B):
        flags.append("missing_leg")
        excluded_by.append("missing_leg")
    elif not math.isfinite(B) or B <= 0:
        flags.append("invalid_price")
        excluded_by.append("invalid_price")
    else:
        rate = box_rate(B, D, tau)
        if B >= D:
            flags.append("nonpositive_rate")
            if cfg.positive_rate_regime:
                excluded_by.append("nonpositive_rate")
        if rate < cfg.r_min:
            flags.append("below_r_min")
            excluded_by.append("below_r_min")
    if "crossed" in q.flags:
        flags.append("crossed")
        excluded_by.append("crossed")
    age = _age_s(asof, q.timestamp)
    stale = cfg.stale_after_s is not None and age > cfg.stale_after_s
    if stale:
        flags.append("stale")
    if q.style == "american" or "american_early_exercise" in q.flags:
        flags.append("american_early_exercise")
    return _QC(i, q, tau, rate, age, tuple(flags), bool(excluded_by), tuple(excluded_by), stale)


def _side_rate(items: list[_QC], pick: str) -> tuple[float, float, list[_QC], float]:
    """(price, rate, quotes used, common tau) of one side; pick "max" / "min" (best, ties latest) or
    "median".

    Equal tau on the side: by price (median price; highest / lowest price). Different tau (different
    premium settlements at one payoff settlement, contract §8.1): each quote's rate uses its own tau
    and the rule combines rates: the median of the rates; "max" (best bid) = the lowest borrow rate,
    "min" (best ask) = the highest lend rate. Price order and rate order agree at equal tau. The
    price and the common tau are NaN for a mixed-tau median.
    """
    if not items:
        return math.nan, math.nan, [], math.nan
    same_tau = len({c.tau for c in items}) == 1
    if pick == "median":
        if same_tau:
            price = float(np.median([c.quote.package_price for c in items]))
            return price, box_rate(price, items[0].quote.D, items[0].tau), list(items), items[0].tau
        return math.nan, float(np.median([c.rate for c in items])), list(items), math.nan
    sign = 1.0 if pick == "max" else -1.0
    if same_tau:
        best = max(items, key=lambda c: (sign * c.quote.package_price, c.quote.timestamp))
    else:
        best = max(items, key=lambda c: (-sign * c.rate, c.quote.timestamp))
    return best.quote.package_price, best.rate, [best], best.tau


def _pair_two_sided(items: list[_QC], tier: str) -> dict:
    by = {s: [c for c in items if c.quote.side == s] for s in ("bid", "ask", "mid")}
    pick_bid, pick_ask = ("max", "min") if tier == "firm" else ("median", "median")
    pb, rb, ub, tb = _side_rate(by["bid"], pick_bid)
    pa, ra, ua, ta = _side_rate(by["ask"], pick_ask)
    one_tau = bool(ub and ua and tb == ta)          # NaN (a mixed-tau median side) never compares equal
    # crossed: bid price above ask price at one tau; across different tau, borrow rate below lend rate
    crossed = bool(ub and ua and (pb > pa if one_tau else rb < ra))
    used = ub + ua
    if ub and ua:
        rm = box_rate(0.5 * (pb + pa), items[0].quote.D, tb) if one_tau else 0.5 * (rb + ra)
    elif by["mid"]:
        _, rm, um, _ = _side_rate(by["mid"], "median")
        used = used + um
    else:
        rm = math.nan
    return {"rate_bid": rb, "rate_ask": ra, "rate_mid": rm, "crossed": crossed, "used": used}


def box_rate_points(quotes: Iterable[BoxQuote], *, asof: Any,
                    config: BoxConfig = BoxConfig()) -> tuple[BoxRatePoint, ...]:
    """Point-in-time two-sided box rates, one point per payoff settlement, sorted by it [M].

    QC per BX4, the tier waterfall per BX5 and the pair aggregation per BX6 (module docstring). Each
    quote's rate uses its own tau (BX2). Quotes with timestamp > ``asof`` are ignored and counted
    (``diagnostics["n_future_dated"]``, over the whole input); a quote whose payoff settlement is at
    or before ``asof`` raises naming it; an American quote raises naming ``style`` unless
    ``config.allow_american``. Results are outside R1 (one ``BoxRatePoint`` per settlement).
    """
    if not isinstance(config, BoxConfig):
        raise ValueError(f"config must be a BoxConfig, got {type(config).__name__}")
    asof_i = to_utc_instant(asof, "asof")
    if quotes is None or isinstance(quotes, (str, BoxQuote)) or not isinstance(quotes, Iterable):
        raise ValueError(f"quotes must be an iterable of BoxQuote, got {_short(quotes)}")
    qlist = list(quotes)
    n_future = 0
    groups: dict[np.datetime64, list[tuple[int, BoxQuote]]] = {}
    for i, q in enumerate(qlist):
        if not isinstance(q, BoxQuote):
            raise ValueError(f"quotes[{i}] must be a BoxQuote, got {type(q).__name__}")
        if q.timestamp > asof_i:
            n_future += 1
            continue
        if (q.style == "american" or "american_early_exercise" in q.flags) and not config.allow_american:
            raise ValueError(f"style: quotes[{i}] is an American box (early-exercise premia make its rate a "
                             "non-discount rate, BX1); set BoxConfig(allow_american=True) to keep it flagged")
        if not q.payoff_settlement > asof_i:
            raise ValueError(f"quotes[{i}]: payoff_settlement {_iso(q.payoff_settlement)} is at or before "
                             f"asof {_iso(asof_i)}")
        groups.setdefault(q.payoff_settlement, []).append((i, q))
    points = []
    for settle in sorted(groups):
        qcs = [_quote_qc(i, q, asof_i, config) for i, q in groups[settle]]
        flag_counts = {f: sum(f in c.flags for c in qcs) for f in QC_FLAGS}
        excluded_counts = {f: sum(f in c.excluded_by for c in qcs) for f in QC_FLAGS}
        excluded_counts["stale_firm"] = sum(c.stale and not c.excluded and _tier_of(c.quote) == "firm"
                                            for c in qcs)
        excluded_counts["crossed_pairs"] = 0
        n_no_tier = sum(_tier_of(c.quote) == _NO_TIER for c in qcs)
        chosen = None
        next_valid_tier = None
        n_unusable_side = 0
        for tier in TIERS:
            members = [c for c in qcs if _tier_of(c.quote) == tier]
            valid = [c for c in members if not c.excluded and not (tier == "firm" and c.stale)]
            if tier in ("firm", "dealer_run"):
                if chosen is None:
                    n_unusable_side += sum(c.quote.side == "trade" for c in valid)
                valid = [c for c in valid if c.quote.side in ("bid", "ask", "mid")]
            if valid:
                if chosen is None:
                    chosen = (tier, valid)
                else:                     # the next tier with a valid quote (diagnostics only)
                    next_valid_tier = tier
                    break
        pair_rows = []
        used: list[_QC] = []
        point_flags = {f for c in qcs for f in c.flags}
        if chosen is not None:
            tier, valid = chosen
            by_pair: dict[tuple[float, float], list[_QC]] = {}
            for c in valid:
                by_pair.setdefault((c.quote.k1, c.quote.k2), []).append(c)
            for key in sorted(by_pair):
                items = by_pair[key]
                if tier in ("firm", "dealer_run"):
                    res = _pair_two_sided(items, tier)
                    if res["crossed"]:
                        # counts are per quote (every quote of the pair is excluded); pairs separately
                        flag_counts["crossed"] += len(items)
                        excluded_counts["crossed"] += len(items)
                        excluded_counts["crossed_pairs"] += 1
                        point_flags.add("crossed")
                        pair_rows.append({"k1": key[0], "k2": key[1], "rate_bid": math.nan,
                                          "rate_mid": math.nan, "rate_ask": math.nan, "width": math.nan,
                                          "wide": False, "crossed": True, "n_quotes": len(items)})
                        continue
                elif tier == "last_sale":
                    ages = np.array([c.age_s for c in items])
                    w = 2.0 ** (-ages / config.half_life_s)
                    rates = np.array([c.rate for c in items])
                    res = {"rate_bid": math.nan, "rate_ask": math.nan,
                           "rate_mid": float(np.sum(w * rates) / np.sum(w)), "used": list(items),
                           "weights": tuple(float(x) for x in w / np.sum(w))}
                else:   # box_index: the latest level, mid only
                    latest = max(items, key=lambda c: c.quote.timestamp)
                    res = {"rate_bid": math.nan, "rate_ask": math.nan, "rate_mid": latest.rate,
                           "used": [latest]}
                width = res["rate_bid"] - res["rate_ask"]
                wide = bool(math.isfinite(width) and width > config.wide_threshold)
                if wide:
                    flag_counts["wide"] += 1
                    point_flags.add("wide")
                row = {"k1": key[0], "k2": key[1], "rate_bid": res["rate_bid"], "rate_mid": res["rate_mid"],
                       "rate_ask": res["rate_ask"], "width": width, "wide": wide, "crossed": False,
                       "n_quotes": len(items)}
                if "weights" in res:
                    row["weights"] = res["weights"]
                pair_rows.append(row)
                used.extend(res["used"])
        live = [r for r in pair_rows if not r["crossed"]]
        if live:
            widths = [(r["width"], (r["k1"], r["k2"]), r) for r in live if math.isfinite(r["width"])]
            if config.pair_aggregation == "tightest" and widths:
                best = min(widths, key=lambda x: (x[0], x[1]))[2]
                agg = {s: best[s] for s in ("rate_bid", "rate_mid", "rate_ask")}
                agg_rule = "tightest"
            else:
                agg = {s: _nan_median([r[s] for r in live]) for s in ("rate_bid", "rate_mid", "rate_ask")}
                agg_rule = "median"
        else:
            agg = {"rate_bid": math.nan, "rate_mid": math.nan, "rate_ask": math.nan}
            agg_rule = "none"
        ref = used if used else [c for c in qcs]
        sources_tau = {c.quote.tau_source for c in ref}
        if len(sources_tau) > 1:
            raise ValueError(f"quotes: payoff settlement {_iso(settle)} mixes tau sources {sorted(sources_tau)}")
        latest_prem = max(c.quote.premium_settlement for c in ref)
        tau_q = next(c for c in ref if c.quote.premium_settlement == latest_prem).tau
        if chosen is None:
            status = "no_valid_quote"
        elif not live:
            status = "all_pairs_crossed"
        else:
            status = "ok"
        if status != "all_pairs_crossed":
            next_valid_tier = None
        diag = {
            "status": status, "next_valid_tier": next_valid_tier, "asof": asof_i,
            "n_quotes_at_settlement": len(qcs),
            "n_future_dated": n_future, "flag_counts": flag_counts, "excluded_counts": excluded_counts,
            "n_excluded": sum(c.excluded or (c.stale and _tier_of(c.quote) == "firm") for c in qcs),
            "n_no_tier": n_no_tier, "n_unusable_side": n_unusable_side,
            "pair_aggregation": agg_rule, "pairs": pair_rows,
            "quote_indices": tuple(sorted({c.index for c in used})),
            "premium_settlements": tuple(sorted({c.quote.premium_settlement for c in used})),
            "tau_by_premium_settlement": tuple(sorted({(c.quote.premium_settlement, c.tau) for c in used})),
        }
        points.append(BoxRatePoint(
            payoff_settlement=settle, premium_settlement=latest_prem, tau=tau_q,
            tau_source=next(iter(sources_tau)), rate_bid=agg["rate_bid"], rate_mid=agg["rate_mid"],
            rate_ask=agg["rate_ask"], convention=RATE_CONVENTION,
            tier=chosen[0] if chosen is not None else _NO_TIER,
            sources_used=tuple(sorted({c.quote.source for c in used})),
            assembly=tuple(sorted({c.quote.assembly for c in used})), n_quotes=len({c.index for c in used}),
            staleness_s=min((c.age_s for c in used), default=math.nan),
            qc_flags=tuple(f for f in QC_FLAGS if f in point_flags), measure=_MEASURE, diagnostics=diag))
    return tuple(points)


# --------------------------------------------------------------------------------------------- #
# curves and deviations
# --------------------------------------------------------------------------------------------- #
def _check_points(points: Any) -> list[BoxRatePoint]:
    if points is None or isinstance(points, (str, BoxRatePoint)) or not isinstance(points, Iterable):
        raise ValueError(f"points must be a sequence of BoxRatePoint, got {_short(points)}")
    pts = list(points)
    if not pts:
        raise ValueError("points must not be empty")
    for i, p in enumerate(pts):
        if not isinstance(p, BoxRatePoint):
            raise ValueError(f"points[{i}] must be a BoxRatePoint, got {type(p).__name__}")
    return pts


def box_curves(points: Iterable[BoxRatePoint], *, extrapolation: str = "flat_forward") -> BoxCurves:
    """Bid, mid and ask discount curves through box rate points (BX8) [M].

    Pillars are the points' tau (strictly increasing after sorting by payoff settlement; equal tau
    raise naming points); the discount factor on a side is exp(-r tau) = B / D. All points must share
    one premium settlement (the curve origin; filter first), else ValueError naming points. A side
    with NaN rates uses its finite pillars only (dropped pillars in diagnostics); no finite rate gives
    None. A pillar with B > D passes through ``core.curves.NegativeForwardWarning``; B = D gives a zero
    rate and no warning. ``extrapolation`` as ``DiscountCurve`` ("flat_forward" | "flat_zero").
    """
    pts = sorted(_check_points(points), key=lambda p: p.payoff_settlement)
    origins = {p.premium_settlement for p in pts}
    if len(origins) != 1:
        raise ValueError("points: the curve needs one common premium settlement (curve time 0); got "
                         f"{sorted(_iso(o) for o in origins)} - filter the points first")
    if not (isinstance(extrapolation, str) and extrapolation in ("flat_forward", "flat_zero")):
        raise ValueError(f"extrapolation must be 'flat_forward' or 'flat_zero', got {_short(extrapolation)}")
    tau = np.array([p.tau for p in pts], dtype=float)
    if np.any(np.diff(tau) <= 0):
        raise ValueError("points: pillar tau must be strictly increasing (two points share a tau)")
    curves: dict[str, DiscountCurve | None] = {}
    dropped: dict[str, tuple[float, ...]] = {}
    for side, attr in (("mid", "rate_mid"), ("bid", "rate_bid"), ("ask", "rate_ask")):
        r = np.array([getattr(p, attr) for p in pts], dtype=float)
        ok = np.isfinite(r)
        dropped[side] = tuple(float(x) for x in tau[~ok])
        curves[side] = (DiscountCurve.from_discount_factors(tau[ok], np.exp(-r[ok] * tau[ok]),
                                                            extrapolation=extrapolation)
                        if ok.any() else None)
    diag = {"dropped_pillars": dropped, "n_points": len(pts), "extrapolation": extrapolation,
            "payoff_settlements": tuple(p.payoff_settlement for p in pts),
            "tiers": tuple(p.tier for p in pts)}
    return BoxCurves(mid=curves["mid"], bid=curves["bid"], ask=curves["ask"], pillars=tau,
                     origin=next(iter(origins)),
                     measures={"pillars": ("traded",), "interpolated": ("Q-model-free",)}, diagnostics=diag)


def theo_deviation(points: Iterable[BoxRatePoint], curves: Mapping[str, DiscountCurve], *,
                   curve_origin: Any = None, curve_measures: Mapping[str, str] | None = None) -> DeviationReport:
    """Box rate minus curve rate per point and curve, on one basis (continuous ACT/365F) [M].

    ``curves``: a non-empty mapping name -> ``DiscountCurve`` (a curve quoted in another convention is
    built with ``DiscountCurve.from_zero_rates(..., convention=...)`` first). ``curve_origin`` None:
    each curve's time 0 is the point's premium settlement, delta = r_box - curve.zero(tau).
    ``curve_origin`` a UTC instant (the curves' time 0): delta = r_box - curve.forward_rate(t_p, t_T,
    "continuous") with t_p, t_T the ACT/365F times from the origin to the premium and payoff
    settlements; t_p < 0 raises naming curve_origin. ``curve_measures``: name -> measure label
    (default "traded" per curve). NaN rates give NaN deviations.
    """
    pts = _check_points(points)
    if not isinstance(curves, Mapping) or not curves:
        raise ValueError("curves must be a non-empty mapping name -> DiscountCurve")
    names = []
    for k, c in curves.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"curves: names must be non-empty strings, got {_short(k)}")
        if not isinstance(c, DiscountCurve):
            raise ValueError(f"curves[{k!r}] must be a DiscountCurve, got {type(c).__name__}")
        names.append(k)
    labels = {k: "traded" for k in names}
    if curve_measures is not None:
        if not isinstance(curve_measures, Mapping):
            raise ValueError("curve_measures must be a mapping curve name -> measure label")
        for k, lab in curve_measures.items():
            if k not in labels:
                raise ValueError(f"curve_measures: unknown curve name {k!r} (curves are {names})")
            try:
                labels[k] = validate_measure(lab)
            except ValueError as exc:
                raise ValueError(f"curve_measures[{k!r}]: {exc}") from None
    tau = np.array([p.tau for p in pts], dtype=float)
    rates = {s: np.array([getattr(p, f"rate_{s}") for p in pts], dtype=float) for s in ("bid", "mid", "ask")}
    if curve_origin is None:
        ref = np.array([[float(curves[n].zero(t)) for t in tau] for n in names], dtype=float).reshape(
            len(names), len(pts))
        t_p = t_T = None
        mode = "spot"
    else:
        origin = to_utc_instant(curve_origin, "curve_origin")
        t_p = np.array([float(year_fraction(origin, p.premium_settlement, allow_negative=True)) for p in pts])
        t_T = np.array([float(year_fraction(origin, p.payoff_settlement, allow_negative=True)) for p in pts])
        if np.any(t_p < 0):
            raise ValueError("curve_origin is after a point's premium settlement (the curves must start at "
                             "or before the premium is paid)")
        ref = np.array([[float(curves[n].forward_rate(a, b, "continuous")) for a, b in zip(t_p, t_T)]
                        for n in names], dtype=float).reshape(len(names), len(pts))
        mode = "forward_starting"
    deltas = {s: rates[s][None, :] - ref for s in ("bid", "mid", "ask")}
    dev_label = ("traded",) + tuple(dict.fromkeys(labels[n] for n in names if labels[n] != "traded"))
    measures = {"tau": ("traded",), "rate_bid": ("traded",), "rate_mid": ("traded",),
                "rate_ask": ("traded",), "delta_bid": dev_label, "delta_mid": dev_label,
                "delta_ask": dev_label}
    unit = "decimal per year, continuous ACT/365F"
    units = {"tau": "years ACT/365F", "rate_bid": unit, "rate_mid": unit, "rate_ask": unit,
             "delta_bid": unit, "delta_mid": unit, "delta_ask": unit}
    diag = {"mode": mode, "curve_measures": labels, "curve_rates": {n: ref[i] for i, n in enumerate(names)},
            "payoff_settlements": tuple(p.payoff_settlement for p in pts),
            "premium_settlements": tuple(p.premium_settlement for p in pts)}
    if curve_origin is not None:
        diag.update(curve_origin=origin, t_premium=t_p, t_payoff=t_T)
    return DeviationReport(tau=tau, curve_names=tuple(names), rate_bid=rates["bid"], rate_mid=rates["mid"],
                           rate_ask=rates["ask"], delta_bid=deltas["bid"], delta_mid=deltas["mid"],
                           delta_ask=deltas["ask"], measures=measures, units=units, diagnostics=diag)
