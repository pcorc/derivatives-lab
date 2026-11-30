"""Track A observation panel and delta-hedged pair construction (Greek-P&L identification lab).

Purpose [M]
    ``AttributionPanel`` holds option observations in long format (one row per contract per timestamp; spec
    §5.4). ``build_pairs`` turns it into observation pairs (same contract, start t0, end t1 = t0 + h) with the
    Black-Scholes Greeks at t0 and the delta-hedged, financed P&L the identification regressions of
    ``dlab.attribution.identification`` use (spec §3.7, catalog GV.C10).

Equations (spec §3.4, §3.7; ERRATA GV-14 for the financing term)
    dS = S1 - S0, dV = V1 - V0, dsigma = iv1 - iv0, dt = elapsed time on the declared clock (years),
    tau = time to expiry at t0 on the declared clock (years);
    t0 Greeks: ``dlab.greeks.bsm.price(S0, K, tau, r0, iv0, q0 = r0 - b0, right, greeks=True, order=3)``
    (raw calculus: theta = dV/dt per year, vega per 1.00 sigma);
    y = dV - delta dS - r0 (V0 - delta S0) dt   (delta-hedged P&L with the hedge financed at r0 over dt).
    Buckets: moneyness m = K/S0 and maturity tau, half-open bins [e_i, e_{i+1}) of the supplied edges
    (moneyness-major bucket index = i_m * n_maturity_bins + i_tau; -1 outside the edges).

Clock (contract ID3; owner question 19)
    ``clock="calendar"``: dt and tau in ACT/365F years from the timestamps and expiries
    (``core.daycount.year_fraction``). ``clock="trading"``: one session is 1/``sessions_per_year`` year for
    both the diffusion and the tau decrement; it needs the panel's trading-clock coordinates
    ``trading_time`` (sessions since the panel epoch) and ``trading_tau`` (sessions to expiry), since a
    session clock cannot be read off UTC timestamps without an exchange calendar (``core.daycount`` has no
    intraday session clock). dt = (trading_time1 - trading_time0)/A, tau = trading_tau0/A.

Horizons and matching (ID2: never forward-filled)
    A horizon is a name or a positive ``numpy.timedelta64`` wall offset: "5min" (5 minutes), "1h"
    (60 minutes), "1d" (24 hours: the same time on the next session of a one-session-per-day calendar) and
    "overnight" (close -> next open: 24 h minus the session length, ``panel.diagnostics["session_minutes"]``,
    default 390 minutes). The pair of row i is the row of the SAME contract at exactly ts_i + offset. Rows
    whose end timestamp is a panel timestamp inside the contract's observed span [first ts, last ts] but has
    no row of that contract are dropped and counted ("missing_t1": the contract is missing at t1); end
    timestamps that are not panel timestamps ("no_t1_timestamp") or lie outside the contract's span
    ("outside_contract_span") are counted separately and are not drops. Pairs with a NaN in S, V, iv, r or b at either end are dropped
    ("missing_value"); tau <= 0 or iv0 <= 0 at t0 ("degenerate_t0") and t1 past expiry ("past_expiry") too.
    Greeks are evaluated at t0 only. ``overlap`` per horizon = 1 + the largest number of later pairs of the
    same contract that start before a pair ends (the HAC lag rule of ``identification`` uses overlap - 1).

Labels (ID8; conventions §13: field -> labels maps, never one ``measure`` when mixed)
    Observed panel (``from_arrays`` default): S, V, iv, bid, ask -> ("traded",). Synthetic panels carry
    their own map (S "P", V / iv the pricing label). ``PairSet.measures`` (keys name the per-horizon pair
    fields): Greek fields -> ("Q",); S0, S1, dS -> the panel's S label; V0, V1, dV -> V label; iv0, iv1,
    dsigma -> iv label; y -> (V label, S label) (deduplicated). Clock / bucket fields carry no label.

Units
    Prices, strikes, spots: currency per share; rates r, b: continuous decimal per year; iv decimal per
    sqrt(year); dt, tau in years on the declared clock; Greeks raw calculus (``core.result.GREEK_UNITS``);
    y currency per share. ``trading_time`` / ``trading_tau`` in sessions.

Shapes
    Result objects (outside R1): read-only arrays, Python-float scalars, read-only mappings; eq=False.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.4, §3.7, §5.4 (AttributionPanel schema), §6 A6, A7;
    catalog GV.C10, GV.C11; Phase 8 interface contract §0.3 ID1-ID3, ID8, §0.5, §7.1, §7.2 (ID-G1, ID-G2,
    ID-G10); ERRATA GV-12, GV-14. Tag [M].

Limitations
    * One-session-per-day wall layout for the named "1d" / "overnight" horizons: Friday -> Monday pairs of a
      real calendar are "missing_t1" / "no_t1_timestamp" unless the caller passes the wall offset itself.
    * Greeks are plug-in Black-Scholes at the row's iv (the empirical practice the lab studies), calls and
      puts by ``cp``; American exercise is out of scope.
    * ``survivorship``: the universe is taken as supplied (``diagnostics["survivorship"]``).
    * Timestamps are UTC ``datetime64[ns]`` with a recorded tz string; time-zone conversion and pandas
      input belong to ``dlab.data.io`` (ID2).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_real_array
from ..core.daycount import SESSIONS_PER_YEAR, to_datetime64, year_fraction
from ..core.result import validate_measure

__all__ = [
    "PRICE_TYPES", "CLOCKS", "HORIZON_NAMES", "SURVIVORSHIP_NOTE", "GREEK_PAIR_FIELDS",
    "AttributionPanel", "PairSet", "build_pairs",
]

PRICE_TYPES = ("trade", "mid", "close")
CLOCKS = ("calendar", "trading")
HORIZON_NAMES = ("5min", "1h", "1d", "overnight")
SURVIVORSHIP_NOTE = "universe as supplied; survivorship not checked"
#: the t0 Greeks carried by every pair (greeks.bsm order 3)
GREEK_PAIR_FIELDS = ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm", "speed", "color")
#: panel fields that carry a measure label (ID8)
LABELLED_FIELDS = ("S", "V", "iv", "bid", "ask")
DEFAULT_SESSION_MINUTES = 390.0

_NS_PER_MINUTE = 60_000_000_000
_NAMED_OFFSETS_MIN = {"5min": 5.0, "1h": 60.0, "1d": 1440.0}
_DAY_MINUTES = 1440.0

_PANEL_UNITS = MappingProxyType({
    "ts": "UTC instant, datetime64[ns] (tz string recorded separately)",
    "cp": "+1 call, -1 put",
    "K": "currency per share",
    "expiry": "UTC instant, datetime64[ns]",
    "S": "currency per share (underlying)",
    "V": "currency per share (option price of price_type)",
    "iv": "Black-Scholes implied vol, decimal per sqrt(year)",
    "r": "continuous rate, decimal per year",
    "b": "cost of carry r - q, continuous decimal per year",
    "bid": "currency per share",
    "ask": "currency per share",
    "trading_time": "sessions since the panel epoch (trading clock)",
    "trading_tau": "sessions to expiry (trading clock)",
})

_PAIR_UNITS = MappingProxyType({
    "K": "currency per share", "S0": "currency per share", "S1": "currency per share",
    "dS": "currency per share", "V0": "currency per share", "V1": "currency per share",
    "dV": "currency per share", "iv0": "decimal vol per sqrt(year)", "iv1": "decimal vol per sqrt(year)",
    "dsigma": "decimal vol per sqrt(year) (absolute change)", "dt": "years on the declared clock",
    "tau": "years to expiry at t0 on the declared clock", "r": "continuous decimal per year",
    "b": "continuous decimal per year", "cp": "+1 call, -1 put", "moneyness": "K/S0, dimensionless",
    "delta": "dV/dS, per unit of spot", "gamma": "d2V/dS2, per (unit of spot)^2",
    "vega": "dV/dsigma, currency per 1.00 vol", "theta": "dV/dt, currency per year",
    "vanna": "d2V/dS dsigma", "volga": "d2V/dsigma2", "charm": "d2V/dS dt, per year",
    "speed": "d3V/dS3", "color": "d3V/dS2 dt, per year",
    "y": "currency per share: dV - delta dS - r (V0 - delta S0) dt",
    "x": "regressor units of the planted fixture (dimensionless)",
    "m_bin": "moneyness bin index (-1 outside)", "t_bin": "maturity bin index (-1 outside)",
    "bucket": "moneyness-major bucket index (-1 outside)", "ts0": "UTC datetime64[ns]",
    "ts1": "UTC datetime64[ns]",
    "moneyness_edges": "K/S0 bucket edges, dimensionless",
    "maturity_edges": "years to expiry bucket edges on the declared clock",
    "sessions_per_year": "sessions per year (trading clock convention)",
})


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ro(a: Any, dtype: Any = None) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, tuple):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        return _ro(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_)) or (isinstance(x, np.ndarray) and x.dtype == np.bool_)


def _strings(x: Any, name: str, n: int | None, *, allow_scalar: bool = False) -> np.ndarray:
    """A 1-D array of non-empty strings (a str broadcasts to n when ``allow_scalar``)."""
    if isinstance(x, str):
        if not allow_scalar or n is None:
            raise ValueError(f"{name} must be a 1-D sequence of strings, got the string {_short(x)}")
        if not x:
            raise ValueError(f"{name} must be a non-empty string")
        return np.full(n, x, dtype=object)
    try:
        a = np.asarray(x, dtype=object)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 1-D sequence of strings, got {_short(x)}") from None
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if n is not None and a.shape[0] != n:
        raise ValueError(f"{name} must hold one entry per row ({n}), got {a.shape[0]}")
    if not all(isinstance(v, (str, np.str_)) and str(v) for v in a):
        raise ValueError(f"{name} must hold non-empty strings, got {_short(x)}")
    return np.array([str(v) for v in a], dtype=object)


def _real(x: Any, name: str, n: int, *, allow_nan: bool = True, broadcast: bool = True) -> np.ndarray:
    """A float64 (n,) array: bools refused, +/-inf raises naming ``name``; NaN allowed when ``allow_nan``."""
    if _is_bool(x) or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be real-numeric, got {_short(x)}")
    a = as_real_array(x, name)
    if a.ndim == 0 and broadcast:
        a = np.full(n, float(a))
    if a.ndim != 1 or a.shape[0] != n:
        raise ValueError(f"{name} must be a scalar or a 1-D array with one value per row ({n}), got shape "
                         f"{a.shape}")
    a = np.array(a, dtype=np.float64)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (missing), got +/-inf")
    if not allow_nan and np.isnan(a).any():
        raise ValueError(f"{name} must be finite (a contract term), got NaN")
    return a


def _instants(x: Any, name: str, n: int | None = None) -> np.ndarray:
    if x is None:
        raise ValueError(f"{name} is required")
    a = to_datetime64(x, name)
    a = np.atleast_1d(np.asarray(a)).astype("datetime64[ns]")
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if n is not None and a.shape[0] != n:
        raise ValueError(f"{name} must hold one instant per row ({n}), got {a.shape[0]}")
    if np.isnat(a).any():
        raise ValueError(f"{name} must not hold NaT")
    return a


def _labels(value: Any, name: str) -> tuple[str, ...]:
    labels = (value,) if isinstance(value, str) else tuple(value)
    if not labels:
        raise ValueError(f"{name} must hold at least one measure label")
    return tuple(validate_measure(v) for v in labels)


def _const_per_contract(codes: np.ndarray, values: np.ndarray, name: str) -> None:
    order = np.argsort(codes, kind="stable")
    c, v = codes[order], values[order]
    same = c[1:] == c[:-1]
    if values.dtype == object:
        diff = np.array([a != b for a, b in zip(v[1:], v[:-1])], dtype=bool) if v.size > 1 else \
            np.zeros(0, dtype=bool)
    else:
        diff = v[1:] != v[:-1]
    if np.any(same & diff):
        raise ValueError(f"{name} must be constant per contract_id (a contract has one {name})")


# --------------------------------------------------------------------------------------------- #
# AttributionPanel
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class AttributionPanel:
    """Option observations in long format (spec §5.4; module docstring for the rules).

    Per row (n,): ``ts`` (UTC datetime64[ns], non-decreasing), ``underlying``, ``contract_id`` (str),
    ``cp`` (+1 / -1, int8), ``K``, ``expiry`` (datetime64[ns]), ``S``, ``V``, ``price_type`` ("trade" |
    "mid" | "close"), ``iv``, ``r``, ``b`` (float64), optional ``bid`` / ``ask``, optional trading-clock
    coordinates ``trading_time`` / ``trading_tau`` (sessions; both or neither). ``tz`` the recorded
    exchange time zone string. ``measures`` maps each labelled field (S, V, iv, bid, ask present) to its
    labels (ID8). ``diagnostics``: survivorship note, n_dropped, and for synthetic panels the generator
    record (seed, streams, layout). Construction validates every field (the input policy of
    ``from_arrays``). Read-only; eq=False; outside R1.
    """

    ts: np.ndarray
    tz: str
    underlying: np.ndarray
    contract_id: np.ndarray
    cp: np.ndarray
    K: np.ndarray
    expiry: np.ndarray
    S: np.ndarray
    V: np.ndarray
    price_type: np.ndarray
    iv: np.ndarray
    r: np.ndarray
    b: np.ndarray
    bid: np.ndarray | None = None
    ask: np.ndarray | None = None
    trading_time: np.ndarray | None = None
    trading_tau: np.ndarray | None = None
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _PANEL_UNITS)
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        ts = _instants(self.ts, "ts")
        n = ts.shape[0]
        if n < 1:
            raise ValueError("ts must hold at least one row")
        if np.any(ts[1:] < ts[:-1]):
            i = int(np.flatnonzero(ts[1:] < ts[:-1])[0]) + 1
            raise ValueError(f"ts must be sorted (non-decreasing; long format), row {i} is earlier than row "
                             f"{i - 1}")
        if not isinstance(self.tz, str) or not self.tz:
            raise ValueError(f"tz must be a non-empty time-zone string, got {_short(self.tz)}")
        underlying = _strings(self.underlying, "underlying", n, allow_scalar=True)
        cid = _strings(self.contract_id, "contract_id", n)
        codes = np.unique(cid, return_inverse=True)[1].reshape(-1)
        key = codes.astype(np.int64)
        order = np.lexsort((ts.astype(np.int64), key))
        dup = (key[order][1:] == key[order][:-1]) & (ts[order][1:] == ts[order][:-1])
        if np.any(dup):
            j = int(order[int(np.flatnonzero(dup)[0]) + 1])
            raise ValueError(f"contract_id {cid[j]!r} has two rows at ts {ts[j]} (one row per contract per "
                             "timestamp)")
        if _is_bool(self.cp) or isinstance(self.cp, (str, bytes)):
            raise ValueError(f"cp must hold +1 (call) / -1 (put), got {_short(self.cp)}")
        cp_f = as_real_array(self.cp, "cp")
        if cp_f.ndim == 0:
            cp_f = np.full(n, float(cp_f))
        if cp_f.shape != (n,) or not np.all((cp_f == 1.0) | (cp_f == -1.0)):
            raise ValueError("cp must hold +1 (call) or -1 (put) for every row")
        K = _real(self.K, "K", n, allow_nan=False)
        if np.any(K <= 0.0):
            raise ValueError("K must be > 0")
        expiry = _instants(self.expiry, "expiry", n)
        if np.any(expiry < ts):
            raise ValueError("expiry must not be before the row's ts (a row after expiry is not an option "
                             "observation)")
        S = _real(self.S, "S", n, broadcast=False)
        with np.errstate(invalid="ignore"):
            if np.any(S <= 0.0):
                raise ValueError("S must be > 0 (NaN marks a missing value)")
        V = _real(self.V, "V", n, broadcast=False)
        with np.errstate(invalid="ignore"):
            if np.any(V < 0.0):
                raise ValueError("V must be >= 0 (NaN marks a missing value)")
        iv = _real(self.iv, "iv", n, broadcast=False)
        with np.errstate(invalid="ignore"):
            if np.any(iv < 0.0):
                raise ValueError("iv must be >= 0 (NaN marks a missing value)")
        r = _real(self.r, "r", n)
        b = _real(self.b, "b", n)
        if isinstance(self.price_type, str):
            pt = np.full(n, self.price_type, dtype=object)
        else:
            pt = _strings(self.price_type, "price_type", n)
        bad = sorted({str(v) for v in pt} - set(PRICE_TYPES))
        if bad:
            raise ValueError(f"price_type must be one of {PRICE_TYPES}, got {bad}")
        quotes = {}
        for name in ("bid", "ask"):
            v = getattr(self, name)
            if v is None:
                quotes[name] = None
                continue
            a = _real(v, name, n, broadcast=False)
            with np.errstate(invalid="ignore"):
                if np.any(a < 0.0):
                    raise ValueError(f"{name} must be >= 0 (NaN marks a missing quote)")
            quotes[name] = a
        if quotes["bid"] is not None and quotes["ask"] is not None:
            with np.errstate(invalid="ignore"):
                if np.any(quotes["bid"] > quotes["ask"]):
                    raise ValueError("ask must be >= bid on every row with both quotes")
        if (self.trading_time is None) != (self.trading_tau is None):
            raise ValueError("trading_tau and trading_time come together (the trading-clock coordinates); "
                             "pass both or neither")
        tt = ttau = None
        if self.trading_time is not None:
            tt = _real(self.trading_time, "trading_time", n, allow_nan=False, broadcast=False)
            ttau = _real(self.trading_tau, "trading_tau", n, allow_nan=False, broadcast=False)
            if np.any(ttau < 0.0):
                raise ValueError("trading_tau must be >= 0 (sessions to expiry)")
            oc = order
            same = key[oc][1:] == key[oc][:-1]
            if np.any(same & (tt[oc][1:] < tt[oc][:-1])):
                raise ValueError("trading_time must be non-decreasing along ts within each contract")
        _const_per_contract(codes, cp_f, "cp")
        _const_per_contract(codes, K, "K")
        _const_per_contract(codes, expiry.astype(np.int64), "expiry")
        _const_per_contract(codes, underlying, "underlying")
        present = [f for f in LABELLED_FIELDS if f in ("S", "V", "iv") or quotes.get(f) is not None]
        if not isinstance(self.measures, Mapping):
            raise ValueError(f"measures must be a mapping field -> labels, got {_short(self.measures)}")
        meas = {}
        for k, v in dict(self.measures).items():
            if k not in present:
                raise ValueError(f"measures key {k!r} names no labelled field of this panel ({present})")
            meas[k] = _labels(v, f"measures[{k!r}]")
        missing = [f for f in present if f not in meas]
        if missing:
            raise ValueError(f"measures must label every labelled field; missing {missing}")
        for name, val in (("ts", ts), ("underlying", underlying), ("contract_id", cid), ("expiry", expiry),
                          ("K", K), ("S", S), ("V", V), ("iv", iv), ("r", r), ("b", b), ("price_type", pt)):
            put(self, name, _ro(val))
        put(self, "cp", _ro(cp_f, np.int8))
        for name in ("bid", "ask"):
            put(self, name, None if quotes[name] is None else _ro(quotes[name]))
        put(self, "trading_time", None if tt is None else _ro(tt))
        put(self, "trading_tau", None if ttau is None else _ro(ttau))
        put(self, "measures", MappingProxyType(meas))
        put(self, "units", MappingProxyType(dict(self.units)))
        diag = dict(self.diagnostics)
        diag.setdefault("survivorship", SURVIVORSHIP_NOTE)
        diag.setdefault("n_dropped", 0)
        put(self, "diagnostics", _freeze(diag))

    @property
    def n_rows(self) -> int:
        return int(self.ts.shape[0])

    @classmethod
    def from_arrays(cls, *, ts, tz="UTC", underlying, contract_id, cp, K, expiry, S, V, price_type, iv, r, b,
                    bid=None, ask=None, measures=None, trading_time=None, trading_tau=None) -> AttributionPanel:
        """An observed panel from aligned arrays (one entry per row; ``underlying``, ``price_type``, ``r``,
        ``b`` may be scalars). ``measures=None`` labels every observed field ("traded",); a supplied map is
        validated field by field (every labelled field present, valid labels). ``trading_time`` /
        ``trading_tau`` (sessions; optional, both or neither) are the trading-clock coordinates
        ``build_pairs(clock="trading")`` needs (contract deviation: two keyword-only additions, module
        docstring "Clock"). Input policy: unsorted ts, NaT, duplicate (contract, ts) rows, an unknown
        price_type, bools, +/-inf, K <= 0, S <= 0, V / iv / quotes < 0, bid > ask and a contract term that
        changes within a contract raise ValueError naming the argument; NaN in S, V, iv, r, b, bid, ask marks
        a missing value."""
        if measures is None:
            measures = {f: ("traded",) for f in ("S", "V", "iv")}
            if bid is not None:
                measures["bid"] = ("traded",)
            if ask is not None:
                measures["ask"] = ("traded",)
        return cls(ts=ts, tz=tz, underlying=underlying, contract_id=contract_id, cp=cp, K=K, expiry=expiry,
                   S=S, V=V, price_type=price_type, iv=iv, r=r, b=b, bid=bid, ask=ask,
                   trading_time=trading_time, trading_tau=trading_tau, measures=measures,
                   diagnostics={"survivorship": SURVIVORSHIP_NOTE, "n_dropped": 0, "source": "from_arrays"})


# --------------------------------------------------------------------------------------------- #
# PairSet
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class PairSet:
    """Observation pairs per horizon (module docstring).

    ``horizons``: names in build order. ``pairs[h]``: a read-only mapping of per-pair arrays (n_h,):
    contract_id, underlying, ts0, ts1, cp, K, tau, S0, S1, dS, V0, V1, dV, iv0, iv1, dsigma, dt, r, b, the
    t0 Greeks (``GREEK_PAIR_FIELDS``), y, moneyness, m_bin, t_bin, bucket; a planted fixture
    (``kind="planted"``) holds y, x (n, k) and bucket only. ``moneyness_edges`` / ``maturity_edges`` the
    bucket edges (maturity in years on the clock); ``bucket_keys`` ((i_m, i_tau) per bucket index);
    ``overlap[h]`` (int), ``n_dropped[h]`` (int; reasons in ``diagnostics["dropped"][h]``), ``clock``,
    ``sessions_per_year``, ``kind`` ("options" | "planted"), ``measures`` (keys name pair fields; ID8),
    ``units`` and ``diagnostics``. Read-only; eq=False; outside R1.
    """

    horizons: tuple[str, ...]
    pairs: Mapping[str, Mapping[str, np.ndarray]]
    moneyness_edges: np.ndarray
    maturity_edges: np.ndarray
    bucket_keys: tuple[tuple[int, int], ...]
    overlap: Mapping[str, int]
    n_dropped: Mapping[str, int]
    clock: str
    sessions_per_year: float
    kind: str = "options"
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _PAIR_UNITS)
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        hs = tuple(str(h) for h in self.horizons)
        if not hs or len(set(hs)) != len(hs):
            raise ValueError(f"horizons must be non-empty and unique, got {hs}")
        if self.kind not in ("options", "planted"):
            raise ValueError(f"kind must be 'options' or 'planted', got {_short(self.kind)}")
        if self.clock not in CLOCKS:
            raise ValueError(f"clock must be one of {CLOCKS}, got {_short(self.clock)}")
        pairs = {}
        for h in hs:
            if h not in self.pairs:
                raise ValueError(f"pairs has no entry for horizon {h!r}")
            pairs[h] = MappingProxyType({k: _ro(v) for k, v in dict(self.pairs[h]).items()})
        fields_seen = set().union(*(set(p) for p in pairs.values()))
        meas = {}
        for k, v in dict(self.measures).items():
            if k not in fields_seen:
                raise ValueError(f"PairSet.measures key {k!r} names no pair field")
            meas[k] = _labels(v, f"measures[{k!r}]")
        put(self, "horizons", hs)
        put(self, "pairs", MappingProxyType(pairs))
        put(self, "moneyness_edges", _ro(self.moneyness_edges, np.float64))
        put(self, "maturity_edges", _ro(self.maturity_edges, np.float64))
        put(self, "bucket_keys", tuple((int(a), int(b)) for a, b in self.bucket_keys))
        put(self, "overlap", MappingProxyType({h: int(self.overlap[h]) for h in hs}))
        put(self, "n_dropped", MappingProxyType({h: int(self.n_dropped[h]) for h in hs}))
        put(self, "sessions_per_year", float(self.sessions_per_year))
        put(self, "measures", MappingProxyType(meas))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))

    @property
    def n_buckets(self) -> int:
        return len(self.bucket_keys)

    def n_pairs(self, horizon: str) -> int:
        return int(self.pairs[horizon]["y"].shape[0])


def _edges(x: Any, name: str) -> np.ndarray:
    if _is_bool(x) or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a 1-D array of increasing finite edges, got {_short(x)}")
    a = as_real_array(x, name)
    if a.ndim != 1 or a.size < 2:
        raise ValueError(f"{name} must be a 1-D array of at least two edges, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    if np.any(np.diff(a) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing")
    return np.array(a, dtype=np.float64)


def _bin(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Half-open bins [e_i, e_{i+1}); -1 outside (NaN too)."""
    with np.errstate(invalid="ignore"):
        idx = np.searchsorted(edges, x, side="right") - 1
        out = np.where((x >= edges[0]) & (x < edges[-1]), idx, -1)
    return out.astype(np.int64)


def _horizon_offset(h: Any, session_minutes: float) -> tuple[str, int]:
    """(name, wall offset in ns) of one horizon entry."""
    if isinstance(h, str):
        if h not in HORIZON_NAMES:
            raise ValueError(f"horizons entries must be one of {HORIZON_NAMES} or a positive numpy.timedelta64, "
                             f"got {h!r}")
        minutes = _DAY_MINUTES - session_minutes if h == "overnight" else _NAMED_OFFSETS_MIN[h]
        return h, int(round(minutes * _NS_PER_MINUTE))
    if isinstance(h, np.timedelta64):
        if np.isnat(h):
            raise ValueError("horizons entries must not be NaT")
        ns = int(h.astype("timedelta64[ns]").astype(np.int64))
        if ns <= 0:
            raise ValueError(f"horizons entries must be positive, got {h}")
        minutes = ns / _NS_PER_MINUTE
        return f"{minutes:g}min", ns
    raise ValueError(f"horizons entries must be one of {HORIZON_NAMES} or a positive numpy.timedelta64, got "
                     f"{_short(h)}")


def _sessions_per_year(a: Any) -> float:
    if _is_bool(a) or not isinstance(a, (int, float, np.integer, np.floating)) or not (math.isfinite(a) and a > 0):
        raise ValueError(f"sessions_per_year must be a finite number > 0, got {_short(a)}")
    return float(a)


def build_pairs(panel, *, horizons, clock="trading", sessions_per_year=SESSIONS_PER_YEAR, moneyness_edges,
                maturity_edges) -> PairSet:
    """Observation pairs of ``panel`` per horizon with t0 Black-Scholes Greeks and the delta-hedged,
    financed P&L y (module docstring for matching, drops, clock, labels and units).

    ``horizons``: a non-empty tuple of names in ``HORIZON_NAMES`` and / or positive ``numpy.timedelta64``
    wall offsets. ``clock``: "trading" (default; needs ``panel.trading_time`` / ``trading_tau``, else
    ValueError naming clock) or "calendar" (ACT/365F). ``sessions_per_year``: A of the trading clock.
    ``moneyness_edges`` (K/S0) and ``maturity_edges`` (tau in years on the clock): strictly increasing.
    Returns a ``PairSet``.
    """
    if not isinstance(panel, AttributionPanel):
        raise ValueError(f"panel must be an AttributionPanel, got {type(panel).__name__}")
    if clock not in CLOCKS:
        raise ValueError(f"clock must be one of {CLOCKS}, got {_short(clock)}")
    A = _sessions_per_year(sessions_per_year)
    if clock == "trading" and panel.trading_time is None:
        raise ValueError("clock='trading' needs the panel's trading-clock coordinates (trading_time, "
                         "trading_tau); build the panel with them or use clock='calendar'")
    if isinstance(horizons, (str, np.timedelta64)) or not isinstance(horizons, Sequence) or not horizons:
        raise ValueError(f"horizons must be a non-empty tuple of horizon names / timedeltas, got "
                         f"{_short(horizons)}")
    m_edges = _edges(moneyness_edges, "moneyness_edges")
    t_edges = _edges(maturity_edges, "maturity_edges")
    session_minutes = float(panel.diagnostics.get("session_minutes", DEFAULT_SESSION_MINUTES))
    specs = [_horizon_offset(h, session_minutes) for h in horizons]
    names = [s[0] for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"horizons must be unique, got {names}")

    ts = panel.ts.astype(np.int64)
    uniq_ts = np.unique(ts)
    nt = np.int64(uniq_ts.size)
    codes = np.unique(panel.contract_id, return_inverse=True)[1].reshape(-1).astype(np.int64)
    rank = np.searchsorted(uniq_ts, ts)
    key = codes * nt + rank
    order = np.argsort(key, kind="stable")
    skey = key[order]
    n_codes = int(codes.max()) + 1
    first_ts = np.full(n_codes, np.iinfo(np.int64).max, dtype=np.int64)
    last_ts = np.full(n_codes, np.iinfo(np.int64).min, dtype=np.int64)
    np.minimum.at(first_ts, codes, ts)
    np.maximum.at(last_ts, codes, ts)
    lab_S, lab_V, lab_iv = panel.measures["S"], panel.measures["V"], panel.measures["iv"]
    from ..greeks import bsm

    out_pairs: dict[str, dict[str, np.ndarray]] = {}
    overlap: dict[str, int] = {}
    n_dropped: dict[str, int] = {}
    dropped: dict[str, dict[str, int]] = {}
    for name, off in specs:
        target = ts + off
        tr = np.searchsorted(uniq_ts, target)
        has_ts = (tr < nt) & (uniq_ts[np.minimum(tr, nt - 1)] == target)
        tkey = codes * nt + np.minimum(tr, nt - 1)
        pos = np.searchsorted(skey, tkey)
        found = has_ts & (pos < skey.size) & (skey[np.minimum(pos, skey.size - 1)] == tkey)
        j = np.where(found, order[np.minimum(pos, skey.size - 1)], -1)
        i0 = np.flatnonzero(found)
        i1 = j[found]
        in_span = (target >= first_ts[codes]) & (target <= last_ts[codes])
        reasons = {"missing_t1": int(np.count_nonzero(has_ts & in_span & ~found)),
                   "no_t1_timestamp": int(np.count_nonzero(~has_ts)),
                   "outside_contract_span": int(np.count_nonzero(has_ts & ~in_span))}
        vals = []
        for arr in (panel.S, panel.V, panel.iv, panel.r, panel.b):
            vals.append(np.isnan(arr[i0]) | np.isnan(arr[i1]))
        miss = np.any(vals, axis=0) if i0.size else np.zeros(0, dtype=bool)
        if clock == "trading":
            dt = (panel.trading_time[i1] - panel.trading_time[i0]) / A
            tau = panel.trading_tau[i0] / A
            tau1 = panel.trading_tau[i1] / A
        else:
            dt = np.asarray(year_fraction(panel.ts[i0], panel.ts[i1]), dtype=np.float64).reshape(-1)
            tau = np.asarray(year_fraction(panel.ts[i0], panel.expiry[i0]), dtype=np.float64).reshape(-1)
            tau1 = np.asarray(year_fraction(panel.ts[i1], panel.expiry[i1]), dtype=np.float64).reshape(-1)
        with np.errstate(invalid="ignore"):
            degen = ~miss & ((tau <= 0.0) | ~(panel.iv[i0] > 0.0))
            past = ~miss & ~degen & (tau1 < 0.0)
        reasons["missing_value"] = int(np.count_nonzero(miss))
        reasons["degenerate_t0"] = int(np.count_nonzero(degen))
        reasons["past_expiry"] = int(np.count_nonzero(past))
        keep = ~(miss | degen | past)
        i0, i1, dt, tau = i0[keep], i1[keep], dt[keep], tau[keep]
        # pairs ordered by (contract, ts0): a contract's overlapping pairs are adjacent (HAC)
        po = np.lexsort((ts[i0], codes[i0]))
        i0, i1, dt, tau = i0[po], i1[po], dt[po], tau[po]
        S0, S1 = panel.S[i0], panel.S[i1]
        V0, V1 = panel.V[i0], panel.V[i1]
        iv0, iv1 = panel.iv[i0], panel.iv[i1]
        r0, b0 = panel.r[i0], panel.b[i0]
        K = panel.K[i0]
        cp = panel.cp[i0].astype(np.int64)
        rec: dict[str, np.ndarray] = {
            "contract_id": panel.contract_id[i0], "underlying": panel.underlying[i0],
            "ts0": panel.ts[i0], "ts1": panel.ts[i1], "cp": cp.astype(np.float64), "K": K, "tau": tau,
            "S0": S0, "S1": S1, "dS": S1 - S0, "V0": V0, "V1": V1, "dV": V1 - V0, "iv0": iv0, "iv1": iv1,
            "dsigma": iv1 - iv0, "dt": dt, "r": r0, "b": b0,
        }
        if i0.size:
            right = np.where(cp > 0, "call", "put")
            res = bsm.price(S0, K, tau, r0, iv0, r0 - b0, right, True, order=3)
            g = res.greeks
            for f in GREEK_PAIR_FIELDS:
                rec[f] = np.asarray(getattr(g, f), dtype=np.float64).reshape(-1)
        else:
            for f in GREEK_PAIR_FIELDS:
                rec[f] = np.zeros(0)
        rec["y"] = rec["dV"] - rec["delta"] * rec["dS"] - r0 * (V0 - rec["delta"] * S0) * dt
        with np.errstate(invalid="ignore", divide="ignore"):
            rec["moneyness"] = K / S0
        mb = _bin(rec["moneyness"], m_edges)
        tb = _bin(tau, t_edges)
        rec["m_bin"], rec["t_bin"] = mb, tb
        nb_t = t_edges.size - 1
        rec["bucket"] = np.where((mb >= 0) & (tb >= 0), mb * nb_t + tb, -1).astype(np.int64)
        # overlap: 1 + max number of later pairs of the same contract starting before a pair ends
        ov = 1
        if i0.size:
            k0 = codes[i0] * nt + rank[i0]
            k1 = codes[i0] * nt + rank[i1]
            later = np.searchsorted(k0, k1, side="left") - np.arange(i0.size) - 1
            ov = int(max(1, 1 + int(np.max(later))))
        out_pairs[name] = rec
        overlap[name] = ov
        n_dropped[name] = (reasons["missing_t1"] + reasons["missing_value"] + reasons["degenerate_t0"]
                           + reasons["past_expiry"])
        dropped[name] = reasons
    nb_m, nb_t = m_edges.size - 1, t_edges.size - 1
    keys = tuple((a, c) for a in range(nb_m) for c in range(nb_t))
    y_lab = tuple(dict.fromkeys(lab_V + lab_S))
    measures = {f: ("Q",) for f in GREEK_PAIR_FIELDS}
    measures.update({"S0": lab_S, "S1": lab_S, "dS": lab_S, "V0": lab_V, "V1": lab_V, "dV": lab_V,
                     "iv0": lab_iv, "iv1": lab_iv, "dsigma": lab_iv, "y": y_lab})
    diag = {"dropped": dropped, "survivorship": panel.diagnostics.get("survivorship", SURVIVORSHIP_NOTE),
            "session_minutes": session_minutes, "greeks": "greeks.bsm.price(order=3) at t0 (plug-in BS at iv0)",
            "financing": "y = dV - delta dS - r0 (V0 - delta S0) dt (hedge financed at r0; ERRATA GV-14)",
            "no_forward_fill": True, "panel_source": panel.diagnostics.get("source", "unknown"),
            "panel_world": panel.diagnostics.get("world")}
    return PairSet(horizons=tuple(names), pairs=out_pairs, moneyness_edges=m_edges, maturity_edges=t_edges,
                   bucket_keys=keys, overlap=overlap, n_dropped=n_dropped, clock=clock, sessions_per_year=A,
                   kind="options", measures=measures, diagnostics=diag)
