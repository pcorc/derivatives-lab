"""Shared Phase 3 test fixtures: books, snapshots, model specs and an events case (contract §12.1).

Every fixture is a function that returns fresh immutable objects (``Book``, ``MarketSnapshot``,
``PricerSpec``, ``TradeRow``), so tests can never leak state into each other. Market marks are
generated from the independent closed form ``tests/_p3_oracle.py`` (never from dlab's engines),
and option expiries are UTC instants (``expiry_at``) whose year fractions are exact in binary
(0.25, 0.5 and 1.0 years are whole microseconds), with ``expiry`` = tau at the book's as_of.

Dates (contract L1; EOD instants, 16:00 New York = 21:00Z in November):
    T_THU = 2026-11-19T21:00Z, T_FRI = 2026-11-20T21:00Z, T_MON = 2026-11-23T21:00Z
    Thu -> Fri: dt = 1/365;  Fri -> Mon: dt = 3/365.

Fixtures
    Book A (contract §2): one underlying "A", S = 100, r = .05, q = .02, fund "F1":
        P1 long 10 calls K 100, tau .5, IV .20, M 100  (instrument "A-C-100", structure "S-A")
        P2 short 5 puts  K 95,  tau .5, IV .22, M 100  (instrument "A-P-95",  structure "S-A")
        P3 +300 shares                                  (instrument "A-SH", no structure)
        ``book_a(as_of)``, ``book_a_rows(as_of)``, ``book_a_options(as_of)``,
        ``snapshot_a(as_of, ...)`` and the Fri -> Mon pair ``book_a_snapshots()``.
    Fund B (contract §2): Book A plus P4 long 2 calls on "B" (S = 400, K 420, tau .25, IV .25,
        q = 0, M 100; instrument "B-C-420", structure "S-B"), all in fund "F1":
        ``fund_b(as_of)``, ``snapshot_fund_b(as_of, ...)``, ``fund_b_snapshots()``.
    Four-leg structure (contract §7, §9.7): legs (qty x 100) +C K100, -C K110, -P K95, +P K85 on
        "X", tau 1 at Thu, plus 100 shares, all in fund "F4", structure "4LEG"; Thu state S 100,
        IV .18, r .04, q .013 -> Fri state S 100.3, IV .181, r .0401, q .0131.
        ``four_leg_book(as_of, shares=100.0)``, ``four_leg_snapshots()``,
        ``four_leg_near_zero_shares()`` (E = -sum_legs N dV / dS from the oracle, about -33.228)
        and ``four_leg_near_zero_book(as_of)``.
    Hull 49/50/20wk (contract §4): S 49, K 50, T 20/52, r .05, sigma .2, q 0; a long call "H-C" and
        a long put "H-P" (year-fraction expiry, no expiry_at): ``hull_book()``,
        ``hull_snapshot(as_of)``.
    Infographic book (contract §2, SPEC_GREEK_PNL §4.1): one call, n = 100, M = 1, raw
        delta .5, gamma .02, vega 15, theta -29.2 at S = 100: ``infographic_book()`` returns
        (book, GreekVector of shape (1,), spot); ``infographic_snapshot()`` holds the inferred
        BS state (sigma 0.540370243444252, tau 0.138793726912051, r = q = 0).
    Model specs (contract §1.7 L4a): ``HESTON_PARAMS`` / ``heston_spec()`` and ``MERTON_PARAMS`` /
        ``merton_spec()`` (explicit params; Merton's diffusion sigma in params).
    Events case (contract §9.7): ``events_case()`` -> EventsCase(book0, book1, trades, snap0,
        snap1) on "E", Thu -> Fri, with one held option, one open, one close, one linked roll,
        one option expiring exactly at t1 and held shares; every trade lies in (t0, t1].

Sources: Phase 3 interface contract §2 (Book A, Fund B, infographic book), §4 (Hull), §7
    (four-leg structure), §9.7 (events book), §12.1 (fixture list); SPEC_GREEK_PNL_ATTRIBUTION
    §4.1, §9.6.

Limitations: the fixtures are synthetic; the events case reconciles by construction (sum of trade
    quantities = n1 - n0 per position) but its event values are left to the attribution tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from dlab.core.daycount import to_utc_instant, year_fraction
from dlab.core.instruments import Option
from dlab.core.result import GreekVector
from dlab.core.snapshot import MarketSnapshot
from dlab.data.schemas import BookRow, TradeRow
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec
from dlab.tests import _p3_oracle as orc

__all__ = [
    "T_THU", "T_FRI", "T_MON", "instant_after", "tau_between",
    "BOOK_A_IV", "EXPIRY_A", "book_a", "book_a_rows", "book_a_options", "snapshot_a",
    "book_a_snapshots", "EXPIRY_B", "fund_b", "fund_b_rows", "snapshot_fund_b", "fund_b_snapshots",
    "FOUR_LEG_LEGS", "FOUR_LEG_EXPIRY", "FOUR_LEG_T0", "FOUR_LEG_T1", "four_leg_book",
    "four_leg_snapshots", "four_leg_near_zero_shares", "four_leg_near_zero_book",
    "HULL", "hull_book", "hull_snapshot", "INFOGRAPHIC_RAW", "INFERRED_SIGMA", "INFERRED_TAU",
    "infographic_book", "infographic_snapshot", "HESTON_PARAMS", "MERTON_PARAMS", "heston_spec",
    "merton_spec", "EventsCase", "events_case",
]

T_THU = "2026-11-19T21:00:00Z"
T_FRI = "2026-11-20T21:00:00Z"
T_MON = "2026-11-23T21:00:00Z"
_US_PER_YEAR = 365 * 86_400 * 1_000_000


def instant_after(as_of: Any, years: float) -> np.datetime64:
    """The UTC instant ``years`` ACT/365F years after ``as_of`` (rounded to a microsecond)."""
    return to_utc_instant(as_of, "as_of") + np.timedelta64(int(round(years * _US_PER_YEAR)), "us")


def tau_between(as_of: Any, expiry_at: Any) -> float:
    """year_fraction(as_of, expiry_at) (may be negative)."""
    return float(year_fraction(to_utc_instant(as_of, "as_of"), expiry_at, allow_negative=True))


def _mark(S, K, tau, r, sigma, q, right) -> float:
    return float(orc.price(S, K, max(tau, 0.0), r, sigma, q, right))


# ============================================================================ Book A / Fund B

#: per-contract BS implied vols of Book A (and Fund B's extra contract)
BOOK_A_IV = MappingProxyType({"A-C-100": 0.20, "A-P-95": 0.22, "B-C-420": 0.25})
#: expiry instants: tau .5 (Book A) and .25 (Fund B's call) at T_FRI
EXPIRY_A = instant_after(T_FRI, 0.5)
EXPIRY_B = instant_after(T_FRI, 0.25)
_A_CONTRACTS = (("P1", "A-C-100", "call", 100.0, 10.0), ("P2", "A-P-95", "put", 95.0, -5.0))


def book_a_options(as_of: Any = T_FRI) -> tuple[Option, Option]:
    """The two Book A contracts with ids and expiry_at; expiry = tau at ``as_of``."""
    tau = tau_between(as_of, EXPIRY_A)
    return tuple(Option(right, K, tau, instrument_id=iid, underlying_id="A", expiry_at=EXPIRY_A)
                 for _, iid, right, K, _ in _A_CONTRACTS)  # type: ignore[return-value]


def book_a_rows(as_of: Any = T_FRI) -> list[BookRow]:
    """Book A as BookRows (P1, P2 in structure "S-A"; P3 300 shares, unstructured; fund "F1")."""
    rows = [BookRow(opt, qty, instrument_id=iid, underlying_id="A", as_of=as_of, fund_id="F1",
                    structure_id="S-A", position_id=pid)
            for opt, (pid, iid, _, _, qty) in zip(book_a_options(as_of), _A_CONTRACTS)]
    rows.append(BookRow(None, 300.0, instrument_id="A-SH", underlying_id="A", as_of=as_of,
                        fund_id="F1", position_id="P3"))
    return rows


def book_a(as_of: Any = T_FRI) -> Book:
    """Book A (contract §2) at ``as_of``."""
    return Book.from_rows(book_a_rows(as_of))


def _b_option(as_of: Any) -> Option:
    return Option("call", 420.0, tau_between(as_of, EXPIRY_B), instrument_id="B-C-420",
                  underlying_id="B", expiry_at=EXPIRY_B)


def fund_b_rows(as_of: Any = T_FRI) -> list[BookRow]:
    """Book A plus P4 (long 2 calls on "B", structure "S-B"), all in fund "F1"."""
    return book_a_rows(as_of) + [BookRow(_b_option(as_of), 2.0, instrument_id="B-C-420",
                                         underlying_id="B", as_of=as_of, fund_id="F1",
                                         structure_id="S-B", position_id="P4")]


def fund_b(as_of: Any = T_FRI) -> Book:
    """Fund B (contract §2) at ``as_of``."""
    return Book.from_rows(fund_b_rows(as_of))


def snapshot_a(as_of: Any = T_FRI, *, S: float = 100.0, iv_shift: float = 0.0, r: float = 0.05,
               q: float = 0.02, marks: bool = True) -> MarketSnapshot:
    """Book A market at ``as_of``: spot "A", r, q, IVs (+ ``iv_shift``) and oracle marks."""
    iv = {iid: BOOK_A_IV[iid] + iv_shift for _, iid, *_ in _A_CONTRACTS}
    mk = {}
    if marks:
        tau = tau_between(as_of, EXPIRY_A)
        mk = {iid: _mark(S, K, tau, r, iv[iid], q, right) for _, iid, right, K, _ in _A_CONTRACTS}
    return MarketSnapshot(as_of, {"A": S}, r, div_yield={"A": q}, implied_vol=iv, option_mark=mk,
                          source="p3 fixture: Book A (oracle marks)")


def book_a_snapshots() -> tuple[MarketSnapshot, MarketSnapshot]:
    """Fri -> Mon pair for Book A (dt = 3/365): S 100 -> 102, IVs +.005, r .05 -> .0505."""
    return (snapshot_a(T_FRI),
            snapshot_a(T_MON, S=102.0, iv_shift=0.005, r=0.0505, q=0.02))


def snapshot_fund_b(as_of: Any = T_FRI, *, S_A: float = 100.0, S_B: float = 400.0,
                    iv_shift: float = 0.0, r: float = 0.05, marks: bool = True) -> MarketSnapshot:
    """Fund B market at ``as_of`` (q_A = .02, q_B = 0)."""
    a = snapshot_a(as_of, S=S_A, iv_shift=iv_shift, r=r, q=0.02, marks=marks)
    iv = dict(a.implied_vol)
    iv["B-C-420"] = BOOK_A_IV["B-C-420"] + iv_shift
    mk = dict(a.option_mark)
    if marks:
        mk["B-C-420"] = _mark(S_B, 420.0, tau_between(as_of, EXPIRY_B), r, iv["B-C-420"], 0.0,
                              "call")
    return MarketSnapshot(as_of, {"A": S_A, "B": S_B}, r, div_yield={"A": 0.02, "B": 0.0},
                          implied_vol=iv, option_mark=mk,
                          source="p3 fixture: Fund B (oracle marks)")


def fund_b_snapshots() -> tuple[MarketSnapshot, MarketSnapshot]:
    """Fri -> Mon pair for Fund B: A as in ``book_a_snapshots``, B 400 -> 396."""
    return (snapshot_fund_b(T_FRI),
            snapshot_fund_b(T_MON, S_A=102.0, S_B=396.0, iv_shift=0.005, r=0.0505))


# ============================================================================ four-leg structure

#: (position_id, instrument_id, right, strike, contracts); multiplier 100 each
FOUR_LEG_LEGS = (("L1", "X-C-100", "call", 100.0, 1.0), ("L2", "X-C-110", "call", 110.0, -1.0),
                 ("L3", "X-P-95", "put", 95.0, -1.0), ("L4", "X-P-85", "put", 85.0, 1.0))
#: tau = 1 at Thursday's close
FOUR_LEG_EXPIRY = instant_after(T_THU, 1.0)
FOUR_LEG_T0 = MappingProxyType({"S": 100.0, "sigma": 0.18, "r": 0.04, "q": 0.013})
FOUR_LEG_T1 = MappingProxyType({"S": 100.3, "sigma": 0.181, "r": 0.0401, "q": 0.0131})


def four_leg_book(as_of: Any = T_THU, *, shares: float = 100.0) -> Book:
    """The four legs plus ``shares`` shares of "X" (fund "F4", structure "4LEG")."""
    tau = tau_between(as_of, FOUR_LEG_EXPIRY)
    pid = [leg[0] for leg in FOUR_LEG_LEGS] + ["X-SH"]
    return Book.from_arrays(
        position_id=pid, instrument_id=[leg[1] for leg in FOUR_LEG_LEGS] + ["X-SH"],
        underlying_id="X", quantity=[leg[4] for leg in FOUR_LEG_LEGS] + [shares], as_of=as_of,
        kind=["option"] * 4 + ["equity"], right=[leg[2] for leg in FOUR_LEG_LEGS] + [""],
        strike=[leg[3] for leg in FOUR_LEG_LEGS] + [np.nan], expiry=[tau] * 4 + [np.nan],
        expiry_at=[FOUR_LEG_EXPIRY] * 4 + [None], fund_id="F4", structure_id="4LEG")


def _four_leg_snapshot(as_of: Any, st: Any) -> MarketSnapshot:
    tau = tau_between(as_of, FOUR_LEG_EXPIRY)
    iv = {leg[1]: st["sigma"] for leg in FOUR_LEG_LEGS}
    mk = {leg[1]: _mark(st["S"], leg[3], tau, st["r"], st["sigma"], st["q"], leg[2])
          for leg in FOUR_LEG_LEGS}
    return MarketSnapshot(as_of, {"X": st["S"]}, st["r"], div_yield={"X": st["q"]},
                          implied_vol=iv, option_mark=mk,
                          source="p3 fixture: four-leg structure (oracle marks)")


def four_leg_snapshots() -> tuple[MarketSnapshot, MarketSnapshot]:
    """Thu -> Fri pair (dt = 1/365) of the four-leg structure."""
    return _four_leg_snapshot(T_THU, FOUR_LEG_T0), _four_leg_snapshot(T_FRI, FOUR_LEG_T1)


def four_leg_near_zero_shares() -> float:
    """E = -(sum_legs N dV) / dS from the oracle (about -33.228): the structure's net P&L is 0."""
    s0, s1 = FOUR_LEG_T0, FOUR_LEG_T1
    t0, t1 = 1.0, tau_between(T_FRI, FOUR_LEG_EXPIRY)
    dv = math.fsum(100.0 * n * (_mark(s1["S"], K, t1, s1["r"], s1["sigma"], s1["q"], right)
                                - _mark(s0["S"], K, t0, s0["r"], s0["sigma"], s0["q"], right))
                   for _, _, right, K, n in FOUR_LEG_LEGS)
    return -dv / (s1["S"] - s0["S"])


def four_leg_near_zero_book(as_of: Any = T_THU) -> Book:
    """The four legs plus E = ``four_leg_near_zero_shares()`` shares (structure net P&L ~ 0)."""
    return four_leg_book(as_of, shares=four_leg_near_zero_shares())


# ============================================================================ Hull 49/50/20wk

HULL = MappingProxyType({"S": 49.0, "K": 50.0, "T": 20.0 / 52.0, "r": 0.05, "sigma": 0.2,
                         "q": 0.0})


def hull_book(as_of: Any = T_FRI) -> Book:
    """Long 1 call "H-C" and long 1 put "H-P" (M 100) on "H"; year-fraction expiry 20/52."""
    return Book.from_arrays(position_id=["H-C", "H-P"], instrument_id=["H-C", "H-P"],
                            underlying_id="H", quantity=1.0, as_of=as_of, right=["call", "put"],
                            strike=HULL["K"], expiry=HULL["T"], fund_id="F-H")


def hull_snapshot(as_of: Any = T_FRI) -> MarketSnapshot:
    """S 49, r .05, q 0, IV .2 for both contracts, oracle marks."""
    h = HULL
    mk = {iid: _mark(h["S"], h["K"], h["T"], h["r"], h["sigma"], h["q"], right)
          for iid, right in (("H-C", "call"), ("H-P", "put"))}
    return MarketSnapshot(as_of, {"H": h["S"]}, h["r"], div_yield={"H": 0.0},
                          implied_vol={"H-C": h["sigma"], "H-P": h["sigma"]}, option_mark=mk,
                          source="p3 fixture: Hull 49/50/20wk (oracle marks)")


# ============================================================================ infographic

#: the infographic's raw Greeks per option (F-2 / F-3 readings: vega 0.15/vp, theta -0.08/day)
INFOGRAPHIC_RAW = MappingProxyType({"delta": 0.5, "gamma": 0.02, "vega": 15.0, "theta": -29.2})
#: inferred BS state (closed form of GP-05, contract §9.6): sigma, tau
INFERRED_SIGMA = 0.540370243444252
INFERRED_TAU = 0.138793726912051


def infographic_book(as_of: Any = T_FRI) -> tuple[Book, GreekVector, float]:
    """(book, raw GreekVector (1,), spot): long 100 calls, M = 1, S = K = 100, "INF"."""
    book = Book.from_arrays(position_id=["INF-100C"], instrument_id=["INF-C-100"],
                            underlying_id="INF", quantity=100.0, multiplier=1.0, as_of=as_of,
                            right="call", strike=100.0, expiry=INFERRED_TAU)
    g = GreekVector(**{k: np.array([v]) for k, v in INFOGRAPHIC_RAW.items()})
    return book, g, 100.0


def infographic_snapshot(as_of: Any = T_FRI) -> MarketSnapshot:
    """S = 100, r = q = 0, IV = INFERRED_SIGMA for "INF-C-100", oracle mark."""
    mk = _mark(100.0, 100.0, INFERRED_TAU, 0.0, INFERRED_SIGMA, 0.0, "call")
    return MarketSnapshot(as_of, {"INF": 100.0}, 0.0, div_yield={"INF": 0.0},
                          implied_vol={"INF-C-100": INFERRED_SIGMA},
                          option_mark={"INF-C-100": mk},
                          source="p3 fixture: infographic (inferred BS state)")


# ============================================================================ model specs

HESTON_PARAMS = MappingProxyType({"kappa": 2.0, "theta": 0.04, "xi": 0.5, "rho": -0.7,
                                  "v0": 0.04})
MERTON_PARAMS = MappingProxyType({"sigma": 0.2, "lam": 0.5, "mu_j": -0.1, "delta": 0.15})


def heston_spec(**over: Any) -> PricerSpec:
    """PricerSpec("heston", HESTON_PARAMS) (vol state v0 from params; L4a)."""
    return PricerSpec("heston", {**HESTON_PARAMS, **over})


def merton_spec(**over: Any) -> PricerSpec:
    """PricerSpec("merton", MERTON_PARAMS) (diffusion sigma from params; L4a)."""
    return PricerSpec("merton", {**MERTON_PARAMS, **over})


# ============================================================================ events case

@dataclass(frozen=True)
class EventsCase:
    """Book at t0 and t1, the trades in (t0, t1] and both snapshots (contract §9.7)."""

    book0: Book
    book1: Book
    trades: tuple[TradeRow, ...]
    snap0: MarketSnapshot
    snap1: MarketSnapshot


_EV_LONG = instant_after(T_THU, 1.0)
_EV_ROLL_OLD = instant_after(T_THU, 30.0 / 365.0)
_EV_ROLL_NEW = instant_after(T_THU, 58.0 / 365.0)
_EV_EXP = to_utc_instant(T_FRI, "T_FRI")                 # expires exactly at t1
#: position_id -> (instrument_id, right, strike, expiry_at, n0, n1)
_EV_OPTIONS = {
    "EV-HELD": ("E-C-100", "call", 100.0, _EV_LONG, 10.0, 10.0),
    "EV-OPEN": ("E-C-105", "call", 105.0, _EV_LONG, 0.0, 5.0),
    "EV-CLOSE": ("E-P-95", "put", 95.0, _EV_LONG, -4.0, 0.0),
    "EV-ROLL-OLD": ("E-C-110-30D", "call", 110.0, _EV_ROLL_OLD, 3.0, 0.0),
    "EV-ROLL-NEW": ("E-C-110-58D", "call", 110.0, _EV_ROLL_NEW, 0.0, 3.0),
    "EV-EXP": ("E-C-98-EXP", "call", 98.0, _EV_EXP, 2.0, 0.0),
}
_EV_SHARES = ("EV-SH", "E-SH", 100.0, 100.0)
_EV_STATE0 = MappingProxyType({"S": 100.0, "sigma": 0.20, "r": 0.03, "q": 0.01})
_EV_STATE1 = MappingProxyType({"S": 101.0, "sigma": 0.205, "r": 0.03, "q": 0.01})
#: (position_id, quantity, hours after t0, link_id)
_EV_TRADES = (("EV-OPEN", 5.0, 6.0, None), ("EV-CLOSE", 4.0, 8.0, None),
              ("EV-ROLL-OLD", -3.0, 10.0, "ROLL-1"), ("EV-ROLL-NEW", 3.0, 10.0, "ROLL-1"))


def _ev_book(as_of: Any, which: int) -> Book:
    pids, iids, rights, strikes, taus, ats, qty = [], [], [], [], [], [], []
    for pid, (iid, right, K, at, n0, n1) in _EV_OPTIONS.items():
        n = (n0, n1)[which]
        if n == 0.0:
            continue
        pids.append(pid), iids.append(iid), rights.append(right), strikes.append(K)
        taus.append(tau_between(as_of, at)), ats.append(at), qty.append(n)
    pid, iid, n0, n1 = _EV_SHARES
    pids.append(pid), iids.append(iid), rights.append(""), strikes.append(np.nan)
    taus.append(np.nan), ats.append(None), qty.append((n0, n1)[which])
    kinds = ["option"] * (len(pids) - 1) + ["equity"]
    return Book.from_arrays(position_id=pids, instrument_id=iids, underlying_id="E",
                            quantity=qty, as_of=as_of, kind=kinds, right=rights, strike=strikes,
                            expiry=taus, expiry_at=ats, fund_id="F-EV")


def _ev_snapshot(as_of: Any, st: Any) -> MarketSnapshot:
    iv, mk = {}, {}
    for iid, right, K, at, _, _ in _EV_OPTIONS.values():
        tau = tau_between(as_of, at)
        if tau < 0.0:
            continue
        iv[iid] = st["sigma"]
        mk[iid] = _mark(st["S"], K, tau, st["r"], st["sigma"], st["q"], right)
    return MarketSnapshot(as_of, {"E": st["S"]}, st["r"], div_yield={"E": st["q"]},
                          implied_vol=iv, option_mark=mk, source="p3 fixture: events case")


def events_case() -> EventsCase:
    """One held option, an open, a close, a linked roll, an expiry at t1 and held shares."""
    t0 = to_utc_instant(T_THU, "T_THU")
    st1 = _EV_STATE1
    trades = []
    for pid, qty, hours, link in _EV_TRADES:
        iid, right, K, at, _, _ = _EV_OPTIONS[pid]
        when = t0 + np.timedelta64(int(hours * 3600), "s")
        px = _mark(st1["S"], K, tau_between(when, at), st1["r"], st1["sigma"], st1["q"], right)
        trades.append(TradeRow(pid, qty, px, time=when, instrument_id=iid, fees=1.0,
                               link_id=link))
    return EventsCase(book0=_ev_book(T_THU, 0), book1=_ev_book(T_FRI, 1), trades=tuple(trades),
                      snap0=_ev_snapshot(T_THU, _EV_STATE0), snap1=_ev_snapshot(T_FRI, st1))
