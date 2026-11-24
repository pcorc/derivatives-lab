"""Intra-period events and cash lines of one attribution period (contract §9.4) [X].

Purpose
    Positions held at both t0 and t1 are explained by Taylor / revaluation attribution on the held
    quantity; everything else that changed the book inside the period goes to separate event
    buckets valued at trade or expiry prices, plus explicit cash lines, so that the whole change
    in NAV is accounted for (IMPLEMENTATION_PLAN §7; SPEC_GREEK_PNL §6 A4 "Phase 3 adds new trade
    and closed trade buckets"). This module is pure array / bookkeeping logic: it never prices.
    ``dlab.attribution.report.attribute`` supplies the per-unit values V0 (t0) and V1 (t1), from
    the model or from marks per ``actual_source``, and turns the buckets into result rows.

API
    split_positions(book0, book1, trades=(), *, t0, t1, tau_source="expiry_at") -> PositionSplit
    check_contract_identity(book0, book1, *, dt, tau_source)        (raises on a mismatch)
    roll_book(book0, t1, *, dt, tau_source) -> Book | None          (book1 for "no changes")
    event_values(split, *, V0, V1, settle) -> {component: (P,) currency}
    settlement_prices(split, snap1, settlement) -> (S_settle (P,), source (P,))
    option_payoff(right, strike, S)
    financing(fund_cash, funds, *, rate, dt) -> (values (F,), supplied: bool)
    EVENT_COMPONENTS, TRADE_COMPONENTS, CASH_COMPONENTS

Quantity split (per position_id over the union of book0 and book1; M = multiplier)
    n0 = book0 quantity (0 when absent), n1 = book1 quantity (0 when absent; book1 None = empty);
    n_held = sign(n0)·min(|n0|, |n1|) if sign(n0) = sign(n1) != 0, else 0;
    n_c = n0 - n_held (closed),  n_o = n1 - n_held (opened).
    Expiring option (tau1 <= 0, see below): n1 must be 0; n_c = -Σ q (the traded closing
    quantity) and n_exp = n0 - n_c expires; n_held = n_o = 0.
Reconciliation (ValueError naming the position_id)
    every trade lies in t0 < time <= t1 and belongs to a position_id of book0 or book1 with the
    same instrument_id; Σ q = n1 - n0 to 1e-12·max(1, |n0|, |n1|, Σ|q|) (a non-expiring position);
    an expiring position takes closing trades only (no opening or sign-flipping trade), none after
    its expiry instant and none under tau_source="roll" (no instant to check them against).
    A book0 option with tau0 <= 0 raises (it must be live at t0).
Contract identity (a position_id present in both books must be the same contract)
    instrument_id, kind, right, style, strike, multiplier, underlying_id exactly (NaN = NaN), and
    expiry_at by datetime64 equality (NaT = NaT). tau_source="expiry_at": option expiry_at set in
    both; "roll": both expiry finite with |expiry1 - (expiry0 - Δt)| <= 1e-12. Raw expiry floats
    are never compared under "expiry_at" (each book holds tau at its own as_of, or NaN).
Expiry (contract §9.3)
    tau1 = year_fraction(t1, expiry_at) ("expiry_at"; expiring iff expiry_at <= t1) or
    expiry0 - Δt ("roll"; expiring iff tau1 <= 1e-12). S_settle = S1 when the expiry instant is t1
    (exact datetime64 equality, or |tau1| <= 1e-12 under "roll"), else settlement[underlying];
    absent / NaN settlement -> NaN (source "missing"; never S1). S1 itself must exist: an absent
    or stored-NaN S1 (MarketSnapshot keeps NaN as missing data) raises naming the ids.
Event buckets (currency, per position; P_c = VWAP of trades opposite in sign to n0, P_o = VWAP of
trades with the sign of n1, V per unit from the model or marks)
    closed_trade         n_c·M·(P_c - V0)
    new_trade            n_o·M·(V1 - P_o)
    intraperiod_trading  C_trades - n_c·M·P_c + n_o·M·P_o + Σ fees,  C_trades = -Σ q·M·P - Σ fees
    fees                 -Σ fees
    expiry               n_exp·M·[payoff(S_settle) - V0]
    A term whose quantity is 0 is exactly 0.0 and never evaluates its price (an empty VWAP is
    0/0). intraperiod_trading is evaluated in the algebraically identical, cancellation-free form
    M·min(V_buy, V_sell)·(P_sell - P_buy) (V_side = Σ|q|, P_side = VWAP of that side; identical
    given reconciliation in every sign case: add, reduce, close, flip, flat), so it is exactly 0.0
    when every trade only closes or only opens.
Cash (contract §9.4)
    financing per fund: cash0_f·(e^{r0·Δt} - 1) (``fund_cash`` None: 0.0 and the flag
    financing_not_supplied, the one L10 exception; an absent fund entry or a NaN / ±inf balance
    raises naming the fund); dividend per position: the supplied amount.
Identity (asserted by the tests; reported by ``attribute`` in diagnostics["nav_identity"])
    ΔNAV = Σ_book1 N·V1 - Σ_book0 N·V0 + C_trades + Σ n_exp·M·payoff + financing + dividends
         = Σ actual(held) + Σ event + Σ cash,
    because actual(held) = n_held·M·(V1 - V0) and n0 = n_held + n_c + n_exp, n1 = n_held + n_o.

Units
    quantities: contracts or shares (signed, + = long); M: units of underlying per contract;
    prices P, V0, V1, S_settle, payoff: currency per unit of underlying; fees, cash, every bucket:
    currency for the whole position; Δt, tau: years (ACT/365F).

Sources: Phase 3 interface contract §0.2 (L2, L3, L10), §9.3 (expiry routes, raising cases), §9.4,
    §9.7 (Events, Contract identity, Cash flags); IMPLEMENTATION_PLAN.md §7 (intra-period events,
    financing line); SPEC_GREEK_PNL_ATTRIBUTION §6 A4 (expiry in the period, opened / closed
    positions), §7.3 #9-#10, §8 Phase 3 ("new trades, closed trades, expiries, dividends
    buckets"); specs/COMPONENT_CATALOG.md GP.C20 (events part); ERRATA GP-27 (cash is "traded").
    Tag: [X] (project extension; the buckets are lead defaults, owner question §14 #10).

Limitations
    * Corporate actions, assignments and exercises are out of scope (TradeRow refuses them).
    * Dividends are an explicit per-position input (no ex-date schedule; continuous q prices);
      management fees and NAV per share are not modelled (contract §13).
    * A position_id keeps the fund / structure ids of its book0 row (book1 row if new): moving a
      position between funds inside a period is not represented.
    * Several distinct link ids on one side of a position are joined with "|" in sorted order.
    * Trades are aggregated in a Python loop (fine for thousands of trades per period).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.daycount import to_utc_instant, year_fraction
from ..data.schemas import TradeRow
from ..exposure.book import NO_FUND, Book
from ._schema import COMPONENTS

__all__ = ["EVENT_COMPONENTS", "TRADE_COMPONENTS", "CASH_COMPONENTS", "EVENT_TAU_SOURCES",
           "ROLL_EXPIRY_TOL", "PositionSplit", "split_positions", "check_contract_identity",
           "roll_book", "event_values", "settlement_prices", "option_payoff", "financing"]

#: event components (role "event"), from _schema
EVENT_COMPONENTS: tuple[str, ...] = COMPONENTS["event"]
#: the trade buckets every traded position gets (expiry only for expiring options)
TRADE_COMPONENTS: tuple[str, ...] = ("closed_trade", "new_trade", "intraperiod_trading", "fees")
#: cash components (role "cash")
CASH_COMPONENTS: tuple[str, ...] = COMPONENTS["cash"]
#: attribution tau sources (L7)
EVENT_TAU_SOURCES: tuple[str, ...] = ("expiry_at", "roll")
#: |tau1| <= this counts as "expires at t1" under tau_source="roll" (contract §9.3)
ROLL_EXPIRY_TOL = 1e-12
_QTY_RTOL = 1e-12
_MAX_IDS = 10
_CONTRACT_FIELDS = ("instrument_id", "kind", "right", "style", "strike", "multiplier", "underlying_id")
_CARRY_COLS = ("instrument_id", "underlying_id", "fund_id", "structure_id", "kind", "right", "style",
               "strike", "multiplier", "expiry_at", "expiry")

_UNITS: Mapping[str, str] = MappingProxyType({
    "n0": "contracts or shares at t0 (signed; 0 when absent from book0)",
    "n1": "contracts or shares at t1 (signed; 0 when absent from book1)",
    "n_held": "contracts or shares held over the whole period: sign(n0)·min(|n0|, |n1|) or 0",
    "n_closed": "contracts or shares closed in the period (n0 - n_held; expiring: traded closing qty)",
    "n_opened": "contracts or shares opened in the period (n1 - n_held)",
    "n_expired": "contracts or shares that expired in the period (n0 - n_closed on expiring options)",
    "multiplier": "units of underlying per contract (M)",
    "tau0": "years to expiry at t0 (ACT/365F; NaN for equity and positions absent from book0)",
    "tau1": "years to expiry at t1 (ACT/365F; <= 0 when expired in the period; NaN for equity)",
    "buy_qty": "Σ|q| of buy trades (contracts or shares)",
    "buy_value": "Σ|q|·P of buy trades (contracts x currency per unit of underlying)",
    "sell_qty": "Σ|q| of sell trades", "sell_value": "Σ|q|·P of sell trades",
    "trade_qty": "Σ q (signed contracts or shares)",
    "fees": "Σ fees (currency)",
    "trade_cash": "C_trades = -Σ q·M·P - Σ fees (currency)",
})


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ids_text(ids: np.ndarray, mask: np.ndarray) -> str:
    vals = list(dict.fromkeys(ids[mask].tolist()))
    shown = ", ".join(repr(v) for v in vals[:_MAX_IDS])
    return shown + (f" (+{len(vals) - _MAX_IDS} more)" if len(vals) > _MAX_IDS else "")


def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def _require_book(book: Any, name: str, *, allow_none: bool = False) -> None:
    if book is None and allow_none:
        return
    if not isinstance(book, Book):
        raise ValueError(f"{name} must be a dlab.exposure.book.Book, got {type(book).__name__}")


def _tau_source(ts: Any) -> str:
    if not isinstance(ts, str) or ts not in EVENT_TAU_SOURCES:
        raise ValueError(f"tau_source must be one of {EVENT_TAU_SOURCES} (attribution never mixes "
                         f"sources, L7), got {_short(ts)}")
    return ts


def _instant(x: Any, name: str) -> np.datetime64:
    return np.datetime64(to_utc_instant(x, name), "us")


def _float_eq(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | (np.isnan(a) & np.isnan(b))


# ============================================================================ contract identity

def check_contract_identity(book0: Book, book1: Book | None, *, dt: float, tau_source: str) -> None:
    """Raise ValueError if a position_id present in both books maps to different contracts.

    Compares instrument_id, kind, right, style, strike, multiplier and underlying_id exactly
    (NaN equals NaN), and expiry_at by datetime64 equality (NaT equals NaT). Under
    ``tau_source="expiry_at"`` option rows need expiry_at in both books; under "roll" both
    expiry year fractions must be finite with |expiry1 - (expiry0 - dt)| <= 1e-12. The message
    names the position_id and the differing field.
    """
    _require_book(book0, "book0")
    _require_book(book1, "book1", allow_none=True)
    ts = _tau_source(tau_source)
    if book1 is None:
        return
    _, i0, i1 = np.intersect1d(book0.position_id, book1.position_id, assume_unique=True,
                               return_indices=True)
    if i0.size == 0:
        return
    pid = book0.position_id[i0]

    def fail(mask: np.ndarray, field: str, a: np.ndarray, b: np.ndarray, why: str = "") -> None:
        j = int(np.flatnonzero(mask)[0])
        raise ValueError(f"position_id {str(pid[j])!r} maps to a different contract in book0 and book1: "
                         f"{field} {_short(a[j].item() if hasattr(a[j], 'item') else a[j])} != "
                         f"{_short(b[j].item() if hasattr(b[j], 'item') else b[j])}{why} (contract "
                         "identity, contract §9.4)")

    for field in _CONTRACT_FIELDS:
        a, b = getattr(book0, field)[i0], getattr(book1, field)[i1]
        bad = ~_float_eq(a, b) if a.dtype.kind == "f" else a != b
        if bad.any():
            fail(bad, field, a, b)
    a, b = book0.expiry_at[i0], book1.expiry_at[i1]
    bad = ~((a == b) | (np.isnat(a) & np.isnat(b)))
    if bad.any():
        fail(bad, "expiry_at", a, b)
    opt = book0.kind[i0] == "option"
    if ts == "expiry_at":
        lacking = opt & np.isnat(a)
        if lacking.any():
            fail(lacking, "expiry_at", a, b, "; tau_source='expiry_at' needs expiry_at on both books")
    else:
        e0, e1 = book0.expiry[i0], book1.expiry[i1]
        with np.errstate(invalid="ignore"):
            ok = np.isfinite(e0) & np.isfinite(e1) & (np.abs(e1 - (e0 - float(dt))) <= ROLL_EXPIRY_TOL)
        bad = opt & ~ok
        if bad.any():
            fail(bad, "expiry", e0, e1, f"; tau_source='roll' needs expiry1 = expiry0 - dt "
                                        f"(dt = {float(dt)!r} years) to 1e-12")


# ============================================================================ the split

@dataclass(frozen=True, eq=False)
class PositionSplit:
    """Quantity split of one period over the union of book0 / book1 position ids (sorted).

    Arrays are (P,) and read-only. ``row0`` / ``row1`` index the books (-1 = absent); the contract
    columns (instrument_id ... expiry) come from book0 where the position is in it, else from
    book1. See the module docstring for the rules and ``units`` for the units.
    """

    position_id: np.ndarray
    row0: np.ndarray
    row1: np.ndarray
    instrument_id: np.ndarray
    underlying_id: np.ndarray
    fund_id: np.ndarray
    structure_id: np.ndarray
    kind: np.ndarray
    right: np.ndarray
    style: np.ndarray
    strike: np.ndarray
    multiplier: np.ndarray
    expiry_at: np.ndarray
    expiry: np.ndarray
    n0: np.ndarray
    n1: np.ndarray
    n_held: np.ndarray
    n_closed: np.ndarray
    n_opened: np.ndarray
    n_expired: np.ndarray
    expiring: np.ndarray
    expires_at_t1: np.ndarray
    tau0: np.ndarray
    tau1: np.ndarray
    n_trades: np.ndarray
    trade_qty: np.ndarray
    buy_qty: np.ndarray
    buy_value: np.ndarray
    sell_qty: np.ndarray
    sell_value: np.ndarray
    fees: np.ndarray
    close_link: np.ndarray
    open_link: np.ndarray
    t0: np.datetime64
    t1: np.datetime64
    dt: float
    tau_source: str
    units: Mapping[str, str]
    diagnostics: dict

    @property
    def n(self) -> int:
        """Number of positions P in the union."""
        return int(self.position_id.shape[0])

    @property
    def in_book0(self) -> np.ndarray:
        return self.row0 >= 0

    @property
    def in_book1(self) -> np.ndarray:
        return self.row1 >= 0

    @property
    def is_option(self) -> np.ndarray:
        return self.kind == "option"

    @property
    def trade_cash(self) -> np.ndarray:
        """C_trades = -Σ q·M·P - Σ fees (currency), per position."""
        return -self.multiplier * (self.buy_value - self.sell_value) - self.fees

    def _vwap(self, qty: np.ndarray, value: np.ndarray) -> np.ndarray:
        out = np.full(self.n, np.nan)
        m = qty > 0.0
        out[m] = value[m] / qty[m]
        return out

    @property
    def p_buy(self) -> np.ndarray:
        """VWAP of buy trades (NaN without buys)."""
        return self._vwap(self.buy_qty, self.buy_value)

    @property
    def p_sell(self) -> np.ndarray:
        """VWAP of sell trades (NaN without sells)."""
        return self._vwap(self.sell_qty, self.sell_value)

    @property
    def p_close(self) -> np.ndarray:
        """P_c: VWAP of trades opposite in sign to n0 (NaN where undefined)."""
        return np.where(self.n0 > 0.0, self.p_sell, np.where(self.n0 < 0.0, self.p_buy, np.nan))

    @property
    def p_open(self) -> np.ndarray:
        """P_o: VWAP of trades with the sign of n1 (NaN where undefined)."""
        return np.where(self.n1 > 0.0, self.p_buy, np.where(self.n1 < 0.0, self.p_sell, np.nan))


def _gather(book0: Book, book1: Book | None, row0: np.ndarray, row1: np.ndarray, name: str) -> np.ndarray:
    """Column ``name`` per union position: book0's row where present, else book1's."""
    a0 = getattr(book0, name)
    if book1 is None:
        return a0[row0]
    a1 = getattr(book1, name)
    src = np.concatenate([a0, a1])
    idx = np.where(row0 >= 0, row0, a0.shape[0] + row1)
    return src[idx]


def split_positions(book0: Book, book1: Book | None, trades: Sequence[TradeRow] = (), *, t0: Any,
                    t1: Any, tau_source: str = "expiry_at") -> PositionSplit:
    """Split every position_id of book0 ∪ book1 into held / closed / opened / expired quantities.

    ``book1=None`` is an empty book at t1. Validates the contract identity, the trades (types,
    period window, ids, instrument ids) and the reconciliation, and raises ValueError naming the
    position_id on any violation (module docstring). ``t0`` / ``t1`` are the snapshot instants.
    """
    _require_book(book0, "book0")
    _require_book(book1, "book1", allow_none=True)
    ts = _tau_source(tau_source)
    t0_, t1_ = _instant(t0, "t0"), _instant(t1, "t1")
    if not t1_ > t0_:
        raise ValueError(f"t1 must be after t0 (got t0 = {t0_}, t1 = {t1_})")
    dt = float(year_fraction(t0_, t1_))
    check_contract_identity(book0, book1, dt=dt, tau_source=ts)
    if isinstance(trades, TradeRow):
        trades = (trades,)
    try:
        trades = tuple(trades)
    except TypeError:
        raise ValueError(f"trades must be a sequence of dlab.data.TradeRow, got {_short(trades)}") from None

    ids0 = book0.position_id
    ids1 = book1.position_id if book1 is not None else np.empty(0, dtype=ids0.dtype)
    pid = np.union1d(ids0, ids1)
    P = pid.size
    row0 = np.full(P, -1, dtype=np.int64)
    row0[np.searchsorted(pid, ids0)] = np.arange(ids0.size)
    row1 = np.full(P, -1, dtype=np.int64)
    if ids1.size:
        row1[np.searchsorted(pid, ids1)] = np.arange(ids1.size)
    in0, in1 = row0 >= 0, row1 >= 0
    col = {name: _gather(book0, book1, row0, row1, name) for name in _CARRY_COLS}
    n0 = np.zeros(P)
    n0[in0] = book0.quantity[row0[in0]]
    n1 = np.zeros(P)
    if book1 is not None:
        n1[in1] = book1.quantity[row1[in1]]
    opt = col["kind"] == "option"
    at = col["expiry_at"]

    # ---- tau0 / tau1 and the expiry classification (contract §9.3, L7)
    tau0 = np.full(P, np.nan)
    tau1 = np.full(P, np.nan)
    r0 = in0 & opt
    if ts == "expiry_at":
        lacking = opt & np.isnat(at)
        if lacking.any():
            raise ValueError("tau_source='expiry_at' needs expiry_at on every option row; missing at "
                             f"position_id {_ids_text(pid, lacking)}")
        if r0.any():
            tau0[r0] = year_fraction(np.full(int(r0.sum()), t0_), at[r0], allow_negative=True)
        if opt.any():
            tau1[opt] = year_fraction(np.full(int(opt.sum()), t1_), at[opt], allow_negative=True)
        expiring = opt & (at <= t1_)
        at_t1 = opt & (at == t1_)
    else:
        exp = col["expiry"]
        lacking = opt & np.isnan(exp)
        if lacking.any():
            raise ValueError("tau_source='roll' needs a year-fraction expiry on every option row; NaN "
                             f"at position_id {_ids_text(pid, lacking)}")
        tau0[r0] = exp[r0]
        tau1[opt] = np.where(in0[opt], exp[opt] - dt, exp[opt])
        with np.errstate(invalid="ignore"):
            expiring = opt & (tau1 <= ROLL_EXPIRY_TOL)
            at_t1 = opt & (np.abs(tau1) <= ROLL_EXPIRY_TOL)
    with np.errstate(invalid="ignore"):
        dead = r0 & ~(tau0 > 0.0)
    if dead.any():
        raise ValueError(f"book0 option(s) expired at or before t0 (tau0 <= 0) at position_id "
                         f"{_ids_text(pid, dead)}: a book0 option must be live at t0 (contract §9.3)")
    held_expired = expiring & (n1 != 0.0)
    if held_expired.any():
        j = int(np.flatnonzero(held_expired)[0])
        raise ValueError(f"position_id {str(pid[j])!r} expired in the period but book1 holds {n1[j]!r} "
                         "of it (an expired option has n1 = 0; contract §9.3)")

    # ---- trades: validation and per-position aggregation
    per: dict[int, list] = {}
    iid = col["instrument_id"]
    for k, tr in enumerate(trades):
        if not isinstance(tr, TradeRow):
            raise ValueError(f"trades[{k}] must be a dlab.data.TradeRow, got {type(tr).__name__}")
        j = int(np.searchsorted(pid, tr.position_id))
        if j >= P or pid[j] != tr.position_id:
            raise ValueError(f"trades[{k}]: position_id {tr.position_id!r} is in neither book0 nor book1 "
                             "(unreconciled trade; a flat -> flat round trip needs the position with "
                             "quantity 0 in a book, which supplies its multiplier)")
        if tr.instrument_id != iid[j]:
            raise ValueError(f"trades[{k}] for position_id {tr.position_id!r} has instrument_id "
                             f"{tr.instrument_id!r}, but the position holds {str(iid[j])!r}")
        if not (t0_ < tr.time <= t1_):
            raise ValueError(f"trades[{k}] for position_id {tr.position_id!r} at {tr.time} lies outside "
                             f"the period (t0, t1] = ({t0_}, {t1_}]")
        per.setdefault(j, []).append(tr)

    n_trades = np.zeros(P, dtype=np.int64)
    trade_qty = np.zeros(P)
    buy_qty, buy_value = np.zeros(P), np.zeros(P)
    sell_qty, sell_value = np.zeros(P), np.zeros(P)
    fees = np.zeros(P)
    close_link = np.full(P, "", dtype=object)
    open_link = np.full(P, "", dtype=object)
    for j, trs in per.items():
        q = [t.quantity for t in trs]
        n_trades[j] = len(trs)
        trade_qty[j] = math.fsum(q)
        buys = [t for t in trs if t.quantity > 0.0]
        sells = [t for t in trs if t.quantity < 0.0]
        buy_qty[j] = math.fsum(t.quantity for t in buys)
        buy_value[j] = math.fsum(t.quantity * t.price for t in buys)
        sell_qty[j] = math.fsum(-t.quantity for t in sells)
        sell_value[j] = math.fsum(-t.quantity * t.price for t in sells)
        fees[j] = math.fsum(t.fees for t in trs)
        close_side = sells if n0[j] > 0.0 else (buys if n0[j] < 0.0 else [])
        open_side = buys if n1[j] > 0.0 else (sells if n1[j] < 0.0 else [])
        close_link[j] = "|".join(sorted({t.link_id for t in close_side if t.link_id}))
        open_link[j] = "|".join(sorted({t.link_id for t in open_side if t.link_id}))
        if expiring[j]:
            name = str(pid[j])
            if ts == "roll":
                raise ValueError(f"trades on position_id {name!r}, which expires in the period, cannot be "
                                 "checked against an expiry instant under tau_source='roll' (use "
                                 "tau_source='expiry_at')")
            late = [t for t in trs if t.time > at[j]]
            if late:
                raise ValueError(f"position_id {name!r} has a trade at {late[0].time} after its expiry "
                                 f"instant {at[j]} (contract §9.3)")
            s0 = np.sign(n0[j])
            if s0 == 0.0 or any(np.sign(t.quantity) == s0 for t in trs) \
                    or sum(abs(t.quantity) for t in trs) > abs(n0[j]) * (1.0 + _QTY_RTOL):
                raise ValueError(f"position_id {name!r} expires in the period: it takes closing trades "
                                 f"only (no opening or sign-flipping trades); n0 = {n0[j]!r}, trade "
                                 f"quantities {q}")

    # ---- reconciliation and the split
    gap = trade_qty - (n1 - n0)
    with np.errstate(invalid="ignore"):
        scale = np.maximum.reduce([np.ones(P), np.abs(n0), np.abs(n1), buy_qty + sell_qty])
    bad = ~expiring & (np.abs(gap) > _QTY_RTOL * scale)
    if bad.any():
        j = int(np.flatnonzero(bad)[0])
        raise ValueError(f"trades do not reconcile book0 → book1 for {str(pid[j])!r}: Σ trade quantity = "
                         f"{trade_qty[j]!r} but n1 - n0 = {n1[j] - n0[j]!r} (n0 = {n0[j]!r}, n1 = "
                         f"{n1[j]!r})")
    s0, s1 = np.sign(n0), np.sign(n1)
    same = (s0 == s1) & (s0 != 0.0)
    n_held = np.where(same & ~expiring, s0 * np.minimum(np.abs(n0), np.abs(n1)), 0.0)
    n_closed = np.where(expiring, -trade_qty, n0 - n_held)
    n_opened = np.where(expiring, 0.0, n1 - n_held)
    n_expired = np.where(expiring, n0 - n_closed, 0.0)
    for a in (n_held, n_closed, n_opened, n_expired):
        a[a == 0.0] = 0.0                                   # no signed zeros
    diag = {"n_positions": P, "n_held": int(np.count_nonzero(n_held)),
            "n_closed": int(np.count_nonzero(n_closed)), "n_opened": int(np.count_nonzero(n_opened)),
            "n_expiring": int(np.count_nonzero(expiring)), "n_trades": len(trades)}
    arrays = dict(position_id=pid, row0=row0, row1=row1, **col, n0=n0, n1=n1, n_held=n_held,
                  n_closed=n_closed, n_opened=n_opened, n_expired=n_expired, expiring=expiring,
                  expires_at_t1=at_t1, tau0=tau0, tau1=tau1, n_trades=n_trades, trade_qty=trade_qty,
                  buy_qty=buy_qty, buy_value=buy_value, sell_qty=sell_qty, sell_value=sell_value,
                  fees=fees, close_link=close_link.astype(str), open_link=open_link.astype(str))
    arrays = {k: _readonly(np.array(v)) for k, v in arrays.items()}
    return PositionSplit(**arrays, t0=t0_, t1=t1_, dt=dt, tau_source=ts, units=_UNITS,
                         diagnostics=diag)


# ============================================================================ book1 for "no changes"

def roll_book(book0: Book, t1: Any, *, dt: float, tau_source: str) -> Book | None:
    """book0 minus the options that expire by t1, at as_of = t1 with expiry rolled to tau1.

    tau1 = year_fraction(t1, expiry_at) ("expiry_at") or expiry - dt ("roll"), so the contract
    identity passes under either tau source. None when every row expires (an empty book).
    """
    _require_book(book0, "book0")
    ts = _tau_source(tau_source)
    t1_ = _instant(t1, "t1")
    opt = book0.is_option
    tau1 = np.full(book0.n, np.nan)
    if ts == "expiry_at":
        lacking = opt & np.isnat(book0.expiry_at)
        if lacking.any():
            raise ValueError("tau_source='expiry_at' needs expiry_at on every option row; missing at "
                             f"position_id {_ids_text(book0.position_id, lacking)}")
        if opt.any():
            tau1[opt] = year_fraction(np.full(int(opt.sum()), t1_), book0.expiry_at[opt],
                                      allow_negative=True)
        live = tau1 > 0.0
    else:
        lacking = opt & np.isnan(book0.expiry)
        if lacking.any():
            raise ValueError("tau_source='roll' needs a year-fraction expiry on every option row; NaN at "
                             f"position_id {_ids_text(book0.position_id, lacking)}")
        tau1[opt] = book0.expiry[opt] - float(dt)
        live = tau1 > ROLL_EXPIRY_TOL
    keep = ~opt | live
    if not keep.any():
        return None
    cols = {k: np.array(v, copy=True) for k, v in book0.select(keep).columns().items()}
    cols["expiry"] = np.where(opt, tau1, np.nan)[keep]
    cols["as_of"] = np.full(int(keep.sum()), t1_, dtype="datetime64[us]")
    return Book(**cols)


# ============================================================================ values

def option_payoff(right: Any, strike: Any, S: Any) -> np.ndarray:
    """Exercise value per unit of underlying: max(S - K, 0) for calls, max(K - S, 0) for puts
    (NaN S propagates)."""
    r = np.asarray(right)
    K = np.asarray(strike, dtype=np.float64)
    s = np.asarray(S, dtype=np.float64)
    bad = ~np.isin(r, ("call", "put"))
    if bad.any():
        raise ValueError(f"right must be 'call' or 'put', got {_short(np.unique(r[bad]).tolist())}")
    return np.where(r == "call", np.maximum(s - K, 0.0), np.maximum(K - s, 0.0))


def _per_position(x: Any, P: int, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.shape != (P,):
        raise ValueError(f"{name} must have shape ({P},) (one value per position of the split), got {a.shape}")
    return a


def event_values(split: PositionSplit, *, V0: Any, V1: Any, settle: Any) -> dict[str, np.ndarray]:
    """Event buckets per position (currency; module docstring). ``V0`` / ``V1``: per-unit values at
    t0 / t1 (model or marks); ``settle``: S_settle per position (NaN where not expiring). A bucket
    whose quantity is 0 is exactly 0.0 and never reads its price or value."""
    if not isinstance(split, PositionSplit):
        raise ValueError(f"split must be a PositionSplit, got {type(split).__name__}")
    P = split.n
    v0 = _per_position(V0, P, "V0")
    v1 = _per_position(V1, P, "V1")
    s = _per_position(settle, P, "settle")
    M = split.multiplier
    nc, no, ne = split.n_closed, split.n_opened, split.n_expired
    closed = np.zeros(P)
    m = nc != 0.0
    closed[m] = nc[m] * M[m] * (split.p_close[m] - v0[m])
    new = np.zeros(P)
    m = no != 0.0
    new[m] = no[m] * M[m] * (v1[m] - split.p_open[m])
    intra = np.zeros(P)
    rt = np.minimum(split.buy_qty, split.sell_qty)
    m = rt > 0.0
    intra[m] = M[m] * rt[m] * (split.p_sell[m] - split.p_buy[m])
    expiry = np.zeros(P)
    m = ne != 0.0
    if m.any():
        pay = option_payoff(split.right[m], split.strike[m], s[m])
        expiry[m] = ne[m] * M[m] * (pay - v0[m])
    fees = -split.fees
    fees = np.where(fees == 0.0, 0.0, fees)
    return {"closed_trade": closed, "new_trade": new, "intraperiod_trading": intra, "fees": fees,
            "expiry": expiry}


def settlement_prices(split: PositionSplit, snap1: Any, settlement: Mapping[str, float] | None
                      ) -> tuple[np.ndarray, np.ndarray]:
    """(S_settle (P,), source (P,) str) for the expiring positions with n_expired != 0.

    source "S1" (expiry instant = t1: the t1 spot, which must exist: an absent key or a stored
    NaN, MarketSnapshot's missing data, raises ValueError naming the underlying and position
    ids), "settlement" (the supplied settlement[underlying_id]) or "missing" (absent or NaN:
    S_settle NaN, never S1); "" elsewhere.
    """
    if not isinstance(split, PositionSplit):
        raise ValueError(f"split must be a PositionSplit, got {type(split).__name__}")
    P = split.n
    S = np.full(P, np.nan)
    src = np.full(P, "", dtype="<U10")
    need = split.expiring & (split.n_expired != 0.0)
    at = need & split.expires_at_t1
    if at.any():
        S[at] = np.asarray(snap1.spot_of(split.underlying_id[at]), dtype=np.float64).reshape(-1)
        nan_s1 = at & np.isnan(S)
        if nan_s1.any():
            raise ValueError(f"MarketSnapshot.spot at t1 is NaN (missing data) for underlying_id(s) "
                             f"{_ids_text(split.underlying_id, nan_s1)}, needed by position_id(s) "
                             f"{_ids_text(split.position_id, nan_s1)}: an option expiring at t1 settles "
                             "at S1, never at settlement[u] (contract §9.3); a stored NaN raises like an "
                             "absent key")
        src[at] = "S1"
    before = np.flatnonzero(need & ~split.expires_at_t1)
    smap = {} if settlement is None else settlement
    for j in before.tolist():
        v = smap.get(str(split.underlying_id[j]), math.nan)
        S[j] = v
        src[j] = "missing" if math.isnan(v) else "settlement"
    return S, src


def financing(fund_cash: Mapping[str, float] | None, funds: Sequence[str], *, rate: float,
              dt: float) -> tuple[np.ndarray, bool]:
    """Financing per fund: cash0_f·(e^{rate·dt} - 1) (currency, in ``funds`` order).

    ``fund_cash`` None: zeros and supplied=False (flag financing_not_supplied; the documented L10
    exception). Otherwise every fund of ``funds`` needs an entry, and every entry must name one of
    ``funds``; values must be real numbers (NaN and ±inf raise naming the fund: a NaN balance
    takes the absent-entry route, never a NaN financing row without a flag).
    """
    funds = list(funds)
    if fund_cash is None:
        return np.zeros(len(funds)), False
    if not isinstance(fund_cash, Mapping):
        raise ValueError(f"fund_cash must be a mapping fund_id -> cash balance at t0, got {_short(fund_cash)}")
    clean: dict[str, float] = {}
    for k, v in fund_cash.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"fund_cash keys must be fund ids (non-empty str), got {_short(k)}")
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            raise ValueError(f"fund_cash[{k!r}] must be a real cash balance, got {_short(v)}")
        if math.isnan(float(v)):
            raise ValueError(f"fund_cash[{k!r}] is NaN: a cash balance must be a real number (a missing "
                             "balance raises like an absent entry; pass fund_cash=None to book 0.0 flagged "
                             "financing_not_supplied)")
        if math.isinf(float(v)):
            raise ValueError(f"fund_cash[{k!r}] is {float(v)!r}: ±inf is not a cash balance (D-inf)")
        clean[k] = float(v)
    missing = [f for f in funds if f not in clean]
    if missing:
        raise ValueError(f"fund_cash has no entry for fund_id(s) {', '.join(repr(f) for f in missing[:_MAX_IDS])} "
                         f"held in the books (pass the t0 cash balance, or fund_cash=None to book 0.0 "
                         "flagged financing_not_supplied)")
    extra = [k for k in clean if k not in set(funds)]
    if extra:
        raise ValueError(f"fund_cash names fund_id(s) {', '.join(repr(f) for f in extra[:_MAX_IDS])} that "
                         f"hold no position in book0 or book1 (funds: {funds[:_MAX_IDS]}; "
                         f"{NO_FUND!r} is the id of positions without a fund)")
    growth = math.expm1(float(rate) * float(dt))
    return np.array([clean[f] * growth for f in funds], dtype=np.float64), True
