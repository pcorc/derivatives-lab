"""Tests for ``dlab.attribution.events`` and the event / cash rows of ``attribute`` (contract §9.4, §9.7).

- Quantity split: n_held = sign(n0)·min(|n0|, |n1|) when sign(n0) = sign(n1) != 0, else 0;
  n_c = n0 - n_held, n_o = n1 - n_held; expiring options: n1 = 0, n_c = the traded closing
  quantity, the rest expires.
- Worked checks (contract §9.4): sell 4 of 10; 10 -> 10 round trip; open from flat; flat -> flat.
- The §9.4 identity ΔNAV = Σ_book1 N·V1 - Σ_book0 N·V0 + C_trades + Σ N_exp·payoff + financing +
  dividends = Σ actual(held) + Σ event + Σ cash, with marks from the independent oracle
  (``tests/_p3_oracle.py``) and ``actual_source="marks"``, rel 1e-12 of Σ|terms|; long and short
  for open from flat, full close, partial reduce, add, flip, flat -> flat round trip, and an
  expiring option partly closed intraday on its expiry day; the shared events case (open, close,
  linked roll, expiry at t1). Every event row is finite (no NaN from empty VWAPs) and labelled.
- Contract identity (C1 blocker): expiry_at set with expiry = tau0 / tau1 (and NaN / NaN)
  reconciles; a different expiry_at, strike or multiplier raises naming the field; under
  ``tau_source="roll"`` expiry1 = expiry0 - Δt reconciles and a stale expiry1 = expiry0 raises.
- Cash: without ``fund_cash`` the financing row is 0.0 and flagged; with it, cash0·(e^{r0Δt} - 1);
  dividends rows; ``dividends_not_supplied`` on equity actual rows; a NaN balance or dividend
  raises naming the id (review R4-1).
- Event valuations under non-BS engines (``report._date_values``, review R4-3): a closed
  American (CRR), a closed Merton, an opened Heston, an American expiring at t1 and closed /
  opened Monte Carlo rows, against independent references written here (a textbook CRR
  lattice, Merton's Poisson series of oracle BS prices, a Gil-Pelaez Heston integral with
  scipy quad, the oracle BS price for MC within Bonferroni bands), with labels and flags.

The ΔNAV reference is computed here from the fixture data (oracle marks, trade list) with
math.fsum, never from the module under test.

Sources: Phase 3 interface contract §9.3 (expiry routes), §9.4, §9.7; IMPLEMENTATION_PLAN.md §7;
SPEC_GREEK_PNL_ATTRIBUTION §6 A4 (opened / closed positions, Phase 3 buckets), §8 Phase 3;
catalog GP.C20 (events part); ERRATA GP-27 (labels).
"""
from __future__ import annotations

import cmath
import math

import numpy as np
import pytest
from scipy import integrate, stats

from dlab.attribution import events as EV
from dlab.attribution.report import attribute
from dlab.attribution.result import AttributionConfig
from dlab.core.daycount import to_utc_instant
from dlab.core.snapshot import MarketSnapshot
from dlab.data.schemas import TradeRow
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close, assert_mc_within

T0 = to_utc_instant(B.T_THU, "t0")
T1 = to_utc_instant(B.T_FRI, "t1")
DT = 1.0 / 365.0
MARKS = AttributionConfig(actual_source="marks")
MARKS_STEP = AttributionConfig(method="stepwise", actual_source="marks")


def _hours(h: float) -> np.datetime64:
    return T0 + np.timedelta64(int(round(h * 3600)), "s")


# --------------------------------------------------------------------------------------------- #
# a one-contract market on "Z" with oracle marks
# --------------------------------------------------------------------------------------------- #
Z_EXP = B.instant_after(B.T_THU, 0.5)
Z_ST0 = {"S": 100.0, "sigma": 0.2, "r": 0.03, "q": 0.01}
Z_ST1 = {"S": 101.5, "sigma": 0.21, "r": 0.031, "q": 0.01}
Z_CONTRACTS = {"Z-C-100": ("call", 100.0, Z_EXP), "Z-P-95": ("put", 95.0, Z_EXP),
               "Z-C-102-EXP": ("call", 102.0, T1),                       # expires exactly at t1
               "Z-P-104-EXP": ("put", 104.0, T0 + np.timedelta64(12, "h"))}  # expires mid-period


def _z_snapshot(as_of, st) -> MarketSnapshot:
    t = to_utc_instant(as_of, "as_of")
    iv, mk = {}, {}
    for iid, (right, K, at) in Z_CONTRACTS.items():
        tau = B.tau_between(t, at)
        if tau < 0.0:
            continue
        iv[iid] = st["sigma"]
        mk[iid] = float(orc.price(st["S"], K, tau, st["r"], st["sigma"], st["q"], right))
    return MarketSnapshot(t, {"Z": st["S"]}, st["r"], div_yield={"Z": st["q"]}, implied_vol=iv,
                          option_mark=mk, source="test_events: Z (oracle marks)")


SNAP0 = _z_snapshot(B.T_THU, Z_ST0)
SNAP1 = _z_snapshot(B.T_FRI, Z_ST1)


def _z_book(as_of, rows, *, fund="F-Z") -> Book:
    """rows: list of (position_id, instrument_id or 'Z-SH', quantity[, multiplier])."""
    t = to_utc_instant(as_of, "as_of")
    pid, iid, kind, right, K, tau, at, qty, mult = [], [], [], [], [], [], [], [], []
    for row in rows:
        p, i, n = row[:3]
        m = row[3] if len(row) > 3 else None
        pid.append(p), iid.append(i), qty.append(n)
        if i == "Z-SH":
            kind.append("equity"), right.append(""), K.append(np.nan), tau.append(np.nan)
            at.append(None), mult.append(1.0 if m is None else m)
        else:
            r_, k_, a_ = Z_CONTRACTS[i]
            kind.append("option"), right.append(r_), K.append(k_)
            tau_i = B.tau_between(t, a_)
            tau.append(tau_i if tau_i >= 0.0 else np.nan)       # Book: expiry >= 0 or NaN + expiry_at
            at.append(a_), mult.append(100.0 if m is None else m)
    return Book.from_arrays(position_id=pid, instrument_id=iid, underlying_id="Z", quantity=qty,
                            as_of=t, kind=kind, right=right, strike=K, expiry=tau, expiry_at=at,
                            multiplier=mult, fund_id=fund)


def _mark(snap: MarketSnapshot, iid: str) -> float:
    return snap.spot["Z"] if iid == "Z-SH" else snap.option_mark[iid]


def _payoff(right: str, K: float, S: float) -> float:
    return max(S - K, 0.0) if right == "call" else max(K - S, 0.0)


def nav_reference(book0, book1, trades, snap0, snap1, *, settlement=None, fund_cash=None,
                  dividends=None) -> tuple[float, float]:
    """(ΔNAV, Σ|terms|) of contract §9.4 from the fixture data alone (oracle marks)."""
    t1 = snap1.as_of
    terms = []
    rows1 = {} if book1 is None else {p: i for i, p in enumerate(book1.position_id.tolist())}
    rows0 = {p: i for i, p in enumerate(book0.position_id.tolist())}

    def mark(snap, book, i):
        iid = str(book.instrument_id[i])
        if book.kind[i] == "equity":
            return snap.spot[str(book.underlying_id[i])]
        return snap.option_mark[iid]

    if book1 is not None:
        for i in range(book1.n):
            if book1.quantity[i] != 0.0:
                terms.append(book1.quantity[i] * book1.multiplier[i] * mark(snap1, book1, i))
    traded: dict[str, float] = {}
    for tr in trades:
        i0, i1 = rows0.get(tr.position_id), rows1.get(tr.position_id)
        M = book0.multiplier[i0] if i0 is not None else book1.multiplier[i1]
        terms.append(-tr.quantity * M * tr.price)
        terms.append(-tr.fees)
        traded[tr.position_id] = traded.get(tr.position_id, 0.0) + tr.quantity
    for i in range(book0.n):
        n0 = book0.quantity[i]
        if n0 != 0.0:
            terms.append(-n0 * book0.multiplier[i] * mark(snap0, book0, i))
        if book0.kind[i] == "option" and book0.expiry_at[i] <= t1:
            pid = str(book0.position_id[i])
            n_exp = n0 + traded.get(pid, 0.0)              # n0 - n_c, n_c = -Σ q
            if n_exp != 0.0:
                at = book0.expiry_at[i]
                S = snap1.spot[str(book0.underlying_id[i])] if at == t1 else \
                    settlement[str(book0.underlying_id[i])]
                terms.append(n_exp * book0.multiplier[i] * _payoff(str(book0.right[i]),
                                                                    float(book0.strike[i]), S))
    if fund_cash:
        for f, c in fund_cash.items():
            terms.append(c * math.expm1(snap0.rate * snap0.dt_to(snap1)))
    if dividends:
        terms.extend(dividends.values())
    return math.fsum(terms), math.fsum(abs(x) for x in terms)


def rows_total(res) -> float:
    """Σ actual(held) + Σ event + Σ cash over the primary method's rows."""
    sel = res.select(method=res.config.method, role=("actual", "event", "cash"))
    return math.fsum(sel.value.tolist())


def assert_identity(res, book0, book1, trades, snap0=SNAP0, snap1=SNAP1, **kw):
    ref, scale = nav_reference(book0, book1, trades, snap0, snap1, **kw)
    got = rows_total(res)
    assert math.isfinite(got)
    assert abs(got - ref) <= 1e-12 * max(scale, 1.0), (got, ref, scale)
    diag = res.diagnostics["nav_identity"]
    assert_close(diag["delta_nav"], ref, rtol=0.0, atol=1e-12 * max(scale, 1.0))
    ev = res.select(role="event")
    assert np.isfinite(ev.value).all(), "event rows must be finite (no NaN from empty VWAPs)"
    for m in ev.measure.tolist():
        assert m == "traded"


def _tr(pid, qty, price, hours, *, iid="Z-C-100", fees=0.0, link=None) -> TradeRow:
    return TradeRow(pid, qty, price, time=_hours(hours), instrument_id=iid, fees=fees, link_id=link)


def _event(res, pid, comp) -> float:
    sel = res.select(position_id=pid, role="event", component=comp)
    assert sel.n_rows == 1, (pid, comp, sel.n_rows)
    return float(sel.value[0])


V0_C = SNAP0.option_mark["Z-C-100"]
V1_C = SNAP1.option_mark["Z-C-100"]


# --------------------------------------------------------------------------------------------- #
# quantity split and worked checks
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("n0, n1, held, closed, opened", [
    (10.0, 10.0, 10.0, 0.0, 0.0), (10.0, 6.0, 6.0, 4.0, 0.0), (10.0, 15.0, 10.0, 0.0, 5.0),
    (10.0, 0.0, 0.0, 10.0, 0.0), (0.0, 5.0, 0.0, 0.0, 5.0), (10.0, -5.0, 0.0, 10.0, -5.0),
    (-10.0, -4.0, -4.0, -6.0, 0.0), (-10.0, -12.0, -10.0, 0.0, -2.0), (-3.0, 2.0, 0.0, -3.0, 2.0),
    (0.0, 0.0, 0.0, 0.0, 0.0),
])
def test_quantity_split_rule(n0, n1, held, closed, opened):
    b0 = _z_book(B.T_THU, [("P", "Z-C-100", n0)])
    b1 = _z_book(B.T_FRI, [("P", "Z-C-100", n1)])
    trades = () if n1 == n0 else (_tr("P", n1 - n0, 5.0, 3.0),)
    sp = EV.split_positions(b0, b1, trades, t0=T0, t1=T1, tau_source="expiry_at")
    assert sp.position_id.tolist() == ["P"]
    assert_close(np.array([sp.n_held[0], sp.n_closed[0], sp.n_opened[0], sp.n_expired[0]]),
                 np.array([held, closed, opened, 0.0]), rtol=1e-15, atol=1e-15)
    assert not sp.expiring[0]


def test_worked_check_partial_close():
    """Sell 4 of a long 10 at P: n_c = 4, closed_trade = 4M(P - V0), intraperiod_trading = 0."""
    P = 6.25
    b0, b1 = _z_book(B.T_THU, [("P", "Z-C-100", 10.0)]), _z_book(B.T_FRI, [("P", "Z-C-100", 6.0)])
    trades = (_tr("P", -4.0, P, 5.0, fees=2.5),)
    res = attribute(b0, SNAP0, SNAP1, config=MARKS, book1=b1, trades=trades)
    assert_close(_event(res, "P", "closed_trade"), 4.0 * 100.0 * (P - V0_C), rtol=1e-14)
    assert _event(res, "P", "intraperiod_trading") == 0.0
    assert _event(res, "P", "new_trade") == 0.0
    assert_close(_event(res, "P", "fees"), -2.5, rtol=1e-15)
    assert_identity(res, b0, b1, trades)


def test_worked_check_round_trip_while_held():
    """Long 10 -> 10 with buy 5 @ Pa and sell 5 @ Pb: intraperiod_trading = 5M(Pb - Pa)."""
    Pa, Pb = 6.0, 6.4
    b0, b1 = _z_book(B.T_THU, [("P", "Z-C-100", 10.0)]), _z_book(B.T_FRI, [("P", "Z-C-100", 10.0)])
    trades = (_tr("P", 5.0, Pa, 2.0), _tr("P", -5.0, Pb, 7.0))
    res = attribute(b0, SNAP0, SNAP1, config=MARKS, book1=b1, trades=trades)
    assert_close(_event(res, "P", "intraperiod_trading"), 5.0 * 100.0 * (Pb - Pa), rtol=1e-13)
    assert _event(res, "P", "closed_trade") == 0.0 and _event(res, "P", "new_trade") == 0.0
    assert_identity(res, b0, b1, trades)


def test_worked_check_open_from_flat():
    """n0 = 0 -> n1 = 5, buy 5 @ P: new_trade = 5M(V1 - P); closed and intraperiod exactly 0.0."""
    P = 5.9
    b0 = _z_book(B.T_THU, [("SH", "Z-SH", 50.0)])
    b1 = _z_book(B.T_FRI, [("SH", "Z-SH", 50.0), ("P", "Z-C-100", 5.0)])
    trades = (_tr("P", 5.0, P, 4.0),)
    res = attribute(b0, SNAP0, SNAP1, config=MARKS, book1=b1, trades=trades)
    assert_close(_event(res, "P", "new_trade"), 5.0 * 100.0 * (V1_C - P), rtol=1e-14)
    assert _event(res, "P", "closed_trade") == 0.0
    assert _event(res, "P", "intraperiod_trading") == 0.0
    assert res.select(position_id="P", role="actual").n_rows == 0      # not held over the period
    assert_identity(res, b0, b1, trades)


def test_worked_check_flat_to_flat_round_trip():
    """Flat -> flat (buy 3 @ Pa, sell 3 @ Pb): intraperiod = 3M(Pb - Pa); closed = new = 0.0."""
    Pa, Pb = 6.1, 5.7
    b0 = _z_book(B.T_THU, [("P", "Z-C-100", 0.0), ("SH", "Z-SH", 10.0)])
    b1 = _z_book(B.T_FRI, [("P", "Z-C-100", 0.0), ("SH", "Z-SH", 10.0)])
    trades = (_tr("P", 3.0, Pa, 1.0, fees=1.0), _tr("P", -3.0, Pb, 9.0, fees=1.0))
    res = attribute(b0, SNAP0, SNAP1, config=MARKS, book1=b1, trades=trades)
    assert_close(_event(res, "P", "intraperiod_trading"), 3.0 * 100.0 * (Pb - Pa), rtol=1e-13)
    assert _event(res, "P", "closed_trade") == 0.0 and _event(res, "P", "new_trade") == 0.0
    assert_close(_event(res, "P", "fees"), -2.0, rtol=1e-15)
    assert_identity(res, b0, b1, trades)


def test_event_values_never_evaluate_an_empty_vwap():
    """A term n·M·P with n = 0 is exactly 0.0 even when V or P would be NaN (contract §9.4, F6)."""
    b0, b1 = _z_book(B.T_THU, [("P", "Z-C-100", 0.0)]), _z_book(B.T_FRI, [("P", "Z-C-100", 4.0)])
    sp = EV.split_positions(b0, b1, (_tr("P", 4.0, 5.0, 1.0),), t0=T0, t1=T1, tau_source="expiry_at")
    with np.errstate(all="raise"):
        vals = EV.event_values(sp, V0=np.array([np.nan]), V1=np.array([7.0]),
                               settle=np.array([np.nan]))
    assert vals["closed_trade"].tolist() == [0.0]
    assert vals["expiry"].tolist() == [0.0]
    assert_close(vals["new_trade"][0], 4.0 * 100.0 * (7.0 - 5.0), rtol=1e-15)
    assert vals["intraperiod_trading"].tolist() == [0.0]


# --------------------------------------------------------------------------------------------- #
# the §9.4 identity, long and short
# --------------------------------------------------------------------------------------------- #
def _scenario(name: str, sign: float):
    """(book0, book1, trades) for one §9.7 identity case; ``sign`` = +1 long, -1 short."""
    s = sign
    P1, P2, P3 = 6.05, 6.45, 5.8
    eq = ("SH", "Z-SH", 40.0)
    if name == "open_from_flat":
        return ([eq], [eq, ("P", "Z-C-100", 5 * s)], [_tr("P", 5 * s, P1, 2, fees=0.7)])
    if name == "full_close":
        return ([eq, ("P", "Z-C-100", 7 * s)], [eq], [_tr("P", -7 * s, P2, 3, fees=1.1)])
    if name == "partial_reduce":
        return ([eq, ("P", "Z-C-100", 8 * s)], [eq, ("P", "Z-C-100", 3 * s)],
                [_tr("P", -2 * s, P1, 1), _tr("P", -3 * s, P2, 4, fees=0.5)])
    if name == "add":
        return ([eq, ("P", "Z-C-100", 4 * s)], [eq, ("P", "Z-C-100", 9 * s)],
                [_tr("P", 2 * s, P1, 1), _tr("P", 3 * s, P3, 6, fees=0.3)])
    if name == "flip":
        return ([eq, ("P", "Z-C-100", 6 * s)], [eq, ("P", "Z-C-100", -4 * s)],
                [_tr("P", -8 * s, P1, 2), _tr("P", -2 * s, P2, 5, fees=0.9)])
    if name == "round_trip":
        return ([eq, ("P", "Z-C-100", 0.0)], [eq, ("P", "Z-C-100", 0.0)],
                [_tr("P", 3 * s, P1, 2, fees=0.2), _tr("P", -3 * s, P3, 8, fees=0.2)])
    if name == "expiring_partly_closed":
        # expires exactly at t1 (Fri 21:00Z); 2 of 5 closed intraday before the expiry instant
        return ([eq, ("P", "Z-C-102-EXP", 5 * s)], [eq],
                [_tr("P", -2 * s, 0.9, 10, iid="Z-C-102-EXP", fees=0.4)])
    raise AssertionError(name)


CASES = ("open_from_flat", "full_close", "partial_reduce", "add", "flip", "round_trip",
         "expiring_partly_closed")


@pytest.mark.parametrize("sign", [1.0, -1.0], ids=["long", "short"])
@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("config", [MARKS, MARKS_STEP], ids=["taylor", "stepwise"])
def test_nav_identity_holds_for_every_event_shape(name, sign, config):
    r0, r1, trades = _scenario(name, sign)
    b0, b1 = _z_book(B.T_THU, r0), _z_book(B.T_FRI, r1)
    res = attribute(b0, SNAP0, SNAP1, config=config, book1=b1, trades=tuple(trades))
    assert_identity(res, b0, b1, trades)
    ev = res.select(position_id="P", role="event")
    assert ev.n_rows >= 4
    if name == "expiring_partly_closed":
        assert_close(_event(res, "P", "expiry"),
                     3 * sign * 100.0 * (_payoff("call", 102.0, Z_ST1["S"])
                                         - SNAP0.option_mark["Z-C-102-EXP"]), rtol=1e-13)
        assert_close(_event(res, "P", "closed_trade"),
                     2 * sign * 100.0 * (0.9 - SNAP0.option_mark["Z-C-102-EXP"]), rtol=1e-13)
        assert res.select(position_id="P").has_flag("expired_in_period").all()


def test_events_case_identity_labels_and_roll_link():
    """The shared events case: open, close, linked roll, expiry at t1, held option and shares."""
    case = B.events_case()
    res = attribute(case.book0, case.snap0, case.snap1, config=MARKS, book1=case.book1,
                    trades=case.trades)
    assert_identity(res, case.book0, case.book1, case.trades, case.snap0, case.snap1)
    ev = res.select(role="event")
    assert set(ev.component.tolist()) == {"closed_trade", "new_trade", "intraperiod_trading", "fees",
                                          "expiry"}
    assert set(ev.measure.tolist()) == {"traded"}
    # the roll: a closed_trade and a new_trade row sharing the TradeRow link id
    old = res.select(position_id="EV-ROLL-OLD", component="closed_trade")
    new = res.select(position_id="EV-ROLL-NEW", component="new_trade")
    assert old.link_id.tolist() == ["ROLL-1"] and new.link_id.tolist() == ["ROLL-1"]
    assert set(res.select(role=("explain", "residual", "actual", "cash", "info")).link_id.tolist()) == {""}
    # held positions only in the explain blocks; the expiry at t1 settles at S1
    held = set(res.select(role="actual").position_id.tolist())
    assert held == {"EV-HELD", "EV-SH"}
    exp = res.select(position_id="EV-EXP", component="expiry")
    S1 = case.snap1.spot["E"]
    assert_close(exp.value[0], 2 * 100.0 * (max(S1 - 98.0, 0.0) - case.snap0.option_mark["E-C-98-EXP"]),
                 rtol=1e-13)
    assert exp.has_flag("expired_in_period").all() and not exp.has_flag("missing_settlement").any()
    assert res.diagnostics["expiry"]["EV-EXP"]["settle_source"] == "S1"


def test_events_case_identity_under_model_actual():
    """With actual_source="model" the identity uses model V0 / V1 throughout (diagnostics)."""
    case = B.events_case()
    res = attribute(case.book0, case.snap0, case.snap1, book1=case.book1, trades=case.trades)
    d = res.diagnostics["nav_identity"]
    assert abs(d["delta_nav"] - d["rows_total"]) <= 1e-12 * d["scale"]
    assert abs(rows_total(res) - d["delta_nav"]) <= 1e-12 * d["scale"]
    # marks and model agree on these oracle-marked contracts to the BS closed form
    ref, scale = nav_reference(case.book0, case.book1, case.trades, case.snap0, case.snap1)
    assert abs(d["delta_nav"] - ref) <= 1e-9 * scale
    labels = set(res.select(role="event", component=("closed_trade", "new_trade", "expiry")).measure.tolist())
    assert labels == {"Q"}
    assert set(res.select(role="event", component=("fees", "intraperiod_trading")).measure.tolist()) \
        == {"traded"}


# --------------------------------------------------------------------------------------------- #
# reconciliation failures
# --------------------------------------------------------------------------------------------- #
def test_unreconciled_trades_raise_naming_the_position():
    b0, b1 = _z_book(B.T_THU, [("P", "Z-C-100", 10.0)]), _z_book(B.T_FRI, [("P", "Z-C-100", 6.0)])
    with pytest.raises(ValueError, match=r"trades do not reconcile book0 → book1 for 'P'"):
        EV.split_positions(b0, b1, (_tr("P", -3.0, 5.0, 1.0),), t0=T0, t1=T1, tau_source="expiry_at")
    with pytest.raises(ValueError, match=r"trades do not reconcile book0 → book1 for 'P'"):
        EV.split_positions(b0, b1, (), t0=T0, t1=T1, tau_source="expiry_at")


@pytest.mark.parametrize("when, ok", [(0.0, False), (1e-3, True), (24.0, True), (24.0 + 1e-3, False),
                                      (-1.0, False)])
def test_trades_must_lie_in_the_half_open_period(when, ok):
    b0, b1 = _z_book(B.T_THU, [("P", "Z-C-100", 10.0)]), _z_book(B.T_FRI, [("P", "Z-C-100", 9.0)])
    tr = (TradeRow("P", -1.0, 5.0, time=T0 + np.timedelta64(int(when * 3.6e9), "us"),
                   instrument_id="Z-C-100"),)
    if ok:
        EV.split_positions(b0, b1, tr, t0=T0, t1=T1, tau_source="expiry_at")
    else:
        with pytest.raises(ValueError, match=r"outside the period \(t0, t1\]"):
            EV.split_positions(b0, b1, tr, t0=T0, t1=T1, tau_source="expiry_at")


def test_trade_for_unknown_position_or_wrong_instrument_raises():
    b0, b1 = _z_book(B.T_THU, [("P", "Z-C-100", 10.0)]), _z_book(B.T_FRI, [("P", "Z-C-100", 10.0)])
    with pytest.raises(ValueError, match=r"'GHOST'.*neither book0 nor book1"):
        EV.split_positions(b0, b1, (_tr("GHOST", 1.0, 5.0, 1.0),), t0=T0, t1=T1, tau_source="expiry_at")
    with pytest.raises(ValueError, match=r"instrument_id 'Z-P-95'.*'Z-C-100'"):
        EV.split_positions(b0, b1, (_tr("P", 1.0, 5.0, 1.0, iid="Z-P-95"), _tr("P", -1.0, 5.0, 2.0)),
                           t0=T0, t1=T1, tau_source="expiry_at")
    with pytest.raises(ValueError, match=r"trades\[0\] must be a dlab.data.TradeRow"):
        EV.split_positions(b0, b1, ({"position_id": "P"},), t0=T0, t1=T1, tau_source="expiry_at")


@pytest.mark.parametrize("trades, n1, match", [
    ([("P", 1.0, 0.5, 2)], 0.0, r"opening or sign-flipping"),                     # opening trade
    ([("P", -6.0, 0.5, 2)], 0.0, r"opening or sign-flipping"),                    # flips the sign
    ([("P", -1.0, 0.5, 23)], 0.0, r"after its expiry instant"),                    # mid-period expiry
    ([], 3.0, r"expired in the period but book1 holds"),                          # nonzero book1 qty
])
def test_expiring_position_trade_rules(trades, n1, match):
    b0 = _z_book(B.T_THU, [("P", "Z-P-104-EXP", 5.0), ("SH", "Z-SH", 1.0)])
    rows1 = [("SH", "Z-SH", 1.0)] + ([("P", "Z-P-104-EXP", n1)] if n1 else [])
    b1 = _z_book(B.T_FRI, rows1)
    trs = tuple(_tr(p, q, px, h, iid="Z-P-104-EXP") for p, q, px, h in trades)
    with pytest.raises(ValueError, match=match):
        EV.split_positions(b0, b1, trs, t0=T0, t1=T1, tau_source="expiry_at")


def test_expiring_position_trades_under_roll_raise():
    """tau_source="roll" has no expiry instant to check the trade times against."""
    b0 = _z_book(B.T_THU, [("P", "Z-C-102-EXP", 5.0), ("SH", "Z-SH", 1.0)])
    b1 = _z_book(B.T_FRI, [("SH", "Z-SH", 1.0)])
    with pytest.raises(ValueError, match=r"tau_source='roll'"):
        EV.split_positions(b0, b1, (_tr("P", -1.0, 0.5, 2, iid="Z-C-102-EXP"),), t0=T0, t1=T1,
                           tau_source="roll")
    sp = EV.split_positions(b0, b1, (), t0=T0, t1=T1, tau_source="roll")
    i = sp.position_id.tolist().index("P")
    assert sp.expiring[i] and sp.expires_at_t1[i]
    assert_close(sp.n_expired[i], 5.0, rtol=1e-15)


def test_book0_option_expired_at_t0_raises():
    at = T0
    b0 = Book.from_arrays(position_id=["P"], instrument_id=["Z-X"], underlying_id="Z", quantity=1.0,
                          as_of=T0, right="call", strike=100.0, expiry=0.0, expiry_at=at)
    with pytest.raises(ValueError, match=r"tau0 <= 0.*'P'"):
        EV.split_positions(b0, None, (), t0=T0, t1=T1, tau_source="expiry_at")


# --------------------------------------------------------------------------------------------- #
# contract identity (C1)
# --------------------------------------------------------------------------------------------- #
def _one(as_of, *, K=100.0, mult=100.0, at=Z_EXP, expiry="tau", right="call", iid="Z-C-100",
         und="Z", style="european"):
    t = to_utc_instant(as_of, "as_of")
    exp = B.tau_between(t, at) if expiry == "tau" else expiry
    return Book.from_arrays(position_id=["P"], instrument_id=[iid], underlying_id=und, quantity=2.0,
                            as_of=t, right=right, strike=K, expiry=exp, expiry_at=at, multiplier=mult,
                            style=style)


@pytest.mark.parametrize("e0, e1", [("tau", "tau"), (np.nan, np.nan), ("tau", np.nan)])
def test_contract_identity_expiry_at_reconciles(e0, e1):
    EV.check_contract_identity(_one(B.T_THU, expiry=e0), _one(B.T_FRI, expiry=e1), dt=DT,
                               tau_source="expiry_at")


@pytest.mark.parametrize("change, field", [
    (dict(at=Z_EXP + np.timedelta64(1, "s")), "expiry_at"), (dict(K=101.0), "strike"),
    (dict(mult=10.0), "multiplier"), (dict(right="put"), "right"), (dict(iid="Z-OTHER"), "instrument_id"),
    (dict(und="Y"), "underlying_id"), (dict(style="american"), "style"),
])
def test_contract_identity_mismatch_raises_naming_the_field(change, field):
    with pytest.raises(ValueError, match=rf"'P'.*{field}"):
        EV.check_contract_identity(_one(B.T_THU), _one(B.T_FRI, **change), dt=DT, tau_source="expiry_at")


def test_contract_identity_under_roll():
    e0 = 0.5
    EV.check_contract_identity(_one(B.T_THU, expiry=e0), _one(B.T_FRI, expiry=e0 - DT), dt=DT,
                               tau_source="roll")
    with pytest.raises(ValueError, match=r"'P'.*expiry"):
        EV.check_contract_identity(_one(B.T_THU, expiry=e0), _one(B.T_FRI, expiry=e0), dt=DT,
                                   tau_source="roll")
    with pytest.raises(ValueError, match=r"'P'.*expiry"):
        EV.check_contract_identity(_one(B.T_THU, expiry=e0), _one(B.T_FRI, expiry=np.nan), dt=DT,
                                   tau_source="roll")


def test_contract_identity_through_attribute():
    b0 = _one(B.T_THU)
    b1 = _one(B.T_FRI, K=105.0)
    with pytest.raises(ValueError, match=r"'P'.*strike"):
        attribute(b0, SNAP0, SNAP1, book1=b1)


# --------------------------------------------------------------------------------------------- #
# roll_book (book1=None) and settlement prices
# --------------------------------------------------------------------------------------------- #
def test_roll_book_drops_expiries_and_rolls_tau():
    b0 = _z_book(B.T_THU, [("A", "Z-C-100", 2.0), ("E", "Z-C-102-EXP", 1.0), ("SH", "Z-SH", 5.0)])
    for ts in ("expiry_at", "roll"):
        b1 = EV.roll_book(b0, T1, dt=DT, tau_source=ts)
        assert b1.position_id.tolist() == ["A", "SH"]
        assert (b1.as_of == T1).all()
        assert_close(b1.expiry[0], b0.expiry[0] - DT, rtol=0.0, atol=1e-12)
        EV.check_contract_identity(b0.select([0, 2]), b1, dt=DT, tau_source=ts)
    only = _z_book(B.T_THU, [("E", "Z-C-102-EXP", 1.0)])
    assert EV.roll_book(only, T1, dt=DT, tau_source="expiry_at") is None


def test_settlement_prices_route():
    b0 = _z_book(B.T_THU, [("A", "Z-C-102-EXP", 1.0), ("B", "Z-P-104-EXP", 1.0), ("C", "Z-C-100", 1.0)])
    b1 = _z_book(B.T_FRI, [("C", "Z-C-100", 1.0)])
    sp = EV.split_positions(b0, b1, (), t0=T0, t1=T1, tau_source="expiry_at")
    S, src = EV.settlement_prices(sp, SNAP1, {"Z": 103.0})
    assert_close(S[:2], np.array([SNAP1.spot["Z"], 103.0]), rtol=1e-15)
    assert math.isnan(S[2])
    assert src.tolist() == ["S1", "settlement", ""]
    S, src = EV.settlement_prices(sp, SNAP1, None)
    assert S[0] == SNAP1.spot["Z"] and math.isnan(S[1]) and src[1] == "missing"


def test_settlement_prices_nan_s1_raises_like_an_absent_spot():
    """An option expiring at t1 settles at S1, "which must exist": a stored NaN S1 raises naming
    the underlying and the position (as an absent S1 does), never S_settle NaN with source "S1"
    (review R4-1). A NaN ``settlement`` entry before t1 stays the documented "missing" route."""
    b0 = _z_book(B.T_THU, [("A", "Z-C-102-EXP", 1.0), ("B", "Z-P-104-EXP", 1.0), ("C", "Z-C-100", 1.0)])
    b1 = _z_book(B.T_FRI, [("C", "Z-C-100", 1.0)])
    sp = EV.split_positions(b0, b1, (), t0=T0, t1=T1, tau_source="expiry_at")
    s1 = MarketSnapshot(T1, {"Z": math.nan}, Z_ST1["r"], div_yield={"Z": Z_ST1["q"]})
    with pytest.raises(ValueError, match=r"spot at t1 is NaN.*'Z'.*'A'"):
        EV.settlement_prices(sp, s1, {"Z": 103.0})
    absent = MarketSnapshot(T1, {"Y": 1.0}, Z_ST1["r"], div_yield={"Y": 0.0})
    with pytest.raises(ValueError, match=r"'Z'"):
        EV.settlement_prices(sp, absent, {"Z": 103.0})
    S, src = EV.settlement_prices(sp, SNAP1, {"Z": math.nan})
    assert S[0] == SNAP1.spot["Z"] and math.isnan(S[1]) and src.tolist() == ["S1", "missing", ""]


def test_nan_cash_balance_raises_naming_the_fund():
    """A NaN fund_cash entry is not a balance: it raises like an absent entry (review R4-1),
    instead of a NaN financing row with no flag. fund_cash=None stays the flagged 0.0 route."""
    with pytest.raises(ValueError, match=r"fund_cash\['F-Z'\] is NaN"):
        EV.financing({"F-Z": math.nan}, ["F-Z"], rate=0.03, dt=DT)
    with pytest.raises(ValueError, match=r"fund_cash\['F-Z'\] is NaN"):
        attribute(_z_book(B.T_THU, [("P", "Z-C-100", 1.0)]), SNAP0, SNAP1, fund_cash={"F-Z": math.nan})
    vals, supplied = EV.financing(None, ["F-Z"], rate=0.03, dt=DT)
    assert vals.tolist() == [0.0] and supplied is False


def test_nan_dividend_raises_naming_the_position():
    """A NaN dividends entry is not an amount (an absent key means no dividend; dividends=None
    flags dividends_not_supplied): it raises naming the position (review R4-1)."""
    b0 = _z_book(B.T_THU, [("P", "Z-C-100", 1.0), ("SH", "Z-SH", 10.0)])
    with pytest.raises(ValueError, match=r"dividends\['SH'\] is NaN"):
        attribute(b0, SNAP0, SNAP1, config=MARKS, dividends={"SH": math.nan})


def test_option_payoff():
    S = np.array([90.0, 100.0, 110.0, np.nan])
    assert_close(EV.option_payoff(np.array(["call"] * 4), 100.0, S)[:3], np.array([0.0, 0.0, 10.0]), atol=1e-15)
    assert_close(EV.option_payoff(np.array(["put"] * 4), 100.0, S)[:3], np.array([10.0, 0.0, 0.0]), atol=1e-15)
    assert math.isnan(EV.option_payoff(np.array(["put"] * 4), 100.0, S)[3])


# --------------------------------------------------------------------------------------------- #
# cash lines
# --------------------------------------------------------------------------------------------- #
def test_financing_not_supplied_is_zero_and_flagged():
    b0 = _z_book(B.T_THU, [("P", "Z-C-100", 1.0), ("SH", "Z-SH", 10.0)])
    res = attribute(b0, SNAP0, SNAP1)
    fin = res.select(component="financing")
    assert fin.n_rows == 1 and fin.value.tolist() == [0.0]
    assert fin.has_flag("financing_not_supplied").all()
    assert fin.position_id.tolist() == ["<cash>"] and fin.structure_id.tolist() == ["<unstructured>"]
    assert fin.fund_id.tolist() == ["F-Z"] and fin.measure.tolist() == ["traded"]


def test_financing_with_cash_balance():
    b0 = _z_book(B.T_THU, [("P", "Z-C-100", 1.0)])
    res = attribute(b0, SNAP0, SNAP1, fund_cash={"F-Z": 1.0e6})
    fin = res.select(component="financing")
    assert_close(fin.value[0], 1.0e6 * math.expm1(Z_ST0["r"] * DT), rtol=1e-14)
    assert not fin.has_flag("financing_not_supplied").any()
    with pytest.raises(ValueError, match=r"fund_cash.*'F-Z'"):
        attribute(_z_book(B.T_THU, [("P", "Z-C-100", 1.0)], fund="F-Z"), SNAP0, SNAP1,
                  fund_cash={"F-OTHER": 1.0})


def test_dividends_rows_and_not_supplied_flag():
    b0 = _z_book(B.T_THU, [("P", "Z-C-100", 1.0), ("SH", "Z-SH", 10.0)])
    res = attribute(b0, SNAP0, SNAP1, config=MARKS)
    act = res.select(role="actual")
    eq = act.position_id == "SH"
    assert act.has_flag("dividends_not_supplied")[eq].all()
    assert not act.has_flag("dividends_not_supplied")[~eq].any()
    assert res.select(component="dividend").n_rows == 0
    res = attribute(b0, SNAP0, SNAP1, config=MARKS, dividends={"SH": 2.5})
    div = res.select(component="dividend")
    assert div.position_id.tolist() == ["SH"]
    assert_close(div.value, np.array([2.5]), rtol=1e-15)
    assert div.measure.tolist() == ["traded"] and div.role.tolist() == ["cash"]
    assert not res.has_flag("dividends_not_supplied").any()
    b1 = _z_book(B.T_FRI, [("P", "Z-C-100", 1.0), ("SH", "Z-SH", 10.0)])
    assert_identity(res, b0, b1, (), dividends={"SH": 2.5})
    with pytest.raises(ValueError, match=r"dividends.*'P'.*option"):
        attribute(b0, SNAP0, SNAP1, dividends={"P": 1.0})
    with pytest.raises(ValueError, match=r"dividends.*'NOPE'"):
        attribute(b0, SNAP0, SNAP1, dividends={"NOPE": 1.0})


# --------------------------------------------------------------------------------------------- #
# event valuations under non-BS engines (report._date_values; review R4-3)
# --------------------------------------------------------------------------------------------- #
def _crr_ref(S, K, T, r, q, sigma, steps, right) -> float:
    """Textbook CRR American lattice (Hull ch. 13): u = e^{σ√dt}, d = 1/u, early exercise."""
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    p = (math.exp((r - q) * dt) - 1.0 / u) / (u - 1.0 / u)
    disc = math.exp(-r * dt)
    sgn = 1.0 if right == "call" else -1.0
    V = np.maximum(sgn * (S * u ** (2 * np.arange(steps + 1) - steps) - K), 0.0)
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        V = np.maximum(V, sgn * (S * u ** (2 * np.arange(i + 1) - i) - K))
    return float(V[0])


def _merton_ref(S, K, T, r, q, right, *, sigma, lam, mu_j, delta) -> float:
    """Merton (1976) series: Σ_n Poisson(n; λmT)·BS(S, K, T, r_n, σ_n, q), m = e^{μ_j + δ²/2},
    σ_n² = σ² + nδ²/T, r_n = r - λ(m - 1) + n·ln(m)/T (oracle BS)."""
    m = math.exp(mu_j + 0.5 * delta * delta)
    return math.fsum(float(stats.poisson.pmf(n, lam * m * T))
                     * float(orc.price(S, K, T, r - lam * (m - 1.0) + n * math.log(m) / T,
                                       math.sqrt(sigma * sigma + n * delta * delta / T), q, right))
                     for n in range(80))


def _heston_ref(S, K, T, r, q, right, *, kappa, theta, xi, rho, v0) -> float:
    """Gil-Pelaez P1 / P2 with the Albrecher 'little trap' CF of ln(S_T / F) (scipy quad)."""
    k = math.log(S * math.exp((r - q) * T) / K)

    def phi(z):
        beta = kappa - rho * xi * 1j * z
        d = cmath.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
        g = (beta - d) / (beta + d)
        e = cmath.exp(-d * T)
        C = kappa * theta / xi**2 * ((beta - d) * T - 2.0 * cmath.log((1.0 - g * e) / (1.0 - g)))
        return cmath.exp(C + (beta - d) / xi**2 * (1.0 - e) / (1.0 - g * e) * v0)

    def prob(shift):
        val = integrate.quad(lambda u: (cmath.exp(1j * u * k) * phi(u - shift)).imag / u, 0.0, np.inf,
                             limit=1000, epsabs=1e-13, epsrel=1e-12)[0]
        return 0.5 + val / math.pi

    call = S * math.exp(-q * T) * prob(1j) - K * math.exp(-r * T) * prob(0.0)
    return call if right == "call" else call - S * math.exp(-q * T) + K * math.exp(-r * T)


N_EXP = B.instant_after(B.T_THU, 0.5)
N_ST0 = {"S": 100.0, "sigma": 0.2, "r": 0.03, "q": 0.01}
N_ST1 = {"S": 101.3, "sigma": 0.207, "r": 0.031, "q": 0.011}
#: instrument -> (right, K, expiry_at, style, n0, n1, trade (qty, price, hours) or None)
N_CONTRACTS = {
    "N-AM": ("put", 100.0, N_EXP, "american", -4.0, 0.0, (4.0, 5.5, 3.0)),     # closed (short)
    "N-MER": ("call", 100.0, N_EXP, "european", 3.0, 0.0, (-3.0, 6.0, 4.0)),   # closed
    "N-HES": ("put", 100.0, N_EXP, "european", 0.0, 5.0, (5.0, 5.2, 5.0)),     # opened
    "N-AMX": ("put", 102.0, T1, "american", 2.0, 0.0, None),                    # expires at t1
    "N-MCA": ("call", 100.0, N_EXP, "european", 2.0, 0.0, (-2.0, 6.5, 6.0)),   # closed, MC
    "N-MCB": ("call", 105.0, N_EXP, "european", 0.0, 3.0, (3.0, 4.0, 7.0)),    # opened, MC
}
N_STEPS, N_PATHS = 301, 20_000
#: model-parameter rows get a snapshot IV far from their model vol: it must never be read (L4a)
N_IV_OVERRIDE = {"N-MER": 0.35, "N-HES": 0.35}


def _n_snapshot(t, st) -> MarketSnapshot:
    iv, mk = {}, {}
    for iid, (right, K, at, *_rest) in N_CONTRACTS.items():
        tau = B.tau_between(t, at)
        if tau <= 0.0:
            continue
        iv[iid] = N_IV_OVERRIDE.get(iid, st["sigma"])
        mk[iid] = float(orc.price(st["S"], K, tau, st["r"], st["sigma"], st["q"], right))
    return MarketSnapshot(t, {"N": st["S"]}, st["r"], div_yield={"N": st["q"]}, implied_vol=iv,
                          option_mark=mk, source="test_events: N (non-BS engines)")


def _n_book(t, which: int) -> Book:
    rows = [(iid, c) for iid, c in N_CONTRACTS.items() if c[4 + which] != 0.0]
    taus = [B.tau_between(t, c[2]) for _, c in rows]
    return Book.from_arrays(position_id=[i for i, _ in rows], instrument_id=[i for i, _ in rows],
                            underlying_id="N", quantity=[c[4 + which] for _, c in rows], as_of=t,
                            right=[c[0] for _, c in rows], strike=[c[1] for _, c in rows],
                            expiry=[x if x >= 0.0 else np.nan for x in taus],
                            expiry_at=[c[2] for _, c in rows], style=[c[3] for _, c in rows],
                            fund_id="F-N")


N_POLICY = PricingPolicy(american=PricerSpec("binomial", {"steps": N_STEPS}),
                         by_instrument={"N-MER": B.merton_spec(), "N-HES": B.heston_spec(),
                                        "N-MCA": PricerSpec("monte_carlo", {"n_paths": N_PATHS}),
                                        "N-MCB": PricerSpec("monte_carlo", {"n_paths": N_PATHS})})


@pytest.fixture(scope="module")
def engine_events():
    trades = tuple(TradeRow(iid, c[6][0], c[6][1], time=_hours(c[6][2]), instrument_id=iid)
                   for iid, c in N_CONTRACTS.items() if c[6] is not None)
    s0, s1 = _n_snapshot(T0, N_ST0), _n_snapshot(T1, N_ST1)
    res = attribute(_n_book(T0, 0), s0, s1, policy=N_POLICY, book1=_n_book(T1, 1), trades=trades)
    return res, s0, s1


def _n_value(iid: str, date: str) -> float:
    """Independent per-unit model value of an N contract at t0 / t1 (references above)."""
    right, K, at = N_CONTRACTS[iid][:3]
    t, st = (T0, N_ST0) if date == "t0" else (T1, N_ST1)
    tau = B.tau_between(t, at)
    args = (st["S"], K, tau, st["r"], st["q"], right)
    if iid in ("N-AM", "N-AMX"):
        return _crr_ref(*args[:5], st["sigma"], N_STEPS, right)
    if iid == "N-MER":
        return _merton_ref(*args, **B.MERTON_PARAMS)
    if iid == "N-HES":
        return _heston_ref(*args, **B.HESTON_PARAMS)
    return float(orc.price(st["S"], K, tau, st["r"], st["sigma"], st["q"], right))


@pytest.mark.parametrize("iid, comp, measure, model_id, flags", [
    ("N-AM", "closed_trade", "Q", "binomial:crr", ()),
    ("N-MER", "closed_trade", "Q-model:merton", "merton", ("model_state_frozen",)),
    ("N-HES", "new_trade", "Q-model:heston", "heston", ("model_state_frozen",)),
    ("N-AMX", "expiry", "Q", "binomial:crr", ("expired_in_period", "short_dated")),
])
def test_event_values_under_non_bs_engines(engine_events, iid, comp, measure, model_id, flags):
    """closed n_c·M·(P_c - V0), new n_o·M·(V1 - P_o), expiry n_exp·M·(payoff(S1) - V0) (§9.4)
    with V0 / V1 from the policy's engine at the date's state: CRR with the snapshot IV, Merton
    with its params sigma and Heston with its v0 (never the snapshot IV 0.35; L4a)."""
    res, s0, s1 = engine_events
    _, K, _, _, n0, n1, trade = N_CONTRACTS[iid]
    if comp == "closed_trade":
        ref = n0 * 100.0 * (trade[1] - _n_value(iid, "t0"))
    elif comp == "new_trade":
        ref = n1 * 100.0 * (_n_value(iid, "t1") - trade[1])
    else:
        ref = n0 * 100.0 * (max(K - N_ST1["S"], 0.0) - _n_value(iid, "t0"))
    sel = res.select(position_id=iid, component=comp)
    assert sel.n_rows == 1
    assert_close(sel.value[0], ref, rtol=1e-9)
    assert sel.measure.tolist() == [measure] and sel.model_id.tolist() == [model_id]
    assert set(sel.flag_names(0)) == set(flags)
    others = res.select(position_id=iid, role="event")
    for c in ("intraperiod_trading", "fees"):
        if others.select(component=c).n_rows:
            assert others.select(component=c).measure.tolist() == ["traded"]


def test_event_values_under_monte_carlo_carry_the_se(engine_events):
    """Closed (t0) and opened (t1) MC rows: the value implied by the bucket agrees with the BS
    oracle within Bonferroni bands of the reported SE; diagnostics["stderr"] holds (SE0, NaN)
    for the closed and (NaN, SE1) for the opened position; flag monte_carlo; label Q."""
    res, _, _ = engine_events
    se_a, se_b = res.diagnostics["stderr"]["N-MCA"], res.diagnostics["stderr"]["N-MCB"]
    assert 0.0 < se_a[0] < 0.2 and math.isnan(se_a[1])
    assert math.isnan(se_b[0]) and 0.0 < se_b[1] < 0.2
    closed = res.select(position_id="N-MCA", component="closed_trade")
    opened = res.select(position_id="N-MCB", component="new_trade")
    v0 = 6.5 - closed.value[0] / (2.0 * 100.0)                 # closed = n_c·M·(P_c - V0)
    v1 = 4.0 + opened.value[0] / (3.0 * 100.0)                 # new = n_o·M·(V1 - P_o)
    assert_mc_within([v0, v1], [se_a[0], se_b[1]], [_n_value("N-MCA", "t0"), _n_value("N-MCB", "t1")],
                     n_tests=2, label="MC event values vs BS oracle")
    for sel in (closed, opened):
        assert sel.measure.tolist() == ["Q"] and sel.model_id.tolist() == ["monte_carlo"]
        assert sel.has_flag("monte_carlo").all()
    assert {"N-MCA", "N-MCB"} <= set(res.diagnostics["position_seeds"])
    d = res.diagnostics["nav_identity"]
    assert abs(d["gap"]) <= 1e-12 * d["scale"]


def test_event_value_references_are_independent_of_dlab():
    """Sanity of the test's own references (no dlab engine involved): the American CRR premium
    over the oracle European put is positive and small; Merton with lam = 0 is the oracle BS;
    Heston reproduces the Fang & Oosterlee (2008, SIAM J. Sci. Comput. 31(2)) benchmark call
    5.785155450 (S = K = 100, T = 1, r = q = 0, kappa 1.5768, theta .0398, xi .5751, rho -.5711,
    v0 .0175) and, with rho = 0 and v0 = theta, tends to BS at sqrt(theta) as xi² (measured
    relative gap 1.19e-5 at xi = 1e-2, 1.19e-7 at 1e-3)."""
    bs = float(orc.price(100.0, 100.0, 0.5, 0.03, 0.2, 0.01, "put"))
    am = _crr_ref(100.0, 100.0, 0.5, 0.03, 0.01, 0.2, 2000, "put")
    assert 0.0 < am - bs < 0.2
    assert_close(_merton_ref(100.0, 95.0, 0.5, 0.03, 0.01, "call", sigma=0.2, lam=0.0, mu_j=-0.1, delta=0.15),
                 float(orc.price(100.0, 95.0, 0.5, 0.03, 0.2, 0.01, "call")), rtol=1e-13)
    assert_close(_heston_ref(100.0, 100.0, 1.0, 0.0, 0.0, "call", kappa=1.5768, theta=0.0398, xi=0.5751,
                             rho=-0.5711, v0=0.0175), 5.785155450, rtol=1e-8)
    assert_close(_heston_ref(100.0, 95.0, 0.5, 0.03, 0.01, "call", kappa=2.0, theta=0.04, xi=1e-3, rho=0.0,
                             v0=0.04),
                 float(orc.price(100.0, 95.0, 0.5, 0.03, 0.2, 0.01, "call")), rtol=5e-7)
