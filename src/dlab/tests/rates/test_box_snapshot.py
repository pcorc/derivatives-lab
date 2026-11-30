"""Leg-combined boxes from option-chain snapshots and the style guard (Phase 7 contract §8.2; BX1, BX2, BX3).

The round trip uses ``dlab.data.synthetic.bs_chain`` as noise-free input (its mids are BS prices, so the
box mid is D e^{-r tau} exactly); the tolerance is the contract's cancellation bound
atol 1e-13 + 8 eps max(leg) / (D tau). The BX-G8 evidence quoted in the module docstring is checked against
the oracle's stored lattice goldens (recomputed by ``infra/test_p7_oracle_rates.py``).

Sources: contract §0.3 BX1, BX2, BX3, BX4, BX5, §8.1 ``boxes_from_snapshot``, §8.2; ERRATA HP-10, HP-29.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.daycount import DAYS_PER_YEAR
from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import bs_chain
from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

EPS = np.finfo(float).eps
STRIKES = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
ASOF = "2026-11-20T21:00:00Z"


def _chain(taus, **kw):
    return bs_chain(100.0, 0.045, 0.015, 0.2, taus, STRIKES, asof=ASOF, **kw)


def _snapshot(rows, *, style="european", tau=0.25):
    """rows: (K, right, bid, ask) -> a one-expiry snapshot."""
    K, right, bid, ask = (list(x) for x in zip(*rows))
    return OptionChainSnapshot(ASOF, "SYN", 100.0, [tau] * len(K), K, right, bid, ask, r=0.04, q=0.0,
                               style=style)


@pytest.mark.replication
def test_round_trip_through_snapshot_tau():
    """Exact: bs_chain at tau in {30, 91, 365}/365 -> boxes_from_snapshot (no instants) -> box_rate_points
    recovers r at every expiry; tau is carried from the snapshot."""
    taus = np.array([30.0, 91.0, 365.0]) / DAYS_PER_YEAR
    snap = _chain(taus)
    quotes = bx.boxes_from_snapshot(snap)
    assert len(quotes) == 3 * 4 * 3                       # expiries x adjacent pairs x sides
    assert {q.source for q in quotes} == {"option_chain"}
    assert {q.assembly for q in quotes} == {"leg_combined"} and {q.firmness for q in quotes} == {"firm"}
    assert {q.tau_source for q in quotes} == {"snapshot_tau"}
    assert all(q.timestamp == snap.asof and q.premium_settlement == snap.asof for q in quotes)
    pts = bx.box_rate_points(quotes, asof=snap.asof, config=bx.BoxConfig(r_min=-1.0))
    assert len(pts) == 3
    for pt, t in zip(pts, taus):
        assert pt.tier == "firm" and pt.tau_source == "snapshot_tau"
        assert_close(pt.tau, t, rtol=1e-15)
        legs = O.box_legs(100.0, 80.0, 120.0, t, 0.045, 0.015, 0.2)
        tol = 1e-13 + 8 * EPS * max(legs["C1"], legs["C2"], legs["P1"], legs["P2"]) / (10.0 * t)
        assert_close(pt.rate_mid, 0.045, atol=tol, label=f"tau {t}")
        assert pt.rate_bid > 0.045 > pt.rate_ask
        assert "wide" in pt.qc_flags                      # leg-combined two-sided rates are wide (BX-G9)


def test_snapshot_tau_is_carried_not_rederived_from_microseconds():
    t = 0.1234567891234
    quotes = bx.boxes_from_snapshot(_chain([t]))
    assert all(q.snapshot_tau == t for q in quotes)       # the snapshot float itself
    (pt,) = bx.box_rate_points(quotes, asof=ASOF, config=bx.BoxConfig(r_min=-1.0))
    assert_close(pt.tau, t, rtol=1e-16, atol=1e-300)
    rederived = O.tau_between(quotes[0].premium_settlement, quotes[0].payoff_settlement)
    assert abs(rederived - t) <= 1.0 / (DAYS_PER_YEAR * 86_400_000_000)     # instants agree to 1 us


def test_cash_flow_instants_and_payoff_mapping():
    taus = np.array([30.0, 91.0]) / DAYS_PER_YEAR
    snap = _chain(taus)
    prem = "2026-11-23T21:00:00Z"
    pays = {taus[0]: "2026-12-18T14:30:00Z", taus[1]: "2027-02-19T14:30:00Z"}
    quotes = bx.boxes_from_snapshot(snap, premium_settlement=prem, payoff_settlement=pays)
    assert {q.tau_source for q in quotes} == {"cash_flow_instants"}
    assert all(q.snapshot_tau is None for q in quotes)
    pts = bx.box_rate_points(quotes, asof=ASOF, config=bx.BoxConfig(r_min=-1.0))
    want = [O.tau_between(O.instant(prem[:-1]), O.instant(p[:-1])) for p in pays.values()]
    assert_close([p.tau for p in pts], want, rtol=1e-15)
    assert all(p.tau_source == "cash_flow_instants" for p in pts)
    one = bx.boxes_from_snapshot(_chain(taus[:1]), premium_settlement=prem, payoff_settlement=pays[taus[0]])
    assert len(one) == 12
    with pytest.raises(ValueError, match="payoff_settlement"):
        bx.boxes_from_snapshot(snap, premium_settlement=prem, payoff_settlement=pays[taus[0]])
    with pytest.raises(ValueError, match="payoff_settlement"):
        bx.boxes_from_snapshot(snap, premium_settlement=prem, payoff_settlement={taus[0]: pays[taus[0]]})
    with pytest.raises(ValueError, match="payoff_settlement"):
        bx.boxes_from_snapshot(snap, premium_settlement=prem, payoff_settlement={0.5: pays[taus[0]]})


@pytest.mark.parametrize("given, missing", [("premium_settlement", "payoff_settlement"),
                                            ("payoff_settlement", "premium_settlement")])
def test_exactly_one_instant_raises_naming_the_other(given, missing):
    with pytest.raises(ValueError, match=missing):
        bx.boxes_from_snapshot(_chain([0.25]), **{given: "2026-11-23T21:00:00Z"})


def test_explicit_pairs_and_mapping():
    taus = np.array([30.0, 91.0]) / DAYS_PER_YEAR
    snap = _chain(taus)
    q1 = bx.boxes_from_snapshot(snap, pairs=[(80.0, 120.0)])
    assert len(q1) == 6 and {(q.k1, q.k2) for q in q1} == {(80.0, 120.0)}
    q2 = bx.boxes_from_snapshot(snap, pairs={taus[1]: [(90.0, 110.0), (80.0, 100.0)]})
    assert len(q2) == 6 and {q.snapshot_tau for q in q2} == {taus[1]}
    for bad in ([(120.0, 80.0)], "all", {0.7: [(80.0, 120.0)]}, [(80.0,)]):
        with pytest.raises(ValueError, match="pairs"):
            bx.boxes_from_snapshot(snap, pairs=bad)


def test_missing_and_crossed_rows_are_flagged_never_dropped():
    rows = [(90.0, "call", 12.0, 12.4), (90.0, "put", 1.3, 1.5), (100.0, "call", 5.0, 5.3),
            (100.0, "put", math.nan, 4.2),                       # NaN bid
            (110.0, "call", 1.6, 1.4), (110.0, "put", 9.6, 9.9),  # crossed call row
            (120.0, "call", 0.4, 0.5)]                            # 120 put row missing
    snap = _snapshot(rows)
    adj = bx.boxes_from_snapshot(snap)
    assert {(q.k1, q.k2) for q in adj} == {(90.0, 100.0), (100.0, 110.0)}   # 120 lacks a put: not adjacent
    by = {(q.k1, q.k2, q.side): q for q in adj}
    # pair 90/100: P2 = the 100 put, whose bid is NaN: bid side (C1b - C2a - P1a + P2b) and mid are NaN
    assert math.isnan(by[(90.0, 100.0, "bid")].package_price)
    assert "missing_leg" in by[(90.0, 100.0, "bid")].flags and "missing_leg" in by[(90.0, 100.0, "mid")].flags
    assert_close(by[(90.0, 100.0, "ask")].package_price, 12.4 - 5.0 - 1.3 + 4.2, rtol=1e-15)
    assert "missing_leg" not in by[(90.0, 100.0, "ask")].flags
    assert all("crossed" in by[(100.0, 110.0, s)].flags for s in ("bid", "ask", "mid"))
    explicit = bx.boxes_from_snapshot(snap, pairs=[(110.0, 120.0)])
    assert all(math.isnan(q.package_price) and {"missing_leg", "crossed"} <= set(q.flags) for q in explicit)
    pts = bx.box_rate_points(adj + explicit, asof=ASOF, config=bx.BoxConfig(r_min=-1.0))
    (pt,) = pts
    c = pt.diagnostics["flag_counts"]
    # missing: 90/100 bid + mid (P2b), 100/110 ask + mid (P1b of the same put row), 110/120 all three
    # crossed: the 110 call row is C2 of 100/110 and C1 of 110/120 (3 + 3)
    assert c["missing_leg"] == 7 and c["crossed"] == 6
    assert pt.diagnostics["n_quotes_at_settlement"] == 9
    assert pt.n_quotes == 1                                  # only the 90/100 ask survives
    assert_close(pt.rate_ask, O.box_rate(12.4 - 5.0 - 1.3 + 4.2, 10.0, 0.25), rtol=1e-12)


# ------------------------------------------------------------------------------------- style guard (BX1)
def test_american_snapshot_raises_naming_style_unless_allowed():
    rows = [(k, r, 1.0, 1.1) for k in (90.0, 100.0) for r in ("call", "put")]
    snap = _snapshot(rows, style="american")
    with pytest.raises(ValueError, match="style"):
        bx.boxes_from_snapshot(snap)
    quotes = bx.boxes_from_snapshot(snap, allow_american=True)
    assert quotes and all(q.style == "american" and "american_early_exercise" in q.flags for q in quotes)
    with pytest.raises(ValueError, match="style"):
        bx.box_rate_points(quotes, asof=ASOF)
    pts = bx.box_rate_points(quotes, asof=ASOF, config=bx.BoxConfig(allow_american=True, r_min=-10.0))
    assert all("american_early_exercise" in p.qc_flags for p in pts)


@pytest.mark.replication
def test_docstring_cites_the_bx_g8_lattice_evidence():
    """Derived (HP-10 clarification): the module docstring quotes the oracle CRR-4000 numbers."""
    g = O.GOLDENS["BX-G8"].values
    doc = bx.__doc__
    case0 = g[(100.0, 90.0, 110.0, 1.0, 0.05, 0.02, 0.2)]
    case3 = g[(100.0, 95.0, 105.0, 0.25, 0.05, 0.0, 0.2)]
    assert f"{case0['rate_bias'] * 1e4:.2f}".lstrip("-") in doc                  # 361.94 bp
    assert f"{case0['american']:.8f}" in doc and f"{case0['european']:.8f}" in doc
    assert f"{case3['american']:.8f}" in doc and case3["american"] > 10.0     # box above D at r > 0


def test_adapter_input_policy():
    with pytest.raises(ValueError, match="snapshot"):
        bx.boxes_from_snapshot({"K": [1.0]})
    with pytest.raises(ValueError, match="allow_american"):
        bx.boxes_from_snapshot(_chain([0.25]), allow_american="yes")
