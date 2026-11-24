"""Golden values for dlab.exposure.aggregation (Phase 3 contract §2 acceptance: Book A, Fund B,
infographic book).

The hard-coded constants are the contract's; each is re-derived in-test from the independent
closed form ``tests/_p3_oracle.py`` with ``math.fsum`` (never from dlab.greeks / dlab.models).
Tolerance rtol 1e-12 (fsum references). Display conventions: ConventionSet() defaults (per vol
point, per calendar day, per 1%, gamma_pnl_1pct), unit factors spelled out in the references.
"""
from __future__ import annotations

from math import fsum

import numpy as np
import pytest

from dlab.exposure.aggregation import aggregate, exposure
from dlab.greeks.units import ConventionSet
from dlab.tests import _p3_books as books
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

S_A, R_A, Q_A = 100.0, 0.05, 0.02
P1 = dict(N=1000.0, K=100.0, T=0.5, sigma=0.20, right="call")
P2 = dict(N=-500.0, K=95.0, T=0.5, sigma=0.22, right="put")
E_A = 300.0
P4 = dict(N=200.0, S=400.0, K=420.0, T=0.25, r=0.05, q=0.0, sigma=0.25, right="call")

RAW = {   # net, gross of N * raw Greek (contract §2, Book A)
    "delta": (1016.5342477936874, 1016.5342477936874),
    "gamma": (16.31466611271715, 38.67692271121163),
    "vega": (15196.553282792425, 39795.03554113636),
    "theta": (-4709.950779305196, 9044.513076940271),
    "rho": (33496.93440917525, 33496.93440917525),
    "vanna": (206.6887764728516, 344.1677485326734),
    "volga": (-8955.178636003653, 10673.665786751426),
}
DELTA_DOLLARS = [56448.49344925214, 15204.931330116591, 30000.0]


def _g(p, name, S=S_A, r=R_A, q=Q_A):
    return getattr(orc, name)(p.get("S", S), p["K"], p["T"], p.get("r", r), p["sigma"],
                              p.get("q", q), p["right"])


def test_book_a_constants_are_the_oracle():
    for f, (net, gross) in RAW.items():
        c = [P1["N"] * _g(P1, f), P2["N"] * _g(P2, f)]
        if f == "delta":
            c.append(E_A)
        assert_close(fsum(c), net, rtol=1e-12, label=f)
        assert_close(fsum(abs(x) for x in c), gross, rtol=1e-12, label=f)
    dd = [P1["N"] * _g(P1, "delta") * S_A, P2["N"] * _g(P2, "delta") * S_A, E_A * S_A]
    assert_close(dd, DELTA_DOLLARS, rtol=1e-12)


@pytest.fixture(scope="module")
def ex_a():
    return exposure(books.book_a(), books.snapshot_a())


def test_book_a_raw_net_and_gross(ex_a):
    t = ex_a.table("book")
    assert t.labels.shape == (1, 0) and list(t.n_positions) == [3]
    for f, (net, gross) in RAW.items():
        assert t.raw_net[f].shape == (1,)
        assert_close(t.raw_net[f][0], net, rtol=1e-12, label=f)
        assert_close(t.raw_gross[f][0], gross, rtol=1e-12, label=f)
    assert bool(t.raw_applicable[0])                         # one underlying in the book
    u = ex_a.table("underlying")
    assert u.labels[:, 0].tolist() == ["A"]
    assert_close(u.raw_net["delta"][0], RAW["delta"][0], rtol=1e-12)


def test_book_a_dollar_views(ex_a):
    pos = ex_a.table("position")
    assert pos.labels[:, 0].tolist() == ["P1", "P2", "P3"]
    assert_close(pos.display_net["delta_dollars"], DELTA_DOLLARS, rtol=1e-12)
    b = ex_a.table("book")
    assert_close(b.display_net["delta_dollars"][0], 101653.42477936874, rtol=1e-12)
    gp = [P1["N"] * 0.5 * _g(P1, "gamma") * S_A ** 2 * 1e-4,
          P2["N"] * 0.5 * _g(P2, "gamma") * S_A ** 2 * 1e-4]
    assert_close(fsum(gp), 8.157333056358574, rtol=1e-12)
    assert_close(b.display_net["gamma_pnl_1pct"][0], 8.157333056358574, rtol=1e-12)
    assert_close(b.display_gross["gamma_pnl_1pct"][0], 19.338461355605816, rtol=1e-12)
    assert "cash_gamma_1pct" not in b.display_net            # only the active gamma key
    vp = [P1["N"] * _g(P1, "vega") * 0.01, P2["N"] * _g(P2, "vega") * 0.01]
    assert_close(fsum(vp), 151.96553282792428, rtol=1e-12)
    assert_close(b.display_net["vega"][0], 151.96553282792428, rtol=1e-12)
    assert_close(b.display_gross["vega"][0], 397.95035541136366, rtol=1e-12)
    td = [P1["N"] * _g(P1, "theta") / 365.0, P2["N"] * _g(P2, "theta") / 365.0]
    assert_close(fsum(td), -12.903974737822455, rtol=1e-12)
    assert_close(b.display_net["theta"][0], -12.903974737822455, rtol=1e-12)
    assert_close(b.display_net["rho"][0], 334.9693440917525, rtol=1e-12)


def test_book_a_cash_gamma_under_its_convention():
    ex = exposure(books.book_a(), books.snapshot_a(),
                  conventions=ConventionSet(gamma="cash_1pct"))
    b = ex.table("book")
    ref = fsum([P1["N"] * _g(P1, "gamma") * S_A ** 2 / 100.0,
                P2["N"] * _g(P2, "gamma") * S_A ** 2 / 100.0])
    assert_close(ref, 1631.4666112717146, rtol=1e-12)
    assert_close(b.display_net["cash_gamma_1pct"][0], 1631.4666112717146, rtol=1e-12)
    assert "gamma_pnl_1pct" not in b.display_net
    # MS-11 clarification: cash gamma = 200 x gamma P&L of a 1% move
    assert_close(b.display_net["cash_gamma_1pct"][0], 200.0 * 8.157333056358574, rtol=1e-12)


def test_fund_b_totals_and_cross_underlying_rules():
    ex = exposure(books.fund_b(), books.snapshot_fund_b())
    f = ex.table("fund")
    assert f.labels[:, 0].tolist() == ["F1"]
    refs = {
        "delta_dollars": 134444.83104725348, "gamma_pnl_1pct": 20.596449933225784,
        "vega": 307.4544937887644, "theta": -38.31883113006907,
    }
    dB = P4["N"] * _g(P4, "delta") * P4["S"]
    assert_close(fsum(DELTA_DOLLARS + [dB]), refs["delta_dollars"], rtol=1e-12)
    for k, v in refs.items():
        assert_close(f.display_net[k][0], v, rtol=1e-12, label=k)
    # raw delta (underlying units) does not add across underlyings; raw vega (currency) does
    assert not bool(f.raw_applicable[0])
    assert np.isnan(f.raw_net["delta"][0]) and np.isnan(f.raw_gross["delta"][0])
    assert np.isnan(f.display_net["delta_units"][0])
    vega_ref = fsum([P1["N"] * _g(P1, "vega"), P2["N"] * _g(P2, "vega"),
                     P4["N"] * _g(P4, "vega")])
    assert_close(f.raw_net["vega"][0], vega_ref, rtol=1e-12)
    assert any(e["level"] == "fund" and "delta" in e["fields"]
               for e in ex.diagnostics["not_applicable"])
    u = ex.table("underlying")
    assert u.labels[:, 0].tolist() == ["A", "B"] and u.raw_applicable.all()
    assert_close(u.raw_net["delta"], [RAW["delta"][0], P4["N"] * _g(P4, "delta")], rtol=1e-12)


def test_infographic_book():
    book, g, spot = books.infographic_book()
    ex = aggregate(book, g, spot=spot, measure="Q")
    pos = ex.table("position")
    want = {"delta_units": 50.0, "gamma_units": 2.0, "vega": 15.0, "theta": -8.0}
    for k, v in want.items():
        assert_close(pos.display_net[k][0], v, rtol=1e-12, label=k)
    # the 0.15 trap (100 x 0.15 x 0.01): no output equals 0.15
    for t in ex.tables.values():
        for d in (t.raw_net, t.raw_gross, t.display_net, t.display_gross):
            for k, arr in d.items():
                if arr is not None:
                    assert not np.any(np.isclose(arr, 0.15, rtol=1e-12, atol=0.0)), k
