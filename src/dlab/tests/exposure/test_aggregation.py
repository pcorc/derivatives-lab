"""Behaviour tests for dlab.exposure.aggregation (Phase 3 contract §2; L9, L10, L11, L13).

Linearity, sum-of-parts on a seeded multi-fund book, equity rows, vol-basis mixing (raise / nan),
vega by expiry, missing values, spot 0, display hygiene (aggregated display = sum of per-position
``to_display``), hedge flow, as_of checks and input validation.
"""
from __future__ import annotations

from math import fsum

import numpy as np
import pytest

from dlab.core.result import GREEK_FIELDS, GreekVector
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.aggregation import (
    CROSS_UNDERLYING_KEYS,
    CROSS_UNDERLYING_RAW,
    DEFAULT_LEVELS,
    Exposure,
    GroupTable,
    aggregate,
    exposure,
)
from dlab.exposure.book import NO_FUND, UNSTRUCTURED, Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy, price_positions, price_snapshot
from dlab.greeks import units
from dlab.greeks.units import ConventionSet
from dlab.tests import _p3_books as books
from dlab.tests._helpers import assert_close

T_FRI = books.T_FRI


def _one_option(n, M):
    return Book.from_arrays(position_id=["X"], instrument_id=["I"], underlying_id="U",
                            quantity=n, multiplier=M, as_of=T_FRI, right="call", strike=100.0,
                            expiry=0.5)


def _agg(book, *, S=100.0, sigma=0.2, order=2, **kw):
    bp = price_positions(book, S=S, tau=book.expiry, r=0.03, sigma=sigma, q=0.01, greeks=True,
                         order=order)
    return aggregate(book, bp.greeks, spot=S, measure=bp.measure, vega_kind=bp.vega_kind,
                     vol_basis=bp.vol_basis, **kw)


def _all_values(ex: Exposure):
    for lv, t in ex.tables.items():
        for kind, d in (("raw_net", t.raw_net), ("raw_gross", t.raw_gross),
                        ("display_net", t.display_net), ("display_gross", t.display_gross)):
            for k, v in d.items():
                if v is not None:
                    yield (lv, kind, k), v


# ============================================================================ linearity

def test_linearity_contracts_times_multiplier_and_scaling():
    a = _agg(_one_option(1.0, 100.0))
    b = _agg(_one_option(10.0, 10.0))
    for (key, va), (_, vb) in zip(_all_values(a), _all_values(b)):
        assert_close(vb, va, rtol=1e-14, atol=1e-300, label=str(key))
    two = _agg(_one_option(2.0, 100.0))
    short = _agg(_one_option(-1.0, 100.0))
    for (key, va), (_, v2), (_, vs) in zip(_all_values(a), _all_values(two), _all_values(short)):
        assert_close(v2, 2.0 * va, rtol=1e-13, atol=1e-300, label=str(key))
        if "gross" in key[1]:
            assert_close(vs, va, rtol=1e-13, atol=1e-300, label=str(key))
        else:
            assert_close(vs, -va, rtol=1e-13, atol=1e-300, label=str(key))


def _seeded_book(n=200, seed=3):
    rng = np.random.default_rng(seed)
    und = rng.choice(["U1", "U2"], n)
    fund = rng.choice(["F1", "F2"], n)
    struct = np.array(rng.choice(["S1", "S2", None], n), dtype=object)
    kind = np.where(rng.random(n) < 0.15, "equity", "option")
    opt = kind == "option"
    return Book.from_arrays(
        position_id=[f"P{i:03d}" for i in range(n)], instrument_id=[f"I{i:03d}" for i in range(n)],
        underlying_id=und, fund_id=fund, structure_id=struct,
        quantity=rng.integers(-20, 21, n).astype(float), as_of=T_FRI, kind=kind,
        right=np.where(opt, np.where(rng.random(n) < 0.5, "call", "put"), ""),
        strike=np.where(opt, rng.uniform(80, 120, n), np.nan),
        expiry=np.where(opt, rng.uniform(0.05, 1.5, n), np.nan),
        expiry_at=None, style=np.where(opt, "european", ""))


def test_sum_of_parts_structures_funds_and_underlyings():
    book = _seeded_book()
    S = np.where(book.underlying_id == "U1", 100.0, 250.0)
    sig = np.random.default_rng(9).uniform(0.15, 0.45, book.n)
    ex = _agg(book, S=S, sigma=sig)
    pos, tot = ex.table("position"), ex.table("book")
    fund, und = ex.table("fund"), ex.table("underlying")
    fu, st = ex.table("fund_underlying"), ex.table("structure")
    # order 2: ultima was not computed; the book holds equity rows (identity 0), so it is missing
    # (NaN) in every group holding an option row, never a partial sum (L10; review R3-EXP-03)
    n_opt = int(book.is_option.sum())
    assert np.isnan(tot.raw_net["ultima"][0]) and tot.n_missing["ultima"].tolist() == [n_opt]
    cur_raw = [f for f in CROSS_UNDERLYING_RAW if np.isfinite(tot.raw_net[f]).all()]
    cur_disp = [k for k in tot.display_net
                if k in CROSS_UNDERLYING_KEYS and tot.display_net[k] is not None
                and np.isfinite(tot.display_net[k]).all()]
    assert "ultima" not in cur_raw and set(cur_raw) >= {"vega", "theta", "rho", "volga", "veta"}
    assert set(cur_disp) >= {"delta_dollars", "gamma_pnl_1pct", "vega", "theta", "rho"}
    for src, keys in (("raw", cur_raw), ("display", cur_disp)):
        for k in keys:
            net = getattr(pos, f"{src}_net")[k]
            gross = getattr(tot, f"{src}_gross")[k][0]
            tol = 1e-12 * gross + 1e-300
            total = getattr(tot, f"{src}_net")[k][0]
            assert abs(fsum(net) - total) <= tol, (src, k)
            assert abs(fsum(getattr(und, f"{src}_net")[k]) - total) <= tol
            for fi, f_label in enumerate(fund.labels[:, 0]):
                f_tot = getattr(fund, f"{src}_net")[k][fi]
                parts_u = getattr(fu, f"{src}_net")[k][fu.labels[:, 0] == f_label]
                parts_s = getattr(st, f"{src}_net")[k][st.labels[:, 0] == f_label]
                assert abs(fsum(parts_u) - f_tot) <= tol, (src, k, "fund vs underlyings")
                assert abs(fsum(parts_s) - f_tot) <= tol, (src, k, "fund vs structures")
                # structure total = sum of its legs
                for si in np.flatnonzero(st.labels[:, 0] == f_label):
                    legs = (book.fund_id == f_label) & (book.structure_id == st.labels[si, 1])
                    leg_sum = fsum(net[legs])
                    assert abs(leg_sum - getattr(st, f"{src}_net")[k][si]) <= tol
    assert UNSTRUCTURED in st.labels[:, 1].tolist()
    # raw delta / gamma add within one underlying only
    assert und.raw_applicable.all() and not tot.raw_applicable[0]
    assert np.isnan(tot.raw_net["delta"][0])
    for ui, u in enumerate(und.labels[:, 0]):
        legs = book.underlying_id == u
        assert abs(fsum(pos.raw_net["delta"][legs]) - und.raw_net["delta"][ui]) <= \
            1e-12 * und.raw_gross["delta"][ui]
    assert list(tot.n_positions) == [book.n]
    assert int(fund.n_positions.sum()) == book.n


# ============================================================================ equity rows

def test_equity_only_book_and_equity_rows_change_no_option_totals():
    eq = Book.from_arrays(position_id=["E1", "E2"], instrument_id=["S1", "S2"], underlying_id="U",
                          quantity=[300.0, -120.0], as_of=T_FRI, kind="equity", style="")
    ex = _agg(eq)
    b = ex.table("book")
    assert_close(b.display_net["delta_units"][0], 180.0, rtol=1e-15)
    assert_close(b.display_net["delta_dollars"][0], 18000.0, rtol=1e-15)
    assert_close(b.raw_net["delta"][0], 180.0, rtol=1e-15)
    assert_close(b.raw_gross["delta"][0], 420.0, rtol=1e-15)
    for f in ("gamma", "vega", "theta", "vanna"):
        assert b.raw_net[f][0] == 0.0
    assert ex.measures == ("traded",) and b.measures[0] == ("traded",)
    assert b.vol_bases[0] == ()
    # adding equity rows to an option book changes delta only
    opt = _one_option(3.0, 100.0)
    both = Book.from_arrays(position_id=["X", "E1"], instrument_id=["I", "S1"],
                            underlying_id="U", quantity=[3.0, 300.0], as_of=T_FRI,
                            kind=["option", "equity"], right=["call", ""],
                            strike=[100.0, np.nan], expiry=[0.5, np.nan])
    a, c = _agg(opt).table("book"), _agg(both).table("book")
    for f in ("gamma", "vega", "theta", "vanna"):
        assert_close(c.raw_net[f], a.raw_net[f], rtol=1e-15)
    assert_close(c.raw_net["delta"], a.raw_net["delta"] + 300.0, rtol=1e-14)
    assert c.measures[0] == ("Q", "traded")


def test_equity_rows_take_identities_whatever_the_input_greeks_hold():
    book = Book.from_arrays(position_id=["E1"], instrument_id=["S1"], underlying_id="U",
                            quantity=10.0, as_of=T_FRI, kind="equity", style="")
    junk = GreekVector(delta=np.array([7.0]), gamma=np.array([np.nan]), vega=np.array([3.0]))
    b = aggregate(book, junk, spot=50.0, measure="Q").table("book")
    assert b.raw_net["delta"][0] == 10.0 and b.raw_net["gamma"][0] == 0.0
    # vanna is None in the input: equity rows still carry the identity 0 (contract §2 "Equity
    # rows ... whatever the input GreekVector holds"; review R3-EXP-03)
    assert b.raw_net["vega"][0] == 0.0 and b.raw_net["vanna"][0] == 0.0
    assert b.n_missing["gamma"][0] == 0 and b.n_missing["vanna"][0] == 0


# ============================================================================ vol basis (L11)

def _bs_plus(spec, *, kinds=("option", "option")):
    book = Book.from_arrays(position_id=["BS", "M"], instrument_id=["I-BS", "I-M"],
                            underlying_id="U", quantity=[1.0, 2.0], as_of=T_FRI,
                            kind=list(kinds), right=["call", "put" if kinds[1] == "option" else ""],
                            strike=[100.0, 95.0 if kinds[1] == "option" else np.nan],
                            expiry=[0.5, 0.5 if kinds[1] == "option" else np.nan],
                            style=["european", "european" if kinds[1] == "option" else ""])
    pol = PricingPolicy(by_position={"M": spec})
    snap = MarketSnapshot(T_FRI, {"U": 100.0}, 0.03, div_yield={"U": 0.01},
                          implied_vol={"I-BS": 0.2})
    return book, pol, snap


def test_bs_plus_heston_or_merton_raises_by_default():
    for spec, basis, kind in ((books.heston_spec(), "model:heston:sqrt_v0", "sqrt_v0"),
                              (books.merton_spec(), "model:merton:sigma", "sigma")):
        book, pol, snap = _bs_plus(spec)
        with pytest.raises(ValueError) as exc:
            exposure(book, snap, policy=pol, order=1)
        msg = str(exc.value)
        assert "bs_iv" in msg and basis in msg and kind in msg, msg


def test_on_mixed_vol_nan_sets_sigma_derivatives_nan_in_mixing_groups_only():
    book, pol, snap = _bs_plus(books.heston_spec())
    ex = exposure(book, snap, policy=pol, order=2, on_mixed_vol="nan")
    b, pos = ex.table("book"), ex.table("position")
    for f in ("vega", "vanna", "volga", "veta"):
        assert np.isnan(b.raw_net[f][0]) and np.isnan(b.raw_gross[f][0]), f
        assert np.isfinite(pos.raw_net[f]).all(), f                 # one basis per position
    assert np.isnan(b.display_net["vega"][0])
    for f in ("delta", "gamma", "theta", "rho", "charm"):
        assert_close(b.raw_net[f][0], fsum(pos.raw_net[f]), rtol=1e-13, label=f)
    assert np.isfinite(b.display_net["delta_dollars"][0])
    na = [e for e in ex.diagnostics["not_applicable"] if e["reason"].startswith("mixed vol")]
    assert na and {e["level"] for e in na} >= {"book", "underlying", "fund"}
    assert set(na[0]["fields"]) >= {"vega", "vanna", "volga", "veta"}
    assert b.vol_bases[0] == ("bs_iv", "model:heston:sqrt_v0")
    assert ex.vega_kinds == ("sigma", "sqrt_v0")
    assert b.measures[0] == ("Q", "Q-model:heston")


def test_equity_plus_heston_works():
    book, pol, snap = _bs_plus(books.heston_spec(), kinds=("option", "equity"))
    pol = PricingPolicy(by_position={"BS": books.heston_spec()})
    ex = exposure(book, snap, policy=pol, order=1)
    b = ex.table("book")
    assert np.isfinite(b.raw_net["vega"][0]) and ex.vol_bases == ("model:heston:sqrt_v0",)
    assert ex.vega_kinds == ("sqrt_v0",) and b.measures[0] == ("Q-model:heston", "traded")


def test_direct_aggregate_with_per_row_label_arrays():
    book, pol, snap = _bs_plus(books.merton_spec())
    bp = price_snapshot(book, snap, policy=pol, greeks=True)
    ex = aggregate(book, bp.greeks, spot=100.0, measure=bp.measure, vega_kind=bp.vega_kind,
                   vol_basis=bp.vol_basis, on_mixed_vol="nan")
    pos = ex.table("position")
    assert pos.measures.tolist() == [("Q",), ("Q-model:merton",)]
    assert ex.table("book").measures[0] == ("Q", "Q-model:merton")
    with pytest.raises(ValueError, match="vega_kind"):
        aggregate(book, bp.greeks, spot=100.0, measure=bp.measure, vega_kind="sqrt_v0",
                  vol_basis=bp.vol_basis, on_mixed_vol="nan")
    with pytest.raises(ValueError, match="vol_basis"):
        aggregate(book, bp.greeks, spot=100.0, measure=bp.measure,
                  vega_kind=np.array(["sigma", "sqrt_v0"]), vol_basis=bp.vol_basis,
                  on_mixed_vol="nan")
    # a position-only level never mixes: no raise even with the default on_mixed_vol
    only = aggregate(book, bp.greeks, spot=100.0, measure=bp.measure, vega_kind=bp.vega_kind,
                     vol_basis=bp.vol_basis, levels={"position": ("position_id",)})
    assert np.isfinite(only.table("position").raw_net["vega"]).all()


# ============================================================================ vega by expiry

def test_vega_buckets_by_expiry_sum_to_the_underlying():
    at1, at2 = books.instant_after(T_FRI, 0.25), books.instant_after(T_FRI, 1.0)
    book = Book.from_arrays(
        position_id=["A", "B", "C", "E"], instrument_id=["IA", "IB", "IC", "IE"],
        underlying_id="U", quantity=[2.0, -1.0, 3.0, 100.0], as_of=T_FRI,
        kind=["option"] * 3 + ["equity"], right=["call", "put", "call", ""],
        strike=[100.0, 95.0, 110.0, np.nan], expiry=[np.nan, np.nan, np.nan, np.nan],
        expiry_at=[at1, at1, at2, None])
    snap = MarketSnapshot(T_FRI, {"U": 100.0}, 0.03, div_yield={"U": 0.01},
                          implied_vol={"IA": 0.2, "IB": 0.25, "IC": 0.22})
    levels = {"underlying": ("underlying_id",),
              "underlying_expiry": ("underlying_id", "expiry_at")}
    ex = exposure(book, snap, levels=levels)
    ue, u = ex.table("underlying_expiry"), ex.table("underlying")
    assert ue.labels.shape == (3, 2)
    assert_close(fsum(ue.raw_net["vega"]), u.raw_net["vega"][0], rtol=1e-12)
    assert_close(fsum(ue.display_net["vega"]), u.display_net["vega"][0], rtol=1e-12)
    nat = [i for i in range(3) if np.isnat(ue.labels[i, 1])]
    assert len(nat) == 1 and ue.raw_net["vega"][nat[0]] == 0.0
    assert ue.n_positions[nat[0]] == 1


# ============================================================================ missing (L10)

def test_nan_delta_on_one_underlying_is_missing_in_its_groups_only():
    book = books.fund_b()
    bp = price_snapshot(book, books.snapshot_fund_b(), greeks=True, order=2)
    g = bp.greeks
    delta = np.array(g.delta, dtype=float)
    delta[0] = np.nan                                           # P1 on "A"
    g2 = GreekVector(**{f: getattr(g, f) for f in GREEK_FIELDS if getattr(g, f) is not None},
                     extras=dict(g.extras), vega_kind=g.vega_kind)
    g2.delta = delta
    ex = aggregate(book, g2, spot=np.array([100.0, 100.0, 100.0, 400.0]), measure=bp.measure,
                   vega_kind=bp.vega_kind, vol_basis=bp.vol_basis)
    u = ex.table("underlying")
    ia, ib = u.labels[:, 0].tolist().index("A"), u.labels[:, 0].tolist().index("B")
    assert np.isnan(u.raw_net["delta"][ia]) and np.isnan(u.raw_gross["delta"][ia])
    assert u.n_missing["delta"][ia] == 1 and u.n_missing["delta"][ib] == 0
    assert_close(u.raw_net["delta"][ib], 2.0 * 100.0 * g.delta[3], rtol=1e-15)
    st = ex.table("structure")
    sa = st.labels[:, 1].tolist().index("S-A")
    assert np.isnan(st.raw_net["delta"][sa]) and st.n_missing["delta"][sa] == 1
    f = ex.table("fund")
    assert np.isnan(f.display_net["delta_dollars"][0])
    assert f.n_missing["display:delta_dollars"][0] == 1
    assert np.isfinite(f.raw_net["vega"][0])                     # other fields unaffected


def test_a_field_nobody_computed_is_none_never_a_partial_sum():
    """L10 / §2: a None field is missing (NaN) in every group holding an option row and exact in
    equity-only groups; it stays None only when no row computed it (no equity row either)."""
    book = books.book_a()
    bp = price_snapshot(book, books.snapshot_a(), greeks=True, order=1)
    assert bp.greeks.vanna is None
    ex = aggregate(book, bp.greeks, spot=100.0, measure=bp.measure)
    for name, t in ex.tables.items():
        opt_groups = np.bincount(book.group_codes(t.keys)[0][:2], minlength=t.labels.shape[0])
        holds = opt_groups > 0
        assert np.isnan(t.raw_net["vanna"][holds]).all(), name             # never partial
        assert np.isnan(t.raw_gross["vanna"][holds]).all(), name
        assert np.isnan(t.display_net["vanna"][holds]).all(), name
        assert (t.raw_net["vanna"][~holds] == 0.0).all(), name              # equity-only: 0
        assert t.n_missing["vanna"].tolist() == opt_groups.tolist(), name
    b = ex.table("book")
    assert list(b.n_missing["vanna"]) == [2]                    # the two option rows
    assert ex.diagnostics["not_computed"] == ["vanna", "volga", "charm", "veta", "speed",
                                              "zomma", "color", "ultima"]
    # options only: nobody computed vanna, so it is None at every level
    opts = book.select([0, 1])
    ex2 = aggregate(opts, GreekVector(delta=np.asarray(bp.greeks.delta)[:2]), spot=100.0,
                    measure="Q")
    for t in ex2.tables.values():
        assert t.raw_net["vanna"] is None and t.raw_gross["vanna"] is None
        assert t.display_net["vanna"] is None
    assert list(ex2.table("book").n_missing["vanna"]) == [2]


def test_spot_zero_row_keeps_raw_and_makes_display_missing():
    book = Book.from_arrays(position_id=["P", "E"], instrument_id=["I", "S"], underlying_id="U",
                            quantity=[1.0, 10.0], as_of=T_FRI, kind=["option", "equity"],
                            right=["put", ""], strike=[100.0, np.nan], expiry=[0.5, np.nan])
    bp = price_positions(book, S=0.0, tau=book.expiry, r=0.03, sigma=0.2, q=0.0, greeks=True)
    ex = aggregate(book, bp.greeks, spot=0.0, measure=bp.measure)
    b = ex.table("book")
    assert np.isfinite(b.raw_net["delta"][0]) and np.isfinite(b.raw_net["rho"][0])
    assert np.isnan(b.display_net["delta_dollars"][0])
    assert b.n_missing["display:delta_dollars"][0] == 2 and b.n_missing["delta"][0] == 0
    assert ex.diagnostics["display_spot_zero"] == ["P", "E"]


# ============================================================================ display hygiene

def test_aggregated_display_equals_the_sum_of_per_position_to_display():
    book = _seeded_book(60, seed=5)
    S = np.where(book.underlying_id == "U1", 100.0, 250.0)
    for conv in (ConventionSet(), ConventionSet(time_basis=252, vol_point=1.0, rate_unit=1e-4,
                                                gamma="cash_1pct", futures_multiplier=50)):
        bp = price_positions(book, S=S, tau=book.expiry, r=0.03, sigma=0.3, q=0.01,
                             greeks=True, order=3)
        ex = aggregate(book, bp.greeks, spot=S, measure=bp.measure, conventions=conv)
        per = []
        for i in range(book.n):
            if book.kind[i] == "equity":
                gi = GreekVector(delta=1.0, gamma=0.0, vega=0.0, theta=0.0, rho=0.0,
                                 extras={"rho_b": 0.0}, epsilon=0.0, vanna=0.0, volga=0.0,
                                 charm=0.0, veta=0.0, speed=0.0, zomma=0.0, color=0.0,
                                 ultima=0.0)
            else:
                gi = GreekVector(**{f: float(getattr(bp.greeks, f)[i]) for f in GREEK_FIELDS},
                                 extras={"rho_b": float(bp.greeks.extras["rho_b"][i])})
            per.append(units.to_display(gi, spot=S[i], quantity=book.quantity[i],
                                        multiplier=book.multiplier[i], conventions=conv))
        u = ex.table("underlying")
        for k in per[0].keys():
            for ui, lab in enumerate(u.labels[:, 0]):
                ref = fsum(per[i][k] for i in range(book.n) if book.underlying_id[i] == lab)
                gross = fsum(abs(per[i][k]) for i in range(book.n)
                             if book.underlying_id[i] == lab)
                assert abs(u.display_net[k][ui] - ref) <= 1e-12 * gross + 1e-300, k
        assert set(u.display_net) == set(per[0].keys())


# ============================================================================ hedge flow, as_of

def test_hedge_flow_per_underlying():
    ex = exposure(books.fund_b(), books.snapshot_fund_b())
    hf = ex.hedge_flow(d_spot={"A": 1.0, "B": -4.0}, d_vol_points=1.0, d_periods=1.0)
    assert set(hf) == {"A", "B"}
    u = ex.table("underlying")
    for i, lab in enumerate(u.labels[:, 0]):
        g = GreekVector(gamma=u.raw_net["gamma"][i], vanna=u.raw_net["vanna"][i],
                        charm=u.raw_net["charm"][i])
        ref = units.hedge_flow(g, d_spot={"A": 1.0, "B": -4.0}[lab], d_vol_points=1.0,
                               d_periods=1.0)
        assert_close(hf[lab].total, ref.total, rtol=1e-15)
        assert_close(hf[lab].spot, -u.raw_net["gamma"][i] * {"A": 1.0, "B": -4.0}[lab],
                     rtol=1e-15)
    with pytest.raises(ValueError, match="B"):
        ex.hedge_flow(d_spot={"A": 1.0})
    only_pos = exposure(books.book_a(), books.snapshot_a(), levels={"p": ("position_id",)})
    with pytest.raises(ValueError, match="underlying_id"):
        only_pos.hedge_flow(d_spot=1.0)


def test_exposure_checks_as_of_and_records_pricing():
    book = books.book_a()
    snap_mon = books.snapshot_a(books.T_MON)
    with pytest.raises(ValueError, match="as_of"):
        exposure(book, snap_mon)
    ex = exposure(book, snap_mon, check_as_of=False)
    assert ex.as_of == snap_mon.as_of
    assert ex.diagnostics["seed"] == 0 and ex.diagnostics["n_engine_error"] == 0
    assert_close(ex.diagnostics["prices"].value[2], 100.0, rtol=1e-15)


# ============================================================================ validation and shapes

def test_validation():
    book = books.book_a()
    bp = price_snapshot(book, books.snapshot_a(), greeks=True)
    kw = dict(spot=100.0, measure=bp.measure)
    with pytest.raises(ValueError, match="unknown"):
        aggregate(book, bp.greeks, levels={"x": ("desk",)}, **kw)
    with pytest.raises(ValueError, match="levels"):
        aggregate(book, bp.greeks, levels={"": ("fund_id",)}, **kw)
    with pytest.raises(ValueError, match="P"):
        aggregate(book, bp.greeks, spot=100.0, measure="P")
    with pytest.raises(ValueError, match="traded"):
        aggregate(book, bp.greeks, spot=100.0, measure=np.array(["Q", "Q", "Q"]))
    with pytest.raises(ValueError, match="on_mixed_vol"):
        aggregate(book, bp.greeks, on_mixed_vol="ignore", **kw)
    with pytest.raises(ValueError, match="spot"):
        aggregate(book, bp.greeks, spot=[100.0, -1.0, 100.0], measure=bp.measure)
    with pytest.raises(ValueError, match="spot"):
        aggregate(book, bp.greeks, spot=np.inf, measure=bp.measure)
    bad = GreekVector(delta=np.array([np.inf, 0.1, 1.0]))
    with pytest.raises(ValueError, match="delta"):
        aggregate(book, bad, **kw)
    wrong = GreekVector(delta=np.ones(5))
    with pytest.raises(ValueError, match="delta"):
        aggregate(book, wrong, **kw)
    with pytest.raises(ValueError, match="GreekVector"):
        aggregate(book, {"delta": 1.0}, **kw)
    ex = aggregate(book, bp.greeks, **kw)
    with pytest.raises(ValueError, match="level"):
        ex.table("desk")


def test_shapes_labels_and_units():
    book = books.book_a().select([0])
    ex = exposure(book, books.snapshot_a())
    assert set(ex.tables) == set(DEFAULT_LEVELS)
    for t in ex.tables.values():
        assert isinstance(t, GroupTable)
        assert t.n_positions.dtype == np.int64 and t.n_positions.shape == (1,)
        assert t.raw_net["delta"].shape == (1,) and t.raw_applicable.dtype == bool
        assert t.measures.dtype == object and t.measures[0] == ("Q",)
        assert t.units and all(isinstance(v, str) for v in t.units.values())
    assert ex.measures == ("Q",) and ex.vol_bases == ("bs_iv",) and ex.vega_kinds == ("sigma",)
    assert "raw:vega" in ex.units and "display:vega" in ex.units
    assert ex.table("fund").labels[:, 0].tolist() == ["F1"]
    nf = Book.from_arrays(position_id=["X"], instrument_id=["I"], underlying_id="U",
                          quantity=1.0, as_of=T_FRI, right="call", strike=100.0, expiry=0.5)
    e2 = _agg(nf)
    assert e2.table("fund").labels[:, 0].tolist() == [NO_FUND]
