"""Regression tests for the Phase 3 review findings R3-EXP-01 .. R3-EXP-09 (area R3-exposure).

Each test reproduces one reviewed defect of ``dlab.exposure.book`` / ``pricing`` / ``aggregation``
/ ``translate`` and pins the corrected behaviour. Expected numbers come from the independent
closed form ``tests/_p3_oracle.py`` (scipy ``ndtr``; never dlab's engines), from exact
identities (equity rows: delta 1, every other Greek 0) or from the contract's printed goldens.

R3-EXP-01  policy keys that name no option row of the book raise in the whole-book entry points
           and are recorded by the sub-book building blocks (contract §1.7 "unknown ids").
R3-EXP-02  a stale stored year-fraction tau (book as_of != snapshot as_of) raises (L1, L7).
R3-EXP-03  a None Greek field is NaN only in groups holding option rows (L10, §2).
R3-EXP-04  a NaN spot makes every display value of its row missing (§2 "Spot 0").
R3-EXP-05  sigma-derivative unit texts name every (vol_basis, vega_kind) present (L11, HP-28).
R3-EXP-06  exposure() validates its arguments and the L11 mixing before any pricing (§1.7).
R3-EXP-07  one scalar spot for several underlyings, or several spots for one, raises.
R3-EXP-08  an option row whose expiry contradicts its expiry_at raises (L7).
R3-EXP-09  rows of one instrument_id must share its contract terms; conflicting betas of one
           underlying are reported by translate.
"""
from __future__ import annotations

import math
from math import fsum

import numpy as np
import pytest

from dlab.core.result import GreekVector
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure import aggregation as agg_mod
from dlab.exposure.aggregation import aggregate, exposure
from dlab.exposure.book import NO_FUND, Book
from dlab.exposure.pricing import (
    PricerSpec,
    PricingPolicy,
    price_positions,
    price_snapshot,
    snapshot_states,
)
from dlab.exposure.translate import translate, translate_priced
from dlab.greeks.units import ConventionSet
from dlab.tests import _p3_books as bk
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

AS_OF = bk.T_FRI


# ============================================================================ R3-EXP-01

def test_policy_key_naming_no_row_raises_in_the_whole_book_entry_points():
    """A one-character typo ('1OO', letter O) used to price P1 with the default BS spec."""
    pol = PricingPolicy(by_instrument={"A-C-1OO": bk.merton_spec()})
    book, snap = bk.book_a(), bk.snapshot_a()
    for call in (lambda: price_snapshot(book, snap, policy=pol),
                 lambda: exposure(book, snap, policy=pol),
                 lambda: translate(book, snap, policy=pol)):
        with pytest.raises(ValueError, match=r"by_instrument.*'A-C-1OO'"):
            call()
    # a by_position key naming an equity row applies to no option row either
    eq_key = PricingPolicy(by_position={"P3": bk.merton_spec()})
    with pytest.raises(ValueError, match=r"by_position.*'P3'"):
        price_snapshot(book, snap, policy=eq_key)
    # by_underlying typo
    und = PricingPolicy(by_underlying={"a": bk.merton_spec()})
    with pytest.raises(ValueError, match=r"by_underlying.*'a'"):
        exposure(book, snap, policy=und)


def test_unmatched_policy_keys_are_recorded_and_a_superset_policy_is_explicit():
    book, snap = bk.book_a(), bk.snapshot_a()
    pol = PricingPolicy(by_instrument={"A-C-1OO": bk.merton_spec()},
                        by_position={"P2": PricerSpec("black_scholes"), "GONE": PricerSpec()})
    want = {"by_position": ("GONE",), "by_instrument": ("A-C-1OO",)}
    assert pol.unmatched_keys(book) == want
    # the sub-book building blocks (attribution prices held / closed / opened sub-books under the
    # period's policy) record the keys instead of raising
    st = snapshot_states(book, snap, policy=pol)
    assert st["diagnostics"]["policy_unmatched_keys"] == want
    bp = price_positions(book, S=st["S"], tau=st["tau"], r=st["r"], sigma=st["sigma"],
                         q=st["q"], policy=pol)
    assert bp.diagnostics["policy_unmatched_keys"] == want
    # restricted_to drops exactly the unmatched keys; then every entry point prices
    sub = pol.restricted_to(book)
    assert sub.unmatched_keys(book) == {}
    assert dict(sub.by_position) == {"P2": pol.by_position["P2"]}
    assert dict(sub.by_instrument) == {}
    bp2 = price_snapshot(book, snap, policy=sub)
    assert bp2.diagnostics["policy_unmatched_keys"] == {}
    assert_close(bp2.value[:2], [orc.price(100.0, 100.0, 0.5, 0.05, 0.20, 0.02, "call"),
                                 orc.price(100.0, 95.0, 0.5, 0.05, 0.22, 0.02, "put")],
                 rtol=1e-13)
    assert bp2.model_id.tolist() == ["black_scholes", "black_scholes", "equity"]
    # a matching key still routes (precedence unchanged)
    ok = PricingPolicy(by_instrument={"A-C-100": bk.merton_spec()})
    assert price_snapshot(book, snap, policy=ok).model_id.tolist()[0] == "merton"


# ============================================================================ R3-EXP-02

def test_stale_stored_tau_raises_in_every_snapshot_entry_point():
    book = bk.hull_book(bk.T_FRI)                 # tau = 20/52 stored at Friday, no expiry_at
    snap_mon = bk.hull_snapshot(bk.T_MON)
    for call in (lambda: snapshot_states(book, snap_mon),
                 lambda: price_snapshot(book, snap_mon),
                 lambda: exposure(book, snap_mon, check_as_of=False),
                 lambda: translate(book, snap_mon)):
        with pytest.raises(ValueError, match=r"stale.*'H-C'"):
            call()
    # explicit opt-out: priced at the stored fraction, and the rows are listed
    st = snapshot_states(book, snap_mon, allow_stale_tau=True)
    assert_close(st["tau"], [20.0 / 52.0] * 2, rtol=1e-15)
    assert st["diagnostics"]["stale_tau"] == ["H-C", "H-P"]
    assert st["diagnostics"]["as_of_mismatch"] == ["H-C", "H-P"]
    # the same book on its own date is not stale
    assert snapshot_states(book, bk.hull_snapshot(bk.T_FRI))["diagnostics"]["stale_tau"] == []


def test_expiry_at_rows_are_repriced_at_the_snapshot_instant():
    """Monday values with tau = 20/52 - 3/365 (independent closed form, ACT/365F Fri -> Mon)."""
    at = bk.instant_after(bk.T_FRI, 20.0 / 52.0)
    book = Book.from_arrays(position_id=["H-C", "H-P"], instrument_id=["H-C", "H-P"],
                            underlying_id="H", quantity=1.0, as_of=bk.T_FRI,
                            right=["call", "put"], strike=50.0, expiry=np.nan, expiry_at=at)
    bp = price_snapshot(book, bk.hull_snapshot(bk.T_MON))
    tau = 20.0 / 52.0 - 3.0 / 365.0
    want = [orc.price(49.0, 50.0, tau, 0.05, 0.2, 0.0, r) for r in ("call", "put")]
    assert_close(want, [2.3650076396274606, 2.4328164676852353], rtol=1e-12)
    assert_close(bp.value, want, rtol=1e-12)
    assert bp.diagnostics["as_of_mismatch"] == ["H-C", "H-P"]
    assert bp.diagnostics["stale_tau"] == []


# ============================================================================ R3-EXP-03 / 04

def _three_row_book():
    """o1 (option on A), sA (shares of A), sB (shares of B)."""
    return Book.from_arrays(position_id=["o1", "sA", "sB"], instrument_id=["A-C", "A-SH", "B-SH"],
                            underlying_id=["A", "A", "B"], quantity=[1.0, 100.0, 50.0],
                            as_of=AS_OF, kind=["option", "equity", "equity"],
                            right=["call", "", ""], strike=[100.0, np.nan, np.nan],
                            expiry=[0.5, np.nan, np.nan])


def _g(**over):
    base = dict(delta=np.array([0.5, 1.0, 1.0]), gamma=np.array([0.02, 0.0, 0.0]),
                vega=np.array([20.0, 0.0, 0.0]), theta=np.array([-5.0, 0.0, 0.0]),
                rho=np.array([10.0, 0.0, 0.0]))
    base.update(over)
    return GreekVector(**base)


def test_none_field_is_missing_only_in_groups_holding_option_rows():
    book = _three_row_book()
    ex = aggregate(book, _g(vanna=None), spot=[100.0, 100.0, 50.0], measure="Q")
    u = ex.table("underlying")
    assert u.labels[:, 0].tolist() == ["A", "B"]
    assert np.isnan(u.raw_net["vanna"][0]) and np.isnan(u.raw_gross["vanna"][0])
    assert u.raw_net["vanna"][1] == 0.0 and u.raw_gross["vanna"][1] == 0.0   # equity identity
    assert u.n_missing["vanna"].tolist() == [1, 0]
    assert np.isnan(u.display_net["vanna"][0]) and u.display_net["vanna"][1] == 0.0
    assert u.n_missing["display:vanna"].tolist() == [1, 0]
    pos = ex.table("position")
    assert np.isnan(pos.raw_net["vanna"][0]) and pos.raw_net["vanna"][1:].tolist() == [0.0, 0.0]
    b = ex.table("book")
    assert np.isnan(b.raw_net["vanna"][0]) and b.n_missing["vanna"].tolist() == [1]
    # a book with no equity row: nobody computed the field, so it stays None (never 0, never
    # a partial sum)
    opt = book.select([0])
    g1 = GreekVector(delta=np.array([0.5]), gamma=np.array([0.02]), vega=np.array([20.0]))
    t = aggregate(opt, g1, spot=100.0, measure="Q").table("book")
    assert t.raw_net["vanna"] is None and t.display_net["vanna"] is None
    assert t.n_missing["vanna"].tolist() == [1]


def test_order_1_exposure_and_analytic_missing_greeks_agree_on_book_a():
    """Book A at order 1: vanna is missing (NaN) where options are, exactly like a NaN Greek."""
    ex = exposure(bk.book_a(), bk.snapshot_a(), order=1)
    pos, b = ex.table("position"), ex.table("book")
    assert np.isnan(pos.raw_net["vanna"][:2]).all() and pos.raw_net["vanna"][2] == 0.0
    assert np.isnan(b.raw_net["vanna"][0]) and b.n_missing["vanna"].tolist() == [2]
    # hedge_flow still names a Greek that was not computed instead of returning NaN
    with pytest.raises(ValueError, match="vanna"):
        ex.hedge_flow(d_vol_points=1.0)
    hf = ex.hedge_flow(d_spot=1.0)["A"]
    assert_close(hf.total, -b.raw_net["gamma"][0], rtol=1e-15)
    # an equity-only underlying keeps its exact identity 0 (vanna computed by the identities)
    eq = Book.from_arrays(position_id=["E"], instrument_id=["E-SH"], underlying_id="E",
                          quantity=10.0, as_of=AS_OF, kind="equity", style="")
    ex_e = exposure(eq, MarketSnapshot(AS_OF, {"E": 50.0}, 0.03), order=1)
    assert ex_e.hedge_flow(d_vol_points=1.0)["E"].total == 0.0


def test_nan_spot_makes_every_display_value_of_the_row_missing():
    book = _three_row_book()
    ex = aggregate(book, _g(), spot=[np.nan, 100.0, 50.0], measure="Q")
    u = ex.table("underlying")
    for k in ("vega", "theta", "rho", "delta_dollars", "gamma_pnl_1pct"):
        assert np.isnan(u.display_net[k][0]) and np.isnan(u.display_gross[k][0]), k
        assert u.n_missing[f"display:{k}"].tolist() == [1, 0], k
    assert u.display_net["vega"][1] == 0.0
    assert_close(u.display_net["delta_dollars"][1], 50.0 * 50.0, rtol=1e-15)
    # raw sums do not use the spot (N = 1 x 100 multiplier)
    assert_close(u.raw_net["vega"][0], 100.0 * 20.0, rtol=1e-15)
    assert u.n_missing["vega"].tolist() == [0, 0]
    assert ex.diagnostics["display_spot_missing"] == ["o1"]
    assert ex.diagnostics["display_spot_zero"] == []


# ============================================================================ R3-EXP-05

def _three_model_case():
    book = Book.from_arrays(position_id=["bs", "hes", "mer", "sh"],
                            instrument_id=["A-C", "B-C", "C-C", "A-SH"],
                            underlying_id=["A", "B", "C", "A"], quantity=[1.0, 2.0, 3.0, 100.0],
                            as_of=AS_OF, kind=["option", "option", "option", "equity"],
                            right=["call", "put", "call", ""],
                            strike=[100.0, 100.0, 100.0, np.nan], expiry=[0.5, 0.5, 0.5, np.nan])
    pol = PricingPolicy(by_underlying={"B": bk.heston_spec(), "C": bk.merton_spec()})
    snap = MarketSnapshot(AS_OF, {"A": 100.0, "B": 100.0, "C": 100.0}, 0.03,
                          div_yield={"A": 0.01, "B": 0.0, "C": 0.0}, implied_vol={"A-C": 0.2})
    return book, pol, snap


def test_sigma_derivative_units_name_every_vol_basis_present():
    book, pol, snap = _three_model_case()
    ex = exposure(book, snap, policy=pol, on_mixed_vol="nan")
    for key in ("display:vega", "display:vanna", "raw:vega", "raw:volga"):
        text = ex.units[key]
        for basis, kind in (("bs_iv", "sigma"), ("model:heston:sqrt_v0", "sqrt_v0"),
                            ("model:merton:sigma", "sigma")):
            assert f"[{basis}/{kind}]" in text, (key, basis, text)
        assert ex.table("underlying").units[key] == text
    # a Merton-only book: one basis, and the text says it is the diffusion vol, not a BS IV
    mer = book.select([2])
    with pytest.raises(ValueError, match=r"by_underlying \['B'\]"):     # R3-EXP-01
        exposure(mer, snap, policy=pol)
    ex_m = exposure(mer, snap, policy=pol.restricted_to(mer))
    text = ex_m.units["display:vega"]
    assert "model:merton:sigma" in text and "diffusion" in text, text
    # BS-only books keep naming the BS implied vol basis
    assert "bs_iv" in exposure(bk.book_a(), bk.snapshot_a()).units["display:vega"]
    # non-sigma fields carry no basis note
    assert "vol_basis" not in ex.units["display:delta_dollars"]


# ============================================================================ R3-EXP-06

def test_exposure_validates_everything_before_any_pricing(monkeypatch):
    calls = {"n": 0}
    real = agg_mod.price_positions

    def spy(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(agg_mod, "price_positions", spy)
    book, snap = bk.book_a(), bk.snapshot_a()
    mc = PricingPolicy(PricerSpec("monte_carlo", {"n_paths": 200_000}))
    bad = (dict(on_mixed_vol="bogus"), dict(levels={"x": ("no_such_column",)}),
           dict(conventions="per day"), dict(order=4))
    for kw in bad:
        with pytest.raises(ValueError):
            exposure(book, snap, policy=mc, **kw)
    # L11: BS + Heston on one underlying under the default on_mixed_vol="raise"
    mixed, pol, msnap = _three_model_case()
    one_und = Book.from_arrays(position_id=["bs", "hes"], instrument_id=["A-C", "A-C2"],
                               underlying_id="A", quantity=[1.0, 2.0], as_of=AS_OF,
                               right=["call", "put"], strike=100.0, expiry=0.5)
    hpol = PricingPolicy(by_position={"hes": bk.heston_spec()})
    with pytest.raises(ValueError, match=r"bs_iv.*model:heston:sqrt_v0"):
        exposure(one_und, msnap, policy=hpol)
    assert calls["n"] == 0
    exposure(book, snap)                                    # a valid call prices
    assert calls["n"] == 1


# ============================================================================ R3-EXP-07

def test_spot_must_be_one_per_underlying_in_aggregate_and_translate_priced():
    book = bk.fund_b()
    bp = price_snapshot(book, bk.snapshot_fund_b(), greeks=True)
    with pytest.raises(ValueError, match=r"spot.*underlying"):
        aggregate(book, bp.greeks, spot=100.0, measure=bp.measure)
    with pytest.raises(ValueError, match=r"spot.*underlying"):
        translate_priced(book, bp, spot=100.0)
    with pytest.raises(ValueError, match=r"spot.*underlying"):
        aggregate(book, bp.greeks, spot=np.array([100.0]), measure=bp.measure)
    split = np.array([100.0, 101.0, 100.0, 400.0])          # two spots for underlying "A"
    with pytest.raises(ValueError, match=r"spot.*'A'"):
        aggregate(book, bp.greeks, spot=split, measure=bp.measure)
    with pytest.raises(ValueError, match=r"spot.*'A'"):
        translate_priced(book, bp, spot=split)
    # the consistent per-row spot reproduces the contract's Fund B golden
    S = np.array([100.0, 100.0, 100.0, 400.0])
    fund = aggregate(book, bp.greeks, spot=S, measure=bp.measure).table("fund")
    dP4 = orc.delta(400.0, 420.0, 0.25, 0.05, 0.25, 0.0, "call")
    want = fsum([1000.0 * orc.delta(100.0, 100.0, 0.5, 0.05, 0.20, 0.02, "call") * 100.0,
                 -500.0 * orc.delta(100.0, 95.0, 0.5, 0.05, 0.22, 0.02, "put") * 100.0,
                 300.0 * 100.0, 200.0 * dP4 * 400.0])
    assert_close(want, 134444.83104725348, rtol=1e-12)
    assert_close(fund.display_net["delta_dollars"], [want], rtol=1e-12)
    tr = translate_priced(book, bp, spot=S)
    assert_close(tr.delta_notional[3], 200.0 * dP4 * 400.0, rtol=1e-12)
    # NaN marks a missing spot and may sit next to the underlying's spot (it propagates)
    S_nan = np.array([100.0, np.nan, 100.0, 400.0])
    t2 = aggregate(book, bp.greeks, spot=S_nan, measure=bp.measure).table("underlying")
    assert np.isnan(t2.display_net["delta_dollars"][0])
    # a scalar spot is fine for a one-underlying book
    assert np.isfinite(aggregate(bk.book_a(), price_snapshot(
        bk.book_a(), bk.snapshot_a(), greeks=True).greeks, spot=100.0,
        measure="Q").table("book").display_net["delta_dollars"]).all()


# ============================================================================ R3-EXP-08

def test_option_expiry_must_agree_with_expiry_at():
    at = np.datetime64("2026-12-18T21:00:00", "us")         # 28 days after AS_OF
    kw = dict(position_id=["x"], instrument_id=["x"], underlying_id="A", quantity=1.0,
              as_of=AS_OF, right="call", strike=100.0, expiry_at=at)
    with pytest.raises(ValueError, match=r"expiry.*expiry_at.*'x'"):
        Book.from_arrays(expiry=2.0, **kw)
    ok = Book.from_arrays(expiry=28.0 / 365.0, **kw)
    assert_close(ok.tau_at(AS_OF)[0], ok.tau_at(AS_OF, tau_source="option.expiry")[0],
                 rtol=1e-15)
    Book.from_arrays(expiry=np.nan, **kw)                     # expiry_at alone is fine
    # an expiry_at already passed at as_of is consistent only with the clipped expiry 0
    past = dict(kw, expiry_at=np.datetime64("2026-11-20T20:00:00", "us"))
    Book.from_arrays(expiry=0.0, **past)
    with pytest.raises(ValueError, match="expiry_at"):
        Book.from_arrays(expiry=0.01, **past)
    # from_rows goes through the same check
    from dlab.core.instruments import Option
    from dlab.data.schemas import BookRow
    row = BookRow(Option("call", 100.0, 2.0, expiry_at=at), 1.0, instrument_id="x",
                  underlying_id="A", as_of=AS_OF, position_id="x")
    with pytest.raises(ValueError, match="expiry_at"):
        Book.from_rows([row])


# ============================================================================ R3-EXP-09

def test_rows_of_one_instrument_must_share_its_terms():
    base = dict(position_id=["f1", "f2"], instrument_id=["X-C-100", "X-C-100"], quantity=1.0,
                as_of=AS_OF, underlying_id="X", right="call", strike=100.0, expiry=0.5)
    two_funds = Book.from_arrays(fund_id=["F1", "F2"], **base)    # same contract, two holders
    assert two_funds.n == 2
    for over, what in ((dict(underlying_id=["X", "Y"]), "underlying_id"),
                       (dict(right=["call", "put"]), "right"),
                       (dict(strike=[100.0, 140.0]), "strike"),
                       (dict(style=["european", "american"]), "style"),
                       (dict(multiplier=[100.0, 10.0]), "multiplier"),
                       (dict(expiry=[0.5, 1.0]), "expiry"),
                       (dict(expiry=[0.5, np.nan],
                             expiry_at=[None, bk.instant_after(AS_OF, 0.5)]), "expiry_at")):
        with pytest.raises(ValueError, match=rf"instrument_id 'X-C-100'.*{what}"):
            Book.from_arrays(**{**base, **over})
    with pytest.raises(ValueError, match=r"instrument_id 'X-C-100'.*kind"):
        Book.from_arrays(position_id=["o", "e"], instrument_id="X-C-100", underlying_id="X",
                         quantity=1.0, as_of=AS_OF, kind=["option", "equity"],
                         right=["call", ""], strike=[100.0, np.nan], expiry=[0.5, np.nan])
    # rows of one instrument at different as_of may carry different year fractions
    at = bk.instant_after(bk.T_THU, 1.0)
    Book.from_arrays(position_id=["a", "b"], instrument_id="X-C-100", underlying_id="X",
                     quantity=1.0, as_of=[bk.T_THU, bk.T_FRI], right="call", strike=100.0,
                     expiry=[1.0, 1.0 - 1.0 / 365.0], expiry_at=at)


def test_translate_reports_conflicting_betas_of_one_underlying():
    b = Book.from_arrays(position_id=["p", "q", "r"], instrument_id=["p", "q", "r"],
                         underlying_id=["A", "A", "B"], quantity=1.0, as_of=AS_OF, kind="equity",
                         style="", beta_u=[1.1, 1.6, 0.9],
                         beta_source=["vendor X 2y", "vendor Y 5y", "vendor X 2y"])
    snap = MarketSnapshot(AS_OF, {"A": 100.0, "B": 50.0}, 0.03, div_yield={"A": 0.0, "B": 0.0})
    tr = translate(b, snap)
    conflicts = tr.diagnostics["beta_conflicts"]
    assert list(conflicts) == ["A"]
    assert conflicts["A"] == [(1.1, "vendor X 2y", "P"), (1.6, "vendor Y 5y", "P")]
    assert tr.diagnostics["n_beta_conflicts"] == 1
    # per-row values are still the per-row betas (contract §1.6 / §4: beta_u is per row)
    assert_close(tr.beta_adjusted_notional, [110.0, 160.0, 45.0], rtol=1e-15)
    same = Book.from_arrays(position_id=["p", "q"], instrument_id=["p", "q"], underlying_id="A",
                            quantity=1.0, as_of=AS_OF, kind="equity", style="", beta_u=1.1,
                            beta_source="vendor X 2y")
    assert translate(same, snap).diagnostics["beta_conflicts"] == {}


def test_fixture_books_satisfy_the_new_book_rules():
    """Every shared fixture book still builds (consistent expiry / expiry_at, instrument terms)."""
    for b in (bk.book_a(), bk.fund_b(), bk.four_leg_book(), bk.four_leg_near_zero_book(),
              bk.hull_book(), bk.infographic_book()[0], bk.events_case().book0,
              bk.events_case().book1, bk.book_a(bk.T_MON), bk.fund_b(bk.T_MON)):
        assert b.n >= 1
    assert bk.fund_b().fund_id.tolist() == ["F1"] * 4 and NO_FUND not in bk.fund_b().fund_id
    assert ConventionSet() == ConventionSet()
    assert math.isfinite(bk.four_leg_near_zero_shares())


def test_exposure_messages_show_plain_values_not_numpy_reprs():
    """R3-EXP-09's plain-value messages hold outside ``book.py`` too: ids and labels taken from
    Book or label arrays print as plain Python strings ('P1'), never as np.str_('P1')."""
    import dataclasses

    from dlab.exposure.scenarios import revalue_grid

    book = _three_row_book()
    S3 = [100.0, 100.0, 50.0]
    bp = price_snapshot(bk.book_a(), bk.snapshot_a(), greeks=True)
    merton = PricingPolicy(by_position={"P1": bk.merton_spec()})
    cases = (
        (lambda: exposure(bk.book_a(), bk.snapshot_a(bk.T_MON)), "(position_id 'P1')"),
        (lambda: aggregate(book, _g(), spot=S3, measure=np.array(["Q", "Q", "traded"])),
         "got 'Q' at position_id 'sA'"),
        (lambda: aggregate(book, _g(), spot=S3, measure="Q",
                           vega_kind=np.array(["sqrt_v0", "", ""])),
         "got 'sqrt_v0' at position_id 'o1'"),
        (lambda: translate_priced(bk.book_a(), dataclasses.replace(
            bp, measure=np.array(["Q", "Q", "Q"])), spot=100.0),
         "got 'Q' at position_id 'P3'"),
        (lambda: revalue_grid(bk.book_a(), bk.snapshot_a(), policy=merton, vol_shocks=[0.01]),
         "position_id 'P1' has vol_basis"),
    )
    for call, want in cases:
        with pytest.raises(ValueError) as exc:
            call()
        text = str(exc.value)
        assert want in text, text
        assert "np." not in text and "numpy" not in text, text
