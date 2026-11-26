"""``dlab.greeks.surfaces.book_surface`` / ``structure_surface``: packages, identities and non-BS engines
(Phase 6 contract §9.1, §9.3 G6, G7, "identities", "non-BS engines"; GS1, GS4, L7, L10, L11, S9, S10).

Golden values: ``dlab.tests._p6_oracle.greeks_ladder`` (``package_greeks`` / ``package_display`` of the
Ticket-A mock with every leg's sigma frozen at the mock skew, sticky strike; own BSM; own display
table), computed in the tests with the structure's own cap strike (the oracle note: rtol 1e-9 needs it).
Comparisons with ``option_surface``, ``exposure.aggregation.aggregate`` and a ``numerical_greeks`` loop
are wiring identities.

Sources: Phase 6 interface contract §0.2 (L7, L10, L11, L13, S9, S10), §0.3 GS1-GS4, §9.1, §9.3;
SPEC_GREEKS §6 A4 (multi-expiry packages); ERRATA DO-17, DO-22, GV-02, HP-28.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.result import GREEK_FIELDS
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.aggregation import aggregate
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy, price_positions
from dlab.greeks import bsm
from dlab.greeks import surfaces as SF
from dlab.greeks.numerical import numerical_greeks
from dlab.greeks.units import ConventionSet
from dlab.structures import fixtures as FX
from dlab.structures.roll import solve_plug
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

M = O.MOCK
N_TICKET = M["contracts"] * M["contract_multiplier"]               # 1,599,700 signed units
RAW_PKG = ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm", "rho", "epsilon",
           "rho_b", "veta", "speed", "zomma", "color", "ultima")
DISPLAY_PKG = ("delta_units", "delta_dollars", "gamma_units", "gamma_pnl_1pct", "vega", "theta",
               "rho", "rho_b", "epsilon", "vanna", "volga", "charm", "veta", "speed", "zomma",
               "color", "ultima")
_ROLL = {}


def _ticket_a():
    """The solved Ticket-A mock structure, its BS-skew pricer and the as_of of its base state."""
    if not _ROLL:
        terms = FX.ticket_a_terms(term_years=1.0)
        pricer = FX.mock_pricers()["bs_skew"]
        roll = solve_plug(terms, pricer)
        _ROLL.update(structure=roll.structure, pricer=pricer, as_of=terms.trade_instant)
    return _ROLL["structure"], _ROLL["pricer"], _ROLL["as_of"]


def _legs(structure):
    return O.ticket_a_legs(plug=float(structure.strikes[3]))


# --------------------------------------------------------------------------------------------- #
# G6 / G7: the Ticket-A package (sticky strike)
# --------------------------------------------------------------------------------------------- #
def test_g6_ticket_a_package_at_the_base_state():
    """G6 (S0 = 745.38, T 1; legs 7.4538 C+ / 745.38 P+ / 670.842 P- / cap C-; leg sigma frozen at
    the mock skew): per-share package V-Greeks Delta 0.546302828, Gamma -0.001732934, vega -147.685,
    theta 30.1229, vanna -0.891195, volga -1572.914, charm 0.101651, and the display values of
    15,997 contracts x 100 (delta dollars 651,402,961.54, gamma P&L 1% -77,009.807, vega -2,362,517.34
    per vol point, theta 132,020.89 per day) equal the oracle (rtol 1e-9)."""
    s, p, as_of = _ticket_a()
    S = np.array([M["spot"], 760.0])
    raw = SF.structure_surface(s, p, as_of=as_of, spot_grid=S, y_axis="tau", y_grid=[1.0],
                               fields=RAW_PKG, kind="raw")
    disp = SF.structure_surface(s, p, as_of=as_of, spot_grid=S, y_axis="tau", y_grid=[1.0],
                                fields=DISPLAY_PKG)
    pk = O.package_greeks(M["spot"], 1.0, _legs(s))
    for f in RAW_PKG:
        assert_close(raw[f].values[0, 0] / N_TICKET, pk[f], rtol=1e-9, label=f)
    want = O.package_display(pk, spot=M["spot"])
    for k in DISPLAY_PKG:
        assert_close(disp[k].values[0, 0], want[k], rtol=1e-9, label=k)
    g = O.GOLDENS["G6"].values
    for k in ("delta_dollars", "gamma_pnl_1pct", "vega", "theta"):     # the stored goldens too
        assert_close(disp[k].values[0, 0], g["display"][k], rtol=1e-8, label=f"golden {k}")
    # the second spot column: sticky strike at S = 760 with the same frozen leg sigmas
    pk760 = O.package_greeks(760.0, 1.0, _legs(s))
    for f in ("delta", "gamma", "vega", "vanna"):
        assert_close(raw[f].values[1, 0] / N_TICKET, pk760[f], rtol=1e-9, label=f"760 {f}")


@pytest.mark.parametrize("cell", ["S0.9_T0.5", "S1.1_T0.5", "S1.0_T1d"])
def test_g7_package_cells_with_frozen_leg_sigmas(cell):
    """G7: the package at (S 670.842, T .5), (S 819.918, T .5) and (S 745.38, T 1/365), every leg's
    sigma frozen (sticky strike, DO-17): raw per-share Greeks and display values (N 1,599,700, default
    ConventionSet) equal the oracle at rtol 1e-9."""
    s, p, as_of = _ticket_a()
    S_grid = np.array([670.842, 745.38, 819.918])
    T_grid = np.array([0.5, 1.0 / DAYS_PER_YEAR])
    S_c, T_c = O.GOLDENS["G7"].setup["cells"][cell]
    i = int(np.argmin(np.abs(S_grid - S_c)))
    j = int(np.argmin(np.abs(T_grid - T_c)))
    raw = SF.structure_surface(s, p, as_of=as_of, spot_grid=S_grid, y_axis="tau", y_grid=T_grid,
                               fields=RAW_PKG, kind="raw")
    disp = SF.structure_surface(s, p, as_of=as_of, spot_grid=S_grid, y_axis="tau", y_grid=T_grid,
                                fields=DISPLAY_PKG)
    pk = O.package_greeks(S_c, T_c, _legs(s))
    for f in RAW_PKG:
        assert_close(raw[f].values[i, j] / N_TICKET, pk[f], rtol=1e-9,
                     atol=1e-9 * abs(pk["vega"]) * 1e-6, label=f)
    want = O.package_display(pk, spot=S_c)
    for k in DISPLAY_PKG:
        assert_close(disp[k].values[i, j], want[k], rtol=1e-9, atol=1e-9, label=k)
    golden = O.GOLDENS["G7"].values[cell]["per_share"]
    for f in ("delta", "gamma", "vega", "theta"):
        assert_close(raw[f].values[i, j] / N_TICKET, golden[f], rtol=1e-8, label=f"golden {f}")


def test_structure_surface_of_a_quote_ladder_carries_the_sticky_strike_label():
    """QL5: through the PackagePricer seam a ladder-priced structure's surfaces carry
    "Q-model:quote_ladder_sticky_strike" (the pricer_spec callable is BS sticky strike at the frozen
    ladder IVs) on the bs_iv basis, at every cell."""
    from dlab.structures.ladder import LadderPricer, QuoteLadder

    K, C = O.ladder_nodes(0.70, 1.50, 0.05)
    pricer = LadderPricer(ladder=QuoteLadder(strikes=K, calls=C, spot=M["spot"], r=M["r"],
                                             q=M["q"], T=M["T"]), name="ladder")
    terms = FX.ticket_a_terms(term_years=1.0)
    s = solve_plug(terms, pricer, bracket=(1.01, 1.50)).structure
    surf = SF.structure_surface(s, pricer, as_of=terms.trade_instant, spot_grid=[700.0, 760.0],
                                y_axis="elapsed", y_grid=[0.0, 0.25], fields=("delta", "vega"))
    for v in surf.values():
        assert v.measure == pricer.measure == "Q-model:quote_ladder_sticky_strike"
        assert v.vol_basis == "bs_iv" and v.vega_kind == "sigma"
        assert v.diagnostics["model_ids"] == (pricer.model_id,)
        assert np.isfinite(v.values).all()


def test_structure_surface_labels_and_sticky_strike_state():
    s, p, as_of = _ticket_a()
    surf = SF.structure_surface(s, p, as_of=as_of, spot_grid=[700.0, 750.0, 800.0],
                                y_axis="elapsed", y_grid=[0.0, 0.25], fields=("delta", "vega"))
    d = surf["delta_dollars"]
    assert d.measure == "Q" and d.measures is None
    assert d.vega_kind == "sigma" and d.vol_basis == "bs_iv" and d.vol_move == "sticky_strike"
    info = d.diagnostics["pricer"]
    assert info["name"] == "bs_skew" and info["model_id"] == p.model_id
    assert info["structure_id"] == s.structure_id
    # sticky strike: each leg keeps the mock-skew sigma of its strike at every cell
    assert_close(d.diagnostics["base_sigma"], O.mock_skew(_legs(s)["strikes"]), rtol=1e-15)
    assert_close(d.diagnostics["signed_units"], s.sides * s.contracts * 100.0, rtol=1e-15)
    pk = O.package_greeks(800.0, 0.75, _legs(s))
    assert_close(surf["vega"].values[2, 1], N_TICKET * pk["vega"] * 0.01, rtol=1e-9)


# --------------------------------------------------------------------------------------------- #
# identities
# --------------------------------------------------------------------------------------------- #
AS_OF = np.datetime64("2026-11-24T21:00", "us")
ALL_RAW = GREEK_FIELDS + ("rho_b",)


def _one_row(right="put", K=95.0, days=90, qty=-3.0, mult=100.0):
    book = Book.from_arrays(position_id=["p"], instrument_id=["X-1"], underlying_id="X",
                            quantity=[qty], multiplier=[mult], as_of=AS_OF, kind="option",
                            right=[right], strike=[K],
                            expiry_at=[AS_OF + np.timedelta64(days, "D")], expiry=np.nan)
    snap = MarketSnapshot(as_of=AS_OF, spot={"X": 100.0}, rate=0.03, div_yield={"X": 0.012},
                          implied_vol={"X-1": 0.27})
    return book, snap


@pytest.mark.parametrize("y_axis, y_grid", [("tau", [0.01, 0.2, 1.5]), ("vol_shift", [-0.1, 0.0, 0.2]),
                                            ("sigma", [0.0, 0.3]), ("sessions", [1.0, 30.0]),
                                            ("elapsed", [0.0, 0.1])])
@pytest.mark.parametrize("right", ["call", "put"])
def test_option_surface_equals_book_surface_on_a_one_row_book(y_axis, y_grid, right):
    """Wiring: the one-row Book surface (price_positions fast path) equals option_surface (bsm on the
    mesh) for every raw field and display key (rtol 1e-12); labels and clamp metadata agree."""
    book, snap = _one_row(right)
    S = np.array([80.0, 95.0, 100.0, 120.0])
    T = 90.0 / DAYS_PER_YEAR
    kw = dict(y_axis=y_axis, y_grid=y_grid)
    b = SF.book_surface(book, snap, spot_grid=S, fields=ALL_RAW, kind="raw", **kw)
    o = SF.option_surface(S, 95.0, T, 0.03, 0.27, 0.012, right, quantity=-3.0, multiplier=100.0,
                          fields=ALL_RAW, kind="raw", **kw)
    for f in ALL_RAW:
        e = o[f].values
        ok = ~np.isnan(e)
        assert np.array_equal(np.isnan(b[f].values), ~ok), f
        assert_close(b[f].values[ok], e[ok], rtol=1e-12, atol=1e-12 * float(np.max(np.abs(e[ok]))),
                     label=f)
        assert b[f].measure == o[f].measure == "Q"
        assert (b[f].tau_clamped == o[f].tau_clamped).all()
        assert dict(b[f].diagnostics["nan_cells"]) == dict(o[f].diagnostics["nan_cells"]), f
    conv = ConventionSet(time_basis=252, futures_multiplier=50.0)
    bd = SF.book_surface(book, snap, spot_grid=S, fields=("delta", "gamma", "charm_futures"),
                         conventions=conv, **kw)
    od = SF.option_surface(S, 95.0, T, 0.03, 0.27, 0.012, right, quantity=-3.0, multiplier=100.0,
                           fields=("delta", "gamma", "charm_futures"), conventions=conv, **kw)
    assert list(bd) == list(od)
    for k in bd:
        e = od[k].values
        ok = ~np.isnan(e)
        assert_close(bd[k].values[ok], e[ok], rtol=1e-12,
                     atol=1e-12 * float(np.max(np.abs(e[ok]))), label=k)
        assert bd[k].units == od[k].units


def test_structure_surface_is_the_sum_of_its_leg_option_surfaces():
    s, p, as_of = _ticket_a()
    S = np.linspace(600.0, 900.0, 7)
    y = [0.0, 0.5, 0.99]
    surf = SF.structure_surface(s, p, as_of=as_of, spot_grid=S, y_axis="elapsed", y_grid=y,
                                fields=("delta", "gamma", "vega", "theta", "vanna", "speed"),
                                kind="raw")
    legs = _legs(s)
    for f in surf:
        tot = 0.0
        for K, w, side, sig in zip(legs["strikes"], legs["rights"], legs["sides"], legs["sigmas"]):
            leg = SF.option_surface(S, K, 1.0, M["r"], sig, M["q"], "call" if w > 0 else "put",
                                    y_axis="elapsed", y_grid=y, quantity=side * M["contracts"],
                                    multiplier=100.0, fields=(f,), kind="raw")
            tot = tot + leg[f].values
        assert_close(surf[f].values, tot, rtol=1e-12, atol=1e-12 * float(np.max(np.abs(tot))),
                     label=f)


def test_book_surface_cells_equal_exposure_aggregate_net():
    """Wiring at 3 cells: the book surface (raw and display) equals ``exposure.aggregation.aggregate``
    net at the book level of the same cell's price_positions Greeks (rtol 1e-12)."""
    days = (30, 90, 90)
    book = Book.from_arrays(position_id=["a", "b", "c", "eq"],
                            instrument_id=["X-30-C", "X-90-P", "X-90-C", "X"],
                            underlying_id="X", quantity=[5.0, -2.0, 3.0, 40.0], as_of=AS_OF,
                            kind=["option"] * 3 + ["equity"], right=["call", "put", "call", ""],
                            style=["european"] * 3 + [""], strike=[100.0, 90.0, 110.0, np.nan],
                            expiry_at=[AS_OF + np.timedelta64(d, "D") for d in days] + [None],
                            expiry=np.nan, multiplier=[100.0, 100.0, 100.0, 1.0])
    snap = MarketSnapshot(as_of=AS_OF, spot={"X": 100.0}, rate=0.02, div_yield={"X": 0.01},
                          implied_vol={"X-30-C": 0.22, "X-90-P": 0.3, "X-90-C": 0.2})
    conv = ConventionSet(gamma="cash_1pct")
    S = np.array([85.0, 100.0, 115.0])
    h = np.array([0.0, 5.0 / DAYS_PER_YEAR])
    fields = ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm")
    raw = SF.book_surface(book, snap, spot_grid=S, y_axis="elapsed", y_grid=h, fields=fields,
                          kind="raw", order_check=None) if False else \
        SF.book_surface(book, snap, spot_grid=S, y_axis="elapsed", y_grid=h, fields=fields,
                        kind="raw")
    disp = SF.book_surface(book, snap, spot_grid=S, y_axis="elapsed", y_grid=h,
                           fields=("delta", "gamma", "vega", "theta", "charm"), conventions=conv)
    assert raw["delta"].measures == {"values": ("Q", "traded")} and raw["delta"].measure is None
    tau0 = np.array([30.0, 90.0, 90.0]) / DAYS_PER_YEAR
    for i, j in ((0, 0), (1, 1), (2, 0)):
        tau = np.r_[tau0 - h[j], np.nan]
        sig = np.array([0.22, 0.3, 0.2, np.nan])
        q = np.array([0.01, 0.01, 0.01, np.nan])
        bp = price_positions(book, S=S[i], tau=tau, r=0.02, sigma=sig, q=q, greeks=True, order=2)
        ex = aggregate(book, bp.greeks, spot=S[i], measure=bp.measure, vol_basis=bp.vol_basis,
                       levels={"book": ()}, conventions=conv)
        t = ex.tables["book"]
        for f in fields:
            assert_close(raw[f].values[i, j], float(t.raw_net[f][0]), rtol=1e-12, label=f)
        for k in disp:
            assert_close(disp[k].values[i, j], float(t.display_net[k][0]), rtol=1e-12, label=k)


def test_display_is_linear_in_book_quantity_and_equity_adds_its_delta():
    book, snap = _one_row("call", 100.0, 60, 2.0)
    S = np.array([90.0, 110.0])
    one = SF.book_surface(book, snap, spot_grid=S, y_axis="vol_shift", y_grid=[0.0],
                          fields=("delta", "vega", "theta"))
    three = SF.book_surface(book.with_quantity([6.0]), snap, spot_grid=S, y_axis="vol_shift",
                            y_grid=[0.0], fields=("delta", "vega", "theta"))
    for k in one:
        assert_close(three[k].values, 3.0 * one[k].values, rtol=1e-14, label=k)
    eq = Book.from_arrays(position_id=["p", "e"], instrument_id=["X-1", "X"], underlying_id="X",
                          quantity=[2.0, 25.0], as_of=AS_OF, kind=["option", "equity"],
                          right=["call", ""], style=["european", ""], strike=[100.0, np.nan],
                          expiry_at=[AS_OF + np.timedelta64(60, "D"), None], expiry=np.nan,
                          multiplier=[100.0, 1.0])
    raw = SF.book_surface(eq, snap, spot_grid=S, y_axis="vol_shift", y_grid=[0.0],
                          fields=("delta", "gamma", "vega"), kind="raw")
    base = SF.book_surface(book, snap, spot_grid=S, y_axis="vol_shift", y_grid=[0.0],
                           fields=("delta", "gamma", "vega"), kind="raw")
    assert_close(raw["delta"].values, base["delta"].values + 25.0, rtol=1e-14)
    assert_close(raw["gamma"].values, base["gamma"].values, rtol=1e-14)
    assert raw["delta"].measures == {"values": ("Q", "traded")}


# --------------------------------------------------------------------------------------------- #
# non-BS engines, engine failures, guards
# --------------------------------------------------------------------------------------------- #
MERTON_PARAMS = {"sigma": 0.15, "lam": 0.5, "mu_j": -0.08, "delta": 0.15}


def test_merton_smoke_surface_equals_a_numerical_greeks_loop():
    """Non-BS engine (5 x 5 smoke): a one-row Merton Book (numerical Greeks) equals a per-cell
    ``numerical_greeks('merton', ...)`` loop at rtol 1e-10; labels Q-model:merton on the Merton
    diffusion-sigma basis; the model-parameter vol is constant over the S and tau axes."""
    book, snap = _one_row("put", 100.0, 180, 1.0, 1.0)
    pol = PricingPolicy(european=PricerSpec("merton", params=MERTON_PARAMS, greeks="numerical"))
    S = np.linspace(80.0, 120.0, 5)
    taus = np.array([0.05, 0.2, 0.5, 1.0, 2.0])
    fields = ("delta", "gamma", "vega", "theta")
    surf = SF.book_surface(book, snap, spot_grid=S, y_axis="tau", y_grid=taus, fields=fields,
                           kind="raw", policy=pol)
    kw = {k: v for k, v in MERTON_PARAMS.items() if k != "sigma"}
    for i, s in enumerate(S):
        for j, t in enumerate(taus):
            gv = numerical_greeks("merton", np.array([s]), np.array([100.0]), np.array([t]),
                                  np.array([0.03]), np.array([0.15]), np.array([0.012]), "put",
                                  style="european", names=fields, model_kwargs=kw)
            for f in fields:
                assert_close(surf[f].values[i, j], float(np.asarray(getattr(gv, f)).ravel()[0]),
                             rtol=1e-10, atol=1e-13, label=f"{f}[{i},{j}]")
    v = surf["vega"]
    assert v.measure == "Q-model:merton" and v.vol_basis == "model:merton:sigma"
    assert v.vega_kind == "sigma" and "model:merton:sigma" in v.units
    assert v.diagnostics["model_ids"] == ("merton",)
    assert_close(v.diagnostics["base_sigma"], [0.15], rtol=1e-15)


def _toy(S, K, T, r, sigma, q, right, *, cap):
    S = np.asarray(S, dtype=float)
    if np.any(S > cap):
        raise ValueError(f"toy engine: S above {cap}")
    return bsm.price(S, K, T, r, sigma, q, right).price


def test_engine_errors_become_nan_cells_with_a_reason():
    book, snap = _one_row("call", 100.0, 60, 1.0)
    pol = PricingPolicy(european=PricerSpec(_toy, params={"cap": 120.0}, model_id="toy",
                                            measure="Q-model:toy"))
    S = np.array([90.0, 100.0, 130.0])
    surf = SF.book_surface(book, snap, spot_grid=S, y_axis="vol_shift", y_grid=[0.0, 0.05],
                           fields=("delta",), kind="raw", policy=pol)["delta"]
    assert np.isnan(surf.values[2]).all() and np.isfinite(surf.values[:2]).all()
    assert dict(surf.diagnostics["nan_cells"]) == {"engine_error": 2}
    assert surf.diagnostics["n_engine_errors"] >= 2
    pid, cell, msg = surf.diagnostics["engine_errors"][0]
    assert pid == "p" and cell[0] == 2 and "toy engine" in msg
    assert surf.measure == "Q-model:toy"
    ref = bsm.price(S[:2], 100.0, 60.0 / DAYS_PER_YEAR, 0.03, 0.27, 0.012, "call", greeks=True)
    assert_close(surf.values[:2, 0], ref.greeks.delta * 100.0, rtol=1e-6)


def test_missing_engine_greeks_are_nan_with_a_reason():
    """A spec with greeks='analytic' whose engine has no vanna leaves the field NaN, recorded as
    greeks_missing (never a silent zero)."""
    book, snap = _one_row("call", 100.0, 60, 1.0)
    pol = PricingPolicy(european=PricerSpec("merton", params=MERTON_PARAMS, greeks="analytic"))
    surf = SF.book_surface(book, snap, spot_grid=[90.0, 100.0], y_axis="elapsed", y_grid=[0.0],
                           fields=("delta", "vanna"), kind="raw", policy=pol)
    assert np.isfinite(surf["delta"].values).all()
    assert np.isnan(surf["vanna"].values).all()
    assert dict(surf["vanna"].diagnostics["nan_cells"]) == {"greeks_missing": 2}
    na = surf["vanna"].diagnostics["not_applicable"]
    assert any(d["field"] == "vanna" and tuple(d["positions"]) == ("p",) for d in na)


def test_stale_tau_policy_keys_and_expired_rows_raise():
    """L7: a row priced at a stored year fraction on a snapshot at another as_of raises (the shared
    guard of ``snapshot_states``); a policy key that routes no option row raises naming policy; an
    expired row (tau < 0) raises naming tau."""
    stale = Book.from_arrays(position_id=["p"], instrument_id=["X-1"], underlying_id="X",
                             quantity=[1.0], as_of=AS_OF - np.timedelta64(1, "D"), kind="option",
                             right=["call"], strike=[100.0], expiry=[0.25])
    snap = MarketSnapshot(as_of=AS_OF, spot={"X": 100.0}, rate=0.03, div_yield={"X": 0.0},
                          implied_vol={"X-1": 0.2})
    with pytest.raises(ValueError):
        SF.book_surface(stale, snap, spot_grid=[90.0, 100.0], y_axis="vol_shift", y_grid=[0.0])
    book, snap = _one_row()
    pol = PricingPolicy(by_position={"nope": PricerSpec("black_scholes")})
    with pytest.raises(ValueError, match="policy"):
        SF.book_surface(book, snap, spot_grid=[90.0, 100.0], y_axis="tau", y_grid=[0.1],
                        policy=pol)
    late = MarketSnapshot(as_of=AS_OF + np.timedelta64(100, "D"), spot={"X": 100.0}, rate=0.03,
                          div_yield={"X": 0.0}, implied_vol={"X-1": 0.2})
    with pytest.raises(ValueError, match=r"(^|[^\w.])tau\b"):
        SF.book_surface(book, late, spot_grid=[90.0, 100.0], y_axis="vol_shift", y_grid=[0.0])


def test_vol_shift_of_zero_runs_on_model_parameter_rows():
    """A spot-only vol_shift column (dv = 0 exactly) is allowed on a Merton row (L11 refuses dv != 0)."""
    book, snap = _one_row("call", 100.0, 60, 1.0)
    pol = PricingPolicy(european=PricerSpec("merton", params=MERTON_PARAMS))
    surf = SF.book_surface(book, snap, spot_grid=[90.0, 100.0], y_axis="vol_shift", y_grid=[0.0],
                           fields=("delta",), kind="raw", policy=pol)["delta"]
    assert np.isfinite(surf.values).all() and surf.measure == "Q-model:merton"


def test_seed_and_chunking_are_recorded():
    book, snap = _one_row()
    surf = SF.book_surface(book, snap, spot_grid=[90.0, 100.0], y_axis="tau", y_grid=[0.1],
                           fields=("delta",), seed=123)["delta_units"]
    assert surf.diagnostics["seed"] == 123 and surf.diagnostics["crn"] is True
    assert surf.diagnostics["n_chunks"] == 1
    with pytest.raises(ValueError, match="seed"):
        SF.book_surface(book, snap, spot_grid=[90.0, 100.0], y_axis="tau", y_grid=[0.1],
                        seed=-1)
