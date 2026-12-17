"""``dlab.structures.scenarios``: the T3 spot x vol P&L grid of a structure (Phase 4 interface
contract §9; gate G5, scenarios part).

Goldens come from ``dlab.tests._p4_oracle`` (independent closed forms: ``t3_grid``, ``bs``,
``package_greeks``, ``merton_series``, ``heston_lewis``, ``crr``, ``fdm``, ``sleeve``, ``nav_T``),
from its constants (``T3_PNL``, ``T3_BASE_VALUE_USD``) or from integer-day arithmetic (60/365,
307/365); never from ``dlab.structures``. Tests that compare the grid with the Phase 3
``revalue_grid`` it wraps are wiring tests (``test_wiring_*``), paired with the oracle checks
here.

T3 reading (ERRATA DO-25): the tests pin cell values and the row ordering (up-vol loses in every
spot row: the package is short vega at every T3 spot), never corner signs from the SPEC §4 prose
("down-spot/up-vol is where the long puts work" is false under the F5 marks).

Sources: contract §0.3 S3, S9, §0.5, §2.3, §9; SPEC_DEFINED_OUTCOME_STRUCTURES §4 T3, §5.2
scenarios.py; catalog DO.C12; Phase 3 contract §3, L11; ERRATA DO-17, DO-25, HP-28.
"""
from __future__ import annotations

import dataclasses
import math
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core.result import validate_measure
from dlab.exposure.pricing import PricerSpec
from dlab.exposure.scenarios import GridResult, revalue_grid
from dlab.models import heston
from dlab.structures import _schema as S
from dlab.structures import bridge as B
from dlab.structures import scenarios as SC
from dlab.structures.definitions import SetStructure
from dlab.structures.fixtures import f5_skew
from dlab.structures.mark import mark_structure
from dlab.structures.marks import FlatVol
from dlab.structures.pricing import (
    BSMarksPricer,
    FDMPricer,
    HestonPricer,
    LatticePricer,
    MertonPricer,
)
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P
from dlab.tests._helpers import assert_close

TB, F5, MOCK = O.TICKET_B, O.F5, O.MOCK
M = O.CONTRACT_MULTIPLIER
N_B = TB["contracts"] * M                                         # 20,600 share-equivalents
UNITS_B = tuple(side * N_B for side in TB["sides"])               # signed N_i per leg
T_F5 = 307 / 365                                                  # integer-day arithmetic
T_ELAPSED = 60 / 365
F5_AS_OF = np.datetime64("2026-07-18T20:00", "us")
TRADE_AS_OF = np.datetime64("2026-05-19T20:00", "us")
#: gross base value sum_i |N_i V_i| (USD), from the oracle leg values: the centre-cell scale
GROSS_B = math.fsum(abs(n * v) for n, v in zip(UNITS_B, O.F5_LEG_VALUES))
NUMERIC_FIELDS = ("spot_shocks", "vol_shocks", "horizon", "options_pnl_usd", "sleeve_pnl_usd",
                  "nav_pnl_usd", "base_options_value_usd")


# --------------------------------------------------------------------------------------------- #
# oracle helpers (independent closed forms; inputs only from the oracle's own constants)
# --------------------------------------------------------------------------------------------- #
def f5_sigmas(T: float = T_F5) -> list[float]:
    """Sticky-strike leg sigmas: the F5 skew with F frozen at 745.38 e^{(r - q) T}."""
    k = F5["skew"]
    F = O.forward(F5["spot"], F5["r"], F5["q"], T)
    return [O.skew(K, k["atm"], k["slope"], k["floor"], F) for K in TB["strikes"]]


def oracle_value_usd(price_fn, S: float) -> float:
    """sum_i N_i price_fn(S, K_i, right_i, sigma_i) in USD (math.fsum)."""
    return math.fsum(n * price_fn(S, K, cp, s)
                     for n, K, cp, s in zip(UNITS_B, TB["strikes"], TB["rights"], f5_sigmas()))


def oracle_t3(**kw):
    """``_p4_oracle.t3_grid`` for Ticket B at the F5 market (T = 307/365)."""
    args = dict(contracts=TB["contracts"], spot=F5["spot"], T=T_F5, r=F5["r"], q=F5["q"],
                sigmas=f5_sigmas(), spot_shocks=S.T3_SPOT_SHOCKS, vol_shocks=S.T3_VOL_SHOCKS)
    args.update(kw)
    return O.t3_grid(TB["strikes"], TB["rights"], TB["sides"], **args)


def f5_market(T: float | None = None) -> dict:
    return {"spot": F5["spot"], "r": F5["r"], "q": F5["q"],
            "T": P.f5_pricer().T if T is None else T}


def merton_f5() -> MertonPricer:
    me = MOCK["merton"]
    sd = O.variance_matched_sigma(0.16, lam=me["lam"], mu_j=me["mu_j"], delta=me["delta"])
    return MertonPricer(**f5_market(), sigma=sd, lam=me["lam"], mu_j=me["mu_j"],
                        delta=me["delta"], name="merton_f5")


def heston_f5() -> HestonPricer:
    return HestonPricer(**f5_market(), **MOCK["heston"], name="heston_f5")


@pytest.fixture(scope="module")
def tb() -> SetStructure:
    return P.ticket_b()


@pytest.fixture(scope="module")
def f5p():
    return P.f5_pricer()


@pytest.fixture(scope="module")
def t3(tb, f5p) -> SC.StructureGrid:
    """The T3 grid: Ticket B at the F5 valuation, default (T3) shocks."""
    return SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION)


# --------------------------------------------------------------------------------------------- #
# T3 values (DERIVED golden; independent closed form)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_t3_grid_matches_independent_closed_form(t3):
    """SPEC §4 T3, approximate replication (inferred F5 r, q, slope, floor and F; the spec states
    no numbers, so the golden is DERIVED: ``_p4_oracle.t3_grid`` and its constant T3_PNL).
    Rows ds = -10/-5/-2/0/+2/+5/+10%, columns dv = -3/0/+3 vol points; rtol 1e-10 (the centre
    cell, exactly 0 in the oracle, by the 1e-12 x gross bound)."""
    golden = np.array(O.T3_PNL)
    assert t3.options_pnl_usd.shape == (7, 3)
    assert_close(t3.options_pnl_usd, golden, rtol=1e-10, atol=1e-12 * GROSS_B, label="T3 const")
    runtime = oracle_t3()["pnl"]
    assert_close(t3.options_pnl_usd, runtime, rtol=1e-10, atol=1e-12 * GROSS_B,
                 label="T3 runtime oracle")
    # printed cells of the contract table (2 dp)
    assert_close(t3.options_pnl_usd[0], [-926618.38, -962191.94, -1015302.64], atol=0.006)
    assert_close(t3.options_pnl_usd[6], [911988.44, 797387.20, 677722.43], atol=0.006)
    assert_close(t3.spot_shocks, S.T3_SPOT_SHOCKS, rtol=1e-15)
    assert_close(t3.vol_shocks, S.T3_VOL_SHOCKS, rtol=1e-15, atol=1e-300)
    assert_close(t3.horizon, 0.0, atol=1e-300)


def test_t3_centre_cell_is_zero(t3):
    """ds = 0, dv = 0 (index [3, 1]): |pnl| <= 1e-12 x sum_i |N_i V_i| (oracle leg values)."""
    assert abs(t3.options_pnl_usd[3, 1]) <= 1e-12 * GROSS_B
    assert abs(t3.nav_pnl_usd[3, 1]) <= 1e-12 * GROSS_B


def test_t3_row_ordering_short_vega_every_spot(t3):
    """ERRATA DO-25: P&L(dv = -3) > P&L(0) > P&L(+3) in every spot row, including down-spot.
    No corner-sign assertion from the SPEC prose (whose down-spot/up-vol reading is wrong)."""
    pnl = t3.options_pnl_usd
    assert np.all(pnl[:, 0] > pnl[:, 1]), pnl
    assert np.all(pnl[:, 1] > pnl[:, 2]), pnl
    # the same ordering holds in the oracle (so the test pins behaviour, not an artefact)
    o = np.array(O.T3_PNL)
    assert np.all(o[:, 0] > o[:, 1]) and np.all(o[:, 1] > o[:, 2])


def test_do25_package_vega_from_the_grid_is_negative_at_every_spot(tb, f5p):
    """ERRATA DO-25 evidence through the grid's own vol mechanics: a central difference in dv
    (sticky-strike parallel shift of every leg's sigma) gives the package vega per share per
    1.00 sigma, -70.94 / -67.78 / -93.37 / -140.45 / -188.49 at ds = -10 / -5 / 0 / +5 / +10%
    (oracle ``package_greeks`` at the shocked spot, sigmas frozen; rtol 1e-6)."""
    h = 1e-5
    ds = (-0.10, -0.05, 0.0, 0.05, 0.10)
    g = SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, spot_shocks=ds,
                                   vol_shocks=(-h, 0.0, h), taylor_level="none")
    vega = (g.options_pnl_usd[:, 2] - g.options_pnl_usd[:, 0]) / (2.0 * h * N_B)
    oracle = [O.package_greeks(F5["spot"] * (1.0 + d), TB["strikes"], TB["rights"], TB["sides"],
                               T_F5, F5["r"], F5["q"], f5_sigmas())["vega"] for d in ds]
    assert_close(vega, oracle, rtol=1e-6, label="package vega by FD of the grid")
    assert_close(vega, [-70.94, -67.78, -93.37, -140.45, -188.49], atol=0.006)
    assert np.all(vega < 0.0)


# --------------------------------------------------------------------------------------------- #
# point-in-time clock (revision-2 blocker regression)
# --------------------------------------------------------------------------------------------- #
def test_point_in_time_t_elapsed_equals_valuation(tb, f5p, t3):
    """grid(t_elapsed = 60/365) == grid(valuation = 2026-07-18) cell by cell (rtol 1e-14), both
    stamped at 2026-07-18T20:00 (never the trade instant), and the base options value is the F5
    options NAV 15,275,066.13 (oracle; a book stamped at the trade instant would give
    15,183,278.87)."""
    gt = SC.structure_scenario_grid(tb, f5p, t_elapsed=T_ELAPSED)
    assert_close(gt.options_pnl_usd, t3.options_pnl_usd, rtol=1e-14, atol=1e-14 * GROSS_B)
    assert_close(gt.nav_pnl_usd, t3.nav_pnl_usd, rtol=1e-14, atol=1e-14 * GROSS_B)
    assert_close(gt.base_options_value_usd, t3.base_options_value_usd, rtol=1e-14)
    for g in (gt, t3):
        assert g.diagnostics["as_of"] == F5_AS_OF
        assert g.grid.diagnostics["as_of"] == F5_AS_OF
        assert_close(g.base_options_value_usd, O.T3_BASE_VALUE_USD, rtol=1e-12)
        assert abs(g.base_options_value_usd / O.T3_BASE_VALUE_USD_STAMPED_AT_TRADE - 1.0) > 1e-3
        assert_close(g.diagnostics["T_remaining"], T_F5, rtol=1e-12)
        assert_close(g.diagnostics["t_elapsed"], T_ELAPSED, rtol=1e-12)
    assert gt.diagnostics["valuation"] is None
    assert t3.diagnostics["valuation"] == F5_AS_OF


def test_base_value_equals_mark_options_nav(tb, f5p, t3):
    """grid.base_options_value_usd == mark_structure(...).options_nav_usd (rtol 1e-12): the grid
    and the mark price the same Book at the same instant (wiring across B4 and B5; the golden is
    T3_BASE_VALUE_USD, asserted above)."""
    mk = mark_structure(tb, f5p, valuation=P.F5_VALUATION)
    assert_close(t3.base_options_value_usd, mk.options_nav_usd, rtol=1e-12)
    mk_t = mark_structure(tb, f5p, t_elapsed=T_ELAPSED)
    assert_close(t3.base_options_value_usd, mk_t.options_nav_usd, rtol=1e-12)


def test_term_years_clock(tb):
    """A term-years copy of Ticket B (T_term 1.0) at t_elapsed 0.25 with a pricer at T 0.75: the
    book carries expiry = T (tau source "option.expiry") at as_of = trade + 0.25 y, and the grid
    equals the oracle at T 0.75 with the F5 skew re-anchored at that T (rtol 1e-10)."""
    s = dataclasses.replace(tb, term_years=1.0)
    p = BSMarksPricer(spot=F5["spot"], r=F5["r"], q=F5["q"], T=0.75, marks=f5_skew(0.75))
    g = SC.structure_scenario_grid(s, p, t_elapsed=0.25)
    o = oracle_t3(T=0.75, sigmas=f5_sigmas(0.75))
    assert_close(g.options_pnl_usd, o["pnl"], rtol=1e-10, atol=1e-12 * abs(o["base_value"]))
    assert_close(g.base_options_value_usd, o["base_value"], rtol=1e-12)
    assert g.diagnostics["clock"] == "term_years"
    assert set(g.diagnostics["tau_source"]) == {"option.expiry"}
    # 0.25 y = 91.25 days after 2026-05-19T20:00
    assert g.diagnostics["as_of"] == np.datetime64("2026-08-19T02:00", "us")


def test_at_expiry_grid_is_the_payoff_difference(tb, f5p):
    """Valuation at the expiry date with the pricer at T = 0: every cell is the contractual payoff
    difference sum_i N_i [payoff_i(S(1 + ds)) - payoff_i(S)] (oracle nav_T; Q-model-free closed
    form), atol 1e-12 x gross."""
    p0 = f5p.with_market(T=0.0)
    g = SC.structure_scenario_grid(tb, p0, valuation="2027-05-21", vol_shocks=(0.0,))
    S0 = F5["spot"]
    pay0 = O.nav_T(S0, TB["strikes"], TB["rights"], TB["sides"], 0.0)
    o = [N_B * (O.nav_T(S0 * (1.0 + d), TB["strikes"], TB["rights"], TB["sides"], 0.0) - pay0)
         for d in S.T3_SPOT_SHOCKS]
    assert_close(g.options_pnl_usd[:, 0], o, atol=1e-12 * GROSS_B)
    assert_close(g.diagnostics["T_remaining"], 0.0, atol=1e-12)


# --------------------------------------------------------------------------------------------- #
# wiring and labels
# --------------------------------------------------------------------------------------------- #
def test_wiring_grid_equals_direct_revalue_grid(tb, f5p, t3):
    """Wiring test (not a golden; the T3 values above are): the structure grid equals the Phase 3
    ``revalue_grid`` called directly on the same book and snapshot (rtol 1e-14), and its
    options P&L is grid.pnl."""
    book = B.structure_book(tb, as_of=F5_AS_OF, T=f5p.T)
    snap = B.structure_snapshot(tb, f5p, as_of=F5_AS_OF)
    direct = revalue_grid(book, snap, spot_shocks=S.T3_SPOT_SHOCKS, vol_shocks=S.T3_VOL_SHOCKS,
                          policy=B.structure_policy(f5p))
    assert isinstance(t3.grid, GridResult)
    for name in ("pnl", "taylor", "error"):
        assert_close(getattr(t3.grid, name), getattr(direct, name), rtol=1e-14,
                     atol=1e-14 * GROSS_B, label=name)
    assert_close(t3.options_pnl_usd, direct.pnl, rtol=1e-14, atol=1e-14 * GROSS_B)
    assert_close(t3.base_options_value_usd, direct.base_value, rtol=1e-14)
    assert t3.grid.taylor_level == "B"
    assert t3.grid.measures == ("Q",)


def test_labels_units_and_result_type(t3, f5p):
    """vol_move "sticky_strike", forward "frozen"; measures options (pricer,), sleeve
    ("traded",), nav (pricer, "traded") and one entry per value field; no P label; a units text
    for every numeric field; eq=False; read-only arrays; Python float scalars."""
    assert t3.vol_move == "sticky_strike" == S.VOL_MOVE
    assert t3.forward == "frozen"
    m = t3.measures
    assert m["options"] == (f5p.measure,) == ("Q",)
    assert m["sleeve"] == ("traded",)
    assert m["nav"] == (f5p.measure, "traded")
    assert m["options_pnl_usd"] == m["base_options_value_usd"] == m["grid"] == ("Q",)
    assert m["sleeve_pnl_usd"] == ("traded",)
    assert m["nav_pnl_usd"] == ("Q", "traded")
    fields = {f.name for f in dataclasses.fields(SC.StructureGrid)}
    for key, labels in m.items():
        assert key in fields or key in ("options", "sleeve", "nav"), key
        for lab in labels:
            assert validate_measure(lab) == lab and not lab.startswith("P")
    assert not hasattr(t3, "measure")
    for name in NUMERIC_FIELDS + ("grid", "options", "sleeve", "nav"):
        assert isinstance(t3.units.get(name), str) and t3.units[name], name
    assert isinstance(t3.units, MappingProxyType)
    assert isinstance(t3.measures, MappingProxyType)
    assert isinstance(t3.diagnostics, MappingProxyType)
    assert SC.StructureGrid.__eq__ is object.__eq__                # eq=False
    assert (t3 == t3) and not (t3 == object())
    for name in ("spot_shocks", "vol_shocks", "options_pnl_usd", "nav_pnl_usd"):
        a = getattr(t3, name)
        assert isinstance(a, np.ndarray) and a.dtype == np.float64 and not a.flags.writeable
    for name in ("horizon", "sleeve_pnl_usd", "base_options_value_usd"):
        assert type(getattr(t3, name)) is float, name
    with pytest.raises(dataclasses.FrozenInstanceError):
        t3.horizon = 1.0                                           # type: ignore[misc]


def test_model_pricer_labels_carry_the_model_measure(tb):
    """A Merton spot-only grid labels options (Q-model:merton,) and nav (Q-model:merton,
    "traded"); the Phase 3 grid reports the same measure."""
    g = SC.structure_scenario_grid(tb, merton_f5(), valuation=P.F5_VALUATION,
                                   vol_shocks=(0.0,), taylor_level="none")
    assert g.measures["options"] == ("Q-model:merton",)
    assert g.measures["nav"] == ("Q-model:merton", "traded")
    assert g.grid.measures == ("Q-model:merton",)
    assert g.diagnostics["vol_basis"] == "model:merton:sigma"
    assert all(math.isnan(x) for x in g.diagnostics["leg_sigmas"])


def test_diagnostics_record_the_clock_pricer_sleeve_and_deep_leg(t3, f5p):
    d = t3.diagnostics
    assert d["pricer_name"] == f5p.name and d["pricer_kind"] == "model"
    assert d["model_id"] == "black_scholes" and d["vega_kind"] == "sigma"
    assert d["vol_basis"] == "bs_iv" and d["measure"] == "Q"
    assert d["clock"] == "dates" and d["taylor_level"] == "B"
    assert_close(d["T_term"], 367 / 365, rtol=1e-12)
    assert_close(d["leg_sigmas"], O.F5_SIGMAS, rtol=1e-12)
    assert_close(d["units_per_leg"], UNITS_B, rtol=1e-15)
    assert d["structure_id"] == "FMAY" and d["contracts"] == TB["contracts"]
    assert d["sleeve_rate_source"] == "pricing_rate"
    assert_close(d["sleeve_rate"], F5["r"], rtol=1e-15)
    assert_close(d["sleeve_per_share"], O.TICKET_B_SLEEVE_60D, rtol=1e-12)
    assert d["deep_leg"]["reference"] == "bs_closed_form"
    assert d["deep_leg_ok"] is True and d["deep_leg"]["ok"] is True
    assert set(d["tau_source"]) == {"expiry_at"}


# --------------------------------------------------------------------------------------------- #
# horizon and the cash sleeve (D7)
# --------------------------------------------------------------------------------------------- #
def test_horizon_one_day_sleeve_and_nav(tb, f5p):
    """horizon = 1 day: sleeve P&L = (sleeve(61/365) - sleeve(60/365)) x 20,600 (oracle, atol 8 eps
    of the sleeve level); options P&L = sum_i N_i [V_i(S', sigma_i + dv, 306/365) - V_i(S, sigma_i, 307/365)]
    (oracle closed form, rtol 1e-10); nav = options + sleeve in every cell."""
    k = 1
    h = k / 365
    g = SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, horizon=h)
    ref, m, r = TB["reference"], TB["multiplier"], F5["r"]
    sleeve = (O.sleeve(ref, m, 61 / 365, r) - O.sleeve(ref, m, 60 / 365, r)) * N_B
    # one day's accrual (1.2e-4 of the level) is a difference of two levels: 1 ulp of 8.21 x 20,600 = 3.7e-11 USD;
    # 2 ulp (7.3e-11) measured under 1-ulp noise on np.exp, tolerance 3.0e-10
    assert_close(g.sleeve_pnl_usd, sleeve, atol=8.0 * np.finfo(float).eps * O.sleeve(ref, m, 60 / 365, r) * N_B)
    assert g.sleeve_pnl_usd > 0.0
    assert_close(g.nav_pnl_usd, g.options_pnl_usd + g.sleeve_pnl_usd, rtol=1e-15,
                 atol=1e-15 * GROSS_B)
    sig = f5_sigmas()

    def value(S, dv, T):
        return math.fsum(n * O.bs(S, K, T, F5["r"], F5["q"], s + dv, cp)
                         for n, K, cp, s in zip(UNITS_B, TB["strikes"], TB["rights"], sig))

    base = value(F5["spot"], 0.0, T_F5)
    o = [[value(F5["spot"] * (1.0 + d), dv, (307 - k) / 365) - base for dv in S.T3_VOL_SHOCKS]
         for d in S.T3_SPOT_SHOCKS]
    assert_close(g.options_pnl_usd, o, rtol=1e-10, atol=1e-12 * GROSS_B)
    assert_close(g.horizon, h, rtol=1e-15)
    assert_close(g.diagnostics["sleeve_per_share_at_horizon"], O.sleeve(ref, m, 61 / 365, r),
                 rtol=1e-12)


def test_horizon_zero_books_no_sleeve(t3):
    assert_close(t3.sleeve_pnl_usd, 0.0, atol=1e-300)
    assert_close(t3.nav_pnl_usd, t3.options_pnl_usd, rtol=1e-15, atol=1e-300)


def test_horizon_sleeve_rate_from_terms_and_expense_drag(tb, f5p):
    """sleeve_rate on the structure wins over the pricing rate (source "terms"); the expense
    drag reduces growth to e^{(r_s - e) t}; sleeve_rate 0 and e 0 accrue nothing."""
    h = 5 / 365
    ref, m = TB["reference"], TB["multiplier"]
    s1 = dataclasses.replace(tb, sleeve_rate=0.03, expense_rate=0.01)
    g1 = SC.structure_scenario_grid(s1, f5p, valuation=P.F5_VALUATION, horizon=h,
                                    taylor_level="none")
    want = (O.sleeve(ref, m, 65 / 365, 0.03, 0.01) - O.sleeve(ref, m, 60 / 365, 0.03, 0.01)) * N_B
    assert_close(g1.sleeve_pnl_usd, want, rtol=1e-12)
    assert g1.diagnostics["sleeve_rate_source"] == "terms"
    assert_close(g1.diagnostics["sleeve_rate"], 0.03, rtol=1e-15)
    assert_close(g1.diagnostics["expense_rate"], 0.01, rtol=1e-15)
    s0 = dataclasses.replace(tb, sleeve_rate=0.0)
    g0 = SC.structure_scenario_grid(s0, f5p, valuation=P.F5_VALUATION, horizon=h,
                                    taylor_level="none")
    assert_close(g0.sleeve_pnl_usd, 0.0, atol=1e-12)
    # the options grid does not depend on the sleeve
    assert_close(g0.options_pnl_usd, g1.options_pnl_usd, rtol=1e-15, atol=1e-15 * GROSS_B)


@pytest.mark.parametrize("bad", [-1e-3, math.nan, math.inf, True, "1d", None])
def test_horizon_validation(tb, f5p, bad):
    with pytest.raises(ValueError, match="horizon"):
        SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, horizon=bad)


def test_horizon_beyond_expiry_raises(tb, f5p):
    with pytest.raises(ValueError, match="horizon"):
        SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, horizon=T_F5 + 1e-6)


# --------------------------------------------------------------------------------------------- #
# engines: model-parameter pricers are spot-only (L11); bs_iv engines take vol shocks
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("make, basis", [(merton_f5, "model:merton:sigma"),
                                         (heston_f5, "model:heston:sqrt_v0")])
def test_model_engines_refuse_vol_shocks(tb, make, basis):
    """Phase 3 L11 / ERRATA HP-28: a vol shock on a model-parameter vol raises, naming the vol
    basis (the Phase 3 error passes through unchanged)."""
    with pytest.raises(ValueError) as exc:
        SC.structure_scenario_grid(tb, make(), valuation=P.F5_VALUATION)
    assert basis in str(exc.value)


def test_merton_spot_only_grid_matches_series_oracle(tb):
    """Merton spot-only grid (vol_shocks=(0.0,)) vs the oracle Poisson series (rtol 1e-10)."""
    me = MOCK["merton"]
    pr = merton_f5()
    g = SC.structure_scenario_grid(tb, pr, valuation=P.F5_VALUATION, vol_shocks=(0.0,))

    def leg(S, K, cp, _s):
        return O.merton_series(S, K, T_F5, F5["r"], F5["q"], pr.sigma, me["lam"], me["mu_j"],
                               me["delta"], cp)

    base = oracle_value_usd(leg, F5["spot"])
    o = [oracle_value_usd(leg, F5["spot"] * (1.0 + d)) - base for d in S.T3_SPOT_SHOCKS]
    assert g.options_pnl_usd.shape == (7, 1)
    assert_close(g.options_pnl_usd[:, 0], o, rtol=1e-10, atol=1e-12 * abs(base))
    assert_close(g.base_options_value_usd, base, rtol=1e-12)


def test_heston_spot_only_grid_matches_lewis_oracle(tb):
    """Heston spot-only grid (adaptive quadrature) vs the repo Lewis oracle (rtol 1e-10)."""
    hp = MOCK["heston"]
    g = SC.structure_scenario_grid(tb, heston_f5(), valuation=P.F5_VALUATION, vol_shocks=(0.0,))

    def leg(S, K, cp, _s):
        return O.heston_lewis(S, K, T_F5, F5["r"], F5["q"], hp["kappa"], hp["theta"], hp["xi"],
                              hp["rho"], hp["v0"], cp)

    base = oracle_value_usd(leg, F5["spot"])
    o = [oracle_value_usd(leg, F5["spot"] * (1.0 + d)) - base for d in S.T3_SPOT_SHOCKS]
    assert_close(g.options_pnl_usd[:, 0], o, rtol=1e-10, atol=1e-12 * abs(base))
    assert_close(g.base_options_value_usd, base, rtol=1e-12)
    assert g.measures["nav"] == ("Q-model:heston", "traded")
    assert g.diagnostics["vega_kind"] == "sqrt_v0"


@pytest.mark.parametrize("engine", ["crr101", "fdm301x200"])
def test_bs_iv_method_engines_take_vol_shocks(tb, engine):
    """Lattice and PDE pricers (vol_basis bs_iv): the parallel dv reaches the engine sigma.
    3 x 3 grid vs the oracle CRR / log-space CN PDE at the same steps / grid (rtol 1e-10). The
    PDE runs on the S5-validated 301 x 200 grid (a 101 x 50 grid fails the deep-leg check and is
    refused: ``test_grid_refuses_coarse_pde_grid``)."""
    mk = f5_market()
    sig = 0.16
    if engine == "crr101":
        pr = LatticePricer(**mk, sigma=sig, steps=101, method="crr", name=engine)

        def fn(S, K, s, cp):
            return O.crr(S, K, T_F5, F5["r"], F5["q"], s, 101, cp)
    else:
        pr = FDMPricer(**mk, sigma=sig, n_space=301, n_time=200, name=engine)

        def fn(S, K, s, cp):
            return O.fdm(S, K, T_F5, F5["r"], F5["q"], s, cp, n_space=301, n_time=200)
    ds, dv = (-0.05, 0.0, 0.05), (-0.03, 0.0, 0.03)
    g = SC.structure_scenario_grid(tb, pr, valuation=P.F5_VALUATION, spot_shocks=ds,
                                   vol_shocks=dv, taylor_level="none")

    def value(S, v):
        return math.fsum(n * fn(S, K, sig + v, cp)
                         for n, K, cp in zip(UNITS_B, TB["strikes"], TB["rights"]))

    base = value(F5["spot"], 0.0)
    o = [[value(F5["spot"] * (1.0 + d), v) - base for v in dv] for d in ds]
    assert_close(g.options_pnl_usd, o, rtol=1e-10, atol=1e-12 * abs(base))
    assert g.measures["options"] == ("Q",)
    assert g.diagnostics["pricer_kind"] == "method-check"
    assert g.deep_leg_ok is True


def test_grid_refuses_coarse_pde_grid(tb):
    """R4-01 negative control: FDM sigma .16 on a coarse 101 x 50 grid at the F5 clock misprices
    the deep call by oracle PDE(101 x 50) minus oracle BS, about +2.52e-2 per share, beyond the
    S5 PDE tolerance 1e-5 S = 7.4538e-3 (validated for 301 x 200, ERRATA DO-26): the grid
    refuses it with kind "vs_reference", as mark_structure's default does."""
    S0, K_d, r, q = F5["spot"], TB["strikes"][0], F5["r"], F5["q"]
    pr = FDMPricer(**f5_market(), sigma=0.16, n_space=101, n_time=50, name="fdm101x50")
    want = (O.fdm(S0, K_d, T_F5, r, q, 0.16, 1, n_space=101, n_time=50)
            - O.bs(S0, K_d, T_F5, r, q, 0.16, 1))
    assert want > 1e-5 * S0
    with pytest.raises(S.DeepLegError) as ei:
        SC.structure_scenario_grid(tb, pr, valuation=P.F5_VALUATION, spot_shocks=(0.0,),
                                   vol_shocks=(0.0,), taylor_level="none")
    assert ei.value.kind == "vs_reference" and ei.value.pricer == "fdm101x50"
    assert_close(ei.value.check["residual"], want, atol=1e-8)
    with pytest.raises(S.DeepLegError) as ei:
        mark_structure(tb, pr, valuation=P.F5_VALUATION)
    assert ei.value.kind == "vs_reference"


def test_flat_marks_pricer_runs_and_is_sticky_strike(tb):
    """A FlatVol marks pricer: every leg sigma is 0.16 and the grid equals the oracle with flat
    sigmas (rtol 1e-10)."""
    p = BSMarksPricer(**f5_market(), marks=FlatVol(0.16), name="flat")
    g = SC.structure_scenario_grid(tb, p, valuation=P.F5_VALUATION)
    o = oracle_t3(sigmas=[0.16] * 4)
    assert_close(g.options_pnl_usd, o["pnl"], rtol=1e-10, atol=1e-12 * abs(o["base_value"]))
    assert_close(g.diagnostics["leg_sigmas"], [0.16] * 4, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# defaults, options and validation
# --------------------------------------------------------------------------------------------- #
def test_defaults_are_the_t3_shock_set(t3):
    assert_close(t3.spot_shocks, np.array(S.T3_SPOT_SHOCKS), rtol=1e-15)
    assert_close(t3.vol_shocks, np.array(S.T3_VOL_SHOCKS), rtol=1e-15, atol=1e-300)
    assert t3.grid.pnl.shape == (len(S.T3_SPOT_SHOCKS), len(S.T3_VOL_SHOCKS))


def test_taylor_level_passes_through(tb, f5p, t3):
    g = SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, taylor_level="none")
    assert g.grid.taylor is None and g.grid.error is None
    assert_close(g.options_pnl_usd, t3.options_pnl_usd, rtol=1e-15, atol=1e-15 * GROSS_B)
    gA = SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, taylor_level="A")
    assert gA.grid.taylor_level == "A" and gA.grid.taylor is not None
    with pytest.raises(ValueError, match="taylor_level"):
        SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, taylor_level="C")


def test_large_vol_shocks_guard(tb, f5p):
    """|dv| >= 1 raises (vol points passed as decimals?) unless allow_large_vol_shocks=True."""
    with pytest.raises(ValueError, match="vol"):
        SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, vol_shocks=(-0.03, 1.0))
    g = SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, vol_shocks=(0.0, 1.0),
                                   spot_shocks=(0.0,), allow_large_vol_shocks=True,
                                   taylor_level="none")
    o = oracle_t3(spot_shocks=(0.0,), vol_shocks=(0.0, 1.0))
    assert_close(g.options_pnl_usd, o["pnl"], rtol=1e-10, atol=1e-12 * GROSS_B)


@pytest.mark.parametrize("kind, kw", [
    ("missing", {}),
    ("before_trade", {"valuation": "2026-05-18"}),
    ("after_expiry", {"valuation": "2027-05-22"}),
    ("conflict", {"valuation": "2026-07-18", "t_elapsed": 61 / 365}),
    ("before_trade", {"t_elapsed": -1 / 365}),
])
def test_clock_errors(tb, f5p, kind, kw):
    with pytest.raises(S.ClockError) as exc:
        SC.structure_scenario_grid(tb, f5p, **kw)
    assert exc.value.kind == kind


def test_pricer_T_mismatch_raises_clock_error(tb, f5p):
    with pytest.raises(S.ClockError) as exc:
        SC.structure_scenario_grid(tb, f5p.with_market(T=0.85), valuation=P.F5_VALUATION)
    assert exc.value.kind == "mismatch"
    assert_close(exc.value.values["pricer_T"], 0.85, rtol=1e-15)


def test_input_validation(tb, f5p):
    with pytest.raises(ValueError, match="structure"):
        SC.structure_scenario_grid(P.ticket_b_terms(), f5p, valuation=P.F5_VALUATION)
    with pytest.raises(ValueError, match="pricer"):
        SC.structure_scenario_grid(tb, object(), valuation=P.F5_VALUATION)
    with pytest.raises(ValueError, match="spot_shocks"):
        SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION,
                                   spot_shocks={"SPY": (-0.1, 0.0)})
    for bad in ((), (math.nan,), ((0.0, 0.1),), (-1.5,)):
        with pytest.raises(ValueError, match="spot_shocks"):
            SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, spot_shocks=bad)
    with pytest.raises(ValueError, match="vol_shocks"):
        SC.structure_scenario_grid(tb, f5p, valuation=P.F5_VALUATION, vol_shocks=(math.inf,))


def test_structure_grid_constructor_validates(t3):
    """StructureGrid refuses a P label, inconsistent measures, a non-sticky-strike vol move, a
    re-anchored forward, mismatched shapes and a non-finite sleeve."""
    good = {f.name: getattr(t3, f.name) for f in dataclasses.fields(SC.StructureGrid)}
    SC.StructureGrid(**good)                                       # round trip

    def bad(**kw):
        with pytest.raises(ValueError):
            SC.StructureGrid(**{**good, **kw})

    bad(measures={**t3.measures, "options": ("P",)})
    bad(measures={**t3.measures, "sleeve": ("Q",)})
    bad(measures={**t3.measures, "nav": ("Q",)})
    bad(measures={k: v for k, v in t3.measures.items() if k != "nav"})
    bad(vol_move="sticky_delta")
    bad(forward="reanchored")
    bad(options_pnl_usd=t3.options_pnl_usd[:, :2])
    bad(nav_pnl_usd=t3.nav_pnl_usd.T)
    bad(spot_shocks=t3.spot_shocks[:3])
    bad(sleeve_pnl_usd=math.nan)
    bad(horizon=-1.0)
    bad(grid="not a grid")
    # units are filled for every numeric field even when the caller passes none
    g = SC.StructureGrid(**{**good, "units": {}})
    for name in NUMERIC_FIELDS:
        assert g.units[name]
    bad(deep_leg_ok="yes")
    bad(deep_leg_ok=None)


# --------------------------------------------------------------------------------------------- #
# deep-leg check (S5) on the grid: engine errors refused, negligibility recorded (R4-01)
# --------------------------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True, kw_only=True)
class LegacyHestonPricer(HestonPricer):
    """NEGATIVE CONTROL (test-local; never in dlab/structures): the legacy fixed 160-node
    Gauss-Legendre rule on (0, 200] (ERRATA DO-01) on both the adapter and the Book path."""

    def price(self, K, right, *, role=None):
        Ka = np.asarray(K, dtype=float)
        res = heston.price(self.spot, np.atleast_1d(Ka), self.T, self.r, q=self.q, right=right,
                           kappa=self.kappa, theta=self.theta, xi=self.xi, rho=self.rho,
                           v0=self.v0, u_max=200.0, n_nodes=160)
        out = np.asarray(res.price, dtype=float).reshape(Ka.shape)
        return float(out) if Ka.ndim == 0 else out

    def pricer_spec(self):
        return PricerSpec("heston", {"kappa": self.kappa, "theta": self.theta, "xi": self.xi,
                                     "rho": self.rho, "v0": self.v0, "u_max": 200.0,
                                     "n_nodes": 160})


def test_grid_refuses_engine_error_deep_leg(tb, monkeypatch):
    """R4-01: the grid has no on_deep_leg (frozen signature), so the S5 failure kinds that mean
    the ENGINE is wrong raise DeepLegError before any revaluation, as mark_structure's default
    does. Independent expectations: FDM sigma .6 on 301x200 at the F5 clock, oracle PDE minus
    oracle BS at K_d about -1.08e-2 per share beyond 1e-5 S (kind "vs_reference"); the legacy
    GL-160 Heston, oracle GL-160 minus the forward intrinsic about -9.52 (kind "arbitrage")."""
    def boom(*a, **k):
        raise AssertionError("the grid must not revalue after an engine-error deep-leg check")

    monkeypatch.setattr(SC, "revalue_grid", boom)
    S0, K_d, r, q = F5["spot"], TB["strikes"][0], F5["r"], F5["q"]
    fdm = FDMPricer(**f5_market(), sigma=0.6, n_space=301, n_time=200, name="fdm_sigma_60")
    want = O.fdm(S0, K_d, T_F5, r, q, 0.6, 1, 301, 200) - O.bs(S0, K_d, T_F5, r, q, 0.6, 1)
    assert abs(want) > 1e-5 * S0                   # the oracle says this engine fails S5
    with pytest.raises(S.DeepLegError) as ei:
        SC.structure_scenario_grid(tb, fdm, valuation=P.F5_VALUATION, spot_shocks=(0.0,),
                                   vol_shocks=(0.0,))
    assert ei.value.kind == "vs_reference" and ei.value.pricer == "fdm_sigma_60"
    assert_close(ei.value.check["residual"], want, atol=1e-6)
    hp = MOCK["heston"]
    leg = LegacyHestonPricer(**f5_market(), **hp, name="heston_gl160")
    gl = O.heston_gp(S0, K_d, T_F5, r, q, hp["kappa"], hp["theta"], hp["xi"], hp["rho"],
                     hp["v0"], cp=1, quad="gl", n_nodes=160, u_max=200.0)
    fi = O.forward_intrinsic(S0, K_d, T_F5, r, q)
    with pytest.raises(S.DeepLegError) as ei:
        SC.structure_scenario_grid(tb, leg, t_elapsed=T_ELAPSED, vol_shocks=(0.0,))
    assert ei.value.kind == "arbitrage" and ei.value.pricer == "heston_gl160"
    assert_close(ei.value.check["residual"], gl - fi, atol=1e-8)


def test_grid_records_negligibility_with_top_level_flag(tb):
    """R4-01: a positive model residual (kind "negligibility": possibly genuine fat-tail put
    value, not an engine error) is recorded, never refused, with ``deep_leg_ok`` False at top
    level. Heston kappa 1, theta .04, xi 1, rho -.9, v0 .04 at the F5 clock: deep put from the
    repo Lewis oracle (about 2.92e-6 > 1e-6); the grid values match the Lewis oracle."""
    alt = dict(kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)
    p = HestonPricer(**f5_market(), **alt, name="heston_alt")
    S0, K_d, r, q = F5["spot"], TB["strikes"][0], F5["r"], F5["q"]
    want = O.heston_lewis(S0, K_d, T_F5, r, q, **alt) - O.forward_intrinsic(S0, K_d, T_F5, r, q)
    assert want > 1e-6
    shocks = (-0.05, 0.0, 0.05)
    g = SC.structure_scenario_grid(tb, p, valuation=P.F5_VALUATION, spot_shocks=shocks,
                                   vol_shocks=(0.0,), taylor_level="none")
    assert g.deep_leg_ok is False
    d = g.diagnostics["deep_leg"]
    assert d["ok"] is False and d["kind"] == "negligibility"
    assert g.diagnostics["deep_leg_ok"] is False
    assert_close(d["deep_put_value"], want, atol=1e-10)

    def legv(Sx, K, cp, _s):
        return O.heston_lewis(Sx, K, T_F5, r, q, **alt, cp=cp)

    base = oracle_value_usd(legv, S0)
    o = [oracle_value_usd(legv, S0 * (1.0 + x)) - base for x in shocks]
    assert_close(g.options_pnl_usd[:, 0], o, rtol=1e-10, atol=1e-12 * abs(base))
    assert_close(g.base_options_value_usd, base, rtol=1e-12)


def test_grid_top_level_deep_leg_ok(t3):
    """R4-01: StructureGrid carries the S5 result at top level (as MarkResult and MarkCurve do),
    a bool with a units text; True for the F5 BS skew pricer (exact reference, deep put 0)."""
    assert t3.deep_leg_ok is True
    assert isinstance(t3.units.get("deep_leg_ok"), str) and t3.units["deep_leg_ok"]
    assert t3.diagnostics["deep_leg_ok"] is True


def test_grid_nested_diagnostics_are_read_only(t3):
    """R4-03 / contract §0.5: the nested S5 record in the grid's diagnostics is read-only, so it
    cannot be rewritten to disagree with ``deep_leg_ok``; no dict, list or writeable array
    anywhere under ``diagnostics``."""
    d = t3.diagnostics["deep_leg"]
    assert isinstance(d, MappingProxyType)
    with pytest.raises(TypeError):
        d["ok"] = False                                            # type: ignore[index]

    def walk(x, path):
        assert not isinstance(x, (dict, list, set)), f"{path} is a mutable {type(x).__name__}"
        if isinstance(x, np.ndarray):
            assert not x.flags.writeable, path
        if isinstance(x, MappingProxyType):
            for k, v in x.items():
                walk(v, f"{path}[{k!r}]")
        elif isinstance(x, tuple):
            for i, v in enumerate(x):
                walk(v, f"{path}[{i}]")

    walk(t3.diagnostics, "StructureGrid.diagnostics")


def test_docstring_sources_cite_the_deep_leg_errata():
    """R4-06 / contract §13.4: the module runs and records the S5 deep-leg check, so its Sources
    line cites ERRATA DO-26 (and S5) next to DO-25."""
    doc = SC.__doc__
    sources = doc[doc.index("Sources:"):doc.index("Limitations")]
    for token in ("DO-25", "DO-26", "S5"):
        assert token in sources, token
