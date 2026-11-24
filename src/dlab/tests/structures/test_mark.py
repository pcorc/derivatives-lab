"""Daily mark of a set structure: ``structures.mark.mark_structure`` and ``mark_curve``.

F5 / DO.C09 (approximate replication: r, q, slope, floor and the forward are INFERRED; the F5
setup mixes the Ticket-B strikes with the Ticket-A spot and date, contract §3.2): Ticket-B legs
7.39 C+ / 739.17 P+ / 665.25 P- / 865.49 C- (206 contracts, N = 20,600), valuation 2026-07-18
(t = 60/365, T = 307/365), spot 745.38, r .042, q .0118, skew (.155, .55, .09) with F frozen at
745.38 e^{(r - q) T}:
    package 741.508065, delta 0.584192 (catalog 741.508 / 0.584); sleeve (D7, r_s = r by
    "pricing_rate") 8.209769; NAV per reference share 749.717834; with sleeve_rate 0: sleeve
    8.153283, NAV 749.661348; options NAV 15,275,066.13 USD, cash sleeve 169,121.24 USD;
    outcome: cap_remaining_vs_spot 0.161139, cap_vs_reference 0.178291, cap_vs_level 0.170894,
    buffer_start_distance -0.008331, buffer_end_distance -0.107502, spot_vs_reference 0.014771,
    spot_vs_level 0.008401.
Goldens: ``dlab.tests._p4_oracle`` at runtime (rtol 1e-10) and its F5 constants; the printed
6-dp values at 1e-6. Wiring tests (the curve vs single marks, t_elapsed vs valuation) say so.

Sources: Phase 4 interface contract §7, §0.3 S2-S5, S7-S9, §0.5, §2.3; SPEC_DEFINED_OUTCOME_
STRUCTURES §3.3, §3.6, §5.2 mark.py, §6.2; catalog DO.C09, DO.C10; owner decisions D6, D7; ERRATA
DO-17, DO-18, DO-26.
"""
from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pytest

from dlab.exposure.pricing import PricerSpec
from dlab.models import heston
from dlab.structures import _schema as SC
from dlab.structures import mark as MK
from dlab.structures import pricing as PR
from dlab.structures.definitions import MarkResult, SetStructure
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

F5 = O.F5
TB = O.TICKET_B
T_F5 = 307 / 365
T_EL = 60 / 365
N = TB["contracts"] * O.CONTRACT_MULTIPLIER                     # 20,600
F5_AS_OF = np.datetime64("2026-07-18T20:00:00", "us")
HES = dict(O.MOCK["heston"])
HES_ALT = dict(kappa=1.0, theta=0.04, xi=1.0, rho=-0.9, v0=0.04)
F5_MKT = dict(spot=F5["spot"], r=F5["r"], q=F5["q"], T=T_F5)


@pytest.fixture(scope="module")
def tb() -> SetStructure:
    return P4.ticket_b()


@pytest.fixture(scope="module")
def f5p():
    return P4.f5_pricer()


def f5_sigmas(T: float = T_F5):
    F = O.forward(F5["spot"], F5["r"], F5["q"], T)
    sk = F5["skew"]
    return [O.skew(k, sk["atm"], sk["slope"], sk["floor"], F) for k in TB["strikes"]]


def oracle_package(S: float, T: float = T_F5, sigmas=None) -> float:
    return O.package_value(S, TB["strikes"], TB["rights"], TB["sides"], T, F5["r"], F5["q"],
                           f5_sigmas() if sigmas is None else sigmas)


# --------------------------------------------------------------------------------------------- #
# F5 / DO.C09
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_f5_mark_package_sleeve_nav_and_outcome(tb, f5p):
    """F5 (approximate replication, inferred inputs): package, sleeve, NAV, USD fields and outcome
    vs the oracle (rtol 1e-10) and the printed 6-dp values (1e-6)."""
    res = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION)
    assert isinstance(res, MarkResult)
    pkg = oracle_package(F5["spot"])
    assert_close(res.package_value_share, pkg, rtol=1e-10)
    assert_close(res.package_value_share, O.F5_PACKAGE["price"], rtol=1e-10)
    assert_close(res.package_value_share, 741.508065, atol=1e-6)
    assert_close([r.price for r in res.blotter], O.F5_LEG_VALUES, rtol=1e-10)
    sleeve = O.sleeve(TB["reference"], TB["multiplier"], T_EL, F5["r"])
    assert_close(res.sleeve_per_share, sleeve, rtol=1e-12)
    assert_close(res.sleeve_per_share, O.TICKET_B_SLEEVE_60D, rtol=1e-12)
    assert_close(res.sleeve_per_share, 8.209769, atol=1e-6)
    assert res.sleeve_rate_source == "pricing_rate"
    assert_close(res.sleeve_rate, F5["r"], rtol=1e-15)
    assert_close(res.expense_rate, 0.0, atol=1e-300)
    assert_close(res.fund_nav_per_ref_share, pkg + sleeve, rtol=1e-10)
    assert_close(res.fund_nav_per_ref_share, 749.717834, atol=1e-6)
    assert_close(res.options_nav_usd, pkg * N, rtol=1e-10)
    assert_close(res.options_nav_usd, 15_275_066.13, atol=5e-3)
    assert_close(res.options_nav_usd, O.T3_BASE_VALUE_USD, rtol=1e-10)
    assert_close(res.cash_sleeve_usd, sleeve * N, rtol=1e-12)
    assert_close(res.cash_sleeve_usd, 169_121.24, atol=5e-3)
    assert_close(res.fund_nav_usd, res.options_nav_usd + res.cash_sleeve_usd, rtol=1e-15)
    # outcome (decimal; D6 level primary)
    K_d, K_a, K_b, K_c = TB["strikes"]
    S, ref, L = F5["spot"], TB["reference"], TB["strike_setting_level"]
    want = {"cap_remaining_vs_spot": K_c / S - 1.0, "cap_vs_level": K_c / L - 1.0,
            "cap_vs_reference": K_c / ref - 1.0, "buffer_start_distance": K_a / S - 1.0,
            "buffer_end_distance": K_b / S - 1.0, "spot_vs_reference": S / ref - 1.0,
            "spot_vs_level": S / L - 1.0, "T_remaining": T_F5}
    assert set(res.outcome) == set(want)
    for k, v in want.items():
        assert_close(res.outcome[k], v, rtol=1e-12, label=k)
    printed = {"cap_remaining_vs_spot": 0.161139, "cap_vs_reference": 0.178291,
               "cap_vs_level": 0.170894, "buffer_start_distance": -0.008331,
               "buffer_end_distance": -0.107502, "spot_vs_reference": 0.014771,
               "spot_vs_level": 0.008401}
    for k, v in printed.items():
        assert_close(res.outcome[k], v, atol=1e-6, label=k)
    assert_close(res.outcome["cap_vs_reference"], O.TICKET_B_CAP_VS_REFERENCE, rtol=1e-12)
    assert_close(res.outcome["cap_vs_level"], O.TICKET_B_CAP_VS_LEVEL, rtol=1e-12)
    # clock and market fields
    assert_close(res.T_years, T_F5, rtol=1e-12)
    assert_close(res.t_elapsed, T_EL, rtol=1e-12)
    assert res.clock == "dates" and res.as_of == F5_AS_OF and res.valuation == F5_AS_OF
    assert (res.spot, res.r, res.q) == pytest.approx((F5["spot"], F5["r"], F5["q"]), rel=1e-15)
    assert res.deep_leg_ok is True and res.vol_move == "sticky_strike"
    assert res.pricer_name == "f5" and res.pricer_kind == "model"
    assert (res.model_id, res.vega_kind, res.vol_basis) == ("black_scholes", "sigma", "bs_iv")
    assert res.diagnostics["outcome_region"] == "participation"     # K_a < 745.38 < K_c


@pytest.mark.replication
def test_f5_mark_static_sleeve(tb, f5p):
    """F5 approximate replication (inferred inputs) with sleeve_rate = 0.0 (the DO-04 static case;
    source "terms"): sleeve 8.153283, NAV 749.661348."""
    res = MK.mark_structure(dataclasses.replace(tb, sleeve_rate=0.0), f5p,
                            valuation=P4.F5_VALUATION)
    assert res.sleeve_rate_source == "terms"
    assert_close(res.sleeve_per_share, O.TICKET_B_SLEEVE_STATIC, rtol=1e-12)
    assert_close(res.sleeve_per_share, 8.153283, atol=1e-6)
    assert_close(res.fund_nav_per_ref_share, oracle_package(F5["spot"]) + O.TICKET_B_SLEEVE_STATIC,
                 rtol=1e-10)
    assert_close(res.fund_nav_per_ref_share, 749.661348, atol=1e-6)
    # an expense drag reduces the sleeve growth only (D7)
    drag = MK.mark_structure(dataclasses.replace(tb, expense_rate=0.01), f5p,
                             valuation=P4.F5_VALUATION)
    assert_close(drag.sleeve_per_share,
                 O.sleeve(TB["reference"], TB["multiplier"], T_EL, F5["r"], 0.01), rtol=1e-12)
    assert_close(drag.package_value_share, oracle_package(F5["spot"]), rtol=1e-10)


def test_f5_blotter_s7_and_labels(tb, f5p):
    """Blotter in role order; the deep leg's iv is None with iv_code "deep_leg_suppressed" and the
    raw engine code at_lower_bound (S7); measures per contract §0.5; no P label anywhere."""
    res = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION)
    assert tuple(r.role for r in res.blotter) == SC.LEG_ROLES
    deep = res.blotter[0]
    assert deep.iv is None and deep.iv_code == "deep_leg_suppressed"
    assert deep.iv_engine_code == "at_lower_bound"
    for row, sig in zip(res.blotter[1:], O.F5_SIGMAS[1:]):
        assert row.iv_code == "ok"
        assert_close(row.iv, sig, atol=1e-10)
    assert_close([r.vol_input for r in res.blotter], O.F5_SIGMAS, rtol=1e-12)
    assert_close([r.value_usd for r in res.blotter],
                 [s * v * N for s, v in zip(TB["sides"], O.F5_LEG_VALUES)], rtol=1e-10)
    assert res.measures["cash_sleeve_usd"] == ("traded",)
    assert res.measures["sleeve_per_share"] == ("traded",)
    assert res.measures["fund_nav_usd"] == ("Q", "traded")
    assert res.measures["fund_nav_per_ref_share"] == ("Q", "traded")
    assert res.measures["package_value_share"] == ("Q",)
    assert res.measures["options_nav_usd"] == ("Q",)
    assert not hasattr(res, "measure")
    assert not any(lab.startswith("P") for labs in res.measures.values() for lab in labs)
    assert all(r.measure == "Q" for r in res.blotter)
    for f in ("package_value_share", "options_nav_usd", "sleeve_per_share", "cash_sleeve_usd",
              "fund_nav_per_ref_share", "fund_nav_usd", "T_years", "t_elapsed", "sleeve_rate",
              "expense_rate", "spot", "r", "q", "deep_leg_ok"):
        assert f in res.units, f
    for k in res.outcome:
        assert f"outcome.{k}" in res.units
    prof = MK.payoff_profile(tb, S_T=[700.0], pricing_rate=F5["r"])
    assert prof.measures["nav_T"] == ("Q-model-free", "traded")


def test_wiring_t_elapsed_only_equals_valuation_path(tb, f5p):
    """Wiring: t_elapsed = 60/365 without a valuation stamps as_of = trade instant + 60 days =
    2026-07-18T20:00 exactly (contract §2.3) and equals the valuation path field by field (rtol
    1e-14); only ``valuation`` differs (None)."""
    a = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True)
    b = MK.mark_structure(tb, f5p, t_elapsed=T_EL, greeks=True)
    assert b.as_of == F5_AS_OF and b.valuation is None and a.valuation == F5_AS_OF
    for f in ("T_years", "t_elapsed", "package_value_share", "options_nav_usd",
              "sleeve_per_share", "cash_sleeve_usd", "fund_nav_per_ref_share", "fund_nav_usd",
              "sleeve_rate", "expense_rate", "spot", "r", "q"):
        assert_close(getattr(b, f), getattr(a, f), rtol=1e-14, atol=1e-300, label=f)
    for ra, rb in zip(a.blotter, b.blotter):
        assert_close([rb.price, rb.value_usd, rb.vol_input], [ra.price, ra.value_usd, ra.vol_input],
                     rtol=1e-14)
        assert (rb.iv_code, rb.iv_engine_code) == (ra.iv_code, ra.iv_engine_code)
    assert set(a.outcome) == set(b.outcome)
    for k in a.outcome:
        assert_close(b.outcome[k], a.outcome[k], rtol=1e-14, atol=1e-300, label=k)
    assert set(a.dollar_greeks) == set(b.dollar_greeks)
    for k in a.dollar_greeks:
        assert_close(b.dollar_greeks[k], a.dollar_greeks[k], rtol=1e-14, label=k)
    assert_close(b.greeks.delta, a.greeks.delta, rtol=1e-14)
    assert b.exposure.as_of == F5_AS_OF
    assert b.measures == a.measures and b.clock == a.clock


# --------------------------------------------------------------------------------------------- #
# mark_curve
# --------------------------------------------------------------------------------------------- #
def test_mark_curve_values_vs_oracle_sticky_strike(tb, f5p):
    """The curve re-prices the four legs at each spot with sigma_i frozen at the base marks
    (sticky strike, F frozen; S9): package values vs the oracle at the F5 sigmas (rtol 1e-10);
    NAV = package + sleeve(t); returns vs ref."""
    spots = np.array([600.0, 700.0, F5["spot"], 800.0, 900.0])
    cur = MK.mark_curve(tb, f5p, spots=spots, valuation=P4.F5_VALUATION)
    want = np.array([oracle_package(s) for s in spots])
    assert_close(cur.package_value, want, rtol=1e-10)
    sleeve = O.sleeve(TB["reference"], TB["multiplier"], T_EL, F5["r"])
    assert_close(cur.sleeve_per_share, sleeve, rtol=1e-12)
    assert_close(cur.fund_nav_per_ref_share, want + sleeve, rtol=1e-10)
    assert_close(cur.fund_return, (want + sleeve) / TB["reference"] - 1.0, rtol=1e-9, atol=1e-12)
    assert_close(cur.spots, spots, rtol=1e-15)
    assert_close(cur.leg_sigmas, O.F5_SIGMAS, rtol=1e-12)
    assert_close(cur.T_years, T_F5, rtol=1e-12)
    assert_close(cur.t_elapsed, T_EL, rtol=1e-12)
    assert cur.as_of == F5_AS_OF and cur.vol_move == "sticky_strike" and cur.deep_leg_ok is True
    assert cur.measures["package_value"] == ("Q",)
    assert cur.measures["fund_nav_per_ref_share"] == ("Q", "traded")
    assert cur.measures["fund_return"] == ("Q", "traded")
    assert cur.measures["sleeve_per_share"] == ("traded",)
    names = {f.name for f in dataclasses.fields(cur)}
    assert set(cur.measures) <= names and not hasattr(cur, "measure")
    for f in ("spots", "package_value", "fund_nav_per_ref_share", "fund_return", "T_years",
              "t_elapsed", "sleeve_per_share", "sleeve_rate", "expense_rate", "leg_sigmas"):
        assert f in cur.units, f
    for f in ("spots", "package_value", "fund_nav_per_ref_share", "fund_return", "leg_sigmas"):
        assert not getattr(cur, f).flags.writeable
    assert (cur == MK.mark_curve(tb, f5p, spots=spots, valuation=P4.F5_VALUATION)) is False


def test_wiring_mark_curve_at_ds0_equals_mark_structure(tb, f5p):
    """Wiring: the curve point at the pricer's own spot equals mark_structure (rtol 1e-13), on the
    valuation and the t_elapsed clocks."""
    res = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION)
    for kw in ({"valuation": P4.F5_VALUATION}, {"t_elapsed": T_EL}):
        cur = MK.mark_curve(tb, f5p, spots=[650.0, F5["spot"], 850.0], **kw)
        assert_close(cur.package_value[1], res.package_value_share, rtol=1e-13)
        assert_close(cur.fund_nav_per_ref_share[1], res.fund_nav_per_ref_share, rtol=1e-13)
        assert_close(cur.sleeve_per_share, res.sleeve_per_share, rtol=1e-15)
        assert cur.as_of == res.as_of


@pytest.mark.parametrize("name", ["crr801", "merton", "heston"])
def test_wiring_mark_curve_engines_equal_respotted_marks(tb, name):
    """Wiring (every engine family through the Book path): curve points equal mark_structure with
    the pricer re-spotted by ``with_market(spot=s)``; model values vs the oracle (Merton series,
    Heston Lewis) to 1e-9 per share."""
    p = P4.t1_pricers()[name].with_market(T=T_F5)
    spots = [700.0, 800.0]
    cur = MK.mark_curve(tb, p, spots=spots, valuation=P4.F5_VALUATION)
    for i, s in enumerate(spots):
        one = MK.mark_structure(tb, p.with_market(spot=s), valuation=P4.F5_VALUATION)
        assert_close(cur.package_value[i], one.package_value_share, rtol=1e-12)
    assert cur.measures["package_value"] == (p.measure,)
    assert cur.measures["fund_return"] == (p.measure, "traded")
    if name == "crr801":
        assert_close(cur.leg_sigmas, [0.16] * 4, rtol=1e-15)
        return
    assert np.all(np.isnan(cur.leg_sigmas))                  # model parameters: no BS sigma
    me, r, q = O.MOCK["merton"], F5["r"], F5["q"]
    for i, s in enumerate(spots):
        if name == "merton":
            legs = [O.merton_series(s, K, T_F5, r, q, O.MERTON_SIGMA_DIFF, me["lam"], me["mu_j"],
                                    me["delta"], 1 if cp == "call" else -1)
                    for K, cp in zip(TB["strikes"], TB["rights"])]
        else:
            legs = [O.heston_lewis(s, K, T_F5, r, q, **HES, cp=1 if cp == "call" else -1)
                    for K, cp in zip(TB["strikes"], TB["rights"])]
        want = math.fsum(sd * v for sd, v in zip(TB["sides"], legs))
        assert_close(cur.package_value[i], want, atol=1e-9, label=f"{name} at {s}")


def test_mark_curve_monotone_bs_skew(tb, f5p):
    """Sanity (contract §7), unmarked so that ``-m 'not performance'`` keeps it: under the BS skew
    marks the package value and the fund return are non-decreasing in spot on [0.6, 1.4] ref
    (301 spots); the curve's endpoints and middle equal the oracle closed form (rtol 1e-10)."""
    spots = np.linspace(0.6, 1.4, 301) * TB["reference"]
    cur = MK.mark_curve(tb, f5p, spots=spots, valuation=P4.F5_VALUATION)
    assert cur.package_value.shape == (301,)
    assert np.all(np.diff(cur.package_value) >= 0.0)
    assert np.all(np.diff(cur.fund_return) >= 0.0)
    for i in (0, 150, 300):
        assert_close(cur.package_value[i], oracle_package(float(spots[i])), rtol=1e-10)


@pytest.mark.performance
def test_mark_curve_timing(tb, f5p):
    """Timing only: the 301-spot BS curve time is reported against a generous 1 s bound
    (contract §7: no tight wall-clock assert); the monotonicity sanity check is the separate,
    unmarked ``test_mark_curve_monotone_bs_skew``."""
    spots = np.linspace(0.6, 1.4, 301) * TB["reference"]
    MK.mark_curve(tb, f5p, spots=spots[:3], valuation=P4.F5_VALUATION)     # warm-up
    best = math.inf
    for _ in range(3):
        t0 = time.perf_counter()
        MK.mark_curve(tb, f5p, spots=spots, valuation=P4.F5_VALUATION)
        best = min(best, time.perf_counter() - t0)
    assert best < 1.0
    t0 = time.perf_counter()
    MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION)
    t_mark = time.perf_counter() - t0
    t0 = time.perf_counter()
    MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True)
    t_greeks = time.perf_counter() - t0
    print(f"\nmark_curve 301 spots (BS skew): {best * 1e3:.1f} ms; mark_structure "
          f"{t_mark * 1e3:.1f} ms ({t_greeks * 1e3:.1f} ms with Greeks)")


@pytest.mark.parametrize("bad", [[700.0, math.inf], [0.0, 700.0], [-5.0], [[700.0]], [], None,
                                 ["700"], [True]])
def test_mark_curve_invalid_spots_raise(tb, f5p, bad):
    with pytest.raises(ValueError, match="spots"):
        MK.mark_curve(tb, f5p, spots=bad, valuation=P4.F5_VALUATION)


def test_mark_curve_nan_spot_propagates_and_scalar_spot(tb, f5p):
    cur = MK.mark_curve(tb, f5p, spots=[700.0, math.nan], valuation=P4.F5_VALUATION)
    assert math.isfinite(cur.package_value[0]) and math.isnan(cur.package_value[1])
    assert math.isnan(cur.fund_nav_per_ref_share[1]) and math.isnan(cur.fund_return[1])
    one = MK.mark_curve(tb, f5p, spots=700.0, valuation=P4.F5_VALUATION)
    assert one.spots.shape == (1,) and one.package_value.shape == (1,)
    assert_close(one.package_value[0], cur.package_value[0], rtol=1e-15)


def test_mark_curve_clock_errors(tb, f5p):
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_curve(tb, f5p.with_market(T=0.85), spots=[700.0], valuation=P4.F5_VALUATION)
    assert ei.value.kind == "mismatch"
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_curve(tb, f5p, spots=[700.0])
    assert ei.value.kind == "missing"


# --------------------------------------------------------------------------------------------- #
# clock errors and validation
# --------------------------------------------------------------------------------------------- #
def test_clock_errors(tb, f5p):
    """A pricer T that disagrees with the clock raises ClockError naming both values; no
    valuation or t_elapsed raises; valuation and t_elapsed must agree (S3)."""
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_structure(tb, f5p.with_market(T=0.85), valuation=P4.F5_VALUATION)
    e = ei.value
    assert e.kind == "mismatch" and e.clock == "dates"
    assert_close(e.values["pricer_T"], 0.85, rtol=1e-15)
    assert_close(e.values["T_remaining"], T_F5, rtol=1e-12)
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_structure(tb, f5p)
    assert ei.value.kind == "missing"
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, t_elapsed=61 / 365)
    assert ei.value.kind == "conflict"
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_structure(tb, f5p, t_elapsed=math.nan)
    assert ei.value.kind == "invalid"


@pytest.mark.parametrize("kw, match", [
    ({"greeks": 1}, "greeks"), ({"order": 4, "greeks": True}, "order"),
    ({"order": 2}, "greeks=True"), ({"conventions": "365"}, "conventions"),
    ({"on_deep_leg": "warn"}, "on_deep_leg"), ({"order": True, "greeks": True}, "order"),
])
def test_invalid_options_raise(tb, f5p, kw, match):
    with pytest.raises(ValueError, match=match):
        MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, **kw)


def test_invalid_structure_and_pricer_raise(tb, f5p):
    with pytest.raises(ValueError, match="structure"):
        MK.mark_structure(P4.ticket_b_terms(), f5p, valuation=P4.F5_VALUATION)
    with pytest.raises(ValueError, match="pricer"):
        MK.mark_structure(tb, object(), valuation=P4.F5_VALUATION)
    with pytest.raises(ValueError, match="structure"):
        MK.mark_curve(P4.ticket_b_terms(), f5p, spots=[700.0], valuation=P4.F5_VALUATION)
    with pytest.raises(ValueError, match="pricer"):
        MK.mark_curve(tb, "f5", spots=[700.0], valuation=P4.F5_VALUATION)


def test_order_two_greeks_run(tb, f5p):
    res = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True, order=2)
    assert res.greeks is not None and res.greeks.vanna is not None
    assert math.isfinite(res.greeks.vanna)


# --------------------------------------------------------------------------------------------- #
# deep-leg check (S5): same on_deep_leg semantics as the roll
# --------------------------------------------------------------------------------------------- #
@dataclasses.dataclass(frozen=True, kw_only=True)
class LegacyHestonPricer(PR.HestonPricer):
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


def test_deep_leg_arbitrage_raises_before_pricing(tb, monkeypatch):
    """The legacy GL-160 Heston deep call sits 9.5228 below the forward intrinsic at the F5 clock
    (oracle Gil-Pelaez GL rule): DeepLegError kind "arbitrage" before any Book pricing."""
    p = LegacyHestonPricer(**F5_MKT, **HES, name="heston_gl160")

    def boom(*a, **k):
        raise AssertionError("price_structure must not run after a failed deep-leg check")

    monkeypatch.setattr(MK, "price_structure", boom)
    with pytest.raises(SC.DeepLegError) as ei:
        MK.mark_structure(tb, p, valuation=P4.F5_VALUATION)
    e = ei.value
    assert e.kind == "arbitrage" and e.pricer == "heston_gl160"
    gl = O.heston_gp(F5["spot"], TB["strikes"][0], T_F5, F5["r"], F5["q"], **HES, cp=1,
                     quad="gl", n_nodes=160, u_max=200.0)
    fi = O.forward_intrinsic(F5["spot"], TB["strikes"][0], T_F5, F5["r"], F5["q"])
    assert_close(e.check["residual"], gl - fi, atol=1e-8)
    assert e.check["reference"] == "forward_intrinsic"


def test_deep_leg_flag_records_and_continues(tb):
    p = LegacyHestonPricer(**F5_MKT, **HES, name="heston_gl160")
    res = MK.mark_structure(tb, p, valuation=P4.F5_VALUATION, on_deep_leg="flag")
    assert res.deep_leg_ok is False
    d = res.diagnostics["deep_leg"]
    assert d["ok"] is False and d["kind"] == "arbitrage"
    assert res.diagnostics["on_deep_leg"] == "flag"
    assert math.isfinite(res.package_value_share)          # reported, never pinned (G6)
    assert MK.mark_structure(tb, P4.f5_pricer(), valuation=P4.F5_VALUATION,
                             on_deep_leg="flag").deep_leg_ok is True


def test_deep_leg_negligibility_raises_and_flags(tb):
    """Heston kappa 1, theta .04, xi 1, rho -.9, v0 .04 at the F5 clock: the true deep put
    2.917e-6 (Lewis oracle) exceeds the 1e-6 negligibility tolerance; kind "negligibility"
    (genuine model value: the flag records it)."""
    p = PR.HestonPricer(**F5_MKT, **HES_ALT, name="heston_alt")
    want = O.heston_lewis(F5["spot"], TB["strikes"][0], T_F5, F5["r"], F5["q"], **HES_ALT) - \
        O.forward_intrinsic(F5["spot"], TB["strikes"][0], T_F5, F5["r"], F5["q"])
    with pytest.raises(SC.DeepLegError) as ei:
        MK.mark_structure(tb, p, valuation=P4.F5_VALUATION)
    assert ei.value.kind == "negligibility"
    assert_close(ei.value.check["residual"], want, atol=1e-10)
    res = MK.mark_structure(tb, p, valuation=P4.F5_VALUATION, on_deep_leg="flag")
    assert res.deep_leg_ok is False
    assert_close(res.diagnostics["deep_leg"]["deep_put_value"], want, atol=1e-10)
    cur = MK.mark_curve(tb, p, spots=[F5["spot"]], valuation=P4.F5_VALUATION)
    assert cur.deep_leg_ok is False          # negligibility (genuine model value): recorded
    assert cur.diagnostics["deep_leg"]["kind"] == "negligibility"
    assert_close(cur.diagnostics["deep_leg"]["deep_put_value"], want, atol=1e-10)


def test_mark_curve_refuses_engine_error_deep_leg(tb, monkeypatch):
    """R4-01: mark_curve has no on_deep_leg (frozen signature), so it treats the S5 failure kinds
    that mean the ENGINE is wrong the way mark_structure's default does: DeepLegError before any
    Book pricing. Independent expectations:
    * FDM sigma .6 on 301x200 at the F5 clock (sigma sqrt T = 0.55, outside the validated PDE
      domain): oracle PDE minus oracle BS at K_d = 7.39 is about -1.08e-2 per share, beyond
      1e-5 S = 7.4538e-3: kind "vs_reference";
    * the legacy GL-160 Heston: oracle Gil-Pelaez GL-160 minus the forward intrinsic is about
      -9.52 per share: kind "arbitrage" (ERRATA DO-01)."""
    def boom(*a, **k):
        raise AssertionError("mark_curve must not price after an engine-error deep-leg check")

    monkeypatch.setattr(MK, "price_positions", boom)
    S0, K_d, r, q = F5["spot"], TB["strikes"][0], F5["r"], F5["q"]
    fdm = PR.FDMPricer(**F5_MKT, sigma=0.6, n_space=301, n_time=200, name="fdm_sigma_60")
    want = O.fdm(S0, K_d, T_F5, r, q, 0.6, 1, 301, 200) - O.bs(S0, K_d, T_F5, r, q, 0.6, 1)
    assert abs(want) > 1e-5 * S0                   # the oracle says this engine fails S5
    with pytest.raises(SC.DeepLegError) as ei:
        MK.mark_curve(tb, fdm, spots=[700.0, S0], valuation=P4.F5_VALUATION)
    assert ei.value.kind == "vs_reference" and ei.value.pricer == "fdm_sigma_60"
    assert_close(ei.value.check["residual"], want, atol=1e-6)
    assert ei.value.check["reference"] == "bs_closed_form"
    leg = LegacyHestonPricer(**F5_MKT, **HES, name="heston_gl160")
    gl = O.heston_gp(S0, K_d, T_F5, r, q, **HES, cp=1, quad="gl", n_nodes=160, u_max=200.0)
    fi = O.forward_intrinsic(S0, K_d, T_F5, r, q)
    with pytest.raises(SC.DeepLegError) as ei:
        MK.mark_curve(tb, leg, spots=[700.0], t_elapsed=T_EL)
    assert ei.value.kind == "arbitrage" and ei.value.pricer == "heston_gl160"
    assert_close(ei.value.check["residual"], gl - fi, atol=1e-8)
    # the same pricer is refused by mark_structure's default: the two paths agree
    with pytest.raises(SC.DeepLegError) as ei:
        MK.mark_structure(tb, fdm, valuation=P4.F5_VALUATION)
    assert ei.value.kind == "vs_reference"


def _assert_deep_read_only(x, path: str) -> None:
    """No dict, list, set or writeable ndarray anywhere under ``x`` (contract §0.5)."""
    assert not isinstance(x, (dict, list, set)), f"{path} is a mutable {type(x).__name__}"
    if isinstance(x, np.ndarray):
        assert not x.flags.writeable, f"{path} is a writeable ndarray"
    if isinstance(x, Mapping):
        for k, v in x.items():
            _assert_deep_read_only(v, f"{path}[{k!r}]")
    elif isinstance(x, tuple):
        for i, v in enumerate(x):
            _assert_deep_read_only(v, f"{path}[{i}]")


def test_nested_diagnostics_are_read_only(tb, f5p):
    """R4-03 / contract §0.5 (every Mapping field a read-only copy): the nested diagnostic records
    of MarkResult (deep_leg, clock, book_path, leg_greeks) and MarkCurve (deep_leg, clock) are
    read-only too, so the recorded S5 check cannot be rewritten to disagree with deep_leg_ok."""
    res = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True)
    cur = MK.mark_curve(tb, f5p, spots=[700.0, F5["spot"]], valuation=P4.F5_VALUATION)
    for obj, keys in ((res, ("deep_leg", "clock", "book_path", "leg_greeks")),
                      (cur, ("deep_leg", "clock"))):
        name = type(obj).__name__
        assert isinstance(obj.diagnostics, MappingProxyType)
        for k in keys:
            assert isinstance(obj.diagnostics[k], MappingProxyType), f"{name}.{k}"
            with pytest.raises(TypeError):
                obj.diagnostics[k]["ok"] = False
        _assert_deep_read_only(obj.diagnostics, f"{name}.diagnostics")
        assert obj.diagnostics["deep_leg"]["ok"] is True and obj.deep_leg_ok is True
    assert res.diagnostics["leg_greeks"]["delta"] is not None
    assert len(res.diagnostics["leg_greeks"]["delta"]) == 4


# --------------------------------------------------------------------------------------------- #
# model engines at the F5 clock
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["merton", "heston"])
def test_model_engine_marks_carry_their_labels(tb, name):
    """Merton and Heston marks at the F5 clock: package vs the oracle (Merton series, Heston
    Lewis; 1e-9 per share), the pricer's measure on every model value, cash "traded", vega units
    in the engine's vega_kind (Heston sqrt(v0); ERRATA HP-28)."""
    p = P4.t1_pricers()[name].with_market(T=T_F5)
    res = MK.mark_structure(tb, p, valuation=P4.F5_VALUATION, greeks=True)
    me, r, q, S = O.MOCK["merton"], F5["r"], F5["q"], F5["spot"]
    if name == "merton":
        legs = [O.merton_series(S, K, T_F5, r, q, O.MERTON_SIGMA_DIFF, me["lam"], me["mu_j"],
                                me["delta"], 1 if cp == "call" else -1)
                for K, cp in zip(TB["strikes"], TB["rights"])]
    else:
        legs = [O.heston_lewis(S, K, T_F5, r, q, **HES, cp=1 if cp == "call" else -1)
                for K, cp in zip(TB["strikes"], TB["rights"])]
    assert_close([row.price for row in res.blotter], legs, atol=1e-9)
    assert_close(res.package_value_share, math.fsum(s * v for s, v in zip(TB["sides"], legs)),
                 atol=1e-9)
    pm = p.measure
    assert res.measures["fund_nav_usd"] == (pm, "traded")
    assert res.measures["package_value_share"] == (pm,)
    assert res.measures["cash_sleeve_usd"] == ("traded",)
    assert res.measures["greeks"] == (pm,) and res.measures["dollar_greeks"] == (pm,)
    assert all(row.measure == pm for row in res.blotter)
    assert all(math.isnan(row.vol_input) for row in res.blotter)
    assert res.vega_kind == p.vega_kind and res.greeks.vega_kind == p.vega_kind
    if name == "heston":
        assert "sqrt_v0" in res.units["vega"] and "sqrt_v0" in res.units["dollar_greeks.vega"]
    else:
        assert "sigma" in res.units["vega"]
    assert set(res.dollar_greeks) <= set(SC.DOLLAR_KEYS)
    assert res.diagnostics["deep_leg"]["reference"] == "forward_intrinsic"
