"""Acceptance tests of ``dlab.attribution.report.attribute`` (contract §9.2, §9.7).

- Goldens: the GP-11 point (contract §7 literals for Shapley k = 5 and step-wise, V0, V1, full;
  SPEC GP-11 "Level B with εΔq 0.756237 vs full 0.751987"); Taylor components equal raw oracle
  Greeks x moves (independent closed form ``tests/_p3_oracle.py``) for Levels A, B, B+ and the
  exclusive avg mode (delta_convexity info row); gamma–theta info rows from the oracle (GP-03).
- Additivity: per position |Σ explain + residual - actual| <= 1e-12·max(|V0|, |V1|)·|N| in every
  method block; revaluation blocks with a model actual have |residual| <= 1e-12·max|V|·|N|;
  totals by fund / underlying / structure equal math.fsum of the rows (1e-12·Σ|rows|); pivot
  round trip.
- Equity exactness: Taylor delta = revaluation spot = E·ΔS, residual |·| <= 1e-12·|E|·S.
- Deterministic rerun with a Monte Carlo row (rtol 1e-15, equal strings and flags), seed=None
  replay, Generator seeds, and the ``columns()`` round trip.
- Model-parameter rows (Heston with moving snapshot IVs), labels across every §0.4 result type,
  config echo, mark_model_gap, cross-check "full", split_spot, input validation.
- book1=None (§9.2) equals a run with a book1 built by hand (expiring legs dropped, tau rolled
  to t1, under both tau sources), with expiry rows settling at S1 / the settlement against the
  oracle V0 (review R4-4).

Golden values come from contract literals, the oracle or in-test arithmetic, never from the code
under test.

Sources: Phase 3 interface contract §0.4, §6, §7 (GP-11), §8 (GP-03), §9.1, §9.2, §9.7;
SPEC_GREEK_PNL_ATTRIBUTION §3.6-§3.8, §5.2, §7.2 #3, §8 Phase 3; catalog GP.C07, GP.C14;
ERRATA GP-03, GP-04, GP-11, GP-16, GP-19, GP-25, GP-27.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.attribution import result as R
from dlab.attribution.report import attribute
from dlab.attribution.result import AttributionConfig, AttributionResult
from dlab.attribution.taylor import DELTA_CONVEXITY_LABEL, TRUNCATION
from dlab.core.daycount import to_utc_instant
from dlab.core.result import validate_measure
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

T0 = to_utc_instant(B.T_THU, "t0")
T1 = to_utc_instant(B.T_FRI, "t1")
DT = 1.0 / 365.0


def _comp(res, pid, comp, method=None) -> float:
    kw = {"position_id": pid, "component": comp}
    if method is not None:
        kw["method"] = method
    sel = res.select(**kw)
    assert sel.n_rows == 1, (pid, comp, method, sel.n_rows)
    return float(sel.value[0])


# --------------------------------------------------------------------------------------------- #
# the GP-11 point (contract §7): call K = 95, tau0 = .5 via expiry_at, N = 1
# --------------------------------------------------------------------------------------------- #
GP11_EXP = B.instant_after(B.T_THU, 0.5)
GP11_0 = dict(S=100.0, sigma=0.30, r=0.05, q=0.02)
GP11_1 = dict(S=101.0, sigma=0.31, r=0.051, q=0.025)


def _gp11_book(as_of=T0, qty=1.0) -> Book:
    return Book.from_arrays(position_id=["GP11"], instrument_id=["GP11-C-95"], underlying_id="U",
                            quantity=qty, multiplier=1.0, as_of=as_of, right="call", strike=95.0,
                            expiry=B.tau_between(as_of, GP11_EXP), expiry_at=GP11_EXP, fund_id="F-GP")


def _gp11_snap(as_of, st) -> MarketSnapshot:
    tau = B.tau_between(as_of, GP11_EXP)
    mark = float(orc.price(st["S"], 95.0, tau, st["r"], st["sigma"], st["q"], "call"))
    return MarketSnapshot(as_of, {"U": st["S"]}, st["r"], div_yield={"U": st["q"]},
                          implied_vol={"GP11-C-95": st["sigma"]}, option_mark={"GP11-C-95": mark})


GP11_S0, GP11_S1 = _gp11_snap(T0, GP11_0), _gp11_snap(T1, GP11_1)
SHAPLEY_GP11 = {"time": -0.0247720098, "spot": 0.6603641248, "vol": 0.2547530753, "rate": 0.0270879288,
                "div": -0.1654460774}
STEPWISE_GP11 = {"time": -0.0248521486, "spot": 0.6642149942, "vol": 0.2528819710, "rate": 0.0274072587,
                 "div": -0.1676650335}
FULL_GP11 = 0.751987041771


def test_gp11_point_through_attribute_shapley_and_stepwise():
    res = attribute(_gp11_book(), GP11_S0, GP11_S1, config=AttributionConfig(method="shapley",
                                                                            cross_check=("stepwise",)))
    for comp, val in SHAPLEY_GP11.items():
        assert_close(_comp(res, "GP11", comp, "shapley"), val, atol=1e-9)
    for comp, val in STEPWISE_GP11.items():
        assert_close(_comp(res, "GP11", comp, "stepwise"), val, atol=1e-9)
    for m in ("shapley", "stepwise"):
        assert_close(_comp(res, "GP11", "actual", m), FULL_GP11, atol=1e-11)
        assert abs(_comp(res, "GP11", "residual", m)) <= 1e-12 * 12.412438913221
    assert res.truncation is None and res.level is None and res.greek_eval is None


def test_gp11_point_unlisted_q_goes_to_other():
    cfg = AttributionConfig(method="stepwise", step_order=("t", "S", "sigma", "r"), cross_check=())
    res = attribute(_gp11_book(), GP11_S0, GP11_S1, config=cfg)
    assert_close(_comp(res, "GP11", "other"), -0.1676650335, atol=1e-9)
    assert abs(_comp(res, "GP11", "residual")) <= 1e-12 * 12.42
    assert res.select(position_id="GP11", role="explain").has_flag("unlisted_factor_moved").all()


def _oracle_greeks(st, tau, K=95.0, right="call"):
    return orc.greeks(st["S"], K, tau, st["r"], st["sigma"], st["q"], right)


@pytest.mark.parametrize("level", ["A", "B", "B+"])
def test_taylor_components_equal_oracle_greeks_times_moves(level):
    N = 7.0
    res = attribute(_gp11_book(qty=N), GP11_S0, GP11_S1, config=AttributionConfig(level=level))
    g = _oracle_greeks(GP11_0, 0.5)
    dS, ds, dr, dq = 1.0, 0.31 - 0.30, 0.051 - 0.05, 0.025 - 0.02
    ref = {"delta": N * g["delta"] * dS, "gamma": N * 0.5 * g["gamma"] * dS * dS, "vega": N * g["vega"] * ds,
           "theta": N * g["theta"] * DT, "rho": N * g["rho"] * dr, "epsilon": N * g["epsilon"] * dq,
           "vanna": N * g["vanna"] * dS * ds, "volga": N * 0.5 * g["volga"] * ds * ds,
           "charm": N * g["charm"] * dS * DT, "veta": N * g["veta"] * ds * DT,
           "theta_tt": N * 0.5 * float(orc.theta_tt_pde(100.0, 95.0, 0.5, 0.05, 0.30, 0.02, "call")) * DT * DT}
    names = {"A": ("delta", "gamma", "vega", "theta"),
             "B": ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm")}
    names["B+"] = names["B"] + ("veta", "theta_tt")
    got = res.select(method="taylor", role="explain")
    assert tuple(got.component.tolist()) == names[level]
    for c in names[level]:
        rtol = 1e-6 if c == "theta_tt" else 1e-12
        assert_close(_comp(res, "GP11", c, "taylor"), ref[c], rtol=rtol, label=c)
    assert res.truncation == TRUNCATION[level] and res.level == level
    if level == "B":                     # SPEC GP-11: Level B with εΔq 0.756237 vs full 0.751987
        assert_close(math.fsum(got.value.tolist()) / N, 0.756237, atol=1e-6)
        assert_close(_comp(res, "GP11", "actual", "taylor") / N, 0.751987, atol=1e-6)


def test_avg_mode_components_and_delta_convexity():
    """avg: ½(g0 + g1)·move for delta, vega, theta, rho, epsilon; no second-order term (GP-04)."""
    N = 3.0
    res = attribute(_gp11_book(qty=N), GP11_S0, GP11_S1, config=AttributionConfig(level=None))
    assert res.greek_eval == "avg" and res.level is None and not res.point_in_time
    g0 = _oracle_greeks(GP11_0, 0.5)
    g1 = _oracle_greeks(GP11_1, 0.5 - DT)
    moves = {"delta": 1.0, "vega": 0.01, "theta": DT, "rho": 0.001, "epsilon": 0.005}
    ex = res.select(method="taylor", role="explain")
    assert tuple(ex.component.tolist()) == ("delta", "vega", "theta", "rho", "epsilon")
    for c, mv in moves.items():
        assert_close(_comp(res, "GP11", c, "taylor"), N * 0.5 * (g0[c] + g1[c]) * mv, rtol=1e-11, label=c)
    conv = res.select(component="delta_convexity")
    assert conv.role.tolist() == ["info"]
    assert_close(conv.value[0], N * 0.5 * (g1["delta"] - g0["delta"]) * 1.0, rtol=1e-11)
    assert res.select(method="taylor", role=("explain", "residual", "actual", "info")) \
        .has_flag("uses_t1_information").all()
    assert not res.select(method="shapley").has_flag("uses_t1_information").any()
    assert not res.select(role="cash").has_flag("uses_t1_information").any()
    assert res.truncation == TRUNCATION["avg"]
    assert DELTA_CONVEXITY_LABEL.endswith("(GP-25)")


def test_gamma_theta_info_rows_match_the_closed_form():
    """GP-03: gamma_theta_net = N½ΓS0²[(ΔS/S0)² - σ0²Δt], carry = N(rV0 - bS0Δ0)Δt (info rows)."""
    N = 5.0
    res = attribute(_gp11_book(qty=N), GP11_S0, GP11_S1, config=AttributionConfig(gamma_theta=True))
    g = _oracle_greeks(GP11_0, 0.5)
    S0, dS, sig, r, q = 100.0, 1.0, 0.30, 0.05, 0.02
    net = N * 0.5 * g["gamma"] * S0 * S0 * ((dS / S0) ** 2 - sig * sig * DT)
    carry = N * (r * g["value"] - (r - q) * S0 * g["delta"]) * DT
    assert_close(_comp(res, "GP11", "gamma_theta_net"), net, rtol=1e-12)
    assert_close(_comp(res, "GP11", "carry"), carry, rtol=1e-12)
    gt = res.diagnostics["gamma_theta"]
    assert gt["position_id"].tolist() == ["GP11"]
    assert_close(gt["realized_sq_return"][0], 1e-4, rtol=1e-14)
    assert_close(gt["implied_var"][0], 0.09 * DT, rtol=1e-14)
    assert set(res.select(role="info").measure.tolist()) == {"Q"}
    # identity: gamma + theta = gamma_theta_net + carry (BS Greeks)
    assert_close(_comp(res, "GP11", "gamma", "taylor") + _comp(res, "GP11", "theta", "taylor"),
                 net + carry, rtol=1e-12)


def test_b_plus_requires_a_black_scholes_european_policy():
    am = Book.from_arrays(position_id=["AM", "EU"], instrument_id=["U-AM", "U-EU"], underlying_id="U",
                          quantity=1.0, as_of=T0, right="put", style=["american", "european"],
                          strike=95.0, expiry=0.5, expiry_at=GP11_EXP)
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 51}))
    with pytest.raises(ValueError, match=r"'B\+'.*'AM'"):
        attribute(am, GP11_S0, GP11_S1, config=AttributionConfig(level="B+"), policy=pol)


# --------------------------------------------------------------------------------------------- #
# additivity, totals, pivots, equity exactness
# --------------------------------------------------------------------------------------------- #
def _fund_b_run(config=AttributionConfig(), **kw):
    s0, s1 = B.fund_b_snapshots()
    return attribute(B.fund_b(B.T_FRI), s0, s1, config=config, **kw), s0, s1


def _oracle_values(book, s0, s1, pid):
    i = book.position_id.tolist().index(pid)
    if book.kind[i] == "equity":
        u = str(book.underlying_id[i])
        return s0.spot[u], s1.spot[u]
    u, iid = str(book.underlying_id[i]), str(book.instrument_id[i])
    t0 = B.tau_between(s0.as_of, book.expiry_at[i])
    t1 = B.tau_between(s1.as_of, book.expiry_at[i])
    K, right = float(book.strike[i]), str(book.right[i])
    v0 = float(orc.price(s0.spot[u], K, t0, s0.rate, s0.implied_vol[iid], s0.div_yield[u], right))
    v1 = float(orc.price(s1.spot[u], K, t1, s1.rate, s1.implied_vol[iid], s1.div_yield[u], right))
    return v0, v1


ALL_BLOCKS = AttributionConfig(cross_check=("shapley", "stepwise", "full"))


@pytest.mark.parametrize("config", [ALL_BLOCKS, AttributionConfig(level="B+", cross_check=("stepwise",)),
                                    AttributionConfig(method="stepwise", split_spot=True,
                                                      cross_check=("shapley",)),
                                    AttributionConfig(actual_source="marks", level=None)],
                         ids=["B+all", "B+", "split_spot", "avg_marks"])
def test_per_position_additivity_in_every_block(config):
    res, s0, s1 = _fund_b_run(config)
    book = B.fund_b(B.T_FRI)
    for m in config.methods:
        blk = res.select(method=m, role=("explain", "residual", "actual"))
        for pid in sorted(set(blk.position_id.tolist())):
            rows = blk.select(position_id=pid)
            ex = rows.select(role="explain").value
            resid = rows.select(role="residual").value[0]
            act = rows.select(role="actual").value[0]
            v0, v1 = _oracle_values(book, s0, s1, pid)
            N = float(book.units[book.position_id.tolist().index(pid)])
            tol = 1e-12 * max(abs(v0), abs(v1)) * abs(N)
            assert abs(math.fsum(ex.tolist()) + resid - act) <= tol, (m, pid)
            if m != "taylor" and config.actual_source == "model":
                assert abs(resid) <= tol, (m, pid, resid)


@pytest.mark.parametrize("by", [("fund_id",), ("underlying_id",), ("structure_id",),
                                ("fund_id", "structure_id"), ()])
def test_totals_equal_fsum_of_rows_for_every_component(by):
    res, _, _ = _fund_b_run(ALL_BLOCKS, fund_cash={"F1": 2.5e5})
    for m in res.methods:
        roles = ("explain", "residual", "actual", "event", "cash")
        tot = res.totals(by, method=m, roles=roles)
        rows = res.select(method=m, role=roles)
        for g in range(tot.n_groups):
            lab = tot.index_labels[g]
            for j, comp in enumerate(tot.columns):
                mask = rows.component == comp
                for k, key in enumerate(by):
                    mask &= getattr(rows, key) == lab[k]
                vals = rows.value[mask]
                assert tot.n_rows[g, j] == vals.size
                if vals.size == 0:                               # absent cell: NaN, never 0.0
                    assert math.isnan(tot.values[g, j])
                    continue
                ref = math.fsum(vals.tolist())
                assert abs(tot.values[g, j] - ref) <= 1e-12 * max(math.fsum(np.abs(vals).tolist()), 1e-300), \
                    (m, by, lab, comp)


def test_pivot_round_trip_maps_cells_back_to_rows():
    res, _, _ = _fund_b_run()
    piv = res.pivot(("position_id",), method="taylor")
    blk = res.select(method="taylor", role=("explain", "residual", "actual"))
    seen = 0
    for g in range(piv.n_groups):
        pid = piv.index_labels[g, 0]
        for j, comp in enumerate(piv.columns):
            sel = blk.select(position_id=pid, component=comp)
            assert sel.n_rows == piv.n_rows[g, j] == 1
            assert_close(piv.values[g, j], sel.value[0], rtol=1e-15, atol=1e-300)
            seen += 1
    assert seen == blk.n_rows


def test_equity_exactness_taylor_equals_revaluation_equals_E_dS():
    s0, s1 = B.book_a_snapshots()
    res = attribute(B.book_a(B.T_FRI), s0, s1, config=ALL_BLOCKS)
    E, dS = 300.0, 2.0
    assert_close(_comp(res, "P3", "delta", "taylor"), E * dS, rtol=1e-15)
    for m in ("shapley", "stepwise"):
        assert_close(_comp(res, "P3", "spot", m), E * dS, rtol=1e-15)
        for c in ("time", "vol", "rate", "div"):
            assert _comp(res, "P3", c, m) == 0.0
    assert_close(_comp(res, "P3", "other", "full"), E * dS, rtol=1e-15)
    for c in ("gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm"):
        assert _comp(res, "P3", c, "taylor") == 0.0
    for m in res.methods:
        assert abs(_comp(res, "P3", "residual", m)) <= 1e-12 * E * 102.0
        assert_close(_comp(res, "P3", "actual", m), E * dS, rtol=1e-15)
    eq = res.select(position_id="P3", role=("explain", "residual"))
    assert set(eq.measure.tolist()) == {"traded"} and set(eq.model_id.tolist()) == {"equity"}


def test_full_cross_check_has_zero_residual_with_a_model_actual():
    res, _, _ = _fund_b_run(AttributionConfig(cross_check=("full",)))
    full = res.select(method="full")
    assert set(full.select(role="explain").component.tolist()) == {"other"}
    assert (np.abs(full.select(role="residual").value) <= 1e-12 * 1e5).all()       # |res| <= 1e-12·max|V|·|N|
    res_m, _, _ = _fund_b_run(AttributionConfig(cross_check=("full",), actual_source="marks"))
    gap = res_m.select(component="mark_model_gap")
    for pid in gap.position_id.tolist():
        assert_close(_comp(res_m, pid, "residual", "full"), _comp(res_m, pid, "mark_model_gap"),
                     rtol=1e-12, atol=1e-12)


def test_mark_model_gap_info_row():
    s0, s1 = B.book_a_snapshots()
    marks1 = dict(s1.option_mark)
    marks1["A-C-100"] += 0.05
    s1b = MarketSnapshot(s1.as_of, dict(s1.spot), s1.rate, div_yield=dict(s1.div_yield),
                         implied_vol=dict(s1.implied_vol), option_mark=marks1)
    res = attribute(B.book_a(B.T_FRI), s0, s1b)
    gap = res.select(component="mark_model_gap")
    assert sorted(gap.position_id.tolist()) == ["P1", "P2"]       # option rows only
    assert_close(_comp(res, "P1", "mark_model_gap"), 1000.0 * 0.05, rtol=1e-9)
    assert abs(_comp(res, "P2", "mark_model_gap")) <= 1e-10 * 500.0 * 3.3
    nomark = MarketSnapshot(s1.as_of, dict(s1.spot), s1.rate, div_yield=dict(s1.div_yield),
                            implied_vol=dict(s1.implied_vol))
    res2 = attribute(B.book_a(B.T_FRI), s0, nomark)
    assert res2.select(component="mark_model_gap").n_rows == 0


def test_split_spot_components_telescope():
    s0, s1 = B.book_a_snapshots()
    res = attribute(B.book_a(B.T_FRI), s0, s1, config=AttributionConfig(method="stepwise", split_spot=True))
    ex = res.select(position_id="P1", role="explain")
    assert "spot" not in ex.component.tolist()
    assert {"spot_delta", "spot_gamma_higher"} <= set(ex.component.tolist())
    v0, v1 = _oracle_values(B.book_a(B.T_FRI), s0, s1, "P1")
    total = math.fsum(ex.value.tolist())
    assert abs(total - _comp(res, "P1", "actual")) <= 1e-12 * max(v0, v1) * 1000.0


# --------------------------------------------------------------------------------------------- #
# determinism, seeds, columns round trip
# --------------------------------------------------------------------------------------------- #
MC_POLICY = PricingPolicy(by_position={"L2": PricerSpec("monte_carlo", {"n_paths": 2000})})


def _four_leg(seed=0, **kw):
    s0, s1 = B.four_leg_snapshots()
    return attribute(B.four_leg_book(B.T_THU), s0, s1, policy=MC_POLICY, seed=seed, **kw)


def _assert_same_rows(a: AttributionResult, b: AttributionResult) -> None:
    for f in R.STRING_FIELDS:
        assert getattr(a, f).tolist() == getattr(b, f).tolist(), f
    assert a.flags.tolist() == b.flags.tolist()
    fin = np.isfinite(a.value)
    assert (fin == np.isfinite(b.value)).all()
    assert_close(a.value[fin], b.value[fin], rtol=1e-15, atol=1e-300)


def test_deterministic_rerun_with_a_monte_carlo_row():
    a, b = _four_leg(), _four_leg()
    _assert_same_rows(a, b)
    assert a.select(position_id="L2").has_flag("monte_carlo").all()
    shp = a.select(method="shapley", position_id="L2")
    v0 = float(orc.price(100.0, 110.0, 1.0, 0.04, 0.18, 0.013, "call"))
    assert abs(math.fsum(shp.select(role="explain").value.tolist()) - shp.select(role="actual").value[0]) \
        <= 1e-12 * 1.5 * v0 * 100.0                  # common random numbers: Shapley telescopes
    c = _four_leg(seed=12345)
    assert not np.allclose(c.select(position_id="L2", role="actual").value,
                           a.select(position_id="L2", role="actual").value, rtol=0.0, atol=1e-12)


def test_seed_none_replays_with_the_recorded_seed():
    a = _four_leg(seed=None)
    assert a.diagnostics["seed_drawn"] is True
    b = _four_leg(seed=a.diagnostics["seed"])
    _assert_same_rows(a, b)
    g = _four_leg(seed=np.random.default_rng(7))
    assert g.diagnostics["seed_from_generator"] is True
    _assert_same_rows(g, _four_leg(seed=g.diagnostics["seed"]))


def test_columns_round_trip_rebuilds_the_rows():
    a = _four_leg(fund_cash={"F4": 1e5})
    cols = a.columns()
    rebuilt = AttributionResult(**{k: cols[k] for k in R.ROW_FIELDS}, period_start=cols["period_start"][0],
                                period_end=cols["period_end"][0], dt=a.dt, day_count=str(cols["day_count"][0]),
                                tau_source=str(cols["tau_source"][0]), point_in_time=a.point_in_time,
                                config=a.config, truncation=a.truncation, units=dict(a.units),
                                diagnostics={})
    _assert_same_rows(a, rebuilt)
    assert set(cols["level"][cols["method"] == "taylor"].tolist()) == {"B"}
    assert set(cols["level"][cols["method"] == "shapley"].tolist()) == {""}
    assert set(cols["day_count"].tolist()) == {"ACT/365F"} and set(cols["vol_move"].tolist()) == {"sticky_strike"}
    assert set(cols["actual_source"].tolist()) == {"model"} and set(cols["tau_source"].tolist()) == {"expiry_at"}


def test_result_echoes_the_run():
    res = _four_leg()
    assert (res.primary_method, res.methods) == ("taylor", ("taylor", "shapley"))
    assert (res.level, res.greek_eval, res.vol_move, res.actual_source) == ("B", "t0", "sticky_strike", "model")
    assert res.step_order == res.factors == ("t", "S", "sigma", "r", "q")
    assert res.model_ids == ("black_scholes", "cash", "equity", "monte_carlo")
    assert res.measures == ("Q", "traded")
    assert res.day_count == "ACT/365F" and res.tau_source == "expiry_at" and res.point_in_time
    assert_close(res.dt, DT, rtol=1e-15)
    assert res.diagnostics["crn"] is True and res.diagnostics["seed"] == 0


# --------------------------------------------------------------------------------------------- #
# model-parameter rows, labels, book1=None, validation
# --------------------------------------------------------------------------------------------- #
def test_heston_row_with_moving_snapshot_ivs():
    s0, s1 = B.four_leg_snapshots()
    iv1 = dict(s1.implied_vol)
    iv1["X-C-100"] = 0.45                                       # the Heston row's snapshot IV jumps
    s1b = MarketSnapshot(s1.as_of, dict(s1.spot), s1.rate, div_yield=dict(s1.div_yield), implied_vol=iv1,
                         option_mark=dict(s1.option_mark))
    pol = PricingPolicy(by_position={"L1": B.heston_spec()})
    res = attribute(B.four_leg_book(B.T_THU), s0, s1b, policy=pol)
    for c in ("vega", "vanna", "volga"):
        assert _comp(res, "L1", c, "taylor") == 0.0
    assert _comp(res, "L1", "vol", "shapley") == 0.0
    l1 = res.select(position_id="L1")
    assert l1.has_flag("model_state_frozen").all()
    assert set(l1.select(role=("explain", "residual")).measure.tolist()) == {"Q-model:heston"}
    assert not res.select(position_id="L2").has_flag("model_state_frozen").any()


def _labels_ok(labels, *, allow_p=False):
    labels = [labels] if isinstance(labels, str) else list(np.asarray(labels).ravel().tolist())
    assert labels
    for lab in labels:
        if isinstance(lab, tuple):
            for x in lab:
                validate_measure(x)
            continue
        validate_measure(lab)
        if not allow_p:
            assert not (lab == "P" or lab.startswith("P-forecast:")), lab


def _units_ok(units):
    assert len(units) >= 1
    for k, v in dict(units).items():
        assert isinstance(k, str) and isinstance(v, str) and v


def _result_objects():
    from dlab.attribution import infographic as I
    from dlab.attribution.revaluation import full_revaluation
    from dlab.attribution.states import factor_states
    from dlab.attribution.taylor import taylor_terms
    from dlab.attribution.variance import gamma_theta
    from dlab.core.result import GreekVector
    from dlab.data.synthetic import bs_chain
    from dlab.exposure.aggregation import exposure
    from dlab.exposure.quality import parity_quality
    from dlab.exposure.scenarios import revalue_grid
    from dlab.exposure.translate import translate
    from dlab.greeks.units import DisplayGreeks

    book = B.book_a(B.T_FRI)
    s0, s1 = B.book_a_snapshots()
    g = GreekVector(delta=0.5, gamma=0.02, vega=15.0, theta=-29.2, rho=1.0)
    st = factor_states(book, s0, s1)
    disp = DisplayGreeks({"delta_units": 0.5, "gamma_units": 0.02, "vega": 0.15, "theta": -0.08}, spot=100.0)
    chain = bs_chain(100.0, 0.05, 0.02, lambda K, tau: 0.2, [0.25, 1.0], np.linspace(80.0, 120.0, 5),
                     rel_spread=0.02, noise=0.0)
    return {
        "TaylorTerms": (lambda: taylor_terms(g, dS=1.0, dsigma=0.01, dt=DT, level="A"), "measure"),
        "GammaTheta": (lambda: gamma_theta(gamma=0.02, theta=-29.2, delta=0.5, value=6.0, S0=100.0, sigma0=0.2,
                                           dS=1.0, dt=DT, r=0.0, q=0.0), "measure"),
        "ParameterInference": (lambda: I.infer_bs_parameters(disp), "measure"),
        "InfographicTable": (lambda: I.reproduce_infographic(), "measure"),
        "SignTable": ("sign_table_data", "measure"),
        "ValueCurve": ("value_curve_data", "measure"),
        "Waterfall": ("waterfall_data", "measures"),
        "GridResult": (lambda: revalue_grid(book, s0), "measures"),
        "Translation": (lambda: translate(book, s0), "measure"),
        "ParityQuality": (lambda: parity_quality(chain), "measure"),
        "RevalResult": (lambda: full_revaluation(book, st), "measure"),
        "AttributionResult": (lambda: attribute(book, s0, s1), "measure"),
        "Exposure": (lambda: exposure(book, s0), "measures"),
    }


@pytest.mark.parametrize("name", ["TaylorTerms", "GammaTheta", "ParameterInference", "InfographicTable",
                                  "SignTable", "ValueCurve", "Waterfall", "GridResult", "Translation",
                                  "ParityQuality", "RevalResult", "AttributionResult", "Exposure"])
def test_every_result_type_carries_a_measure_label_and_units(name):
    make, field = _result_objects()[name]
    if isinstance(make, str):                                   # B7 plot-data objects (dlab.viz)
        V = pytest.importorskip("dlab.viz.attribution")
        fn = getattr(V, make, None)
        if fn is None:
            pytest.skip(f"dlab.viz.attribution.{make} is not available yet (B7 lands after G5)")
        if make == "waterfall_data":
            s0, s1 = B.book_a_snapshots()
            obj = fn(attribute(B.book_a(B.T_FRI), s0, s1), position_id="P1")
            field = "measures" if hasattr(obj, "measures") else "measure"
        else:
            obj = fn()
    else:
        obj = make()
    _labels_ok(getattr(obj, field))
    if name == "Translation":
        _labels_ok([m for m in obj.beta_measure.tolist() if m], allow_p=True) if any(obj.beta_measure.tolist()) \
            else None
    _units_ok(obj.units)


def test_every_row_label_is_valid_and_p_never_appears():
    case = B.events_case()
    for src in ("model", "marks"):
        res = attribute(case.book0, case.snap0, case.snap1, book1=case.book1, trades=case.trades,
                        config=AttributionConfig(actual_source=src, cross_check=("shapley", "full")))
        for m in set(res.measure.tolist()):
            validate_measure(m)
            assert m in ("Q", "traded")
        assert set(res.select(role="cash").measure.tolist()) == {"traded"}
        act = res.select(role="actual")
        assert set(act.measure.tolist()) == ({"traded"} if src == "marks" else {"Q", "traded"})


#: "Y" book for the book1=None check: instrument -> (right, K, expiry_at, n0); 50 shares added
Y_LONG = B.instant_after(B.T_THU, 0.5)
Y_LEGS = {"Y-C-100": ("call", 100.0, Y_LONG, 3.0), "Y-P-95": ("put", 95.0, Y_LONG, -2.0),
          "Y-C-102-EXP": ("call", 102.0, T1, 4.0),                           # expires exactly at t1
          "Y-P-104-EXP": ("put", 104.0, T0 + np.timedelta64(12, "h"), 1.0)}  # expires mid-period
Y_ST0 = {"S": 100.0, "sigma": 0.2, "r": 0.03, "q": 0.01}
Y_ST1 = {"S": 102.7, "sigma": 0.21, "r": 0.031, "q": 0.01}
_US_PER_YEAR = 365 * 86_400 * 1_000_000


def _tau_by_hand(t, at) -> float:
    """ACT/365F year fraction from whole microseconds (written here, not dlab's daycount)."""
    return float((np.datetime64(at, "us") - np.datetime64(t, "us")).astype(np.int64)) / _US_PER_YEAR


def _y_snapshot(t, st) -> MarketSnapshot:
    iv, mk = {}, {}
    for iid, (right, K, at, _) in Y_LEGS.items():
        tau = _tau_by_hand(t, at)
        if tau > 0.0:
            iv[iid] = st["sigma"]
            mk[iid] = float(orc.price(st["S"], K, tau, st["r"], st["sigma"], st["q"], right))
    return MarketSnapshot(t, {"Y": st["S"]}, st["r"], div_yield={"Y": st["q"]}, implied_vol=iv, option_mark=mk)


def _y_book(t, iids, expiry) -> Book:
    """Options ``iids`` plus 50 shares at ``t``; ``expiry`` maps instrument -> year fraction."""
    n = len(iids)
    return Book.from_arrays(
        position_id=list(iids) + ["Y-SH"], instrument_id=list(iids) + ["Y-SH"], underlying_id="Y",
        quantity=[Y_LEGS[i][3] for i in iids] + [50.0], as_of=t, kind=["option"] * n + ["equity"],
        right=[Y_LEGS[i][0] for i in iids] + [""], strike=[Y_LEGS[i][1] for i in iids] + [np.nan],
        expiry=[expiry[i] for i in iids] + [np.nan], expiry_at=[Y_LEGS[i][2] for i in iids] + [None],
        fund_id="F-Y", structure_id="S-Y")


@pytest.mark.parametrize("tau_source", ["expiry_at", "roll"])
def test_book1_none_equals_a_hand_built_book1(tau_source):
    """§9.2: book1=None means book0 minus the options expiring by t1, at as_of = t1, with each
    option's expiry rolled to tau1. The derived run equals a run with book1 built here by hand
    (expiring legs dropped; expiry = year fraction t1 -> expiry_at under "expiry_at", expiry0 - Δt
    under "roll"), and the expiry rows settle at S1 (instant t1) or at the supplied settlement
    (mid-period), valued against the oracle V0 (review R4-4)."""
    cfg = AttributionConfig(tau_source=tau_source)
    s0, s1 = _y_snapshot(T0, Y_ST0), _y_snapshot(T1, Y_ST1)
    tau0 = {i: _tau_by_hand(T0, leg[2]) for i, leg in Y_LEGS.items()}
    b0 = _y_book(T0, list(Y_LEGS), tau0)
    live = ["Y-C-100", "Y-P-95"]
    tau1 = {i: (_tau_by_hand(T1, Y_LEGS[i][2]) if tau_source == "expiry_at" else tau0[i] - DT) for i in live}
    hand = _y_book(T1, live, tau1)
    a = attribute(b0, s0, s1, config=cfg, settlement={"Y": 103.5})
    b = attribute(b0, s0, s1, config=cfg, book1=hand, settlement={"Y": 103.5})
    _assert_same_rows(a, b)
    assert a.diagnostics["book1_derived"] and not b.diagnostics["book1_derived"]
    assert sorted(set(a.select(role="actual").position_id.tolist())) == ["Y-C-100", "Y-P-95", "Y-SH"]
    for iid, S_settle, src in (("Y-C-102-EXP", Y_ST1["S"], "S1"), ("Y-P-104-EXP", 103.5, "settlement")):
        right, K, _, n0 = Y_LEGS[iid]
        v0 = float(orc.price(Y_ST0["S"], K, tau0[iid], Y_ST0["r"], Y_ST0["sigma"], Y_ST0["q"], right))
        pay = max(S_settle - K, 0.0) if right == "call" else max(K - S_settle, 0.0)
        sel = a.select(position_id=iid, component="expiry")
        assert sel.n_rows == 1 and sel.has_flag("expired_in_period").all()
        assert_close(sel.value[0], n0 * 100.0 * (pay - v0), rtol=1e-10)
        assert a.diagnostics["expiry"][iid]["settle_source"] == src
    d = a.diagnostics["nav_identity"]
    assert abs(d["gap"]) <= 1e-12 * d["scale"]


@pytest.mark.parametrize("kw, match", [
    (dict(config="taylor"), r"config must be a dlab.attribution.result.AttributionConfig"),
    (dict(policy=None), r"policy must be a dlab.exposure.pricing.PricingPolicy"),
    (dict(book1="b"), r"book1 must be a dlab.exposure.book.Book or None"),
    (dict(settlement={"X": -1.0}), r"settlement\['X'\] must be >= 0"),
    (dict(dividends={"X-SH": float("inf")}), r"±inf"),
    (dict(trades="T"), r"trades must be a sequence"),
    (dict(check_as_of=1), r"check_as_of must be a bool"),
    (dict(fund_cash={"F4": True}), r"fund_cash\['F4'\] must be a real"),
])
def test_input_validation(kw, match):
    s0, s1 = B.four_leg_snapshots()
    with pytest.raises(ValueError, match=match):
        attribute(B.four_leg_book(B.T_THU), s0, s1, **kw)
    with pytest.raises(ValueError, match=r"book0 must be a dlab.exposure.book.Book"):
        attribute([1], s0, s1)
    with pytest.raises(ValueError, match=r"snap1 must be a dlab.core.MarketSnapshot"):
        attribute(B.four_leg_book(B.T_THU), s0, {"X": 1.0})


def test_roll_tau_source_matches_expiry_at_on_whole_period_instants():
    """Under "roll" tau1 = tau0 - Δt; on these fixtures that equals year_fraction(t1, expiry_at)."""
    s0, s1 = B.four_leg_snapshots()
    b0 = B.four_leg_book(B.T_THU)
    a = attribute(b0, s0, s1, config=AttributionConfig(cross_check=()))
    r = attribute(b0, s0, s1, config=AttributionConfig(cross_check=(), tau_source="roll"))
    assert r.tau_source == "roll" and set(r.columns()["tau_source"].tolist()) == {"roll"}
    assert_close(a.value, r.value, rtol=1e-12, atol=1e-12)


def test_dataclass_contract_of_attribute_signature():
    import inspect
    sig = inspect.signature(attribute)
    assert list(sig.parameters) == ["book0", "snap0", "snap1", "config", "policy", "book1", "trades", "settlement",
                                    "fund_cash", "dividends", "seed", "check_as_of"]
    assert sig.parameters["config"].default == AttributionConfig()
    assert sig.parameters["seed"].default == 0 and sig.parameters["check_as_of"].default is True
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in list(sig.parameters.values())[3:])
    assert dataclasses.is_dataclass(AttributionConfig)
