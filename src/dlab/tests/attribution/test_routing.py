"""Edge-case routing of ``attribute`` (contract §9.3): one test per row of the routing table.

No route returns a plausible-looking number silently: each case either follows the documented
route (values checked against the independent closed form ``tests/_p3_oracle.py`` or exact
arithmetic) with its flag, or raises ValueError naming the ids.

Rows: expired in period; missing settlement; short-dated; IV failure at t0; IV failure at t1
only; IV from mark (SPEC §6 A4); ill-posed IV (low_vega); σ -> 0 (incl. at_lower_bound; GP-14
limits, PDE); Dirac cell (R2); engine failure (CRR at σ = .001); Greek not computed (analytic
binomial); model-parameter vol (L4a); vol_basis != bs_iv with Δσ != 0 (HP-28, kernel only);
expiring option closed intraday; stochastic engine (Monte Carlo); the event-valuation routes of
closed (t0) / opened (t1) rows (IV failure and engine failure fall back to the mark, NaN
American IV flagged, absent American IV raises; review R4-3); and the raising cases, where a
stored NaN spot or (marks actual) mark raises exactly like an absent key (review R4-1).

Sources: Phase 3 interface contract §0.2 (L4a, L10), §6 (missing-Greek rule), §7 (IV rules),
§9.2, §9.3, §9.4; SPEC_GREEK_PNL_ATTRIBUTION §6 A4 (edge cases), §10.6 #4; catalog GP.C14;
ERRATA GP-14 (σ -> 0 forward-moneyness limits), GP-16, HP-28.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.attribution.report import attribute
from dlab.attribution.result import AttributionConfig
from dlab.attribution.taylor import taylor_terms
from dlab.core.daycount import to_utc_instant
from dlab.core.result import GreekVector
from dlab.core.snapshot import MarketSnapshot
from dlab.data.schemas import TradeRow
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

T0 = to_utc_instant(B.T_THU, "t0")
T1 = to_utc_instant(B.T_FRI, "t1")
DT = 1.0 / 365.0
R_EXP = B.instant_after(B.T_THU, 0.5)
B_PLUS = AttributionConfig(level="B+")
MARKS = AttributionConfig(actual_source="marks")
SHAPLEY_COMPS = ("time", "spot", "vol", "rate", "div")


def _at(hours: float) -> np.datetime64:
    return T0 + np.timedelta64(int(round(hours * 3600)), "s")


def _book(as_of, legs, *, shares=None) -> Book:
    """legs: (position_id, right, K, expiry_at, qty[, style]); instrument_id = 'R-' + pid."""
    t = to_utc_instant(as_of, "as_of")
    pid, iid, kind, right, K, tau, at, qty, style = [], [], [], [], [], [], [], [], []
    for leg in legs:
        p, rt, k, a, n = leg[:5]
        pid.append(p), iid.append("R-" + p), kind.append("option"), right.append(rt), K.append(k)
        tt = B.tau_between(t, a)
        tau.append(tt if tt >= 0 else np.nan), at.append(a), qty.append(n)
        style.append(leg[5] if len(leg) > 5 else "european")
    if shares is not None:
        pid.append("SH"), iid.append("R-SH"), kind.append("equity"), right.append(""), K.append(np.nan)
        tau.append(np.nan), at.append(None), qty.append(shares), style.append("")
    return Book.from_arrays(position_id=pid, instrument_id=iid, underlying_id="R", quantity=qty, as_of=t,
                            kind=kind, right=right, strike=K, expiry=tau, expiry_at=at, style=style,
                            fund_id="F-R")


def _snap(as_of, legs, *, S, r=0.05, q=0.02, iv=None, mark=None, drop_iv=(), source="routing") -> MarketSnapshot:
    """IV per leg from ``iv`` (default .2), oracle marks unless overridden in ``mark``; legs whose tau
    is < 0 at as_of are left out; ``drop_iv`` removes IV keys."""
    t = to_utc_instant(as_of, "as_of")
    iv = iv or {}
    mark = mark or {}
    ivs, mks = {}, {}
    for leg in legs:
        p, rt, k, a = leg[:4]
        tau = B.tau_between(t, a)
        if tau < 0:
            continue
        sig = iv.get(p, 0.2)
        if p not in drop_iv:
            ivs["R-" + p] = sig
        mks["R-" + p] = mark[p] if p in mark else float(orc.price(S, k, tau, r, sig, q, rt))
    return MarketSnapshot(t, {"R": S}, r, div_yield={"R": q}, implied_vol=ivs, option_mark=mks, source=source)


def _rows(res, pid, *, method=None, role=None):
    kw = {"position_id": pid}
    if method:
        kw["method"] = method
    if role:
        kw["role"] = role
    return res.select(**kw)


def _comp(res, pid, comp, method="taylor") -> float:
    sel = res.select(position_id=pid, method=method, component=comp)
    assert sel.n_rows == 1, (pid, comp, method, sel.n_rows)
    return float(sel.value[0])


HOLD = ("HOLD", "call", 100.0, R_EXP, 2.0)


# --------------------------------------------------------------------------------------------- #
# expiry routes
# --------------------------------------------------------------------------------------------- #
EXP_MID = T0 + np.timedelta64(12, "h")
EXP_LEG = ("EXP", "put", 104.0, EXP_MID, 3.0)


def test_expired_in_period_goes_to_the_expiry_bucket():
    legs = [HOLD, EXP_LEG]
    s0 = _snap(T0, legs, S=100.0, iv={"EXP": 0.25})
    s1 = _snap(T1, legs, S=101.0, iv={"HOLD": 0.21})
    res = attribute(_book(T0, legs), s0, s1, settlement={"R": 103.0})
    assert res.select(position_id="EXP", role=("explain", "residual", "actual")).n_rows == 0
    v0 = float(orc.price(100.0, 104.0, 0.5 / 365.0, 0.05, 0.25, 0.02, "put"))       # tau0 = 12 hours
    assert_close(_comp(res, "EXP", "expiry"), 3 * 100.0 * (max(104.0 - 103.0, 0.0) - v0), rtol=1e-12)
    assert _rows(res, "EXP").has_flag("expired_in_period").all()
    assert not _rows(res, "EXP").has_flag("missing_settlement").any()
    assert res.diagnostics["expiry"]["EXP"]["settle_source"] == "settlement"
    assert not _rows(res, "HOLD").has_flag("expired_in_period").any()
    assert np.isfinite(_rows(res, "HOLD").value).all()


def test_missing_settlement_is_nan_never_S1():
    legs = [HOLD, EXP_LEG]
    s0 = _snap(T0, legs, S=100.0)
    s1 = _snap(T1, legs, S=101.0)
    res = attribute(_book(T0, legs), s0, s1)
    exp = res.select(position_id="EXP", component="expiry")
    assert exp.n_rows == 1 and math.isnan(exp.value[0])
    assert exp.has_flag("missing_settlement").all() and exp.has_flag("expired_in_period").all()
    assert res.diagnostics["missing_settlement"] == [("EXP", "R")]
    assert res.diagnostics["expiry"]["EXP"]["settle_source"] == "missing"
    assert math.isnan(res.diagnostics["nav_identity"]["rows_total"])


def test_short_dated_reports_taylor_and_model_revaluation():
    sd_exp = T0 + np.timedelta64(36, "h")                    # tau0 = 1.5 days < 2·dt = 2 days
    legs = [("SD", "call", 100.0, sd_exp, 5.0), HOLD]
    s0 = _snap(T0, legs, S=100.0, iv={"SD": 0.3})
    s1 = _snap(T1, legs, S=100.8, iv={"SD": 0.31, "HOLD": 0.205})
    res = attribute(_book(T0, legs), s0, s1, config=MARKS)
    sd = _rows(res, "SD")
    assert sd.has_flag("short_dated").all()
    assert not _rows(res, "HOLD").has_flag("short_dated").any()
    taylor = res.select(position_id="SD", method="taylor", role="explain")
    assert taylor.n_rows == 9 and np.isfinite(taylor.value).all()
    mr = res.select(component="model_revaluation")
    assert mr.position_id.tolist() == ["SD"]
    tau1 = B.tau_between(T1, sd_exp)
    ref = 500.0 * (orc.price(100.8, 100.0, tau1, 0.05, 0.31, 0.02, "call")
                   - orc.price(100.0, 100.0, 1.5 / 365.0, 0.05, 0.3, 0.02, "call"))
    assert_close(mr.value[0], ref, rtol=1e-10)
    assert mr.measure.tolist() == ["Q"] and mr.method.tolist() == ["taylor"]
    assert_close(res.config.short_dated_threshold(DT), 2.0 * DT, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# implied-vol routes
# --------------------------------------------------------------------------------------------- #
ITM = ("ITM", "call", 80.0, R_EXP, 2.0)
SC = AttributionConfig(iv="self_consistent")


def test_iv_failure_at_t0_routes_to_marks():
    legs = [ITM, HOLD]
    s0 = _snap(T0, legs, S=100.0, mark={"ITM": 20.0})        # below S e^{-q tau} - K e^{-r tau} = 20.98
    s1 = _snap(T1, legs, S=101.0)
    res = attribute(_book(T0, legs), s0, s1, config=SC)
    for m in ("taylor", "shapley"):
        ex = res.select(position_id="ITM", method=m, role="explain")
        assert ex.n_rows and np.isnan(ex.value).all(), m
        assert math.isnan(_comp(res, "ITM", "residual", m))
        assert_close(_comp(res, "ITM", "actual", m), 200.0 * (s1.option_mark["R-ITM"] - 20.0), rtol=1e-14)
    rows = _rows(res, "ITM")
    assert rows.has_flag("iv_failed").all() and rows.has_flag("marks_fallback").all()
    assert res.select(position_id="ITM", role="actual").measure.tolist() == ["traded", "traded"]
    assert res.diagnostics["iv_codes"]["ITM"][0] == "below_lower_bound"
    assert not _rows(res, "HOLD").has_flag("iv_failed").any()


@pytest.mark.parametrize("config", [SC, AttributionConfig(iv="self_consistent", level="B+")], ids=["B", "B+"])
def test_iv_failure_at_t1_only(config):
    legs = [ITM, HOLD]
    s0 = _snap(T0, legs, S=100.0, r=0.05, q=0.02)
    s1 = _snap(T1, legs, S=101.0, r=0.051, q=0.021, mark={"ITM": 20.0})
    res = attribute(_book(T0, legs), s0, s1, config=config)
    nan_terms = ("vega", "vanna", "volga") + (("veta",) if config.level == "B+" else ())
    finite_terms = ("delta", "gamma", "theta", "charm", "rho", "epsilon") + \
        (("theta_tt",) if config.level == "B+" else ())
    for c in nan_terms:
        assert math.isnan(_comp(res, "ITM", c)), c
    for c in finite_terms:
        assert math.isfinite(_comp(res, "ITM", c)), c
    sh = res.select(position_id="ITM", method="shapley", role="explain")
    assert np.isnan(sh.value).all()
    assert_close(_comp(res, "ITM", "actual"), 200.0 * (20.0 - s0.option_mark["R-ITM"]), rtol=1e-14)
    assert math.isnan(_comp(res, "ITM", "residual"))
    rows = _rows(res, "ITM")
    assert rows.has_flag("iv_failed").all() and rows.has_flag("marks_fallback").all()


def test_iv_from_mark_when_the_snapshot_iv_is_missing():
    legs = [("M", "call", 105.0, R_EXP, 4.0)]
    s0 = _snap(T0, legs, S=100.0, iv={"M": 0.22})
    s1 = _snap(T1, legs, S=100.5, iv={"M": 0.23}, drop_iv=("M",))      # mark kept, IV key absent
    assert "R-M" not in s1.implied_vol
    res = attribute(_book(T0, legs), s0, s1)
    tau0, tau1 = 0.5, B.tau_between(T1, R_EXP)
    sig1 = float(orc.implied_vol(s1.option_mark["R-M"], 100.5, 105.0, tau1, 0.05, 0.02, "call"))
    assert_close(sig1, 0.23, rtol=1e-10)
    vega0 = float(orc.vega(100.0, 105.0, tau0, 0.05, 0.22, 0.02, "call"))
    assert_close(_comp(res, "M", "vega"), 400.0 * vega0 * (sig1 - 0.22), rtol=1e-9)
    rows = _rows(res, "M")
    assert rows.has_flag("iv_from_mark").all() and not rows.has_flag("iv_failed").any()
    assert np.isfinite(rows.value).all()


def test_ill_posed_iv_keeps_the_finite_sigma():
    lv_exp = B.instant_after(B.T_THU, 0.03)
    legs = [("LV", "call", 160.0, lv_exp, 10.0), HOLD]
    s0 = _snap(T0, legs, S=100.0, iv={"LV": 0.35})
    s1 = _snap(T1, legs, S=100.2, iv={"LV": 0.35})
    res = attribute(_book(T0, legs), s0, s1, config=SC)
    rows = _rows(res, "LV")
    assert rows.has_flag("iv_ill_posed").all() and not rows.has_flag("iv_failed").any()
    assert np.isfinite(rows.value).all()
    assert res.diagnostics["iv_codes"]["LV"][0] == "low_vega"


@pytest.mark.parametrize("route", ["snapshot_zero", "at_lower_bound"])
def test_sigma_to_zero_normal_path_with_forward_moneyness_limits(route):
    """σ = 0, τ > 0, F > K: Δ = e^{-qτ}, Θ = qSe^{-qτ} - rKe^{-rτ}, ρ = Kτe^{-rτ} (GP-14)."""
    S0, K, r0, q, r1 = 100.0, 90.0, 0.05, 0.02, 0.051
    legs = [("Z0", "call", K, R_EXP, 3.0)]
    tau0, tau1 = 0.5, B.tau_between(T1, R_EXP)
    if route == "snapshot_zero":
        s0 = _snap(T0, legs, S=S0, r=r0, q=q, iv={"Z0": 0.0})
        s1 = _snap(T1, legs, S=100.4, r=r1, q=q, iv={"Z0": 0.0})
        cfg = AttributionConfig()
    else:
        lb0 = S0 * math.exp(-q * tau0) - K * math.exp(-r0 * tau0)
        lb1 = 100.4 * math.exp(-q * tau1) - K * math.exp(-r1 * tau1)
        s0 = _snap(T0, legs, S=S0, r=r0, q=q, mark={"Z0": lb0})
        s1 = _snap(T1, legs, S=100.4, r=r1, q=q, mark={"Z0": lb1})
        cfg = SC
    res = attribute(_book(T0, legs), s0, s1, config=cfg)
    N = 300.0
    assert_close(_comp(res, "Z0", "delta"), N * math.exp(-q * tau0) * 0.4, rtol=1e-12)
    assert_close(_comp(res, "Z0", "theta"),
                 N * (q * S0 * math.exp(-q * tau0) - r0 * K * math.exp(-r0 * tau0)) * DT, rtol=1e-12)
    assert_close(_comp(res, "Z0", "rho"), N * K * tau0 * math.exp(-r0 * tau0) * (r1 - r0), rtol=1e-9)
    rows = _rows(res, "Z0")
    assert np.isfinite(rows.value).all()
    assert not rows.has_flag("dirac_cell").any() and not rows.has_flag("iv_failed").any()
    if route == "at_lower_bound":
        assert res.diagnostics["iv_codes"]["Z0"] == ("at_lower_bound", "at_lower_bound")


def test_dirac_cell_gamma_term_and_residual_nan():
    """σ = 0 at the forward kink (r = q = 0, S = K): Γ is a Dirac mass -> NaN (R2)."""
    legs = [("DK", "call", 100.0, R_EXP, 1.0)]
    s0 = _snap(T0, legs, S=100.0, r=0.0, q=0.0, iv={"DK": 0.0})
    s1 = _snap(T1, legs, S=101.0, r=0.0, q=0.0, iv={"DK": 0.0})
    res = attribute(_book(T0, legs), s0, s1)
    assert math.isnan(_comp(res, "DK", "gamma"))
    assert math.isnan(_comp(res, "DK", "residual"))
    assert_close(_comp(res, "DK", "actual"), 100.0 * 1.0, rtol=1e-12)     # σ = 0 values: 0 -> S1 - K
    assert res.select(position_id="DK", method="taylor").has_flag("dirac_cell").all()


def test_engine_failure_marks_fallback():
    legs = [("AM", "put", 100.0, R_EXP, 2.0, "american"), HOLD]
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}))
    s0 = _snap(T0, legs, S=100.0, iv={"AM": 0.001}, mark={"AM": 2.0})
    s1 = _snap(T1, legs, S=99.0, iv={"AM": 0.001}, mark={"AM": 2.6})
    res = attribute(_book(T0, legs), s0, s1, policy=pol)
    am = _rows(res, "AM")
    assert am.has_flag("engine_error").all() and am.has_flag("marks_fallback").all()
    for m in ("taylor", "shapley"):
        assert np.isnan(res.select(position_id="AM", method=m, role="explain").value).all()
        assert_close(_comp(res, "AM", "actual", m), 200.0 * (2.6 - 2.0), rtol=1e-14)
    assert res.diagnostics["n_engine_errors"] >= 1
    assert any(e[1] == "AM" for e in res.diagnostics["engine_errors"])
    assert np.isfinite(_rows(res, "HOLD").value).all()


def test_greek_not_computed_by_an_analytic_engine():
    """Analytic binomial has no epsilon, vanna, volga, charm: NaN only where the move is nonzero."""
    legs = [("BN", "call", 100.0, R_EXP, 1.0)]
    pol = PricingPolicy(european=PricerSpec("binomial", {"steps": 101}, greeks="analytic"))
    s0 = _snap(T0, legs, S=100.0, iv={"BN": 0.2})
    s1 = _snap(T1, legs, S=100.5, iv={"BN": 0.21})                       # Δq = 0, Δσ != 0
    res = attribute(_book(T0, legs), s0, s1, policy=pol, config=AttributionConfig(cross_check=()))
    for c in ("vanna", "volga", "charm"):
        assert math.isnan(_comp(res, "BN", c)), c
    assert _comp(res, "BN", "epsilon") == 0.0                              # Δq = 0: not needed
    for c in ("delta", "gamma", "vega", "theta", "rho"):
        assert math.isfinite(_comp(res, "BN", c)), c
    assert res.select(position_id="BN").has_flag("greek_missing").all()
    assert set(res.diagnostics["taylor_missing"]) == {"vanna", "volga", "charm"}
    res_a = attribute(_book(T0, legs), s0, s1, policy=pol, config=AttributionConfig(level="A", cross_check=()))
    assert np.isfinite(res_a.value).all() and not res_a.has_flag("greek_missing").any()


@pytest.mark.parametrize("which", ["heston", "merton"])
def test_model_parameter_vol_is_frozen(which):
    legs = [("MP", "call", 100.0, R_EXP, 1.0), HOLD]
    spec = B.heston_spec() if which == "heston" else B.merton_spec()
    pol = PricingPolicy(by_position={"MP": spec})
    s0 = _snap(T0, legs, S=100.0, iv={"MP": 0.2})
    s1 = _snap(T1, legs, S=100.6, iv={"MP": 0.35, "HOLD": 0.21})          # the MP snapshot IV moves
    res = attribute(_book(T0, legs), s0, s1, policy=pol)
    for c in ("vega", "vanna", "volga"):
        assert _comp(res, "MP", c) == 0.0
    assert _comp(res, "MP", "vol", "shapley") == 0.0
    mp = _rows(res, "MP")
    assert mp.has_flag("model_state_frozen").all()
    assert mp.select(role="info").n_rows >= 1 and mp.select(role="info").has_flag("model_state_frozen").all()
    assert not _rows(res, "HOLD").has_flag("model_state_frozen").any()
    assert _comp(res, "HOLD", "vega") != 0.0
    assert set(mp.measure.tolist()) == {f"Q-model:{which}"}


def test_vega_kind_sqrt_v0_with_dsigma_raises_in_the_kernel():
    """HP-28: cannot arise in attribution (Δσ ≡ 0 on model-parameter rows); a direct kernel call raises."""
    g = GreekVector(delta=0.5, gamma=0.02, vega=10.0, theta=-5.0, rho=1.0, vega_kind="sqrt_v0")
    with pytest.raises(ValueError, match="HP-28"):
        taylor_terms(g, dS=1.0, dsigma=0.01, dt=DT, level="A")
    taylor_terms(g, dS=1.0, dsigma=0.0, dt=DT, level="A")


def test_expiring_option_closed_intraday():
    xc = ("XC", "call", 98.0, T1, 4.0)                                     # expires exactly at t1
    legs = [xc, HOLD]
    s0 = _snap(T0, legs, S=100.0, iv={"XC": 0.3})
    s1 = _snap(T1, legs, S=101.2)
    b0 = _book(T0, legs)
    b1 = _book(T1, [HOLD])
    trades = (TradeRow("XC", -1.0, 2.5, time=_at(10.0), instrument_id="R-XC"),)
    res = attribute(b0, s0, s1, book1=b1, trades=trades)
    v0 = float(orc.price(100.0, 98.0, DT, 0.05, 0.3, 0.02, "call"))
    assert_close(_comp(res, "XC", "closed_trade"), 1.0 * 100.0 * (2.5 - v0), rtol=1e-12)
    assert_close(_comp(res, "XC", "expiry"), 3.0 * 100.0 * (max(101.2 - 98.0, 0.0) - v0), rtol=1e-12)
    assert _rows(res, "XC").has_flag("expired_in_period").all()
    assert res.diagnostics["expiry"]["XC"]["settle_source"] == "S1"


# --------------------------------------------------------------------------------------------- #
# routes of the event valuations (closed at t0 / opened at t1; report._date_values, review R4-3)
# --------------------------------------------------------------------------------------------- #
AM_POLICY = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}))


def test_opened_row_iv_failure_at_t1_falls_back_to_the_mark():
    """An opened European row whose t1 IV is missing is solved from the mark (A4); a mark below
    the forward-intrinsic bound fails the solve, so V1 is the mark: new_trade = n_o·M·(mark1 - P_o)
    labelled "traded", flags iv_from_mark + iv_failed + marks_fallback."""
    legs = [HOLD, ITM]
    s0 = _snap(T0, legs, S=100.0)
    s1 = _snap(T1, legs, S=101.0, mark={"ITM": 20.0}, drop_iv=("ITM",))   # bound ~21.96
    b1 = _book(T1, legs)
    trade = (TradeRow("ITM", 2.0, 21.5, time=_at(3.0), instrument_id="R-ITM"),)
    res = attribute(_book(T0, [HOLD]), s0, s1, book1=b1, trades=trade)
    new = res.select(position_id="ITM", component="new_trade")
    assert_close(new.value[0], 2.0 * 100.0 * (20.0 - 21.5), rtol=1e-14)
    assert new.measure.tolist() == ["traded"]
    assert set(new.flag_names(0)) >= {"iv_from_mark", "iv_failed", "marks_fallback"}
    assert not _rows(res, "HOLD").has_flag("iv_failed").any()
    d = res.diagnostics["nav_identity"]
    assert abs(d["gap"]) <= 1e-12 * d["scale"]


def test_closed_american_engine_failure_falls_back_to_the_mark():
    """CRR at σ = .001 violates the lattice band (engine_error): the closed quantity is valued at
    mark0, closed_trade = n_c·M·(P_c - mark0), "traded", engine_error + marks_fallback."""
    am = ("AM", "put", 100.0, R_EXP, 2.0, "american")
    legs = [am, HOLD]
    s0 = _snap(T0, legs, S=100.0, iv={"AM": 0.001}, mark={"AM": 2.0})
    s1 = _snap(T1, legs, S=99.0)
    trade = (TradeRow("AM", -2.0, 2.3, time=_at(4.0), instrument_id="R-AM"),)
    res = attribute(_book(T0, legs), s0, s1, policy=AM_POLICY, book1=_book(T1, [HOLD]), trades=trade)
    sel = res.select(position_id="AM", component="closed_trade")
    assert_close(sel.value[0], 2.0 * 100.0 * (2.3 - 2.0), rtol=1e-14)
    assert sel.measure.tolist() == ["traded"]
    assert set(sel.flag_names(0)) >= {"engine_error", "marks_fallback"}
    assert any(e[0] == "events_t0" and e[1] == "AM" for e in res.diagnostics["engine_errors"])


def test_closed_american_nan_snapshot_iv_is_flagged_and_uses_the_mark():
    """A stored NaN IV on an American row (no A4 solve for it) gives iv_failed; the closed
    quantity is then valued at mark0 (marks_fallback)."""
    am = ("AM", "put", 100.0, R_EXP, 2.0, "american")
    legs = [am, HOLD]
    s0 = _snap(T0, legs, S=100.0, iv={"AM": math.nan}, mark={"AM": 5.1})
    s1 = _snap(T1, legs, S=101.0)
    trade = (TradeRow("AM", -2.0, 5.4, time=_at(4.0), instrument_id="R-AM"),)
    res = attribute(_book(T0, legs), s0, s1, policy=AM_POLICY, book1=_book(T1, [HOLD]), trades=trade)
    sel = res.select(position_id="AM", component="closed_trade")
    assert_close(sel.value[0], 2.0 * 100.0 * (5.4 - 5.1), rtol=1e-14)
    assert set(sel.flag_names(0)) >= {"iv_failed", "marks_fallback"}


def test_event_rows_with_a_missing_american_iv_raise_naming_the_id():
    """No A4 solve outside European black_scholes (contract §13): an absent IV for an opened
    (t1) or closed (t0) American row raises naming the instrument and the date."""
    am = ("AM", "put", 100.0, R_EXP, -5.0, "american")
    legs = [HOLD, am]
    s0, s1 = _snap(T0, legs, S=100.0), _snap(T1, legs, S=101.0)
    opening = (TradeRow("AM", -5.0, 5.0, time=_at(3.0), instrument_id="R-AM"),)
    with pytest.raises(ValueError, match=r"implied_vol at t1 has no entry.*'R-AM'"):
        attribute(_book(T0, [HOLD]), s0, _snap(T1, legs, S=101.0, drop_iv=("AM",)), policy=AM_POLICY,
                  book1=_book(T1, legs), trades=opening)
    closing = (TradeRow("AM", 5.0, 5.0, time=_at(3.0), instrument_id="R-AM"),)
    with pytest.raises(ValueError, match=r"implied_vol at t0 has no entry.*'R-AM'"):
        attribute(_book(T0, legs), _snap(T0, legs, S=100.0, drop_iv=("AM",)), s1, policy=AM_POLICY,
                  book1=_book(T1, [HOLD]), trades=closing)


def test_stochastic_engine_flags_monte_carlo_and_reports_se():
    legs = [("MC", "call", 100.0, R_EXP, 1.0), HOLD]
    pol = PricingPolicy(by_position={"MC": PricerSpec("monte_carlo", {"n_paths": 2000})})
    s0 = _snap(T0, legs, S=100.0)
    s1 = _snap(T1, legs, S=100.7)
    res = attribute(_book(T0, legs), s0, s1, policy=pol,
                    config=AttributionConfig(method="stepwise", cross_check=("full",)))
    assert _rows(res, "MC").has_flag("monte_carlo").all()
    assert not _rows(res, "HOLD").has_flag("monte_carlo").any()
    se0, se1 = res.diagnostics["stderr"]["MC"]
    assert 0.0 < se0 < 1.0 and 0.0 < se1 < 1.0
    assert "MC" in {k for k in res.diagnostics["stderr"]}
    assert res.diagnostics["position_seeds"]["MC"] > 0


# --------------------------------------------------------------------------------------------- #
# the raising cases (ValueError naming the ids)
# --------------------------------------------------------------------------------------------- #
def _base():
    legs = [HOLD]
    return _book(T0, legs, shares=10.0), _snap(T0, legs, S=100.0), _snap(T1, legs, S=101.0)


def test_t1_not_after_t0_raises():
    b0, s0, _ = _base()
    with pytest.raises(ValueError, match="t1 must be after t0"):
        attribute(b0, s0, s0)


def test_missing_spot_q_iv_and_mark_raise_naming_ids():
    b0, s0, s1 = _base()
    bad = MarketSnapshot(T1, {"OTHER": 1.0}, 0.05, div_yield={"R": 0.02, "OTHER": 0.0},
                         implied_vol=dict(s1.implied_vol), option_mark=dict(s1.option_mark))
    with pytest.raises(ValueError, match=r"'R'"):
        attribute(b0, s0, bad)
    bad = MarketSnapshot(T1, {"R": 101.0}, 0.05, implied_vol=dict(s1.implied_vol),
                         option_mark=dict(s1.option_mark))
    with pytest.raises(ValueError, match=r"div_yield.*'R'"):
        attribute(b0, s0, bad)
    am = [("AM", "put", 100.0, R_EXP, 1.0, "american")]
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 51}))
    s1_am = _snap(T1, am, S=101.0, drop_iv=("AM",))
    with pytest.raises(ValueError, match=r"implied_vol.*'R-AM'"):
        attribute(_book(T0, am), _snap(T0, am, S=100.0), s1_am, policy=pol)
    nomark = MarketSnapshot(T1, {"R": 101.0}, 0.05, div_yield={"R": 0.02}, implied_vol=dict(s1.implied_vol))
    with pytest.raises(ValueError, match=r"option_mark.*'R-HOLD'"):
        attribute(b0, s0, nomark, config=MARKS)
    noboth = MarketSnapshot(T1, {"R": 101.0}, 0.05, div_yield={"R": 0.02})
    with pytest.raises(ValueError, match=r"option_mark.*'R-HOLD'"):           # A4 needs the mark
        attribute(b0, s0, noboth)


def _with(snap: MarketSnapshot, *, spot=None, mark=None) -> MarketSnapshot:
    """A copy of ``snap`` with some spot / option_mark entries replaced (e.g. by NaN)."""
    sp, mk = dict(snap.spot), dict(snap.option_mark)
    sp.update(spot or {})
    mk.update(mark or {})
    return MarketSnapshot(snap.as_of, sp, snap.rate, div_yield=dict(snap.div_yield),
                          implied_vol=dict(snap.implied_vol), option_mark=mk, source=snap.source)


@pytest.mark.parametrize("config", [AttributionConfig(), MARKS], ids=["model", "marks"])
@pytest.mark.parametrize("date", ["t0", "t1"])
def test_stored_nan_spot_raises_like_an_absent_key(date, config):
    """MarketSnapshot keeps a NaN spot as missing data; attribution needs the spot of every held
    row, so a stored NaN raises naming the underlying exactly as an absent key does (contract
    §9.3 last row, L10), instead of NaN actual / residual rows with no flag (review R4-1)."""
    b0, s0, s1 = _base()                                    # HOLD (option) + 10 shares on "R"
    if date == "t0":
        s0 = _with(s0, spot={"R": math.nan})
    else:
        s1 = _with(s1, spot={"R": math.nan})
    with pytest.raises(ValueError, match=rf"spot at {date} is NaN.*'R'.*'HOLD'"):
        attribute(b0, s0, s1, config=config)


@pytest.mark.parametrize("config", [AttributionConfig(), MARKS], ids=["model", "marks"])
def test_nan_spot_for_an_option_settling_at_t1_raises(config):
    """An option expiring exactly at t1 settles at S1 (§9.3): a NaN S1 raises naming the
    underlying and the position, never an unflagged NaN expiry row labelled settle_source "S1"
    with an empty diagnostics["missing_settlement"] (review R4-1)."""
    xc = ("XC", "call", 98.0, T1, 2.0)                      # the only position on "R"
    s0, s1 = _snap(T0, [xc], S=100.0), _snap(T1, [xc], S=101.0)
    with pytest.raises(ValueError, match=r"spot at t1 is NaN.*'R'.*'XC'"):
        attribute(_book(T0, [xc]), s0, _with(s1, spot={"R": math.nan}), config=config)
    # a supplied settlement does not replace S1 at the expiry instant t1 (§9.3)
    with pytest.raises(ValueError, match=r"spot at t1 is NaN.*'R'.*'XC'"):
        attribute(_book(T0, [xc]), s0, _with(s1, spot={"R": math.nan}), config=config,
                  settlement={"R": 101.0})


def test_nan_spot_of_an_unneeded_underlying_is_ignored():
    """Only the spots the rows need are checked: a NaN for another underlying is not read."""
    b0, s0, s1 = _base()
    ref = attribute(b0, s0, s1)
    res = attribute(b0, _with(s0, spot={"OTHER": math.nan}), _with(s1, spot={"OTHER": math.nan}))
    assert_close(res.value, ref.value, rtol=1e-15, atol=0.0)
    assert np.isfinite(res.select(method="taylor").value).all()


@pytest.mark.parametrize("date", ["t0", "t1"])
def test_stored_nan_mark_of_a_held_option_raises_under_marks(date):
    """actual_source="marks" values the held quantity at its marks: a stored NaN mark raises
    naming the instrument like an absent mark (§9.3), not NaN actual / residual with flags ()."""
    b0, s0, s1 = _base()
    if date == "t0":
        s0 = _with(s0, mark={"R-HOLD": math.nan})
    else:
        s1 = _with(s1, mark={"R-HOLD": math.nan})
    with pytest.raises(ValueError, match=rf"option_mark at {date} is NaN.*'R-HOLD'"):
        attribute(b0, s0, s1, config=MARKS)


def test_stored_nan_mark_of_a_traded_option_raises_under_marks():
    """The closed quantity is valued at mark0 and the opened one at mark1 under marks."""
    xc = ("XC", "call", 98.0, R_EXP, 2.0)
    legs = [xc, HOLD]
    s0, s1 = _snap(T0, legs, S=100.0), _snap(T1, legs, S=101.0)
    close = (TradeRow("XC", -2.0, 4.0, time=_at(3.0), instrument_id="R-XC"),)
    with pytest.raises(ValueError, match=r"option_mark at t0 is NaN.*'R-XC'"):
        attribute(_book(T0, legs), _with(s0, mark={"R-XC": math.nan}), s1, config=MARKS,
                  book1=_book(T1, [HOLD]), trades=close)
    opening = (TradeRow("XC", 2.0, 4.0, time=_at(3.0), instrument_id="R-XC"),)
    with pytest.raises(ValueError, match=r"option_mark at t1 is NaN.*'R-XC'"):
        attribute(_book(T0, [HOLD]), s0, _with(s1, mark={"R-XC": math.nan}), config=MARKS,
                  book1=_book(T1, legs), trades=opening)


def test_nan_mark_is_not_needed_with_a_model_actual():
    """With actual_source="model" a mark is optional (L15): a NaN mark1 leaves the model path
    unchanged and only drops that position's mark_model_gap info row."""
    b0, s0, s1 = _base()
    ref = attribute(b0, s0, s1)
    res = attribute(b0, s0, _with(s1, mark={"R-HOLD": math.nan}))
    blk = dict(role=("explain", "residual", "actual"))
    assert_close(res.select(**blk).value, ref.select(**blk).value, rtol=1e-15, atol=0.0)
    assert ref.select(position_id="HOLD", component="mark_model_gap").n_rows == 1
    assert res.select(position_id="HOLD", component="mark_model_gap").n_rows == 0


def test_trade_and_book_errors_raise():
    b0, s0, s1 = _base()
    b1 = _book(T1, [HOLD[:4] + (3.0,)], shares=10.0)
    good = TradeRow("HOLD", 1.0, 6.0, time=_at(3.0), instrument_id="R-HOLD")
    attribute(b0, s0, s1, book1=b1, trades=(good,))
    with pytest.raises(ValueError, match=r"outside the period"):
        attribute(b0, s0, s1, book1=b1,
                  trades=(TradeRow("HOLD", 1.0, 6.0, time=_at(30.0), instrument_id="R-HOLD"),))
    with pytest.raises(ValueError, match=r"do not reconcile.*'HOLD'"):
        attribute(b0, s0, s1, book1=b1, trades=())
    with pytest.raises(ValueError, match=r"trades\[0\] must be a dlab.data.TradeRow"):
        attribute(b0, s0, s1, book1=b1, trades=("HOLD",))
    with pytest.raises(ValueError, match=r"out of scope in Phase 3"):
        TradeRow("HOLD", 1.0, 6.0, time=_at(3.0), instrument_id="R-HOLD", kind="exercise")
    with pytest.raises(ValueError, match=r"book1=None.*trades must be empty"):
        attribute(b0, s0, s1, trades=(good,))
    with pytest.raises(ValueError, match=r"book0.as_of must equal snap0.as_of.*'HOLD'"):
        attribute(_book(T1, [HOLD], shares=10.0), s0, s1)
    attribute(_book(T1, [HOLD], shares=10.0), s0, s1, check_as_of=False)
    with pytest.raises(ValueError, match=r"book1.as_of must equal snap1.as_of"):
        attribute(b0, s0, s1, book1=_book(T0, [HOLD], shares=10.0))


def test_expiring_position_and_dead_option_errors_through_attribute():
    xc = ("XC", "call", 98.0, EXP_MID, 2.0)
    legs = [xc, HOLD]
    b0, b1 = _book(T0, legs), _book(T1, [HOLD])
    s0, s1 = _snap(T0, legs, S=100.0), _snap(T1, legs, S=101.0)
    late = TradeRow("XC", -1.0, 2.0, time=_at(13.0), instrument_id="R-XC")
    with pytest.raises(ValueError, match=r"'XC'.*after its expiry instant"):
        attribute(b0, s0, s1, book1=b1, trades=(late,), settlement={"R": 100.0})
    opening = TradeRow("XC", 1.0, 2.0, time=_at(2.0), instrument_id="R-XC")
    with pytest.raises(ValueError, match=r"'XC'.*opening or sign-flipping"):
        attribute(b0, s0, s1, book1=b1, trades=(opening,), settlement={"R": 100.0})
    ok = TradeRow("XC", -1.0, 2.0, time=_at(2.0), instrument_id="R-XC")
    with pytest.raises(ValueError, match=r"'XC'.*tau_source='roll'"):
        attribute(b0, s0, s1, book1=b1, trades=(ok,), settlement={"R": 100.0},
                  config=AttributionConfig(tau_source="roll"))
    with pytest.raises(ValueError, match=r"'XC' expired in the period but book1 holds"):
        attribute(b0, s0, s1, book1=_book(T1, legs), settlement={"R": 100.0})
    dead = Book.from_arrays(position_id=["D"], instrument_id=["R-D"], underlying_id="R", quantity=1.0,
                            as_of=T0, right="call", strike=100.0, expiry=0.0, expiry_at=T0)
    with pytest.raises(ValueError, match=r"tau0 <= 0.*'D'"):
        attribute(dead, s0, s1)


# --------------------------------------------------------------------------------------------- #
# integration of review R3-EXP-01 / R3-EXP-02 into attribute
# --------------------------------------------------------------------------------------------- #
def test_policy_key_naming_no_row_of_either_book_raises():
    """R3-EXP-01 (integration): ``attribute`` is a whole-period entry point. A PricingPolicy by_*
    key that routes no option row of book0 or book1 (a typo) raises before any pricing; a key that
    routes a row of only one book (a closed or an opened position) is legitimate and runs."""
    op = ("OP", "call", 102.0, R_EXP, 1.0)
    cl = ("CL", "put", 98.0, R_EXP, 2.0)
    legs = [HOLD, op, cl]
    s0, s1 = _snap(T0, legs, S=100.0), _snap(T1, legs, S=101.0)
    b0, b1 = _book(T0, [HOLD, cl]), _book(T1, [HOLD, op])
    trades = (TradeRow("OP", 1.0, 4.0, time=_at(3.0), instrument_id="R-OP"),
              TradeRow("CL", -2.0, 2.4, time=_at(4.0), instrument_id="R-CL"))
    bs = PricerSpec("black_scholes")
    with pytest.raises(ValueError, match=r"PricingPolicy keys name no option row.*'R-H0LD'"):
        attribute(b0, s0, s1, book1=b1, trades=trades, policy=PricingPolicy(by_instrument={"R-H0LD": bs}))
    with pytest.raises(ValueError, match=r"by_position \['SH'\]"):        # an equity row routes nothing
        attribute(_book(T0, [HOLD], shares=5.0), s0, s1, policy=PricingPolicy(by_position={"SH": bs}))
    ref = attribute(b0, s0, s1, book1=b1, trades=trades)
    for keys in ({"R-OP": bs}, {"R-CL": bs}, {"R-OP": bs, "R-CL": bs, "R-HOLD": bs}):
        res = attribute(b0, s0, s1, book1=b1, trades=trades, policy=PricingPolicy(by_instrument=keys))
        assert_close(res.value, ref.value, rtol=1e-15, atol=0.0, label=str(sorted(keys)))


def test_check_as_of_false_roll_values_event_rows_at_their_stored_tau():
    """With ``check_as_of=False`` and ``tau_source="roll"`` the caller asserts that the stored
    year fractions are the taus at t0 (contract L7 "roll"). Held rows already ran on that opt-out
    (``factor_states`` records ``as_of_mismatch``); the closed / opened event rows must take the
    same opt-out instead of raising "stale tau" from ``snapshot_states`` (review R3-EXP-02
    integration). The closed quantity is valued at V0 = BS at the STORED tau (oracle)."""
    wed = T0 - np.timedelta64(1, "D")
    cl = ("CL", "put", 98.0, R_EXP, 2.0)
    legs = [HOLD, cl]
    s0, s1 = _snap(T0, legs, S=100.0), _snap(T1, legs, S=101.0)
    b0, b1 = _book(wed, legs), _book(T0, [HOLD])          # both stored one day early (roll-consistent)
    trades = (TradeRow("CL", -2.0, 2.4, time=_at(4.0), instrument_id="R-CL"),)
    roll = AttributionConfig(tau_source="roll")
    with pytest.raises(ValueError, match=r"book0.as_of must equal snap0.as_of"):
        attribute(b0, s0, s1, book1=b1, trades=trades, config=roll)
    res = attribute(b0, s0, s1, book1=b1, trades=trades, config=roll, check_as_of=False)
    tau_stored = B.tau_between(to_utc_instant(wed, "wed"), R_EXP)
    v0 = float(orc.price(100.0, 98.0, tau_stored, 0.05, 0.2, 0.02, "put"))
    assert_close(_comp(res, "CL", "closed_trade"), 2.0 * 100.0 * (2.4 - v0), rtol=1e-12)
    assert np.isfinite(_rows(res, "HOLD").value).all()
