"""The forecast bridge ``dlab.volforecast.bridge.forecast_value`` (Phase 6 contract §6.2, §6.3 bridge; VF11).

Rows covered (contract §6.3 "bridge (GV-15, GV-23)"):

* sigma_BS^2 · T_cal = TV exactly (rtol 1e-15) on every calendar;
* constant per-session 0.18²/252 on the GV-15 / GV-23 calendars (n 22 over 30 days, n 21 over Thanksgiving,
  Fri → Mon, Wed → Fri over Thanksgiving, Thu → Fri, one year with 10 holidays): sigma_BS against the oracle
  (0.185511 / 0.181246 / 0.125071 / 0.153181 / 0.216630 / 0.179643); the per-session path and √(A·v) are flat in
  n while sigma_BS is not (ERRATA GV-23);
* ATM call S = K = 100, r 4%, q 1% at the matched sigma: 2.242453 (n 22), 0.464696 (Fri → Mon), 2.193841 (n 21),
  against the oracle's own BS (``_p5_oracle.bs``);
* GARCH (1e-6, .08, .90) with sigma²_{t+1} = 2 sigma-bar²: TV(21) 1.9143604692e-3 and sigma_BS 0.1526151556
  (T 30/365), 0.1409036825 (n 63, T 91/365), 0.1228194675 (n 252, T 1);
* labels (``P-forecast:<id>``, model_id ``black_scholes:forecast_bridge``, the diagnostics), n > H raises naming
  ``sessions``, and ``exposure.PricerSpec`` refuses the P-forecast label (existing behaviour, asserted);
* the input policy (exactly one of ``sessions`` or (``asof``, ``expiry``); the T vs calendar check naming ``T``;
  a dated call refuses a forecast origin after asof naming ``forecast`` (VF12; the stale-origin bridge is in
  ``test_p6_fix_r3_volforecast.py``);
  n = 0 → sigma_BS 0 with flag ``no_sessions``; T = 0 → payoff), R1 over S, K, r, q, Greeks opt-in.

* end to end with a real ``garch.forecast_with_params`` forecast (gate G4; part of G5) on a dated oracle-simulated
  window: TV, sigma_BS and the ATM call against the oracle filter, closed-form TV and BS.

The other forecasts are stub ``ForecastResult`` objects built in the test from oracle paths (gate G4a type);
goldens from ``_p6_oracle.evaluation`` (``bridge_case``, ``garch11_path``, ``garch11_filter``, ``bridge_price``)
computed in the test.

Sources: Phase 6 interface contract §0.3 VF11, VF12, §0.5, §6.2, §6.3, §12 (20); SPEC_GREEKS §3.9 (bridge), §6 A13;
catalog GV.C23 (superseded "tau basis = n/A", GV-15); ERRATA GV-15, GV-23.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.core.daycount import DAYS_PER_YEAR, SESSIONS_PER_YEAR, total_variance_match
from dlab.data import ReturnSeries
from dlab.greeks import bsm
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as O
from dlab.volforecast import bridge as B
from dlab.volforecast import garch as G
from dlab.volforecast.base import ForecastResult

V = 0.18 ** 2 / SESSIONS_PER_YEAR
GB = O.GOLDENS["G-BRIDGE"]
CASES = tuple(O.BRIDGE_CASES)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _fr(path, model_id="const", *, origin="2026-11-24", code=None):
    path = np.asarray(path, dtype=float)
    diag = {} if code is None else {"code": code}
    return ForecastResult(origin=np.datetime64(origin), horizons=np.arange(1, path.size + 1), variance=path,
                          method="analytic", model_id=model_id, measure="P-forecast:" + model_id, n_obs=500,
                          point_in_time=True, lookahead=None, params={}, diagnostics=diag)


FLAT = _fr(np.full(300, V))


def _flat_at(asof):
    """The flat forecast with origin = asof (VF12: a dated call refuses an origin after asof and bridges a stale
    one; the calendar goldens assume the forecast is current at asof)."""
    return _fr(np.full(300, V), origin=asof)


# --------------------------------------------------------------------------------------------- #
# GV-15 / GV-23 calendars
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", CASES)
def test_matched_sigma_on_the_calendars(key):
    asof, expiry, hol = O.BRIDGE_CASES[key]
    ref = O.bridge_case(key)
    T = O.year_fraction(asof, expiry)
    res = B.forecast_value(100.0, 100.0, T, 0.04, _flat_at(asof), 0.01, asof=asof, expiry=expiry, holidays=hol)
    d = res.diagnostics
    assert d["n_sessions"] == ref["n"] == O.sessions_between_loop(asof, expiry, hol)
    assert d["gap_sessions"] == 0 and d["stale_origin"] is False
    assert_close(d["total_variance"], ref["TV"], rtol=1e-13, label="TV = n v (a cumsum of up to 251 cells)")
    assert_close(d["sigma_bs"], ref["sigma_bs"], rtol=1e-13, label="sigma_BS vs oracle")
    assert_close(d["sigma_bs"], GB.values[key]["sigma_bs"], rtol=1e-11, label="stored golden")
    assert_close(d["sigma_bs"] ** 2 * d["T_cal"], d["total_variance"], rtol=1e-15, label="sigma^2 T = TV")
    assert_close(res.price, ref["call_matched"], rtol=1e-12, label="matched ATM call vs oracle BS")
    assert_close(res.price, GB.values[key]["call_matched"], rtol=1e-11)


def test_flat_session_path_but_non_flat_sigma_bs():
    """GV-23: the per-session forecast and sqrt(A v) are flat in n; sigma_BS = sqrt(TV/T_cal) is not."""
    sig = []
    for key in CASES:
        asof, expiry, hol = O.BRIDGE_CASES[key]
        res = B.forecast_value(100.0, 100.0, O.year_fraction(asof, expiry), 0.04, _flat_at(asof), 0.01,
                               asof=asof, expiry=expiry, holidays=hol)
        sig.append(res.diagnostics["sigma_bs"])
    assert_close(FLAT.variance, np.full(300, V), rtol=1e-15, label="flat per-session path")
    assert_close(FLAT.annualized_vol, np.full(300, 0.18), rtol=1e-14, label="sqrt(A v) flat")
    assert max(sig) - min(sig) > 0.09                         # 0.216630 (Thu -> Fri) vs 0.125071 (Fri -> Mon)


def test_one_year_long_run_gap_is_on_the_session_basis():
    """GV-23: starting at the long-run variance, sigma_BS over one year (n 251) is sqrt(sigma-bar^2 n / T_cal),
    0.2% below sqrt(A sigma-bar^2)."""
    om, al, be = 1e-6, 0.08, 0.90
    vbar = om / (1.0 - al - be)
    fr = _fr(O.garch11_path(260, om, al, be, vbar), "garch11-normal")
    asof, expiry, hol = O.BRIDGE_CASES["one_year"]
    res = B.forecast_value(100.0, 100.0, 1.0, 0.04, fr, 0.01, asof=asof, expiry=expiry, holidays=hol)
    assert_close(res.diagnostics["sigma_bs"], GB.values["one_year_session_vol"], rtol=1e-11)
    assert_close(res.diagnostics["sigma_bs"], math.sqrt(vbar * 251 / 1.0), rtol=1e-13)
    assert res.diagnostics["sigma_bs"] < GB.values["long_run_sqrt_A_vbar"]


@pytest.mark.parametrize("n,T", [(21, 30 / 365), (63, 91 / 365), (252, 1.0)])
def test_garch_matched_sigma(n, T):
    om, al, be = 1e-6, 0.08, 0.90
    s2 = 2.0 * om / (1.0 - al - be)
    fr = _fr(O.garch11_path(300, om, al, be, s2), "garch11-normal")
    res = B.forecast_value(100.0, 100.0, T, 0.04, fr, 0.01, sessions=n)
    tv = O.garch11_total_variance(n, om, al, be, s2)
    assert_close(res.diagnostics["total_variance"], tv, rtol=1e-13, label="TV closed form")
    assert_close(res.diagnostics["sigma_bs"], float(O.bridge_sigma(tv, T)), rtol=1e-13)
    assert_close(res.diagnostics["sigma_bs"], GB.values[("garch", n)]["sigma_bs"], rtol=1e-11)
    assert_close(res.price, float(O.bridge_price(100.0, 100.0, T, 0.04, 0.01, tv)), rtol=1e-12)


def test_bridge_on_a_real_garch_forecast():
    """End to end with B4's forecaster (gate G4; part of G5): ``garch.forecast_with_params`` on a dated
    oracle-simulated GARCH(1,1) window ending at asof Tue 2026-11-24, priced to Thu 2026-12-24 over
    Thanksgiving (n 21, T 30/365). TV, sigma_BS and the ATM call equal the oracle's: sigma^2_{t+1} from the
    oracle filter on the same window, TV(21) in closed form, BS from ``_p5_oracle``."""
    om, al, be = 1e-6, 0.08, 0.90
    r = O.simulate_garch11(om, al, be, 400, np.random.default_rng([2026, 530]))[0]
    asof, expiry, hol = "2026-11-24", "2026-12-24", ("2026-11-26",)
    dates = np.busday_offset(asof, -np.arange(400)[::-1], roll="backward", holidays=list(hol))
    fr = G.forecast_with_params(ReturnSeries(dates, r), G.GarchSpec(), {"omega": om, "alpha[1]": al, "beta[1]": be},
                                40)
    assert fr.origin == np.datetime64(asof) and fr.measure == "P-forecast:garch11-normal"
    T = O.year_fraction(asof, expiry)
    res = B.forecast_value(100.0, 100.0, T, 0.04, fr, 0.01, asof=asof, expiry=expiry, holidays=hol)
    s2 = O.garch11_filter(r, om, al, be)
    s2_next = om + al * r[-1] ** 2 + be * s2[-1]
    tv = O.garch11_total_variance(21, om, al, be, s2_next)
    d = res.diagnostics
    assert d["n_sessions"] == 21 == O.sessions_between_loop(asof, expiry, hol)
    assert_close(d["total_variance"], tv, rtol=1e-12, label="TV(21) vs oracle")
    assert_close(d["sigma_bs"], float(O.bridge_sigma(tv, T)), rtol=1e-12, label="sigma_BS vs oracle")
    assert_close(d["sigma_bs"] ** 2 * d["T_cal"], d["total_variance"], rtol=1e-15)
    assert_close(res.price, float(O.bridge_price(100.0, 100.0, T, 0.04, 0.01, tv)), rtol=1e-11, label="ATM call")
    assert res.measure == "P-forecast:garch11-normal" and d["forecast_model_id"] == "garch11-normal"
    assert d["forecast_origin"] == np.datetime64(asof) and d["forecast_point_in_time"] is True


def test_wiring_price_is_bsm_at_the_matched_sigma():
    """Wiring (paired with the oracle checks above): price and Greeks are ``greeks.bsm.price`` at sigma_BS."""
    res = B.forecast_value(105.0, 100.0, 30 / 365, 0.04, FLAT, 0.01, "put", sessions=21, greeks=True, order=2)
    sig = total_variance_match(FLAT.total_at(21), tau=30 / 365)          # the forecast object's own TV(21)
    ref = bsm.price(105.0, 100.0, 30 / 365, 0.04, sig, 0.01, "put", True, order=2)
    assert_close(res.price, ref.price, rtol=1e-15)
    for g in ("delta", "gamma", "vega", "theta", "rho", "vanna", "volga"):
        assert_close(getattr(res.greeks, g), getattr(ref.greeks, g), rtol=1e-15, label=g)
    assert res.greeks.vega_kind == "sigma"


# --------------------------------------------------------------------------------------------- #
# labels and diagnostics
# --------------------------------------------------------------------------------------------- #
def test_labels_and_diagnostics():
    fr = _fr(np.full(30, V), "garch11-normal")
    res = B.forecast_value(100.0, 100.0, 30 / 365, 0.04, fr, 0.01, sessions=21)
    assert res.measure == "P-forecast:garch11-normal" and res.model_id == "black_scholes:forecast_bridge"
    d = res.diagnostics
    assert d["forecast_model_id"] == "garch11-normal" and d["n_sessions"] == 21
    assert_close(d["T_cal"], 30 / 365, rtol=1e-15)
    assert d["greeks_note"] == "sticky-sigma at sigma_BS; theta is not forecast-consistent"
    assert d["no_sessions"] is False and d["forecast_origin"] == np.datetime64("2026-11-24")


def test_exposure_refuses_the_forecast_label():
    """VF11: exposure / attribution refuse P-labelled pricers (existing PricerSpec behaviour, asserted)."""
    from dlab.exposure.pricing import PricerSpec
    res = B.forecast_value(100.0, 100.0, 30 / 365, 0.04, FLAT, 0.01, sessions=21)
    with pytest.raises(ValueError, match="measure"):
        PricerSpec(model=lambda *a, **k: res, model_id=res.model_id, measure=res.measure)


# --------------------------------------------------------------------------------------------- #
# limits and shapes
# --------------------------------------------------------------------------------------------- #
def test_zero_sessions_gives_the_forward_moneyness_limit_with_a_flag():
    res = B.forecast_value(100.0, 95.0, 2 / 365, 0.04, FLAT, 0.01, sessions=0)
    assert res.diagnostics["no_sessions"] is True
    assert_close(res.diagnostics["sigma_bs"], 0.0, atol=1e-300, label="sigma_BS = 0")
    fwd = 100.0 * math.exp(-0.01 * 2 / 365) - 95.0 * math.exp(-0.04 * 2 / 365)
    assert_close(res.price, fwd, rtol=1e-14, label="discounted forward intrinsic")
    # Saturday -> Sunday: no session in (asof, expiry]; the origin is the last session <= asof (Fri), gap 0
    sat = B.forecast_value(100.0, 105.0, 1 / 365, 0.04, _flat_at("2026-11-20"), 0.01, asof="2026-11-21",
                           expiry="2026-11-22")
    assert sat.diagnostics["n_sessions"] == 0 and sat.diagnostics["no_sessions"] is True
    assert sat.diagnostics["gap_sessions"] == 0
    assert_close(sat.price, 0.0, atol=1e-300)


def test_t_zero_prices_the_payoff_and_refuses_variance():
    res = B.forecast_value(100.0, 90.0, 0.0, 0.04, FLAT, 0.01, sessions=0)
    assert_close(res.price, 10.0, rtol=1e-15)
    with pytest.raises(ValueError, match="T"):
        B.forecast_value(100.0, 90.0, 0.0, 0.04, FLAT, 0.01, sessions=1)


def test_r1_shapes_over_s_k_r_q():
    assert type(B.forecast_value(100.0, 100.0, 0.1, 0.04, FLAT, 0.01, sessions=25).price) is float
    out = B.forecast_value(np.array([100.0]), 100.0, 0.1, 0.04, FLAT, 0.01, sessions=25)
    assert isinstance(out.price, np.ndarray) and out.price.shape == (1,)
    K = np.array([[90.0, 100.0, 110.0]])
    out = B.forecast_value(np.array([[100.0], [101.0]]), K, 0.1, np.array([0.03, 0.04, 0.05]), FLAT, 0.01,
                           sessions=25)
    assert out.price.shape == (2, 3)
    sig = total_variance_match(25 * V, tau=0.1)
    assert_close(out.price, O.P5.bs(np.array([[100.0], [101.0]]), K, 0.1, np.array([0.03, 0.04, 0.05]), sig, 0.01,
                                    "call"), rtol=1e-12, label="vs oracle BS")


def test_nan_forecast_gives_nan_price_with_the_code():
    path = np.full(10, V)
    path[4] = np.nan
    res = B.forecast_value(100.0, 100.0, 0.05, 0.04, _fr(path, code="no_converged_fit"), 0.01, sessions=6)
    assert math.isnan(res.price) and res.diagnostics["code"] == "no_converged_fit"
    ok = B.forecast_value(100.0, 100.0, 0.05, 0.04, _fr(path, code="no_converged_fit"), 0.01, sessions=4)
    assert math.isfinite(ok.price)


def test_negative_total_variance_gives_nan_with_a_code():
    res = B.forecast_value(100.0, 100.0, 0.05, 0.04, _fr([-1e-4, 1e-5, 1e-5]), 0.01, sessions=1)
    assert math.isnan(res.price) and res.diagnostics["code"] == "negative_total_variance"


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw,match", [
    ({"sessions": 301}, "sessions"),
    ({"sessions": -1}, "sessions"),
    ({"sessions": 2.0}, "sessions"),
    ({"sessions": True}, "sessions"),
    ({"sessions": None}, "sessions"),
    ({"sessions": 21, "asof": "2026-11-24", "expiry": "2026-12-24"}, "sessions"),
    ({"sessions": None, "asof": "2026-11-24"}, "expiry"),
    ({"sessions": None, "expiry": "2026-12-24"}, "asof"),
    ({"sessions": None, "asof": "2026-11-24", "expiry": "2026-12-26"}, "T"),
    ({"sessions": None, "asof": "2026-11-24T15:00", "expiry": "2026-12-24"}, "asof"),
    ({"sessions": None, "asof": "2026-12-25", "expiry": "2026-12-24"}, "expiry"),
    ({"sessions": None, "asof": "2026-11-23", "expiry": "2026-12-23"}, "forecast"),   # origin 11-24 after asof
    ({"sessions": None, "asof": "2026-12-01", "expiry": "2026-12-31", "max_stale_sessions": 3.0},
     "max_stale_sessions"),
    ({"T": -0.1}, "T"),
    ({"T": np.array([0.1, 0.2])}, "T"),
    ({"T": np.inf}, "T"),
    ({"T": np.nan}, "T"),
    ({"T": True}, "T"),
    ({"forecast": 0.2}, "forecast"),
    ({"forecast": None}, "forecast"),
    ({"S": np.inf}, "S"),
])
def test_input_policy(kw, match):
    args = {"S": 100.0, "K": 100.0, "T": 30 / 365, "r": 0.04, "forecast": FLAT, "q": 0.01}
    opts = {"sessions": 21}
    for k, v in kw.items():
        (args if k in args else opts)[k] = v
    opts = {k: v for k, v in opts.items() if v is not None}
    with pytest.raises(ValueError, match=match):
        B.forecast_value(args["S"], args["K"], args["T"], args["r"], args["forecast"], args["q"], **opts)


def test_calendar_check_accepts_one_calendar_day():
    """|T - year_fraction(asof, expiry)| <= 1 day (an instant-based tau to a settlement time passes)."""
    res = B.forecast_value(100.0, 100.0, 30.6 / DAYS_PER_YEAR, 0.04, FLAT, 0.01, asof="2026-11-24",
                           expiry="2026-12-24", holidays=("2026-11-26",))
    assert res.diagnostics["n_sessions"] == 21
    assert_close(res.diagnostics["T_cal"], 30.6 / DAYS_PER_YEAR, rtol=1e-15, label="pricing uses the given T")
