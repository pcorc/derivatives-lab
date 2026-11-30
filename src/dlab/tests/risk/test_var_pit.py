"""Point in time, drift and horizon of the VaR pipeline (Phase 8 contract §10.2 VR-G9; VR3, VR3b, VR4).

Rules (exact):

* ``horizon_sessions`` and ``horizon_years`` are both required on every adapter (a missing keyword is a
  TypeError; None, bools, non-integers, zero or negatives raise ValueError naming the argument); one is never
  derived from the other (a 1-session GARCH sample with a 3-day ``horizon_years`` over a weekend keeps both, and
  the revaluation rolls τ by ``horizon_years``);
* the drift and its convention are recorded per generator and carried to the report;
* ``VaRResult`` inherits ``point_in_time``, ``reason`` and ``lookahead`` from the sample: a conditioned GARCH sample
  on a point-in-time fit gives True; a fit with ``lookahead="full_sample"`` propagates False and its lookahead;
  RFSV is never point in time;
* the horizon roll: the full P&L of a call book equals the oracle BS revaluation at τ − horizon_years (rtol 1e-12)
  for horizon_years 1/365 and 3/365.

Golden sources: ``dlab.tests._p8_oracle.risk`` (own BS toy book); in-test arithmetic.

Sources: Phase 8 interface contract §0.3 VR3, VR3b, VR4, §0.5 point-in-time rules, §10.2 VR-G9; ERRATA HP-21;
conventions §7.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.exposure.p_scenarios import shocks_from_garch, shocks_from_heston, shocks_from_rfsv, var_report
from dlab.models import heston
from dlab.roughvol import rfsv
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import risk as O
from dlab.tests.risk.test_garch_conditioning import _oracle_returns
from dlab.tests.risk.test_shock_adapters import ONE_DAY, UND, call_book, garch_sim, garch_spec, snapshot
from dlab.volforecast import garch


def _adapters():
    sim = garch_sim(3, 4)
    r = rfsv.simulate_rfsv(3, H=0.1, nu=0.3, alpha=0.02, m=-4.4, X0=-4.4, n_paths=4, S0=100.0, mu=0.0, seed=1)
    hp = heston.HestonParams(kappa=3.0, theta=0.03, xi=0.3, rho=-0.5, v0=0.04, measure="P", lam=0.0)
    h = heston.simulate_paths(hp, 100.0, 3 * ONE_DAY, 3, 4, mu=0.0, seed=1)
    return [(shocks_from_garch, sim, {}), (shocks_from_rfsv, r, {}), (shocks_from_heston, h, {"S0": 100.0})]


@pytest.mark.parametrize("i", [0, 1, 2])
def test_both_clocks_are_required(i):
    fn, obj, extra = _adapters()[i]
    with pytest.raises(TypeError):
        fn(obj, underlying=UND, horizon_sessions=1, **extra)                       # horizon_years missing
    with pytest.raises(TypeError):
        fn(obj, underlying=UND, horizon_years=3 * ONE_DAY, **extra)                # horizon_sessions missing
    for bad in (None, True, 0.0, -ONE_DAY, float("nan"), float("inf"), "1/365", np.array([ONE_DAY])):
        with pytest.raises(ValueError, match="horizon_years"):
            fn(obj, underlying=UND, horizon_sessions=1, horizon_years=bad, **extra)
    for bad in (None, True, 0, -1, 1.0, "1", np.float64(1.0)):
        with pytest.raises(ValueError, match="horizon_sessions"):
            fn(obj, underlying=UND, horizon_sessions=bad, horizon_years=3 * ONE_DAY, **extra)


def test_sessions_and_years_are_never_derived_from_each_other():
    sim = garch_sim(1, 200, seed=5)
    weekend = 3 * ONE_DAY                                      # Friday close -> Monday close: 1 session, 3 days
    s = shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=weekend)
    assert s.horizon_sessions == 1
    assert_close(s.horizon_years, weekend, rtol=1e-15)
    res = var_report(call_book(), snapshot(), s, financing="none", taylor_levels=())
    assert res.horizon_sessions == 1
    assert_close(res.horizon_years, weekend, rtol=1e-15)
    bk = dict(O.VR_G3_BOOK, h=weekend)
    assert_close(res.pnl, O.toy_book_pnl(np.log1p(s.spot_shocks), **bk), rtol=1e-12, atol=1e-12)
    one = shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    r1 = var_report(call_book(), snapshot(), one, financing="none", taylor_levels=())
    assert_close(r1.pnl, O.toy_book_pnl(np.log1p(one.spot_shocks), **O.VR_G3_BOOK), rtol=1e-12, atol=1e-12)
    assert (res.pnl < r1.pnl).all()                            # two more days of theta decay


def test_drift_and_convention_reach_the_report():
    s = shocks_from_garch(garch_sim(1, 50), underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    res = var_report(call_book(), snapshot(), s, financing="none", taylor_levels=())
    assert res.drift_convention == "log_return_per_session"
    assert_close(res.drift, 3e-4, rtol=1e-15)


@pytest.fixture(scope="module")
def returns():
    return _oracle_returns()


def test_point_in_time_is_inherited_by_the_report(returns):
    fit = garch.fit(returns, garch_spec())
    sim = garch.simulate(fit.spec, dict(fit.params), 1, n_paths=300, burn=0, sigma2_0=fit.sigma2_next, seed=3)
    s = shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY, fit=fit)
    res = var_report(call_book(), snapshot(), s, financing="none")
    assert res.point_in_time is True and res.reason is None and res.lookahead is None
    assert res.to_record()["point_in_time"] is True


def test_full_sample_fit_lookahead_propagates_to_the_report(returns):
    fit = garch.fit(returns, garch_spec(), lookahead="full_sample")
    sim = garch.simulate(fit.spec, dict(fit.params), 1, n_paths=300, burn=0, sigma2_0=fit.sigma2_next, seed=3)
    s = shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY, fit=fit)
    res = var_report(call_book(), snapshot(), s, financing="none")
    assert res.point_in_time is False and res.lookahead == "full_sample" and res.reason == "fit_not_point_in_time"


def test_rfsv_report_is_never_point_in_time():
    r = rfsv.simulate_rfsv(1, H=0.1, nu=0.3, alpha=0.02, m=-4.4, X0=-4.4, n_paths=100, S0=100.0, mu=1e-4, seed=2)
    s = shocks_from_rfsv(r, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    res = var_report(call_book(), snapshot(), s, financing="none")
    assert res.point_in_time is False and res.reason == "non_markov_no_history"
    assert res.drift_convention == "simple_per_session"
