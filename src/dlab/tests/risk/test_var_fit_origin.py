"""Regression (review finding R3-HV-01): the VaR report compares the GARCH fit's origin with the as-of date.

A GARCH fit on a ``ReturnSeries`` records its origin, the last session date of the data. A sample conditioned
on a fit whose data ends after the snapshot's as-of session uses future data (conventions §7; contract §0.5
point-in-time rule 2). ``var_report`` must then report ``point_in_time`` False with reason "fit_after_asof"
and a lookahead. A fit that ends on or before the as-of session stays point in time. A fit on a bare array
has an integer origin that cannot be checked; the report records that in diagnostics.

Expected values: the as-of session date is the UTC calendar date of ``T0`` (2026-11-20), and the fit origins
are the last dates the tests build in-test, so the dates are known without calling the code under test.

Sources: Phase 8 interface contract §0.5 (point-in-time rules), VR3; docs/conventions.md §7.
"""
from __future__ import annotations

import numpy as np

from dlab.data.schemas import ReturnSeries
from dlab.exposure.p_scenarios import shocks_from_garch, var_report
from dlab.tests.risk.test_garch_conditioning import _oracle_returns
from dlab.tests.risk.test_shock_adapters import ONE_DAY, UND, equity_book, garch_spec, snapshot
from dlab.volforecast import garch

AS_OF_DATE = np.datetime64("2026-11-20")       # the UTC date of test_shock_adapters.T0 (21:00Z)


def _report(last_date):
    r = _oracle_returns()
    dates = np.datetime64(last_date) - np.arange(r.size)[::-1].astype("timedelta64[D]")
    fit = garch.fit(ReturnSeries(dates, r), garch_spec())
    assert np.datetime64(fit.origin, "D") == np.datetime64(last_date)
    sim = garch.simulate(fit.spec, dict(fit.params), 1, n_paths=200, burn=0, sigma2_0=fit.sigma2_next, seed=3)
    s = shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY, fit=fit)
    return s, var_report(equity_book(), snapshot(), s, financing="none", taylor_levels=())


def test_fit_ending_after_the_as_of_date_is_not_point_in_time():
    s, res = _report(AS_OF_DATE + np.timedelta64(1, "D"))
    assert s.point_in_time is True                        # the sample alone cannot know the as-of date
    assert res.point_in_time is False
    assert res.reason == "fit_after_asof"
    assert res.lookahead is not None
    chk = res.diagnostics["fit_origin_check"]
    assert chk["status"] == "after_as_of"
    assert chk["fit_origin"] == "2026-11-21" and chk["as_of_session"] == "2026-11-20"
    rec = res.to_record()
    assert rec["point_in_time"] is False and rec["reason"] == "fit_after_asof"


def test_fit_ending_far_after_the_as_of_date_is_not_point_in_time():
    _, res = _report("2029-02-11")
    assert res.point_in_time is False and res.reason == "fit_after_asof"


def test_fit_ending_on_the_as_of_session_is_point_in_time():
    _, res = _report(AS_OF_DATE)
    assert res.point_in_time is True and res.reason is None and res.lookahead is None
    assert res.diagnostics["fit_origin_check"]["status"] == "ok"


def test_fit_ending_before_the_as_of_session_is_point_in_time():
    _, res = _report(AS_OF_DATE - np.timedelta64(30, "D"))
    assert res.point_in_time is True and res.reason is None
    assert res.diagnostics["fit_origin_check"]["status"] == "ok"


def test_integer_origin_is_recorded_as_unverified():
    fit = garch.fit(_oracle_returns(), garch_spec())
    sim = garch.simulate(fit.spec, dict(fit.params), 1, n_paths=200, burn=0, sigma2_0=fit.sigma2_next, seed=3)
    s = shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY, fit=fit)
    res = var_report(equity_book(), snapshot(), s, financing="none", taylor_levels=())
    assert res.point_in_time is True                      # the fit's own flag; the date cannot be checked
    assert res.diagnostics["fit_origin_check"]["status"] == "origin_unverified"
