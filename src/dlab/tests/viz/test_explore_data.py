"""dlab.viz.explore: the M02 Should-tier chart builders against independent values (M02 WP5).

Each builder wraps library results; the checks use closed forms, the library calls they wrap (delegation), or
hand-checkable identities, never the builder's own output.

Sources: project summary D.3; docs/milestones/M02_visualization/PLAN.md section 2.4 and WP5; ERRATA MK-11, HP-30.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.result import validate_measure
from dlab.tests._helpers import assert_close, assert_mc_within
from dlab.viz import explore as X


def test_model_prices_agree_with_the_closed_form_within_engine_tolerances():
    from scipy.stats import norm
    S, K, T, r, sigma, q = 100.0, 100.0, 0.5, 0.03, 0.2, 0.01
    d1 = (math.log(S / K) + (r - q + sigma ** 2 / 2) * T) / (sigma * math.sqrt(T))
    bs = S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d1 - sigma * math.sqrt(T))
    d = X.xp_model_prices_data()
    assert_close(d.reference, bs, rtol=1e-12)
    crr, lr, fd, mc = d.price
    assert_close([crr, lr, fd], [bs] * 3, atol=5e-3)          # CRR O(1/n) sawtooth; LR and FD far tighter
    assert_close(lr, bs, atol=1e-5)
    assert_mc_within(mc, d.mc_stderr, bs)
    # against d.reference (checked above), not bs: two closed forms differ by 7e-15 (terms ~ 50), 1.6e-8 of the LR error
    assert_close(d.abs_error, np.abs(d.price - d.reference), rtol=1e-12, atol=1e-15)
    assert d.measure == "Q" and len(d.engines) == 4


def test_leg_jacobian_is_the_library_jacobian():
    from dlab.structures import fixtures
    from dlab.structures.sensitivity import leg_bump_jacobian
    terms = fixtures.ticket_a_terms(term_years=fixtures.MOCK_MARKET["term_years"])
    sk = fixtures.mock_pricers()["bs_skew"]
    j = leg_bump_jacobian(terms, sk.marks, spot=sk.spot, r=sk.r, q=sk.q, T=sk.T, bump=0.01)
    d = X.xp_leg_jacobian_data()
    assert_close(d.dcap, j.dcap, rtol=1e-12, atol=1e-15)
    assert d.roles == tuple(str(x) for x in j.roles) and d.measure == j.measure


def test_clean_surface_passes_and_the_inverted_one_has_the_closed_form_calendar_gap():
    clean = X.xp_surface_data()
    assert clean.passed and clean.findings == ()
    assert_close(clean.w_grid, clean.iv_grid ** 2 * clean.taus[:, None], rtol=1e-14)
    bad = X.xp_surface_data(inverted=True)
    assert not bad.passed
    gap = abs(0.14 ** 2 * 1.0 - 0.30 ** 2 * 0.25)
    cal = [f for f in bad.findings if f.startswith("calendar")]
    assert len(cal) == 1 and f"{gap:.6f}" in cal[0]
    for labels in clean.measures.values():
        for lab in labels:
            validate_measure(lab)


@pytest.mark.slow
def test_calibration_residuals_reproduce_the_fit_rmse():
    d = X.xp_calibration_residuals_data()
    assert d.residual_vol_pts.shape == (4, 7)
    rms = math.sqrt(float(np.nanmean(d.residual_vol_pts ** 2)))
    assert_close(rms, d.rmse_vol_pts, rtol=1e-9)
    assert d.rmse_vol_pts < 0.4  # 0.2 vol-point noise (tour section 5.4 bound)
    assert set(d.measures["residual_vol_pts"]) >= {"traded"}


def test_frontier_weights_are_budgets_and_effective_n_is_mk11():
    d = X.xp_frontier_weights_data()
    assert_close(d.x.sum(axis=1), 1.0, atol=1e-8)
    assert (d.x >= -1e-10).all()
    assert_close(d.effective_n, 1.0 / (d.x ** 2).sum(axis=1), rtol=1e-12)
    assert (np.diff(d.E) >= -1e-10).all()
    assert d.measure == "P" or d.measure.startswith("P-forecast:")


def test_heston_vega_is_the_library_report():
    from dlab.models import heston
    d = X.xp_heston_vega_data(rho=-0.5)
    rep = heston.vega_report(100.0, d.K, 1.0, 0.03, 0.01, "call",
                             params=heston.HestonParams(kappa=1.5, theta=0.04, xi=0.6, rho=-0.5, v0=0.03))
    for f in ("dv0", "dtheta", "drho", "dxi"):
        assert_close(getattr(d, f), np.asarray(getattr(rep, f)), rtol=1e-12, atol=1e-15)
    assert d.measure == "Q-model:heston"


def test_return_stats_panel_is_dlab_analytics_on_the_same_series():
    from dlab.analytics import historical_var_es, return_stats
    from dlab.core.daycount import SESSIONS_PER_YEAR
    d = X.xp_return_stats_data()
    s = return_stats(d.returns, periods_per_year=SESSIONS_PER_YEAR, risk_free=0.0, target=0.0)
    assert_close([d.summary["Sharpe"], d.summary["max drawdown"]], [s.sharpe, s.max_drawdown], rtol=1e-12)
    h = historical_var_es(d.returns, alpha=(d.alpha,))
    assert_close(d.var_table["historical"]["VaR"], h.var[0], rtol=1e-12)
    assert d.measure == "P"
    x2 = X.xp_return_stats_data()
    assert np.array_equal(d.returns, x2.returns), "seeded and reproducible"
