"""MV-G4 and MV-G6: portfolio statistics identities and the S1 third-moment diagnostic.

MV-G4 (identities): E6 two-term = double sum = matrix form (1e-12·V); Euler Σ RC = V (1e-15 relative); pct sums to
1; V = 0 (ρ = −1 pair) → pct NaN plus a diagnostic (ERRATA MK-24); x = (2, −1) → effective_n 0.2 (MK-11).
MV-G6 (oracle; rtol 1e-12): the S1 panel (6 × 3, x (.5, .3, .2)): M3, g1 (= scipy skew bias=True), G1; no panel →
None (MK-22).

Sources: Phase 8 contract §0.3 MV7, §4.2 MV-G4, MV-G6; catalog MK.C06; ERRATA MK-11, MK-19, MK-22, MK-24.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from dlab.meanvar.portfolio import portfolio_stats
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


def _random_case(seed, n=6):
    rng = np.random.default_rng(seed)
    mu, S = om.random_universe(rng, n)
    x = rng.dirichlet(np.ones(n))
    return MeanVarInputs.from_moments(mu, S), x


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_e6_two_term_double_sum_and_matrix_forms_agree(seed):
    inp, x = _random_case(seed)
    S = np.asarray(inp.sigma)
    n = x.size
    two_term = sum(x[i] ** 2 * S[i, i] for i in range(n)) + 2.0 * sum(
        x[i] * x[j] * S[i, j] for i in range(n) for j in range(i + 1, n))
    double = sum(x[i] * x[j] * S[i, j] for i in range(n) for j in range(n))
    st = portfolio_stats(x, inp)
    assert_close(st.V, two_term, rtol=1e-12)
    assert_close(st.V, double, rtol=1e-12)
    assert_close(st.E, float(np.dot(inp.mu, x)), rtol=1e-14)
    assert_close(st.sigma, np.sqrt(two_term), rtol=1e-12)


@pytest.mark.parametrize("seed", [4, 5])
def test_euler_decomposition_and_marginal_variance(seed):
    inp, x = _random_case(seed)
    st = portfolio_stats(x, inp)
    assert_close(st.rc.sum(), st.V, rtol=1e-14)
    assert_close(st.pct_rc.sum(), 1.0, rtol=1e-14)
    assert_close(st.marginal_variance, 2.0 * np.asarray(inp.sigma) @ x, rtol=1e-14)
    assert_close(st.herfindahl, float(x @ x), rtol=1e-15)
    assert_close(st.effective_n_holdings, 1.0 / float(x @ x), rtol=1e-15)
    assert_close(st.weights_sum, 1.0, rtol=1e-14)
    assert st.diagnostics["warnings"] == ()


def test_long_short_effective_n_is_ill_behaved_mk11():
    inp = MeanVarInputs(mu=np.array([0.1, 0.05]), sigma=np.eye(2) * 0.04)
    st = portfolio_stats([2.0, -1.0], inp)
    assert_close(st.effective_n_holdings, om.recompute_golden("MV-G4")["effective_n_2_m1"], rtol=1e-15)


def test_riskless_rho_minus_one_mix_gives_nan_pct_and_a_diagnostic_mk24():
    g = om.recompute_golden("MV-G4")
    s1, s2 = 0.2, 0.3
    S = np.array([[s1 * s1, -s1 * s2], [-s1 * s2, s2 * s2]])
    inp = MeanVarInputs(mu=np.array([0.08, 0.12]), sigma=S)
    w = g["rho_m1_w"]
    st = portfolio_stats([w, 1.0 - w], inp)
    assert_close([st.V, st.sigma], 0.0, atol=1e-300)            # clamped to an exact zero (MV7)
    assert np.all(np.isnan(st.pct_rc)) and np.isnan(st.enb) and np.isnan(st.diversification_ratio)
    assert any("MK-24" in m for m in st.diagnostics["warnings"])


def test_weights_not_summing_to_one_are_reported_raw():
    mu, S = om.universe("U4")
    inp = MeanVarInputs.from_moments(mu, S)
    x = np.array([0.5, 0.3, 0.1, 0.05])
    st = portfolio_stats(x, inp)
    assert_close(st.weights_sum, 0.95, rtol=1e-14)
    assert_close(st.x, x, rtol=1e-15)
    assert any("not 1" in m for m in st.diagnostics["warnings"])


def test_s1_panel_skewness_mv_g6():
    g = om.recompute_golden("MV-G6")
    panel = np.array(om.S1_PANEL)
    inp = MeanVarInputs.from_returns(panel)
    st = portfolio_stats(om.S1_X, inp)
    assert st.diagnostics["panel_source"] == "inputs.returns"
    assert_close([st.m3, st.skew_g1, st.skew_G1], [g["M3"], g["g1"], g["G1"]], rtol=1e-12)
    assert_close(st.skew_g1, stats.skew(panel @ np.array(om.S1_X), bias=True), rtol=1e-12)
    assert_close(st.skew_G1, stats.skew(panel @ np.array(om.S1_X), bias=False), rtol=1e-12)


def test_s1_needs_a_panel_mk22():
    mu, S = om.universe("FIG2")
    inp = MeanVarInputs.from_moments(mu, S)
    st = portfolio_stats(om.S1_X, inp)
    assert st.m3 is None and st.skew_g1 is None and st.skew_G1 is None
    st2 = portfolio_stats(om.S1_X, inp, returns=np.array(om.S1_PANEL))
    assert st2.diagnostics["panel_source"] == "argument"
    assert_close(st2.m3, om.recompute_golden("MV-G6")["M3"], rtol=1e-12)
    with pytest.raises(ValueError, match="returns"):
        portfolio_stats(om.S1_X, inp, returns=np.zeros((5, 2)))


def test_x_shape_and_inputs_type_are_checked():
    mu, S = om.universe("U4")
    inp = MeanVarInputs.from_moments(mu, S)
    with pytest.raises(ValueError, match="x"):
        portfolio_stats([0.5, 0.5], inp)
    with pytest.raises(ValueError, match="inputs"):
        portfolio_stats([0.25] * 4, (mu, S))
