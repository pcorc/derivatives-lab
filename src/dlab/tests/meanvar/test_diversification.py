"""MV-G5: diversification analytics of the U4 GMV, and the MK-06 uncorrelated-asset oracle.

MV-G5 (oracle; rtol 1e-12 on the polished GMV): effective_n 2.0713901783163173, DR 1.33913494831459, PCA risk
shares (ascending λ), ENB 3.7980963215648287, RC — recomputed by ``_p8_oracle.meanvar.portfolio_analytics`` on the
enumerated GMV. MV7: ENB is NaN plus a diagnostic when eigenvalues tie. MK-06 (MV-G20 part): adding an
uncorrelated asset of sd .15 gives V_new = 1/(1/V_old + 1/s²) both long-only and unconstrained.

Sources: Phase 8 contract §0.3 MV7, §4.2 MV-G5, MV-G20; catalog MK.C06; ERRATA MK-06, MK-11.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.meanvar.analytic import unconstrained_frontier
from dlab.meanvar.frontier import gmv
from dlab.meanvar.portfolio import portfolio_stats
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


def test_u4_gmv_analytics_mv_g5():
    g = om.recompute_golden("MV-G5")
    mu, S = om.universe("U4")
    inp = MeanVarInputs.from_moments(mu, S)
    pt = gmv(inp)
    assert pt.status == "polished"
    st = portfolio_stats(pt.x, inp)
    assert_close(st.effective_n_holdings, g["effective_n_holdings"], rtol=1e-12)
    assert_close(st.diversification_ratio, g["diversification_ratio"], rtol=1e-12)
    assert_close(st.pca_risk_shares, g["pca_risk_shares"], rtol=1e-12)
    assert_close(st.enb, g["enb"], rtol=1e-12)
    assert_close(st.rc, g["rc"], rtol=1e-12)
    assert_close(st.pct_rc, g["pct_rc"], rtol=1e-12)
    assert_close(st.V, g["V"], rtol=1e-12)
    assert_close(st.pca_risk_shares.sum(), 1.0, rtol=1e-14)
    # printed digits (documentation, contract §4.2)
    assert_close([st.effective_n_holdings, st.enb], [2.0713901783163173, 3.7980963215648287], rtol=1e-11)


def test_tied_eigenvalues_make_pca_shares_and_enb_nan():
    inp = MeanVarInputs(mu=np.array([0.05, 0.06, 0.07]), sigma=np.eye(3) * 0.04)
    st = portfolio_stats([0.2, 0.3, 0.5], inp)
    assert np.isnan(st.enb) and np.all(np.isnan(st.pca_risk_shares))
    assert st.diagnostics["eigenvalues_tied"] is True
    assert any("tie" in m for m in st.diagnostics["warnings"])
    assert np.isfinite(st.diversification_ratio)


def _with_uncorrelated(S, sd):
    n = S.shape[0]
    S5 = np.zeros((n + 1, n + 1))
    S5[:n, :n] = S
    S5[n, n] = sd * sd
    return S5


@pytest.mark.parametrize("method", ["slsqp", "active_set"])
def test_uncorrelated_asset_formula_mk06(method):
    o = om.recompute_golden("MV-G20")["uncorrelated"]
    mu, S = om.universe("U4")
    s = om.UNCORR_SD
    old = gmv(MeanVarInputs.from_moments(mu, S), method=method)
    new = gmv(MeanVarInputs.from_moments(np.r_[mu, 0.09], _with_uncorrelated(S, s)), method=method)
    formula = 1.0 / (1.0 / old.V + 1.0 / (s * s))
    assert_close(new.V, formula, rtol=1e-12)
    assert_close(new.V, o["V_new_long_only"], rtol=1e-12)


def test_uncorrelated_asset_formula_unconstrained_mk06():
    o = om.recompute_golden("MV-G20")["uncorrelated"]
    mu, S = om.universe("U4")
    s = om.UNCORR_SD
    a_old = unconstrained_frontier(MeanVarInputs.from_moments(mu, S))
    a_new = unconstrained_frontier(MeanVarInputs.from_moments(np.r_[mu, 0.09], _with_uncorrelated(S, s)))
    assert_close(a_new.V_gmv, 1.0 / (1.0 / a_old.V_gmv + 1.0 / (s * s)), rtol=1e-12)
    assert_close(a_new.V_gmv, o["formula_unconstrained"], rtol=1e-12)
    assert_close(a_new.V_gmv, 0.007486911497412013, rtol=1e-11)
