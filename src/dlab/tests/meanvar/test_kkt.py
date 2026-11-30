"""KKT residuals (contract MV3 d): exact points score at rounding level, wrong points do not.

Goldens from ``_p8_oracle.meanvar`` (``exact_target``, ``max_e_endpoint``, its own ``kkt_residuals`` computed in
the test, never the code under test): the MK-25 false success (0.41493…, 0.58506…, 0) at E = max μ of the tie
universe has relative stationarity 0.14999928 (> 1e-4: rejected), while the true endpoint (.5, .5, 0) reports 0
stationarity and 0 dual infeasibility once γ is minimized exactly (the oracle deviation note of G0-meanvar).

Sources: Phase 8 contract §0.3 MV3 (d), §0.4 MK-25, §4.2 MV-G12; ERRATA MK-25.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.meanvar.solvers import kkt_residuals
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om

KEYS = ("stationarity", "dual_infeasibility", "budget", "target", "negativity")


def _inp(name):
    mu, S = om.universe(name)
    return MeanVarInputs.from_moments(mu, S), mu, S


@pytest.mark.parametrize("E", [0.075, 0.10, 0.115, 0.125])
def test_exact_points_have_rounding_level_residuals(E):
    inp, mu, S = _inp("U4")
    x, sup = om.exact_target(mu, S, E)
    k = kkt_residuals(x, inp, E=E)
    for key in KEYS:
        assert k[key] <= 1e-12, (key, k[key])
    assert k["support"] == sup
    ref = om.kkt_residuals(x, mu, S, E)
    assert_close([k["nu"], k["gamma"], k["V"]], [ref["nu"], ref["gamma"], ref["V"]], rtol=1e-9)


def test_gmv_residuals_drop_gamma():
    inp, mu, S = _inp("FIG3")
    x, _, _ = om.gmv_enumeration(S)
    k = kkt_residuals(x, inp)
    assert_close(k["gamma"], 0.0, atol=1e-300)
    assert k["stationarity"] <= 1e-12 and k["dual_infeasibility"] <= 1e-12
    assert_close(k["target"], 0.0, atol=1e-300)


def test_mk25_false_success_is_rejected():
    inp, mu, S = _inp("TIE")
    k = kkt_residuals(om.MK25_FALSE_SUCCESS_X, inp, E=0.10)
    ref = om.kkt_residuals(om.MK25_FALSE_SUCCESS_X, mu, S, 0.10)
    assert_close(k["stationarity"], ref["stationarity"], rtol=1e-10)
    assert_close(k["stationarity"], om.recompute_golden("MV-G12")["false_success_stationarity"], rtol=1e-10)
    assert k["stationarity"] > 1e-4


def test_true_tie_endpoint_has_zero_dual_infeasibility():
    inp, mu, S = _inp("TIE")
    ep = om.max_e_endpoint(mu, S)
    k = kkt_residuals(ep["x"], inp, E=0.10)
    assert k["stationarity"] <= 1e-13
    assert_close(k["dual_infeasibility"], 0.0, atol=1e-300)
    ref = om.kkt_residuals(ep["x"], mu, S, 0.10)
    assert_close(k["dual_infeasibility"], ref["dual_infeasibility"], atol=1e-300)


def test_a_wrong_support_shows_dual_infeasibility():
    inp, mu, S = _inp("U4")
    # the minimum-variance point on the restricted support {0, 1, 2} at E = 0.09 is not the long-only optimum
    idx = [0, 1, 2]
    k3 = 3
    A = np.zeros((5, 5))
    A[:3, :3] = S[np.ix_(idx, idx)]
    A[:3, 3] = -1.0
    A[:3, 4] = -mu[idx]
    A[3, :3] = 1.0
    A[4, :3] = mu[idx]
    sol = np.linalg.solve(A, np.r_[np.zeros(k3), 1.0, 0.09])
    x = np.zeros(4)
    x[idx] = sol[:3]
    k = kkt_residuals(x, inp, E=0.09)
    ref = om.kkt_residuals(x, mu, S, 0.09)
    assert k["stationarity"] <= 1e-12
    assert k["dual_infeasibility"] > 1e-3
    assert_close(k["dual_infeasibility"], ref["dual_infeasibility"], rtol=1e-9)


def test_infeasible_points_report_budget_target_and_negativity():
    inp, mu, S = _inp("U4")
    x = np.array([0.6, 0.5, -0.05, 0.0])
    k = kkt_residuals(x, inp, E=0.08)
    assert_close(k["budget"], 0.05, rtol=1e-12)
    assert_close(k["negativity"], 0.05, rtol=1e-12)
    assert_close(k["target"], abs(mu @ x - 0.08) / np.ptp(mu), rtol=1e-12)


def test_nan_weights_give_nan_residuals_and_shapes_are_checked():
    inp, _, _ = _inp("U4")
    k = kkt_residuals(np.full(4, np.nan), inp, E=0.08)
    assert all(np.isnan(k[key]) for key in KEYS)
    with pytest.raises(ValueError, match="x"):
        kkt_residuals(np.ones(3) / 3, inp)
    with pytest.raises(ValueError, match="E"):
        kkt_residuals(np.ones(4) / 4, inp, E=float("inf"))
    with pytest.raises(TypeError):
        kkt_residuals(np.ones(4) / 4, inp, 0.08)            # E is keyword-only
