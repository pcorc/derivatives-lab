"""CH-G3: the normative Latin hypercube of CH4 (contract §3.2 "CH-G3 LHS" row; owner decision R3).

Goldens are the oracle's hand implementation of the CH4 algorithm (``_p7_oracle.calib.lhs_points``), never
``scipy.stats.qmc`` (its ``rng=`` keyword is missing on scipy 1.11.4)."""
from __future__ import annotations

import numpy as np
import pytest

from dlab.calibration.least_squares import CalibrationProblem, ModelSpec, calibrate, latin_hypercube
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import toy_iv
from dlab.tests.calibration.test_harness_merton import quotes_from

LB = np.array([0.01, 0.0, -1.0, 0.01])
UB = np.array([2.0, 5.0, 1.0, 1.0])


@pytest.mark.parametrize("n", [1, 5, 17])
def test_one_point_per_stratum_per_dimension(n):
    x, _ = latin_hypercube(n, LB, UB, seed=3)
    assert x.shape == (n, 4)
    u = (x - LB) / (UB - LB)
    assert np.all((u >= 0.0) & (u < 1.0))
    strata = np.floor(u * n).astype(int)
    for j in range(4):
        assert sorted(strata[:, j].tolist()) == list(range(n))


@pytest.mark.parametrize("seed", [0, 1, 12345])
def test_draws_equal_the_oracle_ch4_algorithm(seed):
    x, info = latin_hypercube(7, LB, UB, seed=seed)
    assert_close(x, oc.lhs_points(7, LB, UB, seed=seed), atol=1e-15, rtol=1e-15)
    assert info["seed"] == seed and info["seed_drawn"] is False


def test_seed_none_replays_and_generator_is_recorded():
    x1, info = latin_hypercube(6, LB, UB, seed=None)
    assert info["seed_drawn"] is True and isinstance(info["seed"], int)
    x2, info2 = latin_hypercube(6, LB, UB, seed=info["seed"])
    assert_close(x1, x2, atol=1e-15)
    assert info2["seed_drawn"] is False
    g = np.random.default_rng(99)
    x3, info3 = latin_hypercube(6, LB, UB, seed=g)
    assert info3["seed"] == "generator"
    assert_close(x3, oc.lhs_points(6, LB, UB, seed=np.random.default_rng(99)), atol=1e-15)


def test_log_uniform_dimensions():
    lb = np.array([0.01, 1e-4, -1.0])
    ub = np.array([20.0, 1.0, 1.0])
    mask = np.array([True, True, False])
    x, _ = latin_hypercube(9, lb, ub, seed=0, log_scale=mask)
    assert_close(x, oc.lhs_points(9, lb, ub, seed=0, log_scale=mask), atol=1e-15, rtol=1e-14)
    u = (np.log(x[:, :2]) - np.log(lb[:2])) / (np.log(ub[:2]) - np.log(lb[:2]))
    for j in range(2):                                     # one point per log-stratum
        assert sorted(np.floor(u[:, j] * 9).astype(int).tolist()) == list(range(9))
    with pytest.raises(ValueError, match="log_scale"):
        latin_hypercube(3, np.array([0.0, 1.0]), np.array([1.0, 2.0]), log_scale=np.array([True, False]))
    with pytest.raises(ValueError, match="log_scale"):
        latin_hypercube(3, lb, ub, log_scale=[1, 1, 0])     # not a bool mask
    with pytest.raises(ValueError, match="log_scale"):
        latin_hypercube(3, lb, ub, log_scale=np.array([True, False]))


def test_validation():
    with pytest.raises(ValueError, match="n"):
        latin_hypercube(-1, LB, UB)
    with pytest.raises(ValueError, match="lb"):
        latin_hypercube(3, UB, LB)
    with pytest.raises(ValueError, match="lb"):
        latin_hypercube(3, LB[:2], UB)
    with pytest.raises(ValueError, match="seed"):
        latin_hypercube(3, LB, UB, seed=-1)
    x, _ = latin_hypercube(0, LB, UB)
    assert x.shape == (0, 4)


def test_calibrate_starts_use_the_spec_log_scale_and_record_the_seed():
    """The harness draws its starts by CH4 over the free parameters, log-uniform for
    ``ModelSpec.log_scale`` names, nudged inside the box (CH3), with the seed recorded (R3)."""
    d = oc.design_merton_chg1((0.5,))
    iv = 0.2 - 0.1 * np.asarray(d.k)
    bounds = {"a": (0.05, 0.40), "b": (-0.25, 0.25)}
    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=bounds, iv_slice=toy_iv, log_scale=("a",))
    pr = CalibrationProblem(quotes=quotes_from(d, iv), model=spec)
    lb, ub = np.array([0.05, -0.25]), np.array([0.40, 0.25])
    res = calibrate(pr, scope="joint", n_starts=4, seed=11)
    want = oc.nudge_inside(oc.lhs_points(4, lb, ub, seed=11, log_scale=np.array([True, False])), lb, ub)
    assert_close(np.array([s.x0 for s in res.starts]), want, atol=1e-15, rtol=1e-15)
    assert res.seed_info["seed"] == 11
    replay = calibrate(pr, scope="joint", n_starts=4, seed=None)
    again = calibrate(pr, scope="joint", n_starts=4, seed=replay.seed_info["seed"])
    assert_close(np.array([s.x0 for s in replay.starts]), np.array([s.x0 for s in again.starts]), atol=1e-15)
    with pytest.raises(ValueError, match="log_scale"):
        ModelSpec(model_id="toy", param_names=("a", "b"), bounds=bounds, iv_slice=toy_iv, log_scale=("b",))
