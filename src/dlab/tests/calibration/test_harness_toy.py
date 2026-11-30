"""The model-agnostic harness on a toy smile model (contract §3.2 "toy model" row; gate G2a).

σ(k) = a + b·k, once as ``iv_slice`` and once as a Black-76 ``price_slice`` (inverted by the harness):
a noise-free round trip from every Latin-hypercube start recovers the truth to rtol 1e-10. The market
IVs are the closed form a0 + b0·k (``_oracle_b2``), never the code under test."""
from __future__ import annotations

import numpy as np
import pytest

from dlab.calibration.least_squares import CalibrationProblem, CalibrationResult, ModelSpec, QuoteSet, calibrate
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, TOY_TRUTH, toy_iv, toy_price, toy_quotes

TRUTH = np.array([TOY_TRUTH["a"], TOY_TRUTH["b"]])


def _problem(kind: str, space="iv", weights="vega"):
    d, iv = toy_quotes()
    q = QuoteSet.from_arrays(tau=d.tau, K=d.K, F=d.F, DF=d.DF, right=np.where(d.call, "call", "put"), iv=iv,
                             S=d.S, weights=weights, asof="2026-01-02T21:00:00Z", snapshot_id="toy:1")
    fn = {"iv_slice": toy_iv} if kind == "iv" else {"price_slice": toy_price}
    m = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, **fn)
    return CalibrationProblem(quotes=q, model=m, space=space)


@pytest.mark.parametrize("kind", ["iv", "price"])
def test_noise_free_round_trip_from_every_lhs_start(kind):
    """rtol 1e-10 from every start needs gtol below the 1e-12 default: scipy's trf gtol is absolute on
    the scaled gradient Jᵀr, and with r = √w·ΔIV (w ≈ 1/39) the default stops one start at 1.9e-9
    relative error in b (measured). The default-tolerance fit is checked at rtol 1e-8 below."""
    pr = _problem(kind)
    res = calibrate(pr, scope="joint", n_starts=5, seed=0, gtol=1e-15)
    assert isinstance(res, CalibrationResult)
    assert len(res.starts) == 5 and all(s.kind == "lhs" for s in res.starts)
    # the LHS starts are the oracle's CH4 draws (nudged inside the box)
    lb = np.array([TOY_BOUNDS[n][0] for n in ("a", "b")])
    ub = np.array([TOY_BOUNDS[n][1] for n in ("a", "b")])
    assert_close(np.array([s.x0 for s in res.starts]), oc.lhs_points(5, lb, ub, seed=0), atol=1e-15, rtol=1e-15)
    for s in res.starts:
        assert_close(s.x, TRUTH, rtol=1e-10, label=f"start {s.index}")
    assert_close([res.params["a"], res.params["b"]], TRUTH, rtol=1e-10)
    assert_close(res.model_iv, res.market_iv, atol=1e-11)
    assert res.status == "converged" and res.success
    assert res.scope == "joint" and res.model_id == "toy"
    assert res.n_penalized_evals == 0 and not res.penalized_at_solution
    assert res.seed_info["seed"] == 0
    default = calibrate(pr, scope="joint", n_starts=5, seed=0)
    for s in default.starts:
        assert_close(s.x, TRUTH, rtol=1e-8, label=f"default tolerances, start {s.index}")


def test_price_space_round_trip():
    for space in ("price", "vega_scaled_price"):
        res = calibrate(_problem("price", space=space), scope="joint", n_starts=2, seed=0)
        assert_close([res.params["a"], res.params["b"]], TRUTH, rtol=1e-9, label=space)
        assert res.space == space


def test_x0_start_and_seed_start_order():
    pr = _problem("iv")
    res = calibrate(pr, scope="joint", x0={"a": 0.3, "b": 0.1}, n_starts=2)
    assert [s.kind for s in res.starts] == ["x0", "lhs", "lhs"]
    assert_close(res.starts[0].x0, [0.3, 0.1], rtol=1e-15)
    seeded = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, iv_slice=toy_iv,
                       seed=lambda q: {"a": 0.25, "b": 0.0})
    pr2 = CalibrationProblem(quotes=pr.quotes, model=seeded)
    res2 = calibrate(pr2, scope="joint", n_starts=1)
    assert [s.kind for s in res2.starts] == ["seed", "lhs"]
    res3 = calibrate(pr2, scope="joint", x0={"a": 0.3, "b": 0.1}, n_starts=0)
    assert [s.kind for s in res3.starts] == ["x0"]          # the seed start runs only without x0
    assert_close([res3.params["a"], res3.params["b"]], TRUTH, rtol=1e-10)


def test_result_is_reproducible_for_a_fixed_seed():
    pr = _problem("iv")
    r1 = calibrate(pr, scope="joint", n_starts=3, seed=7)
    r2 = calibrate(pr, scope="joint", n_starts=3, seed=7)
    for s1, s2 in zip(r1.starts, r2.starts):
        assert_close(s1.x0, s2.x0, atol=1e-15)
        assert_close(s1.x, s2.x, atol=1e-15)
