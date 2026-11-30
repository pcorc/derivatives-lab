"""CH11 validation of ModelSpec, CalibrationProblem and calibrate (contract §3.2 "CH11 validation" row):
every invalid input raises ValueError naming the argument; fixed parameters never move."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from dlab.calibration import least_squares as ls
from dlab.calibration.least_squares import CalibrationProblem, ModelSpec, QuoteSet, calibrate
from dlab.tests._helpers import assert_close
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, toy_iv, toy_price, toy_quotes


def _quotes():
    d, iv = toy_quotes()
    return QuoteSet.from_arrays(tau=d.tau, K=d.K, F=d.F, DF=d.DF, right=np.where(d.call, "call", "put"), iv=iv,
                                S=d.S)


def _spec(**over):
    kw = dict(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, iv_slice=toy_iv)
    kw.update(over)
    return ModelSpec(**kw)


def test_constants():
    assert ls.SPACES == ("iv", "vega_scaled_price", "price")
    assert ls.SCOPES == ("per_slice", "joint")
    assert ls.SE_KINDS == ("auto", "classical", "sandwich")
    assert ls.LOSSES == ("linear",)
    assert ls.RESULT_STATUS == ("converged", "not_converged", "all_starts_failed", "insufficient_quotes")
    assert ls.PENALTY_IV == 1.0 and ls.COND_WARN == 1e2 and ls.CORR_FLAG == 0.95
    assert ls.DEFAULT_N_STARTS == 5 and ls.VOL_POINTS == 100.0
    assert issubclass(ls.IdentifiabilityWarning, UserWarning)


def test_calibrate_signature_is_frozen():
    sig = inspect.signature(calibrate)
    assert list(sig.parameters) == ["problem", "scope", "x0", "n_starts", "seed", "warm_start", "se", "ftol",
                                    "xtol", "gtol", "max_nfev"]
    assert sig.parameters["scope"].default == "per_slice"
    assert sig.parameters["se"].default == "auto"
    assert sig.parameters["n_starts"].default == 5 and sig.parameters["seed"].default == 0


@pytest.mark.parametrize("bounds", [
    {"a": (0.4, 0.1), "b": (-0.25, 0.25)},            # lb > ub
    {"a": (0.1, 0.1), "b": (-0.25, 0.25)},            # lb == ub
    {"a": (0.1, np.inf), "b": (-0.25, 0.25)},         # non-finite
    {"a": (np.nan, 0.4), "b": (-0.25, 0.25)},
    {"a": (0.1, 0.4)},                                # missing
    {"a": (0.1, 0.4), "b": (-0.25, 0.25), "c": (0.0, 1.0)},   # unknown
])
def test_model_bounds_validation(bounds):
    with pytest.raises(ValueError, match="bounds"):
        _spec(bounds=bounds)


def test_model_spec_validation():
    with pytest.raises(ValueError, match="param_names"):
        _spec(param_names=("a", "a"), bounds={"a": (0.1, 0.4)})
    with pytest.raises(ValueError, match="model_id"):
        _spec(model_id="toy model")
    with pytest.raises(ValueError, match="model_id"):
        _spec(model_id="")
    with pytest.raises(ValueError, match="price_slice"):
        _spec(price_slice=toy_price)                 # both given
    with pytest.raises(ValueError, match="price_slice"):
        _spec(iv_slice=None)                         # neither
    with pytest.raises(ValueError, match="log_scale"):
        _spec(log_scale=("c",))
    with pytest.raises(ValueError, match="log_scale"):
        _spec(log_scale=("b",))                      # lb < 0
    assert _spec(log_scale=("a",)).log_scale == ("a",)


def test_problem_validation():
    q, m = _quotes(), _spec()
    with pytest.raises(ValueError, match="fixed"):
        CalibrationProblem(quotes=q, model=m, fixed={"c": 1.0})
    with pytest.raises(ValueError, match="fixed"):
        CalibrationProblem(quotes=q, model=m, fixed={"a": np.inf})
    with pytest.raises(ValueError, match="fixed"):
        CalibrationProblem(quotes=q, model=m, fixed={"a": 0.2, "b": 0.0})
    with pytest.raises(ValueError, match="space"):
        CalibrationProblem(quotes=q, model=m, space="log_price")
    for loss in ("soft_l1", "huber", "cauchy"):
        with pytest.raises(ValueError, match="loss"):
            CalibrationProblem(quotes=q, model=m, loss=loss)
    with pytest.raises(ValueError, match="bounds"):
        CalibrationProblem(quotes=q, model=m, bounds={"a": (0.3, 0.2)})
    with pytest.raises(ValueError, match="bounds"):
        CalibrationProblem(quotes=q, model=m, bounds={"z": (0.0, 1.0)})
    with pytest.raises(ValueError, match="quotes"):
        CalibrationProblem(quotes={"iv": 1}, model=m)
    pr = CalibrationProblem(quotes=q, model=m, bounds={"a": (0.15, 0.3)})
    assert pr.bounds["a"] == (0.15, 0.3) and pr.bounds["b"] == TOY_BOUNDS["b"]
    assert CalibrationProblem(quotes=q, model=m).bounds["a"] == TOY_BOUNDS["a"]


def test_calibrate_argument_validation():
    pr = CalibrationProblem(quotes=_quotes(), model=_spec())
    good = {"a": 0.2, "b": 0.0}
    cases = [
        ({"scope": "global"}, "scope"),
        ({"se": "hc3"}, "se"),
        ({"x0": {"a": 0.2}}, "x0"),                         # missing free name
        ({"x0": {"a": 0.2, "b": 0.0, "c": 1.0}}, "x0"),     # unknown name
        ({"x0": {"a": np.nan, "b": 0.0}}, "x0"),
        ({"x0": {"a": np.inf, "b": 0.0}}, "x0"),
        ({"x0": {"a": 0.5, "b": 0.0}}, "x0"),               # outside bounds
        ({"x0": [0.2, 0.0]}, "x0"),
        ({"n_starts": -1}, "n_starts"),
        ({"n_starts": True}, "n_starts"),
        ({"n_starts": 0}, "n_starts"),                      # no start at all
        ({"x0": good, "ftol": 0.0}, "ftol"),
        ({"x0": good, "xtol": np.nan}, "xtol"),
        ({"x0": good, "gtol": -1.0}, "gtol"),
        ({"x0": good, "max_nfev": 0}, "max_nfev"),
        ({"x0": good, "warm_start": {"a": 0.2, "b": 0.0}}, "warm_start"),
    ]
    for kw, name in cases:
        kw.setdefault("scope", "joint")
        if name != "n_starts":
            kw.setdefault("n_starts", 0)
        with pytest.raises(ValueError, match=name):
            calibrate(pr, **kw)
    with pytest.raises(ValueError, match="problem"):
        calibrate("not a problem", scope="joint")


def test_joint_scope_needs_more_quotes_than_free_parameters():
    d, iv = toy_quotes(taus=(0.5,))
    q = QuoteSet.from_arrays(tau=d.tau[:2], K=d.K[:2], F=d.F[:2], DF=d.DF[:2], right="put", iv=iv[:2], S=d.S)
    pr = CalibrationProblem(quotes=q, model=_spec())
    with pytest.raises(ValueError, match="quotes"):
        calibrate(pr, scope="joint", x0={"a": 0.2, "b": 0.0}, n_starts=0)


def test_fixed_parameters_never_move():
    pr = CalibrationProblem(quotes=_quotes(), model=_spec(), fixed={"b": -0.05})
    res = calibrate(pr, scope="joint", n_starts=3)
    assert res.free == ("a",) and res.params["b"] == -0.05
    assert res.fixed["b"] == -0.05 and res.x.shape == (1,)
    # a start on a bound is nudged inside; x0 may carry fixed names (ignored)
    res2 = calibrate(pr, scope="joint", x0={"a": 0.1, "b": 0.3}, n_starts=0)
    assert res2.starts[0].x0[0] > 0.1 and res2.params["b"] == -0.05
    assert_close(res2.params["a"], res.params["a"], rtol=1e-8)
