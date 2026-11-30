"""CH10 warm start and point-in-time (contract §3.2 "CH10 warm start" row; docs/conventions.md §7).

A warm start is a prior *fit* (CalibrationResult, SliceFits, or a fit object exposing ``.result``) of the
same model, dated no later than the quotes; it becomes start #0 and suppresses the model seed start
(CH4). Truth values come from the toy closed form and the oracle Merton series."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import (CalibrationProblem, CalibrationResult, IdentifiabilityWarning,
                                            ModelSpec, SliceFits, calibrate)
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, toy_iv, toy_quotes
from dlab.tests.calibration.test_harness_merton import MERTON_NAMES, TRUTH as M_TRUTH, merton_problem, quotes_from

T0 = "2026-01-02T21:00:00Z"
T1 = "2026-01-05T21:00:00Z"


def _spec(model_id="toy", names=("a", "b"), seed=None):
    bounds = TOY_BOUNDS if names == ("a", "b") else {n: (-1.0, 1.0) for n in names}
    return ModelSpec(model_id=model_id, param_names=names, bounds=bounds, iv_slice=lambda p, **kw: toy_iv(p, **kw),
                     seed=seed)


def _problem(asof=T0, spec=None, snapshot_id="toy:day0"):
    d, iv = toy_quotes()
    return CalibrationProblem(quotes=quotes_from(d, iv, asof=asof, snapshot_id=snapshot_id),
                              model=_spec() if spec is None else spec)


class _FitLike:
    """A HestonFit / MertonFit / SABRFit stand-in: anything exposing ``.result``."""

    def __init__(self, result):
        self.result = result


def test_warm_start_runs_exactly_one_start_and_reproduces_the_prior():
    seeded = _spec(seed=lambda q: {"a": 0.25, "b": 0.0})
    prior = calibrate(_problem(spec=seeded), scope="joint", n_starts=5, seed=0)
    assert [s.kind for s in prior.starts] == ["seed"] + ["lhs"] * 5
    warm = calibrate(_problem(asof=T1, spec=seeded, snapshot_id="toy:day1"), scope="joint", warm_start=prior,
                     n_starts=0)
    assert [s.kind for s in warm.starts] == ["warm"]          # no model seed start next to a warm start
    assert_close(warm.starts[0].x0, prior.x, rtol=1e-15)
    assert_close(warm.x, prior.x, rtol=1e-8)
    cheapest = min(s.n_model_calls for s in prior.starts if s.kind == "lhs")
    assert warm.n_model_calls <= cheapest
    ws = warm.diagnostics["warm_start"]
    assert ws["snapshot_id"] == "toy:day0" and ws["model_id"] == "toy"
    assert ws["asof"].startswith("2026-01-02T21:00:00")
    # a same-instant prior is allowed (asof equal is not look-ahead)
    calibrate(_problem(spec=seeded), scope="joint", warm_start=prior, n_starts=0)


def test_warm_start_on_merton_reproduces_the_prior_with_fewer_model_calls():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        prior = calibrate(merton_problem(), scope="joint", n_starts=1, seed=0)
        warm = calibrate(merton_problem(), scope="joint", warm_start=_FitLike(prior), n_starts=0)
    assert [s.kind for s in warm.starts] == ["warm"]
    assert_close(warm.x, prior.x, rtol=1e-8)
    assert_close(warm.x, M_TRUTH, rtol=1e-6)
    assert warm.n_model_calls <= prior.starts[0].n_model_calls


def test_look_ahead_prior_raises_naming_warm_start():
    prior = calibrate(_problem(asof=T1), scope="joint", n_starts=1)
    with pytest.raises(ValueError, match="warm_start"):
        calibrate(_problem(asof=T0), scope="joint", warm_start=prior, n_starts=0)
    no_asof = _problem(asof=None)
    with pytest.raises(ValueError, match="warm_start"):
        calibrate(no_asof, scope="joint", warm_start=prior, n_starts=0)


def test_model_mismatch_and_bare_mappings_raise_naming_warm_start():
    prior = calibrate(_problem(), scope="joint", n_starts=1)
    other_id = _problem(spec=_spec(model_id="toy2"))
    with pytest.raises(ValueError, match="warm_start"):
        calibrate(other_id, scope="joint", warm_start=prior, n_starts=0)
    other_names = _problem(spec=_spec(names=("a", "c")))
    with pytest.raises(ValueError, match="warm_start"):
        calibrate(other_names, scope="joint", warm_start=prior, n_starts=0)
    for bad in ({"a": 0.2, "b": -0.1}, prior.params, _FitLike({"a": 0.2}), np.array([0.2, -0.1])):
        with pytest.raises(ValueError, match="warm_start"):
            calibrate(_problem(), scope="joint", warm_start=bad, n_starts=0)


def test_slice_fits_warm_start_per_slice():
    pr = _problem()
    prior = calibrate(pr, n_starts=2, seed=3)
    assert isinstance(prior, SliceFits)
    warm = calibrate(_problem(asof=T1), warm_start=prior, n_starts=0)
    for j, r in enumerate(warm.results):
        assert [s.kind for s in r.starts] == ["warm"]
        assert_close(r.starts[0].x0, prior.results[j].x, rtol=1e-15)
        assert_close(r.x, prior.results[j].x, rtol=1e-8)
    with pytest.raises(ValueError, match="warm_start"):
        calibrate(_problem(asof=T1), scope="joint", warm_start=prior, n_starts=0)
    # a joint result warm-starts every slice of a per-slice sweep
    joint = calibrate(pr, scope="joint", n_starts=1)
    w2 = calibrate(_problem(asof=T1), warm_start=joint, n_starts=0)
    assert all([s.kind for s in r.starts] == ["warm"] for r in w2.results)


def test_from_record_prior_is_a_valid_warm_start():
    """A persisted fit (to_record -> json -> from_record) carries asof and parameters: a usable prior."""
    import json
    prior = calibrate(_problem(), scope="joint", n_starts=1)
    rebuilt = CalibrationResult.from_record(json.loads(json.dumps(prior.to_record())))
    warm = calibrate(_problem(asof=T1), scope="joint", warm_start=rebuilt, n_starts=0)
    assert_close(warm.x, prior.x, rtol=1e-8)
    assert math.isfinite(warm.cost)


def test_x0_accepts_extra_fixed_names_and_requires_every_free_name():
    """x0 is a mapping of the free parameters; fixed names are ignored (HestonParams.as_kwargs() works)."""
    d, iv = toy_quotes()
    pr = CalibrationProblem(quotes=quotes_from(d, iv), model=_spec(), fixed={"b": -0.1})
    res = calibrate(pr, scope="joint", x0={"a": 0.3, "b": 0.25}, n_starts=0)
    assert res.free == ("a",) and res.params["b"] == -0.1
    assert_close(res.x, [0.2], rtol=1e-8)
    with pytest.raises(ValueError, match="x0"):
        calibrate(CalibrationProblem(quotes=quotes_from(d, iv), model=_spec()), scope="joint", x0={"a": 0.3},
                  n_starts=0)
