"""CH6 / CH7 scope (contract §3.2 "CH6 / CH7 scope" row; plan §7: per-slice is the harness default).

Toy closed-form models only (``_oracle_b2``): the smile σ(k) = a + b·k and a deliberately collinear
variant a + (b + c)·k that is weakly identified on every slice."""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from dlab.calibration.least_squares import (CalibrationProblem, CalibrationResult, IdentifiabilityWarning,
                                            ModelSpec, QuoteSet, SliceFits, calibrate, identifiability)
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, toy_iv, toy_quotes
from dlab.tests.calibration.test_harness_merton import quotes_from

TAUS = (0.25, 0.5, 1.0)


def _problem(model=None, quotes=None):
    d, iv = toy_quotes()
    q = quotes_from(d, iv, asof="2026-01-02T21:00:00Z") if quotes is None else quotes
    m = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, iv_slice=toy_iv) if model is None \
        else model
    return CalibrationProblem(quotes=q, model=m)


def _iv_bc(params, *, tau, K, F, DF, S):
    return params["a"] + (params["b"] + params["c"]) * np.log(np.asarray(K, float) / F)


COLLINEAR = ModelSpec(model_id="toy3", param_names=("a", "b", "c"),
                      bounds={"a": (0.1, 0.4), "b": (-0.25, 0.25), "c": (-0.25, 0.25)}, iv_slice=_iv_bc)


def test_default_scope_is_per_slice_and_returns_slice_fits():
    assert inspect.signature(calibrate).parameters["scope"].default == "per_slice"
    fits = calibrate(_problem(), n_starts=2, seed=5)
    assert isinstance(fits, SliceFits)
    assert len(fits.results) == 3 and all(isinstance(r, CalibrationResult) for r in fits.results)
    assert_close(fits.taus, TAUS, rtol=1e-15)
    assert fits.param_names == ("a", "b") and fits.model_id == "toy"
    assert fits.params_table.shape == (3, 2)
    assert_close(fits.params_table, np.tile([0.2, -0.1], (3, 1)), rtol=1e-8)
    assert list(fits.status) == ["converged"] * 3
    for j, r in enumerate(fits.results):
        assert r.scope == "per_slice"
        assert_close(r.slice_taus, [TAUS[j]], rtol=1e-15)
        assert r.tau.size == 13
        assert_close(r.weight.sum(), 1.0, rtol=1e-13)        # per-slice weights renormalized in the slice
        assert r.model is fits.model
    assert fits.measures["params_table"] == ("Q-model:toy",)
    with pytest.raises(ValueError, match="scope"):
        calibrate(_problem(), scope="global")


def test_per_slice_child_seeds_are_spawned_from_the_parent_seed():
    """Child generators make_rng(seed).spawn(n_slices) (R3), recorded; slice j's LHS starts equal the
    oracle CH4 draws on the j-th spawned generator."""
    fits = calibrate(_problem(), n_starts=3, seed=17)
    assert fits.diagnostics["seed"] == 17 and fits.diagnostics["seed_drawn"] is False
    children = np.random.default_rng(17).spawn(3)
    lb = np.array([TOY_BOUNDS["a"][0], TOY_BOUNDS["b"][0]])
    ub = np.array([TOY_BOUNDS["a"][1], TOY_BOUNDS["b"][1]])
    for j, r in enumerate(fits.results):
        want = oc.nudge_inside(oc.lhs_points(3, lb, ub, seed=children[j]), lb, ub)
        assert_close(np.array([s.x0 for s in r.starts]), want, atol=1e-15, rtol=1e-15)
        assert r.seed_info["seed"] == "generator"
        assert r.seed_info["parent_seed"] == 17 and r.seed_info["child_index"] == j


def test_insufficient_quotes_slice_gets_status_and_nan():
    """A slice with fewer usable quotes than free parameters: status "insufficient_quotes", NaN parameters,
    the other slices fitted; a joint problem with n <= p raises naming quotes."""
    d, iv = toy_quotes()
    keep = np.ones(d.n, bool)
    keep[np.flatnonzero(d.tau == 0.5)[1:]] = False          # one quote left at tau .5 (< 2 free)
    ds = d.select(keep)
    q = quotes_from(ds, iv[keep])
    fits = calibrate(_problem(quotes=q), n_starts=1)
    assert list(fits.status) == ["converged", "insufficient_quotes", "converged"]
    bad = fits.results[1]
    assert bad.status == "insufficient_quotes" and not bad.success
    assert all(math.isnan(v) for v in bad.params.values())
    assert np.all(np.isnan(fits.params_table[1]))
    assert "insufficient_quotes" in bad.warnings and bad.se_kind == "none"
    assert bad.n_model_calls == 0 and bad.starts == ()
    assert any(w.startswith("tau=0.5: ") and w.endswith("insufficient_quotes") for w in fits.warnings)
    assert fits.diagnostics["status_counts"] == {"converged": 2, "insufficient_quotes": 1}
    assert_close(fits.params_table[[0, 2]], np.tile([0.2, -0.1], (2, 1)), rtol=1e-8)
    with pytest.raises(ValueError, match="quotes"):
        calibrate(_problem(quotes=q.select([1])), scope="joint")
    two = quotes_from(d.select(np.isin(np.arange(d.n), [0, 1])), iv[:2])
    with pytest.raises(ValueError, match="quotes"):
        calibrate(_problem(quotes=two), scope="joint")


def test_identifiability_warning_once_per_weakly_identified_result():
    d, iv = toy_quotes()
    q = quotes_from(d, iv)
    pr = _problem(model=COLLINEAR, quotes=q)
    with pytest.warns(IdentifiabilityWarning) as rec:
        fits = calibrate(pr, x0={"a": 0.25, "b": 0.05, "c": -0.1}, n_starts=0)
    ident = [w for w in rec if issubclass(w.category, IdentifiabilityWarning)]
    assert len(ident) == 3                                    # one per slice
    assert all(not r.identified for r in fits.results)
    assert sum(w.endswith("weakly_identified") for w in fits.warnings) == 3
    with pytest.warns(IdentifiabilityWarning) as rec2:
        joint = calibrate(pr, scope="joint", x0={"a": 0.25, "b": 0.05, "c": -0.1}, n_starts=0)
    assert len([w for w in rec2 if issubclass(w.category, IdentifiabilityWarning)]) == 1
    assert not joint.identified and joint.scope == "joint"
    # an identified fit warns nothing
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error", IdentifiabilityWarning)
        calibrate(_problem(quotes=q), n_starts=1)


def test_joint_and_per_slice_agree_on_a_slice_invariant_model():
    pr = _problem()
    joint = calibrate(pr, scope="joint", n_starts=1)
    fits = calibrate(pr, n_starts=1)
    for r in fits.results:
        assert_close(r.x, joint.x, rtol=1e-8)
    assert joint.slice_taus.size == 3 and joint.tau.size == 39
    # SliceFits.model_smile / forward dispatch to the child of each tau
    K = np.array([90.0, 100.0, 110.0])
    for t in TAUS:
        assert_close(fits.model_smile(K, t), joint.model_smile(K, t), rtol=1e-8)
        assert_close(fits.forward(t), joint.forward(t), rtol=1e-15)
    with pytest.raises(ValueError, match="tau"):
        fits.forward(0.3)


def test_identifiability_on_a_selected_slice():
    """A single slice is the problem built on quotes.select([i]) (no scope keyword)."""
    pr = _problem()
    one = CalibrationProblem(quotes=pr.quotes.select([1]), model=pr.model)
    rep = identifiability(one, {"a": 0.2, "b": -0.1})
    assert rep.jacobian.shape == (13, 2)
    k = np.log(one.quotes.K / one.quotes.F)
    A = np.sqrt(np.asarray(one.quotes.weight))[:, None] * np.column_stack([np.ones_like(k), k])
    assert_close(rep.jacobian, A, rtol=1e-8, atol=1e-12)
    assert_close(rep.cond_n, oc.cond_n(A), rtol=1e-8)
