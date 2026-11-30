"""Heston bounds against the HE2 parameter domain and the from_joint success rule (review round R2-CAL-3,
R2-CAL-4; contract FT1, FT2, CH11; AGENTS "no silent failure").

R2-CAL-3: bounds that reach outside the Heston domain (κ, θ, v0 > 0; ξ ≥ 0; −1 < ρ < 1) are refused when
the model / fit is built, with a ValueError naming bounds, instead of failing inside price_slice after
every multistart has run.
R2-CAL-4: ``from_joint`` must be a *successful* joint fit (its own error message); a not-converged fit
lists "not_converged" in its warnings."""
from __future__ import annotations

import dataclasses
import warnings

import pytest

from dlab.calibration.heston import HESTON_BOUNDS, fit_heston, heston_model
from dlab.calibration.least_squares import CalibrationProblem, IdentifiabilityWarning, ModelSpec, calibrate
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, toy_iv, toy_quotes
from dlab.tests.calibration.test_harness_merton import quotes_from
from dlab.tests.calibration.test_heston_fit_joint import TRUTH, fit_quiet, heston_quotes, start_from

BAD_BOUNDS = [
    {"rho": (-1.0, 0.5)},
    {"rho": (-0.5, 1.0)},
    {"kappa": (0.0, 20.0)},
    {"theta": (0.0, 1.0)},
    {"v0": (0.0, 1.0)},
    {"xi": (-0.1, 3.0)},
]


@pytest.mark.parametrize("override", BAD_BOUNDS, ids=lambda b: next(iter(b)))
def test_heston_model_refuses_bounds_outside_the_domain(override):
    b = dict(HESTON_BOUNDS, **override)
    with pytest.raises(ValueError, match="bounds"):
        heston_model(bounds=b)


@pytest.mark.parametrize("override", BAD_BOUNDS, ids=lambda b: next(iter(b)))
def test_fit_heston_refuses_bounds_outside_the_domain_before_fitting(override, monkeypatch):
    from dlab.calibration import heston as mod

    def no_fit(*a, **k):                                          # the refusal comes before any fit
        raise AssertionError("calibrate must not be reached")

    monkeypatch.setattr(mod, "calibrate", no_fit)
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    with pytest.raises(ValueError, match="bounds"):
        fit_heston(q, bounds=override, x0=start_from(TRUTH), n_starts=0)


def test_heston_domain_edges_inside_are_accepted():
    heston_model(bounds=dict(HESTON_BOUNDS, xi=(0.0, 3.0), rho=(-0.9999, 0.9999)))


def test_from_joint_not_converged_is_refused():
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    joint = fit_quiet(q, x0=start_from(TRUTH), n_starts=0)
    assert joint.result.success
    bad_res = dataclasses.replace(joint.result, success=False, status="not_converged")
    bad = dataclasses.replace(joint, result=bad_res)
    with pytest.raises(ValueError, match="from_joint"):
        fit_heston(q, scope="per_slice", from_joint=bad, x0={"xi": 0.6, "rho": -0.7, "v0": 0.03}, n_starts=0)


def test_not_converged_result_lists_the_warning():
    d, iv = toy_quotes()
    q = quotes_from(d, iv)
    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, iv_slice=toy_iv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)   # one step from x0: SEs are not the point
        res = calibrate(CalibrationProblem(quotes=q, model=spec), scope="joint", x0={"a": 0.35, "b": 0.2},
                        n_starts=0, max_nfev=1)
    assert res.status == "not_converged" and not res.success
    assert "not_converged" in res.warnings
    ok = calibrate(CalibrationProblem(quotes=q, model=spec), scope="joint", x0={"a": 0.35, "b": 0.2}, n_starts=0)
    assert ok.success and "not_converged" not in ok.warnings
