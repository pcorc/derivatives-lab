"""Tests for dlab._util.validate (shared input policy and bump-step helpers, plan Phase 1)."""
import math

import numpy as np
import pytest

from dlab._util.validate import central_bump, check_lognormal_inputs, check_right, check_style
from dlab.tests._helpers import assert_close


@pytest.mark.parametrize("kw", [dict(S=-1.0), dict(K=0.0), dict(K=-3.0), dict(T=-1e-9),
                                dict(sigma=-0.1), dict(K=np.array([100.0, 0.0]))])
def test_out_of_domain_inputs_raise(kw):
    with pytest.raises(ValueError):
        check_lognormal_inputs(**kw)


def test_domain_edges_and_nan_are_accepted():
    check_lognormal_inputs(S=0.0, K=np.array([1e-12, 5.0]), T=0.0, sigma=0.0)
    check_lognormal_inputs(S=np.nan, K=np.nan, T=np.nan, sigma=np.nan)  # NaN propagates, not rejected
    check_lognormal_inputs()  # nothing supplied, nothing checked


def test_right_and_style_validation():
    assert check_right("put") == "put" and check_style("american") == "american"
    with pytest.raises(ValueError):
        check_right("Call")
    with pytest.raises(ValueError):
        check_style("bermudan")


def test_central_bump_unclipped_and_clipped_width():
    up, dn, w = central_bump(0.2, 1e-3)
    assert_close([up, dn, w], [0.201, 0.199, 2e-3], atol=1e-15, label="unclipped")
    up, dn, w = central_bump(5e-5, 1e-4, lower=0.0)
    assert_close([up, dn, w], [1.5e-4, 0.0, 1.5e-4], atol=1e-18, label="clipped lower leg")
    up, dn, w = central_bump(0.999, 1e-2, upper=0.999)
    assert_close([up, dn, w], [0.999, 0.989, 0.01], atol=1e-15, label="clipped upper leg")


def test_central_bump_collapse_and_bad_step_raise():
    with pytest.raises(ValueError):
        central_bump(0.0, 1e-3, lower=0.0, upper=0.0)
    with pytest.raises(ValueError):
        central_bump(1.0, 0.0)


@pytest.mark.parametrize("x", [math.nan, math.inf, -math.inf])
def test_central_bump_non_finite_point_propagates_nan(x):
    """A NaN/inf input must give NaN Greeks, not an exception (review finding, Phase 1)."""
    assert all(math.isnan(v) for v in central_bump(x, 1e-4, lower=0.0))
