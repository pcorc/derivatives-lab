"""The validation helpers must themselves be right before other tests lean on them."""
import numpy as np
import pytest

from dlab._util.compat import require_extra, trapezoid
from dlab.tests._helpers import (
    assert_close,
    assert_mc_within,
    bonferroni_z,
    independent_seeds,
    loglog_slope,
)


def test_trapezoid_matches_closed_form_on_both_numpy_majors():
    x = np.linspace(0.0, np.pi, 2001)
    assert_close(trapezoid(np.sin(x), x), 2.0, atol=1e-6)
    assert_close(trapezoid(np.ones(5), dx=0.5), 2.0, atol=1e-15)


def test_assert_close_rejects_nan_and_exact_equality_requests():
    with pytest.raises(AssertionError):
        assert_close([1.0, np.nan], [1.0, 1.0], atol=1e-9)
    with pytest.raises(ValueError):
        assert_close(1.0, 1.0)
    # the infographic's combined P&L is 58.00000000000001 in IEEE doubles
    assert_close(100.0 * (0.50 + 0.01 + 0.15 - 0.08), 58.0, rtol=1e-12)


def test_bonferroni_threshold_values():
    assert_close(bonferroni_z(1, 0.05), 1.959964, atol=1e-6)
    assert 3.8 < bonferroni_z(100, 0.01) < 4.0


def test_mc_band_slope_and_seeds():
    assert_mc_within(1.0 + 3e-3, 1e-3, 1.0, n_tests=100)
    with pytest.raises(AssertionError):
        assert_mc_within(1.0 + 6e-3, 1e-3, 1.0, n_tests=100)
    h = np.array([0.1, 0.05, 0.025, 0.0125])
    assert_close(loglog_slope(h, 3.0 * h**2), 2.0, atol=1e-12)
    a, b = independent_seeds(2)
    assert a.standard_normal() != b.standard_normal()
    assert independent_seeds(1)[0].standard_normal() == independent_seeds(1)[0].standard_normal()


def test_require_extra_names_the_extra():
    with pytest.raises(ImportError, match=r"pip install"):
        require_extra("dlab_nonexistent_optional_module_xyz")
