"""Discrete-monitoring chi floor ``discrete_monitoring_ratio`` [X] (contract §10.1, VC-G6; ERRATA VS-24).

E sqrt(sum r^2 / T) / sigma for N iid N(0, sigma^2 T / N) returns = sqrt(2/N) Gamma((N+1)/2) / Gamma(N/2).
Goldens: the ``_p7_oracle.varswap`` gammaln form (rtol 1e-12), scipy's chi distribution mean (an independent
implementation: E chi_N / sqrt(N)), the large-N expansion 1 - 1/(4N), and Brockhaus-Long with
Var(sigma_R^2) = 2 sigma^4 / N (VC-G6, oracle ``bl_discrete_floor``).

Sources: Phase 7 interface contract §10.1, §10.2 VC-G6, §0.5 (R1 scope); ERRATA VS-24, VS-08.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import varswap as O
from dlab.varswaps import convexity as C


@pytest.mark.replication
@pytest.mark.parametrize("n", [21, 63, 252])
def test_vc_g6_ratio_matches_the_oracle_and_the_chi_mean(n):
    """Exact: the chi floor at N = 21 / 63 / 252 (0.98817..., 0.99604..., 0.99901...)."""
    got = C.discrete_monitoring_ratio(n)
    assert_close(got, O.discrete_monitoring_ratio(n), rtol=1e-12)
    assert_close(got, stats.chi.mean(n) / math.sqrt(n), rtol=1e-12)


@pytest.mark.parametrize("n", [21, 63, 252])
def test_vc_g6_brockhaus_long_with_the_discrete_variance(n):
    sigma = 0.2
    var_pts2 = (sigma * 1e2) ** 4 * 2.0 / n              # 2 sigma^4 / N in var pts^2
    r = C.brockhaus_long(sigma * 1e2, var_pts2)
    assert_close(r.k_vol, O.bl_discrete_floor(sigma, n), rtol=1e-9)


def test_small_n_closed_forms():
    assert_close(C.discrete_monitoring_ratio(1), math.sqrt(2.0 / math.pi), rtol=1e-14)
    assert_close(C.discrete_monitoring_ratio(2), math.sqrt(math.pi) / 2.0, rtol=1e-14)


def test_large_n_expansion_and_monotonicity():
    """1 - 1/(4N) + 1/(32N^2) + 5/(128N^3) + O(N^-4): the residual after three terms is below 1/N^4."""
    n = np.array([10, 100, 1000, 10_000, 100_000, 10**7])
    r = C.discrete_monitoring_ratio(n)
    assert np.all(np.diff(r) > 0.0) and np.all(r < 1.0)
    nf = n.astype(float)
    approx = 1.0 - 1.0 / (4.0 * nf) + 1.0 / (32.0 * nf**2) + 5.0 / (128.0 * nf**3)
    assert np.all(np.abs(r - approx) <= 1.0 / nf**4 + 4e-16), r - approx


def test_large_n_is_accurate_near_the_gammaln_switch():
    """Both branches (gammaln below N = 64, the asymptotic series above) agree with scipy's chi mean."""
    for n in (40, 63, 64, 65, 200):
        assert_close(C.discrete_monitoring_ratio(n), stats.chi.mean(n) / math.sqrt(n), rtol=2e-13)


def test_r1_shapes_and_integer_valued_floats():
    assert isinstance(C.discrete_monitoring_ratio(21), float)
    assert isinstance(C.discrete_monitoring_ratio(np.int64(21)), float)
    assert isinstance(C.discrete_monitoring_ratio(21.0), float)
    one = C.discrete_monitoring_ratio([21])
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    two = C.discrete_monitoring_ratio(np.array([[21, 63], [252, 1]]))
    assert two.shape == (2, 2)
    assert_close(two[0, 1], O.discrete_monitoring_ratio(63), rtol=1e-12)


def test_nan_propagates():
    out = C.discrete_monitoring_ratio(np.array([21.0, np.nan]))
    assert np.isnan(out[1]) and math.isfinite(out[0])


@pytest.mark.parametrize("bad", [0, -3, 2.5, math.inf, -math.inf, True, None, "21", [1, 0]])
def test_input_policy(bad):
    with pytest.raises(ValueError, match="n_obs"):
        C.discrete_monitoring_ratio(bad)
