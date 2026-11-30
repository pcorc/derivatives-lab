"""BL-G5: calls of more of order n (contract §3.2; spec §3.13; ERRATA BA-02, BA-20).

Roots against the oracle Brent root and the corrected digits (n = 2: u* 0.27602980, r/a 0.69190411, P 0.391263,
positive expectation / sigma_T 0.552060; n = 3: 0.43632656, 1.09370850, 0.331300, 0.654490); the spec's
u = 0.43670 leaves a residual 6.21e-4 (BA-02); E[payoff] = 0 by in-test quadrature; sigma_T scaling.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G5; SPEC_bachelier_1900 §3.13, §6.3, §9.5; catalog BA.C08;
ERRATA BA-02, BA-20.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate
from scipy.special import ndtr

from dlab.bachelier.primes import CallOfMoreResult, call_of_more
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

SQ2PI = math.sqrt(2.0 * math.pi)


@pytest.mark.replication
def test_roots_match_the_oracle_and_the_corrected_digits():
    """Exact replication of the corrected roots (u* 1e-8 against the printed digits, 1e-12 against the oracle)."""
    printed = {2: (0.27602980, 0.69190411, 0.391263, 0.552060), 3: (0.43632656, 1.09370850, 0.331300, 0.654490)}
    for n, (u, ra, p, pe) in printed.items():
        r = call_of_more(n, 1.0, 1.0)
        o = O.call_of_more(n)
        assert_close(r.u_star, o["u_star"], atol=1e-12)
        assert_close([r.r_over_a, r.p_success, r.positive_expectation / r.sigma_T],
                     [o["r_over_a"], o["p_success"], o["posexp_over_sigma_T"]], rtol=1e-12)
        assert_close(r.u_star, u, atol=1e-8)
        assert_close([r.r_over_a, r.p_success, r.positive_expectation], [ra, p, pe], atol=1e-6)


def test_the_spec_root_for_n3_is_off_by_ba02():
    r = call_of_more(3, 1.0, 1.0)
    assert abs(r.u_star - 0.43670) > 3e-4
    assert_close(O.call_of_more_residual(0.43670, 3), 6.21e-4, rtol=1e-3)
    assert_close(O.call_of_more_residual(r.u_star, 3), 0.0, atol=1e-14)


@pytest.mark.parametrize("n", [2, 3, 5, 10])
def test_payoff_has_zero_expectation_by_quadrature(n):
    s, T = 20.0, 0.5
    sT = s * math.sqrt(T)
    r = call_of_more(n, s, T)
    dens = lambda x: math.exp(-0.5 * (x / sT) ** 2) / (SQ2PI * sT)  # noqa: E731
    f = lambda x: float(r.payoff(x)) * dens(x)  # noqa: E731
    left = integrate.quad(f, -40 * sT, r.r, epsabs=1e-15, epsrel=1e-13, limit=400, points=[0.0])[0]
    right = integrate.quad(f, r.r, 40 * sT, epsabs=1e-15, epsrel=1e-13, limit=400)[0]
    assert_close(left + right, 0.0, atol=1e-12 * sT)
    assert_close(r.r, r.u_star * sT, rtol=1e-15)
    assert_close(r.p_success, ndtr(-r.u_star), rtol=1e-15)
    assert_close(r.positive_expectation, n * r.r / (n - 1), rtol=1e-15)


def test_root_scales_with_sigma_T_and_increases_with_n():
    base = call_of_more(4, 1.0, 1.0)
    scaled = call_of_more(4, 7.0, 3.0)
    assert_close(scaled.u_star, base.u_star, rtol=1e-13)
    assert_close(scaled.r, base.r * 7.0 * math.sqrt(3.0), rtol=1e-13)
    us = [call_of_more(n, 1.0, 1.0).u_star for n in range(2, 12)]
    assert np.all(np.diff(us) > 0)


def test_result_record_and_payoff_shapes():
    r = call_of_more(2, 1.0, 1.0)
    assert isinstance(r, CallOfMoreResult) and type(r.n) is int and r.measure == "Q-model:bachelier"
    assert {"u_star", "r", "r_over_a", "p_success", "positive_expectation", "sigma_T", "n"} <= set(r.units)
    x = np.array([-1.0, r.r, 2.0])
    assert_close(r.payoff(x), (x - r.r) + np.maximum(x - r.r, 0.0), rtol=1e-15, atol=1e-16)
    assert type(r.payoff(0.3)) is float and r.payoff(np.array([0.3])).shape == (1,)
