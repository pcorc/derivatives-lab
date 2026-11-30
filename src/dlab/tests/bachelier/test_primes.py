"""BL-G2 ... BL-G4: the 1900 prime system (contract §3.2; spec §3.7; ERRATA BA-01, BA-11).

h(m) = E[(X - m)+] against the oracle (erfcx form, and the cancellation-free quadrature in the deep tail); the
inversion h -> m -> h with the bracket expansion of BA-11 and the exact m = 0 short-circuit at h = a; the
derivatives dh/dm = -Phi(-m/sigma_T) and d2h/dm2 = density by finite differences of the library value; the
corrected series (BA-01) and the approximate law (BA-11). Goldens from ``_p8_oracle.bachelier`` and in-test scipy.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G2, BL-G3, BL-G4; SPEC_bachelier_1900 §3.7, §6.3, §9.5;
catalog BA.C07; ERRATA BA-01, BA-11, BA-12.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.special import ndtr

from dlab.bachelier.primes import PrimeQuote, atm_quantities, prime, prime_series, prime_value
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

SQ2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------------------------- prime_value
@pytest.mark.parametrize("sigma_n, T", [(1.0, 1.0), (20.0, 0.5), (5.0 * SQ2PI, 30.0)])
def test_prime_value_matches_the_oracle_in_the_body(sigma_n, T):
    sT = sigma_n * math.sqrt(T)
    m = np.linspace(-8.0, 8.0, 161) * sT
    assert_close(prime_value(m, sigma_n, T), O.h_of_m(m, sT), rtol=1e-12, atol=1e-15 * sT)
    for mm in (-2.0 * sT, -0.3 * sT, 0.0, 0.7 * sT, 3.0 * sT):
        assert_close(prime_value(mm, sigma_n, T), O.h_of_m_quad(mm, sT), rtol=1e-12, atol=1e-14 * sT)


def test_prime_value_keeps_relative_accuracy_in_the_otm_tail():
    """d = -m/sigma_T in [-37, -8]: rel 2.5e-12 against the phi-factored quadrature (BA-12)."""
    for d in (-8.0, -12.0, -20.0, -30.0, -37.0):
        assert_close(prime_value(-d, 1.0, 1.0), O.price_quad(0.0, -d, 1.0, 1.0), rtol=2.5e-12)


def test_prime_value_degenerate_and_r1_shapes():
    assert_close(prime_value(np.array([-2.0, 0.0, 3.0]), 0.0, 1.0), [2.0, 0.0, 0.0], atol=1e-300)
    v = prime_value(0.5, 1.0, 1.0)
    assert type(v) is float
    one = prime_value(np.array([0.5]), 1.0, 1.0)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    grid = prime_value(np.array([[0.0], [1.0]]), np.array([1.0, 2.0, 3.0]), 1.0)
    assert grid.shape == (2, 3)
    assert_close(grid[1, 2], O.h_of_m(1.0, 3.0), rtol=1e-13)
    nan = prime_value(np.array([0.1, np.nan]), 1.0, 1.0)
    assert np.isnan(nan[1]) and np.isfinite(nan[0])


# --------------------------------------------------------------------------------------------- inversion
H_OVER_A = (1e-6, 0.01, 0.2, 0.5, 0.9, 1.1, 2.0, 5.0, 40.0, 1e3)


@pytest.mark.replication
@pytest.mark.parametrize("sigma_n, T", [(1.0, 1.0), (5.0 * SQ2PI, 30.0), (0.02, 0.25)])
def test_prime_inversion_round_trip_and_oracle(sigma_n, T):
    """BL-G2: h -> m -> h at 1e-12 sigma_T; m equals the oracle's Brent root at 1e-12 sigma_T."""
    sT = sigma_n * math.sqrt(T)
    a = sT / SQ2PI
    for ratio in H_OVER_A:
        h = ratio * a
        q = prime(h, sigma_n, T)
        assert_close(prime_value(q.m, sigma_n, T), h, atol=1e-12 * sT, label=f"h/a {ratio}")
        assert_close(q.m, O.solve_prime(h, sT), atol=1e-12 * sT, rtol=1e-14, label=f"m at h/a {ratio}")


def test_h_equal_a_gives_m_exactly_zero():
    for s, T in ((1.0, 1.0), (5.0 * SQ2PI, 30.0), (0.3, 7.0)):
        a = atm_quantities(s, T).a
        q = prime(a, s, T)
        assert_close(q.m, 0.0, atol=1e-300)
        assert_close(q.p_exercise, 0.5, rtol=1e-15)


def test_bracket_expands_where_the_paper_law_seed_overshoots():
    """BA-11: at 30 / 45 days with h = 10 the seed a^2/h - h is 65 / 102.5 against the exact 47.27 / 67.76."""
    s = 5.0 * SQ2PI
    for t, m_exact in ((30.0, 47.26601732216813), (45.0, 67.76422371239701)):
        q = prime(10.0, s, t)
        a = 5.0 * math.sqrt(t)
        assert a * a / 10.0 - 10.0 - q.m > 15.0                  # the seed is far off
        assert_close(q.m, O.solve_prime(10.0, s * math.sqrt(t)), atol=1e-10)
        assert_close(q.m, m_exact, atol=1e-6)


def test_prime_derivatives_by_finite_differences():
    """dh/dm = -Phi(-m/sigma_T) (= -P_exercise) and d2h/dm2 = phi(m/sigma_T)/sigma_T (spec §3.7)."""
    s, T = 2.0, 0.5
    sT = s * math.sqrt(T)
    for m in (-1.5 * sT, -0.2 * sT, 0.0, 0.4 * sT, 2.5 * sT):
        e = 1e-4 * sT
        up, mid, dn = (prime_value(m + k * e, s, T) for k in (1.0, 0.0, -1.0))
        assert_close((up - dn) / (2 * e), -ndtr(-m / sT), rtol=1e-7, atol=1e-10)
        assert_close((up - 2 * mid + dn) / (e * e), math.exp(-0.5 * (m / sT) ** 2) / (SQ2PI * sT), rtol=1e-5)
        q = prime(float(mid), s, T)
        assert_close(q.p_exercise, ndtr(-m / sT), rtol=1e-9, atol=1e-12)


def test_prime_quote_fields_payoff_and_labels():
    s, T = 5.0 * SQ2PI, 30.0
    q = prime(25.0, s, T)
    sT = s * math.sqrt(T)
    assert isinstance(q, PrimeQuote)
    assert_close(q.spread, q.m + 25.0, rtol=1e-15)
    assert_close(q.p_profit, ndtr(-(q.m + 25.0) / sT), rtol=1e-14)
    assert_close([q.sigma_T, q.a], [sT, sT / SQ2PI], rtol=1e-15)
    x = np.array([-100.0, q.m, q.m + 10.0, 200.0])
    assert_close(q.payoff(x), np.maximum(x - q.m, 0.0) - 25.0, rtol=1e-15, atol=1e-13)
    assert type(q.payoff(0.0)) is float and q.payoff(np.array([1.0])).shape == (1,)
    assert q.measure == "Q-model:bachelier"
    assert {"h", "m", "spread", "p_exercise", "p_profit", "sigma_T", "a"} <= set(q.units)
    assert q == prime(25.0, s, T)                       # value type (eq=True)
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.m = 0.0


# --------------------------------------------------------------------------------------------- series (BA-01)
@pytest.mark.replication
def test_corrected_series_errors_reproduce_ba01():
    """BL-G3 at sigma_T 1: exact h(0.1) 0.350935331205; errors spec-form 1.996e-3, 3-term 1.661e-6, 4-term
    -1.661e-9; m 0.3: 1.809e-2, 1.334e-4, -1.202e-6 (listed errors rtol 1e-3)."""
    g = O.recompute("BL-G3")
    for m, row in g.items():
        exact = prime_value(m, 1.0, 1.0)
        assert_close(exact, row["exact"], rtol=1e-13)
        assert_close(prime_series(m, 1.0, terms=3) - exact, row["err3"], rtol=1e-3)
        assert_close(prime_series(m, 1.0) - exact, row["err4"], rtol=1e-3)
        assert_close(O.prime_series_spec(m, 1.0) - exact, row["spec_err"], rtol=1e-3)   # the spec form is off
    assert_close(prime_value(0.1, 1.0, 1.0), 0.350935331205, rtol=1e-11)
    assert_close([g[0.1]["spec_err"], g[0.1]["err3"], g[0.1]["err4"]], [1.996e-3, 1.661e-6, -1.661e-9], rtol=1e-3)


def test_series_four_term_error_bound_near_zero_and_oracle_agreement():
    for sT in (1.0, 68.64684246478267, 0.05):
        m = np.linspace(-0.1, 0.1, 41) * sT
        err = np.abs(prime_series(m, sT) - prime_value(m, sT, 1.0))
        assert float(err.max()) < 2e-9 * sT
        for terms in (2, 3, 4):
            assert_close(prime_series(m, sT, terms=terms), O.prime_series(m, sT, terms=terms), rtol=1e-14)
    assert type(prime_series(0.1, 1.0)) is float


# --------------------------------------------------------------------------------------------- law (BA-11)
@pytest.mark.replication
def test_approximate_law_h_times_spread_over_a_squared():
    """BL-G4: h (m + h)/a^2 = 0.9943, 0.9500, 0.8146, 0.5671 at m/sigma_T .1, .3, .6, 1.0 ("approximately"),
    even in m (h(-m) = h(m) + m)."""
    a = 1.0 / SQ2PI
    printed = {0.1: 0.9943, 0.3: 0.9500, 0.6: 0.8146, 1.0: 0.5671}
    for m, ratio in O.recompute("BL-G4").items():
        for sgn in (1.0, -1.0):
            h = prime_value(sgn * m, 1.0, 1.0)
            assert_close(h * (sgn * m + h) / (a * a), ratio, rtol=1e-12)
        assert_close(ratio, printed[m], rtol=1e-4)
