"""BL-G6, BL-G7: first-passage machinery (contract §3.2; spec §3.8; ERRATA BA-04, BA-22, BA-25).

Touch probability, Levy density / cdf, mode, median, infinite mean, relative median and the truncated mean against
``_p8_oracle.bachelier`` closed forms and quadrature (the oracle's relative median is a Brent root; the library's
is the exact log-space inversion), plus reflection, limits, derivative and R1 checks.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G6, BL-G7; SPEC_bachelier_1900 §3.8, §6.4, §9.3; catalog
BA.C09; ERRATA BA-04, BA-22, BA-25.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate
from scipy.special import ndtr, ndtri

from dlab.bachelier import first_passage as FP
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

SQ2PI = math.sqrt(2.0 * math.pi)
A = 1.0 / SQ2PI                      # a at sigma_n = T = 1


@pytest.mark.replication
def test_touch_mode_median_relative_median_reproduce_bl_g6():
    """c = a: P_touch 0.6899357346, mode/T 1/(6 pi), T_rel/T 0.1784485; c = 2a: 0.4249374837, 2/(3 pi), 0.4095270;
    median coefficient 2.1981093383; median / mode 6.594328 (closed forms 1e-12; T_rel 1e-7 vs the printed digits,
    1e-12 vs the oracle Brent root)."""
    g = O.recompute("BL-G6")
    printed = {"a": (0.6899357346, 1.0 / (6 * math.pi), 0.1784485),
               "2a": (0.4249374837, 2.0 / (3 * math.pi), 0.4095270)}
    for name, c in (("a", A), ("2a", 2 * A)):
        o = g[name]
        assert_close(FP.touch_prob(c, 1.0, 1.0), o["p_touch"], rtol=1e-12)
        assert_close(FP.fp_mode(c, 1.0), o["mode_over_T"], rtol=1e-12)
        assert_close(FP.fp_median(c, 1.0), o["median"], rtol=1e-12)
        assert_close(FP.fp_median(c, 1.0) / FP.fp_mode(c, 1.0), 6.594328, rtol=1e-6)
        assert_close(FP.relative_median(c, 1.0, 1.0), o["t_rel_over_T"], rtol=1e-12)
        p_touch, mode, t_rel = printed[name]
        assert_close(FP.touch_prob(c, 1.0, 1.0), p_touch, atol=1e-10)
        assert_close(FP.fp_mode(c, 1.0), mode, rtol=1e-12)
        assert_close(FP.relative_median(c, 1.0, 1.0), t_rel, atol=1e-7)
    assert_close(FP.fp_median(1.0, 1.0), g["median_coefficient"], rtol=1e-12)
    assert_close(FP.fp_median(1.0, 1.0), 2.1981093383, rtol=1e-10)


def test_density_integrates_to_the_touch_probability():
    """int_0^T f = P_touch (1e-10) by in-test quadrature of the library density."""
    for c, s, T in ((A, 1.0, 1.0), (2 * A, 1.0, 1.0), (-3.0, 2.0, 5.0), (0.05, 0.3, 0.1)):
        q = integrate.quad(lambda t: FP.fp_density(t, c, s), 0.0, T, epsabs=1e-15, epsrel=1e-12, limit=400,
                           points=[min(T / 2, c * c / (3 * s * s))])[0]
        assert_close(q, FP.touch_prob(c, s, T), atol=1e-10)
        assert_close(FP.fp_density(np.linspace(0.01, T, 9), c, s), O.fp_density(np.linspace(0.01, T, 9), c, s),
                     rtol=1e-13, atol=1e-300)


def test_cdf_is_the_touch_probability_and_its_derivative_is_the_density():
    c, s = 0.8, 1.3
    tau = np.array([0.05, 0.3, 1.0, 4.0])
    assert_close(FP.fp_cdf(tau, c, s), FP.touch_prob(c, s, tau), rtol=1e-15)
    assert_close(FP.fp_cdf(tau, c, s), O.fp_cdf(tau, c, s), rtol=1e-13)
    e = 1e-5 * tau
    fd = (FP.fp_cdf(tau + e, c, s) - FP.fp_cdf(tau - e, c, s)) / (2 * e)
    assert_close(fd, FP.fp_density(tau, c, s), rtol=1e-7)
    assert_close(FP.fp_cdf(np.array([-1.0, 0.0]), c, s), [0.0, 0.0], atol=1e-300)
    assert_close(FP.fp_density(np.array([-1.0, 0.0]), c, s), [0.0, 0.0], atol=1e-300)


def test_reflection_zero_barrier_and_degenerate_limits():
    for f in (FP.touch_prob, FP.no_touch_mass, FP.truncated_mean, FP.relative_median):
        assert_close(f(-0.7, 1.1, 2.0), f(0.7, 1.1, 2.0), rtol=1e-15)
    assert_close([FP.fp_mode(-0.7, 1.1), FP.fp_median(-0.7, 1.1)], [FP.fp_mode(0.7, 1.1), FP.fp_median(0.7, 1.1)],
                 rtol=1e-15)
    assert_close(FP.touch_prob(0.0, 1.0, 1.0), 1.0, rtol=1e-15)
    assert_close(FP.touch_prob(0.0, 0.0, 1.0), 1.0, rtol=1e-15)
    assert_close(FP.no_touch_mass(0.0, 1.0, 1.0), 0.0, atol=1e-300)
    assert_close(FP.touch_prob(np.array([0.5, 0.0]), 0.0, 1.0), [0.0, 1.0], atol=1e-300)
    assert_close(FP.fp_cdf(np.array([0.0, 2.0]), 0.0, 1.0), [1.0, 1.0], rtol=1e-15)
    assert_close([FP.fp_mode(0.0, 1.0), FP.fp_median(0.0, 1.0), FP.relative_median(0.0, 1.0, 1.0),
                  FP.truncated_mean(0.0, 1.0, 1.0)], 0.0, atol=1e-300)
    assert np.isinf(FP.fp_mode(1.0, 0.0)) and np.isinf(FP.fp_median(1.0, 0.0))
    assert_close(FP.fp_density(1.0, 0.5, 0.0), 0.0, atol=1e-300)


def test_mean_is_infinite_and_the_touch_rule_is_twice_the_terminal_tail():
    assert np.isinf(FP.fp_mean(0.3, 1.0)) and FP.fp_mean(0.3, 1.0) > 0
    assert_close(FP.fp_mean(0.0, 1.0), 0.0, atol=1e-300)
    m = FP.fp_mean(np.array([0.0, 1.0, np.nan]), 1.0)
    assert m.shape == (3,) and np.isinf(m[1]) and np.isnan(m[2])
    c = np.array([0.1, 0.5, 1.0, 2.5])
    assert_close(FP.touch_prob(c, 1.0, 1.0), 2.0 * (1.0 - ndtr(c)), rtol=1e-14)
    assert_close(FP.touch_prob(c, 1.0, 1.0) + FP.no_touch_mass(c, 1.0, 1.0), 1.0, rtol=1e-15)


@pytest.mark.replication
def test_truncated_mean_reproduces_bl_g7_and_increases_to_its_limit():
    """E[tau 1{tau <= T}]/sqrt(T) (c = sigma_n = 1): 0.166631, 0.521222, 0.701871, 0.787924 at T 1, 10, 100, 1e4
    -> 2/sqrt(2 pi) 0.7978845608 (BA-22); closed form = quad at 1e-9; monotone increase on a fine grid."""
    g = O.recompute("BL-G7")
    for T, v in g["over_sqrt_T"].items():
        tm = FP.truncated_mean(1.0, 1.0, T)
        assert_close(tm / math.sqrt(T), v, rtol=1e-12)
        assert_close(tm, O.truncated_mean_quad(1.0, 1.0, T), rtol=1e-9)
    assert_close([g["over_sqrt_T"][T] for T in (1.0, 10.0, 100.0, 1e4)], [0.166631, 0.521222, 0.701871, 0.787924],
                 atol=1e-6)
    Ts = np.geomspace(1e-2, 1e8, 300)
    r = FP.truncated_mean(1.0, 1.0, Ts) / np.sqrt(Ts)
    assert np.all(np.diff(r) > 0) and float(r[-1]) < g["limit"]
    assert_close(r[-1], g["limit"], rtol=1e-3)


def test_truncated_mean_has_no_cancellation_in_the_short_horizon_tail():
    """u = c/sigma_T up to 20: the closed form equals quadrature (relative 1e-9) where the textbook difference of
    two terms cancels."""
    for u in (3.0, 8.0, 20.0):
        T = 1.0 / (u * u)
        assert_close(FP.truncated_mean(1.0, 1.0, T), O.truncated_mean_quad(1.0, 1.0, T), rtol=1e-9)
    assert FP.truncated_mean(1.0, 1.0, 1e-6) >= 0.0


def test_relative_median_solves_its_equation_in_the_tail_too():
    for c, s, T in ((A, 1.0, 1.0), (3.0, 0.5, 1.0), (30.0, 1.0, 1.0)):
        tr = FP.relative_median(c, s, T)
        assert 0.0 < tr < T
        assert_close(FP.fp_cdf(tr, c, s), 0.5 * FP.touch_prob(c, s, T), rtol=1e-12, atol=1e-300)
    # deep tail (u = 40): the touch probability is 1e-350 territory; the inversion stays finite and below T
    deep = FP.relative_median(40.0, 1.0, 1.0)
    assert 0.9 < deep < 1.0
    z = -ndtri(0.5 * ndtr(-3.0))                         # 2 Phi(-z) = Phi(-u) at u = 3
    assert_close(FP.relative_median(3.0, 1.0, 1.0), 9.0 / z ** 2, rtol=1e-12)


def test_first_passage_result_collects_the_kernels():
    r = FP.first_passage(2 * A, 1.0, 1.0)
    assert isinstance(r, FP.FirstPassageResult) and r.measure == "Q-model:bachelier"
    assert_close([r.touch_prob, r.no_touch_mass, r.mode, r.median, r.truncated_mean, r.relative_median],
                 [FP.touch_prob(2 * A, 1, 1), FP.no_touch_mass(2 * A, 1, 1), FP.fp_mode(2 * A, 1),
                  FP.fp_median(2 * A, 1), FP.truncated_mean(2 * A, 1, 1), FP.relative_median(2 * A, 1, 1)],
                 rtol=1e-15)
    assert np.isinf(r.mean)
    numeric = [k for k, v in vars(r).items() if isinstance(v, float)]
    assert set(numeric) <= set(r.units)


def test_r1_shapes_of_the_kernels():
    c = np.array([[0.5], [1.0]])
    T = np.array([0.5, 1.0, 2.0])
    for f, args in ((FP.touch_prob, (c, 1.0, T)), (FP.no_touch_mass, (c, 1.0, T)), (FP.truncated_mean, (c, 1.0, T)),
                    (FP.relative_median, (c, 1.0, T)), (FP.fp_cdf, (T, c, 1.0)), (FP.fp_density, (T, c, 1.0))):
        out = f(*args)
        assert isinstance(out, np.ndarray) and out.shape == (2, 3), f.__name__
        assert type(f(*(float(np.ravel(a)[0]) for a in args))) is float
        assert f(*(np.atleast_1d(np.ravel(a)[0]) for a in args)).shape == (1,)
    nan = FP.touch_prob(np.array([np.nan, 0.0]), 1.0, 1.0)
    assert np.isnan(nan[0]) and np.isfinite(nan[1])
    assert np.isnan(FP.touch_prob(0.0, np.nan, 1.0))
