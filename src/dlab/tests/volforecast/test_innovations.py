"""Tests of ``dlab.volforecast.innovations`` (Phase 6 contract §5.2, §5.4; VF4; gate G4).

Rows covered:

* the per-observation log-likelihood terms ℓ_t for the Gaussian and the standardized-t law (spec §3.9, claim M9
  in ERRATA "claims verified correct") against the ``_p6_oracle.garch`` terms (rtol 1e-13), including the G-REC
  5-step sums 12.773002185258 (Gaussian) and 12.406807088184 (std-t ν 6) recomputed by the oracle in the test;
* κ⁻ = E[z²·1(z<0)] = ½ for both P6 laws, read from ``distributions.laws`` (ERRATA GV-07, DL2);
* standardized draws: the normative samplers (``Generator.standard_normal``; ``standard_t(ν)·√((ν−2)/ν)``)
  reproduce the oracle's draws from the same generator, and the sample variance is 1 within a Bonferroni band;
* input policy (contract §0.2 D-inf): ±inf raises naming the argument, σ² ≤ 0 raises naming ``sigma2``, an
  unknown ``dist`` or a misplaced / missing / out-of-range ``nu`` raises naming it; NaN propagates (kernel rule);
  R1 shapes.

Golden sources: ``dlab.tests._p6_oracle.garch`` (independent loop / gammaln implementation) and in-test numpy.

Sources: Phase 6 interface contract §0.2, §0.3 DL2, VF4, §5.2, §5.4; SPEC_GREEKS §3.9; ERRATA GV-07, M9.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.distributions.laws import Normal, StudentT
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.tests._p6_oracle import garch as O
from dlab.volforecast import innovations as I

EPS5 = np.array([0.01, -0.02, 0.015, -0.005, 0.03])


def _rec_sigma2():
    g = O.GOLDENS["G-REC"]
    bc = O.backcast(EPS5)
    return O.garch_loop(EPS5, 1e-6, (0.08,), (), (0.90,), bc=bc), g


def test_dists_vocabulary():
    assert I.DISTS == ("normal", "t")


def test_normal_terms_match_the_oracle_and_g_rec_loglik():
    s2, g = _rec_sigma2()
    got = I.loglik_terms(EPS5, s2, dist="normal")
    assert isinstance(got, np.ndarray) and got.shape == (5,)
    assert_close(got, O.normal_loglik_terms(EPS5, s2), rtol=1e-13, label="normal terms")
    assert_close(got.sum(), O.loglik_terms(EPS5, s2, dist="normal").sum(), rtol=1e-13, label="G-REC normal")
    assert_close(got.sum(), g.values["garch_loglik_normal"], rtol=1e-13, label="stored G-REC normal")


def test_std_t_terms_match_the_oracle_and_g_rec_loglik():
    s2, g = _rec_sigma2()
    got = I.loglik_terms(EPS5, s2, dist="t", nu=6.0)
    assert_close(got, O.std_t_loglik_terms(EPS5, s2, 6.0), rtol=1e-13, label="std-t terms")
    assert_close(got.sum(), g.values["garch_loglik_std_t"], rtol=1e-13, label="G-REC std-t")


@pytest.mark.parametrize("nu", [2.05, 3.0, 5.0, 30.0, 400.0])
def test_std_t_terms_over_nu_and_wide_shocks(nu):
    """ℓ_t is a sum of O(1–10) summands that can cancel to ≈ 0, and the oracle's lnΓ((ν+1)/2) − lnΓ(ν/2) carries
    an absolute rounding error of about |lnΓ(ν/2)|·eps (≈ 2e-13 at ν 400). The comparison is therefore absolute,
    1e-12 nats (about 1e-13 of the summands), plus rtol 1e-12."""
    rng = np.random.default_rng(3)
    s2 = rng.uniform(1e-5, 4e-4, 400)
    eps = rng.standard_normal(400) * np.sqrt(s2) * rng.uniform(0.1, 8.0, 400)
    assert_close(I.loglik_terms(eps, s2, dist="t", nu=nu), O.std_t_loglik_terms(eps, s2, nu), rtol=1e-12,
                 atol=1e-12, label=f"std-t nu {nu}")


@pytest.mark.parametrize("nu", [2.05, 4.0, 6.0, 50.0, 500.0])
def test_std_t_fast_path_equals_the_law_kernel(nu):
    """The QMLE hot path evaluates M9 as ln f(0; ν) − (ν+1)/2·log1p(z²/(ν−2)) with the law's own constant; it
    equals ``laws.std_t_logpdf(z, ν) − ½ ln σ²`` within a few ulps, and shocks whose z²/(ν−2) would overflow use
    the law's overflow-safe kernel (finite, exact-limit values; no warning)."""
    from dlab.distributions.laws import std_t_logpdf
    rng = np.random.default_rng(31)
    s2 = rng.uniform(1e-5, 4e-4, 500)
    eps = rng.standard_normal(500) * np.sqrt(s2) * rng.uniform(0.01, 30.0, 500)
    got = I.loglik_terms(eps, s2, dist="t", nu=nu)
    ref = std_t_logpdf(eps / np.sqrt(s2), nu) - 0.5 * np.log(s2)
    assert_close(got, ref, rtol=1e-13, atol=1e-13)
    huge = np.array([1e160, -1e170, 0.01])
    big = I.loglik_terms(huge, np.array([1e-4, 1e-4, 1e-4]), dist="t", nu=nu)
    assert np.isfinite(big).all()
    assert_close(big, std_t_logpdf(huge / 1e-2, nu) - 0.5 * np.log(1e-4), rtol=1e-13)


def test_terms_r1_shapes_and_nan_propagation():
    v = I.loglik_terms(0.01, 1e-4)
    assert isinstance(v, float)
    assert_close(v, O.normal_loglik_terms(0.01, 1e-4), rtol=1e-14)
    one = I.loglik_terms(np.array([0.01]), np.array([1e-4]), dist="t", nu=5.0)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    two = I.loglik_terms(np.array([[0.01, -0.02]]), 1e-4)
    assert two.shape == (1, 2)
    got = I.loglik_terms(np.array([0.01, np.nan]), np.array([np.nan, 1e-4]))
    assert np.isnan(got).all()


def test_kappa_minus_reads_the_law():
    assert I.kappa_minus() == 0.5 == Normal().second_moment_negative()
    assert I.kappa_minus("t", 5.0) == 0.5 == StudentT(nu=5.0).second_moment_negative()
    assert isinstance(I.kappa_minus("t", 7), float)


def test_law_builder():
    assert I.law("normal") == Normal()
    assert I.law("t", 6.0) == StudentT(nu=6.0)


def test_standardized_draws_reproduce_the_oracle_samplers():
    a, b = np.random.default_rng(9), np.random.default_rng(9)
    assert_close(I.standardized_draws(a, 1000), O.normal_draws(b, 1000), rtol=1e-15, atol=1e-300)
    a, b = np.random.default_rng(10), np.random.default_rng(10)
    assert_close(I.standardized_draws(a, (3, 200), dist="t", nu=5.0),
                 O.std_t_draws(b, 5.0, (3, 200)), rtol=1e-15, atol=1e-300)


def test_standardized_draws_have_unit_variance():
    """Var z = 1 for both laws: the sample variance of 2e5 draws within a Bonferroni band (2 cells). The
    standard error of the sample variance is sqrt((m4 - 1)/n) with m4 = 3 (normal), 3 + 6/(nu - 4) (t)."""
    n = 200_000
    g1, g2 = independent_seeds(2)
    z1 = I.standardized_draws(g1, n)
    z2 = I.standardized_draws(g2, n, dist="t", nu=8.0)
    se = np.array([np.sqrt(2.0 / n), np.sqrt((2.0 + 6.0 / 4.0) / n)])
    assert_mc_within([np.mean(z1 * z1), np.mean(z2 * z2)], se, [1.0, 1.0], n_tests=2, label="unit variance")


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_inf_raises_naming_the_argument(bad):
    with pytest.raises(ValueError, match="eps"):
        I.loglik_terms(np.array([0.01, bad]), np.array([1e-4, 1e-4]))
    with pytest.raises(ValueError, match="sigma2"):
        I.loglik_terms(np.array([0.01, 0.02]), np.array([1e-4, bad]))


@pytest.mark.parametrize("bad", [0.0, -1e-4])
def test_nonpositive_variance_raises(bad):
    with pytest.raises(ValueError, match="sigma2"):
        I.loglik_terms(np.array([0.01, 0.02]), np.array([1e-4, bad]))


def test_dist_and_nu_validation():
    with pytest.raises(ValueError, match="dist"):
        I.loglik_terms(0.01, 1e-4, dist="skewt")
    with pytest.raises(ValueError, match="nu"):
        I.loglik_terms(0.01, 1e-4, dist="t")
    with pytest.raises(ValueError, match="nu"):
        I.loglik_terms(0.01, 1e-4, dist="normal", nu=5.0)
    for bad in (2.0, 1.5, np.inf, np.nan, True, "5"):
        with pytest.raises(ValueError, match="nu"):
            I.kappa_minus("t", bad)
    with pytest.raises(ValueError, match="dist"):
        I.kappa_minus("laplace")
    with pytest.raises(ValueError, match="dist"):
        I.standardized_draws(np.random.default_rng(0), 3, dist=1)


def test_bools_and_text_are_refused():
    with pytest.raises(ValueError, match="eps"):
        I.loglik_terms(np.array([True, False]), np.array([1e-4, 1e-4]))
    with pytest.raises(ValueError, match="sigma2"):
        I.loglik_terms(0.01, "1e-4")


def test_draws_need_a_generator():
    with pytest.raises(ValueError, match="rng"):
        I.standardized_draws(0, 3)


def test_innovations_run_warning_free():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        I.loglik_terms(np.array([1e200, -1e-200, 0.0]), np.array([1e-300, 1e300, 1e-4]), dist="t", nu=4.0)
        I.loglik_terms(np.array([1e200, -1e-200, 0.0]), np.array([1e-300, 1e300, 1e-4]))
