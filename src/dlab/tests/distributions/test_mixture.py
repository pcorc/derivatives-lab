"""The Poisson-normal mixture: the standardized Merton terminal law (contract DL1, DL7, §4.1, §4.4; ERRATA
GV-11).

Z = (X − E X)/s with X the Merton (1976) log return over the horizon T: Λ = λT, s² = σ_d²T + Λ(μ_J² + δ²),
component n ~ N((n − Λ)μ_J/s, (σ_d²T + nδ²)/s²) with Poisson(Λ) weights; ``sigma_total`` = s/√T.

Checks: the constructor / ``from_merton`` agreement and ``sigma_total`` (golden 0.229128784747792, GV-11);
the component parameters and the Poisson window (the two legs of ``dlab.models.merton``, MS-03 / MS-26);
the windowed MGF against the oracle's independent component sum and the untruncated closed form (where the
window covers the tilted Poisson mass); μ'(s) against a central difference of ln M; the λ = 0 and δ = μ_J = 0
reductions to the normal law; the sampler against the law (moments by Bonferroni bands).

Sources: Phase 6 interface contract §0.3 DL1, DL7, §4.1, §4.4, Appendix A; SPEC_GREEKS §3.8, §6 A9;
ERRATA GV-11, MS-03, MS-26.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import special, stats

from dlab.distributions.laws import Normal, PoissonNormalMixture
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds
from dlab.tests._p6_oracle import distributions as OD

A = (1.0, -0.05, 0.1, 0.2, 0.5)          # (lam, mu_j, delta, sigma_d, T): the §4.4 mixture ≡ Merton set
B_ = (0.5, -0.2, 0.1, 0.15, 0.25)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def test_from_merton_is_the_constructor_at_horizon_t():
    law = PoissonNormalMixture.from_merton(*A)
    assert law == PoissonNormalMixture(lam=1.0, mu_j=-0.05, delta=0.1, sigma_d=0.2, horizon=0.5)
    assert isinstance(law, PoissonNormalMixture) and type(law.horizon) is float
    gold = OD.GOLDENS["Normal ≡ BS, mixture ≡ Merton"].values
    assert_close(law.sigma_total, gold["sigma_total"], rtol=1e-14, label="sigma_total")
    assert_close(law.sigma_total, math.sqrt(0.2 ** 2 + 1.0 * (0.05 ** 2 + 0.1 ** 2)), rtol=1e-15)
    assert_close(law.s, law.sigma_total * math.sqrt(0.5), rtol=1e-15)
    assert_close(-law.log_mgf(law.s), gold["mixture_mu"], rtol=1e-12, label="E X = mu (GV-11)")
    assert abs(-law.log_mgf(law.s) - gold["minus_half_s2"]) > 1e-4      # not -s²/2


@pytest.mark.parametrize("par", (A, B_), ids=("a", "b"))
def test_components_and_window_follow_merton(par):
    lam, mu_j, delta, sigma_d, T = par
    law = PoissonNormalMixture.from_merton(*par)
    k = law._k
    lam_t = lam * T
    m = math.exp(mu_j + 0.5 * delta * delta)
    hi = max(math.ceil(L + 10.0 * math.sqrt(L)) + 20 for L in (lam_t, lam_t * m))
    assert int(k.n[0]) == 0 and int(k.n[-1]) == hi and law.n_components == hi + 1
    s = law.s
    assert_close(k.m, (k.n - lam_t) * mu_j / s, rtol=1e-15, atol=1e-16)
    assert_close(k.v, (sigma_d ** 2 * T + k.n * delta ** 2) / s ** 2, rtol=1e-15)
    logp = stats.poisson.logpmf(k.n, lam_t)
    assert_close(k.logp, logp - special.logsumexp(logp), rtol=1e-12, atol=1e-12, label="Poisson weights")
    assert_close(special.logsumexp(k.logp), 0.0, atol=1e-15)


@pytest.mark.parametrize("par", (A, B_), ids=("a", "b"))
def test_mgf_equals_the_component_sum_and_the_closed_form(par):
    law = PoissonNormalMixture.from_merton(*par)
    orc = OD.MixtureZ(*par)
    u = np.array([-1.0, -0.3, 0.0, 0.1414, law.s, 0.5, 1.0])
    assert_close(law.log_mgf(u), [orc.log_mgf(float(x)) for x in u], rtol=1e-13, atol=1e-15,
                 label="vs the oracle's component sum")
    assert_close(law.log_mgf(u), law._log_mgf_closed(u), rtol=1e-13, atol=1e-15, label="vs the closed form")
    assert_close(law.mgf(0.0), 1.0, rtol=1e-15)


def test_windowed_mgf_departs_from_the_closed_form_only_beyond_the_window():
    """mixture b at u = −2: the tilted Poisson mean Λe^{a(u)} ≈ 26 jumps lies beyond the window (n ≤ 24), so the
    windowed MGF (the law actually implemented, consistent with its density) is below the closed form of the
    untruncated sum; the oracle's wider window (n ≤ 65) agrees with the closed form there."""
    law = PoissonNormalMixture.from_merton(*B_)
    orc = OD.MixtureZ(*B_)
    assert law.log_mgf(-2.0) < float(law._log_mgf_closed(-2.0)) - 0.5
    assert_close(orc.log_mgf(-2.0), float(law._log_mgf_closed(-2.0)), rtol=1e-9)


@pytest.mark.parametrize("par", (A, B_), ids=("a", "b"))
def test_dlog_mgf_is_the_derivative_of_log_mgf(par):
    law = PoissonNormalMixture.from_merton(*par)
    for u in (0.1, law.s, 0.8):
        h = 1e-5
        fd = (law.log_mgf(u + h) - law.log_mgf(u - h)) / ((u + h) - (u - h))
        assert_close(float(law._dlog_mgf(u)), fd, rtol=1e-8, label=f"u {u}")
        assert_close(float(law._dlog_mgf(u)), OD.MixtureZ(*par).dlog_mgf(u), rtol=1e-13)


def test_reductions_to_the_normal_law():
    x = np.array([-5.0, -1.0, 0.0, 0.3, 2.0])
    no_jumps = PoissonNormalMixture(lam=0.0, mu_j=-0.1, delta=0.2, sigma_d=0.3, horizon=1.0)
    zero_size = PoissonNormalMixture(lam=2.0, mu_j=0.0, delta=0.0, sigma_d=0.3, horizon=1.0)
    for law in (no_jumps, zero_size):
        assert_close(law.logpdf(x), Normal().logpdf(x), rtol=1e-14, atol=1e-14)
        assert_close(law.cdf(x), Normal().cdf(x), rtol=1e-14, atol=1e-16)
        assert_close(law.log_mgf(0.7), 0.245, rtol=1e-14)
        assert_close(law.skewness(), 0.0, atol=1e-300)
        assert_close(law.excess_kurtosis(), 0.0, atol=1e-300)
    assert no_jumps.n_components == 1


def test_sampler_moments_within_bonferroni_bands():
    """Poisson counts then normals (contract §4.1 sampler): mean 0, variance 1, skewness within z_B bands
    (SE from the law's own cumulants), n 2e5 per law, independent seeds."""
    laws = [PoissonNormalMixture.from_merton(*A), PoissonNormalMixture.from_merton(*B_)]
    n = 200_000
    z = bonferroni_z(3 * len(laws), 0.01)
    for law, g in zip(laws, independent_seeds(len(laws), base=20261126)):
        x = law.rvs(n, seed=g)
        mu4 = 3.0 + law.excess_kurtosis()
        assert abs(x.mean()) <= z / math.sqrt(n)
        assert abs(np.mean(x * x) - 1.0) <= z * math.sqrt((mu4 - 1.0) / n)
        se3 = math.sqrt(15.0 + 20.0 * mu4) / math.sqrt(n)           # generous bound on sd(z³)
        assert abs(np.mean(x ** 3) - law.skewness()) <= z * se3


def test_wiring_sampler_is_poisson_then_standard_normal():
    """Wiring (contract §4.1): N = ``Generator.poisson(Λ)`` (whole array), then one ``standard_normal`` per draw."""
    law = PoissonNormalMixture.from_merton(*A)
    g = np.random.default_rng(9)
    cnt = g.poisson(0.5, 40).astype(float)
    e = g.standard_normal(40)
    ref = (cnt - 0.5) * -0.05 / law.s + np.sqrt((0.04 * 0.5 + cnt * 0.01) / law.s ** 2) * e
    assert_close(law.rvs(40, seed=9), ref, rtol=1e-14, atol=1e-15)
