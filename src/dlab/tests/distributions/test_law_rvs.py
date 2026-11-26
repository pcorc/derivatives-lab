"""Law samplers ``rvs(size, *, seed=DEFAULT_SEED, return_info=False)`` (contract §4.1, §4.4 "rvs" row, R3;
gates G3a and G3).

* R3: the default seed is ``DEFAULT_SEED`` (0) and replays; ``seed=None`` draws entropy, records the integer
  in ``info["seed"]`` and that integer replays the draw; a Generator is used in place and recorded as
  ``"generator"``.
* Samplers are normative (contract §4.1): Normal ``standard_normal``; StudentT ``standard_t(ν)·√((ν−2)/ν)``;
  Laplace inverse transform; mixture Poisson count then normal; Cauchy ``standard_cauchy``·γ. The truncated
  t is an inverse transform on U(F(−a), F(a)); the contract names ``scipy.stats.t.ppf``, the library uses its
  own t quantile (``scipy.stats.t.ppf`` is inaccurate on scipy 1.11; deviation reported at G3a). The stream
  tests against ``numpy.random.default_rng`` are **wiring** tests (said here); the statistical tests below
  are the independent checks.
* Statistics, n 1e5 per cell, ``independent_seeds`` per cell: Kolmogorov-Smirnov p-value against an
  INDEPENDENT cdf (``scipy.stats`` or the ``_p6_oracle`` laws) above the Bonferroni level α/m (α .01, m the
  number of cells of the family); mean within z_B(m, .01)·1/√n; variance within z_B(m, .01)·√((μ₄ − 1)/n)
  where μ₄ = 3 + excess kurtosis exists (the truncated-t variance SE uses its excess kurtosis 5.46 at ν 4).
* §4.4 MC row: truncated-t ν 4 call K 110 at M0, 2e6 draws (``slow``): the Monte Carlo price is within
  z_B(1, .01) standard errors of the oracle quadrature price 2.234134477619285; a non-slow 1e5-draw version.

Sources: Phase 6 interface contract §0.1 R3, §4.1, §4.4, §13.4 (Monte Carlo rules); IMPLEMENTATION_PLAN §5
(Bonferroni bands); AGENTS.md (randomness via ``seed=``).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats

from dlab._util.rng import DEFAULT_SEED
from dlab.distributions.laws import Cauchy, Laplace, Normal, PoissonNormalMixture, StudentT, TruncatedStudentT
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds
from dlab.tests._p6_oracle import distributions as OD

MIX = PoissonNormalMixture(lam=1.0, mu_j=-0.05, delta=0.1, sigma_d=0.2, horizon=0.5)
LAWS = ([Normal()] + [StudentT(nu=nu) for nu in (2.05, 3.0, 5.0, 8.0, 30.0)] + [Laplace()]
        + [TruncatedStudentT(nu=nu) for nu in (3.0, 4.0)] + [MIX, Cauchy()])
N_MC = 100_000
#: family sizes for the Bonferroni levels (cells across the parametrized cases)
M_KS = len(LAWS)
VAR_CELLS = [law for law in LAWS if law.standardized and (law.name != "student_t" or law.nu > 4.0)]
MEAN_CELLS = [law for law in LAWS if law.standardized and (law.name != "student_t" or law.nu >= 3.0)]
M_MOM = len(MEAN_CELLS) + len(VAR_CELLS)
_SEEDS = dict(zip(range(len(LAWS)), independent_seeds(len(LAWS))))


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _id(law):
    return law.name + "".join(f"{v:g}" for v in law.params.values())


def _ref_cdf(law):
    """An independent cdf of each law (never the library's)."""
    if law.name == "normal":
        return stats.norm.cdf
    if law.name == "student_t":
        sc = math.sqrt((law.nu - 2.0) / law.nu)
        return lambda x: stats.t.cdf(np.asarray(x) / sc, law.nu)
    if law.name == "laplace":
        return lambda x: stats.laplace.cdf(x, scale=1.0 / math.sqrt(2.0))
    if law.name == "t_trunc":
        return OD.TruncTZ(law.nu, law.truncation_sd).cdf
    if law.name == "poisson_normal_mixture":
        return OD.MixtureZ(law.lam, law.mu_j, law.delta, law.sigma_d, law.horizon).cdf
    return lambda x: stats.cauchy.cdf(x, scale=law.scale)


def _exkurt(law):
    """Excess kurtosis from the oracle (never the library)."""
    if law.name == "normal":
        return 0.0
    if law.name == "student_t":
        return OD.std_t_moments(law.nu)["exkurt"]
    if law.name == "laplace":
        return OD.laplace_moments()["exkurt"]
    if law.name == "t_trunc":
        return OD.trunc_t_constants(law.nu, law.truncation_sd)["exkurt"]
    return OD.mixture_moments(law.lam, law.mu_j, law.delta, law.sigma_d, law.horizon)["exkurt"]


# --------------------------------------------------------------------------------------------------- #
# R3 seeds, shapes, info
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_default_seed_replays_and_equals_seed_zero(law):
    a = law.rvs(1000)
    b = law.rvs(1000, seed=DEFAULT_SEED)
    c = law.rvs(1000, seed=0)
    assert isinstance(a, np.ndarray) and a.shape == (1000,) and a.dtype == np.float64
    assert_close(a, b, rtol=1e-15, atol=1e-15)
    assert_close(a, c, rtol=1e-15, atol=1e-15)
    assert not np.allclose(law.rvs(1000, seed=1), a)


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_seed_none_records_an_integer_that_replays(law):
    x, info = law.rvs(257, seed=None, return_info=True)
    assert isinstance(info["seed"], int) and info["seed_drawn"] is True
    assert_close(law.rvs(257, seed=info["seed"]), x, rtol=1e-15, atol=1e-15)
    with pytest.raises(TypeError):
        info["seed"] = 3                              # read-only mapping
    y, info0 = law.rvs(3, seed=7, return_info=True)
    assert info0["seed"] == 7 and info0["seed_drawn"] is False and info0["law"] == law.name
    assert isinstance(info0["sampler"], str) and info0["sampler"]


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_generator_is_used_in_place_and_recorded(law):
    g = np.random.default_rng(11)
    first, info = law.rvs(5, seed=g, return_info=True)
    second = law.rvs(5, seed=g)
    assert info["seed"] == "generator" and info["seed_drawn"] is False
    assert not np.allclose(first, second)             # the generator advanced
    h = np.random.default_rng(11)                     # the same call sequence on a fresh generator replays
    assert_close(law.rvs(5, seed=h), first, rtol=1e-15, atol=1e-15)
    assert_close(law.rvs(5, seed=h), second, rtol=1e-15, atol=1e-15)
    if law.name != "poisson_normal_mixture":          # one stream per call: draws concatenate
        assert_close(np.concatenate([first, second]), law.rvs(10, seed=np.random.default_rng(11)),
                     rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_size_shapes(law):
    assert law.rvs((2, 3)).shape == (2, 3)
    assert law.rvs(0).shape == (0,)
    assert law.rvs(np.int64(4)).shape == (4,)
    assert law.rvs(()).shape == ()


def test_wiring_samplers_are_the_normative_numpy_streams():
    """Wiring (contract §4.1 "Samplers"): Normal = ``standard_normal``; StudentT = ``standard_t``·scale;
    Laplace = the inverse transform of U = (2j + 1)/2^53, j = ``integers(0, 2^52)`` (scipy's Laplace ppf as the
    reference); Cauchy = ``standard_cauchy``·γ; truncated t = the same uniform grid through U(F(−a), F(a))
    (checked forward: the oracle cdf of each draw returns its U; scipy's t quantile is inaccurate on 1.11)."""
    for seed in (0, 5, 12345):
        assert_close(Normal().rvs(50, seed=seed), np.random.default_rng(seed).standard_normal(50),
                     rtol=1e-15, atol=1e-15)
        for nu in (2.05, 5.0, 30.0):
            ref = np.random.default_rng(seed).standard_t(nu, 50) * math.sqrt((nu - 2.0) / nu)
            assert_close(StudentT(nu=nu).rvs(50, seed=seed), ref, rtol=1e-15, atol=1e-15)
        j = np.random.default_rng(seed).integers(0, 2 ** 52, size=50, dtype=np.int64)
        u = (2.0 * j.astype(float) + 1.0) * 2.0 ** -53
        assert_close(Laplace().rvs(50, seed=seed), stats.laplace.ppf(u, scale=1.0 / math.sqrt(2.0)),
                     rtol=1e-13, atol=1e-15)
        assert_close(Cauchy(scale=2.0).rvs(50, seed=seed), np.random.default_rng(seed).standard_cauchy(50) * 2.0,
                     rtol=1e-15, atol=1e-15)
        z = TruncatedStudentT(nu=4.0).rvs(50, seed=seed)       # the draws are F⁻¹(U) on the same U grid
        assert_close(OD.TruncTZ(4.0).cdf(z), u, rtol=1e-11, label="truncated t: oracle cdf(draw) = U")


# --------------------------------------------------------------------------------------------------- #
# statistics (independent cdf oracles, Bonferroni over the cells of each family)
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("i", range(len(LAWS)), ids=[_id(law) for law in LAWS])
def test_samples_follow_the_law_kolmogorov_smirnov(i):
    law = LAWS[i]
    x = law.rvs(N_MC, seed=_SEEDS[i])
    p = stats.kstest(x, _ref_cdf(law)).pvalue
    assert p > 0.01 / M_KS, (law, p)


@pytest.mark.parametrize("law", MEAN_CELLS, ids=_id)
def test_sample_mean_and_variance_within_bonferroni_bands(law):
    z = bonferroni_z(M_MOM, 0.01)
    g = independent_seeds(len(LAWS), base=20261125)[LAWS.index(law)]
    x = law.rvs(N_MC, seed=g)
    assert abs(x.mean()) <= z / math.sqrt(N_MC), (law, x.mean())
    if law in VAR_CELLS:
        mu4 = 3.0 + _exkurt(law)
        se = math.sqrt((mu4 - 1.0) / N_MC)
        assert abs(np.mean(x * x) - 1.0) <= z * se, (law, np.mean(x * x))


def _mc_call(n):
    """Monte Carlo truncated-t ν 4 call K 110 at M0 with library draws; μ from the oracle MGF."""
    m0 = OD.M0
    S, T, r, q, sig = m0["S"], m0["T"], m0["r"], m0["q"], m0["sigma"]
    s = sig * math.sqrt(T)
    mu = -OD.TruncTZ(4.0).log_mgf(s)
    F = S * math.exp((r - q) * T)
    z = TruncatedStudentT(nu=4.0).rvs(n, seed=0)
    pay = math.exp(-r * T) * np.maximum(F * np.exp(mu + s * z) - 110.0, 0.0)
    return float(pay.mean()), float(pay.std(ddof=1) / math.sqrt(n))


def test_truncated_t_mc_call_matches_quadrature_reduced():
    """Non-slow reduction of the §4.4 MC row (1e5 draws)."""
    est, se = _mc_call(100_000)
    truth = OD.GOLDENS["truncated-t prices, U9 table"].values["nu4_call_K110"]
    assert abs(est - truth) <= bonferroni_z(1, 0.01) * se, (est, se, truth)


@pytest.mark.slow
def test_truncated_t_mc_call_matches_quadrature():
    """§4.4 MC row: 2e6 draws, seed 0 (reader d4: 2.238519 ± 0.005757 with its own uniform stream) against the
    quadrature 2.234134477619285, within z_B(1, .01) standard errors."""
    est, se = _mc_call(2_000_000)
    truth = OD.GOLDENS["truncated-t prices, U9 table"].values["nu4_call_K110"]
    assert abs(est - truth) <= bonferroni_z(1, 0.01) * se, (est, se, truth)
    assert se < 0.01
