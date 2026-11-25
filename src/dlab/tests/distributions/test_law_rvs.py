"""Law samplers ``rvs(size, *, seed=DEFAULT_SEED, return_info=False)`` (contract §4.1, §4.4 "rvs" row, R3;
gate G3a part: ``Normal`` and ``StudentT``).

* R3: the default seed is ``DEFAULT_SEED`` (0) and replays; ``seed=None`` draws entropy, records the integer
  in ``info["seed"]`` and that integer replays the draw; a Generator is used in place and recorded as
  ``"generator"``.
* Samplers are normative (contract §4.1): Normal ``standard_normal``; StudentT ``standard_t(ν)·√((ν−2)/ν)``.
  The stream tests against ``numpy.random.default_rng`` are **wiring** tests (said here); the statistical
  tests below are the independent checks.
* Statistics, n 1e5 per cell, ``independent_seeds`` per cell: Kolmogorov-Smirnov p-value against an
  INDEPENDENT cdf (``scipy.stats.norm`` / ``scipy.stats.t`` with scale) above the Bonferroni level
  α/m (α .01); mean within z_B(m, .01)·1/√n; variance within z_B(m, .01)·√((μ₄ − 1)/n) where μ₄ = 3 + excess
  kurtosis exists (ν > 4; the band needs E z⁴ < ∞).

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
from dlab.distributions.laws import Normal, StudentT
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds

LAWS = [Normal()] + [StudentT(nu=nu) for nu in (2.05, 3.0, 5.0, 8.0, 30.0)]
N_MC = 100_000


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _id(law):
    return law.name + (f"{law.nu:g}" if hasattr(law, "nu") else "")


def _ref_cdf(law):
    if law.name == "normal":
        return stats.norm.cdf
    sc = math.sqrt((law.nu - 2.0) / law.nu)
    return lambda x: stats.t.cdf(np.asarray(x) / sc, law.nu)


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
    h = np.random.default_rng(11)
    assert_close(np.concatenate([first, second]), law.rvs(10, seed=h), rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_size_shapes(law):
    assert law.rvs((2, 3)).shape == (2, 3)
    assert law.rvs(0).shape == (0,)
    assert law.rvs(np.int64(4)).shape == (4,)
    assert law.rvs(()).shape == ()


def test_wiring_samplers_are_the_normative_numpy_streams():
    """Wiring (contract §4.1 "Samplers"): Normal = ``standard_normal``; StudentT = ``standard_t``·scale."""
    for seed in (0, 5, 12345):
        assert_close(Normal().rvs(50, seed=seed), np.random.default_rng(seed).standard_normal(50),
                     rtol=1e-15, atol=1e-15)
        for nu in (2.05, 5.0, 30.0):
            ref = np.random.default_rng(seed).standard_t(nu, 50) * math.sqrt((nu - 2.0) / nu)
            assert_close(StudentT(nu=nu).rvs(50, seed=seed), ref, rtol=1e-15, atol=1e-15)


# --------------------------------------------------------------------------------------------------- #
# statistics (independent cdf oracles, Bonferroni over the cells of each test)
# --------------------------------------------------------------------------------------------------- #
def test_samples_follow_the_law_kolmogorov_smirnov():
    alpha = 0.01
    rngs = independent_seeds(len(LAWS))
    for law, g in zip(LAWS, rngs):
        x = law.rvs(N_MC, seed=g)
        p = stats.kstest(x, _ref_cdf(law)).pvalue
        assert p > alpha / len(LAWS), (law, p)


def test_sample_mean_and_variance_within_bonferroni_bands():
    cells = [law for law in LAWS if law.name == "normal" or law.nu >= 3.0]
    var_cells = [law for law in cells if law.name == "normal" or law.nu > 4.0]
    m = len(cells) + len(var_cells)
    z = bonferroni_z(m, 0.01)
    rngs = independent_seeds(len(cells), base=20261125)
    for law, g in zip(cells, rngs):
        x = law.rvs(N_MC, seed=g)
        assert abs(x.mean()) <= z / math.sqrt(N_MC), (law, x.mean())
        if law in var_cells:
            mu4 = 3.0 + law.excess_kurtosis()
            se = math.sqrt((mu4 - 1.0) / N_MC)
            assert abs(np.mean(x * x) - 1.0) <= z * se, (law, np.mean(x * x))
