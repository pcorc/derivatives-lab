"""``sample_node``: numpy-Generator draws for the 21 catalog laws (contract §9.1, DG2; owner decision R3).

Checks: shape, dtype, read-only output; R3 seeding (default seed recorded by reproducibility, None, a
Generator in place); the documented numpy method per law (the same stream as the method called directly); the
sample mean within a Bonferroni z band of the scipy mean (independent seeds per cell, z_B(m, 1e-3)); supports
(Geometric ≥ 1, NegBinomial ≥ 0, DiscreteUniform on [low, high)). Golden source: ``scipy.stats`` moments and
numpy ``Generator`` methods called in the test (never the code under test).

Sources: Phase 8 interface contract §0.1 R3, §0.3 DG2, §9.1, §13.4 (Monte Carlo tests); SPEC_GREEKS §3.10.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from dlab.distributions.catalog import NODES
from dlab.distributions.sampling import sample_node
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds

N = 200_000
MOMENT_NODES = tuple(n for n in NODES if n != "Cauchy")


def _law(name: str, params=None):
    spec = NODES[name]
    return getattr(stats, spec.scipy_name)(**dict(spec.params(**(params or {}))))


def test_shape_dtype_read_only_and_reproducible():
    for name in NODES:
        a = sample_node(name, None, 50, seed=3)
        b = sample_node(name, {}, 50, seed=3)
        assert a.shape == (50,) and a.dtype == np.float64 and not a.flags.writeable
        assert_close(a, b, rtol=1e-15, atol=1e-300)


def test_streams_are_the_documented_numpy_methods():
    s = 9
    assert_close(sample_node("Normal", {"loc": 0.1, "scale": 0.3}, 100, seed=s),
                 np.random.default_rng(s).normal(0.1, 0.3, 100), rtol=1e-15)
    assert_close(sample_node("Exponential", {"scale": 2.0}, 100, seed=s),
                 np.random.default_rng(s).exponential(2.0, 100), rtol=1e-15)
    assert_close(sample_node("Geometric", {"p": 0.3}, 100, seed=s),
                 np.random.default_rng(s).geometric(0.3, 100), rtol=1e-15)
    assert_close(sample_node("NegBinomial", {"n": 3, "p": 0.3}, 100, seed=s),
                 np.random.default_rng(s).negative_binomial(3, 0.3, 100), rtol=1e-15, atol=1e-300)
    assert_close(sample_node("Weibull", {"c": 1.0, "scale": 2.0}, 100, seed=s),
                 2.0 * np.random.default_rng(s).weibull(1.0, 100), rtol=1e-15)


def test_location_and_scale_parameters_reach_the_stream():
    """Non-default loc / scale (review R5-DG-03): a sampler that dropped DoubleExponential ``loc``, Uniform
    ``loc`` / ``scale`` or Lognormal ``scale`` would pass every loc-0 / scale-1 check; here each is compared with
    the numpy method called directly on the same seed (the documented DG2 stream)."""
    s = 11
    assert_close(sample_node("DoubleExponential", {"loc": 1.0, "scale": 2.0}, 100, seed=s),
                 np.random.default_rng(s).laplace(1.0, 2.0, 100), rtol=1e-15)
    assert_close(sample_node("Uniform", {"loc": -1.5, "scale": 4.0}, 100, seed=s),
                 -1.5 + 4.0 * np.random.default_rng(s).uniform(size=100), rtol=1e-15, atol=1e-15)
    assert_close(sample_node("Lognormal", {"s": 0.3, "scale": 2.5}, 100, seed=s),
                 np.random.default_rng(s).lognormal(math.log(2.5), 0.3, 100), rtol=1e-14)
    assert_close(sample_node("Cauchy", {"loc": 1.0, "scale": 2.0}, 100, seed=s),
                 1.0 + 2.0 * np.random.default_rng(s).standard_cauchy(100), rtol=1e-14, atol=1e-14)


def test_seed_none_and_generator():
    a = sample_node("Gamma", None, 10, seed=None)
    b = sample_node("Gamma", None, 10, seed=None)
    assert not np.allclose(a, b)                     # fresh entropy each call
    g = np.random.default_rng(4)
    c = sample_node("Gamma", None, 10, seed=g)
    d = sample_node("Gamma", None, 10, seed=g)       # the Generator is advanced in place
    assert not np.allclose(c, d)
    assert_close(c, sample_node("Gamma", None, 10, seed=4), rtol=1e-15)


def test_seed_none_replay_gap_is_documented():
    """Review R5-DG-02: the frozen §9.1 return (a bare ndarray) cannot carry the ``seed=None`` entropy, so the
    R3 replay half does not hold for ``sample_node``; the docstrings must say so rather than claim recording."""
    from dlab.distributions import sampling as S

    a = sample_node("Gamma", None, 10, seed=None)
    assert type(a) is np.ndarray                      # nothing on the result can record the entropy
    doc = " ".join(S.sample_node.__doc__.split())
    assert "not replayable" in doc and "not recorded" in doc
    mod = " ".join(S.__doc__.split())
    assert "R3 replay gap" in mod and "None draws fresh entropy and records" not in mod


def test_sample_means_within_bonferroni_band():
    gens = independent_seeds(len(MOMENT_NODES))
    z = bonferroni_z(len(MOMENT_NODES), 1e-3)
    for name, g in zip(MOMENT_NODES, gens):
        x = sample_node(name, None, N, seed=g)
        law = _law(name)
        mu, sd = float(law.mean()), float(law.std())
        assert math.isfinite(sd) and sd > 0.0, name
        assert abs(float(np.mean(x)) - mu) <= z * sd / math.sqrt(N), (name, float(np.mean(x)), mu)


def test_cauchy_median_and_quartiles():
    x = sample_node("Cauchy", {"loc": 1.0, "scale": 2.0}, N, seed=1)
    q = np.quantile(x, [0.25, 0.5, 0.75])
    assert_close(q, [-1.0, 1.0, 3.0], atol=0.06)       # sd of a sample quartile ≈ 0.011·scale·√(1e6/N)·…


def test_supports_follow_the_conventions():
    assert sample_node("Geometric", {"p": 0.5}, 10_000, seed=2).min() >= 1.0
    nb = sample_node("NegBinomial", {"n": 3, "p": 0.5}, 10_000, seed=2)
    assert nb.min() == 0.0 or nb.min() < 1.0
    du = sample_node("DiscreteUniform", {"low": -2, "high": 3}, 10_000, seed=2)
    assert set(np.unique(du).tolist()) == {-2.0, -1.0, 0.0, 1.0, 2.0}
    hg = sample_node("Hypergeometric", {"M": 50, "n": 10, "N": 5}, 10_000, seed=2)
    assert hg.min() >= 0.0 and hg.max() <= 5.0
    u = sample_node("Uniform", {"loc": 1.0, "scale": 2.0}, 10_000, seed=2)
    assert u.min() >= 1.0 and u.max() <= 3.0
