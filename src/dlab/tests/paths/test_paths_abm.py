"""Arithmetic Brownian motion paths (contract §2; catalog BA.C12 engine part; tiers T0, T2).

X_{k+1} = X_k + mu dt + sigma sqrt(dt) Z_k, so X_T ~ N(X0 + mu T, sigma^2 T). The touch probability
of an up barrier c (X0 < c) is the reflection formula (``_p5_oracle.abm_touch_prob_up``; Appendix A
G27): 0.31731051 (mu 0) and 0.41834564 (mu .3) at X0 0, sigma_N 1, T 1, c 1. With the Brownian
bridge the n = 16 grid estimate is unbiased (the barrier is linear in t, contract V4); grid-only
monitoring misses crossings (about 0.257 / 0.353) and must sit more than 10 SE below.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import paths as pe
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

BASE = 51_200


@pytest.mark.crossval
def test_abm_terminal_mean_and_variance():
    seeds = independent_seeds(2, base=BASE + 1)
    est, se, truth = [], [], []
    for mu, seed in zip((0.0, 0.3), seeds):
        p = pe.simulate_paths(0.0, 1.0, 16, 100_000, model="abm", mu=mu, sigma=1.0, seed=seed)
        XT = p.paths[:, -1]
        d = XT - XT.mean()
        s2 = float(np.mean(d * d))
        est += [XT.mean(), XT.var(ddof=1)]
        se += [XT.std(ddof=1) / math.sqrt(XT.size), math.sqrt((np.mean(d**4) - s2 * s2) / XT.size)]
        truth += [0.0 + mu * 1.0, 1.0 * 1.0]
    assert_mc_within(est, se, truth, n_tests=4, label="ABM terminal moments")


@pytest.mark.crossval
def test_abm_touch_probability_bridge_g27():
    """Bridge-weighted (1 - survival weight) and bridge-sampled (hit) touch estimates, 2e5 paths,
    n 16, z <= z_B(4); the targets are the oracle's reflection formula."""
    g = O.GOLDENS["G27"].values
    truth = [O.abm_touch_prob_up(0.0, 1.0, 0.0, 1.0, 1.0), O.abm_touch_prob_up(0.0, 1.0, 0.3, 1.0, 1.0)]
    assert_close(truth, [g["touch_mu0"], g["touch_mu03"]], rtol=1e-12)
    spec = pe.BarrierSpec(level=1.0, side="up")
    seeds = independent_seeds(4, base=BASE + 2)
    est, se, tr = [], [], []
    for i, mu in enumerate((0.0, 0.3)):
        for j, payoff in enumerate((lambda b: 1.0 - b.barrier.survival_weight,
                                    lambda b: b.barrier.hit.astype(float))):
            e = pe.path_expectation(payoff, 0.0, 1.0, 16, 200_000, model="abm", mu=mu, sigma=1.0,
                                    barrier=spec, seed=seeds[2 * i + j])
            est.append(e.mean)
            se.append(e.stderr)
            tr.append(truth[i])
    assert_mc_within(est, se, tr, n_tests=4, label="ABM touch probability (bridge)")


@pytest.mark.crossval
def test_abm_discrete_monitoring_is_biased_low():
    """Grid-only monitoring at n 16 (about 0.257 / 0.353) is more than 10 SE below the truth."""
    spec = pe.BarrierSpec(level=1.0, side="up", bridge=False)
    seeds = independent_seeds(2, base=BASE + 3)
    for mu, seed in zip((0.0, 0.3), seeds):
        truth = O.abm_touch_prob_up(0.0, 1.0, mu, 1.0, 1.0)
        e = pe.path_expectation(lambda b: b.barrier.hit.astype(float), 0.0, 1.0, 16, 200_000,
                                model="abm", mu=mu, sigma=1.0, barrier=spec, seed=seed)
        assert (truth - e.mean) / e.stderr > 10.0, (mu, e.mean, e.stderr)
        assert 0.2 < e.mean < truth


@pytest.mark.crossval
def test_abm_touch_probability_with_a_linear_barrier():
    """H(t) = c + g t: X - H is ABM with drift mu - g, so P = abm_touch_prob_up(X0, c, mu - g, ...);
    exact with the bridge for any n (here n 4)."""
    c, g, mu = 1.0, 0.5, 0.3
    truth = O.abm_touch_prob_up(0.0, c, mu - g, 1.0, 1.0)
    (seed,) = independent_seeds(1, base=BASE + 4)
    e = pe.path_expectation(lambda b: 1.0 - b.barrier.survival_weight, 0.0, 1.0, 4, 200_000,
                            model="abm", mu=mu, sigma=1.0,
                            barrier=pe.BarrierSpec(level=c, side="up", growth=g), seed=seed)
    assert_mc_within(e.mean, e.stderr, truth, n_tests=1, label="ABM linear barrier")


def test_abm_paths_shape_units_and_methods():
    p = pe.simulate_paths(2.5, 1.0, 8, 5, model="abm", mu=0.1, sigma=0.4, seed=5)
    assert p.model == "abm" and p.diagnostics["scheme"] == "exact_abm"
    assert_close(p.paths[:, 0], 2.5, rtol=1e-15)
    assert_close(p.increments(), np.diff(p.paths, axis=1), rtol=1e-15, atol=1e-15)
    assert "units" in p.units["paths"] or "absolute" in p.units["paths"]
    with pytest.raises(ValueError, match=r"abm"):
        p.log_returns()
    with pytest.raises(ValueError, match=r"abm"):
        p.as_price_series(0, start=np.datetime64("2026-01-02"), step=np.timedelta64(1, "D"))


@pytest.mark.invariant
def test_abm_increments_have_the_exact_transition_moments():
    """Per-step increments are N(mu dt, sigma^2 dt) exactly (sigma = 0 gives the drift line)."""
    p = pe.simulate_paths(1.0, 2.0, 4, 3, model="abm", mu=-0.5, sigma=0.0)
    assert_close(p.paths, 1.0 - 0.5 * p.times[None, :] * np.ones((3, 1)), rtol=1e-14, atol=1e-15)
