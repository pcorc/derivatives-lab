"""dlab.greeks.numerical over the Monte Carlo pricers: common random numbers across the stencil,
standard errors from independent batches (extras["stderr"]), R3 seeds, and Greeks inside
Bonferroni bands of the closed form (catalog MS.C12; ERRATA MS-10 for the 1e-2 S spot step).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm, t as student_t

from dlab.greeks import bsm
from dlab.greeks.numerical import BumpConfig, numerical_greeks
from dlab.models import heston, merton
from dlab.tests._helpers import assert_mc_within, independent_seeds

MC_NAMES = ("delta", "gamma", "vega", "theta", "rho", "epsilon")
B = BumpConfig().mc_batches


def _t_se(se, n_tests, alpha=0.01, batches=B):
    """A batch standard error has batches - 1 degrees of freedom: scale it by the ratio of the
    Student-t to the normal Bonferroni quantile so assert_mc_within's z band is a t band."""
    p = 1.0 - alpha / (2.0 * n_tests)
    return np.asarray(se) * student_t.ppf(p, batches - 1) / norm.ppf(p)


def test_mc_greeks_inside_bonferroni_bands_of_bsm():
    K = np.array([90.0, 100.0, 115.0])
    cells = [("call", 0.05, 0.02), ("put", 0.02, 0.0)]
    seeds = independent_seeds(len(cells))
    n = len(cells) * K.size * len(MC_NAMES)
    for (right, r, q), sd in zip(cells, seeds):
        g = numerical_greeks("monte_carlo", 100.0, K, 0.75, r, 0.25, q, right, names=MC_NAMES,
                             seed=sd, model_kwargs={"n_paths": 200_000})
        ref = bsm.greeks(100.0, K, 0.75, r, 0.25, q, right, order=1)
        se = g.extras["stderr"]
        for f in MC_NAMES:
            # documented deterministic budget: the O(h^2) bias of the 1e-2 S gamma stencil
            floor = 2e-4 * abs(ref.gamma).max() if f == "gamma" else 0.0
            assert_mc_within(getattr(g, f), _t_se(se[f], n), getattr(ref, f), n_tests=n,
                             abs_floor=floor, label=f"{right} {f}")
        assert_mc_within(g.extras["price"], _t_se(se["price"], n),
                         bsm.price(100.0, K, 0.75, r, 0.25, q, right).price, n_tests=n)


def test_common_random_numbers_collapse_the_delta_error():
    """With CRN the delta error is far below what independent streams would give
    (price SE * sqrt(2) / (2 h))."""
    g = numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call",
                         names=("delta",), model_kwargs={"n_paths": 100_000})
    se = g.extras["stderr"]
    h = g.extras["diagnostics"]["h_S"]
    assert h == pytest.approx(1.0)                  # MC default 1e-2 S
    independent = se["price"] * np.sqrt(2.0) / (2.0 * h)
    assert se["delta"] < independent / 5.0


def test_batch_standard_error_is_honest():
    """Across independent seeds the spread of the estimates matches the reported batch SE."""
    est, ses = [], []
    for sd in independent_seeds(40, base=777):
        g = numerical_greeks("monte_carlo", 100.0, 105.0, 0.5, 0.03, 0.3, 0.01, "put",
                             names=("delta", "vega"), seed=sd,
                             model_kwargs={"n_paths": 20_000})
        est.append([g.delta, g.vega])
        ses.append([g.extras["stderr"]["delta"], g.extras["stderr"]["vega"]])
    est, ses = np.array(est), np.array(ses)
    ratio = est.std(axis=0, ddof=1) / np.sqrt((ses**2).mean(axis=0))
    assert np.all((ratio > 0.6) & (ratio < 1.6)), ratio


def test_r3_seed_default_reproducible_and_recorded():
    a = numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2,
                         model_kwargs={"n_paths": 4_000})
    b = numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2,
                         model_kwargs={"n_paths": 4_000})
    assert a.delta == b.delta and a.vega == b.vega
    d = a.extras["diagnostics"]
    assert d["seed"] == 0 and d["seed_drawn"] is False
    assert d["n_batches"] == BumpConfig().mc_batches
    assert d["n_paths_per_batch"] == 4_000 // BumpConfig().mc_batches


def test_r3_seed_none_draws_recorded_entropy_and_replays():
    a = numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2, seed=None,
                         model_kwargs={"n_paths": 4_000})
    d = a.extras["diagnostics"]
    assert d["seed_drawn"] is True and isinstance(d["seed"], int)
    b = numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2, seed=d["seed"],
                         model_kwargs={"n_paths": 4_000})
    assert a.delta == b.delta and a.gamma == b.gamma


def test_r3_generator_seed_recorded_and_bad_seed_raises():
    g = numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2,
                         seed=np.random.default_rng(5), model_kwargs={"n_paths": 4_000})
    assert g.extras["diagnostics"]["seed"] == "generator"
    for bad in (-1, 1.5, "x", True):
        with pytest.raises(ValueError, match="seed"):
            numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2, seed=bad,
                             model_kwargs={"n_paths": 4_000})


def test_too_few_paths_per_batch_raises():
    with pytest.raises(ValueError, match="n_paths"):
        numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2,
                         model_kwargs={"n_paths": 40})


def test_mc_stderr_r1_shapes():
    g = numerical_greeks("monte_carlo", 100.0, 100.0, 1.0, 0.05, 0.2,
                         model_kwargs={"n_paths": 4_000})
    assert all(type(v) is float for v in g.extras["stderr"].values())
    g1 = numerical_greeks("monte_carlo", 100.0, np.array([100.0]), 1.0, 0.05, 0.2,
                          model_kwargs={"n_paths": 4_000})
    assert all(v.shape == (1,) for v in g1.extras["stderr"].values())
    assert g1.delta.shape == (1,)


def test_mc_deterministic_cells_have_zero_se_and_r2():
    """T = 0 cells are priced deterministically by the MC engine (black_scholes limits): zero SE
    off the strike, R2 NaN gamma at S = K."""
    g = numerical_greeks("monte_carlo", np.array([80.0, 100.0, 120.0]), 100.0, 0.0, 0.05, 0.2,
                         0.0, "call", names=("delta", "gamma"),
                         model_kwargs={"n_paths": 4_000})
    assert g.delta[0] == pytest.approx(0.0, abs=1e-12)
    assert g.delta[2] == pytest.approx(1.0, abs=1e-12)
    assert g.extras["stderr"]["delta"][0] == pytest.approx(0.0, abs=1e-15)
    assert np.isnan(g.gamma[1])


def test_merton_mc_delta_vega_inside_bands_of_series():
    kw = dict(lam=0.4, mu_j=-0.1, delta=0.15)
    K = np.array([90.0, 100.0, 110.0])
    g = numerical_greeks("merton_mc", 100.0, K, 0.8, 0.03, 0.2, 0.01, "put",
                         names=("delta", "vega", "rho"),
                         model_kwargs=dict(kw, n_paths=200_000), seed=independent_seeds(1)[0])
    # (no bias: over 12 independent seeds the vega z-scores had mean 0.1..0.4, sd ~0.9; the
    # three strikes share the paths, so one unlucky draw moves all of them together)
    ref = merton.price(100.0, K, 0.8, 0.03, 0.2, 0.01, "put", greeks=True, **kw).greeks
    for f in ("delta", "vega", "rho"):
        assert_mc_within(getattr(g, f), _t_se(g.extras["stderr"][f], 9), getattr(ref, f),
                         n_tests=9, label=f)
    assert g.extras["diagnostics"]["measure"] == "Q-model:merton"


def test_heston_mc_delta_inside_bands_of_cf():
    hk = dict(kappa=2.0, theta=0.04, xi=0.3, rho=-0.6)
    K = np.array([90.0, 100.0, 110.0])
    g = numerical_greeks("heston_mc", 100.0, K, 0.5, 0.03, np.sqrt(0.04), 0.0, "call",
                         names=("delta", "vega"), seed=3,
                         model_kwargs=dict(hk, n_paths=100_000, n_steps=50))
    ref = heston.price(100.0, K, 0.5, 0.03, 0.0, "call", v0=0.04, greeks=True, **hk).greeks
    assert g.vega_kind == "sqrt_v0"
    # documented budget: full-truncation Euler bias at 50 steps (~1e-3 on delta)
    assert_mc_within(g.delta, _t_se(g.extras["stderr"]["delta"], 6), ref.delta, n_tests=6,
                     abs_floor=2e-3)
    assert_mc_within(g.vega, _t_se(g.extras["stderr"]["vega"], 6), ref.vega, n_tests=6,
                     abs_floor=0.3)
