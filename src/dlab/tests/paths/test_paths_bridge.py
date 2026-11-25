"""Brownian-bridge barrier monitoring and ``knock_out_call_mc`` (contract §2, V4; catalog ME.C16,
BA.C12; ERRATA ME-03, ME-21; tiers T0, T2).

Per step, y = ln(S/H(t)) (down) or ln(H(t)/S) (up) for gbm/merton and y = X - H(t) / H(t) - X for
abm; p_k = exp(-2 y_k y_{k+1}/(sigma^2 dt)), or 1 if either end is on the knocked side. This is the
exact crossing probability of the bridge when the barrier is (log-)linear in t, so the
bridge-weighted estimator is unbiased for any n_steps (GBM/ABM). With jumps the bridge ignores jump
timing inside a step: allowed, flagged ``bridge_approximate_with_jumps``, never tested as exact.

Goldens: ``_p5_oracle`` (``bridge_cross_prob``, ``doc_reiner_rubinstein``, ``doc_bgk``,
``abm_touch_prob_up``; Appendix A G26).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import paths as pe
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

BASE = 51_400
DOC = dict(S=100.0, K=100.0, H=90.0, T=1.0, r=0.05, q=0.02, sigma=0.25)


def _oracle_weight(p: pe.SimulatedPaths, spec: pe.BarrierSpec) -> np.ndarray:
    """Pi_k (1 - p_k) recomputed from the stored paths with the oracle's crossing probability."""
    t = p.times
    if p.model == "abm":
        H = spec.level + spec.growth * t
        y = p.paths - H if spec.side == "down" else H - p.paths
    else:
        H = spec.level * np.exp(spec.growth * t)
        y = np.log(p.paths / H) if spec.side == "down" else np.log(H / p.paths)
    prob = O.bridge_cross_prob(y[:, :-1], y[:, 1:], p.sigma, p.dt)
    return np.prod(1.0 - prob, axis=1)


@pytest.mark.invariant
@pytest.mark.parametrize("model, spec, S0, mu, sigma", [
    ("gbm", pe.BarrierSpec(level=90.0, side="down"), 100.0, 0.05, 0.25),
    ("gbm", pe.BarrierSpec(level=80.0, side="down", growth=0.15), 100.0, 0.0, 0.3),
    ("gbm", pe.BarrierSpec(level=115.0, side="up", growth=-0.05), 100.0, 0.02, 0.2),
    ("abm", pe.BarrierSpec(level=-1.0, side="down", growth=0.4), 0.0, 0.1, 1.0),
    ("abm", pe.BarrierSpec(level=1.2, side="up", growth=-0.3), 0.0, -0.2, 0.8),
])
def test_survival_weight_is_the_product_of_bridge_survivals(model, spec, S0, mu, sigma):
    p = pe.simulate_paths(S0, 1.0, 12, 400, model=model, mu=mu, sigma=sigma, barrier=spec, seed=21)
    bp = p.barrier
    assert bp.spec == spec and bp.approximate is False
    assert bp.survival_weight.shape == (400,) and bp.hit.shape == (400,) and bp.hit.dtype == bool
    w = _oracle_weight(p, spec)
    assert np.any((w > 0.01) & (w < 0.99)), "case exercises partial survival"
    assert_close(bp.survival_weight, w, rtol=1e-12, atol=1e-13, label="survival weight")
    assert np.all((bp.survival_weight >= 0) & (bp.survival_weight <= 1))
    # a grid point on the knocked side kills the path (weight 0) and is always a hit
    t = p.times
    if model == "abm":
        H = spec.level + spec.growth * t
        grid = (p.paths <= H) if spec.side == "down" else (p.paths >= H)
    else:
        H = spec.level * np.exp(spec.growth * t)
        grid = (p.paths <= H) if spec.side == "down" else (p.paths >= H)
    grid_hit = grid.any(axis=1)
    assert grid_hit.any()
    assert np.all(bp.hit[grid_hit])
    assert_close(bp.survival_weight[grid_hit], 0.0, atol=1e-300)
    assert not np.all(bp.hit[~grid_hit]) and np.any(bp.hit[~grid_hit])   # bridge-only hits occur


@pytest.mark.invariant
def test_discrete_monitoring_is_grid_only():
    spec = pe.BarrierSpec(level=90.0, side="down", bridge=False)
    p = pe.simulate_paths(100.0, 1.0, 12, 400, mu=0.05, sigma=0.25, barrier=spec, seed=22)
    grid_hit = (p.paths <= 90.0).any(axis=1)
    assert np.array_equal(p.barrier.hit, grid_hit)
    assert_close(p.barrier.survival_weight, (~grid_hit).astype(float), rtol=1e-15, atol=1e-300)


@pytest.mark.invariant
def test_initial_point_on_the_knocked_side_is_a_hit():
    for bridge in (True, False):
        spec = pe.BarrierSpec(level=100.0, side="down", bridge=bridge)   # S0 = H(0): knocked
        p = pe.simulate_paths(100.0, 1.0, 4, 10, mu=0.0, sigma=0.2, barrier=spec, seed=1)
        assert np.all(p.barrier.hit)
        assert_close(p.barrier.survival_weight, 0.0, atol=1e-300)


@pytest.mark.invariant
def test_zero_volatility_bridge_never_crosses_between_grid_points():
    above = pe.simulate_paths(100.0, 1.0, 4, 3, mu=0.0, sigma=0.0,
                              barrier=pe.BarrierSpec(level=99.0, side="down"))
    assert not np.any(above.barrier.hit)
    assert_close(above.barrier.survival_weight, 1.0, rtol=1e-15)
    falling = pe.simulate_paths(100.0, 1.0, 4, 3, mu=-0.5, sigma=0.0,
                                barrier=pe.BarrierSpec(level=70.0, side="down"))
    assert np.all(falling.barrier.hit)                         # 100 e^{-0.5} = 60.65 < 70
    assert_close(falling.barrier.survival_weight, 0.0, atol=1e-300)


def test_merton_bridge_is_flagged_approximate():
    spec = pe.BarrierSpec(level=90.0, side="down")
    m = pe.simulate_paths(100.0, 1.0, 4, 10, model="merton", mu=0.0, sigma=0.2, lam=0.5, mu_j=-0.05,
                          delta=0.15, barrier=spec, seed=2)
    assert m.barrier.approximate is True
    assert "bridge_approximate_with_jumps" in m.diagnostics["flags"]
    disc = pe.simulate_paths(100.0, 1.0, 4, 10, model="merton", mu=0.0, sigma=0.2, lam=0.5,
                             mu_j=-0.05, delta=0.15, barrier=pe.BarrierSpec(level=90.0, side="down",
                                                                            bridge=False), seed=2)
    assert disc.barrier.approximate is False
    assert "bridge_approximate_with_jumps" not in disc.diagnostics["flags"]
    for model in ("gbm", "abm"):
        p = pe.simulate_paths(100.0, 1.0, 4, 10, model=model, mu=0.0, sigma=0.2, barrier=spec, seed=2)
        assert p.barrier.approximate is False
        assert "bridge_approximate_with_jumps" not in p.diagnostics["flags"]


@pytest.mark.crossval
def test_gbm_barrier_touch_probabilities():
    """ln S is ABM with drift mu - sigma^2/2, so the GBM touch probability of a log-linear barrier
    is the oracle's ABM reflection formula on the log (up: c = ln(H0/S0); down: by symmetry);
    bridge-weighted, n 8, 1e5 paths, z <= z_B(2)."""
    S0, mu, sigma, T = 100.0, 0.06, 0.3, 1.0
    nu = mu - 0.5 * sigma**2
    up = pe.BarrierSpec(level=115.0, side="up")
    down = pe.BarrierSpec(level=85.0, side="down", growth=0.1)
    truth = [O.abm_touch_prob_up(0.0, math.log(115.0 / S0), nu, sigma, T),
             O.abm_touch_prob_up(0.0, math.log(S0 / 85.0), -(nu - 0.1), sigma, T)]
    seeds = independent_seeds(2, base=BASE + 1)
    est = [pe.path_expectation(lambda b: 1.0 - b.barrier.survival_weight, S0, T, 8, 100_000, mu=mu,
                               sigma=sigma, barrier=spec, seed=s) for spec, s in zip((up, down), seeds)]
    assert_mc_within([e.mean for e in est], [e.stderr for e in est], truth, n_tests=2,
                     label="GBM touch probability")


@pytest.mark.crossval
def test_bridge_down_and_out_call_g26():
    """Continuously monitored DOC (S = K = 100, H 90, T 1, r .05, q .02, sigma .25) =
    8.13881055 (Reiner-Rubinstein; vanilla 11.12376193); n 12, 2e5 paths, weighted and sampled,
    z <= z_B(2)."""
    g = O.GOLDENS["G26"].values
    truth = O.doc_reiner_rubinstein(**DOC)
    assert_close([truth, O.bs(100.0, 100.0, 1.0, 0.05, 0.25, 0.02)], [g["doc_continuous"], g["vanilla"]],
                 rtol=1e-12)
    seeds = independent_seeds(2, base=BASE + 2)
    res = [pe.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, 0.02, H=90.0, n_steps=12,
                                n_paths=200_000, estimator=est, seed=s)
           for est, s in zip(("weighted", "sampled"), seeds)]
    assert_mc_within([r.price for r in res], [r.stderr for r in res], [truth, truth], n_tests=2,
                     label="bridge DOC")
    assert res[1].stderr > res[0].stderr               # sampling the hit adds variance
    for r, est in zip(res, ("weighted", "sampled")):
        assert r.measure == "Q" and r.model_id == f"paths:knock_out_call:bridge:{est}"
        assert isinstance(r.price, float) and isinstance(r.stderr, float) and r.greeks is None


@pytest.mark.crossval
def test_discrete_monitoring_down_and_out_call_g26():
    """Grid-only monitoring at n 12 (about 9.579 +/- 0.039) lies far above the continuous price
    (> 10 SE) and agrees with the BGK shifted-barrier value 9.574008 ([H], informational) within
    the MC band plus BGK's 1% approximation budget (``abs_floor`` = 1% of BGK, in quadrature with
    the SE: at 2e5 paths a bare 1% band is only about 2.4 SE, so it would fail on noise alone; an
    independent 2e6-path simulation gives 9.5693 +/- 0.0123)."""
    g = O.GOLDENS["G26"].values
    cont = O.doc_reiner_rubinstein(**DOC)
    bgk = O.doc_bgk(100.0, 100.0, 90.0, 1.0, 0.05, 0.02, 0.25, 12)
    assert_close(bgk, g["bgk"][12], rtol=1e-12)
    (seed,) = independent_seeds(1, base=BASE + 3)
    r = pe.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, 0.02, H=90.0, n_steps=12, n_paths=200_000,
                             bridge=False, seed=seed)
    assert r.model_id == "paths:knock_out_call:discrete:weighted"
    assert (r.price - cont) / r.stderr > 10.0
    assert_mc_within(r.price, r.stderr, bgk, n_tests=1, abs_floor=0.01 * bgk,
                     label="discrete DOC vs BGK [H]")


def test_knock_out_call_mc_diagnostics_and_flags():
    r = pe.knock_out_call_mc(100.0, 100.0, 0.5, 0.03, 0.2, 0.0, H=95.0, n_steps=6, n_paths=1000, seed=3)
    d = r.diagnostics
    for key in ("seed", "seed_drawn", "n_paths", "n_samples", "n_steps", "monitoring", "estimator",
                "barrier", "scheme", "batch_size", "n_batches", "flags", "mu"):
        assert key in d, key
    assert d["seed"] == 3 and d["scheme"] == "exact_log_euler"
    assert_close(d["mu"], 0.03 - 0.0, rtol=1e-15, atol=1e-300)
    assert "knocked_out" not in d["flags"]
    # spot on or below the barrier: already knocked out, price 0 with a flag
    k = pe.knock_out_call_mc(90.0, 100.0, 0.5, 0.03, 0.2, 0.0, H=95.0, n_steps=6, n_paths=100, seed=3)
    assert_close([k.price, k.stderr], [0.0, 0.0], atol=1e-300)
    assert "knocked_out" in k.diagnostics["flags"]
    # an up-and-out call is cheaper than the vanilla and positive
    u = pe.knock_out_call_mc(100.0, 100.0, 0.5, 0.03, 0.2, 0.0, H=130.0, side="up", n_steps=12,
                             n_paths=20_000, seed=4)
    assert 0.0 < u.price < O.bs(100.0, 100.0, 0.5, 0.03, 0.2)


@pytest.mark.parametrize("estimator", ["weighted", "sampled"])
def test_knock_out_call_mc_antithetic(estimator):
    (seed,) = independent_seeds(1, base=BASE + 4 + (estimator == "sampled"))
    r = pe.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, 0.02, H=90.0, n_steps=12, n_paths=100_000,
                             antithetic=True, estimator=estimator, seed=seed)
    assert r.diagnostics["n_samples"] == 50_000 and r.diagnostics["antithetic"] is True
    assert_mc_within(r.price, r.stderr, O.doc_reiner_rubinstein(**DOC), n_tests=2,
                     label=f"antithetic DOC {estimator}")
