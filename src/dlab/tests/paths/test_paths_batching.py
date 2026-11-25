"""Batching, streaming and replay of ``dlab.models.paths`` (contract §2, V3, R3; tier T0).

V3: one root generator from ``make_rng(seed)`` feeds the diffusion normals in path order (as
``data.synthetic.gbm_paths``); one ``spawn(3)`` gives the Poisson, jump-normal and bridge-uniform
streams, drawn per batch with shape (b, n_steps) or (b_pairs, 2, n_steps) under antithetic
sampling. Every result is therefore independent of ``batch_size`` (paths rtol 1e-15 atol 0;
PathEstimate mean / SE rtol 1e-12, the Chan merge reassociates sums). ``seed=None`` draws and records
entropy; ``seed=diagnostics["seed"]`` replays.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab._util.rng import DEFAULT_SEED
from dlab.models import paths as pe
from dlab.tests._helpers import assert_close

MODELS = {
    "gbm": dict(model="gbm", S0=100.0, mu=0.05, sigma=0.3),
    "merton": dict(model="merton", S0=100.0, mu=0.0, sigma=0.2, lam=2.0, mu_j=-0.05, delta=0.15),
    "abm": dict(model="abm", S0=0.0, mu=0.1, sigma=1.0),
}
BARRIERS = {
    "gbm": pe.BarrierSpec(level=85.0, side="down", growth=0.05),
    "merton": pe.BarrierSpec(level=115.0, side="up"),
    "abm": pe.BarrierSpec(level=-0.8, side="down", growth=0.2),
}


def _sim(model, *, n_paths, n_steps=12, T=1.0, **kw):
    p = dict(MODELS[model])
    return pe.simulate_paths(p.pop("S0"), T, n_steps, n_paths, **p, **kw)


@pytest.mark.invariant
@pytest.mark.parametrize("model", ["gbm", "merton", "abm"])
@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("bridge", [None, True, False])
def test_paths_do_not_depend_on_batch_size(model, antithetic, bridge):
    barrier = None if bridge is None else pe.BarrierSpec(
        level=BARRIERS[model].level, side=BARRIERS[model].side, growth=BARRIERS[model].growth,
        bridge=bridge)
    runs = [_sim(model, n_paths=6000, antithetic=antithetic, barrier=barrier, seed=77, batch_size=b)
            for b in (None, 1000, 4096)]
    assert [r.diagnostics["n_batches"] for r in runs] == [1, 6, 2]
    for r in runs[1:]:
        assert_close(r.paths, runs[0].paths, rtol=1e-15, label="paths")
        if barrier is not None:
            assert_close(r.barrier.survival_weight, runs[0].barrier.survival_weight, rtol=1e-15,
                         atol=1e-300, label="survival weight")
            assert np.array_equal(r.barrier.hit, runs[0].barrier.hit)
    if barrier is not None:
        assert 0.02 < runs[0].barrier.hit.mean() < 0.98


@pytest.mark.invariant
@pytest.mark.parametrize("model", ["gbm", "merton"])
@pytest.mark.parametrize("antithetic", [False, True])
def test_path_expectation_does_not_depend_on_batch_size(model, antithetic):
    p = dict(MODELS[model])
    S0 = p.pop("S0")
    spec = BARRIERS[model]

    def payoff(b):
        return np.maximum(b.paths[:, -1] - 100.0, 0.0) * b.barrier.survival_weight

    est = [pe.path_expectation(payoff, S0, 1.0, 12, 6000, **p, barrier=spec, antithetic=antithetic,
                               seed=5, batch_size=b) for b in (None, 1000, 4096)]
    for e in est[1:]:
        assert_close([e.mean, e.stderr], [est[0].mean, est[0].stderr], rtol=1e-12)
        assert e.n_paths == 6000 and e.n_samples == (3000 if antithetic else 6000)
    # the streamed estimate equals the two-pass estimate on the stored paths
    full = pe.simulate_paths(S0, 1.0, 12, 6000, **p, barrier=spec, antithetic=antithetic, seed=5)
    x = payoff(full)
    if antithetic:
        x = 0.5 * (x[:3000] + x[3000:])
    assert_close([est[0].mean, est[0].stderr], [x.mean(), x.std(ddof=1) / np.sqrt(x.size)], rtol=1e-12)


@pytest.mark.invariant
def test_antithetic_default_batch_n_steps_126():
    """Contract row: n_steps 126 with antithetic sampling and batch_size None runs, the batch is
    even and the paths equal batch_size 1000. (The contract's '2**22 // 127 = 33025 is odd' is an
    arithmetic slip: 2**22 // 127 = 33026, already even; the odd case is tested below.)"""
    assert pe.DEFAULT_BATCH_CELLS == 2**22
    assert 2**22 // 127 == 33026
    n_paths = 2 * 33026 + 2
    a = _sim("gbm", n_paths=n_paths, n_steps=126, T=0.5, antithetic=True, seed=8)
    assert a.diagnostics["batch_size"] == 33026 and a.diagnostics["n_batches"] == 3
    b = _sim("gbm", n_paths=n_paths, n_steps=126, T=0.5, antithetic=True, seed=8, batch_size=1000)
    assert_close(a.paths, b.paths, rtol=1e-15)


@pytest.mark.invariant
def test_antithetic_default_batch_rounds_an_odd_default_down():
    """n_steps 1001: 2**22 // 1002 = 4185 is odd, so the antithetic default batch is 4184 rows
    (2092 whole pairs) and the paths equal batch_size 1000; plain sampling keeps 4185."""
    assert 2**22 // 1002 == 4185
    n_paths = 2 * 4184 + 2
    a = _sim("gbm", n_paths=n_paths, n_steps=1001, T=1.0, antithetic=True, seed=8)
    assert a.diagnostics["batch_size"] == 4184 and a.diagnostics["n_batches"] == 3
    b = _sim("gbm", n_paths=n_paths, n_steps=1001, T=1.0, antithetic=True, seed=8, batch_size=1000)
    assert_close(a.paths, b.paths, rtol=1e-15)
    seen = []
    pe.path_expectation(lambda bt: seen.append(bt.paths.shape[0]) or bt.paths[:, -1], 100.0, 1.0, 1001,
                        4186, mu=0.05, sigma=0.3, antithetic=True, seed=8)
    assert seen == [4184, 2]                                # whole pairs per default batch
    plain = []
    pe.path_expectation(lambda bt: plain.append(bt.paths.shape[0]) or bt.paths[:, -1], 100.0, 1.0, 1001,
                        4186, mu=0.05, sigma=0.3, seed=8)
    assert plain == [4185, 1]                               # plain sampling keeps the odd default
    small = _sim("gbm", n_paths=10, n_steps=1001, T=1.0, seed=8)
    assert small.diagnostics["batch_size"] == 10            # one batch: min(default, n_paths)


def test_default_batch_rows_formula():
    """Default batch rows = max(2, DEFAULT_BATCH_CELLS // (n_steps + 1)) (even under antithetic)."""
    n_steps = 2**21                                         # 2**22 // (2**21 + 1) = 1 -> max(2, 1) = 2
    p = pe.simulate_paths(100.0, 1.0, 1, 5, mu=0.0, sigma=0.2)
    assert p.diagnostics["batch_size"] == 5
    seen = []
    pe.path_expectation(lambda bt: seen.append(bt.paths.shape[0]) or bt.paths[:, -1], 100.0, 1.0,
                        n_steps, 3, mu=0.0, sigma=0.0)
    assert seen == [2, 1]


@pytest.mark.invariant
@pytest.mark.parametrize("fn", ["simulate_paths", "path_expectation", "knock_out_call_mc"])
def test_seed_none_records_entropy_and_replays(fn):
    if fn == "simulate_paths":
        def run(seed):
            r = _sim("merton", n_paths=50, seed=seed, barrier=BARRIERS["merton"])
            return r.diagnostics, np.concatenate([r.paths.ravel(), r.barrier.survival_weight])
    elif fn == "path_expectation":
        def run(seed):
            r = pe.path_expectation(lambda b: b.paths[:, -1], 100.0, 1.0, 4, 50, mu=0.0, sigma=0.2,
                                    seed=seed)
            return r.diagnostics, np.array([r.mean, r.stderr])
    else:
        def run(seed):
            r = pe.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, 0.0, H=90.0, n_steps=4,
                                     n_paths=50, estimator="sampled", seed=seed)
            return r.diagnostics, np.array([r.price, r.stderr])
    d1, v1 = run(None)
    assert d1["seed_drawn"] is True and isinstance(d1["seed"], int)
    d2, v2 = run(d1["seed"])
    assert d2["seed_drawn"] is False and d2["seed"] == d1["seed"]
    assert_close(v2, v1, rtol=1e-15, atol=1e-300)
    d0, v0 = run(DEFAULT_SEED)
    d0b, v0b = run(0)
    assert d0["seed"] == 0 == DEFAULT_SEED
    assert_close(v0b, v0, rtol=1e-15, atol=1e-300)


def test_default_seed_is_zero():
    a = pe.simulate_paths(100.0, 1.0, 3, 4, mu=0.0, sigma=0.2)
    b = pe.simulate_paths(100.0, 1.0, 3, 4, mu=0.0, sigma=0.2, seed=0)
    assert a.diagnostics["seed"] == 0 and a.diagnostics["seed_drawn"] is False
    assert_close(a.paths, b.paths, rtol=1e-15)
    e = pe.path_expectation(lambda bt: bt.paths[:, -1], 100.0, 1.0, 3, 4, mu=0.0, sigma=0.2)
    assert e.diagnostics["seed"] == 0
    k = pe.knock_out_call_mc(100.0, 100.0, 1.0, 0.0, 0.2, H=90.0, n_steps=3, n_paths=4)
    assert k.diagnostics["seed"] == 0


def test_generator_seed_is_used_in_place():
    g = np.random.default_rng(np.random.SeedSequence(31).spawn(1)[0])
    p = _sim("gbm", n_paths=10, seed=g)
    assert p.diagnostics["seed"] == "generator"
    q = _sim("gbm", n_paths=10, seed=g)                     # the generator advanced: new paths
    assert not np.allclose(p.paths[:, -1], q.paths[:, -1])


def test_streams_and_batch_diagnostics_are_recorded():
    p = _sim("merton", n_paths=100, seed=1, batch_size=30, barrier=BARRIERS["merton"])
    d = p.diagnostics
    assert d["batch_size"] == 30 and d["n_batches"] == 4
    assert d["streams"] == ("root:diffusion", "spawn0:poisson", "spawn1:jump_normal",
                            "spawn2:bridge_uniform")
    assert d["antithetic"] is False


@pytest.mark.invariant
def test_jump_and_bridge_streams_are_separate_from_the_diffusion():
    """Changing lam (which changes the Poisson draws) or adding a barrier (bridge uniforms) does not
    change the diffusion normals: with mu_J = delta = 0 every lam gives the GBM paths."""
    g = _sim("gbm", n_paths=30, seed=4)
    with_barrier = _sim("gbm", n_paths=30, seed=4, barrier=BARRIERS["gbm"])
    assert_close(with_barrier.paths, g.paths, rtol=1e-15)
    for lam in (0.3, 5.0):
        m = pe.simulate_paths(100.0, 1.0, 12, 30, model="merton", mu=0.05, sigma=0.3, lam=lam,
                              mu_j=0.0, delta=0.0, seed=4)
        assert_close(m.paths, g.paths, rtol=1e-15)
