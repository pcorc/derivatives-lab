"""GBM paths of ``dlab.models.paths`` (contract §2; tiers T0, T2; catalog MS.C08, MS.C10).

Goldens come from ``dlab.tests._p5_oracle`` (closed forms: ``gbm_moments``, ``gbm_discrete_rv``;
Appendix A G25), never from the engine. The wiring tests compare with ``data.synthetic.gbm_paths``
(the same exact log-Euler arithmetic and the same draw order, contract V3), and with
``attribution.variance.hedged_pnl_ledger`` (duck-typed consumer).

MC cells use independent seeds and a Bonferroni z over the cells of each test (ERRATA ME-21).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.attribution.variance import hedged_pnl_ledger
from dlab.data.schemas import PriceSeries
from dlab.data.synthetic import gbm_paths
from dlab.models import paths as pe
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

BASE = 51_100


def _var_and_se(x: np.ndarray) -> tuple[float, float]:
    """Sample variance and its asymptotic SE sqrt((m4 - s^4)/n) (no normality assumed)."""
    d = x - x.mean()
    s2 = float(np.mean(d * d))
    m4 = float(np.mean(d**4))
    return s2 * x.size / (x.size - 1), math.sqrt((m4 - s2 * s2) / x.size)


@pytest.mark.crossval
def test_gbm_terminal_moments_g25():
    """E[S_t] = S0 e^{mu t} = 117.3510871 and Var ln S_t = sigma^2 t = 0.18 (S0 100, mu .08,
    sigma .3, t 2; 1e5 paths; z <= z_B(2))."""
    g = O.GOLDENS["G25"].values
    m = O.gbm_moments(100.0, 0.08, 0.3, 2.0)
    assert_close([m["mean"], m["var_log"]], [g["E_S_t"], g["var_log"]], rtol=1e-12)
    (seed,) = independent_seeds(1, base=BASE + 1)
    p = pe.simulate_paths(100.0, 2.0, 4, 100_000, mu=0.08, sigma=0.3, seed=seed)
    ST = p.paths[:, -1]
    v, v_se = _var_and_se(np.log(ST))
    assert_mc_within([ST.mean(), v], [ST.std(ddof=1) / math.sqrt(ST.size), v_se],
                     [m["mean"], m["var_log"]], n_tests=2, label="GBM terminal moments")


@pytest.mark.crossval
def test_gbm_discrete_realized_variance_g25():
    """E[sum x_k^2]/T = sigma^2 + (mu - sigma^2/2)^2 dt = 0.0400035714 (sigma .2, mu .05, T 1,
    n 252; 1e5 paths through path_expectation: no stored path array)."""
    target = O.gbm_discrete_rv(0.05, 0.2, 1.0, 252)
    assert_close(target, O.GOLDENS["G25"].values["discrete_rv"], rtol=1e-12)
    (seed,) = independent_seeds(1, base=BASE + 2)
    est = pe.path_expectation(lambda b: np.sum(b.log_returns() ** 2, axis=1) / 1.0,
                              100.0, 1.0, 252, 100_000, mu=0.05, sigma=0.2, seed=seed)
    assert est.n_paths == 100_000 and est.n_samples == 100_000
    assert_mc_within(est.mean, est.stderr, target, n_tests=1, label="GBM discrete RV")


@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("batch_size", [None, 6])
def test_wiring_simulate_paths_equals_synthetic_gbm_paths(antithetic, batch_size):
    """Same seed, same draw order (V3), same arithmetic: equal paths and times (rtol 1e-15)."""
    S0, mu, sigma, T, n, n_paths = 100.0, 0.07, 0.3, 0.75, 9, 30
    for seed in (0, 12345):
        a = pe.simulate_paths(S0, T, n, n_paths, mu=mu, sigma=sigma, seed=seed, antithetic=antithetic,
                              batch_size=batch_size)
        b = gbm_paths(S0, mu, sigma, n, T / n, n_paths, seed=seed, antithetic=antithetic)
        assert a.paths.shape == b.paths.shape == (n_paths, n + 1)
        assert_close(a.paths, b.paths, rtol=1e-15, label="paths")
        assert_close(a.times, b.times, rtol=1e-15, atol=1e-300, label="times")
        assert_close(a.dt, b.dt, rtol=1e-15)
        assert a.diagnostics["scheme"] == b.diagnostics["scheme"] == "exact_log_euler"


@pytest.mark.parametrize("model, kw", [
    ("gbm", {}), ("merton", {"lam": 0.5, "mu_j": -0.05, "delta": 0.15}),
])
def test_wiring_hedged_pnl_ledger_accepts_simulated_paths(model, kw):
    """The P3 ledger accepts a P-labelled SimulatedPaths (it reads .paths, .times, .measure); for
    GBM the ledger on SimulatedPaths equals the ledger on the identical GBMPaths."""
    T, n = 0.25, 20
    p = pe.simulate_paths(100.0, T, n, 64, model=model, mu=0.03, sigma=0.2, seed=3, **kw)
    led = hedged_pnl_ledger(p, K=100.0, T=T, r=0.01, q=0.0, sigma_implied=0.2)
    assert led.measure == "P" and led.pnl.shape == (64,)
    assert np.all(np.isfinite(led.pnl))
    assert led.diagnostics["seed"] == 3
    if model == "gbm":
        g = gbm_paths(100.0, 0.03, 0.2, n, T / n, 64, seed=3)
        ref = hedged_pnl_ledger(g, K=100.0, T=T, r=0.01, q=0.0, sigma_implied=0.2)
        assert_close(led.pnl, ref.pnl, rtol=1e-12, atol=1e-12, label="ledger pnl")


@pytest.mark.invariant
def test_gbm_zero_volatility_is_the_deterministic_drift_path():
    p = pe.simulate_paths(50.0, 2.0, 8, 3, mu=0.04, sigma=0.0)
    assert_close(p.paths, 50.0 * np.exp(0.04 * p.times)[None, :] * np.ones((3, 1)), rtol=1e-14)


def test_simulated_paths_fields_units_and_labels():
    p = pe.simulate_paths(100.0, 1.0, 5, 6, mu=0.05, sigma=0.2, seed=1)
    assert p.model == "gbm" and p.measure == "P" and p.barrier is None
    assert_close(p.dt, 0.2, rtol=1e-15)
    assert_close(p.times, 0.2 * np.arange(6), rtol=1e-15, atol=1e-300)
    assert_close(p.paths[:, 0], 100.0, rtol=1e-15)
    for name in ("lam", "mu_j", "delta"):
        assert math.isnan(getattr(p, name))
    for f in dataclasses.fields(p):
        v = getattr(p, f.name)
        numeric = isinstance(v, (float, int, np.ndarray)) and not isinstance(v, bool)
        if numeric:
            assert f.name in p.units, f"no units entry for {f.name}"
    assert not p.paths.flags.writeable and not p.times.flags.writeable
    with pytest.raises(TypeError):
        p.units["paths"] = "x"                               # read-only mapping
    with pytest.raises(TypeError):
        p.diagnostics["seed"] = 2
    for key in ("seed", "seed_drawn", "scheme", "antithetic", "batch_size", "n_batches", "streams",
                "drift", "flags", "r", "q"):
        assert key in p.diagnostics, key
    assert p.diagnostics["streams"] == ("root:diffusion", "spawn0:poisson", "spawn1:jump_normal",
                                        "spawn2:bridge_uniform")
    assert p.diagnostics["seed"] == 1 and p.diagnostics["seed_drawn"] is False
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.mu = 0.1                                           # frozen
    assert type(p).__eq__ is object.__eq__                  # eq=False (contract §0.5)


def test_path_methods():
    p = pe.simulate_paths(100.0, 1.0, 10, 4, mu=0.05, sigma=0.3, seed=2)
    lr = p.log_returns()
    assert lr.shape == (4, 10)
    assert_close(lr, np.log(p.paths[:, 1:] / p.paths[:, :-1]), rtol=1e-12, atol=1e-15)
    assert_close(p.increments(), p.paths[:, 1:] - p.paths[:, :-1], rtol=1e-15, atol=1e-13)
    mx, mn = p.running_max(), p.running_min()
    assert mx.shape == mn.shape == p.paths.shape
    assert np.all(mx >= p.paths) and np.all(mn <= p.paths)
    assert np.all(np.diff(mx, axis=1) >= 0) and np.all(np.diff(mn, axis=1) <= 0)
    assert_close(mx[:, -1], p.paths.max(axis=1), rtol=1e-15)
    assert_close(mn[:, -1], p.paths.min(axis=1), rtol=1e-15)
    ps = p.as_price_series(2, start=np.datetime64("2026-01-02T21:00"), step=np.timedelta64(1, "D"))
    assert isinstance(ps, PriceSeries) and ps.measure == "P" and ps.n == 11
    assert_close(ps.values, p.paths[2], rtol=1e-15)


def test_path_expectation_result_type():
    est = pe.path_expectation(lambda b: b.paths[:, -1], 100.0, 1.0, 3, 50, mu=0.05, sigma=0.2,
                              discount=math.exp(-0.05), seed=4)
    assert isinstance(est.mean, float) and isinstance(est.stderr, float)
    assert isinstance(est.n_paths, int) and isinstance(est.n_samples, int)
    assert est.measure == "P"
    for name in ("mean", "stderr", "n_paths", "n_samples"):
        assert name in est.units
    assert type(est).__eq__ is object.__eq__
    # the batch handed to the payoff is a SimulatedPaths of the same model and measure
    seen = []

    def payoff(b):
        seen.append(b)
        return b.paths[:, -1]

    pe.path_expectation(payoff, 100.0, 1.0, 3, 50, mu=0.05, sigma=0.2, batch_size=20)
    assert [b.paths.shape[0] for b in seen] == [20, 20, 10]
    assert all(isinstance(b, pe.SimulatedPaths) and b.measure == "P" for b in seen)
