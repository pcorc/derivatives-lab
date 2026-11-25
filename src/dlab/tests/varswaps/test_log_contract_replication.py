"""``log_contract_replication``: static short log contract + dynamic 2/(T·S_t) shares (contract §5; VS.C10).

Targets (ERRATA VS-07): against the swap's discrete realized variance (1/T)Σx² the replication error
is O(Δt); against the continuous QV target σ² it is O(√Δt) (discrete-RV sampling noise). The exact rms
values are the oracle's Gauss-Hermite moments (G30). The pathwise identity
replicated − discrete_rv = (1/T)Σ[2(e^x − 1 − x) − x²] holds for any drift (VS-17 clarification).

Sources: Phase 5 interface contract §5.1, §5.2, Appendix A G30; SPEC_variance_swaps §3.5, §4 F4, §6.5,
§9; catalog VS.C10; ERRATA VS-07, VS-17 (and the §0.4 clarification).
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from dlab.data.synthetic import gbm_paths
from dlab.models.paths import simulate_paths
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import BASE_SEED, assert_close, assert_mc_within, loglog_slope
from dlab.varswaps.hedging_sim import LogContractReplication, log_contract_replication

EPS = float(np.finfo(float).eps)
G30 = O.GOLDENS["G30"].values
NS = (12, 52, 252)
DRIFTS = (0.0, 0.4, -0.6)


def _rng(k: int) -> np.random.Generator:
    """A fresh Generator for Monte Carlo test cell ``k`` (review finding R2-VS-08): a new
    ``SeedSequence(BASE_SEED, spawn_key=(k,))`` per call, whose stream equals child k of the former
    module-level ``independent_seeds(len(NS) + 3)``; nothing is shared between cells, so draws never
    depend on test order or selection. Cells: 0-2 the G30 runs, 3 / 6 / 7 the three drifts of the
    pathwise identity, 4 the forward-adjusted run, 5 the Merton run."""
    return np.random.default_rng(np.random.SeedSequence(BASE_SEED, spawn_key=(k,)))


@pytest.fixture(scope="module")
def g30_runs():
    """σ .2, T 1, Q drift (μ = 0 = r − q), 2e4 paths per n (labelled "Q": the identity is pathwise)."""
    return {n: log_contract_replication(gbm_paths(100.0, 0.0, 0.2, n, 1.0 / n, 20_000, seed=_rng(j),
                                                  measure="Q"), 1.0)
            for j, n in enumerate(NS)}


def test_g30_rms_vs_discrete_rv_is_first_order(g30_runs):
    rms = [g30_runs[n].rms_vs_rv for n in NS]
    for n, v in zip(NS, rms):
        exact = O.log_contract_rms(0.2, 1.0, n)["rms_vs_rv"]
        assert_close(exact, G30["rms_vs_rv"][n], rtol=1e-12, label=f"oracle G30 n={n}")
        assert abs(v / exact - 1.0) < 0.10, (n, v, exact)
    slope = loglog_slope([1.0 / n for n in NS], rms)
    assert abs(slope - 1.0) <= 0.1, slope


def test_g30_rms_vs_sigma2_is_half_order(g30_runs):
    rms = [g30_runs[n].rms_vs_sigma2 for n in NS]
    for n, v in zip(NS, rms):
        exact = O.log_contract_rms(0.2, 1.0, n)["rms_vs_sigma2"]
        assert_close(exact, G30["rms_vs_sigma2"][n], rtol=1e-12, label=f"oracle G30 n={n}")
        assert abs(v / exact - 1.0) < 0.10, (n, v, exact)
    slope = loglog_slope([1.0 / n for n in NS], rms)
    assert abs(slope - 0.5) <= 0.05, slope


def test_fields_and_label_pass_through(g30_runs):
    res = g30_runs[12]
    assert isinstance(res, LogContractReplication)
    assert res.measure == "Q" and res.forward_adjusted is False
    assert_close(res.target_sigma2, 0.04, rtol=1e-15, label="target = paths' sigma^2")
    assert_close(res.error_vs_sigma2, res.replicated - res.target_sigma2, rtol=1e-15, atol=1e-18,
                 label="err vs s2")
    assert_close(res.error_vs_rv, res.replicated - res.discrete_rv, rtol=1e-15, atol=1e-18,
                 label="err vs rv")
    assert_close(res.rms_vs_rv, math.sqrt(np.mean(res.error_vs_rv**2)), rtol=1e-14, label="rms")
    assert isinstance(res.rms_vs_rv, float) and isinstance(res.target_sigma2, float)
    assert {"replicated", "discrete_rv", "target_sigma2", "error_vs_rv", "error_vs_sigma2",
            "rms_vs_rv", "rms_vs_sigma2"} <= set(res.units)
    assert "rms_vs_rv" in res.diagnostics["targets"] and "rms_vs_sigma2" in res.diagnostics["targets"]
    for name in ("replicated", "discrete_rv", "error_vs_rv", "error_vs_sigma2"):
        assert getattr(res, name).shape == (20_000,) and not getattr(res, name).flags.writeable


# --------------------------------------------------------------------------------------------- identity
@pytest.mark.invariant
@pytest.mark.parametrize("mu", DRIFTS)
def test_pathwise_identity_any_drift(mu):
    """replicated − discrete_rv = (1/T)Σ[2(e^x − 1 − x) − x²] per path (RHS with expm1), atol
    8·eps·(2/T)·(Σ|R| + |ln(S_T/S_0)| + Σx²); no rtol (the RHS is O(Σx³))."""
    T, n = 0.5, 63
    p = gbm_paths(100.0, mu, 0.35, n, T / n, 2000, seed=_rng((3, 6, 7)[DRIFTS.index(mu)]))
    res = log_contract_replication(p, T)
    x = np.diff(np.log(p.paths), axis=1)
    R = np.diff(p.paths, axis=1) / p.paths[:, :-1]
    rhs = np.sum(2.0 * (np.expm1(x) - x) - x * x, axis=1) / T
    tol = 8.0 * EPS * (2.0 / T) * (np.sum(np.abs(R), axis=1) + np.abs(np.log(p.paths[:, -1] / p.paths[:, 0]))
                                   + np.sum(x * x, axis=1))
    assert np.all(np.abs((res.replicated - res.discrete_rv) - rhs) <= tol)
    assert_close(res.discrete_rv, np.sum(x * x, axis=1) / T, rtol=1e-14, label="discrete RV")
    assert res.measure == "P"


@pytest.mark.invariant
def test_forward_adjusted_identity_and_rms():
    """Forward-adjusted variant: F_t = S_t e^{(r−q)(T−t)}; replicated_F − discrete_rv =
    (1/T)Σ[2(e^{x'} − 1 − x') − x²], x' = x − (r − q)Δt; rms vs the oracle at μ = r − q."""
    r, q, T, n = 0.05, 0.02, 1.0, 52
    p = gbm_paths(100.0, r - q, 0.2, n, T / n, 20_000, seed=_rng(4), measure="Q")
    res = log_contract_replication(p, T, forward_adjusted=True, r=r, q=q)
    assert res.forward_adjusted is True
    x = np.diff(np.log(p.paths), axis=1)
    xp = x - (r - q) * (T / n)
    rhs = np.sum(2.0 * (np.expm1(xp) - xp) - x * x, axis=1) / T
    assert_close(res.replicated - res.discrete_rv, rhs, atol=1e-12, label="forward identity")
    exact = O.log_contract_rms(0.2, T, n, mu=r - q, r=r, q=q, forward_adjusted=True)["rms_vs_rv"]
    assert abs(res.rms_vs_rv / exact - 1.0) < 0.10, (res.rms_vs_rv, exact)
    assert res.diagnostics["r"] is not None and res.diagnostics["q"] is not None


# --------------------------------------------------------------------------------------------- engine paths
def test_wiring_simulated_gbm_paths_equal_gbm_paths_input():
    """A ``models.paths.SimulatedPaths`` GBM set gives the same replication as the ``GBMPaths`` with
    the same draws (contract V3)."""
    T, n, P = 1.0, 24, 500
    a = log_contract_replication(simulate_paths(100.0, T, n, P, mu=0.07, sigma=0.25, seed=5), T)
    b = log_contract_replication(gbm_paths(100.0, 0.07, 0.25, n, T / n, P, seed=5), T)
    for name in ("replicated", "discrete_rv", "error_vs_rv", "error_vs_sigma2"):
        assert_close(getattr(a, name), getattr(b, name), rtol=1e-15, atol=1e-18, label=name)
    assert a.diagnostics["model"] == "gbm"


@pytest.mark.invariant
def test_merton_paths_identity_label_and_jump_bias():
    """Merton Q paths (``simulate_paths(model="merton")``, label "Q-model:merton" passed through):
    the pathwise identity still holds (it is algebra on each path), target_sigma2 is the diffusive σ²
    and the log contract misses the jump part of QV: E[replicated − discrete_rv] per year is
    (2/T)·n·expm1(μΔt) − 2c − E[Σx²]/T, c = μ − σ²/2 − λ(m − 1 − μ_J) (exact in-test closed form;
    E[e^x] = e^{μΔt}, E[x] = cΔt), whose Δt → 0 limit is the VS-09 bias strip − E[QV]/T (< 0 here)."""
    sig, lam, mu_j, delta, r, q = 0.2, 0.5, -0.05, 0.15, 0.03, 0.01
    T, n, P = 0.5, 26, 20_000
    mu = r - q
    p = simulate_paths(100.0, T, n, P, model="merton", mu=mu, sigma=sig, lam=lam, mu_j=mu_j,
                       delta=delta, measure="Q-model:merton", r=r, q=q, seed=_rng(5))
    res = log_contract_replication(p, T)
    assert res.measure == "Q-model:merton" and res.diagnostics["model"] == "merton"
    assert "jumps_note" in res.diagnostics
    assert_close(res.target_sigma2, sig**2, rtol=1e-15, label="diffusive sigma^2")
    x = np.diff(np.log(p.paths), axis=1)
    R = np.diff(p.paths, axis=1) / p.paths[:, :-1]
    rhs = np.sum(2.0 * (np.expm1(x) - x) - x * x, axis=1) / T
    tol = 8.0 * EPS * (2.0 / T) * (np.sum(np.abs(R), axis=1) + np.abs(np.log(p.paths[:, -1] / p.paths[:, 0]))
                                   + np.sum(x * x, axis=1))
    assert np.all(np.abs(res.error_vs_rv - rhs) <= tol)
    m = math.exp(mu_j + 0.5 * delta**2)
    c = mu - 0.5 * sig**2 - lam * (m - 1.0 - mu_j)
    dt = T / n
    exact = 2.0 / T * n * math.expm1(mu * dt) - 2.0 * c - O.merton_discrete_rv(mu, sig, lam, mu_j, delta, T, n)
    err = res.error_vs_rv
    assert_mc_within(float(np.mean(err)), float(np.std(err, ddof=1) / math.sqrt(P)), exact, n_tests=1,
                     label="E[replicated - discrete_rv] under Merton jumps")
    bias = O.merton_strip_variance(sig, lam, mu_j, delta) - (sig**2 + lam * (mu_j**2 + delta**2))
    assert exact < 0.0 and bias < 0.0 and abs(exact - bias) < 0.05 * abs(bias), (exact, bias)


# --------------------------------------------------------------------------------------------- refusals
def test_abm_simulated_paths_are_refused():
    abm = simulate_paths(100.0, 1.0, 4, 20, model="abm", mu=0.0, sigma=1.0, seed=2)
    with pytest.raises(ValueError, match="paths"):
        log_contract_replication(abm, float(abm.times[-1]))


def test_forward_adjusted_requires_r_and_q_and_refuses_them_otherwise():
    p = gbm_paths(100.0, 0.0, 0.2, 4, 0.25, 5, seed=1)
    for kw, name in ((dict(q=0.0), "r"), (dict(r=0.0), "q"), ({}, "r")):
        with pytest.raises(ValueError, match=name):
            log_contract_replication(p, 1.0, forward_adjusted=True, **kw)
    for kw, name in ((dict(r=0.01), "r"), (dict(q=0.01), "q")):
        with pytest.raises(ValueError, match=name):
            log_contract_replication(p, 1.0, **kw)
    with pytest.raises(ValueError, match="r"):
        log_contract_replication(p, 1.0, forward_adjusted=True, r=math.inf, q=0.0)


def test_abm_and_bad_paths_are_refused():
    S = 100.0 + np.cumsum(np.ones((3, 5)), axis=1)
    base = dict(paths=S, times=np.linspace(0.0, 1.0, 5), measure="P", sigma=0.2, mu=0.0, dt=0.25,
                diagnostics={})
    with pytest.raises(ValueError, match="paths"):
        log_contract_replication(types.SimpleNamespace(**base, model="abm"), 1.0)
    with pytest.raises(ValueError, match="paths"):
        log_contract_replication(types.SimpleNamespace(**base, model="heston"), 1.0)
    bad = dict(base, paths=np.where(S > 102.5, -1.0, S))
    with pytest.raises(ValueError, match="paths"):
        log_contract_replication(types.SimpleNamespace(**bad), 1.0)
    with pytest.raises(ValueError, match="paths"):
        log_contract_replication(types.SimpleNamespace(**dict(base, paths=S[:, :1], times=np.zeros(1))), 1.0)
    with pytest.raises(ValueError, match="measure"):
        log_contract_replication(types.SimpleNamespace(**dict(base, measure="risk-neutral")), 1.0)
    with pytest.raises(ValueError, match="paths"):
        log_contract_replication(np.ones((3, 5)), 1.0)


@pytest.mark.parametrize("T", [0.5, 0.0, -1.0, math.inf, math.nan])
def test_T_must_be_the_path_span(T):
    p = gbm_paths(100.0, 0.0, 0.2, 4, 0.25, 5, seed=1)
    with pytest.raises(ValueError, match="T"):
        log_contract_replication(p, T)
