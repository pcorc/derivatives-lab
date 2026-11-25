"""``option_hedge_sim``: the P3 hedged-P&L ledger on P-labelled GBM and Merton paths with explicit drift
(contract §5).

The Monte Carlo targets are the oracle's exact E^P[accumulator] (``_p5_oracle.expected_accumulator``,
Appendix A G28), never the library's own benchmark. Wiring checks replay the same paths with
``dlab.models.paths.simulate_paths`` and ``dlab.data.synthetic.gbm_paths`` (same seed; contract V3)
and recompute the ledger and the gamma / allowance split with the oracle's own BSM and ledger.

Sources: Phase 5 interface contract §0.3 V2, V3, V14, §5.1, §5.2; SPEC_variance_swaps §3.5, §6.5, §9;
catalog VS.C09, GP.C11; ERRATA VS-06, VS-15 (§0.4 clarification), GV-14.
"""
from __future__ import annotations

import math
import types
from collections.abc import Mapping

import numpy as np
import pytest

from dlab.attribution.variance import hedged_pnl_ledger
from dlab.data.synthetic import gbm_paths
from dlab.models.paths import simulate_paths
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import BASE_SEED, assert_close, assert_mc_within, bonferroni_z
from dlab.varswaps import hedging_sim as hs
from dlab.varswaps.hedging_sim import (
    HedgeSimResult,
    continuous_accumulator,
    expected_accumulator,
    hedge_error_study,
    log_contract_replication,
    option_hedge_sim,
)

S0, K, T, SIG_I, N_STEPS = 100.0, 100.0, 0.25, 0.2, 252
G28 = O.GOLDENS["G28"].values


def _rng(k: int) -> np.random.Generator:
    """A fresh Generator for Monte Carlo test cell ``k`` (review finding R2-VS-08): a new
    ``SeedSequence(BASE_SEED, spawn_key=(k,))`` per call, whose stream equals child k of the former
    module-level ``independent_seeds(5)``; nothing is shared between cells, so draws never depend on
    test order or selection. Cells: 0-4 the five E[acc] cases, 5 the decomposition test."""
    return np.random.default_rng(np.random.SeedSequence(BASE_SEED, spawn_key=(k,)))


def _sim(case, *, n_paths, seed, **kw):
    sr, mu, r, q = case
    args = dict(mu=mu, sigma_real=sr, n_steps=N_STEPS, n_paths=n_paths, seed=seed)
    args.update(kw)
    return option_hedge_sim(S0, K, T, r, q, SIG_I, **args)


# --------------------------------------------------------------------------------------------- MC vs E[acc]
@pytest.mark.parametrize("i", [
    0, pytest.param(1, marks=pytest.mark.slow), pytest.param(2, marks=pytest.mark.slow), 3,
    pytest.param(4, marks=pytest.mark.slow),
])
def test_ledger_accumulator_mean_matches_expected_accumulator(i):
    """Accumulator mean vs the exact E[acc] (z within the Bonferroni band over the 5 cases), and the
    hedged P&L mean within z_B·SE + 6e-3 (the pnl − accumulator discretization difference measured
    −3.5e-4 … −3.4e-3 at n 252)."""
    case = O.HEDGE_CASES[i]
    sr, mu, r, q = case
    res = _sim(case, n_paths=20_000, seed=_rng(i))
    truth = O.expected_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=N_STEPS)
    led = res.ledger
    assert_mc_within(led.mean["accumulator"], led.stderr["accumulator"], truth, n_tests=5,
                     label=f"accumulator case {i + 1}")
    zb = bonferroni_z(5)
    assert abs(led.mean["pnl"] - truth) <= zb * led.stderr["pnl"] + 6e-3, (led.mean["pnl"], truth)
    # the result's benchmark and z are consistent with its own fields
    assert_close(res.expected_accumulator, G28["discrete"][i], rtol=1e-10, label="benchmark")
    assert_close(res.continuous_accumulator, G28["continuous"][i], rtol=1e-8, label="continuous")
    z = (led.mean["accumulator"] - res.expected_accumulator) / led.stderr["accumulator"]
    assert_close(res.accumulator_z, z, rtol=1e-12, label="accumulator_z")


def test_wiring_benchmarks_equal_the_expectation_functions():
    sr, mu, r, q = O.HEDGE_CASES[4]
    res = _sim(O.HEDGE_CASES[4], n_paths=200, seed=3, n_steps=52, discount="pv", N=-1.0)
    ea = expected_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=52, N=-1.0,
                              discount="pv")
    ca = continuous_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr, N=-1.0, discount="pv")
    assert_close(res.expected_accumulator, ea.value, rtol=1e-15, label="E[acc] wiring")
    assert_close(res.continuous_accumulator, ca.value, rtol=1e-15, label="continuous wiring")


# --------------------------------------------------------------------------------------------- wiring
def test_wiring_ledger_matches_oracle_ledger_on_replayed_paths():
    """Same seed -> the same gbm_paths; the oracle's own discrete-hedge ledger on those paths gives
    the same per-path P&L and accumulator (r, q, N, discount all passed through)."""
    sr, mu, r, q = 0.27, 0.06, 0.05, 0.02
    n, P = 52, 400
    res = option_hedge_sim(S0, 105.0, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=n, n_paths=P,
                           N=-1.5, discount="pv", seed=11, right="put")
    paths = gbm_paths(S0, mu, sr, n, T / n, P, seed=11)
    pnl, acc = O.delta_hedge_ledger(paths.paths, 105.0, T, r, q, SIG_I, right="put", N=-1.5,
                                    discount="pv")
    assert_close(res.ledger.pnl, pnl, rtol=1e-9, atol=1e-10, label="pnl")
    assert_close(res.ledger.accumulator, acc, rtol=1e-9, atol=1e-10, label="accumulator")


def test_decomposition_sums_to_the_ledger_accumulator():
    """decompose=True (2000 paths, n 252, case 1): gamma_term + allowance_term = accumulator per path,
    atol 1e-12·(|gamma_term| + |allowance_term|) (the accumulator is their difference)."""
    res = _sim(O.HEDGE_CASES[0], n_paths=2000, seed=_rng(5), decompose=True)
    g, a = res.gamma_term, res.allowance_term
    assert g.shape == a.shape == (2000,)
    err = np.abs(g + a - res.ledger.accumulator)
    assert np.all(err <= 1e-12 * (np.abs(g) + np.abs(a))), float(np.max(err))
    assert np.all(g >= 0.0) and np.all(a <= 0.0)        # long option: gamma earns, allowance pays
    assert not g.flags.writeable and not a.flags.writeable


def test_decomposition_terms_match_oracle_on_replayed_paths():
    sr, mu, r, q = 0.25, 0.03, 0.05, 0.02
    n, P, Nq = 52, 300, -2.0
    res = option_hedge_sim(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=n, n_paths=P, N=Nq,
                           discount="pv", seed=5, decompose=True)
    S = gbm_paths(S0, mu, sr, n, T / n, P, seed=5).paths
    dt = T / n
    gam = np.zeros(P)
    allow = np.zeros(P)
    for i in range(n):
        g = O.bs_gamma(S[:, i], K, T - i * dt, r, SIG_I, q)
        R = (S[:, i + 1] - S[:, i]) / S[:, i]
        w = math.exp(r * (T - (i + 1) * dt)) * 0.5 * Nq * g * S[:, i] ** 2
        gam += w * R * R
        allow -= w * SIG_I**2 * dt
    df = math.exp(-r * T)
    assert_close(res.gamma_term, gam * df, rtol=1e-10, label="gamma term")
    assert_close(res.allowance_term, allow * df, rtol=1e-10, label="allowance term")


def test_decompose_off_by_default():
    res = _sim(O.HEDGE_CASES[0], n_paths=10, seed=1, n_steps=4)
    assert res.gamma_term is None and res.allowance_term is None


# --------------------------------------------------------------------------------------------- antithetic
def test_antithetic_standard_errors_use_pair_averages():
    res = _sim(O.HEDGE_CASES[0], n_paths=2000, seed=2, n_steps=26, antithetic=True)
    acc = res.ledger.accumulator
    pair = 0.5 * (acc[:1000] + acc[1000:])
    se = float(np.std(pair, ddof=1) / math.sqrt(1000))
    assert_close(res.diagnostics["accumulator_stderr"], se, rtol=1e-12, label="pair SE")
    assert res.diagnostics["stderr_method"] == "antithetic_pair_average"
    z = (float(np.mean(acc)) - res.expected_accumulator) / se
    assert_close(res.accumulator_z, z, rtol=1e-12, label="antithetic z")
    with pytest.raises(ValueError, match="n_paths"):
        _sim(O.HEDGE_CASES[0], n_paths=11, seed=2, n_steps=4, antithetic=True)


# --------------------------------------------------------------------------------------------- refusals
def test_abm_model_is_refused():
    with pytest.raises(ValueError, match="model"):
        _sim(O.HEDGE_CASES[0], n_paths=10, seed=1, n_steps=4, model="abm")
    with pytest.raises(ValueError, match="model"):
        _sim(O.HEDGE_CASES[0], n_paths=10, seed=1, n_steps=4, model="heston")


def test_abm_paths_are_refused_by_log_contract_replication():
    """Strictly positive ABM-like paths (which the P3 ledger itself would accept) are refused by
    the varswaps wrapper (contract V14)."""
    S = 100.0 + np.cumsum(np.ones((3, 5)), axis=1)
    fake = types.SimpleNamespace(paths=S, times=np.linspace(0.0, 1.0, 5), measure="P", model="abm",
                                 sigma=1.0, mu=0.0, dt=0.25, diagnostics={})
    with pytest.raises(ValueError, match="paths"):
        log_contract_replication(fake, 1.0)


def test_abm_simulated_paths_are_refused_although_the_ledger_accepts_them():
    """A real ``simulate_paths(model="abm")`` set (X0 100, σ_N 1: strictly positive levels) passes the
    P3 ledger, which does not know the path model; the varswaps wrapper refuses it (contract V14)."""
    abm = simulate_paths(100.0, T, 8, 50, model="abm", mu=0.0, sigma=1.0, seed=3)
    assert abm.model == "abm" and np.all(abm.paths > 0.0)
    led = hedged_pnl_ledger(abm, K=K, T=T, r=0.0, q=0.0, sigma_implied=SIG_I)   # the premise
    assert led.pnl.shape == (50,)
    with pytest.raises(ValueError, match="paths"):
        log_contract_replication(abm, float(abm.times[-1]))


# --------------------------------------------------------------------------------------------- Merton paths
@pytest.mark.parametrize("missing", ["lam", "mu_j", "delta"])
def test_merton_requires_every_jump_parameter(missing):
    jumps = dict(lam=0.5, mu_j=-0.05, delta=0.15)
    jumps[missing] = None
    with pytest.raises(ValueError, match=missing):
        _sim(O.HEDGE_CASES[0], n_paths=10, seed=1, n_steps=4, model="merton", **jumps)


def test_merton_hedge_sim_has_nan_gbm_only_benchmarks():
    """The E[acc] closed form is GBM-only: on Merton paths the benchmarks and accumulator_z are NaN
    with ``benchmark_reason`` "gbm_only" (never a GBM number); the ledger itself runs."""
    res = _sim(O.HEDGE_CASES[0], n_paths=200, seed=1, n_steps=8, model="merton", lam=0.5,
               mu_j=-0.05, delta=0.15)
    for name in ("expected_accumulator", "continuous_accumulator", "accumulator_z"):
        assert math.isnan(getattr(res, name)), name
    assert res.diagnostics["benchmark_reason"] == "gbm_only"
    assert res.diagnostics["model"] == "merton" and res.diagnostics["scheme"] == "exact_merton_grid"
    assert res.diagnostics["path_engine"] == "dlab.models.paths.simulate_paths"
    assert_close([res.diagnostics[k] for k in ("lam", "mu_j", "delta")], [0.5, -0.05, 0.15],
                 rtol=1e-15, label="jump parameters recorded")
    assert res.measure == "P" and res.diagnostics["greeks_measure"] == "Q"
    assert np.all(np.isfinite(res.ledger.pnl)) and np.all(np.isfinite(res.ledger.accumulator))


def test_wiring_merton_ledger_matches_oracle_ledger_on_replayed_paths():
    """Merton paths are ``simulate_paths(model="merton")`` with the same seed, explicit μ and the P
    label; the oracle's own ledger on them gives the same per-path P&L and accumulator."""
    sr, mu, r, q = 0.2, 0.04, 0.03, 0.01
    n, P, jumps = 26, 300, dict(lam=1.0, mu_j=-0.1, delta=0.1)
    res = option_hedge_sim(S0, 95.0, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=n, n_paths=P,
                           N=-1.0, seed=9, model="merton", **jumps)
    sp = simulate_paths(S0, T, n, P, model="merton", mu=mu, sigma=sr, seed=9, measure="P", **jumps)
    pnl, acc = O.delta_hedge_ledger(sp.paths, 95.0, T, r, q, SIG_I, N=-1.0)
    assert_close(res.ledger.pnl, pnl, rtol=1e-9, atol=1e-10, label="pnl")
    assert_close(res.ledger.accumulator, acc, rtol=1e-9, atol=1e-10, label="accumulator")
    assert res.diagnostics["seed"] == 9


def test_wiring_gbm_paths_come_from_the_path_engine():
    """GBM paths come from ``simulate_paths`` and equal ``data.synthetic.gbm_paths`` draws for the
    same seed, antithetic layout included (contract V3), so the documented streams are unchanged."""
    sr, mu, r, q = 0.3, 0.1, 0.02, 0.0
    n, P = 10, 400
    res = option_hedge_sim(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=n, n_paths=P,
                           seed=11, antithetic=True)
    sp = simulate_paths(S0, T, n, P, mu=mu, sigma=sr, seed=11, antithetic=True)
    gp = gbm_paths(S0, mu, sr, n, T / n, P, seed=11, antithetic=True)
    assert_close(sp.paths, gp.paths, rtol=1e-15, atol=0.0, label="simulate_paths = gbm_paths")
    pnl, acc = O.delta_hedge_ledger(sp.paths, K, T, r, q, SIG_I)
    assert_close(res.ledger.pnl, pnl, rtol=1e-9, atol=1e-10, label="pnl")
    assert res.diagnostics["path_engine"] == "dlab.models.paths.simulate_paths"
    assert res.diagnostics["scheme"] == "exact_log_euler"


def test_merton_with_zero_intensity_reproduces_the_gbm_hedge():
    """λ = 0 Merton paths are the GBM paths (same diffusion stream), so the ledgers agree."""
    case = O.HEDGE_CASES[4]
    gbm = _sim(case, n_paths=300, seed=4, n_steps=12)
    mer = _sim(case, n_paths=300, seed=4, n_steps=12, model="merton", lam=0.0, mu_j=-0.05, delta=0.15)
    assert_close(mer.ledger.pnl, gbm.ledger.pnl, rtol=1e-12, atol=1e-12, label="pnl")
    assert_close(mer.ledger.accumulator, gbm.ledger.accumulator, rtol=1e-12, atol=1e-12, label="acc")


def test_merton_decomposition_sums_to_the_ledger_accumulator():
    res = _sim(O.HEDGE_CASES[0], n_paths=300, seed=6, n_steps=26, model="merton", lam=0.5,
               mu_j=-0.05, delta=0.15, decompose=True)
    g, a = res.gamma_term, res.allowance_term
    err = np.abs(g + a - res.ledger.accumulator)
    assert np.all(err <= 1e-12 * (np.abs(g) + np.abs(a))), float(np.max(err))


@pytest.mark.parametrize("name, value", [("lam", 0.5), ("mu_j", -0.05), ("delta", 0.15)])
def test_jump_parameters_refused_for_gbm(name, value):
    with pytest.raises(ValueError, match=name):
        _sim(O.HEDGE_CASES[0], n_paths=10, seed=1, n_steps=4, **{name: value})


# --------------------------------------------------------------------------------------------- labels
def test_labels_units_flags():
    res = _sim(O.HEDGE_CASES[2], n_paths=50, seed=4, n_steps=8)
    assert isinstance(res, HedgeSimResult)
    assert res.measure == "P" and res.ledger.measure == "P"
    assert res.diagnostics["greeks_measure"] == "Q"
    assert "transaction_costs_zero" in res.flags
    assert {"gamma_term", "allowance_term", "expected_accumulator", "continuous_accumulator",
            "accumulator_z"} <= set(res.units)
    for name in ("expected_accumulator", "continuous_accumulator", "accumulator_z"):
        assert isinstance(getattr(res, name), float)
    fc = _sim(O.HEDGE_CASES[2], n_paths=50, seed=4, n_steps=8, measure="P-forecast:garch",
              cost_rate=1e-3)
    assert fc.measure == "P-forecast:garch"
    assert "transaction_costs_zero" not in fc.flags


def _assert_deep_read_only(obj, path):
    """Every mapping a MappingProxyType, no list / dict / set, every ndarray non-writeable."""
    if isinstance(obj, Mapping):
        assert isinstance(obj, types.MappingProxyType), f"{path} is a mutable {type(obj).__name__}"
        for k, v in obj.items():
            _assert_deep_read_only(v, f"{path}[{k!r}]")
    elif isinstance(obj, (list, set, bytearray)):
        raise AssertionError(f"{path} is a mutable {type(obj).__name__}")
    elif isinstance(obj, tuple):
        for i, v in enumerate(obj):
            _assert_deep_read_only(v, f"{path}[{i}]")
    elif isinstance(obj, np.ndarray):
        assert not obj.flags.writeable, f"{path} is a writeable array"


def test_results_are_deeply_read_only():
    """R2-VS-06: nested diagnostics mappings are read-only, and the wrapped P3 ledger's arrays and
    diagnostics too (contract §0.5: read-only mapping and array fields). The freeze copies values
    only: the ledger fields equal a fresh P3 ledger on the replayed paths (wiring)."""
    sr, mu, r, q = O.HEDGE_CASES[4]
    res = _sim(O.HEDGE_CASES[4], n_paths=40, seed=2, n_steps=6, decompose=True)
    led = res.ledger
    for name in ("pnl", "accumulator", "difference"):
        assert not getattr(led, name).flags.writeable, name
    with pytest.raises(TypeError):
        led.diagnostics["seed"] = 1  # type: ignore[index]
    _assert_deep_read_only(led.diagnostics, "ledger.diagnostics")
    _assert_deep_read_only(led.mean, "ledger.mean")
    _assert_deep_read_only(res.diagnostics, "HedgeSimResult.diagnostics")
    ref = hedged_pnl_ledger(gbm_paths(S0, mu, sr, 6, T / 6, 40, seed=2), K=K, T=T, r=r, q=q,
                            sigma_implied=SIG_I)
    for name in ("pnl", "accumulator", "difference"):
        assert_close(getattr(led, name), getattr(ref, name), rtol=1e-15, atol=1e-300, label=name)
    assert_close(led.mean["pnl"], ref.mean["pnl"], rtol=1e-15, atol=1e-300, label="mean pnl")
    assert led.flags == ref.flags
    lc = log_contract_replication(gbm_paths(100.0, 0.0, 0.2, 4, 0.25, 5, seed=1), 1.0)
    with pytest.raises(TypeError):
        lc.diagnostics["targets"]["rms_vs_rv"] = "tampered"  # type: ignore[index]
    _assert_deep_read_only(lc.diagnostics, "LogContractReplication.diagnostics")
    st = hedge_error_study(S0, K, T, r, q, SIG_I, mus=(0.0,), sigma_real=sr, n_rebalances=(2, 4),
                           n_paths=20, seed=1)
    _assert_deep_read_only(st.diagnostics, "HedgeErrorStudy.diagnostics")
    for acc in (expected_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=4),
                continuous_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr)):
        _assert_deep_read_only(acc.diagnostics, f"AccumulatorExpectation({acc.kind}).diagnostics")


# --------------------------------------------------------------------------------------------- NaN + reason
@pytest.mark.parametrize("kw", [dict(N=0.0), dict(antithetic=True, n_paths=2)])
def test_zero_or_undefined_accumulator_se_gives_nan_z_with_reason(kw):
    """R2-VS-05: N = 0 (the accumulator is identically 0: SE exactly 0) or one antithetic pair (no
    pair spread: SE undefined) gives accumulator_z NaN with ``z_reason``, never ±inf or a number."""
    args = dict(mu=0.0, sigma_real=0.25, n_steps=8, n_paths=200, seed=1)
    args.update(kw)
    res = option_hedge_sim(S0, K, T, 0.0, 0.0, SIG_I, **args)
    assert math.isnan(res.accumulator_z)
    assert res.diagnostics["z_reason"] == "zero_or_undefined_standard_error"
    assert math.isfinite(res.expected_accumulator) and math.isfinite(res.continuous_accumulator)


@pytest.mark.parametrize("r, q, n_steps, n_paths", [(0.0, 0.0, 8, 200), (0.03, 0.01, 13, 200),
                                                    (0.03, 0.01, 13, 7), (0.03, 0.01, 13, 1000)])
def test_deterministic_paths_give_nan_z_with_reason(r, q, n_steps, n_paths):
    """R2-VS-05 (found while covering it): σ_r = 0 at μ = 0 makes every path the same flat path, so
    the accumulator is deterministic and its sample SE is rounding noise (exactly 0 or ~1e-16 by the
    luck of the summation). The z-score is then undefined: NaN with a reason, never the
    plausible-looking 14 or 31 the unguarded ratio of rounding errors gave (r .03, q .01, n 13, 200
    and 1000 paths). The deterministic accumulator itself equals E[acc] (oracle) to rounding."""
    res = option_hedge_sim(S0, K, T, r, q, SIG_I, mu=0.0, sigma_real=0.0, n_steps=n_steps,
                           n_paths=n_paths, seed=1)
    acc = res.ledger.accumulator
    truth = O.expected_accumulator(S0, K, T, r, q, SIG_I, mu=0.0, sigma_real=0.0, n_steps=n_steps)
    assert_close(acc, np.full(n_paths, truth), rtol=1e-12, label="deterministic accumulator = E[acc]")
    assert math.isnan(res.accumulator_z), res.accumulator_z
    assert res.diagnostics["z_reason"] in ("zero_or_undefined_standard_error",
                                           "standard_error_at_rounding_level")


def test_unconverged_quadrature_propagates_as_nan_continuous_benchmark(monkeypatch):
    """R2-VS-05: when the continuous-limit quadrature does not converge, option_hedge_sim's
    ``continuous_accumulator`` is NaN with ``diagnostics["continuous_reason"]`` (the discrete E[acc]
    and the z-score do not depend on it)."""
    clean = _sim(O.HEDGE_CASES[0], n_paths=50, seed=1, n_steps=8)
    assert "continuous_reason" not in clean.diagnostics

    def unconverged(f, a, b, **kw):
        return 1.0, 1.0, {"neval": 21}, "The maximum number of subdivisions (400) has been achieved."

    monkeypatch.setattr(hs, "integrate", types.SimpleNamespace(quad=unconverged))
    res = _sim(O.HEDGE_CASES[0], n_paths=50, seed=1, n_steps=8)
    assert math.isnan(res.continuous_accumulator)
    assert res.diagnostics["continuous_reason"] == "quadrature_not_converged"
    assert_close(res.expected_accumulator, clean.expected_accumulator, rtol=1e-15, label="E[acc]")
    assert_close(res.accumulator_z, clean.accumulator_z, rtol=1e-15, label="z")


@pytest.mark.parametrize("label", ["Q", "Q-model:merton", "traded", "p"])
def test_non_p_measure_is_refused(label):
    with pytest.raises(ValueError, match="measure"):
        _sim(O.HEDGE_CASES[0], n_paths=10, seed=1, n_steps=4, measure=label)


def test_seed_none_replays():
    a = _sim(O.HEDGE_CASES[0], n_paths=20, seed=None, n_steps=6)
    assert a.diagnostics["seed_drawn"] is True
    b = _sim(O.HEDGE_CASES[0], n_paths=20, seed=a.diagnostics["seed"], n_steps=6)
    assert_close(b.ledger.pnl, a.ledger.pnl, rtol=1e-15, atol=1e-300, label="replay")


# --------------------------------------------------------------------------------------------- input policy
@pytest.mark.parametrize("name, value", [
    ("S0", -1.0), ("K", math.inf), ("T", 0.0), ("r", math.nan), ("sigma_implied", 0.0),
    ("mu", None), ("sigma_real", -0.2), ("n_steps", 0), ("n_paths", 1), ("n_paths", 2.0),
    ("N", math.inf), ("cost_rate", -1e-3), ("right", "binary"), ("discount", "x"),
    ("antithetic", "yes"), ("decompose", 1), ("q", np.array([0.0])),
])
def test_invalid_input_raises_naming_argument(name, value):
    args = dict(S0=S0, K=K, T=T, r=0.0, q=0.0, sigma_implied=SIG_I, mu=0.0, sigma_real=0.25,
                n_steps=4, n_paths=10, seed=1)
    args[name] = value
    pos = [args.pop(k) for k in ("S0", "K", "T", "r", "q", "sigma_implied")]
    with pytest.raises(ValueError, match=name):
        option_hedge_sim(*pos, **args)


def test_mu_has_no_default():
    with pytest.raises(TypeError):
        option_hedge_sim(S0, K, T, 0.0, 0.0, SIG_I, sigma_real=0.2, n_steps=4, n_paths=10)  # noqa
