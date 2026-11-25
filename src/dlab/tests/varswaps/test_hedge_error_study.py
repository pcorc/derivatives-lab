"""``hedge_error_study``: discrete-hedge error vs rebalancing frequency and drift (contract §5; BS.C18).

Two reports share it: the variance-swap rebalance-frequency report (sd vs n against the Derman-Kamal
reference, [H]) and the Black-Scholes (1973) discrete-hedge study of the short-option hedger
(paper eq. 1; ``N = -1`` default; P&L future value at T). The BS-73 targets follow ERRATA BS-07 (and
its §0.4 clarification): no μ-invariance at finite Δt; instead the mean and sd vanish as Δt → 0 with a
log-log sd slope of ½ (catalog M8, verified correct), and E^Q[P&L] = 0 exactly at μ = r − q for any q
(the P3 ledger credits the dividend owed on the short hedge in kind at the step-end price; review
finding R2-VS-01: the earlier step-start credit left an O(Δt) bias for q ≠ 0, r ≠ q, given here by an
independent closed form that shows the regression test has the power to see it).

Goldens: ``_p5_oracle.derman_kamal`` (G29) and the oracle's own discrete-hedge ledger on replayed
paths (documented stream derivation; the study simulates with ``dlab.models.paths.simulate_paths``,
whose GBM draws equal ``data.synthetic.gbm_paths``, contract V3), in-test scipy for the kurtosis; MC
targets only within bands.

Sources: Phase 5 interface contract §5.1, §5.2 (rows BS.C18 (i)–(v), rebalance report), Appendix A
G29, BS-hedge; SPEC_black_scholes_1973 v1 §4.2 (iii), v2 §6.5, §8 Phase 4; SPEC_variance_swaps §6.5,
§9; catalog BS.C18, VS.C09; ERRATA BS-07 (with the §0.4 clarification), BS-16, M8 (BS "Claims verified
correct": slope ½), VS-06.
"""
from __future__ import annotations

import copy
import inspect
import math

import numpy as np
import pytest
from scipy import stats

from dlab.data.synthetic import gbm_paths
from dlab.greeks import bsm
from dlab.models import black_scholes
from dlab.models.paths import simulate_paths
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import BASE_SEED, assert_close, assert_mc_within, independent_seeds
from dlab.varswaps.hedging_sim import HedgeErrorStudy, hedge_error_study

S0, K, T, SIG = 100.0, 100.0, 0.25, 0.2
G29 = O.GOLDENS["G29"].values


def _rng(k: int) -> np.random.Generator:
    """A fresh Generator for Monte Carlo test cell ``k`` (review finding R2-VS-08).

    Built from a NEW ``SeedSequence(BASE_SEED, spawn_key=(k,))`` on every call: the stream equals child
    k of ``independent_seeds`` (``SeedSequence(BASE_SEED).spawn(n)[k]``), but nothing is shared, so a
    cell's draws never depend on test order or selection. (A module-level Generator, or even a
    module-level SeedSequence child, is stateful: ``Generator.spawn``, used by ``hedge_error_study``,
    advances the shared SeedSequence's spawn counter.)"""
    return np.random.default_rng(np.random.SeedSequence(BASE_SEED, spawn_key=(k,)))


# --------------------------------------------------------------------------------------------- statistics
@pytest.mark.parametrize("nested", [True, False])
def test_statistics_match_oracle_ledger_on_the_documented_streams(nested):
    """mean, SE, sd, kurtosis-based SE of the sd: recomputed with the oracle ledger on paths replayed
    from the documented streams (nested: one child per call, deep-copied for every μ, coarser grids
    subsample; otherwise one spawned child per (μ, n) in row-major order)."""
    mus, ns, P, seed = (-0.1, 0.2), (4, 8), 300, 17
    r, q, sr = 0.03, 0.01, 0.25
    st = hedge_error_study(S0, K, T, r, q, SIG, mus=mus, sigma_real=sr, n_rebalances=ns, n_paths=P,
                           seed=seed, nested=nested)
    rng = np.random.default_rng(seed)
    if nested:
        base = rng.spawn(1)[0]
    else:
        children = rng.spawn(len(mus) * len(ns))
    for a, mu in enumerate(mus):
        if nested:
            full = gbm_paths(S0, mu, sr, max(ns), T / max(ns), P, seed=copy.deepcopy(base)).paths
        for b, n in enumerate(ns):
            if nested:
                S = full[:, :: max(ns) // n]
            else:
                S = gbm_paths(S0, mu, sr, n, T / n, P, seed=children[a * len(ns) + b]).paths
            pnl, _ = O.delta_hedge_ledger(S, K, T, r, q, SIG, N=-1.0)
            sd = float(np.std(pnl, ddof=1))
            kurt = float(stats.kurtosis(pnl, fisher=False, bias=True))
            assert_close(st.mean[a, b], np.mean(pnl), rtol=1e-9, atol=1e-12, label="mean")
            assert_close(st.stderr_mean[a, b], sd / math.sqrt(P), rtol=1e-9, label="SE of mean")
            assert_close(st.sd[a, b], sd, rtol=1e-9, label="sd")
            assert_close(st.diagnostics["kurtosis"][a, b], kurt, rtol=1e-8, label="kurtosis")
            assert_close(st.stderr_sd[a, b], sd * math.sqrt((kurt - 1.0) / (4.0 * P)), rtol=1e-8,
                         label="SE of sd (kurtosis form)")
            assert_close(st.diagnostics["stderr_sd_normal"][a, b], sd / math.sqrt(2.0 * (P - 1)),
                         rtol=1e-9, label="normal-theory SE of sd")
    assert st.diagnostics["crn"] is nested
    assert st.mean.shape == st.sd.shape == (2, 2) and st.slope.shape == (2,)
    for a in range(2):
        want = np.polyfit(np.log([T / n for n in ns]), np.log(st.sd[a]), 1)[0]
        assert_close(st.slope[a], want, rtol=1e-12, label="slope")


# --------------------------------------------------------------------------------------------- VS report
def test_rebalance_report_against_derman_kamal():
    """σ_r = σ_I (n 13 / 52 / 252, not nested: 13 does not divide 252). Derman-Kamal closed form
    vs G29 (rtol 1e-4); sd ~ n^(-1/2) (slope vs n −0.5 ± 0.05, [H]); MC sd within 10% of DK."""
    ns = (13, 52, 252)
    st = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, mus=(0.0,), sigma_real=SIG, n_rebalances=ns,
                           n_paths=10_000, N=1.0, nested=False, seed=_rng(0))
    for j, n in enumerate(ns):
        assert_close(st.derman_kamal[j], G29["derman_kamal"][n], rtol=1e-4, label=f"DK n={n}")
        assert_close(st.derman_kamal[j], O.derman_kamal(S0, K, T, 0.0, 0.0, SIG, n), rtol=1e-12,
                     label=f"DK oracle n={n}")
        assert abs(st.sd[0, j] / st.derman_kamal[j] - 1.0) < 0.10, (n, st.sd[0, j])
    slope_vs_n = -st.slope[0]
    assert abs(slope_vs_n + 0.5) <= 0.05, slope_vs_n


def test_derman_kamal_scales_with_abs_N():
    st = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, mus=(0.0,), sigma_real=SIG, n_rebalances=(2, 4),
                           n_paths=20, N=-3.0, seed=1)
    for j, n in enumerate((2, 4)):
        assert_close(st.derman_kamal[j], 3.0 * O.derman_kamal(S0, K, T, 0.0, 0.0, SIG, n),
                     rtol=1e-12, label="DK |N| scaling")


# --------------------------------------------------------------------------------------------- BS-73 study
@pytest.fixture(scope="module")
def bs73_study():
    """BS.C18 (i)/(ii): μ ∈ {−.3, 0, .3}, S = K = 100, T .25, r .02, σ .2, 4000 paths per N,
    N ∈ {16 … 256}, independent streams per cell."""
    return hedge_error_study(S0, K, T, 0.02, 0.0, SIG, mus=(-0.3, 0.0, 0.3), sigma_real=SIG,
                             n_rebalances=(16, 32, 64, 128, 256), n_paths=4000, nested=False,
                             seed=_rng(1))


@pytest.mark.replication
def test_bs73_hedge_error_slope_is_one_half(bs73_study):
    """Approximate replication of v2 §6.5 target (i) as corrected by ERRATA BS-07 / M8: the log-log
    slope of sd(P&L) vs Δt is ½ (0.5 ± 0.1) for every drift."""
    assert bs73_study.slope.shape == (3,)
    for a, mu in enumerate(bs73_study.mus):
        assert abs(bs73_study.slope[a] - 0.5) <= 0.1, (mu, bs73_study.slope[a])


@pytest.mark.replication
def test_bs73_mean_and_sd_vanish_with_rebalancing(bs73_study):
    """ERRATA BS-07 correction (ii): mean and sd → 0 as Δt → 0 (not μ-invariance at finite Δt)."""
    m, sd = bs73_study.mean, bs73_study.sd
    for a, mu in enumerate(bs73_study.mus):
        assert np.all(np.diff(sd[a]) < 0.0), (mu, sd[a])
        if mu != 0.0:
            assert abs(m[a, -1]) < abs(m[a, 0]), (mu, m[a])


@pytest.mark.invariant
def test_q_mean_pnl_is_zero_at_mu_equal_r():
    """C7 invariant (ERRATA BS-07 §0.4 clarification): under μ = r − q (q 0) with σ_r = σ_I the
    discounted self-financed hedge and the option are both Q-martingales, so E[P&L] = 0 exactly at
    any rebalancing frequency (FV at T)."""
    r = 0.02
    st = hedge_error_study(S0, K, T, r, 0.0, SIG, mus=(r,), sigma_real=SIG, n_rebalances=(8, 32),
                           n_paths=100_000, nested=True, seed=_rng(2))
    assert_mc_within(st.mean[0], st.stderr_mean[0], np.zeros(2), n_tests=2, label="E^Q[P&L] = 0")


def _ledger_dividend_bias(S0, K, T, r, q, sigma, n, N):
    """Independent closed form of E^Q[P&L] at μ = r − q (σ_r = σ_I, no costs, call, FV at T) under the
    pre-fix P3 ledger's dividend credit −N·Δ_i·S_i·expm1(qΔt) on the step-START price S_i (R2-VS-01).

    Per step the hedge's excess over a Q-martingale is N·Δ_i·S_i·(e^{(r−q)Δt} − 1)(e^{qΔt} − 1)
    (E^Q[S_{i+1} | S_i] = S_i e^{(r−q)Δt}; the exact continuous-yield credit would have expectation
    S_i(e^{rΔt} − e^{(r−q)Δt})), and for a call E^Q[Δ_i S_i] = e^{−q(T−t_i)}·S0·e^{(r−q)t_i}·N(d1(S0, T))
    (change to the share measure: σ√τ_i Z − σW_{t_i} ~ N(0, σ²T)). Grown to T by e^{r(T−t_{i+1})},
    every step contributes the same amount:
        bias = n·N·S0·N(d1)·e^{(r−q)T − rΔt}·(e^{(r−q)Δt} − 1)(e^{qΔt} − 1).
    """
    dt = T / n
    d1 = (math.log(S0 / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return (n * N * S0 * float(stats.norm.cdf(d1)) * math.exp((r - q) * T - r * dt)
            * math.expm1((r - q) * dt) * math.expm1(q * dt))


def _ledger_dividend_bias_gauss_hermite(S0, K, T, r, q, sigma, n, N, nodes=160):
    """The same expectation step by step: E^Q[Δ_i S_i] by Gauss-Hermite over the Q lognormal S_i."""
    dt = T / n
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    w = w / math.sqrt(2.0 * math.pi)
    total = 0.0
    for i in range(n):
        t, tau = i * dt, T - i * dt
        if i == 0:
            s, wt = np.array([S0]), np.array([1.0])
        else:
            s, wt = S0 * np.exp((r - q - 0.5 * sigma**2) * t + sigma * math.sqrt(t) * x), w
        d1 = (np.log(s / K) + (r - q + 0.5 * sigma**2) * tau) / (sigma * math.sqrt(tau))
        e_ds = float(np.sum(wt * math.exp(-q * tau) * stats.norm.cdf(d1) * s))
        total += math.exp(r * (T - (i + 1) * dt)) * N * e_ds * math.expm1((r - q) * dt) * math.expm1(q * dt)
    return total


@pytest.mark.invariant
def test_q_mean_pnl_is_zero_when_q_is_nonzero():
    """R2-VS-01 regression. C7 with q ≠ 0 and r ≠ q (short call, r .10, q .05, T 2, n 2 / 4, 2e5
    paths): E^Q[P&L] = 0 within the Bonferroni band. Power: the pre-fix step-start dividend credit
    gave the closed-form bias (cross-checked by Gauss-Hermite) −0.3626 / −0.1859, more than 10 SE
    from 0 at this path count, so the test separates the two conventions."""
    r, q, T2, ns = 0.10, 0.05, 2.0, (2, 4)
    bias = np.array([_ledger_dividend_bias(S0, K, T2, r, q, SIG, n, -1.0) for n in ns])
    gh = [_ledger_dividend_bias_gauss_hermite(S0, K, T2, r, q, SIG, n, -1.0) for n in ns]
    assert_close(bias, gh, rtol=1e-10, label="closed form vs Gauss-Hermite")
    st = hedge_error_study(S0, K, T2, r, q, SIG, mus=(r - q,), sigma_real=SIG, n_rebalances=ns,
                           n_paths=200_000, nested=False, seed=_rng(6))
    assert_mc_within(st.mean[0], st.stderr_mean[0], np.zeros(2), n_tests=2, label="E^Q[P&L] = 0, q != 0")
    assert np.all(np.abs(bias) > 10.0 * st.stderr_mean[0]), (bias, st.stderr_mean)


@pytest.mark.invariant
def test_q_mean_pnl_is_zero_when_r_equals_q():
    """With r = q ≠ 0: E^Q[P&L] = 0 at μ = r − q = 0 (FV), as at q = 0 (the pre-fix bias factor
    e^{(r−q)Δt} − 1 vanishes here too, so this cell held under both dividend conventions)."""
    st = hedge_error_study(S0, K, T, 0.05, 0.05, SIG, mus=(0.0,), sigma_real=SIG, n_rebalances=(8, 32),
                           n_paths=100_000, nested=True, seed=_rng(7))
    assert_close(_ledger_dividend_bias(S0, K, T, 0.05, 0.05, SIG, 8, -1.0), 0.0, atol=1e-300,
                 label="closed-form bias at r = q")
    assert_mc_within(st.mean[0], st.stderr_mean[0], np.zeros(2), n_tests=2, label="E^Q[P&L] = 0, r = q")


@pytest.mark.parametrize("r, q", [(0.02, 0.0), (0.05, 0.05), (0.05, 0.02), (0.0, 0.03)])
def test_c7_note_states_the_invariant_for_any_carry(r, q):
    """The study's note states C7 without a carry restriction (R2-VS-01 fixed in the ledger)."""
    st = hedge_error_study(S0, K, T, r, q, SIG, mus=(r - q,), sigma_real=SIG, n_rebalances=(2, 4),
                           n_paths=20, seed=1)
    note = st.diagnostics["note"]
    assert "E^Q[P&L] = 0 at mu = r - q" in note and "for any q" in note
    assert "q = 0 or r = q" not in note


def test_derman_kamal_is_on_the_pv_basis_and_recorded_on_the_sd_basis():
    """R2-VS-04: the Derman-Kamal reference uses the PV Black-Scholes vega, so it is a value at t0 = 0
    whatever ``discount``; the sd follows the ledger's basis ("fv" = "pv" × e^{rT}: the same draws give
    exactly that ratio). The field keeps the contract formula (PV basis, the oracle's value); its units
    say so, and ``diagnostics["derman_kamal_on_sd_basis"]`` carries the reference on the sd's basis."""
    r, T1, ns = 0.10, 1.0, (13, 52)
    kw = dict(mus=(0.1,), sigma_real=SIG, n_rebalances=ns, n_paths=4000, N=1.0, nested=False)
    fv = hedge_error_study(S0, K, T1, r, 0.0, SIG, discount="fv", seed=_rng(8), **kw)
    pv = hedge_error_study(S0, K, T1, r, 0.0, SIG, discount="pv", seed=_rng(8), **kw)
    grow = math.exp(r * T1)
    assert_close(fv.sd[0] / pv.sd[0], np.full(2, grow), rtol=1e-12, label="sd basis fv = pv x e^(rT)")
    dk_pv = np.array([O.derman_kamal(S0, K, T1, r, 0.0, SIG, n) for n in ns])
    for st in (fv, pv):
        assert_close(st.derman_kamal, dk_pv, rtol=1e-12, label="DK field: PV basis (contract formula)")
        assert st.diagnostics["derman_kamal_basis"] == "pv"
        assert "PV basis" in st.units["derman_kamal"]
    assert_close(fv.diagnostics["derman_kamal_on_sd_basis"], dk_pv * grow, rtol=1e-12, label="DK fv")
    assert_close(pv.diagnostics["derman_kamal_on_sd_basis"], dk_pv, rtol=1e-12, label="DK pv")
    for st in (fv, pv):    # [H] at σ_r = σ_I: the sd within 10% of the reference on its own basis
        ratio = st.sd[0] / st.diagnostics["derman_kamal_on_sd_basis"]
        assert np.all(np.abs(ratio - 1.0) < 0.10), ratio


def test_transaction_costs_lower_the_mean_with_frequency():
    """BS.C18 (iv): 10 bp proportional costs at μ = r: the mean P&L (≈ −0.188 / −0.285 / −0.467,
    documentation only) strictly decreases with N; the flag ``transaction_costs_zero`` is present iff
    the cost rate is 0."""
    r = 0.02
    kw = dict(mus=(r,), sigma_real=SIG, n_rebalances=(8, 32, 128), n_paths=20_000)
    st = hedge_error_study(S0, K, T, r, 0.0, SIG, cost_rate=1e-3, seed=_rng(3), **kw)
    assert np.all(np.diff(st.mean[0]) < 0.0), st.mean
    assert "transaction_costs_zero" not in st.flags
    st0 = hedge_error_study(S0, K, T, r, 0.0, SIG, seed=_rng(3), **dict(kw, n_paths=50))
    assert "transaction_costs_zero" in st0.flags


def test_q_price_takes_no_drift():
    """BS.C18 (v): the price is μ-free (only the hedge P&L sees μ)."""
    assert "mu" not in inspect.signature(bsm.price).parameters
    assert "mu" not in inspect.signature(black_scholes.price).parameters


# --------------------------------------------------------------------------------------------- labels
def test_labels_units_defaults():
    st = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, mus=(0.0, 0.1), sigma_real=0.25, n_rebalances=(2, 4),
                           n_paths=40, seed=2)
    assert isinstance(st, HedgeErrorStudy)
    assert st.measure == "P" and st.diagnostics["greeks_measure"] == "Q"
    assert isinstance(st.mus, tuple) and st.n_rebalances == (2, 4)
    assert_close(st.mus, [0.0, 0.1], rtol=1e-15, atol=1e-300, label="mus echo")
    assert {"mus", "n_rebalances", "mean", "stderr_mean", "sd", "stderr_sd", "slope",
            "derman_kamal"} <= set(st.units)
    for name in ("mean", "stderr_mean", "sd", "stderr_sd", "slope", "derman_kamal"):
        assert not getattr(st, name).flags.writeable
    assert_close(inspect.signature(hedge_error_study).parameters["N"].default, -1.0, rtol=1e-15,
                 label="default N = -1 (BS-73 short-option hedger, C7)")
    assert_close(st.diagnostics["N"], -1.0, rtol=1e-15, label="N recorded")


@pytest.mark.parametrize("nested", [True, False])
def test_wiring_paths_come_from_the_path_engine(nested):
    """The study simulates with ``dlab.models.paths.simulate_paths`` (P label, explicit μ); its GBM
    draws equal ``data.synthetic.gbm_paths`` for the same Generator (contract V3), so the documented
    stream derivation replays with either engine."""
    mus, ns, P, seed = (0.15,), (3, 6), 200, 23
    r, q, sr = 0.01, 0.0, 0.3
    st = hedge_error_study(S0, K, T, r, q, SIG, mus=mus, sigma_real=sr, n_rebalances=ns, n_paths=P,
                           seed=seed, nested=nested)
    assert st.diagnostics["path_engine"] == "dlab.models.paths.simulate_paths"
    rng = np.random.default_rng(seed)
    if nested:
        full = simulate_paths(S0, T, 6, P, mu=0.15, sigma=sr, seed=copy.deepcopy(rng.spawn(1)[0])).paths
        grids = {3: full[:, ::2], 6: full}
    else:
        kids = rng.spawn(2)
        grids = {n: simulate_paths(S0, T, n, P, mu=0.15, sigma=sr, seed=kids[b]).paths
                 for b, n in enumerate(ns)}
    for b, n in enumerate(ns):
        pnl, _ = O.delta_hedge_ledger(grids[n], K, T, r, q, SIG, N=-1.0)
        assert_close(st.mean[0, b], np.mean(pnl), rtol=1e-9, atol=1e-12, label=f"mean n={n}")
        assert_close(st.sd[0, b], np.std(pnl, ddof=1), rtol=1e-9, label=f"sd n={n}")


def test_mc_cells_replay_independently_of_order():
    """R2-VS-08: every Monte Carlo cell builds a fresh Generator, so a cell run twice (or after any
    other cell) replays the same draws, also through ``hedge_error_study``'s ``rng.spawn`` (which
    advances the spawn counter of a shared SeedSequence: module-level children would not replay);
    the stream is the former ``independent_seeds`` child."""
    kw = dict(mus=(0.0,), sigma_real=0.25, n_rebalances=(2, 4), n_paths=30, nested=False)
    a = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, seed=_rng(3), **kw)
    b = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, seed=_rng(3), **kw)
    assert_close(b.mean, a.mean, rtol=1e-15, atol=1e-300, label="replay")
    shared = np.random.default_rng(np.random.SeedSequence(BASE_SEED).spawn(4)[3])
    c = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, seed=shared, **kw)
    assert_close(c.mean, a.mean, rtol=1e-15, atol=1e-300, label="same stream as the spawned child")
    assert_close(_rng(3).random(4), independent_seeds(6)[3].random(4), rtol=1e-15, label="stream")


def test_seed_none_replays():
    kw = dict(mus=(0.0,), sigma_real=0.25, n_rebalances=(2, 4), n_paths=30)
    a = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, seed=None, **kw)
    b = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, seed=a.diagnostics["seed"], **kw)
    assert_close(b.mean, a.mean, rtol=1e-15, atol=1e-300, label="replay")


def test_single_frequency_gives_nan_slope_with_reason():
    st = hedge_error_study(S0, K, T, 0.0, 0.0, SIG, mus=(0.0,), sigma_real=0.25, n_rebalances=(4,),
                           n_paths=20, seed=3)
    assert np.isnan(st.slope[0]) and "slope_reason" in st.diagnostics


# --------------------------------------------------------------------------------------------- input policy
@pytest.mark.parametrize("name, value", [
    ("n_rebalances", (13, 252)),           # nested: 13 does not divide 252
    ("n_rebalances", (4, 4)), ("n_rebalances", ()), ("n_rebalances", (0, 4)), ("n_rebalances", (2.0, 4)),
    ("mus", ()), ("mus", (0.0, math.inf)), ("mus", 0.1), ("n_paths", 1), ("sigma_real", -0.1),
    ("S0", 0.0), ("cost_rate", math.nan), ("nested", "yes"), ("N", math.inf),
])
def test_invalid_input_raises_naming_argument(name, value):
    args = dict(S0=S0, K=K, T=T, r=0.0, q=0.0, sigma_implied=SIG, mus=(0.0,), sigma_real=0.25,
                n_rebalances=(2, 4), n_paths=10, seed=1)
    args[name] = value
    pos = [args.pop(k) for k in ("S0", "K", "T", "r", "q", "sigma_implied")]
    with pytest.raises(ValueError, match=name):
        hedge_error_study(*pos, **args)
