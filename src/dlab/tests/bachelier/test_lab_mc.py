"""BL-G10 and the hedging illustration: Monte Carlo checks of the Bachelier lab (contract §3.2; spec §6.5).

* Touch "2x rule", absorbed histogram and the take-profit E+ against exact ABM paths with Brownian-bridge barrier
  monitoring (``dlab.models.paths``; ERRATA BA-13: an endpoint at or beyond the barrier counts as touched), each
  cell on an independent seed, Bonferroni z over the cells; a grid-only monitoring negative control (biased low).
* ``hedging_illustration`` (project extension [X], "P"): unbiased gross P&L when the model is right (mu = 0), the
  N^{-1/2} decay of the hedge error, the cost ledger, an independent ledger recomputation from the same paths
  (oracle prices and deltas), R3 seed handling and labels.

Sources: Phase 8 interface contract §0.1 R3, §0.5 (4), §3.1, §3.2 BL-G10; SPEC_bachelier_1900 §6.5, §9.3;
catalog BA.C12, BA.C15; ERRATA BA-03, BA-13; IMPLEMENTATION_PLAN §5.3.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import ndtr

from dlab.bachelier.first_passage import touch_prob
from dlab.bachelier.replication import hedging_illustration
from dlab.bachelier.strategies import take_profit
from dlab.models.paths import BarrierSpec, simulate_paths
from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z, independent_seeds, loglog_slope
from dlab.tests._p8_oracle import bachelier as O

SQ2PI = math.sqrt(2.0 * math.pi)
A = 1.0 / SQ2PI
N_PATHS, N_STEPS = 20000, 50


def _barrier_paths(c, seed, *, bridge=True, n_steps=N_STEPS):
    return simulate_paths(0.0, 1.0, n_steps, N_PATHS, model="abm", mu=0.0, sigma=1.0, measure="P", seed=seed,
                          barrier=BarrierSpec(level=c, side="up", bridge=bridge))


@pytest.mark.crossval
def test_touch_probability_against_bridge_corrected_mc():
    """BL-G10 touch rule: P_touch = 1 - E[survival weight] (bridge weight: unbiased for ABM)."""
    cs = (0.5 * A, A, 2 * A)
    est, se = [], []
    for c, rng in zip(cs, independent_seeds(len(cs))):
        w = np.asarray(_barrier_paths(c, rng).barrier.survival_weight)
        est.append(1.0 - w.mean())
        se.append(w.std(ddof=1) / math.sqrt(N_PATHS))
    truth = [touch_prob(c, 1.0, 1.0) for c in cs]
    assert_mc_within(est, se, truth, n_tests=len(cs))
    assert_close(truth, [2.0 * (1.0 - ndtr(c)) for c in cs], rtol=1e-14)     # the 2x terminal-tail rule


@pytest.mark.crossval
def test_grid_monitoring_without_the_bridge_underestimates_the_touch():
    """Negative control (spec §6.5): monitoring the 20 grid dates only misses crossings between them."""
    sims = _barrier_paths(A, independent_seeds(1, base=4)[0], bridge=False, n_steps=20)
    hit = np.asarray(sims.barrier.hit, dtype=float)
    z = (hit.mean() - touch_prob(A, 1.0, 1.0)) / (hit.std(ddof=1) / math.sqrt(N_PATHS))
    assert z < -bonferroni_z(1, 0.01)


@pytest.mark.crossval
def test_absorbed_histogram_against_the_density():
    """BL-G10: E[w 1{X_T in bin}] = int_bin p_abs (bins on [-4, c], Bonferroni over the bins)."""
    c = A
    sims = _barrier_paths(c, independent_seeds(1, base=5)[0])
    w = np.asarray(sims.barrier.survival_weight)
    xT = np.asarray(sims.paths)[:, -1]
    edges = np.array([-4.0, -2.0, -1.0, -0.5, 0.0, 0.2, c])
    est, se, truth = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        y = w * ((xT >= lo) & (xT < hi))
        est.append(y.mean())
        se.append(y.std(ddof=1) / math.sqrt(N_PATHS))
        # int_lo^hi phi(x) - phi(2c - x) dx (sigma_T = 1), in-test closed form
        truth.append((ndtr(hi) - ndtr(lo)) - (ndtr(2 * c - lo) - ndtr(2 * c - hi)))
    assert_mc_within(est, se, truth, n_tests=len(truth))


@pytest.mark.crossval
def test_take_profit_effective_expectation_against_mc():
    """BL-G10: the strategy pays c on a (bridge-sampled) touch, else X_T. E[payoff+] = E+ (BA-03) and, by optional
    stopping, E[payoff] = 0 (continuous monitoring exactly; Bonferroni over 2 x 2 statements)."""
    cs = (A, 2 * A)
    est, se, truth = [], [], []
    for c, rng in zip(cs, independent_seeds(len(cs), base=6)):
        sims = _barrier_paths(c, rng)
        payoff = np.where(np.asarray(sims.barrier.hit), c, np.asarray(sims.paths)[:, -1])
        for y, t in ((np.maximum(payoff, 0.0), take_profit(c, 1.0, 1.0).e_plus), (payoff, 0.0)):
            est.append(y.mean())
            se.append(y.std(ddof=1) / math.sqrt(N_PATHS))
            truth.append(t)
    assert_mc_within(est, se, truth, n_tests=len(truth))


# --------------------------------------------------------------------------------------------- hedging
BASE = dict(sigma_n=20.0, T=0.5, K=100.0, F0=100.0, financing_rate=0.03)


@pytest.mark.crossval
def test_hedge_is_unbiased_when_the_model_is_right_and_its_error_decays_like_n_to_minus_half():
    counts = (8, 16, 32, 64, 128)
    out = hedging_illustration(**BASE, mu=0.0, n_rebalances=counts, n_paths=4000, seed=independent_seeds(1, 8)[0])
    assert_mc_within(out["mean_gross_pnl"], out["se_mean_gross_pnl"], 0.0, n_tests=len(counts))
    slope = loglog_slope(np.array(counts, dtype=float), out["sd_pnl"])
    assert -0.6 < slope < -0.4, slope
    assert np.all(np.diff(out["sd_pnl"]) < 0)


@pytest.mark.crossval
def test_hedge_error_vanishes_with_frequency_under_a_physical_drift():
    """With mu != 0 the hedge still replicates path by path as N grows: the sd keeps its N^{-1/2} decay and the
    mean is a deterministic O(1/N) drift term (sum of (Delta_k - Delta_t) mu dt over each interval): its log-log
    slope against N is -1 (measured -1.9, -0.45, -0.11, -0.028 at N 4 ... 256, 2e4 paths)."""
    counts = (4, 16, 64, 256)
    out = hedging_illustration(**BASE, mu=60.0, n_rebalances=counts, n_paths=3000, seed=independent_seeds(1, 9)[0])
    assert -0.6 < loglog_slope(np.array(counts, dtype=float), out["sd_pnl"]) < -0.4
    mean = np.asarray(out["mean_gross_pnl"])
    assert np.all(np.abs(mean) > 4.0 * np.asarray(out["se_mean_gross_pnl"]))     # a real bias, not noise
    assert -1.2 < loglog_slope(np.array(counts, dtype=float), mean) < -0.8
    same_paths_q = hedging_illustration(**BASE, mu=0.0, n_rebalances=counts[-1], n_paths=3000, seed=9)
    assert_mc_within(same_paths_q["mean_gross_pnl"], same_paths_q["se_mean_gross_pnl"], 0.0)


def test_cost_ledger_and_flags():
    kw = dict(BASE, mu=10.0, n_rebalances=(2, 8, 32), n_paths=500, seed=3)
    free = hedging_illustration(**kw)
    paid = hedging_illustration(**kw, transaction_cost=0.05)
    assert free["costs_booked"] is False and any("costs_not_booked" in f for f in free["flags"])
    assert paid["costs_booked"] is True and not paid["flags"]
    assert_close(free["costs"], 0.0, atol=1e-300)
    assert_close(paid["gross_pnl"], free["gross_pnl"], rtol=1e-15, atol=1e-13)       # same paths (same seed)
    assert_close(paid["pnl"], paid["gross_pnl"] - paid["costs"], rtol=1e-14, atol=1e-13)
    assert np.all(paid["costs"] > 0.0) and np.all(np.diff(paid["mean_costs"]) > 0.0)   # more trades, more cost
    assert_close(paid["inputs"]["transaction_cost"], 0.05, rtol=1e-15)


def test_ledger_matches_an_independent_recomputation_from_the_same_paths():
    """Same seed through ``simulate_paths`` (P5 engine), then the ledger with the oracle's erfcx price and scipy
    Phi for the deltas, in a plain loop (module docstring equations; exact futures tailing e^{-r(T - t_{k+1})},
    review fix R1-BA-02)."""
    s, T, K, F0, r, mu, tc = 15.0, 0.75, 95.0, 100.0, 0.04, 8.0, 0.02
    counts, n_p = (2, 4), 6
    out = hedging_illustration(sigma_n=s, T=T, K=K, F0=F0, mu=mu, financing_rate=r, n_rebalances=counts,
                               n_paths=n_p, transaction_cost=tc, seed=12)
    X_all = np.asarray(simulate_paths(F0, T, max(counts), n_p, model="abm", mu=mu, sigma=s, measure="P",
                                      seed=12).paths)
    prem = float(O.price_erfcx(F0, K, T, s))
    assert_close(out["premium"], prem * math.exp(-r * T), rtol=1e-14)
    for i, n in enumerate(counts):
        step = max(counts) // n
        dt = T / n
        for p in range(n_p):
            X = X_all[p, ::step]
            deltas = [math.exp(-r * (T - (k + 1) * dt))
                      * float(ndtr((X[k] - K) / (s * math.sqrt(T - k * dt)))) for k in range(n)]
            g = prem
            for k in range(n):
                g += deltas[k] * (X[k + 1] - X[k]) * math.exp(r * (T - (k + 1) * dt))
            g -= max(X[-1] - K, 0.0)
            cost = abs(deltas[0]) * math.exp(r * T) + abs(deltas[-1])
            cost += sum(abs(deltas[k] - deltas[k - 1]) * math.exp(r * (T - k * dt)) for k in range(1, n))
            assert_close(out["gross_pnl"][i, p], g, rtol=1e-11, atol=1e-11)
            assert_close(out["costs"][i, p], tc * cost, rtol=1e-11, atol=1e-14)


def test_seeds_labels_and_shapes():
    kw = dict(BASE, mu=0.0, n_rebalances=4, n_paths=50)
    drawn = hedging_illustration(**kw, seed=None)
    assert drawn["diagnostics"]["seed_drawn"] is True and isinstance(drawn["diagnostics"]["seed"], int)
    replay = hedging_illustration(**kw, seed=drawn["diagnostics"]["seed"])
    assert_close(replay["pnl"], drawn["pnl"], rtol=1e-15, atol=1e-300)
    default = hedging_illustration(**kw)
    assert default["diagnostics"]["seed"] == 0 and default["diagnostics"]["seed_drawn"] is False
    gen = hedging_illustration(**kw, seed=np.random.default_rng(1))
    assert gen["diagnostics"]["seed"] == "generator"
    assert default["measure"] == "P" and default["pricing_measure"] == "Q-model:bachelier"
    assert "[X]" in default["tag"]
    assert default["pnl"].shape == (1, 50) and not default["pnl"].flags.writeable
    assert default["n_rebalances"].tolist() == [4]
    for key in ("pnl", "gross_pnl", "costs", "mean_pnl", "sd_pnl", "premium", "sigma_n", "mu", "financing_rate",
                "transaction_cost"):
        assert key in default["units"], key


@pytest.mark.parametrize("r", [0.2, -0.05])
def test_exact_futures_tailing_makes_the_gross_pnl_independent_of_the_financing_rate(r):
    """Review fix R1-BA-02. The hedge held over (t_k, t_{k+1}] has its variation margin paid at t_{k+1} and grown
    by e^{r(T - t_{k+1})}; exact tailing holds e^{-r(T - t_{k+1})} Phi(d_k) futures, so each margin is worth
    Phi(d_k) (X_{k+1} - X_k) in time-T currency and the premium V0 e^{rT} = c(F0) is r-free: the gross P&L in
    time-T currency does not depend on r path by path. Tailing by e^{-r(T - t_k)} under-hedges by e^{-r dt} and
    adds an r- and drift-dependent bias (review: mean -1.93 at r = 0.2 against -1.18 at r = 0, mu = 40, N = 8)."""
    kw = dict(sigma_n=20.0, T=1.0, K=100.0, F0=100.0, mu=40.0, n_rebalances=(1, 8, 64), n_paths=400, seed=1)
    base = hedging_illustration(**kw, financing_rate=0.0)
    fin = hedging_illustration(**kw, financing_rate=r)
    assert_close(fin["gross_pnl"], base["gross_pnl"], rtol=1e-11, atol=1e-11)
    assert_close(fin["premium"], base["premium"] * math.exp(-r * 1.0), rtol=1e-14)
