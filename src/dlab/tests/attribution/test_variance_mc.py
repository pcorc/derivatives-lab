"""Monte Carlo tests for ``hedged_pnl_ledger`` (Phase 3 interface contract §8 acceptance).

Paths come from ``dlab.data.synthetic.gbm_paths`` with an explicit physical drift μ (P measure) and a
fresh, independent Generator per cell (``independent_seeds``). Bands are Bonferroni-adjusted
(``assert_mc_within``) with the contract's documented O(Δt) discretization floor 2e-5·S0.

- costs: a short position with cost_rate > 0 earns less than with cost_rate = 0 on every path;
- pathwise convergence: RMS(ledger − accumulator) decreases strictly over n_steps 25 … 400 and its
  log-log slope against Δt is >= 0.6 (contract measured 0.73–0.77; below 1 because of the
  near-expiry gamma singularity, see the module docstring);
- mean agreement of the paired difference at n_steps = 400 (contract measured |z| <= 1.12);
- σ_R = σ_I: the mean hedged P&L is 0 within the band (contract design run z = −0.35, 1.2 s).

Sources: Phase 3 interface contract §8; SPEC_GREEKS_DISTRIBUTIONS §3.5.1; SPEC_GREEK_PNL §3.8;
ERRATA GV-14 (discount factor, Γ at σ_I), GP-03; docs/conventions.md §7 (point-in-time, explicit μ).
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from dlab.attribution import variance as V
from dlab.data.synthetic import gbm_paths
from dlab.tests._helpers import assert_mc_within, independent_seeds, loglog_slope

S0, K, T_OPT, R, Q, SIG_I = 100.0, 100.0, 0.5, 0.05, 0.02, 0.2
CELLS = [(0.08, 0.2), (0.08, 0.25), (0.0, 0.15)]
STEPS = [25, 50, 100, 200, 400]
N_PATHS = 4000


@pytest.fixture(scope="module")
def convergence_runs():
    """ledger results per (cell, n_steps), each on its own independent generator."""
    seeds = independent_seeds(len(CELLS) * len(STEPS), base=20261123)
    out, k = {}, 0
    t0 = time.perf_counter()
    for c, (mu, sig_r) in enumerate(CELLS):
        for n in STEPS:
            paths = gbm_paths(S0, mu, sig_r, n, T_OPT / n, N_PATHS, seed=seeds[k])
            out[(c, n)] = V.hedged_pnl_ledger(paths, K=K, T=T_OPT, r=R, q=Q, sigma_implied=SIG_I)
            k += 1
    print(f"convergence runs: {len(CELLS) * len(STEPS)} ledgers of {N_PATHS} paths in "
          f"{time.perf_counter() - t0:.2f} s")
    return out


def test_costs_lower_pnl_on_every_path():
    paths = gbm_paths(S0, 0.08, 0.25, 50, T_OPT / 50, 500, seed=independent_seeds(3)[2])
    free = V.hedged_pnl_ledger(paths, K=K, T=T_OPT, r=R, q=Q, sigma_implied=SIG_I, N=-10.0)
    paid = V.hedged_pnl_ledger(paths, K=K, T=T_OPT, r=R, q=Q, sigma_implied=SIG_I, N=-10.0, cost_rate=0.0005)
    assert np.all(paid.pnl < free.pnl)
    assert "transaction_costs_zero" in free.flags and "transaction_costs_zero" not in paid.flags
    # costs do not enter the accumulator
    np.testing.assert_array_equal(paid.accumulator, free.accumulator)


def test_pathwise_convergence(convergence_runs):
    for c, cell in enumerate(CELLS):
        rms = np.array([np.sqrt(np.mean(convergence_runs[(c, n)].difference ** 2)) for n in STEPS])
        dts = T_OPT / np.array(STEPS, dtype=float)
        slope = loglog_slope(dts, rms)
        print(f"cell (mu, sigma_R) = {cell}: RMS {np.array2string(rms, precision=4)}, slope vs dt {slope:.3f} "
              "(measured 0.73-0.77)")
        assert np.all(np.diff(rms) < 0)
        assert slope >= 0.6


def test_mean_agreement_ledger_vs_accumulator(convergence_runs):
    est, se = [], []
    for c in range(len(CELLS)):
        d = convergence_runs[(c, 400)].difference
        est.append(d.mean())
        se.append(d.std(ddof=1) / np.sqrt(d.size))
    z = np.abs(est) / np.sqrt(np.array(se) ** 2 + (2e-5 * S0) ** 2)
    print(f"paired difference means {np.array2string(np.array(est), precision=5)}, |z| {np.round(z, 2)} "
          "(measured <= 1.12)")
    assert_mc_within(est, se, 0.0, n_tests=3, abs_floor=2e-5 * S0)


def test_realized_equals_implied_mean_pnl_zero():
    t0 = time.perf_counter()
    paths = gbm_paths(S0, 0.08, SIG_I, 252, T_OPT / 252, 20000, seed=independent_seeds(4)[3])
    res = V.hedged_pnl_ledger(paths, K=K, T=T_OPT, r=R, q=Q, sigma_implied=SIG_I)
    elapsed = time.perf_counter() - t0
    m, se = res.mean["pnl"], res.stderr["pnl"]
    print(f"sigma_R = sigma_I: mean P&L {m:.5f}, se {se:.5f}, z {m / np.hypot(se, 2e-5 * S0):.2f}, "
          f"{elapsed:.2f} s (design run z = -0.35, 1.2 s)")
    assert_mc_within(m, se, 0.0, abs_floor=2e-5 * S0)
