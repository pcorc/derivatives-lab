"""check_chain on Monte Carlo marks with standard errors (contract §8.1 mc_alpha, §8.3).

MC band: z sum_k |w_k| SE_k with z = Phi^-1(1 - alpha/(2m)), m = number of comparisons that have a
Monte Carlo leg (Bonferroni over the whole report; ERRATA ME-21). sum |w_k| SE_k bounds the SD of
any linear combination whatever the correlation between legs (strikes priced on common paths), so
the band is conservative.

Marks: ``dlab.models.monte_carlo.price`` (exact GBM terminal sampling, with its ``stderr``) on
independent seeds per (chain, expiry, right) from ``dlab.tests._helpers.independent_seeds``.
Acceptance: zero ERROR findings over the seeded chains; planted violations outside the band are
detected, inside it are not.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.diagnostics.rational_bounds import TolerancePolicy, check_chain
from dlab.models import monte_carlo
from dlab.tests import _p5_oracle as orc
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds

S, SIG = 100.0, 0.25
K = np.array([75.0, 85.0, 92.5, 100.0, 107.5, 115.0, 130.0])
TAUS = [0.5, 1.5]
N_PATHS = 20_000


def _mc_chain(r, q, seeds):
    calls, puts, cse, pse = [], [], [], []
    for j, t in enumerate(TAUS):
        c = monte_carlo.price(S, K, t, r, SIG, q, "call", n_paths=N_PATHS, seed=seeds[2 * j])
        p = monte_carlo.price(S, K, t, r, SIG, q, "put", n_paths=N_PATHS, seed=seeds[2 * j + 1])
        calls.append(c.price)
        cse.append(c.stderr)
        puts.append(p.price)
        pse.append(p.stderr)
    return [K] * len(TAUS), calls, puts, cse, pse


@pytest.mark.parametrize("case, r, q", [(0, 0.05, 0.0), (1, 0.03, 0.04), (2, 0.0, 0.02)])
def test_mc_chains_have_no_error_findings(case, r, q):
    """Three independent seeded chains per (r, q): zero ERROR findings; the report records the
    Bonferroni z it used."""
    seeds = independent_seeds(3 * 2 * len(TAUS), base=20261124 + case)
    for k in range(3):
        Ks, calls, puts, cse, pse = _mc_chain(r, q, seeds[4 * k:4 * k + 4])
        rep = check_chain(S, Ks, TAUS, calls, puts, r=r, q=q, call_stderr=cse, put_stderr=pse,
                          measure="Q")
        assert rep.n_errors == 0, rep.findings[:3]
        m = rep.diagnostics["n_mc_comparisons"]
        assert m > 0
        assert_close(rep.z_used, bonferroni_z(m, 0.01), rtol=1e-12, label="Bonferroni z")


def _deterministic_chain_with_se(se_value=0.02):
    Ks = [K] * len(TAUS)
    calls = [orc.bs(S, K, t, 0.05, SIG, 0.0, "call") for t in TAUS]
    puts = [orc.bs(S, K, t, 0.05, SIG, 0.0, "put") for t in TAUS]
    se = [np.full(K.size, se_value) for _ in TAUS]
    return Ks, calls, puts, se


def test_planted_violation_inside_band_not_flagged_outside_flagged():
    Ks, calls, puts, se = _deterministic_chain_with_se()
    rep = check_chain(S, Ks, TAUS, calls, puts, r=0.05, call_stderr=se, put_stderr=se)
    z = rep.z_used
    band = z * (0.02 + 0.02)                    # parity: two legs with SE 0.02 each
    puts_in = [p.copy() for p in puts]
    puts_in[0][3] += 0.9 * band
    rep = check_chain(S, Ks, TAUS, calls, puts_in, r=0.05, call_stderr=se, put_stderr=se)
    assert "B16.parity" not in {f.check_id for f in rep.findings}
    puts_out = [p.copy() for p in puts]
    puts_out[0][3] += 20.0 * band
    rep = check_chain(S, Ks, TAUS, calls, puts_out, r=0.05, call_stderr=se, put_stderr=se)
    par = [f for f in rep.findings if f.check_id == "B16.parity"]
    assert len(par) == 1 and par[0].severity == "ERROR"
    assert_close(par[0].tol_used, band, rtol=1e-12, label="MC band")
    assert (par[0].expiry_index, par[0].strike_indices) == (0, (3,))


def test_mc_alpha_widens_or_narrows_the_band():
    Ks, calls, puts, se = _deterministic_chain_with_se()
    a = check_chain(S, Ks, TAUS, calls, puts, r=0.05, call_stderr=se, put_stderr=se,
                    policy=TolerancePolicy(mc_alpha=0.05))
    b = check_chain(S, Ks, TAUS, calls, puts, r=0.05, call_stderr=se, put_stderr=se,
                    policy=TolerancePolicy(mc_alpha=0.001))
    assert a.z_used < b.z_used
    assert a.diagnostics["n_mc_comparisons"] == b.diagnostics["n_mc_comparisons"]


def test_nan_stderr_leaves_comparison_unevaluated():
    Ks, calls, puts, se = _deterministic_chain_with_se()
    se = [s.copy() for s in se]
    se[1][2] = np.nan
    rep = check_chain(S, Ks, TAUS, calls, puts, r=0.05, call_stderr=se, put_stderr=se)
    assert rep.passed and rep.diagnostics["n_nonfinite_comparisons"]["B16.parity"] == 1
