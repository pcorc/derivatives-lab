"""Exact K_vol against exact-CIR simulation (contract §10.2 VC-G7; ERRATA VS-08).

The oracle simulates int v with noncentral chi^2 CIR transitions and Simpson's rule, and estimates
K_vol = 100 E sqrt(X) with E X as a control variate (``_p7_oracle.varswap.k_vol_mc``). The library's exact
K_vol must sit inside a Bonferroni band z <= z_B(m, .01) over the m cells of each test. The slow test is the
contract design (40k paths x 200 steps, two seeds per xi); the non-slow test is a reduced version.

Sources: Phase 7 interface contract §10.2 VC-G7, §13.4 (Monte Carlo tests); ERRATA VS-08.
"""
from __future__ import annotations

import pytest

from dlab.tests._helpers import assert_mc_within, independent_seeds
from dlab.tests._p7_oracle import varswap as O
from dlab.varswaps import convexity as C

BASE = dict(kappa=2.0, theta=0.04, v0=0.04)


@pytest.mark.slow
def test_vc_g7_exact_k_vol_inside_the_exact_cir_band():
    cells = [(xi, seed) for xi in (0.4, 0.8, 1.2) for seed in (2001, 2002)]
    for xi, seed in cells:
        est, se = O.k_vol_mc(1.0, xi=xi, n_paths=40_000, n_steps=200, seed=seed, **BASE)
        exact = C.vol_swap_strike(1.0, xi=xi, **BASE).k_vol
        assert_mc_within(est, se, exact, n_tests=len(cells), alpha=0.01, label=f"xi={xi} seed={seed}")


def test_exact_k_vol_inside_a_reduced_exact_cir_band():
    cells = [(0.4, 1.0, dict(BASE)), (1.2, 1.0, dict(BASE)), (0.8, 0.25, dict(BASE, kappa=1.0, v0=0.09))]
    for (xi, T, p), rng in zip(cells, independent_seeds(len(cells))):
        est, se = O.k_vol_mc(T, xi=xi, n_paths=8_000, n_steps=50, seed=rng, **p)
        exact = C.vol_swap_strike(T, xi=xi, **p).k_vol
        assert_mc_within(est, se, exact, n_tests=len(cells), alpha=0.01, label=f"xi={xi} T={T}")
