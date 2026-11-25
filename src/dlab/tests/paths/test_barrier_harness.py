"""Barrier MC validation harness for Merton (1973) Eq. 55 (catalog ME.C16; contract §2 harness row;
ERRATA ME-03, ME-21; tier T2).

Eq. 55 prices a down-and-out call (q = 0) with barrier B(tau) = b K e^{-eta tau}, tau = T - t. On
the simulation clock t the barrier is H(t) = b K e^{-eta (T - t)} = H(0) e^{eta t}: level
b K e^{-eta T}, growth eta, log-linear in t, so the Brownian-bridge weight is exact for every
n_steps (here n 1 and 4: no discretization error at all). Each cell compares
``knock_out_call_mc`` (GBM with mu = r, Q) with the ``_p5_oracle`` Eq. 55 value (Appendix A
GV-ME-10-13, including two cases with dbar = 2(r - eta)/sigma^2 < 0). Independent seeds per cell
and one Bonferroni z over the lattice (ERRATA ME-21: never a 3-SE band over many cells). The
1e6-path x n {1, 4, 16} version is @slow.

The wiring test of ``knock_out_call_mc`` against ``dlab.models.barriers.down_and_out_call`` is the
lead's (after gate G5); this harness uses only the oracle.
"""
from __future__ import annotations

import math

import pytest

from dlab.models import paths as pe
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

CASES = tuple(O.GOLDENS["GV-ME-10-13"].values["eq55"].items())    # ((S, K, tau, r, sigma, b, eta), value)


def _lattice(n_steps_set, n_paths, base):
    cells = [(case, n) for case in CASES for n in n_steps_set]
    seeds = independent_seeds(len(cells), base=base)
    est, se, truth = [], [], []
    for ((key, golden), n), seed in zip(cells, seeds):
        S, K, tau, r, sigma, b, eta = key
        value = O.eq55_down_and_out(S, K, tau, r, sigma, b, eta)
        assert_close(value, golden, rtol=1e-12, label=f"oracle {key}")
        res = pe.knock_out_call_mc(S, K, tau, r, sigma, 0.0, H=b * K * math.exp(-eta * tau),
                                   growth=eta, n_steps=n, n_paths=n_paths, seed=seed)
        est.append(res.price)
        se.append(res.stderr)
        truth.append(value)
    return est, se, truth, len(cells)


def test_harness_covers_negative_dbar():
    """Three of the five cases have eta > r, so dbar < 0 (eta .1, .2, .2 against r .05)."""
    dbar = [2.0 * (k[3] - k[6]) / k[4] ** 2 for k, _ in CASES]
    assert len(CASES) == 5 and sum(d < 0 for d in dbar) == 3


@pytest.mark.crossval
def test_eq55_barrier_lattice():
    """5 Eq. 55 cases x n_steps {1, 4}, 2e5 paths each, z <= z_B(10)."""
    est, se, truth, m = _lattice((1, 4), 200_000, base=51_501)
    assert m == 10
    assert_mc_within(est, se, truth, n_tests=m, label="Eq. 55 lattice")


@pytest.mark.slow
@pytest.mark.crossval
def test_eq55_barrier_lattice_1e6():
    """5 Eq. 55 cases x n_steps {1, 4, 16}, 1e6 paths each, z <= z_B(15)."""
    est, se, truth, m = _lattice((1, 4, 16), 1_000_000, base=51_502)
    assert m == 15
    assert_mc_within(est, se, truth, n_tests=m, label="Eq. 55 lattice (1e6)")
