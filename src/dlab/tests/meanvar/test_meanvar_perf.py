"""MV-G22: one cold normalized SLSQP target solve at N = 100 (performance guard).

Observed ≈ 0.035 s / 19 iterations on scipy 1.18 (ERRATA MK-09 quotes 0.33 s unnormalized); the bound is 3 s, best
of two (contract §13.4: ≥ 3× the measured median, never < 1 s). The solution must also pass the KKT check.

Sources: Phase 8 contract §4.2 MV-G22, §13.4; ERRATA MK-09.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from dlab.meanvar.solvers import solve_target
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._p8_oracle import meanvar as om


@pytest.mark.performance
def test_cold_slsqp_solve_n100_mv_g22():
    mu, S = om.random_universe(np.random.default_rng(100), 100)
    inp = MeanVarInputs.from_moments(mu, S)
    E = float(np.quantile(mu, 0.8))
    best = np.inf
    pt = None
    for _ in range(2):
        t = time.perf_counter()
        pt = solve_target(inp, E)
        best = min(best, time.perf_counter() - t)
    assert best <= 3.0, best
    assert pt.status in ("polished", "converged", "retried")
    assert pt.kkt["stationarity"] <= 1e-4
