"""A10 limit edges by exact sup-CDF distances (contract §9.2 DG-G4, DG-G8; ERRATA GV-32).

Golden source: ``dlab.tests._p8_oracle.dgraph``: 60-digit decimal arithmetic from exact integer combinatorics for
the discrete-discrete edges 4, 6, 7, 8 (``method="exact"``), both sides of every jump for 11 and 13, and for the
continuous edges 20, 21, 24, 29 the reader's fine-grid maximum (contract tolerance rtol 1e-4) and its refined
supremum (``refine=True``; checked at rtol 1e-8). Distances strictly decrease along k = 10, 100, 1000; the
last-two ratio is ≈ √10 for edges 11, 13, 21 (skewness O(k^{-1/2})) and ≈ 10 for the others.

Sources: SPEC_GREEKS §4.1 limit edges, §6 A10; Phase 8 interface contract §0.3 DG2, §9.2 DG-G4, DG-G8;
specs/COMPONENT_CATALOG.md GV.C16; ERRATA GV-32.
"""
from __future__ import annotations

import math

import pytest

from dlab.distributions import relationships as R
from dlab.distributions.sampling import verify_edge
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import dgraph as O

DISCRETE = (4, 6, 7, 8, 11, 13)
CONTINUOUS = (20, 21, 24, 29)
SQRT10 = (11, 13, 21)


@pytest.fixture(scope="module")
def mine():
    return {e: tuple(R.limit_distance(e, k) for k in R.DEFAULT_LADDER) for e in O.LIMIT_EDGES}


@pytest.mark.parametrize("eid", DISCRETE)
def test_discrete_limit_distances_equal_the_exact_oracle(mine, eid):
    assert_close(mine[eid], O.limit_distances(eid, method="exact"), rtol=1e-10)


@pytest.mark.parametrize("eid", CONTINUOUS)
def test_continuous_limit_distances_equal_the_refined_supremum(mine, eid):
    assert_close(mine[eid], O.limit_distances(eid, refine=True), rtol=1e-8)
    assert_close(mine[eid], O.GOLDENS["DG-G4"].values[str(eid)], rtol=1e-4)     # the grid golden (contract)


@pytest.mark.parametrize("eid", O.LIMIT_EDGES)
def test_strictly_decreasing_with_the_expected_rate(mine, eid):
    d = mine[eid]
    assert d[0] > d[1] > d[2] > 0.0
    target = math.sqrt(10.0) if eid in SQRT10 else 10.0
    assert 0.85 * target <= d[1] / d[2] <= 1.15 * target, (eid, d[1] / d[2])


@pytest.mark.parametrize("eid", O.LIMIT_EDGES)
def test_verdict_records_the_ladder(mine, eid):
    v = verify_edge(eid)
    assert v.method == "exact_limit" and v.passed and v.ks == (10, 100, 1000)
    assert_close(v.distances, mine[eid], rtol=1e-15)
    assert_close(v.statistic, mine[eid][-1], rtol=1e-15)
    assert math.isnan(v.p_value)
    assert v.diagnostics["limit_parameter"] == O.LIMIT_LADDER[eid]


def test_custom_ladder():
    v = verify_edge(8, ks=(20, 200))
    assert v.passed and v.ks == (20, 200) and len(v.distances) == 2
    assert_close(v.distances, [O.limit_distance(8, 20), O.limit_distance(8, 200)], rtol=1e-10)
    w = verify_edge(11, ks=(10, 11, 12, 13))        # even a unit-step ladder decreases for edge 11
    assert w.passed
    assert_close(w.distances, [O.binomial_normal_sup(n, 0.5) for n in (10, 11, 12, 13)], rtol=1e-9)


@pytest.mark.parametrize("p, key", [(0.5, "p0.5"), (0.3, "p0.3")])
def test_dg_g8_binomial_normal_exact_kolmogorov(p, key):
    got = [R.binomial_normal_distance(n, p) for n in (10, 100, 1000)]
    assert_close(got, [O.binomial_normal_sup(n, p) for n in (10, 100, 1000)], rtol=1e-9)
    assert_close(got, O.GOLDENS["DG-G8"].values[key], rtol=1e-9)


def test_edge11_at_half_is_the_binomial_normal_distance():
    assert_close([R.limit_distance(11, k) for k in R.DEFAULT_LADDER],
                 [R.binomial_normal_distance(k, 0.5) for k in R.DEFAULT_LADDER], rtol=1e-15)
    assert_close(R.binomial_normal_distance(10, 0.5), 0.123046875, rtol=1e-12)   # 63/512, exact


def test_hypergeometric_with_n_equal_10_is_degenerate_so_the_ladder_starts_at_100():
    # GV-32: N = 10 with 10 draws takes the whole urn; the ladder uses N = 10k >= 100
    assert R.limit_parameter(7, 10) == 100
