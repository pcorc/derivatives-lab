"""MV-G7 and MV-G8: the exact parametric active-set frontier (``solvers.exact_frontier``) on U4 and seeded
universes.

MV-G7 (oracle; rtol 1e-12): U4 is interior, so the long-only GMV equals the unconstrained Σ⁻¹1/A (E = B/A,
V = 1/A). MV-G8 (oracle; corner E 1e-10): corners 0.0705943630549 (full support), 0.109828276197 (asset 1 leaves),
31/259 ({3, 4}: x (0, 0, 89/259, 170/259)), 0.13 (vertex 4, V .0784). The oracle's enumeration is independent code
(``_p8_oracle.meanvar.exact_corners``).

Sources: Phase 8 contract §0.3 MV3 (e), §4.2 MV-G7, MV-G8; catalog MK.C09; ERRATA MK-01, MK-07, MK-25.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from dlab.meanvar.solvers import exact_frontier
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


@pytest.fixture(scope="module")
def u4_front():
    mu, S = om.universe("U4")
    return exact_frontier(MeanVarInputs.from_moments(mu, S))


def test_u4_gmv_is_interior_mv_g7(u4_front):
    g = om.recompute_golden("MV-G7")
    gm = u4_front.gmv
    assert gm.status == "polished" and gm.support == (0, 1, 2, 3)
    assert_close(gm.x, g["x_gmv_long_only"], rtol=1e-12)
    assert_close(gm.x, g["x_gmv_unconstrained"], rtol=1e-12)
    assert_close(gm.E, g["B"] / g["A"], rtol=1e-12)
    assert_close(gm.V, 1.0 / g["A"], rtol=1e-12)


def test_u4_corners_mv_g8(u4_front):
    g = om.recompute_golden("MV-G8")
    assert_close(u4_front.corners_E, g["corners_E"], atol=1e-12)
    assert_close(u4_front.corners_V, g["corners_V"], rtol=1e-12)
    assert_close(u4_front.corners_x, g["corners_x"], atol=1e-12)
    assert u4_front.corner_supports == g["supports"]
    assert_close(u4_front.corners_E[2], float(Fraction(31, 259)), atol=1e-13)
    assert_close(u4_front.corners_x[2], [0.0, 0.0, 89.0 / 259.0, 170.0 / 259.0], atol=1e-13)
    assert_close(u4_front.corners_V[-1], 0.0784, rtol=1e-12)


def test_points_statuses_and_labels(u4_front):
    assert u4_front.method == "active_set"
    assert u4_front.statuses == ("polished", "polished", "polished", "endpoint")
    assert u4_front.endpoint.status == "endpoint" and u4_front.tie is False
    assert u4_front.degenerate is False and u4_front.measure == "P"
    assert all(p.efficient for p in u4_front.points)
    assert_close(u4_front.E, u4_front.corners_E, atol=1e-15)
    assert u4_front.diagnostics["n_supports"] == 15


def test_first_seeded_universes_match_the_oracle_corners():
    for mu, S in om.random_universes(om.MV_G10_SEED, 6):
        fr = exact_frontier(MeanVarInputs.from_moments(mu, S))
        c = om.exact_corners(mu, S)
        assert fr.corner_supports == c["supports"]
        assert_close(fr.corners_E, c["E"], atol=1e-10 * np.ptp(mu))
        assert_close(fr.corners_V, c["V"], rtol=1e-10)
        assert_close(fr.corners_x, np.array(c["x"]), atol=1e-10)


def test_stored_mv_g10_documentation_corners():
    stored = om.GOLDENS["MV-G10"].values["first_universes"]
    for (mu, S), ref in zip(om.random_universes(om.MV_G10_SEED, len(stored)), stored):
        fr = exact_frontier(MeanVarInputs.from_moments(mu, S))
        assert_close(fr.corners_E, ref["corners_E"], rtol=1e-11)
        assert_close(fr.gmv.V, ref["gmv_V"], rtol=1e-11)


def test_limits_and_degenerate_case():
    rng = np.random.default_rng(1)
    mu, S = om.random_universe(rng, 13)
    with pytest.raises(ValueError, match="inputs has N = 13"):
        exact_frontier(MeanVarInputs.from_moments(mu, S))
    mu4, S4 = om.universe("U4")
    inp = MeanVarInputs.from_moments(mu4, S4)
    with pytest.raises(ValueError, match="max_n"):
        exact_frontier(inp, max_n=13)
    with pytest.raises(ValueError, match="inputs has N = 4"):
        exact_frontier(inp, max_n=3)
    flat = exact_frontier(MeanVarInputs.from_moments(np.full(4, 0.07), S4))
    assert flat.degenerate is True and len(flat.points) == 1
    x_gmv, V_gmv, _ = om.gmv_enumeration(S4)
    assert_close(flat.gmv.x, x_gmv, atol=1e-13)
