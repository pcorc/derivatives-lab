"""A10 discrete edges by exact pmf / convolution identities (contract §9.2 DG-G3; ERRATA GV-32).

Edges 1, 2, 3, 5, 9, 10, 12 hold as exact identities; the library computes them with scipy pmfs and numpy
convolutions, the oracle with its own pmfs (``dlab.tests._p8_oracle.dgraph.discrete_identity``). Both must be
float rounding only (≤ 1e-14). Edge 2 carries the trials / failures shift. No sampling and no KS on a discrete
target (KS p-values are invalid there, GV-32).

Sources: SPEC_GREEKS §4.1 edges 1-3, 5, 9, 10, 12; Phase 8 interface contract §0.3 DG2, §9.2 DG-G3; ERRATA
GV-32.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from dlab.distributions import relationships as R
from dlab.distributions.sampling import verify_edge
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import dgraph as O


@pytest.mark.parametrize("eid", O.DISCRETE_EXACT_EDGES)
def test_identity_holds_to_rounding(eid):
    assert R.discrete_identity_error(eid) <= 1e-14
    assert O.discrete_identity(eid) <= 1e-14            # the independent oracle agrees it is exact


@pytest.mark.parametrize("eid", O.DISCRETE_EXACT_EDGES)
def test_verdict_is_exact_pmf_without_sampling(eid):
    v = verify_edge(eid, seed=0)
    w = verify_edge(eid, seed=12345, n=5000)
    assert v.method == w.method == "exact_pmf" and v.passed and w.passed
    assert_close([v.statistic, w.statistic], R.discrete_identity_error(eid), atol=1e-30)   # seed-free
    assert math.isnan(v.p_value) and v.distances == () and v.sub_verdicts == ()
    assert v.seed is None and v.diagnostics["tolerance"] <= 1e-12


def test_edge2_shift_is_visible_without_it():
    """Without the shift n the convolution of trials-geometrics does not equal NB failures."""
    p, n = 0.3, 3
    g = stats.geom.pmf(np.arange(200), p)
    conv = np.convolve(np.convolve(g, g), g)[:60]
    unshifted = float(np.max(np.abs(conv[:40] - O.nbinom_pmf_failures(np.arange(40), n, p))))
    assert unshifted > 0.01
    assert R.discrete_identity_error(2) <= 1e-14


def test_non_discrete_edge_is_refused():
    with pytest.raises(ValueError, match="edge_id"):
        R.discrete_identity_error(14)
