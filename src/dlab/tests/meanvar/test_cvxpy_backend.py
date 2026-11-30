"""MV-G23: the optional cvxpy backend (``method="cvxpy"``, contract MV3 f).

Without the extra the call raises the ``require_extra`` ImportError naming the ``opt`` extra; with it the result
equals the exact enumeration (skipped with "missing extra: cvxpy" when cvxpy is absent, as in both CI venvs).

Sources: Phase 8 contract §0.1 (D2), §0.3 MV3 (f), §4.2 MV-G23; owner question 11.
"""
from __future__ import annotations

import importlib.util

import pytest

from dlab.meanvar.frontier import gmv
from dlab.meanvar.solvers import solve_target
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om

HAVE_CVXPY = importlib.util.find_spec("cvxpy") is not None


@pytest.fixture(scope="module")
def u4():
    mu, S = om.universe("U4")
    return MeanVarInputs.from_moments(mu, S)


@pytest.mark.skipif(HAVE_CVXPY, reason="cvxpy is installed here: the missing-extra refusal is not testable")
def test_without_the_extra_the_error_names_opt(u4):
    with pytest.raises(ImportError, match=r"\[opt\]"):
        solve_target(u4, 0.09, method="cvxpy")
    with pytest.raises(ImportError, match=r"\[opt\]"):
        gmv(u4, method="cvxpy")


@pytest.mark.skipif(not HAVE_CVXPY, reason="missing extra: cvxpy")
def test_cvxpy_equals_the_exact_enumeration(u4):                        # pragma: no cover - extra absent in CI
    mu, S = om.universe("U4")
    for E in (0.08, 0.1, 0.12):
        pt = solve_target(u4, E, method="cvxpy")
        x, _ = om.exact_target(mu, S, E)
        assert pt.status in ("polished", "converged")
        assert_close(pt.x, x, atol=1e-6)
