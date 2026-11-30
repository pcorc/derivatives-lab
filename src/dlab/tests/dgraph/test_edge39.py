"""Edge 39 (Exponential → Uniform) under the scale convention (contract §9.2 DG-G5; ERRATA GV-31).

With X ~ Exponential(scale λ) the printed e^{−λX} has law u^{1/λ²} (exact KS distance 4^{−1/3} − 4^{−4/3} =
0.4724704 at λ 2), while the corrected e^{−X/λ} is Uniform(0, 1). The verdict tests the corrected form and
records the printed one on the same draws as a failing negative control. At λ = 1 the two coincide, so tests use
λ = 2. Golden source: ``dlab.tests._p8_oracle.dgraph`` (exact distance and argmax) and the closed form here.

Sources: SPEC_GREEKS §4.1 edge 39 and the parameterization warning; Phase 8 interface contract §9.2 DG-G5;
ERRATA GV-31.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.distributions import relationships as R
from dlab.distributions.sampling import verify_edge
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import dgraph as O

EXACT = 4.0 ** (-1.0 / 3.0) - 4.0 ** (-4.0 / 3.0)


@pytest.fixture(scope="module")
def v39():
    return verify_edge(39, n=100_000, seed=O.KS_SEED)


def test_corrected_form_passes_at_lambda_2(v39):
    assert R.KS_SCALE == 2.0
    assert v39.passed and v39.p_value > 1e-3 / 28


def test_printed_form_is_recorded_as_failing(v39):
    pf = v39.diagnostics["printed_form"]
    assert pf["passed"] is False and pf["p_value"] < 1e-3 / 28
    assert abs(pf["statistic"] - 0.47247) < 0.01
    assert_close(pf["exact_distance"], EXACT, rtol=1e-12)
    assert_close(pf["exact_distance"], O.edge39_printed_distance(2.0), rtol=1e-12)
    assert pf["errata"] == "GV-31"


def test_printed_form_draws_have_law_u_to_the_one_over_lambda_squared():
    rng = np.random.default_rng(7)
    x = O.edge39_printed_sample(200_000, rng)
    from scipy import stats

    r = stats.kstest(x, lambda u: O.edge39_printed_cdf(u))
    assert r.pvalue > 1e-3


@pytest.mark.parametrize("lam", [0.5, 2.0, 3.0])
def test_exact_distance_matches_the_oracle(lam):
    assert_close(R.edge39_printed_distance(lam), O.edge39_printed_distance(lam), rtol=1e-12)


def test_printed_form_is_exact_at_lambda_1():
    assert R.edge39_printed_distance(1.0) == 0.0 == O.edge39_printed_distance(1.0)


def test_bad_lambda_raises():
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "2"):
        with pytest.raises(ValueError, match="lam"):
            R.edge39_printed_distance(bad)
