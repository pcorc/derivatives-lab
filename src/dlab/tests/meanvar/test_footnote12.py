"""MV-G20: footnote 12 / Fig. 7 segment variance (ERRATA MK-05, MK-15).

Rank-1 Σ = vv'. v (.2, −.1, .15), x (2/3, 1/3, 0), y (0, 1, 0): equal V .01 and ρ = −1, so V(λ) =
(0.01, 0.0025, 0, 0.0025, 0.01) on λ (0, .25, .5, .75, 1) (strict decrease; MK-05's flawed test design). Same-sign
v (.2, .1, .15), x (0, .5, .5), y (.25, .75, 0): ρ = +1 and V ≡ 0.015625 (the equality branch, MK-15). The general
identity V(λ) = V[1 − 2λ(1 − λ)(1 − ρ)] for equal-V endpoints is checked on U4. atol 1e-15 / rtol 1e-12.

Sources: Phase 8 contract §4.2 MV-G20; SPEC_markowitz_1952 §4 Fig. 7, §9.3.1; ERRATA MK-05, MK-15.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.meanvar.portfolio import segment_variance
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


def _rank1(v):
    v = np.asarray(v, dtype=float)
    return MeanVarInputs.from_moments(np.array([0.05, 0.07, 0.09]), np.outer(v, v))


@pytest.mark.parametrize("tag, case", [("neg", om.FN12_NEG), ("pos", om.FN12_POS)])
def test_rank_one_segments_mv_g20(tag, case):
    v, x, y = case
    g = om.recompute_golden("MV-G20")[f"fn12_{tag}_V"]
    out = segment_variance(x, y, _rank1(v), om.FN12_LAMBDAS)
    assert_close(out, g, atol=1e-15)
    if tag == "neg":
        assert_close(out, [0.01, 0.0025, 0.0, 0.0025, 0.01], atol=1e-15)
    else:
        assert_close(out, 0.015625, atol=1e-15)


def test_equal_variance_identity_on_u4():
    mu, S = om.universe("U4")
    inp = MeanVarInputs.from_moments(mu, S)
    x = np.array([0.4, 0.3, 0.2, 0.1])
    # a second portfolio with the same V: scale the deviation from the GMV along a fixed zero-sum direction
    d = np.array([0.1, -0.3, 0.1, 0.1])
    Vx = float(x @ S @ x)
    a, b = float(d @ S @ d), 2.0 * float(x @ S @ d)
    t = -b / a                                            # V(x + t d) = Vx + bt + at² = Vx
    y = x + t * d
    assert_close(float(y @ S @ y), Vx, rtol=1e-12)
    rho = float(x @ S @ y) / Vx
    lam = np.linspace(0.0, 1.0, 11)
    assert_close(segment_variance(x, y, inp, lam), Vx * (1.0 - 2.0 * lam * (1.0 - lam) * (1.0 - rho)), rtol=1e-12)
    assert np.all(segment_variance(x, y, inp, lam) <= Vx * (1.0 + 1e-12))


def test_scalar_and_shape_handling():
    mu, S = om.universe("FIG2")
    inp = MeanVarInputs.from_moments(mu, S)
    x, y = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]
    assert isinstance(segment_variance(x, y, inp, 0.5), float)
    assert segment_variance(x, y, inp, np.zeros((2, 3))).shape == (2, 3)
    assert_close(segment_variance(x, y, inp, [0.0, 1.0]), [S[1, 1], S[0, 0]], rtol=1e-15)
    with pytest.raises(ValueError, match="y"):
        segment_variance(x, [0.5, 0.5], inp, 0.5)
    with pytest.raises(ValueError, match="lam"):
        segment_variance(x, y, inp, float("inf"))
