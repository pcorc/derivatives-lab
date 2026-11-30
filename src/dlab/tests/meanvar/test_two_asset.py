"""MV-G15: two-asset closed forms (ERRATA MK-02, MK-18).

σ (.2, .3), ρ .4 → w* 33/41; σ (.1, .3), ρ .6 → w* 1.125, long-only 1; ρ 1, σ (.2, .3) → w* 3, σ_p ≈ 3.3e-16 (the
riskless short sale flagged); ρ −1 → w .6, V ≈ 0 (riskless long-only mix). Goldens: ``_p8_oracle.meanvar``
two-asset forms and exact fractions; rtol 1e-12, atol 1e-15.

Sources: Phase 8 contract §4.2 MV-G15; catalog MK.C11; ERRATA MK-02, MK-18, MK-24.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from dlab.meanvar.analytic import two_asset
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om

CASES = ((0.2, 0.3, 0.4), (0.1, 0.3, 0.6), (0.2, 0.3, 1.0), (0.2, 0.3, -1.0))


@pytest.mark.parametrize("k, case", list(enumerate(CASES)))
def test_closed_forms_mv_g15(k, case):
    g = om.recompute_golden("MV-G15")
    r = two_asset(*case)
    assert_close(r.w_star_unconstrained, g["w_star"][k], rtol=1e-12)
    assert_close(r.w_long_only, g["w_long_only"][k], rtol=1e-12)
    s1, s2, rho = case
    assert_close(r.V_long_only, om.two_asset_variance(r.w_long_only, s1, s2, rho), rtol=1e-12, atol=1e-15)
    assert_close(r.variance(r.w_star_unconstrained), r.V_min, rtol=1e-12, atol=1e-15)
    w = np.linspace(-1.0, 4.0, 2001)
    assert np.all(om.two_asset_variance(w, s1, s2, rho) >= r.V_min - 1e-15)


def test_exact_fractions():
    assert_close(two_asset(0.2, 0.3, 0.4).w_star_unconstrained, float(Fraction(33, 41)), rtol=1e-14)
    r = two_asset(0.1, 0.3, 0.6)
    assert_close([r.w_star_unconstrained, r.w_long_only], [1.125, 1.0], rtol=1e-14)
    assert r.riskless_short is False and r.degenerate is False


def test_rho_one_riskless_short_sale_mk18():
    r = two_asset(0.2, 0.3, 1.0)
    assert r.riskless_short is True
    assert_close(r.w_star_unconstrained, 3.0, rtol=1e-12)
    assert_close(math.sqrt(r.V_min), 0.0, atol=1e-15)
    assert_close(om.recompute_golden("MV-G15")["rho1_sigma_p"], 3.3306690738754696e-16, rtol=1e-11)
    assert_close(r.w_long_only, 1.0, rtol=1e-15)                            # no benefit for 0 <= w <= 1
    assert_close(r.V_long_only, 0.04, rtol=1e-12)
    assert any("MK-18" in n for n in r.diagnostics["notes"])


def test_rho_minus_one_riskless_long_mix():
    r = two_asset(0.2, 0.3, -1.0, mu1=0.08, mu2=0.12)
    assert r.riskless_long is True
    assert_close(r.w_long_only, 0.6, rtol=1e-14)
    assert_close([r.V_min, r.V_long_only], 0.0, atol=1e-15)
    assert_close(r.E_long_only, 0.6 * 0.08 + 0.4 * 0.12, rtol=1e-14)


def test_degenerate_denominator_is_flagged_not_divided():
    r = two_asset(0.2, 0.2, 1.0, mu1=0.1, mu2=0.1)
    assert r.degenerate is True
    assert math.isnan(r.w_star_unconstrained) and math.isnan(r.w_long_only)
    assert_close(r.V_min, 0.04, rtol=1e-15)
    assert math.isnan(r.E_star)


def test_means_and_validation():
    r = two_asset(0.2, 0.3, 0.4, mu1=0.06, mu2=0.1)
    w = 33.0 / 41.0
    assert_close(r.E_star, w * 0.06 + (1 - w) * 0.1, rtol=1e-13)
    assert r.E_star is not None and r.measure == "P"
    assert "standard extension, not in the 1952 paper" in r.tags
    with pytest.raises(ValueError, match="rho"):
        two_asset(0.2, 0.3, 1.2)
    with pytest.raises(ValueError, match="sigma1"):
        two_asset(-0.2, 0.3, 0.1)
    with pytest.raises(ValueError, match="mu1 and mu2"):
        two_asset(0.2, 0.3, 0.1, mu1=0.05)
    with pytest.raises(ValueError, match="sigma2"):
        two_asset(0.2, True, 0.1)
