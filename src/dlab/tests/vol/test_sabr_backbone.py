"""SABR backbone estimate of β (contract SB11, §6.2 SB-G15; gate G5).

OLS of ln σ_ATM on ln F, β̂ = 1 + slope (Hagan S5). References: the exact backbone σ = αF^{β−1} (closed form,
β̂ = β), the oracle's OLS on the S3-corrected ATM vols (``_p7_oracle.sabr.backbone_ols``) and an in-test
``numpy.polyfit`` with its covariance for the SE.

Sources: Phase 7 contract §0.3 SB11, §0.5 (labels), §6.2 SB-G15; Hagan et al. (2002) S5.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

FS = np.linspace(0.03, 0.07, 41)


@pytest.mark.replication
@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_sb_g15_exact_backbone_recovers_beta(beta):
    fit = sabr.backbone_beta(FS, 0.03 * FS ** (beta - 1.0))
    assert_close(fit.beta, beta, atol=1e-6, label="exact backbone")
    assert fit.n == 41 and fit.measure == "P"
    assert_close(fit.intercept, math.log(0.03), atol=1e-10, label="intercept ln alpha")


@pytest.mark.replication
@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_sb_g15_s3_correction_biases_the_estimate(beta):
    """With the S3 ATM correction (α .03, ρ −.3, ν .4, T 2) β̂ is −0.069371 / 0.501650 (truth 0 / 0.5)."""
    s_atm = np.array([O.hagan_atm_vol(F, 2.0, 0.03, beta, -0.3, 0.4) for F in FS])
    fit = sabr.backbone_beta(FS, s_atm)
    ref = O.backbone_ols(FS, s_atm)
    assert_close(fit.beta, ref["beta"], atol=1e-6, label="corrected beta_hat")
    assert_close(fit.se, ref["se"], rtol=1e-10, label="se")
    slope, cov = np.polyfit(np.log(FS), np.log(s_atm), 1, cov="unscaled")
    resid = np.log(s_atm) - np.polyval(slope, np.log(FS))
    se_np = math.sqrt(cov[0, 0] * float(resid @ resid) / (FS.size - 2))
    assert_close(fit.se, se_np, rtol=1e-8, label="se numpy")
    assert abs(fit.beta - beta) > 1e-3                 # the O(T) bias is visible
    assert "O(T)" in fit.note and "fit_smile" in fit.note


def test_two_points_give_a_nan_se():
    fit = sabr.backbone_beta([0.04, 0.05], [0.2, 0.18])
    assert math.isnan(fit.se) and math.isfinite(fit.beta) and fit.n == 2


def test_nan_pair_propagates():
    fit = sabr.backbone_beta([0.04, 0.05, 0.06], [0.2, np.nan, 0.17])
    assert math.isnan(fit.beta) and math.isnan(fit.se) and fit.n == 3 and "NaN" in fit.note


@pytest.mark.parametrize("F, s, name", [([0.04, -0.05], [0.2, 0.2], "F"), ([0.04, 0.05], [0.2, 0.0], "sigma_atm"),
                                        ([0.04, np.inf], [0.2, 0.2], "F"), ([0.04, 0.05], [0.2, -np.inf], "sigma_atm"),
                                        ([0.04], [0.2], "F"), ([0.04, 0.04], [0.2, 0.21], "F"),
                                        ([0.04, 0.05, 0.06], [0.2, 0.2], "sigma_atm"),
                                        ([[0.04, 0.05]], [[0.2, 0.2]], "sigma_atm")])
def test_invalid_inputs_raise(F, s, name):
    with pytest.raises(ValueError, match="F|sigma_atm"):
        sabr.backbone_beta(F, s)


def test_result_is_immutable():
    fit = sabr.backbone_beta(FS, 0.03 / FS)
    with pytest.raises(AttributeError):
        fit.beta = 1.0
    assert type(fit.beta) is float and type(fit.se) is float and type(fit.n) is int
