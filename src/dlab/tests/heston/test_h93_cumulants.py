"""Cumulants of the Heston log return by a Cauchy contour FFT (Phase 8 contract §5.1, §5.2 H93-G2, H93-G3).

``heston.log_return_cumulants`` returns κ1 … κn of x = ln(S_T/S_0). Goldens come from the independent oracle
``_p8_oracle.heston93`` (paper-form CF; its own Cauchy FFT) and from the integrated-variance closed form
κ2 = E∫v + Var∫v/4 − ρ Cov(∫v, ∫√v dW_v) (HP-05), both computed inside the tests. ξ = 0 is the exact Gaussian
branch (HP-24); the excess kurtosis scales like ξ² at ρ = 0 (HP-12).

H93-G3 deviation (recorded by the oracle sub-gate): "radius .25 → 1 changes κ2 < 1e-15 rel" is below double
precision rounding of the FFT at radius .25 (measured 1.7e-13 in the oracle); the bound asserted here is 1e-12
for κ2 and 1e-7 for κ4.

Sources: Phase 8 contract §0.3 H93-1, §5.1, §5.2 H93-G2, H93-G3; ERRATA HP-05, HP-11, HP-12, HP-24.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston as H
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import heston93 as O

T = O.MARKET["T"]
CASES = ("rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4", "xi0")


def _p(case):
    return H.HESTON93_TABLE1.replace(**dict(O.CASES[case]))


@pytest.mark.replication
@pytest.mark.parametrize("case", CASES)
def test_cumulants_match_the_oracle(case):
    res = H.log_return_cumulants(T, params=_p(case))
    ref = O.cumulants(T, O.case_params(case))
    k = np.asarray(res.kappa)
    assert k.shape == (4,)
    assert_close(k[:2], ref[:2], rtol=1e-11, atol=1e-17, label=f"{case} k1 k2")
    assert_close(k[2], ref[2], rtol=1e-8, atol=1e-17, label=f"{case} k3")
    assert_close(k[3], ref[3], rtol=1e-6, atol=1e-17, label=f"{case} k4")
    st = O.cumulant_stats(ref)
    assert_close(res.mean, st["mean"], rtol=1e-11)
    assert_close(res.variance, st["variance"], rtol=1e-11)
    assert_close(res.skewness, st["skewness"], rtol=1e-8, atol=1e-12)
    assert_close(res.excess_kurtosis, st["excess_kurtosis"], rtol=1e-6, atol=1e-12)
    # the stored Appendix A values (cross-venv: rtol >= 1e-11 on kappa2)
    g = O.GOLDENS["H93-G2"].values[case]
    assert_close(res.variance, g["kappa"][1], rtol=1e-11)
    for name in ("mean", "variance", "skewness", "excess_kurtosis"):
        assert isinstance(getattr(res, name), float), name


@pytest.mark.parametrize("case", CASES)
def test_kappa2_equals_the_integrated_variance_closed_form(case):
    res = H.log_return_cumulants(T, params=_p(case))
    assert_close(res.variance, O.kappa2_closed_form(T, O.case_params(case)), rtol=1e-11)


def test_xi_ratio_of_excess_kurtosis_is_about_four_hp12():
    k1 = H.log_return_cumulants(T, params=_p("rho0")).excess_kurtosis
    k2 = H.log_return_cumulants(T, params=_p("xi0.2")).excess_kurtosis
    ref = O.GOLDENS["H93-G2"].values["xi_ratio_excess_kurtosis_0.2_over_0.1"]
    assert_close(k2 / k1, ref, rtol=1e-6)
    assert 3.99 < k2 / k1 < 4.02                                        # ∝ ξ² to leading order (HP-12)
    for case in ("rho0", "xi0.2", "xi0.4"):
        lead = O.leading_excess_kurtosis(T, O.case_params(case))
        got = H.log_return_cumulants(T, params=_p(case)).excess_kurtosis
        assert abs(got / lead - 1.0) < 0.01, case                      # leading order 3 Var∫v/(E∫v)^2


def test_xi0_is_the_exact_gaussian_branch():
    res = H.log_return_cumulants(T, params=_p("xi0"), n=6)
    w = O.int_var_mean(2.0, 0.01, 0.01, T)
    assert_close(res.kappa, [-0.5 * w, w, 0.0, 0.0, 0.0, 0.0], rtol=1e-15, atol=1e-300)
    assert res.skewness == 0.0 and res.excess_kurtosis == 0.0
    assert res.diagnostics["code"] == "exact_gaussian"
    # with carry: kappa1 = (r - q) T - vbar T / 2
    res = H.log_return_cumulants(T, params=_p("xi0"), r=0.05, q=0.02)
    assert_close(res.mean, 0.03 * T - 0.5 * w, rtol=1e-15)


def test_carry_shifts_only_the_mean():
    p = _p("rho-0.5")
    base = H.log_return_cumulants(T, params=p)
    res = H.log_return_cumulants(T, params=p, r=0.05, q=0.02)
    ref = O.cumulants(T, O.case_params("rho-0.5"), r=0.05, q=0.02)
    assert_close(res.mean, ref[0], rtol=1e-11)
    assert_close(res.mean - base.mean, 0.03 * T, rtol=1e-10)
    assert_close(np.asarray(res.kappa)[1:], np.asarray(base.kappa)[1:], rtol=1e-10, atol=1e-17)


@pytest.mark.parametrize("case", ("rho-0.5", "rho0"))
def test_h93_g3_contour_radius_stability(case):
    p = _p(case)
    k = {rad: np.asarray(H.log_return_cumulants(T, params=p, radius=rad).kappa) for rad in (0.25, 0.5, 1.0)}
    assert abs(k[0.25][1] / k[1.0][1] - 1.0) < 1e-12                    # (contract: 1e-15; see module doc)
    assert abs(k[0.5][1] / k[1.0][1] - 1.0) < 1e-12
    assert abs(k[0.25][3] / k[1.0][3] - 1.0) < 1e-7
    res = H.log_return_cumulants(T, params=p)
    d = res.diagnostics
    assert d["radius"] == 0.5 and d["n_fft"] == 256 and d["code"] == "ok"
    assert 0.0 <= d["radius_doubling_error"] < 1e-6


def test_more_cumulants_and_fewer():
    p = _p("rho-0.5")
    six = H.log_return_cumulants(T, params=p, n=6)
    assert np.asarray(six.kappa).shape == (6,)
    ref = O.cumulants(T, O.case_params("rho-0.5"), n=6)
    assert_close(np.asarray(six.kappa)[:4], ref[:4], rtol=1e-6, atol=1e-17)
    assert_close(np.asarray(six.kappa)[4], ref[4], rtol=1e-4, atol=1e-17)
    one = H.log_return_cumulants(T, params=p, n=1)
    assert np.asarray(one.kappa).shape == (1,)
    assert_close(one.variance, six.variance, rtol=1e-11)               # stats always from kappa1..kappa4
    assert_close(one.excess_kurtosis, six.excess_kurtosis, rtol=1e-6)


def test_result_fields_labels_and_read_only_arrays():
    res = H.log_return_cumulants(T, params=H.HESTON93_TABLE1)
    assert res.measure == "Q-model:heston"
    assert res.centered_on == "log_spot_return"
    assert res.T == T and res.params is H.HESTON93_TABLE1
    assert not res.kappa.flags.writeable
    with pytest.raises(Exception):
        res.mean = 0.0  # type: ignore[misc]
    for name in ("kappa", "mean", "variance", "skewness", "excess_kurtosis", "T"):
        assert name in res.units, name
    with pytest.raises(TypeError):
        res.diagnostics["code"] = "x"  # type: ignore[index]


def test_mgf_not_analytic_on_a_large_circle_gives_nan_and_a_code():
    res = H.log_return_cumulants(T, params=_p("xi0.4"), radius=300.0, n_fft=1024)
    assert res.diagnostics["code"] == "mgf_not_analytic"
    assert np.all(np.isnan(res.kappa))
    assert math.isnan(res.mean) and math.isnan(res.excess_kurtosis)
