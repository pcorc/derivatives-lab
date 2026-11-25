"""Law moments and the innovation log-density kernels (contract §4.4 "G-LAWS" row; gate G3a part).

G3a scope: ``Normal`` and ``StudentT`` moments (E|z|, κ⁻ = E[z²·1(z<0)], P(z<0), skewness, excess kurtosis)
and the R1 kernels ``std_normal_logpdf`` / ``std_t_logpdf`` that ``volforecast.innovations`` (B4) uses for
the QMLE. The skewed laws (mixture, the GV-07 skew-normal evidence) join at G3.

Goldens (Appendix A "G-LAWS", R-exact M9 / GV-07): computed in the test by
``dlab.tests._p6_oracle.distributions`` (closed forms ``normal_moments``, ``std_t_eabs``,
``std_t_moments``, ``std_t_logpdf_m9``, ``std_t_logpdf_scipy``, ``std_t_loglik_m9``) and by the oracle's
log-space quadrature of the LIBRARY density; the stored ``GOLDENS["G-LAWS"]`` values are re-asserted at
rel 1e-12 (stored on scipy 1.18; elementary functions, so well inside the cross-venv rel 1e-11 rule).

Sources: Phase 6 interface contract §0.3 DL2, §4.1, §4.4, Appendix A; SPEC_GREEKS §3.9 (std-t loglik,
EGARCH E|z|), §5.3; ERRATA GV-07 (κ⁻ is the GJR moment), "claims verified correct" M9.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats

from dlab.distributions.laws import Normal, StudentT, std_normal_logpdf, std_t_logpdf
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD
from dlab.tests.distributions import _oracle_b3 as B

NUS = (2.05, 3.0, 4.0, 5.0, 8.0, 30.0)
G_LAWS = OD.GOLDENS["G-LAWS"]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _quad(law, g, **kw):
    return OD.moment_quad(B.LawDensity(law), g, **kw)


# --------------------------------------------------------------------------------------------------- #
# moments
# --------------------------------------------------------------------------------------------------- #
def test_normal_moments_closed_form_and_quadrature():
    law, ref = Normal(), OD.normal_moments()
    assert_close(law.mean_abs(), ref["eabs"], rtol=1e-15, label="E|z| = sqrt(2/pi)")
    assert_close(law.mean_abs(), G_LAWS.values["normal_eabs"], rtol=1e-12)
    assert_close(law.mean_abs(), _quad(law, abs), rtol=1e-13, label="E|z| quad")
    assert_close(law.prob_negative(), 0.5, rtol=1e-15)
    assert_close(law.second_moment_negative(), G_LAWS.values["kappa_minus_symmetric"], rtol=1e-15)
    assert_close(law.second_moment_negative(), _quad(law, lambda z: z * z, hi=0.0), atol=1e-13, label="kappa-")
    assert_close(law.prob_negative(), _quad(law, lambda z: 1.0, hi=0.0), atol=1e-13, label="P(z<0)")
    assert_close(law.skewness(), 0.0, atol=1e-300)
    assert_close(law.excess_kurtosis(), 0.0, atol=1e-300)
    assert_close(_quad(law, lambda z: z ** 4) - 3.0, law.excess_kurtosis(), atol=1e-12, label="exkurt quad")
    for m in (law.mean_abs(), law.prob_negative(), law.second_moment_negative(), law.skewness(),
              law.excess_kurtosis()):
        assert type(m) is float


@pytest.mark.parametrize("nu", NUS)
def test_student_t_moments_m9_and_kappa_minus(nu):
    """E|z| (spec claim M9) against the oracle closed form and quadrature; κ⁻ = ½ (GV-07) and P(z<0) = ½
    against quadrature of the library density."""
    law = StudentT(nu=nu)
    assert_close(law.mean_abs(), OD.std_t_eabs(nu), rtol=1e-13, label=f"M9 E|z| nu {nu}")
    assert_close(law.mean_abs(), G_LAWS.values["std_t_eabs"][nu], rtol=1e-12, label="stored golden")
    assert_close(law.mean_abs(), _quad(law, abs), rtol=1e-13, label="E|z| quad")
    assert_close(law.second_moment_negative(), 0.5, rtol=1e-15)
    assert_close(law.second_moment_negative(), _quad(law, lambda z: z * z, hi=0.0),
                 atol=1e-12, label="kappa- quad")
    assert_close(law.prob_negative(), _quad(law, lambda z: 1.0, hi=0.0), atol=1e-13, label="P(z<0) quad")
    ref = OD.std_t_moments(nu)
    if nu > 4.0:
        assert_close(law.excess_kurtosis(), ref["exkurt"], rtol=1e-15)
        assert_close(law.excess_kurtosis(), G_LAWS.values["std_t_exkurt"].get(nu, ref["exkurt"]), rtol=1e-12)
        assert_close(_quad(law, lambda z: z ** 4) - 3.0, law.excess_kurtosis(), rtol=1e-11, label="z^4 quad")
    else:
        assert math.isinf(law.excess_kurtosis()) and law.excess_kurtosis() > 0.0
    if nu > 3.0:
        assert_close(law.skewness(), 0.0, atol=1e-300)
    else:
        assert math.isnan(law.skewness())          # E|z|^3 = +inf: the skewness does not exist


def test_student_t_eabs_tends_to_the_normal_value():
    for nu, tol in ((1e4, 1e-4), (1e8, 1e-8), (1e12, 1e-12)):
        assert_close(StudentT(nu=nu).mean_abs(), OD.SQRT_2_OVER_PI, rtol=tol, label=f"nu {nu:g}")


# --------------------------------------------------------------------------------------------------- #
# kernels
# --------------------------------------------------------------------------------------------------- #
def test_std_normal_logpdf_kernel():
    z = np.array([-40.0, -3.0, -0.5, 0.0, 1e-8, 1.5, 7.0])
    assert_close(std_normal_logpdf(z), OD.std_normal_logpdf(z), rtol=1e-15, atol=1e-15)
    assert_close(std_normal_logpdf(z), stats.norm.logpdf(z), rtol=1e-15, atol=1e-15)
    assert_close(std_normal_logpdf(z), Normal().logpdf(z), rtol=1e-15, atol=1e-300, label="wiring")
    assert type(std_normal_logpdf(0.3)) is float
    out = std_normal_logpdf([0.3])
    assert isinstance(out, np.ndarray) and out.shape == (1,)


@pytest.mark.parametrize("nu", NUS + (100.0, 500.0))
def test_std_t_logpdf_kernel_matches_m9_and_scipy(nu):
    z = np.array([-1e6, -12.0, -3.1, -0.4, 0.0, 0.7, 2.5, 30.0, 1e4])
    got = std_t_logpdf(z, nu)
    assert_close(got, OD.std_t_logpdf_m9(z, nu), rtol=1e-13, atol=1e-13, label="M9 form")
    assert_close(got, OD.std_t_logpdf_scipy(z, nu), rtol=1e-13, atol=1e-13, label="scipy t with scale")
    assert_close(got, StudentT(nu=nu).logpdf(z), rtol=1e-15, atol=1e-300, label="wiring: law.logpdf")


def test_std_t_logpdf_broadcasts_over_z_and_nu():
    z = np.array([-2.0, 0.0, 1.3])
    nu = np.array([[3.0], [6.0]])
    got = std_t_logpdf(z, nu)
    assert got.shape == (2, 3)
    assert_close(got, OD.std_t_logpdf_m9(*np.broadcast_arrays(z, nu)), rtol=1e-13, atol=1e-13)
    assert type(std_t_logpdf(0.3, 5.0)) is float
    assert std_t_logpdf(0.3, [5.0]).shape == (1,) and std_t_logpdf([0.3], 5.0).shape == (1,)


def test_std_t_loglik_golden_m9():
    """Appendix A G-LAWS: ℓ_t = ln f_t(ε/σ) − ½ ln σ² (M9) at σ² 0.013, ν 5 (recomputed and stored)."""
    st = G_LAWS.setup
    z, s2, nu = np.array(st["loglik_z"]), st["loglik_sigma2"], st["loglik_nu"]
    eps = z * math.sqrt(s2)
    got = std_t_logpdf(eps / math.sqrt(s2), nu) - 0.5 * math.log(s2)
    assert_close(got, OD.std_t_loglik_m9(eps, s2, nu), rtol=1e-13, atol=1e-14, label="M9 loglik")
    assert_close(got, G_LAWS.values["std_t_loglik_m9"], rtol=1e-12, label="stored golden")


@pytest.mark.parametrize("nu", (1e8, 1e12))
def test_std_t_logpdf_large_nu_follows_the_hermite_correction(nu):
    """ln f_ν(z) = ln φ(z) + (z⁴ − 6z² + 3)/(4ν) + O(ν⁻²) (unit-variance t; first-order Edgeworth term).

    Regression for the log-constant: the spec-literal lnΓ((ν+1)/2) − lnΓ(ν/2) difference cancels
    catastrophically (error 1.0e-8 at ν 1e8, 1.9e-4 at 1e12; probe ``scratchpad/b3/probe_g3a.py``); the
    library uses the identical −ln B(ν/2, ½) − ½ ln(ν − 2) (``scipy.special.betaln``)."""
    z = np.linspace(-3.0, 3.0, 13)
    ref = stats.norm.logpdf(z) + (z ** 4 - 6.0 * z ** 2 + 3.0) / (4.0 * nu)
    assert_close(std_t_logpdf(z, nu), ref, atol=2e-12, label=f"nu {nu:g}")
