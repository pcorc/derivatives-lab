"""Law moments and the innovation log-density kernels (contract §4.4 "G-LAWS" row; gate G3a part).

G3a scope: ``Normal`` and ``StudentT`` moments (E|z|, κ⁻ = E[z²·1(z<0)], P(z<0), skewness, excess kurtosis)
and the R1 kernels ``std_normal_logpdf`` / ``std_t_logpdf`` that ``volforecast.innovations`` (B4) uses for
the QMLE. G3 scope: ``Laplace``, ``TruncatedStudentT``, ``PoissonNormalMixture`` and ``Cauchy`` moments, and
the §4.4 "κ⁻ skewed (GV-07)" row: the mixture's closed-form κ⁻ against quadrature (1e-13) and the oracle
goldens (1e-12), plus the test-only skew-normal(a = −4) evidence that κ⁻ ≠ P(z<0) (the oracle's Owen's T
closed form against quadrature of ``scipy.stats.skewnorm``, an independent density route, 1e-13; goldens
1e-12). The skew-normal is not a P6 library law (contract DL1; skew laws are deferred, §14): a test-only
class here shows that any protocol-conforming law carries both moments.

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

from dlab.distributions.laws import (Cauchy, Laplace, Normal, PoissonNormalMixture, StandardizedLaw, StudentT,
                                     TruncatedStudentT, std_normal_logpdf, std_t_logpdf)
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


# --------------------------------------------------------------------------------------------------- #
# G3 laws
# --------------------------------------------------------------------------------------------------- #
def _float_moments(law):
    return (law.mean_abs(), law.prob_negative(), law.second_moment_negative(), law.skewness(),
            law.excess_kurtosis())


def test_laplace_moments_closed_form_and_quadrature():
    law, ref = Laplace(), OD.laplace_moments()
    dens = B.LawDensity(law, kinks=(0.0,))
    assert_close(law.mean_abs(), ref["eabs"], rtol=1e-15, label="E|z| = 1/sqrt(2)")
    assert_close(law.mean_abs(), G_LAWS.values["laplace_eabs"], rtol=1e-12)
    assert_close(law.mean_abs(), OD.moment_quad(dens, abs), rtol=1e-13, label="E|z| quad")
    assert_close(law.excess_kurtosis(), G_LAWS.values["laplace_exkurt"], rtol=1e-15)
    assert_close(OD.moment_quad(dens, lambda z: z ** 4) - 3.0, 3.0, rtol=1e-12, label="z^4 quad")
    assert_close(law.second_moment_negative(), OD.moment_quad(dens, lambda z: z * z, hi=0.0), atol=1e-13)
    assert_close(law.prob_negative(), OD.moment_quad(dens, lambda z: 1.0, hi=0.0), atol=1e-13)
    assert_close(law.skewness(), 0.0, atol=1e-300)
    assert all(type(m) is float for m in _float_moments(law))


@pytest.mark.parametrize("nu", (2.05, 3.0, 4.0, 5.0))
def test_truncated_t_moments_against_the_oracle_and_quadrature(nu):
    """E|z| (closed form) and the excess kurtosis (GL quadrature) against the oracle's incomplete-beta
    constants (Appendix A G-TT) and against log-space quadrature of the library density; κ⁻ = P(z<0) = ½."""
    law = TruncatedStudentT(nu=nu)
    ref = OD.trunc_t_constants(nu)
    dens = B.LawDensity(law)
    assert_close(law.mean_abs(), ref["eabs"], rtol=1e-12, label="E|z| vs oracle")
    assert_close(law.mean_abs(), OD.moment_quad(dens, abs), rtol=1e-13, label="E|z| quad")
    assert_close(law.excess_kurtosis(), ref["exkurt"], rtol=1e-9, atol=1e-9, label="exkurt vs oracle")
    assert_close(law.excess_kurtosis(), OD.moment_quad(dens, lambda z: z ** 4) - 3.0, rtol=1e-11,
                 label="exkurt quad")
    assert_close(law.second_moment_negative(), OD.moment_quad(dens, lambda z: z * z, hi=0.0), atol=1e-13)
    assert_close(law.second_moment_negative(), 0.5, rtol=1e-15)
    assert_close(law.prob_negative(), 0.5, rtol=1e-15)
    assert_close(law.skewness(), 0.0, atol=1e-300)
    assert all(type(m) is float for m in _float_moments(law))


@pytest.mark.parametrize("key", ("mixture_a", "mixture_b"))
def test_mixture_moments_closed_form_quadrature_and_goldens(key):
    """§4.4 "κ⁻ skewed (GV-07)": closed forms vs log-space quadrature of the library density (1e-13), vs the
    oracle's closed forms computed in the test, and vs the stored goldens (1e-12). κ⁻ ≠ P(z<0)."""
    par = dict(zip(("lam", "mu_j", "delta", "sigma_d", "horizon"), G_LAWS.setup[key]))
    law = PoissonNormalMixture(**par)
    ref = OD.mixture_moments(*G_LAWS.setup[key])
    gold = G_LAWS.values[key]
    dens = B.LawDensity(law)
    got = {"pneg": law.prob_negative(), "kneg": law.second_moment_negative(), "eabs": law.mean_abs(),
           "skew": law.skewness(), "exkurt": law.excess_kurtosis(), "s": law.s,
           "sigma_total": law.sigma_total, "mu": -law.log_mgf(law.s)}
    for name, v in got.items():
        assert_close(v, ref[name], rtol=1e-13, atol=1e-15, label=f"{name} vs oracle")
        assert_close(v, gold[name], rtol=1e-12, atol=1e-15, label=f"{name} vs golden")
    assert_close(got["pneg"], OD.moment_quad(dens, lambda z: 1.0, hi=0.0), atol=1e-13, label="P(z<0) quad")
    assert_close(got["kneg"], OD.moment_quad(dens, lambda z: z * z, hi=0.0), atol=1e-13, label="kappa- quad")
    assert_close(got["eabs"], OD.moment_quad(dens, abs), atol=1e-13, label="E|z| quad")
    m3 = OD.moment_quad(dens, lambda z: z ** 3)
    m4 = OD.moment_quad(dens, lambda z: z ** 4)
    assert_close(got["skew"], m3, atol=1e-12, label="skew quad")
    assert_close(got["exkurt"], m4 - 3.0, atol=1e-12, label="exkurt quad")
    assert got["kneg"] - got["pneg"] > 0.03            # GV-07: the GJR moment is not P(z<0)
    assert all(type(m) is float for m in _float_moments(law))


class _SkewNormalTestLaw:
    """Test-only standardized skew-normal(a) (GV-07 evidence; not a library law). Moments by direct
    log-space quadrature of ``scipy.stats.skewnorm`` (independent of the oracle's Owen's T closed form)."""

    name = "skew_normal"
    support = (-math.inf, math.inf)
    standardized = True
    horizon = None

    def __init__(self, a):
        self.a = float(a)
        d = a / math.sqrt(1.0 + a * a)
        self.m = d * math.sqrt(2.0 / math.pi)
        self.sd = math.sqrt(1.0 - self.m * self.m)
        self.params = {"a": self.a}

    def logpdf(self, z):
        return stats.skewnorm.logpdf(self.m + self.sd * np.asarray(z, dtype=float), self.a) + math.log(self.sd)

    def pdf(self, z):
        return np.exp(self.logpdf(z))

    def cdf(self, z):
        return stats.skewnorm.cdf(self.m + self.sd * np.asarray(z, dtype=float), self.a)

    def sf(self, z):
        return stats.skewnorm.sf(self.m + self.sd * np.asarray(z, dtype=float), self.a)

    def ppf(self, u):
        return (stats.skewnorm.ppf(u, self.a) - self.m) / self.sd

    def rvs(self, size, *, seed=0, return_info=False):
        raise NotImplementedError

    def mgf(self, u):
        raise NotImplementedError

    def log_mgf(self, u):
        raise NotImplementedError

    def _quad(self, g, **kw):
        return OD.moment_quad(B.LawDensity(self), g, **kw)

    def mean_abs(self):
        return self._quad(abs)

    def prob_negative(self):
        return self._quad(lambda z: 1.0, hi=0.0)

    def second_moment_negative(self):
        return self._quad(lambda z: z * z, hi=0.0)

    def skewness(self):
        return self._quad(lambda z: z ** 3)

    def excess_kurtosis(self):
        return self._quad(lambda z: z ** 4) - 3.0


def test_skew_normal_test_law_kappa_minus_is_not_prob_negative():
    """§4.4 GV-07 row: the test-only skew-normal(a = −4). The oracle's Owen's T closed forms against
    quadrature of the scipy skew-normal density (1e-13) and the goldens P(z<0) 0.4388563095592316,
    κ⁻ 0.6090867017203809 (1e-12). A protocol-conforming law states both moments; the GJR persistence uses κ⁻
    (ERRATA GV-07)."""
    a = G_LAWS.setup["skewnorm_a"]
    law = _SkewNormalTestLaw(a)
    assert isinstance(law, StandardizedLaw)
    ref = OD.skewnorm_moments(a)
    gold = G_LAWS.values["skewnorm"]
    assert_close(law._quad(lambda z: 1.0), 1.0, atol=1e-13, label="mass")
    assert_close(law._quad(lambda z: z), 0.0, atol=1e-13, label="mean")
    assert_close(law._quad(lambda z: z * z), 1.0, atol=1e-13, label="var")
    for name, got in (("pneg", law.prob_negative()), ("kneg", law.second_moment_negative()),
                      ("eabs", law.mean_abs())):
        assert_close(got, ref[name], atol=1e-13, label=f"{name}: Owen's T closed form vs quad")
        assert_close(ref[name], gold[name], rtol=1e-12, label=f"{name} golden")
    assert_close(law.skewness(), ref["skew"], atol=1e-12)
    assert_close(law.excess_kurtosis(), ref["exkurt"], atol=1e-11)
    assert law.second_moment_negative() - law.prob_negative() > 0.17


def test_cauchy_moments_do_not_exist():
    law = Cauchy()
    assert math.isinf(law.mean_abs()) and law.mean_abs() > 0.0
    assert math.isinf(law.second_moment_negative())
    assert math.isnan(law.skewness()) and math.isnan(law.excess_kurtosis())
    assert_close(law.prob_negative(), 0.5, rtol=1e-15)
    assert all(type(m) is float for m in _float_moments(law))
