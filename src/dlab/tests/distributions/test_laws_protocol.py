"""The ``StandardizedLaw`` protocol for every Phase 6 law (contract §4.1, §4.4 "protocol" row; gates G3a, G3).

Laws: ``Normal``, ``StudentT`` (G3a; the innovation laws B4's ``volforecast.innovations`` builds on),
``Laplace``, ``TruncatedStudentT`` (reading B), ``PoissonNormalMixture`` (G3) and the inadmissible ``Cauchy``
(protocol shape only: it is not standardized).

Checks (§4.4 "protocol", tolerance 1e-12 unless stated):

* attributes: ``name`` a token without whitespace, read-only ``params``, ``support``, ``standardized``,
  ``horizon``; frozen value types (eq / hash / pickle; contract §0.5 "value types keep eq=True"), keyword-only
  construction;
* ∫f = 1, E Z = 0, Var Z = 1 by log-space quadrature of the LIBRARY density with the ORACLE's quadrature
  (``_p6_oracle.distributions.moment_quad``) for every law but Cauchy (∫f = 1 only);
* the density against the oracle densities (``NormalZ``, ``StdTZ``, the M9 form and ``scipy.stats.t.logpdf``,
  ``LaplaceZ``, ``TruncTZ``, ``MixtureZ``) and zero outside the truncated-t support;
* cdf against the integrated density (oracle quadrature) and the oracle / scipy cdfs, sf = 1 − cdf (and
  sf = cdf(−x) for the symmetric laws); the t far tail down to 1e-300 against B3's independent
  incomplete-beta series (``_oracle_b3``);
* ppf: ppf(cdf(x)) = x on the left (x ≤ 0) and ppf(sf(x)) = −x on the right for the symmetric laws (|x| ≤ 8,
  inside the support), tolerance 1e-12·max(1, |x|); a conditioning-aware bound covers ppf(cdf(x)) for x > 0
  (deviation, see below); the mixture (asymmetric) inverts its own lower and upper tails; the support ends at
  u ∈ {0, 1}; the t quantile to 1e-13 relative on u ∈ [1e-300, ½];
* mgf / log_mgf against log-space quadrature of the library density and the oracle closed forms (the
  truncated t also against the oracle's second, composite-GL method); the t and Cauchy divergence;
* R1 shapes (scalars → floats, (1,) stays (1,), broadcast shapes), the ±inf evaluation limits (the D-inf
  exemption of contract §0.2) and NaN propagation.

Deviation (reported at G3a): the §4.4 row asks ppf(cdf(x)) = x on |x| ≤ 8 at 1e-12·max(1, |x|). On the right
side that round trip is ill-conditioned in any implementation: the normal cdf(8) = 1 − 6.2e-16 rounds to a
double 6 ulps below 1, and the exact inverse of that double is 8 ± 8.4e-3 (probe ``scratchpad/b3/probe_g3a.py``;
at x = 5 the error is already 3.0e-11). The right side is therefore checked through ``sf``, the left side
through ``cdf``, and a conditioning-aware bound covers ppf(cdf(x)) for x > 0.

Sources: Phase 6 interface contract §0.2 (D-inf exemptions), §0.3 DL1, DL3, DL7, §0.5, §4.1, §4.4;
SPEC_GREEKS §3.8, §5.3; catalog GV.C13 (acceptance: pdf integrates to 1, mean 0, var 1, mgf vs numerical
integral, ppf(cdf(x)) = x); ERRATA GV-06 (Laplace scale and MGF), GV-07 (κ⁻), GV-11 (mixture), M9.
"""
from __future__ import annotations

import ast
import dataclasses
import math
import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import special, stats

from dlab.distributions.laws import (Cauchy, Laplace, Normal, PoissonNormalMixture, StandardizedLaw, StudentT,
                                     TruncatedStudentT)
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD
from dlab.tests.distributions import _oracle_b3 as B

NUS = (2.05, 3.0, 4.0, 5.0, 8.0, 30.0)
MIX_A = {"lam": 1.0, "mu_j": -0.05, "delta": 0.1, "sigma_d": 0.2, "horizon": 0.5}
MIX_B = {"lam": 0.5, "mu_j": -0.2, "delta": 0.1, "sigma_d": 0.15, "horizon": 0.25}
G3A_LAWS = [Normal()] + [StudentT(nu=nu) for nu in NUS]
G3_LAWS = [Laplace()] + [TruncatedStudentT(nu=nu) for nu in (2.05, 3.0, 4.0, 5.0)] + [
    TruncatedStudentT(nu=4.0, truncation_sd=5.0), PoissonNormalMixture(**MIX_A), PoissonNormalMixture(**MIX_B)]
LAWS = G3A_LAWS + G3_LAWS                               # standardized laws
ALL = LAWS + [Cauchy(), Cauchy(scale=2.5)]
SYMMETRIC = [law for law in LAWS if law.name != "poisson_normal_mixture"]
METHODS = ("pdf", "logpdf", "cdf", "sf", "ppf", "mgf", "log_mgf")
NAMES = {"normal", "student_t", "laplace", "t_trunc", "poisson_normal_mixture", "cauchy"}


def _id(law):
    p = ",".join(f"{v:g}" for v in law.params.values())
    return f"{law.name}({p})"


def _oracle(law):
    """The independent oracle law of a library law (contract §1.4: ``_p6_oracle.distributions``)."""
    if law.name == "normal":
        return OD.NormalZ()
    if law.name == "student_t":
        return OD.StdTZ(law.nu)
    if law.name == "laplace":
        return OD.LaplaceZ()
    if law.name == "t_trunc":
        return OD.TruncTZ(law.nu, law.truncation_sd)
    if law.name == "poisson_normal_mixture":
        return OD.MixtureZ(*(MIX_A if law.lam == MIX_A["lam"] else MIX_B).values())
    raise AssertionError(law)


def _dens(law):
    return B.LawDensity(law, kinks=(0.0,) if law.name == "laplace" else ())


def _hi(law, x=8.0):
    """|x| ≤ 8 inside the support (truncated t: 0.98 c)."""
    return min(x, 0.98 * law.support[1])


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# --------------------------------------------------------------------------------------------------- #
# attributes and value semantics
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", ALL, ids=_id)
def test_protocol_attributes(law):
    assert isinstance(law, StandardizedLaw)
    assert isinstance(law.name, str) and law.name and law.name.split() == [law.name]
    assert law.name in NAMES
    lo, hi = law.support
    assert isinstance(lo, float) and isinstance(hi, float) and lo < 0.0 < hi
    assert law.standardized is (law.name != "cauchy")
    if law.name == "poisson_normal_mixture":
        assert isinstance(law.horizon, float) and law.horizon > 0.0
    else:
        assert law.horizon is None
    with pytest.raises(TypeError):
        law.params["nu"] = 9.0          # read-only mapping
    assert all(isinstance(v, float) for v in law.params.values())
    expected = {"normal": set(), "laplace": set(), "student_t": {"nu"}, "t_trunc": {"nu", "truncation_sd"},
                "poisson_normal_mixture": {"lam", "mu_j", "delta", "sigma_d", "horizon"}, "cauchy": {"scale"}}
    assert set(law.params) == expected[law.name]
    if law.name == "t_trunc":
        c = law.truncation_sd
        assert_close(np.array(law.support), [-c, c], rtol=1e-15, label="support exactly +/-c")


def test_laws_are_frozen_value_types():
    a, b = StudentT(nu=5), StudentT(nu=5.0)
    assert a == b and hash(a) == hash(b) and isinstance(a.nu, float)
    assert StudentT(nu=5.0) != StudentT(nu=6.0) and Normal() == Normal() and Normal() != StudentT(nu=5.0)
    assert TruncatedStudentT(nu=4) == TruncatedStudentT(nu=4.0, truncation_sd=10)
    assert hash(TruncatedStudentT(nu=4)) == hash(TruncatedStudentT(nu=4.0, truncation_sd=10.0))
    assert TruncatedStudentT(nu=4) != TruncatedStudentT(nu=4, truncation_sd=5)
    assert PoissonNormalMixture(**MIX_A) == PoissonNormalMixture(**MIX_A) != PoissonNormalMixture(**MIX_B)
    assert Laplace() == Laplace() and Cauchy() != Cauchy(scale=2.0) and Laplace() != Normal()
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.nu = 7.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        TruncatedStudentT(nu=4).truncation_sd = 3.0
    for law in ALL:
        back = pickle.loads(pickle.dumps(law))
        assert back == law and type(back) is type(law)
        assert_close(back.pdf([0.0, 0.7]), law.pdf([0.0, 0.7]), rtol=1e-15, label=f"pickle {law.name}")


def test_laws_are_keyword_only():
    """Contract §4.1 freezes ``@dataclass(frozen=True, kw_only=True)`` (the §4.4 admissibility row's
    ``StudentT(4)`` is shorthand for ``StudentT(nu=4)``)."""
    for call in (lambda: StudentT(5.0), lambda: TruncatedStudentT(4.0), lambda: Cauchy(2.0),
                 lambda: PoissonNormalMixture(1.0, -0.05, 0.1, 0.2, 0.5)):
        with pytest.raises(TypeError):
            call()


def test_oracle_b3_imports_only_numpy_scipy_stdlib():
    """B3's own reference helper never imports dlab (task-brief oracle-addition override)."""
    tree = ast.parse(Path(B.__file__).read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import in _oracle_b3"
            roots.add(node.module.split(".")[0])
    assert roots <= {"__future__", "math", "typing", "numpy", "scipy"}, roots


# --------------------------------------------------------------------------------------------------- #
# density: normalization and moments by the oracle's log-space quadrature
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_density_is_standardized_by_log_space_quadrature(law):
    """∫f = 1, E Z = 0, Var Z = 1 for the library density (catalog GV.C13 acceptance)."""
    dens = _dens(law)
    heavy = getattr(law, "nu", math.inf) < 2.1 and law.name == "student_t"   # z²·f ~ |z|^−1.05 at ν 2.05
    assert_close(OD.moment_quad(dens, lambda z: 1.0), 1.0, atol=1e-13, label="mass")
    assert_close(OD.moment_quad(dens, lambda z: z), 0.0, atol=1e-13, label="mean")
    assert_close(OD.moment_quad(dens, lambda z: z * z), 1.0, atol=1e-12 if heavy else 1e-13, label="var")


@pytest.mark.parametrize("scale", (1.0, 2.5))
def test_cauchy_density_and_distribution(scale):
    """The inadmissible demo law: ∫f = 1, cdf / ppf / logpdf against ``scipy.stats.cauchy``."""
    law = Cauchy(scale=scale)
    assert_close(OD.quad_line(lambda z: float(law.pdf(z)), -math.inf, math.inf), 1.0, atol=1e-12)
    x = np.array([-1e8, -40.0, -2.0, -0.1, 0.0, 0.3, 5.0, 1e6])
    assert_close(law.logpdf(x), stats.cauchy.logpdf(x, scale=scale), rtol=1e-14, atol=1e-14)
    # scipy 1.11 forms the tails as 0.5 -+ arctan(x)/pi: absolute error ~eps/2, measured 1.4e-16 (tail series below)
    assert_close(law.cdf(x), stats.cauchy.cdf(x, scale=scale), rtol=1e-13, atol=5e-16)
    assert_close(law.sf(x), stats.cauchy.sf(x, scale=scale), rtol=1e-13, atol=5e-16)
    u = np.array([0.1, 0.3, 0.5, 0.7, 0.9])            # scipy 1.11 cauchy.ppf loses digits in the tails
    assert_close(law.ppf(u), stats.cauchy.ppf(u, scale=scale), rtol=1e-12, atol=1e-14)
    tail = np.array([1e-300, 1e-100, 1e-10, 1e-7])        # independent series: cot(πu) = 1/(πu) − πu/3 − …
    pu = math.pi * tail
    assert_close(law.ppf(tail), -scale * (1.0 / pu - pu / 3.0), rtol=1e-13, label="lower tail series")
    assert_close(law.ppf(1.0 - 1e-10), scale * (1.0 / (math.pi * 1e-10)), rtol=1e-6, label="upper tail")
    xs = -scale * np.array([1e7, 1e100, 1e300])           # arctan(γ/|x|)/π = γ/(π|x|)(1 − (γ/x)²/3 + …)
    assert_close(law.cdf(xs), scale / (math.pi * np.abs(xs)), rtol=1e-13, label="cdf tail series")
    assert_close(law.sf(-xs), scale / (math.pi * np.abs(xs)), rtol=1e-13, label="sf tail series")
    assert_close(law.cdf(law.ppf(np.array([1e-300, 1e-10, 0.3, 0.5]))), [1e-300, 1e-10, 0.3, 0.5], rtol=1e-13,
                 label="cdf(ppf(u))")
    assert_close(law.logpdf(1e200), -math.log(math.pi * scale) - 2.0 * math.log(1e200 / scale), rtol=1e-14)


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_density_matches_the_oracle_densities(law):
    z = np.array([-1e8, -1e3, -40.0, -12.0, -3.1, -0.4, 0.0, 1e-9, 0.7, 2.5, 30.0, 1e5])
    got = law.logpdf(z)
    if law.name == "normal":
        assert_close(got, OD.std_normal_logpdf(z), rtol=1e-15, atol=1e-15, label="normal vs oracle")
        assert_close(got, stats.norm.logpdf(z), rtol=1e-15, atol=1e-15, label="normal vs scipy")
    elif law.name == "student_t":
        assert_close(got, OD.std_t_logpdf_m9(z, law.nu), rtol=1e-13, atol=1e-13, label="t vs M9 oracle")
        assert_close(got, OD.std_t_logpdf_scipy(z, law.nu), rtol=1e-13, atol=1e-13, label="t vs scipy")
    elif law.name == "laplace":
        assert_close(got, stats.laplace.logpdf(z, scale=1.0 / math.sqrt(2.0)), rtol=1e-14, atol=1e-14)
    inside = np.abs(z) <= law.support[1]
    orc = _oracle(law)
    mixture = law.name == "poisson_normal_mixture"
    zz = z[inside & (np.abs(z) <= (25.0 if mixture else 40.0))]
    assert_close(law.logpdf(zz), [orc.logpdf(float(x)) for x in zz], rtol=1e-13, atol=1e-13, label="vs oracle")
    if mixture:
        # the Merton Poisson window (MS-03, MS-26; excluded mass < 2e-23) drops jump counts that dominate
        # only where f < ~1e-38 (|z| ≳ 30); the oracle keeps n ≤ Λ + 15√Λ + 60: absolute agreement there
        far = np.array([-40.0, -30.0, 30.0])
        # exp turns one ulp of ln f (-44 at |z| 30, -62 at 40) into 7e-15 relative: rtol ~5 eps 44; measured 7.2e-15
        assert_close(law.pdf(far), [math.exp(orc.logpdf(float(x))) for x in far], rtol=5e-14, atol=1e-40,
                     label="far tail")
    if law.name == "t_trunc":
        assert np.isneginf(got[~inside]).all() and not np.any(law.pdf(z[~inside]))
        c = law.truncation_sd
        assert np.isfinite(law.logpdf(c)) and np.isfinite(law.logpdf(-c))
        assert np.isneginf(law.logpdf(np.nextafter(c, np.inf)))
    assert_close(law.pdf(z), np.exp(got), rtol=1e-15, atol=1e-300, label="pdf = exp(logpdf)")


@pytest.mark.parametrize("nu", (2.05, 5.0, 30.0))
def test_student_t_log_density_is_finite_far_beyond_the_overflow_of_z_squared(nu):
    """|z| = 1e200 (z² overflows): ln f is the exact −(ν+1)·ln|z| + …, not −inf."""
    law = StudentT(nu=nu)
    for z in (1e200, -1e300):
        ref = (-float(special.betaln(0.5 * nu, 0.5)) - 0.5 * math.log(nu - 2.0)
               - 0.5 * (nu + 1.0) * (2.0 * math.log(abs(z)) - math.log(nu - 2.0)))
        assert_close(law.logpdf(z), ref, rtol=1e-14, label=f"logpdf({z})")


# --------------------------------------------------------------------------------------------------- #
# cdf / sf
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_cdf_is_the_integrated_density_and_sf_its_complement(law):
    dens = _dens(law)
    lo, hi = law.support
    for x in (-30.0, -4.0, -1.0, -0.2, 0.0, 0.3, 2.0, 7.5, 9.99):
        if not lo < x < hi:
            continue
        integ = OD.moment_quad(dens, lambda z: 1.0, hi=x)
        upper = OD.moment_quad(dens, lambda z: 1.0, lo=x)
        assert_close(law.cdf(x), integ, atol=1e-13, label=f"cdf({x}) vs quad")
        assert_close(law.sf(x), upper, atol=1e-13, label=f"sf({x}) vs quad")
    xs = np.linspace(-9.0, 9.0, 37)
    assert_close(law.sf(xs) + law.cdf(xs), 1.0, rtol=2e-16 * 4, label="sf + cdf = 1")
    if law in SYMMETRIC:
        assert_close(law.sf(xs), law.cdf(-xs), rtol=1e-15, atol=1e-300, label="sf = cdf(-x)")
    if law.name == "normal":
        ref = 0.5 * special.erfc(-xs / math.sqrt(2.0))
    elif law.name == "student_t":
        ref = stats.t.cdf(xs / math.sqrt((law.nu - 2.0) / law.nu), law.nu)
    elif law.name == "laplace":
        ref = stats.laplace.cdf(xs, scale=1.0 / math.sqrt(2.0))
    else:
        ref = _oracle(law).cdf(xs)
    assert_close(law.cdf(xs), ref, rtol=1e-13, atol=1e-15, label="cdf vs independent cdf")


def test_mixture_tails_are_relative_accurate():
    """The mixture cdf / sf are summed in log space: deep-tail probabilities keep their relative accuracy
    against the oracle's component sum Σ p_n Φ((x − m_n)/sd_n) evaluated with ``log_ndtr``."""
    law = PoissonNormalMixture(**MIX_A)
    orc = _oracle(law)
    for x in (-25.0, -12.0, 9.0, 20.0):
        lower = special.logsumexp(orc.logp + special.log_ndtr((x - orc.m) / orc.sd))
        upper = special.logsumexp(orc.logp + special.log_ndtr((orc.m - x) / orc.sd))
        assert_close(law.cdf(x), math.exp(lower), rtol=1e-12, label=f"cdf({x})")
        assert_close(law.sf(x), math.exp(upper), rtol=1e-12, label=f"sf({x})")


@pytest.mark.parametrize("nu", (2.05, 3.0, 5.0, 30.0, 100.0, 500.0, 1000.0))
def test_student_t_far_tail_cdf_matches_the_independent_series(nu):
    """Tail probabilities down to ~1e-300 against the hypergeometric series of I_x (B3 oracle), rel 1e-12."""
    law = StudentT(nu=nu)
    sc = math.sqrt((nu - 2.0) / nu)
    t_min = math.sqrt(nu / 9.0)                          # series needs ν/(ν + t²) ≤ 0.9
    for t in np.geomspace(max(t_min, 1.0), 1e140, 25):
        p = B.t_lower_tail(nu, float(t))
        if p < 1e-300:
            continue
        assert_close(law.cdf(-sc * t), p, rtol=1e-12, label=f"cdf(-{t:g}) nu {nu}")
        assert_close(law.sf(sc * t), p, rtol=1e-12, label=f"sf({t:g}) nu {nu}")


# --------------------------------------------------------------------------------------------------- #
# ppf
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", SYMMETRIC, ids=_id)
def test_ppf_inverts_cdf_on_the_left_and_sf_on_the_right(law):
    h = _hi(law)
    left = np.linspace(-h, 0.0, 33)
    assert_close(law.ppf(law.cdf(left)), left, atol=1e-12, rtol=1e-12, label="ppf(cdf(x)), x <= 0")
    right = np.linspace(0.25, h, 32)
    assert_close(law.ppf(law.sf(right)), -right, atol=1e-12, rtol=1e-12, label="ppf(sf(x)) = -x, x > 0")
    # ppf(cdf(x)) for x > 0 is limited by the rounding of cdf(x) near 1: |dx| <= ulp(cdf)/pdf(x)
    u = law.cdf(right)
    bound = 4.0 * np.spacing(u) / law.pdf(right) + 1e-12 * right
    err = np.abs(law.ppf(u) - right)
    assert np.all(err <= bound), (err / bound).max()


@pytest.mark.parametrize("params", (MIX_A, MIX_B), ids=("mixture_a", "mixture_b"))
def test_mixture_ppf_inverts_both_tails(params):
    """The asymmetric mixture: ppf(cdf(x)) = x for x ≤ median, and ppf(1 − sf(x)) = x on the right within the
    conditioning bound (u = 1 − sf rounds near 1); cdf(ppf(u)) = u relative on u ∈ [1e-300, ½]."""
    law = PoissonNormalMixture(**params)
    left = np.linspace(-8.0, 0.0, 33)
    assert_close(law.ppf(law.cdf(left)), left, atol=1e-12, rtol=1e-12, label="left")
    right = np.linspace(0.25, 8.0, 32)
    u = 1.0 - law.sf(right)
    keep = u < 1.0                                       # sf below eps/2: 1 − sf rounds to 1 (no inverse)
    right, u = right[keep], u[keep]
    bound = 4.0 * np.spacing(u) / law.pdf(right) + 1e-12 * right
    assert np.all(np.abs(law.ppf(u) - right) <= bound)
    uu = np.geomspace(1e-300, 0.5, 60)
    z = law.ppf(uu)
    assert np.all(np.diff(z) > 0.0) and np.all(np.isfinite(z))
    e = np.abs(z) * law.pdf(z) / uu                     # elasticity |z| f / F
    err = np.abs(law.cdf(z) / uu - 1.0)
    assert np.all(err <= 1e-13 + 16.0 * np.finfo(float).eps * e), err.max()
    u_up = 1.0 - np.geomspace(1e-15, 1e-3, 25)          # upper tail through ln sf
    p_up = 1.0 - u_up                                    # exact (Sterbenz): the probability actually asked
    assert_close(law.sf(law.ppf(u_up)), p_up, rtol=1e-12, label="upper tail")
    med = law.ppf(0.5)
    assert_close(law.cdf(med), 0.5, rtol=1e-14, label="median")


def _elasticity(law, z, u):
    """e = |z|·f(z)/F(z), the condition number of F at z (one ulp of z moves F by e·ulp relative);
    computed in log space from the (separately validated) density."""
    with np.errstate(divide="ignore"):
        return np.exp(np.log(np.abs(z)) + law.logpdf(z) - np.log(u))


@pytest.mark.parametrize("nu", (2.05, 3.0, 5.0, 30.0, 100.0, 250.0, 500.0, 1000.0))
def test_student_t_ppf_is_accurate_down_to_1e_minus_300(nu):
    """cdf(ppf(u)) = u on [1e-300, ½] to 1e-13 relative plus the conditioning 16·eps·e(z) (e = |z|f/F,
    which approaches ν in the far tail: 469 at ν 500, u 3e-298). ``scipy.special.stdtrit`` /
    ``stats.t.ppf`` fail in the far tail on both scipy versions and nearly everywhere on 1.11, and
    ``betaincinv`` fails for ν ≥ 100 on scipy 1.11 (probe ``scratchpad/b3/probe_g3a_tail.py``). The mirrored
    upper half through sf; the independent incomplete-beta series where it converges."""
    law = StudentT(nu=nu)
    u = np.unique(np.concatenate([np.geomspace(1e-300, 0.25, 120), np.linspace(0.25, 0.5, 41)[:-1]]))
    z = law.ppf(u)
    assert np.all(np.isfinite(z)) and np.all(z < 0.0)
    e = _elasticity(law, z, u)
    eps = np.finfo(float).eps
    err = np.abs(law.cdf(z) - u) / u
    assert np.all(err <= 1e-13 + 16.0 * eps * e), (err / (1e-13 + 16.0 * eps * e)).max()
    assert_close(law.sf(law.ppf(1.0 - u[u >= 1e-6])), u[u >= 1e-6], rtol=1e-9, label="upper half")
    assert np.all(np.diff(z) > 0.0), "ppf must be increasing"
    sc = math.sqrt((nu - 2.0) / nu)
    for ui, zi, ei in zip(u[::12], z[::12], e[::12]):   # independent series where it converges
        t = -zi / sc
        if nu / (nu + t * t) <= 0.9 and ui < 0.25:
            assert_close(B.t_lower_tail(nu, t), ui, rtol=1e-12 + 16.0 * eps * ei, label=f"series at u {ui:.3e}")


@pytest.mark.parametrize("nu", (2.05, 3.0, 5.0, 30.0))
def test_student_t_ppf_is_the_best_double_for_the_library_cdf(nu):
    """Regression (B3, G3a): ppf(u) is (nearly) the best double for the library's own cdf. No point within
    ±1024 ulps of z = ppf(u) gives a residual |cdf(z') − u|/u smaller by more than the Newton stopping slack
    16·eps·e(z) (e = |z|f/F) plus rounding.

    Defect reproduced: the quantile's bisection midpoint was formed in ln|t|, whose resolution ulp(ln|t|)
    (5.7e-14 relative to |t| at ln|t| ≈ 265) is coarser than the 16-ulp convergence test. Where the cdf is
    quantized (scipy 1.11 ``betainc`` in the far tail: plateaus of 7.9e-14 relative, ~170 ulps of z wide)
    Newton cannot finish, the bisection stalled for the remaining iterations and the safety net accepted a
    point two plateaus away from the best (ν 2.05, u 7.92e-238: 1.54e-13 vs 3.8e-15 achievable; probes
    ``scratchpad/b3/probe_steps126.py``, ``trace126.py``). On scipy 1.18 the cdf is smooth and the old code
    already passed; the numpy-1.26 / scipy-1.11 leg is the failing one."""
    law = StudentT(nu=nu)
    eps = np.finfo(float).eps
    u = np.geomspace(1e-300, 0.25, 120)
    z = law.ppf(u)
    j = np.arange(-1024, 1025)
    zz = z[:, None] * (1.0 + j[None, :] * eps)
    best = np.min(np.abs(law.cdf(zz) - u[:, None]), axis=1) / u
    err = np.abs(law.cdf(z) - u) / u
    e = _elasticity(law, z, u)
    bound = best + 16.0 * eps * e + 4.0 * eps
    assert np.all(err <= bound), (u[np.argmax(err - bound)], err.max(), (err - bound).max())


@pytest.mark.parametrize("law", ALL, ids=_id)
def test_ppf_support_ends_centre_and_monotonicity(law):
    lo, hi = law.support
    ends = law.ppf(np.array([0.0, 1.0]))
    if math.isinf(hi):
        assert np.isneginf(ends[0]) and np.isposinf(ends[1])
    else:
        assert_close(ends, [lo, hi], rtol=1e-15, label="support ends")
    u = np.linspace(0.0, 1.0, 1001)
    z = law.ppf(u)
    assert np.all(np.diff(z) > 0.0)
    if law.name != "poisson_normal_mixture":
        assert_close(law.ppf(0.5), 0.0, atol=1e-300)
        assert_close(z[1:-1], -z[::-1][1:-1], rtol=1e-12, atol=1e-15, label="symmetry")


def test_normal_ppf_matches_the_independent_erfc_cdf():
    """erfc(−z/√2)/2 at z = ppf(u) returns u to 1e-14 relative plus the conditioning 8·eps·(1 + z²) (the
    division z/√2 alone moves erfc by ≈ z²·eps relative: 1.5e-13 at z −37)."""
    u = np.geomspace(1e-300, 0.5, 200)
    z = Normal().ppf(u)
    err = np.abs(0.5 * special.erfc(-z / math.sqrt(2.0)) - u) / u
    bound = 1e-14 + 8.0 * np.finfo(float).eps * (1.0 + z * z)
    assert np.all(err <= bound), (err / bound).max()


def test_laplace_ppf_matches_scipy():
    u = np.array([1e-300, 1e-12, 0.1, 0.25, 0.5, 0.6, 0.75, 0.9, 1.0 - 1e-12])
    assert_close(Laplace().ppf(u), stats.laplace.ppf(u, scale=1.0 / math.sqrt(2.0)), rtol=1e-13, atol=1e-15)


def test_truncated_t_ppf_inverts_the_oracle_cdf():
    """Reading B: ppf through the library t quantile at F_W(−a) + u·kept; the oracle's cdf (``scipy.stats.t.cdf``,
    accurate on both scipy versions) at ppf(u) returns u. (``scipy.stats.t.ppf`` itself is inaccurate on scipy
    1.11, up to ~1e-8 relative, so it is not used as a reference.)"""
    for nu in (3.0, 4.0, 5.0):
        law, orc = TruncatedStudentT(nu=nu), OD.TruncTZ(nu)
        u = np.array([1e-12, 0.001, 0.05, 0.2, 0.45])
        assert_close(orc.cdf(law.ppf(u)), u, rtol=1e-11, atol=1e-16, label=f"nu {nu}")   # oracle cdf: absolute near -c


# --------------------------------------------------------------------------------------------------- #
# mgf
# --------------------------------------------------------------------------------------------------- #
_U = {"normal": (0.1414, 0.5, 2.0, -1.3), "laplace": (0.1414, 0.5, -1.3, 1.4),
      "t_trunc": (0.1414, 0.5657, 2.0, -1.3, 6.0), "poisson_normal_mixture": (0.1414, 0.162, 1.0, -1.0)}


@pytest.mark.parametrize("law", [law for law in LAWS if law.name != "student_t"], ids=_id)
def test_mgf_matches_log_space_quadrature_and_the_oracle(law):
    dens = _dens(law)
    orc = _oracle(law)
    lo, hi = law.support
    # ln M near M = 1 carries the absolute rounding of M; the truncated t's quadrature sums: measured 2.1e-15
    ln_atol = 1e-14 if law.name == "t_trunc" else 1e-15
    for u in _U[law.name]:
        if math.isfinite(hi):
            quad = OD.quad_panels(lambda z: math.exp(u * z + dens.logpdf(z)), lo, hi, anchors=(0.0,))
        else:
            quad = OD.quad_line(lambda z: math.exp(u * z + dens.logpdf(z)), -math.inf, math.inf,
                                kinks=(0.0,))
        assert_close(law.mgf(u), quad, rtol=1e-12, label=f"M({u}) vs quad")
        assert_close(law.log_mgf(u), math.log(quad), atol=1e-12, label=f"lnM({u}) vs quad")
        assert_close(law.log_mgf(u), orc.log_mgf(u), rtol=1e-13, atol=ln_atol, label=f"lnM({u}) vs oracle")
    if law.name == "t_trunc":
        gl = OD.trunc_t_gl_setup(law.nu, law.truncation_sd)
        for u in (0.1414, 0.5657):
            assert_close(law.log_mgf(u), OD.trunc_t_gl_log_mgf(gl, u), rtol=1e-12, atol=1e-15,
                         label="vs the oracle's GL method")


def test_normal_mgf_far_beyond_the_exp_overflow():
    law = Normal()
    assert np.isposinf(law.mgf(40.0))                    # +inf, no warning
    assert_close(law.log_mgf(40.0), 800.0, rtol=1e-15)


def test_laplace_mgf_is_infinite_at_and_beyond_sqrt2():
    law = Laplace()
    s = np.array([-2.0, -math.sqrt(2.0), math.sqrt(2.0), 1.5])
    assert np.isposinf(law.mgf(s)).all() and np.isposinf(law.log_mgf(s)).all()
    assert_close(law.log_mgf(1.4), OD.GOLDENS["admissibility"].values["laplace_log_mgf_s1.4"], rtol=1e-13)
    assert_close(law.log_mgf(1.4), math.log(50.0), rtol=1e-13, label="1/(1 - 1.96/2) = 50")


@pytest.mark.parametrize("nu", NUS)
def test_student_t_mgf_is_infinite_away_from_zero(nu):
    law = StudentT(nu=nu)
    assert_close(law.mgf(0.0), 1.0, rtol=1e-15)
    assert_close(law.log_mgf(0.0), 0.0, atol=1e-300)
    got = law.mgf(np.array([-0.5, -1e-12, 0.0, 1e-12, 0.1414]))
    assert np.isposinf(got[[0, 1, 3, 4]]).all()
    assert_close(got[2], 1.0, rtol=1e-15)
    assert np.isposinf(law.log_mgf(0.1414)) and np.isnan(law.mgf(np.nan))


@pytest.mark.parametrize("law", [Cauchy(), Cauchy(scale=2.5)], ids=_id)
def test_cauchy_mgf_is_infinite_away_from_zero(law):
    got = law.mgf(np.array([-1.0, 0.0, 1e-12]))
    assert np.isposinf(got[[0, 2]]).all()
    assert_close(got[1], 1.0, rtol=1e-15)
    assert np.isposinf(law.log_mgf(0.3))


def test_student_t_partial_mgf_diverges_on_the_library_density():
    """Evidence that M_Z(s) = +∞: ∫_{−L}^{L} e^{sz} f(z) dz of the LIBRARY density grows without bound
    (ν 4, s .1414; oracle ``raw_t_partial_mgf`` values 1.009699 / … / 8.408972e12 at L 10 … 400)."""
    law, s = StudentT(nu=4.0), 0.1414
    dens = B.LawDensity(law)
    prev = 0.0
    for L in (10.0, 50.0, 100.0, 200.0, 400.0):
        got = OD.quad_panels(lambda z: math.exp(s * z + dens.logpdf(z)), -L, L, anchors=(0.0,))
        assert_close(got, OD.raw_t_partial_mgf(4.0, s, L), rtol=1e-6, label=f"L {L}")
        assert got > prev
        prev = got
    assert prev > 1e12


# --------------------------------------------------------------------------------------------------- #
# R1 shapes, ±inf limits, NaN
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", ALL, ids=_id)
@pytest.mark.parametrize("method", METHODS)
def test_r1_shapes(law, method):
    f = getattr(law, method)
    x = 0.3 if method == "ppf" else 0.0
    scalars = (x, np.float64(x), np.array(x)) + ((0, np.int64(0)) if method != "ppf" else (1, 0))
    for scalar in scalars:
        out = f(scalar)
        assert type(out) is float, (method, type(out))
    one = f([x])
    assert isinstance(one, np.ndarray) and one.shape == (1,) and one.dtype == np.float64
    grid = np.full((2, 3), x)
    assert f(grid).shape == (2, 3)
    assert f(np.empty((0,))).shape == (0,)


@pytest.mark.parametrize("law", ALL, ids=_id)
def test_infinite_arguments_give_the_exact_limits(law):
    """Contract §0.2 named D-inf exemption: pdf / logpdf / cdf / sf accept x = ±inf; ppf accepts 0, 1."""
    x = np.array([-np.inf, np.inf])
    assert_close(law.pdf(x), [0.0, 0.0], atol=1e-300)
    assert np.isneginf(law.logpdf(x)).all()
    assert_close(law.cdf(x), [0.0, 1.0], atol=1e-300)
    assert_close(law.sf(x), [1.0, 0.0], atol=1e-300)
    assert np.isneginf(law.logpdf(-np.inf)) and type(law.logpdf(np.inf)) is float
    ends = law.ppf([0.0, 1.0])
    assert ends[0] < 0.0 < ends[1]


@pytest.mark.parametrize("law", ALL, ids=_id)
@pytest.mark.parametrize("method", METHODS)
def test_nan_propagates_cell_by_cell(law, method):
    f = getattr(law, method)
    out = f(np.array([np.nan, 0.5 if method == "ppf" else 0.0]))
    assert np.isnan(out[0]) and np.isfinite(out[1])
    assert math.isnan(f(math.nan))
