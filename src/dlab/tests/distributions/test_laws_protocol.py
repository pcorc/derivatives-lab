"""The ``StandardizedLaw`` protocol for the Phase 6 laws (contract §4.1, §4.4 "protocol" row; gate G3a).

Laws covered at G3a: ``Normal`` and ``StudentT`` (the innovation laws B4's ``volforecast.innovations``
builds on). The remaining laws join the ``LAWS`` list at G3.

Checks (§4.4 "protocol", tolerance 1e-12 unless stated):

* attributes: ``name`` a token without whitespace, read-only ``params``, ``support``, ``standardized``,
  ``horizon``; frozen value types (eq / hash / pickle; contract §0.5 "value types keep eq=True");
* ∫f = 1, E Z = 0, Var Z = 1 by log-space quadrature of the LIBRARY density with the ORACLE's quadrature
  (``_p6_oracle.distributions.moment_quad``);
* the density against the oracle densities (M9 form, ``scipy.stats.t.logpdf`` with scale);
* cdf against the integrated density (oracle quadrature), against ``erfc`` / ``scipy.stats.t.cdf`` and,
  for the t far tail down to 1e-300, against B3's independent incomplete-beta series (``_oracle_b3``);
  sf = cdf(−x) by symmetry;
* ppf: ppf(cdf(x)) = x on −8 ≤ x ≤ 0 and ppf(sf(x)) = −x on 0 < x ≤ 8 (tolerance 1e-12·max(1, |x|)), plus
  cdf(ppf(u)) = u to 1e-13 relative on u ∈ [1e-300, ½] for ν up to 1000 (deviation, see below);
* mgf / log_mgf against log-space quadrature (Normal) and the t divergence (M_Z(u) = +∞ for u ≠ 0);
* R1 shapes (scalars → floats, (1,) stays (1,), broadcast shapes) and the ±inf evaluation limits (the D-inf
  exemption of contract §0.2), NaN propagation.

Deviation (reported): the §4.4 row asks ppf(cdf(x)) = x on |x| ≤ 8 at 1e-12·max(1, |x|). On the right side
that round trip is ill-conditioned in any implementation: the normal cdf(8) = 1 − 6.2e-16 rounds to a double
6 ulps below 1, and the exact inverse of that double is 8 ± 8.4e-3 (probe ``scratchpad/b3/probe_g3a.py``;
at x = 5 the error is already 3.0e-11). The right side is therefore checked through ``sf`` (exact by
symmetry), the left side through ``cdf``, and a conditioning-aware bound covers ppf(cdf(x)) for x > 0.

Sources: Phase 6 interface contract §0.2 (D-inf exemptions), §0.5, §4.1, §4.4; SPEC_GREEKS §3.8, §5.3;
catalog GV.C13 (acceptance: pdf integrates to 1, mean 0, var 1, mgf vs numerical integral, ppf(cdf(x)) = x);
ERRATA GV-07 (κ⁻), M9 (verified claim).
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

from dlab.distributions.laws import Normal, StandardizedLaw, StudentT
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD
from dlab.tests.distributions import _oracle_b3 as B

NUS = (2.05, 3.0, 4.0, 5.0, 8.0, 30.0)
LAWS = [Normal()] + [StudentT(nu=nu) for nu in NUS]
METHODS = ("pdf", "logpdf", "cdf", "sf", "ppf", "mgf", "log_mgf")


def _id(law):
    return law.name + (f"{law.nu:g}" if hasattr(law, "nu") else "")


def _scale(law):
    """z = scale·T for the standardized t (independent of the library)."""
    return math.sqrt((law.nu - 2.0) / law.nu)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# --------------------------------------------------------------------------------------------------- #
# attributes and value semantics
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_protocol_attributes(law):
    assert isinstance(law, StandardizedLaw)
    assert isinstance(law.name, str) and law.name and law.name.split() == [law.name]
    assert law.name in ("normal", "student_t")
    assert law.support == (-math.inf, math.inf) and all(isinstance(v, float) for v in law.support)
    assert law.standardized is True
    assert law.horizon is None
    with pytest.raises(TypeError):
        law.params["nu"] = 9.0          # read-only mapping
    if law.name == "student_t":
        assert dict(law.params) == {"nu": law.nu} and isinstance(law.params["nu"], float)
    else:
        assert dict(law.params) == {}


def test_laws_are_frozen_value_types():
    a, b = StudentT(nu=5), StudentT(nu=5.0)
    assert a == b and hash(a) == hash(b) and isinstance(a.nu, float)
    assert StudentT(nu=5.0) != StudentT(nu=6.0) and Normal() == Normal() and Normal() != StudentT(nu=5.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.nu = 7.0
    for law in LAWS:
        back = pickle.loads(pickle.dumps(law))
        assert back == law and type(back) is type(law)


def test_student_t_is_keyword_only():
    """Contract §4.1 freezes ``@dataclass(frozen=True, kw_only=True) class StudentT: nu`` (the §4.4
    admissibility row's ``StudentT(4)`` is shorthand for ``StudentT(nu=4)``)."""
    with pytest.raises(TypeError):
        StudentT(5.0)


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
    dens = B.LawDensity(law)
    heavy = getattr(law, "nu", math.inf) < 2.1          # z²·f decays like |z|^−1.05 at ν 2.05
    assert_close(OD.moment_quad(dens, lambda z: 1.0), 1.0, atol=1e-13, label="mass")
    assert_close(OD.moment_quad(dens, lambda z: z), 0.0, atol=1e-13, label="mean")
    assert_close(OD.moment_quad(dens, lambda z: z * z), 1.0, atol=1e-12 if heavy else 1e-13, label="var")


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_density_matches_the_oracle_densities(law):
    z = np.array([-1e8, -1e3, -40.0, -12.0, -3.1, -0.4, 0.0, 1e-9, 0.7, 2.5, 30.0, 1e5])
    got = law.logpdf(z)
    if law.name == "normal":
        ref = OD.std_normal_logpdf(z)
        assert_close(got, ref, rtol=1e-15, atol=1e-15, label="normal vs oracle")
        assert_close(got, stats.norm.logpdf(z), rtol=1e-15, atol=1e-15, label="normal vs scipy")
    else:
        assert_close(got, OD.std_t_logpdf_m9(z, law.nu), rtol=1e-13, atol=1e-13, label="t vs M9 oracle")
        assert_close(got, OD.std_t_logpdf_scipy(z, law.nu), rtol=1e-13, atol=1e-13, label="t vs scipy")
        zz = np.array([-12.0, -0.4, 0.0, 2.5, 30.0])
        assert_close(law.logpdf(zz), [OD.StdTZ(law.nu).logpdf(float(x)) for x in zz], rtol=1e-13, atol=1e-13)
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
def test_cdf_is_the_integrated_density_and_sf_is_its_mirror(law):
    dens = B.LawDensity(law)
    for x in (-30.0, -4.0, -1.0, -0.2, 0.0, 0.3, 2.0, 7.5):
        integ = OD.moment_quad(dens, lambda z: 1.0, hi=x)
        assert_close(law.cdf(x), integ, atol=1e-13, label=f"cdf({x}) vs quad")
        assert_close(law.sf(x), 1.0 - integ, atol=1e-13, label=f"sf({x}) vs quad")
    xs = np.linspace(-9.0, 9.0, 37)
    assert_close(law.sf(xs), law.cdf(-xs), rtol=1e-15, atol=1e-300, label="sf = cdf(-x)")
    if law.name == "normal":
        ref = 0.5 * special.erfc(-xs / math.sqrt(2.0))
    else:
        ref = stats.t.cdf(xs / _scale(law), law.nu)
    assert_close(law.cdf(xs), ref, rtol=1e-13, atol=1e-16, label="cdf vs erfc / scipy t")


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
@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_ppf_inverts_cdf_on_the_left_and_sf_on_the_right(law):
    left = np.linspace(-8.0, 0.0, 33)
    assert_close(law.ppf(law.cdf(left)), left, atol=1e-12, rtol=1e-12, label="ppf(cdf(x)), x <= 0")
    right = np.linspace(0.25, 8.0, 32)
    assert_close(law.ppf(law.sf(right)), -right, atol=1e-12, rtol=1e-12, label="ppf(sf(x)) = -x, x > 0")
    # ppf(cdf(x)) for x > 0 is limited by the rounding of cdf(x) near 1: |dx| <= ulp(cdf)/pdf(x)
    u = law.cdf(right)
    bound = 4.0 * np.spacing(u) / law.pdf(right) + 1e-12 * right
    err = np.abs(law.ppf(u) - right)
    assert np.all(err <= bound), (err / bound).max()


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


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_ppf_support_ends_centre_and_monotonicity(law):
    assert np.isneginf(law.ppf(0.0)) and np.isposinf(law.ppf(1.0))
    assert_close(law.ppf(0.5), 0.0, atol=1e-300)
    u = np.linspace(0.0, 1.0, 1001)
    z = law.ppf(u)
    assert np.all(np.diff(z) > 0.0)
    assert_close(z[1:-1], -z[::-1][1:-1], rtol=1e-12, atol=1e-15, label="symmetry")


def test_normal_ppf_matches_the_independent_erfc_cdf():
    """erfc(−z/√2)/2 at z = ppf(u) returns u to 1e-14 relative plus the conditioning 8·eps·(1 + z²) (the
    division z/√2 alone moves erfc by ≈ z²·eps relative: 1.5e-13 at z −37)."""
    u = np.geomspace(1e-300, 0.5, 200)
    z = Normal().ppf(u)
    err = np.abs(0.5 * special.erfc(-z / math.sqrt(2.0)) - u) / u
    bound = 1e-14 + 8.0 * np.finfo(float).eps * (1.0 + z * z)
    assert np.all(err <= bound), (err / bound).max()


# --------------------------------------------------------------------------------------------------- #
# mgf
# --------------------------------------------------------------------------------------------------- #
def test_normal_mgf_matches_log_space_quadrature_of_the_library_density():
    law, dens = Normal(), B.LawDensity(Normal())
    for u in (0.1414, 0.5, 2.0, -1.3):
        quad = OD.quad_line(lambda z: math.exp(u * z + dens.logpdf(z)), -math.inf, math.inf)
        assert_close(law.mgf(u), quad, rtol=1e-13, label=f"M({u})")
        assert_close(law.log_mgf(u), math.log(quad), atol=1e-13, label=f"lnM({u})")
        assert_close(law.log_mgf(u), OD.NormalZ().log_mgf(u), rtol=1e-15, atol=1e-300)
    # far beyond the exp overflow: mgf is +inf (no warning), log_mgf stays exact
    assert np.isposinf(law.mgf(40.0))
    assert_close(law.log_mgf(40.0), 800.0, rtol=1e-15)


@pytest.mark.parametrize("nu", NUS)
def test_student_t_mgf_is_infinite_away_from_zero(nu):
    law = StudentT(nu=nu)
    assert_close(law.mgf(0.0), 1.0, rtol=1e-15)
    assert_close(law.log_mgf(0.0), 0.0, atol=1e-300)
    got = law.mgf(np.array([-0.5, -1e-12, 0.0, 1e-12, 0.1414]))
    assert np.isposinf(got[[0, 1, 3, 4]]).all()
    assert_close(got[2], 1.0, rtol=1e-15)
    assert np.isposinf(law.log_mgf(0.1414)) and np.isnan(law.mgf(np.nan))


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
@pytest.mark.parametrize("law", LAWS, ids=_id)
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


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_infinite_arguments_give_the_exact_limits(law):
    """Contract §0.2 named D-inf exemption: pdf / logpdf / cdf / sf accept x = ±inf; ppf accepts 0, 1."""
    x = np.array([-np.inf, np.inf])
    assert_close(law.pdf(x), [0.0, 0.0], atol=1e-300)
    assert np.isneginf(law.logpdf(x)).all()
    assert_close(law.cdf(x), [0.0, 1.0], atol=1e-300)
    assert_close(law.sf(x), [1.0, 0.0], atol=1e-300)
    assert np.isneginf(law.logpdf(-np.inf)) and type(law.logpdf(np.inf)) is float
    ends = law.ppf([0.0, 1.0])
    assert np.isneginf(ends[0]) and np.isposinf(ends[1])


@pytest.mark.parametrize("law", LAWS, ids=_id)
@pytest.mark.parametrize("method", METHODS)
def test_nan_propagates_cell_by_cell(law, method):
    f = getattr(law, method)
    out = f(np.array([np.nan, 0.5 if method == "ppf" else 0.0]))
    assert np.isnan(out[0]) and np.isfinite(out[1])
    assert math.isnan(f(math.nan))
