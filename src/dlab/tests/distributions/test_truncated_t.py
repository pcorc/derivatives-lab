"""Truncated Student t, reading B (contract DL3, §4.4 "G-TT reading B" row; Appendix A G-TT).

Reading B: the final unit-variance law is supported exactly on ±c (c = ``truncation_sd``, default 10 [H]):
the pre-truncation point a solves a/√v(a) = c with v(a) = Var(W | |W| ≤ a), W the unit-variance t, and
Z = W/√v(a) given |W| ≤ a. Goldens come from ``_p6_oracle.distributions`` computed in the test: the
incomplete-beta constants ``trunc_t_constants(..., method="betainc")``, the independent density-quadrature
route (``method="quad"``), the second composite-GL setup (``trunc_t_gl_setup``, ``scipy.stats.t.pdf``) and the
ν = 4 elementary closed form ``trunc_t_nu4_closed`` (a = √(c² − 3), kept mass A(A² + 6)/(A² + 4)^{3/2}).

Tolerances (§4.4): closed form 1e-14; root-solved 1e-12; excess kurtosis 1e-9. The stored G-TT goldens are
re-asserted at rel 1e-11 (they depend on ``betainc``, which differs between scipy 1.11 and 1.18 by up to
1.75e-12 relative; contract §1.4 cross-venv rule).

Sources: Phase 6 interface contract §0.3 DL3 (owner question 7), §4.1, §4.4, Appendix A G-TT;
SPEC_GREEKS §3.8 (truncated t), §7.3 U9.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.distributions.laws import TruncatedStudentT
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD

G_TT = OD.GOLDENS["G-TT"]
NUS = (2.05, 3.0, 4.0, 5.0)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.mark.parametrize("nu", NUS)
def test_reading_b_constants_against_both_oracle_routes(nu):
    law = TruncatedStudentT(nu=nu)
    for method in ("betainc", "quad"):
        ref = OD.trunc_t_constants(nu, 10.0, reading="B", method=method)
        tol = 1e-12 if method == "betainc" else 1e-11
        assert_close(law.a_pre, ref["a_pre"], rtol=tol, label=f"a_pre ({method})")
        assert_close(law.rescale, ref["rescale"], rtol=tol, label=f"rescale ({method})")
        assert_close(law.var_pre, ref["var_pre"], rtol=tol, label=f"var_pre ({method})")
        assert_close(law.kept_mass, ref["kept_mass"], rtol=tol, label=f"kept ({method})")
        assert_close(law.tail_mass_cut, ref["tail_mass_cut"], rtol=1e-10, label=f"tail cut ({method})")
    gl = OD.trunc_t_gl_setup(nu, 10.0)
    assert_close(law.a_pre, gl["a"], rtol=1e-12, label="a_pre vs the GL route")
    assert_close(law.rescale, gl["k"], rtol=1e-12, label="rescale vs the GL route")
    assert_close(law.a_pre * law.rescale, 10.0, rtol=1e-14, label="a / sqrt(v(a)) = c")
    gold = G_TT.values[nu]
    for key in ("a_pre", "rescale", "var_pre", "kept_mass", "tail_mass_cut"):
        assert_close(getattr(law, key), gold[key], rtol=1e-11, label=f"stored golden {key}")
    assert_close(law.mean_abs(), gold["eabs"], rtol=1e-11, label="E|z|")
    assert_close(law.excess_kurtosis(), gold["exkurt"], rtol=1e-9, atol=1e-9, label="exkurt")
    for v in (law.a_pre, law.rescale, law.var_pre, law.kept_mass, law.tail_mass_cut):
        assert type(v) is float


def test_nu4_closed_form():
    """ν = 4: a = √(c² − 3) (= √97 at c = 10), v(a) = a²/(a² + 3) = 0.97, kept mass A(A² + 6)/(A² + 4)^{3/2}
    with A = a√2, tail e²(3 − e)/2 with e = 4/(R(R + A)); closed form 1e-14."""
    law = TruncatedStudentT(nu=4.0)
    ref = OD.trunc_t_nu4_closed(10.0)
    assert_close(law.a_pre, math.sqrt(97.0), rtol=1e-15, label="sqrt(97)")
    assert_close(law.var_pre, 0.97, rtol=1e-14)
    big_a = law.a_pre * math.sqrt(2.0)
    assert_close(law.kept_mass, big_a * (big_a ** 2 + 6.0) / (big_a ** 2 + 4.0) ** 1.5, rtol=1e-14)
    for key in ("a_pre", "var_pre", "rescale", "kept_mass", "tail_mass_cut", "eabs"):
        got = law.mean_abs() if key == "eabs" else getattr(law, key)
        assert_close(got, ref[key], rtol=1e-14, label=key)
    assert_close(law.excess_kurtosis(), ref["exkurt"], rtol=1e-9, label="exkurt")
    assert_close(law.kept_mass + law.tail_mass_cut, 1.0, rtol=1e-15)


@pytest.mark.parametrize("c", (2.0, 5.0, 20.0))
def test_other_truncation_points(c):
    for nu in (3.0, 4.0, 6.0):
        law = TruncatedStudentT(nu=nu, truncation_sd=c)
        ref = OD.trunc_t_constants(nu, c)
        assert_close(law.a_pre, ref["a_pre"], rtol=1e-12, label=f"a_pre nu {nu} c {c}")
        assert_close(law.mean_abs(), ref["eabs"], rtol=1e-12, label=f"E|z| nu {nu} c {c}")
        assert_close(law.excess_kurtosis(), ref["exkurt"], rtol=1e-9, atol=1e-9, label=f"exkurt nu {nu} c {c}")
        assert_close(law.support[1], c, rtol=1e-15)


def test_reading_a_is_not_implemented_but_documented():
    """Reading A (truncate at ±c, then rescale) would put the support at ±24.96 sd for ν 2.05: reading B keeps
    it exactly at ±c for every ν (owner question 7)."""
    for nu in (2.05, 3.0, 4.0):
        assert G_TT.values["reading_A_support"][nu] > 10.0
        law = TruncatedStudentT(nu=nu)
        assert_close(law.support[1], 10.0, rtol=1e-15)
        assert_close(law.ppf(1.0), 10.0, rtol=1e-15)


@pytest.mark.parametrize("nu", (2.05, 4.0))
def test_support_is_exactly_plus_minus_c(nu):
    law = TruncatedStudentT(nu=nu)
    c = law.truncation_sd
    above, below = np.nextafter(c, np.inf), np.nextafter(-c, -np.inf)
    assert not law.pdf(above) and not law.pdf(below)
    assert law.pdf(c) > 0.0 and law.pdf(-c) > 0.0
    assert_close(law.cdf([below, -c, c, above]), [0.0, 0.0, 1.0, 1.0], atol=1e-300)
    assert_close(law.sf([below, c, above]), [1.0, 0.0, 0.0], atol=1e-300)
    assert_close(law.ppf([0.0, 1.0]), [-c, c], rtol=1e-15)
    z = law.ppf(np.linspace(0.0, 1.0, 2001))
    assert np.all(np.abs(z) <= c)
    x = law.rvs(20_000, seed=3)
    assert np.all(np.abs(x) <= c)
    # the density jumps at ±c: f(c) = f_W(a)/(rescale·kept) > 0 (oracle)
    assert_close(law.pdf(c), math.exp(OD.TruncTZ(nu).logpdf(c)), rtol=1e-13)


@pytest.mark.parametrize("nu", (3.0, 4.0))
def test_cdf_and_ppf_near_the_support_ends(nu):
    """Close to −c the cdf is a difference F_W(w) − F_W(−a) of two small numbers: it keeps its absolute
    accuracy (1e-16) and the round trip ppf(cdf(z)) = z holds to 1e-12 there."""
    law, orc = TruncatedStudentT(nu=nu), OD.TruncTZ(nu)
    z = -10.0 + np.array([1e-9, 1e-6, 1e-3, 0.1, 1.0])
    assert_close(law.cdf(z), orc.cdf(z), atol=1e-16, label="cdf near -c")
    assert_close(law.ppf(law.cdf(z)), z, atol=1e-12, rtol=1e-12, label="round trip near -c")
    assert_close(law.ppf(law.sf(-z)), z, atol=1e-12, rtol=1e-12, label="round trip near +c (by sf)")


def test_u9_log_mgf_values():
    """ln M_Z(s) at the U9 market (s = 0.4·√2) against the oracle's stored values (adaptive quadrature;
    rel 1e-11 across venvs) and the oracle GL route computed in the test (1e-12)."""
    s = 0.4 * math.sqrt(2.0)
    for (nu, c), want in G_TT_U9.items():
        law = TruncatedStudentT(nu=nu, truncation_sd=c)
        assert_close(law.log_mgf(s), want, rtol=1e-11, label=f"stored nu {nu} c {c}")
        gl = OD.trunc_t_gl_setup(nu, c)
        assert_close(law.log_mgf(s), OD.trunc_t_gl_log_mgf(gl, s), rtol=1e-12, label=f"GL nu {nu} c {c}")


G_TT_U9 = OD.GOLDENS["truncated-t prices, U9 table"].values["u9_log_mgf"]


def test_large_argument_mgf_uses_finer_panels():
    """|u| > 4 switches to panels ≤ 2/|u| wide: still equal to log-space adaptive quadrature."""
    law = TruncatedStudentT(nu=4.0)
    for u in (8.0, -25.0):
        ref = math.log(OD.quad_panels(lambda z: math.exp(u * z + OD.TruncTZ(4.0).logpdf(z)), -10.0, 10.0,
                                      anchors=(0.0, 10.0 if u > 0 else -10.0)))
        assert_close(law.log_mgf(u), ref, rtol=1e-12, label=f"u {u}")
