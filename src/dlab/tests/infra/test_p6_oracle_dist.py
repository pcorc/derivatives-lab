"""Self-test of the Phase 6 distributions oracle ``dlab.tests._p6_oracle.distributions`` (sub-gate G0-dist;
contract §1.4).

The oracle is the golden source for B3 (``dlab.distributions``), so it is validated here without reference to
the code it will judge:

1. independence: an AST scan proves it imports only numpy / scipy / the standard library (and, at most, the
   earlier test oracles the contract lists); the scanner is first checked on a synthetic source;
2. the contract §1.4 table rows of this domain, each at its stated tolerance: the adaptive-quadrature law
   pricer reproduces Normal ≡ BS (M0, K 110: 2.460608286772217; 1e-12·max(S, K)) on the §4.4 T1 grid against
   two separate BS transcriptions (this module's and ``_p5_oracle``'s); the truncated t (ν 4, c 10) priced by
   the two independent methods (adaptive quadrature with incomplete-beta constants vs composite 40-node GL
   with GL constants) agrees at K 80 / 100 / 120 (atol 1e-12);
3. internal consistency of every oracle route the B3 goldens use: density normalization and moments by
   quadrature against the closed forms (G-LAWS: M9 E|z|, κ⁻, mixture cumulants, the skew-normal partial
   moments), CDFs against integrated densities, closed-form MGFs against log-space quadrature (including
   the GV-06 Laplace s = 1.4 case), the truncated-t constants by three routes (incomplete beta, quadrature,
   ν = 4 elementary closed form) and the GL setup, the pricer's direct put-call parity, the Laplace and
   Merton closed forms against quadrature (Merton also against ``_p4_oracle`` / ``_p5_oracle``), the M6
   Greeks against closed forms and finite differences, the accurate deep-OTM BS oracle against quadrature,
   the implied-vol inversion round trip, the GV-28 ladder, GV-22, the DL5 divergence demo, the truncation
   diagnostics and the inverse-transform sampler (a reduced Monte Carlo inside Bonferroni bands);
4. the golden index: every contract Appendix A id of this domain is present with a provenance label, its
   ERRATA ids are entry headings of specs/ERRATA.md, and every deterministic constant is recomputed from the
   oracle's functions (catches a transcription error or a silent change of the oracle). Constants stored on
   one venv and recomputed on the other use rtol ≥ 1e-11 (scipy ``betainc`` differs by up to 1.75e-12
   relative between 1.11.4 and 1.18.1); rounding-noise rows (the GV-28 strike-relative errors, IV
   flatness) are asserted as bounds; MC rows are documentation. The contract's printed digits are compared at
   their printed precision only (S15).

Measured runtimes: 162 tests in 2.1 s on numpy 2.5.5 / scipy 1.18.1 (slowest 0.17 s) and 3.8 s on numpy
1.26.4 / scipy 1.11.4 (slowest: the reduced sampler Monte Carlo, 1.2 s).

Sources: Phase 6 interface contract §1.4, §4.4, §0.4 (GV-28, GV-29), Appendix A, Appendix B; ERRATA GV-06,
GV-07, GV-11, GV-22, GV-28, GV-29, MS-03, MS-26.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys

import numpy as np
import pytest

from dlab.tests import _p4_oracle as P4
from dlab.tests import _p5_oracle as P5
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds, loglog_slope
from dlab.tests._p6_oracle import distributions as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
S0, T0, R0, Q0, SIG0 = (O.M0[k] for k in ("S", "T", "r", "q", "sigma"))
F0 = S0 * math.exp((R0 - Q0) * T0)
DF0 = math.exp(-R0 * T0)
MIX_A = (1.0, -0.05, 0.1, 0.2, 0.5)
MIX_B = (0.5, -0.2, 0.1, 0.15, 0.25)


def _v(gid, *keys):
    out = G[gid].values
    for k in keys:
        out = out[k]
    return out


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests._p3_oracle", "dlab.tests._p4_oracle", "dlab.tests._p5_oracle",
                "dlab.tests.oracles.heston_lewis"}


def _imports(source: str) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(("." * node.level) + (node.module or ""))
    return mods


def _bad_imports(source: str) -> list[str]:
    bad = []
    for name in _imports(source):
        top = name.split(".")[0]
        if name in ALLOWED_DLAB or top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def _dynamic_imports(source: str) -> list[str]:
    """Calls that could import a module behind the static scan's back."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name in ("__import__", "import_module", "exec", "eval"):
                out.append(f"line {node.lineno}: {name}")
    return out


def test_import_scanner_flags_dlab_relative_and_dynamic_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.distributions import laws\n"
           "from . import garch\nimport dlab.greeks.bsm\nfrom dlab.tests._p5_oracle import bs\n"
           "import pandas\nimport importlib\nm = importlib.import_module('dlab')\nx = __import__('dlab')\n")
    assert _bad_imports(src) == [".", "dlab.distributions", "dlab.greeks.bsm", "pandas"]
    assert _dynamic_imports(src) == ["line 10: import_module", "line 11: __import__"]


def test_oracle_imports_only_numpy_scipy_stdlib_and_listed_oracles():
    source = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert not _bad_imports(source), f"_p6_oracle/distributions imports {_bad_imports(source)}"
    assert not _dynamic_imports(source), _dynamic_imports(source)


# --------------------------------------------------------------------------------------------- #
# 2. the contract §1.4 rows of this domain
# --------------------------------------------------------------------------------------------- #
def test_adaptive_quad_pricer_normal_law_is_bs_at_m0_k110():
    """§1.4: Normal ≡ BS (S 100, K 110, T .5, r .03, q .01, σ .2: 2.460608286772217), 1e-12·max(S, K),
    against this module's BS and the separately written ``_p5_oracle.bs``."""
    tol = 1e-12 * 110.0
    for right in ("call", "put"):
        law = O.law_price_quad(O.NormalZ(), S0, 110.0, T0, R0, SIG0, Q0, right)
        assert_close(law, O.bs(S0, 110.0, T0, R0, SIG0, Q0, right), atol=tol, label=f"vs own bs {right}")
        assert_close(law, P5.bs(S0, 110.0, T0, R0, SIG0, Q0, right), atol=tol, label=f"vs _p5 bs {right}")
    assert_close(O.law_price_quad(O.NormalZ(), S0, 110.0, T0, R0, SIG0, Q0), 2.460608286772217, atol=tol)


@pytest.mark.parametrize("T,sig", [(0.5, 0.2), (2.0, 0.5), (0.05, 0.3)])
@pytest.mark.parametrize("r,q", [(0.03, 0.01), (0.0, 0.0), (-0.01, 0.02)])
def test_adaptive_quad_pricer_normal_law_is_bs_on_the_t1_grid(T, sig, r, q):
    """§4.4 T1 grid: K ∈ {50, 70, 90, 100, 110, 130, 160, 200} × both rights, 1e-12·max(S, K)."""
    for K in (50.0, 70.0, 90.0, 100.0, 110.0, 130.0, 160.0, 200.0):
        for right in ("call", "put"):
            law = O.law_price_quad(O.NormalZ(), S0, K, T, r, sig, q, right)
            assert_close(law, P5.bs(S0, K, T, r, sig, q, right), atol=1e-12 * max(S0, K),
                         label=f"K {K} {right} T {T} sig {sig} r {r} q {q}")


@pytest.mark.parametrize("nu", [3.0, 4.0, 5.0])
def test_truncated_t_two_independent_methods_agree(nu):
    """§1.4: ν 4, c 10 (and ν 3, 5): adaptive quadrature (incomplete-beta constants) vs composite GL (GL
    constants, reader d11) at K 80 / 100 / 120, atol 1e-12; both put and call."""
    law = O.TruncTZ(nu, 10.0)
    P = O.trunc_t_gl_setup(nu, 10.0)
    assert_close(P["a"], law.const["a_pre"], rtol=1e-12, label="a_pre: GL vs betainc")
    assert_close(P["k"], law.const["rescale"], rtol=1e-12, label="rescale: GL vs betainc")
    assert_close(P["zmax"], 10.0, rtol=1e-14, label="reading B support")
    for K in (80.0, 100.0, 120.0):
        for right in ("call", "put"):
            a = O.law_otm_quad(law, S0, K, T0, R0, SIG0, Q0, right)
            b = O.trunc_t_gl_price(P, S0, K, T0, R0, SIG0, Q0, right)
            assert_close(a, b, atol=1e-12, label=f"nu {nu} K {K} {right}")


def test_truncated_t_two_methods_reproduce_the_section_1_4_values():
    """§1.4 printed values (13 dp) at ν 4, c 10: 21.0411982361628 / 5.5373223022457 / 0.9959005246111."""
    P = O.trunc_t_gl_setup(4.0, 10.0)
    for K, printed in ((80.0, 21.0411982361628), (100.0, 5.5373223022457), (120.0, 0.9959005246111)):
        assert_close(O.trunc_t_gl_price(P, S0, K, T0, R0, SIG0, Q0), printed, atol=5e-14 + 1e-13)
        assert_close(O.law_price_quad(O.TruncTZ(4.0), S0, K, T0, R0, SIG0, Q0), printed, atol=5e-14 + 1e-13)


# --------------------------------------------------------------------------------------------- #
# 3. internal consistency of the oracle
# --------------------------------------------------------------------------------------------- #
def test_quad_panels_integrates_known_forms_and_refuses_a_bad_integrand():
    assert_close(O.quad_panels(lambda z: math.exp(-0.5 * z * z), -40.0, 40.0), math.sqrt(2.0 * math.pi),
                 rtol=1e-14)
    assert_close(O.quad_panels(lambda z: math.exp(-abs(z)), -50.0, 3.0, kinks=(0.0,)),
                 1.0 - math.exp(-50.0) + 1.0 - math.exp(-3.0), rtol=1e-14)
    assert_close(O.quad_panels(math.cos, 0.0, 1.0, anchors=(0.3,)), math.sin(1.0), rtol=1e-14)
    assert O.quad_panels(math.exp, 1.0, 0.0) == 0.0                              # empty interval
    with pytest.raises(RuntimeError):
        O.quad_panels(lambda z: math.nan, 0.0, 1.0)
    with pytest.raises(ValueError):
        O.quad_panels(math.exp, 0.0, math.inf)


def _laws():
    return [O.NormalZ(), O.LaplaceZ(), O.TruncTZ(3.0), O.TruncTZ(4.0), O.TruncTZ(5.0), O.TruncTZ(2.05),
            O.TruncTZ(4.0, 5.0), O.MixtureZ(*MIX_A), O.MixtureZ(*MIX_B), O.SkewNormalZ(-4.0)]


@pytest.mark.parametrize("law", _laws(), ids=lambda w: w.name + str(getattr(w, "nu", "")))
def test_every_law_is_standardized_by_log_space_quadrature(law):
    """∫f = 1, E Z = 0, Var Z = 1 to 1e-13 (the §4.4 protocol row's oracle side)."""
    m = O.moments_by_quad(law, fourth=False)
    assert_close(m["mass"], 1.0, atol=1e-13, label=f"{law.name} mass")
    assert_close(m["mean"], 0.0, atol=1e-13, label=f"{law.name} mean")
    assert_close(m["var"], 1.0, atol=1e-13, label=f"{law.name} var")


@pytest.mark.parametrize("nu", [2.05, 3.0, 4.0, 5.0, 8.0, 30.0])
def test_std_t_unit_variance_and_m9_eabs(nu):
    law = O.StdTZ(nu)
    assert_close(O.moment_quad(law, lambda z: 1.0), 1.0, atol=1e-13)
    assert_close(O.moment_quad(law, lambda z: z * z), 1.0, atol=1e-12 if nu < 2.1 else 1e-13)
    assert_close(O.moment_quad(law, abs), O.std_t_eabs(nu), rtol=1e-13, label="M9 E|z|")
    assert_close(O.moment_quad(law, lambda z: z * z, hi=0.0), 0.5, atol=1e-12, label="kappa-")
    if nu > 4.0:
        assert_close(O.moment_quad(law, lambda z: z ** 4) - 3.0, 6.0 / (nu - 4.0), rtol=1e-11, label="exkurt")


def test_std_t_log_density_routes_agree():
    """M9 form = ``scipy.stats.t.logpdf`` with scale = ``StdTZ.logpdf``; loglik = logpdf(ε/σ) − ½ln σ²."""
    z = np.array([-12.0, -3.1, -0.4, 0.0, 0.7, 2.5, 30.0])
    for nu in (2.05, 3.0, 5.0, 30.0):
        m9 = O.std_t_logpdf_m9(z, nu)
        assert_close(m9, O.std_t_logpdf_scipy(z, nu), atol=1e-13, label=f"M9 vs scipy nu {nu}")
        assert_close(m9, [O.StdTZ(nu).logpdf(float(x)) for x in z], atol=1e-13, label=f"M9 vs StdTZ nu {nu}")
        s2 = 0.013
        assert_close(O.std_t_loglik_m9(z * math.sqrt(s2), s2, nu), m9 - 0.5 * math.log(s2), atol=1e-13)
    assert_close(O.std_normal_logpdf([0.0, 1.5]), [-0.5 * math.log(2 * math.pi), -1.125 - 0.5 * math.log(2 * math.pi)],
                 atol=1e-15)
    assert isinstance(O.std_t_logpdf_m9(0.3, 5.0), float)


@pytest.mark.parametrize("pars", [MIX_A, MIX_B, (1.0, -0.1, 0.15, 0.15, 1.0), (0.0, -0.1, 0.1, 0.2, 0.5)])
def test_mixture_closed_forms_match_quadrature(pars):
    """GV-07 / GV-11: κ⁻, P(z<0), E|z|, skewness and excess kurtosis closed form vs quadrature, 1e-13."""
    cf = O.mixture_moments(*pars)
    qd = O.moments_by_quad(O.MixtureZ(*pars))
    for k in ("pneg", "kneg", "eabs", "skew", "exkurt"):
        assert_close(cf[k], qd[k], atol=1e-13, label=k)
    assert_close(cf["mean"], 0.0, atol=1e-15)
    assert_close(cf["var"], 1.0, atol=1e-14)
    assert_close(cf["sigma_total"] ** 2, pars[3] ** 2 + pars[0] * (pars[1] ** 2 + pars[2] ** 2), rtol=1e-14)


def test_skew_normal_partial_moment_closed_forms_match_quadrature():
    """GV-07 evidence: skew-normal(−4) P(z<0) 0.4388563095592316, κ⁻ 0.6090867017203809 (closed form via
    Owen's T vs quadrature, 1e-13); the two differ (κ⁻ ≠ P(z<0) for a skewed law)."""
    cf = O.skewnorm_moments(-4.0)
    qd = O.moments_by_quad(O.SkewNormalZ(-4.0))
    for k in ("pneg", "kneg", "eabs", "skew", "exkurt"):
        assert_close(cf[k], qd[k], atol=1e-13, label=k)
    assert cf["kneg"] - cf["pneg"] > 0.17


@pytest.mark.parametrize("law", _laws() + [O.StdTZ(3.0)], ids=lambda w: w.name + str(getattr(w, "nu", "")))
def test_cdf_closed_forms_match_integrated_densities(law):
    lo, hi = law.support
    lo = max(lo, -30.0)
    for x in (-4.0, -1.0, -0.2, 0.0, 0.3, 2.0, 7.5):
        if not lo < x < hi:
            continue
        integ = O.moment_quad(law, lambda z: 1.0, hi=x) if math.isinf(law.support[0]) else \
            O.quad_panels(lambda z: math.exp(law.logpdf(z)), lo, x, kinks=law.kinks)
        assert_close(float(law.cdf(x)), integ, atol=1e-13, label=f"{law.name} cdf({x})")
    if math.isfinite(hi):
        assert_close(float(law.cdf(hi)), 1.0, atol=1e-15)
        assert_close(float(law.cdf(hi + 1.0)), 1.0, atol=1e-15)
        assert_close(float(law.cdf(-hi - 1.0)), 0.0, atol=1e-300)


@pytest.mark.parametrize("law,us", [
    (O.NormalZ(), (0.1414, 0.5, 2.0)), (O.LaplaceZ(), (0.1414, 0.5, 1.0, 1.4)),
    (O.MixtureZ(*MIX_A), (0.1414, 0.162, 0.6)), (O.SkewNormalZ(-4.0), (0.1414, 0.8))],
    ids=["normal", "laplace", "mixture", "skewnorm"])
def test_closed_form_mgfs_match_log_space_quadrature(law, us):
    """Including GV-06: at s = 1.4 the Laplace MGF is 50 (the log-space QAGI integral reaches it; a ±60 box
    would give 28.8)."""
    for u in us:
        assert_close(O.mgf_by_quad(law, u), math.exp(law.log_mgf(u)), rtol=1e-13, label=f"{law.name} M({u})")
        h = 1e-4 * min(1.0, math.sqrt(2.0) - u) if law.name == "laplace" else 1e-5   # stay off the pole
        fd = (law.log_mgf(u + h) - law.log_mgf(u - h)) / (2 * h)
        assert_close(law.dlog_mgf(u), fd, rtol=1e-8, label=f"{law.name} M'/M({u})")
    assert_close(math.exp(O.LaplaceZ().log_mgf(1.4)), 50.0, rtol=1e-14)
    assert O.LaplaceZ().log_mgf(math.sqrt(2.0)) == math.inf


def test_truncated_t_mgf_quadrature_routes_agree():
    for nu in (3.0, 4.0):
        law = O.TruncTZ(nu)
        P = O.trunc_t_gl_setup(nu, 10.0)
        for u in (0.1414, 0.5657):
            assert_close(law.log_mgf(u), O.trunc_t_gl_log_mgf(P, u), atol=1e-14, label=f"nu {nu} u {u}")
    assert O.StdTZ(4.0).log_mgf(0.1) == math.inf
    assert_close(O.StdTZ(4.0).log_mgf(0.0), 0.0, atol=1e-300)


@pytest.mark.parametrize("nu", [2.05, 2.5, 3.0, 4.0, 5.0, 8.0])
@pytest.mark.parametrize("c", [5.0, 10.0, 20.0])
def test_truncated_t_constants_betainc_vs_quadrature(nu, c):
    """Incomplete-beta closed forms vs density quadrature (reader d2) for every constant, and the reading-B
    identities: support a_pre·rescale = c, Var Z = 1."""
    cb = O.trunc_t_constants(nu, c)
    cq = O.trunc_t_constants(nu, c, method="quad")
    for k in ("a_pre", "var_pre", "rescale", "kept_mass", "tail_mass_cut", "eabs", "exkurt"):
        assert_close(cb[k], cq[k], rtol=1e-12, label=k)
    assert_close(cb["a_pre"] * cb["rescale"], c, rtol=1e-14)
    assert_close(cb["kept_mass"] + cb["tail_mass_cut"], 1.0, atol=1e-15)
    assert cb["support"] == c


@pytest.mark.parametrize("c", [5.0, 10.0, 20.0])
def test_truncated_t_nu4_elementary_closed_form(c):
    """DL3: ν = 4, a = √(c² − 3), v = a²/(a² + 3), P(|T| < A) = A(A² + 6)/(A² + 4)^{3/2} (closed form 1e-14
    against the incomplete-beta route; root-solved a_pre 1e-14)."""
    cf = O.trunc_t_nu4_closed(c)
    cb = O.trunc_t_constants(4.0, c)
    for k in ("a_pre", "var_pre", "rescale", "kept_mass", "eabs"):
        assert_close(cb[k], cf[k], rtol=1e-14, label=k)
    assert_close(cb["tail_mass_cut"], cf["tail_mass_cut"], rtol=1e-12, label="tail")
    assert_close(cb["exkurt"], cf["exkurt"], rtol=1e-13, label="exkurt")
    assert_close(cf["a_pre"], math.sqrt(c * c - 3.0), rtol=1e-15)


@pytest.mark.parametrize("nu", [2.05, 3.0, 4.0, 5.0])
def test_truncated_t_law_density_moments(nu):
    """The TruncTZ density integrates to 1 with E|z| and excess kurtosis equal to the constants; κ⁻ = ½;
    reading A has the wider support c·rescale."""
    law = O.TruncTZ(nu)
    m = O.moments_by_quad(law)
    assert_close(m["eabs"], law.const["eabs"], rtol=1e-12)
    assert_close(m["exkurt"], law.const["exkurt"], rtol=1e-11)
    assert_close(m["kneg"], 0.5, atol=1e-13)
    lawA = O.TruncTZ(nu, reading="A")
    assert lawA.support[1] > 10.0
    assert_close(O.moments_by_quad(lawA, fourth=False)["var"], 1.0, atol=1e-13)


@pytest.mark.parametrize("law,sig,T", [
    (O.NormalZ(), 0.2, 0.5), (O.LaplaceZ(), 0.2, 0.5), (O.LaplaceZ(), 1.3, 1.0), (O.TruncTZ(3.0), 0.2, 0.5),
    (O.TruncTZ(4.0), 0.4, 2.0), (O.MixtureZ(*MIX_A), 0.229128784747792, 0.5)],
    ids=["normal", "laplace", "laplace-s1.3", "tt3", "tt4-s.566", "mixture"])
def test_law_pricer_direct_parity_martingale_and_shape(law, sig, T):
    """T0 on the oracle side: both sides priced directly satisfy C − P = DF(F − K) (≤ 1e-12·max(S, K));
    E e^X = 1; calls decrease and are convex in K on a non-uniform grid; DF(F − K)⁺ ≤ C ≤ DF·F."""
    r, q = R0, Q0
    F = S0 * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sig * math.sqrt(T)
    assert_close(O.mgf_by_quad(law, s) * math.exp(-law.log_mgf(s)), 1.0, atol=1e-13, label="E e^X")
    Ks = np.array([40.0, 70.0, 85.0, 97.0, 100.0, 104.0, 120.0, 150.0, 200.0])
    calls = []
    for K in Ks:
        c = O.law_otm_quad(law, S0, K, T, r, sig, q, "call")
        p = O.law_otm_quad(law, S0, K, T, r, sig, q, "put")
        assert_close(c - p, DF * (F - K), atol=1e-12 * max(S0, K), label=f"parity K {K}")
        assert DF * max(F - K, 0.0) - 1e-12 * S0 <= c <= DF * F
        calls.append(c)
    calls = np.array(calls)
    assert np.all(np.diff(calls) <= 1e-12 * S0)
    slopes = np.diff(calls) / np.diff(Ks)
    assert np.all(np.diff(slopes) >= -1e-12)


def test_law_pricer_refuses_inadmissible_laws():
    with pytest.raises(ValueError):
        O.law_price_quad(O.StdTZ(4.0), S0, 110.0, T0, R0, SIG0, Q0)
    with pytest.raises(ValueError):
        O.law_price_quad(O.LaplaceZ(), S0, 110.0, 1.0, R0, 1.5, Q0)
    with pytest.raises(ValueError):
        O.laplace_price(S0, 110.0, 1.0, R0, 1.5, Q0)


def test_laplace_closed_forms_vs_quadrature():
    """GV-06: compact = two-term = quadrature at M0 and at s 1.4 (1e-11·S); the compact OTM forms at
    s .1414 agree with quadrature to rel 1e-12 where the two-term form loses digits (K 40 put)."""
    law = O.LaplaceZ()
    for T, sig in ((0.5, 0.2), (1.0, 1.0), (1.0, 1.4)):
        for K in (60.0, 100.0, 140.0):
            for right in ("call", "put"):
                cf = O.laplace_price(S0, K, T, R0, sig, Q0, right)
                assert_close(O.laplace_price(S0, K, T, R0, sig, Q0, right, form="two_term"), cf, atol=1e-11 * S0)
                assert_close(O.law_price_quad(law, S0, K, T, R0, sig, Q0, right), cf, atol=1e-11 * S0,
                             label=f"T {T} sig {sig} K {K} {right}")
    for K, right in ((40.0, "put"), (110.0, "call"), (300.0, "call")):
        assert_close(O.law_otm_quad(law, S0, K, T0, R0, SIG0, Q0, right),
                     O.laplace_price(S0, K, T0, R0, SIG0, Q0, right), rtol=1e-12, label=f"compact K {K}")


@pytest.mark.parametrize("K", [70.0, 101.0, 110.0, 160.0])
def test_laplace_closed_form_greeks_vs_quadrature_and_fd(K):
    """M6: Δ, Γ closed form vs quadrature (rel 1e-12) on both sides of μ; scale-vega closed form (the
    derivative of the compact form) vs the quadrature formula and a central FD of the closed-form price."""
    g = O.laplace_greeks(S0, K, T0, R0, SIG0, Q0)
    gq = O.law_greeks_quad(O.LaplaceZ(), S0, K, T0, R0, SIG0, Q0)
    for k in ("delta_call", "delta_put", "gamma", "vega"):
        assert_close(g[k], gq[k], rtol=1e-12, label=k)
    h = 1e-5
    fd = (O.laplace_price(S0, K, T0, R0, SIG0 + h, Q0) - O.laplace_price(S0, K, T0, R0, SIG0 - h, Q0)) / (2 * h)
    assert_close(g["vega"], fd, rtol=1e-7, label="vega vs FD")


def test_laplace_delta_gamma_fd_converge_at_order_two():
    """§4.4 Greeks row (oracle side): central-FD errors of Δ and Γ at h = 1e-2/1e-3/1e-4·S fall as h²."""
    g = O.laplace_greeks(S0, 110.0, T0, R0, SIG0, Q0)
    hs, ed, eg = [], [], []
    for rel in (1e-2, 1e-3, 1e-4):
        h = rel * S0
        cp, c0, cm = (O.laplace_price(S0 + h, 110.0, T0, R0, SIG0, Q0), O.laplace_price(S0, 110.0, T0, R0, SIG0, Q0),
                      O.laplace_price(S0 - h, 110.0, T0, R0, SIG0, Q0))
        hs.append(h)
        ed.append((cp - cm) / (2 * h) - g["delta_call"])
        eg.append((cp - 2 * c0 + cm) / h ** 2 - g["gamma"])
    assert_close(loglog_slope(hs, ed), 2.0, atol=0.01)
    assert_close(loglog_slope(hs[:2], eg[:2]), 2.0, atol=0.01)


@pytest.mark.parametrize("law,sig", [(O.TruncTZ(4.0), 0.2), (O.TruncTZ(3.0, 5.0), 0.4),
                                     (O.MixtureZ(*MIX_A), 0.229128784747792)], ids=["tt4", "tt3-c5", "mixture"])
@pytest.mark.parametrize("K", [85.0, 110.0])
def test_quadrature_greeks_match_shape_fixed_finite_differences(law, sig, K):
    """M6 for laws without closed forms: Δ, Γ, scale-vega (μ'(s) from the quadrature / component
    M'/M) vs central FD of the adaptive-quadrature price at fixed law shape (rel 1e-6)."""
    g = O.law_greeks_quad(law, S0, K, T0, R0, sig, Q0)
    hS, hv = 1e-4 * S0, 1e-5                       # FD truncation ~h²: 1e-3·S would leave ~1e-5 relative

    def c(S=S0, v=sig):
        return O.law_price_quad(law, S, K, T0, R0, v, Q0)

    assert_close(g["delta_call"], (c(S0 + hS) - c(S0 - hS)) / (2 * hS), rtol=1e-6, label="delta")
    assert_close(g["gamma"], (c(S0 + hS) - 2 * c() + c(S0 - hS)) / hS ** 2, rtol=1e-5, label="gamma")
    assert_close(g["vega"], (c(v=sig + hv) - c(v=sig - hv)) / (2 * hv), rtol=1e-6, label="vega")
    h = 1e-5
    assert_close(law.dlog_mgf(0.3), (law.log_mgf(0.3 + h) - law.log_mgf(0.3 - h)) / (2 * h), rtol=1e-8)


@pytest.mark.parametrize("K", [60.0, 100.0, 110.0, 150.0])
@pytest.mark.parametrize("sig,T", [(0.2, 0.5), (0.5, 2.0)])
def test_normal_law_quadrature_greeks_are_bs_greeks(K, sig, T):
    """M6 with the Normal law reduces to BS: Δ, Γ, scale-vega vs ``bs_greeks`` and ``_p5_oracle`` (rel 1e-12)."""
    gq = O.law_greeks_quad(O.NormalZ(), S0, K, T, R0, sig, Q0)
    bc = O.bs_greeks(S0, K, T, R0, sig, Q0, "call")
    bp = O.bs_greeks(S0, K, T, R0, sig, Q0, "put")
    assert_close(gq["delta_call"], bc["delta"], atol=1e-13)
    assert_close(gq["delta_put"], bp["delta"], atol=1e-13)
    assert_close(gq["gamma"], bc["gamma"], rtol=1e-12)
    assert_close(gq["vega"], bc["vega"], rtol=1e-12)
    assert_close(bc["delta"], P5.bs_delta(S0, K, T, R0, sig, Q0, "call"), rtol=1e-13)
    assert_close(bc["gamma"], P5.bs_gamma(S0, K, T, R0, sig, Q0), rtol=1e-13)
    assert_close(bc["vega"], P5.bs_vega(S0, K, T, R0, sig, Q0), rtol=1e-13)


@pytest.mark.parametrize("right", ["call", "put"])
def test_bs_theta_rho_epsilon_vs_finite_differences(right):
    """θ = ∂V/∂t = −∂V/∂T per calendar year, ρ = ∂V/∂r, ε = ∂V/∂q (rel 1e-7 vs central FD of ``_p5_oracle.bs``)."""
    g = O.bs_greeks(S0, 110.0, T0, R0, SIG0, Q0, right)
    h = 1e-5
    fd_t = -(P5.bs(S0, 110.0, T0 + h, R0, SIG0, Q0, right) - P5.bs(S0, 110.0, T0 - h, R0, SIG0, Q0, right)) / (2 * h)
    fd_r = (P5.bs(S0, 110.0, T0, R0 + h, SIG0, Q0, right) - P5.bs(S0, 110.0, T0, R0 - h, SIG0, Q0, right)) / (2 * h)
    fd_q = (P5.bs(S0, 110.0, T0, R0, SIG0, Q0 + h, right) - P5.bs(S0, 110.0, T0, R0, SIG0, Q0 - h, right)) / (2 * h)
    assert_close(g["theta"], fd_t, rtol=1e-7)
    assert_close(g["rho"], fd_r, rtol=1e-7)
    assert_close(g["epsilon"], fd_q, rtol=1e-7)


@pytest.mark.parametrize("K", [70.0, 100.0, 110.0, 140.0])
def test_mixture_law_is_merton_and_the_merton_series_has_three_transcriptions(K):
    """GV-11: the standardized mixture priced at σ_total equals the own Merton series (1e-11·max(S, K)); the
    own series equals ``_p4_oracle.merton_series`` and ``_p5_oracle.merton_series`` (rel 1e-12)."""
    mix = O.mixture_from_merton(1.0, -0.05, 0.1, 0.2, T0)
    for right, cp in (("call", 1), ("put", -1)):
        own = O.merton_price(S0, K, T0, R0, 0.2, Q0, right, lam=1.0, mu_j=-0.05, delta=0.1)
        assert_close(O.law_price_quad(mix, S0, K, T0, R0, mix.sigma_total, Q0, right), own,
                     atol=1e-11 * max(S0, K), label=f"mixture vs merton {right}")
        assert_close(own, P4.merton_series(S0, K, T0, R0, Q0, 0.2, 1.0, -0.05, 0.1, cp), rtol=1e-12)
        assert_close(own, P5.merton_series(S0, K, T0, R0, 0.2, Q0, 1.0, -0.05, 0.1, right), rtol=1e-12)
    assert_close(O.merton_price(S0, K, T0, R0, 0.2, Q0, lam=0.0, mu_j=-0.05, delta=0.1),
                 O.bs(S0, K, T0, R0, 0.2, Q0), rtol=1e-15)


def test_bs_matches_p5_oracle_and_bs_otm_is_accurate_in_the_tails():
    """Own BS = ``_p5_oracle.bs``; ``bs_otm`` = BS where BS is accurate, and = the adaptive Normal-law
    quadrature (an independent route) to rel 1e-10 deep in both wings (GV-28 reference)."""
    K = np.array([50.0, 80.0, 100.0, 101.0, 120.0, 200.0])
    for right in ("call", "put"):
        assert_close(O.bs(S0, K, T0, R0, SIG0, Q0, right), P5.bs(S0, K, T0, R0, SIG0, Q0, right), atol=1e-13 * S0)
    for k in (80.0, 95.0, 101.0, 110.0, 130.0):
        right = "call" if k >= F0 else "put"
        assert_close(O.bs_otm(S0, k, T0, R0, SIG0, Q0), P5.bs(S0, k, T0, R0, SIG0, Q0, right), rtol=1e-12)
    for k, right in ((30.0, "put"), (40.0, "put"), (250.0, "call"), (300.0, "call"), (400.0, "call")):
        ref = O.bs_otm(S0, k, T0, R0, SIG0, Q0)
        assert 0.0 < ref < 1e-9 * F0
        assert_close(O.law_otm_quad(O.NormalZ(), S0, k, T0, R0, SIG0, Q0, right), ref, rtol=1e-10, label=f"K {k}")


def test_bs_iv_round_trip_including_deep_otm():
    """OTM prices invert to σ (rel 1e-12) down to 1e-14·F; an ITM price is moved to the OTM side by
    parity first (accurate while the OTM price is not tiny against the intrinsic value)."""
    n = 0
    for sig in (0.05, 0.2, 0.8):
        for k in (-1.5, -0.4, -0.05, 0.0, 0.3, 1.0, 2.0):
            K = F0 * math.exp(k)
            otm_right = "call" if K >= F0 else "put"
            otm = O.bs_otm(S0, K, T0, R0, sig, Q0)
            if otm < 1e-14 * F0:
                continue
            n += 1
            assert_close(O.bs_iv(otm, S0, K, T0, R0, Q0, otm_right), sig, rtol=1e-12, label=f"sig {sig} k {k}")
            if otm > 1e-3 * F0:
                itm_right = "put" if otm_right == "call" else "call"
                p = P5.bs(S0, K, T0, R0, sig, Q0, itm_right)
                assert_close(O.bs_iv(p, S0, K, T0, R0, Q0, itm_right), sig, rtol=1e-9, label=f"ITM sig {sig} k {k}")
    assert n == 14                                                  # cells with OTM >= 1e-14 F
    assert math.isnan(O.bs_iv(0.0, S0, 130.0, T0, R0, Q0, "call"))


def test_law_smile_normal_law_is_flat():
    """DL8 oracle side: the Normal law's smile is flat to 1e-13 on the §4.4 k grid and on 41 strikes."""
    iv = O.law_smile(O.NormalZ(), S0, T0, R0, SIG0, Q0)
    assert_close(iv, SIG0, atol=1e-13)
    ks = np.log(np.linspace(60.0, 160.0, 41) / F0)
    assert_close(O.law_smile(O.NormalZ(), S0, T0, R0, SIG0, Q0, ks), SIG0, atol=1e-13)


def test_gv28_ladder_absolute_rule_fails_relative_rule_holds():
    """GV-28: the absolute limit z_hi = s + 8.5 corrupts deep-OTM prices (relative error 3.1e-8 → 100%
    as the floor drops); the strike-relative rule keeps every price to < 1e-12 relative down to 3.9e-20·F
    and the IV flat to < 1e-14 for OTM ≥ 1e-14·F."""
    lad = O.gv28_ladder()
    st = G["GV-28 deep OTM"].values
    assert_close(lad["min_otm_over_F"], st["min_otm_over_F"], rtol=1e-10)
    for f in (1e-16, 1e-14, 1e-12, 1e-10):
        assert_close(lad["absolute"][f], st["absolute"][f], rtol=1e-5, label=f"absolute floor {f}")
        assert lad["absolute_counts"][f] == st["counts"][f]
    assert_close(lad["absolute"][1e-300], 1.0, atol=1e-12)                 # K 30: empty interval, price 0
    assert max(lad["relative"].values()) < 1e-12
    assert lad["iv_flatness"] < 1e-14 and lad["iv_count"] == st["iv_count"]
    assert max(st["relative"].values()) < 1e-12 and st["iv_flatness"] < 1e-14


def test_gv22_f_only_xmax_truncates_the_share_integral():
    d = O.gv22_demo()
    st = G["Laplace"].values["gv22"]
    for k in ("z_f", "z_k", "share_integral_truncated", "call_over_F_truncated", "share_integral_exact",
              "call_over_F_exact"):
        assert_close(d[k], st[k], rtol=1e-12, label=k)
    assert_close(d["share_integral_exact"] - O.law_greeks_quad(O.LaplaceZ(), 100.0, 100.0, 1.0, 0.0, 1.4)[
        "delta_call"], 0.0, atol=1e-12, label="exact share integral = quadrature delta")
    assert d["share_integral_truncated"] < 0.3 * d["share_integral_exact"]


def test_raw_t_partial_mgf_diverges_and_truncated_diagnostics():
    """DL5 demo and the §4.4 'labels and diagnostics' row (oracle side)."""
    s = 0.2 * math.sqrt(0.5)
    vals = [O.raw_t_partial_mgf(4.0, s, L) for L in (10.0, 50.0, 100.0, 200.0, 400.0)]
    assert np.all(np.diff(vals) > 0.0) and vals[-1] > 1e12
    law = O.TruncTZ(4.0)
    assert_close(O.edge_q_mass(law), O.quad_panels(lambda z: math.exp(law.logpdf(z)), 9.0, 10.0), rtol=1e-13)
    assert_close(O.edge_q_mass(law), float(law.cdf(10.0) - law.cdf(9.0)), rtol=1e-10)
    assert O.edge_share_mass(law, s) < 1e-3 < O.edge_share_mass(law, 0.4 * math.sqrt(2.0))
    assert_close(O.log_mgf_excess(O.NormalZ(), 0.7), 0.0, atol=1e-300)
    with pytest.raises(ValueError):
        O.edge_share_mass(O.NormalZ(), s)


def test_truncated_t_sampler_reduced_monte_carlo():
    """rvs MC row, reduced (2e5 draws, independent seeds): mean 0, var 1 (truncated-t var SE from exkurt
    5.46), support ±c, and the K 110 call payoff mean, each inside z_B(3, .01) bands of the quadrature."""
    rng = independent_seeds(1)[0]
    law = O.TruncTZ(4.0)
    n = 200_000
    z = O.trunc_t_draws(4.0, 10.0, n, rng)
    zb = bonferroni_z(3, 0.01)
    assert np.max(np.abs(z)) <= 10.0
    assert abs(z.mean()) <= zb / math.sqrt(n)
    assert abs(z.var() - 1.0) <= zb * math.sqrt((law.const["exkurt"] + 2.0) / n)
    s = SIG0 * math.sqrt(T0)
    pay = DF0 * np.maximum(F0 * np.exp(-law.log_mgf(s) + s * z) - 110.0, 0.0)
    quad = O.law_price_quad(law, S0, 110.0, T0, R0, SIG0, Q0)
    assert abs(pay.mean() - quad) <= zb * pay.std(ddof=1) / math.sqrt(n)


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured")
EXTRA_IDS = ("admissibility", "labels and diagnostics", "rvs MC")


def test_every_appendix_a_id_of_the_domain_is_indexed_with_a_label():
    assert set(O.APPENDIX_A_IDS) == {"G-LAWS", "G-TT", "Normal ≡ BS, mixture ≡ Merton", "Laplace",
                                     "GV-28 deep OTM", "truncated-t prices, U9 table", "smiles, D2"}
    assert set(G) == set(O.APPENDIX_A_IDS) | set(EXTRA_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values and g.setup and g.where, gid
    for gid in ("GV-28 deep OTM", "smiles, D2", "Laplace", "Normal ≡ BS, mixture ≡ Merton"):
        assert G[gid].errata, gid


def test_golden_errata_ids_are_register_entry_headings():
    errata = REPO / "specs" / "ERRATA.md"
    if not errata.is_file():                                       # pragma: no cover
        pytest.skip("specs/ERRATA.md is not next to the source tree (installed copy)")
    headings = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", errata.read_text(encoding="utf-8"), re.M))
    used = {e for g in G.values() for e in g.errata}
    assert used, "no ERRATA ids cited"
    assert used <= headings, sorted(used - headings)
    assert {"GV-28", "GV-29"} <= headings


def test_golden_g_laws_recompute():
    st = G["G-LAWS"].values
    assert_close(st["normal_eabs"], math.sqrt(2.0 / math.pi), rtol=1e-15)
    assert_close(st["laplace_eabs"], O.laplace_moments()["eabs"], rtol=1e-15)
    for nu, v in st["std_t_eabs"].items():
        assert_close(O.std_t_eabs(nu), v, rtol=1e-13, label=f"E|z| nu {nu}")
    for nu, v in st["std_t_exkurt"].items():
        assert_close(O.std_t_moments(nu)["exkurt"], v, rtol=1e-15)
    for key, pars in (("mixture_a", MIX_A), ("mixture_b", MIX_B)):
        cf = O.mixture_moments(*pars)
        for k, v in st[key].items():
            assert_close(cf[k], v, rtol=1e-12, atol=1e-15, label=f"{key} {k}")
    sn = O.skewnorm_moments(-4.0)
    for k, v in st["skewnorm"].items():
        assert_close(sn[k], v, rtol=1e-12, label=f"skewnorm {k}")
    z = np.array(G["G-LAWS"].setup["loglik_z"])
    assert_close(O.std_t_loglik_m9(z * math.sqrt(0.013), 0.013, 5.0), st["std_t_loglik_m9"], rtol=1e-13)


def test_golden_g_tt_recompute():
    st = G["G-TT"].values
    for nu in (2.05, 3.0, 4.0, 5.0):
        cb = O.trunc_t_constants(nu, 10.0)
        for k, v in st[nu].items():
            assert_close(cb[k], v, rtol=1e-11, label=f"nu {nu} {k}")
    cf = O.trunc_t_nu4_closed(10.0)
    for k, v in st["nu4_closed"].items():
        assert_close(cf[k], v, rtol=1e-14, label=f"nu4 closed {k}")
    for nu, v in st["reading_A_support"].items():
        assert_close(O.trunc_t_constants(nu, 10.0, reading="A")["support"], v, rtol=1e-11)


def test_golden_normal_bs_mixture_merton_recompute():
    st = G["Normal ≡ BS, mixture ≡ Merton"].values
    mix = O.mixture_from_merton(1.0, -0.05, 0.1, 0.2, T0)
    assert_close(O.bs(S0, 110.0, T0, R0, SIG0, Q0, "call"), st["normal_call_K110"], rtol=1e-14)
    assert_close(O.bs(S0, 110.0, T0, R0, SIG0, Q0, "put"), st["normal_put_K110"], rtol=1e-14)
    assert_close(mix.sigma_total, st["sigma_total"], rtol=1e-15)
    for right in ("call", "put"):
        assert_close(O.merton_price(S0, 110.0, T0, R0, 0.2, Q0, right, lam=1.0, mu_j=-0.05, delta=0.1),
                     st[f"mixture_{right}_K110"], rtol=1e-13)
    assert_close(-mix.log_mgf(mix.s), st["mixture_mu"], rtol=1e-13)
    assert abs(st["mixture_mu"] - st["minus_half_s2"]) > 1e-4                     # GV-11 mean shift
    assert_close(O.bs(S0, 110.0, T0, R0, mix.sigma_total, Q0), st["bs_sigma_total_call_K110"], rtol=1e-14)


def test_golden_laplace_recompute():
    st = G["Laplace"].values
    for K, v in st["m0_calls"].items():
        assert_close(O.laplace_price(S0, K, T0, R0, SIG0, Q0), v, rtol=1e-14)
    for K, v in st["s14_calls"].items():
        assert_close(O.laplace_price(S0, K, 1.0, R0, 1.4, Q0), v, rtol=1e-14)
    c = st["compact"]
    assert_close(O.laplace_price(S0, 40.0, T0, R0, SIG0, Q0, "put"), c["K40_put"], rtol=1e-14)
    assert_close(O.laplace_price(S0, 110.0, T0, R0, SIG0, Q0, "call"), c["K110_call"], rtol=1e-14)
    assert_close(O.laplace_price(S0, 300.0, T0, R0, SIG0, Q0, "call"), c["K300_call"], rtol=1e-14)
    g = O.laplace_greeks(S0, 110.0, T0, R0, SIG0, Q0)
    for k, v in st["greeks_K110"].items():
        assert_close(g[k], v, rtol=1e-14, label=k)
    assert_close(st["vega_fd_h1e-5"], g["vega"], rtol=1e-8)                        # FD documentation
    for rel, v in st["fd_error_delta"].items():
        assert_close(v, 2.784e-4 * (rel / 1e-2) ** 2, rtol=2e-3, label=f"delta FD err h {rel}")


def test_golden_truncated_t_prices_and_u9_recompute():
    st = G["truncated-t prices, U9 table"].values
    for nu, vals in st["m0_calls"].items():
        law = O.TruncTZ(nu)
        for K, v in zip((80.0, 100.0, 120.0), vals):
            assert_close(O.law_price_quad(law, S0, K, T0, R0, SIG0, Q0), v, atol=1e-12, label=f"nu {nu} K {K}")
    assert_close(O.law_price_quad(O.TruncTZ(4.0), S0, 110.0, T0, R0, SIG0, Q0), st["nu4_call_K110"], atol=1e-12)
    for (nu, c), vals in st["u9_calls"].items():
        law = O.TruncTZ(nu, c)
        assert_close(law.log_mgf(0.4 * math.sqrt(2.0)), st["u9_log_mgf"][(nu, c)], rtol=1e-12)
        for K, v in zip((100.0, 200.0, 400.0), vals):
            assert_close(O.law_price_quad(law, 100.0, K, 2.0, 0.0, 0.4, 0.0), v, atol=1e-11,
                         label=f"U9 nu {nu} c {c} K {K}")
    assert_close([O.bs(100.0, K, 2.0, 0.0, 0.4, 0.0) for K in (100.0, 200.0, 400.0)], st["u9_bs"], rtol=1e-14)


def test_golden_smiles_and_d2_recompute():
    st = G["smiles, D2"].values
    mix = O.mixture_from_merton(1.0, -0.05, 0.1, 0.2, T0)
    iv = {
        "laplace": O.law_smile(None, S0, T0, R0, SIG0, Q0, pricer=O.laplace_price),
        "t_trunc_nu4": O.law_smile(O.TruncTZ(4.0), S0, T0, R0, SIG0, Q0),
        "t_trunc_nu3": O.law_smile(O.TruncTZ(3.0), S0, T0, R0, SIG0, Q0),
        "mixture_sigma_total": O.law_smile(mix, S0, T0, R0, mix.sigma_total, Q0),
    }
    for k, v in st["iv"].items():
        assert_close(iv[k], v, atol=1e-13, label=f"IV {k}")
    assert_close(O.law_smile(O.LaplaceZ(), S0, T0, R0, SIG0, Q0), st["iv"]["laplace"], atol=1e-13,
                 label="Laplace smile by quadrature")
    assert_close(st["laplace_atm_forward_iv"], st["iv"]["laplace"][3], rtol=1e-15)
    lap = st["iv"]["laplace"]
    assert_close(lap[4] - lap[2], st["laplace_asymmetry_0.1"], atol=1e-13)
    for K, v in st["d2_laplace_minus_bs"].items():
        right = "call" if K >= F0 else "put"
        assert_close(O.laplace_price(S0, K, T0, R0, SIG0, Q0, right) - O.bs(S0, K, T0, R0, SIG0, Q0, right), v,
                     atol=1e-13, label=f"D2 K {K}")
    assert max(st["d2_laplace_minus_bs"].values(), key=abs) == st["d2_laplace_minus_bs"][100.0]   # GV-29


def test_golden_admissibility_and_diagnostics_recompute():
    st = G["admissibility"].values
    s = 0.2 * math.sqrt(0.5)
    for L, v in st["raw_t_partial_mgf"].items():
        assert_close(O.raw_t_partial_mgf(4.0, s, L), v, rtol=1e-12, label=f"L {L}")
    assert_close(O.LaplaceZ().log_mgf(1.4), st["laplace_log_mgf_s1.4"], rtol=1e-15)
    dg = G["labels and diagnostics"].values
    law = O.TruncTZ(4.0)
    s1 = 0.4 * math.sqrt(2.0)
    assert_close(O.edge_share_mass(law, s), dg["edge_share_mass"]["s0.1414"], rtol=1e-11)
    assert_close(O.edge_share_mass(law, s1), dg["edge_share_mass"]["s0.5657"], rtol=1e-11)
    assert_close(O.edge_q_mass(law), dg["edge_q_mass"], rtol=1e-11)
    assert_close(O.log_mgf_excess(law, s), dg["log_mgf_excess"]["s0.1414"], rtol=1e-10)
    assert_close(O.log_mgf_excess(law, s1), dg["log_mgf_excess"]["s0.5657"], rtol=1e-12)


def test_golden_rvs_mc_row_is_consistent_documentation():
    mc = G["rvs MC"].values
    assert mc["quadrature"] == G["truncated-t prices, U9 table"].values["nu4_call_K110"]
    assert abs(mc["mean"] - mc["quadrature"]) <= bonferroni_z(1, 0.01) * mc["stderr"]


@pytest.mark.parametrize("value,printed", [
    (_v("Normal ≡ BS, mixture ≡ Merton", "normal_call_K110"), "2.460608286772217"),
    (_v("Normal ≡ BS, mixture ≡ Merton", "normal_put_K110"), "11.321673723840892"),
    (_v("Normal ≡ BS, mixture ≡ Merton", "mixture_call_K110"), "3.024690252559403"),
    (_v("Normal ≡ BS, mixture ≡ Merton", "mixture_put_K110"), "11.885755689628057"),
    (_v("Normal ≡ BS, mixture ≡ Merton", "sigma_total"), "0.229128784747792"),
    (_v("Normal ≡ BS, mixture ≡ Merton", "mixture_mu"), "-0.012998740916550"),
    (_v("G-TT", 4.0, "a_pre"), "9.848857801796104"),
    (_v("G-TT", 4.0, "kept_mass"), "0.9998459119106871"),
    (_v("G-TT", 4.0, "exkurt"), "5.4564843554"),
    (_v("G-TT", 3.0, "a_pre"), "9.298176702347952"),
    (_v("G-TT", 2.05, "rescale"), "2.962080926150072"),
    (_v("G-TT", 5.0, "a_pre"), "9.957824821068156"),
    (_v("G-LAWS", "std_t_eabs", 2.05), "0.216204284894547"),
    (_v("G-LAWS", "mixture_a", "kneg"), "0.523778645544351"),
    (_v("G-LAWS", "mixture_b", "exkurt"), "3.811634349030473"),
    (_v("G-LAWS", "skewnorm", "kneg"), "0.6090867017203809"),
    (_v("Laplace", "m0_calls", 60.0), "40.41078498194738"),
    (_v("Laplace", "s14_calls", 100.0), "93.739248269945989"),
    (_v("Laplace", "compact", "K40_put"), "1.879063308511007e-4"),
    (_v("Laplace", "greeks_K110", "vega"), "21.605897279839"),
    (_v("Laplace", "gv22", "share_integral_truncated"), "0.266760"),
    (_v("Laplace", "gv22", "call_over_F_exact"), "0.946621"),
    (_v("truncated-t prices, U9 table", "m0_calls", 4.0)[0], "21.0411982361628"),
    (_v("truncated-t prices, U9 table", "nu4_call_K110"), "2.234134477619285"),
    (_v("truncated-t prices, U9 table", "u9_calls", (3.0, 20.0))[2], "48.80444002"),
    (_v("smiles, D2", "laplace_atm_forward_iv"), "0.17822626119333593"),
    (_v("smiles, D2", "iv", "mixture_sigma_total")[0], "0.24310646"),
    (_v("smiles, D2", "d2_laplace_minus_bs", 100.0), "-0.620037"),
    (_v("smiles, D2", "laplace_asymmetry_0.1"), "8.557e-3"),
    (_v("admissibility", "raw_t_partial_mgf", 400.0), "8.408972e12"),
    (_v("labels and diagnostics", "edge_share_mass", "s0.5657"), "6.94e-3"),
    (_v("labels and diagnostics", "log_mgf_excess", "s0.1414"), "9.285e-5"),
])
def test_contract_printed_digits_are_documentation(value, printed):
    """S15: the contract's printed strings agree with the full-precision constants at their own printed
    precision (half a unit in the last printed digit, plus 1e-14 relative for the 15–17-digit strings, whose
    last digit is rounding noise of the reader's run)."""
    mant = printed.split("e")[0]
    exp10 = int(printed.split("e")[1]) if "e" in printed else 0
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    tol = 0.5 * 10.0 ** (exp10 - decimals) * (1 + 1e-9) + 1e-14 * abs(float(printed))
    assert_close(value, float(printed), atol=tol, label=printed)
