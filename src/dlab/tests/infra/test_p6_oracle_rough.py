"""Self-test of the Phase 6 rough-volatility oracle ``dlab.tests._p6_oracle.roughvol`` (sub-gate G0-rough).

The oracle is the golden source for B6 and B7, so it is validated here without reference to the code it will
judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source);
2. the contract §1.4 rows of this domain, each at its stated point and tolerance: ``betainc`` bucket masses vs
   per-bucket quadrature (H .14, Δ 1/5/20, k ≤ 5, rtol 1e-12); E10 spectral vs the corrected closed form
   (H .53, α .5, ν .3, Δ 0/1/5/20/100, atol 1e-9·Var); Table C.1 (δ 0, 1/24, 1/3 on Δ 1..100, atol 1e-6);
3. a second, independent method for every function family: K_q by quadrature; E15 from the fBM covariance;
   the samplers' exact covariance through their linear maps (basis-vector draws); fractions for the m(q, Δ)
   micro-fixture; an analytically continued E10 closed form for H < ½ and the Δ = 0 spectral integral; the
   large-lag asymptote; ``lfilter`` for the Euler loop; a dense quadratic form for the Toeplitz MSE and an
   fBM-covariance quadratic form for MSE_unit; the Mandelbrot-van Ness c(H); f(θ) by quadrature; χ² moments
   by ``scipy.stats``; Levinson vs a direct Toeplitz solve; explicit covariance algebra for E[V(t)];
4. light Monte Carlo checks of the oracle's own samplers (Bonferroni bands, independent seeds);
5. the golden index: every id of this domain is present with a provenance label, its ERRATA ids exist in
   specs/ERRATA.md, every deterministic constant is recomputed from the oracle (stored on numpy 2.5.5 /
   scipy 1.18.1; measured agreement on numpy 1.26.4 / scipy 1.11.4 ≤ 1.3e-14 relative, G17's ratio − 1
   values ≤ 3.3e-15 absolute), and the contract's printed digits agree at their own printed precision
   (they are documentation).

Measured runtimes (numpy 2.5.5): the whole file ≈ 4 s; the slowest test (G13 recompute with the L 8000
BLUP) ≈ 0.9 s.

Sources: Phase 6 interface contract §1.4, §7.2, §8.2, Appendix A, Appendix B; ERRATA RV-01 … RV-06,
RV-08 … RV-27.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys
import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, signal, stats

from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds, loglog_slope
from dlab.tests._p6_oracle import roughvol as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
NU = 0.3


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


def test_import_scanner_flags_dlab_relative_and_third_party_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import special\nfrom dlab.roughvol import fbm\n"
           "from . import econ\nimport dlab.tests._p6_oracle.garch\nfrom dlab.tests._p5_oracle import bs\n"
           "import pandas\n    \ndef f():\n    import dlab.econometrics\n")
    assert _bad_imports(src) == [".", "dlab.econometrics", "dlab.roughvol", "dlab.tests._p6_oracle.garch",
                                 "pandas"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    bad = _bad_imports(pathlib.Path(O.__file__).read_text(encoding="utf-8"))
    assert not bad, f"_p6_oracle/roughvol.py imports {bad}"


def test_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert not missing, missing


# --------------------------------------------------------------------------------------------- #
# 2. the contract §1.4 rows of this domain
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("delta", [1, 5, 20])
def test_row_betainc_bucket_masses_match_per_bucket_quadrature(delta):
    """§1.4: betainc bucket masses vs per-bucket quad, H .14, k ≤ 5, rtol 1e-12 (measured ≤ 4.5e-15)."""
    w = O.kernel_bucket_masses(0.14, delta, 6)
    assert_close(w, O.kernel_bucket_masses_quad(0.14, delta, range(6)), rtol=1e-12, label=f"buckets Δ {delta}")


def test_row_e10_spectral_equals_corrected_closed_form_h053():
    """§1.4: spectral split vs the corrected closed form (RV-02), H .53, α .5, ν .3, atol 1e-9·Var."""
    var = O.fou_variance(0.53, NU, 0.5)
    for lag in (0, 1, 5, 20, 100):
        assert_close(O.fou_autocov_spectral(lag, 0.53, NU, 0.5), O.fou_autocov_closed_form(lag, 0.53, NU, 0.5),
                     atol=1e-9 * var, label=f"E10 Δ {lag}")


def test_row_table_c1_on_the_1_100_grid():
    """§1.4: Table C.1 (RV-04) at the contract's printed 6 dp, atol 1e-6."""
    t = O.table_c1(H=0.14, alpha=0.3, windows=(0.0, 1.0 / 24.0, 1.0 / 3.0), deltas=tuple(range(1, 101)))
    for w, (a_hat, h_hat) in zip((0.0, 1.0 / 24.0, 1.0 / 3.0), ((0.300000, 0.140000), (0.262575, 0.161181),
                                                               (0.229623, 0.184228))):
        assert_close(t[w]["alpha_hat"], a_hat, atol=1e-6, label=f"alpha_hat δ {w}")
        assert_close(t[w]["H_hat"], h_hat, atol=1e-6, label=f"H_hat δ {w}")


# --------------------------------------------------------------------------------------------- #
# 3a. moments, fGn, samplers
# --------------------------------------------------------------------------------------------- #
def test_K_q_closed_form_matches_quadrature():
    for q in O.DEFAULT_Q_GRID:
        assert_close(O.K_q(q), O.K_q_quad(q), rtol=1e-12, label=f"K_q {q}")
    assert_close(O.K_q(2.0), 1.0, rtol=1e-15)
    assert_close(O.K_q(1.0), math.sqrt(2.0 / math.pi), rtol=1e-15)


@pytest.mark.parametrize("H", [0.02, 0.10, 0.14, 0.30, 0.53, 0.95])
def test_fgn_autocov_is_the_fbm_double_difference(H):
    gam = O.fgn_autocov(np.arange(11), H)
    # second difference of k^2H: compare on the cancelled scale (k+1)^2H; +-1 ulp per power gives up to 6 eps,
    # measured on AVX-512 0.7 eps (k 10, H .95) and 0.5 eps (k 3, H .53)
    tol = 8.0 * np.finfo(float).eps
    scale = np.arange(1.0, 12.0) ** (2 * H)
    via = np.array([O.fgn_autocov_via_fbm(k, H) for k in range(11)])
    assert_close(gam / scale, via / scale, atol=tol, label=f"E15 H {H}")
    assert_close(gam[1], O.fgn_rho1(H), atol=1e-15)
    h2H = (1.0 / 24.0) ** (2 * H)
    assert_close(O.fgn_autocov(3, H, h=1.0 / 24.0) / (h2H * scale[3]), gam[3] / scale[3], atol=tol, label="h^2H")


def test_fgn_at_h_half_is_white_noise():
    assert_close(O.fgn_autocov(np.arange(6), 0.5), [1, 0, 0, 0, 0, 0], atol=1e-15)


@pytest.mark.parametrize("n", [100, 4096, 84000])
def test_davies_harte_eigenvalues_positive_and_trace(n):
    for H in G["G03"].setup["H"]:
        lam = O.dh_eigenvalues(n, H)
        assert lam.min() > 0.0, (n, H)
        assert_close(lam.sum(), 2.0 * n, rtol=1e-12, label=f"trace n {n} H {H}")  # m·c_0, c_0 = γ(0) = 1


class _BasisRng:
    """Stand-in Generator whose ``standard_normal`` returns unit basis vectors, so each sampler output row
    is one column of the sampler's linear map and Σ rows ⊗ rows is its exact covariance."""

    def standard_normal(self, shape):
        if len(shape) == 3:                                   # Davies-Harte (n_paths, 2, m), n_paths = 2m
            n_paths, two, m = shape
            assert n_paths == two * m
            return np.eye(n_paths).reshape(n_paths, two, m)
        n_paths, n = shape                                    # Cholesky (n_paths, n), n_paths = n
        assert n_paths == n
        return np.eye(n)


@pytest.mark.parametrize("H,h", [(0.14, 1.0), (0.02, 1.0), (0.30, 1.0 / 24.0), (0.53, 1.0), (0.95, 0.5)])
def test_samplers_have_the_exact_fgn_covariance(H, h):
    n = 24
    target = O.fgn_toeplitz(n, H, h)
    dh = O.fgn_davies_harte(n, H, n_paths=4 * n, h=h, rng=_BasisRng())
    assert_close(dh.T @ dh, target, atol=1e-13, label=f"DH cov H {H}")
    ch = O.fgn_cholesky(n, H, n_paths=n, h=h, rng=_BasisRng())
    assert_close(ch.T @ ch, target, atol=1e-13, label=f"Cholesky cov H {H}")


def test_davies_harte_n1_is_n0_h2H():
    lin = O.fgn_davies_harte(1, 0.14, n_paths=4, h=0.25, rng=_BasisRng())
    assert_close(float(lin[:, 0] @ lin[:, 0]), 0.25 ** 0.28, rtol=1e-14)


def test_davies_harte_batch_split_is_bit_identical_and_streams_follow_rf3():
    a = O.fgn_davies_harte(500, 0.14, n_paths=4, rng=O.rf3_streams(7)[0])
    b = O.fgn_davies_harte(500, 0.14, n_paths=2, rng=O.rf3_streams(7)[0])
    assert_close(a[:2], b, atol=1e-15, rtol=0.0, label="first rows, 4 vs 2 paths")
    parent = np.random.default_rng(7)
    first = np.random.default_rng(7).spawn(3)[0].standard_normal(5)
    parent.spawn(3)
    assert_close(O.rf3_streams(7)[0].standard_normal(5), first, atol=1e-15)
    assert_close(parent.standard_normal(3), np.random.default_rng(7).standard_normal(3), atol=1e-15)


def test_samplers_refuse_bad_input():
    with pytest.raises(ValueError, match="n <= 2000"):
        O.fgn_cholesky(2001, 0.14, rng=np.random.default_rng(0))
    with pytest.raises(ValueError, match="seed"):
        O.rf3_streams(-1)
    with pytest.raises(ValueError, match="seed"):
        O.rf3_streams(True)


def test_davies_harte_sample_autocovariance_within_bonferroni_bands():
    """G04 analogue on the oracle's sampler: lags 0..3 over 400 paths × 2000 within z_B(4, .01)."""
    (rng,) = independent_seeds(1, base=6060)
    x = O.fgn_davies_harte(2000, 0.14, n_paths=400, rng=rng)
    per_path = np.array([[np.mean(p[: 2000 - k] * p[k:]) for k in range(4)] for p in x])
    est = per_path.mean(axis=0)
    se = per_path.std(axis=0, ddof=1) / math.sqrt(400)
    z = np.abs(est - O.fgn_autocov(np.arange(4), 0.14)) / se
    assert np.all(z <= bonferroni_z(4, 0.01)), z


def test_fbm_levels_prepend_zero():
    lv = O.fbm_levels(np.array([[1.0, 2.0, -1.0]]))
    assert_close(lv, [[0.0, 1.0, 3.0, 2.0]], atol=1e-15)


# --------------------------------------------------------------------------------------------- #
# 3b. scaling
# --------------------------------------------------------------------------------------------- #
def _m_fraction(x, q, D, offset):
    if offset:
        acc = Fraction(0)
        for j in range(D):
            sub = x[j::D]
            inc = [abs(b - a) ** q for a, b in zip(sub[:-1], sub[1:])]
            acc += Fraction(sum(inc), len(inc))
        return acc / D
    inc = [abs(x[t + D] - x[t]) ** q for t in range(len(x) - D)]
    return Fraction(sum(inc), len(inc))


def test_m_q_delta_micro_fixture_matches_exact_fractions():
    """G06 hand fixture: offset average and overlap shortcut against exact rational arithmetic."""
    x = [Fraction(int(v)) for v in G["G06"].setup["x"]]
    off = O.m_q_delta_offset(np.array(G["G06"].setup["x"]), (1.0, 2.0), (1, 2, 3))
    ovl = O.m_q_delta_overlap(np.array(G["G06"].setup["x"]), (1.0, 2.0), (1, 2, 3))
    for iq, q in enumerate((1, 2)):
        for jd, D in enumerate((1, 2, 3)):
            assert_close(off[iq, jd], float(_m_fraction(x, q, D, True)), rtol=1e-15, label=f"offset q {q} Δ {D}")
            assert_close(ovl[iq, jd], float(_m_fraction(x, q, D, False)), rtol=1e-15, label=f"overlap q {q} Δ {D}")
    assert abs(off[0, 2] - ovl[0, 2]) > 0.1          # Δ 3 does not divide T 8: the two estimators differ


def test_offset_equals_overlap_when_delta_divides_T_and_gap_is_bounded_otherwise():
    (rng,) = independent_seeds(1, base=6061)
    x = O.fbm_levels(NU * O.fgn_davies_harte(3599, 0.14, rng=rng))[0]          # T 3600
    divisors = (1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 15, 16, 18, 20, 24, 25, 30)
    off = O.m_q_delta_offset(x, O.DEFAULT_Q_GRID, divisors)
    assert_close(O.m_q_delta_overlap(x, O.DEFAULT_Q_GRID, divisors), off, rtol=1e-13, label="Δ | T")
    others = (7, 11, 13, 14, 17, 19, 21, 22, 23, 26, 27, 28, 29)
    gap = np.abs(O.m_q_delta_overlap(x, O.DEFAULT_Q_GRID, others) / O.m_q_delta_offset(x, O.DEFAULT_Q_GRID, others) - 1)
    assert np.all(gap <= 0.5 * np.array(others) / x.size), gap.max()


def test_ols_line_matches_lstsq_and_classical_covariance():
    (rng,) = independent_seeds(1, base=6062)
    x = rng.normal(size=40)
    y = 1.5 - 0.7 * x + rng.normal(size=40)
    fit = O.ols_line(x, y)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ beta
    cov = (e @ e) / 38 * np.linalg.inv(X.T @ X)
    assert_close([fit["intercept"], fit["slope"]], beta, rtol=1e-12)
    assert_close([fit["se_intercept"], fit["se_slope"]], np.sqrt(np.diag(cov)), rtol=1e-12)
    assert_close(fit["r2"], 1 - (e @ e) / np.sum((y - y.mean()) ** 2), rtol=1e-12)


def test_scaling_exact_power_law_gives_qH_and_log_Kq_nu_q():
    """Contract §7.2 'scaling exact input' (SCALING-EXACT): ζ_q = qH, b_q = log(K_q ν^q), R² = 1."""
    m = O.scaling_exact_m(0.14, NU)
    ld = np.log(np.asarray(O.DEFAULT_DELTAS, dtype=float))
    v = G["SCALING-EXACT"].values
    for i, q in enumerate(O.DEFAULT_Q_GRID):
        f = O.ols_line(ld, np.log(m[i]))
        assert_close(f["slope"], v["zeta"][i], rtol=1e-12, label=f"ζ q {q}")
        assert_close(f["intercept"], v["intercept_log_sigma"][i], rtol=1e-12, label=f"b q {q}")
        assert_close(f["r2"], 1.0, atol=1e-12)
        f2 = O.ols_line(ld, np.log(2.0**q * m[i]))                 # log RV = 2 log σ
        assert_close(f2["intercept"], v["intercept_log_rv"][i], rtol=1e-12)


def test_scaling_fit_on_log_rv_equals_log_sigma_after_the_half_factor():
    """RV-12: s = 2 log σ gives the same slopes and ν̂ = ½ exp(b_2/2); intercepts shift by q log 2."""
    (rng,) = independent_seeds(1, base=6063)
    x = O.fbm_levels(NU * O.fgn_davies_harte(3499, 0.14, rng=rng))[0] - 5.0
    a = O.scaling_fit(x, input_scale="log_sigma")
    b = O.scaling_fit(2.0 * x, input_scale="log_rv")
    assert_close(b["zeta"], a["zeta"], rtol=1e-12)
    assert_close(b["nu"], a["nu"], rtol=1e-12)
    assert_close(b["intercept_log_sigma"], a["intercept"], rtol=1e-12, atol=1e-13)
    assert_close(b["r2"], a["r2"], rtol=1e-12)
    assert_close(a["H"], a["zeta"][3] / 2, rtol=1e-15)
    assert abs(a["H"] - 0.14) <= 0.05                             # G05 per-seed bound (planted value)
    with pytest.raises(ValueError, match="RF14"):
        O.scaling_fit(x[:299])


def test_split_sample_H_wires_scaling_fit_on_array_split_blocks():
    (rng,) = independent_seeds(1, base=6064)
    x = O.fbm_levels(NU * O.fgn_davies_harte(7000, 0.14, rng=rng))[0]           # 7001 points
    out = O.split_sample_H(x, n_splits=2)
    assert out["block_bounds"] == ((0, 3501), (3501, 7001))
    for i, (lo, hi) in enumerate(out["block_bounds"]):
        f = O.scaling_fit(x[lo:hi])
        assert_close(out["H"][i], f["H"], rtol=1e-14)
        assert_close(out["nu"][i], f["nu"], rtol=1e-14)
        assert abs(out["H"][i] - 0.14) <= 0.05
    assert_close(out["H_full"], O.scaling_fit(x)["H"], rtol=1e-14)
    with pytest.raises(ValueError, match="n_splits"):
        O.split_sample_H(x[:500], n_splits=2)
    assert O.split_block_bounds(10, 3) == ((0, 4), (4, 7), (7, 10))


# --------------------------------------------------------------------------------------------- #
# 3c. fOU (E10, E8), Euler scheme, proxies
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("H,alpha", [(0.14, 0.5), (0.30, 0.2), (0.02, 0.5), (0.53, 0.5), (0.95, 0.3)])
def test_e10_variance_normalization_by_direct_quadrature(H, alpha):
    """Var = 2K∫_0^∞ x^{1−2H}/(α²+x²)dx with K = ν²Γ(2H+1)sin(πH)/(2π) (RV-02 Var formula); [1, ∞) is mapped
    by x = 1/v to ∫_0^1 v^{2H−1}/(1 + α²v²) dv (the x^{−1−2H} tail is too slow for QAGI at H .02)."""
    K = NU**2 * math.gamma(2 * H + 1) * math.sin(math.pi * H) / (2 * math.pi)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = integrate.quad(lambda x: 1.0 / (alpha**2 + x * x), 0.0, 1.0, weight="alg", wvar=(1 - 2 * H, 0.0),
                           epsabs=0.0, epsrel=1e-13)[0]
        b = integrate.quad(lambda v: 1.0 / (1.0 + alpha**2 * v * v), 0.0, 1.0, weight="alg", wvar=(2 * H - 1, 0.0),
                           epsabs=0.0, epsrel=1e-13)[0]
    assert_close(2 * K * (a + b), O.fou_variance(H, NU, alpha), rtol=1e-11)


@pytest.mark.parametrize("H,alpha,lags", [
    (0.14, 0.5, (1, 2, 5, 20, 100, 1000)), (0.14, 0.05, (1, 5, 100, 200)), (0.30, 0.2, (1, 5, 20, 100)),
    (0.02, 0.5, (1, 5, 20, 100)), (0.06, 1e-3, (1, 2, 30)), (0.45, 0.3, (1, 7, 50)), (0.70, 0.3, (1, 5, 20, 100)),
])
def test_e10_spectral_equals_the_continued_closed_form(H, alpha, lags):
    """An independent second method for every H (analytic continuation in s = 2H − 1)."""
    var = O.fou_variance(H, NU, alpha)
    for lag in lags:
        assert_close(O.fou_autocov_spectral(lag, H, NU, alpha), O.fou_autocov_continued(lag, H, NU, alpha),
                     atol=1e-11 * var, label=f"H {H} α {alpha} Δ {lag}")


def test_e10_h07_and_ou_limit():
    var = O.fou_variance(0.7, NU, 0.3)
    for lag in (0, 1, 5, 20, 100):
        assert_close(O.fou_autocov_spectral(lag, 0.7, NU, 0.3), O.fou_autocov_closed_form(lag, 0.7, NU, 0.3),
                     atol=1e-9 * var, label=f"H .7 Δ {lag}")
    for lag in (1, 5, 20):                                         # H = ½: OU ν² e^{−αΔ}/(2α)
        assert_close(O.fou_autocov_spectral(lag, 0.5, NU, 0.4), NU**2 * math.exp(-0.4 * lag) / 0.8,
                     atol=1e-11 * O.fou_variance(0.5, NU, 0.4), label=f"OU Δ {lag}")
        assert_close(O.fou_autocov_continued(lag, 0.5, NU, 0.4), NU**2 * math.exp(-0.4 * lag) / 0.8, rtol=1e-15)


def test_e10_printed_form_is_wrong_and_closed_forms_refuse_their_bad_domain():
    """RV-02: the printed u^{2−2H} form gives 0.051084 at Δ 0 instead of Var 0.0963427510."""
    assert_close(O.fou_autocov_printed_form(0, 0.53, NU, 0.5), 0.051084, atol=5e-7)
    assert abs(O.fou_autocov_printed_form(0, 0.53, NU, 0.5) - O.fou_variance(0.53, NU, 0.5)) > 0.04
    with pytest.raises(ValueError, match="RV-02"):
        O.fou_autocov_closed_form(5, 0.14, NU, 0.5)
    with pytest.raises(ValueError, match="too close"):
        O.fou_autocov_continued(5, 0.5 + 1e-7, NU, 0.5)


def test_e10_large_lag_asymptote_and_sign():
    """G17: two-term CKM asymptote within 1e-4 for αΔ ∈ [50, 2500]; negative for H < ½, positive for H > ½;
    G18: the split quadrature (and the continued form) give the small negative value at Δ 5000."""
    for H in (0.02, 0.14, 0.30, 0.53, 0.95):
        for ad in (50.0, 200.0, 1000.0, 2500.0):
            c = O.fou_autocov_spectral(ad / 0.5, H, NU, 0.5)
            assert_close(c, O.fou_autocov_asymptote(ad / 0.5, H, NU, 0.5), rtol=1e-4, label=f"H {H} αΔ {ad}")
            assert (c > 0) == (H > 0.5)
    for H, a in ((0.14, 0.5), (0.30, 0.2)):
        split = O.fou_autocov_spectral(5000, H, NU, a)
        assert_close(split, O.fou_autocov_continued(5000, H, NU, a), atol=1e-12 * O.fou_variance(H, NU, a))
        assert_close(split, O.fou_autocov_asymptote(5000, H, NU, a), rtol=1e-4)
        assert split < 0


def test_rv24_catalog_recipe_is_wrong_signed_with_a_warning():
    value, msgs = O.fou_autocov_catalog_recipe(5000, 0.14, NU, 0.5)
    assert msgs, "the unsplit recipe must raise an IntegrationWarning (RV-24)"
    assert value > 0 > O.fou_autocov_spectral(5000, 0.14, NU, 0.5)


def test_e10_integration_warning_returns_nan_with_a_diagnostic():
    with warnings.catch_warnings():
        warnings.simplefilter("error")                             # nothing may escape the oracle
        val, info = O.fou_autocov_spectral(1, 0.14, NU, 0.5, epsabs_rel=1e-16, return_info=True)
    assert math.isnan(val)
    assert info["integration_warning"]


def test_e8_limit_and_fig34_m2():
    for lag in (1, 5, 20):
        assert_close(O.e8_limit_ratio(lag, 0.14, NU, 1e-4), 1.0, atol=1e-5, label=f"E8 Δ {lag}")
    two_var = 2 * O.fou_variance(0.53, NU, 0.5)
    m2 = [O.fou_m2(lag, 0.53, NU, 0.5) for lag in (1, 2, 5, 10, 30, 100)]
    assert np.all(np.diff(m2) > 0) and m2[-1] < two_var and two_var - m2[-1] < 2e-3 * two_var


def test_euler_loop_matches_lfilter_and_alpha_zero_is_fbm():
    (rng,) = independent_seeds(1, base=6065)
    dW = O.fgn_davies_harte(3500, 0.14, n_paths=2, rng=rng)
    X = O.fou_euler_from_increments(dW, nu=NU, alpha=5e-4, m=-5.0, x0=-4.0, dt=1.0)
    a = 5e-4
    for p in range(2):
        y, _ = signal.lfilter([1.0], [1.0, -(1 - a)], NU * dW[p] + a * -5.0, zi=[(1 - a) * -4.0])
        assert_close(X[p, 1:], y, rtol=1e-10, label="loop vs lfilter")
    X0 = O.fou_euler_from_increments(dW, nu=NU, alpha=0.0, m=-5.0, x0=-5.0, dt=1.0)
    assert_close(X0 - X0[:, :1], NU * O.fbm_levels(dW), atol=1e-12, label="α = 0 is exact fBM")


def test_euler_variance_formulas():
    """Exact discrete-scheme variance (RV-22): FFT Toeplitz product vs a dense sum, the stationary limit,
    and the first-order decay of the stationary excess in αδt (0.742 / 0.787 / 0.820 × αδt at δt .1 / .01 /
    .001; the contract's "≈ 0.74·αδt" is the δt .1 value)."""
    H, a, dt, n = 0.3, 0.5, 0.05, 200
    b = (1 - a * dt) ** np.arange(n)
    dense = NU**2 * dt ** (2 * H) * b @ O.fgn_toeplitz(n, H) @ b
    assert_close(O.fou_euler_variance(n, H=H, nu=NU, alpha=a, dt=dt), dense, rtol=1e-12)
    assert_close(O.fou_euler_variance(4000, H=H, nu=NU, alpha=a, dt=dt),
                 O.fou_euler_stationary_variance(H=H, nu=NU, alpha=a, dt=dt), rtol=1e-10)
    excess = [O.fou_euler_stationary_variance(H=0.14, nu=NU, alpha=0.5, dt=d) / O.fou_variance(0.14, NU, 0.5) - 1
              for d in (1.0, 0.1, 0.01, 0.001)]
    assert np.all(np.diff(excess) < 0)
    assert 0.9 <= loglog_slope([0.1, 0.01, 0.001], excess[1:]) <= 1.1


def test_euler_ensemble_variance_matches_the_exact_discrete_variance():
    """G29 on the oracle's own scheme: 4000 paths, H .3, α .5, δt .05, t 40 (n 800), within z_B(1, .01)."""
    (rng,) = independent_seeds(1, base=6066)
    X = O.fou_euler_paths(40, H=0.3, nu=NU, alpha=0.5, m=0.0, x0=0.0, steps_per_day=20, n_paths=4000, rng=rng)
    v = float(np.var(X[:, -1], ddof=1))
    exact = O.fou_euler_variance(800, H=0.3, nu=NU, alpha=0.5, dt=0.05)
    assert abs(v - exact) <= bonferroni_z(1, 0.01) * exact * math.sqrt(2.0 / 3999)


def test_daily_proxy_kinds():
    X = np.log(np.arange(1.0, 14.0)).reshape(1, 13)                # X_0 then 2 days × 6 steps; σ² = e^{2X}
    v = np.exp(2 * X[0, 1:]).reshape(2, 6)
    assert_close(O.daily_proxy(X, 6, "point"), v[:, -1][None], rtol=1e-15)
    assert_close(O.daily_proxy(X, 6, "full"), v.mean(axis=1)[None], rtol=1e-15)
    assert_close(O.daily_proxy(X, 6, "last_k", k=2), v[:, -2:].mean(axis=1)[None], rtol=1e-15)
    with pytest.raises(ValueError, match="k must be"):
        O.daily_proxy(X, 6, "last_k")
    with pytest.raises(ValueError, match="columns"):
        O.daily_proxy(X[:, :-1], 6)


# --------------------------------------------------------------------------------------------- #
# 3d. Appendix C and RV noise
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("theta", [1e-6, 1e-4, 1e-3, 9e-3, 1e-2, 1.0 / 24.0, 0.1, 1.0 / 3.0, 0.5, 1.0, 2.0, 3.5])
def test_f_theta_matches_its_quadrature_definition(theta):
    assert_close(O.f_theta(theta, 0.14), O.f_theta_quad(theta, 0.14), rtol=1e-12, label=f"θ {theta}")


def test_f_theta_series_closed_form_and_limits():
    """RV-18: the closed form cancels at small θ (≈ −4.8e-9 at 1e-4); the series switches at 1e-2;
    f(1) = (2^{2H+2} − 4)/((2H+1)(2H+2)); f → 1 − 2θ^{2H}/((2H+1)(2H+2))."""
    assert_close(O.f_theta_series(9e-3, 0.14), O.f_theta_closed(9e-3, 0.14), rtol=1e-11)
    assert abs(O.f_theta_closed(1e-4, 0.14) - O.f_theta(1e-4, 0.14)) > 1e-9
    assert_close(O.f_theta(1.0, 0.14), (2**2.28 - 4) / (1.28 * 2.28), rtol=1e-14)
    assert_close(O.f_theta(0.0, 0.14), 1.0, rtol=1e-15)
    th = 1e-8
    assert_close(O.f_theta(th, 0.14), 1 - 2 * th**0.28 / (1.28 * 2.28), rtol=1e-14)
    assert_close(O.m_delta(np.array([1.0, 7.0]), window=0.0, H=0.14, alpha=0.3), 0.09 * np.array([1.0, 7.0]) ** 0.28,
                 rtol=1e-15)


def test_table_c1_window_zero_is_exact_and_bias_context_wires_it():
    t = O.table_c1(windows=(0.0,))
    assert_close(t[0.0]["H_hat"], 0.14, rtol=1e-12)
    assert_close(t[0.0]["alpha_hat"], 0.3, rtol=1e-12)
    bc = O.bias_context(window=1.0 / 3.0, deltas=range(1, 31), H=0.14, alpha=0.3)
    assert_close(bc["H_hat"], G["G21"].values["grid_1_30"][1.0 / 3.0][1], rtol=1e-12)
    assert_close(bc["alpha_ratio"], G["G21"].values["grid_1_30"][1.0 / 3.0][0] / 0.3, rtol=1e-12)


@pytest.mark.parametrize("M", [13, 78, 288])
def test_rv_noise_moments_match_chi_square_expectations(M):
    var_eps, mean_eps = O.rv_noise_moments(M)
    law = stats.chi2(M)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = law.expect(lambda x: np.log(x / M), epsabs=1e-13, epsrel=1e-12)
        m2 = law.expect(lambda x: np.log(x / M) ** 2, epsabs=1e-13, epsrel=1e-12)
    assert_close(mean_eps, m1, rtol=1e-8, label=f"E eps M {M}")
    assert_close(var_eps, m2 - m1**2, rtol=1e-7, label=f"Var eps M {M}")


# --------------------------------------------------------------------------------------------- #
# 3e. kernel, c(H), E12, MSEs
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("H", [0.10, 0.14, 0.30, 0.45])
def test_kernel_identity_and_mass_complement(H):
    assert_close(O.kernel_identity_quad(H), math.pi / math.cos(H * math.pi), rtol=1e-12)
    x = np.array([0.0, 0.3, 1.0, 50.0, 1e6])
    assert_close(O.kernel_W(x, H) + O.kernel_Wc(x, H), 1.0, rtol=1e-14)


def test_kernel_tails_rv15_and_bucket_precision():
    for R in (1e4, 1e6):
        asym = math.cos(0.14 * math.pi) / math.pi * R ** -0.64 / 0.64
        assert_close(O.kernel_Wc(R, 0.14), asym, rtol=1e-4)
    q = O.kernel_bucket_masses_quad(0.14, 1, [5000])[0]
    comp = O.kernel_bucket_masses(0.14, 1, 5001)[5000]
    naive = O.kernel_bucket_masses_naive(0.14, 1, 5001)[5000]
    assert abs(comp / q - 1) < 1e-11 and abs(comp / q - 1) < abs(naive / q - 1)
    assert_close(O.kernel_W(1.0, 0.0), 0.5, rtol=1e-14)            # H → 0: W(1) = ½


@pytest.mark.parametrize("delta", [1, 5, 20])
def test_kernel_weights_telescope_renormalize_and_short_history(delta):
    raw = O.kernel_bucket_masses(0.14, delta, 1000)
    assert_close(raw.sum(), O.kernel_W(1000 / delta, 0.14), rtol=1e-12)
    assert np.all(raw > 0) and np.all(np.diff(raw) < 0)
    kw = O.kernel_weights(0.14, delta)
    assert_close(kw["weights"].sum(), 1.0, atol=1e-14)
    assert kw["K_used"] == 1000 and not kw["short_history"]
    short = O.kernel_weights(0.14, delta, n_hist=137)
    assert short["K_used"] == 137 and short["short_history"]
    assert_close(short["weights"], raw[:137] / raw[:137].sum(), rtol=1e-14)
    assert_close(short["raw_mass"], raw[:137].sum(), rtol=1e-12)
    with pytest.raises(ValueError, match="H must lie"):
        O.kernel_weights(0.5, delta)


@pytest.mark.parametrize("H", [0.02, 0.05, 0.10, 0.14, 0.30, 0.45, 0.4999])
def test_c_H_matches_the_mandelbrot_van_ness_normalization(H):
    assert_close(O.c_H(H), O.c_H_mvn(H), rtol=1e-12)


def test_kernel_predictors_agree_with_an_independent_convolution():
    (rng,) = independent_seeds(1, base=6067)
    s = 2 * O.fbm_levels(NU * O.fgn_davies_harte(1499, 0.14, rng=rng))[0] - 9.0
    raw = O.kernel_bucket_masses(0.14, 5, 1000)
    full = np.convolve(s, raw)[: s.size]
    mass = np.cumsum(raw)[np.minimum(np.arange(s.size), 999)]
    path = O.kernel_predict_path(s, 0.14, 5)
    assert_close(path, full / mass, rtol=1e-12, atol=1e-12, label="per-origin loop vs convolution")
    assert_close(path[-1], O.kernel_predict_last(s, 0.14, 5), rtol=1e-14)
    const = np.full(300, math.log(1e-4))
    assert_close(O.kernel_predict_path(const, 0.14, 20), const, rtol=1e-14)


def test_e12_constant_history_kernel_route_equals_closed_form():
    """G12: a constant history is a fixed point, so the kernel route equals exp(s0 + 2cν²Δ^{2H})."""
    s0 = math.log(1e-4)
    for H in (0.14, 0.10):
        hist = np.full(1200, s0)
        for d in (1, 5, 20):
            assert_close(O.predict_variance_last(hist, H=H, nu=NU, delta=d),
                         O.e12_point_constant(s0, H=H, nu=NU, delta=d), rtol=1e-13, label=f"H {H} Δ {d}")
            assert_close(O.predict_total_variance_last(hist, H=H, nu=NU, horizon=d)[1][-1],
                         O.e12_total_constant(s0, H=H, nu=NU, horizon=d), rtol=1e-13)


def test_mse_toeplitz_fft_equals_dense_and_fbm_covariance_quadratic_form():
    w = O.kernel_weights(0.14, 5)["weights"]
    for vg in (O.variogram_point, O.variogram_daily_average):
        assert_close(O.mse_weights(w, 5, 0.14, vg), O.mse_weights_dense(w, 5, 0.14, vg), rtol=1e-12)
    # independent: e = Y_{t+Δ} − Σ_j w_j Y_{t−j} for fBM levels with the fBM covariance (K 60, Δ 3)
    K, D, H = 60, 3, 0.14
    w60 = O.kernel_weights(H, D, K)["weights"]
    times = np.arange(1.0, K + D + 1.0)                            # Y at t−K+1 .. t+Δ (t = K)
    a = np.zeros(times.size)
    a[-1] = 1.0
    a[K - 1::-1] -= w60                                            # Y_{t−j} sits at index K−1−j
    C = O.fbm_cov(times[:, None], times[None, :], H)
    assert_close(O.mse_unit(w60, D, H), a @ C @ a, rtol=1e-11)


def test_blup_beats_the_bucket_kernel_and_ratios_are_consistent():
    for d in (1, 5, 20):
        blup = O.mse_blup(d, 1000, 0.14)
        kern = O.mse_unit(O.kernel_weights(0.14, d)["weights"], d, 0.14)
        assert blup < kern
        assert O.mse_blup(d, 2000, 0.14) <= blup * (1 + 1e-12)
    pr = [O.point_correction_ratio(H=0.14, nu=NU, delta=d) for d in (1, 5, 20)]
    tv = [O.total_variance_bias(0.14, NU, d) for d in (1, 5, 20)]
    assert_close(tv[0], pr[0], rtol=1e-14)
    for d, t, p in zip((5, 20), tv[1:], pr[1:]):                   # between the point ratios at Δ 1 and Δ
        assert p < t < pr[0], d
    assert_close([O.total_variance_bias(0.14, NU, d, "discrete") for d in (1, 5, 20)], 1.0, rtol=1e-15)


def test_exact_total_variance_is_the_discrete_kernel_total_and_the_ratio_numerator():
    s0 = math.log(1e-4)
    hist = np.full(1000, s0)
    for d in (1, 5, 20):
        exact = O.exact_total_variance_constant(s0, H=0.14, nu=NU, horizon=d)
        assert_close(O.predict_total_variance_last(hist, H=0.14, nu=NU, horizon=d, correction="discrete")[1][-1],
                     exact, rtol=1e-13)
        assert_close(exact / O.e12_total_constant(s0, H=0.14, nu=NU, horizon=d), O.total_variance_bias(0.14, NU, d),
                     rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# 3f. long memory
# --------------------------------------------------------------------------------------------- #
def test_fracdiff_weight_forms_and_direct_filter():
    pi = O.fracdiff_weights(0.4, 101)
    assert_close(pi, O.fracdiff_weights_gamma(0.4, 101), rtol=1e-12)
    assert_close(pi.sum(), O.fracdiff_partial_sum(0.4, 100), rtol=1e-13)
    (rng,) = independent_seeds(1, base=6068)
    x = rng.normal(size=300).cumsum()
    assert_close(O.fracdiff_direct(x, 0.4, demean=False), np.convolve(x, O.fracdiff_weights(0.4, 300))[:300],
                 rtol=1e-11, atol=1e-11)
    assert_close(O.fracdiff_direct(x, 0.0, demean=False), x, rtol=1e-15)
    assert_close(O.fracdiff_direct(x, 1.0, demean=False), np.concatenate([[x[0]], np.diff(x)]), atol=1e-12)
    assert_close(O.fracdiff_direct(np.full(50, 3.0), 0.4), 0.0, atol=1e-15)


def test_fracdiff_whitens_a_demeaned_rfsv_path():
    """G26 / RV-25 on the oracle's own scheme (one seed): demeaned max |ACF| over lags 1..50 ≤ 0.2, level
    lag-1 ACF high."""
    (rng,) = independent_seeds(1, base=6069)
    x = O.fou_euler_paths(3500, H=0.14, nu=NU, alpha=5e-4, m=-5.0, rng=rng)[0, 1:]
    rho = O.acf_biased(O.fracdiff_direct(x, 0.4), 50)
    assert np.max(np.abs(rho[1:])) <= 0.2
    assert O.acf_biased(x, 1)[1] > 0.6


def test_acf_and_bartlett_se():
    (rng,) = independent_seeds(1, base=6070)
    x = rng.normal(size=200)
    z = x - x.mean()
    full = np.correlate(z, z, mode="full")[199:] / (z @ z)
    assert_close(O.acf_biased(x, 10), full[:11], rtol=1e-12, atol=1e-15)
    se = O.bartlett_se([0.5, 0.25, 0.125], 100)
    assert_close(se, [0.1, math.sqrt(1.5 / 100), math.sqrt(1.625 / 100)], rtol=1e-14)


def test_vt_curve_and_expected_iid_value():
    (rng,) = independent_seeds(1, base=6071)
    rv = rng.lognormal(size=500)
    brute = [np.var([rv[i: i + t].sum() for i in range(500 - t + 1)], ddof=1) for t in (1, 2, 7)]
    assert_close(O.vt_curve(rv, 7)[[0, 1, 6]], brute, rtol=1e-12)
    # E[V(t)] for iid unit variance = trace(M Σ_S)/(n − 1), Σ_S[i, k] = max(0, t − |i − k|), M = I − 11'/n
    N = 40
    ev = O.vt_expected_iid(N, 6)
    for t in range(1, 7):
        n = N - t + 1
        i = np.arange(n)
        S = np.maximum(0, t - np.abs(i[:, None] - i[None, :])).astype(float)
        M = np.eye(n) - np.full((n, n), 1.0 / n)
        assert_close(ev[t - 1], np.trace(M @ S) / (n - 1), rtol=1e-12, label=f"E V({t})")


def test_vt_slope_on_one_long_iid_path():
    """RV-26: one N = 1e5 iid path has |slope − 1| ≤ 0.05."""
    (rng,) = independent_seeds(1, base=6072)
    assert abs(O.vt_slope(rng.lognormal(-10.0, 1.0, 100_000)) - 1.0) <= 0.05


# --------------------------------------------------------------------------------------------- #
# 3g. Yule-Walker, AR, HAR
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("p", [1, 2, 3, 5, 10])
def test_levinson_equals_direct_solve_and_reflections_are_the_pacf(p):
    (rng,) = independent_seeds(1, base=6073 + p)
    y = signal.lfilter([1.0], [1.0, -0.6, 0.2], rng.normal(size=600))
    yw = O.yule_walker_solve(y, p)
    ld = O.levinson_durbin(yw["acov"], p)
    assert_close(ld["phi"], yw["phi"], rtol=1e-12, atol=1e-14)
    assert_close(ld["sigma2"], yw["sigma2"], rtol=1e-12)
    for k in range(1, p + 1):
        assert_close(ld["kappa"][k - 1], O.yule_walker_solve(y, k)["phi"][-1], rtol=1e-11, atol=1e-14)


def test_ar_theory_forecasts_and_error_variance():
    rho = O.ar_theoretical_acf([0.5, -0.3], 5)
    assert_close(rho[1:3], [0.5 / 1.3, 0.5 * 0.5 / 1.3 - 0.3], rtol=1e-14)
    assert_close(np.linalg.solve([[1, rho[1]], [rho[1], 1]], rho[1:3]), [0.5, -0.3], rtol=1e-13)
    assert_close(O.ar_psi_weights([0.7], 6), 0.7 ** np.arange(6), rtol=1e-15)
    assert_close(O.ar_forecast_error_variance([0.7], 2.0, 3), 2.0 * np.cumsum(0.49 ** np.arange(3)), rtol=1e-15)
    y = 3.0 + 0.5 ** np.arange(40)                                  # y_t − 3 = 0.5 (y_{t−1} − 3) exactly
    d = O.ar_direct_ols_forecast(y, 1, 2)
    assert_close(d["params"], [1.5 * 1.5, 0.25], rtol=1e-8, atol=1e-10)     # y_{t+2} = 3·0.75 + 0.25 y_t
    assert_close(d["forecast"], 3.0 + 0.5**41, rtol=1e-12)


def test_har_paper_divisors_only_rescale_the_coefficients():
    """RV-21: paper-literal (1/5, 1/20 over 6 / 21 terms) and the 6/21-term means forecast identically;
    the direct regression equals the normal equations."""
    (rng,) = independent_seeds(1, base=6080)
    y = signal.lfilter([1.0], [1.0, -0.9], rng.normal(size=700)) - 9.0
    for h in (1, 5, 20):
        a = O.har_direct(y, h, "paper")
        b = O.har_direct(y, h, "paper_means")
        assert_close(a["forecast"], b["forecast"], rtol=1e-12, label=f"h {h}")
        assert_close(a["params"][2], b["params"][2] * 5.0 / 6.0, rtol=1e-10)
        X, t = a["X"], a["target"]
        assert_close(a["params"], np.linalg.solve(X.T @ X, X.T @ t), rtol=1e-9)
    with pytest.raises(ValueError, match="fewer than 22"):
        O.har_regressors(y, 20, "corsi")


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
APPENDIX_A_IDS = ("G01", "G02", "G03", "G04", "G05", "G06", "G07", "G08", "G09", "G10", "G11", "G12", "G13",
                  "G14", "G14b", "G15", "G16", "G17", "G18", "G19", "G20", "G21", "G22", "G23", "G24", "G25",
                  "G26", "G27", "G28", "G29", "RV-23-SIM", "SCALING-EXACT")
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured")
MC_ONLY = {"G05", "G22", "G24", "RV-23-SIM"}


def test_every_appendix_a_id_is_indexed_with_a_label():
    assert set(G) == set(APPENDIX_A_IDS) == set(O.APPENDIX_A_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values, gid
        assert g.where.startswith("§"), gid
    assert set(O.RECOMPUTABLE) == set(APPENDIX_A_IDS) - MC_ONLY
    for gid in MC_ONLY:
        assert set(G[gid].values) == {"documentation"}, gid


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    known = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.MULTILINE))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {"RV-23", "RV-24", "RV-25", "RV-26", "RV-27"} <= known


def _leaves(obj, path=""):
    if hasattr(obj, "items"):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(obj, tuple):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


#: (rtol, atol) per golden; default rel 1e-11 (contract §1.4 cross-venv rule; measured ≤ 1.3e-14)
#: G03: smallest eigenvalues of ill-conditioned fGn covariances (84000 lags) depend on the LAPACK build: 1.5e-4
#: relative on Linux CI, so 1e-3 here and the printed 4 significant digits pinned below. G13: BLUP weights
#: from a solve, 2.5e-11 relative on Linux CI.
TOL = {"G03": (1e-3, 0.0), "G13": (1e-9, 1e-15), "G17": (0.0, 1e-11), "G18": (1e-9, 1e-20)}


@pytest.mark.parametrize("gid", sorted(O.RECOMPUTABLE))
def test_golden_constants_recompute_from_the_oracle(gid):
    stored = dict(_leaves({k: v for k, v in G[gid].values.items() if k != "documentation"}))
    new = dict(_leaves(O.recompute_golden(gid)))
    assert set(new) == set(stored), set(new) ^ set(stored)
    rtol, atol = TOL.get(gid, (1e-11, 1e-15))
    for k, v in stored.items():
        assert_close(new[k], v, rtol=rtol, atol=atol, label=f"{gid} {k}")


def _printed(value, printed):
    """Compare at half a unit of the printed string's last digit (mantissa decimals × 10^exponent)."""
    mant, _, exp = printed.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    scale = 10.0 ** int(exp) if exp else 1.0
    assert_close(value, float(printed), atol=0.5 * 10.0**-decimals * scale * (1 + 1e-9), label=printed)


V = {gid: G[gid].values for gid in G}


@pytest.mark.parametrize("value,printed", [
    *zip(V["G01"]["K_q"], ("0.822178958662", "0.797884560803", "0.860039987325", "1.000000000000",
                           "1.595769121606")),
    *zip(V["G02"]["gamma_H0.14"][1:], ("-0.3929025578", "-0.0341086950", "-0.0159403279", "-0.0095228624",
                                       "-0.0064285503")),
    *zip(V["G02"]["rho1"], ("-0.425650822501", "-0.392902557802", "-0.242141716745", "0.042465760841")),
    (V["G03"]["min_eig"][4096][0], "1.362e-5"), (V["G03"]["min_eig"][4096][3], "7.019e-4"),
    (V["G03"]["min_eig"][4096][4], "2.154e-2"), (V["G03"]["min_eig"][84000][0], "7.495e-7"),
    (V["G03"]["min_eig"][84000][3], "7.974e-5"),
    *zip(V["G08"]["identity_quad"], ("3.303265999194", "3.472036611889", "5.344796660578", "20.082484079080")),
    (V["G08"]["tail_r1"][0.14], "0.3386855499"), (V["G08"]["tail_r1"][0.10], "0.3840919345"),
    (V["G08"]["r95"][0.14], "30.369698"), (V["G08"]["r95"][0.10], "46.498710"),
    *zip(V["G08"]["tails_R_H0.14"], ("2.3526e-2", "1.2394e-3", "6.5048e-5")),
    *zip(V["G09"]["raw_masses_H0.14"][1], ("0.6613144501", "0.0933234174", "0.0467125117", "0.0290299012",
                                           "0.0201410559", "0.0149558043")),
    *zip(V["G09"]["raw_masses_H0.14"][5], ("0.4268852787", "0.0984686647", "0.0605337810", "0.0428531669",
                                           "0.0325735587", "0.0258878494")),
    *zip(V["G09"]["raw_masses_H0.14"][20], ("0.2686075081", "0.0718774426", "0.0488412155", "0.0375591124",
                                            "0.0306243211", "0.0258555477")),
    *zip(V["G10"]["H0.14_K1000"], ("0.9945916309", "0.9848737620", "0.9634797408")),
    *zip(V["G10"]["H0.10_K1000"], ("0.9920064000", "0.9790359764", "0.9521046302")),
    *zip(V["G10"]["H0.14_K500"], ("0.9915752649", "0.9764739996", "0.9435209082")),
    *zip(V["G11"]["c_H"], ("0.5698015305", "0.6396955625", "0.6947076307", "0.8888552730", "0.9999999671")),
    *zip(V["G12"]["H0.14"]["point"], ("1.133202135568e-4", "1.216818159229e-4", "1.335505251005e-4")),
    *zip(V["G12"]["H0.14"]["total"], ("1.133202135568e-4", "5.901832405822e-4", "2.523243692300e-3")),
    *zip(V["G12"]["H0.10"]["point"], ("1.122036346833e-4", "1.172184672988e-4", "1.233220735853e-4")),
    *zip(V["G12"]["H0.10"]["total"], ("1.122036346833e-4", "5.753956231572e-4", "2.390270936031e-3")),
    *zip(V["G13"]["left_K1000"], ("0.7911", "0.7267", "0.7070")), (V["G13"]["centered_K1000_D1"], "0.7639"),
    *zip(V["G13"]["blup_L8000"], ("0.7487", "0.7128", "0.7007")),
    *zip(V["G14"]["point_ratio"], ("1.017503", "1.009086", "1.005128")),
    *zip(V["G14b"]["paper_ratio"], ("1.017503", "1.012313", "1.007600")),
    (V["G15"]["H0.53_a0.5"]["var"], "0.0963427510"),
    *zip(V["G15"]["H0.53_a0.5"]["cov"][1:], ("0.06183205", "0.01062673", "0.00070407", "0.00015102")),
    *zip(V["G15"]["H0.70_a0.3"]["cov"], ("0.30159460", "0.26977025", "0.15131756", "0.04851510", "0.01768585")),
    *zip(V["G15"]["negatives"].values(), ("-0.00149098", "-0.00148693", "-0.00357571")),
    *zip(V["G15"]["var_cf_negative_cases"], ("0.04921415", "0.09377563", "0.10560793")),
    (V["G15"]["printed_H0.53_a0.5"][0], "0.051084"),
    *zip(V["G16"]["a0.001"], ("0.99999723", "0.99995893", "0.99959837")),
    *zip(V["G16"]["a0.0001"], ("0.99999994", "0.99999914", "0.99999111")),
    (V["G17"]["H0.14_a0.5_D200_over_rv13_printed"], "2.0009"),
    (V["G17"]["H0.14_a0.5_D200_over_one_term"], "1.00047"),
    (V["G18"]["split_H0.14_a0.5_D5000"], "-1.5759e-8"), (V["G18"]["split_H0.30_a0.2_D5000"], "-1.7898e-6"),
    *zip(V["G19"]["m2"], ("0.069021", "0.114251", "0.171432", "0.188522", "0.191741", "0.192383")),
    (V["G19"]["two_var"], "0.192686"),
    *zip(V["G20"]["f_H0.14"], ("0.985681906998", "0.948014146280", "0.811249094142", "0.718504767059",
                               "0.640177501816", "0.494261447590", "0.431209142236", "0.293578514796",
                               "0.130892983652")),
    *zip(V["G21"]["grid_1_100"][1.0], ("0.198145", "0.211924")),
    *zip(V["G21"]["grid_1_30"][1.0 / 24.0], ("0.258412", "0.168378")),
    *zip(V["G21"]["grid_1_30"][1.0 / 3.0], ("0.220730", "0.202074")),
    *zip(V["G21"]["grid_1_30"][1.0], ("0.182910", "0.248256")),
    *[(V["G23"][M][k], s) for M, k, s in ((78, "var_eps", "0.025973"), (288, "var_eps", "0.006969"),
                                          (13, "var_eps", "0.166285"), (78, "mean_eps", "-0.012875"),
                                          (288, "mean_eps", "-0.003476"), (13, "mean_eps", "-0.078891"),
                                          (78, "H_hat_1_30", "0.129035"), (288, "H_hat_1_30", "0.136869"),
                                          (13, "H_hat_1_30", "0.091143"), (78, "nu_hat_1_30", "0.319488"),
                                          (288, "nu_hat_1_30", "0.305334"), (13, "nu_hat_1_30", "0.410635"))],
    (V["G25"]["iid_expected_slope"][3500], "0.991755"),
    *zip(V["G26"]["pi_0_6"], ("1", "-0.4", "-0.12", "-0.064", "-0.0416", "-0.029952", "-0.0229632")),
    (V["G26"]["partial_sum_0_100"], "0.106298773939"),
    *zip(V["G27"]["se"], ("0.1000000000", "0.1224744871", "0.1274754878")),
    *zip(V["G28"]["acov_0_3"], ("1.61", "0.991", "0.072", "-0.707")),
    (V["G28"]["yw"]["p1"]["phi"][0], "0.61552795"),
    *zip(V["G28"]["yw"]["p2"]["phi"], ("0.94667082", "-0.53798185")), (V["G28"]["yw"]["p2"]["sigma2"], "0.710583914848"),
    *zip(V["G28"]["yw"]["p3"]["phi"], ("0.76343768", "-0.21555189", "-0.34059353")),
    *zip(V["G28"]["ar2_true_acf_rho1_rho2"], ("0.384615384615385", "-0.107692307692308")),
    *zip(V["G28"]["iterated_yw2"], ("2.95189957", "3.31505327", "3.14673558")),
    *zip(V["G28"]["har_y0_29_t29"]["paper"][1:], ("31.8", "19.95")),
    *zip(V["G28"]["har_y0_29_t29"]["paper_means"][1:], ("26.5", "19.0")),
    *zip(V["G28"]["har_y0_29_t29"]["corsi"][1:], ("27.0", "18.5")),
    (V["G29"]["euler_var_H0.3_a0.5_dt0.05_n800"], "0.061998"),
    *zip(V["G29"]["stationary_excess_H0.14_a0.5"], ("0.425", "0.0371", "0.0039")),
])
def test_contract_printed_digits_are_documentation(value, printed):
    """§1.4 / §13.4: the contract's printed strings agree with the full-precision constants at their own
    printed precision (half a unit in the last printed digit)."""
    _printed(value, printed)


def test_g17_ratio_band_and_g14b_values_from_the_architect():
    """G17 |ratio − 1| ≤ 1e-4 over αΔ ∈ [50, 2500]; G14b re-run (arch_rev2/tv_bias.py from the roughvol
    folder, both venvs) reproduces 1.017503 / 1.012313 / 1.007600."""
    for H, row in V["G17"]["ratio_minus_1_a0.5"].items():
        assert max(abs(r) for r in row) <= 1e-4, H
    _printed(V["G14b"]["paper_ratio"][1], "1.012313")
