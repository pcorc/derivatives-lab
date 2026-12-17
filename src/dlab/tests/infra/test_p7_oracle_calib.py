"""Self-test of the Phase 7 calibration oracle ``dlab.tests._p7_oracle.calib`` (sub-gate G0-calib; contract
§1.4).

The oracle is the golden source for B2 (the calibration harness) and B4 (the Heston and Merton fits), so it is
validated here without reference to the code it will judge:

1. independence: an AST scan proves it imports only numpy / scipy / the standard library (and nothing from
   ``dlab`` beyond the listed earlier test oracles); the scanner is first checked on a synthetic source;
2. the contract §1.4 rows of this domain: the hand LHS (one point per stratum per dimension, seed-0
   reproducible, equal to an in-test transcription of the CH4 algorithm text, atol 0 on the strata and
   1e-15 on the values); the own Merton series vs ``_p5_oracle.merton_series`` on the Set A strikes
   (rtol 1e-12); the vectorized Lewis Heston vs ``oracles.heston_lewis.heston_call_lewis`` at the HE-G2
   point K 70..130 (1e-11·S) and on the FT-G1 slices; the AST scan;
3. second routes for every other building block, written here: Black-76 parity and FD vega, the bisection IV
   against a scalar ``brentq`` (atol 1e-13), the Merton λ = 0 and parity identities, the CH2 residual spaces
   and penalty, the CH3 keyword set against ``least_squares``' signature, the CH5 Jacobian step rule, the
   SVD SEs against closed-form WLS normal equations (unit and non-uniform weights, and the √w_i error of an
   HC0 meat built on the unweighted error), the at-bound snap, the CH6 condition number against the
   correlation-matrix eigenvalues, the noise sandwich against noise²(AᵀA)⁻¹, the exactly-zero Merton
   columns at λ = 0, the FT3 starts, and reference fits (CH-G1 start 0 and FT-G2 noise-free recoveries;
   all five CH-G1 LHS starts under ``slow``);
4. the golden index: every Appendix A id of the domain present with a provenance label, ERRATA ids that are
   entry headings of specs/ERRATA.md, every deterministic constant recomputed from the oracle (closed-form
   and series values at rtol 1e-11, measured cross-venv spread ≤ 1.5e-13; finite-difference Merton
   quantities at rtol 1e-8, spread ≤ 1.1e-9; finite-difference Heston identifiability at rtol 1e-4,
   because the 1e-13 cross-venv spread of the Lewis Gauss-Legendre sums is amplified by the FD step and by
   the single-slice conditioning: measured 2.4e-5 on cond_n at τ .1, 1.6e-6 at τ 2, ≤ 1.6e-8 joint), the
   contract's printed digits at their printed precision only (documentation), and the MC rows as consistent
   documentation.

Measured runtimes (idle machine, numpy 2.5.5): every non-slow test ≤ 0.5 s (the CH-G1 one-start fit
0.2 s, the FT-G2 fit 0.34 s, the CH-G4 recomputation 0.25 s); the @slow five-start CH-G1 test 1.3 s. Under
the concurrent Phase 7 builder load the same tests ran 5–8× slower (CH-G1 one start 2.7 s on numpy 1.26.4).

Sources: Phase 7 interface contract §0.3 CH2–CH6, FT3, §1.4, §3.2, §5.2, Appendix A, Appendix B; ERRATA HP-30,
MS-04, MS-33, MS-34, MS-37.
"""
from __future__ import annotations

import ast
import inspect
import math
import pathlib
import re
import sys

import numpy as np
import pytest
from scipy.optimize import brentq, least_squares

from dlab.tests import _p5_oracle as P5
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as O
from dlab.tests.oracles.heston_lewis import heston_call_lewis as lewis_quad

ORACLE = pathlib.Path(O.__file__)
REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
S, R, Q = O.SPOT["S"], O.SPOT["r"], O.SPOT["q"]
#: stored (numpy 2.5.5 / scipy 1.18.1) vs recomputed on either venv: series / closed forms
XVENV = 1e-11
#: the same for finite-difference Merton quantities (FD steps amplify last-ulp differences)
XVENV_FD = 1e-7  # Linux CI: 1.05e-8 relative on FT-G5 (Windows numpy 1.26 vs 2.5: 1.1e-9)
#: finite-difference Heston identifiability (ill-conditioned single slices; measured spread 2.4e-5)
XVENV_HESTON_FD = 1e-4
#: FT-G5 single-expiry ITM design (cond_n 97): the price round-off (a few eps of S = 100) over 2h = 2e-6 is amplified
#: by (J'WJ)^-1, most under vega weights (tiny on the deep-ITM quotes) with price noise. Measured: AVX-512 CI 6.6e-7;
#: 1-ulp noise 5.5e-6 / 7.2e-7 / 2.8e-7 / 2.1e-7 in the order below (multi-expiry keys 3.9e-8, kept at XVENV_FD)
FTG5_RTOL = {("single", "iv_vega", "price"): 2e-5, ("single", "iv_vega", "iv"): 3e-6,
             ("single", "price_unit", "iv"): 1e-6, ("single", "price_unit", "price"): 1e-6}


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests.oracles.heston_lewis", "dlab.tests._p5_oracle", "dlab.tests._helpers"}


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
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name in ("__import__", "import_module", "exec", "eval"):
                out.append(f"line {node.lineno}: {name}")
    return out


def test_import_scanner_flags_dlab_relative_and_dynamic_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import optimize\nfrom dlab.calibration import x\n"
           "from . import heston\nimport dlab.vol.implied\nfrom dlab.tests._p5_oracle import bs\n"
           "import pandas\nimport importlib\nm = importlib.import_module('dlab')\nx = __import__('dlab')\n")
    assert _bad_imports(src) == [".", "dlab.calibration", "dlab.vol.implied", "pandas"]
    assert _dynamic_imports(src) == ["line 10: import_module", "line 11: __import__"]


def test_oracle_imports_only_numpy_scipy_stdlib_and_listed_oracles():
    """§1.4 row: the oracle never imports dlab beyond the listed modules (AST scan), exact."""
    source = ORACLE.read_text(encoding="utf-8")
    assert not _bad_imports(source), f"_p7_oracle/calib imports {_bad_imports(source)}"
    assert not _dynamic_imports(source), _dynamic_imports(source)
    assert "dlab" not in " ".join(_imports(source))          # this module needs no earlier oracle at all


# --------------------------------------------------------------------------------------------- #
# 2. the contract §1.4 rows of this domain
# --------------------------------------------------------------------------------------------- #
def _ch4_text(n, d, seed):
    """In-test transcription of the CH4 algorithm text."""
    rng = np.random.default_rng(seed)
    perm = [rng.permutation(n) for _ in range(d)]
    U = rng.random((n, d))
    u = np.empty((n, d))
    for i in range(n):
        for j in range(d):
            u[i, j] = (perm[j][i] + U[i, j]) / n
    return u


@pytest.mark.parametrize("n,d,seed", [(5, 4, 0), (5, 5, 0), (7, 3, 0), (40, 6, 12345), (1, 3, 7)])
def test_hand_lhs_strata_reproducibility_and_ch4_text(n, d, seed):
    """§1.4 row: one point per stratum per dimension; seed reproducible; equal to the CH4 text."""
    u, perms = O.lhs_unit(n, d, seed)
    assert u.shape == (n, d)
    strata = np.floor(u * n).astype(int)
    assert np.array_equal(strata, perms)
    for j in range(d):
        assert sorted(strata[:, j].tolist()) == list(range(n))
    u2, _ = O.lhs_unit(n, d, seed)
    assert np.array_equal(u, u2)                                      # bit-identical replay
    assert_close(u, _ch4_text(n, d, seed), atol=1e-15)


def test_hand_lhs_equals_the_readers_permuted_form():
    """``critic/lhs_equiv.py``: Generator.permuted on a tiled (d, n) array is the same stream."""
    for n, d in ((5, 4), (5, 5), (7, 3)):
        g = np.random.default_rng(0)
        reader = (g.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + g.random((n, d))) / n
        assert_close(O.lhs_unit(n, d, 0)[0], reader, atol=1e-15)


def test_hand_lhs_accepts_a_generator_and_scales_to_bounds():
    u_seed, _ = O.lhs_unit(6, 3, 11)
    u_gen, _ = O.lhs_unit(6, 3, np.random.default_rng(11))
    assert_close(u_gen, u_seed, atol=1e-15)
    x = O.lhs_points(6, O.MERTON_LB[:3], O.MERTON_UB[:3], 11)
    assert_close(x, O.MERTON_LB[:3] + u_seed * (O.MERTON_UB[:3] - O.MERTON_LB[:3]), atol=1e-15)


def test_hand_lhs_log_scale_is_log_uniform_and_needs_positive_lb():
    lb, ub = np.array([1e-4, -1.0, 0.01]), np.array([1.0, 1.0, 20.0])
    ls = np.array([True, False, True])
    u, _ = O.lhs_unit(8, 3, 3)
    x = O.lhs_points(8, lb, ub, 3, log_scale=ls)
    assert_close(np.log(x[:, 0]), np.log(lb[0]) + u[:, 0] * (np.log(ub[0]) - np.log(lb[0])), atol=1e-14)
    assert_close(x[:, 1], lb[1] + u[:, 1] * (ub[1] - lb[1]), atol=1e-15)
    strata = np.floor((np.log(x[:, 2]) - np.log(lb[2])) / (np.log(ub[2]) - np.log(lb[2])) * 8).astype(int)
    assert sorted(strata.tolist()) == list(range(8))
    with pytest.raises(ValueError):
        O.lhs_points(4, np.array([0.0]), np.array([1.0]), 0, log_scale=[True])


@pytest.mark.parametrize("params", [O.MERTON_SET_A, O.MERTON_CHG1, O.MERTON_SET_B])
@pytest.mark.parametrize("T", [0.25, 0.5, 1.0])
def test_merton_series_matches_p5_oracle_on_set_a_strikes(params, T):
    """§1.4 row: own Merton series vs ``_p5_oracle.merton_series`` on the Set A strikes, rtol 1e-12."""
    F = S * math.exp((R - Q) * T)
    K = F * np.asarray(O.SET_A_KF)
    sig, lam, mu, de = params
    for right in ("call", "put"):
        own = O.merton_price(S, K, T, R, Q, *params, call=(right == "call"))
        ref = P5.merton_series(S, K, T, R, sig, Q, lam, mu, de, right)
        assert_close(own, ref, rtol=1e-12, label=f"{params} T {T} {right}")


def test_vectorized_lewis_heston_matches_repo_oracle_at_he_g2_point():
    """§1.4 row: K 70..130 at S 100, T .75, r .04, q .015, κ 2, θ .04, ξ .5, ρ −.7, v0 .03; 1e-11·S."""
    K = np.arange(70.0, 131.0, 5.0)
    p = (2.0, 0.04, 0.5, -0.7, 0.03)
    own = O.heston_call_lewis(100.0, K, 0.75, 0.04, 0.015, *p)
    ref = np.array([float(np.ravel(lewis_quad(100.0, k, 0.75, 0.04, 0.015, *p))[0]) for k in K])
    assert_close(own, ref, atol=1e-11 * 100.0)


@pytest.mark.parametrize("tau", [0.1, 2.0])
def test_vectorized_lewis_heston_matches_repo_oracle_on_ft_g1_slices(tau):
    d = O.design_heston((tau,))
    own = O.heston_call_lewis(S, d.K, tau, R, Q, *O.HESTON_TRUTH)
    ref = np.array([float(np.ravel(lewis_quad(S, k, tau, R, Q, *O.HESTON_TRUTH))[0]) for k in d.K])
    assert_close(own, ref, atol=1e-11 * S)


# --------------------------------------------------------------------------------------------- #
# 3. building blocks
# --------------------------------------------------------------------------------------------- #
def test_black_parity_and_vega_by_central_difference():
    rng = np.random.default_rng(5)
    F, K = 100.0 * np.exp(rng.normal(0, 0.1, 50)), 100.0 * np.exp(rng.normal(0, 0.2, 50))
    T, sig, DF = rng.uniform(0.05, 3, 50), rng.uniform(0.05, 0.8, 50), np.exp(-rng.uniform(0, 0.1, 50))
    c, p = O.black(F, K, T, sig, DF, True), O.black(F, K, T, sig, DF, False)
    assert_close(c - p, DF * (F - K), atol=1e-12 * 100.0)
    h = 1e-6
    fd = (O.black(F, K, T, sig + h, DF, True) - O.black(F, K, T, sig - h, DF, True)) / (2 * h)
    assert_close(O.black_vega(F, K, T, sig, DF), fd, rtol=1e-7, atol=1e-9)


def test_bisection_iv_matches_scalar_brentq_on_random_cells():
    rng = np.random.default_rng(11)
    n = 200
    F, K = 100.0 * np.exp(rng.normal(0, 0.05, n)), 100.0 * np.exp(rng.uniform(-0.4, 0.3, n))
    T, sig, DF = rng.uniform(0.05, 2.0, n), rng.uniform(0.08, 0.9, n), np.exp(-rng.uniform(0, 0.08, n))
    call = K >= F
    px = O.black(F, K, T, sig, DF, call)
    iv = O.iv_bisect(px, F, K, T, DF, call)
    ref = np.array([brentq(lambda s: float(O.black(F[i], K[i], T[i], s, DF[i], call[i])) - px[i], 1e-6, 5.0,
                           xtol=1e-16, rtol=4 * np.finfo(float).eps, maxiter=500) for i in range(n)])
    assert_close(iv, ref, atol=1e-13)
    assert_close(iv, sig, atol=1e-10)


def test_bisection_iv_is_nan_outside_the_band():
    F, K, T, DF = 100.0, 90.0, 0.5, 0.99
    lower, upper = DF * (F - K), DF * F
    out = O.iv_bisect(np.array([lower, lower - 1e-9, upper, upper + 1.0, np.nan]), F, K, T, DF, True)
    assert np.all(np.isnan(out))


def test_merton_identities_lambda_zero_and_parity():
    T = 0.5
    F, DF = S * math.exp((R - Q) * T), math.exp(-R * T)
    K = F * np.asarray(O.SET_A_KF)
    assert_close(O.merton_price(S, K, T, R, Q, 0.2, 0.0, -0.1, 0.15, call=True),
                 O.black(F, K, T, 0.2, DF, True), rtol=1e-14)
    c = O.merton_price(S, K, T, R, Q, *O.MERTON_SET_A, call=True)
    p = O.merton_price(S, K, T, R, Q, *O.MERTON_SET_A, call=False)
    assert_close(c - p, DF * (F - K), atol=1e-12 * S)


def test_heston_price_parity_and_quotes_iv_consistency():
    d = O.design_heston((0.5,))
    c = O.heston_price(S, d.K, 0.5, R, Q, O.HESTON_TRUTH, True)
    p = O.heston_price(S, d.K, 0.5, R, Q, O.HESTON_TRUTH, False)
    assert_close(c - p, d.DF * (d.F - d.K), atol=1e-12 * S)
    iv_c = O.iv_bisect(c, d.F, d.K, d.tau, d.DF, True)
    iv_p = O.iv_bisect(p, d.F, d.K, d.tau, d.DF, False)
    assert_close(iv_c, iv_p, atol=1e-10)
    q = O.heston_quotes(O.HESTON_TRUTH, d)
    assert np.array_equal(q.design.call, d.K >= d.F)
    assert_close(q.iv, np.where(d.call, iv_c, iv_p), atol=1e-10)


def _atm(k):
    """The K = F nodes: K uses math.exp and F np.exp, which may differ by one ulp, so k = ln(K/F) is 0 or ~1e-16."""
    return np.isclose(k, 0.0, rtol=0.0, atol=1e-15)


def test_designs_have_the_stated_shapes_and_otm_rights():
    d = O.design_merton_chg1()
    assert d.n == 39 and d.taus.tolist() == [0.25, 0.5, 1.0]
    assert_close(d.k[:13], np.linspace(-0.3, 0.2, 13), atol=1e-15)
    assert np.array_equal(d.call, d.K >= d.F)
    a = O.design_set_a()
    assert a.n == 27 and int(np.sum(_atm(a.k))) == 3 and np.array_equal(a.call, a.K >= a.F)
    h = O.design_heston()
    assert h.n == 55
    assert_close(h.k[h.tau == 2.0], np.linspace(-2.5, 1.5, 11) * 0.2 * math.sqrt(2.0), atol=1e-15)
    assert O.design_ftg2().n == 40
    b = O.design_bug15_single()
    assert b.K.tolist() == [60.0 + 5 * i for i in range(10)] and np.all(b.call)
    assert O.design_bug15_single(np.arange(50.0, 106.0, 5.0)).n == 12
    assert O.design_flat().n == 15


def test_residual_spaces_and_finite_penalty():
    target = np.array([0.2, 0.21, 0.22])
    w = np.array([0.2, 0.3, 0.5])
    cnt = {}
    r = O.residual_function(lambda x: np.array([0.2, np.nan, 0.25]) + x[0], target, w, "iv", counter=cnt)
    out = r(np.array([0.0]))
    assert_close(out, [0.0, math.sqrt(0.3) * O.PENALTY_IV, math.sqrt(0.5) * 0.03], atol=1e-15)
    assert cnt == {"evals": 1, "penalized": 1}
    rp = O.residual_function(lambda x: np.array([1.0, 2.0, 3.0]) * x[0], [1.0, 1.0, 1.0], w, "price")
    assert_close(rp(np.array([2.0])), np.sqrt(w) * [1.0, 3.0, 5.0], atol=1e-15)
    rv = O.residual_function(lambda x: np.array([1.0, 2.0, 3.0]) * x[0], [1.0, 1.0, 1.0], w,
                             "vega_scaled_price", vega=[2.0, 4.0, 5.0])
    assert_close(rv(np.array([2.0])), np.sqrt(w) * [0.5, 0.75, 1.0], atol=1e-15)
    with pytest.raises(ValueError):
        O.residual_function(lambda x: x, target, w, "soft_l1")


def test_ch3_keywords_are_every_explicit_least_squares_option():
    kw = O.lsq_keywords(4)
    assert kw == {"jac": "2-point", "method": "trf", "x_scale": "jac", "loss": "linear", "f_scale": 1.0,
                  "ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12, "max_nfev": 1000, "diff_step": None, "verbose": 0}
    assert set(kw) <= set(inspect.signature(least_squares).parameters)
    lb, ub = np.array([0.0, -1.0]), np.array([1.0, 1.0])
    assert_close(O.nudge_inside([0.0, 1.0], lb, ub), [1e-10, 1.0 - 2e-10], atol=1e-24)


def test_ch5_jacobian_step_rule_central_and_one_sided():
    lb, ub = np.array([0.0, -1.0, 0.0]), np.array([1.0, 1.0, 1.0])

    def r(x):
        return np.array([x[0] ** 2, x[1] ** 2, x[2] ** 2, x[0] * x[1]])
    x = np.array([0.5, 0.3, 1.0])                         # x[2] on its upper bound -> backward difference
    J = O.jacobian_ch5(r, x, lb, ub)
    h0 = 1e-5 * max(0.5, 1e-3)
    h2 = 1e-5 * max(1.0, 1e-3)
    assert_close(J[0, 0], 1.0, rtol=1e-9)                  # central: exact for a quadratic up to rounding
    assert_close(J[1, 1], 0.6, rtol=1e-9)
    xm = 1.0 - h2
    assert_close(J[2, 2], (1.0 - xm**2) / (1.0 - xm), rtol=1e-9)   # one-sided: 2x - h
    assert_close(J[3, 0], 0.3, rtol=1e-9)
    x2 = np.array([0.0, 0.3, 0.5])                        # x[0] at its lower bound -> forward difference
    J2 = O.jacobian_ch5(r, x2, lb, ub)
    hl = 1e-5 * 1e-3
    assert_close(J2[0, 0], hl, rtol=1e-6)
    assert h0 > 0


def _linear_toy(n=30, seed=3):
    rng = np.random.default_rng(seed)
    k = np.linspace(-0.3, 0.2, n)
    y = 0.2 - 0.15 * k + 0.002 * rng.standard_normal(n) * (1.0 + 3.0 * np.abs(k))
    X = np.column_stack([np.ones(n), k])
    return X, y, k


@pytest.mark.parametrize("weights", ["unit", "vega"])
def test_svd_ses_equal_closed_form_wls(weights):
    """CH5 rows' oracle formulas: SVD route (J = √w X, r = √w e) vs the normal equations, rtol 1e-10;
    the HC0 meat on the unweighted error differs by √w_i under non-uniform weights."""
    X, y, k = _linear_toy()
    n = y.size
    w = np.full(n, 1.0 / n) if weights == "unit" else np.exp(-8 * k * k) / np.exp(-8 * k * k).sum()
    ref = O.wls_linear(X, y, w)
    J = np.sqrt(w)[:, None] * X
    r = np.sqrt(w) * ref["resid"]
    se = O.se_from_jacobian(J, r)
    assert_close(se["classical"], ref["se_classical"], rtol=1e-10)
    assert_close(se["hc1"], ref["se_hc1"], rtol=1e-10)
    assert_close(se["hc0"], ref["se_hc0"], rtol=1e-10)
    wrong = O.se_from_jacobian(J, ref["resid"])["hc1"]
    if weights == "vega":
        assert np.all(np.abs(wrong / ref["se_hc1"] - 1.0) > 1e-3)
    # weight scale changes neither the classical nor the sandwich SE
    ref2 = O.wls_linear(X, y, 7.0 * w)
    assert_close(ref2["se_classical"], ref["se_classical"], rtol=1e-12)
    assert_close(ref2["se_hc1"], ref["se_hc1"], rtol=1e-12)


def test_unit_weight_wls_is_ols_and_white_hc1():
    X, y, _ = _linear_toy(seed=9)
    n, p = X.shape
    ref = O.wls_linear(X, y, np.ones(n))
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ beta
    inv = np.linalg.inv(X.T @ X)
    assert_close(ref["beta"], beta, rtol=1e-12)
    assert_close(ref["se_classical"], np.sqrt(np.diag(e @ e / (n - p) * inv)), rtol=1e-12)
    white = inv @ (X.T * e**2) @ X @ inv * n / (n - p)
    assert_close(ref["se_hc1"], np.sqrt(np.diag(white)), rtol=1e-12)


def test_rank_deficient_jacobian_gives_nan_ses():
    J = np.column_stack([np.ones(10), 2.0 * np.ones(10)])
    out = O.se_from_jacobian(J, np.linspace(-1, 1, 10))
    assert out["rank_deficient"] and np.all(np.isnan(out["classical"])) and np.all(np.isnan(out["hc1"]))


def test_at_bound_snap_and_se_of_the_free_parameter():
    """CH5 at-bound snap: IV = a + b·k on data with b = 0.3, bounds b ∈ [−1, 0.1]: b̂ = 0.1 exactly after
    the snap, SE(b) NaN, SE(a) from the one-column Jacobian at the snapped point (closed form)."""
    k = np.linspace(-0.3, 0.2, 21)
    rng = np.random.default_rng(1)
    y = 0.2 + 0.3 * k + 0.001 * rng.standard_normal(k.size)
    w = np.full(k.size, 1.0 / k.size)
    lb, ub = np.array([0.0, -1.0]), np.array([1.0, 0.1])
    rf = O.residual_function(lambda x: x[0] + x[1] * k, y, w, "iv")
    fit = O.fit_reference(rf, [0.25, 0.0], lb, ub)
    rep = O.se_report(rf, fit["x"], lb, ub, fit["active_mask"])
    assert rep["x"][1] == 0.1 and rep["at_bound"].tolist() == [False, True]
    assert np.isnan(rep["classical"][1]) and np.isnan(rep["hc1"][1])
    r = np.sqrt(w) * (rep["x"][0] + 0.1 * k - y)
    a_hat = float(np.mean(y - 0.1 * k))
    assert_close(rep["x"][0], a_hat, rtol=1e-8)
    jj = float(np.sum(w))
    assert_close(rep["classical"][0], math.sqrt(float(r @ r) / (k.size - 1) / jj), rtol=1e-6)
    assert_close(rep["hc1"][0], math.sqrt(float(np.sum(w * r * r)) / jj**2 * k.size / (k.size - 1)),
                 rtol=1e-6)


def test_cond_n_against_correlation_matrix_eigenvalues_and_scaling():
    rng = np.random.default_rng(4)
    J = rng.standard_normal((25, 4)) @ np.diag([1.0, 1e-3, 30.0, 1.0])
    J[:, 3] = J[:, 0] + 0.01 * J[:, 3]
    A = J.T @ J
    d = np.sqrt(np.diag(A))
    e = np.linalg.eigvalsh(A / np.outer(d, d))
    assert_close(O.cond_n(J), math.sqrt(e[-1] / e[0]), rtol=1e-8)
    assert_close(O.cond_n(J * np.array([5.0, 1e4, 0.1, 2.0])), O.cond_n(J), rtol=1e-10)
    Jz = np.column_stack([J, np.zeros(25)])
    assert O.zero_columns(Jz).tolist() == [False] * 4 + [True]
    assert_close(O.cond_n(Jz), O.cond_n(J), rtol=1e-12)
    v = O.weakest_direction(J)
    Jn = J / np.linalg.norm(J, axis=0)
    s = np.linalg.svd(Jn, compute_uv=False)
    assert_close(np.linalg.norm(v), 1.0, rtol=1e-12)
    assert_close(np.linalg.norm(Jn @ v), s[-1], rtol=1e-8)
    assert v[np.argmax(np.abs(v))] > 0


def test_noise_sandwich_reduces_to_inverse_normal_matrix_and_is_weight_scale_free():
    rng = np.random.default_rng(8)
    A = rng.standard_normal((30, 3))
    w = rng.uniform(0.5, 2.0, 30)
    assert_close(O.sandwich_cov(A, np.ones(30), 0.002**2), 0.002**2 * np.linalg.inv(A.T @ A), rtol=1e-12)
    assert_close(O.sandwich_cov(A, 3.0 * w, 1e-6), O.sandwich_cov(A, w, 1e-6), rtol=1e-12)
    cov = O.sandwich_cov(A, w, rng.uniform(1e-6, 4e-6, 30))
    c = O.corr_from_cov(cov)
    assert_close(np.diag(c), 1.0, rtol=1e-14)


def test_merton_lambda_zero_makes_jump_columns_exactly_zero():
    """FT2 / CH5 zero columns: with λ = 0 the μ_J and δ columns of the IV Jacobian vanish exactly."""
    d = O.design_flat()
    f = O.merton_iv_function(d)
    J = O.jacobian_fd(lambda z: f(np.array([z[0], 0.0, z[1], z[2]])), np.array([0.2, -0.1, 0.15]))
    assert np.all(J[:, 1] == 0.0) and np.all(J[:, 2] == 0.0) and np.all(np.abs(J[:, 0]) > 0)
    assert O.zero_columns(J).tolist() == [False, True, True]


def test_ft3_variance_matched_start_formula_and_floor():
    out = O.merton_variance_matched_start(0.2)
    assert not out["fallback"]
    assert_close(out["sigma"], math.sqrt(0.04 - 0.5 * (0.0025 + 0.0225)), rtol=1e-15)
    fl = O.merton_variance_matched_start(0.1)
    assert fl["fallback"] and fl["sigma"] == 0.05
    assert O.merton_variance_matched_start(0.015)["sigma"] == 0.01
    edge = math.sqrt(0.5 * (0.0025 + 0.0225))
    assert O.merton_variance_matched_start(edge)["fallback"]


def test_atm_iv_linear_and_heston_seed_formula():
    assert O.atm_iv_linear([-0.1, 0.0, 0.1], [0.3, 0.2, 0.25]) == 0.2
    assert_close(O.atm_iv_linear([0.1, -0.2, 0.3], [0.2, 0.32, 0.25]), 0.32 + (0.2 - 0.32) * 0.2 / 0.3,
                 rtol=1e-15)
    with pytest.raises(ValueError):
        O.atm_iv_linear([0.1, 0.2], [0.2, 0.2])
    q = O.heston_quotes(O.HESTON_TRUTH, O.design_heston())
    d = q.design
    seed = O.heston_seed_v0_theta(q)
    for name, t in (("v0", 0.1), ("theta", 2.0)):
        sel = d.tau == t
        kk, iv = d.k[sel], q.iv[sel]
        j = int(np.searchsorted(kk, 0.0))
        atm = iv[j - 1] + (iv[j] - iv[j - 1]) * (-kk[j - 1]) / (kk[j] - kk[j - 1])
        assert_close(seed[name], atm**2, rtol=1e-12)


def test_noise_generators_reproduce_the_probe_draw_order():
    assert_close(O.iid_iv_noise(10000, 39, 0.002), 0.002 * np.random.default_rng(10000).standard_normal(39),
                 atol=1e-18)
    qd = O.bug15_seeded_quotes(20000)
    g = np.random.default_rng(20000)
    p1 = O.merton_quotes(O.MERTON_CHG1, qd["single"]).price
    pm = O.merton_quotes(O.MERTON_CHG1, qd["multi"]).price
    u1, um = g.uniform(-1, 1, 12), g.uniform(-1, 1, 39)
    assert_close(qd["price_single"], p1 + u1 * 0.5 * np.maximum(0.05, 0.02 * p1), atol=1e-14)
    assert_close(qd["price_multi"], pm + um * 0.5 * np.maximum(0.05, 0.02 * pm), atol=1e-14)
    assert qd["single"].n == 12 and np.all(qd["single"].call)


def test_reference_fit_ch_g1_first_lhs_start_recovers_the_truth():
    """CH-G1, one start (index 0, the cheapest: 16 residual evaluations; all five starts run under ``slow``):
    the oracle fit recovers the truth, rtol 1e-6."""
    d = O.design_merton_chg1()
    q = O.merton_quotes(O.MERTON_CHG1, d)
    rf = O.residual_function(O.merton_iv_function(d), q.iv, O.vega_weights(q), "iv")
    x0 = O.lhs_points(5, O.MERTON_LB, O.MERTON_UB, 0)[0]
    fit = O.fit_reference(rf, x0, O.MERTON_LB, O.MERTON_UB)
    assert_close(fit["x"], O.MERTON_CHG1, rtol=1e-6)
    assert fit["cost"] < 1e-20


@pytest.mark.slow
def test_reference_fit_ch_g1_every_lhs_start_recovers_the_truth():
    d = O.design_merton_chg1()
    q = O.merton_quotes(O.MERTON_CHG1, d)
    rf = O.residual_function(O.merton_iv_function(d), q.iv, O.vega_weights(q), "iv")
    for i, x0 in enumerate(O.lhs_points(5, O.MERTON_LB, O.MERTON_UB, 0)):
        fit = O.fit_reference(rf, x0, O.MERTON_LB, O.MERTON_UB)
        assert_close(fit["x"], O.MERTON_CHG1, rtol=1e-6, label=f"start {i}")


def test_reference_fit_ft_g2_single_start_recovers_the_truth():
    d = O.design_ftg2()
    q = O.heston_quotes(O.HESTON_FTG2_TRUTH, d)
    rf = O.residual_function(O.heston_iv_function(d), q.iv, O.unit_weights(d.n), "iv")
    fit = O.fit_reference(rf, (1.0, 0.06, 0.8, -0.3, 0.05), O.HESTON_LB, O.HESTON_UB)
    assert_close(fit["x"], O.HESTON_FTG2_TRUTH, rtol=1e-8)


def test_se_report_on_noise_free_fit_has_no_bounds_and_finite_ses():
    d = O.design_set_a()
    q = O.merton_quotes(O.MERTON_SET_A, d)
    rf = O.residual_function(O.merton_iv_function(d), q.iv + 1e-4 * np.sin(np.arange(d.n)),
                             O.unit_weights(d.n), "iv")
    rep = O.se_report(rf, np.asarray(O.MERTON_SET_A), O.MERTON_LB, O.MERTON_UB)
    assert not rep["at_bound"].any() and not rep["zero_columns"].any() and rep["keep"].all()
    assert np.all(np.isfinite(rep["classical"])) and np.all(np.isfinite(rep["hc1"]))


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured")


def test_every_appendix_a_id_of_the_domain_is_indexed_with_a_label():
    assert set(O.APPENDIX_A_IDS) == {"CH-G1", "CH-G2", "CH-G3", "CH-G4", "FT-G1", "FT-G2", "FT-G3", "FT-G4",
                                     "FT-G5", "FT-G6", "FT-G7", "MS-37 table"}
    assert set(G) == set(O.APPENDIX_A_IDS)
    for gid, g in G.items():
        assert g.label in LABELS, (gid, g.label)
        assert g.values and g.setup and g.where, gid
    for gid, ids in (("CH-G2", {"MS-33"}), ("CH-G4", {"HP-30"}), ("FT-G3", {"HP-30"}), ("FT-G4", {"MS-34"}),
                     ("FT-G5", {"MS-34"}), ("MS-37 table", {"MS-37"})):
        assert ids <= set(G[gid].errata), gid
    assert {gid for gid, g in G.items() if g.label == "MC"} == {"CH-G2", "FT-G3", "FT-G4"}


def test_golden_errata_ids_are_register_entry_headings():
    errata = REPO / "specs" / "ERRATA.md"
    if not errata.is_file():                                       # pragma: no cover
        pytest.skip("specs/ERRATA.md is not next to the source tree (installed copy)")
    headings = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", errata.read_text(encoding="utf-8"), re.M))
    used = {e for g in G.values() for e in g.errata}
    assert used and used <= headings, sorted(used - headings)


def test_golden_ch_g1_and_ch_g3_recompute():
    v = G["CH-G1"].values
    assert_close(O.lhs_points(5, O.MERTON_LB, O.MERTON_UB, 0), v["lhs_starts"], rtol=1e-15, atol=1e-15)
    q = O.merton_quotes(O.MERTON_CHG1, O.design_merton_chg1())
    assert_close(q.iv, v["iv"], rtol=XVENV)
    assert_close(q.vega, v["vega"], rtol=XVENV)
    w = G["CH-G3"].values
    u, p = O.lhs_unit(5, 4, 0)
    assert_close(u, w["u_5x4"], atol=1e-15)
    assert np.array_equal(p, np.array(w["perms_5x4"]))
    assert_close(O.lhs_unit(7, 3, 0)[0], w["u_7x3"], atol=1e-15)
    assert_close(O.lhs_points(5, O.HESTON_LB, O.HESTON_UB, 0), w["heston_starts_seed0"], rtol=1e-15, atol=1e-15)


def test_golden_ch_g4_recompute_and_printed_digits():
    v = G["CH-G4"].values
    for tau, (cn5, corr, cn3) in v["slice"].items():
        a = O.heston_identifiability((tau,))
        b = O.heston_identifiability((tau,), free=(2, 3, 4))
        assert_close(a["cond_n"], cn5, rtol=XVENV_HESTON_FD, label=f"cond_n tau {tau}")
        assert_close(a["corr"][1, 4], corr, rtol=XVENV_HESTON_FD)
        assert_close(b["cond_n"], cn3, rtol=XVENV_HESTON_FD)
        assert a["cond_n"] > 1e2 and abs(a["corr"][1, 4]) > 0.99 and b["cond_n"] < 1e1
    assert_close(O.heston_identifiability((0.5,))["rel_se"], v["rel_se_tau_0.5"], rtol=XVENV_HESTON_FD)
    j5 = O.heston_identifiability((0.1, 0.25, 0.5, 1.0, 2.0))
    assert_close(j5["cond_n"], v["joint5_cond_n"], rtol=XVENV_HESTON_FD)
    assert_close(j5["rel_se"], v["joint5_rel_se"], rtol=XVENV_HESTON_FD)
    assert_close(O.heston_identifiability((0.25, 1.0))["cond_n"], v["joint_0.25_1_cond_n"],
                 rtol=XVENV_HESTON_FD)
    # printed contract digits at their printed precision (documentation)
    assert_close([v["slice"][t][0] for t in (0.1, 0.5, 2.0)], [1.98e3, 4.64e2, 1.36e3], rtol=5e-3)
    assert_close([v["slice"][t][2] for t in (0.1, 0.5, 2.0)], [2.74, 1.86, 2.16], rtol=5e-3)
    assert_close([v["joint5_cond_n"], v["joint_0.25_1_cond_n"]], [4.51, 5.47], rtol=5e-3)
    assert np.all(np.asarray(v["rel_se_tau_0.5"])[[0, 1, 4]] > 1.0)
    assert_close(v["rel_se_tau_0.5"], [2.57, 4.41, 0.18, 0.12, 2.19], rtol=5e-2)


def test_golden_ft_g1_ft_g2_recompute():
    q = O.heston_quotes(O.HESTON_TRUTH, O.design_heston())
    assert_close(q.iv, G["FT-G1"].values["iv"], rtol=XVENV)
    s = O.heston_seed_v0_theta(q)
    assert_close([s["v0"], s["theta"]], G["FT-G1"].values["seed_v0_theta"], rtol=XVENV)
    q2 = O.heston_quotes(O.HESTON_FTG2_TRUTH, O.design_ftg2())
    assert_close(q2.iv, G["FT-G2"].values["iv"], rtol=XVENV)


def test_golden_ft_g5_recompute_and_printed_digits():
    v = G["FT-G5"].values["se"]
    out = O.bug15_sandwich()
    assert set(out) == set(v)
    for key, se in v.items():
        assert_close(out[key], se, rtol=FTG5_RTOL.get(key, XVENV_FD), label=str(key))
    sig = {k: s[0] for k, s in v.items()}
    printed = {("single", "price_unit", "price"): 0.0062, ("multi", "iv_vega", "price"): 0.0028,
               ("single", "price_unit", "iv"): 0.0637, ("multi", "iv_vega", "iv"): 0.0180,
               ("single", "iv_vega", "price"): 0.0085, ("single", "iv_vega", "iv"): 0.0520}
    for key, val in printed.items():
        assert_close(sig[key], val, rtol=1e-2, label=str(key))
    assert sig[("single", "price_unit", "price")] / sig[("multi", "iv_vega", "price")] >= 2.0
    assert sig[("single", "price_unit", "iv")] / sig[("multi", "iv_vega", "iv")] >= 2.0


def test_golden_ft_g6_recompute_and_printed_digits():
    v = G["FT-G6"].values
    d = O.design_set_a()
    q = O.merton_quotes(O.MERTON_SET_A, d)
    atm = [O.atm_iv_linear(d.k[d.tau == t], q.iv[d.tau == t]) for t in d.taus]
    assert_close(atm, v["atm_iv"], rtol=XVENV)
    assert_close(q.iv[_atm(d.k)], v["atm_iv"], rtol=XVENV)
    assert_close(O.merton_variance_matched_start(atm[1])["sigma"], v["sigma0"], rtol=XVENV)
    assert_close(q.iv, v["iv"], rtol=XVENV)
    assert_close(O.merton_quotes(O.MERTON_SET_B, d).iv, v["set_b_iv"], rtol=XVENV)
    assert_close(v["atm_iv"], [0.17759248326069704, 0.1827890743290332, 0.1868924109234577], atol=1e-15)
    assert_close(v["sigma0"], 0.14460928633412456, atol=1e-15)


def test_golden_ft_g7_recompute_and_printed_digits():
    v = G["FT-G7"].values["by_taus"]
    for taus, row in v.items():
        a = O.merton_identifiability(taus)
        assert_close(a["cond_n"], row[0], rtol=XVENV_FD, label=f"cond_n {taus}")
        assert_close(a["se"], row[1:], rtol=XVENV_FD, label=f"se {taus}")
    printed = {(0.25, 0.5, 1.0): (38.04, 1.559e-4, 4.716e-3, 5.410e-4, 4.504e-4),
               (0.25,): (23.28, 1.772e-4, 5.212e-3, 5.918e-4, 5.118e-4),
               (0.5,): (71.10, 5.388e-4, 1.518e-2, 1.944e-3, 1.171e-3),
               (1.0,): (328.93, 2.591e-3, 6.637e-2, 8.871e-3, 3.847e-3)}
    for taus, row in printed.items():
        assert_close(v[taus], row, rtol=1e-3, label=str(taus))
    assert [taus for taus, row in v.items() if row[0] > 1e2] == [(1.0,)]


def test_golden_ms37_table_recompute_and_printed_digits():
    v = G["MS-37 table"].values
    tab = O.merton_smile_table()
    assert_close([r["iv"] for r in tab["rows"]], v["iv"], rtol=XVENV)
    assert_close([r["d2"] for r in tab["rows"]], v["second_diff"], rtol=XVENV_FD)
    assert O.merton_concavity_counts() == v["concave_counts"]
    assert_close(v["iv"], [[0.4673020451, 0.5210145420, 0.5682266667], [0.5156696176, 0.4704398081, 0.4193304572],
                           [0.2820611849, 0.2778073170, 0.2990347241]], atol=6e-11)
    assert_close(v["second_diff"], [-6.50e-3, -5.88e-3, 2.55e-2], rtol=5e-3)
    assert v["concave_counts"] == {0.1: 48, 0.25: 35, 1.0: 5, 3.0: 0}
    assert_close(tab["F"], 100.2002, atol=5e-5)


def test_golden_mc_rows_are_consistent_documentation():
    c = G["CH-G2"].values
    ratio_c = np.asarray(c["vega_mean_classical"]) / np.asarray(c["vega_mc_sd"])
    ratio_s = np.asarray(c["vega_mean_sandwich"]) / np.asarray(c["vega_mc_sd"])
    assert_close([ratio_c.min(), ratio_c.max()], c["vega_classical_ratio"], atol=0.02)
    assert_close([ratio_s.min(), ratio_s.max()], c["vega_sandwich_ratio"], atol=0.02)
    assert np.all((ratio_s >= 0.7) & (ratio_s <= 1.45)) and ratio_c[0] > 1.3
    f4 = G["FT-G4"].values
    assert_close(f4["rms_price_single"][0] / f4["rms_iv_multi"][0], f4["ratio_sigma"], atol=0.05)
    assert f4["rms_iv_single"][0] >= 0.8 * f4["rms_price_single"][0]
    f3 = G["FT-G3"].values
    assert f3["max_abs_drho"] <= 0.05 and f3["max_rel_v0"] <= 0.1 and f3["max_rel_theta"] <= 0.1
    assert G["FT-G4"].setup["x0"] == O.FTG4_START and G["CH-G2"].setup["x0_factors"] == O.CHG2_START_FACTORS
