"""M04 / catalog MS.C20: Andersen (2008) Quadratic-Exponential scheme in ``heston.price_mc(scheme="qe")``.

Tiers (IMPLEMENTATION_PLAN §5):
* T1 moments: one QE variance step reproduces the exact CIR conditional mean and variance of v_{t+h} given
  v_t (closed form in the independent ``_m04_oracle.cir_qe``, itself checked against scipy's noncentral
  chi-square) to MC precision, Bonferroni bands over all cells, covering both the quadratic and the
  exponential branch and v_t = 0.
* T2 cross-validation: QE prices vs the Heston CF (``heston.price``, an independent pricer) within MC bands
  for an easy Feller-satisfied case and for Andersen's hard Case I (2 kappa theta < xi^2) at h = 1/4;
  Cases II and III in the ``slow`` test.
* Bias ordering: at coarse steps (h = 1 and 1/2 year) the QE bias is markedly smaller than the
  full-truncation Euler bias at the same steps: the upper confidence bound of |QE - CF| is below half the
  lower confidence bound of |FT - CF| for every strike (Case III at h = 1/2: below it).
* Martingale correction: with QE-M (default) E[S_T] matches the forward at h = 1 in Case I; the plain
  central QE (``martingale_correction=False``) leaks drift there.
* Martingale correction by quadrature: the closed-form K0* (Andersen §4.3.1) makes the one-step conditional
  forward exact, checked against an independent numerical integral over each branch law (oracle).
* Review regressions: the xi = 0 branch is exact in one coarse step; xi < 1e-8 uses the deterministic
  branch (no NaN / RuntimeWarning at xi = 1e-170); plain QE reports its drift leak with a warning.
* Contract: default output unchanged (an independent full-truncation loop reproduces it), reproducible
  seeds, labels and R1 shapes, diagnostics (branch shares), NaN / T = 0 / xi = 0 branches, input
  validation, keyword-only appended signature.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from dlab.models import heston
from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z, independent_seeds
from dlab.tests._m04_oracle import cir_qe as orc

S0 = 100.0
STRIKES = np.array(orc.ANDERSEN_STRIKES)


def _params(case):
    c = orc.ANDERSEN_CASES[case]
    return {k: c[k] for k in ("kappa", "theta", "xi", "rho", "v0")}, c["T"]


def _cf(K, T, r=0.0, q=0.0, right="call", **p):
    return np.asarray(heston.price(S0, K, T, r, q, right, **p).price, dtype=float)


# --------------------------------------------------------------------------------------------- #
# oracle self-check and T1 moments of one QE variance step
# --------------------------------------------------------------------------------------------- #
MOMENT_PARAMS = [(0.5, 0.04, 1.0), (1.0, 0.09, 1.0), (2.0, 0.04, 0.3)]
MOMENT_H = [0.1, 1.0]
MOMENT_V = [0.0, 0.005, 0.04, 0.3]


def test_oracle_cir_moments_match_noncentral_chi_square():
    for kappa, theta, xi in MOMENT_PARAMS:
        for h in MOMENT_H:
            for v in MOMENT_V:
                m1, s1 = orc.cir_conditional_moments(v, kappa, theta, xi, h)
                m2, s2 = orc.cir_moments_ncx2(v, kappa, theta, xi, h)
                assert_close(m1, m2, rtol=1e-10, label="mean")
                assert_close(s1, s2, rtol=1e-10, label="var")


def test_qe_step_reproduces_cir_conditional_mean_and_variance():
    cells = [(p, h, v) for p in MOMENT_PARAMS for h in MOMENT_H for v in MOMENT_V]
    gens = independent_seeds(len(cells), base=20261201)
    n = 400_000
    est, se, truth, branches = [], [], [], set()
    for (kappa, theta, xi), h, v, g in [(*c, g) for c, g in zip(cells, gens)]:
        u = g.random(n)
        vn, quad, *_ = heston._qe_variance_step(np.full(n, v), u, kappa, theta, xi, h)
        assert np.all(vn >= 0.0)
        branches.add(bool(quad[0]))
        mean_t, var_t = orc.cir_conditional_moments(v, kappa, theta, xi, h)
        mean = vn.mean()
        dev2 = (vn - mean) ** 2
        est += [mean, dev2.sum() / (n - 1)]
        se += [vn.std(ddof=1) / math.sqrt(n), dev2.std(ddof=1) / math.sqrt(n)]
        truth += [mean_t, var_t]
    assert branches == {True, False}, "both QE branches must be exercised"
    assert_mc_within(np.array(est), np.array(se), np.array(truth), n_tests=len(est),
                     label="QE one-step CIR moments")


def test_qe_step_branch_selection_follows_psi_c():
    # psi = s^2 / m^2 at v = 0 is xi^2 (1-E)^2/(2 kappa) / (theta^2 (1-E)^2) = xi^2/(2 kappa theta)
    kappa, theta, h = 1.0, 0.04, 0.5
    for xi, expect_quad in ((0.3, True), (0.5, False)):     # psi(v=0) = 1.125 vs 3.125
        _, quad, a, b2, p, beta = heston._qe_variance_step(np.zeros(4), np.full(4, 0.5), kappa, theta,
                                                           xi, h)
        assert bool(np.all(quad)) is expect_quad
        if expect_quad:
            assert np.all(np.isfinite(a)) and np.all(np.isnan(p))
        else:
            assert np.all(np.isfinite(beta)) and np.all(np.isnan(b2))
            psi = xi**2 / (2 * kappa * theta)
            assert_close(p, (psi - 1) / (psi + 1), rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# T2: prices vs the CF
# --------------------------------------------------------------------------------------------- #
@pytest.mark.crossval
def test_qe_easy_case_matches_cf_calls_and_puts():
    p = dict(kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.05)
    K = np.array([80.0, 100.0, 120.0])
    T, r, q = 1.0, 0.03, 0.01
    est, se, tr = [], [], []
    for right, seed in (("call", 11), ("put", 12)):
        res = heston.price_mc(S0, K, T, r, q, right, **p, n_paths=200_000, n_steps=8, seed=seed,
                              scheme="qe")
        est.append(res.price), se.append(res.stderr), tr.append(_cf(K, T, r, q, right, **p))
        d = res.diagnostics
        assert d["scheme"] == "andersen_qe" and d["qe_martingale_correction"] is True
        assert d["qe_quadratic_fraction"] > 0.99          # psi small: quadratic branch
        assert_close(d["qe_quadratic_fraction"] + d["qe_exponential_fraction"], 1.0, atol=1e-12)
    assert_mc_within(np.concatenate(est), np.concatenate(se), np.concatenate(tr), n_tests=6,
                     label="QE easy case vs CF")


@pytest.mark.crossval
def test_qe_andersen_case_I_matches_cf_at_quarter_year_steps():
    p, T = _params("case_I")
    assert 2 * p["kappa"] * p["theta"] < p["xi"] ** 2          # Feller violated: the hard regime
    cf = _cf(STRIKES, T, **p)
    res = heston.price_mc(S0, STRIKES, T, 0.0, 0.0, "call", **p, n_paths=200_000, n_steps=40, seed=3,
                          scheme="qe")
    assert_mc_within(res.price, res.stderr, cf, n_tests=3, label="QE case I h=1/4 vs CF")
    d = res.diagnostics
    assert d["qe_exponential_fraction"] > 0.5 and d["qe_quadratic_fraction"] > 0.0
    assert 0.0 < d["qe_zero_variance_fraction"] <= d["qe_exponential_fraction"]
    assert d["qe_martingale_fallback_fraction"] < 1e-12 and d["warnings"] == []
    assert d["feller_satisfied"] is False and d["mean_negative_variance_fraction"] < 1e-15


@pytest.mark.slow
@pytest.mark.crossval
def test_qe_andersen_cases_II_III_match_cf_at_quarter_year_steps():
    est, se, tr = [], [], []
    for case, seed in (("case_II", 21), ("case_III", 22)):
        p, T = _params(case)
        res = heston.price_mc(S0, STRIKES, T, 0.0, 0.0, "call", **p, n_paths=400_000,
                              n_steps=int(round(4 * T)), seed=seed, scheme="qe")
        est.append(res.price), se.append(res.stderr), tr.append(_cf(STRIKES, T, **p))
    assert_mc_within(np.concatenate(est), np.concatenate(se), np.concatenate(tr), n_tests=6,
                     label="QE cases II/III h=1/4 vs CF")


def _assert_bias_ordering(case, h, n_paths, seed_qe, seed_ft, n_tests, factor=0.5):
    p, T = _params(case)
    n_steps = int(round(T / h))
    cf = _cf(STRIKES, T, **p)
    qe = heston.price_mc(S0, STRIKES, T, 0.0, 0.0, "call", **p, n_paths=n_paths, n_steps=n_steps,
                         seed=seed_qe, scheme="qe")
    ft = heston.price_mc(S0, STRIKES, T, 0.0, 0.0, "call", **p, n_paths=n_paths, n_steps=n_steps,
                         seed=seed_ft)
    z = bonferroni_z(n_tests)
    qe_upper = np.abs(qe.price - cf) + z * qe.stderr
    ft_lower = np.abs(ft.price - cf) - z * ft.stderr
    assert np.all(ft_lower > 0.0), (case, h, ft.price - cf, ft.stderr)   # FT bias is significant
    assert np.all(qe_upper < factor * ft_lower), (case, h, qe.price - cf, ft.price - cf, qe.stderr)


@pytest.mark.crossval
@pytest.mark.parametrize("h", [1.0, 0.5])
def test_qe_bias_much_smaller_than_full_truncation_case_I(h):
    _assert_bias_ordering("case_I", h, 100_000, 31, 32, n_tests=6)


@pytest.mark.slow
@pytest.mark.crossval
@pytest.mark.parametrize("case, h, factor", [("case_II", 1.0, 0.5), ("case_II", 0.5, 0.5),
                                             ("case_III", 1.0, 0.5), ("case_III", 0.5, 1.0)])
def test_qe_bias_much_smaller_than_full_truncation_cases_II_III(case, h, factor):
    # Case III at h = 1/2: QE keeps a visible bias (about -0.2 at K = 100, 140) while FT is about +2.1,
    # so only "QE upper bound below FT lower bound" is asserted there (factor 0.5 failed 1 of 4 seeds
    # in development; factor 1 leaves a margin of about 2 over those seeds)
    _assert_bias_ordering(case, h, 300_000, 41, 42, n_tests=12, factor=factor)


# --------------------------------------------------------------------------------------------- #
# martingale correction
# --------------------------------------------------------------------------------------------- #
@pytest.mark.crossval
def test_martingale_correction_keeps_the_forward_and_plain_qe_leaks():
    p, T = _params("case_I")
    k_tiny = 1e-6                    # call at K -> 0 is e^{-rT} E[S_T] - K e^{-rT}; r = q = 0
    fwd = S0 - k_tiny
    qm = heston.price_mc(S0, k_tiny, T, 0.0, 0.0, "call", **p, n_paths=100_000, n_steps=10, seed=51,
                         scheme="qe")
    assert_mc_within(qm.price, qm.stderr, fwd, n_tests=2, label="QE-M forward at h = 1")
    # 400k paths (review): the leak is about +0.45 % of the forward, ~4.6 SE at 100k paths over 5 seeds
    # (min 3.2, too close to the 2.8 band); at 400k it is about 7-9 SE
    plain = heston.price_mc(S0, k_tiny, T, 0.0, 0.0, "call", **p, n_paths=400_000, n_steps=10, seed=52,
                            scheme="qe", martingale_correction=False)
    assert plain.diagnostics["qe_martingale_correction"] is False
    assert abs(plain.price - fwd) > bonferroni_z(2) * plain.stderr, (plain.price, plain.stderr)
    assert abs(plain.diagnostics["qe_mean_log_drift_leak"]) > 1e-3
    assert any("leaks drift" in w for w in plain.diagnostics["warnings"])
    assert abs(qm.diagnostics["qe_mean_log_drift_leak"]) < 1e-12


def test_martingale_correction_fallback_is_reported():
    # rho > 0, fast mean reversion and one very large step (found by a parameter search): in the
    # exponential branch A = K2 + K4/2 >= beta, so no K0* exists; every path shares v0, so all fall back
    res = heston.price_mc(S0, 100.0, 5.5, 0.0, 0.0, "call", kappa=10.0, theta=0.26, xi=3.2, rho=0.76,
                          v0=0.008, n_paths=1000, n_steps=1, seed=1, scheme="qe")
    d = res.diagnostics
    assert d["qe_exponential_fraction"] > 0.999
    assert d["qe_martingale_fallback_fraction"] > 0.999
    assert any("martingale correction does not exist" in w for w in d["warnings"])
    assert math.isfinite(res.price) and res.stderr > 0


# --------------------------------------------------------------------------------------------- #
# contract: default unchanged, reproducibility, labels, branches, validation
# --------------------------------------------------------------------------------------------- #
def test_default_scheme_output_unchanged():
    args = (S0, np.array([90.0, 100.0, 110.0]), 1.0, 0.02, 0.01, "put")
    p = dict(kappa=1.5, theta=0.05, xi=0.6, rho=-0.6, v0=0.04)
    ref_px, ref_se = orc.full_truncation_euler_reference(*args, *p.values(), n_paths=5000, n_steps=16,
                                                         seed=123)
    default = heston.price_mc(*args, **p, n_paths=5000, n_steps=16, seed=123)
    explicit = heston.price_mc(*args, **p, n_paths=5000, n_steps=16, seed=123, scheme="full_truncation",
                               martingale_correction=True)
    assert_close(default.price, ref_px, rtol=1e-12, atol=1e-12)
    assert_close(default.stderr, ref_se, rtol=1e-10, atol=1e-12)
    assert_close(explicit.price, default.price, rtol=1e-15, atol=0.0)
    assert default.diagnostics["scheme"] == "full_truncation_euler"
    assert not any(k.startswith("qe_") for k in default.diagnostics)


def test_signature_appends_keyword_only_scheme():
    params = list(inspect.signature(heston.price_mc).parameters.values())
    names = [q.name for q in params]
    assert names[:14] == ["S", "K", "T", "r", "q", "right", "kappa", "theta", "xi", "rho", "v0",
                          "n_paths", "n_steps", "seed"]
    assert names[14:] == ["scheme", "martingale_correction"]
    assert params[14].kind is inspect.Parameter.KEYWORD_ONLY and params[14].default == "full_truncation"
    assert params[15].kind is inspect.Parameter.KEYWORD_ONLY and params[15].default is True


def test_qe_reproducible_and_seed_sensitive():
    p, T = _params("case_I")
    kw = dict(**p, n_paths=2000, n_steps=5, scheme="qe")
    a = heston.price_mc(S0, STRIKES, T, 0.0, 0.0, "call", seed=9, **kw)
    b = heston.price_mc(S0, STRIKES, T, 0.0, 0.0, "call", seed=9, **kw)
    c = heston.price_mc(S0, STRIKES, T, 0.0, 0.0, "call", seed=10, **kw)
    g1 = heston.price_mc(S0, STRIKES, T, 0.0, 0.0, "call", seed=np.random.default_rng(9), **kw)
    assert_close(a.price, b.price, rtol=1e-15, atol=0.0)
    assert_close(a.stderr, b.stderr, rtol=1e-15, atol=0.0)
    assert_close(g1.price, a.price, rtol=1e-15, atol=0.0)     # int seed = default_rng(seed)
    assert np.max(np.abs(a.price - c.price)) > 1e-6
    assert a.diagnostics["seed"] == 9 and g1.diagnostics["seed"] == "generator"


def test_qe_labels_and_r1_shapes():
    p, T = _params("case_I")
    s = heston.price_mc(S0, 100.0, T, 0.0, 0.0, "call", **p, n_paths=500, n_steps=4, scheme="qe")
    assert isinstance(s.price, float) and isinstance(s.stderr, float)
    assert s.measure == "Q-model:heston" and s.model_id == "heston_mc"
    m = heston.price_mc(S0, np.array([[90.0, 100.0]]), T, 0.0, 0.0, "call", **p, n_paths=500, n_steps=4,
                        scheme="qe")
    assert np.shape(m.price) == (1, 2) and np.shape(m.stderr) == (1, 2)
    for key in ("qe_psi_c", "qe_gamma1", "qe_gamma2"):
        assert key in s.diagnostics
    assert_close([s.diagnostics["qe_psi_c"], s.diagnostics["qe_gamma1"], s.diagnostics["qe_gamma2"]],
                 [1.5, 0.5, 0.5], atol=1e-15)


def test_qe_nan_input_and_expiry():
    p, T = _params("case_I")
    nan = heston.price_mc(S0, 100.0, T, 0.0, 0.0, "call", **{**p, "rho": float("nan")}, n_paths=100,
                          scheme="qe")
    assert math.isnan(nan.price) and math.isnan(nan.stderr)
    assert nan.diagnostics["error"] == "NaN input" and nan.diagnostics["scheme"] == "andersen_qe"
    t0 = heston.price_mc(S0, np.array([90.0, 110.0]), 0.0, 0.0, 0.0, "put", **p, n_paths=100,
                         scheme="qe")
    assert_close(t0.price, [0.0, 10.0], atol=1e-15)
    assert_close(t0.stderr, [0.0, 0.0], atol=1e-15)
    assert t0.diagnostics["sampling"] == "deterministic_limit"


@pytest.mark.crossval
def test_qe_xi_zero_is_black_scholes_with_deterministic_variance():
    p = dict(kappa=1.0, theta=0.04, xi=0.0, rho=-0.5, v0=0.09)
    K = np.array([90.0, 100.0, 110.0])
    res = heston.price_mc(S0, K, 2.0, 0.03, 0.0, "call", **p, n_paths=100_000, n_steps=32, seed=61,
                          scheme="qe")
    assert res.diagnostics["qe_deterministic_fraction"] == pytest.approx(1.0, abs=1e-15)
    assert_mc_within(res.price, res.stderr, _cf(K, 2.0, 0.03, 0.0, **p), n_tests=3,
                     label="QE xi=0 vs exact BS")


@pytest.mark.parametrize("bad", ["QE", "euler", "andersen_qe", "", None, 1, ("qe",)])
def test_invalid_scheme_raises(bad):
    with pytest.raises(ValueError, match="scheme"):
        heston.price_mc(S0, 100.0, 1.0, 0.0, n_paths=10, n_steps=1, scheme=bad)


@pytest.mark.parametrize("bad", [1, 0, "yes", None, 1.0])
def test_invalid_martingale_correction_raises(bad):
    with pytest.raises(ValueError, match="martingale_correction"):
        heston.price_mc(S0, 100.0, 1.0, 0.0, n_paths=10, n_steps=1, scheme="qe",
                        martingale_correction=bad)


def test_martingale_correction_false_needs_qe():
    with pytest.raises(ValueError, match="only to scheme='qe'"):
        heston.price_mc(S0, 100.0, 1.0, 0.0, n_paths=10, n_steps=1, martingale_correction=False)


def test_qe_keeps_existing_input_validation():
    for kw in (dict(kappa=0.0), dict(theta=-0.1), dict(xi=-0.1), dict(rho=1.0), dict(v0=0.0)):
        with pytest.raises(ValueError):
            heston.price_mc(S0, 100.0, 1.0, 0.0, **kw, n_paths=10, n_steps=1, scheme="qe")
    with pytest.raises(ValueError):
        heston.price_mc(S0, 100.0, 1.0, 0.0, n_paths=1, n_steps=1, scheme="qe")
    with pytest.raises(ValueError):
        heston.price_mc(S0, 100.0, 1.0, 0.0, n_paths=10, n_steps=0, scheme="qe")
    with pytest.raises(ValueError):
        heston.price_mc(S0, 100.0, float("inf"), 0.0, n_paths=10, n_steps=1, scheme="qe")


# --------------------------------------------------------------------------------------------- #
# review fixes (M04 review): K0* by quadrature, exact xi = 0 branch, tiny xi, plain-QE drift leak
# --------------------------------------------------------------------------------------------- #
K0_CASES = [  # (kappa, theta, xi, rho, h, v): both branches, rho < 0 and rho > 0, v = 0
    (0.5, 0.04, 1.0, -0.9, 1.0, 0.04), (1.0, 0.09, 1.0, -0.3, 0.5, 0.2), (2.0, 0.04, 0.3, 0.5, 0.25, 0.01),
    (0.5, 0.04, 1.0, 0.6, 1.0, 0.0), (1.0, 0.09, 1.0, 0.3, 0.1, 0.5), (2.0, 0.04, 0.3, -0.7, 0.25, 0.3)]


@pytest.mark.parametrize("kappa, theta, xi, rho, h, v", K0_CASES)
def test_k0_star_makes_the_one_step_forward_exact_by_quadrature(kappa, theta, xi, rho, h, v):
    # K-coefficients written out from Andersen (2008) eq. 33 here (not taken from the module); the
    # expectation E[exp(K2 v' + K4 v'/2)] comes from the oracle's quadrature over the branch law, so the
    # closed-form K0* of section 4.3.1 is checked against an independent integral:
    # E[exp(K0* + K1 v + K2 v' + (K3 v + K4 v')/2)] = 1
    g = 0.5
    k0 = -rho * kappa * theta * h / xi
    k1 = g * h * (kappa * rho / xi - 0.5) - rho / xi
    k2 = g * h * (kappa * rho / xi - 0.5) + rho / xi
    k3 = k4 = g * h * (1.0 - rho * rho)
    A = k2 + 0.5 * k4
    vv = np.array([v])
    _, quad, a, b2, p, beta = heston._qe_variance_step(vv, np.array([0.5]), kappa, theta, xi, h)
    k0s, bad = heston._qe_k0_star(vv, quad, a, b2, p, beta, A, k1, k3, k0)
    assert not bad[0]
    if quad[0]:
        mom = orc.qe_exp_moment(A, a=float(a[0]), b2=float(b2[0]))
    else:
        mom = orc.qe_exp_moment(A, p=float(p[0]), beta=float(beta[0]))
    total = math.exp(float(k0s[0]) + (k1 + 0.5 * k3) * v) * mom
    assert_close(total, 1.0, rtol=1e-9, label="one-step martingale")


@pytest.mark.crossval
def test_qe_xi_zero_is_exact_in_one_coarse_step():
    # regression (M04 review): the xi = 0 branch used the trapezoidal integrated variance (g1 v + g2 v') h,
    # biased by about 40 SE at one 2-year step; the deterministic variance integrates exactly to
    # theta h + (v - theta)(1 - e^{-kappa h}) / kappa, so one step must already match the CF (= BS)
    p = dict(kappa=2.0, theta=0.04, xi=0.0, rho=-0.5, v0=0.25)
    K = np.array([80.0, 100.0, 120.0])
    res = heston.price_mc(S0, K, 2.0, 0.03, 0.0, "call", **p, n_paths=200_000, n_steps=1, seed=62,
                          scheme="qe")
    assert_mc_within(res.price, res.stderr, _cf(K, 2.0, 0.03, 0.0, **p), n_tests=3,
                     label="QE xi=0, one step vs exact BS")


@pytest.mark.crossval
@pytest.mark.parametrize("xi", [1e-170, 1e-12, 1e-9])
def test_qe_tiny_xi_uses_the_deterministic_branch(xi):
    # regression (M04 review): xi = 1e-170 underflowed xi^2 (psi = 0, RuntimeWarning, NaN prices and a
    # misleading martingale warning); below _QE_XI_DETERMINISTIC the rho/xi coefficients of eq. 33 lose
    # about log10(1/xi) digits, so the variance is treated as deterministic (omitted effect O(xi))
    p = dict(kappa=2.0, theta=0.04, xi=xi, rho=-0.7, v0=0.05)
    K = np.array([80.0, 100.0, 120.0])
    for mc in (True, False):
        res = heston.price_mc(S0, K, 1.0, 0.03, 0.0, "call", **p, n_paths=50_000, n_steps=4, seed=63,
                              scheme="qe", martingale_correction=mc)
        d = res.diagnostics
        assert np.all(np.isfinite(res.price)) and np.all(res.stderr > 0)
        assert d["qe_deterministic_fraction"] == pytest.approx(1.0, abs=1e-15)
        assert any("deterministic" in w for w in d["warnings"])
        assert_mc_within(res.price, res.stderr, _cf(K, 1.0, 0.03, 0.0, **{**p, "xi": 0.0}), n_tests=6,
                         label="QE tiny xi vs BS")


@pytest.mark.crossval
def test_plain_qe_reports_its_drift_leak_and_qe_m_has_none():
    # regression (M04 review): plain central QE (eq. 33 without K0*) has a deterministic log-drift error
    # of order rho (theta - v) kappa^3 h^3 / (12 xi) per step; at xi = 1e-3 it priced 145 SE off with no
    # warning. Both variants now report the mean accumulated log-forward leak sum (K0_used - K0*)
    p = dict(kappa=2.0, theta=0.04, xi=1e-3, rho=-0.7, v0=0.05)
    K = np.array([80.0, 100.0, 120.0])
    plain = heston.price_mc(S0, K, 1.0, 0.03, 0.0, "call", **p, n_paths=20_000, n_steps=4, seed=64,
                            scheme="qe", martingale_correction=False)
    leak = plain.diagnostics["qe_mean_log_drift_leak"]
    # independent estimate of the dominant 1/xi part: the deterministic drift of eq. 33 at v' = m is
    # -rho/xi [kappa theta h - (m - v) - kappa h (v + m)/2] = -rho/xi (theta - v) [kappa h - (1 + kappa h/2)
    # (1 - e^{-kappa h})] (leading order kappa^3 h^3 / 12); terms without 1/xi are ~1e3 times smaller here
    h, k, th = 0.25, p["kappa"], p["theta"]
    e = math.exp(-k * h)
    v, est = p["v0"], 0.0
    for _ in range(4):
        est += -p["rho"] / p["xi"] * (th - v) * (k * h - (1.0 + 0.5 * k * h) * (1.0 - e))
        v = th + (v - th) * e
    assert_close(leak, est, rtol=0.02, label="plain-QE leak vs drift formula")
    assert any("leaks drift" in w for w in plain.diagnostics["warnings"])
    qm = heston.price_mc(S0, K, 1.0, 0.03, 0.0, "call", **p, n_paths=20_000, n_steps=4, seed=64, scheme="qe")
    assert abs(qm.diagnostics["qe_mean_log_drift_leak"]) < 1e-12
    assert qm.diagnostics["warnings"] == []


def test_plain_qe_overflow_returns_nan_with_diagnostic():
    # regression (M04 review): plain QE at xi = 1e-7, rho = +0.7 drifts log S by about +1e4 per step;
    # exp overflowed (RuntimeWarning) and the price was inf. Unreachable numerics -> NaN + diagnostic
    res = heston.price_mc(S0, np.array([80.0, 100.0]), 1.0, 0.03, 0.0, "call", kappa=2.0, theta=0.04,
                          xi=1e-7, rho=0.7, v0=0.05, n_paths=5000, n_steps=4, seed=1, scheme="qe",
                          martingale_correction=False)
    assert np.all(np.isnan(res.price)) and np.all(np.isnan(res.stderr))
    assert "overflow" in res.diagnostics["error"]
    assert any("leaks drift" in w for w in res.diagnostics["warnings"])
