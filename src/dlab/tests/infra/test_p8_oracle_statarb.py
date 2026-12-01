"""Self-test of the Phase 8 statarb oracle ``dlab.tests._p8_oracle.statarb`` (sub-gate G0-statarb;
contract §1.4).

The oracle is the golden source for B5 (``dlab.statarb.factors``, ``dlab.statarb.cointegration``, the EC7
re-routing of ``statarb.hedge_ratios`` and ``econometrics.regression.ols_multi``), so it is validated here
without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib and ``dlab.tests._p6_oracle`` (an AST scan; the
   scanner is itself checked on a synthetic source);
2. the contract §1.4 rows of this domain: MP density mass and mean by quad (1e-9); the frozen legacy OLS
   against the 7d54a27 ``ols_hedge_ratio`` on the walks fixture (rtol 1e-15 while the live code is still the
   legacy arithmetic; the G0 measurement ``LEGACY_7D54A27`` at the cross-venv rule always);
3. a second, independent method for every function family: SVD vs ``eigh(corrcoef)``, explicit sample
   moments of the factor scores, ``decimal`` MP edges, the MP second moment σ⁴(1 + q), BBP continuity at the
   threshold, brute-force permutation search for the alignment, ``scipy.linalg.lstsq`` and normal equations
   for the residual regressions, ``numpy.polyfit`` for the AR(1) slope, the exact OU map against its naive
   form, the Δ-regression identity slope(ΔX) + 1 = b, the literal reader loop for the MS-39 Monte Carlo,
   the Q = 0 Kalman filter against the closed-form Bayesian least-squares posterior, ``_p6_oracle.econ``'s
   ADF regression for the legacy Engle-Granger statistic;
4. the golden index: every id of this domain is present with a provenance label, its ERRATA ids exist in
   specs/ERRATA.md, every constant is recomputed from the oracle (stored on numpy 2.5.5 / scipy 1.18.1;
   cross-venv rule rtol ≥ 1e-11), and the contract's printed digits agree at their own printed precision
   (they are documentation).

Measured runtimes (numpy 2.5.5, this laptop under load): the whole non-slow file ≈ 3–5 s, the slowest
non-slow test ≈ 1 s (the 20-seed planted count); slow: 200 planted seeds ≈ 8 s, 400 noise seeds ≈ 14 s,
the 60-seed homogeneous / heterogeneous counts ≈ 4 s, the literal MS-39 loop at 4000 reps ≈ 6 s.

Sources: Phase 8 interface contract §0.3 SA1–SA7, §1.4, §6.1, §6.2, Appendix A (statarb), Appendix B
(``statarb/p1_ols_migration.py``, ``p2_factors_mp.py``, ``p3_mp_variants.py``, ``p4_ou_sscore.py``); ERRATA
MC15 (claims verified), MS-24, MS-39, MS-40.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import math
import pathlib
import re
import sys
import warnings
from decimal import Decimal, getcontext

import numpy as np
import pytest
from scipy import integrate, linalg, stats

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ as E
from dlab.tests._p8_oracle import statarb as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
#: stored full-precision constants compared on the other venv (contract §1.4: at least rel 1e-11)
XV = 1e-11


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB_PREFIXES = ("dlab.tests._helpers", "dlab.tests._p5_oracle", "dlab.tests._p6_oracle",
                         "dlab.tests._p7_oracle", "dlab.tests.oracles")


def _imports(source: str) -> set[str]:
    """Every imported module; ``from X import Y`` contributes ``X.Y`` for dlab bases; relative imports keep
    their dots."""
    mods: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = ("." * node.level) + (node.module or "")
            if node.level or not base.startswith("dlab"):
                mods.add(base)
            else:
                mods.update(f"{base}.{a.name}" for a in node.names)
    return mods


def _bad_imports(source: str) -> list[str]:
    bad = []
    for name in _imports(source):
        top = name.split(".")[0]
        if top in ("numpy", "scipy", "__future__"):
            continue
        if name.startswith(ALLOWED_DLAB_PREFIXES):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_and_relative_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.statarb import factors\n"
           "from . import meanvar\nimport dlab.econometrics.regression\nfrom dlab.tests import _p6_oracle\n"
           "from dlab.tests._p6_oracle import econ\nimport statsmodels.api\nfrom dlab import statarb\n")
    assert _bad_imports(src) == [".", "dlab.econometrics.regression", "dlab.statarb",
                                 "dlab.statarb.factors", "statsmodels.api"]


def test_oracle_imports_only_numpy_scipy_stdlib_and_earlier_oracles():
    source = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    bad = _bad_imports(source)
    assert not bad, f"_p8_oracle/statarb.py imports {bad}"
    mods = _imports(source)
    assert "numpy" in mods and "dlab.tests._p6_oracle.econ" in mods          # the scan saw the imports
    assert not any(m.startswith("dlab") and not m.startswith(ALLOWED_DLAB_PREFIXES) for m in mods)


def test_oracle_clock_constants():
    assert O.SESSIONS_PER_YEAR == 252
    assert_close(O.DT_DEFAULT * 252, 1.0, rtol=1e-15)
    assert_close(O.AL_KAPPA_MIN, 252 / 30, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# 2. correlation PCA, AL weights, residuals (SA-G1, SA-G2, SA-G6)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def planted77():
    R, B, F = O.planted_factor_returns(500, 100, 3, 0.6, 77)
    return R, B, F, O.corr_pca(R)


def test_sa_g1_corr_pca_identities(planted77):
    R, _, _, p = planted77
    lam, V, Y = p["eigenvalues"], p["vectors"], p["Y"]
    g = G["SA-G1"].values
    assert lam.shape == (100,) and V.shape == (100, 100)
    assert np.all(np.diff(lam) <= 0.0)
    assert_close(lam.sum(), g["trace"], rtol=1e-12, label="trace C = N")
    w, Ve = O.corr_eigh(R)
    assert_close(lam, w, atol=1e-12 * lam[0], label="SVD λ vs eigh(corrcoef)")
    assert_close(np.abs(V[:, :10].T @ Ve[:, :10]), np.eye(10), atol=1e-9, label="same top-10 vectors")
    # explicit moments of the standardized data and of the factor scores
    assert_close(Y.mean(axis=0), 0.0, atol=1e-13, label="Y centred")
    assert_close(Y.std(axis=0, ddof=1), 1.0, rtol=1e-13, label="Y unit sd")
    S = Y @ V[:, :3]
    C = (S - S.mean(axis=0)).T @ (S - S.mean(axis=0)) / (R.shape[0] - 1)
    assert_close(np.diag(C), lam[:3], rtol=1e-12, label="var(Y v_j) = λ_j")
    assert_close(C - np.diag(np.diag(C)), 0.0, atol=1e-12 * lam[0], label="zero cross-covariance")
    assert_close(V.T @ V, np.eye(100), atol=1e-12, label="orthonormal")
    assert np.all(V.sum(axis=0) > 0.0), "sign rule: sum of weights > 0"
    assert_close(lam[:3], g["lambda_top3"], rtol=XV, label="stored λ1..3")


def test_sign_rule_flips_only_negative_sum_columns():
    V = np.array([[1.0, -1.0, 1.0], [2.0, -1.0, -1.0]])
    assert_close(O.sign_rule(V), [[1.0, 1.0, 1.0], [2.0, 1.0, -1.0]], atol=1e-15)
    p_raw = O.corr_pca(O.pure_noise(40, 5, 1), apply_sign_rule=False)
    p = O.corr_pca(O.pure_noise(40, 5, 1))
    assert_close(np.abs(p["vectors"]), np.abs(p_raw["vectors"]), atol=1e-15)
    assert np.all(p["vectors"].sum(axis=0) > 0.0)


def test_sa_g2_al_offset_is_mu_q(planted77):
    R, _, _, p = planted77
    V, Y, mu, sd = p["vectors"][:, :3], p["Y"], p["mean"], p["sd"]
    Q = O.al_weights(V, sd)
    assert_close(Q, V / sd[:, None], rtol=1e-15, label="Q = v/σ")
    D = O.factor_returns_al(R, Q) - Y @ V
    assert_close(np.ptp(D, axis=0), 0.0, atol=1e-12, label="constant per factor")
    assert_close(D[0], mu @ Q, atol=1e-12, label="= μ'Q")
    g = G["SA-G2"].values
    assert_close(mu @ Q, g["mu_Q_sign_rule"], rtol=XV, label="stored μ'Q (sign rule)")
    raw = O.corr_pca(R, apply_sign_rule=False)
    assert_close(raw["mean"] @ O.al_weights(raw["vectors"][:, :3], raw["sd"]), g["mu_Q_raw_svd"], rtol=XV,
                 label="stored μ'Q (raw SVD)")
    assert_close(np.abs(g["mu_Q_raw_svd"]), np.abs(g["mu_Q_sign_rule"]), rtol=1e-15)


def test_sa_g6_residuals_and_subspace(planted77):
    R, B, _, p = planted77
    Q = O.al_weights(p["vectors"][:, :3], p["sd"])
    F = O.factor_returns_al(R, Q)
    fr = O.factor_residuals(R, F)
    X_T = np.cumsum(fr["resid"], axis=0)[-1]
    assert_close(X_T, 0.0, atol=1e-12 * float(R.std()), label="cumulative residual at window end")
    cos = O.principal_angle_cosines(B / p["sd"][:, None], p["vectors"][:, :3])
    assert np.all(cos >= 0.99)
    assert_close(cos, G["SA-G6"].values["cosines"], rtol=XV, label="stored cosines")
    # independent regressions: scipy lstsq and the normal equations
    Z = np.column_stack([np.ones(R.shape[0]), F])
    coef = linalg.lstsq(Z, R)[0]
    coef_ne = np.linalg.solve(Z.T @ Z, Z.T @ R)
    assert_close(fr["alpha"], coef[0], rtol=1e-9, atol=1e-12, label="alpha vs scipy lstsq")
    assert_close(fr["beta"], coef[1:], rtol=1e-9, atol=1e-12, label="beta vs scipy lstsq")
    assert_close(fr["beta"], coef_ne[1:], rtol=1e-8, atol=1e-11, label="beta vs normal equations")
    r2 = 1.0 - (fr["resid"] ** 2).sum(axis=0) / ((R - R.mean(axis=0)) ** 2).sum(axis=0)
    assert_close(fr["r2"], r2, rtol=1e-12)
    assert_close(np.ones(R.shape[0]) @ fr["resid"], 0.0, atol=1e-11, label="intercept orthogonality")


def test_ols_multi_lstsq_is_columnwise_single_ols():
    rng = np.random.default_rng(5)
    X = rng.standard_normal((80, 2))
    Y = 0.3 + X @ np.array([[1.0, -2.0, 0.5], [0.2, 0.0, 1.5]]) + 0.1 * rng.standard_normal((80, 3))
    m = O.ols_multi_lstsq(Y, X)
    for j in range(3):
        one = O.ols_multi_lstsq(Y[:, j], X)
        assert_close(m["params"][:, j], one["params"][:, 0], rtol=1e-12, atol=1e-15)
        lr = stats.linregress(X[:, 0], Y[:, j] - X[:, 1] * m["params"][2, j])
        assert_close(lr.slope, m["params"][1, j], rtol=1e-10)
    m0 = O.ols_multi_lstsq(Y, X, add_constant=False)
    assert m0["params"].shape == (2, 3)


# --------------------------------------------------------------------------------------------- #
# 3. Marchenko-Pastur, BBP, factor counts (SA-G3, SA-G4, BBP)
# --------------------------------------------------------------------------------------------- #
def _edges_decimal(N: int, T: int) -> tuple[float, float]:
    getcontext().prec = 50
    r = (Decimal(N) / Decimal(T)).sqrt()
    return float((1 - r) ** 2), float((1 + r) ** 2)


@pytest.mark.parametrize("N,T", O._MP_CASES)
def test_sa_g3_mp_edges_closed_form(N, T):
    lo, hi = O.mp_edges(N / T)
    assert_close((lo, hi), _edges_decimal(N, T), rtol=1e-14, label="edges vs 50-digit decimal")
    assert_close((lo, hi), G["SA-G3"].values[(N, T)], rtol=1e-14, label="stored edges")
    assert_close(O.mp_edges(N / T, sigma2=2.5), (2.5 * lo, 2.5 * hi), rtol=1e-15)


@pytest.mark.parametrize("q", [0.2, 100 / 252, 50 / 60, 0.5, 0.1, 2.0])
def test_mp_density_mass_and_moments_by_quad(q):
    """Contract §1.4 row: mass and mean by quad (1e-9); plus the second moment 1 + q."""
    mass, mean = O.mp_mass_mean(q)
    lo, hi = O.mp_edges(q)
    # independent quadrature: the algebraic-endpoint weight (x − λ−)^½ (λ+ − x)^½ carries the square roots
    c = 1.0 / (2.0 * math.pi * q)
    mom = [integrate.quad(lambda v, j=j: c * v ** (j - 1), lo, hi, weight="alg", wvar=(0.5, 0.5))[0]
           for j in range(3)]
    second = mom[2]
    assert_close(mom[:2], (mass, mean), atol=1e-9, label="alg-weight quad vs oracle")
    assert_close(mass, min(1.0, 1.0 / q), atol=1e-9, label="continuous mass")
    assert_close(mean, 1.0, atol=1e-9, label="first moment σ²")
    assert_close(second, 1.0 + q, atol=1e-9, label="second moment σ⁴(1 + q)")
    assert_close(mass + O.mp_atom(q), 1.0, atol=1e-9, label="mass + atom")
    s2 = 1.7
    m2, mu2 = O.mp_mass_mean(q, s2)
    assert_close((m2, mu2), (min(1.0, 1.0 / q), s2), atol=1e-9, label="σ² scaling")


def test_sa_g3_q2_atom_and_density_support():
    v = G["SA-G3"].values
    assert_close(O.mp_mass_mean(2.0)[0], v["q2_mass"], atol=1e-9)
    assert_close(O.mp_atom(2.0), v["q2_atom"], rtol=1e-15)
    assert_close(O.mp_atom(0.2), 0.0, atol=1e-300)
    lo, hi = O.mp_edges(0.2)
    assert_close(O.mp_pdf([lo, hi, lo - 1e-3, hi + 1e-3, -1.0, 0.0], 0.2), 0.0, atol=1e-300)
    assert np.all(O.mp_pdf(np.linspace(lo + 1e-9, hi - 1e-9, 50), 0.2) > 0.0)
    assert_close(O.mp_edges(100 / 499)[1], v["lambda_plus_T_minus_1"], rtol=1e-14, label="q = N/(T − 1)")
    assert f"{v['lambda_plus_T_minus_1']:.4f}" == "2.0957"                     # MS-40 text


def test_bbp_map_and_continuity_at_threshold():
    v = G["BBP"].values
    for (ell, q), val in v.items():
        assert_close(O.bbp_top_eigenvalue(ell, q), val, rtol=1e-15, label=f"BBP {ell}, {q}")
    q = 0.2
    thr = 1.0 + math.sqrt(q)
    assert_close(O.bbp_top_eigenvalue(thr * (1 + 1e-12), q), O.mp_edges(q)[1], rtol=1e-11, label="continuity")
    assert_close(O.bbp_top_eigenvalue(1.3, q), O.mp_edges(q)[1], rtol=1e-15)
    assert f"{thr:.6f}" == "1.447214"


def test_mp_count_rules_on_hand_spectra():
    lam = np.array([5.0, 3.0, 2.2, 2.0, 1.0, 0.5])
    c = O.mp_count(lam, 500, n_assets=100)                    # λ+ 2.0944
    assert c["k"] == 3 and c["k_plain"] == 3 and c["q"] == pytest.approx(0.2, rel=1e-15)
    assert_close(c["margins"], lam - c["lambda_plus"], rtol=1e-15)
    assert O.mp_count(np.array([1.0, 0.9]), 500, n_assets=100)["k"] == 0       # k = 0 valid
    # T < N: q = n_assets/n_obs (not the eigenvalue count); cap min(N, T − 1)
    c = O.mp_count(np.full(5, 100.0), 5, n_assets=50)
    assert c["q"] == pytest.approx(10.0, rel=1e-15) and c["k"] == 4
    # bulk rescaling: σ² = mean of the eigenvalues beyond the plain count
    c = O.mp_count(lam, 500, n_assets=100, rescale_bulk=True)
    assert_close(c["sigma2"], lam[3:].mean(), rtol=1e-15)
    assert_close(c["lambda_plus"], lam[3:].mean() * (1 + math.sqrt(0.2)) ** 2, rtol=1e-14)
    assert c["k"] == 2                                       # σ² 1.1667 lifts λ+ to 2.4435
    assert O.laloux_count(lam, 500, n_assets=100) >= 3


def _count(gen, seeds, **kw) -> dict[int, int]:
    out: dict[int, int] = {}
    for s in seeds:
        k = O.mp_count(O.corr_pca(gen(s))["eigenvalues"], 500, n_assets=100, **kw)["k"]
        out[k] = out.get(k, 0) + 1
    return out


def test_sa_g4_planted_count_fast():
    c = _count(lambda s: O.planted_factor_returns(500, 100, 3, 0.6, s)[0], range(1000, 1020))
    assert c == {3: G["SA-G4"].values["planted_k3_fast"]}


def test_sa_g4_homogeneous_and_heterogeneous_fast():
    assert _count(lambda s: O.planted_homogeneous(500, 100, 3, 0.4, s)[0], range(3000, 3010)) == {3: 10}
    c = _count(lambda s: O.planted_factor_returns(500, 100, 3, 0.6, s)[0], range(3000, 3010), rescale_bulk=True)
    assert set(c) <= {6, 7, 8, 9} and sum(c.values()) == 10


@pytest.mark.slow
def test_sa_g4_planted_count_200_seeds():
    c = _count(lambda s: O.planted_factor_returns(500, 100, 3, 0.6, s)[0], range(1000, 1200))
    assert c == {3: G["SA-G4"].values["planted_k3_slow"]}


@pytest.mark.slow
def test_sa_g4_ms40_sixty_seed_counts():
    v = G["SA-G4"].values
    assert _count(lambda s: O.planted_homogeneous(500, 100, 3, 0.4, s)[0], range(3000, 3060)) == {3: v["homog_k3"]}
    het = lambda s: O.planted_factor_returns(500, 100, 3, 0.6, s)[0]          # noqa: E731
    assert _count(het, range(3000, 3060)) == {3: v["het_plain_k3"]}
    assert _count(het, range(3000, 3060), rescale_bulk=True) == dict(v["het_bulk_counts"])


@pytest.mark.slow
def test_sa_g4_pure_noise_false_positive_rate():
    c = _count(lambda s: O.pure_noise(500, 100, s), range(5000, 5400))
    assert c == dict(G["SA-G4"].values["noise_counts"])
    assert c.get(1, 0) + c.get(2, 0) == 34                                     # MS-40: 34/400


def test_planted_generators_draw_order_and_shapes():
    R, B, F = O.planted_factor_returns(50, 10, 3, 0.6, 9)
    rng = np.random.default_rng(9)
    B2 = rng.standard_normal((10, 3)) * 0.6
    B2[:, 0] = np.abs(B2[:, 0]) + 0.5
    F2 = rng.standard_normal((50, 3))
    E2 = rng.standard_normal((50, 10))
    assert_close(R, F2 @ B2.T + E2, rtol=1e-15, atol=1e-15)
    Rh, Bh = O.planted_homogeneous(50, 10, 3, 0.4, 9)
    assert_close((Bh ** 2).sum(axis=1), 0.4, rtol=1e-14, label="row share")
    assert np.all(Bh[:, 0] > 0.0)


# --------------------------------------------------------------------------------------------- #
# 4. alignment (SA-G5)
# --------------------------------------------------------------------------------------------- #
def test_sa_g5_alignment_recovers_permutation_and_signs(planted77):
    V = planted77[3]["vectors"][:, :3]
    s = G["SA-G5"].setup
    perm, sg = np.array(s["perm"]), np.array(s["signs"])
    a = O.align_eigenvectors(V, V[:, perm] * sg)
    v = G["SA-G5"].values
    assert tuple(a["order"]) == v["order"] and tuple(a["perm"]) == v["perm"] == tuple(perm)
    assert tuple(a["signs"]) == v["aligned_signs"]
    assert_close(a["signs"], sg[a["order"]], rtol=1e-15)
    assert_close(a["aligned"], V, atol=1e-15, label="aligned == previous")
    same = O.align_eigenvectors(V, V)
    assert_close(same["overlaps"], 1.0, atol=1e-14)  # |v.v| of unit eigenvectors: Linux CI 1.7e-15 below 1
    assert tuple(same["order"]) == (0, 1, 2)
    assert_close(same["signs"], 1.0, rtol=1e-15)


def test_alignment_matches_brute_force_on_noisy_vectors():
    rng = np.random.default_rng(31)
    Vp, _ = np.linalg.qr(rng.standard_normal((20, 4)))
    Vn, _ = np.linalg.qr(Vp[:, [3, 1, 0, 2]] * np.array([1, -1, -1, 1]) + 0.05 * rng.standard_normal((20, 4)))
    M = np.abs(Vp.T @ Vn)
    best = max(itertools.permutations(range(4)), key=lambda p: sum(M[j, p[j]] for j in range(4)))
    a = O.align_eigenvectors(Vp, Vn)
    assert tuple(a["order"]) == best
    assert np.all(np.einsum("ij,ij->j", Vp, a["aligned"]) > 0.0)


# --------------------------------------------------------------------------------------------- #
# 5. AR(1) / OU (SA-G7, SA-G8, SA-G9, SA-G16, MS-39)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", G["SA-G7"].setup["cases"])
def test_sa_g7_exact_ou_map_and_round_trip(case):
    kappa, m, sigma = case
    e = O.ou_exact_ar1(kappa, m, sigma)
    dt = 1.0 / 252
    b = math.exp(-kappa * dt)
    assert_close(e["b"], b, rtol=1e-15)
    assert_close(e["a"], m * (1 - b), rtol=1e-13, atol=1e-300)
    assert_close(e["var_zeta"], sigma ** 2 * (1 - b * b) / (2 * kappa), rtol=1e-13, label="naive Var ζ")
    assert_close(e["sigma_eq"], sigma / math.sqrt(2 * kappa), rtol=1e-13, label="σ/√(2κ)")
    v = G["SA-G7"].values[case]
    assert_close((e["b"], e["sigma_eq"]), (v["b"], v["sigma_eq"]), rtol=1e-13, label="stored")
    k2, m2, s2 = O.ar1_to_ou(e["a"], e["b"], e["var_zeta"])
    assert_close((k2, s2), (kappa, sigma), rtol=1e-13, label="round trip κ, σ")
    assert_close(m2, m, rtol=1e-13, atol=1e-15, label="round trip m")


@pytest.mark.parametrize("ddof", [2, 0])
def test_sa_g8_hand_golden(ddof):
    X = np.array(O._X2)
    f = O.ou_from_ar1(X, ddof=ddof)
    v = G["SA-G8"].values
    # independent slope: numpy.polyfit
    b_pf, a_pf = np.polyfit(X[:-1], X[1:], 1)
    assert_close((f["a"], f["b"]), (a_pf, b_pf), rtol=1e-12, label="linregress vs polyfit")
    z = X[1:] - (a_pf + b_pf * X[:-1])
    assert_close(f["var_zeta"], float(z @ z) / (z.size - ddof), rtol=1e-12)
    assert f["code"] == "ok" and f["n"] == 11
    for k in ("a", "b", "kappa", "m", "half_life_bars"):
        assert_close(f[k], v[k], rtol=1e-12, label=k)
    for k in ("var_zeta", "sigma_eq", "s_last"):
        assert_close(f[k], v[f"ddof{ddof}"][k], rtol=1e-12, label=f"{k} ddof {ddof}")
    assert_close(f["kappa"], f["kappa_per_bar"] * 252, rtol=1e-15)
    assert_close(f["half_life_years"], f["half_life_bars"] / 252, rtol=1e-15)
    assert_close(f["sigma"], f["sigma_eq"] * math.sqrt(2 * f["kappa"]), rtol=1e-14)


def test_sa_g9_b_outside_unit_interval_gives_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        f = O.ou_from_ar1(np.array(O._X1))
        hl = O.half_life_sa1(np.array(O._X1))
    assert_close(f["b"], G["SA-G9"].values["b"], rtol=1e-12)
    assert f["code"] == G["SA-G9"].values["code"]
    for k in ("kappa_per_bar", "kappa", "m", "sigma_eq", "sigma", "half_life_bars", "half_life_years", "s_last"):
        assert math.isnan(f[k]), k
    assert math.isfinite(f["a"]) and math.isfinite(f["var_zeta"])
    assert math.isnan(hl)


def test_dx_regression_identity_slope_plus_one_is_b():
    X = np.array(O._X2)
    lr = stats.linregress(X[:-1], np.diff(X))
    a, b, _, _ = O.ar1_fit(X)
    assert_close(lr.slope + 1.0, b, rtol=1e-12)
    assert_close(lr.intercept, a, rtol=1e-12)


def test_sa_g16_t4_recovery():
    X = O.simulate_ou_exact(20000, 25.2, 0.02, 0.5, 20261129)
    f = O.ou_from_ar1(X)
    b = math.exp(-25.2 / 252)
    z = (f["b"] - b) / math.sqrt((1 - b * b) / X.size)
    assert abs(z) < 4.0
    v = G["SA-G16"].values
    assert_close((f["b"], z), (v["recovery_b"], v["recovery_z"]), rtol=1e-9, label="stored recovery")
    assert f"{z:.2f}" == "0.63"


def test_ms39_vectorized_mc_equals_the_reader_loop():
    a = O.ar1_window_bias_mc(reps=150)
    b = O.ar1_window_bias_mc_loop(reps=150)
    for k in a:
        for key in ("mean_bias", "mc_se", "median_kappa", "p_valid", "kendall"):
            assert_close(a[k][key], b[k][key], rtol=1e-11, atol=1e-15, label=f"{k} {key}")


@pytest.mark.slow
def test_ms39_reader_loop_at_4000_reps():
    a, b = O.ar1_window_bias_mc(), O.ar1_window_bias_mc_loop()
    for k in a:
        assert_close(a[k]["mean_bias"], b[k]["mean_bias"], rtol=1e-11)


def test_sa_g16_ms39_bias_table():
    mc = O.ar1_window_bias_mc()
    v = G["SA-G16"].values
    rows = list(mc.values())
    assert_close([r["mean_bias"] for r in rows], v["mean_bias"], rtol=1e-9, label="stored mean bias")
    assert_close([r["median_kappa"] for r in rows], v["median_kappa"], rtol=1e-9, label="stored median κ")
    assert_close([r["p_valid"] for r in rows], v["p_valid"], rtol=1e-15, label="P(b̂ ∈ (0,1))")
    assert_close([r["kendall"] for r in rows], v["kendall"], rtol=1e-14, label="Kendall")
    for r in rows:
        assert_close(r["kendall"], -(1 + 3 * r["b"]) / 60, rtol=1e-15)
        assert r["mean_bias"] < r["kendall"] < 0.0                              # biased down beyond first order
        assert abs(r["mean_bias"] - r["kendall"]) <= 0.25 * abs(r["kendall"])    # contract SA-G16 band
        assert r["median_kappa"] > -math.log(r["b"]) * 252                      # κ̂ biased up
    printed = (("-0.0757", "-0.0650", "25.1", "0.9895"), ("-0.0697", "-0.0619", "40.7", "0.9995"),
               ("-0.0591", "-0.0556", "78.5", "1.0000"))
    for r, (mb, kd, mk, pv) in zip(rows, printed):
        assert (f"{r['mean_bias']:.4f}", f"{r['kendall']:.4f}", f"{r['median_kappa']:.1f}",
                f"{r['p_valid']:.4f}") == (mb, kd, mk, pv)


# --------------------------------------------------------------------------------------------- #
# 6. s-score and bands (SA-G13, SA-G14)
# --------------------------------------------------------------------------------------------- #
def test_sa_g13_single_window_s_score_identity():
    r, f = O.al_window_fixture()
    w = O.s_score_window(r, f)
    lr = stats.linregress(f, r)
    X = np.cumsum(r - (lr.intercept + lr.slope * f))
    assert_close(w["X_T"], 0.0, atol=1e-15, label="X_T = 0")
    ref = O.ou_from_ar1(X)
    assert_close(w["s"], ref["s_last"], rtol=1e-10, label="lstsq vs linregress residuals")
    assert_close(w["s"], w["minus_m_over_sigma_eq"], rtol=1e-12, label="s_T = −m/σ_eq")
    assert_close(w["s"], G["SA-G13"].values["s_T"], rtol=1e-12, label="stored s_T")


def test_rolling_s_score_loop_windows_nan_prefix_and_point_in_time():
    rng = np.random.default_rng(17)
    T, N, W = 140, 3, 30
    F = 0.01 * rng.standard_normal((T, 2))
    R = 0.0002 + F @ np.array([[1.0, 0.5, -0.3], [0.2, -0.8, 1.1]]) + 0.01 * rng.standard_normal((T, N))
    out = O.rolling_s_score_loop(R, F, window=W)
    assert np.all(np.isnan(out["s"][: W - 1])) and np.all(out["codes"][: W - 1] == "")
    assert np.all(np.isfinite(out["b"][W - 1:]))
    for t in (W - 1, 77, T - 1):
        for j in range(N):
            ref = O.s_score_window(R[t - W + 1: t + 1, j], F[t - W + 1: t + 1])
            if ref["code"] == "ok":
                assert_close(out["s"][t, j], ref["s"], rtol=1e-12, label=f"s[{t},{j}]")
            assert_close(out["b"][t, j], ref["b"], rtol=1e-12)
    # future perturbation and appended bars leave earlier rows bit-identical (identity of computation)
    t0 = 90
    R2, F2 = R.copy(), F.copy()
    R2[t0 + 1:] += rng.standard_normal((T - t0 - 1, N))
    F2[t0 + 1:] *= 3.0
    out2 = O.rolling_s_score_loop(R2, F2, window=W)
    np.testing.assert_array_equal(out2["s"][: t0 + 1], out["s"][: t0 + 1])
    out3 = O.rolling_s_score_loop(R[:100], F[:100], window=W)
    np.testing.assert_array_equal(out3["s"], out["s"][:100])


def test_sa_g14_band_state_machine():
    s = np.array(O._BAND_PATH)
    pos = O.band_positions(s, **O.AL_BANDS)
    assert tuple(int(p) for p in pos) == G["SA-G14"].values["positions"]
    assert_close(O.band_positions(s), pos, atol=1e-15, label="defaults = AL preset")
    b = dict(O.AL_BANDS)
    # exact boundary values never trigger
    edge = np.array([b["s_open_long"], b["s_open_short"], -2.0, b["s_close_long"], -0.4, 2.0,
                     b["s_close_short"], 0.7])
    assert tuple(int(p) for p in O.band_positions(edge)) == (0, 0, 1, 1, 0, -1, -1, 0)
    # NaN: NaN position, state kept
    p = O.band_positions(np.array([-2.0, np.nan, -1.0, -0.4]))
    assert p[0] == 1 and math.isnan(p[1]) and p[2] == 1 and p[3] == 0
    # κ filter blocks opening only
    k = np.array([1.0, 9.0, 1.0, 1.0])
    p = O.band_positions(np.array([-2.0, -2.0, -2.0, 0.0]), kappa=k, kappa_min=O.AL_KAPPA_MIN)
    assert tuple(p) == (0, 1, 1, 0)
    assert_close(O.AL_KAPPA_MIN, 8.4, rtol=1e-15)
    # 2-D input runs column by column
    S2 = np.column_stack([s, -s])
    P2 = O.band_positions(S2)
    assert_close(P2[:, 0], pos, atol=1e-15)
    assert_close(P2[:, 1], O.band_positions(-s), atol=1e-15)


# --------------------------------------------------------------------------------------------- #
# 7. frozen legacy arithmetic (SA-G10, SA-G11, SA-G12) and the EG gate (SA-G15)
# --------------------------------------------------------------------------------------------- #
FIXTURES = {"walks": O.walks_fixture, "coint_level100": O.coint_level100_fixture,
            "high_level2000": O.high_level2000_fixture}


def _live_is_legacy(func, marker: str) -> bool:
    return marker in inspect.getsource(func)


def test_frozen_legacy_ols_equals_the_7d54a27_function_on_walks():
    """Contract §1.4 row "frozen legacy OLS vs the 7d54a27 ols_hedge_ratio on the walks fixture (proves the
    copy)": rtol 1e-15 against the live function while it is still the legacy lstsq arithmetic (G0 → G5a);
    after the EC7 re-routing the live function is held to the SA-G10 band instead, and the copy stays
    proven by the G0 measurement ``LEGACY_7D54A27`` (next test)."""
    from dlab.statarb import hedge_ratios as hr

    y, x = O.walks_fixture()
    leg = O.legacy_ols_hedge_ratio(y, x)
    live = hr.ols_hedge_ratio(y, x, cointegration_test=False)
    if _live_is_legacy(hr.ols_hedge_ratio, "np.linalg.lstsq(X, y, rcond=None)"):
        rtol, atol = 1e-15, 0.0                                      # §1.4 row: proves the copy
    else:
        rtol, atol = 1e-12, 1e-13 * float(np.max(np.abs(y)))        # SA-G10 band after the re-routing
    for k in ("alpha", "beta", "r2", "beta_se"):
        assert_close(getattr(live, k), leg[k], rtol=rtol, atol=atol, label=k)
    assert_close(live.residuals, leg["residuals"], rtol=rtol, atol=max(atol, 1e-300), label="residuals")


@pytest.mark.parametrize("name", list(FIXTURES))
def test_frozen_legacy_copies_reproduce_the_g0_measurement(name):
    y, x = FIXTURES[name]()
    v = O.LEGACY_7D54A27[name]
    lev = 1e-13 * v["max_abs_y"]
    assert_close(float(np.max(np.abs(y))), v["max_abs_y"], rtol=1e-15)
    leg = O.legacy_ols_hedge_ratio(y, x)
    assert_close(leg["alpha"], v["alpha"], rtol=XV, atol=lev, label="alpha")
    assert_close(leg["beta"], v["beta"], rtol=XV, atol=lev / v["max_abs_y"], label="beta")
    for k in ("r2", "beta_se"):
        assert_close(leg[k], v[k], rtol=XV, label=k)
    assert_close(float(leg["residuals"] @ leg["residuals"]), v["resid_ss"], rtol=XV, label="Σ resid²")
    assert_close((leg["residuals"][0], leg["residuals"][-1]), (v["resid_first"], v["resid_last"]), atol=lev)
    for L in (0, 1, 3):
        stat = O.legacy_engle_granger_stat(leg["residuals"], L)
        assert_close(stat, v[f"eg_lag{L}"], rtol=XV, label=f"EG lag {L}")
        assert_close(stat, E.adf_regression(leg["residuals"], L, "n")["stat"], rtol=1e-12, label="vs P6 ADF")
    hl = O.legacy_half_life(leg["residuals"])
    if math.isinf(v["half_life"]):
        assert hl == math.inf
    else:
        assert_close(hl, v["half_life"], rtol=XV)
    n = y.size
    for w in (8, 60, 250):
        ro = O.legacy_rolling_ols(y, x, window=w)
        assert ro["window"] == w and int(np.isnan(ro["beta"]).sum()) == v[f"roll{w}_n_nan"] == w - 1
        idx = [w - 1, (w - 1 + n - 1) // 2, n - 1]
        assert_close(ro["beta"][idx], v[f"roll{w}_beta"], rtol=XV, label=f"rolling β w {w}")
        assert_close(ro["alpha"][idx], v[f"roll{w}_alpha"], rtol=XV, atol=lev, label=f"rolling α w {w}")


def test_frozen_legacy_rolling_and_half_life_equal_the_live_functions():
    from dlab.statarb import hedge_ratios as hr

    y, x = O.coint_level100_fixture()
    roll_legacy = _live_is_legacy(hr.rolling_ols, "vx = ((xs - xm) ** 2).sum()")
    for w in (8, 60, 250):
        a, b = O.legacy_rolling_ols(y, x, w), hr.rolling_ols(y, x, window=w)
        assert np.array_equal(np.isnan(a["beta"]), np.isnan(b["beta"]))
        m = ~np.isnan(a["beta"])
        if roll_legacy:
            assert_close(a["beta"][m], b["beta"][m], rtol=1e-15, atol=1e-300)
            assert_close(a["alpha"][m], b["alpha"][m], rtol=1e-15, atol=1e-300)
        else:                                               # SA-G11 band after the EC7 re-routing
            scale = 1e-13 * (np.max(np.abs(y)) + np.abs(a["beta"][m]) * np.max(np.abs(x)))
            assert_close(b["beta"][m], a["beta"][m], rtol=1e-10, atol=float(np.max(scale)))
    resid = O.legacy_ols_hedge_ratio(y, x)["residuals"]
    assert_close(O.legacy_half_life(resid), hr.half_life(resid), rtol=1e-12)


def test_frozen_legacy_input_rules():
    y, x = O.walks_fixture(20)
    with pytest.raises(ValueError):
        O.legacy_ols_hedge_ratio(y[:7], x[:7])
    with pytest.raises(ValueError):
        O.legacy_rolling_ols(y, x, window=7)
    xc = x.copy()
    xc[:10] = 5.0
    ro = O.legacy_rolling_ols(y, xc, window=8)
    assert math.isnan(ro["beta"][8]) and math.isfinite(ro["beta"][19])


def test_sa_g12_half_life_rules():
    v = G["SA-G12"].values
    X2 = np.array(O._X2)
    assert_close(O.half_life_sa1(X2), v["half_life_X2"], rtol=1e-12)
    assert_close(O.legacy_half_life(X2), v["half_life_X2"], rtol=1e-12, label="legacy = SA1 for 0 < b < 1")
    y, x = O.walks_fixture()
    resid = O.legacy_ols_hedge_ratio(y, x)["residuals"]
    X = O.explosive_ar1_fixture()
    assert stats.linregress(X[:-1], X[1:]).slope > 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert O.half_life_sa1(resid) == v["walks_half_life"] == O.legacy_half_life(resid) == math.inf
        assert O.half_life_sa1(X) == v["explosive_half_life"] == O.legacy_half_life(X) == math.inf
        assert math.isnan(O.half_life_sa1(np.array(O._X1)))                     # b_AR < 0
        assert math.isnan(O.half_life_sa1(np.array([0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])))
    with np.errstate(invalid="ignore"):
        assert math.isnan(O.legacy_half_life(np.array(O._X1)))                 # the legacy defect (warns)
    resid = O.legacy_ols_hedge_ratio(*O.coint_level100_fixture())["residuals"]
    assert_close(O.half_life_sa1(resid), O.legacy_half_life(resid), rtol=1e-12, label="cointegrated fixture")


def test_sa_g15_engle_granger_gate():
    v = G["SA-G15"].values
    g1 = O.eg_gate_reference(*O.coint_level100_fixture())
    g0 = O.eg_gate_reference(*O.walks_fixture())
    assert g1["tradeable"] is v["coint_tradeable"] and g0["tradeable"] is v["walks_tradeable"]
    assert g1["point_in_time"] is False and g1["usedlag"] == 0 == g0["usedlag"]
    assert_close((g0["stat"], g1["stat"]), (v["walks_stat_aic"], v["coint_stat_aic"]), rtol=XV)
    assert g1["stat"] < g1["crit"]["1%"] and g0["stat"] > g0["crit"]["10%"]
    y, x = O.walks_fixture()
    stat = O.legacy_engle_granger_stat(O.legacy_ols_hedge_ratio(y, x)["residuals"], 1)
    assert_close(stat, v["walks_legacy_eg_stat_lag1"], rtol=XV)
    assert f"{stat:.4f}" == "0.3705"


# --------------------------------------------------------------------------------------------- #
# 8. Kalman loop and the drifting-β pair (SA-G19)
# --------------------------------------------------------------------------------------------- #
def test_kalman_with_zero_q_is_the_bayesian_least_squares_posterior():
    y, x, _ = O.drifting_beta_pair(300, 4, beta0=1.0, beta1=1.0)
    n0, p0 = 40, 50.0
    kf = O.kalman_loop(y, x, q_scale=0.0, n_init=n0, p0_scale=p0)
    R = kf["R"]
    H = np.column_stack([np.ones(y.size - n0), x[n0:]])
    P0inv = np.eye(2) / (p0 * R)
    A = P0inv + H.T @ H / R
    theta = np.linalg.solve(A, P0inv @ np.array([kf["alpha0"], kf["beta0"]]) + H.T @ y[n0:] / R)
    assert_close((kf["alpha"][-1], kf["beta"][-1]), theta, rtol=1e-9, label="posterior mean")
    # burn-in initialization by hand
    dy, dx = np.diff(y[:n0]), np.diff(x[:n0])
    b0 = float(dx @ dy / (dx @ dx))
    assert_close(kf["beta0"], b0, rtol=1e-14)
    assert_close(R, 0.5 * np.var(dy - b0 * dx, ddof=1), rtol=1e-14)
    assert_close(kf["alpha0"], y[:n0].mean() - b0 * x[:n0].mean(), rtol=1e-12, atol=1e-14)


def test_kalman_point_in_time_missing_and_prefix():
    y, x, _ = O.drifting_beta_pair(400, 8)
    kf = O.kalman_loop(y, x)
    assert np.all(np.isnan(kf["beta"][:60])) and np.all(np.isfinite(kf["beta"][60:]))
    assert_close(kf["beta_pred"][61:], kf["beta"][60:-1], rtol=1e-15, label="β_pred[t+1] = β[t]")
    pre = O.kalman_loop(y[:250], x[:250])
    np.testing.assert_array_equal(pre["beta"], kf["beta"][:250])
    y2 = y.copy()
    y2[100] = np.nan
    km = O.kalman_loop(y2, x)
    np.testing.assert_array_equal(km["beta"][100], km["beta_pred"][100])      # predict-only step
    assert math.isnan(km["innovations"][100])
    np.testing.assert_array_equal(km["beta"][:100], kf["beta"][:100])
    with pytest.raises(ValueError):
        O.kalman_loop(np.full(100, 1.0), np.arange(100.0))                    # degenerate burn-in R


def test_kalman_loop_matches_the_documented_library_recursion():
    """Cross-check that the loop implements the documented ``KalmanHedgeRatio`` recursion (contract SA-G19:
    Kalman vs oracle rtol 1e-10); the oracle's own validity is the posterior test above."""
    from dlab.statarb import KalmanHedgeRatio

    y, x, _ = O.drifting_beta_pair()
    lib = KalmanHedgeRatio(q_scale=1e-5, n_init=60).fit(y, x)
    kf = O.kalman_loop(y, x)
    m = ~np.isnan(lib["beta"])
    assert np.array_equal(m, ~np.isnan(kf["beta"]))
    assert_close(kf["beta"][m], lib["beta"][m], rtol=1e-10, label="β")
    assert_close(kf["innovation_var"][m], lib["innovation_var"][m], rtol=1e-10, label="S_t")


def test_sa_g19_drifting_pair_tracking_order():
    y, x, bt = O.drifting_beta_pair()
    rng = np.random.default_rng(20261129)
    x_ref = 100.0 + np.cumsum(rng.standard_normal(1500))
    assert_close(x, x_ref, rtol=1e-15)
    assert_close(bt[[0, -1]], (0.8, 1.3), rtol=1e-15)
    assert_close(np.diff(bt), 0.5 / 1499, rtol=1e-9)
    assert x.min() > 0.0
    kf = O.kalman_loop(y, x)
    ro = O.legacy_rolling_ols(y, x, 60)
    st = O.legacy_ols_hedge_ratio(y, x)
    r = (O.tracking_rmse(kf["beta"], bt, 60), O.tracking_rmse(ro["beta"], bt, 60),
         O.tracking_rmse(st["beta"], bt, 60))
    assert r[0] < r[1] < r[2]
    v = G["SA-G19"].values
    assert_close(r, (v["rmse_kalman"], v["rmse_rolling_ols_60"], v["rmse_static_ols"]), rtol=1e-9)
    assert_close(O.tracking_rmse([1.0, 2.0, 3.0], [1.0, 1.0, 1.0], 1), math.sqrt(2.5), rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# 9. the golden index
# --------------------------------------------------------------------------------------------- #
DOMAIN_IDS = ("SA-G1", "SA-G2", "SA-G3", "SA-G4", "SA-G5", "SA-G6", "SA-G7", "SA-G8", "SA-G9", "SA-G10",
              "SA-G11", "SA-G12", "SA-G13", "SA-G14", "SA-G15", "SA-G16", "SA-G19", "BBP")
LABELS = ("[own]", "[spec✓", "[errata-fix]")


def test_every_domain_id_is_indexed_with_a_label():
    assert tuple(G) == DOMAIN_IDS
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values and g.where and g.setup, gid
    assert {"MS-39", "MS-40"} <= {e for g in G.values() for e in g.errata}


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.M))
    for gid, g in G.items():
        assert set(g.errata) <= headings, (gid, set(g.errata) - headings)
    assert "`MC15` (§3.11)" in text                                              # the verified-claims row


def test_golden_mappings_are_read_only():
    with pytest.raises(TypeError):
        G["SA-G8"].values["a"] = 0.0                                            # type: ignore[index]
    with pytest.raises(TypeError):
        G["SA-G8"].values["ddof2"]["s_last"] = 0.0                              # type: ignore[index]
    with pytest.raises(TypeError):
        O.LEGACY_7D54A27["walks"]["beta"] = 0.0                                 # type: ignore[index]
    with pytest.raises(TypeError):
        O.AL_BANDS["s_open_long"] = 0.0                                         # type: ignore[index]


@pytest.mark.parametrize("value,printed", [
    (G["SA-G2"].values["mu_Q_raw_svd"][0], "-0.43392969"),
    (G["SA-G2"].values["mu_Q_raw_svd"][1], "-0.09636708"),
    (G["SA-G2"].values["mu_Q_raw_svd"][2], "-0.12772678"),
    (G["SA-G3"].values[(100, 500)][1], "2.094427191000"),
    (G["SA-G3"].values[(100, 500)][0], "0.305572809000"),
    (G["SA-G3"].values[(100, 252)][1], "2.656706973523"),
    (G["SA-G3"].values[(100, 252)][0], "0.136943820128"),
    (G["SA-G3"].values[(50, 60)][1], "3.659075191684"),
    (G["SA-G3"].values[(50, 60)][0], "0.007591474983"),
    (G["SA-G3"].values[(500, 1000)][1], "2.914213562373"),
    (G["SA-G3"].values[(500, 1000)][0], "0.085786437627"),
    (G["SA-G3"].values[(100, 1000)][1], "1.732455532034"),
    (G["SA-G3"].values[(100, 1000)][0], "0.467544467966"),
    (G["SA-G6"].values["cosines"][0], "0.99867"),
    (G["SA-G6"].values["cosines"][1], "0.99692"),
    (G["SA-G6"].values["cosines"][2], "0.99577"),
    (G["SA-G7"].values[(8.4, 0.0, 0.3)]["b"], "0.967216100482006"),
    (G["SA-G7"].values[(8.4, 0.0, 0.3)]["sigma_eq"], "0.073192505471140"),
    (G["SA-G7"].values[(25.2, 0.02, 0.5)]["b"], "0.904837418035960"),
    (G["SA-G7"].values[(25.2, 0.02, 0.5)]["sigma_eq"], "0.070429521227376"),
    (G["SA-G8"].values["a"], "0.831076343806803"),
    (G["SA-G8"].values["b"], "0.278758763957414"),
    (G["SA-G8"].values["kappa"], "321.906946157011"),
    (G["SA-G8"].values["m"], "1.152286228622862"),
    (G["SA-G8"].values["half_life_bars"], "0.542619820996"),
    (G["SA-G8"].values["ddof2"]["var_zeta"], "0.053825882166248"),
    (G["SA-G8"].values["ddof2"]["sigma_eq"], "0.241580008428301"),
    (G["SA-G8"].values["ddof2"]["s_last"], "-0.216434418406688"),
    (G["SA-G8"].values["ddof0"]["var_zeta"], "0.044039358136021"),
    (G["SA-G8"].values["ddof0"]["sigma_eq"], "0.218517339492974"),
    (G["SA-G8"].values["ddof0"]["s_last"], "-0.239277252524591"),
    (G["SA-G9"].values["b"], "-0.661896243291592"),
    (G["SA-G13"].values["s_T"], "1.099369023588"),
    (G["BBP"].values[(20.0, 0.1)], "20.105263157895"),
])
def test_contract_printed_digits_agree_at_their_precision(value, printed):
    """Documentation only: the contract's printed digits (§6.2, Appendix A) round from the oracle's values."""
    decimals = len(printed.split(".")[1])
    assert f"{value:.{decimals}f}" == printed
