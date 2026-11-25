"""Self-test of the Phase 6 econometrics oracle ``dlab.tests._p6_oracle.econ`` (contract §1.4; sub-gate
G0-econ).

The oracle is the golden source for B1 (``dlab.econometrics.regression`` / ``covariance``), B2
(``timeseries_tests`` and the statarb Engle-Granger delegation) and B5's HAC helpers, so it is validated
here without reference to the code it will judge:

1. independence: the module imports only numpy / scipy / stdlib and the repository's earlier test
   oracles (an AST scan, itself checked on synthetic sources);
2. the contract §1.4 rows of this domain: G-OLS loop vs matrix forms for every covariance type and
   NW(L = 0) = HC0, rtol 1e-12; MacKinnon self-consistency p(τ∞(level)) = level for every embedded
   (regression, N), atol 2e-4 (plus the Φ-argument jump at τ* ≤ 0.0116); the AST scan;
3. second routes for every other quantity, written here: long-run covariance (matrix vs double loop, the
   lrv(x0 − x1) identity, the HAC meat), VIF (aux regressions vs the inverse correlation matrix), the
   condition numbers (eigenvalues vs SVD), partial R² (restricted SSR vs t²/(t² + df)), Wald (= t² for one
   restriction), sample / EWMA covariance (np.cov; diagonal = univariate EWMA; polarization for the
   off-diagonal), the PSD clip (exact eigen-structure of the contract matrix), the NW / SW / Schwert lag
   rules (exact integers vs the floating formulas), ADF (Frisch-Waugh-Lovell t of ρ; common-sample
   autolag), Engle-Granger, KPSS (loop and long-run-variance routes; HFO lags), Ljung-Box (two forms),
   ARCH-LM (lstsq, normal equations and the ``ols_matrix`` R²), Levinson-Durbin vs the Toeplitz solve,
   the AR(2) closed-form ACF, and the ERRATA ME-11 λ-form ``node_violation`` (exact injections and
   put-call parity identities);
4. Monte Carlo validation of the embedded MacKinnon surfaces, including (ct, N = 2), which no contract
   reader validated: 20k-rep non-slow version (|p − p_MC| ≤ 0.012 on τ ∈ [−4.5, 1], the contract §3.2
   non-slow band; critical values inside the Bonferroni binomial band of the MC quantiles) and a 200k
   @slow quantile version; the KPSS table tails;
5. the golden index: every id present, ERRATA ids exist in specs/ERRATA.md, printed contract digits agree at
   their printed precision (documentation, contract §13.4), stored values agree with the recomputation
   (rtol 1e-11, so the stored numpy 2.5.5 / scipy 1.18.1 values also hold on the numpy 1.26.4 / scipy 1.11.4
   floor; measured cross-venv spread ≤ 2.4e-14 relative).

Measured runtimes (numpy 2.5.5, machine shared with other runs): the non-slow file ≈ 6.7 s; the slowest
non-slow test (MC, one N = 2 table) ≈ 0.9 s; the @slow MC quantile test 3.9–10.5 s per table (≈ 33 s).

Sources: Phase 6 interface contract §0.3 EC1–EC10, §1.1, §1.4, §2.1–§2.4, §3.1–§3.2, §10.4, §13.4, Appendix
A, Appendix B; ERRATA ME-11, RV-06, RV-20, the MS stale-claims clarification (MacKinnon 1991).
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys
from decimal import Decimal
from types import MappingProxyType

import numpy as np
import pytest
from scipy import stats

from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z, independent_seeds
from dlab.tests._p6_oracle import econ as O

ORACLE = pathlib.Path(O.__file__)
REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
#: stored (numpy 2.5.5 / scipy 1.18.1) value vs a recomputation on either venv (contract §1.4)
XVENV = 1e-11
TABLES = tuple(O.MACKINNON_1994)


def _printed(s: str) -> tuple[float, float]:
    """(value, half a unit in the last printed place) of a contract-printed number."""
    d = Decimal(s)
    return float(d), 0.5 * 10.0 ** d.as_tuple().exponent


def _assert_printed(value, printed, label):
    if isinstance(printed, str):
        v, tol = _printed(printed)
        assert_close(value, v, atol=tol * (1 + 1e-9), label=label)
    else:
        for i, (a, s) in enumerate(zip(value, printed, strict=True)):
            _assert_printed(a, s, f"{label}[{i}]")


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
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.econometrics import x\n"
           "from . import garch\nimport dlab.statarb.hedge_ratios\nfrom dlab.tests._p5_oracle import bs\n"
           "import statsmodels.api\nfrom dlab.tests._helpers import assert_close\n")
    assert _bad_imports(src) == [".", "dlab.econometrics", "dlab.statarb.hedge_ratios",
                                 "dlab.tests._helpers", "statsmodels.api"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    """Contract §1.4 row: the oracle never imports dlab beyond the listed oracles (AST scan; exact)."""
    bad = _bad_imports(ORACLE.read_text(encoding="utf-8"))
    assert bad == [], f"_p6_oracle/econ.py imports {bad}"


def test_oracle_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert missing == []


# --------------------------------------------------------------------------------------------- #
# 2. OLS: loop vs matrix, covariance types, diagnostics
# --------------------------------------------------------------------------------------------- #
OLS = O.fixture_ols()
Y, X, GROUPS = OLS["y"], OLS["X"], OLS["groups"]
COV_CASES = {
    "classical": {}, "HC0": {"cov": "HC0"}, "HC1": {"cov": "HC1"},
    "NW1": {"cov": "HAC", "lags": 1}, "NW2": {"cov": "HAC", "lags": 2}, "NW3": {"cov": "HAC", "lags": 3},
    "NW2_uniform": {"cov": "HAC", "lags": 2, "kernel": "uniform"},
    "NW2_small_sample": {"cov": "HAC", "lags": 2, "small_sample": True},
    "NW_default": {"cov": "HAC"}, "NW_overlap5": {"cov": "HAC", "overlap": 5},
    "CR0": {"cov": "cluster", "groups": GROUPS, "small_sample": False},
    "CR1": {"cov": "cluster", "groups": GROUPS},
}


@pytest.mark.parametrize("case", sorted(COV_CASES))
def test_ols_loop_equals_matrix_form(case):
    """Contract §1.4 row G-OLS: loop vs matrix forms for every covariance type, rtol 1e-12 (measured
    ≤ 6e-15)."""
    kw = COV_CASES[case]
    a, b = O.ols_loop(Y, X, **kw), O.ols_matrix(Y, X, **kw)
    for key in ("params", "resid", "fitted"):
        assert_close(a[key], b[key], rtol=1e-12, atol=1e-15, label=f"{case} {key}")
    scale = float(np.max(np.abs(b["cov"])))
    assert_close(a["cov"], b["cov"], atol=1e-12 * scale, label=f"{case} cov")
    fin = np.isfinite(b["bse"])
    assert np.array_equal(fin, np.isfinite(a["bse"])) and np.array_equal(fin, np.diag(b["cov"]) >= 0.0)
    assert_close(a["bse"][fin], b["bse"][fin], rtol=1e-12, label=f"{case} bse")
    for key in ("ssr", "r2", "r2_adj"):
        assert_close(a[key], b[key], rtol=1e-12, label=f"{case} {key}")
    assert (a["nobs"], a["k"], a["df_resid"], a["lags"], a["small_sample"]) == \
        (b["nobs"], b["k"], b["df_resid"], b["lags"], b["small_sample"])


def test_nw_lag0_is_hc0_and_kernels_agree_at_lag0():
    """Contract §2.4 identity row: NW(L = 0) = HC0; uniform = Bartlett at L = 0."""
    hc0 = O.ols_loop(Y, X, cov="HC0")["cov"]
    scale = float(np.max(np.abs(hc0)))
    for kernel in O.KERNELS:
        for form in (O.ols_loop, O.ols_matrix):
            nw0 = form(Y, X, cov="HAC", lags=0, kernel=kernel)["cov"]
            assert_close(nw0, hc0, atol=1e-12 * scale, label=f"NW(0) {kernel} {form.__name__}")


def test_ols_covariance_conventions():
    """EC3: HC1 = n/(n − k) HC0; small_sample HAC = n/(n − k) HAC; CR1 = G/(G − 1)(n − 1)/(n − k) CR0;
    defaults (HAC lag NW94 = 2 at n 20, overlap 5 → 4; cluster small_sample True); p-value laws."""
    n, k = X.shape
    hc0, hc1 = O.ols_matrix(Y, X, cov="HC0"), O.ols_matrix(Y, X, cov="HC1")
    assert_close(hc1["cov"], hc0["cov"] * n / (n - k), rtol=1e-13, atol=1e-18, label="HC1")
    nw, nws = (O.ols_matrix(Y, X, cov="HAC", lags=2, small_sample=s) for s in (False, True))
    assert_close(nws["cov"], nw["cov"] * n / (n - k), rtol=1e-13, atol=1e-18, label="HAC small sample")
    cr0 = O.ols_matrix(Y, X, cov="cluster", groups=GROUPS, small_sample=False)
    cr1 = O.ols_matrix(Y, X, cov="cluster", groups=GROUPS)
    assert cr1["small_sample"] is True and cr0["small_sample"] is False and cr1["n_groups"] == 5
    assert_close(cr1["cov"], cr0["cov"] * 5 / 4 * (n - 1) / (n - k), rtol=1e-13, atol=1e-18, label="CR1")
    assert O.ols_matrix(Y, X, cov="HAC")["lags"] == 2
    assert O.ols_matrix(Y, X, cov="HAC", overlap=5)["lags"] == 4
    assert O.ols_matrix(Y, X, cov="HAC", lags=7, overlap=5)["lags"] == 7
    assert O.ols_matrix(Y, X, cov="HAC")["small_sample"] is False
    cl = O.ols_matrix(Y, X)
    assert cl["pvalue_dist"] == "t" and nw["pvalue_dist"] == "normal"
    assert_close(cl["pvalues"], 2 * stats.t.sf(np.abs(cl["tvalues"]), n - k), rtol=1e-12, label="t p")
    assert_close(nw["pvalues"], 2 * stats.norm.sf(np.abs(nw["tvalues"])), rtol=1e-12, label="normal p")
    assert O.ols_matrix(Y, X, cov="HAC", lags=2, use_t=True)["pvalue_dist"] == "t"


def test_uniform_hac_can_be_non_psd_and_gives_nan_standard_errors():
    """EC4: a uniform-kernel HAC is reported as computed, never floored. On G-OLS at L 2 two variances are
    negative, so their SEs, t and p are NaN (without a RuntimeWarning); Bartlett stays PSD."""
    u = O.ols_matrix(Y, X, cov="HAC", lags=2, kernel="uniform")
    assert int(np.sum(np.diag(u["cov"]) < 0.0)) == 2
    assert np.all(np.isnan(u["bse"][:2])) and np.all(np.isnan(u["pvalues"][:2]))
    assert np.isfinite(u["bse"][2]) and np.isfinite(u["pvalues"][2])
    assert np.linalg.eigvalsh(O.ols_matrix(Y, X, cov="HAC", lags=2)["cov"])[0] > 0.0


def test_ols_hac_meat_is_n_times_the_long_run_covariance_of_the_scores():
    """EC4: the O(n²) double-loop meat equals n·long_run_cov(x_t e_t, L, demean=False) (both kernels)."""
    u = O.ols_matrix(Y, X)["resid"]
    for kernel in O.KERNELS:
        for L in (0, 1, 3, 7):
            S = O.hac_meat_loop(X, u, L, kernel)
            lr = len(u) * O.long_run_cov(X * u[:, None], L, kernel=kernel, demean=False)
            assert_close(S, lr, atol=1e-13 * float(np.max(np.abs(S))), label=f"meat {kernel} L {L}")


def test_r2_centred_with_constant_and_uncentred_without():
    """statsmodels' rule: centred R² when X holds a constant column, uncentred (y'y) otherwise."""
    with_c = O.ols_matrix(Y, X)
    tss = float(np.sum((Y - Y.mean()) ** 2))
    assert_close(with_c["r2"], 1 - with_c["ssr"] / tss, rtol=1e-14, label="centred")
    no_c = O.ols_matrix(Y, X[:, 1:])
    assert_close(no_c["r2"], 1 - no_c["ssr"] / float(Y @ Y), rtol=1e-14, label="uncentred")
    assert_close(no_c["r2_adj"], 1 - 20 / 18 * (1 - no_c["r2"]), rtol=1e-14, label="uncentred adj")
    assert O.has_constant(X) and not O.has_constant(X[:, 1:])


def test_vif_condition_partial_r2_and_wald_by_second_routes():
    """VIF: aux regressions = diag of the inverse correlation matrix; condition numbers: eigenvalues of X'X
    = singular values of X; partial R²: restricted SSR = t²/(t² + df) (contract identity 1e-15; measured
    1.4e-15 relative); one-restriction Wald = t²."""
    assert_close(O.vif(X), O.vif_corr(X), rtol=1e-12, label="vif routes")
    sv = np.linalg.svd(X, compute_uv=False)
    assert_close(O.condition_number(X)["raw"], sv.max() / sv.min(), rtol=1e-12, label="raw cond")
    Xs = X / np.sqrt(np.sum(X * X, axis=0))
    ev = np.linalg.eigvalsh(Xs.T @ Xs)
    assert_close(O.condition_number(X)["belsley"], math.sqrt(ev.max() / ev.min()), rtol=1e-11,
                 label="belsley cond")
    assert_close(O.partial_r2(Y, X), O.partial_r2_t(Y, X), rtol=1e-14, label="partial R2 identity")
    res = O.ols_matrix(Y, X)
    for j in range(3):
        R = np.zeros((1, 3))
        R[0, j] = 1.0
        w = O.wald(res["params"], res["cov"], R)
        assert w["df"] == 1
        assert_close(w["statistic"], res["tvalues"][j] ** 2, rtol=1e-12, label=f"wald = t^2 [{j}]")
    w = O.wald(res["params"], res["cov"], [[0, 1, 0], [0, 0, 1]], [0.5, -0.3])
    d = np.array([res["params"][1] - 0.5, res["params"][2] + 0.3])
    V = res["cov"][1:, 1:]
    assert_close(w["statistic"], float(d @ np.linalg.inv(V) @ d), rtol=1e-12, label="joint wald")
    assert w["df"] == 2
    assert_close(w["pvalue"], math.exp(-w["statistic"] / 2), rtol=1e-12, label="chi2_2 sf")


# --------------------------------------------------------------------------------------------- #
# 3. lag rules, long-run covariance, covariance substrate
# --------------------------------------------------------------------------------------------- #
def test_lag_rules_exact_table_and_float_formula():
    """G-NWLAGS (exact ints); exact integer rules vs the literal floating formulas for n ≤ 20000: equal
    except SW at n = (4m)³, where the float form returns 3m − 1."""
    g = G["G-NWLAGS"]
    for rule in ("nw1994", "sw", "schwert"):
        assert tuple(O.nw_lags(n, rule) for n in g.setup["n"]) == g.values[rule]
    mism = {rule: [n for n in range(1, 20001) if O.nw_lags(n, rule) != O.nw_lags_float(n, rule)]
            for rule in ("nw1994", "sw", "schwert")}
    assert mism == {"nw1994": [], "sw": list(g.values["sw_float_mismatch_n_le_20000"]), "schwert": []}
    for m in (1, 2, 3, 4, 5, 6):
        n = (4 * m) ** 3
        assert (O.nw_lags(n, "sw"), O.nw_lags_float(n, "sw")) == (3 * m, 3 * m - 1)
    assert O.nw_lags(100, "nw1994") == 4 and O.nw_lags(100, "schwert") == 12


def test_long_run_cov_matrix_equals_double_loop():
    R = O.fixture_cov_panel()
    for kernel in O.KERNELS:
        for demean in (True, False):
            for L in (0, 1, 3, 10):
                a = O.long_run_cov(R, L, kernel=kernel, demean=demean)
                b = O.long_run_cov_loop(R, L, kernel=kernel, demean=demean)
                assert_close(a, b, atol=1e-12 * float(np.max(np.abs(a))), label=f"{kernel} {demean} {L}")
                x = R[:, 2]
                assert_close(O.long_run_cov(x, L, kernel=kernel, demean=demean),
                             O.long_run_cov_loop(x, L, kernel=kernel, demean=demean), rtol=1e-12,
                             label=f"1-D {kernel} {demean} {L}")
    assert isinstance(O.long_run_cov(R[:, 0], 2), float)


def test_long_run_variance_identity_and_uniform_non_psd():
    """G-COV: lrv(x0 − x1) = Ω00 + Ω11 − 2Ω01 (Bartlett L 3); the uniform kernel can be negative
    (an alternating series: Γ0 + 2Γ1 < 0) while Bartlett stays ≥ 0 (contract §2.4 'not PSD' row)."""
    R = O.fixture_cov_panel()
    Om = O.long_run_cov(R, 3)
    assert_close(O.long_run_cov(R[:, 0] - R[:, 1], 3), Om[0, 0] + Om[1, 1] - 2 * Om[0, 1], rtol=1e-12,
                 label="lrv identity")
    z = (-1.0) ** np.arange(20) + 0.1 * np.sin(np.arange(20))
    assert O.long_run_cov(z, 1, kernel="uniform") < 0.0 < O.long_run_cov(z, 1, kernel="bartlett")
    Z = np.column_stack([z, 0.5 * z + 0.2 * np.cos(np.arange(20))])
    assert np.linalg.eigvalsh(O.long_run_cov(Z, 1, kernel="uniform"))[0] < 0.0
    assert np.linalg.eigvalsh(O.long_run_cov(Z, 1, kernel="bartlett"))[0] > 0.0


def test_backcast_weights_closed_form():
    for n in (1, 5, 75, 200):
        w = O.backcast_weights(n)
        m = min(75, n)
        assert w.shape == (m,)
        expected = (1 - 0.94) * 0.94 ** np.arange(m) / (1 - 0.94 ** m)
        assert_close(w, expected, rtol=1e-13, label=f"weights n {n}")


def test_sample_cov_and_info():
    """MK.C02: the loop sample covariance = np.cov; info rank / min_eig / cond from eigenvalues; constant
    and duplicate columns named; T < N flagged."""
    R = O.fixture_cov_panel()
    S = O.sample_cov(R)
    assert_close(S, np.cov(R.T, ddof=1), atol=1e-15 * float(np.max(np.abs(S))), label="np.cov")
    assert_close(O.sample_cov(R, ddof=0), np.cov(R.T, ddof=0), atol=1e-19, label="ddof 0")
    info = O.sample_cov_info(R)
    ev = np.linalg.eigvalsh(np.cov(R.T))
    assert (info["T"], info["N"], info["t_lt_n"], info["rank"]) == (30, 3, False, 3)
    assert_close([info["min_eig"], info["cond"]], [ev[0], ev[-1] / ev[0]], rtol=1e-10, label="eig info")
    assert info["constant_columns"] == () and info["duplicate_columns"] == ()
    Xbad = np.column_stack([R, np.full(30, 0.01), R[:, 1]])
    bad = O.sample_cov_info(Xbad)
    assert bad["constant_columns"] == (3,) and bad["duplicate_columns"] == ((1, 4),)
    assert bad["rank"] == 3 and bad["cond"] > 1e12          # numerically singular (inf when λmin <= 0)
    short = O.sample_cov_info(R[:2])
    assert short["t_lt_n"] is True and short["rank"] == 1
    corr, sd = O.cov_to_corr(S)
    assert_close(corr, np.corrcoef(R.T), rtol=1e-12, atol=1e-15, label="corr")
    assert_close(sd, R.std(axis=0, ddof=1), rtol=1e-12, label="sd")


def test_ewma_cov_diagonal_and_polarization():
    """The EWMA covariance diagonal equals the univariate EWMA variance; off-diagonals equal the
    polarization (var(x0 + x1) − var(x0 − x1))/4 (the recursion and the backcast are linear)."""
    R = O.fixture_cov_panel()
    E = O.ewma_cov(R)
    assert E.shape == (31, 3, 3)
    scale = float(np.max(np.abs(E)))
    for i in range(3):
        assert_close(E[:, i, i], O.ewma_variance(R[:, i]), atol=1e-15 * scale, label=f"diag {i}")
    pol = (O.ewma_variance(R[:, 0] + R[:, 2]) - O.ewma_variance(R[:, 0] - R[:, 2])) / 4.0
    assert_close(E[:, 0, 2], pol, atol=1e-13 * scale, label="polarization")
    w = O.backcast_weights(30)
    assert_close(E[0], (R * w[:, None]).T @ R, atol=1e-15 * scale, label="Sigma_1|0")
    E2 = O.ewma_cov(R, init=np.eye(3) * 1e-4)
    assert_close(E2[1], 0.94 * np.eye(3) * 1e-4 + 0.06 * np.outer(R[0], R[0]), atol=1e-18, label="init")


def test_psd_clip_exact_structure():
    """G-PSD: eigenvalues (−0.8, 1.9, 1.9); the clip adds 0.8 v v', v = (1, −1, 1)/√3 (max |ΔA| = 0.8/3,
    sum clipped 0.8); unit-diagonal rescale = [[1, .5, −.5], [.5, 1, .5], [−.5, .5, 1]] (eigenvalues 0, 1.5,
    1.5); 'raise' triggers on A and not on the repaired matrix (rounding negatives ≈ −4e-33)."""
    A = O.fixture_psd()
    g = G["G-PSD"].values
    p = O.psd_clip(A)
    assert_close(p["eigvals"], g["eigvals"], atol=1e-14, label="eigvals")
    v = np.array([1.0, -1.0, 1.0]) / math.sqrt(3.0)
    assert_close(p["clipped"], A + 0.8 * np.outer(v, v), atol=1e-14, label="clip = A + 0.8 vv'")
    assert_close([p["max_abs_change"], p["sum_clipped"]], [g["max_abs_change"], g["sum_clipped"]],
                 atol=1e-14, label="clip sizes")
    pu = O.psd_clip(A, unit_diagonal=True)
    assert_close(pu["matrix"], g["unit_diagonal"], atol=1e-14, label="unit diagonal")
    assert_close(pu["final_eigvals"], g["unit_diagonal_eigvals"], atol=1e-14, label="final eigvals")
    assert pu["rank"] == 2 and math.isinf(pu["cond"])
    assert O.psd_needs_repair(A) is True
    assert O.psd_needs_repair(pu["matrix"]) is False
    assert O.psd_needs_repair(A, floor=-0.9) is False and O.psd_needs_repair(A, floor=-0.7) is True
    fl = O.psd_clip(A, floor=0.1)
    assert_close(fl["final_eigvals"], [0.1, 1.9, 1.9], atol=1e-14, label="floor 0.1")


# --------------------------------------------------------------------------------------------- #
# 4. ADF, MacKinnon, Engle-Granger
# --------------------------------------------------------------------------------------------- #
def _fwl_t(x, lags, regression, nobs=None):
    """t of ρ by Frisch-Waugh-Lovell: residualize x_{t−1} and Δx_t on the other columns."""
    Z, dy = O.adf_design(x, lags, regression, nobs)
    z0, W = Z[:, 0], Z[:, 1:]
    if W.shape[1]:
        z0 = z0 - W @ np.linalg.lstsq(W, z0, rcond=None)[0]
        dyr = dy - W @ np.linalg.lstsq(W, dy, rcond=None)[0]
    else:
        dyr = dy
    rho = float(z0 @ dyr) / float(z0 @ z0)
    e = dyr - rho * z0
    s2 = float(e @ e) / (Z.shape[0] - Z.shape[1])
    return rho / math.sqrt(s2 / float(z0 @ z0))


@pytest.mark.parametrize("regression", ["n", "c", "ct"])
def test_adf_statistic_by_frisch_waugh_lovell(regression):
    x = O.fixture_adf()
    for lags in (0, 1, 2, 5, 15):
        a = O.adf_regression(x, lags, regression)
        assert a["nobs"] == 199 - lags
        assert_close(a["stat"], _fwl_t(x, lags, regression), rtol=1e-10, label=f"{regression} {lags}")
    u = O.fixture_statarb_ar1()
    for lags in range(4):
        assert_close(O.adf(u, regression=regression, lags=lags)["stat"], _fwl_t(u, lags, regression),
                     rtol=1e-11, label=f"ar1 {regression} {lags}")


def test_adf_design_layout():
    """Columns [x_{t−1}, Δx_{t−1} … Δx_{t−p}, 1, t = 1..nobs] on the last nobs rows."""
    x = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 8.0])
    Z, dy = O.adf_design(x, 2, "ct")
    dx = np.diff(x)
    assert_close(dy, dx[2:], atol=1e-15, label="dy")
    assert_close(Z, np.column_stack([x[2:5], dx[1:4], dx[0:3], np.ones(3), [1.0, 2.0, 3.0]]), atol=1e-15,
                 label="Z")
    Zc, _ = O.adf_design(x, 1, "n", nobs=2)
    assert_close(Zc, np.column_stack([x[3:5], dx[2:4]]), atol=1e-15, label="common sample")


def test_adf_autolag_common_sample_and_refit():
    """EC6: every lag fitted on the n − 1 − maxlag common rows; AIC / BIC argmin (ties to the smaller lag);
    t-stat general-to-specific with Φ⁻¹(0.95); the chosen lag refitted on its own full sample."""
    x = O.fixture_adf()
    fits = {p: O.adf_regression(x, p, "c", nobs=184) for p in range(16)}
    assert {f["nobs"] for f in fits.values()} == {184}
    for method, key in (("AIC", "aic"), ("BIC", "bic")):
        sel = O.adf_autolag(x, 15, "c", method)
        ic = np.array([fits[p][key] for p in range(16)])
        assert sel["usedlag"] == int(np.argmin(ic))
        k = np.array([fits[p]["k"] for p in range(16)])
        llf = -0.5 * 184 * (np.log(2 * np.pi) + np.log(np.array([fits[p]["ssr"] for p in range(16)]) / 184) + 1)
        pen = 2 * k if method == "AIC" else k * np.log(184)
        assert_close(ic, -2 * llf + pen, rtol=1e-13, label=method)
    sel = O.adf_autolag(x, 15, "c", "t-stat")
    first = next(p for p in range(15, 0, -1) if abs(fits[p]["tvalues"][p]) >= stats.norm.ppf(0.95))
    assert sel["usedlag"] == first == 15
    assert_close(O.TSTAT_STOP, 1.6448536269514722, rtol=1e-15, label="stop")
    full = O.adf(x, regression="c", autolag="BIC", maxlag=15)
    ref = O.adf_regression(x, 11, "c")
    assert (full["usedlag"], full["nobs"]) == (11, 188)
    assert_close(full["stat"], ref["stat"], rtol=1e-15, label="refit")
    assert O.adf(x, regression="c", lags=3, autolag="BIC")["usedlag"] == 3
    assert O.adf(x, regression="c", autolag=None, maxlag=4)["usedlag"] == 4


def test_adf_maxlag_rule():
    """⌈12(n/100)^{1/4}⌉ capped at n//2 − n_trend − 1."""
    assert O.adf_maxlag(200, "c") == 15 and O.adf_maxlag(300, "n") == 16
    assert O.adf_maxlag(20, "c") == 8 and O.adf_maxlag(20, "n") == 9 and O.adf_maxlag(10, "ct") == 2
    with pytest.raises(ValueError):
        O.adf_maxlag(3, "ct")


@pytest.mark.parametrize("table", TABLES, ids=[f"{r}{n}" for r, n in TABLES])
def test_mackinnon_self_consistency(table):
    """Contract §1.4 row: p(τ∞(level)) = level for every embedded (regression, N), atol 2e-4; the Φ-argument
    jump at τ* ≤ 0.0116 (contract §3.2 G-MACK)."""
    reg, N = table
    for lev, b in O.MACKINNON_2010[table].items():
        p = O.mackinnon_pvalue(b[0], regression=reg, n_vars=N)
        assert_close(p, float(lev.rstrip("%")) / 100.0, atol=2e-4, label=f"{table} {lev}")
    d = O.MACKINNON_1994[table]
    jump = (sum(c * d["star"] ** i for i, c in enumerate(d["small"]))
            - sum(c * d["star"] ** i for i, c in enumerate(d["large"])))
    assert abs(jump) <= 0.0116


def test_mackinnon_tables_printed_coefficients_and_shapes():
    """EC5 constants as printed in contract §3.1 (documentation check of the transcription), the R1 shape
    rule, the tails (0 below τ_min, 1 above τ_max) and monotonicity within each branch."""
    c1 = O.MACKINNON_1994[("c", 1)]
    assert_close(c1["small"], (2.1659, 1.4412, 0.038269), atol=1e-15, label="1994 c small")
    assert_close(c1["large"], (1.7339, 0.93202, -0.12745, -0.010368), atol=1e-15, label="1994 c large")
    assert_close(c1["star"], -1.61, atol=1e-15, label="tau*")
    assert_close(O.MACKINNON_2010[("c", 1)]["5%"], (-2.86154, -2.8903, -4.234, -40.040), atol=1e-15,
                 label="2010 c N1 5%")
    assert_close(O.MACKINNON_2010[("c", 2)]["5%"], (-3.33613, -6.1101, -6.823, 0.0), atol=1e-15,
                 label="2010 c N2 5%")
    assert isinstance(O.mackinnon_pvalue(-2.0), float)
    arr = O.mackinnon_pvalue(np.array([[-30.0, -2.0], [0.5, 5.0]]), regression="c", n_vars=1)
    assert arr.shape == (2, 2)
    assert_close(arr[0, 0], 0.0, atol=1e-300, label="below tau_min")
    assert_close(arr[1, 1], 1.0, atol=1e-15, label="above tau_max")
    # increasing inside each branch; the tables put the polynomial vertices at tau_min / tau_max (the
    # (ct, 1) large-p cubic peaks at 0.6967 < tau_max 0.70), so the grids stop 0.05 short of them
    for (reg, N), d in O.MACKINNON_1994.items():
        lo = np.linspace(d["min"] + 0.05, d["star"], 400)
        hi = np.linspace(d["star"] + 1e-9, min(d["max"], 3.05) - 0.05, 400)
        for grid in (lo, hi):
            p = O.mackinnon_pvalue(grid, regression=reg, n_vars=N)
            assert np.all(np.diff(p) > 0.0), (reg, N)
    assert set(O.mackinnon_crit(regression="ct", n_vars=2)) == set(O.LEVELS)


def test_mackinnon_finite_T_and_1991_legacy_values():
    """Contract §3.2 G-MACK finite T (atol 5e-6 on the printed 5-dp values) and the MacKinnon (1991)
    τ∞ transcription rounding to statarb's _EG_CRIT (ERRATA MS stale-claims clarification)."""
    _assert_printed([O.mackinnon_crit(regression="c", n_vars=1, nobs=250)[k] for k in O.LEVELS],
                    ("-3.45678", "-2.87317", "-2.57297"), "c N1 T250")
    _assert_printed([O.mackinnon_crit(regression="c", n_vars=2, nobs=250)[k] for k in O.LEVELS],
                    ("-3.94078", "-3.36068", "-3.06146"), "c N2 T250")
    inf = O.mackinnon_crit(regression="c", n_vars=2)
    assert_close([inf[k] for k in O.LEVELS], [-3.89644, -3.33613, -3.04445], atol=1e-15, label="tau_inf")
    legacy = G["G-MACK"].values["eg_crit_legacy"]
    for lev in O.LEVELS:
        assert_close(round(O.MACKINNON_1991_TAU_INF[("c", 2)][lev], 2), legacy[lev], atol=1e-12,
                     label=f"1991 {lev}")
    assert_close(round(O.MACKINNON_2010[("c", 2)]["10%"][0], 2), -3.04, atol=1e-12, label="2010 10%")


def test_engle_granger_by_explicit_two_step():
    """EG: the OLS residual of z on [1, y] (normal equations), ADF('n') by FWL; p (1994 N 2) and crit at
    T = len(y) − 1 = 199 for every lag; the ct variant regresses on [1, t, y]."""
    z, y = O.fixture_eg()
    n = y.size
    W = np.column_stack([np.ones(n), y])
    b = np.linalg.solve(W.T @ W, W.T @ z)
    u = z - W @ b
    for lags in (0, 1, 2):
        e = O.engle_granger(z, y, lags=lags)
        assert_close([e["alpha"], e["beta"]], b, rtol=1e-10, label="levels OLS")
        assert_close(e["resid"], u, atol=1e-9, label="resid")
        assert_close(e["stat"], _fwl_t(u, lags, "n"), rtol=1e-9, label=f"stat {lags}")
        assert_close(e["pvalue"], O.mackinnon_pvalue(e["stat"], regression="c", n_vars=2), rtol=1e-12,
                     label="p")
        crit = O.mackinnon_crit(regression="c", n_vars=2, nobs=199)
        assert_close([e["crit"][k] for k in O.LEVELS], [crit[k] for k in O.LEVELS], rtol=1e-15,
                     label="crit at len(y) - 1")
    et = O.engle_granger(z, y, trend="ct", lags=1)
    Wt = np.column_stack([np.ones(n), np.arange(1.0, n + 1), y])
    ut = z - Wt @ np.linalg.lstsq(Wt, z, rcond=None)[0]
    assert_close(et["stat"], _fwl_t(ut, 1, "n"), rtol=1e-9, label="ct stat")
    crit = O.mackinnon_crit(regression="ct", n_vars=2, nobs=199)
    assert_close([et["crit"][k] for k in O.LEVELS], [crit[k] for k in O.LEVELS], rtol=1e-15, label="ct")
    with pytest.raises(ValueError):
        O.engle_granger(z, y, trend="n")


def test_statarb_pin_reproduced_independently():
    """The statarb bit-identity pin values (Measured on the Phase 5 code) reproduce with this oracle's ADF
    and EG (contract §3.2; G0 re-measurement): rel 1e-12."""
    pin = G["STATARB-PIN"].values
    u = O.fixture_statarb_ar1()
    for lags in range(4):
        assert_close(O.adf(u, regression="n", lags=lags)["stat"], pin["ar1_adf_n"][lags], rtol=1e-12,
                     label=f"ar1 lags {lags}")
    y, x = O.fixture_statarb_walks()
    assert_close(O.engle_granger(y, x, lags=1)["stat"], pin["walks_eg_lags1"], rtol=1e-12, label="walks")
    _assert_printed([pin["ar1_adf_n"][1], pin["ar1_adf_n"][3]], ("-3.028303823806", "-2.922222732841"),
                    "contract pin")


# --------------------------------------------------------------------------------------------- #
# 5. KPSS, Ljung-Box, ARCH-LM, ACF / Yule-Walker
# --------------------------------------------------------------------------------------------- #
def test_kpss_vector_loop_and_long_run_variance_routes():
    """η by the vector form, the scalar-loop form and EC4's route Σ S_t² / (n² long_run_cov(e, L,
    demean=False))."""
    x = O.fixture_kpss()
    for reg in ("c", "ct"):
        e = O.kpss_residuals(x, reg)
        for L in range(6):
            a = O.kpss_stat(x, reg, L)
            assert_close(a, O.kpss_stat_loop(x, reg, L), rtol=1e-12, label=f"loop {reg} {L}")
            S = np.cumsum(e)
            lr = float(S @ S) / 40 ** 2 / O.long_run_cov(e, L, kernel="bartlett", demean=False)
            assert_close(a, lr, rtol=1e-12, label=f"lrv route {reg} {L}")


def test_kpss_lags_rules():
    """HFO 'auto' = 3 on G-KPSS (c and ct; contract §3.1), by a direct re-implementation of the recipe;
    'legacy' = 10; every rule capped at n − 1."""
    x = O.fixture_kpss()
    for reg in ("c", "ct"):
        e = O.kpss_residuals(x, reg)
        n = e.size
        cov = int(n ** (2 / 9))
        r = [2 * float(np.dot(e[i:], e[:-i])) / n for i in range(1, cov + 1)]
        s0 = float(e @ e) / n + sum(r)
        s1 = sum(i * ri for i, ri in enumerate(r, start=1))
        expected = int(1.1447 * ((s1 / s0) ** 2) ** (1 / 3) * n ** (1 / 3))
        assert O.kpss_hfo_lags(e) == expected == 3
        assert O.kpss_lags(x, reg, "auto") == 3 and O.kpss_lags(x, reg, "legacy") == 10
        assert O.kpss_lags(x, reg, 100) == 39
    with pytest.raises(ValueError):
        O.kpss_lags(x, "c", "bogus")


def test_kpss_pvalue_interpolation_and_clamp():
    for reg in ("c", "ct"):
        tab = O.KPSS_CRIT[reg]
        for c, q in tab:
            p, beyond = O.kpss_pvalue(c, reg)
            assert_close(p, q, rtol=1e-14, label=f"{reg} node {c}")
            assert beyond is False
        (c0, q0), (c1, q1) = tab[1], tab[2]
        mid = 0.5 * (c0 + c1)
        assert_close(O.kpss_pvalue(mid, reg)[0], 0.5 * (q0 + q1), rtol=1e-13, label="midpoint")
        for stat, p_clamped in ((tab[0][0] * 0.5, tab[0][1]), (tab[-1][0] * 2.0, tab[-1][1])):
            p, beyond = O.kpss_pvalue(stat, reg)
            assert_close(p, p_clamped, rtol=1e-15, label=f"{reg} clamp {stat}")
            assert beyond is True


def test_ljung_box_two_forms_and_acf():
    x = O.fixture_lb()
    for h in (1, 3, 5, 10):
        lb = O.ljung_box(x, h)
        q, bp = O.ljung_box_loop(x, h)
        assert_close([lb["Q"], lb["BP"]], [q, bp], rtol=1e-12, label=f"LB h {h}")
        assert_close(lb["rho"], O.acf(x, h)[1:], rtol=1e-12, label=f"rho h {h}")
        assert_close(lb["pvalue"], stats.chi2.sf(q, h), rtol=1e-10, label=f"p h {h}")
    lb = O.ljung_box(x, 6, model_df=2)
    assert lb["df"] == 4
    assert_close(lb["pvalue"], stats.chi2.sf(lb["Q"], 4), rtol=1e-10, label="model_df")
    assert O.ljung_box(x)["lags"] == 10 and O.ljung_box(x[:30])["lags"] == 6


def test_arch_lm_three_routes():
    """LM by lstsq, by the normal equations (explained SS) and as nobs·R² of ``ols_matrix``; F from R²."""
    e = O.fixture_archlm()
    for q in (1, 2, 4):
        a = O.arch_lm(e, q)
        assert a["nobs"] == 60 - q
        assert_close(a["LM"], O.arch_lm_normal_eq(e, q), rtol=1e-12, label=f"normal eq q {q}")
        e2 = e ** 2
        Xd = np.column_stack([np.ones(60 - q)] + [e2[q - i:60 - i] for i in range(1, q + 1)])
        r2 = O.ols_matrix(e2[q:], Xd)["r2"]
        assert_close(a["LM"], (60 - q) * r2, rtol=1e-12, label=f"ols r2 q {q}")
        F = (r2 / q) / ((1 - r2) / (60 - 2 * q - 1))
        assert_close(a["F"], F, rtol=1e-12, label=f"F q {q}")
        assert_close(a["pvalue_f"], stats.f.sf(F, q, 60 - 2 * q - 1), rtol=1e-9, label=f"pF q {q}")
    assert O.arch_lm(e)["nlags"] == 10


def test_acovf_levinson_durbin_and_yule_walker():
    """Biased autocovariance (= np.correlate / n); Levinson-Durbin = the Toeplitz solve (φ, σ², and the
    PACF's last entry = φ_pp at each order); YW on the true AR(2) ACF recovers (0.5, −0.3)."""
    y = O.fixture_yw()
    z = y - y.mean()
    ref = np.correlate(z, z, mode="full")[9:] / 10
    assert_close(O.acovf(y, 9), ref, rtol=1e-12, atol=1e-15, label="acovf")
    assert_close(O.acf(y, 3)[0], 1.0, rtol=1e-15, label="rho_0")
    g = O.acovf(y, 3)
    for p in (1, 2, 3):
        phi, s2, pacf = O.levinson_durbin(g, p)
        yw = O.yule_walker(y, p)
        assert_close(phi, yw["phi"], rtol=1e-12, label=f"phi {p}")
        assert_close(s2, yw["sigma2"], rtol=1e-12, label=f"sigma2 {p}")
        assert_close(pacf[-1], yw["phi"][-1], rtol=1e-12, label=f"pacf {p}")
    r = O.ar2_acf(0.5, -0.3, 5)
    phi, s2, _ = O.levinson_durbin(r, 2)
    assert_close(phi, [0.5, -0.3], rtol=1e-12, label="AR(2) recovery")
    assert_close(s2, 1 - 0.5 * r[1] + 0.3 * r[2], rtol=1e-12, label="innovation var / gamma0")
    assert_close(O.levinson_durbin(r, 4)[0], [0.5, -0.3, 0.0, 0.0], atol=1e-14, label="AR(2) at p 4")


# --------------------------------------------------------------------------------------------- #
# 6. node_violation (ERRATA ME-11 λ-form; contract G15)
# --------------------------------------------------------------------------------------------- #
def test_node_violation_me11_chain_is_clean_under_the_lambda_form():
    """ME-11: np.diff(C, 2) of the arbitrage-free BS chain K = [80, 81, 100, 101, 130] is negative at two
    nodes, but every λ-form excess (monotone, slope, convex, λ gap) is ≤ 0."""
    ch = O.fixture_me11_chain()
    d2 = np.diff(ch["C"], 2)
    assert int(np.sum(d2 < 0)) == 2
    _assert_printed(d2, ("-12.44", "12.77", "-7.77"), "ME-11 second differences")
    nv = O.node_violation(ch["K"], ch["C"], discount=ch["discount"])
    for cid, mag in nv["magnitude"].items():
        assert mag < 0.0, cid


def test_node_violation_exact_injections_and_lambda_gap():
    """+δ at node j moves the convex excess at j by δ(1/h_{j−1} + 1/h_j) and its neighbours by −δ/h; a
    call spread V_{i+1} = V_i + 0.5 gives a monotone excess of exactly 0.5/h_i; λ gap = convex excess ×
    h_{j−1}h_j/(h_{j−1} + h_j)."""
    ch = O.fixture_me11_chain()
    K, C = ch["K"], ch["C"].copy()
    h = np.diff(K)
    base = O.node_violation(K, C)
    j, delta = 2, 3.0
    Cb = C.copy()
    Cb[j] += delta
    bump = O.node_violation(K, Cb)
    dconv = bump["excess"]["convex"] - base["excess"]["convex"]
    assert_close(dconv, [-delta / h[1], delta * (1 / h[1] + 1 / h[2]), -delta / h[2]], rtol=1e-12,
                 atol=1e-14, label="butterfly")
    assert bump["at"]["convex"] == j
    Cs = C.copy()
    Cs[3] = Cs[2] + 0.5
    sp = O.node_violation(K, Cs)
    assert_close(sp["magnitude"]["monotone"], 0.5 / h[2], rtol=1e-12, label="spread")
    assert sp["at"]["monotone"] == 2
    H = h[:-1] * h[1:] / (h[:-1] + h[1:])
    for nv in (base, bump, sp):
        assert_close(nv["excess"]["lambda_gap"], nv["excess"]["convex"] * H, rtol=1e-12, atol=1e-13,
                     label="lambda gap")
    L = 745.38
    Kg = L * (0.70 + 0.05 * np.arange(17))
    Cg = np.linspace(400.0, 20.0, 17)
    Cg[10] = Cg[9] + 0.5
    assert_close(O.node_violation(Kg, Cg)["magnitude"]["monotone"],
                 G["G15-NODE"].values["g15_spread_monotone_exact"], rtol=1e-12, label="G15 0.5/h")


def test_node_violation_put_call_parity_identities():
    """Puts from parity P = C − S e^{−qT} + K e^{−rT}: put slope excess = call monotone excess, put
    monotone excess = call slope excess, convex excesses equal (Phase 5 put kernels)."""
    ch = O.fixture_me11_chain()
    K, C, DF = ch["K"], ch["C"], ch["discount"]
    P = C - ch["S"] + K * DF
    c = O.node_violation(K, C, discount=DF)
    p = O.node_violation(K, P, right="put", discount=DF)
    assert_close(p["excess"]["slope"], c["excess"]["monotone"], atol=1e-13, label="put slope")
    assert_close(p["excess"]["monotone"], c["excess"]["slope"], atol=1e-13, label="put monotone")
    assert_close(p["excess"]["convex"], c["excess"]["convex"], atol=1e-13, label="put convex")
    assert "slope" not in O.node_violation(K, C)["excess"]


# --------------------------------------------------------------------------------------------- #
# 7. Monte Carlo validation of the embedded tables (generators are the oracle's own)
# --------------------------------------------------------------------------------------------- #
MC_TAUS = np.arange(-4.5, 1.0001, 0.25)


def _mc_stats(table, reps, rng, chunk=4000):
    """reps lag-0 statistics at T 500 in chunks of 4000 paths (bounded memory)."""
    reg, N = table
    out = [O.df_tstats(reg, 500, chunk, rng) if N == 1 else O.eg_tstats(500, chunk, rng, trend=reg)
           for _ in range(reps // chunk)]
    return np.concatenate(out)


def _crit_inside_quantile_band(st, table, n_cells):
    """MacKinnon (2010) crit(T = 500) inside the Bonferroni binomial band of the MC quantile at each level."""
    reg, N = table
    crit = O.mackinnon_crit(regression=reg, n_vars=N, nobs=500)
    z = bonferroni_z(n_cells, 0.01)
    M = st.size
    for lev, q in zip(O.LEVELS, (0.01, 0.05, 0.10), strict=True):
        s = math.sqrt(q * (1 - q) / M)
        lo, hi = np.quantile(st, [q - z * s, q + z * s])
        assert lo <= crit[lev] <= hi, (table, lev, lo, crit[lev], hi)


@pytest.mark.parametrize("i", range(len(TABLES)), ids=[f"{r}{n}" for r, n in TABLES])
def test_mackinnon_tables_against_monte_carlo_nonslow(i):
    """20k replications at T 500 per table (independent seeds): |p − p_MC| ≤ 0.012 on τ ∈ [−4.5, 1] (the
    contract §3.2 non-slow band; measured max 0.0081 for (n, 1), whose 1994 surface is itself off by
    0.003–0.006 near τ* = −1.04) and crit(500) inside the Bonferroni quantile band (15 cells)."""
    table = TABLES[i]
    reg, N = table
    st = _mc_stats(table, 20_000, independent_seeds(len(TABLES))[i])
    diff = [abs(O.mackinnon_pvalue(t, regression=reg, n_vars=N) - float(np.mean(st <= t))) for t in MC_TAUS]
    assert max(diff) <= 0.012, (table, max(diff))
    _crit_inside_quantile_band(st, table, 3 * len(TABLES))


@pytest.mark.slow
@pytest.mark.parametrize("i", range(len(TABLES)), ids=[f"{r}{n}" for r, n in TABLES])
def test_mackinnon_crit_against_monte_carlo_slow(i):
    """200k replications at T 500 per table: crit(500) inside the Bonferroni binomial quantile band
    (measured, G0-econ seeds: ct N 2 5% MC −3.7968 vs −3.7996)."""
    table = TABLES[i]
    seeds = independent_seeds(2 * len(TABLES))
    _crit_inside_quantile_band(_mc_stats(table, 200_000, seeds[len(TABLES) + i]), table, 3 * len(TABLES))


def test_kpss_null_generator_matches_the_table_tails():
    """20k KPSS statistics at T 500, lag 0: the tail probabilities at the KPSS (1992) table values agree
    with the tabulated levels within a Bonferroni band (8 cells) widened by 0.003 for the published
    table's own simulation error (ct 5% measured 0.0522 by the reader and 0.0524 at G0-econ with 100k reps)."""
    for k, reg in enumerate(("c", "ct")):
        rng = independent_seeds(2, base=20261125)[k]
        st = np.concatenate([O.kpss_null_stats(reg, 500, 4000, rng) for _ in range(5)])
        for c, q in O.KPSS_CRIT[reg]:
            emp = float(np.mean(st > c))
            assert_mc_within(emp, math.sqrt(q * (1 - q) / st.size), q, n_tests=8, abs_floor=0.003,
                             label=f"KPSS {reg} {c}")


def test_mc_generators_equal_the_oracle_tests_on_the_same_paths():
    """The vectorized DF / EG / KPSS generators equal the oracle's own ADF (lag 0, y_0 = 0), Engle-Granger
    (lag 0; y drawn before x from one stream) and KPSS (lag 0) on the same paths."""
    for reg in ("n", "c", "ct"):
        st = O.df_tstats(reg, 60, 3, np.random.default_rng(11))
        dy = np.random.default_rng(11).standard_normal((3, 60))
        for b in range(3):
            y = np.concatenate([[0.0], np.cumsum(dy[b])])
            assert_close(st[b], O.adf_regression(y, 0, reg)["stat"], rtol=1e-10, label=f"{reg} path {b}")
    for trend in ("c", "ct"):
        st = O.eg_tstats(80, 2, np.random.default_rng(3), trend=trend)
        r3 = np.random.default_rng(3)
        yy = np.cumsum(r3.standard_normal((2, 80)), axis=1)
        xx = np.cumsum(r3.standard_normal((2, 80)), axis=1)
        for b in range(2):
            assert_close(st[b], O.engle_granger(yy[b], xx[b], trend=trend, lags=0)["stat"], rtol=1e-10,
                         label=f"EG {trend} path {b}")
    for reg in ("c", "ct"):
        st = O.kpss_null_stats(reg, 50, 2, np.random.default_rng(4))
        z = np.random.default_rng(4).standard_normal((2, 50))
        for b in range(2):
            assert_close(st[b], O.kpss_stat(z[b], reg, 0), rtol=1e-12, label=f"KPSS {reg} path {b}")


# --------------------------------------------------------------------------------------------- #
# 8. input refusal (the oracle never returns a plausible number for invalid input)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("call", [
    lambda: O.ols_loop(Y, X, cov="HC3"),
    lambda: O.ols_loop(Y, X, cov="cluster"),
    lambda: O.ols_loop(Y, X, cov="cluster", groups=np.zeros(20)),
    lambda: O.ols_loop(np.append(Y[:-1], np.nan), X),
    lambda: O.ols_matrix(Y[:3], X[:3]),
    lambda: O.long_run_cov(np.ones(5), 5),
    lambda: O.kernel_weight(1, 2, "parzen"),
    lambda: O.nw_lags(0),
    lambda: O.nw_lags(100, "andrews"),
    lambda: O.adf(np.array([1.0, np.inf, 2.0, 3.0]), lags=0),
    lambda: O.mackinnon_pvalue(-2.0, regression="ct", n_vars=3),
    lambda: O.kpss_stat(np.ones(10), "ctt", 0),
    lambda: O.ljung_box(np.arange(10.0), 3, model_df=3),
    lambda: O.arch_lm(np.arange(6.0), 3),
    lambda: O.node_violation([1.0, 1.0, 2.0], [3.0, 2.0, 1.0]),
    lambda: O.node_violation([1.0, 2.0], [3.0, 2.0], right="straddle"),
])
def test_oracle_refuses_invalid_input(call):
    with pytest.raises(ValueError):
        call()


# --------------------------------------------------------------------------------------------- #
# 9. the golden index
# --------------------------------------------------------------------------------------------- #
EXPECTED_IDS = {"G-OLS", "G-NWLAGS", "G-COV", "G-PSD", "G-ADF-DET", "G-EG-DET", "G-MACK", "STATARB-PIN",
                "G-KPSS", "G-LB", "G-ARCHLM", "G-SIZES", "G-YW", "G15-NODE"}


def test_golden_index_is_complete_read_only_and_cites_existing_errata():
    """Every contract Appendix A id of this domain is present (G-COV / PSD and the KPSS / LB / ARCH-LM /
    sizes rows split per id) with a provenance label and a section; values and setup are read-only; every
    ERRATA id is an entry heading in specs/ERRATA.md."""
    assert set(G) == EXPECTED_IDS
    assert isinstance(G, MappingProxyType)
    errata = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    heads = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", errata, flags=re.M))
    cited = set()
    for gid, g in G.items():
        assert g.id == gid and g.label and g.where, gid
        assert isinstance(g.values, MappingProxyType) and isinstance(g.setup, MappingProxyType)
        assert g.label.split(" ")[0] in ("R-exact", "Derived", "MC", "Measured"), (gid, g.label)
        cited |= set(g.errata)
        with pytest.raises(TypeError):
            g.values["x"] = 1.0  # type: ignore[index]
    assert cited == {"ME-11", "RV-06", "RV-20"}
    assert cited <= heads, cited - heads
    assert G["G-SIZES"].label == "MC" and G["G-MACK"].label.startswith("R-exact")


def _recomputed() -> list[tuple[str, object, object]]:
    """(label, stored, recomputed) for every deterministic stored value."""
    rows: list[tuple[str, object, object]] = []

    def add(label, stored, value):
        rows.append((label, stored, value))

    v = G["G-OLS"].values
    cl = O.ols_loop(Y, X)
    add("ols params", v["params"], cl["params"])
    add("ols r2", (v["r2"], v["r2_adj"]), (cl["r2"], cl["r2_adj"]))
    add("ols t", v["tvalues_classical"], cl["tvalues"])
    for name, kw in COV_CASES.items():
        if "bse_" + name in v:
            add(f"bse {name}", v["bse_" + name], O.ols_loop(Y, X, **kw)["bse"])
    add("vif", v["vif"], O.vif(X))
    cn = O.condition_number(X)
    add("cond", (v["cond_raw"], v["cond_belsley"]), (cn["raw"], cn["belsley"]))
    add("partial r2", v["partial_r2"], O.partial_r2(Y, X))
    w = O.wald(cl["params"], cl["cov"], [[0, 1, 0], [0, 0, 1]], [0.5, -0.3])
    add("wald", (v["wald_statistic"], v["wald_pvalue"]), (w["statistic"], w["pvalue"]))

    v = G["G-COV"].values
    R = O.fixture_cov_panel()
    info = O.sample_cov_info(R)
    add("sample cov", v["sample_cov"], info["cov"])
    add("cov info", (v["min_eig"], v["cond"]), (info["min_eig"], info["cond"]))
    add("ewma last", v["ewma_cov_last"], O.ewma_cov(R)[-1])
    add("lrcov", v["long_run_cov_L3"], O.long_run_cov(R, 3))
    add("lrv d", v["lrv_x0_minus_x1_L3"], O.long_run_cov(R[:, 0] - R[:, 1], 3))

    x = O.fixture_adf()
    for key, d in G["G-ADF-DET"].values.items():
        if key == "default_maxlag":
            continue
        reg = key.split("_")[0]
        if "autolag" in key:
            a = O.adf(x, regression=reg, autolag=key.split("_")[-1], maxlag=15)
        else:
            a = O.adf(x, regression=reg, lags=int(key[-1]))
        add(f"adf {key}", (d["stat"], d["pvalue"]), (a["stat"], a["pvalue"]))
        if "crit" in d:
            add(f"adf crit {key}", [d["crit"][k] for k in O.LEVELS], [a["crit"][k] for k in O.LEVELS])

    v = G["G-EG-DET"].values
    z, yv = O.fixture_eg()
    e0, e1 = O.engle_granger(z, yv, lags=0), O.engle_granger(z, yv, lags=1)
    add("eg", (v["beta"], v["alpha"], v["stat_lags0"], v["pvalue_lags0"], v["stat_lags1"], v["pvalue_lags1"]),
        (e0["beta"], e0["alpha"], e0["stat"], e0["pvalue"], e1["stat"], e1["pvalue"]))
    add("eg crit", [v["crit_T199"][k] for k in O.LEVELS], [e0["crit"][k] for k in O.LEVELS])

    v = G["G-MACK"].values
    for key, levs in v["self_consistency"].items():
        add(f"self-consistency {key}", [levs[k] for k in O.LEVELS],
            [O.mackinnon_pvalue(O.MACKINNON_2010[key][k][0], regression=key[0], n_vars=key[1])
             for k in O.LEVELS])
    for nm, N in (("crit_c1_T250", 1), ("crit_c2_T250", 2)):
        c = O.mackinnon_crit(regression="c", n_vars=N, nobs=250)
        add(nm, [v[nm][k] for k in O.LEVELS], [c[k] for k in O.LEVELS])

    xk = O.fixture_kpss()
    for key, d in G["G-KPSS"].values.items():
        if key.endswith("legacy_lags"):
            continue
        reg = key.split("_")[0]
        lags = "auto" if key.endswith("auto") else int(key[-1])
        k = O.kpss(xk, regression=reg, lags=lags)
        add(f"kpss {key}", (d["stat"], d["pvalue"]), (k["stat"], k["pvalue"]))

    xl = O.fixture_lb()
    for h in (1, 5, 10):
        d = G["G-LB"].values[f"h{h}"]
        lb = O.ljung_box(xl, h)
        add(f"lb {h}", (d["Q"], d["pvalue"], d["BP"], d["pvalue_bp"]),
            (lb["Q"], lb["pvalue"], lb["BP"], lb["pvalue_bp"]))
    add("lb rho", G["G-LB"].values["rho_1_3"], O.ljung_box(xl, 3)["rho"])

    eh = O.fixture_archlm()
    for q in (1, 4):
        d = G["G-ARCHLM"].values[f"q{q}"]
        a = O.arch_lm(eh, q)
        add(f"archlm {q}", (d["LM"], d["pvalue"], d["F"], d["pvalue_f"]),
            (a["LM"], a["pvalue"], a["F"], a["pvalue_f"]))

    v = G["G-YW"].values
    yf = O.fixture_yw()
    add("yw ar2", v["ar2_rho_1_2"], O.ar2_acf(0.5, -0.3, 2)[1:])
    add("yw acov", v["acov_0_3"], O.acovf(yf, 3))
    for p in (1, 2, 3):
        r = O.yule_walker(yf, p)
        add(f"yw p{p}", v[f"p{p}"]["phi"] + (v[f"p{p}"]["sigma2"],), tuple(r["phi"]) + (r["sigma2"],))
    add("yw pacf", v["pacf_1_3"], O.levinson_durbin(O.acovf(yf, 3), 3)[2])

    v = G["G15-NODE"].values
    ch = O.fixture_me11_chain()
    nv = O.node_violation(ch["K"], ch["C"], discount=ch["discount"])
    add("me11 d2", v["me11_second_differences"], np.diff(ch["C"], 2))
    add("me11 magnitudes", [v["me11_magnitude"][k] for k in sorted(v["me11_magnitude"])],
        [nv["magnitude"][k] for k in sorted(v["me11_magnitude"])])
    return rows


def test_golden_values_recompute_from_the_oracle():
    """Stored values (computed once on numpy 2.5.5 / scipy 1.18.1) = recomputation, rtol 1e-11 (the
    contract §1.4 cross-venv floor; measured spread ≤ 2.4e-14 relative). Tiny p-values compare with an
    absolute floor of 1e-300."""
    rows = _recomputed()
    assert len(rows) >= 60
    for label, stored, value in rows:
        assert_close(value, stored, rtol=XVENV, atol=1e-300, label=label)


def test_golden_integer_and_flag_values():
    adf_v = G["G-ADF-DET"].values
    x = O.fixture_adf()
    for key, d in adf_v.items():
        if key == "default_maxlag":
            assert d == O.adf_maxlag(200, "c") == 15
        elif "autolag" in key:
            a = O.adf(x, regression="c", autolag=key.split("_")[-1], maxlag=15)
            assert (a["usedlag"], a["nobs"]) == (d["usedlag"], d["nobs"])
        else:
            assert O.adf(x, regression=key.split("_")[0], lags=int(key[-1]))["nobs"] == d["nobs"]
    eg = G["G-EG-DET"].values
    z, yv = O.fixture_eg()
    assert (O.engle_granger(z, yv, lags=0)["nobs"], O.engle_granger(z, yv, lags=1)["nobs"]) == \
        (eg["nobs_lags0"], eg["nobs_lags1"])
    xk = O.fixture_kpss()
    for key, d in G["G-KPSS"].values.items():
        reg = key.split("_")[0]
        if key.endswith("legacy_lags"):
            assert O.kpss_lags(xk, reg, "legacy") == d
        elif key.endswith("auto"):
            k = O.kpss(xk, regression=reg)
            assert (k["lags"], k["beyond_table"]) == (d["lags"], d["beyond_table"])
        else:
            assert O.kpss(xk, regression=reg, lags=int(key[-1]))["beyond_table"] is d["beyond_table"]
    for q in (1, 4):
        assert O.arch_lm(O.fixture_archlm(), q)["nobs"] == G["G-ARCHLM"].values[f"q{q}"]["nobs"]
    assert O.ljung_box(O.fixture_lb())["lags"] == G["G-LB"].values["default_lags"]
    cov = G["G-COV"].values
    info = O.sample_cov_info(O.fixture_cov_panel())
    assert (info["T"], info["N"], info["rank"]) == (cov["T"], cov["N"], cov["rank"])
    assert O.ols_loop(Y, X, cov="HAC", overlap=5)["lags"] == G["G-OLS"].values["overlap5_lags"]


#: contract-printed digits (§2.4, §3.2), compared at their printed precision (documentation, §13.4)
PRINTED = [
    (lambda: O.ols_loop(Y, X)["params"], ("0.979746824414", "0.534002410530", "-0.300818162052"), "beta"),
    (lambda: (O.ols_loop(Y, X)["r2"], O.ols_loop(Y, X)["r2_adj"]), ("0.571132672086", "0.520677692331"), "R2"),
    (lambda: O.ols_loop(Y, X)["bse"], ("0.149795961660", "0.125874266874", "0.104285436183"), "classical"),
    (lambda: O.ols_loop(Y, X, cov="HC0")["bse"], ("0.138065840909", "0.114465402593", "0.099903308651"),
     "HC0"),
    (lambda: O.ols_loop(Y, X, cov="HC1")["bse"], ("0.149753430387", "0.124155160944", "0.108360352416"),
     "HC1"),
    (lambda: O.ols_loop(Y, X, cov="HAC", lags=1)["bse"],
     ("0.082249413983", "0.077477731333", "0.079555909386"), "NW1"),
    (lambda: O.ols_loop(Y, X, cov="HAC", lags=2)["bse"],
     ("0.054378590745", "0.053141014250", "0.073623719251"), "NW2"),
    (lambda: O.ols_loop(Y, X, cov="HAC", lags=3)["bse"],
     ("0.071462857362", "0.063517897143", "0.042459555367"), "NW3"),
    (lambda: O.ols_loop(Y, X, cov="HAC", lags=2, small_sample=True)["bse"],
     ("0.058981862929", "0.057639522751", "0.079856135618"), "NW2 small sample"),
    (lambda: O.ols_loop(Y, X, cov="cluster", groups=GROUPS, small_sample=False)["bse"],
     ("0.065846437808", "0.060764139375", "0.043824482515"), "CR0"),
    (lambda: O.ols_loop(Y, X, cov="cluster", groups=GROUPS)["bse"],
     ("0.077828674054", "0.071821537429", "0.051799330060"), "CR1"),
    (lambda: O.vif(X), ("1.033650303832", "1.033650303832"), "VIF"),
    (lambda: (O.condition_number(X)["raw"], O.condition_number(X)["belsley"]),
     ("4.050519507616", "3.975694484592"), "condition numbers"),
    (lambda: O.partial_r2(Y, X)[1:], ("0.514251216061", "0.328613025001"), "partial R2"),
    (lambda: O.ols_loop(Y, X)["tvalues"][1:], ("4.242347731508", "-2.884565410687"), "t"),
    (lambda: (O.long_run_cov(O.fixture_cov_panel()[:, 0] - O.fixture_cov_panel()[:, 1], 3),),
     ("1.24173060928e-4",), "lrv"),
    (lambda: [O.adf(O.fixture_adf(), regression=r, lags=2)["stat"] for r in ("n", "c", "ct")],
     ("-2.890413525160", "-2.987483373097", "-3.001170646399"), "ADF lags 2"),
    (lambda: [O.adf(O.fixture_adf(), regression=r, lags=2)["pvalue"] for r in ("n", "c", "ct")],
     ("0.00377153", "0.03607994", "0.13175399"), "ADF p lags 2"),
    (lambda: [O.adf(O.fixture_adf(), regression="c", lags=2)["crit"][k] for k in O.LEVELS],
     ("-3.463987", "-2.876326", "-2.574652"), "ADF crit c lags 2"),
    (lambda: [O.adf(O.fixture_adf(), regression=r, lags=0)["stat"] for r in ("n", "c", "ct")],
     ("-7.752273638546", "-8.124804211528", "-8.178285134795"), "ADF lags 0"),
    (lambda: [O.adf(O.fixture_adf(), autolag=m, maxlag=15)[f] for m, f in
              (("AIC", "stat"), ("AIC", "pvalue"), ("BIC", "stat"), ("BIC", "pvalue"))],
     ("-1.436808007739", "0.56450830", "-0.893649449911", "0.79005655"), "ADF autolag"),
    (lambda: [O.engle_granger(*O.fixture_eg(), lags=L)[f] for L, f in ((0, "beta"), (0, "stat"), (1, "stat"))],
     ("1.498249124697", "-9.594760971740", "-11.928539305225"), "EG"),
    (lambda: (O.engle_granger(*O.fixture_eg(), lags=0)["pvalue"],), ("2.64e-15",), "EG p"),
    (lambda: [O.engle_granger(*O.fixture_eg(), lags=0)["crit"][k] for k in O.LEVELS],
     ("-3.952321", "-3.367006", "-3.065831"), "EG crit"),
    (lambda: [O.kpss(O.fixture_kpss(), regression=r, lags=L)["stat"] for r in ("c", "ct") for L in (0, 2, 4)],
     ("1.665651545061", "0.682366752806", "0.577430852862", "0.086828240951", "0.040295320088",
      "0.048795630727"), "KPSS"),
    (lambda: [O.kpss(O.fixture_kpss(), regression="c", lags=L)["pvalue"] for L in (2, 4)],
     ("0.0151", "0.0247"), "KPSS p"),
    # BP(1): the contract prints 4.431769019600, the reader's 10-dp 4.4317690196 padded with zeros; the
    # value is 4.4317690196025, so it is compared at the reader's 10 dp
    (lambda: [O.ljung_box(O.fixture_lb(), h)["Q"] for h in (1, 5, 10)] + [O.ljung_box(O.fixture_lb(), 1)["BP"]],
     ("4.703101816721", "102.237689084905", "188.792473185665", "4.4317690196"), "LB"),
    (lambda: [O.ljung_box(O.fixture_lb(), 1)["pvalue"], O.ljung_box(O.fixture_lb(), 5)["pvalue"]],
     ("0.030108", "1.783542e-20"), "LB p"),
    (lambda: O.ljung_box(O.fixture_lb(), 3)["rho"], ("0.29771695", "-0.70418402", "-0.56221912"), "rho"),
    (lambda: [O.arch_lm(O.fixture_archlm(), q)[f] for q, f in
              ((1, "LM"), (1, "pvalue"), (1, "F"), (1, "pvalue_f"), (4, "LM"), (4, "pvalue"), (4, "F"))],
     ("2.988406756470", "0.083863", "3.041141579", "0.086570", "52.020823202237", "1.3657e-10",
      "166.684098128"), "ARCH-LM"),
    (lambda: O.ar2_acf(0.5, -0.3, 2)[1:], ("0.384615384615385", "-0.107692307692308"), "AR(2) rho"),
    (lambda: O.acovf(O.fixture_yw(), 3), ("1.61", "0.991", "0.072", "-0.707"), "YW acov"),
    (lambda: list(O.yule_walker(O.fixture_yw(), 1)["phi"]) + list(O.yule_walker(O.fixture_yw(), 2)["phi"])
     + [O.yule_walker(O.fixture_yw(), 2)["sigma2"]],
     ("0.61552795", "0.94667082", "-0.53798185", "0.710583914848"), "YW p 1, 2"),
    (lambda: O.yule_walker(O.fixture_yw(), 3)["phi"], ("0.76343768", "-0.21555189", "-0.34059353"), "YW p 3"),
]


@pytest.mark.parametrize("i", range(len(PRINTED)), ids=[p[2] for p in PRINTED])
def test_contract_printed_digits(i):
    fn, printed, label = PRINTED[i]
    _assert_printed(list(np.asarray(fn(), dtype=float)), printed, label)
