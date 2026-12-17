"""Self-test of the Phase 8 Track A identification oracle ``dlab.tests._p8_oracle.ident`` (sub-gate G0-ident).

The oracle is the golden source for B6 (``attribution.panel`` / ``identification`` / ``synthetic``), so it is
validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source);
2. the contract §1.4 row of this domain: Bonferroni / Holm / BH on the 20 p-value example (exact counts 2 / 2 /
   14), plus a vectorized second form of every procedure on random p-vectors with ties;
3. a second, independent method for every function family: the scalar loop forms of the world generators,
   the repository's ``_p6_oracle.greeks_ladder`` BSM Greeks, a finite difference of V along sigma(S) for the
   shadow gamma (ERRATA GV-05), the diffusive-scaling convergence of Gamma_hat to Gamma_sh, the
   ``_p6_oracle.econ`` loop / matrix OLS and HAC, ``_helpers.bonferroni_z`` and ``_p6_oracle.garch``'s
   z_B_fit, Monte Carlo of the Bonferroni power and FWER (Bonferroni bands), noise-free planted recovery;
4. the golden index: every id of this domain is present with a provenance label, its ERRATA ids exist in
   specs/ERRATA.md, every stored value is recomputed from the oracle (stored on numpy 2.5.5 / scipy 1.18.1;
   cross-venv rtol 1e-11, atol 1e-12 on differences such as max|beta - 1|), the contract's §7.2 assertions
   hold on the stored values, and the contract's printed digits agree at their own printed precision
   (documentation).

Measured runtimes (numpy 2.5.5, other agents running): the whole file ≈ 3-6 s; the slowest test (the
2000-replication planted replay) ≈ 0.4-1.2 s. Nothing is ``slow``.

Sources: Phase 8 interface contract §1.4, §0.3 ID1-ID8, §7.2 (ID-G3 ... ID-G8), Appendix A, Appendix B
(``greeks_labs/track_a.py``); ERRATA GV-05, GV-12, GV-30.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys

import numpy as np
import pytest
from scipy import stats

from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z, independent_seeds, loglog_slope
from dlab.tests._p6_oracle import econ as E
from dlab.tests._p6_oracle import garch as P6G
from dlab.tests._p6_oracle import greeks_ladder as L
from dlab.tests._p8_oracle import ident as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
A = O.SESSIONS_PER_YEAR


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB_PREFIXES = ("dlab.tests._helpers", "dlab.tests._p5_oracle", "dlab.tests._p6_oracle",
                         "dlab.tests._p7_oracle", "dlab.tests.oracles")


def _imports(source: str) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(("." * node.level) + (node.module or ""))
    return mods


def _allowed_dlab(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in ALLOWED_DLAB_PREFIXES)


def _bad_imports(source: str) -> list[str]:
    bad = []
    for name in _imports(source):
        top = name.split(".")[0]
        if _allowed_dlab(name) or top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_relative_and_third_party_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.attribution import panel\n"
           "from . import greeks\nimport dlab.tests._p6_oracle.econ\nfrom dlab.tests._p7_oracle import mc\n"
           "import statsmodels.api\nfrom dlab.tests._p8_oracle import risk\n\ndef f():\n"
           "    import dlab.greeks.shadow\n    from dlab.tests._helpersx import y\n")
    assert _bad_imports(src) == [".", "dlab.attribution", "dlab.greeks.shadow", "dlab.tests._helpersx",
                                 "dlab.tests._p8_oracle", "statsmodels.api"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    bad = _bad_imports(pathlib.Path(O.__file__).read_text(encoding="utf-8"))
    assert not bad, f"_p8_oracle/ident.py imports {bad}"


def test_package_init_has_no_imports():
    init = pathlib.Path(O.__file__).with_name("__init__.py").read_text(encoding="utf-8")
    assert not _imports(init) - {"__future__"}


def test_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert not missing, missing


# --------------------------------------------------------------------------------------------- #
# 2. the contract §1.4 row: multiple testing on the 20 p-value example
# --------------------------------------------------------------------------------------------- #
def test_row_counts_on_the_20_pvalue_example():
    counts = {m: O.adjust(O.P20, m)["n_reject"] for m in O.MULTIPLE_TESTING}
    assert counts == {"bonferroni": 2, "holm": 2, "bh": 14}
    bh = O.bh(O.P20)
    assert np.flatnonzero(bh["reject"]).tolist() == list(range(14))   # P20 is sorted: the 14 smallest


def _vector_forms(p, alpha):
    """Textbook vectorized forms (an independent second implementation of each procedure)."""
    m = p.size
    order = np.argsort(p, kind="stable")
    ps = p[order]
    i = np.arange(1, m + 1)
    out = {}
    out["bonferroni"] = (np.minimum(1.0, m * p), p <= alpha / m)
    h_adj_sorted = np.maximum.accumulate(np.minimum(1.0, (m - i + 1) * ps))
    h_adj = np.empty(m)
    h_adj[order] = h_adj_sorted
    out["holm"] = (h_adj, h_adj <= alpha)
    b_adj_sorted = np.minimum(1.0, np.minimum.accumulate((ps * m / i)[::-1])[::-1])
    b_adj = np.empty(m)
    b_adj[order] = b_adj_sorted
    out["bh"] = (b_adj, b_adj <= alpha)
    return out


def test_procedures_match_vectorized_forms_on_random_pvalues_with_ties():
    gens = independent_seeds(40, base=8011)
    for g in gens:
        m = int(g.integers(1, 60))
        p = g.uniform(0.0, 0.2, m) ** 2
        if m > 3:
            p[1] = p[0]                                    # a tie
            p[-1] = 1.0
        alpha = float(g.choice([0.01, 0.05, 0.1]))
        ref = _vector_forms(p, alpha)
        for meth in O.MULTIPLE_TESTING:
            got = O.adjust(p, meth, alpha)
            assert_close(got["adjusted"], ref[meth][0], rtol=1e-14, atol=1e-300, label=meth)
            assert got["reject"].tolist() == ref[meth][1].tolist(), (meth, m, alpha)
            assert got["n_reject"] == int(got["reject"].sum()) and got["m"] == m
        b, h, q = (O.adjust(p, k, alpha)["reject"] for k in ("bonferroni", "holm", "bh"))
        assert np.all(h[b]) and np.all(q[h])               # Bonferroni ⊆ Holm ⊆ BH


def test_multiple_testing_input_errors():
    for bad in ([], [[0.1]], [0.1, np.nan], [0.1, 1.5], [-0.1]):
        with pytest.raises(ValueError):
            O.bh(bad)
    with pytest.raises(ValueError):
        O.adjust(O.P20, "hochberg")
    with pytest.raises(ValueError):
        O.holm(O.P20, alpha=1.0)
    with pytest.raises(ValueError):
        O.z_B(0)


# --------------------------------------------------------------------------------------------- #
# 3a. Greeks and the shadow gamma
# --------------------------------------------------------------------------------------------- #
LADDER_KEYS = ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm", "veta", "speed", "zomma",
               "color", "ultima")


@pytest.mark.parametrize("cp,right", [(1, "call"), (-1, "put")])
def test_bs_greeks_match_the_p6_ladder_and_the_scalar_form(cp, right):
    S = np.array([80.0, 95.0, 100.0, 104.0, 130.0])
    K, T, r, q, sig = 100.0, np.array([0.02, 0.1, 0.5, 1.0, 2.0]), 0.04, 0.015, 0.22
    mine = O.bs_greeks(S, K, T, r, r - q, sig, cp)
    lad = L.bs_greeks(S, K, T, r, sig, q, right)
    assert_close(mine["V"], lad["price"], rtol=1e-12, atol=1e-13, label="V")
    for k in LADDER_KEYS:
        assert_close(mine[k], lad[k], rtol=1e-11, atol=1e-13, label=k)
    for i in range(S.size):
        sc = O.bs_greeks_scalar(float(S[i]), K, float(T[i]), r, r - q, sig, cp)
        for k in ("V",) + LADDER_KEYS:
            assert_close(sc[k], mine[k][i], rtol=1e-12, atol=1e-13, label=f"scalar {k}")


@pytest.mark.parametrize("m,ns", [(0.9, 10.0), (1.0, 30.0), (1.1, 90.0)])
def test_shadow_gamma_is_the_second_derivative_along_the_linear_vol_rule(m, ns):
    """GV-05: Gamma_sh = d^2 V / dS^2 along sigma(S) = sigma0 + s (S - S0)/S0 (linear rule), central FD."""
    S0, sig0, s, tau = 100.0, 0.18, -0.8, ns / A
    K = S0 * m

    def V(S):
        return float(O.bs_greeks(S, K, tau, 0.0, 0.0, sig0 + s * (S - S0) / S0)["V"])

    eps = 1e-2
    fd = (V(S0 + eps) - 2.0 * V(S0) + V(S0 - eps)) / (eps * eps)
    g = O.bs_greeks(S0, K, tau, 0.0, 0.0, sig0)
    assert_close(float(O.shadow_gamma(g["gamma"], g["vanna"], g["volga"], s, S0)), fd, rtol=2e-5)


def test_bs_greeks_reject_a_bad_right():
    with pytest.raises(ValueError):
        O.bs_greeks(100.0, 100.0, 0.5, 0.0, 0.0, 0.2, cp=0)
    with pytest.raises(ValueError):
        O.bs_greeks_scalar(100.0, 100.0, 0.5, 0.0, 0.0, 0.2, cp=2)


# --------------------------------------------------------------------------------------------- #
# 3b. BS world (ID-G3)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("horizon", list(O.HORIZONS))
def test_bs_world_loop_equals_vector_form(horizon):
    kw = dict(horizon=horizon, n=400, seed=99, mu=0.03, r=0.02, q=0.01, sigma=0.25)
    v = O.bs_world_pairs(**kw)
    lp = O.bs_world_pairs_loop(**kw)
    for k in ("K", "tau", "S1", "dS", "V0", "delta", "gamma", "vega", "theta", "speed", "charm", "color"):
        assert_close(lp[k], v[k], rtol=1e-12, atol=1e-13, label=k)  # loop vs vector order: Linux CI 1.4e-14
    for k in ("dV", "y"):
        assert_close(lp[k], v[k], rtol=1e-9, atol=1e-12, label=k)


def test_bs_world_draws_follow_the_reader_stream():
    dr = O.bs_world_draws(1000, seed=12345)
    rng = np.random.default_rng(12345)
    assert_close(dr["u"], rng.uniform(0.9, 1.1, 1000), rtol=1e-15)
    assert_close(dr["tau"], rng.choice(np.array([10.0, 30.0, 90.0]) / A, 1000), rtol=1e-15)
    assert_close(dr["z"], rng.standard_normal(1000), rtol=1e-15)
    assert set(np.round(dr["tau"] * A, 9)) == {10.0, 30.0, 90.0}


def test_r1_lstsq_matches_the_p6_loop_and_matrix_ols():
    pairs = O.bs_world_pairs(horizon="1h", n=300, seed=5)
    X = O.r1_design(pairs)
    mine = O.ols_lstsq(pairs["dV"], X)
    for ref in (E.ols_matrix(pairs["dV"], X), E.ols_loop(pairs["dV"], X)):
        assert_close(mine["params"], ref["params"], rtol=1e-10)
        assert_close(mine["bse"], ref["bse"], rtol=1e-8)


def test_r1_betas_tend_to_one_as_the_horizon_shrinks():
    devs = [O.r1_bs_world(horizon=h, n=4000, seed=3)["max_abs_dev"] for h in ("1d", "1h", "5min")]
    assert devs[0] > devs[1] > devs[2]
    assert devs[2] < 1e-3


def test_world_input_errors():
    with pytest.raises(ValueError):
        O.bs_world_pairs(horizon="1w", n=10)
    with pytest.raises(ValueError):
        O.bs_world_pairs(horizon=20.0 / A, n=10)           # longer than the 10-session contracts
    with pytest.raises(ValueError):
        O.bs_world_draws(0)


# --------------------------------------------------------------------------------------------- #
# 3c. linear spot-vol world (ID-G4 / ID-G5)
# --------------------------------------------------------------------------------------------- #
def test_linear_world_loop_equals_vector_form():
    v, lp = O.linear_world(), O.linear_world_loop()
    assert v["keys"] == lp["keys"]
    for k in ("gamma_bs", "gamma_sh"):
        assert_close(lp[k], v[k], rtol=1e-12, label=k)
    assert_close(lp["gamma_hat"], v["gamma_hat"], rtol=1e-9, label="gamma_hat")
    assert_close(lp["corr_sh"], v["corr_sh"], rtol=1e-10)


def test_gamma_hat_converges_to_shadow_gamma_under_diffusive_scaling():
    """Moves x f and dt x f^2 (diffusive scaling): max|Gamma_hat/Gamma_sh - 1| falls at order 2 in f."""
    f = np.array([0.5, 0.25, 0.125, 0.0625])
    err = [np.max(np.abs((lambda w: w["gamma_hat"] / w["gamma_sh"] - 1.0)(
        O.linear_world(moves=tuple(np.array(O.LINEAR_MOVES) * x), dt=x * x / A)))) for x in f]
    assert 1.8 <= loglog_slope(f, err) <= 2.2, err


def test_zero_beta_world_recovers_bs_gamma():
    w = O.linear_world(s=0.0, moves=tuple(np.array(O.LINEAR_MOVES) * 0.05), dt=0.0025 / A)
    assert_close(w["gamma_sh"], w["gamma_bs"], rtol=1e-15)
    assert_close(w["gamma_hat"], w["gamma_bs"], rtol=5e-3)


@pytest.mark.parametrize("r,q,s", [(0.05, 0.0, 0.0), (0.05, 0.02, -0.8), (0.0, 0.03, -0.8)])
def test_linear_world_with_carry_uses_the_unfinanced_residual(r, q, s):
    """Integrator cross-area fix (review R4-IG-01): with carry, the R2 residual is dV - Delta dS - vega dsigma
    - Theta dt (BSM Theta already carries r V - b S Delta, ERRATA GP-03); subtracting it from the financed y
    counts the financing twice. Expected values are computed here from the oracle's BSM by explicit sums."""
    S0, sigma0, dt = 100.0, 0.18, 1.0 / A
    dS = S0 * np.asarray(O.LINEAR_MOVES, dtype=float)
    dsig = s * dS / S0
    x = 0.5 * dS ** 2
    ref = []
    for m in O.LINEAR_MONEYNESS:
        for ns in O.TAUS_SESSIONS:
            g0 = O.bs_greeks(S0, S0 * float(m), float(ns) / A, r, r - q, sigma0)
            V1 = O.bs_greeks(S0 + dS, S0 * float(m), float(ns) / A - dt, r, r - q, sigma0 + dsig)["V"]
            e = V1 - float(g0["V"]) - float(g0["delta"]) * dS - float(g0["vega"]) * dsig - float(g0["theta"]) * dt
            ref.append(float(np.sum(e * x) / np.sum(x * x)))
    w = O.linear_world(s=s, r=r, q=q)
    assert_close(w["gamma_hat"], ref, rtol=1e-12)
    w0 = O.linear_world(s=s)
    shift = (w["gamma_hat"] / w["gamma_sh"] - 1.0) - (w0["gamma_hat"] / w0["gamma_sh"] - 1.0)
    assert np.max(np.abs(shift)) <= 1e-2, shift       # the double-counted financing shifts it by +0.08 ... +0.20


def test_corr_matches_numpy_corrcoef():
    g = np.random.default_rng(1)
    a, b = g.standard_normal(30), g.standard_normal(30)
    assert_close(O.corr(a, b), np.corrcoef(a, b)[0, 1], rtol=1e-13)
    with pytest.raises(ValueError):
        O.corr(a, b[:5])


def test_mc_world_stream_and_eta_scale():
    """eta_vp 0 makes dsigma = s ret exactly, so the MC Gamma_hat at a tiny horizon approaches Gamma_sh."""
    w = O.linear_world_mc(eta_vp=0.0, n=200, seed=4, horizons=("5min",))["5min"]
    assert_close(w["gamma_hat"], w["gamma_sh"], rtol=5e-2)
    assert w["corr_sh"] > 0.999 > w["corr_bs"]


# --------------------------------------------------------------------------------------------- #
# 3d. OLS / HAC
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("lags", [0, 1, 4])
def test_hac_matches_the_p6_loop_and_matrix_forms(lags):
    g = np.random.default_rng(20 + lags)
    n = 60
    X = np.column_stack([np.ones(n), g.standard_normal(n), g.standard_normal(n)])
    u = np.convolve(g.standard_normal(n + 3), [1.0, 0.6, 0.3, 0.1], mode="valid")
    y = X @ np.array([0.5, -1.0, 2.0]) + u
    mine = O.ols_hac(y, X, lags)
    for ref in (E.ols_loop(y, X, cov="HAC", lags=lags, small_sample=False),
                E.ols_matrix(y, X, cov="HAC", lags=lags, small_sample=False)):
        assert_close(mine["params"], ref["params"], rtol=1e-10)
        assert_close(mine["cov"], ref["cov"], rtol=1e-11, atol=1e-16)
    ss = O.ols_hac(y, X, lags, small_sample=True)
    ref = E.ols_matrix(y, X, cov="HAC", lags=lags, small_sample=True)
    assert_close(ss["bse"], ref["bse"], rtol=1e-11)


def test_ols_input_errors():
    with pytest.raises(ValueError):
        O.ols_lstsq(np.ones(3), np.ones((3, 3)))
    with pytest.raises(ValueError):
        O.ols_lstsq(np.ones(4), np.ones((5, 2)))
    with pytest.raises(ValueError):
        O.hac_meat(np.ones((5, 1)), np.ones(5), -1)


# --------------------------------------------------------------------------------------------- #
# 3e. z_B, power, FWER
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("m,alpha", [(1, 0.05), (9, 0.05), (15, 0.05), (15, 0.01), (45, 0.05)])
def test_z_b_matches_helpers(m, alpha):
    assert_close(O.z_B(m, alpha), bonferroni_z(m, alpha), rtol=1e-14)


def test_z_b_15_matches_the_p6_garch_z_b_fit():
    """Appendix A: z_B(15, .05) = z_B(3, .01) = _p6_oracle z_B_fit (alpha / 2m equal)."""
    assert_close(O.z_B(15, 0.05), P6G.recovery_bands()["z_B_fit"], rtol=1e-14)


def test_power_formula_by_scipy_and_monte_carlo():
    d = np.array([0.0, 2.0, 3.0, 4.0, 5.0])
    zb = O.z_B(15, 0.05)
    p = O.bonferroni_power(d, 15)
    assert_close(p, stats.norm.sf(zb - d) + stats.norm.cdf(-zb - d), rtol=1e-13)
    assert_close(p[0], 0.05 / 15, rtol=1e-13)                # size at delta 0
    assert isinstance(O.bonferroni_power(2.0, 15), float)
    n = 200_000
    gens = independent_seeds(d.size, base=8012)
    hits = np.array([np.mean(np.abs(g.standard_normal(n) + x) > zb) for g, x in zip(gens, d)])
    assert_mc_within(hits, np.sqrt(p * (1 - p) / n), p, n_tests=d.size, alpha=0.01, label="power MC")


def test_fwer_forms():
    assert_close(O.fwer_normal(9, 15, 0.05), 1.0 - (1.0 - 0.05 / 15) ** 9, rtol=1e-15)
    assert O.fwer_t(9, 15, 0.05, df=499) > O.fwer_normal(9, 15, 0.05)
    assert_close(O.fwer_t(9, 15, 0.05, df=1e9), O.fwer_normal(9, 15, 0.05), rtol=1e-6)
    n = 100_000
    g = np.random.default_rng(8013)
    hit = np.mean(np.any(np.abs(g.standard_normal((n, 9))) > O.z_B(15, 0.05), axis=1))
    f = O.fwer_normal(9, 15, 0.05)
    assert_mc_within(hit, math.sqrt(f * (1 - f) / n), f, label="FWER MC")


# --------------------------------------------------------------------------------------------- #
# 3f. planted exposures
# --------------------------------------------------------------------------------------------- #
def test_planted_sample_noise_free_recovery_and_stream():
    c = np.array([[1.5, -0.5], [0.0, 2.0], [0.3, 0.0]])
    smp = O.planted_exposure_sample(c, 50, 0.0, 77)
    for b in range(3):
        assert_close(O.ols_lstsq(smp["y"][b], smp["x"][b])["params"], c[b], rtol=1e-10, atol=1e-12)
    g = np.random.default_rng(77)
    assert_close(smp["x"], g.standard_normal((3, 50, 2)), rtol=1e-15)
    assert_close(smp["e"], g.standard_normal((3, 50)), rtol=1e-15)
    with pytest.raises(ValueError):
        O.planted_exposure_sample(c, 1, 1.0, 0)


def test_planted_size_power_small_run_is_consistent():
    o = O.planted_size_power(reps=200, n_planted=0, seed=11)
    assert math.isnan(o["power_planted"]) and 0.0 <= o["fwer"] <= 0.2
    assert_close(o["fwer_ref"], O.fwer_normal(15, 15), rtol=1e-15)
    with pytest.raises(ValueError):
        O.planted_size_power(reps=10, n_planted=15)


# --------------------------------------------------------------------------------------------- #
# 4. golden index, replay, §7.2 assertions, printed digits
# --------------------------------------------------------------------------------------------- #
DOMAIN_IDS = ("ID-G3", "ID-G4", "ID-G5", "ID-G7", "ID-G8")


def test_every_domain_id_is_indexed_with_a_label():
    assert tuple(G) == DOMAIN_IDS
    assert {i for ids in O.APPENDIX_A_ROWS.values() for i in ids} == set(DOMAIN_IDS)
    for gid, g in G.items():
        assert g.label.startswith("own"), (gid, g.label)
        assert g.values and g.where and g.setup and g.note, gid
    assert G["ID-G3"].errata == ("GV-12",)


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.M))
    for gid, g in G.items():
        assert set(g.errata) <= headings, (gid, set(g.errata) - headings)
    assert {"GV-05", "GV-12", "GV-14", "GV-30"} <= headings


def test_golden_mappings_are_read_only():
    with pytest.raises(TypeError):
        G["ID-G3"].values["1d"]["max_abs_dev"] = 0.0                    # type: ignore[index]
    with pytest.raises(TypeError):
        G["ID-G7"].values["bh"]["n_reject"] = 0                        # type: ignore[index]
    with pytest.raises(TypeError):
        G["ID-G4"].setup["s"] = 0.0                                    # type: ignore[index]


@pytest.mark.parametrize("horizon", list(O.HORIZONS))
def test_id_g3_replay(horizon):
    st = G["ID-G3"].values[horizon]
    o = O.r1_bs_world(horizon=horizon)
    assert_close(o["beta"], st["beta"], rtol=1e-11, label="beta")
    assert_close(o["max_abs_dev"], st["max_abs_dev"], atol=1e-12, label="max|beta-1|")
    oh = O.r1_bs_world(horizon=horizon, include_higher_order=True)
    # 5-min color column: |row of pinv(X)| = 2.5e4, so eps S in dV moves its beta by ~5e-10 (AVX-512 CI 2.0e-10,
    # 1-ulp noise 3.4e-10); the other coefficients are better conditioned and keep rtol 1e-9
    n = 5 if horizon == "5min" else 6
    assert_close(oh["beta"][:n], st["beta_higher_order"][:n], rtol=1e-9, label="higher order (documentation)")
    assert_close(oh["beta"][n:], st["beta_higher_order"][n:], atol=2e-9, label="5-min color (documentation)")


def test_id_g3_stored_values_sit_inside_the_contract_bands():
    bands = {"5min": 2e-4, "1h": 1e-3, "1d": 1.5e-2}
    devs = [G["ID-G3"].values[h]["max_abs_dev"] for h in O.HORIZONS]
    for h, dev in zip(O.HORIZONS, devs):
        assert dev <= bands[h], (h, dev)
    assert devs == sorted(devs)


def test_id_g4_replay_and_contract_assertions():
    st = G["ID-G4"].values
    w = O.linear_world()
    for k in ("gamma_bs", "gamma_sh", "gamma_hat", "se"):
        assert_close(w[k], st[k], rtol=1e-11, label=k)
    for k in ("corr_bs", "corr_sh"):
        assert_close(w[k], st[k], rtol=1e-11, label=k)
    gh, gs = np.array(st["gamma_hat"]), np.array(st["gamma_sh"])
    assert np.max(np.abs(gh / gs - 1.0)) <= 0.10
    assert st["corr_sh"] >= 0.99 and st["corr_sh"] - st["corr_bs"] >= 0.1
    assert w["keys"][7] == O.G4_CELL


@pytest.mark.parametrize("horizon", ["1h", "1d"])
def test_id_g5_replay_and_contract_thresholds(horizon):
    st = G["ID-G5"].values[horizon]
    w = O.linear_world_mc()[horizon]
    for k in ("corr_bs", "corr_sh", "max_abs_z_sh", "max_abs_z_bs"):
        assert_close(w[k], st[k], rtol=1e-10, label=k)
    assert_close(w["gamma_hat"], st["gamma_hat"], rtol=1e-11)
    assert_close(w["se"], st["se"], rtol=1e-10)
    assert st["corr_sh"] >= 0.99 and st["corr_sh"] - st["corr_bs"] >= 0.1


def test_id_g7_replay():
    st = G["ID-G7"].values
    for (m, a), v in st["z_B"].items():
        assert_close(O.z_B(m, a), v, rtol=1e-13)
        assert_close(O.fwer_normal(m, m, a), st["fwer_independent"][(m, a)], rtol=1e-13)
    for d, v in st["power_m15_a05"].items():
        assert_close(O.bonferroni_power(d, 15, 0.05), v, rtol=1e-12)
    for meth in O.MULTIPLE_TESTING:
        r = O.adjust(O.P20, meth)
        assert r["n_reject"] == st[meth]["n_reject"]
        assert_close(r["adjusted"], st[meth]["adjusted"], rtol=1e-14)


def test_id_g8_replay_and_contract_bands():
    st = G["ID-G8"].values
    o = O.planted_size_power()
    for k in ("fwer", "power_planted", "power"):
        assert_close(o[k], st[k], rtol=1e-12, atol=1e-15, label=k)
    for k in ("fwer_ref", "fwer_ref_t", "power_ref", "fwer_se_ref", "z_B"):
        assert_close(o[k], st[k], rtol=1e-11, label=k)
    # the §7.2 bands at 2000 reps (two statements): the stored MC values agree with their references
    zb = bonferroni_z(2, 0.01)
    assert abs(st["fwer"] - st["fwer_ref"]) <= zb * st["fwer_se_ref"]
    assert abs(st["fwer"] - st["fwer_ref_t"]) <= zb * st["fwer_se_ref"]
    pr = st["power_ref"]
    assert abs(st["power_planted"] - pr) <= zb * math.sqrt(pr * (1 - pr) / (2000 * 6))


#: (value, printed): contract §7.2 / Appendix A digits (documentation; half a unit in the last place)
PRINTED = [
    (G["ID-G3"].values["5min"]["max_abs_dev"], "7.711e-05"),
    (G["ID-G3"].values["1h"]["max_abs_dev"], "2.658e-04"),
    (G["ID-G3"].values["1d"]["max_abs_dev"], "1.059e-03"),
    (G["ID-G4"].values["corr_bs"], "0.864676"),
    (G["ID-G4"].values["corr_sh"], "0.999379"),
    (G["ID-G4"].values["gamma_bs"][7], "0.06420485"),
    (G["ID-G4"].values["gamma_sh"][7], "0.06309947"),
    (G["ID-G4"].values["gamma_hat"][7], "0.06386542"),
    (G["ID-G5"].values["1h"]["corr_bs"], "0.8556"),
    (G["ID-G5"].values["1h"]["corr_sh"], "1.0000"),
    (G["ID-G5"].values["1d"]["corr_bs"], "0.8658"),
    (G["ID-G5"].values["1d"]["corr_sh"], "0.9992"),
    (G["ID-G7"].values["z_B"][(9, 0.05)], "2.7729212946"),
    (G["ID-G7"].values["z_B"][(15, 0.05)], "2.9351994689"),
    (G["ID-G7"].values["z_B"][(15, 0.01)], "3.4029328354"),
    (G["ID-G7"].values["z_B"][(45, 0.05)], "3.2607674884"),
    (G["ID-G7"].values["power_m15_a05"][2.0], "0.1748431564"),
    (G["ID-G7"].values["power_m15_a05"][3.0], "0.5258335922"),
    (G["ID-G7"].values["power_m15_a05"][4.0], "0.8565168976"),
    (G["ID-G7"].values["power_m15_a05"][5.0], "0.9805290612"),
    (G["ID-G7"].values["bh"]["adjusted"][0], "0.002"),
    (G["ID-G7"].values["bh"]["adjusted"][1], "0.008"),
    (G["ID-G7"].values["bh"]["adjusted"][2], "0.0168"),
    (G["ID-G8"].values["fwer"], "0.0335"),
    (G["ID-G8"].values["fwer_se_ref"], "0.0038"),
    (G["ID-G8"].values["power_ref"], "0.8565"),
]


def _decimals(printed: str) -> float:
    mant, _, exp = printed.partition("e")
    dec = len(mant.split(".")[1]) if "." in mant else 0
    return 10.0 ** (-dec + (int(exp) if exp else 0))


@pytest.mark.parametrize("value,printed", PRINTED, ids=[p for _, p in PRINTED])
def test_contract_printed_digits_are_documentation(value, printed):
    assert_close(value, float(printed), atol=0.5 * _decimals(printed) * (1 + 1e-9), label=printed)


def test_contract_fwer_reference_print():
    """ID-G8 prints the normal-law FWER 1 - (1 - .05/15)^9 as 0.02961; the value is 0.0296031 (0.02960 at
    five decimals): a last-digit rounding slip in the contract text (documentation only; the oracle value
    is the formula's)."""
    assert_close(G["ID-G8"].values["fwer_ref"], 0.02961, atol=1e-5)
    assert_close(G["ID-G8"].values["fwer_ref"], 0.02960, atol=5e-6)


def test_contract_t_fwer_note():
    """The contract's 't(n - k) value ~ 0.0308' (ID-G8) is 0.03095 with df 499 (two significant digits
    agree: 0.031); recorded in the module docstring, both values lie inside the 2000-rep band."""
    assert_close(G["ID-G8"].values["fwer_ref_t"], 0.0308, atol=5e-4)
