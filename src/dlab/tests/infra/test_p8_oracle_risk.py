"""Self-test of the Phase 8 P-scenario / VaR oracle ``dlab.tests._p8_oracle.risk`` (sub-gate G0-risk).

The oracle is the golden source for B9 (``dlab.exposure.p_scenarios`` and ``viz.risk``), so it is validated
here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source);
2. the contract §1.4 row of this domain: conditional-normal VaR / ES vs a 2e5-draw sample within the binomial
   band, z ≤ z_B(4, .01);
3. a second, independent method for every function family: ES closed form vs quadrature, own Black-Scholes and
   Greeks vs ``_p6_oracle.greeks_ladder`` and central differences, the quantile mapping vs the P&L CDF, Taylor
   level-A ES in closed form, toy-book and GARCH Monte Carlo (Bonferroni bands), the loop estimators vs numpy
   (``inverted_cdf``) and vectorized formulas, the order-statistic CI against its exact binomial coverage and a
   coverage simulation, the ES SE against the replication spread, the CIR moments vs ``scipy.stats.ncx2``;
4. the golden index: every numeric id of this domain is present with a provenance label, its ERRATA ids exist
   in specs/ERRATA.md, every stored constant is recomputed from the oracle (rtol 1e-11 across venvs), and the
   contract's printed digits agree at their own printed precision (they are documentation).

Measured runtimes (laptop shared with other agents): the whole file ≈ 2–3 s on numpy 2.5.5 and on the 1.26
floor; the slowest test ≈ 0.6–0.7 s (the ES-SE replication spread). Nothing is marked slow.

Sources: Phase 8 interface contract §0.3 VR1–VR8, §1.4, §10.2 (VR-G1 … VR-G7, VR-G10), Appendix A, Appendix B;
ERRATA HP-21, GP-09, GP-16, GP-24, DO-17, RV-17, RV-22, GV-07.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys

import numpy as np
import pytest
from scipy import integrate, special, stats

from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z, independent_seeds
from dlab.tests._p6_oracle import greeks_ladder as GL
from dlab.tests._p8_oracle import risk as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
V = {gid: G[gid].values for gid in G}
S2 = O.VR_G2_SETUP
BOOK = dict(O.VR_G3_BOOK)
MU, SIG2 = O.VR_G3_SETUP["mu"], O.VR_G3_SETUP["sigma2"]
NOTIONAL = S2["S0"] * S2["n_shares"]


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
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nimport dlab\n"
           "from dlab.exposure import p_scenarios\nfrom . import heston93\nimport pandas\n"
           "def f():\n    from dlab.volforecast import garch\n")
    assert _bad_imports(src) == [".", "dlab", "dlab.exposure", "dlab.volforecast", "pandas"]
    assert _bad_imports("from dlab.tests._p6_oracle import garch\nimport dlab.tests.oracles.heston_lewis\n") == []
    assert _bad_imports("from dlab.tests._p6_oracle_evil import x\n") == ["dlab.tests._p6_oracle_evil"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert _bad_imports(src) == []
    assert not any(m.startswith("dlab") or m.startswith(".") for m in _imports(src))


def test_public_names_exist():
    for name in O.__all__:
        assert hasattr(O, name), name


# --------------------------------------------------------------------------------------------- #
# 2. contract §1.4 row: conditional-normal VaR / ES vs a 2e5-draw sample
# --------------------------------------------------------------------------------------------- #
def test_row_conditional_normal_var_es_vs_a_2e5_sample_within_the_binomial_band():
    n = 200_000
    zmax = bonferroni_z(4, 0.01)
    rngs = independent_seeds(2, base=8_0001)
    s = math.sqrt(S2["sigma2"])
    for a, rng in zip(O.ALPHAS, rngs):
        R = S2["mu"] + s * rng.standard_normal(n)
        pnl = NOTIONAL * np.expm1(R)
        exact = O.cn_equity_var_es(S2["mu"], S2["sigma2"], a, S0=S2["S0"], n_shares=S2["n_shares"])
        var_hat = O.var_order_stat(pnl, a)
        # F(VaR̂) = P(PnL <= -VaR̂) under the exact law; binomial band of an empirical quantile
        F = float(special.ndtr((math.log1p(-var_hat / NOTIONAL) - S2["mu"]) / s))
        assert abs(F - a) / math.sqrt(a * (1 - a) / n) <= zmax, (a, F)
        lo, hi = O.quantile_band(a, n, zmax)
        assert lo <= F <= hi
        es_hat = O.es_acerbi_tasche(pnl, a)
        assert abs(es_hat - exact["es"]) / O.es_se(pnl, a) <= zmax, (a, es_hat, exact["es"])


# --------------------------------------------------------------------------------------------- #
# 3. second methods
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("a", [0.001, 0.01, 0.025, 0.1, 0.3])
@pytest.mark.parametrize("mu,sigma2", [(3e-4, 1.5e-4), (-2e-3, 4e-3), (0.0, 1e-6)])
def test_cn_es_closed_form_equals_quadrature(a, mu, sigma2):
    exact = O.cn_equity_var_es(mu, sigma2, a)
    assert_close(exact["es"], O.cn_equity_es_quad(mu, sigma2, a), rtol=1e-10)
    assert exact["es"] > exact["var"] > -NOTIONAL * math.expm1(mu)  # tail beyond VaR beyond the median
    assert_close(exact["logret_quantile"], stats.norm.ppf(a, mu, math.sqrt(sigma2)), rtol=1e-13)


@pytest.mark.parametrize("a", [0.01, 0.025, 0.2])
def test_simple_normal_es_equals_quadrature(a):
    mu, sig = 3e-4, 0.0125
    r = O.simple_normal_var_es(mu, sig, a)
    q = mu + sig * stats.norm.ppf(a)
    val, _ = integrate.quad(lambda x: x * stats.norm.pdf(x, mu, sig), mu - 14 * sig, q, epsabs=1e-16,
                            epsrel=1e-13)
    assert_close(r["es"], -NOTIONAL * val / a, rtol=1e-10)
    assert_close(r["var"], -NOTIONAL * q, rtol=1e-13)


CELLS_BS = [(100.0, 100.0, 0.25, 0.03, 0.2, 0.0), (97.2, 100.0, 0.25 - 1 / 365, 0.03, 0.2, 0.0),
            (120.0, 100.0, 1.0, 0.05, 0.35, 0.02), (80.0, 100.0, 0.1, -0.01, 0.15, 0.03)]


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("cell", CELLS_BS)
def test_own_bs_and_greeks_match_the_p6_ladder_oracle(cell, right):
    S, K, T, r, sig, q = cell
    assert_close(O.bs_price(S, K, T, r, sig, q, right), GL.bs(S, K, T, r, sig, q, right), rtol=1e-12)
    g, ref = O.bs_greeks(S, K, T, r, sig, q, right), GL.bs_greeks(S, K, T, r, sig, q, right)
    for k in ("delta", "gamma", "theta"):
        assert_close(g[k], ref[k], rtol=1e-12, atol=1e-14, label=k)


@pytest.mark.parametrize("cell", CELLS_BS)
def test_greeks_by_central_differences(cell):
    S, K, T, r, sig, q = cell
    g = O.bs_greeks(S, K, T, r, sig, q)
    hS, hT = 1e-4 * S, 1e-5
    p = lambda s_, t_: O.bs_price(s_, K, t_, r, sig, q)
    assert_close(g["delta"], (p(S + hS, T) - p(S - hS, T)) / (2 * hS), rtol=1e-6, atol=1e-10)
    assert_close(g["gamma"], (p(S + hS, T) - 2 * p(S, T) + p(S - hS, T)) / hS**2, rtol=1e-4, atol=1e-8)
    assert_close(g["theta"], -(p(S, T + hT) - p(S, T - hT)) / (2 * hT), rtol=1e-6, atol=1e-8)  # θ = −∂V/∂τ
    # put-call parity
    assert_close(O.bs_price(S, K, T, r, sig, q) - O.bs_price(S, K, T, r, sig, q, "put"),
                 S * math.exp(-q * T) - K * math.exp(-r * T), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("a", O.ALPHAS)
def test_toy_book_quantile_mapping_equals_the_pnl_cdf(a):
    for level in ("full",):
        var = O.toy_book_var(a, mu=MU, sigma2=SIG2, level=level, **BOOK)
        assert_close(O.toy_book_pnl_cdf(-var, mu=MU, sigma2=SIG2, **BOOK), a, rtol=1e-12)
    # P&L increasing in R on the relevant range (full, A) and level B's turning point far in the tail
    R = np.linspace(MU - 12 * math.sqrt(SIG2), MU + 12 * math.sqrt(SIG2), 2001)
    for level in ("full", "A", "B"):
        assert np.all(np.diff(O.toy_book_pnl(R, level=level, **BOOK)) > 0), level
    g = O.bs_greeks(BOOK["S0"], BOOK["K"], BOOK["T"], BOOK["r"], BOOK["iv"])
    turn = math.log1p(-g["delta"] / g["gamma"] / BOOK["S0"])          # R at dS = −Δ/Γ
    assert (turn - MU) / math.sqrt(SIG2) < -10.0
    dS_q = BOOK["S0"] * math.expm1(O.normal_logret_quantile(MU, SIG2, a))
    back = math.log1p((-2.0 * g["delta"] / g["gamma"] - dS_q) / BOOK["S0"])  # level B back at its q_α value
    assert (back - MU) / math.sqrt(SIG2) < -20.0


@pytest.mark.parametrize("a", O.ALPHAS)
def test_toy_book_level_a_es_closed_form(a):
    """Level A is linear in dS: ES_A = −(Δ(E[S1 | R ≤ q] − S0) + Θh), E[S1 | R ≤ q] = S0 e^{μ+σ²/2}Φ(z − σ)/α."""
    s = math.sqrt(SIG2)
    z = stats.norm.ppf(a)
    g = O.bs_greeks(BOOK["S0"], BOOK["K"], BOOK["T"], BOOK["r"], BOOK["iv"])
    eS1 = BOOK["S0"] * math.exp(MU + 0.5 * SIG2) * special.ndtr(z - s) / a
    closed = -(g["delta"] * (eS1 - BOOK["S0"]) + g["theta"] * BOOK["h"])
    assert_close(O.toy_book_es(a, mu=MU, sigma2=SIG2, level="A", **BOOK), closed, rtol=1e-10)


def test_toy_book_taylor_rule_of_vr_g3():
    for a in O.ALPHAS:
        rep = O.toy_book_report(a, mu=MU, sigma2=SIG2, **BOOK)
        err_a, err_b = abs(rep["var_A"] - rep["var_full"]), abs(rep["var_B"] - rep["var_full"])
        assert err_b <= 5e-3 and err_b < err_a, (a, err_a, err_b)
        assert rep["es_full"] > rep["var_full"] > 0
    # level A is not delta-only: theta enters with h
    rep = O.toy_book_report(0.01, mu=MU, sigma2=SIG2, **BOOK)
    th = O.bs_greeks(BOOK["S0"], BOOK["K"], BOOK["T"], BOOK["r"], BOOK["iv"])["theta"]
    assert_close(rep["var_A"] - rep["var_delta"], -th * BOOK["h"], rtol=1e-10)


def test_toy_book_mc_var_and_es_within_bands():
    n = 200_000
    zmax = bonferroni_z(4, 0.01)
    rngs = independent_seeds(2, base=8_0101)
    s = math.sqrt(SIG2)
    for a, rng in zip(O.ALPHAS, rngs):
        pnl = O.toy_book_pnl(MU + s * rng.standard_normal(n), level="full", **BOOK)
        var_hat = O.var_order_stat(pnl, a)
        F = O.toy_book_pnl_cdf(-var_hat, mu=MU, sigma2=SIG2, **BOOK)
        assert abs(F - a) / math.sqrt(a * (1 - a) / n) <= zmax, (a, F)
        es = O.toy_book_es(a, mu=MU, sigma2=SIG2, level="full", **BOOK)
        assert_mc_within(O.es_acerbi_tasche(pnl, a), O.es_se(pnl, a), es, n_tests=4, label=f"ES a={a}")


# --- estimators ------------------------------------------------------------------------------- #
def test_vr_g1_estimator_conventions_by_hand():
    pnl = np.arange(-50.0, 50.0)
    # alpha .025: k = 3 -> X_(3) = -48; m = 2.5 -> (-50 - 49 - 0.5*48)/2.5
    assert_close(O.var_order_stat(pnl, 0.025), 48.0, atol=1e-12)
    assert_close(O.es_acerbi_tasche(pnl, 0.025), (50 + 49 + 0.5 * 48) / 2.5, atol=1e-12)
    assert_close(O.es_mean_worst_k(pnl, 0.025), 49.0, atol=1e-12)
    assert_close(O.var_order_stat(pnl, 0.01), 50.0, atol=1e-12)
    assert_close(O.es_acerbi_tasche(pnl, 0.01), 50.0, atol=1e-12)
    assert_close(O.var_order_stat(pnl, 0.05), 46.0, atol=1e-12)
    assert_close(O.es_acerbi_tasche(pnl, 0.05), (50 + 49 + 48 + 47 + 46) / 5, atol=1e-12)
    assert_close(O.var_numpy_linear(pnl, 0.025), 47.525, rtol=1e-12)
    assert_close(O.var_es_loop(pnl, (0.025,))[0.025], [48.0, 49.2], rtol=1e-14)


def test_var_order_stat_matches_numpy_inverted_cdf_on_an_alpha_grid():
    rng = np.random.default_rng(8_0201)
    alphas = np.round(np.arange(0.001, 0.5, 0.003), 3)
    for n in (1, 2, 7, 40, 100, 333, 1000):
        x = rng.standard_normal(n)
        ours = np.array([O.var_order_stat(x, a) for a in alphas])
        ref = -np.quantile(x, alphas, method="inverted_cdf")
        assert_close(ours, ref, atol=1e-15, label=f"n={n}")


def test_es_acerbi_tasche_matches_a_vectorized_formula():
    rng = np.random.default_rng(8_0202)
    for n in (5, 100, 1001):
        x = rng.standard_t(4, n)
        xs = np.sort(x)
        for a in (0.01, 0.025, 0.05, 0.123, 0.4):
            m = n * a
            fl = int(np.floor(m))
            ref = -(xs[:fl].sum() + (m - fl) * (xs[fl] if fl < n else 0.0)) / m
            assert_close(O.es_acerbi_tasche(x, a), ref, rtol=1e-12, atol=1e-14)
            assert O.es_acerbi_tasche(x, a) >= O.var_order_stat(x, a) - 1e-12 or m < 1
            if abs(m - round(m)) < 1e-9:
                assert_close(O.es_acerbi_tasche(x, a), O.es_mean_worst_k(x, a), rtol=1e-12)


@pytest.mark.parametrize("n,a,c", [(500, 0.01, 0.95), (2000, 0.025, 0.95), (20_000, 0.01, 0.9), (50, 0.2, 0.99)])
def test_var_ci_ranks_are_equal_tailed_and_cover_at_least_the_level(n, a, c):
    l, u = O.var_ci_ranks(n, a, c)
    assert 1 <= l < u <= n
    assert O.var_ci_coverage(n, a, (l, u)) >= c - 1e-12
    p = 0.5 * (1.0 - c)
    # each tail miss is at most (1 − c)/2: P(B ≤ l − 1) and P(B ≥ u), B ~ Bin(n, α)
    assert stats.binom.cdf(l - 1, n, a) <= p + 1e-15
    assert stats.binom.sf(u - 1, n, a) <= p + 1e-15
    # and l, u are the smallest such ranks (binomial ppf): moving l up or u down breaks a tail bound
    if l > 1:
        assert stats.binom.cdf(l, n, a) > p
    if u < n:
        assert stats.binom.sf(u - 2, n, a) > p


def test_var_ci_empirical_coverage_matches_the_exact_coverage():
    n, a, c, reps = 400, 0.025, 0.9, 3000
    l, u = O.var_ci_ranks(n, a, c)
    exact = O.var_ci_coverage(n, a, (l, u))
    rng = np.random.default_rng(8_0203)
    X = np.sort(rng.standard_normal((reps, n)), axis=1)
    q = stats.norm.ppf(a)
    hit = (X[:, l - 1] <= q) & (q < X[:, u - 1])
    assert abs(hit.mean() - exact) / math.sqrt(exact * (1 - exact) / reps) <= bonferroni_z(1, 0.01)
    lo_loss, hi_loss = O.var_ci(X[0], a, c)
    assert_close([lo_loss, hi_loss], [-X[0, u - 1], -X[0, l - 1]], atol=1e-15)


def test_es_se_matches_the_replication_spread():
    reps, n = 300, 2000
    rng = np.random.default_rng(8_0204)
    X = rng.standard_normal((reps, n))
    for a in O.ALPHAS:
        es = np.array([O.es_acerbi_tasche(x, a) for x in X])
        se = np.array([O.es_se(x, a) for x in X])
        # sd of a 300-replicate sample sd is ≈ 4% relative; the asymptotic formula is O(1/(nα)) off
        assert 0.85 <= float(np.mean(se)) / float(np.std(es, ddof=1)) <= 1.15, a


def test_quantile_band():
    lo, hi = O.quantile_band(0.01, 20_000, 4.0)
    assert_close([lo, hi], [0.01 - 4 * math.sqrt(0.0099 / 20_000), 0.01 + 4 * math.sqrt(0.0099 / 20_000)],
                 rtol=1e-14)


# --- GARCH ------------------------------------------------------------------------------------ #
G4 = dict(O.VR_G4_SETUP)
GKW = {k: G4[k] for k in ("omega", "alpha_g", "beta", "mu", "sigma2_1", "H")}


def test_garch_moments_reduce_to_the_one_session_normal_case():
    m1 = O.garch_h_moments(**dict(GKW, H=1))
    assert_close(m1["var"], G4["sigma2_1"], rtol=1e-15)
    assert_close(m1["mean"], G4["mu"], rtol=1e-15)
    # recursion E σ²_{k+1} = ω + (α + β) E σ²_k
    m = O.garch_h_moments(**GKW)
    ev = [G4["sigma2_1"]]
    for _ in range(G4["H"] - 1):
        ev.append(G4["omega"] + (G4["alpha_g"] + G4["beta"]) * ev[-1])
    assert_close(m["E_sigma2"], ev, rtol=1e-13)
    assert_close(m["var"], math.fsum(ev), rtol=1e-13)


def _garch_mc_checks(n: int, base: int) -> None:
    (rng,) = independent_seeds(1, base=base)
    R = O.garch_simulate_logret(n, seed=rng, **GKW)
    m = O.garch_h_moments(**GKW)
    zmax = bonferroni_z(6, 0.01)
    d = R - R.mean()
    se_var = math.sqrt((np.mean(d**4) - np.mean(d**2) ** 2) / n)
    assert_mc_within([R.mean(), R.var()], [R.std() / math.sqrt(n), se_var], [m["mean"], m["var"]], n_tests=6)
    doc = G["VR-G4"].values["documentation"]["reader_mc_2e6"]
    for a in O.ALPHAS:
        # the reader's 2e6-path log-return quantile lies within the oracle sample's binomial F-band
        F = float(np.mean(R <= doc[f"a{a}"]["logret_quantile"]))
        assert abs(F - a) / math.sqrt(a * (1 - a) / n) <= zmax, (a, F)
        ref = O.garch_sample_var_es(R, a, S0=G4["S0"], n_shares=G4["n_shares"])
        shortcut = V["VR-G4"]["normal_shortcut_var"][f"a{a}"]
        assert shortcut < ref["var"] < ref["es"]           # fat-tailed R_10: the normal shortcut understates


def test_garch_10_session_reference_2e4_paths():
    _garch_mc_checks(20_000, 8_0301)


def test_garch_10_session_reference_2e5_paths():
    """≈ 0.1–0.4 s measured, so not marked slow (the contract's `slow` note is for the builder's 2e5 runs)."""
    _garch_mc_checks(200_000, 8_0302)


def test_garch_simulation_is_seed_reproducible_and_h1_is_normal():
    a = O.garch_simulate_logret(1000, seed=5, **GKW)
    b = O.garch_simulate_logret(1000, seed=np.random.default_rng(5), **GKW)
    assert np.array_equal(a, b)
    R1 = O.garch_simulate_logret(1000, seed=6, **dict(GKW, H=1))
    z = (R1 - G4["mu"]) / math.sqrt(G4["sigma2_1"])
    assert_close(z, np.random.default_rng(6).standard_normal(1000), rtol=1e-12, atol=1e-12)


# --- Heston P, financing ---------------------------------------------------------------------- #
@pytest.mark.parametrize("h", [1 / 252, 10 / 252, 1 / 365, 0.5, 3.0])
@pytest.mark.parametrize("xi", [0.3, 0.6])
def test_cir_moments_equal_the_noncentral_chi2_law(h, xi):
    kw = {"kappa": 3.0, "theta": 0.03, "v0": 0.04, "h": h}
    m, v = O.heston_p_v_moments_ncx2(xi=xi, **kw)
    assert_close(O.heston_p_mean_v(**kw), m, rtol=1e-12)
    assert_close(O.heston_p_var_v(xi=xi, **kw), v, rtol=1e-10)


def test_cir_mean_limits():
    kw = {"kappa": 3.0, "theta": 0.03, "v0": 0.04}
    assert_close(O.heston_p_mean_v(h=0.0, **kw), 0.04, rtol=1e-15)
    assert_close(O.heston_p_mean_v(h=1e3, **kw), 0.03, rtol=1e-15)
    assert_close(O.heston_p_var_v(xi=0.5, h=0.0, **kw), 0.0, atol=1e-18)


def test_financing_premium_identity():
    for base, r, h in ((4.3576193335, 0.03, 1 / 365), (-12.5, 0.05, 10 / 365), (100.0, -0.01, 0.5)):
        assert_close(O.financing_premium(base, r, h), base * (1.0 - math.exp(r * h)), rtol=1e-12)
    assert O.financing_premium(4.0, 0.03, 0.1) < 0 < O.financing_premium(-4.0, 0.03, 0.1)


# --- input policy ----------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [0.0, 0.5, 0.7, -0.01, float("nan")])
def test_alpha_outside_open_interval_raises(bad):
    with pytest.raises(ValueError, match="alpha"):
        O.var_order_stat([1.0, 2.0], bad)
    with pytest.raises(ValueError, match="alpha"):
        O.cn_equity_var_es(0.0, 1e-4, bad)


def test_non_finite_or_empty_samples_raise():
    for bad in ([], [1.0, float("nan")], [float("inf"), 1.0]):
        with pytest.raises(ValueError, match="pnl"):
            O.es_acerbi_tasche(bad, 0.01)
    with pytest.raises(ValueError, match="level"):
        O.toy_book_pnl(0.0, level="C", **BOOK)
    with pytest.raises(ValueError, match="right"):
        O.bs_price(100.0, 100.0, 1.0, 0.0, 0.2, right="straddle")


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
APPENDIX_A_IDS = ("VR-G1", "VR-G2", "VR-G3", "VR-G4", "VR-G6", "VR-G7")
LABELS = ("R-exact", "Derived", "MC")


def test_every_numeric_appendix_a_id_is_indexed_with_a_label():
    assert set(G) == set(APPENDIX_A_IDS) == set(O.APPENDIX_A_IDS) == set(O.RECOMPUTABLE)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS) and "[own]" in g.label, (gid, g.label)
        assert {k for k in g.values if k != "documentation"}, gid
        assert g.where.startswith("§10.2 " + gid), gid
    with pytest.raises(KeyError):
        O.recompute_golden("VR-G5")


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    known = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.MULTILINE))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    cited = {e for g in G.values() for e in g.errata}
    assert cited == {"HP-21", "GP-09", "GP-16", "GP-24", "DO-17", "RV-17", "RV-22", "GV-07"}


def _leaves(obj, path=""):
    if hasattr(obj, "items"):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(obj, tuple):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


@pytest.mark.parametrize("gid", sorted(O.RECOMPUTABLE))
def test_golden_constants_recompute_from_the_oracle(gid):
    stored = dict(_leaves({k: v for k, v in G[gid].values.items() if k != "documentation"}))
    new = dict(_leaves(O.recompute_golden(gid)))
    assert set(new) == set(stored), set(new) ^ set(stored)
    for k, v in stored.items():
        assert_close(new[k], v, rtol=1e-11, atol=1e-15, label=f"{gid} {k}")


def _printed(value, printed):
    """Compare at half a unit of the printed string's last digit."""
    mant, _, exp = printed.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    scale = 10.0 ** int(exp) if exp else 1.0
    assert_close(value, float(printed), atol=0.5 * 10.0**-decimals * scale * (1 + 1e-9), label=printed)


@pytest.mark.parametrize("value,printed", [
    (V["VR-G1"]["a0.025"]["var"], "48"), (V["VR-G1"]["a0.025"]["es"], "49.2"),
    (V["VR-G1"]["a0.01"]["var"], "50"), (V["VR-G1"]["a0.01"]["es"], "50"),
    (V["VR-G1"]["a0.05"]["var"], "46"), (V["VR-G1"]["a0.05"]["es"], "48"),
    (V["VR-G1"]["a0.025"]["var_numpy_linear"], "47.525"),
    (V["VR-G2"]["a0.01"]["logret_quantile"], "-0.028191826278"),
    (V["VR-G2"]["a0.01"]["var"], "277.9814495047"), (V["VR-G2"]["a0.01"]["es"], "318.1764431527"),
    (V["VR-G2"]["a0.025"]["var"], "234.2581220004"), (V["VR-G2"]["a0.025"]["es"], "279.2603999238"),
    (V["VR-G3"]["base"], "4.3576193335"), (V["VR-G3"]["delta"], "0.5497382248"),
    (V["VR-G3"]["gamma"], "0.0395837687"), (V["VR-G3"]["theta"], "-9.4352398334"),
    (V["VR-G3"]["a0.01"]["S_q"], "97.2201855050"), (V["VR-G3"]["a0.01"]["var_full"], "1.3972965031"),
    (V["VR-G3"]["a0.01"]["var_A"], "1.5540202580"), (V["VR-G3"]["a0.01"]["var_B"], "1.4010810718"),
    (V["VR-G3"]["a0.01"]["es_full"], "1.5668278397"), (V["VR-G3"]["a0.01"]["var_delta"], "1.5281702859"),
    (V["VR-G3"]["a0.025"]["var_full"], "1.2024287132"), (V["VR-G3"]["a0.025"]["var_A"], "1.3136564136"),
    (V["VR-G3"]["a0.025"]["var_B"], "1.2050447516"), (V["VR-G3"]["a0.025"]["es_full"], "1.3995389397"),
    (V["VR-G3"]["a0.025"]["var_delta"], "1.2878064414"),
    (V["VR-G4"]["mean"], "3.0e-3"), (V["VR-G4"]["var"], "1.457317982781e-3"),
    (V["VR-G4"]["normal_shortcut_var"]["a0.01"], "822.30"), (V["VR-G4"]["normal_shortcut_var"]["a0.025"], "693.03"),
    (V["VR-G6"]["a0.01"]["var"], "287.7934842551"), (V["VR-G6"]["a0.01"]["es"], "330.1517775432"),
    (V["VR-G6"]["a0.025"]["var"], "241.9954980675"), (V["VR-G6"]["a0.025"]["es"], "289.2253490252"),
    *zip(V["VR-G7"]["E_v_h"], ("0.039881658194", "0.038877655252", "0.039918145070")),
])
def test_contract_printed_digits_agree_with_the_stored_values(value, printed):
    _printed(value, printed)


def test_vr_g3_observed_taylor_errors_match_the_contract_documentation():
    v = V["VR-G3"]["a0.01"]
    _printed(abs(v["var_B"] - v["var_full"]), "3.8e-3")
    _printed(abs(v["var_A"] - v["var_full"]), "0.157")


def test_vr_g4_reader_reference_documentation_digits():
    doc = G["VR-G4"].values["documentation"]["reader_mc_2e6"]
    _printed(doc["a0.01"]["var"], "858.25")
    _printed(doc["a0.01"]["es"], "1013.29")
    _printed(doc["a0.025"]["var"], "702.96")
    _printed(doc["a0.025"]["es"], "867.09")
    # the shortcut understates the MC reference by ≈ 4% at both levels
    for a in O.ALPHAS:
        ratio = V["VR-G4"]["normal_shortcut_var"][f"a{a}"] / doc[f"a{a}"]["var"]
        assert 0.94 < ratio < 0.99, (a, ratio)
