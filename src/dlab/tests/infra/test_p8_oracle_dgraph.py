"""Self-test of the Phase 8 distribution-graph / D5 / Track V oracle ``dlab.tests._p8_oracle.dgraph``
(sub-gate G0-dgraph).

The oracle is the golden source for B8 (``dlab.distributions.{catalog,relationships,sampling}``,
``viz/dgraph.py``, ``viz/volforecast.py``), so it is validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source);
2. the contract §1.4 rows of this domain: the exact limit distances are strictly decreasing for the 10 limit
   edges (exact), and the AST row;
3. a second, independent method for every function family: the graph's counts against its own edge list and
   the spec's table invariants; the own pmfs against ``scipy.stats``; the limit distances against scipy cdfs
   (discrete) and a refined supremum (continuous, contract DG-G4 rtol 1e-4); the discrete identities at
   ≤ 1e-14; the KS statements (non-slow n 2e4 on 5 statements, slow all 28 at n 1e5, Bonferroni m = 28) with a
   power check; the edge-39 printed form's exact distance against a dense grid and a KS run; the CRR / LR
   terminal sums against a backward-induction loop, the GV-33 orders; the GARCH / EWMA / GJR closed forms
   against recursions, sums and quadrature; the total-variance bridge;
4. the golden index: every id of this domain is present with a provenance label, its ERRATA ids exist in
   specs/ERRATA.md, every deterministic constant is recomputed from the oracle (stored on numpy 2.5.5 /
   scipy 1.18.1; cross-venv rule rtol 1e-11, plus atol 1e-13 on the continuous limit distances, whose scipy
   cdfs differ by ~1e-13 between scipy 1.11 and 1.18: edge 29 at k 1000 moves 7.7e-14), and the contract's
   printed digits agree at their own printed precision (they are documentation).

Measured runtimes (numpy 2.5.5; this laptop with other agents running): the non-slow file a few seconds, the
slowest non-slow test < 1.5 s; slow: the full 28-statement KS run ≈ 2-6 s.

Sources: Phase 8 interface contract §1.4, §9.1, §9.2 (DG-G1 … DG-G11), Appendix A, Appendix B; ERRATA GV-07,
GV-13, GV-15, GV-23, GV-31, GV-32, GV-33.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys

import numpy as np
import pytest
from scipy import integrate, stats

from dlab.tests._helpers import assert_close, independent_seeds, loglog_slope
from dlab.tests._p8_oracle import dgraph as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
ALPHA_B = 1e-3 / O.BONFERRONI_M          # per-statement Bonferroni level (DG-G2)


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
           "from dlab.distributions import relationships\nfrom . import bachelier\nimport networkx\n"
           "def f():\n    from dlab.viz import dgraph\n")
    assert _bad_imports(src) == [".", "dlab", "dlab.distributions", "dlab.viz", "networkx"]
    assert _bad_imports("from dlab.tests._p6_oracle import garch\nimport dlab.tests.oracles.heston_lewis\n") == []
    assert _bad_imports("import dlab.tests._p8_oracle_fake\n") == ["dlab.tests._p8_oracle_fake"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert _bad_imports(src) == []
    assert not any(m.startswith("dlab") for m in _imports(src))


def test_public_names_exist():
    for name in O.__all__:
        assert hasattr(O, name), name
    assert len(set(O.__all__)) == len(O.__all__)


# --------------------------------------------------------------------------------------------- #
# 2. graph in closed form (DG-G1)
# --------------------------------------------------------------------------------------------- #
def test_graph_counts_match_the_spec_table():
    assert len(O.NODES) == 21 and len(set(O.NODES)) == 21          # GV-13
    assert len(O.DISCRETE_NODES) == 8 and len(O.CONTINUOUS_NODES) == 13
    assert set(O.NODE_KIND) == set(O.NODES)
    assert [e[0] for e in O.EDGES] == list(range(1, 45))
    used = {e[1] for e in O.EDGES} | {e[2] for e in O.EDGES}
    assert used == set(O.NODES)                                     # nodes are enumerated from the edges
    assert all(e[3] in O.EDGE_TYPES for e in O.EDGES)
    assert O.type_counts() == {"transform": 17, "special": 10, "limit": 10, "closure": 7}
    deg = O.degree()
    assert (deg["Exponential"], deg["Normal"], deg["ChiSquared"]) == (12, 10, 8)
    assert sum(deg.values()) == 2 * len(O.EDGES)
    assert max(deg, key=deg.get) == "Exponential"
    assert set(O.EDGE_LABELS) == set(range(1, 45))


def test_closures_are_exactly_the_self_loops():
    loops = O.self_loops()
    assert loops == tuple(e[0] for e in O.EDGES if e[3] == "closure") == (1, 12, 16, 17, 26, 30, 40)


def test_edge_method_partition_follows_gv32():
    methods = {e[0]: O.edge_method(e[0]) for e in O.EDGES}
    assert sorted(k for k, m in methods.items() if m == "exact_pmf") == [1, 2, 3, 5, 9, 10, 12]
    assert sorted(k for k, m in methods.items() if m == "exact_limit") == [4, 6, 7, 8, 11, 13, 20, 21, 24, 29]
    assert len(O.KS_EDGES) == 27 and len(O.KS_STATEMENTS) == 28 and "26a" in O.KS_STATEMENTS
    for eid in O.DISCRETE_EXACT_EDGES:            # discrete edges join discrete nodes only
        _, s, t, _ = O.edge(eid)
        assert O.NODE_KIND[s] == O.NODE_KIND[t] == "discrete"
    for eid in O.KS_EDGES:                        # KS only for continuous targets (GV-32)
        assert O.NODE_KIND[O.edge(eid)[2]] == "continuous"
    with pytest.raises(KeyError):
        O.edge(45)
    assert O.EDGE_LABELS[39] == "e^{-X/lambda}"   # corrected label (GV-31)


# --------------------------------------------------------------------------------------------- #
# 3a. discrete pmfs and identities (DG-G3)
# --------------------------------------------------------------------------------------------- #
def test_own_pmfs_equal_scipy():
    k = np.arange(0, 60)
    cases = [
        (O.geom_pmf_trials(k, 0.3), stats.geom.pmf(k, 0.3)),
        (O.geom_pmf_failures(k, 0.3), stats.geom.pmf(k + 1, 0.3)),
        (O.nbinom_pmf_failures(k, 3, 0.3), stats.nbinom.pmf(k, 3, 0.3)),
        (O.nbinom_pmf_failures(k, 10, 0.8), stats.nbinom.pmf(k, 10, 0.8)),
        (O.poisson_pmf(k, 5.5), stats.poisson.pmf(k, 5.5)),
        (O.binom_pmf(k, 40, 0.3), stats.binom.pmf(k, 40, 0.3)),
        (O.betabinom_pmf(np.arange(21), 20, 3.0, 7.0), stats.betabinom.pmf(np.arange(21), 20, 3.0, 7.0)),
        (O.hypergeom_pmf(np.arange(11), 1000, 300, 10), stats.hypergeom.pmf(np.arange(11), 1000, 300, 10)),
        (O.discrete_uniform_pmf(np.arange(-1, 9), 7), stats.randint.pmf(np.arange(-1, 9), 0, 8)),
    ]
    for i, (own, ref) in enumerate(cases):
        assert_close(own, ref, rtol=1e-11, atol=1e-16, label=f"case {i}")
    assert_close(O.binom_pmf(np.arange(1001), 1000, 0.002).sum(), 1.0, atol=1e-13)
    assert_close(O.hypergeom_pmf(np.arange(11), 100, 30, 10).sum(), 1.0, atol=1e-13)


@pytest.mark.parametrize("eid", O.DISCRETE_EXACT_EDGES)
def test_discrete_identity_holds_to_rounding(eid):
    assert O.discrete_identity(eid) <= G["DG-G3"].values["documentation"]["bound"]


def test_discrete_identity_detects_a_wrong_shift():
    """Edge 2 without the trials / failures shift is off by O(0.1): the shift is what the identity checks."""
    g = O.geom_pmf_trials(np.arange(200), 0.3)
    conv = np.convolve(np.convolve(g, g), g)[:200]
    assert np.max(np.abs(conv[:40] - O.nbinom_pmf_failures(np.arange(40), 3, 0.3))) > 1e-2
    with pytest.raises(KeyError):
        O.discrete_identity(4)


# --------------------------------------------------------------------------------------------- #
# 3b. limit distances (DG-G4, DG-G8; contract §1.4 row)
# --------------------------------------------------------------------------------------------- #
def test_row_limit_distances_strictly_decreasing_for_the_10_limit_edges():
    assert len(O.LIMIT_EDGES) == 10
    for eid in O.LIMIT_EDGES:
        d = G["DG-G4"].values[str(eid)]
        assert len(d) == 3 and d[0] > d[1] > d[2] > 0, (eid, d)


def test_limit_ratios_follow_the_rate():
    for eid in O.LIMIT_EDGES:
        d = G["DG-G4"].values[str(eid)]
        ratio = d[1] / d[2]
        if eid in (11, 13, 21):                   # skewness term O(k^{-1/2})
            assert abs(ratio / math.sqrt(10.0) - 1.0) < 0.02, (eid, ratio)
        else:                                     # O(1/k)
            assert 9.0 < ratio < 10.5, (eid, ratio)


def _scipy_limit(eid, k):
    """The reader's scipy-cdf form of the discrete limit distances (second method)."""
    if eid == 4:
        kk = np.arange(200)
        return np.max(np.abs(stats.nbinom.cdf(kk, k, 1 - 2.0 / k) - stats.poisson.cdf(kk, 2.0)))
    if eid == 6:
        kk = np.arange(21)
        return np.max(np.abs(stats.betabinom.cdf(kk, 20, 0.3 * k, 0.7 * k) - stats.binom.cdf(kk, 20, 0.3)))
    if eid == 7:
        kk = np.arange(11)
        return np.max(np.abs(stats.hypergeom.cdf(kk, k, int(0.3 * k), 10) - stats.binom.cdf(kk, 10, 0.3)))
    if eid == 8:
        kk = np.arange(60)
        return np.max(np.abs(stats.binom.cdf(kk, k, 2.0 / k) - stats.poisson.cdf(kk, 2.0)))
    if eid in (11, 13):
        if eid == 11:
            kk, mu, sd = np.arange(k + 1), 0.5 * k, math.sqrt(0.25 * k)
            F = stats.binom.cdf(kk, k, 0.5)
            Fm = stats.binom.cdf(kk - 1, k, 0.5)
        else:
            kk, mu, sd = np.arange(int(k + 40 * math.sqrt(k))), float(k), math.sqrt(k)
            F = stats.poisson.cdf(kk, k)
            Fm = stats.poisson.cdf(kk - 1, k)
        Ph = stats.norm.cdf((kk - mu) / sd)
        return max(np.max(np.abs(F - Ph)), np.max(np.abs(Fm - Ph)))
    raise KeyError(eid)


@pytest.mark.parametrize("eid", [4, 6, 7, 8, 11, 13])
def test_discrete_limit_distances_equal_the_scipy_cdf_form(eid):
    for k, d in zip(O.LIMIT_LADDER[eid], G["DG-G4"].values[str(eid)]):
        assert_close(_scipy_limit(eid, k), d, rtol=1e-10, label=f"edge {eid} k {k}")


@pytest.mark.parametrize("eid", [4, 6, 7, 8])
def test_discrete_limit_distances_decimal_equal_the_own_float_pmfs(eid):
    """The float log-gamma pmfs lose up to ~1e-8 relative at N = 1e4 (edge 7); the decimal form is primary."""
    for k, d, f in zip(O.LIMIT_LADDER[eid], G["DG-G4"].values[str(eid)], O.limit_distances(eid, method="float")):
        assert_close(f, d, rtol=2e-8, label=f"edge {eid} k {k}")
    with pytest.raises(ValueError):
        O.limit_distance(eid, 10, method="mpmath")


@pytest.mark.parametrize("eid", [20, 21, 24, 29])
def test_continuous_limit_grid_sup_is_within_1e4_of_the_refined_sup(eid):
    grid = G["DG-G4"].values[str(eid)]
    refined = O.limit_distances(eid, refine=True)
    for k, g, r in zip(O.LIMIT_LADDER[eid], grid, refined):
        assert r >= g * (1 - 1e-12), (eid, k)
        assert_close(g, r, rtol=1e-4, label=f"edge {eid} k {k}")


def test_edge20_and_edge24_distances_by_an_independent_maximizer():
    """Bounded search on a coarse bracket (not the oracle's grid) finds the same suprema."""
    def sup(f, lo, hi):
        x = np.linspace(lo, hi, 4001)
        i = int(np.argmax(np.abs(f(x))))
        from scipy.optimize import minimize_scalar
        r = minimize_scalar(lambda t: -abs(f(np.array([t]))[0]), bounds=(x[max(i - 1, 0)], x[min(i + 1, 4000)]),
                            method="bounded", options={"xatol": 1e-12})
        return -r.fun
    for j, nu in enumerate((10, 100, 1000)):
        d = sup(lambda x: stats.t.cdf(x, nu) - stats.norm.cdf(x), -8, 8)
        assert_close(d, G["DG-G4"].values["24"][j], rtol=1e-4)
    for j, a in enumerate((10, 100, 1000)):
        s = math.sqrt(1.0 / (4 * (2 * a + 1)))
        d = sup(lambda z: stats.beta.cdf(0.5 + s * z, a, a) - stats.norm.cdf(z), -7.9, 7.9)
        assert_close(d, G["DG-G4"].values["20"][j], rtol=1e-4)


def test_sup_discrete_continuous_on_a_point_mass_and_edge11_equals_dg_g8():
    assert_close(O.sup_discrete_continuous([1.0], [0.0], stats.norm.cdf), 0.5, atol=1e-15)
    assert_close(O.sup_discrete_discrete([0.2, 1.0], [0.5, 1.0]), 0.3, atol=1e-15)
    assert_close(G["DG-G4"].values["11"], G["DG-G8"].values["p0.5"], rtol=1e-15)
    v = G["DG-G8"].values
    assert_close(v["p0.5"][0], 63.0 / 512.0, rtol=1e-12)     # n 10: attained at the 5 / 5 jump, 1 − Φ(0) ...
    for key in ("p0.5", "p0.3"):
        assert v[key][0] > v[key][1] > v[key][2]
        sd = math.sqrt(1000 * (0.25 if key == "p0.5" else 0.21))
        assert 0.19 < v[key][2] * sd < 0.23                    # Berry-Esseen scale O(1/sqrt(npq))


# --------------------------------------------------------------------------------------------- #
# 3c. KS statements (DG-G2) and edge 39 (DG-G5)
# --------------------------------------------------------------------------------------------- #
NON_SLOW_KS = ("16", "26a", "34", "39", "43")


@pytest.mark.parametrize("stmt,rng", list(zip(NON_SLOW_KS, independent_seeds(len(NON_SLOW_KS), O.KS_SEED))))
def test_ks_statement_non_slow_passes_bonferroni(stmt, rng):
    D, p = O.ks_statement(stmt, 20_000, rng)
    assert p > ALPHA_B, (stmt, D, p)


@pytest.mark.slow
def test_ks_all_28_statements_pass_bonferroni_at_n_1e5():
    seeds = independent_seeds(len(O.KS_STATEMENTS), O.KS_SEED)
    res = {s: O.ks_statement(s, 100_000, g) for s, g in zip(O.KS_STATEMENTS, seeds)}
    failed = {s: r for s, r in res.items() if not r[1] > ALPHA_B}
    assert not failed, failed


def test_ks_samplers_cover_every_statement_and_are_reproducible():
    for s in O.KS_STATEMENTS:
        a = O.ks_sample(s, 500, np.random.default_rng(7))
        b = O.ks_sample(s, 500, np.random.default_rng(7))
        assert a.shape == (500,) and np.all(np.isfinite(a)), s
        assert np.array_equal(a, b), s
        cdf = O.ks_target_cdf(s)
        c = cdf(np.sort(a))
        assert np.all((c >= 0) & (c <= 1)) and np.all(np.diff(c) >= 0), s
    with pytest.raises(KeyError):
        O.ks_sample("26", 10, np.random.default_rng(0))
    with pytest.raises(KeyError):
        O.ks_target_cdf("4")


def test_ks_has_power_against_a_wrong_target():
    """Edge 31 Gamma(2.5, scale 2) tested against chi2(4) instead of chi2(5) fails at the same n."""
    x = O.ks_sample("31", 20_000, np.random.default_rng(11))
    assert stats.kstest(x, stats.chi2(4).cdf).pvalue < 1e-20


def test_edge39_printed_distance_closed_form_equals_a_dense_grid():
    u = np.linspace(0.0, 1.0, 2_000_001)
    for lam in (0.5, 2.0, 3.0):
        grid = np.max(np.abs(O.edge39_printed_cdf(u, lam) - u))
        assert_close(O.edge39_printed_distance(lam), grid, atol=1e-11, label=f"lambda {lam}")
    assert_close(O.edge39_printed_distance(2.0), 4 ** (-1 / 3) - 4 ** (-4 / 3), rtol=1e-14)
    assert_close(O.edge39_printed_argmax(2.0), 4 ** (-4 / 3), rtol=1e-14)
    assert_close(O.edge39_printed_distance(1.0), 0.0, atol=1e-300)       # exact at lambda 1 (GV-31)
    with pytest.raises(ValueError):
        O.edge39_printed_argmax(1.0)


def test_edge39_printed_form_fails_and_corrected_form_passes_at_lambda_2():
    rng_a, rng_b, rng_c = independent_seeds(3, O.KS_SEED + 39)
    x = O.edge39_printed_sample(100_000, rng_a)
    r = stats.kstest(x, stats.uniform.cdf)
    assert abs(r.statistic - O.edge39_printed_distance(2.0)) < 0.01 and r.pvalue < 1e-100
    assert stats.kstest(x, lambda v: O.edge39_printed_cdf(v, 2.0)).pvalue > ALPHA_B     # its exact law
    assert O.ks_statement("39", 100_000, rng_b)[1] > ALPHA_B
    assert stats.kstest(O.edge39_printed_sample(20_000, rng_c, lam=1.0), stats.uniform.cdf).pvalue > ALPHA_B


# --------------------------------------------------------------------------------------------- #
# 3d. D5 lattices (DG-G6, DG-G7)
# --------------------------------------------------------------------------------------------- #
def _backward(S, K, T, r, q, n, u, d, p, w):
    """Backward induction on the recombining tree (second method for the terminal sum)."""
    j = np.arange(n + 1)
    V = np.maximum(w * (S * u ** j * d ** (n - j) - K), 0.0)
    disc = math.exp(-r * T / n)
    for _ in range(n):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
    return float(V[0])


@pytest.mark.parametrize("params", [O.D5_ATM, O.D5_OTM])
@pytest.mark.parametrize("right", ["call", "put"])
def test_crr_and_lr_terminal_sums_equal_backward_induction(params, right):
    S, K, T, r, q, sig = (params[k] for k in ("S", "K", "T", "r", "q", "sigma"))
    w = 1 if right == "call" else -1
    for n in (25, 50, 101):
        dt = T / n
        u = math.exp(sig * math.sqrt(dt))
        d = 1 / u
        p = (math.exp((r - q) * dt) - d) / (u - d)
        assert_close(O.crr_price(**params, right=right, n=n), _backward(S, K, T, r, q, n, u, d, p, w), rtol=1e-12)
    for n in (25, 101):
        sT = sig * math.sqrt(T)
        d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / sT
        pl, pb = O.pp2(d1 - sT, n), O.pp2(d1, n)
        g = math.exp((r - q) * T / n)
        uu = g * pb / pl
        dd = (g - pl * uu) / (1 - pl)
        assert_close(O.lr_price(**params, right=right, n=n), _backward(S, K, T, r, q, n, uu, dd, pl, w),
                     rtol=1e-12)


@pytest.mark.parametrize("params", [O.D5_ATM, O.D5_OTM])
def test_bs_price_against_scipy_norm_and_parity(params):
    S, K, T, r, q, sig = (params[k] for k in ("S", "K", "T", "r", "q", "sigma"))
    d1 = (math.log(S / K) + (r - q + sig ** 2 / 2) * T) / (sig * math.sqrt(T))
    ref = S * math.exp(-q * T) * stats.norm.cdf(d1) - K * math.exp(-r * T) * stats.norm.cdf(d1 - sig * math.sqrt(T))
    c, p = O.bs_price(**params), O.bs_price(**params, right="put")
    assert_close(c, ref, rtol=1e-13)
    assert_close(c - p, S * math.exp(-q * T) - K * math.exp(-r * T), rtol=1e-13)
    with pytest.raises(ValueError):
        O.bs_price(**params, right="straddle")


def test_d5_orders_follow_gv33():
    v = G["DG-G6"].values
    errs = np.subtract(v["crr"], v["bs"])
    n = np.array((25, 50, 100, 101, 200, 400, 800, 1600))
    even = n % 2 == 0
    assert_close(errs[-1] * 1600, -2.0, atol=1e-3)                   # ATM even n: n·err → −2
    assert errs[2] < 0 < errs[3]                                     # odd / even oscillation (100 vs 101)
    lr_n = (25, 51, 101, 201, 401, 801)
    lr_slope = loglog_slope(lr_n, O.lr_errors(O.D5_ATM, lr_n))
    assert -2.15 <= lr_slope <= -1.85, lr_slope
    env = G["DG-G7"].values["envelope_otm"]
    assert -1.15 <= loglog_slope((50, 100, 200, 400), env) <= -0.85
    assert np.all(np.diff(env) < 0)
    otm_even = O.crr_errors(O.D5_OTM, (25, 50, 100, 200, 400, 800, 1600))
    assert loglog_slope((25, 50, 100, 200, 400, 800, 1600), otm_even) > -0.8   # the misleading fitted slope
    assert_close(G["DG-G7"].values["envelope_x_N_atm"], 2.0, atol=6e-3)
    assert -1.05 <= loglog_slope(n[even], errs[even]) <= -0.95


# --------------------------------------------------------------------------------------------- #
# 3e. Track V closed forms (DG-G9 … DG-G11)
# --------------------------------------------------------------------------------------------- #
def test_garch_term_structure_equals_the_recursion():
    om, a, b, v1 = 1e-6, 0.08, 0.90, 2e-4
    loop = O.garch_expected_variance_loop(252, om, a, b, v1)
    assert_close(O.garch_expected_variance(np.arange(1, 253), om, a, b, v1), loop, rtol=1e-13)
    hl = O.garch_half_life(a, b)
    assert_close((a + b) ** hl, 0.5, rtol=1e-14)
    sbar = O.garch_long_run_variance(om, a, b)
    assert_close(om + (a + b) * sbar, sbar, rtol=1e-14)               # fixed point of the recursion
    assert isinstance(O.garch_expected_variance(5, om, a, b, v1), float)


def test_ewma_weights_sum_and_window():
    for lam in (0.94, 0.97):
        w = O.ewma_weights(lam, 5000)
        assert_close(np.sum(w[:100]), O.ewma_weight_sum(lam, 100), rtol=1e-13)
        assert_close(np.sum(np.arange(1, 5001) * w), O.ewma_effective_window(lam), rtol=1e-12)   # mean lag
        assert_close(w[1:5] / w[:4], lam, rtol=1e-14)


def test_gjr_kappa_minus_is_one_half_for_normal_innovations_and_the_nic_shape():
    km, _ = integrate.quad(lambda z: z * z * stats.norm.pdf(z), -np.inf, 0.0, epsabs=1e-14)
    assert_close(km, 0.5, rtol=1e-12)
    om, a, g, b = 1e-6, 0.03, 0.09, 0.90
    sbar = O.gjr_long_run_variance(om, a, g, b, kappa_minus=km)
    assert_close(om + (a + km * g + b) * sbar, sbar, rtol=1e-13)
    nic = O.gjr_nic(np.array([-0.01, 0.0, 0.01]), om, a, g, b)
    assert_close((nic[0] - nic[1]) / (nic[2] - nic[1]), (a + g) / a, rtol=1e-12)
    assert_close(O.gjr_nic(0.0, om, a, g, b), om + b * sbar, rtol=1e-14)


def test_total_variance_bridge_and_the_wrong_route():
    v = G["DG-G11"].values
    T = 30.0 / 365.0
    for name in ("garch", "ewma", "const"):
        row = v[name]
        assert_close(row["sigma_bs"] ** 2 * T, row["tv"], rtol=1e-14)
        assert_close(row["call"], O.bs_price(100.0, 100.0, T, 0.04, row["sigma_bs"], 0.01), rtol=1e-14)
        assert_close(row["sigma_a_annualized"] ** 2 * 22 / 252, row["tv"], rtol=1e-14)
        assert row["call"] > row["call_a_annualized"]                # 365/252 > 1: total variance short
    loop = O.garch_expected_variance_loop(22, 1e-6, 0.08, 0.90, 2e-4)
    assert_close(v["garch"]["tv"], math.fsum(loop), rtol=1e-13)
    assert_close(v["const"]["sigma_a_annualized"], 0.18, rtol=1e-14)


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
APPENDIX_A_IDS = tuple(f"DG-G{i}" for i in range(1, 12))
LABELS = ("spec✓", "own", "errata-fix", "MC")
DOC_ONLY = {"DG-G2", "DG-G3"}


def test_every_id_is_indexed_with_a_label():
    assert set(G) == set(APPENDIX_A_IDS) == set(O.APPENDIX_A_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values, gid
        assert g.where.startswith("§9.2"), gid
        assert g.errata, gid
    assert set(O.RECOMPUTABLE) == set(APPENDIX_A_IDS) - DOC_ONLY
    for gid in DOC_ONLY:
        assert set(G[gid].values) == {"documentation"}, gid
        with pytest.raises(KeyError):
            O.recompute_golden(gid)


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    known = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.MULTILINE))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {"GV-07", "GV-13", "GV-15", "GV-23", "GV-31", "GV-32", "GV-33"} <= known


def _leaves(obj, path=""):
    if hasattr(obj, "items"):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(obj, tuple):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


CONTINUOUS_LIMIT_KEYS = ("/20[", "/21[", "/24[", "/29[")


def _cmp_leaf(gid, key, new, old):
    if isinstance(old, (bool, int)) and not isinstance(old, float):
        assert new == old and type(new) is type(old), (gid, key, new, old)
        return
    if gid == "DG-G4" and key.startswith(CONTINUOUS_LIMIT_KEYS):
        # scipy beta / gamma / t / F cdfs differ by ~1e-13 between scipy 1.11 and 1.18 (edge 29, k 1000: 7.7e-14)
        assert_close(new, old, rtol=1e-11, atol=1e-13, label=f"{gid} {key}")
    elif gid == "DG-G6" and "lr_err" in key:
        # lattice price minus Black-Scholes (both 10.45, ulp 1.8e-15): absolute round-off of a few ulps of the price
        # whatever the size of the error (AVX-512 CI 3.6e-15)
        assert_close(new, old, atol=2e-14, label=f"{gid} {key}")
    else:
        assert_close(new, old, rtol=1e-11, atol=1e-15, label=f"{gid} {key}")


@pytest.mark.parametrize("gid", sorted(O.RECOMPUTABLE))
def test_golden_constants_recompute_from_the_oracle(gid):
    stored = dict(_leaves(G[gid].values))
    new = dict(_leaves(O.recompute_golden(gid)))
    assert set(new) == set(stored), set(new) ^ set(stored)
    for k, v in stored.items():
        _cmp_leaf(gid, k, new[k], v)


def _printed(value, printed, slack=0.0):
    """Compare at half a unit of the printed string's last digit (mantissa decimals × 10^exponent)."""
    mant, _, exp = printed.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    scale = 10.0 ** int(exp) if exp else 1.0
    assert_close(value, float(printed), atol=0.5 * 10.0 ** -decimals * scale * (1 + 1e-9) + slack, label=printed)


V = {gid: G[gid].values for gid in G}
_DG_G4_PRINTED = {
    "4": ("1.183307e-1", "1.092625e-2", "1.083675e-3"), "6": ("1.503845e-1", "2.298202e-2", "2.507801e-3"),
    "7": ("1.368337e-2", "1.327420e-3", "1.323460e-4"), "8": ("3.019621e-2", "2.734139e-3", "2.709416e-4"),
    "11": ("1.230469e-1", "3.979462e-2", "1.261251e-2"), "13": ("8.303975e-2", "2.656220e-2", "8.409367e-3"),
    "20": ("6.749932e-3", "6.868902e-4", "6.881001e-5"), "21": ("4.211382e-2", "1.330018e-2", "4.205288e-3"),
    "24": ("1.554215e-2", "1.579645e-3", "1.582036e-4"), "29": ("6.646086e-2", "7.317416e-3", "7.393943e-4"),
}


@pytest.mark.parametrize("value,printed", [
    *[(V["DG-G4"][e][i], s) for e, row in _DG_G4_PRINTED.items() for i, s in enumerate(row)],
    (V["DG-G5"]["printed_distance_lam2"], "0.47247"),
    (V["DG-G6"]["bs"], "10.450583572185565"),
    *zip(V["DG-G6"]["crr"], ("10.520965623984", "10.410691540733", "10.430611662249", "10.467954674844",
                             "10.440591259860", "10.445585841281", "10.448084314878", "10.449333845782")),
    (V["DG-G6"]["n_err_1600"], "-1.9996"),
    *zip(V["DG-G6"]["lr_err"], ("-3.423562e-05", "-2.197550e-06")),
    (V["DG-G7"]["bs_otm"], "3.723010045183269"),
    *zip(V["DG-G7"]["envelope_otm"], ("2.908325e-2", "1.450682e-2", "8.194120e-3", "4.220683e-3")),
    *zip(V["DG-G7"]["envelope_x_N_atm"], ("1.9946", "1.9972", "1.9985", "1.9991")),
    *zip(V["DG-G8"]["p0.5"], ("0.1230468750", "0.0397946187", "0.0126125091")),
    *zip(V["DG-G8"]["p0.3"], ("0.1496107184", "0.0491236008", "0.0155935198")),
    (V["DG-G9"]["sigma_bar2"], "5e-5"), (V["DG-G9"]["ann_vol"], "0.1122497216"),
    (V["DG-G9"]["half_life"], "34.309618"),
    *zip(V["DG-G9"]["E_sigma2"][1:], ("1.88355224e-4", "1.481383718480e-4", "9.286550573623e-5",
                                      "5.094153454265e-5")),
    *zip(V["DG-G9"]["ewma_w_0.94"], ("0.06", "0.0564", "0.053016", "0.04983504", "0.04684494")),
    (V["DG-G9"]["ewma_sum100_0.94"], "0.997945125229"), (V["DG-G9"]["eff_window_0.94"], "16.666667"),
    (V["DG-G9"]["eff_window_0.97"], "33.333333"),
    (V["DG-G10"]["sigma_bar2"], "4e-5"),
    *zip(V["DG-G10"]["nic"], ("8.5e-5", "4.9e-5", "3.7e-5", "4.0e-5", "4.9e-5")),
    (V["DG-G10"]["slope_ratio"], "4"),
    (V["DG-G11"]["garch"]["tv"], "3.791219779448e-3"), (V["DG-G11"]["garch"]["sigma_bs"], "0.2147708251"),
    (V["DG-G11"]["garch"]["call"], "2.5759741005"), (V["DG-G11"]["garch"]["sigma_a_annualized"], "0.2083907371"),
    (V["DG-G11"]["garch"]["call_a_annualized"], "2.5032463945"),
    (V["DG-G11"]["ewma"]["sigma_bs"], "0.2313727152"), (V["DG-G11"]["ewma"]["call"], "2.7652276472"),
    (V["DG-G11"]["const"]["sigma_bs"], "0.1855108776"), (V["DG-G11"]["const"]["call"], "2.2424530823"),
])
def test_contract_printed_digits_agree_with_the_stored_values(value, printed):
    _printed(value, printed)


def test_contract_printed_edge39_distance_is_truncated_not_rounded():
    """DG-G5 prints "exact 0.4724703" (ERRATA GV-31: 0.4724704); the value is 0.47247039: a truncation."""
    _printed(V["DG-G5"]["printed_distance_lam2"], "0.4724703", slack=5e-8)
    _printed(V["DG-G5"]["printed_distance_lam2"], "0.4724704")


def test_dg_g1_stored_counts_equal_the_contract():
    v = V["DG-G1"]
    assert (v["n_nodes"], v["n_edges"], v["n_self_loops"]) == (21, 44, 7)
    assert dict(v["type_counts"]) == {"transform": 17, "special": 10, "limit": 10, "closure": 7}
    assert (v["degree_Exponential"], v["degree_Normal"], v["degree_ChiSquared"]) == (12, 10, 8)
    assert (v["n_ks_edges"], v["n_ks_statements"]) == (27, 28)


def test_dg_g2_documentation_reader_values_pass_bonferroni():
    doc = G["DG-G2"].values["documentation"]["reader_D_p"]
    assert all(p > ALPHA_B for k, (_, p) in doc.items() if k != "lowest_p")
    assert doc["lowest_p"][1] > ALPHA_B
