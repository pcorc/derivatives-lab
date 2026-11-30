"""Self-test of the Phase 7 Monte Carlo control-variate oracle ``dlab.tests._p7_oracle.mc`` (sub-gate G0-mc).

The oracle is the golden source for B8 (``models.paths.hedge_cv_price`` / ``se_ladder``), so it is validated
here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source);
2. the contract §1.4 row of this domain: E[cv1] = E[cv2] = 0 within z_B(10, .01) over 10 cells at 20k paths
   (hedge vols equal to and different from the simulation vol, both rights, several N and K);
3. a second, independent method for every function family: Black-Scholes against ``_p5_oracle``; the GBM
   conditional second moment by quadrature; the per-path loop against an in-test path-major matrix
   construction (cumsum of log increments, ``_p5_oracle`` Greeks) on identical normals; the default stream
   against the ``Z=`` route; the antithetic pair layout; OLS slopes and SEs against ``scipy.stats.linregress``
   and explicit normal equations (classical and HC0); the fixed-beta estimators' unbiasedness at a hedge vol
   different from sigma; the SE-ladder definitions and the MS-38 / MS-05 orderings on fresh seeds; the CV5
   threshold;
4. the golden index: CV-G1 … CV-G3 present with provenance labels, ERRATA ids in specs/ERRATA.md, every
   stored value replayed from the oracle (rtol 1e-11; the 200k-path N 4 replay is non-slow, the N 12 / 52
   and ladder replays are ``slow``), the §9.2 assertions on the stored values, and the contract's printed
   digits at their own printed precision (documentation).

Measured runtimes (numpy 2.5.5, idle laptop): the non-slow tests ≈ 6 s together, the slowest ≈ 1.2 s
(CV-G1 replay at N 4); the slow replays 2-5 s each (CV-G1 / CV-G2 N 52 ≈ 5 s; each CV-G3 cell 3-5 s).

Sources: Phase 7 interface contract §1.4, §9 (CV1-CV5, CV-G1 … CV-G3), Appendix A, Appendix B; ERRATA MS-05,
MS-31, MS-38.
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
from scipy.special import ndtri

from dlab.tests import _p5_oracle as P5
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds
from dlab.tests._p7_oracle import mc as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
C = O.CELL
ARGS = (C["S"], C["K"], C["T"], C["r"], C["q"], C["sigma"])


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


def test_import_scanner_flags_dlab_relative_and_third_party_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import special\nfrom dlab.models import paths\n"
           "from . import heston\nimport dlab.tests._p7_oracle.calib\nfrom dlab.tests._p5_oracle import bs\n"
           "import pandas\n\ndef f():\n    import dlab.greeks.bsm\n")
    assert _bad_imports(src) == [".", "dlab.greeks.bsm", "dlab.models", "dlab.tests._p7_oracle.calib", "pandas"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    bad = _bad_imports(pathlib.Path(O.__file__).read_text(encoding="utf-8"))
    assert not bad, f"_p7_oracle/mc.py imports {bad}"


def test_package_init_has_no_imports():
    init = pathlib.Path(O.__file__).with_name("__init__.py").read_text(encoding="utf-8")
    assert not _imports(init) - {"__future__"}


def test_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert not missing, missing


# --------------------------------------------------------------------------------------------- #
# 2. the contract §1.4 row: E[cv1] = E[cv2] = 0 over 10 cells at 20k paths
# --------------------------------------------------------------------------------------------- #
#: (K, right, n_steps, hedge_sigma); the simulation vol is CELL sigma .25 throughout
ROW_CELLS = ((100.0, "call", 4, 0.25), (100.0, "put", 12, 0.25), (100.0, "call", 52, 0.20),
             (100.0, "put", 52, 0.20), (80.0, "call", 12, 0.25), (120.0, "put", 12, 0.25),
             (120.0, "call", 4, 0.20), (80.0, "put", 26, 0.30), (90.0, "call", 52, 0.25),
             (110.0, "put", 8, 0.15))


def test_row_control_variates_have_zero_mean_over_ten_cells():
    """§1.4: E[cv1], E[cv2] within z_B(10, .01) over 10 cells at 20k paths, adapted Delta / Gamma at hedge
    vols .15 / .20 / .25 / .30 against the simulation vol .25 (measured max |z| 1.83)."""
    zb = bonferroni_z(10, 0.01)
    seeds = independent_seeds(len(ROW_CELLS))
    for (K, right, N, hs), rng in zip(ROW_CELLS, seeds):
        p = O.hedge_cv_paths(C["S"], K, C["T"], C["r"], C["q"], C["sigma"], right, n_steps=N, n_paths=20_000,
                             seed=rng, hedge_sigma=hs)
        for name in ("cv1", "cv2"):
            m, _, se = O.summarize(p[name])
            assert abs(m / se) <= zb, (K, right, N, hs, name, m / se)


# --------------------------------------------------------------------------------------------- #
# 3. independent methods
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("right", ["call", "put"])
def test_black_scholes_matches_p5_oracle(right):
    S = np.linspace(60.0, 160.0, 21)
    for tau in (0.02, 0.5, 1.0, 3.0):
        for sig in (0.1, 0.25, 0.6):
            assert_close([O.bs_price(s, 100.0, tau, 0.08, 0.03, sig, right) for s in S],
                         P5.bs(S, 100.0, tau, 0.08, sig, 0.03, right), rtol=1e-13, atol=1e-13,
                         label=f"price {right} {tau} {sig}")
            assert_close(O.bs_delta(S, 100.0, tau, 0.08, 0.03, sig, right),
                         P5.bs_delta(S, 100.0, tau, 0.08, sig, 0.03, right), rtol=1e-13, atol=1e-15,
                         label=f"delta {right} {tau} {sig}")
            assert_close(O.bs_gamma(S, 100.0, tau, 0.08, 0.03, sig), P5.bs_gamma(S, 100.0, tau, 0.08, sig, 0.03),
                         rtol=1e-12, atol=1e-300, label=f"gamma {tau} {sig}")


def test_put_delta_is_call_delta_minus_dividend_discount():
    """Bug #4: Delta_put = e^{-q tau}(N(d1) - 1) = Delta_call - e^{-q tau}."""
    S = np.linspace(50.0, 200.0, 31)
    for tau in (0.1, 1.0):
        assert_close(O.bs_delta(S, 100.0, tau, 0.08, 0.03, 0.25, "put"),
                     O.bs_delta(S, 100.0, tau, 0.08, 0.03, 0.25, "call") - math.exp(-0.03 * tau), atol=1e-15)


@pytest.mark.parametrize("b,sigma,dt", [(0.05, 0.25, 1 / 52), (0.05, 0.25, 0.25), (-0.02, 0.6, 1.0),
                                        (0.0, 0.1, 1 / 365)])
def test_second_moment_factor_by_quadrature(b, sigma, dt):
    """m2 = E[(e^{(b - s^2/2)dt + s sqrt(dt) Z} - 1)^2] by quad over the normal density."""
    f = lambda z: math.expm1((b - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z) ** 2 * stats.norm.pdf(z)
    val = integrate.quad(f, -40.0, 40.0, epsabs=1e-16, epsrel=1e-13, limit=400, points=[0.0])[0]
    assert_close(O.second_moment_factor(b, sigma, dt), val, rtol=1e-10)


def _matrix_controls(Z, K, right, N, hs):
    """Independent path-major construction: cumsum of log increments, _p5_oracle Greeks, Horner-free sums."""
    S0, _, T, r, q, sig = ARGS
    dt = T / N
    b = r - q
    S = np.empty((Z.shape[0], N + 1))
    S[:, 0] = S0
    S[:, 1:] = S0 * np.exp(np.cumsum((b - 0.5 * sig * sig) * dt + sig * math.sqrt(dt) * Z, axis=1))
    m2 = math.exp((2 * b + sig * sig) * dt) - 2 * math.exp(b * dt) + 1
    cv1 = np.zeros(Z.shape[0])
    cv2 = np.zeros(Z.shape[0])
    for i in range(N):
        tau = T - i * dt
        D = P5.bs_delta(S[:, i], K, tau, r, hs, q, right)
        Gm = P5.bs_gamma(S[:, i], K, tau, r, hs, q)
        f = math.exp(r * (T - (i + 1) * dt))
        dS = S[:, i + 1] - S[:, i]
        cv1 += D * (S[:, i + 1] - S[:, i] * math.exp(b * dt)) * f
        cv2 += Gm * (dS * dS - S[:, i] ** 2 * m2) * f
    w = 1.0 if right == "call" else -1.0
    return np.maximum(w * (S[:, -1] - K), 0.0), cv1, cv2, S[:, -1]


@pytest.mark.parametrize("K,right,N,hs", [(100.0, "call", 12, 0.25), (90.0, "put", 7, 0.20), (115.0, "call", 52, 0.3)])
def test_loop_matches_matrix_construction_on_identical_normals(K, right, N, hs):
    """The oracle loop (iterated products, its own Greeks) vs an in-test cumsum construction with the
    _p5_oracle Greeks, on the same path-major normals; the controls are sums of O(S) terms, so the bound is
    absolute in currency (measured ≤ 3e-13)."""
    Z = np.random.default_rng(7).standard_normal((3000, N))
    p = O.hedge_cv_paths(*ARGS[:1], K, *ARGS[2:], right, n_steps=N, n_paths=3000, Z=Z, hedge_sigma=hs)
    pay, cv1, cv2, ST = _matrix_controls(Z, K, right, N, hs)
    assert_close(p["S_T"], ST, rtol=1e-12)
    assert_close(p["payoff"], pay, atol=1e-10)
    assert_close(p["cv1"], cv1, atol=1e-10)
    assert_close(p["cv2"], cv2, atol=1e-10)
    assert_close(p["discount"], math.exp(-C["r"] * C["T"]), rtol=1e-15)


@pytest.mark.parametrize("antithetic", [False, True])
def test_default_stream_equals_the_path_major_route(antithetic):
    """The default layout (one standard_normal(M or M/2) per step, partner = negation at i + M/2) replayed
    through ``Z=`` gives the same per-path controls."""
    M, N, seed = 2000, 9, 31
    rng = np.random.default_rng(seed)
    cols = []
    for _ in range(N):
        z = rng.standard_normal(M // 2 if antithetic else M)
        cols.append(np.concatenate([z, -z]) if antithetic else z)
    Z = np.column_stack(cols)
    a = O.hedge_cv_paths(*ARGS, "put", n_steps=N, n_paths=M, seed=seed, antithetic=antithetic)
    b = O.hedge_cv_paths(*ARGS, "put", n_steps=N, n_paths=M, Z=Z)
    for key in ("payoff", "cv1", "cv2", "S_T"):
        assert_close(a[key], b[key], rtol=1e-15, atol=1e-300, label=key)
    assert a["antithetic"] is antithetic


def test_antithetic_partners_mirror_the_log_terminal():
    """Path i and path i + M/2 have opposite normals: ln S_T(i) + ln S_T(i + M/2) = 2[ln S0 + (b - s^2/2)T]."""
    M = 1000
    p = O.hedge_cv_paths(*ARGS, "call", n_steps=13, n_paths=M, seed=5, antithetic=True)
    lg = np.log(p["S_T"])
    S0, _, T, r, q, s = ARGS
    assert_close(lg[: M // 2] + lg[M // 2:], 2 * (math.log(S0) + (r - q - 0.5 * s * s) * T), atol=1e-12)
    e = O.estimator_samples(p)
    assert e["samples"]["plain"].shape == (M // 2,)
    assert_close(e["samples"]["plain"], 0.5 * p["discount"] * (p["payoff"][: M // 2] + p["payoff"][M // 2:]),
                 rtol=1e-15, atol=1e-300)


def test_ols_single_control_matches_linregress():
    rng = np.random.default_rng(3)
    x = rng.standard_normal(5000)
    y = 0.7 + 1.3 * x + 0.4 * rng.standard_normal(5000) * (1 + 0.5 * np.abs(x))
    beta, se = O.ols_betas(y, [x])
    ref = stats.linregress(x, y)
    assert_close(beta[0], ref.slope, rtol=1e-12)
    assert_close(se[0], ref.stderr, rtol=1e-10)


@pytest.mark.parametrize("kind", ["classical", "hc0"])
def test_ols_two_controls_match_normal_equations(kind):
    rng = np.random.default_rng(4)
    x1 = rng.standard_normal(4000)
    x2 = 0.3 * x1 + rng.standard_normal(4000)
    e = rng.standard_normal(4000) * (1 + x1 * x1)
    y = 2.0 - 0.5 * x1 + 1.7 * x2 + e
    X = np.column_stack([np.ones(4000), x1, x2])
    inv = np.linalg.inv(X.T @ X)
    coef = inv @ X.T @ y
    res = y - X @ coef
    cov = inv * (res @ res) / (4000 - 3) if kind == "classical" else inv @ (X.T * res**2) @ X @ inv
    beta, se = O.ols_betas(y, [x1, x2], kind=kind)
    assert_close(beta, coef[1:], rtol=1e-10)
    assert_close(se, np.sqrt(np.diag(cov))[1:], rtol=1e-9)


def test_betas_and_ses_are_invariant_to_discounting_both_sides():
    """CV3: regressing e^{-rT} payoff on e^{-rT} cv gives the payoff-on-cv coefficients and SEs."""
    p = O.hedge_cv_paths(*ARGS, "call", n_steps=12, n_paths=5000, seed=9)
    D = p["discount"]
    for ctrl in ([p["cv1"]], [p["cv1"], p["cv2"]]):
        b0, s0 = O.ols_betas(p["payoff"], ctrl)
        b1, s1 = O.ols_betas(D * p["payoff"], [D * c for c in ctrl])
        assert_close(b1, b0, rtol=1e-11)
        assert_close(s1, s0, rtol=1e-11)


def test_fixed_beta_estimators_are_unbiased_at_a_wrong_hedge_vol():
    """§9.2 unbiasedness (non-tautological): hedge vol .20 against sigma .25; the fixed-beta estimators and
    the literal control (E cv = 0) stay unbiased; 2 rights x 2 N x 4 estimators within z_B(16, .01)
    (measured max |z| 1.49)."""
    zb = bonferroni_z(16, 0.01)
    cells = [(right, N) for right in ("call", "put") for N in (6, 26)]
    for (right, N), rng in zip(cells, independent_seeds(len(cells), base=7070)):
        p = O.hedge_cv_paths(*ARGS, right, n_steps=N, n_paths=20_000, seed=rng, hedge_sigma=0.20)
        ref = O.bs_price(*ARGS, right)
        smp = O.estimator_samples(p)["samples"]
        for name in ("plain", "literal", "delta_cv", "delta_gamma_cv"):
            m, _, se = O.summarize(smp[name])
            assert abs(m - ref) / se <= zb, (right, N, name, (m - ref) / se)


def test_literal_control_is_worse_than_delta_cv_at_N52():
    """ERRATA MS-05 negative control on a fresh seed: sd(literal) / sd(delta_cv) ≈ 1.67 (call) and 1.28
    (put) at N 52 (measured 1.66 / 1.29); asserted ≥ 1.15."""
    for right, rng in zip(("call", "put"), independent_seeds(2, base=5252)):
        smp = O.estimator_samples(O.hedge_cv_paths(*ARGS, right, n_steps=52, n_paths=20_000, seed=rng))["samples"]
        assert np.std(smp["literal"], ddof=1) >= 1.15 * np.std(smp["delta_cv"], ddof=1), right


def test_se_ladder_definitions_and_robust_orderings_on_fresh_seeds():
    """CV4 / MS-38 at 20k, N 52, ATM call: VRF = (SE_plain / SE)^2; combined = the antithetic run's
    delta-gamma rung; VRF_delta_cv ≥ 20, SE_delta_cv / SE_delta_gamma ≥ 2, VRF_combined / VRF_delta_gamma in
    [0.75, 1.35] (the 20k band of §9.2), antithetic + delta-CV worse than delta-CV."""
    s1, s2 = independent_seeds(2, base=3838)
    lad = O.se_ladder(*ARGS, "call", n_steps=52, n_paths=20_000, seeds=(s1, s2))
    for k, v in lad["se"].items():
        assert_close(lad["vrf"][k], (lad["se"]["plain"] / v) ** 2, rtol=1e-15)
    assert lad["vrf"]["delta_cv"] >= 20.0
    assert lad["se"]["delta_cv"] / lad["se"]["delta_gamma_cv"] >= 2.0
    assert 0.75 <= lad["vrf"]["combined"] / lad["vrf"]["delta_gamma_cv"] <= 1.35
    assert lad["se"]["delta_cv+antithetic"] > lad["se"]["delta_cv"]
    assert lad["vrf"]["antithetic"] >= 1.05


def test_se_ladder_rungs_come_from_the_stated_streams():
    a = O.se_ladder(*ARGS, "put", n_steps=6, n_paths=4000, seeds=(1, 2))
    o = O.run_cell(*ARGS, "put", n_steps=6, n_paths=4000, seed=1)
    t = O.run_cell(*ARGS, "put", n_steps=6, n_paths=4000, seed=2, antithetic=True)
    for rung, (src, est) in {"plain": (o, "plain"), "delta_cv": (o, "delta_cv"),
                             "delta_gamma_cv": (o, "delta_gamma_cv"), "antithetic": (t, "plain"),
                             "combined": (t, "delta_gamma_cv"), "delta_cv+antithetic": (t, "delta_cv")}.items():
        assert_close(a["se"][rung], src["estimators"][est][2], rtol=1e-15, label=rung)
        assert_close(a["mean"][rung], src["estimators"][est][0], rtol=1e-15, label=rung)


def test_degenerate_sample_threshold():
    """CV5 [H] / MS-31: S 100, K 110, T 1000, sigma .4, 20k paths is degenerate (sigma sqrt T 12.6 ≥ 3.89)."""
    assert O.degenerate_sample(0.4, 1000.0, 20_000)
    assert not O.degenerate_sample(0.25, 1.0, 20_000)
    zq = float(ndtri(1 - 1 / 20_000))
    assert O.degenerate_sample(1.0, (zq * (1 + 1e-12)) ** 2, 20_000)
    assert not O.degenerate_sample(1.0, (zq * (1 - 1e-12)) ** 2, 20_000)


def test_input_errors():
    with pytest.raises(ValueError):
        O.hedge_cv_paths(*ARGS, "call", n_steps=4, n_paths=101, seed=0, antithetic=True)
    with pytest.raises(ValueError):
        O.hedge_cv_paths(*ARGS, "straddle", n_steps=4, n_paths=100, seed=0)
    with pytest.raises(ValueError):
        O.hedge_cv_paths(*ARGS, "call", n_steps=4, n_paths=100, Z=np.zeros((4, 100)))
    with pytest.raises(ValueError):
        O.hedge_cv_paths(*ARGS, "call", n_steps=4, n_paths=100, seed=0, Z=np.zeros((100, 4)))
    with pytest.raises(ValueError):
        O.ols_betas(np.arange(5.0), [np.arange(5.0) ** 2], kind="hc3")


# --------------------------------------------------------------------------------------------- #
# 4. the golden index
# --------------------------------------------------------------------------------------------- #
DOMAIN_IDS = ("CV-G1", "CV-G2", "CV-G3")
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured")


def test_every_domain_id_is_indexed_with_a_label():
    assert tuple(G) == DOMAIN_IDS
    assert {i for ids in O.APPENDIX_A_ROWS.values() for i in ids} == set(DOMAIN_IDS)
    for gid, g in G.items():
        assert g.label.startswith("MC"), (gid, g.label)
        assert any(lab in g.label for lab in LABELS)
        assert g.values and g.where and g.errata, gid


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.M))
    for gid, g in G.items():
        assert set(g.errata) <= headings, (gid, set(g.errata) - headings)
    assert {"MS-05", "MS-31", "MS-38"} <= headings


def test_golden_mappings_are_read_only():
    with pytest.raises(TypeError):
        G["CV-G1"].values[("call", 4)]["bs"] = 0.0                       # type: ignore[index]
    with pytest.raises(TypeError):
        G["CV-G3"].values[(100.0, "call")]["vrf"]["plain"] = 2.0          # type: ignore[index]


def _replay_cv_g1_g2(right, N):
    o = O.run_cell(*ARGS, right, n_steps=N, n_paths=G["CV-G1"].setup["n_paths"], seed=O.MS05_SEEDS[N])
    g1 = G["CV-G1"].values[(right, N)]
    assert_close(o["bs"], g1["bs"], rtol=1e-13)
    for name in O.ESTIMATORS:
        assert_close(o["estimators"][name], g1["estimators"][name], rtol=1e-11, label=f"{right} {N} {name}")
        assert_close(o["z"][name], g1["z"][name], rtol=1e-9, atol=1e-9, label=f"z {right} {N} {name}")
    for key in ("cv1_mean", "cv2_mean"):
        assert_close(o[key], g1[key], rtol=1e-9, atol=1e-13, label=key)
    g2 = G["CV-G2"].values[(right, N)]
    for key in ("beta_delta_cv", "beta_delta_cv_se", "beta_delta_gamma_cv", "beta_delta_gamma_cv_se"):
        assert_close(o[key], g2[key], rtol=1e-11, label=f"{right} {N} {key}")


@pytest.mark.parametrize("right", ["call", "put"])
def test_cv_g1_g2_replay_at_N4(right):
    """Stored by recomputation: the 200k-path N 4 cells replayed from the oracle (≈ 0.6 s each)."""
    _replay_cv_g1_g2(right, 4)


@pytest.mark.slow
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("N", [12, 52])
def test_cv_g1_g2_replay_slow(right, N):
    """Stored by recomputation: the 200k-path N 12 / 52 cells (2-5 s each)."""
    _replay_cv_g1_g2(right, N)


@pytest.mark.slow
@pytest.mark.parametrize("K,right", O.LADDER_CELLS)
def test_cv_g3_replay_slow(K, right):
    """Stored by recomputation: the 100k-path N 52 SE ladder per cell (3-5 s each)."""
    lad = O.se_ladder(C["S"], K, C["T"], C["r"], C["q"], C["sigma"], right)
    g = G["CV-G3"].values[(K, right)]
    for part in ("se", "mean", "vrf"):
        for rung in O.LADDER_RUNGS:
            assert_close(lad[part][rung], g[part][rung], rtol=1e-11, label=f"{K} {right} {part} {rung}")
    for rung in O.LADDER_RUNGS:
        assert_close(lad["z"][rung], g["z"][rung], rtol=1e-8, atol=1e-8, label=f"z {rung}")


def test_cv_g1_stored_means_are_unbiased_and_controls_centred():
    """§9.2 CV-G1: every estimator's stored mean within z_B(36, .01) of BS (measured max |z| 1.251); the
    stored control means within z_B(12, .01) of 0."""
    vals = G["CV-G1"].values
    zs = np.array([v["z"][k] for v in vals.values() for k in O.ESTIMATORS])
    assert zs.size == 36
    assert np.all(np.abs(zs) <= bonferroni_z(36, 0.01))
    zc = np.array([v[k][0] / v[k][1] for v in vals.values() for k in ("cv1_mean", "cv2_mean")])
    assert np.all(np.abs(zc) <= bonferroni_z(12, 0.01))
    for (right, _), v in vals.items():
        assert_close(v["bs"], P5.bs(C["S"], C["K"], C["T"], C["r"], C["sigma"], C["q"], right), rtol=1e-13)


def test_cv_g1_stored_sds_order_as_ms05_states():
    """MS-05: sd(plain) > sd(literal) > sd(delta_cv) > sd(delta_gamma_cv) at every stored N and right, and the
    regression rungs are no worse than the fixed ones."""
    for key, v in G["CV-G1"].values.items():
        sd = {k: v["estimators"][k][1] for k in O.ESTIMATORS}
        assert sd["plain"] > sd["literal"] > sd["delta_cv"] > sd["delta_gamma_cv"], key
        assert sd["delta_cv_reg"] <= sd["delta_cv"] and sd["delta_gamma_cv_reg"] <= sd["delta_gamma_cv"], key


def test_cv_g2_stored_betas_approach_the_fixed_values():
    """The regression betas approach (1, 1/2) as N grows: |b1 - 1| and |b2 - 1/2| shrink from N 4 to 52 and
    are within ±0.01 of (1, 1/2) at N 52 (the §9.2 delta-gamma band)."""
    v = G["CV-G2"].values
    for right in ("call", "put"):
        d = [abs(v[(right, N)]["beta_delta_cv"] - 1.0) for N in (4, 12, 52)]
        assert d[0] > d[1] > d[2], right
        b1, b2 = v[(right, 52)]["beta_delta_gamma_cv"]
        assert abs(b1 - 1.0) <= 0.01 and abs(b2 - 0.5) <= 0.01, right
        for N in (4, 12, 52):
            assert v[(right, N)]["beta_delta_cv_se"] > 0
            assert all(s > 0 for s in v[(right, N)]["beta_delta_gamma_cv_se"])


def test_cv_g3_stored_ladder_satisfies_the_asserted_orderings():
    """§9.2 CV-G3 (100k band): VRF_anti ≥ 1.05 on the ATM / ITM cells; VRF_delta_cv ≥ 20; SE_delta_cv /
    SE_delta_gamma ≥ 2; VRF_combined / VRF_delta_gamma in [0.9, 1.25]; antithetic + delta-CV worse than
    delta-CV (MS-38)."""
    for (K, right), v in G["CV-G3"].values.items():
        if (K, right) in ((100.0, "call"), (100.0, "put"), (80.0, "call")):
            assert v["vrf"]["antithetic"] >= 1.05, (K, right)
        assert v["vrf"]["delta_cv"] >= 20.0
        assert v["se"]["delta_cv"] / v["se"]["delta_gamma_cv"] >= 2.0
        assert 0.9 <= v["vrf"]["combined"] / v["vrf"]["delta_gamma_cv"] <= 1.25, (K, right)
        assert v["se"]["delta_cv+antithetic"] > v["se"]["delta_cv"], (K, right)
        assert_close(v["vrf"]["plain"], 1.0, rtol=1e-15)


def _g1(right, N, est, i=1):
    return G["CV-G1"].values[(right, N)]["estimators"][est][i]


def _g2(right, N, key, j=None):
    x = G["CV-G2"].values[(right, N)][key]
    return x if j is None else x[j]


def _g3(K, right, rung):
    return G["CV-G3"].values[(K, right)]["vrf"][rung]


#: (value, printed, units of the last printed digit allowed). The contract printed CV-G1 call N 52 plain
#: "18.067" and the CV-G3 ATM-call delta-gamma VRF "5762" by rounding the reader's already rounded prints
#: (18.0665, 5761.5; the full values are 18.066483 and 5761.487), so those two carry 0.52 units (double
#: rounding); everything else half a unit.
PRINTED = [
    (_g1("call", 4, "plain"), "17.986", 0.5), (_g1("call", 4, "delta_cv"), "3.733", 0.5),
    (_g1("call", 4, "delta_gamma_cv"), "1.731", 0.5), (_g1("call", 12, "delta_cv"), "2.238", 0.5),
    (_g1("call", 12, "delta_gamma_cv"), "0.735", 0.5), (_g1("call", 52, "plain"), "18.067", 0.52),
    (_g1("call", 52, "delta_cv"), "1.103", 0.5), (_g1("call", 52, "delta_gamma_cv"), "0.2332", 0.5),
    (_g1("put", 52, "plain"), "10.539", 0.5), (_g1("put", 52, "delta_cv"), "1.103", 0.5),
    (_g1("put", 52, "delta_gamma_cv"), "0.2376", 0.5), (_g1("call", 52, "literal"), "1.839", 0.5),
    (_g1("put", 52, "literal"), "1.414", 0.5),
    (max(abs(z) for v in G["CV-G1"].values.values() for z in v["z"].values()), "1.25", 0.5),
    (_g2("call", 4, "beta_delta_cv"), "1.02156", 0.5), (_g2("call", 12, "beta_delta_cv"), "1.00704", 0.5),
    (_g2("call", 52, "beta_delta_cv"), "1.00156", 0.5), (_g2("put", 4, "beta_delta_cv"), "0.98057", 0.5),
    (_g2("put", 12, "beta_delta_cv"), "0.99346", 0.5), (_g2("put", 52, "beta_delta_cv"), "0.99891", 0.5),
    (_g2("call", 4, "beta_delta_gamma_cv", 0), "0.96232", 0.5),
    (_g2("call", 4, "beta_delta_gamma_cv", 1), "0.45163", 0.5),
    (_g2("call", 12, "beta_delta_gamma_cv", 0), "0.98748", 0.5),
    (_g2("call", 12, "beta_delta_gamma_cv", 1), "0.47929", 0.5),
    (_g2("call", 52, "beta_delta_gamma_cv", 0), "0.99717", 0.5),
    (_g2("call", 52, "beta_delta_gamma_cv", 1), "0.49525", 0.5),
    (_g2("put", 4, "beta_delta_gamma_cv", 0), "1.09386", 0.5),
    (_g2("put", 4, "beta_delta_gamma_cv", 1), "0.45815", 0.5),
    (_g2("put", 12, "beta_delta_gamma_cv", 0), "1.03197", 0.5),
    (_g2("put", 12, "beta_delta_gamma_cv", 1), "0.48232", 0.5),
    (_g2("put", 52, "beta_delta_gamma_cv", 0), "1.00744", 0.5),
    (_g2("put", 52, "beta_delta_gamma_cv", 1), "0.49592", 0.5),
    (_g3(100.0, "call", "antithetic"), "1.8", 0.5), (_g3(100.0, "call", "delta_cv"), "268", 0.5),
    (_g3(100.0, "call", "delta_gamma_cv"), "5762", 0.52), (_g3(100.0, "call", "combined"), "5666", 0.5),
    (_g3(100.0, "put", "antithetic"), "1.9", 0.5), (_g3(100.0, "put", "delta_cv"), "92", 0.5),
    (_g3(100.0, "put", "delta_gamma_cv"), "1911", 0.5), (_g3(100.0, "put", "combined"), "1953", 0.5),
    (_g3(80.0, "call", "antithetic"), "5.2", 0.5), (_g3(80.0, "call", "delta_cv"), "1213", 0.5),
    (_g3(80.0, "call", "delta_gamma_cv"), "21936", 0.5), (_g3(80.0, "call", "combined"), "23872", 0.5),
    (_g3(120.0, "call", "antithetic"), "1.2", 0.5), (_g3(120.0, "call", "delta_cv"), "111", 0.5),
    (_g3(120.0, "call", "delta_gamma_cv"), "2463", 0.5), (_g3(120.0, "call", "combined"), "2606", 0.5),
    (_g3(80.0, "put", "antithetic"), "1.1", 0.5), (_g3(80.0, "put", "delta_cv"), "43", 0.5),
    (_g3(80.0, "put", "delta_gamma_cv"), "756", 0.5), (_g3(80.0, "put", "combined"), "862", 0.5),
    (G["CV-G3"].values[(100.0, "call")]["se"]["delta_cv+antithetic"], "0.00482", 0.5),
    (G["CV-G3"].values[(100.0, "call")]["se"]["delta_cv"], "0.00347", 0.5),
]


@pytest.mark.parametrize("value,printed,units", PRINTED)
def test_contract_printed_digits_are_documentation(value, printed, units):
    """The contract's printed strings agree with the full-precision stored values at their own printed
    precision (half a unit in the last printed digit; 0.52 for the two double-rounded prints)."""
    decimals = len(printed.split(".")[1]) if "." in printed else 0
    assert_close(value, float(printed), atol=units * 10.0**-decimals * (1 + 1e-9), label=printed)
