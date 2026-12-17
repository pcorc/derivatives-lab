"""Self-test of the Phase 7 surface oracle ``dlab.tests._p7_oracle.surface`` (contract §1.4, sub-gate
G0-surface).

The oracle is the golden source of B1 (``vol.surface``), so it is validated here without reference to
the code it will judge:

1. independence: an AST scan (numpy / scipy / stdlib only; the contract also allows
   ``dlab.tests.oracles.heston_lewis``, ``dlab.tests._p5_oracle`` and ``dlab.tests._helpers``, none of
   which the module uses); the scanner itself is checked on a synthetic source;
2. the two contract §1.4 rows of this domain: the forward-space bisection IV against a scalar brentq on
   the spot-form BS (200 SF-G1 cells, atol 1e-13); Durrleman g with analytic w', w'' against
   five-point central differences on the SF-G5 grid (atol 1e-9) and min g -0.032864 at k 0.8793
   (atol 1e-5);
3. the building blocks behind §2.2: Black-76 against ``_p5_oracle.black`` and the separately written
   spot form (the SF4 mapping), parity fits (noise-free exactness, OLS = ``np.polyfit``, the known-DF
   form), the K-space Durrleman density against the Black-price second difference, the interpolants
   (node reproduction, scipy agreement, linear derivative convention), the SF8 dense checks on SF-G5 /
   SF-G6, the GL Lewis pricer against the adaptive-quad ``oracles.heston_lewis`` (1e-11 S), the
   rho = 0 symmetry, time interpolation, calendar, Lee, the GV-30 rules and the flat-smile log
   contract;
4. the golden index: every Appendix A row of this domain (SF-G1 ... SF-G9) is present with a
   provenance label, its ERRATA ids exist in specs/ERRATA.md, and every stored value is recomputed
   from the oracle's functions (rtol 1e-11 unless ``GOLDEN_TOLERANCES`` / ``ROUNDOFF_BOUNDS`` say
   otherwise). The contract's printed digits are documentation: compared at their printed precision
   only, and the SF-G3 provenance discrepancy (the reader smile) is reproduced explicitly.

Sources: Phase 7 interface contract §1.4, §2.2, Appendix A (SF-G1 ... SF-G9), Appendix B, Appendix C
F5 / F9; ERRATA HP-03, HP-09, HP-25, HP-31, DO-20, GV-30.
"""
from __future__ import annotations

import ast
import functools
import math
import pathlib
import re
import sys
from collections.abc import Mapping

import numpy as np
import pytest
from scipy import optimize
from scipy.interpolate import CubicSpline, PchipInterpolator

from dlab.tests import _p5_oracle as P5
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import surface as O
from dlab.tests.oracles.heston_lewis import heston_call_lewis

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
GOLDEN_IDS = tuple(f"SF-G{i}" for i in range(1, 10))
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured", "[H]")


@functools.lru_cache(maxsize=None)
def _fresh(gid: str):
    return O.compute_golden(gid)


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests.oracles.heston_lewis", "dlab.tests._p5_oracle", "dlab.tests._helpers"}


def _imports(source: str) -> set[str]:
    """Imported names; ``from dlab.x import y`` records dlab.x.y; dynamic imports are recorded."""
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            if node.level == 0 and mod.split(".")[0] == "dlab":
                mods.update(f"{mod}.{a.name}" for a in node.names)
            else:
                mods.add(mod)
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("import_module", "__import__"):
                mods.add("<dynamic import>")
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


def test_import_scanner_flags_dlab_relative_and_dynamic_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.vol import surface\n"
           "from . import x\nimport dlab.models.heston\nfrom dlab.tests import _p5_oracle\n"
           "from dlab.tests.oracles import heston_lewis\nimport pandas\nimport importlib\n"
           "m = importlib.import_module('dlab.vol')\n")
    assert _bad_imports(src) == [".", "<dynamic import>", "dlab.models.heston",
                                 "dlab.vol.surface", "pandas"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert not _bad_imports(src), f"surface oracle imports {_bad_imports(src)}"
    assert not any(n.startswith("dlab") for n in _imports(src))


def test_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert not missing, missing


# --------------------------------------------------------------------------------------------- #
# 2. Black-76, forward-space mapping, bisection IV (contract §1.4 row 1)
# --------------------------------------------------------------------------------------------- #
def test_black76_matches_p5_oracle_and_parity():
    F, K = 101.3, np.array([60.0, 90.0, 101.3, 120.0, 180.0])
    T, DF, sig = 0.7, 0.97, 0.33
    c, p = O.black76(F, K, T, sig, DF, True), O.black76(F, K, T, sig, DF, False)
    assert_close(c, P5.black(F, K, T, DF, sig, "call"), rtol=1e-13, atol=1e-14)
    assert_close(p, P5.black(F, K, T, DF, sig, "put"), rtol=1e-13, atol=1e-14)
    assert_close(c - p, DF * (F - K), atol=1e-12)
    h = 1e-6
    fd = (O.black76(F, K, T, sig + h, DF) - O.black76(F, K, T, sig - h, DF)) / (2 * h)
    assert_close(O.black76_vega(F, K, T, sig, DF), fd, rtol=1e-7, atol=1e-9)


def test_forward_space_mapping_is_exact_black76():
    c = O.sfg1_cells(n=500, seed=11)
    S1, r1, q1 = O.forward_space_args(c["F"], c["DF"], c["T"])
    assert_close(q1, 0.0, atol=1e-300)
    spot = O.bs_spot(S1, c["K"], c["T"], r1, q1, c["sigma"], c["call"])
    assert_close(spot, c["price"], rtol=1e-12, atol=1e-12)
    assert np.array_equal(O.otm_is_call([99.0, 100.0, 101.0], 100.0), [False, True, True])


def test_sfg1_cells_follow_the_design():
    c = O.sfg1_cells()
    assert c["F"].size == 4000
    assert np.all(np.abs(np.log(c["F"] / 100.0)) <= 0.1)
    assert set(np.unique(c["T"]).tolist()) == set(O.SFG1["taus"])
    assert np.all(np.abs(c["k"]) <= 3.0 * c["sigma"] * np.sqrt(c["T"]) + 1e-15)
    rate = -np.log(c["DF"]) / c["T"]
    assert np.all((rate >= -0.02 - 1e-12) & (rate <= 0.08 + 1e-12))
    assert np.all((c["sigma"] >= 0.05) & (c["sigma"] <= 1.2))
    assert np.array_equal(c["call"], c["K"] >= c["F"])


def test_bisection_iv_matches_scalar_brentq_on_200_cells():
    """Contract §1.4 row 1: forward-space bisection vs a scalar brentq on the spot-form BS at the SF4
    mapping (a separate pricer), 200 SF-G1 cells, atol 1e-13."""
    c = O.sfg1_cells()
    idx = np.random.default_rng(2026).choice(c["F"].size, 200, replace=False)
    iv = O.iv_bisect(c["price"][idx], c["F"][idx], c["K"][idx], c["T"][idx], c["DF"][idx],
                     c["call"][idx])
    S1, r1, _ = O.forward_space_args(c["F"][idx], c["DF"][idx], c["T"][idx])
    ref = np.empty(200)
    for j, i in enumerate(idx):
        def f(s, i=i, j=j):
            return float(O.bs_spot(S1[j], c["K"][i], c["T"][i], r1[j], 0.0, s, c["call"][i])) - c["price"][i]
        ref[j] = optimize.brentq(f, 1e-6, 5.0, xtol=1e-16, rtol=4 * np.finfo(float).eps,
                                  maxiter=500)
    assert np.all(np.isfinite(iv))
    assert_close(iv, ref, atol=1e-13)
    assert_close(iv, c["sigma"][idx], atol=1e-13)


def test_bisection_iv_nan_outside_the_band_and_put_call_consistency():
    F, K, T, DF = 100.0, np.array([80.0, 100.0, 125.0]), 0.5, 0.98
    lower = DF * np.maximum(F - K, 0.0)
    assert np.all(np.isnan(O.iv_bisect(lower, F, K, T, DF, True)))           # at intrinsic
    assert np.all(np.isnan(O.iv_bisect(DF * F, F, K, T, DF, True)))          # at the upper bound
    assert np.all(np.isnan(O.iv_bisect(np.nan, F, K, T, DF, True)))
    p = O.black76(F, K, T, 0.27, DF, False)
    assert_close(O.iv_bisect(p, F, K, T, DF, False), 0.27, atol=1e-13)
    vega = O.black76_vega(F, K, T, 0.27, DF)
    assert_close(O.iv_half_spread(1.0, 1.2, vega), 0.2 / (2 * vega), rtol=1e-15)
    assert np.isnan(O.iv_half_spread(np.nan, 1.2, 3.0))


# --------------------------------------------------------------------------------------------- #
# 3. parity fits (SF3, HP-31) and the SF-G2 / SF-G3 designs
# --------------------------------------------------------------------------------------------- #
def test_parity_fits_are_exact_on_noise_free_quotes():
    s = O.sfg2_slice(0.25)
    ols = O.parity_ols(s["K"], s["C"], s["P"])
    assert_close(ols["F"], s["F"], rtol=1e-13)
    assert_close(ols["DF"], s["DF"], rtol=1e-12)
    assert ols["n_pairs"] == s["K"].size and ols["resid_sd"] < 1e-12
    w = np.linspace(1.0, 3.0, s["K"].size)
    assert_close(O.parity_wls(s["K"], s["C"], s["P"], w)["F"], s["F"], rtol=1e-13)
    assert_close(O.parity_known_df(s["K"], s["C"], s["P"], s["DF"], w), s["F"], rtol=1e-13)
    assert_close(O.parity_known_df(s["K"], s["C"], s["P"], s["DF"]), s["F"], rtol=1e-13)


def test_parity_ols_matches_polyfit_and_wls_equal_weights():
    d = O.sfg3_quotes(1003)
    ols = O.parity_ols(d["K"], d["C"], d["P"])
    b, a = np.polyfit(d["K"], d["C"] - d["P"], 1)
    assert_close(ols["DF"], -b, rtol=1e-12)
    assert_close(ols["F"], a / -b, rtol=1e-12)
    assert_close(O.parity_wls(d["K"], d["C"], d["P"], 2.5)["F"], ols["F"], rtol=1e-13)
    sel = np.abs(np.log(d["K"] / d["F"])) <= 0.1
    atm = O.parity_atm_window(d["K"], d["C"], d["P"], d["F"])
    assert atm["n_pairs"] == int(sel.sum()) and 0 < atm["n_pairs"] < d["K"].size


def test_sfg3_quotes_stay_within_the_half_spread():
    d = O.sfg3_quotes(1000)
    assert_close(d["K"], np.arange(60.0, 140.01, 2.5), atol=1e-12)
    assert np.all(np.abs(d["C"] - d["C_true"]) <= 0.5 * d["spread_C"])
    assert np.all(np.abs(d["P"] - d["P_true"]) <= 0.5 * d["spread_P"])
    assert np.all(d["spread_C"] >= 0.05) and np.all(d["spread_P"] >= 0.05)
    assert_close(d["F"], 100.0 * math.exp(0.025 * 0.5), rtol=1e-15)


def test_sfg3_wls_beats_ols():
    """SF-G3 / HP-31: WLS < 0.8 OLS with the stated smile over 400 seeds (the stored values are
    recomputed in the index), and < 0.9 OLS over the non-slow 50-seed version."""
    fresh = _fresh("SF-G3")
    assert fresh["rmse_F_wls_spread"] < 0.8 * fresh["rmse_F_ols"]
    assert fresh["rmse_F_atm10"] < fresh["rmse_F_ols"]
    assert fresh["rmse_DF_atm10"] > fresh["rmse_DF_ols"] > fresh["rmse_DF_wls_spread"]
    short = O.sfg3_study(n_seeds=O.SFG3["n_seeds_short"])
    assert short["rmse_F_wls_spread"] < 0.9 * short["rmse_F_ols"]


def test_sfg3_reader_smile_reproduces_the_printed_digits():
    """The contract / HP-31 digits 0.0524 / 0.0416 / 0.0330 come from the reader's effective smile
    slope 0.05 (probe1 c); the stated slope 0.25 gives 0.0525 / 0.0414 / 0.0331 (GOLDENS note)."""
    fresh = _fresh("SF-G3")
    reader = O.sfg3_study(slope=0.05)
    for key, printed in (("rmse_F_ols", 0.0524), ("rmse_F_atm10", 0.0416),
                         ("rmse_F_wls_spread", 0.0330)):
        assert_close(reader[key], printed, atol=5e-5, label=key)
    assert_close(fresh["rmse_F_known_df_wls"], 0.0331, atol=5e-5)


def test_sfg2_round_trip_bounds():
    fresh = _fresh("SF-G2")
    assert fresh["n_nodes"] == 5 * 41
    assert fresh["max_rel_F"] <= 1e-14 and fresh["max_iv_err_curve_df"] <= 1e-13
    s = O.sfg2_slice(3.0)
    assert_close(s["K"], np.round(s["K"], 2), atol=1e-12)
    assert_close(s["sigma"], 0.2 - 0.3 * s["k"] / 7.0 + 0.5 * s["k"] ** 2, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# 4. raw SVI, Durrleman g, densities (contract §1.4 row 2; SF-G5)
# --------------------------------------------------------------------------------------------- #
def _svi_grid():
    return np.linspace(O.SFG5["k_lo"], O.SFG5["k_hi"], O.SFG5["n_grid"])


def test_durrleman_g_analytic_vs_central_differences():
    """Contract §1.4 row 2: g from analytic w', w'' vs five-point central differences of w on the
    SF-G5 grid (atol 1e-9); min g -0.032864 at k 0.8793 (atol 1e-5)."""
    k = _svi_grid()
    h = 1e-3
    w = lambda x: O.svi_raw(x)[0]  # noqa: E731
    W, W1, W2 = O.svi_raw(k)
    d1 = (-w(k + 2 * h) + 8 * w(k + h) - 8 * w(k - h) + w(k - 2 * h)) / (12 * h)
    d2 = (-w(k + 2 * h) + 16 * w(k + h) - 30 * W + 16 * w(k - h) - w(k - 2 * h)) / (12 * h * h)
    assert_close(d1, W1, atol=1e-10)
    assert_close(d2, W2, atol=1e-8)
    assert_close(O.durrleman_g(k, W, d1, d2), O.durrleman_g(k, W, W1, W2), atol=1e-9)
    gm = O.svi_g_min()
    assert_close(gm["g_min_grid"], -0.032864, atol=1e-5)
    assert_close(gm["k_min_grid"], 0.8793, atol=1e-5)
    assert_close(gm["k_min"], 0.8793, atol=1e-4)
    assert gm["g_min"] <= gm["g_min_grid"]


def test_durrleman_g_formula_and_nan_rule():
    k, w, w1, w2 = 0.3, 0.05, 0.1, 0.4
    expected = (1 - k * w1 / (2 * w)) ** 2 - w1 ** 2 / 4 * (1 / w + 0.25) + w2 / 2
    assert_close(O.durrleman_g(k, w, w1, w2), expected, rtol=1e-15)
    assert np.all(np.isnan(O.durrleman_g([0.1, 0.1, 0.1], [0.0, -0.01, np.nan], 0.1, 0.1)))
    assert_close(O.durrleman_g(np.zeros(3), 0.04, 0.0, 0.0), 1.0, rtol=1e-15)   # flat smile


def test_svi_negative_interval_and_k_space_density():
    iv = O.svi_negative_interval()
    assert iv["contiguous"]
    assert_close(iv["k_lo"], 0.6425, atol=2e-4)
    assert_close(iv["k_hi"], 1.2569, atol=2e-4)
    assert_close([iv["k_lo_grid"], iv["k_hi_grid"]], [0.6425, 1.2569], atol=1e-9)
    for x in (iv["k_lo"], iv["k_hi"]):
        assert_close(O.durrleman_g(x, *O.svi_raw(x)), 0.0, atol=1e-13)
    kd = O.SFG5["k_density"]
    W = O.svi_raw(kd)
    pK, pk = O.durrleman_density_K(kd, *W), O.durrleman_density_k(kd, *W)
    assert_close(pK, O.svi_fd_density(kd), rtol=1e-5)
    assert_close(pK, pk / math.exp(kd), rtol=1e-15)
    assert_close(pK, -4.828657e-5, atol=5e-12)
    # printed at h = 1e-4 K; round-off of the second difference: see GOLDEN_TOLERANCES (measured 5.3e-11)
    assert_close(O.svi_fd_density(kd), -4.828654e-5, atol=2e-10)
    assert_close(pk, -1.163326e-4, atol=5e-11)


def test_durrleman_density_sign_matches_the_black_price_second_difference():
    """g < 0 exactly where the strike-space density of Black prices at the SVI vols is negative."""
    k = _svi_grid()
    W = O.svi_raw(k)[0]
    K = np.exp(k)
    d2 = O.second_difference(K, O.black76(1.0, K, 1.0, np.sqrt(W), 1.0, True))
    neg = k[1:-1][d2 < 0]
    iv = O.svi_negative_interval()
    assert_close([neg.min(), neg.max()], [iv["k_lo"], iv["k_hi"]], atol=2e-4)
    pK = O.durrleman_density_K(k[1:-1], *O.svi_raw(k[1:-1]))
    # the second difference at step 1e-4 in k carries eps c / h^2 roundoff (<= 1e-6 in the deep-ITM
    # left wing, where c ~ 0.8 and h ~ 2e-5)
    assert_close(d2, pK, atol=2e-6)


def test_second_difference_is_exact_on_quadratics():
    x = np.array([0.0, 0.1, 0.35, 0.4, 1.0, 1.7])
    assert_close(O.second_difference(x, 3 * x * x - x + 2), 6.0, rtol=1e-12)


def test_svi_chain_durrleman_findings_stay_inside_the_contract_window():
    ch = _fresh("SF-G5")["chain"]
    lo, hi = O.SFG5["findings_inside"]
    assert ch["n_flagged"] > 0 and lo <= ch["flagged_min_k"] and ch["flagged_max_k"] <= hi
    assert ch["n_flagged_inside_core"] >= 1


def test_lee_and_svi_wing_slopes():
    right, left = O.svi_wing_slopes()
    assert_close([right, left], [0.1738286, 0.0923714], rtol=1e-12)
    assert np.array_equal(O.lee_slope_ok([right, left, 0.0, 2.0, 2.5]), [True, True, True, True, False])


# --------------------------------------------------------------------------------------------- #
# 5. interpolants of w(k) and the SF8 dense checks (SF-G6, DO-20)
# --------------------------------------------------------------------------------------------- #
KN = np.array([-0.4, -0.2, -0.05, 0.0, 0.1, 0.3])
WN = np.array([0.031, 0.022, 0.0175, 0.017, 0.0168, 0.019])


@pytest.mark.parametrize("kind", O.INTERPOLANTS)
def test_interpolants_reproduce_the_nodes(kind):
    f = O.w_interpolant(KN, WN, kind)
    assert_close(f(KN), WN, rtol=1e-15, atol=1e-18)


def test_interpolants_match_scipy_and_the_linear_convention():
    x = np.linspace(-0.4, 0.3, 57)
    for nu in (0, 1, 2):
        assert_close(O.w_interpolant(KN, WN, "pchip")(x, nu), PchipInterpolator(KN, WN)(x, nu),
                     rtol=1e-15, atol=1e-15)
        assert_close(O.w_interpolant(KN, WN, "cubic")(x, nu),
                     CubicSpline(KN, WN, bc_type="natural")(x, nu), rtol=1e-15, atol=1e-15)
    assert_close(O.w_interpolant(KN, WN, "cubic")(KN[[0, -1]], 2), 0.0, atol=1e-12)
    lin = O.w_interpolant(KN, WN, "linear")
    slopes = np.diff(WN) / np.diff(KN)
    assert_close(lin(KN, 1), np.r_[slopes, slopes[-1]], rtol=1e-15)   # right segment at nodes
    assert_close(lin(0.5 * (KN[1:] + KN[:-1]), 1), slopes, rtol=1e-15)
    assert_close(lin(x, 2), 0.0, atol=1e-300)
    with pytest.raises(ValueError):
        O.w_interpolant(KN, WN, "akima")


def test_check_grid_is_uniform_over_the_node_range():
    g = O.check_grid(KN)
    assert g.size == O.CHECK_POINTS == 401
    assert_close([g[0], g[-1]], [KN[0], KN[-1]], rtol=1e-15)
    assert_close(np.diff(g), (KN[-1] - KN[0]) / 400, rtol=1e-9)


def test_heston_gl_pricer_matches_the_adaptive_quad_oracle():
    for P, ks in ((O.SFG6, np.linspace(-0.35, 0.25, 9)), (O.SFG8, np.r_[-0.2, -0.05, 0.05, 0.2])):
        p = {k: P[k] for k in ("kappa", "theta", "xi", "rho", "v0")}
        F = P["S"] * math.exp((P["r"] - P["q"]) * P["T"])
        K = F * np.exp(ks)
        ref = heston_call_lewis(P["S"], K, P["T"], P["r"], P["q"], **p)
        assert_close(O.heston_call_gl(P["S"], K, P["T"], P["r"], P["q"], **p), ref,
                     atol=1e-11 * P["S"])
        put = O.heston_put_gl(P["S"], K, P["T"], P["r"], P["q"], **p)
        assert_close(put, P5.heston_lewis(P["S"], K, P["T"], P["r"], P["q"], **p, right="put"),
                     atol=1e-11 * P["S"])


def test_sfg6_interpolant_facts():
    """DO-20: the linear interpolant of w has butterfly_price findings exactly at the first three
    interior nodes (k -.275, -.2, -.125); pchip and natural cubic have none; IV error ordering."""
    s = _fresh("SF-G6")
    assert_close(s["linear"]["flagged_k_check_grid"], [-0.275, -0.2, -0.125], atol=1e-12)
    assert s["pchip"]["flagged_k_check_grid"] == () and s["cubic"]["flagged_k_check_grid"] == ()
    assert s["linear"]["min_d2_check_grid"] < 0 < s["pchip"]["min_d2_check_grid"]
    assert s["linear"]["min_d2_true_grid"] < 0 < s["cubic"]["min_d2_true_grid"]
    err = {k: s[k]["max_iv_err_vol_pts"] for k in O.INTERPOLANTS}
    assert err["cubic"] < err["pchip"] < err["linear"]
    for kind, printed in (("linear", 0.745), ("pchip", 0.522), ("cubic", 0.146)):
        assert_close(err[kind], printed, atol=5e-4, label=kind)
    for kind, printed in (("linear", -0.150), ("pchip", 7.06e-5), ("cubic", 7.45e-5)):
        # the contract prints the reader's DISCOUNTED second differences (Appendix C F9)
        assert_close(s[kind]["min_d2_true_grid"] * s["DF"], printed, rtol=6e-3, label=kind)
    for kind, printed in (("linear", -0.0057), ("pchip", 7.46e-5), ("cubic", 7.86e-5)):
        assert_close(s[kind]["min_d2_check_grid"], printed, rtol=1e-2, label=kind)


def test_sfg6_nodes_have_a_locally_concave_stretch():
    """The reason linear-in-w is arbitrageable here: w is locally concave between the first nodes."""
    w = np.asarray(_fresh("SF-G6")["node_w"])
    assert np.all(np.diff(w, 2)[:3] < 0)


def test_price_convexity_scan_is_clean_on_a_flat_smile():
    k = np.linspace(-0.5, 0.5, 9)
    s = O.price_convexity_scan(k, np.full(9, 0.04 * 0.5), "linear", tau=0.5, F=100.0)
    d = O.durrleman_scan(k, np.full(9, 0.04 * 0.5), "cubic")
    assert s["flagged_k"].size == 0 and s["min_d2"] > 0
    assert d["flagged_k"].size == 0 and d["min_g"] > 0.99


# --------------------------------------------------------------------------------------------- #
# 6. rho = 0 symmetry (SF-G8), time interpolation, calendar, GV-30, OTM price
# --------------------------------------------------------------------------------------------- #
def test_sfg8_rho0_symmetry():
    s = _fresh("SF-G8")
    assert s["max_asymmetry"] <= 1e-12
    assert_close(s["iv_plus"], s["iv_minus"], atol=1e-10)
    assert_close(s["iv_minus_put"], s["iv_minus"], atol=1e-10)
    assert_close(s["iv_plus"], [0.094967665221, 0.108150222482, 0.133368832302], atol=1e-9)


def test_time_interpolation_rules():
    s = _fresh("SF-G4")
    assert_close(s["w"], 0.02375, rtol=1e-12)
    assert_close(s["sigma"], 0.2179449472, atol=5e-11)
    assert_close(O.total_variance_time(1.0, 0.25, 2.0, 1.0, np.array([0.25, 1.0])), [1.0, 2.0],
                 rtol=1e-15)
    F1, F2, t1, t2 = 100.5, 103.0, 0.25, 1.0
    t = np.array([0.25, 0.4, 0.7, 1.0])
    Ft = O.loglinear_time(F1, t1, F2, t2, t)
    assert_close(Ft[[0, -1]], [F1, F2], rtol=1e-15)
    carry = np.log(Ft / F1) / (t - t1 + 1e-300)
    assert_close(carry[1:], math.log(F2 / F1) / (t2 - t1), rtol=1e-12)           # constant carry
    w1 = 0.25 ** 2 * 0.25
    assert_close(math.sqrt(O.flat_time_extrapolation(w1, 0.25, 0.1) / 0.1), 0.25, rtol=1e-15)


def test_calendar_rule():
    s = _fresh("SF-G7")
    assert s["violation"] and s["gap"] < 0
    assert_close([s["w_short"], s["w_long"]], [0.0225, 0.0196], rtol=1e-14)
    assert float(O.calendar_gap(0.2 ** 2 * 0.25, 0.2 ** 2 * 1.0)) > 0          # equal IVs: none


def test_gv30_smile_dynamics_rules():
    assert_close(O.smile_dynamics_beta(-0.088, "sticky_strike"), 0.0, atol=1e-300)
    assert_close(O.smile_dynamics_beta(-0.088, "sticky_moneyness"), 0.088, rtol=1e-15)
    assert_close(O.smile_dynamics_beta(-0.088, "sticky_local_vol"), -0.088, rtol=1e-15)
    assert_close(O.smile_dynamics_beta(np.array([-0.1, 0.2]), "sticky_moneyness"), [0.1, -0.2],
                 rtol=1e-15)
    with pytest.raises(ValueError):
        O.smile_dynamics_beta(-0.088, "sticky_delta")
    s = _fresh("SF-G9")
    assert_close(s["skew_exact"], -0.088, rtol=1e-12)
    assert_close(s["skew_pchip"], -0.088, rtol=2e-3)
    assert_close(s["skew_cubic"], -0.088, rtol=2e-3)
    # the skew formula against a direct derivative of sigma(K) in ln K
    h = 1e-5
    d = (O.log_moneyness_skew_sigma(math.exp(h), 1.0) - O.log_moneyness_skew_sigma(math.exp(-h), 1.0)) / (2 * h)
    sig = O.log_moneyness_skew_sigma(1.0, 1.0)
    w1 = 2 * sig * d * 0.5                                    # w = sigma^2 tau -> w' = 2 sigma sigma' tau
    assert_close(O.skew_from_w(w1, sig, 0.5), d, rtol=1e-12)
    assert_close(d, -0.088, rtol=1e-9)


def test_flat_smile_log_contract_gives_sigma_squared():
    F, T, DF, sig = 101.0, 0.5, 0.98, 0.2
    otm = lambda K: O.otm_black76(K, F, T, DF, lambda x: np.full(np.shape(x), sig))  # noqa: E731
    assert_close(O.log_contract_variance_quad(otm, F, T, DF), sig * sig, rtol=1e-9)
    p = O.otm_black76(np.array([90.0, 101.0, 110.0]), F, T, DF, lambda x: np.full(3, sig))
    assert_close(p, [O.black76(F, 90.0, T, sig, DF, False), O.black76(F, 101.0, T, sig, DF, True),
                     O.black76(F, 110.0, T, sig, DF, True)], rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# 7. golden index
# --------------------------------------------------------------------------------------------- #
def test_every_contract_row_is_indexed_with_a_label():
    assert tuple(G) == GOLDEN_IDS
    assert sorted(i for ids in O.APPENDIX_A_ROWS.values() for i in ids) == sorted(GOLDEN_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values and isinstance(g.setup, Mapping) and g.where.startswith("§"), gid
        with pytest.raises(TypeError):
            g.values["new"] = 1.0
    assert {gid for gid, _ in O.ROUNDOFF_BOUNDS} <= set(GOLDEN_IDS)
    assert {gid for gid, _ in O.GOLDEN_TOLERANCES} <= set(GOLDEN_IDS)


def test_golden_errata_ids_exist_in_the_register():
    errata = REPO / "specs" / "ERRATA.md"
    if not errata.is_file():                                       # pragma: no cover
        pytest.skip("specs/ERRATA.md is not next to the source tree (installed copy)")
    known = set(re.findall(r"\*\*([A-Z]{2}-\d{2})\*\*", errata.read_text(encoding="utf-8")))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {"HP-31", "GV-30", "DO-20", "HP-03"} <= {e for g in G.values() for e in g.errata}


def _py(x):
    if isinstance(x, Mapping):
        return {k: _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return tuple(_py(v) for v in x)
    if isinstance(x, np.ndarray):
        return tuple(_py(v) for v in x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _leaves(x, path=()):
    if isinstance(x, Mapping):
        for k, v in x.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(x, tuple):
        if not x:
            yield path, ()
        for i, v in enumerate(x):
            yield from _leaves(v, path + (i,))
    else:
        yield path, x


def _rule(gid, path):
    for comp in path:
        if (gid, comp) in O.ROUNDOFF_BOUNDS:
            return "bound", O.ROUNDOFF_BOUNDS[(gid, comp)]
    for comp in path:
        if (gid, comp) in O.GOLDEN_TOLERANCES:
            return "close", O.GOLDEN_TOLERANCES[(gid, comp)]
    return "close", (1e-11, 1e-300)


@pytest.mark.parametrize("gid", GOLDEN_IDS)
def test_golden_constants_recompute_from_the_oracle(gid):
    stored = dict(_leaves(_py(G[gid].values)))
    new = dict(_leaves(_py(_fresh(gid))))
    assert stored.keys() == new.keys(), (gid, set(stored) ^ set(new))
    for path, sv in stored.items():
        nv = new[path]
        if isinstance(sv, (bool, str, int, tuple)) or sv is None:
            assert nv == sv and type(nv) is type(sv), (gid, path, sv, nv)
            continue
        kind, tol = _rule(gid, path)
        if kind == "bound":
            assert 0.0 <= nv <= tol and 0.0 <= sv <= tol, (gid, path, sv, nv)
            continue
        rtol, atol = tol
        assert_close(nv, sv, rtol=rtol, atol=atol, label=f"{gid} {path}")


def test_golden_index_is_not_vacuous():
    n = sum(len(dict(_leaves(_py(g.values)))) for g in G.values())
    assert n >= 80
