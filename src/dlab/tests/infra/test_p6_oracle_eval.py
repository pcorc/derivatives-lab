"""Self-test of the Phase 6 evaluation oracle ``dlab.tests._p6_oracle.evaluation`` (sub-gate G0-eval;
contract §1.4).

The oracle is the source of B5's goldens (losses, Diebold-Mariano, Mincer-Zarnowitz, the bridge and the
VRP) and of B7's backtest-wiring reference (``horse_race_P``), so it is validated here without reference to
any library code it will judge:

1. independence: it imports only numpy / scipy / stdlib and the repository's earlier test oracles (an AST
   scan; it uses ``_p5_oracle`` for BSM and the CBOE strip);
2. two transcriptions agree: the vectorized DM against a pure-Python loop; the matrix HAC against a loop
   HAC (and NW(L = 0) against an explicit HC0); the GLS Mincer-Zarnowitz against the weighted levels
   regression; numpy session counts against a stdlib calendar loop; ``lfilter`` GARCH / EWMA filters
   against loops; the vectorized GARCH simulation against scalar draws and against the G0-garch oracle;
   own Levinson-Durbin against ``scipy.linalg.solve_toeplitz``; iterated AR forecasts against companion
   powers; the RFSV convolution against per-origin dot products; the kernel masses against the second
   incomplete-beta route and per-bucket quadrature;
3. closed forms and limits: QLIKE(x, x) = 0, the zero-proxy rule (GV-24), the NW94 lag rule against exact
   integer arithmetic, the uniform long-run variance at L = n − 1 is 0, σ_BS²·T = TV, the GARCH total
   variance against exact rational arithmetic, the strip bias is O(dK²), Parkinson's 4 ln 2 by Brownian-bridge
   Monte Carlo, the HAR spec-literal regressors on y = 0..29 (31.8 / 19.95), literal and mean regressors
   give identical forecasts (RV-21), the P ratio's perfect-foresight and ȳ limits, point-in-time slicing
   of ``rolling_eval`` and ``horse_race_P``;
4. replays of the readers' scripts (port fidelity): G-ROLL (g06_eval.py), the DM and MZ size designs
   (g06_eval.py, g06b_mz.py; exact rejection counts), Parkinson (g11_misc.py, @slow at 200k paths) and the
   g5_horse_race.py 'point' seed-0 P table (its data generator is re-written in this file from
   ``rvlib.py``);
5. the golden index: every id has a label, its ERRATA ids exist in specs/ERRATA.md, every stored value is
   recomputed from the oracle's functions, and the contract's printed digits agree at their own printed
   precision (documentation only).

Measured runtimes (numpy 2.5.5 / scipy 1.18.1): DM size replays 1.9 s + 2.4 s, MZ size replays 0.3 s +
0.9 s, G-ROLL 0.3 s, the g5 replay 2-3 s, Parkinson 200k 4.7 s (@slow).

Sources: Phase 6 interface contract §1.4, §6.1–§6.3, §8.2, Appendix A, Appendix B; ERRATA GV-15, GV-23,
GV-24, GV-25, GV-26, HP-20, HP-21, VS-14, RV-06, RV-11, RV-16, RV-21.
"""
from __future__ import annotations

import ast
import datetime as dt
import math
import pathlib
import re
import sys
from fractions import Fraction

import numpy as np
import pytest
from scipy import integrate, linalg, stats

from dlab.tests._helpers import assert_close, assert_mc_within, loglog_slope
from dlab.tests._p6_oracle import evaluation as O
from dlab.tests._p6_oracle import garch as OG

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
#: stored full-precision constants compared on the other venv (contract §1.4: at least rel 1e-11)
XV = 1e-11


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests._p3_oracle", "dlab.tests._p4_oracle", "dlab.tests._p5_oracle",
                "dlab.tests.oracles.heston_lewis"}


def _imports(source: str) -> set[str]:
    """Every imported module; ``from X import Y`` contributes ``X.Y`` (so ``from dlab.tests import
    _p5_oracle`` is judged as ``dlab.tests._p5_oracle``); relative imports keep their dots."""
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
        if name in ALLOWED_DLAB or top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_and_relative_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.greeks import bsm\n"
           "from . import garch\nfrom .garch import simulate\nimport dlab.volforecast.evaluation\n"
           "from dlab.tests import _p5_oracle\nfrom dlab.tests import _p6_oracle\n"
           "import dlab.tests._p3_oracle as P3\nimport pandas\n")
    assert _bad_imports(src) == [".", ".garch", "dlab.greeks.bsm", "dlab.tests._p6_oracle",
                                 "dlab.volforecast.evaluation", "pandas"]


def test_oracle_imports_only_numpy_scipy_stdlib_and_earlier_oracles():
    source = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    bad = _bad_imports(source)
    assert not bad, f"_p6_oracle/evaluation.py imports {bad}"
    assert "dlab.tests._p5_oracle" in _imports(source)          # the scan saw the one dlab import


# --------------------------------------------------------------------------------------------- #
# 2. losses (VF8; GV-24)
# --------------------------------------------------------------------------------------------- #
def test_qlike_forms_and_g_qlike():
    g = G["G-QLIKE"]
    p, f1, f2 = (np.array(g.setup[k]) for k in ("proxy", "f1", "f2"))
    v = g.values
    assert_close(np.mean(O.qlike_normalized(p, f1)), v["normalized_mean_f1"], rtol=XV, label="QN f1")
    assert_close(np.mean(O.qlike_normalized(p, f2)), v["normalized_mean_f2"], rtol=XV, label="QN f2")
    assert_close(np.mean(O.qlike_patton(p, f1)), v["patton_mean_f1"], rtol=XV, label="QP f1")
    assert_close(np.mean(O.qlike_patton(p, f2)), v["patton_mean_f2"], rtol=XV, label="QP f2")
    assert_close(np.mean(O.mse(p, f1)), v["mse_mean_f1"], rtol=XV, label="MSE f1")
    assert_close(np.mean(O.mse(p, f2)), v["mse_mean_f2"], rtol=XV, label="MSE f2")
    # the two forms differ by 1 + ln h only: identical loss differentials (GV-24)
    dn = O.qlike_normalized(p, f1) - O.qlike_normalized(p, f2)
    dp = O.qlike_patton(p, f1) - O.qlike_patton(p, f2)
    assert_close(dn, dp, atol=1e-14, label="differentials")
    # direct textbook formulas
    x = p / f1
    assert_close(O.qlike_normalized(p, f1), x - np.log(x) - 1.0, rtol=1e-12, label="x - ln x - 1")
    assert_close(O.qlike_patton(p, f1), p / f1 + np.log(f1), rtol=1e-15, label="h/f + ln f")
    # QLIKE(x, x) = 0 and >= 0 on a wide grid
    assert_close(O.qlike_normalized(p, p), 0.0, atol=1e-300, label="QLIKE(x, x)")
    ratio = np.geomspace(1e-3, 1e3, 401)
    assert np.all(O.qlike_normalized(ratio, 1.0) >= 0.0)


def test_qlike_zero_proxy_rule_and_input_refusals():
    h0, f0 = G["G-QLIKE"].setup["zero_proxy"]
    assert math.isnan(O.qlike_normalized(h0, f0))                        # +inf mathematically (GV-24)
    assert_close(O.qlike_patton(h0, f0), G["G-QLIKE"].values["patton_zero_proxy"], rtol=XV,
                 label="Patton at proxy 0")
    assert_close(O.qlike_patton(h0, f0), math.log(f0), rtol=1e-15, label="= ln f")
    mean, excluded = O.normalized_mean([0.0, 1e-4, 2e-4, 0.0], [1e-4, 1.2e-4, 1.5e-4, 2e-4])
    assert excluded == 2
    assert_close(mean, np.mean(O.qlike_normalized([1e-4, 2e-4], [1.2e-4, 1.5e-4])), rtol=1e-15,
                 label="mean over proxy > 0")
    assert isinstance(O.qlike_patton(1e-4, 2e-4), float)                 # R1: floats for scalars
    assert np.shape(O.qlike_patton([1e-4], [2e-4])) == (1,)
    for bad_f in (0.0, -1e-4, np.inf, np.nan):
        with pytest.raises(ValueError, match="forecast"):
            O.qlike_patton(1e-4, bad_f)
    with pytest.raises(ValueError, match="proxy"):
        O.qlike_normalized(-1e-4, 1e-4)
    with pytest.raises(ValueError, match="form"):
        O.qlike(1e-4, 1e-4, form="other")


# --------------------------------------------------------------------------------------------- #
# 3. lag rule, long-run variance, Diebold-Mariano (VF9; GV-25)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [1, 10, 12, 99, 100, 101, 200, 999, 1000, 2000, 3000, 10000, 123456])
def test_nw_lags_against_exact_integer_arithmetic(n):
    """⌊4 (n/100)^{2/9}⌋ = the largest L with L⁹·100² ≤ 4⁹·n² (exact integers)."""
    L = O.nw_lags(n)
    assert L**9 * 100**2 <= 4**9 * n**2 < (L + 1) ** 9 * 100**2


def test_long_run_variance_identities():
    rng = np.random.default_rng(20261125)
    x = rng.standard_normal(40) + np.linspace(0.0, 1.0, 40)
    z = x - x.mean()
    g0 = float(z @ z) / x.size
    assert_close(O.long_run_variance(x, 0, kernel="uniform"), g0, rtol=1e-15, label="L 0 uniform")
    assert_close(O.long_run_variance(x, 0, kernel="bartlett"), g0, rtol=1e-15, label="L 0 Bartlett")
    # all autocovariances of a demeaned series sum to (sum z)^2 / n = 0
    assert_close(O.long_run_variance(x, x.size - 1, kernel="uniform"), 0.0, atol=1e-12, label="sum gamma")
    # the Bartlett estimate is a Fejer-weighted periodogram average: never negative
    for L in range(0, 39):
        assert O.long_run_variance(x, L, kernel="bartlett") >= 0.0


def test_dm_matches_pure_python_loop():
    t = np.arange(1, 13, dtype=float)
    l1, l2 = 1.0 + 0.3 * np.sin(1.7 * t) + 0.05 * t, 1.0 + 0.25 * np.cos(1.1 * t)
    rng = np.random.default_rng(7)
    a, b = rng.standard_normal(80).cumsum() * 0.1, rng.standard_normal(80)
    for (x1, x2) in ((l1, l2), (a, b)):
        for h in (1, 2, 3, 5):
            for kernel in ("uniform", "bartlett"):
                res = O.diebold_mariano(x1, x2, h=h, kernel=kernel, hln=False, dist="normal",
                                        fallback=False)
                lrv, stat = O.dm_loop(list(x1), list(x2), h=h, kernel=kernel)
                assert_close(res["lrv"], lrv, rtol=1e-12, label=f"lrv h {h} {kernel}")
                if lrv > 0:
                    assert_close(res["stat"], stat, rtol=1e-12, label=f"DM h {h} {kernel}")


def test_g_dm_hand_values_hln_and_pvalues():
    g = G["G-DM"].values
    t = np.arange(1, 13, dtype=float)
    l1, l2 = 1.0 + 0.3 * np.sin(1.7 * t) + 0.05 * t, 1.0 + 0.25 * np.cos(1.1 * t)
    n = 12
    for h in (1, 2, 3):
        for kernel in ("uniform", "bartlett"):
            r = O.diebold_mariano(l1, l2, h=h, kernel=kernel)
            rn = O.diebold_mariano(l1, l2, h=h, kernel=kernel, hln=False, dist="normal")
            e = g[(h, kernel)]
            for key in ("lrv", "stat", "stat_hln"):
                assert_close(r[key], e[key], rtol=XV, label=f"{key} h {h} {kernel}")
            assert_close(r["pvalue"], e["p_t"], rtol=1e-10, label=f"p_t h {h} {kernel}")
            assert_close(rn["pvalue"], e["p_normal"], rtol=1e-10, label=f"p_N h {h} {kernel}")
            assert r["lags"] == h - 1 and r["fallback"] is False
            # the HLN factor and the p-values from scipy directly
            fac = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
            assert_close(r["stat_hln"], r["stat"] * fac, rtol=1e-15, label="HLN factor")
            assert_close(r["pvalue"], 2.0 * stats.t.sf(abs(r["stat_hln"]), n - 1), rtol=1e-12,
                         label="t_{n-1}")
            assert_close(rn["pvalue"], 2.0 * stats.norm.sf(abs(rn["stat"])), rtol=1e-12, label="N(0,1)")


def test_dm_uniform_nonpositive_variance_takes_the_flagged_bartlett_fallback():
    g = G["G-DM"].values["fallback"]
    d = O.dm_fallback_series(12)
    assert_close(O.long_run_variance(d, 1, kernel="uniform"), g["uniform_lrv"], rtol=XV, label="uniform")
    assert O.long_run_variance(d, 1, kernel="uniform") < 0.0
    # exact: demeaned d alternates +-1, gamma_0 = 1, gamma_1 = -11/12, gamma_2 = 10/12
    assert_close(g["uniform_lrv"], 1.0 - 2.0 * 11.0 / 12.0, rtol=1e-14, label="exact uniform")
    r = O.diebold_mariano(d, np.zeros(12), h=2)
    assert r["fallback"] is True and r["kernel"] == "bartlett"
    assert r["lags"] == max(2 - 1, O.nw_lags(12)) == 2
    exact = 1.0 + 2.0 * ((2.0 / 3.0) * (-11.0 / 12.0) + (1.0 / 3.0) * (10.0 / 12.0))
    assert_close(r["lrv"], exact, rtol=1e-14, label="Bartlett L 2 exact")
    for key, gk in (("lrv", "lrv"), ("stat", "stat"), ("stat_hln", "stat_hln"), ("pvalue", "p_t")):
        assert_close(r[key], g[gk], rtol=XV, label=f"fallback {key}")
    off = O.diebold_mariano(d, np.zeros(12), h=2, fallback=False)
    assert math.isnan(off["stat"]) and off["fallback"] is False


# --------------------------------------------------------------------------------------------- #
# 4. HAC and Mincer-Zarnowitz (VF10; GV-26)
# --------------------------------------------------------------------------------------------- #
def _mz_data():
    s = G["G-MZ"].setup
    return np.array(s["proxy"]), np.array(s["forecast"])


def test_hac_matrix_form_matches_loop_form_and_nw0_is_hc0():
    px, fc = _mz_data()
    rng = np.random.default_rng(11)
    Xr = np.column_stack([np.ones(60), rng.standard_normal(60), rng.random(60)])
    yr = Xr @ np.array([0.5, -1.0, 2.0]) + rng.standard_normal(60) * (1.0 + Xr[:, 2])
    designs = [(px, np.column_stack([np.ones(10), fc])), (px / fc, np.column_stack([1.0 / fc, np.ones(10)])),
               (yr, Xr)]
    for y, X in designs:
        for L in (0, 1, 2, 3):
            b, V, _ = O.ols_hac(y, X, L)
            bl, Vl = O.ols_hac_loop(y, X, L)
            assert_close(b, bl, rtol=1e-12, atol=1e-300, label=f"beta L {L}")
            assert_close(V, Vl, rtol=1e-12, atol=1e-30, label=f"V L {L}")
        b, V, u = O.ols_hac(y, X, 0)
        A = np.linalg.inv(X.T @ X)
        hc0 = A @ (X.T * u**2) @ X @ A
        assert_close(V, hc0, rtol=1e-12, atol=1e-30, label="NW(0) = HC0")


def test_g_mz_values_and_default_lags():
    px, fc = _mz_data()
    g = G["G-MZ"].values
    for form in ("ols", "gls"):
        for L in (0, 2):
            m = O.mincer_zarnowitz(px, fc, form=form, lags=L)
            e = g[(form, L)]
            for key in ("a", "b", "wald"):
                assert_close(m[key], e[key], rtol=XV, label=f"{form} L {L} {key}")
            assert_close(m["se"], e["se"], rtol=XV, label=f"{form} L {L} se")
            assert_close(m["pvalue"], e["pvalue"], rtol=1e-10, label=f"{form} L {L} p")
            assert_close(m["pvalue"], stats.chi2.sf(m["wald"], 2), rtol=1e-12, label="chi2_2")
            d = np.array([m["a"], m["b"] - 1.0])
            assert_close(m["wald"], d @ np.linalg.inv(m["cov"]) @ d, rtol=1e-10, label="Wald quadratic")
    assert O.mincer_zarnowitz(px, fc)["lags"] == g["default_lags"] == max(O.nw_lags(10), 0)
    assert O.mincer_zarnowitz(px, fc, h=5)["lags"] == 4                 # overlap raises L to h - 1
    assert O.mincer_zarnowitz(px, fc)["form"] == "gls"                  # the inferential default


def test_mz_gls_is_the_weighted_levels_regression():
    """h/f = a (1/f) + b is WLS of h = a + b f with weights 1/f² (normal equations, independent)."""
    px, fc = _mz_data()
    w = 1.0 / fc**2
    X = np.column_stack([np.ones(10), fc])
    beta = np.linalg.solve((X.T * w) @ X, (X.T * w) @ px)
    m = O.mincer_zarnowitz(px, fc, form="gls", lags=0)
    assert_close([m["a"], m["b"]], beta, rtol=1e-10, label="GLS = WLS")


# --------------------------------------------------------------------------------------------- #
# 5. sessions, bridge, VRP, strip (VF11–VF13; GV-15, GV-23, HP-21, VS-14, HP-20)
# --------------------------------------------------------------------------------------------- #
def test_session_counts_numpy_against_a_stdlib_calendar_loop():
    for asof, expiry, hol in O.BRIDGE_CASES.values():
        assert O.sessions_between(asof, expiry, hol) == O.sessions_between_loop(asof, expiry, hol)
    rng = np.random.default_rng(3)
    base = dt.date(2026, 1, 1)
    for _ in range(40):
        a = base + dt.timedelta(days=int(rng.integers(0, 700)))
        b = a + dt.timedelta(days=int(rng.integers(0, 120)))
        hol = [str(a + dt.timedelta(days=int(k))) for k in rng.integers(0, 120, 3)]
        assert O.sessions_between(str(a), str(b), hol) == O.sessions_between_loop(str(a), str(b), hol)
    expected_n = {"n22": 22, "n21_thanksgiving": 21, "fri_mon": 1, "wed_fri_thanksgiving": 1,
                  "thu_fri": 1, "one_year": 251}
    for key, n in expected_n.items():
        assert O.sessions_between(*O.BRIDGE_CASES[key][:2], O.BRIDGE_CASES[key][2]) == n
    with pytest.raises(ValueError):
        O.sessions_between("2026-11-24", "2026-11-23")


def test_bridge_cases_gv15_gv23():
    g = G["G-BRIDGE"].values
    v = 0.18**2 / 252
    for key in O.BRIDGE_CASES:
        c = O.bridge_case(key)
        for k in ("n", "T", "sigma_bs", "ratio_A_T_over_n", "call_matched", "call_spec"):
            assert_close(c[k], g[key][k], rtol=XV, label=f"{key} {k}")
        assert_close(c["sigma_bs"] ** 2 * c["T"], c["TV"], rtol=1e-15, label=f"{key} sigma^2 T = TV")
        assert_close(c["TV"], c["n"] * v, rtol=1e-15, label=f"{key} TV = n v")
        assert_close(c["sigma_spec"], 0.18, rtol=1e-15, label=f"{key} spec sigma flat")
        assert_close(c["ratio_A_T_over_n"], 252 * c["T"] / c["n"], rtol=1e-15, label="ratio")
        assert_close(c["call_matched"], O.P5.bs(100.0, 100.0, c["T"], 0.04, c["sigma_bs"], 0.01), rtol=1e-15,
                     label="bridge price = BS(sigma_BS)")
    # the per-session path and sqrt(A v) are flat in n, sigma_BS is not (GV-23)
    sig = [O.bridge_case(k)["sigma_bs"] for k in O.BRIDGE_CASES]
    assert max(sig) - min(sig) > 0.09
    assert_close(g["long_run_sqrt_A_vbar"], math.sqrt(252 * 1e-6 / (1.0 - 0.08 - 0.90)), rtol=1e-15,
                 label="sqrt(A vbar)")
    assert_close(g["one_year_session_vol"] / g["long_run_sqrt_A_vbar"] - 1.0,
                 math.sqrt(251 / (252 * 1.0)) - 1.0, rtol=1e-12, label="GV-23 long-run gap")


def test_garch_total_variance_closed_form_path_and_exact_rationals():
    g = G["G-BRIDGE"].values
    om, a, b = Fraction(1, 10**6), Fraction(8, 100), Fraction(90, 100)
    P = a + b
    vb = om / (1 - P)
    vbar = 1e-6 / (1.0 - 0.08 - 0.90)
    for n, T in ((21, 30 / 365), (63, 91 / 365), (252, 1.0)):
        exact = float(n * vb + vb * (1 - P**n) / (1 - P))                 # sigma2_next = 2 vbar
        TV = O.garch11_total_variance(n, 1e-6, 0.08, 0.90, 2.0 * vbar)
        assert_close(TV, exact, rtol=1e-13, label=f"TV({n}) vs exact rationals")
        assert_close(np.sum(O.garch11_path(n, 1e-6, 0.08, 0.90, 2.0 * vbar)), TV, rtol=1e-13,
                     label=f"path sum {n}")
        assert_close(TV, g[("garch", n)]["TV"], rtol=XV, label=f"golden TV {n}")
        assert_close(O.bridge_sigma(TV, T), g[("garch", n)]["sigma_bs"], rtol=XV, label=f"sigma {n}")
    assert_close(O.garch11_path(3, 1e-6, 0.08, 0.90, 2.0 * vbar),
                 [2.0 * vbar, vbar + 0.98 * vbar, vbar + 0.98**2 * vbar], rtol=1e-14, label="path")


def test_vrp_arithmetic_hp21():
    g = G["G-VRP"].values
    for key in ("n21_thanksgiving", "n22", "fri_mon"):
        c = O.bridge_case(key)
        r = O.vrp(0.04, c["TV"], c["T"], n=c["n"])
        for k, val in g[key].items():
            assert_close(r[k], val, rtol=XV, label=f"{key} {k}")
        assert_close(r["vrp_total"], r["vrp"] * c["T"], rtol=1e-13, label="vrp_total = vrp tau")
        assert_close(r["vrp_vol_points"], 100.0 * (0.2 - math.sqrt(c["TV"] / c["T"])), rtol=1e-13,
                     label="vol points")
        assert_close(r["vrp_spec_mixed"], 0.04 - 0.18**2, rtol=1e-13, label="spec mixed basis")
    # with n / T = A the matched and mixed bases coincide
    r = O.vrp(0.04, 21 * 1e-4, 21 / 252, n=21)
    assert_close(r["mixed_basis_error"], 0.0, atol=1e-12, label="no mismatch at n/T = A")


def test_strip_golden_and_second_order_discretization():
    g = G["G-STRIP"].values
    S, r, q, sig, T = 100.0, 0.04, 0.01, 0.2, 30 / 365
    dks = (1.0, 0.5, 0.25)
    vals = [O.mfiv_flat_bs(S, r, q, sig, T, np.arange(50.0, 200.0 + 1e-9, dk)) for dk in dks]
    for dk, v in zip(dks, vals):
        assert_close(v, g[dk], rtol=XV, label=f"strip dK {dk}")
    slope = loglog_slope(dks, np.array(vals) - sig**2)
    assert abs(slope - 2.0) < 0.05, slope                                 # O(dK^2) (VS-14 / HP-20)
    # mfiv_strip is the same strip on explicit prices
    K = np.arange(50.0, 200.0 + 1e-9, 0.5)
    F, DF = S * math.exp((r - q) * T), math.exp(-r * T)
    C, P = O.P5.bs(S, K, T, r, sig, q, "call"), O.P5.bs(S, K, T, r, sig, q, "put")
    assert_close(O.mfiv_strip(K, C, P, F, T, DF=DF), vals[1], rtol=1e-14, label="mfiv_strip")


# --------------------------------------------------------------------------------------------- #
# 6. Parkinson (G-PARK)
# --------------------------------------------------------------------------------------------- #
def test_parkinson_formula_and_shapes():
    H, L = np.array([101.0, 105.0, 100.5]), np.array([99.0, 97.0, 100.0])
    assert_close(O.parkinson_variance(H, L), np.log(H / L) ** 2 / (4.0 * math.log(2.0)), rtol=1e-15,
                 label="(ln H/L)^2 / (4 ln 2)")
    assert isinstance(O.parkinson_variance(101.0, 99.0), float)
    assert_close(O.FOUR_LN2, 4.0 * math.log(2.0), rtol=1e-15, label="4 ln 2")


def test_brownian_extremes_monte_carlo_nonslow():
    """20k paths of the reader's design: E[range²] within a Bonferroni band of 4 ln 2 (2 cells);
    the 200-point grid range is biased low (the reader measured −8.94%)."""
    M = G["G-PARK"].setup["nonslow_paths"]
    ext = O.brownian_extremes(M, 200, rng=np.random.default_rng([2026, 11]))
    rng2 = (ext["log_high"] - ext["log_low"]) ** 2
    park = O.parkinson_variance(np.exp(ext["log_high"]), np.exp(ext["log_low"]))
    assert_mc_within([rng2.mean(), park.mean()], [rng2.std(ddof=1) / math.sqrt(M), park.std(ddof=1) / math.sqrt(M)],
                     [O.FOUR_LN2, 1.0], n_tests=2, label="4 ln 2 and Parkinson = sigma^2 T")
    assert np.all(ext["log_high"] >= np.maximum(ext["log_high_grid"], ext["log_close"]))
    assert np.all(ext["log_low"] <= np.minimum(ext["log_low_grid"], ext["log_close"]))
    bias = np.mean((ext["log_high_grid"] - ext["log_low_grid"]) ** 2) / O.FOUR_LN2 - 1.0
    assert -0.13 < bias < -0.05, bias


@pytest.mark.slow
def test_brownian_extremes_reader_replay_200k():
    """Replay of g11_misc.py (200k paths x 200 steps, rng [2026, 11]); 4.7 s."""
    g = G["G-PARK"].values
    ext = O.brownian_extremes(200_000, 200, rng=np.random.default_rng([2026, 11]))
    r2 = (ext["log_high"] - ext["log_low"]) ** 2
    r2d = (ext["log_high_grid"] - ext["log_low_grid"]) ** 2
    assert_close(r2.mean(), g["mean_range2"], rtol=1e-10, label="mean")
    assert_close(r2.std() / math.sqrt(r2.size), g["se_range2"], rtol=1e-8, label="se")
    assert_close(r2d.mean() / O.FOUR_LN2 - 1.0, g["discrete_bias"], rtol=1e-8, label="grid bias")


# --------------------------------------------------------------------------------------------- #
# 7. GARCH(1,1) simulation, filters, rolling evaluation (G-ROLL)
# --------------------------------------------------------------------------------------------- #
def test_simulation_vectorized_equals_scalar_draws_and_the_garch_oracle():
    rng_v, rng_s, rng_g = (np.random.default_rng([2026, 7, 1]) for _ in range(3))
    E, S2 = O.simulate_garch11(1e-6, 0.08, 0.90, 300, rng_v, burn=50, n_paths=3)
    for i in range(3):
        e, s2 = O.simulate_garch11(1e-6, 0.08, 0.90, 300, rng_s, burn=50)
        eg, s2g = OG.simulate(1e-6, (0.08,), (), (0.90,), 300, rng=rng_g, burn=50)
        assert_close(E[i], e, rtol=1e-15, atol=1e-300, label=f"path {i} eps")
        assert_close(S2[i], s2, rtol=1e-15, label=f"path {i} sigma2")
        assert_close(e, eg, rtol=1e-15, atol=1e-300, label=f"vs G0-garch oracle {i}")
        assert_close(s2, s2g, rtol=1e-15, label=f"vs G0-garch oracle sigma2 {i}")


def test_filters_lfilter_against_loops_and_the_backcast_rule():
    e, _ = O.simulate_garch11(1e-6, 0.08, 0.90, 1200, np.random.default_rng(5))
    assert_close(O.garch11_filter(e, 1e-6, 0.08, 0.90), O.garch11_filter_loop(e, 1e-6, 0.08, 0.90),
                 rtol=1e-13, label="GARCH lfilter vs loop")
    assert_close(O.ewma_filter(e, 0.94), O.ewma_filter_loop(e, 0.94), rtol=1e-13, label="EWMA")
    w = 0.94 ** np.arange(75)
    assert_close(O.backcast(e), np.sum(e[:75] ** 2 * w) / w.sum(), rtol=1e-14, label="backcast tau 75")
    assert_close(O.backcast(e[:10]), np.sum(e[:10] ** 2 * w[:10]) / w[:10].sum(), rtol=1e-14,
                 label="backcast tau = n")
    s2 = O.garch11_filter(e, 1e-6, 0.08, 0.90)
    bc = O.backcast(e)
    assert_close(s2[0], 1e-6 + (0.08 + 0.90) * bc, rtol=1e-15, label="sigma2_1 = omega + (a + b) bc")
    assert_close(O.ewma_filter(e)[0], bc, rtol=1e-15, label="EWMA sigma2_1 = bc")


def _manual_forecasts(r, t, W, H, om=1e-6, al=0.08, be=0.90, lam=0.94):
    """Per-origin forecasts from the loop filters and an explicit recursion (independent of the closed
    form and of lfilter)."""
    win = r[t - W + 1: t + 1]
    sg = O.garch11_filter_loop(win, om, al, be)
    s1 = om + al * win[-1] ** 2 + be * sg[-1]
    path, cur = [], s1
    for _ in range(H):
        path.append(cur)
        cur = om + (al + be) * cur                                         # E eps^2 = E sigma^2
    se = O.ewma_filter_loop(win, lam)
    return sum(path), H * (lam * se[-1] + (1.0 - lam) * win[-1] ** 2)


def test_rolling_eval_against_per_origin_recomputation():
    r, _ = O.simulate_garch11(1e-6, 0.08, 0.90, 1100, np.random.default_rng([2026, 9]))
    W = 1000
    res = O.rolling_eval(r, horizons=(1, 5), window=W)
    for H in (1, 5):
        o = res["origins"][H]
        assert o[0] == W - 1 and o[-1] == r.size - 1 - 5 and np.all(np.diff(o) == 1)   # shared
        for i in (0, 37, o.size - 1):
            t = int(o[i])
            g, e = _manual_forecasts(r, t, W, H)
            assert_close(res["forecast_tv"]["garch"][H][i], g, rtol=1e-12, label=f"garch t {t} H {H}")
            assert_close(res["forecast_tv"]["ewma"][H][i], e, rtol=1e-12, label=f"ewma t {t} H {H}")
            tgt = sum(float(x) ** 2 for x in r[t + 1: t + 1 + H])
            assert_close(res["target_tv"][H][i], tgt, rtol=1e-13, label="target")
            assert_close(res["loss"]["garch"][H]["patton"][i], tgt / g + math.log(g), rtol=1e-12,
                         label="Patton loss")
        d = O.diebold_mariano(res["loss"]["garch"][H]["patton"], res["loss"]["ewma"][H]["patton"], h=H)
        assert_close(res["dm"][H]["stat_hln"], d["stat_hln"], rtol=1e-15, label="dm wiring")
    per = O.rolling_eval(r, horizons=(1, 5), window=W, origins="per_horizon")
    assert per["origins"][1][-1] == r.size - 2 and per["origins"][5][-1] == r.size - 6
    assert_close(per["forecast_tv"]["garch"][1][: res["origins"][1].size], res["forecast_tv"]["garch"][1],
                 rtol=1e-15, label="per-horizon prefix = shared")


def test_rolling_eval_is_point_in_time():
    r, _ = O.simulate_garch11(1e-6, 0.08, 0.90, 1100, np.random.default_rng([2026, 10]))
    t0 = 1040
    r2 = r.copy()
    r2[t0 + 1:] = np.random.default_rng(99).standard_normal(r.size - t0 - 1) * 0.02
    a, b = (O.rolling_eval(x, horizons=(1, 5), window=1000) for x in (r, r2))
    for H in (1, 5):
        keep = a["origins"][H] <= t0
        for m in ("garch", "ewma"):
            assert_close(b["forecast_tv"][m][H][keep], a["forecast_tv"][m][H][keep], atol=1e-15, rtol=0,
                         label=f"{m} H {H} forecasts")
        tk = a["origins"][H] + H <= t0
        assert_close(b["target_tv"][H][tk], a["target_tv"][H][tk], atol=1e-15, label="targets")
    ext = O.rolling_eval(np.concatenate([r, r[:30]]), horizons=(1,), window=1000)   # append
    n0 = a["origins"][1].size
    assert_close(ext["loss"]["garch"][1]["patton"][:n0], a["loss"]["garch"][1]["patton"], atol=1e-15,
                 label="append leaves earlier origins unchanged")


def test_g_roll_reader_replay():
    """Replay of g06_eval.py's rolling-origin sanity (n 3000, W 1000, true GARCH vs EWMA)."""
    g = G["G-ROLL"].values
    r, _ = O.simulate_garch11(1e-6, 0.08, 0.90, 3000, np.random.default_rng([2026, 63]))
    for org in ("per_horizon", "shared"):
        res = O.rolling_eval(r, horizons=(1, 5), window=1000, origins=org)
        for H in (1, 5):
            e = g[(org, H)]
            lg, le = res["loss"]["garch"][H]["patton"], res["loss"]["ewma"][H]["patton"]
            assert res["origins"][H].size == e["n_origins"]
            assert_close(lg.mean(), e["mean_patton_garch"], rtol=XV, label=f"{org} {H} garch")
            assert_close(le.mean(), e["mean_patton_ewma"], rtol=XV, label=f"{org} {H} ewma")
            assert_close(res["dm"][H]["stat_hln"], e["dm_uniform_hln"], rtol=1e-10, label="DM uniform")
            assert res["dm"][H]["stat_hln"] < 0.0 and res["dm"][H]["pvalue"] < 0.05   # sign asserted
            if H > 1:
                db = O.diebold_mariano(lg, le, h=H, kernel="bartlett")
                assert_close(db["stat_hln"], e["dm_bartlett_hln"], rtol=1e-10, label="DM Bartlett")
                assert db["stat_hln"] < 0.0 and db["pvalue"] < 0.05


# --------------------------------------------------------------------------------------------- #
# 8. Monte Carlo size designs (exact replays of the readers' seeded designs; GV-25, GV-26)
# --------------------------------------------------------------------------------------------- #
def test_ma_differential_is_the_readers_moving_sum():
    a, b = np.random.default_rng(4), np.random.default_rng(4)
    d = O.ma_differential(a, 50)
    e = b.standard_normal(54)
    assert_close(d, [sum(e[i: i + 5]) / math.sqrt(5.0) for i in range(50)], rtol=1e-13, atol=1e-15,
                 label="MA(4) moving sum")


def test_dm_monte_carlo_statistic_is_the_diebold_mariano_statistic():
    rng = np.random.default_rng(24)
    for _ in range(25):
        d = O.ma_differential(rng, 200)
        for kernel, h, hln, lags in (("uniform", 5, True, None), ("bartlett", 5, True, 8),
                                     ("uniform", 1, False, None), ("uniform", 5, False, None)):
            full = O.diebold_mariano(d, np.zeros(200), h=h, kernel=kernel, hln=hln,
                                     dist="t" if hln else "normal", lags=lags, fallback=False)
            fast = O.dm_stat_reported(d, h=h, kernel=kernel, hln=hln, lags=lags)
            assert_close(fast, full["stat_hln"] if hln else full["stat"], rtol=1e-15, label="lean path")
    assert math.isnan(O.dm_stat_reported(O.dm_fallback_series(12), h=2, kernel="uniform", hln=True))


def test_dm_size_replay_g06():
    g = G["G-DMSIZE"].values["g06"]
    cases = [("uniform", 1, True, None), ("uniform", 5, True, None), ("bartlett", 5, True, None),
             ("uniform", 5, False, None)]
    got = O.dm_size_mc(cases, R=4000, n=200, rng=np.random.default_rng([2026, 61]), draw_iid=True)
    for c in cases:
        assert_close(got[c], g[c[:3]], atol=0.5 / 4000, label=f"g06 {c}")      # exact counts
    assert got[("bartlett", 5, True, None)] > 0.09 > 0.06 > got[("uniform", 5, True, None)]


def test_dm_size_replay_g06b():
    g = G["G-DMSIZE"].values["g06b_bartlett_hln_h5"]
    rng = np.random.default_rng([2026, 65])
    for L in (4, 8, 12):
        got = O.dm_size_mc([("bartlett", 5, True, L)], R=4000, n=200, rng=rng, draw_iid=False)
        assert_close(got[("bartlett", 5, True, L)], g[L], atol=0.5 / 4000, label=f"g06b L {L}")


@pytest.mark.parametrize("n", [2000, 10000])
def test_mz_size_replay_g06b(n):
    g = G["G-MZSIZE"].values[n]
    got = O.mz_size_mc(n, R=400, rng=np.random.default_rng([2026, 64, n]))
    assert got["lags"] == g["lags"] == O.nw_lags(n)
    for k in ("size_ols", "size_gls"):
        assert_close(got[k], g[k], atol=0.5 / 400, label=f"n {n} {k}")         # exact counts
    for k in ("mean_b_ols", "mean_b_gls", "median_b_ols"):
        assert_close(got[k], g[k], rtol=1e-9, label=f"n {n} {k}")
    assert got["size_ols"] > got["size_gls"]                                 # GV-26 direction


# --------------------------------------------------------------------------------------------- #
# 9. horse race (contract §1.4 Revision 2, §8.2)
# --------------------------------------------------------------------------------------------- #
def test_levinson_durbin_matches_solve_toeplitz():
    rng = np.random.default_rng(21)
    for p in range(1, 11):
        w = np.cumsum(rng.standard_normal(500)) * 0.05 + rng.standard_normal(500)
        yw = O.yule_walker(w, p)
        z = w - w.mean()
        r = np.array([z[: 500 - j] @ z[j:] for j in range(p + 1)]) / 500
        assert_close(yw["r"], r, rtol=1e-13, label="biased autocovariances")
        assert_close(yw["phi"], linalg.solve_toeplitz(r[:p], r[1: p + 1]), rtol=1e-11, atol=1e-14,
                     label=f"YW p {p}")
        assert_close(yw["sigma2"], r[0] - yw["phi"] @ r[1:], rtol=1e-11, label="prediction error")
        assert np.all(np.abs(yw["reflection"]) < 1.0)


def test_iterated_ar_path_matches_companion_powers():
    rng = np.random.default_rng(22)
    phi = np.array([0.5, 0.2, -0.1, 0.05, 0.1])
    z = rng.standard_normal(30)
    C = np.zeros((5, 5))
    C[0] = phi
    C[1:, :-1] = np.eye(4)
    state = z[-5:][::-1].copy()
    expect = []
    for _ in range(20):
        state = C @ state
        expect.append(state[0])
    assert_close(O.ar_iterated_path(z, phi, 20), expect, rtol=1e-12, atol=1e-15, label="companion")


def test_har_spec_literal_regressors_on_0_to_29():
    """RF8 / G28: at t = 29 on y = 0..29 the paper regressors are 31.8 / 19.95, Corsi 27.0 / 18.5, the
    6- / 21-term means 26.5 / 19.0 (exact rationals)."""
    y = np.arange(30, dtype=float)
    for conv, (a, b) in (("paper", (31.8, 19.95)), ("corsi", (27.0, 18.5)), ("paper_means", (26.5, 19.0))):
        row = O.har_regressors(y, conv)[29]
        assert_close(row, [1.0, 29.0, a, b], rtol=1e-15, label=conv)
    F = O.har_regressors(y, "paper")
    assert np.all(np.isnan(F[:20, 3])) and np.all(np.isfinite(F[20:, 3]))
    assert np.all(np.isnan(F[:5, 2])) and np.all(np.isfinite(F[5:, 2]))


def test_har_literal_and_mean_regressors_give_identical_forecasts():
    """ERRATA RV-21: the divisors rescale coefficients only."""
    y = O.horse_race_fixture(700)
    a = O.horse_race_P(y, horizons=(1, 5, 20), window=500, models=("har", "har-paper_means"))
    for h in (1, 5, 20):
        assert_close(a["forecasts"][("har", h)], a["forecasts"][("har-paper_means", h)], rtol=1e-12,
                     label=f"RV-21 h {h}")


@pytest.mark.parametrize("H", [0.10, 0.14, 0.30])
def test_kernel_masses_two_betainc_routes_and_quadrature(H):
    c = math.pi / math.cos(H * math.pi)            # ∫_0^∞ du / ((u + 1) u^{H + 1/2}) (MC1)
    dens = lambda u: 1.0 / ((u + 1.0) * u ** (H + 0.5)) / c                     # noqa: E731
    for delta in (1, 5, 20):
        w = O.kernel_weights(H, delta, 1000)
        assert np.all(w > 0.0) and np.all(np.diff(w) < 0.0)
        assert_close(np.sum(w), O.kernel_retained_mass(H, delta, 1000), rtol=1e-12, label="telescoping")
        for k in range(6):
            a, b = k / delta, (k + 1) / delta
            if k:
                q = integrate.quad(dens, a, b, epsabs=0.0, epsrel=1e-13, limit=200)[0]
            else:                                   # u^{-(H + 1/2)} carried by the algebraic weight
                q = integrate.quad(lambda u: 1.0 / ((u + 1.0) * c), 0.0, b, weight="alg",
                                   wvar=(-(H + 0.5), 0.0), epsabs=0.0, epsrel=1e-13)[0]
            assert_close(w[k], q, rtol=1e-10, label=f"bucket {k} delta {delta}")
    assert_close(O.kernel_retained_mass(1e-12, 1, 1), 0.5, rtol=1e-9, label="H -> 0: W(1) = 1/2")


def test_rfsv_convolution_matches_per_origin_dot_products():
    y = O.horse_race_fixture(1200)
    for delta in (1, 5, 20):
        a = O.rfsv_log_forecasts(y, 0.14, delta, method="convolve")
        b = O.rfsv_log_forecasts(y, 0.14, delta, method="dot")
        assert_close(a, b, rtol=1e-12, label=f"delta {delta}")     # covers K_t < K and K_t = K
    const = np.full(1100, math.log(1e-4))
    assert_close(O.rfsv_log_forecasts(const, 0.14, 5), const, rtol=1e-14, label="constant fixed point")


def test_p_ratio_limits():
    rng = np.random.default_rng(23)
    y = rng.standard_normal(800)
    o = np.arange(499, 780)
    assert_close(O.p_ratio(y, y[o + 5], o, 5), 0.0, atol=1e-300, label="perfect foresight")
    assert_close(O.p_ratio(y, np.full(o.size, y.mean()), o, 5), 1.0, rtol=1e-14, label="ybar")
    ex = (np.cumsum(y) / np.arange(1, 801))[o]
    assert_close(O.p_ratio(y, ex, o, 5, ybar="expanding"), 1.0, rtol=1e-14, label="expanding ybar")


def test_horse_race_direct_regressions_use_only_the_window():
    """HAR and AR-OLS at origin t are rebuilt from y[t − W + 1 .. t] alone (window-local features)."""
    y = O.horse_race_fixture(700)
    W = 500
    hr = O.horse_race_P(y, horizons=(1, 5), window=W, models=("har", "ar5-ols", "ar10"))
    for i in (0, 50, hr["origins"][5].size - 1):
        t = int(hr["origins"][5][i])
        win = y[t - W + 1: t + 1]
        for model, F, need in (("har", O.har_regressors(win, "paper"), 20), ("ar5-ols", O.ar_design(win, 5), 4)):
            for h in (1, 5):
                rows = np.arange(need, W - h)
                b = np.linalg.lstsq(F[rows], win[rows + h], rcond=None)[0]
                assert_close(hr["forecasts"][(model, h)][i], F[-1] @ b, rtol=1e-12, label=f"{model} t {t}")
        yw = O.yule_walker(win, 10)
        path = yw["mu"] + O.ar_iterated_path(win - yw["mu"], yw["phi"], 5)
        assert_close(hr["forecasts"][("ar10", 5)][i], path[4], rtol=1e-13, label="ar10 YW")


def test_horse_race_is_point_in_time_and_origin_rules():
    y = O.horse_race_fixture(700)
    t0 = 600
    y2 = y.copy()
    y2[t0 + 1:] += 3.0
    models = ("rfsv", "ar5", "ar5-ols", "har")
    a, b = (O.horse_race_P(x, horizons=(1, 5, 20), window=500, H=0.14, models=models) for x in (y, y2))
    for m in models:
        for h in (1, 5, 20):
            keep = a["origins"][h] <= t0
            assert_close(b["forecasts"][(m, h)][keep], a["forecasts"][(m, h)][keep], atol=1e-15, rtol=0,
                         label=f"{m} h {h}")
    per = O.horse_race_P(y, horizons=(1, 5, 20), window=500, H=0.14, models=("rfsv",), origins="per_horizon")
    for h in (1, 5, 20):
        assert per["n_origins"][("rfsv", h)] == 700 - 500 - h + 1
        assert a["n_origins"][("rfsv", h)] == 700 - 500 - 20 + 1
        assert_close(a["targets"][h], y[a["origins"][h] + h], rtol=1e-15, label="targets")
    with pytest.raises(ValueError, match="H"):
        O.horse_race_P(y, models=("rfsv",))


def test_horse_race_fixture_golden():
    g = G["HORSE-RACE"].values
    y = O.horse_race_fixture(700)
    for org in ("shared", "per_horizon"):
        hr = O.horse_race_P(y, horizons=(1, 5, 20), window=500, H=0.14, models=G["HORSE-RACE"].setup["models"],
                            origins=org)
        assert set(hr["P"]) == set(g[org])
        for key, val in g[org].items():
            assert_close(hr["P"][key], val, rtol=XV, label=f"{org} {key}")
    hr = O.horse_race_P(y, horizons=(1, 5, 20), window=500, H=0.14, models=("rfsv", "ar5", "har"),
                        ybar="expanding")
    for key, val in g["shared_expanding"].items():
        assert_close(hr["P"][key], val, rtol=XV, label=f"expanding {key}")


def _g5_point_seed0_log_rv() -> np.ndarray:
    """The reader's g5_horse_race.py 'point' data for seed 0, re-written from ``rvlib.py`` (exact fGn by
    circulant embedding, Euler-drift fOU on log σ; numpy only)."""
    H, nu, m, alpha, N = 0.14, 0.3, -5.0, 5e-4, 3500
    k = np.arange(N + 1, dtype=float)
    g = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    lam = np.fft.fft(np.concatenate([g, g[-2:0:-1]])).real
    z = np.random.default_rng(31000).standard_normal((1, 2, lam.size))
    w = np.sqrt(np.maximum(lam, 0.0) / lam.size) * (z[:, 0] + 1j * z[:, 1])
    dW = np.fft.fft(w, axis=-1).real[0, :N]
    X = np.empty(N + 1)
    X[0] = m
    for i in range(N):
        X[i + 1] = X[i] + nu * dW[i] + alpha * (m - X[i])
    return np.log(np.exp(2.0 * X[1:]))


def _g5_replay(models):
    printed = G["HORSE-RACE"].values["reader_point_seed0_printed"]
    s = _g5_point_seed0_log_rv()
    hr = O.horse_race_P(s, horizons=(1, 5, 20), window=500, H=0.14, origins="per_horizon", models=models)
    for h, row in printed.items():
        for model in models:
            assert_close(hr["P"][(model, h)], float(row[model]), atol=0.5e-3 * (1 + 1e-9),
                         label=f"{model} D {h}")


@pytest.mark.replication
def test_horse_race_reader_g5_point_seed0_replay():
    """Approximate replication (printed 3 dp): the reader's per-horizon protocol on its own data
    reproduces its seed-0 table (port fidelity of ``horse_race_P``) for RFSV(H), AR5 (YW), HAR and AR5
    (OLS); 1.4 s. The AR10 variants are in the @slow companion."""
    _g5_replay(("rfsv", "ar5", "har", "ar5-ols"))


@pytest.mark.slow
@pytest.mark.replication
def test_horse_race_reader_g5_point_seed0_replay_ar10():
    """Approximate replication (printed 3 dp), AR10 by Yule-Walker and by direct OLS; 1.8 s."""
    _g5_replay(("ar10", "ar10-ols"))


# --------------------------------------------------------------------------------------------- #
# 10. the golden index
# --------------------------------------------------------------------------------------------- #
DOMAIN_IDS = ("G-QLIKE", "G-MZ", "G-DM", "G-DMSIZE", "G-MZSIZE", "G-PARK", "G-ROLL", "G-BRIDGE", "G-VRP",
              "G-STRIP", "HORSE-RACE")
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured")


def test_every_domain_id_is_indexed_with_a_label():
    assert tuple(G) == DOMAIN_IDS
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values and g.where, gid


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.M))
    for gid, g in G.items():
        assert set(g.errata) <= headings, (gid, set(g.errata) - headings)
    assert {"GV-23", "GV-24", "GV-25", "GV-26", "HP-21"} <= headings


def test_golden_mappings_are_read_only():
    with pytest.raises(TypeError):
        G["G-MZ"].values[("ols", 0)]["a"] = 0.0                           # type: ignore[index]
    with pytest.raises(TypeError):
        G["G-BRIDGE"].setup["cases"]["n22"] = ()                          # type: ignore[index]


@pytest.mark.parametrize("value,printed", [
    (G["G-QLIKE"].values["normalized_mean_f1"], "0.062711168037"),
    (G["G-QLIKE"].values["normalized_mean_f2"], "0.016623976415"),
    (G["G-QLIKE"].values["patton_zero_proxy"], "-9.210340371976"),
    (G["G-MZ"].values[("ols", 0)]["a"] * 1e4, "-1.057471264368"),
    (G["G-MZ"].values[("ols", 0)]["b"], "1.988505747126"),
    (G["G-MZ"].values[("ols", 0)]["se"][1], "0.268100584758"),
    (G["G-MZ"].values[("ols", 0)]["wald"], "13.6125530113"),
    (G["G-MZ"].values[("ols", 2)]["se"][1], "0.273547432776"),
    (G["G-MZ"].values[("ols", 2)]["wald"], "14.8979610630"),
    (G["G-DM"].values[(1, "uniform")]["lrv"], "0.083616183755"),
    (G["G-DM"].values[(1, "uniform")]["stat_hln"], "3.902186015280"),
    (G["G-DM"].values[(1, "uniform")]["p_t"], "0.002467"),
    (G["G-DM"].values[(2, "uniform")]["stat_hln"], "3.003696343489"),
    (G["G-DM"].values[(2, "bartlett")]["lrv"], "0.100608858100"),
    (G["G-DM"].values[(3, "uniform")]["stat"], "6.540140356610"),
    (G["G-DM"].values[(3, "bartlett")]["stat_hln"], "3.338316007291"),
    (G["G-DMSIZE"].values["g06"][("uniform", 5, True)], "0.0550"),
    (G["G-DMSIZE"].values["g06"][("bartlett", 5, True)], "0.1067"),
    (G["G-DMSIZE"].values["g06b_bartlett_hln_h5"][4], "0.1080"),
    (G["G-MZSIZE"].values[2000]["size_ols"], "0.165"),
    (G["G-MZSIZE"].values[10000]["size_gls"], "0.052"),
    (G["G-MZSIZE"].values[10000]["size_ols"], "0.128"),
    (G["G-PARK"].values["mean_range2"], "2.77420"),
    (G["G-PARK"].values["se_range2"], "0.00396"),
    (G["G-PARK"].values["discrete_bias"] * 100, "-8.94"),
    (G["G-ROLL"].values[("per_horizon", 1)]["dm_uniform_hln"], "-2.924"),
    (G["G-ROLL"].values[("per_horizon", 5)]["dm_bartlett_hln"], "-2.966"),
    (G["G-ROLL"].values[("per_horizon", 1)]["mean_patton_garch"], "-9.103161"),
    (G["G-ROLL"].values[("per_horizon", 1)]["mean_patton_ewma"], "-9.087214"),
    (G["G-BRIDGE"].values["n22"]["sigma_bs"], "0.185511"),
    (G["G-BRIDGE"].values["n21_thanksgiving"]["sigma_bs"], "0.181246"),
    (G["G-BRIDGE"].values["fri_mon"]["sigma_bs"], "0.125071"),
    (G["G-BRIDGE"].values["wed_fri_thanksgiving"]["sigma_bs"], "0.153181"),
    (G["G-BRIDGE"].values["thu_fri"]["sigma_bs"], "0.216630"),
    (G["G-BRIDGE"].values["one_year"]["sigma_bs"], "0.179643"),
    (G["G-BRIDGE"].values["n22"]["call_matched"], "2.242453"),
    (G["G-BRIDGE"].values["fri_mon"]["call_matched"], "0.464696"),
    (G["G-BRIDGE"].values["n21_thanksgiving"]["call_matched"], "2.193841"),
    (G["G-BRIDGE"].values[("garch", 21)]["TV"] * 1e3, "1.9143604692"),
    (G["G-BRIDGE"].values[("garch", 21)]["sigma_bs"], "0.1526151556"),
    (G["G-BRIDGE"].values[("garch", 63)]["sigma_bs"], "0.1409036825"),
    (G["G-BRIDGE"].values[("garch", 252)]["sigma_bs"], "0.1228194675"),
    (G["G-BRIDGE"].values["long_run_sqrt_A_vbar"], "0.1122497216"),
    (G["G-BRIDGE"].values["n22"]["ratio_A_T_over_n"], "0.941469"),
    (G["G-BRIDGE"].values["fri_mon"]["ratio_A_T_over_n"], "2.071233"),
    (G["G-VRP"].values["n21_thanksgiving"]["vrp_total"] * 1e4, "5.87671233"),
    (G["G-VRP"].values["n21_thanksgiving"]["vrp"], "0.00715000"),
    (G["G-VRP"].values["n21_thanksgiving"]["vrp_vol_points"], "1.875431"),
    (G["G-VRP"].values["n22"]["vrp"], "0.00558571"),
    (G["G-VRP"].values["n22"]["vrp_vol_points"], "1.448912"),
    (G["G-VRP"].values["fri_mon"]["vrp"], "0.02435714"),
    (G["G-VRP"].values["fri_mon"]["vrp_vol_points"], "7.492859"),
    (G["G-VRP"].values["n22"]["mixed_basis_error"] * 100, "36.06"),
    (G["G-STRIP"].values[1.0], "0.0402036511"),
    (G["G-STRIP"].values[0.5], "0.0400508225"),
    (G["G-STRIP"].values[0.25], "0.0400126143"),
])
def test_contract_printed_digits_are_documentation(value, printed):
    """S15: the contract's printed strings agree with the full-precision constants at their own printed
    precision (half a unit in the last printed digit)."""
    decimals = len(printed.split(".")[1])
    assert_close(value, float(printed), atol=0.5 * 10.0**-decimals * (1 + 1e-9), label=printed)
