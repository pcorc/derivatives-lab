"""Self-test of the Phase 7 SABR oracle ``dlab.tests._p7_oracle.sabr`` (sub-gate G0-sabr).

The oracle is the golden source for B5 (``dlab.vol.sabr``, ``dlab.calibration.sabr``), so it is validated here
without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source);
2. the contract §1.4 rows of this domain: Hagan numpy vs 60-digit Decimal on a strike grid with |ρ| ≤ 0.999
   (rtol 1e-12) and z/x(z) for z ∈ ±[1e-12, 3000]; complex-step α-fixed Δ vs central differences
   (h_F = 1e-4·F) at S1, K 80 / 100 / 120 (rtol 1e-7);
3. a second, independent method for every function family: the Decimal normal cdf / Black-76 against scipy;
   every complex-step Greek against real central differences (σ_ATM-held risks by a brentq re-solve of α);
   the Decimal gamma at two steps and against a float second difference; the SB3 pitfall (a complex step
   through the log form at K = F) as a negative control; the cubic's root rule against its definition; the
   BL density against the lognormal density (ν = 0, β = 1); the CH5 standard errors against closed-form OLS;
   Romano-Touzi against Black at ν → 0 and against Hagan at the money;
4. the golden index: every SB-G id present with a provenance label, its ERRATA ids exist in specs/ERRATA.md,
   every deterministic constant is recomputed from the oracle (stored on numpy 2.5.5 / scipy 1.18.1;
   default rel 1e-11 across venvs, contract §1.4; optimizer outputs at looser stated tolerances), and the
   contract's printed digits agree at their own printed precision (they are documentation).

Measured runtimes (numpy 2.5.5, laptop under concurrent load): the non-slow file ≈ 5.4 s for 197 tests; the
slowest non-slow test (the SB-G13 recompute) ≈ 0.9 s; the slow SB-G16 table (2 × 200k × 512) 75–80 s on both
venvs. The numpy 1.26.4 / scipy 1.11.4 floor reproduces every stored constant at the stated tolerances.

Sources: Phase 7 interface contract §1.4, §0.3 SB1–SB11, §6.2, Appendix A, Appendix B, Appendix C F6;
ERRATA MS-09, MS-35, MS-36.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys

import numpy as np
import pytest
from scipy.special import ndtr
from scipy.stats import lognorm

from dlab.tests._helpers import assert_close, assert_mc_within
from dlab.tests._p7_oracle import sabr as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS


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
    src = ("import math\nimport decimal\nimport numpy as np\nfrom scipy import special\n"
           "from dlab.vol import sabr\nfrom . import heston\nimport mpmath\nfrom dlab.tests._helpers import x\n"
           "def f():\n    import dlab.calibration.sabr\n")
    assert _bad_imports(src) == [".", "dlab.calibration.sabr", "dlab.vol", "mpmath"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    bad = _bad_imports(pathlib.Path(O.__file__).read_text(encoding="utf-8"))
    assert not bad, f"_p7_oracle/sabr.py imports {bad}"


def test_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert not missing, missing


# --------------------------------------------------------------------------------------------- #
# 2. the contract §1.4 rows of this domain
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name,params", [("S1", O.S1), ("S2", O.S2)])
@pytest.mark.parametrize("rho", O.SB_G2_RHOS)
def test_row_hagan_numpy_matches_60_digit_decimal(name, params, rho):
    """§1.4: Hagan numpy vs 60-digit Decimal on a strike grid, |ρ| ≤ 0.999, rtol 1e-12 (measured 3.2e-13)."""
    F, T, _r, a, b, _rho, nu = params
    K = F * np.array(O.SB_G2_K_OVER_F)
    ref = [O.hagan_vol_dec(k, F, T, a, b, rho, nu) for k in K]
    assert_close(O.hagan_vol(K, F, T, a, b, rho, nu), ref, rtol=1e-12, label=f"{name} rho {rho}")


@pytest.mark.parametrize("rho", O.SB_G2_Z_RHOS)
def test_row_zx_stable_matches_decimal_over_the_z_range(rho):
    """SB-G2: z/x(z) for z ∈ ±[1e-12, 3000] at rtol 1e-12 (the log1p form and the z < −1 branch)."""
    ref = [float(O.zx_decimal(z, rho)) for z in O.SB_G2_Z]
    assert_close(O.zx_stable(np.array(O.SB_G2_Z), rho), ref, rtol=1e-12, label=f"z/x rho {rho}")


@pytest.mark.parametrize("K", [80.0, 100.0, 120.0])
def test_row_complex_step_alpha_fixed_delta_matches_central_differences(K):
    """§1.4: complex-step Δ_α vs central differences of the price (h_F = 1e-4·F) at S1, rtol 1e-7."""
    F, T, r, a, b, rho, nu = O.S1
    h = 1e-4 * F

    def V(f):
        return float(O.black76(f, K, T, r, float(O.hagan_vol(K, f, T, a, b, rho, nu))))

    fd = (V(F + h) - V(F - h)) / (2 * h)
    assert_close(O.sabr_greeks_cs(F, K, T, r, a, b, rho, nu)["delta_alpha_fixed"], fd, rtol=1e-7, label=f"K {K}")


# --------------------------------------------------------------------------------------------- #
# 3a. formula, Decimal reference, negative controls
# --------------------------------------------------------------------------------------------- #
def test_naive_zx_is_a_working_negative_control():
    """MS-09 clarification: the direct log form loses ≥ 1e-8 relative near the cutoff at ρ .999 and is off by
    > 1e-7 in vol at K = f(1 ± 1e-12); the stable form stays within 1e-12 of Decimal there."""
    z = np.array([1.001e-6, -1.001e-6, 2e-6])
    ref = np.array([float(O.zx_decimal(v, 0.999)) for v in z])
    assert np.max(np.abs(np.asarray(O.zx_naive(z, 0.999)) / ref - 1)) > 1e-8
    assert_close(O.zx_stable(z, 0.999), ref, rtol=1e-12)
    F, T, _r, a, b, rho, nu = O.S2
    K = F * np.array([1 - 1e-12, 1 + 1e-12])
    dec = [O.hagan_vol_dec(k, F, T, a, b, rho, nu) for k in K]
    assert np.min(np.abs(np.asarray(O.hagan_vol_naive(K, F, T, a, b, rho, nu)) - dec)) > 1e-7
    assert_close(O.hagan_vol(K, F, T, a, b, rho, nu), dec, rtol=1e-13)


def test_zx_series_and_exact_zero():
    assert_close(O.zx_stable(0.0, -0.5), 1.0, atol=1e-16)
    for rho in (-0.9, 0.0, 0.7):
        z = 5e-7
        assert_close(O.zx_stable(z, rho), float(O.zx_decimal(z, rho)), rtol=1e-15, label=f"series rho {rho}")


def test_complex_step_through_the_log_form_at_K_eq_F_is_the_sb3_pitfall():
    """SB3 negative control: forcing the log form at K = F under a complex step drops −ρz/2 (Δ_α ≈ 0.58171
    instead of 0.57207 at S1); the oracle's series branch gets the central-difference value."""
    F, T, r, a, b, rho, nu = O.S1

    def zx_log_only(z, rho_):
        z = np.asarray(z, dtype=complex)
        with np.errstate(all="ignore"):
            s = np.sqrt(1 - 2 * rho_ * z + z * z)
            x = np.log1p(((z * z - 2 * rho_ * z) / (s + 1) + z) / (1 - rho_))
            return np.where(z == 0, 1.0, z / x)

    sB = float(O.hagan_vol(F, F, T, a, b, rho, nu))
    vega = float(O.black76_vega(F, F, T, r, sB))
    bad = float(O.black76_delta(F, F, T, r, sB)) + vega * O.complex_step(
        lambda x: O.hagan_vol(F, x, T, a, b, rho, nu, zx=zx_log_only), F)
    good = O.sabr_greeks_cs(F, F, T, r, a, b, rho, nu)["delta_alpha_fixed"]
    fd = O.sabr_greeks_fd(F, F, T, r, a, b, rho, nu)["delta_alpha_fixed"]
    assert_close(good, fd, rtol=1e-7)
    assert abs(bad - good) > 5e-3


def test_hagan_atm_closed_form_equals_the_formula_at_K_eq_F():
    for F, T, _r, a, b, rho, nu in (O.S1, O.S2):
        assert_close(O.hagan_vol(F, F, T, a, b, rho, nu), O.hagan_atm_vol(F, T, a, b, rho, nu), rtol=1e-15)


def test_rho0_beta1_smile_is_symmetric_in_log_moneyness():
    for m in (1.1, 1.25, 2.0):
        assert_close(O.hagan_vol(100.0 * m, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3),
                     O.hagan_vol(100.0 / m, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3), rtol=1e-15, label=f"m {m}")


def test_breakdown_guard_codes_cells_and_leaves_others_alone():
    """SB-G4 (MS-35): the T 10 cell breaks down at every strike; the same vector at T 1 is fine; NaN input."""
    K = np.array([80.0, 100.0, 125.0])
    vol, codes = O.hagan_vol_coded(K, 100.0, 10.0, 0.2, 1.0, -0.9, 1.5)
    assert np.all(np.isnan(vol)) and set(codes) == {"hagan_expansion_breakdown"}
    assert_close(O.correction_factor(K, 100.0, 10.0, 0.2, 1.0, -0.9, 1.5), 1 - 1.078125, rtol=1e-14)
    vol1, codes1 = O.hagan_vol_coded(np.array([80.0, np.nan, 125.0]), 100.0, 1.0, 0.2, 1.0, -0.9, 1.5)
    assert list(codes1) == ["ok", "nan_input", "ok"]
    assert_close(vol1[[0, 2]], O.hagan_vol(np.array([80.0, 125.0]), 100.0, 1.0, 0.2, 1.0, -0.9, 1.5), rtol=1e-15)


def test_decimal_normal_cdf_black_and_pi_agree_with_float_references():
    xs = (-8.0, -3.3, -0.5, 0.0, 0.2, 1.7, 6.0)
    assert_close([float(O.ncdf_decimal(x)) for x in xs], ndtr(np.array(xs)), rtol=1e-14)
    assert_close(float(O._dec_pi(60)), math.pi, rtol=1e-16)
    for right in ("call", "put"):
        for K, s in ((80.0, 0.25), (100.0, 0.2), (130.0, 0.15)):
            assert_close(float(O.black76_decimal(100.0, K, 1.5, 0.03, s, right)),
                         O.black76(100.0, K, 1.5, 0.03, s, right), rtol=1e-13, label=f"{right} {K}")
    with pytest.raises(ValueError):
        O.ncdf_decimal(41.0)


def test_black76_parity_delta_and_vega_by_complex_step():
    F, K, T, r, s = 100.0, 90.0, 0.7, 0.02, 0.3
    c, p = O.black76(F, K, T, r, s, "call"), O.black76(F, K, T, r, s, "put")
    assert_close(c - p, math.exp(-r * T) * (F - K), rtol=1e-14)
    for right in ("call", "put"):
        assert_close(O.complex_step(lambda x: O.black76(x, K, T, r, s, right), F),
                     O.black76_delta(F, K, T, r, s, right), rtol=1e-14)
        assert_close(O.complex_step(lambda x: O.black76(F, K, T, r, x, right), s),
                     O.black76_vega(F, K, T, r, s), rtol=1e-14)


# --------------------------------------------------------------------------------------------- #
# 3b. alpha from sigma_ATM (SB5, MS-35)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("F,T,beta,rho,nu", [(0.05, 2.0, 0.5, -0.3, 0.4), (100.0, 1.0, 1.0, -0.5, 0.5),
                                             (0.03, 5.0, 0.0, 0.2, 0.6), (100.0, 0.5, 0.7, 0.4, 1.2),
                                             (100.0, 1.0, 1.0, 0.0, 0.5), (100.0, 1.0, 1.0, -0.5, 0.0)])
def test_alpha_round_trip_and_root_rule(F, T, beta, rho, nu):
    for alpha in (0.5, 1.0, 1.5):
        a0 = alpha * 0.2 * F ** (1 - beta)
        s = float(O.hagan_atm_vol(F, T, a0, beta, rho, nu))
        sol = O.alpha_from_atm(s, F, T, beta, rho, nu)
        assert sol["code"] == "ok"
        assert_close(sol["alpha"], a0, rtol=1e-12, label=f"alpha {a0}")
        c3, c2, c1, _ = sol["coeffs"]
        g = lambda x: (c3 * x**3 + c2 * x**2 + c1 * x) / F ** (1 - beta)  # noqa: E731
        assert_close(g(sol["alpha"]), s, rtol=1e-12)
        if math.isfinite(sol["alpha_crit"]):
            ac = sol["alpha_crit"]
            assert_close(3 * c3 * ac**2 + 2 * c2 * ac + c1, 0.0, atol=1e-10 * c1)
            assert_close(sol["branch_max"], O.hagan_atm_vol(F, T, ac, beta, rho, nu), rtol=1e-12)


def test_degree_drop_linear_case():
    """β = 1, ρν = 0: c3 = c2 = 0 and α = σ_ATM / c1."""
    sol = O.alpha_from_atm(0.2, 100.0, 1.0, 1.0, 0.0, 0.5)
    assert_close(sol["alpha"], 0.2 / (1 + 2 * 0.25 / 24), rtol=1e-15)
    assert sol["alpha_crit"] == math.inf and sol["code"] == "ok"


@pytest.mark.parametrize("key", ["beta0.5", "beta1"])
def test_branch_rule_cases(key):
    """SB-G5 / MS-35: above the branch maximum is NaN with the code; below it the root is on the rising
    branch (dσ_ATM/dα > 0) and reprices σ_ATM; the branch maximum is σ_ATM at the stationary point."""
    (F, T, b, rho, nu), sigmas = O._SB_G5_BRANCH[key]
    for s in sigmas:
        sol = O.alpha_from_atm(s, F, T, b, rho, nu)
        if s > sol["branch_max"]:
            assert math.isnan(sol["alpha"]) and sol["code"] == "sigma_atm_above_branch_max"
        else:
            a = sol["alpha"]
            assert sol["code"] == "ok" and a < sol["alpha_crit"]
            assert O.complex_step(lambda x: O.hagan_atm_vol(F, T, x, b, rho, nu), a) > 0
            assert_close(O.hagan_atm_vol(F, T, a, b, rho, nu), s, rtol=1e-12)
    assert math.isnan(O.alpha_from_atm(-0.1, 100.0, 1.0, 1.0, 0.0, 0.5)["alpha"])
    assert O.alpha_from_atm(-0.1, 100.0, 1.0, 1.0, 0.0, 0.5)["code"] == "no_positive_root"


# --------------------------------------------------------------------------------------------- #
# 3c. Greeks: complex step vs real central differences; Decimal gamma
# --------------------------------------------------------------------------------------------- #
CS_FD_KEYS = ("delta_sticky_strike", "delta_alpha_fixed", "delta_atm_fixed", "delta_bartlett", "vega_black",
              "vega_alpha", "vega_hagan", "vega_proportional", "rho_risk", "nu_risk", "rho_risk_atm",
              "nu_risk_atm", "theta", "rho")


@pytest.mark.parametrize("name", ["S1", "S2"])
@pytest.mark.parametrize("right", ["call", "put"])
def test_complex_step_greeks_match_central_differences(name, right):
    """Every SB-G7 … SB-G10 Greek by two independent methods (σ_ATM-held risks by a brentq re-solve on one
    side, the implicit-function form on the other). rtol 1e-6 with an atol of 1e-9·price scale for the
    exact ATM zeros."""
    params, Ks = O._SET_KEYS[name]
    F, T, r, a, b, rho, nu = params
    scale = F
    for K in Ks:
        cs = O.sabr_greeks_cs(F, K, T, r, a, b, rho, nu, right)
        fd = O.sabr_greeks_fd(F, K, T, r, a, b, rho, nu, right)
        for k in CS_FD_KEYS:
            assert_close(cs[k], fd[k], rtol=1e-6, atol=1e-9 * scale, label=f"{name} {right} K {K} {k}")


@pytest.mark.parametrize("name", ["S1", "S2"])
def test_greek_identities_parity_and_call_put_symmetry(name):
    params, Ks = O._SET_KEYS[name]
    F, T, r, a, b, rho, nu = params
    df = math.exp(-r * T)
    for K in Ks:
        c = O.sabr_greeks_cs(F, K, T, r, a, b, rho, nu, "call")
        p = O.sabr_greeks_cs(F, K, T, r, a, b, rho, nu, "put")
        for k in O._DELTA_KEYS:
            assert_close(c[k] - p[k], df, atol=1e-12, label=f"{name} K {K} {k}")
        for k in (*O._VEGA_KEYS, "rho_risk", "nu_risk", "rho_risk_atm", "nu_risk_atm"):
            assert_close(c[k], p[k], rtol=1e-12, atol=1e-15, label=f"{name} K {K} {k}")
        assert_close(c["rho"], -T * c["price"], rtol=1e-12)
    atm = O.sabr_greeks_cs(F, F, T, r, a, b, rho, nu)
    assert_close(atm["vega_hagan"], atm["vega_black"], rtol=1e-12)
    assert_close(atm["vega_proportional"], atm["vega_black"], rtol=1e-12)
    assert_close([atm["rho_risk_atm"], atm["nu_risk_atm"]], [0.0, 0.0], atol=1e-12)


def test_delta_identities_sb_g7():
    F, T, r = 100.0, 1.0, 0.03
    d = O.sabr_greeks_cs(F, 90.0, T, r, 0.2, 1.0, -0.5, 0.5)
    assert_close(d["delta_atm_fixed"], d["delta_alpha_fixed"], atol=1e-12)
    d = O.sabr_greeks_cs(F, 90.0, T, r, 0.2, 1.0, 0.0, 0.5)
    assert_close(d["delta_bartlett"], d["delta_alpha_fixed"], atol=1e-12)
    d = O.sabr_greeks_cs(F, 90.0, T, r, 0.2, 1.0, -0.5, 1e-12)
    assert_close(d["delta_alpha_fixed"], d["delta_sticky_strike"], atol=1e-12)


def test_decimal_gamma_is_step_converged_and_matches_the_float_second_difference():
    """SB-G8 / Appendix C F6: Decimal h_F 1e-5 vs 1e-7·F agree to rtol 1e-9; the float stable-form second
    difference of the price at h_F = 1e-4·F agrees to rtol 1e-7 (architect: 1.4e-8)."""
    F, T, r, a, b, rho, nu = O.S1
    g5 = O.gamma_alpha_fixed_decimal(F, 100.0, T, r, a, b, rho, nu, h_rel=1e-5)
    g7 = O.gamma_alpha_fixed_decimal(F, 100.0, T, r, a, b, rho, nu, h_rel=1e-7)
    assert_close(g5, g7, rtol=1e-9)
    h = 1e-4 * F

    def V(f):
        return float(O.black76(f, 100.0, T, r, float(O.hagan_vol(100.0, f, T, a, b, rho, nu))))

    assert_close((V(F + h) - 2 * V(F) + V(F - h)) / h**2, g7, rtol=1e-7)
    assert_close(float(O.price_decimal(F, 100.0, T, r, a, b, rho, nu)),
                 O.sabr_greeks_cs(F, 100.0, T, r, a, b, rho, nu)["price"], rtol=1e-13)


# --------------------------------------------------------------------------------------------- #
# 3d. density, backbone, Romano-Touzi, fits
# --------------------------------------------------------------------------------------------- #
def test_bl_density_equals_the_lognormal_density_when_nu_is_zero():
    """β = 1, ν = 0: σ_B = α flat, so the BL density is lognormal(F, α√T)."""
    F, T, a = 100.0, 1.0, 0.2
    K = np.linspace(50.0, 200.0, 31)
    exact = lognorm.pdf(K, s=a * math.sqrt(T), scale=F * math.exp(-0.5 * a * a * T))
    assert_close(O.bl_density(K, F, T, a, 1.0, -0.3, 0.0), exact, rtol=2e-6, atol=1e-9)


def test_zero_crossings_and_negative_intervals_on_a_synthetic_series():
    K = np.arange(8.0)
    d = np.array([-1.0, -1.0, 1.0, 3.0, -1.0, 1.0, 1.0, -2.0])
    assert_close(O.linear_zero_crossings(K, d), [1.5, 3.75, 4.5, 6 + 1 / 3], atol=1e-15)
    iv = O.negative_intervals(K, d)
    assert len(iv) == 3
    assert_close(np.array(iv).ravel(), [0.0, 1.5, 3.75, 4.5, 6 + 1 / 3, 7.0], atol=1e-15)


def test_sb_g11_density_root_matches_the_fine_grid_crossing():
    f, T, a, b, rho, nu = O._SB_G11
    K, d = O.density_grid(f, T, a, b, rho, nu, n=2001)
    k_star = O.density_root(f, T, a, b, rho, nu, 0.005, 0.012)
    assert_close(O.negative_intervals(K, d)[0][1], k_star, rtol=1e-3)
    # the contract prints 0.0083494725 (critic re-run 0.0083494761): the FD density is flat near its root, so
    # K* is fixed by the reference only to ~1e-6 relative (well inside the SB-G11 rtol 1e-3)
    assert_close(k_star, 0.0083494725, rtol=1e-5)
    assert np.all(d[K < k_star * (1 - 1e-3)] < 0) and np.all(d[K > k_star * (1 + 1e-3)] > 0)


def test_backbone_ols_is_exact_on_a_power_law_and_matches_polyfit():
    Fs = np.linspace(0.03, 0.07, 41)
    for b in (0.0, 0.3, 0.5, 1.0):
        assert_close(O.backbone_ols(Fs, 0.03 * Fs ** (b - 1))["beta"], b, atol=1e-12, label=f"beta {b}")
    rng = np.random.default_rng(3)
    s = 0.2 * Fs**-0.4 * np.exp(0.01 * rng.standard_normal(Fs.size))
    fit = O.backbone_ols(Fs, s)
    slope, icpt = np.polyfit(np.log(Fs), np.log(s), 1)
    assert_close([fit["beta"], fit["intercept"]], [1 + slope, icpt], rtol=1e-12)


def test_ls_standard_errors_equal_closed_form_ols_on_a_linear_model():
    """CH5 recipe on r = Xβ − y (exact linear Jacobian): classical = s²(XᵀX)⁻¹, HC1 = sandwich·n/(n − p)."""
    rng = np.random.default_rng(11)
    X = np.column_stack([np.ones(30), rng.standard_normal(30), rng.uniform(1, 2, 30)])
    y = X @ np.array([0.5, -1.0, 2.0]) + 0.1 * rng.standard_normal(30)
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    res = lambda p: X @ p - y  # noqa: E731
    out = O.ls_standard_errors(res, beta, [-10.0] * 3, [10.0] * 3)
    e = res(beta)
    B = np.linalg.inv(X.T @ X)
    assert_close(out["se_classical"], np.sqrt(np.diag(e @ e / 27 * B)), rtol=1e-8)
    hc1 = B @ X.T @ np.diag(e**2) @ X @ B * 30 / 27
    assert_close(out["se_hc1"], np.sqrt(np.diag(hc1)), rtol=1e-8)
    at = O.ls_standard_errors(res, np.array([beta[0], beta[1], 10.0]), [-10.0] * 3, [10.0] * 3)
    assert not at["free"][2] and math.isnan(at["se_classical"][2])


def test_fit_atm_mode_penalizes_an_unreachable_sigma_atm_with_finite_residuals():
    F, T, _r, a, b, rho, nu = O.S2
    K = F * np.array(O.SB_G13_K_OVER_F)
    vols = np.asarray(O.hagan_vol(K, F, T, a, b, rho, nu))
    fit = O.fit_atm_mode(K, vols, F, T, 1.0, 5.0, weights="unit", x0=(-0.9, 4.0))
    assert np.all(np.isfinite(fit["residuals"]))


def test_atm_iv_from_quotes_interpolates_linearly_in_log_moneyness():
    K = np.array([90.0, 110.0, 95.0])
    v = np.array([0.25, 0.19, 0.23])
    k = np.log(np.array([95.0, 110.0]) / 100.0)
    assert_close(O.atm_iv_from_quotes(K, v, 100.0), 0.23 + (0.19 - 0.23) * (0 - k[0]) / (k[1] - k[0]), rtol=1e-15)
    assert_close(O.atm_iv_from_quotes(np.array([90.0, 100.0]), np.array([0.3, 0.2]), 100.0), 0.2, rtol=1e-15)


def test_romano_touzi_reduces_to_black_as_nu_vanishes():
    """ν → 0: α_t ≡ α, so every path prices Black(α) exactly (zero MC error up to O(ν))."""
    out = O.romano_touzi_beta1(100.0, 1.0, 0.2, 0.0, 1e-6, [80.0, 100.0, 120.0], n_paths=2000, n_steps=16,
                               seed=1, batch=1000)
    assert_close(out["iv"], 0.2, atol=1e-6)


def test_romano_touzi_atm_matches_hagan_non_slow():
    """SB-G16 reduced for the self-test (the B5 non-slow check uses 50k × 512): ATM only, 10k antithetic
    paths, 128 steps; the two ρ cases within a Bonferroni band of their own SEs plus the 1e-3 Hagan budget
    (approximate replication; measured Hagan − exact ≈ 7e-5 / 3.4e-4)."""
    ivs, ses, hag = [], [], []
    for seed, (_, ((rho, nu), _Ks)) in enumerate(O._SB_G16_CASES.items()):
        out = O.romano_touzi_beta1(100.0, 1.0, 0.2, rho, nu, [100.0], n_paths=10_000, n_steps=128,
                                   seed=100 + seed, batch=5_000)
        ivs.append(out["iv"][0])
        ses.append(out["se_iv"][0])
        hag.append(float(O.hagan_vol(100.0, 100.0, 1.0, 0.2, 1.0, rho, nu)))
    assert_mc_within(ivs, ses, hag, n_tests=2, abs_floor=1e-3)


@pytest.mark.slow
@pytest.mark.replication
def test_romano_touzi_reproduces_the_sb_g16_table():
    """SB-G16 (slow): seed 7, 200k antithetic paths, 512 steps reproduces the contract's exact-IV
    documentation to its printed 6 dp (same algorithm, same stream as probe2b's n 512 run)."""
    doc = G["SB-G16"].values["documentation"]
    for key, ((rho, nu), Ks) in O._SB_G16_CASES.items():
        out = O.romano_touzi_beta1(100.0, 1.0, 0.2, rho, nu, Ks, n_paths=200_000, n_steps=512, seed=7)
        assert_close(out["iv"], doc[f"exact_iv_{key}"], atol=1.5e-6, label=key)


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
APPENDIX_A_IDS = tuple(f"SB-G{i}" for i in range(1, 17))
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured")


def test_every_appendix_a_id_is_indexed_with_a_label():
    assert set(G) == set(APPENDIX_A_IDS) == set(O.APPENDIX_A_IDS) == set(O.RECOMPUTABLE)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values, gid
        assert g.where.startswith("§6.2"), gid


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    known = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.MULTILINE))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {"MS-09", "MS-35", "MS-36"} <= known


def _leaves(obj, path=""):
    if hasattr(obj, "items"):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(obj, tuple):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


#: (rtol, atol) per golden; default rel 1e-11 (contract §1.4 cross-venv rule). Optimizer outputs: SB-G12
#: values sit at the truth (or ~1e-16 residuals), SB-G13 / SB-G14 converge to ≤ 1e-9 across scipy versions.
#: SB-G11: K* and the interval ends come from roots of a flat FD density (resolved to ~1e-6 relative) and the
#: far-wing minimum densities (~1e-8) are FD-roundoff-limited, hence (1e-5, 1e-8).
TOL = {"SB-G12": (0.0, 1e-12), "SB-G13": (1e-7, 1e-12), "SB-G14": (1e-6, 0.0), "SB-G7": (1e-11, 1e-13),
       "SB-G11": (1e-5, 1e-8)}


@pytest.mark.parametrize("gid", sorted(O.RECOMPUTABLE))
def test_golden_constants_recompute_from_the_oracle(gid):
    stored = dict(_leaves({k: v for k, v in G[gid].values.items() if k != "documentation"}))
    new = dict(_leaves(O.recompute_golden(gid)))
    assert set(new) == set(stored), set(new) ^ set(stored)
    assert stored, gid
    rtol, atol = TOL.get(gid, (1e-11, 1e-15))
    for k, v in stored.items():
        if isinstance(v, str):
            assert new[k] == v, (gid, k)
        elif isinstance(v, float) and math.isnan(v):
            assert math.isnan(new[k]), (gid, k)
        else:
            assert_close(new[k], v, rtol=rtol, atol=atol, label=f"{gid} {k}")


def _printed(value, printed):
    """Compare at half a unit of the printed string's last digit (mantissa decimals × 10^exponent)."""
    mant, _, exp = printed.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    scale = 10.0 ** int(exp) if exp else 1.0
    assert_close(value, float(printed), atol=0.5 * 10.0**-decimals * scale * (1 + 1e-9), rtol=4e-16,
                 label=printed)


V = {gid: G[gid].values for gid in G}
_D7, _V9, _R10 = V["SB-G7"], V["SB-G9"], V["SB-G10"]


def _rows(table, keys, printed):
    out = []
    for key, vals in zip(keys, printed):
        out += list(zip(table[key], vals))
    return out


@pytest.mark.parametrize("value,printed", [
    (V["SB-G1"]["symmetry_K80"], "0.20514947981954254"), (V["SB-G1"]["symmetry_K125"], "0.20514947981954254"),
    (V["SB-G3"]["sigma_atm"], "0.13676910826034086"),
    *zip(V["SB-G3"]["near_atm"], ("0.1367786352605826", "0.1367692035080040", "0.1367690130131290",
                                  "0.1367595857731587")),
    (V["SB-G4"]["correction_factor"], "-0.078125"), (V["SB-G4"]["sigma_atm_raw"], "-0.015625"),
    *zip(V["SB-G5"]["coeffs"], ("0.416666666666667", "-0.134164078649987", "1.023066666666667",
                                "-0.030582502329215")),
    (V["SB-G5"]["alpha"], "0.03"), (V["SB-G5"]["complex_root_re"], "0.145996894379985"),
    (V["SB-G5"]["complex_root_im_abs"], "1.557332685449258"),
    *zip(V["SB-G5"]["beta0.5"]["alpha"][:2], ("0.03438521", "0.08294055")),
    (V["SB-G5"]["beta0.5"]["branch_max"], "0.15521235163846303"),
    *zip(V["SB-G5"]["beta1"]["alpha"][:2], ("0.04491479574143853", "0.08327308367482408")),
    (V["SB-G5"]["beta1"]["branch_max"], "0.026389612268518502"),
    (V["SB-G6"]["S1"]["sigma_B_atm"], "0.200104166667"), (V["SB-G6"]["S1"]["call_atm"], "7.73416206577"),
    (V["SB-G6"]["S2"]["call_atm"], "0.0038521795397"),
    *_rows(_D7["S1_call"], O._DELTA_KEYS, (("0.833739705819", "0.523893577103", "0.177447602123"),
                                           ("0.867746434065", "0.572071008935", "0.191611995381"),
                                           ("0.867746434065", "0.572071008935", "0.191611995381"),
                                           ("0.815011205346", "0.476919954083", "0.130279866276"))),
    *_rows(_D7["S2_call"], O._DELTA_KEYS, (("0.859144929821", "0.538521795397", "0.176149180783"),
                                           ("0.881891649447", "0.553730212401", "0.159099508787"),
                                           ("0.903974844334", "0.592008693063", "0.181628480633"),
                                           ("0.842388029505", "0.485255584534", "0.118798458778"))),
    (V["SB-G8"]["gamma_alpha_fixed_h1e-7"], "0.0202515967444"), (V["SB-G8"]["theta"], "-3.6261823806"),
    (V["SB-G8"]["rho"], "-7.73416206577"),
    *_rows(_V9["S1_call"], O._VEGA_KEYS, (("21.3498448372", "38.5218819854", "24.8302979192"),
                                          ("21.6908128326", "38.5218819854", "25.7163123693"),
                                          ("21.0940914876", "38.0604219408", "24.532851642"),
                                          ("25.1900382083", "38.5218819854", "23.52340532"))),
    *_rows(_V9["S2_call"], O._VEGA_KEYS, (("0.0161983704312", "0.0280778670148", "0.0165253548349"),
                                          ("0.0158037530337", "0.0280778670148", "0.0183032276669"),
                                          ("0.0736106496233",), ("0.0189860212707",))),
    (_V9["S2_call"]["vega_alpha"][2], "0.0750965728201"), (_V9["S2_call"]["vega_proportional"][2], "0.0169220470142"),
    *_rows(_R10["S1_call"], ("rho_risk", "nu_risk", "rho_risk_atm", "nu_risk_atm"),
           (("-0.619324042887", "0.433371172336", "1.64529310048"),
            ("1.65412246216", "0.208660194088", "-0.38907640049"),
            ("-0.859509797305", "0", "1.36595224888"), ("1.5384774693", "0", "-0.523573847552"))),
    *_rows(_R10["S2_call"], ("rho_risk", "nu_risk"),
           (("-0.000456157714432", "0.00014094914843", "0.000789899662663"),
            ("0.00121591762393", "0.000396560293143", "0.000375835360788"))),
    (V["SB-G11"]["sigma_atm"], "0.250464"), (V["SB-G11"]["density_at_f"], "21.067"),
    (V["SB-G11"]["n401_last_negative_node"], "0.0081915"), (V["SB-G11"]["n401_first_positive_node"], "0.0083884"),
    *zip(V["SB-G13"]["narrow5_unit_beta0"][:2], ("-0.1242", "0.3703")),
    *zip(V["SB-G13"]["narrow5_unit_beta1"][:2], ("-0.4419", "0.4415")),
    (V["SB-G13"]["narrow5_vega_beta0"][0], "-0.1256"), (V["SB-G13"]["narrow5_vega_beta1"][0], "-0.4408"),
    *zip(V["SB-G14"]["unit_classical"]["se"], ("8.04e-6", "4.04e-4", "2.85e-4")),
    (V["SB-G14"]["unit_classical"]["corr_alpha_nu"], "-0.794"),
    *zip(V["SB-G14"]["vega_hc1"]["se"], ("9.78e-6", "8.23e-4", "4.96e-4")),
    (V["SB-G14"]["vega_hc1"]["corr_alpha_nu"], "-0.828"),
    (V["SB-G15"]["beta0"]["corrected_beta_hat"], "-0.069371"),
    (V["SB-G15"]["beta0.5"]["corrected_beta_hat"], "0.501650"),
    *zip(V["SB-G16"]["hagan_rho0_nu0.3"], ("0.210431", "0.202333", "0.201500", "0.202182", "0.209507")),
    *zip(V["SB-G16"]["hagan_rho-0.5_nu0.5"], ("0.253679", "0.200104", "0.181198", "0.180270")),
])
def test_contract_printed_digits_agree_at_their_precision(value, printed):
    _printed(value, printed)


def test_sb_g11_and_sb_g13_bounds_and_signs():
    """SB-G11: density < 0 below K*, > 0 above, at f 21.07; the equity and MS-09 sets have no negative density.
    SB-G13: narrow max |ΔIV| ≤ 3 bp (unit), wide ≥ 30 bp (both weightings); recovery ≤ 1e-10 (SB-G12)."""
    g11 = V["SB-G11"]
    assert g11["n401_min_density"] < 0 and g11["density_at_f"] > 0
    assert min(g11["no_negative_min_density"].values()) > 0
    assert len(g11["n401_intervals"]) == 1 and len(g11["n2001_intervals"]) == 1
    # printed K* 0.0083494725 (contract SB-G11) vs the brentq root of the FD density: 1.1e-6 relative (the
    # root of a flat FD density moves with the step); the contract tolerance is rtol 1e-3 on n 2001.
    assert_close(g11["K_star"], 0.0083494725, rtol=1e-5, label="K* printed")
    assert_close(g11["n2001_intervals"][0][1], g11["K_star"], rtol=1e-3, label="n2001 upper end")
    g13 = V["SB-G13"]
    assert max(g13["narrow5_unit_beta0"][2], g13["narrow5_unit_beta1"][2]) <= 3e-4
    assert min(g13[f"wide11_{w}_beta{b}"][2] for w in ("unit", "vega") for b in (0, 1)) >= 3e-3
    truth = (0.03, -0.3, 0.4)
    for key in ("atm_start0", "atm_start1", "atm_start2", "free"):
        assert_close(V["SB-G12"][key][:3], truth, atol=1e-10, label=key)
        assert V["SB-G12"][key][3] <= 1e-12
    assert_close(V["SB-G12"]["equity_atm"][:3], (0.2, -0.6, 0.8), atol=1e-10)
