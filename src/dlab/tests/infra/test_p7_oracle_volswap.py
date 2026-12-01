"""Self-test of the Phase 7 vol-swap convexity oracle ``dlab.tests._p7_oracle.varswap`` (sub-gate G0-volswap).

The oracle is the golden source for B9 (``dlab.varswaps.convexity`` and the VS Figure 5 data), so it is
validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source);
2. the contract §1.4 rows of this domain, each at its stated point and tolerance: the CIR Var(∫v) closed form
   vs the double integral (rtol 1e-12) and E[∫v] vs −d ln L/ds at 0 (rtol 1e-9); the naive vs the
   cancellation-free transform at ξ ≥ 0.4 (rtol 1e-9) and two splittings of E√X (3e-12 relative);
3. a second, independent method for every function family: Cauchy-integral cumulants of ln L, the ξ = 0
   deterministic transform, the small-ξ cumulant expansion of exact − Brockhaus-Long, ``scipy.stats.chi``
   for the χ floor, the ξ = 0 Bromwich case with a known answer, contour independence, the repository's
   ``oracles.heston_lewis`` pricer for the Carr-Lee ATM IVs, and exact-CIR Monte Carlo (Bonferroni bands);
4. the golden index: every id of this domain is present with a provenance label, its ERRATA ids exist in
   specs/ERRATA.md, every deterministic constant is recomputed from the oracle (stored on numpy 2.5.5 /
   scipy 1.18.1; cross-venv rule rtol ≥ 1e-11, atol 1e-13 on cap values < 1e-6, contract Appendix C F12),
   and the contract's printed digits agree at their own printed precision (they are documentation).

Measured runtimes (numpy 2.5.5; this laptop with other agents running, so 2–6× above idle): the non-slow
file ≈ 35–80 s in all, the slowest non-slow test ≈ 1–4.5 s; slow: the VC-G2 sign-grid recompute 5–23 s, the
VC-G9 recompute 2–13 s, the VC-G7 simulation 42–104 s.

Sources: Phase 7 interface contract §1.4, §0.3 VC1–VC7, §10.2, Appendix A (VC-G1 … VC-G9), Appendix B,
Appendix C F11 / F12; ERRATA HP-03, VS-08, VS-10, VS-14, VS-19, VS-24.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys
import warnings

import numpy as np
import pytest
from scipy import special, stats

from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds, loglog_slope
from dlab.tests._p7_oracle import varswap as O
from dlab.tests.oracles.heston_lewis import heston_call_lewis

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
BASE = {"kappa": 2.0, "theta": 0.04, "v0": 0.04, "T": 1.0}
CAP_BASE = {"kappa": 2.0, "theta": 0.04, "v0": 0.04}   # capped_* take T positionally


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
    src = ("import math\nimport numpy as np\nfrom scipy import integrate\nimport dlab\n"
           "from dlab.varswaps import convexity\nfrom . import heston\nimport pandas\n"
           "def f():\n    from dlab.models import heston\n")
    assert _bad_imports(src) == [".", "dlab", "dlab.models", "dlab.varswaps", "pandas"]
    assert _bad_imports("from dlab.tests.oracles.heston_lewis import heston_call_lewis\n") == []


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert _bad_imports(src) == []
    assert "dlab" not in _imports(src) and not any(m.startswith("dlab") for m in _imports(src))


def test_public_names_exist():
    for name in O.__all__:
        assert hasattr(O, name), name


# --------------------------------------------------------------------------------------------- #
# 2. contract §1.4 rows
# --------------------------------------------------------------------------------------------- #
MOMENT_CELLS = [dict(BASE, xi=0.4), dict(BASE, xi=0.4, v0=0.09), dict(BASE, xi=1.2, v0=0.01),
                dict(kappa=1.0, theta=0.04, xi=0.8, v0=0.09, T=0.25), dict(kappa=5.0, theta=0.06, xi=0.3, v0=0.02,
                                                                          T=3.0)]


@pytest.mark.parametrize("cell", MOMENT_CELLS)
def test_row_var_int_v_closed_form_equals_the_double_integral(cell):
    closed = O.int_var_var(**cell)
    assert_close(closed, O.int_var_var_dblquad(**cell), rtol=1e-12, label="dblquad")
    assert_close(closed, O.int_var_var_quad(**cell), rtol=1e-12, label="single quad")


@pytest.mark.parametrize("cell", MOMENT_CELLS)
def test_row_mean_int_v_equals_minus_dlnL_ds_at_zero(cell):
    m = O.int_var_mean(**{k: cell[k] for k in ("kappa", "theta", "v0", "T")})
    assert_close(O.mean_from_laplace(**cell), m, rtol=1e-9)
    # a one-sided five-point difference on the real axis as well (no complex step)
    h = 1e-3 / cell["T"]
    lg = [float(O.log_cir_laplace(j * h, **cell)) for j in range(5)]
    d1 = (-25 * lg[0] + 48 * lg[1] - 36 * lg[2] + 16 * lg[3] - 3 * lg[4]) / (12 * h)
    assert_close(-d1, m, rtol=1e-7)


def test_row_var_int_v_reduces_to_the_hp03_form_at_v0_equal_theta():
    k, th, xi, T = 2.0, 0.04, 0.4, 1.0
    hp03 = xi**2 * th / k**2 * (T - 2 * (1 - math.exp(-k * T)) / k + (1 - math.exp(-2 * k * T)) / (2 * k))
    assert_close(O.int_var_var(kappa=k, theta=th, xi=xi, v0=th, T=T), hp03, rtol=1e-13)


NAIVE_S = np.concatenate([[1e-6, 1e-3, 0.1], np.geomspace(1.0, 1e5, 11)])


@pytest.mark.parametrize("xi", [0.4, 0.8, 1.2])
@pytest.mark.parametrize("cell", [BASE, dict(BASE, v0=0.09), dict(BASE, T=0.25)])
def test_row_naive_and_cancellation_free_transforms_agree_for_xi_ge_04(cell, xi):
    cf = O.cir_laplace(NAIVE_S, xi=xi, **cell)
    naive = np.exp(O.log_cir_laplace_naive(NAIVE_S, xi=xi, **cell)).real
    assert_close(cf, naive, rtol=1e-9)


@pytest.mark.parametrize("xi", [0.4, 0.8, 1.2])
def test_row_naive_and_cancellation_free_e_sqrt_x_agree_for_xi_ge_04(xi):
    assert_close(O.e_sqrt_x_naive(xi=xi, **BASE), O.e_sqrt_x(xi=xi, **BASE), rtol=1e-9)


@pytest.mark.parametrize("cell,xi", [(BASE, 0.05), (BASE, 0.4), (BASE, 1.2), (dict(BASE, v0=0.09), 0.8),
                                     (dict(BASE, T=0.25), 0.1), (dict(BASE, kappa=1.0), 0.4)])
def test_row_two_splittings_of_e_sqrt_x_agree(cell, xi):
    a = O.e_sqrt_x(xi=xi, splitting="unit", **cell)
    b = O.e_sqrt_x(xi=xi, splitting="scaled", **cell)
    assert_close(a, b, rtol=3e-12)


# --------------------------------------------------------------------------------------------- #
# 3. second methods per function family
# --------------------------------------------------------------------------------------------- #
def test_transform_at_zero_is_one_and_has_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_close(O.cir_laplace(0.0, xi=0.4, **BASE), 1.0, rtol=1e-15)
        out = O.cir_laplace(np.array([0.0, 1e-30, 1e-12, 1.0]), xi=0.4, **BASE)
        assert_close(O.log_cir_laplace(0.0, xi=0.4, **BASE), 0.0, atol=1e-300)
    assert out.dtype == np.float64
    assert_close(out[0], 1.0, rtol=1e-15)
    assert_close(out[1:3], np.exp(-np.array([1e-30, 1e-12]) * 0.04), rtol=1e-15)
    assert 0.0 < out[3] < 1.0


def test_transform_at_xi_zero_is_the_deterministic_path():
    s = np.array([0.0, 0.5, 3.0, 40.0])
    for cell in (BASE, dict(BASE, v0=0.09), dict(BASE, kappa=0.5, T=4.0)):
        m = O.int_var_mean(**cell)
        assert_close(O.cir_laplace(s, xi=0.0, **cell), np.exp(-s * m), rtol=1e-14)
        z = 0.3 + 2.0j
        got, want = np.exp(O.log_cir_laplace(z, xi=0.0, **cell)), np.exp(-z * m)
        assert_close([got.real, got.imag], [want.real, want.imag], atol=1e-14 * abs(want))


def test_transform_is_continuous_across_the_series_cutoff():
    # g = 2 xi^2 s/(gamma + kappa)^2 crosses SERIES_CUTOFF near s ≈ 4.9e-8 at the base cell
    s = np.array([4.0e-8, 4.8e-8, 4.95e-8, 5.1e-8, 6.0e-8])
    lg = O.log_cir_laplace(s, xi=0.4, **BASE)
    m = O.int_var_mean(**BASE)
    v = O.int_var_var(xi=0.4, **BASE)
    assert_close(lg, -m * s + 0.5 * v * s**2, rtol=1e-12)


@pytest.mark.parametrize("cell", MOMENT_CELLS[:4])
def test_cauchy_cumulants_equal_the_closed_form_moments(cell):
    kap = O.cir_cumulants(**cell)
    m = O.int_var_mean(**{k: cell[k] for k in ("kappa", "theta", "v0", "T")})
    assert_close(kap[0], 0.0, atol=1e-14)
    assert_close(kap[1], m, rtol=1e-11)
    assert_close(kap[2], O.int_var_var(**cell), rtol=1e-10)
    assert kap[3] > 0.0          # CIR integrated variance is right-skewed


def test_cumulants_scale_as_xi_to_the_2n_minus_2():
    a = O.cir_cumulants(xi=1.0, **BASE)
    b = O.cir_cumulants(xi=0.3, **BASE)
    for n in (1, 2, 3, 4):
        assert_close(b[n], a[n] * 0.3 ** (2 * (n - 1)), rtol=1e-9, label=f"kappa_{n}")


def test_moments_dict_is_consistent():
    mo = O.moments(xi=0.4, **dict(BASE, v0=0.09, T=0.5))
    assert_close(mo["e_x"], mo["mean_int_v"] / 0.5, rtol=1e-15)
    assert_close(mo["var_x"], mo["var_int_v"] / 0.25, rtol=1e-15)
    assert_close(mo["sd_over_mean"], math.sqrt(mo["var_x"]) / mo["e_x"], rtol=1e-15)


def test_xi_zero_gives_k_vol_equal_to_k_var_exactly():
    for cell in (BASE, dict(BASE, v0=0.09), dict(BASE, T=0.25)):
        assert_close(O.k_vol(xi=0.0, **cell), O.k_var(**cell), rtol=1e-15)
        assert_close(O.e_sqrt_x(xi=0.0, **cell), math.sqrt(O.int_var_mean(**cell) / cell["T"]), rtol=1e-15)


def test_gap_limit_and_slope_two_as_xi_goes_to_zero():
    xis = np.array([0.1, 0.05, 0.025, 0.0125])
    kvar = O.k_var(**BASE)
    gaps = np.array([kvar - O.k_vol(xi=x, **BASE) for x in xis])
    limit = O.gap_over_xi2_limit(**BASE)
    # VC-G5: gap/xi^2 within 1% of the limit at xi <= .05; the convergence is O(xi^2)
    assert_close(gaps[1:] / xis[1:] ** 2, limit, rtol=1e-2)
    assert abs(loglog_slope(xis, gaps) - 2.0) <= 0.05
    assert loglog_slope(xis[1:], np.abs(gaps[1:] / xis[1:] ** 2 - limit)) == pytest.approx(2.0, abs=0.1)
    # the limit is 100 V/(8 m^{3/2}) with V the xi = 1 variance (independent arithmetic here)
    V = O.int_var_var(xi=1.0, **BASE)
    assert_close(limit, 100.0 * V / (8 * 0.04**1.5), rtol=1e-14)


def test_exact_minus_bl_matches_the_cumulant_expansion_at_small_xi():
    """exact − BL ≈ c ξ⁴ (decimal vol), c from the third cumulant and the variance (VC4)."""
    for cell in (BASE, dict(kappa=1.0, theta=0.04, v0=0.09, T=0.25)):
        c = O.bl_leading_coefficient(**cell)
        for xi in (0.05, 0.1):
            d = (O.k_vol(xi=xi, **cell) - O.brockhaus_long_heston(xi=xi, **cell)["k_vol_bl"]) / 100.0
            if cell is BASE:
                assert_close(d / xi**4, c, rtol=2e-2)
            else:   # tiny negative coefficient: |exact − BL| ≈ 2e-8 vol pts, check sign and order only
                assert d < 0.0 and abs(d / xi**4) < 10 * abs(c)
    assert O.bl_leading_coefficient(kappa=1.0, theta=0.04, v0=0.09, T=0.25) < 0.0
    assert O.bl_leading_coefficient(**BASE) > 0.0


def test_brockhaus_long_arithmetic_and_flag():
    assert_close(O.brockhaus_long(20.0, 8000.0), 20.0 - 8000.0 / 64000.0, rtol=1e-15)
    for xi in O.VC_G1_XI:
        r = O.brockhaus_long_heston(xi=xi, **BASE)
        mo = O.moments(xi=xi, **BASE)
        assert_close(r["var_sigma2_pts2"], 1e8 * mo["var_x"], rtol=1e-15)
        assert_close(r["k_vol_bl"], 20.0 - 1e8 * mo["var_x"] / (8 * 20.0**3), rtol=1e-14)
        assert r["taylor_unreliable"] == (mo["sd_over_mean"] >= 0.5)
    assert [O.brockhaus_long_heston(xi=x, **BASE)["taylor_unreliable"] for x in O.VC_G1_XI] == [False] * 3 + [True] * 5


def test_jensen_gap_bounds_on_the_vc_g1_grid():
    """VS-19 / VC5: K_vol ≤ K_var with gap ≥ 1.4e-2 vol pts, and ≥ 0.95·limit·ξ² for ξ ≤ .2."""
    kvar = O.k_var(**BASE)
    limit = O.gap_over_xi2_limit(**BASE)
    for xi in O.VC_G1_XI:
        gap = kvar - O.k_vol(xi=xi, **BASE)
        assert gap >= 1.4e-2, xi
        if xi <= 0.2:
            assert gap >= 0.95 * limit * xi**2, xi
    assert kvar - O.k_vol(xi=1e-4, **BASE) >= -1e-12


def test_bl_exceeds_exact_only_by_less_than_1e_7_in_the_sign_cell():
    cell = dict(kappa=1.0, theta=0.04, v0=0.09, T=0.25)
    diffs = [O.brockhaus_long_heston(xi=x, **cell)["k_vol_bl"] - O.k_vol(xi=x, **cell) for x in (0.05, 0.1, 0.4)]
    assert diffs[0] > 0.0 and diffs[1] > 0.0          # BL above exact (VS-08 clarification)
    assert max(diffs) < 1e-7
    assert diffs[2] < 0.0


@pytest.mark.parametrize("n", [1, 2, 21, 63, 252, 2520])
def test_discrete_monitoring_ratio_is_the_chi_mean(n):
    assert_close(O.discrete_monitoring_ratio(n), stats.chi(n).mean() / math.sqrt(n), rtol=1e-12)
    assert_close(O.discrete_monitoring_ratio(n),
                 math.sqrt(2.0 / n) * math.exp(special.gammaln((n + 1) / 2) - special.gammaln(n / 2)), rtol=1e-12)
    if n >= 21:
        assert_close(1.0 - O.discrete_monitoring_ratio(n), 1.0 / (4 * n), rtol=3.0 / n)


def test_discrete_monitoring_ratio_refuses_bad_input():
    for bad in (0, -3, 2.5):
        with pytest.raises(ValueError, match="n_obs"):
            O.discrete_monitoring_ratio(bad)


def test_bl_discrete_floor_arithmetic():
    for n in (21, 63, 252):
        assert_close(O.bl_discrete_floor(0.2, n), 20.0 - (1e8 * 2 * 0.2**4 / n) / (8 * 20.0**3), rtol=1e-15)


def test_bromwich_at_xi_zero_recovers_the_deterministic_answer():
    m = O.int_var_mean(**BASE)                       # X = 0.04 exactly at xi = 0
    assert_close(O.capped_put(1.0, 0.05, xi=0.0, **CAP_BASE), 0.05 - m, atol=1e-12)
    assert_close(O.capped_put(1.0, 0.03, xi=0.0, **CAP_BASE), 0.0, atol=1e-12)


@pytest.mark.parametrize("xi,cap", [(0.8, 0.25), (1.2, 0.04)])
def test_bromwich_contours_agree(xi, cap):
    vals = [O.capped_mean(1.0, cap, xi=xi, contour=a / cap, **CAP_BASE) for a in (1.0, 2.0, 5.0)]
    assert_close(vals, vals[1], atol=1e-12)
    assert_close(O.capped_mean(1.0, cap, xi=xi, **CAP_BASE), vals[1], rtol=1e-15)


def test_capped_mean_bounds_and_large_cap_limit():
    e_x = O.int_var_mean(**BASE)
    lo = O.capped_mean(1.0, 0.02, xi=0.8, **CAP_BASE)
    hi = O.capped_mean(1.0, 0.25, xi=0.8, **CAP_BASE)
    assert 0.0 < lo <= 0.02 and lo < hi <= e_x
    # c -> infinity: at the validated maximum c = 25 E X = 1.0 the cap value is negligible
    assert_close(O.capped_mean(1.0, 1.0, xi=0.4, **CAP_BASE), e_x, atol=1e-12)
    assert 0.0 <= O.cap_value(1.0, 1.0, xi=0.8, **CAP_BASE) < 1e-7 < e_x - hi
    with pytest.raises(ValueError, match="cap"):
        O.capped_mean(1.0, 4.0, xi=0.8, **CAP_BASE)


def test_capped_put_refuses_bad_input():
    for cap in (0.0, -0.1, math.inf, math.nan):
        with pytest.raises(ValueError, match="cap"):
            O.capped_put(1.0, cap, xi=0.4, **CAP_BASE)
    with pytest.raises(ValueError, match="contour"):
        O.capped_put(1.0, 0.25, xi=0.4, contour=-1.0, **CAP_BASE)


def test_transform_refuses_bad_parameters():
    for bad in (dict(kappa=0.0), dict(theta=-0.01), dict(v0=-1e-3), dict(xi=-0.1), dict(T=0.0),
                dict(kappa=math.inf), dict(theta=None)):
        cell = dict(BASE, xi=0.4)
        cell.update(bad)
        with pytest.raises(ValueError, match=next(iter(bad))):
            O.log_cir_laplace(0.5, **cell)
    with pytest.raises(ValueError, match="splitting"):
        O.e_sqrt_x(xi=0.4, splitting="other", **BASE)


@pytest.mark.parametrize("xi", [0.4, 0.8, 1.2])
def test_lewis_atm_call_matches_the_repository_heston_oracle(xi):
    mine = O.lewis_call(100.0, 100.0, 1.0, 0.0, 0.0, kappa=2.0, theta=0.04, xi=xi, rho=0.0, v0=0.04)
    ref = heston_call_lewis(100.0, 100.0, 1.0, 0.0, 0.0, 2.0, 0.04, xi, 0.0, 0.04)
    assert_close(mine, ref, atol=1e-11 * 100.0)
    iv = O.atm_iv(xi=xi, **BASE)
    assert_close(O.bs_call(100.0, 100.0, 1.0, 0.0, 0.0, iv), mine, atol=1e-12)


def test_carr_lee_atm_iv_is_close_to_k_vol():
    """VS-10: with ρ = 0 the ATM IV ≈ K_vol (|diff| ≤ 0.05 vol pts for ξ ≤ .8, ≤ 0.06 at ξ 1.2), below K_var."""
    for xi, bound in ((0.4, 0.05), (0.8, 0.05), (1.2, 0.06)):
        iv = 100.0 * O.atm_iv(xi=xi, **BASE)
        kv = O.k_vol(xi=xi, **BASE)
        assert abs(iv - kv) <= bound, (xi, iv, kv)
        assert iv < 20.0


def test_simulator_simpson_weights_and_e_x_within_bands():
    seeds = independent_seeds(3)
    for rng, xi in zip(seeds, (0.4, 0.8, 1.2)):
        X = O.simulate_int_v(1.0, xi=xi, n_paths=8000, n_steps=50, seed=rng, kappa=2.0, theta=0.04, v0=0.04)
        se = X.std(ddof=1) / math.sqrt(X.size)
        assert abs(X.mean() - 0.04) / se <= bonferroni_z(3, 0.01)
        assert X.min() >= 0.0
    with pytest.raises(ValueError, match="n_steps"):
        O.simulate_int_v(1.0, xi=0.4, n_paths=10, n_steps=3, seed=0, kappa=2.0, theta=0.04, v0=0.04)


def test_simulator_is_reproducible_for_an_int_seed():
    a = O.simulate_int_v(1.0, xi=0.8, n_paths=500, n_steps=20, seed=7, kappa=2.0, theta=0.04, v0=0.04)
    b = O.simulate_int_v(1.0, xi=0.8, n_paths=500, n_steps=20, seed=7, kappa=2.0, theta=0.04, v0=0.04)
    assert_close(a, b, rtol=1e-15)


def test_reduced_mc_k_vol_within_bonferroni_bands_of_the_exact_value():
    """A non-slow reduced VC-G7: 10k paths × 60 steps with the E X control variate."""
    seeds = independent_seeds(3, base=20261126)
    cells = (0.4, 0.8, 1.2)
    for rng, xi in zip(seeds, cells):
        est, se = O.k_vol_mc(1.0, xi=xi, n_paths=10_000, n_steps=60, seed=rng, kappa=2.0, theta=0.04, v0=0.04)
        exact = O.k_vol(xi=xi, **BASE)
        assert abs(est - exact) / se <= bonferroni_z(len(cells), 0.01), (xi, est, se, exact)


def test_reduced_mc_capped_mean_within_band():
    rng = independent_seeds(1, base=20261127)[0]
    X = O.simulate_int_v(1.0, xi=1.2, n_paths=10_000, n_steps=60, seed=rng, kappa=2.0, theta=0.04, v0=0.04)
    y = np.minimum(X, 0.25)
    se = y.std(ddof=1) / math.sqrt(y.size)
    assert abs(y.mean() - O.capped_mean(1.0, 0.25, xi=1.2, **CAP_BASE)) / se <= bonferroni_z(1, 0.01)


@pytest.mark.slow
def test_vc_g7_exact_cir_simulation_at_the_reader_seeds():
    """VC-G7: 40k paths × 200 steps, seeds 2001 / 2002, E X control variate; z ≤ z_B(6, .01) vs exact."""
    zmax = bonferroni_z(6, 0.01)
    for xi in (0.4, 0.8, 1.2):
        exact = O.k_vol(xi=xi, **BASE)
        for seed in (2001, 2002):
            est, se = O.k_vol_mc(1.0, xi=xi, n_paths=40_000, n_steps=200, seed=seed, kappa=2.0, theta=0.04,
                                 v0=0.04)
            assert abs(est - exact) / se <= zmax, (xi, seed, est, se, exact)
            assert 0.003 < se < 0.03


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
APPENDIX_A_IDS = ("VC-G1", "VC-G2", "VC-G3", "VC-G4", "VC-G5", "VC-G6", "VC-G7", "VC-G8", "VC-G9")
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured")
MC_ONLY = {"VC-G7"}


def test_every_appendix_a_id_is_indexed_with_a_label():
    assert set(G) == set(APPENDIX_A_IDS) == set(O.APPENDIX_A_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values, gid
        assert g.where.startswith("§"), gid
        assert g.errata, gid
    assert set(O.RECOMPUTABLE) == set(APPENDIX_A_IDS) - MC_ONLY
    for gid in MC_ONLY:
        assert set(G[gid].values) == {"documentation"}, gid
    with pytest.raises(KeyError):
        O.recompute_golden("VC-G7")


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    known = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.MULTILINE))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {"VS-08", "VS-10", "VS-14", "VS-19", "VS-24", "HP-03"} <= known


def _leaves(obj, path=""):
    if hasattr(obj, "items"):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(obj, tuple):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def _cmp_leaf(gid, key, new, old):
    if isinstance(old, (bool, np.bool_)):
        assert bool(new) == bool(old), (gid, key)
        return
    if gid == "VC-G9" and abs(old) < 1e-6:
        assert_close(new, old, atol=1e-13, label=f"{gid} {key}")      # contract Appendix C F12
    elif gid == "VC-G9":
        assert_close(new, old, rtol=1e-9, atol=1e-15, label=f"{gid} {key}")  # quadrature: Linux CI 1.7e-10
    elif gid == "VC-G2" and "leading_coef" in key:
        # Cauchy-FFT cumulant combination with cancellation: 1.6e-9 relative between numpy 1.26 and 2.5 on
        # Windows, 2.0e-7 on Linux CI (pocketfft rounding differs with the SIMD path)
        assert_close(new, old, rtol=1e-6, label=f"{gid} {key}")
    elif gid == "VC-G2" and "max_bl_minus_exact" in key:
        assert_close(new, old, atol=2e-12, label=f"{gid} {key}")      # differences of O(20) quadratures
    else:
        assert_close(new, old, rtol=1e-11, atol=1e-15, label=f"{gid} {key}")


#: full recomputes that exceed the 5 s non-slow budget under load (each has a non-slow partial below)
SLOW_RECOMPUTE = {"VC-G2", "VC-G9"}


@pytest.mark.parametrize("gid", [pytest.param(g, marks=pytest.mark.slow) if g in SLOW_RECOMPUTE else g
                                 for g in sorted(O.RECOMPUTABLE)])
def test_golden_constants_recompute_from_the_oracle(gid):
    stored = dict(_leaves({k: v for k, v in G[gid].values.items() if k != "documentation"}))
    new = dict(_leaves(O.recompute_golden(gid)))
    assert set(new) == set(stored), set(new) ^ set(stored)
    for k, v in stored.items():
        _cmp_leaf(gid, k, new[k], v)


def test_vc_g2_base_row_recomputes_without_the_sign_grid():
    """Non-slow part of the VC-G2 recompute: the base-cell BL row, sd/mean and the two leading coefficients."""
    st = G["VC-G2"].values
    for i, xi in enumerate(O.VC_G1_XI):
        r = O.brockhaus_long_heston(xi=xi, **BASE)
        assert_close(r["k_vol_bl"], st["k_vol_bl"][i], rtol=1e-11)
        assert_close(r["sd_over_mean"], st["sd_over_mean"][i], rtol=1e-11)
        assert r["taylor_unreliable"] == st["taylor_unreliable"][i]
    assert_close(O.bl_leading_coefficient(kappa=1.0, theta=0.04, v0=0.09, T=0.25),
                 st["leading_coef_k1_v0.09_T0.25"], rtol=1e-6)  # see _cmp_leaf: FFT cancellation
    assert_close(O.bl_leading_coefficient(**BASE), st["leading_coef_k2_v0.04_T1"], rtol=1e-6)
    worst = st["max_bl_minus_exact_per_cell"]
    assert max(worst) < 1e-7 and sum(w > 0 for w in worst) == 1
    assert O.VC_G2_SIGN_GRID[int(np.argmax(worst))] == (1.0, 0.04, 0.09, 0.25)


def test_vc_g9_partial_recompute():
    """Non-slow part of the VC-G9 recompute: the ξ .8 cap value at c .25 and E min(X, .04) at ξ .4."""
    st = G["VC-G9"].values
    assert_close(O.cap_value(1.0, 0.25, xi=0.8, **CAP_BASE), st["cap_value_c0.25"][1], rtol=1e-10)
    assert_close(O.capped_mean(1.0, 0.04, xi=0.4, **CAP_BASE), st["e_min_c0.04"][0], rtol=1e-11)


def _printed(value, printed, slack=0.0):
    """Compare at half a unit of the printed string's last digit (mantissa decimals × 10^exponent)."""
    mant, _, exp = printed.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    scale = 10.0 ** int(exp) if exp else 1.0
    assert_close(value, float(printed), atol=0.5 * 10.0**-decimals * scale * (1 + 1e-9) + slack, label=printed)


V = {gid: G[gid].values for gid in G}


@pytest.mark.parametrize("value,printed", [
    *zip(V["VC-G1"]["k_vol"], ("19.985155143", "19.940964200", "19.769431", "19.162189953", "18.360817",
                               "17.507636595", "16.674608", "15.891340768")),
    (V["VC-G1"]["k_var"], "20.000000000"), (V["VC-G1"]["gap"][0], "0.014845"),
    *zip(V["VC-G2"]["k_vol_bl"], ("19.985127", "19.940507", "19.762027", "19.048109", "17.858245", "16.192436",
                                  "14.050682", "11.432982")),
    *zip(V["VC-G2"]["sd_over_mean"], ("0.0771", "0.1543", "0.3085", "0.6171", "0.9256", "1.2341", "1.5426",
                                      "1.8512")),
    (V["VC-G2"]["max_bl_minus_exact_per_cell"][2], "2.0e-8"),
    (V["VC-G2"]["leading_coef_k1_v0.09_T0.25"], "-3.5e-5"), (V["VC-G2"]["leading_coef_k2_v0.04_T1"], "0.0454"),
    (V["VC-G3"]["var_int_v_xi0.4_v0_theta"], "6.092101976231e-4"),
    (V["VC-G3"]["var_int_v_xi0.4_v0_0.09"], "1.0495534257879e-3"), (V["VC-G3"]["mean_int_v"], "0.04"),
    (V["VC-G4"]["v0_0.09"]["k_var"], "24.822695"),
    *zip(V["VC-G4"]["v0_0.09"]["k_vol"], ("24.769330", "24.032405", "22.307794", "20.493672")),
    *zip(V["VC-G4"]["T_0.25"]["k_vol"], ("19.963637", "19.433221", "18.036069", "16.472952")),
    *zip(V["VC-G4"]["kappa_1"]["k_vol"], ("18.567912", "16.145631")),
    (V["VC-G5"]["limit"], "5.9493"),
    (V["VC-G5"]["gap_over_xi2"][2], "5.93794"),
    *zip(V["VC-G5"]["gap_over_xi2"][:3], ("5.764", "5.904", "5.938")),
    *zip(V["VC-G6"]["ratio"], ("0.9881702533", "0.9960397751", "0.9990084310")),
    *zip(V["VC-G6"]["bl_2sigma4_over_N"], ("19.761905", "19.920635", "19.980159")),
    (V["VC-G6"]["k_vol_discrete"][2], "19.980169"),
    *zip(V["VC-G8"]["atm_iv_volpts"], ("19.153792", "17.481919", "15.847032")),
    *zip(np.subtract(V["VC-G8"]["k_vol"], V["VC-G8"]["atm_iv_volpts"]), ("0.0084", "0.0257", "0.0443")),
    (V["VC-G9"]["cap_value_c0.25"][1], "6.1099313e-4"), (V["VC-G9"]["cap_value_c0.25"][2], "3.5433995e-3"),
    (V["VC-G9"]["cap_value_c0.25_var_pts"][2], "35.4340"), (V["VC-G9"]["e_min_c0.25_xi1.2"], "0.036456600477"),
    *zip(V["VC-G9"]["e_min_c0.04"], ("0.030647436786", "0.023757432184", "0.019206900881")),
])
def test_contract_printed_digits_agree_with_the_stored_values(value, printed):
    _printed(value, printed)


def test_contract_printed_vc_g5_xi_0025_value_is_truncated_not_rounded():
    """VC-G5 prints gap/ξ² 5.94647 at ξ .025; the value is 5.9464786 (the reader printed 5.94648), so the
    printed digit is a truncation: it agrees to 1e-5, far inside VC-G5's own 1% tolerance."""
    _printed(V["VC-G5"]["gap_over_xi2"][3], "5.94647", slack=5e-6)


def test_contract_printed_small_cap_value_agrees_within_f12():
    """VC-G9 ξ .4: printed 3.3215396e-7; values < 1e-6 carry ≈ 5e-15 absolute error (Appendix C F12)."""
    _printed(V["VC-G9"]["cap_value_c0.25"][0], "3.3215396e-7", slack=1e-13)


def test_vc_g7_documentation_reader_values_agree_with_the_exact_k_vol():
    zmax = bonferroni_z(6, 0.01)
    doc = G["VC-G7"].values["documentation"]["reader_k_vol_cv"]
    for xi in (0.4, 0.8, 1.2):
        exact = V["VC-G1"]["k_vol"][O.VC_G1_XI.index(xi)]
        for est, se in doc[xi]:
            assert abs(est - exact) / se <= zmax, (xi, est, se, exact)
