"""Self-test of the Phase 8 Heston (1993) oracle ``dlab.tests._p8_oracle.heston93`` (contract §1.4, G0-heston93).

The oracle is the golden source of B4 (``models.heston`` appends, ``viz.heston93``, the ``heston1993`` notebook), so
it is validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; ``_helpers``, ``_p5_oracle`` …
   ``_p7_oracle`` and ``oracles`` would be allowed, none is used by the module itself);
2. the contract §1.4 rows of this domain: own CF vs ``_p7_oracle.heston.cf_closed`` at five complex z, τ .5
   (rtol 1e-12); Lewis prices vs ``oracles.heston_lewis`` at the G-H93-PRICES strikes (rtol 1e-10); contour-FFT κ2
   vs the integrated-variance closed form at ρ 0, ±.5 (rtol 1e-11); GL density vs quad at x ∈ {−.2, 0, .2}
   (atol 1e-10);
3. further second methods: Var∫v and E∫v vs the P7 oracle, Cov(∫v, v_T) closed form vs quad, the ξ = 0 branch vs
   scipy.stats.norm, the GL Lewis pricer vs quad on the Fig 2 grid, the Gil-Pelaez CDF vs the integrated density,
   radius stability (H93-G3), HP-12 ratio, HP-34 wide vs plotting grid, the payoff integral vs Lewis;
4. the golden index: every Appendix A id of this domain (H93-G1 … H93-G11) is present with a provenance label and
   its ERRATA ids exist in specs/ERRATA.md; every stored value is recomputed (rtol 1e-11 unless stated per id); the
   contract's printed digits are documentation, compared at their printed precision only, and the two places where
   they are not the oracle's quantity (H93-G8 tails, H93-G10 "peaks") are pinned to their reader recipe.

Sources: Phase 8 interface contract §0.3 H93-1 … H93-5, §1.4, §5.2, Appendix A, Appendix B; ERRATA HP-03, HP-05,
HP-06, HP-08, HP-11, HP-12, HP-24, HP-25, HP-34.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys
from collections.abc import Mapping

import numpy as np
import pytest
from scipy import stats

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as P7
from dlab.tests._p8_oracle import heston93 as O
from dlab.tests.oracles.heston_lewis import heston_call_lewis

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
T = O.MARKET["T"]
S0 = O.MARKET["S"]


def _par(case: str) -> tuple:
    p = O.case_params(case)
    return tuple(p[k] for k in O.PARAM_NAMES)


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB_PREFIXES = ("dlab.tests._helpers", "dlab.tests._p5_oracle", "dlab.tests._p6_oracle",
                         "dlab.tests._p7_oracle", "dlab.tests.oracles")


def _imports(source: str) -> set[str]:
    """Imported module names; ``from dlab.x import y`` records dlab.x.y; relative and dynamic imports are
    recorded as such."""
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
        if any(name == a or name.startswith(a + ".") for a in ALLOWED_DLAB_PREFIXES):
            continue
        if top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_relative_and_dynamic_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.models import heston\n"
           "from . import x\nimport dlab.vol\nfrom dlab.tests._p7_oracle import heston\n"
           "from dlab.tests.oracles import heston_lewis\nimport pandas\nimport importlib\n"
           "m = importlib.import_module('dlab.vol')\nfrom dlab.tests._p8_oracle import bachelier\n")
    assert _bad_imports(src) == [".", "<dynamic import>", "dlab.models.heston", "dlab.tests._p8_oracle.bachelier",
                                 "dlab.vol", "pandas"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert not _bad_imports(src), f"heston93 oracle imports {_bad_imports(src)}"
    assert not any(n.startswith("dlab") for n in _imports(src))


def test_oracle_never_uses_the_library_cf_name():
    """H93-1 / §1.4: the paper-form CF is the oracle's own: no name or attribute ``_log_cf_x`` in its code."""
    tree = ast.parse(pathlib.Path(O.__file__).read_text(encoding="utf-8"))
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "_log_cf_x" not in names


# --------------------------------------------------------------------------------------------- #
# 2. contract §1.4 rows
# --------------------------------------------------------------------------------------------- #
Z5 = (0.3 + 0.0j, 3.0 - 0.5j, 17.0 - 0.5j, 1.0 - 1.0j, -2.5 + 0.2j)


@pytest.mark.parametrize("case", ["rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4"])
def test_own_cf_matches_the_p7_closed_form(case):
    """§1.4 row: own paper-form CF vs ``_p7_oracle.heston.cf_closed`` at five complex z, τ .5, rtol 1e-12."""
    mine = O.cf_forward(np.array(Z5), T, O.case_params(case))
    ref = P7.cf_closed(np.array(Z5), T, *_par(case))
    assert np.all(np.abs(mine - ref) <= 1e-12 * np.abs(ref)), (mine, ref)


def test_cf_basic_identities():
    """φ(0) = 1; φ(−i) = E[S_T/F] = 1 (martingale); φ(−u*) = conj φ(u); the log-return CF carries e^{iu(r−q)T}."""
    for case in ("rho-0.5", "xi0.4", "xi0"):
        p = O.case_params(case)
        assert_close(abs(complex(O.cf_forward(0.0, T, p)) - 1.0), 0.0, atol=1e-15, label="phi(0)")
        assert_close(abs(complex(O.cf_forward(-1j, T, p)) - 1.0), 0.0, atol=1e-13, label="phi(-i)")
        u = 2.3 - 0.4j
        a = complex(O.cf_forward(u, T, p))
        b = complex(O.cf_forward(-np.conj(u), T, p))
        assert_close(abs(a - np.conj(b)), 0.0, atol=1e-15, label="conjugate symmetry")
        x = complex(O.cf_log_return(u, T, p, r=0.03, q=0.01))
        assert_close(abs(x - np.exp(1j * u * 0.02 * T) * a), 0.0, atol=1e-15, label="log-return shift")


@pytest.mark.parametrize("case", ["rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4"])
def test_lewis_prices_match_the_repository_lewis_oracle(case):
    """§1.4 row: Lewis quad prices vs ``oracles.heston_lewis`` at K 90 / 100 / 110 (G-H93-PRICES), rtol 1e-10."""
    ref = np.asarray(heston_call_lewis(S0, np.array(O.STRIKES), T, 0.0, 0.0, *_par(case)), dtype=float)
    mine = np.array([O.lewis_call_quad(S0, K, T, 0.0, 0.0, O.case_params(case)) for K in O.STRIKES])
    assert_close(mine, ref, rtol=1e-10, label=case)


@pytest.mark.parametrize("case", ["rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4"])
def test_contour_fft_kappa2_equals_the_integrated_variance_closed_form(case):
    """§1.4 row: κ2 by the Cauchy FFT = E∫v + Var∫v/4 − ρ Cov(∫v, ∫√v dW_v), rtol 1e-11 (HP-05); κ1 = −E∫v/2."""
    p = O.case_params(case)
    kap = O.cumulants(T, p)
    assert_close(kap[1], O.kappa2_closed_form(T, p), rtol=1e-11, label="kappa2")
    assert_close(kap[0], -0.5 * O.int_var_mean(p["kappa"], p["theta"], p["v0"], T), rtol=1e-12, label="kappa1")


@pytest.mark.parametrize("case", ["rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4"])
def test_gl_density_matches_quad(case):
    """§1.4 row: composite-GL density vs scalar quad at x ∈ {−.2, 0, .2}, atol 1e-10."""
    p = O.case_params(case)
    xs = (-0.2, 0.0, 0.2)
    ref = np.array([O.density_quad(x, T, p) for x in xs])
    assert_close(O.density_gl(np.array(xs), T, p), ref, atol=1e-10, label=case)


# --------------------------------------------------------------------------------------------- #
# 3. further second methods and identities
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("cell", [(2.0, 0.01, 0.1, 0.01, 0.5), (2.0, 0.01, 0.4, 0.02, 0.5),
                                  (1.0, 0.04, 0.8, 0.02, 2.0)])
def test_integrated_variance_moments_against_the_p7_oracle_and_quad(cell):
    kappa, theta, xi, v0, TT = cell
    assert_close(O.int_var_mean(kappa, theta, v0, TT), P7.int_var_mean(kappa, theta, v0, TT), rtol=1e-14,
                 label="E int v")
    assert_close(O.int_var_var(kappa, theta, xi, v0, TT), P7.int_var_var_by_integral(kappa, theta, xi, v0, TT),
                 rtol=1e-12, label="Var int v")
    assert_close(O.cov_int_var_vT(kappa, theta, xi, v0, TT),
                 O.cov_int_var_vT_by_integral(kappa, theta, xi, v0, TT), rtol=1e-12, label="Cov(int v, v_T)")


def test_martingale_covariance_reduces_to_the_v0_equals_theta_form():
    """HP-05: at v0 = θ, Cov(∫v, ∫√v dW_v) = ξθ/κ [T − (1 − e^{−κT})/κ]."""
    for xi in (0.1, 0.2, 0.4):
        assert_close(O.cov_int_var_martingale(2.0, 0.01, xi, 0.01, T),
                     O.cov_int_var_martingale_v0_eq_theta(2.0, 0.01, xi, T), rtol=1e-12, label=f"xi {xi}")


def test_xi_zero_branch_is_exactly_gaussian():
    """HP-24: ξ = 0 gives x ~ N(−v̄T/2, v̄T) = N(−0.0025, 0.005); cumulants, density, CDF, standardized density."""
    p = O.case_params("xi0")
    kap = O.cumulants(T, p)
    assert_close(kap, [-0.0025, 0.005, 0.0, 0.0], atol=1e-17, label="cumulants")
    x = np.linspace(-0.3, 0.3, 13)
    ref = stats.norm.pdf(x, -0.0025, math.sqrt(0.005))
    assert_close(O.density_xi0(x, T, p), ref, rtol=1e-13, label="closed density")
    assert_close(O.density_gl(x, T, p), ref, atol=1e-10, label="GL inversion of the Gaussian CF")
    assert_close(O.cdf_gl(x, T, p), stats.norm.cdf(x, -0.0025, math.sqrt(0.005)), atol=1e-10, label="cdf")
    z = np.linspace(-4.5, 4.5, 19)
    assert_close(O.standardized_density(z, T, p), stats.norm.pdf(z), rtol=1e-13, label="standardized")


@pytest.mark.parametrize("case", ["rho-0.5", "rho+0.5", "xi0.2"])
def test_gl_lewis_matches_quad_lewis_on_the_fig2_grid(case):
    S = np.array(O.FIG_S_GRID[::14])
    p = O.case_params(case)
    ref = np.array([O.lewis_call_quad(s, 100.0, T, 0.0, 0.0, p) for s in S])
    assert_close(O.lewis_call_gl(S, 100.0, T, 0.0, 0.0, p), ref, atol=1e-11 * S0, label=case)


def test_bs_and_implied_vol_round_trip():
    for K in (80.0, 100.0, 125.0):
        c = float(O.bs_call(S0, K, T, 0.02, 0.01, 0.23))
        assert_close(O.bs_implied_vol(c, S0, K, T, 0.02, 0.01), 0.23, rtol=1e-12, label=f"K {K}")
    # matched-vol identity: BS ATM forward ≈ S·sd/√(2π) to leading order
    assert_close(float(O.bs_call(S0, S0, T, 0.0, 0.0, 0.1)), S0 * (2 * stats.norm.cdf(0.05 * math.sqrt(T)) - 1),
                 rtol=1e-14, label="ATM BS closed form")


@pytest.mark.parametrize("case", ["rho-0.5", "rho+0.5"])
def test_gil_pelaez_cdf_matches_the_integrated_density(case):
    """The Fig 1 tail reference: CDF(a) vs ∫_{−1.5}^{a} p (GL panels on the GL density), atol 1e-10."""
    p = O.case_params(case)
    gx, gw = np.polynomial.legendre.leggauss(32)
    for a in (-0.2, 0.15):
        edges = np.linspace(-1.5, a, 21)
        mid, half = 0.5 * (edges[1:] + edges[:-1]), 0.5 * (edges[1:] - edges[:-1])
        x = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
        w = (half[:, None] * gw[None, :]).ravel()
        integral = float(np.sum(O.density_gl(x, T, p) * w))
        assert_close(float(O.cdf_gl(np.array([a]), T, p)[0]), integral, atol=1e-10, label=f"{case} a {a}")


def test_contour_radius_stability_h93_g3():
    """H93-G3 on the oracle itself: radius .25 / 1 vs .5 changes κ2 by < 1e-12 rel and κ4 by < 1e-7 rel.

    The contract's "κ2 < 1e-15 rel" is below double roundoff at radius .25 (FFT noise ~eps·|K|/r²): measured
    1.7e-13 (ρ −.5) and 1.9e-13 (ρ 0) here; at radius 1 the change is 3e-15 / 2.2e-14."""
    for case in ("rho-0.5", "rho0", "xi0.4"):
        k = {r: O.cumulants(T, O.case_params(case), radius=r) for r in (0.25, 0.5, 1.0)}
        for r in (0.25, 1.0):
            assert abs(k[r][1] / k[0.5][1] - 1.0) < 1e-12, (case, r)
            assert abs(k[r][3] / k[0.5][3] - 1.0) < 1e-7, (case, r)


def test_hp12_excess_kurtosis_scales_with_xi_squared():
    """HP-12: excess kurtosis ratio ξ .2 / .1 = 4.003 (CF) vs leading order 3Var∫v/(E∫v)² (exactly ∝ ξ²)."""
    ek = {c: O.cumulant_stats(O.cumulants(T, O.case_params(c)))["excess_kurtosis"] for c in ("rho0", "xi0.2")}
    assert_close(ek["xi0.2"] / ek["rho0"], 4.003, atol=5e-4, label="CF ratio")
    lead = {c: O.leading_excess_kurtosis(T, O.case_params(c)) for c in ("rho0", "xi0.2")}
    assert_close(lead["xi0.2"] / lead["rho0"], 4.0, rtol=1e-13, label="leading order")
    assert_close(lead["rho0"], ek["rho0"], rtol=2e-3, label="leading order vs CF")


def test_hp34_plotting_grid_is_short_and_the_wide_grid_is_not():
    """HP-34: ξ .4 mass 0.99998 on [−.6, .6] but 1 to 1e-10 on [−2.5, 2.5]; moments equal κ1, κ2 on the wide grid."""
    p = O.case_params("xi0.4")
    kap = O.cumulants(T, p)
    narrow = O.trapezoid_moments(T, p, 0.6, n=601)
    assert_close(narrow["mass"], 0.99998, atol=5e-7, label="plotting-grid mass")
    assert narrow["variance"] < kap[1] * (1 - 1e-3)
    wide = O.trapezoid_moments(T, p, 2.5, n=601)
    assert_close(wide["mass"], 1.0, atol=1e-10, label="wide mass")
    assert_close(wide["mean"], kap[0], rtol=1e-9, label="wide mean")
    assert_close(wide["variance"], kap[1], rtol=1e-9, label="wide variance")


def test_payoff_integral_of_the_density_reproduces_lewis():
    """H93-G6 on one case (the full set is recomputed in the slow golden test): rtol 1e-8."""
    p = O.case_params("rho-0.5")
    assert_close(O.call_from_density(S0, 100.0, T, 0.0, 0.0, p), O.lewis_call_quad(S0, 100.0, T, 0.0, 0.0, p),
                 rtol=1e-8, label="payoff integral")


def test_input_checks():
    with pytest.raises(ValueError, match="case"):
        O.case_params("rho0.9")
    with pytest.raises(ValueError, match="kappa"):
        O.cf_forward(1.0, T, {**O.TABLE1, "kappa": float("inf")})
    with pytest.raises(ValueError, match="xi"):
        O.cf_forward(1.0, T, {**O.TABLE1, "xi": True})
    with pytest.raises(ValueError):
        O.cumulants(T, O.TABLE1, n=0)


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
EXPECTED_IDS = tuple(f"H93-G{i}" for i in range(1, 12))
LABELS = {"spec-check", "own", "errata-fix", "stability", "derived"}


def test_every_appendix_a_id_is_indexed_with_a_label():
    assert O.APPENDIX_A_IDS == EXPECTED_IDS
    assert tuple(G) == EXPECTED_IDS
    assert set(O.RECOMPUTABLE) == set(EXPECTED_IDS)
    for gid, g in G.items():
        assert g.label in LABELS, gid
        assert g.where.startswith("§5.2 " + gid), gid
        assert "documentation" in g.values, gid


def test_golden_errata_ids_exist_in_the_register():
    errata = REPO / "specs" / "ERRATA.md"
    if not errata.is_file():                                       # pragma: no cover
        pytest.skip("specs/ERRATA.md is not next to the source tree (installed copy)")
    known = set(re.findall(r"\*\*([A-Z]{2}-\d{2})\*\*", errata.read_text(encoding="utf-8")))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not any(missing.values()), missing
    assert all(g.errata for g in G.values())


def _compare(stored, fresh, path, rtol, atol, special):
    if isinstance(stored, Mapping):
        assert set(stored) - {"documentation"} == set(fresh), path
        for k in fresh:
            _compare(stored[k], fresh[k], f"{path}/{k}", rtol, atol, special)
    elif isinstance(stored, str):
        assert stored == fresh, path
    elif isinstance(stored, (tuple, list)) and stored and isinstance(stored[0], (tuple, list, str, Mapping)):
        assert len(stored) == len(fresh), path
        for i, (a, b) in enumerate(zip(stored, fresh)):
            _compare(a, b, f"{path}[{i}]", rtol, atol, special)
    else:
        hits = [special[k] for k in path.split("/") if k in special]
        r, a = hits[-1] if hits else (rtol, atol)
        assert_close(np.asarray(fresh, dtype=float), np.asarray(stored, dtype=float), rtol=r, atol=a, label=path)


#: per-id (rtol, atol, {path key: (rtol, atol)}): roundoff-level quantities get an absolute floor
TOL = {
    "H93-G1": (1e-11, 0.0, {}),
    # kappa sensitivities by central differences of FFT cumulants: Linux CI 3.1e-10 relative
    "H93-G2": (1e-9, 1e-16, {}),
    # n!/r^n amplifies FFT roundoff (numpy builds differ): κ4 at r .25 carries ~1e-11 relative noise
    "H93-G3": (1e-7, 1e-17, {}),  # Linux CI: 9.0e-9 relative on kappa4 at r .25
    "H93-G4": (1e-11, 1e-14, {}),
    "H93-G5": (1e-11, 1e-14, {}),
    "H93-G6": (1e-11, 0.0, {}),
    "H93-G7": (1e-11, 0.0, {}),
    "H93-G8": (1e-11, 1e-14, {}),
    # G9 / G11: Heston (Lewis GL sum, a BLAS matrix-vector product) minus BS, ~0.01-0.13 from prices ~3: the
    # kernel's summation order moves it by a few hundred eps (6.7e-13 on numpy 1.26 OpenBLAS "Prescott", Xeon 8573C)
    "H93-G9": (1e-11, 3e-12, {}),
    # the bounded-Brent mode location is good to its xatol (1e-10); the peak value is flat there
    # Linux numpy 1.26 floor: the mode location differs by 1.35e-8 (Brent stops within its xatol on a flat peak)
    "H93-G10": (1e-11, 1e-15, {"mode_and_peak": (1e-11, 5e-8)}),
    "H93-G11": (1e-11, 3e-12, {}),
}
SLOW_IDS = ("H93-G5", "H93-G6")


@pytest.mark.parametrize("gid", [g for g in EXPECTED_IDS if g not in SLOW_IDS])
def test_stored_values_equal_recomputation(gid):
    rtol, atol, special = TOL[gid]
    _compare(dict(G[gid].values), O.recompute_golden(gid), gid, rtol, atol, special)


@pytest.mark.slow
@pytest.mark.parametrize("gid", SLOW_IDS)
def test_stored_values_equal_recomputation_slow(gid):
    rtol, atol, special = TOL[gid]
    _compare(dict(G[gid].values), O.recompute_golden(gid), gid, rtol, atol, special)


def test_stored_values_equal_recomputation_reduced_g5_g6():
    """Non-slow twin of the H93-G5 / H93-G6 recomputation (one cell each)."""
    v5 = G["H93-G5"].values["rho-0.5_L1.5"]
    fresh = O.trapezoid_moments(T, O.case_params("rho-0.5"), 1.5)
    for k in ("mass", "mean", "variance"):
        assert_close(fresh[k], v5[k], rtol=1e-11, label=k)
    v6 = G["H93-G6"].values["rho0"]
    assert_close(O.call_from_density(S0, 100.0, T, 0.0, 0.0, O.case_params("rho0")), v6["from_density"],
                 rtol=1e-11, label="G6 rho0")


# printed contract digits (documentation): compared at their printed precision only
def test_printed_prices_cumulants_and_densities_h93_g1_g2_g4():
    doc1 = G["H93-G1"].values["documentation"]["contract"]
    for case, vals in doc1.items():
        assert_close(G["H93-G1"].values[case], vals, atol=6e-11, label=f"G1 {case}")
    v2, doc2 = G["H93-G2"].values, G["H93-G2"].values["documentation"]
    for i, case in enumerate(O.G2_CASES):
        assert_close(v2[case]["kappa"][0], doc2["contract_kappa1"], atol=1e-15, label="kappa1")
        assert_close(v2[case]["kappa"][1], doc2["contract_kappa2"][case], atol=6e-14, label=f"kappa2 {case}")
        assert_close(v2[case]["skewness"], doc2["contract_skewness"][i], atol=6e-7, label=f"skew {case}")
        assert_close(v2[case]["excess_kurtosis"], doc2["contract_excess_kurtosis"][i], atol=6e-7, label=case)
    assert_close(v2["xi_ratio_excess_kurtosis_0.2_over_0.1"], doc2["contract_xi_ratio"], atol=6e-4, label="ratio")
    doc4 = G["H93-G4"].values["documentation"]
    for case, vals in doc4["contract"].items():
        assert_close(G["H93-G4"].values[case], vals, atol=6e-11, label=f"G4 {case}")
    assert_close(G["H93-G4"].values["xi0_p0"], doc4["contract_xi0_p0"], atol=6e-13, label="xi0 p(0)")


def test_printed_anchors_h93_g7():
    v, doc = G["H93-G7"].values, G["H93-G7"].values["documentation"]
    for i, case in enumerate(O.ANCHOR_CASES):
        a = v["anchors"][case]
        assert_close(a["sd_percent"], doc["contract_sd_percent"][i], atol=6e-7, label=f"sd {case}")
        assert_close(a["bs_matched_atm"], doc["contract_bs_matched_atm"][i], atol=6e-9, label=f"bs {case}")
        assert_close(a["heston_atm"], doc["contract_heston_atm"][i], atol=6e-9, label=f"heston {case}")
    assert_close(v["negative_control"], doc["contract_negative_control"], atol=6e-7, label="negative control")
    assert {c: tuple(s) for c, s in v["captions"].items()} == {c: tuple(s) for c, s in doc["captions"].items()}


def test_printed_figure_features_h93_g9_g11():
    for gid in ("H93-G9",):
        for case, d in G[gid].values["documentation"]["contract"].items():
            v = G[gid].values[case]
            for k in ("min", "max", "atm"):
                assert_close(v[k], d[k], atol=6e-7, label=f"{case} {k}")
            assert_close([v["argmin_S"], v["argmax_S"]], [d["argmin_S"], d["argmax_S"]], atol=1e-12, label=case)
            assert_close(v["sign_changes"][0], d["sign_change"], atol=1e-12, label=case)
            assert len(v["sign_changes"]) == 1
            assert 0.08 <= max(abs(v["min"]), abs(v["max"])) <= 0.15
    d11 = G["H93-G11"].values["documentation"]["contract"]
    for case in O.FIG4_CASES:
        v = G["H93-G11"].values[case]
        assert_close(v["atm"], d11[case]["atm_min"], atol=6e-7, label=case)
        assert_close(v["min"], v["atm"], atol=1e-15, label="min at the money")
        assert_close(v["right_wing_max"], d11[case]["right_wing_max"], atol=6e-7, label=case)
        assert_close(v["right_wing_argmax_S"], d11["right_wing_argmax_S"], atol=1e-12, label=case)
        assert_close(np.array(v["sign_changes"]), np.array(d11["sign_changes"]), atol=1e-12, label=case)
        assert f"{G['H93-G11'].values['matched_sd_percent'][case]:.2f}" == d11["matched_sd_rounds_to"]


def test_printed_fig3_values_are_the_density_at_z0_and_ivs_h93_g10():
    """The contract's Fig 3 'standardized peak' digits are sd·p at z = 0 (not at the mode); IVs and symmetry."""
    v, doc = G["H93-G10"].values, G["H93-G10"].values["documentation"]
    z0 = [v["standardized_at_z0"][c] for c in O.FIG3_CASES]
    assert_close(z0, doc["contract_peaks"], atol=6e-7, label="sd p(z 0)")
    modes = [v["mode_and_peak"][c][1] for c in O.FIG3_CASES]
    assert modes[2] - z0[2] > 5e-4                                   # the mode value is distinguishable
    for i, k in enumerate(O.IV_SYMMETRY_K):
        plus, minus = v["iv_symmetry_xi0.4"][str(k)]
        assert_close(plus, minus, atol=1e-10, label=f"symmetry k {k}")
        assert_close(plus, doc["contract_iv"][i], atol=6e-13, label=f"iv k {k}")


def test_printed_fig1_values_h93_g8():
    """z 0 / z −4 digits of the standardized Fig 1 densities match at their printed precision."""
    v, doc = G["H93-G8"].values, G["H93-G8"].values["documentation"]
    for i, case in enumerate(O.FIG1_CASES):
        assert_close(v[case]["standardized_at_z"][1], doc["contract_standardized_z0"][i], atol=6e-6, label=case)
    assert_close(v["rho-0.5"]["standardized_at_z"][0], doc["contract_standardized_zm4"]["rho-0.5"], atol=6e-8,
                 label="z -4 rho -.5")
    assert_close(v["rho+0.5"]["standardized_at_z"][0], doc["contract_standardized_zm4"]["rho+0.5"], atol=6e-8,
                 label="z -4 rho +.5")


def _reader_tail_recipe(cases):
    """The printed tail masses are the reader's rectangle sums on the plotting grid (indicator cut on
    linspace(−.6, .6, 4801)); reproduced here; they differ from the exact Gil-Pelaez tails by < 6e-3 rel (measured
    up to 5.0e-3, ρ +.5 left)."""
    doc = G["H93-G8"].values["documentation"]
    xg = np.linspace(-0.6, 0.6, 4801)
    dx = xg[1] - xg[0]
    for case in cases:
        p = O.case_params(case)
        kap = O.cumulants(T, p, n=2)
        z = (xg - kap[0]) / math.sqrt(kap[1])
        left, right = xg[z < -2.5], xg[z > 2.5]                     # only the tail cells enter the sums
        reader = (float(np.sum(O.density_gl(left, T, p)) * dx), float(np.sum(O.density_gl(right, T, p)) * dx))
        assert_close(reader, doc["contract_tails"][case], atol=6e-7, label=f"reader recipe {case}")
        assert_close(G["H93-G8"].values[case]["tail_left_right"], reader, rtol=6e-3, label=f"exact vs reader {case}")


@pytest.mark.slow
def test_reader_tail_recipe_reproduces_the_printed_tails_all_cases():
    """Documentation check only (about 10 s): the exact tails are covered by the H93-G8 recomputation."""
    _reader_tail_recipe(O.FIG1_CASES)
