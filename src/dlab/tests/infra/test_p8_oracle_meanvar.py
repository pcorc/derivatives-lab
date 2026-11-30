"""Self-test of the Phase 8 Markowitz oracle ``dlab.tests._p8_oracle.meanvar`` (sub-gate G0-meanvar).

The oracle is the golden source for B3 (``dlab.meanvar`` and the ``viz.meanvar`` plot data), so it is
validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source);
2. the contract §1.4 rows of this domain: the active-set GMV vs the Cholesky closed form on U4 (interior;
   rtol 1e-12) and the active-set corners vs the U4 table (E, V, x; atol 1e-12);
3. a second, independent method for every function family: KKT residuals of every exact point, the MK-25
   false success flagged by the KKT calculator, Dirichlet clouds (any long-only draw bounds the GMV),
   normalized SLSQP at ftol 1e-15, ``numpy.linalg.solve`` vs the Cholesky solves, dense grids for the
   two-asset forms, the unconstrained 3-asset frontier for X̄ and the tangency points, the 2 × 2 eigenvalue
   closed form, the footnote-12 formula, ``scipy.stats.skew`` / ``moment``, explicit k = 2 compounding;
4. the golden index: every id of this domain is present with a provenance label, its ERRATA ids exist in
   specs/ERRATA.md, every deterministic constant is recomputed from the oracle (stored on numpy 2.5.5 /
   scipy 1.18.1; cross-venv rule rtol 1e-11, atol 1e-13 on values that are zero in exact arithmetic), and
   the contract's printed digits agree at their own printed precision (they are documentation).

Measured runtimes (this laptop under load): the whole file ≈ 3.3 s (numpy 2.5.5) / 3.5 s (numpy 1.26.4), the
slowest non-slow test ≈ 0.45 s (N = 12 enumeration); slow (contract MV-G10 marks the full sweep slow): the
40 × 23 SLSQP sweep ≈ 1.6–2.4 s.

Sources: Phase 8 interface contract §1.4, §0.3 MV3 / MV4 / MV5, §4.2, Appendix A, Appendix B; ERRATA MK-01 …
MK-06, MK-10 … MK-18, MK-20 … MK-22, MK-24, MK-25.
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

from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS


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


def _bad_imports(source: str) -> list[str]:
    bad = []
    for name in _imports(source):
        top = name.split(".")[0]
        if any(name == p or name.startswith(p + ".") for p in ALLOWED_DLAB_PREFIXES):
            continue
        if top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_relative_and_third_party_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import optimize\nimport dlab\n"
           "from dlab.meanvar import solvers\nfrom . import bachelier\nimport pandas\nimport cvxpy\n"
           "def f():\n    from dlab.econometrics import covariance\n")
    assert _bad_imports(src) == [".", "cvxpy", "dlab", "dlab.econometrics", "dlab.meanvar", "pandas"]
    assert _bad_imports("from dlab.tests._helpers import assert_close\n"
                        "from dlab.tests._p7_oracle import heston\n") == []
    assert _bad_imports("import dlab.tests._helpersX\n") == ["dlab.tests._helpersX"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert _bad_imports(src) == []
    assert not any(m.startswith("dlab") for m in _imports(src))


def test_package_init_has_a_docstring_and_no_imports():
    init = pathlib.Path(O.__file__).with_name("__init__.py").read_text(encoding="utf-8")
    tree = ast.parse(init)
    assert ast.get_docstring(tree)
    assert not _imports(init)


def test_public_names_exist():
    for name in O.__all__:
        assert hasattr(O, name), name


# --------------------------------------------------------------------------------------------- #
# 2. contract §1.4 rows
# --------------------------------------------------------------------------------------------- #
def test_row_active_set_gmv_equals_the_cholesky_closed_form_on_u4():
    mu, S = O.universe("U4")
    x, V, sup = O.gmv_enumeration(S)
    d = O.analytic_abcd(mu, S)
    assert sup == (0, 1, 2, 3)                                           # interior: unconstrained = long-only
    assert_close(x, d["x_gmv"], rtol=1e-12, label="x")
    assert_close(V, d["V_gmv"], rtol=1e-12, label="V = 1/A")
    assert_close(float(x @ mu), d["E_gmv"], rtol=1e-12, label="E = B/A")
    # a third method: numpy's general solve of Σy = 1 (no Cholesky)
    y = np.linalg.solve(S, np.ones(4))
    assert_close(x, y / y.sum(), rtol=1e-12, label="solve")


# contract §4.2 MV-G8 table (printed to 12 significant digits; documentation, compared at atol 1e-12)
U4_TABLE = (
    (0.0705943630549, 0.0112205765431, (0.65222733981, 0.215486167764, 0.099180492339, 0.033106000086)),
    (0.109828276197, 0.0367448316848, (0.0, 0.209089514208, 0.323908269758, 0.467002216034)),
    (31 / 259, 0.0523934944321, (0.0, 0.0, 89 / 259, 170 / 259)),
    (0.13, 0.0784, (0.0, 0.0, 0.0, 1.0)),
)


def test_row_active_set_corners_match_the_u4_table():
    mu, S = O.universe("U4")
    c = O.exact_corners(mu, S)
    assert len(c["E"]) == len(U4_TABLE)
    for k, (E, V, x) in enumerate(U4_TABLE):
        assert_close(c["E"][k], E, atol=1e-12, label=f"E[{k}]")
        assert_close(c["V"][k], V, atol=1e-12, label=f"V[{k}]")
        assert_close(c["x"][k], np.array(x), atol=1e-12, label=f"x[{k}]")
    assert c["supports"] == ((0, 1, 2, 3), (1, 2, 3), (2, 3))
    # exact rationals of the {3, 4} corner and the vertex
    assert_close(c["E"][2], 31 / 259, atol=1e-15)
    assert_close(c["x"][2], np.array([0.0, 0.0, 89 / 259, 170 / 259]), atol=1e-14)
    assert_close(c["V"][3], 0.28 ** 2, rtol=1e-14)


# --------------------------------------------------------------------------------------------- #
# 3. second methods
# --------------------------------------------------------------------------------------------- #
def _check_exact_point(x, mu, S, E=None, *, tol=1e-11):
    k = O.kkt_residuals(x, mu, S, E)
    assert k["stationarity"] <= tol, k
    assert k["dual_infeasibility"] <= tol, k
    assert k["budget"] <= 1e-13 and k["negativity"] <= 1e-13, k
    if E is not None:
        assert k["target"] <= 1e-11, k
    return k


@pytest.mark.parametrize("name", ["U4", "FIG2", "FIG3", "TIE"])
def test_exact_pieces_satisfy_kkt_on_a_dense_grid(name):
    mu, S = O.universe(name)
    pcs = O.parametric_pieces(mu, S)
    xg, _, _ = O.gmv_enumeration(S)
    _check_exact_point(xg, mu, S)
    for E in np.linspace(mu.min(), mu.max(), 41)[1:-1]:
        x, sup = O.exact_target(mu, S, E, pcs)
        _check_exact_point(x, mu, S, E)
        assert set(np.flatnonzero(x > 1e-12)) <= set(sup)


@pytest.mark.parametrize("name", ["U4", "FIG2", "FIG3", "TIE"])
def test_pieces_cover_the_e_range_and_are_continuous_at_corners(name):
    mu, S = O.universe(name)
    pcs = O.parametric_pieces(mu, S)
    assert_close(pcs[0].lo, mu.min(), atol=1e-12)
    ends = [p.hi for p in pcs]
    assert_close(max(ends), mu.max(), atol=1e-12)
    for left, right in zip(pcs[:-1], pcs[1:]):
        assert_close(right.lo, left.hi, atol=1e-12, label="contiguous")
        xl = left.a + left.b * left.hi
        xr = right.a + right.b * right.lo
        assert_close(xl, xr, atol=1e-11, label="continuous")


@pytest.mark.parametrize("name", ["U4", "FIG2", "FIG3"])
def test_efficient_frontier_is_strictly_increasing_and_convex(name):
    """MK-07 / MK-21: V strictly increasing on (E_GMV, max μ] for PD Σ; second divided differences ≥ 0 on a
    non-uniform grid that includes the corners."""
    mu, S = O.universe(name)
    c = O.exact_corners(mu, S)
    pcs = O.parametric_pieces(mu, S)
    grid = np.unique(np.r_[np.linspace(c["E"][0], c["E"][-1], 37), np.array(c["E"])])
    V = np.array([float(x @ S @ x) for x in (O.exact_target(mu, S, E, pcs)[0] for E in grid)])
    assert np.all(np.diff(V) > 0)
    slopes = np.diff(V) / np.diff(grid)
    assert np.all(np.diff(slopes) >= -1e-10 * np.abs(slopes).max())


def test_interior_piece_is_the_analytic_parabola_and_each_piece_is_one_parabola():
    mu, S = O.universe("U4")
    for p in O.efficient_pieces(mu, S):
        E = np.linspace(p.lo, p.hi, 7)
        V = np.array([float((p.a + p.b * e) @ S @ (p.a + p.b * e)) for e in E])
        coef = np.polyfit(E, V, 2)
        assert np.abs(np.polyval(coef, E) - V).max() <= 1e-12 * V.max()
        if p.support == (0, 1, 2, 3):
            assert_close(V, O.analytic_variance(mu, S, E), rtol=1e-12, label="analytic V(E)")


@pytest.mark.parametrize("name", ["U4", "FIG3", "TIE"])
def test_gmv_lower_bounds_a_dirichlet_cloud(name):
    mu, S = O.universe(name)
    _, V, _ = O.gmv_enumeration(S)
    cloud = O.dirichlet_variances(S, 10_000, seed=20261130)
    assert cloud.shape == (10_000,)
    assert np.all(V <= cloud * (1 + 1e-12))
    assert cloud.min() <= V * 1.2            # the cloud does reach near the minimum (not vacuous)


def test_exact_points_agree_with_tight_normalized_slsqp():
    """An independent numerical method (scipy SLSQP, normalized, ftol 1e-15) on interior targets of U4 and
    the GMV of FIG3 (boundary support). Bands are SLSQP accuracy, not oracle accuracy."""
    mu, S = O.universe("U4")
    pcs = O.parametric_pieces(mu, S)
    for E in (0.075, 0.09, 0.105, 0.115, 0.125):
        x_ex, _ = O.exact_target(mu, S, E, pcs)
        x, _ = O.slsqp_reference(mu, S, E, ftol=1e-15)
        assert np.abs(x - x_ex).max() <= 1e-5, E
        assert abs(x @ S @ x - x_ex @ S @ x_ex) <= 1e-9 * (x_ex @ S @ x_ex), E
    mu3, S3 = O.universe("FIG3")
    xg, Vg, sup = O.gmv_enumeration(S3)
    x, _ = O.slsqp_reference(mu3, S3, None, ftol=1e-15)
    assert sup == (0, 1)
    assert np.abs(x - xg).max() <= 1e-5 and abs(x @ S3 @ x - Vg) <= 1e-9 * Vg


def test_mk25_tie_endpoint_is_the_restricted_gmv_and_the_kkt_calculator_flags_the_false_success():
    mu, S = O.universe("TIE")
    ep = O.max_e_endpoint(mu, S)
    # closed form of the 2-asset restricted GMV: w = (σ22 − σ12)/(σ11 + σ22 − 2σ12) = 1/2 by symmetry
    w = (S[1, 1] - S[0, 1]) / (S[0, 0] + S[1, 1] - 2 * S[0, 1])
    assert_close(ep["x"], np.array([w, 1 - w, 0.0]), atol=1e-15)
    assert_close(ep["V"], 0.021, rtol=1e-13)
    assert ep["tie"] and ep["tied"] == (0, 1)
    assert ep["V"] < min(S[0, 0], S[1, 1])                              # better than either tied vertex
    # the exact endpoint satisfies KKT at E = max μ; the scipy 1.18.1 answer does not (MK-25)
    _check_exact_point(ep["x"], mu, S, 0.10, tol=1e-12)
    bad = O.kkt_residuals(O.MK25_FALSE_SUCCESS_X, mu, S, 0.10)
    assert 0.14 < bad["stationarity"] < 0.16
    assert bad["budget"] <= 1e-11 and bad["target"] <= 1e-11            # primal feasible: a "success"
    # the parametric pieces approach the same endpoint from below (continuity)
    pcs = O.parametric_pieces(mu, S)
    last = pcs[-1]
    assert_close(last.hi, 0.10, atol=1e-13)
    assert_close(last.a + last.b * last.hi, ep["x"], atol=1e-11)
    # exact_corners ends at the restricted GMV; a unique argmax gives the vertex
    assert_close(O.exact_corners(mu, S)["x"][-1], ep["x"], atol=1e-15)
    mu4, S4 = O.universe("U4")
    ep4 = O.max_e_endpoint(mu4, S4)
    assert not ep4["tie"] and ep4["tied"] == (3,)
    assert_close(ep4["x"], np.array([0, 0, 0, 1.0]), atol=1e-15)


def test_kkt_residuals_detect_each_violation():
    mu, S = O.universe("U4")
    x, _ = O.exact_target(mu, S, 0.09)
    k = O.kkt_residuals(x, mu, S, 0.09)
    assert k["gamma"] > 0 and len(k["support"]) == 4
    # a feasible but non-optimal point: stationarity (GMV problem)
    xg, _, _ = O.gmv_enumeration(S)
    assert O.kkt_residuals(xg, mu, S)["stationarity"] <= 1e-12
    y = xg + 0.02 * np.array([1.0, -1.0, 0.0, 0.0])
    assert O.kkt_residuals(y, mu, S)["stationarity"] > 1e-3
    # primal violations
    assert_close(O.kkt_residuals(x * 1.01, mu, S, 0.09)["budget"], 0.01, rtol=1e-12)
    assert_close(O.kkt_residuals(x, mu, S, 0.10)["target"], 0.01 / np.ptp(mu), rtol=1e-12)
    z = np.array([1.1, -0.1, 0.0, 0.0])
    assert_close(O.kkt_residuals(z, mu, S)["negativity"], 0.1, rtol=1e-12)
    # dual infeasibility: the best point on support {3, 4} at its E is not optimal when asset 1 should enter
    mu3, S3 = O.universe("FIG2")
    xs = np.array([0.0, 0.6, 0.4])
    E = float(mu3 @ xs)
    k = O.kkt_residuals(xs, mu3, S3, E)
    assert k["stationarity"] <= 1e-12                # two assets, two multipliers: stationary on S
    assert k["dual_infeasibility"] > 1e-3


def test_enumeration_scales_to_n12_within_budget():
    rng = np.random.default_rng(12)
    mu, S = O.random_universe(rng, 12)
    c = O.exact_corners(mu, S)
    for k, x in enumerate(c["x"][:-1]):
        _check_exact_point(x, mu, S, c["E"][k], tol=1e-9)
    assert_close(c["E"][-1], mu.max(), atol=1e-15)


def test_analytic_frontier_identities():
    mu, S = O.universe("U4")
    d = O.analytic_abcd(mu, S)
    # Cholesky solves vs numpy's general solve
    assert_close(d["Si1"], np.linalg.solve(S, np.ones(4)), rtol=1e-12)
    assert_close(d["Sim"], np.linalg.solve(S, mu), rtol=1e-12)
    assert d["D"] > 0
    E0 = d["B"] / d["A"]
    assert_close(O.analytic_variance(mu, S, E0), 1 / d["A"], rtol=1e-12)
    # dV/dE = 2(AE − B)/D vanishes at B/A; symmetry V(E0 + h) = V(E0 − h)
    h = 0.02
    assert_close(O.analytic_variance(mu, S, E0 + h), O.analytic_variance(mu, S, E0 - h), rtol=1e-12)
    for E in (0.05, 0.08, 0.15):
        x = O.analytic_weights(mu, S, E)
        assert_close(x.sum(), 1.0, atol=1e-14)
        assert_close(x @ mu, E, atol=1e-14)
        assert_close(x @ S @ x, O.analytic_variance(mu, S, E), rtol=1e-12)


def test_two_asset_forms_against_a_dense_grid_and_rationals():
    grid = np.linspace(-1.0, 4.0, 500_001)                # step 1e-5
    for s1, s2, rho in ((0.2, 0.3, 0.4), (0.1, 0.3, 0.6), (0.2, 0.3, -1.0), (0.15, 0.25, -0.3)):
        w = O.two_asset_wstar(s1, s2, rho)
        g = grid[np.argmin(O.two_asset_variance(grid, s1, s2, rho))]
        assert abs(g - w) <= 1e-5, (s1, s2, rho)
        lo = np.linspace(0.0, 1.0, 100_001)
        glo = lo[np.argmin(O.two_asset_variance(lo, s1, s2, rho))]
        assert abs(glo - O.two_asset_long_only(s1, s2, rho)) <= 1e-5
    assert_close(O.two_asset_wstar(0.2, 0.3, 0.4), 33 / 41, rtol=1e-12)
    assert_close(O.two_asset_wstar(0.1, 0.3, 0.6), 1.125, rtol=1e-12)
    assert_close(O.two_asset_long_only(0.1, 0.3, 0.6), 1.0, rtol=1e-15)
    w1 = O.two_asset_wstar(0.2, 0.3, 1.0)
    assert_close(w1, 3.0, rtol=1e-12)                    # riskless short (MK-18)
    assert abs(w1 * 0.2 + (1 - w1) * 0.3) <= 1e-15
    assert_close(O.two_asset_wstar(0.2, 0.3, -1.0), 0.6, rtol=1e-12)
    assert abs(O.two_asset_variance(0.6, 0.2, 0.3, -1.0)) <= 1e-15
    assert math.isnan(O.two_asset_wstar(0.2, 0.2, 1.0))  # degenerate denominator


@pytest.mark.parametrize("name", ["FIG2", "FIG3"])
def test_geometry_against_the_unconstrained_three_asset_frontier(name):
    mu, S = O.universe(name)
    g = O.geometry3(mu, S)
    d = O.analytic_abcd(mu, S)
    # X̄ is the unconstrained GMV (first two coordinates); E(X̄) = B/A
    assert_close(g["x_bar"], d["x_gmv"][:2], rtol=1e-12)
    assert_close(g["x3_bar"], d["x_gmv"][2], rtol=1e-12)
    assert_close(g["E_bar"], d["E_gmv"], rtol=1e-12)
    assert g["inside"] is bool(d["x_gmv"].min() >= 0)
    # V = X'HX + 2b'X + σ33 reproduces x'Σx
    H, b, s33 = O.reduced_hessian(S)
    X = np.array([0.3, 0.45])
    full = np.r_[X, 1 - X.sum()]
    assert_close(X @ H @ X + 2 * b @ X + s33, full @ S @ full, rtol=1e-13)
    # tangency points on isomeans are the unconstrained frontier weights; they lie on X̄ + t H⁻¹g
    Es = np.linspace(mu.min(), mu.max(), 9)
    T = O.tangency_points(mu, S, Es)
    for E, t in zip(Es, T):
        assert_close(t, O.analytic_weights(mu, S, E)[:2], rtol=1e-11, atol=1e-14)
    sv = np.linalg.svd(T - g["x_bar"], compute_uv=False)
    assert sv[1] <= 1e-12 * sv[0]                        # MK-20 straightness
    dirn = g["critical_direction"] / np.linalg.norm(g["critical_direction"])
    resid = (T - g["x_bar"]) - np.outer((T - g["x_bar"]) @ dirn, dirn)
    assert np.abs(resid).max() <= 1e-12
    # isomean slope: two points with equal E differ along (1, slope)
    gvec = np.array([mu[0] - mu[2], mu[1] - mu[2]])
    assert_close(gvec @ np.array([1.0, g["isomean_slope"]]), 0.0, atol=1e-15)
    # the path is the exact frontier; V non-decreasing along it
    c = O.exact_corners(mu, S)
    assert_close(np.array(g["path_E"]), np.array(c["E"]), rtol=1e-15)
    assert g["path_supports"] == c["supports"]
    Vp = [float(x @ S @ x) for x in g["path_x"]]
    assert all(np.diff(Vp) > 0)


def test_geometry_regimes_follow_mk12():
    g2 = O.geometry3(*O.universe("FIG2"))
    assert g2["inside"] and g2["path_supports"] == ((0, 1, 2), (1, 2))
    g3 = O.geometry3(*O.universe("FIG3"))
    assert not g3["inside"] and g3["x3_bar"] < 0
    assert g3["path_supports"] == ((0, 1), (0, 1, 2), (1, 2))          # initial boundary leg (MK-12)
    assert g3["gmv_support"] == (0, 1)


def test_mk04_mk17_degeneracy_guard():
    S = np.array(O.MK19_SIGMA)
    H, _, _ = O.reduced_hessian(S)
    tr, det = 2 * np.trace(H), 4 * np.linalg.det(H)
    closed = np.array([tr - math.sqrt(tr * tr - 4 * det), tr + math.sqrt(tr * tr - 4 * det)]) / 2
    assert_close(O.eig_2h(S), closed, rtol=1e-12)
    assert O.eig_2h(S).min() > 1e-3                      # Σ singular but H PD
    assert np.linalg.eigvalsh(S)[0] <= 1e-15
    Hs, bs, _ = O.reduced_hessian(S)                     # the ellipse centre only needs H PD
    xbar = np.linalg.solve(Hs, -bs)
    full = np.r_[xbar, 1 - xbar.sum()]
    assert_close(xbar, np.array([2.0, -1.0]), atol=1e-12)
    assert abs(full @ S @ full) <= 1e-15
    dup = O.eig_2h(O.MK19_DUP_SIGMA)
    assert_close(dup, np.array([0.0, 0.2]), atol=1e-15)  # the guard fires
    with pytest.raises(ValueError):
        O.reduced_hessian(np.eye(4))


def test_footnote12_segment_variance_formula():
    for v, x, y in (O.FN12_NEG, O.FN12_POS):
        S = np.outer(v, v)
        x, y = np.array(x), np.array(y)
        Vx = x @ S @ x
        assert_close(y @ S @ y, Vx, rtol=1e-12)                       # equal-V pair
        rho = (x @ S @ y) / Vx
        lam = np.array(O.FN12_LAMBDAS)
        assert_close(O.segment_variance(x, y, S, lam), Vx * (1 - 2 * lam * (1 - lam) * (1 - rho)), atol=1e-15)
    v, x, y = O.FN12_NEG
    assert_close(float(O.segment_variance(x, y, np.outer(v, v), 0.5)[0]), 0.0, atol=1e-15)


def test_mk06_uncorrelated_asset_formula():
    _, S = O.universe("U4")
    r = O.add_uncorrelated_asset(S, O.UNCORR_SD)
    assert_close(r["V_new_long_only"], r["formula_long_only"], rtol=1e-12)
    assert_close(r["V_new_unconstrained"], r["formula_unconstrained"], rtol=1e-12)
    assert_close(r["V_old_long_only"], r["V_old_unconstrained"], rtol=1e-12)     # U4 is interior
    # FIG3 (boundary GMV): the long-only formula still holds
    _, S3 = O.universe("FIG3")
    r3 = O.add_uncorrelated_asset(S3, 0.2)
    assert_close(r3["V_new_long_only"], r3["formula_long_only"], rtol=1e-12)


def test_mk10_annualization():
    lm, lv = O.annualize_linear(4e-4, 1e-4, 252)
    assert_close(lm, 0.1008, rtol=1e-14)
    assert_close(lv, 0.0252, rtol=1e-14)
    # k = 2 by explicit i.i.d. moments: R = (1 + r1)(1 + r2) − 1
    m, s2 = 0.01, 0.0004
    em, ev = O.annualize_compound(m, s2, 2)
    second = (s2 + (1 + m) ** 2) ** 2                      # E[(1+r1)²(1+r2)²]
    assert_close(em, (1 + m) ** 2 - 1, rtol=1e-14)
    assert_close(ev, second - (1 + m) ** 4, rtol=1e-12)
    # matrix form: diagonal = scalar form; k = 1 returns (μ, Σ)
    mu, S = O.universe("U4")
    Mk, Sk = O.annualize_compound(mu, S, 12)
    for i in range(4):
        e_i, v_i = O.annualize_compound(mu[i], S[i, i], 12)
        assert_close(Mk[i], e_i, rtol=1e-13)
        assert_close(Sk[i, i], v_i, rtol=1e-13)
    M1, S1 = O.annualize_compound(mu, S, 1)
    assert_close(M1, mu, rtol=1e-13)
    assert_close(S1, S, rtol=1e-12)


def test_mk10_compound_is_cancellation_free():
    """Integrator cross-area fix (review R2-5): the oracle's compound annualization must agree with exact
    rational arithmetic (``fractions.Fraction`` on the float inputs, rounded once), not with the cancelling
    float difference of two powers of ≈ 1.22, which is up to ~1e-12 relative off on MV-G3 and U4/252."""
    from fractions import Fraction

    def exact(m, s2, k):
        g = 1 + Fraction(float(m))
        return float(g ** k - 1), float((g * g + Fraction(float(s2))) ** k - (g * g) ** k)

    em, ev = O.annualize_compound(4e-4, 0.01 ** 2, 252)
    xm, xv = exact(4e-4, 0.01 ** 2, 252)
    assert_close([em, ev], [xm, xv], rtol=1e-15)
    mu, S = O.universe("U4")
    md, Sd = mu / 252.0, S / 252.0
    Mk, Sk = O.annualize_compound(md, Sd, 252)
    g = [1 + Fraction(float(v)) for v in md]
    xS = np.array([[float((g[i] * g[j] + Fraction(float(Sd[i, j]))) ** 252 - (g[i] * g[j]) ** 252)
                    for j in range(4)] for i in range(4)])
    assert_close(Mk, [float(gi ** 252 - 1) for gi in g], rtol=1e-15)
    assert_close(Sk, xS, rtol=1e-15)


def test_portfolio_analytics_identities():
    mu, S = O.universe("U4")
    x, V, _ = O.gmv_enumeration(S)
    a = O.portfolio_analytics(x, S)
    assert_close(a["rc"].sum(), V, rtol=1e-14)                            # Euler
    assert_close(a["pct_rc"].sum(), 1.0, rtol=1e-14)
    assert_close(a["pca_risk_shares"].sum(), 1.0, rtol=1e-13)
    assert 1.0 <= a["enb"] <= 4.0
    assert a["diversification_ratio"] >= 1.0
    assert_close(a["marginal_variance"], 2 * S @ x, rtol=1e-15)
    eq = O.portfolio_analytics(np.full(4, 0.25), S)
    assert_close(eq["effective_n_holdings"], 4.0, rtol=1e-14)
    assert_close(O.portfolio_analytics([2.0, -1.0], np.eye(2))["effective_n_holdings"], 0.2, rtol=1e-14)
    # ρ = −1 riskless pair: V = 0 → pct NaN (MK-24)
    pair = np.array([[0.04, -0.06], [-0.06, 0.09]])
    z = O.portfolio_analytics([0.6, 0.4], pair)
    assert abs(z["V"]) <= 1e-15
    assert np.all(np.isnan(z["pct_rc"]))
    # E6: two-term sum = double sum = matrix form on a random Σ
    rng = np.random.default_rng(3)
    w = rng.standard_normal(5)
    M = rng.standard_normal((5, 8))
    Sx = M @ M.T / 8
    two = (w * w * np.diag(Sx)).sum() + 2 * sum(w[i] * w[j] * Sx[i, j] for i in range(5) for j in range(i + 1, 5))
    dbl = sum(w[i] * w[j] * Sx[i, j] for i in range(5) for j in range(5))
    Vm = O.portfolio_analytics(w, Sx)["V"]
    assert_close(two, Vm, rtol=1e-12)
    assert_close(dbl, Vm, rtol=1e-12)


def test_panel_skew_against_scipy():
    s = O.panel_skew(O.S1_PANEL, O.S1_X)
    rp = np.asarray(O.S1_PANEL) @ np.asarray(O.S1_X)
    assert_close(s["r_p"], rp, rtol=1e-15)
    assert_close(s["g1"], float(stats.skew(rp, bias=True)), rtol=1e-12)
    assert_close(s["G1"], float(stats.skew(rp, bias=False)), rtol=1e-12)
    assert_close(s["M3"], float(stats.moment(rp, 3)), rtol=1e-12)
    assert_close(s["r_p"], np.array([0.005, 0.011, -0.003, 0.026, 0.008, -0.006]), atol=1e-15)


@pytest.mark.parametrize("T,expected", [(4, 3), (5, 4), (6, 5)])
def test_mk14_sample_covariance_rank(T, expected):
    for ddof in (0, 1):
        assert O.sample_cov_rank(T, 5, ddof) == expected


def test_random_universes_are_reproducible_and_valid():
    a = O.random_universes(O.MV_G10_SEED, 3)
    b = O.random_universes(O.MV_G10_SEED, 3)
    for (m1, s1), (m2, s2) in zip(a, b):
        assert np.array_equal(m1, m2) and np.array_equal(s1, s2)
        assert m1.shape == (6,) and s1.shape == (6, 6)
        assert np.linalg.eigvalsh(s1).min() > 0
        assert np.all((m1 >= 0.02 / 252) & (m1 <= 0.15 / 252))


def _slsqp_sweep(n_universes, n_points):
    worst = {"dx": 0.0, "rv": 0.0, "stat": 0.0, "mismatch": 0, "fails": 0}
    for mu, S in O.random_universes(O.MV_G10_SEED, n_universes):
        pcs = O.parametric_pieces(mu, S)
        xg, _, _ = O.gmv_enumeration(S)
        grid = np.linspace(float(xg @ mu), mu.max(), n_points + 2)[1:-1]
        x0 = xg.copy()
        for E in grid:
            x_ex, _ = O.exact_target(mu, S, E, pcs)
            x, r = O.slsqp_reference(mu, S, E, normalize=True, ftol=1e-12, x0=x0)
            x0 = x
            worst["fails"] += int(not r.success)
            worst["dx"] = max(worst["dx"], float(np.abs(x - x_ex).max()))
            Vex = float(x_ex @ S @ x_ex)
            worst["rv"] = max(worst["rv"], abs(float(x @ S @ x) - Vex) / Vex)
            worst["stat"] = max(worst["stat"], O.kkt_residuals(x, mu, S, E)["stationarity"])
            worst["mismatch"] += int(set(np.flatnonzero(x > 1e-8)) != set(np.flatnonzero(x_ex > 1e-8)))
            _check_exact_point(x_ex, mu, S, E, tol=1e-10)
    return worst


def test_mv_g10_reduced_sweep_meets_the_contract_bands():
    """Non-slow twin of MV-G10 (5 universes × 5 points): the contract bands are achievable by the reader's
    normalized SLSQP on this stack, and every exact point passes KKT."""
    w = _slsqp_sweep(5, 5)
    assert w["dx"] <= 1e-5 and w["rv"] <= 1e-9 and w["stat"] <= 1e-4, w
    assert w["fails"] == 0 and w["mismatch"] == 0, w


@pytest.mark.slow
def test_mv_g10_full_sweep_meets_the_contract_bands():
    w = _slsqp_sweep(40, 23)
    assert w["dx"] <= 1e-5 and w["rv"] <= 1e-9 and w["stat"] <= 1e-4, w
    assert w["fails"] == 0 and w["mismatch"] == 0, w


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
APPENDIX_A_IDS = ("MV-G3", "MV-G4", "MV-G5", "MV-G6", "MV-G7", "MV-G8", "MV-G9", "MV-G10", "MV-G11",
                  "MV-G12", "MV-G14", "MV-G15", "MV-G16", "MV-G17", "MV-G18", "MV-G19", "MV-G20")
LABELS = ("spec✓", "own", "errata-fix")
DOC_ONLY = {"MV-G11", "MV-G18"}


def test_every_appendix_a_id_is_indexed_with_a_label():
    assert set(G) == set(APPENDIX_A_IDS) == set(O.APPENDIX_A_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values, gid
        assert g.where.startswith("§"), gid
        assert g.errata, gid
    assert set(O.RECOMPUTABLE) == set(APPENDIX_A_IDS) - DOC_ONLY
    for gid in DOC_ONLY:
        assert set(G[gid].values) == {"documentation"}, gid
        with pytest.raises(KeyError):
            O.recompute_golden(gid)
    assert "errata-fix" in G["MV-G12"].label and "MK-25" in G["MV-G12"].errata


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    known = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.MULTILINE))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {f"MK-{i:02d}" for i in range(1, 26)} <= known


def _leaves(obj, path=""):
    if hasattr(obj, "items"):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(obj, (tuple, list)):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    elif isinstance(obj, np.ndarray):
        for i, v in enumerate(obj.ravel()):
            yield f"{path}[{i}]", v
    else:
        yield path, obj


def _cmp_leaf(gid, key, new, old):
    if isinstance(old, (bool, np.bool_)):
        assert bool(new) == bool(old), (gid, key)
    elif isinstance(old, (int, np.integer)):                                # supports and tied indices
        assert isinstance(new, (int, np.integer)) and int(new) == int(old), (gid, key, new, old)
    elif abs(old) < 1e-12:
        assert_close(new, old, atol=1e-13, label=f"{gid} {key}")             # zero in exact arithmetic
    else:
        assert_close(new, old, rtol=1e-11, atol=1e-15, label=f"{gid} {key}")


@pytest.mark.parametrize("gid", sorted(O.RECOMPUTABLE))
def test_golden_constants_recompute_from_the_oracle(gid):
    stored = dict(_leaves({k: v for k, v in G[gid].values.items() if k != "documentation"}))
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


@pytest.mark.parametrize("value,printed", [
    (V["MV-G3"]["compound_E"], "0.10603311665110604"), (V["MV-G3"]["compound_V"], "0.031192247903151126"),
    (V["MV-G3"]["linear_E"], ".1008"), (V["MV-G3"]["linear_V"], ".0252"),
    (V["MV-G4"]["effective_n_2_m1"], "0.2"),
    (V["MV-G5"]["effective_n_holdings"], "2.0713901783163173"),
    (V["MV-G5"]["diversification_ratio"], "1.33913494831459"), (V["MV-G5"]["enb"], "3.7980963215648287"),
    *zip(V["MV-G5"]["pca_risk_shares"], ("0.248064953001", "0.126925210335", "0.321909509519",
                                         "0.303100327145")),
    *zip(V["MV-G5"]["rc"], ("0.00731836679", "0.002417879039", "0.001112862306", "0.000371468408")),
    *zip(V["MV-G6"]["r_p"], ("0.005", "0.011", "-0.003", "0.026", "0.008", "-0.006")),
    (V["MV-G6"]["M3"], "6.740740740740746e-07"), (V["MV-G6"]["g1"], "0.5966639757952634"),
    (V["MV-G6"]["G1"], "0.8170157969844556"),
    (V["MV-G7"]["A"], "89.1219801548"), (V["MV-G7"]["B"], "6.29150942322"), (V["MV-G7"]["C"], "0.504452440674"),
    (V["MV-G7"]["D"], "5.37470958435"),
    *zip(V["MV-G7"]["x_gmv_long_only"], ("0.65222733981", "0.215486167764", "0.099180492339", "0.033106000086")),
    (V["MV-G7"]["E_gmv_long_only"], "0.07059436305488209"),
    (V["MV-G7"]["V_gmv_long_only"], "0.011220576543109803"),
    *zip(V["MV-G9"]["E0.08"]["x"], ("0.495867367719", "0.213952683179", "0.153055003358", "0.137124945744")),
    (V["MV-G9"]["E0.08"]["V"], "0.0126874959250732"),
    *zip(V["MV-G9"]["E0.1"]["x"], ("0.163385956828", "0.210691905427", "0.267612925024", "0.358309212722")),
    (V["MV-G9"]["E0.1"]["V"], "0.0255586567836973"),
    (V["MV-G12"]["V"], "0.021"), (V["MV-G12"]["false_success_stationarity"], "0.150"),
    *zip(V["MV-G12"]["x"], ("0.5", "0.5", "0")),
    (V["MV-G15"]["w_star"][0], "0.80487804878"), (V["MV-G15"]["w_star"][1], "1.125"),
    (V["MV-G15"]["w_star"][2], "3.000000000000"), (V["MV-G15"]["w_star"][3], "0.6"),
    (V["MV-G15"]["w_long_only"][1], "1"), (V["MV-G15"]["rho1_sigma_p"], "3.3e-16"),
    *zip(V["MV-G16"]["H"], (".094", ".069", ".069", ".0792")), *zip(V["MV-G16"]["b"], ("-.087", "-.0684")),
    *zip(V["MV-G16"]["x_bar"], ("0.808853118712", "0.158953722334")),
    (V["MV-G16"]["E_bar"], "0.05925553319919517"), (V["MV-G16"]["isomean_slope"], "-1.8"),
    *zip(V["MV-G16"]["critical_direction"], ("-1.370444891572", "0.562635069677")),
    *zip(V["MV-G16"]["path_E"], ("0.0592555332", "0.1154486134", "0.14")),
    *zip(V["MV-G16"]["path_x"][1], ("0", "0.4910277325", "0.5089722675")),
    *zip(V["MV-G17"]["x_bar"], ("0.819827558634", "0.267754743965")), (V["MV-G17"]["x3_bar"], "-0.0876"),
    *zip(V["MV-G17"]["gmv_x"], ("0.738872403561", "0.261127596439", "0")),
    (V["MV-G17"]["gmv_E"], "0.04783382789317507"),
    *zip(V["MV-G17"]["path_E"], ("0.0478338279", "0.0492994846", "0.0932775274", "0.12")),
    *zip(V["MV-G19"]["eig_2H"], ("0.006306831231", "0.253693168769")),
    *zip(V["MV-G19"]["x_bar"], ("2", "-1")), *zip(V["MV-G19"]["dup_eig_2H"], ("0", ".2")),
    *zip(V["MV-G20"]["fn12_neg_V"], ("0.01", "0.0025", "0", "0.0025", "0.01")),
    *zip(V["MV-G20"]["fn12_pos_V"], ("0.015625",) * 5),
    (V["MV-G20"]["uncorrelated"]["V_new_long_only"], "0.007486911497412013"),
    (V["MV-G20"]["uncorrelated"]["V_new_unconstrained"], "0.007486911497412013"),
])
def test_contract_printed_digits_agree(value, printed):
    _printed(value, printed, slack=1e-17)


def test_mv_g14_and_g19_tiny_values_are_rounding_noise():
    assert abs(V["MV-G14"]["V_at_B_over_A"] - V["MV-G14"]["inv_A"]) <= 1e-17
    assert abs(V["MV-G19"]["V_bar"]) <= 1e-15
    assert_close(G["MV-G18"].values["documentation"]["bound"], 1e-12, rtol=1e-15)
