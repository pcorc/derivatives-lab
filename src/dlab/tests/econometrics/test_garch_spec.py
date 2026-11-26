"""``dlab.econometrics.garch_spec.spec_search``: the BIC GARCH specification search (gate G1b; contract §0.3 EC11,
§2.3, §2.4 rows G-BIC and ``bic_pct``; ERRATA MS-32, GV-10).

Equations (checked here)
    cell (p, o, q, dist, mean) in the ``arch`` index convention (MS-32: p ARCH ε² lags ≥ 1, o GJR lags, q GARCH
    σ² lags); every cell fitted by ``volforecast.garch.fit`` on the same n observations;
    k = 1 + p + o + q + [mean = "constant"] + [dist = "t"];  AIC = −2ℓ + 2k;  BIC = −2ℓ + k ln n;
    bic_pct = BIC + 2n ln 100 (GV-10: ℓ(100·r) = ℓ(r) − n ln 100 at the mapped parameters);
    argmin = the converged cell with the smallest finite BIC, the first in grid order on an exact tie.

Goldens (contract §13.4)
    * ``_p6_oracle.garch``: the loop-recursion log-likelihood ``O.loglik`` and ``O.information_criteria``
      evaluated **at the library's fitted parameters** (the G-BIC row "each cell's BIC equals the oracle BIC at
      the library's fitted parameters", rtol 1e-8; measured ≤ 2.2e-16 relative), and the oracle's own QMLE
      table ``GOLDENS["G-BIC"]`` (an optimizer statement, compared at absolute 1e-3 on BIC as the oracle
      documents; measured ≤ 4.4e-7 on numpy 2.5.5 / scipy 1.18.1).
    * Exact arithmetic for k, AIC / BIC from ℓ and bic_pct = BIC + 2n ln 100 (rtol 1e-14).
    * The data: the oracle's seeded simulation ``O.simulate(1e-6, (0.08,), (), (0.90,), 5000,
      rng=default_rng(0))``. ``volforecast.garch.simulate(GarchSpec(), ..., 5000, seed=0)`` reproduces it draw
      for draw (measured max |difference| 0.0), so the sample is the contract's.

Wiring (contract §13.4; said here): ``test_wiring_cells_equal_volforecast_garch_fit`` pins the cells to
``volforecast.garch.fit`` on the same data (rtol 1e-15), paired with the oracle checks above.

Monte Carlo (contract §2.4 G-BIC, ERRATA GV-27 spirit): a one-parameter-larger cell beats (1, 1) when its LR
exceeds ln 5000 ≈ 8.5, about 1% per alternative and seed, so the seed-0 argmin is **reported** in the test
output, never asserted as a property of the model; the ``slow`` row asks for argmin (1, 1) in at least 4 of
``independent_seeds(5)``. Never re-seed to pass.

Sources: Phase 6 contract §0.3 EC10, EC11, §0.5, §2.3, §2.4, §13.4, Appendix A (G-BIC); SPEC_DERIVATIVES_LAB
§3.10, §6.10; catalog MS.C30; ERRATA MS-32, GV-10.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import itertools
import math
import time

import numpy as np
import pytest

import dlab.econometrics.garch_spec as gs_module
from dlab.data import PriceSeries, ReturnSeries
from dlab.econometrics.garch_spec import CONVENTION, SpecSearchResult, spec_search
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import garch as O
from dlab.volforecast import estimation as vf_estimation
from dlab.volforecast import garch as vf_garch

G_BIC = O.GOLDENS["G-BIC"]
N = 5000
#: the default grid in cell order (q fastest): the MS-32 evidence order
GRID_PQ = [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]
#: the small mixed grid (every dimension of the grid varies)
MIXED = {"p_grid": (1,), "q_grid": (1,), "o_grid": (0, 1), "dists": ("normal", "t"),
         "means": ("zero", "constant")}


def _garch11(rng: np.random.Generator, n: int = N) -> np.ndarray:
    """A planted GARCH(1,1) (ω 1e-6, α .08, β .90) sample from the oracle's simulator (normal innovations)."""
    return O.simulate(1e-6, (0.08,), (), (0.90,), n, rng=rng)[0]


def _cell(res: SpecSearchResult, i: int) -> tuple:
    return int(res.p[i]), int(res.o[i]), int(res.q[i]), str(res.dist[i]), str(res.mean[i])


def _k(p: int, o: int, q: int, dist: str, mean: str) -> int:
    return 1 + p + o + q + (mean == "constant") + (dist == "t")


@pytest.fixture(scope="module")
def seed0():
    r = _garch11(np.random.default_rng(0))
    t0 = time.perf_counter()
    res = spec_search(r)
    return r, res, time.perf_counter() - t0


@pytest.fixture(scope="module")
def mixed():
    r = O.simulate(1e-6, (0.03,), (0.09,), (0.90,), 400, rng=np.random.default_rng(5), dist="t", nu=6.0)[0]
    return r, spec_search(r, **MIXED)


@pytest.fixture(scope="module")
def short():
    """A short GARCH(1,1) sample for the rule tests (cheap fits)."""
    return _garch11(np.random.default_rng(11), n=400)


# --------------------------------------------------------------------------------------------- #
# G-BIC (contract §2.4; Appendix A; MS-32)
# --------------------------------------------------------------------------------------------- #
def test_g_bic_each_cell_equals_the_oracle_bic_at_the_library_parameters(seed0, record_property):
    r, res, _ = seed0
    assert res.n == N
    assert [(int(p), int(q)) for p, q in zip(res.p, res.q)] == GRID_PQ
    assert [int(o) for o in res.o] == [0] * 6
    assert [str(d) for d in res.dist] == ["normal"] * 6 and [str(m) for m in res.mean] == ["zero"] * 6
    assert res.diagnostics["nobs"] == (N,) * 6                       # the same n observations in every cell
    oracle_bic = []
    for i, (p, q) in enumerate(GRID_PQ):
        params = res.diagnostics["params"][i]
        assert tuple(params) == O.param_names(p=p, q=q)                 # arch names and order (MS-32)
        k = 1 + p + q
        assert int(res.k[i]) == k == G_BIC.values["k"][(p, q)]
        ll = O.loglik(r, dict(params), p=p, q=q)                        # the loop recursion at the library's estimate
        ic = O.information_criteria(ll, k, N)
        oracle_bic.append(ic["bic"])
        tag = f"cell (p, q) = ({p}, {q})"
        assert_close(res.loglik[i], ll, rtol=1e-8, label=f"{tag} loglik")
        assert_close(res.bic[i], ic["bic"], rtol=1e-8, label=f"{tag} BIC")
        assert_close(res.aic[i], ic["aic"], rtol=1e-8, label=f"{tag} AIC")
        assert_close(res.bic_pct[i], ic["bic_pct"], rtol=1e-8, label=f"{tag} bic_pct")
        # optimizer statement: the library QMLE reaches the oracle QMLE's optimum (oracle doc: abs 1e-3 on BIC)
        assert_close(res.bic[i], G_BIC.values["bic_dec"][(p, q)], atol=1e-3, label=f"{tag} vs oracle QMLE")
        assert bool(res.converged[i]), tag
    # the argmin rule picks the oracle's smallest BIC at the library's parameters (deterministic)
    j = int(np.argmin(oracle_bic))
    assert (res.argmin["p"], res.argmin["o"], res.argmin["q"]) == (GRID_PQ[j][0], 0, GRID_PQ[j][1])
    assert (res.argmin["dist"], res.argmin["mean"]) == ("normal", "zero")
    assert_close(res.argmin["bic"], oracle_bic[j], rtol=1e-8)
    assert res.diagnostics["argmin_index"] == j
    report = (f"G-BIC seed 0 argmin (p, q) = ({res.argmin['p']}, {res.argmin['q']}), BIC {res.argmin['bic']:.3f} "
              f"(reported; the oracle table's argmin is {G_BIC.values['argmin']})")
    record_property("g_bic_seed0_argmin", report)
    print(report)


def test_bic_pct_is_bic_plus_2n_ln_100(seed0):
    """GV-10: BIC on ×100 returns = BIC on decimal returns + 2n ln 100 (exact arithmetic, rtol 1e-14)."""
    _, res, _ = seed0
    assert_close(res.bic_pct, res.bic + 2.0 * N * math.log(100.0), rtol=1e-14)
    assert_close(res.diagnostics["bic_pct_offset"], 2.0 * N * math.log(100.0), rtol=1e-15)


def test_bic_pct_equals_the_bic_of_the_search_on_x100_returns(seed0):
    """GV-10 by scale equivariance of the QMLE: the search on 100·r gives, in its decimal-scale BIC, the
    ``bic_pct`` of the search on r (a fitted statement: ℓ agrees to ≈ 1e-6, contract §5.4 G-SCALE), and the
    GARCH(1,1) value is the GV-10 clarification's 9899.811 (compared with the oracle QMLE value at abs 1e-3)."""
    r, res, _ = seed0
    pct = spec_search(O.PCT_SCALE * r, p_grid=(1,), q_grid=(1,))
    i11 = GRID_PQ.index((1, 1))
    assert_close(pct.bic[0], res.bic_pct[i11], atol=1e-5, label="BIC(100 r) vs bic_pct(r)")
    oracle_pct = O.information_criteria(G_BIC.values["loglik"][(1, 1)], 3, N)["bic_pct"]
    assert_close(res.bic_pct[i11], oracle_pct, atol=1e-3, label="GV-10 9899.811 (oracle QMLE)")


def test_boundary_flags_mark_the_nested_cells(seed0):
    """On GARCH(1,1) data β₂ sits at its bound 0 in the (1, 2) and (2, 2) cells (MS-32 table: ℓ(1, 2) = ℓ(1, 1)),
    so those cells nest the smaller model with one more parameter: boundary True, BIC larger by ln n."""
    _, res, _ = seed0
    for i, (p, q) in enumerate(GRID_PQ):
        names = res.diagnostics["boundary_params"][i]
        assert bool(res.boundary[i]) is bool(names or res.diagnostics["persistence_at_bound"][i]), (p, q)
        if q == 2:
            assert "beta[2]" in names, (p, q, names)
            nested = GRID_PQ.index((p, 1))
            assert_close(res.loglik[i], res.loglik[nested], atol=1e-5, label=f"({p}, 2) nests ({p}, 1)")
            assert_close(res.bic[i] - res.bic[nested], math.log(N), atol=2e-5)


# --------------------------------------------------------------------------------------------- #
# the grid, k, the information criteria, the oracle on every cell kind, wiring
# --------------------------------------------------------------------------------------------- #
def test_cells_follow_the_documented_grid_order(mixed):
    _, res = mixed
    expected = [(p, o, q, d, m) for m, d, o, p, q in itertools.product(
        MIXED["means"], MIXED["dists"], MIXED["o_grid"], MIXED["p_grid"], MIXED["q_grid"])]
    assert [_cell(res, i) for i in range(res.p.size)] == expected
    assert res.diagnostics["grid_axes"] == ("mean", "dist", "o", "p", "q")
    assert res.diagnostics["grid_shape"] == (2, 2, 2, 1, 1)
    ids = [vf_garch.GarchSpec(p=p, o=o, q=q, dist=d, mean=m).model_id for p, o, q, d, m in expected]
    assert list(res.diagnostics["model_ids"]) == ids
    g = res.as_grid("bic")
    assert g.shape == (2, 2, 2, 1, 1)
    for i, (p, o, q, d, m) in enumerate(expected):
        idx = (MIXED["means"].index(m), MIXED["dists"].index(d), MIXED["o_grid"].index(o), 0, 0)
        assert_close(g[idx], res.bic[i], rtol=1e-15)


def test_k_and_information_criteria_by_exact_arithmetic(mixed):
    r, res = mixed
    n = r.size
    assert res.n == n and res.diagnostics["nobs"] == (n,) * res.p.size
    for i in range(res.p.size):
        k = _k(*_cell(res, i))
        assert int(res.k[i]) == k
        assert len(res.diagnostics["params"][i]) == k
        ll = float(res.loglik[i])
        assert_close(res.aic[i], -2.0 * ll + 2.0 * k, rtol=1e-14)
        assert_close(res.bic[i], -2.0 * ll + k * math.log(n), rtol=1e-14)
        assert_close(res.bic_pct[i], res.bic[i] + 2.0 * n * math.log(100.0), rtol=1e-14)


def test_each_cell_loglik_equals_the_oracle_at_the_library_parameters(mixed):
    """GJR, standardized-t and constant-mean cells (the backcast of r − r̄ held fixed, VF3) against the oracle's
    loop recursion at the library's estimate."""
    r, res = mixed
    for i in range(res.p.size):
        p, o, q, d, m = _cell(res, i)
        ll = O.loglik(r, dict(res.diagnostics["params"][i]), p=p, o=o, q=q, dist=d, mean=m)
        assert_close(res.loglik[i], ll, rtol=1e-10, label=str((p, o, q, d, m)))
        assert bool(res.converged[i])


def test_wiring_cells_equal_volforecast_garch_fit(mixed):
    """Every cell is ``volforecast.garch.fit(returns, GarchSpec(...))`` (contract §2.3); three representative
    cells are refitted here (normal / zero, GJR-t / zero, GJR-t / constant)."""
    r, res = mixed
    for i in (0, 3, res.p.size - 1):
        p, o, q, d, m = _cell(res, i)
        f = vf_garch.fit(r, vf_garch.GarchSpec(p=p, o=o, q=q, dist=d, mean=m))
        tag = f.model_id + "/" + m
        assert res.diagnostics["model_ids"][i] == f.model_id
        assert_close(res.loglik[i], f.loglik, rtol=1e-15, label=tag)
        assert_close(res.bic[i], f.bic, rtol=1e-15, label=tag)
        assert_close(res.aic[i], f.aic, rtol=1e-15, label=tag)
        assert_close(res.bic_pct[i], f.diagnostics["bic_pct"], rtol=1e-14, label=tag)
        assert int(res.k[i]) == f.k
        assert bool(res.converged[i]) is f.converged
        params = res.diagnostics["params"][i]
        assert tuple(params) == tuple(f.params) == f.spec.param_names
        assert_close(np.array(list(params.values())), np.array(list(f.params.values())), rtol=1e-15, label=tag)
        at_box = tuple(name for name, flag in f.boundary.items() if flag)
        assert res.diagnostics["boundary_params"][i] == at_box
        assert bool(res.boundary[i]) is bool(at_box or f.diagnostics["persistence_at_bound"])


# --------------------------------------------------------------------------------------------- #
# the argmin rule: converged cells only, first in grid order on a tie, NaN plus a code when none
# --------------------------------------------------------------------------------------------- #
def test_argmin_skips_a_non_converged_cell(short, monkeypatch):
    base = spec_search(short, p_grid=(1,), q_grid=(0, 1, 2))
    best = int(base.diagnostics["argmin_index"])
    real_fit = vf_garch.fit
    target = _cell(base, best)

    def fit(returns, spec=vf_garch.GarchSpec(), **kw):
        f = real_fit(returns, spec, **kw)
        if (spec.p, spec.o, spec.q, spec.dist, spec.mean) == target:
            return dataclasses.replace(f, converged=False, diagnostics={**f.diagnostics, "code": "not_converged"})
        return f

    monkeypatch.setattr(vf_garch, "fit", fit)
    res = spec_search(short, p_grid=(1,), q_grid=(0, 1, 2))
    assert not bool(res.converged[best])
    assert res.diagnostics["codes"][best] == "not_converged"
    assert res.diagnostics["excluded_from_argmin"] == (best,)
    assert_close(res.bic[best], base.bic[best], rtol=1e-15)               # still reported
    others = [i for i in range(3) if i != best]
    j = others[int(np.argmin(res.bic[others]))]
    assert res.diagnostics["argmin_index"] == j
    assert (res.argmin["p"], res.argmin["o"], res.argmin["q"]) == _cell(res, j)[:3]
    assert res.diagnostics["n_converged"] == 2 and "code" not in res.diagnostics


def test_argmin_takes_the_first_cell_in_grid_order_on_an_exact_tie(short, monkeypatch):
    real_fit = vf_garch.fit
    level = 1000.0
    shift = {(1, 0): -10.0, (1, 1): 0.0, (2, 0): 0.0, (2, 1): 0.0}

    def fit(returns, spec=vf_garch.GarchSpec(), **kw):
        f = real_fit(returns, spec, **kw)
        return dataclasses.replace(f, converged=True, loglik=level + shift[(spec.p, spec.q)])

    monkeypatch.setattr(vf_garch, "fit", fit)
    res = spec_search(short, p_grid=(1, 2), q_grid=(0, 1))
    # BIC (1, 1) = BIC (2, 0) = -2000 + 3 ln n (k 3 both) < BIC (1, 0) = -1980 + 2 ln n < BIC (2, 1)
    assert_close(res.bic[1], res.bic[2], atol=1e-300, rtol=0.0, label="exact tie")
    assert res.diagnostics["argmin_index"] == 1
    assert (res.argmin["p"], res.argmin["q"]) == (1, 1)


def test_no_converged_cell_gives_nan_and_a_code(short, monkeypatch):
    """A real non-convergence (SLSQP iteration limit 1, B4's monkeypatchable attribute): every cell is reported
    with ``converged`` False and the argmin is NaN with ``diagnostics["code"]``; nothing raises."""
    monkeypatch.setattr(vf_estimation, "_SLSQP_MAXITER", 1)
    res = spec_search(short, p_grid=(1,), q_grid=(0, 1))
    assert not res.converged.any()
    assert res.diagnostics["code"] == "no_converged_cell" and res.diagnostics["n_converged"] == 0
    assert res.diagnostics["excluded_from_argmin"] == (0, 1)
    assert res.diagnostics["argmin_index"] is None
    assert {k: res.argmin[k] for k in ("p", "o", "q", "dist", "mean")} == dict.fromkeys(
        ("p", "o", "q", "dist", "mean"))
    assert math.isnan(res.argmin["bic"])
    assert np.isfinite(res.bic).all()                                    # the iterates are still reported


# --------------------------------------------------------------------------------------------- #
# result object, labels, signature, import discipline
# --------------------------------------------------------------------------------------------- #
def test_result_object_contract(seed0):
    _, res, _ = seed0
    assert SpecSearchResult.__dataclass_params__.frozen and not SpecSearchResult.__dataclass_params__.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.n = 1
    for name in ("p", "o", "q", "k"):
        a = getattr(res, name)
        assert a.shape == (6,) and a.dtype.kind == "i" and not a.flags.writeable, name
    for name in ("loglik", "aic", "bic", "bic_pct"):
        a = getattr(res, name)
        assert a.shape == (6,) and a.dtype == np.float64 and not a.flags.writeable, name
    for name in ("converged", "boundary"):
        a = getattr(res, name)
        assert a.shape == (6,) and a.dtype == np.bool_ and not a.flags.writeable, name
    for name in ("dist", "mean"):
        a = getattr(res, name)
        assert a.shape == (6,) and a.dtype.kind == "U" and not a.flags.writeable, name
    assert set(res.argmin) == {"p", "o", "q", "dist", "mean", "bic"}
    assert type(res.argmin["p"]) is int and type(res.argmin["q"]) is int and type(res.argmin["o"]) is int
    assert type(res.argmin["dist"]) is str and type(res.argmin["bic"]) is float
    with pytest.raises(TypeError):
        res.argmin["p"] = 2
    with pytest.raises(TypeError):
        res.diagnostics["code"] = "x"
    assert type(res.n) is int
    assert res.convention == CONVENTION == "arch: p = ARCH lags, q = GARCH lags"
    assert res.measure == "P"
    assert {"loglik", "k", "aic", "bic", "bic_pct", "n", "p", "o", "q"} <= set(res.units)
    g = res.as_grid("bic")
    assert g.shape == (1, 1, 1, 2, 3) and not g.flags.writeable
    assert_close(g[0, 0, 0], res.bic.reshape(2, 3), rtol=1e-15)          # the p × q BIC heatmap
    with pytest.raises(ValueError, match=r"\bfield\b"):
        res.as_grid("argmin")


def test_a_p_labelled_return_series_gives_the_array_result_and_label_p(short):
    dates = np.datetime64("2026-01-02") + np.arange(short.size)
    a = spec_search(short, p_grid=(1,), q_grid=(1,))
    s = spec_search(ReturnSeries(dates, short), p_grid=(1,), q_grid=(1,))
    assert s.measure == "P" and s.n == a.n
    assert_close(s.bic, a.bic, rtol=1e-15)
    assert s.diagnostics["origin"] == dates[-1].astype("datetime64[D]")
    assert a.diagnostics["origin"] == short.size - 1


def test_frozen_signature():
    sig = inspect.signature(spec_search)
    params = list(sig.parameters.values())
    assert [p.name for p in params] == ["returns", "p_grid", "q_grid", "o_grid", "dists", "means"]
    assert params[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params[1:])
    assert [p.default for p in params[1:]] == [(1, 2), (0, 1, 2), (0,), ("normal",), ("zero",)]


def test_volforecast_is_imported_inside_the_function_only():
    """EC11 / §13.4: econometrics never imports ``dlab.volforecast`` at module level."""
    tree = ast.parse(inspect.getsource(gs_module))

    def targets(stmts):
        for s in stmts:
            if isinstance(s, ast.Import):
                yield from (a.name for a in s.names)
            elif isinstance(s, ast.ImportFrom):
                yield ("." * s.level) + (s.module or "")

    top = list(targets(tree.body))
    assert not [t for t in top if "volforecast" in t], top
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "spec_search")
    inner = list(targets(ast.walk(fn)))
    assert any("volforecast" in t for t in inner), inner


# --------------------------------------------------------------------------------------------- #
# input policy (contract §0.2; p ≥ 1 names p_grid, §2.3)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw, name", [
    ({"p_grid": (0, 1)}, "p_grid"), ({"p_grid": ()}, "p_grid"), ({"p_grid": (1, 1)}, "p_grid"),
    ({"p_grid": (1.0,)}, "p_grid"), ({"p_grid": (True,)}, "p_grid"), ({"p_grid": 1}, "p_grid"),
    ({"p_grid": (10,)}, "p_grid"), ({"p_grid": None}, "p_grid"), ({"p_grid": np.array([[1]])}, "p_grid"),
    ({"q_grid": (-1,)}, "q_grid"), ({"q_grid": (10,)}, "q_grid"), ({"q_grid": "01"}, "q_grid"),
    ({"o_grid": (2,)}, "o_grid"), ({"o_grid": (-1,)}, "o_grid"), ({"o_grid": ()}, "o_grid"),
    ({"dists": ("skewt",)}, "dists"), ({"dists": "normal"}, "dists"), ({"dists": ("t", "t")}, "dists"),
    ({"dists": (1,)}, "dists"), ({"means": ("arma",)}, "means"), ({"means": ()}, "means"),
    ({"means": "zero"}, "means"),
])
def test_grid_refusals_name_the_argument_before_any_fit(short, monkeypatch, kw, name):
    def fit(*a, **k):
        raise AssertionError("a grid error must be raised before any fit")

    monkeypatch.setattr(vf_garch, "fit", fit)
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        spec_search(short, **kw)


def test_grids_accept_lists_ranges_and_integer_arrays(short):
    res = spec_search(short, p_grid=range(1, 2), q_grid=np.array([1]), o_grid=[0], dists=["normal"],
                      means=["zero"])
    assert [_cell(res, i) for i in range(res.p.size)] == [(1, 0, 1, "normal", "zero")]


_NAN = _garch11(np.random.default_rng(3), n=300)
_NAN[7] = np.nan
_INF = _garch11(np.random.default_rng(3), n=300)
_INF[7] = np.inf


@pytest.mark.parametrize("returns, kw", [
    (_NAN, {}), (_INF, {}), (np.zeros(300), {}), (np.full(300, 0.01), {"means": ("constant",)}),
    (np.ones((300, 2)) * 0.01, {}), (None, {}), ("returns", {}),
    (_garch11(np.random.default_rng(4), n=99), {}), (np.array([True, False] * 150), {}),
    (ReturnSeries(np.datetime64("2026-01-02") + np.arange(300), _garch11(np.random.default_rng(4), n=300),
                  measure="Q"), {}),
    (PriceSeries(np.datetime64("2026-01-02") + np.arange(300),
                 100.0 * np.exp(np.cumsum(_garch11(np.random.default_rng(4), n=300)))), {}),
], ids=["nan", "inf", "zeros", "constant_under_constant_mean", "2d", "none", "text", "n99", "bool", "q_label",
        "prices"])
def test_return_refusals_name_returns(returns, kw):
    """The returns rules are ``volforecast.garch.fit``'s (VF4, VF14): NaN / ±inf / non-numeric / not 1-D,
    n < 100, a series whose residual RMS is 0, a non-P ``ReturnSeries`` and a ``PriceSeries`` raise naming
    ``returns`` (only the argument name is matched, never another builder's message text)."""
    with pytest.raises(ValueError, match=r"\breturns\b"):
        spec_search(returns, p_grid=(1,), q_grid=(1,), **kw)


# --------------------------------------------------------------------------------------------- #
# slow and performance
# --------------------------------------------------------------------------------------------- #
@pytest.mark.slow
def test_g_bic_argmin_is_garch11_in_at_least_4_of_5_independent_seeds():
    """Contract §2.4 G-BIC slow row: planted GARCH(1,1) (1e-6, .08, .90), n 5000, ``independent_seeds(5)``,
    grid p ∈ {1, 2}, q ∈ {0, 1, 2}: argmin (1, 1) in ≥ 4 of 5 seeds (an alternative wins with ≈ 1% per
    alternative and seed). Measured on .venv: 5 of 5 in ≈ 6 s."""
    picks = []
    for rng in independent_seeds(5):
        res = spec_search(_garch11(rng))
        picks.append((res.argmin["p"], res.argmin["o"], res.argmin["q"]))
    print(f"G-BIC argmins over independent_seeds(5): {picks}")
    assert sum(c == (1, 0, 1) for c in picks) >= 4, picks


@pytest.mark.performance
def test_runtime_of_the_default_grid_at_n_5000(seed0, record_property):
    """Contract §2.4 runtime: 6 cells at n 5000 ≈ 1 s (fits 0.06–0.19 s each); generous guard 15 s."""
    _, _, seconds = seed0
    record_property("spec_search_6_cells_n5000_seconds", round(seconds, 3))
    print(f"spec_search, 6 cells at n 5000: {seconds:.2f} s")
    assert seconds < 15.0
