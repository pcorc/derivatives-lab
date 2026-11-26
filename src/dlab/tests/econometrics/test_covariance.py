"""``dlab.econometrics.covariance`` substrate: the backcast weight rule (gate G1a), the sample covariance and
its diagnostics, ``cov_to_corr`` and the EWMA covariance (gate G1; contract §0.3 VF3, EC9, §2.2, §2.4 G-COV).

Equations
    backcast (the ``arch`` rule, VF3): w_i = λ^i / Σ_{j<m} λ^j, i = 0 … m − 1, m = min(τ, n), τ = 75,
    λ = 0.94; the backcast is Σ_i w_i ε²_{i+1}.
    sample_cov: Σ = (1/(T − ddof)) Σ_t (r_t − μ)(r_t − μ)'; diagnostics T, N, t_lt_n (T < N), rank, cond
    (λmax/λmin), min_eig, constant_columns, duplicate_columns, n_dropped (catalog MK.C02) and
    ``singular_by_size`` (T ≤ N: a demeaned covariance has rank ≤ T − 1; ERRATA MK-14).
    cov_to_corr: sd = √diag Σ, corr_ij = Σ_ij/(sd_i sd_j).
    ewma_cov: Σ_{1|0} = Σ_{i<τ} w_i r_i r_i' (backcast weights, τ = min(75, T)), Σ_{t+1|t} = λ Σ_{t|t−1} +
    (1 − λ) r_t r_t' (zero mean).

Goldens: ``_p6_oracle.econ`` (``backcast_weights`` as a Python-float loop; ``sample_cov`` / ``sample_cov_info``
by an explicit loop over rows; ``cov_to_corr``; ``ewma_cov`` by an explicit loop and ``ewma_variance``, the
univariate scalar loop its diagonal must equal), on the G-COV 30 × 3 deterministic panel and seeded random
panels; ``numpy.cov`` as a second in-test route. Tolerances rtol 1e-12 (1e-13 for the EWMA recursion) with
an absolute floor at 1e-14 of the largest entry for near-zero off-diagonals.

Wiring (contract §2.4 G-COV, after gate G4; said here, §13.4): the EWMA covariance diagonal equals the
library's univariate ``volforecast.ewma.ewma_variance`` path σ²_1 … σ²_T plus ``sigma2_next`` (one
backcast rule, VF3), paired with the oracle check ``test_ewma_diagonal_equals_the_univariate_ewma_variance``.
Measured max relative difference 4.4e-16 (the reader measured 0.0); asserted at rtol 1e-13.

Sources: Phase 6 contract §0.3 VF3, EC9, §2.2, §2.4; IMPLEMENTATION_PLAN §7 (arch-compatible backcast);
catalog MK.C02, MK.C03 (substrate); ERRATA MK-14 (rank ≤ min(N, T − 1)).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.econometrics.covariance import (
    BACKCAST_LAMBDA, BACKCAST_TAU, EWMACov, backcast_weights, cov_to_corr, ewma_cov, sample_cov,
)
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ
from dlab.volforecast.ewma import ewma_variance

PANEL = econ.fixture_cov_panel()


def _mtol(m, rtol: float = 1e-12) -> dict:
    """rtol plus an absolute floor at 1e-2·rtol of the largest entry (near-zero off-diagonals)."""
    return {"rtol": rtol, "atol": rtol * 1e-2 * float(np.max(np.abs(m)))}


def _random_panel(T: int = 400, N: int = 5, seed: int = 20261125) -> np.ndarray:
    rng = np.random.default_rng(seed)
    L = np.tril(rng.standard_normal((N, N))) * 0.01 + np.eye(N) * 0.01
    return rng.standard_normal((T, N)) @ L.T


def test_defaults_are_the_arch_rule():
    assert BACKCAST_TAU == econ.BACKCAST_TAU == 75
    assert_close(BACKCAST_LAMBDA, econ.BACKCAST_LAMBDA, rtol=1e-15)


@pytest.mark.parametrize("n", [1, 2, 10, 74, 75, 76, 500, 10_000])
def test_matches_the_oracle_and_the_closed_form(n):
    w = backcast_weights(n)
    m = min(75, n)
    assert w.shape == (m,) and w.dtype == np.float64
    assert_close(w, econ.backcast_weights(n), rtol=1e-14)
    lam = 0.94
    closed = lam ** np.arange(m) * (1.0 - lam) / (1.0 - lam ** m)
    assert_close(w, closed, rtol=1e-13)
    assert_close(w.sum(), 1.0, rtol=1e-15)


@pytest.mark.parametrize("tau, lam", [(10, 0.94), (75, 0.5), (200, 0.99), (5, 1.0)])
def test_tau_and_lambda_keywords(tau, lam):
    w = backcast_weights(500, tau=tau, lam=lam)
    assert_close(w, econ.backcast_weights(500, tau=tau, lam=lam), rtol=1e-14)
    if lam == 1.0:
        assert_close(w, np.full(tau, 1.0 / tau), rtol=1e-15)


def test_returns_a_fresh_array():
    a = backcast_weights(100)
    a[0] = 0.0
    assert_close(backcast_weights(100)[0], econ.backcast_weights(100)[0], rtol=1e-14)


@pytest.mark.parametrize("args, kw, name", [
    ((0,), {}, "n"), ((-1,), {}, "n"), ((10.0,), {}, "n"), ((True,), {}, "n"),
    ((10,), {"tau": 0}, "tau"), ((10,), {"tau": 2.5}, "tau"),
    ((10,), {"lam": 0.0}, "lam"), ((10,), {"lam": 1.5}, "lam"), ((10,), {"lam": float("nan")}, "lam"),
    ((10,), {"lam": float("inf")}, "lam"), ((10,), {"lam": True}, "lam"),
])
def test_refusals_name_the_argument(args, kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        backcast_weights(*args, **kw)


# --------------------------------------------------------------------------------------------- #
# sample_cov (G-COV; catalog MK.C02)
# --------------------------------------------------------------------------------------------- #
def test_g_cov_sample_cov_matches_the_loop_oracle_and_numpy():
    S = sample_cov(PANEL)
    o = econ.sample_cov(PANEL)
    assert isinstance(S, np.ndarray) and S.shape == (3, 3) and S.dtype == np.float64
    assert_close(S, o, **_mtol(o), label="loop oracle")
    assert_close(S, np.cov(PANEL, rowvar=False), **_mtol(o), label="numpy.cov")
    assert_close(S, S.T, atol=1e-300, rtol=0.0, label="exactly symmetric")


@pytest.mark.parametrize("ddof", [0, 1, 5])
def test_ddof_is_honoured(ddof):
    Xr = _random_panel()
    o = econ.sample_cov(Xr, ddof=ddof)
    assert_close(sample_cov(Xr, ddof=ddof), o, **_mtol(o))
    assert_close(sample_cov(Xr, ddof=ddof), np.cov(Xr, rowvar=False, ddof=ddof), **_mtol(o))


def test_g_cov_info_matches_the_oracle():
    S, info = sample_cov(PANEL, return_info=True)
    o = econ.sample_cov_info(PANEL)
    assert (info["T"], info["N"], info["t_lt_n"], info["rank"]) == (o["T"], o["N"], o["t_lt_n"], o["rank"])
    assert (info["T"], info["N"], info["rank"]) == (30, 3, 3)
    assert_close(info["min_eig"], o["min_eig"], rtol=1e-12, label="min_eig")
    assert_close(info["cond"], o["cond"], rtol=1e-12, label="cond")
    assert info["constant_columns"] == () and info["duplicate_columns"] == ()
    assert info["n_dropped"] == 0 and info["singular_by_size"] is False
    assert {"T", "N", "t_lt_n", "rank", "cond", "min_eig", "constant_columns", "duplicate_columns",
            "n_dropped"} <= set(info)
    for key in ("T", "N", "rank", "n_dropped"):
        assert type(info[key]) is int, key
    for key in ("cond", "min_eig"):
        assert type(info[key]) is float, key
    with pytest.raises(TypeError):
        info["rank"] = 0                                  # read-only mapping
    assert_close(S, econ.sample_cov(PANEL), **_mtol(S))


def test_constant_and_duplicate_columns_are_named():
    Xr = _random_panel(T=60, N=3)
    Xd = np.column_stack([Xr, np.full(60, 0.002), Xr[:, 1]])        # col 3 constant, col 4 == col 1
    _, info = sample_cov(Xd, return_info=True)
    o = econ.sample_cov_info(Xd)
    assert info["constant_columns"] == o["constant_columns"] == (3,)
    assert info["duplicate_columns"] == o["duplicate_columns"] == ((1, 4),)
    assert info["rank"] == 3                              # 5 columns, a zero-variance one and a copy
    assert math.isinf(info["cond"])                       # numerically singular -> inf (never a 1e17 ratio)


@pytest.mark.parametrize("T, N, t_lt_n, singular, rank", [
    (3, 5, True, True, 2), (5, 5, False, True, 4), (6, 5, False, False, 5), (4, 5, True, True, 3),
])
def test_t_lt_n_and_the_mk14_size_rule(T, N, t_lt_n, singular, rank):
    """``t_lt_n`` is the contract's T < N flag; ERRATA MK-14: a demeaned covariance has rank ≤ min(N, T − 1),
    so Σ is singular already at T = N (``singular_by_size`` = T ≤ N, for every ddof)."""
    Xr = _random_panel(T=T, N=N, seed=7 + T)
    for ddof in (0, 1):
        _, info = sample_cov(Xr, ddof=ddof, return_info=True)
        assert info["t_lt_n"] is t_lt_n
        assert info["singular_by_size"] is singular
        assert info["rank"] == rank == np.linalg.matrix_rank(econ.sample_cov(Xr, ddof=ddof))
        if singular:
            assert math.isinf(info["cond"])


def test_single_asset_is_a_one_by_one_matrix():
    x = PANEL[:, 0]
    S = sample_cov(x)
    assert S.shape == (1, 1)
    assert_close(S[0, 0], np.var(x, ddof=1), rtol=1e-13)


def test_missing_drop_is_listwise_and_recorded():
    Xn = PANEL.copy()
    Xn[2, 0] = np.nan
    Xn[9, 2] = np.nan
    S, info = sample_cov(Xn, missing="drop", return_info=True)
    keep = np.setdiff1d(np.arange(30), [2, 9])
    o = econ.sample_cov(PANEL[keep])
    assert_close(S, o, **_mtol(o))
    assert info["n_dropped"] == 2 and info["T"] == 28
    assert list(info["dropped_rows"]) == [2, 9]
    assert sample_cov(Xn, missing="drop").shape == (3, 3)


def test_sample_cov_returns_a_fresh_array():
    a = sample_cov(PANEL)
    a[0, 0] = 1.0
    assert_close(sample_cov(PANEL)[0, 0], econ.sample_cov(PANEL)[0, 0], rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# cov_to_corr
# --------------------------------------------------------------------------------------------- #
def test_cov_to_corr_matches_the_oracle():
    S = econ.sample_cov(PANEL)
    corr, sd = cov_to_corr(S)
    oc, osd = econ.cov_to_corr(S)
    assert corr.shape == (3, 3) and sd.shape == (3,)
    assert_close(sd, osd, rtol=1e-14)
    assert_close(corr, oc, rtol=1e-13, atol=1e-15)
    assert_close(np.diag(corr), np.ones(3), rtol=1e-16, atol=1e-16)          # unit diagonal
    assert_close(corr, np.corrcoef(PANEL, rowvar=False), rtol=1e-12, atol=1e-14)
    assert_close(corr, corr.T, atol=1e-300, rtol=0.0, label="exactly symmetric")


def test_cov_to_corr_round_trip():
    S = sample_cov(_random_panel())
    corr, sd = cov_to_corr(S)
    assert_close(corr * np.outer(sd, sd), S, **_mtol(S, 1e-13))


# --------------------------------------------------------------------------------------------- #
# ewma_cov (G-COV EWMA; contract VF3, EC9)
# --------------------------------------------------------------------------------------------- #
def test_g_cov_ewma_matches_the_loop_oracle():
    res = ewma_cov(PANEL)
    o = econ.ewma_cov(PANEL)
    assert isinstance(res, EWMACov)
    assert res.cov.shape == (31, 3, 3)
    assert_close(res.cov, o, **_mtol(o, 1e-13), label="ewma loop oracle")
    # the stored full-precision golden (computed once by the oracle): rel 1e-11 across venvs (§13.4)
    assert_close(res.cov[-1], econ.GOLDENS["G-COV"].values["ewma_cov_last"], **_mtol(o, 1e-11))
    assert_close(res.cov[0], np.einsum("i,ij,ik->jk", econ.backcast_weights(30), PANEL[:30], PANEL[:30]),
                 **_mtol(o, 1e-13), label="Sigma_{1|0} = backcast")
    assert_close(res.lam, 0.94, rtol=1e-15)
    assert res.init == "backcast"
    assert res.diagnostics["n_backcast_lookahead"] == 30


def test_ewma_diagonal_equals_the_univariate_ewma_variance():
    Xr = _random_panel(T=300, N=4)
    res = ewma_cov(Xr)
    for j in range(4):
        assert_close(res.cov[:, j, j], econ.ewma_variance(Xr[:, j]), rtol=1e-13, label=f"column {j}")
    assert res.diagnostics["n_backcast_lookahead"] == 75


@pytest.mark.parametrize("lam", [0.94, 0.97, 0.5])
@pytest.mark.parametrize("panel", ["g_cov", "random"])
def test_wiring_ewma_cov_diagonal_equals_volforecast_ewma_variance(panel, lam):
    """G-COV wiring row (contract §2.4, after G4): diag Σ_{t+1|t} = the library EWMA variance path of each column
    (σ²_1 = the backcast, which uses τ = min(75, T) and λ_bc = 0.94 for every EWMA λ in both modules, VF3), on
    the 30 × 3 G-COV panel (T < 75: the backcast reads the whole sample) and on a 300 × 4 random panel."""
    X = PANEL if panel == "g_cov" else _random_panel(T=300, N=4)
    res = ewma_cov(X, lam=lam)
    for j in range(X.shape[1]):
        fr = ewma_variance(X[:, j], lam=lam)
        path = np.append(fr.sigma2, fr.sigma2_next)
        assert_close(res.cov[:, j, j], path, rtol=1e-13, label=f"column {j}")
        assert_close(res.cov[0, j, j], fr.backcast, rtol=1e-13, label=f"backcast {j}")
        assert fr.diagnostics["n_backcast_lookahead"] == res.diagnostics["n_backcast_lookahead"]


def test_wiring_ewma_cov_and_ewma_variance_on_a_p_labelled_series():
    from dlab.data import ReturnSeries

    dates = np.datetime64("2026-01-02") + np.arange(30)
    rs = ReturnSeries(dates, PANEL[:, 2])
    res = ewma_cov(rs)
    fr = ewma_variance(rs)
    assert res.measure == fr.measure == "P"
    assert_close(res.cov[:, 0, 0], np.append(fr.sigma2, fr.sigma2_next), rtol=1e-13)


@pytest.mark.parametrize("lam", [0.5, 0.97, 0.999])
def test_ewma_lambda(lam):
    Xr = _random_panel(T=120, N=3)
    o = econ.ewma_cov(Xr, lam=lam)
    assert_close(ewma_cov(Xr, lam=lam).cov, o, **_mtol(o, 1e-13))


def test_ewma_given_initial_matrix():
    Xr = _random_panel(T=120, N=3)
    S0 = econ.sample_cov(Xr[:20])
    res = ewma_cov(Xr, init=S0)
    o = econ.ewma_cov(Xr, init=S0)
    assert_close(res.cov, o, **_mtol(o, 1e-13))
    assert res.init == "given" and res.diagnostics["n_backcast_lookahead"] == 0


def test_ewma_one_dimensional_input():
    x = PANEL[:, 1]
    res = ewma_cov(x)
    assert res.cov.shape == (31, 1, 1)
    assert_close(res.cov[:, 0, 0], econ.ewma_variance(x), rtol=1e-13)


def test_ewma_is_point_in_time_beyond_the_backcast_window():
    """Σ_{t+1|t} uses r_0 … r_t plus the backcast's first min(75, T) observations (VF3 look-ahead, recorded
    as ``n_backcast_lookahead``): with T ≥ 75, perturbing or appending data after t₀ ≥ 75 leaves
    Σ_{1|0} … Σ_{t₀+1|t₀} identical."""
    Xr = _random_panel(T=300, N=3)
    base = ewma_cov(Xr).cov
    t0 = 150
    Xp = Xr.copy()
    Xp[t0 + 1:] *= 3.0
    pert = ewma_cov(Xp).cov
    assert_close(pert[:t0 + 2], base[:t0 + 2], atol=1e-15, rtol=0.0, label="future perturbation")
    assert not np.allclose(pert[t0 + 2], base[t0 + 2])
    app = ewma_cov(np.vstack([Xr, _random_panel(T=50, N=3, seed=3)])).cov
    assert_close(app[:301], base, atol=1e-15, rtol=0.0, label="append")


def test_ewma_backcast_lookahead_is_recorded_for_short_samples():
    """With T < 75 the backcast reads the whole sample: Σ_{1|0} changes when data are appended (VF3)."""
    Xr = _random_panel(T=40, N=2)
    short = ewma_cov(Xr)
    longer = ewma_cov(np.vstack([Xr, _random_panel(T=40, N=2, seed=9)]))
    assert short.diagnostics["n_backcast_lookahead"] == 40
    assert longer.diagnostics["n_backcast_lookahead"] == 75
    assert not np.allclose(short.cov[0], longer.cov[0])


def test_ewma_result_object_contract():
    from dlab.data import ReturnSeries

    res = ewma_cov(PANEL)
    assert EWMACov.__dataclass_params__.frozen and not EWMACov.__dataclass_params__.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.lam = 0.5
    assert not res.cov.flags.writeable
    assert type(res.lam) is float
    assert res.measure == "P"
    assert {"cov", "lam"} <= set(res.units)
    with pytest.raises(TypeError):
        res.diagnostics["n_backcast_lookahead"] = 0
    assert ewma_cov(PANEL, measure="Q").measure == "Q"
    assert ewma_cov(PANEL, measure="traded").measure == "P"
    dates = np.datetime64("2026-01-02") + np.arange(30)
    rs = ReturnSeries(dates, PANEL[:, 0], measure="Q")
    q = ewma_cov(rs)
    assert q.measure == "Q"
    assert_close(q.cov[:, 0, 0], econ.ewma_variance(PANEL[:, 0]), rtol=1e-13)


# --------------------------------------------------------------------------------------------- #
# refusals (contract §0.2 D-inf; AGENTS no silent failure): every ValueError names the argument
# --------------------------------------------------------------------------------------------- #
_NAN_PANEL = PANEL.copy()
_NAN_PANEL[4, 1] = np.nan
_INF_PANEL = PANEL.copy()
_INF_PANEL[4, 1] = -np.inf


@pytest.mark.parametrize("X, kw, name", [
    (None, {}, "X"),
    (np.ones((4, 2, 2)), {}, "X"),
    (np.empty((10, 0)), {}, "X"),
    (PANEL > 0.0, {}, "X"),
    ([["a", "b"], ["c", "d"]], {}, "X"),
    (_NAN_PANEL, {}, "X"),
    (_INF_PANEL, {}, "X"),
    (_INF_PANEL, {"missing": "drop"}, "X"),
    (PANEL[:1], {}, "X"),
    (np.full((3, 2), np.nan), {"missing": "drop"}, "X"),
    (PANEL, {"ddof": -1}, "ddof"),
    (PANEL, {"ddof": 1.0}, "ddof"),
    (PANEL, {"ddof": True}, "ddof"),
    (PANEL, {"ddof": 30}, "ddof"),
    (PANEL, {"missing": "pairwise"}, "missing"),
    (PANEL, {"return_info": 1}, "return_info"),
])
def test_sample_cov_refusals_name_the_argument(X, kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        sample_cov(X, **kw)


@pytest.mark.parametrize("S, name", [
    (np.ones(3), "S"),
    (np.ones((2, 3)), "S"),
    (np.empty((0, 0)), "S"),
    (np.array([[1.0, np.nan], [np.nan, 1.0]]), "S"),
    (np.array([[1.0, np.inf], [np.inf, 1.0]]), "S"),
    (np.array([[1.0, 0.2], [0.2, 0.0]]), "S"),             # a zero variance
    (np.array([[1.0, 0.2], [0.2, -0.5]]), "S"),            # a negative variance
    (np.array([[1.0, 0.2], [0.3, 1.0]]), "S"),             # not symmetric
    (np.eye(2, dtype=bool), "S"),
    (None, "S"),
])
def test_cov_to_corr_refusals_name_the_argument(S, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        cov_to_corr(S)


def test_cov_to_corr_accepts_rounding_asymmetry():
    S = econ.sample_cov(PANEL)
    Sa = S.copy()
    Sa[0, 1] *= 1.0 + 1e-15
    corr, _ = cov_to_corr(Sa)
    assert_close(corr, econ.cov_to_corr(S)[0], rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("X, kw, name", [
    (None, {}, "X"),
    (np.ones((4, 2, 2)), {}, "X"),
    (np.empty((0, 2)), {}, "X"),
    (np.empty((10, 0)), {}, "X"),
    (PANEL > 0.0, {}, "X"),
    (_NAN_PANEL, {}, "X"),
    (_INF_PANEL, {}, "X"),
    (PANEL, {"lam": 0.0}, "lam"),
    (PANEL, {"lam": 1.0}, "lam"),
    (PANEL, {"lam": 1.5}, "lam"),
    (PANEL, {"lam": np.nan}, "lam"),
    (PANEL, {"lam": True}, "lam"),
    (PANEL, {"lam": "0.94"}, "lam"),
    (PANEL, {"init": "sample"}, "init"),
    (PANEL, {"init": None}, "init"),
    (PANEL, {"init": np.eye(2)}, "init"),
    (PANEL, {"init": np.array([[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])}, "init"),
    (PANEL, {"init": np.diag([1.0, -1.0, 1.0])}, "init"),
    (PANEL, {"init": np.diag([1.0, np.nan, 1.0])}, "init"),
    (PANEL, {"measure": "nonsense"}, "measure"),
])
def test_ewma_cov_refusals_name_the_argument(X, kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        ewma_cov(X, **kw)


def test_ewma_cov_refuses_a_contradicting_measure():
    from dlab.data import ReturnSeries

    rs = ReturnSeries(np.datetime64("2026-01-02") + np.arange(30), PANEL[:, 0], measure="Q")
    with pytest.raises(ValueError, match=r"\bmeasure\b"):
        ewma_cov(rs, measure="P-forecast:ewma")
