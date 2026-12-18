"""HE-G1 / HE1 / HE4 (prices): ``models.heston.price_grid`` (Phase 7 contract §4.1, §4.2).

- Wiring: the broadcast grid equals a loop of ``heston.price`` calls (one strike vector per (S, T, v0)) to
  2e-12 (S e^{-qT} + K e^{-rT}) (``test_wiring_*``; both engines target quad_tol 1e-12 of that scale on
  different node sets, so the comparison is not bitwise).
- Oracle: the Phase 1 stress lattice (tau 1h / 1d / 7d, deep strikes, kappa - rho xi < 0) against the
  independent Lewis oracle ``tests/oracles/heston_lewis.py`` at 1e-11 S, a Lewis GL check from
  ``_p7_oracle.heston`` for puts and for the v0 override, and the xi = 0 closed forms of ``_p7_oracle``.
"""
from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc
from dlab.tests.oracles.heston_lewis import heston_call_lewis

BASE = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
HP18 = dict(kappa=0.5, theta=0.04, xi=1.0, rho=0.9, v0=0.04)       # kappa - rho xi = -0.4
P_BASE = HestonParams(**BASE)
P_HP18 = HestonParams(**HP18)
R, Q = 0.03, 0.01


def _scale(S, K, T, r, q):
    return np.asarray(S) * np.exp(-np.asarray(q) * np.asarray(T)) + np.asarray(K) * np.exp(
        -np.asarray(r) * np.asarray(T))


# ---------------------------------------------------------------------------
# HE-G1 grid vs the scalar engine (wiring) and vs the Lewis oracle
# ---------------------------------------------------------------------------

SG = np.linspace(80.0, 120.0, 5)
KG = np.linspace(60.0, 140.0, 9)
TG = np.array([1.0 / 365, 7.0 / 365, 0.25, 1.0, 5.0])
VG = np.array([0.01, 0.04, 0.09])


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
def test_wiring_grid_equals_loop_of_scalar_prices(right):
    """HE-G1: 5 S x 9 K x 5 T x 3 v0 grid == 75 heston.price calls (9-strike vector each)."""
    S4, K4, T4, V4 = SG[:, None, None, None], KG[None, :, None, None], TG[None, None, :, None], \
        VG[None, None, None, :]
    res = heston.price_grid(S4, K4, T4, R, Q, right, params=P_BASE, v0=V4)
    assert res.price.shape == (5, 9, 5, 3)
    want = np.empty((5, 9, 5, 3))
    for i, s in enumerate(SG):
        for j, t in enumerate(TG):
            for m, v in enumerate(VG):
                kw = P_BASE.replace(v0=float(v)).as_kwargs()
                want[i, :, j, m] = heston.price(s, KG, t, R, Q, right, **kw).price
    assert np.all(np.isfinite(want))
    tol = 2e-12 * _scale(S4, K4, T4, R, Q)
    assert_close(res.price, want, atol=float(np.min(tol)), label="tol floor")   # sanity before cellwise
    err = np.abs(res.price - want)
    assert np.all(err <= tol), f"max err / tol = {np.max(err / tol):.3g}"
    assert np.all(res.diagnostics["quad_converged"])


@pytest.mark.crossval
@pytest.mark.parametrize("T", [1.0 / 8760, 1.0 / 365, 7.0 / 365], ids=["1h", "1d", "7d"])
def test_short_maturity_lattice_matches_lewis_oracle(T):
    """Phase 1 stress lattice (MS-08 / MS-19 / HP-11): sd-spaced strikes at 1h / 1d / 7d on two spots."""
    S = np.array([[100.0], [90.0]])
    z = np.array([-6, -4, -2, -1, 0, 1, 2, 4, 6], dtype=float)
    K = 100.0 * math.exp(R * T) * np.exp(z * math.sqrt(0.04 * T))
    res = heston.price_grid(S, K[None, :], T, R, 0.0, "call", params=P_BASE)
    for i, s in enumerate(S[:, 0]):
        want = heston_call_lewis(float(s), K, T, R, 0.0, **BASE)
        assert_close(res.price[i], want, atol=1e-11 * float(s), label=f"T={T} S={s}")
    assert np.all(res.diagnostics["quad_converged"])


@pytest.mark.crossval
def test_deep_strikes_match_lewis_oracle():
    """DO-01: K/S from 0.01 to 5 at T 1 in one group with near strikes (the panel width follows max |k|)."""
    S0, r, q = 745.38, 0.042, 0.0118
    p = dict(kappa=2.0, theta=0.0256, xi=0.5, rho=-0.7, v0=0.0256)
    K = np.array([0.01, 0.02, 0.03, 0.05, 0.08, 0.9, 1.0, 1.1, 3.0, 5.0]) * S0
    res = heston.price_grid(S0, K, 1.0, r, q, "call", params=HestonParams(**p))
    want = heston_call_lewis(S0, K, 1.0, r, q, **p)
    assert_close(res.price, want, atol=1e-11 * S0, label="deep strikes vs Lewis")


@pytest.mark.invariant
def test_deep_strike_at_one_hour_is_forward_intrinsic():
    T = 1.0 / 8760
    K = np.array([1.0, 50.0, 200.0])
    res = heston.price_grid(100.0, K, T, R, 0.0, "call", params=P_BASE)
    assert_close(res.price, np.maximum(100.0 - K * math.exp(-R * T), 0.0), atol=1e-11 * 100.0,
                 label="1h deep")


@pytest.mark.crossval
@pytest.mark.parametrize("T", [0.5, 10.0])
def test_negative_share_measure_reversion_matches_lewis(T):
    """HP-18 (kappa - rho xi < 0) with two spots and two v0 values in one T group."""
    K = np.array([25.0, 50.0, 80.0, 100.0, 125.0, 200.0, 400.0])
    S = np.array([100.0, 80.0])[:, None, None]
    V = np.array([0.04, 0.09])[None, :, None]
    res = heston.price_grid(S, K[None, None, :], T, R, 0.0, "call", params=P_HP18, v0=V)
    assert res.price.shape == (2, 2, 7)
    for i, s in enumerate((100.0, 80.0)):
        for m, v in enumerate((0.04, 0.09)):
            want = heston_call_lewis(s, K, T, R, 0.0, **dict(HP18, v0=v))
            assert_close(res.price[i, m], want, atol=1e-11 * s, label=f"HP-18 T={T} S={s} v0={v}")
    d = res.diagnostics
    assert np.all(d["quad_converged"]) and d["nan_cells"] == 0
    assert_close(d["kappa_minus_rho_xi"], -0.4, atol=1e-12)
    assert any("kappa - rho*xi" in w for w in d["warnings"])


@pytest.mark.crossval
def test_puts_and_v0_override_match_p7_lewis_oracle():
    """Calls and puts with an array right and a per-cell v0 against the _p7_oracle Lewis GL pricer."""
    S, T, r, q = 100.0, 0.75, 0.04, 0.015
    K = np.array([80.0, 100.0, 120.0])
    right = np.array(["call", "put", "put"])
    v0 = np.array([0.03, 0.05, 0.02])
    res = heston.price_grid(S, K, T, r, q, right, params=HestonParams(**dict(BASE, xi=0.5)), v0=v0)
    want = [float(orc.heston_price_gl(S, np.array([k]), T, r, q, rt, 2.0, 0.04, 0.5, -0.7, v)[0])
            for k, rt, v in zip(K, right, v0)]
    assert_close(res.price, want, atol=1e-11 * S, label="puts / v0 override vs oracle")


@pytest.mark.replication
def test_xi_zero_matches_closed_form():
    """Exact replication: the xi = 0 branch is Black-Scholes at the average variance (HE-G4 point)."""
    g = orc.G4_POINT
    cf = orc.xi0_closed_forms(g["S"], g["K"], g["T"], g["r"], g["q"], g["kappa"], g["theta"], g["v0"])
    p = HestonParams(kappa=g["kappa"], theta=g["theta"], xi=0.0, rho=-0.6, v0=g["v0"])
    res = heston.price_grid(g["S"], g["K"], g["T"], g["r"], g["q"], "call", params=p)
    assert isinstance(res.price, float)
    assert_close(res.price, cf["price"], rtol=1e-12, label="xi = 0 price")
    # v0 override on the closed-form branch, against the scalar engine (wiring)
    V = np.array([0.02, 0.03, 0.06])
    res2 = heston.price_grid(g["S"], g["K"], g["T"], g["r"], g["q"], "put", params=p, v0=V)
    want = [heston.price(g["S"], g["K"], g["T"], g["r"], g["q"], "put", **p.replace(v0=float(v)).as_kwargs()).price
            for v in V]
    assert_close(res2.price, want, rtol=1e-14, atol=1e-14)
    assert np.all(res2.diagnostics["quad_converged"])


def test_expiry_and_zero_spot_limits():
    K = np.array([90.0, 100.0, 110.0])
    S = np.array([[100.0], [0.0]])
    T = np.array([[0.0], [0.5]])
    right = np.array([["call"], ["put"]])
    res = heston.price_grid(S, K, T, R, Q, right, params=P_BASE)
    assert_close(res.price[0], np.maximum(100.0 - K, 0.0), atol=1e-15)
    assert_close(res.price[1], K * math.exp(-R * 0.5), rtol=1e-15)
    res_c = heston.price_grid(0.0, K, 0.5, R, Q, "call", params=P_BASE)
    assert_close(res_c.price, 0.0, atol=1e-300)
    res_p = heston.price_grid(100.0, K, 1e-13, R, Q, "put", params=P_BASE)
    assert_close(res_p.price, np.maximum(K - 100.0, 0.0), atol=1e-15)


# ---------------------------------------------------------------------------
# NaN propagation, R1 shapes, labels, diagnostics
# ---------------------------------------------------------------------------

def test_nan_cells_propagate_cell_by_cell():
    S = np.array([100.0, np.nan, 100.0, 100.0, 100.0, 100.0, 105.0])
    K = np.array([100.0, 100.0, np.nan, 100.0, 100.0, 100.0, 95.0])
    T = np.array([0.5, 0.5, 0.5, np.nan, 0.5, 0.5, 0.25])
    r = np.array([R, R, R, R, np.nan, R, R])
    v0 = np.array([0.04, 0.04, 0.04, 0.04, 0.04, np.nan, 0.05])
    res = heston.price_grid(S, K, T, r, Q, "call", params=P_BASE, v0=v0)
    nan = np.isnan(res.price)
    assert nan.tolist() == [False, True, True, True, True, True, False]
    clean = heston.price_grid(S[[0, 6]], K[[0, 6]], T[[0, 6]], R, Q, "call", params=P_BASE,
                              v0=v0[[0, 6]])
    assert_close(res.price[[0, 6]], clean.price, rtol=1e-14, atol=1e-14)
    d = res.diagnostics
    assert d["nan_cells"] == 5
    assert d["quad_converged"].tolist() == [True, False, False, False, False, False, True]
    assert np.all(np.isnan(d["quad_error_estimate"][1:6]))
    q_nan = heston.price_grid(100.0, K[:1], 0.5, R, np.nan, "put", params=P_BASE)
    assert np.isnan(q_nan.price[0])


def test_r1_shapes():
    s = heston.price_grid(100.0, 100.0, 0.5, R, Q, "call", params=P_BASE)
    assert type(s.price) is float
    assert type(s.diagnostics["quad_error_estimate"]) is float
    assert type(s.diagnostics["quad_converged"]) is bool
    one = heston.price_grid(100.0, [100.0], 0.5, R, Q, "call", params=P_BASE)
    assert isinstance(one.price, np.ndarray) and one.price.shape == (1,)
    assert one.diagnostics["quad_converged"].shape == (1,)
    n = heston.price_grid(100.0, np.array([90.0, 100.0, 110.0]), 0.5, R, Q, "call", params=P_BASE)
    assert n.price.shape == (3,)
    two = heston.price_grid(np.array([[95.0], [105.0]]), np.array([90.0, 100.0, 110.0]), 0.5, R, Q,
                            "call", params=P_BASE)
    assert two.price.shape == (2, 3)
    assert two.diagnostics["quad_error_estimate"].shape == (2, 3)
    # same nodes, but a (2, 3) grid and a (3,) chain reach BLAS with different shapes, so the quadrature sums in a
    # different order: a few eps S (2.1e-14 on numpy 1.26 OpenBLAS "Prescott", Xeon 8573C)
    assert_close(two.price[0], heston.price_grid(95.0, [90.0, 100.0, 110.0], 0.5, R, Q, "call",
                                                 params=P_BASE).price, atol=8 * np.finfo(float).eps * 100.0)
    s_r = heston.price_grid(100.0, 100.0, 0.5, R, Q, ["put"], params=P_BASE)   # an array right is ndim 1
    assert s_r.price.shape == (1,)
    s_v = heston.price_grid(100.0, 100.0, 0.5, R, Q, "call", params=P_BASE, v0=np.array(0.04))
    assert type(s_v.price) is float


def test_labels_and_diagnostics():
    res = heston.price_grid(100.0, np.array([90.0, 110.0]), np.array([0.25, 1.0]), R, Q, "call",
                            params=P_BASE)
    assert res.measure == "Q-model:heston" and res.model_id == "heston"
    assert res.greeks is None and res.stderr is None
    d = res.diagnostics
    assert d["engine"] == "grid"
    for key in ("quad_converged", "quad_error_estimate", "n_cf_table_passes", "n_refinements", "nan_cells",
                "feller_2kt_minus_xi2", "feller_satisfied", "kappa_minus_rho_xi", "sensitivity_units",
                "warnings"):
        assert key in d, key
    assert set(d["n_refinements"]) == {0.25, 1.0}
    assert all(isinstance(v, int) and v >= 0 for v in d["n_refinements"].values())
    assert d["n_cf_table_passes"] == sum(1 + v for v in d["n_refinements"].values())
    assert d["feller_satisfied"] is True
    assert_close(d["kappa_minus_rho_xi"], P_BASE.kappa_minus_rho_xi, rtol=1e-15)
    assert set(heston._UNITS) <= set(d["sensitivity_units"])
    assert np.all(d["quad_error_estimate"] <= 1e-12 * _scale(100.0, [90.0, 110.0], [0.25, 1.0], R, Q))


def test_feller_violation_prices_silently_with_flags():
    """HE3: pricing never warns about Feller (deviation (19)); the flags are in the diagnostics."""
    p = HestonParams(kappa=1.5, theta=0.06, xi=0.8, rho=-0.5, v0=0.03)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = heston.price_grid(100.0, np.array([90.0, 100.0]), 1.0, R, Q, "call", params=p)
    assert res.diagnostics["feller_satisfied"] is False
    assert_close(res.diagnostics["feller_2kt_minus_xi2"], -0.46, rtol=1e-13)
    want = heston.price(100.0, np.array([90.0, 100.0]), 1.0, R, Q, "call", **p.as_kwargs()).price
    assert_close(res.price, want, atol=2e-12 * 200.0)


def test_p_labelled_params_raise_naming_params():
    p = P_BASE.to_p(-0.5, provenance=None)
    with pytest.raises(ValueError, match="params"):
        heston.price_grid(100.0, 100.0, 0.5, R, Q, "call", params=p)


def test_duck_typed_params_without_measure_count_as_q():
    class Ducky:
        kappa, theta, xi, rho, v0 = 2.0, 0.04, 0.4, -0.7, 0.04
    a = heston.price_grid(100.0, [95.0, 105.0], 0.5, R, Q, "call", params=Ducky())
    b = heston.price_grid(100.0, [95.0, 105.0], 0.5, R, Q, "call", params=P_BASE)
    assert_close(a.price, b.price, rtol=1e-15, atol=1e-15)


def test_repeated_call_is_deterministic():
    args = (np.array([95.0, 100.0]), np.array([[80.0], [100.0], [125.0]]), np.array([[0.1], [0.1], [2.0]]))
    a = heston.price_grid(*args, R, Q, "put", params=P_BASE)
    b = heston.price_grid(*args, R, Q, "put", params=P_BASE)
    assert_close(a.price, b.price, rtol=1e-15, atol=1e-300)


# ---------------------------------------------------------------------------
# HE1: the scalar engines are frozen
# ---------------------------------------------------------------------------

def test_scalar_engine_signatures_are_frozen():
    sig = str(inspect.signature(heston.price))
    assert sig == ("(S, K, T, r, q=0.0, right: 'str' = 'call', kappa: 'float' = 2.0, theta: 'float' = 0.04, "
                   "xi: 'float' = 0.4, rho: 'float' = -0.7, v0: 'float' = 0.04, greeks: 'bool' = False, "
                   "u_max: 'float | None' = None, n_nodes: 'int | None' = None, *, quad_tol: 'float' = 1e-12, "
                   "max_nodes: 'int' = 262144) -> 'PricingResult'")
    names = list(inspect.signature(heston.price_mc).parameters)
    assert names == ["S", "K", "T", "r", "q", "right", "kappa", "theta", "xi", "rho", "v0", "n_paths",
                     "n_steps", "seed", "scheme", "martingale_correction"]  # M04: appended keyword-only
    pg = inspect.signature(heston.price_grid)
    assert list(pg.parameters) == ["S", "K", "T", "r", "q", "right", "params", "v0", "greeks", "quad_tol",
                                   "max_nodes"]
    assert all(pg.parameters[n].kind is inspect.Parameter.KEYWORD_ONLY
               for n in ("params", "v0", "greeks", "quad_tol", "max_nodes"))
    assert pg.parameters["quad_tol"].default == 1e-12 and pg.parameters["max_nodes"].default == 2 ** 18
