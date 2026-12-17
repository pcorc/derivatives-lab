"""HE5 / HE-G4 / HE-G5: Greeks of ``heston.price_grid(greeks=True)`` (Phase 7 contract §0.3 HE5, §4.2).

- HE-G4 (xi = 0 closed forms; R-exact): price, dv0, dtheta, parallel_var, vega_sqrt_v0, d_sqrt_theta,
  parallel_vol, dkappa, drho = 0 at rtol 1e-6; the one-sided dxi at xi -> 0+ (rho -0.6) at rtol 1e-4 against
  the oracle's two methods.
- HE-G5 (Derived): the four-way vega set, dkappa, rho_r, epsilon, theta, vega, parallel_var / _vol against
  the ``_p7_oracle`` central differences of an independent GL Lewis pricer (rtol 2e-6), puts against the
  same oracle computed in the test; vega = 2 sqrt(v0) dv0 (rtol 1e-6); the non-tautological Euler identity
  -tau Theta = r rho_r + q eps + kappa dkappa + theta dtheta + xi dxi + v0 dv0 (atol 1e-5).
- Wiring: on a multi-element grid the Greeks equal ``heston.price(greeks=True)`` called per (S, T) strike
  vector (same bump rules, node sets of different groupings).
- Limits (T <= 1e-12 with the R2 Dirac gamma, S = 0, NaN cells), R1 shapes and units.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc

PT = orc.G5_POINT
P5 = HestonParams(**{k: PT[k] for k in orc.PARAM_NAMES})
K5 = np.array(PT["K"])
G5 = orc.GOLDENS["HE-G5"].values
NEW_EXTRAS = ("rho_b", "d_sqrt_theta", "parallel_var", "parallel_vol")
ALL_EXTRAS = ("dv0", "dtheta", "dxi", "drho", "dkappa") + NEW_EXTRAS


def _g5(right="call"):
    return heston.price_grid(PT["S"], K5, PT["T"], PT["r"], PT["q"], right, params=P5, greeks=True)


# ---------------------------------------------------------------------------
# HE-G5 general point
# ---------------------------------------------------------------------------

@pytest.mark.crossval
def test_he_g5_four_way_vega_and_greeks_match_oracle_fd():
    res = _g5()
    g = res.greeks
    assert_close(res.price, G5["price"], rtol=1e-12, label="price")
    pairs = {"vega": "vega_sqrt_v0", "theta": "theta_t", "rho": "rho_r", "epsilon": "epsilon"}
    for lib, ora in pairs.items():
        assert_close(getattr(g, lib), G5[ora], rtol=2e-6, label=lib)
    for name in ("dv0", "dtheta", "dxi", "drho", "dkappa", "parallel_var", "parallel_vol", "d_sqrt_theta",
                 "rho_b"):
        assert_close(g.extras[name], G5[name], rtol=2e-6, label=name)
    assert g.vega_kind == "sqrt_v0"


@pytest.mark.crossval
def test_he_g5_puts_match_oracle_fd():
    res = _g5("put")
    fd = orc.fd_sensitivities(PT["S"], K5, PT["T"], PT["r"], PT["q"], *P5.as_kwargs().values(), right="put")
    g = res.greeks
    assert_close(res.price, fd["price"], rtol=1e-11, atol=1e-11 * PT["S"], label="put price")
    for lib, ora in {"vega": "vega_sqrt_v0", "theta": "theta_t", "rho": "rho_r", "epsilon": "epsilon"}.items():
        assert_close(getattr(g, lib), fd[ora], rtol=2e-6, atol=1e-7, label=lib)
    for name in ("dv0", "dtheta", "dxi", "drho", "dkappa", "parallel_var", "parallel_vol"):
        assert_close(g.extras[name], fd[name], rtol=2e-6, atol=1e-7, label=name)
    # put delta = call delta - e^{-qT}; vega-type Greeks equal the call's (parity is linear in S, K e^{-rT})
    c = _g5().greeks
    assert_close(g.delta, c.delta - math.exp(-PT["q"] * PT["T"]), atol=1e-14)
    assert_close(g.extras["dv0"], c.extras["dv0"], rtol=1e-9)


@pytest.mark.invariant
def test_vega_is_two_sqrt_v0_dv0():
    g = _g5().greeks
    assert_close(g.vega, 2.0 * math.sqrt(PT["v0"]) * g.extras["dv0"], rtol=1e-6)


@pytest.mark.invariant
@pytest.mark.parametrize("right", ["call", "put"])
def test_euler_identity_non_tautological(right):
    """Time scaling gives -tau Theta = r rho_r + q eps + kappa dkappa + theta dtheta + xi dxi + v0 dv0; every
    term is an independent bump (theta of the T legs, the parameter legs), so the identity tests them."""
    res = _g5(right)
    g, e = res.greeks, res.greeks.extras
    lhs = -PT["T"] * g.theta
    rhs = (PT["r"] * g.rho + PT["q"] * g.epsilon + PT["kappa"] * e["dkappa"] + PT["theta"] * e["dtheta"]
           + PT["xi"] * e["dxi"] + PT["v0"] * e["dv0"])
    assert_close(lhs, rhs, atol=1e-5, label="Euler identity")
    if right == "call":
        assert_close(lhs, G5["euler_lhs"], rtol=2e-6, label="LHS vs oracle")


@pytest.mark.invariant
def test_analytic_delta_and_derived_extras():
    res = _g5()
    g, e = res.greeks, res.greeks.extras
    # delta is analytic e^{-qT} P1: compare with a central difference of the oracle (independent)
    h = 1e-3
    up = orc.heston_call_gl(PT["S"] + h, K5, PT["T"], PT["r"], PT["q"], *P5.as_kwargs().values())
    dn = orc.heston_call_gl(PT["S"] - h, K5, PT["T"], PT["r"], PT["q"], *P5.as_kwargs().values())
    assert_close(g.delta, (up - dn) / (2 * h), rtol=1e-7)
    st, sv = math.sqrt(PT["theta"]), math.sqrt(PT["v0"])
    assert_close(e["d_sqrt_theta"], 2 * st * e["dtheta"], rtol=1e-15)
    assert_close(e["parallel_var"], e["dv0"] + e["dtheta"], rtol=1e-15)
    assert_close(e["parallel_vol"], 2 * sv * e["dv0"] + 2 * st * e["dtheta"], rtol=1e-15)


@pytest.mark.invariant
def test_gamma_matches_oracle_second_difference():
    g = _g5().greeks
    h = 0.05
    f = lambda s: orc.heston_call_gl(s, K5, PT["T"], PT["r"], PT["q"], *P5.as_kwargs().values())  # noqa: E731
    gamma = (f(PT["S"] + h) - 2 * f(PT["S"]) + f(PT["S"] - h)) / (h * h)
    assert_close(g.gamma, gamma, rtol=1e-5)


@pytest.mark.invariant
def test_parallel_var_raises_expected_integrated_variance_by_dv_tau():
    """parallel_var shifts v0 and theta by the same dv: E^Q[Int v] moves by exactly dv tau (any kappa)."""
    T, dv = 0.75, 1e-3
    for p in (P5, P5.replace(kappa=0.3)):
        a = orc.int_var_mean(p.kappa, p.theta, p.v0, T)
        b = orc.int_var_mean(p.kappa, p.theta + dv, p.v0 + dv, T)
        assert_close(b - a, dv * T, rtol=1e-12)


# ---------------------------------------------------------------------------
# HE-G4 xi = 0
# ---------------------------------------------------------------------------

@pytest.mark.replication
def test_he_g4_xi_zero_closed_forms():
    """Exact replication of the xi = 0 closed forms (V = BS(sigma_bar); the four-way vega by the chain rule)."""
    p = orc.G4_POINT
    want = orc.xi0_closed_forms(p["S"], p["K"], p["T"], p["r"], p["q"], p["kappa"], p["theta"], p["v0"])
    hp = HestonParams(kappa=p["kappa"], theta=p["theta"], xi=0.0, rho=p["rho_for_dxi"], v0=p["v0"])
    res = heston.price_grid(p["S"], p["K"], p["T"], p["r"], p["q"], params=hp, greeks=True)
    g, e = res.greeks, res.greeks.extras
    assert isinstance(res.price, float) and isinstance(e["dxi"], float)
    assert_close(res.price, want["price"], rtol=1e-12)
    for name in ("dv0", "dtheta", "parallel_var", "d_sqrt_theta", "parallel_vol", "dkappa"):
        assert_close(e[name], want[name], rtol=1e-6, label=name)
    assert_close(g.vega, want["vega_sqrt_v0"], rtol=1e-6)
    assert e["drho"] == pytest.approx(0.0, abs=1e-15)
    # one-sided dxi at xi -> 0+: two oracle methods (cubic fit of forward differences; first-order expansion)
    stored = orc.GOLDENS["HE-G4"].values
    assert_close(e["dxi"], stored["dxi_at_zero"], rtol=1e-4)
    assert_close(e["dxi"], stored["dxi_first_order"], rtol=1e-4)
    args = (p["S"], p["K"], p["T"], p["r"], p["q"], p["kappa"], p["theta"], p["rho_for_dxi"], p["v0"])
    assert_close(e["dxi"], orc.dxi_at_zero_first_order(*args), rtol=1e-4)
    assert res.diagnostics["quadrature"] == "closed_form_bs_xi0"


@pytest.mark.replication
def test_xi_zero_put_and_grid_shapes():
    p = orc.G4_POINT
    hp = HestonParams(kappa=p["kappa"], theta=p["theta"], xi=0.0, rho=-0.6, v0=p["v0"])
    K = np.array([[90.0, 110.0]])
    S = np.array([[95.0], [105.0]])
    res = heston.price_grid(S, K, p["T"], p["r"], p["q"], "put", params=hp, greeks=True)
    assert res.price.shape == (2, 2) and res.greeks.extras["dxi"].shape == (2, 2)
    for i, s in enumerate(S[:, 0]):
        for j, k in enumerate(K[0]):
            cf = orc.xi0_closed_forms(float(s), float(k), p["T"], p["r"], p["q"], p["kappa"], p["theta"],
                                      p["v0"])
            put = cf["price"] - float(s) * math.exp(-p["q"] * p["T"]) + k * math.exp(-p["r"] * p["T"])
            assert_close(res.price[i, j], put, rtol=1e-12)
            assert_close(res.greeks.extras["dv0"][i, j], cf["dv0"], rtol=1e-6)
    assert np.all(np.isfinite(res.greeks.extras["dxi"]))


# ---------------------------------------------------------------------------
# wiring vs the scalar engine; limits; shapes; units
# ---------------------------------------------------------------------------

def test_wiring_grid_greeks_equal_scalar_engine_greeks():
    """Same bump rules as heston.price(greeks=True); one strike vector per (S, T) on the scalar side."""
    S = np.array([90.0, 100.0, 115.0])
    K = np.array([80.0, 95.0, 100.0, 125.0])
    T = np.array([0.1, 1.0])
    for right in ("call", "put"):
        res = heston.price_grid(S[:, None, None], K[None, :, None], T[None, None, :], 0.03, 0.01, right,
                                params=P5, greeks=True)
        for i, s in enumerate(S):
            for j, t in enumerate(T):
                sc = heston.price(float(s), K, float(t), 0.03, 0.01, right, greeks=True, **P5.as_kwargs())
                lab = f"{right} S={s} T={t}"
                assert_close(res.price[i, :, j], sc.price, atol=2e-12 * 200, label=lab)
                assert_close(res.greeks.delta[i, :, j], sc.greeks.delta, atol=1e-10, label=lab)
                assert_close(res.greeks.gamma[i, :, j], sc.greeks.gamma, atol=1e-6, label=lab)
                for f in ("vega", "theta", "rho"):
                    assert_close(getattr(res.greeks, f)[i, :, j], getattr(sc.greeks, f), rtol=1e-6,
                                 atol=1e-6, label=f"{lab} {f}")
                for name in ("dv0", "dtheta", "dxi", "drho", "dkappa"):
                    assert_close(res.greeks.extras[name][i, :, j], sc.greeks.extras[name], rtol=1e-6,
                                 atol=1e-6, label=f"{lab} {name}")


def test_single_cell_greeks_equal_scalar_engine_exactly():
    """One element per T group: identical node set and bump schedule as heston.price (wiring). The engines differ only
    in math.exp / math.expm1 (scalar) against np.exp / np.expm1 (grid), 1 ulp apart on AVX-512: exact up to the
    rounding of the price (e_v) divided by each Greek's own bump width."""
    res = heston.price_grid(100.0, 110.0, 0.5, 0.03, 0.01, params=P5, greeks=True)
    sc = heston.price(100.0, 110.0, 0.5, 0.03, 0.01, greeks=True, **P5.as_kwargs())
    # e_v = eps S bounds the rounding of the two cancelled legs (measured 3.6e-15 on the price); measured / tolerance
    # <= 0.33 for every key (gamma 7.1e-11 of 2.2e-10, theta 7.1e-12 of 2.2e-11, rho 3.6e-11 of 1.1e-10)
    e_v = np.finfo(float).eps * 100.0
    h = 1e-4                                   # spot_rel, r and parameter step of the bump schedule (HE5)
    tol = {"delta": 1e-15, "gamma": e_v / (100.0 * h) ** 2, "vega": e_v / (2e-3 * math.sqrt(P5.v0)),
           "theta": e_v / (2e-3 * 0.5), "rho": e_v / (2.0 * h)}
    assert_close(res.price, sc.price, atol=e_v, label="price")
    for f in ("delta", "gamma", "vega", "theta", "rho"):
        assert_close(getattr(res.greeks, f), getattr(sc.greeks, f), atol=tol[f], label=f)
    for name in ("dv0", "dtheta", "dxi", "drho", "dkappa"):
        assert_close(res.greeks.extras[name], sc.greeks.extras[name], atol=e_v / (2.0 * h), label=name)


def test_v0_override_greeks_use_each_cells_v0():
    v = np.array([0.01, 0.03, 0.09])
    res = heston.price_grid(100.0, 105.0, 0.5, 0.03, 0.01, params=P5, v0=v, greeks=True)
    for i, vi in enumerate(v):
        sc = heston.price(100.0, 105.0, 0.5, 0.03, 0.01, greeks=True, **P5.replace(v0=float(vi)).as_kwargs())
        assert_close(res.greeks.vega[i], sc.greeks.vega, rtol=1e-6)
        assert_close(res.greeks.extras["dv0"][i], sc.greeks.extras["dv0"], rtol=1e-6)


def test_expiry_zero_spot_and_nan_cells():
    S = np.array([100.0, 120.0, 0.0, np.nan, 100.0])
    T = np.array([0.0, 0.0, 0.5, 0.5, 0.5])
    K = 100.0
    for right in ("call", "put"):
        res = heston.price_grid(S, K, T, 0.03, 0.01, right, params=P5, greeks=True)
        g, e = res.greeks, res.greeks.extras
        sign = 1.0 if right == "call" else -1.0
        # T = 0: payoff, half-delta at the kink, Dirac gamma NaN (R2), theta NaN, others 0
        assert g.delta[0] == pytest.approx(0.5 * sign)
        assert np.isnan(g.gamma[0]) and np.isnan(g.theta[0]) and np.isnan(g.theta[1])
        assert g.delta[1] == pytest.approx(1.0 if right == "call" else 0.0)
        assert g.gamma[1] == 0.0 and g.vega[1] == 0.0 and e["dv0"][1] == 0.0 and g.epsilon[1] == 0.0
        assert any("Dirac" in w for w in res.diagnostics["warnings"])
        # S = 0 limits
        dr = math.exp(-0.03 * 0.5)
        if right == "call":
            assert res.price[2] == 0.0 and g.delta[2] == 0.0 and g.theta[2] == 0.0 and g.rho[2] == 0.0
        else:
            assert_close(res.price[2], K * dr, rtol=1e-15)
            assert_close(g.delta[2], -math.exp(-0.01 * 0.5), rtol=1e-15)
            assert_close(g.theta[2], 0.03 * K * dr, rtol=1e-15)
            assert_close(g.rho[2], -0.5 * K * dr, rtol=1e-15)
            assert_close(e["rho_b"][2], -0.5 * K * dr, rtol=1e-15)
        # NaN input cell: every Greek NaN
        for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
            assert np.isnan(getattr(g, f)[3])
        assert all(np.isnan(e[k][3]) for k in ALL_EXTRAS)
        # regular cell finite
        assert all(np.isfinite(getattr(g, f)[4]) for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"))


def test_quadrature_nan_cells_get_nan_greeks():
    """A cell whose quadrature fails (|kappa - rho xi| T beyond the HP-18 range) is NaN with NaN Greeks."""
    p = HestonParams(kappa=0.5, theta=0.04, xi=1.0, rho=0.9, v0=0.04)        # kappa - rho xi = -0.4
    res = heston.price_grid(100.0, np.array([90.0, 110.0]), np.array([1.0, 1000.0]), 0.0, 0.0, params=p,
                            greeks=True)
    assert np.all(np.isfinite(res.price[:1])) and np.isnan(res.price[1])
    assert np.isfinite(res.greeks.gamma[0]) and np.isnan(res.greeks.gamma[1])
    assert np.isnan(res.greeks.extras["parallel_vol"][1])


def test_r1_shapes_with_greeks():
    s = heston.price_grid(100.0, 100.0, 0.5, 0.03, 0.01, params=P5, greeks=True)
    assert isinstance(s.price, float)
    for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
        assert isinstance(getattr(s.greeks, f), float), f
    assert all(isinstance(s.greeks.extras[k], float) for k in ALL_EXTRAS)
    for shape, K in (((1,), np.array([100.0])), ((3,), np.array([90.0, 100.0, 110.0])),
                     ((2, 2), np.array([[90.0, 100.0], [110.0, 120.0]]))):
        r = heston.price_grid(100.0, K, 0.5, 0.03, 0.01, params=P5, greeks=True)
        assert r.price.shape == shape
        for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
            assert getattr(r.greeks, f).shape == shape, f
        assert all(r.greeks.extras[k].shape == shape for k in ALL_EXTRAS)


def test_units_present_for_every_greek_and_extra():
    res = _g5()
    units = res.diagnostics["sensitivity_units"]
    for name in ("delta", "gamma", "vega", "theta", "rho", "epsilon") + ALL_EXTRAS:
        assert isinstance(units.get(name), str) and units[name], name
    assert set(res.greeks.extras) == set(ALL_EXTRAS)
    assert res.diagnostics["vega_kind"] == "sqrt_v0" and res.greeks.vega_kind == "sqrt_v0"
    assert res.diagnostics["greeks_nodes"] == "same quadrature nodes as the base price"
    assert res.measure == "Q-model:heston" and res.model_id == "heston"
    # units of the committed scalar engine are unchanged (the grid adds keys only)
    assert all(units[k] == heston._UNITS[k] for k in heston._UNITS)


def test_greeks_flag_validated():
    with pytest.raises(ValueError, match="greeks"):
        heston.price_grid(100.0, 100.0, 0.5, 0.03, 0.01, params=P5, greeks="yes")
