"""dlab.greeks.numerical on Black-Scholes: agreement with dlab.greeks.bsm (an independently
validated closed form, contract §4), O(h^2) convergence, Richardson, mixed-partial symmetry,
ERRATA GP-10 / GP-15 / MS-23 / MS-27 (central, tau-capped time step), and the degenerate cells
(T = 0, sigma = 0, S = 0) including owner decision R2 (Dirac gamma is NaN + a warning).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.core.result import FIRST_ORDER, GREEK_FIELDS
from dlab.greeks import bsm
from dlab.greeks.numerical import BumpConfig, numerical_greeks
from dlab.tests._helpers import assert_close, loglog_slope
from dlab.tests.greeks import _bsm_oracle as orc

# grid: 5 spots x 4 expiries x 3 vols x 2 (r, q) carry sets x 2 rights, b != r included
S_G = np.array([70.0, 90.0, 100.0, 112.0, 140.0])
T_G = np.array([0.05, 0.25, 1.0, 3.0])
SIG_G = np.array([0.1, 0.25, 0.6])
RQ = [(0.05, 0.02), (-0.01, 0.03)]
K0 = 100.0


def _grid(right):
    S, T, sig = np.meshgrid(S_G, T_G, SIG_G, indexing="ij")
    return S, T, sig


def _scale(S, K, T, r, q):
    """Natural price scale of a cell (positive, never 0)."""
    return S * np.exp(-q * T) + K * np.exp(-r * T)


# per-field tolerance: |num - bsm| <= ATOL[f] * P / S^k + RTOL[f] * |bsm|   (k = spot order)
# measured worst err/tol on this grid: first order <= 0.28, second <= 0.07, third <= 0.14
# (i.e. >= 3.5x margin; relative errors where |Greek| is not ~0: first order <= 1.4e-5,
# second <= 2.6e-5, third <= 3.4e-3).
_SPOT_ORDER = {"delta": 1, "gamma": 2, "vanna": 1, "charm": 1, "speed": 3, "zomma": 2,
               "color": 2}
_TOL = {  # (atol in units of the price scale, rtol)
    "delta": (3e-7, 3e-6), "gamma": (1e-6, 1e-5), "vega": (3e-7, 3e-6), "theta": (3e-7, 3e-5),
    "rho": (3e-7, 3e-6), "epsilon": (3e-7, 3e-6),
    "vanna": (1e-5, 1e-4), "volga": (1e-5, 1e-4), "charm": (1e-5, 1e-4), "veta": (1e-5, 1e-4),
    "speed": (1e-3, 1e-2), "zomma": (1e-3, 1e-2), "color": (1e-3, 1e-2), "ultima": (1e-3, 1e-2),
}


@pytest.mark.parametrize("r,q", RQ)
@pytest.mark.parametrize("right", ["call", "put"])
def test_matches_bsm_every_field(r, q, right):
    S, T, sig = _grid(right)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = numerical_greeks("black_scholes", S, K0, T, r, sig, q, right, names="all")
    ref = bsm.greeks(S, K0, T, r, sig, q, right, order=3)
    P = _scale(S, K0, T, r, q)
    for f in GREEK_FIELDS:
        a, rt = _TOL[f]
        k = _SPOT_ORDER.get(f, 0)
        err = np.abs(getattr(g, f) - getattr(ref, f))
        tol = a * P / S**k + rt * np.abs(getattr(ref, f))
        assert np.all(err <= tol), (f, float(np.max(err / tol)))
    assert g.extras["diagnostics"]["warnings"] == []


def test_first_order_matches_independent_oracle():
    """First-order Greeks against the erfc-based oracle (independent of dlab math), ~1e-6 mixed."""
    S, T, sig = _grid("call")
    P = _scale(S, K0, T, 0.05, 0.02)
    for right in ("call", "put"):
        g = numerical_greeks("black_scholes", S, K0, T, 0.05, sig, 0.02, right)
        for got, want, a in ((g.delta, orc.delta(S, K0, T, 0.05, sig, 0.02, right), 1e-7 * P / S),
                             (g.gamma, orc.gamma(S, K0, T, 0.05, sig, 0.02), 1e-6 * P / S**2),
                             (g.vega, orc.vega(S, K0, T, 0.05, sig, 0.02), 1e-7 * P)):
            err = np.abs(got - want)
            assert np.all(err <= a + 1e-5 * np.abs(want)), float(np.max(err))


def test_relative_accuracy_first_order_reproduces_gv_c02_a1():
    """Catalog GV.C02 acceptance: 'reproduce A1 rel 1e-5 on BS' at representative cells
    (avoiding cells where a Greek is ~0, where a relative check is meaningless)."""
    cells = [(100.0, 100.0, 1.0, 0.05, 0.2, 0.0), (49.0, 50.0, 20 / 52, 0.05, 0.2, 0.0),
             (105.0, 95.0, 0.5, 0.05, 0.3, 0.02), (100.0, 120.0, 2.0, 0.01, 0.4, 0.03)]
    for S, K, T, r, sig, q in cells:
        for right in ("call", "put"):
            g = numerical_greeks("black_scholes", S, K, T, r, sig, q, right)
            ref = bsm.greeks(S, K, T, r, sig, q, right, order=1)
            for f in FIRST_ORDER:
                assert_close(getattr(g, f), getattr(ref, f), rtol=1e-5, label=f"{f} {S} {K}")


def test_hull_goldens_through_engine():
    """Hull 49/50/20-week call (r = 5%, sigma = 20%): delta 0.5216, gamma 0.06554, vega 12.105,
    theta -4.3053 per year, rho 8.9070 (textbook values; contract §4)."""
    g = numerical_greeks("black_scholes", 49.0, 50.0, 20 / 52, 0.05, 0.2, 0.0, "call")
    assert_close(g.delta, 0.5216, atol=5e-5)
    assert_close(g.gamma, 0.06554, atol=5e-6)
    assert_close(g.vega, 12.105, atol=5e-4)
    assert_close(g.theta, -4.3053, atol=5e-4)
    assert_close(g.rho, 8.9070, atol=5e-4)


# --------------------------------------------------------------------------- convergence order


def _errs(field, factors, make_bumps, cell, names):
    S, K, T, r, sig, q, right = cell
    ref = getattr(bsm.greeks(S, K, T, r, sig, q, right, order=3), field)
    return np.array([getattr(numerical_greeks("black_scholes", S, K, T, r, sig, q, right,
                                              names=names, bumps=make_bumps(x)), field) - ref
                     for x in factors])


CELL = (100.0, 105.0, 0.75, 0.04, 0.3, 0.015, "call")
HS = np.array([0.02, 0.01, 0.005, 0.0025])


@pytest.mark.parametrize("field,mk", [
    ("delta", lambda x: BumpConfig(spot_rel=x)),
    ("gamma", lambda x: BumpConfig(spot_rel=x)),
    ("vega", lambda x: BumpConfig(sigma_abs=x)),
    ("volga", lambda x: BumpConfig(sigma_abs=x)),
    ("rho", lambda x: BumpConfig(rate_abs=5 * x)),
    ("epsilon", lambda x: BumpConfig(div_abs=5 * x)),
    ("theta", lambda x: BumpConfig(t_floor=1e-9, t_rel=x, t_cap=x)),
    ("vanna", lambda x: BumpConfig(spot_rel=x, sigma_abs=x)),
    ("charm", lambda x: BumpConfig(spot_rel=x, t_floor=1e-9, t_rel=x, t_cap=x)),
])
def test_central_differences_are_second_order(field, mk):
    err = _errs(field, HS, mk, CELL, (field,))
    slope = loglog_slope(HS, err)
    assert 1.85 <= slope <= 2.15, (field, slope, err)


@pytest.mark.parametrize("field,mk", [
    ("delta", lambda x, rich: BumpConfig(spot_rel=x, richardson=rich)),
    ("gamma", lambda x, rich: BumpConfig(spot_rel=x, richardson=rich)),
    ("vega", lambda x, rich: BumpConfig(sigma_abs=x, richardson=rich)),
    ("theta", lambda x, rich: BumpConfig(t_floor=1e-9, t_rel=x, t_cap=x, richardson=rich)),
])
def test_richardson_is_fourth_order_and_more_accurate(field, mk):
    hs = np.array([0.02, 0.01, 0.005])
    plain = _errs(field, hs, lambda x: mk(x, False), CELL, (field,))
    rich = _errs(field, hs, lambda x: mk(x, True), CELL, (field,))
    assert np.all(np.abs(rich) < np.abs(plain) / 10)
    assert 3.6 <= loglog_slope(hs, rich) <= 4.4, rich


def test_richardson_flag_recorded():
    g = numerical_greeks("black_scholes", 100.0, 100.0, 1.0, 0.05, 0.2,
                         bumps=BumpConfig(richardson=True))
    assert g.extras["diagnostics"]["richardson"] is True


# --------------------------------------------------------------------------- symmetry (Schwarz)


@pytest.mark.parametrize("cell", [(100.0, 100.0, 1.0, 0.05, 0.2, 0.02, "call"),
                                  (90.0, 110.0, 0.3, -0.01, 0.45, 0.03, "put")])
def test_mixed_partial_symmetry(cell):
    """vanna = d(vega)/dS = d(delta)/dsigma; charm = d(delta)/dt = d(theta)/dS;
    veta = d(vega)/dt = d(theta)/dsigma: the 4-point stencil vs differences of independently
    computed numerical first-order Greeks along the other axis."""
    S, K, T, r, sig, q, right = cell
    g = numerical_greeks("black_scholes", S, K, T, r, sig, q, right, names="all")

    def first(field, **kw):
        a = dict(S=S, K=K, T=T, r=r, sigma=sig, q=q, right=right)
        a.update(kw)
        return getattr(numerical_greeks("black_scholes", **a, names=(field,)), field)

    h, k, hT = 1e-3 * S, 1e-3, 1e-3 * T
    vanna_a = (first("vega", S=S + h) - first("vega", S=S - h)) / (2 * h)
    vanna_b = (first("delta", sigma=sig + k) - first("delta", sigma=sig - k)) / (2 * k)
    charm_a = -(first("delta", T=T + hT) - first("delta", T=T - hT)) / (2 * hT)
    charm_b = (first("theta", S=S + h) - first("theta", S=S - h)) / (2 * h)
    veta_a = -(first("vega", T=T + hT) - first("vega", T=T - hT)) / (2 * hT)
    veta_b = (first("theta", sigma=sig + k) - first("theta", sigma=sig - k)) / (2 * k)
    for x, y, z, name in ((g.vanna, vanna_a, vanna_b, "vanna"),
                          (g.charm, charm_a, charm_b, "charm"),
                          (g.veta, veta_a, veta_b, "veta")):
        assert_close(y, z, atol=1e-5 * max(1.0, abs(z)), rtol=1e-4, label=name + " a vs b")
        assert_close(x, z, atol=1e-5 * max(1.0, abs(z)), rtol=1e-4, label=name + " stencil")


# --------------------------------------------------------------------------- time step (MS-27)


@pytest.mark.parametrize("T", [1 / 1460, 1 / 730, 1 / 365, 2 / 365, 0.02])
@pytest.mark.parametrize("right", ["call", "put"])
def test_theta_near_expiry_has_no_ms23_bias(T, right):
    """ERRATA MS-27: with h_T = T/2 the ATM theta was +3.4% off at T <= 2/365; the MS-27 step
    h_T = min(max(1e-4, 1e-3 T), 0.01 T) leaves ~1e-5."""
    g = numerical_greeks("black_scholes", 100.0, 100.0, T, 0.05, 0.2, 0.0, right,
                         names=("theta", "charm", "veta", "color"))
    ref = bsm.greeks(100.0, 100.0, T, 0.05, 0.2, 0.0, right, order=3)
    assert_close(g.theta, ref.theta, rtol=5e-5)
    assert_close(g.charm, ref.charm, rtol=1e-3, atol=1e-6 / T)
    assert_close(g.veta, ref.veta, rtol=1e-3)
    assert_close(g.color, ref.color, rtol=1e-3)
    assert g.extras["diagnostics"]["h_T"] <= 0.01 * T + 1e-18


def test_theta_stencil_never_crosses_expiry_gp10():
    """GP-10 / GP-15: a central time difference whose lower leg stays above T (h_T <= 0.01 T),
    not the 1-day one-sided difference (relative error 1.3e-3 to 1.6e-2)."""
    for T in (0.05, 0.139, 0.25, 1.0):
        g = numerical_greeks("black_scholes", 100.0, 100.0, T, 0.05, 0.2, 0.0, "call",
                             names=("theta", "charm"))
        ref = bsm.greeks(100.0, 100.0, T, 0.05, 0.2, 0.0, "call", order=2)
        assert_close(g.theta, ref.theta, rtol=1e-5)
        assert_close(g.charm, ref.charm, rtol=1e-3)


# --------------------------------------------------------------------------- degenerate cells


def test_expiry_off_strike_matches_bsm_limits_one_sided():
    """T = 0: theta is a one-sided (forward) time difference; off the strike it equals the
    limit w (q S - r K) 1[ITM] (0 out of the money); delta the spot-moneyness limit."""
    S = np.array([80.0, 95.0, 105.0, 120.0])
    for right in ("call", "put"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            g = numerical_greeks("black_scholes", S, 100.0, 0.0, 0.05, 0.2, 0.02, right,
                                 names=("delta", "gamma", "vega", "theta", "rho", "epsilon"))
        ref = bsm.greeks(S, 100.0, 0.0, 0.05, 0.2, 0.02, right, order=1)
        for f in ("delta", "gamma", "vega", "rho", "epsilon"):
            assert_close(getattr(g, f), getattr(ref, f), atol=1e-6, label=f)
        assert_close(g.theta, ref.theta, atol=1e-3 * 100, rtol=1e-3)
        assert g.extras["diagnostics"]["warnings"] == []


def test_expiry_at_strike_r2_gamma_and_theta_nan_delta_half():
    """R2: at T = 0, S = K gamma is a Dirac mass -> NaN plus a warning; theta diverges -> NaN;
    the symmetric delta is the half convention w/2 (same as every engine)."""
    for right, w in (("call", 1.0), ("put", -1.0)):
        g = numerical_greeks("black_scholes", 100.0, 100.0, 0.0, 0.05, 0.2, 0.02, right,
                             names=("delta", "gamma", "theta", "speed", "charm"))
        assert_close(g.delta, 0.5 * w, atol=1e-12)
        for f in ("gamma", "theta", "speed", "charm"):
            assert np.isnan(getattr(g, f)), f
        msgs = " ".join(g.extras["diagnostics"]["warnings"])
        assert "gamma" in msgs and "R2" in msgs and "theta" in msgs


def test_expiry_near_strike_stencil_straddling_kink_is_nan_not_plausible():
    """A spot stencil that straddles the T = 0 payoff kink would return a plausible-looking wrong
    delta / gamma (e.g. 0.75 instead of 1): NaN plus a warning instead."""
    S = np.array([100.0 * (1 + 5e-5), 100.0 * (1 + 1.5e-4), 100.0 * (1 + 0.01)])
    g = numerical_greeks("black_scholes", S, 100.0, 0.0, 0.05, 0.2, 0.0, "call",
                         names=("delta", "gamma"))
    assert np.isnan(g.delta[0]) and np.isnan(g.gamma[0])
    assert np.isnan(g.delta[1]) and np.isnan(g.gamma[1])
    assert_close(g.delta[2], 1.0, atol=1e-9)
    assert_close(g.gamma[2], 0.0, atol=1e-9)
    assert any("delta" in m for m in g.extras["diagnostics"]["warnings"])


def test_tiny_positive_T_is_treated_as_expiry():
    """T in (0, 1e-12]: the pricers return the T = 0 limit there, so a central time stencil would
    read theta = 0; the engine steps forward from T instead (same numbers as T = 0)."""
    g0 = numerical_greeks("black_scholes", 120.0, 100.0, 0.0, 0.05, 0.2, 0.02, "call")
    g1 = numerical_greeks("black_scholes", 120.0, 100.0, 5e-13, 0.05, 0.2, 0.02, "call")
    assert_close(g1.theta, g0.theta, rtol=1e-6)
    assert_close(g0.theta, 0.02 * 120.0 - 0.05 * 100.0, rtol=1e-3)


def test_zero_vol_off_kink_matches_bsm_limits():
    """sigma = 0 (forward moneyness): one-sided sigma stencil; delta / theta / rho / epsilon equal
    the closed-form limits off the forward kink (ERRATA GP-14)."""
    S = np.array([90.0, 99.5, 101.0, 115.0])
    for right in ("call", "put"):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            g = numerical_greeks("black_scholes", S, 100.0, 1.0, 0.05, 0.0, 0.0, right)
        ref = bsm.greeks(S, 100.0, 1.0, 0.05, 0.0, 0.0, right, order=1)
        for f in FIRST_ORDER:
            assert_close(getattr(g, f), getattr(ref, f), atol=1e-5, rtol=1e-5, label=f)


def test_zero_vol_forward_kink_r2_and_one_sided_vega():
    """At the sigma = 0 forward kink (S e^{-qT} = K e^{-rT}) gamma is NaN (R2); vega is the
    finite one-sided limit S e^{-qT} sqrt(T) phi(0) (what bsm returns)."""
    S = 100.0                          # r == q: the forward kink sits exactly at S = K
    g = numerical_greeks("black_scholes", S, 100.0, 1.0, 0.03, 0.0, 0.03, "call",
                         names=("delta", "gamma", "vega", "speed"))
    ref = bsm.greeks(S, 100.0, 1.0, 0.03, 0.0, 0.03, "call", order=1)
    assert np.isnan(g.speed)
    assert np.isnan(g.gamma)
    assert_close(g.vega, ref.vega, rtol=1e-4)
    assert_close(g.delta, ref.delta, atol=1e-6)
    assert any("gamma" in m for m in g.extras["diagnostics"]["warnings"])


def test_spot_zero_one_sided():
    """S = 0: forward spot stencil with h = spot_rel * K; the put has delta -e^{-qT}."""
    g = numerical_greeks("black_scholes", 0.0, 100.0, 1.0, 0.05, 0.2, 0.02, "put",
                         names=("delta", "gamma", "vega", "theta"))
    ref = bsm.greeks(0.0, 100.0, 1.0, 0.05, 0.2, 0.02, "put", order=1)
    assert_close(g.delta, -np.exp(-0.02), atol=1e-9)
    assert_close(g.gamma, 0.0, atol=1e-6)
    assert_close(g.vega, 0.0, atol=1e-9)
    assert_close(g.theta, ref.theta, rtol=1e-5)


def test_under_resolved_short_dated_cell_is_nan_not_wrong():
    """sigma sqrt(T) far below the spot step: the step-h and step-2h differences disagree, so
    the cell is NaN with a warning instead of a smeared gamma."""
    T = 1e-9                                       # sigma sqrt(T) = 6.3e-6 << h_S / S = 1e-4
    g = numerical_greeks("black_scholes", 100.0, 100.0, T, 0.05, 0.2, 0.0, "call",
                         names=("delta", "gamma"))
    assert np.isnan(g.gamma)
    assert g.extras["diagnostics"]["warnings"]
    # the same cell with a step well inside sigma sqrt(T) is resolved and correct
    g2 = numerical_greeks("black_scholes", 100.0, 100.0, T, 0.05, 0.2, 0.0, "call",
                          names=("delta", "gamma"), bumps=BumpConfig(spot_rel=1e-7))
    ref = bsm.greeks(100.0, 100.0, T, 0.05, 0.2, 0.0, "call", order=1)
    assert_close(g2.gamma, ref.gamma, rtol=1e-3)
    assert_close(g2.delta, ref.delta, rtol=1e-6)


def test_edge_grid_no_nan_except_flagged_cells():
    """Every NaN the engine returns on an edge grid is accompanied by a warning."""
    S = np.array([0.0, 50.0, 99.0, 100.0, 101.0, 200.0])[:, None, None]
    T = np.array([0.0, 1e-13, 1e-6, 1e-3, 1.0])[None, :, None]
    sig = np.array([0.0, 1e-13, 1e-3, 0.2])[None, None, :]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = numerical_greeks("black_scholes", S, 100.0, T, 0.03, sig, 0.01, "call", names="all")
    n_nan = sum(int(np.isnan(getattr(g, f)).sum()) for f in GREEK_FIELDS)
    assert np.all(np.isfinite(g.extras["price"]))
    if n_nan:
        assert g.extras["diagnostics"]["warnings"]
    for f in GREEK_FIELDS:
        assert not np.any(np.isinf(getattr(g, f))), f
