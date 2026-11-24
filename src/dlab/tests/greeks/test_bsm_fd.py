"""dlab.greeks.bsm closed forms vs central finite differences of an INDEPENDENT oracle.

Grid (catalog GV.C01 acceptance, >= 5x5x5x3): S/K in {0.7, 0.9, 1.0, 1.1, 1.3} x tau in {1/252,
0.05, 0.25, 1, 3} x sigma in {0.05, 0.15, 0.3, 0.6, 1.0} x (r, q) in {(5%, 2%), (3%, 3%) b = 0,
(-1%, 4%) b != r} x {call, put} = 750 cells, plus an index-level grid (S ~ 7450, K = 7500, GV-01)
and the ERRATA GV-01 points.

Oracle: ``_bsm_oracle`` (erfc-based price, delta, gamma, vega; no dlab math). Each Greek is
compared with a Richardson-extrapolated central difference (ERRATA GV-19: Richardson for third
order) of the oracle function one order below it:
    first order  <- price (delta, vega, theta, rho, epsilon, rho_b)
    second order <- oracle delta / vega (gamma, vanna both ways, volga, charm, veta) and price
    third order  <- oracle gamma / vega (speed, zomma, color, ultima) and, on a sub-grid, price.
Steps follow the d-scale of each cell so the stencil is resolved at tau = 1/252, sigma = 5%:
h_S = 1e-2 S v, h_sigma = 1e-2 sigma / (1 + |d1| + |d2|), h_tau = min(1e-5, tau/10) (ERRATA
GP-10 / GP-15), h_r = h_q = 1e-4. Tolerances are mixed, |a - fd| <= atol + rtol |fd| with a
per-order atol in units of the Greek's natural scale (ERRATA GP-01, GV-19: relative checks are
ill-posed where a Greek crosses 0 at d1 = 0 / d2 = 0 or underflows deep out of the money).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.tests._helpers import assert_close
from dlab.tests.greeks import _bsm_oracle as O

K0 = 100.0
_MONEY = np.array([0.7, 0.9, 1.0, 1.1, 1.3])
_TAU = np.array([1 / 252, 0.05, 0.25, 1.0, 3.0])
_SIG = np.array([0.05, 0.15, 0.3, 0.6, 1.0])
_RQ = [(0.05, 0.02), (0.03, 0.03), (-0.01, 0.04)]


def _grid(S_scale=K0, K=K0, money=_MONEY, tau=_TAU, sig=_SIG):
    cells = []
    for (r, q) in _RQ:
        for right in ("call", "put"):
            m, t, s = np.meshgrid(money, tau, sig, indexing="ij")
            n = m.size
            cells.append(dict(S=S_scale * m.ravel(), K=np.full(n, K), T=t.ravel(), r=np.full(n, r),
                              sigma=s.ravel(), q=np.full(n, q), right=np.full(n, right)))
    return {k: np.concatenate([c[k] for c in cells]) for k in cells[0]}


GRID = _grid()
INDEX_GRID = _grid(S_scale=7450.0, K=7500.0, money=np.array([0.97, 1.0, 1.03]),
                   tau=np.array([5 / 252, 0.25, 1.0]), sig=np.array([0.12, 0.18, 0.3]))


def _fd_reference(g):
    """FD reference values of every Greek on grid ``g`` (dict of arrays) from the oracle."""
    S, K, T, r, s, q, rt = (g[k] for k in ("S", "K", "T", "r", "sigma", "q", "right"))
    d1, d2 = O.d1d2(S, K, T, r, s, q)
    v = s * np.sqrt(T)
    hS = 1e-2 * S * v
    hs = 1e-2 * s / (1.0 + np.abs(d1) + np.abs(d2))
    ht = np.minimum(1e-5, T / 10.0)
    hr = 1e-4

    def P(S_=S, T_=T, r_=r, s_=s, q_=q):
        return O.price(S_, K, T_, r_, s_, q_, rt)

    def Dl(S_=S, T_=T, s_=s):
        return O.delta(S_, K, T_, r, s_, q, rt)

    def G(S_=S, T_=T, s_=s):
        return O.gamma(S_, K, T_, r, s_, q)

    def V(S_=S, T_=T, s_=s):
        return O.vega(S_, K, T_, r, s_, q)

    b = r - q
    return {
        "delta": O.fd1(lambda x: P(S_=x), S, hS),
        "vega": O.fd1(lambda x: P(s_=x), s, hs),
        "theta": -O.fd1(lambda x: P(T_=x), T, ht),
        "rho": O.fd1(lambda x: P(r_=x), r, hr),
        "epsilon": O.fd1(lambda x: P(q_=x), q, hr),
        "rho_b": O.fd1(lambda x: O.price(S, K, T, x, s, x - b, rt), r, hr),
        "gamma": O.fd1(lambda x: Dl(S_=x), S, hS),
        "gamma_px": O.fd2(lambda x: P(S_=x), S, 3 * hS),
        "vanna": O.fd1(lambda x: Dl(s_=x), s, hs),
        "vanna_S": O.fd1(lambda x: V(S_=x), S, hS),
        "volga": O.fd1(lambda x: V(s_=x), s, hs),
        "volga_px": O.fd2(lambda x: P(s_=x), s, 5 * hs),
        "charm": -O.fd1(lambda x: Dl(T_=x), T, ht),
        "veta": -O.fd1(lambda x: V(T_=x), T, ht),
        "speed": O.fd1(lambda x: G(S_=x), S, hS),
        "zomma": O.fd1(lambda x: G(s_=x), s, hs),
        "color": -O.fd1(lambda x: G(T_=x), T, ht),
        "ultima": O.fd2(lambda x: V(s_=x), s, 2 * hs),
    }


def _analytic(g, order=3):
    gv = bsm.greeks(g["S"], g["K"], g["T"], g["r"], g["sigma"], g["q"], g["right"], order=order)
    out = {f: getattr(gv, f) for f in bsm.ORDER_FIELDS[order]}
    out["rho_b"] = gv.extras["rho_b"]
    return out


def _scales(g):
    """Natural scale of each Greek (for the per-order atol): price ~ S; d/dx divides by x."""
    S, T, s = g["S"], g["T"], g["sigma"]
    v = s * np.sqrt(T)
    sc_S = S                                  # price
    return {
        "delta": 1.0, "vega": sc_S * np.sqrt(T), "theta": sc_S / np.maximum(T, 1e-2),
        "rho": sc_S * np.maximum(T, 1.0), "epsilon": sc_S * np.maximum(T, 1.0),
        "rho_b": sc_S * np.maximum(T, 1.0),
        "gamma": 1.0 / (S * v), "vanna": np.sqrt(T) / v, "volga": sc_S * np.sqrt(T) / s,
        "charm": 1.0 / T, "veta": sc_S * np.sqrt(T) / T,
        "speed": 1.0 / (S * v) ** 2, "zomma": 1.0 / (S * v * s), "color": 1.0 / (S * v * T),
        "ultima": sc_S * np.sqrt(T) / s**2,
    }


def _assert_mixed(a, ref, atol, rtol, label):
    """|a - ref| <= atol + rtol |ref| elementwise; atol may be an array (per-cell scale)."""
    a, ref = np.asarray(a, dtype=float), np.asarray(ref, dtype=float)
    err = np.abs(a - ref)
    ok = err <= atol + rtol * np.abs(ref)  # NaN fails
    if not np.all(ok):
        i = int(np.flatnonzero(~ok.ravel())[0])
        tol = np.broadcast_to(atol + rtol * np.abs(ref), a.shape).ravel()[i]
        raise AssertionError(f"{label}: {np.count_nonzero(~ok)}/{a.size} cells out of tolerance; "
                             f"first at {i}: actual={a.ravel()[i]!r} fd={ref.ravel()[i]!r} "
                             f"|err|={err.ravel()[i]:.3e} tol={tol:.3e}")


# atol needed at the given rtol, observed on the two grids (numpy 2.5 / scipy 1.18): delta 6e-16,
# vega 1.2e-11, theta 3.5e-11, rho 4e-13, epsilon 4e-13, rho_b 2.8e-12, gamma 2e-14, vanna 8e-12,
# volga 1e-11, charm 5e-12, veta ~0, speed / zomma / color ~0, ultima ~0 (max |err|/scale 1.2e-9)
_TOL = {  # name: (atol as a fraction of the natural scale, rtol)
    "delta": (1e-10, 1e-8), "vega": (1e-10, 1e-8), "theta": (1e-9, 1e-8),
    "rho": (1e-11, 1e-9), "epsilon": (1e-11, 1e-9), "rho_b": (1e-10, 1e-9),
    "gamma": (1e-9, 1e-7), "vanna": (1e-9, 1e-7), "volga": (1e-9, 1e-7),
    "charm": (1e-9, 1e-7), "veta": (1e-9, 1e-7),
    "speed": (1e-8, 1e-6), "zomma": (1e-8, 1e-6), "color": (1e-8, 1e-6), "ultima": (1e-8, 1e-6),
}


@pytest.mark.crossval
@pytest.mark.parametrize("grid_name", ["main", "index"])
@pytest.mark.parametrize("name", list(_TOL))
def test_closed_form_matches_fd_of_independent_oracle(grid_name, name):
    """GV.C01 / GP.C01 / GV-01: every Greek to third order matches FD on the 750-cell grid
    (b != r, b = 0, puts) and an index-level grid, with mixed per-order tolerances (GV-19)."""
    g = GRID if grid_name == "main" else INDEX_GRID
    a = _analytic(g)[name]
    ref = _fd_reference(g)[name]
    atol_frac, rtol = _TOL[name]
    _assert_mixed(a, ref, atol_frac * _scales(g)[name], rtol, f"{name} vs FD ({grid_name} grid)")


@pytest.mark.crossval
def test_second_order_from_price_differences_and_schwarz():
    """gamma / volga also from second differences of the price; vanna both ways (Schwarz:
    d(delta)/dsigma == d(vega)/dS), so no oracle Greek formula is needed for second order."""
    a, ref, sc = _analytic(GRID), _fd_reference(GRID), _scales(GRID)
    # observed atol need at rtol 1e-6: gamma 3.9e-10, volga 7.6e-9 (fractions of the scale)
    _assert_mixed(a["gamma"], ref["gamma_px"], 1e-8 * sc["gamma"], 1e-5, "gamma vs d2V/dS2")
    _assert_mixed(a["volga"], ref["volga_px"], 1e-7 * sc["volga"], 1e-5, "volga vs d2V/dsigma2")
    _assert_mixed(a["vanna"], ref["vanna_S"], 1e-9 * sc["vanna"], 1e-7, "vanna vs d(vega)/dS")
    _assert_mixed(ref["vanna"], ref["vanna_S"], 1e-9 * sc["vanna"], 1e-7, "Schwarz on the oracle")


@pytest.mark.crossval
def test_third_order_from_price_differences_with_richardson():
    """GV-19: third-order Greeks from Richardson third differences of the PRICE alone, on the
    sub-grid tau >= 0.05 (at tau = 1/252 a price third difference is too ill-conditioned)."""
    sub = GRID["T"] >= 0.05
    g = {k: v[sub] for k, v in GRID.items()}
    S, K, T, r, s, q, rt = (g[k] for k in ("S", "K", "T", "r", "sigma", "q", "right"))
    v = s * np.sqrt(T)
    a, sc = _analytic(g), _scales(g)

    def P(S_=S, s_=s, T_=T):
        return O.price(S_, K, T_, r, s_, q, rt)

    speed = O.fd3(lambda x: P(S_=x), S, 0.1 * S * v)
    ultima = O.fd3(lambda x: P(s_=x), s, 0.05 * s)
    ht = np.minimum(1e-3, T / 10.0)
    zomma = O.fd1(lambda y: O.fd2(lambda x: P(S_=x, s_=y), S, 0.1 * S * v), s, 0.05 * s)
    color = -O.fd1(lambda y: O.fd2(lambda x: P(S_=x, T_=y), S, 0.1 * S * v), T, ht)
    _assert_mixed(a["speed"], speed, 1e-5 * sc["speed"], 1e-3, "speed vs d3V/dS3")
    _assert_mixed(a["ultima"], ultima, 1e-5 * sc["ultima"], 1e-3, "ultima vs d3V/dsigma3")
    _assert_mixed(a["zomma"], zomma, 1e-5 * sc["zomma"], 1e-3, "zomma vs d3V/dS2dsigma")
    _assert_mixed(a["color"], color, 1e-5 * sc["color"], 1e-3, "color vs -d3V/dS2dtau")


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("S, K, tau, r, b, sigma", [
    (100.0, 105.0, 0.4, 0.05, 0.03, 0.25), (100.0, 90.0, 1.0, 0.03, -0.02, 0.4),
    (7450.0, 7500.0, 5 / 252, 0.0, 0.0, 0.18), (80.0, 100.0, 0.1, 0.05, 0.05, 0.3),
    (130.0, 100.0, 2.0, 0.01, 0.04, 0.15),
])
def test_gv01_points(S, K, tau, r, b, sigma, right):
    """ERRATA GV-01's five verification points (S, K, tau, r, b, sigma; q = r - b), call and put:
    every Greek matches the FD reference with the grid tolerances."""
    g = {k: np.array([val]) for k, val in
         dict(S=S, K=K, T=tau, r=r, sigma=sigma, q=r - b).items()}
    g["right"] = np.array([right])
    a, ref, sc = _analytic(g), _fd_reference(g), _scales(g)
    for name, (atol_frac, rtol) in _TOL.items():
        _assert_mixed(a[name], ref[name], atol_frac * sc[name], rtol, name)


def test_gv02_rho_labels_at_the_spec_point():
    """GV-02: at (S 100, K 105, tau 0.4, r .05, b .03 so q .02, sigma .25) call the q-fixed rho is
    15.54598 and the b-fixed rho is -1.8722 (= -tau V); rho_b = rho + epsilon."""
    gv = bsm.greeks(100.0, 105.0, 0.4, 0.05, 0.25, 0.02, "call")
    assert_close(gv.rho, 15.54598, atol=5e-6, label="q-fixed rho as quoted")
    assert_close(gv.extras["rho_b"], -1.8722, atol=5e-5, label="b-fixed rho as quoted")
    assert_close(gv.extras["rho_b"], gv.rho + gv.epsilon, rtol=1e-12, label="rho_b = rho + eps")
