"""dlab.greeks.bsm: closed-form identities, goldens and call-put relations (catalog GV.C01, GP.C01,
BS.C02, MS.C05; ERRATA GP-01, GP-02, GP-17, GP-18, GV-02, GV-16).

Every check is an identity that holds for the exact BSM function, so it tests the implementation
without a finite-difference step: Schwarz / gamma-vega relations and their derivatives (which tie
the third-order Greeks to the lower ones), the BSM PDE and its S- and sigma-derivatives,
put-call relations with the scaled tolerance of GP-17, homogeneity S^2 gamma = K^2 C_KK, and Hull's
published goldens.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.tests._helpers import assert_close
from dlab.tests.greeks import _bsm_oracle as O
from dlab.tests.greeks.test_bsm_fd import GRID, INDEX_GRID, _assert_mixed

GRIDS = {"main": GRID, "index": INDEX_GRID}


def _all(g, right=None, order=3):
    rt = g["right"] if right is None else right
    res = bsm.price(g["S"], g["K"], g["T"], g["r"], g["sigma"], g["q"], rt, greeks=True,
                    order=order)
    out = {f: getattr(res.greeks, f) for f in bsm.ORDER_FIELDS[order]}
    out["price"] = res.price
    out["rho_b"] = res.greeks.extras["rho_b"]
    return out


# --------------------------------------------------------------------------- goldens

@pytest.mark.replication
def test_bs_golden_atm_call():
    """catalog BS.C02: C(S=100, K=100, T=1, r=5%, sigma=20%) = 10.450583572 (closed form)."""
    assert_close(bsm.price(100.0, 100.0, 1.0, 0.05, 0.2).price, 10.450583572, atol=5e-10,
                 label="BS golden")


@pytest.mark.replication
def test_hull_49_50_20_weeks_goldens():
    """Hull (Options, Futures and Other Derivatives), S=49, K=50, r=5%, sigma=20%, T=20 weeks:
    call 2.4005, delta 0.5216, gamma 0.06554, vega 12.105 (per 1.00 sigma), theta -4.3053 per
    year, rho 8.9070 (per 1.00 r). Tolerances: half a unit in the last quoted digit."""
    res = bsm.price(49.0, 50.0, 20.0 / 52.0, 0.05, 0.2, greeks=True)
    g = res.greeks
    assert_close(res.price, 2.4005, atol=5e-5, label="price")
    assert_close(g.delta, 0.5216, atol=5e-5, label="delta")
    assert_close(g.gamma, 0.06554, atol=5e-6, label="gamma")
    assert_close(g.vega, 12.105, atol=5e-4, label="vega")
    assert_close(g.theta, -4.3053, atol=5e-5, label="theta")
    assert_close(g.rho, 8.9070, atol=5e-5, label="rho")


# --------------------------------------------------------------------------- call-put relations

@pytest.mark.invariant
@pytest.mark.parametrize("grid_name", ["main", "index"])
def test_call_put_identities(grid_name):
    """GP-17 tolerance 1e-12 (S + K max(tau, 1)) for the parity-type relations:
    C - P = S e_q - K e_r; delta_C - delta_P = e_q; theta_C - theta_P = q S e_q - r K e_r;
    rho_C - rho_P = K tau e_r; eps_C - eps_P = -S tau e_q; charm_C - charm_P = q e_q (GP.C01);
    rho_b_C - rho_b_P = -tau (C - P). Right-free Greeks (gamma, vega, vanna, volga, veta, speed,
    zomma, color, ultima) are equal for calls and puts (GP.C01: Vanna_C = Vanna_P, ...)."""
    g = GRIDS[grid_name]
    S, K, T, r, q = g["S"], g["K"], g["T"], g["r"], g["q"]
    c, p = _all(g, "call"), _all(g, "put")
    eq, er = np.exp(-q * T), np.exp(-r * T)
    tol = 1e-12 * (S + K * np.maximum(T, 1.0))
    fwd = S * eq - K * er
    expected = {"price": fwd, "delta": eq, "theta": q * S * eq - r * K * er, "rho": K * T * er,
                "epsilon": -S * T * eq, "charm": q * eq, "rho_b": -T * fwd}
    for name, diff in expected.items():
        _assert_mixed(c[name] - p[name], diff, tol, 0.0, f"{name}_C - {name}_P")
    for name in ("gamma", "vega", "vanna", "volga", "veta", "speed", "zomma", "color", "ultima"):
        assert_close(c[name], p[name], rtol=1e-14, atol=1e-300, label=f"{name}_C == {name}_P")


# ------------------------------------------------------------------------- Schwarz-type identities

@pytest.mark.invariant
@pytest.mark.parametrize("grid_name", ["main", "index"])
def test_gamma_vega_relation_and_its_derivatives(grid_name):
    """vega = gamma S^2 sigma tau, and its exact derivatives:
    d/dS:     vanna = S sigma tau (2 gamma + S speed)
    d/dsigma: volga = S^2 tau (gamma + sigma zomma)
    d/dt:     veta  = S^2 sigma (tau color - gamma)
    plus the alternative vanna form vanna = (vega / S)(1 - d1 / (sigma sqrt tau)) (GV-01)."""
    g = GRIDS[grid_name]
    S, T, s = g["S"], g["T"], g["sigma"]
    a = _all(g)
    d1, _ = O.d1d2(S, g["K"], T, g["r"], s, g["q"])
    v = s * np.sqrt(T)
    rel = 1e-12
    scale_v = S * np.sqrt(T) * 1e-14          # absolute floor where the Greeks underflow
    _assert_mixed(a["vega"], a["gamma"] * S**2 * s * T, scale_v, rel, "vega = gamma S^2 sigma tau")
    _assert_mixed(a["vanna"], S * s * T * (2.0 * a["gamma"] + S * a["speed"]),
                  1e-14 * np.sqrt(T) / v, 1e-11, "vanna = S sigma tau (2 gamma + S speed)")
    _assert_mixed(a["volga"], S**2 * T * (a["gamma"] + s * a["zomma"]),
                  1e-14 * S * np.sqrt(T) / s, 1e-11, "volga = S^2 tau (gamma + sigma zomma)")
    _assert_mixed(a["veta"], S**2 * s * (T * a["color"] - a["gamma"]),
                  1e-14 * S / np.sqrt(T), 1e-11, "veta = S^2 sigma (tau color - gamma)")
    _assert_mixed(a["vanna"], a["vega"] / S * (1.0 - d1 / v), 1e-14 * np.sqrt(T) / v, 1e-11,
                  "vanna alternative form (vega/S)(1 - d1/v)")


@pytest.mark.invariant
@pytest.mark.parametrize("grid_name", ["main", "index"])
def test_bsm_pde_and_its_derivatives(grid_name):
    """GP-02 / GP-18: PDE theta + b S delta + 1/2 sigma^2 S^2 gamma - r V = 0 with
    |res| <= 1e-10 max(|V|, 1e-8 S). Its S- and sigma-derivatives tie charm/speed and veta/zomma:
    charm + (b - r) delta + (b + sigma^2) S gamma + 1/2 sigma^2 S^2 speed = 0,
    veta + b S vanna + sigma S^2 gamma + 1/2 sigma^2 S^2 zomma - r vega = 0
    (tolerance 1e-11 of the sum of the absolute terms)."""
    g = GRIDS[grid_name]
    S, r, q, s = g["S"], g["r"], g["q"], g["sigma"]
    b = r - q
    a = _all(g)
    res = a["theta"] + b * S * a["delta"] + 0.5 * s**2 * S**2 * a["gamma"] - r * a["price"]
    _assert_mixed(res, 0.0, 1e-10 * np.maximum(np.abs(a["price"]), 1e-8 * S), 0.0, "PDE")
    terms_S = [a["charm"], (b - r) * a["delta"], (b + s**2) * S * a["gamma"],
               0.5 * s**2 * S**2 * a["speed"]]
    _assert_mixed(sum(terms_S), 0.0, 1e-11 * sum(np.abs(t) for t in terms_S) + 1e-300, 0.0,
                  "d/dS of the PDE (charm, speed)")
    terms_s = [a["veta"], b * S * a["vanna"], s * S**2 * a["gamma"],
               0.5 * s**2 * S**2 * a["zomma"], -r * a["vega"]]
    _assert_mixed(sum(terms_s), 0.0, 1e-11 * sum(np.abs(t) for t in terms_s) + 1e-300, 0.0,
                  "d/dsigma of the PDE (veta, zomma)")


@pytest.mark.invariant
def test_pde_relative_check_is_well_posed_where_V_underflows():
    """GP-18: S=100, K=300, tau=0.02 call: V underflows to 0, so the PDE tolerance uses
    max(|V|, 1e-8 S) and still passes (no 0/0)."""
    res = bsm.price(100.0, 300.0, 0.02, 0.05, 0.2, greeks=True)
    assert res.price == 0.0
    g = res.greeks
    pde = g.theta + 0.05 * 100.0 * g.delta + 0.5 * 0.04 * 1e4 * g.gamma - 0.05 * res.price
    assert abs(pde) <= 1e-10 * max(abs(res.price), 1e-8 * 100.0)


@pytest.mark.invariant
@pytest.mark.parametrize("grid_name", ["main", "index"])
def test_rho_b_equals_minus_tau_V_and_rho_plus_epsilon(grid_name):
    """GV-02 / MS-15: b-fixed rho = -tau V = rho (q fixed) + epsilon."""
    g = GRIDS[grid_name]
    a = _all(g, order=1)
    tol = 1e-12 * (g["S"] + g["K"] * np.maximum(g["T"], 1.0)) * np.maximum(g["T"], 1.0)
    _assert_mixed(a["rho_b"], -g["T"] * a["price"], tol, 0.0, "rho_b = -tau V")
    _assert_mixed(a["rho_b"], a["rho"] + a["epsilon"], tol, 0.0, "rho_b = rho + epsilon")


@pytest.mark.invariant
@pytest.mark.parametrize("grid_name", ["main", "index"])
def test_homogeneity_S2_gamma_equals_K2_CKK(grid_name):
    """V is homogeneous of degree 1 in (S, K): S^2 gamma = K^2 d2V/dK2 (C_KK from a Richardson
    second difference of the independent oracle in K) and V = S delta + K dV/dK."""
    g = GRIDS[grid_name]
    S, K, T, r, s, q, rt = (g[k] for k in ("S", "K", "T", "r", "sigma", "q", "right"))
    a = _all(g, order=1)
    v = s * np.sqrt(T)
    hK = 3e-2 * K * v
    ckk = O.fd2(lambda x: O.price(S, x, T, r, s, q, rt), K, hK)
    ck = O.fd1(lambda x: O.price(S, x, T, r, s, q, rt), K, 1e-2 * K * v)
    gscale = 1.0 / (S * v)
    _assert_mixed(S**2 * a["gamma"], K**2 * ckk, 1e-8 * S**2 * gscale, 1e-5, "S^2 gamma = K^2 C_KK")
    _assert_mixed(a["price"], S * a["delta"] + K * ck, 1e-9 * S, 1e-8, "Euler V = S delta + K V_K")


@pytest.mark.invariant
def test_gv16_ultima_finite_and_smooth_where_d1_d2_vanish():
    """GV-16: ultima = (vega/sigma^2)(d1^2 d2^2 - d1^2 - d2^2 - d1 d2) has no singularity at
    d1 d2 = 0 (the spec form volga/sigma (d1 d2 - d1/d2 - d2/d1 - 1) is 0/0 there). At S with
    d2 = 0 and with d1 = 0 the value is finite and matches a second difference of the oracle
    vega in sigma."""
    K, T, r, q, s = 100.0, 0.5, 0.03, 0.01, 0.25
    b = r - q
    for S in (K * math.exp(-(b - 0.5 * s * s) * T), K * math.exp(-(b + 0.5 * s * s) * T)):
        gv = bsm.greeks(S, K, T, r, s, q, order=3)
        assert np.isfinite(gv.ultima)
        ref = O.fd2(lambda x: O.vega(S, K, T, r, x, q), s, 1e-3)
        assert_close(gv.ultima, ref, rtol=1e-6, atol=1e-8 * S, label=f"ultima at S={S}")


# --------------------------------------------------------------------------- vectorization

@pytest.mark.invariant
def test_vectorized_equals_scalar_loop():
    """GP.C01 acceptance: the vectorized result equals a loop of scalar calls (every field)."""
    idx = np.arange(0, GRID["S"].size, 17)
    vec = _all({k: v[idx] for k, v in GRID.items()})
    for j, i in enumerate(idx):
        args = [float(GRID[k][i]) for k in ("S", "K", "T", "r", "sigma", "q")]
        res = bsm.price(*args, str(GRID["right"][i]), greeks=True, order=3)
        assert isinstance(res.price, float)
        assert_close(res.price, vec["price"][j], rtol=1e-15, atol=1e-300, label=f"price cell {i}")
        for f in bsm.ORDER_FIELDS[3]:
            assert_close(getattr(res.greeks, f), vec[f][j], rtol=1e-15, atol=1e-300,
                         label=f"{f} cell {i}")


@pytest.mark.invariant
def test_mixed_right_array_equals_separate_calls():
    """A mixed call/put book in one call (right as a string array) equals per-right calls."""
    g = GRID
    calls, puts = _all(g, "call"), _all(g, "put")
    mixed = _all(g)                       # g["right"] alternates blocks of call / put
    is_call = g["right"] == "call"
    for name in ("price", "rho_b") + bsm.ORDER_FIELDS[3]:
        ref = np.where(is_call, calls[name], puts[name])
        assert_close(mixed[name], ref, rtol=1e-15, atol=1e-300, label=name)
    # broadcasting a right array against scalars
    res = bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, ["call", "put"], greeks=True)
    assert res.price.shape == (2,)
    assert_close(res.price[0] - res.price[1], 100.0 - 100.0 * math.exp(-0.05), rtol=1e-13,
                 label="parity across a broadcast right array")
