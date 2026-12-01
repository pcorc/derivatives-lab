"""Bates (1996) SVJ characteristic-function pricer (catalog MS.C21; ``dlab.models.bates``).

Goldens come from closed forms or independent implementations, never from the code under test:
- lam = 0: ``heston.price`` (Heston CF engine) to 1e-10;
- xi -> 0 with v0 = theta = sigma^2: ``merton.price`` (Merton 1976 Poisson series) to 5e-10 at
  xi = 0 and 1e-6 at xi = 1e-8 (an O(xi) model difference);
- general parameters: the independent Lewis alpha = 1/2 ``quad`` oracle in ``tests/_m04_oracle/bates_lewis``;
- Monte Carlo (``bates.price_mc``: full-truncation Euler + exact terminal jumps) within a Bonferroni band;
- Greeks: central finite differences of the adaptive price (fresh quadrature per bump), and at xi = 0
  the Merton series Greeks (delta, gamma, theta, rho, total sigma vega) and finite differences of
  ``merton.price`` in lam and mu_j.
Tolerances of the deterministic cross-checks are 5e-10 currency on S = 100: the engine targets
quad_tol = 1e-12 of S e^{-qT} + K e^{-rT} (<= 2.5e-10 here); measured errors are ~1e-13.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import bates, heston, merton
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.tests._m04_oracle import bates_lewis as orc

S0, R, Q = 100.0, 0.03, 0.01
K_GRID = np.array([60.0, 80.0, 95.0, 100.0, 105.0, 120.0, 150.0])
PARAMS = {
    "textbook": HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04),
    "steep": HestonParams(kappa=1.2, theta=0.06, xi=0.7, rho=-0.5, v0=0.03),
    "hp18": HestonParams(kappa=0.3, theta=0.04, xi=0.9, rho=0.6, v0=0.05),   # kappa - rho xi < 0
}
JUMPS = {
    "crash": dict(lam=0.3, mu_j=-0.15, delta=0.1),
    "frequent": dict(lam=2.0, mu_j=-0.03, delta=0.05),
    "upward": dict(lam=0.5, mu_j=0.08, delta=0.2),
}


def _scale(K, T, r=R, q=Q):
    return S0 * math.exp(-q * T) + np.asarray(K) * math.exp(-r * T)


# --------------------------------------------------------------------------------------------- #
# reductions
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
@pytest.mark.parametrize("name", list(PARAMS))
@pytest.mark.parametrize("T", [0.1, 1.0, 4.0])
@pytest.mark.parametrize("right", ["call", "put"])
def test_lam_zero_reproduces_heston(name, T, right):
    p = PARAMS[name]
    b = bates.price(S0, K_GRID, T, R, Q, right, params=p, lam=0.0, mu_j=-0.1, delta=0.2)
    h = heston.price(S0, K_GRID, T, R, Q, right, **p.as_kwargs())
    assert np.all(np.isfinite(b.price))
    assert_close(b.price, h.price, atol=1e-10, label=f"lam=0 vs heston {name} T={T} {right}")


@pytest.mark.invariant
@pytest.mark.parametrize("xi", [0.0, 1e-8])
@pytest.mark.parametrize("T", [0.25, 1.0, 3.0])
@pytest.mark.parametrize("jump", list(JUMPS))
@pytest.mark.parametrize("right", ["call", "put"])
def test_xi_to_zero_reproduces_merton(xi, T, jump, right):
    sigma = 0.2
    p = HestonParams(kappa=1.5, theta=sigma**2, xi=xi, rho=-0.5, v0=sigma**2)
    j = JUMPS[jump]
    b = bates.price(S0, K_GRID, T, R, Q, right, params=p, **j)
    m = merton.price(S0, K_GRID, T, R, sigma, Q, right, **j)
    # xi = 0 is Merton exactly (quadrature tolerance); xi = 1e-8 differs from Merton by O(xi dV/dxi),
    # measured ~1e-8 (dV/dxi = O(1) through rho), so that leg gets 1e-6.
    atol = 5e-10 if xi == 0.0 else 1e-6
    assert_close(b.price, m.price, atol=atol, label=f"xi={xi} vs merton {jump} T={T} {right}")


@pytest.mark.crossval
@pytest.mark.parametrize("name", ["textbook", "steep", "hp18"])
@pytest.mark.parametrize("jump", list(JUMPS))
@pytest.mark.parametrize("T", [0.25, 1.5])
def test_matches_independent_lewis_oracle(name, jump, T):
    p, j = PARAMS[name], JUMPS[jump]
    K = np.array([70.0, 100.0, 130.0])
    for right in ("call", "put"):
        got = bates.price(S0, K, T, R, Q, right, params=p, **j).price
        ref = [orc.bates_price(S0, k, T, R, Q, right, p.kappa, p.theta, p.xi, p.rho, p.v0,
                               j["lam"], j["mu_j"], j["delta"]) for k in K]
        assert_close(got, ref, atol=5e-10, label=f"lewis oracle {name} {jump} T={T} {right}")


def test_cf_martingale_and_modulus():
    """phi(-i) = E[S_T / F] = 1 (the jump compensator) and |phi(u)| <= 1 on the real line."""
    p = PARAMS["textbook"]
    for j in JUMPS.values():
        args = (1.0, p.kappa, p.theta, p.xi, p.rho, p.v0, j["lam"], j["mu_j"], j["delta"])
        lphi = bates.log_cf(np.array([-1j]), *args)
        assert_close(abs(lphi[0]), 0.0, atol=1e-14)
        u = np.linspace(0.01, 50.0, 400)
        assert np.all(np.exp(bates.log_cf(u, *args).real) <= 1.0 + 1e-14)
        # independent oracle CF at a few complex points
        for z in (0.7 - 0.5j, 3.0, 11.0 - 1j):
            ref = orc.heston_cf(z, *args[:6]) * orc.jump_cf(z, 1.0, j["lam"], j["mu_j"], j["delta"])
            got = np.exp(bates.log_cf(np.array([z]), *args))[0]
            assert_close(abs(got - ref), 0.0, atol=1e-13)


# --------------------------------------------------------------------------------------------- #
# invariants
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
@pytest.mark.parametrize("name", list(PARAMS))
@pytest.mark.parametrize("jump", list(JUMPS))
def test_put_call_parity(name, jump):
    """C - P = S e^{-qT} - K e^{-rT}. Calls and puts share one integral pair, so this is a wiring check,
    not an independent check of the integral (ERRATA HP-23)."""
    T = 0.75
    c = bates.price(S0, K_GRID, T, R, Q, "call", params=PARAMS[name], **JUMPS[jump]).price
    p = bates.price(S0, K_GRID, T, R, Q, "put", params=PARAMS[name], **JUMPS[jump]).price
    assert_close(c - p, S0 * math.exp(-Q * T) - K_GRID * math.exp(-R * T), atol=1e-10)


@pytest.mark.invariant
def test_otm_put_monotone_in_lam_for_negative_jumps():
    p = PARAMS["textbook"]
    K = np.array([70.0, 80.0, 90.0])
    lams = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
    px = np.array([bates.price(S0, K, 0.5, R, Q, "put", params=p, lam=lam, mu_j=-0.12, delta=0.1).price
                   for lam in lams])
    assert np.all(np.diff(px, axis=0) > 1e-6), px


@pytest.mark.invariant
def test_no_arbitrage_bounds_and_strike_convexity():
    p, j = PARAMS["steep"], JUMPS["crash"]
    K = np.linspace(50.0, 200.0, 61)
    T = 1.0
    c = bates.price(S0, K, T, R, Q, "call", params=p, **j).price
    lower = np.maximum(S0 * math.exp(-Q * T) - K * math.exp(-R * T), 0.0)
    assert np.all(c >= lower - 1e-10) and np.all(c <= S0 * math.exp(-Q * T) + 1e-10)
    assert np.all(np.diff(c) < 0)
    assert np.all(np.diff(c, 2) > -1e-10)


# --------------------------------------------------------------------------------------------- #
# Monte Carlo cross-check
# --------------------------------------------------------------------------------------------- #
@pytest.mark.crossval
def test_mc_cross_check_bonferroni():
    """Feller-satisfying set (Euler bias far below the SE at 100 steps), three strikes x two rights,
    independent seeds; no absolute slack."""
    p = HestonParams(kappa=3.0, theta=0.04, xi=0.3, rho=-0.6, v0=0.05)
    j = JUMPS["crash"]
    K = np.array([80.0, 100.0, 120.0])
    T = 1.0
    seeds = independent_seeds(2)
    ests, ses, refs = [], [], []
    for right, rng in zip(("call", "put"), seeds):
        mc = bates.price_mc(S0, K, T, R, Q, right, params=p, **j, n_paths=100_000, n_steps=100, seed=rng)
        cf = bates.price(S0, K, T, R, Q, right, params=p, **j).price
        assert mc.measure == "Q-model:bates" and mc.model_id == "bates_mc"
        ests.append(mc.price), ses.append(mc.stderr), refs.append(cf)
    assert_mc_within(np.concatenate(ests), np.concatenate(ses), np.concatenate(refs), n_tests=6,
                     label="bates MC vs CF")


@pytest.mark.crossval
def test_mc_jump_leg_vs_merton_series():
    """xi = 0, v0 = theta = sigma^2: the Euler leg is exact (constant variance) so the MC isolates the
    terminal-jump sampling; checked against the independent Merton series."""
    sigma = 0.25
    p = HestonParams(kappa=1.0, theta=sigma**2, xi=0.0, rho=0.0, v0=sigma**2)
    j = dict(lam=1.0, mu_j=-0.2, delta=0.15)
    K = np.array([70.0, 100.0, 130.0])
    mc = bates.price_mc(S0, K, 2.0, R, Q, "call", params=p, **j, n_paths=200_000, n_steps=1, seed=7)
    ref = merton.price(S0, K, 2.0, R, sigma, Q, "call", **j).price
    assert_mc_within(mc.price, mc.stderr, ref, n_tests=3, label="bates MC jumps vs merton")


def test_mc_reproducible_and_validated():
    p, j = PARAMS["textbook"], JUMPS["crash"]
    a = bates.price_mc(S0, 100.0, 0.5, R, Q, params=p, **j, n_paths=2000, n_steps=8, seed=3)
    b = bates.price_mc(S0, 100.0, 0.5, R, Q, params=p, **j, n_paths=2000, n_steps=8, seed=3)
    assert isinstance(a.price, float)
    assert_close(a.price, b.price, atol=1e-14, label="same seed, same price")
    with pytest.raises(ValueError):
        bates.price_mc(S0, 100.0, 0.5, R, Q, params=p, **j, n_paths=1)
    with pytest.raises(ValueError):
        bates.price_mc(S0, 100.0, 0.5, R, Q, params=p, **j, n_steps=0)
    with pytest.raises(ValueError):
        bates.price_mc(S0, 100.0, 0.5, R, Q, params=p, lam=-1.0, mu_j=0.0, delta=0.1)
    t0 = bates.price_mc(S0, np.array([90.0, 110.0]), 0.0, R, Q, "put", params=p, **j)
    assert_close(t0.price, [0.0, 10.0], atol=1e-14)
    nan = bates.price_mc(S0, 100.0, 0.5, R, Q, params=p, lam=float("nan"), mu_j=0.0, delta=0.1)
    assert math.isnan(nan.price) and nan.diagnostics["error"] == "NaN input"


# --------------------------------------------------------------------------------------------- #
# Greeks
# --------------------------------------------------------------------------------------------- #
def _fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


@pytest.mark.parametrize("right", ["call", "put"])
def test_greeks_vs_central_differences(right):
    p, j = PARAMS["textbook"], JUMPS["crash"]
    K = np.array([80.0, 100.0, 125.0])
    T = 0.8
    res = bates.price(S0, K, T, R, Q, right, params=p, **j, greeks=True)
    g = res.greeks

    def V(S=S0, T=T, r=R, p=p, **jj):
        kw = dict(j)
        kw.update(jj)
        return bates.price(S, K, T, r, Q, right, params=p, **kw).price

    hS = 0.05
    up, mid, dn = V(S=S0 + hS), res.price, V(S=S0 - hS)
    assert_close(g.delta, (up - dn) / (2 * hS), atol=2e-6, label="delta")
    assert_close(g.gamma, (up - 2 * mid + dn) / hS**2, atol=2e-6, label="gamma")
    assert_close(g.theta, -_fd(lambda t: V(T=t), T, 1e-3), atol=1e-4, label="theta")
    assert_close(g.rho, _fd(lambda rr: V(r=rr), R, 1e-4), atol=1e-4, label="rho")
    sv = math.sqrt(p.v0)
    assert_close(g.vega, _fd(lambda s: V(p=p.replace(v0=s * s)), sv, 1e-3), atol=1e-4, label="vega")
    for name, x, h in (("dlam", j["lam"], 1e-4), ("dmu_j", j["mu_j"], 1e-4), ("ddelta", j["delta"], 1e-4)):
        key = name[1:]
        assert_close(g.extras[name], _fd(lambda y: V(**{key: y}), x, h), atol=1e-4, label=name)
    assert_close(g.extras["dxi"], _fd(lambda y: V(p=p.replace(xi=y)), p.xi, 1e-4), atol=1e-4)
    assert g.vega_kind == "sqrt_v0"
    units = res.diagnostics["sensitivity_units"]
    assert {"delta", "gamma", "vega", "theta", "rho", "dlam", "dmu_j", "ddelta"} <= set(units)


def test_greeks_lam_zero_match_heston():
    p = PARAMS["steep"]
    K = np.array([85.0, 100.0, 115.0])
    b = bates.price(S0, K, 1.0, R, Q, "call", params=p, lam=0.0, mu_j=-0.1, delta=0.1, greeks=True)
    h = heston.price(S0, K, 1.0, R, Q, "call", **p.as_kwargs(), greeks=True)
    for f in ("delta", "gamma", "vega", "theta", "rho"):
        assert_close(getattr(b.greeks, f), getattr(h.greeks, f), atol=1e-7, label=f)
    for f in ("dv0", "dtheta", "dxi", "drho", "dkappa"):
        assert_close(b.greeks.extras[f], h.greeks.extras[f], atol=1e-6, label=f)
    assert np.all(np.isfinite(b.greeks.extras["dlam"]))   # one-sided at the lam = 0 boundary



@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("jump", list(JUMPS))
def test_greeks_xi_zero_match_merton(right, jump):
    """xi = 0, v0 = theta = sigma^2: Bates is Merton (1976). Delta, gamma, theta and rho against the
    Merton series Greeks (independent engine); dV/dsigma = 2 sigma (dv0 + dtheta) against Merton's
    series-analytic vega; dlam and dmu_j against central differences of the Merton series."""
    sigma, T = 0.2, 0.7
    p = HestonParams(kappa=1.5, theta=sigma**2, xi=0.0, rho=-0.5, v0=sigma**2)
    j = JUMPS[jump]
    K = np.array([70.0, 90.0, 100.0, 110.0, 140.0])
    b = bates.price(S0, K, T, R, Q, right, params=p, **j, greeks=True).greeks
    m = merton.price(S0, K, T, R, sigma, Q, right, **j, greeks=True).greeks
    assert_close(b.delta, m.delta, atol=1e-12, label="delta")
    assert_close(b.gamma, m.gamma, atol=1e-8, label="gamma")
    assert_close(b.theta, m.theta, atol=1e-6, label="theta")    # O(h_T^2) bumps on both sides
    assert_close(b.rho, m.rho, atol=1e-6, label="rho")
    assert_close(2.0 * sigma * (b.extras["dv0"] + b.extras["dtheta"]), m.vega, atol=5e-5, label="vega")

    def M(**kw):
        jj = dict(j)
        jj.update(kw)
        return merton.price(S0, K, T, R, sigma, Q, right, **jj).price

    for name, h in (("lam", 1e-4), ("mu_j", 1e-4)):
        x = j[name]
        fd = (M(**{name: x + h}) - M(**{name: x - h})) / (2.0 * h)
        assert_close(b.extras["d" + name], fd, atol=1e-6, label="d" + name)


@pytest.mark.parametrize("lam, mu_j, delta", [(50.0, -0.3, 0.0), (5.0, -0.5, 0.3), (5.0, 0.3, 0.0),
                                               (2.0, -0.05, 0.6)])
def test_jump_phase_rate_bound_covers_both_lines(lam, mu_j, delta):
    """Regression: the analytic jump phase-rate bound added to the panel width must dominate
    max |d log phi_J / du| on BOTH integration lines. On the P2 line (real u) |e^w| <= 1 and on the
    P1 line (u - i) |e^w| <= 1 + m, so the factor is max(1, 1 + m); using (1 + m) alone understated the
    P2 rate when m < 0 (crash jumps: 24.07 bound vs 27.96 measured at lam = 50, mu_j = -0.3)."""
    T, u_max = 1.0, 400.0
    p = (2.0, 0.0004, 0.01, -0.5, 0.0004, lam, mu_j, delta)
    m = math.expm1(mu_j + 0.5 * delta * delta)
    u = np.linspace(1e-4, u_max, 400_001)
    measured = max(np.max(np.abs(np.diff(bates._log_cf_jump(line, T, lam, mu_j, delta, m)))) / (u[1] - u[0])
                   for line in (u, u - 1j))
    bound = bates._cf_rate(T, p, u_max) - heston._cf_rate(T, p[:5], u_max)
    assert bound >= measured * (1.0 - 1e-9), (bound, measured)

# --------------------------------------------------------------------------------------------- #
# contract: labels, shapes, limits, input validation
# --------------------------------------------------------------------------------------------- #
def test_labels_and_shapes():
    p, j = PARAMS["textbook"], JUMPS["crash"]
    r0 = bates.price(S0, 100.0, 1.0, R, Q, params=p, **j)
    assert isinstance(r0.price, float)
    assert r0.measure == "Q-model:bates" and r0.model_id == "bates"
    assert r0.diagnostics["measure"] == "Q-model:bates" and r0.diagnostics["quad_converged"] is True
    assert_close(r0.diagnostics["jump_mean_m"], math.expm1(j["mu_j"] + 0.5 * j["delta"] ** 2), atol=1e-15)
    r2 = bates.price(S0, K_GRID.reshape(1, -1), 1.0, R, Q, params=p, **j, greeks=True)
    assert r2.price.shape == (1, K_GRID.size) and r2.greeks.delta.shape == (1, K_GRID.size)
    assert r2.greeks.extras["dlam"].shape == (1, K_GRID.size)


def test_expiry_and_zero_spot_limits():
    p, j = PARAMS["textbook"], JUMPS["crash"]
    K = np.array([90.0, 100.0, 110.0])
    c0 = bates.price(S0, K, 0.0, R, Q, "call", params=p, **j, greeks=True)
    assert_close(c0.price, [10.0, 0.0, 0.0], atol=1e-14)
    assert math.isnan(c0.greeks.gamma[1])
    s0 = bates.price(0.0, K, 1.0, R, Q, "put", params=p, **j)
    assert_close(s0.price, K * math.exp(-R), atol=1e-12)
    s0c = bates.price(0.0, K, 1.0, R, Q, "call", params=p, **j)
    assert_close(s0c.price, np.zeros(3), atol=1e-15)


def test_nan_inputs_propagate():
    p = PARAMS["textbook"]
    for kw in (dict(lam=float("nan"), mu_j=0.0, delta=0.1), dict(lam=0.3, mu_j=float("nan"), delta=0.1)):
        res = bates.price(S0, np.array([90.0, 110.0]), 1.0, R, Q, params=p, **kw, greeks=True)
        assert np.all(np.isnan(res.price)) and np.all(np.isnan(res.greeks.delta))
        assert res.diagnostics["error"] == "NaN input"
    res = bates.price(float("nan"), 100.0, 1.0, R, Q, params=p, lam=0.3, mu_j=0.0, delta=0.1)
    assert math.isnan(res.price)
    res = bates.price(S0, np.array([np.nan, 100.0]), 1.0, R, Q, params=p, lam=0.3, mu_j=0.0, delta=0.1)
    assert math.isnan(res.price[0]) and math.isfinite(res.price[1])


def test_overflowing_jump_mean_is_nan_with_diagnostic():
    res = bates.price(S0, 100.0, 1.0, R, Q, params=PARAMS["textbook"], lam=0.5, mu_j=800.0, delta=0.1)
    assert math.isnan(res.price) and "error" in res.diagnostics


@pytest.mark.parametrize("bad", [
    dict(lam=-0.1), dict(delta=-0.01), dict(lam=math.inf), dict(mu_j=-math.inf), dict(delta=math.inf),
    dict(lam=np.array([0.1, 0.2])), dict(right="straddle"), dict(K=-1.0), dict(S=-1.0), dict(T=-0.5),
    dict(S=np.array([100.0, 101.0])), dict(r=math.inf), dict(quad_tol=0.0), dict(quad_tol=1e-2),
    dict(params=None), dict(params=PARAMS["textbook"].to_p(0.5, provenance="test")), dict(lam="0.1"),
    dict(max_nodes=10),
])
def test_invalid_input_raises(bad):
    kw = dict(S=S0, K=100.0, T=1.0, r=R, q=Q, right="call", params=PARAMS["textbook"], lam=0.3,
              mu_j=-0.1, delta=0.1)
    kw.update(bad)
    with pytest.raises(ValueError):
        bates.price(**kw)


def test_parameters_are_required_keywords():
    with pytest.raises(TypeError):
        bates.price(S0, 100.0, 1.0, R, Q, "call", PARAMS["textbook"], 0.3, -0.1, 0.1)
    with pytest.raises(TypeError):
        bates.price(S0, 100.0, 1.0, R, Q, params=PARAMS["textbook"])
