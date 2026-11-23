"""Heston CF pricer: adaptive quadrature, small-xi branch, Greek hygiene (plan Phase 1).

Golden values come from the independent Lewis (2001) oracle in
``dlab.tests.oracles.heston_lewis`` (own CF, shifted contour Im z = -alpha, scipy quad; it never
imports ``dlab.models.heston``), from Black-Scholes closed forms written here, from closed-form
moments, or from model-free identities. Defects covered: ERRATA MS-08 / MS-19 / HP-11 (short
maturities), DO-01 (deep strikes), HP-18 (kappa - rho xi < 0, including the long-dated regime
where the P1 integrand peaks at u ~ e^{-|kappa - rho xi| tau}), HP-02 / HP-24 (xi -> 0), HP-17
(converged Greeks), HP-28 (sensitivity units), MS-27 (theta step); plus the mislabelled
``feller_Q`` in ``measures.heston_p_to_q`` and the Phase 1 review findings (Greeks at NaN strikes,
direct-branch CF cancellation, quad_tol / NaN-threshold consistency, dxi at tiny xi, the Feller
boundary, non-scalar S/T/r/q).

Tolerance policy for oracle comparisons: the oracle agrees with Black-Scholes to ~1e-13 * S
(tests below, several contours) and the pricer targets a quadrature error of
1e-12 * (S e^{-qT} + K e^{-rT}); the observed pricer-oracle agreement is ~1e-15 * S in every
regime tested (2e-13 relative over a 200-set random grid in development). Price comparisons use
atol = 1e-11 * S: about 100 times above both error budgets (stable on numpy 1.26 and 2.x), and
100 times below the smallest silent defect they guard (the direct-branch CF error of
1.3e-9 * S to 5.7e-9 * S in the long-dated HP-18 cases; legacy-grid errors were 9.4e-7 * S
and up). Review r8[6]: the earlier 1e-9 * S band would only barely have caught that CF error.
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from dlab import measures
from dlab.models import heston
from dlab.tests._helpers import assert_close, loglog_slope
from dlab.tests.oracles.heston_lewis import (
    bs_cf_logfwd,
    heston_call_lewis,
    heston_lewis_alpha,
    lewis_call_from_cf,
)

S = 100.0
BASE = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)      # MS-08 parameter set
HP18 = dict(kappa=0.5, theta=0.04, xi=1.0, rho=0.9, v0=0.04)       # kappa - rho*xi = -0.4
DO01 = dict(kappa=2.0, theta=0.0256, xi=0.5, rho=-0.7, v0=0.0256)  # Ticket-A mock
S0_DO, R_DO, Q_DO = 745.38, 0.042, 0.0118


def _bs_call(S, K, T, r, q, sigma):
    """Black-Scholes call, written here (independent of dlab.models)."""
    K = np.asarray(K, dtype=float)
    F = S * math.exp((r - q) * T)
    sd = sigma * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd * sd) / sd
    return math.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d1 - sd))


def _bs_put(S, K, T, r, q, sigma):
    K = np.asarray(K, dtype=float)
    return _bs_call(S, K, T, r, q, sigma) - S * math.exp(-q * T) + K * math.exp(-r * T)


def _sd_strikes(T, r, q, z=(-6, -4, -2, -1, 0, 1, 2, 4, 6), v=0.04):
    F = S * math.exp((r - q) * T)
    return F * np.exp(np.asarray(z, dtype=float) * math.sqrt(v * T))


def _px(*a, **kw):
    return np.asarray(heston.price(*a, **kw).price, dtype=float)


# ---------------------------------------------------------------------------
# the oracle itself
# ---------------------------------------------------------------------------

@pytest.mark.crossval
@pytest.mark.parametrize("alpha", [0.05, 0.5, 0.75])
@pytest.mark.parametrize("T", [1.0 / 8760, 1.0 / 365, 0.5, 10.0])
def test_lewis_oracle_reproduces_black_scholes_with_lognormal_cf(T, alpha):
    """Oracle self-test: the Lewis formula fed the lognormal CF must return Black-Scholes on
    every contour Im z = -alpha, 0 < alpha < 1."""
    r, q, sig = 0.03, 0.01, 0.2
    K = S * np.exp(np.array([-8.0, -3.0, -1.0, 0.0, 1.0, 3.0, 8.0]) * sig * math.sqrt(T))
    if T >= 0.5:
        K = np.concatenate([K, [1.0, 1000.0]])
    got = lewis_call_from_cf(lambda z: bs_cf_logfwd(z, sig, T), S, K, T, r, q, alpha=alpha)
    assert_close(got, _bs_call(S, K, T, r, q, sig), atol=1e-11 * S,
                 label=f"oracle vs BS T={T} alpha={alpha}")


def test_lewis_oracle_refuses_its_invalid_contour():
    """The contour Im z = -alpha needs 0 < alpha < 1 and kappa - rho*xi*alpha > 0; the oracle
    must not silently integrate elsewhere."""
    p = dict(kappa=0.4, theta=0.04, xi=1.0, rho=0.9, v0=0.04)  # kappa - rho*xi/2 = -0.05
    with pytest.raises(ValueError, match=r"kappa - rho\*xi\*alpha > 0"):
        heston_call_lewis(S, 100.0, 1.0, 0.03, 0.0, **p, alpha=0.5)
    with pytest.raises(ValueError, match=r"0 < alpha < 1"):
        heston_call_lewis(S, 100.0, 1.0, 0.03, 0.0, **BASE, alpha=1.0)
    with pytest.raises(ValueError, match=r"0 < alpha < 1"):
        lewis_call_from_cf(lambda z: bs_cf_logfwd(z, 0.2, 1.0), S, 100.0, 1.0, 0.03, alpha=0.0)
    a = heston_lewis_alpha(p["kappa"], p["xi"], p["rho"])  # the default contour is valid
    assert 0.0 < a < 1.0 and p["kappa"] - p["rho"] * p["xi"] * a > 0.0


@pytest.mark.crossval
@pytest.mark.parametrize("p, T", [(dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04), 1.0),
                                  (dict(kappa=0.8, theta=0.04, xi=2.0, rho=0.95, v0=0.04), 20.0)],
                         ids=["normal", "hp18-long"])
def test_lewis_oracle_is_contour_independent(p, T):
    """Oracle self-test in the Heston case: moving the contour inside the valid strip must not
    move the price (a branch or truncation error in the oracle would)."""
    K = np.array([1.0, 50.0, 100.0, 200.0, 500.0])
    a = heston_lewis_alpha(p["kappa"], p["xi"], p["rho"])
    c1 = heston_call_lewis(S, K, T, 0.03, 0.0, **p, alpha=a)
    c2 = heston_call_lewis(S, K, T, 0.03, 0.0, **p, alpha=0.4 * a)
    assert_close(c1, c2, atol=1e-12 * S, label="oracle contour independence")


# ---------------------------------------------------------------------------
# defect 1: short maturities (MS-08, MS-19, HP-11)
# ---------------------------------------------------------------------------

@pytest.mark.crossval
@pytest.mark.parametrize("T", [1.0 / 8760, 1.0 / 365, 7.0 / 365], ids=["1h", "1d", "7d"])
def test_short_maturity_matches_lewis_oracle(T):
    """MS-08/MS-19/HP-11: fixed (0,200] truncation was -67% ATM at 1h and ~1.5e-2 off at 1d."""
    r, q = 0.03, 0.0
    K = _sd_strikes(T, r, q)
    want = heston_call_lewis(S, K, T, r, q, **BASE)
    res = heston.price(S, K, T, r, q, "call", **BASE)
    assert_close(res.price, want, atol=1e-11 * S, label=f"heston vs Lewis T={T}")
    assert res.diagnostics["quad_converged"] is True


@pytest.mark.replication
def test_ms08_one_day_cases_are_fixed():
    """MS-08 (approximate replication of the reported errors): K=95/100/105 at T=1d.

    The legacy grid gave errors +9.9e-3, -1.52e-2, +1.76e-2; the K=105 call is worth ~3e-8."""
    K = np.array([95.0, 100.0, 105.0])
    want = heston_call_lewis(S, K, 1.0 / 365, 0.03, 0.0, **BASE)
    assert_close(_px(S, K, 1.0 / 365, 0.03, 0.0, "call", **BASE), want, atol=1e-11 * S,
                 label="MS-08 1d")
    assert want[2] < 1e-7  # the 'true ~0' claim, checked on the oracle


@pytest.mark.invariant
@pytest.mark.parametrize("T", [1.0 / 8760, 1.0 / 365, 7.0 / 365, 0.5])
def test_no_negative_prices_and_rational_bounds(T):
    """MS-19: the legacy grid produced negative OTM calls and puts at 1h and 1d."""
    r, q = 0.03, 0.01
    K = np.concatenate([_sd_strikes(T, r, q, z=np.linspace(-10, 10, 41)), [1.0, 10.0, 1000.0]])
    c = _px(S, K, T, r, q, "call", **BASE)
    p = _px(S, K, T, r, q, "put", **BASE)
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    tol = 1e-10 * S
    assert np.all(c >= np.maximum(S * dq - K * dr, 0.0) - tol)
    assert np.all(p >= np.maximum(K * dr - S * dq, 0.0) - tol)
    assert np.all(c <= S * dq + tol) and np.all(p <= K * dr + tol)


# ---------------------------------------------------------------------------
# defect 2: deep strikes (DO-01)
# ---------------------------------------------------------------------------

@pytest.mark.invariant
def test_deep_strike_call_equals_forward_intrinsic():
    """DO-01: the K = 0.01 S call was off by -8.03/share; it must equal S e^{-qT} - K e^{-rT}."""
    Kd = 0.01 * S0_DO
    c = float(heston.price(S0_DO, Kd, 1.0, R_DO, Q_DO, "call", **DO01).price)
    fwd_intrinsic = S0_DO * math.exp(-Q_DO) - Kd * math.exp(-R_DO)
    assert_close(c, fwd_intrinsic, atol=1e-8 * S0_DO, label="deep call")
    assert abs(fwd_intrinsic - 729.48898) < 1e-5  # ERRATA DO-01 figure, recomputed here


@pytest.mark.crossval
def test_deep_strikes_match_lewis_oracle():
    """DO-01 error table: K/S = 0.01, 0.02, 0.03, 0.05 were off by -8.03, +1.85, +0.48, -1.8e-3."""
    K = np.array([0.01, 0.02, 0.03, 0.05, 0.08, 3.0, 5.0]) * S0_DO
    want = heston_call_lewis(S0_DO, K, 1.0, R_DO, Q_DO, **DO01)
    assert_close(_px(S0_DO, K, 1.0, R_DO, Q_DO, "call", **DO01), want, atol=1e-11 * S0_DO,
                 label="deep strikes vs Lewis")


@pytest.mark.invariant
def test_deep_strike_at_one_hour_is_forward_intrinsic():
    """Short maturity and deep strike together: the hardest oscillation x truncation case."""
    T = 1.0 / 8760
    K = np.array([1.0, 50.0, 200.0])
    c = _px(S, K, T, 0.03, 0.0, "call", **BASE)
    assert_close(c, np.maximum(S - K * math.exp(-0.03 * T), 0.0), atol=1e-11 * S, label="1h deep")


# ---------------------------------------------------------------------------
# defect 3: kappa - rho*xi < 0 (HP-18)
# ---------------------------------------------------------------------------

@pytest.mark.crossval
@pytest.mark.parametrize("T", [0.5, 10.0])
def test_negative_share_measure_reversion_matches_lewis(T):
    """HP-18: kappa=0.5, xi=1, rho=0.9 (kappa - rho xi = -0.4); legacy error 0.115 at T=10."""
    K = np.array([25.0, 50.0, 80.0, 100.0, 125.0, 200.0, 400.0])
    want = heston_call_lewis(S, K, T, 0.03, 0.0, **HP18)
    res = heston.price(S, K, T, 0.03, 0.0, "call", **HP18)
    assert_close(res.price, want, atol=1e-11 * S, label=f"HP-18 T={T}")
    d = res.diagnostics
    assert_close(d["kappa_minus_rho_xi"], -0.4, atol=1e-12)
    assert d["kappa_minus_rho_xi_negative"] is True
    assert any("kappa - rho*xi" in w for w in d["warnings"])


HP18_LONG = [
    # (params, T): |kappa - rho xi| T from 14 to 54. The first four were priced with a silent
    # strike-independent error of 3e-12 to 5.7e-7 (the direct CF branch formed beta + d by
    # cancellation, |phi(u - i)| > 1 near u = 0) while quad_converged was True; the last two
    # came back NaN at every strike (review r8[1], r8[3]).
    (dict(kappa=0.5, theta=0.04, xi=2.0, rho=0.95, v0=0.04), 10.0),
    (dict(kappa=0.8, theta=0.04, xi=2.0, rho=0.95, v0=0.04), 20.0),
    (dict(kappa=1.0, theta=0.2, xi=2.0, rho=0.95, v0=0.2), 25.0),
    (dict(kappa=0.1, theta=0.04, xi=1.0, rho=0.9, v0=0.04), 30.0),
    (dict(kappa=0.5, theta=0.04, xi=2.0, rho=0.95, v0=0.04), 20.0),
    (dict(kappa=0.1, theta=0.04, xi=2.0, rho=0.95, v0=0.04), 30.0),
]


@pytest.mark.crossval
@pytest.mark.parametrize("p, T", HP18_LONG,
                         ids=[f"k{p['kappa']}-xi{p['xi']}-T{T:g}" for p, T in HP18_LONG])
def test_long_dated_negative_share_measure_reversion_matches_shifted_lewis(p, T):
    """HP-18 deep in the regime (kappa - rho xi/2 <= 0, so the u - i/2 contour is invalid): the
    oracle uses Im z = -alpha with kappa - rho xi alpha > 0. Every strike must be priced to
    1e-11 * S with the convergence flag set."""
    K = np.array([1.0, 25.0, 50.0, 100.0, 200.0, 500.0])
    want = heston_call_lewis(S, K, T, 0.03, 0.0, **p)
    res = heston.price(S, K, T, 0.03, 0.0, "call", **p)
    assert_close(res.price, want, atol=1e-11 * S, label=f"HP-18 long {p} T={T}")
    d = res.diagnostics
    assert d["quad_converged"] is True and d["nan_strikes"] == 0
    assert d["kappa_minus_rho_xi_negative"] is True


@pytest.mark.crossval
def test_long_dated_hp18_greeks_match_oracle_finite_differences():
    """HP-18 at |kappa - rho xi| T = 28 (all strikes were NaN before the fix): delta, theta, rho,
    dv0 and vega = dV/d(sqrt v0) against central differences of the shifted-contour oracle."""
    p = dict(kappa=0.5, theta=0.04, xi=2.0, rho=0.95, v0=0.04)
    K = np.array([50.0, 100.0, 200.0])
    T, r, q = 20.0, 0.03, 0.01
    g = heston.price(S, K, T, r, q, "call", **p, greeks=True).greeks

    def o(S_=S, T_=T, r_=r, **kw):
        return heston_call_lewis(S_, K, T_, r_, q, **dict(p, **kw))

    hS = 0.05
    assert_close(g.delta, (o(S_=S + hS) - o(S_=S - hS)) / (2 * hS), atol=1e-6, label="delta")
    hT = 1e-3 * T
    assert_close(g.theta, -(o(T_=T + hT) - o(T_=T - hT)) / (2 * hT), rtol=1e-6, atol=1e-9,
                 label="theta")
    hr = 1e-4
    assert_close(g.rho, (o(r_=r + hr) - o(r_=r - hr)) / (2 * hr), rtol=1e-6, label="rho")
    hv = 1e-5
    dv0 = (o(v0=p["v0"] + hv) - o(v0=p["v0"] - hv)) / (2 * hv)
    assert_close(g.extras["dv0"], dv0, rtol=1e-6, label="dv0")
    assert_close(g.vega, 2.0 * math.sqrt(p["v0"]) * dv0, rtol=1e-6, label="vega")


def test_hp18_beyond_the_resolvable_range_is_nan_with_diagnostic():
    """No silent failure: past |kappa - rho xi| T = 300 the P1 peak (u ~ e^{-300}) is beyond the
    head grading; every strike and Greek is NaN, quad_converged is False and a warning says why."""
    p = dict(kappa=0.1, theta=0.04, xi=5.0, rho=0.95, v0=0.04)   # |kappa - rho xi| T = 325.5
    res = heston.price(S, np.array([50.0, 100.0]), 70.0, 0.03, 0.0, "call", **p, greeks=True)
    d = res.diagnostics
    assert np.all(np.isnan(np.asarray(res.price)))
    assert d["quad_converged"] is False and d["nan_strikes"] == 2
    assert any("beyond the resolvable HP-18 range" in w for w in d["warnings"])
    for name, v in _greek_cells(res.greeks).items():
        assert np.all(np.isnan(v)), name


def _m1_share(T, kappa, theta, xi, rho, v0):
    """E^S[x], x = ln(S_T/F), under the share measure (closed form, written here): there
    dv = (kappa theta - (kappa - rho xi) v) dt + ..., dx = v/2 dt + ..., so
    E^S[x] = (1/2) [theta_S T + (v0 - theta_S)(1 - e^{-kappa_S T}) / kappa_S] with
    kappa_S = kappa - rho xi and theta_S = kappa theta / kappa_S."""
    kS = kappa - rho * xi
    thS = kappa * theta / kS
    return 0.5 * (thS * T + (v0 - thS) * (-math.expm1(-kS * T)) / kS)


CF_SETS = [(p, T) for p, T in HP18_LONG] + [(BASE, 1.0), (HP18, 10.0)]


@pytest.mark.crossval
@pytest.mark.parametrize("p, T", CF_SETS,
                         ids=[f"k{p['kappa']}-xi{p['xi']}-T{T:g}" for p, T in CF_SETS])
def test_cf_share_measure_first_moment_matches_closed_form(p, T):
    """Review r8[1]: near u = 0, log phi(u - i) = i u E^S[x] + O(u^2). The direct CF branch lost
    1e-7 (relative) of this moment, 3.7e3 at |kappa - rho xi| T = 54. A Richardson estimate of
    Im log phi(u - i) / u at u = 1e-6 / |m1| must match the closed form to 1e-9."""
    m1 = _m1_share(T, p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"])
    h = 1e-6 / abs(m1)
    lf = heston._log_cf_x(np.array([h - 1j, 2 * h - 1j]), T, p["kappa"], p["theta"], p["xi"],
                          p["rho"], p["v0"])
    est = (4.0 * lf[0].imag / h - lf[1].imag / (2 * h)) / 3.0
    assert_close(est, m1, rtol=1e-9, label="E^S[x] from the CF")


@pytest.mark.invariant
def test_cf_modulus_is_at_most_one_near_the_p1_peak():
    """Review r8[1]: |phi(u - i)| = |E[e^{x} e^{iux}]| <= E[e^x] = 1 and |phi(u)| <= 1; the direct
    branch gave |phi(1e-16 - i)| = 1.0000000112 at kappa=1, xi=2, rho=0.95, T=25."""
    p = dict(kappa=1.0, theta=0.2, xi=2.0, rho=0.95, v0=0.2)
    u = np.concatenate([np.geomspace(1e-30, 1e-6, 300), np.linspace(1e-3, 50.0, 300)])
    args = (25.0, p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"])
    mod1 = np.abs(np.exp(heston._log_cf_x(u - 1j, *args)))
    mod2 = np.abs(np.exp(heston._log_cf_x(u, *args)))
    assert np.max(mod1) <= 1.0 + 1e-14 and np.max(mod2) <= 1.0 + 1e-14, (np.max(mod1), np.max(mod2))


def test_error_estimate_sees_characteristic_function_error(monkeypatch):
    """Review r8[1]: panel bisection cannot see a CF evaluation error (the old direct branch was
    5.7e-7 off with an estimate of 1.6e-11 and quad_converged True). A CF with |phi(u - i)| > 1
    near u = 0 must raise the error estimate, clear quad_converged and NaN the prices."""
    original = heston._log_cf_x

    def broken(z, *a):
        out = original(z, *a)
        z = np.atleast_1d(np.asarray(z, dtype=complex))
        return out + np.where((z.imag < -0.5) & (z.real < 1e-9), 1e-6, 0.0)

    monkeypatch.setattr(heston, "_log_cf_x", broken)
    res = heston.price(S, np.array([90.0, 100.0]), 1.0, 0.03, 0.0, "call", **BASE, greeks=True)
    d = res.diagnostics
    assert d["cf_modulus_excess"] > 5e-7
    assert d["quad_converged"] is False and d["nan_strikes"] == 2
    assert np.all(np.isnan(np.asarray(res.price)))
    assert any("characteristic function" in w for w in d["warnings"])
    assert np.all(np.isnan(np.asarray(res.greeks.vega)))


def test_kappa_minus_rho_xi_flag_off_in_the_normal_regime():
    """The HP-18 flag must not fire for equity-like rho < 0."""
    d = heston.price(S, 100.0, 1.0, 0.03, 0.0, "call", **BASE).diagnostics
    assert_close(d["kappa_minus_rho_xi"], 2.0 + 0.7 * 0.4, atol=1e-12)
    assert d["kappa_minus_rho_xi_negative"] is False


# ---------------------------------------------------------------------------
# legacy fixed path (negative control) and diagnostics
# ---------------------------------------------------------------------------

def test_legacy_fixed_path_still_shows_the_defects():
    """Negative control: explicit u_max/n_nodes is the old fixed-GL path and keeps its errors."""
    leg = heston.price(S0_DO, 0.01 * S0_DO, 1.0, R_DO, Q_DO, "call", **DO01,
                       u_max=200.0, n_nodes=160)
    fwd_intrinsic = S0_DO * math.exp(-Q_DO) - 0.01 * S0_DO * math.exp(-R_DO)
    assert float(leg.price) - fwd_intrinsic < -8.0           # DO-01: -8.03
    assert leg.diagnostics["quadrature"] == "legacy_fixed_gauss_legendre"
    assert leg.diagnostics["quad_converged"] is None          # not checked on this path
    one_h = float(heston.price(S, 100.0, 1.0 / 8760, 0.03, 0.0, "call", **BASE,
                               u_max=200.0, n_nodes=160).price)
    want = float(heston_call_lewis(S, 100.0, 1.0 / 8760, 0.03, 0.0, **BASE)[0])
    assert (one_h - want) / want < -0.3                        # the 1-hour ATM defect


def test_adaptive_diagnostics_are_reported():
    """Convergence diagnostic: scheme name, u_max, total nodes, error estimate, converged flag."""
    d = heston.price(S, np.array([80.0, 100.0, 120.0]), 0.5, 0.03, 0.0, "call",
                     **BASE).diagnostics
    assert d["quadrature"] == "adaptive_composite_gauss_legendre"
    assert d["u_max"] > 0 and d["n_nodes"] > 0
    assert d["quad_converged"] is True
    assert 0.0 <= d["quad_error_estimate"] <= d["quad_tol"] * (S + 120.0)
    assert d["measure"] == "Q-model:heston"


def test_unreachable_accuracy_returns_nan_with_diagnostic():
    """No silent failure: a node budget too small for the deep 1h strike gives NaN + a reason."""
    K = np.array([1.0, 100.0])
    res = heston.price(S, K, 1.0 / 8760, 0.03, 0.0, "call", **BASE, max_nodes=256)
    px = np.asarray(res.price)
    assert np.isnan(px[0])
    assert res.diagnostics["quad_converged"] is False
    assert res.diagnostics["nan_strikes"] >= 1
    assert res.diagnostics["warnings"]


_GREEK_FIELDS = ("delta", "gamma", "vega", "theta", "rho")


def _greek_cells(g):
    out = {f: np.atleast_1d(np.asarray(getattr(g, f), dtype=float)) for f in _GREEK_FIELDS}
    out.update({k: np.atleast_1d(np.asarray(v, dtype=float)) for k, v in g.extras.items()})
    return out


@pytest.mark.parametrize("T, K, kw", [
    (1.0 / 8760, [1.0, 100.0], dict(max_nodes=256)),
    (1.0 / 365, [1.0, 100.0, 1000.0], dict(max_nodes=1024)),
], ids=["1h-256-nodes", "1d-1024-nodes"])
def test_greeks_are_nan_wherever_the_price_is_nan(T, K, kw):
    """Review r8[0] (blocker): a NaN-priced strike reported finite, meaningless vega, theta, rho
    and extras (theta +50403 at K=1 with max_nodes=256, true -0.03; theta +54.2 at T=1e-9,
    K=200, true 0). Every Greek must be NaN exactly where the price is NaN. (The T=1e-9 case
    needs 2^18 nodes per revaluation, ~5 s; the small budgets reproduce the same mechanism.)"""
    res = heston.price(S, np.array(K), T, 0.03, 0.0, "call", **BASE, **kw, greeks=True)
    px = np.asarray(res.price)
    nan = np.isnan(px)
    assert nan.any() and not nan.all()
    for name, v in _greek_cells(res.greeks).items():
        assert np.all(np.isnan(v[nan])), (name, v)
        assert np.all(np.isfinite(v[~nan])), (name, v)


def test_greeks_all_nan_without_revaluation_when_quadrature_fails(monkeypatch):
    """Review r8[0]: on the all-NaN failure path (no u_max found) the Greek bumps used to run a
    fresh adaptive solve each and return finite numbers. They must be NaN, with no revaluation."""
    calls = []
    original = heston._adaptive

    def spy(*a, **kw):
        calls.append(1)
        return original(*a, **kw)

    monkeypatch.setattr(heston, "_choose_umax", lambda *a, **kw: (None, math.nan))
    monkeypatch.setattr(heston, "_adaptive", spy)
    res = heston.price(S, np.array([90.0, 100.0]), 0.5, 0.03, 0.0, "call", **BASE, greeks=True)
    assert np.all(np.isnan(np.asarray(res.price)))
    assert len(calls) == 1
    for name, v in _greek_cells(res.greeks).items():
        assert np.all(np.isnan(v)), name
    assert res.diagnostics["quad_converged"] is False


@pytest.mark.crossval
def test_loose_quad_tol_prices_within_tolerance():
    """Review r8[2]: quad_tol=1e-4 (accepted by the validator) returned NaN at every strike with
    quad_converged True and no warning, because the NaN threshold 1e-7 ignored quad_tol."""
    K = np.array([50.0, 100.0, 150.0])
    for T in (1.0 / 365, 1.0):
        res = heston.price(S, K, T, 0.03, 0.0, "call", **BASE, quad_tol=1e-4)
        want = heston_call_lewis(S, K, T, 0.03, 0.0, **BASE)
        assert_close(res.price, want, atol=1e-4 * (S + K.max()), label=f"quad_tol=1e-4 T={T}")
        assert res.diagnostics["nan_strikes"] == 0
        assert res.diagnostics["quad_converged"] is True


@pytest.mark.invariant
@pytest.mark.parametrize("quad_tol", [1e-4, 3e-5, 1e-5, 1e-6, 1e-8, 1e-12])
def test_convergence_diagnostics_never_contradict_each_other(quad_tol):
    """Review r8[2]: quad_converged True must imply every finite-K price is finite and within
    quad_tol; any NaN'd strike must clear quad_converged and leave a warning."""
    cases = [dict(T=1.0 / 365, K=[50.0, 100.0, 150.0], kw={}),
             dict(T=1.0, K=[50.0, 100.0, 150.0, np.nan], kw={}),
             dict(T=1.0 / 8760, K=[1.0, 100.0], kw=dict(max_nodes=256))]
    for c in cases:
        K = np.array(c["K"])
        res = heston.price(S, K, c["T"], 0.03, 0.0, "call", **BASE, quad_tol=quad_tol, **c["kw"])
        d = res.diagnostics
        px = np.asarray(res.price)
        fin = np.isfinite(K)
        nan_fin = int(np.count_nonzero(np.isnan(px[fin])))
        assert d["nan_strikes"] == nan_fin
        if d["quad_converged"]:
            assert nan_fin == 0
            scale = S * math.exp(-0.0 * c["T"]) + K[fin] * math.exp(-0.03 * c["T"])
            assert np.all(d["quad_error_estimate_by_strike"][fin] <= quad_tol * scale)
        if nan_fin:
            assert d["quad_converged"] is False and d["warnings"]


# ---------------------------------------------------------------------------
# small-xi branch (HP-02, HP-24)
# ---------------------------------------------------------------------------

def _vbar(kappa, theta, v0, T):
    return theta + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / (kappa * T)


@pytest.mark.invariant
def test_xi_zero_is_black_scholes_with_average_variance():
    """HP-24: xi = 0 was rejected; it is exactly BS with
    vbar = theta + (v0 - theta)(1 - e^{-kT})/(kT)."""
    K = np.array([60.0, 90.0, 100.0, 110.0, 160.0])
    T, r, q = 1.0, 0.02, 0.01
    res = heston.price(S, K, T, r, q, "call", kappa=2.0, theta=0.04, xi=0.0, rho=-0.7, v0=0.09)
    sig = math.sqrt(_vbar(2.0, 0.04, 0.09, T))
    assert_close(res.price, _bs_call(S, K, T, r, q, sig), atol=1e-12 * S, label="xi=0")
    pr = _px(S, K, T, r, q, "put", kappa=2.0, theta=0.04, xi=0.0, rho=-0.7, v0=0.09)
    assert_close(pr, _bs_put(S, K, T, r, q, sig), atol=1e-12 * S, label="xi=0 put")


@pytest.mark.parametrize("rho", [0.0, -0.7])
def test_small_xi_is_continuous_with_the_xi_zero_branch(rho):
    """HP-02: the CF's (beta-d)/xi^2 cancellation gave 8.3e-3 error at xi=1e-7; now O(xi) -> 0.

    The true gap is ~0.03 * |rho| * xi * S (ERRATA HP-02: 2.9e-4 at xi=1e-4, rho=-0.7, S=100),
    so the band 0.05 * xi * S + 1e-11 * S is tight enough to catch any cancellation blow-up."""
    K = np.array([80.0, 100.0, 120.0])
    T, r = 1.0, 0.02
    bs_ref = _bs_call(S, K, T, r, 0.0, math.sqrt(_vbar(2.0, 0.04, 0.09, T)))
    for xi in (1e-6, 1e-7, 1e-8, 1e-10, 1e-12):
        got = _px(S, K, T, r, 0.0, "call", kappa=2.0, theta=0.04, xi=xi, rho=rho, v0=0.09)
        assert_close(got, bs_ref, atol=0.05 * xi * S + 1e-11 * S, label=f"xi={xi}")


@pytest.mark.parametrize("rho, order", [(0.0, 2.0), (-0.7, 1.0)])
def test_small_xi_convergence_order(rho, order):
    """HP-02: the Heston - BS(vbar) gap is O(xi^2) at rho = 0 and O(rho xi) otherwise."""
    T, r = 1.0, 0.02
    bs_ref = float(_bs_call(S, 100.0, T, r, 0.0, math.sqrt(_vbar(2.0, 0.04, 0.09, T))))
    xis = np.array([1e-2, 3e-3, 1e-3, 3e-4, 1e-4])
    gap = [float(heston.price(S, 100.0, T, r, 0.0, "call", kappa=2.0, theta=0.04, xi=x, rho=rho,
                              v0=0.09).price) - bs_ref for x in xis]
    assert abs(loglog_slope(xis, gap) - order) < 0.1


# ---------------------------------------------------------------------------
# invariants: parity, delta
# ---------------------------------------------------------------------------

@pytest.mark.invariant
@pytest.mark.parametrize("T", [1.0 / 365, 1.0, 10.0])
def test_put_call_parity(T):
    """Regression guard on the put branch (puts are built by parity, so this is not an
    independent check of the integral: HP-23); bounds above test the put values."""
    K = np.array([50.0, 90.0, 100.0, 110.0, 200.0])
    r, q = 0.03, 0.01
    c = _px(S, K, T, r, q, "call", **BASE)
    p = _px(S, K, T, r, q, "put", **BASE)
    assert_close(c - p, S * math.exp(-q * T) - K * math.exp(-r * T), atol=1e-10 * S, label="pcp")


@pytest.mark.crossval
@pytest.mark.parametrize("T", [1.0 / 365, 1.0])
def test_delta_analytic_matches_central_difference(T):
    """Analytic delta e^{-qT} P1 (HP-13) vs a central difference of converged prices."""
    r, q = 0.03, 0.02
    K = np.array([95.0, 100.0, 105.0]) if T < 0.1 else np.array([80.0, 100.0, 120.0])
    for right in ("call", "put"):
        g = heston.price(S, K, T, r, q, right, **BASE, greeks=True).greeks
        h = 1e-4 * S
        fd = (_px(S + h, K, T, r, q, right, **BASE)
              - _px(S - h, K, T, r, q, right, **BASE)) / (2 * h)
        assert_close(g.delta, fd, atol=1e-6, label=f"delta {right} T={T}")


# ---------------------------------------------------------------------------
# Greek hygiene (HP-17, HP-28, clipped bumps)
# ---------------------------------------------------------------------------

def _oracle(S_, K, T, r, q, **p):
    return heston_call_lewis(S_, K, T, r, q, **p)


@pytest.mark.crossval
@pytest.mark.parametrize("T", [1.0 / 365, 7.0 / 365, 1.0])
def test_greeks_match_oracle_finite_differences(T):
    """Gamma, theta (dV/dt per year), rho, dv0 and vega = dV/d(sqrt v0) against central
    differences of the independent Lewis oracle (legacy grid: rho off by 6e-6 at 7d, delta
    > 1 at 1d)."""
    r, q = 0.03, 0.01
    K = np.array([99.0, 100.0, 101.0]) if T < 0.01 else np.array([95.0, 100.0, 105.0])
    g = heston.price(S, K, T, r, q, "call", **BASE, greeks=True).greeks
    hS = 0.02 if T < 0.01 else (0.05 if T < 0.1 else 0.2)
    c0 = _oracle(S, K, T, r, q, **BASE)
    gam = (_oracle(S + hS, K, T, r, q, **BASE) - 2 * c0
           + _oracle(S - hS, K, T, r, q, **BASE)) / hS**2
    assert_close(g.gamma, gam, rtol=2e-3, atol=1e-6, label="gamma")
    hT = 1e-3 * T
    th = -(_oracle(S, K, T + hT, r, q, **BASE) - _oracle(S, K, T - hT, r, q, **BASE)) / (2 * hT)
    assert_close(g.theta, th, rtol=1e-4, atol=1e-6, label="theta")
    hr = 1e-4
    rh = (_oracle(S, K, T, r + hr, q, **BASE) - _oracle(S, K, T, r - hr, q, **BASE)) / (2 * hr)
    assert_close(g.rho, rh, rtol=1e-5, atol=1e-7, label="rho")
    hv = 1e-5
    up, dn = dict(BASE, v0=BASE["v0"] + hv), dict(BASE, v0=BASE["v0"] - hv)
    dv0 = (_oracle(S, K, T, r, q, **up) - _oracle(S, K, T, r, q, **dn)) / (2 * hv)
    assert_close(g.extras["dv0"], dv0, rtol=1e-5, atol=1e-7, label="dv0")
    # chain rule: dV/d(sqrt v0) = 2 sqrt(v0) dV/dv0
    assert_close(g.vega, 2.0 * math.sqrt(BASE["v0"]) * dv0, rtol=1e-5, atol=1e-7, label="vega")


def test_greek_bumps_reuse_the_base_quadrature_nodes(monkeypatch):
    """Bumped revaluations must reuse the base price's nodes: an adaptive grid per bump would
    add grid noise to every finite difference. Exactly one adaptive solve per call."""
    calls = []
    original = heston._adaptive

    def spy(*a, **kw):
        calls.append(1)
        return original(*a, **kw)

    monkeypatch.setattr(heston, "_adaptive", spy)
    res = heston.price(S, np.array([90.0, 100.0]), 0.5, 0.03, 0.0, "call", **BASE, greeks=True)
    assert len(calls) == 1
    assert res.diagnostics["greeks_nodes"] == "same quadrature nodes as the base price"


@pytest.mark.crossval
def test_clipped_bump_divides_by_the_step_actually_taken():
    """Plan §1.2: with v0 < bump size the legacy stencil clipped v0 - h at 1e-8 but divided by
    2h (25% low). dV/dv0 and dV/dkappa must match oracle central differences."""
    p = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=5e-5)
    K = np.array([95.0, 100.0, 105.0])
    T = 0.25
    g = heston.price(S, K, T, 0.03, 0.0, "call", **p, greeks=True).greeks
    h = 1e-6
    dv0 = (_oracle(S, K, T, 0.03, 0.0, **dict(p, v0=p["v0"] + h))
           - _oracle(S, K, T, 0.03, 0.0, **dict(p, v0=p["v0"] - h))) / (2 * h)
    assert_close(g.extras["dv0"], dv0, rtol=1e-3, label="dv0 at tiny v0")
    pk = dict(p, v0=0.04, theta=0.06, kappa=5e-5)  # theta != v0 so dV/dkappa is material
    gk = heston.price(S, K, T, 0.03, 0.0, "call", **pk, greeks=True).greeks
    dk = (_oracle(S, K, T, 0.03, 0.0, **dict(pk, kappa=pk["kappa"] + h))
          - _oracle(S, K, T, 0.03, 0.0, **dict(pk, kappa=pk["kappa"] - h))) / (2 * h)
    assert_close(gk.extras["dkappa"], dk, rtol=1e-3, atol=1e-8, label="dkappa at tiny kappa")


@pytest.mark.parametrize("rho", [-0.95, 0.95])
def test_variance_sensitivities_positive_when_converged(rho):
    """HP-17: under-converged quadrature produced spurious dC/dv0 < 0 at tau=0.1, xi=1.5
    (legacy grid: -7.4, -10.1, -13.1 on this strike set).

    Strictly positive where the option has material time value (> 1e-6 S over intrinsic);
    elsewhere the true sensitivity is ~1e-20 and a bump of rounding-level prices (~1e-14 S)
    can only be bounded, |noise| <= 1e-12 S / 2h ~ 1e-7."""
    K = np.linspace(60.0, 160.0, 11)
    p = dict(kappa=2.0, theta=0.01, xi=1.5, rho=rho, v0=0.01)
    res = heston.price(S, K, 0.1, 0.03, 0.0, "call", **p, greeks=True)
    tv = np.asarray(res.price) - np.maximum(S - K * math.exp(-0.03 * 0.1), 0.0)
    material = tv > 1e-6 * S
    assert material.sum() >= 4
    for name in ("dv0", "dtheta"):
        sens = np.asarray(res.greeks.extras[name])
        assert np.all(sens[material] > 0.0), name
        assert np.all(sens >= -1e-7), name


@pytest.mark.crossval
def test_dxi_at_tiny_xi_is_not_rounding_noise():
    """Review r8[5]: the xi step min(1e-4, 1e-2 xi) was 1e-14 at xi = 1e-12 and dxi came out
    -0.355 (true -0.18145). Golden: dV/dxi at xi = 0+ from a three-level Richardson fit of
    oracle prices at xi = 0.01, 0.02, 0.04 minus Black-Scholes with the average variance."""
    p = dict(kappa=2.0, theta=0.04, rho=-0.7, v0=0.09)
    T, r = 1.0, 0.02
    bs0 = float(_bs_call(S, 100.0, T, r, 0.0, math.sqrt(_vbar(2.0, 0.04, 0.09, T))))
    h = 1e-2
    g = [float(heston_call_lewis(S, 100.0, T, r, 0.0, xi=x, **p)[0]) - bs0
         for x in (h, 2 * h, 4 * h)]
    M = np.array([[h, h**2, h**3], [2 * h, 4 * h**2, 8 * h**3], [4 * h, 16 * h**2, 64 * h**3]])
    a = float(np.linalg.solve(M, np.array(g))[0])
    for xi in (0.0, 1e-12, 1e-10, 1e-8, 1e-6):
        res = heston.price(S, 100.0, T, r, 0.0, "call", xi=xi, **p, greeks=True)
        assert_close(res.greeks.extras["dxi"], a, rtol=1e-4, label=f"dxi at xi={xi}")


def test_theta_step_is_at_most_one_percent_of_maturity(monkeypatch):
    """ERRATA MS-27: a theta step of T/2 leaves a ~3.4% bias; every engine keeps h_T <= 0.01 T."""
    seen = []
    original = heston.central_bump

    def spy(x, h, **kw):
        seen.append((x, h, kw))
        return original(x, h, **kw)

    monkeypatch.setattr(heston, "central_bump", spy)
    T = 0.25
    heston.price(S, 100.0, T, 0.03, 0.0, "call", **BASE, greeks=True)
    # T = 0.25 is the only bumped quantity near 0.25 (S, sqrt v0, r, v0, theta, xi, rho, kappa)
    t_steps = [(h, kw) for x, h, kw in seen if abs(x - T) < 1e-9]
    assert len(t_steps) == 1
    h, kw = t_steps[0]
    assert h <= 0.01 * T and kw["lower"] <= T - h


def test_sensitivity_units_are_labelled():
    """HP-28 / conventions §2: vega is dV/d(sqrt v0); dv0, dtheta are per unit variance."""
    res = heston.price(S, 100.0, 1.0, 0.03, 0.0, "call", **BASE, greeks=True)
    d = res.diagnostics
    assert d["vega_kind"] == "sqrt_v0"
    u = d["sensitivity_units"]
    assert "sqrt" in u["vega"] and "vol" in u["vega"]
    assert "variance" in u["dv0"] and "variance" in u["dtheta"]
    assert "calendar year" in u["theta"]
    assert set(res.greeks.extras) == {"dv0", "dtheta", "dxi", "drho", "dkappa"}


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad, msg", [
    (dict(K=-1.0), "strike K"), (dict(K=0.0), "strike K"), (dict(T=-0.1), "time to expiry"),
    (dict(S=-1.0), "spot S"), (dict(xi=-0.1), "xi >= 0"), (dict(right="straddle"), "right must"),
    (dict(v0=0.0), "v0 > 0"), (dict(rho=1.0), "rho < 1"), (dict(quad_tol=0.0), "quad_tol"),
    (dict(max_nodes=64), "max_nodes"),
])
def test_invalid_inputs_raise(bad, msg):
    """conventions §5: invalid input raises ValueError (legacy K <= 0 returned NaN silently)."""
    args = dict(S=S, K=100.0, T=1.0, r=0.03, q=0.0, right="call", **BASE)
    args.update(bad)
    with pytest.raises(ValueError, match=msg):
        heston.price(**args)


@pytest.mark.parametrize("field", ["S", "T", "r", "q", "kappa", "v0"])
@pytest.mark.parametrize("fn", ["price", "price_mc"])
def test_non_scalar_inputs_other_than_strike_raise(fn, field):
    """Review r7[9]: an array S, T, r or q raised a raw TypeError ('only 0-dimensional arrays can
    be converted') on numpy 2 and a DeprecationWarning on 1.26. Only K is vectorized."""
    args = dict(S=S, K=100.0, T=1.0, r=0.03, q=0.0, right="call", **BASE)
    args[field] = np.array([args[field], args[field]])
    kw = dict(n_paths=100, n_steps=2, seed=1) if fn == "price_mc" else {}
    with pytest.raises(ValueError, match="vectorized over K only"):
        getattr(heston, fn)(**args, **kw)


def test_nan_inputs_give_nan_prices_and_greeks_without_warnings():
    """Input policy: NaN inputs propagate to NaN prices and NaN Greeks in their own cells, with
    no exception and no RuntimeWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for field in ("S", "T", "r", "xi", "v0"):
            args = dict(S=S, K=np.array([90.0, 110.0]), T=1.0, r=0.03, q=0.0, right="call", **BASE)
            args[field] = math.nan
            res = heston.price(**args, greeks=True)
            assert np.all(np.isnan(np.asarray(res.price))), field
            for name, v in _greek_cells(res.greeks).items():
                assert np.all(np.isnan(v)), (field, name)
        res = heston.price(S, np.array([100.0, np.nan]), 1.0, 0.03, 0.0, "call", **BASE,
                           greeks=True)
        px = np.asarray(res.price)
        assert np.isfinite(px[0]) and np.isnan(px[1])
        for name, v in _greek_cells(res.greeks).items():
            assert np.isfinite(v[0]) and np.isnan(v[1]), name


def test_limits_and_nan_propagation():
    """S = 0 returns the limits; T = 0 the payoff; NaN strikes stay NaN (conventions §5)."""
    K = np.array([90.0, 110.0])
    assert_close(_px(0.0, K, 1.0, 0.03, 0.0, "call", **BASE), [0.0, 0.0], atol=1e-15)
    assert_close(_px(0.0, K, 1.0, 0.03, 0.0, "put", **BASE), K * math.exp(-0.03), atol=1e-12)
    assert_close(_px(S, K, 0.0, 0.03, 0.0, "call", **BASE), [10.0, 0.0], atol=1e-15)
    px = _px(S, np.array([100.0, np.nan]), 1.0, 0.03, 0.0, "call", **BASE)
    assert np.isfinite(px[0]) and np.isnan(px[1])


# ---------------------------------------------------------------------------
# Monte Carlo diagnostic and measures relabel
# ---------------------------------------------------------------------------

def test_price_mc_warns_when_feller_is_violated():
    """Plan §1 (M): full-truncation Euler is biased when 2 kappa theta < xi^2; say so."""
    bad = heston.price_mc(S, 100.0, 0.5, 0.03, 0.0, "call", kappa=1.0, theta=0.04, xi=0.6,
                          rho=-0.7, v0=0.04, n_paths=2000, n_steps=8, seed=1)
    assert bad.diagnostics["feller_satisfied"] is False
    assert any("Feller" in w and "biased" in w for w in bad.diagnostics["warnings"])
    ok = heston.price_mc(S, 100.0, 0.5, 0.03, 0.0, "call", kappa=2.0, theta=0.04, xi=0.3,
                         rho=-0.7, v0=0.04, n_paths=2000, n_steps=8, seed=1)
    assert ok.diagnostics["feller_satisfied"] is True
    assert not ok.diagnostics["warnings"]


def test_feller_boundary_counts_as_satisfied():
    """Review r7[8]: the textbook defaults kappa=2, theta=0.04, xi=0.4 sit exactly on the Feller
    boundary, but 2*2*0.04 - 0.4**2 = -2.8e-17 in float64, so price and price_mc reported a
    violation (and price_mc warned '0.16 < 0.16'). The boundary is inclusive up to rounding."""
    p = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
    d = heston.price(S, 100.0, 0.5, 0.03, 0.0, "call", **p).diagnostics
    assert d["feller_satisfied"] is True
    mc = heston.price_mc(S, 100.0, 0.5, 0.03, 0.0, "call", **p, n_paths=1000, n_steps=8, seed=1)
    assert mc.diagnostics["feller_satisfied"] is True
    assert not any("Feller" in w for w in mc.diagnostics["warnings"])
    just_out = dict(p, xi=0.4 * (1.0 + 1e-9))   # 2e-9 relative violation is still reported
    assert heston.price(S, 100.0, 0.5, 0.03, 0.0, "call",
                        **just_out).diagnostics["feller_satisfied"] is False


def test_heston_p_to_q_feller_relabel():
    """measures: 'feller_Q' held only 2 kappa* theta* (the LHS of 2 kappa theta >= xi^2)."""
    out = measures.heston_p_to_q(2.0, 0.04, -0.5)
    assert "feller_Q" not in out
    assert_close(out["two_kappa_theta_Q"], 2.0 * 2.0 * 0.04, atol=1e-14)  # = 2 kappa theta
    assert "feller_Q_margin" not in out
    viol = measures.heston_p_to_q(2.0, 0.04, -0.5, xi=0.5)
    assert_close(viol["feller_Q_margin"], 0.16 - 0.25, atol=1e-14)
    assert viol["feller_Q_satisfied"] is False
    ok = measures.heston_p_to_q(2.0, 0.04, -0.5, xi=0.3)
    assert ok["feller_Q_satisfied"] is True


def test_heston_p_to_q_feller_boundary_agrees_with_heston_pricer():
    """Verifier follow-up to review r7[8]: on the exact boundary (2 kappa theta = xi^2, which is
    -2.8e-17 in float64) measures.heston_p_to_q said False while heston.price said True."""
    p = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
    q = measures.heston_p_to_q(p["kappa"], p["theta"], -0.5, xi=p["xi"])
    d = heston.price(S, 100.0, 0.5, 0.03, 0.0, "call", **p).diagnostics
    assert q["feller_Q_satisfied"] is True and d["feller_satisfied"] is True
    assert measures.heston_p_to_q(2.0, 0.04, -0.5, xi=0.4 * (1.0 + 1e-9))["feller_Q_satisfied"] is False


# ---------------------------------------------------------------------------
# replication: Ticket-A defined-outcome cap (DO-01) and performance
# ---------------------------------------------------------------------------

def _solve_cap(call, put):
    m = 0.9889
    budget = call(0.01 * S0_DO) + put(S0_DO) - put(0.9 * S0_DO) - m * S0_DO
    Kc = brentq(lambda k: call(k) - budget, 1.01 * S0_DO, 3.0 * S0_DO, xtol=1e-8)
    return Kc, Kc / S0_DO - 1.0


@pytest.mark.replication
def test_ticket_a_cap_replication():
    """Approximate replication of ERRATA DO-01: Heston plug 848.31 / cap 13.8086% (the spec's
    23.6158% is a quadrature artifact); BS flat 16% anchor 866.27 / 16.2182%."""
    T = 1.0

    def hc(k):
        return float(heston.price(S0_DO, k, T, R_DO, Q_DO, "call", **DO01).price)

    def hp(k):
        return float(heston.price(S0_DO, k, T, R_DO, Q_DO, "put", **DO01).price)

    kc, cap = _solve_cap(hc, hp)
    assert abs(kc - 848.31) < 0.01 and abs(100 * cap - 13.8086) < 1e-3
    bkc, bcap = _solve_cap(lambda k: float(_bs_call(S0_DO, k, T, R_DO, Q_DO, 0.16)),
                           lambda k: float(_bs_put(S0_DO, k, T, R_DO, Q_DO, 0.16)))
    assert abs(bkc - 866.27) < 0.01 and abs(100 * bcap - 16.2182) < 1e-3


def test_fifty_strike_chain_is_fast():
    """CF caching across strikes survives the adaptive grid: 50 strikes at T=0.5 << 50 ms."""
    K = np.linspace(50.0, 150.0, 50)
    heston.price(S, K, 0.5, 0.03, 0.0, "call", **BASE)  # warm-up
    best = math.inf
    for _ in range(5):
        t0 = time.perf_counter()
        heston.price(S, K, 0.5, 0.03, 0.0, "call", **BASE)
        best = min(best, time.perf_counter() - t0)
    assert best < 0.05, f"{1e3 * best:.1f} ms"
