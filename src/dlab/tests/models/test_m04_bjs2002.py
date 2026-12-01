"""Bjerksund & Stensland (2002) two-step-boundary American approximation (catalog MS.C17;
``dlab.models.approximations.price(..., method="bjs2002")``).

Goldens come from closed forms or independent implementations, never from the code under test:
- the bivariate normal CDF against ``scipy.stats.multivariate_normal.cdf``, Owen's T (oracle) and,
  in the tails, ``scipy.integrate.quad`` of the conditional representation;
- the psi function of the oracle (a plain transcription of Haug 2007 §3.2.2, Owen-T bivariate
  normal) against a one-dimensional quadrature of the killed transition densities, which checks
  the transcription itself; then the library against that oracle on a grid (~1e-10);
- the lattice (``dlab.models.binomial``: Leisen-Reimer 1001 steps by default, CRR 4000 steps in
  the slow test): BjS-2002 is the value of a feasible exercise strategy, so a lower bound;
- the European closed form (``scipy.stats.norm``) and intrinsic value from below, ERRATA MS-28
  upper bounds from above.
Haug's printed BjS-2002 table values are not used: they could not be checked against the source,
and the worked example S=42, K=40, T=0.75, r=4%, b=-4%, sigma=35% commonly quoted as 5.2704 is
the BjS-1993 value (both this library's 'bjs' and the oracle give 5.27040 for 1993 and 5.28686 for
2002; LR-2001 gives 5.3090).
"""
from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

from dlab.models import approximations as apx
from dlab.models import binomial
from dlab.tests._helpers import assert_close
from dlab.tests._m04_oracle import bjs2002 as orc

_GREEKS = ("delta", "gamma", "vega", "theta", "rho")


def _bsm_ref(S, K, T, r, q, sigma, right):
    K = np.asarray(K, dtype=float)
    s = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / s
    d2 = d1 - s
    if right == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def _upper_bound(S, K, T, r, q, right):
    """ERRATA MS-28: call <= S max(1, e^{-qT}), put <= K max(1, e^{-rT})."""
    K = np.asarray(K, dtype=float)
    if right == "call":
        return S * max(1.0, math.exp(-q * T)) * np.ones_like(K)
    return K * max(1.0, math.exp(-r * T))


def _px(*args, method="bjs2002", **kw):
    return np.asarray(apx.price(*args, method=method, **kw).price, dtype=float)


def _lattice(S, K, T, r, sigma, q, right, steps=1001, method="lr"):
    return np.asarray(binomial.price(S, K, T, r, sigma, q, right, style="american", steps=steps,
                                     method=method).price, dtype=float)


def _oracle(S, K, T, r, q, sigma, right):
    b = r - q
    return orc.call(S, K, T, r, b, sigma)[0] if right == "call" else orc.put(S, K, T, r, b, sigma)


# ---------------------------------------------------------------------------
# bivariate normal CDF
# ---------------------------------------------------------------------------

@pytest.mark.crossval
def test_bvn_cdf_matches_scipy_and_owen_t():
    """Bulk accuracy: |M - reference| <= 1e-12 against scipy's multivariate_normal (Genz) and
    Owen's T over a grid that includes both correlations the module uses (+/- sqrt(t1/T))."""
    rhos = (apx._RHO_T1, -apx._RHO_T1, 0.0, 0.5, -0.9, 0.95)
    pts = (-4.0, -2.3, -0.7, 0.0, 0.4, 1.5, 3.2)
    for rho in rhos:
        a, b = (np.array(x) for x in zip(*itertools.product(pts, pts)))
        got = apx.bvn_cdf(a, b, rho)
        ref_owen = np.array([orc.bvn(x, y, rho) for x, y in zip(a, b)])
        cov = [[1.0, rho], [rho, 1.0]]
        ref_mvn = np.array([multivariate_normal.cdf([x, y], mean=[0.0, 0.0], cov=cov,
                                                    abseps=1e-14, releps=1e-14)
                            for x, y in zip(a, b)])
        assert_close(got, ref_owen, atol=1e-13, label=f"owen rho={rho}")
        assert_close(got, ref_mvn, atol=1e-10, label=f"mvn rho={rho}")
    assert isinstance(apx.bvn_cdf(0.1, -0.2, 0.3), float)


@pytest.mark.crossval
@pytest.mark.parametrize("a,b,rho", [(-10.0, -8.0, 0.786), (-10.0, -8.0, -0.786),
                                     (-30.0, 5.0, 0.786), (-6.0, -9.0, -0.786),
                                     (-3.0, -7.0, 0.786), (-20.0, -20.0, 0.786),
                                     (-5.0, 40.0, -0.786), (-1.0, -12.0, 0.5)])
def test_bvn_cdf_keeps_relative_accuracy_in_the_tails(a, b, rho):
    """Deep tails (down to ~1e-198) keep ~1e-11 relative accuracy (the psi terms multiply M by
    (I/S)^kappa, which can be huge). Reference: adaptive quad of pdf(x) N((b - rho x)/s) over
    x <= min(a, b) (the integrand is negligible 40 below the upper limit)."""
    s = math.sqrt(1.0 - rho * rho)
    lo, hi = min(a, b), max(a, b)
    mode = rho * hi if rho * hi < lo else lo
    ref, _ = quad(lambda x: norm.pdf(x) * norm.cdf((hi - rho * x) / s), lo - 40.0, lo,
                  points=[mode] if lo - 40.0 < mode < lo else None, epsabs=0.0, epsrel=1e-13,
                  limit=500)
    assert ref > 0.0
    assert_close(apx.bvn_cdf(a, b, rho), ref, rtol=1e-11, label="tail")


@pytest.mark.parametrize("kwargs", [dict(rho=0.99), dict(rho=-1.0), dict(a=np.inf),
                                    dict(b=np.nan)])
def test_bvn_cdf_rejects_invalid_input(kwargs):
    args = dict(a=0.0, b=0.0, rho=0.5)
    args.update(kwargs)
    with pytest.raises(ValueError):
        apx.bvn_cdf(**args)


# ---------------------------------------------------------------------------
# transcription: oracle psi vs quadrature; library vs oracle
# ---------------------------------------------------------------------------

@pytest.mark.invariant
@pytest.mark.parametrize("S,K,T,r,b,sigma", [(42.0, 40.0, 0.75, 0.04, -0.04, 0.35),
                                             (100.0, 100.0, 1.0, 0.08, 0.02, 0.25),
                                             (90.0, 100.0, 3.0, 0.05, 0.03, 0.2)])
def test_oracle_psi_matches_two_period_quadrature(S, K, T, r, b, sigma):
    """psi(S, T, gamma, H, I2, I1, t1) is e^{-rT} E[S_T^gamma 1{S_T <= H, no hit of I2 on
    [0, t1], no hit of I1 on [t1, T]}]; a quadrature over ln S(t1) with the method-of-images
    densities reproduces the bivariate-normal closed form (checks the signs of e3, e4 and the
    -rho of the second-period reflections) for every (gamma, H) the call formula uses."""
    beta, I1, I2, t1 = orc.triggers(K, T, r, b, sigma)
    assert K < I1 < I2 and S < I1
    for g, H in ((0.0, I1), (0.0, K), (1.0, I1), (1.0, K), (beta, I1)):
        closed = orc.psi(S, T, g, H, I2, I1, t1, r, b, sigma)
        assert_close(closed, orc.psi_quadrature(S, T, g, H, I2, I1, t1, r, b, sigma),
                     rtol=1e-10, label=f"psi gamma={g} H={H}")


@pytest.mark.crossval
def test_matches_independent_oracle_on_a_grid():
    """Library (log space, quadrature bivariate normal) vs the direct transcription with Owen-T:
    |difference| <= 1e-10 (measured 5e-11) on 144 cells, both rights."""
    grid = itertools.product((80.0, 100.0, 120.0), (0.25, 1.0, 3.0), (0.03, 0.08), (0.02, 0.06),
                             (0.15, 0.35), ("call", "put"))
    n = 0
    for S, T, r, q, sigma, right in grid:
        K = 100.0
        got = _px(S, K, T, r, sigma, q, right=right)
        assert_close(got, _oracle(S, K, T, r, q, sigma, right), atol=1e-10, rtol=1e-12,
                     label=f"{right} S={S} T={T} r={r} q={q} sigma={sigma}")
        n += 1
    assert n == 144


@pytest.mark.invariant
@pytest.mark.parametrize("S,K,T,r,b,sigma", [(100.0, 100.0, 1.0, 0.05, -0.03, 0.25),
                                             (85.0, 100.0, 2.0, 0.08, 0.01, 0.4)])
def test_two_step_value_with_equal_triggers_is_the_1993_value(S, K, T, r, b, sigma):
    """With I1 = I2 = I the two-step strategy is the flat strategy: the 2002 formula must reduce
    to Bjerksund-Stensland (1993) with trigger I (identity of the psi function with phi at T),
    for the library's log-space evaluation and for the oracle."""
    beta, _, I2, t1 = orc.triggers(K, T, r, b, sigma)
    v_lib = apx._bjs2002_value(S, K, T, r, b, sigma, I2, I2, beta)
    v_93 = apx._bjs_flat_value(S, K, T, r, b, sigma, I2, beta)
    v_orc = orc.call_with_triggers(S, K, T, r, b, sigma, beta, I2, I2, t1)
    assert_close(v_lib, v_93, rtol=1e-12, atol=1e-12, label="library 2002(I, I) vs 1993(I)")
    assert_close(v_orc, v_93, rtol=1e-10, atol=1e-10, label="oracle 2002(I, I) vs 1993(I)")


@pytest.mark.invariant
def test_put_call_transformation_and_boundary_mapping():
    """P(S, K, T, r, q) = C(K, S, T, q, r) (generalized: P(S, K, T, r, b) = C(K, S, T, r - b,
    -b)); each call trigger I maps to the put boundary K S / I in spot units."""
    S, T, sigma = 100.0, 1.5, 0.3
    for K, r, q in ((90.0, 0.05, 0.01), (110.0, 0.02, 0.07), (100.0, 0.0, 0.03)):
        put = apx.price(S, K, T, r, sigma, q, "put", "bjs2002")
        call = apx.price(K, S, T, q, sigma, r, "call", "bjs2002")
        assert_close(put.price, call.price, rtol=1e-13, atol=1e-13, label="put-call symmetry")
        for key in ("exercise_boundary", "exercise_boundary_late"):
            assert_close(put.diagnostics[key], K * S / call.diagnostics[key], rtol=1e-13,
                         label=key)


# ---------------------------------------------------------------------------
# bounds: European / intrinsic <= BjS-1993 (~) <= BjS-2002 <= lattice
# ---------------------------------------------------------------------------

_LATTICE_GRID = list(itertools.product((0.25, 1.0, 3.0), ((0.03, 0.02), (0.08, 0.06)),
                                       (0.25,), ("call", "put")))


@pytest.mark.crossval
@pytest.mark.parametrize("T,rq,sigma,right", _LATTICE_GRID)
def test_ordering_between_bjs1993_bjs2002_and_lattice(T, rq, sigma, right):
    """BjS-2002 values a feasible exercise strategy, so it is <= the American value (LR-1001,
    accurate to ~1e-4 here; measured max excess 6e-7). It is >= the European and intrinsic
    values, and here >= BjS-1993 (the 2002 paper's improvement; not a theorem, see
    test_bjs2002_is_not_uniformly_above_bjs1993)."""
    r, q = rq
    S, K = 100.0, np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    v2 = _px(S, K, T, r, sigma, q, right=right)
    v1 = _px(S, K, T, r, sigma, q, right=right, method="bjs")
    lat = _lattice(S, K, T, r, sigma, q, right)
    intr = np.maximum(S - K, 0.0) if right == "call" else np.maximum(K - S, 0.0)
    eu = _bsm_ref(S, K, T, r, q, sigma, right)
    assert np.all(v2 <= lat + 1e-4), f"above lattice: {v2 - lat}"
    assert np.all(v2 >= np.maximum(eu, intr) - 1e-12)
    assert np.all(v2 >= v1 - 1e-10), f"below 1993: {v2 - v1}"


@pytest.mark.crossval
def test_bjs2002_is_not_uniformly_above_bjs1993():
    """Documented limitation: the two strategies differ, and at high volatility the 1993 flat
    trigger I(T) can beat the two-step one (S=100, K=100, T=1, r=3%, q=2%, sigma=80% put:
    29.8971 (1993) vs 29.8803 (2002), LR-2001 30.0635). Both stay below the lattice, and the
    oracle reproduces the 2002 value, so this is the formula, not the evaluation."""
    S, K, T, r, q, sigma = 100.0, 100.0, 1.0, 0.03, 0.02, 0.8
    v2 = float(_px(S, K, T, r, sigma, q, right="put"))
    v1 = float(_px(S, K, T, r, sigma, q, right="put", method="bjs"))
    assert_close(v2, _oracle(S, K, T, r, q, sigma, "put"), atol=1e-10)
    assert v2 < v1 < float(_lattice(S, K, T, r, sigma, q, "put"))
    assert (v1 - v2) / v1 < 2e-3


@pytest.mark.crossval
def test_mean_error_vs_lattice_is_below_bjs1993_fast():
    """Fast version of the CRR-4000 comparison: mean |error| vs LR-1001 over 40 cells is smaller
    for BjS-2002 than for BjS-1993 (measured on the larger slow grid: 0.0223 vs 0.0338)."""
    e1, e2 = [], []
    K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    for T, (r, q), right in itertools.product((0.5, 2.0), ((0.06, 0.02), (0.03, 0.07)),
                                               ("call", "put")):
        lat = _lattice(100.0, K, T, r, 0.3, q, right)
        e1.append(np.abs(_px(100.0, K, T, r, 0.3, q, right=right, method="bjs") - lat))
        e2.append(np.abs(_px(100.0, K, T, r, 0.3, q, right=right) - lat))
    m1, m2 = float(np.mean(e1)), float(np.mean(e2))
    assert m2 < 0.8 * m1, (m1, m2)


@pytest.mark.slow
@pytest.mark.crossval
def test_mean_error_vs_crr4000_is_below_bjs1993():
    """CRR-4000 American reference over S=100, K in 80..120, T in {0.25, 1, 3}, r in {3%, 8%},
    q in {2%, 6%}, sigma in {20%, 35%}, both rights (240 cells): BjS-2002 <= lattice everywhere
    (+2e-3 for CRR's odd/even oscillation) and its mean |error| is below BjS-1993's."""
    K = np.array([80.0, 90.0, 100.0, 110.0, 120.0])
    e1, e2 = [], []
    for T, r, q, sigma, right in itertools.product((0.25, 1.0, 3.0), (0.03, 0.08), (0.02, 0.06),
                                                   (0.2, 0.35), ("call", "put")):
        crr = _lattice(100.0, K, T, r, sigma, q, right, steps=4000, method="crr")
        v1 = _px(100.0, K, T, r, sigma, q, right=right, method="bjs")
        v2 = _px(100.0, K, T, r, sigma, q, right=right)
        assert np.all(v2 <= crr + 2e-3), (T, r, q, sigma, right, v2 - crr)
        e1.append(np.abs(v1 - crr))
        e2.append(np.abs(v2 - crr))
    m1, m2 = float(np.mean(e1)), float(np.mean(e2))
    assert m2 < 0.8 * m1, (m1, m2)


@pytest.mark.crossval
def test_non_monotone_trigger_uses_flat_t1_and_stays_a_lower_bound():
    """For b < 0 and long T, b tau + 2 sigma sqrt(tau) decreases on [t1, T], so Haug's I(t1)
    exceeds I(T) and the two-step formula's premise I1 <= I2 fails. The library then uses the
    flat trigger I1 on [0, T] (solver 'flat_t1'): still a feasible strategy, i.e. <= lattice,
    and here much closer to it than BjS-1993 in its collapse zone."""
    S, K, T, r, q, sigma = 100.0, 100.0, 4.5, 0.03, 0.12, 0.1
    res = apx.price(S, K, T, r, sigma, q, "call", "bjs2002")
    beta, I1, I2, t1 = orc.triggers(K, T, r, r - q, sigma)
    assert I1 > I2 and res.diagnostics["boundary_solver"] == "flat_t1"
    assert_close(res.diagnostics["exercise_boundary"], I1, rtol=1e-12)
    assert_close(res.price, orc.call_with_triggers(S, K, T, r, r - q, sigma, beta, I1, I1, t1),
                 rtol=1e-9, label="flat I1 strategy")
    lat = float(_lattice(S, K, T, r, sigma, q, "call"))
    v93 = float(_px(S, K, T, r, sigma, q, right="call", method="bjs"))
    assert v93 < res.price <= lat + 1e-6
    assert (lat - res.price) / lat < 0.03


@pytest.mark.invariant
def test_stress_grid_finite_and_within_american_bounds():
    """3200 cells (S/K x T x r x q x sigma x right), sigma down to 0.1%: no exception, no NaN, no
    RuntimeWarning, max(European, intrinsic) <= value <= MS-28 upper bound."""
    S = 100.0
    KS = S / np.array([0.5, 0.8, 1.0, 1.2, 2.0])
    n = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for T, r, q, sigma, right in itertools.product(
                (0.01, 0.25, 1.0, 5.0), (-0.05, -0.01, 0.0, 0.03, 0.10), (0.0, 0.02, 0.12),
                (0.001, 0.03, 0.25, 0.8), ("call", "put")):
            v = _px(S, KS, T, r, sigma, q, right=right)
            tag = f"{right} T={T} r={r} q={q} sigma={sigma}"
            assert np.all(np.isfinite(v)), tag
            intr = np.maximum(S - KS, 0.0) if right == "call" else np.maximum(KS - S, 0.0)
            lo = np.maximum(intr, _bsm_ref(S, KS, T, r, q, sigma, right))
            assert np.all(v >= lo - 1e-9 * np.maximum(lo, 1.0)), tag
            assert np.all(v <= _upper_bound(S, KS, T, r, q, right) * (1.0 + 1e-12)), tag
            n += v.size
    assert n == 2400


# ---------------------------------------------------------------------------
# regimes, degenerate inputs and the input policy (as for 'baw' / 'bjs')
# ---------------------------------------------------------------------------

@pytest.mark.invariant
@pytest.mark.parametrize("right,r,q", [("call", 0.05, 0.0), ("call", -0.02, -0.03),
                                       ("put", -0.01, 0.02), ("put", -0.03, -0.02)])
def test_exact_european_gates(right, r, q):
    """ERRATA ME-08 / ME-26: call == European iff q <= min(r, 0); put iff r <= min(q, 0)."""
    K = np.array([80.0, 100.0, 125.0])
    res = apx.price(100.0, K, 1.0, r, 0.3, q, right, "bjs2002")
    assert_close(res.price, _bsm_ref(100.0, K, 1.0, r, q, 0.3, right), rtol=1e-12, atol=1e-12)
    assert list(res.diagnostics["boundary_solver"]) == ["gate_european"] * 3


@pytest.mark.parametrize("right,r,q", [("call", -0.05, -0.02), ("put", -0.02, -0.05)])
def test_band_regime_returns_nan_with_reason(right, r, q):
    res = apx.price(120.0, 100.0, 2.0, r, 0.2, q, right, "bjs2002")
    assert np.isnan(res.price) and res.diagnostics["status"] == "band_regime"
    assert any("band regime" in n for n in res.diagnostics["notes"])


@pytest.mark.invariant
@pytest.mark.parametrize("right,S,K,T,r,q", [("put", 90.0, 100.0, 1.0, 0.05, 0.0),
                                             ("call", 110.0, 100.0, 1.0, 0.01, 0.05),
                                             ("call", 100.0, 90.0, 30.0, 0.10, 0.05)])
def test_sigma_zero_is_the_deterministic_american_limit(right, S, K, T, r, q):
    t = np.linspace(0.0, T, 200_001)
    w = 1.0 if right == "call" else -1.0
    ref = max(0.0, float(np.max(w * (S * np.exp(-q * t) - K * np.exp(-r * t)))))
    assert_close(_px(S, K, T, r, 0.0, q, right=right), ref, atol=1e-6)


@pytest.mark.invariant
def test_spot_zero_and_expiry_zero_limits():
    K = np.array([90.0, 110.0])
    assert_close(_px(0.0, K, 1.0, 0.05, 0.2, 0.0, right="call"), 0.0, atol=1e-15)
    assert_close(_px(0.0, K, 1.0, 0.05, 0.2, 0.0, right="put"), K, atol=1e-12)
    assert_close(_px(100.0, K, 0.0, 0.05, 0.2, 0.0, right="call"), [10.0, 0.0], atol=1e-15)
    assert_close(_px(100.0, K, 0.0, 0.05, 0.2, 0.0, right="put"), [0.0, 10.0], atol=1e-15)


@pytest.mark.parametrize("kwargs,match", [
    (dict(right="straddle"), "right"), (dict(method="bjs2003"), "method"),
    (dict(S=-1.0), "S must"), (dict(K=0.0), "K must"), (dict(K=np.array([100.0, -5.0])), "K must"),
    (dict(T=-0.1), "T must"), (dict(sigma=-0.2), "sigma must"), (dict(r=np.inf), "r must"),
    (dict(S=np.array([100.0, 90.0])), "S must be a scalar")])
def test_invalid_inputs_raise(kwargs, match):
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0, right="put", method="bjs2002")
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        apx.price(**args)


@pytest.mark.parametrize("name", ["S", "T", "r", "sigma", "q"])
def test_nan_inputs_give_nan_price_and_greeks_without_warnings(name):
    args = dict(S=100.0, K=np.array([90.0, 100.0]), T=1.0, r=0.05, sigma=0.2, q=0.01,
                right="put", method="bjs2002")
    args[name] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = apx.price(**args, greeks=True)
    assert np.all(np.isnan(res.price))
    assert all(s == "nonfinite_input" for s in res.diagnostics["status"])
    for g in _GREEKS:
        assert np.all(np.isnan(getattr(res.greeks, g))), g


def test_nan_strike_is_isolated():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = apx.price(100.0, np.array([90.0, np.nan, 110.0]), 1.0, 0.05, 0.2, 0.01, "put",
                        "bjs2002", greeks=True)
    assert np.isnan(res.price[1]) and np.all(np.isfinite(res.price[[0, 2]]))
    assert list(res.diagnostics["status"]) == ["ok", "nonfinite_input", "ok"]
    for g in _GREEKS:
        v = getattr(res.greeks, g)
        assert np.isnan(v[1]) and np.all(np.isfinite(v[[0, 2]])), g


def test_labels_shapes_and_diagnostics():
    """measure 'Q' (GBM engines, conventions §measure labels), model_id 'bjs2002'; R1 shapes;
    the two triggers are reported (call: I1 <= I2; put in spot units: S**_late >= S**)."""
    res = apx.price(100.0, 100.0, 1.0, 0.05, 0.25, 0.03, "call", "bjs2002")
    assert res.measure == "Q" and res.model_id == "bjs2002"
    assert res.diagnostics["model"] == "approx_bjs2002"
    assert isinstance(res.price, float) and isinstance(res.diagnostics["exercise_boundary"], float)
    assert isinstance(res.diagnostics["exercise_boundary_late"], float)
    assert 100.0 < res.diagnostics["exercise_boundary_late"] < res.diagnostics["exercise_boundary"]
    put = apx.price(100.0, np.array([90.0, 110.0]), 1.0, 0.05, 0.25, 0.01, "put", "bjs2002")
    assert put.price.shape == (2,) and put.diagnostics["exercise_boundary_late"].shape == (2,)
    assert np.all(put.diagnostics["exercise_boundary"] < put.diagnostics["exercise_boundary_late"])
    assert np.all(put.diagnostics["exercise_boundary_late"] < [90.0, 110.0])
    # the existing methods do not gain the new key
    assert "exercise_boundary_late" not in apx.price(100.0, 100.0, 1.0, 0.05, 0.25, 0.03,
                                                     "call", "bjs").diagnostics


def test_exercise_region_returns_intrinsic():
    res = apx.price(60.0, 100.0, 1.0, 0.08, 0.2, 0.0, "put", "bjs2002")
    assert res.diagnostics["exercise_boundary"] > 60.0
    assert_close(res.price, 40.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Greeks (opt-in): same machinery as 'bjs'
# ---------------------------------------------------------------------------

@pytest.mark.invariant
def test_greeks_are_the_bsm_closed_form_under_the_gate():
    S, K, T, r, q, sigma = 100.0, 105.0, 1.0, 0.05, 0.0, 0.25
    g = apx.price(S, K, T, r, sigma, q, "call", "bjs2002", greeks=True).greeks
    s = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / s
    d2 = d1 - s
    ref = dict(delta=norm.cdf(d1), gamma=norm.pdf(d1) / (S * s),
               vega=S * norm.pdf(d1) * math.sqrt(T),
               theta=-S * norm.pdf(d1) * sigma / (2 * math.sqrt(T)) - r * K * math.exp(-r * T)
               * norm.cdf(d2), rho=K * T * math.exp(-r * T) * norm.cdf(d2))
    for name, v in ref.items():
        assert_close(getattr(g, name), v, rtol=1e-10, label=name)


@pytest.mark.crossval
@pytest.mark.parametrize("right,S,K,T,r,q,sigma", [("put", 100.0, 105.0, 1.0, 0.06, 0.02, 0.25),
                                                   ("call", 100.0, 95.0, 2.0, 0.04, 0.07, 0.3)])
def test_greeks_match_finite_differences_of_the_oracle(right, S, K, T, r, q, sigma):
    """Raw-calculus Greeks (delta, gamma; vega per 1.00 sigma; theta = -dV/dT per year; rho per
    1.00 r, q fixed) vs central differences of the independent oracle (step 1e-3 relative)."""
    g = apx.price(S, K, T, r, sigma, q, right, "bjs2002", greeks=True).greeks

    def f(S_=S, T_=T, r_=r, s_=sigma):
        return _oracle(S_, K, T_, r_, q, s_, right)

    hs, hv, ht, hr = 1e-3 * S, 1e-3, 1e-3 * T, 1e-4
    ref = dict(
        delta=(f(S_=S + hs) - f(S_=S - hs)) / (2 * hs),
        gamma=(f(S_=S + hs) - 2 * f() + f(S_=S - hs)) / hs**2,
        vega=(f(s_=sigma + hv) - f(s_=sigma - hv)) / (2 * hv),
        theta=-(f(T_=T + ht) - f(T_=T - ht)) / (2 * ht),
        rho=(f(r_=r + hr) - f(r_=r - hr)) / (2 * hr),
    )
    for name, v in ref.items():
        assert_close(getattr(g, name), v, rtol=2e-4, atol=1e-5, label=name)
