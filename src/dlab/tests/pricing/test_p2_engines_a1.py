"""Phase 2 (engines A1) tests: BAW / BjS approximations, binomial (CRR / LR) and finite differences.

Covers the Phase 2 owner decisions and lead defaults for these three engines (interface contract
§0, §1, §9):

- R1 return shapes: all-0-d numeric inputs -> Python float price and Greeks; any input with
  ndim >= 1 -> ndarray of the broadcast shape (a shape-(1,) input stays (1,)).
- R2 Dirac gamma: NaN plus a ``diagnostics["warnings"]`` entry at the cells where gamma is a Dirac
  mass (T = 0 at S = K with sigma > 0; American exercise kinks at T = 0 and at sigma = 0); smooth
  limit cells keep gamma 0.
- D-inf: +/-inf in any numeric input raises ValueError naming the argument; NaN still propagates.
  Lattice / grid sizes must be positive integers.
- D-measure: ``PricingResult.measure == "Q"`` and ``model_id`` per engine.
- FDM default grid sized in sigma sqrt(T) (Phase 1 carried limitation: 1 day, sigma = 10%, chain
  K = 50/100/200, ATM 6.3% low with no diagnostic), the resolution warning, the single-strike
  low-vol NaN band and the non-monotone negative put.

Golden values come from the closed-form generalized BSM written here (``_bsm``) and from the
deterministic-exercise structure of the sigma -> 0 American value, never from the code under test.
"""
from __future__ import annotations

import math
import re
import time
import warnings

import numpy as np
import pytest
from scipy.stats import norm

from dlab.models import approximations as apx
from dlab.models import binomial
from dlab.models import finite_difference as fdm
from dlab.tests._helpers import assert_close

_GF = ("delta", "gamma", "vega", "theta", "rho")


def _bsm(S, K, T, r, sigma, q, right):
    """Closed-form generalized BSM price (independent of dlab)."""
    S, K = np.asarray(S, dtype=float), np.asarray(K, dtype=float)
    v = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / v
    d2 = d1 - v
    c = S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    if right == "call":
        return c
    return c - S * math.exp(-q * T) + K * math.exp(-r * T)


# engine adapters: (S, K, T, r, sigma, q, right, **kw) -> PricingResult
def _baw(S, K, T, r, sigma, q=0.0, right="call", style="american", **kw):
    return apx.price(S, K, T, r, sigma, q, right, method="baw", **kw)


def _bjs(S, K, T, r, sigma, q=0.0, right="call", style="american", **kw):
    return apx.price(S, K, T, r, sigma, q, right, method="bjs", **kw)


def _crr(S, K, T, r, sigma, q=0.0, right="call", style="european", **kw):
    return binomial.price(S, K, T, r, sigma, q, right, style=style, steps=51, method="crr", **kw)


def _lr(S, K, T, r, sigma, q=0.0, right="call", style="european", **kw):
    return binomial.price(S, K, T, r, sigma, q, right, style=style, steps=51, method="lr", **kw)


def _fdm(S, K, T, r, sigma, q=0.0, right="call", style="european", **kw):
    return fdm.price(S, K, T, r, sigma, q, right, style=style, n_space=201, n_time=50, **kw)


_ENGINES = {"baw": _baw, "bjs": _bjs, "crr": _crr, "lr": _lr, "fdm": _fdm}
_LATTICES = {"crr": _crr, "lr": _lr, "fdm": _fdm}   # broadcast over every input


# ---------------------------------------------------------------------------
# R1 return shapes
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("eng", sorted(_ENGINES))
@pytest.mark.parametrize("S,K", [
    (100.0, 100.0),
    (np.float64(100.0), np.float64(100.0)),
    (100.0, np.array(100.0)),          # 0-d array
    (np.array(100.0), 100),            # 0-d array spot, int strike
])
def test_r1_all_scalar_inputs_give_python_floats(eng, S, K):
    res = _ENGINES[eng](S, K, 0.5, 0.05, 0.25, 0.01, "put", greeks=True)
    assert type(res.price) is float, type(res.price)
    for f in _GF:
        assert type(getattr(res.greeks, f)) is float, (f, type(getattr(res.greeks, f)))


@pytest.mark.parametrize("eng", sorted(_ENGINES))
def test_r1_one_element_strike_stays_shape_1(eng):
    """Phase 1 collapsed a one-element K to a float; R1 keeps the input's shape (1,)."""
    res = _ENGINES[eng](100.0, np.array([100.0]), 0.5, 0.05, 0.25, 0.01, "put", greeks=True)
    assert isinstance(res.price, np.ndarray) and res.price.shape == (1,)
    assert res.price.dtype == np.float64
    for f in _GF:
        v = getattr(res.greeks, f)
        assert isinstance(v, np.ndarray) and v.shape == (1,), (f, v)
    scalar = _ENGINES[eng](100.0, 100.0, 0.5, 0.05, 0.25, 0.01, "put", greeks=True)
    assert_close(res.price[0], scalar.price, rtol=1e-14, atol=1e-14, label="same value")


@pytest.mark.parametrize("eng", sorted(_ENGINES))
def test_r1_chain_has_the_strike_shape(eng):
    KS = np.array([[90.0, 100.0], [105.0, 110.0]])
    res = _ENGINES[eng](100.0, KS, 0.5, 0.05, 0.25, 0.01, "call", greeks=True)
    assert res.price.shape == (2, 2)
    for f in _GF:
        assert getattr(res.greeks, f).shape == (2, 2), f


@pytest.mark.parametrize("eng", sorted(_ENGINES))
@pytest.mark.parametrize("name", ["S", "T", "r", "sigma", "q"])
def test_r1_one_element_market_input_gives_shape_1(eng, name):
    """A shape-(1,) S / T / r / sigma / q with a scalar strike: the broadcast shape is (1,)."""
    a = dict(S=100.0, K=100.0, T=0.5, r=0.05, sigma=0.25, q=0.01)
    a[name] = np.array([a[name]])
    res = _ENGINES[eng](a["S"], a["K"], a["T"], a["r"], a["sigma"], a["q"], "put", greeks=True)
    assert isinstance(res.price, np.ndarray) and res.price.shape == (1,)
    assert all(getattr(res.greeks, f).shape == (1,) for f in _GF)


@pytest.mark.parametrize("eng", sorted(_LATTICES))
def test_r1_lattices_broadcast_all_inputs(eng):
    Ss = np.array([[95.0], [105.0]])
    KS = np.array([90.0, 100.0, 110.0])
    res = _LATTICES[eng](Ss, KS, 0.5, 0.05, 0.25, 0.0, "call")
    assert res.price.shape == (2, 3)
    one = _LATTICES[eng](np.array([[100.0]]), np.array([100.0]), 0.5, 0.05, 0.25, 0.0, "call")
    assert isinstance(one.price, np.ndarray) and one.price.shape == (1, 1)


@pytest.mark.parametrize("method", ["baw", "bjs"])
def test_r1_approximation_diagnostics_follow_the_price(method):
    """exercise_boundary / boundary_solver / status: Python scalars for all-scalar inputs, arrays
    of the result shape otherwise (Phase 1 collapsed a one-element K)."""
    s = apx.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", method=method)
    assert type(s.diagnostics["exercise_boundary"]) is float
    assert s.diagnostics["status"] == "ok" and isinstance(s.diagnostics["status"], str)
    assert isinstance(s.diagnostics["boundary_solver"], str)
    a = apx.price(100.0, np.array([100.0]), 1.0, 0.05, 0.2, 0.0, "put", method=method)
    for key in ("exercise_boundary", "boundary_solver", "status"):
        assert np.shape(a.diagnostics[key]) == (1,), key
    assert_close(a.diagnostics["exercise_boundary"][0], s.diagnostics["exercise_boundary"],
                 rtol=1e-14, label="boundary")


# ---------------------------------------------------------------------------
# D-measure
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("call,model_id", [
    (lambda: apx.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", method="baw"), "baw"),
    (lambda: apx.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", method="bjs"), "bjs"),
    (lambda: binomial.price(100.0, 100.0, 1.0, 0.05, 0.2, steps=51), "binomial:crr"),
    (lambda: binomial.price(100.0, 100.0, 1.0, 0.05, 0.2, steps=51, method="lr"),
     "binomial:lr"),
    (lambda: fdm.price(100.0, 100.0, 1.0, 0.05, 0.2), "finite_difference:crank_nicolson"),
    (lambda: fdm.price(100.0, 100.0, 1.0, 0.05, 0.2, scheme="implicit"),
     "finite_difference:implicit"),
    (lambda: fdm.price(100.0, 100.0, 1.0, 0.05, 0.2, scheme="explicit", n_space=41,
                       n_time=200), "finite_difference:explicit"),
])
def test_measure_and_model_id(call, model_id):
    res = call()
    assert res.measure == "Q"
    assert res.model_id == model_id
    if "measure" in res.diagnostics:
        assert res.diagnostics["measure"] == res.measure


@pytest.mark.parametrize("eng", sorted(_ENGINES))
def test_measure_on_degenerate_paths(eng):
    """The closed-limit paths (S = 0, T = 0, sigma = 0) carry the same labels."""
    for S, T, sigma in ((0.0, 1.0, 0.2), (100.0, 0.0, 0.2), (100.0, 1.0, 0.0)):
        res = _ENGINES[eng](S, 100.0, T, 0.05, sigma, 0.0, "put")
        assert res.measure == "Q" and res.model_id is not None, (S, T, sigma)


# ---------------------------------------------------------------------------
# D-inf and input policy
# ---------------------------------------------------------------------------

_LABEL = {"S": "spot S", "K": "strike K", "T": "time to expiry T", "sigma": "volatility sigma",
          "r": "rate r", "q": "dividend yield q"}


@pytest.mark.parametrize("eng", sorted(_ENGINES))
@pytest.mark.parametrize("name", ["S", "K", "T", "r", "sigma", "q"])
@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_inf_input_raises_naming_the_argument(eng, name, bad):
    a = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.01)
    a[name] = bad
    with pytest.raises(ValueError, match=f"{_LABEL[name]} must be finite or NaN"):
        _ENGINES[eng](a["S"], a["K"], a["T"], a["r"], a["sigma"], a["q"], "put")


@pytest.mark.parametrize("eng", sorted(_ENGINES))
@pytest.mark.parametrize("name", ["K", "S"])
def test_inf_inside_an_array_raises(eng, name):
    a = dict(S=100.0, K=np.array([90.0, 100.0]), T=1.0, r=0.05, sigma=0.2, q=0.0)
    if name == "S" and eng in ("baw", "bjs"):
        a["S"] = np.array([math.inf])
    else:
        a[name] = np.array([90.0, math.inf])
    with pytest.raises(ValueError, match=f"{_LABEL[name]} must be finite or NaN"):
        _ENGINES[eng](a["S"], a["K"], a["T"], a["r"], a["sigma"], a["q"], "put")


@pytest.mark.parametrize("eng", sorted(_ENGINES))
@pytest.mark.parametrize("name", ["S", "K", "T", "r", "sigma", "q"])
def test_none_input_raises_naming_the_argument(eng, name):
    """None is not a missing-value marker (pass NaN): Phase 1 turned r=None into NaN silently."""
    a = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.01)
    a[name] = None
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _ENGINES[eng](a["S"], a["K"], a["T"], a["r"], a["sigma"], a["q"], "put")


@pytest.mark.parametrize("eng", sorted(_ENGINES))
@pytest.mark.parametrize("name", ["S", "K", "T", "r", "sigma", "q"])
def test_nan_input_still_propagates_without_raising(eng, name):
    a = dict(S=100.0, K=np.array([95.0, 105.0]), T=1.0, r=0.05, sigma=0.2, q=0.01)
    a[name] = math.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _ENGINES[eng](a["S"], a["K"], a["T"], a["r"], a["sigma"], a["q"], "put",
                            greeks=True)
    assert np.all(np.isnan(res.price))
    assert all(np.all(np.isnan(getattr(res.greeks, f))) for f in _GF)


@pytest.mark.parametrize("kw,bad", [
    (k, b) for k in ("steps",) for b in (math.inf, math.nan, 0, -3, 2.5, True, "51", None)
])
def test_binomial_steps_must_be_a_positive_integer(kw, bad):
    with pytest.raises(ValueError, match="steps"):
        binomial.price(100.0, 100.0, 1.0, 0.05, 0.2, **{kw: bad})


@pytest.mark.parametrize("kw", ["n_space", "n_time"])
@pytest.mark.parametrize("bad", [math.inf, math.nan, 0, -3, 2.5, True, "201"])
def test_fdm_grid_sizes_must_be_positive_integers(kw, bad):
    with pytest.raises(ValueError, match=kw):
        fdm.price(100.0, 100.0, 1.0, 0.05, 0.2, **{kw: bad})


def test_numpy_integer_grid_sizes_are_accepted():
    a = binomial.price(100.0, 100.0, 1.0, 0.05, 0.2, steps=np.int64(51))
    b = binomial.price(100.0, 100.0, 1.0, 0.05, 0.2, steps=51)
    assert a.price == b.price
    c = fdm.price(100.0, 100.0, 1.0, 0.05, 0.2, n_space=np.int32(201), n_time=np.int64(50))
    d = fdm.price(100.0, 100.0, 1.0, 0.05, 0.2, n_space=201, n_time=50)
    assert c.price == d.price


# ---------------------------------------------------------------------------
# R2 Dirac gamma
# ---------------------------------------------------------------------------

def _warned_gamma(res):
    return any("gamma" in w and "NaN" in w for w in res.diagnostics.get("warnings", []))


@pytest.mark.parametrize("eng", sorted(_ENGINES))
@pytest.mark.parametrize("right", ["call", "put"])
def test_r2_t0_at_the_strike_gamma_is_nan_with_warning(eng, right):
    """T = 0, sigma > 0: gamma is a Dirac mass at S = K (NaN + warning), 0 off the strike."""
    style = "american" if eng in ("baw", "bjs") else "european"
    KS = np.array([90.0, 100.0, 110.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _ENGINES[eng](100.0, KS, 0.0, 0.05, 0.2, 0.01, right, style=style, greeks=True)
    g = res.greeks.gamma
    assert np.isnan(g[1]) and _warned_gamma(res), res.diagnostics
    assert_close(g[[0, 2]], 0.0, atol=1e-15, label="off-strike gamma")
    assert np.isnan(res.greeks.theta[1])          # theta diverges there too (unchanged)
    w = 1.0 if right == "call" else -1.0
    assert_close(res.greeks.delta[1], 0.5 * w, atol=1e-15, label="half-convention delta")


@pytest.mark.parametrize("eng", ["crr", "lr", "fdm"])
@pytest.mark.parametrize("right", ["call", "put"])
def test_r2_american_t0_at_the_strike_gamma_is_nan(eng, right):
    res = _ENGINES[eng](100.0, np.array([90.0, 100.0, 110.0]), 0.0, 0.05, 0.2, 0.01, right,
                        style="american", greeks=True)
    assert np.isnan(res.greeks.gamma[1]) and _warned_gamma(res), res.diagnostics
    assert_close(res.greeks.gamma[[0, 2]], 0.0, atol=1e-15, label="off-strike gamma")


@pytest.mark.parametrize("eng", sorted(_ENGINES))
@pytest.mark.parametrize("right,r,q,dirac", [
    ("call", 0.05, 0.01, False),   # w (r - q) > 0: waiting strictly better, smooth T -> 0+ limit
    ("call", 0.01, 0.05, True),    # w (r - q) < 0: exercise kink
    ("put", 0.01, 0.05, False),
    ("put", 0.05, 0.01, True),
    ("call", 0.03, 0.03, True),    # r = q: kink
])
def test_r2_t0_sigma0_american_kink_only_where_genuine(eng, right, r, q, dirac):
    """American T = 0, sigma = 0, S = K: V = max(European limit, intrinsic). Where waiting is
    strictly better the cell is smooth (delta w, gamma 0); otherwise the strike is an exercise
    kink: gamma NaN + warning and the half-convention delta w/2, in every engine (Phase 1: the
    lattices / FDM returned the European one-sided delta 0 and gamma 0 there)."""
    w = 1.0 if right == "call" else -1.0
    res = _ENGINES[eng](100.0, 100.0, 0.0, r, 0.0, q, right, style="american", greeks=True)
    if dirac:
        assert math.isnan(res.greeks.gamma) and _warned_gamma(res), res.diagnostics
        assert_close(res.greeks.delta, 0.5 * w, atol=1e-15, label="half-convention delta")
    else:
        assert res.greeks.gamma == 0.0
        assert not _warned_gamma(res), res.diagnostics
        assert_close(res.greeks.delta, w, atol=1e-15, label="T -> 0+ delta")


@pytest.mark.parametrize("eng", sorted(_ENGINES))
def test_r2_sigma0_american_exercise_kink_gamma_is_nan(eng):
    """sigma = 0 American put at S = K = 100, T = 0.5, r = 3%, q = 1%: V = max(0, K - S) near S = K
    (exercise now when S < K; worthless above) -- a kink, so gamma is a Dirac mass: NaN + warning
    in every engine (Phase 1: 0, BAW/BjS with a warning)."""
    res = _ENGINES[eng](100.0, 100.0, 0.5, 0.03, 0.0, 0.01, "put", style="american",
                        greeks=True)
    assert math.isnan(res.greeks.gamma) and _warned_gamma(res), res.diagnostics
    assert math.isfinite(res.greeks.delta) and math.isfinite(res.greeks.vega)
    assert_close(res.price, 0.0, atol=1e-12, label="price at the kink")


@pytest.mark.parametrize("eng", sorted(_ENGINES))
def test_r2_sigma0_american_smooth_cells_keep_finite_gamma(eng):
    """Away from exercise kinks the sigma = 0 American gamma is the envelope-theorem value: 0 when
    the optimal date is 0 or T, w q e^{-q t*}/(S (r - q)) at an interior stationary date."""
    # put, S = 90 < K: exercise now (t* = 0) -> gamma 0, no warning
    res = _ENGINES[eng](90.0, 100.0, 0.5, 0.03, 0.0, 0.01, "put", style="american", greeks=True)
    assert res.greeks.gamma == 0.0 and not _warned_gamma(res), res.diagnostics
    # interior optimum: put with q < r < 0, g(t) = K e^{-rt} - S e^{-qt} peaks at t_c = 10.0
    # (g(0) = 80, g(t_c) = 81.07, g(T) = 74.7); independent value of the envelope formula
    S, K, T, r, q = 30.0, 110.0, 30.0, -0.01, -0.03
    t_c = math.log(r * K / (q * S)) / (r - q)
    assert 0.0 < t_c < T

    def g(t):
        return K * math.exp(-r * t) - S * math.exp(-q * t)

    assert g(t_c) > max(g(0.0), g(T))
    res = _ENGINES[eng](S, K, T, r, 0.0, q, "put", style="american", greeks=True)
    ref = -q * math.exp(-q * t_c) / (S * (r - q))
    assert_close(res.greeks.gamma, ref, rtol=1e-9, label="interior-date gamma")
    assert not _warned_gamma(res), res.diagnostics


@pytest.mark.parametrize("eng", ["crr", "lr", "fdm"])
def test_r2_european_sigma0_forward_kink_gamma_is_nan(eng):
    """sigma = 0 European at the forward kink S e^{-qT} = K e^{-rT}: delegated to the BSM limits,
    gamma NaN + warning (R2), off the kink 0. r = q so the kink K = S is exact in floating point."""
    S, T, r, q = 100.0, 1.0, 0.03, 0.03
    res = _ENGINES[eng](S, np.array([90.0, 100.0, 120.0]), T, r, 0.0, q, "call", greeks=True)
    assert np.isnan(res.greeks.gamma[1]) and _warned_gamma(res), res.diagnostics
    assert_close(res.greeks.gamma[[0, 2]], 0.0, atol=1e-15, label="off-kink gamma")


# ---------------------------------------------------------------------------
# FDM default grid sizing (Phase 1 carried limitation)
# ---------------------------------------------------------------------------

def _resolution_warning(res):
    return [w for w in res.diagnostics.get("warnings", []) if "under-resolve" in w]


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("q", [0.0, 0.02])
def test_fdm_default_grid_resolves_short_dated_low_vol_chain(right, q):
    """1 day, sigma = 10%, chain K = 50/100/200: the far strikes set the domain and the Phase 1
    default grid (401 nodes) put dx = 0.68 sigma sqrt(T): the ATM option came out 6.3% low with
    no diagnostic. The default grid is now sized in sigma sqrt(T): ATM within 1e-3 relative."""
    S, T, r, sigma = 100.0, 1.0 / 365.0, 0.05, 0.10
    KS = np.array([50.0, 100.0, 200.0])
    t0 = time.perf_counter()
    res = fdm.price(S, KS, T, r, sigma, q, right)
    elapsed = time.perf_counter() - t0
    ref = _bsm(S, KS, T, r, sigma, q, right)
    assert_close(res.price[1], ref[1], rtol=1e-3, label="ATM 1-day")
    assert_close(res.price, ref, atol=1e-3 * ref[1], label="whole chain")
    assert not _resolution_warning(res), res.diagnostics
    assert elapsed < 2.0, elapsed


def test_fdm_old_default_grid_on_that_chain_now_warns():
    """The same chain on the Phase 1 grid (n_space = 401, passed explicitly) still under-resolves:
    it keeps its numbers but carries a resolution warning naming the n_space needed."""
    S, T, r, sigma = 100.0, 1.0 / 365.0, 0.05, 0.10
    KS = np.array([50.0, 100.0, 200.0])
    res = fdm.price(S, KS, T, r, sigma, 0.0, "call", n_space=401)
    ref = _bsm(S, KS, T, r, sigma, 0.0, "call")
    assert res.price[1] / ref[1] - 1.0 < -0.05            # the documented ~-6.3%
    msgs = _resolution_warning(res)
    assert msgs and "n_space" in msgs[0], res.diagnostics


@pytest.mark.crossval
@pytest.mark.parametrize("T", [1.0 / 365.0, 7.0 / 365.0, 30.0 / 365.0])
@pytest.mark.parametrize("sigma", [0.05, 0.10, 0.20])
def test_fdm_default_grid_short_dated_chains(T, sigma):
    """Near-the-money strikes of short-dated chains, by default, within 1e-3 of the ATM value."""
    S, r = 100.0, 0.05
    KS = np.array([50.0, 80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0, 200.0])
    res = fdm.price(S, KS, T, r, sigma, 0.0, "put")
    ref = _bsm(S, KS, T, r, sigma, 0.0, "put")
    atm = float(ref[4])
    assert_close(res.price, ref, atol=1e-3 * atm, label=f"T={T:.4g} sigma={sigma}")
    assert not _resolution_warning(res), res.diagnostics


def test_fdm_single_strike_default_grid_unchanged():
    """A single strike already had dx = sigma sqrt(T)/40: the auto grid keeps 401 nodes there and
    returns exactly the Phase 1 numbers."""
    for args in ((100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call"),
                 (100.0, 110.0, 0.25, 0.03, 0.3, 0.01, "put")):
        auto = fdm.price(*args, greeks=True)
        old = fdm.price(*args, n_space=401, greeks=True)
        assert auto.diagnostics["n_space"] == 401
        assert auto.price == old.price
        for f in _GF:
            assert getattr(auto.greeks, f) == getattr(old.greeks, f), f


@pytest.mark.crossval
@pytest.mark.parametrize("sigma", [3e-5, 1e-4, 4e-4])
@pytest.mark.parametrize("right", ["call", "put"])
def test_fdm_single_strike_low_vol_band_is_now_priced(sigma, right):
    """Phase 1: a single ATM strike was NaN (cell Peclet > 3 on 401 nodes) for sigma in
    (~1e-6, 4e-4] at T = 1, r = 5%. The auto grid adds nodes until Peclet <= 1 (up to the cap):
    these cells now match BSM within 1e-3 relative."""
    S, K, T, r = 100.0, 100.0, 1.0, 0.05
    res = fdm.price(S, K, T, r, sigma, 0.0, right)
    ref = float(_bsm(S, K, T, r, sigma, 0.0, right))
    assert math.isfinite(res.price), res.diagnostics
    assert_close(res.price, ref, rtol=1e-4, atol=1e-9 * S, label=f"sigma={sigma}")
    assert "monotonicity_warning" not in res.diagnostics
    assert not _resolution_warning(res), res.diagnostics


@pytest.mark.crossval
@pytest.mark.parametrize("sigma", [1e-2, 3e-3, 1e-3])
@pytest.mark.parametrize("right", ["call", "put"])
def test_fdm_low_vol_strike_at_the_forward(sigma, right):
    """K = forward with low sigma: the uniform grid must span ln S .. ln F (rT = 0.05) at a
    sigma sqrt(T)-scale resolution, with cell Peclet <= 1 and drift Courant |nu| dt/dx <= 1
    (n_time grows too: at sigma = 1e-3, 200 steps gave Courant 12.5 and +10% on the time value).
    The auto grid prices these within 1e-3 relative, without warnings."""
    S, T, r = 100.0, 1.0, 0.05
    K = S * math.exp(r * T)
    res = fdm.price(S, K, T, r, sigma, 0.0, right)
    ref = float(_bsm(S, K, T, r, sigma, 0.0, right))
    assert_close(res.price, ref, rtol=1e-3, label=f"sigma={sigma}")
    assert "warnings" not in res.diagnostics, res.diagnostics
    assert res.diagnostics["courant"] <= 1.0 + 1e-12 and res.diagnostics["peclet"] <= 1.0


@pytest.mark.parametrize("sigma", [4e-4, 1e-4, 3e-5])
def test_fdm_beyond_the_work_budget_is_nan_never_wrong(sigma):
    """K = forward with sigma <= 4e-4: Peclet <= 1 and Courant <= 1 together need more than the
    automatic grid's work budget (cost ~ sigma^-4). The strike must be NaN with an error naming
    the grid needed (Phase 1: NaN by the Peclet rule; a first Phase 2 draft that sized n_space
    alone returned +84% at sigma = 4e-4), never a plausible wrong number."""
    S, T, r = 100.0, 1.0, 0.05
    K = S * math.exp(r * T)
    res = fdm.price(S, K, T, r, sigma, 0.0, "call")
    ref = float(_bsm(S, K, T, r, sigma, 0.0, "call"))
    if math.isfinite(res.price):
        assert_close(res.price, ref, rtol=1e-2, label=f"sigma={sigma}")
        assert res.diagnostics.get("warnings"), res.diagnostics
    else:
        assert re.search(r"n_(space|time) >= \d+", res.diagnostics["error"]), res.diagnostics


def test_fdm_node_cap_under_resolution_is_flagged():
    """A 201-strike 1-day chain from 50 to 200: dx <= sigma sqrt(T)/20 would need ~5400 nodes, but
    the automatic grid keeps n_space x strikes <= 2e5 (~1000 nodes): the remaining
    under-resolution is reported (never silent), the prices stay within the reported bound."""
    S, T, r, sigma = 100.0, 1.0 / 365.0, 0.05, 0.10
    KS = np.linspace(50.0, 200.0, 201)
    res = fdm.price(S, KS, T, r, sigma, 0.0, "call")
    msgs = _resolution_warning(res)
    assert msgs and "cap" in msgs[0], res.diagnostics
    assert res.diagnostics["n_space"] < 1100
    ref = _bsm(S, KS, T, r, sigma, 0.0, "call")
    atm = float(_bsm(S, 100.0, T, r, sigma, 0.0, "call"))
    assert_close(res.price, ref, atol=2e-2 * atm, label="capped grid")


def test_fdm_residual_low_vol_band_is_nan_with_diagnostic():
    """Below the node cap the band shrinks to sigma sqrt(T) in (1e-6, ~10 |nu| sqrt(T)/(3 (N_max -
    1))]: T = 1, r = 5%: sigma = 5e-6 is still NaN with an error naming the n_space needed."""
    res = fdm.price(100.0, 100.0, 1.0, 0.05, 5e-6, 0.0, "call")
    assert math.isnan(res.price)
    assert "n_space" in res.diagnostics["error"], res.diagnostics


@pytest.mark.parametrize("case", ["bug_catalog_101", "drift_401"])
def test_fdm_default_grid_has_no_negative_put(case):
    """Phase 1 carried limitation: a negative European put inside the accuracy-gate tolerance
    passed with only a monotonicity warning (cell Peclet in (1, 3]):
    - the bug-catalog domain grid 101 x 50, S = K = 100, T = 1, r = 5%, sigma = 1%, chain
      80-125 (Peclet 2.53): the K = 100 put -1.2e-4 (BSM 8.4e-9);
    - 401 x 200 nodes, T = 5, r = 20%, q = 5%, sigma = 2%, chain around the forward (Peclet 1.9):
      the deep-OTM put -6.2e-5.
    The default grid is monotone (Peclet <= 1): no warning, no negative price, close to BSM. On the
    caller's coarse grid the numbers stand, flagged (documented limitation; tightening the gate
    would also NaN deep in-the-money strikes that are only discretization-low)."""
    if case == "bug_catalog_101":
        S, T, r, q, sigma = 100.0, 1.0, 0.05, 0.0, 0.01
        KS = np.array([80.0, 90.0, 100.0, 110.0, 125.0])
        grid = dict(n_space=101, n_time=50)
    else:
        S, T, r, q, sigma = 100.0, 5.0, 0.20, 0.05, 0.02
        w = sigma * math.sqrt(T)
        F = S * math.exp((r - q) * T)
        KS = np.array([F * math.exp(k * w) for k in (-3, -2, -1, 0, 1, 2, 3)] + [S])
        grid = dict(n_space=401, n_time=200)
    w = sigma * math.sqrt(T)
    ref = _bsm(S, KS, T, r, sigma, q, "put")
    res = fdm.price(S, KS, T, r, sigma, q, "put")
    assert "monotonicity_warning" not in res.diagnostics
    assert np.all(res.price >= -1e-12 * S), res.price
    assert_close(res.price, ref, atol=2e-3 * S * math.exp(-q * T) * w, label="auto grid")
    old = fdm.price(S, KS, T, r, sigma, q, "put", **grid)
    assert np.nanmin(old.price) < -5e-5                    # the documented Phase 1 numbers
    assert "monotonicity_warning" in old.diagnostics


@pytest.mark.parametrize("style", ["european", "american"])
def test_fdm_auto_grid_greeks_use_the_same_grid(style):
    """Greeks on the auto grid: vega/rho re-solve on the frozen auto grid (diagnostics report one
    n_space) and match BSM (European) on the short-dated chain."""
    S, T, r, sigma = 100.0, 7.0 / 365.0, 0.05, 0.10
    KS = np.array([50.0, 100.0, 200.0])
    res = fdm.price(S, KS, T, r, sigma, 0.0, "call", style=style, greeks=True)
    assert res.diagnostics["n_space"] > 401
    if style == "european":
        v = sigma * math.sqrt(T)
        d1 = (math.log(S / 100.0) + (r + 0.5 * sigma**2) * T) / v
        assert_close(res.greeks.delta[1], norm.cdf(d1), atol=2e-3, label="ATM delta")
        assert_close(res.greeks.vega[1], S * norm.pdf(d1) * math.sqrt(T), rtol=5e-3,
                     label="ATM vega")
