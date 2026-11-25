"""BS-73 warrant dilution (Phase 5 contract decision C5, §9.1, §9.3; ERRATA BS-01, BS-02, BS-13, BS-18,
BS-22).

W = lam BS(S + (m/n) W, K), lam = n/(n + m), sigma = volatility of total equity (stock + warrants); the
paper's doubling case m = n is W = BS((S + W)/2, K/2) = 1/2 BS(S + W, K) (never v1's 1/2 BS((S+W)/2, K/2),
BS-01); given the observed equity A = n S + m W the closed form is W = BS(A/(n + m), lam K) (BS-02, BS-13).
Goldens from ``dlab.tests._p5_oracle`` (Brent on [0, S]; own BSM), in-test scipy and a Monte Carlo on the
equity dynamics, never from the code under test.

Sources: ERRATA BS-01, BS-02, BS-13, BS-18, BS-22; SPEC_black_scholes_1973 v1 §3.5, §6.3, §9.5; v2 §3.8,
§6.4, §8 Phase 3; catalog BS.C11, BS.C16; Phase 5 interface contract §0.3 C5, §9.
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from types import MappingProxyType

import numpy as np
import pytest
from scipy.optimize import brentq

from dlab.greeks import bsm
from dlab.structural.warrants import (WarrantResult, warrant_price, warrant_price_doubling,
                                      warrant_price_from_equity)
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

MKT = dict(T=1.0, r=0.05, sigma=0.3)                 # the BS-01 / BS-13 market (S = K = 10)
GOLD = O.GOLDENS["BS-warrants"].values


def _w(S, K, a, T=1.0, r=0.05, sigma=0.3):
    """warrant_price with m/n = a (n_shares 1)."""
    return warrant_price(S, K, T, r, sigma, n_shares=1.0, n_warrants=a)


# --------------------------------------------------------------------------- goldens

@pytest.mark.replication
def test_bs13_general_rule_m_over_n_3():
    """Exact (ERRATA BS-13): m/n 3, S = K = 10, T 1, r 5%, sigma 30%: W 0.815553 (rtol 1e-10 vs the
    oracle); the warrant-holder-fraction misreading BS((nS + mW)/(n + m), K m/(n + m)) gives 0.001194."""
    res = _w(10.0, 10.0, 3.0)
    assert_close(res.price, O.warrant_brentq(10.0, 10.0, 1.0, 0.05, 0.3, 3.0), rtol=1e-10, label="oracle")
    assert_close(res.price, GOLD["bs13_m3"], rtol=1e-10, label="golden")
    assert_close(res.price, 0.815553, rtol=1e-6, label="printed")
    wrong = O.bs((10.0 + 3.0 * res.price) / 4.0, 10.0 * 0.75, 1.0, 0.05, 0.3)
    assert_close(wrong, 0.001194, rtol=1e-3, label="misreading")
    assert res.lam == 0.25 and res.model_id == "bs1973:warrant"
    # the same through scaled share counts (only m/n matters)
    assert_close(warrant_price(10.0, 10.0, 1.0, 0.05, 0.3, n_shares=2e6, n_warrants=6e6).price, res.price,
                 rtol=1e-13)


@pytest.mark.replication
def test_bs01_doubling_case_and_the_equity_route():
    """Exact (ERRATA BS-01): m = n, S = K = 10: W 1.0842899487 (literal v1 1/2 BS((S+W)/2, K/2) = 0.542145;
    1/2 BS(S + W, K/2) = 3.164838); the general function and the observed-equity route agree (rtol 1e-12)."""
    S = K = 10.0
    d = warrant_price_doubling(S, K, **MKT)
    assert_close(d.price, GOLD["doubling_S10"], rtol=1e-10, label="golden")
    assert_close(d.price, O.warrant_brentq(S, K, 1.0, 0.05, 0.3, 1.0), rtol=1e-10, label="oracle")
    assert_close(d.price, 1.0842899487, rtol=1e-10, label="printed")
    g = warrant_price(S, K, **MKT, n_shares=1.0, n_warrants=1.0)
    assert_close(g.price, d.price, rtol=1e-12, label="general vs doubling")
    e = warrant_price_from_equity(S + d.price, K, **MKT, n_shares=1.0, n_warrants=1.0)
    assert_close(e.price, d.price, rtol=1e-12, label="equity route")
    assert d.lam == 0.5 and d.model_id == "bs1973:warrant_doubling"
    assert e.model_id == "bs1973:warrant_equity"
    W = d.price
    assert_close(0.5 * O.bs((S + W) / 2, K / 2, 1.0, 0.05, 0.3), 0.542145, rtol=1e-6, label="v1 literal")
    assert_close(0.5 * O.bs(S + W, K / 2, 1.0, 0.05, 0.3), 3.164838, rtol=1e-6, label="other misreading")
    # the paper's verbal construction: an option on a share of equity at half the strike
    assert_close(O.bs((S + W) / 2, K / 2, 1.0, 0.05, 0.3), W, rtol=1e-12, label="paper construction")


@pytest.mark.replication
def test_catalog_bs_c11_doubling_case():
    """Exact (catalog BS.C11): S 15, K 20, T 2, r 5%, sigma 40%, m = n: 1.5715891897; observed equity per
    unit A/(n + m) 8.2857945948 gives the same value through the closed form."""
    d = warrant_price_doubling(15.0, 20.0, 2.0, 0.05, 0.4)
    assert_close(d.price, GOLD["catalog_S15"], rtol=1e-10, label="golden")
    assert_close(d.price, O.warrant_brentq(15.0, 20.0, 2.0, 0.05, 0.4, 1.0), rtol=1e-10, label="oracle")
    A = 15.0 + d.price
    assert_close(A / 2.0, 8.2857945948, rtol=1e-10, label="A/(n+m)")
    e = warrant_price_from_equity(A, 20.0, 2.0, 0.05, 0.4, n_shares=1.0, n_warrants=1.0)
    assert_close(e.price, 1.5715891897, rtol=1e-10, label="equity route")
    assert_close(e.price, O.warrant_from_equity(A, 20.0, 2.0, 0.05, 0.4, n_shares=1.0, n_warrants=1.0),
                 rtol=1e-12, label="oracle closed form")


@pytest.mark.replication
def test_monte_carlo_on_the_equity_dynamics():
    """Approximate (MC, ERRATA BS-01): the equity per unit X = (S + W)/2 is lognormal with the equity
    volatility; W solves the sample-average fixed point W = e^{-rT} mean[(X_T(W) - K/2)+] (2e5 paths).
    Its standard error is the payoff SE divided by 1 - dh/dW (delta method). One MC comparison, against
    the oracle golden (n_tests 1); the library value is tied to the same golden deterministically
    (review R5-08: the estimate was compared twice, with the library and with the printed 1.084290)."""
    S = K = 10.0
    T, r, s = 1.0, 0.05, 0.3
    res = warrant_price_doubling(S, K, T, r, s)
    rng = independent_seeds(1)[0]
    n = 200_000
    growth = np.exp((r - 0.5 * s * s) * T + s * math.sqrt(T) * rng.standard_normal(n))
    disc = math.exp(-r * T)

    def h(w):
        return disc * float(np.mean(np.maximum(0.5 * (S + w) * growth - 0.5 * K, 0.0)))

    W_mc = brentq(lambda w: w - h(w), 0.0, S, xtol=1e-14)
    pay = disc * np.maximum(0.5 * (S + W_mc) * growth - 0.5 * K, 0.0)
    dh = disc * float(np.mean(0.5 * growth * (0.5 * (S + W_mc) * growth > 0.5 * K)))
    se = float(pay.std(ddof=1)) / math.sqrt(n) / (1.0 - dh)
    assert_close(res.price, GOLD["doubling_S10"], rtol=1e-10, label="library vs oracle golden")
    assert_mc_within(W_mc, se, GOLD["doubling_S10"], n_tests=1, label="MC vs golden")


# --------------------------------------------------------------------------- dilution limits and shape

def test_zero_dilution_is_black_scholes_exactly():
    """m = 0: W(0) = BS(S, K) (rtol 1e-12 vs the oracle; bit-for-bit the dlab BSM call it wraps)."""
    S = np.array([5.0, 10.0, 20.0])
    res = warrant_price(S, 10.0, 1.0, 0.05, 0.3, n_shares=1.0, n_warrants=0.0)
    assert_close(res.price, O.bs(S, 10.0, 1.0, 0.05, 0.3), rtol=1e-12, label="oracle")
    assert_close(res.price, bsm.price(S, 10.0, 1.0, 0.05, 0.3).price, rtol=1e-15, label="wiring")
    assert res.lam == 1.0 and np.all(res.iterations == 0) and np.all(res.kappa == 0.0)
    assert_close(res.cond, 1.0, rtol=1e-15)
    assert_close(warrant_price_from_equity(20.0, 10.0, 1.0, 0.05, 0.3, n_shares=2.0, n_warrants=0.0).price,
                 O.bs(10.0, 10.0, 1.0, 0.05, 0.3), rtol=1e-12, label="equity route m = 0")


def test_small_dilution_first_order_expansion_bs22():
    """ERRATA BS-22: W(eps) - C = -eps C (1 - Delta) + O(eps^2) (S = K = 10; C 1.423125478599,
    Delta 0.624251727906, slope -0.534736939556); the remainder is <= eps^2 C for eps <= .01."""
    C = O.bs(10.0, 10.0, 1.0, 0.05, 0.3)
    D = O.bs_delta(10.0, 10.0, 1.0, 0.05, 0.3)
    assert_close([C, D, -C * (1 - D)], [1.423125478599, 0.624251727906, -0.534736939556], rtol=1e-11)
    rem = []
    for eps in (1e-2, 1e-3, 1e-4):
        W = _w(10.0, 10.0, eps).price
        r_ = abs(W - C + eps * C * (1.0 - D))
        assert r_ <= eps * eps * C, (eps, r_)
        rem.append(r_)
    assert_close(rem, [3.267e-5, 3.288e-7, 3.290e-9], rtol=2e-3, label="remainders")


def test_non_increasing_in_dilution_bs18():
    """ERRATA BS-18: ATM W at m/n 0 .. 1000 is non-increasing (W(m2) <= W(m1) + 1e-12 S), not strictly:
    1.423125, 1.372726, 1.216908, 1.084290, 0.918120, 0.693330, 0.561975, 0.487706, 0.487706."""
    ratios = (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 100.0, 1000.0)
    W = np.array([_w(10.0, 10.0, a).price for a in ratios])
    ref = np.array([O.warrant_brentq(10.0, 10.0, 1.0, 0.05, 0.3, a) for a in ratios])
    assert_close(W, ref, rtol=1e-10, label="oracle")
    assert_close(W, [1.423125, 1.372726, 1.216908, 1.084290, 0.918120, 0.693330, 0.561975, 0.487706,
                     0.487706], atol=6e-7, label="printed")
    assert np.all(np.diff(W) <= 1e-12 * 10.0)


@pytest.mark.replication
def test_deep_in_the_money_is_dilution_free():
    """Exact (ERRATA BS-18): S 20, K 10: 10.496522161 (m/n 0), 10.488404424 (.5), 10.487706386 (2),
    10.487705755 (5, 20) -> S - K e^{-rT} (rtol 1e-10)."""
    for a, printed in ((0.0, 10.496522161), (0.5, 10.488404424), (2.0, 10.487706386),
                       (5.0, 10.487705755), (20.0, 10.487705755)):
        W = _w(20.0, 10.0, a).price
        assert_close(W, O.warrant_brentq(20.0, 10.0, 1.0, 0.05, 0.3, a), rtol=1e-10, label=f"m/n {a}")
        assert_close(W, printed, rtol=1e-9, label=f"printed {a}")
    assert_close(_w(20.0, 10.0, 20.0).price, 20.0 - 10.0 * math.exp(-0.05), rtol=1e-10, label="limit")


def test_degenerate_limits():
    """S 12, K 10, r 5%, m/n 3: sigma 1e-9 -> 2.4877057550 (S - K e^{-rT}); T 1e-10 -> 2.0000000001;
    S 9, sigma -> 0 -> 0 (atol 1e-9); sigma = 0 and T = 0 exactly; S = 0 -> 0."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_close(_w(12.0, 10.0, 3.0, sigma=1e-9).price, 2.4877057550, atol=1e-9, label="sigma 1e-9")
        assert_close(_w(12.0, 10.0, 3.0, T=1e-10).price, 2.0000000001, atol=1e-9, label="T 1e-10")
        assert_close(_w(9.0, 10.0, 3.0, sigma=1e-9).price, 0.0, atol=1e-9, label="S 9")
        assert_close(_w(12.0, 10.0, 3.0, sigma=0.0).price, 12.0 - 10.0 * math.exp(-0.05), rtol=1e-14)
        assert _w(9.0, 10.0, 3.0, sigma=0.0).price == 0.0
        assert_close(_w(12.0, 10.0, 3.0, T=0.0).price, 2.0, rtol=1e-14, label="T 0")
        assert _w(8.0, 10.0, 3.0, T=0.0).price == 0.0
        z = _w(np.array([0.0, 0.0]), 10.0, 3.0, sigma=np.array([0.3, 0.0]))
        assert np.all(z.price == 0.0) and np.all(z.iterations == 0)
        assert warrant_price_doubling(0.0, 10.0, 1.0, 0.05, 0.3).price == 0.0
        assert warrant_price_from_equity(0.0, 10.0, 1.0, 0.05, 0.3, n_shares=1.0, n_warrants=1.0).price == 0.0


def test_solution_diagnostics_kappa_cond_residual():
    res = _w(10.0, 10.0, 3.0)
    W = res.price
    kappa = 0.75 * O.bs_delta(10.0 + 3.0 * W, 10.0, 1.0, 0.05, 0.3)
    assert_close(res.kappa, kappa, rtol=1e-12, label="kappa")
    assert_close(res.cond, 1.0 / (1.0 - kappa), rtol=1e-12, label="cond")
    assert res.residual <= 1e-12 * 10.0
    assert_close(res.residual, abs(W - 0.25 * O.bs(10.0 + 3.0 * W, 10.0, 1.0, 0.05, 0.3)), atol=1e-14)
    assert 1 <= res.iterations <= 13 and type(res.iterations) is int
    d = warrant_price_doubling(10.0, 10.0, 1.0, 0.05, 0.3)
    assert_close(d.kappa, 0.5 * O.bs_delta(10.0 + d.price, 10.0, 1.0, 0.05, 0.3), rtol=1e-12)
    e = warrant_price_from_equity(10.0 + d.price, 10.0, 1.0, 0.05, 0.3, n_shares=1.0, n_warrants=1.0)
    assert e.iterations == 0 and e.residual == 0.0
    assert_close(e.kappa, d.kappa, rtol=1e-12, label="equity-route kappa")


# --------------------------------------------------------------------------- R1, result type

def test_r1_shapes_and_read_only_arrays():
    one = _w(np.array([10.0]), 10.0, 1.0)
    assert isinstance(one.price, np.ndarray) and one.price.shape == (1,)
    S = np.array([[8.0], [10.0], [12.0]])
    s = np.array([0.2, 0.3, 0.5, 1.0])
    res = warrant_price(S, 10.0, 1.0, 0.05, s, n_shares=1.0, n_warrants=2.0)
    for f in ("price", "iterations", "residual", "kappa", "cond"):
        a = getattr(res, f)
        assert isinstance(a, np.ndarray) and a.shape == (3, 4) and not a.flags.writeable, f
    assert res.iterations.dtype.kind == "i"
    codes = res.diagnostics["codes"]
    assert codes.shape == (3, 4) and not codes.flags.writeable and np.all(codes == "ok")
    for i in range(3):
        for j in range(4):
            c = warrant_price(float(S[i, 0]), 10.0, 1.0, 0.05, float(s[j]), n_shares=1.0, n_warrants=2.0)
            assert_close(res.price[i, j], c.price, rtol=1e-14, label="cell")
            assert_close(c.price, O.warrant_brentq(float(S[i, 0]), 10.0, 1.0, 0.05, float(s[j]), 2.0),
                         rtol=1e-10, label="oracle cell")
    sc = _w(10.0, 10.0, 1.0)
    for f in ("price", "residual", "kappa", "cond"):
        assert type(getattr(sc, f)) is float, f
    assert type(sc.lam) is float and sc.diagnostics["codes"] == "ok"
    for fn in (lambda: warrant_price_doubling(np.array([10.0]), 10.0, 1.0, 0.05, 0.3),
               lambda: warrant_price_from_equity(np.array([20.0]), 10.0, 1.0, 0.05, 0.3, n_shares=1.0,
                                                 n_warrants=1.0)):
        assert fn().price.shape == (1,)


def test_result_type_labels_and_units():
    res = _w(10.0, 10.0, 1.0)
    assert isinstance(res, WarrantResult)
    p = WarrantResult.__dataclass_params__
    assert p.frozen and not p.eq
    assert res.measure == "Q"
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.price = 1.0
    assert isinstance(res.units, MappingProxyType) and isinstance(res.diagnostics, MappingProxyType)
    for f in ("price", "lam", "iterations", "residual", "kappa", "cond"):
        assert isinstance(res.units.get(f), str) and res.units[f], f
    assert "equity" in res.units["price"] or "equity" in res.diagnostics["sigma"]
    with pytest.raises(ValueError, match="measure"):
        WarrantResult(price=1.0, lam=1.0, iterations=0, residual=0.0, kappa=0.0, cond=1.0, measure="X",
                      model_id="bs1973:warrant", units={}, diagnostics={})


def test_docstrings_state_tags_sources_and_the_equity_volatility():
    import dlab.structural.warrants as mod
    text = mod.__doc__ or ""
    for needle in ("[X]", "[R-exact]", "Sources:", "BS-01", "BS-02", "BS-13", "BS-18", "BS-22",
                   "volatility of total equity", "not lognormal", "callable_warrant_perpetual"):
        assert needle in text, needle
    assert "[X]" in (warrant_price.__doc__ or "")
    assert "[R-exact]" in (warrant_price_doubling.__doc__ or "")
    assert "[R-exact]" in (warrant_price_from_equity.__doc__ or "")


# --------------------------------------------------------------------------- input policy

@pytest.mark.parametrize("arg,value,name", [
    ("S", -1.0, "S"), ("K", 0.0, "K"), ("K", -1.0, "K"), ("T", -1.0, "T"), ("sigma", -0.1, "sigma"),
])
def test_domain_violations_raise_naming_the_argument(arg, value, name):
    p = dict(S=10.0, K=10.0, T=1.0, r=0.05, sigma=0.3)
    p[arg] = value
    for fn in (lambda q: warrant_price(**q, n_shares=1.0, n_warrants=1.0),
               lambda q: warrant_price_doubling(**q)):
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            fn(p)


@pytest.mark.parametrize("arg", ["S", "K", "T", "r", "sigma"])
@pytest.mark.parametrize("bad", [math.inf, -math.inf, None, "x"])
def test_inf_none_and_non_numeric_raise(arg, bad):
    p = dict(S=10.0, K=10.0, T=1.0, r=0.05, sigma=0.3)
    p[arg] = bad
    with pytest.raises(ValueError, match=rf"\b{arg}\b"):
        warrant_price(**p, n_shares=1.0, n_warrants=1.0)


@pytest.mark.parametrize("kw,bad", [("n_shares", 0.0), ("n_shares", -1.0), ("n_shares", math.nan),
                                    ("n_shares", math.inf), ("n_shares", None), ("n_shares", [1.0, 2.0]),
                                    ("n_warrants", -1.0), ("n_warrants", math.nan),
                                    ("n_warrants", math.inf), ("n_warrants", "3")])
def test_share_counts_are_validated(kw, bad):
    counts = dict(n_shares=1.0, n_warrants=1.0)
    counts[kw] = bad
    with pytest.raises(ValueError, match=kw):
        warrant_price(10.0, 10.0, 1.0, 0.05, 0.3, **counts)
    with pytest.raises(ValueError, match=kw):
        warrant_price_from_equity(20.0, 10.0, 1.0, 0.05, 0.3, **counts)


def test_counts_are_keyword_only_and_required():
    with pytest.raises(TypeError):
        warrant_price(10.0, 10.0, 1.0, 0.05, 0.3, 1.0, 1.0)
    with pytest.raises(TypeError):
        warrant_price(10.0, 10.0, 1.0, 0.05, 0.3)


def test_equity_value_is_validated():
    for bad, pat in ((-1.0, r"\bA\b"), (math.inf, r"\bA\b"), (None, r"\bA\b")):
        with pytest.raises(ValueError, match=pat):
            warrant_price_from_equity(bad, 10.0, 1.0, 0.05, 0.3, n_shares=1.0, n_warrants=1.0)


def test_nan_propagates_per_cell_with_a_code():
    S = np.array([10.0, np.nan, 10.0])
    s = np.array([0.3, 0.3, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = warrant_price(S, 10.0, 1.0, 0.05, s, n_shares=1.0, n_warrants=1.0)
    assert np.isfinite(res.price[0]) and np.all(np.isnan(res.price[1:]))
    assert list(res.diagnostics["codes"]) == ["ok", "nan_input", "nan_input"]
    assert res.diagnostics["n_no_convergence"] == 0
    for f in ("residual", "kappa", "cond"):
        assert np.all(np.isnan(getattr(res, f)[1:])), f
