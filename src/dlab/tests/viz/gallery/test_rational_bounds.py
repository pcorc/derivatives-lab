"""Tests of the M03 gallery chart ``rational_bounds`` (dlab.viz._gallery.rational_bounds).

Goldens written here: the Merton (1973) bounds with carry (A = S e^{-qT}, B = K e^{-rT}; ERRATA ME-15) and an
independent Black-Scholes closed form (math.erf), not the library pricer.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.rational_bounds import GlRationalBoundsData, gl_rational_bounds_data, plot_gl_rational_bounds


def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs(S, K, T, r, sig, q, right):
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if right == "call":
        return S * math.exp(-q * T) * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return K * math.exp(-r * T) * _ncdf(-d2) - S * math.exp(-q * T) * _ncdf(-d1)


def _bounds(S, K, T, r, q):
    A, B = S * math.exp(-q * T), np.asarray(K) * math.exp(-r * T)
    return np.maximum(A - B, 0.0), np.full(len(B), A), np.maximum(B - A, 0.0), B


def test_bounds_and_prices_match_independent_closed_forms():
    d = gl_rational_bounds_data(violation_size=0.0)
    assert isinstance(d, GlRationalBoundsData)
    K = np.linspace(70.0, 130.0, 13)
    assert_close(d.strikes, K, atol=1e-12)
    cl, cu, pl, pu = _bounds(100.0, K, 0.5, 0.03, 0.01)
    assert_close(d.call_lower, cl, atol=1e-12)
    assert_close(d.call_upper, cu, atol=1e-12)
    assert_close(d.put_lower, pl, atol=1e-12)
    assert_close(d.put_upper, pu, atol=1e-12)
    assert_close(d.calls, np.array([_bs(100.0, k, 0.5, 0.03, 0.2, 0.01, "call") for k in K]), atol=1e-10)
    assert_close(d.puts, np.array([_bs(100.0, k, 0.5, 0.03, 0.2, 0.01, "put") for k in K]), atol=1e-10)
    assert d.measures["calls"] == ("Q-model:bs",) and d.measures["call_lower"] == ("Q-model-free",)
    assert all(d.units[k] for k in ("strikes", "calls", "puts", "call_lower", "violation_size"))


def test_clean_black_scholes_chain_passes_every_check():
    d = gl_rational_bounds_data(violation_size=0.0)
    assert d.passed and d.n_findings == 0 and d.checks_failed == () and d.findings == ()
    assert not d.call_flagged.any() and not d.put_flagged.any()
    for cid in ("B3.call_lower", "B3.put_lower", "B7.call_upper", "B17.put_upper", "B16.parity",
                "B10.call_convex", "B10.put_convex"):
        assert cid in d.checks_passed
    assert d.diagnostics["legacy_violations"] == ()
    # independent check: the clean quotes lie inside the bounds
    assert np.all(d.calls >= d.call_lower) and np.all(d.calls <= d.call_upper)
    assert np.all(d.puts >= d.put_lower) and np.all(d.puts <= d.put_upper)


@pytest.mark.parametrize("right,idx", [("call", 2), ("call", 0), ("put", 10), ("put", 12)])
def test_injected_violation_flags_exactly_that_quote(right, idx):
    size = 0.4
    d = gl_rational_bounds_data(violation_size=size, violation_index=idx, violation_right=right)
    K = np.linspace(70.0, 130.0, 13)
    cl, _, pl, _ = _bounds(100.0, K, 0.5, 0.03, 0.01)
    V, lo = (d.calls, cl) if right == "call" else (d.puts, pl)
    assert_close(V[idx], lo[idx] - size, atol=1e-12)
    assert not d.passed
    lower_id = f"B3.{right}_lower"
    assert lower_id in d.checks_failed
    lower = [f for f in d.findings if f.startswith(lower_id)]
    assert len(lower) == 1
    assert f"K={K[idx]:g}:" in lower[0]
    assert_close(float(lower[0].split(": ")[1].split(" ")[0]), size, rtol=1e-3)
    # every finding names the corrupted strike among its legs
    for f in d.findings:
        legs = [float(x) for x in f.split(" at K=")[1].split(":")[0].split(", ")]
        assert any(abs(k - K[idx]) < 1e-9 for k in legs)
    # the quote below its bound is flagged; the other ladder's strike only through parity
    flag = d.call_flagged if right == "call" else d.put_flagged
    assert flag[idx]
    other = d.put_flagged if right == "call" else d.call_flagged
    assert np.flatnonzero(other).tolist() == [idx]
    assert "B16.parity" in d.checks_failed
    # independent: exactly one quote of the corrupted ladder lies outside its bounds
    assert np.flatnonzero(V < lo - 1e-12).tolist() == [idx]


@pytest.mark.parametrize("right,idx", [("call", 12), ("put", 0)])
def test_violation_where_lower_bound_is_zero_goes_negative_and_fails_nonneg(right, idx):
    d = gl_rational_bounds_data(violation_size=0.5, violation_index=idx, violation_right=right)
    K = np.linspace(70.0, 130.0, 13)
    cl, _, pl, _ = _bounds(100.0, K, 0.5, 0.03, 0.01)
    lo = cl if right == "call" else pl
    assert_close(lo[idx], 0.0, atol=1e-12)
    V = d.calls if right == "call" else d.puts
    assert_close(V[idx], -0.5, atol=1e-12)
    assert "B1.nonneg" in d.checks_failed and "B16.parity" in d.checks_failed
    flag, other = (d.call_flagged, d.put_flagged) if right == "call" else (d.put_flagged, d.call_flagged)
    assert flag[idx]
    assert np.flatnonzero(other).tolist() == [idx]  # through parity only


def test_deterministic_rebuild():
    a, b = gl_rational_bounds_data(), gl_rational_bounds_data()
    assert_close(a.calls, b.calls, atol=1e-15)
    assert a.findings == b.findings


@pytest.mark.parametrize("kw", [
    {"S": -1.0}, {"T": 0.0}, {"sigma": 0.0}, {"k_low": 130.0}, {"n_strikes": 2}, {"n_strikes": 5.0},
    {"violation_index": 13}, {"violation_index": -1}, {"violation_size": -0.1}, {"violation_right": "both"},
    {"r": float("nan")},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_rational_bounds_data(**kw)


def test_render_has_labelled_axes():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_rational_bounds(gl_rational_bounds_data())
    try:
        axes = fig.get_axes()
        assert len(axes) == 3
        for ax in axes:
            assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    finally:
        plt.close(fig)
