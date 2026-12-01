"""Tests of the M03 gallery chart ``pnl_waterfalls`` (Taylor, step-wise and Shapley waterfalls of one move).

Goldens come from an independent Black-Scholes closed form written here (scipy.stats.norm), never from the code
under test: the full-revaluation P&L N·(V1 − V0), the step-wise chain in the order t, S, σ, r, q, the Shapley
values as the average over all factor orders (itertools.permutations) and the Level-B Taylor delta, gamma, vega
and theta terms from closed-form Greeks (theta per calendar year, vega per 1.00 σ).

Sources: SPEC_GREEK_PNL_ATTRIBUTION §3.6-§3.8; docs/milestones/M03_visualization-complete/PLAN.md; ERRATA GP-03.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
from scipy.stats import norm

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.pnl_waterfalls import GlPnlWaterfallsData, gl_pnl_waterfalls_data, plot_gl_pnl_waterfalls

FACT = ("t", "S", "sigma", "r", "q")
COMP = {"t": "time", "S": "spot", "sigma": "vol", "r": "rate", "q": "div"}


def _bs(S, K, T, r, sigma, q, right):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if right == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def _greeks(S, K, T, r, sigma, q, right):
    sq = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    pdf = norm.pdf(d1)
    eq, er = math.exp(-q * T), math.exp(-r * T)
    gamma = eq * pdf / (S * sigma * sq)
    vega = S * eq * pdf * sq
    if right == "call":
        delta = eq * norm.cdf(d1)
        theta = -S * eq * pdf * sigma / (2 * sq) - r * K * er * norm.cdf(d2) + q * S * eq * norm.cdf(d1)
    else:
        delta = -eq * norm.cdf(-d1)
        theta = -S * eq * pdf * sigma / (2 * sq) + r * K * er * norm.cdf(-d2) - q * S * eq * norm.cdf(-d1)
    return delta, gamma, vega, theta


def _rho(S, K, T, r, sigma, q, right):
    d2 = (math.log(S / K) + (r - q - 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    sgn = 1.0 if right == "call" else -1.0
    return sgn * K * T * math.exp(-r * T) * norm.cdf(sgn * d2)


def _states(d):
    return ({"t": d.T, "S": d.S, "sigma": d.sigma, "r": d.r, "q": d.q},
            {"t": d.T - d.dt, "S": d.S1, "sigma": d.sigma1, "r": d.r1, "q": d.q})


def _value(d, moved):
    s0, s1 = _states(d)
    st = {f: (s1[f] if f in moved else s0[f]) for f in FACT}
    return d.quantity * d.multiplier * _bs(st["S"], d.K, st["t"], st["r"], st["sigma"], st["q"], d.right)


def _bars(wf):
    return dict(zip(wf.components, wf.values.tolist()))


CASES = [{}, {"right": "put", "spot_move_pct": 3.0, "vol_move_pts": -2.0, "rate_move_bp": 25.0, "q": 0.015},
         {"quantity": -4.0, "days": 30.0, "K": 110.0, "rate_move_bp": -50.0}]


@pytest.mark.parametrize("kw", CASES)
def test_total_equals_independent_closed_form_revaluation(kw):
    d = gl_pnl_waterfalls_data(**kw)
    expected = _value(d, set(FACT)) - _value(d, set())
    scale = abs(_value(d, set())) + abs(_value(d, set(FACT)))
    assert_close(d.total, expected, atol=1e-9 * scale, label="total")
    for wf in d.waterfalls:
        assert_close(wf.total, expected, atol=1e-9 * scale, label=f"{wf.method} total")
        # every block: explain + residual = total (Taylor's residual is the explicit bar)
        assert_close(math.fsum(wf.values.tolist()) + wf.residual, wf.total, atol=1e-10 * scale)
        assert wf.bars[-2:] == ("residual", "total")
    assert_close(d.dt, d.days / 365.0, rtol=1e-12, label="dt")


@pytest.mark.parametrize("kw", CASES)
def test_stepwise_and_shapley_are_exact_and_match_independent_values(kw):
    d = gl_pnl_waterfalls_data(**kw)
    scale = abs(_value(d, set())) + abs(_value(d, set(FACT)))
    assert d.methods == ("taylor", "stepwise", "shapley")
    assert_close(d.residual[1:], 0.0, atol=1e-10 * scale, label="revaluation residuals")
    # step-wise chain in the library default order t, S, sigma, r, q
    step = _bars(d.waterfalls[1])
    moved: set = set()
    for f in FACT:
        before = _value(d, moved)
        moved = moved | {f}
        assert_close(step[COMP[f]], _value(d, moved) - before, atol=1e-9 * scale, label=f"stepwise {f}")
    # Shapley: average marginal contribution over all 5! orders
    shap = _bars(d.waterfalls[2])
    perms = list(itertools.permutations(FACT))
    for f in FACT:
        acc = []
        for order in perms:
            pre = set(order[:order.index(f)])
            acc.append(_value(d, pre | {f}) - _value(d, pre))
        assert_close(shap[COMP[f]], math.fsum(acc) / len(perms), atol=1e-9 * scale, label=f"shapley {f}")


def test_shapley_is_order_invariant():
    d = gl_pnl_waterfalls_data(rate_move_bp=40.0)
    scale = abs(d.total) + 1.0
    assert 0.0 <= d.shapley_order_gap <= 1e-9 * scale
    # step-wise is order dependent here (spot and vol interact), Shapley is not: the two differ
    step, shap = _bars(d.waterfalls[1]), _bars(d.waterfalls[2])
    assert abs(step["spot"] - shap["spot"]) > 1.0


@pytest.mark.parametrize("kw", CASES[:2])
def test_taylor_first_terms_equal_closed_form_greeks_times_moves(kw):
    d = gl_pnl_waterfalls_data(**kw)
    tay = _bars(d.waterfalls[0])
    delta, gamma, vega, theta = _greeks(d.S, d.K, d.T, d.r, d.sigma, d.q, d.right)
    N, dS, dsig = d.quantity * d.multiplier, d.S1 - d.S, d.sigma1 - d.sigma
    assert_close(tay["delta"], N * delta * dS, rtol=1e-8, atol=1e-9, label="delta")
    assert_close(tay["gamma"], 0.5 * N * gamma * dS * dS, rtol=1e-8, atol=1e-9, label="gamma")
    assert_close(tay["vega"], N * vega * dsig, rtol=1e-8, atol=1e-9, label="vega")
    assert_close(tay["theta"], N * theta * d.dt, rtol=1e-8, atol=1e-9, label="theta")
    rho = _rho(d.S, d.K, d.T, d.r, d.sigma, d.q, d.right)
    assert_close(tay["rho"], N * rho * (d.r1 - d.r), rtol=1e-8, atol=1e-9, label="rho (per 1.00 rate)")
    assert d.level == "B" and d.waterfalls[0].level == "B"
    # the Taylor residual is the truncation error, shown as its own bar, and is not zero for a 5% move
    assert abs(d.residual[0]) > 1e-6 * abs(d.total)
    assert_close(d.explained + d.residual, d.total, atol=1e-9 * abs(d.total))


def test_labels_units_and_determinism():
    a, b = gl_pnl_waterfalls_data(), gl_pnl_waterfalls_data()
    assert isinstance(a, GlPnlWaterfallsData)
    assert a.measure == "Q" and all(w.measures == ("Q",) for w in a.waterfalls)
    for name in ("total", "explained", "residual", "shapley_order_gap", "S1", "sigma1", "r1", "dt", "days"):
        assert a.units[name]
    assert_close(a.explained, b.explained, rtol=1e-14, atol=1e-12)
    assert_close(a.residual, b.residual, rtol=1e-14, atol=1e-12)
    assert a.caption == b.caption
    with pytest.raises(ValueError):
        a.explained[0] = 1.0  # read-only


@pytest.mark.parametrize("kw", [{"S": -1.0}, {"sigma": 0.0}, {"T": float("nan")}, {"quantity": 0.0},
                                {"days": 0.0}, {"days": 400.0}, {"right": "straddle"}, {"level": "C"},
                                {"spot_move_pct": -100.0}, {"vol_move_pts": -20.0}, {"K": True}])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_pnl_waterfalls_data(**kw)


def test_plot_renders_with_labelled_axes():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plot_gl_pnl_waterfalls(gl_pnl_waterfalls_data())
    try:
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == 3
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title(loc="left").strip()
            assert "currency" in ax.get_xlabel() and "currency" in ax.get_ylabel()
        # exact methods show their rounding-level residual, not a misleading "-0.00"
        assert "rounding" in axes[1].get_title(loc="left") and "rounding" in axes[2].get_title(loc="left")
        assert len({ax.get_ylim() for ax in axes}) == 1  # shared P&L axis
        assert fig._suptitle is not None and fig._suptitle.get_text()
        with pytest.raises(ValueError):
            plot_gl_pnl_waterfalls(object())
    finally:
        plt.close(fig)
