"""BL-G17 plot data: the Bachelier (1900) figure builders of ``dlab.viz.bachelier`` (contract §3.1, §3.2, FG1).

Pure numpy data (no matplotlib; runs on both venvs): frozen, labelled, read-only objects with a units entry for every
numeric field; Fig 11 mass = 1 - P_touch at 1e-10; Figs 7-10 spreads = the BL-G15 30-day row; every plotted number
against ``_p8_oracle.bachelier`` (or in-test scipy); the seeded Monte Carlo figures replay and agree with the
closed form within Bonferroni bands.

Sources: Phase 8 interface contract §0.1 R3, §0.5, FG1, §3.1, §3.2 BL-G15, BL-G17; SPEC_bachelier_1900 §4;
catalog BA.C18; ERRATA BA-10, BA-13, BA-26.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.special import ndtr

from dlab.core.result import validate_measure
from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z
from dlab.tests._p8_oracle import bachelier as O
from dlab.viz import bachelier as V

SQ2PI = math.sqrt(2.0 * math.pi)
S_DAY = 5.0 * SQ2PI                      # sigma_n per sqrt(day), k = 5
BUILDERS = ("fig1_2", "fig3", "fig4_6", "fig5", "fig7_10", "fig11", "density_fan", "prime_curve", "fp_density",
            "bs_comparison")


def _build(name, **kw):
    return getattr(V, f"ba_{name}_data")(**kw)


@pytest.mark.parametrize("name", BUILDERS + ("touch_rule", "hedging"))
def test_data_objects_are_frozen_labelled_and_unit_complete(name):
    kw = {"touch_rule": dict(n_paths=500, n_steps=10), "hedging": dict(n_paths=200, n_rebalances=(2, 4, 8))}
    d = _build(name, **kw.get(name, {}))
    assert type(d).__name__.startswith("Ba") and isinstance(d.caption, str) and "Sources" in d.caption
    names = {f.name for f in dataclasses.fields(d)}
    assert ("measure" in names) != ("measures" in names)
    if "measure" in names:
        validate_measure(d.measure)
    else:
        assert all(k in names for k in d.measures)
    for f in dataclasses.fields(d):
        v = getattr(d, f.name)
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f.name
            assert f.name in d.units, f.name
        elif isinstance(v, float):
            assert f.name in d.units, f.name
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.caption = "x"


def test_fig1_2_true_price_line_and_liquidation_steps():
    d = V.ba_fig1_2_data()
    assert_close(d.b, 0.264, rtol=1e-12)
    assert_close(np.diff(d.true_price), d.b, rtol=1e-12)
    steps = np.diff(d.forward_quote)
    jumps = steps[np.abs(steps) > 1e-12]
    assert_close(jumps, 30 * d.b, rtol=1e-12)
    assert jumps.size == d.liquidations.size
    assert_close(d.coupon_accrual, 300.0 * 30 / 365.0, rtol=1e-14)
    custom = V.ba_fig1_2_data(contango=30.0)
    assert custom.b < 0 and custom.measure == "P"


def test_fig3_and_fig4_6_payoffs_against_the_oracle_feet():
    d3 = V.ba_fig3_data()
    assert_close(d3.payoff, d3.x, rtol=1e-15, atol=1e-300)
    d = V.ba_fig4_6_data()
    for j, h in enumerate(d.h):
        m = O.solve_prime(float(h), S_DAY * math.sqrt(30.0))
        assert_close(d.m[j], m, atol=1e-9)
        assert_close(d.payoff[j], np.maximum(d.x - m, 0.0) - h, atol=1e-9)
    assert d.m[0] > 0 > d.m[1]                                               # Fig 4 (h 10) and Fig 6 (h 50)


def test_fig5_density_and_probabilities():
    d = V.ba_fig5_data()
    sT = S_DAY * math.sqrt(30.0)
    assert_close(d.density, O.density_forward(d.x, 0.0, 30.0, S_DAY), rtol=1e-13)
    q = O.prime_quote(25.0, sT)
    assert_close([d.m, d.spread, d.p_exercise, d.p_profit], [q["m"], q["spread"], q["p_exercise"], q["p_profit"]],
                 rtol=1e-10, atol=1e-10)


@pytest.mark.replication
def test_fig7_10_spreads_are_the_bl_g15_30_day_row():
    d = V.ba_fig7_10_data()
    o = O.recompute("BL-G15")["primes"]
    assert_close(d.spread, [o[(30, h)]["spread"] for h in (50, 25, 10)], rtol=1e-10)
    assert_close(d.spread, [12.674917, 29.912440, 57.266017], atol=1e-6)
    assert_close(d.a, 5.0 * math.sqrt(30.0), rtol=1e-15)
    feet = {h: o[(30, h)]["m"] for h in (50, 25, 10)}
    call = {h: np.maximum(d.x - feet[h], 0.0) - h for h in feet}
    expected = [d.x - call[25], d.x - 2 * call[25], call[50] - call[10], call[50] - 2 * call[10]]
    assert_close(d.payoff, np.array(expected), atol=1e-8)
    assert d.figures == ("Fig 7", "Fig 8", "Fig 9", "Fig 10")
    assert "calculated, not as printed" in d.caption


@pytest.mark.replication
def test_fig11_mass_is_one_minus_the_touch_probability():
    """BL-G17: quadrature mass of the plotted density = 1 - P_touch at 1e-10 (oracle closed form)."""
    for c in (None, 10.0, 60.0):
        d = V.ba_fig11_data(c=c)
        assert_close(d.mass, O.no_touch_mass(d.c, S_DAY, d.t_days), atol=1e-10)
        assert_close(d.no_touch_mass, 1.0 - d.touch_prob, atol=1e-15)
    d = V.ba_fig11_data()
    assert_close(d.c, 5.0 * math.sqrt(30.0), rtol=1e-15)
    assert_close(d.absorbed, O.absorbed_density(d.x, d.c, S_DAY, 30.0), rtol=1e-11, atol=1e-15)
    side = d.x < d.c
    assert_close(d.absorbed[side], (d.free - d.image)[side], rtol=1e-9, atol=1e-15)


def test_density_fan_grows_like_sqrt_t():
    d = V.ba_density_fan_data()
    assert_close(d.sigma_T / np.sqrt(d.t_days), S_DAY, rtol=1e-14)
    assert_close(d.a, 5.0 * np.sqrt(d.t_days), rtol=1e-14)
    for j, t in enumerate(d.t_days):
        assert_close(d.density[j], O.density_forward(d.x, 0.0, t, S_DAY), rtol=1e-13, atol=1e-300)


def test_prime_curve_derivatives_lie_on_the_closed_forms():
    d = V.ba_prime_curve_data()
    assert_close(d.h, O.h_of_m(d.m, d.sigma_T), rtol=1e-12, atol=1e-12)
    assert_close(d.p_exercise, ndtr(-d.m / d.sigma_T), rtol=1e-14)
    assert_close(d.fd_slope, d.p_exercise, atol=1e-7)
    assert_close(d.fd_curvature, d.density, rtol=1e-4, atol=1e-9)
    assert_close(d.law, O.prime_law_ratio(d.m, d.sigma_T), rtol=1e-11)


def test_fp_density_against_the_oracle():
    d = V.ba_fp_density_data()
    assert_close(d.density, O.fp_density(d.tau, d.c, S_DAY), rtol=1e-13, atol=1e-300)
    # the oracle's 2 (1 - Phi(u)) cancels in the short-time tail; compare there with 2 Phi(-u) (in-test scipy)
    pos = d.tau > 0
    assert_close(d.cdf[pos], 2.0 * ndtr(-d.c / (S_DAY * np.sqrt(d.tau[pos]))), rtol=1e-14, atol=1e-300)
    assert_close(d.cdf, O.fp_cdf(d.tau, d.c, S_DAY), rtol=1e-13, atol=1e-15)
    assert_close([d.mode, d.median], [O.fp_mode(d.c, S_DAY), O.fp_median(d.c, S_DAY)], rtol=1e-13)
    assert_close(d.relative_median, O.relative_median(d.c, S_DAY, d.horizon), rtol=1e-9)
    assert_close(d.touch_prob, O.touch_prob(d.c, S_DAY, d.horizon), rtol=1e-13)


@pytest.mark.crossval
def test_touch_rule_mc_agrees_with_the_closed_form_and_the_grid_monitor_is_biased_low():
    d = V.ba_touch_rule_data(n_paths=20000, n_steps=50, seed=20261130)
    assert_close(d.closed, O.touch_prob(d.c, 1.0, 1.0), rtol=1e-13)
    assert_close(d.closed, d.terminal_tail_x2, rtol=1e-14)
    assert_mc_within(d.mc_bridge, d.se_bridge, d.closed, n_tests=d.c.size)
    z = (d.mc_grid - d.closed) / d.se_grid
    assert np.all(z < -bonferroni_z(d.c.size, 0.01))
    again = V.ba_touch_rule_data(n_paths=20000, n_steps=50, seed=20261130)
    assert_close(again.mc_bridge, d.mc_bridge, rtol=1e-15, atol=1e-300)
    assert d.diagnostics["seed"] == 20261130


def test_touch_rule_seed_handling():
    drawn = V.ba_touch_rule_data(n_paths=200, n_steps=5, seed=None)
    assert drawn.diagnostics["seed_drawn"] is True
    replay = V.ba_touch_rule_data(n_paths=200, n_steps=5, seed=drawn.diagnostics["seed"])
    assert_close(replay.mc_bridge, drawn.mc_bridge, rtol=1e-15, atol=1e-300)
    assert V.ba_touch_rule_data(n_paths=200, n_steps=5).diagnostics["seed"] == 0


def test_bs_comparison_surfaces_against_the_oracle():
    mny = np.array([0.8, 0.9, 1.0, 1.1, 1.25])
    vst = np.array([0.05, 0.2, 0.5])
    d = V.ba_bs_comparison_data(moneyness=mny, vol_sqrt_T=vst, F=100.0, T=2.0)
    sig = vst / math.sqrt(2.0)
    sn = O.normal_from_lognormal_exact(sig, 100.0, 2.0)
    ratio = O.price_erfcx(100.0, 100.0 * mny[None, :], 2.0, sn[:, None]) / O.black76(100.0, 100.0 * mny[None, :], 2.0,
                                                                                        sig[:, None])
    assert_close(d.price_ratio, ratio, rtol=1e-10)
    assert_close(d.price_ratio[:, 2], 1.0, rtol=1e-12)                       # K = F: the exact ATM translation
    assert_close(d.vol_error[:, 2], 0.0, atol=1e-9)
    assert dict(d.measures) == {"price_ratio": ("Q-model:bachelier", "Q"), "vol_error": ("Q-model:bachelier", "Q")}


def test_hedging_data_wires_the_illustration():
    from dlab.bachelier.replication import hedging_illustration

    kw = dict(n_rebalances=(4, 16, 64), n_paths=2000, seed=5)
    d = V.ba_hedging_data(**kw)
    out = hedging_illustration(sigma_n=20.0, T=0.5, K=100.0, F0=100.0, mu=0.0, financing_rate=0.0, **kw)
    assert_close(d.sd_pnl, out["sd_pnl"], rtol=1e-15)
    assert_close(d.pnl_fine, out["pnl"][-1], rtol=1e-15, atol=1e-300)
    assert -0.6 < d.slope < -0.4
    assert d.measure == "P" and d.diagnostics["pricing_measure"] == "Q-model:bachelier"
    assert d.diagnostics["costs_booked"] is False


@pytest.mark.parametrize("call", [
    lambda: V.ba_fig4_6_data(t_days=0.0), lambda: V.ba_fig5_data(h=-1.0), lambda: V.ba_fig11_data(c=-1.0),
    lambda: V.ba_density_fan_data(t_days=(1.0, -2.0)), lambda: V.ba_fig3_data(x=[np.nan, 1.0]),
    lambda: V.ba_touch_rule_data(n_paths=1), lambda: V.ba_touch_rule_data(seed=-3),
    lambda: V.ba_bs_comparison_data(moneyness=[0.0, 1.0]), lambda: V.ba_fig1_2_data(n_periods=0),
    lambda: V.ba_fig7_10_data(t_days=True),
])
def test_invalid_figure_settings_raise(call):
    with pytest.raises(ValueError):
        call()
