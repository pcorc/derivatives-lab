"""Proxy-averaging bias closed loop on simulated lognormal RFSV (Phase 6 contract §7.2 G22, G23 simulation; plan §4
Phase 6 "bias closed loop with steps_per_day > 1, documented RV-noise bias"; ERRATA RV-10; gate G6).

Reference RFSV (H .14, ν .3, m = X0 = −5, α 5e-4, T 3500 days) on a 24-step day; daily proxies are the end-of-day
point value (δ 0), the mean over the last 8 steps (an 8-hour window, δ 1/3) and the full-day mean (δ 1); Ĥ is the
offset-averaged scaling fit on Δ 1..30 of log RV. The bands are the contract's (20 seeds; RV-10 measured +0.0034 /
+0.0583 / +0.1063). The RV-noise variant multiplies the 8-hour proxy by χ²_78/78 (log RV = log IV + ε, Gaussian
returns), drawn in the test from an independent stream.

Sources: SPEC_ROUGH_VOLATILITY §3.2 (known estimator bias), §3.8, §8 Phase 2; catalog RV.C03, RV.C08; ERRATA RV-10;
Phase 6 contract RF9, §7.2 G22, G23.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.roughvol import bias, rfsv, scaling
from dlab.tests._helpers import independent_seeds

REF = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0, X0=-5.0, steps_per_day=24)
BANDS = {"point": (-0.006, 0.010), "last_8": (0.045, 0.072), "full": (0.090, 0.125)}


def _H_hat(values, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return scaling.fit_scaling(np.log(values), input_scale="log_rv", **kw)


def _biases(seed):
    p = rfsv.simulate_rfsv(3500, seed=seed, **REF)
    out = {}
    for name, kw in (("point", dict(kind="point")), ("last_8", dict(kind="last_k", k=8)), ("full", dict(kind="full"))):
        d = rfsv.daily_proxy(p, **kw)
        out[name] = _H_hat(d.values[0], proxy_window_days=d.delta).H - 0.14
    return out


def test_G22_full_day_bias_non_slow():
    """Non-slow G22: 2 seeds, the mean full-day proxy bias of Ĥ exceeds 0.05; the point proxy stays small."""
    res = [_biases(g) for g in independent_seeds(2, base=9100)]
    full = np.mean([r["full"] for r in res])
    point = np.mean([r["point"] for r in res])
    print(f"2-seed mean bias: point {point:+.4f}, full day {full:+.4f}")
    assert full > 0.05
    assert abs(point) < 0.03


@pytest.mark.slow
def test_G22_bias_closed_loop_20_seeds():
    """G22: 20 seeds; mean Ĥ bias on Δ 1..30: point in [−0.006, 0.010], 8-hour in [0.045, 0.072], full day in
    [0.090, 0.125] (contract; measured +0.0034 / +0.0583 / +0.1063). The Appendix C closed form attached as the bias
    context has the same sign and order for the averaged proxies."""
    res = [_biases(g) for g in independent_seeds(20, base=9200)]
    for name, (lo, hi) in BANDS.items():
        vals = np.array([r[name] for r in res])
        print(f"{name}: mean bias {vals.mean():+.4f} (sd {vals.std(ddof=1):.4f})")
        assert lo <= vals.mean() <= hi, (name, vals.mean())
    ctx = bias.bias_context(window=1.0, deltas=scaling.DEFAULT_DELTAS, H=0.14)
    assert ctx["H_bias"] > 0.05


@pytest.mark.slow
def test_G23_rv_noise_reduces_the_8_hour_bias():
    """G23 simulation [X]: an 8-hour proxy with χ²_78 RV noise (log RV = log IV + log(χ²_78/78)) has a 20-seed mean
    bias within 5 SE of +0.0363 and below the noise-free 8-hour bias (+0.0583): the noise pulls Ĥ down (the
    closed form of ``rv_noise_bias`` at M 78 gives Ĥ 0.129 on point values)."""
    noisy, clean = [], []
    gens = independent_seeds(40, base=9300)
    for g_sim, g_noise in zip(gens[:20], gens[20:]):
        p = rfsv.simulate_rfsv(3500, seed=g_sim, **REF)
        d = rfsv.daily_proxy(p, kind="last_k", k=8).values[0]
        chi = g_noise.chisquare(78, size=d.size) / 78.0
        clean.append(_H_hat(d).H - 0.14)
        noisy.append(_H_hat(d * chi).H - 0.14)
    noisy, clean = np.array(noisy), np.array(clean)
    se = noisy.std(ddof=1) / np.sqrt(noisy.size)
    print(f"8h + chi2_78: {noisy.mean():+.4f} (se {se:.4f}); noise-free {clean.mean():+.4f}")
    assert abs(noisy.mean() - 0.0363) <= 5.0 * se
    assert noisy.mean() < clean.mean()
    assert bias.rv_noise_bias(78, H=0.14, nu=0.3)["H_bias"] < 0.0
