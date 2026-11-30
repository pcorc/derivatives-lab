"""``dlab.econometrics.regression.rolling_ols``: vectorized trailing-window OLS of y on x (Phase 6 contract
§0.5 point-in-time rules, §2.1, §2.4; gate G1a).

Equations (per window W_t = pairs (t − window, t], i.e. indices t − window + 1 … t, valid pairs only):
β_t = Σ(x − x̄)(y − ȳ)/Σ(x − x̄)², α_t = ȳ − β_t x̄ (``fit_intercept=False``: β_t = Σxy/Σx², α_t = 0),
se(β_t) = √(s²/Σ(x − x̄)²) with s² = SSR/(m − p), m valid pairs, p = 2 (1 without intercept). NaN before the
first full window, when fewer than ``min_obs`` valid pairs remain, or when x is constant in the window.

Checks: noiseless recovery (max error ≤ 1e-12); each window against the loop oracle
``_p6_oracle.econ.ols_loop`` (β, α, classical se) on the window's valid pairs; equality with
``statarb.hedge_ratios.rolling_ols`` (a wiring test: the legacy loop is the contract's cross-check
oracle, rtol 1e-12); the point-in-time pair (future perturbation after t₀ = 500 leaves β[:501] unchanged and
moves β[501]; appending 100 pairs leaves the first n outputs unchanged; atol 1e-15, rtol 0); NaN pairs
dropped per window and counted; constant x → NaN, counted.

Sources: Phase 6 contract §0.3 GS7 (consumer), §0.5 PIT (6), §2.1, §2.4, §13.4 (centred window moments, no
raw cumulative sums); IMPLEMENTATION_PLAN §1.5.
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from dlab.econometrics.regression import RollingOLS, rolling_ols
# Phase 8 G5a-start: statarb.rolling_ols now delegates to this function (EC7), so the wiring cross-check is the
# frozen legacy loop (7d54a27) of the Phase 8 oracle, otherwise it would be tautological
from dlab.tests._p8_oracle.statarb import legacy_rolling_ols as statarb_rolling_ols
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ


def _pair(n: int, seed: int = 11, noise: float = 0.3):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(n)) * 0.1 + rng.standard_normal(n)
    y = 0.4 - 0.8 * x + noise * rng.standard_normal(n)
    return y, x


def _same(a: np.ndarray, b: np.ndarray, label: str) -> None:
    """Identical NaN pattern and finite values equal to atol 1e-15 (the PIT invariance tolerance)."""
    assert np.array_equal(np.isnan(a), np.isnan(b)), label
    ok = ~np.isnan(a)
    assert_close(a[ok], b[ok], atol=1e-15, label=label)


def test_noiseless_recovery():
    rng = np.random.default_rng(5)
    x = rng.standard_normal(1000)
    y = 0.3 + 1.7 * x
    res = rolling_ols(y, x, window=60)
    ok = slice(59, None)
    assert np.isnan(res.beta[:59]).all() and np.isnan(res.alpha[:59]).all()
    assert np.isfinite(res.beta[ok]).all()
    assert np.max(np.abs(res.beta[ok] - 1.7)) <= 1e-12
    assert np.max(np.abs(res.alpha[ok] - 0.3)) <= 1e-12
    assert res.diagnostics["first_valid_index"] == 59


@pytest.mark.parametrize("t", [59, 60, 250, 999])
def test_each_window_matches_the_loop_oracle(t):
    y, x = _pair(1000)
    w = 60
    res = rolling_ols(y, x, window=w)
    sl = slice(t - w + 1, t + 1)
    o = econ.ols_loop(y[sl], np.column_stack([np.ones(w), x[sl]]))
    assert_close(res.alpha[t], o["params"][0], rtol=1e-11, atol=1e-13)
    assert_close(res.beta[t], o["params"][1], rtol=1e-11)
    assert_close(res.se_beta[t], o["bse"][1], rtol=1e-11)
    assert_close(res.n_obs[t], w, rtol=1e-15)
    nc = rolling_ols(y, x, window=w, fit_intercept=False)
    o0 = econ.ols_loop(y[sl], x[sl][:, None])
    assert_close(nc.beta[t], o0["params"][0], rtol=1e-11)
    assert_close(nc.se_beta[t], o0["bse"][0], rtol=1e-11)
    assert_close(nc.alpha[t], 0.0, atol=1e-300)


def test_wiring_equals_statarb_rolling_ols():
    """Wiring: the contract names ``statarb.rolling_ols`` (a Python loop over windows) as the cross-check
    oracle for clean data with an intercept; the per-window loop oracle check is above."""
    y, x = _pair(700, seed=2)
    for w in (8, 60, 250):
        res = rolling_ols(y, x, window=w)
        leg = statarb_rolling_ols(y, x, window=w)
        _same_nan = np.isnan(leg["beta"])
        assert np.array_equal(np.isnan(res.beta), _same_nan)
        assert_close(res.beta[~_same_nan], leg["beta"][~_same_nan], rtol=1e-12, label=f"beta w={w}")
        assert_close(res.alpha[~_same_nan], leg["alpha"][~_same_nan], rtol=1e-12, atol=1e-14,
                     label=f"alpha w={w}")


def test_future_perturbation_leaves_earlier_outputs_unchanged():
    y, x = _pair(1000, seed=7)
    t0 = 500
    base = rolling_ols(y, x, window=60)
    rng = np.random.default_rng(99)
    y2, x2 = y.copy(), x.copy()
    y2[t0 + 1:] = rng.standard_normal(y.size - t0 - 1) * 5.0
    x2[t0 + 1:] = rng.standard_normal(x.size - t0 - 1) * 5.0
    pert = rolling_ols(y2, x2, window=60)
    for f in ("alpha", "beta", "se_beta", "n_obs"):
        _same(getattr(pert, f)[:t0 + 1], getattr(base, f)[:t0 + 1], f)
    assert abs(pert.beta[t0 + 1] - base.beta[t0 + 1]) > 1e-6


def test_append_leaves_earlier_outputs_unchanged():
    y, x = _pair(1100, seed=8)
    n = 1000
    short = rolling_ols(y[:n], x[:n], window=60)
    longer = rolling_ols(y, x, window=60)
    for f in ("alpha", "beta", "se_beta", "n_obs"):
        _same(getattr(longer, f)[:n], getattr(short, f), f)


def test_nan_pairs_are_dropped_per_window_and_counted():
    y, x = _pair(300, seed=4)
    y[100] = np.nan
    x[130] = np.nan
    w = 40
    strict = rolling_ols(y, x, window=w)                       # min_obs = window: windows with a NaN -> NaN
    assert strict.diagnostics["n_nan_pairs"] == 2
    hit = [t for t in range(w - 1, 300) if (t - w + 1 <= 100 <= t) or (t - w + 1 <= 130 <= t)]
    assert np.isnan(strict.beta[hit]).all()
    assert strict.diagnostics["n_insufficient"] == len(hit)
    loose = rolling_ols(y, x, window=w, min_obs=w - 5)
    t = 135                                                     # window 96..135 holds both NaN pairs
    sl = np.arange(t - w + 1, t + 1)
    keep = sl[np.isfinite(y[sl]) & np.isfinite(x[sl])]
    o = econ.ols_loop(y[keep], np.column_stack([np.ones(keep.size), x[keep]]))
    assert_close(loose.beta[t], o["params"][1], rtol=1e-11)
    assert_close(loose.se_beta[t], o["bse"][1], rtol=1e-11)
    assert_close(loose.n_obs[t], w - 2, rtol=1e-15)
    assert loose.min_obs == w - 5


def test_constant_x_window_is_nan_and_counted():
    y, x = _pair(200, seed=6)
    x[50:120] = 0.1                       # 70 equal values: every 60-window inside is degenerate
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = rolling_ols(y, x, window=60)
    degenerate = [t for t in range(59, 200) if t - 59 >= 50 and t <= 119]
    assert np.isnan(res.beta[degenerate]).all() and np.isnan(res.se_beta[degenerate]).all()
    assert res.diagnostics["var_x_zero"] == len(degenerate)
    assert np.isfinite(res.beta[121])


def test_result_object_contract():
    y, x = _pair(200)
    res = rolling_ols(y, x, window=30)
    assert isinstance(res, RollingOLS)
    assert RollingOLS.__dataclass_params__.frozen and not RollingOLS.__dataclass_params__.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.window = 3
    for f in ("alpha", "beta", "se_beta", "n_obs"):
        a = getattr(res, f)
        assert a.shape == (200,) and not a.flags.writeable, f
        assert f in res.units
    assert res.window == 30 and res.min_obs == 30 and res.fit_intercept is True
    assert res.point_in_time is True and res.measure == "P"
    assert np.isnan(res.n_obs[:29]).all()
    with pytest.raises(TypeError):
        res.diagnostics["n_nan_pairs"] = 3
    assert rolling_ols(y, x, window=30, measure="Q").measure == "Q"


def test_series_inputs_inherit_the_label():
    from dlab.data import ReturnSeries

    y, x = _pair(120)
    d = np.datetime64("2026-01-01") + np.arange(120)
    res = rolling_ols(ReturnSeries(d, y * 0.01, measure="Q"), ReturnSeries(d, x * 0.01, measure="Q"),
                      window=20)
    assert res.measure == "Q"
    with pytest.raises(ValueError, match=r"\bx\b"):
        rolling_ols(ReturnSeries(d, y * 0.01, measure="Q"), ReturnSeries(d, x * 0.01), window=20)


@pytest.mark.parametrize("kw, name", [
    ({"window": 0}, "window"),
    ({"window": 2}, "window"),
    ({"window": 101}, "window"),
    ({"window": True}, "window"),
    ({"window": 10.0}, "window"),
    ({"window": 10, "min_obs": 11}, "min_obs"),
    ({"window": 10, "min_obs": 2}, "min_obs"),
    ({"window": 10, "fit_intercept": 1}, "fit_intercept"),
    ({"window": 10, "measure": "nope"}, "measure"),
])
def test_argument_refusals(kw, name):
    y, x = _pair(100)
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        rolling_ols(y, x, **kw)


def test_input_refusals_name_the_argument():
    y, x = _pair(100)
    with pytest.raises(ValueError, match=r"\bx\b"):
        rolling_ols(y, x[:-1], window=10)
    with pytest.raises(ValueError, match=r"\bx\b"):
        rolling_ols(y, np.where(x > 1.0, np.inf, x), window=10)
    with pytest.raises(ValueError, match=r"\by\b"):
        rolling_ols(np.where(y > 0.5, -np.inf, y), x, window=10)
    with pytest.raises(ValueError, match=r"\bx\b"):
        rolling_ols(y, np.column_stack([x, x]), window=10)
    with pytest.raises(ValueError, match=r"\by\b"):
        rolling_ols(y > 0, x, window=10)
    # no intercept: min_obs 2 is enough
    assert rolling_ols(y, x, window=10, min_obs=2, fit_intercept=False).min_obs == 2
