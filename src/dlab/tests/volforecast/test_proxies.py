"""Variance proxies of ``dlab.volforecast.evaluation`` (Phase 6 contract §6.1, §6.3 "proxies"; G-PARK).

Rows covered:

* ``parkinson_variance`` = (ln H/L)² / (4 ln 2) [X]: the formula against the oracle, R1 shapes, D-inf, NaN
  propagation and the refusals (H < L, non-positive prices).
* **G-PARK** Monte Carlo (exact Brownian-bridge extremes, σ 1, T 1): E[(ln H/L)²] = 4 ln 2 σ² T, i.e. the
  Parkinson variance is unbiased for σ² T; non-slow 20k paths, ``slow`` 200k (measured 2.77420 vs 2.77259,
  se .00396). The discretely monitored grid extremes are biased low (−8.94% on 200 points; documented, asserted
  as a sign only).
* the ``ReturnSeries.squared()`` proxy wiring of the evaluator: ``proxy="squared_returns"`` and
  ``rv=returns.squared()`` with ``proxy="rv"`` give the same targets, equal to the hand sums of r², and an
  ``RVSeries`` with estimator ``"parkinson"`` is an ``"rv"`` proxy whose label the targets inherit.

Golden sources: ``_p6_oracle.evaluation.parkinson_variance`` / ``brownian_extremes``; hand sums in-test.

Sources: Phase 6 interface contract §0.5 (Parkinson variance decimal² per session), §6.1, §6.3; SPEC_GREEKS §3.9
(proxies); catalog GV.C21; Parkinson (1980).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.data import ReturnSeries, RVSeries
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as O
from dlab.tests.volforecast._oracle_b5 import ConstantForecaster, garch_returns
from dlab.volforecast import evaluation as E

FOUR_LN2 = 4.0 * math.log(2.0)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def test_parkinson_formula_matches_the_oracle():
    rng = np.random.default_rng([2026, 503])
    low = rng.uniform(90.0, 100.0, 50)
    high = low * np.exp(rng.uniform(0.0, 0.05, 50))
    assert_close(E.parkinson_variance(high, low), O.parkinson_variance(high, low), rtol=1e-14)
    assert_close(E.parkinson_variance(101.0, 99.0), math.log(101.0 / 99.0) ** 2 / FOUR_LN2, rtol=1e-15)
    assert_close(E.parkinson_variance(100.0, 100.0), 0.0, atol=1e-300, label="H = L gives 0")


def test_parkinson_r1_shapes_and_nan():
    assert type(E.parkinson_variance(101.0, 99.0)) is float
    assert E.parkinson_variance(np.array([101.0]), 99.0).shape == (1,)
    assert E.parkinson_variance(np.full((2, 3), 101.0), np.array([99.0, 98.0, 97.0])).shape == (2, 3)
    out = E.parkinson_variance([101.0, np.nan, 102.0], [99.0, 99.0, np.nan])
    assert np.isfinite(out[0]) and np.isnan(out[1:]).all()


@pytest.mark.parametrize("high,low,match", [
    (99.0, 101.0, "high"),
    ([101.0, 99.0], [99.0, 100.0], "high"),
    (0.0, 0.0, "low"),
    (101.0, -1.0, "low"),
    (-1.0, 1.0, "high"),
    (np.inf, 99.0, "high"),
    (101.0, -np.inf, "low"),
    (True, 99.0, "high"),
    (101.0, None, "low"),
])
def test_parkinson_refusals(high, low, match):
    with pytest.raises(ValueError, match=match):
        E.parkinson_variance(high, low)


def _mc(n_paths: int):
    ext = O.brownian_extremes(n_paths, 200, rng=np.random.default_rng([2026, 11]))
    pv = E.parkinson_variance(np.exp(ext["log_high"]), np.exp(ext["log_low"]))
    grid = E.parkinson_variance(np.exp(ext["log_high_grid"]), np.exp(ext["log_low_grid"]))
    return pv, grid


def test_parkinson_is_unbiased_on_exact_extremes_nonslow():
    pv, grid = _mc(20_000)
    se = float(np.std(pv, ddof=1)) / math.sqrt(pv.size)
    assert abs(float(np.mean(pv)) - 1.0) <= 3.0 * se, (float(np.mean(pv)), se)
    # (ln H/L)^2 itself against 4 ln 2 (the G-PARK statement)
    r2 = FOUR_LN2 * pv
    assert abs(float(np.mean(r2)) - FOUR_LN2) <= 3.0 * FOUR_LN2 * se
    # discrete monitoring on the 200-point grid is biased low (documented: -8.94% at 200k paths)
    gse = float(np.std(grid, ddof=1)) / math.sqrt(grid.size)
    assert float(np.mean(grid)) < 1.0 - 3.0 * gse


@pytest.mark.slow
def test_parkinson_is_unbiased_on_exact_extremes_slow():
    pv, grid = _mc(200_000)
    se = float(np.std(pv, ddof=1)) / math.sqrt(pv.size)
    assert abs(float(np.mean(pv)) - 1.0) <= 3.0 * se
    stored = O.GOLDENS["G-PARK"].values
    assert_close(float(np.mean(FOUR_LN2 * pv)), stored["mean_range2"], rtol=1e-9, label="reader replay")
    assert_close(float(np.mean(grid)) - 1.0, stored["discrete_bias"], rtol=1e-6, label="discrete bias")


# --------------------------------------------------------------------------------------------- #
# proxy wiring in the evaluator
# --------------------------------------------------------------------------------------------- #
def _dated(n: int) -> np.ndarray:
    return np.busday_offset("2020-01-02", np.arange(n), roll="forward").astype("datetime64[D]")


def test_squared_returns_proxy_equals_the_rvseries_route_and_hand_sums():
    r = garch_returns(260)
    rs = ReturnSeries(_dated(260), r)
    f = {"const": ConstantForecaster(1e-4)}
    a = E.evaluate(f, returns=rs, proxy="squared_returns", horizons=(1, 5), window=100)
    b = E.evaluate({"const": ConstantForecaster(1e-4)}, returns=rs, rv=rs.squared(), proxy="rv",
                   horizons=(1, 5), window=100)
    assert np.array_equal(a.origins, b.origins)
    for H in (1, 5):
        hand = np.array([sum(r[s] * r[s] for s in range(t + 1, t + H + 1)) for t in a.origins])
        assert_close(a.target_tv[H], hand, rtol=1e-13, label=f"squared returns H {H}")
        assert_close(b.target_tv[H], a.target_tv[H], rtol=1e-15, label=f"RVSeries route H {H}")
    assert a.proxy == "squared_returns" and b.proxy == "rv"
    assert a.measures["target_tv"] == ("P",) and b.diagnostics["proxy_estimator"] == "squared_log_return"


def test_parkinson_rvseries_is_an_rv_proxy_and_its_label_is_inherited():
    rng = np.random.default_rng([2026, 504])
    n = 200
    low = 100.0 * np.exp(rng.normal(0.0, 0.01, n).cumsum())
    high = low * np.exp(rng.uniform(0.001, 0.02, n))
    pv = E.parkinson_variance(high, low)
    for label in ("P", "Q"):
        rv = RVSeries(_dated(n), pv, "parkinson", measure=label)
        res = E.evaluate({"const": ConstantForecaster(1e-4)}, rv=rv, proxy="rv", horizons=(1,), window=50)
        assert res.measures["target_tv"] == (label,)
        assert res.diagnostics["proxy_estimator"] == "parkinson"
        assert_close(res.target_tv[1], pv[res.origins + 1], rtol=1e-15)
