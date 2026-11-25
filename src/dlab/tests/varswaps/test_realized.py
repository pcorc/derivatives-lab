"""Tests for ``dlab.varswaps.realized.realized_variance`` (Phase 5 contract §4.3, §4.6; decision
V9).

Goldens: ``_p5_oracle`` G01-G03 (prices [100, 101, 99, 100], A 252: 504.0378029962 var pts with
N_exp 3, the per-return accruals, 378.0283522472 with N_exp 4) and G04 (the VS-01 additivity
example: r_i = .01 sin(.7 i) + .003 cos(1.3 i), i = 1..30, split 12/18: total 142.9990367982; the
common-divisor "average" 74.4133789781 is the wrong identity). Scaling and additivity are exact
arithmetic identities.

Sources: SPEC_variance_swaps §3.0, §3.1, §6.2, §9; catalog VS.C03; ERRATA VS-01, VS-04, VS-22;
contract §0.2 D-inf, §0.3 V9, §0.5, §4.3, §4.6.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping

import numpy as np
import pytest

from dlab.data.schemas import PriceSeries
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close
from dlab.varswaps import realized as rz
from dlab.varswaps.realized import RealizedVariance, realized_variance

G1 = O.GOLDENS["G01-G03"].values
G4 = O.GOLDENS["G04"].values
PRICES = np.array(G1["prices"])
NUMERIC_FIELDS = ("var_points", "var_points_elapsed", "vol_points_elapsed", "accrual",
                  "log_returns", "n_obs", "N_exp", "A")


def _g04_returns() -> np.ndarray:
    i = np.arange(1, 31, dtype=float)
    return 0.01 * np.sin(0.7 * i) + 0.003 * np.cos(1.3 * i)


def _prices_from_returns(r, S0=100.0) -> np.ndarray:
    return S0 * np.exp(np.r_[0.0, np.cumsum(r)])


@pytest.mark.replication
def test_hand_example_g01_g02():
    """Exact replication (VS-01 golden): 504.0378029962 var pts = 22.4507862445 vol pts; the
    per-return accruals 1e4 A r_i^2 / N_exp."""
    rv = realized_variance(PRICES, A=252, N_exp=3)
    assert_close(rv.var_points, G1["realized_N3"], rtol=1e-12, label="sigma_R^2 (G01)")
    assert_close(rv.var_points_elapsed, G1["realized_N3"], rtol=1e-12)
    assert_close(rv.vol_points_elapsed, G1["realized_vol_N3"], rtol=1e-12, label="vol (G01)")
    assert_close(rv.accrual, np.array(G1["accrual_N3"]), rtol=1e-12, label="accrual (G02)")
    assert_close(rv.log_returns, O.log_returns(PRICES), rtol=1e-13)
    assert rv.n_obs == 3 and rv.N_exp == 3 and rv.A == 252 and rv.divisor == "expected"
    assert rv.flags == ()
    # the accrual is the odometer: its sum is the contract-basis variance
    assert_close(float(np.sum(rv.accrual)), rv.var_points, rtol=1e-14)


def test_disruption_policy_g03():
    """N_exp 4 with 3 returns (one disrupted day): A/N_exp by default, A/N flagged."""
    exp = realized_variance(PRICES, N_exp=4)
    assert_close(exp.var_points, G1["realized_N4"], rtol=1e-12, label="A/N_exp (G03)")
    assert "n_obs_lt_expected" in exp.flags and "divisor_actual_n" not in exp.flags
    # the elapsed basis A/n_t never depends on N_exp (VS-04)
    assert_close(exp.var_points_elapsed, G1["realized_N3"], rtol=1e-12)
    act = realized_variance(PRICES, N_exp=4, divisor="actual")
    assert_close(act.var_points, G1["realized_N3"], rtol=1e-12, label="A/N (actual)")
    assert "divisor_actual_n" in act.flags and "n_obs_lt_expected" in act.flags
    assert act.divisor == "actual"
    assert_close(float(np.sum(act.accrual)), act.var_points, rtol=1e-14)
    assert_close(float(np.sum(exp.accrual)), exp.var_points, rtol=1e-14)


def test_n_exp_not_given_uses_the_count_and_flags_it():
    rv = realized_variance(PRICES)
    assert rv.N_exp is None and "n_exp_not_given" in rv.flags
    assert_close(rv.var_points, G1["realized_N3"], rtol=1e-12)
    assert_close(rv.var_points, rv.var_points_elapsed, rtol=1e-15)


def test_mid_life_partial_accrual_vs_elapsed_basis():
    """With N_exp 6 and 3 returns the contract-basis value is the partial accrual (A/N_exp) and
    the elapsed basis is A/n_t (ERRATA VS-04; G07's 252.0189014981 vs 504.0378029962)."""
    rv = realized_variance(PRICES, N_exp=6)
    g7 = O.GOLDENS["G06,G07"].values
    assert_close(rv.var_points, g7["contract_partial_N6"], rtol=1e-12)
    assert_close(rv.var_points_elapsed, g7["elapsed_A_over_nt"], rtol=1e-12)
    assert "n_obs_lt_expected" in rv.flags


@pytest.mark.invariant
def test_scaling_doubling_every_log_return_quadruples():
    r = _g04_returns()
    base = realized_variance(_prices_from_returns(r))
    dbl = realized_variance(_prices_from_returns(2.0 * r))
    assert_close(dbl.var_points, 4.0 * base.var_points, rtol=1e-14, label="x4")
    assert_close(dbl.var_points_elapsed, 4.0 * base.var_points_elapsed, rtol=1e-14)
    assert_close(dbl.vol_points_elapsed, 2.0 * base.vol_points_elapsed, rtol=1e-14)


@pytest.mark.replication
def test_additivity_g04_vs01():
    """Exact replication of the VS-01 correction: the total equals the OWN-COUNT weighted average
    of the elapsed-basis (A/n_k) sub-period variances; with the common divisor N_exp the
    sub-period values are partial sums that ADD to the total, and their observation-weighted
    average (74.41) is wrong."""
    r = _g04_returns()
    p = _prices_from_returns(r)
    total = realized_variance(p, N_exp=30)
    assert_close(total.var_points, G4["total"], rtol=1e-12, label="total (G04)")
    a, b = realized_variance(p[:13]), realized_variance(p[12:])
    assert a.n_obs == 12 and b.n_obs == 18
    weighted = (a.n_obs * a.var_points_elapsed + b.n_obs * b.var_points_elapsed) / 30.0
    assert_close(weighted, G4["total"], rtol=1e-12, label="own-count weighted average")
    pa, pb = realized_variance(p[:13], N_exp=30), realized_variance(p[12:], N_exp=30)
    assert_close(pa.var_points + pb.var_points, G4["total"], rtol=1e-12, label="partial sums add")
    wrong = (12 * pa.var_points + 18 * pb.var_points) / 30.0
    assert_close(wrong, G4["wrong_common_divisor_average"], rtol=1e-12)
    assert abs(wrong - G4["total"]) > 60.0


def test_annualization_is_linear_in_a():
    rv252 = realized_variance(PRICES, N_exp=3)
    rv260 = realized_variance(PRICES, A=260, N_exp=3)
    assert_close(rv260.var_points / rv252.var_points, 260.0 / 252.0, rtol=1e-14)
    assert rv260.A == 260


@pytest.mark.invariant
def test_non_negative_and_zero_for_constant_prices():
    rng = np.random.default_rng(20261124)
    for _ in range(20):
        p = _prices_from_returns(rng.normal(0.0, 0.02, rng.integers(1, 60)))
        rv = realized_variance(p)
        assert rv.var_points >= 0.0 and rv.var_points_elapsed >= 0.0
        assert np.all(rv.accrual >= 0.0)
    flat = realized_variance(np.full(5, 42.0), N_exp=4)
    assert_close(flat.var_points, 0.0, atol=1e-300)
    assert_close(flat.vol_points_elapsed, 0.0, atol=1e-300)


def test_price_series_input_equals_array_input():
    ps = PriceSeries(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"], PRICES,
                     name="SPX")
    a, b = realized_variance(ps, N_exp=3), realized_variance(PRICES, N_exp=3)
    assert_close(a.var_points, b.var_points, rtol=1e-15)
    assert_close(a.accrual, b.accrual, rtol=1e-15)
    assert a.measure == "P"                 # traded closes in, P realized variance out (V9)
    assert a.diagnostics["series_name"] == "SPX"
    assert a.diagnostics["series_measure"] == "traded"
    assert realized_variance(list(PRICES), N_exp=3).n_obs == 3


@pytest.mark.parametrize("series_label, out_label", [
    ("traded", "P"), ("P", "P"), ("P-forecast:garch", "P-forecast:garch"),
])
def test_price_series_label_maps_to_p_or_passes_a_forecast_through(series_label, out_label):
    """R2-VS-03: traded closes and a P series give "P" (V9); a forecast series keeps its
    "P-forecast:<model>" provenance (conventions §4: a derived quantity inherits its input's label)."""
    ps = PriceSeries(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"], PRICES,
                     measure=series_label)
    rv = realized_variance(ps, N_exp=3)
    assert rv.measure == out_label
    assert rv.diagnostics["series_measure"] == series_label
    assert_close(rv.var_points, G1["realized_N3"], rtol=1e-12, label="value does not depend on the label")


@pytest.mark.parametrize("series_label", ["Q", "Q-model:heston", "Q-model-free"])
def test_risk_neutral_price_series_is_refused(series_label):
    """R2-VS-03: realized variance is a P quantity (V9); a Q-labelled series (e.g. simulated
    risk-neutral paths) is refused naming ``prices`` instead of being relabelled "P" (P and Q are never
    confused). The input label used to survive only in diagnostics["series_measure"]."""
    ps = PriceSeries(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"], PRICES,
                     measure=series_label)
    with pytest.raises(ValueError, match="prices"):
        realized_variance(ps, N_exp=3)


@pytest.mark.parametrize("bad", [
    [100.0], [], [100.0, 0.0, 101.0], [100.0, -1.0], [100.0, math.nan, 101.0],
    [100.0, math.inf], np.ones((2, 3)), None, ["100", "101"], 100.0,
])
def test_bad_prices_raise(bad):
    with pytest.raises(ValueError, match="prices"):
        realized_variance(bad)


@pytest.mark.parametrize("A", [0, -1, 252.0, True, None, math.nan])
def test_bad_annualization_raises(A):
    with pytest.raises(ValueError, match="A"):
        realized_variance(PRICES, A=A)


@pytest.mark.parametrize("N_exp", [0, -3, 3.0, True, math.nan])
def test_bad_n_exp_raises(N_exp):
    with pytest.raises(ValueError, match="N_exp"):
        realized_variance(PRICES, N_exp=N_exp)


def test_more_returns_than_expected_raises():
    with pytest.raises(ValueError, match="N_exp"):
        realized_variance(PRICES, N_exp=2)


@pytest.mark.parametrize("divisor", ["Expected", "n", None, 1])
def test_bad_divisor_raises(divisor):
    with pytest.raises(ValueError, match="divisor"):
        realized_variance(PRICES, N_exp=3, divisor=divisor)


def test_result_type_labels_units_and_immutability():
    rv = realized_variance(PRICES, N_exp=4)
    assert isinstance(rv, RealizedVariance)
    assert rv.measure == "P" and not hasattr(rv, "measures")
    params = RealizedVariance.__dataclass_params__
    assert params.frozen and not params.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        rv.var_points = 1.0  # type: ignore[misc]
    for f in ("var_points", "var_points_elapsed", "vol_points_elapsed"):
        assert type(getattr(rv, f)) is float, f
    for f in ("n_obs", "N_exp", "A"):
        assert type(getattr(rv, f)) is int, f
    for f in ("accrual", "log_returns"):
        arr = getattr(rv, f)
        assert isinstance(arr, np.ndarray) and not arr.flags.writeable and arr.shape == (3,)
    assert isinstance(rv.flags, tuple)
    assert isinstance(rv.units, Mapping) and isinstance(rv.diagnostics, Mapping)
    for f in NUMERIC_FIELDS:
        assert f in rv.units and rv.units[f].strip(), f
    with pytest.raises(TypeError):
        rv.units["var_points"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        rv.diagnostics["x"] = 1  # type: ignore[index]
    assert "var pts" in rv.units["var_points"] and "decimal" in rv.units["log_returns"]
    # the input array is copied, not aliased
    p = PRICES.copy()
    rv2 = realized_variance(p, N_exp=3)
    p[1] = 500.0
    assert_close(rv2.var_points, G1["realized_N3"], rtol=1e-12)


def test_module_exports():
    assert set(rz.__all__) >= {"realized_variance", "RealizedVariance", "DIVISORS",
                               "REALIZED_FLAGS"}
    assert rz.DIVISORS == ("expected", "actual")
    assert set(rz.REALIZED_FLAGS) == {"divisor_actual_n", "n_obs_lt_expected", "n_exp_not_given"}
