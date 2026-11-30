"""MV-G21: measure labels and units of every meanvar result (contract MV6).

Every result carries "P" (estimates from returns) or the caller's "P" / "P-forecast:<model>" for supplied moments;
any Q label (and "traded") raises naming measure. Result types are frozen, ``eq=False``, with read-only arrays,
Python-float scalars and a units entry for each numeric field; ``FrontierResult.to_record()`` is JSON-serializable.

Sources: Phase 8 contract §0.3 MV6, §0.5 (labels table, dataclasses), §4.2 MV-G21.
"""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from dlab.meanvar.analytic import two_asset, unconstrained_frontier
from dlab.meanvar.frontier import efficient_frontier, gmv
from dlab.meanvar.geometry import three_asset
from dlab.meanvar.portfolio import portfolio_stats
from dlab.meanvar.solvers import exact_frontier, solve_target
from dlab.meanvar.types import (
    AnalyticFrontier,
    FrontierPoint,
    FrontierResult,
    GeometryResult,
    MeanVarInputs,
    PortfolioStats,
    TwoAssetResult,
)
from dlab.tests._p8_oracle import meanvar as om

FORECAST = "P-forecast:ewma"


def _results(label):
    mu, S = om.universe("FIG2")
    inp = MeanVarInputs.from_moments(mu, S, measure=label)
    return {
        "inputs": inp,
        "stats": portfolio_stats([0.3, 0.3, 0.4], inp),
        "gmv": gmv(inp),
        "point": solve_target(inp, 0.1),
        "frontier": efficient_frontier(inp, n_points=8),
        "exact": exact_frontier(inp),
        "analytic": unconstrained_frontier(inp),
        "geometry": three_asset(inp),
    }


@pytest.mark.parametrize("label", ["P", FORECAST])
def test_every_result_carries_the_callers_p_label(label):
    res = _results(label)
    for name, r in res.items():
        assert r.measure == label, name
    for p in res["frontier"].points:
        assert p.measure == label
    assert json.loads(json.dumps(res["frontier"].to_record(), allow_nan=False))["measure"] == label


def test_estimates_from_returns_are_p():
    R = np.random.default_rng(1).normal(0, 0.01, (40, 3))
    assert MeanVarInputs.from_returns(R).measure == "P"
    assert MeanVarInputs.from_returns(R, measure=FORECAST).measure == FORECAST
    assert two_asset(0.2, 0.3, 0.1).measure == "P"


@pytest.mark.parametrize("label", ["Q", "Q-model:heston", "Q-model-free", "traded", "P-forecast:", "p", ""])
def test_non_p_labels_raise_naming_measure(label):
    mu, S = om.universe("FIG2")
    with pytest.raises(ValueError, match="measure"):
        MeanVarInputs.from_moments(mu, S, measure=label)
    with pytest.raises(ValueError, match="measure"):
        MeanVarInputs(mu=mu, sigma=S, measure=label)
    with pytest.raises(ValueError, match="measure"):
        MeanVarInputs.from_returns(np.random.default_rng(1).normal(0, 0.01, (20, 3)), measure=label)


RESULT_TYPES = (MeanVarInputs, PortfolioStats, FrontierPoint, FrontierResult, AnalyticFrontier, TwoAssetResult,
                GeometryResult)


@pytest.mark.parametrize("cls", RESULT_TYPES)
def test_types_are_frozen_kw_only_and_eq_false(cls):
    params = cls.__dataclass_params__
    assert params.frozen is True and params.eq is False
    assert all(f.kw_only for f in dataclasses.fields(cls))


def test_numeric_fields_have_units_and_scalars_are_python_floats():
    res = _results("P")
    st = res["stats"]
    for f in ("E", "V", "sigma", "rc", "pct_rc", "marginal_variance", "herfindahl", "effective_n_holdings",
              "diversification_ratio", "pca_risk_shares", "enb", "weights_sum"):
        assert f in st.units, f
    for f in ("E", "V", "sigma", "herfindahl", "enb"):
        assert type(getattr(st, f)) is float
    fr = res["frontier"]
    for f in ("E_target", "E", "V", "x", "corners_E", "corners_V", "corners_x"):
        assert f in fr.units, f
    an = res["analytic"]
    for f in ("A", "B", "C", "D", "E_gmv", "V_gmv", "x_gmv"):
        assert f in an.units, f
    geo = res["geometry"]
    for f in ("H", "b", "sigma33", "x_bar", "E_bar", "V_bar", "isomean_slope", "critical_direction", "eig_2H",
              "path_E", "path_x"):
        assert f in geo.units, f
    ta = two_asset(0.2, 0.3, 0.1, mu1=0.05, mu2=0.08)
    for f in ("w_star_unconstrained", "w_long_only", "V_min", "V_long_only", "E_star"):
        assert f in ta.units and type(getattr(ta, f)) is float


def test_mappings_are_read_only():
    res = _results("P")
    with pytest.raises(TypeError):
        res["gmv"].kkt["stationarity"] = 0.0
    with pytest.raises(TypeError):
        res["frontier"].diagnostics["x"] = 1
    with pytest.raises(TypeError):
        res["inputs"].units["mu"] = "x"


def test_sigma_units_follow_the_field_meaning():
    res = _results("P")
    assert "covariance" in res["inputs"].units["sigma"]
    for key in ("stats", "gmv", "point"):
        assert "standard deviation" in res[key].units["sigma"], key
    assert "standard deviation" in res["frontier"].units["sigma"]
    assert "covariance" in res["geometry"].units["sigma"]
    for key in ("kkt", "efficient", "support"):
        assert key in res["gmv"].units, key
