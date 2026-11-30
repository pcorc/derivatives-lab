"""``dlab.vol.surface``: R1 shapes, D-inf, NaN propagation, domain errors and argument validation
(Phase 7 contract §2.2 rows "input policy", "nodes and extrapolation"; SF6, SF9; §0.2 D-inf).

Sources: contract §0.1 R1, §0.2 D-inf, SF2, SF3, SF5, SF6, SF9.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import bs_chain
from dlab.tests._helpers import assert_close
from dlab.vol.surface import build_surface

S, R, Q = 100.0, 0.04, 0.015
K_GRID = np.round(S * np.exp(np.linspace(-0.3, 0.3, 13)), 2)


def _snap(taus=(0.25, 1.0), **kw):
    return bs_chain(S, R, Q, lambda K_, t: 0.2 - 0.1 * np.log(K_ / S) + 0.0 * t, list(taus), K_GRID, **kw)


@pytest.fixture(scope="module")
def surf():
    return build_surface(_snap())


def test_r1_shapes(surf):
    assert isinstance(surf.iv(100.0, 0.5), float)
    assert isinstance(surf.total_variance(0.0, 0.5), float)
    assert isinstance(surf.forward(0.5), float)
    assert isinstance(surf.discount_factor(0.5), float)
    assert surf.iv(np.array([100.0]), 0.5).shape == (1,)
    assert surf.iv(100.0, np.array([0.5])).shape == (1,)
    assert surf.total_variance(np.array([0.0]), 0.5).shape == (1,)
    assert surf.forward(np.array([0.5])).shape == (1,)
    out = surf.iv(np.array([95.0, 100.0, 105.0]), np.array([[0.25], [0.5]]))
    assert out.shape == (2, 3)
    for j, t in enumerate((0.25, 0.5)):
        for i, K in enumerate((95.0, 100.0, 105.0)):
            assert_close(out[j, i], surf.iv(K, t), rtol=1e-15)
    s = surf.slices[0]
    assert isinstance(s.w_at(0.0), float)
    assert s.w_at(np.array([0.0, 0.01])).shape == (2,)
    assert_close(s.w_at(s.k), s.w, rtol=1e-15, label="nodes reproduced")


def test_nodes_reproduced_exactly_by_iv(surf):
    for s in surf.slices:
        assert_close(surf.iv(s.K, s.tau), s.iv, rtol=1e-15)


def test_inf_raises_naming_the_argument_nan_propagates(surf):
    with pytest.raises(ValueError, match=r"\bK\b"):
        surf.iv(np.inf, 0.5)
    with pytest.raises(ValueError, match="tau"):
        surf.iv(100.0, np.inf)
    with pytest.raises(ValueError, match=r"\bk\b"):
        surf.total_variance(-np.inf, 0.5)
    with pytest.raises(ValueError, match="tau"):
        surf.forward(np.inf)
    assert math.isnan(surf.iv(np.nan, 0.5))
    assert math.isnan(surf.iv(100.0, np.nan))
    out = surf.iv(np.array([np.nan, 100.0]), 0.5)
    assert math.isnan(out[0]) and math.isfinite(out[1])
    assert math.isnan(surf.forward(np.nan))
    assert np.isnan(surf.total_variance(np.array([np.nan]), 0.5)).all()


def test_domain_errors(surf):
    for K in (0.0, -1.0):
        with pytest.raises(ValueError, match=r"\bK\b"):
            surf.iv(K, 0.5)
    for t in (0.0, -0.5):
        with pytest.raises(ValueError, match="tau"):
            surf.iv(100.0, t)
        with pytest.raises(ValueError, match="tau"):
            surf.total_variance(0.0, t)
        with pytest.raises(ValueError, match="tau"):
            surf.discount_factor(t)
    with pytest.raises(ValueError, match="K"):
        surf.iv(True, 0.5)
    with pytest.raises(ValueError, match="K"):
        surf.iv("100", 0.5)


def test_strike_outside_range_raises_naming_K_and_the_range(surf):
    s = surf.slices[0]
    lo, hi = surf.strike_range(s.tau)
    assert_close([lo, hi], [s.K[0], s.K[-1]], rtol=1e-14)
    with pytest.raises(ValueError, match=r"K=.*\[K_min, K_max\]"):
        surf.iv(0.5 * s.K[0], s.tau)
    with pytest.raises(ValueError, match=r"\bK\b"):
        surf.iv(2.0 * s.K[-1], 0.5)
    with pytest.raises(ValueError, match=r"\bk\b"):
        surf.total_variance(s.k[-1] + 0.5, s.tau)
    flat = build_surface(_snap(), extrapolation="flat")
    fs = flat.slices[0]
    assert_close(flat.iv(0.5 * fs.K[0], fs.tau), fs.iv[0], rtol=1e-15)
    assert_close(flat.iv(2.0 * fs.K[-1], fs.tau), fs.iv[-1], rtol=1e-15)


@pytest.mark.parametrize("kw,name", [
    ({"interpolation": "spline"}, "interpolation"),
    ({"weights": "equal"}, "weights"),
    ({"forward": "market"}, "forward"),
    ({"forward": True}, "forward"),
    ({"forward": -1.0}, "forward"),
    ({"arbitrage": "ignore"}, "arbitrage"),
    ({"discount": "curve"}, "discount"),
    ({"discount": 0.97}, "discount"),
    ({"parity_weighting": "wls"}, "parity_weighting"),
    ({"extrapolation": "linear"}, "extrapolation"),
    ({"time_extrapolation": "linear"}, "time_extrapolation"),
    ({"filters": {"drop_nothing": True}}, "filters"),
    ({"filters": ["drop_missing"]}, "filters"),
    ({"min_nodes": 1}, "min_nodes"),
    ({"min_nodes": 2.5}, "min_nodes"),
    ({"check_points": True}, "check_points"),
    ({"allow_american": "yes"}, "allow_american"),
    ({"snapshot_id": ""}, "snapshot_id"),
    ({"discount_measure": "Q"}, "discount_measure"),
    ({"forward": "snapshot", "discount": "parity"}, "discount"),
])
def test_invalid_arguments_raise_naming_the_argument(kw, name):
    with pytest.raises(ValueError, match=name):
        build_surface(_snap(), **kw)


def test_snapshot_type_and_float_forward_on_multi_expiry():
    with pytest.raises(ValueError, match="snapshot"):
        build_surface({"K": [100.0]})
    with pytest.raises(ValueError, match="forward"):
        build_surface(_snap(), forward=101.0)
    one = build_surface(_snap(taus=(0.5,)), forward=S * math.exp((R - Q) * 0.5))
    assert one.slices[0].forward_source == "given"
    assert_close(one.slices[0].iv, 0.2 - 0.1 * np.log(one.slices[0].K / S), atol=1e-12)


def test_american_raises_naming_style_unless_allowed():
    base = _snap(taus=(0.5,))
    am = OptionChainSnapshot(base.asof, "SYN", S, base.tau, base.K, base.right, base.bid, base.ask,
                             r=R, q=Q, mid=base.mid, style="american")
    with pytest.raises(ValueError, match="style"):
        build_surface(am)
    surf = build_surface(am, allow_american=True)
    assert "american_quotes_european_surface" in surf.flags


def test_spread_weights_without_spreads_raise_naming_weights():
    with pytest.raises(ValueError, match="weights"):
        build_surface(_snap(rel_spread=0.0), weights="spread")


def test_different_r_within_an_expiry_raises_naming_r():
    base = _snap(taus=(0.5,))
    r = np.full(base.n, R)
    r[0] = R + 0.001
    snap = OptionChainSnapshot(base.asof, "SYN", S, base.tau, base.K, base.right, base.bid, base.ask,
                               r=r, q=Q, mid=base.mid)
    with pytest.raises(ValueError, match=r"\br\b"):
        build_surface(snap)
