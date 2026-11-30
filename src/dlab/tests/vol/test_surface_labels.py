"""``dlab.vol.surface``: measure labels, model id and immutability (Phase 7 contract §2.2 row "labels";
§0.5 measure table; SF9).

Sources: contract §0.5, SF9; docs/conventions.md §4.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve
from dlab.core.result import validate_measure
from dlab.data.synthetic import bs_chain
from dlab.vol.surface import FLAT_WING_LABEL, build_surface

S, R, Q = 100.0, 0.04, 0.015


def _surface(**kw):
    K = np.round(S * np.exp(np.linspace(-0.3, 0.3, 13)), 2)
    snap = bs_chain(S, R, Q, lambda K_, t: 0.2 - 0.1 * np.log(K_ / S) + 0.0 * t, [0.25, 1.0], K)
    return build_surface(snap, **kw)


def _all_label_tuples(m):
    for v in m.values():
        assert isinstance(v, tuple) and v
        for lab in v:
            yield lab


def test_every_measures_tuple_validates_and_model_id():
    surf = _surface()
    assert surf.model_id == "vol_surface:pchip"
    assert _surface(interpolation="cubic").model_id == "vol_surface:cubic"
    for lab in _all_label_tuples(surf.measures):
        validate_measure(lab)
    for lab in _all_label_tuples(surf.arbitrage.measures):
        validate_measure(lab)
    for s in surf.slices:
        for lab in _all_label_tuples(s.measures):
            validate_measure(lab)
        for name in ("K", "iv", "w", "vega", "iv_half_spread"):
            assert s.measures[name] == ("traded",)
        assert s.measures["F"] == ("Q-model-free",)        # parity-fitted
        assert s.measures["DF"] == ("Q",)                  # the snapshot's r
    assert surf.measures["iv_interpolated"] == ("Q-model-free",)
    assert "iv_extrapolated" not in surf.measures


def test_forward_and_discount_labels_per_source():
    s = _surface(forward="snapshot").slices[0]
    assert s.measures["F"] == ("Q",) and s.forward_source == "snapshot"
    s = _surface(discount="parity").slices[0]
    assert s.measures["DF"] == ("Q-model-free",) and s.discount_source == "parity"
    s = _surface(discount=DiscountCurve.flat(R)).slices[0]
    assert s.measures["DF"] == ("Q",) and s.discount_source == "curve"
    s = _surface(discount=DiscountCurve.flat(R), discount_measure="Q-model-free").slices[0]
    assert s.measures["DF"] == ("Q-model-free",)


def test_info_measure_per_cell():
    """"traded" exactly at a node strike of a slice tau; "Q-model-free" interpolated (in strike or in
    time); "Q-model:flat_wing" extrapolated."""
    surf = _surface(extrapolation="flat")
    s = surf.slices[0]
    K = np.array([s.K[4], 0.5 * (s.K[4] + s.K[5]), 0.5 * s.K[0], 2.0 * s.K[-1]])
    iv, info = surf.iv(K, s.tau, return_info=True)
    assert info["measure"].tolist() == ["traded", "Q-model-free", FLAT_WING_LABEL, FLAT_WING_LABEL]
    assert info["extrapolated"].tolist() == [False, False, True, True]
    assert info["slice_lo"].tolist() == [0, 0, 0, 0]
    _, info2 = surf.iv(np.array([s.K[4]]), np.array([0.5]), return_info=True)
    assert info2["measure"].tolist() == ["Q-model-free"]
    assert info2["slice_lo"].tolist() == [0] and info2["slice_hi"].tolist() == [1]
    assert surf.measures["iv_extrapolated"] == (FLAT_WING_LABEL,)
    assert np.all(np.isfinite(iv))


def test_result_types_are_immutable():
    surf = _surface()
    s = surf.slices[0]
    with pytest.raises(dataclasses.FrozenInstanceError):
        surf.S = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.F = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        surf.arbitrage.passed = False
    for arr in (s.K, s.k, s.iv, s.w, s.vega, s.weight, s.iv_half_spread, s.right, s.code, s.row,
                s.use_in_fit, surf.taus):
        with pytest.raises(ValueError):
            arr[0] = arr[0]
    for m in (surf.measures, surf.units, surf.diagnostics, s.parity, s.measures, s.units,
              s.diagnostics, surf.arbitrage.min_g, surf.arbitrage.diagnostics):
        with pytest.raises(TypeError):
            m["x"] = 1
    with pytest.raises(TypeError):
        s.diagnostics["exclusions"]["x"] = 1
    assert isinstance(surf.slices, tuple) and isinstance(surf.flags, tuple)
    assert isinstance(s.F, float) and isinstance(s.tau, float) and isinstance(surf.S, float)
