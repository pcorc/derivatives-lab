"""Normal scenario grid (Phase 8 contract §2.2 BA-G15; §0.3 BA8; B1, G1).

Absolute level and sigma_n shifts, meshgrid indexing "ij", never floored (a negative sigma_n cell raises naming
``vol_shifts``, or is NaN and counted under ``on_negative="nan"``); revaluation on the grid equals elementwise
scalar calls, and both equal the oracle closed form (``_p8_oracle.bachelier.price_erfcx``).

Sources: contract §0.3 BA8, GS1, §2.1, §2.2 BA-G15; §0.5 (no measure: named exemption).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import bachelier
from dlab.models.bachelier import NormalScenarioGrid, normal_scenario_grid
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

LS = (-30.0, -10.0, 0.0, 10.0, 40.0)
VS = (-5.0, 0.0, 2.5, 10.0)


def test_shapes_cells_and_indexing():
    g = normal_scenario_grid(20.0, 8.0, level_shifts=LS, vol_shifts=VS)
    assert isinstance(g, NormalScenarioGrid)
    assert g.shape == (5, 4) and g.level.shape == (5, 4) and g.sigma_n.shape == (5, 4)
    for i, dl in enumerate(LS):
        for j, dv in enumerate(VS):
            assert_close(g.level[i, j], 20.0 + dl, rtol=1e-15, atol=1e-15)
            assert_close(g.sigma_n[i, j], 8.0 + dv, rtol=1e-15, atol=1e-15)
    assert_close(g.level_shifts, LS, atol=1e-15)
    assert_close(g.vol_shifts, VS, atol=1e-15)
    assert g.n_negative == 0
    assert set(g.units) == {"level", "sigma_n", "level_shifts", "vol_shifts"}
    assert g.units["sigma_n"] == "price/sqrt(year)" and g.units["level"].startswith("price")
    d = g.diagnostics
    assert d["indexing"] == "ij" and d["floored"] is False and d["shift_kind"] == "absolute"
    assert d["on_negative"] == "raise" and d["shape"] == (5, 4)


def test_negative_levels_are_allowed_and_shifts_are_absolute():
    g = normal_scenario_grid(-2.0, 0.5, level_shifts=[-1.0, 0.0, 3.0], vol_shifts=[0.0, 0.25])
    assert_close(g.level[:, 0], [-3.0, -2.0, 1.0], rtol=1e-15)
    assert_close(g.sigma_n[0], [0.5, 0.75], rtol=1e-15)


def test_negative_vol_cell_raises_naming_vol_shifts():
    with pytest.raises(ValueError, match="vol_shifts"):
        normal_scenario_grid(20.0, 4.0, level_shifts=LS, vol_shifts=VS)


def test_negative_vol_cell_nan_and_count_without_floor():
    g = normal_scenario_grid(20.0, 4.0, level_shifts=LS, vol_shifts=VS, on_negative="nan")
    assert np.all(np.isnan(g.sigma_n[:, 0]))
    assert np.all(np.isfinite(g.sigma_n[:, 1:]))
    assert g.n_negative == len(LS)
    assert g.diagnostics["negative_vol_columns"] == (0,)
    # never floored: a zero cell stays exactly 0 (GS1: no silent 1e-8 floor)
    z = normal_scenario_grid(20.0, 4.0, level_shifts=[0.0], vol_shifts=[-4.0, 0.0])
    assert z.sigma_n[0, 0] == 0.0 and z.n_negative == 0


def test_revaluation_equals_elementwise_calls_and_the_oracle():
    g = normal_scenario_grid(20.0, 4.0, level_shifts=LS, vol_shifts=VS, on_negative="nan")
    K, T = 22.0, 0.75
    for right in ("call", "put"):
        res = bachelier.price_forward(g.level, K, T, g.sigma_n, right)
        assert res.price.shape == g.shape
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                one = bachelier.price_forward(float(g.level[i, j]), K, T, float(g.sigma_n[i, j]), right)
                if np.isnan(g.sigma_n[i, j]):
                    assert np.isnan(res.price[i, j]) and np.isnan(one.price)
                    assert res.diagnostics["codes"][i, j] == "nan_input"
                    continue
                assert_close(res.price[i, j], one.price, rtol=1e-14, atol=1e-14, label=f"{right} {i} {j}")
                ref = O.price_erfcx(float(g.level[i, j]), K, T, float(g.sigma_n[i, j]), right)
                assert_close(res.price[i, j], ref, rtol=1e-13, atol=1e-14, label=f"oracle {right} {i} {j}")


def test_zero_vol_cells_price_at_intrinsic():
    g = normal_scenario_grid(20.0, 4.0, level_shifts=[-5.0, 5.0], vol_shifts=[-4.0])
    res = bachelier.price_forward(g.level, 20.0, 1.0, g.sigma_n, "call")
    assert_close(res.price[:, 0], [0.0, 5.0], atol=1e-15)
    assert list(res.diagnostics["codes"][:, 0]) == ["degenerate", "degenerate"]


def test_spot_space_revaluation_on_the_grid():
    g = normal_scenario_grid(100.0, 20.0, level_shifts=[-10.0, 0.0, 10.0], vol_shifts=[-5.0, 0.0, 5.0])
    res = bachelier.price(g.level, 95.0, 0.5, 0.05, g.sigma_n, 0.02, "call")
    assert_close(res.price, O.price_spot(g.level, 95.0, 0.5, 0.05, 0.02, g.sigma_n, "call"), rtol=1e-13)


def test_arrays_are_read_only_copies_and_no_measure():
    ls = np.array([0.0, 1.0])
    g = normal_scenario_grid(1.0, 1.0, level_shifts=ls, vol_shifts=[0.0])
    ls[0] = 99.0
    assert g.level_shifts[0] == 0.0
    for a in (g.level, g.sigma_n, g.level_shifts, g.vol_shifts):
        assert not a.flags.writeable
    with pytest.raises(TypeError):
        g.diagnostics["floored"] = True  # type: ignore[index]
    assert not hasattr(g, "measure")


@pytest.mark.parametrize("kwargs, text", [
    (dict(level=np.inf), "level"),
    (dict(level=np.nan), "level"),
    (dict(level=True), "level"),
    (dict(level=[1.0, 2.0]), "level"),
    (dict(sigma_n=-1.0), "sigma_n"),
    (dict(sigma_n=np.inf), "sigma_n"),
    (dict(sigma_n=np.array([1.0])), "sigma_n"),
    (dict(level_shifts=[0.0, np.nan]), "level_shifts"),
    (dict(level_shifts=[0.0, np.inf]), "level_shifts"),
    (dict(level_shifts=[[0.0]]), "level_shifts"),
    (dict(level_shifts=[]), "level_shifts"),
    (dict(level_shifts=[True]), "level_shifts"),
    (dict(vol_shifts=[-np.inf]), "vol_shifts"),
    (dict(vol_shifts=0.0), "vol_shifts"),
    (dict(level=1e308, level_shifts=[1e308]), "level_shifts"),
    (dict(on_negative="floor"), "on_negative"),
])
def test_input_policy(kwargs, text):
    args = dict(level=1.0, sigma_n=1.0, level_shifts=[0.0], vol_shifts=[0.0])
    args.update(kwargs)
    with pytest.raises(ValueError, match=text):
        normal_scenario_grid(args.pop("level"), args.pop("sigma_n"), **args)


def test_exported_names():
    assert "normal_scenario_grid" in bachelier.__all__ and "NormalScenarioGrid" in bachelier.__all__
