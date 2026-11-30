"""Figure tests for ``dlab.viz.volforecast`` (contract §9.2 DG-G12 smoke): need matplotlib.

Each ``plot_vf_*`` draws its data object (artists found by ``gid``; one line per model, a model keeps its hue
across V1-V4), legends carry the "P-forecast:<model_id>" labels, captions are the data objects'; figures render
headless (Agg) and save to ``tmp_path``; a wrong data type raises ValueError naming ``d``.

Sources: Phase 8 interface contract §0.3 DG4, FG1, §9.2 DG-G12; SPEC_GREEKS §4.5 V1-V4, §8 Phase 4.
"""
from __future__ import annotations

import numpy as np
import pytest

try:
    import matplotlib
except ImportError:                                    # the [plot] extra
    pytest.skip("missing extra: matplotlib", allow_module_level=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402

from dlab.viz import volforecast as V  # noqa: E402
from dlab.viz._style import PALETTE  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data():
    return {"paths": V.vf_paths_data(n=300, seed=4), "term": V.vf_term_structure_data(horizon=60),
            "nic": V.vf_nic_data(), "value": V.vf_forecast_value_data()}


def _gids(fig, prefix):
    return [a for a in fig.findobj() if (a.get_gid() or "").startswith(prefix)]


def _legend_text(fig):
    return " ".join(t.get_text() for leg in fig.findobj(matplotlib.legend.Legend) for t in leg.get_texts())


@pytest.mark.parametrize("name, fn, prefix, k", [
    ("paths", V.plot_vf_paths, "line:sigma:", 3), ("term", V.plot_vf_term_structure, "line:term:", 3),
    ("nic", V.plot_vf_nic, "line:nic:", 3)])
def test_line_figures(data, tmp_path, name, fn, prefix, k):
    d = data[name]
    fig = fn(d)
    lines = _gids(fig, prefix)
    assert len(lines) == k
    for j, ln in enumerate(lines):
        assert to_hex(ln.get_color()) == PALETTE[j]                  # garch blue, gjr orange, ewma aqua
    assert "P-forecast:garch11-normal" in _legend_text(fig)
    assert save_figure(fig, tmp_path / f"vf_{name}.png").read_bytes()[:8] == PNG_MAGIC


def test_term_figure_draws_the_data(data):
    fig = V.plot_vf_term_structure(data["term"])
    first = _gids(fig, "line:term:0")[0]
    assert np.allclose(first.get_ydata(), data["term"].annualized_vol[0], rtol=1e-15, atol=0.0)
    assert len(_gids(fig, "line:longrun:")) == 2                     # GARCH and GJR long-run levels


def test_value_and_dashboard_figures(data, tmp_path):
    fig = V.plot_vf_forecast_value(data["value"])
    assert _gids(fig, "bar:sigma_bs") and _gids(fig, "bar:sigma_a")
    assert save_figure(fig, tmp_path / "vf_value.png").read_bytes()[:8] == PNG_MAGIC
    dash = V.vf_dashboard_data(paths=data["paths"], term=data["term"], nic=data["nic"], value=data["value"])
    fig2 = V.plot_vf_dashboard(dash)
    assert len(_gids(fig2, "line:sigma:")) == 3 and len(_gids(fig2, "line:nic:")) == 3
    assert save_figure(fig2, tmp_path / "vf_dashboard.png").read_bytes()[:8] == PNG_MAGIC


@pytest.mark.parametrize("fn", [V.plot_vf_paths, V.plot_vf_term_structure, V.plot_vf_nic,
                                V.plot_vf_forecast_value, V.plot_vf_dashboard])
def test_wrong_data_type(fn):
    with pytest.raises(ValueError, match="d must be"):
        fn(object())


def test_v1_v2_axes_carry_units(data):
    """Spec §8 Phase 4: every figure carries unit labels (review R5-DG-07), as V3 / V4 already do. V1's σ and
    V2's annualized vol are decimal per √year at A sessions per year (``units["sigma"]`` /
    ``units["annualized_vol"]``); V1's return panel is a decimal log return per session."""
    a = int(data["paths"].annualization)
    fig = V.plot_vf_paths(data["paths"])
    ys = [ax.get_ylabel() for ax in fig.findobj(matplotlib.axes.Axes) if ax.get_ylabel()]
    assert any("decimal per √year" in y and f"A = {a}" in y for y in ys), ys
    assert any("log return" in y and "decimal per session" in y for y in ys), ys
    fig = V.plot_vf_term_structure(data["term"])
    ys = [ax.get_ylabel() for ax in fig.findobj(matplotlib.axes.Axes) if ax.get_ylabel()]
    assert any("decimal per √year" in y and f"A = {int(data['term'].annualization)}" in y for y in ys), ys
