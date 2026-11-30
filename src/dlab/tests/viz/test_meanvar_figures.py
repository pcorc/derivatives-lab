"""MV-G24 (figure part): the ``plot_mv_*`` functions draw headless figures that save as PNG.

Each figure is drawn from its plot data, carries its caption, shows the structural elements the paper's figure
shows (contours / isomeans / critical line / path for Figs. 2 / 3; frontier, corners and parabola for Fig. 6; the
two panels of Fig. 7) and saves to ``tmp_path`` (never ``docs/``). matplotlib is the [plot] extra: the module skips
with "missing extra: matplotlib" without it.

Sources: Phase 8 contract §0.3 FG1, FG2, §4.1, §4.2 MV-G24; catalog MK.C13.
"""
from __future__ import annotations

import importlib.util

import numpy as np
import pytest

if importlib.util.find_spec("matplotlib") is None:
    pytest.skip("missing extra: matplotlib", allow_module_level=True)

import matplotlib  # noqa: E402

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from dlab.meanvar.types import MeanVarInputs  # noqa: E402
from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p8_oracle import meanvar as om  # noqa: E402
from dlab.viz import meanvar as vm  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _inp(name):
    mu, S = om.universe(name)
    return MeanVarInputs.from_moments(mu, S)


def _caption(fig):
    texts = [t.get_text() for sf in fig.subfigs for t in sf.texts]
    return " ".join(texts)


def _save_ok(fig, path):
    p = save_figure(fig, path)
    assert p.read_bytes()[:8] == PNG_MAGIC
    plt.close(fig)


def test_fig1_cloud(tmp_path):
    d = vm.mv_cloud_data(_inp("U4"), n_draws=300, n_points=10, seed=3)
    fig = vm.plot_mv_cloud(d)
    ax = fig.axes[0]
    assert len(ax.collections) >= 1 and len(ax.lines) >= 4
    assert "Fig. 1" in _caption(fig)
    _save_ok(fig, tmp_path / "f1.png")


@pytest.mark.parametrize("name, regime", [("FIG2", "inside"), ("FIG3", "outside")])
def test_fig2_fig3_geometry(tmp_path, name, regime):
    d = vm.mv_geometry_data(_inp(name), grid_n=41)
    fig = vm.plot_mv_geometry(d)
    ax = fig.axes[0]
    assert regime in ax.get_title(loc="left")
    labels = [line.get_label() for line in ax.lines]
    assert {"critical line l", "efficient path", "X-bar", "isomean lines"} <= set(labels)
    assert any(hasattr(c, "get_paths") for c in ax.collections)          # the isovariance contours
    assert_close(ax.get_aspect(), 1.0, rtol=1e-15)
    _save_ok(fig, tmp_path / f"{name}.png")


def test_fig6_frontier(tmp_path):
    d = vm.mv_frontier_data(_inp("U4"), n_points=15)
    fig = vm.plot_mv_frontier(d)
    labels = [line.get_label() for line in fig.axes[0].lines]
    assert {"long-only efficient frontier", "analytic parabola (interior stretch)", "corner portfolios"} <= set(labels)
    _save_ok(fig, tmp_path / "f6.png")


def test_fig7_segment_two_panels_for_three_assets(tmp_path):
    d = vm.mv_segment_data(_inp("FIG2"), [0.4, 0.1, 0.5], [0.2, 0.5, 0.3], n=11, grid_n=21)
    fig = vm.plot_mv_segment(d)
    assert len(fig.axes) == 2
    _save_ok(fig, tmp_path / "f7.png")
    d4 = vm.mv_segment_data(_inp("U4"), [0.25] * 4, [0.1, 0.2, 0.3, 0.4], n=11)
    fig4 = vm.plot_mv_segment(d4)
    assert len(fig4.axes) == 1
    plt.close(fig4)


@pytest.mark.parametrize("fn", [vm.plot_mv_cloud, vm.plot_mv_geometry, vm.plot_mv_frontier, vm.plot_mv_segment])
def test_plots_refuse_foreign_data(fn):
    with pytest.raises(ValueError, match="must be a Mv"):
        fn(np.zeros(3))
