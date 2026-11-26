"""Phase 6 review round, area R2-distributions, finding R2-DIST-6: the D2 legend must not cover the data.

In the committed D2 figure the upper-panel legend (``loc="best"``) sat over the at-the-money trough (K ≈ 100,
−0.55 to −0.62), the largest |D2| feature that ERRATA GV-29 highlights. The legend now sits below the panels
(as in D4): no drawn data point of either panel lies inside the legend box, and the box does not overlap
either axes.

Sources: Phase 6 interface contract §4.5 (D2); SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §4.5; ERRATA GV-29.
"""
from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")

import dlab.viz.distributions as VD  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_d2_legend_covers_no_data_and_no_axes():
    d = VD.law_price_diff_data(K=np.linspace(60.0, 160.0, 41))
    fig = VD.plot_law_price_diff(d)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legends = [lg for lg in fig.findobj(matplotlib.legend.Legend)]
    assert len(legends) == 1, len(legends)
    box = legends[0].get_window_extent(renderer)
    lines = [a for a in fig.findobj(matplotlib.lines.Line2D)
             if isinstance(a.get_gid(), str) and a.get_gid().startswith(("line:diff:", "line:ratio:"))]
    assert len(lines) == 2 * len(d.law_names)
    axes = {ln.axes for ln in lines}
    for ax in axes:
        assert not box.overlaps(ax.get_window_extent(renderer)), "legend overlaps a panel"
    for ln in lines:
        xy = np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float)
        xy = xy[np.all(np.isfinite(xy), axis=1)]
        if ln.axes.get_yscale() == "log":
            xy = xy[xy[:, 1] > 0.0]
        pix = ln.axes.transData.transform(xy)
        inside = ((pix[:, 0] >= box.x0) & (pix[:, 0] <= box.x1) & (pix[:, 1] >= box.y0) & (pix[:, 1] <= box.y1))
        assert not inside.any(), (ln.get_gid(), int(inside.sum()))
    # every law row is in the legend, with its measure label
    texts = [t.get_text() for t in legends[0].get_texts()]
    assert texts == list(d.legend_labels)
