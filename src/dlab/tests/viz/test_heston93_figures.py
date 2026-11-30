"""Heston (1993) figures: the ``plot_h93_*`` functions of ``dlab.viz.heston93`` (Phase 8 contract §5.1, FG1).

Each plot draws its data object exactly (artists found by ``gid``; plotted arrays equal the data's, rtol 1e-15),
carries the data's caption, takes categorical slots in fixed order, renders headless (Agg) and saves a PNG to
``tmp_path`` through ``viz.attribution.save_figure``; a wrong data type raises ValueError naming ``d``. The data
objects come from the fixtures of ``test_heston93_plot_data.py``, whose numbers are pinned there against the oracle.

matplotlib is the [plot] extra: the module skips without it (``pytest.importorskip``).

Sources: Phase 8 interface contract §5.1 (viz/heston93.py), §5.2, FG1.
"""
from __future__ import annotations

import pytest

matplotlib = pytest.importorskip("matplotlib")         # the [plot] extra
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests.viz.test_heston93_plot_data import fig1, fig2, fig3, fig4  # noqa: E402,F401  (fixtures by name)
from dlab.viz import heston93 as VH  # noqa: E402
from dlab.viz._style import PALETTE  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _gid(fig, gid):
    found = [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == gid]
    assert found, gid
    return found[0]


def _saved(fig, d, tmp_path, name):
    assert isinstance(fig, Figure)
    assert " ".join(_gid(fig, "caption").get_text().split()) == " ".join(d.caption.split())
    p = save_figure(fig, tmp_path / name)
    assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000


@pytest.mark.parametrize("which", ("fig1", "fig3"))
def test_density_figures(which, fig1, fig3, tmp_path):
    d = fig1 if which == "fig1" else fig3
    fig = (VH.plot_h93_fig1 if which == "fig1" else VH.plot_h93_fig3)(d)
    for j in range(len(d.cases)):
        for gid in (f"line:density:{j}", f"line:density:log:{j}"):
            line = _gid(fig, gid)
            assert_close(line.get_xdata(), d.z, rtol=1e-15)
            assert_close(line.get_ydata(), d.standardized[j], rtol=1e-15, atol=1e-300)
            assert to_hex(line.get_color()) == PALETTE[j]
    assert_close(_gid(fig, "line:normal").get_ydata(), d.normal, rtol=1e-15)
    _saved(fig, d, tmp_path, f"h93_{which}.png")


@pytest.mark.parametrize("which", ("fig2", "fig4"))
def test_difference_figures(which, fig2, fig4, tmp_path):
    d = fig2 if which == "fig2" else fig4
    fig = (VH.plot_h93_fig2 if which == "fig2" else VH.plot_h93_fig4)(d)
    for j in range(len(d.cases)):
        line = _gid(fig, f"line:diff:{j}")
        assert_close(line.get_xdata(), d.S, rtol=1e-15)
        assert_close(line.get_ydata(), d.diff[j], rtol=1e-15, atol=1e-300)
        assert to_hex(line.get_color()) == PALETTE[j]
    _gid(fig, "line:zero")
    _gid(fig, "line:strike")
    _saved(fig, d, tmp_path, f"h93_{which}.png")


def test_wrong_data_type_raises_naming_d(fig1, fig2):
    with pytest.raises(ValueError, match="d must be"):
        VH.plot_h93_fig1(fig2)
    with pytest.raises(ValueError, match="d must be"):
        VH.plot_h93_fig2(fig1)
    with pytest.raises(ValueError, match="d must be"):
        VH.plot_h93_fig3(fig1)
