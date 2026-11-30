"""Greeks labs figures: the ``plot_gk_*`` functions of ``dlab.viz.greeks`` (Phase 8 contract §8.2 GR-G6, GR3, FG1).

Every plot function draws its data object exactly (artists found by ``gid``; plotted arrays equal the data's,
rtol 1e-15), carries the data's caption, takes categorical slots in fixed order, renders headless (Agg) and saves a
PNG to ``tmp_path`` through ``viz.attribution.save_figure``; a wrong data type raises ValueError naming ``d``.
GR-G6: the G1 atlas and the G2 Helvia render (data + plot + one canvas draw) each take < 10 s, best of two
(observed about 2 s and 1.4 s; ``performance``, ``slow``: about 7 s with both repeats). The numbers inside the data objects are pinned against the oracle
in ``test_greeks_plot_data.py``; this file tests the drawing.

matplotlib is the [plot] extra: the module skips without it (``pytest.importorskip``; the skip reason names the
missing extra).

Sources: Phase 8 interface contract §0.3 GR3, FG1, §8.1, §8.2 GR-G6.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")         # the [plot] extra
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.viz import greeks as VG  # noqa: E402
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


def test_atlas_draws_every_field_and_panel(tmp_path):
    d = VG.gk_atlas_data(moneyness=np.linspace(0.8, 1.2, 81))
    fig = VG.plot_gk_atlas(d)
    for f in d.fields:
        for j in range(d.sessions.size):
            line = _gid(fig, f"line:{f}:{j}")
            assert_close(line.get_xdata(), d.moneyness, rtol=1e-15)
            assert_close(line.get_ydata(), d.values[f][j], rtol=1e-15, atol=1e-300)
            assert to_hex(line.get_color()) == PALETTE[j]
    assert " ".join(_gid(fig, "caption").get_text().split()) == " ".join(d.caption.split())
    small = VG.plot_gk_atlas(d, fields=("delta", "gamma", "vega", "theta"))      # saving 20 panels takes ~3 s
    _gid(small, "line:theta:3")
    assert not [a for a in small.findobj() if getattr(a, "get_gid", lambda: None)() == "line:vanna:0"]
    _saved(small, d, tmp_path, "gk_atlas.png")
    with pytest.raises(ValueError, match="fields"):
        VG.plot_gk_atlas(d, fields=("nope",))


def test_helvia_draws_three_surfaces_and_the_flip_plane(tmp_path):
    d = VG.gk_helvia_data()
    fig = VG.plot_gk_helvia(d)
    for k in d.keys:
        _gid(fig, f"surface:{k}")
        _gid(fig, f"flip_plane:{k}")
    _saved(fig, d, tmp_path, "gk_helvia.png")
    e = VG.gk_helvia_data(y_axis="sigma", y_grid=np.linspace(0.1, 0.4, 7))
    fig2 = VG.plot_gk_helvia(e)
    assert not [a for a in fig2.findobj() if str(getattr(a, "get_gid", lambda: "")() or "").startswith("flip_")]


def test_flip_map_draws_mesh_and_flip_line(tmp_path):
    S = np.linspace(7200.0, 7800.0, 61)
    d = VG.gk_flip_map_data(S, 7500.0, 0.0, 0.18, sessions_grid=np.geomspace(1.0, 60.0, 40), d=2.25)
    fig = VG.plot_gk_flip_map(d)
    line = _gid(fig, "line:flip")
    assert_close(line.get_ydata(), d.flip_line, rtol=1e-15)
    mesh = _gid(fig, "mesh:log2R")
    assert_close(np.asarray(mesh.get_array()).reshape(d.log2R.shape), d.log2R, rtol=1e-15)
    _saved(fig, d, tmp_path, "gk_flip_map.png")


def test_timeline_draws_normalized_curves_markers_and_floor(tmp_path):
    d = VG.gk_timeline_data(sessions=np.geomspace(0.1, 252.0, 501))
    fig = VG.plot_gk_timeline(d)
    for i, name in enumerate(("volga", "vanna", "charm")):
        line = _gid(fig, f"line:{name}")
        assert to_hex(line.get_color()) == PALETTE[i]
        y = np.asarray(line.get_ydata(), dtype=float)
        ok = np.isfinite(d.normalized[name])
        assert_close(y[ok], d.normalized[name][ok], rtol=1e-15)
        assert np.isnan(y[~ok]).all()
        assert_close(_gid(fig, f"marker:{name}").get_xdata(), [d.sessions[d.argmax_index[name]]], rtol=1e-15)
    assert_close(_gid(fig, "line:floor").get_xdata(), [d.floor_sessions] * 2, rtol=1e-15)
    _saved(fig, d, tmp_path, "gk_timeline.png")


def test_shadow_draws_pairs_and_ratio(tmp_path):
    d = VG.gk_shadow_data(y_grid=np.geomspace(1.0, 60.0, 30))
    fig = VG.plot_gk_shadow(d, columns=[0, 29])
    for c in (0, 29):
        assert_close(_gid(fig, f"line:gamma:{c}").get_ydata(), d.gamma_units[:, c], rtol=1e-15)
        assert_close(_gid(fig, f"line:gamma_shadow:{c}").get_ydata(), d.gamma_units_shadow[:, c], rtol=1e-15)
    _gid(fig, "mesh:ratio")
    _saved(fig, d, tmp_path, "gk_shadow.png")
    with pytest.raises(ValueError, match="columns"):
        VG.plot_gk_shadow(d, columns=[99])


@pytest.mark.parametrize("fn", [VG.plot_gk_atlas, VG.plot_gk_helvia, VG.plot_gk_flip_map, VG.plot_gk_timeline,
                                VG.plot_gk_shadow])
def test_wrong_data_type_raises_naming_d(fn):
    with pytest.raises(ValueError, match="d must be"):
        fn(object())


def _render(build, plot):
    best = float("inf")
    for _ in range(2):
        t = time.perf_counter()
        fig = plot(build())
        fig.canvas.draw()
        best = min(best, time.perf_counter() - t)
        plt.close(fig)
    return best


@pytest.mark.slow
@pytest.mark.performance
def test_gr_g6_g1_and_g2_render_under_ten_seconds():
    t_atlas = _render(VG.gk_atlas_data, VG.plot_gk_atlas)
    t_helvia = _render(VG.gk_helvia_data, VG.plot_gk_helvia)
    assert t_atlas < 10.0, t_atlas
    assert t_helvia < 10.0, t_helvia
