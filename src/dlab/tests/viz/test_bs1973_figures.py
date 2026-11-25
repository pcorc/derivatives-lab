"""Figure tests for ``dlab.viz.bs1973`` (Phase 5 contract §10, C6, C7; catalog BS.C17, BS.C18):
need matplotlib.

``plot_bs73_figure1`` draws the call curves per maturity (slots in order), line A (muted), line B
as printed (secondary ink) and the dashed tighter bounds in each maturity's hue;
``plot_bs73_hedging_convergence`` draws the sd lines per μ on log-log axes with the Derman-Kamal
reference and the mean ± 1.96 SE per μ. Artists are checked through their ``gid``; captions are
the data objects' (drawn once); figures save to ``tmp_path``; a wrong data type raises ValueError
naming ``d``.

The data objects are built small for speed; their numbers are pinned against ``_p5_oracle`` in
``test_bs1973_plot_data.py`` (this file tests the drawing).

Sources: Phase 5 interface contract §10, §12.4; SPEC_black_scholes_1973 v1 §4.1, v2 §4.1, §6.5;
specs/COMPONENT_CATALOG.md BS.C17, BS.C18; ERRATA BS-20.
"""
from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
from matplotlib.colors import to_hex  # noqa: E402  (after importorskip)
from matplotlib.figure import Figure  # noqa: E402

import dlab.viz.bs1973 as VB  # noqa: E402
from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.viz._style import INK, PALETTE  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def fig1_data():
    return VB.bs73_figure1_data(S=np.linspace(0.0, 40.0, 81))


@pytest.fixture(scope="module")
def conv_data():
    return VB.bs73_hedging_convergence_data(n_paths=300, n_rebalances=(4, 8, 16),
                                            mus=(-0.3, 0.0, 0.3))


def _by_gid(fig, prefix):
    out = {}
    for a in fig.findobj(lambda x: isinstance(x.get_gid(), str) and x.get_gid().startswith(prefix)):
        out[a.get_gid()] = a
    return out


def _xy(line):
    return np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)


def _norm(text):
    return " ".join(str(text).split())


def _check_caption(fig, caption):
    cap = _by_gid(fig, "caption")
    assert len(cap) == 1
    assert _norm(next(iter(cap.values())).get_text()) == _norm(caption)


def test_figure1_draws_curves_bounds_and_tighter_bounds(fig1_data, tmp_path):
    d = fig1_data
    fig = VB.plot_bs73_figure1(d)
    assert isinstance(fig, Figure)
    _check_caption(fig, d.caption)
    for j in range(d.maturities.size):
        line = _by_gid(fig, f"line:call:{j}")[f"line:call:{j}"]
        assert_close(_xy(line)[0], d.S, rtol=1e-15)
        assert_close(_xy(line)[1], d.call[j], rtol=1e-15, atol=1e-300)
        assert to_hex(line.get_color()) == PALETTE[j]
        tb = _by_gid(fig, f"line:tighter:{j}")[f"line:tighter:{j}"]
        assert_close(_xy(tb)[1], d.tighter_bound[j], rtol=1e-15)
        assert to_hex(tb.get_color()) == PALETTE[j] and tb.get_linestyle() != "-"
    a = _by_gid(fig, "line:A")["line:A"]
    b = _by_gid(fig, "line:B")["line:B"]
    assert_close(_xy(a)[1], d.line_A, rtol=1e-15)
    assert_close(_xy(b)[1], d.line_B, rtol=1e-15)
    assert to_hex(a.get_color()) == INK["muted"] and to_hex(b.get_color()) == INK["secondary"]
    labels = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert any("our addition" in s for s in labels) and any("as printed" in s for s in labels)
    p = save_figure(fig, tmp_path / "bs73_f1.png")
    assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000


def test_figure1_draws_into_a_given_axes(fig1_data):
    fig0, ax = plt.subplots()
    fig = VB.plot_bs73_figure1(fig1_data, ax=ax)
    assert fig is fig0 and not _by_gid(fig, "caption")


def test_convergence_draws_sd_lines_reference_and_means(conv_data, tmp_path):
    d = conv_data
    fig = VB.plot_bs73_hedging_convergence(d)
    _check_caption(fig, d.caption)
    for a in range(d.mus.size):
        line = _by_gid(fig, f"line:sd:{a}")[f"line:sd:{a}"]
        assert_close(_xy(line)[0], d.dt, rtol=1e-15)
        assert_close(_xy(line)[1], d.sd[a], rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[a]
        assert f"{d.slope[a]:.3f}" in line.get_label()
        mean = _by_gid(fig, f"line:mean:{a}")[f"line:mean:{a}"]
        assert_close(_xy(mean)[1], d.mean[a], rtol=1e-15, atol=1e-300)
        assert to_hex(mean.get_color()) == PALETTE[a]
        bars = _by_gid(fig, f"errorbar:mean:{a}")[f"errorbar:mean:{a}"]
        segs = bars.get_segments()
        half = np.array([abs(s[1][1] - s[0][1]) / 2.0 for s in segs])
        assert_close(half, 1.96 * d.stderr_mean[a], rtol=1e-12)
    dk = _by_gid(fig, "line:derman_kamal")["line:derman_kamal"]
    assert_close(_xy(dk)[1], d.derman_kamal, rtol=1e-15)
    assert to_hex(dk.get_color()) == INK["muted"]
    p = save_figure(fig, tmp_path / "bs73_conv.png")
    assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000


@pytest.mark.parametrize("plot, bad", [
    (VB.plot_bs73_figure1, "conv"), (VB.plot_bs73_hedging_convergence, "fig1"),
])
def test_plots_refuse_another_data_type(plot, bad, fig1_data, conv_data):
    with pytest.raises(ValueError, match=r"\bd\b"):
        plot(conv_data if bad == "conv" else fig1_data)
