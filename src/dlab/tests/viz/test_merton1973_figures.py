"""Figure tests for ``dlab.viz.merton1973`` (Phase 5 contract §10; catalog ME.C20): need matplotlib.

Every ``plot_me73_*`` function draws its data object exactly (artists checked through their
``gid``): Figure 1 the Eq. 21 curves per τ (slots in τ order), the τ = 0 payoff and τ = ∞ line S
in neutral inks and the dashed floors in each τ's hue; Figure 2 the Eq. 46 curve, the lines S,
S − d/r (dashed) and S − E with the intercepts d/r and E marked; Figure 3 the CRR curves per τ
and the Eq. 52 perpetual (slots in order, perpetual last), the exercise value, C* and the
engine's boundary markers; Figure 4 the Eq. 57 curve, the lines S and S − E and the barrier
point. Captions are the data objects' (drawn once); figures save to ``tmp_path``; a wrong data
type raises ValueError naming ``d``.

The data objects are built small for speed; their numbers are pinned against ``_p5_oracle`` in
``test_merton1973_plot_data.py`` (this file tests the drawing).

Sources: Phase 5 interface contract §10, §12.4; SPEC_MERTON_1973 §4 Figures 1-4;
specs/COMPONENT_CATALOG.md ME.C20.
"""
from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
from matplotlib.colors import to_hex  # noqa: E402  (after importorskip)
from matplotlib.figure import Figure  # noqa: E402

import dlab.viz.merton1973 as VM  # noqa: E402
from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.viz._style import INK, PALETTE  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data():
    return {
        "f1": VM.me73_figure1_data(S=np.linspace(0.0, 250.0, 51)),
        "f2": VM.me73_figure2_data(S=np.linspace(4.0, 400.0, 100)),
        "f3": VM.me73_figure3_data(steps=100, S=np.linspace(0.0, 250.0, 11)),
        "f4": VM.me73_figure4_data(S=np.linspace(70.0, 400.0, 67)),
    }


PLOTS = {"f1": VM.plot_me73_figure1, "f2": VM.plot_me73_figure2, "f3": VM.plot_me73_figure3,
         "f4": VM.plot_me73_figure4}


def _by_gid(fig, prefix):
    out = {}
    for a in fig.findobj(lambda x: isinstance(x.get_gid(), str) and x.get_gid().startswith(prefix)):
        out[a.get_gid()] = a
    return out


def _xy(line):
    return np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)


def _norm(text):
    return " ".join(str(text).split())


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_figure_saves_a_png_with_its_caption(data, key, tmp_path):
    fig = PLOTS[key](data[key])
    assert isinstance(fig, Figure)
    cap = _by_gid(fig, "caption")
    assert len(cap) == 1
    assert _norm(next(iter(cap.values())).get_text()) == _norm(data[key].caption)
    p = save_figure(fig, tmp_path / f"{key}.png")
    assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_plot_refuses_another_data_type(data, key):
    other = data["f1"] if key != "f1" else data["f2"]
    with pytest.raises(ValueError, match=r"\bd\b"):
        PLOTS[key](other)


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_plot_draws_into_a_given_axes(data, key):
    fig0, ax = plt.subplots()
    fig = PLOTS[key](data[key], ax=ax)
    assert fig is fig0 and not _by_gid(fig, "caption")


def test_figure1_draws_curves_floors_payoff_and_cap(data):
    d = data["f1"]
    fig = VM.plot_me73_figure1(d)
    for j in range(d.taus.size):
        line = _by_gid(fig, f"line:warrant:{j}")[f"line:warrant:{j}"]
        assert_close(_xy(line)[1], d.warrant[j], rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[j]
        floor = _by_gid(fig, f"line:floor:{j}")[f"line:floor:{j}"]
        assert_close(_xy(floor)[1], d.floors[j], rtol=1e-15)
        assert to_hex(floor.get_color()) == PALETTE[j] and floor.get_linestyle() != "-"
    assert_close(_xy(_by_gid(fig, "line:payoff")["line:payoff"])[1], d.payoff, rtol=1e-15)
    perp = _by_gid(fig, "line:perpetual")["line:perpetual"]
    assert_close(_xy(perp)[1], d.perpetual, rtol=1e-15)
    assert to_hex(perp.get_color()) == INK["muted"]


def test_figure2_draws_eq46_asymptote_and_intercepts(data):
    d = data["f2"]
    fig = VM.plot_me73_figure2(d)
    w = _by_gid(fig, "line:warrant")["line:warrant"]
    assert_close(_xy(w)[0], d.S, rtol=1e-15)
    assert_close(_xy(w)[1], d.warrant, rtol=1e-15, atol=1e-300)
    assert to_hex(w.get_color()) == PALETTE[0]
    asym = _by_gid(fig, "line:asymptote")["line:asymptote"]
    assert_close(_xy(asym)[1], d.asymptote, rtol=1e-15, atol=1e-12)
    assert asym.get_linestyle() != "-"
    assert_close(_xy(_by_gid(fig, "line:exercise")["line:exercise"])[1], d.exercise_line,
                 rtol=1e-15, atol=1e-12)
    assert_close(_xy(_by_gid(fig, "point:d_over_r")["point:d_over_r"])[0], [d.d_over_r], rtol=1e-15)
    assert_close(_xy(_by_gid(fig, "point:E")["point:E"])[0], [d.K], rtol=1e-15)
    assert "d/r = 60" in _by_gid(fig, "label:point:d_over_r")["label:point:d_over_r"].get_text()


def test_figure3_draws_crr_curves_perpetual_and_boundary_markers(data):
    d = data["f3"]
    fig = VM.plot_me73_figure3(d)
    m = d.taus.size
    for j in range(m):
        line = _by_gid(fig, f"line:finite:{j}")[f"line:finite:{j}"]
        assert_close(_xy(line)[1], d.finite[j], rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[j]
        mk = _by_gid(fig, f"point:boundary:{j}")[f"point:boundary:{j}"]
        assert_close(_xy(mk)[0], [d.boundary[j]], rtol=1e-15)
        assert_close(_xy(mk)[1], [d.boundary_value[j]], rtol=1e-15)
        assert f"{d.boundary[j]:.2f}" in _by_gid(fig, f"label:boundary:{j}")[
            f"label:boundary:{j}"].get_text()
    perp = _by_gid(fig, "line:perpetual")["line:perpetual"]
    assert_close(_xy(perp)[1], d.perpetual, rtol=1e-15)
    assert to_hex(perp.get_color()) == PALETTE[m]
    cs = _by_gid(fig, "point:C_star")["point:C_star"]
    assert_close(_xy(cs)[0], [d.C_star], rtol=1e-15)
    assert_close(_xy(cs)[1], [d.K - d.C_star], rtol=1e-15)
    assert_close(_xy(_by_gid(fig, "line:intrinsic")["line:intrinsic"])[1], d.intrinsic, rtol=1e-15)


def test_figure4_draws_eq57_lines_and_barrier(data):
    d = data["f4"]
    fig = VM.plot_me73_figure4(d)
    f = _by_gid(fig, "line:down_and_out")["line:down_and_out"]
    assert_close(_xy(f)[1], d.down_and_out, rtol=1e-15, atol=1e-300)
    assert to_hex(f.get_color()) == PALETTE[0]
    assert_close(_xy(_by_gid(fig, "line:S")["line:S"])[1], d.line_S, rtol=1e-15)
    assert_close(_xy(_by_gid(fig, "point:barrier")["point:barrier"])[0], [d.barrier], rtol=1e-15)
