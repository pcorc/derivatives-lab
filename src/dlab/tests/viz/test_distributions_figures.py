"""Figure tests for ``dlab.viz.distributions`` (Phase 6 contract §4.5; D1-D4): need matplotlib.

Every ``plot_law_*`` function draws its data object exactly (artists found through their ``gid``):
D1 one density line per law (linear, or log-y with non-positive values not drawn); D2 the
difference and ratio panels (log y) with the zero / one lines and the forward marked; D3 one
smile line per law against k; D4 six panels (Δ, Γ, scale-vega, vanna, volga, charm). The Normal
law (the Black-Scholes reference) is dashed in secondary ink, the other laws take the categorical
slots in fixed order with the same hue in every figure; legends show "Q-model:law:<name>"
(SPEC_GREEKS §8 Phase 1 "legend shows measure label"); captions are the data objects' (drawn
once); figures render headless (Agg) and save to ``tmp_path``; a wrong data type raises
ValueError naming ``d``.

The data objects are built on small grids for speed; their numbers are pinned against
``_p6_oracle`` in ``test_distributions_plot_data.py`` (this file tests the drawing).

Sources: Phase 6 interface contract §4.5, §13.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §4.5
(D1-D4), §8 Phase 1; specs/COMPONENT_CATALOG.md GV.C15.
"""
from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
from matplotlib.colors import to_hex  # noqa: E402  (after importorskip)
from matplotlib.figure import Figure  # noqa: E402

import dlab.viz.distributions as VD  # noqa: E402
from dlab.distributions.laws import TruncatedStudentT  # noqa: E402
from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.viz._style import INK, PALETTE  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NAMES = ("normal", "laplace", "t_trunc", "poisson_normal_mixture")


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data():
    return {
        "d1": VD.law_density_data(points=81),
        "d2": VD.law_price_diff_data(K=np.linspace(60.0, 160.0, 21)),
        "d3": VD.law_smile_data(K=100.0 * np.exp(np.linspace(-0.4, 0.4, 17))),
        "d4": VD.law_greek_profile_data(S=np.linspace(70.0, 130.0, 7)),
    }


PLOTS = {"d1": VD.plot_law_densities, "d2": VD.plot_law_price_diff, "d3": VD.plot_law_smiles,
         "d4": VD.plot_law_greek_profiles}


def _by_gid(fig, prefix):
    out = {}
    for a in fig.findobj(lambda x: isinstance(x.get_gid(), str) and x.get_gid().startswith(prefix)):
        out.setdefault(a.get_gid(), []).append(a)
    return out


def _one(fig, gid):
    found = _by_gid(fig, gid).get(gid, [])
    assert len(found) == 1, (gid, len(found))
    return found[0]


def _xy(line):
    return np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)


def _norm(text):
    return " ".join(str(text).split())


def _expected_colors(names):
    slot = iter(PALETTE)
    return [INK["secondary"] if n == "normal" else next(slot) for n in names]


def _legend_texts(fig):
    out = []
    for leg in fig.findobj(matplotlib.legend.Legend):
        out += [t.get_text() for t in leg.get_texts()]
    return out


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_figure_saves_a_png_with_its_caption(data, key, tmp_path):
    fig = PLOTS[key](data[key])
    assert isinstance(fig, Figure)
    cap = _by_gid(fig, "caption")
    assert len(cap) == 1 and len(cap["caption"]) == 1
    assert _norm(cap["caption"][0].get_text()) == _norm(data[key].caption)
    assert "common σ (variance-matched)" in _norm(cap["caption"][0].get_text())
    p = save_figure(fig, tmp_path / f"{key}.png")
    assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_legend_shows_the_measure_labels(data, key):
    fig = PLOTS[key](data[key])
    texts = _legend_texts(fig)
    for name in NAMES:
        assert sum(t.endswith(f": Q-model:law:{name}") for t in texts) == 1, (name, texts)
    assert list(texts) == list(data[key].legend_labels)


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_plot_refuses_another_data_type(data, key):
    other = data["d1"] if key != "d1" else data["d2"]
    with pytest.raises(ValueError, match=r"\bd\b"):
        PLOTS[key](other)


@pytest.mark.parametrize("key,plot", [("d1", VD.plot_law_densities), ("d3", VD.plot_law_smiles)])
def test_single_panel_plots_draw_into_a_given_axes(data, key, plot):
    fig0, ax = plt.subplots()
    fig = plot(data[key], ax=ax)
    assert fig is fig0 and not _by_gid(fig, "caption")
    assert len(_by_gid(fig, "line:")) == len(NAMES)


def _check_rows(fig, kind, x, rows, names, *, mask=False):
    colors = _expected_colors(names)
    for j, row in enumerate(rows):
        line = _one(fig, f"line:{kind}:{j}")
        lx, ly = _xy(line)
        assert_close(lx, x, rtol=1e-15)
        want = np.where(row > 0.0, row, np.nan) if mask else row
        fin = np.isfinite(want)
        assert (np.isfinite(ly) == fin).all()
        assert_close(ly[fin], want[fin], rtol=1e-15, atol=1e-300)
        assert to_hex(line.get_color()) == colors[j]
        if names[j] == "normal":
            assert line.get_linestyle() != "-"
        else:
            assert line.get_linestyle() == "-"


def test_d1_draws_one_density_per_law_linear_and_log(data):
    d = data["d1"]
    fig = VD.plot_law_densities(d)
    _check_rows(fig, "density", d.x, d.density, d.law_names)
    ax = _one(fig, "line:density:0").axes
    assert ax.get_yscale() == "linear"
    figl = VD.plot_law_densities(d, log_y=True)
    _check_rows(figl, "density", d.x, d.density, d.law_names, mask=True)
    assert _one(figl, "line:density:0").axes.get_yscale() == "log"
    with pytest.raises(ValueError, match="log_y"):
        VD.plot_law_densities(d, log_y="yes")


def test_d2_draws_difference_and_log_ratio_panels(data):
    d = data["d2"]
    fig = VD.plot_law_price_diff(d)
    _check_rows(fig, "diff", d.strikes, d.price_diff, d.law_names)
    _check_rows(fig, "ratio", d.strikes, d.price_ratio, d.law_names, mask=True)
    top = _one(fig, "line:diff:0").axes
    bottom = _one(fig, "line:ratio:0").axes
    assert top is not bottom and bottom.get_yscale() == "log" and top.get_yscale() == "linear"
    assert f"F = {d.forward:.4g}" in _one(fig, "label:forward").get_text()
    # the Normal (Black-Scholes) row is the zero line of the difference panel
    assert np.max(np.abs(_xy(_one(fig, "line:diff:0"))[1])) <= 1e-12 * d.S


def test_d3_draws_one_smile_per_law_and_the_flat_normal(data):
    d = data["d3"]
    fig = VD.plot_law_smiles(d)
    _check_rows(fig, "iv", d.k, d.iv, d.law_names)
    ly = _xy(_one(fig, "line:iv:0"))[1]
    assert np.all(np.abs(ly - d.sigma) <= 1e-10)
    assert f"σ = {d.sigma:g}" in _one(fig, "line:iv:0").axes.get_title(loc="left")


def test_d4_draws_six_greek_panels(data):
    d = data["d4"]
    fig = VD.plot_law_greek_profiles(d)
    axes = set()
    for g in d.greek_names:
        _check_rows(fig, g, d.S, getattr(d, g), d.law_names)
        axes.add(_one(fig, f"line:{g}:0").axes)
    assert len(axes) == 6


def test_hues_are_fixed_per_law_across_figures(data):
    figs = [PLOTS[k](data[k]) for k in sorted(PLOTS)]
    kinds = {"d1": "density", "d2": "diff", "d3": "iv", "d4": "delta"}
    for j in range(len(NAMES)):
        hues = {to_hex(_one(f, f"line:{kinds[k]}:{j}").get_color())
                for f, k in zip(figs, sorted(PLOTS))}
        assert len(hues) == 1, (NAMES[j], hues)


def test_too_many_laws_to_colour_raise():
    laws = [TruncatedStudentT(nu=nu) for nu in np.linspace(2.5, 30.0, len(PALETTE) + 1)]
    d = VD.law_density_data(laws=laws, points=5)
    with pytest.raises(ValueError, match="never cycled"):
        VD.plot_law_densities(d)
