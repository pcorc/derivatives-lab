"""Figure tests for ``dlab.viz.varswaps`` (Phase 5 contract §10; catalog VS.C16): need matplotlib.

Every ``plot_vs_*`` function draws its data object exactly: the artists carry the data's numbers,
checked artist by artist through their ``gid``; series use the shared categorical slots in fixed
order (``dlab.viz._style.PALETTE``) and reference lines neutral inks; the caption is the data
object's and is drawn once below the plot; the figure saves through
``dlab.viz.attribution.save_figure`` to ``tmp_path`` (never into ``docs/``); a wrong data type
raises ValueError naming the argument.

- F1 ``plot_vs_payoff``: payoff (slot 1), tangent (slot 2), the gap band, the strike point.
- F2 ``plot_vs_strip_weights``: weight bars (height 1/K², width ΔK), contribution bars, the
  per-strike dollar gamma lines with their ATM points, the aggregate lines and the e^{−rT} line.
- F3 ``plot_vs_gamma_pnl``: one step histogram (share of paths) and one E[acc] line per σ_real.
- F4 ``plot_vs_replication_error``: exact rms lines, Monte Carlo points, strip error, Richardson
  estimate and the slope-2 guide.

The data objects are built small for speed; their numbers are pinned against ``_p5_oracle`` in
``test_varswaps_plot_data.py`` (this file tests the drawing).

Sources: Phase 5 interface contract §10, §12.4; SPEC_variance_swaps §4 Figures 1-4;
specs/COMPONENT_CATALOG.md VS.C16; ERRATA VS-07, VS-11.
"""
from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
from matplotlib.colors import to_hex  # noqa: E402  (after importorskip)
from matplotlib.figure import Figure  # noqa: E402

import dlab.viz.varswaps as VV  # noqa: E402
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
        "f1": VV.vs_payoff_data(vol_grid=np.linspace(0.0, 50.0, 26)),
        "f2": VV.vs_strip_weights_data(strikes=np.arange(50.0, 205.0, 5.0)),
        "f3": VV.vs_gamma_pnl_data(n_paths=400, n_steps=13),
        "f4": VV.vs_replication_error_data(n_grid=(12, 52), dK_grid=(5.0, 2.5, 1.0), n_paths=100),
    }


PLOTS = {"f1": VV.plot_vs_payoff, "f2": VV.plot_vs_strip_weights, "f3": VV.plot_vs_gamma_pnl,
         "f4": VV.plot_vs_replication_error}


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
    assert len(cap) == 1, "the caption is drawn once, below the plot"
    assert _norm(next(iter(cap.values())).get_text()) == _norm(caption)


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_figure_saves_a_png_with_its_caption(data, key, tmp_path):
    fig = PLOTS[key](data[key])
    assert isinstance(fig, Figure)
    _check_caption(fig, data[key].caption)
    p = save_figure(fig, tmp_path / f"{key}.png")
    assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000


@pytest.mark.parametrize("key", sorted(PLOTS))
def test_every_plot_refuses_another_data_type(data, key):
    other = data["f1"] if key != "f1" else data["f2"]
    with pytest.raises(ValueError, match=r"\bd\b"):
        PLOTS[key](other)


def test_figure1_draws_payoff_tangent_gap_and_strike(data):
    d = data["f1"]
    fig = VV.plot_vs_payoff(d)
    lines = _by_gid(fig, "line:")
    x, y = _xy(lines["line:payoff"])
    assert_close(x, d.vol_grid, rtol=1e-15)
    assert_close(y, d.payoff, rtol=1e-15)
    assert_close(_xy(lines["line:tangent"])[1], d.tangent, rtol=1e-15)
    assert to_hex(lines["line:payoff"].get_color()) == PALETTE[0]
    assert to_hex(lines["line:tangent"].get_color()) == PALETTE[1]
    band = _by_gid(fig, "band:gap")["band:gap"]
    assert to_hex(band.get_facecolor()[0]) == INK["neutral"]
    px, py = _xy(_by_gid(fig, "point:K")["point:K"])
    assert_close(px, [d.strike_vol_pts], rtol=1e-15)
    assert_close(py, [0.0], atol=1e-300)
    assert "gap" in _by_gid(fig, "label:gap")["label:gap"].get_text()


def test_figure1_draws_into_a_given_axes_without_a_caption(data):
    fig0, ax = plt.subplots()
    fig = VV.plot_vs_payoff(data["f1"], ax=ax)
    assert fig is fig0 and not _by_gid(fig, "caption")


def test_figure2_draws_weights_contributions_gamma_and_aggregate(data):
    d = data["f2"]
    fig = VV.plot_vs_strip_weights(d)
    wb = _by_gid(fig, "bar:weight:")
    assert len(wb) == d.strikes.size
    heights = np.array([wb[f"bar:weight:{i}"].get_height() for i in range(d.strikes.size)])
    widths = np.array([wb[f"bar:weight:{i}"].get_width() for i in range(d.strikes.size)])
    assert_close(heights, d.weight_density, rtol=1e-15)
    assert_close(widths, d.dK, rtol=1e-15)
    assert_close(heights * widths, d.weights, rtol=1e-14)          # bar area = ΔK/K²
    assert to_hex(wb["bar:weight:0"].get_facecolor()) == PALETTE[0]
    cb = _by_gid(fig, "bar:contribution:")
    assert_close([cb[f"bar:contribution:{i}"].get_height() for i in range(d.strikes.size)],
                 d.contributions, rtol=1e-15)
    assert to_hex(cb["bar:contribution:0"].get_facecolor()) == PALETTE[1]
    for j in range(d.gamma_strikes.size):
        line = _by_gid(fig, f"line:gamma:{j}")[f"line:gamma:{j}"]
        assert_close(_xy(line)[0], d.gamma_spots, rtol=1e-15)
        assert_close(_xy(line)[1], d.dollar_gamma[j], rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[2 + j]
        pt = _by_gid(fig, f"point:gamma:{j}")[f"point:gamma:{j}"]
        assert_close(_xy(pt)[1], [d.atm_dollar_gamma[j]], rtol=1e-15)
        assert f"{d.atm_dollar_gamma[j]:.1f}" in _by_gid(fig, f"label:gamma:{j}")[
            f"label:gamma:{j}"].get_text()
    cont = _by_gid(fig, "line:aggregate:continuous")["line:aggregate:continuous"]
    disc = _by_gid(fig, "line:aggregate:discrete")["line:aggregate:discrete"]
    assert_close(_xy(cont)[1], d.aggregate_continuous, rtol=1e-15)
    assert_close(_xy(disc)[1], d.aggregate_discrete, rtol=1e-15)
    tgt = _by_gid(fig, "line:target")["line:target"]
    assert_close(_xy(tgt)[1], [d.aggregate_target, d.aggregate_target], rtol=1e-15)
    assert to_hex(tgt.get_color()) == INK["muted"]


def test_figure3_draws_one_histogram_and_one_benchmark_per_sigma(data):
    d = data["f3"]
    fig = VV.plot_vs_gamma_pnl(d)
    for i in range(d.sigma_reals.size):
        st = _by_gid(fig, f"hist:{i}")[f"hist:{i}"]
        values, edges = st.get_data()[0], st.get_data()[1]
        assert_close(values, d.counts[i] / d.n_paths, rtol=1e-15)
        assert_close(edges, d.bin_edges, rtol=1e-15)
        assert to_hex(st.get_edgecolor()) == PALETTE[i]
        line = _by_gid(fig, f"line:expected:{i}")[f"line:expected:{i}"]
        assert_close(_xy(line)[0], [d.expected_accumulator[i]] * 2, rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[i]


def test_figure4_draws_exact_lines_points_and_strip_error(data):
    d = data["f4"]
    fig = VV.plot_vs_replication_error(d)
    for key, ex, mc, slot in (("rv", d.exact_rms_vs_rv, d.rms_vs_rv, 0),
                              ("sigma2", d.exact_rms_vs_sigma2, d.rms_vs_sigma2, 1)):
        line = _by_gid(fig, f"line:exact:{key}")[f"line:exact:{key}"]
        assert_close(_xy(line)[0], d.dt, rtol=1e-15)
        assert_close(_xy(line)[1], ex, rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[slot]
        pts = _by_gid(fig, f"point:mc:{key}")[f"point:mc:{key}"]
        assert_close(_xy(pts)[1], mc, rtol=1e-15)
    se = _by_gid(fig, "line:strip_error")["line:strip_error"]
    assert_close(_xy(se)[0], d.dK_grid, rtol=1e-15)
    assert_close(_xy(se)[1], np.abs(d.strip_error), rtol=1e-15)
    rich = _by_gid(fig, "point:discretization")["point:discretization"]
    assert_close(_xy(rich)[1], np.abs(d.discretization_estimate), rtol=1e-15)
    ref = _by_gid(fig, "line:reference")["line:reference"]
    assert_close(_xy(ref)[1], d.strip_reference, rtol=1e-15)
    assert to_hex(ref.get_color()) == INK["muted"]
