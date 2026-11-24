"""Figure tests for ``dlab.viz.structures`` (Phase 4 contract §12; catalog DO.C18): need matplotlib.

Every ``plot_*`` function draws its data object exactly: the artists carry the data's numbers,
checked artist by artist through their ``gid`` (lines, points, bands, markers), applies the
shared style (``dlab.viz._style``: fixed categorical slots by engine identity, neutral inks for
reference lines and bands), shows the data object's caption, and saves through
``dlab.viz.attribution.save_figure`` to ``tmp_path`` (never into ``docs/``):

- F1 ``plot_binomial_convergence``: |CRR − BS| and |LR − BS| on a log scale, the n = 201 anchor,
  the SPEC §9 item 11 bound.
- F2 ``plot_dynamics_smiles``: one IV curve per engine and the ATM points.
- F3 ``plot_cost_curve``: Π(K), the budget line and the plug point (or "no plug").
- F4 ``plot_payoff``: the D7 and static fund-return curves, the 45° line, the buffer band, the cap
  line and the plateau labels with their values.
- F5 ``plot_mark_walk``: the expiry outcome, the current mark and today's point.
- F6 ``plot_engine_smiles``: one curve per model row, the buffer-put markers, the plug zone and
  each row's structure-strike IV dots.
- F7 ``plot_cap_curves``: the two panels and the base points.

The data objects are built on small grids for speed; their numbers are pinned against
``_p4_oracle`` in ``test_structures_plot_data.py`` (this file tests the drawing).

Sources: Phase 4 interface contract §12, §13.1; SPEC_DEFINED_OUTCOME_STRUCTURES §4 (F1-F7), §8
Phase 4; specs/COMPONENT_CATALOG.md DO.C18; ERRATA DO-04, DO-08, DO-13, DO-16.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
from matplotlib.colors import to_hex  # noqa: E402  (after importorskip)
from matplotlib.figure import Figure  # noqa: E402

import dlab.viz.structures as VS  # noqa: E402
from dlab.structures.definitions import SetStructure  # noqa: E402
from dlab.structures.sensitivity import compare_engines  # noqa: E402
from dlab.tests import _p4_oracle as O  # noqa: E402
from dlab.tests import _p4_structures as P  # noqa: E402
from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.viz._style import INK, PALETTE  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
M = O.MOCK
F1_PARAMS = {k: O.F1[k] for k in ("S", "K", "T", "r", "q", "sigma")}
F2_PARAMS = {**{k: O.F2[k] for k in ("S", "K", "T", "r", "q")}, "bs": dict(O.F2["bs"]),
             "merton": dict(O.F2["merton"]), "heston": dict(O.F2["heston"])}


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data():
    """One data object per figure (small grids; values are pinned in the plot-data tests)."""
    terms, pricers = P.ticket_a_mock(), P.t1_pricers()
    models = {k: pricers[k] for k in ("bs_flat", "bs_skew", "merton", "heston")}
    tb = P.ticket_b()
    return {
        "f1": VS.binomial_convergence_data(params=F1_PARAMS, steps=(11, 51, 101, 201, 301)),
        "f2": VS.dynamics_smile_data(params=F2_PARAMS, ratios=(0.8, 0.9, 1.0, 1.1, 1.2)),
        "f3": VS.cost_curve_data(terms, pricers["bs_skew"], ratios=np.linspace(1.02, 1.5, 49)),
        "f4": VS.payoff_figure_data(SetStructure.from_terms(terms, O.T1["bs_skew"]["plug"]),
                                    pricing_rate=M["r"], n=81),
        "f5": VS.mark_walk_data(tb, P.f5_pricer(), valuation=P.F5_VALUATION,
                                spots=np.linspace(0.7, 1.3, 61) * tb.reference),
        "f6": VS.engine_smile_data(compare_engines(terms, models,
                                                   smile_strikes=np.linspace(0.7, 1.3, 13)
                                                   * M["spot"])),
        "f7": VS.cap_curve_panels(terms, pricers["bs_skew"].marks, spot=M["spot"], r=M["r"],
                                  q=M["q"], T=M["T"], atm_grid=(0.10, 0.13, 0.16, 0.20, 0.25),
                                  slope_grid=(0.0, 0.25, 0.55, 1.0)),
    }


PLOTS = {"f1": VS.plot_binomial_convergence, "f2": VS.plot_dynamics_smiles,
         "f3": VS.plot_cost_curve, "f4": VS.plot_payoff, "f5": VS.plot_mark_walk,
         "f6": VS.plot_engine_smiles, "f7": VS.plot_cap_curves}
FILES = {"f1": "f1_binomial_convergence.png", "f2": "f2_three_dynamics_iv.png",
         "f3": "f3_cost_vs_plug.png", "f4": "f4_defined_outcome_payoff.png",
         "f5": "f5_mark_walks_down.png", "f6": "f6_engine_smiles.png", "f7": "f7_cap_curves.png"}


def _by_gid(fig, prefix):
    """{gid: artist} of every artist in ``fig`` whose gid starts with ``prefix``."""
    out = {}
    for a in fig.findobj(lambda x: isinstance(x.get_gid(), str) and x.get_gid().startswith(prefix)):
        out[a.get_gid()] = a
    return out


def _xy(line):
    return np.asarray(line.get_xdata(), dtype=float), np.asarray(line.get_ydata(), dtype=float)


def _span_x(patch):
    """The data-x extent of an axvspan (a Rectangle in matplotlib >= 3.9, a Polygon before)."""
    if hasattr(patch, "get_width"):
        return patch.get_x(), patch.get_x() + patch.get_width()
    xy = np.asarray(patch.get_xy(), dtype=float)
    return float(xy[:, 0].min()), float(xy[:, 0].max())


def _norm(text):
    return " ".join(str(text).split())


def _check_caption(fig, caption):
    cap = _by_gid(fig, "caption")
    assert len(cap) == 1, "the caption is drawn once, below the plot"
    assert _norm(next(iter(cap.values())).get_text()) == _norm(caption)


@pytest.mark.parametrize("key", list(PLOTS))
def test_every_figure_saves_a_png_with_its_caption(key, data, tmp_path):
    fig = PLOTS[key](data[key])
    assert isinstance(fig, Figure)
    _check_caption(fig, data[key].caption)
    path = save_figure(fig, tmp_path / FILES[key])
    assert path.is_file() and path.parent == tmp_path.resolve()
    assert path.read_bytes()[:8] == PNG_MAGIC and path.stat().st_size > 10_000


def test_plot_binomial_convergence_draws_errors_anchor_and_bound(data):
    d = data["f1"]
    fig = VS.plot_binomial_convergence(d)
    lines = _by_gid(fig, "line:")
    for key, err, color in (("crr", d.crr_error, PALETTE[0]), ("lr", d.lr_error, PALETTE[1])):
        x, y = _xy(lines[f"line:{key}"])
        assert_close(x, d.steps.astype(float), rtol=1e-15)
        assert_close(y, np.abs(err), rtol=1e-15)
        assert to_hex(lines[f"line:{key}"].get_color()) == color
    assert_close(_xy(lines["line:bound"])[1], [d.anchor_bound] * 2, rtol=1e-15)
    pts = _by_gid(fig, "point:anchor:")
    assert_close(_xy(pts["point:anchor:lr"])[1], [abs(d.lr_error_at_anchor)], rtol=1e-15)
    assert_close(_xy(pts["point:anchor:crr"])[0], [201.0], rtol=1e-15)
    assert fig.axes[0].get_yscale() == "log"
    assert "7.4067e-6" in _by_gid(fig, "label:anchor")["label:anchor"].get_text()


def test_plot_dynamics_smiles_one_curve_per_engine(data):
    d = data["f2"]
    fig = VS.plot_dynamics_smiles(d)
    lines = _by_gid(fig, "line:")
    for slot, s in enumerate(("bs", "merton", "heston")):
        x, y = _xy(lines[f"line:{s}"])
        assert_close(x, d.ratios, rtol=1e-15)
        assert_close(y, d.iv[s], rtol=1e-15)
        assert to_hex(lines[f"line:{s}"].get_color()) == PALETTE[slot]
        p = _xy(_by_gid(fig, f"point:atm:{s}")[f"point:atm:{s}"])
        assert_close([p[0][0], p[1][0]], [d.atm_strike / d.S, d.atm_iv[s]], rtol=1e-15)
        assert f"label:{s}" in _by_gid(fig, "label:")              # direct label per curve


def test_plot_cost_curve_draws_the_curve_budget_and_plug(data):
    d = data["f3"]
    fig = VS.plot_cost_curve(d)
    lines = _by_gid(fig, "line:")
    x, y = _xy(lines["line:cost"])
    assert_close(x, d.ratios, rtol=1e-15)
    assert_close(y, d.cost, rtol=1e-15)
    assert_close(_xy(lines["line:budget"])[1], [d.budget] * 2, rtol=1e-15)
    px, py = _xy(_by_gid(fig, "point:plug")["point:plug"])
    assert_close([px[0], py[0]], [d.plug_ratio, d.cost_at_plug], rtol=1e-15)
    label = _by_gid(fig, "label:plug")["label:plug"].get_text()
    assert f"{d.cap_vs_level:.4%}" in label and "15.6756%" in label


def test_plot_cost_curve_says_no_plug_after_a_failed_solve():
    terms = dataclasses.replace(P.ticket_a_mock(), multiplier=1.01)
    d = VS.cost_curve_data(terms, P.t1_pricers()["bs_skew"], ratios=(1.02, 1.2, 1.5))
    fig = VS.plot_cost_curve(d)
    assert not _by_gid(fig, "point:plug")
    assert "no plug" in _by_gid(fig, "label:plug")["label:plug"].get_text()


def test_plot_payoff_draws_both_sleeves_band_cap_and_plateaus(data):
    d = data["f4"]
    fig = VS.plot_payoff(d)
    lines = _by_gid(fig, "line:")
    for s, slot in (("d7", 0), ("static", 1)):
        x, y = _xy(lines[f"line:{s}"])
        assert_close(x, d.spot_return, rtol=1e-15, atol=1e-16)
        assert_close(y, getattr(d, f"fund_return_{s}"), rtol=1e-15, atol=1e-16)
        assert to_hex(lines[f"line:{s}"].get_color()) == PALETTE[slot]
    assert lines["line:static"].get_linestyle() != lines["line:d7"].get_linestyle()  # dashed
    sx, sy = _xy(lines["line:spy"])
    assert_close(sx, sy, rtol=1e-15)                                     # the 45° line
    assert_close(_xy(lines["line:cap"])[0], [d.cap_return] * 2, rtol=1e-15)
    band = _by_gid(fig, "band:buffer")["band:buffer"]
    assert_close(_span_x(band), d.buffer_band, atol=1e-15)
    assert to_hex(band.get_facecolor()) == INK["neutral"]
    labels = _by_gid(fig, "label:plateau:")
    for key in ("upside", "buffer", "shift_below_buffer_end"):
        assert f"{d.plateaus['d7'][key]:+.4%}" in labels[f"label:plateau:{key}"].get_text()


def test_plot_mark_walk_draws_outcome_mark_and_today(data):
    d = data["f5"]
    fig = VS.plot_mark_walk(d)
    lines = _by_gid(fig, "line:")
    x, y = _xy(lines["line:payoff"])
    assert_close(x, d.payoff_spot_return, rtol=1e-15, atol=1e-16)
    assert_close(y, d.payoff_return, rtol=1e-15, atol=1e-16)
    x, y = _xy(lines["line:mark"])
    assert_close(x, d.spot_return, rtol=1e-15, atol=1e-16)
    assert_close(y, d.fund_return, rtol=1e-15, atol=1e-16)
    assert to_hex(lines["line:payoff"].get_color()) == PALETTE[0]
    assert to_hex(lines["line:mark"].get_color()) == PALETTE[1]
    tx, ty = _xy(_by_gid(fig, "point:today")["point:today"])
    assert_close([tx[0], ty[0]], [d.today_spot_return, d.today_return], rtol=1e-15)
    assert_close(_span_x(_by_gid(fig, "band:buffer")["band:buffer"]), d.buffer_band, atol=1e-15)
    assert "745.38" in _by_gid(fig, "label:today")["label:today"].get_text()


def test_plot_engine_smiles_colour_follows_the_engine(data):
    d = data["f6"]
    fig = VS.plot_engine_smiles(d)
    lines = _by_gid(fig, "line:")
    slot = {"bs_flat": 0, "merton": 1, "heston": 2, "bs_skew": 3}
    for s in d.series:
        x, y = _xy(lines[f"line:{s}"])
        assert_close(x, d.ratios, rtol=1e-15)
        assert_close(y, d.iv[s], rtol=1e-15)
        assert to_hex(lines[f"line:{s}"].get_color()) == PALETTE[slot[s]]
        for key in ("K_a", "K_b", "K_plug"):
            px, py = _xy(_by_gid(fig, f"point:{s}:{key}")[f"point:{s}:{key}"])
            assert_close([px[0], py[0]], [d.structure_strikes[s][key] / d.reference,
                                          d.structure_iv[s][key]], rtol=1e-15)
    for i, key in enumerate(("K_b", "K_a")):
        mx = _xy(_by_gid(fig, f"marker:put:{key}")[f"marker:put:{key}"])[0]
        assert_close(mx, [d.put_ratios[i]] * 2, rtol=1e-15)
    assert_close(_span_x(_by_gid(fig, "band:plug_zone")["band:plug_zone"]), d.plug_zone,
                 rtol=1e-15)


def test_plot_cap_curves_draws_two_panels_and_the_base(data):
    d = data["f7"]
    fig = VS.plot_cap_curves(d)
    lines = _by_gid(fig, "line:")
    for key in ("atm", "slope"):
        x, y = _xy(lines[f"line:{key}"])
        assert_close(x, getattr(d, f"{key}_grid"), rtol=1e-15)
        assert_close(y, getattr(d, f"{key}_cap"), rtol=1e-15)
        bx, by = _xy(_by_gid(fig, f"point:base:{key}")[f"point:base:{key}"])
        assert_close(by, [d.base_cap], rtol=1e-15)
    assert_close(_xy(_by_gid(fig, "point:base:atm")["point:base:atm"])[0], [d.base_atm],
                 rtol=1e-15)
    assert len([a for a in fig.axes if a.lines]) == 2
    _check_caption(fig, d.caption)


@pytest.mark.parametrize("key", [k for k in PLOTS if k != "f7"])
def test_plots_draw_into_a_given_axes_without_a_caption(key, data):
    fig0, ax = plt.subplots()
    fig = PLOTS[key](data[key], ax=ax)
    assert fig is fig0
    assert not _by_gid(fig, "caption")
    assert _by_gid(fig, "line:")


@pytest.mark.parametrize("key", list(PLOTS))
def test_plots_reject_other_data(key, data):
    other = data["f1"] if key != "f1" else data["f2"]
    with pytest.raises(ValueError, match="d must be"):
        PLOTS[key](other)


def test_engine_colours_never_cycle():
    with pytest.raises(ValueError, match="never cycled"):
        VS._engine_colors({}, [f"s{i}" for i in range(len(PALETTE) + 1)])
    colors = VS._engine_colors({"a": "heston", "b": "other", "c": "bs_flat"}, ["a", "b", "c"])
    assert colors == {"a": PALETTE[2], "c": PALETTE[0], "b": PALETTE[1]}
