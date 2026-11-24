"""Figure tests for ``dlab.viz.attribution`` (contract §11; catalog GP.C18): need matplotlib ([plot]).

Every plot function draws its data object exactly (the artists carry the data's numbers, checked
artist by artist through their ``gid``), applies the shared style (``dlab.viz._style``), shows the
data object's caption, and saves through ``save_figure`` to ``tmp_path``:

- F3 ``plot_sign_table``: one cell per grid cell and Greek with the computed sign glyph and its
  sign colour, atypical cells outlined, the SPEC §4.3 counterexample cells drawn, "n/a" for
  non-finite cells.
- F4 ``plot_value_curve``: the value curve, the σ → 0 bound, one tangent per marked point (slope Δ),
  the three F4 labels, and Δ / Γ panels (on request).
- F5 ``plot_waterfall``: floating bars from the running total, the residual bar, the total bar from
  zero; every bar carries its value and name (contrast-relief rule); with a missing (NaN) component
  every finite bar is drawn from zero and the missing ones say "n/a".
- ``plot_taylor_error_heatmap``: the GridResult error surface (or the relative error), NaN cells
  shown as "n/a", a symmetric diverging scale. The axis labels name the shock of their row / column
  (spot bottom to top, vol in vol points of 0.01): the cell under the labels "−10.0%" and "0" holds
  the error at that shock, checked against the independent closed form ``tests/_p3_oracle.py``
  (Level B Taylor terms from its Δ, Γ, ν, vanna and volga), on the square default grid and on a
  non-square one (so a transpose or a reversed axis cannot pass by symmetry). The relative mode
  hides cells at or below the 1e-12·max|P&L| floor (review R5-1, R5-9).
- ``save_figure``: creates the directory, refuses unknown formats and non-figures.

Sources: Phase 3 interface contract §11, §12.1; SPEC_GREEK_PNL_ATTRIBUTION §4.3–§4.5, §8 Phase 4
("every chart regenerates from code and fixtures"; "charts that rest on assumed parameters say so in
the caption"); specs/COMPONENT_CATALOG.md GP.C18.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
from matplotlib.colors import to_hex  # noqa: E402  (after importorskip)
from matplotlib.figure import Figure  # noqa: E402

import dlab.viz._style as St  # noqa: E402
import dlab.viz.attribution as VA  # noqa: E402
from dlab.attribution.report import attribute  # noqa: E402
from dlab.attribution.result import RESULT_UNITS, AttributionConfig, AttributionResult  # noqa: E402
from dlab.attribution.taylor import TRUNCATION  # noqa: E402
from dlab.core.daycount import DAYS_PER_YEAR  # noqa: E402
from dlab.exposure.scenarios import revalue_grid, revalue_scenarios  # noqa: E402
from dlab.tests import _p3_books as B  # noqa: E402
from dlab.tests import _p3_oracle as O  # noqa: E402
from dlab.tests._helpers import assert_close  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def four_leg():
    s0, s1 = B.four_leg_snapshots()
    return attribute(B.four_leg_book(B.T_THU), s0, s1, config=AttributionConfig(cross_check=("shapley", "full")))


@pytest.fixture(scope="module")
def grid():
    s0, _ = B.four_leg_snapshots()
    return revalue_grid(B.four_leg_book(B.T_THU), s0)


def _by_gid(fig, prefix):
    """{gid: artist} of every artist in ``fig`` whose gid starts with ``prefix``."""
    out = {}
    for a in fig.findobj(lambda x: isinstance(x.get_gid(), str) and x.get_gid().startswith(prefix)):
        out[a.get_gid()] = a
    return out


def _texts(fig):
    """Every text of the figure, with the caption's wrapping line breaks undone."""
    return [t.get_text().replace("\n", " ") for t in fig.findobj(matplotlib.text.Text)]


def _saved(tmp_path, fig, name):
    path = VA.save_figure(fig, tmp_path / "out" / name)
    assert path == (tmp_path / "out" / name).resolve() and path.is_file()
    head = path.read_bytes()[:8]
    assert head == PNG_MAGIC and path.stat().st_size > 10_000
    return path


def _no_missing_glyph_warnings(record):
    bad = [str(w.message) for w in record if "glyph" in str(w.message).lower()]
    assert not bad, bad


def _oracle_four_leg_error(ds, dv, sign=1.0):
    """Level B Taylor error (full − Taylor, currency, N applied) of the four-leg structure plus
    100 shares at Thursday's state for a relative spot shock ``ds`` and an absolute vol shock
    ``dv`` (horizon 0), from the independent closed form ``_p3_oracle``. The shares' P&L is exactly
    their Δ term, so they add no error. ``sign=-1`` is the short (sign-flipped) structure."""
    st = B.FOUR_LEG_T0
    S, sig, r, q = st["S"], st["sigma"], st["r"], st["q"]
    tau = 1.0                                           # FOUR_LEG_EXPIRY is one year after T_THU
    total = []
    for _, _, right, K, contracts in B.FOUR_LEG_LEGS:
        g = O.greeks(S, K, tau, r, sig, q, right)
        dS = S * ds
        full = O.price(S + dS, K, tau, r, sig + dv, q, right) - g["value"]
        taylor = (g["delta"] * dS + 0.5 * g["gamma"] * dS ** 2 + g["vega"] * dv
                  + g["vanna"] * dS * dv + 0.5 * g["volga"] * dv ** 2)
        total.append(sign * contracts * 100.0 * (full - taylor))
    return math.fsum(total)


def _tick_texts(fig, ax):
    fig.canvas.draw()
    return ([t.get_text() for t in ax.get_yticklabels()], [t.get_text() for t in ax.get_xticklabels()])


# --------------------------------------------------------------------------------------------- #
# F3 sign table
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("right", ["call", "put"])
def test_plot_sign_table_draws_every_cell(tmp_path, right):
    t = VA.sign_table_data(right=right)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = VA.plot_sign_table(t)
    _no_missing_glyph_warnings(rec)
    assert isinstance(fig, Figure)
    cells = _by_gid(fig, "cell:")
    m, n = t.moneyness.size, t.maturities.size
    assert len(cells) == 4 * m * n
    glyphs = _by_gid(fig, "glyph:")
    for g in t.greeks:
        sym = t.symbols(g)
        for i in range(m):
            for j in range(n):
                cell = cells[f"cell:{g}:{i}:{j}"]
                assert to_hex(cell.get_facecolor()) == St.SIGN_COLORS[sym[i, j]]
                assert glyphs[f"glyph:{g}:{i}:{j}"].get_text() == sym[i, j]
                outlined = cell.get_linewidth() > 1.5
                assert outlined == bool(t.atypical[g][i, j]), (g, i, j)
    n_outlined = sum(c.get_linewidth() > 1.5 for c in cells.values())
    assert n_outlined == t.n_atypical == (5 if right == "put" else 0)
    # counterexample cells: one per Greek, θ outlined (atypical) in both
    ce = _by_gid(fig, "counterexample:")
    assert len(ce) == 2 * 4
    for k, cell in enumerate(t.counterexamples):
        for g in t.greeks:
            patch = ce[f"counterexample:{k}:{g}"]
            assert (patch.get_linewidth() > 1.5) == (g in cell.atypical)
    texts = " ".join(_texts(fig))
    assert "deep-ITM call" in texts and "deep-ITM put" in texts
    assert t.caption[:60] in texts.replace("\n", " ")
    assert to_hex(fig.get_facecolor()) == St.INK["surface"]
    _saved(tmp_path, fig, f"f3_{right}.png")


def test_plot_sign_table_non_finite_cells_say_na():
    t = VA.sign_table_data(moneyness=(1.0,), maturities=(0.5,), counterexamples=False)
    signs = dict(t.signs)
    signs["gamma"] = np.full((1, 1), np.nan)
    values = dict(t.values)
    values["gamma"] = np.full((1, 1), np.nan)
    import dataclasses
    bad = dataclasses.replace(t, signs=signs, values=values,
                              atypical={g: np.zeros((1, 1), bool) for g in t.greeks})
    fig = VA.plot_sign_table(bad)
    glyphs = _by_gid(fig, "glyph:")
    assert glyphs["glyph:gamma:0:0"].get_text() == St.MISSING_SYMBOL
    cell = _by_gid(fig, "cell:")["cell:gamma:0:0"]
    assert cell.get_hatch()
    assert not _by_gid(fig, "counterexample:")


def test_plot_sign_table_into_a_given_axes():
    fig, ax = plt.subplots()
    out = VA.plot_sign_table(VA.sign_table_data(), ax=ax)
    assert out is fig
    assert len(_by_gid(fig, "cell:")) == 80


# --------------------------------------------------------------------------------------------- #
# F4 value curve
# --------------------------------------------------------------------------------------------- #
def test_plot_value_curve_draws_the_curve_tangents_and_panels(tmp_path):
    c = VA.value_curve_data()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = VA.plot_value_curve(c)
    _no_missing_glyph_warnings(rec)
    lines = _by_gid(fig, "line:")
    assert_close(lines["line:value"].get_ydata(), c.value, rtol=1e-15, atol=1e-300)
    assert_close(lines["line:value"].get_xdata(), c.S, rtol=1e-15)
    assert_close(lines["line:intrinsic"].get_ydata(), c.intrinsic, rtol=1e-15, atol=1e-300)
    assert_close(lines["line:delta"].get_ydata(), c.delta, rtol=1e-15)
    assert_close(lines["line:gamma"].get_ydata(), c.gamma, rtol=1e-15)
    for i, s in enumerate(c.spots):
        tan = lines[f"line:tangent:{i}"]
        x, y = np.asarray(tan.get_xdata()), np.asarray(tan.get_ydata())
        assert x.min() < s < x.max()
        slope = (y[-1] - y[0]) / (x[-1] - x[0])
        assert_close(slope, c.spot_delta[i], rtol=1e-10)
        assert_close(y, c.spot_value[i] + c.spot_delta[i] * (x - s), rtol=1e-12, atol=1e-12)
        assert to_hex(tan.get_color()) == St.CURVE_COLORS["tangent"]
        pt = lines[f"line:point:{i}"]
        assert_close([pt.get_xdata()[0], pt.get_ydata()[0]], [s, c.spot_value[i]], rtol=1e-15)
    texts = " ".join(_texts(fig))
    for label in VA.F4_LABELS:
        assert label in texts, label
    assert "illustrative; original is schematic" in texts
    assert to_hex(lines["line:delta"].get_color()) == St.CURVE_COLORS["delta"]
    assert to_hex(lines["line:gamma"].get_color()) == St.CURVE_COLORS["gamma"]
    assert len([a for a in fig.axes if a.get_visible() and a.axison]) == 3
    _saved(tmp_path, fig, "f4.png")


def test_plot_value_curve_without_greeks_panel():
    fig = VA.plot_value_curve(VA.value_curve_data(spots=(90.0, 110.0)), greeks_panel=False)
    lines = _by_gid(fig, "line:")
    assert "line:delta" not in lines and "line:gamma" not in lines
    assert {k for k in lines if k.startswith("line:tangent:")} == {"line:tangent:0", "line:tangent:1"}
    assert len([a for a in fig.axes if a.axison]) == 1


@pytest.mark.parametrize("bad", [None, "curve", 3])
def test_plot_value_curve_rejects_non_curves(bad):
    with pytest.raises(ValueError, match="ValueCurve"):
        VA.plot_value_curve(bad)
    with pytest.raises(ValueError, match="greeks_panel"):
        VA.plot_value_curve(VA.value_curve_data(), greeks_panel="yes")


# --------------------------------------------------------------------------------------------- #
# F5 waterfall
# --------------------------------------------------------------------------------------------- #
def test_plot_waterfall_floating_bars(tmp_path, four_leg):
    wf = VA.waterfall_data(four_leg, by="structure_id", group="4LEG")
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = VA.plot_waterfall(wf)
    _no_missing_glyph_warnings(rec)
    bars = _by_gid(fig, "bar:")
    assert len(bars) == len(wf.bars)
    k = len(wf.components)
    for i, name in enumerate(wf.bars):
        rect = bars[f"bar:{i}:{name}"]
        lo, hi = sorted((rect.get_y(), rect.get_y() + rect.get_height()))
        if i < k:
            ref = sorted((wf.cumulative[i], wf.cumulative[i + 1]))
        elif name == "residual":
            ref = sorted((wf.explained, wf.explained + wf.residual))
        else:
            ref = sorted((0.0, wf.total))
        assert_close([lo, hi], ref, rtol=1e-12, atol=1e-12 * abs(wf.total))
        assert to_hex(rect.get_facecolor()) == wf.colors[i]
    labels = _by_gid(fig, "value:")
    assert len(labels) == len(wf.bars)
    tick_text = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert tick_text == list(wf.bars)
    texts = " ".join(_texts(fig))
    assert "4LEG" in texts and "taylor" in texts
    _saved(tmp_path, fig, "f5.png")


def test_plot_waterfall_value_labels_carry_the_numbers():
    res = _synthetic_infographic()
    wf = VA.waterfall_data(res)
    fig = VA.plot_waterfall(wf, title="F5 combined example")
    labels = _by_gid(fig, "value:")
    got = [labels[f"value:{i}:{b}"].get_text() for i, b in enumerate(wf.bars)]
    assert got == ["+50", "+1", "+15", "−8", "+0", "+58"]
    assert "F5 combined example" in _texts(fig)


def test_plot_waterfall_with_a_missing_component_draws_from_zero():
    res = _synthetic_infographic(nan_gamma=True)
    wf = VA.waterfall_data(res)
    assert not wf.complete
    fig = VA.plot_waterfall(wf)
    bars = _by_gid(fig, "bar:")
    assert set(bars) == {"bar:0:delta", "bar:2:vega", "bar:3:theta", "bar:5:total"}
    for i, name in ((0, "delta"), (2, "vega"), (3, "theta"), (5, "total")):
        rect = bars[f"bar:{i}:{name}"]
        assert_close(rect.get_y(), 0.0, atol=1e-300)
        assert_close(rect.get_height(), wf.bar_values[i], rtol=1e-15)
    labels = _by_gid(fig, "value:")
    assert labels["value:1:gamma"].get_text() == "n/a"
    assert labels["value:4:residual"].get_text() == "n/a"
    assert any("missing" in t for t in _texts(fig))


def test_plot_waterfall_into_a_given_axes(four_leg):
    fig, axes = plt.subplots(1, 2)
    out = VA.plot_waterfall(VA.waterfall_data(four_leg, position_id="L1"), ax=axes[1])
    assert out is fig
    assert len(_by_gid(fig, "bar:")) == 11


@pytest.mark.parametrize("bad", [None, "wf", 1.0])
def test_plot_waterfall_rejects_non_waterfalls(bad):
    with pytest.raises(ValueError, match="Waterfall"):
        VA.plot_waterfall(bad)


# --------------------------------------------------------------------------------------------- #
# Taylor error heat map
# --------------------------------------------------------------------------------------------- #
def test_plot_heatmap_shows_the_error_surface(tmp_path, grid):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        fig = VA.plot_taylor_error_heatmap(grid)
    _no_missing_glyph_warnings(rec)
    img = _by_gid(fig, "heatmap")["heatmap"]
    data = np.ma.getdata(img.get_array())
    assert data.shape == grid.error.shape == (9, 9)
    assert_close(data, grid.error, rtol=1e-15, atol=1e-300)
    lo, hi = img.get_clim()
    m = float(np.nanmax(np.abs(grid.error)))
    assert_close([lo, hi], [-m, m], rtol=1e-15)                 # symmetric diverging scale
    cells = _by_gid(fig, "cellvalue:")
    assert len(cells) == 81
    texts = " ".join(_texts(fig))
    assert "Level B" in texts
    # R5-1: the axis labels name the shocks of their rows / columns, spot increasing bottom to top
    ax = img.axes
    ylab, xlab = _tick_texts(fig, ax)
    assert ylab == ["−10.0%", "−7.5%", "−5.0%", "−2.5%", "0", "+2.5%", "+5.0%", "+7.5%", "+10.0%"]
    assert xlab == ["−10", "−7.5", "−5", "−2.5", "0", "+2.5", "+5", "+7.5", "+10"]
    assert_close(ax.get_yticks(), np.arange(9), atol=1e-12)
    assert_close(ax.get_xticks(), np.arange(9), atol=1e-12)
    assert not ax.yaxis_inverted() and not ax.xaxis_inverted()   # row 0 at the bottom
    assert "vol points of 0.01" in ax.get_xlabel()
    assert "vol shocks −10 … +10 vol points absolute (9)" in texts
    assert "spot shocks −10.0% … +10.0% relative (9)" in texts
    # the cells under the labels hold the independent closed-form error at those shocks
    for (ys, xs), (ds, dv), text in ((("−10.0%", "0"), (-0.10, 0.0), "14.7"),
                                    (("+10.0%", "+10"), (0.10, 0.10), "51.4"),
                                    (("−10.0%", "−10"), (-0.10, -0.10), "−61.2"),
                                    (("+5.0%", "−2.5"), (0.05, -0.025), None)):
        i, j = ylab.index(ys), xlab.index(xs)
        want = _oracle_four_leg_error(ds, dv)
        assert_close(data[i, j], want, rtol=1e-9, atol=1e-9, label=f"cell {ys} / {xs}")
        if text is not None:
            assert cells[f"cellvalue:{i}:{j}"].get_text() == text
    _saved(tmp_path, fig, "heat.png")


def test_plot_heatmap_labels_on_a_non_square_grid():
    """5 spot x 3 vol shocks with an asymmetric vol axis: a transpose, a reversed axis or a
    wrong vol-point unit cannot pass by symmetry."""
    s0, _ = B.four_leg_snapshots()
    spot, vol = (-0.10, -0.05, 0.0, 0.05, 0.10), (-0.02, 0.0, 0.05)
    g = revalue_grid(B.four_leg_book(B.T_THU), s0, spot_shocks=spot, vol_shocks=vol)
    fig = VA.plot_taylor_error_heatmap(g)
    img = _by_gid(fig, "heatmap")["heatmap"]
    data = np.ma.getdata(img.get_array())
    assert data.shape == (5, 3)
    ylab, xlab = _tick_texts(fig, img.axes)
    assert ylab == ["−10.0%", "−5.0%", "0", "+5.0%", "+10.0%"]
    assert xlab == ["−2", "0", "+5"]
    assert not img.axes.yaxis_inverted()
    want = np.array([[_oracle_four_leg_error(a, b) for b in vol] for a in spot])
    assert_close(data, want, rtol=1e-9, atol=1e-9)
    cells = _by_gid(fig, "cellvalue:")
    assert len(cells) == 15
    assert cells[f"cellvalue:{ylab.index('+10.0%')}:{xlab.index('+5')}"].get_text() == f"{want[4, 2]:.3g}"
    assert cells[f"cellvalue:{ylab.index('−10.0%')}:{xlab.index('−2')}"].get_text() == f"{want[0, 0]:.3g}"
    assert "vol shocks −2 … +5 vol points absolute (3)" in " ".join(_texts(fig))


def test_plot_heatmap_colour_scale_is_symmetric_when_the_largest_error_is_positive():
    """R5-9 (a): on the long structure min(error) = −max|error|, so a scale from min(data) would
    also look symmetric; the short structure's largest |error| is a positive cell."""
    s0, _ = B.four_leg_snapshots()
    book = B.four_leg_book(B.T_THU)
    g = revalue_grid(book.with_quantity(-book.quantity), s0)
    want = np.array([[_oracle_four_leg_error(a, b, sign=-1.0) for b in g.vol_shocks]
                     for a in g.spot_shocks])
    assert_close(g.error, want, rtol=1e-9, atol=1e-9)
    assert want.max() > -want.min() + 1.0                       # largest |error| is positive here
    img = _by_gid(VA.plot_taylor_error_heatmap(g), "heatmap")["heatmap"]
    lo, hi = img.get_clim()
    m = float(np.max(np.abs(want)))
    assert_close([lo, hi], [-m, m], rtol=1e-12)


def test_plot_heatmap_relative_error(grid):
    fig = VA.plot_taylor_error_heatmap(grid, relative=True)
    data = np.ma.getdata(_by_gid(fig, "heatmap")["heatmap"].get_array()).astype(float)
    mask = np.ma.getmaskarray(_by_gid(fig, "heatmap")["heatmap"].get_array())
    pnl = grid.pnl
    ok = np.abs(pnl) > 1e-12 * np.max(np.abs(pnl))                # the documented floor: n/a at or below it
    assert ok.sum() == 80
    assert_close(data[ok], grid.error[ok] / np.abs(pnl[ok]), rtol=1e-15, atol=1e-300)
    assert np.array_equal(mask, ~ok)
    assert mask[4, 4] and not ok[4, 4]                           # centre cell: P&L exactly 0 -> n/a
    assert _by_gid(fig, "cellvalue:")["cellvalue:4:4"].get_text() == "n/a"


def test_plot_heatmap_relative_floor_hides_tiny_nonzero_pnl(grid):
    """R5-9 (b): a cell with 0 < |P&L| <= 1e-12·max|P&L| is n/a, not a huge ratio; a cell just
    above the floor is drawn."""
    pnl = np.array(grid.pnl, dtype=np.float64)
    big = float(np.max(np.abs(pnl)))
    below, above = (4, 3), (4, 5)                               # neither is the max-|P&L| cell
    assert abs(pnl[below]) < big and abs(pnl[above]) < big
    pnl[below] = 1e-15 * big
    pnl[above] = 1e-11 * big
    g = dataclasses.replace(grid, pnl=pnl)
    fig = VA.plot_taylor_error_heatmap(g, relative=True)
    arr = _by_gid(fig, "heatmap")["heatmap"].get_array()
    mask = np.ma.getmaskarray(arr)
    assert mask[below] and not mask[above]
    assert _by_gid(fig, "cellvalue:")[f"cellvalue:{below[0]}:{below[1]}"].get_text() == "n/a"
    assert_close(np.ma.getdata(arr)[above], grid.error[above] / pnl[above], rtol=1e-15)


def test_plot_heatmap_nan_cells_say_na():
    book = B.book_a(B.T_FRI)
    s0, _ = B.book_a_snapshots()
    g = revalue_grid(book, s0, vol_shocks=(-0.25, 0.0, 0.05))   # P1 / P2 IVs .20 / .22 < .25 -> NaN column
    assert np.isnan(g.error[:, 0]).all()
    fig = VA.plot_taylor_error_heatmap(g)
    cells = _by_gid(fig, "cellvalue:")
    assert all(cells[f"cellvalue:{i}:0"].get_text() == "n/a" for i in range(g.error.shape[0]))
    assert any("n_invalid" in t or "invalid" in t for t in _texts(fig))


def test_plot_heatmap_rejects_unusable_grids(grid):
    s0, _ = B.four_leg_snapshots()
    book = B.four_leg_book(B.T_THU)
    with pytest.raises(ValueError, match="taylor_level"):
        VA.plot_taylor_error_heatmap(revalue_grid(book, s0, taylor_level="none"))
    flat = revalue_scenarios(book, s0, spot_shocks=[-0.05, 0.05], vol_shocks=[0.0, 0.01])
    with pytest.raises(ValueError, match="GridResult"):
        VA.plot_taylor_error_heatmap(flat)
    with pytest.raises(ValueError, match="GridResult"):
        VA.plot_taylor_error_heatmap(None)
    per_u = revalue_grid(book, s0, spot_shocks={"X": [-0.05, 0.0, 0.05]}, vol_shocks=[0.0])
    with pytest.raises(ValueError, match="per-underlying"):
        VA.plot_taylor_error_heatmap(per_u)
    with pytest.raises(ValueError, match="relative"):
        VA.plot_taylor_error_heatmap(grid, relative="yes")


def test_plot_heatmap_into_a_given_axes(grid):
    fig, ax = plt.subplots()
    assert VA.plot_taylor_error_heatmap(grid, ax=ax) is fig


# --------------------------------------------------------------------------------------------- #
# save_figure
# --------------------------------------------------------------------------------------------- #
def test_save_figure_formats_and_errors(tmp_path):
    fig = VA.plot_value_curve(VA.value_curve_data(), greeks_panel=False)
    for name in ("a/b/c.png", "d.svg", "e.pdf"):
        p = VA.save_figure(fig, str(tmp_path / name))
        assert p.is_file() and p.stat().st_size > 1000
    with pytest.raises(ValueError, match="suffix"):
        VA.save_figure(fig, tmp_path / "nosuffix")
    with pytest.raises(ValueError, match="format"):
        VA.save_figure(fig, tmp_path / "x.docx")
    with pytest.raises(ValueError, match="Figure"):
        VA.save_figure("fig", tmp_path / "x.png")
    with pytest.raises(ValueError, match="path"):
        VA.save_figure(fig, 3)


def test_png_output_is_deterministic(tmp_path):
    a = VA.save_figure(VA.plot_sign_table(VA.sign_table_data()), tmp_path / "a.png")
    b = VA.save_figure(VA.plot_sign_table(VA.sign_table_data()), tmp_path / "b.png")
    assert a.read_bytes() == b.read_bytes()


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _synthetic_infographic(*, nan_gamma=False):
    """One position with the SPEC §9.4 combined example rows (Δ 50, Γ 1, ν 15, Θ −8 -> 58)."""
    gamma = math.nan if nan_gamma else 1.0
    resid = math.nan if nan_gamma else 0.0
    rows = [("explain", "delta", 50.0), ("explain", "gamma", gamma), ("explain", "vega", 15.0),
            ("explain", "theta", -8.0), ("residual", "residual", resid), ("actual", "actual", 58.0)]
    n = len(rows)
    return AttributionResult(
        position_id=["INF"] * n, instrument_id=["INF-C"] * n, underlying_id=["U"] * n, fund_id=["F"] * n,
        structure_id=["S"] * n, method=["taylor"] * n, role=[r[0] for r in rows], component=[r[1] for r in rows],
        measure=["Q"] * n, model_id=["black_scholes"] * n, link_id=[""] * n, value=[r[2] for r in rows],
        flags=np.zeros(n, np.uint32), period_start=B.T_THU, period_end=B.T_FRI, dt=1.0 / DAYS_PER_YEAR,
        day_count="ACT/365F", tau_source="expiry_at", point_in_time=True,
        config=AttributionConfig(level="A", cross_check=()), truncation=TRUNCATION["A"], units=RESULT_UNITS,
        diagnostics={})
