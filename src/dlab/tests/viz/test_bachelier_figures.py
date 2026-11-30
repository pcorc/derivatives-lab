"""BL-G17 figures: every ``plot_ba_*`` of ``dlab.viz.bachelier`` renders headless (contract §3.1, §3.2, FG1).

Each plot returns a captioned matplotlib Figure whose tagged artists carry the plot data exactly, leaves the global
rcParams untouched, refuses a data object of the wrong type, and saves to PNG under ``tmp_path`` (never docs/).
matplotlib is the [plot] extra (the module skips on the numpy-1.26 floor venv).

Sources: Phase 8 interface contract FG1, FG2, §3.1, §3.2 BL-G17; SPEC_bachelier_1900 §4; catalog BA.C18.
"""
from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib", reason="missing extra: matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.viz import bachelier as V  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

KW = {"touch_rule": dict(n_paths=400, n_steps=10), "hedging": dict(n_paths=200, n_rebalances=(2, 4, 8))}
#: figure -> (gid of a line, data field it must carry exactly, row index or None)
LINES = {
    "fig1_2": ("line:true_price", "true_price", None), "fig3": ("line:forward", "payoff", None),
    "fig4_6": ("line:prime:1", "payoff", 1), "fig5": ("line:density", "density", None),
    "fig7_10": ("line:combo:3", "payoff", 3), "fig11": ("line:absorbed", "absorbed", None),
    "density_fan": ("line:density:2", "density", 2), "prime_curve": ("line:p_exercise", "p_exercise", None),
    "fp_density": ("line:fp_density", "density", None), "touch_rule": ("line:closed", "closed", None),
    "bs_comparison": ("line:ratio:1", "price_ratio", 1), "hedging": ("line:sd", "sd_pnl", None),
}


def _artists(fig, gid):
    return [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == gid]


@pytest.fixture(autouse=True)
def _close_all():
    yield
    plt.close("all")


@pytest.mark.parametrize("name", sorted(LINES))
def test_each_plot_renders_its_data_with_the_caption(name, tmp_path):
    d = getattr(V, f"ba_{name}_data")(**KW.get(name, {}))
    before = dict(matplotlib.rcParams)
    fig = getattr(V, f"plot_ba_{name}")(d)
    assert dict(matplotlib.rcParams) == before                         # rc_context restored
    assert isinstance(fig, matplotlib.figure.Figure)
    caps = [t.get_text() for t in _artists(fig, "caption")]
    assert caps and caps[0].replace("\n", " ").split() == d.caption.split()
    gid, field, row = LINES[name]
    found = _artists(fig, gid)
    assert found, gid
    ydata = np.asarray(found[0].get_ydata(), dtype=float)
    expected = np.asarray(getattr(d, field))
    expected = expected[row] if row is not None else expected
    assert_close(ydata, expected, rtol=1e-15, atol=1e-300)
    path = save_figure(fig, tmp_path / f"ba_{name}.png")
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and path.stat().st_size > 10_000


@pytest.mark.parametrize("name", sorted(LINES))
def test_plots_refuse_the_wrong_data_type(name):
    with pytest.raises(ValueError, match="d must be"):
        getattr(V, f"plot_ba_{name}")(object())


def test_markers_and_reference_lines_are_drawn():
    fig = V.plot_ba_fig11(V.ba_fig11_data())
    assert _artists(fig, "line:barrier") and _artists(fig, "line:free") and _artists(fig, "line:image")
    fig = V.plot_ba_fp_density(V.ba_fp_density_data())
    for gid in ("line:mode", "line:median", "line:relative_median", "line:horizon"):
        assert _artists(fig, gid), gid
    fig = V.plot_ba_fig5(V.ba_fig5_data())
    assert _artists(fig, "line:foot") and _artists(fig, "line:spread") and _artists(fig, "fill:exercise")
    fig = V.plot_ba_prime_curve(V.ba_prime_curve_data())
    assert _artists(fig, "marker:fd_slope") and _artists(fig, "marker:fd_curvature")
    d = V.ba_hedging_data(**KW["hedging"])
    fig = V.plot_ba_hedging(d)
    ref = np.asarray(_artists(fig, "line:reference")[0].get_ydata())
    assert_close(ref, d.sd_pnl[0] * np.sqrt(d.n_rebalances[0] / d.n_rebalances.astype(float)), rtol=1e-14)
