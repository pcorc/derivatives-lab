"""Phase 7 calibration figures: the ``plot_cal_*`` functions of ``dlab.viz.calibration`` (contract §10.2).

Every plot function draws its data object exactly (artists found by ``gid``; plotted arrays equal the data's,
rtol 1e-15), carries the data's caption, takes categorical slots in fixed order, renders headless (Agg) and saves a
PNG to ``tmp_path`` through ``viz.attribution.save_figure``; a wrong data type raises ValueError naming ``d``. The
data objects come from the fixtures of ``test_calibration_plot_data.py`` (imported by name), whose numbers are
pinned there against the oracle; this file tests the drawing.

matplotlib is the [plot] extra: the module skips without it (``pytest.importorskip``, as the P5 / P6
test-hygiene scans require; the skip reason names the missing extra).

Sources: Phase 7 interface contract §10.1 (viz/calibration.py), §10.2 ("figures save").
"""
from __future__ import annotations

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")         # the [plot] extra
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests.viz.test_calibration_plot_data import (  # noqa: E402,F401  (fixtures by name)
    SET_A,
    box_inputs,
    bug15_qs,
    heston_ident,
    heston_qs,
    merton_fit,
    sabr_fit,
)
from dlab.viz import calibration as VC  # noqa: E402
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


def test_plot_cal_smile_fit(merton_fit, tmp_path):
    d = VC.cal_smile_fit_data(merton_fit)
    fig = VC.plot_cal_smile_fit(d)
    for j in range(d.taus.size):
        line = _gid(fig, f"line:model:{j}")
        assert_close(line.get_xdata(), d.grid_k[j], rtol=1e-15)
        assert_close(line.get_ydata(), d.grid_iv[j], rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[j]
        sel = d.slice_id == j
        assert_close(_gid(fig, f"point:market:{j}").get_ydata(), d.market_iv[sel], rtol=1e-15)
        assert_close(_gid(fig, f"point:residual:{j}").get_ydata(), d.iv_error[sel], rtol=1e-15, atol=1e-300)
    _saved(fig, d, tmp_path, "smile.png")


def test_plot_cal_identifiability(heston_ident, tmp_path):
    d = heston_ident
    fig = VC.plot_cal_identifiability(d)
    for j in range(d.taus.size):
        assert_close(_gid(fig, f"bar:cond_free:{j}").get_height(), d.cond_slice_free[j], rtol=1e-15)
        assert_close(_gid(fig, f"bar:cond_fixed:{j}").get_height(), d.cond_slice_fixed[j], rtol=1e-15)
        assert_close(_gid(fig, f"point:rel_se_free:{j}").get_ydata(), d.rel_se_slice_free[j], rtol=1e-15)
    assert_close(_gid(fig, "line:cond_joint").get_ydata(), [d.cond_joint] * 2, rtol=1e-15)
    assert_close(_gid(fig, "line:cond_warn").get_ydata(), [d.cond_warn] * 2, rtol=1e-15)
    for i in range(len(d.param_names)):
        assert_close(_gid(fig, f"bar:rel_se_joint:{i}").get_height(), d.rel_se_joint[i], rtol=1e-15)
    _saved(fig, d, tmp_path, "ident.png")


def test_plot_cal_sabr_density(sabr_fit, tmp_path):
    d = VC.cal_sabr_density_data(sabr_fit)
    fig = VC.plot_cal_sabr_density(d)
    for j in range(d.taus.size):
        line = _gid(fig, f"line:density:{j}")
        assert_close(line.get_xdata(), d.K[j], rtol=1e-15)
        assert_close(line.get_ydata(), d.density[j], rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[j]
        assert_close(_gid(fig, f"line:model:{j}").get_xdata(), d.smile.grid_K[j], rtol=1e-15)
    _saved(fig, d, tmp_path, "density.png")


def test_plot_cal_sabr_deltas(tmp_path):
    d = VC.cal_sabr_deltas_data()
    fig = VC.plot_cal_sabr_deltas(d)
    ref = d.deltas[d.conventions.index("sticky_strike")]
    for c, name in enumerate(d.conventions):
        line = _gid(fig, f"line:delta:{name}")
        assert_close(line.get_ydata(), d.deltas[c], rtol=1e-15)
        assert to_hex(line.get_color()) == PALETTE[c]
        assert_close(_gid(fig, f"line:delta_diff:{name}").get_ydata(), d.deltas[c] - ref, rtol=1e-15, atol=1e-300)
    _saved(fig, d, tmp_path, "deltas.png")


def test_plot_cal_bug15(bug15_qs, tmp_path):
    d = VC.cal_bug15_data(*bug15_qs, SET_A)
    fig = VC.plot_cal_bug15(d)
    for i, est in enumerate(d.estimators):
        for j, kind in enumerate(d.noise_kinds):
            bar = _gid(fig, f"bar:{est}:{kind}")
            assert_close(bar.get_height(), d.se_sigma[i, j], rtol=1e-15)
            assert to_hex(bar.get_facecolor()) == PALETTE[i]
            assert f"{d.se_sigma[i, j]:.4f}" in _gid(fig, f"label:{est}:{kind}").get_text()
    _saved(fig, d, tmp_path, "bug15.png")


def test_plot_cal_box_curve(box_inputs, tmp_path):
    d = VC.cal_box_curve_data(*box_inputs)
    fig = VC.plot_cal_box_curve(d)
    assert_close(_gid(fig, "point:mid").get_ydata(), d.rate_mid, rtol=1e-15)
    assert_close(_gid(fig, "line:curve_mid").get_ydata(), d.curve_mid, rtol=1e-15)
    for i, nm in enumerate(d.ref_names):
        assert_close(_gid(fig, f"line:ref:{nm}").get_ydata(), d.ref_zero[i], rtol=1e-15)
        for j in range(d.tau.size):
            assert_close(_gid(fig, f"bar:delta_mid:{nm}:{j}").get_height(), d.delta_mid[i, j], rtol=1e-15)
    _saved(fig, d, tmp_path, "box.png")


@pytest.mark.parametrize("plot", ["plot_cal_smile_fit", "plot_cal_identifiability", "plot_cal_sabr_density",
                                  "plot_cal_sabr_deltas", "plot_cal_bug15", "plot_cal_box_curve"])
def test_wrong_data_type_raises_naming_d(plot):
    with pytest.raises(ValueError, match="d must be"):
        getattr(VC, plot)(np.zeros(3))
