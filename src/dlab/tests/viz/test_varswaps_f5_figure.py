"""VS Figure 5 drawing: ``dlab.viz.varswaps.plot_vs_jensen_gap`` and the F5 section of ``notebooks/variance_swaps.py``.

Contract §10.2 "F5 figure": ``plot_vs_jensen_gap`` saves a PNG with its caption; the drawn series equal the data
object's arrays (artists found by ``gid``; rtol 1e-15), series take the categorical slots in fixed order with
K_var in secondary ink, the Feller boundary and the Taylor-unreliable band are drawn where they fall on the grid,
``ax=`` draws into a caller's axes (no caption) and ``path=`` saves too; a wrong data type or path raises
ValueError. The slow test runs ``notebooks/variance_swaps.py`` once into a scratch ``$DLAB_FIGURE_DIR`` and checks
the F5 file and printed numbers against ``_p7_oracle.varswap`` computed here (never the code under test).

matplotlib is the [plot] extra: the module skips without it (``pytest.importorskip``, as the P5 / P6
test-hygiene scans require; the skip reason names the missing extra).

Sources: Phase 7 interface contract §10.1, §10.2 (F5 figure), §13.3 (notebooks); SPEC_variance_swaps §4 Figure 5;
catalog VS.C16; ERRATA VS-08, VS-10, VS-19.
"""
from __future__ import annotations

import ast
import math
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")         # the [plot] extra
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p7_oracle import varswap as O  # noqa: E402
from dlab.viz import varswaps as VV  # noqa: E402
from dlab.viz._style import INK, PALETTE  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "variance_swaps.py"
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def data():
    return VV.vs_jensen_gap_data(xi=np.linspace(0.05, 1.2, 12))


def _gid(fig, gid):
    found = [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == gid]
    assert found, gid
    return found[0]


def test_plot_draws_the_data_exactly_and_saves_a_png(data, tmp_path):
    path = tmp_path / "f5" / "vs_f5_jensen_gap.png"
    fig = VV.plot_vs_jensen_gap(data, path=path)
    assert isinstance(fig, Figure)
    assert path.read_bytes()[:8] == PNG_MAGIC and path.stat().st_size > 10_000
    assert " ".join(_gid(fig, "caption").get_text().split()) == " ".join(data.caption.split())   # wrapped only
    for gid, y, hue in (("line:k_vol_exact", data.k_vol_exact, PALETTE[0]), ("line:k_vol_bl", data.k_vol_bl, PALETTE[1]),
                        ("point:atm_iv", data.atm_iv, PALETTE[2])):
        line = _gid(fig, gid)
        assert_close(line.get_xdata(), data.xi, rtol=1e-15)
        assert_close(line.get_ydata(), y, rtol=1e-15)
        assert to_hex(line.get_color()) == hue
    kv = _gid(fig, "line:k_var")
    assert_close(kv.get_ydata(), [data.k_var, data.k_var], rtol=1e-15)
    assert to_hex(kv.get_color()) == INK["secondary"]
    assert_close(_gid(fig, "line:feller").get_xdata(), [data.feller_xi, data.feller_xi], rtol=1e-15)
    _gid(fig, "band:taylor_unreliable")
    gap = _gid(fig, "label:gap_exact")
    assert f"{data.gap_exact[-1]:.3f}" in gap.get_text()


def test_plot_into_caller_axes_and_without_atm_iv(tmp_path):
    d = VV.vs_jensen_gap_data(xi=(0.05, 0.1, 0.2), atm_iv=False)
    fig0, ax = plt.subplots()
    fig = VV.plot_vs_jensen_gap(d, ax=ax)
    assert fig is fig0
    assert not [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() in ("caption", "point:atm_iv")]
    # Feller boundary 0.4 lies off this grid and no ξ is Taylor-unreliable: neither is drawn
    assert not [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() in
                ("line:feller", "band:taylor_unreliable")]
    fig.savefig(tmp_path / "ax.png")
    assert (tmp_path / "ax.png").read_bytes()[:8] == PNG_MAGIC


def test_wrong_data_or_path_raises(data):
    with pytest.raises(ValueError, match="data"):
        VV.plot_vs_jensen_gap(VV.vs_payoff_data())
    with pytest.raises(ValueError, match="path"):
        VV.plot_vs_jensen_gap(data, path=3.0)


@pytest.mark.slow
@pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")
def test_variance_swaps_notebook_writes_f5_and_prints_the_oracle_strikes(tmp_path):
    """One run of ``notebooks/variance_swaps.py`` (about 25 s) into tmp_path on a cp1252 console."""
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(tmp_path), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(tmp_path),
                         capture_output=True, timeout=900, env=env)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    out = res.stdout.decode("utf-8").replace("\r\n", "\n")
    f5 = tmp_path / "vs_f5_jensen_gap.png"
    assert f5.read_bytes()[:8] == PNG_MAGIC and f5.stat().st_size > 10_000
    assert "wrote vs_f5_jensen_gap.png" in out and "6. Figure 5: Jensen gap under Heston" in out
    for x in (0.1, 0.4, 0.8, 1.2):
        m = re.search(rf"xi {x:.4f}: K_vol exact ({NUM}), Brockhaus-Long ({NUM}), gap ({NUM}) vol pts, "
                      rf"sd\(X\)/E\(X\) ({NUM}), ATM IV ({NUM})", out)
        assert m, x
        bl = O.brockhaus_long_heston(kappa=2.0, theta=0.04, xi=x, v0=0.04, T=1.0)
        assert_close(float(m.group(1)), O.k_vol(kappa=2.0, theta=0.04, xi=x, v0=0.04, T=1.0), rtol=1e-9)
        assert_close(float(m.group(2)), bl["k_vol_bl"], rtol=1e-9)
        assert_close(float(m.group(4)), bl["sd_over_mean"], rtol=1e-3)
        assert_close(float(m.group(5)), 100.0 * O.atm_iv(kappa=2.0, theta=0.04, xi=x, v0=0.04, T=1.0), rtol=1e-6)
    m = re.search(rf"K_var ({NUM}) vol pts; Feller boundary xi = sqrt\(2 kappa theta\) = ({NUM})", out)
    assert m
    assert_close(float(m.group(1)), O.k_var(kappa=2.0, theta=0.04, v0=0.04, T=1.0), rtol=1e-9)
    assert_close(float(m.group(2)), math.sqrt(0.16), rtol=1e-6)
    names = []
    for node in ast.walk(ast.parse(NOTEBOOK.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert not [n for n in names if n.startswith("dlab.tests")]


def _xi_star(*, kappa, theta, v0, T):
    """ξ at which sd(X)/E(X) = 0.5, by root-finding on the oracle's quadrature Var ∫v (not the code under test)."""
    from scipy.optimize import brentq

    def f(x):
        var = O.int_var_var_quad(kappa=kappa, theta=theta, xi=x, v0=v0, T=T)
        return math.sqrt(var) / O.int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T) - 0.5
    return brentq(f, 1e-3, 5.0, xtol=1e-14, rtol=1e-14)


@pytest.mark.parametrize("xi,cell", [
    (None, {}),                                                                       # default grid: ξ* ≈ 0.324
    ((0.1, 0.2, 0.3, 0.32, 0.33, 0.4), {}),                                           # the reviewer's caller grid
    ((0.05, 0.5, 1.0), {"kappa": 1.0, "theta": 0.04, "v0": 0.09, "T": 0.25}),          # coarse grid, v0 ≠ θ
])
def test_taylor_band_starts_at_the_sd_over_mean_threshold(xi, cell):
    """Review R5-04: the Taylor-unreliable band starts at the ξ where sd(X)/E(X) crosses 0.5 (interpolated
    between grid nodes; sd(X)/E(X) is linear in ξ for the CIR law, so the interpolation is exact), not at the
    first flagged node."""
    d = VV.vs_jensen_gap_data(xi=xi, atm_iv=False, **cell)
    fig = VV.plot_vs_jensen_gap(d)
    band = _gid(fig, "band:taylor_unreliable")
    xs = band.get_path().transformed(band.get_patch_transform()).vertices[:, 0]
    ref = _xi_star(**{"kappa": 2.0, "theta": 0.04, "v0": 0.04, "T": 1.0, **cell})
    assert_close(float(np.min(xs)), ref, rtol=1e-9, label="band start")
    assert_close(float(np.max(xs)), d.xi[-1], rtol=1e-15)


def test_taylor_band_covers_the_whole_grid_when_the_first_node_is_flagged():
    d = VV.vs_jensen_gap_data(xi=(0.6, 0.9), atm_iv=False)
    band = _gid(VV.plot_vs_jensen_gap(d), "band:taylor_unreliable")
    xs = band.get_path().transformed(band.get_patch_transform()).vertices[:, 0]
    assert_close(float(np.min(xs)), 0.6, rtol=1e-15)
