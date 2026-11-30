"""Figure tests for ``dlab.viz.dgraph`` (contract §9.2 DG-G12 smoke): need matplotlib.

``plot_dg_graph`` draws 21 nodes and 44 edges (artists found by ``gid``; failing edges in the red slot, passing
in secondary ink), ``plot_dg_d5`` the error / envelope / LR lines, the odd / even panel and the edge-11 panel,
``plot_dg_dashboard`` all panels; captions are the data objects'; figures render headless (Agg) and save to
``tmp_path``; a wrong data type raises ValueError naming ``d``; ``import dlab.viz.dgraph`` imports no
matplotlib.

Sources: Phase 8 interface contract §0.3 DG5, FG1, §9.2 DG-G12; SPEC_GREEKS §4.1, §4.5 D5, §8 Phase 4.
"""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

try:
    import matplotlib
except ImportError:                                    # the [plot] extra
    pytest.skip("missing extra: matplotlib", allow_module_level=True)
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from dlab.distributions.sampling import EdgeVerdict, verify_edge  # noqa: E402
from dlab.viz import dgraph as G  # noqa: E402
from dlab.viz import distributions as VD  # noqa: E402
from dlab.viz._style import INK, PALETTE  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _gids(fig, prefix):
    return [a for a in fig.findobj() if (a.get_gid() or "").startswith(prefix)]


def _caption(fig):
    return [t for t in fig.findobj(match=lambda a: hasattr(a, "get_gid") and a.get_gid() == "caption")]


@pytest.fixture(scope="module")
def graph():
    fail = verify_edge(39, n=1000)
    forced = EdgeVerdict(edge_id=fail.edge_id, statement="39", method="ks", statistic=0.47, p_value=0.0,
                         distances=(), ks=fail.ks, passed=False, alpha=1e-3, m_bonferroni=28,
                         threshold=1e-3 / 28, n=1000)
    return G.dg_graph_data([verify_edge(14, n=1000), forced])


def test_graph_figure(graph, tmp_path):
    fig = G.plot_dg_graph(graph)
    assert isinstance(fig, Figure)
    assert len({a.get_gid() for a in _gids(fig, "node:")}) == 21
    assert len({a.get_gid() for a in _gids(fig, "edge:")}) == 44
    assert len(_caption(fig)) == 1 and "GV-31" in _caption(fig)[0].get_text().replace("\n", " ")
    p = save_figure(fig, tmp_path / "dg_graph.png")
    assert p.read_bytes()[:8] == PNG_MAGIC


def test_graph_edge_colours_follow_the_verdict(graph):
    fig = G.plot_dg_graph(graph)
    loop = [a for a in _gids(fig, "edge:") if a.get_gid() == "edge:39"][0]
    arrow = loop.arrow_patch
    assert to_hex(arrow.get_edgecolor()) == PALETTE[7]                # fail in the red slot
    ok = [a for a in _gids(fig, "edge:") if a.get_gid() == "edge:14"][0]
    assert to_hex(ok.arrow_patch.get_edgecolor()) == INK["secondary"]


def test_d5_figure(tmp_path):
    d = G.dg_d5_data(steps=tuple(range(10, 61)), envelope_N=(10, 20, 30))
    fig = G.plot_dg_d5(d)
    gids = {a.get_gid() for a in _gids(fig, "line:")}
    assert {"line:crr_odd", "line:crr_even", "line:envelope", "line:lr", "line:nerr_odd", "line:nerr_even",
            "line:edge11"} <= gids
    env = [a for a in _gids(fig, "line:envelope")][0]
    assert np.allclose(env.get_ydata(), d.envelope, rtol=0.0, atol=1e-15)
    assert save_figure(fig, tmp_path / "dg_d5.png").read_bytes()[:8] == PNG_MAGIC


def test_dashboard_figure(tmp_path):
    m = {"S": 100.0, "T": 0.5, "r": 0.03, "sigma": 0.2, "q": 0.01}
    dd = G.dg_dashboard_data(
        **m, density=VD.law_density_data(points=41, **m),
        price_diff=VD.law_price_diff_data(K=np.linspace(70.0, 130.0, 7), **m),
        smile=VD.law_smile_data(K=100.0 * np.exp(np.linspace(-0.3, 0.3, 7)), **m),
        greeks=VD.law_greek_profile_data(S=np.linspace(80.0, 120.0, 5), K=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01),
        d5=G.dg_d5_data(steps=tuple(range(10, 41)), envelope_N=(10, 20)))
    fig = G.plot_dg_dashboard(dd)
    assert len({a.get_gid() for a in _gids(fig, "node:")}) == 21
    assert len({a.get_gid() for a in _gids(fig, "line:dash_gamma:")}) == 4
    titled = {a.get_title(loc="left"): a.get_ylabel() for a in fig.findobj(matplotlib.axes.Axes)}
    # spec §8 Phase 4 units on every panel (review R5-DG-07): D2 currency per unit (Q), D4 raw Γ, edge 11
    assert "currency per unit" in titled["D2 · OTM price − BS (effect 1)"]
    assert "Γ" in titled["D4 · Γ profile (effect 3)"] and "per spot²" in titled["D4 · Γ profile (effect 3)"]
    assert "currency per unit" in titled["D5 · lattice → BS (edge 11)"]
    assert "dimensionless" in titled["edge 11 · exact distance"]
    assert save_figure(fig, tmp_path / "dg_dashboard.png").read_bytes()[:8] == PNG_MAGIC


@pytest.mark.parametrize("fn", [G.plot_dg_graph, G.plot_dg_d5, G.plot_dg_dashboard])
def test_wrong_data_type(fn):
    with pytest.raises(ValueError, match="d must be"):
        fn(object())


def test_import_does_not_load_matplotlib():
    code = "import sys, dlab.viz.dgraph, dlab.viz.volforecast; assert 'matplotlib' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_d5_axes_carry_units_and_the_measure_label():
    """Spec §8 Phase 4: every figure carries measure and unit labels (review R5-DG-07). The D5 price errors are
    currency per unit of underlying under Q (``dg_d5_data().units`` / ``measures``; the axis says
    "currency per unit" to fit the dashboard panel); the edge-11 distance is
    dimensionless and measure-free."""
    d = G.dg_d5_data(steps=tuple(range(10, 41)), envelope_N=(10, 20))
    fig = G.plot_dg_d5(d)
    a1, a2, a3 = [a for a in fig.findobj(matplotlib.axes.Axes) if a.get_ylabel()][:3]
    for ax in (a1, a2):
        y = ax.get_ylabel()
        assert "currency per unit" in y and "Q" in y.split(";")[-1], y
    assert "× steps" in a2.get_ylabel()
    assert "dimensionless" in a3.get_ylabel()
