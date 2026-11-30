"""The Track D cause → effect dashboard (contract §9.1, §9.2 DG-G12 wiring; GREEKS §8 Phase 4).

Wiring: every panel is its component builder's object, unchanged (identity, and its arrays equal a fresh call of
the builder with the same arguments), with its labels and units; the dashboard's ``measures`` map each panel to
the union of its component's labels (the graph panel has none: measure-free); supplied D1-D4 components must
share the dashboard market. Components are built on small grids for speed (their numbers are pinned against
oracles in ``test_dgraph_plot_data.py`` and the P6 ``test_distributions_plot_data.py``).

Sources: SPEC_GREEKS §8 Phase 4 ("cause → effect" dashboards; measure / unit labels; source / assumption
footer); Phase 8 interface contract §0.5 (labels), §9.1, §9.2 DG-G12.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz import dgraph as G
from dlab.viz import distributions as VD

MARKET = {"S": 100.0, "T": 0.5, "r": 0.03, "sigma": 0.2, "q": 0.01}
K_DIFF = np.linspace(70.0, 130.0, 7)
K_SMILE = 100.0 * np.exp(np.linspace(-0.3, 0.3, 7))
S_GREEK = np.linspace(80.0, 120.0, 5)
D5_KW = {"steps": tuple(range(10, 41)), "envelope_N": (10, 20)}


@pytest.fixture(scope="module")
def parts():
    return {
        "density": VD.law_density_data(points=41, **MARKET),
        "price_diff": VD.law_price_diff_data(K=K_DIFF, **MARKET),
        "smile": VD.law_smile_data(K=K_SMILE, **MARKET),
        "greeks": VD.law_greek_profile_data(S=S_GREEK, K=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01),
        "d5": G.dg_d5_data(**D5_KW),
    }


@pytest.fixture(scope="module")
def dash(parts):
    return G.dg_dashboard_data(**MARKET, **parts)


def test_panels_are_the_component_objects(dash, parts):
    assert dash.panels == ("graph", "density", "price_diff", "smile", "greeks", "d5")
    for name, obj in parts.items():
        assert getattr(dash, name) is obj
    assert isinstance(dash.graph, G.DgGraphData) and dash.diagnostics["built"] == ("graph",)


def test_wiring_panel_arrays_equal_a_fresh_builder_call(dash):
    assert_close(dash.density.density, VD.law_density_data(points=41, **MARKET).density, rtol=1e-15)
    assert_close(dash.price_diff.price_diff, VD.law_price_diff_data(K=K_DIFF, **MARKET).price_diff,
                 rtol=1e-15, atol=1e-300)
    assert_close(dash.smile.iv, VD.law_smile_data(K=K_SMILE, **MARKET).iv, rtol=1e-15)
    assert_close(dash.d5.crr, G.dg_d5_data(**D5_KW).crr, rtol=1e-15)
    assert_close(dash.graph.node_xy, G.dg_graph_data().node_xy, rtol=1e-15)


def test_measures_per_panel_keep_the_builders_labels(dash, parts):
    for name, obj in parts.items():
        expected = tuple(dict.fromkeys(lab for labs in obj.measures.values() for lab in labs))
        assert dash.measures[name] == expected
        assert dash.units[name].startswith(type(obj).__name__)
    assert "graph" not in dash.measures                       # measure-free
    assert dash.measures["d5"] == ("Q",)
    assert all(lab.startswith("Q-model:law:") or lab == "Q" for lab in dash.measures["price_diff"])


def test_cause_effect_footer_and_caption(dash):
    assert set(dash.cause_effect) == set(dash.panels)
    assert "cause" in dash.cause_effect["graph"] and "effect" in dash.cause_effect["smile"]
    assert "Sources" in dash.footer and "Assumptions" in dash.footer and dash.footer in dash.caption
    with pytest.raises(TypeError):
        dash.measures["x"] = ("P",)                            # type: ignore[index]


def test_market_mismatch_and_wrong_types_raise(parts):
    bad = VD.law_density_data(points=41, **{**MARKET, "sigma": 0.25})
    with pytest.raises(ValueError, match="density"):
        G.dg_dashboard_data(**MARKET, **{**parts, "density": bad})
    with pytest.raises(ValueError, match="smile"):
        G.dg_dashboard_data(**MARKET, **{**parts, "smile": parts["density"]})
    with pytest.raises(ValueError, match="d5"):
        G.dg_dashboard_data(**MARKET, **{**parts, "d5": parts["greeks"]})
    with pytest.raises(ValueError, match="verdicts"):
        G.dg_dashboard_data(**MARKET, **parts, graph=G.dg_graph_data(), verdicts=())
    with pytest.raises(ValueError, match="sigma"):
        G.dg_dashboard_data(**{**MARKET, "sigma": -0.2}, **parts)
