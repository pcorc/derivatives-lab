"""The Track V cause → effect dashboard (contract §9.1, §9.2 DG-G12 wiring; GREEKS §8 Phase 4).

Wiring: each panel is its builder's object unchanged (identity when supplied; equal arrays to a fresh builder
call when built), with the builder's labels; with ``chain=True`` the term structure and the value are forecast
from the V1 series (V2's h = 1 equals V1's σ²_{n+1}); the V4 panel's labels include "Q" (Black-Scholes at the
forecast vol). Golden numbers of the components are pinned in ``test_volforecast_plot_data.py``.

Sources: SPEC_GREEKS §8 Phase 4; Phase 8 interface contract §0.5, §9.1, §9.2 DG-G12.
"""
from __future__ import annotations

import pytest

from dlab.tests._helpers import assert_close
from dlab.viz import volforecast as V


@pytest.fixture(scope="module")
def dash():
    return V.vf_dashboard_data(n=400, seed=8, horizon=60)


def test_built_components_equal_fresh_builder_calls(dash):
    assert dash.panels == ("paths", "term", "nic", "value") and dash.chained
    assert dash.diagnostics["built"] == ("paths", "term", "nic", "value")
    p = V.vf_paths_data(n=400, seed=8)
    assert_close(dash.paths.sigma2, p.sigma2, rtol=1e-15)
    assert_close(dash.term.variance, V.vf_term_structure_data(returns=p.returns, horizon=60).variance, rtol=1e-15)
    assert_close(dash.nic.nic, V.vf_nic_data().nic, rtol=1e-15)
    assert_close(dash.value.price, V.vf_forecast_value_data(returns=p.returns).price, rtol=1e-15)


def test_chain_links_paths_to_term_and_value(dash):
    for j, mid in enumerate(dash.term.model_ids):
        i = dash.paths.model_ids.index(mid)
        assert_close(dash.term.sigma2_next[j], dash.paths.sigma2_next[i], rtol=1e-15)
    assert dash.term.route == "library forecasts from returns"
    unchained = V.vf_dashboard_data(paths=dash.paths, chain=False, horizon=60)
    assert unchained.term.route == "closed form from sigma2_next" and not unchained.chained


def test_measures_per_panel(dash):
    for name in dash.panels:
        obj = getattr(dash, name)
        assert dash.measures[name] == tuple(dict.fromkeys(x for xs in obj.measures.values() for x in xs))
    assert "P" in dash.measures["paths"] and "Q" in dash.measures["value"]
    assert all(lab.startswith("P-forecast:") for lab in dash.measures["term"])
    assert "Sources" in dash.footer and dash.footer in dash.caption


def test_supplied_components_are_kept_and_types_checked(dash):
    d = V.vf_dashboard_data(paths=dash.paths, term=dash.term, nic=dash.nic, value=dash.value)
    assert d.paths is dash.paths and d.value is dash.value and d.diagnostics["built"] == ()
    with pytest.raises(ValueError, match="term"):
        V.vf_dashboard_data(paths=dash.paths, term=dash.nic)
    with pytest.raises(ValueError, match="paths"):
        V.vf_dashboard_data(paths=dash.term)
    with pytest.raises(ValueError, match="chain"):
        V.vf_dashboard_data(paths=dash.paths, chain="yes")
