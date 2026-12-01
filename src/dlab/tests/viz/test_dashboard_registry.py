"""The dashboard panel registry dlab.viz.dashboard (M02 WP4).

The registry is the pass/fail gate for the dashboard: a widget output area swallows exceptions, so a headless
notebook run alone cannot show that every panel works. Every panel is rendered here directly:

* with its defaults, and at both ends of every live control (slow sweep);
* every figure has a labelled x axis and y axis somewhere (unless the panel documents an exemption, such as a
  network graph or a table) and a footer with its measure label(s) and source builder;
* builders and plot functions are existing ``dlab.viz`` callables (adapters call ``dlab.viz`` builders);
* caching: repeating a parameter set does not rebuild, and a control change rebuilds only that panel;
* errors raised inside a widget callback are recorded for the notebook's final check;
* importing the registry loads neither matplotlib nor ipywidgets.

Sources: project summary D.3, D.5 item 5; docs/milestones/M02_visualization/PLAN.md section 2.3 and WP4.
"""
from __future__ import annotations

import subprocess
import sys
import warnings

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

from dlab.core.result import validate_measure  # noqa: E402
from dlab.viz import dashboard as D  # noqa: E402

IDS = [p.id for p in D.PANELS]


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def _render(pid, **params):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # documented advisory warnings of some builders (e.g. RV-27)
        return D.render(pid, **params)


def test_registry_shape():
    assert len(IDS) == len(set(IDS)) >= 55
    tabs = {t for t, _ in D.TABS}
    assert {p.tab for p in D.PANELS} == tabs, "every tab has a panel and every panel a known tab"
    for p in D.PANELS:
        assert p.title and (p.axes_exempt is None or p.axes_exempt.strip())
        if p.builder.startswith("@"):
            assert p.builder[1:] in D._ADAPTERS
        else:
            module, name = p.builder.split(":")
            assert name.endswith("_data") or name == "cap_curve_panels"
        assert p.plot.split(":")[1].startswith("plot_")


@pytest.mark.parametrize("pid", IDS)
def test_every_panel_renders_with_labels_and_a_measure_footer(pid):
    p = D.panel(pid)
    fig = _render(pid)
    footer = [t.get_text() for t in fig.texts if t.get_text().startswith("measure: ")]
    assert len(footer) == 1, footer
    labels = footer[0].split("measure: ", 1)[1].split("  |  ")[0]
    if not labels.startswith("none"):
        for lab in labels.split(", "):
            validate_measure(lab)
    assert "data: " in footer[0]
    if p.axes_exempt is None:
        axes = [a for a in fig.axes if a.get_visible() and a.axison]
        assert any(a.get_xlabel().strip() for a in axes), f"{pid}: no labelled x axis"
        assert any(a.get_ylabel().strip() for a in axes), f"{pid}: no labelled y axis"


@pytest.mark.slow
@pytest.mark.parametrize("pid", [p.id for p in D.PANELS if D.controls(p.id)])
def test_every_live_control_renders_at_both_ends(pid):
    for c in D.controls(pid):
        for value in ((c.low, c.high) if c.kind in ("float", "int") else c.options):
            if c.kind == "int":
                value = int(value)
            _render(pid, **{c.name: value})
            plt.close("all")


def test_controls_are_bounded_and_never_sample_sizes():
    for p in D.PANELS:
        for c in D.controls(p.id):
            assert c.name not in D.NOT_LIVE
            if c.kind in ("float", "int"):
                assert c.low < c.high and c.low <= c.default <= c.high, (p.id, c)


def test_build_is_cached_per_parameter_set():
    D._build_cached.cache_clear()
    D.build_data("value_curve")
    D.build_data("value_curve")
    info = D._build_cached.cache_info()
    assert (info.misses, info.hits) == (1, 1)
    c = D.controls("value_curve")[0]
    D.build_data("value_curve", **{c.name: c.high})
    D.build_data("vs_payoff")
    assert D._build_cached.cache_info().misses == 3


def test_expensive_adapter_inputs_are_computed_once(monkeypatch):
    D._structures_inputs.cache_clear()
    D._build_cached.cache_clear()
    calls = []
    real = D._structures_inputs.__wrapped__

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(D, "_structures_inputs", __import__("functools").lru_cache(maxsize=None)(counting))
    for pid in ("payoff", "engine_smiles", "cost_curve"):
        D.build_data(pid)
    assert len(calls) == 1


def test_unknown_names_raise():
    with pytest.raises(ValueError, match="unknown dashboard panel"):
        D.render("no_such_panel")
    with pytest.raises(ValueError, match="no live control"):
        D.build_data("value_curve", no_such_param=1.0)
    with pytest.raises(ValueError, match="unknown dashboard tab"):
        D.panels("no_such_tab")


def test_callback_records_errors_before_reraising(monkeypatch):
    D.clear_errors()
    D._build_cached.cache_clear()

    def broken(**kw):
        raise ArithmeticError("planted")

    monkeypatch.setitem(D._ADAPTERS, "payoff", broken)
    with pytest.raises(ArithmeticError):
        D.callback("payoff")()
    assert D.errors() == (("payoff", "ArithmeticError: planted"),)
    D.clear_errors()
    D._build_cached.cache_clear()


def test_importing_the_registry_loads_no_plotting_or_widget_library():
    code = ("import sys, dlab.viz.dashboard as d; d.controls('value_curve'); "
            "print(sorted(m for m in ('matplotlib', 'ipywidgets', 'pandas') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]"
