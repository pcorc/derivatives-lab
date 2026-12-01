"""M02 import and export contract (dlab.viz.explore, dlab.viz.dashboard, dlab.analytics).

* every public name of ``dlab.viz.explore`` carries the ``xp_`` / ``Xp`` / ``plot_xp_`` prefix and is exported
  lazily by ``dlab.viz`` from that submodule; resolving the names imports no matplotlib;
* ``dlab.viz.dashboard`` is imported as a module (it adds no builders) and is not in ``dlab.viz.__all__``;
* the explore data types are frozen, keyword-only, ``eq=False`` dataclasses with a valid label;
* ``dlab.analytics`` and ``dlab.viz`` stay out of the ``dlab`` facade.

Sources: docs/milestones/M02_visualization/PLAN.md WP4, WP5; the Phase 5-8 viz export conventions
(``infra/test_p8_imports.py``).
"""
from __future__ import annotations

import dataclasses
import subprocess
import sys

import dlab
import dlab.viz as V
from dlab.core.result import validate_measure
from dlab.viz import explore


def test_explore_names_are_prefixed_and_exported_lazily_from_their_module():
    names = explore.__all__
    assert names and len(names) == len(set(names))
    for n in names:
        assert n.startswith(("xp_", "Xp", "plot_xp_")), n
        assert V._EXPORTS.get(n) == "explore", n
    assert not set(names) & {n for n, m in V._EXPORTS.items() if m != "explore"}


def test_dashboard_is_a_module_not_an_export():
    assert "dashboard" not in V._EXPORTS.values()
    assert not {"render", "callback", "controls", "PANELS"} & set(V.__all__)
    assert "analytics" not in dlab.__all__ and "viz" not in dlab.__all__


def test_resolving_explore_names_imports_no_matplotlib():
    code = ("import sys, dlab.viz as V\n"
            "[getattr(V, n) for n in V._EXPORTS if V._EXPORTS[n] == 'explore']\n"
            "import dlab.viz.dashboard\n"
            "print('matplotlib' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_explore_types_are_frozen_keyword_only_and_labelled():
    types = [getattr(explore, n) for n in explore.__all__ if n.startswith("Xp")]
    assert len(types) == 7
    for cls in types:
        p = cls.__dataclass_params__
        assert p.frozen and not p.eq and all(f.kw_only for f in dataclasses.fields(cls)), cls.__name__
        names = {f.name for f in dataclasses.fields(cls)}
        assert ("measure" in names) != ("measures" in names), cls.__name__
        f = {f.name: f for f in dataclasses.fields(cls)}.get("measure")
        if f is not None and f.default is not dataclasses.MISSING:
            validate_measure(f.default)
