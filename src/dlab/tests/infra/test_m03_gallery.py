"""M03 import, export and coverage contract (dlab.viz.gallery and the dashboard registry).

* every public name of ``dlab.viz.gallery`` carries the ``gl_`` / ``Gl`` / ``plot_gl_`` / ``GL_`` prefix, is
  exported lazily by ``dlab.viz`` from that module, and is unique across ``dlab.viz``; resolving them imports no
  matplotlib; each name is defined in exactly one private module of ``viz/_gallery``;
* the gallery data types are frozen, keyword-only, ``eq=False`` dataclasses with a valid label;
* every ``gl_*_data`` builder has a dashboard panel, and every panel id ``gl_<x>`` uses ``gl_<x>_data``;
* coverage: every package of ``src/dlab`` (except ``viz`` and private ones) is used by the builder module of at
  least one dashboard panel, read from the module source (``dlab.<pkg>`` or a relative ``..<pkg>`` import).

Sources: docs/milestones/M03_visualization-complete/PLAN.md (goal, design, WP3).
"""
from __future__ import annotations

import dataclasses
import inspect
import pathlib
import re
import subprocess
import sys

import dlab.viz as V
from dlab.core.result import validate_measure
from dlab.viz import dashboard as D
from dlab.viz import gallery as G

SRC = pathlib.Path(V.__file__).resolve().parents[1]
GALLERY_DIR = SRC / "viz" / "_gallery"


def test_gallery_names_are_prefixed_unique_and_exported_lazily():
    names = G.__all__
    assert names and len(names) == len(set(names))
    for n in names:
        assert n.startswith(("gl_", "Gl", "plot_gl_", "GL_")), n
        assert V._EXPORTS.get(n) == "gallery", n
    assert not set(names) & {n for n, m in V._EXPORTS.items() if m != "gallery"}
    assert set(names) == {n for n, m in V._EXPORTS.items() if m == "gallery"}


def test_each_gallery_name_comes_from_one_private_chart_module():
    modules = sorted(p.stem for p in GALLERY_DIR.glob("*.py") if p.stem != "__init__")
    for n in G.__all__:
        obj = getattr(G, n)
        home = getattr(obj, "__module__", None)
        if home is not None and not isinstance(obj, tuple):
            assert home.startswith("dlab.viz._gallery."), (n, home)
            assert home.rsplit(".", 1)[1] in modules
    builders = [n for n in G.__all__ if n.startswith("gl_") and n.endswith("_data")]
    assert len(builders) == len(modules), "one builder per chart module"


def test_resolving_gallery_names_imports_no_matplotlib():
    code = ("import sys, dlab.viz as V\n"
            "[getattr(V, n) for n in V._EXPORTS if V._EXPORTS[n] == 'gallery']\n"
            "import dlab.viz.dashboard\n"
            "print('matplotlib' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "False"


def test_gallery_types_are_frozen_keyword_only_and_labelled():
    types = [getattr(G, n) for n in G.__all__ if n.startswith("Gl")]
    assert len(types) == len([n for n in G.__all__ if n.startswith("gl_") and n.endswith("_data")])
    for cls in types:
        p = cls.__dataclass_params__
        assert p.frozen and not p.eq and all(f.kw_only for f in dataclasses.fields(cls)), cls.__name__
        fields = {f.name: f for f in dataclasses.fields(cls)}
        assert ("measure" in fields) != ("measures" in fields), cls.__name__
        f = fields.get("measure")
        if f is not None and f.default is not dataclasses.MISSING:
            validate_measure(f.default)


def test_every_gallery_builder_has_a_panel():
    builders = {n[: -len("_data")] for n in G.__all__ if n.startswith("gl_") and n.endswith("_data")}
    gl_panels = {p.id: p for p in D.PANELS if p.id.startswith("gl_")}
    assert set(gl_panels) == builders
    for pid, p in gl_panels.items():
        assert p.builder == f"gallery:{pid}_data" and p.plot == f"gallery:plot_{pid}", pid


def _packages_used_by(path: pathlib.Path) -> set[str]:
    text = path.read_text(encoding="utf-8")
    return set(re.findall(r"\bdlab\.(\w+)", text)) | set(re.findall(r"from \.{2,3}(\w+)", text))


def test_every_library_package_has_a_dashboard_panel():
    packages = sorted(d.name for d in SRC.iterdir() if d.is_dir() and (d / "__init__.py").is_file()
                      and not d.name.startswith("_") and d.name not in ("tests", "viz"))
    assert {"diagnostics", "structural", "analytics", "volforecast"} <= set(packages)
    used: set[str] = set()
    for p in D.PANELS:
        used |= _packages_used_by(pathlib.Path(inspect.getsourcefile(D._resolve(p.builder))))
    assert not set(packages) - used, f"packages with no dashboard panel: {sorted(set(packages) - used)}"
