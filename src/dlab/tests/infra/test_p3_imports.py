"""Phase 3 import discipline: package exports, import order and optional dependencies.

Pins the Phase 3 interface contract §12.1 ("Package ``__init__`` import order and exports"), §11
(import rules for ``dlab.viz``) and owner decision D2 (numpy + scipy core; matplotlib only in
``dlab/viz`` and ``notebooks/``, lazily; pandas only in ``dlab/data/io.py``):

* each package (``dlab.exposure``, ``dlab.attribution``, ``dlab.viz``) and
  ``dlab.attribution._schema`` imports first in a fresh interpreter;
* the same holds with the ``dlab`` facade bypassed, so each package's own import order is
  exercised (exposure-first and attribution-first both resolve the scenarios -> taylor and
  states -> book edges);
* ``import dlab`` loads ``exposure`` and ``attribution`` but never ``dlab.viz``, matplotlib or
  pandas;
* ``dlab`` exports the subpackages ``exposure`` and ``attribution`` (never the ``exposure()``
  function), and no package re-exports a name that shadows one of its submodules;
* the ``__init__`` import order is the contract's, ``attribution.taylor`` never imports
  ``dlab.exposure``, ``exposure.book`` / ``exposure.pricing`` never import ``dlab.attribution``, and
  ``states`` / ``revaluation`` / ``result`` / ``events`` import ``_schema`` but never each other.

Sources: Phase 3 interface contract §9.1, §11, §12.1; IMPLEMENTATION_PLAN.md owner decision D2;
AGENTS.md "Hard rules".
"""
from __future__ import annotations

import ast
import importlib
import os
import pathlib
import pkgutil
import subprocess
import sys
import textwrap
import types

import pytest

import dlab

PKG_ROOT = pathlib.Path(dlab.__file__).resolve().parent
SRC_ROOT = PKG_ROOT.parent
PACKAGES = ("dlab.exposure", "dlab.attribution", "dlab.viz")

#: contract §12.1: the order in which each package __init__ imports its submodules
INIT_ORDER = {
    "exposure": ("book", "pricing", "aggregation", "translate", "quality", "scenarios",
                 "p_scenarios"),            # Phase 8 contract §12.1 (G10): after scenarios
    "attribution": ("_schema", "taylor", "variance", "infographic", "states", "revaluation",
                    "result", "events", "report",
                    "recalibration",           # Phase 7 contract §12 (G10)
                    "panel", "identification", "synthetic"),  # Phase 8 contract §12.1 (G10): last
}


def _run(code: str, cwd: pathlib.Path) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter with this checkout's ``src`` first on the path (the
    numpy-1.26 run uses a relative PYTHONPATH=src, which would not resolve from ``cwd``)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC_ROOT), env.get("PYTHONPATH", "")) if p)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(cwd),
                          capture_output=True, text=True, timeout=180, env=env)


# --------------------------------------------------------------------------------------------- #
# fresh interpreter, through the dlab facade
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("first", ["dlab", "dlab.attribution._schema", *PACKAGES])
def test_each_package_imports_first_in_a_fresh_interpreter(first, tmp_path):
    code = """
        import importlib, sys
        FIRST = %r
        importlib.import_module(FIRST)
        import dlab
        assert isinstance(dlab.exposure, type(sys)) and dlab.exposure.__name__ == "dlab.exposure"
        assert isinstance(dlab.attribution, type(sys))
        assert dlab.attribution.__name__ == "dlab.attribution"
        assert dlab.attribution._schema.flag_bit("model_state_frozen") == 1 << 16
        loaded = {m.split(".")[0] for m in sys.modules}
        assert not loaded & {"matplotlib", "pandas"}, sorted(loaded & {"matplotlib", "pandas"})
        if not FIRST.startswith("dlab.viz"):
            assert "dlab.viz" not in sys.modules, "importing %%s imported dlab.viz" %% FIRST
        print("OK")
    """ % first
    res = _run(code, tmp_path)
    assert res.returncode == 0 and res.stdout.strip().endswith("OK"), res.stderr[-3000:]


def test_import_dlab_loads_exposure_and_attribution_but_not_viz_matplotlib_or_pandas(tmp_path):
    code = """
        import sys
        import dlab
        mods = set(sys.modules)
        need = {"dlab.exposure", "dlab.exposure.scenarios", "dlab.attribution",
                "dlab.attribution.report"}
        assert need <= mods, sorted(need - mods)
        assert not [m for m in mods if m == "dlab.viz" or m.startswith("dlab.viz.")]
        bad = sorted(m for m in mods if m.split(".")[0] in ("matplotlib", "pandas"))
        assert not bad, bad
        print("OK")
    """
    res = _run(code, tmp_path)
    assert res.returncode == 0 and res.stdout.strip().endswith("OK"), res.stderr[-3000:]


# --------------------------------------------------------------------------------------------- #
# fresh interpreter, facade bypassed: each package's own import order must resolve its cycles
# --------------------------------------------------------------------------------------------- #
def test_packages_import_first_with_the_facade_bypassed(tmp_path):
    """A stub ``dlab`` package (``__path__`` only, ``dlab/__init__`` not executed) lets each package
    run first on its own, so exposure-first and attribution-first are both exercised whatever order
    ``dlab/__init__`` happens to use. ``dlab*`` modules are purged between targets."""
    code = """
        import importlib, importlib.util, sys, types
        spec = importlib.util.find_spec("dlab")
        ROOT = list(spec.submodule_search_locations)
        TARGETS = ("dlab.exposure", "dlab.attribution", "dlab.attribution._schema",
                   "dlab.exposure.scenarios", "dlab.attribution.states", "dlab.viz",
                   "dlab.viz.attribution")

        def fresh():
            for m in [m for m in sys.modules if m == "dlab" or m.startswith("dlab.")]:
                del sys.modules[m]
            stub = types.ModuleType("dlab")
            stub.__path__ = ROOT
            stub.__package__ = "dlab"
            sys.modules["dlab"] = stub
            return stub

        for first in TARGETS:
            stub = fresh()
            importlib.import_module(first)
            assert not hasattr(stub, "price"), "dlab/__init__ ran (the facade was not bypassed)"
            for pkg in ("dlab.exposure", "dlab.attribution", "dlab.viz"):
                mod = importlib.import_module(pkg)
                for name in mod.__all__:
                    getattr(mod, name)
            loaded = {m.split(".")[0] for m in sys.modules}
            assert not loaded & {"matplotlib", "pandas"}, (first, sorted(loaded))
        print("OK")
    """
    res = _run(code, tmp_path)
    assert res.returncode == 0 and res.stdout.strip().endswith("OK"), res.stderr[-3000:]


# --------------------------------------------------------------------------------------------- #
# in-process: exports and shadowing
# --------------------------------------------------------------------------------------------- #
def test_dlab_exports_the_subpackages_not_the_exposure_function():
    assert "exposure" in dlab.__all__ and "attribution" in dlab.__all__
    assert "viz" not in dlab.__all__
    assert isinstance(dlab.exposure, types.ModuleType) and dlab.exposure.__name__ == "dlab.exposure"
    assert isinstance(dlab.attribution, types.ModuleType)
    assert dlab.attribution.__name__ == "dlab.attribution"
    # the aggregation entry point stays reachable, one level down
    from dlab.exposure.aggregation import exposure as exposure_fn
    assert callable(exposure_fn) and not isinstance(exposure_fn, types.ModuleType)


@pytest.mark.parametrize("pkg_name", PACKAGES)
def test_package_exports_resolve_and_never_shadow_a_submodule(pkg_name):
    pkg = importlib.import_module(pkg_name)
    subs = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__))
    assert subs, pkg_name
    assert len(pkg.__all__) == len(set(pkg.__all__)), "duplicate names in __all__"
    clash = sorted(set(pkg.__all__) & set(subs))
    assert not clash, f"{pkg_name}.__all__ re-exports submodule names {clash}"
    for name in pkg.__all__:
        obj = getattr(pkg, name)
        assert not isinstance(obj, types.ModuleType), f"{pkg_name}.{name} is a module"
        home = getattr(obj, "__module__", None)
        if isinstance(obj, (type, types.FunctionType)) and home and home.startswith(pkg_name + "."):
            # a class or function is the very object defined in its submodule
            assert getattr(importlib.import_module(home), obj.__name__) is obj, name
    for sub in subs:
        mod = importlib.import_module(f"{pkg_name}.{sub}")
        assert getattr(pkg, sub) is mod, f"{pkg_name}.{sub} is shadowed by a non-module attribute"


def test_translate_function_is_not_re_exported_under_its_submodule_name():
    import dlab.exposure as E
    assert isinstance(E.translate, types.ModuleType)
    assert callable(E.translate.translate)
    for name in ("translate_priced", "Translation", "delta_notional", "elasticity"):
        assert getattr(E, name) is getattr(E.translate, name), name
    assert "translate" not in E.__all__


def test_viz_exports_are_lazy_and_import_no_matplotlib(tmp_path):
    code = """
        import sys
        import dlab.viz as V
        assert "dlab.viz.attribution" not in sys.modules, "dlab.viz imported its submodules eagerly"
        names = list(V.__all__)
        assert {"sign_table_data", "value_curve_data", "waterfall_data", "plot_waterfall",
                "save_figure", "COMPONENT_COLORS"} <= set(names), names
        for n in names:
            getattr(V, n)
        assert set(names) <= set(dir(V))
        from dlab.viz import plot_taylor_error_heatmap, Waterfall
        import dlab.viz.attribution as VA
        assert plot_taylor_error_heatmap is VA.plot_taylor_error_heatmap
        assert Waterfall is VA.Waterfall
        bad = [m for m in sys.modules if m.split(".")[0] == "matplotlib"]
        assert not bad, bad
        try:
            V.no_such_name
        except AttributeError as exc:
            assert "no_such_name" in str(exc)
        else:
            raise SystemExit("unknown attribute did not raise AttributeError")
        print("OK")
    """
    res = _run(code, tmp_path)
    assert res.returncode == 0 and res.stdout.strip().endswith("OK"), res.stderr[-3000:]


# --------------------------------------------------------------------------------------------- #
# static: __init__ import order and the module-level import graph (contract §12.1)
# --------------------------------------------------------------------------------------------- #
def _module_level_imports(path: pathlib.Path) -> list[str]:
    """Dotted targets of module-level imports, relative ones resolved against ``dlab.<pkg>``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pkg = "dlab." + path.parent.name if path.parent != PKG_ROOT else "dlab"
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg.split(".")
                base = base[: len(base) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if node.module is None:          # "from . import x" names submodules
                out += [f"{mod}.{a.name}" for a in node.names]
            else:
                out.append(mod)
    return out


@pytest.mark.parametrize("pkg", sorted(INIT_ORDER))
def test_package_init_imports_its_submodules_in_contract_order(pkg):
    found = []
    for target in _module_level_imports(PKG_ROOT / pkg / "__init__.py"):
        parts = target.split(".")
        if len(parts) >= 3 and parts[:2] == ["dlab", pkg] and parts[2] not in found:
            found.append(parts[2])
    assert tuple(found) == INIT_ORDER[pkg], found


def test_viz_init_imports_no_submodule_at_module_level():
    targets = _module_level_imports(PKG_ROOT / "viz" / "__init__.py")
    assert not [t for t in targets if t.startswith("dlab.viz.")], targets


def test_module_level_import_graph_follows_the_contract():
    def imports(rel: str) -> list[str]:
        return _module_level_imports(PKG_ROOT / rel)

    assert not [t for t in imports("attribution/taylor.py") if t.startswith("dlab.exposure")]
    for rel in ("exposure/book.py", "exposure/pricing.py"):
        assert not [t for t in imports(rel) if t.startswith("dlab.attribution")], rel
    core4 = ("states", "revaluation", "result", "events")
    for name in core4:
        targets = imports(f"attribution/{name}.py")
        assert "dlab.attribution._schema" in targets, name
        others = [t for t in targets
                  if t.startswith("dlab.attribution.") and t.split(".")[2] in core4]
        assert not others, f"attribution.{name} imports {others} at module level"
    # nothing in the engine imports the figure package
    for path in sorted((PKG_ROOT / "exposure").glob("*.py")) + sorted(
            (PKG_ROOT / "attribution").glob("*.py")):
        assert not [t for t in _module_level_imports(path) if t.startswith("dlab.viz")], path.name
