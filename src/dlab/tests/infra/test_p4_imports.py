"""Phase 4 import discipline: package exports, import order and optional dependencies.

Pins the Phase 4 interface contract §13.1 ("Import order and exports"), §12 (import rules for
``dlab.viz.structures``) and owner decision D2 (numpy + scipy core; matplotlib only in
``dlab/viz`` and ``notebooks/``, lazily; pandas only in ``dlab/data/io.py``):

* ``dlab``, ``dlab.structures``, every structures submodule and ``dlab.viz.structures`` import
  first in a fresh interpreter, through the ``dlab`` facade;
* the same holds with the ``dlab`` facade bypassed, and with the ``dlab.structures`` package
  ``__init__`` bypassed too, so no submodule relies on a sibling that the package ``__init__``
  happens to load first;
* ``import dlab`` loads ``dlab.structures`` (all eleven submodules, ``ladder`` included since Phase 6
  gate G0) but never ``dlab.viz``, matplotlib or pandas;
* ``dlab`` exports the ``structures`` subpackage; ``dlab.structures.__all__`` is exactly the
  contract's public-export table, every name is the object defined in its submodule, and no name
  shadows a submodule (``mark`` / ``marks`` / ``roll`` / ... stay modules);
* ``dlab/structures/__init__`` imports its submodules in the contract order (``_schema``,
  ``definitions``, ``marks``, ``pricing``, ``ladder`` (Phase 6 contract §1.2), ``bridge``,
  ``fixtures``, ``roll``, ``mark``, ``sensitivity``, ``scenarios``);
* the module-level import graph: ``structures`` imports ``dlab.exposure`` (book, pricing,
  aggregation, scenarios) and ``dlab.attribution.events`` only from those packages; neither
  ``exposure`` nor ``attribution`` imports ``structures``; nothing in ``structures`` imports
  ``dlab.viz``; ``viz.structures`` imports ``structures`` and ``viz.attribution``;
* ``dlab.viz`` exports the ``viz.structures`` names lazily, and resolving them imports no
  matplotlib.

Sources: Phase 4 interface contract §12, §13.1, §13.2 item 5; Phase 3 contract §12.1 (the
INIT_ORDER pattern of ``tests/infra/test_p3_imports.py``); IMPLEMENTATION_PLAN.md owner decision
D2; AGENTS.md "Hard rules".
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

#: contract §13.1: the order in which dlab/structures/__init__ imports its submodules
#: (Phase 6 contract §1.2: ``ladder`` joins after ``pricing`` at G0 as a stub; B9 fills it at G9)
INIT_ORDER = ("_schema", "definitions", "marks", "pricing", "ladder", "bridge", "fixtures", "roll",
              "mark", "sensitivity", "scenarios")

#: contract §13.1 "Public exports" (``_schema``: the typed exceptions only)
EXPORTS = {
    "_schema": ("StructureError", "PlugExistenceError", "DeepLegError", "MarksArbitrageError",
                "ClockError"),
    "definitions": ("Leg", "BufferCapTerms", "SetStructure", "Clock", "LegRow", "RollResult",
                    "MarkResult", "sleeve_value", "structure_instant"),
    "marks": ("VolMarks", "FlatVol", "LogMoneynessSkew", "PerLegMarks", "ShiftedMarks",
              "CalibratedSurfaceAdapter"),
    "pricing": ("PackagePricer", "BSMarksPricer", "LatticePricer", "FDMPricer", "MertonPricer",
                "HestonPricer", "DeepLegCheck", "deep_leg_check", "SmileResult", "implied_smile",
                "variance_matched_sigma"),
    # Phase 6 contract §1.2 / §10.1 (G0 stub; the same names when B9 lands the real module at G9)
    "ladder": ("QuoteLadder", "LadderPricer", "LadderArbitrageError"),
    "bridge":("structure_book", "structure_policy", "structure_snapshot", "price_structure",
               "StructurePricing"),
    "fixtures": ("TICKET_A", "TICKET_B", "MOCK_MARKET", "F5_MARK", "F1_PARAMS", "F2_PARAMS",
                 "ticket_a_terms", "ticket_b_structure", "ticket_b_terms", "mock_skew", "f5_skew",
                 "mock_pricers", "f5_pricer", "ticket_b_d6_pricer"),
    "roll": ("solve_plug",),
    "mark": ("mark_structure", "payoff_profile", "mark_curve", "PayoffProfile", "MarkCurve"),
    "sensitivity": ("cap_curve", "leg_bump_jacobian", "compare_engines", "method_check",
                    "CapCurve", "LegJacobian", "EngineRow", "EngineTable", "MethodCheck"),
    "scenarios": ("structure_scenario_grid", "StructureGrid"),
}

#: contract §12 / B6: the dlab.viz.structures names exported lazily by dlab.viz
VIZ_STRUCTURES_EXPORTS = (
    "ConvergenceData", "binomial_convergence_data", "DynamicsSmiles", "dynamics_smile_data",
    "CostCurve", "cost_curve_data", "PayoffFigureData", "payoff_figure_data", "MarkWalkData",
    "mark_walk_data", "EngineSmileData", "engine_smile_data", "CapCurvePanels", "cap_curve_panels",
    "format_blotter", "format_t1", "format_t2", "format_t3", "plot_binomial_convergence",
    "plot_dynamics_smiles", "plot_cost_curve", "plot_payoff", "plot_mark_walk",
    "plot_engine_smiles", "plot_cap_curves",
)


def _run(code: str, cwd: pathlib.Path) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter with this checkout's ``src`` first on the path (the
    numpy-1.26 run uses a relative PYTHONPATH=src, which would not resolve from ``cwd``)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC_ROOT), env.get("PYTHONPATH", "")) if p)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(cwd),
                          capture_output=True, text=True, timeout=180, env=env)


def _ok(res: subprocess.CompletedProcess) -> None:
    assert res.returncode == 0 and res.stdout.strip().endswith("OK"), (res.stdout[-2000:]
                                                                      + res.stderr[-3000:])


# --------------------------------------------------------------------------------------------- #
# fresh interpreter, through the dlab facade
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("first", ["dlab", "dlab.structures", "dlab.viz.structures"])
def test_each_package_imports_first_in_a_fresh_interpreter(first, tmp_path):
    code = """
        import importlib, sys
        FIRST = %r
        importlib.import_module(FIRST)
        import dlab
        assert isinstance(dlab.structures, type(sys))
        assert dlab.structures.__name__ == "dlab.structures"
        assert dlab.structures.solve_plug is dlab.structures.roll.solve_plug
        loaded = {m.split(".")[0] for m in sys.modules}
        assert not loaded & {"matplotlib", "pandas"}, sorted(loaded & {"matplotlib", "pandas"})
        if not FIRST.startswith("dlab.viz"):
            assert "dlab.viz" not in sys.modules, "importing %%s imported dlab.viz" %% FIRST
        print("OK")
    """ % first
    _ok(_run(code, tmp_path))


def test_every_structures_submodule_imports_first_through_the_facade(tmp_path):
    """Each submodule as the first import (``dlab*`` purged between targets), so any import
    order the package ``__init__`` and ``dlab/__init__`` can meet resolves."""
    code = """
        import importlib, sys
        ORDER = %r
        for sub in ORDER:
            for m in [m for m in sys.modules if m == "dlab" or m.startswith("dlab.")]:
                del sys.modules[m]
            importlib.import_module("dlab.structures." + sub)
            import dlab
            pkg = sys.modules["dlab.structures"]
            missing = [s for s in ORDER if "dlab.structures." + s not in sys.modules]
            assert not missing, (sub, missing)
            for name in pkg.__all__:
                getattr(pkg, name)
            loaded = {m.split(".")[0] for m in sys.modules}
            assert not loaded & {"matplotlib", "pandas"}, (sub, sorted(loaded))
            assert "dlab.viz" not in sys.modules, sub
        print("OK")
    """ % (INIT_ORDER,)
    _ok(_run(code, tmp_path))


def test_import_dlab_loads_structures_but_not_viz_matplotlib_or_pandas(tmp_path):
    code = """
        import sys
        import dlab
        mods = set(sys.modules)
        need = {"dlab.structures"} | {"dlab.structures." + s for s in %r}
        assert need <= mods, sorted(need - mods)
        assert not [m for m in mods if m == "dlab.viz" or m.startswith("dlab.viz.")]
        bad = sorted(m for m in mods if m.split(".")[0] in ("matplotlib", "pandas"))
        assert not bad, bad
        print("OK")
    """ % (INIT_ORDER,)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# fresh interpreter, facade bypassed
# --------------------------------------------------------------------------------------------- #
@pytest.mark.slow
def test_structures_imports_first_with_the_facade_bypassed(tmp_path):
    """A stub ``dlab`` package (``__path__`` only, ``dlab/__init__`` not executed): the structures
    package, each of its submodules and ``dlab.viz.structures`` import first on their own, and
    every exported name resolves. ``dlab*`` modules are purged between targets. Slow: 13 fresh
    imports of the structures stack in one subprocess, measured 3-7 s (review R5-11; AGENTS:
    tests above 5 s are marked slow)."""
    code = """
        import importlib, importlib.util, sys, types
        spec = importlib.util.find_spec("dlab")
        ROOT = list(spec.submodule_search_locations)
        TARGETS = ("dlab.structures",) + tuple("dlab.structures." + s for s in %r) + (
            "dlab.viz.structures", "dlab.viz")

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
            for pkg in ("dlab.structures", "dlab.viz"):
                mod = importlib.import_module(pkg)
                for name in mod.__all__:
                    getattr(mod, name)
            loaded = {m.split(".")[0] for m in sys.modules}
            assert not loaded & {"matplotlib", "pandas"}, (first, sorted(loaded))
        print("OK")
    """ % (INIT_ORDER,)
    _ok(_run(code, tmp_path))


def test_each_submodule_imports_with_the_package_init_bypassed(tmp_path):
    """Stub ``dlab`` AND stub ``dlab.structures`` (``__path__`` only): each submodule imports on
    its own module-level imports alone, so none relies on a sibling that the package ``__init__``
    loads before it. Also pins that ``fixtures`` loads neither ``marks`` nor ``pricing`` (its
    pricer builders import them lazily, contract §3.2)."""
    code = """
        import importlib, importlib.util, sys, types
        ROOT = list(importlib.util.find_spec("dlab").submodule_search_locations)
        SROOT = list(importlib.util.find_spec("dlab.structures").submodule_search_locations)
        ORDER = %r

        def fresh():
            for m in [m for m in sys.modules if m == "dlab" or m.startswith("dlab.")]:
                del sys.modules[m]
            for name, path in (("dlab", ROOT), ("dlab.structures", SROOT)):
                stub = types.ModuleType(name)
                stub.__path__ = path
                stub.__package__ = name
                sys.modules[name] = stub

        for sub in ORDER:
            fresh()
            mod = importlib.import_module("dlab.structures." + sub)
            for name in getattr(mod, "__all__", ()):
                getattr(mod, name)
            if sub == "fixtures":
                lazy = [m for m in ("dlab.structures.marks", "dlab.structures.pricing")
                        if m in sys.modules]
                assert not lazy, lazy
        print("OK")
    """ % (INIT_ORDER,)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# in-process: exports and shadowing
# --------------------------------------------------------------------------------------------- #
def test_dlab_exports_the_structures_subpackage():
    assert "structures" in dlab.__all__
    assert isinstance(dlab.structures, types.ModuleType)
    assert dlab.structures.__name__ == "dlab.structures"
    assert "viz" not in dlab.__all__
    # the subpackage joins after exposure and attribution (contract §13.1)
    order = dlab.__all__
    assert order.index("structures") > order.index("attribution") > order.index("exposure")


def test_structures_all_is_the_contract_export_table():
    import dlab.structures as S
    expected = [n for names in EXPORTS.values() for n in names]
    assert len(S.__all__) == len(set(S.__all__)), "duplicate names in dlab.structures.__all__"
    assert sorted(S.__all__) == sorted(expected)
    for sub, names in EXPORTS.items():
        mod = importlib.import_module(f"dlab.structures.{sub}")
        if sub == "_schema":
            assert set(names) <= set(mod.__all__), sub
        else:
            assert sorted(mod.__all__) == sorted(names), sub
        for name in names:
            assert getattr(S, name) is getattr(mod, name), f"{name} is not {sub}.{name}"
    # the shared constants stay in _schema (not re-exported by the package)
    for const in ("CONTRACT_MULTIPLIER", "BP", "DEFAULT_BRACKET", "DOLLAR_KEYS", "UNITS"):
        assert const not in S.__all__ and hasattr(S._schema, const), const


@pytest.mark.parametrize("pkg_name", ["dlab.structures", "dlab.viz"])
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
            assert getattr(importlib.import_module(home), obj.__name__) is obj, name
    for sub in subs:
        mod = importlib.import_module(f"{pkg_name}.{sub}")
        assert getattr(pkg, sub) is mod, f"{pkg_name}.{sub} is shadowed by a non-module attribute"


def test_submodule_names_stay_modules():
    """Contract §13.1: no package re-exports a function under the name of a submodule."""
    import dlab.structures as S
    for sub in ("mark", "marks", "roll", "pricing", "bridge", "fixtures", "sensitivity",
                "scenarios", "definitions"):
        assert isinstance(getattr(S, sub), types.ModuleType), sub
        assert sub not in S.__all__, sub
    assert callable(S.mark.mark_structure) and callable(S.roll.solve_plug)


def test_viz_exports_the_structures_names_lazily_and_imports_no_matplotlib(tmp_path):
    code = """
        import sys
        import dlab.viz as V
        assert "dlab.viz.structures" not in sys.modules, "dlab.viz imported viz.structures eagerly"
        NAMES = %r
        assert set(NAMES) <= set(V.__all__), sorted(set(NAMES) - set(V.__all__))
        from dlab.viz import format_t1, plot_cap_curves, EngineSmileData
        import dlab.viz.structures as VS
        assert sorted(VS.__all__) == sorted(NAMES), sorted(set(VS.__all__) ^ set(NAMES))
        assert format_t1 is VS.format_t1 and plot_cap_curves is VS.plot_cap_curves
        assert EngineSmileData is VS.EngineSmileData
        for n in NAMES:
            assert getattr(V, n) is getattr(VS, n), n
        assert set(NAMES) <= set(dir(V))
        bad = [m for m in sys.modules if m.split(".")[0] == "matplotlib"]
        assert not bad, bad
        print("OK")
    """ % (VIZ_STRUCTURES_EXPORTS,)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# static: __init__ import order and the module-level import graph (contract §13.1)
# --------------------------------------------------------------------------------------------- #
def _module_level_imports(path: pathlib.Path) -> list[str]:
    """Dotted targets of module-level imports, relative ones resolved against the package."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.relative_to(PKG_ROOT).with_suffix("").parts
    pkg_parts = ["dlab", *rel[:-1]]          # the package that holds ``path`` (or its __init__)
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            if node.module is None:          # "from . import x" names submodules
                out += [f"{mod}.{a.name}" for a in node.names]
            else:
                out.append(mod)
    return out


def test_structures_init_imports_its_submodules_in_contract_order():
    found: list[str] = []
    for target in _module_level_imports(PKG_ROOT / "structures" / "__init__.py"):
        parts = target.split(".")
        if len(parts) >= 3 and parts[:2] == ["dlab", "structures"] and parts[2] not in found:
            found.append(parts[2])
    assert tuple(found) == INIT_ORDER, found
    on_disk = sorted(p.stem for p in (PKG_ROOT / "structures").glob("*.py") if p.stem != "__init__")
    assert sorted(INIT_ORDER) == on_disk, "a structures submodule is missing from the import order"


def test_dlab_init_imports_structures_after_exposure_and_attribution():
    targets = _module_level_imports(PKG_ROOT / "__init__.py")
    assert "dlab.structures" in targets
    assert targets.index("dlab.structures") > max(targets.index("dlab.exposure"),
                                                  targets.index("dlab.attribution"))
    assert not [t for t in targets if t.startswith("dlab.viz")], targets


def test_module_level_import_graph_follows_the_contract():
    structures = sorted((PKG_ROOT / "structures").glob("*.py"))
    used: set[str] = set()
    for path in structures:
        targets = _module_level_imports(path)
        assert not [t for t in targets if t.startswith("dlab.viz")], path.name
        assert not [t for t in targets if t.split(".")[0] in ("matplotlib", "pandas")], path.name
        used |= {t for t in targets if t.startswith(("dlab.exposure", "dlab.attribution"))}
    assert {"dlab.exposure.book", "dlab.exposure.pricing", "dlab.exposure.aggregation",
            "dlab.exposure.scenarios", "dlab.attribution.events"} <= used, sorted(used)
    from_attribution = sorted(t for t in used if t.startswith("dlab.attribution"))
    assert from_attribution == ["dlab.attribution.events"], from_attribution
    # neither exposure nor attribution imports structures (no cycle)
    for path in sorted((PKG_ROOT / "exposure").glob("*.py")) + sorted(
            (PKG_ROOT / "attribution").glob("*.py")):
        assert not [t for t in _module_level_imports(path)
                    if t.startswith("dlab.structures")], path.name
    # viz.structures imports structures and viz.attribution; viz/__init__ imports no submodule
    viz = _module_level_imports(PKG_ROOT / "viz" / "structures.py")
    assert any(t.startswith("dlab.structures.") for t in viz), viz
    assert "dlab.viz.attribution" in viz, viz
    assert not [t for t in viz if t.split(".")[0] in ("matplotlib", "pandas")], viz
    init = _module_level_imports(PKG_ROOT / "viz" / "__init__.py")
    assert not [t for t in init if t.startswith("dlab.viz.")], init
