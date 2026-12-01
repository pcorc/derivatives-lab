"""Phase 5 import discipline: package exports, import order and the module-level import graph.

Pins the Phase 5 interface contract §11 ("tests/infra/test_p5_imports.py" and "Exports at G10"),
decision V1 (``dlab.models.paths`` imports nothing from ``monte_carlo`` / ``merton`` / ``heston``),
§3 "Import rule" (``measures`` imports ``vol`` / ``greeks.bsm`` / ``data.schemas`` / ``exposure``
only inside functions), §1.1 (``diagnostics`` imports no ``dlab.models`` at module level), §10
(viz export names unique) and owner decision D2 (numpy + scipy core; matplotlib only in
``dlab/viz`` and ``notebooks/``, lazily; pandas only in ``dlab/data/io.py``):

* each Phase 5 module (``dlab.models.paths``, ``perpetuals``, ``barriers``, ``exercise``,
  ``dlab.varswaps``, ``dlab.structural``, ``dlab.diagnostics``, ``dlab.measures``) imports first in
  a fresh interpreter, through the facade and with the facade (and the package ``__init__``)
  bypassed;
* ``import dlab`` loads ``varswaps`` and ``structural`` (every submodule) and the new
  ``dlab.models`` modules, but never ``dlab.viz``, matplotlib or pandas;
* every package ``__all__`` is exactly the contract's export list, every name is the object defined
  in its submodule, and no package re-exports a name under one of its submodule names;
* the package ``__init__`` import orders (``varswaps``: conventions, notional, realized,
  fair_strike, mtm, hedging_sim, jumps; ``structural``: bs1973, warrants; ``models``: the Phase 1-4
  engines, then paths, perpetuals, barriers, exercise; ``dlab``: varswaps and structural after
  structures);
* the module-level import graph of the contract;
* ``dlab.viz`` exports the Phase 5 figure names lazily, uniquely, without importing matplotlib.

The Phase 3 / Phase 4 import-order pins (``test_p3_imports.py``, ``test_p4_imports.py``) stay as
they are; this file adds the Phase 5 rules only.

Sources: Phase 5 interface contract §1.1, §3, §10, §11, §12.4; Phase 4 contract §13.1 (the pattern
of ``tests/infra/test_p4_imports.py``); IMPLEMENTATION_PLAN.md owner decision D2; AGENTS.md "Hard
rules".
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

#: contract §11: the Phase 5 modules that must import first in a fresh interpreter
P5_MODULES = ("dlab.models.paths", "dlab.models.perpetuals", "dlab.models.barriers",
              "dlab.models.exercise", "dlab.varswaps", "dlab.structural", "dlab.diagnostics",
              "dlab.measures")

#: contract §11 "Exports at G10": package -> (submodule import order, export list in order)
VARSWAPS_ORDER = ("conventions", "notional", "realized", "fair_strike", "mtm", "hedging_sim",
                  "jumps", "convexity")  # Phase 7 G0: convexity (stub until B9)
VARSWAPS_EXPORTS = (
    "VarSwapTerms", "to_var_points", "from_var_points", "to_vol_points", "from_vol_points",
    "expected_observations", "vega_to_variance_notional", "variance_to_vega_notional", "payoff",
    "tangent_payoff", "linearization_gap", "realized_variance", "RealizedVariance",
    "fair_strike_from_mfiv", "fair_strike_from_prices", "fair_strike_from_chain", "FairStrike",
    "mark_variance_swap", "VarSwapMark", "expected_accumulator", "continuous_accumulator",
    "AccumulatorExpectation", "option_hedge_sim", "HedgeSimResult", "hedge_error_study",
    "HedgeErrorStudy", "log_contract_replication", "LogContractReplication", "jump_bias",
    "JumpBias",
    # Phase 7 contract §12 (G10): the convexity names are appended
    "cir_laplace", "integrated_variance_moments", "IVMoments", "vol_swap_strike", "VolSwapStrike",
    "brockhaus_long", "BrockhausLong", "discrete_monitoring_ratio", "capped_variance_expectation",
    "CappedVariance",
)
STRUCTURAL_ORDER = ("bs1973", "warrants")
STRUCTURAL_EXPORTS = ("structural_value", "StructuralResult", "CompoundOptionError",
                      "warrant_price", "warrant_price_doubling", "warrant_price_from_equity",
                      "WarrantResult")
DIAGNOSTICS_EXPORTS = ("rational_bounds_report", "check_chain", "check_snapshot", "check_model",
                       "check_portfolio", "BoundsReport", "Finding", "TolerancePolicy",
                       "CHECK_IDS")
MEASURES_NEW = ("mfiv_from_prices", "MFIVResult", "mfiv_term_structure", "MFIVTermStructure",
                "interpolate_total_variance", "log_contract_variance", "QuadratureVariance",
                "algorithm_e", "AlgorithmEResult")
MODELS_P1_P4 = ("black_scholes", "binomial", "monte_carlo", "finite_difference", "approximations",
                "merton", "heston")
MODELS_P5 = ("paths", "perpetuals", "barriers", "exercise",
             "bachelier",  # Phase 8 G0: bachelier (stub until B1)
             "lsm", "bates")  # milestone M04: appended after bachelier

#: contract §11: submodule names no package may re-export a function under
SUBMODULE_NAMES = ("paths", "perpetuals", "barriers", "exercise", "conventions", "notional",
                   "realized", "fair_strike", "mtm", "hedging_sim", "jumps", "bs1973", "warrants",
                   "rational_bounds", "convexity")  # Phase 7 G0: convexity

#: contract §10: the Phase 5 figure names exported lazily by dlab.viz, per defining submodule
VIZ_P5_EXPORTS = {
    "varswaps": ("VsPayoffData", "vs_payoff_data", "VsStripWeightsData", "vs_strip_weights_data",
                 "VsGammaPnLData", "vs_gamma_pnl_data", "VsReplicationErrorData",
                 "vs_replication_error_data", "plot_vs_payoff", "plot_vs_strip_weights",
                 "plot_vs_gamma_pnl", "plot_vs_replication_error", "VsJensenGapData",
                 "vs_jensen_gap_data", "plot_vs_jensen_gap"),
    "merton1973": ("Me73Figure1Data", "me73_figure1_data", "Me73Figure2Data", "me73_figure2_data",
                   "Me73Figure3Data", "me73_figure3_data", "Me73Figure4Data", "me73_figure4_data",
                   "plot_me73_figure1", "plot_me73_figure2", "plot_me73_figure3",
                   "plot_me73_figure4"),
    "bs1973": ("Bs73Figure1Data", "bs73_figure1_data", "Bs73HedgingIllustration",
               "bs73_hedging_illustration", "Bs73HedgingConvergenceData",
               "bs73_hedging_convergence_data", "format_bs73_hedging_table", "plot_bs73_figure1",
               "plot_bs73_hedging_convergence"),
}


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
@pytest.mark.parametrize("first", P5_MODULES)
def test_each_phase5_module_imports_first_in_a_fresh_interpreter(first, tmp_path):
    """The module as the first import in a fresh interpreter, then the facade; the Phase 5 exports
    resolve and nothing loads dlab.viz, matplotlib or pandas (one subprocess per module, so each
    test stays well under 5 s)."""
    code = """
        import importlib, sys
        FIRST = %r
        importlib.import_module(FIRST)
        import dlab
        assert isinstance(dlab.varswaps, type(sys)) and dlab.varswaps.__name__ == "dlab.varswaps"
        assert isinstance(dlab.structural, type(sys))
        assert dlab.varswaps.jump_bias is dlab.varswaps.jumps.jump_bias
        assert dlab.structural.structural_value is dlab.structural.bs1973.structural_value
        assert dlab.diagnostics.check_chain is dlab.diagnostics.rational_bounds.check_chain
        assert dlab.models.paths.simulate_paths.__module__ == "dlab.models.paths"
        loaded = {m.split(".")[0] for m in sys.modules}
        assert not loaded & {"matplotlib", "pandas"}, sorted(loaded & {"matplotlib", "pandas"})
        assert "dlab.viz" not in sys.modules, ("importing this module imported dlab.viz", FIRST)
        print("OK")
    """ % (first,)
    _ok(_run(code, tmp_path))


def test_import_dlab_loads_varswaps_structural_and_the_new_models(tmp_path):
    code = """
        import sys
        import dlab
        mods = set(sys.modules)
        need = ({"dlab.varswaps", "dlab.structural", "dlab.diagnostics.rational_bounds"}
                | {"dlab.varswaps." + s for s in %r}
                | {"dlab.structural." + s for s in %r}
                | {"dlab.models." + s for s in %r})
        assert need <= mods, sorted(need - mods)
        assert not [m for m in mods if m == "dlab.viz" or m.startswith("dlab.viz.")]
        bad = sorted(m for m in mods if m.split(".")[0] in ("matplotlib", "pandas"))
        assert not bad, bad
        print("OK")
    """ % (VARSWAPS_ORDER, STRUCTURAL_ORDER, MODELS_P5)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# fresh interpreter, facade (and package __init__) bypassed
# --------------------------------------------------------------------------------------------- #
_BYPASS_GROUPS = {
    "packages": P5_MODULES,
    "submodules": tuple("dlab.varswaps." + s for s in VARSWAPS_ORDER)
    + tuple("dlab.structural." + s for s in STRUCTURAL_ORDER) + ("dlab.diagnostics.rational_bounds",),
}


@pytest.mark.parametrize("group", sorted(_BYPASS_GROUPS))
def test_phase5_modules_import_first_with_the_facade_bypassed(group, tmp_path):
    """A stub ``dlab`` package (``__path__`` only, ``dlab/__init__`` not executed): each Phase 5
    module and package imports first on its own, and every exported name resolves. ``dlab*``
    modules are purged between targets."""
    code = """
        import importlib, importlib.util, sys, types
        ROOT = list(importlib.util.find_spec("dlab").submodule_search_locations)
        TARGETS = %r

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
            mod = importlib.import_module(first)
            assert not hasattr(stub, "price"), "dlab/__init__ ran (the facade was not bypassed)"
            for name in getattr(mod, "__all__", ()):
                getattr(mod, name)
            loaded = {m.split(".")[0] for m in sys.modules}
            assert not loaded & {"matplotlib", "pandas"}, (first, sorted(loaded))
            assert "dlab.viz" not in sys.modules, first
        print("OK")
    """ % (_BYPASS_GROUPS[group],)
    _ok(_run(code, tmp_path))


def test_each_submodule_imports_with_the_package_init_bypassed(tmp_path):
    """Stub ``dlab`` AND stub ``dlab.varswaps`` / ``dlab.structural`` / ``dlab.models`` /
    ``dlab.diagnostics`` (``__path__`` only): each submodule imports on its own module-level imports
    alone, so none relies on a sibling the package ``__init__`` loads before it."""
    code = """
        import importlib, importlib.util, sys, types
        ROOT = list(importlib.util.find_spec("dlab").submodule_search_locations)
        PKGS = {p: list(importlib.util.find_spec(p).submodule_search_locations)
                for p in ("dlab.varswaps", "dlab.structural", "dlab.models", "dlab.diagnostics")}
        TARGETS = (tuple("dlab.varswaps." + s for s in %r) + tuple("dlab.structural." + s for s in %r)
                   + tuple("dlab.models." + s for s in %r) + ("dlab.diagnostics.rational_bounds",))

        def fresh():
            for m in [m for m in sys.modules if m == "dlab" or m.startswith("dlab.")]:
                del sys.modules[m]
            for name, path in (("dlab", ROOT), *PKGS.items()):
                stub = types.ModuleType(name)
                stub.__path__ = path
                stub.__package__ = name
                sys.modules[name] = stub

        for target in TARGETS:
            fresh()
            mod = importlib.import_module(target)
            for name in getattr(mod, "__all__", ()):
                getattr(mod, name)
        print("OK")
    """ % (VARSWAPS_ORDER, STRUCTURAL_ORDER, MODELS_P5)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# in-process: exports, identity and shadowing
# --------------------------------------------------------------------------------------------- #
def test_dlab_exports_varswaps_and_structural_after_structures():
    for name in ("varswaps", "structural"):
        assert name in dlab.__all__, name
        mod = getattr(dlab, name)
        assert isinstance(mod, types.ModuleType) and mod.__name__ == f"dlab.{name}"
    order = dlab.__all__
    assert order.index("structural") == order.index("varswaps") + 1
    assert order.index("varswaps") == order.index("structures") + 1
    assert "viz" not in dlab.__all__
    assert len(order) == len(set(order))


@pytest.mark.parametrize("pkg_name,subs,exports", [
    ("dlab.varswaps", VARSWAPS_ORDER, VARSWAPS_EXPORTS),
    ("dlab.structural", STRUCTURAL_ORDER, STRUCTURAL_EXPORTS),
])
def test_new_package_all_is_the_contract_export_list(pkg_name, subs, exports):
    pkg = importlib.import_module(pkg_name)
    assert list(pkg.__all__) == list(exports)
    homes = {}
    for sub in subs:
        mod = importlib.import_module(f"{pkg_name}.{sub}")
        for name in getattr(mod, "__all__", ()):
            homes.setdefault(name, sub)
    for name in exports:
        assert name in homes, f"{name} is in no submodule __all__"
        assert getattr(pkg, name) is getattr(importlib.import_module(f"{pkg_name}.{homes[name]}"),
                                             name), name


def test_diagnostics_exports_the_battery_from_rational_bounds():
    import dlab.diagnostics as D
    from dlab.diagnostics import rational_bounds as RB
    assert list(D.__all__) == list(DIAGNOSTICS_EXPORTS)
    for name in DIAGNOSTICS_EXPORTS:
        assert getattr(D, name) is getattr(RB, name), name
        assert name in RB.__all__, name
    # the legacy dotted name of Phase 1 is unchanged (TR-BASE-09, TR-P1-06)
    assert D.rational_bounds_report.__module__ == "dlab.diagnostics.rational_bounds"
    assert isinstance(D.rational_bounds, types.ModuleType)


def test_measures_and_black_scholes_carry_the_new_names():
    import dlab.measures as Ms
    from dlab.models import black_scholes
    assert set(MEASURES_NEW) <= set(Ms.__all__), sorted(set(MEASURES_NEW) - set(Ms.__all__))
    assert len(Ms.__all__) == len(set(Ms.__all__))
    # the Phase 1-4 names stay exported (append-only)
    for legacy in ("q_density_from_calls", "p_density_lognormal", "fear_ratio",
                   "model_free_implied_variance", "variance_risk_premium", "heston_p_to_q",
                   "heston_q_to_p"):
        assert legacy in Ms.__all__, legacy
    assert black_scholes.__all__[:4] == ["price", "black76_price", "d1", "d2"]
    assert "price_generalized" in black_scholes.__all__


def test_models_appends_the_phase5_modules_in_contract_order():
    import dlab.models as Mo
    assert tuple(Mo.__all__) == MODELS_P1_P4 + MODELS_P5
    for name in Mo.__all__:
        assert isinstance(getattr(Mo, name), types.ModuleType), name
        assert getattr(Mo, name) is importlib.import_module(f"dlab.models.{name}"), name


@pytest.mark.parametrize("pkg_name", ["dlab.varswaps", "dlab.structural", "dlab.diagnostics",
                                      "dlab.models", "dlab.viz"])
def test_package_exports_resolve_and_never_shadow_a_submodule(pkg_name):
    pkg = importlib.import_module(pkg_name)
    subs = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__))
    assert subs, pkg_name
    assert len(pkg.__all__) == len(set(pkg.__all__)), "duplicate names in __all__"
    if pkg_name != "dlab.models":           # dlab.models exports its submodules, by design
        clash = sorted(set(pkg.__all__) & set(subs))
        assert not clash, f"{pkg_name}.__all__ re-exports submodule names {clash}"
        for name in pkg.__all__:
            obj = getattr(pkg, name)
            assert not isinstance(obj, types.ModuleType), f"{pkg_name}.{name} is a module"
            home = getattr(obj, "__module__", None)
            if isinstance(obj, (type, types.FunctionType)) and home and home.startswith(
                    pkg_name + "."):
                assert getattr(importlib.import_module(home), obj.__name__) is obj, name
    for sub in subs:
        mod = importlib.import_module(f"{pkg_name}.{sub}")
        assert getattr(pkg, sub) is mod, f"{pkg_name}.{sub} is shadowed by a non-module attribute"


def test_no_package_reexports_a_function_under_a_submodule_name():
    """Contract §11: ``paths``, ``perpetuals``, ``barriers``, ``exercise``, ``conventions``,
    ``notional``, ``realized``, ``fair_strike``, ``mtm``, ``hedging_sim``, ``jumps``, ``bs1973``,
    ``warrants``, ``rational_bounds`` stay modules wherever they are reachable."""
    import dlab.diagnostics
    import dlab.models
    import dlab.structural
    import dlab.varswaps
    for pkg in (dlab, dlab.models, dlab.varswaps, dlab.structural, dlab.diagnostics):
        for name in SUBMODULE_NAMES:
            obj = getattr(pkg, name, None)
            if obj is not None:
                assert isinstance(obj, types.ModuleType), f"{pkg.__name__}.{name} is not a module"
            if pkg is not dlab.models:
                assert name not in pkg.__all__, f"{pkg.__name__}.__all__ lists {name}"
    assert callable(dlab.varswaps.notional.payoff) and dlab.varswaps.payoff is (
        dlab.varswaps.notional.payoff)
    assert callable(dlab.models.paths.simulate_paths)


# --------------------------------------------------------------------------------------------- #
# viz: lazy, unique Phase 5 names
# --------------------------------------------------------------------------------------------- #
def test_viz_phase5_names_are_unique_and_map_to_their_defining_submodule():
    import dlab.viz as V
    exports = V._EXPORTS
    for sub, names in VIZ_P5_EXPORTS.items():
        mod = importlib.import_module(f"dlab.viz.{sub}")
        assert sorted(mod.__all__) == sorted(names), sub
        for name in names:
            assert exports.get(name) == sub, (name, exports.get(name))
    # no Phase 5 name is also exported by another viz submodule (dict.fromkeys would merge them
    # silently); the Phase 3 re-export of _style.COMPONENT_COLORS by viz.attribution is by design
    p5_names = {n: sub for sub, names in VIZ_P5_EXPORTS.items() for n in names}
    assert len(p5_names) == sum(len(v) for v in VIZ_P5_EXPORTS.values()), "duplicate P5 viz name"
    for sub in sorted({*exports.values()} | {m.name for m in pkgutil.iter_modules(V.__path__)}):
        mod = importlib.import_module(f"dlab.viz.{sub}")
        for name in getattr(mod, "__all__", ()):
            if name in p5_names:
                assert p5_names[name] == sub, f"{name} exported by viz.{p5_names[name]} and viz.{sub}"
    # the prefixes of contract §10 keep the Phase 5 names apart from Phase 3 / 4 ones
    for name in (n for names in VIZ_P5_EXPORTS.values() for n in names):
        low = name.lower()
        assert any(t in low for t in ("vs_", "vs", "me73", "bs73")), name
    assert len(V.__all__) == len(set(V.__all__)) == len(exports)


def test_viz_exports_the_phase5_names_lazily_and_imports_no_matplotlib(tmp_path):
    code = """
        import sys
        import dlab.viz as V
        for sub in ("varswaps", "merton1973", "bs1973"):
            assert "dlab.viz." + sub not in sys.modules, ("dlab.viz imported eagerly", sub)
        EXP = %r
        names = [n for ns in EXP.values() for n in ns]
        assert set(names) <= set(V.__all__), sorted(set(names) - set(V.__all__))
        import importlib
        for sub, ns in EXP.items():
            mod = importlib.import_module("dlab.viz." + sub)
            for n in ns:
                assert getattr(V, n) is getattr(mod, n), n
        assert set(names) <= set(dir(V))
        bad = [m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas")]
        assert not bad, bad
        print("OK")
    """ % (VIZ_P5_EXPORTS,)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# static: __init__ import order and the module-level import graph (contract §11)
# --------------------------------------------------------------------------------------------- #
def _resolve(path: pathlib.Path, node: ast.ImportFrom | ast.Import) -> list[str]:
    rel = path.relative_to(PKG_ROOT).with_suffix("").parts
    pkg_parts = ["dlab", *rel[:-1]]          # the package that holds ``path`` (or its __init__)
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    if node.level:
        base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
        mod = ".".join(base + ([node.module] if node.module else []))
    else:
        mod = node.module or ""
    if node.module is None:                  # "from . import x" names submodules
        return [f"{mod}.{a.name}" for a in node.names]
    return [mod] + [f"{mod}.{a.name}" for a in node.names]


def _module_level_imports(path: pathlib.Path) -> list[str]:
    """Dotted targets of module-level imports (``if TYPE_CHECKING`` blocks excluded), relative ones
    resolved against the package; ``from m import x`` yields both ``m`` and ``m.x``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out += _resolve(path, node)
    return out


def _all_imports(path: pathlib.Path) -> list[str]:
    """Every import in the file, function-level (lazy) ones included."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            out += _resolve(path, node)
    return out


def _first_level_submodules(init: pathlib.Path, pkg: str) -> list[str]:
    found: list[str] = []
    for target in _module_level_imports(init):
        parts = target.split(".")
        prefix = pkg.split(".")
        if len(parts) > len(prefix) and parts[: len(prefix)] == prefix:
            sub = parts[len(prefix)]
            if (init.parent / f"{sub}.py").is_file() and sub not in found:
                found.append(sub)
    return found


@pytest.mark.parametrize("pkg,order", [("varswaps", VARSWAPS_ORDER),
                                       ("structural", STRUCTURAL_ORDER),
                                       ("models", MODELS_P1_P4 + MODELS_P5)])
def test_package_init_imports_its_submodules_in_contract_order(pkg, order):
    found = _first_level_submodules(PKG_ROOT / pkg / "__init__.py", f"dlab.{pkg}")
    if pkg == "models":                      # the Phase 1-4 block is alphabetical; P5 is appended
        assert set(found[:len(MODELS_P1_P4)]) == set(MODELS_P1_P4), found
        assert tuple(found[len(MODELS_P1_P4):]) == MODELS_P5, found
    else:
        assert tuple(found) == order, found
    on_disk = sorted(p.stem for p in (PKG_ROOT / pkg).glob("*.py")
                     if p.stem != "__init__" and not p.stem.startswith("_"))
    assert sorted(order) == on_disk, f"a {pkg} submodule is missing from the import order"


def test_dlab_init_imports_varswaps_and_structural_after_structures():
    targets = _module_level_imports(PKG_ROOT / "__init__.py")
    for name in ("dlab.varswaps", "dlab.structural"):
        assert name in targets, name
        assert targets.index(name) > targets.index("dlab.structures"), name
    assert targets.index("dlab.structural") > targets.index("dlab.varswaps")
    assert not [t for t in targets if t.startswith("dlab.viz")], targets


def test_module_level_import_graph_follows_the_contract():
    def mod_imports(rel: str) -> list[str]:
        return _module_level_imports(PKG_ROOT / rel)

    # V1: the path engine imports nothing from monte_carlo, merton, heston (nor data.synthetic)
    paths = mod_imports("models/paths.py")
    banned = ("dlab.models.monte_carlo", "dlab.models.merton", "dlab.models.heston",
              "dlab.data.synthetic")
    assert not [t for t in paths if t.startswith(banned)], paths
    assert not [t for t in _all_imports(PKG_ROOT / "models" / "paths.py")
                if t.startswith(banned[:3])], "paths imports monte_carlo / merton / heston lazily"
    # §3 import rule: measures imports vol / greeks / data.schemas / exposure only inside functions
    meas = mod_imports("measures.py")
    lazy_only = ("dlab.vol", "dlab.greeks", "dlab.data", "dlab.exposure", "dlab.models")
    assert not [t for t in meas if t.startswith(lazy_only)], meas
    # §1.1: diagnostics imports no dlab.models at module level
    for path in sorted((PKG_ROOT / "diagnostics").glob("*.py")):
        targets = _module_level_imports(path)
        assert not [t for t in targets if t.startswith("dlab.models")], (path.name, targets)
    # varswaps imports neither exposure nor structures (not even lazily); no viz, no pandas
    for path in sorted((PKG_ROOT / "varswaps").glob("*.py")):
        every = _all_imports(path)
        assert not [t for t in every if t.startswith(("dlab.exposure", "dlab.structures"))], \
            path.name
        assert not [t for t in every if t.startswith("dlab.viz")], path.name
        mod_level = _module_level_imports(path)
        assert not [t for t in mod_level if t.split(".")[0] in ("matplotlib", "pandas")], path.name
    # structural imports no varswaps (not even lazily)
    for path in sorted((PKG_ROOT / "structural").glob("*.py")):
        every = _all_imports(path)
        assert not [t for t in every if t.startswith("dlab.varswaps")], path.name
        assert not [t for t in every if t.startswith(("dlab.viz", "matplotlib", "pandas"))], \
            path.name
    # nothing in the Phase 5 library modules imports the figure package
    for rel in ("models/paths.py", "models/perpetuals.py", "models/barriers.py",
                "models/exercise.py", "measures.py"):
        assert not [t for t in _all_imports(PKG_ROOT / rel) if t.startswith("dlab.viz")], rel
    # viz/__init__ imports no submodule at module level (lazy exports)
    init = _module_level_imports(PKG_ROOT / "viz" / "__init__.py")
    assert not [t for t in init if t.startswith("dlab.viz.")], init
    # the Phase 5 figure modules import no matplotlib / pandas at module level
    for sub in VIZ_P5_EXPORTS:
        targets = _module_level_imports(PKG_ROOT / "viz" / f"{sub}.py")
        assert not [t for t in targets if t.split(".")[0] in ("matplotlib", "pandas")], sub
