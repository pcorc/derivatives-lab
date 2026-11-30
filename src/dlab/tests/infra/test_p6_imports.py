"""Phase 6 import discipline: package exports, import order and the module-level import graph.

Pins the Phase 6 interface contract §11 ("tests/infra/test_p6_imports.py") and §12 ("Exports"):

* each Phase 6 package / module (``dlab.econometrics``, ``dlab.distributions``, ``dlab.volforecast``,
  ``dlab.roughvol``, ``dlab.greeks.surfaces``, ``dlab.greeks.shadow``, ``dlab.structures.ladder``)
  imports first in a fresh interpreter, through the facade and with the facade bypassed;
* ``import dlab`` loads the four new packages (every submodule) and never ``dlab.viz``, matplotlib,
  pandas, statsmodels or the `arch` package;
* every package ``__all__`` is exactly the contract's §12 export list in order, every name is the
  object defined in its submodule, the packages import their submodules (attribute access works)
  but never list them in ``__all__`` (only ``dlab.greeks`` keeps its submodule names there), and no
  package re-exports a function under one of its own submodule names;
* ``dlab/__init__`` imports econometrics, distributions, volforecast, roughvol (in that order) after
  varswaps / structural, and ``dlab.__all__`` appends them in that order after "structural";
* the module-level import graph of §11: econometrics imports no volforecast / distributions /
  roughvol / statarb; distributions no volforecast / econometrics / roughvol; volforecast no
  roughvol; measures no volforecast; greeks.surfaces / shadow no exposure / structures /
  econometrics; structures.ladder no diagnostics; statarb -> econometrics is the only statarb edge;
* ``dlab.viz`` exports the Phase 6 figure names (``law_*`` / ``rough_*``) lazily and uniquely,
  without importing matplotlib.

The Phase 3 / 4 / 5 import pins stay as they are; this file adds the Phase 6 rules only.

Sources: Phase 6 interface contract §0.1 (D2), §1.2, §1.3, §11, §12, §13.4; Phase 5 contract §11
(the pattern of ``tests/infra/test_p5_imports.py``); IMPLEMENTATION_PLAN.md owner decision D2.
"""
from __future__ import annotations

import importlib
import pkgutil
import types

import pytest

import dlab
from dlab.tests.infra.test_p5_imports import (
    PKG_ROOT,
    _all_imports,
    _first_level_submodules,
    _module_level_imports,
    _ok,
    _run,
)

#: contract §11: the Phase 6 modules that must import first in a fresh interpreter
P6_MODULES = ("dlab.econometrics", "dlab.distributions", "dlab.volforecast", "dlab.roughvol",
              "dlab.greeks.surfaces", "dlab.greeks.shadow", "dlab.structures.ladder")
P6_PACKAGES = ("econometrics", "distributions", "volforecast", "roughvol")

#: contract §11 / §12: package -> submodule names (public ones in __init__ import order)
SUBMODULES = {
    "econometrics": ("covariance", "regression", "timeseries_tests", "garch_spec"),
    "distributions": ("laws", "pricing", "smile",
                      "catalog", "relationships", "sampling"),  # Phase 8 G0 (stubs until B8)
    "volforecast": ("base", "innovations", "recursions", "estimation", "garch", "ewma", "evaluation",
                    "bridge", "providers", "vrp"),
    "roughvol": ("fbm", "rfsv", "scaling", "bias", "adapters", "forecast", "benchmarks", "evaluate",
                 "longmemory"),
}
#: contract §11: the submodule names no package may re-export a function under
SUBMODULE_NAMES = {
    "econometrics": ("regression", "covariance", "timeseries_tests", "garch_spec"),
    "distributions": ("laws", "pricing", "smile",
                      "catalog", "relationships", "sampling"),  # Phase 8 G0 (stubs until B8)
    "volforecast": ("base", "innovations", "recursions", "garch", "ewma", "estimation", "evaluation",
                    "bridge", "providers", "vrp"),
    "roughvol": ("fbm", "scaling", "rfsv", "forecast", "benchmarks", "evaluate", "longmemory",
                 "bias", "adapters"),
}

#: contract §12 "Exports", in order
EXPORTS = {
    "econometrics": (
        "ols", "OLSResult", "vif", "condition_number", "partial_r2", "wald_test", "rolling_ols",
        "RollingOLS", "long_run_cov", "LongRunCov", "nw_lags", "sample_cov", "cov_to_corr",
        "ewma_cov", "EWMACov", "psd_repair", "PSDRepair", "StatTestResult", "adf", "kpss",
        "ljung_box", "arch_lm", "engle_granger", "mackinnon_pvalue", "mackinnon_crit", "acf",
        "acovf", "yule_walker", "levinson_durbin", "prefit_ladder", "spec_search",
        "SpecSearchResult",
        "ols_multi", "MultiOLS"),  # Phase 8 G10 (contract §12.1): appended
    # "laws, the protocol, ..." (the protocol is laws.StandardizedLaw)
    "distributions": (
        "StandardizedLaw", "Normal", "Laplace", "StudentT", "TruncatedStudentT",
        "PoissonNormalMixture", "Cauchy", "std_normal_logpdf", "std_t_logpdf",
        "InadmissibleLawError", "law_price", "law_smile", "smile_from_prices", "LawSmile",
        "compare_laws", "LawComparison",
        # Phase 8 G10 (contract §12.1): the Track D graph names, appended
        "NodeSpec", "NODES", "node", "EdgeSpec", "EDGES", "EDGE_TYPES", "RelationshipGraph",
        "relationship_graph", "sample_node", "EdgeVerdict", "verify_edge", "verify_graph"),
    "volforecast": (
        "ForecastResult", "FitResult", "FilterResult", "ForecastInput", "VolModel", "Forecaster",
        "PForecastProvider", "session_date", "expected_total_variance", "GarchSpec",
        "GarchForecaster", "ParamForecaster", "GarchModel", "EWMAModel", "SimulatedGarch",
        "EWMAForecaster", "ewma_variance", "session_dates", "qlike", "mse", "parkinson_variance",
        "mincer_zarnowitz", "MZResult", "diebold_mariano", "DMResult", "rolling_origin",
        "RollingForecasts", "evaluate", "EvaluationResult", "forecast_value",
        "ConstantVarianceProvider", "ArrayProvider", "ModelProvider", "vrp_term_structure",
        "VRPResult", "vrp_rows", "VRPRows"),
    "roughvol": (
        "simulate_fgn", "FGNPaths", "fbm_cov", "fgn_autocov", "simulate_rfsv", "RFSVPaths",
        "daily_proxy", "fou_autocov", "m2_model", "fit_scaling", "ScalingFit", "split_sample_H",
        "m_q_delta", "kernel_weights", "c_H", "RFSVForecaster", "RFSVProvider", "ARForecaster",
        "HARForecaster", "backtest", "BacktestTable", "p_ratio", "vt_scan", "fracdiff",
        "acf_bartlett", "f_theta", "table_c1", "prepare_rv"),
}
GREEKS_P2 = ("bsm", "numerical", "units", "numerical_greeks", "BumpConfig", "ConventionSet",
             "DisplayGreeks", "to_display", "from_display", "hedge_flow")
GREEKS_P6 = ("surfaces", "shadow", "GreekSurface", "option_surface", "book_surface",
             "structure_surface", "ShadowGreeks", "shadow_greeks", "SpotVolBeta",
             "trailing_spot_vol_beta")
#: Phase 8 G10 (contract §12.1): appended after the Phase 6 names
GREEKS_P8 = ("regimes", "flip_ratio", "flip_tau", "sigma_sigma_from_d", "regime_map", "RegimeMap",
             "regime_timeline", "RegimeTimeline", "option_shadow_surface", "book_shadow_surface")
LADDER_EXPORTS = ("QuoteLadder", "LadderPricer", "LadderArbitrageError")
#: the "generic" GARCH functions stay namespaced (§12)
NAMESPACED_ONLY = {"volforecast": ("fit", "forecast", "simulate", "filter_variance")}

VIZ_P6_SUBMODULES = ("distributions", "roughvol")
EXTERNAL_BANNED = ("matplotlib", "pandas", "statsmodels", "arch")


# --------------------------------------------------------------------------------------------- #
# fresh interpreter, through the dlab facade
# --------------------------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.parametrize("first", P6_MODULES)
def test_each_phase6_module_imports_first_in_a_fresh_interpreter(first, tmp_path):
    """The module as the first import in a fresh interpreter, then the facade: the Phase 6 exports
    resolve, and nothing loads dlab.viz, matplotlib, pandas, statsmodels or arch. Slow: a cold
    interpreter importing the whole dlab stack per module, measured 1.8-2.7 s each on an idle
    machine and 7.6-25.7 s under load (seven cases: 15-70 s together; review R5-03, AGENTS: tests
    above 5 s are marked slow)."""
    code = """
        import importlib, sys
        FIRST = %r
        importlib.import_module(FIRST)
        import dlab
        for p in ("econometrics", "distributions", "volforecast", "roughvol"):
            pkg = getattr(dlab, p)
            assert isinstance(pkg, type(sys)) and pkg.__name__ == "dlab." + p, p
            for name in pkg.__all__:
                getattr(pkg, name)
        assert dlab.volforecast.evaluate is dlab.volforecast.evaluation.evaluate
        assert dlab.roughvol.backtest is dlab.roughvol.evaluate.backtest
        assert dlab.greeks.option_surface is dlab.greeks.surfaces.option_surface
        assert dlab.structures.QuoteLadder is dlab.structures.ladder.QuoteLadder
        loaded = {m.split(".")[0] for m in sys.modules}
        bad = loaded & {"matplotlib", "pandas", "statsmodels", "arch"}
        assert not bad, sorted(bad)
        assert "dlab.viz" not in sys.modules, ("importing this module imported dlab.viz", FIRST)
        print("OK")
    """ % (first,)
    _ok(_run(code, tmp_path))


def test_import_dlab_loads_the_four_new_packages_and_no_optional_extra(tmp_path):
    code = """
        import sys
        import dlab
        mods = set(sys.modules)
        SUBS = %r
        need = {"dlab.greeks.surfaces", "dlab.greeks.shadow", "dlab.structures.ladder"}
        for pkg, subs in SUBS.items():
            need |= {"dlab." + pkg} | {"dlab." + pkg + "." + s for s in subs}
        assert need <= mods, sorted(need - mods)
        assert not [m for m in mods if m == "dlab.viz" or m.startswith("dlab.viz.")]
        bad = sorted(m for m in mods if m.split(".")[0] in %r)
        assert not bad, bad
        print("OK")
    """ % (SUBMODULES, EXTERNAL_BANNED)
    _ok(_run(code, tmp_path))


@pytest.mark.slow
def test_phase6_modules_import_first_with_the_facade_bypassed(tmp_path):
    """A stub ``dlab`` package (``__path__`` only, ``dlab/__init__`` not executed): each Phase 6
    package and each Phase 6 submodule imports first on its own and every exported name resolves.
    ``dlab*`` modules are purged between targets. Slow: every Phase 6 package and submodule imported
    fresh in one subprocess, measured 7.8-8.4 s alone and up to 27 s under load (review R5-03, as
    test_p4_imports.py; AGENTS: tests above 5 s are marked slow)."""
    targets = P6_MODULES + tuple(f"dlab.{p}.{s}" for p, subs in SUBMODULES.items() for s in subs)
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
            assert not loaded & {"matplotlib", "pandas", "statsmodels", "arch"}, (first, sorted(loaded))
            assert "dlab.viz" not in sys.modules, first
        print("OK")
    """ % (targets,)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# in-process: exports, identity and shadowing
# --------------------------------------------------------------------------------------------- #
def test_dlab_exports_the_four_packages_after_structural():
    order = dlab.__all__
    i = order.index("structural")
    assert tuple(order[i + 1: i + 5]) == P6_PACKAGES, order
    for name in P6_PACKAGES:
        mod = getattr(dlab, name)
        assert isinstance(mod, types.ModuleType) and mod.__name__ == f"dlab.{name}"
    assert "viz" not in order
    assert len(order) == len(set(order))


@pytest.mark.parametrize("pkg", P6_PACKAGES)
def test_package_all_is_the_contract_export_list(pkg):
    mod = importlib.import_module(f"dlab.{pkg}")
    assert tuple(mod.__all__) == EXPORTS[pkg]
    homes: dict[str, str] = {}
    for sub in SUBMODULES[pkg] + (("_result",) if pkg == "econometrics" else ()):
        sm = importlib.import_module(f"dlab.{pkg}.{sub}")
        for name in getattr(sm, "__all__", ()):
            homes.setdefault(name, sub)
    for name in EXPORTS[pkg]:
        assert name in homes, f"{name} is in no submodule __all__"
        home = importlib.import_module(f"dlab.{pkg}.{homes[name]}")
        assert getattr(mod, name) is getattr(home, name), name
    # the packages import their submodules (attribute access works) but never list them
    for sub in SUBMODULES[pkg]:
        assert getattr(mod, sub) is importlib.import_module(f"dlab.{pkg}.{sub}"), sub
        assert sub not in mod.__all__, sub
    for name in NAMESPACED_ONLY.get(pkg, ()):
        assert name not in mod.__all__, name


def test_greeks_appends_surfaces_and_shadow():
    import dlab.greeks as G
    assert tuple(G.__all__) == GREEKS_P2 + GREEKS_P6 + GREEKS_P8  # Phase 8 G10: GREEKS_P8 appended
    assert isinstance(G.surfaces, types.ModuleType) and G.surfaces.__name__ == "dlab.greeks.surfaces"
    assert isinstance(G.shadow, types.ModuleType) and G.shadow.__name__ == "dlab.greeks.shadow"
    for name in GREEKS_P6[2:]:
        home = G.surfaces if name in G.surfaces.__all__ else G.shadow
        assert getattr(G, name) is getattr(home, name), name


def test_structures_exports_the_ladder_names():
    import dlab.structures as St
    from dlab.structures import ladder
    assert isinstance(St.ladder, types.ModuleType)
    assert tuple(ladder.__all__) == LADDER_EXPORTS
    for name in LADDER_EXPORTS:
        assert name in St.__all__, name
        assert getattr(St, name) is getattr(ladder, name), name


@pytest.mark.parametrize("pkg_name", [f"dlab.{p}" for p in P6_PACKAGES] + ["dlab.greeks"])
def test_package_exports_never_shadow_a_submodule(pkg_name):
    pkg = importlib.import_module(pkg_name)
    subs = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__))
    assert len(pkg.__all__) == len(set(pkg.__all__)), "duplicate names in __all__"
    for sub in subs:
        obj = getattr(pkg, sub, None)
        if obj is not None:
            assert isinstance(obj, types.ModuleType), f"{pkg_name}.{sub} is not a module"
    if pkg_name != "dlab.greeks":           # dlab.greeks lists its submodules, by design
        clash = sorted(set(pkg.__all__) & set(subs))
        assert not clash, f"{pkg_name}.__all__ re-exports submodule names {clash}"
        for name in pkg.__all__:
            assert not isinstance(getattr(pkg, name), types.ModuleType), f"{pkg_name}.{name}"


def test_no_package_reexports_a_function_under_a_submodule_name():
    for pkg_name, names in SUBMODULE_NAMES.items():
        pkg = importlib.import_module(f"dlab.{pkg_name}")
        for name in names:
            obj = getattr(pkg, name)
            assert isinstance(obj, types.ModuleType), f"dlab.{pkg_name}.{name} is not a module"
            assert obj.__name__ == f"dlab.{pkg_name}.{name}", obj.__name__
            assert name not in pkg.__all__, f"dlab.{pkg_name}.__all__ lists {name}"
    # the facade and dlab.greeks keep every Phase 6 submodule name a module
    for pkg in (dlab, dlab.greeks):
        for names in SUBMODULE_NAMES.values():
            for name in names:
                obj = getattr(pkg, name, None)
                assert obj is None or isinstance(obj, types.ModuleType), (pkg.__name__, name)


# --------------------------------------------------------------------------------------------- #
# viz: lazy, unique Phase 6 names
# --------------------------------------------------------------------------------------------- #
def test_viz_phase6_names_are_unique_and_map_to_their_defining_submodule():
    import dlab.viz as V
    exports = V._EXPORTS
    p6: dict[str, str] = {}
    for sub in VIZ_P6_SUBMODULES:
        mod = importlib.import_module(f"dlab.viz.{sub}")
        for name in mod.__all__:
            assert exports.get(name) == sub, (name, exports.get(name))
            assert name not in p6, f"{name} exported by viz.{p6.get(name)} and viz.{sub}"
            p6[name] = sub
    for sub in sorted({*exports.values()} | {m.name for m in pkgutil.iter_modules(V.__path__)}):
        if sub in VIZ_P6_SUBMODULES:
            continue
        mod = importlib.import_module(f"dlab.viz.{sub}")
        clash = sorted(set(getattr(mod, "__all__", ())) & set(p6))
        assert not clash, (sub, clash)
    for name, sub in p6.items():
        key = "law" if sub == "distributions" else "rough"
        assert key in name.lower(), name
    assert len(V.__all__) == len(set(V.__all__)) == len(exports)


def test_viz_exports_the_phase6_names_lazily_and_imports_no_matplotlib(tmp_path):
    code = """
        import importlib, sys
        import dlab.viz as V
        for sub in %r:
            assert "dlab.viz." + sub not in sys.modules, ("dlab.viz imported eagerly", sub)
        for sub in %r:
            mod = importlib.import_module("dlab.viz." + sub)
            for n in mod.__all__:
                assert n in V.__all__, n
                assert getattr(V, n) is getattr(mod, n), n
        bad = [m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas")]
        assert not bad, bad
        print("OK")
    """ % (VIZ_P6_SUBMODULES, VIZ_P6_SUBMODULES)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# static: __init__ import order and the module-level import graph (contract §11)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("pkg", P6_PACKAGES)
def test_package_init_imports_every_public_submodule(pkg):
    found = _first_level_submodules(PKG_ROOT / pkg / "__init__.py", f"dlab.{pkg}")
    public = [s for s in found if not s.startswith("_")]
    assert tuple(public) == SUBMODULES[pkg], public
    on_disk = sorted(p.stem for p in (PKG_ROOT / pkg).glob("*.py")
                     if p.stem != "__init__" and not p.stem.startswith("_"))
    assert sorted(SUBMODULES[pkg]) == on_disk, f"a {pkg} submodule is missing from the init"


def test_dlab_init_imports_the_phase6_packages_after_structural():
    targets = _module_level_imports(PKG_ROOT / "__init__.py")
    idx = [targets.index(f"dlab.{p}") for p in P6_PACKAGES]
    assert idx == sorted(idx), targets
    assert idx[0] > targets.index("dlab.structural"), targets
    assert not [t for t in targets if t.startswith("dlab.viz")], targets


def _pkg_files(pkg: str):
    return sorted((PKG_ROOT / pkg).glob("*.py"))


def _starts(target: str, prefixes) -> bool:
    return any(target == p or target.startswith(p + ".") for p in prefixes)


def test_module_level_import_graph_follows_the_contract():
    # econometrics imports no volforecast / distributions / roughvol / statarb at module level
    for path in _pkg_files("econometrics"):
        bad = [t for t in _module_level_imports(path)
               if _starts(t, ("dlab.volforecast", "dlab.distributions", "dlab.roughvol",
                              "dlab.statarb"))]
        assert not bad, (path.name, bad)
    # distributions imports no volforecast / econometrics / roughvol (not even lazily)
    for path in _pkg_files("distributions"):
        bad = [t for t in _all_imports(path)
               if _starts(t, ("dlab.volforecast", "dlab.econometrics", "dlab.roughvol"))]
        assert not bad, (path.name, bad)
    # volforecast imports no roughvol (not even lazily)
    for path in _pkg_files("volforecast"):
        bad = [t for t in _all_imports(path) if _starts(t, ("dlab.roughvol",))]
        assert not bad, (path.name, bad)
    # measures imports no volforecast (not even lazily)
    assert not [t for t in _all_imports(PKG_ROOT / "measures.py")
                if _starts(t, ("dlab.volforecast",))]
    # greeks.surfaces / shadow: no exposure / structures / econometrics at module level
    for name in ("surfaces.py", "shadow.py"):
        bad = [t for t in _module_level_imports(PKG_ROOT / "greeks" / name)
               if _starts(t, ("dlab.exposure", "dlab.structures", "dlab.econometrics"))]
        assert not bad, (name, bad)
    # structures.ladder imports no diagnostics at module level
    bad = [t for t in _module_level_imports(PKG_ROOT / "structures" / "ladder.py")
           if _starts(t, ("dlab.diagnostics",))]
    assert not bad, bad
    # statarb -> econometrics is the only statarb edge into the Phase 6 packages
    for path in sorted((PKG_ROOT / "statarb").glob("*.py")):
        bad = [t for t in _all_imports(path)
               if _starts(t, ("dlab.volforecast", "dlab.distributions", "dlab.roughvol"))]
        assert not bad, (path.name, bad)
    # no Phase 6 library module imports the figure package, matplotlib, pandas, statsmodels, arch
    for pkg in P6_PACKAGES:
        for path in _pkg_files(pkg):
            every = _all_imports(path)
            assert not [t for t in every if t.startswith("dlab.viz")], path.name
            assert not [t for t in every if t.split(".")[0] in EXTERNAL_BANNED], path.name
    # the Phase 6 figure modules import no matplotlib / pandas at module level
    for sub in VIZ_P6_SUBMODULES:
        targets = _module_level_imports(PKG_ROOT / "viz" / f"{sub}.py")
        assert not [t for t in targets if t.split(".")[0] in ("matplotlib", "pandas")], sub


def test_the_statarb_engle_granger_edge_exists():
    """§11: statarb -> econometrics is an edge (the `_engle_granger` delegation, lazy by design)."""
    targets = _all_imports(PKG_ROOT / "statarb" / "hedge_ratios.py")
    assert [t for t in targets if _starts(t, ("dlab.econometrics",))], targets
