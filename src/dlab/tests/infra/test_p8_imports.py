"""Phase 8 import, export and import-graph pins (contract §1.3, §11, §12.1; gate G10).

* each Phase 8 module (``dlab.meanvar``, ``dlab.bachelier``, ``dlab.models.bachelier``, ``dlab.statarb.factors``,
  ``dlab.statarb.cointegration``, ``dlab.greeks.regimes``, ``dlab.attribution.identification``,
  ``dlab.distributions.relationships``, ``dlab.exposure.p_scenarios``) imports first in a fresh interpreter, both
  through the facade and with ``dlab/__init__`` bypassed;
* ``import dlab`` loads ``meanvar`` and ``bachelier`` (and every Phase 8 submodule) and never ``dlab.viz``,
  matplotlib, pandas or cvxpy; ``dlab.__all__`` lists them right after "rates", before "Option";
* every package export list is the §12.1 one (the new packages exactly, the extended ones as an appended tail);
  no package re-exports a function under one of its own submodule names; ``models.bachelier.price`` /
  ``price_forward`` (and ``normal_scenario_grid``) stay namespaced, never in a package ``__all__``;
* the §1.3 import-graph rules (AST, module level unless stated);
* ``dlab.viz`` exports every Phase 8 figure name lazily, uniquely and with its FG1 prefix, without importing
  matplotlib.

The Phase 3–7 pins stay green with the §13.1 targeted G10 edits (``test_p7_imports.py`` ``EXPORTS["vol"]`` and its
two tail pins, ``test_p6_imports.py`` econometrics / distributions / ``GREEKS_P8``, ``test_p3_imports.py``
``INIT_ORDER``, the ``test_repo_hygiene`` facade list).

Sources: Phase 8 interface contract §0.1 (D2), §0.3 BA9, SA7, ID1, VR1, §1.2, §1.3, §11, §12.1, §13.1, §13.4;
Phase 7 ``tests/infra/test_p7_imports.py`` (the pattern); IMPLEMENTATION_PLAN.md owner decision D2.
"""
from __future__ import annotations

import ast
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

#: contract §11: the Phase 8 modules that must import first in a fresh interpreter
P8_MODULES = ("dlab.meanvar", "dlab.bachelier", "dlab.models.bachelier", "dlab.statarb.factors",
              "dlab.statarb.cointegration", "dlab.greeks.regimes", "dlab.attribution.identification",
              "dlab.distributions.relationships", "dlab.exposure.p_scenarios")
P8_PACKAGES = ("meanvar", "bachelier")

#: contract §12.1: package -> public submodules in __init__ import order
SUBMODULES = {
    "meanvar": ("types", "estimators", "portfolio", "solvers", "frontier", "analytic", "geometry"),
    "bachelier": ("primes", "first_passage", "strategies", "estimation", "carry", "bridge", "replication"),
}
#: contract §12.1 "Exports", in order (the two new packages: exact)
EXPORTS = {
    "meanvar": (
        "MeanVarInputs", "PortfolioStats", "FrontierPoint", "FrontierResult", "AnalyticFrontier",
        "TwoAssetResult", "GeometryResult", "STATUSES", "annualize", "portfolio_stats", "segment_variance",
        "solve_target", "kkt_residuals", "exact_frontier", "gmv", "efficient_frontier", "unconstrained_frontier",
        "two_asset", "three_asset"),
    "bachelier": (
        "AtmResult", "atm_quantities", "prime_value", "PrimeQuote", "prime", "prime_series", "CallOfMoreResult",
        "call_of_more", "touch_prob", "fp_density", "fp_cdf", "fp_mode", "fp_median", "fp_mean", "truncated_mean",
        "relative_median", "absorbed_density", "no_touch_mass", "FirstPassageResult",
        "TakeProfitResult", "take_profit", "sigma_n_hat", "k_hat", "normality_ratio", "sigma_n_from_k",
        "k_from_sigma_n", "carry_per_day", "true_price", "directional_probability", "buyer_advantage",
        "normal_from_lognormal", "lognormal_from_normal", "reproduce_1900", "hedging_illustration"),
}
#: §12.1 lists the function ``first_passage`` among the bachelier exports, but it is also a submodule name: exporting
#: it would rebind ``dlab.bachelier.first_passage`` to the function (§11 forbids that), so it stays namespaced
#: (G10 deviation, reported).
NAMESPACED_BACHELIER = ("first_passage",)
#: contract §12.1: the names appended to the existing packages (package -> (defining submodule(s), tail))
TAILS = {
    "vol": (("implied",), ("implied_normal_vol", "NORMAL_REASON_CODES")),
    "statarb": (("factors", "cointegration"), (
        "corr_pca", "CorrPCA", "marchenko_pastur_edges", "marchenko_pastur_pdf", "n_factors", "FactorCount",
        "eigenportfolios", "Eigenportfolios", "factor_returns", "align_eigenvectors", "Alignment",
        "factor_residuals", "FactorResiduals", "ou_from_ar1", "OUFit", "rolling_s_score", "RollingSScore",
        "rolling_eigenportfolio_returns", "band_signals", "BandSignals", "cointegration_gate", "GateResult",
        "marchenko_pastur_atom")),
    "econometrics": (("regression",), ("ols_multi", "MultiOLS")),
    "greeks": (("regimes", "surfaces"), (
        "regimes", "flip_ratio", "flip_tau", "sigma_sigma_from_d", "regime_map", "RegimeMap", "regime_timeline",
        "RegimeTimeline", "option_shadow_surface", "book_shadow_surface")),
    "distributions": (("catalog", "relationships", "sampling"), (
        "NodeSpec", "NODES", "node", "EdgeSpec", "EDGES", "EDGE_TYPES", "RelationshipGraph", "relationship_graph",
        "sample_node", "EdgeVerdict", "verify_edge", "verify_graph")),
    "attribution": (("panel", "identification", "synthetic"), (
        "AttributionPanel", "PairSet", "build_pairs", "IdentificationReport", "identify", "adjust_pvalues",
        "bonferroni_power", "MULTIPLE_TESTING", "simulate_bs_world", "simulate_linear_spot_vol_world",
        "simulate_heston_world", "planted_exposure_panel")),
    "exposure": (("p_scenarios",), (
        "PShockSample", "shocks_from_garch", "shocks_from_rfsv", "shocks_from_heston", "var_es", "VaRResult",
        "var_report", "DRIFT_CONVENTIONS")),
}
#: the new Phase 8 submodules of existing packages (never re-exported under their own name as a non-module)
NEW_SUBMODULES = {"models": ("bachelier",), "statarb": ("factors", "cointegration"), "greeks": ("regimes",),
                  "distributions": ("catalog", "relationships", "sampling"),
                  "attribution": ("panel", "identification", "synthetic"), "exposure": ("p_scenarios",)}
#: names that stay namespaced in dlab.models.bachelier (BA1 / BA8; never in any package __all__)
NAMESPACED_ONLY = ("price", "price_forward", "normal_scenario_grid", "NormalScenarioGrid")
#: FG1: viz submodule -> accepted export prefixes
VIZ_P8 = {
    "bachelier": ("ba_", "Ba", "plot_ba_", "BA_"),
    "meanvar": ("mv_", "Mv", "plot_mv_", "MV_"),
    "heston93": ("h93_", "H93", "plot_h93_"),
    "mc_lab": ("mc_", "Mc", "plot_mc_", "MC_"),
    "statarb": ("sa_", "Sa", "plot_sa_", "SA_"),
    "identification": ("id_", "Id", "plot_id_", "ID_"),
    "greeks": ("gk_", "Gk", "plot_gk_", "GK_"),
    "dgraph": ("dg_", "Dg", "plot_dg_", "DG_"),
    "volforecast": ("vf_", "Vf", "plot_vf_", "VF_"),
    "risk": ("risk_", "Risk", "plot_risk_", "RISK_"),
}
EXTERNAL_BANNED = ("matplotlib", "pandas", "statsmodels", "arch", "mpmath", "cvxpy")


# --------------------------------------------------------------------------------------------- #
# fresh interpreter
# --------------------------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.parametrize("first", P8_MODULES)
def test_each_phase8_module_imports_first_in_a_fresh_interpreter(first, tmp_path):
    """The module as the first import in a fresh interpreter, then the facade: the Phase 8 exports resolve and
    nothing loads dlab.viz, matplotlib, pandas or cvxpy. Slow: a cold interpreter importing the whole dlab stack per
    module (earlier phases measured up to 25 s under load; AGENTS: > 5 s is slow)."""
    code = """
        import importlib, sys
        FIRST = %r
        importlib.import_module(FIRST)
        import dlab
        for p in ("meanvar", "bachelier"):
            pkg = getattr(dlab, p)
            assert isinstance(pkg, type(sys)) and pkg.__name__ == "dlab." + p, p
            for name in pkg.__all__:
                getattr(pkg, name)
        assert dlab.meanvar.gmv is dlab.meanvar.frontier.gmv
        assert dlab.bachelier.prime is dlab.bachelier.primes.prime
        assert dlab.models.bachelier.__name__ == "dlab.models.bachelier"
        assert dlab.vol.implied_normal_vol is dlab.vol.implied.implied_normal_vol
        assert dlab.statarb.corr_pca is dlab.statarb.factors.corr_pca
        assert dlab.greeks.regime_map is dlab.greeks.regimes.regime_map
        assert dlab.attribution.identify is dlab.attribution.identification.identify
        assert dlab.distributions.verify_graph is dlab.distributions.sampling.verify_graph
        assert dlab.exposure.var_report is dlab.exposure.p_scenarios.var_report
        loaded = {m.split(".")[0] for m in sys.modules}
        bad = loaded & {"matplotlib", "pandas", "statsmodels", "arch", "cvxpy"}
        assert not bad, sorted(bad)
        assert "dlab.viz" not in sys.modules, ("importing this module imported dlab.viz", FIRST)
        print("OK")
    """ % (first,)
    _ok(_run(code, tmp_path))


def test_import_dlab_loads_meanvar_bachelier_and_the_phase8_modules_and_no_optional_extra(tmp_path):
    code = """
        import sys
        import dlab
        mods = set(sys.modules)
        SUBS = %r
        need = {%s}
        for pkg, subs in SUBS.items():
            need |= {"dlab." + pkg} | {"dlab." + pkg + "." + s for s in subs}
        assert need <= mods, sorted(need - mods)
        assert not [m for m in mods if m == "dlab.viz" or m.startswith("dlab.viz.")]
        bad = sorted(m for m in mods if m.split(".")[0] in %r)
        assert not bad, bad
        print("OK")
    """ % (SUBMODULES, ", ".join(repr(m) for m in P8_MODULES), EXTERNAL_BANNED)
    _ok(_run(code, tmp_path))


@pytest.mark.slow
def test_phase8_modules_import_first_with_the_facade_bypassed(tmp_path):
    """A stub ``dlab`` package (``__path__`` only, ``dlab/__init__`` not executed): each Phase 8 module and each
    meanvar / bachelier submodule imports first on its own and every exported name resolves. ``dlab*`` modules are
    purged between targets. Slow (one subprocess importing every target fresh)."""
    targets = P8_MODULES + tuple(f"dlab.{p}.{s}" for p in P8_PACKAGES for s in SUBMODULES[p]) + (
        "dlab.attribution.panel", "dlab.attribution.synthetic", "dlab.distributions.catalog",
        "dlab.distributions.sampling", "dlab.vol.implied", "dlab.greeks.surfaces")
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
            assert not loaded & {"matplotlib", "pandas", "statsmodels", "arch", "cvxpy"}, (first, sorted(loaded))
            assert "dlab.viz" not in sys.modules, first
        print("OK")
    """ % (targets,)
    _ok(_run(code, tmp_path))


# --------------------------------------------------------------------------------------------- #
# in-process: exports, identity and shadowing
# --------------------------------------------------------------------------------------------- #
def test_dlab_exports_meanvar_and_bachelier_after_rates_then_option():
    order = dlab.__all__
    i = order.index("rates")
    assert tuple(order[i + 1: i + 3]) == P8_PACKAGES, order
    assert order[i + 3] == "Option", order
    for name in P8_PACKAGES:
        mod = getattr(dlab, name)
        assert isinstance(mod, types.ModuleType) and mod.__name__ == f"dlab.{name}"
    assert dlab.bachelier is not dlab.models.bachelier
    assert dlab.models.bachelier.__name__ == "dlab.models.bachelier"
    assert "viz" not in order
    assert len(order) == len(set(order))


@pytest.mark.parametrize("pkg", sorted(EXPORTS))
def test_new_package_all_is_the_contract_export_list(pkg):
    mod = importlib.import_module(f"dlab.{pkg}")
    assert tuple(mod.__all__) == EXPORTS[pkg]
    homes: dict[str, str] = {}
    for sub in SUBMODULES[pkg]:
        sm = importlib.import_module(f"dlab.{pkg}.{sub}")
        for name in getattr(sm, "__all__", ()):
            homes.setdefault(name, sub)
    for name in EXPORTS[pkg]:
        assert name in homes, f"{name} is in no submodule __all__"
        home = importlib.import_module(f"dlab.{pkg}.{homes[name]}")
        assert getattr(mod, name) is getattr(home, name), name
    for sub in SUBMODULES[pkg]:
        assert getattr(mod, sub) is importlib.import_module(f"dlab.{pkg}.{sub}"), sub
        assert sub not in mod.__all__, sub
    if pkg == "bachelier":
        from dlab.bachelier import first_passage as fp_module
        assert isinstance(mod.first_passage, types.ModuleType) and mod.first_passage is fp_module
        assert callable(fp_module.first_passage) and "first_passage" in fp_module.__all__


@pytest.mark.parametrize("pkg", sorted(TAILS))
def test_extended_packages_append_the_phase8_names(pkg):
    mod = importlib.import_module(f"dlab.{pkg}")
    subs, tail = TAILS[pkg]
    assert tuple(mod.__all__[-len(tail):]) == tail, mod.__all__
    assert len(mod.__all__) == len(set(mod.__all__)), "duplicate names in __all__"
    for name in tail:
        if name in subs:                           # greeks lists its submodules (P6 precedent: surfaces, shadow)
            assert getattr(mod, name) is importlib.import_module(f"dlab.{pkg}.{name}"), name
            continue
        homes = [s for s in subs if name in importlib.import_module(f"dlab.{pkg}.{s}").__all__]
        assert homes, f"dlab.{pkg}.{name} is in no Phase 8 submodule __all__"
        assert getattr(mod, name) is getattr(importlib.import_module(f"dlab.{pkg}.{homes[0]}"), name), name


def test_init_import_orders_append_the_phase8_submodules():
    for pkg, expected in (("meanvar", SUBMODULES["meanvar"]), ("bachelier", SUBMODULES["bachelier"])):
        found = _first_level_submodules(PKG_ROOT / pkg / "__init__.py", f"dlab.{pkg}")
        assert tuple(found) == expected, found
        on_disk = sorted(p.stem for p in (PKG_ROOT / pkg).glob("*.py") if p.stem != "__init__")
        assert sorted(expected) == on_disk, f"a {pkg} submodule is missing from the init"
    found = _first_level_submodules(PKG_ROOT / "attribution" / "__init__.py", "dlab.attribution")
    assert tuple(found[-4:]) == ("recalibration", "panel", "identification", "synthetic"), found
    found = _first_level_submodules(PKG_ROOT / "exposure" / "__init__.py", "dlab.exposure")
    assert tuple(found[-2:]) == ("scenarios", "p_scenarios"), found
    found = _first_level_submodules(PKG_ROOT / "statarb" / "__init__.py", "dlab.statarb")
    assert tuple(found) == ("hedge_ratios", "factors", "cointegration"), found
    found = _first_level_submodules(PKG_ROOT / "greeks" / "__init__.py", "dlab.greeks")
    assert found[-1] == "regimes" and found.index("regimes") > found.index("surfaces"), found
    found = _first_level_submodules(PKG_ROOT / "models" / "__init__.py", "dlab.models")
    # milestone M04 appends lsm and bates after bachelier (Phase 8 stays the last plan-phase module)
    assert tuple(found[-3:]) == ("bachelier", "lsm", "bates"), found
    found = _first_level_submodules(PKG_ROOT / "vol" / "__init__.py", "dlab.vol")
    assert tuple(found) == ("implied", "surface", "sabr"), found     # implied_normal_vol lives in implied
    targets = _module_level_imports(PKG_ROOT / "__init__.py")
    idx = [targets.index(f"dlab.{p}") for p in ("calibration", "rates", "meanvar", "bachelier")]
    assert idx == sorted(idx), targets
    assert not [t for t in targets if t.startswith("dlab.viz")], targets


def test_bachelier_kernel_names_stay_namespaced():
    import dlab.models as M
    import dlab.models.bachelier as MB
    for name in NAMESPACED_ONLY:
        assert name in MB.__all__, name
    packages = [dlab, M] + [importlib.import_module(f"dlab.{p}") for p in
                            ("bachelier", "meanvar", "vol", "statarb", "econometrics", "greeks", "distributions",
                             "attribution", "exposure")]
    for pkg in packages:
        for name in NAMESPACED_ONLY:
            if name == "price" and pkg is dlab:
                assert dlab.price is not MB.price          # the facade's price is the api router
                continue
            assert name not in pkg.__all__ or getattr(pkg, name) is not getattr(MB, name), (pkg.__name__, name)
    assert M.bachelier is MB and "bachelier" in M.__all__
    assert dlab.models.bachelier.price is MB.price and not hasattr(dlab.bachelier, "price")
    assert not hasattr(dlab.bachelier, "price_forward")


@pytest.mark.parametrize("pkg_name", [f"dlab.{p}" for p in (*P8_PACKAGES, *NEW_SUBMODULES)])
def test_package_exports_never_shadow_a_submodule(pkg_name):
    pkg = importlib.import_module(pkg_name)
    subs = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__))
    assert len(pkg.__all__) == len(set(pkg.__all__)), "duplicate names in __all__"
    for sub in subs:
        obj = getattr(pkg, sub, None)
        if obj is not None:
            assert isinstance(obj, types.ModuleType), f"{pkg_name}.{sub} is not a module"
            assert obj.__name__ == f"{pkg_name}.{sub}", obj.__name__


def test_no_package_reexports_a_function_under_a_submodule_name():
    for pkg_name, names in {**SUBMODULES, **NEW_SUBMODULES}.items():
        pkg = importlib.import_module(f"dlab.{pkg_name}")
        for name in names:
            obj = getattr(pkg, name)
            assert isinstance(obj, types.ModuleType), f"dlab.{pkg_name}.{name} is not a module"
            assert obj.__name__ == f"dlab.{pkg_name}.{name}", obj.__name__
            # greeks and models list submodules (greeks: the P6 "surfaces" / "shadow" precedent plus "regimes";
            # models: module names only, "bachelier" appended at G0)
            if pkg_name not in ("greeks", "models"):
                assert name not in pkg.__all__, f"dlab.{pkg_name}.__all__ lists {name}"
    # the facade keeps every Phase 8 submodule name a module (or absent)
    for names in (*SUBMODULES.values(), *NEW_SUBMODULES.values()):
        for name in names:
            obj = getattr(dlab, name, None)
            assert obj is None or isinstance(obj, types.ModuleType), name


# --------------------------------------------------------------------------------------------- #
# static: the §1.3 import graph
# --------------------------------------------------------------------------------------------- #
def _starts(target: str, prefixes) -> bool:
    return any(target == p or target.startswith(p + ".") for p in prefixes)


def _function_level_imports(path) -> list[str]:
    """Imports inside function / class bodies (every import minus the module-level ones, as a multiset)."""
    every = list(_all_imports(path))
    for t in _module_level_imports(path):
        every.remove(t)
    return every


def _lib_files(*rel):
    out = []
    for r in rel:
        p = PKG_ROOT / r
        out += sorted(p.glob("*.py")) if p.is_dir() else [p]
    return [p for p in out if p.is_file()]


def test_import_graph_follows_section_1_3():
    # models/bachelier.py: no heston / merton / monte_carlo / dlab.vol (any level)
    mb = PKG_ROOT / "models" / "bachelier.py"
    bad = [t for t in _all_imports(mb) if _starts(t, ("dlab.models.heston", "dlab.models.merton",
                                                       "dlab.models.monte_carlo", "dlab.vol"))]
    assert not bad, bad
    # vol/implied.py: the Bachelier kernel only inside functions (and it is used: not vacuous)
    vi = PKG_ROOT / "vol" / "implied.py"
    assert not [t for t in _module_level_imports(vi) if _starts(t, ("dlab.models.bachelier",))]
    assert [t for t in _function_level_imports(vi) if _starts(t, ("dlab.models.bachelier",))
            or t == "dlab.models"], "implied_normal_vol imports the kernel inside the function"
    # bachelier/*: never viz / structures / exposure; models.paths only inside functions
    for path in _lib_files("bachelier"):
        every = _all_imports(path)
        assert not [t for t in every if _starts(t, ("dlab.viz", "dlab.structures", "dlab.exposure"))], path.name
        assert not [t for t in _module_level_imports(path) if _starts(t, ("dlab.models.paths",))], path.name
    # meanvar/*: nothing from statarb, volforecast, exposure, structures, viz (any level)
    files = _lib_files("meanvar")
    assert len(files) == 8, files
    for path in files:
        bad = [t for t in _all_imports(path) if _starts(t, ("dlab.statarb", "dlab.volforecast", "dlab.exposure",
                                                            "dlab.structures", "dlab.viz"))]
        assert not bad, (path.name, bad)
    # statarb/*: never volforecast / distributions / roughvol (any level; P6 pin); econometrics never statarb
    for path in _lib_files("statarb"):
        bad = [t for t in _all_imports(path) if _starts(t, ("dlab.volforecast", "dlab.distributions",
                                                            "dlab.roughvol"))]
        assert not bad, (path.name, bad)
    for path in _lib_files("econometrics"):
        assert not [t for t in _all_imports(path) if _starts(t, ("dlab.statarb",))], path.name
    # distributions/{catalog,relationships,sampling}: no volforecast / econometrics / roughvol (any level)
    for name in ("catalog", "relationships", "sampling"):
        path = PKG_ROOT / "distributions" / f"{name}.py"
        bad = [t for t in _all_imports(path) if _starts(t, ("dlab.volforecast", "dlab.econometrics",
                                                            "dlab.roughvol"))]
        assert not bad, (name, bad)
    # greeks/regimes.py: no exposure / structures / econometrics at module level
    bad = [t for t in _module_level_imports(PKG_ROOT / "greeks" / "regimes.py")
           if _starts(t, ("dlab.exposure", "dlab.structures", "dlab.econometrics"))]
    assert not bad, bad
    # attribution/{panel,identification,synthetic}: no structures (any level); econometrics, models.heston,
    # vol.implied only inside functions
    for name in ("panel", "identification", "synthetic"):
        path = PKG_ROOT / "attribution" / f"{name}.py"
        assert not [t for t in _all_imports(path) if _starts(t, ("dlab.structures",))], name
        bad = [t for t in _module_level_imports(path)
               if _starts(t, ("dlab.econometrics", "dlab.models.heston", "dlab.vol.implied", "dlab.vol"))]
        assert not bad, (name, bad)
    # exposure/p_scenarios.py: no volforecast / roughvol / models.heston (any level: duck typing, VR1)
    bad = [t for t in _all_imports(PKG_ROOT / "exposure" / "p_scenarios.py")
           if _starts(t, ("dlab.volforecast", "dlab.roughvol", "dlab.models.heston"))]
    assert not bad, bad


def test_no_library_module_imports_viz_or_tests():
    offenders = []
    for path in sorted(PKG_ROOT.rglob("*.py")):
        rel = path.relative_to(PKG_ROOT).parts
        if rel[0] in ("tests", "viz") or "__pycache__" in rel:
            continue
        bad = [t for t in _all_imports(path) if _starts(t, ("dlab.viz", "dlab.tests"))]
        if bad:
            offenders.append((path.relative_to(PKG_ROOT).as_posix(), bad))
    assert not offenders, offenders


def test_no_phase8_viz_module_imports_matplotlib_at_module_level():
    for sub in VIZ_P8:
        path = PKG_ROOT / "viz" / f"{sub}.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        assert tree is not None
        bad = [t for t in _module_level_imports(path) if t.split(".")[0] in EXTERNAL_BANNED]
        assert not bad, (sub, bad)


# --------------------------------------------------------------------------------------------- #
# viz: lazy, unique, prefixed Phase 8 names (FG1)
# --------------------------------------------------------------------------------------------- #
def test_viz_phase8_names_are_unique_prefixed_and_map_to_their_defining_submodule():
    import dlab.viz as V
    exports = V._EXPORTS
    seen: dict[str, str] = {}
    public = sorted({*exports.values()} | {m.name for m in pkgutil.iter_modules(V.__path__)})
    for sub in [x for x in public if not x.startswith("_")]:   # _style re-states shared constants
        mod = importlib.import_module(f"dlab.viz.{sub}")
        for n in getattr(mod, "__all__", ()):
            assert n not in seen, (n, seen.get(n), sub)
            seen[n] = sub
    for sub, prefixes in VIZ_P8.items():
        mod = importlib.import_module(f"dlab.viz.{sub}")
        assert mod.__all__, sub
        for name in mod.__all__:
            assert exports.get(name) == sub, (name, exports.get(name))
            assert name.startswith(prefixes), (sub, name)
    assert len(V.__all__) == len(set(V.__all__)) == len(exports)


def test_viz_exports_the_phase8_names_lazily_and_imports_no_matplotlib(tmp_path):
    code = """
        import importlib, sys
        import dlab.viz as V
        SUBS = %r
        for sub in SUBS:
            assert "dlab.viz." + sub not in sys.modules, ("dlab.viz imported eagerly", sub)
        for sub in SUBS:
            mod = importlib.import_module("dlab.viz." + sub)
            for n in mod.__all__:
                assert n in V.__all__, n
                assert getattr(V, n) is getattr(mod, n), n
        bad = [m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas", "cvxpy")]
        assert not bad, bad
        print("OK")
    """ % (tuple(VIZ_P8),)
    _ok(_run(code, tmp_path))
