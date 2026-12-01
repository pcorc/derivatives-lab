"""Phase 7 import discipline: package exports, import order and the import graph.

Pins the Phase 7 interface contract §11 ("tests/infra/test_p7_imports.py") and §12 ("Exports"):

* each Phase 7 module (``dlab.calibration``, ``dlab.rates``, ``dlab.vol.surface``, ``dlab.vol.sabr``,
  ``dlab.attribution.recalibration``, ``dlab.varswaps.convexity``) imports first in a fresh interpreter,
  through the facade and with the facade bypassed;
* ``import dlab`` loads ``calibration`` and ``rates`` (every submodule) and never ``dlab.viz``, matplotlib or
  pandas;
* every package ``__all__`` carries the contract's §12 export list in order, every name is the object defined
  in its submodule; the packages import their submodules (attribute access works) but never list them in
  ``__all__`` (only ``dlab.models`` and ``dlab.greeks`` keep submodule names there), and no package re-exports a
  function under one of its own submodule names (calibration: least_squares, heston, merton, sabr, synthetic;
  rates: box_spreads; vol: implied, surface, sabr; varswaps: convexity);
* ``dlab/__init__`` imports calibration, rates (in that order) after the Phase 6 packages, and ``dlab.__all__``
  lists them right after "roughvol"; ``dlab.models.__all__`` is unchanged (the new Heston and paths names live
  in their modules); ``attribution/__init__`` imports ``recalibration`` last;
* the §1.3 import-graph rules (``vol/surface.py``, ``vol/sabr.py``, ``calibration/*``, ``rates/*``,
  ``attribution/recalibration.py``, ``models/paths.py``), complementing the per-package hygiene scans;
* ``dlab.viz`` exports the Phase 7 figure names (``cal_`` / ``Cal`` prefixes; the F5 ``vs_`` names) lazily
  and uniquely, without importing matplotlib.

The Phase 3 / 4 / 5 / 6 import pins stay as they are (with the §13.1 targeted edits: attribution
``INIT_ORDER``, ``VARSWAPS_EXPORTS``, the facade list of ``test_repo_hygiene``); this file adds the Phase 7 rules.

Sources: Phase 7 interface contract §0.1 (D2), §0.2 (V1), §1.2, §1.3, §11, §12, §13.1, §13.4; Phase 6
``tests/infra/test_p6_imports.py`` (the pattern); IMPLEMENTATION_PLAN.md owner decision D2.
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

#: contract §11: the Phase 7 modules that must import first in a fresh interpreter
P7_MODULES = ("dlab.calibration", "dlab.rates", "dlab.vol.surface", "dlab.vol.sabr",
              "dlab.attribution.recalibration", "dlab.varswaps.convexity")
P7_PACKAGES = ("calibration", "rates")

#: contract §12: package -> public submodules in __init__ import order
SUBMODULES = {
    "calibration": ("least_squares", "synthetic", "heston", "merton", "sabr"),
    "rates": ("box_spreads",),
    "vol": ("implied", "surface", "sabr"),
}
#: contract §11: the submodule names no package may re-export a function under
SUBMODULE_NAMES = {
    "calibration": ("least_squares", "heston", "merton", "sabr", "synthetic"),
    "rates": ("box_spreads",),
    "vol": ("implied", "surface", "sabr"),
    "varswaps": ("convexity",),
}
#: contract §12 "Exports", in order
EXPORTS = {
    "calibration": (
        "QuoteSet", "ModelSpec", "CalibrationProblem", "calibrate", "CalibrationResult", "SliceFits",
        "StartRecord", "identifiability", "IdentifiabilityReport", "IdentifiabilityWarning", "latin_hypercube",
        "model_chain", "HESTON_BOUNDS", "HESTON_BOUNDS_EQUITY", "heston_model", "fit_heston", "HestonFit",
        "MERTON_BOUNDS", "merton_model", "merton_start", "fit_merton", "MertonFit", "jump_mean_multiplier",
        "sabr_model", "fit_smile", "SABRFit"),
    "rates": (
        "BoxQuote", "BoxConfig", "BoxRatePoint", "BoxCurves", "DeviationReport", "box_payoff", "box_rate",
        "box_package_from_legs", "box_quotes_from_records", "boxes_from_snapshot", "box_rate_points",
        "box_curves", "theo_deviation"),
    "vol": (
        "implied_vol", "REASON_CODES", "build_surface", "VolSurface", "SurfaceSlice", "ArbitrageReport",
        "SurfaceArbitrageError", "skew_spot_vol_beta", "smile_dynamics_beta", "snapshot_content_id",
        "SABRParams", "hagan_vol", "hagan_atm_vol", "alpha_from_atm",
        "implied_normal_vol", "NORMAL_REASON_CODES"),  # Phase 8 G10 (contract §12.1): appended
}
VARSWAPS_P7 = ("cir_laplace", "integrated_variance_moments", "IVMoments", "vol_swap_strike", "VolSwapStrike",
               "brockhaus_long", "BrockhausLong", "discrete_monitoring_ratio", "capped_variance_expectation",
               "CappedVariance")
ATTRIBUTION_P7 = ("recalibration_decomposition", "RecalibrationResult", "MarketState", "RecalPositions")
#: Phase 8 G10 (contract §12.1): the Track A names follow the recalibration block
ATTRIBUTION_P8 = ("AttributionPanel", "PairSet", "build_pairs", "IdentificationReport", "identify",
                  "adjust_pvalues", "bonferroni_power", "MULTIPLE_TESTING", "simulate_bs_world",
                  "simulate_linear_spot_vol_world", "simulate_heston_world", "planted_exposure_panel")
#: Phase 8 G10 (contract §12.1): the packages exported right after the Phase 7 ones
P8_PACKAGES = ("meanvar", "bachelier")
MODELS_ALL = ("black_scholes", "binomial", "monte_carlo", "finite_difference", "approximations", "merton",
              "heston", "paths", "perpetuals", "barriers", "exercise",
              "bachelier",  # Phase 8 G0: bachelier (stub until B1)
              "lsm", "bates")  # milestone M04: appended after bachelier
#: names that stay namespaced (§12)
NAMESPACED_ONLY = {"vol": ("price", "sabr_risks", "density_check", "backbone_beta", "fit_smile")}

VIZ_P7 = {"calibration": None, "varswaps": ("VsJensenGapData", "vs_jensen_gap_data", "plot_vs_jensen_gap")}
EXTERNAL_BANNED = ("matplotlib", "pandas", "statsmodels", "arch", "mpmath")


# --------------------------------------------------------------------------------------------- #
# fresh interpreter, through the dlab facade
# --------------------------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.parametrize("first", P7_MODULES)
def test_each_phase7_module_imports_first_in_a_fresh_interpreter(first, tmp_path):
    """The module as the first import in a fresh interpreter, then the facade: the Phase 7 exports resolve and
    nothing loads dlab.viz, matplotlib or pandas. Slow: a cold interpreter importing the whole dlab stack per
    module (the Phase 6 measurement: 1.8-2.7 s idle, up to 25 s under load; AGENTS: > 5 s is slow)."""
    code = """
        import importlib, sys
        FIRST = %r
        importlib.import_module(FIRST)
        import dlab
        for p in ("calibration", "rates"):
            pkg = getattr(dlab, p)
            assert isinstance(pkg, type(sys)) and pkg.__name__ == "dlab." + p, p
            for name in pkg.__all__:
                getattr(pkg, name)
        assert dlab.calibration.fit_heston is dlab.calibration.heston.fit_heston
        assert dlab.rates.box_rate is dlab.rates.box_spreads.box_rate
        assert dlab.vol.build_surface is dlab.vol.surface.build_surface
        assert dlab.vol.hagan_vol is dlab.vol.sabr.hagan_vol
        assert dlab.attribution.recalibration_decomposition is (
            dlab.attribution.recalibration.recalibration_decomposition)
        assert dlab.varswaps.vol_swap_strike is dlab.varswaps.convexity.vol_swap_strike
        loaded = {m.split(".")[0] for m in sys.modules}
        bad = loaded & {"matplotlib", "pandas", "statsmodels", "arch"}
        assert not bad, sorted(bad)
        assert "dlab.viz" not in sys.modules, ("importing this module imported dlab.viz", FIRST)
        print("OK")
    """ % (first,)
    _ok(_run(code, tmp_path))


def test_import_dlab_loads_calibration_and_rates_and_no_optional_extra(tmp_path):
    code = """
        import sys
        import dlab
        mods = set(sys.modules)
        SUBS = %r
        need = {"dlab.vol.surface", "dlab.vol.sabr", "dlab.attribution.recalibration", "dlab.varswaps.convexity"}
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
def test_phase7_modules_import_first_with_the_facade_bypassed(tmp_path):
    """A stub ``dlab`` package (``__path__`` only, ``dlab/__init__`` not executed): each Phase 7 module and
    each calibration / rates submodule imports first on its own and every exported name resolves. ``dlab*``
    modules are purged between targets. Slow (one subprocess importing every target fresh)."""
    targets = P7_MODULES + tuple(f"dlab.{p}.{s}" for p in P7_PACKAGES for s in SUBMODULES[p])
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
def test_dlab_exports_calibration_and_rates_after_roughvol():
    order = dlab.__all__
    i = order.index("roughvol")
    assert tuple(order[i + 1: i + 3]) == P7_PACKAGES, order
    # Phase 8 G10 (contract §11, §12.1): meanvar and bachelier follow the Phase 7 packages, then "Option"
    assert tuple(order[i + 3: i + 5]) == P8_PACKAGES, order
    assert order[i + 5] == "Option", order
    for name in P7_PACKAGES:
        mod = getattr(dlab, name)
        assert isinstance(mod, types.ModuleType) and mod.__name__ == f"dlab.{name}"
    assert "viz" not in order
    assert len(order) == len(set(order))


@pytest.mark.parametrize("pkg", sorted(EXPORTS))
def test_package_all_is_the_contract_export_list(pkg):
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
    for name in NAMESPACED_ONLY.get(pkg, ()):
        assert name not in mod.__all__, name


def test_calibration_fit_smile_is_the_calibration_function_not_the_vol_delegate():
    from dlab.calibration import sabr as cs
    from dlab.vol import sabr as vs
    assert dlab.calibration.fit_smile is cs.fit_smile
    assert dlab.calibration.fit_smile is not vs.fit_smile
    assert not hasattr(dlab.vol, "fit_smile") or "fit_smile" not in dlab.vol.__all__


def test_varswaps_appends_the_convexity_names():
    import dlab.varswaps as V
    from dlab.varswaps import convexity
    assert tuple(V.__all__[-len(VARSWAPS_P7):]) == VARSWAPS_P7
    for name in VARSWAPS_P7:
        assert getattr(V, name) is getattr(convexity, name), name
    assert isinstance(V.convexity, types.ModuleType) and "convexity" not in V.__all__


def test_attribution_appends_the_recalibration_names_and_imports_it_last():
    """Phase 7 appended the recalibration block last; Phase 8 G10 (contract §11, §12.1) re-wrote this tail
    pin: the recalibration names stay one contiguous block, followed by the ``ATTRIBUTION_P8`` block, and
    ``recalibration`` is imported after every Phase 3 module and before ``panel``, ``identification``,
    ``synthetic`` (in that order, last)."""
    import dlab.attribution as A
    from dlab.attribution import recalibration
    names = tuple(A.__all__)
    k = names.index(ATTRIBUTION_P7[0])
    assert names[k: k + len(ATTRIBUTION_P7)] == ATTRIBUTION_P7, names
    assert names[k + len(ATTRIBUTION_P7):] == ATTRIBUTION_P8, names
    for name in ATTRIBUTION_P7:
        assert getattr(A, name) is getattr(recalibration, name), name
    found = _first_level_submodules(PKG_ROOT / "attribution" / "__init__.py", "dlab.attribution")
    assert tuple(found[-4:]) == ("recalibration", "panel", "identification", "synthetic"), found


def test_models_all_is_unchanged():
    import dlab.models as M
    assert tuple(M.__all__) == MODELS_ALL
    for name in ("HestonParams", "price_grid", "simulate_paths", "price_mc_vr", "vega_report"):
        assert name not in M.__all__ and hasattr(M.heston, name), name
    for name in ("hedge_cv_price", "se_ladder", "SELadder"):
        assert name not in M.__all__ and hasattr(M.paths, name), name


@pytest.mark.parametrize("pkg_name", ["dlab.calibration", "dlab.rates", "dlab.vol", "dlab.varswaps"])
def test_package_exports_never_shadow_a_submodule(pkg_name):
    pkg = importlib.import_module(pkg_name)
    subs = sorted(m.name for m in pkgutil.iter_modules(pkg.__path__))
    assert len(pkg.__all__) == len(set(pkg.__all__)), "duplicate names in __all__"
    for sub in subs:
        obj = getattr(pkg, sub, None)
        if obj is not None:
            assert isinstance(obj, types.ModuleType), f"{pkg_name}.{sub} is not a module"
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
    # the facade keeps every Phase 7 submodule name a module (or absent)
    for names in SUBMODULE_NAMES.values():
        for name in names:
            obj = getattr(dlab, name, None)
            assert obj is None or isinstance(obj, types.ModuleType), name


# --------------------------------------------------------------------------------------------- #
# static: __init__ import order and the import graph (contract §1.3, §11)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("pkg", sorted(SUBMODULES))
def test_package_init_imports_every_public_submodule(pkg):
    found = _first_level_submodules(PKG_ROOT / pkg / "__init__.py", f"dlab.{pkg}")
    public = [s for s in found if not s.startswith("_")]
    assert tuple(public) == SUBMODULES[pkg], public
    on_disk = sorted(p.stem for p in (PKG_ROOT / pkg).glob("*.py")
                     if p.stem != "__init__" and not p.stem.startswith("_"))
    assert sorted(SUBMODULES[pkg]) == on_disk, f"a {pkg} submodule is missing from the init"


def test_dlab_init_imports_calibration_and_rates_after_the_phase6_packages():
    targets = _module_level_imports(PKG_ROOT / "__init__.py")
    idx = [targets.index(f"dlab.{p}") for p in P7_PACKAGES]
    assert idx == sorted(idx), targets
    assert idx[0] > targets.index("dlab.roughvol"), targets
    assert not [t for t in targets if t.startswith("dlab.viz")], targets


def _starts(target: str, prefixes) -> bool:
    return any(target == p or target.startswith(p + ".") for p in prefixes)


def _top_level_function_imports(path, allowed_functions) -> list[str]:
    """Imports inside functions other than ``allowed_functions`` (by the enclosing top-level def name)."""
    import ast
    tree = ast.parse(path.read_text(encoding="utf-8"))
    pkg = ["dlab", *path.parent.relative_to(PKG_ROOT).parts]
    out = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name not in allowed_functions:
            for sub in ast.walk(node):
                if isinstance(sub, ast.ImportFrom):
                    base = pkg[: len(pkg) - sub.level + 1] if sub.level else []
                    out.append(".".join(base + ([sub.module] if sub.module else [])))
                elif isinstance(sub, ast.Import):
                    out += [a.name for a in sub.names]
    return out


def test_import_graph_follows_section_1_3():
    vol = PKG_ROOT / "vol"
    # vol/surface.py: no calibration / structures / attribution / exposure (any level); diagnostics,
    # measures, greeks only inside functions
    every = _all_imports(vol / "surface.py")
    assert not [t for t in every if _starts(t, ("dlab.calibration", "dlab.structures", "dlab.attribution",
                                                 "dlab.exposure"))], every
    assert not [t for t in _module_level_imports(vol / "surface.py")
                if _starts(t, ("dlab.diagnostics", "dlab.measures", "dlab.greeks"))]
    # vol/sabr.py imports dlab.calibration only inside fit_smile
    assert not [t for t in _module_level_imports(vol / "sabr.py") if _starts(t, ("dlab.calibration",))]
    elsewhere = [t for t in _top_level_function_imports(vol / "sabr.py", ("fit_smile",))
                 if _starts(t, ("dlab.calibration",))]
    assert not elsewhere, elsewhere
    assert [t for t in _top_level_function_imports(vol / "sabr.py", ()) if _starts(t, ("dlab.calibration",))], \
        "the scan is not vacuous: fit_smile delegates to dlab.calibration.sabr"
    # calibration/*: no structures / attribution / exposure / viz at any level (FT3)
    for path in sorted((PKG_ROOT / "calibration").glob("*.py")):
        bad = [t for t in _all_imports(path)
               if _starts(t, ("dlab.structures", "dlab.attribution", "dlab.exposure", "dlab.viz"))]
        assert not bad, (path.name, bad)
    # rates/*: no models / calibration / structures at module level
    for path in sorted((PKG_ROOT / "rates").glob("*.py")):
        bad = [t for t in _module_level_imports(path)
               if _starts(t, ("dlab.models", "dlab.calibration", "dlab.structures"))]
        assert not bad, (path.name, bad)
    # attribution/recalibration.py: no structures (any level); models.heston only inside functions
    rc = PKG_ROOT / "attribution" / "recalibration.py"
    assert not [t for t in _all_imports(rc) if _starts(t, ("dlab.structures",))]
    assert not [t for t in _module_level_imports(rc) if _starts(t, ("dlab.models.heston",))]
    # models/paths.py: the V1 bans at any level
    bad = [t for t in _all_imports(PKG_ROOT / "models" / "paths.py")
           if _starts(t, ("dlab.models.heston", "dlab.models.merton", "dlab.models.monte_carlo"))]
    assert not bad, bad
    # structures/marks.py imports no vol / calibration at module level (duck-typed adapter)
    assert not [t for t in _module_level_imports(PKG_ROOT / "structures" / "marks.py")
                if _starts(t, ("dlab.vol.surface", "dlab.vol.sabr", "dlab.calibration"))]
    # varswaps/convexity.py imports no exposure / structures
    assert not [t for t in _all_imports(PKG_ROOT / "varswaps" / "convexity.py")
                if _starts(t, ("dlab.exposure", "dlab.structures"))]
    # no Phase 7 library module imports the figure package or an optional extra
    files = [vol / "surface.py", vol / "sabr.py", rc, PKG_ROOT / "varswaps" / "convexity.py"]
    files += sorted((PKG_ROOT / "calibration").glob("*.py")) + sorted((PKG_ROOT / "rates").glob("*.py"))
    for path in files:
        every = _all_imports(path)
        assert not [t for t in every if t.startswith("dlab.viz")], path.name
        assert not [t for t in every if t.split(".")[0] in EXTERNAL_BANNED], path.name
    # the Phase 7 figure module imports no matplotlib / pandas at module level
    targets = _module_level_imports(PKG_ROOT / "viz" / "calibration.py")
    assert not [t for t in targets if t.split(".")[0] in ("matplotlib", "pandas")]


# --------------------------------------------------------------------------------------------- #
# viz: lazy, unique Phase 7 names
# --------------------------------------------------------------------------------------------- #
def test_viz_phase7_names_are_unique_prefixed_and_map_to_their_defining_submodule():
    import dlab.viz as V
    from dlab.viz import calibration as VC
    from dlab.viz import varswaps as VV
    exports = V._EXPORTS
    for name in VC.__all__:
        assert exports.get(name) == "calibration", (name, exports.get(name))
        assert name.startswith(("cal_", "Cal", "plot_cal_")), name
    for name in VIZ_P7["varswaps"]:
        assert name in VV.__all__ and exports.get(name) == "varswaps", name
    others = {}
    for sub in sorted({*exports.values()} | {m.name for m in pkgutil.iter_modules(V.__path__)}):
        if sub == "calibration":
            continue
        mod = importlib.import_module(f"dlab.viz.{sub}")
        for n in getattr(mod, "__all__", ()):
            others[n] = sub
    clash = sorted(set(VC.__all__) & set(others))
    assert not clash, clash
    assert len(V.__all__) == len(set(V.__all__)) == len(exports)


def test_viz_exports_the_phase7_names_lazily_and_imports_no_matplotlib(tmp_path):
    code = """
        import importlib, sys
        import dlab.viz as V
        assert "dlab.viz.calibration" not in sys.modules, "dlab.viz imported calibration eagerly"
        mod = importlib.import_module("dlab.viz.calibration")
        for n in mod.__all__:
            assert n in V.__all__, n
            assert getattr(V, n) is getattr(mod, n), n
        for n in ("VsJensenGapData", "vs_jensen_gap_data", "plot_vs_jensen_gap"):
            assert getattr(V, n) is getattr(importlib.import_module("dlab.viz.varswaps"), n), n
        bad = [m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas")]
        assert not bad, bad
        print("OK")
    """
    _ok(_run(code, tmp_path))
