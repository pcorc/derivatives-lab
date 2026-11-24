"""Phase 4 labels test: every structures result type and every B6 plot-data object carries valid
measure labels and a unit for every numeric field (lead integration test, contract §13.1).

Smoke run on the shared mock (Ticket A, ``term_years`` 1.0) and the F5 mark (Ticket B at
2026-07-18), plus model-engine runs (Merton, Heston) so the ``Q-model:<id>`` labels are exercised.
Covered types: LegRow, RollResult, MarkResult, PayoffProfile, MarkCurve, CapCurve, LegJacobian,
EngineRow, EngineTable, MethodCheck, StructureGrid, DeepLegCheck, SmileResult, StructurePricing,
Clock (units only) and the B6 plot-data objects ConvergenceData, DynamicsSmiles, CostCurve,
PayoffFigureData, MarkWalkData, EngineSmileData, CapCurvePanels.

Rules asserted (contract §0.5 "Measure labels" and "Dataclasses", §13.1 "Lead labels test"):

* single or mixed: a type whose value fields all carry one label has a validated ``measure`` and
  no ``measures``; the mixed types of the §0.5 table (MarkResult, PayoffProfile, MarkCurve,
  DeepLegCheck, StructureGrid, EngineTable, DynamicsSmiles, EngineSmileData, PayoffFigureData,
  MarkWalkData) have ``measures`` and no ``measure``; ``Clock`` has neither (units only);
* every label passes ``dlab.core.result.validate_measure``; P is never involved (no ``"P"`` and no
  ``"P-forecast:<model>"`` anywhere);
* every ``measures`` key names an existing field or a series (``series`` field; EngineTable row
  names; StructureGrid's contract series ``options`` / ``sleeve`` / ``nav``), and the §0.5 table
  entries hold with the pricer's own label;
* ``units`` is a read-only mapping with a non-empty text for every numeric field: numbers, bools,
  numeric arrays, ``GreekVector`` and mappings holding numbers (a mapping field is covered by its
  own name or by ``"<field>.<key>"`` for every key);
* every result type is frozen and ``eq=False`` (the value type Clock keeps ``eq=True``);
* no field, unit, measure, diagnostics or dollar key, and no identifier in ``dlab/structures``,
  ``dlab/viz/structures.py`` or ``notebooks/defined_outcome.py``, matches ``\\bgamma_usd\\b``
  (ERRATA DO-22).

Inputs are built with the public ``dlab.structures`` exports and ``dlab.viz`` lazy exports; no
golden numbers are needed (labels and units are structural).

Sources: Phase 4 interface contract §0.5, §2.5, §5.2, §7, §8, §9, §12, §13.1; docs/conventions.md
§4 (measure labels); ERRATA DO-22, GP-27.
"""
from __future__ import annotations

import dataclasses
import io
import pathlib
import re
import tokenize
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

import dlab
import dlab.structures as S
import dlab.viz as V
from dlab.core.result import GreekVector, validate_measure

PKG_ROOT = pathlib.Path(dlab.__file__).resolve().parent
REPO = PKG_ROOT.parents[1]
GAMMA_USD = re.compile(r"\bgamma_usd\b")

SINGLE = ("LegRow", "RollResult", "CapCurve", "LegJacobian", "EngineRow", "MethodCheck",
          "SmileResult", "StructurePricing", "ConvergenceData", "CostCurve", "CapCurvePanels")
MIXED = ("MarkResult", "PayoffProfile", "MarkCurve", "DeepLegCheck", "StructureGrid",
         "EngineTable", "DynamicsSmiles", "EngineSmileData", "PayoffFigureData", "MarkWalkData")
UNITS_ONLY = ("Clock",)
ALL_TYPES = SINGLE + MIXED + UNITS_ONLY
#: StructureGrid's measures series (contract §0.5 table); it has no ``series`` field
GRID_SERIES = ("options", "sleeve", "nav")
#: mixed types the §0.5 table labels per series (PayoffFigureData has a ``series`` field too,
#: but the table labels its fields nav_T_d7 / nav_T_static / sleeve)
PER_SERIES = ("StructureGrid", "EngineTable", "DynamicsSmiles", "EngineSmileData")
TRADED, FREE = "traded", "Q-model-free"
VAL = "2026-07-18"
MOCK = dict(spot=745.38, r=0.042, q=0.0118, T=1.0)


# --------------------------------------------------------------------------------------------- #
# smoke run: build every type (about one second)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def built() -> dict[str, list[tuple[Any, dict[str, Any]]]]:
    """type name -> [(instance, context)]; context["P"] is the producing pricer's measure."""
    out: dict[str, list[tuple[Any, dict[str, Any]]]] = {t: [] for t in ALL_TYPES}

    def add(obj: Any, **ctx: Any) -> None:
        out[type(obj).__name__].append((obj, ctx))

    terms = S.ticket_a_terms(term_years=1.0)
    pr = S.mock_pricers()
    skew_marks = S.mock_skew()
    # roll: a BS-marks solve with Greeks and a Merton solve
    for name in ("bs_skew", "merton"):
        r = S.solve_plug(terms, pr[name], greeks=True)
        add(r, P=pr[name].measure)
        for row in r.blotter:
            add(row, P=pr[name].measure)
        # mark at inception (item 6 path) and a spot-only scenario grid on the solved structure
        m = S.mark_structure(r.structure, pr[name], valuation=r.structure.trade_instant,
                             t_elapsed=0.0, greeks=True)
        add(m, P=pr[name].measure)
        g = S.structure_scenario_grid(r.structure, pr[name], t_elapsed=0.0, vol_shocks=(0.0,))
        add(g, P=pr[name].measure)
        add(S.deep_leg_check(pr[name], terms.fixed_legs()[0].strike), P=pr[name].measure)
        add(S.implied_smile(pr[name], np.array([0.8, 1.0, 1.2]) * MOCK["spot"]),
            P=pr[name].measure)
    # F5 mark (Ticket B at 2026-07-18): mark, Book-path pricing, payoff, curve, grid, clock
    tb = S.ticket_b_structure()
    f5 = S.f5_pricer()
    mk = S.mark_structure(tb, f5, valuation=VAL, greeks=True)
    add(mk, P=f5.measure)
    for row in mk.blotter:
        add(row, P=f5.measure)
    add(S.price_structure(tb, f5, as_of=mk.as_of, greeks=True), P=f5.measure)
    add(S.payoff_profile(tb, S_T=np.linspace(400.0, 1100.0, 15), pricing_rate=f5.r))
    add(S.mark_curve(tb, f5, spots=np.linspace(600.0, 900.0, 7), valuation=VAL), P=f5.measure)
    add(S.structure_scenario_grid(tb, f5, valuation=VAL), P=f5.measure)
    add(tb.resolve_clock(f5.T, valuation=VAL))
    # sensitivity: cap curve, T2 Jacobian, an engine table with method-check and model rows
    add(S.cap_curve(terms, skew_marks, over="atm", grid=[0.12, 0.16], **MOCK), P="Q")
    add(S.leg_bump_jacobian(terms, skew_marks, **MOCK), P="Q")
    table = S.compare_engines(terms, {k: pr[k] for k in ("bs_flat", "crr801", "bs_skew", "merton",
                                                         "heston")})
    add(table)
    for row in table.rows:
        add(row, P=row.measure)
        add(row.deep_leg, P=row.measure)
        add(row.smile, P=row.measure)
    add(S.method_check(table), P="Q")
    # B6 plot data (F1-F7)
    add(V.binomial_convergence_data(), P="Q")
    add(V.dynamics_smile_data())
    add(V.cost_curve_data(terms, pr["bs_skew"], ratios=np.linspace(1.02, 1.5, 25)), P="Q")
    add(V.payoff_figure_data(tb, pricing_rate=f5.r, n=41))
    add(V.mark_walk_data(tb, f5, valuation=VAL, spots=np.linspace(600.0, 900.0, 7)), P=f5.measure)
    add(V.engine_smile_data(table), table=table)
    add(V.cap_curve_panels(terms, skew_marks, atm_grid=np.linspace(0.10, 0.25, 4),
                           slope_grid=np.linspace(0.0, 1.0, 3), **MOCK), P="Q")
    return out


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _is_number(v: Any) -> bool:
    return isinstance(v, (bool, int, float, np.bool_, np.number))


def _is_numeric(v: Any) -> bool:
    """A value that needs a unit: numbers (bools included), numeric arrays, Greek vectors and
    mappings holding numbers (or numeric arrays) anywhere."""
    if _is_number(v):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "biuf"
    if isinstance(v, GreekVector):
        return True
    if isinstance(v, Mapping):
        return any(_is_numeric(x) for x in v.values())
    return False


def _fields(obj: Any) -> list[str]:
    return [f.name for f in dataclasses.fields(obj)]


def _series(name: str, obj: Any) -> tuple[str, ...]:
    if name == "EngineTable":
        return tuple(row.name for row in obj.rows)
    if name == "StructureGrid":
        return GRID_SERIES
    return tuple(getattr(obj, "series", ()))


def _labels(obj: Any) -> list[str]:
    if "measure" in _fields(obj):
        return [obj.measure]
    if "measures" in _fields(obj):
        return [lab for labs in obj.measures.values() for lab in labs]
    return []


def _keys(x: Any, depth: int = 0) -> list[str]:
    """Every mapping key found in ``x`` (recursively through mappings, lists and tuples)."""
    if depth > 6:
        return []
    out: list[str] = []
    if isinstance(x, Mapping):
        for k, v in x.items():
            out.append(str(k))
            out += _keys(v, depth + 1)
    elif isinstance(x, (list, tuple)):
        for v in x:
            out += _keys(v, depth + 1)
    return out


def _instances(built, name):
    inst = built[name]
    assert inst, f"the smoke run built no {name}"
    return inst


# --------------------------------------------------------------------------------------------- #
# tests
# --------------------------------------------------------------------------------------------- #
def test_every_covered_type_was_built(built):
    for name in ALL_TYPES:
        assert built[name], f"no {name} instance in the smoke run"
    # model-engine labels are exercised
    labels = {lab for name in ALL_TYPES for obj, _ in built[name] for lab in _labels(obj)}
    assert {"Q", "Q-model:merton", "Q-model:heston", TRADED, FREE} <= labels, sorted(labels)


@pytest.mark.parametrize("name", ALL_TYPES)
def test_frozen_dataclass_and_eq_rule(built, name):
    for obj, _ in _instances(built, name):
        assert dataclasses.is_dataclass(obj) and type(obj).__name__ == name
        params = type(obj).__dataclass_params__
        assert params.frozen, f"{name} must be frozen"
        if name == "Clock":
            assert params.eq, "Clock is a value type (contract §0.5: keeps eq=True)"
            hash(obj)
        else:
            assert not params.eq, f"{name} is a result type: eq=False (contract §0.5)"


@pytest.mark.parametrize("name", ALL_TYPES)
def test_single_or_mixed_measure_rule(built, name):
    for obj, ctx in _instances(built, name):
        flds = _fields(obj)
        has_one, has_many = "measure" in flds, "measures" in flds
        if name in UNITS_ONLY:
            assert not has_one and not has_many, f"{name} holds no value: units only"
            continue
        if name in SINGLE:
            assert has_one and not has_many, f"{name} is single-label: measure only"
            validate_measure(obj.measure)
            if "P" in ctx:
                assert obj.measure == ctx["P"], (name, obj.measure, ctx["P"])
        else:
            assert has_many and not has_one, f"{name} is mixed: measures only"
            assert isinstance(obj.measures, MappingProxyType) and obj.measures, name
            for key, labs in obj.measures.items():
                assert isinstance(key, str), (name, key)
                assert isinstance(labs, tuple) and labs, (name, key, labs)
                for lab in labs:
                    validate_measure(lab)


@pytest.mark.parametrize("name", ALL_TYPES)
def test_p_is_never_involved(built, name):
    for obj, _ in _instances(built, name):
        for lab in _labels(obj):
            assert lab != "P" and not lab.startswith("P-"), (name, lab)


@pytest.mark.parametrize("name", MIXED)
def test_measures_keys_name_a_field_or_series(built, name):
    for obj, _ in _instances(built, name):
        names = set(_fields(obj)) | set(_series(name, obj))
        bad = sorted(k for k in obj.measures if k not in names)
        assert not bad, f"{name}.measures keys {bad} name no field or series"
        # types labelled per series (§0.5 table) carry an entry for every series
        if name in PER_SERIES:
            missing = sorted(set(_series(name, obj)) - set(obj.measures))
            assert not missing, f"{name}.measures lacks series {missing}"


def _expected(name: str, obj: Any, ctx: dict[str, Any]) -> dict[str, tuple[str, ...]]:
    """The contract §0.5 table entries for a mixed type."""
    P = ctx.get("P")
    if name == "MarkResult":
        return {"fund_nav_per_ref_share": (P, TRADED), "fund_nav_usd": (P, TRADED),
                "sleeve_per_share": (TRADED,), "cash_sleeve_usd": (TRADED,),
                "package_value_share": (P,), "options_nav_usd": (P,)}
    if name == "PayoffProfile":
        return {"nav_T": (FREE, TRADED), "fund_return": (FREE, TRADED),
                "plateaus": (FREE, TRADED), "sleeve_T": (TRADED,)}
    if name == "MarkCurve":
        return {"package_value": (P,), "fund_nav_per_ref_share": (P, TRADED),
                "fund_return": (P, TRADED)}
    if name == "DeepLegCheck":
        ref = (P,) if obj.reference == "bs_closed_form" else (FREE,)
        return {"price": (P,), "deep_put_value": (P,), "reference_price": ref,
                "forward_intrinsic": (FREE,)}
    if name == "StructureGrid":
        return {"options": (P,), "sleeve": (TRADED,), "nav": (P, TRADED)}
    if name == "EngineTable":
        return {row.name: (row.measure,) for row in obj.rows}
    if name == "DynamicsSmiles":
        return {"bs": ("Q",), "merton": ("Q-model:merton",), "heston": ("Q-model:heston",)}
    if name == "EngineSmileData":
        rows = {row.name: row for row in ctx["table"].rows}
        return {s: (rows[s].measure,) for s in obj.series}
    # B6 types: the §0.5 rows (nav_T_d7 / nav_T_static / sleeve; package / nav / payoff) extended
    # to every labelled value by what it is made of (returns, plateaus and bounds follow their NAV;
    # today's point follows the curve; sleeves are cash). Every key is listed (review R5-10).
    if name == "PayoffFigureData":
        nav = (FREE, TRADED)
        return {"nav_T_d7": nav, "nav_T_static": nav, "fund_return_d7": nav,
                "fund_return_static": nav, "plateaus": nav, "bounds": nav, "sleeve": (TRADED,)}
    if name == "MarkWalkData":
        return {"package": (P,), "today_package": (P,), "nav": (P, TRADED),
                "fund_return": (P, TRADED), "today_nav": (P, TRADED), "today_return": (P, TRADED),
                "payoff": (FREE, TRADED), "payoff_return": (FREE, TRADED), "sleeve": (TRADED,),
                "sleeve_T": (TRADED,)}
    raise AssertionError(name)


#: mixed types whose expected mapping above lists every key (no unlisted entry allowed)
COMPLETE = ("PayoffFigureData", "MarkWalkData")


@pytest.mark.parametrize("name", MIXED)
def test_mixed_labels_follow_the_contract_table(built, name):
    for obj, ctx in _instances(built, name):
        expected = _expected(name, obj, ctx)
        for key, labs in expected.items():
            assert key in obj.measures, f"{name}.measures has no {key!r}"
            assert obj.measures[key] == labs, (name, key, obj.measures[key], labs)
        if name in COMPLETE:
            extra = sorted(set(obj.measures) - set(expected))
            assert not extra, f"{name}.measures has unchecked keys {extra}"
        if name == "MarkResult":                 # every other entry is a package / leg field
            P = ctx["P"]
            for key, labs in obj.measures.items():
                assert labs in ((P,), (P, TRADED), (TRADED,)), (key, labs)
        if name == "EngineSmileData":            # model rows of the table, per row measure
            assert set(obj.series) <= {row.name for row in ctx["table"].rows}


@pytest.mark.parametrize("name", ALL_TYPES)
def test_units_entry_for_every_numeric_field(built, name):
    for obj, _ in _instances(built, name):
        units = obj.units
        assert isinstance(units, MappingProxyType), f"{name}.units must be read-only"
        for key, text in units.items():
            assert isinstance(key, str) and isinstance(text, str) and text.strip(), (name, key)
        missing = []
        for f in _fields(obj):
            if f in ("units", "measures", "diagnostics"):
                continue
            v = getattr(obj, f)
            if not _is_numeric(v) or f in units:
                continue
            if isinstance(v, Mapping) and v and all(f"{f}.{k}" in units for k in v):
                continue
            missing.append(f)
        assert not missing, f"{name}.units has no entry for the numeric field(s) {missing}"


@pytest.mark.parametrize("name", ALL_TYPES)
def test_no_gamma_usd_key_anywhere(built, name):
    for obj, _ in _instances(built, name):
        keys = _fields(obj)
        for f in _fields(obj):
            v = getattr(obj, f)
            if isinstance(v, (Mapping, tuple)):
                keys += _keys(v)
        bad = sorted({k for k in keys if GAMMA_USD.search(k)})
        assert not bad, f"{name} carries gamma_usd keys {bad} (ERRATA DO-22)"


def test_no_gamma_usd_identifier_in_structures_viz_or_notebook():
    paths = sorted((PKG_ROOT / "structures").glob("*.py")) + [
        PKG_ROOT / "viz" / "structures.py", REPO / "notebooks" / "defined_outcome.py"]
    offenders = []
    for path in paths:
        assert path.is_file(), path
        toks = tokenize.generate_tokens(io.StringIO(path.read_text(encoding="utf-8")).readline)
        for tok in toks:
            if tok.type == tokenize.NAME and GAMMA_USD.search(tok.string):
                offenders.append(f"{path.name}:{tok.start[0]}")
    assert not offenders, offenders
