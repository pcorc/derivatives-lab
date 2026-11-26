"""Phase 4 exit: the 11-item invariant battery and the validation tiers are present and marked.

Meta-test of the Phase 4 interface contract §10 (plan §4 Phase 4 exit: "11-item invariant battery;
all tiers green"). It does not re-run the battery: the battery tests live in their owners' files
and run in the suite. This file checks, independently of those tests' code, that

1. every node id of the §10 table exists as a module-level test function, carries its pytest mark
   (items 1-10 ``invariant``, item 11 ``replication``) and is not skipped or xfailed, by parsing the
   files with ``ast``;
2. the item-10 quote-ladder variant (``structures/test_quote_ladder_invariant.py``, Phase 6 B9)
   exists, carries ``invariant`` and is active (not skipped or xfailed); the Phase 4 skipped
   placeholder in ``structures/test_roll_existence.py`` is gone (Phase 6 contract §10.5, §10.6);
3. the validation tiers of plan §5.1 have their nodes: T0 items 1, 5, 6; T1 item 7 plus the §7
   edge-case asymptotes (``structures/test_mark_edge_cases.py``); T2 item 8; T3 item 11; T4
   ``structures/test_roll.py::test_known_plug_recovery_every_pricer``;
4. the library anchors of item 11 and the existing anchors the contract keeps green (§0.6) are
   still collected by pytest, unskipped, with their marks, in a fresh pytest collection run.

Sources: Phase 4 interface contract §10, §0.6 ("Existing anchors stay green"), S11, §13.2 item 5;
Phase 6 interface contract §10.5, §10.6 (G9 switch of item 10); IMPLEMENTATION_PLAN.md §4 Phase 4
exit, §5.1 (tiers T0-T4); SPEC_DEFINED_OUTCOME_STRUCTURES §9; ERRATA DO-01, DO-07, DO-20, DO-21,
DO-26, DO-28.
"""
from __future__ import annotations

import ast
import json
import os
import pathlib
import subprocess
import sys
import textwrap

import pytest

import dlab

TESTS = pathlib.Path(dlab.__file__).resolve().parent / "tests"
REPO = TESTS.parents[2]

#: item 10's quote-ladder variant (S11; Phase 6 contract §10.5, active since gate G9)
ITEM10_QUOTE_LADDER = ("structures/test_quote_ladder_invariant.py"
                       "::test_invariant_10_quote_ladder_safety")
#: the Phase 4 skipped placeholder that G9 removed (Phase 6 contract §10.6); must stay gone
ITEM10_REMOVED_PLACEHOLDER = ("structures/test_roll_existence.py"
                              "::test_invariant_10_quote_ladder_safety_deferred_to_p6")
#: contract §10: item -> (node ids under src/dlab/tests, required mark)
BATTERY: dict[int, tuple[tuple[str, ...], str]] = {
    1: (("structures/test_roll_anchors.py::test_invariant_01_budget_identity_every_pricer",),
        "invariant"),
    2: (("structures/test_roll_existence.py::test_invariant_02_uniqueness_and_permuted_brackets",),
        "invariant"),
    3: (("structures/test_sensitivity.py::test_invariant_03_cap_monotonicity_feasible_grids",),
        "invariant"),
    4: (("structures/test_sensitivity.py::test_invariant_04_jacobian_signs",), "invariant"),
    5: (("structures/test_payoff.py::test_invariant_05_payoff_slopes_continuity_bounds",),
        "invariant"),
    6: (("structures/test_mark_battery.py::test_invariant_06_inception_identity_every_pricer",),
        "invariant"),
    7: (("structures/test_mark_battery.py::test_invariant_07_mark_to_payoff_as_t_to_zero",),
        "invariant"),
    8: (("structures/test_compare_engines.py::test_invariant_08_method_rows_within_5bp",),
        "invariant"),
    9: (("structures/test_mark_battery.py::test_invariant_09_greeks_sanity_and_dollarization",),
        "invariant"),
    10: (("structures/test_roll_existence.py::test_invariant_10_marks_safety",
          ITEM10_QUOTE_LADDER), "invariant"),
    11: (("structures/test_roll_anchors.py::test_invariant_11_t1_anchors",
          "structures/test_sensitivity.py::test_invariant_11_t2_anchors",
          "structures/test_pricing_anchors.py::test_invariant_11_f1_f2_anchors"), "replication"),
}
#: item 11's library anchors (contract §10 table)
LIBRARY_ANCHORS = (
    "test_pricing_core.py::test_bs_known_value_hull",
    "test_measures.py::test_mfiv_recovers_sigma_squared_in_bs_world",
    "test_measures.py::test_bl_density_recovers_lognormal",
    "test_measures.py::test_heston_eq27_transforms",
)
#: existing anchors that stay green (contract §0.6)
EXISTING_ANCHORS = (
    "pricing/test_heston_quadrature.py::test_ticket_a_cap_replication",
    "core/test_daycount.py::test_ticket_b_tau_is_367_over_365",
    "core/test_daycount.py::test_ticket_a_tau_is_364_over_365",
)
#: plan §5.1 validation tiers -> nodes (items by number, or node ids)
T4_NODE = "structures/test_roll.py::test_known_plug_recovery_every_pricer"
EDGE_CASE_FILE = "structures/test_mark_edge_cases.py"
TIERS = {"T0": (1, 5, 6), "T1": (7,), "T2": (8,), "T3": (11,)}
EDGE_ASYMPTOTES = ("test_spot_deep_through_the_cap", "test_spot_deep_through_the_buffer")

SKIP_MARKS = {"skip", "skipif", "xfail"}


def _split(node: str) -> tuple[pathlib.Path, str]:
    path, func = node.split("::")
    return TESTS / path, func


def _functions(path: pathlib.Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}


def _marks(fn: ast.FunctionDef) -> dict[str, ast.expr]:
    """``pytest.mark.<name>`` decorators of ``fn`` (called or bare) -> decorator node."""
    out: dict[str, ast.expr] = {}
    for dec in fn.decorator_list:
        target = dec.func if isinstance(dec, ast.Call) else dec
        if (isinstance(target, ast.Attribute) and isinstance(target.value, ast.Attribute)
                and target.value.attr == "mark" and isinstance(target.value.value, ast.Name)
                and target.value.value.id == "pytest"):
            out[target.attr] = dec
    return out


def _module_skips(path: pathlib.Path) -> list[str]:
    """Module-level skip mechanisms: a ``pytestmark`` naming skip/skipif/xfail, or a module-level
    ``pytest.importorskip`` / ``pytest.skip`` call."""
    found = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        text = ast.unparse(node)
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and "pytestmark" in text:
            if any(f"mark.{m}" in text for m in SKIP_MARKS):
                found.append(text)
        if isinstance(node, (ast.Expr, ast.Assign)) and ("importorskip(" in text
                                                         or "pytest.skip(" in text):
            found.append(text)
    return found


# --------------------------------------------------------------------------------------------- #
# 1-2. the battery nodes exist, carry their marks and are not skipped (ast)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("item", sorted(BATTERY))
def test_battery_item_nodes_exist_with_their_mark(item):
    nodes, mark = BATTERY[item]
    for node in nodes:
        path, func = _split(node)
        assert path.is_file(), f"item {item}: {path} is missing"
        fns = _functions(path)
        assert func in fns, f"item {item}: {node} is missing"
        marks = _marks(fns[func])
        assert mark in marks, f"item {item}: {node} lacks @pytest.mark.{mark} (has {sorted(marks)})"
        assert not set(marks) & SKIP_MARKS, f"item {item}: {node} is skipped or xfailed"
        assert not _module_skips(path), f"item {item}: {path.name} skips at module level"


def test_item_10_quote_ladder_variant_is_active():
    """Phase 6 G9 switch (contract §10.6): the quote-ladder variant of item 10 is a BATTERY[10]
    node, exists as a module-level test, is marked ``invariant`` and is not skipped or xfailed
    (no decorator and no module-level skip); the Phase 4 placeholder is gone."""
    assert ITEM10_QUOTE_LADDER in BATTERY[10][0], BATTERY[10]
    path, func = _split(ITEM10_QUOTE_LADDER)
    assert path.is_file(), path
    fns = _functions(path)
    assert func in fns, ITEM10_QUOTE_LADDER
    marks = _marks(fns[func])
    assert "invariant" in marks, sorted(marks)
    assert not set(marks) & SKIP_MARKS, sorted(marks)
    assert not _module_skips(path), _module_skips(path)
    old_path, old_func = _split(ITEM10_REMOVED_PLACEHOLDER)
    assert old_func not in _functions(old_path), f"{ITEM10_REMOVED_PLACEHOLDER} is back"


def test_every_battery_item_is_covered_once():
    assert sorted(BATTERY) == list(range(1, 12))
    nodes = [n for ns, _ in BATTERY.values() for n in ns]
    assert len(nodes) == len(set(nodes))
    for item, (ns, _) in BATTERY.items():
        for node in ns:
            assert f"test_invariant_{item:02d}_" in node, (item, node)


# --------------------------------------------------------------------------------------------- #
# 3. tiers (plan §5.1)
# --------------------------------------------------------------------------------------------- #
def test_validation_tiers_have_their_nodes():
    for tier, items in TIERS.items():
        for item in items:
            assert item in BATTERY, (tier, item)
    # T1 also holds the §7 edge-case asymptotes (model-free closed forms)
    fns = _functions(TESTS / EDGE_CASE_FILE)
    for name in EDGE_ASYMPTOTES:
        assert name in fns, f"T1: {EDGE_CASE_FILE}::{name} is missing"
        assert not set(_marks(fns[name])) & SKIP_MARKS, name
    # T4 synthetic known-outcome recovery
    path, func = _split(T4_NODE)
    fns = _functions(path)
    assert func in fns, f"T4: {T4_NODE} is missing"
    assert not set(_marks(fns[func])) & SKIP_MARKS, T4_NODE


# --------------------------------------------------------------------------------------------- #
# 4. a fresh pytest collection: every battery, tier and anchor node is collected, unskipped
# --------------------------------------------------------------------------------------------- #
_COLLECT = """
    import json, sys
    import pytest

    class Recorder:
        def __init__(self):
            self.items = []

        def pytest_collection_finish(self, session):
            for it in session.items:
                self.items.append({"nodeid": it.nodeid,
                                   "marks": sorted({m.name for m in it.iter_markers()})})

    rec = Recorder()
    rc = pytest.main(["--collect-only", "-qq", "-p", "no:cacheprovider", *sys.argv[1:]],
                     plugins=[rec])
    print("COLLECTED:" + json.dumps({"rc": int(rc), "items": rec.items}))
"""


@pytest.fixture(scope="module")
def collected() -> dict[str, list[str]]:
    nodes = [n for ns, _ in BATTERY.values() for n in ns]
    nodes += [T4_NODE, *LIBRARY_ANCHORS, *EXISTING_ANCHORS]
    files = sorted({"src/dlab/tests/" + n.split("::")[0] for n in nodes}
                   | {"src/dlab/tests/" + EDGE_CASE_FILE})
    env = dict(os.environ)
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    res = subprocess.run([sys.executable, "-c", textwrap.dedent(_COLLECT), *files],
                         cwd=str(REPO), capture_output=True, text=True, timeout=300, env=env)
    line = [ln for ln in res.stdout.splitlines() if ln.startswith("COLLECTED:")]
    assert line, res.stdout[-3000:] + res.stderr[-3000:]
    data = json.loads(line[-1][len("COLLECTED:"):])
    assert data["rc"] == 0, res.stdout[-3000:]
    out: dict[str, list[str]] = {}
    for it in data["items"]:
        node = it["nodeid"].replace("\\", "/").split("src/dlab/tests/", 1)[-1]
        out[node] = it["marks"]
    return out


def _instances(collected: dict[str, list[str]], node: str) -> list[list[str]]:
    """Marks of every collected instance of ``node`` (parametrized ids included)."""
    return [m for k, m in collected.items() if k == node or k.startswith(node + "[")]


def test_battery_nodes_are_collected_unskipped_with_their_marks(collected):
    for item, (nodes, mark) in BATTERY.items():
        for node in nodes:
            inst = _instances(collected, node)
            assert inst, f"item {item}: {node} is not collected"
            for marks in inst:
                assert mark in marks, (item, node, marks)
                assert not set(marks) & SKIP_MARKS, (item, node, marks)
    inst = _instances(collected, T4_NODE)
    assert len(inst) >= 8, f"T4 covers every T1 pricer plus the D6 mock: {len(inst)} instances"
    assert not any(set(m) & SKIP_MARKS for m in inst)
    for name in EDGE_ASYMPTOTES:
        assert _instances(collected, f"{EDGE_CASE_FILE}::{name}"), name


@pytest.mark.parametrize("node", LIBRARY_ANCHORS + EXISTING_ANCHORS)
def test_library_and_existing_anchors_are_still_collected(collected, node):
    inst = _instances(collected, node)
    assert inst, f"{node} is no longer collected"
    for marks in inst:
        assert not set(marks) & SKIP_MARKS, (node, marks)
