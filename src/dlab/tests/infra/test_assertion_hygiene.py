"""Static checks that test assertions can fail (AGENTS hard rules; Phase 4 review R5).

Two patterns make a check silently vacuous:

* **A helper assertion used as a value.** ``assert_close`` and ``assert_mc_within`` return None, so
  ``assert_close(a, b, rtol=...) and np.isnan(x)`` short-circuits: the right-hand clause never runs,
  and the line has no ``assert``, so it would assert nothing even if it ran. The same holds for a
  helper inside ``assert``, ``not``, a comparison or a conditional expression.
* **A bare boolean statement.** A comparison, a boolean operation, ``not x`` or a predicate call
  (``np.isnan(x)``, ``np.allclose(a, b)``, ``isinstance(x, T)`` …) written as a statement computes a
  truth value and discards it.

Both are scanned with ``ast`` over the whole source tree (``src/dlab`` including the tests,
``tools`` and ``notebooks``), so they cannot come back anywhere.

A third check covers the hard rule "tests never use exact float equality" for the Phase 4 test files
(the older phases predate the scan and are out of its scope): inside an ``assert``, ``==`` / ``!=``
against a float literal (or a list or tuple holding one) is flagged; use ``assert_close`` with
``rtol=1e-15`` (contract §13.4), or ``atol=1e-300`` for an exact zero. The condition of a
conditional expression is exempt (it selects the expected value from a parameter; it asserts
nothing).

Each scanner is first checked on small synthetic sources (it flags what it must and nothing else),
so a clean scan means something.

Sources: AGENTS.md hard rules (no exact float equality; checks must be able to fail); Phase 4
interface contract §13.4; Phase 4 review findings R5-02 … R5-08, R5-16.
"""
from __future__ import annotations

import ast
import pathlib
import textwrap

import pytest

REPO = pathlib.Path(__file__).resolve().parents[4]
SRC = REPO / "src" / "dlab"
TESTS = SRC / "tests"
SCAN_ROOTS = (SRC, REPO / "tools", REPO / "notebooks")
#: Phase 4 test files (contract §13.1 ownership table), relative to src/dlab/tests
PHASE4_TEST_GLOBS = ("structures/*.py", "viz/test_structures_*.py",
                     "viz/test_defined_outcome_notebook.py", "infra/test_p4_*.py", "_p4_*.py")
#: helper assertions that return None (dlab.tests._helpers)
HELPERS = ("assert_close", "assert_mc_within")
#: predicate calls whose result is a truth value
PREDICATES = frozenset({"allclose", "isclose", "isnan", "isfinite", "isinf", "array_equal",
                        "array_equiv", "all", "any", "isinstance", "issubclass", "callable",
                        "hasattr"})


def _name(f: ast.AST) -> str | None:
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        return f.attr
    return None


def _is_helper(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and _name(node.func) in HELPERS


def vacuous_findings(source: str) -> list[tuple[int, str]]:
    """(line, reason) for every helper assertion used as a value and every bare boolean
    statement in ``source``."""
    tree = ast.parse(source)
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.BoolOp) and any(_is_helper(v) for v in node.values):
            out.append((node.lineno, "helper assertion inside and/or (returns None: later "
                                     "clauses never run)"))
        elif isinstance(node, ast.Assert) and _is_helper(node.test):
            out.append((node.lineno, "assert <helper>(...) (None: always fails)"))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) \
                and _is_helper(node.operand):
            out.append((node.lineno, "not <helper>(...)"))
        elif isinstance(node, ast.Compare) and any(
                _is_helper(x) for x in (node.left, *node.comparators)):
            out.append((node.lineno, "helper assertion inside a comparison"))
        elif isinstance(node, ast.IfExp) and _is_helper(node.test):
            out.append((node.lineno, "helper assertion as a condition"))
        if isinstance(node, ast.Expr):
            v = node.value
            if isinstance(v, (ast.Compare, ast.BoolOp)) and not (
                    isinstance(v, ast.BoolOp) and any(_is_helper(x) for x in v.values)):
                out.append((node.lineno, "bare comparison or boolean statement (no assert)"))
            elif isinstance(v, ast.UnaryOp) and isinstance(v.op, ast.Not):
                out.append((node.lineno, "bare not-expression (no assert)"))
            elif isinstance(v, ast.Call) and _name(v.func) in PREDICATES:
                out.append((node.lineno, f"bare predicate call {_name(v.func)}() (no assert)"))
    return sorted(out)


def _is_float_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        node = node.operand
    if isinstance(node, ast.Constant):
        return type(node.value) is float
    if isinstance(node, (ast.List, ast.Tuple)):
        return any(_is_float_literal(e) for e in node.elts)
    return False


def float_equality_findings(source: str) -> list[int]:
    """Lines of ``assert`` statements that compare with ``==`` / ``!=`` against a float literal
    (the condition of a conditional expression is exempt)."""
    tree = ast.parse(source)
    out: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        stack: list[ast.AST] = [node.test]
        while stack:
            n = stack.pop()
            if isinstance(n, ast.IfExp):
                stack += [n.body, n.orelse]
                continue
            if isinstance(n, ast.Compare):
                operands = [n.left, *n.comparators]
                for i, op in enumerate(n.ops):
                    if isinstance(op, (ast.Eq, ast.NotEq)) and (
                            _is_float_literal(operands[i]) or _is_float_literal(operands[i + 1])):
                        out.append(n.lineno)
            stack.extend(ast.iter_child_nodes(n))
    return sorted(set(out))


def _python_files(roots) -> list[pathlib.Path]:
    files = []
    for root in roots:
        if root.is_dir():
            files += [p for p in sorted(root.rglob("*.py")) if "__pycache__" not in p.parts]
    return files


# --------------------------------------------------------------------------------------------- #
# the scanners on synthetic sources
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("code", [
    "assert_close(a, b, rtol=1e-15) and np.isnan(x)",                     # R5-02 … R5-08 shape
    "assert_close(a, 1.0, rtol=1e-15) and assert_close(b, 2.0, rtol=1e-14)",
    "assert x > 0 and assert_close(a, b, atol=1e-9)",
    "assert assert_close(a, b, rtol=1e-15)",
    "ok = not assert_close(a, b, rtol=1e-15)",
    "ok = assert_close(a, b, rtol=1e-15) is None",
    "y = 1 if assert_mc_within(e, s, t) else 2",
    "H.assert_close(a, b, rtol=1e-15) or fail()",
    "x == 1",
    "a and b",
    "not ok",
    "np.isnan(x)",
    "np.allclose(a, b)",
    "isinstance(x, float)",
])
def test_vacuous_scanner_flags_each_pattern(code):
    assert vacuous_findings(code), code


@pytest.mark.parametrize("code", [
    "assert_close(a, b, rtol=1e-15)\nassert np.isnan(x)",
    "assert x == 1 and y == 2",
    "ok = a == b",
    "assert np.all(np.isnan(x))",
    "if a and b:\n    pass",
    "f(x == 1)",
    "assert_mc_within(e, s, t, n_tests=3)",
])
def test_vacuous_scanner_passes_real_assertions(code):
    assert vacuous_findings(code) == [], code


def test_vacuous_scanner_reports_the_line():
    code = textwrap.dedent("""
        def test_x():
            tau = f()
            assert_close(tau[:2], [0.5, 0.25], rtol=1e-15) and np.isnan(tau[2])
    """)
    assert [line for line, _ in vacuous_findings(code)] == [4]


@pytest.mark.parametrize("code", [
    "assert m.forward == 800.0",
    "assert x.dv == 0.01 and y",
    "assert f(0.0) == 0.0",
    "assert 0.2 == m(100.0)",
    "assert x != -1.5",
    "assert x.tolist() == [1.0, 2.0]",
    "assert all(v == 0.0 for v in vals)",
])
def test_float_equality_scanner_flags_literals(code):
    assert float_equality_findings(code), code


@pytest.mark.parametrize("code", [
    "assert_close(m.forward, 800.0, rtol=1e-15)",
    "assert n == 3",
    "assert s == 'dates'",
    "assert x <= 0.0",
    "assert src == ('terms' if r_s == 0.0 else 'pricing_rate')",
    "if spot == 734.53:\n    pass",
    "ok = x == 0.0",
])
def test_float_equality_scanner_passes_the_rest(code):
    assert float_equality_findings(code) == [], code


# --------------------------------------------------------------------------------------------- #
# the scans
# --------------------------------------------------------------------------------------------- #
def test_no_vacuous_assertions_anywhere_in_the_source_tree():
    """No helper assertion is used as a value and no boolean statement is left without
    ``assert``, in src/dlab (library and tests), tools and notebooks."""
    files = _python_files(SCAN_ROOTS)
    assert len(files) > 100, "the scan found too few files (wrong repository root?)"
    hits = []
    for path in files:
        for line, why in vacuous_findings(path.read_text(encoding="utf-8")):
            hits.append(f"{path.relative_to(REPO)}:{line}: {why}")
    assert not hits, "vacuous checks:\n" + "\n".join(hits)


def test_phase4_tests_use_no_exact_float_equality():
    """AGENTS hard rule on the Phase 4 test files: no ``==`` / ``!=`` against a float literal
    inside an ``assert`` (use assert_close, rtol 1e-15, or atol 1e-300 for an exact zero)."""
    files = sorted({p for g in PHASE4_TEST_GLOBS for p in TESTS.glob(g)})
    assert len(files) > 30, "the Phase 4 test files were not found"
    hits = []
    for path in files:
        for line in float_equality_findings(path.read_text(encoding="utf-8")):
            hits.append(f"{path.relative_to(REPO)}:{line}")
    assert not hits, "exact float equality in an assert:\n" + "\n".join(hits)
