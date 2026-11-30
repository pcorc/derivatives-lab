"""Mechanical check of docs/TRACEABILITY.md (IMPLEMENTATION_PLAN.md §6).

For every table row whose Status starts with ``implemented`` or ``partial``:
  * every dotted path in the Function column must import (module + attributes); an entry of the form
    ``tools/<path>.py::<name>`` (repository tooling, not importable from src/) must name a top-level
    function or class in that file — checked statically with ``ast`` (M02);
  * every pytest node id in the Tests column must exist (file present and the test
    function defined — checked statically with ``ast``, no test collection needed);
and for every row (any status):
  * every errata id cited in the Errata column must exist in specs/ERRATA.md.

Usage:  python tools/trace_check.py        (exit code 0 = consistent)
Also run inside the suite by src/dlab/tests/infra/test_traceability.py.
"""
from __future__ import annotations

import ast
import importlib
import pathlib
import re
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "TRACEABILITY.md"
ERRATA = REPO / "specs" / "ERRATA.md"
TEST_ROOT = REPO / "src" / "dlab" / "tests"
CHECKED = ("implemented", "partial")
ERRATA_ID = re.compile(r"\b([A-Z]{2}-\d{2})\b")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def parse_rows(text: str) -> list[dict[str, str]]:
    """Rows of every markdown table that has Function, Tests and Status columns."""
    rows: list[dict[str, str]] = []
    header: list[str] | None = None
    for line in text.splitlines():
        if not line.lstrip().startswith("|"):
            header = None
            continue
        cells = _cells(line)
        if header is None:
            header = [c.lower() for c in cells]
            continue
        if all(set(c) <= set("-: ") for c in cells):
            continue  # separator row
        if {"function", "tests", "status"} <= set(header):
            rows.append(dict(zip(header, cells)))
    return rows


def _items(cell: str) -> list[str]:
    return [x.strip().strip("`").strip() for x in cell.split(";") if x.strip().strip("`").strip() not in ("", "—", "-")]


def _resolve(dotted: str):
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for attr in parts[i:]:
            obj = getattr(obj, attr)  # AttributeError propagates
        return obj
    raise ImportError(f"no importable prefix in {dotted!r}")


def _tool_function_exists(ref: str) -> bool:
    """``tools/<path>.py::<name>``: a top-level function or class in a tool script (AST, never imported)."""
    file_part, _, name = ref.partition("::")
    path = REPO / file_part
    if not path.is_file() or not name:
        return False
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return any(isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and x.name == name
               for x in tree.body)


def _test_exists(node_id: str) -> bool:
    file_part, _, name = node_id.partition("::")
    path = (TEST_ROOT / file_part) if not file_part.startswith("src/") else (REPO / file_part)
    if not path.is_file() or not name:
        return False
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = name.split("::")
    scope = tree.body
    for n in names[:-1]:  # Class::method
        cls = next((x for x in scope if isinstance(x, ast.ClassDef) and x.name == n), None)
        if cls is None:
            return False
        scope = cls.body
    leaf = names[-1].split("[")[0]  # drop parametrize ids
    return any(isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and x.name == leaf for x in scope)


def check(doc: pathlib.Path = DOC, errata: pathlib.Path = ERRATA) -> tuple[list[str], int]:
    """Return (problems, number_of_rows_checked)."""
    src = str(REPO / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    problems: list[str] = []
    rows = parse_rows(doc.read_text(encoding="utf-8"))
    known_errata = set(ERRATA_ID.findall(errata.read_text(encoding="utf-8"))) if errata.is_file() else set()
    n_checked = 0
    for row in rows:
        rid = row.get("id", "?")
        for eid in ERRATA_ID.findall(row.get("errata", "")):
            if eid not in known_errata:
                problems.append(f"{rid}: errata id {eid} not found in specs/ERRATA.md")
        if not row.get("status", "").lower().startswith(CHECKED):
            continue
        n_checked += 1
        funcs, tests = _items(row.get("function", "")), _items(row.get("tests", ""))
        if not funcs:
            problems.append(f"{rid}: status {row['status']!r} but no Function listed")
        if not tests:
            problems.append(f"{rid}: status {row['status']!r} but no Tests listed")
        for f in funcs:
            if f.startswith("tools/"):
                if not _tool_function_exists(f):
                    problems.append(f"{rid}: function {f} does not resolve (no such tool file or top-level name)")
                continue
            try:
                _resolve(f)
            except Exception as exc:  # noqa: BLE001 - report every failure kind
                problems.append(f"{rid}: function {f} does not resolve ({type(exc).__name__}: {exc})")
        for t in tests:
            if not _test_exists(t):
                problems.append(f"{rid}: test {t} not found")
    return problems, n_checked


def main() -> int:
    problems, n = check()
    if problems:
        print(f"TRACEABILITY: {len(problems)} problem(s) in {n} checked row(s):")
        for p in problems:
            print("  -", p)
        return 1
    print(f"TRACEABILITY: OK ({n} implemented/partial rows checked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
