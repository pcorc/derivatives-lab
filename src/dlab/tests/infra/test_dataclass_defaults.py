"""Dataclass mapping fields never carry a shared mapping object as a plain default (M02 WP1).

Regression test for the Python 3.11 import failure of dlab 0.9.0. ``dataclasses`` rejects a
default whose type is unhashable ("mutable default <class 'mappingproxy'> ... use
default_factory"). ``types.MappingProxyType`` is unhashable on Python 3.11 and hashable from
3.12, so ``units: Mapping[str, str] = EMPTY`` imported on 3.12 and raised ``ValueError`` at
class creation on 3.11, although ``pyproject.toml`` declares ``requires-python >= 3.11``.

Two rules, both independent of the interpreter that runs them:

1. Static (AST). In every ``@dataclass`` class under ``src/dlab``, a field annotated as a
   mapping (``Mapping``, ``MutableMapping``, ``dict``, ``Dict``, ``MappingProxyType``; not
   ``ClassVar``) has no default, the default ``None``, or ``field(...)`` without ``default=``.
2. Runtime. No dataclass defined in the library has a field default that is a mapping or any
   other object whose type sets ``__hash__`` to ``None``.

Sources: docs/milestones/M02_visualization/PLAN.md section 1.2 and WP1; CHANGELOG (M02, WP1).
"""
from __future__ import annotations

import ast
import dataclasses
import importlib
import pathlib
import pkgutil
import re
from collections.abc import Mapping

import dlab

ROOT = pathlib.Path(dlab.__file__).parent
MAPPING_ANNOTATION = re.compile(r"\b(Mapping|MutableMapping|dict|Dict|MappingProxyType)\b")


def _is_dataclass_decorator(node: ast.expr) -> bool:
    target = node.func if isinstance(node, ast.Call) else node
    name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", "")
    return name == "dataclass"


def _default_is_allowed(value: ast.expr | None) -> bool:
    if value is None:
        return True
    if isinstance(value, ast.Constant) and value.value is None:
        return True
    if isinstance(value, ast.Call):
        func = value.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name == "field":
            return all(kw.arg != "default" for kw in value.keywords)
    return False


def mapping_default_findings(source: str) -> list[tuple[str, str, int]]:
    """``(class, field, line)`` for every dataclass mapping field with a disallowed default."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.ClassDef):
            continue
        if not any(_is_dataclass_decorator(d) for d in node.decorator_list):
            continue
        for stmt in node.body:
            if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
                continue
            annotation = ast.unparse(stmt.annotation)
            if "ClassVar" in annotation or not MAPPING_ANNOTATION.search(annotation):
                continue
            if not _default_is_allowed(stmt.value):
                found.append((node.name, stmt.target.id, stmt.lineno))
    return found


BAD = '''
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Mapping
EMPTY = MappingProxyType({})

@dataclass(frozen=True)
class A:
    x: float
    units: Mapping[str, str] = EMPTY
    tags: "Mapping[str, str]" = MappingProxyType({"a": "b"})
    extras: dict[str, Any] = field(default=EMPTY)
'''

GOOD = '''
import dataclasses
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Mapping
EMPTY = MappingProxyType({})

@dataclasses.dataclass
class B:
    x: float
    names: tuple[str, ...] = ()
    verdicts: tuple["EdgeVerdict", ...] = ()
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] | None = None
    REGISTRY: ClassVar[Mapping[str, str]] = EMPTY

class NotADataclass:
    units: Mapping[str, str] = EMPTY
'''


def test_scanner_catches_each_bad_form_and_exempts_the_good_ones():
    assert [(c, f) for c, f, _ in mapping_default_findings(BAD)] == [
        ("A", "units"), ("A", "tags"), ("A", "extras")]
    assert mapping_default_findings(GOOD) == []


def test_no_dataclass_mapping_field_has_a_shared_default():
    files = [p for p in sorted(ROOT.rglob("*.py")) if "__pycache__" not in p.parts]
    assert len(files) > 100
    problems = []
    for path in files:
        for cls, name, line in mapping_default_findings(path.read_text(encoding="utf-8")):
            problems.append(f"{path.relative_to(ROOT).as_posix()}:{line} {cls}.{name}")
    assert problems == [], (
        "dataclass mapping fields must use field(default_factory=...) "
        "(a mappingproxy default raises ValueError on Python 3.11):\n" + "\n".join(problems))


def _library_modules():
    for info in pkgutil.walk_packages(dlab.__path__, prefix="dlab."):
        if info.name.startswith("dlab.tests"):
            continue
        yield importlib.import_module(info.name)


def test_no_library_dataclass_has_an_unhashable_or_mapping_default_at_runtime():
    seen, problems = set(), []
    n_modules = 0
    for module in _library_modules():
        n_modules += 1
        for obj in vars(module).values():
            if not (isinstance(obj, type) and dataclasses.is_dataclass(obj)):
                continue
            if obj in seen or not obj.__module__.startswith("dlab."):
                continue
            seen.add(obj)
            for f in dataclasses.fields(obj):
                if f.default is dataclasses.MISSING:
                    continue
                if isinstance(f.default, Mapping) or type(f.default).__hash__ is None:
                    problems.append(f"{obj.__module__}.{obj.__qualname__}.{f.name}")
    assert n_modules > 100 and len(seen) > 200
    assert problems == []
