"""Hygiene of ``dlab/meanvar`` (Phase 8 contract §1.3, MV1, MV3; gate G0).

The shared Phase 8 helpers of ``tests/bachelier/test_bachelier_hygiene.py`` (self-checked there), on code tokens
only (comments, docstrings and f-string text are prose):

* no NUMBER token equal to 365, 360, 252 or 1e4 and no ``*100`` / ``*0.01`` display factors (no implicit
  annualization, MK-10: ``annualize`` takes the period count from the caller); no ``nansum`` / ``nanmean``; no
  ``np.trapz`` / ``np.trapezoid`` / ``np.math``;
* never ``statsmodels`` / ``arch`` / ``mpmath`` / ``hypothesis`` / ``plotly`` / ``networkx`` and never an
  ``import cvxpy`` (any level): the optional backend is reached only through ``require_extra("cvxpy")`` (the
  ``opt`` extra), and only inside ``meanvar/solvers.py``; no module-level ``matplotlib`` / ``pandas``;
* import graph (any level): nothing from ``dlab.statarb``, ``dlab.volforecast``, ``dlab.exposure``,
  ``dlab.structures``, ``dlab.viz`` or ``dlab.tests``. The covariance substrate is ``dlab.econometrics.covariance``.

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check asserts that every expected module
exists and is no longer a G0 stub (the G0-to-G10 "G10: <modules> not landed yet" skip was deleted by the lead
at gate G10).

Sources: Phase 8 interface contract §0.3 MV1–MV3, §0.5, §1.3, §13.4; ERRATA MK-10.
"""
from __future__ import annotations

import ast

from dlab.tests.bachelier.test_bachelier_hygiene import ROOT, p8_scan, assert_landed

PACKAGE = ROOT / "meanvar"
#: contract MV1 / §13.1 (B3)
EXPECTED = ("__init__.py", "types.py", "estimators.py", "portfolio.py", "solvers.py", "frontier.py",
            "analytic.py", "geometry.py")
RULES = {"banned_anywhere": ("dlab.statarb", "dlab.volforecast", "dlab.exposure", "dlab.structures")}


def _paths():
    return sorted(p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)


def _require_extra_args(source: str) -> list[tuple[int, str]]:
    """(line, first argument) of every ``require_extra(...)`` call."""
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if name == "require_extra":
                arg = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else "?"
                out.append((node.lineno, str(arg)))
    return out


def test_meanvar_files_exist_and_scan_is_not_vacuous():
    files, _ = p8_scan(_paths(), **RULES)
    assert "meanvar/__init__.py" in files, files
    assert_landed([PACKAGE / m for m in EXPECTED])
    assert {f"meanvar/{m}" for m in EXPECTED} <= set(files), files


def test_meanvar_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = p8_scan(_paths(), **RULES)
    assert not findings, ("mean-variance takes no implicit annualization or display scaling, and imports no "
                          "statarb / volforecast / exposure / structures / viz / cvxpy:\n" + "\n".join(findings))


def test_cvxpy_only_through_require_extra_inside_solvers():
    offenders = []
    for p in _paths():
        for line, arg in _require_extra_args(p.read_text(encoding="utf-8")):
            if arg == "cvxpy" and p.name != "solvers.py":
                offenders.append(f"meanvar/{p.name} line {line}: require_extra('cvxpy') outside solvers.py")
    assert not offenders, offenders
