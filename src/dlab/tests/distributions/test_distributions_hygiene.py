"""Hygiene of ``dlab/distributions`` (Phase 6 contract §1.3, §0.5, DL1–DL9; gate G0).

The shared Phase 6 scanner of ``tests/econometrics/test_econometrics_hygiene.py`` (self-checked there) over every
``dlab/distributions`` source, on code tokens only (comments, docstrings and f-string text are prose):

* no NUMBER token equal to 365 or 252 (signature defaults included); no ``*100`` / ``*0.01`` display factors
  (``1e-2`` thresholds stay allowed); no identifier ``gamma_usd``, ``nansum`` or ``nanmean``;
* no ``matplotlib`` / ``pandas`` / ``statsmodels`` / ``arch`` import at any level (D2);
* import graph: ``distributions/*`` imports no ``dlab.volforecast``, ``dlab.econometrics`` or
  ``dlab.roughvol``, at any level (the laws are the leaf that volforecast's innovations build on).

Vacuity: the "files exist and the scan is not vacuous" check skips with the reason "G10: <modules> not landed
yet" until gate G10 (contract §1.3), where the lead deletes the skip.

Sources: Phase 6 interface contract §0.1 (D2), §0.3 DL1, §0.5, §1.3, §11, §13.4.
"""
from __future__ import annotations

import pytest

from dlab.tests.econometrics.test_econometrics_hygiene import ROOT, missing, package_files, scan

PACKAGE = ROOT / "distributions"
#: contract DL / §13.1 (B3)
EXPECTED = ("__init__.py", "laws.py", "pricing.py", "smile.py")
RULES = {"banned_anywhere": ("dlab.volforecast", "dlab.econometrics", "dlab.roughvol")}


def test_distributions_files_exist_and_scan_is_not_vacuous():
    files, _ = scan(package_files("distributions"), **RULES)
    assert "distributions/__init__.py" in files, files
    absent = missing(PACKAGE, EXPECTED)
    if absent:
        pytest.skip(f"G10: {', '.join(absent)} not landed yet")
    assert {f"distributions/{m}" for m in EXPECTED} <= set(files), files


def test_distributions_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = scan(package_files("distributions"), **RULES)
    assert not findings, ("display scaling belongs in dlab.greeks.units; distributions imports no "
                          "volforecast / econometrics / roughvol:\n" + "\n".join(findings))
