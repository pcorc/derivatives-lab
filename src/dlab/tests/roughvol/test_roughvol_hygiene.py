"""Hygiene of ``dlab/roughvol`` (Phase 6 contract §1.3, §0.5, RF1; gate G0).

The shared Phase 6 scanner of ``tests/econometrics/test_econometrics_hygiene.py`` (self-checked there) over every
``dlab/roughvol`` source, on code tokens only (comments, docstrings and f-string text are prose):

* no NUMBER token equal to 365 or 252 (signature defaults included; the time unit is the trading session and A
  comes from ``dlab.core.daycount.SESSIONS_PER_YEAR``); no ``*100`` / ``*0.01`` display factors (``1e-2``
  thresholds stay allowed); no identifier ``gamma_usd``, ``nansum`` or ``nanmean`` (L10, RF11: NaN raises or is
  dropped explicitly with a count);
* no ``matplotlib`` / ``pandas`` / ``statsmodels`` / ``arch`` import at any level (D2; the pandas side of RV.C09
  is ``dlab.data.io``, the figures are ``dlab.viz.roughvol``).

The H ≥ ½ refusal of ``roughvol/forecast.py`` is a behaviour test (B7), not a scan.

Vacuity: the "files exist and the scan is not vacuous" check skips with the reason "G10: <modules> not landed
yet" until gate G10 (contract §1.3), where the lead deletes the skip.

Sources: Phase 6 interface contract §0.1 (D2), §0.2 (L10), §0.3 RF1, RF11, §0.5, §1.3, §13.4.
"""
from __future__ import annotations

import pytest

from dlab.tests.econometrics.test_econometrics_hygiene import ROOT, missing, package_files, scan

PACKAGE = ROOT / "roughvol"
#: contract RF1 / §13.1 (B6, B7)
EXPECTED = ("__init__.py", "fbm.py", "scaling.py", "rfsv.py", "forecast.py", "benchmarks.py",
            "evaluate.py", "longmemory.py", "bias.py", "adapters.py")


def test_roughvol_files_exist_and_scan_is_not_vacuous():
    files, _ = scan(package_files("roughvol"))
    assert "roughvol/__init__.py" in files, files
    absent = missing(PACKAGE, EXPECTED)
    if absent:
        pytest.skip(f"G10: {', '.join(absent)} not landed yet")
    assert {f"roughvol/{m}" for m in EXPECTED} <= set(files), files


def test_roughvol_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = scan(package_files("roughvol"))
    assert not findings, ("time is in sessions and display scaling belongs in dlab.greeks.units:\n"
                          + "\n".join(findings))
