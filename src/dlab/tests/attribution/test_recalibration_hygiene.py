"""Hygiene of ``dlab/attribution/recalibration.py`` (Phase 7 contract §1.3, RC; gate G0).

The shared Phase 7 scanner of ``tests/calibration/test_calibration_hygiene.py`` (self-checked there), on code
tokens only (comments, docstrings and f-string text are prose):

* no NUMBER token equal to 365, 360, 252 or 1e4 (signature defaults included); no ``*100`` / ``*0.01`` display
  factors; no identifier ``gamma_usd``, ``nansum`` or ``nanmean``;
* no module-level ``matplotlib`` / ``pandas`` import; never ``statsmodels`` / ``arch`` / ``mpmath``;
* import graph: never ``dlab.structures`` (any level; the Phase 4 no-cycle pin: attribution never imports
  structures); ``dlab.models.heston`` only inside functions.

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check asserts that every expected module
exists (the G0-to-G10 "G10: <modules> not landed yet" skip was deleted by the lead at gate G10).

Sources: Phase 7 interface contract §0.5, §1.3, §7, §13.4; Phase 4 contract (the structures no-cycle rule).
"""
from __future__ import annotations

from dlab.tests.calibration.test_calibration_hygiene import ROOT, scan

MODULE = ROOT / "attribution" / "recalibration.py"
RULES = {"banned_anywhere": ("dlab.structures",), "banned_module_level": ("dlab.models.heston",)}


def test_recalibration_file_exists_and_scan_is_not_vacuous():
    files, _ = scan([MODULE], **RULES)
    assert files == ["attribution/recalibration.py"], files


def test_recalibration_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = scan([MODULE], **RULES)
    assert not findings, ("display scaling belongs in dlab.greeks.units; recalibration never imports "
                          "structures and imports models.heston only inside functions:\n"
                          + "\n".join(findings))
