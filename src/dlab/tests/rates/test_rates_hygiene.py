"""Hygiene of ``dlab/rates`` (Phase 7 contract §1.3, BX2; gate G0).

The shared Phase 7 scanner of ``tests/calibration/test_calibration_hygiene.py`` (self-checked there) over every
``dlab/rates`` source, on code tokens only (comments, docstrings and f-string text are prose):

* no NUMBER token equal to 365, 360, 252 or 1e4 (signature defaults included): box rates are continuous
  ACT/365F and any display convention (ACT/360 money-market, bond-equivalent) goes through
  ``dlab.core.curves.convert_rate``; no basis-point scaling in ``rates/`` (no ``*100`` / ``*0.01`` / ``1e4``);
* no identifier ``gamma_usd``, ``nansum`` or ``nanmean``;
* no module-level ``matplotlib`` / ``pandas`` import (a pandas loader, if ever, lives in ``dlab/data/io.py``);
  never ``statsmodels`` / ``arch`` / ``mpmath``;
* import graph: no module-level import of ``dlab.models``, ``dlab.calibration`` or ``dlab.structures``.

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check skips with the reason
"G10: <modules> not landed yet" until gate G10, when the lead deletes the skip.

Sources: Phase 7 interface contract §0.3 BX2, §0.5, §1.3, §13.4; ERRATA HP-10.
"""
from __future__ import annotations

from dlab.tests.calibration.test_calibration_hygiene import ROOT, package_files, scan, skip_until_landed

PACKAGE = ROOT / "rates"
#: contract §8 / §13.1 (B7)
EXPECTED = ("__init__.py", "box_spreads.py")
RULES = {"banned_module_level": ("dlab.models", "dlab.calibration", "dlab.structures")}


def test_rates_files_exist_and_scan_is_not_vacuous():
    files, _ = scan(package_files("rates"), **RULES)
    assert "rates/__init__.py" in files, files
    skip_until_landed([PACKAGE / m for m in EXPECTED])
    assert {f"rates/{m}" for m in EXPECTED} <= set(files), files


def test_rates_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = scan(package_files("rates"), **RULES)
    assert not findings, ("box rates are continuous ACT/365F; display conventions only through "
                          "dlab.core.curves; rates imports no models / calibration / structures at module "
                          "level:\n" + "\n".join(findings))
