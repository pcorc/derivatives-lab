"""Hygiene of the Phase 7 ``dlab/vol`` modules ``surface.py`` and ``sabr.py`` (Phase 7 contract §1.3; gate G0).

The shared Phase 7 scanner of ``tests/calibration/test_calibration_hygiene.py`` (self-checked there), on code
tokens only (comments, docstrings and f-string text are prose):

* no NUMBER token equal to 365, 360, 252 or 1e4 (signature defaults included); no ``*100`` / ``*0.01`` display
  factors; no identifier ``gamma_usd``, ``nansum`` or ``nanmean``;
* no module-level ``matplotlib`` / ``pandas`` import; never ``statsmodels`` / ``arch`` / ``mpmath`` (the SABR
  high-precision reference is a test oracle built on ``decimal``);
* ``vol/surface.py`` (SF1): never imports ``dlab.calibration``, ``dlab.structures``, ``dlab.attribution`` or
  ``dlab.exposure`` (any level); imports ``dlab.diagnostics``, ``dlab.measures`` and ``dlab.greeks`` only inside
  functions; module-level imports only from the standard library, numpy, scipy, ``dlab._util``, ``dlab.core``,
  ``dlab.data.schemas`` and ``dlab.vol.implied``;
* ``vol/sabr.py``: imports ``dlab.calibration`` only inside ``fit_smile``.

``vol/implied.py`` (Phase 1) is not scanned here.

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check skips with the reason
"G10: <modules> not landed yet" until gate G10, when the lead deletes the skip.

Sources: Phase 7 interface contract §0.3 SF1, §0.5, §1.3, §13.4.
"""
from __future__ import annotations

from dlab.tests.calibration.test_calibration_hygiene import ROOT, scan, skip_until_landed

PACKAGE = ROOT / "vol"
#: contract SF1, SB1 / §13.1 (B1, B5)
EXPECTED = ("surface.py", "sabr.py")
ALLOWED_SURFACE = ("numpy", "scipy", "dlab._util", "dlab.core", "dlab.data.schemas", "dlab.vol.implied")
PER_FILE = {
    "surface.py": {"banned_anywhere": ("dlab.calibration", "dlab.structures", "dlab.attribution",
                                       "dlab.exposure"),
                   "banned_module_level": ("dlab.diagnostics", "dlab.measures", "dlab.greeks"),
                   "allowed_module_level": ALLOWED_SURFACE},
    "sabr.py": {"only_inside": {"dlab.calibration": ("fit_smile",)}},
}


def _paths():
    return [PACKAGE / m for m in EXPECTED]


def test_vol_p7_files_exist_and_scan_is_not_vacuous():
    skip_until_landed(_paths())
    files, _ = scan(_paths(), per_file=PER_FILE)
    assert {f"vol/{m}" for m in EXPECTED} <= set(files), files


def test_vol_p7_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = scan(_paths(), per_file=PER_FILE)
    assert not findings, ("display scaling belongs in dlab.greeks.units; vol.surface stays below calibration / "
                          "structures / attribution / exposure, and vol.sabr imports calibration only inside "
                          "fit_smile:\n" + "\n".join(findings))
