"""Hygiene of ``dlab/volforecast`` (Phase 6 contract §1.3, §0.5, VF1, VF2; gate G0).

The shared Phase 6 scanner of ``tests/econometrics/test_econometrics_hygiene.py`` (self-checked there) over every
``dlab/volforecast`` source, on code tokens only (comments, docstrings and f-string text are prose):

* no NUMBER token equal to 365 or 252 (signature defaults included); no ``*100`` / ``*0.01`` display factors
  (``1e-2`` thresholds stay allowed); no identifier ``gamma_usd``, ``nansum`` or ``nanmean``.
  ``volforecast/base.py`` is the only home of the unit constants (VF2): the lines assigning
  ``ANNUALIZATION_DEFAULT``, ``PCT_SCALE`` and ``VOL_POINTS`` are exempt, nothing else in it;
* no ``matplotlib`` / ``pandas`` / ``statsmodels`` / ``arch`` import at any level (D2; `arch` is a test oracle
  only), and no module named ``arch.py`` anywhere in the package (VF1, §13.4);
* import graph (contract §11): volforecast imports no ``dlab.roughvol`` at module level.

Vacuity: the "files exist and the scan is not vacuous" check skips with the reason "G10: <modules> not landed
yet" until gate G10 (contract §1.3), where the lead deletes the skip.

Sources: Phase 6 interface contract §0.1 (D2), §0.3 VF1, VF2, §0.5, §1.3, §11, §13.4.
"""
from __future__ import annotations

import pytest

from dlab.tests.econometrics.test_econometrics_hygiene import (BASE_CONSTANTS, ROOT, missing,
                                                               package_files, scan)

PACKAGE = ROOT / "volforecast"
#: contract VF1 / §13.1 (B4, B5)
EXPECTED = ("__init__.py", "base.py", "innovations.py", "recursions.py", "garch.py", "ewma.py",
            "estimation.py", "evaluation.py", "bridge.py", "providers.py", "vrp.py")
RULES = {"banned_module_level": ("dlab.roughvol",)}
EXEMPT = {"base.py": BASE_CONSTANTS}


def test_volforecast_files_exist_and_scan_is_not_vacuous():
    files, _ = scan(package_files("volforecast"), exempt=EXEMPT, **RULES)
    assert "volforecast/__init__.py" in files, files
    absent = missing(PACKAGE, EXPECTED)
    if absent:
        pytest.skip(f"G10: {', '.join(absent)} not landed yet")
    assert {f"volforecast/{m}" for m in EXPECTED} <= set(files), files


def test_volforecast_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = scan(package_files("volforecast"), exempt=EXEMPT, **RULES)
    assert not findings, ("unit constants live only in volforecast/base.py and display scaling in "
                          "dlab.greeks.units; volforecast imports no roughvol at module level:\n"
                          + "\n".join(findings))


def test_no_module_is_named_arch():
    """VF1: no module named ``arch.py`` (avoids confusion with the `arch` oracle package)."""
    named = sorted(p.relative_to(ROOT).as_posix() for p in package_files("volforecast")
                   if p.stem == "arch")
    assert not named, named
