"""Hygiene of ``dlab/greeks/surfaces.py`` and ``dlab/greeks/shadow.py`` (Phase 6 contract §1.3, GS1–GS4; gate G0).

The shared Phase 6 scanner of ``tests/econometrics/test_econometrics_hygiene.py`` (self-checked there) over the
two Phase 6 greeks modules, on code tokens only (comments, docstrings and f-string text are prose):

* no NUMBER token equal to 365 or 252, signature defaults included (GS3: A is the keyword
  ``sessions_per_year=SESSIONS_PER_YEAR``; one calendar minute is built from ``DAYS_PER_YEAR``); no ``*100`` /
  ``*0.01`` display factors (display scaling only through ``dlab.greeks.units.to_display``); no identifier
  ``gamma_usd``, ``nansum`` or ``nanmean``;
* no ``matplotlib`` / ``pandas`` / ``statsmodels`` / ``arch`` import at any level (D2);
* GS4 import discipline: at module level only the standard library, numpy, scipy, ``dlab.core``,
  ``dlab._util``, ``dlab.greeks.bsm`` and ``dlab.greeks.units`` (``dlab/__init__`` imports greeks before
  exposure, and exposure imports greeks), so ``dlab.exposure``, ``dlab.structures`` and ``dlab.econometrics``
  are imported inside functions only;
* GS1: the identifier ``scenario_grid`` never appears (``core.market.scenario_grid`` floors σ at 1e-8 silently).

Vacuity: the "files exist and the scan is not vacuous" check skips with the reason "G10: <modules> not landed
yet" until gate G10 (contract §1.3), where the lead deletes the skip.

Sources: Phase 6 interface contract §0.1 (D2, D5), §0.3 GS1–GS4, §0.5, §1.3, §11, §13.4.
"""
from __future__ import annotations

import io
import tokenize

import pytest

from dlab.tests.econometrics.test_econometrics_hygiene import ROOT, missing, scan

PACKAGE = ROOT / "greeks"
#: contract GS / §13.1 (B8)
EXPECTED = ("surfaces.py", "shadow.py")
#: GS4: the complete module-level allow-list beyond the standard library
ALLOWED_MODULE_LEVEL = ("numpy", "scipy", "dlab.core", "dlab._util", "dlab.greeks.bsm",
                        "dlab.greeks.units")


def _paths():
    return [PACKAGE / m for m in EXPECTED]


def _names_scenario_grid(source: str) -> list[int]:
    return [t.start[0] for t in tokenize.generate_tokens(io.StringIO(source).readline)
            if t.type == tokenize.NAME and t.string == "scenario_grid"]


def test_surfaces_files_exist_and_scan_is_not_vacuous():
    absent = missing(PACKAGE, EXPECTED)
    if absent:
        pytest.skip(f"G10: {', '.join(absent)} not landed yet")
    files, _ = scan(_paths(), allowed_module_level=ALLOWED_MODULE_LEVEL)
    assert files == ["greeks/shadow.py", "greeks/surfaces.py"], files


def test_scenario_grid_scanner_finds_the_name():
    assert _names_scenario_grid("from dlab.core.market import scenario_grid\n") == [1]
    assert _names_scenario_grid("x = m.scenario_grid(1)\n") == [1]
    assert _names_scenario_grid('"""never scenario_grid"""\n# scenario_grid\n') == []


def test_surfaces_and_shadow_follow_the_unit_and_import_rules():
    _, findings = scan(_paths(), allowed_module_level=ALLOWED_MODULE_LEVEL)
    for p in _paths():
        if p.is_file():
            findings += [f"greeks/{p.name} line {ln}: names scenario_grid (GS1)"
                         for ln in _names_scenario_grid(p.read_text(encoding="utf-8"))]
    assert not findings, ("display scaling only through dlab.greeks.units; exposure / structures / "
                          "econometrics only inside functions (GS4):\n" + "\n".join(findings))
