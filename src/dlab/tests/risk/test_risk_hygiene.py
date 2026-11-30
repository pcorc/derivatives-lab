"""Hygiene of ``dlab/exposure/p_scenarios.py`` (Phase 8 contract §1.3, VR1; gate G0).

Scope: the P-scenario / VaR module (builder B9). The shared Phase 8 helpers of
``tests/bachelier/test_bachelier_hygiene.py`` (self-checked there), on code tokens only (the existing exposure
hygiene scan of ``tests/exposure/test_exposure_hygiene.py`` covers the file as well):

* no NUMBER token equal to 365, 360, 252 or 1e4 (``horizon_sessions`` and ``horizon_years`` are both explicit; one
  session is never silently 1/252 of a year, VR4) and no ``*100`` / ``*0.01`` display factors; no ``nansum`` /
  ``nanmean`` (NaN P&L cells are excluded and counted, VR6); no ``np.trapz`` / ``np.trapezoid`` / ``np.math``;
* never ``statsmodels`` / ``arch`` / ``mpmath`` / ``hypothesis`` / ``plotly`` / ``networkx`` / ``cvxpy`` /
  ``dlab.viz`` / ``dlab.tests``; no module-level ``matplotlib`` / ``pandas``;
* import graph (any level): never ``dlab.volforecast``, ``dlab.roughvol`` or ``dlab.models.heston`` — the
  generators' outputs are duck-typed (VR1).

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check asserts that every expected module
exists and is no longer a G0 stub (the G0-to-G10 "G10: <modules> not landed yet" skip was deleted by the lead
at gate G10).

Sources: Phase 8 interface contract §0.3 VR1, VR4, VR6, §0.5, §1.3, §13.4.
"""
from __future__ import annotations

from dlab.tests.bachelier.test_bachelier_hygiene import ROOT, p8_scan, assert_landed

MODULE = ROOT / "exposure" / "p_scenarios.py"
RULES = {"banned_anywhere": ("dlab.volforecast", "dlab.roughvol", "dlab.models.heston")}


def test_risk_files_exist_and_scan_is_not_vacuous():
    assert_landed([MODULE])
    files, _ = p8_scan([MODULE], **RULES)
    assert files == ["exposure/p_scenarios.py"], files


def test_risk_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = p8_scan([MODULE], **RULES)
    assert not findings, ("the VaR pipeline takes explicit horizons in sessions and years, counts NaN cells and "
                          "duck-types its generators (no volforecast / roughvol / models.heston import):\n"
                          + "\n".join(findings))
