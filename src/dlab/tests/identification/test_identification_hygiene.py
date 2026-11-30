"""Hygiene of the Track A identification modules (Phase 8 contract §1.3, ID1; gate G0).

Scope: ``attribution/panel.py``, ``attribution/identification.py``, ``attribution/synthetic.py`` (builder B6). The
shared Phase 8 helpers of ``tests/bachelier/test_bachelier_hygiene.py`` (self-checked there), on code tokens only:

* no NUMBER token equal to 365, 360, 252 or 1e4 (the trading clock is ``1/SESSIONS_PER_YEAR``, ID3) and no
  ``*100`` / ``*0.01`` display factors; no ``nansum`` / ``nanmean`` (L10: explicit finite masks with counts); no
  ``np.trapz`` / ``np.trapezoid`` / ``np.math``;
* never ``statsmodels`` / ``arch`` / ``mpmath`` / ``hypothesis`` / ``plotly`` / ``networkx`` / ``cvxpy`` /
  ``dlab.viz`` / ``dlab.tests``, no module-level ``matplotlib`` / ``pandas`` (pandas conversion only in
  ``dlab/data/io.py``, ID2);
* import graph: no ``dlab.structures`` at any level; ``dlab.econometrics``, ``dlab.models.heston`` and
  ``dlab.vol.implied`` only inside functions (ID1).

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check asserts that every expected module
exists and is no longer a G0 stub (the G0-to-G10 "G10: <modules> not landed yet" skip was deleted by the lead
at gate G10).

Sources: Phase 8 interface contract §0.3 ID1–ID3, §0.5, §1.3, §13.4.
"""
from __future__ import annotations

from dlab.tests.bachelier.test_bachelier_hygiene import ROOT, p8_scan, assert_landed

PACKAGE = ROOT / "attribution"
#: contract §7.1 / §13.1 (B6)
EXPECTED = ("panel.py", "identification.py", "synthetic.py")
RULES = {"banned_anywhere": ("dlab.structures",),
         "banned_module_level": ("dlab.econometrics", "dlab.models.heston", "dlab.vol.implied")}


def _paths():
    return [PACKAGE / m for m in EXPECTED]


def test_identification_files_exist_and_scan_is_not_vacuous():
    assert_landed(_paths())
    files, _ = p8_scan(_paths(), **RULES)
    assert {f"attribution/{m}" for m in EXPECTED} <= set(files), files


def test_identification_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = p8_scan(_paths(), **RULES)
    assert not findings, ("Track A uses the declared clock (no 252 / 365 literal), never imports structures, and "
                          "imports econometrics / models.heston / vol.implied only inside functions:\n"
                          + "\n".join(findings))
