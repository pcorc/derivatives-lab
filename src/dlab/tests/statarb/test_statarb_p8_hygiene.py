"""Hygiene of the Phase 8 statarb modules (Phase 8 contract §1.3, SA5, SA7; gate G0).

Scope: ``statarb/factors.py``, ``statarb/cointegration.py`` (builder B5, new) and ``statarb/hedge_ratios.py``
(builder B5, the SA1 re-routing). The shared Phase 8 helpers of ``tests/bachelier/test_bachelier_hygiene.py``
(self-checked there), on code tokens only:

* no NUMBER token equal to 365, 360, 252 or 1e4 (κ is annualized through ``dt`` with the default
  ``1/SESSIONS_PER_YEAR``; SA5) and no ``*100`` / ``*0.01`` display factors; no ``nansum`` / ``nanmean``; no
  ``np.trapz`` / ``np.trapezoid`` / ``np.math``;
* never ``statsmodels`` / ``arch`` / ``mpmath`` / ``hypothesis`` / ``plotly`` / ``networkx`` / ``cvxpy``, no
  module-level ``matplotlib`` / ``pandas``;
* import graph: statarb never imports ``dlab.volforecast``, ``dlab.distributions`` or ``dlab.roughvol`` (any
  level; the Phase 6 pin), nor ``dlab.viz`` / ``dlab.tests``; ``factors.py`` / ``cointegration.py`` may import
  ``dlab.econometrics`` at module level (SA7); ``hedge_ratios.py`` keeps its lazy style (``dlab.econometrics``
  only inside functions).

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check asserts that every expected module
exists and is no longer a G0 stub (the G0-to-G10 "G10: <modules> not landed yet" skip was deleted by the lead
at gate G10).

Sources: Phase 8 interface contract §0.3 SA1, SA5, SA7, §0.5, §1.3, §13.4; Phase 6 contract §1.3 (the statarb
import pin).
"""
from __future__ import annotations

from dlab.tests.bachelier.test_bachelier_hygiene import ROOT, p8_scan, assert_landed

PACKAGE = ROOT / "statarb"
#: contract §6.1 / §13.1 (B5)
NEW = ("factors.py", "cointegration.py")
SCANNED = NEW + ("hedge_ratios.py",)
RULES = {"banned_anywhere": ("dlab.volforecast", "dlab.distributions", "dlab.roughvol")}
PER_FILE = {"hedge_ratios.py": {"banned_anywhere": RULES["banned_anywhere"],
                                "banned_module_level": ("dlab.econometrics",)}}


def _paths():
    return [PACKAGE / m for m in SCANNED]


def test_statarb_p8_files_exist_and_scan_is_not_vacuous():
    files, _ = p8_scan(_paths(), per_file=PER_FILE, **RULES)
    assert "statarb/hedge_ratios.py" in files, files
    assert_landed([PACKAGE / m for m in NEW])
    assert {f"statarb/{m}" for m in SCANNED} <= set(files), files


def test_statarb_p8_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = p8_scan(_paths(), per_file=PER_FILE, **RULES)
    assert not findings, ("statarb annualizes only through dt / SESSIONS_PER_YEAR, never imports volforecast / "
                          "distributions / roughvol / viz, and hedge_ratios imports econometrics lazily:\n"
                          + "\n".join(findings))
