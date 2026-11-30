"""Hygiene of the Track D relationship-graph modules (Phase 8 contract §1.3, DG1, DG2; gate G0).

Scope: ``distributions/catalog.py``, ``distributions/relationships.py``, ``distributions/sampling.py`` (builder B8;
G0 stubs until then). The shared Phase 8 helpers of ``tests/bachelier/test_bachelier_hygiene.py`` (self-checked
there), on code tokens only:

* no NUMBER token equal to 365, 360, 252 or 1e4 — in particular no literal 10000: the limit ladders are built as
  ``10**j`` (DG2) — and no ``*100`` / ``*0.01`` display factors; no ``nansum`` / ``nanmean``; no ``np.trapz`` /
  ``np.trapezoid`` / ``np.math``;
* never ``statsmodels`` / ``arch`` / ``mpmath`` / ``hypothesis`` / ``plotly`` / ``networkx`` (the graph uses a
  hand-specified layout, DG5) / ``cvxpy`` / ``dlab.viz`` / ``dlab.tests``; no module-level ``matplotlib`` /
  ``pandas``;
* import graph (any level): never ``dlab.volforecast``, ``dlab.econometrics`` or ``dlab.roughvol`` (the Phase 6
  distributions rule);
* ``sampling.py`` draws only through numpy ``Generator`` methods: no ``rvs`` identifier (scipy's samplers differ
  between scipy 1.11 and 1.18; DG2).

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check asserts that every expected module
exists and is no longer a G0 stub (the G0-to-G10 "G10: <modules> not landed yet" skip was deleted by the lead
at gate G10).

Sources: Phase 8 interface contract §0.3 DG1, DG2, DG5, §0.5, §1.3, §13.4; ERRATA GV-32.
"""
from __future__ import annotations

from dlab.tests.bachelier.test_bachelier_hygiene import ROOT, name_findings, p8_scan, assert_landed

PACKAGE = ROOT / "distributions"
#: contract §9.1 / §13.1 (B8)
EXPECTED = ("catalog.py", "relationships.py", "sampling.py")
RULES = {"banned_anywhere": ("dlab.volforecast", "dlab.econometrics", "dlab.roughvol")}


def _paths():
    return [PACKAGE / m for m in EXPECTED]


def test_dgraph_files_exist_and_scan_is_not_vacuous():
    files, _ = p8_scan(_paths(), **RULES)
    assert {f"distributions/{m}" for m in EXPECTED} <= set(files), files   # G0 stubs exist from G0
    assert_landed(_paths())


def test_dgraph_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = p8_scan(_paths(), **RULES)
    sampling = PACKAGE / "sampling.py"
    findings += [f"distributions/sampling.py {f}"
                 for f in name_findings(sampling.read_text(encoding="utf-8"), {"rvs"})]
    assert not findings, ("the graph modules use 10**j ladders (no 10000 literal), numpy Generator draws only, "
                          "and never import volforecast / econometrics / roughvol / networkx:\n"
                          + "\n".join(findings))
