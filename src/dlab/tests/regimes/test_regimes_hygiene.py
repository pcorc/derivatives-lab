"""Hygiene of ``dlab/greeks/regimes.py`` and the Phase 8 shadow-surface functions (Phase 8 contract §1.3, GR1,
GR2; gate G0).

Scope: ``greeks/regimes.py`` (builder B7, new) and, via AST, the source of the two new functions
``option_shadow_surface`` / ``book_shadow_surface`` appended to ``greeks/surfaces.py`` (the rest of that Phase 6
module is covered by ``tests/greeks/test_surfaces_hygiene.py``). The shared Phase 8 helpers of
``tests/bachelier/test_bachelier_hygiene.py`` (self-checked there), on code tokens only:

* no NUMBER token equal to 365, 360, 252 or 1e4 and no ``*100`` / ``*0.01`` display factors: the vol-point
  conversion goes only through ``dlab.greeks.units`` (GR1; no 0.01 / 252 literal); no ``nansum`` / ``nanmean``; no
  ``np.trapz`` / ``np.trapezoid`` / ``np.math``;
* ``regimes.py``: never ``statsmodels`` / ``arch`` / ``mpmath`` / ``hypothesis`` / ``plotly`` / ``networkx`` /
  ``cvxpy`` / ``dlab.viz`` / ``dlab.tests``, no module-level ``matplotlib`` / ``pandas``, and no module-level import
  of ``dlab.exposure``, ``dlab.structures`` or ``dlab.econometrics`` (the Phase 6 greeks rule);
* the shadow functions never import ``dlab.vol`` (a ``SkewBeta`` is duck-typed, ID5 / GR2) and never pass the
  rescaling through a literal.

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check asserts that every expected module
exists and is no longer a G0 stub (the G0-to-G10 "G10: <modules> not landed yet" skip was deleted by the lead
at gate G10).

Sources: Phase 8 interface contract §0.3 GR1, GR2, ID5, §0.5, §1.3, §13.4; Phase 6 contract §0.2 (greeks import
rule).
"""
from __future__ import annotations

from dlab.tests.bachelier.test_bachelier_hygiene import (
    COMMON_BANNED_ANYWHERE,
    ROOT,
    function_sources,
    import_findings,
    numpy_findings,
    p8_scan,
    assert_landed,
    unit_findings,
)

REGIMES = ROOT / "greeks" / "regimes.py"
SURFACES = ROOT / "greeks" / "surfaces.py"
SHADOW_FUNCTIONS = ("option_shadow_surface", "book_shadow_surface")
RULES = {"banned_module_level": ("dlab.exposure", "dlab.structures", "dlab.econometrics")}


def test_regimes_files_exist_and_scan_is_not_vacuous():
    files, _ = p8_scan([REGIMES], **RULES)
    assert_landed([REGIMES])
    assert files == ["greeks/regimes.py"], files
    srcs = function_sources(SURFACES, SHADOW_FUNCTIONS)
    assert set(srcs) == set(SHADOW_FUNCTIONS), sorted(set(SHADOW_FUNCTIONS) - set(srcs))


def test_regimes_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = p8_scan([REGIMES], **RULES)
    assert not findings, ("vol points only through dlab.greeks.units; regimes imports no exposure / structures / "
                          "econometrics at module level:\n" + "\n".join(findings))


def test_shadow_surface_functions_have_no_unit_literals_or_vol_imports():
    findings = []
    for name, src in function_sources(SURFACES, SHADOW_FUNCTIONS).items():
        found = unit_findings(src) + numpy_findings(src)
        found += import_findings(src, "dlab.greeks.surfaces",
                                 banned_anywhere=("dlab.vol",) + COMMON_BANNED_ANYWHERE)
        findings += [f"greeks/surfaces.py:{name} {f}" for f in found]
    assert not findings, findings
