"""Unit-factor hygiene for ``dlab.structural`` (Phase 5 contract §1.3, §0.5 "Display scaling").

The same tokenize scan as ``tests/varswaps/test_varswaps_hygiene.py`` (whose scanner is reused and
self-checked there) over every ``dlab/structural`` source, with no exemption: no NUMBER token equal
to 1e4, 1e-4, 100, 0.01, 252 or 365 (signature defaults included), no ``/365``, ``/252``, ``*100``,
``/100``, ``*0.01``, no identifier ``gamma_usd`` / ``nansum`` / ``nanmean``, and no module-level
``matplotlib`` / ``pandas`` import. Structural quantities (V, F, E, D, discount) are currency, rates
and spreads decimal per year; display scaling happens only in ``dlab.greeks.units``.

Sources: Phase 5 interface contract §0.5, §1.3, §9; AGENTS.md hard rules; docs/conventions.md §2.
"""
from __future__ import annotations

from dlab.tests.varswaps.test_varswaps_hygiene import ROOT, scan_package

PACKAGE = ROOT / "structural"


def test_structural_package_exists_and_is_scanned():
    files, _ = scan_package(PACKAGE)
    assert "__init__.py" in files, files


def test_structural_sources_have_no_unit_literals():
    _, findings = scan_package(PACKAGE)
    assert not findings, ("display scaling belongs in dlab.greeks.units; no unit factors in "
                          "dlab/structural:\n" + "\n".join(findings))
