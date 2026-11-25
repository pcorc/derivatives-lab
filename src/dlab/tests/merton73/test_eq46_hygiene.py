"""Eq. 46 implementation hygiene for ``dlab.models.perpetuals`` (Phase 5 contract §1.3, decision M5).

Merton (1973) Eq. 46 (perpetual call with a constant dollar dividend) is evaluated only as
``S·Q(γ+1, x) − (d/r)·Q(γ, x)`` with ``scipy.special.gammaincc``. The confluent-hypergeometric
(Kummer) form via ``hyp1f1`` and ``scipy.special.hyperu`` is banned in library code: ERRATA ME-01 and
ME-12 (cancellation; hyperu spot errors near 1e-10). This scan checks the **code tokens** of
``dlab/models/perpetuals.py`` (comments and strings removed with
``tests/infra/test_repo_hygiene._code_only``, so the docstring may explain why the Kummer form is
banned): no NAME or attribute token ``hyp1f1`` or ``hyperu``, and no NAME token containing
``kummer`` (case-insensitive).

The scanner is first exercised on synthetic sources. The module scan fails (never skips) when
``perpetuals.py`` is missing, so a rename cannot turn the check into a skip (review R5-07).

Sources: Phase 5 interface contract §0.3 M5, §1.3, §6.2; ERRATA ME-01, ME-12; SPEC_MERTON_1973 Eq. 46.
"""
from __future__ import annotations

import keyword
import textwrap

from dlab.tests.infra.test_repo_hygiene import ROOT, _code_only

PERPETUALS = ROOT / "models" / "perpetuals.py"
BANNED_TOKENS = frozenset({"hyp1f1", "hyperu"})


def eq46_findings(source: str) -> list[str]:
    """Banned code tokens in ``source``: exact ``hyp1f1`` / ``hyperu`` and any identifier that
    contains ``kummer`` (case-insensitive)."""
    out = []
    for tok in _code_only(source).split():
        if tok in BANNED_TOKENS:
            out.append(tok)
        elif tok.isidentifier() and not keyword.iskeyword(tok) and "kummer" in tok.lower():
            out.append(tok)
    return out


def test_scanner_flags_synthetic_offenders():
    src = textwrap.dedent('''
        from scipy.special import hyp1f1 as M
        import scipy.special as sp
        def _Kummer_U(a, b, x):
            return sp.hyperu(a, b, x) + M(a, b, x)
    ''')
    assert sorted(eq46_findings(src)) == sorted(["hyp1f1", "_Kummer_U", "hyperu"])


def test_scanner_ignores_prose_and_the_gammaincc_form():
    src = textwrap.dedent('''
        """Eq. 46 via gammaincc; the Kummer / hyp1f1 / hyperu form is banned (ERRATA ME-01)."""
        from scipy.special import gammaincc
        # never hyperu here: spot errors 1e-10 (kummer form)
        def call_const_div(S, d, r, gamma, x):
            msg = "not hyp1f1"
            return S * gammaincc(gamma + 1.0, x) - (d / r) * gammaincc(gamma, x)
    ''')
    assert eq46_findings(src) == []


def test_perpetuals_code_has_no_kummer_form():
    assert PERPETUALS.is_file(), (f"{PERPETUALS} is missing: the Eq. 46 hygiene scan has no target "
                                  f"(renamed or moved? update PERPETUALS)")
    found = eq46_findings(PERPETUALS.read_text(encoding="utf-8"))
    assert not found, (f"Eq. 46 must use scipy.special.gammaincc only (ERRATA ME-01, ME-12); "
                       f"banned code tokens in models/perpetuals.py: {found}")
