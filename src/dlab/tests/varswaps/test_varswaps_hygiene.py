"""Unit-factor hygiene for ``dlab.varswaps`` (Phase 5 contract §1.3, decision V8, §0.5 "Display scaling").

Variance-swap contract quantities live in vol pts / var pts inside ``dlab.varswaps``; the ×1e4 and ×100
factors and the session count exist only in ``varswaps/conventions.py``, and display scaling happens
only in ``dlab.greeks.units``. A tokenize scan of every ``dlab/varswaps`` source except
``conventions.py`` enforces it on the **code tokens** (comments and strings, docstrings included, are
dropped, so prose may explain the units):

* no NUMBER token whose value equals 1e4 (= 10000), 1e-4, 100, 0.01, 252 or 365 — signature defaults
  included (a default comes from a ``varswaps.conventions`` name instead);
* no ``/365``, ``/252``, ``*100``, ``/100``, ``*0.01`` (also as ``/=``, ``*=``, ``//``);
* no identifier ``gamma_usd``, ``nansum`` or ``nanmean`` (L10: missing values propagate);
* no module-level ``matplotlib`` / ``pandas`` import (D2).

The scanner is exercised on synthetic sources first (it flags what it must and passes clean code), so
a clean scan of the package means something. ``tests/structural/test_structural_hygiene.py`` reuses
it over ``dlab/structural``.

Sources: Phase 5 interface contract §0.3 V8, §0.5, §1.3, §12.4; AGENTS.md hard rules (display scaling
only in ``dlab.greeks.units``); docs/conventions.md §2.
"""
from __future__ import annotations

import ast
import io
import math
import pathlib
import textwrap
import tokenize

import dlab

ROOT = pathlib.Path(dlab.__file__).parent
PACKAGE = ROOT / "varswaps"
EXEMPT = frozenset({"conventions.py"})

#: NUMBER values banned outside varswaps/conventions.py (10000 is 1e4)
BANNED_VALUES = (1e4, 1e-4, 100.0, 0.01, 252.0, 365.0)
#: operator + literal patterns (also caught by the value ban; listed for explicit messages)
BANNED_OPS = {"/": (365.0, 252.0, 100.0), "//": (365.0, 252.0, 100.0), "/=": (365.0, 252.0, 100.0),
              "*": (100.0, 0.01), "*=": (100.0, 0.01)}
BANNED_NAMES = frozenset({"gamma_usd", "nansum", "nanmean"})
OPTIONAL_MODULES = frozenset({"matplotlib", "pandas"})
_SKIP_TOKENS = frozenset({tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE,
                          tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER})
_SKIP_TOKENS |= frozenset(getattr(tokenize, n) for n in ("FSTRING_START", "FSTRING_MIDDLE",
                                                         "FSTRING_END") if hasattr(tokenize, n))


def _number_value(text: str) -> float | None:
    """Value of a NUMBER token (int in any base, float, underscores); None for imaginary."""
    s = text.replace("_", "")
    if s[-1] in "jJ":
        return None
    try:
        return float(int(s, 0))
    except ValueError:
        return float(s)


def _is_banned(value: float | None, banned) -> bool:
    return value is not None and any(math.isclose(value, b, rel_tol=1e-12) for b in banned)


def _code_tokens(source: str):
    """(line, type, string) of the code tokens: comments, strings and layout tokens dropped."""
    return [(t.start[0], t.type, t.string)
            for t in tokenize.generate_tokens(io.StringIO(source).readline)
            if t.type not in _SKIP_TOKENS]


def _module_level_imports(tree: ast.Module) -> list[tuple[int, str]]:
    """(line, top-level module) of every import executed at import time (function bodies excluded;
    if / try / with / class bodies included)."""
    out: list[tuple[int, str]] = []

    def visit(stmts):
        for s in stmts:
            if isinstance(s, ast.Import):
                out.extend((s.lineno, a.name.split(".")[0]) for a in s.names)
            elif isinstance(s, ast.ImportFrom):
                if s.level == 0 and s.module:
                    out.append((s.lineno, s.module.split(".")[0]))
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            else:
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(s, field, []) or [])
                for h in getattr(s, "handlers", []) or []:
                    visit(h.body)
                for c in getattr(s, "cases", []) or []:
                    visit(c.body)

    visit(tree.body)
    return out


def unit_hygiene_findings(source: str) -> list[str]:
    """Every unit-factor, banned-name and module-level optional-import finding in ``source``."""
    out: list[str] = []
    toks = _code_tokens(source)
    for i, (line, typ, text) in enumerate(toks):
        if typ == tokenize.NUMBER and _is_banned(_number_value(text), BANNED_VALUES):
            out.append(f"line {line}: unit literal {text}")
        elif typ == tokenize.OP and text in BANNED_OPS and i + 1 < len(toks):
            nline, ntyp, ntext = toks[i + 1]
            if ntyp == tokenize.NUMBER and _is_banned(_number_value(ntext), BANNED_OPS[text]):
                out.append(f"line {line}: unit scaling {text}{ntext}")
        elif typ == tokenize.NAME and text in BANNED_NAMES:
            out.append(f"line {line}: banned identifier {text}")
    for line, mod in _module_level_imports(ast.parse(source)):
        if mod in OPTIONAL_MODULES:
            out.append(f"line {line}: module-level import of {mod}")
    return out


def scan_package(package: pathlib.Path, exempt=frozenset()) -> tuple[list[str], list[str]]:
    """(files scanned, findings) over every ``*.py`` under ``package`` except top-level ``exempt``."""
    files, findings = [], []
    for p in sorted(package.rglob("*.py")):
        rel = p.relative_to(package).as_posix()
        if rel in exempt:
            continue
        files.append(rel)
        findings.extend(f"{package.name}/{rel} {f}"
                        for f in unit_hygiene_findings(p.read_text(encoding="utf-8")))
    return files, findings


# --------------------------------------------------------------------------- scanner self-checks

_DIRTY = textwrap.dedent('''
    """Docstring may say 1e4, /365, 100 and gamma_usd freely."""
    import numpy as np
    import pandas as pd                      # module level: flagged
    try:
        import matplotlib.pyplot as plt      # module level inside try: flagged
    except ImportError:
        plt = None

    def f(x, n=252, scale=1e4, pct=0.01):    # three defaults flagged
        import pandas                        # inside a function: allowed
        y = x / 365.0                        # flagged (value and op)
        z = x * 100                          # flagged
        w = x * 10_000 + 1E-4                # 10_000 == 1e4 and 1E-4: flagged
        v = np.nansum(x) + np.nanmean(x)     # flagged names
        gamma_usd = 1.0                      # flagged name
        h = 0x64                             # hex 100: flagged
        return y + z + w + v + h + gamma_usd
''')
_CLEAN = textwrap.dedent('''
    """Units: vol pts = 100 x decimal vol; var pts = 1e4 x decimal variance; A = 252, /365."""
    import numpy as np
    from . import conventions as cv          # relative import: fine
    # a comment may say x / 365 or * 100
    def g(x, n=None, scale=cv.VAR_PTS_PER_DECIMAL):
        msg = f"rate {x:.2f} per 100"        # f-string text is not code
        return np.sum(x) * scale / 1000.0 + 2.5 + 1e-12 + 365.25 + 101 + 1e-3
''')


def test_scanner_flags_synthetic_offenders():
    found = unit_hygiene_findings(_DIRTY)
    text = "\n".join(found)
    for needle in ("module-level import of pandas", "module-level import of matplotlib",
                   "unit literal 252", "unit literal 1e4", "unit literal 0.01",
                   "unit scaling /365.0", "unit scaling *100", "unit literal 10_000",
                   "unit literal 1E-4", "banned identifier nansum", "banned identifier nanmean",
                   "banned identifier gamma_usd", "unit literal 0x64"):
        assert needle in text, (needle, found)
    # the function-local pandas import and the docstring are not findings
    assert sum("import of pandas" in f for f in found) == 1, found


def test_scanner_passes_clean_source():
    assert unit_hygiene_findings(_CLEAN) == []


def test_scan_package_reports_files_and_respects_exemption(tmp_path):
    pkg = tmp_path / "varswaps"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("__all__ = []\n", encoding="utf-8")
    (pkg / "conventions.py").write_text("VAR_PTS = 1e4\nSESSIONS = 252\n", encoding="utf-8")
    (pkg / "mtm.py").write_text("def f(x):\n    return x * 100\n", encoding="utf-8")
    files, findings = scan_package(pkg, EXEMPT)
    assert files == ["__init__.py", "mtm.py"]
    assert len(findings) == 2 and all(f.startswith("varswaps/mtm.py line 2") for f in findings)


# --------------------------------------------------------------------------- the package scan

def test_varswaps_package_exists_and_is_scanned():
    files, _ = scan_package(PACKAGE, EXEMPT)
    assert "__init__.py" in files, files


def test_varswaps_sources_have_no_unit_literals():
    _, findings = scan_package(PACKAGE, EXEMPT)
    assert not findings, ("unit factors belong in dlab/varswaps/conventions.py and display "
                          "scaling in dlab.greeks.units:\n" + "\n".join(findings))
