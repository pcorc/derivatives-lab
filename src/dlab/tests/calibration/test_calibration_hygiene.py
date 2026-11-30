"""Hygiene of ``dlab/calibration`` and the shared Phase 7 hygiene scanner (Phase 7 contract §1.3; gate G0).

The scanner here is reused by the three other Phase 7 hygiene files (``tests/vol/test_vol_p7_hygiene.py``,
``tests/rates/test_rates_hygiene.py``, ``tests/attribution/test_recalibration_hygiene.py``). It builds on the
token helpers of the Phase 6 scanner (``tests/econometrics/test_econometrics_hygiene.py``) and is self-checked
on synthetic sources below, so a clean scan of a package means something.

Rules (contract §1.3, §0.5 "Display scaling only through dlab.greeks.units / varswaps.conventions", §13.4), on
the **code tokens**: comments and strings (docstrings and f-string literal text included) are dropped, so prose
may explain units.

* No NUMBER token equal to 365, 360, 252 or 1e4 (= 10000), signature defaults included (one calendar day is
  ``1.0 / dlab.core.daycount.DAYS_PER_YEAR``; ACT/360 only through ``dlab.core.curves.convert_rate``). This also
  bans ``/365``, ``/360`` and ``/252``.
* No ``*100`` / ``* 100`` (any spelling of 100, on either side of ``*`` or ``*=``) and no ``*0.01`` / ``* 0.01``
  (the decimal spelling; an exponent spelling such as ``1e-2`` is a numerical threshold and stays allowed).
  ``calibration/least_squares.py`` is exempt on the line assigning its one named constant ``VOL_POINTS``.
* No identifier ``gamma_usd``, ``nansum`` or ``nanmean`` (L10: missing values propagate).
* No module-level ``matplotlib`` / ``pandas`` import (D2); never ``statsmodels`` / ``arch`` / ``mpmath`` (any
  level).
* Import graph (module level unless stated): ``calibration/*`` imports no ``dlab.structures``,
  ``dlab.attribution``, ``dlab.exposure``, ``dlab.viz`` **at any level** (FT3); ``calibration/least_squares.py``
  imports at module level only the standard library, numpy, scipy, ``dlab._util``, ``dlab.core``,
  ``dlab.data.schemas``, ``dlab.vol.implied``, ``dlab.vol.surface`` and ``dlab.greeks.bsm`` (CH1).

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check skips with the reason
"G10: <modules> not landed yet" until gate G10, when the lead deletes the skip.

Sources: Phase 7 interface contract §0.1 (D2), §0.2 (L10), §0.3 CH1, FT3, §0.5, §1.3, §13.4; Phase 6 contract
§1.3 (the scanner pattern); AGENTS.md hard rules.
"""
from __future__ import annotations

import ast
import pathlib
import sys
import textwrap
import tokenize

import pytest

from dlab.tests.econometrics.test_econometrics_hygiene import (
    MUL_OPS,
    ROOT,
    _PCT_DECIMAL,
    _code_tokens,
    _exempt_lines,
    _is,
    _number_value,
    module_name,
)

#: NUMBER values banned anywhere in scanned code (signature defaults included); 1e4 is also 10000
BANNED_VALUES = (365.0, 360.0, 252.0, 1e4)
BANNED_NAMES = frozenset({"gamma_usd", "nansum", "nanmean"})
#: never imported by a Phase 7 library module, at any level (D2; mpmath is absent from both venvs)
NEVER_ANYWHERE = frozenset({"statsmodels", "arch", "mpmath"})
#: never imported at module level (D2: lazily through dlab._util.compat.require_extra if ever)
NEVER_MODULE_LEVEL = frozenset({"matplotlib", "pandas"})


# --------------------------------------------------------------------------------------------- #
# the scanner
# --------------------------------------------------------------------------------------------- #
def unit_findings(source: str, *, exempt_names: frozenset[str] = frozenset()) -> list[str]:
    """Unit-literal, display-factor and banned-identifier findings of one module's code tokens."""
    exempt = _exempt_lines(ast.parse(source), exempt_names) if exempt_names else set()
    toks = _code_tokens(source)
    out: list[str] = []
    for i, (line, typ, text) in enumerate(toks):
        if line in exempt:
            continue
        if typ == tokenize.NUMBER:
            value = _number_value(text)
            if any(_is(value, b) for b in BANNED_VALUES):
                out.append(f"line {line}: unit literal {text}")
                continue
            prev = toks[i - 1][2] if i > 0 and toks[i - 1][1] == tokenize.OP else None
            nxt = toks[i + 1][2] if i + 1 < len(toks) and toks[i + 1][1] == tokenize.OP else None
            beside_mul = prev in MUL_OPS or nxt == "*"
            if beside_mul and _is(value, 100.0):
                out.append(f"line {line}: display factor *{text}")
            elif beside_mul and _PCT_DECIMAL.match(text.replace("_", "")):
                out.append(f"line {line}: display factor *{text}")
        elif typ == tokenize.NAME and text in BANNED_NAMES:
            out.append(f"line {line}: banned identifier {text}")
    return out


def scoped_imports(tree: ast.Module, module: str) -> list[tuple[int, str, tuple[str, ...]]]:
    """(line, dotted target, enclosing function names) of every import in ``tree``.

    ``module`` is the dotted name of the scanned file; relative imports resolve against its package.
    ``from X import a`` yields ``X.a``. An empty function tuple means module level (executed at import time:
    ``if`` / ``try`` / ``with`` / class bodies included)."""
    pkg = module.split(".")[:-1]
    out: list[tuple[int, str, tuple[str, ...]]] = []

    def visit(stmts, funcs: tuple[str, ...]) -> None:
        for s in stmts:
            if isinstance(s, ast.Import):
                out.extend((s.lineno, a.name, funcs) for a in s.names)
            elif isinstance(s, ast.ImportFrom):
                if s.level:
                    base = pkg[: len(pkg) - (s.level - 1)] + ([s.module] if s.module else [])
                    base_name = ".".join(base)
                else:
                    base_name = s.module or ""
                out.extend((s.lineno, f"{base_name}.{a.name}", funcs) for a in s.names)
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(s.body, funcs + (s.name,))
            else:
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(s, field, []) or [], funcs)
                for h in getattr(s, "handlers", []) or []:
                    visit(h.body, funcs)
                for c in getattr(s, "cases", []) or []:
                    visit(c.body, funcs)

    visit(tree.body, ())
    return out


def _starts(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(prefix + ".")


def import_findings(source: str, module: str, *, banned_anywhere=(), banned_module_level=(),
                    allowed_module_level=None, only_inside=None) -> list[str]:
    """Import-graph findings. ``banned_anywhere`` / ``banned_module_level`` are dotted prefixes;
    ``allowed_module_level`` (optional) is the complete allow-list of dotted prefixes for module-level imports
    (the standard library and ``__future__`` are always allowed); ``only_inside`` maps a dotted prefix to the
    function names inside which it may be imported (never at module level)."""
    only_inside = only_inside or {}
    out: list[str] = []
    for line, target, funcs in scoped_imports(ast.parse(source), module):
        top = not funcs
        root = target.split(".")[0]
        if root in NEVER_ANYWHERE:
            out.append(f"line {line}: imports {target} (owner decision D2)")
            continue
        if top and root in NEVER_MODULE_LEVEL:
            out.append(f"line {line}: imports {target} at module level (owner decision D2)")
            continue
        if any(_starts(target, b) for b in banned_anywhere):
            out.append(f"line {line}: imports {target}")
            continue
        if top and any(_starts(target, b) for b in banned_module_level):
            out.append(f"line {line}: imports {target} at module level")
            continue
        gated = [names for prefix, names in only_inside.items() if _starts(target, prefix)]
        if gated and (top or not set(funcs) & set(gated[0])):
            where = "module level" if top else "function " + ".".join(funcs)
            out.append(f"line {line}: imports {target} in {where} (only inside {', '.join(gated[0])})")
            continue
        if top and allowed_module_level is not None:
            stdlib = root in sys.stdlib_module_names or root == "__future__"
            if not stdlib and not any(_starts(target, a) for a in allowed_module_level):
                out.append(f"line {line}: module-level import of {target} outside the allow-list")
    return out


def scan(paths, *, exempt=None, per_file=None, **import_rules) -> tuple[list[str], list[str]]:
    """(files scanned, findings) over ``paths`` (existing files only). ``exempt`` maps a file name to the
    module-level constant names whose assignment lines are exempt from the unit rules; ``per_file`` maps a file
    name to extra import rules merged over ``import_rules`` for that file."""
    exempt = exempt or {}
    per_file = per_file or {}
    files, findings = [], []
    for p in sorted(paths):
        if not p.is_file():
            continue
        rel = p.resolve().relative_to(ROOT).as_posix()
        files.append(rel)
        src = p.read_text(encoding="utf-8")
        found = unit_findings(src, exempt_names=exempt.get(p.name, frozenset()))
        found += import_findings(src, module_name(p), **{**import_rules, **per_file.get(p.name, {})})
        findings.extend(f"{rel} {f}" for f in found)
    return files, findings


def package_files(package: str) -> list[pathlib.Path]:
    return sorted(p for p in (ROOT / package).rglob("*.py") if "__pycache__" not in p.parts)


def missing(paths) -> list[str]:
    """Expected Phase 7 modules that have not landed yet (relative to ``dlab/``)."""
    return [p.resolve().relative_to(ROOT).as_posix() for p in paths if not p.is_file()]


def skip_until_landed(paths) -> None:
    """The §1.3 vacuity skip: deleted by the lead at gate G10."""
    absent = missing(paths)
    if absent:
        pytest.skip(f"G10: {', '.join(absent)} not landed yet")


# --------------------------------------------------------------------------------------------- #
# scanner self-checks (synthetic sources)
# --------------------------------------------------------------------------------------------- #
_DIRTY = textwrap.dedent('''
    """Docstrings may say 365, 360, 252, 1e4, * 100, * 0.01, nansum and gamma_usd freely."""
    import numpy as np
    import pandas as pd                          # flagged (module level)
    from dlab.structures import marks            # flagged (any level)

    def f(x, n=252, days=365.0, basis=360):      # three defaults flagged
        import mpmath                            # flagged anywhere
        from dlab.attribution import events      # flagged anywhere
        y = x / 365 + x / 360.0                  # two flagged
        z = x * 100 + 100 * x + x * 100.0 + x * 0x64   # four x100 factors flagged
        w = x * 0.01 + x * 1e4 + x * 10_000      # three flagged (0.01, 1e4, 10000)
        v = np.nansum(x) + np.nanmean(x)         # flagged names
        gamma_usd = 1.0                          # flagged name
        return y + z + w + v + gamma_usd
''')
_CLEAN = textwrap.dedent('''
    """Units: one day = 1/365 year, ACT/360 via convert_rate, vol points = 100 x decimal, 1e4 var pts."""
    import math
    import numpy as np
    from scipy import optimize
    from dlab.core.daycount import DAYS_PER_YEAR
    from dlab.vol.surface import snapshot_content_id
    # a comment may say x / 365 or * 100 or 10000
    VOL_POINTS = 100.0
    def g(x, n):
        import matplotlib                        # inside a function: allowed (lazy)
        tol = 1e-2 * x                           # threshold spelling: allowed
        msg = f"per 365 days, * 100: {x / DAYS_PER_YEAR}"   # f-string text is not code
        return x * VOL_POINTS + tol + x ** 100 + 2.52 + 1365 + 3600 + 1e-4 + n / 100.0
''')
_RULES = {"banned_anywhere": ("dlab.structures", "dlab.attribution", "dlab.exposure", "dlab.viz")}


def test_scanner_flags_synthetic_offenders():
    found = unit_findings(_DIRTY) + import_findings(_DIRTY, "dlab.calibration.example", **_RULES)
    text = "\n".join(found)
    for needle in ("unit literal 252", "unit literal 365.0", "unit literal 360", "unit literal 365",
                   "unit literal 360.0", "unit literal 1e4", "unit literal 10_000",
                   "display factor *100", "display factor *100.0", "display factor *0x64",
                   "display factor *0.01", "banned identifier nansum", "banned identifier nanmean",
                   "banned identifier gamma_usd", "imports pandas at module level", "imports mpmath",
                   "imports dlab.structures.marks", "imports dlab.attribution.events"):
        assert needle in text, (needle, found)
    # x * 100, 100 * x, x * 100.0 and x * 0x64 on one line: four x100 factors
    assert sum(f.startswith("line 11: display factor") for f in found) == 4, found


def test_scanner_passes_clean_source():
    assert unit_findings(_CLEAN) == [], unit_findings(_CLEAN)
    assert import_findings(_CLEAN, "dlab.calibration.least_squares", **_RULES,
                           allowed_module_level=ALLOWED_LEAST_SQUARES) == []


def test_allow_list_only_inside_and_exempt_constants():
    src = ("from . import surface\nimport hashlib\nfrom dlab.measures import mfiv\nfrom dlab.diagnostics import x\n"
           "def fit_smile():\n    from dlab.calibration import least_squares\n"
           "def other():\n    from dlab.calibration.sabr import fit\n"
           "from dlab.calibration import heston\n")
    found = import_findings(src, "dlab.vol.sabr", allowed_module_level=("numpy", "dlab.vol"),
                            only_inside={"dlab.calibration": ("fit_smile",)})
    assert [f.split(":")[0] for f in found] == ["line 3", "line 4", "line 8", "line 9"], found
    rel = [t for _, t, _ in scoped_imports(ast.parse("from ..core import curves\nfrom . import surface\n"),
                                           "dlab.vol.sabr")]
    assert rel == ["dlab.core.curves", "dlab.vol.surface"]
    init = [t for _, t, _ in scoped_imports(ast.parse("from . import least_squares\n"),
                                            "dlab.calibration.__init__")]
    assert init == ["dlab.calibration.least_squares"]
    base = "VOL_POINTS = 100.0\nX = 2 * 100\nY = VOL_POINTS * 0.01\n"
    assert unit_findings(base, exempt_names=frozenset({"VOL_POINTS"})) == [
        "line 2: display factor *100", "line 3: display factor *0.01"]


# --------------------------------------------------------------------------------------------- #
# dlab/calibration
# --------------------------------------------------------------------------------------------- #
PACKAGE = ROOT / "calibration"
#: contract CH1 / FT / SB1 / §13.1 (B2, B4, B5)
EXPECTED = ("__init__.py", "least_squares.py", "synthetic.py", "heston.py", "merton.py", "sabr.py")
#: contract CH1: the module-level allow-list of the harness
ALLOWED_LEAST_SQUARES = ("numpy", "scipy", "dlab._util", "dlab.core", "dlab.data.schemas", "dlab.vol.implied",
                         "dlab.vol.surface", "dlab.greeks.bsm")
RULES = {"banned_anywhere": ("dlab.structures", "dlab.attribution", "dlab.exposure", "dlab.viz")}
PER_FILE = {"least_squares.py": {"allowed_module_level": ALLOWED_LEAST_SQUARES}}
EXEMPT = {"least_squares.py": frozenset({"VOL_POINTS"})}


def test_calibration_files_exist_and_scan_is_not_vacuous():
    files, _ = scan(package_files("calibration"), exempt=EXEMPT, per_file=PER_FILE, **RULES)
    assert "calibration/__init__.py" in files, files
    skip_until_landed([PACKAGE / m for m in EXPECTED])
    assert {f"calibration/{m}" for m in EXPECTED} <= set(files), files


def test_calibration_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = scan(package_files("calibration"), exempt=EXEMPT, per_file=PER_FILE, **RULES)
    assert not findings, ("display scaling belongs in dlab.greeks.units (VOL_POINTS is the one exception); "
                          "calibration never imports structures / attribution / exposure / viz:\n"
                          + "\n".join(findings))
