"""Hygiene of ``dlab/econometrics`` and the shared Phase 6 hygiene scanner (Phase 6 contract §1.3; gate G0).

The scanner here is reused by the four other Phase 6 hygiene files
(``tests/{distributions,volforecast,roughvol}/test_*_hygiene.py`` and ``tests/greeks/test_surfaces_hygiene.py``),
as ``tests/structural/test_structural_hygiene.py`` reuses the Phase 5 varswaps scanner. It is self-checked on
synthetic sources below, so a clean scan of a package means something.

Rules (contract §1.3, §0.5 "Display scaling only through dlab.greeks.units", §13.4), on the **code tokens**:
comments and strings (docstrings and f-string literal text included) are dropped, the rule of
``tests/infra/test_repo_hygiene._code_only`` plus ``FSTRING_MIDDLE`` (Python ≥ 3.12 tokenizes f-strings), so
prose may explain units.

* No NUMBER token equal to 365 or 252, signature defaults included (A comes from
  ``dlab.core.daycount.SESSIONS_PER_YEAR``, one calendar day is ``1.0 / DAYS_PER_YEAR``). This also bans
  ``/365`` and ``/252``.
* No ``*100`` / ``* 100`` (any spelling of 100, on either side of ``*`` or ``*=``) and no ``*0.01`` /
  ``* 0.01`` (the decimal spelling; an exponent spelling such as ``1e-2`` is a numerical threshold and stays
  allowed, as does a lag rule ``n / 100.0``). ``volforecast/base.py`` is exempt on the lines assigning its
  three named constants (``ANNUALIZATION_DEFAULT``, ``PCT_SCALE``, ``VOL_POINTS``); ``econometrics/garch_spec.py``
  reaches the ×100 scale only through ``volforecast.base.PCT_SCALE``.
* No identifier ``gamma_usd``, ``nansum`` or ``nanmean`` (L10: missing values propagate).
* No import of ``matplotlib`` or ``pandas`` (owner decision D2: these library packages have no viz or data-io
  role), and never ``statsmodels`` / ``arch`` (test oracles only), at any level.
* Import graph: ``econometrics/*`` never imports ``dlab.volforecast``, ``dlab.distributions`` or
  ``dlab.roughvol`` at module level (``garch_spec`` imports ``dlab.volforecast`` inside its function only).

Vacuity (contract §1.3): the scanned modules land with their builders, so the "files exist and the scan is not
vacuous" check skips with the reason "G10: <modules> not landed yet" until gate G10, where the lead deletes the
skip.

Sources: Phase 6 interface contract §0.1 (D2), §0.2 (L10), §0.3 EC1, EC11, §0.5, §1.3, §11, §13.4; Phase 5
contract §1.3 (the varswaps scanner pattern); AGENTS.md hard rules.
"""
from __future__ import annotations

import ast
import io
import math
import pathlib
import re
import sys
import textwrap
import tokenize

import pytest

import dlab

ROOT = pathlib.Path(dlab.__file__).resolve().parent

#: NUMBER values banned anywhere in scanned code (signature defaults included)
BANNED_VALUES = (365.0, 252.0)
#: the ×100 / ×0.01 display factors, banned next to a multiplication
MUL_OPS = frozenset({"*", "*="})
BANNED_NAMES = frozenset({"gamma_usd", "nansum", "nanmean"})
#: never imported by a Phase 6 library module, at any level (D2; statsmodels / arch are test oracles only)
NEVER_IMPORT = frozenset({"matplotlib", "pandas", "statsmodels", "arch"})
#: volforecast/base.py: the only home of the unit constants (contract VF2)
BASE_CONSTANTS = frozenset({"ANNUALIZATION_DEFAULT", "PCT_SCALE", "VOL_POINTS"})

_SKIP_TOKENS = frozenset({tokenize.COMMENT, tokenize.STRING, tokenize.NL, tokenize.NEWLINE,
                          tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER})
_SKIP_TOKENS |= frozenset(getattr(tokenize, n) for n in ("FSTRING_START", "FSTRING_MIDDLE",
                                                         "FSTRING_END") if hasattr(tokenize, n))
#: decimal spelling of 0.01 ("0.01", ".01", "0.010"); exponent spellings (1e-2) are thresholds
_PCT_DECIMAL = re.compile(r"^0*\.0*1(?:0*)$")


# --------------------------------------------------------------------------------------------- #
# the scanner
# --------------------------------------------------------------------------------------------- #
def _number_value(text: str) -> float | None:
    """Value of a NUMBER token (int in any base, float, underscores); None for imaginary."""
    s = text.replace("_", "")
    if s[-1] in "jJ":
        return None
    try:
        return float(int(s, 0))
    except ValueError:
        return float(s)


def _is(value: float | None, target: float) -> bool:
    return value is not None and math.isclose(value, target, rel_tol=1e-12)


def _code_tokens(source: str) -> list[tuple[int, int, str]]:
    """(line, type, string) of the code tokens: comments, strings, f-string text and layout dropped."""
    return [(t.start[0], t.type, t.string)
            for t in tokenize.generate_tokens(io.StringIO(source).readline)
            if t.type not in _SKIP_TOKENS]


def _exempt_lines(tree: ast.Module, names: frozenset[str]) -> set[int]:
    """Lines of the module-level assignments to ``names`` (the volforecast/base.py constants)."""
    out: set[int] = set()
    for node in tree.body:
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        if any(isinstance(t, ast.Name) and t.id in names for t in targets):
            out.update(range(node.lineno, (node.end_lineno or node.lineno) + 1))
    return out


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


def imports(tree: ast.Module, module: str) -> list[tuple[int, str, bool]]:
    """(line, dotted target, at_module_level) of every import in ``tree``.

    ``module`` is the dotted name of the scanned file (``dlab.econometrics.garch_spec``); relative imports are
    resolved against its package. ``from X import a`` yields ``X.a`` (so ``from dlab.greeks import bsm`` is
    ``dlab.greeks.bsm``). Module level means executed at import time: function bodies are excluded; ``if`` /
    ``try`` / ``with`` / class bodies are included."""
    pkg = module.split(".")[:-1]
    if module.endswith(".__init__"):
        pkg = module.split(".")[:-1]
    out: list[tuple[int, str, bool]] = []

    def visit(stmts, top: bool) -> None:
        for s in stmts:
            if isinstance(s, ast.Import):
                out.extend((s.lineno, a.name, top) for a in s.names)
            elif isinstance(s, ast.ImportFrom):
                if s.level:
                    base = pkg[: len(pkg) - (s.level - 1)] + ([s.module] if s.module else [])
                    base_name = ".".join(base)
                else:
                    base_name = s.module or ""
                out.extend((s.lineno, f"{base_name}.{a.name}", top) for a in s.names)
            elif isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(s.body, False)
            else:
                for field in ("body", "orelse", "finalbody"):
                    visit(getattr(s, field, []) or [], top)
                for h in getattr(s, "handlers", []) or []:
                    visit(h.body, top)
                for c in getattr(s, "cases", []) or []:
                    visit(c.body, top)

    visit(tree.body, True)
    return out


def _starts(target: str, prefix: str) -> bool:
    return target == prefix or target.startswith(prefix + ".")


def import_findings(source: str, module: str, *, banned_module_level=(), banned_anywhere=(),
                    allowed_module_level=None) -> list[str]:
    """Import-graph findings: ``banned_module_level`` / ``banned_anywhere`` are dotted prefixes;
    ``allowed_module_level`` (optional) is the complete allow-list of dotted prefixes for module-level
    imports (the standard library and ``__future__`` are always allowed)."""
    out: list[str] = []
    for line, target, top in imports(ast.parse(source), module):
        root = target.split(".")[0]
        if root in NEVER_IMPORT:
            out.append(f"line {line}: imports {target} (owner decision D2)")
            continue
        if any(_starts(target, b) for b in banned_anywhere):
            out.append(f"line {line}: imports {target}")
        elif top and any(_starts(target, b) for b in banned_module_level):
            out.append(f"line {line}: imports {target} at module level")
        elif top and allowed_module_level is not None:
            stdlib = root in sys.stdlib_module_names or root == "__future__"
            if not stdlib and not any(_starts(target, a) for a in allowed_module_level):
                out.append(f"line {line}: module-level import of {target} outside the allow-list")
    return out


def module_name(path: pathlib.Path) -> str:
    """Dotted module name of a file under ``dlab/``."""
    rel = path.resolve().relative_to(ROOT.parent).with_suffix("")
    return ".".join(rel.parts)


def scan(paths, *, exempt=None, **import_rules) -> tuple[list[str], list[str]]:
    """(files scanned, findings) over ``paths`` (existing files only); ``exempt`` maps a file name to the
    module-level constant names whose assignment lines are exempt from the unit rules."""
    exempt = exempt or {}
    files, findings = [], []
    for p in sorted(paths):
        if not p.is_file():
            continue
        rel = p.resolve().relative_to(ROOT).as_posix()
        files.append(rel)
        src = p.read_text(encoding="utf-8")
        found = unit_findings(src, exempt_names=exempt.get(p.name, frozenset()))
        found += import_findings(src, module_name(p), **import_rules)
        findings.extend(f"{rel} {f}" for f in found)
    return files, findings


def package_files(package: str) -> list[pathlib.Path]:
    return sorted((ROOT / package).rglob("*.py"))


def missing(package_dir: pathlib.Path, expected) -> list[str]:
    """Expected modules of a Phase 6 package that have not landed yet (relative to ``dlab/``)."""
    return [f"{package_dir.name}/{m}" for m in expected if not (package_dir / m).is_file()]


# --------------------------------------------------------------------------------------------- #
# scanner self-checks (synthetic sources)
# --------------------------------------------------------------------------------------------- #
_DIRTY = textwrap.dedent('''
    """Docstrings may say 365, 252, * 100, * 0.01, nansum and gamma_usd freely."""
    import numpy as np
    import pandas as pd                          # flagged (D2)
    from dlab.volforecast import base           # flagged at module level (econometrics rule)

    def f(x, n=252, days=365.0):                 # two defaults flagged
        import statsmodels.api as sm             # flagged anywhere
        from ..roughvol import scaling           # inside a function: allowed for econometrics
        y = x / 365                              # flagged
        z = x * 100 + 100 * x + x * 100.0 + x * 0x64   # four ×100 factors flagged
        w = x * 0.01                             # flagged (decimal spelling)
        v = np.nansum(x) + np.nanmean(x)         # flagged names
        gamma_usd = 1.0                          # flagged name
        return y + z + w + v + gamma_usd
''')
_CLEAN = textwrap.dedent('''
    """Units: A = 252 sessions, one day = 1/365 year, vol points = 100 x decimal."""
    import math
    import numpy as np
    from dlab.core.daycount import DAYS_PER_YEAR, SESSIONS_PER_YEAR
    from . import covariance                     # sibling: fine
    # a comment may say x / 365 or * 100
    def g(x, n):
        from dlab.volforecast import base        # inside the function: allowed
        lag = math.floor(4 * (n / 100.0) ** (2 / 9))   # lag rule: allowed
        tol = 1e-2 * x                           # threshold spelling: allowed
        msg = f"per 365 days, * 100: {x / DAYS_PER_YEAR}"   # f-string text is not code
        return x * base.PCT_SCALE + lag + tol + SESSIONS_PER_YEAR + x ** 100 + 2.52 + 1365
''')
_RULES = {"banned_module_level": ("dlab.volforecast", "dlab.distributions", "dlab.roughvol")}


def test_scanner_flags_synthetic_offenders():
    found = (unit_findings(_DIRTY)
             + import_findings(_DIRTY, "dlab.econometrics.example", **_RULES))
    text = "\n".join(found)
    for needle in ("unit literal 252", "unit literal 365.0", "unit literal 365",
                   "display factor *100", "display factor *100.0", "display factor *0x64",
                   "display factor *0.01", "banned identifier nansum", "banned identifier nanmean",
                   "banned identifier gamma_usd", "imports pandas", "imports statsmodels.api",
                   "imports dlab.volforecast.base at module level"):
        assert needle in text, (needle, found)
    # x * 100, 100 * x, x * 100.0 and x * 0x64 on one line: four ×100 factors
    assert sum(f.startswith("line 11: display factor") for f in found) == 4, found
    # the function-level roughvol import is allowed by the econometrics rule
    assert not [f for f in found if "roughvol" in f], found


def test_scanner_passes_clean_source():
    assert unit_findings(_CLEAN) == []
    assert import_findings(_CLEAN, "dlab.econometrics.example", **_RULES) == []


def test_relative_imports_resolve_against_the_package():
    src = "from ..volforecast import base\nfrom . import covariance\nfrom .regression import ols\n"
    targets = [t for _, t, _ in imports(ast.parse(src), "dlab.econometrics.garch_spec")]
    assert targets == ["dlab.volforecast.base", "dlab.econometrics.covariance",
                       "dlab.econometrics.regression.ols"]
    init = [t for _, t, _ in imports(ast.parse("from . import regression\n"),
                                     "dlab.econometrics.__init__")]
    assert init == ["dlab.econometrics.regression"]


def test_allow_list_and_exempt_constants():
    src = ("from . import bsm\nfrom .units import to_display\nimport scipy.stats\nimport collections\n"
           "from dlab.exposure import pricing\nfrom .numerical import numerical_greeks\n"
           "def f():\n    from dlab.exposure import pricing\n    return pricing\n")
    allowed = ("numpy", "scipy", "dlab.core", "dlab._util", "dlab.greeks.bsm", "dlab.greeks.units")
    found = import_findings(src, "dlab.greeks.surfaces", allowed_module_level=allowed)
    assert [f.split(":")[0] for f in found] == ["line 5", "line 6"], found
    base = "PCT_SCALE = 100.0\nVOL_POINTS: float = 100.0\nX = 2 * 100\n"
    assert unit_findings(base, exempt_names=BASE_CONSTANTS) == ["line 3: display factor *100"]
    assert unit_findings("ANNUALIZATION_DEFAULT = 252\n", exempt_names=BASE_CONSTANTS) == []
    assert unit_findings("ANNUALIZATION_DEFAULT = 252\n") == ["line 1: unit literal 252"]


# --------------------------------------------------------------------------------------------- #
# dlab/econometrics
# --------------------------------------------------------------------------------------------- #
PACKAGE = ROOT / "econometrics"
#: contract EC1 / §13.1 (B1, B2)
EXPECTED = ("__init__.py", "_result.py", "regression.py", "covariance.py", "timeseries_tests.py",
            "garch_spec.py")
RULES = _RULES


def test_econometrics_files_exist_and_scan_is_not_vacuous():
    files, _ = scan(package_files("econometrics"), **RULES)
    assert "econometrics/__init__.py" in files, files
    absent = missing(PACKAGE, EXPECTED)
    if absent:
        pytest.skip(f"G10: {', '.join(absent)} not landed yet")
    assert {f"econometrics/{m}" for m in EXPECTED} <= set(files), files


def test_econometrics_has_no_unit_literals_banned_names_or_banned_imports():
    _, findings = scan(package_files("econometrics"), **RULES)
    assert not findings, ("display scaling belongs in dlab.greeks.units / volforecast.base constants; "
                          "econometrics never imports volforecast / distributions / roughvol at module "
                          "level:\n" + "\n".join(findings))
