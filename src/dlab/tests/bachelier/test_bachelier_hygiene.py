"""Hygiene of the Bachelier modules and the shared Phase 8 hygiene helpers (Phase 8 contract §1.3; gate G0).

Scope: ``dlab/models/bachelier.py`` (builder B1) and ``dlab/bachelier/*.py`` (builder B2). The helpers below
extend the Phase 7 scanner of ``tests/calibration/test_calibration_hygiene.py`` (itself built on the Phase 6
token helpers and self-checked there) with the Phase 8 additions, and are reused by the six other Phase 8
hygiene files (``tests/{meanvar,regimes,identification,dgraph,risk}/test_*_hygiene.py`` and
``tests/statarb/test_statarb_p8_hygiene.py``). They are self-checked on synthetic sources below.

Rules (contract §0.5 "No unit literals", §1.3, §13.4), on the **code tokens** (comments, docstrings and
f-string text are prose):

* no NUMBER token equal to 365, 360, 252 or 1e4 (= 10000), signature defaults included (this also bans
  ``/365`` and ``/252``); no ``*100`` / ``*0.01`` display factors; no identifier ``gamma_usd``, ``nansum`` or
  ``nanmean`` (the Phase 7 scanner);
* no ``np.trapz`` / ``np.trapezoid`` / ``np.math`` (``dlab._util.compat.trapezoid`` only);
* never ``statsmodels`` / ``arch`` / ``mpmath`` / ``hypothesis`` / ``plotly`` / ``networkx`` / ``cvxpy`` (any
  level; cvxpy is reached only through ``require_extra("opt")`` inside ``meanvar/solvers.py``), never
  ``dlab.viz`` or ``dlab.tests`` from a library module, no module-level ``matplotlib`` / ``pandas``;
* Bachelier specifics (BA2, §1.3): no identifier ``check_lognormal_inputs``; ``models/bachelier.py`` never imports
  ``dlab.models.heston`` / ``merton`` / ``monte_carlo`` or ``dlab.vol`` (any level); ``bachelier/*`` never
  imports ``dlab.structures`` / ``dlab.exposure`` and imports ``dlab.models.paths`` only inside functions;
  ``vol/implied.py`` imports ``dlab.models.bachelier`` only inside functions (import rule only: the Phase 1
  module is not unit-scanned).

Named-constant exemptions (contract §0.5): the paper constants of ``bachelier/replication.py`` / ``carry.py``
are built from ``dlab.core.daycount`` and need none today; ``EXEMPT`` lists any assignment line the lead
sanctions later.

Vacuity (contract §1.3): the "files exist and the scan is not vacuous" check asserts that every expected module
exists and is no longer a G0 stub (the G0-to-G10 "G10: <modules> not landed yet" skip was deleted by the lead
at gate G10).

Sources: Phase 8 interface contract §0.1 (D2), §0.2 (L10), §0.3 BA2, BA10, §0.5, §1.3, §13.4; Phase 7 contract
§1.3 (the scanner); AGENTS.md hard rules.
"""
from __future__ import annotations

import ast
import pathlib
import re
import textwrap

from dlab.tests.calibration.test_calibration_hygiene import (
    ROOT,
    _code_tokens,
    import_findings,
    scan,
    unit_findings,
)

#: never imported by a Phase 8 library module, at any level (on top of the Phase 7 statsmodels / arch / mpmath)
COMMON_BANNED_ANYWHERE = ("hypothesis", "plotly", "networkx", "cvxpy", "dlab.viz", "dlab.tests")
_FRAGILE_NUMPY = re.compile(r"\b(?:np|numpy)\s*\.\s*(?:trapz|trapezoid|math)\b")


# --------------------------------------------------------------------------------------------- #
# shared Phase 8 helpers
# --------------------------------------------------------------------------------------------- #
def numpy_findings(source: str) -> list[str]:
    """``np.trapz`` / ``np.trapezoid`` / ``np.math`` on code tokens."""
    out = []
    by_line: dict[int, list[str]] = {}
    for line, _typ, text in _code_tokens(source):
        by_line.setdefault(line, []).append(text)
    for line, toks in sorted(by_line.items()):
        for m in _FRAGILE_NUMPY.finditer(" ".join(toks)):
            out.append(f"line {line}: version-fragile {m.group(0).replace(' ', '')}")
    return out


def name_findings(source: str, names) -> list[str]:
    """Code-token NAME occurrences of ``names`` (e.g. ``check_lognormal_inputs``, ``rvs``)."""
    return [f"line {line}: banned identifier {text}" for line, typ, text in _code_tokens(source)
            if text in names and text.isidentifier()]


def p8_scan(paths, *, exempt=None, per_file=None, extra_names=(), **rules) -> tuple[list[str], list[str]]:
    """The Phase 7 ``scan`` plus the Phase 8 additions over the existing files among ``paths``."""
    rules = dict(rules)
    rules["banned_anywhere"] = tuple(rules.get("banned_anywhere", ())) + COMMON_BANNED_ANYWHERE
    per_file = {k: ({**v, "banned_anywhere": tuple(v["banned_anywhere"]) + COMMON_BANNED_ANYWHERE}
                    if "banned_anywhere" in v else v)
                for k, v in (per_file or {}).items()}
    files, findings = scan(paths, exempt=exempt, per_file=per_file, **rules)
    for p in sorted(paths):
        if not p.is_file():
            continue
        rel = p.resolve().relative_to(ROOT).as_posix()
        src = p.read_text(encoding="utf-8")
        findings += [f"{rel} {f}" for f in numpy_findings(src) + name_findings(src, extra_names)]
    return files, findings


def is_g0_stub(path: pathlib.Path) -> bool:
    """True when ``path`` is still the lead's G0 stub (first docstring line names a "Phase 8 ... stub")."""
    doc = ast.get_docstring(ast.parse(path.read_text(encoding="utf-8"))) or ""
    first = doc.splitlines()[0] if doc else ""
    return "Phase 8" in first and "stub" in first


def not_landed(paths) -> list[str]:
    """Expected Phase 8 modules that are missing or still G0 stubs (relative to ``dlab/``)."""
    out = []
    for p in paths:
        rel = p.resolve().relative_to(ROOT).as_posix() if p.is_file() else p.relative_to(ROOT).as_posix()
        if not p.is_file() or is_g0_stub(p):
            out.append(rel)
    return out


def assert_landed(paths) -> None:
    """The §1.3 vacuity check (the G0-to-G10 skip became this assertion at gate G10)."""
    absent = not_landed(paths)
    assert not absent, f"expected Phase 8 modules missing or still G0 stubs: {', '.join(absent)}"


def function_sources(path: pathlib.Path, names) -> dict[str, str]:
    """Dedented source of the module-level functions ``names`` found in ``path`` (missing ones omitted)."""
    if not path.is_file():
        return {}
    src = path.read_text(encoding="utf-8")
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            seg = ast.get_source_segment(src, node)
            out[node.name] = textwrap.dedent(seg or "")
    return out


# --------------------------------------------------------------------------------------------- #
# helper self-checks (synthetic sources)
# --------------------------------------------------------------------------------------------- #
_DIRTY = textwrap.dedent('''
    """np.trapz in prose is fine; so is check_lognormal_inputs."""
    import numpy as np
    from dlab.viz import bachelier as vb          # flagged (dlab.viz, any level)
    def f(x):
        import plotly                             # flagged
        import cvxpy                              # flagged
        from dlab.tests import _helpers           # flagged
        from dlab._util.validate import check_lognormal_inputs   # flagged name
        return np.trapz(x) + np . trapezoid(x) + np.math.pi       # three flagged
''')
_CLEAN = textwrap.dedent('''
    """Uses dlab._util.compat.trapezoid; never np.trapz."""
    import numpy as np
    from dlab._util.compat import trapezoid, require_extra
    def g(x):
        cp = require_extra("cvxpy")               # the sanctioned lazy route
        return trapezoid(x) + np.exp(x)
''')


def test_p8_helpers_flag_synthetic_offenders(tmp_path):
    p = tmp_path / "dirty.py"
    p.write_text(_DIRTY, encoding="utf-8")
    found = numpy_findings(_DIRTY) + name_findings(_DIRTY, {"check_lognormal_inputs"})
    found += import_findings(_DIRTY, "dlab.bachelier.example", banned_anywhere=COMMON_BANNED_ANYWHERE)
    text = "\n".join(found)
    for needle in ("np.trapz", "np.trapezoid", "np.math", "banned identifier check_lognormal_inputs",
                   "imports dlab.viz.bachelier", "imports plotly", "imports cvxpy", "imports dlab.tests._helpers"):
        assert needle in text, (needle, found)
    assert numpy_findings(_CLEAN) == [] and name_findings(_CLEAN, {"check_lognormal_inputs"}) == []
    assert import_findings(_CLEAN, "dlab.meanvar.solvers", banned_anywhere=COMMON_BANNED_ANYWHERE) == []


def test_p8_stub_detection_and_function_sources(tmp_path):
    stub = tmp_path / "stub.py"
    stub.write_text('"""dlab.x.y — Phase 8 B1 stub (z).\n\nMore."""\n__all__ = ()\n', encoding="utf-8")
    real = tmp_path / "real.py"
    real.write_text('"""dlab.x.y — the real module.\n\nPhase 8 stub text later is fine."""\n'
                    "def a():\n    return 252\n\ndef b():\n    return 1\n", encoding="utf-8")
    assert is_g0_stub(stub) and not is_g0_stub(real)
    srcs = function_sources(real, {"a", "missing"})
    assert set(srcs) == {"a"} and unit_findings(srcs["a"]) == ["line 2: unit literal 252"]


# --------------------------------------------------------------------------------------------- #
# models/bachelier.py and bachelier/*.py
# --------------------------------------------------------------------------------------------- #
MODEL = ROOT / "models" / "bachelier.py"
PACKAGE = ROOT / "bachelier"
#: contract §3.1 / §13.1 (B2)
EXPECTED_LAB = ("__init__.py", "primes.py", "first_passage.py", "strategies.py", "estimation.py", "carry.py",
                "bridge.py", "replication.py")
#: named-constant assignment lines exempt from the unit rules (none sanctioned at G0)
EXEMPT: dict[str, frozenset[str]] = {}
MODEL_RULES = {"banned_anywhere": ("dlab.models.heston", "dlab.models.merton", "dlab.models.monte_carlo",
                                   "dlab.vol")}
LAB_RULES = {"banned_anywhere": ("dlab.structures", "dlab.exposure"),
             "banned_module_level": ("dlab.models.paths",)}
BANNED_IDENTIFIERS = ("check_lognormal_inputs",)


def _lab_paths():
    return sorted(p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)


def test_bachelier_files_exist_and_scan_is_not_vacuous():
    files, _ = p8_scan([MODEL], **MODEL_RULES)
    lab, _ = p8_scan(_lab_paths(), exempt=EXEMPT, **LAB_RULES)
    assert "models/bachelier.py" in files and "bachelier/__init__.py" in lab, (files, lab)
    assert_landed([MODEL] + [PACKAGE / m for m in EXPECTED_LAB])
    assert {f"bachelier/{m}" for m in EXPECTED_LAB} <= set(lab), lab


def test_bachelier_has_no_unit_literals_banned_names_or_banned_imports():
    _, f1 = p8_scan([MODEL], extra_names=BANNED_IDENTIFIERS, **MODEL_RULES)
    _, f2 = p8_scan(_lab_paths(), exempt=EXEMPT, extra_names=BANNED_IDENTIFIERS, **LAB_RULES)
    findings = f1 + f2
    assert not findings, ("Bachelier code takes no lognormal validation, no unit literals (paper units only "
                          "through named converters built from dlab.core.daycount) and no heston / merton / "
                          "monte_carlo / vol / viz / structures / exposure imports:\n" + "\n".join(findings))


def test_implied_normal_vol_imports_the_kernel_only_inside_functions():
    path = ROOT / "vol" / "implied.py"
    found = import_findings(path.read_text(encoding="utf-8"), "dlab.vol.implied",
                            banned_module_level=("dlab.models.bachelier",))
    assert not found, found
