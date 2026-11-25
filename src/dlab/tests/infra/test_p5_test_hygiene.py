"""Phase 5 test-suite hygiene: no silent skips left over from build-time gating (review R5-07).

During the Phase 5 build some tests were written before the module they exercise existed (gate
G5 delivered ``dlab.models.perpetuals``), and guarded themselves with ``pytest.importorskip`` on a
``dlab`` module or with ``if not <file>.is_file(): pytest.skip(...)``. Once the module exists
those guards turn a rename or an ImportError raised inside the module into a SKIPPED report, not
a FAILED one. This scan of the Phase 5 test files (AST, so prose and strings are ignored) asserts:

- ``pytest.importorskip`` only ever names an optional third-party extra (never ``dlab.*``);
- every ``pytest.skip(...)`` / ``pytest.mark.skipif(..., reason=...)`` reason is a literal string
  that is either data-gated (starts with "data-gated"; runbook
  ``docs/runbooks/phase5_data_gated.md``) or about an installed copy without the repository files
  (contains "installed");
- no bare ``@pytest.mark.skip`` / ``pytest.mark.skipif`` attribute (used without a call, so with no
  reason at all).

Sources: Phase 5 interface contract §12.4 (typed errors, no silent failure), §1.5 (data-gated
runbook); AGENTS.md hard rule "no silent failure".
"""
from __future__ import annotations

import ast
import pathlib

import pytest

TESTS = pathlib.Path(__file__).resolve().parents[1]
P5_FOLDERS = ("paths", "measures", "varswaps", "merton73", "exercise", "structural")
P5_DIAGNOSTICS = ("test_bounds_report.py", "test_check_chain_american.py",
                  "test_check_chain_european.py", "test_check_chain_mc.py",
                  "test_check_chain_normal.py", "test_check_model.py", "test_check_portfolio.py")
P5_VIZ_PREFIXES = ("test_varswaps_", "test_variance_swaps_", "test_merton1973_", "test_bs1973_")


def p5_test_files() -> list[pathlib.Path]:
    files = []
    for folder in P5_FOLDERS:
        files += sorted((TESTS / folder).rglob("test_*.py"))
    files += [TESTS / "diagnostics" / name for name in P5_DIAGNOSTICS]
    files += sorted(p for p in (TESTS / "viz").glob("test_*.py")
                    if p.name.startswith(P5_VIZ_PREFIXES))
    files += sorted((TESTS / "infra").glob("test_p5_*.py"))
    files.append(TESTS / "greeks" / "test_bsm_sigma0_warning.py")
    return files


def _attr_name(node: ast.AST) -> str:
    """Dotted name of a call target (``pytest.mark.skipif`` -> "pytest.mark.skipif")."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def skip_findings(source: str) -> list[str]:
    """Offending importorskip / skip / skipif calls in ``source`` (line-tagged messages), and bare
    ``pytest.mark.skip`` / ``pytest.mark.skipif`` attributes used without a call (no reason at all)."""
    out = []
    tree = ast.parse(source)
    calls = sorted((n for n in ast.walk(tree) if isinstance(n, ast.Call)),
                   key=lambda n: (n.lineno, n.col_offset))
    called = {id(n.func) for n in calls}
    bare = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and id(n) not in called
            and _attr_name(n) in ("pytest.mark.skip", "pytest.mark.skipif")]
    for node in calls:
        name = _attr_name(node.func)
        if name.endswith("importorskip"):
            first = node.args[0] if node.args else None
            mod = first.value if isinstance(first, ast.Constant) else None
            if not isinstance(mod, str) or mod == "dlab" or mod.startswith("dlab."):
                out.append(f"line {node.lineno}: importorskip({mod!r}) on an internal module")
        elif name in ("pytest.skip", "pytest.mark.skipif", "pytest.mark.skip"):
            reason = None
            if name == "pytest.skip" and node.args:
                reason = node.args[0]
            for kw in node.keywords:
                if kw.arg in ("reason", "msg"):
                    reason = kw.value
            text = reason.value if isinstance(reason, ast.Constant) else None
            if not isinstance(text, str):
                out.append(f"line {node.lineno}: {name} without a literal reason")
            elif not (text.startswith("data-gated") or "installed" in text):
                out.append(f"line {node.lineno}: {name}({text!r}) is neither data-gated nor "
                           f"installed-copy")
    for node in sorted(bare, key=lambda n: (n.lineno, n.col_offset)):
        out.append(f"line {node.lineno}: bare {_attr_name(node)} without a reason")
    return out


def test_scanner_flags_synthetic_offenders():
    src = '''
import pytest
P = pytest.importorskip("dlab.models.perpetuals")
M = pytest.importorskip("matplotlib")
def test_a():
    if True:
        pytest.skip("written by B5 (gate G5); scanned once it exists")
def test_b():
    pytest.skip("data-gated: needs a fixture")
pytestmark = pytest.mark.skipif(True, reason="notebooks/ is not part of an installed dlab")
other = pytest.mark.skipif(True, reason="not yet")
@pytest.mark.skip
def test_c():
    pass
'''
    found = skip_findings(src)
    assert len(found) == 4, found
    assert "line 3" in found[0] and "dlab.models.perpetuals" in found[0]
    assert "line 7" in found[1] and "gate G5" in found[1]
    assert "line 11" in found[2]
    assert "line 12" in found[3] and "bare" in found[3]


def test_the_scan_covers_the_phase5_test_files():
    files = p5_test_files()
    assert all(p.is_file() for p in files), [str(p) for p in files if not p.is_file()]
    names = {p.relative_to(TESTS).as_posix() for p in files}
    for must in ("merton73/test_eq46_hygiene.py", "exercise/test_free_boundary.py",
                 "exercise/test_long_maturity.py", "diagnostics/test_check_portfolio.py",
                 "viz/test_varswaps_plot_data.py", "infra/test_p5_oracle.py"):
        assert must in names, must
    assert len(files) >= 60


@pytest.mark.parametrize("path", p5_test_files(), ids=lambda p: p.relative_to(TESTS).as_posix())
def test_phase5_tests_never_skip_on_internal_modules_or_build_gates(path):
    found = skip_findings(path.read_text(encoding="utf-8"))
    assert not found, f"{path.relative_to(TESTS).as_posix()}: {found}"
