"""Phase 6 test-suite hygiene: no silent skips left over from build-time gating (review R5-07, carried).

During the Phase 6 build tests were written before the modules they exercise (contract §13.2), and the
package hygiene scans guarded their "files exist" checks with G-gate vacuity skips until G10 (§1.3). Once
the modules exist such guards turn a rename or an ImportError raised inside a module into a SKIPPED
report, not a FAILED one. This scan (AST, so prose and strings are ignored) of the Phase 6 test files —
``tests/{econometrics,distributions,volforecast,roughvol,stats_oracles}/``, the Phase 6 files in
``tests/{greeks,structures,statarb,viz}/`` and ``tests/infra/test_p6_*.py`` — asserts:

- ``pytest.importorskip`` only ever names an optional third-party extra (statsmodels, arch, pandas,
  matplotlib, or a submodule of one), never ``dlab.*``;
- every ``pytest.skip(...)`` / ``pytest.mark.skipif(..., reason=...)`` reason is a literal string that is
  data-gated (starts with "data-gated"; runbook ``docs/runbooks/phase6_data_gated.md``), names a missing
  installed extra, or concerns an installed copy without the repository files (contains "installed");
  the §1.3 G-gate vacuity reasons were deleted at G10, so a reason that names a gate now fails;
- no bare ``@pytest.mark.skip`` / ``pytest.mark.skipif`` attribute (used without a call, so with no
  reason at all).

Sources: Phase 6 interface contract §1.3, §11 ("tests/infra/test_p6_test_hygiene.py"), §13.4 (test
hygiene); Phase 5 ``tests/infra/test_p5_test_hygiene.py`` (the scanner reused here).
"""
from __future__ import annotations

import ast
import pathlib
import re

import pytest

from dlab.tests.infra.test_p5_test_hygiene import _attr_name

TESTS = pathlib.Path(__file__).resolve().parents[1]
P6_FOLDERS = ("econometrics", "distributions", "volforecast", "roughvol", "stats_oracles")
P6_GREEKS = ("test_surfaces.py", "test_surfaces_axes.py", "test_surfaces_book.py",
             "test_surfaces_clamp.py", "test_surfaces_hygiene.py", "test_surfaces_perf.py",
             "test_shadow.py", "test_spot_vol_beta.py")
P6_STRUCTURES = ("test_quote_ladder.py", "test_ladder_interpolant.py", "test_ladder_pricer.py",
                 "test_ladder_solve.py", "test_quote_ladder_invariant.py")
P6_STATARB = ("test_eg_delegation.py",)
P6_VIZ = ("test_distributions_plot_data.py", "test_distributions_figures.py",
          "test_distributions_notebook.py", "test_roughvol_plot_data.py", "test_roughvol_figures.py",
          "test_rough_volatility_notebook.py", "test_volforecast_notebook.py")
#: the optional third-party extras a Phase 6 test may importorskip (contract §13.4)
EXTRAS = ("statsmodels", "arch", "pandas", "matplotlib")
_GATE = re.compile(r"\bG(?:\d+[a-z]?|0-[a-z]+)\b")


def p6_test_files() -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for folder in P6_FOLDERS:
        files += sorted((TESTS / folder).rglob("test_*.py"))
    files += [TESTS / "greeks" / n for n in P6_GREEKS]
    files += [TESTS / "structures" / n for n in P6_STRUCTURES]
    files += [TESTS / "statarb" / n for n in P6_STATARB]
    files += [TESTS / "viz" / n for n in P6_VIZ]
    files += sorted((TESTS / "infra").glob("test_p6_*.py"))
    return files


def _reason_ok(text: str) -> bool:
    if text.startswith("data-gated"):
        return True
    if _GATE.search(text):                       # a G-gate reason: deleted at G10
        return False
    low = text.lower()
    return "installed" in low or any(x in low for x in EXTRAS)


def skip_findings(source: str) -> list[str]:
    """Offending importorskip / skip / skipif calls in ``source`` (line-tagged messages), and bare
    ``pytest.mark.skip`` / ``pytest.mark.skipif`` attributes used without a call."""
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
            if not isinstance(mod, str) or mod.split(".")[0] not in EXTRAS:
                out.append(f"line {node.lineno}: importorskip({mod!r}) is not an optional extra")
        elif name in ("pytest.skip", "pytest.mark.skipif", "pytest.mark.skip"):
            reason = node.args[0] if name == "pytest.skip" and node.args else None
            for kw in node.keywords:
                if kw.arg in ("reason", "msg"):
                    reason = kw.value
            text = reason.value if isinstance(reason, ast.Constant) else None
            if isinstance(reason, ast.JoinedStr):   # f-string: judge its literal prefix
                head = reason.values[0] if reason.values else None
                text = head.value if isinstance(head, ast.Constant) else None
                if isinstance(text, str) and _GATE.search(text):
                    out.append(f"line {node.lineno}: {name} names a build gate ({text!r})")
                    continue
                text = None
            if not isinstance(text, str):
                out.append(f"line {node.lineno}: {name} without a literal reason")
            elif not _reason_ok(text):
                out.append(f"line {node.lineno}: {name}({text!r}) is neither data-gated, a missing "
                           f"extra nor an installed-copy reason")
    for node in sorted(bare, key=lambda n: (n.lineno, n.col_offset)):
        out.append(f"line {node.lineno}: bare {_attr_name(node)} without a reason")
    return out


def test_scanner_flags_synthetic_offenders():
    src = '''
import pytest
P = pytest.importorskip("dlab.volforecast.garch")
M = pytest.importorskip("matplotlib.pyplot")
S = pytest.importorskip("statsmodels.api")
X = pytest.importorskip("hypothesis")
def test_a(absent):
    pytest.skip(f"G10: {absent} not landed yet")
def test_b():
    pytest.skip("data-gated: needs DLAB_RV_CSV (runbook §6)")
def test_c():
    pytest.skip("written by B5 (gate G5); scanned once it exists")
pytestmark = pytest.mark.skipif(True, reason="notebooks/ is not part of an installed dlab")
other = pytest.mark.skipif(True, reason="not yet")
fine = pytest.mark.skipif(True, reason="pandas is not installed")
@pytest.mark.skip
def test_d():
    pass
'''
    found = skip_findings(src)
    assert len(found) == 6, found
    assert "line 3" in found[0] and "dlab.volforecast.garch" in found[0]
    assert "line 6" in found[1] and "hypothesis" in found[1]
    assert "line 8" in found[2] and "build gate" in found[2]
    assert "line 12" in found[3]
    assert "line 14" in found[4]
    assert "line 16" in found[5] and "bare" in found[5]


def test_the_scan_covers_the_phase6_test_files():
    files = p6_test_files()
    assert all(p.is_file() for p in files), [str(p) for p in files if not p.is_file()]
    names = {p.relative_to(TESTS).as_posix() for p in files}
    for must in ("econometrics/test_econometrics_hygiene.py", "roughvol/test_roughvol_hygiene.py",
                 "volforecast/test_volforecast_pit.py", "stats_oracles/test_arch_garch.py",
                 "greeks/test_surfaces_hygiene.py", "structures/test_quote_ladder.py",
                 "statarb/test_eg_delegation.py", "viz/test_volforecast_notebook.py",
                 "infra/test_p6_contract.py", "infra/test_p6_oracle_rough.py"):
        assert must in names, must
    assert len(files) >= 100, len(files)


@pytest.mark.parametrize("path", p6_test_files(), ids=lambda p: p.relative_to(TESTS).as_posix())
def test_phase6_tests_never_skip_on_internal_modules_or_build_gates(path):
    found = skip_findings(path.read_text(encoding="utf-8"))
    assert not found, f"{path.relative_to(TESTS).as_posix()}: {found}"
