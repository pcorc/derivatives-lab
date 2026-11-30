"""Repository hygiene rules (IMPLEMENTATION_PLAN.md Phase 0; DESIGN principle 9).

1. No version-fragile numpy APIs (np.trapezoid / np.trapz / np.math) outside
   dlab._util.compat — the bug class behind catalog #14 and commit 70101d3.
2. Optional heavy dependencies stay at the edges: pandas only in dlab/data/io.py,
   matplotlib only in dlab/viz/, statsmodels/arch/cvxpy never at module level.
3. The public facade exports the documented modules.
4. Every ``pytest.mark.<name>`` used in the tests, notebooks or tools is registered in
   pyproject.toml (or is a pytest built-in).
"""
from __future__ import annotations

import io
import pathlib
import re
import tokenize

import dlab

ROOT = pathlib.Path(dlab.__file__).parent
THIS = pathlib.Path(__file__).resolve()

BANNED_NUMPY = {
    "np.trapezoid": re.compile(r"\bnp\.trapezoid\s*\("),
    "np.trapz": re.compile(r"\bnp\.trapz\s*\("),
    "np.math": re.compile(r"\bnp\.math\b"),
}
OPTIONAL_IMPORT = re.compile(
    r"^\s*(?:import|from)\s+(pandas|matplotlib|statsmodels|arch|cvxpy)\b", re.M
)
OPTIONAL_ALLOWED = {
    "pandas": lambda rel: rel == "data/io.py",
    "matplotlib": lambda rel: rel.startswith("viz/"),
}


def _sources():
    for p in sorted(ROOT.rglob("*.py")):
        if p.resolve() == THIS:
            continue
        yield p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")


def _code_only(text: str) -> str:
    """Source with comments and string literals (incl. docstrings) removed, so that
    prose warning *against* an API (e.g. 'never use np.math') is not flagged."""
    keep = []
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type in (tokenize.COMMENT, tokenize.STRING):
            continue
        keep.append(tok.string)
    return " ".join(keep)


def test_no_version_fragile_numpy_apis():
    offenders = [
        f"{rel}: {name}"
        for rel, text in _sources()
        if rel != "_util/compat.py"
        for name, pat in BANNED_NUMPY.items()
        if pat.search(_code_only(text).replace(" . ", ".").replace(" (", "("))
    ]
    assert not offenders, "use dlab._util.compat instead of: " + "; ".join(offenders)


def test_optional_dependencies_stay_at_the_edges():
    offenders = []
    for rel, text in _sources():
        if rel.startswith("tests/"):
            continue  # tests may use oracles behind pytest.importorskip
        for m in OPTIONAL_IMPORT.finditer(text):
            mod = m.group(1)
            allowed = OPTIONAL_ALLOWED.get(mod)
            if not (allowed and allowed(rel)):
                offenders.append(f"{rel}: imports {mod} at module level")
    assert not offenders, "; ".join(offenders) + " (use dlab._util.compat.require_extra)"


def test_public_facade_exports():
    for name in ("price", "implied_vol", "measures", "diagnostics", "models", "statarb",
                 "scenario_grid", "__version__", "exposure", "attribution", "structures",
                 "varswaps", "structural", "econometrics", "distributions", "volforecast",
                 "roughvol", "calibration", "rates", "meanvar", "bachelier"):
        assert hasattr(dlab, name), name
    assert dlab.__version__.count(".") == 2
    # Phase 3 (contract §12.1): the subpackages, never the exposure() function; viz stays optional
    # Phase 4 (contract §13.1): the structures subpackage joins the facade
    # Phase 5 (contract §11): the varswaps and structural subpackages join the facade
    # Phase 6 (contract §12): econometrics, distributions, volforecast and roughvol join the facade
    # Phase 7 (contract §12): calibration and rates join the facade
    # Phase 8 (contract §12.1): meanvar and bachelier join the facade
    import types
    for name in ("exposure", "attribution", "structures", "varswaps", "structural",
                 "econometrics", "distributions", "volforecast", "roughvol", "calibration", "rates",
                 "meanvar", "bachelier"):
        assert isinstance(getattr(dlab, name), types.ModuleType), name
        assert name in dlab.__all__, name
    assert "viz" not in dlab.__all__


# ---------------------------------------------------------------------------------------------
# 4. Every pytest marker used is registered in pyproject.toml (upstream item, Phase 4 build:
#    an unregistered marker only warns, and `-m 'not <name>'` then silently selects nothing).
# ---------------------------------------------------------------------------------------------
_BUILTIN_MARKERS = frozenset({"parametrize", "skip", "skipif", "xfail", "usefixtures",
                              "filterwarnings"})


def _used_markers(text: str) -> set[str]:
    """Names ``X`` of every ``pytest.mark.X`` attribute access in ``text`` (AST, so prose and
    strings never count)."""
    import ast

    out = set()
    for node in ast.walk(ast.parse(text)):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                and node.value.attr == "mark" and isinstance(node.value.value, ast.Name)
                and node.value.value.id == "pytest"):
            out.add(node.attr)
    return out


def test_marker_scanner_finds_markers():
    src = ("import pytest\n@pytest.mark.slow\ndef f(): pass\n"
           "pytestmark = [pytest.mark.performance, pytest.mark.parametrize('x', [1])]\n"
           "p = pytest.param(1, marks=pytest.mark.crossval)\n"
           "s = 'pytest.mark.in_a_string'\n")
    assert _used_markers(src) == {"slow", "performance", "parametrize", "crossval"}


def test_every_pytest_marker_used_is_registered():
    import tomllib

    repo = ROOT.parent.parent
    pyproject = repo / "pyproject.toml"
    if not pyproject.is_file():                                    # pragma: no cover
        import pytest
        pytest.skip("pyproject.toml is not next to the source tree (installed copy)")
    ini = tomllib.loads(pyproject.read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    registered = {m.split(":", 1)[0].strip() for m in ini["markers"]}
    files = sorted(ROOT.rglob("*.py")) + sorted((repo / "notebooks").glob("*.py")) \
        + sorted((repo / "tools").glob("*.py"))
    unregistered = {}
    for p in files:
        for name in _used_markers(p.read_text(encoding="utf-8")):
            if name not in registered and name not in _BUILTIN_MARKERS:
                unregistered.setdefault(name, []).append(p.relative_to(repo).as_posix())
    assert not unregistered, unregistered
