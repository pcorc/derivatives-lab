"""Repository hygiene rules (IMPLEMENTATION_PLAN.md Phase 0; DESIGN principle 9).

1. No version-fragile numpy APIs (np.trapezoid / np.trapz / np.math) outside
   dlab._util.compat — the bug class behind catalog #14 and commit 70101d3.
2. Optional heavy dependencies stay at the edges: pandas only in dlab/data/io.py,
   matplotlib only in dlab/viz/, statsmodels/arch/cvxpy never at module level.
3. The public facade exports the documented modules.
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
                 "scenario_grid", "__version__", "exposure", "attribution"):
        assert hasattr(dlab, name), name
    assert dlab.__version__.count(".") == 2
    # Phase 3 (contract §12.1): the subpackages, never the exposure() function; viz stays optional
    import types
    for name in ("exposure", "attribution"):
        assert isinstance(getattr(dlab, name), types.ModuleType), name
        assert name in dlab.__all__, name
    assert "viz" not in dlab.__all__
