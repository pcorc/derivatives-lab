"""docs/TRACEABILITY.md must stay consistent with the code, the tests and specs/ERRATA.md.

Runs tools/trace_check.py in-process. Skipped when the repository checkout is not
present (e.g. an installed wheel without docs/ and tools/).
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

import dlab

REPO = pathlib.Path(dlab.__file__).resolve().parents[2]
TOOL = REPO / "tools" / "trace_check.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("dlab_trace_check", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.slow  # ~17 s since Phase 5 (it imports every listed function and collects every test id)
@pytest.mark.skipif(not TOOL.is_file(), reason="repository checkout (tools/, docs/) not available")
def test_traceability_matrix_is_consistent():
    tool = _load_tool()
    problems, n_checked = tool.check()
    assert n_checked >= 10, "expected the baseline rows to be checked"
    assert not problems, "\n".join(problems)


@pytest.mark.skipif(not TOOL.is_file(), reason="repository checkout (tools/, docs/) not available")
def test_trace_check_detects_broken_rows(tmp_path):
    """Negative control: the checker must flag a bad function, test and errata id."""
    tool = _load_tool()
    doc = tmp_path / "T.md"
    doc.write_text(
        "| ID | Errata | Function | Tests | Status |\n|---|---|---|---|---|\n"
        "| X-1 | ZZ-99 | `dlab.models.black_scholes.no_such_fn` | `test_pricing_core.py::no_such_test` | implemented |\n",
        encoding="utf-8",
    )
    problems, n = tool.check(doc=doc)
    assert n == 1
    joined = "\n".join(problems)
    assert "no_such_fn" in joined and "no_such_test" in joined and "ZZ-99" in joined


@pytest.mark.skipif(not TOOL.is_file(), reason="repository checkout (tools/, docs/) not available")
def test_trace_check_resolves_functions_under_tools_statically(tmp_path):
    """M02: a Function cell may name ``tools/<path>.py::<name>``, checked by AST, never imported."""
    tool = _load_tool()
    doc = tmp_path / "T.md"
    doc.write_text(
        "| ID | Errata | Function | Tests | Status |\n|---|---|---|---|---|\n"
        "| T-1 | — | `tools/trace_check.py::check`; `tools/trace_check.py::parse_rows` "
        "| `infra/test_traceability.py::test_trace_check_detects_broken_rows` | implemented |\n"
        "| T-2 | — | `tools/trace_check.py::no_such_function`; `tools/no_such_file.py::main` "
        "| `infra/test_traceability.py::test_trace_check_detects_broken_rows` | implemented |\n",
        encoding="utf-8",
    )
    problems, n = tool.check(doc=doc)
    assert n == 2
    assert not [p for p in problems if p.startswith("T-1")]
    joined = "\n".join(problems)
    assert "no_such_function" in joined and "no_such_file.py" in joined
