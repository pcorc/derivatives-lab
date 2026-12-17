"""tools/ci_report.py and the Tests step of .github/workflows/tests.yml: names of failing tests reach the annotations,
and a run in which every test passes exits 0.

Regression: commits 461e9fb and 9b002a3 piped the log through ``grep`` under ``bash -eo pipefail``. With no failing
line grep exits 1, so every all-green job was reported as failed, without a test name.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[4]
SCRIPT = ROOT / "tools" / "ci_report.py"
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"
pytestmark = pytest.mark.skipif(not SCRIPT.exists() or not WORKFLOW.exists(), reason="needs a repository checkout")


@pytest.fixture(scope="module")
def rep():
    spec = importlib.util.spec_from_file_location("ci_report", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _log(n, msg="AssertionError: x"):
    body = "\n".join(f"FAILED src/dlab/tests/a/test_b.py::test_{i}[p-{i}%] - {msg}" for i in range(n))
    return f"....F\n/home/x/_helpers.py:29: AssertionError: noise\n{body}\n{n} failed, 3 passed in 1.0s\n"


def test_passing_run_reports_nothing(rep):
    assert rep.failures("....\n4 passed in 1.0s\n", 0) == []


def test_all_names_fit_in_few_annotations(rep):
    out = rep.failures(_log(30), 1)
    assert len(out) <= rep.MAX_CHUNKS and all(x.startswith("::error title=30 failing tests") for x in out)
    text = "".join(out)
    assert all(f"test_b.py::test_{i}[p-{i}%25]" in text for i in range(30))
    assert "noise" not in text and "\n" not in text


def test_many_failures_drop_messages_before_names(rep):
    out = rep.failures(_log(150, "AssertionError: " + "y" * 600), 1)
    assert len(out) <= rep.MAX_CHUNKS + 1
    assert all(f"::test_{i}[" in "".join(out) for i in range(150))
    cut = rep.failures(_log(2000), 1)
    assert len(cut) == rep.MAX_CHUNKS + 1 and "more failing tests" in cut[-1]


def test_no_named_failure_shows_the_log_tail(rep):
    out = rep.failures("line\n" * 100 + "Killed: 100%\n", 137)
    assert len(out) == 1 and "pytest exit 137" in out[0] and out[0].endswith("Killed: 100%25%0A".removesuffix("%0A"))


def test_cli_exit_status_and_environment(rep, tmp_path, capsys):
    log = tmp_path / "pytest.log"
    log.write_text(_log(1), encoding="utf-8")
    assert rep.main(["failures", str(log), "1"]) == 0
    assert "test_b.py::test_0" in capsys.readouterr().out
    assert rep.main(["failures", str(tmp_path / "missing.log"), "2"]) == 0
    assert "was not written" in capsys.readouterr().out
    assert rep.main([]) == 2
    line = rep.environment()
    assert "numpy" in line and "SIMD" in line and "BLAS" in line


def test_workflow_step_takes_its_exit_status_from_pytest_only():
    text = WORKFLOW.read_text(encoding="utf-8")
    assert "tools/ci_report.py failures pytest.log" in text and "tools/ci_report.py env" in text
    assert "grep" not in text, "a grep without a match fails the step under pipefail"
    assert "exit $status" in text
