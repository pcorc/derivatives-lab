"""Headless execution of the notebooks under nbclient (M02 WP4; project summary D.5 items 1 and 5).

* ``notebooks/dlab_dashboard.ipynb`` and ``notebooks/dlab_tour.ipynb`` run end to end on an in-memory copy (the
  files are never written back), with no error output, in under two minutes each.
* The dashboard's last cell asserts that no widget callback raised (widget outputs swallow exceptions; the
  registry records them). The pass/fail gate for each panel is ``viz/test_dashboard_registry.py``.
* The kernel is the standard ``python3`` spec (the tour's saved metadata names a local kernel), started with
  ``PYTHONPATH=<repo>/src`` from ``notebooks/``; an injected first cell checks that the kernel imports this
  checkout's dlab.
* On Windows the client uses the selector event loop: zmq on the default Proactor loop emits a RuntimeWarning that
  the suite's ``-W error::RuntimeWarning`` would turn into a failure.
* The committed dashboard has no outputs, no execution counts or timing metadata, and the ``python3`` kernel.

Sources: docs/milestones/M02_visualization/PLAN.md section 2.3 and WP4.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import sys
import time

import pytest

import dlab

REPO = pathlib.Path(dlab.__file__).resolve().parents[2]
NOTEBOOKS = REPO / "notebooks"
DASHBOARD = NOTEBOOKS / "dlab_dashboard.ipynb"
TOUR = NOTEBOOKS / "dlab_tour.ipynb"

pytestmark = pytest.mark.skipif(not DASHBOARD.is_file(), reason="notebooks/ is not part of an installed dlab")


def test_committed_dashboard_is_clean():
    nb = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    assert nb["metadata"]["kernelspec"]["name"] == "python3"
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            assert "execution" not in cell.get("metadata", {})
    assert "widgets" not in nb["metadata"]


@pytest.fixture
def client_env(monkeypatch):
    for module in ("nbclient", "nbformat", "ipykernel", "ipywidgets", "matplotlib"):
        pytest.importorskip(module)
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")
    if sys.platform == "win32":
        old = asyncio.get_event_loop_policy()
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        yield
        asyncio.set_event_loop_policy(old)
    else:
        yield


def _execute(path: pathlib.Path):
    import nbformat
    from nbclient import NotebookClient

    nb = nbformat.read(str(path), as_version=4)
    probe = nbformat.v4.new_code_cell("import sys, dlab\nprint(dlab.__file__)")
    nb.cells.insert(0, probe)
    client = NotebookClient(nb, kernel_name="python3", timeout=300, allow_errors=False,
                            resources={"metadata": {"path": str(NOTEBOOKS)}})
    t0 = time.perf_counter()
    client.execute()
    seconds = time.perf_counter() - t0
    first = "".join(o.get("text", "") for o in nb.cells[0].outputs if o.get("output_type") == "stream").strip()
    assert pathlib.Path(first).resolve() == (REPO / "src" / "dlab" / "__init__.py").resolve(), (
        "the kernel imported a different dlab than this checkout")
    outputs = [o for c in nb.cells if c.cell_type == "code" for o in c.outputs]
    assert not [o for o in outputs if o.get("output_type") == "error"]
    return nb, outputs, seconds


@pytest.mark.slow
def test_dashboard_runs_headless(client_env):
    nb, outputs, seconds = _execute(DASHBOARD)
    text = "".join(o.get("text", "") for o in outputs if o.get("output_type") == "stream")
    assert "panels rendered without error" in text
    assert "Traceback" not in text
    assert seconds < 120, f"dashboard took {seconds:.0f} s headless (budget 120 s)"


@pytest.mark.slow
@pytest.mark.skipif(not TOUR.is_file(), reason="notebooks/ is not part of an installed dlab")
def test_tour_runs_headless(client_env):
    before = TOUR.read_bytes()
    nb, outputs, seconds = _execute(TOUR)
    assert seconds < 120, f"tour took {seconds:.0f} s headless (budget 120 s)"
    assert TOUR.read_bytes() == before, "executing the tour must not write it back"
