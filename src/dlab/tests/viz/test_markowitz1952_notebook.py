"""MV-G24 (notebook part): ``notebooks/markowitz1952.py`` runs headless and writes the five figures.

Contract FG2: the ``# %%`` script honours ``DLAB_FIGURE_DIR`` (here ``tmp_path``; never ``docs/``), never imports
``dlab.tests``, and has a ``MARKOWITZ1952_QUICK=1`` reduced mode. The quick smoke test runs the script in this
interpreter (``runpy``); the full run is a fresh interpreter under ``-W error::RuntimeWarning`` with a cp1252
console (``slow``). The printed corner table is compared with ``_p8_oracle.meanvar`` (never the code under test).
matplotlib is the [plot] extra: the module skips with "missing extra: matplotlib" without it; the notebook lives
at the repository root (``notebooks/``), so the tests skip when the source tree is not installed with it.

Sources: Phase 8 contract §0.3 FG2, §4.1 (notebooks/markowitz1952.py), §4.2 MV-G24, §13.3.
"""
from __future__ import annotations

import ast
import importlib.util
import os
import pathlib
import re
import runpy
import subprocess
import sys

import pytest

if importlib.util.find_spec("matplotlib") is None:
    pytest.skip("missing extra: matplotlib", allow_module_level=True)

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p8_oracle import meanvar as om  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "markowitz1952.py"
FIGURES = ("mv_fig1_cloud.png", "mv_fig2_geometry_inside.png", "mv_fig3_geometry_outside.png",
           "mv_fig6_frontier.png", "mv_fig7_segment.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _check_outputs(stdout: str, out: pathlib.Path) -> None:
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        assert (out / name).read_bytes()[:8] == PNG_MAGIC
    rows = re.findall(r"^\s+(\d)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d. ]+)$", stdout, re.M)
    g = om.recompute_golden("MV-G8")
    assert len(rows) == len(g["corners_E"])
    assert_close([float(r[1]) for r in rows], g["corners_E"], atol=1e-6)
    assert_close([float(r[2]) for r in rows], g["corners_V"], atol=1e-8)
    assert "corners complete True" in stdout
    assert "path {1,2} -> {1,2,3} -> {2,3}" in stdout                       # Fig. 3 initial edge leg (MK-12)
    assert "regime inside" in stdout and "regime outside" in stdout


def test_notebook_imports_no_dlab_tests():
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    mods = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in mods if m.startswith("dlab.tests")]
    assert "DLAB_FIGURE_DIR" in NOTEBOOK.read_text(encoding="utf-8")


def test_quick_mode_in_process(tmp_path, monkeypatch, capsys):
    import matplotlib.pyplot as plt

    monkeypatch.setenv("DLAB_FIGURE_DIR", str(tmp_path))
    monkeypatch.setenv("MARKOWITZ1952_QUICK", "1")
    runpy.run_path(str(NOTEBOOK), run_name="__main__")
    plt.close("all")
    stdout = capsys.readouterr().out
    assert "quick mode: True" in stdout
    _check_outputs(stdout, tmp_path)


@pytest.mark.slow
def test_full_run_headless(tmp_path):
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(tmp_path), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    env.pop("MARKOWITZ1952_QUICK", None)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(tmp_path),
                         capture_output=True, timeout=900, env=env)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    stdout = res.stdout.decode("utf-8").replace("\r\n", "\n")
    assert "quick mode: False" in stdout and "draws 6000" in stdout
    _check_outputs(stdout, tmp_path)
