"""The Phase 8 notebook ``notebooks/relationship_graph.py`` runs headless and regenerates the Track D figures.

Contract §9.1, FG2: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")`` on a cp1252 console (it
switches stdout to UTF-8) and ``-W error::RuntimeWarning``, writes ``dg_graph.png``, ``dg_d5.png``,
``dg_d5_otm.png`` and ``dg_dashboard.png`` into ``$DLAB_FIGURE_DIR`` (``tmp_path``; never ``docs/``), every file
name starting with ``dg_`` and differing from the Phase 6 ``distributions_lab.py`` names, and never deletes a
file already in the directory (the directory is shared with the P6 notebook). The printed numbers are compared
with ``dlab.tests._p8_oracle.dgraph`` computed in this test: the A10 table (44 verdicts; the KS statistics equal
the oracle's statement on the documented child stream ``default_rng(seed).spawn(44)``), the limit ladders, the
edge-39 negative control, the D5 envelope × N and slopes. The notebook never imports ``dlab.tests``.

The non-slow run uses ``DLAB_RELATIONSHIP_GRAPH_QUICK=1`` (KS n 2e4, reduced D5 windows and dashboard grids;
about 10-15 s, a second interpreter, as the P6 notebook tests); the full run (KS n 1e5, D5 windows to N = 400) is
``slow``. Skips when matplotlib (the [plot] extra) or the notebook is absent.

Sources: Phase 8 interface contract §0.3 DG2, DG3, FG2, §9.1, §9.2 (DG-G2, DG-G4, DG-G5, DG-G7, DG-G12);
SPEC_GREEKS §4.1, §4.5, §6 A10, §8 Phase 4; ERRATA GV-31, GV-32, GV-33.
"""
from __future__ import annotations

import ast
import math
import os
import pathlib
import re
import subprocess
import sys
import time

import numpy as np
import pytest

try:
    import matplotlib  # noqa: F401
except ImportError:                                    # the [plot] extra
    pytest.skip("missing extra: matplotlib", allow_module_level=True)

from dlab.tests._helpers import assert_close, loglog_slope  # noqa: E402
from dlab.tests._p8_oracle import dgraph as O  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "relationship_graph.py"
FIGURES = ("dg_graph.png", "dg_d5.png", "dg_d5_otm.png", "dg_dashboard.png")
P6_FIGURES = ("D1_densities.png", "D1_densities_log.png", "D2_price_diff.png", "D3_smiles.png",
              "D4_greek_profiles.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
SEED = 20261129
SIZES = {"quick": {"n": 20_000, "atm": (10, 20, 40), "otm": (25, 50, 100)},
         "full": {"n": 100_000, "atm": (25, 50, 100, 200), "otm": (50, 100, 200, 400)}}

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, quick: bool) -> tuple[str, float]:
    (out / "keep_me.txt").write_text("a file the notebook must not delete", encoding="utf-8")
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg",
                "DLAB_RELATIONSHIP_GRAPH_QUICK": "1" if quick else "0"})
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=900, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), seconds


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    out = tmp_path_factory.mktemp("relationship_graph_quick")
    text, seconds = _run(out, quick=True)
    return text, out, seconds


def _check_files(out: pathlib.Path) -> None:
    for name in FIGURES:
        assert name.startswith("dg_") and name not in P6_FIGURES
        assert (out / name).read_bytes()[:8] == PNG_MAGIC, name
    assert (out / "keep_me.txt").is_file()                       # nothing deleted (shared directory)
    assert sorted(p.name for p in out.iterdir()) == sorted((*FIGURES, "keep_me.txt"))


def _a10_rows(text: str) -> dict[int, tuple[str, float, float, str]]:
    rows = {}
    for m in re.finditer(rf"^\s*(\d+)\s+(\w+)\s+(ks|exact_pmf|exact_limit)\s+({NUM})\s+({NUM})?\s+(pass|FAIL)", text,
                         re.M):
        rows[int(m.group(1))] = (m.group(3), float(m.group(4)), float(m.group(5) or "nan"), m.group(6))
    return rows


def _check_a10(text: str, n: int) -> None:
    rows = _a10_rows(text)
    assert sorted(rows) == list(range(1, 45))
    assert all(r[3] == "pass" for r in rows.values())
    assert "passed 44 / 44; KS statements 28" in text
    children = np.random.default_rng(SEED).spawn(44)
    for eid in O.KS_EDGES:
        if eid == 26:
            continue                                             # reported statement = lowest p of 26a / 26b
        D, p = O.ks_statement(str(eid), n, children[eid - 1])
        assert_close(rows[eid][1], D, rtol=2e-4)                 # printed to 5 significant digits
        assert rows[eid][0] == "ks" and p > 1e-3 / 28
    for eid in O.DISCRETE_EXACT_EDGES:
        assert rows[eid][0] == "exact_pmf" and rows[eid][1] <= 1e-14
    for eid in O.LIMIT_EDGES:
        m = re.search(rf"^edge\s+{eid}: ({NUM}), ({NUM}), ({NUM})", text, re.M)
        assert m, eid
        ref = O.limit_distances(eid, refine=True) if eid in (20, 21, 24, 29) else O.limit_distances(eid)
        assert_close([float(x) for x in m.groups()], ref, rtol=1e-6)
    m = re.search(rf"printed e\^\(−λX\): D ({NUM}), p ({NUM}) \(fail\); exact distance ({NUM})", text)
    assert m and abs(float(m.group(1)) - 0.47247) < 0.01
    assert_close(float(m.group(3)), O.edge39_printed_distance(2.0), rtol=1e-6)


def _check_d5(text: str, atm_N, otm_N) -> None:
    m = re.search(r"envelope × N: (.*)$", text, re.M)
    got = [float(x) for x in m.group(1).split(",")]
    assert_close(got, [N * O.crr_envelope(O.D5_ATM, N) for N in atm_N], atol=6e-5)
    m = re.search(rf"envelope slope ({NUM}); Leisen-Reimer slope ({NUM})", text)
    ref = loglog_slope(otm_N, [O.crr_envelope(O.D5_OTM, N) for N in otm_N])
    assert_close(float(m.group(1)), ref, atol=6e-5)
    assert -1.15 <= float(m.group(1)) <= -0.85 and -2.15 <= float(m.group(2)) <= -1.85
    assert "GV-33" in text


def test_quick_run_writes_the_dg_figures_only(quick):
    _, out, _ = quick
    _check_files(out)


def test_quick_run_a10_table_against_the_oracle(quick):
    _check_a10(quick[0], SIZES["quick"]["n"])


def test_quick_run_d5_against_the_oracle(quick):
    _check_d5(quick[0], SIZES["quick"]["atm"], SIZES["quick"]["otm"])


def test_quick_run_dashboard_section(quick):
    text = quick[0]
    for panel in ("graph", "density", "price_diff", "smile", "greeks", "d5"):
        assert re.search(rf"^panel {panel}: ", text, re.M), panel
    assert "panel graph: cause" in text and "labels measure-free" in text
    m = re.search(r"done in ({NUM}) s".replace("{NUM}", NUM), text)
    assert m and float(m.group(1)) < 300.0
    print(f"relationship_graph quick run {quick[2]:.1f} s")


def test_notebook_never_imports_dlab_tests_and_is_headless():
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    mods += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [m for m in mods if m.startswith("dlab.tests")]
    assert 'matplotlib.use("Agg")' in NOTEBOOK.read_text(encoding="utf-8")


@pytest.mark.slow
def test_full_run(tmp_path):
    text, seconds = _run(tmp_path, quick=False)
    _check_files(tmp_path)
    _check_a10(text, SIZES["full"]["n"])
    _check_d5(text, SIZES["full"]["atm"], SIZES["full"]["otm"])
    assert math.isfinite(seconds)
    print(f"relationship_graph full run {seconds:.1f} s")
