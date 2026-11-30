"""The Phase 8 notebook ``notebooks/heston1993.py`` runs headless and writes the four Heston (1993) figures (H93-G14).

Contract §5.1, §5.2 H93-G14, FG2: the ``# %%`` script runs from a clean interpreter with ``matplotlib.use("Agg")`` on
a cp1252 console (it switches stdout to UTF-8) under ``-W error::RuntimeWarning``, writes exactly the four ``h93_``
figures into ``$DLAB_FIGURE_DIR`` (a scratch ``tmp_path``; never ``docs/``), prints the six caption strings
("7.10", "7.04", "7.07", "2.83", "2.81", "2.82"), the 12.82 → 2.82 note and the negative control, and never
imports ``dlab.tests``. Printed numbers are compared with ``_p8_oracle.heston93`` values computed here.

The non-slow run uses ``DLAB_HESTON1993_QUICK=1`` (coarser z and S grids; a second interpreter of a few seconds);
the full run is ``slow``. The notebook lives at the repository root (``notebooks/``), which is not packaged: the
tests skip when the source tree is absent. matplotlib is the [plot] extra (``pytest.importorskip``).

Sources: Phase 8 interface contract §5.1, §5.2 H93-G7, H93-G9, H93-G11, H93-G14, FG2; ERRATA HP-05, HP-06.
"""
from __future__ import annotations

import ast
import os
import pathlib
import re
import subprocess
import sys
import time

import pytest

matplotlib = pytest.importorskip("matplotlib")         # the [plot] extra

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p8_oracle import heston93 as O  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "heston1993.py"
FIGURES = ("h93_fig1_densities_rho.png", "h93_fig2_price_diff_rho.png", "h93_fig3_densities_xi.png",
           "h93_fig4_price_diff_xi.png")
HEADERS = ("1. Table 1", "2. Cumulants", "3. Caption anchors", "4. Fig 1", "5. Fig 2", "6. Fig 3", "7. Fig 4")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, quick: bool):
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg",
                "DLAB_HESTON1993_QUICK": "1" if quick else "0"})
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=900, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), res.stderr.decode("utf-8", "replace"), out, seconds


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("heston1993_quick"), quick=True)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("heston1993_full"), quick=False)


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def _check(run) -> None:
    stdout, stderr, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        assert (out / name).read_bytes()[:8] == PNG_MAGIC and (out / name).stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    assert str(out) in stdout                              # never docs/ when the variable is set
    assert "Warning" not in stderr, stderr[-2000:]
    pos = [stdout.find(h) for h in HEADERS]
    assert all(p >= 0 for p in pos) and pos == sorted(pos), dict(zip(HEADERS, pos))
    for s in ("7.10", "7.04", "7.07", "2.83", "2.81", "2.82"):
        assert f'"{s}"' in stdout, s
    assert "12.82" in stdout and "read as 2.82" in stdout
    neg = float(_search(rf"negative control: BS ATM at 7\.10% read as an annual vol = ({NUM})", stdout).group(1))
    assert_close(neg, O.negative_control(), rtol=1e-6)
    for case in O.ANCHOR_CASES:
        m = _search(rf"^Fig \d {re.escape(case)}\s*: sd ({NUM})% .*?BS ATM ({NUM}) .*?Heston ATM ({NUM})$", stdout)
        ref = O.anchors(case)
        assert abs(float(m.group(1)) - ref["sd_percent"]) <= 5e-5
        assert_close([float(m.group(2)), float(m.group(3))], [ref["bs_matched_atm"], ref["heston_atm"]], rtol=2e-6)
    for case in ("rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4"):
        m = _search(rf"^{re.escape(case)}\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s+\(ok\)$", stdout)
        k = O.cumulants(O.MARKET["T"], O.case_params(case))
        assert_close([float(m.group(i)) for i in (1, 2)], k[:2], rtol=1e-6)


def test_quick_run_writes_the_four_figures_and_prints_the_anchors(quick):
    _check(quick)
    assert "quick mode: True" in quick[0]


def test_quick_run_fig2_and_fig4_extremes_against_the_oracle(quick):
    """The quick run uses a spot step of 1.0: the oracle features are computed on that grid."""
    stdout = quick[0]
    grid = tuple(70.0 + i for i in range(71))
    for case in ("rho-0.5", "rho+0.5"):
        m = _search(rf"^{re.escape(case)}\s*: min ({NUM}) at S ({NUM}), max ({NUM}) at S ({NUM}), ATM ({NUM})", stdout)
        ref = O.curve_features(O.diff_curve(case, grid), grid)
        assert_close([float(m.group(i)) for i in (1, 3, 5)], [ref["min"], ref["max"], ref["atm"]], atol=2e-6)
        assert (float(m.group(2)), float(m.group(4))) == (ref["argmin_S"], ref["argmax_S"])
    for case in ("rho0", "xi0.2"):
        m = _search(rf"^{re.escape(case)}\s+\(matched sd 7\.07%\): min ({NUM}) at S 100", stdout)
        assert_close(float(m.group(1)), O.GOLDENS["H93-G11"].values[case]["min"], atol=2e-6)


@pytest.mark.slow
def test_full_run(full):
    _check(full)
    stdout = full[0]
    assert "quick mode: False" in stdout
    for case in ("rho-0.5", "rho+0.5"):
        ref = O.GOLDENS["H93-G9"].values[case]
        m = _search(rf"^{re.escape(case)}\s*: min ({NUM}) at S ({NUM}), max ({NUM}) at S ({NUM})", stdout)
        assert (float(m.group(2)), float(m.group(4))) == (ref["argmin_S"], ref["argmax_S"])   # exact on the .5 grid
    for case in O.FIG1_CASES:
        m = _search(rf"^{re.escape(case)}\s*: mean .*left ({NUM}) / right ({NUM})$", stdout)
        assert_close([float(m.group(1)), float(m.group(2))], O.GOLDENS["H93-G8"].values[case]["tail_left_right"],
                     rtol=1e-4)
    print(f"heston1993 notebook full runtime {full[3]:.1f} s")
    assert full[3] < 600.0


def test_notebook_never_imports_dlab_tests_and_is_headless():
    text = NOTEBOOK.read_text(encoding="utf-8")
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert 'matplotlib.use("Agg")' in text and "DLAB_FIGURE_DIR" in text and "DLAB_HESTON1993_QUICK" in text
