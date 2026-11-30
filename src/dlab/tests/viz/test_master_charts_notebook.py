"""The Phase 8 notebook ``notebooks/master_charts.py`` runs headless and writes the two MASTER Phase 4 charts.

Contract §5.1, §5.2 H93-G12, FG2: the ``# %%`` script runs from a clean interpreter (Agg, cp1252 console switched to
UTF-8, ``-W error::RuntimeWarning``), writes ``mc_se_ladder.png`` and ``mc_merton_smile.png`` into
``$DLAB_FIGURE_DIR`` (a scratch ``tmp_path``), prints the SE ladder and the Merton smile summary, and never imports
``dlab.tests``. The ladder prices are compared with the Black-Scholes value (``_p5_oracle.bs``) within Bonferroni
bands of their own SEs; the MS-38 orderings it prints are the robust ones (the combined / Δ+Γ VRF ratio is
printed, not asserted: one sample, a band around 1); the Merton smile summary follows MS-37 (convex near the money,
ATM skew sign = sign(μ_J) = −).

The non-slow run uses ``DLAB_MASTER_CHARTS_QUICK=1`` (10 000 paths; a second interpreter of a few seconds); the
full run (100 000 paths) is ``slow``. The tests skip when ``notebooks/`` is absent; matplotlib is the [plot] extra.

Sources: Phase 8 interface contract §5.1, §5.2 H93-G12, FG2; ERRATA MS-37, MS-38.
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

from dlab.tests import _p5_oracle as P5  # noqa: E402
from dlab.tests._helpers import bonferroni_z  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "master_charts.py"
FIGURES = ("mc_se_ladder.png", "mc_merton_smile.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
ESTIMATORS = ("plain", "antithetic", "delta_cv", "delta_gamma_cv", "combined")

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, quick: bool):
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg",
                "DLAB_MASTER_CHARTS_QUICK": "1" if quick else "0"})
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=900, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), res.stderr.decode("utf-8", "replace"), out, seconds


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("master_charts_quick"), quick=True)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("master_charts_full"), quick=False)


def _check(run) -> None:
    stdout, stderr, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        assert (out / name).read_bytes()[:8] == PNG_MAGIC and (out / name).stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    assert str(out) in stdout and "Warning" not in stderr, stderr[-2000:]
    # ladder prices: within Bonferroni bands of the Black-Scholes value (5 estimators x 3 strikes)
    z = bonferroni_z(15, 0.01)
    for e in ESTIMATORS:
        m = re.search(rf"^ladder {e}\s+(.*)$", stdout, re.M)
        assert m, e
        cells = re.findall(rf"K ({NUM}): ({NUM}) ± ({NUM}) \(VRF ({NUM}|[\d,]+\.\d)\)", m.group(1))
        assert len(cells) == 3, m.group(1)
        for K, p, s, _v in cells:
            bs = float(P5.bs(100.0, float(K), 1.0, 0.08, 0.25, 0.03, "call"))
            assert abs(float(p) - bs) <= z * float(s), (e, K, p, s, bs)
    assert "plain > antithetic (K 90, 100): True" in stdout
    assert "antithetic > delta_cv > delta_gamma_cv: True" in stdout
    for T in ("0.1", "0.25", "1"):
        m = re.search(rf"^T {T}: ATM skew ({NUM}) per unit x; convex near the money (\d+)/(\d+);", stdout, re.M)
        assert m, T
        assert float(m.group(1)) < 0.0                      # mu_J -0.1: negative skew (MS-37)
        assert m.group(2) == m.group(3) and int(m.group(3)) > 0
    m = re.search(r"^T 0.1: .*concave interior points (\d+)/(\d+)", stdout, re.M)
    assert m and int(m.group(1)) > 0                       # concave in the wings at short maturity (MS-37)


def test_quick_run(quick):
    _check(quick)
    assert "quick mode: True" in quick[0]


@pytest.mark.slow
def test_full_run(full):
    _check(full)
    assert "quick mode: False" in full[0]
    print(f"master_charts notebook full runtime {full[3]:.1f} s")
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
    assert 'matplotlib.use("Agg")' in text and "DLAB_FIGURE_DIR" in text and "DLAB_MASTER_CHARTS_QUICK" in text
