"""The Phase 8 notebook ``notebooks/statarb_lab.py`` runs headless and writes the five statarb figures.

Contract §0.3 FG2, §6.1: the seeded ``# %%`` script runs from a clean interpreter with ``matplotlib.use("Agg")`` on a
cp1252 console (it switches stdout to UTF-8) under ``-W error::RuntimeWarning``, writes ``sa_f1_scree.png`` …
``sa_f5_hedge_tracking.png`` into ``$DLAB_FIGURE_DIR`` (here a scratch ``tmp_path``; never ``docs/``) and never
imports ``dlab.tests``. ``STATARB_QUICK=1`` is the reduced non-slow smoke run; the full run is ``slow``.

Printed numbers are compared with ``_p8_oracle.statarb`` values computed in this test (never with the code under
test): the cointegration gate on the oracle's level-100 pair and independent walks (same recipes and seeds as the
notebook), the EC7 β and the SA1 half-life against the frozen legacy arithmetic, the drifting-β tracking RMSEs
against the oracle's loop Kalman filter, frozen legacy rolling OLS and static OLS on the oracle's drifting pair, the
MP edge against the closed form, and the OU recovery against the ``linregress`` oracle on the same exact path.

The notebook lives at the repository root (``notebooks/``), which is not packaged: the tests skip when the source
tree is absent. matplotlib is the [plot] extra (``pytest.importorskip``).

Sources: Phase 8 interface contract §0.3 FG1, FG2, §6.1 (notebooks/statarb_lab.py), §6.2 SA-G15, SA-G19, §13.3;
ERRATA MS-39, MS-40.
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

matplotlib = pytest.importorskip("matplotlib")         # the [plot] extra

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p8_oracle import statarb as O  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "statarb_lab.py"
FIGURES = ("sa_f1_scree.png", "sa_f2_mp_histogram.png", "sa_f3_s_score.png", "sa_f4_ou_recovery.png",
           "sa_f5_hedge_tracking.png")
HEADERS = ("1. Correlation PCA and MP factor count", "2. Eigenportfolios and residuals", "3. Rolling s-score and bands",
           "4. OU recovery", "5. Cointegration gate", "6. Hedge tracking")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?(?:\d*\.?\d+(?:[eE][-+]?\d+)?|inf|nan)"

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, quick: bool):
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    env["STATARB_QUICK"] = "1" if quick else ""
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=900, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), res.stderr.decode("utf-8", "replace"), out, seconds


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("statarb_quick"), quick=True)


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def _check_outputs(run) -> None:
    stdout, stderr, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    assert str(out) in stdout
    assert "Warning" not in stderr, stderr[-2000:]
    pos = [stdout.find(h) for h in HEADERS]
    assert all(p >= 0 for p in pos) and pos == sorted(pos), dict(zip(HEADERS, pos))


def _check_numbers(stdout: str, quick_mode: bool) -> None:
    # 1. MP edge and the planted count
    T1, N1 = (300, 40) if quick_mode else (500, 100)
    m = _search(rf"^panel T {T1}, N {N1}: q = ({NUM}), lambda\+ = ({NUM}), k = (\d+)$", stdout)
    assert_close(float(m.group(2)), O.mp_edges(N1 / T1)[1], rtol=1e-8)
    assert int(m.group(3)) == 3
    assert_close(float(_search(rf"^trace = ({NUM})", stdout).group(1)), float(N1), rtol=1e-9)
    # 3. AL identity X_last = 0
    assert float(_search(rf"^max \|X_last\| ({NUM})", stdout).group(1)) < 1e-12
    # 4. OU recovery on the notebook's exact path (oracle recipe: simulate_ou_exact)
    n4 = 5000 if quick_mode else 20000
    ref = O.ou_from_ar1(O.simulate_ou_exact(n4, 25.2, 0.02, 0.5, 20261129))
    m = _search(rf"^exact OU n {n4}: b ({NUM}) \(true ({NUM})\), kappa ({NUM}), m ({NUM}), sigma ({NUM})", stdout)
    assert_close(float(m.group(1)), ref["b"], rtol=1e-8)
    assert_close(float(m.group(2)), math.exp(-25.2 / 252), rtol=1e-8)
    assert_close(float(m.group(3)), ref["kappa"], rtol=1e-5)
    for kappa in (8.4, 25.2, 63):
        m = _search(rf"^window 60, kappa {kappa:g}: mean bias ({NUM}) \(Kendall ({NUM})\)", stdout)
        b = math.exp(-kappa / 252)
        assert_close(float(m.group(2)), O.kendall_bias(b, 60), atol=6e-5)
        assert float(m.group(1)) < 0.0                                       # biased down (MS-39)
    # 5. gate, EC7 beta and SA1 half-life (oracle fixtures = the notebook's recipes)
    for name, fx, tradeable in (("cointegrated", O.coint_level100_fixture, True), ("walks", O.walks_fixture, False)):
        y, x = fx()
        g = O.eg_gate_reference(y, x)
        m = _search(rf"^{name}: tradeable (True|False), stat ({NUM}), pvalue ({NUM}), lag (\d+); beta ({NUM}), "
                    rf"half-life ({NUM}) bars", stdout)
        assert m.group(1) == str(tradeable) == str(g["tradeable"])
        assert_close(float(m.group(2)), g["stat"], rtol=1e-6)
        assert int(m.group(4)) == g["usedlag"]
        leg = O.legacy_ols_hedge_ratio(y, x)
        assert_close(float(m.group(5)), leg["beta"], rtol=1e-8)
        hl = O.half_life_sa1(leg["residuals"])
        if math.isinf(hl):
            assert m.group(6) == "inf"
        else:
            assert_close(float(m.group(6)), hl, rtol=1e-6)
    # 6. tracking RMSEs on the oracle's drifting pair
    y, x, beta = O.drifting_beta_pair()
    m = _search(rf"^RMSE kalman ({NUM}), rolling_ols ({NUM}), static_ols ({NUM}) \(t >= 60\)", stdout)
    want = (O.tracking_rmse(O.kalman_loop(y, x, q_scale=1e-5, n_init=60)["beta"], beta, 60),
            O.tracking_rmse(O.legacy_rolling_ols(y, x, 60)["beta"], beta, 60),
            O.tracking_rmse(O.legacy_ols_hedge_ratio(y, x)["beta"], beta, 60))
    got = [float(m.group(i)) for i in (1, 2, 3)]
    assert_close(got, want, rtol=1e-7)
    assert got[0] < got[1] < got[2]


def test_quick_run_writes_the_figures(quick):
    _check_outputs(quick)


def test_quick_run_numbers_against_the_oracle(quick):
    _check_numbers(quick[0], quick_mode=True)


def test_quick_run_time(quick):
    print(f"statarb_lab quick run {quick[3]:.1f} s")
    assert quick[3] < 240.0


@pytest.mark.slow
def test_full_run(tmp_path):
    run = _run(tmp_path, quick=False)
    _check_outputs(run)
    _check_numbers(run[0], quick_mode=False)
    print(f"statarb_lab full run {run[3]:.1f} s")


def test_notebook_never_imports_dlab_tests_and_is_headless():
    text = NOTEBOOK.read_text(encoding="utf-8")
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert 'matplotlib.use("Agg")' in text and "DLAB_FIGURE_DIR" in text and "STATARB_QUICK" in text
    assert "rmtree" not in text and "unlink" not in text            # never clears a figure directory (FG2)
    assert np is not None
