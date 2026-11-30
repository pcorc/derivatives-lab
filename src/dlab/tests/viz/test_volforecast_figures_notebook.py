"""The Phase 8 notebook ``notebooks/volforecast_figures.py`` runs headless and regenerates V1-V4 and the dashboard.

Contract §9.1, FG2: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")`` on a cp1252 console and
``-W error::RuntimeWarning``, writes ``vf_paths.png``, ``vf_term_structure.png``, ``vf_nic.png``,
``vf_forecast_value.png`` and ``vf_dashboard.png`` into ``$DLAB_FIGURE_DIR`` (``tmp_path``), every name starting
with ``vf_`` (the directory is shared with the P6 ``volforecast_lab.py``, which writes ``volforecast_lab.txt``)
and never deletes a file already there. Printed numbers are compared with ``dlab.tests._p8_oracle.dgraph``
computed in this test: the V2 GARCH term structure and half-life (DG-G9), the GJR news-impact curve (DG-G10),
the V4 bridge table (DG-G11) including the GJR row (oracle long-run variance and persistence). The notebook never
imports ``dlab.tests``.

The non-slow run uses ``DLAB_VOLFORECAST_FIGURES_QUICK=1`` (n 500, horizon 63; a second interpreter of a few
seconds, as the P6 notebook tests); the full run (n 2000, horizon 252) is ``slow``. Skips when matplotlib (the
[plot] extra) or the notebook is absent.

Sources: Phase 8 interface contract §0.3 DG4, FG2, §9.1, §9.2 (DG-G9 … DG-G12); SPEC_GREEKS §3.9, §4.5 V1-V4;
ERRATA GV-07, GV-15, GV-23.
"""
from __future__ import annotations

import ast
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

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p8_oracle import dgraph as O  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "volforecast_figures.py"
FIGURES = ("vf_paths.png", "vf_term_structure.png", "vf_nic.png", "vf_forecast_value.png", "vf_dashboard.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
G9 = {"omega": 1e-6, "alpha": 0.08, "beta": 0.90}
G10 = {"omega": 1e-6, "alpha": 0.03, "gamma": 0.09, "beta": 0.90}

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, quick: bool) -> tuple[str, float]:
    (out / "volforecast_lab.txt").write_text("the P6 notebook's output must survive", encoding="utf-8")
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg",
                "DLAB_VOLFORECAST_FIGURES_QUICK": "1" if quick else "0"})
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
    out = tmp_path_factory.mktemp("volforecast_figures_quick")
    text, seconds = _run(out, quick=True)
    return text, out, seconds


def _check(text: str, out: pathlib.Path, horizon: int) -> None:
    for name in FIGURES:
        assert name.startswith("vf_") and (out / name).read_bytes()[:8] == PNG_MAGIC, name
    assert (out / "volforecast_lab.txt").is_file()
    assert sorted(p.name for p in out.iterdir()) == sorted((*FIGURES, "volforecast_lab.txt"))
    # V2 (DG-G9)
    m = re.search(rf"^garch11-normal: E σ²\(t\+h\) at h \[([\d, ]+)\]: (.*); long-run ({NUM}); half-life ({NUM})",
                  text, re.M)
    hs = [int(x) for x in m.group(1).split(",")]
    assert max(hs) <= horizon
    vals = [float(x) for x in m.group(2).split(",")]
    assert_close(vals, O.garch_expected_variance(np.array(hs), v1=2e-4, **G9), rtol=1e-9)
    assert_close(float(m.group(3)), O.garch_long_run_variance(**G9), rtol=1e-5)
    assert_close(float(m.group(4)), O.garch_half_life(G9["alpha"], G9["beta"]), rtol=1e-6)
    # V3 (DG-G10)
    m = re.search(rf"^gjr11-normal: NIC at ε [^:]*: (.*); baseline ({NUM}); asymmetry ({NUM})", text, re.M)
    assert_close([float(x) for x in m.group(1).split(",")], O.gjr_nic((-0.02, -0.01, 0.0, 0.01, 0.02), **G10),
                 rtol=1e-6)
    assert_close(float(m.group(2)), O.gjr_long_run_variance(**G10), rtol=1e-6)
    assert_close(float(m.group(3)), 4.0, rtol=1e-6)
    # V4 (DG-G11)
    g11 = O.recompute_golden("DG-G11")
    T, n = 30.0 / 365.0, 22
    vbar, P = O.gjr_long_run_variance(**G10), G10["alpha"] + 0.5 * G10["gamma"] + G10["beta"]
    tv_gjr = float(np.sum(vbar + P ** (np.arange(n)) * (2e-4 - vbar)))
    ref = {"garch11-normal": g11["garch"], "ewma": g11["ewma"], "constant": g11["const"],
           "gjr11-normal": {"tv": tv_gjr, "sigma_bs": O.bridge_sigma(tv_gjr, T),
                            "call": O.bridge_call(tv_gjr, T, 100.0, 100.0, 0.04, 0.01),
                            "sigma_a_annualized": O.a_annualized_sigma(tv_gjr, n),
                            "call_a_annualized": O.bs_price(100.0, 100.0, T, 0.04, O.a_annualized_sigma(tv_gjr, n),
                                                            0.01)}}
    for mid, r in ref.items():
        m = re.search(rf"^{re.escape(mid)}\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})", text, re.M)
        assert m, mid
        got = [float(x) for x in m.groups()[:5]]
        assert_close(got, [r["tv"], r["sigma_bs"], r["call"], r["sigma_a_annualized"], r["call_a_annualized"]],
                     rtol=1e-8, atol=1e-12)
    for panel in ("paths", "term", "nic", "value"):
        assert re.search(rf"^panel {panel}: ", text, re.M), panel


def test_quick_run(quick):
    text, out, seconds = quick
    _check(text, out, horizon=63)
    print(f"volforecast_figures quick run {seconds:.1f} s")


def test_notebook_never_imports_dlab_tests_and_is_headless():
    src = NOTEBOOK.read_text(encoding="utf-8")
    tree = ast.parse(src)
    mods = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    mods += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [m for m in mods if m.startswith("dlab.tests")]
    assert 'matplotlib.use("Agg")' in src


@pytest.mark.slow
def test_full_run(tmp_path):
    text, seconds = _run(tmp_path, quick=False)
    _check(text, tmp_path, horizon=252)
    print(f"volforecast_figures full run {seconds:.1f} s")
