"""The Phase 5 notebook ``notebooks/merton1973.py`` runs headless and regenerates Figures 1-4.

Contract §10: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")`` on a cp1252
console (it switches stdout to UTF-8), writes ``me73_f1_warrant_bounds.png`` …
``me73_f4_down_and_out.png`` into ``$DLAB_FIGURE_DIR`` (``tmp_path``; never ``docs/``) and prints
each figure's caption and key numbers. The printed numbers are compared with the ``_p5_oracle``
constants (GV-ME-05, GV-ME-07-09, GV-ME-10-13; rtol 1e-10 where printed to 12 digits) and with
the oracle's own CRR boundary capture at the notebook's 500 steps; never with the code under
test. The notebook never imports ``dlab.tests``.

One run of about 15 s, so the module is marked slow; the notebook is outside the package: skip
when absent; matplotlib is the [plot] extra: skip without it.

Sources: Phase 5 interface contract §10, §7.4; SPEC_MERTON_1973 §4, §8 Phase 4;
specs/COMPONENT_CATALOG.md ME.C20; ERRATA ME-01, ME-04, ME-12.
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

from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

matplotlib = pytest.importorskip("matplotlib")

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "merton1973.py"
FIGURES = ("me73_f1_warrant_bounds.png", "me73_f2_constant_dividend.png",
           "me73_f3_american_put.png", "me73_f4_down_and_out.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?[\d,]*\.?\d+(?:[eE][-+]?\d+)?"

pytestmark = [pytest.mark.skipif(not NOTEBOOK.is_file(),
                                 reason="notebooks/ is not part of an installed dlab"),
              pytest.mark.slow]


def _f(s: str) -> float:
    return float(s.replace(",", ""))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("merton1973_figures")
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, str(NOTEBOOK)], cwd=str(out), capture_output=True,
                         timeout=900, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), out, seconds


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def test_notebook_writes_the_four_figures(run):
    stdout, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    heads = ["1. Figure 1", "2. Figure 2", "3. Figure 3", "4. Figure 4"]
    pos = [stdout.find(h) for h in heads]
    assert all(p >= 0 for p in pos) and pos == sorted(pos)


def test_figure2_numbers_equal_gv_me_07(run):
    stdout = run[0]
    g = O.GOLDENS["GV-ME-07-09"].values
    for s in (20.0, 50.0, 100.0, 200.0, 400.0):
        m = _search(rf"^W\({s:g}\) = ({NUM})$", stdout)
        assert_close(_f(m.group(1)), g["W"][s], rtol=1e-10)
    m = _search(rf"W\(400\) − \(400 − d/r\) = ({NUM})", stdout)
    assert_close(_f(m.group(1)), g["W400_minus_340"], rtol=1e-10)


def test_figure3_numbers_equal_gv_me_05_and_the_oracle_crr(run):
    stdout = run[0]
    g = O.GOLDENS["GV-ME-05,05b"].values
    m = _search(rf"C\* = ({NUM}); Eq. 52 G\(E\) = ({NUM}); slope at C\* ({NUM})", stdout)
    assert_close(_f(m.group(1)), g["C_star"], rtol=1e-10)
    assert_close(_f(m.group(2)), g["G"], rtol=1e-10)
    assert_close(_f(m.group(3)), -1.0, rtol=1e-10)
    stars = {}
    for t in (1.0, 10.0):
        row = _search(rf"τ {t:g} y \(CRR 500 steps\): G\(E\) = ({NUM}); boundary S\* ({NUM}) at τ "
                      rf"({NUM}) \(step (\d+),", stdout)
        price, curve = O.crr(100.0, 100.0, t, 0.05, 0.3, 0.0, "put", american=True, n=500,
                             boundary=True)
        bv = curve["boundary_at_valuation"]
        assert_close(_f(row.group(1)), price, rtol=1e-8)
        assert_close(_f(row.group(2)), bv["S_star"], rtol=1e-8)
        assert_close(_f(row.group(3)), bv["tau"], rtol=1e-6)
        assert int(row.group(4)) == bv["step"]
        stars[t] = _f(row.group(2))
    assert stars[10.0] < stars[1.0]
    assert "engine-dependent" in stdout and "not replicable from closed forms" in stdout


def test_figure4_value_equals_gv_me_13(run):
    stdout = run[0]
    g = O.GOLDENS["GV-ME-10-13"].values
    m = _search(rf"f\(bE = 70\) = 0; f\(E\) = ({NUM});", stdout)
    assert_close(_f(m.group(1)), g["eq57"][(0.7, 100.0)], rtol=1e-12)


def test_notebook_never_imports_dlab_tests():
    text = NOTEBOOK.read_text(encoding="utf-8")
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert 'matplotlib.use("Agg")' in text


def test_notebook_runtime_is_reported(run):
    print(f"merton1973 notebook runtime {run[2]:.1f} s")
    assert run[2] < 600.0
