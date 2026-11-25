"""The Phase 5 notebook ``notebooks/bs1973.py`` runs headless and regenerates the BS-73 outputs.

Contract §10: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")`` on a cp1252
console (it switches stdout to UTF-8) and writes ``bs73_f1_option_value.png``,
``bs73_hedging_illustration.txt`` and ``bs73_hedging_convergence.png`` into ``$DLAB_FIGURE_DIR``
(``tmp_path``; never ``docs/``). Printed numbers are compared with the ``_p5_oracle`` constants
"BS-figure" and "BS-hedge" (rtol 1e-8; ten printed digits) and the oracle's Derman-Kamal
reference; the discrete-hedge slopes are 0.5 ± 0.1 per μ (MC values are documentation, never
pinned). The written table equals the printed one. The notebook never imports ``dlab.tests``.

One run of about 50 s (the default discrete-hedge study: 3 μ × 20,000 nested paths × n 8 … 512),
so the module is marked slow; the notebook is outside the package: skip when absent; matplotlib
is the [plot] extra: skip without it.

Sources: Phase 5 interface contract §10 (C6-C8), §5.2; SPEC_black_scholes_1973 v1 §4.1-§4.2,
v2 §4.1-§4.2, §6.5; specs/COMPONENT_CATALOG.md BS.C17, BS.C18; ERRATA BS-07, BS-16, BS-20,
BS-24.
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

import pytest

from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

matplotlib = pytest.importorskip("matplotlib")

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "bs1973.py"
OUTPUTS = ("bs73_f1_option_value.png", "bs73_hedging_illustration.txt",
           "bs73_hedging_convergence.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?[\d,]*\.?\d+(?:[eE][-+]?\d+)?"
FIG = O.GOLDENS["BS-figure"].values
HEDGE = O.GOLDENS["BS-hedge"].values

pytestmark = [pytest.mark.skipif(not NOTEBOOK.is_file(),
                                 reason="notebooks/ is not part of an installed dlab"),
              pytest.mark.slow]


def _f(s: str) -> float:
    return float(s.replace(",", ""))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("bs1973_outputs")
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, str(NOTEBOOK)], cwd=str(out), capture_output=True,
                         timeout=1200, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), out, seconds


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def test_notebook_writes_its_outputs(run):
    stdout, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(OUTPUTS)
    for name in OUTPUTS:
        assert f"wrote {name}" in stdout
        if name.endswith(".png"):
            p = out / name
            assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
    table = (out / "bs73_hedging_illustration.txt").read_text(encoding="utf-8").rstrip("\n")
    assert table in stdout and "ERRATA BS-24" in table
    heads = ["1. Figure 1", "2. Hedging illustration", "3. Discrete-hedge study"]
    pos = [stdout.find(h) for h in heads]
    assert all(p >= 0 for p in pos) and pos == sorted(pos)


def test_figure1_values_equal_the_goldens(run):
    """C6 at S 10/15/20/25/30/40 (ten decimals printed: rtol 1e-8 with an absolute 5e-11 for the
    tiny T 0.25, S 10 cell) and the tighter-bound offsets."""
    stdout = run[0]
    for T in (1.5, 0.75, 0.25):
        m = _search(rf"^T {T:g} y: C\(S = 10, 15, 20, 25, 30, 40\) = (.*)$", stdout)
        vals = [_f(x) for x in m.group(1).split(" / ")]
        assert_close(vals, FIG[T], rtol=1e-8, atol=5e-11)
    m = _search(r"tighter-bound offsets K\(1 − e\^\(−rT\)\): (.*)$", stdout)
    assert_close([_f(x) for x in m.group(1).split(" / ")], FIG["tighter_offsets"], rtol=1e-8)


def test_hedging_table_numbers_equal_the_goldens(run):
    stdout = run[0]
    assert_close(_f(_search(rf"σ ({NUM}) \(Δ = ½", stdout).group(1)), HEDGE["sigma"], rtol=1e-9)
    assert_close(_f(_search(rf"; C ({NUM});", stdout).group(1)), HEDGE["C"], rtol=1e-8)
    assert_close(_f(_search(rf"; Γ ({NUM})$", stdout).group(1)), HEDGE["gamma"], rtol=1e-8)
    assert_close(_f(_search(rf"equity S − 2C = ({NUM})", stdout).group(1)), HEDGE["equity"],
                 rtol=1e-8)
    for move in (5.0, -5.0, 1.0, -1.0):
        m = _search(re.escape(f"dS {move:+g}") + rf"\s+({NUM})\s+({NUM})\s+({NUM})", stdout)
        assert_close(_f(m.group(1)), HEDGE["instantaneous"][move], rtol=1e-8)
        assert_close(_f(m.group(3)), HEDGE["remainder"][move], rtol=1e-8)
    for dt, label in ((1 / 12, "1/12"), (1 / 52, "1/52"), (1 / 252, "1/252"), (1 / 2520, "1/2520")):
        m = _search(rf"dt {label}\s+({NUM})\s+({NUM})\s+({NUM})", stdout)
        assert_close([_f(m.group(2)), _f(m.group(3))], HEDGE["one_sd"][dt], rtol=1e-8)


def test_discrete_hedge_slopes_and_derman_kamal(run):
    stdout = run[0]
    for mu in ("-0.3", "+0", "+0.3"):
        m = _search(rf"μ {re.escape(mu)}: slope ({NUM});", stdout)
        assert abs(_f(m.group(1)) - 0.5) <= 0.1, mu
    m = _search(r"Derman-Kamal \[H\]: (.*) \(n = (.*)\)$", stdout)
    vals = [_f(x) for x in m.group(1).split(" / ")]
    ns = [int(x) for x in m.group(2).split(", ")]
    assert ns == [8, 16, 32, 64, 128, 256, 512]
    for v, n in zip(vals, ns):
        # the plotted reference is on the sd's basis (future value at T): PV oracle x e^{rT}
        assert_close(v, O.derman_kamal(100.0, 100.0, 0.25, 0.02, 0.0, 0.2, n) * math.exp(0.02 * 0.25),
                     rtol=5e-4)
    assert "BS-07" in stdout and "chosen" in stdout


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
    print(f"bs1973 notebook runtime {run[2]:.1f} s")
    assert run[2] < 900.0
