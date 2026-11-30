"""The Phase 5 notebook ``notebooks/variance_swaps.py`` runs headless and regenerates Figures 1-4.

Contract §10: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")`` on a console
that cannot encode σ (cp1252; the notebook switches stdout to UTF-8), writes
``vs_f1_payoff_convexity.png`` … ``vs_f4_replication_error.png`` into ``$DLAB_FIGURE_DIR`` (here
``tmp_path``; never ``docs/``) and prints, in order: the worked example of SPEC_variance_swaps §8
Phase 1 (G05 notional → G01 accrual → expiry payoff → G06 mark → the §4.6 payoff table), then the
key numbers of Figures 1-4, then (Phase 7, contract §10.1) builds Figure 5, the Jensen gap
``vs_f5_jensen_gap.png``, whose numbers are checked by ``viz/test_varswaps_f5_figure.py``. The printed numbers are compared with
the ``_p5_oracle`` constants (rtol 1e-8; never with the code under test). The notebook never
imports ``dlab.tests``.

One run of about 25 s (a second interpreter), so the module is marked slow. The notebook lives at
the repository root (``notebooks/``), which is not packaged: the tests skip when the source tree
is absent. matplotlib is the [plot] extra: the tests skip without it.

Sources: Phase 5 interface contract §10 (notebooks, worked example and figure rows), §4.6;
SPEC_variance_swaps §4, §8 Phases 1 and 4; specs/COMPONENT_CATALOG.md VS.C16; ERRATA VS-03,
VS-07, VS-11, VS-15.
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
NOTEBOOK = REPO / "notebooks" / "variance_swaps.py"
FIGURES = ("vs_f1_payoff_convexity.png", "vs_f2_strip_weights.png", "vs_f3_gamma_pnl.png",
           "vs_f4_replication_error.png",
           "vs_f5_jensen_gap.png")          # Phase 7 G10 (contract §10.1): F5 is produced
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?[\d,]*\.?\d+(?:[eE][-+]?\d+)?"

pytestmark = [pytest.mark.skipif(not NOTEBOOK.is_file(),
                                 reason="notebooks/ is not part of an installed dlab"),
              pytest.mark.slow]


def _f(s: str) -> float:
    return float(s.replace(",", ""))


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run the notebook once as a script on a cp1252 console; return (stdout, out dir, seconds)."""
    out = tmp_path_factory.mktemp("variance_swaps_figures")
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


def test_notebook_writes_the_four_figures_to_the_figure_dir(run):
    stdout, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    assert str(out) in stdout                              # never docs/ when the env var is set


def test_notebook_sections_are_in_order(run):
    stdout = run[0]
    heads = ["1. Worked example", "2. Figure 1", "3. Figure 2", "4. Figure 3", "5. Figure 4",
             "6. Figure 5"]
    pos = [stdout.find(h) for h in heads]
    assert all(p >= 0 for p in pos), dict(zip(heads, pos))
    assert pos == sorted(pos)
    assert "Phase 7" in stdout and "not produced" not in stdout     # Phase 7 G10: F5 is produced


def test_worked_example_numbers_equal_the_oracle(run):
    """Contract §10: N_var 2,500 (G05); accrual 504.0378029962 (G01); MTM 186,250 and
    181,651.471115 (G06); the expiry payoff and the §4.6 payoff / tangent / gap table."""
    stdout = run[0]
    g01, g05, g06 = (O.GOLDENS[k].values for k in ("G01-G03", "G05,G10", "G06,G07"))
    n_var = _f(_search(rf"N_var = N_vega / \(2K\) = ({NUM}) per var pt", stdout).group(1))
    assert_close(n_var, g05["notional_variance"], rtol=1e-8)
    m = _search(rf"realized variance \(A/N_exp\) = ({NUM}) var pts = ({NUM}) vol pts", stdout)
    assert_close(_f(m.group(1)), g01["realized_N3"], rtol=1e-8)
    assert_close(_f(m.group(2)), g01["realized_vol_N3"], rtol=1e-8)
    acc = _search(rf"daily accrual .*?: ({NUM}) / ({NUM}) / ({NUM})", stdout)
    assert_close([_f(acc.group(i)) for i in (1, 2, 3)], g01["accrual_N3"], rtol=1e-8)
    pay = _search(rf"expiry payoff N_var .*? = ({NUM}) \(mark at n_t = N_exp: ({NUM});", stdout)
    expect = O.swap_payoff(g05["notional_variance"], math.sqrt(g01["realized_N3"]), 20.0)
    assert_close(_f(pay.group(1)), expect, rtol=1e-8)
    assert_close(_f(pay.group(2)), expect, rtol=1e-8)
    mtm = _search(rf"DF 1: ({NUM}); r 5%, τ 0.5 \(DF {NUM}\): ({NUM})", stdout)
    assert_close(_f(mtm.group(1)), g06["mtm_DF1"], rtol=1e-8)
    assert_close(_f(mtm.group(2)), g06["mtm_r5_tau05"], rtol=1e-8)
    for s, (p, t, g) in g05["payoff_tangent_gap"].items():
        row = _search(rf"σ_R\s+{s:g}: payoff\s+({NUM})\s+tangent\s+({NUM})\s+gap\s+({NUM})", stdout)
        assert_close([_f(row.group(i)) for i in (1, 2, 3)], [p, t, g], rtol=1e-8, atol=1e-6)


def test_figure2_numbers_equal_g31(run):
    stdout = run[0]
    g31 = O.GOLDENS["G31"].values
    m = _search(rf"S = K = 50 / 100 / 200: ({NUM}) / ({NUM}) / ({NUM})", stdout)
    gold = [g31["atm_dollar_gamma"][k] for k in (50.0, 100.0, 200.0)]
    assert_close([_f(m.group(i)) for i in (1, 2, 3)], gold, rtol=1e-8)
    for S in ("50", "100", "200"):
        q = _search(rf"aggregate ∫ΓS²/K² dK at S {S}: quadrature ({NUM})", stdout)
        assert_close(_f(q.group(1)), g31["aggregate_r0"], rtol=1e-10)
    r5 = _search(rf"aggregate quadrature at S 100 = ({NUM}) vs e\^\(−rT\) = ({NUM})", stdout)
    assert_close(_f(r5.group(1)), g31["aggregate_r05_q02"], rtol=1e-10)
    assert_close(_f(r5.group(2)), g31["aggregate_r05_q02"], rtol=1e-10)


def test_figure3_benchmarks_equal_g28(run):
    stdout = run[0]
    g28 = O.GOLDENS["G28"].values
    for s, case in (("0.25", 0), ("0.15", 1)):
        m = _search(rf"σ_real {s}: E\[acc\] ({NUM}) \(continuous ({NUM})\)", stdout)
        assert_close(_f(m.group(1)), g28["discrete"][case], rtol=1e-8)
        assert_close(_f(m.group(2)), g28["continuous"][case], rtol=1e-8)
    assert "chosen: {'mu': 0.0, 'r': 0.0, 'q': 0.0}" in stdout
    assert "chosen figure parameters" in stdout


def test_figure4_exact_lines_and_strip_errors_equal_g30_g13(run):
    stdout = run[0]
    g30, g13 = O.GOLDENS["G30"].values, O.GOLDENS["G13"].values
    for n in (12, 52, 252, 2520):
        m = _search(rf"n\s+{n}: exact rms vs RV ({NUM}) .*?vs σ² ({NUM})", stdout)
        assert_close(_f(m.group(1)), g30["rms_vs_rv"][n], rtol=1e-8)
        assert_close(_f(m.group(2)), g30["rms_vs_sigma2"][n], rtol=1e-8)
    for dk, gold in zip(g13["dK"], g13["strip_minus_sigma2"]):
        m = _search(rf"ΔK\s+{dk:g}: strip error σ²_MF − σ² ({NUM})", stdout)
        assert_close(_f(m.group(1)), gold, rtol=1e-8)
    slope = _f(_search(rf"strip ({NUM})$", stdout).group(1))
    assert abs(slope - 2.0) <= 0.15


def test_notebook_never_imports_dlab_tests():
    text = NOTEBOOK.read_text(encoding="utf-8")
    tree = ast.parse(text)
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert 'matplotlib.use("Agg")' in text


def test_notebook_runtime_is_reported(run):
    seconds = run[2]
    print(f"variance_swaps notebook runtime {seconds:.1f} s")
    assert seconds < 600.0
