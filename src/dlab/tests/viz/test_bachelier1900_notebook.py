"""BL-G17: the Phase 8 notebook ``notebooks/bachelier1900.py`` runs headless, prints the replication tables and
writes the twelve ``ba_`` figures (contract §3.1, FG2).

The ``# %%`` script runs from a clean interpreter with ``matplotlib.use("Agg")`` on a cp1252 console (it switches
stdout to UTF-8) under ``-W error::RuntimeWarning``, writes exactly the twelve figures into ``$DLAB_FIGURE_DIR`` (a
scratch ``tmp_path``; never ``docs/``), prints the calculated tables (compared here with ``_p8_oracle.bachelier``)
and never imports ``dlab.tests``. The non-slow run uses ``DLAB_BACHELIER1900_QUICK=1`` (fewer Monte Carlo paths; one
module-scoped interpreter shared by the checks); the full run is ``slow``. The notebook lives at the repository root
(``notebooks/``), which is not packaged: the tests skip when the source tree is absent. matplotlib is the [plot]
extra.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G15, BL-G17, FG2; SPEC_bachelier_1900 §4, §9.6; ERRATA BA-26.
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

matplotlib = pytest.importorskip("matplotlib", reason="missing extra: matplotlib")

from dlab.tests._helpers import assert_close, bonferroni_z  # noqa: E402
from dlab.tests._p8_oracle import bachelier as O  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "bachelier1900.py"
FIGURES = ("ba_fig1_2_true_price.png", "ba_fig3_forward_payoff.png", "ba_fig4_6_prime_payoffs.png",
           "ba_fig5_prime_density.png", "ba_fig7_10_combinations.png", "ba_fig11_absorbed_density.png",
           "ba_density_fan.png", "ba_prime_curve.png", "ba_fp_density.png", "ba_touch_rule.png",
           "ba_bs_comparison.png", "ba_hedging.png")
HEADERS = ("1. Constants", "2. Replication tables (calculated)", "3. ATM results, calls of more",
           "4. The paper's figures", "5. New figures")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, quick: bool):
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg",
                "DLAB_BACHELIER1900_QUICK": "1" if quick else "0"})
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=900, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), res.stderr.decode("utf-8", "replace"), out, seconds


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("bachelier1900_quick"), quick=True)


def _check(run) -> None:
    stdout, stderr, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        assert (out / name).read_bytes()[:8] == PNG_MAGIC and (out / name).stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    assert str(out) in stdout                              # never docs/ when the variable is set
    assert "Warning" not in stderr, stderr[-2000:]
    pos = [stdout.find(h) for h in HEADERS]
    assert all(p >= 0 for p in pos) and pos == sorted(pos), pos


def test_quick_run_writes_the_twelve_figures(quick):
    _check(quick)
    assert "quick mode: True" in quick[0]


@pytest.mark.replication
def test_quick_run_prints_the_calculated_prime_table(quick):
    """Every printed prime row (6 dp) equals the oracle recomputation (BL-G15, BA-26)."""
    tables = O.reproduce_1900_tables()["primes"]
    rows = re.findall(rf"^\s+(\d+)\s+(\d+)\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})$", quick[0], re.M)
    assert len(rows) == 12
    for t, h, m, spread, p_ex, p_pr in rows:
        o = tables[(int(t), int(h))]
        assert_close([float(m), float(spread), float(p_ex), float(p_pr)],
                     [o["m"], o["spread"], o["p_exercise"], o["p_profit"]], atol=6e-7)


@pytest.mark.replication
def test_quick_run_prints_the_headline_numbers(quick):
    text = quick[0]
    g15 = O.recompute("BL-G15")
    m = re.search(rf"a1 = ({NUM})\s+b1 = ({NUM})", text)
    assert m
    assert_close([float(m.group(1)), float(m.group(2))], [g15["a1"], g15["b1"]], atol=6e-7)
    m = re.search(rf"median spread: one month ({NUM}) .*one trading day ({NUM})", text)
    assert_close([float(m.group(1)), float(m.group(2))], [g15["median_1m"], g15["median_1_trading_day"]], atol=6e-5)
    m = re.search(rf"Fig 11 mass ({NUM}) = 1 - P_touch ({NUM})", text)
    expected = O.no_touch_mass(5.0 * 30 ** 0.5, 5.0 * (2 * 3.141592653589793) ** 0.5, 30.0)
    assert_close([float(m.group(1)), float(m.group(2))], expected, atol=1e-10)
    m = re.search(rf"call of more n = 3: u\* ({NUM})", text)
    assert_close(float(m.group(1)), O.call_of_more(3)["u_star"], atol=6e-9)
    m = re.search(rf"take-profit c = 1a: E\+/a ({NUM})", text)
    assert_close(float(m.group(1)), O.recompute("BL-G9")[1.0]["e_plus_over_a"], atol=6e-9)
    m = re.search(rf"hedging illustration \[X\]: sd slope ({NUM})", text)
    assert -0.6 < float(m.group(1)) < -0.4
    assert "as printed (annotations, never targets)" in text and "observed" not in text.lower()


@pytest.mark.slow
def test_full_run(tmp_path):
    run = _run(tmp_path, quick=False)
    _check(run)
    assert "quick mode: False" in run[0]
    m = re.search(rf"touch rule: max \|z\| bridge-corrected MC vs 2 x tail = ({NUM}) over (\d+) barriers", run[0])
    assert m and float(m.group(1)) < bonferroni_z(int(m.group(2)), 0.01)
    print(f"bachelier1900 full run: {run[3]:.1f} s")


def test_notebook_never_imports_dlab_tests_and_is_headless():
    text = NOTEBOOK.read_text(encoding="utf-8")
    tree = ast.parse(text)
    mods = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert not [m for m in mods if m and m.startswith("dlab.tests")]
    assert 'matplotlib.use("Agg")' in text and "DLAB_FIGURE_DIR" in text and "DLAB_BACHELIER1900_QUICK" in text
    assert "docs\" / \"figures\" / \"bachelier1900" in text
