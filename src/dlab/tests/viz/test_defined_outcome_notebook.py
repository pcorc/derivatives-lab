"""The Phase 4 demo notebook ``notebooks/defined_outcome.py`` runs headless and regenerates F1-F7.

Contract §12: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")``, writes the seven
figures (``f1_binomial_convergence.png`` … ``f7_cap_curves.png``) into ``$DLAB_FIGURE_DIR`` (here
``tmp_path``; never ``docs/``) and prints, in order: the mock and fixtures, T1 (``compare_engines`` +
``format_t1``, with the DO-01 note and the deep-leg residuals), the method check, T2, the F1 and F2
anchors, the inception blotter and the DO-04 / D7 plateaus, the Ticket-B D6 rows and the F5 mark,
and T3 with the DO-25 reading. The printed numbers are compared with the 4-dp anchors of the
contract and with ``_p4_oracle`` constants (independent closed forms), never with the code under
test. The notebook computes every number (it never imports ``dlab.tests``).

The in-process run takes about 6-7 s (seven engines, two cap sweeps and seven figures), so the
module is marked slow; the cp1252 console run starts a second interpreter (slow too).

The notebook lives at the repository root (``notebooks/``), which is not packaged: the tests skip
when the source tree is absent. matplotlib is the [plot] extra: the tests skip without it.

Sources: Phase 4 interface contract §12, §13.1; SPEC_DEFINED_OUTCOME_STRUCTURES §4, §8 Phase 4;
specs/COMPONENT_CATALOG.md DO.C18; ERRATA DO-01, DO-04, DO-08, DO-09, DO-10, DO-11, DO-21, DO-25,
DO-26.
"""
from __future__ import annotations

import ast
import contextlib
import io
import os
import pathlib
import re
import runpy
import subprocess
import sys
import time

import pytest

from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close

matplotlib = pytest.importorskip("matplotlib")

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "defined_outcome.py"
FIGURES = ("f1_binomial_convergence.png", "f2_three_dynamics_iv.png", "f3_cost_vs_plug.png",
           "f4_defined_outcome_payoff.png", "f5_mark_walks_down.png", "f6_engine_smiles.png",
           "f7_cap_curves.png")
ANCHORS = ("13.8086", "16.2182", "16.2088", "16.2198", "15.6756", "15.7565", "14.0154", "17.0251",
           "17.1439", "7.1433", "9.1557", "6.7993")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

pytestmark = [pytest.mark.skipif(not NOTEBOOK.is_file(),
                                 reason="notebooks/ is not part of an installed dlab"),
              pytest.mark.slow]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run the notebook once in-process (runpy) with DLAB_FIGURE_DIR set; return (stdout, out dir,
    seconds, the notebook's globals)."""
    out = tmp_path_factory.mktemp("defined_outcome_figures")
    mp = pytest.MonkeyPatch()
    mp.setenv("DLAB_FIGURE_DIR", str(out))
    buf = io.StringIO()
    t = time.perf_counter()
    try:
        with contextlib.redirect_stdout(buf):
            ns = runpy.run_path(str(NOTEBOOK), run_name="__main__")
    finally:
        mp.undo()
        import matplotlib.pyplot as plt
        plt.close("all")
    return buf.getvalue(), out, time.perf_counter() - t, ns


def test_notebook_writes_the_seven_figures_to_the_figure_dir(run):
    stdout, out, _, ns = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert name in stdout
    assert pathlib.Path(ns["OUT"]) == out                     # never docs/ when the env var is set
    assert "F8" in stdout and "DO-10" in stdout               # F8 not produced


def test_notebook_prints_the_contract_anchors(run):
    stdout = run[0]
    for s in ANCHORS:
        assert s in stdout, s


def test_notebook_sections_are_in_contract_order(run):
    stdout = run[0]
    heads = ["1. Mock and fixtures", "2. T1", "3. Method check", "4. T2", "5. F1 and F2",
             "6. Inception blotter", "7. Ticket-B D6", "8. T3", "9. Figures"]
    pos = [stdout.find(h) for h in heads]
    assert all(p >= 0 for p in pos), dict(zip(heads, pos))
    assert pos == sorted(pos)


def test_notebook_t1_rows_method_check_and_do01_note(run):
    stdout = run[0]
    for key in ("bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton", "heston"):
        assert re.search(rf"^{key}\s", stdout, re.M), key
    assert re.search(r"passed True; max \|Δcap\| 0\.9419 bp", stdout)
    for bp in ("-0.9419", "+0.0002", "+0.1619"):
        assert bp in stdout, bp
    assert "ERRATA DO-01" in stdout and "forward_intrinsic" in stdout and "bs_closed_form" in stdout


def test_notebook_d6_rows_match_the_oracle(run):
    """G20: plug and both caps for (spot 734.53 | 739.17) x (budget m·ref | m·L), 4 dp vs the
    oracle constants."""
    stdout = run[0]
    for (spot, basis), row in O.D6.items():
        label = basis.replace("*", "·")
        line = (f"{spot:>12g}  {label:<6} {row['plug']:>11.4f} {row['cap_vs_level']:>10.4%} "
                f"{row['cap_vs_reference']:>10.4%}")
        assert line in stdout, line
    assert "17.8291% vs ref" in stdout and "17.0894% vs L" in stdout


def test_notebook_f5_mark_and_plateaus(run):
    stdout = run[0]
    assert f"package {O.F5_PACKAGE['price']:.6f}" in stdout
    assert f"Δ {O.F5_PACKAGE['delta']:.6f}" in stdout
    assert f"sleeve {O.TICKET_B_SLEEVE_60D:.6f}" in stdout
    assert f"{O.T3_BASE_VALUE_USD:,.2f}" in stdout
    for rate in (0.0, 0.042):
        p = O.PLATEAUS[("mock", rate)]
        assert f"upside {p['upside']:+.4%}, buffer {p['buffer']:+.4%}" in stdout


def test_notebook_t3_and_do25_reading(run):
    stdout = run[0]
    for s in ("-926,618.38", "-1,015,302.64", "911,988.44", "677,722.43", "7 of 7"):
        assert s in stdout, s
    assert "net short vega in 7 of 7 spot rows" in stdout
    for v in ("-70.94", "-67.78", "-93.37", "-140.45", "-188.49"):     # ERRATA DO-25 evidence
        assert v in stdout, v


def test_notebook_dollar_greeks_state_kind_and_unit(run):
    """Every printed dollar Greek carries its kind (the key) and its unit, read from the result's
    own ``units`` (AGENTS: every sensitivity states its kind/unit; review R5-14). Display theta is
    per calendar day (owner decision D5) and display vega per vol point."""
    stdout, _, _, ns = run
    lines = stdout.splitlines()
    for name in ("ROLL", "MARK"):
        res = ns[name]
        assert res.dollar_greeks, name
        for key, value in res.dollar_greeks.items():
            unit = res.units[f"dollar_greeks.{key}"]
            hits = [ln for ln in lines if re.search(rf"^\s+{re.escape(key)}\s", ln)
                    and f"{value:,.2f}" in ln and ln.rstrip().endswith(unit)]
            assert hits, (name, key, f"{value:,.2f}", unit)
        assert "per calendar day" in res.units["dollar_greeks.theta"]
        assert "per +1 vol point" in res.units["dollar_greeks.vega"]


def test_notebook_do25_reading_follows_the_computed_counts(run):
    """The DO-25 conclusion depends on the vegas, never fixed prose (review R5-17): "up-vol loses
    at every spot" only when every spot row is net short vega; otherwise the rows that are not
    (including a NaN vega) are named and the conclusion is withheld."""
    stdout, _, _, ns = run
    reading = ns["do25_reading"]
    assert "net short vega in 7 of 7 spot rows" in stdout and "every spot" in stdout
    text = reading((-0.10, 0.0, 0.10), (-1.0, -2.0, -3.0))
    assert "net short vega in 3 of 3 spot rows" in text and "every spot" in text
    assert "+10% row" in text                                  # the largest short vega
    text = reading((-0.10, 0.0, 0.10), (2.0, -1.0, -3.0))
    assert "net short vega in 2 of 3 spot rows" in text and "every spot" not in text
    assert "-10%" in text and "+10%" not in text               # names the row that is not short
    text = reading((-0.10, 0.10), (float("nan"), -1.0))
    assert "net short vega in 1 of 2 spot rows" in text and "every spot" not in text
    assert "-10%" in text


def test_notebook_results_match_the_oracle(run):
    """The notebook's own objects (computed, not typed) agree with the oracle constants."""
    ns = run[3]
    caps = {r.name: r.cap_vs_level for r in ns["TABLE"].rows}
    for key, cap in caps.items():
        assert_close(cap, O.T1[key]["cap"], atol=1e-8)
    assert_close(ns["MARK"].package_value_share, O.F5_PACKAGE["price"], atol=1e-9)
    assert_close(ns["JAC"].cap_bumped, [O.T2[r] for r in ("deep", "buffer_start", "buffer_end",
                                                          "cap")], atol=1e-8)


def test_notebook_never_imports_dlab_tests():
    tree = ast.parse(NOTEBOOK.read_text(encoding="utf-8"))
    names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert "matplotlib.use(\"Agg\")" in NOTEBOOK.read_text(encoding="utf-8")


def test_notebook_runtime_is_reported(run):
    seconds = run[2]
    print(f"notebook runtime {seconds:.2f} s")
    assert seconds < 120.0


def test_notebook_runs_as_a_script_on_a_non_utf8_console(tmp_path):
    """A Windows cp1252 console cannot encode σ, Δ, Π: the notebook switches stdout to UTF-8."""
    env = dict(os.environ)
    env["DLAB_FIGURE_DIR"] = str(tmp_path)
    env["PYTHONIOENCODING"] = "cp1252"
    env["MPLBACKEND"] = "Agg"
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    res = subprocess.run([sys.executable, str(NOTEBOOK)], cwd=str(tmp_path), capture_output=True,
                         timeout=600, env=env)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    text = res.stdout.decode("utf-8")
    assert "σ" in text and "13.8086" in text
    for name in FIGURES:
        assert (tmp_path / name).is_file(), name
