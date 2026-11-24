"""The Phase 3 demo notebook ``notebooks/greek_pnl_attribution.py`` runs headless and regenerates the figures.

Contract §11: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")``, writes
``f3_sign_table.png``, ``f4_delta_gamma.png``, ``f5_waterfall.png`` and ``taylor_error_heatmap.png`` into
``$DLAB_FIGURE_DIR`` (here ``tmp_path``) and prints, in order, the infographic reproduction (the combined
P&L 58), the A11 report, the §9.6 corrected table, the four-leg attribution (Taylor B + Shapley + full,
with per-leg, structure and fund totals and the telescoping error) and the GP-26 table. The printed
numbers are compared with the contract's values (independent closed forms), not with the code under test.
The notebook's GP-26 point at the inferred parameters is built from ``dlab.attribution.infographic``'s
INFERRED_SIGMA / INFERRED_TAU (computed from the fixture, never typed in), and its four-leg inputs agree
with the shared fixture ``tests/_p3_books.py`` (review R5-8). The cp1252 console run starts a second
interpreter and re-runs the whole notebook, so it is marked slow (review R5-3; > 5 s on some runs).

The notebook lives at the repository root (``notebooks/``), which is not packaged: the test skips when
the source tree is absent. matplotlib is the [plot] extra: the test skips without it.

Sources: Phase 3 interface contract §11, §6 (GP-26 acceptance), §7 (four-leg structure), §9.7 (end to
end); SPEC_GREEK_PNL_ATTRIBUTION §8 Phase 4; ERRATA GP-08, GP-26.
"""
from __future__ import annotations

import os
import pathlib
import re
import runpy
import subprocess
import sys
import time

import pytest

from dlab.tests._helpers import assert_close

matplotlib = pytest.importorskip("matplotlib")

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "greek_pnl_attribution.py"
FIGURES = ("f3_sign_table.png", "f4_delta_gamma.png", "f5_waterfall.png", "taylor_error_heatmap.png")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Run the notebook once in-process (runpy) with DLAB_FIGURE_DIR set; return (stdout, out dir, seconds,
    the notebook's globals)."""
    out = tmp_path_factory.mktemp("greek_pnl_figures")
    mp = pytest.MonkeyPatch()
    mp.setenv("DLAB_FIGURE_DIR", str(out))
    import io
    import contextlib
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


def test_notebook_writes_the_four_figures(run):
    stdout, out, _, _ = run
    for name in FIGURES:
        p = out / name
        assert p.is_file(), name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
    for name in FIGURES:
        assert name in stdout


def test_notebook_prints_the_infographic_combined_58(run):
    stdout, _, _, _ = run
    assert "58" in stdout
    line = next(ln for ln in stdout.splitlines() if ln.startswith("pnl_combined_raw"))
    assert re.search(r"\b58\b", line) and "yes" in line


def test_notebook_sections_are_in_contract_order(run):
    stdout, _, _, _ = run
    heads = ["1. Infographic", "2. A11", "3. §9.6", "4. Four-leg", "5. GP-26", "6. Figures"]
    pos = [stdout.find(h) for h in heads]
    assert all(p >= 0 for p in pos), dict(zip(heads, pos))
    assert pos == sorted(pos)


def test_notebook_a11_and_corrected_table(run):
    stdout, _, _, _ = run
    assert "0.540370" in stdout and "0.138794" in stdout          # GP-05 closed form
    assert "0.525317" in stdout and "0.142771" in stdout          # GP-06 joint solve
    assert "calendar" in stdout
    # §9.6 corrected table (GP-08 / GP-22): row 1 full and Level A, row 5 true Level B
    for v in ("47.0335", "47.1080", "-445.0997", "-378.7918"):
        assert v in stdout, v


def test_notebook_four_leg_attribution(run):
    """Contract §7: leg ΔV +20.152, −14.106, +6.007, −2.085 (net +9.968); shares +30; telescoping."""
    stdout, _, _, _ = run
    for v in ("20.152", "-14.106", "6.007", "-2.085", "9.968"):
        assert v in stdout, v
    m = re.search(r"max \|Shapley residual\| = ([0-9.eE+-]+)", stdout)
    assert m and float(m.group(1)) <= 1e-12 * 1e3, stdout[-3000:]
    m = re.search(r"max \|full residual\| = ([0-9.eE+-]+)", stdout)
    assert m and float(m.group(1)) <= 1e-12 * 1e3


def test_notebook_gp26_table(run):
    """ERRATA GP-26: B beats A on 13, 14, 15, 16 of 16 rays (Δt = 0) and 12, 12, 10, 9 (Δt = 1/365)."""
    stdout, _, _, _ = run
    assert re.search(r"^Δt = 0\s*: Level B beats Level A on 13/16, 14/16, 15/16, 16/16 rays", stdout, re.M), \
        stdout[-3000:]
    assert re.search(r"^Δt = 1/365\s*: Level B beats Level A on 12/16, 12/16, 10/16, 9/16 rays", stdout, re.M), \
        stdout[-3000:]
    # both residuals are reported for every ray (16 rays x 2 time steps)
    assert len(re.findall(r"^\(.*\)\s+[+−]S [+−]σ ", stdout, re.M)) == 32


def test_notebook_runtime_is_reported(run):
    _, _, seconds, _ = run
    print(f"notebook runtime {seconds:.2f} s")
    assert seconds < 60.0


def test_notebook_takes_the_inferred_parameters_from_dlab_not_from_literals(run):
    """R5-8 / contract §10: σ and τ at the inferred point are INFERRED_SIGMA / INFERRED_TAU themselves
    (identity: the notebook holds the very objects dlab computed from the fixture, not retyped digits)."""
    from dlab.attribution.infographic import INFERRED_SIGMA, INFERRED_TAU

    ns = run[3]
    inferred = [p for p in ns["POINTS"] if p[0] is INFERRED_SIGMA]
    assert len(inferred) == 1, ns["POINTS"]
    sig, K, tau, r, q = inferred[0]
    assert tau is INFERRED_TAU
    assert_close([K, r, q], [100.0, 0.0, 0.0], atol=1e-300)


def test_notebook_four_leg_inputs_match_the_shared_fixture(run):
    """R5-8: the notebook states the four-leg inputs (contract §7) for the reader; they must agree with
    the one shared fixture ``tests/_p3_books.py`` so the two cannot drift apart."""
    from dlab.tests import _p3_books as B

    ns = run[3]
    assert len(ns["LEGS"]) == len(B.FOUR_LEG_LEGS)
    for mine, ref in zip(ns["LEGS"], B.FOUR_LEG_LEGS):
        assert mine[:3] == ref[:3]
        assert_close(mine[3:], ref[3:], rtol=1e-15)
    for mine, ref in ((ns["STATE0"], B.FOUR_LEG_T0), (ns["STATE1"], B.FOUR_LEG_T1)):
        assert set(mine) == set(ref)
        assert_close([mine[k] for k in sorted(ref)], [ref[k] for k in sorted(ref)], rtol=1e-15)
    assert ns["EXPIRY"] == B.FOUR_LEG_EXPIRY                        # datetime64[us] instants
    assert (ns["T0"], ns["T1"]) == (B.T_THU, B.T_FRI)


@pytest.mark.slow
def test_notebook_runs_as_a_script_on_a_non_utf8_console(tmp_path):
    """A Windows cp1252 console cannot encode σ, τ, Δ: the notebook switches stdout to UTF-8 itself."""
    env = dict(os.environ)
    env["DLAB_FIGURE_DIR"] = str(tmp_path)
    env["PYTHONIOENCODING"] = "cp1252"
    env["MPLBACKEND"] = "Agg"
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    res = subprocess.run([sys.executable, str(NOTEBOOK)], cwd=str(tmp_path), capture_output=True, timeout=300,
                         env=env)
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    text = res.stdout.decode("utf-8")
    assert "σ" in text and "58" in text
    for name in FIGURES:
        assert (tmp_path / name).is_file(), name
