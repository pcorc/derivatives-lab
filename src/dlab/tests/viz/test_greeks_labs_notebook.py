"""The Phase 8 notebook ``notebooks/greeks_labs.py`` runs headless and regenerates the Greeks-labs figures.

Contract §8.1 / FG2: the ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")`` on a cp1252 console (it
switches stdout to UTF-8) under ``-W error::RuntimeWarning``, writes its nine figures into ``$DLAB_FIGURE_DIR``
(``tmp_path``; never ``docs/``) and prints each caption and the key numbers. The non-slow run uses the reduced grids
behind ``DLAB_GREEKS_LABS_QUICK=1`` (one module-scoped run shared by the checks below); one ``slow`` test runs the
full grids and checks the GR-G5 Helvia magnitudes.

The printed numbers are compared with ``dlab.tests._p8_oracle.greeks`` computed in this test, never with the code
under test: the G1 ATM rows (``bsm_greeks``), the GV-08 Helvia extremes on the run's own grid (``helvia_grid``), the
flip-time table and the multi-leg R (``flip_tau_sessions``, ``position_flip_ratio``), the G4 argmax sessions
(``timeline``), the shadow cells (``shadow_cell``), the shadow-ratio ranges (``bsm_greeks`` + ``shadow_greeks``) and
the negative shadow-gamma band (``shadow_band_roots``, within the printed grid step). The notebook never imports
``dlab.tests``.

matplotlib is the [plot] extra: skip without it; the notebook is outside the package: skip when absent.

Sources: Phase 8 interface contract §0.3 FG2, §8.1, §8.2, §13.3; SPEC_GREEKS §4.2, §4.5; ERRATA GV-04, GV-05,
GV-08, GV-34.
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

from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import greeks as O

matplotlib = pytest.importorskip("matplotlib")

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "greeks_labs.py"
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
FIGURES = ("gk_g1_atlas.png", "gk_g2_helvia.png", "gk_g2_helvia_sigma.png", "gk_g2_book_spread.png",
           "gk_g3_flip_map.png", "gk_g3_flip_map_calendar.png", "gk_g4_timeline.png", "gk_g4_timeline_band.png",
           "gk_shadow.png")
HEADERS = ("1. G1 Greek atlas", "2. G2 Helvia trio", "3. G3 flip map [HEUR]", "4. G4 regime timeline",
           "5. Shadow gamma (beta -0.8)")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
A = 252.0
QUICK = {"n_S": 61, "n_sess": 30, "n_tl": 2001}
FULL = {"n_S": 241, "n_sess": 120, "n_tl": 20001}

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, *, quick: bool) -> tuple[str, float]:
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    env.pop("DLAB_GREEKS_LABS_QUICK", None)
    if quick:
        env["DLAB_GREEKS_LABS_QUICK"] = "1"
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=1200, env=env)
    seconds = time.perf_counter() - t
    err = res.stderr.decode("utf-8", "replace")
    assert res.returncode == 0, err[-3000:]
    assert "Warning" not in err, err[-3000:]
    return res.stdout.decode("utf-8"), seconds


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("greeks_labs")
    text, seconds = _run(out, quick=True)
    return text, out, seconds


def _grab(text: str, pattern: str) -> tuple[float, ...]:
    m = re.search(pattern, text)
    assert m, pattern
    return tuple(float(g) for g in m.groups())


# --------------------------------------------------------------------------------------------- structure
def test_writes_the_figures_into_the_figure_dir(run):
    text, out, _ = run
    for name in FIGURES:
        p = out / name
        assert p.is_file(), name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
    assert "mode: quick" in text and text.rstrip().endswith("done")


def test_sections_are_in_order(run):
    text = run[0]
    pos = [text.index(h) for h in HEADERS]
    assert pos == sorted(pos)


def test_notebook_never_imports_dlab_tests_and_is_headless():
    src = NOTEBOOK.read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add(node.module or "")
    assert not [m for m in mods if m.startswith("dlab.tests")]
    assert not [m for m in mods if m.split(".")[0] in ("pandas", "plotly", "networkx")]
    assert 'matplotlib.use("Agg")' in src and "DLAB_FIGURE_DIR" in src and "DLAB_GREEKS_LABS_QUICK" in src


# --------------------------------------------------------------------------------------------- numbers
def test_g1_atm_rows_against_the_oracle(run):
    text = run[0]
    for n in O.G1_SESSIONS:
        ref = O.bsm_greeks(100.0, 100.0, n / A, 0.0, 0.0, 0.18)
        for f, key in (("price", "V"), ("delta", "delta"), ("gamma", "gamma"), ("vega", "vega"),
                       ("theta", "theta"), ("vanna", "vanna"), ("volga", "volga"), ("charm", "charm"),
                       ("color", "color")):
            (v,) = _grab(text, rf"ATM n {n:g}: .*?\b{f} ({NUM})")
            assert_close(v, ref[key], rtol=1e-9, label=f"n {n:g} {f}")


def _helvia_checks(text: str, sizes: dict) -> None:
    S = np.linspace(7200.0, 7800.0, sizes["n_S"])
    sess = np.geomspace(1.0, 60.0, sizes["n_sess"])
    h = O.helvia_grid(S, sess)
    for key, ok in (("volga", "volga_usd"), ("vanna_futures", "vanna_futures"), ("charm_futures", "charm_futures")):
        lo, hi = _grab(text, rf"\n{key}: min ({NUM}) at .*?; max ({NUM}) at")
        assert_close([lo, hi], [h[ok].min(), h[ok].max()], rtol=1e-8, atol=2e-6, label=key)
    lo, hi = _grab(text, rf"charm_futures at 1 session: \[({NUM}), ({NUM})\]")
    assert_close([lo, hi], [h["charm_futures"][:, 0].min(), h["charm_futures"][:, 0].max()], rtol=1e-8, atol=2e-6)
    j = int(np.argmin(np.abs(sess - 5.0)))
    lo, hi = _grab(text, rf"hedge flow per \+1 vol point at {NUM} sessions: S 7200 ({NUM}), S 7800 ({NUM})")
    assert_close([lo, hi], [-h["vanna_futures"][0, j], -h["vanna_futures"][-1, j]], rtol=1e-8, atol=2e-6)


def test_g2_helvia_extremes_on_the_run_grid(run):
    _helvia_checks(run[0], QUICK)
    assert "U6 / ERRATA GV-08" in run[0] and "opposite" in run[0]


def test_g3_flip_table_and_positions(run):
    text = run[0]
    for d in (1.0, 2.25, 3.0):
        m, s = _grab(text, rf"d {d:g} vol pts/session: sigma_sigma {NUM}, tau\* ({NUM}) sessions \(mean_vs_sd\), "
                           rf"({NUM}) \(sd_vs_sd\)")
        assert_close([m, s], [O.flip_tau_sessions(0.18, d), O.flip_tau_sessions(0.18, d, basis="sd_vs_sd")],
                     rtol=1e-6)
    S = np.linspace(7200.0, 7800.0, QUICK["n_S"])
    sess = np.geomspace(1.0, 60.0, QUICK["n_sess"])
    n4 = float(sess[int(np.argmin(np.abs(sess - 4.0)))])
    picks = [int(np.argmin(np.abs(S - x))) for x in (7300.0, 7450.0, 7550.0, 7700.0)]
    cases = {"call spread 7400 / 7600, flat sigma": ((7400.0, 0.18, 1.0, n4), (7600.0, 0.18, -1.0, n4)),
             "call spread 7400 / 7600, sigma .20 / .16": ((7400.0, 0.20, 1.0, n4), (7600.0, 0.16, -1.0, n4)),
             "calendar 7500, \\+20 sessions back leg": ((7500.0, 0.18, 1.0, n4), (7500.0, 0.18, -1.0, n4 + 20.0))}
    for name, legs in cases.items():
        got = _grab(text, rf"{name}: plane \w+; R at {NUM} sessions, S 7300/7450/7550/7700: ({NUM}), ({NUM}), "
                          rf"({NUM}), ({NUM})")
        ref = O.position_flip_ratio(S, legs, sigma=0.18, d=2.25)[picks]
        assert_close(got, ref, atol=6e-7, label=name)                     # printed with 6 decimals
    assert re.search(r"single option: flip line 4\.000000 \.\. 4\.000000 sessions; plane True", text)
    assert "flat sigma: plane True" in text and "sigma .20 / .16: plane False" in text


def test_g4_argmax_reported_not_asserted(run):
    text = run[0]
    sess = np.geomspace(0.1, 252.0, QUICK["n_tl"])
    for m in (0.95, 1.05):
        got = _grab(text, rf"S/K {m:.2f}: argmax sessions volga ({NUM}), vanna ({NUM}), charm ({NUM}); "
                          rf"volga/vanna ratio ({NUM}); narrative supported False")
        ref = O.timeline(7500.0 * m, sessions=sess)
        assert_close(got, [ref["volga_argmax_sessions"], ref["vanna_argmax_sessions"], ref["charm_argmax_sessions"],
                           ref["volga_vanna_argmax_ratio"]], rtol=1e-6)
    assert "band max: charm argmax at 0.1 sessions" in text


def test_shadow_numbers(run):
    text = run[0]
    for S, n in O.SHADOW_CELLS:
        ref = O.shadow_cell(S, n, -0.8)
        got = _grab(text, rf"S {S:g}, n {n:g}: gamma_shadow ({NUM}), delta_shadow ({NUM}), position "
                          rf"gamma_units_shadow ({NUM})")
        assert_close(got, [ref["gamma_shadow"], ref["delta_shadow"], ref["gamma_shadow_units"]], rtol=1e-10,
                     atol=5e-7)
    S = np.linspace(7200.0, 7800.0, QUICK["n_S"])[:, None]
    sess = np.geomspace(1.0, 60.0, QUICK["n_sess"])[None, :]
    g = O.bsm_greeks(S, 7500.0, sess / A, 0.0, 0.0, 0.18)
    for beta in (-0.8, -2.0):
        sh = O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=S, beta=beta)
        ratio = sh["gamma_shadow"] / g["gamma"]
        got = _grab(text, rf"beta {beta:g}: Gamma_sh / Gamma in \[({NUM}), ({NUM})\], sign flips 0")
        assert_close(got, [ratio.min(), ratio.max()], atol=6e-7)          # printed with 6 decimals
    for tau in (0.25, 1.0, 2.0):
        lo, hi, step = _grab(text, rf"tau {tau:g}: long-option Gamma_sh < 0 for ln\(S/K\) in \(({NUM}), ({NUM})\) "
                                   rf"\(grid step ({NUM})\)")
        rl, rh = O.shadow_band_roots(tau, -0.8, 0.18)
        assert_close([lo, hi], [rl, rh], atol=step + 1e-4, label=f"band tau {tau:g}")


def test_runtime_is_reported(run):
    assert run[2] < 600.0


@pytest.mark.slow
def test_full_run_reproduces_gr_g5(tmp_path):
    text, seconds = _run(tmp_path, quick=False)
    assert "mode: full" in text
    _helvia_checks(text, FULL)
    ref = O.helvia_trio()
    lo, S_lo, n_lo = _grab(text, rf"\nvolga: min ({NUM}) at S ({NUM}), sessions ({NUM})")
    assert_close(lo, ref["volga_min"], rtol=1e-9, atol=1e-6)
    assert_close(n_lo, ref["volga_min_sessions"], rtol=1e-5)
    for name in FIGURES:
        assert (tmp_path / name).is_file(), name
    assert seconds < 1200.0
