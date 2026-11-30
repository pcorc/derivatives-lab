"""The Phase 8 notebook ``notebooks/identification_lab.py`` runs headless and writes the five identification figures.

Contract §7.1 / FG2: the seeded ``# %%`` script runs from a clean interpreter with ``matplotlib.use("Agg")`` on a
cp1252 console (it switches stdout to UTF-8) under ``-W error::RuntimeWarning``, writes ``id_a1_recovery.png``,
``id_shadow_scatter.png``, ``id_a4_world_compare.png``, ``id_a2_deciles.png`` and ``id_power.png`` into
``$DLAB_FIGURE_DIR`` (a scratch ``tmp_path`` here; never ``docs/``), never imports ``dlab.tests`` and never clears
the figure directory. The printed numbers are compared with ``_p8_oracle.ident`` values computed in this test (never
with the code under test): the linear-world correlations and the printed cell (deterministic, both modes), z_B and
the Bonferroni power, the 20 p-value rejection counts; in the full run the R1 loadings within the ID-G3 bands
(see ``tests/identification/test_r1_bs_world.py``) and the MC linear-world correlation thresholds (ID-G5). The
Heston section is printed as found (ID7) and only checked for presence.

The non-slow run uses ``DLAB_IDENTIFICATION_LAB_QUICK=1`` (reduced sizes; most of its few seconds are imports and
figure layout); the full run (about 1-2 minutes) is ``slow``. The notebook lives at the repository root
(``notebooks/``), which is not packaged: the tests skip when the source tree is absent. matplotlib is the [plot]
extra: the module skips without it.

Sources: Phase 8 interface contract §0.3 FG2, ID5-ID7, §7.1, §7.2, §13.3 (notebooks).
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

matplotlib = pytest.importorskip("matplotlib", reason="missing extra: matplotlib")

from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p8_oracle import ident as O  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "identification_lab.py"
FIGURES = ("id_a1_recovery.png", "id_shadow_scatter.png", "id_a4_world_compare.png", "id_a2_deciles.png",
           "id_power.png")
HEADERS = ("1. BS world R1", "2. Linear world R2 / R6", "3. MC linear world", "4. Heston world (as found)",
           "5. Multiple testing and power", "6. Report record")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
BANDS = {"5min": 2.5e-3, "1h": 8e-3, "1d": 2e-2}

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(tmp_path_factory, quick: bool):
    out = tmp_path_factory.mktemp("identification_figures_quick" if quick else "identification_figures")
    (out / "keep.txt").write_text("never deleted by the notebook", encoding="utf-8")
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg",
                "DLAB_IDENTIFICATION_LAB_QUICK": "1" if quick else "0"})
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=1200, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), res.stderr.decode("utf-8", "replace"), out, seconds


@pytest.fixture(scope="module")
def quick(tmp_path_factory):
    return _run(tmp_path_factory, True)


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    return _run(tmp_path_factory, False)


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def _common_checks(run):
    stdout, stderr, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES + ("keep.txt",))
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    assert str(out) in stdout
    assert "Warning" not in stderr, stderr[-2000:]
    pos = [stdout.find(h) for h in HEADERS]
    assert all(p >= 0 for p in pos) and pos == sorted(pos), dict(zip(HEADERS, pos))
    # deterministic linear world (ID-G4) against the oracle
    ref = O.linear_world()
    m = _search(rf"^linear world: Corr\(gamma_hat, gamma_bs\) ({NUM}), Corr\(gamma_hat, gamma_sh\) ({NUM}), "
                r"improved True", stdout)
    assert_close([float(m.group(1)), float(m.group(2))], [ref["corr_bs"], ref["corr_sh"]], atol=6e-7)
    i = ref["keys"].index(O.G4_CELL)
    m = _search(rf"^cell K/S0 1, 30 sessions: gamma_bs ({NUM}), gamma_sh ({NUM}), gamma_hat ({NUM})", stdout)
    assert_close([float(m.group(k)) for k in (1, 2, 3)], [ref["gamma_bs"][i], ref["gamma_sh"][i],
                                                         ref["gamma_hat"][i]], atol=6e-9)
    # multiple testing and power (ID-G7)
    for method, n in (("bonferroni", 2), ("holm", 2), ("bh", 14)):
        assert int(_search(rf"^20 p-values {method}: (\d+) rejections", stdout).group(1)) == n
    for mm in (9, 15, 45):
        z = float(_search(rf"^z_B\(m {mm}, alpha 0.05\) = ({NUM})", stdout).group(1))
        assert_close(z, O.z_B(mm, 0.05), atol=6e-11)
    for d in (2, 3, 4, 5):
        p = float(_search(rf"^power m 15 delta {d}: ({NUM})", stdout).group(1))
        assert_close(p, O.bonferroni_power(float(d), 15, 0.05), atol=6e-11)
    assert _search(r"^Heston 1d: R1 delta", stdout)
    assert "approximation of S6; estimator unknown (U4)" in stdout
    assert stdout.rstrip().endswith("done")


def test_quick_run_writes_the_figures_and_reproduces_the_deterministic_values(quick):
    _common_checks(quick)
    assert "[QUICK mode]" in quick[0]


@pytest.mark.slow
def test_full_run_reproduces_the_identification_results(full):
    _common_checks(full)
    stdout = full[0]
    assert "[QUICK mode]" not in stdout
    for h in ("5min", "1h", "1d"):
        m = _search(rf"^R1 {h}: delta ({NUM}), gamma ({NUM}), theta ({NUM}); dropped vega; max\|beta - 1\| ({NUM}); "
                    r"n 20000", stdout)
        b = np.array([float(m.group(k)) for k in (1, 2, 3)])
        assert np.max(np.abs(b - 1.0)) <= BANDS[h], (h, b)
    assert _search(r"^R1 overnight: .*n 20000", stdout)
    for h in ("1h", "1d"):
        m = _search(rf"^MC linear {h}: Corr\(gamma_hat, gamma_bs\) ({NUM}) -> Corr\(gamma_hat, gamma_sh\) ({NUM})",
                    stdout)
        cbs, csh = float(m.group(1)), float(m.group(2))
        assert csh >= 0.99 and csh - cbs >= 0.1, (h, cbs, csh)
    print(f"identification_lab notebook runtime {full[3]:.1f} s")
    assert full[3] < 900.0


def test_notebook_never_imports_dlab_tests_and_is_headless():
    text = NOTEBOOK.read_text(encoding="utf-8")
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert 'matplotlib.use("Agg")' in text and "DLAB_FIGURE_DIR" in text and "DLAB_IDENTIFICATION_LAB_QUICK" in text
    assert "rmtree" not in text and "unlink" not in text                  # never clears a figure directory
