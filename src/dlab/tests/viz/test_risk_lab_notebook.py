"""The Phase 8 notebook ``notebooks/risk_lab.py`` runs headless and writes the four risk figures (contract FG2, §10.1).

The seeded ``# %%`` script runs from a clean interpreter with ``matplotlib.use("Agg")`` on a cp1252 console (it
switches stdout to UTF-8) under ``-W error::RuntimeWarning``, writes ``risk_f1_var_fan_garch.png`` …
``risk_f4_vrp_history.png`` into ``$DLAB_FIGURE_DIR`` (a scratch ``tmp_path``; never ``docs/``) and never imports
``dlab.tests``. ``RISK_LAB_QUICK=1`` (4000 paths) is the non-slow smoke run (contract FG2; about 15 s here, most of
it interpreter and matplotlib start-up); the full run (50 000 paths) is ``slow``. The printed numbers are compared
with ``_p8_oracle.risk`` values computed in this test (never with the code under test):

* RFSV one session (σ_0 = e^{X0} deterministic, simple drift): the printed VaR lies in the binomial F-band of the
  exact law of the book P&L, obtained by revaluing the three legs with the oracle's own Black-Scholes and solving
  P&L(R*) = −VaR̂ (the risk reversal's P&L is increasing in the shock);
* GARCH conditioned on the fit: point in time True at both horizons; the Taylor VaRs stay within 1% of full;
* Heston: the printed mean of v_T against the oracle CIR mean within z_B·SE plus a 2% Euler budget on |E v_h − v0|;
* financing: the printed base value equals the oracle BS book value, the component the oracle
  −base·(e^{r h} − 1), and the premium VaR the "none" VaR minus the component;
* VRP template: 24 rows on 12 asof dates rendered from the persisted JSON rows.

The notebook lives at the repository root (``notebooks/``), which is not packaged: the tests skip when the source tree
is absent. matplotlib is the [plot] extra: the module skips without it (``pytest.importorskip``).

Sources: Phase 8 interface contract §0.3 VR1–VR8, FG2, §10.1 (notebooks/risk_lab.py), §10.2, §13.3 (notebooks);
ERRATA HP-21, RV-17, RV-22.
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
from scipy import optimize, special

matplotlib = pytest.importorskip("matplotlib")         # the [plot] extra

from dlab.tests._helpers import assert_close, assert_mc_within  # noqa: E402
from dlab.tests._p8_oracle import risk as O  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "risk_lab.py"
FIGURES = ("risk_f1_var_fan_garch.png", "risk_f2_var_fan_rfsv.png", "risk_f3_var_fan_heston.png",
           "risk_f4_vrp_history.png")
HEADERS = ("0. Book", "1. GARCH conditioned VaR", "2. RFSV VaR", "3. Heston P VaR", "4. Financing",
           "5. VRP history template", "6. Box template")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"
#: the notebook's book and market (printed in section 0)
S0, R, Q, TAU = 100.0, 0.03, 0.01, 0.25
LEGS = ((20.0, 105.0, 0.18, "call"), (-20.0, 95.0, 0.24, "put"))
SHARES = 100.0

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(tmp_path_factory, quick: bool):
    out = tmp_path_factory.mktemp("risk_lab_quick" if quick else "risk_lab_full")
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    if quick:
        env["RISK_LAB_QUICK"] = "1"
    else:
        env.pop("RISK_LAB_QUICK", None)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=900, env=env)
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


def _book_pnl(ds: float, h: float) -> float:
    """Oracle revaluation of the notebook book for a simple relative shock ds (τ rolled by h, IVs held)."""
    S1 = S0 * (1.0 + ds)
    out = SHARES * (S1 - S0)
    for n, K, iv, right in LEGS:
        out += n * (O.bs_price(S1, K, TAU - h, R, iv, Q, right) - O.bs_price(S0, K, TAU, R, iv, Q, right))
    return float(out)


def _book_value() -> float:
    return SHARES * S0 + sum(n * O.bs_price(S0, K, TAU, R, iv, Q, right) for n, K, iv, right in LEGS)


def _check(run) -> None:
    stdout, stderr, out, _ = run
    # figures and sections
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    assert str(out) in stdout and "Warning" not in stderr, stderr[-2000:]
    pos = [stdout.find(h) for h in HEADERS]
    assert all(p >= 0 for p in pos) and pos == sorted(pos), dict(zip(HEADERS, pos))
    h = 1.0 / 365.0
    # RFSV: exact law of the book P&L under a simple normal shock (deterministic sigma0)
    m = _search(rf"^RFSV 1 session: n (\d+), sigma0 ({NUM}), mu ({NUM}), point_in_time False "
                r"\(non_markov_no_history\)", stdout)
    n, sig0, mu = int(m.group(1)), float(m.group(2)), float(m.group(3))
    assert_close(sig0, 0.0125, rtol=1e-6)
    for a in O.ALPHAS:
        var = float(_search(rf"^RFSV 1 session alpha {a:g}: VaR ({NUM})", stdout).group(1))
        r_star = optimize.brentq(lambda x: _book_pnl(x, h) + var, -0.5, 0.5, xtol=1e-14)
        F = float(special.ndtr((r_star - mu) / sig0))
        assert abs(F - a) <= 4.0 * math.sqrt(a * (1.0 - a) / n), (a, F)
    # GARCH: conditioned, Taylor close to full
    assert _search(r"^GARCH 1 session: n \d+, point_in_time True", stdout)
    assert _search(r"^GARCH 10 sessions / 14 days: n \d+, point_in_time True", stdout)
    for tag in ("GARCH 1 session", "GARCH 10 sessions"):
        for a in O.ALPHAS:
            mm = _search(rf"^{tag} alpha {a:g}: VaR ({NUM}) .*?Taylor A ({NUM}), B ({NUM})", stdout)
            full_v, va, vb = (float(mm.group(i)) for i in (1, 2, 3))
            assert abs(va - full_v) <= 0.01 * full_v and abs(vb - full_v) <= 0.01 * full_v, (tag, a)
    # Heston: E^P[v_h]
    mh = _search(rf"^Heston v_T: mean ({NUM}) ± ({NUM}), closed form E\^P\[v_h\] ({NUM}) \(h ({NUM}) years\)",
                 stdout)
    ev, se, hh = float(mh.group(1)), float(mh.group(2)), float(mh.group(4))
    assert_close(hh, 14.0 / 365.0, rtol=1e-6)
    truth = O.heston_p_mean_v(kappa=3.0, theta=0.03, v0=0.04, h=14.0 / 365.0)
    assert_mc_within(ev, se, truth, abs_floor=0.02 * abs(truth - 0.04), label="E^P[v_h]")
    assert "v_T_not_used: joint (S, v) revaluation Deferred" in stdout
    # financing
    mf = _search(rf"^financing premium: base ({NUM}), r ({NUM}), h ({NUM}), component ({NUM}); VaR 0.01 none "
                 rf"({NUM}) -> premium ({NUM}); transaction costs 0", stdout)
    base, comp, v_none, v_prem = (float(mf.group(i)) for i in (1, 4, 5, 6))
    assert_close(base, _book_value(), atol=2e-6)
    assert_close(comp, O.financing_premium(_book_value(), R, h), rtol=1e-8)
    assert_close(v_prem, v_none - comp, atol=3e-6)
    # VRP template
    assert _search(r"^VRP rows: 24 rows, 12 asof dates, persisted \d+ bytes", stdout)


def test_quick_run_writes_the_figures_and_matches_the_oracle(quick):
    assert "mode: quick (4000 paths)" in quick[0]
    _check(quick)
    print(f"risk_lab quick runtime {quick[3]:.1f} s")
    assert quick[3] < 600.0


@pytest.mark.slow
def test_full_run_matches_the_oracle(full):
    assert "mode: full (50000 paths)" in full[0]
    _check(full)
    print(f"risk_lab full runtime {full[3]:.1f} s")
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
    assert 'matplotlib.use("Agg")' in text and "DLAB_FIGURE_DIR" in text and "RISK_LAB_QUICK" in text
    assert '"docs" / "figures" / "risk"' in text                # the default figure directory (FG2)
