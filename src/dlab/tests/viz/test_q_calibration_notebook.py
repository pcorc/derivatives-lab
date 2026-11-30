"""The Phase 7 notebook ``notebooks/q_calibration.py`` runs headless and regenerates the six calibration figures.

Contract §10.1 / §10.2: the seeded ``# %%`` script runs from a clean interpreter with ``matplotlib.use("Agg")`` on a
cp1252 console (it switches stdout to UTF-8) under ``-W error::RuntimeWarning``, writes ``cal_f1_sabr_fit_density.png``
… ``cal_f6_box_curve.png`` into ``$DLAB_FIGURE_DIR`` (here a scratch ``tmp_path``; never ``docs/``), prints the
Forde-Jacquier table and the MC SE-ladder table, and never imports ``dlab.tests``. The printed numbers are compared
with ``_p7_oracle`` values computed in this test (never with the code under test): the SABR deltas against the
oracle's real central differences, the Heston joint cond_n against the oracle CH5 Jacobian of the oracle Lewis IVs,
the bug-#15 SEs against ``bug15_sandwich``, the box rates and deviations against the oracle log-linear curve, the
Forde-Jacquier σ∞ and ATM IVs against the oracle closed form and quadrature pricer, the SE-ladder prices against the
Black-Scholes value within Bonferroni bands, and the Merton fit against the truth within SE bands.

One run of about 15-30 s (a second interpreter), so the module is ``slow``. The notebook lives at the repository
root (``notebooks/``), which is not packaged: the tests skip when the source tree is absent. matplotlib is the
[plot] extra: the module skips without it (``pytest.importorskip``).

Sources: Phase 7 interface contract §10.1 (notebooks/q_calibration.py), §10.2, §13.3 (notebooks), §5.2 (FT-G5),
§6.2 (SB-G7), §8.2 (BX-G6, BX-G7), §9.2 (SE ladder); ERRATA HP-10, HP-30, MS-02, MS-34, MS-38.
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

import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")         # the [plot] extra

from dlab.tests._helpers import assert_close, bonferroni_z  # noqa: E402
from dlab.tests._p7_oracle import calib as oc  # noqa: E402
from dlab.tests._p7_oracle import heston as oh  # noqa: E402
from dlab.tests._p7_oracle import mc as om  # noqa: E402
from dlab.tests._p7_oracle import rates as orr  # noqa: E402
from dlab.tests._p7_oracle import sabr as osb  # noqa: E402

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "q_calibration.py"
FIGURES = ("cal_f1_sabr_fit_density.png", "cal_f2_sabr_deltas.png", "cal_f3_merton_fit.png",
           "cal_f4_heston_identifiability.png", "cal_f5_bug15_se.png", "cal_f6_box_curve.png")
HEADERS = ("1. SABR fit and density", "2. SABR deltas", "3. Merton fit", "4. Heston identifiability",
           "5. Bug #15 sandwich SEs", "6. Box-spread rates", "7. Forde-Jacquier table", "8. MC SE ladder")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
NUM = r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?"

pytestmark = [pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab"),
              pytest.mark.slow]


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    out = tmp_path_factory.mktemp("q_calibration_figures")
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO / "src"), env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=900, env=env)
    seconds = time.perf_counter() - t
    assert res.returncode == 0, res.stderr.decode("utf-8", "replace")[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), res.stderr.decode("utf-8", "replace"), out, seconds


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def test_writes_the_six_figures_into_the_figure_dir(run):
    stdout, stderr, out, _ = run
    assert sorted(p.name for p in out.iterdir()) == sorted(FIGURES)
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    assert str(out) in stdout                              # never docs/ when the variable is set
    assert "Warning" not in stderr, stderr[-2000:]


def test_sections_are_in_order(run):
    stdout = run[0]
    pos = [stdout.find(h) for h in HEADERS]
    assert all(p >= 0 for p in pos), dict(zip(HEADERS, pos))
    assert pos == sorted(pos)


def test_sabr_fit_and_deltas(run):
    stdout = run[0]
    for t in ("1", "2"):
        m = _search(rf"^tau {t}: alpha ({NUM}) ± ({NUM}), rho ({NUM}) ± ({NUM}), nu ({NUM}) ± ({NUM});", stdout)
        est = [float(m.group(i)) for i in (1, 3, 5)]
        se = [float(m.group(i)) for i in (2, 4, 6)]
        z = bonferroni_z(6, 0.01)                     # 2 slices x 3 parameters, "free" mode classical SEs
        for e, s, true in zip(est, se, (0.03, -0.3, 0.4)):
            assert abs(e - true) <= z * s, (t, e, s, true)
        assert _search(rf"^density tau {t}: passed True", stdout)
    for K in (0.04, 0.05, 0.06):
        m = _search(rf"^K {K:g}: alpha_fixed ({NUM}) / atm_fixed ({NUM}) / sticky_strike ({NUM}) / bartlett ({NUM})",
                    stdout)
        ref = osb.sabr_greeks_fd(0.05, K, 2.0, 0.0, 0.03, 0.5, -0.3, 0.4, "call")
        want = [ref[f"delta_{c}"] for c in ("alpha_fixed", "atm_fixed", "sticky_strike", "bartlett")]
        assert_close([float(m.group(i)) for i in range(1, 5)], want, rtol=1e-7, label=f"K {K}")


def test_merton_fit_is_within_se_bands_of_the_truth(run):
    stdout = run[0]
    m = _search(rf"^Merton joint fit: sigma ({NUM}) ± ({NUM}) .*?lam ({NUM}) ± ({NUM}) .*?mu_j ({NUM}) ± ({NUM}) .*?"
                rf"delta ({NUM}) ± ({NUM})", stdout)
    est = [float(m.group(i)) for i in (1, 3, 5, 7)]
    se = [float(m.group(i)) for i in (2, 4, 6, 8)]
    z = bonferroni_z(4, 0.01)
    for e, s, t in zip(est, se, oc.MERTON_SET_A):
        assert abs(e - t) <= z * s, (e, s, t)
    m = _search(rf"jump mean multiplier e\^\(mu_j \+ delta\^2/2\) = ({NUM})", stdout)
    assert_close(float(m.group(1)), math.exp(est[2] + 0.5 * est[3] ** 2), rtol=1e-5)


def test_heston_identifiability_against_the_oracle_jacobian(run):
    """Joint cond_n of the FT-G1 design (unit weights) from the oracle CH5 Jacobian of the oracle Lewis IVs."""
    stdout = run[0]
    design = oc.design_heston()
    A = oc.jacobian_ch5(lambda x: oc.heston_quotes(tuple(x), design).iv, oc.HESTON_TRUTH, oc.HESTON_LB, oc.HESTON_UB)
    J = A / math.sqrt(design.n)
    cond = float(_search(rf"^joint cond_n ({NUM});", stdout).group(1))
    assert_close(cond, oc.cond_n(J), rtol=1e-3)
    se = np.sqrt(np.diag(oc.sandwich_cov(A, np.full(design.n, 1.0 / design.n), 0.005**2)))
    m = _search(rf"relative SE kappa ({NUM}), theta ({NUM}), xi ({NUM}), rho ({NUM}), v0 ({NUM})", stdout)
    assert_close([float(m.group(i)) for i in range(1, 6)], se / np.abs(oc.HESTON_TRUTH), rtol=2e-3)
    for t in ("0.1", "0.25", "0.5", "1", "2"):
        m = _search(rf"^slice tau {t}: cond_n all free ({NUM}), kappa/theta held ({NUM})", stdout)
        assert float(m.group(1)) > 100.0 > 10.0 > float(m.group(2)), t       # HP-30


def test_bug15_ses_equal_the_oracle_sandwich(run):
    stdout = run[0]
    ref = oc.bug15_sandwich()
    for est, key in (("single_price_unit", ("single", "price_unit")), ("single_iv_vega", ("single", "iv_vega")),
                     ("multi_iv_vega", ("multi", "iv_vega"))):
        m = _search(rf"^{est}: SE\(sigma\) price noise ({NUM}), IV noise ({NUM})", stdout)
        assert_close(float(m.group(1)), ref[key + ("price",)][0], rtol=1e-2)
        assert_close(float(m.group(2)), ref[key + ("iv",)][0], rtol=1e-2)
    m = _search(rf"^ratio single price / multi IV: price noise ({NUM}), IV noise ({NUM})", stdout)
    assert float(m.group(1)) >= 2.0 and float(m.group(2)) >= 2.0


def test_box_rates_and_deviations_against_the_oracle_curve(run):
    stdout = run[0]
    days = np.array([30, 91, 182, 365, 730])
    z = np.array([0.0430, 0.0440, 0.0445, 0.0435, 0.0410])
    taus = days / 365.0
    tbill = orr.LogLinearCurve.from_zero_rates(taus, z, convention="simple_act360")
    for t, zi, zt in zip(taus, z, tbill.zero(taus)):
        m = _search(rf"^tau {t:.6f}: borrow ({NUM}), mid ({NUM}), lend ({NUM}); mid - ois ({NUM}), mid - tbill_act360 "
                    rf"({NUM})", stdout)
        borrow, mid, lend, d_ois, d_tb = (float(m.group(i)) for i in range(1, 6))
        assert_close([borrow, lend], [zi + 0.0035, zi + 0.0025], rtol=1e-9)
        b = orr.box_price(np.array([zi + 0.0035, zi + 0.0025]), 25.0, t)          # bid / ask package prices
        assert_close(mid, orr.box_rate(0.5 * (b[0] + b[1]), 25.0, t), rtol=1e-9)   # mid of the package prices
        assert_close(d_ois, mid - zi, atol=2e-10)
        assert_close(d_tb, mid - zt, atol=2e-10)


def test_forde_jacquier_table_against_the_oracle(run):
    stdout = run[0]
    for name, (k, th, xi, rho, v0) in oh.G7_SETS.items():
        m = _search(rf"^FJ {name}\s+({NUM}) ({NUM}) ({NUM}) ({NUM}) ({NUM}) ({NUM}) ({NUM})$", stdout)
        vals = [float(m.group(i)) for i in range(1, 8)]
        assert_close(vals[0], math.sqrt(th), rtol=1e-9)
        assert_close(vals[1], oh.fj_sigma_inf(k, th, xi, rho), rtol=1e-9)
        for T, iv in zip((1.0, 5.0, 10.0), vals[2:5]):
            assert_close(iv, oh.atm_iv(T, k, th, xi, rho, v0), rtol=1e-6, label=f"{name} T {T}")
        if xi > 0.2:
            assert abs(vals[1] - vals[0]) > 1e-3        # never sqrt(theta) for xi > 0 (MS-02)
        assert abs(vals[6] - vals[1]) < abs(vals[2] - vals[1])      # the ATM IV approaches sigma_inf


def test_se_ladder_table(run):
    stdout = run[0]
    rows = {}
    for name in ("plain", "antithetic", "delta_cv", "delta_gamma_cv", "combined"):
        m = _search(rf"^ladder {name}\s+({NUM}) ({NUM})\s+({NUM})$", stdout)
        rows[name] = [float(m.group(i)) for i in range(1, 4)]
    bs = om.bs_price(100.0, 100.0, 1.0, 0.08, 0.03, 0.25, "call")
    z = bonferroni_z(len(rows), 0.01)
    for name, (p, s, _v) in rows.items():
        assert abs(p - bs) <= z * s, (name, p, bs, s)
    se = {k: v[1] for k, v in rows.items()}
    assert se["plain"] > se["antithetic"] > se["delta_cv"] > se["delta_gamma_cv"]          # MS-38 orderings
    assert_close(rows["plain"][2], 1.0, rtol=1e-12)


def test_notebook_never_imports_dlab_tests_and_is_headless():
    text = NOTEBOOK.read_text(encoding="utf-8")
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert 'matplotlib.use("Agg")' in text and "DLAB_FIGURE_DIR" in text


def test_notebook_runtime_is_reported(run):
    seconds = run[3]
    print(f"q_calibration notebook runtime {seconds:.1f} s")
    assert seconds < 600.0
