"""The Phase 6 notebook ``notebooks/rough_volatility.py`` runs headless and regenerates the synthetic figure suite.

Contract §8.3: the seeded ``# %%`` script runs top to bottom with ``matplotlib.use("Agg")`` on a cp1252 console
(it switches stdout to UTF-8) under ``-W error::RuntimeWarning``, writes the eleven figures and
``rough_tables.txt`` into ``$DLAB_FIGURE_DIR`` (``tmp_path``; never ``docs/``) and prints each caption and the key
numbers. The non-slow run uses the reduced sizes behind ``DLAB_ROUGH_VOLATILITY_QUICK=1`` (1500 daily
sessions, 1500 intraday days, an 800-session horse race); one ``slow`` test runs the full sizes (3500 / 3500 /
3500) with a synthetic ``$DLAB_RV_CSV`` so the data-gated branch runs too.

The printed numbers are compared with ``dlab.tests._p6_oracle`` computed in this test, never with the code
under test: the three simulations are rebuilt by the oracle's loop Euler fOU on the RF3 fGn stream
(``fou_euler_paths(..., rng=rf3_streams(seed)[0])``), then the scaling fit (``scaling_fit``), the Fig 2.7
moments and the E8 / E9 / log-log regressions (in-test numpy + ``ols_line``), the FSV m2 (``fou_m2``), the
proxy-bias Ĥ (``daily_proxy`` + ``scaling_fit`` + ``bias_context``), V(t) slopes (``vt_slope``), the ACF and
demeaned fractional difference (``acf_biased``, ``fracdiff_direct``), f(θ), Table C.1, the kernel masses, the
split-sample table (``split_sample_H``) and the log-RV P table of the paper look-ahead
(``_p6_oracle.evaluation.horse_race_P`` at the oracle's whole-sample Ĥ). Captions say "synthetic"; the real-data
section prints "data-gated: DLAB_RV_CSV not set" unless the variable is set; the notebook never imports
``dlab.tests``.

matplotlib is the [plot] extra: skip without it; the notebook is outside the package: skip when absent.

Sources: Phase 6 interface contract §8.3, §13.3, §8.1, §7.1, §1.4; SPEC_ROUGH_VOLATILITY Phase 4, §3.10, §6.7;
catalog RV.C11; ERRATA RV-04, RV-10, RV-11, RV-20, RV-25, RV-26.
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

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as OE
from dlab.tests._p6_oracle import roughvol as O

matplotlib = pytest.importorskip("matplotlib")

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "rough_volatility.py"
NUM = r"(?:[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan)"
SEED = 20261126
REF = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)
SIZES = {"quick": (1500, 1500, 800), "full": (3500, 3500, 3500)}
FIGURES = ("rough_fig2_4_2_6_scaling.png", "rough_fig2_7_increments.png", "rough_fig3_1_3_3_autocov.png",
           "rough_fig3_4_fsv_m2.png", "rough_fig3_5_proxy_bias.png", "rough_fig3_6_sigma_path.png",
           "rough_fig4_1_vt.png", "rough_fig4_2_acf.png", "rough_figC_1_f_theta.png", "rough_figC_2_m_delta.png",
           "rough_kernel_weights.png")
HEADERS = ("1. Simulations", "2. Scaling and increments", "3. Autocovariance and FSV", "4. Proxy bias and sigma path",
           "5. Long memory", "6. Appendix C and kernel", "7. Split-sample H and P tables", "8. Real data")
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, *, quick: bool, csv: pathlib.Path | None = None) -> tuple[str, pathlib.Path, float]:
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252", "MPLBACKEND": "Agg"})
    env.pop("DLAB_ROUGH_VOLATILITY_QUICK", None)
    env.pop("DLAB_RV_CSV", None)
    if quick:
        env["DLAB_ROUGH_VOLATILITY_QUICK"] = "1"
    if csv is not None:
        env["DLAB_RV_CSV"] = str(csv)
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=1200, env=env)
    seconds = time.perf_counter() - t
    err = res.stderr.decode("utf-8", "replace")
    assert res.returncode == 0, err[-3000:]
    assert "Warning" not in err, err[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), out, seconds


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One reduced-size run (``DLAB_ROUGH_VOLATILITY_QUICK=1``): (stdout, out dir, seconds)."""
    return _run(tmp_path_factory.mktemp("rough_volatility"), quick=True)


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def _f(pattern: str, text: str, group: int = 1) -> float:
    return float(_search(pattern, text).group(group))


# --------------------------------------------------------------------------------------------- #
# the oracle rebuild of the notebook's data
# --------------------------------------------------------------------------------------------- #
class Rebuilt:
    """The notebook's three simulations rebuilt by the oracle (loop Euler fOU on the RF3 fGn stream)."""

    def __init__(self, sizes: tuple[int, int, int]):
        n_days, n_proxy, n_race = sizes
        self.X = O.fou_euler_paths(n_days, steps_per_day=1, n_paths=3, rng=O.rf3_streams(SEED)[0], **REF)[:, 1:]
        self.steps24 = O.fou_euler_paths(n_proxy, steps_per_day=24, rng=O.rf3_streams(SEED + 1)[0], **REF)
        steps8 = O.fou_euler_paths(n_race, steps_per_day=8, rng=O.rf3_streams(SEED + 2)[0], **REF)
        self.log_rv_race = np.log(O.daily_proxy(steps8, 8, "full")[0])


def _check_all(stdout: str, out: pathlib.Path, sizes: tuple[int, int, int]) -> None:
    R = Rebuilt(sizes)
    x = R.X[0]
    # structure
    pos = [stdout.find(h) for h in HEADERS]
    assert all(p >= 0 for p in pos) and pos == sorted(pos), dict(zip(HEADERS, pos))
    names = sorted(p.name for p in out.iterdir() if p.suffix == ".png")
    assert [n for n in names if not n.startswith("rough_data_")] == sorted(FIGURES)
    for name in FIGURES:
        p = out / name
        assert p.read_bytes()[:8] == PNG_MAGIC and p.stat().st_size > 10_000, name
        assert f"wrote {name}" in stdout
    for cap in re.findall(r"^(?:Figs? [0-9C][^\n]*analogue \([^)]*\)|Table B\.2 analogue \([^)]*\))", stdout, re.M):
        assert "synthetic" in cap or "data:" in cap or "closed form, no data" in cap, cap
    assert len(re.findall(r"analogue[^(\n]*\(synthetic", stdout)) >= 8
    # simulations
    assert_close(_f(rf"mean log sigma path 0 = ({NUM})", stdout), x.mean(), rtol=1e-10)
    # Figs 2.4 / 2.6
    fit = O.scaling_fit(x, input_scale="log_sigma")
    assert_close([_f(rf"^2\.4 H = ({NUM}); nu = ({NUM})$", stdout), _f(rf"^2\.4 H = {NUM}; nu = ({NUM})$", stdout)],
                 [fit["H"], fit["nu"]], rtol=1e-9)
    for q, z in zip(fit["q_grid"], fit["zeta"]):
        assert_close(_f(rf"^2\.6 q {q:g} zeta ({NUM})$", stdout), z, rtol=1e-9)
    # Fig 2.7
    for lag in (1, 5, 25, 125):
        inc = x[lag:] - x[:-lag]
        zc = inc - inc.mean()
        m = _search(rf"^2\.7 lag {lag} sd ({NUM}) excess_kurtosis ({NUM})$", stdout)
        assert_close(float(m.group(1)), inc.std(ddof=1), rtol=1e-9)
        assert_close(float(m.group(2)), np.mean(zc**4) / np.mean(zc**2) ** 2 - 3.0, atol=1e-8)
    # Figs 3.1-3.3 at the oracle Ĥ
    H = fit["H"]
    d = np.arange(1, 101)
    zx = x - x.mean()
    ac = np.array([zx[:-k] @ zx[k:] / x.size for k in d])
    mp = np.array([np.mean(np.exp(x[k:] + x[:-k])) for k in d])
    e8, e9 = O.ols_line(d ** (2 * H), ac), O.ols_line(d ** (2 * H), np.log(mp))
    pos_ = ac > 0
    ll = O.ols_line(np.log(d[pos_].astype(float)), np.log(ac[pos_]))
    m = _search(rf"^3\.1 H_used ({NUM}) e8_slope ({NUM}) e8_r2 ({NUM}) e9_slope ({NUM}) e9_r2 ({NUM}) "
                rf"loglog_slope ({NUM}) loglog_r2 ({NUM})$", stdout)
    got = [float(m.group(i)) for i in range(1, 8)]
    assert_close(got, [H, e8["slope"], e8["r2"], e9["slope"], e9["r2"], ll["slope"], ll["r2"]], rtol=1e-7)
    # the Fig 3.3 curvature (review R4-03): (log Δ)² coefficient of an in-test lstsq and its classical t
    u = np.log(d[pos_].astype(float))
    X = np.column_stack([np.ones_like(u), u, u * u])
    beta = np.linalg.lstsq(X, np.log(ac[pos_]), rcond=None)[0]
    r = np.log(ac[pos_]) - X @ beta
    se = math.sqrt(float(r @ r) / (u.size - 3) * np.linalg.inv(X.T @ X)[2, 2])
    m = _search(rf"^3\.3 loglog_curvature ({NUM}) t ({NUM})$", stdout)
    assert_close([float(m.group(1)), float(m.group(2))], [beta[2], beta[2] / se], rtol=1e-6)
    # Fig 3.4 (closed form)
    var = O.fou_variance(0.53, 0.3, 0.5)
    for k in (1, 2, 5, 10, 30, 100):
        assert_close(_f(rf"^3\.4 delta {k} m2 ({NUM})$", stdout), O.fou_m2(k, 0.53, 0.3, 0.5), atol=1e-9 * var)
    assert_close(_f(rf"^3\.4 two_var ({NUM})$", stdout), 2 * var, rtol=1e-12)
    # Fig 3.5
    for kind, kk, delta in (("rfsv_point", None, 0.0), ("rfsv_last_8", 8, 1 / 3), ("rfsv_full_day", None, 1.0)):
        okind = {"rfsv_point": "point", "rfsv_last_8": "last_k", "rfsv_full_day": "full"}[kind]
        v = O.daily_proxy(R.steps24, 24, okind, kk)[0]
        ref = O.scaling_fit(0.5 * np.log(v), input_scale="log_sigma")
        m = _search(rf"^3\.5 {kind} delta_days ({NUM}) H_hat ({NUM}) H_theory ({NUM})$", stdout)
        assert_close(float(m.group(1)), delta, rtol=1e-15, atol=1e-15)
        assert_close(float(m.group(2)), ref["H"], rtol=1e-8)
        assert_close(float(m.group(3)), O.bias_context(window=delta, H=0.14)["H_hat"], rtol=1e-12)
    # Fig 3.6 (daily path: the step grid is the session grid)
    sig = np.exp(O.fou_euler_paths(sizes[0], steps_per_day=1, n_paths=3, rng=O.rf3_streams(SEED)[0], **REF)[0])
    m = _search(rf"^3\.6 sigma_min ({NUM}) sigma_max ({NUM})$", stdout)
    assert_close([float(m.group(1)), float(m.group(2))], [sig.min(), sig.max()], rtol=1e-10)
    # Fig 4.1
    rv = np.exp(2.0 * x)
    iid = np.random.default_rng(SEED).permutation(rv)
    assert_close(_f(rf"^4\.1 rfsv slope ({NUM})$", stdout), O.vt_slope(rv), rtol=1e-8)
    assert_close(_f(rf"^4\.1 iid reshuffle slope ({NUM})$", stdout), O.vt_slope(iid), rtol=1e-8)
    # Fig 4.2
    rfd = O.acf_biased(O.fracdiff_direct(x, 0.4, demean=True), 50)[1:]
    m = _search(rf"^4\.2 lag1_level ({NUM}) max_abs_fd ({NUM}) share_outside_fd ({NUM})$", stdout)
    assert_close(float(m.group(1)), O.acf_biased(x, 1)[1], rtol=1e-9)
    assert_close(float(m.group(2)), np.max(np.abs(rfd)), rtol=1e-7)
    assert_close(float(m.group(3)), np.mean(np.abs(rfd) > 1.959963984540054 * O.bartlett_se(rfd, x.size)),
                 atol=1e-12)
    # Appendix C and the kernel (closed forms)
    for th in (1 / 24, 1 / 3, 1.0):
        assert_close(_f(rf"^C\.1 theta {th!r} f ({NUM})$", stdout), O.f_theta(th, 0.14), rtol=1e-12)
    tc = O.table_c1()
    for w, r in tc.items():
        m = _search(rf"^C\.2 window {w!r} alpha_hat ({NUM}) H_hat ({NUM})$", stdout)
        assert_close([float(m.group(1)), float(m.group(2))], [r["alpha_hat"], r["H_hat"]], rtol=1e-12)
    for dd in (1, 5, 20):
        ref = O.kernel_weights(0.14, dd, 1000)
        m = _search(rf"^kernel delta {dd} raw_mass ({NUM}) w0 ({NUM})$", stdout)
        assert_close([float(m.group(1)), float(m.group(2))], [ref["raw_mass"], ref["weights"][0]], rtol=1e-11)
    # split-sample table
    for i in range(3):
        ref = O.split_sample_H(R.X[i], n_splits=2, input_scale="log_sigma")
        m = _search(rf"^split path {i} H ({NUM}) ({NUM}) H_full ({NUM})$", stdout)
        assert_close([float(m.group(j)) for j in (1, 2, 3)], [*ref["H"], ref["H_full"]], rtol=1e-9)
    # P tables: the paper look-ahead (whole-sample Ĥ on log RV; labelled, not point-in-time)
    paper = O.scaling_fit(R.log_rv_race, input_scale="log_rv")
    race = OE.horse_race_P(R.log_rv_race, horizons=(1, 5, 20), window=500, H=paper["H"],
                           models=("rfsv", "ar5", "ar10", "har"), origins="shared")
    for target in ("log_var", "total_var"):
        m = _search(rf"^P {target}: paper look-ahead fit H ({NUM}) nu ({NUM}); point_in_time (\w+); "
                    rf"H_source (\w+)$", stdout)
        assert_close([float(m.group(1)), float(m.group(2))], [paper["H"], paper["nu"]], rtol=1e-8)
        assert m.group(3) == "False" and m.group(4) == "full_sample"
        rows = re.findall(rf"^P {target} (\S+) (\d+) ({NUM}) n (\d+)$", stdout, re.M)
        assert len(rows) == 12
        for model, h, p, n in rows:
            assert int(n) == race["n_origins"][(model, int(h))] and math.isfinite(float(p))
            if target == "log_var":
                assert_close(float(p), race["P"][(model, int(h))], rtol=1e-7, label=f"{model} {h}")
    tables = (out / "rough_tables.txt").read_text(encoding="utf-8")
    for key in ("Table C.1", "Split-sample H (synthetic", "target log_var", "target total_var"):
        assert key in tables, key
    assert "wrote rough_tables.txt" in stdout


def test_quick_run_matches_the_oracle(run):
    stdout, out, seconds = run
    _check_all(stdout, out, SIZES["quick"])
    assert "data-gated: DLAB_RV_CSV not set" in stdout
    assert "mode: quick (reduced sizes)" in stdout
    print(f"rough_volatility notebook quick run {seconds:.1f} s")


@pytest.mark.slow
def test_full_run_with_a_data_file(tmp_path):
    """Full sizes, plus the data branch fed with a synthetic CSV (read without pandas: review R4-04)."""
    R = Rebuilt((3500, 1, 1))
    dates = np.busday_offset(np.datetime64("2010-01-04"), np.arange(1200), roll="forward")
    csv = tmp_path / "synthetic_rv.csv"
    lines = ["date,rv_test"] + [f"{d},{float(v)!r}" for d, v in zip(dates.astype(str), np.exp(2.0 * R.X[1][:1200]))]
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "figs"
    out.mkdir()
    stdout, out, seconds = _run(out, quick=False, csv=csv)
    _check_all(stdout, out, SIZES["full"])
    assert "data-gated" not in stdout and "mode: full" in stdout
    assert (out / "rough_data_scaling.png").is_file() and (out / "rough_data_vt.png").is_file()
    ref = O.scaling_fit(R.X[1][:1200], input_scale="log_sigma")
    m = _search(r"^Figs 2\.4 / 2\.6 analogue \(data: synthetic_rv\.csv\).*Ĥ = ζ_2/2 = (\d\.\d{4})", stdout)
    assert_close(float(m.group(1)), ref["H"], atol=6e-5)
    print(f"rough_volatility notebook full run {seconds:.1f} s")


def test_notebook_never_imports_pandas():
    """AGENTS.md: pandas only in dlab/data/io.py (notebooks are exempt for matplotlib only; review R4-04)."""
    names = []
    for node in ast.walk(ast.parse(NOTEBOOK.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
            names += [f"{node.module}.{a.name}" for a in node.names]
    assert not [n for n in names if n.split(".")[0] == "pandas" or n.endswith("_from_pandas")], names


def test_notebook_never_imports_dlab_tests():
    text = NOTEBOOK.read_text(encoding="utf-8")
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    assert 'matplotlib.use("Agg")' in text and "DLAB_ROUGH_VOLATILITY_QUICK" in text
