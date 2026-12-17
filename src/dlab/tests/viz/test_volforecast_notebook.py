"""The Phase 6 representative output ``notebooks/volforecast_lab.py`` runs and prints every section (contract §6.2b).

The seeded, synthetic, text-only ``# %%`` script runs top to bottom on a cp1252 console (it switches stdout to
UTF-8) with ``-W error::RuntimeWarning`` and writes ``volforecast_lab.txt`` into ``$DLAB_FIGURE_DIR``
(``tmp_path``; never ``docs/``). The non-slow run uses the reduced sizes behind ``DLAB_VOLFORECAST_LAB_QUICK=1``
(n 900, W 400, k 20, origin step 5); one ``slow`` test runs the full sizes (n 3000, W 1000, k 50, step 1).

Checked here:

* every section header is printed, in order, and the text file holds exactly what was printed; the header states
  that the MASTER BIC heatmap is on ×100 simple returns while dlab fits decimal log returns (compare through
  ``bic_pct``, ERRATA GV-10);
* the data: the notebook's ``garch.simulate`` sample equals the G0-garch oracle's loop simulation on the same
  standard-normal draws (``_p6_oracle.garch.simulate`` with ``z``), so every later oracle check runs on data
  rebuilt independently of the code under test;
* the pre-fit ladder: ADF, KPSS, Ljung-Box and ARCH-LM statistics and p-values equal ``_p6_oracle.econ``;
* the spec-search table: ``bic_pct`` − BIC = 2n ln 100 and BIC = −2ℓ + k ln n (oracle
  ``information_criteria``), the argmin is the smallest converged BIC, the heatmap rows are the BIC column in
  (p, q) order (``arch`` convention, MS-32), and the GARCH(1,1) cell's ℓ equals the oracle log-likelihood at the
  printed fitted parameters;
* the fitted GARCH / GJR / EWMA blocks: ℓ and σ²_{t+1} equal the oracle filter at the printed parameters;
* the forecast term structure equals the oracle closed form (GARCH / GJR, P = α + κ⁻γ + β) or the flat EWMA path;
* the V7 table: the ``true-params`` and ``ewma`` rows (fixed parameters, no fitting) equal
  ``_p6_oracle.evaluation.rolling_eval`` on the same origins (mean Patton QLIKE, the per-row n, the
  true-params-vs-ewma DM_HLN);
* the bridge table: the constant-variance σ_BS and matched ATM call equal ``_p6_oracle.evaluation.bridge_case``
  on every GV-23 calendar, and the GARCH column satisfies σ_BS²·T = TV(n) of the oracle closed form at the printed
  parameters;
* the VRP table: n per expiry from the stdlib session count, the implied leg equals the oracle CBOE strip of the
  flat 20% chain (``mfiv_flat_bs``), TV_P equals the oracle filter-and-forecast at the provider's anchor fit
  (``garch.fit`` on the anchor window: a labelled wiring reference, as in test_vrp.py), and vrp = mfiv − TV/τ;
* the notebook never imports ``dlab.tests`` and needs no extra (numpy + scipy only, so it also runs on the
  numpy-1.26 floor).

Golden sources: ``_p6_oracle.econ``, ``_p6_oracle.garch``, ``_p6_oracle.evaluation`` computed in this test; the
notebook's own printed fitted parameters are inputs to the oracle (the oracle re-derives ℓ and the forecasts
from them), never goldens.

Sources: Phase 6 interface contract §6.2b, §6.3 (viz/test_volforecast_notebook.py), §13.3, §2.3, §3.1, §5.3,
§6.1, §6.2; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9; MASTER §4 item 8; catalog GV.C21, GV.C23, HP.C11, MS.C30;
ERRATA GV-10, MS-32, GV-15, GV-23, HP-21, VS-14, HP-20.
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
from dlab.tests._p6_oracle import econ as OE
from dlab.tests._p6_oracle import evaluation as OV
from dlab.tests._p6_oracle import garch as OG

REPO = pathlib.Path(__file__).resolve().parents[4]
NOTEBOOK = REPO / "notebooks" / "volforecast_lab.py"
NUM = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|nan"
SEED = 20261125
TRUE = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
SIZES = {"quick": {"n": 900, "W": 400, "k": 20, "step": 5}, "full": {"n": 3000, "W": 1000, "k": 50, "step": 1}}
HEADERS = ("1. Data", "2. Pre-fit ladder", "3. Specification search", "4. Fitted parameters",
           "5. Forecast term structure", "6. V7 evaluation table", "7. Bridge sigma_BS", "8. VRP term structure")
S0, K0, R0, Q0 = 100.0, 100.0, 0.04, 0.01
VRP_EXPIRIES = ("2026-12-24", "2027-01-22", "2027-02-19")
VRP_HOLIDAYS = ("2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15")
VRP_STRIKES = np.arange(50.0, 200.0 + 1e-9, 0.5)
ASOF = "2026-11-24"
#: TV_P of two fits of the same window: SLSQP stops anywhere on a flat optimum (log-likelihood equal to 1e-11), so 1-ulp
#: differences move the parameters by up to 3.5e-7 and TV_P by up to 4.4e-8 relative (measured, 30 noise seeds)
TV_RTOL = 2e-7

pytestmark = pytest.mark.skipif(not NOTEBOOK.is_file(), reason="notebooks/ is not part of an installed dlab")


def _run(out: pathlib.Path, quick: bool) -> tuple[str, pathlib.Path, float]:
    env = dict(os.environ)
    env.update({"DLAB_FIGURE_DIR": str(out), "PYTHONIOENCODING": "cp1252"})
    env.pop("DLAB_VOLFORECAST_LAB_QUICK", None)
    if quick:
        env["DLAB_VOLFORECAST_LAB_QUICK"] = "1"
    src = str(REPO / "src")
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    t = time.perf_counter()
    res = subprocess.run([sys.executable, "-W", "error::RuntimeWarning", str(NOTEBOOK)], cwd=str(out),
                         capture_output=True, timeout=900, env=env)
    seconds = time.perf_counter() - t
    err = res.stderr.decode("utf-8", "replace")
    assert res.returncode == 0, err[-3000:]
    assert "Warning" not in err, err[-3000:]
    return res.stdout.decode("utf-8").replace("\r\n", "\n"), out, seconds


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """One reduced-size run (``DLAB_VOLFORECAST_LAB_QUICK=1``): (stdout, out dir, seconds)."""
    return _run(tmp_path_factory.mktemp("volforecast_lab"), quick=True)


def _f(s: str) -> float:
    return float(s)


def _search(pattern: str, text: str) -> re.Match:
    m = re.search(pattern, text, re.M)
    assert m, pattern
    return m


def _returns(n: int) -> np.ndarray:
    """The notebook's sample rebuilt by the oracle's loop simulation on the same seeded N(0, 1) draws
    (``standardized_draws`` for "normal" is ``rng.standard_normal``; burn 500; start at σ̄²)."""
    z = np.random.default_rng(SEED).standard_normal((1, n + 500))[0]
    return np.asarray(OG.simulate(1e-6, (0.08,), (), (0.90,), n, z=z, burn=500)[0], dtype=float)


def _params(stdout: str, model: str) -> dict[str, float]:
    line = _search(rf"^fit {re.escape(model)}: (omega .*)$", stdout).group(1)
    got = {k: _f(v) for k, v in re.findall(rf"(\w+(?:\[\d\])?) ({NUM}) \(se {NUM}\)", line)}
    assert got, line
    return got


def _fit_info(stdout: str, model: str) -> dict[str, float]:
    m = _search(rf"^fit {re.escape(model)}: loglik ({NUM}); persistence ({NUM}); .*sigma2_next ({NUM})$",
                stdout)
    return {"loglik": _f(m.group(1)), "persistence": _f(m.group(2)), "sigma2_next": _f(m.group(3))}


# --------------------------------------------------------------------------------------------- #
# structure
# --------------------------------------------------------------------------------------------- #
def _check_structure(stdout: str, out: pathlib.Path) -> None:
    pos = [stdout.find(h) for h in HEADERS]
    assert all(p >= 0 for p in pos), dict(zip(HEADERS, pos))
    assert pos == sorted(pos)
    assert sorted(p.name for p in out.iterdir()) == ["volforecast_lab.txt"]
    text = (out / "volforecast_lab.txt").read_text(encoding="utf-8")
    body = stdout[: stdout.rfind("\nwrote volforecast_lab.txt")].rstrip("\n")
    assert text.rstrip("\n") == body
    assert "wrote volforecast_lab.txt" in stdout and str(out) in stdout     # never docs/ when the env var is set


def test_every_section_header_is_printed_in_order_and_written(run):
    stdout, out, _ = run
    _check_structure(stdout, out)
    assert "mode: quick (reduced sizes); n 900, window 400, refit_every 20, step 5" in stdout


def test_header_states_the_bic_scale(run):
    stdout = run[0]
    head = stdout[: stdout.find(HEADERS[0])]
    assert "MASTER BIC heatmap is on x100 simple returns" in head
    assert "dlab fits decimal log returns" in head and "bic_pct = BIC + 2n ln 100" in head


def test_the_sample_equals_the_oracle_simulation(run):
    stdout = run[0]
    r = _returns(900)
    m = _search(rf"^sample: n (\d+); 2023-06-14 \.\. 2026-11-24; mean ({NUM}); sd ({NUM}); measure P$", stdout)
    assert int(m.group(1)) == 900
    assert_close(_f(m.group(2)), r.mean(), rtol=1e-6, label="sample mean")
    assert_close(_f(m.group(3)), r.std(ddof=1), rtol=1e-6, label="sample sd")


# --------------------------------------------------------------------------------------------- #
# econometrics
# --------------------------------------------------------------------------------------------- #
def test_prefit_ladder_equals_the_econ_oracle(run):
    stdout = run[0]
    r = _returns(900)
    e = r - r.mean()
    ref = {"adf": OE.adf(r), "kpss": OE.kpss(r), "ljung_box": OE.ljung_box(e), "arch_lm": OE.arch_lm(e)}
    stat_key = {"adf": "stat", "kpss": "stat", "ljung_box": "Q", "arch_lm": "LM"}
    for key, o in ref.items():
        m = _search(rf"^ladder {key}: stat ({NUM}); p ({NUM}); lags (\S+); nobs (\d+); ", stdout)
        assert_close(_f(m.group(1)), o[stat_key[key]], rtol=1e-9, atol=1e-9, label=f"{key} statistic")
        assert_close(_f(m.group(2)), o["pvalue"], atol=5e-7, label=f"{key} p-value")
    assert "ARCH-LM rejects no-ARCH" in stdout


def _spec_rows(stdout: str) -> list[dict]:
    rows = []
    for m in re.finditer(rf"^spec (\S+)\s+(\d)\s+(\d)\s+(\d)\s+({NUM})\s+({NUM})\s+({NUM})\s+(True|False)\s+"
                         r"(True|False)$", stdout, re.M):
        rows.append({"id": m.group(1), "p": int(m.group(2)), "q": int(m.group(3)), "k": int(m.group(4)),
                     "loglik": _f(m.group(5)), "bic": _f(m.group(6)), "bic_pct": _f(m.group(7)),
                     "converged": m.group(8) == "True"})
    return rows


def test_spec_search_table_identities_and_heatmap(run):
    stdout = run[0]
    n = 900
    rows = _spec_rows(stdout)
    assert [(x["p"], x["q"]) for x in rows] == [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]   # MS-32 order
    assert [x["id"] for x in rows] == [OG.model_id(x["p"], 0, x["q"]) for x in rows]
    for x in rows:
        ic = OG.information_criteria(x["loglik"], x["k"], n)
        assert x["k"] == x["p"] + x["q"] + 1
        assert_close(x["bic"], ic["bic"], atol=2e-8, label=f"{x['id']} BIC = -2l + k ln n")
        assert_close(x["bic_pct"], OG.bic_pct(x["bic"], n), atol=2e-8, label=f"{x['id']} bic_pct (GV-10)")
    best = min((x for x in rows if x["converged"]), key=lambda x: x["bic"])
    m = _search(rf"^argmin BIC: p (\d), q (\d), dist normal, mean zero \((\S+)\); BIC ({NUM})$", stdout)
    assert (int(m.group(1)), int(m.group(2)), m.group(3)) == (best["p"], best["q"], best["id"])
    for p in (1, 2):
        vals = [_f(v) for v in _search(rf"^heatmap p {p}: (.*)$", stdout).group(1).split()]
        assert_close(vals, [x["bic"] for x in rows if x["p"] == p], atol=6e-7, label=f"heatmap row p {p}")
    # the GARCH(1,1) cell's log-likelihood is the oracle's at the printed fitted parameters
    g11 = next(x for x in rows if x["id"] == "garch11-normal")
    ll = OG.loglik(_returns(n), _params(stdout, "garch11-normal"))
    assert_close(g11["loglik"], ll, rtol=1e-10, label="garch11 cell loglik")


# --------------------------------------------------------------------------------------------- #
# volforecast core
# --------------------------------------------------------------------------------------------- #
def test_fitted_models_equal_the_oracle_filter(run):
    stdout = run[0]
    r = _returns(900)
    for model, o in (("garch11-normal", 0), ("gjr11-normal", 1)):
        prm = _params(stdout, model)
        info = _fit_info(stdout, model)
        f = OG.filter_variance(r, prm, o=o)
        assert_close(info["loglik"], f["loglik"], rtol=1e-10, label=f"{model} loglik")
        assert_close(info["sigma2_next"], f["sigma2_next"], rtol=1e-9, label=f"{model} sigma2_next")
        P = OG.persistence((prm["alpha[1]"],), (prm["gamma[1]"],) if o else (), (prm["beta[1]"],))
        assert_close(info["persistence"], P, atol=6e-9, label=f"{model} persistence")
    m = _search(rf"^fit ewma: lam 0\.94 \(fixed, not estimated: no SE\); loglik ({NUM}); sigma2_next ({NUM})$",
                stdout)
    s2 = OV.ewma_filter(r, 0.94)
    assert_close(_f(m.group(1)), float(np.sum(OG.normal_loglik_terms(r, s2))), rtol=1e-10, label="ewma loglik")
    assert_close(_f(m.group(2)), 0.94 * s2[-1] + 0.06 * r[-1] ** 2, rtol=1e-10, label="ewma sigma2_next")


def _term_rows(stdout: str, model: str) -> dict[int, tuple[float, float, float]]:
    return {int(m.group(1)): (_f(m.group(2)), _f(m.group(3)), _f(m.group(4)))
            for m in re.finditer(rf"^term {re.escape(model)}\s+(\d+) ({NUM}) ({NUM})\s+({NUM})$", stdout, re.M)}


def test_forecast_term_structure_equals_the_closed_form(run):
    stdout = run[0]
    for model, o in (("garch11-normal", 0), ("gjr11-normal", 1)):
        prm = _params(stdout, model)
        s2n = _fit_info(stdout, model)["sigma2_next"]
        P = OG.persistence((prm["alpha[1]"],), (prm["gamma[1]"],) if o else (), (prm["beta[1]"],))
        path = OG.forecast_closed(s2n, prm["omega"], P, 252)
        tv = OG.total_variance_closed(s2n, prm["omega"], P, 252)
        rows = _term_rows(stdout, model)
        assert sorted(rows) == [1, 5, 10, 21, 63, 126, 252]
        for h, (v, t, vol) in rows.items():
            assert_close([v, t], [path[h - 1], tv[h - 1]], rtol=1e-9, label=f"{model} h {h}")
            assert_close(vol, math.sqrt(252.0 * tv[h - 1] / h), atol=6e-7, label=f"{model} vol h {h}")
    s2n = _search(rf"^fit ewma: .*sigma2_next ({NUM})$", stdout).group(1)
    for h, (v, t, _) in _term_rows(stdout, "ewma").items():
        assert_close([v, t], [_f(s2n), h * _f(s2n)], rtol=1e-10, label=f"ewma flat h {h}")


# --------------------------------------------------------------------------------------------- #
# evaluation, bridge, VRP
# --------------------------------------------------------------------------------------------- #
def _check_v7_rows(stdout: str, size: dict) -> None:
    r = _returns(size["n"])
    ref = OV.rolling_eval(r, horizons=(1, 5), window=size["W"], garch=(1e-6, 0.08, 0.90), ewma_lam=0.94,
                          step=size["step"])
    m = _search(r"^origins (\d+) \((\d+) \.\. (\d+), step (\d+)\)", stdout)
    o = ref["origins"][1]
    assert (int(m.group(1)), int(m.group(2)), int(m.group(3))) == (o.size, int(o[0]), int(o[-1]))
    exact = dict(((mm, int(h)), _f(v)) for mm, h, v in
                 re.findall(rf"(\S+) H (\d) ({NUM})", _search(r"^mean Patton QLIKE \(exact.*$", stdout).group(0)))
    for model, key in (("true-params", "garch"), ("ewma", "ewma")):
        for h in (1, 5):
            mean = float(np.mean(ref["loss"][key][h]["patton"]))
            assert_close(exact[(model, h)], mean, atol=2e-10, rtol=0.0, label=f"{model} H {h} exact")
            row = _search(rf"^{re.escape(model)}\s+{h}\s+(\d+)\s+0\s+({NUM})\s+({NUM})", stdout)
            assert int(row.group(1)) == o.size
            assert_close(_f(row.group(2)), mean, atol=6e-7, label=f"{model} H {h} table")
            norm = float(np.mean(ref["loss"][key][h]["normalized"]))
            assert_close(_f(row.group(3)), norm, atol=6e-7, label=f"{model} H {h} normalized")
    for h in (1, 5):
        cols = _search(rf"^dm H {h} columns: (.*)$", stdout).group(1).split(", ")
        vals = _search(rf"^dm H {h} true-params\s+(.*)$", stdout).group(1).split()
        dm_true_minus_ewma = _f(vals[cols.index("ewma")])
        dm = OV.diebold_mariano(ref["loss"]["garch"][h]["patton"], ref["loss"]["ewma"][h]["patton"], h=h)
        assert_close(dm_true_minus_ewma, dm["stat_hln"], atol=6e-4, label=f"DM_HLN H {h}")


def test_v7_table_fixed_parameter_rows_equal_the_rolling_oracle(run):
    stdout = run[0]
    _check_v7_rows(stdout, SIZES["quick"])
    head = _search(r"^V7 evaluation table \(proxy (\S+); .*lookahead (\S+); point_in_time (\S+)\)$", stdout)
    assert head.groups() == ("squared_returns", "None", "True")


def test_bridge_table_equals_the_gv23_oracle(run):
    stdout = run[0]
    prm = _params(stdout, "garch11-normal")
    s2n = _fit_info(stdout, "garch11-normal")["sigma2_next"]
    P = prm["alpha[1]"] + prm["beta[1]"]
    rows = {m.group(1): m for m in re.finditer(
        rf"^bridge (\S+)\s+(\S+) (\S+)\s+(\d+)\s+(\d+)\s+({NUM})\s+({NUM})\s+({NUM})$", stdout, re.M)}
    assert sorted(rows) == sorted(OV.BRIDGE_CASES)
    for key, m in rows.items():
        asof, expiry, hol = OV.BRIDGE_CASES[key]
        ref = OV.bridge_case(key)
        assert (m.group(2), m.group(3)) == (asof, expiry)
        n = int(m.group(4))
        assert n == ref["n"] == OV.sessions_between_loop(asof, expiry, hol)
        assert_close(int(m.group(5)) / 365.0, ref["T"], rtol=1e-15, label=f"{key} T_cal")
        assert_close(_f(m.group(6)), ref["sigma_bs"], atol=6e-11, label=f"{key} sigma_BS constant")
        assert_close(_f(m.group(7)), ref["call_matched"], atol=6e-7, label=f"{key} ATM call")
        tv = float(OG.total_variance_closed(s2n, prm["omega"], P, n)[-1])
        assert_close(_f(m.group(8)), math.sqrt(tv / ref["T"]), rtol=1e-8, label=f"{key} sigma_BS GARCH")
    assert "bridge labels: P-forecast:constant / black_scholes:forecast_bridge; P-forecast:garch11-normal" in stdout


def _check_vrp(stdout: str, size: dict) -> None:
    from dlab.volforecast import garch as G                       # wiring reference only (the anchor fit)

    n_obs, W, k = size["n"], size["W"], size["k"]
    r = _returns(n_obs)
    t = n_obs - 1
    a = W - 1 + ((t - W + 1) // k) * k
    assert f"origin index {t}, anchor {a})" in stdout
    params = dict(G.fit(r[a - W + 1: a + 1], G.GarchSpec()).params)
    rows = list(re.finditer(rf"^vrp (\d{{4}}-\d\d-\d\d)\s+(\d+)\s+(\d+)\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})"
                            rf"\s+({NUM}) (\S+)$", stdout, re.M))
    assert [m.group(1) for m in rows] == list(VRP_EXPIRIES)
    for m in rows:
        exp = m.group(1)
        tau = OV.year_fraction(ASOF, exp)
        assert_close(int(m.group(2)) / 365.0, tau, rtol=1e-15, label=f"{exp} tau")
        n = int(m.group(3))
        assert n == OV.sessions_between_loop(ASOF, exp, VRP_HOLIDAYS)
        mfiv = OV.mfiv_flat_bs(S0, R0, Q0, 0.20, tau, VRP_STRIKES)
        assert_close(_f(m.group(4)), mfiv, atol=6e-11, label=f"{exp} mfiv = CBOE strip")
        tv = float(OG.forecast_from_returns(r[t - W + 1: t + 1], params, n)["total_variance"][-1])
        tv_nb = _f(m.group(5))
        assert_close(tv_nb, tv, rtol=TV_RTOL, label=f"{exp} TV_P")
        # the remaining columns are arithmetic on the printed TV_P: checked to their printed digits
        ref = OV.vrp(mfiv, tv_nb, tau)
        assert_close(_f(m.group(6)), tv_nb / tau, atol=6e-11, label=f"{exp} TV/tau")
        assert_close(_f(m.group(7)), ref["vrp"], atol=2e-10, label=f"{exp} vrp")
        assert_close(_f(m.group(8)), ref["vrp_vol_points"], atol=6e-7, label=f"{exp} vol points")
        assert m.group(9) == "ok"
    assert ("vrp labels: mfiv ('Q-model-free',); forecast ('P-forecast:garch11-normal',); "
            "vrp ('Q-model-free', 'P-forecast:garch11-normal')") in stdout


def test_vrp_term_structure_equals_the_strip_and_the_oracle_forecast(run):
    _check_vrp(run[0], SIZES["quick"])


# --------------------------------------------------------------------------------------------- #
# source hygiene, runtime, full run
# --------------------------------------------------------------------------------------------- #
def test_notebook_never_imports_dlab_tests_or_an_extra():
    text = NOTEBOOK.read_text(encoding="utf-8")
    names = []
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names.append(node.module or "")
    assert names and not [n for n in names if n.startswith("dlab.tests")], names
    roots = {n.split(".")[0] for n in names}
    assert roots <= {"__future__", "math", "os", "pathlib", "sys", "numpy", "dlab"}, roots


def test_notebook_runtime_is_reported(run):
    print(f"volforecast_lab quick run {run[2]:.1f} s (interpreter start and dlab imports included)")
    assert run[2] < 120.0


@pytest.mark.slow
def test_full_size_run(tmp_path):
    """The full sizes (n 3000, W 1000, k 50, step 1): every section, the written file, the fixed-parameter V7
    rows against the rolling oracle and the VRP table against the strip and the oracle forecast."""
    stdout, out, seconds = _run(tmp_path, quick=False)
    print(f"volforecast_lab full run {seconds:.1f} s")
    _check_structure(stdout, out)
    assert "mode: full; n 3000, window 1000, refit_every 50, step 1" in stdout
    _check_v7_rows(stdout, SIZES["full"])
    _check_vrp(stdout, SIZES["full"])
