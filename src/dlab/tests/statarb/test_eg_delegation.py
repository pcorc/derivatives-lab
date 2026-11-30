"""statarb ``_engle_granger`` delegates its ADF regression to ``dlab.econometrics`` (contract EC7, §3.1, §3.2).

The delegation must not move a number: ``_engle_granger(resid, lags)`` calls the shared kernel
``econometrics.timeseries_tests._adf_regression(u, regression="n", lags=lags)`` (same design order
[u_{t-1}, du_{t-1} .. du_{t-p}], same ``lstsq`` + ``inv(Z'Z)`` arithmetic), keeps its signature, the legacy dict
keys ``adf_stat``, ``critical_values`` (the asymptotic ``_EG_CRIT``), ``cointegrated_5pct`` (still against
``_EG_CRIT["5%"]``), ``lags`` and ``note`` with identical values, and gains two ADDITIVE keys: ``pvalue``
(MacKinnon 1994, N = 2, constant) and ``critical_values_finite`` (MacKinnon 2010, N = 2, constant, at
T = len(resid) - 1).

Pins (contract §3.2 "statarb bit identity" row; Appendix A "statarb pin", Measured on the Phase 5 code 2cc035c):
``FROZEN_LEGACY_ENGLE_GRANGER`` below is a verbatim copy of the Phase 5 function (minus its dead ``rows = []``
line). The identity tests were written and run green against the UNMODIFIED Phase 5 code first (contract §13.4).
The pin values -3.028303823805545 (lags 1) / -2.9222227328410195 (lags 3) on the AR(1) fixture and
0.37052728581604655 on the two 1500-step walks (0.3705272858160451 on numpy 1.26, a 4e-15 relative spread) are
also reproduced by the independent oracle ``dlab.tests._p6_oracle.econ`` (STATARB-PIN); the tolerance is
rtol 1e-14 (contract §3.2).

The new keys are checked against the oracle's own MacKinnon transcription (``_p6_oracle.econ``), never against
the library.

Phase 8 re-pin (contract §6.1 "G5a-start", §0.3 SA1, §6.2 SA-G10): ``ols_hedge_ratio`` now delegates its fit to
``econometrics.ols`` (pivoted QR), which is not bit-identical to the frozen lstsq arithmetic. The tests that pass a
GIVEN residual to ``_engle_granger`` keep rtol 1e-14; the tests that go through ``ols_hedge_ratio`` compare with the
frozen legacy copy ``_p8_oracle.statarb.legacy_ols_hedge_ratio`` at the SA-G10 tolerances (α, β rtol 1e-12 with
atol 1e-13·max|y|; r², β_se rtol 1e-12; residuals atol 1e-13·max|y|; the EG adf_stat rtol 1e-12).

Sources: Phase 6 interface contract §0.3 EC7, §0.6 (statarb.hedge_ratios, G0 MacKinnon (1991) check), §3.1
(statarb delegation), §3.2, §12 deviation (21); Phase 8 interface contract §0.3 SA1, §6.1 (G5a-start), §6.2
SA-G10; ERRATA MS stale-claims clarification (MacKinnon 1991, Phase 6 additions); SPEC_DERIVATIVES_LAB §3.11
(rung 1, residual-based MacKinnon critical values); catalog MS.C32, MS.C33, GV.C22.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

import dlab.statarb.hedge_ratios as hr
from dlab.statarb.hedge_ratios import _EG_CRIT, _engle_granger, ols_hedge_ratio
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ as O
from dlab.tests._p8_oracle import statarb as O8

#: SA-G10 (Phase 8 contract §6.2): ols_hedge_ratio vs the frozen legacy arithmetic after the EC7 re-routing
SA_G10_RTOL = 1e-12
SA_G10_ATOL_PER_Y = 1e-13

LEGACY_KEYS = ("adf_stat", "critical_values", "cointegrated_5pct", "lags", "note")
LEGACY_NOTE = "MacKinnon asymptotic approximations, N=2, constant in stage-1"
FROZEN_EG_CRIT = {"1%": -3.90, "5%": -3.34, "10%": -3.05}


def FROZEN_LEGACY_ENGLE_GRANGER(resid, lags=1):
    """Verbatim copy of the Phase 5 (2cc035c) ``statarb.hedge_ratios._engle_granger`` body (the dead
    ``rows = []`` line dropped): the frozen reference of the bit-identity pin."""
    u = np.asarray(resid, dtype=float).ravel()
    du = np.diff(u)
    ul = u[:-1]
    cols = [ul[lags:]]
    for i in range(1, lags + 1):
        cols.append(du[lags - i: -i])
    Z = np.column_stack(cols)
    dy = du[lags:]
    coef, *_ = np.linalg.lstsq(Z, dy, rcond=None)
    e = dy - Z @ coef
    s2 = float(e @ e) / (dy.size - Z.shape[1])
    cov = s2 * np.linalg.inv(Z.T @ Z)
    t_rho = float(coef[0] / np.sqrt(cov[0, 0]))
    return {
        "adf_stat": t_rho,
        "critical_values": dict(FROZEN_EG_CRIT),
        "cointegrated_5pct": bool(t_rho < FROZEN_EG_CRIT["5%"]),
        "lags": lags,
        "note": LEGACY_NOTE,
    }


def FROZEN_LEGACY_OLS(y, x):
    """Frozen copy of the Phase 5 ``ols_hedge_ratio`` arithmetic (alpha, beta, residuals, r2, beta_se)."""
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot
    beta_se = float(np.sqrt(ss_res / (y.size - 2) / ((x - x.mean()) ** 2).sum()))
    return float(coef[0]), float(coef[1]), resid, r2, beta_se


def _walk_resid():
    y, x = O.fixture_statarb_walks()
    return FROZEN_LEGACY_OLS(y, x)[2]


def _cases():
    u = O.fixture_statarb_ar1()
    out = [(f"ar1_lags{p}", u, p) for p in range(4)]
    out.append(("walks_lags1", _walk_resid(), 1))
    rng = np.random.default_rng(20261125)
    for k in range(3):
        out.append((f"random_walk_{k}_lags2", np.cumsum(rng.standard_normal(250)), 2))
    return out


CASES = _cases()


# --------------------------------------------------------------------------------------------- #
# bit identity with the frozen legacy copy (written and green on the unmodified Phase 5 code first)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_adf_stat_equals_the_frozen_legacy_copy(case):
    _, u, p = case
    got = _engle_granger(u, lags=p)
    ref = FROZEN_LEGACY_ENGLE_GRANGER(u, lags=p)
    assert_close(got["adf_stat"], ref["adf_stat"], rtol=1e-14, label=f"adf_stat {case[0]}")


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_legacy_keys_and_values_are_unchanged(case):
    _, u, p = case
    got = _engle_granger(u, lags=p)
    ref = FROZEN_LEGACY_ENGLE_GRANGER(u, lags=p)
    for key in LEGACY_KEYS:
        assert key in got, key
    assert got["critical_values"] == FROZEN_EG_CRIT and isinstance(got["critical_values"], dict)
    assert got["cointegrated_5pct"] is ref["cointegrated_5pct"]
    assert got["lags"] == p and got["note"] == LEGACY_NOTE
    assert isinstance(got["adf_stat"], float)


def test_statarb_pin_values():
    """The contract §3.2 / Appendix A pin values (Measured on 2cc035c), reproduced by the independent oracle
    in the same test (STATARB-PIN) and by the delegated function."""
    u = O.fixture_statarb_ar1()
    pin = O.GOLDENS["STATARB-PIN"].values
    for p in range(4):
        oracle = O.adf_regression(u, p, "n")["stat"]
        assert_close(oracle, pin["ar1_adf_n"][p], rtol=1e-14, label=f"oracle pin lags {p}")
        assert_close(_engle_granger(u, lags=p)["adf_stat"], oracle, rtol=1e-14, label=f"lags {p}")
    y, x = O.fixture_statarb_walks()
    walks = ols_hedge_ratio(y, x).engle_granger["adf_stat"]
    # through ols_hedge_ratio (econometrics.ols since Phase 8 EC7): SA-G10 rtol 1e-12; on a GIVEN residual the
    # delegated ADF stays at rtol 1e-14 (test_adf_stat_equals_the_frozen_legacy_copy)
    assert_close(walks, O.engle_granger(y, x, trend="c", lags=1)["stat"], rtol=SA_G10_RTOL, label="walks")
    assert_close(walks, pin["walks_eg_lags1"], rtol=SA_G10_RTOL, label="walks pin")


def test_ols_hedge_ratio_outputs_unchanged():
    """SA-G10 re-pin: ``ols_hedge_ratio`` against the frozen legacy copy of the 7d54a27 arithmetic
    (``_p8_oracle.statarb.legacy_ols_hedge_ratio``, equal to ``FROZEN_LEGACY_OLS``) at the SA-G10 tolerances."""
    y, x = O.fixture_statarb_walks()
    res = ols_hedge_ratio(y, x)
    leg = O8.legacy_ols_hedge_ratio(y, x)
    a, b, resid, r2, se = FROZEN_LEGACY_OLS(y, x)
    assert_close([leg["alpha"], leg["beta"], leg["r2"], leg["beta_se"]], [a, b, r2, se], rtol=1e-15,
                 label="the two frozen copies agree")
    atol = SA_G10_ATOL_PER_Y * float(np.max(np.abs(y)))
    assert_close([res.alpha, res.beta], [a, b], rtol=SA_G10_RTOL, atol=atol, label="alpha, beta")
    assert_close([res.r2, res.beta_se], [r2, se], rtol=SA_G10_RTOL, label="r2, beta_se")
    assert_close(res.residuals, resid, atol=atol, label="residuals")
    ref = FROZEN_LEGACY_ENGLE_GRANGER(resid, lags=1)
    for key in LEGACY_KEYS:
        if key == "adf_stat":
            assert_close(res.engle_granger[key], ref[key], rtol=SA_G10_RTOL, label="ols eg")
        else:
            assert res.engle_granger[key] == ref[key], key
    assert ols_hedge_ratio(y, x, cointegration_test=False).engle_granger == {}
    res3 = ols_hedge_ratio(y, x, adf_lags=3)
    assert_close(res3.engle_granger["adf_stat"], FROZEN_LEGACY_ENGLE_GRANGER(resid, lags=3)["adf_stat"],
                 rtol=SA_G10_RTOL, label="adf_lags 3")


def test_signature_and_constants_unchanged():
    sig = inspect.signature(_engle_granger)
    assert list(sig.parameters) == ["resid", "lags"]
    assert sig.parameters["lags"].default == 1
    assert _EG_CRIT == FROZEN_EG_CRIT
    assert list(inspect.signature(ols_hedge_ratio).parameters) == ["y", "x", "cointegration_test", "adf_lags"]


# --------------------------------------------------------------------------------------------- #
# the delegation (wiring) and the additive keys
# --------------------------------------------------------------------------------------------- #
def test_wiring_engle_granger_calls_the_shared_adf_kernel(monkeypatch):
    """A spy on the econometrics kernel: ``_engle_granger`` calls ``_adf_regression(u, regression="n",
    lags=lags)`` and builds no design itself (EC7)."""
    from dlab.econometrics import timeseries_tests as ts

    calls = []
    real = ts._adf_regression

    def spy(x, *args, **kwargs):
        calls.append((np.array(x, copy=True), args, kwargs))
        return real(x, *args, **kwargs)

    monkeypatch.setattr(ts, "_adf_regression", spy)
    u = O.fixture_statarb_ar1()
    _engle_granger(u, lags=2)
    assert len(calls) == 1
    x, args, kwargs = calls[0]
    bound = inspect.signature(real).bind(x, *args, **kwargs)
    bound.apply_defaults()
    assert bound.arguments["regression"] == "n" and bound.arguments["lags"] == 2
    assert_close(x, u, rtol=1e-15, atol=1e-300, label="kernel input")
    src = inspect.getsource(_engle_granger)
    assert "column_stack" not in src and "lstsq" not in src and "rows = []" not in src


@pytest.mark.parametrize("case", CASES, ids=[c[0] for c in CASES])
def test_additive_pvalue_and_finite_sample_critical_values(case):
    """``pvalue`` = MacKinnon (1994) N = 2 'c' at adf_stat; ``critical_values_finite`` = MacKinnon (2010)
    N = 2 'c' at T = len(resid) - 1 (the statsmodels ``coint`` convention), both from the oracle."""
    _, u, p = case
    got = _engle_granger(u, lags=p)
    assert set(got) == set(LEGACY_KEYS) | {"pvalue", "critical_values_finite"}
    assert isinstance(got["pvalue"], float)
    assert_close(got["pvalue"], O.mackinnon_pvalue(got["adf_stat"], regression="c", n_vars=2),
                 rtol=1e-12, atol=1e-300, label="pvalue")
    crit = O.mackinnon_crit(regression="c", n_vars=2, nobs=np.size(u) - 1)
    assert list(got["critical_values_finite"]) == ["1%", "5%", "10%"]
    assert isinstance(got["critical_values_finite"], dict)
    for lev in ("1%", "5%", "10%"):
        assert_close(got["critical_values_finite"][lev], crit[lev], rtol=1e-13, label=lev)
    # the decision key stays the legacy asymptotic one
    assert got["cointegrated_5pct"] is bool(got["adf_stat"] < FROZEN_EG_CRIT["5%"])


def test_returned_dicts_are_fresh_copies():
    u = O.fixture_statarb_ar1()
    a = _engle_granger(u)
    a["critical_values"]["5%"] = 0.0
    a["critical_values_finite"]["5%"] = 0.0
    b = _engle_granger(u)
    assert b["critical_values"] == FROZEN_EG_CRIT and _EG_CRIT == FROZEN_EG_CRIT
    assert_close(b["critical_values_finite"]["5%"],
                 O.mackinnon_crit(regression="c", n_vars=2, nobs=u.size - 1)["5%"], rtol=1e-13)


def test_mackinnon_citation_corrected_to_1991():
    """ERRATA MS stale-claims clarification (confirmed at G0): the ``_EG_CRIT`` values are MacKinnon (1991)
    Table 1, N = 2, constant, rounded to 2 dp (the oracle's transcription); the source comments cite 1991."""
    src = inspect.getsource(hr)
    assert "MacKinnon (2010) asymptotic critical values" not in src
    assert "MacKinnon (2010) for the EG critical values" not in src
    assert "MacKinnon (1991)" in src
    tau = O.MACKINNON_1991_TAU_INF[("c", 2)]
    for lev, v in FROZEN_EG_CRIT.items():
        assert_close(round(tau[lev], 2), v, atol=1e-12, label=lev)
    # the docstring pins of statarb/test_kalman_point_in_time.py stay
    assert "same-bar" in hr.__doc__ and "beta[t-1]" in hr.__doc__
