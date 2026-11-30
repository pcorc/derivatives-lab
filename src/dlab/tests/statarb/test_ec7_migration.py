"""EC7: ``statarb.ols_hedge_ratio`` / ``rolling_ols`` delegate to ``dlab.econometrics`` (Phase 8 contract §0.3 SA1,
§6.1, §6.2 SA-G10, SA-G11, SA-G12).

Goldens: the **frozen legacy** arithmetic of the Phase 7 checkpoint 7d54a27 in ``_p8_oracle.statarb``
(``legacy_ols_hedge_ratio``, ``legacy_engle_granger_stat``, ``legacy_rolling_ols``), proven against the live
legacy code at G0 (``tests/infra/test_p8_oracle_statarb.py``), on the three EC7 fixtures (independent walks
default_rng(2) n 1500, the level-100 cointegrated pair seed 11, the level-2000 pair seed 12). The delegation is
not bit-identical (pivoted QR vs SVD lstsq; per-window centred sums vs the legacy loop), hence the SA-G10 /
SA-G11 bands:

* SA-G10 ``ols_hedge_ratio``: α, β rtol 1e-12 with atol 1e-13·max|y|; r², β_se rtol 1e-12; residuals atol
  1e-13·max|y|; Engle-Granger adf_stat at lags 0 / 1 / 3 rtol 1e-12; the other EG keys equal.
* SA-G11 ``rolling_ols`` (w 8 / 60 / 250): β, α atol 1e-13·(max|y| + |β|·max|x|) + rtol 1e-10; NaN masks equal;
  window < 8 refused with the legacy message; the pinned docstring text kept.
* SA-G12 behaviour changes (CHANGELOG, regression tests): NaN into ``ols_hedge_ratio`` raises (legacy β NaN);
  ±inf into ``rolling_ols`` raises (legacy NaN windows); a constant ``x`` into ``ols_hedge_ratio`` raises naming
  ``x`` (legacy min-norm β with an inf / NaN β_se).

Wiring tests (``test_wiring_*``) spy on the econometrics functions and are paired with the oracle checks above.

Sources: Phase 8 interface contract §0.3 SA1, SA6, SA7, §6.1, §6.2 (SA-G10, SA-G11, SA-G12), §13.4; Phase 6
contract EC1, EC7, deviation (21); catalog MS.C33; IMPLEMENTATION_PLAN §4 Phase 8 (statarb OLS onto
econometrics.regression).
"""
from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import pytest

from dlab.statarb import hedge_ratios as hr
from dlab.statarb.hedge_ratios import OLSResult, _engle_granger, hedge_ratio_report, ols_hedge_ratio, rolling_ols
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O

FIXTURES = {"walks": O.walks_fixture, "coint_level100": O.coint_level100_fixture,
            "high_level2000": O.high_level2000_fixture}
LEGACY_EG_KEYS = ("critical_values", "cointegrated_5pct", "lags", "note", "critical_values_finite")


# --------------------------------------------------------------------------------------------- #
# SA-G10: ols_hedge_ratio vs the frozen legacy arithmetic
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(FIXTURES))
def test_ols_hedge_ratio_matches_the_frozen_legacy_within_sa_g10(name):
    y, x = FIXTURES[name]()
    leg = O.legacy_ols_hedge_ratio(y, x)
    atol = 1e-13 * float(np.max(np.abs(y)))
    for lags in (0, 1, 3):
        res = ols_hedge_ratio(y, x, adf_lags=lags)
        assert isinstance(res, OLSResult)
        assert_close(res.alpha, leg["alpha"], rtol=1e-12, atol=atol, label=f"{name} alpha")
        assert_close(res.beta, leg["beta"], rtol=1e-12, atol=atol, label=f"{name} beta")
        assert_close(res.r2, leg["r2"], rtol=1e-12, label=f"{name} r2")
        assert_close(res.beta_se, leg["beta_se"], rtol=1e-12, label=f"{name} beta_se")
        assert_close(res.residuals, leg["residuals"], atol=atol, label=f"{name} residuals")
        stat = O.legacy_engle_granger_stat(leg["residuals"], lags)
        assert_close(res.engle_granger["adf_stat"], stat, rtol=1e-12, label=f"{name} EG lags {lags}")
        ref = _engle_granger(leg["residuals"], lags=lags)
        for key in LEGACY_EG_KEYS:
            assert res.engle_granger[key] == ref[key], (name, lags, key)
        assert_close(res.engle_granger["pvalue"], ref["pvalue"], rtol=1e-9, atol=1e-300, label="pvalue")


def test_ols_hedge_ratio_types_and_fields_are_unchanged():
    y, x = O.coint_level100_fixture()
    res = ols_hedge_ratio(y, x)
    assert [f for f in OLSResult.__dataclass_fields__] == ["alpha", "beta", "residuals", "r2", "beta_se",
                                                         "engle_granger"]
    for k in ("alpha", "beta", "r2", "beta_se"):
        assert type(getattr(res, k)) is float, k
    assert isinstance(res.residuals, np.ndarray) and res.residuals.shape == y.shape
    assert res.residuals.flags.writeable                      # a plain array, as before
    assert list(inspect.signature(ols_hedge_ratio).parameters) == ["y", "x", "cointegration_test", "adf_lags"]
    assert ols_hedge_ratio(y, x, cointegration_test=False).engle_granger == {}


def test_ols_hedge_ratio_keeps_the_length_rule():
    y, x = O.walks_fixture(20)
    with pytest.raises(ValueError, match="length >= 8"):
        ols_hedge_ratio(y[:7], x[:7])
    with pytest.raises(ValueError, match="equal-length"):
        ols_hedge_ratio(y, x[:-1])
    ols_hedge_ratio(y[:8], x[:8], cointegration_test=False)


def test_engle_granger_on_a_given_residual_is_unchanged():
    """SA-G10: ``_engle_granger(resid)`` on a GIVEN residual stays at rtol 1e-14 (unchanged code path)."""
    for name, fx in FIXTURES.items():
        resid = O.legacy_ols_hedge_ratio(*fx())["residuals"]
        for lags in (0, 1, 3):
            assert_close(_engle_granger(resid, lags=lags)["adf_stat"], O.legacy_engle_granger_stat(resid, lags),
                         rtol=1e-14, label=f"{name} lags {lags}")


def test_wiring_ols_hedge_ratio_calls_econometrics_ols(monkeypatch):
    from dlab.econometrics import regression as R

    calls = []
    real = R.ols

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(R, "ols", spy)
    y, x = O.coint_level100_fixture()
    res = ols_hedge_ratio(y, x, cointegration_test=False)
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert kwargs.get("add_constant") is True
    fit = real(*args, **kwargs)
    # the call is on the centred series (review R2-4): alpha = ybar - beta xbar + the centred intercept
    assert_close([float(np.mean(args[0])), float(np.mean(args[1]))], [0.0, 0.0], atol=1e-12 * float(np.max(y)),
                 label="centred args")
    assert_close(res.beta, float(fit.params[1]), rtol=1e-15, label="wiring beta")
    assert_close(res.alpha, float(np.mean(y)) - res.beta * float(np.mean(x)) + float(fit.params[0]),
                 rtol=1e-15, label="wiring alpha")
    assert_close(res.beta_se, float(fit.bse[1]), rtol=1e-15, label="wiring se")
    assert_close(res.r2, fit.r2, rtol=1e-15, label="wiring r2")
    src = inspect.getsource(ols_hedge_ratio)
    assert "lstsq" not in src and "column_stack" not in src


# --------------------------------------------------------------------------------------------- #
# SA-G11: rolling_ols vs the frozen legacy loop
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", list(FIXTURES))
@pytest.mark.parametrize("w", [8, 60, 250])
def test_rolling_ols_matches_the_frozen_legacy_within_sa_g11(name, w):
    y, x = FIXTURES[name]()
    leg = O.legacy_rolling_ols(y, x, window=w)
    got = rolling_ols(y, x, window=w)
    assert set(got) >= {"alpha", "beta", "window"} and got["window"] == w
    nan = np.isnan(leg["beta"])
    assert np.array_equal(np.isnan(got["beta"]), nan) and np.array_equal(np.isnan(got["alpha"]), nan)
    m = ~nan
    scale = 1e-13 * (np.max(np.abs(y)) + np.abs(leg["beta"][m]) * np.max(np.abs(x)))
    for key in ("beta", "alpha"):
        err = np.abs(got[key][m] - leg[key][m])
        bound = scale + 1e-10 * np.abs(leg[key][m])
        assert np.all(err <= bound), (name, w, key, float(np.max(err / bound)))


def test_rolling_ols_additive_keys_and_plain_arrays():
    y, x = O.coint_level100_fixture()
    got = rolling_ols(y, x, window=60)
    assert set(got) == {"alpha", "beta", "window", "se_beta", "n_obs"}
    for k in ("alpha", "beta", "se_beta", "n_obs"):
        assert isinstance(got[k], np.ndarray) and got[k].shape == y.shape and got[k].flags.writeable, k
    assert np.isnan(got["se_beta"][:59]).all() and np.isfinite(got["se_beta"][59:]).all()
    assert_close(got["n_obs"][59:], 60.0, atol=1e-15)
    assert list(inspect.signature(rolling_ols).parameters) == ["y", "x", "window"]
    assert inspect.signature(rolling_ols).parameters["window"].default == 60


def test_rolling_ols_window_rule_and_docstring_are_kept():
    y, x = O.walks_fixture(100)
    for w in (7, 0, 101):
        with pytest.raises(ValueError, match="need 8 <= window <= len"):
            rolling_ols(y, x, window=w)
    for doc in (rolling_ols.__doc__, hr.__doc__):
        assert "same-bar" in doc and "beta[t-1]" in doc


def test_rolling_ols_constant_x_window_gives_nan_like_legacy():
    y, x = O.walks_fixture(20)
    xc = x.copy()
    xc[:10] = 5.0
    got = rolling_ols(y, xc, window=8)
    leg = O.legacy_rolling_ols(y, xc, window=8)
    assert np.array_equal(np.isnan(got["beta"]), np.isnan(leg["beta"]))
    assert math.isnan(got["beta"][8]) and math.isfinite(got["beta"][19])


def test_rolling_ols_nan_window_gives_nan_like_legacy():
    y, x = O.coint_level100_fixture()
    yn = y.copy()
    yn[100] = np.nan
    got = rolling_ols(yn, x, window=60)
    leg = O.legacy_rolling_ols(yn, x, window=60)
    assert np.array_equal(np.isnan(got["beta"]), np.isnan(leg["beta"]))
    assert np.isnan(got["beta"][100:160]).all() and np.isfinite(got["beta"][160])


def test_rolling_ols_is_point_in_time():
    """SA6: a future perturbation leaves earlier outputs bit-identical (identity of computation)."""
    y, x = O.coint_level100_fixture()
    a = rolling_ols(y, x, window=60)
    y2 = y.copy()
    y2[500:] += 7.0
    b = rolling_ols(y2, x, window=60)
    np.testing.assert_array_equal(a["beta"][:500], b["beta"][:500])
    np.testing.assert_array_equal(a["alpha"][:500], b["alpha"][:500])
    assert abs(a["beta"][500] - b["beta"][500]) > 1e-9


def test_wiring_rolling_ols_calls_econometrics_rolling_ols(monkeypatch):
    from dlab.econometrics import regression as R

    calls = []
    real = R.rolling_ols

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return real(*args, **kwargs)

    monkeypatch.setattr(R, "rolling_ols", spy)
    y, x = O.coint_level100_fixture()
    got = rolling_ols(y, x, window=60)
    assert len(calls) == 1 and calls[0][1].get("window") == 60
    ref = real(y, x, window=60)
    for k in ("alpha", "beta", "se_beta", "n_obs"):
        np.testing.assert_array_equal(got[k], np.asarray(getattr(ref, k)))
    assert "sum()" not in inspect.getsource(rolling_ols)


# --------------------------------------------------------------------------------------------- #
# SA-G12: behaviour changes (regression tests first)
# --------------------------------------------------------------------------------------------- #
def test_nan_into_ols_hedge_ratio_now_raises():
    """Legacy returned β = NaN silently; econometrics.ols raises naming y (or X)."""
    y, x = O.coint_level100_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        leg = O.legacy_ols_hedge_ratio(np.where(np.arange(y.size) == 5, np.nan, y), x)
    assert math.isnan(leg["beta"])                            # the legacy defect
    for yy, xx, who in ((np.where(np.arange(y.size) == 5, np.nan, y), x, "y"),
                        (y, np.where(np.arange(x.size) == 9, np.nan, x), "x|X")):
        with pytest.raises(ValueError, match=who):
            ols_hedge_ratio(yy, xx)


def test_inf_into_rolling_ols_now_raises():
    y, x = O.coint_level100_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                      # the legacy loop warns on inf - inf
        leg = O.legacy_rolling_ols(np.where(np.arange(y.size) == 5, np.inf, y), x, window=60)
    assert np.isnan(leg["beta"][5:65]).all()                  # the legacy NaN windows
    with pytest.raises(ValueError, match="y"):
        rolling_ols(np.where(np.arange(y.size) == 5, np.inf, y), x, window=60)
    with pytest.raises(ValueError, match="x"):
        rolling_ols(y, np.where(np.arange(x.size) == 5, -np.inf, x), window=60)


def test_inf_into_ols_hedge_ratio_raises():
    y, x = O.coint_level100_fixture()
    with pytest.raises(ValueError, match="y"):
        ols_hedge_ratio(np.where(np.arange(y.size) == 5, np.inf, y), x)


def test_constant_x_into_ols_hedge_ratio_raises_naming_x():
    y, _ = O.coint_level100_fixture()
    x = np.full(y.size, 3.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        leg = O.legacy_ols_hedge_ratio(y, x)                  # legacy min-norm beta with inf / NaN beta_se
    assert not math.isfinite(leg["beta_se"])
    with pytest.raises(ValueError, match=r"\bx\b"):
        ols_hedge_ratio(y, x)


def test_hedge_ratio_report_still_runs_on_the_fixtures():
    y, x = O.coint_level100_fixture()
    rep = hedge_ratio_report(y, x, window=60)
    leg = O.legacy_ols_hedge_ratio(y, x)
    assert_close(rep["ols"]["beta"], leg["beta"], rtol=1e-12, atol=1e-13 * float(np.max(np.abs(y))))
    assert_close(rep["rolling_ols_last"]["beta"], O.legacy_rolling_ols(y, x, 60)["beta"][-1], rtol=1e-10)
