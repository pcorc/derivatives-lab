"""The evaluator ``dlab.volforecast.evaluation.evaluate`` and ``EvaluationResult`` (Phase 6 contract §6.1, §6.3).

Rows covered:

* rolling engine (c): a ``PathForecaster`` with a known table reproduces hand-computed targets, forecast totals,
  Patton / normalized QLIKE and MSE losses, summary means, Mincer-Zarnowitz and Diebold-Mariano (rtol 1e-12);
* **NaN and failure policy** (VF7 (d), L10): a ``PathForecaster`` with NaN cells and a 0.0 cell: the 0.0 becomes
  NaN ``nonpositive_forecast``; summary n / n_nan per model; DM on the pairwise finite mask (``n_pairwise``
  recorded) equals a hand computation on the masked rows; zero proxies excluded from the normalized mean;
* **evaluator vs oracle** (G-ROLL): on the oracle-simulated GARCH(1,1) sample (n 3000, W 1000, seed [2026, 63]),
  the true-parameter GARCH(1,1) against EWMA(0.94), no refit: per-origin forecasts, targets and losses equal
  ``_p6_oracle.evaluation.rolling_eval`` (shared origins; rtol 1e-12), and the sanity row DM_HLN < 0 with
  p < 0.05 at H 1 and 5. The row runs twice: with oracle-built test doubles (``_oracle_b5``) and with the
  library's ``garch.ParamForecaster`` (true parameters) / ``ewma.EWMAForecaster`` (gate G4; part of G5). The
  shared-origin uniform-kernel DM_HLN is −2.908 (H 1) / −2.462 (H 5) per the G0-eval note; the contract's printed
  −2.924 / −2.966 belong to the reader's per-horizon Bartlett protocol, and only the sign / p < 0.05 sanity is
  common to both.
* real-model integration: ``garch.GarchForecaster`` (QMLE refits) and ``ewma.EWMAForecaster`` through
  ``evaluate`` on a dated sample: targets, Patton losses, MZ and DM against the oracle; labels and refit ordinals.
* labels (forecast fields → the models' "P-forecast:<id>", targets → the series label, losses / summary / DM →
  both), units, the read-only result tree, ``summary_table()``, and the input policy.

Golden sources: hand arithmetic in-test; ``_p6_oracle.evaluation`` (rolling_eval, mincer_zarnowitz,
diebold_mariano, qlike_*); never the code under test.

Sources: Phase 6 interface contract §0.3 VF7, VF8–VF10, §0.5 (labels), §6.1, §6.3; SPEC_GREEKS §3.9;
SPEC_DERIVATIVES_LAB §3.10 (rolling one-step forecasts, QLIKE, DM); catalog GV.C21; ERRATA GV-24 … GV-26.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from dlab.data import ReturnSeries, RVSeries
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as O
from dlab.tests.volforecast._oracle_b5 import ConstantForecaster, OracleEwma, OracleGarch11
from dlab.volforecast import evaluation as E
from dlab.volforecast import ewma as EW
from dlab.volforecast import garch as G


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


N, W = 60, 10
HS = (1, 3)
RNG = np.random.default_rng([2026, 507])
RV = RNG.uniform(2e-5, 3e-4, N)
RV[[20, 33]] = 0.0                                       # two zero proxies (an unchanged close)
TAB_A = 1e-4 * (1.0 + 0.1 * np.arange(1, 4)[None, :]) + 1e-6 * np.arange(N)[:, None]
TAB_B = RNG.uniform(5e-5, 2e-4, (N, 3))


def _hand(table: np.ndarray, rv: np.ndarray, H: int, origins: np.ndarray):
    f = np.array([sum(table[t, j] for j in range(H)) for t in origins])
    y = np.array([sum(rv[t + j] for j in range(1, H + 1)) for t in origins])
    pat = np.array([yy / ff + math.log(ff) for yy, ff in zip(y, f)])
    nor = np.array([yy / ff - math.log(yy / ff) - 1.0 if yy > 0 else math.nan for yy, ff in zip(y, f)])
    mse = (y - f) ** 2
    return f, y, pat, nor, mse


def _eval(**kw):
    f = {"a": E.PathForecaster(TAB_A, forecaster_id="a"), "b": E.PathForecaster(TAB_B, forecaster_id="b")}
    return E.evaluate(f, rv=kw.pop("rv", RV), proxy="rv", horizons=HS, window=W, **kw)


# --------------------------------------------------------------------------------------------- #
# (c) PathForecaster hand losses
# --------------------------------------------------------------------------------------------- #
def test_path_forecaster_reproduces_hand_targets_forecasts_and_losses():
    res = _eval()
    origins = np.arange(W - 1, N - max(HS))
    assert np.array_equal(res.origins, origins) and res.origin_dates is None
    for key, tab in (("a", TAB_A), ("b", TAB_B)):
        for H in HS:
            f, y, pat, nor, mse = _hand(tab, RV, H, origins)
            assert_close(res.target_tv[H], y, rtol=1e-12, atol=1e-300, label=f"target H {H}")
            assert_close(res.forecast_tv[key][H], f, rtol=1e-12, label=f"forecast {key} H {H}")
            L = res.loss[key][H]
            assert_close(L["patton"], pat, rtol=1e-12, label=f"patton {key} H {H}")
            assert_close(L["mse"], mse, rtol=1e-12, atol=1e-30, label=f"mse {key} H {H}")
            fin = np.isfinite(nor)
            assert np.array_equal(np.isfinite(L["normalized"]), fin)
            assert_close(L["normalized"][fin], nor[fin], rtol=1e-10, atol=1e-14, label=f"normalized {key} H {H}")
            row = next(r for r in res.summary if r.model_id == key and r.horizon == H)
            assert row.n == origins.size and row.n_nan == 0
            assert_close(row.qlike_patton, float(np.mean(pat)), rtol=1e-12)
            assert_close(row.qlike_normalized, float(np.mean(nor[fin])), rtol=1e-10)
            assert row.n_qlike_excluded == int(np.count_nonzero(~fin))
            assert_close(row.mse, float(np.mean(mse)), rtol=1e-12)
            for form, mz in (("ols", row.mz_ols), ("gls", row.mz_gls)):
                ref = O.mincer_zarnowitz(y, f, form=form, h=H)
                assert mz.form == form and mz.lags == ref["lags"] and mz.nobs == origins.size
                assert_close([mz.a, mz.b, mz.wald], [ref["a"], ref["b"], ref["wald"]], rtol=1e-9,
                             label=f"MZ {form} {key} H {H}")
    assert sum(1 for r in res.summary) == 2 * len(HS)
    assert res.summary[0].n_qlike_excluded >= 1                    # the zero proxies are excluded and counted


def test_dm_matrix_equals_the_oracle_on_patton_losses():
    res = _eval()
    for H in HS:
        dm = res.dm[H]
        assert dm.models == ("a", "b") and dm.h == H
        ref = O.diebold_mariano(res.loss["a"][H]["patton"], res.loss["b"][H]["patton"], h=H)
        assert_close(dm.stat_hln[0, 1], ref["stat_hln"], rtol=1e-12)
        assert_close(dm.pvalue[0, 1], ref["pvalue"], rtol=1e-12)
        assert_close(dm.stat_hln[1, 0], -ref["stat_hln"], rtol=1e-12, label="antisymmetric")
        assert_close(dm.pvalue[1, 0], ref["pvalue"], rtol=1e-12)
        assert np.isnan(np.diag(dm.stat_hln)).all() and np.isnan(np.diag(dm.pvalue)).all()
        assert dm.n_pairwise[0, 1] == res.origins.size
        assert not dm.stat_hln.flags.writeable


# --------------------------------------------------------------------------------------------- #
# NaN and failure policy
# --------------------------------------------------------------------------------------------- #
def test_nan_cells_and_a_zero_forecast_follow_the_policy():
    tab = TAB_A.copy()
    tab[12, 0] = np.nan                       # origin 12: NaN at h 1 (every H)
    tab[20, 2] = np.nan                       # origin 20: NaN at h 3 (H 3 only)
    tab[15, 0] = 0.0                          # origin 15: zero forecast at H 1 -> nonpositive_forecast
    tab[16, :] = [-1e-4, 1e-4, 1e-4]          # origin 16: TV(1) < 0 -> nonpositive; TV(3) = 1e-4 > 0
    res = E.evaluate({"a": E.PathForecaster(tab, forecaster_id="a"), "b": E.PathForecaster(TAB_B, forecaster_id="b")},
                     rv=RV, proxy="rv", horizons=HS, window=W)
    o = res.origins
    i = {t: int(np.flatnonzero(o == t)[0]) for t in (12, 15, 16, 20)}
    f1, f3 = res.forecast_tv["a"][1], res.forecast_tv["a"][3]
    assert np.isnan(f1[[i[12], i[15], i[16]]]).all() and np.isfinite(f1[i[20]])
    assert np.isnan(f3[[i[12], i[20]]]).all() and np.isfinite(f3[[i[15], i[16]]]).all()
    nonpos = res.diagnostics["nonpositive_forecasts"]["a"]
    assert nonpos[1] == (15, 16) and nonpos[3] == ()
    assert res.diagnostics["forecast_codes"]["a"][1] == {"nan_in_table": 1, "nonpositive_forecast": 2}
    for H, bad in ((1, (12, 15, 16)), (3, (12, 20))):
        row = next(r for r in res.summary if r.model_id == "a" and r.horizon == H)
        assert row.n_nan == len(bad) and row.n == o.size - len(bad)
        keep = ~np.isin(o, bad)
        _, y, pat, _, mse = _hand(tab, RV, H, o[keep])
        assert_close(row.qlike_patton, float(np.mean(pat)), rtol=1e-12)
        assert_close(row.mse, float(np.mean(mse)), rtol=1e-12)
        assert np.isnan(res.loss["a"][H]["patton"][~keep]).all()
        # DM on the pairwise finite mask
        dm = res.dm[H]
        assert dm.n_pairwise[0, 1] == dm.n_pairwise[1, 0] == int(keep.sum())
        ref = O.diebold_mariano(res.loss["a"][H]["patton"][keep], res.loss["b"][H]["patton"][keep], h=H)
        assert_close(dm.stat_hln[0, 1], ref["stat_hln"], rtol=1e-12)
        # MZ on the model's finite rows
        f_hand = np.array([sum(tab[t, j] for j in range(H)) for t in o[keep]])
        ref_mz = O.mincer_zarnowitz(y, f_hand, form="gls", h=H)
        assert_close(row.mz_gls.b, ref_mz["b"], rtol=1e-9)
        assert row.mz_gls.nobs == int(keep.sum())


def test_mz_that_cannot_be_computed_is_none_with_a_code():
    res = E.evaluate({"c": ConstantForecaster(1e-4, "c")}, rv=RV, proxy="rv", horizons=(1,), window=W)
    row = res.summary[0]
    assert row.mz_ols is None and row.mz_gls is None
    assert row.diagnostics["mz_ols_code"] == row.diagnostics["mz_gls_code"] == "mz_unavailable"
    assert "forecast" in row.diagnostics["mz_ols_reason"] and "forecast" in row.diagnostics["mz_gls_reason"]
    assert math.isfinite(row.qlike_patton)
    assert res.dm[1].models == ("c",) and res.dm[1].stat_hln.shape == (1, 1)


# --------------------------------------------------------------------------------------------- #
# evaluator vs oracle (G-ROLL)
# --------------------------------------------------------------------------------------------- #
def test_evaluator_matches_the_oracle_rolling_evaluation():
    r, _ = O.simulate_garch11(1e-6, 0.08, 0.90, 3000, np.random.default_rng([2026, 63]))
    ref = O.rolling_eval(r, horizons=(1, 5), window=1000)
    res = E.evaluate({"garch": OracleGarch11(), "ewma": OracleEwma()}, returns=r, proxy="squared_returns",
                     horizons=(1, 5), window=1000, refit_every=10 ** 9)
    for H in (1, 5):
        assert np.array_equal(res.origins, ref["origins"][H])
        assert_close(res.target_tv[H], ref["target_tv"][H], rtol=1e-12, label=f"target H {H}")
        for m in ("garch", "ewma"):
            assert_close(res.forecast_tv[m][H], ref["forecast_tv"][m][H], rtol=1e-12, label=f"forecast {m} H {H}")
            # the forecast totals agree to a few ulp (cumsum of the path vs the oracle's closed-form TV); the
            # normalized loss d - log1p(d) ~ d^2/2 amplifies that by 1/|d| near h = f (measured: rel 4e-12 at
            # a 6.8e-9 loss), so it is compared with an absolute tolerance in loss units (typical losses 1e-2)
            atol = {"patton": 1e-25, "normalized": 1e-15, "mse": 1e-22}
            for form in ("patton", "normalized", "mse"):
                assert_close(res.loss[m][H][form], ref["loss"][m][H][form], rtol=1e-12, atol=atol[form],
                             label=f"{form} {m} H {H}")
        dm = res.dm[H]
        g = dm.models.index("garch")
        e = dm.models.index("ewma")
        assert dm.stat_hln[g, e] < 0.0 and dm.pvalue[g, e] < 0.05, (H, dm.stat_hln[g, e], dm.pvalue[g, e])
        assert_close(dm.stat_hln[g, e], ref["dm"][H]["stat_hln"], rtol=1e-10, label=f"DM_HLN H {H}")
        stored = O.GOLDENS["G-ROLL"].values[("shared", H)]
        assert_close(dm.stat_hln[g, e], stored["dm_uniform_hln"], rtol=1e-9, label="stored G-ROLL")
        row = next(x for x in res.summary if x.model_id == "garch" and x.horizon == H)
        assert_close(row.qlike_patton, stored["mean_patton_garch"], rtol=1e-11)
    assert res.point_in_time is True and res.proxy == "squared_returns"


def test_evaluator_with_the_library_param_and_ewma_forecasters_matches_the_oracle():
    """The §6.3 row with the real forecasters (gate G4): ``garch.ParamForecaster`` at the true parameters vs
    ``ewma.EWMAForecaster`` (λ 0.94), no refit, on the oracle GARCH(1,1) sample (n 3000, W 1000): per-origin
    forecasts, targets and losses equal ``_p6_oracle.evaluation.rolling_eval`` (rtol 1e-12; absolute floors in
    loss units as in the double-based row above), DM_HLN < 0 with p < 0.05 at H 1 and 5, equal to the oracle's
    shared-origin uniform-kernel DM (G-ROLL)."""
    r, _ = O.simulate_garch11(1e-6, 0.08, 0.90, 3000, np.random.default_rng([2026, 63]))
    ref = O.rolling_eval(r, horizons=(1, 5), window=1000)
    spec = G.GarchSpec()
    fs = {"garch": G.ParamForecaster(spec, {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90},
                                     forecaster_id="garch"),
          "ewma": EW.EWMAForecaster()}
    res = E.evaluate(fs, returns=r, proxy="squared_returns", horizons=(1, 5), window=1000, refit_every=10 ** 9)
    atol = {"patton": 1e-25, "normalized": 1e-15, "mse": 1e-22}
    for H in (1, 5):
        assert np.array_equal(res.origins, ref["origins"][H])
        assert_close(res.target_tv[H], ref["target_tv"][H], rtol=1e-12, label=f"target H {H}")
        for m in ("garch", "ewma"):
            assert_close(res.forecast_tv[m][H], ref["forecast_tv"][m][H], rtol=1e-12, label=f"forecast {m} H {H}")
            for form in ("patton", "normalized", "mse"):
                assert_close(res.loss[m][H][form], ref["loss"][m][H][form], rtol=1e-12, atol=atol[form],
                             label=f"{form} {m} H {H}")
        dm = res.dm[H]
        g, e = dm.models.index("garch"), dm.models.index("ewma")
        assert dm.stat_hln[g, e] < 0.0 and dm.pvalue[g, e] < 0.05, (H, dm.stat_hln[g, e], dm.pvalue[g, e])
        assert_close(dm.stat_hln[g, e], ref["dm"][H]["stat_hln"], rtol=1e-10, label=f"DM_HLN H {H}")
        assert_close(dm.pvalue[g, e], ref["dm"][H]["pvalue"], rtol=1e-9, label=f"DM p H {H}")
        assert_close(dm.stat_hln[g, e], O.GOLDENS["G-ROLL"].values[("shared", H)]["dm_uniform_hln"], rtol=1e-9)
    assert res.point_in_time is True
    assert res.measures["forecast_tv"] == ("P-forecast:garch11-normal", "P-forecast:ewma")
    assert res.refit_log == {"garch": (0,), "ewma": (0,)}


def test_evaluate_with_a_refitting_garch_forecaster_end_to_end():
    """Real-model integration (gate G4; part of G5): ``garch.GarchForecaster`` (QMLE refits every 50 origins) and
    ``ewma.EWMAForecaster`` through ``evaluate`` on a dated oracle GARCH(1,1) sample (n 700, W 300, H 1 and 5).
    Targets equal hand sums of r² over (t, t + H]; Patton losses, MZ (both forms) and the DM matrix equal the
    G0-eval oracle on the evaluator's own forecast totals (rtol 1e-12 / 1e-9); labels, refit ordinals, the
    point-in-time flag and the V7 table follow the models."""
    n, w, k = 700, 300, 50
    r = O.simulate_garch11(1e-6, 0.08, 0.90, n, np.random.default_rng([2026, 64]))[0]
    dates = np.busday_offset("2023-01-03", np.arange(n), roll="forward").astype("datetime64[D]")
    gid = G.GarchSpec().model_id
    res = E.evaluate({gid: G.GarchForecaster(), "ewma": EW.EWMAForecaster()}, returns=ReturnSeries(dates, r),
                     proxy="squared_returns", horizons=(1, 5), window=w, refit_every=k)
    origins = np.arange(w - 1, n - 5)
    assert np.array_equal(res.origins, origins) and np.array_equal(res.origin_dates, dates[origins])
    assert res.refit_log == {gid: tuple(range(0, origins.size, k)), "ewma": tuple(range(0, origins.size, k))}
    assert res.point_in_time is True and res.lookahead is None
    for H in (1, 5):
        target = np.array([np.sum(r[t + 1: t + 1 + H] ** 2) for t in origins])
        assert_close(res.target_tv[H], target, rtol=1e-12, label=f"target H {H}")
        for m in (gid, "ewma"):
            f = res.forecast_tv[m][H]
            assert np.isfinite(f).all() and (f > 0.0).all()
            assert_close(res.loss[m][H]["patton"], O.qlike_patton(target, f), rtol=1e-12, label=f"patton {m} {H}")
            row = next(x for x in res.summary if x.model_id == m and x.horizon == H)
            assert row.n == origins.size and row.n_nan == 0
            for form, mz in (("gls", row.mz_gls), ("ols", row.mz_ols)):
                ref = O.mincer_zarnowitz(target, f, form=form, h=H)
                assert_close([mz.a, mz.b, mz.wald], [ref["a"], ref["b"], ref["wald"]], rtol=1e-9,
                             label=f"MZ {form} {m} H {H}")
                assert mz.measures["b"] == ("P-forecast:" + ("ewma" if m == "ewma" else gid), "P")
        dm = res.dm[H]
        ref = O.diebold_mariano(res.loss[gid][H]["patton"], res.loss["ewma"][H]["patton"], h=H)
        assert dm.models == (gid, "ewma")
        assert_close(dm.stat_hln[0, 1], ref["stat_hln"], rtol=1e-12, label=f"DM H {H}")
        assert dm.measures["stat_hln"] == ("P-forecast:garch11-normal", "P-forecast:ewma", "P")
    text = res.summary_table()
    assert "garch11-normal" in text and "ewma" in text


# --------------------------------------------------------------------------------------------- #
# labels, units, structure
# --------------------------------------------------------------------------------------------- #
def test_labels_follow_the_models_and_the_series():
    res = _eval()
    assert res.measures["forecast_tv"] == ("P-forecast:a", "P-forecast:b")
    assert res.measures["target_tv"] == ("P",)
    for fld in ("loss", "summary", "dm"):
        assert res.measures[fld] == ("P-forecast:a", "P-forecast:b", "P")
    rv_q = RVSeries(np.busday_offset("2022-01-03", np.arange(N), roll="forward"), RV, "x", measure="Q")
    q = _eval(rv=rv_q)
    assert q.measures["target_tv"] == ("Q",) and q.measures["loss"][-1] == "Q"
    assert q.summary[0].mz_gls.measures["a"] == ("P-forecast:a", "Q")
    assert q.summary[0].measures["qlike_patton"] == ("P-forecast:a", "Q")
    assert q.dm[1].measures["stat_hln"] == ("P-forecast:a", "P-forecast:b", "Q")


def test_units_structure_and_read_only_tree():
    res = _eval()
    for fld in ("horizons", "origins", "origin_dates", "forecast_tv", "target_tv", "loss", "summary", "dm"):
        assert res.units[fld]
    assert res.horizons == HS
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.proxy = "x"
    with pytest.raises(TypeError):
        res.forecast_tv["a"][1] = None
    with pytest.raises(TypeError):
        res.loss["a"][1]["patton"] = None
    assert not res.loss["a"][1]["patton"].flags.writeable and not res.target_tv[1].flags.writeable
    row = res.summary[0]
    for fld in ("n", "n_nan", "qlike_patton", "qlike_normalized", "n_qlike_excluded", "mse"):
        assert row.units[fld]
    assert type(row.qlike_patton) is float and type(row.n) is int
    assert res.refit_log == {"a": tuple(range(0, res.origins.size, 20)), "b": tuple(range(0, res.origins.size, 20))}


def test_summary_table_prints_every_model_and_horizon():
    text = _eval().summary_table()
    assert isinstance(text, str)
    for token in ("QLIKE", "MSE", "MZ", "a", "b", "H"):
        assert token in text
    assert len(text.splitlines()) >= 2 + 2 * len(HS)


def test_dated_series_carry_origin_dates():
    dates = np.busday_offset("2022-01-03", np.arange(N), roll="forward").astype("datetime64[D]")
    res = _eval(rv=RVSeries(dates, RV, "x"))
    assert np.array_equal(res.origin_dates, dates[res.origins])


@pytest.mark.parametrize("kw,match", [
    ({"horizons": ()}, "horizons"),
    ({"horizons": (0,)}, "horizons"),
    ({"horizons": (1, 1)}, "horizons"),
    ({"horizons": (1.0,)}, "horizons"),
    ({"proxy": "range"}, "proxy"),
    ({"proxy": "squared_returns"}, "returns"),
])
def test_input_policy(kw, match):
    args = {"rv": RV, "proxy": "rv", "horizons": HS, "window": W}
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        E.evaluate({"a": E.PathForecaster(TAB_A, forecaster_id="a")}, **args)
    with pytest.raises(ValueError, match="rv"):
        E.evaluate({"a": E.PathForecaster(TAB_A, forecaster_id="a")}, returns=RV, proxy="rv", window=W)


# --------------------------------------------------------------------------------------------- #
# PathForecaster contract
# --------------------------------------------------------------------------------------------- #
def test_path_forecaster_contract():
    pf = E.PathForecaster(TAB_A)
    assert pf.forecaster_id == "path" and not pf.variance_table.flags.writeable
    with pytest.raises(ValueError, match="variance_table"):
        E.PathForecaster(np.ones(5))
    with pytest.raises(ValueError, match="variance_table"):
        E.PathForecaster(np.array([[1e-4, np.inf]]))
    with pytest.raises(ValueError, match="variance_table"):
        E.PathForecaster(np.array([[True, False]]))
    with pytest.raises(ValueError, match="forecaster_id"):
        E.PathForecaster(TAB_A, forecaster_id="has space")
    with pytest.raises(ValueError, match="horizon"):
        E.rolling_origin({"path": pf}, rv=RV, horizon=4, window=W)
    with pytest.raises(ValueError, match="origin"):
        E.rolling_origin({"path": E.PathForecaster(TAB_A[:20])}, rv=RV, horizon=1, window=W)
    rf = E.rolling_origin({"path": pf}, rv=RV, horizon=3, window=W)
    assert_close(rf.variance["path"], TAB_A[rf.origins, :3], rtol=1e-15)
    days = np.busday_offset("2022-01-03", np.arange(N), roll="forward").astype("datetime64[D]")
    rs = ReturnSeries(days, np.random.default_rng([2026, 508]).normal(0, 0.01, N))
    dated = E.rolling_origin({"path": pf}, returns=rs, horizon=1, window=W)
    assert dated.origin_dates[0] == np.datetime64("2022-01-14") == days[W - 1]
