"""CalibrationResult fields, labels, immutability, persistence, model_smile and forward (contract §3.2 "CH9
result" row; CH9; gate G2a). Model IVs at the fitted parameters are checked against the toy closed form."""
from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from dlab.calibration.least_squares import (CalibrationProblem, CalibrationResult, ModelSpec, QuoteSet,
                                            StartRecord, VOL_POINTS, calibrate)
from dlab.core.result import validate_measure
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, toy_iv, toy_price, toy_quotes

ARRAY_FIELDS = ("x", "slice_taus", "slice_F", "slice_DF", "tau", "K", "k", "right", "weight", "market_iv",
                "model_iv", "iv_error", "residuals", "jacobian", "singular_values", "cov", "corr")


def _fit(kind="price", weights="vega"):
    d, iv = toy_quotes()
    q = QuoteSet.from_arrays(tau=d.tau, K=d.K, F=d.F, DF=d.DF, right=np.where(d.call, "call", "put"), iv=iv,
                             S=d.S, weights=weights, asof="2026-01-02T21:00:00Z", underlying="SYN",
                             snapshot_id="toy:1")
    fn = {"iv_slice": toy_iv} if kind == "iv" else {"price_slice": toy_price}
    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, **fn)
    pr = CalibrationProblem(quotes=q, model=spec)
    return calibrate(pr, scope="joint", n_starts=2, seed=0), spec, d


def test_fields_match_the_contract_field_list():
    names = [f.name for f in dataclasses.fields(CalibrationResult)]
    assert names == [
        "model_id", "param_names", "free", "fixed", "params", "x", "status", "success", "message", "scope",
        "slice_taus", "slice_F", "slice_DF", "S", "cost", "rmse_iv", "rmse_vol_pts", "rmse_weighted", "tau", "K",
        "k", "right", "weight", "market_iv", "model_iv", "iv_error", "residuals", "space", "weights_kind", "loss",
        "jacobian", "cond_n", "singular_values", "weakest_direction", "se", "se_kind", "se_classical",
        "se_sandwich", "cov", "corr", "at_bound", "unidentified", "high_corr_pairs", "rel_se_gt1", "identified",
        "starts", "n_model_calls", "n_residual_evals", "n_penalized_evals", "penalized_at_solution", "seed_info",
        "asof", "underlying", "snapshot_id", "measures", "units", "warnings", "diagnostics", "model"]
    assert [f.name for f in dataclasses.fields(StartRecord)] == [
        "index", "kind", "x0", "x", "cost", "success", "status", "message", "nfev", "n_model_calls"]
    model_field = {f.name: f for f in dataclasses.fields(CalibrationResult)}["model"]
    assert model_field.repr is False and model_field.default is None


def test_labels_types_and_immutability():
    res, spec, _ = _fit()
    assert res.measures["params"] == ("Q-model:toy",)
    assert res.measures["model_iv"] == ("Q-model:toy",)
    for key in ("se", "se_classical", "se_sandwich", "cov", "corr"):
        assert res.measures[key] == ("Q-model:toy",)
    assert res.measures["market_iv"] == ("traded",)
    for key in ("residuals", "iv_error", "rmse_iv", "rmse_vol_pts", "rmse_weighted"):
        assert res.measures[key] == ("Q-model:toy", "traded")
    for labels in res.measures.values():
        for lab in labels:
            validate_measure(lab)
    for name in ARRAY_FIELDS:
        assert not getattr(res, name).flags.writeable, name
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.cost = 0.0
    with pytest.raises(TypeError):
        res.params["a"] = 1.0
    for name in ("S", "cost", "rmse_iv", "rmse_vol_pts", "rmse_weighted", "cond_n"):
        assert type(getattr(res, name)) is float, name
    assert res.model is spec
    assert " model=" not in repr(res) and "(model=" not in repr(res)
    assert res.asof == np.datetime64("2026-01-02T21:00:00", "us")
    assert res.snapshot_id == "toy:1" and res.underlying == "SYN"


def test_rmse_reproduces_from_the_per_quote_fields():
    res, _, d = _fit()
    err = res.model_iv - res.market_iv
    assert_close(res.iv_error, err, atol=1e-17, rtol=1e-12)
    assert_close(res.rmse_iv, np.sqrt(np.mean(err**2)), atol=1e-17, rtol=1e-12)
    assert_close(res.rmse_vol_pts, VOL_POINTS * res.rmse_iv, atol=1e-17, rtol=1e-12)
    w = res.weight
    assert_close(res.rmse_weighted, np.sqrt(np.sum(w * err**2) / np.sum(w)), atol=1e-17, rtol=1e-12)
    assert_close(res.cost, 0.5 * np.sum(res.residuals**2), atol=1e-30, rtol=1e-12)
    assert_close(res.k, np.log(d.K / d.F), rtol=1e-13, atol=1e-16)
    assert_close(res.slice_F, np.unique(d.F), rtol=1e-15)
    assert res.jacobian.shape == (d.n, 2) and res.cov.shape == (2, 2)


def test_record_round_trip_through_json():
    res, spec, _ = _fit()
    rec = res.to_record()
    assert "model" not in rec
    assert "measures" in rec
    back = json.loads(json.dumps(rec, allow_nan=False))
    rebuilt = CalibrationResult.from_record(back, model=spec)
    assert json.loads(json.dumps(rebuilt.to_record(), allow_nan=False)) == back
    assert rebuilt.model is spec
    for name in ARRAY_FIELDS:
        a, b = getattr(res, name), getattr(rebuilt, name)
        assert a.shape == b.shape, name
        if a.dtype.kind == "f":
            assert np.array_equal(a, b, equal_nan=True), name
        else:
            assert np.array_equal(a, b), name
    assert dict(rebuilt.params) == dict(res.params) and rebuilt.asof == res.asof
    K = np.array([90.0, 100.0, 110.0])
    assert_close(rebuilt.model_smile(K, 0.5), res.model_smile(K, 0.5), rtol=1e-12)
    bare = CalibrationResult.from_record(back)
    assert bare.model is None
    with pytest.raises(ValueError, match="model"):
        bare.model_smile(100.0, 0.5)


@pytest.mark.parametrize("kind", ["iv", "price"])
def test_model_smile_matches_the_closed_form_and_follows_r1(kind):
    res, _, d = _fit(kind)
    a, b = res.params["a"], res.params["b"]
    F = res.forward(0.5)
    assert isinstance(F, float)
    assert_close(F, d.S * np.exp((d.r - d.q) * 0.5), rtol=1e-14)
    K = np.array([80.0, 95.0, F, 104.0, 118.0])
    assert_close(res.model_smile(K, 0.5), a + b * np.log(K / F), rtol=1e-10)
    v = res.model_smile(100.0, 0.5)
    assert isinstance(v, float)
    one = res.model_smile([100.0], 0.5)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    grid = res.model_smile(np.array([[90.0], [110.0]]), np.array([0.25, 1.0]))
    assert grid.shape == (2, 2)
    for i, Kq in enumerate((90.0, 110.0)):
        for j, t in enumerate((0.25, 1.0)):
            Ft = d.S * np.exp((d.r - d.q) * t)
            assert_close(grid[i, j], a + b * np.log(Kq / Ft), rtol=1e-10)
    iv, info = res.model_smile(K, 0.5, return_info=True)
    assert info["measure"] == "Q-model:toy" and info["code"].shape == K.shape
    assert np.all(info["code"] == "ok")
    nan_cell = res.model_smile(np.array([np.nan, 100.0]), 0.5)
    assert np.isnan(nan_cell[0]) and np.isfinite(nan_cell[1])


def test_model_smile_and_forward_validation():
    res, _, _ = _fit()
    with pytest.raises(ValueError, match="tau"):
        res.model_smile(100.0, 0.3)                 # not a fitted slice
    with pytest.raises(ValueError, match="tau"):
        res.forward(0.3)
    with pytest.raises(ValueError, match="K"):
        res.model_smile(np.inf, 0.5)
    with pytest.raises(ValueError, match="K"):
        res.model_smile(-1.0, 0.5)
    with pytest.raises(ValueError, match="tau"):
        res.model_smile(100.0, np.inf)
    with pytest.raises(ValueError, match="return_info"):
        res.model_smile(100.0, 0.5, return_info=1)


def test_non_invertible_model_price_gives_nan_with_code():
    """A price at the arbitrage bound is not invertible: NaN plus the implied_vol code (CH9)."""
    d, iv = toy_quotes()
    q = QuoteSet.from_arrays(tau=d.tau, K=d.K, F=d.F, DF=d.DF, right=np.where(d.call, "call", "put"), iv=iv,
                             S=d.S)

    def price(params, *, tau, K, F, DF, right, S):
        K = np.asarray(K, float)
        px = toy_price(params, tau=tau, K=K, F=F, DF=DF, right=right, S=S)
        deep = K < 0.05 * F                         # a 1%-strike leg priced at intrinsic (zero for the put)
        return np.where(deep, 0.0, px)

    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, price_slice=price)
    res = calibrate(CalibrationProblem(quotes=q, model=spec), scope="joint", n_starts=1)
    F = res.forward(0.5)
    iv_q, info = res.model_smile(np.array([0.01 * F, F]), 0.5, return_info=True)
    assert np.isnan(iv_q[0]) and info["code"][0] != "ok"
    assert_close(iv_q[1], oc.iv_bisect(oc.black(F, F, 0.5, res.params["a"], 1.0), F, F, 0.5, 1.0),
                 rtol=1e-10)


def test_slice_fits_record_round_trip_and_labels():
    """G2: SliceFits.to_record / from_record (children as CalibrationResult records), including an
    "insufficient_quotes" child with NaN parameters and no starts."""
    from dlab.calibration.least_squares import SliceFits
    d, iv = toy_quotes()
    keep = np.ones(d.n, bool)
    keep[np.flatnonzero(d.tau == 1.0)[1:]] = False
    ds = d.select(keep)
    q = QuoteSet.from_arrays(tau=ds.tau, K=ds.K, F=ds.F, DF=ds.DF, right=np.where(ds.call, "call", "put"),
                             iv=iv[keep], S=ds.S, asof="2026-01-02T21:00:00Z", snapshot_id="toy:1")
    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, iv_slice=toy_iv)
    fits = calibrate(CalibrationProblem(quotes=q, model=spec), n_starts=1)
    assert list(fits.status) == ["converged", "converged", "insufficient_quotes"]
    for labs in fits.measures.values():
        for lab in labs:
            validate_measure(lab)
    with pytest.raises(dataclasses.FrozenInstanceError):
        fits.model_id = "x"
    with pytest.raises(ValueError):
        fits.params_table[0, 0] = 1.0
    rec = fits.to_record()
    assert rec["record_type"] == "SliceFits" and "model" not in rec and "measures" in rec
    back = json.loads(json.dumps(rec, allow_nan=False))
    rebuilt = SliceFits.from_record(back, model=spec)
    assert json.loads(json.dumps(rebuilt.to_record(), allow_nan=False)) == back
    assert np.array_equal(rebuilt.params_table, fits.params_table, equal_nan=True)
    assert list(rebuilt.status) == list(fits.status) and rebuilt.warnings == fits.warnings
    assert all(r.model is spec for r in rebuilt.results) and rebuilt.model is spec
    K = np.array([95.0, 105.0])
    assert_close(rebuilt.model_smile(K, 0.25), fits.model_smile(K, 0.25), rtol=1e-12)
    nan_smile = fits.model_smile(K, 1.0, return_info=True)    # the failed slice: NaN with a code
    assert np.all(np.isnan(nan_smile[0])) and set(nan_smile[1]["code"].tolist()) == {"params_unavailable"}
    with pytest.raises(ValueError, match="model"):
        SliceFits.from_record(back).model_smile(100.0, 0.25)
    with pytest.raises(ValueError, match="record"):
        SliceFits.from_record(fits.results[0].to_record())
