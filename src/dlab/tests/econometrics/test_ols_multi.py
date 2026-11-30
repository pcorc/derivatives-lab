"""``dlab.econometrics.regression.ols_multi``: m responses on one design (Phase 8 contract §0.3 SA2, §6.1, §6.2
SA-G17).

Goldens: the numpy ``lstsq`` oracle ``_p8_oracle.statarb.ols_multi_lstsq`` and ``scipy.linalg.lstsq`` in the test
(independent of the code under test); wiring: each column equals ``econometrics.ols(Y[:, j], X)`` (the module's
single-response OLS, same pivoted-QR rule) at rtol 1e-12. Also: the rank rule (a duplicated / zero column raises
naming it), ``missing="drop"`` bookkeeping, labels, read-only arrays, the input policy (D-inf, bools, shapes).

Sources: Phase 8 interface contract §0.3 SA2, §6.1 (``econometrics/regression.py`` [X append-only]), §6.2 SA-G17;
Phase 6 contract EC1, EC2 (rank rule), EC8 (labels); ERRATA GV-12 (zero column).
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy import linalg

from dlab.data.schemas import ReturnSeries
from dlab.econometrics import regression as R
from dlab.econometrics.regression import MultiOLS, ols, ols_multi
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


def _design(n=120, k=3, m=4, seed=5):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, k)) * np.array([1.0, 30.0, 0.01])[:k]
    B = rng.standard_normal((k, m))
    Y = 0.3 + X @ B + 0.1 * rng.standard_normal((n, m))
    return Y, X


def test_sa_g17_equals_the_lstsq_oracle():
    Y, X = _design()
    res = ols_multi(Y, X)
    ref = O.ols_multi_lstsq(Y, X, add_constant=True)
    assert isinstance(res, MultiOLS)
    assert res.params.shape == (4, 4) and res.resid.shape == (120, 4) and res.r2.shape == (4,)
    assert_close(res.params, ref["params"], rtol=1e-12, atol=1e-14, label="params vs lstsq")
    assert_close(res.resid, ref["resid"], atol=1e-13 * float(np.max(np.abs(Y))), label="resid vs lstsq")
    assert_close(res.r2, ref["r2"], rtol=1e-12, label="r2 vs lstsq")
    Z = np.column_stack([np.ones(120), X])
    assert_close(res.params, linalg.lstsq(Z, Y)[0], rtol=1e-12, atol=1e-14, label="params vs scipy")
    assert res.names == ("const", "x0", "x1", "x2") and res.nobs == 120 and res.k == 4 and res.m == 4


def test_wiring_columns_equal_single_response_ols():
    Y, X = _design()
    res = ols_multi(Y, X)
    for j in range(Y.shape[1]):
        one = ols(Y[:, j], X, add_constant=True)
        assert_close(res.params[:, j], one.params, rtol=1e-12, atol=1e-15, label=f"params col {j}")
        assert_close(res.resid[:, j], one.resid, atol=1e-14 * float(np.max(np.abs(Y))), label=f"resid col {j}")
        assert_close(res.r2[j], one.r2, rtol=1e-12, label=f"r2 col {j}")


def test_no_constant_uses_the_uncentred_r2():
    Y, X = _design(m=2)
    res = ols_multi(Y, X, add_constant=False)
    ref = linalg.lstsq(X, Y)[0]
    assert_close(res.params, ref, rtol=1e-12, atol=1e-14)
    E = Y - X @ ref
    assert_close(res.r2, 1.0 - (E ** 2).sum(axis=0) / (Y ** 2).sum(axis=0), rtol=1e-12)
    assert res.diagnostics["r2_kind"] == "uncentred" and res.names == ("x0", "x1", "x2")


def test_one_dimensional_inputs_and_intercept_only():
    Y, X = _design(m=1)
    a = ols_multi(Y[:, 0], X[:, 0])
    assert a.params.shape == (2, 1) and a.m == 1
    assert_close(a.params[:, 0], ols(Y[:, 0], X[:, 0], add_constant=True).params, rtol=1e-12)
    c = ols_multi(Y, np.empty((Y.shape[0], 0)))                     # intercept only
    assert_close(c.params[0], Y.mean(axis=0), rtol=1e-12)
    assert_close(c.r2, 0.0, atol=1e-12)


def test_rank_deficiency_raises_naming_the_column():
    Y, X = _design()
    with pytest.raises(ValueError, match="rank-deficient.*x"):
        ols_multi(Y, np.column_stack([X, X[:, 1]]))
    with pytest.raises(ValueError, match="rank-deficient"):
        ols_multi(Y, np.column_stack([X, np.zeros(X.shape[0])]))
    with pytest.raises(ValueError, match="rank-deficient"):
        ols_multi(Y, np.column_stack([X, np.full(X.shape[0], 2.0)]))       # a second constant


def test_missing_drop_is_recorded():
    Y, X = _design()
    Y2 = Y.copy()
    Y2[7, 2] = np.nan
    X2 = X.copy()
    X2[11, 0] = np.nan
    with pytest.raises(ValueError, match="Y and X hold NaN"):
        ols_multi(Y2, X2)
    res = ols_multi(Y2, X2, missing="drop")
    keep = np.ones(Y.shape[0], dtype=bool)
    keep[[7, 11]] = False
    ref = O.ols_multi_lstsq(Y[keep], X[keep])
    assert_close(res.params, ref["params"], rtol=1e-12, atol=1e-14)
    assert res.nobs == 118 and res.diagnostics["n_dropped"] == 2
    assert tuple(res.diagnostics["dropped_rows"]) == (7, 11)


def test_input_policy():
    Y, X = _design()
    with pytest.raises(ValueError, match="Y"):
        ols_multi(np.where(Y > 2.0, np.inf, Y), X)
    with pytest.raises(ValueError, match="X"):
        ols_multi(Y, np.where(X > 2.0, -np.inf, X))
    with pytest.raises(ValueError, match="bool"):
        ols_multi(Y > 0, X)
    with pytest.raises(ValueError, match="one row per row of Y"):
        ols_multi(Y, X[:-1])
    with pytest.raises(ValueError, match="missing"):
        ols_multi(Y, X, missing="ignore")
    with pytest.raises(ValueError, match="add_constant"):
        ols_multi(Y, X, add_constant=1)
    with pytest.raises(ValueError, match="more rows than columns"):
        ols_multi(Y[:3], X[:3])
    with pytest.raises(ValueError, match="Y must be"):
        ols_multi(np.zeros((5, 2, 2)), X[:5])


def test_labels_read_only_and_units():
    Y, X = _design(m=2)
    res = ols_multi(Y, X)
    assert res.measure == "P"
    assert ols_multi(Y, X, measure="P-forecast:test").measure == "P-forecast:test"
    for f in ("params", "resid", "r2"):
        assert not getattr(res, f).flags.writeable
        assert f in res.units
    with pytest.raises(Exception):
        res.k = 3                                                   # frozen
    d = np.datetime64("2026-01-01", "D") + np.arange(Y.shape[0])
    s = ReturnSeries(d, Y[:, 0] * 0.01, measure="Q")
    assert ols_multi(s, X).measure == "Q"


def test_signature_and_existing_functions_unchanged():
    assert list(inspect.signature(ols_multi).parameters) == ["Y", "X", "add_constant", "missing", "measure"]
    assert inspect.signature(ols_multi).parameters["add_constant"].default is True
    assert "MultiOLS" in R.__all__ and "ols_multi" in R.__all__
    assert list(inspect.signature(ols).parameters)[:2] == ["y", "X"]
