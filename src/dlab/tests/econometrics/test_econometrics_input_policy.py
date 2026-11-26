"""Input policy of the gate-G1a econometrics entry points (``ols``; contract §0.2 D-inf, §0.3 EC2, §2.4 "input
policy").

Rules: NaN in y or X raises unless ``missing="drop"`` (then the count and the original row indices are
recorded and the fit equals the fit on the cleaned rows, checked against the loop oracle); ±inf raises naming
the argument in every mode (inf is never a missing-value marker); bools are refused where a number is
required; shapes, names and option values are validated with errors naming the argument.
``rolling_ols`` / ``long_run_cov`` / ``nw_lags`` / ``backcast_weights`` refusals are in their own files, as are
the gate-G1 ones: ``vif`` / ``condition_number`` / ``partial_r2`` / ``wald_test`` in
``test_regression_diagnostics.py``, ``sample_cov`` / ``cov_to_corr`` / ``ewma_cov`` in ``test_covariance.py``,
``psd_repair`` in ``test_psd_repair.py``.

Sources: Phase 6 contract §0.2 (D-inf, bools refused), §0.3 EC2, §2.1, §2.4; AGENTS.md (no silent failure).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.econometrics.regression import ols
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ

FIX = econ.fixture_ols()
Y, X, G = FIX["y"], FIX["X"], FIX["groups"]


def test_nan_raises_by_default_naming_the_argument():
    y = Y.copy()
    y[3] = np.nan
    with pytest.raises(ValueError, match=r"\by\b"):
        ols(y, X)
    Xn = X.copy()
    Xn[7, 2] = np.nan
    with pytest.raises(ValueError, match=r"\bX\b"):
        ols(Y, Xn)


def test_missing_drop_records_and_matches_the_clean_fit():
    y, Xn = Y.copy(), X.copy()
    y[3] = np.nan
    Xn[7, 2] = np.nan
    Xn[11, 1] = np.nan
    res = ols(y, Xn, missing="drop", cov="cluster", groups=G)
    keep = np.setdiff1d(np.arange(20), [3, 7, 11])
    o = econ.ols_loop(Y[keep], X[keep], cov="cluster", groups=G[keep])
    assert res.nobs == 17 and res.df_resid == 14
    assert res.diagnostics["n_dropped"] == 3
    assert res.diagnostics["dropped_rows"].tolist() == [3, 7, 11]
    assert not res.diagnostics["dropped_rows"].flags.writeable
    assert_close(res.params, o["params"], rtol=1e-12)
    assert_close(res.bse, o["bse"], rtol=1e-12)
    assert res.resid.shape == (17,)


def test_missing_drop_still_needs_more_rows_than_columns():
    y = Y.copy()
    y[:18] = np.nan
    with pytest.raises(ValueError, match=r"\bX\b"):
        ols(y, X, missing="drop")


@pytest.mark.parametrize("missing", ["raise", "drop"])
def test_inf_raises_in_every_mode(missing):
    y = Y.copy()
    y[0] = np.inf
    with pytest.raises(ValueError, match=r"\by\b"):
        ols(y, X, missing=missing)
    Xi = X.copy()
    Xi[5, 1] = -np.inf
    with pytest.raises(ValueError, match=r"\bX\b"):
        ols(Y, Xi, missing=missing)


@pytest.mark.parametrize("y, Xa, name", [
    (Y > 1.0, X, "y"),
    (Y, X > 0.5, "X"),
    (Y[:, None], X, "y"),
    (Y, X[:19], "X"),
    (Y, X.reshape(20, 3, 1), "X"),
    (Y[:3], X[:3], "X"),
    (["a"] * 20, X, "y"),
    (None, X, "y"),
    (Y, None, "X"),
    (Y, np.empty((20, 0)), "X"),
])
def test_shape_and_type_refusals(y, Xa, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        ols(y, Xa)


@pytest.mark.parametrize("kw, name", [
    ({"missing": "omit"}, "missing"),
    ({"cov": "hc0"}, "cov"),
    ({"use_t": 1}, "use_t"),
    ({"add_constant": 1}, "add_constant"),
    ({"small_sample": 1}, "small_sample"),
    ({"names": ["a", "b"]}, "names"),
    ({"names": ["a", "a", "b"]}, "names"),
    ({"names": ["a", "", "b"]}, "names"),
    ({"names": ["a", 2, "b"]}, "names"),
    ({"names": "abc"}, "names"),
])
def test_option_refusals(kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        ols(Y, X, **kw)


def test_add_constant_name_collision():
    with pytest.raises(ValueError, match="names"):
        ols(Y, X[:, 1:], add_constant=True, names=["const", "b"])


def test_integer_inputs_are_accepted():
    yi = np.round(Y * 100).astype(np.int64)
    Xi = np.column_stack([np.ones(20, dtype=np.int64), np.arange(20), np.arange(20) % 3])
    res = ols(yi, Xi)
    o = econ.ols_loop(yi.astype(float), Xi.astype(float))
    assert_close(res.params, o["params"], rtol=1e-12)
