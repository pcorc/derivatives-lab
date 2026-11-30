"""Standard errors, rmse and diagnostics when quotes are penalized at the solution or the residual
degrees of freedom are zero (review round R2-CAL-1, R2-CAL-2; contract CH2 / CH5; ERRATA HP-33).

R2-CAL-1: a quote whose model IV is non-finite at the solution carries the constant penalty residual
√w·PENALTY_IV (HP-33). It is not a fitted observation: the SEs, cond_n and the residual dof run over the
quotes the model can value, and rmse_iv / rmse_weighted over the finite model IVs (counts recorded).
Expected values: an independent numpy OLS (lstsq, s² (XᵀX)⁻¹ and HC1) on the valued quotes only.

R2-CAL-2: a fit with n == p (no residual dof) has NaN SEs by CH5; it must say so with the warning
"no_residual_dof" (AGENTS: NaN plus a diagnostic)."""
from __future__ import annotations

import math
import warnings

import numpy as np

from dlab.calibration.least_squares import (CalibrationProblem, IdentifiabilityWarning, ModelSpec, QuoteSet,
                                            calibrate)
from dlab.tests._helpers import assert_close

F = 100.0
K = np.linspace(80.0, 120.0, 11)
K_BAD = 120.0
BOUNDS = {"a": (0.05, 0.5), "b": (-1.0, 1.0)}


def _lin(params, *, tau, K, F, DF, S):
    return params["a"] + params["b"] * np.log(np.asarray(K) / F)


def _lin_nan_at_120(params, *, tau, K, F, DF, S):
    out = _lin(params, tau=tau, K=K, F=F, DF=DF, S=S)
    return np.where(np.asarray(K) == K_BAD, np.nan, out)       # one quote the model cannot value


def _spec(fn):
    return ModelSpec(model_id="toy", param_names=("a", "b"), bounds=BOUNDS, iv_slice=fn)


def _toy_iv():
    k = np.log(K / F)
    rng = np.random.default_rng(0)
    return k, 0.2 - 0.1 * k + 0.002 * rng.standard_normal(k.size)


def _ols(k, iv):
    """Independent OLS of iv on (1, k): beta, classical SE, HC1 SE, residuals, column-normalized cond."""
    X = np.column_stack([np.ones(k.size), k])
    beta = np.linalg.lstsq(X, iv, rcond=None)[0]
    e = iv - X @ beta
    n, p = X.shape
    inv = np.linalg.inv(X.T @ X)
    se_c = np.sqrt(np.diag(e @ e / (n - p) * inv))
    hc0 = inv @ (X.T @ (e[:, None] ** 2 * X)) @ inv
    se_s = np.sqrt(np.diag(hc0 * n / (n - p)))
    s = np.linalg.svd(X / np.linalg.norm(X, axis=0), compute_uv=False)
    return beta, se_c, se_s, e, s[0] / s[-1]


def test_penalized_quote_is_excluded_from_se_cond_and_rmse():
    k, iv = _toy_iv()
    q = QuoteSet.from_arrays(tau=np.full(K.size, 0.5), K=K, F=F, DF=0.99, right="call", iv=iv, S=100.0,
                             weights="unit")
    with warnings.catch_warnings():
        warnings.simplefilter("error", IdentifiabilityWarning)     # the fit is well identified
        res = calibrate(CalibrationProblem(quotes=q, model=_spec(_lin_nan_at_120)), scope="joint",
                        x0={"a": 0.2, "b": 0.0}, n_starts=0)
    ok = K != K_BAD
    beta, se_c, se_s, e, cond = _ols(k[ok], iv[ok])
    assert res.status == "converged" and res.success and res.penalized_at_solution
    assert "penalized_at_solution" in res.warnings and "weakly_identified" not in res.warnings
    assert res.identified and res.rel_se_gt1 == ()
    assert_close(res.x, beta, rtol=1e-6)
    # before the fix: se_classical (0.1081, 0.8905), 206x the OLS value
    assert_close([res.se_classical["a"], res.se_classical["b"]], se_c, rtol=1e-5)
    assert_close([res.se_sandwich["a"], res.se_sandwich["b"]], se_s, rtol=1e-5)
    assert res.se_kind == "classical"
    assert_close([res.se["a"], res.se["b"]], se_c, rtol=1e-5)
    assert_close(res.cond_n, cond, rtol=1e-6)
    meta = res.diagnostics["se_meta"]
    assert meta["n_penalized_at_solution"] == 1 and meta["classical_dof"] == int(ok.sum()) - 2
    # rmse over the 10 valued quotes (before the fix: NaN)
    assert math.isfinite(res.rmse_iv) and math.isfinite(res.rmse_weighted)
    assert_close(res.rmse_iv, math.sqrt(np.mean(e**2)), rtol=1e-6)
    assert_close(res.rmse_weighted, math.sqrt(np.mean(e**2)), rtol=1e-6)   # unit weights
    assert res.diagnostics["rmse_n_quotes"] == int(ok.sum())
    assert math.isnan(res.model_iv[~ok][0])                      # the model IV itself stays NaN


def test_penalized_quote_vega_weights_sandwich_matches_independent_wls():
    """Same toy, vega weights (se='auto' -> HC1): the WLS sandwich over the valued quotes."""
    k, iv = _toy_iv()
    q = QuoteSet.from_arrays(tau=np.full(K.size, 0.5), K=K, F=F, DF=0.99, right="call", iv=iv, S=100.0,
                             weights="vega")
    res = calibrate(CalibrationProblem(quotes=q, model=_spec(_lin_nan_at_120)), scope="joint",
                    x0={"a": 0.2, "b": 0.0}, n_starts=0)
    ok = K != K_BAD
    w = np.asarray(q.weight, float)[ok]
    X = np.column_stack([np.ones(ok.sum()), k[ok]])
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], iv[ok] * sw
    beta = np.linalg.lstsq(Xw, yw, rcond=None)[0]
    r = yw - Xw @ beta
    n, p = Xw.shape
    inv = np.linalg.inv(Xw.T @ Xw)
    se_s = np.sqrt(np.diag(inv @ (Xw.T @ (r[:, None] ** 2 * Xw)) @ inv * n / (n - p)))
    assert res.se_kind == "sandwich" and res.penalized_at_solution
    assert_close(res.x, beta, rtol=1e-6)
    assert_close([res.se["a"], res.se["b"]], se_s, rtol=1e-5)
    wr = np.asarray(q.weight, float)[ok]
    e = iv[ok] - X @ beta
    assert_close(res.rmse_weighted, math.sqrt(np.sum(wr * e**2) / np.sum(wr)), rtol=1e-6)


def test_per_slice_with_n_equal_p_warns_no_residual_dof():
    """Slice tau .5 has exactly two quotes for two free parameters: the fit is exact, SEs are NaN
    (CH5: n > p needed) and the result says why (before the fix: warnings () and nothing else)."""
    Kq = np.array([90.0, 110.0, 80.0, 100.0, 120.0])
    tau = np.array([0.5, 0.5, 1.0, 1.0, 1.0])
    iv = np.array([0.21, 0.19, 0.25, 0.2, 0.18])
    q = QuoteSet.from_arrays(tau=tau, K=Kq, F=F, DF=0.99, right="call", iv=iv, S=100.0, weights="unit")
    sf = calibrate(CalibrationProblem(quotes=q, model=_spec(_lin)), scope="per_slice", x0={"a": 0.2, "b": 0.0},
                   n_starts=0)
    r0, r1 = sf.results
    assert r0.status == "converged"
    assert all(math.isnan(r0.se[n]) for n in ("a", "b"))
    assert "no_residual_dof" in r0.warnings
    assert r0.diagnostics["se_meta"]["classical_dof"] == 0
    assert "tau=0.5: no_residual_dof" in sf.warnings
    assert "no_residual_dof" not in r1.warnings and all(math.isfinite(r1.se[n]) for n in ("a", "b"))
    # exact fit: a + b ln(K/F) through (90, .21), (110, .19)
    kk = np.log(np.array([90.0, 110.0]) / F)
    b = (0.19 - 0.21) / (kk[1] - kk[0])
    assert_close([r0.params["a"], r0.params["b"]], [0.21 - b * kk[0], b], rtol=1e-8)


def test_penalized_rows_leaving_no_dof_warn_no_residual_dof():
    """Three quotes, one penalized at the solution: two valued quotes for two parameters -> no dof."""
    Kq = np.array([90.0, 110.0, K_BAD])
    iv = np.array([0.21, 0.19, 0.18])
    q = QuoteSet.from_arrays(tau=np.full(3, 0.5), K=Kq, F=F, DF=0.99, right="call", iv=iv, S=100.0,
                             weights="unit")
    res = calibrate(CalibrationProblem(quotes=q, model=_spec(_lin_nan_at_120)), scope="joint",
                    x0={"a": 0.2, "b": 0.0}, n_starts=0)
    assert res.penalized_at_solution and "no_residual_dof" in res.warnings
    assert all(math.isnan(res.se_classical[n]) and math.isnan(res.se_sandwich[n]) for n in ("a", "b"))
    assert res.diagnostics["se_meta"]["classical_dof"] == 0
    assert math.isfinite(res.rmse_iv) and res.diagnostics["rmse_n_quotes"] == 2
