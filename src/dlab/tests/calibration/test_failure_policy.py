"""CH2 / CH8 failure policy (contract §3.2 "CH2 / CH8 penalties and drops" row; ERRATA HP-33).

Non-finite model values never reach ``scipy.optimize.least_squares`` (they become the finite penalty
√w·PENALTY_IV, counted); market quotes with a NaN IV are dropped when the QuoteSet is built; a model that
is NaN everywhere ends in "all_starts_failed" with NaN parameters; nothing raises from least_squares; a
model adapter that raises propagates with the start index in an exception note."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import (PENALTY_IV, CalibrationProblem, ModelSpec, calibrate)
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, toy_iv, toy_price, toy_quotes
from dlab.tests.calibration.test_harness_merton import quotes_from

TRUTH = [0.2, -0.1]


def _q(**kw):
    d, iv = toy_quotes()
    return quotes_from(d, iv, asof="2026-01-02T21:00:00Z", **kw), d, iv


def _spec(**fn):
    return ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, **fn)


def test_nan_market_iv_is_dropped_and_counted_never_penalized():
    d, iv = toy_quotes()
    iv = iv.copy()
    iv[[3, 20]] = np.nan
    q = quotes_from(d, iv)
    assert q.n == d.n - 2 and q.diagnostics["dropped_quote_counts"]["nan_iv"] == 2
    res = calibrate(CalibrationProblem(quotes=q, model=_spec(iv_slice=toy_iv)), scope="joint", n_starts=1)
    assert res.n_penalized_evals == 0 and res.tau.size == d.n - 2
    assert res.diagnostics["dropped_quote_counts"]["nan_iv"] == 2
    assert_close(res.x, TRUTH, rtol=1e-8)


def test_nan_in_a_parameter_corner_is_penalized_and_the_fit_stays_finite():
    """The model returns NaN for a > 0.3 (a corner of the box): the LHS starts there are penalized
    (n_penalized_evals > 0) and the fit still recovers the truth."""
    def corner(params, *, tau, K, F, DF, S):
        out = toy_iv(params, tau=tau, K=K, F=F, DF=DF, S=S)
        return np.full_like(out, np.nan) if params["a"] > 0.3 else out

    q, _, _ = _q()
    res = calibrate(CalibrationProblem(quotes=q, model=_spec(iv_slice=corner)), scope="joint", n_starts=5, seed=0)
    assert any(s.x0[0] > 0.3 for s in res.starts)            # a start does begin in the NaN corner
    assert res.n_penalized_evals > 0
    assert math.isfinite(res.cost) and not res.penalized_at_solution
    assert_close(res.x, TRUTH, rtol=1e-8)
    assert np.all(np.isfinite(res.residuals))


def test_nan_everywhere_gives_all_starts_failed_without_raising():
    def nowhere(params, *, tau, K, F, DF, right, S):
        return np.full(np.asarray(K).size, np.nan)

    q, _, _ = _q()
    res = calibrate(CalibrationProblem(quotes=q, model=_spec(price_slice=nowhere)), scope="joint", n_starts=3)
    assert res.status == "all_starts_failed" and not res.success
    assert all(math.isnan(v) for v in res.params.values())
    assert np.all(np.isnan(res.x)) and math.isnan(res.cost)
    assert "all_starts_failed" in res.warnings
    assert res.se_kind == "none" and res.penalized_at_solution
    assert len(res.starts) == 3 and all(math.isnan(s.cost) for s in res.starts)
    sw = np.sqrt(np.asarray(res.weight))
    assert_close(res.residuals, sw * PENALTY_IV, rtol=1e-15)   # the finite penalty, never NaN
    fits = calibrate(CalibrationProblem(quotes=q, model=_spec(price_slice=nowhere)), n_starts=1)
    assert list(fits.status) == ["all_starts_failed"] * 3
    assert np.all(np.isnan(fits.params_table))


def test_worthless_negative_round_off_price_is_a_penalty_not_a_crash():
    """HP-33: a model price of −1e-14·S (a worthless wing rounded below zero) has no implied vol; the
    quote becomes the CH2 penalty at every evaluation, the fit of the other quotes is unaffected, and
    penalized_at_solution is set with its warning."""
    q, d, _ = _q()
    deepest = int(np.argmax(np.asarray(q.K)))

    def rounded(params, *, tau, K, F, DF, right, S):
        out = toy_price(params, tau=tau, K=K, F=F, DF=DF, right=right, S=S)
        return np.where(K == q.K[deepest], -1e-14 * S, out)

    res = calibrate(CalibrationProblem(quotes=q, model=_spec(price_slice=rounded)), scope="joint", n_starts=1)
    assert res.penalized_at_solution and "penalized_at_solution" in res.warnings
    assert res.n_penalized_evals == res.n_residual_evals > 0
    assert math.isnan(res.model_iv[deepest])
    assert_close(res.residuals[deepest], math.sqrt(res.weight[deepest]) * PENALTY_IV, rtol=1e-15)
    assert_close(res.x, TRUTH, rtol=1e-8)
    assert res.diagnostics["model_iv_codes"]["ok"] == q.n - 1


@pytest.mark.parametrize("space", ["price", "vega_scaled_price"])
def test_price_space_penalties_are_finite(space):
    """In the price spaces the penalty is the price equivalent of PENALTY_IV (√w·PENALTY_IV·vega for
    "price", √w·PENALTY_IV for "vega_scaled_price")."""
    q, _, _ = _q()
    deepest = int(np.argmax(np.asarray(q.K)))

    def holes(params, *, tau, K, F, DF, right, S):
        out = toy_price(params, tau=tau, K=K, F=F, DF=DF, right=right, S=S)
        return np.where(K == q.K[deepest], np.nan, out)

    res = calibrate(CalibrationProblem(quotes=q, model=_spec(price_slice=holes), space=space), scope="joint",
                    n_starts=1)
    pen = math.sqrt(res.weight[deepest]) * PENALTY_IV * (q.vega[deepest] if space == "price" else 1.0)
    assert_close(res.residuals[deepest], pen, rtol=1e-14)
    assert res.penalized_at_solution
    assert_close(res.x, TRUTH, rtol=1e-6)


def test_model_that_raises_propagates_with_the_start_index():
    def broken(params, *, tau, K, F, DF, S):
        raise ZeroDivisionError("adapter bug")

    q, _, _ = _q()
    with pytest.raises(ZeroDivisionError) as ei:
        calibrate(CalibrationProblem(quotes=q, model=_spec(iv_slice=broken)), scope="joint", n_starts=2)
    notes = getattr(ei.value, "__notes__", [])
    assert any("start 0" in n and "toy" in n for n in notes)


def test_model_check_warnings_and_quadrature_flag():
    q, _, _ = _q()
    seen = []

    def check(params):
        seen.append(dict(params))
        return {"warnings": ("feller_violated",), "quad_converged": np.array([True, False]), "feller_margin": -0.1}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = calibrate(CalibrationProblem(quotes=q, model=_spec(iv_slice=toy_iv, check=check)), scope="joint",
                        n_starts=1)
    assert len(seen) == 1                                    # once, at the solution
    assert_close([seen[0]["a"], seen[0]["b"]], res.x, rtol=1e-15)
    assert "feller_violated" in res.warnings and "quadrature_not_converged_at_solution" in res.warnings
    assert res.diagnostics["model"]["feller_margin"] == -0.1
    assert "warnings" not in res.diagnostics["model"]
    with pytest.raises(ValueError, match="check"):
        calibrate(CalibrationProblem(quotes=q, model=_spec(iv_slice=toy_iv, check=lambda p: [1])), scope="joint",
                  n_starts=1)


def test_model_warnings_during_the_fit_are_recorded_not_raised():
    """Warnings inside the optimizer calls (and the solution's Jacobian) are recorded message -> count in
    diagnostics["optimizer_warnings"], even under an "error" filter."""
    def chatty(params, *, tau, K, F, DF, S):
        warnings.warn("chatty model", RuntimeWarning)
        return toy_iv(params, tau=tau, K=K, F=F, DF=DF, S=S)

    q, _, _ = _q()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = calibrate(CalibrationProblem(quotes=q, model=_spec(iv_slice=chatty)), scope="joint", n_starts=1)
    assert res.diagnostics["optimizer_warnings"]["chatty model"] == res.n_model_calls
    assert_close(res.x, TRUTH, rtol=1e-8)


def test_not_converged_start_is_kept_and_recorded():
    q, _, _ = _q()
    res = calibrate(CalibrationProblem(quotes=q, model=_spec(iv_slice=toy_iv)), scope="joint", n_starts=2,
                    max_nfev=1)
    assert len(res.starts) == 2
    assert res.status in ("converged", "not_converged")
    assert res.success == res.starts[res.diagnostics["best_start"]].success
    assert all(isinstance(s.message, str) and s.nfev >= 1 for s in res.starts)
    assert res.status == ("converged" if res.success else "not_converged")
