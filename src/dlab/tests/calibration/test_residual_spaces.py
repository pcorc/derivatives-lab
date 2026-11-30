"""CH2 residual spaces (contract §3.2 "CH2 spaces" row; ERRATA MS-34).

* The residual definitions, checked at a fitted solution against Black-76 closed forms from the oracle:
  "iv" r = √w(IV_model − IV_mkt); "vega_scaled_price" r = √w(P_model − P_mkt)/vega; "price"
  r = √w(P_model − P_mkt), P_mkt = Black-76 at the market IV.
* Merton noise-free (the CH-G1 quotes from the oracle series): all three spaces recover the truth.
* ``slow`` (MS-34 design): over 25 seeded noisy chains the RMS parameter errors of the "iv" and
  "vega_scaled_price" estimators agree (ratio ∈ [0.8, 1.25]; measured .0056 / .2939 / .0556 / .0356 vs
  .0056 / .2953 / .0538 / .0351, ≈ 24 s)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import (SPACES, CalibrationProblem, IdentifiabilityWarning, ModelSpec,
                                            calibrate)
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, toy_price
from dlab.tests.calibration.test_harness_merton import (MERTON_NAMES, TRUTH, merton_problem, merton_spec,
                                                        quotes_from)


@pytest.mark.parametrize("space", SPACES)
def test_residual_definitions_at_the_solution(space):
    """Market IVs off the model span (a + b·k plus a k² term), so the residuals at the solution are not
    zero; each space's stored residual vector equals its definition built from oracle Black-76."""
    d = oc.design_merton_chg1()
    k = np.asarray(d.k)
    iv = 0.2 - 0.1 * k + 0.3 * k * k
    q = quotes_from(d, iv)
    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, price_slice=toy_price)
    res = calibrate(CalibrationProblem(quotes=q, model=spec, space=space), scope="joint", n_starts=1)
    a, b = res.params["a"], res.params["b"]
    sig = a + b * k
    w = oc.vega_weights(oc.Quotes(d, oc.black(d.F, d.K, d.tau, iv, d.DF, d.call)))
    assert_close(res.weight, w, rtol=1e-12)
    vega = oc.black_vega(d.F, d.K, d.tau, iv, d.DF)
    p_mod = oc.black(d.F, d.K, d.tau, sig, d.DF, d.call)
    p_mkt = oc.black(d.F, d.K, d.tau, iv, d.DF, d.call)
    want = {"iv": np.sqrt(w) * (sig - iv),
            "vega_scaled_price": np.sqrt(w) * (p_mod - p_mkt) / vega,
            "price": np.sqrt(w) * (p_mod - p_mkt)}[space]
    assert_close(res.residuals, want, rtol=1e-7, atol=1e-13 * np.max(np.abs(want)))
    assert_close(res.model_iv, sig, rtol=1e-10)                 # model IVs are always reported
    assert_close(res.iv_error, sig - iv, rtol=1e-7, atol=1e-13)
    assert_close(res.cost, 0.5 * float(want @ want), rtol=1e-6)
    assert res.space == space
    assert res.units["residuals"].startswith("currency" if space == "price" else "decimal vol")


@pytest.mark.parametrize("space", SPACES)
def test_merton_noise_free_every_space_recovers_the_truth(space):
    x0 = dict(zip(MERTON_NAMES, TRUTH * np.array(oc.CHG2_START_FACTORS)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        res = calibrate(merton_problem(space=space), scope="joint", x0=x0, n_starts=0)
    assert [s.kind for s in res.starts] == ["x0"]
    assert_close(res.x, TRUTH, rtol=1e-6)
    assert res.rmse_iv < 1e-7


@pytest.mark.slow
def test_ms34_iv_and_vega_scaled_price_spaces_have_equal_rms_errors():
    """MS-34 design: seeds 20000..20024 of the oracle's seeded noisy chains (U(−1, 1)·0.5·max(.05, .02P)
    price noise), the multi-expiry OTM quotes (NaN IVs dropped by the QuoteSet), vega weights, one start
    at the FT-G4 point."""
    x0 = dict(zip(MERTON_NAMES, oc.FTG4_START))
    spec = merton_spec()
    err = {"iv": [], "vega_scaled_price": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        for s in range(20000, 20025):
            qd = oc.bug15_seeded_quotes(s)
            q = quotes_from(qd["multi"], qd["iv_multi"])
            for space in err:
                res = calibrate(CalibrationProblem(quotes=q, model=spec, space=space), scope="joint", x0=x0,
                                n_starts=0)
                err[space].append(res.x - TRUTH)
    rms = {k: np.sqrt(np.mean(np.array(v) ** 2, axis=0)) for k, v in err.items()}
    ratio = rms["iv"] / rms["vega_scaled_price"]
    assert np.all((ratio >= 0.8) & (ratio <= 1.25)), ratio
