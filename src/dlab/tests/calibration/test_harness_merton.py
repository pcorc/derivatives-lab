"""CH-G1: the harness on a real model (contract §3.2 "CH-G1 Merton noise-free" row; MS-33 design).

The model spec wraps the **upstream** Phase 1 pricer ``dlab.models.merton.price`` (not the code under
test); the market IVs come from the independent ``_p7_oracle.calib`` Merton series + bisection. Every
Latin-hypercube start of seed 0 recovers the truth (σ .15, λ .6, μ_J −.12, δ .10) to rtol 1e-6 (measured
max relative errors 3.9e-14 / 1.4e-9 / 4.9e-15 / 1.1e-13 / 4.4e-12, numpy 2.5.5 / scipy 1.18.1). CH-G5:
the parameters, not nfev / status, are asserted, so the test holds on scipy 1.11.4 and 1.18.1.

``merton_spec`` / ``merton_problem`` are shared with the other B2 test files (imported by name)."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import (CalibrationProblem, CalibrationResult, IdentifiabilityWarning,
                                            ModelSpec, QuoteSet, calibrate)
from dlab.models import merton
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc

MERTON_NAMES = ("sigma", "lam", "mu_j", "delta")
MERTON_BOUNDS = {"sigma": (0.01, 2.0), "lam": (0.0, 5.0), "mu_j": (-1.0, 1.0), "delta": (0.01, 1.0)}
TRUTH = np.array(oc.MERTON_CHG1)
ASOF = "2026-01-02T21:00:00Z"


def merton_price_slice(params, *, tau, K, F, DF, right, S):
    """One slice through ``merton.price`` (Phase 1): r = −ln DF/τ, q = r − ln(F/S)/τ, all three jump
    parameters passed explicitly (§13.4 pitfall)."""
    r = -math.log(DF) / tau
    q = r - math.log(F / S) / tau
    out = np.empty(K.size)
    for leg in ("call", "put"):
        m = right == leg
        if m.any():
            res = merton.price(S, K[m], tau, r, params["sigma"], q, leg, lam=params["lam"], mu_j=params["mu_j"],
                               delta=params["delta"])
            out[m] = np.asarray(res.price, float).reshape(-1)
    return out


def merton_spec(**kw) -> ModelSpec:
    return ModelSpec(model_id="merton", param_names=MERTON_NAMES, bounds=MERTON_BOUNDS,
                     price_slice=merton_price_slice, **kw)


def quotes_from(design, iv, weights="vega", **kw) -> QuoteSet:
    return QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                                right=np.where(design.call, "call", "put"), iv=iv, S=design.S, weights=weights,
                                **kw)


def merton_problem(weights="vega", space="iv", iv=None, design=None, **kw) -> CalibrationProblem:
    """CH-G1 design (τ .25 / .5 / 1 × 13 k ∈ [−.3, .2], OTM) priced by the oracle at the CH-G1 truth."""
    d = oc.design_merton_chg1() if design is None else design
    if iv is None:
        iv = oc.merton_quotes(oc.MERTON_CHG1, d).iv
    q = quotes_from(d, iv, weights, asof=ASOF, snapshot_id="oracle:merton_chg1")
    return CalibrationProblem(quotes=q, model=merton_spec(), space=space, **kw)


def _fit(pr, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)   # joint cond_n 141 > COND_WARN (vega weights)
        return calibrate(pr, scope="joint", **kw)


@pytest.mark.slow
def test_chg1_every_lhs_start_recovers_the_truth():
    """5 LHS starts of seed 0 (≈3 s, numpy 2.5.5)."""
    res = _fit(merton_problem(), n_starts=5, seed=0)
    assert isinstance(res, CalibrationResult)
    assert [s.kind for s in res.starts] == ["lhs"] * 5
    lb = np.array([MERTON_BOUNDS[n][0] for n in MERTON_NAMES])
    ub = np.array([MERTON_BOUNDS[n][1] for n in MERTON_NAMES])
    assert_close(np.array([s.x0 for s in res.starts]), oc.nudge_inside(oc.lhs_points(5, lb, ub, seed=0), lb, ub),
                 atol=1e-15, rtol=1e-15)
    for s in res.starts:
        assert_close(s.x, TRUTH, rtol=1e-6, label=f"LHS start {s.index}")
    assert_close(res.x, TRUTH, rtol=1e-6)
    assert max(res.diagnostics["multistart_dispersion"].values()) < 1e-6 * 5.0


def test_chg1_first_lhs_start_recovers_the_truth():
    """Non-slow reduced version: the first LHS start of seed 0 only."""
    res = _fit(merton_problem(), n_starts=1, seed=0)
    assert_close(res.starts[0].x, TRUTH, rtol=1e-6)
    assert_close([res.params[n] for n in MERTON_NAMES], TRUTH, rtol=1e-6)
    assert res.model_id == "merton" and res.measures["params"] == ("Q-model:merton",)
    assert res.rmse_iv < 1e-9 and res.cost < 1e-18
    assert not res.at_bound and not res.unidentified
    assert res.n_penalized_evals == 0
    # vega weights -> the HC1 sandwich is the selected SE (CH5 "auto")
    assert res.se_kind == "sandwich"


def test_chg1_cond_n_is_the_column_normalized_condition_number():
    """CH6: cond_n / weakest direction of the stored Jacobian equal the oracle formulas on that Jacobian,
    and the noise-free fit at the truth reports the same cond_n as ``identifiability`` there."""
    from dlab.calibration.least_squares import identifiability
    pr = merton_problem()
    res = _fit(pr, x0=dict(zip(MERTON_NAMES, TRUTH * np.array(oc.CHG2_START_FACTORS))), n_starts=0)
    J = np.asarray(res.jacobian)
    assert_close(res.cond_n, oc.cond_n(J), rtol=1e-12)
    assert_close(list(res.weakest_direction.values()), oc.weakest_direction(J), atol=1e-12)
    rep = identifiability(pr, dict(zip(MERTON_NAMES, TRUTH)))
    assert_close(rep.cond_n, res.cond_n, rtol=1e-4)
    assert res.cond_n > 1e2 and "weakly_identified" in res.warnings     # 141: weakly identified (CH6)
