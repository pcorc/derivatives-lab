"""CH6 identifiability (contract §3.2 rows "CH-G4 identifiability at the truth", "CH5 flat smile", "CH5 zero
columns"; ERRATA HP-30, MS-33, MS-34).

* CH-G4 / HP-30: ``identifiability`` on a Heston spec over the **upstream** ``heston.price`` (Phase 1) at
  κ 1.5, θ .04, ξ .6, ρ −.7, v0 .03 with unit weights. The thresholds are the contract's; the values are
  also compared with the independent ``_p7_oracle.calib.heston_identifiability`` (Lewis pricer + bisection
  IVs + the readers' finite-difference rule; measured agreement ≤ 4e-5 relative).
* The noise sandwich Cov = B AᵀWΣWA B is checked exactly on the linear toy model against
  ``_p7_oracle.calib.sandwich_cov`` (and its iv ↔ price noise mappings).
* Flat smile / fixed λ = 0: weak identification and exactly-zero Jacobian columns of the Merton spec."""
from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import (COND_WARN, CalibrationProblem, IdentifiabilityReport,
                                            IdentifiabilityWarning, ModelSpec, QuoteSet, calibrate,
                                            identifiability)
from dlab.models import heston
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import toy_iv, toy_price
from dlab.tests.calibration.test_harness_merton import MERTON_NAMES, merton_spec, quotes_from

H_NAMES = oc.HESTON_NAMES
H_TRUTH = dict(zip(H_NAMES, oc.HESTON_TRUTH))
H_BOUNDS = dict(zip(H_NAMES, zip(oc.HESTON_LB.tolist(), oc.HESTON_UB.tolist())))


def heston_price_slice(params, *, tau, K, F, DF, right, S):
    """One slice through the frozen ``heston.price`` (all five parameters passed, §13.4)."""
    r = -math.log(DF) / tau
    q = r - math.log(F / S) / tau
    out = np.empty(K.size)
    for leg in ("call", "put"):
        m = right == leg
        if m.any():
            res = heston.price(S, K[m], tau, r, q, leg, kappa=params["kappa"], theta=params["theta"],
                               xi=params["xi"], rho=params["rho"], v0=params["v0"])
            out[m] = np.asarray(res.price, float).reshape(-1)
    return out


HESTON_SPEC = ModelSpec(model_id="heston", param_names=H_NAMES, bounds=H_BOUNDS, price_slice=heston_price_slice)


def _heston_problem(taus, fixed=None):
    d = oc.design_heston(taus)
    iv = oc.heston_quotes(oc.HESTON_TRUTH, d).iv
    q = quotes_from(d, iv, "unit")
    return CalibrationProblem(quotes=q, model=HESTON_SPEC, fixed=fixed or {})


def test_identifiability_has_no_scope_keyword():
    params = inspect.signature(identifiability).parameters
    assert "scope" not in params
    assert list(params) == ["problem", "params", "noise_sd", "noise_space"]


@pytest.mark.parametrize("tau", [0.1, 0.5, 2.0])
def test_chg4_single_heston_slices_are_weakly_identified(tau):
    """HP-30: cond_n 1.98e3 / 4.64e2 / 1.36e3 (> 1e2), |corr(θ, v0)| > 0.99."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", IdentifiabilityWarning)        # identifiability never warns
        rep = identifiability(_heston_problem((tau,)), H_TRUTH)
    assert isinstance(rep, IdentifiabilityReport)
    assert rep.free == H_NAMES and rep.measure == "Q-model:heston"
    assert rep.cond_n > 1e2 and rep.weakly_identified
    i, j = H_NAMES.index("theta"), H_NAMES.index("v0")
    assert abs(rep.corr[i, j]) > 0.99
    assert ("theta", "v0") in {(a, b) for a, b, _ in rep.high_corr_pairs}
    ref = oc.heston_identifiability((tau,))
    assert_close(rep.cond_n, ref["cond_n"], rtol=1e-3)
    assert all(math.isnan(v) for v in rep.se.values())                # no noise_sd -> NaN SEs
    assert rep.unidentified == ()


@pytest.mark.parametrize("taus,limit", [((0.1, 0.25, 0.5, 1.0, 2.0), 2e1), ((0.25, 1.0), 2e1)])
def test_chg4_joint_heston_designs_are_identified(taus, limit):
    """HP-30: joint cond_n 4.51 (five expiries) and 5.47 (τ .25 / 1), not weakly identified."""
    rep = identifiability(_heston_problem(taus), H_TRUTH)
    assert rep.cond_n < limit and not rep.weakly_identified
    assert_close(rep.cond_n, oc.heston_identifiability(taus)["cond_n"], rtol=1e-3)
    assert list(rep.weakest_direction) == list(H_NAMES)
    assert_close(sum(v * v for v in rep.weakest_direction.values()), 1.0, rtol=1e-12)     # a unit vector


@pytest.mark.parametrize("tau", [0.1, 0.5, 2.0])
def test_chg4_single_slices_with_kappa_theta_fixed(tau):
    """HP-30: (ξ, ρ, v0) per slice with κ, θ fixed: cond_n 2.74 / 1.86 / 2.16 (< 1e1)."""
    rep = identifiability(_heston_problem((tau,), {"kappa": 1.5, "theta": 0.04}), H_TRUTH)
    assert rep.free == ("xi", "rho", "v0")
    assert rep.cond_n < 1e1
    assert_close(rep.cond_n, oc.heston_identifiability((tau,), free=(2, 3, 4))["cond_n"], rtol=1e-3)


def test_chg4_noise_ses_at_tau_half():
    """noise_sd .002 (iid IV noise, unit weights): relative SEs of κ, θ, v0 > 1 (2.57 / 4.41 / 2.19), equal
    to the oracle's noise_sd²(AᵀA)⁻¹ SEs."""
    rep = identifiability(_heston_problem((0.5,)), H_TRUTH, noise_sd=0.002)
    rel = {n: rep.se[n] / abs(H_TRUTH[n]) for n in H_NAMES}
    assert rel["kappa"] > 1 and rel["theta"] > 1 and rel["v0"] > 1
    assert set(rep.diagnostics["rel_se_gt1"]) >= {"kappa", "theta", "v0"}
    ref = oc.heston_identifiability((0.5,))
    assert_close([rel[n] for n in H_NAMES], ref["rel_se"], rtol=1e-4)
    assert rep.diagnostics["noise_space"] == "iv" and rep.diagnostics["estimator_space"] == "iv"


# --------------------------------------------------------------------------------------------- #
# the noise sandwich, exactly, on the linear toy model
# --------------------------------------------------------------------------------------------- #
def _toy_problem(space="iv", weights="vega", kind="iv"):
    d = oc.design_merton_chg1()
    iv = 0.20 - 0.10 * np.asarray(d.k)
    fn = {"iv_slice": toy_iv} if kind == "iv" else {"price_slice": toy_price}
    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds={"a": (0.05, 0.5), "b": (-1.0, 1.0)}, **fn)
    q = quotes_from(d, iv, weights)
    return CalibrationProblem(quotes=q, model=spec, space=space), d, iv


@pytest.mark.parametrize("weights", ["vega", "unit"])
def test_noise_sandwich_equals_the_oracle_in_iv_space(weights):
    pr, d, iv = _toy_problem(weights=weights)
    k = np.asarray(d.k)
    X = np.column_stack([np.ones_like(k), k])
    w = np.asarray(pr.quotes.weight)
    vega = oc.black_vega(d.F, d.K, d.tau, iv, d.DF)
    truth = {"a": 0.2, "b": -0.1}
    rep = identifiability(pr, truth, noise_sd=0.002)
    assert_close([rep.se["a"], rep.se["b"]], np.sqrt(np.diag(oc.sandwich_cov(X, w, 0.002**2))), rtol=1e-8)
    rp = identifiability(pr, truth, noise_sd=0.05, noise_space="price")       # price noise ÷ vega² in IV space
    assert_close([rp.se["a"], rp.se["b"]], np.sqrt(np.diag(oc.sandwich_cov(X, w, (0.05 / vega) ** 2))), rtol=1e-8)
    if weights == "unit":                      # unit weights, matching noise: noise_sd²(AᵀA)⁻¹ (MS-34)
        assert_close([rep.se["a"], rep.se["b"]], 0.002 * np.sqrt(np.diag(np.linalg.inv(X.T @ X))), rtol=1e-8)


def test_noise_sandwich_in_price_space():
    """A price-space estimator (A = ∂P/∂θ = vega·X at the truth) under iid IV noise (Σ = sd²·vega²) and
    under iid price noise; A comes from finite differences through the Black-76 pricer, hence rtol 1e-6."""
    pr, d, iv = _toy_problem(space="price", weights="unit", kind="price")
    k = np.asarray(d.k)
    vega = oc.black_vega(d.F, d.K, d.tau, iv, d.DF)
    A = vega[:, None] * np.column_stack([np.ones_like(k), k])
    w = np.asarray(pr.quotes.weight)
    truth = {"a": 0.2, "b": -0.1}
    rep = identifiability(pr, truth, noise_sd=0.002)                      # default: the problem's space
    assert rep.diagnostics["noise_space"] == "price"
    assert_close([rep.se["a"], rep.se["b"]], np.sqrt(np.diag(oc.sandwich_cov(A, w, 0.002**2))), rtol=1e-6)
    ri = identifiability(pr, truth, noise_sd=0.002, noise_space="iv")
    assert_close([ri.se["a"], ri.se["b"]], np.sqrt(np.diag(oc.sandwich_cov(A, w, (0.002 * vega) ** 2))),
                 rtol=1e-6)
    vs, _, _ = _toy_problem(space="vega_scaled_price", kind="price")      # estimator space "iv"
    assert identifiability(vs, truth, noise_sd=0.002).diagnostics["noise_space"] == "iv"


def test_identifiability_validation():
    pr, _, _ = _toy_problem()
    for bad, name in (({"a": 0.2}, "params"), ({"a": 0.2, "b": 5.0}, "params"), ({"a": 0.2, "b": float("nan")},
                                                                                  "params"),
                      ({"a": 0.2, "b": 0.0, "z": 1.0}, "params")):
        with pytest.raises(ValueError, match=name):
            identifiability(pr, bad)
    with pytest.raises(ValueError, match="params"):
        identifiability(pr, [0.2, 0.0])
    with pytest.raises(ValueError, match="noise_sd"):
        identifiability(pr, {"a": 0.2, "b": 0.0}, noise_sd=0.0)
    with pytest.raises(ValueError, match="noise_space"):
        identifiability(pr, {"a": 0.2, "b": 0.0}, noise_sd=0.01, noise_space="vega_scaled_price")
    with pytest.raises(ValueError, match="noise_sd"):
        identifiability(pr, {"a": 0.2, "b": 0.0}, noise_space="iv")
    with pytest.raises(ValueError, match="problem"):
        identifiability(pr.quotes, {"a": 0.2, "b": 0.0})


# --------------------------------------------------------------------------------------------- #
# Merton: flat smile (weak identification) and fixed λ = 0 (zero columns)
# --------------------------------------------------------------------------------------------- #
def _flat_problem(**kw):
    d = oc.design_flat()
    q = quotes_from(d, oc.flat_quotes(d, 0.2).iv, "vega")
    return CalibrationProblem(quotes=q, model=merton_spec(), **kw)


@pytest.mark.parametrize("start", [pytest.param("variance_matched", marks=pytest.mark.slow), "near_bs"])
def test_flat_smile_merton_fit_is_weakly_identified_not_at_a_bound(start):
    """Only the invariant outcomes (λ̂ itself depends on the start and the optimizer path). Each fit runs
    the full max_nfev-limited flat valley (3–4 s on numpy 2.5.5): the variance-matched start is ``slow``."""
    x0 = (oc.merton_variance_matched_start(0.2) if start == "variance_matched"
          else {"sigma": 0.19, "lam": 0.1, "mu_j": 0.0, "delta": 0.05})
    x0 = {n: x0[n] for n in MERTON_NAMES}
    with pytest.warns(IdentifiabilityWarning) as rec:
        res = calibrate(_flat_problem(), scope="joint", x0=x0, n_starts=0)
    assert len([w for w in rec if issubclass(w.category, IdentifiabilityWarning)]) == 1
    p = res.params
    assert abs(p["sigma"] - 0.2) <= 1e-4
    assert p["lam"] * (p["mu_j"] ** 2 + p["delta"] ** 2) <= 1e-4
    assert not res.identified and "weakly_identified" in res.warnings
    assert res.cond_n > COND_WARN or res.rel_se_gt1


def test_fixed_lambda_zero_gives_exactly_zero_columns():
    """fixed λ = 0 switches the jumps off: the μ_J and δ columns are exactly zero -> unidentified, NaN SEs,
    σ SE finite, identified False, one IdentifiabilityWarning; identifiability() reports the same."""
    pr = _flat_problem(fixed={"lam": 0.0})
    with pytest.warns(IdentifiabilityWarning) as rec:
        res = calibrate(pr, scope="joint", x0={"sigma": 0.25, "mu_j": -0.1, "delta": 0.2}, n_starts=0)
    assert len([w for w in rec if issubclass(w.category, IdentifiabilityWarning)]) == 1
    assert res.free == ("sigma", "mu_j", "delta")
    assert res.unidentified == ("mu_j", "delta")
    J = np.asarray(res.jacobian)
    assert np.all(J[:, 1:] == 0.0)                          # exactly zero (no float tolerance involved)
    assert math.isnan(res.se["mu_j"]) and math.isnan(res.se["delta"])
    assert math.isfinite(res.se["sigma"]) and math.isfinite(res.se_classical["sigma"])
    assert not res.identified
    assert res.params["lam"] == 0.0 and res.fixed["lam"] == 0.0
    assert_close(res.params["sigma"], 0.2, rtol=1e-9)
    assert list(res.weakest_direction) == ["sigma"]          # SVD over the identified columns only
    rep = identifiability(pr, {"sigma": 0.2, "mu_j": -0.1, "delta": 0.2})
    assert rep.unidentified == ("mu_j", "delta") and rep.weakly_identified
    assert_close(rep.cond_n, 1.0, rtol=1e-12)


def test_identifiability_records_model_warnings_without_raising():
    calls = {"n": 0}

    def noisy(params, *, tau, K, F, DF, S):
        calls["n"] += 1
        warnings.warn("model says hello", RuntimeWarning)
        return toy_iv(params, tau=tau, K=K, F=F, DF=DF, S=S)

    pr, _, _ = _toy_problem()
    pr2 = CalibrationProblem(quotes=pr.quotes, model=ModelSpec(model_id="toy", param_names=("a", "b"),
                                                                bounds=pr.model.bounds, iv_slice=noisy))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rep = identifiability(pr2, {"a": 0.2, "b": -0.1})
    assert rep.diagnostics["model_warnings"]["model says hello"] == rep.diagnostics["n_model_calls"] * 1
    assert rep.diagnostics["n_model_calls"] == calls["n"]
