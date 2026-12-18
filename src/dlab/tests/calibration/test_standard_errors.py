"""CH5 standard errors (contract §3.2 "CH5 SE formulas" and "CH5 at-bound snap" rows; ERRATA MS-33).

An exactly linear model IV = a + b·k on noisy data: the harness's classical SE equals the textbook WLS
classical SE and its HC1 sandwich equals White's HC1 (``_p7_oracle.calib.wls_linear``, normal
equations, independent of the harness's SVD route), under vega weights as well as unit weights. The HC0
meat uses the weighted residual r (= the WLS sandwich Aᵀdiag(w²e²)A); an implementation on the unweighted
``iv_error`` is off by √w_i and fails the vega-weight case."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import (CalibrationProblem, IdentifiabilityWarning, ModelSpec, calibrate,
                                            identifiability)
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import toy_iv, toy_price
from dlab.tests.calibration.test_harness_merton import quotes_from

BOUNDS = {"a": (0.05, 0.50), "b": (-1.0, 1.0)}


def _data(seed=4242, sd=0.003):
    d = oc.design_merton_chg1()
    k = np.asarray(d.k)
    iv = 0.20 - 0.10 * k + sd * np.random.default_rng(seed).standard_normal(k.size)
    return d, k, iv


def _weights(d, iv, kind):
    if kind == "unit":
        return np.full(iv.size, 1.0 / iv.size)
    v = oc.black_vega(d.F, d.K, d.tau, iv, d.DF)
    return v / v.sum()


def _fit(d, iv, weights, bounds=BOUNDS, kind="iv", se="auto"):
    fn = {"iv_slice": toy_iv} if kind == "iv" else {"price_slice": toy_price}
    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=bounds, **fn)
    pr = CalibrationProblem(quotes=quotes_from(d, iv, weights), model=spec)
    return calibrate(pr, scope="joint", x0={"a": 0.25, "b": 0.0}, n_starts=0, se=se)


@pytest.mark.parametrize("weights", ["vega", "unit"])
def test_classical_and_hc1_equal_the_wls_oracle(weights):
    d, k, iv = _data()
    res = _fit(d, iv, weights)
    w = _weights(d, iv, weights)
    X = np.column_stack([np.ones_like(k), k])
    ref = oc.wls_linear(X, iv, w)
    # a noisy fit stops ~1e-10 relative from the exact WLS optimum (the cost is flat to round-off there,
    # measured 8.6e-11 in b; tighter tolerances do not help), so estimates are compared at 1e-8
    assert_close(res.x, ref["beta"], rtol=1e-8)
    assert_close([res.se_classical["a"], res.se_classical["b"]], ref["se_classical"], rtol=1e-8)
    assert_close([res.se_sandwich["a"], res.se_sandwich["b"]], ref["se_hc1"], rtol=1e-8)
    assert_close(res.cov, ref["cov_hc1"] if weights == "vega" else ref["cov_classical"], rtol=1e-7)
    # se="auto": HC1 for vega weights, classical for unit weights (CH5)
    want = "sandwich" if weights == "vega" else "classical"
    assert res.se_kind == want
    sel = res.se_sandwich if want == "sandwich" else res.se_classical
    assert_close([res.se["a"], res.se["b"]], [sel["a"], sel["b"]], rtol=1e-15)
    assert res.measures["se"] == ("Q-model:toy",)
    # the meat is built on the weighted residual r = √w·iv_error (the stored residuals)
    assert_close(res.residuals, np.sqrt(w) * np.asarray(res.iv_error), rtol=1e-12, atol=1e-16)
    assert res.diagnostics["se_meta"]["classical_dof"] == k.size - 2


def test_vega_weight_sandwich_is_not_the_unweighted_iv_error_meat():
    """Negative control: the meat on iv_error (instead of r) is measurably different under vega weights."""
    d, k, iv = _data()
    res = _fit(d, iv, "vega")
    w = _weights(d, iv, "vega")
    X = np.column_stack([np.ones_like(k), k])
    A = np.sqrt(w)[:, None] * X
    inv = np.linalg.inv(A.T @ A)
    e = np.asarray(res.iv_error)
    wrong = np.sqrt(np.diag(inv @ (A.T @ ((e * e)[:, None] * A)) @ inv * k.size / (k.size - 2)))
    right = np.array([res.se_sandwich["a"], res.se_sandwich["b"]])
    assert np.all(np.abs(wrong / right - 1.0) > 0.5)


@pytest.mark.parametrize("se", ["classical", "sandwich"])
def test_explicit_se_kind(se):
    d, _, iv = _data()
    res = _fit(d, iv, "vega", se=se)
    assert res.se_kind == se
    sel = res.se_classical if se == "classical" else res.se_sandwich
    assert_close([res.se["a"], res.se["b"]], [sel["a"], sel["b"]], rtol=1e-15)


def test_price_model_through_the_inversion_gives_the_same_ses():
    """The same linear smile as a Black-76 ``price_slice`` (inverted per evaluation): the Jacobian goes
    through ``implied_vol``; SEs agree with the WLS oracle to the finite-difference accuracy."""
    d, k, iv = _data()
    res = _fit(d, iv, "vega", kind="price")
    ref = oc.wls_linear(np.column_stack([np.ones_like(k), k]), iv, _weights(d, iv, "vega"))
    assert_close(res.x, ref["beta"], rtol=1e-7)
    assert_close([res.se_sandwich["a"], res.se_sandwich["b"]], ref["se_hc1"], rtol=1e-5)
    assert_close([res.se_classical["a"], res.se_classical["b"]], ref["se_classical"], rtol=1e-5)


def test_at_bound_snap():
    """Data with b = 0.3 and the box b ∈ [−1, 0.1]: the unconstrained optimum lies outside, b̂ is snapped
    onto 0.1 exactly, SE(b) is NaN and SE(a) comes from the Jacobian column of a at the snapped point
    (oracle CH5 recipe; equal to the one-regressor WLS SE of a on iv − 0.1·k)."""
    d = oc.design_merton_chg1()
    k = np.asarray(d.k)
    iv = 0.20 + 0.30 * k
    for weights in ("vega", "unit"):
        res = _fit(d, iv, weights, bounds={"a": (0.05, 0.50), "b": (-1.0, 0.1)})
        assert res.at_bound == ("b",)
        assert res.params["b"] == 0.1                       # snapped exactly onto the bound
        assert math.isnan(res.se["b"]) and math.isnan(res.se_classical["b"]) and math.isnan(res.se_sandwich["b"])
        w = _weights(d, iv, weights)
        ref = oc.wls_linear(np.ones((k.size, 1)), iv - 0.1 * k, w)
        assert_close(res.params["a"], ref["beta"][0], rtol=1e-8)
        assert_close(res.se_classical["a"], ref["se_classical"][0], rtol=1e-8)
        assert_close(res.se_sandwich["a"], ref["se_hc1"][0], rtol=1e-8)
        # the oracle's full CH5 recipe on the harness's own residual definition
        sw = np.sqrt(w)
        rep = oc.se_report(lambda x: sw * (x[0] + x[1] * k - iv), np.array([res.params["a"], 0.1]),
                           np.array([0.05, -1.0]), np.array([0.5, 0.1]))
        assert bool(rep["at_bound"][1]) and not bool(rep["at_bound"][0])
        assert_close(res.se_classical["a"], rep["classical"][0], rtol=1e-10)
        assert_close(res.se_sandwich["a"], rep["hc1"][0], rtol=1e-10)
        assert_close(np.asarray(res.jacobian)[:, 0], rep["jacobian"][:, 0], rtol=1e-8)
        assert res.diagnostics["se_meta"]["keep"] == ["a"]


def test_rank_deficient_jacobian_gives_nan_ses_and_a_warning():
    """IV = a + (b + c)·k: the b and c columns are identical, so JᵀJ is singular: "rank_deficient",
    every SE NaN, weakly identified (one IdentifiabilityWarning)."""
    d, k, iv = _data()

    def iv_bc(params, *, tau, K, F, DF, S):
        return params["a"] + (params["b"] + params["c"]) * np.log(np.asarray(K, float) / F)

    # a wide box: round-off moves the fit along the flat valley b + c = const, and at a bound c would drop out of J
    spec = ModelSpec(model_id="toy3", param_names=("a", "b", "c"),
                     bounds={"a": (0.05, 0.5), "b": (-10.0, 10.0), "c": (-10.0, 10.0)}, iv_slice=iv_bc)
    pr = CalibrationProblem(quotes=quotes_from(d, iv), model=spec)
    with pytest.warns(IdentifiabilityWarning) as rec:
        res = calibrate(pr, scope="joint", x0={"a": 0.25, "b": 0.1, "c": -0.1}, n_starts=0)
    assert len([w for w in rec if issubclass(w.category, IdentifiabilityWarning)]) == 1
    assert res.at_bound == ()
    assert "rank_deficient" in res.warnings and "weakly_identified" in res.warnings
    assert not res.identified
    assert all(math.isnan(v) for v in res.se.values())
    assert all(math.isnan(v) for v in res.se_classical.values())
    assert not (res.cond_n <= 1e8)                             # infinite up to FD round-off (1e9 to 2e11 measured)
    w = res.weakest_direction
    assert_close(abs(w["b"]), abs(w["c"]), rtol=1e-6)          # the null direction is b − c
    assert_close(w["b"], -w["c"], rtol=1e-6)


def _collinear_spec(kind, bend=0.0):
    """IV = a + (b + c)·k + bend·c·k² (kind "price": priced by Black-76); bend 0 makes the b and c columns equal."""
    def iv_bc(params, *, tau, K, F, DF, S):
        k = np.log(np.asarray(K, float) / F)
        return params["a"] + (params["b"] + params["c"]) * k + bend * params["c"] * k * k

    def price_bc(params, *, tau, K, F, DF, right, S):
        return toy_price({"a": params["a"], "b": params["b"] + params["c"]}, tau=tau, K=K, F=F, DF=DF, right=right, S=S)

    fn = {"iv_slice": iv_bc} if kind == "iv" else {"price_slice": price_bc}
    return ModelSpec(model_id="toy3", param_names=("a", "b", "c"),
                     bounds={"a": (0.05, 0.5), "b": (-10.0, 10.0), "c": (-10.0, 10.0)}, **fn)


@pytest.mark.parametrize("weights", ["vega", "unit"])
@pytest.mark.parametrize("kind", ["iv", "price"])
def test_rank_deficiency_is_detected_whatever_the_rounding(kind, weights):
    """The b and c columns differ only by finite-difference round-off (cond_n 3e7 to 2e11), which is above the 1e-12
    singular-value cut. Before the cond_n rule the verdict was the sign of a rounding-level variance: about half of
    these starts returned finite SEs (SE(a) up to 0.1 for 5e-4; ``identifiability`` SE(b) 9.5e-4)."""
    d, _, iv = _data()
    pr = CalibrationProblem(quotes=quotes_from(d, iv, weights), model=_collinear_spec(kind))
    for b, c in ((0.1, -0.1), (0.3, -0.3), (-0.2, 0.3), (0.05, 0.02), (0.0, 0.0), (-0.1, -0.1)):
        with pytest.warns(IdentifiabilityWarning):
            res = calibrate(pr, scope="joint", x0={"a": 0.25, "b": b, "c": c}, n_starts=0)
        assert res.at_bound == ()                  # the box is wide enough for the walk along b + c = const
        assert "rank_deficient" in res.warnings and res.diagnostics["rank_deficient"], (b, c, res.cond_n)
        for se in (res.se, res.se_classical, res.se_sandwich):
            assert all(math.isnan(v) for v in se.values()), (b, c, dict(se))
        rep = identifiability(pr, {"a": 0.2, "b": b, "c": c}, noise_sd=0.002)
        assert rep.weakly_identified and all(math.isnan(v) for v in rep.se.values()), (b, c, dict(rep.se))


def test_a_nearly_collinear_design_keeps_its_ses():
    """Control: c·(k + 1e-3 k²) is nearly collinear with b·k (cond_n ~1e4): weak, not rank deficient, SEs = WLS."""
    d, k, iv = _data(sd=1e-6)
    pr = CalibrationProblem(quotes=quotes_from(d, iv, "unit"), model=_collinear_spec("iv", bend=1e-3))
    rep = identifiability(pr, {"a": 0.2, "b": -0.2, "c": 0.1}, noise_sd=0.002)
    assert 1e3 < rep.cond_n < 1e6 and rep.weakly_identified
    X = np.column_stack([np.ones_like(k), k, k + 1e-3 * k * k])
    ref = 0.002 * np.linalg.norm(np.linalg.pinv(X), axis=1)
    assert_close([rep.se[n] for n in ("a", "b", "c")], ref, rtol=1e-4)
    with pytest.warns(IdentifiabilityWarning):
        res = calibrate(pr, scope="joint", x0={"a": 0.2, "b": -0.2, "c": 0.1}, n_starts=0)
    assert "rank_deficient" not in res.warnings and all(math.isfinite(v) for v in res.se_classical.values())


def test_ses_are_python_floats_and_label():
    d, _, iv = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("error", IdentifiabilityWarning)    # this design is well identified
        res = _fit(d, iv, "vega")
    assert all(type(v) is float for v in res.se.values())
    assert res.identified and res.cond_n < 1e2
