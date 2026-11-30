"""Input policy, CV5 degeneracy guard and closed-form limits of ``hedge_cv_price`` / ``se_ladder`` (contract §9.2).

* Input policy (contract §0.2 D-inf, §9.1): S, T, r, sigma, q scalars (arrays, NaN, +/-inf, bools, None
  refused with a ValueError naming the argument, as ``simulate_paths``); K scalar or 1-D, > 0, +/-inf refused,
  NaN marks a missing strike (that cell NaN, the others unchanged); n_steps / n_paths integers (n_paths >= 2;
  even for the antithetic rungs, naming n_paths); estimator / beta / right / hedge_sigma / batch_size / seed /
  estimators validated.
* CV5 (ERRATA MS-31, [H]): S 100, K 110, T 1000, sigma .4, 20k paths: sigma sqrt(T) = 12.6 >=
  Phi^-1(1 - 1/20000) = 3.89, so NaN with code "degenerate_sample" (never a plausible number), the oracle's
  ``degenerate_sample`` agreeing; just below the threshold the estimate is finite.
* Deterministic cells: sigma = 0, T <= 1e-12 (and T = 0) and S = 0 give the closed-form limits (written out
  with ``math`` in the test; rtol 1e-14: the sigma = 0 forward gap S e^{-qT} - K e^{-rT} is a difference
  of two rounded terms) with SE 0 exactly, code "closed_form_limit".

Sources: Phase 7 contract §9.1, §9.2 (CV5, R1 / R3 / D-inf rows), §0.2, §0.3 CV5; ERRATA MS-31; owner
decisions R1, R3.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import ndtri

from dlab.models import paths as pe
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import mc as O

C = O.CELL
BASE = dict(S=C["S"], K=C["K"], T=C["T"], r=C["r"], sigma=C["sigma"], q=C["q"])


def _call(fn=pe.hedge_cv_price, **over):
    args = dict(BASE)
    kw = dict(n_steps=4, n_paths=1000)
    for k, v in over.items():
        (args if k in args else kw)[k] = v
    return fn(args["S"], args["K"], args["T"], args["r"], args["sigma"], args["q"], **kw)


FNS = [pe.hedge_cv_price, pe.se_ladder]


@pytest.mark.parametrize("fn", FNS)
@pytest.mark.parametrize("name", ["S", "T", "r", "sigma", "q"])
@pytest.mark.parametrize("bad", [np.array([1.0, 2.0]), np.array([0.1]), math.nan, math.inf, -math.inf,
                                 True, None, "0.1"])
def test_scalar_inputs_refuse_arrays_nonfinite_bools_and_none(fn, name, bad):
    with pytest.raises(ValueError, match=name):
        _call(fn, **{name: bad})


@pytest.mark.parametrize("fn", FNS)
@pytest.mark.parametrize("name, bad", [("S", -1.0), ("T", -0.5), ("sigma", -0.1)])
def test_negative_values_refused(fn, name, bad):
    with pytest.raises(ValueError, match=name):
        _call(fn, **{name: bad})


@pytest.mark.parametrize("fn", FNS)
@pytest.mark.parametrize("bad", [math.inf, -math.inf, [100.0, math.inf], 0.0, -5.0, [90.0, -1.0],
                                 np.ones((2, 2)), [], True, [True, False], "100", None])
def test_strike_policy(fn, bad):
    with pytest.raises(ValueError, match="K"):
        _call(fn, K=bad)


def test_nan_strike_propagates_to_its_cell_only():
    full = _call(K=[90.0, 110.0], n_paths=2000, seed=3)
    part = _call(K=[90.0, math.nan, 110.0], n_paths=2000, seed=3)
    assert np.isnan(part.price[1]) and np.isnan(part.stderr[1])
    assert np.isnan(part.diagnostics["cv2_mean"][1])
    assert_close(part.price[[0, 2]], full.price, rtol=1e-12)
    assert_close(part.stderr[[0, 2]], full.stderr, rtol=1e-10)
    lone = _call(K=math.nan, n_paths=2000)
    assert math.isnan(lone.price) and math.isnan(lone.stderr)
    lad = _call(pe.se_ladder, K=[math.nan, 100.0], n_paths=2000)
    assert np.all(np.isnan(lad.price[:, 0])) and np.all(np.isfinite(lad.price[:, 1]))
    assert np.all(np.isnan(lad.vrf[:, 0]))


@pytest.mark.parametrize("fn", FNS)
@pytest.mark.parametrize("name, bad", [("n_steps", 0), ("n_steps", 2.0), ("n_steps", True),
                                       ("n_steps", None), ("n_paths", 1), ("n_paths", 1000.0),
                                       ("n_paths", "1000"), ("batch_size", 0), ("batch_size", 1.5)])
def test_counts_refused(fn, name, bad):
    with pytest.raises(ValueError, match=name):
        _call(fn, **{name: bad})


def test_n_steps_is_required_keyword_only():
    with pytest.raises(TypeError):
        pe.hedge_cv_price(100.0, 100.0, 1.0, 0.05, 0.2)
    with pytest.raises(TypeError):
        pe.se_ladder(100.0, 100.0, 1.0, 0.05, 0.2)


@pytest.mark.parametrize("estimator", ["antithetic", "combined"])
def test_odd_n_paths_or_batch_size_refused_for_antithetic_estimators(estimator):
    with pytest.raises(ValueError, match="n_paths"):
        _call(estimator=estimator, n_paths=1001)
    with pytest.raises(ValueError, match="batch_size"):
        _call(estimator=estimator, n_paths=1000, batch_size=333)
    for est in ("plain", "delta_cv", "delta_gamma_cv"):
        assert math.isfinite(_call(estimator=est, n_paths=1001, batch_size=333).price)


@pytest.mark.parametrize("name, bad", [("estimator", "gamma_cv"), ("estimator", None),
                                       ("beta", "ols"), ("beta", None), ("right", "Call"),
                                       ("right", ["call"]), ("hedge_sigma", 0.0),
                                       ("hedge_sigma", -0.2), ("hedge_sigma", math.inf),
                                       ("hedge_sigma", math.nan), ("hedge_sigma", np.array([0.2])),
                                       ("seed", -1), ("seed", 1.5), ("seed", True), ("seed", "0")])
def test_options_refused(name, bad):
    with pytest.raises(ValueError, match=name if name != "right" else "right"):
        _call(**{name: bad})


@pytest.mark.parametrize("bad", ["plain", (), ("plain", "plain"), ("plain", "gamma_cv"), (None,), 5,
                                 ("delta_cv+antithetic",)])
def test_ladder_estimators_refused(bad):
    with pytest.raises(ValueError, match="estimators"):
        _call(pe.se_ladder, estimators=bad)


def test_ladder_option_policy():
    with pytest.raises(ValueError, match="beta"):
        _call(pe.se_ladder, beta="ols")
    with pytest.raises(ValueError, match="right"):
        _call(pe.se_ladder, right="straddle")


# --------------------------------------------------------------------------------------------- #
# CV5 degeneracy guard (MS-31)
# --------------------------------------------------------------------------------------------- #
def test_cv5_degenerate_sample_returns_nan_with_a_code():
    assert O.degenerate_sample(0.4, 1000.0, 20_000)
    for est in pe.CV_ESTIMATORS:
        res = pe.hedge_cv_price(100.0, 110.0, 1000.0, 0.05, 0.4, 0.0, "call", n_steps=50,
                                n_paths=20_000, estimator=est)
        assert math.isnan(res.price) and math.isnan(res.stderr), est
        d = res.diagnostics
        assert d["code"] == "degenerate_sample" and "MS-31" in d["reason"]
        assert_close(d["degeneracy_threshold"], float(ndtri(1.0 - 1.0 / 20_000)), rtol=1e-15)
    lad = pe.se_ladder(100.0, [110.0, 120.0], 1000.0, 0.05, 0.4, 0.0, "call", n_steps=50,
                       n_paths=20_000)
    assert np.all(np.isnan(lad.price)) and np.all(np.isnan(lad.stderr)) and np.all(np.isnan(lad.vrf))
    assert lad.diagnostics["code"] == "degenerate_sample"


def test_cv5_threshold_matches_the_oracle_on_both_sides():
    M = 20_000
    z = float(ndtri(1.0 - 1.0 / M))
    T_hi, T_lo = (z / 0.4) ** 2 * (1 + 1e-6), (z / 0.4) ** 2 * (1 - 1e-3)
    assert O.degenerate_sample(0.4, T_hi, M) and not O.degenerate_sample(0.4, T_lo, M)
    hi = pe.hedge_cv_price(100.0, 110.0, T_hi, 0.0, 0.4, 0.0, n_steps=2, n_paths=M,
                           estimator="plain")
    lo = pe.hedge_cv_price(100.0, 110.0, T_lo, 0.0, 0.4, 0.0, n_steps=2, n_paths=M,
                           estimator="plain")
    assert hi.diagnostics["code"] == "degenerate_sample" and math.isnan(hi.price)
    assert lo.diagnostics["code"] is None and math.isfinite(lo.price)


# --------------------------------------------------------------------------------------------- #
# deterministic cells: closed-form limits with SE 0
# --------------------------------------------------------------------------------------------- #
def _limit(S, K, T, r, sigma, q, right):
    w = 1.0 if right == "call" else -1.0
    if S == 0.0:
        return max(-w * K * math.exp(-r * T), 0.0)
    if sigma == 0.0:
        return max(w * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
    return max(w * (S - K), 0.0)                       # T <= 1e-12: intrinsic value


CASES = [  # (S, K, T, r, sigma, q, limit text)
    (100.0, 90.0, 1.0, 0.05, 0.0, 0.02, "sigma = 0"),
    (100.0, 110.0, 1.0, 0.05, 0.0, 0.02, "sigma = 0"),
    (100.0, 90.0, 0.0, 0.05, 0.3, 0.02, "T <= 1e-12"),
    (100.0, 110.0, 1e-13, 0.05, 0.3, 0.02, "T <= 1e-12"),
    (0.0, 100.0, 1.0, 0.05, 0.3, 0.02, "S = 0"),
]


@pytest.mark.parametrize("S, K, T, r, sigma, q, text", CASES)
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("estimator", pe.CV_ESTIMATORS)
def test_deterministic_cells_give_closed_form_limits_with_zero_se(S, K, T, r, sigma, q, text, right,
                                                                  estimator):
    res = pe.hedge_cv_price(S, K, T, r, sigma, q, right, n_steps=4, n_paths=1000,
                            estimator=estimator)
    expect = _limit(S, K, T, r, sigma, q, right)
    assert_close(res.price, expect, rtol=1e-14, atol=1e-15, label=f"{text} {right}")
    assert_close(res.stderr, 0.0, atol=1e-300)
    assert res.diagnostics["code"] == "closed_form_limit" and res.diagnostics["limit"] == text
    assert type(res.price) is float


def test_deterministic_ladder_has_zero_se_and_nan_vrf():
    lad = pe.se_ladder(100.0, [90.0, 110.0], 1.0, 0.05, 0.0, 0.02, "put", n_steps=4, n_paths=1000)
    expect = [_limit(100.0, K, 1.0, 0.05, 0.0, 0.02, "put") for K in (90.0, 110.0)]
    assert_close(lad.price, np.broadcast_to(expect, lad.price.shape), rtol=1e-14, atol=1e-15)
    assert_close(lad.stderr, 0.0, atol=1e-300)
    assert np.all(np.isnan(lad.vrf)) and lad.diagnostics["vrf_nan_reason"] is not None


def test_existing_paths_api_unchanged():
    """The Phase 5 heads stay as they were (CV1: appended functions only)."""
    import inspect

    assert list(inspect.signature(pe.simulate_paths).parameters)[:4] == ["S0", "T", "n_steps",
                                                                          "n_paths"]
    assert list(inspect.signature(pe.knock_out_call_mc).parameters)[:6] == ["S", "K", "T", "r",
                                                                            "sigma", "q"]
    sig = inspect.signature(pe.hedge_cv_price)
    assert list(sig.parameters)[:7] == ["S", "K", "T", "r", "sigma", "q", "right"]
    assert sig.parameters["n_steps"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["n_steps"].default is inspect.Parameter.empty
    assert sig.parameters["n_paths"].default == 100_000
    assert sig.parameters["estimator"].default == "delta_gamma_cv"
    assert sig.parameters["beta"].default == "fixed" and sig.parameters["seed"].default == 0
    lsig = inspect.signature(pe.se_ladder)
    assert lsig.parameters["estimators"].default == pe.CV_ESTIMATORS
