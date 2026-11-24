"""Phase 2 fix round (independent engine review E4, E5, E8) for dlab.greeks.numerical and the
Monte Carlo control variate.

- E4: inside the batched Monte Carlo Greeks every batch estimated its own control-variate beta
  in sample, an O(1/n_batch) bias common to all batches and therefore absent from the batch SE
  (review: 2000 paths/batch, price z = 3.5, vega z = 3.8, theta z = -3.4 over 60 seeds). The
  engine now fixes beta from an independent pilot run (unbiased for any fixed beta);
  ``monte_carlo.price(cv_beta=...)`` takes the fixed beta.
- E5: the all-NaN fallback model_id is built from model_kwargs (method / scheme).
- E8: an integral float n_paths is accepted as by monte_carlo.price.

References are closed-form BSM (dlab.greeks.bsm), never the code under test.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.greeks.numerical import numerical_greeks
from dlab.models import binomial, finite_difference, monte_carlo

S, K, T, R, SIG, Q = 100.0, 100.0, 1.0, 0.05, 0.2, 0.01


# --------------------------------------------------------------------------------------- E4


def test_e4_monte_carlo_fixed_cv_beta_is_unbiased_where_in_sample_is_not():
    """1500 independent 16-path runs: the in-sample beta's O(1/n) bias is visible (z > 4); a fixed
    beta (here the large-sample optimum, independent of the paths) is unbiased (|z| < 4)."""
    ref = bsm.price(S, K, T, R, SIG, Q, "call").price
    beta = monte_carlo.price(S, K, T, R, SIG, Q, n_paths=400_000, seed=99).diagnostics["cv_beta"]
    n_rep = 1500
    ins = np.empty(n_rep)
    fix = np.empty(n_rep)
    for i in range(n_rep):
        ins[i] = monte_carlo.price(S, K, T, R, SIG, Q, n_paths=16, seed=10_000 + i).price
        res = monte_carlo.price(S, K, T, R, SIG, Q, n_paths=16, seed=10_000 + i, cv_beta=beta)
        fix[i] = res.price
    z_in = (ins.mean() - ref) / (ins.std(ddof=1) / math.sqrt(n_rep))
    z_fix = (fix.mean() - ref) / (fix.std(ddof=1) / math.sqrt(n_rep))
    assert abs(z_in) > 4.0, z_in            # documents the defect the fix removes
    assert abs(z_fix) < 4.0, z_fix
    assert res.diagnostics["cv_beta_source"] == "fixed"


def test_e4_cv_beta_validation():
    with pytest.raises(ValueError, match="cv_beta"):
        monte_carlo.price(S, K, T, R, SIG, Q, n_paths=100, cv_beta=np.inf)
    with pytest.raises(ValueError, match="cv_beta"):
        monte_carlo.price(S, K, T, R, SIG, Q, n_paths=100, control_variate=False, cv_beta=0.5)
    with pytest.raises(ValueError, match="cv_beta"):
        monte_carlo.price(S, np.array([90.0, 100.0]), T, R, SIG, Q, n_paths=100,
                          cv_beta=np.array([0.1, 0.2, 0.3]))
    res = monte_carlo.price(S, np.array([90.0, 100.0]), T, R, SIG, Q, n_paths=100, cv_beta=0.4)
    assert np.array_equal(res.diagnostics["cv_beta"], [0.4, 0.4])


def test_e4_batched_greeks_have_no_control_variate_bias():
    """Small batches (100 paths) amplify the in-sample bias: Phase 2 draft vega z ~ +12, theta
    z ~ -15, price z ~ +14 over 100 seeds. With the pilot beta the bias is gone (|z| < 4 over 30
    seeds) and the batch SE is calibrated (empirical sd / mean SE in (0.6, 1.6))."""
    names = ("vega", "theta")
    ref = bsm.greeks(S, K, T, R, SIG, Q, "call")
    pref = bsm.price(S, K, T, R, SIG, Q, "call").price
    est = {f: [] for f in (*names, "price")}
    ses = {f: [] for f in (*names, "price")}
    n_rep = 30
    for i in range(n_rep):
        g = numerical_greeks("monte_carlo", S, K, T, R, SIG, Q, "call", names=names,
                             seed=5000 + i, model_kwargs={"n_paths": 2000})
        for f in names:
            est[f].append(getattr(g, f))
            ses[f].append(g.extras["stderr"][f])
        est["price"].append(g.extras["price"])
        ses["price"].append(g.extras["stderr"]["price"])
    d = g.extras["diagnostics"]
    assert "pilot" in d["control_variate"]
    for f, truth in (("vega", ref.vega), ("theta", ref.theta), ("price", pref)):
        v, e = np.array(est[f]), np.array(ses[f])
        z = (v.mean() - truth) / (v.std(ddof=1) / math.sqrt(n_rep))
        ratio = v.std(ddof=1) / math.sqrt((e**2).mean())
        assert abs(z) < 4.0, (f, z)
        assert 0.6 < ratio < 1.6, (f, ratio)


def test_e4_control_variate_off_or_caller_beta_skips_the_pilot():
    g = numerical_greeks("monte_carlo", S, K, T, R, SIG, Q, names=("delta",),
                         model_kwargs={"n_paths": 4000, "control_variate": False})
    assert g.extras["diagnostics"]["control_variate"] == "off"
    g = numerical_greeks("monte_carlo", S, K, T, R, SIG, Q, names=("delta",),
                         model_kwargs={"n_paths": 4000, "cv_beta": 0.3})
    assert g.extras["diagnostics"]["control_variate"] == "fixed (caller cv_beta)"


# --------------------------------------------------------------------------------------- E5


@pytest.mark.parametrize("model,kw,expected", [
    ("binomial", {}, "binomial:crr"),
    ("binomial", {"method": "lr"}, "binomial:lr"),
    ("finite_difference", {}, "finite_difference:crank_nicolson"),
    ("finite_difference", {"scheme": "implicit"}, "finite_difference:implicit"),
    ("monte_carlo", {"n_paths": 100}, "monte_carlo"),
    ("baw", {}, "baw"),
])
def test_e5_all_nan_fallback_model_id_follows_model_kwargs(model, kw, expected):
    """Review repro: 'binomial:crr' was reported for method='lr' and 'finite_difference' had no
    scheme when every cell was NaN (contract D-measure strings)."""
    style = "american" if model == "baw" else None
    g = numerical_greeks(model, np.nan, 100.0, 1.0, 0.05, 0.2, style=style, model_kwargs=kw)
    assert g.extras["diagnostics"]["model_id"] == expected
    # and it is the id the pricer itself reports on a live cell
    live = numerical_greeks(model, 100.0, 100.0, 1.0, 0.05, 0.2, style=style, names=("delta",),
                            model_kwargs=kw)
    assert live.extras["diagnostics"]["model_id"] == expected


def test_e5_ids_match_the_pricers():
    assert binomial.price(100.0, 100.0, 1.0, 0.05, 0.2, method="lr").model_id == "binomial:lr"
    assert (finite_difference.price(100.0, 100.0, 1.0, 0.05, 0.2, scheme="implicit").model_id
            == "finite_difference:implicit")


# --------------------------------------------------------------------------------------- E8


def test_e8_integral_float_n_paths_accepted_like_monte_carlo_price():
    """Review repro: numerical_greeks rejected n_paths = 40000.0 (monte_carlo.price accepts it)."""
    a = numerical_greeks("monte_carlo", S, K, T, R, SIG, Q, names=("delta",),
                         model_kwargs={"n_paths": 4000.0})
    b = numerical_greeks("monte_carlo", S, K, T, R, SIG, Q, names=("delta",),
                         model_kwargs={"n_paths": 4000})
    assert a.delta == b.delta
    assert a.extras["diagnostics"]["n_paths_per_batch"] == 200
    for bad in (4000.5, float("inf"), float("nan"), True, "4000", None):
        with pytest.raises(ValueError, match="n_paths"):
            numerical_greeks("monte_carlo", S, K, T, R, SIG, Q, names=("delta",),
                             model_kwargs={"n_paths": bad})
