"""Losses of ``dlab.volforecast.evaluation``: QLIKE (both forms) and MSE (Phase 6 contract §6.1, §6.3 G-QLIKE).

Rows covered (contract §6.3, VF8; ERRATA GV-24):

* **G-QLIKE** (proxy [1, 2, .5, 3]e-4; f1 [1.2, 1.5, .8, 2.0]e-4; f2 [.9, 2.5, .4, 2.6]e-4): normalized means
  0.062711168037 / 0.016623976415, the Patton and normalized loss differentials equal (atol 1e-14), MSE
  3.45e-9 / 1.075e-9, QLIKE(x, x) normalized = 0, proxy 0 → normalized NaN plus a diagnostic and Patton
  = ln f = −9.210340371976 at f 1e-4, f ≤ 0 raises.
* spec §8 Phase 2 acceptance: normalized QLIKE ≥ 0 with equality iff proxy = forecast.
* R1 shapes (scalars → Python floats, (1,) stays (1,), broadcasting), D-inf (±inf raises naming the argument),
  NaN propagates cell by cell, bools refused, and warning safety (VF4: no RuntimeWarning at a zero proxy).

Golden sources: ``dlab.tests._p6_oracle.evaluation`` computed inside each test (and its stored full-precision
values at rel 1e-11 across venvs); never the code under test.

Sources: Phase 6 interface contract §0.1 R1, §0.2 D-inf, §0.3 VF4, VF8, §6.1, §6.3; SPEC_GREEKS §3.9, §8 Phase 2;
catalog GV.C21; ERRATA GV-24.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as O
from dlab.volforecast import evaluation as E

G = O.GOLDENS["G-QLIKE"]
PROXY = np.array(G.setup["proxy"])
F1 = np.array(G.setup["f1"])
F2 = np.array(G.setup["f2"])


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# --------------------------------------------------------------------------------------------- #
# G-QLIKE
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("which", ["f1", "f2"])
def test_g_qlike_normalized_mean_matches_the_oracle(which):
    f = F1 if which == "f1" else F2
    lib = E.qlike(PROXY, f, form="normalized")
    assert_close(lib, O.qlike_normalized(PROXY, f), rtol=1e-12, label="normalized per row")
    mean_o, excluded = O.normalized_mean(PROXY, f)
    assert excluded == 0
    assert_close(float(np.mean(lib)), mean_o, rtol=1e-12, label="normalized mean")
    assert_close(float(np.mean(lib)), G.values[f"normalized_mean_{which}"], rtol=1e-11, label="stored golden")


@pytest.mark.parametrize("which", ["f1", "f2"])
def test_g_qlike_patton_and_mse_match_the_oracle(which):
    f = F1 if which == "f1" else F2
    assert_close(E.qlike(PROXY, f), O.qlike_patton(PROXY, f), rtol=1e-14, label="patton per row")
    assert_close(E.qlike(PROXY, f, form="patton"), O.qlike_patton(PROXY, f), rtol=1e-14)
    assert_close(float(np.mean(E.qlike(PROXY, f))), G.values[f"patton_mean_{which}"], rtol=1e-11)
    assert_close(E.mse(PROXY, f), O.mse(PROXY, f), rtol=1e-14, label="mse per row")
    assert_close(float(np.mean(E.mse(PROXY, f))), G.values[f"mse_mean_{which}"], rtol=1e-11, label="mse mean")


def test_g_qlike_patton_and_normalized_differentials_are_equal():
    """GV-24: h/f − ln(h/f) − 1 and h/f + ln f differ by a function of h only, so their loss differentials
    between two forecasts agree (measured 8.9e-16 by the reader; d − log1p(d) gives 2.5e-16)."""
    dp = E.qlike(PROXY, F1) - E.qlike(PROXY, F2)
    dn = E.qlike(PROXY, F1, form="normalized") - E.qlike(PROXY, F2, form="normalized")
    assert_close(dn, dp, atol=1e-14, label="differentials")


def test_g_qlike_zero_proxy_normalized_nan_with_diagnostic_and_patton_ln_f():
    val, info = E.qlike(0.0, 1e-4, form="normalized", return_info=True)
    assert isinstance(val, float) and math.isnan(val)
    assert info["code"] == "zero_proxy" and info["n_zero_proxy"] == 1 and info["form"] == "normalized"
    pat = E.qlike(0.0, 1e-4)
    assert_close(pat, math.log(1e-4), rtol=1e-15, label="patton at a zero proxy = ln f")
    assert_close(pat, G.values["patton_zero_proxy"], rtol=1e-11)
    pv, pinfo = E.qlike(0.0, 1e-4, return_info=True)
    assert pinfo["code"] is None and pinfo["n_zero_proxy"] == 1
    assert_close(pv, pat, rtol=1e-15)


def test_zero_proxy_cells_only_are_nan_in_an_array():
    h = np.array([0.0, 1e-4, 0.0, 2e-4])
    f = np.full(4, 1e-4)
    val, info = E.qlike(h, f, form="normalized", return_info=True)
    assert np.isnan(val[[0, 2]]).all() and np.isfinite(val[[1, 3]]).all()
    assert info["n_zero_proxy"] == 2 and info["code"] == "zero_proxy"
    assert_close(val[[1, 3]], O.qlike_normalized(h[[1, 3]], f[[1, 3]]), rtol=1e-14)


def test_qlike_of_equal_arguments_is_zero_and_positive_otherwise():
    """Spec §8 Phase 2: QLIKE ≥ 0 with equality iff equal (normalized form)."""
    x = np.array([1e-6, 3.7e-5, 1e-4, 2.5e-3, 0.02])
    assert_close(E.qlike(x, x, form="normalized"), np.zeros(5), atol=1e-300, label="QLIKE(x, x)")
    rng = np.random.default_rng([2026, 501])
    h = rng.uniform(1e-6, 1e-3, 500)
    f = h * np.exp(rng.normal(0.0, 0.5, 500))
    q = E.qlike(h, f, form="normalized")
    assert (q > 0.0).all()
    assert_close(q, O.qlike_normalized(h, f), rtol=1e-12)
    near = h * (1.0 + 1e-6)
    assert (E.qlike(h, near, form="normalized") > 0.0).all()


# --------------------------------------------------------------------------------------------- #
# R1 shapes, NaN, D-inf, refusals
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("fn", ["qlike", "qlike_normalized", "mse"])
def test_r1_shapes(fn):
    call = {"qlike": lambda h, f: E.qlike(h, f), "mse": E.mse,
            "qlike_normalized": lambda h, f: E.qlike(h, f, form="normalized")}[fn]
    out = call(2e-4, 1e-4)
    assert type(out) is float
    out = call(np.float64(2e-4), np.array(1e-4))
    assert type(out) is float
    out = call(np.array([2e-4]), 1e-4)
    assert isinstance(out, np.ndarray) and out.shape == (1,)
    out = call(np.array([2e-4, 1e-4, 3e-4]), 1e-4)
    assert out.shape == (3,)
    out = call(np.full((2, 3), 2e-4), np.array([1e-4, 2e-4, 3e-4]))
    assert out.shape == (2, 3)


def test_nan_propagates_cell_by_cell():
    h = np.array([2e-4, np.nan, 1e-4])
    f = np.array([1e-4, 1e-4, np.nan])
    for out in (E.qlike(h, f), E.qlike(h, f, form="normalized"), E.mse(h, f)):
        assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isnan(out[2])
    assert math.isnan(E.qlike(np.nan, 1e-4))


@pytest.mark.parametrize("form", ["patton", "normalized"])
@pytest.mark.parametrize("bad", [0.0, -1e-4, [1e-4, 0.0], [1e-4, -2e-4]])
def test_nonpositive_forecast_raises_naming_forecast(form, bad):
    h = 1e-4 if np.ndim(bad) == 0 else [1e-4, 1e-4]
    with pytest.raises(ValueError, match="forecast"):
        E.qlike(h, bad, form=form)


@pytest.mark.parametrize("fn", ["qlike", "mse"])
def test_negative_proxy_raises_naming_proxy(fn):
    with pytest.raises(ValueError, match="proxy"):
        getattr(E, fn)(-1e-4, 1e-4)
    with pytest.raises(ValueError, match="proxy"):
        getattr(E, fn)([1e-4, -1e-8], [1e-4, 1e-4])


@pytest.mark.parametrize("fn", ["qlike", "mse"])
@pytest.mark.parametrize("arg", ["proxy", "forecast"])
@pytest.mark.parametrize("inf", [np.inf, -np.inf])
def test_inf_raises_naming_the_argument(fn, arg, inf):
    kw = {"proxy": [1e-4, 2e-4], "forecast": [1e-4, 2e-4]}
    kw[arg] = [1e-4, inf]
    with pytest.raises(ValueError, match=arg):
        getattr(E, fn)(kw["proxy"], kw["forecast"])


@pytest.mark.parametrize("fn", ["qlike", "mse"])
@pytest.mark.parametrize("bad", [True, None, "1e-4", [True, False], object()])
def test_non_numeric_and_bool_inputs_are_refused(fn, bad):
    with pytest.raises(ValueError, match="proxy"):
        getattr(E, fn)(bad, 1e-4)
    with pytest.raises(ValueError, match="forecast"):
        getattr(E, fn)(1e-4, bad)


def test_shape_mismatch_and_bad_options_raise():
    with pytest.raises(ValueError, match="broadcast"):
        E.qlike([1e-4, 2e-4], [1e-4, 2e-4, 3e-4])
    with pytest.raises(ValueError, match="form"):
        E.qlike(1e-4, 1e-4, form="ratio")
    with pytest.raises(ValueError, match="return_info"):
        E.qlike(1e-4, 1e-4, return_info=1)


def test_inputs_are_not_mutated():
    h = np.array([1e-4, 0.0])
    f = np.array([2e-4, 1e-4])
    h0, f0 = h.copy(), f.copy()
    E.qlike(h, f, form="normalized")
    E.mse(h, f)
    assert np.array_equal(h, h0) and np.array_equal(f, f0)
