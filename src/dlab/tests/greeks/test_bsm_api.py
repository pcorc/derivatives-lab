"""dlab.greeks.bsm / dlab.models.black_scholes API contract: R1 shapes, order selection,
string-array ``right``, D-inf / None / NaN input policy, measure and model_id (contract §0 R1,
§1 D-inf / D-measure, §4)."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.core.result import GREEK_FIELDS, FIRST_ORDER, GreekVector, PricingResult
from dlab.greeks import bsm
from dlab.models import black_scholes as bs

ARGS = (100.0, 105.0, 0.5, 0.05, 0.2, 0.01)


# --------------------------------------------------------------------------- R1 shapes

def test_r1_scalar_inputs_give_python_floats_everywhere():
    """R1 (behaviour change): Phase 1 returned 0-d ndarrays for scalar input; now Python floats
    for price, every Greek field and extras["rho_b"]."""
    res = bs.price(*ARGS, greeks=True, higher_order=True)
    assert type(res.price) is float
    for f in GREEK_FIELDS:
        assert type(getattr(res.greeks, f)) is float, f
    assert type(res.greeks.extras["rho_b"]) is float
    # numpy scalars and 0-d arrays count as scalars too
    res0 = bsm.price(np.float64(100.0), np.array(105.0), 0.5, np.float32(0.05), 0.2, 0.01, "call",
                     greeks=True)
    assert type(res0.price) is float and type(res0.greeks.delta) is float
    assert type(bs.d1(*ARGS)) is float and type(bs.d2(*ARGS)) is float


@pytest.mark.parametrize("shape_in, kw, shape_out", [
    ((1,), "S", (1,)), ((3,), "K", (3,)), ((2, 1), "T", (2, 1)), ((4,), "sigma", (4,)),
    ((1,), "right", (1,)), ((0,), "S", (0,)),
])
def test_r1_array_inputs_keep_the_broadcast_shape(shape_in, kw, shape_out):
    """R1: any input with ndim >= 1 -> ndarrays of the broadcast shape; shape (1,) stays (1,)."""
    args = dict(S=100.0, K=105.0, T=0.5, r=0.05, sigma=0.2, q=0.01, right="call")
    n = int(np.prod(shape_in))
    if kw == "right":
        args["right"] = np.full(shape_in, "put")
    else:
        args[kw] = np.full(shape_in, args[kw])
    res = bsm.price(**args, greeks=True, order=3)
    values = [res.price, res.greeks.extras["rho_b"]]
    values += [getattr(res.greeks, f) for f in GREEK_FIELDS]
    for v in values:
        assert isinstance(v, np.ndarray) and v.shape == shape_out and v.dtype == np.float64
    if n:
        d = bs.d1(args["S"], args["K"], args["T"], args["r"], args["sigma"], args["q"]) \
            if kw != "right" else None
        assert d is None or d.shape == shape_out


def test_r1_broadcasting_two_axes():
    res = bsm.price(np.array([90.0, 100.0, 110.0])[:, None], np.array([95.0, 105.0]), 1.0, 0.05,
                    0.2, greeks=True)
    assert res.price.shape == (3, 2) and res.greeks.gamma.shape == (3, 2)
    assert res.greeks.extras["rho_b"].shape == (3, 2)


# --------------------------------------------------------------------------- order selection

@pytest.mark.parametrize("order", [1, 2, 3])
def test_order_selects_fields(order):
    gv = bsm.greeks(*ARGS, order=order)
    assert isinstance(gv, GreekVector) and gv.vega_kind == "sigma"
    for f in GREEK_FIELDS:
        present = getattr(gv, f) is not None
        assert present == (f in bsm.ORDER_FIELDS[order]), (order, f)
    assert "rho_b" in gv.extras
    assert bsm.ORDER_FIELDS[1] == FIRST_ORDER and bsm.ORDER_FIELDS[3] == GREEK_FIELDS


def test_orders_agree_on_shared_fields_and_price_does_not_depend_on_greeks_flag():
    g1, g3 = bsm.greeks(*ARGS, order=1), bsm.greeks(*ARGS, order=3)
    for f in FIRST_ORDER:
        assert getattr(g1, f) == pytest.approx(getattr(g3, f), rel=1e-15, abs=1e-300)
    assert bs.price(*ARGS).price == pytest.approx(bs.price(*ARGS, greeks=True).price, rel=1e-15)


@pytest.mark.parametrize("bad", [0, 4, 1.0, True, "1", None])
def test_invalid_order_raises(bad):
    with pytest.raises(ValueError, match="order must be 1, 2 or 3"):
        bsm.greeks(*ARGS, order=bad)


def test_higher_order_needs_greeks():
    with pytest.raises(ValueError, match="higher_order=True needs greeks=True"):
        bs.price(*ARGS, higher_order=True)
    with pytest.raises(ValueError, match="needs greeks=True"):
        bsm.price(*ARGS, order=2)


def test_black_scholes_greeks_default_is_first_order_plus_epsilon_and_rho_b():
    """black_scholes.price(greeks=True) keeps the Phase 1 fields and adds epsilon and
    extras["rho_b"]; higher_order=True adds the eight higher-order fields; the higher_order flag
    is keyword-only (frozen positional signature)."""
    g = bs.price(*ARGS, greeks=True).greeks
    assert g.vanna is None and g.epsilon is not None and "rho_b" in g.extras
    gh = bs.price(*ARGS, greeks=True, higher_order=True).greeks
    assert all(getattr(gh, f) is not None for f in GREEK_FIELDS)
    with pytest.raises(TypeError):
        bs.price(*ARGS, "call", True, True)


# --------------------------------------------------------------------------- right

def test_right_accepts_strings_lists_and_arrays():
    lst = bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, ["call", "put", "call"]).price
    arr = bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, np.array(["call", "put", "call"])).price
    obj = bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, np.array(["call", "put", "call"],
                                                                dtype=object)).price
    c = bsm.price(100.0, 100.0, 1.0, 0.05, 0.2).price
    p = bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, right="put").price
    for v in (lst, arr, obj):
        assert v[0] == pytest.approx(c, rel=1e-15) and v[1] == pytest.approx(p, rel=1e-15)


@pytest.mark.parametrize("bad", ["CALL", "c", "", None, 1, ["call", "straddle"], ["call", None],
                                 np.array([1.0, -1.0]), [b"call"]])
def test_invalid_right_raises(bad):
    with pytest.raises(ValueError, match="right must be 'call' or 'put'"):
        bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, bad)
    with pytest.raises(ValueError, match="right must be 'call' or 'put'"):
        bs.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, right=bad)


# --------------------------------------------------------------------------- input policy

@pytest.mark.parametrize("name, label", [("S", "spot S"), ("K", "strike K"),
                                         ("T", "time to expiry T"), ("sigma", "volatility sigma"),
                                         ("r", "rate r"), ("q", "dividend yield q")])
@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_d_inf_every_input_including_r_and_q(name, label, bad):
    """D-inf: +/-inf in any input (r and q included, new in Phase 2 for BS) raises naming it.
    Before (Phase 1): r = +inf priced NaN / 0 silently."""
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.01)
    args[name] = bad
    with pytest.raises(ValueError, match=rf"{label} must be finite or NaN"):
        bsm.price(**args)
    args[name] = np.array([1.0, bad]) if name not in ("K",) else np.array([100.0, bad])
    with pytest.raises(ValueError, match=rf"{label} must be finite or NaN"):
        bs.price(**args, greeks=True)


@pytest.mark.parametrize("name", ["S", "K", "T", "r", "sigma", "q"])
def test_none_and_non_numeric_inputs_raise_naming_the_argument(name):
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.01)
    args[name] = None
    with pytest.raises(ValueError, match=rf"\b{name}\b.*None"):
        bsm.greeks(**args)
    args[name] = "abc"
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        bsm.greeks(**args)


@pytest.mark.parametrize("pos", range(6))
def test_nan_propagates_to_every_field_without_warning(pos):
    vals = [np.array([100.0, 100.0]), 105.0, 0.5, 0.05, 0.2, 0.01]
    vals[pos] = np.array([vals[pos] if np.ndim(vals[pos]) == 0 else 100.0, math.nan]) \
        if pos else np.array([100.0, math.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for right in ("call", "put"):
            res = bsm.price(*vals, right, greeks=True, order=3)
            fields = [res.price, res.greeks.extras["rho_b"]] + \
                [getattr(res.greeks, f) for f in GREEK_FIELDS]
            for v in fields:
                assert np.isnan(v[1]) and np.isfinite(v[0])


# --------------------------------------------------------------------------- measure / model_id

def test_measure_and_model_id():
    for res in (bs.price(*ARGS), bsm.price(*ARGS, greeks=True, order=2)):
        assert isinstance(res, PricingResult)
        assert res.measure == "Q" and res.model_id == "black_scholes"
        assert res.diagnostics["model"] == "black_scholes"
    assert bs.price(*ARGS, greeks=True).diagnostics["greeks_order"] == 1
