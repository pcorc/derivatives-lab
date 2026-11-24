"""Tests for dlab._util.arrays — the single implementation of owner decision R1 (return shapes).

R1: if every numeric input of a call is 0-d (Python / numpy scalar or 0-d array), price, stderr
and every numeric GreekVector field are Python ``float``; if any numeric input has ndim >= 1 they
are ``np.ndarray`` with the broadcast shape (a shape-(1,) input stays shape (1,)). Per-cell arrays
in ``GreekVector.extras`` follow the same rule; other diagnostics are unchanged unless named.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab._util.arrays import all_scalar, as_float_array, finalize, to_output
from dlab.core.result import GREEK_FIELDS, GreekVector, PricingResult
from dlab.tests._helpers import assert_close

# ---------------------------------------------------------------------------------------------
# all_scalar
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("xs", [
    (1.0,), (1,), (np.float64(1.0),), (np.int64(3),), (np.array(2.0),),
    (np.float32(1.5), 2.0, np.array(1)), (1.0, None, 2.0), ("call",),
    (100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put"), (), (None,), (np.nan,),
])
def test_all_scalar_true(xs):
    assert all_scalar(*xs) is True


@pytest.mark.parametrize("xs", [
    (np.array([1.0]),), ([1.0],), ((1.0,),), (1.0, np.zeros((2, 3))), (np.zeros((0,)),),
    (1.0, None, [2.0, 3.0]), (100.0, 100.0, 1.0, 0.05, 0.2, 0.0, ["call", "put"]),
    (np.zeros((1, 1)),),
])
def test_all_scalar_false(xs):
    assert all_scalar(*xs) is False


# ---------------------------------------------------------------------------------------------
# as_float_array
# ---------------------------------------------------------------------------------------------


def test_as_float_array_converts_and_keeps_shape():
    a = as_float_array([1, 2, 3], "K")
    assert a.dtype == np.float64 and a.shape == (3,)
    assert as_float_array(5, "S").shape == () and as_float_array(5, "S").dtype == np.float64
    assert as_float_array(np.zeros((2, 3), dtype=np.int32), "T").dtype == np.float64
    assert np.isnan(as_float_array(np.nan, "S"))   # NaN is a valid (missing) value
    x = np.array([1.0, 2.0])
    assert as_float_array(x, "K") is x             # no copy for float64 input (documented)


@pytest.mark.parametrize("bad", [None, [1.0, None], (None,), np.array([1.0, None], dtype=object),
                                 [[1.0, 2.0], [None, 3.0]]])
def test_as_float_array_rejects_none_naming_argument(bad):
    with pytest.raises(ValueError, match=r"\bstrike_K\b.*None"):
        as_float_array(bad, "strike_K")


@pytest.mark.parametrize("bad", ["abc", "1.0", ["1.0", "2.0"], ["1.0", "x"], b"1", {"a": 1},
                                 object(), [[1.0, 2.0], [3.0]], 1 + 2j, [1.0, 2j],
                                 np.array(["1.0"]),
                                 np.array(["2026-01-01"], dtype="datetime64[D]")])
def test_as_float_array_rejects_non_numeric_naming_argument(bad):
    with pytest.raises(ValueError, match=r"\bsigma\b"):
        as_float_array(bad, "sigma")


_BAD_NUMERIC = "sigma must be real-numeric (a float or a rectangular array of floats), got "


@pytest.mark.parametrize("bad, shown", [
    ("abc", "'abc'"),
    (b"1", "b'1'"),
    (1 + 2j, "(1+2j)"),
    ([[1.0, 2.0], [3.0]], "[[1.0, 2.0], [3.0]]"),
    ({"a": 1}, "{'a': 1}"),
    (["x" * 10] * 10, repr(["x" * 10] * 10)[:77] + "..."),      # repr truncated at 80 chars
    (np.array(["1.0"]), "array(['1.0'], dtype='<U3')"),
])
def test_as_float_array_error_messages_are_unchanged(bad, shown):
    """The input-policy messages keep their exact text (repr of the input, cut to 80 characters)
    now that the repr is built only on the error path (upstream item from the Phase 4 build)."""
    with pytest.raises(ValueError) as ei:
        as_float_array(bad, "sigma")
    assert str(ei.value) == _BAD_NUMERIC + shown
    with pytest.raises(ValueError) as ei:
        as_float_array([1.0, None], "strike_K")
    assert str(ei.value) == "strike_K must not be None (pass NaN to mark a missing value)"


class _CountingArray(np.ndarray):
    """A float64 ndarray subclass that counts ``repr`` calls (probe for an eager message)."""

    calls = 0

    def __repr__(self) -> str:
        type(self).calls += 1
        return super().__repr__()


class _CountingList(list):
    calls = 0

    def __repr__(self) -> str:
        type(self).calls += 1
        return super().__repr__()


def test_as_float_array_builds_no_repr_on_valid_input():
    """Regression (Phase 4 upstream item): the error text used to be formatted eagerly, so every
    valid call paid repr(x) (about 0.3 ms for a 100-element array). The repr is now built only
    when the input is refused."""
    _CountingArray.calls = _CountingList.calls = 0
    a = np.arange(100.0).view(_CountingArray)
    out = as_float_array(a, "K")
    assert out.shape == (100,) and out.dtype == np.float64
    lst = _CountingList([1.0, 2.0, 3.0])
    assert as_float_array(lst, "K").shape == (3,)
    assert (_CountingArray.calls, _CountingList.calls) == (0, 0)
    bad = _CountingList(["x", "y"])
    with pytest.raises(ValueError, match=r"\bK\b.*\['x', 'y'\]"):
        as_float_array(bad, "K")
    assert _CountingList.calls == 1                     # the message still shows the input


@pytest.mark.performance
def test_as_float_array_cost_on_float64_arrays():
    """Reported timing with a generous bound: a valid float64 array costs microseconds, not the
    repr of the array (before the fix about 300 us per call at n = 100, 58 us at n = 10,000)."""
    import timeit
    for n in (100, 10_000):
        x = np.zeros(n)
        per_call = min(timeit.repeat(lambda: as_float_array(x, "K"), number=200, repeat=5)) / 200
        assert per_call < 25e-6, (n, per_call)


# ---------------------------------------------------------------------------------------------
# to_output
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("x", [1.5, np.float64(1.5), np.float32(1.5), np.array(1.5),
                               np.array([1.5]), np.array([[1.5]]), 1, np.int64(1), [1.5]])
def test_to_output_scalar_gives_python_float(x):
    out = to_output(x, True)
    assert type(out) is float
    assert_close(out, float(np.asarray(x).ravel()[0]), rtol=1e-15, label="value kept")


def test_to_output_scalar_nan_and_none():
    assert np.isnan(to_output(np.array([np.nan]), True))
    assert type(to_output(np.nan, True)) is float
    assert to_output(None, True) is None and to_output(None, False) is None


def test_to_output_scalar_rejects_multi_element():
    with pytest.raises(ValueError, match="shape"):
        to_output(np.zeros(2), True)
    with pytest.raises(ValueError, match="shape"):
        to_output(np.zeros((0,)), True)


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 3), (1, 1)])
def test_to_output_array_keeps_shape(shape):
    x = np.arange(int(np.prod(shape)), dtype=float).reshape(shape)
    out = to_output(x, False)
    assert isinstance(out, np.ndarray) and out.shape == shape and out.dtype == np.float64
    assert_close(out, x, atol=1e-15, label="values")


def test_to_output_array_converts_lists_and_ints_to_float_arrays():
    out = to_output([1, 2], False)
    assert isinstance(out, np.ndarray) and out.dtype == np.float64 and out.shape == (2,)


def test_to_output_array_broadcasts_to_shape():
    out = to_output(0.0, False, shape=(2, 3))
    assert out.shape == (2, 3) and out.flags.writeable
    out[0, 0] = 1.0                                   # an independent array, not a broadcast view
    assert_close(out[1, 2], 0.0, atol=1e-15, label="other cells untouched")
    out = to_output(np.array([1.0, 2.0, 3.0]), False, shape=(2, 3))
    assert_close(out, [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]], atol=1e-15, label="row broadcast")
    x = np.ones((2, 3))
    assert to_output(x, False, shape=(2, 3)) is x     # already the right shape: unchanged


def test_to_output_array_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        to_output(np.zeros(4), False, shape=(2, 3))
    with pytest.raises(ValueError, match="shape"):
        to_output(np.zeros(6), False, shape=(2, 3))   # no silent reshape, only broadcasting


def test_to_output_array_zero_d_without_shape_raises():
    """Array mode with a 0-d value is a pricer bug (the broadcast shape has ndim >= 1)."""
    with pytest.raises(ValueError, match="0-d"):
        to_output(1.0, False)


# ---------------------------------------------------------------------------------------------
# finalize
# ---------------------------------------------------------------------------------------------


_CONST = 0.5   # a non-per-cell Python float in extras: passed through as the same object


def _result(shape, *, all_fields=True, stderr=True):
    n = int(np.prod(shape))
    base = np.arange(1.0, n + 1.0).reshape(shape)
    fields = GREEK_FIELDS if all_fields else ("delta", "gamma", "vega", "theta", "rho")
    g = GreekVector(**{f: base * (i + 1) for i, f in enumerate(fields)},
                    extras={"rho_b": -base, "count": np.full(shape, 7, dtype=np.int64),
                            "flag": np.full(shape, True), "label": "bsm", "const": _CONST,
                            "stderr": {"delta": base * 0.01, "gamma": base * 0.02}},
                    vega_kind="sigma")
    return PricingResult(base * 10.0, g, base * 0.1 if stderr else None,
                         {"model": "x", "boundary": base * 3.0, "status": np.full(shape, "ok"),
                          "n_paths": 1000},
                         measure="Q", model_id="black_scholes")


@pytest.mark.parametrize("shape", [(), (1,), (1, 1)])
def test_finalize_scalar_mode_gives_python_floats(shape):
    res = _result(shape)
    boundary = res.diagnostics["boundary"]
    out = finalize(res, True)
    assert out is res                                 # same object, mutated in place
    assert type(res.price) is float and type(res.stderr) is float
    assert_close(res.price, 10.0, rtol=1e-15, label="price")
    for i, f in enumerate(GREEK_FIELDS):
        v = getattr(res.greeks, f)
        assert type(v) is float, f
        assert_close(v, float(i + 1), rtol=1e-15, label=f)
    ex = res.greeks.extras
    assert type(ex["rho_b"]) is float
    assert_close(ex["rho_b"], -1.0, rtol=1e-15, label="extras rho_b")
    assert type(ex["count"]) is int and ex["count"] == 7
    assert type(ex["flag"]) is bool and ex["flag"] is True
    assert ex["label"] == "bsm" and ex["const"] is _CONST
    assert type(ex["stderr"]["delta"]) is float and type(ex["stderr"]["gamma"]) is float
    # schema fields untouched
    assert res.greeks.vega_kind == "sigma"
    assert res.measure == "Q" and res.model_id == "black_scholes"
    # diagnostics unchanged unless named
    assert res.diagnostics["boundary"] is boundary and np.shape(boundary) == shape
    assert res.diagnostics["n_paths"] == 1000 and res.diagnostics["model"] == "x"


def test_finalize_scalar_mode_named_diagnostics():
    res = finalize(_result((1,)), True, diagnostics_keys=("boundary", "status", "missing_key"))
    assert type(res.diagnostics["boundary"]) is float
    assert_close(res.diagnostics["boundary"], 3.0, rtol=1e-15, label="named diagnostic")
    assert type(res.diagnostics["status"]) is str and res.diagnostics["status"] == "ok"
    assert "missing_key" not in res.diagnostics


@pytest.mark.parametrize("shape", [(1,), (3,), (2, 3)])
def test_finalize_array_mode_keeps_shapes(shape):
    res = _result(shape)
    ref = _result(shape)
    finalize(res, False)
    assert isinstance(res.price, np.ndarray) and res.price.shape == shape
    assert isinstance(res.stderr, np.ndarray) and res.stderr.shape == shape
    for f in GREEK_FIELDS:
        v = getattr(res.greeks, f)
        assert isinstance(v, np.ndarray) and v.shape == shape and v.dtype == np.float64, f
        assert_close(v, getattr(ref.greeks, f), atol=1e-15, label=f)
    ex = res.greeks.extras
    assert ex["rho_b"].shape == shape and ex["count"].shape == shape
    assert ex["stderr"]["delta"].shape == shape
    assert ex["label"] == "bsm" and ex["const"] is _CONST
    assert res.diagnostics["boundary"].shape == shape


def test_finalize_array_mode_broadcasts_constant_greeks_with_shape():
    g = GreekVector(delta=np.array([0.1, 0.2, 0.3]), gamma=0.0, vega=np.zeros(3),
                    theta=np.zeros(3), rho=None)
    res = finalize(PricingResult(np.ones(3), g), False, shape=(3,))
    assert res.greeks.gamma.shape == (3,) and res.greeks.rho is None
    with pytest.raises(ValueError, match="0-d"):
        finalize(PricingResult(np.ones(3), GreekVector(gamma=0.0)), False)


def test_finalize_handles_missing_greeks_stderr_and_partial_fields():
    res = finalize(PricingResult(np.array([4.2])), True)
    assert type(res.price) is float and res.greeks is None and res.stderr is None
    res = finalize(PricingResult(np.array([4.2]), GreekVector(delta=np.array([0.5]))), True)
    assert type(res.greeks.delta) is float
    assert res.greeks.gamma is None and res.greeks.vanna is None
    res = finalize(PricingResult(np.array([4.2]), GreekVector(delta=np.array([0.5]))), False)
    assert res.greeks.delta.shape == (1,) and res.price.shape == (1,)


def test_finalize_scalar_mode_rejects_multi_element_output():
    with pytest.raises(ValueError, match="shape"):
        finalize(PricingResult(np.zeros(2)), True)
    with pytest.raises(ValueError, match="shape"):
        finalize(PricingResult(1.0, GreekVector(delta=np.zeros(2))), True)


def test_finalize_scalar_mode_leaves_non_per_cell_extras():
    """A multi-element extras array in a scalar call is not per-cell (e.g. a parameter vector)."""
    vec = np.array([1.0, 2.0, 3.0, 4.0])
    gv = GreekVector(delta=1.0, extras={"heston_coords": vec})
    res = finalize(PricingResult(np.array(1.0), gv), True)
    assert res.greeks.extras["heston_coords"] is vec


def test_finalize_nested_greekvector_in_extras():
    inner = GreekVector(delta=np.array([0.01]), extras={"x": np.array([2.0])})
    gv = GreekVector(delta=np.array([0.5]), extras={"stderr": inner})
    res = finalize(PricingResult(np.array([1.0]), gv), True)
    se = res.greeks.extras["stderr"]
    assert se is inner and type(se.delta) is float and type(se.extras["x"]) is float


def test_finalize_nan_cells_survive():
    gv = GreekVector(gamma=np.array([np.nan, 0.1]))
    res = finalize(PricingResult(np.array([np.nan, 1.0]), gv), False)
    assert np.isnan(res.price[0]) and np.isnan(res.greeks.gamma[0])
    assert_close(res.greeks.gamma[1], 0.1, rtol=1e-15, label="finite cell")
    res = finalize(PricingResult(np.array(np.nan), GreekVector(gamma=np.array([np.nan]))), True)
    assert np.isnan(res.price) and np.isnan(res.greeks.gamma)
    assert type(res.greeks.gamma) is float
