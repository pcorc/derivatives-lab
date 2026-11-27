"""Regression test for the Phase 6 review cross-area item from R2-DIST-5: ``dlab.greeks.bsm.price`` accepted a
bool where a number is required (``S=True`` priced as S = 1.0), against the carried D-inf rule "bools are refused
where a number is required" (Phase 6 contract §0.2). The refusal now lives in the shared
``dlab._util.arrays.as_real_array`` (the law pricer's refusal, moved there) and ``bsm`` uses it for its six numeric
arguments. The ``greeks=`` flag keeps accepting Python and numpy bools (test_bsm_robustness m6).

Sources: Phase 6 interface contract §0.2 (D-inf); Phase 6 review R2-DIST-5 (cross-area).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab._util.arrays import as_real_array
from dlab.greeks import bsm
from dlab.tests._helpers import assert_close

_ARGS = ("S", "K", "T", "r", "sigma", "q")
_BASE = {"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.03, "sigma": 0.2, "q": 0.01}


@pytest.mark.parametrize("name", _ARGS)
@pytest.mark.parametrize("bad", [True, np.bool_(False), np.array([True, False]), [1.0, True]],
                         ids=("bool", "np.bool_", "bool-array", "list-with-bool"))
def test_bsm_price_refuses_bool_numeric_inputs(name, bad):
    kw = {**_BASE, name: bad}
    with pytest.raises(ValueError, match=rf"^{name} must be"):
        bsm.price(kw["S"], kw["K"], kw["T"], kw["r"], kw["sigma"], kw["q"], "call")


def test_bsm_price_still_accepts_ints_and_bool_greeks_flags():
    # ints are numbers; the Black-Scholes call at S = K = 100, T 1, r 0, sigma 0.2, q 0 is
    # 100 (2 N(0.1) - 1) = 7.965567455405804 (closed form, N from the error function)
    from math import erf, sqrt
    want = 100.0 * erf(0.1 / sqrt(2.0))
    assert_close(bsm.price(100, 100, 1, 0, 0.2, 0, "call").price, want, rtol=1e-12)
    assert_close(bsm.price(100, 100, 1, 0, 0.2, 0, "call", greeks=np.bool_(True)).price, want, rtol=1e-12)


@pytest.mark.parametrize("ok", [1.5, 2, np.float32(0.5), np.array([1.0, 2.0]), [1, 2.5], np.array([3], dtype=np.int64)])
def test_as_real_array_passes_numbers_through(ok):
    assert_close(as_real_array(ok, "x"), np.asarray(ok, dtype=float), rtol=1e-15)


@pytest.mark.parametrize("name", _ARGS)
@pytest.mark.parametrize("bad", [True, np.array([True, False])], ids=("bool", "bool-array"))
def test_bsm_greeks_refuses_bool_numeric_inputs(name, bad):
    kw = {**_BASE, name: bad}
    with pytest.raises(ValueError, match=rf"^{name} must be"):
        bsm.greeks(kw["S"], kw["K"], kw["T"], kw["r"], kw["sigma"], kw["q"], "call")


_B76_ARGS = ("F", "K", "T", "r", "sigma")
_B76_BASE = {"F": 100.0, "K": 100.0, "T": 0.5, "r": 0.03, "sigma": 0.2}


@pytest.mark.parametrize("name", _B76_ARGS)
@pytest.mark.parametrize("bad", [True, np.bool_(False), np.array([True, False])],
                         ids=("bool", "np.bool_", "bool-array"))
def test_black76_refuses_bool_numeric_inputs_including_f_and_r(name, bad):
    kw = {**_B76_BASE, name: bad}
    with pytest.raises(ValueError, match=rf"^{name} must be"):
        bsm.black76(kw["F"], kw["K"], kw["T"], kw["r"], kw["sigma"], "call")
