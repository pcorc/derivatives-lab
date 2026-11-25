"""Regression: dlab.greeks.bsm sigma = 0 side test warned for tiny S/K (Phase 5 contract §1.6, §9.2).

Defect (pre-Phase 5, reproduced on the unmodified code first): for sigma = 0 cells with S > 0 and
S/K below about 1.1e-16, ``bsm._forward_side`` evaluated ``np.log1p((S - K)/K)`` = log1p(-1) on the
branch that ``np.where`` does not select, inside an ``np.errstate`` without ``divide="ignore"``:
a spurious "divide by zero encountered in log1p" RuntimeWarning (the value was already correct).
The fix only silences that unselected branch; prices and Greeks are unchanged.

Golden values are the sigma -> 0+ forward-moneyness limits written out here with ``math``
(max(w (S e^{-qT} - K e^{-rT}), 0) away from the kink), never the code under test. The two
contract cases (§9.3 last row): ``black_scholes.price(1e-12, 1e6, 1, .03, 0.0, 0, "put")`` =
970445.5335485082 and ``black_scholes.price(1e-300, 80, 1, .03, 0.0, 0, "put")`` = 77.63564268388065.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.models import black_scholes as bs
from dlab.tests._helpers import assert_close

# (S, K, T, r, q): sigma = 0 with S/K far below 1.1e-16 (the log1p(-1) branch) on the ITM-put side
TINY_RATIO = [
    (1e-12, 1e6, 1.0, 0.03, 0.0),      # S/K = 1e-18 (contract case 1)
    (1e-300, 80.0, 1.0, 0.03, 0.0),    # S/K ~ 1.25e-302 (contract case 2)
    (5e-17, 1.0, 0.5, -0.01, 0.02),    # just below the rounding threshold, negative r, q > 0
    (1e-320, 100.0, 2.0, 0.05, 0.01),  # subnormal spot
]


def _flat_limit(S, K, T, r, q, right):
    """sigma -> 0+ European value away from the forward kink: max(w (S e^{-qT} - K e^{-rT}), 0)."""
    w = 1.0 if right == "call" else -1.0
    return max(w * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)


@pytest.mark.parametrize("pricer", [bs.price, bsm.price], ids=["black_scholes", "bsm"])
def test_contract_cases_value_and_no_warning(pricer):
    """The two §9.3 cases: exact flat-limit value (rtol 1e-15) and no RuntimeWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p1 = pricer(1e-12, 1e6, 1, .03, 0.0, 0, "put").price
        p2 = pricer(1e-300, 80, 1, .03, 0.0, 0, "put").price
    assert isinstance(p1, float) and isinstance(p2, float)
    assert_close(p1, 970445.5335485082, rtol=1e-15, label="contract case 1 (literal)")
    assert_close(p2, 77.63564268388065, rtol=1e-15, label="contract case 2 (literal)")
    assert_close(p1, _flat_limit(1e-12, 1e6, 1.0, 0.03, 0.0, "put"), rtol=1e-15, label="case 1")
    assert_close(p2, _flat_limit(1e-300, 80.0, 1.0, 0.03, 0.0, "put"), rtol=1e-15, label="case 2")


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("S, K, T, r, q", TINY_RATIO)
def test_tiny_ratio_sigma0_price_and_greeks_are_quiet(S, K, T, r, q, right):
    """Every order of Greeks on the tiny-ratio sigma = 0 cells: no warning, flat-limit value and
    the flat-limit delta (-e^{-qT} for the ITM put, 0 for the OTM call)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = bsm.price(S, K, T, r, 0.0, q, right, greeks=True, order=3)
    assert_close(res.price, _flat_limit(S, K, T, r, q, right), rtol=1e-15, atol=1e-300,
                 label=f"price {right}")
    delta = 0.0 if right == "call" else -math.exp(-q * T)
    assert_close(res.greeks.delta, delta, rtol=1e-15, atol=1e-300, label=f"delta {right}")
    for name in bsm.ORDER_FIELDS[3]:                   # off the kink every flat limit is finite
        val = getattr(res.greeks, name)
        assert val is not None and np.isfinite(val), name


def test_array_mode_mixed_cells_no_warning():
    """Array call mixing tiny-ratio, ordinary and S = 0 sigma = 0 cells with a positive-sigma cell."""
    S = np.array([1e-300, 1e-17, 1e-12, 50.0, 150.0, 0.0, 100.0])
    K = np.array([80.0, 1.0, 1e6, 100.0, 100.0, 100.0, 100.0])
    sigma = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2])
    T, r, q = 1.0, 0.03, 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        put = bs.price(S, K, T, r, sigma, q, "put").price
        call = bs.price(S, K, T, r, sigma, q, "call").price
    assert put.shape == (7,) and call.shape == (7,)
    for i in range(6):                                   # the sigma = 0 cells
        assert_close(put[i], _flat_limit(S[i], K[i], T, r, q, "put"), rtol=1e-15, atol=1e-300,
                     label=f"put cell {i}")
        assert_close(call[i], _flat_limit(S[i], K[i], T, r, q, "call"), rtol=1e-15, atol=1e-300,
                     label=f"call cell {i}")
    # sigma > 0 cell: parity C - P = S e^{-qT} - K e^{-rT} (closed-form check of the untouched path)
    assert_close(call[6] - put[6], 100.0 * math.exp(-q * T) - 100.0 * math.exp(-r * T),
                 atol=1e-12, label="parity sigma > 0")


def test_black76_tiny_forward_no_warning():
    """Black-76 routes F through the same side test (S = F, q = r): e^{-rT}(K - F) for the put."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = bsm.black76(1e-300, 80.0, 1.0, 0.03, 0.0, "put").price
        c = bsm.black76(1e-300, 80.0, 1.0, 0.03, 0.0, "call").price
    assert_close(p, math.exp(-0.03) * (80.0 - 1e-300), rtol=1e-15, label="black76 put")
    assert_close(c, 0.0, atol=1e-300, label="black76 call")
