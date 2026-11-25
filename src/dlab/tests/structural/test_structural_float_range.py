"""Structural values and warrants at the edges of the float range (review findings R4-03, R4-04; Phase 5
contract decisions C2, C3, §9.1 input policy "no RuntimeWarning on any valid cell").

R4-03: when the debt value D underflows (to 0 or into the subnormal range) in a live cell (V > 0, T > 0,
sigma > 0: sigma sqrt(T) >~ 75, or V subnormal), the exact D is positive and the credit spread is finite;
it must not be reported as the +inf "exact limit at V = 0 / T = 0", nor lose its digits through a subnormal
ratio D / (F e^{-rT}). The same holds for elasticity_D_F = F e^{-rT} N(d2) / D.

R4-04: when F e^{-rT} (or K e^{-rT}) overflows while e^{-rT} is finite, the cell is NaN with ``n_overflow``
(structural) or code "overflow" (warrants), as documented, but no numpy RuntimeWarning may escape.

Independent oracle (scipy only, never dlab): ln N(d) via erfcx (ln N(d) = ln(1/2) + ln erfcx(-d/sqrt 2)
- d^2/2 for d < 0; log1p(-erfc(d/sqrt 2)/2) for d >= 0), ln D = logaddexp(ln(F e^{-rT}) + ln N(d2),
ln V + ln N(-d1)), spread = (ln(F e^{-rT}) - ln D)/T, elasticity = exp(ln(F e^{-rT}) + ln N(d2) - ln D).

Sources: review findings R4-03, R4-04 (<scratch>/review_p5/R4-bounds-structural/p_minor.py,
p_extreme.py, p_extreme2.py); ERRATA BS-15, BS-25 (spread numerics); Phase 5 interface contract §0.3 C2,
C3, §9.1.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.special import erfc, erfcx

from dlab.structural import (structural_value, warrant_price, warrant_price_doubling,
                             warrant_price_from_equity)
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

_TINY = float(np.finfo(float).tiny)


def _log_ncdf(d: float) -> float:
    if d < 0.0:
        return math.log(0.5) + math.log(float(erfcx(-d / math.sqrt(2.0)))) - 0.5 * d * d
    return math.log1p(-0.5 * float(erfc(d / math.sqrt(2.0))))


def _oracle(V, F, T, r, s):
    """(ln D, spread, elasticity_D_F) in log space for a live cell (V > 0, T > 0, sigma > 0)."""
    sq = s * math.sqrt(T)
    d1 = (math.log(V) - math.log(F) + (r + 0.5 * s * s) * T) / sq
    d2 = d1 - sq
    ln_fd = math.log(F) - r * T
    a, b = ln_fd + _log_ncdf(d2), math.log(V) + _log_ncdf(-d1)
    ln_d = max(a, b) + math.log1p(math.exp(-abs(a - b)))
    return ln_d, (ln_fd - ln_d) / T, math.exp(a - ln_d)


def _quiet(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return structural_value(*args, **kw)


# --------------------------------------------------------------------------- R4-03

#: (V, F, T, r, sigma): D = 0 by underflow (sigma 40, 50 at T 5), D subnormal (sigma 33.8, 34), a control
#: cell just above the normal range (sigma 33.5: D 1.7e-305), V subnormal (D = V N(-d1) subnormal;
#: D / (F e^{-rT}) deep in the subnormal range)
UNDERFLOW = ((100.0, 80.0, 5.0, 0.05, 50.0), (100.0, 80.0, 5.0, 0.05, 40.0), (100.0, 80.0, 5.0, 0.05, 34.0),
             (100.0, 80.0, 5.0, 0.05, 33.8), (100.0, 80.0, 5.0, 0.05, 33.5), (1e-320, 80.0, 5.0, 0.05, 0.25),
             (1e-315, 80.0, 1.0, -0.02, 0.4))


def test_oracle_matches_the_contract_golden():
    """The log-space oracle reproduces the contract's structural golden (V 100, F 80, T 5, r 5%, sigma .25:
    spread 0.015933334629, contract §9.3) and the deep-insolvency spread at V 1e-100 (46.8781071868)."""
    assert_close(_oracle(100.0, 80.0, 5.0, 0.05, 0.25)[1], 0.015933334629, rtol=1e-9, label="golden")
    assert_close(_oracle(1e-100, 80.0, 5.0, 0.05, 0.25)[1], 46.8781071868, rtol=1e-10, label="V 1e-100")


def test_underflowing_debt_has_a_finite_log_space_spread():
    """Regression R4-03: V 100, F 80, T 5, r 5%, sigma 50 gave spread +inf with the warning 'exact limit at
    V = 0'; the true spread is 313.302628610 (ln D = -1562.38112). Every underflow cell now has the oracle
    spread (rtol 1e-12) and elasticity, no infinite-spread count or warning, and D equal to the oracle's
    exp(ln D) (0 or subnormal: the float64 value)."""
    V, F, T, r, s = (np.array(c) for c in zip(*UNDERFLOW))
    res = _quiet(V, F, T, r, s, greeks=True)
    ref = [_oracle(*c) for c in UNDERFLOW]
    lnD = np.array([x[0] for x in ref])
    sub = lnD < math.log(_TINY)                         # the oracle's D is below the normal float range
    assert np.any(np.exp(lnD) == 0.0) and np.any(sub & (np.exp(lnD) > 0.0)) and not np.all(sub)
    assert_close(res.credit_spread, [x[1] for x in ref], rtol=1e-12, label="spread")
    assert_close(res.greeks["elasticity_D_F"], [x[2] for x in ref], rtol=1e-10, atol=1e-300,
                 label="elasticity_D_F")
    assert_close(res.debt, np.exp(lnD), rtol=1e-6, atol=1e-320, label="D (float64 value)")
    assert_close(res.credit_spread[0], 313.302628610, rtol=1e-11, label="reviewer cell")
    d = res.diagnostics
    assert d["n_spread_infinite"] == 0
    assert not any("infinite" in w for w in d["warnings"])
    assert d["n_spread_log_space"] == int(sub.sum())
    assert d["n_spread_log1p"] + d["n_spread_log_ratio"] == len(UNDERFLOW)
    assert d["n_debt_subnormal"] == int(sub.sum())
    assert any("log space" in w for w in d["warnings"])
    # the identity E + D = V still holds at the float range edge
    assert np.all(np.abs(res.equity + res.debt - V) <= 1e-14 * np.maximum(V, F * np.exp(-r * T)))


def test_zero_volatility_subnormal_firm_value_spread():
    """sigma = 0, V 1e-320 < F e^{-rT}: D = V exactly, spread (ln(F e^{-rT}) - ln V)/T. The ratio
    V / (F e^{-rT}) = 1.6e-322 has ~2 significant digits, so the spread is taken as a log difference."""
    res = _quiet(1e-320, 80.0, 5.0, 0.05, 0.0)
    want = (math.log(80.0) - 0.25 - math.log(1e-320)) / 5.0
    assert_close(res.credit_spread, want, rtol=1e-13, label="spread")
    assert res.debt == 1e-320 and res.diagnostics["n_zero_vol_limit"] == 1
    assert res.diagnostics["n_debt_subnormal"] == 0        # D = V exactly: no precision lost


def test_exact_limits_keep_their_infinite_spread():
    """V = 0 and T = 0 with V <= F keep the exact +inf spread and its warning (contract C3)."""
    res = _quiet(np.array([0.0, 60.0, 100.0]), 80.0, np.array([5.0, 0.0, 5.0]), 0.05,
                 np.array([0.25, 0.25, 50.0]))
    assert np.all(np.isinf(res.credit_spread[:2])) and math.isfinite(res.credit_spread[2])
    assert res.diagnostics["n_spread_infinite"] == 2
    assert any("infinite" in w for w in res.diagnostics["warnings"])


# --------------------------------------------------------------------------- R4-04

def test_structural_overflow_cells_raise_no_runtime_warning():
    """Regression R4-04: F e^{-rT} beyond the float range with e^{-rT} finite (F 1e300, T 100, r -100%)
    emitted 'overflow encountered in multiply' from bsm. Now: NaN values and n_overflow, no warning; the
    valid cell beside it equals the oracle."""
    V = np.array([0.0, 100.0, 1e-320, 100.0])
    F = np.array([1e300, 1e300, 1e300, 80.0])
    r = np.array([-1.0, -1.0, -1.0, 0.05])
    res = _quiet(V, F, 100.0, r, 0.3, greeks=True)
    for f in ("equity", "debt", "default_discount", "credit_spread", "riskless_debt"):
        a = getattr(res, f)
        assert np.all(np.isnan(a[:3])) and math.isfinite(a[3]), f
    for k, g in res.greeks.items():
        assert np.all(np.isnan(g[:3])), k
    assert res.diagnostics["n_overflow"] == 3
    ref = O.structural(100.0, 80.0, 100.0, 0.05, 0.3)
    assert_close(res.debt[3], ref["debt"], rtol=1e-12, label="valid cell")
    for sig in (0.0, 1e-13, 0.3, 1e3):                       # every bsm branch
        one = _quiet(0.0, 1e300, 100.0, -1.0, sig)
        assert math.isnan(one.equity) and one.diagnostics["n_overflow"] == 1


@pytest.mark.parametrize("S", [0.0, 1.0, 1e300])
def test_warrant_overflow_cells_raise_no_runtime_warning(S):
    """R4-04 in the warrant functions (same bsm line): K 1e300, T 100, r -100% overflows K e^{-rT}. The
    documented result is unchanged (S = 0 gives 0, code "ok"; otherwise NaN with code "overflow"), and no
    RuntimeWarning escapes."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = (warrant_price(S, 1e300, 100.0, -1.0, 0.3, n_shares=1.0, n_warrants=3.0),
               warrant_price_doubling(S, 1e300, 100.0, -1.0, 0.3),
               warrant_price_from_equity(S, 1e300, 100.0, -1.0, 0.3, n_shares=1.0, n_warrants=3.0))
    for w in out:
        if S == 0.0:
            assert w.price == 0.0 and w.diagnostics["codes"] == "ok"
        else:
            assert math.isnan(w.price) and w.diagnostics["codes"] == "overflow"
            assert w.diagnostics["n_overflow"] == 1
