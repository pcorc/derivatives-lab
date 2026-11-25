"""Cost and accuracy of the always-reported truncation estimate (review R1-PM-06; contract V6,
§3.2).

Pre-fix every strip (also every legacy ``model_free_implied_variance`` call with the default wing
"none") integrated the two flat-edge wings with scipy quad on scalar ``bsm.black76`` prices: about
260 scalar pricer calls, 17-73 ms per strip against 0.05 ms for the pre-P5 legacy function. The
wings are now integrated on a fixed composite Gauss-Legendre node set in log-strike (one vectorized
``bsm.black76`` call per resolution, two resolutions per wing, scipy quad only as fallback when the
two disagree). The test counts pricer calls (deterministic, unlike wall time) and checks the value
against an in-test scipy quad of the flat-edge wings on the oracle's Black prices
(``_p5_oracle.black``) at the planted edge vols, with epsrel 1e-12, and against
``_p5_oracle.flat_edge_truncation`` (relative-only tolerance since the integration round: epsabs 0,
epsrel 1e-12) at the same 1e-9.
"""
import math

import numpy as np
import pytest
from scipy import integrate

from dlab import measures
from dlab.greeks import bsm
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)


def _skew(k):
    return float(np.clip(0.2 - 0.15 * math.log(k / F_G11), 0.08, 0.8))


def _tight_truncation(K, F, T_, DF, s_lo, s_hi):
    """-(2/(T DF)) [int_0^{K_lo} P_Black/K^2 + int_{K_hi}^inf C_Black/K^2], quad epsrel 1e-12."""
    K = np.asarray(K, float)
    lo_e = K[0] - 0.5 * (K[1] - K[0])
    hi_e = K[-1] + 0.5 * (K[-1] - K[-2])
    opts = dict(limit=800, epsabs=1e-20, epsrel=1e-12)
    w_lo = 0.0
    if lo_e > 0.0:
        w_lo = integrate.quad(lambda k: float(O.black(F, k, T_, DF, s_lo, "put")) / k**2, 0.0, lo_e,
                              **opts)[0]
    w_hi = integrate.quad(lambda k: float(O.black(F, k, T_, DF, s_hi, "call")) / k**2, hi_e,
                          math.inf, **opts)[0]
    return -2.0 / (T_ * DF) * (w_lo + w_hi)


def _prices(K, sigma=SIG):
    s = np.array([sigma(k) for k in K]) if callable(sigma) else sigma
    return (np.asarray(O.black(F_G11, K, T, DF_G11, s, "call"), float),
            np.asarray(O.black(F_G11, K, T, DF_G11, s, "put"), float))


def test_strip_makes_few_pricer_calls(monkeypatch):
    """At most 2 vectorized black76 calls per wing (pre-fix: ~260 scalar calls per strip)."""
    calls = []
    real = bsm.black76

    def counting(*args, **kwargs):
        calls.append(np.size(args[1]) if len(args) > 1 else 1)
        return real(*args, **kwargs)

    monkeypatch.setattr(bsm, "black76", counting)
    K = np.arange(60.0, 141.0, 10.0)
    C, P = _prices(K)
    out = measures.model_free_implied_variance(K, C, S, T, R, Q)
    assert len(calls) <= 4, len(calls)
    quad = out["result"].diagnostics["truncation_quad"]
    assert set(quad["method"].values()) == {"gauss_legendre"}
    calls.clear()
    measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11, wing_extrapolation="flat_edge_vol")
    assert len(calls) <= 4, len(calls)


@pytest.mark.parametrize("K, sigma", [
    (np.arange(85.0, 116.0, 1.0), SIG),             # G17 narrow grid: true -5.017e-3
    (np.arange(60.0, 141.0, 10.0), SIG),
    (np.arange(50.0, 200.0, 5.0), SIG),
    (np.arange(85.0, 116.0, 1.0), _skew),           # different edge vols on each side
    (np.arange(98.0, 106.0, 1.0), SIG),             # edges close to F
])
def test_truncation_estimate_matches_oracle_quad(K, sigma):
    C, P = _prices(K, sigma)
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    s_lo = sigma(K[0]) if callable(sigma) else sigma
    s_hi = sigma(K[-1]) if callable(sigma) else sigma
    expected = _tight_truncation(K, F_G11, T, DF_G11, s_lo, s_hi)
    assert expected < 0.0
    assert_close(res.truncation_estimate, expected, rtol=1e-9, atol=1e-18)
    assert_close(res.truncation_estimate,
                 O.flat_edge_truncation(K, F_G11, T, DF=DF_G11, sigma_lo=s_lo, sigma_hi=s_hi),
                 rtol=1e-9, atol=1e-18, label="oracle estimator")


def test_short_dated_and_long_dated_wings():
    """Extreme sigma sqrt(T): 1 day at 10% vol and 5 years at 80% vol."""
    for T_, s in ((1.0 / 365.0, 0.10), (5.0, 0.80)):
        DF = math.exp(-R * T_)
        F = S * math.exp((R - Q) * T_)
        width = F * s * math.sqrt(T_)
        K = F + width * np.arange(-3.0, 3.01, 0.5)
        K = K[K > 0.0]
        C = np.asarray(O.black(F, K, T_, DF, s, "call"), float)
        P = np.asarray(O.black(F, K, T_, DF, s, "put"), float)
        res = measures.mfiv_from_prices(K, C, P, T=T_, F=F, DF=DF)
        expected = _tight_truncation(K, F, T_, DF, s, s)
        assert_close(res.truncation_estimate, expected, rtol=1e-9, atol=1e-18, label=f"T {T_}")
