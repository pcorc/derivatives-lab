"""Normal <-> lognormal volatility bridge at the money forward (catalog BA.C16; ERRATA BA-10) [R-exact].

Purpose
    Translate a Black-76 (lognormal) volatility into the Bachelier normal volatility that gives the same
    at-the-money-forward price, and back; plus the first-order rule sigma_n ~ F sigma_ln. The forward F (never
    the spot S) is the scale (BA-10): with carry the S rule converges to e^{-(r - q)T}, not to 1.

Equations (ATM forward K = F; both models on the same discounting, which cancels)
    Black-76 ATM   F (2 Phi(sigma_ln sqrt(T)/2) - 1) = F erf(sigma_ln sqrt(T) / (2 sqrt 2))
    Bachelier ATM  sigma_n sqrt(T) / sqrt(2 pi)
    exact_atm      sigma_n = F sqrt(2 pi / T) (2 Phi(sigma_ln sqrt(T)/2) - 1) = F sigma_ln (1 - sigma_ln^2 T/24 + ...)
                   inverse sigma_ln = (2 sqrt 2 / sqrt T) erfinv(sigma_n sqrt(T) / (F sqrt(2 pi))) (closed form;
                   defined for sigma_n sqrt(T) < F sqrt(2 pi), i.e. a Bachelier ATM value below the forward)
    first_order    sigma_n = F sigma_ln; inverse sigma_ln = sigma_n / F
    At sigma = 0.2, T = 1: exact / first-order 0.9983358 (series 0.9983333); the F-rule ATM price ratio
    Bachelier(F sigma) / Black-76 = 1.00167, and |ratio - 1| ~ sigma^2 T/24 -> 0 as sigma sqrt(T) -> 0 (BA.C16).

Units
    sigma_ln decimal per sqrt(year); sigma_n price units per sqrt(year); F price units (> 0: a lognormal forward);
    T years (> 0).

Measure
    "Q-model:bachelier" (an equal-price translation between two Q models; contract §0.5 table). Plain floats /
    R1 arrays; the label is this docstring's.

Input policy
    R1 over (sigma, F, T); NaN propagates per cell; +/-inf, bools, None, strings raise naming the argument;
    F <= 0, T <= 0 or a negative volatility raise; ``lognormal_from_normal`` raises naming sigma_n when
    sigma_n sqrt(T) >= F sqrt(2 pi) (no lognormal price reaches that value). ``method`` is "exact_atm" or
    "first_order".

Sources: SPEC_bachelier_1900 §3.10, §9.4; catalog BA.C16; Phase 8 interface contract §0.5, §3.1, §3.2 BL-G14;
    ERRATA BA-10. Tag [R-exact] (exact ATM), [H] first-order rule.

Limitations
    * At the money forward only. Away from the money use ``dlab.vol.implied.implied_normal_vol`` on the Black-76
      price (the strike-by-strike translation; ``dlab.viz.bachelier`` draws its error surface).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import erf, erfinv

from .._util.arrays import all_scalar, to_output
from .primes import _arr, _nonneg, _positive_cells

__all__ = ["normal_from_lognormal", "lognormal_from_normal", "BRIDGE_METHODS"]

#: the two translation methods
BRIDGE_METHODS = ("exact_atm", "first_order")
#: measure label of the translated volatility (contract §0.5)
MEASURE = "Q-model:bachelier"
_SQ2PI = math.sqrt(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)


def _common(vol, F, T, vol_name: str, method):
    if not (isinstance(method, str) and method in BRIDGE_METHODS):
        raise ValueError(f"method must be one of {BRIDGE_METHODS}, got {method!r}")
    scalar = all_scalar(vol, F, T)
    va, Fa, Ta = _arr(vol, vol_name), _arr(F, "F"), _arr(T, "T")
    _nonneg(va, vol_name, "a volatility")
    _positive_cells(Fa, "F", "a lognormal forward price")
    _positive_cells(Ta, "T", "years")
    return scalar, va, Fa, Ta, np.broadcast_shapes(va.shape, Fa.shape, Ta.shape)


def normal_from_lognormal(sigma_ln, F, T, *, method="exact_atm"):
    """sigma_n with the Black-76 ATM-forward price at sigma_ln (BA-10): "exact_atm" F sqrt(2 pi/T)
    (2 Phi(sigma_ln sqrt(T)/2) - 1); "first_order" F sigma_ln (F, never S). R1."""
    scalar, sa, Fa, Ta, shape = _common(sigma_ln, F, T, "sigma_ln", method)
    if method == "first_order":
        out = Fa * sa
    else:
        sqT = np.sqrt(Ta)
        out = Fa * _SQ2PI / sqT * erf(sa * sqT / (2.0 * _SQRT2))
    return to_output(out, scalar, shape=shape)


def lognormal_from_normal(sigma_n, F, T, *, method="exact_atm"):
    """Inverse of ``normal_from_lognormal``: "exact_atm" (2 sqrt 2/sqrt T) erfinv(sigma_n sqrt(T)/(F sqrt(2 pi)))
    (raises naming sigma_n when the argument reaches 1); "first_order" sigma_n / F. R1."""
    scalar, sa, Fa, Ta, shape = _common(sigma_n, F, T, "sigma_n", method)
    if method == "first_order":
        return to_output(sa / Fa, scalar, shape=shape)
    sqT = np.sqrt(Ta)
    arg = sa * sqT / (Fa * _SQ2PI)
    with np.errstate(invalid="ignore"):
        if np.any(arg >= 1.0):
            raise ValueError("sigma_n sqrt(T) must be < F sqrt(2 pi): the Bachelier ATM value would reach the "
                             "forward, beyond every lognormal (Black-76) price")
    return to_output(2.0 * _SQRT2 / sqT * erfinv(arg), scalar, shape=shape)
