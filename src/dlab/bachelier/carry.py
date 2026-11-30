"""Carry, true price, directional probabilities and the buyer's advantage (Bachelier 1900; catalog BA.C14).

Purpose
    The paper's carry layer in paper units (spec §3.11): the daily carry b of a forward position, the "true
    price" j days ahead, the probability that a position with a drift gains over a horizon, and the buyer's
    "mathematical advantage" — exact (E+ / (E+ + |E-|)) and the paper's first-order form, kept "as printed".

Equations (drift mu over the horizon in price units, sigma_T the horizon standard deviation, a = sigma_T /
sqrt(2 pi))
    carry_per_day            b = (coupon accrual over n days - contango) / n                  (BA-07, BA-17)
    true_price               quoted + j b  (j days ahead; the spec's m clashes with the prime foot, BA-24)
    directional_probability  P(gain) = Phi(mu / sigma_T)                                       (BA-07, BA-19)
    buyer_advantage exact    E+ / (2 E+ - mu),  E+ = mu Phi(mu/sigma_T) + sigma_T phi(mu/sigma_T)  (BA-09; since
                             E+ - |E-| = mu, E+ / (E+ + |E-|) = E+ / (2 E+ - mu))
    buyer_advantage as_printed (a + mu) / (2a + mu): the paper's first-order approximation (|E-| ~ a); it agrees
                             with the exact value to first order only (both 1/2 + mu/(4a) + O(mu^2)) — tag
                             "as printed" (BA-09).
    Paper constants: B_1900 = 0.264 c/day (forward carry), COUPON_1900 = 300 c per year (3% Rente; 25 c per
    calendar month, BA-17); the cash drift over n calendar days is COUPON_1900 n / DAYS_PER_YEAR (``cash_drift``;
    24.66 at 30 days), the forward drift n b (7.92 at 30 days, BA-19: not the printed 7.91).
    Targets (BL-G12, BL-G13): forward 1 month 0.54593; cash 30 d drift 25 0.64214, drift 300 x 30/365 0.64028;
    cash 1 y drift 300 0.89488 (a = 5 sqrt 365); advantage exact / printed 0.5718 / 0.5632 (forward 1 m), 0.7142 /
    0.6567 (cash 30 d), 0.9628 / 0.8055 (cash 1 y).

Units
    Paper units: prices and drifts in centimes, b in centimes per calendar day, n and j in calendar days
    (contract BA10: paper units only here, in ``estimation`` and in ``replication``). Probabilities and
    advantages dimensionless.

Measure
    "P" for every quantity carrying a drift (directional probabilities, the advantage; contract BA3). Plain
    floats / R1 arrays; the label is this docstring's.

Input policy
    ``directional_probability``, ``buyer_advantage``, ``true_price`` and ``cash_drift`` follow R1 over their
    numeric inputs (NaN propagates; +/-inf, bools, None, strings raise naming the argument); sigma_T must be
    > 0. ``carry_per_day`` takes scalars (n > 0). ``form`` must be "exact" or "as_printed".

Sources: SPEC_bachelier_1900 §3.11, §9.6; catalog BA.C14; Phase 8 interface contract §0.3 BA3, BA10, §0.5,
    §3.1, §3.2 BL-G12, BL-G13; ERRATA BA-07, BA-09, BA-17, BA-19, BA-24. Tags [R-exact] (exact advantage,
    directional probability), [R-approx] (the "as printed" advantage).

Limitations
    * The drift is a given number (no estimation of the carry from quotes; no contango term structure).
    * The paper's advantage formula is reproduced as a first-order approximation only, never as an identity.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from .._util.arrays import all_scalar, to_output
from ..core.daycount import DAYS_PER_YEAR
from .primes import _arr, _nonneg, _num, _positive_cells

__all__ = [
    "carry_per_day", "true_price", "directional_probability", "buyer_advantage", "cash_drift",
    "B_1900", "COUPON_1900", "ADVANTAGE_FORMS",
]

#: forward carry b of the 3% Rente, centimes per calendar day (paper; named constant, contract BA10)
B_1900 = 0.264
#: Rente coupon, centimes per year (25 c per calendar month; BA-07, BA-17)
COUPON_1900 = 300.0
#: the two forms of ``buyer_advantage``
ADVANTAGE_FORMS = ("exact", "as_printed")
#: measure label of every drift-carrying probability (contract BA3)
MEASURE = "P"
_SQ2PI = math.sqrt(2.0 * math.pi)


def carry_per_day(coupon_accrual, contango, n) -> float:
    """b = (coupon accrual over n days - contango) / n (centimes per calendar day; spec §3.11, BA-07, BA-17).
    Scalars: coupon_accrual and contango finite reals, n > 0 calendar days."""
    acc = _num(coupon_accrual, "coupon_accrual")
    con = _num(contango, "contango")
    nv = _num(n, "n")
    if not nv > 0.0:
        raise ValueError(f"n must be > 0 (calendar days), got {nv!r}")
    return (acc - con) / nv


def true_price(quoted, j, b):
    """True price j days ahead: quoted + j b (spec §3.11; j, not m: BA-24). R1 over (quoted, j, b)."""
    scalar = all_scalar(quoted, j, b)
    qa, ja, ba = _arr(quoted, "quoted"), _arr(j, "j"), _arr(b, "b")
    return to_output(qa + ja * ba, scalar, shape=np.broadcast_shapes(qa.shape, ja.shape, ba.shape))


def cash_drift(n_days, *, coupon_per_year=COUPON_1900):
    """Coupon accrual of a cash position over n calendar days: coupon_per_year n / DAYS_PER_YEAR (BA-17: 24.66 at
    30 days, 300 at a year; not the spec's 25 n / 30). R1 over n_days (>= 0)."""
    cpy = _num(coupon_per_year, "coupon_per_year")
    scalar = all_scalar(n_days)
    na = _arr(n_days, "n_days")
    _nonneg(na, "n_days", "calendar days")
    return to_output(cpy * na / DAYS_PER_YEAR, scalar, shape=na.shape)


def directional_probability(drift, sigma_T):
    """P(gain over the horizon) = Phi(drift / sigma_T) (spec §3.11; BA-07). drift any finite real, sigma_T > 0
    (price units). measure "P". R1 over (drift, sigma_T)."""
    scalar = all_scalar(drift, sigma_T)
    da, sa = _arr(drift, "drift"), _arr(sigma_T, "sigma_T")
    _positive_cells(sa, "sigma_T", "horizon standard deviation in price units")
    return to_output(ndtr(da / sa), scalar, shape=np.broadcast_shapes(da.shape, sa.shape))


def buyer_advantage(mu, sigma_T, *, form="exact"):
    """Buyer's mathematical advantage over the horizon (spec §3.11; ERRATA BA-09).

    ``form="exact"``: E+ / (2 E+ - mu) with E+ = mu Phi(mu/sigma_T) + sigma_T phi(mu/sigma_T) [R-exact];
    ``form="as_printed"``: (a + mu) / (2a + mu), a = sigma_T / sqrt(2 pi) (the paper's first-order form, tag
    "as printed") [R-approx]. mu any finite real (price units), sigma_T > 0. measure "P". R1 over (mu, sigma_T)."""
    if not (isinstance(form, str) and form in ADVANTAGE_FORMS):
        raise ValueError(f"form must be one of {ADVANTAGE_FORMS}, got {form!r}")
    scalar = all_scalar(mu, sigma_T)
    ma, sa = _arr(mu, "mu"), _arr(sigma_T, "sigma_T")
    _positive_cells(sa, "sigma_T", "horizon standard deviation in price units")
    shape = np.broadcast_shapes(ma.shape, sa.shape)
    with np.errstate(all="ignore"):
        if form == "exact":
            z = ma / sa
            e_plus = ma * ndtr(z) + sa * np.exp(-0.5 * z * z) / _SQ2PI
            out = e_plus / (2.0 * e_plus - ma)
        else:
            a = sa / _SQ2PI
            out = (a + ma) / (2.0 * a + ma)
    return to_output(out, scalar, shape=shape)
