"""Bachelier's take-profit strategy ("effective expectation", spec §3.9; catalog BA.C11) [R-exact].

Purpose
    Value the strategy "open a long at 0, resell at the first touch of +c, otherwise liquidate at T" under the
    driftless arithmetic Brownian motion, decomposed into its resale and no-resale parts, with Bachelier's printed
    erf form kept beside the closed form ("as printed") and the probabilities labelled correctly (BA-15).

Equations (u = c/sigma_T, a = sigma_T/sqrt(2 pi) = k sqrt(t), p_abs the absorbed density of
``dlab.bachelier.first_passage``)
    E+ = c P_touch + int_0^c x p_abs(x) dx = 2c (1 - Phi(2u)) + sigma_T (phi(0) - phi(2u))       (BA-03, BA-21)
       computed as 2c Phi(-2u) - sigma_T phi(0) expm1(-2u^2) (no cancellation);
       E+(a) = 0.6975601 a, E+(2a) = 0.9411574 a; E+ -> a as c -> infinity, E+ -> 0 as c -> 0.
    printed: c + a (1 - e^{-c^2/(pi a^2)}) - c erf(c/(sqrt(pi) a)) (the paper's form, tag "as printed"; equal to
       the closed form because c^2/(pi a^2) = 2u^2 and erf(c/(sqrt(pi) a)) = 2 Phi(2u) - 1).
    resale part c P_touch, P_touch = 2 Phi(-u); no-resale profit part int_0^c x p_abs dx = E+ - c P_touch;
    loss part int_{-inf}^0 x p_abs dx = -E+ (optional stopping: c P_touch + int_{-inf}^c x p_abs dx = 0).
    p_joint_no_touch_profit = P(no touch, X_T > 0) = int_0^c p_abs dx = 2 Phi(u) - Phi(2u) - 1/2 — a JOINT
       probability (BA-15: the spec's "P(profit | no touch)" label is wrong);
    p_no_touch = 2 Phi(u) - 1; p_conditional = P(X_T > 0 | no touch) = joint / (2 Phi(u) - 1);
    P(no touch, X_T <= 0) = Phi(2u) - 1/2; conditional_loss = E[X_T | no touch, X_T <= 0] = -E+ / (Phi(2u) - 1/2).

Units
    c, E+, resale and loss parts, a, sigma_T: price units (the paper: centimes); probabilities dimensionless;
    ``e_plus_over_a`` dimensionless. sigma_n per sqrt(year), T years.

Measure
    "Q-model:bachelier" (driftless ABM, contract BA3). ``tags`` names the provenance of each field
    ("closed form", "as printed", "joint probability (BA-15)").

Input policy
    Scalars (contract terms; NaN refused): c > 0 (raises naming c otherwise; a take-profit level above the entry),
    sigma_n > 0, T > 0 (raise naming them). Result object (outside R1); Python floats.

Sources: SPEC_bachelier_1900 §3.9, §6.6, §9.5; catalog BA.C11; Phase 8 interface contract §3.1, §3.2 BL-G9,
    BL-G10; ERRATA BA-03, BA-15, BA-21. Tag [R-exact] (closed form), "as printed" for the paper's form.

Limitations
    * Driftless, continuous monitoring, no costs; the MC check with a bridge-corrected barrier lives in the tests
      (BA-03 reports 0.7020 +/- 0.0032 a at 20k x 2000 with a grid barrier: not a golden).
    * ``e_plus_printed`` is evaluated literally (1 - exp, c - c erf), so for c >> a it loses the relative accuracy
      the closed form keeps; it is a provenance check, never the value used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

from scipy.special import erf, ndtr

from .primes import MEASURE, _num, _seal, _sigma_T

__all__ = ["TakeProfitResult", "take_profit"]

_SQ2PI = math.sqrt(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_PHI0 = 1.0 / _SQ2PI
_P = "price units (the paper: centimes)"
_TP_UNITS = {
    "c": _P + ": take-profit level above the entry", "sigma_T": _P + ": sigma_n sqrt(T)",
    "u": "c / sigma_T (dimensionless)", "a": _P + ": sigma_T / sqrt(2 pi) (= k sqrt(t))",
    "p_touch": "probability of reselling at c by T", "e_plus": _P + ": effective expectation E+ (closed form)",
    "e_plus_printed": _P + ": the paper's erf form (as printed)", "e_plus_over_a": "E+ / a (dimensionless)",
    "resale": _P + ": c P_touch", "no_resale_profit": _P + ": int_0^c x p_abs dx",
    "loss_part": _P + ": int_{-inf}^0 x p_abs dx (= -E+)",
    "p_joint_no_touch_profit": "probability P(no touch, X_T > 0) (joint)", "p_no_touch": "probability 1 - P_touch",
    "p_conditional": "probability P(X_T > 0 | no touch)",
    "p_no_touch_loss": "probability P(no touch, X_T <= 0)",
    "conditional_loss": _P + ": E[X_T | no touch, X_T <= 0]",
}
_TAGS = {
    "e_plus": "closed form 2c(1 - Phi(2u)) + sigma_T(phi(0) - phi(2u)) [R-exact] (BA-03, BA-21)",
    "e_plus_printed": "as printed: c + a(1 - exp(-c^2/(pi a^2))) - c erf(c/(sqrt(pi) a)) (Bachelier's form)",
    "p_joint_no_touch_profit": "joint probability P(no touch, X_T > 0) = int_0^c p_abs dx (BA-15: not "
                               "conditional)",
    "p_conditional": "conditional probability joint / (1 - P_touch) (BA-15)",
    "loss_part": "closed form; = -E+ by optional stopping",
    "conditional_loss": "closed form -E+ / (Phi(2u) - 1/2)",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class TakeProfitResult:
    """Take-profit valuation at one (c, sigma_n, T) (spec §3.9; ERRATA BA-03, BA-15, BA-21); fields as in the
    module docstring. measure "Q-model:bachelier"; ``tags`` field -> provenance; Python floats; read-only."""

    c: float
    sigma_T: float
    u: float
    a: float
    p_touch: float
    e_plus: float
    e_plus_printed: float
    e_plus_over_a: float
    resale: float
    no_resale_profit: float
    loss_part: float
    p_joint_no_touch_profit: float
    p_no_touch: float
    p_conditional: float
    p_no_touch_loss: float
    conditional_loss: float
    measure: str = MEASURE
    tags: Mapping[str, str] = field(default_factory=lambda: MappingProxyType(_TAGS))
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType(_TP_UNITS))

    def __post_init__(self) -> None:
        _seal(self, ("c", "sigma_T", "u", "a", "p_touch", "e_plus", "e_plus_printed", "e_plus_over_a", "resale",
                     "no_resale_profit", "loss_part", "p_joint_no_touch_profit", "p_no_touch", "p_conditional",
                     "p_no_touch_loss", "conditional_loss"), map_names=("units", "tags"))


def take_profit(c, sigma_n, T) -> TakeProfitResult:
    """Effective expectation of "buy at 0, resell at the first touch of +c, else liquidate at T" (spec §3.9).

    c > 0 (price units; raises naming c otherwise), sigma_n > 0, T > 0 (scalars). Deterministic closed forms
    (module docstring); result object."""
    cv = _num(c, "c")
    if not cv > 0.0:
        raise ValueError(f"c must be > 0 (the take-profit level above the entry, price units), got {cv!r}")
    sT = _sigma_T(sigma_n, T)
    u = cv / sT
    a = sT * _PHI0
    p_touch = float(2.0 * ndtr(-u))
    e_plus = 2.0 * cv * float(ndtr(-2.0 * u)) - sT * _PHI0 * math.expm1(-2.0 * u * u)
    printed = (cv + a * (1.0 - math.exp(-cv * cv / (math.pi * a * a)))
               - cv * float(erf(cv / (math.sqrt(math.pi) * a))))
    resale = cv * p_touch
    e_u = float(erf(u / _SQRT2))                       # 2 Phi(u) - 1
    joint = e_u - 0.5 * float(erf(_SQRT2 * u))         # 2 Phi(u) - Phi(2u) - 1/2
    p_nt_loss = 0.5 * float(erf(_SQRT2 * u))           # Phi(2u) - 1/2
    return TakeProfitResult(c=cv, sigma_T=sT, u=u, a=a, p_touch=p_touch, e_plus=e_plus, e_plus_printed=printed,
                            e_plus_over_a=e_plus / a, resale=resale, no_resale_profit=e_plus - resale,
                            loss_part=-e_plus, p_joint_no_touch_profit=joint, p_no_touch=e_u,
                            p_conditional=joint / e_u, p_no_touch_loss=p_nt_loss,
                            conditional_loss=-e_plus / p_nt_loss)
