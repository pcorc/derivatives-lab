"""Result objects shared by every pricer: ``GreekVector`` and ``PricingResult`` (Phase 2 schema).

Design contract (DESIGN.md, approved 2026-07-14; Amendment 1 principle 7):

- Greeks are RAW CALCULUS quantities. Display scaling (per-day theta, per-vol-point vega, per-1%
  or per-bp rho, dollar gamma) happens only in ``dlab.greeks.units``, never here.
- ``PricingResult.greeks`` is ``None`` unless the pricer was called with ``greeks=True`` (opt-in).
- ``stderr`` is ``None`` for deterministic pricers, an array/float for Monte Carlo.
- ``diagnostics`` carries model-specific extras (convergence info, boundaries, warnings) without
  polluting the core schema.
- Every result states the measure its numbers live under (``measure``) and which model produced
  them (``model_id``).

Fields and units (raw calculus; ``GREEK_UNITS`` holds the unit text; t = calendar time in ACT/365F
years, tau = T - t, so every time Greek is d/dt = -d/dtau per calendar year):

    field    definition                                    unit
    delta    dV/dS                                         price per 1 unit of spot
    gamma    d2V/dS2                                       price per (unit of spot)^2
    vega     dV/dsigma, sigma named by ``vega_kind``       price per 1.00 of volatility
    theta    dV/dt                                         price per calendar year
    rho      dV/dr, q fixed (b = r - q moves with r)       price per 1.00 of r (continuous)
    epsilon  dV/dq, r fixed                                price per 1.00 of q (continuous)
    vanna    d2V/dS dsigma                                 price per unit spot per 1.00 vol
    volga    d2V/dsigma2                                   price per (1.00 vol)^2
    charm    d(delta)/dt                                   delta per calendar year
    veta     d(vega)/dt                                    vega per calendar year
    speed    d3V/dS3 = d(gamma)/dS                         price per (unit of spot)^3
    zomma    d(gamma)/dsigma                               gamma per 1.00 vol
    color    d(gamma)/dt                                   gamma per calendar year
    ultima   d3V/dsigma3 = d(volga)/dsigma                 price per (1.00 vol)^3

Rho variants (ERRATA GV-02, MS-15): ``GreekVector.rho`` is the q-fixed rho. The b-fixed (futures,
Black-76) rho dV/dr at fixed b = r - q goes to ``extras["rho_b"]``; for generalized BSM it equals
-tau V, and in general rho_b = rho + epsilon.

``vega_kind`` (docs/conventions.md §2) names the volatility that ``vega`` (and every other sigma
derivative) differentiates: ``"sigma"`` (Black-Scholes implied / lognormal sigma), ``"sqrt_v0"``
(Heston spot vol sqrt(v0); ERRATA HP-28), ``"normal_sigma"`` (Bachelier normal vol, price units).
Aggregation must refuse to sum mixed kinds.

Measure vocabulary (docs/conventions.md §4): ``"Q"`` (risk-neutral model price), ``"Q-model:<id>"``,
``"Q-model-free"`` (e.g. model-free implied variance), ``"P"`` (real world),
``"P-forecast:<model>"``, ``"traded"`` (an observed market quote). ``validate_measure`` enforces
it; ``<id>`` / ``<model>`` must be non-empty and contain no whitespace.

Compatibility: the positional order of ``GreekVector`` (delta, gamma, vega, theta, rho, extras) and
of ``PricingResult`` (price, greeks, stderr, diagnostics) is frozen. The new GreekVector fields
(epsilon, the eight higher-order Greeks, vega_kind) are keyword-only; ``PricingResult.measure`` and
``model_id`` follow ``diagnostics`` (positional or keyword). Every Phase 1 construction works
unchanged.

Sources: IMPLEMENTATION_PLAN.md §2.2 (``core.result`` ext.), §3, §4 Phase 2; Phase 2 interface
contract §2 (D-measure); docs/conventions.md §2 (Greeks, rho variants, vega kind), §4 (measures);
DESIGN.md Amendment 1 principle 7; ERRATA GV-02, MS-15, HP-28.

Limitations: validation runs at construction (``__post_init__``); the dataclasses stay mutable, so
a later assignment of an invalid ``vega_kind`` / ``measure`` is not caught. ``PricingResult`` does
not cross-check a legacy ``diagnostics["measure"]`` against ``measure`` (pre-Phase-2 pricers still
set only the diagnostics key); the engines keep the two equal. Return shapes (owner decision R1)
are applied by ``dlab._util.arrays.finalize``, not here.
"""
from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import Any

import numpy as np

__all__ = [
    "ArrayLike", "GreekVector", "PricingResult", "validate_measure",
    "FIRST_ORDER", "HIGHER_ORDER", "GREEK_FIELDS", "GREEK_UNITS", "VEGA_KINDS",
    "MEASURE_LABELS", "MEASURE_PREFIXES",
]

ArrayLike = float | np.ndarray

#: first-order Greeks as grouped by the plan (gamma included): delta gamma vega theta rho epsilon
FIRST_ORDER: tuple[str, ...] = ("delta", "gamma", "vega", "theta", "rho", "epsilon")
#: higher-order Greeks (second: vanna volga charm veta; third: speed zomma color ultima)
HIGHER_ORDER: tuple[str, ...] = (
    "vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima",
)
#: every numeric Greek field of GreekVector, in a fixed order
GREEK_FIELDS: tuple[str, ...] = FIRST_ORDER + HIGHER_ORDER

#: what ``GreekVector.vega`` differentiates (docs/conventions.md §2)
VEGA_KINDS: tuple[str, ...] = ("sigma", "sqrt_v0", "normal_sigma")

#: exact measure labels; MEASURE_PREFIXES take a non-empty, whitespace-free suffix
MEASURE_LABELS: tuple[str, ...] = ("Q", "Q-model-free", "P", "traded")
MEASURE_PREFIXES: tuple[str, ...] = ("Q-model:", "P-forecast:")

_VOL = "1.00 of volatility (decimal; the volatility named by vega_kind)"
#: raw-calculus unit text per Greek field (display units live in dlab.greeks.units only)
GREEK_UNITS: dict[str, str] = {
    "delta": "dV/dS: price units per 1 unit of spot",
    "gamma": "d2V/dS2: price units per (1 unit of spot)^2",
    "vega": f"dV/dsigma: price units per {_VOL}",
    "theta": "dV/dt: price units per calendar year (ACT/365F; = -dV/dtau)",
    "rho": "dV/dr with q fixed (b = r - q moves with r): price units per 1.00 of r (continuous)",
    "epsilon": "dV/dq with r fixed: price units per 1.00 of q (continuous)",
    "vanna": f"d2V/dS dsigma: price units per 1 unit of spot per {_VOL}",
    "volga": f"d2V/dsigma2: price units per ({_VOL})^2",
    "charm": "d(delta)/dt: delta per calendar year (= -d(delta)/dtau)",
    "veta": "d(vega)/dt: vega per calendar year (= -d(vega)/dtau)",
    "speed": "d3V/dS3 = d(gamma)/dS: price units per (1 unit of spot)^3",
    "zomma": f"d(gamma)/dsigma: gamma per {_VOL}",
    "color": "d(gamma)/dt: gamma per calendar year (= -d(gamma)/dtau)",
    "ultima": f"d3V/dsigma3 = d(volga)/dsigma: price units per ({_VOL})^3",
}


def validate_measure(label: Any) -> str:
    """Return ``label`` if it belongs to the measure vocabulary, else raise ValueError.

    Accepted: one of ``MEASURE_LABELS`` exactly, or ``"Q-model:<id>"`` / ``"P-forecast:<model>"``
    with a non-empty suffix that contains no whitespace (``"Q-model:"`` and ``"Q-model: heston"``
    are rejected). Case-sensitive; no surrounding whitespace.
    """
    if isinstance(label, str):
        if label in MEASURE_LABELS:
            return label
        for prefix in MEASURE_PREFIXES:
            if label.startswith(prefix):
                suffix = label[len(prefix):]
                if suffix and not any(c.isspace() for c in suffix):
                    return label
                break
    raise ValueError(
        f"measure must be one of {MEASURE_LABELS} or 'Q-model:<id>' / 'P-forecast:<model>' with "
        f"a non-empty id without whitespace (docs/conventions.md §4), got {label!r}"
    )


@dataclass(slots=True)
class GreekVector:
    """Raw calculus Greeks of one result (scalars or arrays of the result's shape).

    Positional order (frozen): delta, gamma, vega, theta, rho, extras. Every other field is
    keyword-only. Fields a pricer does not compute stay ``None``. ``extras`` holds model-specific
    sensitivities, e.g. ``"rho_b"`` (b-fixed rho, ERRATA GV-02 / MS-15) or Heston's vol-surface
    coordinates. Units: see the module docstring and ``GREEK_UNITS``.
    """

    delta: ArrayLike | None = None
    gamma: ArrayLike | None = None
    vega: ArrayLike | None = None
    theta: ArrayLike | None = None
    rho: ArrayLike | None = None
    extras: dict[str, Any] = field(default_factory=dict)
    _: KW_ONLY
    epsilon: ArrayLike | None = None
    vanna: ArrayLike | None = None
    volga: ArrayLike | None = None
    charm: ArrayLike | None = None
    veta: ArrayLike | None = None
    speed: ArrayLike | None = None
    zomma: ArrayLike | None = None
    color: ArrayLike | None = None
    ultima: ArrayLike | None = None
    vega_kind: str = "sigma"

    def __post_init__(self) -> None:
        if not (isinstance(self.vega_kind, str) and self.vega_kind in VEGA_KINDS):
            raise ValueError(f"vega_kind must be one of {VEGA_KINDS}, got {self.vega_kind!r}")


@dataclass(slots=True)
class PricingResult:
    """Price (+ optional Greeks, Monte Carlo standard error, diagnostics) of one pricer call.

    ``measure`` (default ``"Q"``) is validated against the vocabulary (``validate_measure``);
    ``model_id`` is ``None`` or a non-empty string naming the producing model (e.g.
    ``"black_scholes"``, ``"binomial:crr"``, ``"finite_difference:crank_nicolson"``,
    ``"heston_mc"``).
    """

    price: ArrayLike
    greeks: GreekVector | None = None
    stderr: ArrayLike | None = None
    diagnostics: dict[str, Any] = field(default_factory=dict)
    measure: str = "Q"
    model_id: str | None = None

    def __post_init__(self) -> None:
        self.measure = validate_measure(self.measure)
        mid = self.model_id
        if mid is not None and not (isinstance(mid, str) and mid.strip()):
            raise ValueError(f"model_id must be None or a non-empty string, got {mid!r}")
