"""Shared input validation and finite-difference step helpers (plan Phase 1).

Input policy for lognormal pricers (docs/conventions.md §5):
- ``ValueError`` for S < 0, K <= 0, sigma < 0, T < 0 (and unknown ``right`` / ``style``);
- S = 0, T = 0 and sigma = 0 are valid and return the model's limits;
- NaN inputs are not rejected: they propagate to NaN outputs (missing data stays visibly missing).

Bump helper: a central difference whose lower leg is clipped (e.g. sigma - h floored at a tiny
positive value) must divide by the step actually taken, ``up - dn``, not by ``2h``
(IMPLEMENTATION_PLAN §1.2, "clipped bumps divided by 2h").
"""
from __future__ import annotations

import numpy as np

_RIGHTS = ("call", "put")
_STYLES = ("european", "american")


def check_right(right: str) -> str:
    if right not in _RIGHTS:
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return right


def check_style(style: str) -> str:
    if style not in _STYLES:
        raise ValueError(f"style must be 'european' or 'american', got {style!r}")
    return style


def _violates(x, bad) -> bool:
    a = np.asarray(x, dtype=float)
    with np.errstate(invalid="ignore"):
        return bool(np.any(bad(a)))  # NaN compares False, so NaN never "violates"


def check_lognormal_inputs(S=None, K=None, T=None, sigma=None) -> None:
    """Raise ValueError if any supplied input is outside the lognormal domain.

    Arguments left as ``None`` are not checked. Accepts scalars or arrays.
    """
    if S is not None and _violates(S, lambda a: a < 0.0):
        raise ValueError("spot S must be >= 0 (S = 0 returns the limit prices)")
    if K is not None and _violates(K, lambda a: a <= 0.0):
        raise ValueError("strike K must be > 0 for lognormal models")
    if T is not None and _violates(T, lambda a: a < 0.0):
        raise ValueError("time to expiry T must be >= 0 (T = 0 returns the payoff)")
    if sigma is not None and _violates(sigma, lambda a: a < 0.0):
        raise ValueError("volatility sigma must be >= 0 (sigma = 0 returns the deterministic limit: "
                         "forward-moneyness for European, optimal-exercise value for American)")


def central_bump(x: float, h: float, *, lower: float | None = None,
                 upper: float | None = None) -> tuple[float, float, float]:
    """Return ``(x_up, x_dn, width)`` for a central difference of step ``h`` around ``x``.

    Legs are clipped to ``[lower, upper]`` when given; ``width = x_up - x_dn`` is the step
    actually taken and is the denominator to use for a first derivative. Raises if clipping
    collapses the stencil.

    A non-finite ``x`` (NaN or +-inf) returns ``(nan, nan, nan)`` instead of raising, so that a
    NaN input propagates to NaN Greeks (input policy above) rather than an exception.
    """
    x, h = float(x), float(h)
    if not h > 0.0:
        raise ValueError("bump size h must be positive")
    if not np.isfinite(x):
        return float("nan"), float("nan"), float("nan")
    up, dn = x + h, x - h
    if upper is not None:
        up = min(up, float(upper))
    if lower is not None:
        dn = max(dn, float(lower))
    width = up - dn
    if not width > 0.0:
        raise ValueError(f"bump stencil collapsed at x={x!r} (h={h!r}, bounds=[{lower}, {upper}])")
    return up, dn, width
