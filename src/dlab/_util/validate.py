"""Shared input validation and finite-difference step helpers (plan Phases 1-2).

Input policy for lognormal pricers (docs/conventions.md §5):
- ``ValueError`` for S < 0, K <= 0, sigma < 0, T < 0 (and unknown ``right`` / ``style``);
- S = 0, T = 0 and sigma = 0 are valid and return the model's limits;
- NaN inputs are not rejected: they propagate to NaN outputs (missing data stays visibly missing);
- D-inf (Phase 2): +/-inf in any numeric input (S, K, T, sigma, r, q, model parameters) raises
  ``ValueError`` naming the argument. inf is never a missing-data marker, and letting it through
  produced plausible-looking limits or NaN far from the cause. ``check_lognormal_inputs`` takes
  keyword-only ``r=`` / ``q=`` (inf check only: negative rates and yields are valid) and
  ``check_finite_or_nan(name=value, ...)`` covers model parameters.

Non-numeric input (strings, arbitrary objects) passed to these checks raises ValueError naming the
argument instead of a raw numpy conversion error.

Bump helper: a central difference whose lower leg is clipped (e.g. sigma - h floored at a tiny
positive value) must divide by the step actually taken, ``up - dn``, not by ``2h``
(IMPLEMENTATION_PLAN §1.2, "clipped bumps divided by 2h").

Sources: docs/conventions.md §5 (input policy); IMPLEMENTATION_PLAN.md §1.2, §4 Phases 1-2; Phase 2
interface contract §1 (D-inf) and §3; ERRATA MS-27 (one-sided T step at expiry, used by callers of
``central_bump``).

Limitations: the checks only see the arguments they are given; a pricer must pass r / q and call
``check_finite_or_nan`` for its model parameters to be covered (wired per engine in Phase 2).
``central_bump`` itself still maps a non-finite point to NaN (its Phase 1 contract) - with D-inf an
infinite input is rejected before any bump is taken.
"""
from __future__ import annotations

from typing import Any

import numpy as np

_RIGHTS = ("call", "put")
_STYLES = ("european", "american")

#: argument -> the wording used in every lognormal input-policy message
_LABELS = {"S": "spot S", "K": "strike K", "T": "time to expiry T", "sigma": "volatility sigma",
           "r": "rate r", "q": "dividend yield q"}


def check_right(right: str) -> str:
    if right not in _RIGHTS:
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return right


def check_style(style: str) -> str:
    if style not in _STYLES:
        raise ValueError(f"style must be 'european' or 'american', got {style!r}")
    return style


def _as_float(label: str, x: Any) -> np.ndarray:
    try:
        return np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        text = repr(x)
        raise ValueError(f"{label} must be numeric (a float or an array of floats), got "
                         f"{text if len(text) <= 80 else text[:77] + '...'}") from None


def _check_not_inf(label: str, x: Any) -> np.ndarray:
    """D-inf: raise ValueError naming ``label`` if ``x`` holds +/-inf; return ``x`` as floats."""
    a = _as_float(label, x)
    inf = np.isinf(a)
    if inf.any():
        if a.ndim == 0:
            got = repr(float(a))
        else:
            i = int(np.flatnonzero(inf.ravel())[0])
            got = (f"an array where {int(inf.sum())} of {a.size} entries are infinite "
                   f"(first at flat index {i}: {float(a.ravel()[i])!r})")
        raise ValueError(f"{label} must be finite or NaN (+/-inf is not a valid input; NaN marks "
                         f"a missing value and propagates), got {got}")
    return a


def _violates(a: np.ndarray, bad) -> bool:
    with np.errstate(invalid="ignore"):
        return bool(np.any(bad(a)))  # NaN compares False, so NaN never "violates"


def check_lognormal_inputs(S=None, K=None, T=None, sigma=None, *, r=None, q=None) -> None:
    """Raise ValueError if any supplied input is outside the lognormal domain.

    Domain: S >= 0, K > 0, T >= 0, sigma >= 0; every supplied argument (incl. the keyword-only
    ``r`` and ``q``, which have no sign restriction) must be finite or NaN (D-inf). Arguments left
    as ``None`` are not checked. Accepts scalars or arrays; NaN always passes. Messages name the
    argument ("spot S", "strike K", "time to expiry T", "volatility sigma", "rate r",
    "dividend yield q").
    """
    if S is not None and _violates(_check_not_inf(_LABELS["S"], S), lambda a: a < 0.0):
        raise ValueError("spot S must be >= 0 (S = 0 returns the limit prices)")
    if K is not None and _violates(_check_not_inf(_LABELS["K"], K), lambda a: a <= 0.0):
        raise ValueError("strike K must be > 0 for lognormal models")
    if T is not None and _violates(_check_not_inf(_LABELS["T"], T), lambda a: a < 0.0):
        raise ValueError("time to expiry T must be >= 0 (T = 0 returns the payoff)")
    if sigma is not None and _violates(_check_not_inf(_LABELS["sigma"], sigma),
                                       lambda a: a < 0.0):
        raise ValueError("volatility sigma must be >= 0 (sigma = 0 returns the deterministic limit: "
                         "forward-moneyness for European, optimal-exercise value for American)")
    if r is not None:
        _check_not_inf(_LABELS["r"], r)
    if q is not None:
        _check_not_inf(_LABELS["q"], q)


def check_finite_or_nan(**values: Any) -> None:
    """D-inf for model parameters: ``check_finite_or_nan(lam=lam, kappa=kappa, ...)``.

    Raises ValueError ``"<name> must be finite or NaN ..."`` for the first argument holding
    +/-inf (scalar or any array entry), or ``"<name> must be numeric ..."`` for non-numeric input.
    NaN and ``None`` (not supplied) pass. Domain rules beyond finiteness (e.g. lam >= 0) stay with
    the model.
    """
    for name, x in values.items():
        if x is not None:
            _check_not_inf(name, x)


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
