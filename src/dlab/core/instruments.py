"""Instrument abstractions (Phase-1 minimal; Phase 3 expands Position).

Purpose
    ``Option`` is an immutable vanilla contract description (right, strike, expiry in years,
    exercise style, contract multiplier); ``Position`` is a signed holding of one.

Validation (``Option.__post_init__``; docs/conventions.md §5)
    right in {call, put}; style in {european, american}; strike and expiry are required (None, or a
    None element in a list, raises: it would otherwise become a silent NaN); strike K > 0 and
    expiry T >= 0 elementwise (scalars or arrays; NaN is accepted and propagates to NaN prices);
    multiplier finite and > 0. Every message starts with "invalid Option: <field>".

Sources: IMPLEMENTATION_PLAN §1.2 ("Option/Market validation"); docs/conventions.md §5.

Limitations
    * No calendar: expiry is a year fraction, not a date (date -> tau helpers arrive in P2).
    * An array strike is priced by every model; an array expiry only by the broadcasting models
      (black_scholes, binomial, finite_difference) — ``dlab.price`` rejects it elsewhere.
    * Position carries no measure/model metadata yet (Phase 3).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .._util.validate import check_lognormal_inputs, check_right, check_style
from .market import _check_not_none

Right = Literal["call", "put"]
Style = Literal["european", "american"]


def _option_check(label: str, check, *args, **kwargs) -> None:
    """Run a shared validator; re-raise its ValueError as 'invalid Option: <label><message>'."""
    try:
        check(*args, **kwargs)
    except ValueError as exc:
        raise ValueError(f"invalid Option: {label}{exc}") from None


@dataclass(frozen=True, slots=True)
class Option:
    right: Right
    strike: float | np.ndarray
    expiry: float | np.ndarray  # years
    style: Style = "european"
    multiplier: float = 100.0

    def __post_init__(self) -> None:
        _option_check("", check_right, self.right)    # message starts "right must be ..."
        _option_check("", check_style, self.style)    # message starts "style must be ..."
        _check_not_none("invalid Option: ", strike=self.strike, expiry=self.expiry)
        _option_check("strike: ", check_lognormal_inputs, K=self.strike)
        _option_check("expiry: ", check_lognormal_inputs, T=self.expiry)
        m = np.asarray(self.multiplier, dtype=float)
        if m.ndim != 0 or not (np.isfinite(m) and m > 0.0):
            raise ValueError("invalid Option: multiplier must be a finite positive scalar, "
                             f"got {self.multiplier!r}")


@dataclass(frozen=True, slots=True)
class Position:
    """A signed holding of an instrument. ``instrument=None`` means shares of
    the underlying itself (the trivial GreekVector: delta=1, all else 0)."""

    quantity: float
    instrument: Option | None = None
