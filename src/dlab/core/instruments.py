"""Instrument abstractions (Phase-1 minimal; Phase 3 expands Position)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Right = Literal["call", "put"]
Style = Literal["european", "american"]


@dataclass(frozen=True, slots=True)
class Option:
    right: Right
    strike: float | np.ndarray
    expiry: float  # years
    style: Style = "european"
    multiplier: float = 100.0

    def __post_init__(self) -> None:
        if self.right not in ("call", "put"):
            raise ValueError(f"right must be 'call' or 'put', got {self.right!r}")
        if self.style not in ("european", "american"):
            raise ValueError(f"style must be 'european' or 'american', got {self.style!r}")
        if np.any(np.asarray(self.strike) <= 0):
            raise ValueError("strike must be positive")
        if self.expiry < 0:
            raise ValueError("expiry must be non-negative")


@dataclass(frozen=True, slots=True)
class Position:
    """A signed holding of an instrument. ``instrument=None`` means shares of
    the underlying itself (the trivial GreekVector: delta=1, all else 0)."""

    quantity: float
    instrument: Option | None = None
