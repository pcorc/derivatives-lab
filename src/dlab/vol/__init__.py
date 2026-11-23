"""Volatility tools: vectorized BSM implied volatility with reason codes (plan Phase 1)."""
from .implied import REASON_CODES, implied_vol

__all__ = ["implied_vol", "REASON_CODES"]
