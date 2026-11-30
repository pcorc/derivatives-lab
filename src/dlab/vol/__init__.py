"""Volatility tools (plan Phases 1 and 7).

Submodules (imported here in this order):
    implied  — vectorized BSM implied volatility with reason codes (Phase 1).
    surface  — Phase 7: the market implied-volatility surface from an option-chain snapshot (parity
               forward, OTM inversion, total-variance interpolants, arbitrage report, skew-implied β).
    sabr     — Phase 7: the Hagan (2002) SABR lognormal smile, its Greeks, risks, density check and
               backbone fit (forward-based; ``vol.sabr.price`` stays namespaced).

Exports: ``implied_vol`` and ``REASON_CODES`` (Phase 1) plus the Phase 7 surface and SABR names of
contract §12, then ``implied_normal_vol`` and ``NORMAL_REASON_CODES`` (Phase 8 contract §12.1: the
Bachelier normal implied volatility, R1, appended to ``implied``). No exported name shadows a submodule.

Sources: IMPLEMENTATION_PLAN.md §2.2; Phase 7 interface contract §2, §6, §12.
"""
from .implied import REASON_CODES, implied_vol
from .surface import (  # noqa: E402,I001  (Phase 7 §12: after implied)
    ArbitrageReport,
    SurfaceArbitrageError,
    SurfaceSlice,
    VolSurface,
    build_surface,
    skew_spot_vol_beta,
    smile_dynamics_beta,
    snapshot_content_id,
)
from .sabr import SABRParams, alpha_from_atm, hagan_atm_vol, hagan_vol  # noqa: E402,I001
from .implied import NORMAL_REASON_CODES, implied_normal_vol  # noqa: E402,I001  (Phase 8 §12.1: appended)

__all__ = [
    "implied_vol", "REASON_CODES",
    "build_surface", "VolSurface", "SurfaceSlice", "ArbitrageReport", "SurfaceArbitrageError",
    "skew_spot_vol_beta", "smile_dynamics_beta", "snapshot_content_id",
    "SABRParams", "hagan_vol", "hagan_atm_vol", "alpha_from_atm",
    "implied_normal_vol", "NORMAL_REASON_CODES",
]
