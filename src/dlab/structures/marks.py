"""Strike-only volatility marks for the defined-outcome structures engine (contract §4; G2a).

Purpose
    The smile enters the plug solve as a FUNCTION of strike (SPEC §3.4): every pricer adapter
    queries ``marks(K)`` at the strike it is pricing, so the root finder re-queries the smile at
    each trial cap strike and no scalar vol is ever cached. Marks never see spot: a spot bump
    cannot move sigma(K), which makes every marks object sticky-strike by construction (S9;
    ERRATA DO-17).

Public API
    VolMarks (runtime-checkable protocol)
        name: str;  __call__(K) -> sigma(K) >= 0;  shifted(dv) -> VolMarks
    FlatVol(sigma, name="flat")                                                  [M]
        sigma(K) = sigma (finite, >= 0) at every strike.
    LogMoneynessSkew(*, atm, slope, floor, forward, name="log_moneyness_skew")    [H]
        sigma(K) = max(atm - slope ln(K / forward) atm, floor)      (SPEC §3.4; ERRATA MC8)
        ``forward`` is a FROZEN constructor argument (ERRATA DO-17): ``at_forward(atm=, slope=,
        floor=, spot=, r=, q=, T=)`` computes F = spot e^{(r - q) T} once, visibly;
        ``with_forward(F)`` and ``with_params(**changes)`` return modified copies (a rate re-solve
        states whether it re-anchors F; S9).
    PerLegMarks(*, strikes, vols, interpolation="linear_logk", extrapolation=None,
                name="per_leg")                                                  [H]
        Explicit node vols with a DECLARED interpolant in x = ln K: "linear_logk" (piecewise
        linear sigma vs ln K) or "pchip_logk" (scipy PchipInterpolator on (ln K_i, sigma_i)).
        Node strikes return their node vols exactly. ``extrapolation=None`` refuses any K outside
        [K_min, K_max] (ValueError naming K and the range); ``"flat"`` holds the end vols.
    ShiftedMarks(base, dv)        returned by every ``.shifted(dv)``: sigma(K) = base(K) + dv
        (absolute vol, 0.01 = 1 vol point); a negative result raises naming K and dv. The
        structures pricer applies bumps per ROLE (ERRATA DO-03): a fixed leg sees base(K_i) + dv at
        its own strike only, the cap role sees base(K) + dv at every trial strike.
    CalibratedSurfaceAdapter(source, *, tau, name="calibrated_surface")   [M] (Phase 7, RC3)
        One expiry of a ``vol.surface.VolSurface`` or of a calibrated fit as strike-only marks
        (duck-typed source; QuoteLadder lives in ``structures.ladder`` (Phase 6)).

Shapes and input policy (owner decision R1; contract §0.2 D-inf)
    A scalar K gives a Python float; any K with ndim >= 1 gives a float64 array of K's shape
    (shape (1,) stays (1,)). K must be > 0 and finite: K <= 0 or +/-inf raises ValueError naming
    K; NaN marks a missing strike and propagates to NaN cell by cell. A numpy masked array
    raises ValueError naming K (pass NaN for a missing strike: a mask would be honoured by masked
    arithmetic in the marks but dropped by the pricing engines, review R2-F3); other ndarray
    subclasses are converted to plain float64 arrays. Constructor inputs are contract terms:
    NaN, +/-inf, bools and non-numbers raise ValueError naming the field.

Units
    K: currency per share. sigma, floor, atm, dv: annualized volatility, absolute decimal
    (0.16 = 16%; dv = 0.01 is one vol point). slope: dimensionless (vol change per unit of
    log-moneyness, in units of atm). forward: currency per share.

Sources: Phase 4 interface contract §4, §0.3 (S9, S11), §0.5; SPEC_DEFINED_OUTCOME_STRUCTURES
    §3.4, §5.2 (marks.py), §5.5, §6.4; specs/COMPONENT_CATALOG.md DO.C02, DO.C03 (stub only);
    IMPLEMENTATION_PLAN §3 card ``structures.definitions / marks``; ERRATA DO-03, DO-06, DO-17,
    DO-20, MC8 (verified correct: 17.2 / 16.3 / 15.0% at the 90% put, 100% put and plug).

Limitations
    * Single expiry: sigma depends on K only (SPEC §5.2 Phase-1 form); no term structure.
    * LogMoneynessSkew is a placeholder smile [H], not a calibrated surface. At the deep strike
      (K_d = 0.01 S0) it extrapolates to sigma 0.567913 on the mock; this is harmless, because the
      deep leg's value is carry-driven (vega about 9.5e-14 per share), and NO clamp is applied (a
      clamp would only change cosmetics). The floor keeps sigma > 0 for any slope.
    * Marks are not checked for arbitrage here. Call-spread arbitrage (C(K, sigma(K)) increasing
      in K) is refused by the plug solve's pre-check (contract S6; ERRATA DO-06), not by the
      marks. PCHIP preserves monotonicity of the node vols, NOT convexity of call prices, so a
      PerLegMarks interpolant can still carry butterfly arbitrage between nodes (ERRATA DO-20);
      run a dense convexity check before using it for densities.
    * ShiftedMarks composes by nesting; ``has_marks`` in the pricer treats a shift of a FlatVol as
      flat (strike-independent).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from scipy.interpolate import PchipInterpolator

from .._util.arrays import all_scalar, as_float_array, to_output

__all__ = ["VolMarks", "FlatVol", "LogMoneynessSkew", "PerLegMarks", "ShiftedMarks",
           "CalibratedSurfaceAdapter"]

#: declared PerLegMarks interpolants (sigma vs ln K)
INTERPOLATIONS: tuple[str, ...] = ("linear_logk", "pchip_logk")
#: declared PerLegMarks extrapolation rules (None refuses strikes outside the node range)
EXTRAPOLATIONS: tuple[str | None, ...] = (None, "flat")


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _real(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False) -> float:
    """A finite real contract term as a Python float (bool, NaN and +/-inf raise)."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer,
                                                               np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lo is not None and not (v > lo if lo_open else v >= lo):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    return v


def _name(x: Any, what: str) -> str:
    if not (isinstance(x, str) and x.strip()):
        raise ValueError(f"{what} must be a non-empty string, got {_short(x)}")
    return x


def _strikes(K: Any) -> tuple[np.ndarray, bool]:
    """(K as float64 array, all-scalar flag) under the marks input policy: K finite > 0; NaN
    marks a missing strike (propagates); <= 0 or +/-inf raises ValueError naming K; a numpy
    masked array raises (its mask would be dropped by the engines; pass NaN instead). Any other
    ndarray subclass is converted to a plain float64 ndarray, so marks and engines see the same
    values (review R2-F3)."""
    if type(K) is np.ndarray and K.dtype == np.float64:
        # exactly what as_float_array would return unchanged, so the hot path skips the call
        # (its error text was once formatted eagerly; fixed upstream, the fast path stays).
        # Subclasses (np.ma.MaskedArray, np.matrix, ...) never take this path.
        Ka = K
    else:
        if isinstance(K, np.ma.MaskedArray):
            raise ValueError("K must not be a numpy masked array (masked arithmetic and the "
                             "engines would disagree on the masked cells): pass NaN to mark a "
                             f"missing strike, got {_short(K)}")
        Ka = as_float_array(K, "K")
    scalar = all_scalar(Ka)
    if np.isinf(Ka).any():
        raise ValueError("K must be finite or NaN (+/-inf is not a valid strike; NaN marks a "
                         f"missing value and propagates), got {_short(K)}")
    if (Ka <= 0.0).any():
        raise ValueError(f"K must be > 0 (currency per share), got {_short(K)}")
    return Ka, scalar


# --------------------------------------------------------------------------------------------- #
# protocol
# --------------------------------------------------------------------------------------------- #
@runtime_checkable
class VolMarks(Protocol):
    """Strike-only vol marks: ``marks(K)`` is sigma(K) >= 0 (absolute annualized decimal) under
    R1; K finite > 0 (<= 0 or +/-inf raises; NaN -> NaN). ``shifted(dv)`` returns marks with
    sigma(K) + dv. Marks never see spot (sticky strike, S9)."""

    name: str

    def __call__(self, K: Any) -> Any: ...

    def shifted(self, dv: float) -> VolMarks: ...


# --------------------------------------------------------------------------------------------- #
# FlatVol [M]
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FlatVol:
    """[M] sigma(K) = ``sigma`` at every strike (finite, >= 0). The method-check and BS-flat rows
    of the engine comparison use it (contract §1.4: flat 0.16)."""

    sigma: float
    name: str = "flat"

    def __post_init__(self) -> None:
        object.__setattr__(self, "sigma", _real(self.sigma, "FlatVol.sigma", lo=0.0))
        object.__setattr__(self, "name", _name(self.name, "FlatVol.name"))

    def __call__(self, K: Any) -> Any:
        Ka, scalar = _strikes(K)
        out = np.where(np.isnan(Ka), np.nan, self.sigma)
        return to_output(out, scalar, shape=Ka.shape)

    def shifted(self, dv: float) -> ShiftedMarks:
        return ShiftedMarks(base=self, dv=dv)


# --------------------------------------------------------------------------------------------- #
# LogMoneynessSkew [H]
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class LogMoneynessSkew:
    """[H] Placeholder skew sigma(K) = max(atm - slope ln(K / forward) atm, floor) (SPEC §3.4).

    ``forward`` is frozen (ERRATA DO-17): a spot bump never moves sigma(K). Use ``at_forward``
    to build F = spot e^{(r - q) T} once, and ``with_forward`` for an explicit re-anchoring.
    atm > 0, floor > 0, forward > 0, slope any finite real. Mock (contract §1.4): (0.16, 0.55,
    0.09) with F = 768.2338319210 gives 0.171929 / 0.162658 / 0.149840 at 0.9 / 1.0 / 1.1568 S0
    (MC8) and the harmless deep-strike extrapolation 0.567913 at 0.01 S0 (no clamp).
    """

    atm: float
    slope: float
    floor: float
    forward: float
    name: str = "log_moneyness_skew"

    def __post_init__(self) -> None:
        object.__setattr__(self, "atm", _real(self.atm, "LogMoneynessSkew.atm", lo=0.0,
                                              lo_open=True))
        object.__setattr__(self, "slope", _real(self.slope, "LogMoneynessSkew.slope"))
        object.__setattr__(self, "floor", _real(self.floor, "LogMoneynessSkew.floor", lo=0.0,
                                                lo_open=True))
        object.__setattr__(self, "forward", _real(self.forward, "LogMoneynessSkew.forward",
                                                  lo=0.0, lo_open=True))
        object.__setattr__(self, "name", _name(self.name, "LogMoneynessSkew.name"))

    @classmethod
    def at_forward(cls, *, atm: float, slope: float, floor: float, spot: float, r: float,
                   q: float, T: float) -> LogMoneynessSkew:
        """The skew with F = spot e^{(r - q) T}, computed once (spot > 0, r and q finite,
        T >= 0; ACT/365F years)."""
        s = _real(spot, "spot", lo=0.0, lo_open=True)
        rr = _real(r, "r")
        qq = _real(q, "q")
        tt = _real(T, "T", lo=0.0)
        return cls(atm=atm, slope=slope, floor=floor, forward=s * math.exp((rr - qq) * tt))

    def with_forward(self, forward: float) -> LogMoneynessSkew:
        """A copy with an explicitly re-anchored forward."""
        return dataclasses.replace(self, forward=forward)

    def with_params(self, **changes: Any) -> LogMoneynessSkew:
        """A copy with any of atm, slope, floor, forward, name changed (validated)."""
        fields = {f.name for f in dataclasses.fields(self)}
        unknown = sorted(set(changes) - fields)
        if unknown:
            raise ValueError(f"with_params: unknown field(s) {unknown}; LogMoneynessSkew fields "
                             f"are {sorted(fields)}")
        return dataclasses.replace(self, **changes)

    def __call__(self, K: Any) -> Any:
        Ka, scalar = _strikes(K)
        out = np.maximum(self.atm - self.slope * np.log(Ka / self.forward) * self.atm,
                         self.floor)
        return to_output(out, scalar, shape=Ka.shape)

    def shifted(self, dv: float) -> ShiftedMarks:
        return ShiftedMarks(base=self, dv=dv)


# --------------------------------------------------------------------------------------------- #
# PerLegMarks [H]
# --------------------------------------------------------------------------------------------- #
def _node_array(x: Any, name: str) -> np.ndarray:
    a = np.array(as_float_array(x, name), dtype=np.float64, copy=True)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite, got {_short(x)}")
    a.setflags(write=False)
    return a


@dataclass(frozen=True, kw_only=True, eq=False)
class PerLegMarks:
    """[H] Explicit node vols with a declared interpolant in ln K and a declared extrapolation.

    strikes: >= 2 nodes, strictly increasing, finite > 0 (currency per share); vols: finite >= 0,
    one per node (absolute decimal). interpolation: "linear_logk" (sigma piecewise linear in
    ln K) or "pchip_logk" (PCHIP in ln K: monotone between nodes, no overshoot, NOT
    convexity-preserving for prices; ERRATA DO-20). Node strikes return the node vols exactly.
    extrapolation: None (K outside [K_min, K_max] raises, naming K and the range) or "flat"
    (hold the end vols). Arrays are stored as read-only copies.
    """

    strikes: np.ndarray
    vols: np.ndarray
    interpolation: str = "linear_logk"
    extrapolation: str | None = None
    name: str = "per_leg"

    def __post_init__(self) -> None:
        k = _node_array(self.strikes, "PerLegMarks.strikes")
        if k.size < 2:
            raise ValueError(f"PerLegMarks.strikes needs >= 2 nodes, got {k.size}")
        if not (k > 0.0).all():
            raise ValueError(f"PerLegMarks.strikes must be > 0, got {_short(k.tolist())}")
        if not (np.diff(k) > 0.0).all():
            raise ValueError("PerLegMarks.strikes must be strictly increasing, got "
                             f"{_short(k.tolist())}")
        v = _node_array(self.vols, "PerLegMarks.vols")
        if v.shape != k.shape:
            raise ValueError(f"PerLegMarks.vols must have the shape of strikes {k.shape}, got "
                             f"{v.shape}")
        if not (v >= 0.0).all():
            raise ValueError(f"PerLegMarks.vols must be >= 0, got {_short(v.tolist())}")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"PerLegMarks.interpolation must be one of {INTERPOLATIONS} "
                             f"(declared, never implicit), got {_short(self.interpolation)}")
        if self.extrapolation not in EXTRAPOLATIONS:
            raise ValueError(f"PerLegMarks.extrapolation must be one of {EXTRAPOLATIONS}, got "
                             f"{_short(self.extrapolation)}")
        _name(self.name, "PerLegMarks.name")
        object.__setattr__(self, "strikes", k)
        object.__setattr__(self, "vols", v)
        logk = np.log(k)
        logk.setflags(write=False)
        object.__setattr__(self, "_logk", logk)
        object.__setattr__(self, "_pchip", PchipInterpolator(logk, v, extrapolate=False)
                           if self.interpolation == "pchip_logk" else None)

    def __call__(self, K: Any) -> Any:
        Ka, scalar = _strikes(K)
        flat = Ka.ravel()
        out = np.full(flat.shape, np.nan)
        fin = ~np.isnan(flat)
        k = flat[fin]
        lo, hi = float(self.strikes[0]), float(self.strikes[-1])
        outside = (k < lo) | (k > hi)
        if outside.any() and self.extrapolation is None:
            bad = float(k[outside][0])
            raise ValueError(
                f"K={bad!r} is outside the PerLegMarks node range [{lo:.10g}, {hi:.10g}] and "
                "extrapolation=None (no silent extrapolation): add nodes or declare "
                "extrapolation='flat'")
        kc = np.clip(k, lo, hi)
        x = np.log(kc)
        if self._pchip is None:
            v = np.interp(x, self._logk, self.vols)
        else:
            v = np.asarray(self._pchip(x), dtype=np.float64)
        idx = np.minimum(np.searchsorted(self.strikes, kc), self.strikes.size - 1)
        hit = self.strikes[idx] == kc                     # node strikes: node vols exactly
        v[hit] = self.vols[idx[hit]]
        out[fin] = v
        return to_output(out.reshape(Ka.shape), scalar, shape=Ka.shape)

    def shifted(self, dv: float) -> ShiftedMarks:
        return ShiftedMarks(base=self, dv=dv)


# --------------------------------------------------------------------------------------------- #
# ShiftedMarks
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ShiftedMarks:
    """sigma(K) = base(K) + dv (absolute vol shift; 0.01 = one vol point). A result below 0
    raises ValueError naming K and dv (no silent floor). ``name`` is derived from the base."""

    base: VolMarks
    dv: float

    def __post_init__(self) -> None:
        if not isinstance(self.base, VolMarks):
            raise ValueError(f"ShiftedMarks.base must be VolMarks (name, __call__(K), shifted), "
                             f"got {_short(self.base)}")
        object.__setattr__(self, "dv", _real(self.dv, "dv (ShiftedMarks vol shift)"))

    @property
    def name(self) -> str:
        return f"{self.base.name}{self.dv:+g}"

    def __call__(self, K: Any) -> Any:
        Ka, scalar = _strikes(K)
        s = np.asarray(self.base(float(Ka) if scalar else Ka), dtype=np.float64) + self.dv
        neg = s < 0.0
        if neg.any():
            k_bad = float(np.broadcast_to(Ka, s.shape)[neg].ravel()[0])
            raise ValueError(f"shifted marks give sigma < 0 at K={k_bad!r}: base sigma "
                             f"{float(s[neg].ravel()[0]) - self.dv!r} + dv={self.dv!r}")
        return to_output(s, scalar, shape=Ka.shape)

    def shifted(self, dv: float) -> ShiftedMarks:
        return ShiftedMarks(base=self, dv=dv)


# --------------------------------------------------------------------------------------------- #
# CalibratedSurfaceAdapter [M] (Phase 7, RC3)
# --------------------------------------------------------------------------------------------- #
def _is_surface_source(source: Any) -> bool:
    return all(callable(getattr(source, a, None)) for a in ("iv", "forward", "strike_range"))


def _is_model_source(source: Any) -> bool:
    return all(callable(getattr(source, a, None)) for a in ("model_smile", "forward"))


class CalibratedSurfaceAdapter:
    """[M] One expiry of an implied-vol surface or of a calibrated model as strike-only VolMarks
    (Phase 7 contract RC3; catalog DO.C03; SPEC_DEFINED_OUTCOME_STRUCTURES §2.4, §5.2).

    ``source`` (duck-typed; no module-level import of ``vol`` / ``calibration``):
      * a surface: anything with ``iv(K, tau)``, ``forward(tau)`` and ``strike_range(tau)`` (a
        ``vol.surface.VolSurface``): sigma(K) = ``source.iv(K, tau)``. No silent extrapolation:
        the surface's own SF6 policy applies (``extrapolation=None`` raises ValueError naming K
        outside ``strike_range``; ``"flat"`` holds the edge IV). measure "Q-model-free" for a
        surface built with ``extrapolation=None``, "Q-model:flat_wing" for ``"flat"`` (its marks
        may be extrapolated values) and for a ``tau`` outside the surface's expiries under
        ``time_extrapolation="flat"`` (every mark is then time-extrapolated; the surface's own
        per-cell label, read once at construction from ``iv(..., return_info=True)``;
        ``diagnostics["time_extrapolated"]``, None for a surface without ``return_info``). A tau
        between expiries is the surface's total-variance interpolation ("Q-model-free"); model_id
        the surface's.
      * a calibrated model: anything with ``model_smile(K, tau, return_info=...)`` and
        ``forward(tau)`` (CalibrationResult, SliceFits, HestonFit, MertonFit, SABRFit; ``tau`` must
        be a fitted slice, else the source raises naming tau): sigma(K) = ``model_smile(K, tau)``,
        any K > 0. A K whose model price is not invertible (e.g. the 1%-strike deep leg, where the
        model price equals forward intrinsic to ~1e-12) gives NaN, never a silent value: every
        cell whose ``implied_vol`` code is not "ok" (``low_vega`` included, although
        ``implied_vol`` returns a number there) is NaN, and the code is returned by ``iv_info``.
        measure "Q-model:<model_id>"; ``strike_range`` None.

    ``tau`` (> 0, ACT/365F years) selects the expiry; the forward is read once at construction and
    frozen (``forward``; ERRATA DO-17, S9). Marks never see spot (sticky strike): another
    ``BSMarksPricer`` spot leaves sigma(K) unchanged. ``shifted(dv)`` returns ``ShiftedMarks``.
    Input policy and shapes as ``PerLegMarks`` (R1; K <= 0 or +/-inf raises naming K; NaN -> NaN;
    masked arrays raise). Immutable; ``kind`` is "surface" or "model".

    Labels (ERRATA GP-27): ``BSMarksPricer`` keeps its own "Q" label (its price is Black-Scholes at
    the marks); the marks carry the source label in ``measure``.

    Limitation (owner question 33): ``BSMarksPricer`` does not forward ``strike_range`` to
    ``solve_plug``'s bracket guard, so a caller must keep the plug bracket inside
    ``adapter.strike_range`` and give the deep leg (0.01 L) its own mark (``leg_marks={"deep": ...}``;
    by ERRATA DO-26 the deep leg is forward intrinsic to <= 3e-8 for sigma <= 0.8, so the choice
    does not matter); otherwise the surface raises ValueError naming K mid-solve. One expiry only.

    Units: K and ``forward`` currency per share; sigma annualized decimal; tau ACT/365F years.
    Sources: Phase 7 contract §0.3 RC3, §7; catalog DO.C03; SPEC_DEFINED_OUTCOME_STRUCTURES §2.4,
    §5.2; ERRATA DO-17, DO-26, GP-27.
    """

    __slots__ = ("source", "name", "tau", "forward", "measure", "model_id", "strike_range", "kind",
                 "diagnostics")

    def __init__(self, source: Any, *, tau: Any, name: str = "calibrated_surface") -> None:
        from collections.abc import Mapping
        from types import MappingProxyType

        from ..core.result import validate_measure

        t = _real(tau, "tau", lo=0.0, lo_open=True)
        nm = _name(name, "CalibratedSurfaceAdapter.name")
        diag: dict[str, Any] = {"source_type": type(source).__name__}
        srange: tuple[float, float] | None = None
        if _is_surface_source(source):
            kind = "surface"
            extrap = getattr(source, "extrapolation", None)
            if extrap is None:
                measure = "Q-model-free"
            elif extrap == "flat":
                measure = "Q-model:flat_wing"
            else:
                raise ValueError(f"source: unsupported surface extrapolation {_short(extrap)} "
                                 "(None or 'flat')")
            model_id = getattr(source, "model_id", None) or "vol_surface"
            lo, hi = source.strike_range(t)
            srange = (float(lo), float(hi))
            diag["extrapolation"] = extrap
            # a tau outside the surface's expiries (time_extrapolation="flat") gives extrapolated
            # marks at every strike: label them as the surface labels its extrapolated values
            # (contract §0.5; review R4-4). Probed at an in-range strike, so only time counts.
            time_extrap = None
            try:
                _, info = source.iv(0.5 * (srange[0] + srange[1]), t, return_info=True)
            except TypeError:                    # a duck-typed surface without return_info
                info = None
            if isinstance(info, Mapping) and "extrapolated" in info:
                time_extrap = bool(np.all(np.asarray(info["extrapolated"])))
                if time_extrap:
                    measure = "Q-model:flat_wing"
            diag["time_extrapolated"] = time_extrap
        elif _is_model_source(source):
            kind = "model"
            model_id = getattr(source, "model_id", None)
            if model_id is None:
                model_id = getattr(getattr(source, "result", None), "model_id", None)
            if model_id is None:                 # ask the source (it validates tau too)
                _, info = source.model_smile(float(source.forward(t)), t, return_info=True)
                model_id = info.get("model_id")
            measure = "Q-model:" + str(model_id)
        else:
            raise ValueError("source must be a vol surface (iv, forward, strike_range) or a "
                             "calibrated fit (model_smile, forward), got "
                             f"{type(source).__name__}")
        if not (isinstance(model_id, str) and model_id):
            raise ValueError(f"source: cannot determine a model_id for {type(source).__name__}")
        measure = validate_measure(measure)
        F = source.forward(t)
        if isinstance(F, np.ndarray) and F.size == 1:
            F = F.reshape(-1)[0]
        F = _real(F, "forward (from source)", lo=0.0, lo_open=True)
        if kind == "model":                       # a fitted slice? (the source raises naming tau)
            source.model_smile(F, t)
        for key, value in (("source", source), ("name", nm), ("tau", t), ("forward", F),
                           ("measure", measure), ("model_id", model_id), ("strike_range", srange),
                           ("kind", kind), ("diagnostics", MappingProxyType(diag))):
            object.__setattr__(self, key, value)

    def __setattr__(self, key: str, value: Any) -> None:
        raise AttributeError(f"CalibratedSurfaceAdapter is immutable (cannot set {key!r})")

    def __repr__(self) -> str:
        return (f"CalibratedSurfaceAdapter(name={self.name!r}, kind={self.kind!r}, "
                f"tau={self.tau!r}, forward={self.forward!r}, measure={self.measure!r})")

    def iv_info(self, K: Any) -> tuple[Any, dict[str, Any]]:
        """(sigma(K), info) under the rules of ``__call__``. info["code"] holds the per-cell reason
        code (model sources: "ok", the ``implied_vol`` code of a non-invertible model price, or
        "nan_input"; surface sources: "ok" / "nan_input"), plus ``measure`` and ``model_id``."""
        Ka, scalar = _strikes(K)
        arg = float(Ka) if scalar else Ka
        if self.kind == "surface":
            v = np.asarray(self.source.iv(arg, self.tau), dtype=np.float64)
            code = np.where(np.isnan(Ka), "nan_input", "ok")
        else:
            v, info = self.source.model_smile(arg, self.tau, return_info=True)
            code = np.broadcast_to(np.asarray(info["code"]).astype(str), np.shape(v))
            # only an "ok" inversion is a mark: implied_vol can return a number with a warning
            # code (e.g. "low_vega" at the 1%-strike deep leg, whose price is forward intrinsic
            # to ~1e-12), which would be a silent, meaningless value (RC3)
            v = np.where(code == "ok", np.asarray(v, dtype=np.float64), np.nan)
        v = v.reshape(Ka.shape)
        code = np.broadcast_to(code, Ka.shape)
        codes = str(code.reshape(-1)[0]) if scalar else np.array(code, dtype=str)
        out = to_output(v, scalar, shape=Ka.shape)
        return out, {"code": codes, "measure": self.measure, "model_id": self.model_id}

    def __call__(self, K: Any) -> Any:
        return self.iv_info(K)[0]

    def shifted(self, dv: float) -> ShiftedMarks:
        return ShiftedMarks(base=self, dv=dv)
