"""Leg pricers of the defined-outcome structures engine: the PackagePricer adapters (contract §5).

Purpose
    One protocol, ``PackagePricer``, through which the plug solve, the daily mark, the engine
    comparison and the scenario grids price the four European FLEX legs per share, plus the S5
    deep-leg guard (``deep_leg_check``), implied smiles (``implied_smile``) and the Merton
    variance matching heuristic (``variance_matched_sigma``). Every adapter wraps ONE dlab
    engine, queries the vol it needs at the strike it prices (marks pricers never cache a scalar
    vol; SPEC §3.4), and names the ``PricerSpec`` under which ``dlab.exposure.price_positions``
    reproduces it, so the Book path (bridge) and the direct path carry the same labels.

Adapters (all European; frozen keyword-only dataclasses; ``name`` is the row label)      [M]
    BSMarksPricer(spot, r, q, T, marks, leg_marks=EMPTY, name="bs_marks")
        kind "model", measure "Q", model_id "black_scholes", vega_kind "sigma", vol_basis "bs_iv".
        sigma at K for role rho = leg_marks.get(rho, marks)(K) (role None: marks); price by
        ``dlab.greeks.bsm.price``. ``leg_marks`` implements the DO-03 bump semantics: a fixed
        leg's override is seen at its own role only, the "cap" override at every trial strike of
        the short call; the deep call is never touched by a cap bump (keyed by role, not right).
        has_marks = not (marks and every override are flat); a ShiftedMarks of a FlatVol is flat.
    LatticePricer(spot, r, q, T, sigma, steps=801, method="crr", name="lattice")
        kind "method-check", model_id f"binomial:{method}"; ``dlab.models.binomial.price``
        (style "european"); "lr" needs odd steps (even raises: the engine would silently add one).
    FDMPricer(spot, r, q, T, sigma, n_space, n_time, scheme="crank_nicolson", rannacher=True,
              name="fdm")
        kind "method-check", model_id f"finite_difference:{scheme}"; n_space / n_time REQUIRED
        (None = the engine's automatic grid, stated by the caller); ONE strike per engine call.
        deep_leg_tol = DEEP_LEG_RTOL_GRID x spot.
    MertonPricer(spot, r, q, T, sigma, lam, mu_j, delta, name="merton")
        kind "model", measure "Q-model:merton", vol_basis "model:merton:sigma"; sigma is the
        diffusion vol; lam / mu_j / delta always explicit (never the engine defaults).
    HestonPricer(spot, r, q, T, kappa, theta, xi, rho, v0, name="heston")
        kind "model", measure "Q-model:heston", vega_kind "sqrt_v0", vol_basis
        "model:heston:sqrt_v0"; parameters risk-neutral and uncalibrated (stated); the engine's
        adaptive, convergence-checked quadrature, called by keywords; the legacy fixed-node rule
        is never used (ERRATA DO-01, DO-14). ``feller`` = 2 kappa theta - xi^2 (diagnostic).
    Common: ``price(K, right, *, role=None)`` per share (R1 over K, scalar right); role in
    LEG_ROLES or None; ``leg_sigma(K, *, role=None)`` = the sigma a bs_iv engine receives (NaN for
    model-parameter pricers); ``pricer_spec()``; ``with_market(*, spot, r, q, T)`` (marks and
    engine parameters unchanged; the skew forward stays frozen, S9); ``deep_leg_tol``
    (DEEP_LEG_ATOL unless stated); ``has_marks`` (S6).

Pricer specs (the labels equal what ``price_positions`` reports for the spec)
    BSMarksPricer -> PricerSpec("black_scholes"); LatticePricer -> PricerSpec("binomial",
    {steps, method}); FDMPricer -> PricerSpec("finite_difference", {n_space, n_time, scheme,
    rannacher}) without None entries; MertonPricer -> PricerSpec("merton", {sigma, lam, mu_j,
    delta}); HestonPricer -> PricerSpec("heston", {kappa, theta, xi, rho, v0}).

Deep-leg check (S5; ERRATA DO-14, DO-15, DO-26)
    FI = S e^{-qT} - K_d e^{-rT} (label "Q-model-free"); F = S e^{(r - q) T};
    log_moneyness = ln(F / K_d); deep_put_value = C(K_d) - FI (genuine value, informational).
    reference: vol_basis "bs_iv" -> BS closed form at sigma_leg = pricer.leg_sigma(K_d,
    role="deep") ("exact reference"; it includes the genuine deep put); otherwise FI
    ("negligible deep put": an assumption, not an identity). residual = C(K_d) - reference;
    tol = pricer.deep_leg_tol; applicable = log_moneyness >= DEEP_LEG_MIN_LOG_MONEYNESS (3.0);
    ok = finite residual and (not applicable or |residual| <= tol). kind (when not ok):
    "vs_reference" for the BS reference (and for a NaN residual under either reference);
    for FI "arbitrage" when residual < 0 (C below the no-arbitrage bound: an engine error,
    DO-01) and "negligibility" when residual > 0 (possibly genuine model put value: fat left
    tail). ``diagnostics`` records engine_nan and, for a non-finite price, the wrapped engine's
    own warning / error texts (the cause of a NaN, e.g. Heston quadrature non-convergence).
    ``deep_leg_check`` never raises on a failed check; callers raise ``DeepLegError``.
    Quote ladders (kind "quotes", Phase 6 contract QL5): reference FI ("negligible deep put")
    whatever the vol basis, plus the deep put's arbitrage bounds from the quotes
    (``diagnostics["deep_put_bounds"]``, ``bounds_exceed_tolerance`` when the upper bound >
    DEEP_LEG_ATOL, recorded with a warning text, never refused).

Implied smiles
    implied_smile(pricer, strikes): calls (role None) inverted with
    ``dlab.vol.implied.implied_vol(return_info=True)``; iv is NaN where the code is not "ok";
    the result inherits the pricer's measure label (ERRATA GP-27).

Variance matching [H] (SPEC §3.7, ERRATA MC9)
    sigma_diff = sqrt(max(sigma_atm^2 - lam (mu_J^2 + delta^2), eps)); a binding floor
    (radicand < eps) raises unless allow_floor=True, which returns sqrt(eps).

Units
    K, spot, prices, residuals, tolerances: currency per share. r, q: continuous annual decimals.
    T: ACT/365F years (T = 0 allowed: engines return the payoff, DO-23). sigma, iv: annualized
    absolute decimals. Heston v0, theta: variances; xi: vol of variance; kappa per year.
    log_moneyness: dimensionless.

Shapes and input policy
    R1: a scalar K gives a Python float, any K with ndim >= 1 an array of K's shape ((1,) stays
    (1,); every wrapped engine is R1 over K). K <= 0 or +/-inf raises ValueError
    naming K; NaN propagates cell by cell; a numpy masked array raises ValueError naming K (pass
    NaN for a missing strike; the marks' input policy, R2-F3). Market and model inputs are
    contract terms: NaN, +/-inf, bools and non-numbers raise ValueError naming the field
    (D-inf). A NaN engine price from finite inputs (for example Heston quadrature
    non-convergence) is returned as NaN and callers raise (contract §6 steps 2, 8, 9);
    ``deep_leg_check`` records the engine's own explanation (DeepLegCheck.diagnostics).

Sources: Phase 4 interface contract §5, §0.2 (D-inf, D-measure), §0.3 (S5, S6, S7, S9), §0.5;
    Phase 6 interface contract §10.2 (QL5: the "quotes" branch of deep_leg_check);
    SPEC_DEFINED_OUTCOME_STRUCTURES §3.2, §3.7, §5.2 (pricing.py), §6.1, §6.3;
    specs/COMPONENT_CATALOG.md DO.C04, DO.C05, DO.C06; IMPLEMENTATION_PLAN §3 card
    ``structures.pricing``; ERRATA DO-01, DO-02, DO-03, DO-14, DO-15, DO-21, DO-23, DO-26, MC9,
    HP-01, HP-28, GP-27, Phase-1 stale claim (deep-leg IV: BS deep legs give at_lower_bound).

Limitations
    * European legs only (FLEX European cash-settled); no American adapters, no Monte Carlo
      (S12); the quote ladder (DO.C07) is ``structures.ladder.LadderPricer`` (Phase 6).
    * FDMPricer deep-leg tolerance (S5: DEEP_LEG_RTOL_GRID x S = 1e-5 S vs the BS closed form).
      The residual at K_d is the SPATIAL truncation error of the log-space central differences on
      the (linear-in-S) deep call; to leading order (review R2-F1; ERRATA DO-26 as restated)
          eps = S e^{-qT} T dx^2 [(r - q)/6 - sigma^2/24],
          dx = 2 max(5 w, ln(S/K_d) + 3 w) / (n_space - 1),  w = sigma sqrt(T)
      (the engine's grid half-width), within 1% of the PDE residual. It is scale-free in S,
      does not move with n_time (301x1000 = 301x200 to 0.1%) and falls about 4x per doubling of
      n_space; carry (r - q) T drives it up and sigma^2 T down, so sigma sqrt(T) alone does not
      bound it (the earlier "sigma sqrt(T) <= 0.5 at 301x200 / <= 0.6 on the automatic grid" is
      wrong both ways). The guard holds where |eps| <= 1e-5 S. Validated (every point within
      0.9 tol, mock carry r .042, q .0118): 301x200 for 0.05 <= sigma <= 0.5 and T <= 367/365
      (worst -0.89 at sigma .5, T 1); the automatic grid for sigma sqrt(T) <= 0.5 with
      0.25 <= T <= 5 and sigma sqrt(T) <= 0.6 with 1 <= T <= 5. Refused, as residual / tol:
      301x200 at T 2, sigma .10 +1.015 (sigma sqrt(T) 0.14; 601x200 gives +0.255), T 5,
      sigma .16 +2.69, T 1 sigma .16 with r .08, q 0 +1.41, T 1 sigma .6 -1.80, T .25 sigma .9
      -1.13; the automatic grid at T .25, sigma sqrt(T) .6 -1.23 and T 7, sigma sqrt(T) .5
      +1.43. Below sigma of about 0.018 (mock carry) at 301x200 the engine refuses (cell Peclet
      > 3: NaN, recorded in DeepLegCheck.diagnostics). Beyond the validated domain evaluate
      eps, raise n_space, or pass on_deep_leg="flag".
      The adapter loops over strikes because a chain-vectorized call shares one grid, which K_d
      widens: puts at K = [K_d, S0, 0.9 S0, 866.0] in ONE finite_difference.price call at 301x200
      minus the BS closed form give 0.0 / -0.2547 / -0.0965 / +0.0815, while per-strike calls give
      about 0 / -6.498e-3 / -9.371e-4 / -7.808e-4 (DO-02 clarification; mock S0 745.38, r .042,
      q .0118, T 1, sigma .16). FDM costs about 4 ms per strike at 301x200.
    * LatticePricer deep-leg tolerance (S5: DEEP_LEG_ATOL = 1e-6 per share, ABSOLUTE, vs the BS
      closed form). The lattice error is proportional to S: residual / S at K_d = 0.01 S is
      c(sigma sqrt(T)), the same at S 100, 745.38 and 6000 (CRR-801, T 1: -5.06e-12 / -1.49e-10 /
      -5.56e-10 / -1.418e-9 at sigma .8 / .9 / .95 / 1.0; LR-801: +1.5e-12 / +3.1e-11 / +4.3e-10
      at sigma 1.0 / 1.2 / 1.56). So the validated domain shrinks as S grows (review R2-F5):
      |c(sigma sqrt(T))| x S <= 1e-6. CRR-801 holds to sigma sqrt(T) of about 0.95 at S 745.38
      (refused at 1.0: -1.057e-6), to about 0.9 at S 6000 (sigma .95 refused: -3.334e-6) and
      beyond 1.0 at S 100; LR-801 holds to 1.56 at S 745.38 but not at S 6000 (+2.59e-6). The
      wave-0 DO-26 line "CRR-801 within 3.8e-9 of BS at every sigma" covered sigma <= .8 at S0
      only; ERRATA DO-26 now states the S-proportional error.
    * Model-parameter pricers (Merton, Heston) are checked against FI as a negligibility
      assumption: a correct model with a fat left tail can fail it (Heston kappa 1, theta .04,
      xi 1, rho -.9, v0 .04, T 1: true deep put 1.4712e-5 > 1e-6; the mock Heston at T 5:
      1.8007e-6); the caller then passes on_deep_leg="flag" to record it.
    * Merton and Heston vol states are frozen parameters (Phase 3 L4a): no vol bumps on those
      pricers; the Heston quadrature's node set follows the strike vector, so a vector call and
      scalar calls agree to the quadrature level (each within quad_tol (S e^{-qT} + K e^{-rT});
      measured 4.4e-13 on the mock), not bit for bit.
    * A NaN engine price from finite inputs is returned as NaN by ``price`` (the protocol
      returns values only); ``deep_leg_check`` records the engine's own explanation in
      ``DeepLegCheck.diagnostics``. ``DeepLegError`` (``_schema``) words a "vs_reference"
      failure by its recorded cause: a NaN quotes those engine texts (never the BS / PDE hint);
      a finite miss vs the BS closed form names the PDE spatial error and the lattice steps.
    * The Merton variance matching is a heuristic for a "fair" comparison, not a calibration
      (SPEC §6.3); Heston parameters are uncalibrated placeholders (Feller 2 kappa theta - xi^2
      may be negative; reported, not enforced).
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np

from .._util.arrays import as_float_array, to_output
from ..core.result import validate_measure
from ..exposure.pricing import PricerSpec
from ..greeks import bsm as _bsm
from ..models import binomial as _binomial
from ..models import finite_difference as _fdm
from ..models import heston as _heston
from ..models import merton as _merton
from ..vol.implied import implied_vol
from ._schema import (
    DEEP_LEG_ASSUMPTIONS,
    DEEP_LEG_ATOL,
    DEEP_LEG_FAILURE_KINDS,
    DEEP_LEG_MIN_LOG_MONEYNESS,
    DEEP_LEG_REFERENCES,
    DEEP_LEG_RTOL_GRID,
    EMPTY,
    LEG_ROLES,
    UNITS,
)
from .marks import FlatVol, ShiftedMarks, VolMarks
from .marks import _strikes as _strike_input

__all__ = ["PackagePricer", "BSMarksPricer", "LatticePricer", "FDMPricer", "MertonPricer",
           "HestonPricer", "DeepLegCheck", "deep_leg_check", "SmileResult", "implied_smile",
           "variance_matched_sigma"]

_RIGHTS = ("call", "put")
_BINOMIAL_METHODS = ("crr", "lr")
_FDM_SCHEMES = ("explicit", "implicit", "crank_nicolson")
_MODEL_FREE = "Q-model-free"


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _real(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False,
          hi: float | None = None, hi_open: bool = False) -> float:
    """A finite real input as a Python float (bool, NaN, +/-inf and non-numbers raise)."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer,
                                                               np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lo is not None and not (v > lo if lo_open else v >= lo):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    if hi is not None and not (v < hi if hi_open else v <= hi):
        raise ValueError(f"{name} must be {'<' if hi_open else '<='} {hi:g}, got {v!r}")
    return v


def _int(x: Any, name: str, *, lo: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {_short(x)}")
    v = int(x)
    if v < lo:
        raise ValueError(f"{name} must be >= {lo}, got {v}")
    return v


def _name(x: Any, what: str) -> str:
    if not (isinstance(x, str) and x.strip()):
        raise ValueError(f"{what} must be a non-empty string, got {_short(x)}")
    return x


def _right(right: Any) -> str:
    if not (isinstance(right, str) and right in _RIGHTS):
        raise ValueError(f"right must be 'call' or 'put' (one scalar right per call), got "
                         f"{_short(right)}")
    return right


def _role(role: Any) -> str | None:
    if role is None:
        return None
    if not (isinstance(role, str) and role in LEG_ROLES):
        raise ValueError(f"role must be one of {LEG_ROLES} or None, got {_short(role)}")
    return role


def _set(obj: Any, field: str, value: Any) -> None:
    object.__setattr__(obj, field, value)


def _init_market(obj: Any, cls_name: str) -> None:
    """Validate and normalize the market fields (spot finite > 0; r, q finite; T finite >= 0)
    and ``name``."""
    _set(obj, "spot", _real(obj.spot, f"{cls_name}.spot", lo=0.0, lo_open=True))
    _set(obj, "r", _real(obj.r, f"{cls_name}.r"))
    _set(obj, "q", _real(obj.q, f"{cls_name}.q"))
    _set(obj, "T", _real(obj.T, f"{cls_name}.T (years)", lo=0.0))
    _name(obj.name, f"{cls_name}.name")


def _is_flat(m: Any) -> bool:
    """True for strike-independent marks: a FlatVol, or a ShiftedMarks of flat marks."""
    if isinstance(m, FlatVol):
        return True
    return isinstance(m, ShiftedMarks) and _is_flat(m.base)


def _k(Ka: np.ndarray, scalar: bool) -> Any:
    """The strike(s) handed to marks and engines: a Python float in scalar mode (cheap input
    checks downstream), else the validated array."""
    return float(Ka) if scalar else Ka


def _one(v: Any, what: str) -> float:
    """The single value of a scalar call as a Python float."""
    a = np.asarray(v, dtype=np.float64)
    if a.size != 1:
        raise ValueError(f"{what} returned {a.size} values for one strike")
    return float(a.reshape(-1)[0])


def _engine_messages(diag: Any, into: list[str] | None = None) -> list[str]:
    """The explanatory texts of an engine's ``PricingResult.diagnostics``: its ``warnings`` (a
    list of str) followed by its ``error`` (str), in order, without duplicates."""
    out = [] if into is None else into
    if isinstance(diag, Mapping):
        texts = [str(w) for w in (diag.get("warnings") or ())]
        if diag.get("error"):
            texts.append(str(diag["error"]))
        out.extend(t for t in texts if t not in out)
    return out


# --------------------------------------------------------------------------------------------- #
# protocol
# --------------------------------------------------------------------------------------------- #
@runtime_checkable
class PackagePricer(Protocol):
    """Per-share European leg pricer of a structure (contract §5.1).

    Attributes: name, kind (PRICER_KINDS), spot (finite > 0), r, q (finite), T (finite >= 0,
    years), measure, model_id, vega_kind, vol_basis (the labels ``price_positions`` reports for
    ``pricer_spec()``), has_marks (strike-dependent marks: S6 grid check), deep_leg_tol (S5,
    currency per share). ``price(K, right, *, role=None)`` per share under R1 (scalar right);
    ``leg_sigma(K, *, role=None)`` the sigma a bs_iv engine receives (NaN for model-parameter
    pricers); ``pricer_spec()``; ``with_market(*, spot, r, q, T)`` (marks unchanged; F frozen).
    """

    name: str
    kind: str
    spot: float
    r: float
    q: float
    T: float
    measure: str
    model_id: str
    vega_kind: str
    vol_basis: str
    has_marks: bool
    deep_leg_tol: float

    def price(self, K: Any, right: str, *, role: str | None = None) -> Any: ...

    def leg_sigma(self, K: Any, *, role: str | None = None) -> Any: ...

    def pricer_spec(self) -> PricerSpec: ...

    def with_market(self, *, spot: float | None = None, r: float | None = None,
                    q: float | None = None, T: float | None = None) -> PackagePricer: ...


class _Adapter:
    """Shared behaviour of the adapters (not part of the public API)."""

    has_marks: ClassVar[bool] = False

    @property
    def deep_leg_tol(self) -> float:
        return float(DEEP_LEG_ATOL)

    def price(self, K: Any, right: str, *, role: str | None = None) -> Any:
        """Per-share European price(s) at K (R1 over K; one scalar right; role in LEG_ROLES or
        None)."""
        return self._priced(K, right, role)[0]

    def _priced(self, K: Any, right: str, role: Any) -> tuple[Any, tuple[str, ...]]:
        """(R1 price, the wrapped engine's diagnostic texts: warnings and error). The texts
        explain a NaN price from finite inputs (``deep_leg_check`` records them; R2-F2)."""
        raise NotImplementedError                                      # pragma: no cover

    def with_market(self, *, spot: float | None = None, r: float | None = None,
                    q: float | None = None, T: float | None = None) -> Any:
        """A copy at another market state (spot, r, q, T); every other field is unchanged (the
        same marks object: sticky strike with the skew forward frozen, S9)."""
        changes = {k: v for k, v in (("spot", spot), ("r", r), ("q", q), ("T", T))
                   if v is not None}
        return dataclasses.replace(self, **changes)            # type: ignore[call-arg]

    def _flat_sigma(self, K: Any, role: Any) -> Any:
        _role(role)
        Ka, scalar = _strike_input(K)
        out = np.where(np.isnan(Ka), np.nan, self.sigma)        # type: ignore[attr-defined]
        return to_output(out, scalar, shape=Ka.shape)

    def _nan_sigma(self, K: Any, role: Any) -> Any:
        _role(role)
        Ka, scalar = _strike_input(K)
        return to_output(np.full(Ka.shape, np.nan), scalar, shape=Ka.shape)


# --------------------------------------------------------------------------------------------- #
# BS marks
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class BSMarksPricer(_Adapter):
    """[M] Black-Scholes legs with strike-dependent marks; sigma(K) queried at every strike priced
    (role-aware through ``leg_marks``; ERRATA DO-03). Labels: kind "model", measure "Q",
    model_id "black_scholes", vega_kind "sigma", vol_basis "bs_iv". Deep-leg reference: the BS
    closed form at the same sigma, so the residual is 0 by construction (S5)."""

    spot: float
    r: float
    q: float
    T: float
    marks: VolMarks
    leg_marks: Mapping[str, VolMarks] = field(default_factory=lambda: EMPTY)
    name: str = "bs_marks"

    kind: ClassVar[str] = "model"
    measure: ClassVar[str] = "Q"
    model_id: ClassVar[str] = "black_scholes"
    vega_kind: ClassVar[str] = "sigma"
    vol_basis: ClassVar[str] = "bs_iv"

    def __post_init__(self) -> None:
        _init_market(self, "BSMarksPricer")
        if not isinstance(self.marks, VolMarks):
            raise ValueError(f"BSMarksPricer.marks must be VolMarks (name, __call__(K), "
                             f"shifted), got {_short(self.marks)}")
        if not isinstance(self.leg_marks, Mapping):
            raise ValueError(f"BSMarksPricer.leg_marks must be a mapping role -> VolMarks, got "
                             f"{_short(self.leg_marks)}")
        lm = dict(self.leg_marks)
        for role, m in lm.items():
            if not (isinstance(role, str) and role in LEG_ROLES):
                raise ValueError(f"BSMarksPricer.leg_marks keys must be roles {LEG_ROLES}, got "
                                 f"{_short(role)}")
            if not isinstance(m, VolMarks):
                raise ValueError(f"BSMarksPricer.leg_marks[{role!r}] must be VolMarks, got "
                                 f"{_short(m)}")
        _set(self, "leg_marks", MappingProxyType(lm))

    def __hash__(self) -> int:
        return hash((self.spot, self.r, self.q, self.T, self.marks,
                     tuple(sorted(self.leg_marks.items())), self.name))

    @property
    def has_marks(self) -> bool:                                     # type: ignore[override]
        return not (_is_flat(self.marks) and all(_is_flat(m) for m in self.leg_marks.values()))

    def _marks_for(self, role: str | None) -> VolMarks:
        return self.marks if role is None else self.leg_marks.get(role, self.marks)

    def leg_sigma(self, K: Any, *, role: str | None = None) -> Any:
        """sigma for ``role`` at K: leg_marks.get(role, marks)(K) (R1)."""
        role = _role(role)
        Ka, scalar = _strike_input(K)
        return to_output(self._marks_for(role)(_k(Ka, scalar)), scalar, shape=Ka.shape)

    def _priced(self, K: Any, right: str, role: Any) -> tuple[Any, tuple[str, ...]]:
        right = _right(right)
        role = _role(role)
        Ka, scalar = _strike_input(K)
        k = _k(Ka, scalar)
        res = _bsm.price(self.spot, k, self.T, self.r, self._marks_for(role)(k), self.q, right)
        return (to_output(res.price, scalar, shape=Ka.shape),
                tuple(_engine_messages(res.diagnostics)))

    def pricer_spec(self) -> PricerSpec:
        return PricerSpec("black_scholes")


# --------------------------------------------------------------------------------------------- #
# lattice and PDE (method checks)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class LatticePricer(_Adapter):
    """[M] Binomial European legs at a flat sigma (method check, ERRATA DO-02: the T1 row is
    CRR-801; LR-801 is the control). One rollback per call for an array of strikes.
    ``method="lr"`` needs odd ``steps`` (even raises).

    Limitations: the deep-leg tolerance DEEP_LEG_ATOL = 1e-6 per share is ABSOLUTE while the
    lattice error is proportional to S (residual / S at K_d = 0.01 S depends on sigma sqrt(T)
    only), so the validated domain depends on the price level (review R2-F5). At the mock S0
    745.38 the CRR-801 residual is -3.77e-9 / -1.11e-7 / -4.14e-7 / -1.057e-6 at sigma .8 / .9 /
    .95 / 1.0 (T 1): sigma 1.0 is refused ("vs_reference"); at S 6000 sigma .95 is already
    refused (-3.334e-6), at S 100 sigma 1.0 passes (-1.42e-7). The error halves with the step
    count (-5.27e-7 at 1601, S0). LR-801 stays below 3.3e-7 up to sigma sqrt(T) = 1.56 at S0
    (+2.59e-6 at S 6000). Use more steps, LR, or on_deep_leg="flag" beyond that domain."""

    spot: float
    r: float
    q: float
    T: float
    sigma: float
    steps: int = 801
    method: str = "crr"
    name: str = "lattice"

    kind: ClassVar[str] = "method-check"
    measure: ClassVar[str] = "Q"
    vega_kind: ClassVar[str] = "sigma"
    vol_basis: ClassVar[str] = "bs_iv"

    def __post_init__(self) -> None:
        _init_market(self, "LatticePricer")
        _set(self, "sigma", _real(self.sigma, "LatticePricer.sigma", lo=0.0))
        _set(self, "steps", _int(self.steps, "LatticePricer.steps", lo=1))
        if self.method not in _BINOMIAL_METHODS:
            raise ValueError(f"LatticePricer.method must be one of {_BINOMIAL_METHODS}, got "
                             f"{_short(self.method)}")
        if self.method == "lr" and self.steps % 2 == 0:
            raise ValueError(f"LatticePricer: Leisen-Reimer needs an odd number of steps, got "
                             f"steps={self.steps} (the engine would silently use "
                             f"{self.steps + 1})")

    @property
    def model_id(self) -> str:
        return f"binomial:{self.method}"

    def leg_sigma(self, K: Any, *, role: str | None = None) -> Any:
        return self._flat_sigma(K, role)

    def _priced(self, K: Any, right: str, role: Any) -> tuple[Any, tuple[str, ...]]:
        right = _right(right)
        _role(role)
        Ka, scalar = _strike_input(K)
        res = _binomial.price(self.spot, _k(Ka, scalar), self.T, self.r, self.sigma, self.q,
                              right, style="european", steps=self.steps, method=self.method)
        return (to_output(res.price, scalar, shape=Ka.shape),
                tuple(_engine_messages(res.diagnostics)))

    def pricer_spec(self) -> PricerSpec:
        return PricerSpec("binomial", {"steps": self.steps, "method": self.method})


@dataclass(frozen=True, kw_only=True)
class FDMPricer(_Adapter):
    """[M] Finite-difference European legs at a flat sigma (method check), ONE strike per engine
    call (ERRATA DO-02: a chain call shares a grid that the deep strike widens). ``n_space`` and
    ``n_time`` are required keywords; None selects the engine's automatic grid, stated by the
    caller. deep_leg_tol = DEEP_LEG_RTOL_GRID x spot vs the BS closed form (S5; DO-26).

    Limitations: the deep-leg residual is the spatial truncation error eps = S e^{-qT} T dx^2
    [(r - q)/6 - sigma^2/24], dx = 2 max(5 w, ln(S/K_d) + 3 w)/(n_space - 1), w = sigma sqrt(T)
    (review R2-F1): driven by carry x T and by sigma^2 T, not by sigma sqrt(T) alone,
    independent of n_time, about 4x smaller per doubling of n_space. Validated at the mock
    carry (r .042, q .0118): 301x200 for 0.05 <= sigma <= 0.5 and T <= 367/365; the automatic
    grid for sigma sqrt(T) <= 0.5 with 0.25 <= T <= 5 and sigma sqrt(T) <= 0.6 with 1 <= T <= 5.
    Refused at 301x200: T 2, sigma .10 (+7.566e-3 > 7.454e-3, although sigma sqrt(T) = 0.14;
    601x200 passes, +1.898e-3) and T 1, sigma .6 (-1.339e-2). Beyond that domain evaluate eps,
    raise n_space, or pass on_deep_leg="flag" (module Limitations). The chain-vectorized errors
    (puts at K = [K_d, S0, 0.9 S0, 866.0], one call at 301x200, minus BS: 0.0 / -0.2547 /
    -0.0965 / +0.0815; per strike about 0 / -6.498e-3 / -9.371e-4 / -7.808e-4) are why the
    adapter loops over strikes."""

    spot: float
    r: float
    q: float
    T: float
    sigma: float
    n_space: int | None
    n_time: int | None
    scheme: str = "crank_nicolson"
    rannacher: bool = True
    name: str = "fdm"

    kind: ClassVar[str] = "method-check"
    measure: ClassVar[str] = "Q"
    vega_kind: ClassVar[str] = "sigma"
    vol_basis: ClassVar[str] = "bs_iv"

    def __post_init__(self) -> None:
        _init_market(self, "FDMPricer")
        _set(self, "sigma", _real(self.sigma, "FDMPricer.sigma", lo=0.0))
        if self.n_space is not None:
            _set(self, "n_space", _int(self.n_space, "FDMPricer.n_space", lo=3))
        if self.n_time is not None:
            _set(self, "n_time", _int(self.n_time, "FDMPricer.n_time", lo=1))
        if self.scheme not in _FDM_SCHEMES:
            raise ValueError(f"FDMPricer.scheme must be one of {_FDM_SCHEMES}, got "
                             f"{_short(self.scheme)}")
        if not isinstance(self.rannacher, (bool, np.bool_)):
            raise ValueError(f"FDMPricer.rannacher must be a bool, got {_short(self.rannacher)}")
        _set(self, "rannacher", bool(self.rannacher))

    @property
    def model_id(self) -> str:
        return f"finite_difference:{self.scheme}"

    @property
    def deep_leg_tol(self) -> float:                                 # type: ignore[override]
        return float(DEEP_LEG_RTOL_GRID * self.spot)

    def leg_sigma(self, K: Any, *, role: str | None = None) -> Any:
        return self._flat_sigma(K, role)

    def _priced(self, K: Any, right: str, role: Any) -> tuple[Any, tuple[str, ...]]:
        right = _right(right)
        _role(role)
        Ka, scalar = _strike_input(K)
        flat = Ka.ravel()
        out = np.full(flat.shape, np.nan)
        msgs: list[str] = []
        for i, k in enumerate(flat):                      # one strike per engine call (DO-02)
            if not math.isnan(k):
                res = _fdm.price(self.spot, float(k), self.T, self.r, self.sigma, self.q, right,
                                 style="european", n_space=self.n_space, n_time=self.n_time,
                                 scheme=self.scheme, rannacher=self.rannacher)
                out[i] = _one(res.price, "finite_difference")
                _engine_messages(res.diagnostics, msgs)
        return to_output(out.reshape(Ka.shape), scalar, shape=Ka.shape), tuple(msgs)

    def pricer_spec(self) -> PricerSpec:
        params = {"n_space": self.n_space, "n_time": self.n_time, "scheme": self.scheme,
                  "rannacher": self.rannacher}
        return PricerSpec("finite_difference", {k: v for k, v in params.items()
                                                if v is not None})


# --------------------------------------------------------------------------------------------- #
# model engines
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class MertonPricer(_Adapter):
    """[M] Merton (1976) jump-diffusion legs by the Poisson series (``dlab.models.merton``);
    ``sigma`` is the DIFFUSION vol (for the T1 row: ``variance_matched_sigma``, [H]); lam, mu_j,
    delta always explicit. Labels: kind "model", measure "Q-model:merton", vol_basis
    "model:merton:sigma". Deep-leg reference: forward intrinsic (negligibility assumption)."""

    spot: float
    r: float
    q: float
    T: float
    sigma: float
    lam: float
    mu_j: float
    delta: float
    name: str = "merton"

    kind: ClassVar[str] = "model"
    measure: ClassVar[str] = "Q-model:merton"
    model_id: ClassVar[str] = "merton"
    vega_kind: ClassVar[str] = "sigma"
    vol_basis: ClassVar[str] = "model:merton:sigma"

    def __post_init__(self) -> None:
        _init_market(self, "MertonPricer")
        _set(self, "sigma", _real(self.sigma, "MertonPricer.sigma (diffusion vol)", lo=0.0))
        _set(self, "lam", _real(self.lam, "MertonPricer.lam", lo=0.0))
        _set(self, "mu_j", _real(self.mu_j, "MertonPricer.mu_j"))
        _set(self, "delta", _real(self.delta, "MertonPricer.delta", lo=0.0))

    def leg_sigma(self, K: Any, *, role: str | None = None) -> Any:
        return self._nan_sigma(K, role)

    def _priced(self, K: Any, right: str, role: Any) -> tuple[Any, tuple[str, ...]]:
        right = _right(right)
        _role(role)
        Ka, scalar = _strike_input(K)
        res = _merton.price(self.spot, _k(Ka, scalar), self.T, self.r, self.sigma, self.q,
                            right, lam=self.lam, mu_j=self.mu_j, delta=self.delta)
        return (to_output(np.asarray(res.price, dtype=np.float64).reshape(Ka.shape), scalar,
                          shape=Ka.shape), tuple(_engine_messages(res.diagnostics)))

    def pricer_spec(self) -> PricerSpec:
        return PricerSpec("merton", {"sigma": self.sigma, "lam": self.lam, "mu_j": self.mu_j,
                                     "delta": self.delta})


@dataclass(frozen=True, kw_only=True)
class HestonPricer(_Adapter):
    """[M] Heston (1993) legs by ``dlab.models.heston.price`` (keywords; adaptive,
    convergence-checked quadrature; never the legacy fixed-node rule, ERRATA DO-01, DO-14).
    Parameters are risk-neutral and uncalibrated (stated): kappa, theta, v0 > 0, xi >= 0,
    -1 < rho < 1. Labels: kind "model", measure "Q-model:heston", vega_kind "sqrt_v0" (vega per
    1.00 of sqrt(v0), not a BS-IV vega; HP-28), vol_basis "model:heston:sqrt_v0". ``feller`` =
    2 kappa theta - xi^2 (diagnostic only; the mock gives -0.1476)."""

    spot: float
    r: float
    q: float
    T: float
    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float
    name: str = "heston"

    kind: ClassVar[str] = "model"
    measure: ClassVar[str] = "Q-model:heston"
    model_id: ClassVar[str] = "heston"
    vega_kind: ClassVar[str] = "sqrt_v0"
    vol_basis: ClassVar[str] = "model:heston:sqrt_v0"

    def __post_init__(self) -> None:
        _init_market(self, "HestonPricer")
        for p in ("kappa", "theta", "v0"):
            _set(self, p, _real(getattr(self, p), f"HestonPricer.{p}", lo=0.0, lo_open=True))
        _set(self, "xi", _real(self.xi, "HestonPricer.xi", lo=0.0))
        _set(self, "rho", _real(self.rho, "HestonPricer.rho", lo=-1.0, lo_open=True, hi=1.0,
                                hi_open=True))

    @property
    def feller(self) -> float:
        """2 kappa theta - xi^2 (variance per year squared; diagnostic, not enforced)."""
        return 2.0 * self.kappa * self.theta - self.xi * self.xi

    def leg_sigma(self, K: Any, *, role: str | None = None) -> Any:
        return self._nan_sigma(K, role)

    def _priced(self, K: Any, right: str, role: Any) -> tuple[Any, tuple[str, ...]]:
        right = _right(right)
        _role(role)
        Ka, scalar = _strike_input(K)
        res = _heston.price(self.spot, _k(Ka, scalar), self.T, self.r, q=self.q, right=right,
                            kappa=self.kappa, theta=self.theta, xi=self.xi, rho=self.rho,
                            v0=self.v0)
        return (to_output(np.asarray(res.price, dtype=np.float64).reshape(Ka.shape), scalar,
                          shape=Ka.shape), tuple(_engine_messages(res.diagnostics)))

    def pricer_spec(self) -> PricerSpec:
        return PricerSpec("heston", {"kappa": self.kappa, "theta": self.theta, "xi": self.xi,
                                     "rho": self.rho, "v0": self.v0})


# --------------------------------------------------------------------------------------------- #
# Merton variance matching [H]
# --------------------------------------------------------------------------------------------- #
def variance_matched_sigma(sigma_atm: float, *, lam: float, mu_j: float, delta: float,
                           eps: float = 1e-8, allow_floor: bool = False) -> float:
    """[H] Merton diffusion vol matching the total variance of an ATM BS vol (SPEC §3.7; MC9):

        sigma_diff = sqrt(max(sigma_atm^2 - lam (mu_J^2 + delta^2), eps))

    A heuristic for a "fair" engine comparison, not a calibration. When the floor binds
    (sigma_atm^2 - lam (mu_J^2 + delta^2) < eps: the jump variance exceeds the ATM variance) it
    raises ValueError unless ``allow_floor=True``, which returns sqrt(eps): no silent floor (a
    deviation from MC9's bare max, reported in the plan). Mock: (0.16; lam .5, mu_J -.08,
    delta .15) gives 0.10559356041. Units: sigma annualized decimal, lam per year, mu_J and
    delta log-jump mean and sd, eps a variance."""
    s = _real(sigma_atm, "sigma_atm", lo=0.0)
    lam_ = _real(lam, "lam", lo=0.0)
    mu = _real(mu_j, "mu_j")
    d = _real(delta, "delta", lo=0.0)
    e = _real(eps, "eps", lo=0.0, lo_open=True)
    if not isinstance(allow_floor, (bool, np.bool_)):
        raise ValueError(f"allow_floor must be a bool, got {_short(allow_floor)}")
    v = s * s - lam_ * (mu * mu + d * d)
    if v < e:
        if not allow_floor:
            raise ValueError(
                f"variance matching floor binds: sigma_atm^2 - lam (mu_J^2 + delta^2) = {v!r} < "
                f"eps = {e!r} (the jump variance exceeds the ATM variance). Choose other jump "
                "parameters, or pass allow_floor=True to accept sigma_diff = sqrt(eps)")
        return math.sqrt(e)
    return math.sqrt(v)


# --------------------------------------------------------------------------------------------- #
# deep-leg check (S5; DO-26)
# --------------------------------------------------------------------------------------------- #
def _freeze_labels(m: Any, what: str) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(m, Mapping):
        raise ValueError(f"{what} must be a mapping field -> labels")
    out = {}
    for k, labels in m.items():
        t = tuple(labels)
        for lab in t:
            validate_measure(lab)
        out[str(k)] = t
    return MappingProxyType(out)


@dataclass(frozen=True, kw_only=True, eq=False)
class DeepLegCheck:
    """Result of the S5 deep-leg check (ERRATA DO-26); built by ``deep_leg_check``.

    strike, price (engine C(K_d)), reference ("bs_closed_form" | "forward_intrinsic"),
    reference_price, sigma_ref (sigma of the BS reference; NaN for FI), forward_intrinsic
    (S e^{-qT} - K_d e^{-rT}, always), deep_put_value (price - forward_intrinsic: genuine value,
    informational), residual (price - reference_price), tol, log_moneyness (ln(F/K_d)),
    assumption ("exact reference" | "negligible deep put"), applicable, ok, kind (None when ok,
    else "vs_reference" | "arbitrage" | "negligibility"), measures (mixed labels, contract §0.5:
    price, deep_put_value, residual -> (pricer,); reference_price -> (pricer,) for the BS
    reference, ("Q-model-free",) for FI; forward_intrinsic -> ("Q-model-free",)), units,
    diagnostics (read-only; an addition to contract §5.2, review R2-F2): ``engine_nan`` (bool:
    the deep price is NaN) and ``engine_warnings`` (tuple of str: when the price is not finite,
    the wrapped engine's own diagnostic texts, its ``warnings`` then its ``error``, for example
    the Heston quadrature non-convergence or the PDE cell-Peclet refusal; () otherwise or for a
    pricer that is not a dlab adapter). A NaN price keeps kind "vs_reference" (the contract set)
    under either reference; ``engine_nan`` and ``engine_warnings`` carry the cause.
    ``as_dict()`` gives a plain, picklable dict (for diagnostics and ``DeepLegError(check=...)``;
    ``dataclasses.asdict`` cannot copy the read-only mappings)."""

    strike: float
    price: float
    reference: str
    reference_price: float
    sigma_ref: float
    forward_intrinsic: float
    deep_put_value: float
    residual: float
    tol: float
    log_moneyness: float
    assumption: str
    applicable: bool
    ok: bool
    kind: str | None
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        for f in ("strike", "price", "reference_price", "sigma_ref", "forward_intrinsic",
                  "deep_put_value", "residual", "tol", "log_moneyness"):
            _set(self, f, float(getattr(self, f)))
        if self.reference not in DEEP_LEG_REFERENCES:
            raise ValueError(f"DeepLegCheck.reference must be one of {DEEP_LEG_REFERENCES}")
        if self.kind is not None and self.kind not in DEEP_LEG_FAILURE_KINDS:
            raise ValueError(f"DeepLegCheck.kind must be None or one of "
                             f"{DEEP_LEG_FAILURE_KINDS}")
        _set(self, "applicable", bool(self.applicable))
        _set(self, "ok", bool(self.ok))
        _set(self, "measures", _freeze_labels(self.measures, "DeepLegCheck.measures"))
        _set(self, "units", MappingProxyType(dict(self.units)))
        if not isinstance(self.diagnostics, Mapping):
            raise ValueError("DeepLegCheck.diagnostics must be a mapping")
        _set(self, "diagnostics", MappingProxyType(
            {str(k): (tuple(v) if isinstance(v, list) else v)
             for k, v in self.diagnostics.items()}))

    def as_dict(self) -> dict[str, Any]:
        """The check as a plain dict (mappings as dicts; picklable)."""
        out: dict[str, Any] = {}
        for f in dataclasses.fields(self):
            v = getattr(self, f.name)
            out[f.name] = dict(v) if isinstance(v, Mapping) else v
        return out


def deep_leg_check(pricer: PackagePricer, strike: float, *, role: str | None = "deep"
                   ) -> DeepLegCheck:
    """Check the engine's deep call C(K_d) against its S5 reference (never raises on a failed
    check: callers raise ``DeepLegError`` or flag). See the module docstring for the equations.

    reference: ``pricer.vol_basis == "bs_iv"`` -> ``dlab.greeks.bsm.price(spot, strike, T, r,
    pricer.leg_sigma(strike, role=role), q, "call")``; otherwise the forward intrinsic.
    tol = ``pricer.deep_leg_tol``. ``strike`` is one finite K_d > 0 (currency per share).
    A price that is not finite records ``diagnostics["engine_warnings"]``: a dlab adapter is
    re-run through its engine (deterministic, failure path only) to read the engine's own
    diagnostic texts; ``diagnostics["engine_nan"]`` says whether the price is NaN.
    Quote ladders (``pricer.kind == "quotes"``; Phase 6 contract QL5, ERRATA DO-26): the
    reference is always the forward intrinsic (assumption "negligible deep put"; a LadderPricer
    prices a deep leg below its lowest quoted strike at exactly that value, so the residual is 0
    by construction there). When the pricer offers ``deep_put_bounds`` and K_d <= K_min of its
    ``strike_range``, ``diagnostics["deep_put_bounds"]`` holds the arbitrage bounds (lo, hi) of
    the deep put from the quotes and ``diagnostics["bounds_exceed_tolerance"]`` is True when hi >
    DEEP_LEG_ATOL, with a recorded ``diagnostics["warnings"]`` text (record and warn, never
    refuse; otherwise the bounds are None and the flag False). Other kinds are unchanged.
    """
    if not isinstance(pricer, PackagePricer):
        raise ValueError(f"pricer must satisfy the PackagePricer protocol, got "
                         f"{_short(pricer)}")
    K = _real(strike, "strike (deep-leg K_d)", lo=0.0, lo_open=True)
    role = _role(role)
    S, r, q, T = float(pricer.spot), float(pricer.r), float(pricer.q), float(pricer.T)
    pm = validate_measure(pricer.measure)
    price = _one(pricer.price(K, "call", role=role), "pricer.price")
    engine_warnings: tuple[str, ...] = ()
    if not math.isfinite(price) and isinstance(pricer, _Adapter):
        engine_warnings = pricer._priced(K, "call", role)[1]
    diagnostics = {"engine_nan": math.isnan(price), "engine_warnings": engine_warnings}
    fi = S * math.exp(-q * T) - K * math.exp(-r * T)
    log_m = math.log(S / K) + (r - q) * T
    if pricer.kind == "quotes":                       # Phase 6 QL5: quote ladders
        reference = "forward_intrinsic"
        sig = math.nan
        ref_price = fi
        ref_label = (_MODEL_FREE,)
        bounds_fn = getattr(pricer, "deep_put_bounds", None)
        rng = getattr(pricer, "strike_range", None)
        bounds = None
        if callable(bounds_fn) and rng is not None and K <= float(rng[0]):
            lo_b, hi_b = bounds_fn(K)
            bounds = (float(lo_b), float(hi_b))
        exceed = bounds is not None and bounds[1] > DEEP_LEG_ATOL
        diagnostics["deep_put_bounds"] = bounds
        diagnostics["bounds_exceed_tolerance"] = bool(exceed)
        diagnostics["warnings"] = ((
            f"deep put bounds from the quotes [{bounds[0]:.6g}, {bounds[1]:.6g}] at K_d = "
            f"{K:.10g}: the upper bound exceeds DEEP_LEG_ATOL = {DEEP_LEG_ATOL:g}, so the "
            "forward-intrinsic deep leg (negligible deep put) is an assumption the ladder does "
            "not confirm (ERRATA DO-26)",) if exceed else ())
    elif pricer.vol_basis == "bs_iv":
        reference = "bs_closed_form"
        sig = _one(pricer.leg_sigma(K, role=role), "pricer.leg_sigma")
        ref_price = _one(_bsm.price(S, K, T, r, sig, q, "call").price, "bsm.price")
        ref_label: tuple[str, ...] = (pm,)
    else:
        reference = "forward_intrinsic"
        sig = math.nan
        ref_price = fi
        ref_label = (_MODEL_FREE,)
    residual = price - ref_price
    tol = float(pricer.deep_leg_tol)
    applicable = log_m >= DEEP_LEG_MIN_LOG_MONEYNESS
    finite = math.isfinite(residual)
    ok = finite and (not applicable or abs(residual) <= tol)
    if ok:
        kind = None
    elif reference == "bs_closed_form" or not finite:
        kind = "vs_reference"
    else:
        kind = "arbitrage" if residual < 0.0 else "negligibility"
    price_u = UNITS["price"]
    units = {"strike": UNITS["strike"], "price": price_u + " (engine deep call)",
             "reference_price": price_u, "sigma_ref": UNITS["vol"],
             "forward_intrinsic": price_u + " (S e^{-qT} - K e^{-rT})",
             "deep_put_value": price_u + " (C(K_d) - forward intrinsic)",
             "residual": UNITS["residual"] + " (price - reference_price)",
             "tol": UNITS["residual"], "log_moneyness": UNITS["log_moneyness"],
             "applicable": "bool: log_moneyness >= DEEP_LEG_MIN_LOG_MONEYNESS",
             "ok": "bool: not applicable or |residual| <= tol (NaN residual: False)",
             "diagnostics": ("engine_nan: bool (the engine deep call is NaN); engine_warnings: "
                             "tuple of str (the wrapped engine's warnings and error texts when "
                             "the price is not finite)")}
    if pricer.kind == "quotes":
        units["diagnostics"] += ("; deep_put_bounds: (lo, hi) currency per share or None; "
                                 "bounds_exceed_tolerance: bool (hi > DEEP_LEG_ATOL); warnings: "
                                 "tuple of str")
    measures = {"price": (pm,), "reference_price": ref_label,
                "forward_intrinsic": (_MODEL_FREE,), "deep_put_value": (pm,), "residual": (pm,)}
    return DeepLegCheck(strike=K, price=price, reference=reference, reference_price=ref_price,
                        sigma_ref=sig, forward_intrinsic=fi, deep_put_value=price - fi,
                        residual=residual, tol=tol, log_moneyness=log_m,
                        assumption=DEEP_LEG_ASSUMPTIONS[reference], applicable=applicable, ok=ok,
                        kind=kind, measures=measures, units=units, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# implied smiles
# --------------------------------------------------------------------------------------------- #
def _ro(a: Any, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, kw_only=True, eq=False)
class SmileResult:
    """BS implied vols of a pricer's call prices (F2, F6): strikes (n,), ratios (n,) = K / spot,
    prices (n,) per share, iv (n,) (NaN where the code is not "ok"), codes (n,) (the
    ``implied_vol`` codes), measure (the pricer's: an IV inverted from a model price inherits its
    label, ERRATA GP-27), units. Arrays are read-only copies."""

    strikes: np.ndarray
    ratios: np.ndarray
    prices: np.ndarray
    iv: np.ndarray
    codes: np.ndarray
    measure: str
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        for f in ("strikes", "ratios", "prices", "iv"):
            _set(self, f, _ro(getattr(self, f)))
        _set(self, "codes", _ro(self.codes, dtype=str))
        _set(self, "measure", validate_measure(self.measure))
        _set(self, "units", MappingProxyType(dict(self.units)))


def implied_smile(pricer: PackagePricer, strikes: Any) -> SmileResult:
    """Price calls (role None) at ``strikes`` (scalar or one-dimensional, currency per share) and
    invert them with ``implied_vol(..., return_info=True)`` (unpacked and reshaped: implied_vol is
    not R1). iv is NaN wherever the code is not "ok"."""
    if not isinstance(pricer, PackagePricer):
        raise ValueError(f"pricer must satisfy the PackagePricer protocol, got "
                         f"{_short(pricer)}")
    Ka = as_float_array(strikes, "strikes")
    if Ka.ndim > 1:
        raise ValueError(f"strikes must be a scalar or one-dimensional, got shape {Ka.shape}")
    K = np.array(Ka, dtype=np.float64).reshape(-1)
    n = K.size
    prices = np.asarray(pricer.price(K, "call"), dtype=np.float64).reshape(n)
    iv, info = implied_vol(prices, pricer.spot, K, pricer.T, pricer.r, pricer.q, "call",
                           return_info=True)
    iv = np.asarray(iv, dtype=np.float64).reshape(n)
    codes = np.asarray(info["code"]).reshape(n)
    iv = np.where(codes == "ok", iv, np.nan)
    units = {"strikes": UNITS["strike"], "ratios": "strike / pricer spot (dimensionless)",
             "prices": UNITS["price"] + " (calls)", "iv": UNITS["iv"],
             "codes": "dlab.vol.implied.implied_vol status code (str); iv is NaN unless 'ok'"}
    return SmileResult(strikes=K, ratios=K / float(pricer.spot), prices=prices, iv=iv,
                       codes=codes, measure=pricer.measure, units=units)
