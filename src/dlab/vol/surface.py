"""Implied-volatility surface from an option-chain snapshot [M] (catalog HP.C06).

Purpose
    Turn one ``OptionChainSnapshot`` into an arbitrage-checked implied-volatility surface: per expiry a
    forward and discount factor, out-of-the-money (OTM) node implied vols from an exact forward-space
    Black-76 inversion, node weights, a declared interpolant of total variance w(k) in log-moneyness
    k = ln(K/F), linear-in-w time interpolation, and an arbitrage report. The surface answers
    ``iv(K, tau)``, ``total_variance(k, tau)``, ``forward(tau)``, ``discount_factor(tau)`` and feeds the
    calibration harness (``QuoteSet.from_surface``), the calibrated-surface adapter and the MFIV
    quadrature cross-check (``otm_price``).

Normative build order (contract SF2; the ``mfiv_term_structure`` precedent, ERRATA HP-09)
    1. American snapshot -> ValueError naming ``style`` unless ``allow_american=True`` (surface flag
       ``american_quotes_european_surface``: parity is only an inequality for American options).
    2. ``snapshot.filter_quotes(**filters)`` (the ``filter_quotes`` defaults when ``filters`` is None).
    3. Forward F and discount factor DF per expiry (below). A fit that is not "ok" gives the slice status
       ``forward_unavailable`` and NaN; the forward never falls back silently.
    4. OTM selection and IV inversion; 5. weights; 6. interpolant and the arbitrage report.

Equations
    Parity (European put-call parity, carry inside F, ERRATA ME-15): C - P = DF (F - K).
      * ``forward="parity"``, ``parity_weighting="ols"``: ``snapshot.parity_forward(mask=keep)`` (OLS on
        centred strikes; the one parity code path shared with MFIV).
      * ``parity_weighting="wls_spread"`` [X]: weights v_i = 1/(h_C^2 + h_P^2), h the half spread; with
        an unknown DF (``discount="parity"``) a weighted LS of y = C - P on centred strikes; with a known
        DF (snapshot or curve) F = sum v_i [(C_i - P_i)/DF + K_i] / sum v_i. With a curve and OLS the
        known-DF variant uses equal weights. A pair without a finite weight (a locked quote, bid == ask
        on both legs, or a missing spread) is excluded and counted in ``parity["n_pairs_dropped_spread"]``
        (fewer than two usable pairs -> ``forward_unavailable``); only a snapshot where no used pair
        carries a spread raises (naming parity_weighting). The HP §6 A3 ATM-window regression is not
        adopted (ERRATA HP-31).
      * ``forward="snapshot"``: ``snapshot.forward()`` (F if supplied, else S e^{(r - q) tau}, VS-23);
        a float F is accepted for a single-expiry snapshot only.
      * ``discount="snapshot"``: DF = e^{-r tau}; ``"parity"``: the fit's DF; a ``DiscountCurve``:
        DF = curve.df(tau), labelled ``discount_measure`` (default "Q").
    OTM selection: the put for K < F, the call for K >= F. A strike without its OTM quote is skipped and
    counted; it is never filled from the ITM leg through parity.
    Forward-space inversion (SF4; the ``measures._edge_iv`` mapping, exact Black-76 in spot form):
        sigma = implied_vol(mid, S' = F DF, K, tau, r' = -ln(DF)/tau, q' = 0, right)
    Codes in ``NON_NODE_CODES`` are not nodes; ``low_vega`` nodes stay with ``use_in_fit=False``.
    Black vega per 1.00 sigma (PV): vega = DF F phi(d1) sqrt(tau). IV half spread = (ask - bid)/(2 vega).
    Weights: "vega" w_i = vega_i / sum vega; "unit" 1/n; "spread" proportional to 1/h_iv^2, normalized.
    Strike interpolation (SF6): an interpolant of w(k) = sigma^2 tau per slice ("pchip" default,
    natural "cubic", "linear"); nodes reproduced exactly. Outside [k_1, k_n]: ValueError naming K (or k)
    with the range unless ``extrapolation="flat"`` (w = iv_edge^2 tau; label "Q-model:flat_wing").
    Time interpolation (SF7; the formula of ``measures.interpolate_total_variance``), at fixed k:
        w(k, t) = a1 w_1(k) + (1 - a1) w_2(k),   a1 = (t_2 - t)/(t_2 - t_1)
    F(t) and DF(t) log-linear in t between slice values (constant carry and rate on the segment). A query
    within 1e-12 max(1, tau_i) of a slice snaps to it. Outside [tau_1, tau_N] a ValueError naming tau,
    unless ``time_extrapolation="flat"``: constant IV of the edge slice, w = w_edge(k) t / t_edge, with F
    and DF extended at the end segment's carry and rate (a single slice uses the segment from (0, S, 1)).
    Arbitrage report (SF8), per "ok" slice: (a) the node battery ``diagnostics.check_chain`` on the
    slice's filtered quotes at the slice's own DF and q_tau = r_tau - ln(F/S)/tau (r_tau = -ln(DF)/tau),
    market tolerance policy, findings "node:<check_id>"; (b) Durrleman
        g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2
    on ``check_points`` points uniform in k (extended by 4 iv_edge sqrt(tau) beyond each edge under flat
    extrapolation), finding "butterfly_durrleman" where g < -1e-8, and also (detail "non-positive total
    variance") where the interpolant itself has w <= 0 (a natural-cubic undershoot between steep nodes: g
    is undefined there, ``min_g`` is NaN, ``diagnostics["n_nonpositive_w"]`` counts the points and
    ``iv`` returns NaN with info code "nonpositive_total_variance"); (c) the undiscounted Black call on the
    same grid, non-uniform three-point second difference in K < -1e-8/F -> "butterfly_price"; across
    consecutive "ok" slices (d) w_{i+1}(k) - w_i(k) < -tol(k) on the common k range -> "calendar", with
    tol(k) = max(1e-10, b_i(k) + b_{i+1}(k)), b = 2 iv h_iv tau the node w half-band interpolated
    linearly in k (0 where spreads are absent); (e) Lee: the asymptotic wing slope of an extrapolated
    wing must be <= 2 (the flat wing has slope 0). Contiguous runs of flagged grid points form one
    finding (at the worst point; the run is in ``detail``).

Units
    K, F, prices: currency per share. tau: years ACT/365F. iv: decimal annualized vol. w: decimal^2
    (sigma^2 tau, unannualized). k: ln(K/F). vega: PV currency per share per 1.00 sigma. Skew dsigma/dlnK:
    decimal vol per unit log-strike; beta: decimal vol per unit log-return of spot.

Measures (contract §0.5)
    Node K, iv, w, vega, iv_half_spread: "traded". F, DF: "Q-model-free" when parity-fitted, "Q" when
    taken from the snapshot's r, q (or a caller's float F), the ``discount_measure`` of a curve DF.
    Interpolated query values "Q-model-free" (model_id ``vol_surface:<interpolation>``); extrapolated
    values "Q-model:flat_wing". ``iv(..., return_info=True)`` reports the label per cell ("traded" only
    exactly at a node strike of a slice tau).

Return shapes
    ``iv``, ``total_variance``, ``forward``, ``discount_factor``, ``SurfaceSlice.w_at``,
    ``OTMPrice.__call__``, ``durrleman_g``, ``lee_slope_ok`` and ``smile_dynamics_beta`` follow R1
    (all-0-d input -> Python float / bool; ndim >= 1 -> array of the broadcast shape). ``build_surface``
    and ``skew_spot_vol_beta`` return result objects (outside R1) holding read-only arrays.

Sources: SPEC_heston_pq_box_rates §5 (vol/surface.py), §6 A3; SPEC_DERIVATIVES_LAB §3.9 (wing-arbitrage
    guard); catalog HP.C06; IMPLEMENTATION_PLAN §2.2, §2.4, §4 Phase 7, §7; Phase 7 contract §0.3
    SF1-SF11, CH9, §2; docs/conventions.md §1, §4, §5; ERRATA HP-09, HP-31, VS-18, VS-23, ME-15, MS-12,
    BS-10, DO-20, DO-28, GV-15, GV-30. Gatheral & Jacquier (2014) for the Durrleman condition; Lee (2004)
    for the wing-slope bound.

Limitations
    * Proportional carry only: discrete dividends are out of scope (the parity forward absorbs them per
      expiry, but the time interpolation of F is log-linear).
    * Expiries are grouped by exact tau equality (the schemas rule).
    * The arbitrage checks are discrete (``check_points`` grid); a violation narrower than the grid step
      can be missed. Static arbitrage is flagged, never repaired. PCHIP's w'' jumps at the nodes and
      check points can coincide with nodes, so the reported ``min_g`` there depends on which side
      roundoff in k selects (SF-G6 pchip: 0.1735 vs 0.1958 for node k differing by 1e-16); the
      findings (g < -1e-8) are unaffected in the tested cases.
    * The surface-level node count ``diagnostics["n_nodes"]`` counts nodes of "ok" slices only; rows of a
      ``too_few_nodes`` slice are counted under ``slice_too_few_nodes`` (the slice keeps its node arrays).
    * The flat wing [H] and flat time extrapolation [H] are conventions, not market information.
    * ``smile_dynamics_beta``'s sticky-local-vol rule is a short-tau rule of thumb [H].
"""
from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.special import ndtr

from .._util.arrays import all_scalar, as_real_array
from ..core.curves import DiscountCurve
from ..core.result import validate_measure
from ..data.schemas import FILTER_RULES, OptionChainSnapshot
from .implied import implied_vol

__all__ = [
    "build_surface", "snapshot_content_id", "SurfaceSlice", "VolSurface", "ArbitrageFinding",
    "ArbitrageReport", "SurfaceArbitrageError", "OTMPrice", "SkewBeta", "durrleman_g", "lee_slope_ok",
    "smile_dynamics_beta", "skew_spot_vol_beta",
    "INTERPOLATIONS", "EXTRAPOLATIONS", "FORWARD_SOURCES", "PARITY_WEIGHTINGS", "DISCOUNT_SOURCES",
    "WEIGHT_KINDS", "ARBITRAGE_POLICIES", "SLICE_STATUS", "NON_NODE_CODES", "SMILE_DYNAMICS",
    "FLAT_WING_LABEL", "MIN_NODES_DEFAULT", "CHECK_POINTS_DEFAULT",
]

INTERPOLATIONS = ("pchip", "cubic", "linear")
EXTRAPOLATIONS = (None, "flat")
FORWARD_SOURCES = ("parity", "snapshot")
PARITY_WEIGHTINGS = ("ols", "wls_spread")
DISCOUNT_SOURCES = ("snapshot", "parity", "curve")
WEIGHT_KINDS = ("vega", "unit", "spread")
ARBITRAGE_POLICIES = ("flag", "raise")
SLICE_STATUS = ("ok", "no_quotes", "forward_unavailable", "too_few_nodes")
NON_NODE_CODES = ("below_lower_bound", "above_upper_bound", "near_upper_bound", "at_lower_bound",
                  "no_convergence", "expired", "nan_input", "overflow")
SMILE_DYNAMICS = ("sticky_strike", "sticky_moneyness", "sticky_local_vol")
FLAT_WING_LABEL = "Q-model:flat_wing"
MIN_NODES_DEFAULT = 3
CHECK_POINTS_DEFAULT = 401

#: SF8 (b) / (c) / (d) tolerances
_G_TOL = 1e-8
_PRICE_TOL = 1e-8
_CAL_TOL = 1e-10
#: SF7 snap tolerance (relative to max(1, tau_i))
_SNAP = 1e-12
#: SF8 (b): flat-wing check-grid extension in units of iv_edge sqrt(tau)
_WING_SD = 4.0
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_FILTER_KEYS = ("drop_missing", "drop_zero_bid", "drop_crossed", "max_rel_spread", "min_price",
                "drop_mid_outside")
_TRADED = "traded"
_MODEL_FREE = "Q-model-free"

_UNITS_SLICE = MappingProxyType({
    "tau": "years (ACT/365F)", "F": "currency per share", "DF": "dimensionless",
    "K": "currency per share", "k": "ln(K/F), dimensionless", "iv": "decimal annualized vol",
    "w": "decimal^2 (sigma^2 tau, unannualized total variance)",
    "vega": "PV currency per share per 1.00 sigma (Black-76)", "weight": "dimensionless (sums to 1)",
    "iv_half_spread": "decimal annualized vol (linearized (ask - bid)/(2 vega))",
    "row": "index (row of the input snapshot)", "k_range": "ln(K/F), dimensionless (node range)",
})


# =========================================================================================== helpers
def _freeze(v: Any) -> Any:
    """Read-only deep copy: mappings -> MappingProxyType, lists -> tuples, arrays -> read-only copies."""
    if isinstance(v, Mapping):
        return MappingProxyType({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, np.ndarray):
        return _ro(v)
    return v


def _ro(a: Any, dtype: Any = None) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _set(obj: Any, **kw: Any) -> None:
    for k, v in kw.items():
        object.__setattr__(obj, k, v)


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _choice(value: Any, allowed: tuple, name: str) -> Any:
    if isinstance(value, str) or value is None:
        if value in allowed:
            return value
    raise ValueError(f"{name} must be one of {allowed}, got {_short(value)}")


def _int_arg(value: Any, name: str, lower: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {lower}, got {_short(value)}")
    if int(value) < lower:
        raise ValueError(f"{name} must be an integer >= {lower}, got {int(value)}")
    return int(value)


def _black_undiscounted_call(F: float, K: np.ndarray, tau: float, sigma: np.ndarray) -> np.ndarray:
    s = sigma * math.sqrt(tau)
    with np.errstate(all="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
    return F * ndtr(d1) - K * ndtr(d1 - s)


def _black_vega(F: float, DF: float, K: np.ndarray, tau: float, sigma: np.ndarray) -> np.ndarray:
    """Black-76 vega per 1.00 sigma (present value): DF F phi(d1) sqrt(tau)."""
    s = sigma * math.sqrt(tau)
    with np.errstate(all="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
        return DF * F * np.exp(-0.5 * d1 * d1) / _SQRT_2PI * math.sqrt(tau)


def _second_difference(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-uniform three-point second difference at the interior points x[1:-1]."""
    xm, x0, xp = x[:-2], x[1:-1], x[2:]
    return 2.0 * (y[2:] * (x0 - xm) - y[1:-1] * (xp - xm) + y[:-2] * (xp - x0)) / (
        (xp - xm) * (xp - x0) * (x0 - xm))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Inclusive (start, end) index pairs of the contiguous True runs of a 1-D bool array."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[breaks + 1]))
    ends = np.concatenate((idx[breaks], [idx[-1]]))
    return [(int(a), int(b)) for a, b in zip(starts, ends)]


class _Linear:
    """Piecewise-linear w(k): right-segment slope at a node (the last segment's at the right end);
    second derivative 0."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x, self.y = x, y
        self.slopes = np.diff(y) / np.diff(x)

    def __call__(self, q: np.ndarray, nu: int = 0) -> np.ndarray:
        q = np.asarray(q, float)
        if nu == 0:
            return np.interp(q, self.x, self.y)
        j = np.clip(np.searchsorted(self.x, q, side="right") - 1, 0, self.slopes.size - 1)
        return self.slopes[j] if nu == 1 else np.zeros_like(q)


def _make_interpolant(kind: str, k: np.ndarray, w: np.ndarray) -> Callable[..., np.ndarray]:
    if kind == "pchip":
        return PchipInterpolator(k, w, extrapolate=False)
    if kind == "cubic":
        return CubicSpline(k, w, bc_type="natural", extrapolate=False)
    return _Linear(k, w)


# =========================================================================================== snapshot id
def snapshot_content_id(snapshot: OptionChainSnapshot) -> str:
    """Content id of a snapshot: ``"sha256:"`` + the first 16 hex digits of SHA-256 over canonical bytes
    (contract CH9; the one definition, imported by ``dlab.calibration``).

    Canonical bytes, in order: a version tag; ``asof`` as ``datetime64[us]`` ISO text; ``underlying``,
    ``style`` (UTF-8, length-prefixed) and ``right`` per row (fixed width 4); then little-endian float64
    bytes of S, multiplier and, per row, tau, K, bid, ask, mid, r, q, F (an absent F hashed as NaN).
    Every NaN is canonicalized to the bit pattern of ``np.float64("nan")`` and -0.0 to 0.0, so equal
    values hash equal however their NaNs were produced. Row order matters (order-sensitive).
    """
    if not isinstance(snapshot, OptionChainSnapshot):
        raise ValueError(f"snapshot must be an OptionChainSnapshot, got {type(snapshot).__name__}")
    n = snapshot.n
    h = hashlib.sha256()

    def text(s: str) -> None:
        b = s.encode("utf-8")
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)

    def floats(a: Any) -> None:
        x = np.array(a, dtype=np.float64, copy=True).reshape(-1)
        x[np.isnan(x)] = np.float64("nan")
        x[x == 0.0] = 0.0
        h.update(x.astype("<f8").tobytes())

    text("dlab.vol.surface.snapshot_content_id:v1")
    text(str(np.datetime_as_string(np.datetime64(snapshot.asof, "us"), unit="us")))
    text(snapshot.underlying)
    text(snapshot.style)
    h.update(n.to_bytes(8, "little"))
    h.update("".join(f"{str(r):<4}" for r in snapshot.right.tolist()).encode("utf-8"))
    floats([snapshot.S, snapshot.multiplier])
    F = np.full(n, np.nan) if snapshot.F is None else snapshot.F
    for col in (snapshot.tau, snapshot.K, snapshot.bid, snapshot.ask, snapshot.mid, snapshot.r,
                snapshot.q, F):
        floats(col)
    return "sha256:" + h.hexdigest()[:16]


# =========================================================================================== results
@dataclass(frozen=True, kw_only=True, eq=False)
class ArbitrageFinding:
    """One static-arbitrage finding (SF8). ``check``: "node:<check_id>" | "butterfly_durrleman" |
    "butterfly_price" | "calendar" | "lee"; ``slices``: the slice index (or the pair); ``k``: the
    log-moneyness of the (worst) violation; ``magnitude`` > 0 the violation size; ``tol`` the tolerance
    used (units per check in ``detail``)."""

    check: str
    slices: tuple[int, ...]
    k: float
    magnitude: float
    tol: float
    detail: str

    def __post_init__(self) -> None:
        _set(self, slices=tuple(int(i) for i in self.slices), k=float(self.k),
             magnitude=float(self.magnitude), tol=float(self.tol))


@dataclass(frozen=True, kw_only=True, eq=False)
class ArbitrageReport:
    """SF8 arbitrage report: findings, the checks run, ``passed`` (no findings), the policy, the minimum
    Durrleman g per slice index, labels (node findings "traded"; interpolant / calendar findings
    "Q-model-free") and diagnostics."""

    findings: tuple[ArbitrageFinding, ...]
    checks_run: tuple[str, ...]
    passed: bool
    policy: str
    min_g: Mapping[int, float]
    measures: Mapping[str, tuple[str, ...]]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        _set(self, findings=tuple(self.findings), checks_run=tuple(self.checks_run),
             passed=bool(self.passed), min_g=_freeze(dict(self.min_g)),
             measures=_freeze(dict(self.measures)), diagnostics=_freeze(dict(self.diagnostics)))


class SurfaceArbitrageError(ValueError):
    """Raised by ``build_surface(..., arbitrage="raise")`` when the SF8 report has findings; carries the
    report as ``.report``."""

    def __init__(self, message: str, report: ArbitrageReport) -> None:
        super().__init__(message)
        self.report = report


@dataclass(frozen=True, kw_only=True, eq=False)
class SurfaceSlice:
    """One expiry of a ``VolSurface`` (see the module docstring for the build rules).

    Node arrays (sorted by K; one node per strike, the OTM leg): ``K``, ``k`` = ln(K/F), ``iv``, ``w`` =
    iv^2 tau, ``vega`` (PV per 1.00 sigma), ``weight``, ``iv_half_spread``, ``right``, ``code`` (the
    ``implied_vol`` code: "ok" or "low_vega"), ``row`` (snapshot row index), ``use_in_fit``.
    ``parity``: F, DF, se_F, n_pairs, resid_sd, r_implied, status, method. ``k_range``: (k_1, k_n).
    ``w_at(k, derivative=0)`` evaluates the interpolant (R1) under the surface's strike-extrapolation rule.
    """

    tau: float
    status: str
    F: float
    DF: float
    forward_source: str
    discount_source: str
    parity: Mapping[str, Any]
    K: np.ndarray
    k: np.ndarray
    iv: np.ndarray
    w: np.ndarray
    vega: np.ndarray
    weight: np.ndarray
    iv_half_spread: np.ndarray
    right: np.ndarray
    code: np.ndarray
    row: np.ndarray
    use_in_fit: np.ndarray
    interpolation: str
    k_range: tuple[float, float]
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    _interp: Any = field(init=False, repr=False, default=None)
    _extrapolation: Any = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        if self.status not in SLICE_STATUS:
            raise ValueError(f"status must be one of {SLICE_STATUS}, got {_short(self.status)}")
        if self.interpolation not in INTERPOLATIONS:
            raise ValueError(f"interpolation must be one of {INTERPOLATIONS}, got "
                             f"{_short(self.interpolation)}")
        arrays = {n: _ro(getattr(self, n), float) for n in
                  ("K", "k", "iv", "w", "vega", "weight", "iv_half_spread")}
        _set(self, tau=float(self.tau), F=float(self.F), DF=float(self.DF), **arrays,
             right=_ro(self.right, "<U4"), code=_ro(self.code, "<U20"), row=_ro(self.row, np.intp),
             use_in_fit=_ro(self.use_in_fit, bool),
             k_range=(float(self.k_range[0]), float(self.k_range[1])),
             parity=_freeze(dict(self.parity)), measures=_freeze(dict(self.measures)),
             units=_freeze(dict(self.units)), diagnostics=_freeze(dict(self.diagnostics)))
        if self.status == "ok":
            _set(self, _interp=_make_interpolant(self.interpolation, self.k, self.w))

    # ------------------------------------------------------------------ evaluation
    def _require_ok(self) -> None:
        if self.status != "ok" or self._interp is None:
            raise ValueError(f"tau={self.tau!r}: the slice has status {self.status!r} and no "
                             "interpolant")

    def _w_eval(self, k: np.ndarray, derivative: int, *, name: str, K_scale: float | None
                ) -> tuple[np.ndarray, np.ndarray]:
        """w (or a derivative) at finite-or-NaN k; returns (values, extrapolated mask). Raises naming
        ``name`` for a query outside [k_1, k_n] without extrapolation (range in K when K_scale)."""
        self._require_ok()
        k1, kn = self.k_range
        with np.errstate(invalid="ignore"):
            below, above = k < k1, k > kn
        outside = below | above
        if outside.any() and self._extrapolation is None:
            bad = float(k[outside].reshape(-1)[0])
            if K_scale is not None:
                raise ValueError(f"{name}={K_scale * math.exp(bad)!r} is outside the slice's strike "
                                 f"range [K_min, K_max] = [{K_scale * math.exp(k1)!r}, "
                                 f"{K_scale * math.exp(kn)!r}] at tau={self.tau!r} (extrapolation=None;"
                                 " pass extrapolation='flat' for the flat wing)")
            raise ValueError(f"{name}={bad!r} is outside the slice's log-moneyness range [{k1!r}, "
                             f"{kn!r}] at tau={self.tau!r} (extrapolation=None)")
        inside = np.isfinite(k) & ~outside
        out = np.full(k.shape, np.nan)
        if inside.any():
            out[inside] = np.asarray(self._interp(k[inside], derivative), float)
        if outside.any():
            if derivative == 0:
                out[below] = self.w[0]
                out[above] = self.w[-1]
            else:
                out[outside] = 0.0
        return out, outside

    def w_at(self, k: Any, *, derivative: int = 0) -> float | np.ndarray:
        """Interpolated total variance w(k) (``derivative`` 0) or its first / second k-derivative (R1).
        Outside [k_1, k_n]: ValueError naming k (extrapolation None) or the flat wing (w = w_edge,
        derivatives 0). Raises for a slice whose status is not "ok"."""
        if derivative not in (0, 1, 2) or isinstance(derivative, bool):
            raise ValueError(f"derivative must be 0, 1 or 2, got {_short(derivative)}")
        ka = as_real_array(k, "k")
        if np.isinf(ka).any():
            raise ValueError("k must be finite or NaN, got inf")
        out, _ = self._w_eval(ka, derivative, name="k", K_scale=None)
        return float(out) if all_scalar(k) else out


@dataclass(frozen=True, kw_only=True, eq=False)
class OTMPrice:
    """Callable K -> present-value Black-76 OTM price at sigma(K) of one surface slice (the put for
    K < F, the call for K >= F) [X], for ``measures.log_contract_variance`` (SF11). R1 over K."""

    tau: float
    F: float
    DF: float
    measure: str
    _slice: Any = field(repr=False, default=None)

    def __post_init__(self) -> None:
        _set(self, tau=float(self.tau), F=float(self.F), DF=float(self.DF),
             measure=validate_measure(self.measure))

    def __call__(self, K: Any) -> float | np.ndarray:
        from ..greeks.bsm import black76

        Ka = as_real_array(K, "K")
        if np.isinf(Ka).any():
            raise ValueError("K must be finite or NaN, got inf")
        with np.errstate(invalid="ignore"):
            if np.any(Ka <= 0.0):
                raise ValueError("K must be > 0")
        sl = self._slice
        with np.errstate(divide="ignore", invalid="ignore"):
            k = np.log(Ka / self.F)
        w, _ = sl._w_eval(np.asarray(k, float), 0, name="K", K_scale=self.F)
        with np.errstate(invalid="ignore"):          # w <= 0 (interpolant undershoot) -> NaN price
            sigma = np.sqrt(np.where(w > 0.0, w, np.nan) / self.tau)
        r = -math.log(self.DF) / self.tau
        out = np.full(Ka.shape, np.nan)
        for right, m in (("put", Ka < self.F), ("call", Ka >= self.F)):
            m = m & np.isfinite(sigma)
            if m.any():
                out[m] = np.asarray(black76(self.F, Ka[m], self.tau, r, sigma[m], right).price,
                                    float).reshape(-1)
        return float(out) if all_scalar(K) else out


@dataclass(frozen=True, kw_only=True, eq=False)
class SkewBeta:
    """Skew-implied spot-vol beta (SF10, ERRATA GV-30): skew = dsigma/dlnK at K from the slice
    interpolant, beta = ``smile_dynamics_beta(skew, rule)``."""

    rule: str
    tau: float
    K: float
    k: float
    skew: float
    beta: float
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        _set(self, tau=float(self.tau), K=float(self.K), k=float(self.k), skew=float(self.skew),
             beta=float(self.beta), measures=_freeze(dict(self.measures)),
             units=_freeze(dict(self.units)))


@dataclass(frozen=True, kw_only=True, eq=False)
class VolSurface:
    """Implied-volatility surface (module docstring). ``slices``: every expiry sorted by tau (failed ones
    keep their status); ``taus``: the "ok" slices' tau. Queries follow SF6, SF7 and SF9."""

    asof: np.datetime64
    underlying: str
    S: float
    snapshot_id: str
    slices: tuple[SurfaceSlice, ...]
    interpolation: str
    extrapolation: str | None
    time_extrapolation: str | None
    weights: str
    arbitrage: ArbitrageReport
    flags: tuple[str, ...]
    measures: Mapping[str, tuple[str, ...]]
    model_id: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    taus: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        slices = tuple(self.slices)
        ok = [s for s in slices if s.status == "ok"]
        _set(self, S=float(self.S), slices=slices, flags=tuple(self.flags),
             taus=_ro([s.tau for s in ok], float), measures=_freeze(dict(self.measures)),
             units=_freeze(dict(self.units)), diagnostics=_freeze(dict(self.diagnostics)))
        _set(self, _ok=tuple(ok))

    # ------------------------------------------------------------------ slice lookup
    def _match(self, t: float) -> SurfaceSlice | None:
        for s in self.slices:
            if abs(t - s.tau) <= _SNAP * max(1.0, s.tau):
                return s
        return None

    def slice_at(self, tau: Any) -> SurfaceSlice:
        """The slice at an exact tau (within 1e-12 max(1, tau_i)), any status; else ValueError naming
        tau."""
        t = _scalar_tau(tau)
        s = self._match(t)
        if s is None:
            raise ValueError(f"tau={t!r} is not a slice of the surface (slice taus "
                             f"{[s.tau for s in self.slices]})")
        return s

    def _locate(self, t: float) -> tuple[str, tuple[int, ...]]:
        """("exact", (i,)) | ("between", (i, j)) | ("below", (0, 1?)) | ("above", (n-2?, n-1)) over the
        "ok" slices; raises naming tau for a failed slice or outside without time extrapolation."""
        s = self._match(t)
        ok = self._ok
        if s is not None:
            if s.status != "ok":
                raise ValueError(f"tau={t!r} is the expiry of a slice with status {s.status!r}: "
                                 "it cannot be queried")
            return "exact", (ok.index(s),)
        if not ok:
            raise ValueError(f"tau={t!r}: the surface has no 'ok' slice")
        taus = [x.tau for x in ok]
        if taus[0] < t < taus[-1]:
            j = int(np.searchsorted(np.asarray(taus), t))
            return "between", (j - 1, j)
        if self.time_extrapolation is None:
            raise ValueError(f"tau={t!r} is outside the surface's expiries [{taus[0]!r}, "
                             f"{taus[-1]!r}] (time_extrapolation=None; pass time_extrapolation='flat'"
                             " for the constant-IV rule)")
        if t < taus[0]:
            return "below", ((0, 1) if len(ok) > 1 else (0,))
        return "above", ((len(ok) - 2, len(ok) - 1) if len(ok) > 1 else (len(ok) - 1,))

    def _segment(self, kind: str, idx: tuple[int, ...]) -> tuple[float, float, float, float, float,
                                                                 float]:
        """(t1, F1, DF1, t2, F2, DF2) of the segment used for log-linear F / DF."""
        ok = self._ok
        if len(idx) == 2:
            a, b = ok[idx[0]], ok[idx[1]]
            return a.tau, a.F, a.DF, b.tau, b.F, b.DF
        s = ok[idx[0]]
        return 0.0, self.S, 1.0, s.tau, s.F, s.DF

    def _fwd_df(self, t: float) -> tuple[float, float]:
        kind, idx = self._locate(t)
        if kind == "exact":
            s = self._ok[idx[0]]
            return s.F, s.DF
        t1, F1, D1, t2, F2, D2 = self._segment(kind, idx)
        a = (t - t1) / (t2 - t1)
        return F1 * (F2 / F1) ** a, D1 * (D2 / D1) ** a

    # ------------------------------------------------------------------ queries
    def _query(self, x: Any, tau: Any, *, strike: bool) -> tuple[Any, dict[str, Any], bool]:
        name = "K" if strike else "k"
        xa = as_real_array(x, name)
        ta = as_real_array(tau, "tau")
        if np.isinf(xa).any():
            raise ValueError(f"{name} must be finite or NaN, got inf")
        if np.isinf(ta).any():
            raise ValueError("tau must be finite or NaN, got inf")
        with np.errstate(invalid="ignore"):
            if strike and np.any(xa <= 0.0):
                raise ValueError("K must be > 0")
            if np.any(ta <= 0.0):
                raise ValueError("tau must be > 0 (years)")
        scalar = all_scalar(x, tau)
        xb, tb = np.broadcast_arrays(xa, ta)
        shape = xb.shape
        xf, tf = xb.reshape(-1), tb.reshape(-1)
        w = np.full(xf.size, np.nan)
        measure = np.full(xf.size, "", dtype=object)
        extrap = np.zeros(xf.size, dtype=bool)
        lo = np.full(xf.size, -1, dtype=np.intp)
        hi = np.full(xf.size, -1, dtype=np.intp)
        teff = tf.astype(float, copy=True)            # a snapped query uses the slice's own tau
        fin_t = np.isfinite(tf)
        for t in np.unique(tf[fin_t]):
            cells = np.flatnonzero((tf == t) & np.isfinite(xf))
            t = float(t)
            kind, idx = self._locate(t)
            if cells.size == 0:
                continue
            Ft, _ = self._fwd_df(t)
            xc = xf[cells]
            k = np.log(xc / Ft) if strike else xc
            ok = self._ok
            if kind == "exact":
                s = ok[idx[0]]
                wc, out = s._w_eval(k, 0, name=name, K_scale=Ft if strike else None)
                node = np.isin(xc, s.K) if strike else np.isin(xc, s.k)
                lab = np.where(out, FLAT_WING_LABEL, np.where(node, _TRADED, _MODEL_FREE))
                lo[cells] = hi[cells] = self.slices.index(s)
                teff[tf == t] = s.tau
            elif kind == "between":
                a, b = ok[idx[0]], ok[idx[1]]
                w1, o1 = a._w_eval(k, 0, name=name, K_scale=Ft if strike else None)
                w2, o2 = b._w_eval(k, 0, name=name, K_scale=Ft if strike else None)
                a1 = (b.tau - t) / (b.tau - a.tau)
                wc = a1 * w1 + (1.0 - a1) * w2
                out = o1 | o2
                lab = np.where(out, FLAT_WING_LABEL, _MODEL_FREE)
                lo[cells], hi[cells] = self.slices.index(a), self.slices.index(b)
            else:
                s = ok[0] if kind == "below" else ok[-1]
                we, _o = s._w_eval(k, 0, name=name, K_scale=Ft if strike else None)
                wc = we * t / s.tau
                out = np.ones(cells.size, dtype=bool)
                lab = np.full(cells.size, FLAT_WING_LABEL, dtype=object)
                lo[cells] = hi[cells] = self.slices.index(s)
            w[cells] = wc
            measure[cells] = lab
            extrap[cells] = out
        nan_cells = measure == ""
        measure[nan_cells] = _MODEL_FREE
        info = {"measure": measure.astype(str).reshape(shape), "extrapolated": extrap.reshape(shape),
                "slice_lo": lo.reshape(shape), "slice_hi": hi.reshape(shape)}
        return (w.reshape(shape), teff.reshape(shape)), info, scalar

    def iv(self, K: Any, tau: Any, *, return_info: bool = False) -> Any:
        """Implied vol at (K, tau) (SF9, R1 over the broadcast of K and tau). ±inf raises naming the
        argument; NaN propagates; K <= 0 or tau <= 0 raise. ``return_info=True`` returns ``(iv, info)``
        with per-cell ``measure``, ``extrapolated``, the slice indices used (``slice_lo``,
        ``slice_hi``; -1 for a NaN cell) and ``code``: "ok", "nan_input" or
        "nonpositive_total_variance" (the interpolated w <= 0, e.g. a natural-cubic undershoot between
        steep nodes: iv NaN; the arbitrage report flags the region)."""
        if not isinstance(return_info, (bool, np.bool_)):
            raise ValueError(f"return_info must be a bool, got {_short(return_info)}")
        (w, t), info, scalar = self._query(K, tau, strike=True)
        with np.errstate(invalid="ignore"):
            iv = np.sqrt(np.where(w > 0.0, w, np.nan) / t)
            # per-cell diagnostic (review R1-SS-01): a NaN iv is never silent
            info["code"] = np.where(np.isnan(w), "nan_input",
                                    np.where(w > 0.0, "ok", "nonpositive_total_variance"))
        if scalar:
            iv = float(iv)
            info = {k: (v.reshape(-1)[0].item() if hasattr(v.reshape(-1)[0], "item")
                        else v.reshape(-1)[0]) for k, v in info.items()}
            info["measure"] = str(info["measure"])
        if return_info:
            return iv, info
        return iv

    def total_variance(self, k: Any, tau: Any) -> float | np.ndarray:
        """Total implied variance w(k, tau) = sigma^2 tau at log-moneyness k = ln(K/F(tau)) (SF7, SF9;
        R1)."""
        (w, _t), _info, scalar = self._query(k, tau, strike=False)
        return float(w) if scalar else w

    def _per_tau(self, tau: Any, pick: int) -> float | np.ndarray:
        ta = as_real_array(tau, "tau")
        if np.isinf(ta).any():
            raise ValueError("tau must be finite or NaN, got inf")
        with np.errstate(invalid="ignore"):
            if np.any(ta <= 0.0):
                raise ValueError("tau must be > 0 (years)")
        flat = ta.reshape(-1)
        out = np.full(flat.size, np.nan)
        for t in np.unique(flat[np.isfinite(flat)]):
            out[flat == t] = self._fwd_df(float(t))[pick]
        return float(out[0]) if all_scalar(tau) else out.reshape(ta.shape)

    def forward(self, tau: Any) -> float | np.ndarray:
        """F(tau): the slice F at a slice tau, log-linear in tau between slices (SF7; R1)."""
        return self._per_tau(tau, 0)

    def discount_factor(self, tau: Any) -> float | np.ndarray:
        """DF(tau): the slice DF at a slice tau, log-linear in tau between slices (SF7; R1)."""
        return self._per_tau(tau, 1)

    def strike_range(self, tau: Any) -> tuple[float, float]:
        """[K_min, K_max] queryable at tau without strike extrapolation (the intersection of the
        bracketing slices' k ranges, mapped with F(tau))."""
        t = _scalar_tau(tau)
        kind, idx = self._locate(t)
        Ft, _ = self._fwd_df(t)
        ok = self._ok
        if kind == "between":
            used = [ok[i] for i in idx]
        elif kind == "exact":
            used = [ok[idx[0]]]
        else:
            used = [ok[0] if kind == "below" else ok[-1]]
        k1 = max(s.k_range[0] for s in used)
        kn = min(s.k_range[1] for s in used)
        return float(Ft * math.exp(k1)), float(Ft * math.exp(kn))

    def otm_price(self, tau: Any) -> OTMPrice:
        """The SF11 OTM-price callable at an exact slice tau; requires ``extrapolation="flat"``."""
        if self.extrapolation != "flat":
            raise ValueError("extrapolation must be 'flat' for otm_price (the log-contract integral "
                             f"runs over (0, inf)); this surface has extrapolation="
                             f"{self.extrapolation!r}")
        t = _scalar_tau(tau)
        s = self._match(t)
        if s is None:
            raise ValueError(f"tau={t!r} is not a slice tau of the surface (otm_price needs an exact "
                             "slice)")
        if s.status != "ok":
            raise ValueError(f"tau={t!r}: the slice has status {s.status!r}")
        return OTMPrice(tau=s.tau, F=s.F, DF=s.DF, measure=FLAT_WING_LABEL, _slice=s)


def _scalar_tau(tau: Any) -> float:
    if isinstance(tau, (bool, np.bool_)):
        raise ValueError(f"tau must be a real number, got {tau!r}")
    a = as_real_array(tau, "tau")
    if a.ndim != 0:
        raise ValueError(f"tau must be a scalar, got shape {a.shape}")
    t = float(a)
    if not math.isfinite(t) or t <= 0.0:
        raise ValueError(f"tau must be finite and > 0, got {t!r}")
    return t


# =========================================================================================== kernels
def durrleman_g(k: Any, w: Any, dw: Any, d2w: Any) -> float | np.ndarray:
    """Durrleman's butterfly function g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2 (R1);
    g >= 0 is the no-butterfly condition (Gatheral & Jacquier 2014). w <= 0 (or NaN) gives NaN."""
    arrs = [as_real_array(x, n) for x, n in ((k, "k"), (w, "w"), (dw, "dw"), (d2w, "d2w"))]
    for a, n in zip(arrs, ("k", "w", "dw", "d2w")):
        if np.isinf(a).any():
            raise ValueError(f"{n} must be finite or NaN, got inf")
    kb, wb, w1, w2 = np.broadcast_arrays(*arrs)
    with np.errstate(all="ignore"):
        g = (1.0 - kb * w1 / (2.0 * wb)) ** 2 - 0.25 * w1 * w1 * (1.0 / wb + 0.25) + 0.5 * w2
    with np.errstate(invalid="ignore"):
        g = np.where(wb > 0.0, g, np.nan)
    return float(g) if all_scalar(k, w, dw, d2w) else np.array(g, dtype=float)


def lee_slope_ok(slope: Any) -> bool | np.ndarray:
    """Lee (2004) moment bound on an asymptotic wing slope of w in k: slope <= 2 (R1; NaN -> False;
    +/-inf raises ValueError naming slope, D-inf)."""
    a = as_real_array(slope, "slope")
    if np.isinf(a).any():
        raise ValueError("slope must be finite or NaN, got inf")
    with np.errstate(invalid="ignore"):
        out = a <= 2.0
    return bool(out) if all_scalar(slope) else np.array(out, dtype=bool)


def smile_dynamics_beta(skew: Any, rule: str) -> float | np.ndarray:
    """Spot-vol beta implied by a smile-dynamics rule from the skew dsigma/dlnK (SF10, ERRATA GV-30; R1):
    "sticky_strike" -> 0, "sticky_moneyness" -> -skew, "sticky_local_vol" -> +skew ([H] short-tau rule of
    thumb). Units: decimal vol per unit log-return of spot. ``rule`` is required."""
    rule = _choice(rule, SMILE_DYNAMICS, "rule")
    a = as_real_array(skew, "skew")
    if np.isinf(a).any():
        raise ValueError("skew must be finite or NaN, got inf")
    if rule == "sticky_strike":
        out = np.where(np.isnan(a), np.nan, 0.0)
    elif rule == "sticky_moneyness":
        out = -a
    else:
        out = a.copy()
    return float(out) if all_scalar(skew) else np.array(out, dtype=float)


def skew_spot_vol_beta(surface: VolSurface, tau: Any, *, rule: str = None, K: Any = None) -> SkewBeta:
    """Skew-implied spot-vol beta at an exact slice tau (SF10): skew = w'(k)/(2 sigma tau) at K (default
    F(tau)) from the slice interpolant; beta = ``smile_dynamics_beta(skew, rule)``. ``rule`` is required
    (ValueError naming rule)."""
    if rule is None:
        raise ValueError(f"rule is required (one of {SMILE_DYNAMICS}); there is no default smile "
                         "dynamics")
    rule = _choice(rule, SMILE_DYNAMICS, "rule")
    if not isinstance(surface, VolSurface):
        raise ValueError(f"surface must be a VolSurface, got {type(surface).__name__}")
    t = _scalar_tau(tau)
    s = surface._match(t)
    if s is None:
        raise ValueError(f"tau={t!r} is not a slice tau of the surface (skew needs an exact slice)")
    if s.status != "ok":
        raise ValueError(f"tau={t!r}: the slice has status {s.status!r}")
    Kq = s.F if K is None else float(_positive_scalar(K, "K"))
    kq = math.log(Kq / s.F)
    w0 = float(s._w_eval(np.array([kq]), 0, name="K", K_scale=s.F)[0][0])
    w1 = float(s._w_eval(np.array([kq]), 1, name="K", K_scale=s.F)[0][0])
    if not w0 > 0.0:
        raise ValueError(f"K={Kq!r}: the slice interpolant's total variance there is {w0!r} <= 0 (an "
                         f"interpolant undershoot at tau={s.tau!r}; see the arbitrage report): the skew is "
                         "undefined")
    sigma = math.sqrt(w0 / s.tau)
    skew = w1 / (2.0 * sigma * s.tau)
    beta = float(smile_dynamics_beta(skew, rule))
    return SkewBeta(rule=rule, tau=s.tau, K=Kq, k=kq, skew=skew, beta=beta,
                    measures={"skew": (_MODEL_FREE,), "beta": (f"Q-model:smile_dynamics:{rule}",)},
                    units={"skew": "decimal vol per unit ln K", "beta": "decimal vol per unit "
                           "log-return of spot (~ per simple return for small moves)",
                           "K": "currency per share", "k": "ln(K/F), dimensionless",
                           "tau": "years (ACT/365F)"})


def _positive_scalar(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    a = as_real_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v) or v <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {v!r}")
    return v


# =========================================================================================== builder
def _parity_known_df(K, C, P, DF, v) -> dict[str, Any]:
    m = K.size
    Fk = (C - P) / DF + K
    F = float(np.sum(v * Fk) / np.sum(v))
    e = Fk - F
    out = {"F": F, "se_F": math.nan, "resid_sd": math.nan, "n_pairs": int(m)}
    if m > 1:
        s2 = float(np.sum(v * e * e)) / (m - 1)
        out["se_F"] = math.sqrt(s2 / float(np.sum(v)))
        y_res = (C - P) - DF * (F - K)
        out["resid_sd"] = math.sqrt(float(y_res @ y_res) / (m - 1))
    return out


def _parity_wls(K, C, P, v) -> dict[str, Any]:
    m = K.size
    y = C - P
    Kb = float(np.sum(v * K) / np.sum(v))
    x = K - Kb
    Sxx = float(np.sum(v * x * x))
    b = float(np.sum(v * x * y)) / Sxx
    a = float(np.sum(v * y) / np.sum(v))
    DF = -b
    out = {"DF": DF, "F": math.nan, "se_F": math.nan, "resid_sd": math.nan, "n_pairs": int(m)}
    resid = y - (a + b * x)
    if m > 2:
        out["resid_sd"] = math.sqrt(float(resid @ resid) / (m - 2))
    if not DF > 0.0:
        return out
    out["F"] = Kb + a / DF
    if m > 2:
        s2 = float(np.sum(v * resid * resid)) / (m - 2)
        var_b, var_a = s2 / Sxx, s2 / float(np.sum(v))
        out["se_F"] = math.sqrt(var_a / DF**2 + (a / DF**2) ** 2 * var_b)
    return out


def _unique_per_expiry(values: np.ndarray, rows: np.ndarray, name: str, tau: float) -> float:
    u = np.unique(values[rows])
    if u.size != 1:
        raise ValueError(f"{name} must be single-valued within an expiry: rows at tau={tau!r} carry "
                         f"{u.size} different values {u.tolist()[:4]}")
    return float(u[0])


def build_surface(snapshot: OptionChainSnapshot, *, forward: Any = "parity", discount: Any = "snapshot",
                  parity_weighting: str = "ols", filters: Mapping[str, Any] | None = None,
                  weights: str = "vega", interpolation: str = "pchip", extrapolation: str | None = None,
                  time_extrapolation: str | None = None, arbitrage: str = "flag",
                  allow_american: bool = False, min_nodes: int = MIN_NODES_DEFAULT,
                  check_points: int = CHECK_POINTS_DEFAULT, snapshot_id: str | None = None,
                  discount_measure: str | None = None) -> VolSurface:
    """Build an implied-volatility surface from a chain snapshot (module docstring; contract SF2-SF8).

    ``forward``: "parity" (default) | "snapshot" | a float (single-expiry snapshot only).
    ``discount``: "snapshot" (default, DF = e^{-r tau}) | "parity" (needs ``forward="parity"``) | a
    ``DiscountCurve`` (DF = curve.df(tau), labelled ``discount_measure``, default "Q").
    ``parity_weighting``: "ols" | "wls_spread" [X]. ``filters``: None (the ``filter_quotes`` defaults) or
    a mapping of its keywords. ``weights``: "vega" | "unit" | "spread". ``interpolation``: "pchip" |
    "cubic" | "linear". ``extrapolation`` / ``time_extrapolation``: None | "flat". ``arbitrage``: "flag" |
    "raise" (``SurfaceArbitrageError``). ``snapshot_id``: None -> ``snapshot_content_id(snapshot)``.

    The result is outside R1 (a result object with read-only arrays). Failing expiries get a status and
    NaN; only invalid arguments and ``arbitrage="raise"`` raise.
    """
    # ---------------------------------------------------------------- argument validation
    if not isinstance(snapshot, OptionChainSnapshot):
        raise ValueError(f"snapshot must be an OptionChainSnapshot, got {type(snapshot).__name__}")
    parity_weighting = _choice(parity_weighting, PARITY_WEIGHTINGS, "parity_weighting")
    weights = _choice(weights, WEIGHT_KINDS, "weights")
    interpolation = _choice(interpolation, INTERPOLATIONS, "interpolation")
    extrapolation = _choice(extrapolation, EXTRAPOLATIONS, "extrapolation")
    time_extrapolation = _choice(time_extrapolation, EXTRAPOLATIONS, "time_extrapolation")
    arbitrage = _choice(arbitrage, ARBITRAGE_POLICIES, "arbitrage")
    if not isinstance(allow_american, (bool, np.bool_)):
        raise ValueError(f"allow_american must be a bool, got {_short(allow_american)}")
    min_nodes = _int_arg(min_nodes, "min_nodes", 2)
    check_points = _int_arg(check_points, "check_points", 3)
    taus_all = snapshot.expiries
    forward_given: float | None = None
    if isinstance(forward, str):
        _choice(forward, FORWARD_SOURCES, "forward")
    elif isinstance(forward, (bool, np.bool_)) or forward is None:
        raise ValueError(f"forward must be one of {FORWARD_SOURCES} or a positive float, got "
                         f"{_short(forward)}")
    else:
        forward_given = _positive_scalar(forward, "forward")
        if taus_all.size != 1:
            raise ValueError(f"forward: a float forward is accepted only for a single-expiry snapshot "
                             f"(this one has {taus_all.size} expiries); use 'parity' or 'snapshot'")
    curve: DiscountCurve | None = None
    if isinstance(discount, DiscountCurve):
        curve = discount
        discount_kind = "curve"
    elif isinstance(discount, str) and discount in ("snapshot", "parity"):
        discount_kind = discount
    else:
        raise ValueError(f"discount must be 'snapshot', 'parity' or a dlab.core.curves.DiscountCurve, "
                         f"got {_short(discount)}")
    if discount_kind == "parity" and forward != "parity":
        raise ValueError("discount='parity' needs forward='parity' (the DF comes from the parity fit)")
    if discount_measure is not None:
        if discount_kind != "curve":
            raise ValueError("discount_measure labels a curve DF; it needs discount=<DiscountCurve>")
        try:
            discount_measure = validate_measure(discount_measure)
        except ValueError as exc:
            raise ValueError(f"discount_measure: {exc}") from None
    elif discount_kind == "curve":
        discount_measure = "Q"
    if filters is None:
        filt: dict[str, Any] = {}
    elif isinstance(filters, Mapping):
        unknown = [key for key in filters if key not in _FILTER_KEYS]
        if unknown:
            raise ValueError(f"filters: unknown key(s) {unknown}; allowed {_FILTER_KEYS}")
        filt = dict(filters)
    else:
        raise ValueError(f"filters must be None or a mapping of filter_quotes keywords, got "
                         f"{_short(filters)}")
    if snapshot_id is None:
        snapshot_id = snapshot_content_id(snapshot)
    elif not (isinstance(snapshot_id, str) and snapshot_id.strip()):
        raise ValueError(f"snapshot_id must be None or a non-empty string, got {_short(snapshot_id)}")

    # ---------------------------------------------------------------- SF2 step 1: style
    flags: list[str] = []
    if snapshot.style == "american":
        if not allow_american:
            raise ValueError("style: the snapshot is American; put-call parity is only an inequality "
                             "for American options (pass allow_american=True to build a European "
                             "surface from it anyway)")
        flags.append("american_quotes_european_surface")

    # ---------------------------------------------------------------- SF2 step 2: filters
    fr = snapshot.filter_quotes(**filt)
    keep = np.asarray(fr.keep, dtype=bool)
    active = {"missing_quote": fr.diagnostics["rules"]["drop_missing"],
              "zero_bid": fr.diagnostics["rules"]["drop_zero_bid"],
              "crossed": fr.diagnostics["rules"]["drop_crossed"],
              "mid_outside_quote": fr.diagnostics["rules"]["drop_mid_outside"],
              "wide_spread": fr.diagnostics["rules"]["max_rel_spread"] is not None,
              "below_min_price": fr.diagnostics["rules"]["min_price"] > 0.0}
    n = snapshot.n
    reason = np.full(n, "", dtype=object)
    for rule in FILTER_RULES:
        hit = np.asarray(fr.flags[rule], bool) & bool(active[rule]) & (reason == "")
        reason[hit] = f"filtered:{rule}"

    # ---------------------------------------------------------------- SF2 step 3: forward and DF
    fit = None
    if forward == "parity" and (parity_weighting == "ols"):
        fit = snapshot.parity_forward(mask=keep, allow_american=bool(allow_american))
    ci_all, pi_all = snapshot.matched_pairs(keep)
    half = 0.5 * (snapshot.ask - snapshot.bid)
    if forward == "parity" and parity_weighting == "wls_spread" and ci_all.size:
        with np.errstate(divide="ignore", invalid="ignore"):
            v_all = 1.0 / (half[ci_all] ** 2 + half[pi_all] ** 2)
        if not np.any(np.isfinite(v_all)):
            raise ValueError("parity_weighting='wls_spread' needs finite positive half spreads: no used "
                             "call/put pair of the snapshot carries one (zero or missing spreads on both "
                             "legs); use parity_weighting='ols'")
    S = snapshot.S
    slices: list[SurfaceSlice] = []
    node_inputs: list[dict[str, Any]] = []
    for e, t in enumerate(taus_all):
        t = float(t)
        rows = np.flatnonzero(snapshot.tau == t)
        kept = rows[keep[rows]]
        diag: dict[str, Any] = {"n_in": int(rows.size), "warnings": []}
        diag["filtered_by_first_rule"] = {rule: int(np.sum(reason[rows] == f"filtered:{rule}"))
                                          for rule in FILTER_RULES}
        # DF
        r_e = None
        if discount_kind == "snapshot" or forward == "snapshot":
            r_e = _unique_per_expiry(snapshot.r, rows, "r", t)
        parity_rec: dict[str, Any] = {"F": math.nan, "DF": math.nan, "se_F": math.nan, "n_pairs": 0,
                                      "resid_sd": math.nan, "r_implied": math.nan,
                                      "status": "not_run", "method": "none"}
        F = DF = math.nan
        status_F = "ok"
        if discount_kind == "snapshot":
            DF = math.exp(-r_e * t)
            dlabel = "Q"
        elif discount_kind == "curve":
            DF = float(curve.df(t))
            dlabel = discount_measure
        else:
            dlabel = _MODEL_FREE
        sel = snapshot.tau[ci_all] == t
        ci, pi = ci_all[sel], pi_all[sel]
        if forward_given is not None:
            F, fsource, flabel = forward_given, "given", "Q"
        elif forward == "snapshot":
            Frow = snapshot.forward()
            if snapshot.F is None:
                _unique_per_expiry(snapshot.q, rows, "q", t)
            F = _unique_per_expiry(Frow, rows, "F", t)
            fsource, flabel = "snapshot", "Q"
        else:
            flabel = _MODEL_FREE
            Kp, C, P = snapshot.K[ci], snapshot.mid[ci], snapshot.mid[pi]
            if parity_weighting == "ols":
                fsource = "parity_ols"
                st = str(fit.status[e])
                parity_rec.update(n_pairs=int(fit.n_pairs[e]), resid_sd=float(fit.resid_sd[e]),
                                  method="ols_centred (snapshot.parity_forward)", status=st)
                if discount_kind == "curve":
                    parity_rec["method"] = "ols_known_df"
                    if Kp.size >= 2:
                        pk = _parity_known_df(Kp, C, P, DF, np.ones(Kp.size))
                        parity_rec.update(F=pk["F"], DF=DF, se_F=pk["se_F"], resid_sd=pk["resid_sd"],
                                          status="ok")
                    else:
                        parity_rec["status"] = "insufficient_pairs"
                else:
                    parity_rec.update(F=float(fit.F[e]), DF=float(fit.DF[e]), se_F=float(fit.se_F[e]))
                    if discount_kind == "parity":
                        DF = float(fit.DF[e])
            else:
                fsource = "parity_wls"
                with np.errstate(divide="ignore", invalid="ignore"):
                    v = 1.0 / (half[ci] ** 2 + half[pi] ** 2)
                # a locked pair (zero half spread on both legs) or a missing spread has no finite WLS
                # weight: it is excluded and counted, never a raise for the whole build (SF2; review
                # R1-SS-03). A snapshot with no usable spread at all raised above (invalid argument).
                fin = np.isfinite(v)
                parity_rec["n_pairs_dropped_spread"] = int(np.count_nonzero(~fin))
                Kp, C, P, v = Kp[fin], C[fin], P[fin], v[fin]
                parity_rec["n_pairs"] = int(Kp.size)
                if Kp.size < 2:
                    parity_rec.update(status="insufficient_pairs", method="wls_spread")
                elif discount_kind == "parity":
                    pw = _parity_wls(Kp, C, P, v)
                    ok_df = pw["DF"] > 0.0
                    parity_rec.update(method="wls_spread", status="ok" if ok_df else "nonpositive_df",
                                      F=pw["F"], DF=pw["DF"] if ok_df else math.nan, se_F=pw["se_F"],
                                      resid_sd=pw["resid_sd"])
                    DF = parity_rec["DF"]
                else:
                    pk = _parity_known_df(Kp, C, P, DF, v)
                    parity_rec.update(method="wls_spread_known_df", status="ok", F=pk["F"], DF=DF,
                                      se_F=pk["se_F"], resid_sd=pk["resid_sd"])
            if parity_rec["status"] == "ok" and math.isfinite(parity_rec["DF"]) and \
                    parity_rec["DF"] > 0.0:
                parity_rec["r_implied"] = -math.log(parity_rec["DF"]) / t
            F = parity_rec["F"] if parity_rec["status"] == "ok" else math.nan
            if parity_rec["status"] != "ok":
                status_F = "forward_unavailable"
                diag["warnings"].append(f"parity fit status {parity_rec['status']!r}: F set to NaN "
                                        "(no fallback forward)")
        if not (math.isfinite(F) and F > 0.0 and math.isfinite(DF) and DF > 0.0):
            status_F = "forward_unavailable"
            F = F if (math.isfinite(F) and F > 0.0) else math.nan
        dsource = discount_kind
        measures_FD = {"F": (flabel,), "DF": (dlabel,)}
        empty = np.array([], float)
        base = dict(tau=t, F=F if status_F == "ok" else math.nan, DF=DF if math.isfinite(DF) else
                    math.nan, forward_source=fsource, discount_source=dsource, parity=parity_rec,
                    interpolation=interpolation, units=_UNITS_SLICE)
        # ---------------------------------------------------------- statuses before nodes
        if kept.size == 0 or status_F != "ok":
            st = "no_quotes" if kept.size == 0 else "forward_unavailable"
            reason[kept] = f"slice_{st}"
            diag.update(n_nodes=0, n_no_otm_quote=0, n_itm_leg_unused=0, iv_codes={},
                        exclusions=_count_reasons(reason[rows]))
            slices.append(SurfaceSlice(
                status=st, K=empty, k=empty, iv=empty, w=empty, vega=empty, weight=empty,
                iv_half_spread=empty, right=np.array([], "<U4"), code=np.array([], "<U20"),
                row=np.array([], np.intp), use_in_fit=np.array([], bool), k_range=(math.nan, math.nan),
                measures=_slice_measures(measures_FD), diagnostics=diag, **base))
            node_inputs.append({})
            continue
        # ---------------------------------------------------------- SF4: OTM selection
        Kk = snapshot.K[kept]
        otm_right = np.where(Kk < F, "put", "call")
        is_otm = snapshot.right[kept] == otm_right
        strikes_with_otm = set(Kk[is_otm].tolist())
        no_otm = ~is_otm & np.array([kv not in strikes_with_otm for kv in Kk.tolist()], dtype=bool)
        itm_unused = ~is_otm & ~no_otm
        reason[kept[itm_unused]] = "itm_leg_unused"
        reason[kept[no_otm]] = "no_otm_quote"
        n_no_otm = len(set(Kk[no_otm].tolist()))
        cand = kept[is_otm]
        cand = cand[np.argsort(snapshot.K[cand], kind="stable")]
        Kc = snapshot.K[cand]
        rc = snapshot.right[cand]
        price = snapshot.mid[cand]
        rate = -math.log(DF) / t
        with np.errstate(all="ignore"):
            iv_raw, info = implied_vol(price, F * DF, Kc, t, rate, 0.0, rc, return_info=True)
        iv_c = np.asarray(iv_raw, float).reshape(cand.size)
        codes = np.asarray(info["code"]).astype(str).reshape(cand.size)
        code_counts = {str(c): int(np.sum(codes == c)) for c in np.unique(codes)}
        is_node = ~np.isin(codes, NON_NODE_CODES) & np.isfinite(iv_c)
        for j in np.flatnonzero(~is_node):
            reason[cand[j]] = f"code:{codes[j]}"
        nodes = cand[is_node]
        Kn = snapshot.K[nodes]
        ivn = iv_c[is_node]
        kn = np.log(Kn / F)
        wn = ivn * ivn * t
        vega = _black_vega(F, DF, Kn, t, ivn)
        with np.errstate(all="ignore"):
            hs = (snapshot.ask[nodes] - snapshot.bid[nodes]) / (2.0 * vega)
        code_n = codes[is_node]
        use = code_n == "ok"
        st = "ok" if nodes.size >= min_nodes else "too_few_nodes"
        if st == "ok":
            reason[nodes] = "node"
        else:
            reason[nodes] = "slice_too_few_nodes"
        diag.update(n_nodes=int(nodes.size), n_no_otm_quote=int(n_no_otm),
                    n_itm_leg_unused=int(np.sum(itm_unused)), iv_codes=code_counts,
                    exclusions=_count_reasons(reason[rows]))
        slices.append(SurfaceSlice(
            status=st, K=Kn, k=kn, iv=ivn, w=wn, vega=vega, weight=np.full(Kn.size, np.nan),
            iv_half_spread=hs, right=snapshot.right[nodes], code=code_n, row=nodes, use_in_fit=use,
            k_range=(float(kn[0]), float(kn[-1])) if kn.size else (math.nan, math.nan),
            measures=_slice_measures(measures_FD), diagnostics=diag, **base))
        node_inputs.append({"rows": kept})

    # ---------------------------------------------------------------- SF5: weights
    final: list[SurfaceSlice] = []
    for s in slices:
        if s.K.size == 0:
            final.append(s)
            continue
        if weights == "vega":
            wt = s.vega / np.sum(s.vega)
        elif weights == "unit":
            wt = np.full(s.K.size, 1.0 / s.K.size)
        else:
            hs = s.iv_half_spread
            if not np.all(np.isfinite(hs) & (hs > 0.0)):
                raise ValueError(f"weights='spread' needs a finite positive IV half spread on every node "
                                 f"(tau={s.tau!r} has a node without one)")
            inv = 1.0 / (hs * hs)
            wt = inv / np.sum(inv)
        final.append(_replace_slice(s, weight=wt))
    for s in final:
        _set(s, _extrapolation=extrapolation)

    # ---------------------------------------------------------------- SF8: arbitrage
    report = _arbitrage_report(snapshot, final, node_inputs, extrapolation, check_points, arbitrage)

    n_nodes = int(sum(s.K.size for s in final if s.status == "ok"))
    exclusions = _count_reasons(reason)
    exclusions.pop("node", None)
    measures_surf: dict[str, tuple[str, ...]] = {
        "K": (_TRADED,), "iv": (_TRADED,), "w": (_TRADED,), "vega": (_TRADED,),
        "iv_half_spread": (_TRADED,),
        "F": tuple(sorted({s.measures["F"][0] for s in final})),
        "DF": tuple(sorted({s.measures["DF"][0] for s in final})),
        "iv_interpolated": (_MODEL_FREE,),
    }
    if extrapolation == "flat" or time_extrapolation == "flat":
        measures_surf["iv_extrapolated"] = (FLAT_WING_LABEL,)
    diagnostics = {
        "n_in": int(n), "n_nodes": n_nodes, "exclusions": exclusions,
        "n_excluded": int(sum(exclusions.values())),
        "filter": {"rules": dict(fr.diagnostics["rules"]),
                   "removed_by_first_rule": dict(fr.diagnostics["removed_by_first_rule"])},
        "slice_status": {st: int(sum(s.status == st for s in final)) for st in SLICE_STATUS},
        "forward": forward if isinstance(forward, str) else "given",
        "discount": discount_kind, "parity_weighting": parity_weighting,
        "min_nodes": min_nodes, "check_points": check_points, "discount_measure": discount_measure,
    }
    surface = VolSurface(asof=np.datetime64(snapshot.asof, "us"), underlying=snapshot.underlying, S=S,
                         snapshot_id=snapshot_id, slices=tuple(final), interpolation=interpolation,
                         extrapolation=extrapolation, time_extrapolation=time_extrapolation,
                         weights=weights, arbitrage=report, flags=tuple(flags),
                         measures=measures_surf, model_id=f"vol_surface:{interpolation}",
                         units={**_UNITS_SLICE, "S": "currency per share",
                                "taus": "years (ACT/365F)"}, diagnostics=diagnostics)
    if arbitrage == "raise" and not report.passed:
        raise SurfaceArbitrageError(
            f"the surface has {len(report.findings)} static-arbitrage finding(s) (checks "
            f"{sorted({f.check for f in report.findings})}); arbitrage='raise'", report)
    return surface


def _count_reasons(reasons: np.ndarray) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in reasons.tolist():
        if r:
            out[r] = out.get(r, 0) + 1
    return out


def _slice_measures(fd: Mapping[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
    m = {name: (_TRADED,) for name in ("K", "k", "iv", "w", "vega", "iv_half_spread")}
    m.update(fd)
    return m


def _replace_slice(s: SurfaceSlice, **changes: Any) -> SurfaceSlice:
    names = ("tau", "status", "F", "DF", "forward_source", "discount_source", "parity", "K", "k", "iv",
             "w", "vega", "weight", "iv_half_spread", "right", "code", "row", "use_in_fit",
             "interpolation", "k_range", "measures", "units", "diagnostics")
    kw = {n: getattr(s, n) for n in names}
    kw.update(changes)
    return SurfaceSlice(**kw)


# =========================================================================================== SF8
def _check_grid(s: SurfaceSlice, extrapolation: str | None, n: int) -> np.ndarray:
    k1, kn = s.k_range
    if extrapolation == "flat":
        k1 = k1 - _WING_SD * float(s.iv[0]) * math.sqrt(s.tau)
        kn = kn + _WING_SD * float(s.iv[-1]) * math.sqrt(s.tau)
    return np.linspace(k1, kn, n)


def _run_findings(check: str, slices: tuple[int, ...], k: np.ndarray, viol: np.ndarray,
                  tol: np.ndarray, flagged: np.ndarray, unit: str) -> list[ArbitrageFinding]:
    out = []
    for a, b in _runs(flagged):
        j = a + int(np.argmax(viol[a:b + 1]))
        out.append(ArbitrageFinding(
            check=check, slices=slices, k=float(k[j]), magnitude=float(viol[j]), tol=float(tol[j]),
            detail=f"{b - a + 1} grid point(s) over k in [{k[a]:.6g}, {k[b]:.6g}]; worst at "
                   f"k={k[j]:.6g} ({unit})"))
    return out


def _arbitrage_report(snapshot: OptionChainSnapshot, slices: list[SurfaceSlice],
                      node_inputs: list[dict[str, Any]], extrapolation: str | None, n_check: int,
                      policy: str) -> ArbitrageReport:
    from ..diagnostics import TolerancePolicy, check_chain

    findings: list[ArbitrageFinding] = []
    checks: list[str] = []
    min_g: dict[int, float] = {}
    diag: dict[str, Any] = {"node_battery": {}, "g_tol": _G_TOL, "price_tol_times_F": _PRICE_TOL,
                            "calendar_tol_floor": _CAL_TOL, "check_points": n_check, "n_nonpositive_w": {}}
    ok_idx = [i for i, s in enumerate(slices) if s.status == "ok"]

    def mark(c: str) -> None:
        if c not in checks:
            checks.append(c)

    for i in ok_idx:
        s = slices[i]
        rows = node_inputs[i]["rows"]
        # (a) node battery at the slice's own F and DF
        Ku = np.unique(snapshot.K[rows])
        legs = {r: {"mid": np.full(Ku.size, np.nan), "bid": np.full(Ku.size, np.nan),
                    "ask": np.full(Ku.size, np.nan)} for r in ("call", "put")}
        pos = np.searchsorted(Ku, snapshot.K[rows])
        for j, rw in zip(pos, rows):
            leg = legs[str(snapshot.right[rw])]
            leg["mid"][j], leg["bid"][j], leg["ask"][j] = snapshot.mid[rw], snapshot.bid[rw], \
                snapshot.ask[rw]
        r_tau = -math.log(s.DF) / s.tau
        q_tau = r_tau - math.log(s.F / snapshot.S) / s.tau
        rep = check_chain(snapshot.S, [Ku], np.array([s.tau]),
                          calls=[legs["call"]["mid"]], puts=[legs["put"]["mid"]],
                          discount=np.array([s.DF]), q=q_tau,
                          call_bid=[legs["call"]["bid"]], call_ask=[legs["call"]["ask"]],
                          put_bid=[legs["put"]["bid"]], put_ask=[legs["put"]["ask"]],
                          policy=TolerancePolicy(mode="market"), measure="traded")
        mark("node")
        diag["node_battery"][i] = {"checks_run": tuple(rep.checks_run), "n_findings": len(rep.findings),
                                   "q_tau": q_tau, "r_tau": r_tau}
        for f in rep.findings:
            kf = math.log(float(Ku[f.strike_indices[0]]) / s.F) if f.strike_indices else math.nan
            findings.append(ArbitrageFinding(
                check=f"node:{f.check_id}", slices=(i,), k=kf, magnitude=f.magnitude, tol=f.tol_used,
                detail=f"{f.severity}: {f.detail} ({f.unit}; strikes "
                       f"{[float(Ku[j]) for j in f.strike_indices]})"))
        # (b) Durrleman and (c) price convexity on the check grid
        kg = _check_grid(s, extrapolation, n_check)
        w0, _ = s._w_eval(kg, 0, name="k", K_scale=None)
        w1, _ = s._w_eval(kg, 1, name="k", K_scale=None)
        w2, _ = s._w_eval(kg, 2, name="k", K_scale=None)
        g = np.asarray(durrleman_g(kg, w0, w1, w2), float)
        mark("butterfly_durrleman")
        min_g[i] = float(np.min(g)) if np.all(np.isfinite(g)) else math.nan
        tol_g = np.full(kg.size, _G_TOL)
        findings += _run_findings("butterfly_durrleman", (i,), kg, -g, tol_g, g < -_G_TOL,
                                  "Durrleman g, dimensionless")
        # an interpolant undershoot to w <= 0 (natural cubic between steep nodes): g is undefined there
        # (NaN), so the comparison above cannot see it; flag it explicitly (review R1-SS-01)
        with np.errstate(invalid="ignore"):
            nonpos = np.isfinite(w0) & ~(w0 > 0.0)
        diag["n_nonpositive_w"][i] = int(np.count_nonzero(nonpos))
        findings += _run_findings("butterfly_durrleman", (i,), kg, -w0, np.zeros(kg.size), nonpos,
                                  "non-positive total variance w <= 0 of the interpolant, decimal^2; "
                                  "Durrleman g undefined")
        Kg = s.F * np.exp(kg)
        with np.errstate(invalid="ignore"):
            sig_g = np.sqrt(np.where(nonpos, np.nan, w0) / s.tau)
        c = _black_undiscounted_call(s.F, Kg, s.tau, sig_g)
        d2 = _second_difference(Kg, c)
        mark("butterfly_price")
        tol_c = np.full(d2.size, _PRICE_TOL / s.F)
        findings += _run_findings("butterfly_price", (i,), kg[1:-1], -d2, tol_c, d2 < -tol_c,
                                  "undiscounted d2C/dK2 per unit strike")
        # (e) Lee on extrapolated wings: the flat wing's slope is 0
        if extrapolation == "flat":
            mark("lee")
            for side in ("left", "right"):
                if not lee_slope_ok(0.0):            # pragma: no cover - the flat wing always passes
                    findings.append(ArbitrageFinding(check="lee", slices=(i,), k=math.nan,
                                                     magnitude=0.0, tol=2.0, detail=side))
    # (d) calendar across consecutive ok slices
    for a, b in zip(ok_idx[:-1], ok_idx[1:]):
        sa, sb = slices[a], slices[b]
        lo, hi = max(sa.k_range[0], sb.k_range[0]), min(sa.k_range[1], sb.k_range[1])
        if not lo < hi:
            continue
        mark("calendar")
        kg = np.linspace(lo, hi, n_check)
        wa, _ = sa._w_eval(kg, 0, name="k", K_scale=None)
        wb, _ = sb._w_eval(kg, 0, name="k", K_scale=None)

        def band(s: SurfaceSlice) -> np.ndarray:
            bn = 2.0 * s.iv * np.where(np.isfinite(s.iv_half_spread), s.iv_half_spread, 0.0) * s.tau
            return np.interp(kg, s.k, bn)

        tol = np.maximum(_CAL_TOL, band(sa) + band(sb))
        gap = wb - wa
        findings += _run_findings("calendar", (a, b), kg, -gap, tol, gap < -tol,
                                  "total variance w, decimal^2")
    labels: dict[str, tuple[str, ...]] = {}
    if any(f.check.startswith("node:") for f in findings) or "node" in checks:
        labels["node_findings"] = (_TRADED,)
    labels["interpolant_findings"] = (_MODEL_FREE,)
    labels["calendar_findings"] = (_MODEL_FREE,)
    return ArbitrageReport(findings=tuple(findings), checks_run=tuple(checks), passed=not findings,
                           policy=policy, min_g=min_g, measures=labels, diagnostics=diag)
