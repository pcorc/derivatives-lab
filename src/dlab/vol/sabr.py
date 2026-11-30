"""SABR (Hagan et al. 2002) lognormal smile: Black vol, ATM vol, α from σ_ATM and Black-76 prices.

Purpose
    The SABR stochastic-volatility smile of Hagan, Kumar, Lesniewski and Woodward (2002) in its forward
    form: the implied Black vol σ_B(K, F) of eq. (2.17a), its ATM limit (S3), the inversion of the ATM
    vol for α (the MS-09 cubic with the MS-35 branch rule), European prices as Black-76 at σ_B with raw
    Greeks under four delta conventions, the four vegas and the ρ / ν risks (``price``, ``sabr_risks``),
    the risk-neutral density check of the spec §3.9 wing guard (``density_check``), the backbone estimate
    of β (``backbone_beta``) and the ``fit_smile`` delegate to ``dlab.calibration.sabr``.
    Tags: [R-exact] Hagan formula, ATM limit, Black-76 prices; [M] Greeks by central differences, density
    check, backbone OLS, fits; [X] the Bartlett delta (project extension: Bartlett (2006) was not reviewed
    in the research phase).

Equations (Hagan 2002 eq. (2.17a), (2.18); spec SPEC_DERIVATIVES_LAB §3.9; contract SB3–SB5)
    L = ln(F/K), m = (FK)^{(1−β)/2}, z = (ν/α)·m·L
    σ_B = α / {m [1 + (1−β)²L²/24 + (1−β)⁴L⁴/1920]} · z/x(z) · c
    c   = 1 + [(1−β)²α²/(24 m²) + ρβνα/(4 m) + (2 − 3ρ²)ν²/24]·T              (correction factor)
    x(z) = ln[(√(1 − 2ρz + z²) + z − ρ)/(1 − ρ)], evaluated without cancellation (SB3, MS-09):
        x = log1p([(z² − 2ρz)/(s + 1) + z]/(1 − ρ)),  s = √(1 − 2ρz + z²)
        z < −1:        x = ln((1 + ρ)/(s − z + ρ))      (s + z − ρ = (1 − ρ²)/(s − z + ρ))
        |z| < 1e-6:    z/x = 1 − ρz/2 + (2 − 3ρ²)z²/12   (``Z_SERIES``; z = 0 gives exactly 1)
    S3 (K = F):  σ_ATM = (α/F^{1−β})·{1 + [(1−β)²α²/(24F^{2−2β}) + ρβνα/(4F^{1−β}) + (2 − 3ρ²)ν²/24]·T}
    SB5: c3α³ + c2α² + c1α − σ_ATM·F^{1−β} = 0, c3 = (1−β)²T/(24F^{2−2β}), c2 = ρβνT/(4F^{1−β}),
         c1 = 1 + (2 − 3ρ²)ν²T/24 (exactly-zero leading terms dropped: quadratic at β = 1, linear at β = 1
         and ρν = 0). The root is the smallest positive real root (|Im| ≤ 1e-10·|root|) with g′ > 0
         strictly below α_crit, the smallest positive local maximum (g″ < 0) of g(α) = c3α³ + c2α² + c1α
         (∞ if none; with c1 < 0 the one positive stationary point is a minimum, so α_crit = ∞ and the
         unique positive root on the increasing branch is taken: review R1-SS-04, MS-35 clarification);
         otherwise NaN with ``"sigma_atm_above_branch_max"`` (α_crit finite; the maximum reachable σ_ATM
         g(α_crit)/F^{1−β} is reported) or ``"no_positive_root"`` (MS-35).
    Price: V = e^{−rT}·w·[F N(w d1) − K N(w d2)] at σ = σ_B (``dlab.greeks.bsm.black76``).

Greeks (SB6–SB8; raw calculus; B the Black-76 price at fixed σ_B, vega_B = ∂B/∂σ_B)
    Δ_sticky = ∂B/∂F;  Δ_α = ∂B/∂F + vega_B·∂σ_B/∂F (default);
    Δ_atm = Δ_α + vega_B·∂σ_B/∂α·(−(∂σ_ATM/∂F)/(∂σ_ATM/∂α));  Δ_bartlett = Δ_α + vega_B·∂σ_B/∂α·ρν/F^β [X];
    gamma = central difference of the selected delta, h_F = min(1e-4·F, 1e-3·F·σ_B·√T) (the cap acts
    only at very short expiries, where 1e-4·F is not small against the smile width; sticky strike: the
    Black gamma);
    vega = vega_B (``vega_kind="sigma"``); vega_alpha = vega_B·∂σ_B/∂α; vega_hagan = vega_alpha/(∂σ_ATM/∂α);
    vega_proportional = vega_B·σ_B/σ_ATM (approximation, MS-36); theta = Black theta − vega_B·∂σ_B/∂T
    (∂σ_B/∂T analytic: the correction factor is linear in T); rho = −T·V at fixed F;
    rho_risk = vega_B·∂σ_B/∂ρ, nu_risk = vega_B·∂σ_B/∂ν (α held; σ_ATM held: minus
    (∂σ_B/∂α)(∂σ_ATM/∂x)/(∂σ_ATM/∂α), the implicit-function derivative of the α re-solve).
    Derivatives of σ_B are real central differences of the stable form (SB3): h_F = 1e-4·F, h_α = 1e-4·α,
    h_ρ = h_ν = 1e-4, ρ ± h kept inside (−1, 1), ν − h ≥ 0 (one-sided at ν < h), the actual step as
    denominator. No complex step anywhere (the log form drops the −ρz/2 term under a complex step at K = F).
Density (SB10): e^{rT}∂²C/∂K² (``measures.q_density_from_calls``) on K = F·exp(linspace(±span·σ_ATM√T, n)) ∪
    the quote strikes; negative intervals end at linearly interpolated zero crossings.
Backbone (SB11): OLS of ln σ_ATM on ln F, β̂ = 1 + slope (label "P"; O(T)-biased by the S3 correction).

Breakdown guard (SB4, ERRATA MS-35)
    A cell whose correction factor c ≤ 0, or whose σ_B is ≤ 0 or non-finite, is NaN with code
    ``"hagan_expansion_breakdown"`` (counted); its price is NaN. A non-positive vol never reaches Black-76
    and nothing raises mid-vector. ``hagan_atm_vol`` applies the same guard (NaN, no code: it has no info).

Units
    F, K: currency per unit of the forward; T: ACT/365F years; r: continuous decimal per year; α in
    F^{1−β} units; β, ρ dimensionless; ν annualized vol-of-vol (decimal); σ_B, σ_ATM decimal annualized vols.
    Greeks per 1.00 of their variable (delta / gamma per 1.00 of F, vega per 1.00 of σ_B, theta per calendar
    year, rho per 1.00 of rate; the texts are in ``diagnostics["sensitivity_units"]`` / ``SABRRisks.units``).
    No display scaling happens here (``dlab.greeks.units`` only).

Signature (contract SB2, departure table)
    Forward-based, the ``black76_price`` precedent: ``price(F, K, T, r, alpha, beta, rho, nu, right,
    greeks)``; F sits in the S slot, the SABR parameters replace σ, there is no q (a spot-based caller passes
    F = S·e^{(r−q)T}). ``hagan_vol(K, F, ...)`` follows the spec §3.9 argument order σ_B(K, f).

Shapes and input policy (R1; SB9; D-inf)
    ``hagan_vol``, ``hagan_atm_vol``, ``alpha_from_atm`` and ``price`` follow R1 over every numeric input
    (all-0-d → Python floats, ndim ≥ 1 → arrays of the broadcast shape; ``info`` entries likewise, codes as
    ``str`` / string arrays). F > 0 and K > 0 (ValueError; shifted SABR is deferred, catalog MS.C27); T ≥ 0;
    α > 0; 0 ≤ β ≤ 1; −1 < ρ < 1; ν ≥ 0; σ_ATM > 0; ±inf raises naming the argument; bools are refused;
    NaN propagates cell by cell with code ``"nan_input"``. No RuntimeWarning is emitted.

Labels
    ``price`` results, ``hagan_vol`` info, ``SABRRisks`` and ``DensityCheck`` carry ``"Q-model:sabr"`` (model_id
    ``"sabr"``); ``BackboneFit`` carries ``"P"`` (inference on observed history).

Limitations
    The Hagan expansion is asymptotic: it loses accuracy for long expiries and large ν√T (measured against
    exact β = 1 Monte Carlo: |Δσ| ≤ 5e-4 at ν√T 0.3, ≤ 4e-3 at ν√T 0.5) and can imply a negative density
    in the low-strike wing (spec §3.9; ``density_check`` flags it). Lognormal only: no shifted / normal SABR
    (deferred, MS.C27). ``alpha_from_atm`` solves one cubic per cell with ``np.roots`` (documented cost:
    ~0.1-0.2 ms per cell, measured 175 µs under load; a 10 000-cell call takes ~2 s; fits call it once per
    slice per residual evaluation). The Greeks are central differences (relative accuracy ~1e-8 for first
    derivatives, ~1e-7 for gamma at h_F = 1e-4·F, ~1e-6 at the width-capped step for T ≲ 1e-3,
    measured at ν = 0); a cell whose bumped evaluation crosses the SB4 breakdown has NaN Greeks; the
    Bartlett delta is a project extension [X]. The forward-based signature has no q:
    spot delta = e^{(r−q)T}·Δ_F (SB2).

Sources: contract §0.3 SB1–SB12, §0.5, §6.1, §6.2; SPEC_DERIVATIVES_LAB §3.9, §6.8, §9; catalog MS.C26,
MS.C28; IMPLEMENTATION_PLAN §4 Phase 7 ("α-fixed delta default, rho_risk / nu_risk"); Hagan, Kumar, Lesniewski,
Woodward (2002) eq. (2.17a), (2.18), §3 (docs/papers/2002-hagan-sabr-managing-smile-risk.md S2–S7); Bartlett
(2006) [X, not reviewed]; ERRATA MS-09 (ATM cubic, smallest positive root, z/x(z) stability, rho_risk / nu_risk
names), MS-12, MS-27, MS-35 (branch rule, breakdown), MS-36 (vega conventions), GV-02 (rho_b).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.arrays import all_scalar, as_real_array, finalize, to_output
from .._util.validate import check_finite_or_nan, check_right
from ..core.result import GreekVector, PricingResult
from ..greeks import bsm as _bsm

__all__ = [
    "DELTA_CONVENTIONS", "RISK_HOLDS", "SABR_CODES", "Z_SERIES", "NU_MAX", "MEASURE", "MODEL_ID",
    "SABRDensityWarning", "SABRParams", "hagan_vol", "hagan_atm_vol", "alpha_from_atm", "price",
    "sabr_risks", "SABRRisks", "density_check", "DensityCheck", "backbone_beta", "BackboneFit", "fit_smile",
]

#: delta conventions of ``price(..., delta_convention=)`` (SB6; Greeks land at G5)
DELTA_CONVENTIONS: tuple[str, ...] = ("alpha_fixed", "atm_fixed", "sticky_strike", "bartlett")
#: what ``sabr_risks`` holds fixed (SB8; lands at G5)
RISK_HOLDS: tuple[str, ...] = ("alpha", "atm")
#: per-cell reason codes
SABR_CODES: tuple[str, ...] = ("ok", "hagan_expansion_breakdown", "nan_input", "no_positive_root",
                               "sigma_atm_above_branch_max")
#: |z| below which z/x(z) is evaluated by its series (SB3)
Z_SERIES = 1e-6
#: upper bound of ν in fits (SB9)
NU_MAX = 5.0
MEASURE = "Q-model:sabr"
MODEL_ID = "sabr"
FORMULA = "hagan2002_lognormal"
VOL_BASIS = "model:sabr:sigma_b"

_ROOT_IM_TOL = 1e-10
#: density_check: grid nodes closer than this relative gap are merged (one strike; G10 regression)
_NODE_MERGE_REL = 1e-12
_CODE_DTYPE = "<U26"
_SHIFTED = ("shifted SABR for non-positive forwards or strikes is deferred (catalog MS.C27); this module is "
            "lognormal SABR")


class SABRDensityWarning(UserWarning):
    """The SABR (Hagan) smile implies a negative risk-neutral density somewhere on the checked grid (SB10)."""


# --------------------------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------------------------- #
def _real(x: Any, name: str) -> np.ndarray:
    a = as_real_array(x, name)
    check_finite_or_nan(**{name: a})
    return a


def _any(mask) -> bool:
    return bool(np.any(mask))


def _check_positive(a: np.ndarray, name: str, extra: str = "") -> None:
    with np.errstate(invalid="ignore"):
        if _any(a <= 0.0):
            raise ValueError(f"{name} must be > 0{extra}")


def _check_params(alpha, beta, rho, nu) -> tuple[np.ndarray, ...]:
    a, b, p, n = _real(alpha, "alpha"), _real(beta, "beta"), _real(rho, "rho"), _real(nu, "nu")
    with np.errstate(invalid="ignore"):
        if _any(a <= 0.0):
            raise ValueError("alpha must be > 0 (units F^(1 - beta))")
        if _any((b < 0.0) | (b > 1.0)):
            raise ValueError("beta must lie in [0, 1]")
        if _any((p <= -1.0) | (p >= 1.0)):
            raise ValueError("rho must lie in the open interval (-1, 1)")
        if _any(n < 0.0):
            raise ValueError("nu must be >= 0 (annualized vol-of-vol, decimal)")
    return a, b, p, n


def _check_F(F) -> np.ndarray:
    Fa = _real(F, "F")
    _check_positive(Fa, "forward F", f"; {_SHIFTED}")
    return Fa


def _check_K(K) -> np.ndarray:
    Ka = _real(K, "K")
    _check_positive(Ka, "strike K", f"; {_SHIFTED}")
    return Ka


def _check_T(T) -> np.ndarray:
    Ta = _real(T, "T")
    with np.errstate(invalid="ignore"):
        if _any(Ta < 0.0):
            raise ValueError("time to expiry T must be >= 0 (years, ACT/365F)")
    return Ta


def _scalar_param(x: Any, name: str) -> float:
    """A contract term of ``SABRParams``: a finite real scalar (no bool, no NaN, no array)."""
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a real scalar, got {x!r}")
    v = float(as_real_array(x, name))
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +/-inf are not valid parameters), got {v!r}")
    return v


# --------------------------------------------------------------------------------------------- #
# parameters
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class SABRParams:
    """SABR parameters (α, β, ρ, ν), a validated value type (SB9).

    α > 0 (units F^{1−β}), 0 ≤ β ≤ 1, −1 < ρ < 1, ν ≥ 0 (annualized vol-of-vol, decimal); finite real
    scalars (bool, NaN and ±inf raise ValueError naming the field). Stored as Python floats. ``as_kwargs()``
    gives ``{"alpha", "beta", "rho", "nu"}`` for ``hagan_vol`` / ``price``."""

    alpha: float
    beta: float
    rho: float
    nu: float

    def __post_init__(self) -> None:
        vals = {k: _scalar_param(getattr(self, k), k) for k in ("alpha", "beta", "rho", "nu")}
        _check_params(vals["alpha"], vals["beta"], vals["rho"], vals["nu"])
        for k, v in vals.items():
            object.__setattr__(self, k, v)

    def as_kwargs(self) -> dict[str, float]:
        return {"alpha": self.alpha, "beta": self.beta, "rho": self.rho, "nu": self.nu}


# --------------------------------------------------------------------------------------------- #
# Hagan formula
# --------------------------------------------------------------------------------------------- #
def _zx(z: np.ndarray, rho: np.ndarray) -> np.ndarray:
    """z / x(z) without cancellation (SB3), real float arrays (broadcast)."""
    z, rho = np.broadcast_arrays(z, rho)
    with np.errstate(all="ignore"):
        small = np.abs(z) < Z_SERIES
        zz = np.where(small, 1.0, z)
        s = np.sqrt(1.0 - 2.0 * rho * zz + zz * zz)
        x_pos = np.log1p(((zz * zz - 2.0 * rho * zz) / (s + 1.0) + zz) / (1.0 - rho))
        x_neg = np.log((1.0 + rho) / (s - zz + rho))
        x = np.where(zz < -1.0, x_neg, x_pos)
        ratio = zz / x
        series = 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho * rho) / 12.0 * z * z
        return np.where(small, series, ratio)


def _hagan_terms(K, F, T, a, b, p, n):
    """σ_B, correction factor, ∂σ_B/∂T (at fixed K, F and parameters) and codes (broadcast)."""
    K, F, T, a, b, p, n = np.broadcast_arrays(K, F, T, a, b, p, n)
    with np.errstate(all="ignore"):
        omb = 1.0 - b
        L = np.log(F) - np.log(K)
        m = np.exp(0.5 * omb * (np.log(F) + np.log(K)))           # (FK)^{(1-beta)/2}, no F*K overflow
        L2 = L * L
        denom = m * (1.0 + omb * omb / 24.0 * L2 + omb**4 / 1920.0 * L2 * L2)
        z = n / a * m * L
        slope = omb * omb * a * a / (24.0 * m * m) + p * b * n * a / (4.0 * m) + (2.0 - 3.0 * p * p) / 24.0 * n * n
        fac = 1.0 + slope * T
        lead = a / denom * _zx(z, p)
        vol = lead * fac
        nan_in = np.isnan(K) | np.isnan(F) | np.isnan(T) | np.isnan(a) | np.isnan(b) | np.isnan(p) | np.isnan(n)
        bad = ~nan_in & (~(fac > 0.0) | ~(vol > 0.0) | ~np.isfinite(vol))
        dvol_dT = np.where(bad | nan_in, np.nan, lead * slope)
    codes = np.full(vol.shape, "ok", dtype=_CODE_DTYPE)
    codes[bad] = "hagan_expansion_breakdown"
    codes[nan_in] = "nan_input"
    vol = np.where(bad | nan_in, np.nan, vol)
    fac = np.where(nan_in, np.nan, fac)
    return vol, fac, dvol_dT, codes


def _hagan(K, F, T, a, b, p, n):
    """σ_B, correction factor and codes on validated float arrays (broadcast)."""
    vol, fac, _, codes = _hagan_terms(K, F, T, a, b, p, n)
    return vol, fac, codes


def _code_out(codes: np.ndarray, scalar: bool):
    return str(codes.reshape(-1)[0]) if scalar else codes


def hagan_vol(K, F, T, alpha, beta, rho, nu, *, return_info: bool = False):
    """Hagan (2002) eq. (2.17a) lognormal Black vol σ_B(K, F) (decimal, annualized) [R-exact].

    Arguments broadcast (R1). The z/x(z) factor uses the cancellation-free form of SB3 (module docstring).
    Breakdown cells (correction factor ≤ 0, σ_B ≤ 0 or non-finite) are NaN with code
    ``"hagan_expansion_breakdown"`` (SB4); NaN inputs give NaN with ``"nan_input"``.

    ``return_info=True`` returns ``(sigma_B, info)`` with ``info["code"]`` (per cell, ``SABR_CODES``),
    ``info["correction_factor"]`` (per cell), ``n_breakdown``, ``n_nan_input``, ``formula``
    (``"hagan2002_lognormal"``), ``measure`` (``"Q-model:sabr"``) and ``model_id`` (``"sabr"``).

    Sources: Hagan et al. (2002) eq. (2.17a); spec SPEC_DERIVATIVES_LAB §3.9; contract SB3, SB4, SB9; ERRATA
    MS-09, MS-35."""
    scalar = all_scalar(K, F, T, alpha, beta, rho, nu)
    Ka, Fa, Ta = _check_K(K), _check_F(F), _check_T(T)
    a, b, p, n = _check_params(alpha, beta, rho, nu)
    vol, fac, codes = _hagan(Ka, Fa, Ta, a, b, p, n)
    out = to_output(vol, scalar)
    if not return_info:
        return out
    info = {"code": _code_out(codes, scalar), "correction_factor": to_output(fac, scalar),
            "n_breakdown": int(np.count_nonzero(codes == "hagan_expansion_breakdown")),
            "n_nan_input": int(np.count_nonzero(codes == "nan_input")),
            "formula": FORMULA, "measure": MEASURE, "model_id": MODEL_ID}
    return out, info


def hagan_atm_vol(F, T, alpha, beta, rho, nu):
    """S3 ATM vol σ_ATM = σ_B(F, F) = (α/F^{1−β})·{1 + [(1−β)²α²/(24F^{2−2β}) + ρβνα/(4F^{1−β}) +
    (2 − 3ρ²)ν²/24]·T} (decimal, annualized) [R-exact]. R1. A non-positive correction factor (or a
    non-positive / non-finite result) gives NaN (SB4, MS-35; the cell code is visible through
    ``hagan_vol(F, F, ..., return_info=True)``).

    Sources: Hagan et al. (2002) eq. (2.18) / S3; contract SB4, SB5; ERRATA MS-09, MS-35."""
    scalar = all_scalar(F, T, alpha, beta, rho, nu)
    Fa, Ta = _check_F(F), _check_T(T)
    a, b, p, n = _check_params(alpha, beta, rho, nu)
    Fa, Ta, a, b, p, n = np.broadcast_arrays(Fa, Ta, a, b, p, n)
    with np.errstate(all="ignore"):
        omb = 1.0 - b
        fb = np.exp(omb * np.log(Fa))                              # F^{1-beta}
        fac = 1.0 + (omb * omb * a * a / (24.0 * fb * fb) + p * b * n * a / (4.0 * fb)
                     + (2.0 - 3.0 * p * p) / 24.0 * n * n) * Ta
        vol = a / fb * fac
        bad = ~(fac > 0.0) | ~(vol > 0.0) | ~np.isfinite(vol)
        vol = np.where(bad, np.nan, vol)
    return to_output(vol, scalar)


# --------------------------------------------------------------------------------------------- #
# alpha from sigma_ATM (SB5, MS-09, MS-35)
# --------------------------------------------------------------------------------------------- #
def _strip(c: np.ndarray) -> np.ndarray:
    i = 0
    while i < c.size - 1 and c[i] == 0.0:
        i += 1
    return c[i:]


def _solve_alpha_cell(s_atm: float, F: float, T: float, b: float, p: float, n: float):
    """One cell of the SB5 rule: (alpha, code, roots, alpha_crit, branch_max)."""
    omb = 1.0 - b
    fb = math.exp(omb * math.log(F))
    c3 = omb * omb * T / (24.0 * fb * fb)
    c2 = p * b * n * T / (4.0 * fb)
    c1 = 1.0 + (2.0 - 3.0 * p * p) * n * n * T / 24.0
    poly = _strip(np.array([c3, c2, c1, -s_atm * fb]))
    roots = np.roots(poly) if poly.size > 1 else np.array([], dtype=complex)
    roots = np.asarray(roots, dtype=complex)
    dpoly = _strip(np.array([3.0 * c3, 2.0 * c2, c1]))
    stat = np.asarray(np.roots(dpoly) if dpoly.size > 1 else np.array([], dtype=complex), dtype=complex)
    stat_real = stat[np.abs(stat.imag) <= _ROOT_IM_TOL * np.abs(stat)].real
    # only a local maximum (g'' = 6 c3 a + 2 c2 < 0) ends the increasing branch; with c1 < 0 the one
    # positive stationary point is a minimum and the increasing branch lies beyond it (review R1-SS-04,
    # MS-35 clarification)
    stat_pos = stat_real[(stat_real > 0.0) & (6.0 * c3 * stat_real + 2.0 * c2 < 0.0)]
    alpha_crit = float(stat_pos.min()) if stat_pos.size else math.inf
    if math.isfinite(alpha_crit):
        ac = alpha_crit
        branch_max = float((c3 * ac**3 + c2 * ac**2 + c1 * ac) / fb)
    else:
        branch_max = math.inf
    real = roots[np.abs(roots.imag) <= _ROOT_IM_TOL * np.abs(roots)].real
    ok = real[(real > 0.0) & (real < alpha_crit) & (3.0 * c3 * real * real + 2.0 * c2 * real + c1 > 0.0)]
    if ok.size:
        return float(ok.min()), "ok", roots, alpha_crit, branch_max
    code = "sigma_atm_above_branch_max" if math.isfinite(alpha_crit) else "no_positive_root"
    return math.nan, code, roots, alpha_crit, branch_max


def alpha_from_atm(sigma_atm, F, T, beta, rho, nu, *, return_info: bool = False):
    """α such that the S3 ATM vol equals ``sigma_atm`` (SB5; ERRATA MS-09, MS-35) [R-exact].

    Solves c3α³ + c2α² + c1α − σ_ATM·F^{1−β} = 0 (module docstring) and takes the smallest positive real
    root with g′ > 0 strictly below α_crit, the first positive local maximum of the cubic g(α) (the branch
    on which σ_ATM(α) increases; a stationary minimum, as when c1 < 0, does not end it). Otherwise NaN
    with code ``"sigma_atm_above_branch_max"`` (σ_ATM above the maximum g(α_crit)/F^{1−β} reachable on that
    branch) or ``"no_positive_root"``. NaN inputs give NaN with ``"nan_input"``. R1 over all inputs; one
    ``np.roots`` call per cell.

    ``return_info=True`` returns ``(alpha, info)``: ``code``, ``branch_max`` (maximum reachable σ_ATM, inf
    when the branch is unbounded), ``alpha_crit`` (inf when none) per cell, and ``roots`` (the complex root
    set: an ndarray for scalar input, an object array of ndarrays otherwise).

    Sources: spec SPEC_DERIVATIVES_LAB §3.9, §6.8; Hagan et al. (2002) S3; contract SB5; ERRATA MS-09,
    MS-35."""
    scalar = all_scalar(sigma_atm, F, T, beta, rho, nu)
    s = _real(sigma_atm, "sigma_atm")
    _check_positive(s, "sigma_atm", " (decimal ATM vol)")
    Fa, Ta = _check_F(F), _check_T(T)
    _, b, p, n = _check_params(1.0, beta, rho, nu)
    s, Fa, Ta, b, p, n = np.broadcast_arrays(s, Fa, Ta, b, p, n)
    shape = s.shape
    alpha = np.full(shape, np.nan)
    crit = np.full(shape, np.nan)
    bmax = np.full(shape, np.nan)
    codes = np.full(shape, "nan_input", dtype=_CODE_DTYPE)
    roots = np.empty(shape, dtype=object)
    for idx in np.ndindex(shape):
        cell = (s[idx], Fa[idx], Ta[idx], b[idx], p[idx], n[idx])
        if any(math.isnan(v) for v in cell):
            roots[idx] = np.array([], dtype=complex)
            continue
        alpha[idx], codes[idx], roots[idx], crit[idx], bmax[idx] = _solve_alpha_cell(*(float(v) for v in cell))
    out = to_output(alpha, scalar)
    if not return_info:
        return out
    info = {"code": _code_out(codes, scalar), "branch_max": to_output(bmax, scalar),
            "alpha_crit": to_output(crit, scalar), "roots": roots.reshape(-1)[0] if scalar else roots}
    return out, info


# --------------------------------------------------------------------------------------------- #
# Greeks engine (SB3, SB6-SB8): central differences of the stable-form sigma_B
# --------------------------------------------------------------------------------------------- #
_H_REL = 1e-4                       # h_F = 1e-4 F, h_alpha = 1e-4 alpha (SB3)
_H_ABS = 1e-4                       # h_rho = h_nu = 1e-4 (SB3)
_RHO_EDGE = 1e-12                   # rho +/- h kept inside (-1, 1)
_H_GAMMA_WIDTH = 1e-3               # gamma step cap: h_F <= 1e-3 F sigma_B sqrt(T) (review R1-SS-05)

_UNITS = {
    "delta": "dV/dF per 1.00 of the forward F (forward delta; spot delta = exp((r - q) T) x forward delta), "
             "along diagnostics['delta_convention']",
    "gamma": "d(delta)/dF per 1.00 of the forward F, along the delta convention",
    "vega": "dV/d(sigma_B) per 1.00 of the Hagan Black vol sigma_B (vega_kind 'sigma', sticky strike)",
    "theta": "dV/dt per calendar year at fixed F and SABR parameters (sigma_B's T-dependence included)",
    "rho": "dV/dr per 1.00 of rate at fixed F (= -T V)",
    "rho_b": "dV/dr per 1.00 of rate at fixed F (= -T V; ERRATA GV-02)",
    "delta_alpha_fixed": "dV/dF per 1.00 of F, alpha held fixed (Hagan 2002; the default)",
    "delta_atm_fixed": "dV/dF per 1.00 of F, sigma_ATM held fixed (alpha re-solved)",
    "delta_sticky_strike": "dV/dF per 1.00 of F, sigma_B held fixed (Black delta; reference)",
    "delta_bartlett": "dV/dF per 1.00 of F, Bartlett (2006) correction rho nu / F^beta [X, project extension]",
    "vega_hagan": "dV/d(sigma_ATM) per 1.00 of sigma_ATM (= (dV/dalpha)/(dsigma_ATM/dalpha))",
    "vega_alpha": "dV/dalpha per 1.00 of alpha (alpha in F^(1 - beta) units)",
    "vega_proportional": "price per 1.00 of sigma_ATM, proportional approximation vega_B sigma_B / sigma_ATM "
                         "(Hagan 2002; an approximation, ERRATA MS-36)",
    "rho_risk": "price per 1.00 of rho",
    "nu_risk": "price per 1.00 of nu (annualized vol-of-vol, decimal)",
}
_DELTA_KEYS = {"alpha_fixed": "delta_alpha_fixed", "atm_fixed": "delta_atm_fixed",
               "sticky_strike": "delta_sticky_strike", "bartlett": "delta_bartlett"}


def _cd(fun, x, h, lo=None, hi=None):
    """Central difference with the actual step as denominator; steps clipped to [lo, hi]."""
    xp = x + h
    xm = x - h
    if hi is not None:
        xp = np.minimum(xp, hi)
    if lo is not None:
        xm = np.maximum(xm, lo)
    return (fun(xp) - fun(xm)) / (xp - xm)


def _black_pieces(F, K, T, r, sig, right):
    """Black-76 price and Greeks at fixed sigma (``dlab.greeks.bsm.black76``) as float arrays."""
    res = _bsm.black76(F, K, T, r, sig, right, True)
    g = res.greeks
    return {"price": np.asarray(res.price, float), "delta": np.asarray(g.delta, float),
            "gamma": np.asarray(g.gamma, float), "vega": np.asarray(g.vega, float),
            "theta": np.asarray(g.theta, float), "rho": np.asarray(g.rho, float),
            "warnings": list(res.diagnostics.get("warnings", []))}


def _deltas(F, K, T, r, a, b, p, n, right):
    """The four SB6 deltas at forward F (arrays broadcast), plus the pieces the vegas reuse."""
    with np.errstate(all="ignore"):
        sig = _hagan(K, F, T, a, b, p, n)[0]
        bl = _black_pieces(F, K, T, r, sig, right)
        hF = _H_REL * F
        ha = _H_REL * a
        dsdF = _cd(lambda x: _hagan(K, x, T, a, b, p, n)[0], F, hF)
        dsda = _cd(lambda x: _hagan(K, F, T, x, b, p, n)[0], a, ha)
        datm_dF = _cd(lambda x: _hagan(x, x, T, a, b, p, n)[0], F, hF)
        datm_da = _cd(lambda x: _hagan(F, F, T, x, b, p, n)[0], a, ha)
        vB = bl["vega"]
        d_alpha = bl["delta"] + vB * dsdF
        out = {"alpha_fixed": d_alpha,
               "atm_fixed": d_alpha + vB * dsda * (-datm_dF / datm_da),
               "sticky_strike": bl["delta"],
               "bartlett": d_alpha + vB * dsda * p * n / np.exp(b * np.log(F))}
    return out, {"sig": sig, "black": bl, "dsda": dsda, "datm_da": datm_da}


def _sensitivities(F, K, T, r, a, b, p, n, right, conv, *, hold="alpha", want_gamma=True):
    """Every SB6-SB8 sensitivity on broadcast float arrays (shape of the broadcast; NaN cells propagate)."""
    deltas, aux = _deltas(F, K, T, r, a, b, p, n, right)
    sig, bl, dsda, datm_da = aux["sig"], aux["black"], aux["dsda"], aux["datm_da"]
    vB = bl["vega"]
    with np.errstate(all="ignore"):
        sig_atm = _hagan(F, F, T, a, b, p, n)[0]
        dsdT = _hagan_terms(K, F, T, a, b, p, n)[2]
        rho_lo, rho_hi = -1.0 + _RHO_EDGE, 1.0 - _RHO_EDGE
        dsdp = _cd(lambda x: _hagan(K, F, T, a, b, x, n)[0], p, _H_ABS, rho_lo, rho_hi)
        dsdn = _cd(lambda x: _hagan(K, F, T, a, b, p, x)[0], n, _H_ABS, 0.0)
        out = {
            "deltas": deltas, "price": bl["price"], "sigma_b": sig, "sigma_atm": sig_atm, "vega": vB,
            "theta": bl["theta"] - vB * dsdT, "rho": bl["rho"],
            "vega_alpha": vB * dsda, "vega_hagan": vB * dsda / datm_da, "vega_proportional": vB * sig / sig_atm,
            "warnings": bl["warnings"],
        }
        if hold == "alpha":
            out["rho_risk"] = vB * dsdp
            out["nu_risk"] = vB * dsdn
        else:                                    # sigma_ATM held: d alpha = -(dsigma_ATM/dx)/(dsigma_ATM/dalpha) dx
            datm_dp = _cd(lambda x: _hagan(F, F, T, a, b, x, n)[0], p, _H_ABS, rho_lo, rho_hi)
            datm_dn = _cd(lambda x: _hagan(F, F, T, a, b, p, x)[0], n, _H_ABS, 0.0)
            ratio = dsda / datm_da
            off_branch = ~(datm_da > 0.0)        # alpha not on the increasing sigma_ATM(alpha) branch (SB5)
            out["rho_risk"] = np.where(off_branch, np.nan, vB * (dsdp - ratio * datm_dp))
            out["nu_risk"] = np.where(off_branch, np.nan, vB * (dsdn - ratio * datm_dn))
            out["off_branch"] = off_branch & np.isfinite(sig)
        if want_gamma:
            if conv == "sticky_strike":
                gamma = bl["gamma"]
            else:
                # h_F = 1e-4 F, capped at _H_GAMMA_WIDTH x the smile width F sigma_B sqrt(T): at very short
                # expiries 1e-4 F is not small against the width of the Black gamma and the difference
                # would be low by a plausible-looking amount (review R1-SS-05; 4% at T = 1e-6)
                width = F * sig * np.sqrt(T)
                hF = np.where(np.isfinite(width) & (width > 0.0),
                              np.fmin(_H_REL * F, _H_GAMMA_WIDTH * width), _H_REL * F)
                up = _deltas(F + hF, K, T, r, a, b, p, n, right)[0][conv]
                dn = _deltas(F - hF, K, T, r, a, b, p, n, right)[0][conv]
                gamma = (up - dn) / ((F + hF) - (F - hF))
            out["gamma"] = np.where(T > 0.0, gamma, bl["gamma"])     # T = 0: Black limits (R2 Dirac NaN)
    return out


def _check_right_arg(right) -> None:
    if np.ndim(right) == 0:
        check_right(right)
    else:
        r = np.asarray(right)
        if r.dtype.kind not in "UO" or not np.all(np.isin(r, ("call", "put"))):
            raise ValueError(f"right must be 'call', 'put' or an array of those, got {right!r}")


def _prepare_inputs(F, K, T, r, alpha, beta, rho, nu):
    Fa, Ka, Ta = _check_F(F), _check_K(K), _check_T(T)
    ra = _real(r, "r")
    a, b, p, n = _check_params(alpha, beta, rho, nu)
    return np.broadcast_arrays(Fa, Ka, Ta, ra, a, b, p, n)


def _codes_with_rate(K, F, T, a, b, p, n, r):
    codes = _hagan(K, F, T, a, b, p, n)[2]
    with np.errstate(all="ignore"):
        return np.where((codes == "ok") & np.isnan(r), "nan_input", codes).astype(_CODE_DTYPE)


# --------------------------------------------------------------------------------------------- #
# price
# --------------------------------------------------------------------------------------------- #
def price(F, K, T, r, alpha, beta, rho, nu, right="call", greeks: bool = False, *,
          delta_convention: str = "alpha_fixed") -> PricingResult:
    """European option under SABR: Black-76 at the Hagan vol σ_B(K, F) (contract SB2, §6.1) [R-exact].

    V = e^{−rT}·w·[F N(w d1) − K N(w d2)], d1 = [ln(F/K) + σ_B²T/2]/(σ_B√T). Forward-based (no q): deltas
    and gamma are with respect to F; a spot-based caller converts with spot delta = e^{(r−q)T}·Δ_F. R1 over
    all numeric inputs. measure ``"Q-model:sabr"``, model_id ``"sabr"``; diagnostics: ``formula``
    ``"hagan2002_lognormal"``, ``delta_convention``, ``vol_basis`` ``"model:sabr:sigma_b"``, ``sigma_b`` (per
    cell), ``codes`` (per cell, ``SABR_CODES``), ``n_breakdown``, ``n_nan_input``. Breakdown cells (SB4) and
    NaN inputs give NaN prices (and NaN Greeks).

    ``greeks=True`` (SB6–SB8; raw calculus, central differences of the stable-form σ_B, SB3):
        delta  the selected ``delta_convention`` (default ``"alpha_fixed"``, Hagan's α-fixed delta
               ∂B/∂F + vega_B·∂σ_B/∂F);
        gamma  the central difference (h_F = min(1e-4·F, 1e-3·F·σ_B·√T)) of the selected delta
               (``"sticky_strike"``: the Black gamma at fixed σ_B, the same limit in closed form);
        vega   the Black vega ∂V/∂σ_B at fixed σ_B, per 1.00 of σ_B, ``vega_kind="sigma"``;
        theta  ∂V/∂t per calendar year at fixed F and parameters, σ_B's T-dependence included
               (Black theta − vega_B·∂σ_B/∂T, ∂σ_B/∂T analytic);
        rho    ∂V/∂r at fixed F = −T·V; ``epsilon``, ``vanna`` and ``volga`` are None (SB8: ∂V/∂ρ and ∂V/∂ν
               are ``rho_risk`` / ``nu_risk``, never vanna / volga).
    extras: ``delta_alpha_fixed``, ``delta_atm_fixed``, ``delta_sticky_strike``, ``delta_bartlett``,
    ``vega_hagan``, ``vega_alpha``, ``vega_proportional``, ``rho_risk``, ``nu_risk`` (α held; σ_ATM-held risks
    via ``sabr_risks(hold="atm")``) and ``rho_b`` (= −T·V); units in ``diagnostics["sensitivity_units"]``.
    At T = 0 the Greeks are the Black-76 limits (R2: gamma and theta NaN at K = F with a diagnostics warning,
    ``diagnostics["warnings"]``). A cell whose bumped evaluation breaks down (SB4) has NaN Greeks.

    ``delta_convention`` must be one of ``DELTA_CONVENTIONS``.

    Sources: contract SB1–SB4, SB6–SB9, §6.1; spec SPEC_DERIVATIVES_LAB §3.9; Hagan et al. (2002) eq. (2.17a)
    and §3 (α-fixed delta, vegas); ERRATA MS-09, MS-35, MS-36, GV-02."""
    if not isinstance(greeks, (bool, np.bool_)):
        raise ValueError(f"greeks must be a bool, got {greeks!r}")
    if not isinstance(delta_convention, str) or delta_convention not in DELTA_CONVENTIONS:
        raise ValueError(f"delta_convention must be one of {DELTA_CONVENTIONS}, got {delta_convention!r}")
    _check_right_arg(right)
    scalar = all_scalar(F, K, T, r, alpha, beta, rho, nu, right)
    Fa, Ka, Ta, ra, a, b, p, n = _prepare_inputs(F, K, T, r, alpha, beta, rho, nu)
    sig, _, codes = _hagan(Ka, Fa, Ta, a, b, p, n)
    with np.errstate(all="ignore"):
        codes = np.where((codes == "ok") & np.isnan(ra), "nan_input", codes).astype(_CODE_DTYPE)
    res = _bsm.black76(Fa, Ka, Ta, ra, sig, right, False)
    px = np.asarray(res.price, dtype=float)
    shape = px.shape
    codes = np.broadcast_to(codes, shape)
    diag = {"formula": FORMULA, "delta_convention": delta_convention, "vol_basis": VOL_BASIS,
            "sigma_b": to_output(np.broadcast_to(sig, shape), scalar, shape=None if scalar else shape),
            "codes": _code_out(np.array(codes), scalar),
            "n_breakdown": int(np.count_nonzero(codes == "hagan_expansion_breakdown")),
            "n_nan_input": int(np.count_nonzero(codes == "nan_input"))}
    gv = None
    if greeks:
        args = [np.broadcast_to(x, shape) for x in (Fa, Ka, Ta, ra, a, b, p, n)]
        R = np.broadcast_to(np.asarray(right), shape) if np.ndim(right) else right
        sens = _sensitivities(*args, R, delta_convention)

        def cell(x):
            return to_output(np.broadcast_to(x, shape), scalar, shape=None if scalar else shape)

        extras = {key: cell(sens["deltas"][conv]) for conv, key in _DELTA_KEYS.items()}
        for key in ("vega_hagan", "vega_alpha", "vega_proportional", "rho_risk", "nu_risk"):
            extras[key] = cell(sens[key])
        extras["rho_b"] = cell(sens["rho"])
        gv = GreekVector(delta=sens["deltas"][delta_convention], gamma=sens["gamma"], vega=sens["vega"],
                         theta=sens["theta"], rho=sens["rho"], extras=extras, vega_kind="sigma")
        diag["sensitivity_units"] = dict(_UNITS)
        diag["warnings"] = sens["warnings"]
    out = PricingResult(px, gv, None, diag, measure=MEASURE, model_id=MODEL_ID)
    return finalize(out, scalar, shape=None if scalar else shape)


# --------------------------------------------------------------------------------------------- #
# risks (SB8)
# --------------------------------------------------------------------------------------------- #
def _ro(x, scalar: bool, shape):
    v = to_output(np.broadcast_to(x, shape), scalar, shape=None if scalar else shape)
    if not scalar:
        v.setflags(write=False)
    return v


@dataclass(frozen=True, kw_only=True, eq=False)
class SABRRisks:
    """SABR sensitivities of one ``sabr_risks`` call (SB6–SB8), each R1-shaped (Python floats for all-scalar
    input, read-only arrays otherwise).

    ``deltas``: {convention: ∂V/∂F} over ``DELTA_CONVENTIONS``; ``vega_black`` (∂V/∂σ_B), ``vega_hagan``,
    ``vega_alpha``, ``vega_proportional`` (SB7); ``rho_risk`` = ∂V/∂ρ, ``nu_risk`` = ∂V/∂ν holding ``hold``
    (``"alpha"``: the literal partials; ``"atm"``: σ_ATM held, α re-solved). ``units`` per field; measure
    ``"Q-model:sabr"``; diagnostics: codes (per cell), sigma_b, sigma_atm, n_breakdown, n_off_branch."""

    deltas: Mapping[str, Any]
    vega_black: Any
    vega_hagan: Any
    vega_alpha: Any
    vega_proportional: Any
    rho_risk: Any
    nu_risk: Any
    hold: str
    units: Mapping[str, str]
    measure: str
    diagnostics: Mapping[str, Any]


def sabr_risks(F, K, T, r, alpha, beta, rho, nu, right="call", *, hold: str = "alpha") -> SABRRisks:
    """SABR deltas, vegas and the ρ / ν risks (SB6–SB8) [M].

    ``hold="alpha"`` (default): rho_risk = vega_B·∂σ_B/∂ρ and nu_risk = vega_B·∂σ_B/∂ν at fixed α (the literal
    partials, as the ``price(greeks=True)`` extras). ``hold="atm"``: σ_ATM is held and α re-solved along the SB5
    branch, dα/dx = −(∂σ_ATM/∂x)/(∂σ_ATM/∂α) (the implicit-function derivative of the re-solve), so
    rho_risk = vega_B·(∂σ_B/∂ρ − (∂σ_B/∂α)(∂σ_ATM/∂ρ)/(∂σ_ATM/∂α)), likewise ν; it vanishes at K = F. A cell
    whose α is not on the increasing branch (∂σ_ATM/∂α ≤ 0) gets NaN risks with code
    ``"sigma_atm_above_branch_max"``. Deltas and vegas do not depend on ``hold``. Units: ``units`` ("price per
    1.00 of rho", "price per 1.00 of nu (annualized vol-of-vol, decimal)", ...). Input policy as ``price``;
    unknown ``hold`` raises ValueError naming hold.

    Sources: contract SB6–SB8, §6.1, §6.2 SB-G10; Hagan et al. (2002) §3; ERRATA MS-09, MS-36."""
    if not isinstance(hold, str) or hold not in RISK_HOLDS:
        raise ValueError(f"hold must be one of {RISK_HOLDS}, got {hold!r}")
    _check_right_arg(right)
    scalar = all_scalar(F, K, T, r, alpha, beta, rho, nu, right)
    args = _prepare_inputs(F, K, T, r, alpha, beta, rho, nu)
    shape = np.broadcast_shapes(args[0].shape, np.shape(right))
    args = [np.broadcast_to(x, shape) for x in args]
    R = np.broadcast_to(np.asarray(right), shape) if np.ndim(right) else right
    sens = _sensitivities(*args, R, "alpha_fixed", hold=hold, want_gamma=False)
    Fa, Ka, Ta, ra, a, b, p, n = args
    codes = np.array(np.broadcast_to(_codes_with_rate(Ka, Fa, Ta, a, b, p, n, ra), shape))
    n_off = 0
    if hold == "atm":
        off = np.broadcast_to(sens["off_branch"], shape) & (codes == "ok")
        codes[off] = "sigma_atm_above_branch_max"
        n_off = int(np.count_nonzero(off))
    units = {"deltas": "dV/dF per 1.00 of the forward F under each convention (DELTA_CONVENTIONS)",
             "vega_black": _UNITS["vega"], "vega_hagan": _UNITS["vega_hagan"], "vega_alpha": _UNITS["vega_alpha"],
             "vega_proportional": _UNITS["vega_proportional"], "rho_risk": _UNITS["rho_risk"],
             "nu_risk": _UNITS["nu_risk"]}
    code_out = _code_out(codes, scalar)
    if not scalar:
        code_out.setflags(write=False)
    diag = {"codes": code_out, "sigma_b": _ro(sens["sigma_b"], scalar, shape),
            "sigma_atm": _ro(sens["sigma_atm"], scalar, shape),
            "n_breakdown": int(np.count_nonzero(codes == "hagan_expansion_breakdown")),
            "n_nan_input": int(np.count_nonzero(codes == "nan_input")), "n_off_branch": n_off,
            "formula": FORMULA, "vol_basis": VOL_BASIS, "model_id": MODEL_ID,
            "hold_method": "implicit_function" if hold == "atm" else "partial"}
    return SABRRisks(
        deltas=MappingProxyType({c: _ro(sens["deltas"][c], scalar, shape) for c in DELTA_CONVENTIONS}),
        vega_black=_ro(sens["vega"], scalar, shape), vega_hagan=_ro(sens["vega_hagan"], scalar, shape),
        vega_alpha=_ro(sens["vega_alpha"], scalar, shape),
        vega_proportional=_ro(sens["vega_proportional"], scalar, shape),
        rho_risk=_ro(sens["rho_risk"], scalar, shape), nu_risk=_ro(sens["nu_risk"], scalar, shape), hold=hold,
        units=MappingProxyType(units), measure=MEASURE, diagnostics=MappingProxyType(diag))


# --------------------------------------------------------------------------------------------- #
# density check (SB10)
# --------------------------------------------------------------------------------------------- #
def _contract_scalar(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a real scalar, got {x!r}")
    v = float(as_real_array(x, name))
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


@dataclass(frozen=True, kw_only=True, eq=False)
class DensityCheck:
    """The SB10 wing guard: the risk-neutral density of the SABR (Hagan) smile on a log-strike grid.

    ``K`` (the interior grid strikes), ``density`` = e^{rT}∂²C/∂K² there (read-only arrays); ``min_density`` and
    ``K_at_min``; ``negative_intervals`` (maximal runs of negative density, ends at the linearly interpolated
    zero crossings between adjacent nodes, a grid end when the run touches it); ``mass`` (trapezoid integral
    over the grid); ``passed`` (no negative and no NaN value); measure ``"Q-model:sabr"``."""

    K: np.ndarray
    density: np.ndarray
    min_density: float
    K_at_min: float
    negative_intervals: tuple[tuple[float, float], ...]
    mass: float
    passed: bool
    measure: str
    diagnostics: Mapping[str, Any]


def _negative_intervals(K: np.ndarray, d: np.ndarray) -> tuple[tuple[float, float], ...]:
    neg = d < 0.0
    out = []
    i, m = 0, K.size
    while i < m:
        if not neg[i]:
            i += 1
            continue
        j = i
        while j + 1 < m and neg[j + 1]:
            j += 1
        lo = K[0] if i == 0 else K[i - 1] - d[i - 1] * (K[i] - K[i - 1]) / (d[i] - d[i - 1])
        hi = K[-1] if j == m - 1 else K[j] - d[j] * (K[j + 1] - K[j]) / (d[j + 1] - d[j])
        out.append((float(lo), float(hi)))
        i = j + 1
    return tuple(out)


def density_check(F, T, r, alpha, beta, rho, nu, *, strikes=None, span=6.0, n=401, warn=True) -> DensityCheck:
    """Risk-neutral density of the Hagan smile (SB10; the spec §3.9 wing guard) [M].

    Grid: K = F·exp(linspace(−span·s, span·s, n)) ∪ ``strikes`` (the quote strikes; positive, finite), with
    s = σ_ATM√T (nodes within 1e-12 relative of each other are merged: one strike). Density: e^{rT}·∂²C/∂K²
    by ``dlab.measures.q_density_from_calls`` (exact three-point weights on the non-uniform grid) on the Black-76 calls at σ_B(K), relabelled ``"Q-model:sabr"``; it is defined at the
    interior nodes. Any negative value gives ``passed=False``, a diagnostic and (``warn=True``) one
    ``SABRDensityWarning``. A grid cell whose σ_B breaks down (SB4) gives NaN density there (counted;
    ``passed=False``); a breakdown at K = F (no σ_ATM, no grid) gives an empty check with ``passed=False`` and
    code ``"hagan_expansion_breakdown"``.

    Inputs are scalars (outside R1): F > 0, T > 0 (a density needs time), finite r, the SB9 parameter domain,
    span > 0, an integer n ≥ 3, a bool warn; violations raise ValueError naming the argument.

    Limitations: a finite-difference density on a grid; a negative region narrower than the grid spacing can be
    missed (refine ``n``); the far-wing values are second differences of nearly linear prices and carry
    round-off of order eps·F/h².

    Sources: contract SB10, §6.2 SB-G11; spec SPEC_DERIVATIVES_LAB §3.9; Breeden-Litzenberger (1978)."""
    from ..measures import q_density_from_calls

    Fv = _contract_scalar(F, "F")
    if Fv <= 0.0:
        raise ValueError(f"forward F must be > 0; {_SHIFTED}")
    Tv = _contract_scalar(T, "T")
    if Tv <= 0.0:
        raise ValueError("T must be > 0 for a density check (years, ACT/365F)")
    rv = _contract_scalar(r, "r")
    prm = SABRParams(alpha=alpha, beta=beta, rho=rho, nu=nu)
    span_v = _contract_scalar(span, "span")
    if span_v <= 0.0:
        raise ValueError(f"span must be > 0, got {span_v!r}")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 3:
        raise ValueError(f"n must be an integer >= 3, got {n!r}")
    if not isinstance(warn, (bool, np.bool_)):
        raise ValueError(f"warn must be a bool, got {warn!r}")
    extra = np.zeros(0)
    if strikes is not None:
        extra = np.atleast_1d(np.asarray(as_real_array(strikes, "strikes"), float)).ravel()
        if not np.all(np.isfinite(extra)) or np.any(extra <= 0.0):
            raise ValueError("strikes must be finite and > 0")
    a, b, p, nu_ = prm.alpha, prm.beta, prm.rho, prm.nu
    s_atm = float(_hagan(Fv, Fv, Tv, a, b, p, nu_)[0])
    diag: dict[str, Any] = {"sigma_atm": s_atm, "span": span_v, "n": int(n), "n_quote_strikes": int(extra.size),
                            "r": rv, "method": "breeden_litzenberger_3point (measures.q_density_from_calls)",
                            "model_id": MODEL_ID}
    if not math.isfinite(s_atm):
        empty = np.zeros(0)
        empty.setflags(write=False)
        diag.update(code="hagan_expansion_breakdown", n_grid=0, n_negative=0, n_nan=0)
        return DensityCheck(K=empty, density=empty, min_density=math.nan, K_at_min=math.nan,
                            negative_intervals=(), mass=math.nan, passed=False, measure=MEASURE,
                            diagnostics=MappingProxyType(diag))
    s = s_atm * math.sqrt(Tv)
    Kg = np.unique(np.concatenate([Fv * np.exp(np.linspace(-span_v * s, span_v * s, int(n))), extra]))
    # nodes within rounding of each other (a quote strike one ulp from a grid node) are one strike: a second
    # difference over a ~1e-16 relative step is pure round-off (G10 regression)
    Kg = Kg[np.r_[True, np.diff(Kg) > _NODE_MERGE_REL * Kg[1:]]]
    sig, _, codes = _hagan(Kg, Fv, Tv, a, b, p, nu_)
    calls = np.asarray(_bsm.black76(Fv, Kg, Tv, rv, sig, "call", False).price, dtype=float)
    with np.errstate(all="ignore"):
        bl = q_density_from_calls(Kg, calls, Tv, rv)
    Ki = np.array(bl["strikes"], dtype=float)
    d = np.array(bl["density"], dtype=float)
    fin = np.isfinite(d)
    n_nan = int(np.count_nonzero(~fin))
    n_neg = int(np.count_nonzero(d[fin] < 0.0))
    if fin.any():
        j = int(np.flatnonzero(fin)[np.argmin(d[fin])])
        dmin, kmin = float(d[j]), float(Ki[j])
    else:
        dmin = kmin = math.nan
    intervals = _negative_intervals(Ki, np.where(fin, d, np.inf)) if n_neg else ()
    mass = float(bl["mass"]) if n_nan == 0 else math.nan
    passed = n_neg == 0 and n_nan == 0
    diag.update(code="ok" if passed else ("negative_density" if n_neg else "nan_density"), n_grid=int(Kg.size),
                n_negative=n_neg, n_nan=n_nan, n_breakdown_strikes=int(np.count_nonzero(codes != "ok")))
    if n_neg and warn:
        warnings.warn(SABRDensityWarning(
            f"SABR (Hagan) density is negative on {n_neg} of {Ki.size} grid strikes, intervals {intervals}, "
            f"minimum {dmin:.6g} at K {kmin:.6g} (alpha {a:g}, beta {b:g}, rho {p:g}, nu {nu_:g}, T {Tv:g})"),
            stacklevel=2)
    Ki.setflags(write=False)
    d.setflags(write=False)
    return DensityCheck(K=Ki, density=d, min_density=dmin, K_at_min=kmin, negative_intervals=intervals, mass=mass,
                        passed=passed, measure=MEASURE, diagnostics=MappingProxyType(diag))


# --------------------------------------------------------------------------------------------- #
# backbone (SB11)
# --------------------------------------------------------------------------------------------- #
_BACKBONE_NOTE = ("OLS of ln sigma_ATM on ln F (Hagan 2002 S5): beta_hat = 1 + slope. The S3 correction term "
                  "biases it at O(T) (exact only as T -> 0); inference on observed history (label 'P'); never "
                  "used inside fit_smile.")


@dataclass(frozen=True, kw_only=True, eq=False)
class BackboneFit:
    """``backbone_beta`` result: β̂ = 1 + slope of ln σ_ATM on ln F, its classical SE (s² = SSR/(n − 2)), the
    intercept, n, measure ``"P"`` and the O(T)-bias note."""

    beta: float
    se: float
    intercept: float
    n: int
    measure: str
    note: str


def backbone_beta(F, sigma_atm) -> BackboneFit:
    """Backbone estimate of β (SB11) [M]: OLS of ln σ_ATM on ln F over observed (F, σ_ATM) pairs (Hagan S5:
    σ_ATM ≈ αF^{β−1}), β̂ = 1 + slope, its classical SE (NaN for n = 2), the intercept and n; label ``"P"``.

    Inputs: equal-length 1-D sequences, F > 0 and σ_ATM > 0, at least two distinct forwards; ±inf raises
    naming the argument; a NaN pair gives NaN estimates (missing propagates, never dropped; the count is in
    the note). Outside R1 (a result object). Limitation: the S3 correction biases β̂ at O(T).

    Sources: contract SB11, §6.2 SB-G15; Hagan et al. (2002) S5."""
    x = np.asarray(as_real_array(F, "F"), float)
    y = np.asarray(as_real_array(sigma_atm, "sigma_atm"), float)
    check_finite_or_nan(F=x, sigma_atm=y)
    if x.ndim != 1 or y.ndim != 1 or x.size != y.size:
        raise ValueError(f"F and sigma_atm must be equal-length 1-D sequences, got shapes {x.shape}, {y.shape}")
    with np.errstate(invalid="ignore"):
        if np.any(x <= 0.0):
            raise ValueError(f"forward F must be > 0; {_SHIFTED}")
        if np.any(y <= 0.0):
            raise ValueError("sigma_atm must be > 0 (decimal ATM vol)")
    nn = int(x.size)
    if nn < 2:
        raise ValueError("F: the backbone needs at least two observations")
    n_nan = int(np.count_nonzero(np.isnan(x) | np.isnan(y)))
    if n_nan:
        return BackboneFit(beta=math.nan, se=math.nan, intercept=math.nan, n=nn, measure="P",
                           note=_BACKBONE_NOTE + f" {n_nan} NaN pair(s): estimates are NaN.")
    lx, ly = np.log(x), np.log(y)
    xm, ym = float(lx.mean()), float(ly.mean())
    sxx = float(((lx - xm) ** 2).sum())
    if not sxx > 0.0:
        raise ValueError("F: the backbone needs at least two distinct forwards")
    slope = float(((lx - xm) * (ly - ym)).sum() / sxx)
    icpt = ym - slope * xm
    resid = ly - icpt - slope * lx
    se = math.sqrt(float(resid @ resid) / (nn - 2) / sxx) if nn > 2 else math.nan
    return BackboneFit(beta=1.0 + slope, se=se, intercept=float(icpt), n=nn, measure="P", note=_BACKBONE_NOTE)


# --------------------------------------------------------------------------------------------- #
# fit delegate (SB1)
# --------------------------------------------------------------------------------------------- #
def fit_smile(quotes, *, beta, **kwargs):
    """Per-expiry SABR smile fit: a thin delegate to ``dlab.calibration.sabr.fit_smile`` (imported here, inside
    the function: ``dlab.vol`` never imports ``dlab.calibration`` at module level; SB1). SABR is a per-slice
    model: a ``scope`` other than ``"per_slice"`` raises ValueError naming scope (§6.1).

    Sources: contract SB1, SB9, §6.1."""
    scope = kwargs.pop("scope", "per_slice")
    if scope != "per_slice":
        raise ValueError(f"scope must be 'per_slice' for SABR (a per-expiry smile model), got {scope!r}")
    from ..calibration.sabr import fit_smile as _fit_smile

    return _fit_smile(quotes, beta=beta, **kwargs)
