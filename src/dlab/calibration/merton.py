"""Merton (1976) jump-diffusion calibration adapter (Phase 7, contract §5; tag [M]).

Purpose
    Fit the Merton jump-diffusion (σ, λ, μ_J, δ) to a ``QuoteSet`` of market implied vols through the
    model-agnostic harness ``dlab.calibration.least_squares`` (IV space, vega weights and a joint
    multi-expiry design by default: SPEC_DERIVATIVES_LAB §7 Confirmed "Merton: IV-space vega-weighted
    multi-expiry calibration"). The adapter supplies the pricer (``merton_model``), the variance-matched
    start (``merton_start``) and the spec-named jump-mean converter (``jump_mean_multiplier``).

Equations
    Pricing per slice (FT4; ERRATA VS-23, ME-15): r_τ = −ln(DF)/τ, q_τ = r_τ − ln(F/S)/τ, so model and
        quotes share the slice forward F; one ``models.merton.price`` call per right present in the slice
        with λ, μ_J and δ always passed explicitly (its defaults would otherwise apply silently).
    Merton series (models.merton): m = e^{μ_J + δ²/2}, λ' = λm, V = Σ_n Poisson(n; λ'τ) BS(σ_n, r_n),
        σ_n² = σ² + nδ²/τ, r_n = r − λ(m − 1) + n ln m/τ.
    Variance-matched start (FT3): σ0² = σ_ATM² − λ0(μ0² + δ0²) with (λ0, μ0, δ0) = (0.5, −0.05, 0.15);
        σ_ATM is the ATM IV (k = ln(K/F) = 0, IV linear in k between the two nodes bracketing 0) of the
        median-τ slice (the lower middle one for an even count). Floor case σ_ATM² − λ0(μ0² + δ0²) < 1e-8:
        σ0 = max(σ_ATM/2, lb_σ) with ``fallback`` True (no exception). The formula is the one of
        ``structures.pricing.variance_matched_sigma`` (MC9), computed here locally because
        ``dlab.calibration`` is upstream of ``dlab.structures`` and imports it at no level.
    Jump mean multiplier (bug catalog #13, MS.C18): E[J] = m = e^{μ_J + δ²/2}.

Identification (ERRATA MS-34, MS-33; contract FT2, FT-G7)
    λ fixed at 0 makes μ_J and δ unidentified (exactly zero Jacobian columns: SE NaN, ``unidentified``,
    ``identified`` False). A fit to a jump-free (flat) smile does not reach λ̂ = 0: it stops inside a flat
    valley of small jump variance and is reported weakly identified (CH6), never as a silent number.
    Column-normalized cond_n of the Set A IV Jacobian (unit weights): joint 38.0; single slices τ .25 / .5
    / 1: 23.3 / 71.1 / 328.9, so only the long single slice is weakly identified.

Smile shape (ERRATA MS-37)
    Merton IVs are convex near the money and concave in the far wings (all exponential moments are
    finite, so implied variance grows sublinearly in |x|). Set B (σ .2, λ 1, μ_J 0, δ .3; S 100, r 3%,
    q 1%; T .1) second differences of IV at x = ln(K/F) triples (.20, .25, .30) / (−.30, −.25, −.20) /
    (−.05, 0, .05): −6.50e-3 / −5.88e-3 / +2.55e-2. Call prices stay convex in K; no wing-convexity
    claim is made for the IV smile.

Units
    τ ACT/365F years; σ and δ decimal (per √year and per jump, log-size); λ jumps per year; μ_J log jump
    mean; prices per share (present value). No day-count or display scaling here.

Measures
    ``MertonFit.measure`` "Q-model:merton"; the harness result carries the mixed labels (params
    "Q-model:merton", market_iv "traded").

Shapes
    Fits return result objects (outside R1); ``model_smile`` follows R1 (through the harness).

Limitations
    Linear least squares only (robust losses deferred, CH3); asymptotic SEs (CH5); λ is weakly
    identified on short single expiries and on near-flat smiles (FT2); the start is a heuristic [H]; the
    pricer is the Phase 1 series (no Lewis-Fourier fallback inside fits).

Sources: SPEC_DERIVATIVES_LAB §2.4 (bug #15), §3.7, §6.9, §7 Confirmed; catalog MS.C18, MS.C28;
IMPLEMENTATION_PLAN §4 Phase 7, §7; Phase 7 interface contract §0.3 FT1–FT4, FT7, §5; ERRATA MS-03,
MS-04, MS-12, MS-17, MS-26, MS-33, MS-34, MS-37, VS-23, ME-15.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.rng import DEFAULT_SEED
from ..models import merton as _merton
from .least_squares import (DEFAULT_N_STARTS, SCOPES, CalibrationProblem, CalibrationResult, ModelSpec,
                            QuoteSet, SliceFits, calibrate)

__all__ = ["MERTON_BOUNDS", "MERTON_PARAM_NAMES", "MertonFit", "fit_merton", "jump_mean_multiplier",
           "merton_model", "merton_start"]

MERTON_PARAM_NAMES = ("sigma", "lam", "mu_j", "delta")
#: SPEC_DERIVATIVES_LAB §3.7 (closed box): σ [0.01, 2], λ [0, 5], μ_J [−1, 1], δ [0.01, 1]
MERTON_BOUNDS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {"sigma": (0.01, 2.0), "lam": (0.0, 5.0), "mu_j": (-1.0, 1.0), "delta": (0.01, 1.0)})
_MEASURE = "Q-model:merton"
_MODEL_ID = "merton"
_FLOOR_VAR = 1e-8            # FT3 floor on σ_ATM² − λ0(μ0² + δ0²) (the variance_matched_sigma eps)
_RECORD_SCHEMA = 1


# --------------------------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------------------------- #
def _finite(x, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _carry(tau: float, F: float, DF: float, S: float) -> tuple[float, float]:
    """FT4: the per-slice continuous rates that reproduce the slice's DF and F."""
    r = -math.log(DF) / tau
    return r, r - math.log(F / S) / tau


def _json(x: Any) -> Any:
    """Plain JSON data (NaN / inf -> None, numpy -> Python, mappings and sequences recursively)."""
    if isinstance(x, Mapping):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return _json(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.datetime64):
        return str(np.datetime_as_string(x, unit="us")) + "Z"
    return x


def _atm_iv(k: np.ndarray, iv: np.ndarray) -> float:
    """IV at k = 0, linear in k between the two nodes bracketing 0 (a node at 0 returns its IV); when 0
    is not bracketed, the IV of the node nearest to k = 0 (documented fallback)."""
    o = np.argsort(k, kind="stable")
    k, iv = np.asarray(k, float)[o], np.asarray(iv, float)[o]
    hit = np.flatnonzero(k == 0.0)
    if hit.size:
        return float(iv[hit[0]])
    j = int(np.searchsorted(k, 0.0))
    if j == 0 or j == k.size:
        return float(iv[int(np.argmin(np.abs(k)))])
    return float(iv[j - 1] + (iv[j] - iv[j - 1]) * (0.0 - k[j - 1]) / (k[j] - k[j - 1]))


def _slice_atm(quotes: QuoteSet, j: int) -> float:
    sel = np.asarray(quotes.slice_id) == j
    k = np.log(np.asarray(quotes.K, float)[sel] / np.asarray(quotes.F, float)[sel])
    return _atm_iv(k, np.asarray(quotes.iv, float)[sel])


# --------------------------------------------------------------------------------------------- #
# public helpers
# --------------------------------------------------------------------------------------------- #
def jump_mean_multiplier(mu_j, delta) -> float:
    """Mean gross jump size E[J] = m = exp(μ_J + δ²/2) (Merton 1976; bug catalog #13).

    The spec-named alias of ``models.merton.m_from_mu_j`` (catalog MS.C18): μ_J is the mean of the log
    jump size, not m − 1 (the bug-#13 swap). Inputs must be finite reals (D-inf) and δ ≥ 0; returns a
    Python float. Tag [R-exact]. Sources: SPEC_DERIVATIVES_LAB §2.4 bug #13; catalog MS.C18."""
    mu = _finite(mu_j, "mu_j")
    d = _finite(delta, "delta")
    if d < 0.0:
        raise ValueError(f"delta must be >= 0, got {d!r}")
    return float(_merton.m_from_mu_j(mu, d))


def merton_start(quotes, *, lam0=0.5, mu_j0=-0.05, delta0=0.15) -> dict[str, Any]:
    """Variance-matched Merton start (FT3; heuristic [H]).

    σ_ATM = ATM IV of the median-τ slice of ``quotes`` (lower middle for an even count; IV linear in
    k = ln(K/F) between the nodes bracketing 0); σ0² = σ_ATM² − λ0(μ0² + δ0²). When that variance is below
    1e-8 (the jump variance exceeds the ATM variance) σ0 = max(σ_ATM/2, lb_σ) (lb_σ = MERTON_BOUNDS
    sigma lower bound) and ``fallback`` is True; never raises for that case.

    Returns a dict with sigma, lam, mu_j, delta (the start), fallback (bool), sigma_atm and tau_atm."""
    if not isinstance(quotes, QuoteSet):
        raise ValueError(f"quotes must be a QuoteSet, got {type(quotes).__name__}")
    lam0 = _finite(lam0, "lam0")
    mu0 = _finite(mu_j0, "mu_j0")
    d0 = _finite(delta0, "delta0")
    if lam0 < 0.0:
        raise ValueError(f"lam0 must be >= 0, got {lam0!r}")
    if d0 < 0.0:
        raise ValueError(f"delta0 must be >= 0, got {d0!r}")
    j = (quotes.n_slices - 1) // 2
    s_atm = _slice_atm(quotes, j)
    v = s_atm * s_atm - lam0 * (mu0 * mu0 + d0 * d0)
    lb_sigma = MERTON_BOUNDS["sigma"][0]
    if v < _FLOOR_VAR:
        sigma0, fallback = max(0.5 * s_atm, lb_sigma), True
    else:
        sigma0, fallback = math.sqrt(v), False
    return {"sigma": float(sigma0), "lam": lam0, "mu_j": mu0, "delta": d0, "fallback": bool(fallback),
            "sigma_atm": float(s_atm), "tau_atm": float(quotes.taus[j])}


def _merton_seed(quotes: QuoteSet) -> Mapping[str, float]:
    st = merton_start(quotes)
    return {n: st[n] for n in MERTON_PARAM_NAMES}


def _merton_price_slice(params, *, tau, K, F, DF, right, S):
    """One slice through ``models.merton.price`` (one call per right present), FT4 carry."""
    r, q = _carry(float(tau), float(F), float(DF), float(S))
    K = np.asarray(K, float)
    right = np.asarray(right)
    out = np.empty(K.size)
    for leg in ("call", "put"):
        m = right == leg
        if m.any():
            res = _merton.price(S, K[m], tau, r, params["sigma"], q, leg, lam=params["lam"],
                                mu_j=params["mu_j"], delta=params["delta"])
            out[m] = np.asarray(res.price, float).reshape(-1)
    return out


def merton_model(*, bounds=MERTON_BOUNDS) -> ModelSpec:
    """The harness ``ModelSpec`` of the Merton model: model_id "merton", parameters (sigma, lam, mu_j,
    delta), ``bounds`` (default MERTON_BOUNDS; a full mapping), ``price_slice`` through
    ``models.merton.price`` with the FT4 per-slice carry, ``seed`` the variance-matched start (FT3)."""
    return ModelSpec(model_id=_MODEL_ID, param_names=MERTON_PARAM_NAMES, bounds=bounds,
                     price_slice=_merton_price_slice, seed=_merton_seed)


# --------------------------------------------------------------------------------------------- #
# fit result
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class MertonFit:
    """A Merton calibration (``fit_merton``): ``params`` (joint; a read-only mapping, None when the fit
    failed or for per-slice scope), ``jump_mean_multiplier`` m = e^{μ_J + δ²/2} of the joint fit,
    ``slice_params`` (per-slice mappings, None for failed slices; empty for joint), ``result`` (the
    harness ``CalibrationResult`` or ``SliceFits``), ``start`` (the variance-matched start on the whole
    quote set), ``identified`` (bool, or a per-slice bool array), measure "Q-model:merton". Outside R1."""

    params: Mapping[str, float] | None
    jump_mean_multiplier: float | None
    slice_params: tuple
    result: CalibrationResult | SliceFits
    scope: str
    start: Mapping[str, Any]
    identified: bool | np.ndarray
    asof: np.datetime64 | None
    snapshot_id: str | None
    measure: str
    warnings: tuple[str, ...]
    diagnostics: Mapping[str, Any]

    def model_smile(self, K, tau, *, return_info=False):
        """Model IV at K and a fitted slice tau (R1; delegates to ``result.model_smile``)."""
        return self.result.model_smile(K, tau, return_info=return_info)

    def forward(self, tau) -> float:
        """The fitted slice's forward at ``tau`` (delegates to ``result.forward``)."""
        return self.result.forward(tau)

    def to_record(self) -> dict:
        """Plain JSON data (§0.5 persistence) with ``measure``; wraps ``result.to_record()``."""
        return {"record_type": "MertonFit", "schema_version": _RECORD_SCHEMA, "measure": self.measure,
                "scope": self.scope, "params": _json(self.params),
                "jump_mean_multiplier": _json(self.jump_mean_multiplier),
                "slice_params": _json(list(self.slice_params)), "start": _json(self.start),
                "identified": _json(self.identified), "asof": _json(self.asof), "snapshot_id": self.snapshot_id,
                "warnings": list(self.warnings), "diagnostics": _json(self.diagnostics),
                "result": self.result.to_record()}


def _finite_params(p: Mapping[str, float]) -> bool:
    return all(math.isfinite(float(p[n])) for n in MERTON_PARAM_NAMES)


def fit_merton(quotes, *, scope="joint", bounds=None, x0=None, n_starts=DEFAULT_N_STARTS, seed=DEFAULT_SEED,
               warm_start=None, space="iv", se="auto") -> MertonFit:
    """Calibrate Merton (σ, λ, μ_J, δ) to ``quotes`` (FT1–FT4; contract §5.1).

    ``scope`` "joint" (default; SPEC_DERIVATIVES_LAB §7 Confirmed) or "per_slice"; ``bounds`` None ->
    MERTON_BOUNDS (a partial mapping overrides the named parameters); ``x0`` a mapping of the
    parameters; starts per CH4: ``warm_start`` (a MertonFit, CalibrationResult or SliceFits), the
    variance-matched start (only without ``x0`` and ``warm_start``), ``x0``, then ``n_starts`` Latin-
    hypercube draws of ``seed``. ``space`` / ``se`` as ``calibrate``. ``IdentifiabilityWarning`` is
    emitted by the harness once per weakly identified result. Outside R1."""
    if not isinstance(quotes, QuoteSet):
        raise ValueError(f"quotes must be a QuoteSet, got {type(quotes).__name__}")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    start = merton_start(quotes)
    problem = CalibrationProblem(quotes=quotes, model=merton_model(), bounds=bounds, space=space)
    res = calibrate(problem, scope=scope, x0=x0, n_starts=n_starts, seed=seed, warm_start=warm_start, se=se)
    diag: dict[str, Any] = {"start_fallback": bool(start["fallback"]), "sigma_atm": start["sigma_atm"],
                            "tau_atm": start["tau_atm"]}
    if isinstance(res, CalibrationResult):
        ok = _finite_params(res.params)
        params = MappingProxyType({n: float(res.params[n]) for n in MERTON_PARAM_NAMES}) if ok else None
        mult = jump_mean_multiplier(params["mu_j"], params["delta"]) if ok else None
        slice_params: tuple = ()
        identified: bool | np.ndarray = bool(res.identified)
        warns = tuple(res.warnings)
    else:
        params, mult = None, None
        slice_params = tuple(MappingProxyType({n: float(r.params[n]) for n in MERTON_PARAM_NAMES})
                             if _finite_params(r.params) else None for r in res.results)
        ident = np.array([bool(r.identified) for r in res.results])
        ident.setflags(write=False)
        identified = ident
        warns = tuple(res.warnings)
        diag["slice_jump_mean_multiplier"] = [None if sp is None else jump_mean_multiplier(sp["mu_j"], sp["delta"])
                                              for sp in slice_params]
    asof = res.asof if isinstance(res, CalibrationResult) else quotes.asof
    return MertonFit(params=params, jump_mean_multiplier=mult, slice_params=slice_params, result=res,
                     scope=scope, start=MappingProxyType(dict(start)), identified=identified, asof=asof,
                     snapshot_id=quotes.snapshot_id, measure=_MEASURE, warnings=warns,
                     diagnostics=MappingProxyType(diag))
