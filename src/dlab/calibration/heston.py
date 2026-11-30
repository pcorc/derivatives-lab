"""Heston (1993) calibration adapter: joint and per-slice fits (Phase 7, contract §5; tag [M]).

Purpose
    Fit the risk-neutral Heston parameters (κ*, θ*, ξ, ρ, v0) to a ``QuoteSet`` of market implied vols
    through the model-agnostic harness ``dlab.calibration.least_squares``. The default is a **joint**
    multi-expiry fit (ERRATA HP-30; HP §6 A4 "default joint"): a single-slice five-parameter Heston fit
    is not identified (corr(θ*, v0) ≈ −1, cond_n 4.6e2–2.0e3, relative SEs of κ*, θ*, v0 above 100%).
    The per-slice mode fits only (ξ, ρ, v0) per expiry with κ*, θ* frozen from ``fixed=`` or from a joint
    fit (``from_joint=``); ``allow_unidentified=True`` frees all five per slice and always warns.

Equations
    Pricing per slice (FT4, FT5; ERRATA VS-23, ME-15): r_τ = −ln(DF)/τ, q_τ = r_τ − ln(F/S)/τ (model
        and quotes share the slice forward); one ``models.heston.price_grid`` call per slice per
        residual evaluation, calls and puts together through an array ``right``, adaptive quadrature at
        ``quad_tol`` (default 1e-12; HP-11, HP-17, HP-18). Worthless OTM prices may round to ≈ −1e-14·S
        (HP-33): their IV is NaN and the harness turns it into a finite counted penalty.
    Identifiability seed (FT3; HP §6 A4; heuristic [H], one start, never asserted):
        v0 = σ_ATM(τ_min)², θ* = σ_ATM(τ_max)² (σ_ATM: IV at k = ln(K/F) = 0, linear in k between the
        bracketing nodes; θ* is biased low by MS-02, a seed only); κ* = 2;
        a quadratic IV ≈ a + b k + c k² on the shortest slice and the small-time expansion
        σ(k) ≈ σ0 + ρξ k/(4σ0) + (2 − 3ρ²)ξ² k²/(48σ0³) (HP-04; the β = 1 SABR form with ν = ξ/(2σ0),
        valid for τ ≲ 0.05) give ρξ = 4σ0 b and ξ² = (48σ0³ c + 3(ρξ)²)/2; ρ = ρξ/ξ; every value clipped
        into the bounds (ξ = 0.5, ρ = −0.5 when the slice cannot support the quadratic or ξ² ≤ 0).
    Feller (FT6; HP §3.1, §7 C3): margin 2κ*θ* − ξ², the inclusive rule of ``heston._feller``.
        ``FellerWarning`` is emitted exactly once per fit whose parameters violate it (per-slice: one
        warning listing every violating τ); the fit is never constrained.

Units
    τ ACT/365F years; κ* per year; θ*, v0 annualized variance (decimal²); ξ variance-of-variance per
    √year; ρ unitless; prices per share (present value). No day-count or display scaling here.

Measures
    ``HestonFit.measure`` and every fitted ``HestonParams`` "Q-model:heston"; the harness result
    carries the mixed labels (params "Q-model:heston", market_iv "traded").

Shapes
    Fits return result objects (outside R1); ``model_smile`` follows R1 (through the harness).

Limitations
    Linear least squares only (CH3); asymptotic SEs (CH5); no frozen node sets or cross-call CF cache
    (each evaluation re-runs the adaptive quadrature: 1.3–1.6 s per start for a 5 × 11 joint fit);
    the seed is a small-time heuristic; ``allow_unidentified`` per-slice parameters are not identified
    (HP-30) and are reported with ``IdentifiabilityWarning``; the "quadrature_not_converged_at_solution"
    check reads the convergence flags of the solution's own pricing pass (cached per parameter vector).
    ``heston_model`` / ``fit_heston`` refuse bounds outside the HE2 domain, but a generic
    ``CalibrationProblem(model=heston_model(), bounds=...)`` override is not domain-checked by the harness
    (ModelSpec has no domain hook): such a box fails inside ``price_slice`` (HestonParams ValueError) only
    when a parameter reaches the outside value.

Sources: SPEC_heston_pq_box_rates §6 A4, §7 Proposed 2, §8 Phase 2 acceptance, §10; SPEC_DERIVATIVES_LAB
§3.7, §6.9; catalog HP.C07, MS.C28; IMPLEMENTATION_PLAN §4 Phase 7, §7; Phase 7 interface contract §0.3
FT1–FT6, §5; ERRATA HP-04, HP-11, HP-17, HP-18, HP-30, HP-33, MS-02, VS-23, ME-15.
"""
from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.rng import DEFAULT_SEED
from ..models import heston as _heston
from .least_squares import (DEFAULT_N_STARTS, SCOPES, CalibrationProblem, CalibrationResult,
                            IdentifiabilityWarning, ModelSpec, QuoteSet, SliceFits, calibrate)

__all__ = ["HESTON_BOUNDS", "HESTON_BOUNDS_EQUITY", "HestonFit", "fit_heston", "heston_model", "heston_seed"]

_NAMES = _heston.HESTON_PARAM_NAMES
#: HP §6 A4 (FT2; owner question 3): κ* [0.01, 20], θ* [1e-4, 1], ξ [0.01, 3], ρ [−0.999, 0.999], v0 [1e-4, 1]
HESTON_BOUNDS: Mapping[str, tuple[float, float]] = MappingProxyType(
    {"kappa": (0.01, 20.0), "theta": (1e-4, 1.0), "xi": (0.01, 3.0), "rho": (-0.999, 0.999), "v0": (1e-4, 1.0)})
#: SPEC_DERIVATIVES_LAB §3.7 equity preset: κ [0.1, 15], ρ [−0.999, 0.5]
HESTON_BOUNDS_EQUITY: Mapping[str, tuple[float, float]] = MappingProxyType(
    {"kappa": (0.1, 15.0), "theta": (1e-4, 1.0), "xi": (0.01, 3.0), "rho": (-0.999, 0.5), "v0": (1e-4, 1.0)})
_MEASURE = "Q-model:heston"
_MODEL_ID = "heston"
_KAPPA_SEED = 2.0
_XI_FALLBACK = 0.5
_RHO_FALLBACK = -0.5
_SLICE_FREE = ("xi", "rho", "v0")
_CACHE_SIZE = 256            # parameter vectors whose quadrature flags are kept (per model spec)
_RECORD_SCHEMA = 1


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _carry(tau: float, F: float, DF: float, S: float) -> tuple[float, float]:
    """FT4: the per-slice continuous rates that reproduce the slice's DF and F."""
    r = -math.log(DF) / tau
    return r, r - math.log(F / S) / tau


def _json(x: Any) -> Any:
    """Plain JSON data (NaN / inf -> None, numpy -> Python, mappings and sequences recursively)."""
    if isinstance(x, _heston.HestonParams):
        return {"kappa": x.kappa, "theta": x.theta, "xi": x.xi, "rho": x.rho, "v0": x.v0,
                "measure": x.measure, "provenance": x.provenance}
    if isinstance(x, Mapping):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        return _json(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.datetime64):
        return str(np.datetime_as_string(x, unit="us")) + "Z"
    return x


def _ro(a) -> np.ndarray:
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


def _atm_iv(k: np.ndarray, iv: np.ndarray) -> float:
    """IV at k = 0, linear in k between the two nodes bracketing 0 (a node at 0 returns its IV); the
    nearest node's IV when 0 is not bracketed (documented fallback)."""
    o = np.argsort(k, kind="stable")
    k, iv = np.asarray(k, float)[o], np.asarray(iv, float)[o]
    hit = np.flatnonzero(k == 0.0)
    if hit.size:
        return float(iv[hit[0]])
    j = int(np.searchsorted(k, 0.0))
    if j == 0 or j == k.size:
        return float(iv[int(np.argmin(np.abs(k)))])
    return float(iv[j - 1] + (iv[j] - iv[j - 1]) * (0.0 - k[j - 1]) / (k[j] - k[j - 1]))


def _slice_k_iv(quotes: QuoteSet, j: int) -> tuple[np.ndarray, np.ndarray]:
    sel = np.asarray(quotes.slice_id) == j
    k = np.log(np.asarray(quotes.K, float)[sel] / np.asarray(quotes.F, float)[sel])
    return k, np.asarray(quotes.iv, float)[sel]


def _clip(v: float, name: str, bounds: Mapping[str, tuple[float, float]]) -> float:
    lb, ub = bounds[name]
    return float(min(max(v, lb), ub))


# --------------------------------------------------------------------------------------------- #
# seed, model spec
# --------------------------------------------------------------------------------------------- #
def _seed(quotes: QuoteSet, bounds: Mapping[str, tuple[float, float]]) -> dict[str, float]:
    if not isinstance(quotes, QuoteSet):
        raise ValueError(f"quotes must be a QuoteSet, got {type(quotes).__name__}")
    k0, iv0 = _slice_k_iv(quotes, 0)
    k1, iv1 = _slice_k_iv(quotes, quotes.n_slices - 1)
    s0 = _atm_iv(k0, iv0)
    v0 = s0 * s0
    theta = _atm_iv(k1, iv1) ** 2
    xi, rho = _XI_FALLBACK, _RHO_FALLBACK
    if k0.size >= 3 and np.ptp(k0) > 0.0:
        c, b, _ = np.polyfit(k0, iv0, 2)
        rho_xi = 4.0 * s0 * b
        xi2 = (48.0 * s0**3 * c + 3.0 * rho_xi * rho_xi) / 2.0
        if math.isfinite(xi2) and xi2 > 0.0:
            xi = math.sqrt(xi2)
            rho = rho_xi / xi
    return {"kappa": _clip(_KAPPA_SEED, "kappa", bounds), "theta": _clip(theta, "theta", bounds),
            "xi": _clip(xi, "xi", bounds), "rho": _clip(rho, "rho", bounds), "v0": _clip(v0, "v0", bounds)}


def heston_seed(quotes) -> dict[str, float]:
    """FT3 Heston identifiability seed (HP §6 A4; heuristic [H]; one start, never asserted).

    v0 = ATM IV² of the shortest slice; θ* = ATM IV² of the longest slice (ATM IV at k = ln(K/F) = 0,
    linear in k between the two nodes bracketing 0); ρξ from the shortest slice's ATM skew
    (dIV/dk → ρξ/(4√v0), HP-04) and ξ from its curvature (see the module docstring); κ* = 2.0; every
    value clipped into HESTON_BOUNDS. Returns a dict over (kappa, theta, xi, rho, v0)."""
    return _seed(quotes, HESTON_BOUNDS)


class _QuadFlags:
    """Quadrature-convergence flags of recent pricing passes, keyed by the parameter vector (so the
    model check reads the solution's own pass, not the last Jacobian bump)."""

    def __init__(self):
        self.data: OrderedDict = OrderedDict()

    def put(self, key, tau: float, ok: bool, n_nan: int):
        d = self.data.get(key)
        if d is None:
            d = {}
            self.data[key] = d
            while len(self.data) > _CACHE_SIZE:
                self.data.popitem(last=False)
        d[float(tau)] = (bool(ok), int(n_nan))

    def get(self, key):
        return self.data.get(key)


def _check_domain(bounds: Mapping[str, tuple[float, float]]) -> None:
    """The resolved bounds must lie inside the HE2 domain (κ, θ, v0 > 0; ξ ≥ 0; −1 < ρ < 1), else a
    ValueError naming bounds (review R2-CAL-3: a box reaching outside it failed later, inside
    ``price_slice``, at the CH5 bound snap or in ``identifiability``)."""
    bad = []
    for n in ("kappa", "theta", "v0"):
        if not bounds[n][0] > 0.0:
            bad.append(f"{n} lower bound {bounds[n][0]!r} must be > 0")
    if not bounds["xi"][0] >= 0.0:
        bad.append(f"xi lower bound {bounds['xi'][0]!r} must be >= 0")
    if not (bounds["rho"][0] > -1.0 and bounds["rho"][1] < 1.0):
        bad.append(f"rho bounds {tuple(bounds['rho'])!r} must lie strictly inside (-1, 1)")
    if bad:
        raise ValueError("bounds outside the Heston parameter domain: " + "; ".join(bad))


def heston_model(*, bounds=HESTON_BOUNDS, quad_tol=1e-12) -> ModelSpec:
    """The harness ``ModelSpec`` of the Heston model (FT4, FT5; CH8).

    model_id "heston", parameters (kappa, theta, xi, rho, v0), ``bounds`` (a full mapping; default
    HESTON_BOUNDS); ``price_slice`` = one ``heston.price_grid`` call per slice (array ``right``) at the
    slice's r_τ, q_τ with ``quad_tol``; ``seed`` = ``heston_seed`` clipped into ``bounds``; ``check`` =
    Feller fields (feller_margin, feller_ok), kappa_minus_rho_xi and quad_converged (of the solution's
    pricing pass; HP-11, HP-17, HP-18)."""
    if isinstance(quad_tol, (bool, np.bool_)) or not isinstance(quad_tol, (int, float, np.floating)) \
            or not math.isfinite(float(quad_tol)) or not float(quad_tol) > 0.0:
        raise ValueError(f"quad_tol must be a finite number > 0, got {quad_tol!r}")
    qt = float(quad_tol)
    flags = _QuadFlags()
    bmap = dict(bounds) if isinstance(bounds, Mapping) else bounds

    def price_slice(params, *, tau, K, F, DF, right, S):
        r, q = _carry(float(tau), float(F), float(DF), float(S))
        p = _heston.HestonParams(**{n: params[n] for n in _NAMES})
        res = _heston.price_grid(float(S), np.asarray(K, float), float(tau), r, q, np.asarray(right),
                                 params=p, quad_tol=qt)
        px = np.asarray(res.price, float).reshape(-1)
        conv = np.asarray(res.diagnostics.get("quad_converged", True), bool)
        flags.put(tuple(float(params[n]) for n in _NAMES), float(tau), bool(np.all(conv)),
                  int(np.sum(~np.isfinite(px))))
        return px

    def check(params):
        p = _heston.HestonParams(**{n: params[n] for n in _NAMES})
        out: dict[str, Any] = {"feller_margin": p.feller_margin, "feller_ok": p.feller_ok,
                               "kappa_minus_rho_xi": p.kappa_minus_rho_xi, "warnings": []}
        rec = flags.get(tuple(float(params[n]) for n in _NAMES))
        if rec is not None:
            out["quad_converged"] = bool(all(ok for ok, _ in rec.values()))
            out["quad_converged_by_tau"] = {repr(t): ok for t, (ok, _) in sorted(rec.items())}
            out["nan_model_prices"] = int(sum(n for _, n in rec.values()))
        else:
            out["quad_converged_unknown"] = True
        if p.kappa_minus_rho_xi <= 0.0:
            out["warnings"].append("kappa_minus_rho_xi_nonpositive")
        return out

    def seed(quotes):
        return _seed(quotes, bmap)

    spec = ModelSpec(model_id=_MODEL_ID, param_names=_NAMES, bounds=bounds, price_slice=price_slice,
                     seed=seed, check=check)
    _check_domain(spec.bounds)
    return spec


# --------------------------------------------------------------------------------------------- #
# fit result
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class HestonFit:
    """A Heston calibration (``fit_heston``; FT1, FT6). ``params``: the joint fit as a Q-labelled
    ``HestonParams`` (None for per-slice scope or a failed fit); ``slice_params``: one ``HestonParams``
    (or None for a failed slice) per expiry (empty for joint); ``result``: the harness
    ``CalibrationResult`` (joint) or ``SliceFits``; ``free``: the fitted parameter names;
    ``feller_ok`` / ``feller_margin`` (2κθ − ξ²) / ``identified``: scalars (joint) or read-only per-slice
    arrays; measure "Q-model:heston". Outside R1."""

    params: _heston.HestonParams | None
    slice_params: tuple
    result: CalibrationResult | SliceFits
    scope: str
    free: tuple[str, ...]
    feller_ok: bool | np.ndarray
    feller_margin: float | np.ndarray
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
        return {"record_type": "HestonFit", "schema_version": _RECORD_SCHEMA, "measure": self.measure,
                "scope": self.scope, "free": list(self.free), "params": _json(self.params),
                "slice_params": _json(list(self.slice_params)), "feller_ok": _json(self.feller_ok),
                "feller_margin": _json(self.feller_margin), "identified": _json(self.identified),
                "asof": _json(self.asof), "snapshot_id": self.snapshot_id, "warnings": list(self.warnings),
                "diagnostics": _json(self.diagnostics), "result": self.result.to_record()}


def _params_from(p: Mapping[str, float], provenance: str) -> _heston.HestonParams | None:
    vals = {n: float(p[n]) for n in _NAMES}
    if not all(math.isfinite(v) for v in vals.values()):
        return None
    return _heston.HestonParams(**vals, provenance=provenance)


def _as_mapping(x, name: str) -> dict:
    if x is None:
        return {}
    if isinstance(x, _heston.HestonParams):
        raise ValueError(f"{name} must be a mapping name -> value (use params.as_kwargs()), got HestonParams")
    if not isinstance(x, Mapping):
        raise ValueError(f"{name} must be a mapping name -> value, got {type(x).__name__}")
    return dict(x)


def _slice_fixed(quotes: QuoteSet, fixed: dict, from_joint, allow_unidentified: bool) -> dict:
    if allow_unidentified:
        if from_joint is not None:
            raise ValueError("from_joint: allow_unidentified=True frees all five parameters per slice; "
                             "from_joint would fix kappa and theta")
        return fixed
    if from_joint is not None:
        if not isinstance(from_joint, HestonFit) or from_joint.scope != "joint" or from_joint.params is None \
                or not bool(from_joint.result.success):
            raise ValueError("from_joint must be a successful joint HestonFit (a converged joint fit; got "
                             + (f"status {from_joint.result.status!r})" if isinstance(from_joint, HestonFit)
                                else f"{type(from_joint).__name__})"))
        if "kappa" in fixed or "theta" in fixed:
            raise ValueError("from_joint: kappa / theta are also given in fixed (give one source)")
        ja, qa = from_joint.asof, quotes.asof
        if ja is None or qa is None or ja != qa:
            raise ValueError(f"from_joint must be fitted at the same asof as quotes (from_joint {ja}, quotes {qa})")
        out = dict(fixed)
        out["kappa"] = from_joint.params.kappa
        out["theta"] = from_joint.params.theta
        return out
    if "kappa" not in fixed or "theta" not in fixed:
        raise ValueError("fixed must give kappa and theta for scope='per_slice' (or pass from_joint=, or "
                         "allow_unidentified=True; ERRATA HP-30: a five-parameter single-slice Heston fit is "
                         "not identified)")
    return fixed


def _check_bool(v, name: str) -> bool:
    if not isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {v!r}")
    return bool(v)


def fit_heston(quotes, *, scope="joint", fixed=None, from_joint=None, allow_unidentified=False, bounds=None,
               x0=None, n_starts=DEFAULT_N_STARTS, seed=DEFAULT_SEED, warm_start=None, space="iv", se="auto",
               quad_tol=1e-12) -> HestonFit:
    """Calibrate Heston (κ*, θ*, ξ, ρ, v0) to ``quotes`` (FT1–FT6; contract §5.1).

    ``scope`` "joint" (default; ERRATA HP-30) fits every expiry at once (``fixed`` optional; ``from_joint``
    and ``allow_unidentified`` refused). ``scope="per_slice"`` fits (ξ, ρ, v0) per expiry with κ*, θ*
    from ``fixed`` (both names) or ``from_joint`` (a joint HestonFit with the same asof), else ValueError
    naming fixed; ``allow_unidentified=True`` frees all five per slice and emits
    ``IdentifiabilityWarning`` on every slice. ``bounds`` None -> HESTON_BOUNDS (a partial mapping
    overrides named parameters; HESTON_BOUNDS_EQUITY is the equity preset); ``x0`` a mapping (e.g.
    ``HestonParams.as_kwargs()``); ``warm_start`` a HestonFit (its ``.result``), CalibrationResult or
    SliceFits (CH10); starts, ``n_starts``, ``seed``, ``space``, ``se`` as ``calibrate``; ``quad_tol`` the
    ``price_grid`` quadrature tolerance. ``FellerWarning`` once per fit whose parameters violate Feller
    (per-slice: one warning listing every violating τ). Outside R1."""
    if not isinstance(quotes, QuoteSet):
        raise ValueError(f"quotes must be a QuoteSet, got {type(quotes).__name__}")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    allow_unidentified = _check_bool(allow_unidentified, "allow_unidentified")
    fx = _as_mapping(fixed, "fixed")
    x0 = None if x0 is None else _as_mapping(x0, "x0")
    if scope == "joint":
        if from_joint is not None:
            raise ValueError("from_joint applies to scope='per_slice' only")
        if allow_unidentified:
            raise ValueError("allow_unidentified applies to scope='per_slice' only")
    else:
        fx = _slice_fixed(quotes, fx, from_joint, allow_unidentified)
    model = heston_model(bounds=HESTON_BOUNDS, quad_tol=quad_tol)
    problem = CalibrationProblem(quotes=quotes, model=model, bounds=bounds, fixed=fx, space=space)
    if bounds is not None:
        # resolved bounds go into the spec too, so the seed clips into them
        model = heston_model(bounds=problem.bounds, quad_tol=quad_tol)
        problem = CalibrationProblem(quotes=quotes, model=model, fixed=fx, space=space)
    if x0 is not None:
        x0 = {k: v for k, v in x0.items() if k not in problem.fixed}
    res =calibrate(problem, scope=scope, x0=x0, n_starts=n_starts, seed=seed, warm_start=warm_start, se=se)

    warns = list(res.warnings)
    diag: dict[str, Any] = {"bounds": {k: list(v) for k, v in problem.bounds.items()},
                            "fixed": dict(problem.fixed), "quad_tol": float(quad_tol)}
    if isinstance(res, CalibrationResult):
        params = _params_from(res.params, "fit_heston joint")
        ok = bool(params.feller_ok) if params is not None else False
        margin = float(params.feller_margin) if params is not None else float("nan")
        identified: bool | np.ndarray = bool(res.identified)
        slice_params: tuple = ()
        if params is not None and not ok:
            msg = (f"fitted Heston parameters violate Feller: 2 kappa theta = {2.0 * params.kappa * params.theta:.6g}"
                   f" < xi^2 = {params.xi ** 2:.6g} (margin {margin:.6g}); not constrained (FT6)")
            warnings.warn(_heston.FellerWarning(msg), stacklevel=2)
            warns.append("feller_violated")
        asof = res.asof
    else:
        params = None
        slice_params = tuple(_params_from(r.params, f"fit_heston per_slice tau={float(t)!r}")
                             for r, t in zip(res.results, res.taus))
        ok_a = np.array([sp.feller_ok if sp is not None else False for sp in slice_params], bool)
        mg_a = np.array([sp.feller_margin if sp is not None else np.nan for sp in slice_params], float)
        id_a = np.array([bool(r.identified) for r in res.results], bool)
        viol = [float(t) for t, sp in zip(res.taus, slice_params) if sp is not None and not sp.feller_ok]
        if viol:
            msg = (f"fitted per-slice Heston parameters violate Feller (2 kappa theta < xi^2) at tau "
                   f"{viol}; not constrained (FT6)")
            warnings.warn(_heston.FellerWarning(msg), stacklevel=2)
            warns.append("feller_violated")
            diag["feller_violating_taus"] = viol
        if allow_unidentified:
            for r, t in zip(res.results, res.taus):
                if r.identified and r.status != "insufficient_quotes":
                    warnings.warn(IdentifiabilityWarning(
                        f"heston per-slice fit at tau {float(t)!r} frees all five parameters "
                        "(allow_unidentified=True; ERRATA HP-30): not identified by design"), stacklevel=2)
            diag["allow_unidentified"] = True
        ok, margin, identified = _ro(ok_a), _ro(mg_a), _ro(id_a)
        asof = quotes.asof
    return HestonFit(params=params, slice_params=slice_params, result=res, scope=scope, free=problem.free,
                     feller_ok=ok, feller_margin=margin, identified=identified, asof=asof,
                     snapshot_id=quotes.snapshot_id, measure=_MEASURE, warnings=tuple(warns),
                     diagnostics=MappingProxyType(diag))
