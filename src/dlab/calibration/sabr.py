"""SABR smile calibration through the least-squares harness (Phase 7 contract §6; tag [M]).

Purpose
    Fit the Hagan (2002) lognormal SABR smile per expiry to market implied vols with the model-agnostic harness
    (``dlab.calibration.least_squares``): ``sabr_model`` builds the ``ModelSpec`` (Hagan vols returned directly
    through ``iv_slice``, so no price inversion), ``fit_smile`` runs the per-expiry fits, then the SB10 density
    check, and returns a ``SABRFit``.

Equations (spec SPEC_DERIVATIVES_LAB §3.9, §6.8; contract SB5, SB9, CH2)
    Residual (CH2 "iv" space): r_i = √w_i (σ_B(K_i; α, β, ρ, ν) − σ_mkt,i), σ_B the Hagan vol
    (``dlab.vol.sabr``); a NaN σ_B or α becomes the finite penalty √w_i·PENALTY_IV (counted by the harness).
    ``"atm"`` mode (default): free (ρ, ν); α = alpha_from_atm(σ_ATM,τ, F, τ, β, ρ, ν) inside the residual (the
    MS-09 cubic, smallest positive root on the increasing branch, MS-35), so the model reproduces σ_ATM exactly.
    ``"free"`` mode: free (α, ρ, ν).
    Bounds (SB9): ρ ∈ [−0.999, 0.999], ν ∈ [0, nu_max] (nu_max ≤ NU_MAX = 5), α ∈ [1e-3·min_s, 10·max_s] of
    σ_ATM,s·F_s^{1−β} over the fitted slices (one box per problem).
    σ_ATM per slice when not given: the quotes' IV linear in k = ln(K/F) between the two nodes bracketing k = 0
    (an exact k = 0 node wins; IVs of equal k averaged).
    β is fixed (a required keyword, never co-fitted with ρ: spec §3.9).

Units
    α in F^{1−β} units; β, ρ dimensionless; ν annualized vol-of-vol (decimal); vols decimal per √year; τ ACT/365F.

Labels
    ``SABRFit.measure`` and its records: ``"Q-model:sabr"`` (the harness results carry the CH9 mixed labels).

Limitations
    Per expiry only (SABR is a per-slice smile model; the harness scope is always ``"per_slice"``). ``sabr_model``
    has no forward argument, so its free-mode α box is [1e-3·min σ_ATM, 10·max σ_ATM] (exact for β = 1); with
    β < 1 a direct user overrides ``bounds={"alpha": ...}`` in the ``CalibrationProblem``, as ``fit_smile`` does
    with the F-scaled box. When σ_ATM·F^{1−β} falls outside the forward-free box the seed warns
    (``UserWarning``; it fires even under an override, which the spec cannot see), and an ``x0`` outside the
    box raises in the harness. The Hagan expansion's own limits (long expiries, large ν√T, negative low-strike
    density) carry over: the density check flags the last one. ``alpha_from_atm`` costs one ``np.roots`` per
    slice per residual evaluation.

Sources: contract §0.3 SB1, SB5, SB9, SB10, CH2, CH4, CH9, CH10, §0.5, §6.1, §6.2 SB-G12 … SB-G14; spec
SPEC_DERIVATIVES_LAB §3.9, §6.8; catalog MS.C26, MS.C28; IMPLEMENTATION_PLAN §2.2 (calibration/sabr.py is a
recorded deviation: the plan lists no such file); Hagan et al. (2002); ERRATA MS-09, MS-33, MS-35.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.rng import DEFAULT_SEED
from ..vol import sabr as _sabr
from .least_squares import DEFAULT_N_STARTS, CalibrationProblem, ModelSpec, QuoteSet, SliceFits, calibrate

__all__ = ["FIT_MODES", "sabr_model", "fit_smile", "SABRFit"]

FIT_MODES = ("atm", "free")
_RHO_BOUND = 0.999
_TAU_SNAP = 1e-12
_K_ATM = 1e-14
_RECORD_SCHEMA = 1


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _is_real(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _check_beta(beta) -> float:
    if not _is_real(beta):
        raise ValueError(f"beta must be a real number in [0, 1] (beta is fixed, never fitted: spec §3.9), "
                         f"got {beta!r}")
    b = float(beta)
    if not (math.isfinite(b) and 0.0 <= b <= 1.0):
        raise ValueError(f"beta must lie in [0, 1], got {b!r}")
    return b


def _check_mode(mode) -> str:
    if not isinstance(mode, str) or mode not in FIT_MODES:
        raise ValueError(f"mode must be one of {FIT_MODES}, got {mode!r}")
    return mode


def _check_nu_max(nu_max) -> float:
    if not _is_real(nu_max) or not math.isfinite(float(nu_max)) or not 0.0 < float(nu_max) <= _sabr.NU_MAX:
        raise ValueError(f"nu_max must be a real number in (0, {_sabr.NU_MAX}], got {nu_max!r}")
    return float(nu_max)


def _positive_vol(v, what: str) -> float:
    if not _is_real(v) or not math.isfinite(float(v)) or not float(v) > 0.0:
        raise ValueError(f"sigma_atm: {what} must be a finite decimal vol > 0, got {v!r}")
    return float(v)


def _normalize_sigma_atm(sigma_atm):
    """None -> raise; a float -> float; a mapping tau -> sigma_ATM -> a tuple of (tau, sigma) sorted by tau."""
    if sigma_atm is None:
        raise ValueError("sigma_atm is required (a mapping tau -> sigma_ATM, or a float for one slice): the "
                         "harness's iv_slice never sees the market IVs, so the model cannot interpolate them")
    if isinstance(sigma_atm, Mapping):
        if not sigma_atm:
            raise ValueError("sigma_atm mapping is empty")
        pairs = []
        for t, v in sigma_atm.items():
            if not _is_real(t) or not math.isfinite(float(t)) or not float(t) > 0.0:
                raise ValueError(f"sigma_atm keys must be expiries tau > 0 (years), got {t!r}")
            pairs.append((float(t), _positive_vol(v, f"the value at tau {t!r}")))
        return tuple(sorted(pairs))
    return _positive_vol(sigma_atm, "the value")


def _lookup(sig, tau: float) -> float:
    if isinstance(sig, float):
        return sig
    for t, v in sig:
        if abs(t - tau) <= _TAU_SNAP * max(1.0, abs(t)):
            return v
    raise ValueError(f"sigma_atm has no entry for tau {tau!r}; it covers {[t for t, _ in sig]}")


def _sig_range(sig) -> tuple[float, float]:
    vals = [sig] if isinstance(sig, float) else [v for _, v in sig]
    return min(vals), max(vals)


# --------------------------------------------------------------------------------------------- #
# model spec
# --------------------------------------------------------------------------------------------- #
def _spec(beta: float, mode: str, sig, nu_max: float, alpha_box: tuple[float, float], *,
          box_has_forward: bool = True) -> ModelSpec:
    hagan = _sabr._hagan
    solve = _sabr._solve_alpha_cell

    def iv_slice(params, *, tau, K, F, DF, S):
        K = np.asarray(K, float)
        rho, nu = float(params["rho"]), float(params["nu"])
        if mode == "atm":
            alpha = solve(_lookup(sig, float(tau)), float(F), float(tau), beta, rho, nu)[0]
            if not math.isfinite(alpha):
                return np.full(K.shape, np.nan)
        else:
            alpha = float(params["alpha"])
        return hagan(K, float(F), float(tau), alpha, beta, rho, nu)[0]

    def seed(quotes):
        t0 = float(quotes.taus[0])
        F0 = float(quotes.F[quotes.slice_id == 0][0])
        s0 = _lookup(sig, t0)
        out = {"rho": 0.0, "nu": min(0.5, 0.5 * nu_max)}
        if mode == "free":
            out["alpha"] = s0 * math.exp((1.0 - beta) * math.log(F0))
            if not box_has_forward:
                # sabr_model's box was built without the forward (frozen signature): say so loudly when
                # a slice's sigma_ATM F^(1 - beta) lies outside it (review R1-SS-02)
                for j, t in enumerate(quotes.taus):
                    Fj = float(quotes.F[quotes.slice_id == j][0])
                    cj = _lookup(sig, float(t)) * math.exp((1.0 - beta) * math.log(Fj))
                    if not alpha_box[0] <= cj <= alpha_box[1]:
                        warnings.warn(
                            f"sabr_model(mode='free', beta={beta!r}): the alpha box {alpha_box!r} was built "
                            f"from sigma_ATM without the forward, but sigma_ATM F^(1 - beta) = {cj:.6g} at "
                            f"tau {float(t)!r} (F {Fj!r}) lies outside it, so the fit would pin alpha at the "
                            "bound. Pass CalibrationProblem(bounds={'alpha': ...}) with the F-scaled box "
                            "[1e-3, 10] x sigma_ATM F^(1 - beta) (contract SB9), or use fit_smile, which "
                            "builds it", UserWarning, stacklevel=2)
        return out

    names = ("rho", "nu") if mode == "atm" else ("alpha", "rho", "nu")
    bounds = {"rho": (-_RHO_BOUND, _RHO_BOUND), "nu": (0.0, nu_max)}
    if mode == "free":
        bounds["alpha"] = alpha_box
    return ModelSpec(model_id=_sabr.MODEL_ID, param_names=names, bounds=bounds, iv_slice=iv_slice, seed=seed)


def sabr_model(*, beta, mode="atm", sigma_atm=None, nu_max=_sabr.NU_MAX) -> ModelSpec:
    """The SABR ``ModelSpec`` for the harness (SB9) [M]: model_id ``"sabr"``, ``iv_slice`` = Hagan vols (no
    inversion).

    ``mode="atm"``: free (ρ, ν) with α = alpha_from_atm(σ_ATM[τ]) inside the residual; ``sigma_atm`` is REQUIRED
    (a mapping τ → σ_ATM, or a float used for every τ, i.e. one slice; None raises naming sigma_atm, because
    ``iv_slice`` never sees the market IVs). ``mode="free"``: free (α, ρ, ν); ``sigma_atm`` sets the α box
    [1e-3·min σ_ATM, 10·max σ_ATM] (exact for β = 1; for β < 1 override it with the F-scaled box,
    contract SB9, as ``fit_smile`` does). With β < 1 the spec's seed (which sees the slice forwards) emits a
    ``UserWarning`` when σ_ATM·F^{1−β} of a slice lies outside that box (it cannot see a
    ``CalibrationProblem`` bounds override, so the warning also fires then; review R1-SS-02). Bounds ρ [−0.999, 0.999], ν [0, nu_max]. ``beta`` is a required real
    number in [0, 1] (bool / None / non-numbers raise naming beta). A τ the mapping does not cover raises naming
    sigma_atm when evaluated; an unreachable σ_ATM (SB5) gives NaN vols, which the harness penalizes.

    Sources: contract SB1, SB5, SB9, CH2, §6.1."""
    b = _check_beta(beta)
    m = _check_mode(mode)
    nm = _check_nu_max(nu_max)
    sig = _normalize_sigma_atm(sigma_atm)
    lo, hi = _sig_range(sig)
    return _spec(b, m, sig, nm, (1e-3 * lo, 10.0 * hi), box_has_forward=(b == 1.0))


# --------------------------------------------------------------------------------------------- #
# fit
# --------------------------------------------------------------------------------------------- #
def _atm_from_quotes(K: np.ndarray, iv: np.ndarray, F: float, tau: float) -> float:
    k = np.log(K / F)
    uk = np.unique(k)
    uv = np.array([float(np.mean(iv[k == x])) for x in uk])
    exact = np.flatnonzero(np.abs(uk) <= _K_ATM)
    if exact.size:
        return float(uv[exact[0]])
    j = int(np.searchsorted(uk, 0.0))
    if j == 0 or j == uk.size:
        raise ValueError(f"sigma_atm: the quotes at tau {tau!r} do not bracket k = ln(K/F) = 0 (strikes "
                         f"{float(K.min())!r} .. {float(K.max())!r}, F {F!r}); pass sigma_atm explicitly")
    return float(uv[j - 1] + (uv[j] - uv[j - 1]) * (0.0 - uk[j - 1]) / (uk[j] - uk[j - 1]))


def _slice_data(q: QuoteSet):
    out = []
    for j, t in enumerate(q.taus):
        m = q.slice_id == j
        out.append((float(t), float(q.F[m][0]), float(q.DF[m][0]), np.asarray(q.K[m], float),
                    np.asarray(q.iv[m], float)))
    return out


def _x0_mapping(x0, mode: str, beta: float):
    if x0 is None:
        return None
    if isinstance(x0, _sabr.SABRParams):
        x0 = x0.as_kwargs()
    if not isinstance(x0, Mapping):
        raise ValueError(f"x0 must be a mapping of the free parameters or a SABRParams, got {type(x0).__name__}")
    out = dict(x0)
    if "beta" in out:
        bx = out.pop("beta")
        if not _is_real(bx) or float(bx) != beta:
            raise ValueError(f"x0 carries beta {bx!r} but the fit's beta is {beta!r} (beta is fixed, never fitted)")
    if mode == "atm":
        out.pop("alpha", None)                         # alpha is solved from sigma_ATM in atm mode
    return out


def _json(x):
    if isinstance(x, Mapping):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return _json(x.tolist())
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    return x


@dataclass(frozen=True, kw_only=True, eq=False)
class SABRFit:
    """Per-expiry SABR fits (``fit_smile``) [M].

    ``params``: one ``SABRParams`` per slice (None where the fit failed or α is unreachable); ``result``: the
    harness ``SliceFits`` (estimates, SEs, identifiability, starts; its ``model`` closes over the σ_ATM mapping,
    CH9); ``density``: one ``DensityCheck`` per slice (None when skipped or the slice failed); ``beta``,
    ``mode``, measure ``"Q-model:sabr"``, ``warnings`` (harness warnings plus "tau=<τ>: negative_density" /
    "tau=<τ>: alpha_unavailable"), ``diagnostics`` (sigma_atm as (τ, σ_ATM) pairs, sigma_atm_source "quotes" |
    "given", alpha_bounds, nu_max, alpha_codes). Outside R1 except ``model_smile``."""

    params: tuple[Any, ...]
    result: SliceFits
    density: tuple[Any, ...]
    beta: float
    mode: str
    measure: str
    warnings: tuple[str, ...]
    diagnostics: Mapping[str, Any]

    def model_smile(self, K, tau, *, return_info=False):
        """Hagan vol of each cell's own slice fit (R1 over the broadcast of K and tau; ``SliceFits``)."""
        return self.result.model_smile(K, tau, return_info=return_info)

    def forward(self, tau) -> float:
        """The forward of the fitted slice at ``tau`` (exact expiry), a Python float."""
        return self.result.forward(tau)

    def to_record(self) -> dict:
        """Plain JSON data (§0.5 persistence): params per slice, the harness ``SliceFits`` record, density
        summaries, beta, mode, measure, warnings, diagnostics (NaN as None). ``SliceFits.from_record(rec["result"],
        model=...)`` rebuilds the harness part."""
        dens = []
        for d in self.density:
            if d is None:
                dens.append(None)
            else:
                dens.append({"passed": bool(d.passed), "min_density": _json(d.min_density),
                             "K_at_min": _json(d.K_at_min), "negative_intervals": _json(d.negative_intervals),
                             "mass": _json(d.mass), "measure": d.measure})
        return {"record_type": "SABRFit", "schema_version": _RECORD_SCHEMA, "measure": self.measure,
                "beta": self.beta, "mode": self.mode,
                "params": [None if p is None else _json(p.as_kwargs()) for p in self.params],
                "result": self.result.to_record(), "density": dens, "warnings": list(self.warnings),
                "diagnostics": _json(self.diagnostics)}


def fit_smile(quotes, *, beta, mode="atm", sigma_atm=None, bounds=None, x0=None, n_starts=DEFAULT_N_STARTS,
              seed=DEFAULT_SEED, warm_start=None, density=True, se="auto") -> SABRFit:
    """Fit the SABR smile per expiry (SB9; harness scope ``"per_slice"`` always) [M].

    ``quotes``: a ``QuoteSet``. ``beta``: required, a real number in [0, 1] (the int 1 included; bool, None and
    non-numbers raise naming beta). ``mode`` ∈ FIT_MODES. ``sigma_atm``: None → per-slice ATM IV from the
    quotes (linear in k between the nodes bracketing k = 0; not bracketed raises naming sigma_atm); a float (one
    slice only) or a mapping τ → σ_ATM covering every slice. The fitted ``model`` closes over that mapping (CH9).
    ``bounds``: overrides per name (CalibrationProblem). ``x0``: a mapping of the free parameters or a
    ``SABRParams`` (its beta must equal ``beta``; α is ignored in ``"atm"`` mode); with ``n_starts=0`` it is
    the only start (CH4). ``warm_start``: a ``SABRFit``, ``SliceFits`` or ``CalibrationResult`` dated no later
    than ``quotes.asof`` (CH10). ``density=True`` runs ``density_check`` after each slice fit (quote strikes
    added to the grid; SABRDensityWarning on a negative density). ``se`` as ``calibrate``.

    Sources: contract SB5, SB9, SB10, CH4, CH9, CH10, §6.1, §6.2 SB-G12 … SB-G14; spec SPEC_DERIVATIVES_LAB §3.9."""
    if not isinstance(quotes, QuoteSet):
        raise ValueError(f"quotes must be a dlab.calibration.least_squares.QuoteSet, got {type(quotes).__name__}")
    b = _check_beta(beta)
    m = _check_mode(mode)
    if not isinstance(density, (bool, np.bool_)):
        raise ValueError(f"density must be a bool, got {density!r}")
    slices = _slice_data(quotes)
    if sigma_atm is None:
        sig = tuple((t, _atm_from_quotes(K, iv, F, t)) for t, F, _, K, iv in slices)
        source = "quotes"
    else:
        given = _normalize_sigma_atm(sigma_atm)
        if isinstance(given, float) and len(slices) > 1:
            raise ValueError(f"sigma_atm: a float serves one slice; the quotes have {len(slices)} expiries "
                             "(pass a mapping tau -> sigma_ATM)")
        sig = tuple((t, _lookup(given, t)) for t, *_ in slices)
        source = "given"
    scale = [v * math.exp((1.0 - b) * math.log(F)) for (t, v), (_, F, *_) in zip(sig, slices)]
    alpha_box = (1e-3 * min(scale), 10.0 * max(scale))
    spec = _spec(b, m, sig, _sabr.NU_MAX, alpha_box)
    problem = CalibrationProblem(quotes=quotes, model=spec, bounds=bounds)
    res = calibrate(problem, scope="per_slice", x0=_x0_mapping(x0, m, b), n_starts=n_starts, seed=seed,
                    warm_start=warm_start, se=se)

    params, dens, warns, codes = [], [], list(res.warnings), []
    for (t, F, DF, K, _), (_, s_atm), child in zip(slices, sig, res.results):
        p = child.params
        if not all(math.isfinite(float(p[n])) for n in child.free):
            params.append(None)
            dens.append(None)
            codes.append(child.status)
            continue
        if m == "atm":
            alpha, code = _sabr._solve_alpha_cell(s_atm, F, t, b, float(p["rho"]), float(p["nu"]))[:2]
        else:
            alpha, code = float(p["alpha"]), "ok"
        codes.append(code)
        if not math.isfinite(alpha):
            params.append(None)
            dens.append(None)
            warns.append(f"tau={t!r}: alpha_unavailable ({code})")
            continue
        sp = _sabr.SABRParams(alpha=alpha, beta=b, rho=float(p["rho"]), nu=float(p["nu"]))
        params.append(sp)
        if density:
            dc = _sabr.density_check(F, t, -math.log(DF) / t, sp.alpha, sp.beta, sp.rho, sp.nu, strikes=K,
                                     warn=False)
            if dc.negative_intervals:
                warnings.warn(_sabr.SABRDensityWarning(
                    f"SABR fit at tau {t!r} implies a negative density on {dc.negative_intervals} (minimum "
                    f"{dc.min_density:.6g} at K {dc.K_at_min:.6g}); see SABRFit.density"), stacklevel=2)
            if not dc.passed:
                warns.append(f"tau={t!r}: {dc.diagnostics['code']}")
            dens.append(dc)
        else:
            dens.append(None)
    diag = {"sigma_atm": tuple(sig), "sigma_atm_source": source, "alpha_bounds": problem.bounds.get("alpha", alpha_box)
            if m == "free" else alpha_box, "nu_max": _sabr.NU_MAX, "alpha_codes": tuple(codes),
            "density_checked": bool(density), "model_id": _sabr.MODEL_ID}
    return SABRFit(params=tuple(params), result=res, density=tuple(dens), beta=b, mode=m, measure=_sabr.MEASURE,
                   warnings=tuple(warns), diagnostics=MappingProxyType(diag))
