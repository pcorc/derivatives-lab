"""Model-agnostic least-squares calibration harness (Phase 7, contract §3; tag [M]).

Purpose
    Fit any model that prices a European smile slice (``ModelSpec.price_slice``) or returns Black vols
    directly (``ModelSpec.iv_slice``) to a set of market implied vols (``QuoteSet``) by bounded
    trust-region least squares with a Latin-hypercube multistart, then report standard errors and
    identifiability diagnostics. The model adapters (Heston, Merton, SABR) live in their own modules; this
    module never imports a model.

Equations
    Quotes (forward space, SF4 mapping): per quote i at expiry τ_i, forward F_i, discount factor DF_i,
        k_i = ln(K_i/F_i); Black vega_i = DF_i F_i φ(d1) √τ_i per 1.00 σ at the market IV.
    Weights (SF5): "vega" w_i = vega_i/Σ vega, "unit" w_i = 1/n, "spread" w_i ∝ 1/h_i² (h the IV half
        spread), normalized over the quote set (per-slice sets renormalize within the slice).
    Residuals (CH2): "iv" r_i = √w_i (IV_model − IV_mkt), the model price inverted by
        ``vol.implied_vol(P, F·DF, K, τ, −ln(DF)/τ, 0, right)`` (exact Black-76 in spot form);
        "vega_scaled_price" [X] r_i = √w_i (P_model − P_mkt)/vega_i; "price" r_i = √w_i (P_model − P_mkt),
        P_mkt = Black-76 at the market IV. A non-finite residual becomes the finite penalty
        √w_i·PENALTY_IV (vol units; in the "price" space √w_i·PENALTY_IV·vega_i, the price equivalent),
        counted per evaluation (ERRATA HP-33).
    Optimizer (CH3): ``scipy.optimize.least_squares(method="trf", jac="2-point", x_scale="jac",
        loss="linear", f_scale=1.0, diff_step=None, verbose=0, ftol, xtol, gtol, max_nfev)`` with every
        keyword explicit; cost = ½ Σ r_i².
    Multistart (CH4): starts in order warm start, model seed (only without warm start and x0), x0, then
        ``n_starts`` Latin-hypercube draws: rng = make_rng(seed); perm_j = rng.permutation(n) (j = 0..d−1);
        U = rng.random((n, d)); u_ij = (perm_j[i] + U_ij)/n; x = lb + u (ub − lb) (log-uniform for
        ``ModelSpec.log_scale``).
    Standard errors (CH5, ERRATA MS-33): parameters within 1e-10 (ub − lb) of a bound (or active) are
        snapped onto it; J = ∂r/∂θ by central differences (h_j = 1e-5 max(|x_j|, 1e-3 (ub_j − lb_j)),
        one-sided inward near a bound, actual step as denominator) over the free parameters not at a
        bound and with a non-zero column (‖J_j‖ > 1e-14 max‖J‖); classical cov = SSR/(n − p) (JᵀJ)⁻¹;
        sandwich HC1 = n/(n − p) (JᵀJ)⁻¹ Jᵀ diag(r²) J (JᵀJ)⁻¹ with r the weighted residual vector.
        Singular values below 1e-12 s_max, cond_n of those columns ≥ 1e7 (the resolution of the
        finite-difference columns: exactly collinear columns come out at cond_n ~3e7 to 2e11, where the
        inverse is round-off), or a non-positive variance, give "rank_deficient" and NaN SEs. Quotes
        penalized at the solution (non-finite model value, HP-33) are not observations: their rows leave J,
        r and n for the SEs, cond_n and the dof
        (``diagnostics["se_meta"]["n_penalized_at_solution"]``); n ≤ p over the remaining quotes gives
        NaN SEs and the warning "no_residual_dof". rmse_iv / rmse_weighted run over the quotes with a
        finite model IV (``diagnostics["rmse_n_quotes"]``); ``jacobian`` keeps every row. A best start
        with scipy success False gives status "not_converged" and the warning "not_converged".
        ``se="auto"`` picks HC1 for vega weights and classical for unit / spread weights.
    Identifiability (CH6): cond_n = s_max/s_min of J D⁻¹, D = diag(‖J_j‖) over the non-zero columns;
        weakest right-singular direction; correlation from the selected covariance; weakly identified
        when cond_n > COND_WARN, a finite relative SE > 1, or a zero column. ``identifiability`` also gives
        the noise sandwich Cov = B Aᵀ W Σ W A B, B = (Aᵀ W A)⁻¹ with A the unweighted Jacobian of the
        model quantity (IV or price) and Σ the iid noise variance mapped into that space (ERRATA MS-34); SEs and
        correlations are NaN when cond_n ≥ 1e7.

Units
    τ in ACT/365F years; prices, strikes, forwards per share (present value); vols decimal per √year;
    vega per 1.00 σ; residuals in decimal vol ("iv", "vega_scaled_price") or currency ("price");
    ``rmse_vol_pts`` = VOL_POINTS × the unweighted RMS IV error (the only vol-point scaling in
    ``dlab.calibration``); parameters and SEs in the model's own units.

Measures
    ``QuoteSet``: iv, vega, iv_half_spread "traded"; F, DF "Q" (caller-supplied) or, from a surface, the slices'
    own F and DF labels (each a sorted tuple over the slices). ``CalibrationResult`` /
    ``SliceFits`` (mixed): params, model_iv, se_*, cov, corr "Q-model:<model_id>"; market_iv "traded";
    residuals, iv_error, rmse_* ("Q-model:<model_id>", "traded"). ``IdentifiabilityReport``
    "Q-model:<model_id>".

Shapes
    Fits and reports return result objects with read-only arrays (outside R1); result scalars are Python
    floats. ``model_smile`` follows R1 over the broadcast of K and tau.

Limitations
    Natural parameters only (no transforms); ``LOSSES = ("linear",)`` (robust losses and robust SEs are
    deferred); the SEs are asymptotic (linearized) and the vega-scaled price space is a first-order proxy;
    the COND_WARN threshold (1e2) is a heuristic [H]; a NaN model value at a parameter corner is handled by
    a finite penalty, which flattens the objective there (a fit may stop on a penalized plateau: the
    result then records ``penalized_at_solution``). ``identifiability`` reports and never warns.

Sources: SPEC_DERIVATIVES_LAB §3.7, §5, §6.9, §10 risk 4; SPEC_heston_pq_box_rates §1.3, §6 A4, §10;
COMPONENT_CATALOG MS.C28, HP.C07 (harness parts); IMPLEMENTATION_PLAN §4 Phase 7, §7; docs/conventions.md §5,
§7; Phase 7 interface contract §0.3 CH1–CH11, §3; ERRATA MS-33, MS-34, HP-30, HP-33.
"""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Callable, Mapping

import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from .._util.rng import DEFAULT_SEED, make_rng
from ..core.daycount import to_utc_instant
from ..core.result import validate_measure
from ..core.snapshot import EMPTY
from ..vol.implied import implied_vol

__all__ = [
    "SPACES", "SCOPES", "SE_KINDS", "LOSSES", "RESULT_STATUS", "WEIGHT_KINDS", "PENALTY_IV", "COND_WARN",
    "CORR_FLAG", "DEFAULT_N_STARTS", "VOL_POINTS", "IdentifiabilityWarning", "QuoteSet", "ModelSpec",
    "CalibrationProblem", "StartRecord", "CalibrationResult", "SliceFits", "IdentifiabilityReport",
    "calibrate", "latin_hypercube", "identifiability",
]

SPACES = ("iv", "vega_scaled_price", "price")
SCOPES = ("per_slice", "joint")
SE_KINDS = ("auto", "classical", "sandwich")
LOSSES = ("linear",)                       # soft_l1 deferred (CH3)
RESULT_STATUS = ("converged", "not_converged", "all_starts_failed", "insufficient_quotes")
WEIGHT_KINDS = ("vega", "unit", "spread")
PENALTY_IV = 1.0
COND_WARN = 1e2
CORR_FLAG = 0.95
DEFAULT_N_STARTS = 5
VOL_POINTS = 100.0

_TAU_SNAP = 1e-12                          # relative tolerance for "the same expiry" (SF7 snap rule)
_BOUND_SNAP = 1e-10                        # CH3 nudge / CH5 snap, relative to ub − lb
_ZERO_COL = 1e-14                          # CH5 zero-column threshold, relative to max‖J_j‖
_RANK_TOL = 1e-12                          # CH5 rank deficiency, relative to s_max
# CH5 rank deficiency by cond_n: at the smallest step 1e-8 (ub − lb) the columns of J carry a relative round-off of
# a few eps/1e-8 = 2e-8, so s_min/s_max ≤ 1e-7 is not resolved (a flat-smile Merton fit has cond_n 2e5)
_COND_SINGULAR = 1e7
_DISPERSION_RTOL = 1e-6                    # CH4 multistart dispersion window
_RECORD_SCHEMA = 1


class IdentifiabilityWarning(UserWarning):
    """A calibration result is weakly identified (CH6: cond_n > COND_WARN, a relative SE > 1 or a zero
    Jacobian column)."""


# --------------------------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------------------------- #
def _ro_array(x, dtype=float) -> np.ndarray:
    out = np.array(x, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _ro_map(d: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if d is None:
        return EMPTY
    out = {}
    for key, val in d.items():
        out[key] = _ro_map(val) if isinstance(val, Mapping) else val
    return MappingProxyType(out)


def _is_number(x) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _finite_scalar(x, name: str) -> float:
    if not _is_number(x):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _float_vector(x, name: str, n: int | None = None) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == bool or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be numeric (floats), got dtype {a.dtype}")
    a = a.astype(float)
    if a.ndim > 1:
        raise ValueError(f"{name} must be a scalar or a 1-D array, got shape {a.shape}")
    if n is not None:
        try:
            a = np.broadcast_to(a, (n,)).astype(float)
        except ValueError:
            raise ValueError(f"{name} must have one value per quote ({n}), got shape {a.shape}") from None
    if np.isinf(a).any():
        raise ValueError(f"{name} must not contain +/-inf")
    return a


def _check_model_id(model_id) -> str:
    if not isinstance(model_id, str) or not model_id or any(c.isspace() for c in model_id):
        raise ValueError(f"model_id must be a non-empty string without whitespace, got {model_id!r}")
    validate_measure("Q-model:" + model_id)
    return model_id


def _black(F, K, tau, sigma, DF, is_call) -> np.ndarray:
    """Black-76 present value (forward space); NaN for a negative or non-finite sigma."""
    with np.errstate(all="ignore"):
        F, K, tau, sigma, DF = (np.asarray(v, float) for v in (F, K, tau, sigma, DF))
        s = sigma * np.sqrt(tau)
        d1 = np.log(F / K) / s + 0.5 * s
        d2 = d1 - s
        call = DF * (F * ndtr(d1) - K * ndtr(d2))
        put = DF * (K * ndtr(-d2) - F * ndtr(-d1))
        out = np.where(is_call, call, put)
        intrinsic = np.where(is_call, DF * np.maximum(F - K, 0.0), DF * np.maximum(K - F, 0.0))
        out = np.where(s == 0.0, intrinsic, out)
        return np.where(np.isfinite(sigma) & (sigma >= 0.0), out, np.nan)


def _black_vega(F, K, tau, sigma, DF) -> np.ndarray:
    """Black-76 vega dV/dσ per 1.00 σ: DF·F·φ(d1)·√τ."""
    with np.errstate(all="ignore"):
        s = sigma * np.sqrt(tau)
        d1 = np.log(F / K) / s + 0.5 * s
        return DF * F * np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) * np.sqrt(tau)


def _weights(kind: str, vega: np.ndarray, half_spread: np.ndarray) -> np.ndarray:
    n = vega.size
    if kind == "vega":
        return vega / vega.sum()
    if kind == "unit":
        return np.full(n, 1.0 / n)
    inv = 1.0 / half_spread**2
    return inv / inv.sum()


def _to_json(x: Any) -> Any:
    """Plain JSON data: mappings -> dict, sequences / arrays -> lists, NaN / inf -> None, instants -> ISO."""
    if isinstance(x, Mapping):
        return {str(k): _to_json(v) for k, v in x.items()}
    if isinstance(x, np.ndarray):
        if x.dtype.kind == "M":
            return [_to_json(v) for v in x.tolist()]
        return _to_json(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_to_json(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if isinstance(x, np.datetime64):
        return None if np.isnat(x) else str(np.datetime_as_string(x.astype("datetime64[us]"), unit="us")) + "Z"
    if x is None or isinstance(x, str):
        return x
    return repr(x)


def _from_json_floats(x, shape=None) -> np.ndarray:
    def conv(v):
        if isinstance(v, list):
            return [conv(u) for u in v]
        return np.nan if v is None else float(v)
    a = np.array(conv(x), dtype=float)
    if shape is not None:
        a = a.reshape(shape)
    return _ro_array(a)


def _from_json_map(x) -> Mapping[str, float]:
    return MappingProxyType({k: (np.nan if v is None else float(v)) for k, v in x.items()})


def _json_ro(x):
    if isinstance(x, dict):
        return MappingProxyType({k: _json_ro(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_json_ro(v) for v in x)
    return x


def _asof_from_json(x):
    return None if x is None else to_utc_instant(x, "asof")


def _snap_tau(taus: np.ndarray, t: float) -> int:
    """Index of the slice whose tau equals t (1e-12 relative), else -1."""
    if taus.size == 0 or not math.isfinite(t):
        return -1
    j = int(np.argmin(np.abs(taus - t)))
    return j if abs(taus[j] - t) <= _TAU_SNAP * max(1.0, abs(t)) else -1


# --------------------------------------------------------------------------------------------- #
# quote sets
# --------------------------------------------------------------------------------------------- #
_QUOTE_UNITS = MappingProxyType({
    "tau": "years (ACT/365F)", "K": "currency per share", "F": "currency per share",
    "DF": "discount factor (unitless)", "iv": "decimal vol per sqrt(year)",
    "vega": "currency per share per 1.00 vol", "weight": "unitless, sums to 1 over the set",
    "iv_half_spread": "decimal vol per sqrt(year)", "S": "currency per share",
    "slice_id": "index into taus", "taus": "years (ACT/365F)", "n": "count (quotes)",
    "n_slices": "count (expiries)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class QuoteSet:
    """Market implied vols to calibrate to, one row per quote (read-only arrays of shape (n,)).

    ``slice_id`` indexes ``taus`` (the sorted distinct expiries); each slice has one F and one DF.
    ``weight`` is normalized over the set (``select`` renormalizes). Quotes with a NaN IV are dropped
    at construction and counted in ``diagnostics["dropped_quote_counts"]`` (CH2). Measures (mixed): iv,
    vega, iv_half_spread "traded"; F, DF the slice label ("Q" for caller-supplied arrays, the surface's
    labels for ``from_surface``).
    """

    tau: np.ndarray
    K: np.ndarray
    F: np.ndarray
    DF: np.ndarray
    right: np.ndarray
    iv: np.ndarray
    vega: np.ndarray
    weight: np.ndarray
    iv_half_spread: np.ndarray
    slice_id: np.ndarray
    taus: np.ndarray
    S: float
    asof: np.datetime64 | None
    underlying: str | None
    snapshot_id: str | None
    weights_kind: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    n: int
    n_slices: int

    # ----------------------------------------------------------------------------------------- #
    @classmethod
    def _build(cls, *, tau, K, F, DF, right, iv, S, weights, iv_half_spread, asof, underlying, snapshot_id,
               f_labels=("Q",), df_labels=("Q",), dropped=None, extra_diag=None) -> "QuoteSet":
        if not isinstance(weights, str) or weights not in WEIGHT_KINDS:
            raise ValueError(f"weights must be one of {WEIGHT_KINDS}, got {weights!r}")
        S = _finite_scalar(S, "S")
        if S <= 0.0:
            raise ValueError(f"S must be > 0, got {S!r}")
        tau = _float_vector(tau, "tau")
        n0 = tau.size
        if tau.ndim == 0 or n0 == 0:
            raise ValueError("tau must be a non-empty 1-D array (one expiry per quote)")
        K = _float_vector(K, "K", n0)
        F = _float_vector(F, "F", n0)
        DF = _float_vector(DF, "DF", n0)
        iv = _float_vector(iv, "iv", n0)
        hs = (np.full(n0, np.nan) if iv_half_spread is None
              else _float_vector(iv_half_spread, "iv_half_spread", n0))
        for name, a in (("tau", tau), ("K", K), ("F", F), ("DF", DF)):
            if np.isnan(a).any() or np.any(a <= 0.0):
                raise ValueError(f"{name} must be finite and > 0 for every quote")
        if np.any(iv <= 0.0):
            raise ValueError("iv must be > 0 (NaN marks a missing quote and is dropped)")
        if np.any(hs < 0.0):
            raise ValueError("iv_half_spread must be >= 0 (NaN when unknown)")
        r = np.asarray(right)
        if r.ndim == 0:
            r = np.full(n0, str(r))
        if r.shape != (n0,) or not np.all(np.isin(r, ("call", "put"))):
            raise ValueError("right must be 'call', 'put' or one of those per quote")
        r = r.astype("<U4")
        if snapshot_id is not None and not isinstance(snapshot_id, str):
            raise ValueError(f"snapshot_id must be a string or None, got {snapshot_id!r}")
        if underlying is not None and not isinstance(underlying, str):
            raise ValueError(f"underlying must be a string or None, got {underlying!r}")
        asof = None if asof is None else to_utc_instant(asof, "asof")

        dropped = dict(dropped or {})
        keep = ~np.isnan(iv)
        dropped["nan_iv"] = dropped.get("nan_iv", 0) + int((~keep).sum())
        if not keep.any():
            raise ValueError("iv: no usable quote (every IV is NaN)")
        tau, K, F, DF, iv, hs, r = (a[keep] for a in (tau, K, F, DF, iv, hs, r))

        taus = np.unique(tau)
        slice_id = np.searchsorted(taus, tau)
        for j in range(taus.size):
            sel = slice_id == j
            if np.any(F[sel] != F[sel][0]):
                raise ValueError(f"F must be one value per expiry; tau {taus[j]!r} has {np.unique(F[sel])}")
            if np.any(DF[sel] != DF[sel][0]):
                raise ValueError(f"DF must be one value per expiry; tau {taus[j]!r} has {np.unique(DF[sel])}")
        vega = _black_vega(F, K, tau, iv, DF)
        if weights == "spread" and not np.all(np.isfinite(hs) & (hs > 0.0)):
            raise ValueError("weights='spread' needs a finite positive iv_half_spread on every quote")
        if weights == "vega" and not np.all(np.isfinite(vega) & (vega > 0.0)):
            raise ValueError("weights='vega' needs a finite positive Black vega at every quote")
        w = _weights(weights, vega, hs)
        f_labels = tuple(validate_measure(x) for x in f_labels)
        df_labels = tuple(validate_measure(x) for x in df_labels)
        measures = {"iv": ("traded",), "vega": ("traded",), "iv_half_spread": ("traded",),
                    "F": f_labels, "DF": df_labels}
        diag = {"dropped_quote_counts": dropped, "n_input": int(n0)}
        diag.update(extra_diag or {})
        return cls(tau=_ro_array(tau), K=_ro_array(K), F=_ro_array(F), DF=_ro_array(DF), right=_ro_array(r, "<U4"),
                   iv=_ro_array(iv), vega=_ro_array(vega), weight=_ro_array(w), iv_half_spread=_ro_array(hs),
                   slice_id=_ro_array(slice_id, np.int64), taus=_ro_array(taus), S=S, asof=asof,
                   underlying=underlying, snapshot_id=snapshot_id, weights_kind=weights,
                   measures=_ro_map(measures), units=_QUOTE_UNITS, diagnostics=_ro_map(diag),
                   n=int(tau.size), n_slices=int(taus.size))

    @classmethod
    def from_arrays(cls, *, tau, K, F, DF, right, iv, S, weights="vega", iv_half_spread=None, asof=None,
                    underlying=None, snapshot_id=None) -> "QuoteSet":
        """Quote set from per-quote arrays. ``tau`` sets the quote count n: tau must be a 1-D array (a
        scalar tau raises naming tau); K, F, DF, iv, iv_half_spread and right broadcast from scalars to
        n. One F and one DF per distinct tau (else
        ValueError naming F / DF); NaN IVs are dropped and counted; ±inf raises naming the argument;
        tau, K, F, DF must be finite and > 0. ``weights`` ∈ WEIGHT_KINDS ("spread" needs a finite
        positive ``iv_half_spread`` everywhere). F and DF are labelled "Q" (caller-supplied)."""
        return cls._build(tau=tau, K=K, F=F, DF=DF, right=right, iv=iv, S=S, weights=weights,
                          iv_half_spread=iv_half_spread, asof=asof, underlying=underlying,
                          snapshot_id=snapshot_id)

    @classmethod
    def from_surface(cls, surface, *, include_low_vega=False, taus=None) -> "QuoteSet":
        """Quote set from the nodes of a ``vol.surface.VolSurface``: the "ok" slices (or those whose
        tau is in ``taus``), nodes with ``use_in_fit`` (low-vega nodes too when ``include_low_vega``;
        the dropped count is recorded). Carries the surface's weights kind, asof, underlying,
        snapshot_id and F / DF labels."""
        if not isinstance(include_low_vega, bool):
            raise ValueError(f"include_low_vega must be a bool, got {include_low_vega!r}")
        ok = [s for s in surface.slices if s.status == "ok"]
        if taus is not None:
            want = np.atleast_1d(_float_vector(taus, "taus"))
            chosen = []
            for t in want:
                j = _snap_tau(np.array([s.tau for s in ok]), float(t))
                if j < 0:
                    raise ValueError(f"taus: no 'ok' surface slice at tau {float(t)!r}")
                chosen.append(ok[j])
            ok = sorted({id(s): s for s in chosen}.values(), key=lambda s: s.tau)
        if not ok:
            raise ValueError("surface has no 'ok' slice to calibrate to")
        cols = {k: [] for k in ("tau", "K", "F", "DF", "right", "iv", "hs")}
        n_low = 0
        for s in ok:
            use = np.asarray(s.use_in_fit, bool)
            m = np.ones_like(use) if include_low_vega else use
            n_low += int((~use).sum()) if not include_low_vega else 0
            cnt = int(m.sum())
            cols["tau"].append(np.full(cnt, float(s.tau)))
            cols["K"].append(np.asarray(s.K, float)[m])
            cols["F"].append(np.full(cnt, float(s.F)))
            cols["DF"].append(np.full(cnt, float(s.DF)))
            cols["right"].append(np.asarray(s.right)[m])
            cols["iv"].append(np.asarray(s.iv, float)[m])
            cols["hs"].append(np.asarray(s.iv_half_spread, float)[m])
        cat = {k: np.concatenate(v) for k, v in cols.items()}
        f_labels = tuple(sorted({lab for s in ok for lab in s.measures.get("F", ("Q",))}))
        df_labels = tuple(sorted({lab for s in ok for lab in s.measures.get("DF", ("Q",))}))
        return cls._build(tau=cat["tau"], K=cat["K"], F=cat["F"], DF=cat["DF"], right=cat["right"],
                          iv=cat["iv"], S=surface.S, weights=surface.weights, iv_half_spread=cat["hs"],
                          asof=surface.asof, underlying=surface.underlying, snapshot_id=surface.snapshot_id,
                          f_labels=f_labels, df_labels=df_labels, dropped={"low_vega": n_low},
                          extra_diag={"source": "vol_surface", "include_low_vega": include_low_vega})

    def select(self, slice_ids) -> "QuoteSet":
        """The quotes of the given slices (indices into ``taus``), in slice order, with weights
        renormalized over the selection."""
        ids = np.atleast_1d(np.asarray(slice_ids))
        if ids.dtype.kind not in "iu" or ids.ndim != 1 or ids.size == 0:
            raise ValueError(f"slice_ids must be a non-empty sequence of integer slice indices, got {slice_ids!r}")
        if np.unique(ids).size != ids.size or np.any(ids < 0) or np.any(ids >= self.n_slices):
            raise ValueError(f"slice_ids must be distinct indices in [0, {self.n_slices}), got {ids.tolist()}")
        m = np.isin(self.slice_id, ids)
        diag = dict(self.diagnostics)
        diag["selected_slices"] = tuple(int(i) for i in np.sort(ids))
        return QuoteSet._build(tau=self.tau[m], K=self.K[m], F=self.F[m], DF=self.DF[m], right=self.right[m],
                               iv=self.iv[m], S=self.S, weights=self.weights_kind,
                               iv_half_spread=self.iv_half_spread[m], asof=self.asof, underlying=self.underlying,
                               snapshot_id=self.snapshot_id, f_labels=self.measures["F"],
                               df_labels=self.measures["DF"],
                               dropped=dict(self.diagnostics.get("dropped_quote_counts", {})),
                               extra_diag={k: v for k, v in diag.items()
                                           if k not in ("dropped_quote_counts", "n_input")})


# --------------------------------------------------------------------------------------------- #
# model spec and problem
# --------------------------------------------------------------------------------------------- #
def _check_bounds_map(bounds, names: tuple[str, ...], arg: str, *, require_all: bool) -> dict:
    if not isinstance(bounds, Mapping):
        raise ValueError(f"{arg} must be a mapping name -> (lb, ub), got {type(bounds).__name__}")
    unknown = [k for k in bounds if k not in names]
    if unknown:
        raise ValueError(f"{arg} has unknown parameter names {unknown}; parameters are {names}")
    if require_all:
        missing = [k for k in names if k not in bounds]
        if missing:
            raise ValueError(f"{arg} is missing parameters {missing}")
    out = {}
    for k, pair in bounds.items():
        try:
            lb, ub = pair
        except (TypeError, ValueError):
            raise ValueError(f"{arg}[{k!r}] must be a pair (lb, ub), got {pair!r}") from None
        lb = _finite_scalar(lb, f"{arg}[{k!r}] lower bound")
        ub = _finite_scalar(ub, f"{arg}[{k!r}] upper bound")
        if not lb < ub:
            raise ValueError(f"{arg}[{k!r}] needs lb < ub, got ({lb!r}, {ub!r})")
        out[k] = (lb, ub)
    return out


@dataclass(frozen=True, kw_only=True, eq=False)
class ModelSpec:
    """A model as the harness sees it (CH1).

    ``price_slice(params, *, tau, K, F, DF, right, S)`` -> present-value prices of one slice, or
    ``iv_slice(params, *, tau, K, F, DF, S)`` -> Black vols of one slice (exactly one of the two);
    ``params`` is a mapping name -> float over every parameter. ``seed(quotes)`` -> a start mapping
    (identifiability seed, CH4); ``check(params)`` -> diagnostics at the solution (its "warnings"
    entries become result warnings). ``log_scale``: parameters drawn log-uniformly (lb > 0)."""

    model_id: str
    param_names: tuple[str, ...]
    bounds: Mapping[str, tuple[float, float]]
    price_slice: Callable[..., np.ndarray] | None = None
    iv_slice: Callable[..., np.ndarray] | None = None
    seed: Callable[[QuoteSet], Mapping[str, float]] | None = None
    check: Callable[[Mapping[str, float]], Mapping[str, Any]] | None = None
    log_scale: tuple[str, ...] = ()

    def __post_init__(self):
        _check_model_id(self.model_id)
        names = self.param_names
        if isinstance(names, str) or not all(isinstance(n, str) and n.isidentifier() for n in names) \
                or len(names) == 0:
            raise ValueError(f"param_names must be a non-empty sequence of identifiers, got {names!r}")
        names = tuple(names)
        if len(set(names)) != len(names):
            raise ValueError(f"param_names has duplicate names: {names}")
        object.__setattr__(self, "param_names", names)
        b = _check_bounds_map(self.bounds, names, "bounds", require_all=True)
        object.__setattr__(self, "bounds", MappingProxyType({k: b[k] for k in names}))
        if (self.price_slice is None) == (self.iv_slice is None):
            raise ValueError("price_slice / iv_slice: exactly one of the two must be given")
        for nm in ("price_slice", "iv_slice", "seed", "check"):
            f = getattr(self, nm)
            if f is not None and not callable(f):
                raise ValueError(f"{nm} must be callable or None")
        ls = (self.log_scale,) if isinstance(self.log_scale, str) else tuple(self.log_scale)
        for nm in ls:
            if nm not in names:
                raise ValueError(f"log_scale names unknown parameter {nm!r}")
            if not self.bounds[nm][0] > 0.0:
                raise ValueError(f"log_scale parameter {nm!r} needs a lower bound > 0")
        object.__setattr__(self, "log_scale", ls)

    @property
    def label(self) -> str:
        return "Q-model:" + self.model_id


@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationProblem:
    """Quotes + model + optional bound overrides, fixed parameters, residual space and loss (CH2, CH11).
    ``bounds`` None -> the model's bounds; a partial mapping overrides the named parameters (the stored
    field is the resolved full mapping)."""

    quotes: QuoteSet
    model: ModelSpec
    bounds: Mapping[str, tuple[float, float]] | None = None
    fixed: Mapping[str, float] = field(default_factory=lambda: EMPTY)
    space: str = "iv"
    loss: str = "linear"

    def __post_init__(self):
        if not isinstance(self.quotes, QuoteSet):
            raise ValueError(f"quotes must be a QuoteSet, got {type(self.quotes).__name__}")
        if not isinstance(self.model, ModelSpec):
            raise ValueError(f"model must be a ModelSpec, got {type(self.model).__name__}")
        names = self.model.param_names
        b = dict(self.model.bounds)
        if self.bounds is not None:
            b.update(_check_bounds_map(self.bounds, names, "bounds", require_all=False))
        object.__setattr__(self, "bounds", MappingProxyType({k: b[k] for k in names}))
        if not isinstance(self.fixed, Mapping):
            raise ValueError(f"fixed must be a mapping name -> value, got {type(self.fixed).__name__}")
        unknown = [k for k in self.fixed if k not in names]
        if unknown:
            raise ValueError(f"fixed names unknown parameters {unknown}; parameters are {names}")
        fx = {k: _finite_scalar(v, f"fixed[{k!r}]") for k, v in self.fixed.items()}
        if len(fx) == len(names):
            raise ValueError("fixed: every parameter is fixed, nothing to calibrate")
        object.__setattr__(self, "fixed", MappingProxyType(fx))
        if self.space not in SPACES:
            raise ValueError(f"space must be one of {SPACES}, got {self.space!r}")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES} (robust losses are deferred), got {self.loss!r}")

    @property
    def free(self) -> tuple[str, ...]:
        return tuple(n for n in self.model.param_names if n not in self.fixed)


# --------------------------------------------------------------------------------------------- #
# results
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class StartRecord:
    """One multistart run: kind "warm" | "seed" | "x0" | "lhs"; x0 (after the CH3 nudge) and x (free
    parameters); cost ½Σr² (NaN when every residual at the end was a penalty); scipy's success, status,
    message, nfev (documentation: they differ across scipy versions); model calls of this start."""

    index: int
    kind: str
    x0: np.ndarray
    x: np.ndarray
    cost: float
    success: bool
    status: int
    message: str
    nfev: int
    n_model_calls: int

    def to_record(self) -> dict:
        return {f.name: _to_json(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_record(cls, rec) -> "StartRecord":
        return cls(index=int(rec["index"]), kind=rec["kind"], x0=_from_json_floats(rec["x0"]),
                   x=_from_json_floats(rec["x"]), cost=np.nan if rec["cost"] is None else float(rec["cost"]),
                   success=bool(rec["success"]), status=int(rec["status"]), message=rec["message"],
                   nfev=int(rec["nfev"]), n_model_calls=int(rec["n_model_calls"]))


_STR_FIELDS = ("model_id", "status", "message", "scope", "space", "weights_kind", "loss", "se_kind", "underlying",
               "snapshot_id")
_BOOL_FIELDS = ("success", "identified", "penalized_at_solution")
_INT_FIELDS = ("n_model_calls", "n_residual_evals", "n_penalized_evals")
_FLOAT_FIELDS = ("S", "cost", "rmse_iv", "rmse_vol_pts", "rmse_weighted", "cond_n")
_TUPLE_FIELDS = ("param_names", "free", "at_bound", "unidentified", "rel_se_gt1", "warnings")
_MAP_FIELDS = ("fixed", "params", "se", "se_classical", "se_sandwich", "weakest_direction")
_VEC_FIELDS = ("x", "slice_taus", "slice_F", "slice_DF", "tau", "K", "k", "weight", "market_iv", "model_iv",
               "iv_error", "residuals", "singular_values")


def _check_smile_inputs(K, tau):
    Ka = np.asarray(K)
    ta = np.asarray(tau)
    for name, a in (("K", Ka), ("tau", ta)):
        if a.dtype == bool or a.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be numeric, got dtype {a.dtype}")
        if np.isinf(a.astype(float)).any():
            raise ValueError(f"{name} must not contain +/-inf")
        with np.errstate(invalid="ignore"):
            if np.any(a.astype(float) <= 0.0):
                raise ValueError(f"{name} must be > 0")
    return Ka.astype(float), ta.astype(float)


@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationResult:
    """One fitted parameter vector with its quotes, residuals, standard errors and identifiability
    diagnostics (CH5, CH6, CH9). Arrays are read-only; scalars Python floats; outside R1.

    Per-quote fields (tau, K, k, right, weight, market_iv, model_iv, iv_error = model_iv − market_iv,
    residuals = the weighted residual vector r in ``space``) follow the quote set's order. ``jacobian``
    is ∂r/∂θ over ``free`` at the (snapped) solution; ``cov`` / ``corr`` the selected covariance over
    ``free`` (NaN rows for parameters at a bound, unidentified, or when rank deficient). ``model`` (not
    serialized) is the spec the fit used; ``model_smile`` needs it."""

    model_id: str
    param_names: tuple[str, ...]
    free: tuple[str, ...]
    fixed: Mapping[str, float]
    params: Mapping[str, float]
    x: np.ndarray
    status: str
    success: bool
    message: str
    scope: str
    slice_taus: np.ndarray
    slice_F: np.ndarray
    slice_DF: np.ndarray
    S: float
    cost: float
    rmse_iv: float
    rmse_vol_pts: float
    rmse_weighted: float
    tau: np.ndarray
    K: np.ndarray
    k: np.ndarray
    right: np.ndarray
    weight: np.ndarray
    market_iv: np.ndarray
    model_iv: np.ndarray
    iv_error: np.ndarray
    residuals: np.ndarray
    space: str
    weights_kind: str
    loss: str
    jacobian: np.ndarray
    cond_n: float
    singular_values: np.ndarray
    weakest_direction: Mapping[str, float]
    se: Mapping[str, float]
    se_kind: str
    se_classical: Mapping[str, float]
    se_sandwich: Mapping[str, float]
    cov: np.ndarray
    corr: np.ndarray
    at_bound: tuple[str, ...]
    unidentified: tuple[str, ...]
    high_corr_pairs: tuple[tuple[str, str, float], ...]
    rel_se_gt1: tuple[str, ...]
    identified: bool
    starts: tuple[StartRecord, ...]
    n_model_calls: int
    n_residual_evals: int
    n_penalized_evals: int
    penalized_at_solution: bool
    seed_info: Mapping[str, Any]
    asof: np.datetime64 | None
    underlying: str | None
    snapshot_id: str | None
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    warnings: tuple[str, ...]
    diagnostics: Mapping[str, Any]
    model: ModelSpec | None = field(default=None, repr=False)

    # ----------------------------------------------------------------------------------------- #
    def _slice_index(self, tau: float) -> int:
        j = _snap_tau(self.slice_taus, float(tau))
        if j < 0:
            raise ValueError(f"tau {float(tau)!r} is not a fitted slice expiry; fitted taus are "
                             f"{self.slice_taus.tolist()}")
        return j

    def forward(self, tau) -> float:
        """The forward F of the fitted slice at ``tau`` (exact expiry, 1e-12 relative), a Python float."""
        if np.ndim(tau) != 0:
            raise ValueError("tau must be a scalar expiry")
        t = _finite_scalar(np.asarray(tau).item() if isinstance(tau, np.ndarray) else tau, "tau")
        return float(self.slice_F[self._slice_index(t)])

    def model_smile(self, K, tau, *, return_info=False):
        """Model implied vol at strikes K and fitted slice expiries tau (R1 over the broadcast), at the
        fitted parameters and the slice F, DF, through ``self.model``: ``iv_slice`` directly, or
        ``price_slice`` of the OTM leg (put for K < F, call for K ≥ F) inverted by ``implied_vol``.
        A non-invertible model price gives NaN with its ``implied_vol`` code in ``info["code"]``; NaN K
        or tau propagates (code "nan_input"). ``model`` None (a ``from_record`` rebuild without
        ``model=``) raises ValueError naming model; a tau that is not a fitted slice raises naming tau."""
        if self.model is None:
            raise ValueError("model is None (rebuilt by from_record without model=): pass the ModelSpec")
        if not isinstance(return_info, bool):
            raise ValueError(f"return_info must be a bool, got {return_info!r}")
        Ka, ta = _check_smile_inputs(K, tau)
        scalar = Ka.ndim == 0 and ta.ndim == 0
        Kb, tb = np.broadcast_arrays(Ka, ta)
        shape = Kb.shape
        Kf, tf = Kb.ravel(), tb.ravel()
        sid = np.full(Kf.size, -1)
        for i, t in enumerate(tf):
            if not math.isnan(t):
                sid[i] = self._slice_index(t)
        iv, code = _model_iv_cells(self.model, self.params, self.S, self.slice_taus, self.slice_F,
                                   self.slice_DF, Kf, sid)
        iv = iv.reshape(shape)
        code = code.reshape(shape)
        if scalar:
            iv = float(iv)
            code = str(code)
        if not return_info:
            return iv
        return iv, {"code": code, "measure": "Q-model:" + self.model_id, "model_id": self.model_id}

    # ----------------------------------------------------------------------------------------- #
    def to_record(self) -> dict:
        """Plain JSON data of every field except ``model`` (arrays as lists, NaN as None, asof as ISO
        UTC text), with ``measures``; ``from_record`` round-trips it."""
        rec = {"record_type": "CalibrationResult", "schema_version": _RECORD_SCHEMA}
        for f in fields(self):
            if f.name == "model":
                continue
            v = getattr(self, f.name)
            if f.name == "starts":
                rec[f.name] = [s.to_record() for s in v]
            else:
                rec[f.name] = _to_json(v)
        return rec

    @classmethod
    def from_record(cls, record, *, model=None) -> "CalibrationResult":
        """Rebuild a result from ``to_record()`` data (``json.loads`` output accepted). ``model`` (a
        ModelSpec with the same model_id and param_names) restores ``model_smile``."""
        if not isinstance(record, Mapping) or record.get("record_type") != "CalibrationResult":
            raise ValueError("record must be a CalibrationResult record (to_record output)")
        if model is not None:
            if not isinstance(model, ModelSpec):
                raise ValueError(f"model must be a ModelSpec or None, got {type(model).__name__}")
            if model.model_id != record["model_id"] or tuple(model.param_names) != tuple(record["param_names"]):
                raise ValueError("model does not match the record's model_id / param_names")
        kw: dict[str, Any] = {}
        for nm in _STR_FIELDS:
            kw[nm] = record[nm]
        for nm in _BOOL_FIELDS:
            kw[nm] = bool(record[nm])
        for nm in _INT_FIELDS:
            kw[nm] = int(record[nm])
        for nm in _FLOAT_FIELDS:
            kw[nm] = np.nan if record[nm] is None else float(record[nm])
        for nm in _TUPLE_FIELDS:
            kw[nm] = tuple(record[nm])
        for nm in _MAP_FIELDS:
            kw[nm] = _from_json_map(record[nm])
        for nm in _VEC_FIELDS:
            kw[nm] = _from_json_floats(record[nm])
        n, p = len(record["tau"]), len(record["free"])
        kw["right"] = _ro_array(record["right"], "<U4")
        kw["jacobian"] = _from_json_floats(record["jacobian"], (n, p))
        kw["cov"] = _from_json_floats(record["cov"], (p, p))
        kw["corr"] = _from_json_floats(record["corr"], (p, p))
        kw["high_corr_pairs"] = tuple((a, b, np.nan if c is None else float(c))
                                      for a, b, c in record["high_corr_pairs"])
        kw["starts"] = tuple(StartRecord.from_record(s) for s in record["starts"])
        kw["seed_info"] = _json_ro(record["seed_info"])
        kw["asof"] = _asof_from_json(record["asof"])
        kw["measures"] = MappingProxyType({k: tuple(v) for k, v in record["measures"].items()})
        kw["units"] = MappingProxyType(dict(record["units"]))
        kw["diagnostics"] = _json_ro(record["diagnostics"])
        return cls(**kw, model=model)


@dataclass(frozen=True, kw_only=True, eq=False)
class SliceFits:
    """Per-slice fits (``calibrate(scope="per_slice")``): one ``CalibrationResult`` per expiry
    (``status`` per slice; ``params_table`` (n_slices, n_params) with NaN for failed slices). Each child
    carries ``model`` too. Outside R1."""

    results: tuple[CalibrationResult, ...]
    taus: np.ndarray
    status: np.ndarray
    param_names: tuple[str, ...]
    params_table: np.ndarray
    model_id: str
    measures: Mapping[str, tuple[str, ...]]
    warnings: tuple[str, ...]
    diagnostics: Mapping[str, Any]
    model: ModelSpec | None = field(default=None, repr=False)

    def _child(self, tau: float) -> CalibrationResult:
        j = _snap_tau(self.taus, float(tau))
        if j < 0:
            raise ValueError(f"tau {float(tau)!r} is not a fitted slice expiry; fitted taus are {self.taus.tolist()}")
        return self.results[j]

    def forward(self, tau) -> float:
        """The forward of the slice at ``tau`` (exact expiry), a Python float."""
        if np.ndim(tau) != 0:
            raise ValueError("tau must be a scalar expiry")
        t = _finite_scalar(np.asarray(tau).item() if isinstance(tau, np.ndarray) else tau, "tau")
        return self._child(t).forward(t)

    def model_smile(self, K, tau, *, return_info=False):
        """Model IV of each cell's own slice fit (R1 over the broadcast of K and tau; as
        ``CalibrationResult.model_smile``)."""
        if self.model is None:
            raise ValueError("model is None (rebuilt by from_record without model=): pass the ModelSpec")
        if not isinstance(return_info, bool):
            raise ValueError(f"return_info must be a bool, got {return_info!r}")
        Ka, ta = _check_smile_inputs(K, tau)
        scalar = Ka.ndim == 0 and ta.ndim == 0
        Kb, tb = np.broadcast_arrays(Ka, ta)
        shape = Kb.shape
        Kf, tf = Kb.ravel(), tb.ravel()
        iv = np.full(Kf.size, np.nan)
        code = np.full(Kf.size, "nan_input", dtype="<U24")
        sid = np.array([-1 if math.isnan(t) else _snap_tau(self.taus, t) for t in tf], dtype=int)
        bad = (sid < 0) & ~np.isnan(tf)
        if bad.any():
            raise ValueError(f"tau {float(tf[bad][0])!r} is not a fitted slice expiry; fitted taus are "
                             f"{self.taus.tolist()}")
        for j in np.unique(sid[sid >= 0]):
            m = sid == j
            child = self.results[j]
            v, c = child.model_smile(Kf[m], tf[m], return_info=True)
            iv[m] = v
            code[m] = c["code"]
        iv = iv.reshape(shape)
        code = code.reshape(shape)
        if scalar:
            iv, code = float(iv), str(code)
        if not return_info:
            return iv
        return iv, {"code": code, "measure": "Q-model:" + self.model_id, "model_id": self.model_id}

    def to_record(self) -> dict:
        """Plain JSON data (children as CalibrationResult records), with ``measures``; excludes model."""
        return {"record_type": "SliceFits", "schema_version": _RECORD_SCHEMA,
                "results": [r.to_record() for r in self.results], "taus": _to_json(self.taus),
                "status": _to_json(self.status), "param_names": list(self.param_names),
                "params_table": _to_json(self.params_table), "model_id": self.model_id,
                "measures": _to_json(self.measures), "warnings": list(self.warnings),
                "diagnostics": _to_json(self.diagnostics)}

    @classmethod
    def from_record(cls, record, *, model=None) -> "SliceFits":
        if not isinstance(record, Mapping) or record.get("record_type") != "SliceFits":
            raise ValueError("record must be a SliceFits record (to_record output)")
        results = tuple(CalibrationResult.from_record(r, model=model) for r in record["results"])
        n, p = len(record["taus"]), len(record["param_names"])
        return cls(results=results, taus=_from_json_floats(record["taus"]),
                   status=_ro_array(record["status"], "<U24"), param_names=tuple(record["param_names"]),
                   params_table=_from_json_floats(record["params_table"], (n, p)), model_id=record["model_id"],
                   measures=MappingProxyType({k: tuple(v) for k, v in record["measures"].items()}),
                   warnings=tuple(record["warnings"]), diagnostics=_json_ro(record["diagnostics"]), model=model)


@dataclass(frozen=True, kw_only=True, eq=False)
class IdentifiabilityReport:
    """CH6 diagnostics at given parameters without fitting (``identifiability``). ``se`` is NaN unless
    ``noise_sd`` was given; ``jacobian`` is ∂r/∂θ of the weighted residual over ``free``."""

    free: tuple[str, ...]
    cond_n: float
    singular_values: np.ndarray
    weakest_direction: Mapping[str, float]
    corr: np.ndarray
    high_corr_pairs: tuple
    se: Mapping[str, float]
    jacobian: np.ndarray
    unidentified: tuple[str, ...]
    weakly_identified: bool
    measure: str
    diagnostics: Mapping[str, Any]


# --------------------------------------------------------------------------------------------- #
# evaluation engine
# --------------------------------------------------------------------------------------------- #
def _model_iv_cells(model: ModelSpec, params: Mapping[str, float], S: float, taus, Fs, DFs, K, sid):
    """Model IV (and code) per cell for slice ids ``sid`` (-1 = NaN cell): one model call per slice,
    one ``implied_vol`` call for all priced cells (OTM legs)."""
    n = K.size
    iv = np.full(n, np.nan)
    code = np.full(n, "nan_input", dtype="<U24")
    live = (sid >= 0) & np.isfinite(K)
    if not all(math.isfinite(float(v)) for v in params.values()):
        code[live] = "params_unavailable"
        return iv, code
    if not live.any():
        return iv, code
    idx = np.flatnonzero(live)
    tau_c = taus[sid[idx]]
    F_c = Fs[sid[idx]]
    DF_c = DFs[sid[idx]]
    K_c = K[idx]
    right_c = np.where(K_c < F_c, "put", "call").astype("<U4")
    p = dict(params)
    out = np.empty(idx.size)
    with np.errstate(all="ignore"):
        for j in np.unique(sid[idx]):
            m = sid[idx] == j
            kw = dict(tau=float(taus[j]), K=K_c[m].copy(), F=float(Fs[j]), DF=float(DFs[j]), S=S)
            if model.iv_slice is not None:
                out[m] = _as_slice_output(model.iv_slice(p, **kw), int(m.sum()))
            else:
                out[m] = _as_slice_output(model.price_slice(p, right=right_c[m].copy(), **kw), int(m.sum()))
        if model.iv_slice is not None:
            iv[idx] = out
            code[idx] = np.where(np.isfinite(out), "ok", "non_finite_model_iv")
            return iv, code
        v, info = implied_vol(out, F_c * DF_c, K_c, tau_c, -np.log(DF_c) / tau_c, 0.0, right_c, return_info=True)
    iv[idx] = np.asarray(v, float).reshape(idx.size)
    code[idx] = np.asarray(info["code"]).reshape(idx.size)
    iv[code == "at_lower_bound"] = np.nan          # sigma = 0 is not an invertible price (CH9)
    return iv, code


def _as_slice_output(y, n: int) -> np.ndarray:
    a = np.asarray(y, dtype=float)
    if a.size != n and a.ndim != 0:
        raise ValueError(f"model returned {a.size} values for a slice of {n} quotes")
    return np.broadcast_to(a.reshape(-1) if a.ndim else a, (n,))


class _Engine:
    """Residuals of one (quotes, model, fixed, space) design over the free-parameter vector."""

    def __init__(self, quotes: QuoteSet, model: ModelSpec, free, fixed, space):
        self.q = quotes
        self.model = model
        self.free = tuple(free)
        self.fixed = dict(fixed)
        self.space = space
        self.sw = np.sqrt(np.asarray(quotes.weight, float))
        self.is_call = np.asarray(quotes.right) == "call"
        self.groups = []
        for j, t in enumerate(quotes.taus):
            idx = np.flatnonzero(quotes.slice_id == j)
            self.groups.append((float(t), idx, float(quotes.F[idx[0]]), float(quotes.DF[idx[0]])))
        self.p_mkt = _black(quotes.F, quotes.K, quotes.tau, quotes.iv, quotes.DF, self.is_call)
        self.n_model_calls = 0
        self.n_residual_evals = 0
        self.n_penalized_evals = 0

    def params(self, x) -> dict[str, float]:
        p = dict(self.fixed)
        for name, v in zip(self.free, np.asarray(x, float)):
            p[name] = float(v)
        return {n: p[n] for n in self.model.param_names}

    def model_values(self, x):
        """(prices or None, model IVs or None) at x; model IVs computed only when the space or the
        model needs them (``need_iv``)."""
        q = self.q
        p = self.params(x)
        vals = np.empty(q.n)
        for t, idx, F, DF in self.groups:
            kw = dict(tau=t, K=q.K[idx].copy(), F=F, DF=DF, S=q.S)
            self.n_model_calls += 1
            if self.model.iv_slice is not None:
                vals[idx] = _as_slice_output(self.model.iv_slice(p, **kw), idx.size)
            else:
                vals[idx] = _as_slice_output(self.model.price_slice(p, right=q.right[idx].copy(), **kw), idx.size)
        if self.model.iv_slice is not None:
            return None, vals
        return vals, None

    def invert(self, prices):
        q = self.q
        v, info = implied_vol(prices, q.F * q.DF, q.K, q.tau, -np.log(q.DF) / q.tau, 0.0, q.right,
                              return_info=True)
        iv = np.asarray(v, float).reshape(q.n)
        code = np.asarray(info["code"]).reshape(q.n)
        return np.where(code == "at_lower_bound", np.nan, iv), code

    def evaluate(self, x, *, want_iv=False):
        """Residual vector r(x) (finite), penalty mask, and (if asked or needed) model IVs / codes."""
        q = self.q
        self.n_residual_evals += 1
        with np.errstate(all="ignore"):
            prices, ivs = self.model_values(x)
            codes = None
            if self.space == "iv":
                if ivs is None:
                    ivs, codes = self.invert(prices)
                res = self.sw * (ivs - q.iv)
                pen = self.sw * PENALTY_IV
            else:
                if prices is None:
                    prices = _black(q.F, q.K, q.tau, ivs, q.DF, self.is_call)
                res = self.sw * (prices - self.p_mkt)
                pen = self.sw * PENALTY_IV
                if self.space == "vega_scaled_price":
                    res = res / q.vega
                else:
                    pen = pen * q.vega
                if want_iv and ivs is None:
                    ivs, codes = self.invert(prices)
            bad = ~np.isfinite(res)
            if bad.any():
                self.n_penalized_evals += 1
                res = np.where(bad, pen, res)
        if want_iv and codes is None:
            codes = np.where(np.isfinite(ivs), "ok", "non_finite_model_iv")
        return res, bad, ivs, codes

    def residual(self, x):
        return self.evaluate(x)[0]


def _jacobian_ch5(fun, x, lb, ub) -> np.ndarray:
    x = np.asarray(x, float)
    cols = []
    r0 = None
    for j in range(x.size):
        h = 1e-5 * max(abs(x[j]), 1e-3 * (ub[j] - lb[j]))
        xp, xm = x.copy(), x.copy()
        if x[j] + h > ub[j]:
            xm[j] = x[j] - h
            r0 = fun(x) if r0 is None else r0
            cols.append((r0 - fun(xm)) / (x[j] - xm[j]))
        elif x[j] - h < lb[j]:
            xp[j] = x[j] + h
            r0 = fun(x) if r0 is None else r0
            cols.append((fun(xp) - r0) / (xp[j] - x[j]))
        else:
            xp[j] = x[j] + h
            xm[j] = x[j] - h
            cols.append((fun(xp) - fun(xm)) / (xp[j] - xm[j]))
    return np.column_stack(cols) if cols else np.zeros((0, 0))


def _zero_columns(J) -> np.ndarray:
    nrm = np.linalg.norm(J, axis=0)
    if nrm.size == 0 or not np.isfinite(nrm).all() or nrm.max() <= 0.0:
        return np.ones(nrm.size, bool) if nrm.size and np.isfinite(nrm).all() else np.zeros(nrm.size, bool)
    return nrm <= _ZERO_COL * nrm.max()


def _ident_core(J, names):
    """cond_n, normalized singular values and weakest direction over the non-zero columns of J."""
    zero = _zero_columns(J)
    keep = ~zero
    Jk = J[:, keep]
    kept = [n for n, k in zip(names, keep) if k]
    if Jk.shape[1] == 0 or not np.isfinite(Jk).all():
        return float("nan"), np.full(Jk.shape[1], np.nan), {n: float("nan") for n in kept}, zero
    Jn = Jk / np.linalg.norm(Jk, axis=0)
    _, s, Vt = np.linalg.svd(Jn, full_matrices=False)
    v = Vt[-1]
    if v[np.argmax(np.abs(v))] < 0:
        v = -v
    cond = float(s[0] / s[-1]) if s[-1] > 0 else float("inf")
    return cond, s, {n: float(c) for n, c in zip(kept, v)}, zero


def _corr(cov):
    with np.errstate(all="ignore"):
        sd = np.sqrt(np.diag(cov))
        return cov / np.outer(sd, sd)


def _high_corr(corr, names):
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = corr[i, j]
            if math.isfinite(c) and abs(c) > CORR_FLAG:
                out.append((names[i], names[j], float(c)))
    return tuple(out)


def _check_tolerance(v, name):
    v = _finite_scalar(v, name)
    if v <= 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    return v


def _check_int(v, name, lower):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < lower:
        raise ValueError(f"{name} must be an integer >= {lower}, got {v!r}")
    return int(v)


# --------------------------------------------------------------------------------------------- #
# Latin hypercube (CH4)
# --------------------------------------------------------------------------------------------- #
def latin_hypercube(n, lb, ub, *, seed=DEFAULT_SEED, log_scale=None) -> tuple[np.ndarray, dict]:
    """n Latin-hypercube points in the box [lb, ub] (shape (n, d)) by the normative CH4 algorithm:
    ``rng, info = make_rng(seed)``; perm_j = rng.permutation(n) for j = 0..d−1; U = rng.random((n, d));
    u_ij = (perm_j[i] + U_ij)/n; x = lb + u (ub − lb), or log-uniform exp(ln lb + u (ln ub − ln lb)) on
    the dimensions flagged by the bool mask ``log_scale`` (lb > 0 there). Returns (points, seed info per
    R3: replay with ``seed=info["seed"]``; a Generator is recorded as "generator")."""
    n = _check_int(n, "n", 0)
    lb = np.atleast_1d(_float_vector(lb, "lb"))
    ub = np.atleast_1d(_float_vector(ub, "ub"))
    if lb.shape != ub.shape or lb.ndim != 1 or lb.size == 0:
        raise ValueError("lb and ub must be 1-D arrays of the same non-zero length")
    if np.isnan(lb).any() or np.isnan(ub).any() or not np.all(lb < ub):
        raise ValueError("lb / ub must be finite with lb < ub in every dimension")
    d = lb.size
    if log_scale is None:
        ls = np.zeros(d, bool)
    else:
        ls = np.asarray(log_scale)
        if ls.dtype != bool or ls.shape != (d,):
            raise ValueError(f"log_scale must be a bool mask of length {d}")
        if np.any(ls & ~(lb > 0.0)):
            raise ValueError("log_scale dimensions need lb > 0")
    rng, info = make_rng(seed)
    perms = np.stack([rng.permutation(n) for _ in range(d)], axis=1) if n else np.zeros((0, d), int)
    U = rng.random((n, d))
    u = (perms + U) / n if n else np.zeros((0, d))
    x = lb + u * (ub - lb)
    if ls.any():
        llb = np.log(np.where(ls, lb, 1.0))
        lub = np.log(np.where(ls, ub, 1.0))
        x = np.where(ls, np.exp(llb + u * (lub - llb)), x)
    return x, dict(info)


# --------------------------------------------------------------------------------------------- #
# calibrate
# --------------------------------------------------------------------------------------------- #
def _unwrap_warm(warm):
    if warm is None:
        return None
    if isinstance(warm, (CalibrationResult, SliceFits)):
        return warm
    inner = getattr(warm, "result", None)
    if isinstance(inner, (CalibrationResult, SliceFits)):
        return inner
    raise ValueError("warm_start must be a CalibrationResult, a SliceFits or a fit object with .result "
                     f"(a bare parameter mapping is x0=), got {type(warm).__name__}")


def _check_warm(prior, problem: CalibrationProblem, scope: str):
    m = problem.model
    if prior.model_id != m.model_id or tuple(prior.param_names) != m.param_names:
        raise ValueError(f"warm_start is a {prior.model_id!r} fit with {prior.param_names}; the problem's model is "
                         f"{m.model_id!r} with {m.param_names}")
    if scope == "joint" and isinstance(prior, SliceFits):
        raise ValueError("warm_start: a SliceFits warm-starts scope='per_slice' only")
    qa = problem.quotes.asof
    if qa is None:
        raise ValueError("warm_start needs quotes.asof (point-in-time check, conventions §7)")
    pa = prior.results[0].asof if isinstance(prior, SliceFits) else prior.asof
    if pa is None:
        raise ValueError("warm_start has no asof: its point in time cannot be checked")
    if pa > qa:
        raise ValueError(f"warm_start is dated {pa} after quotes.asof {qa} (look-ahead, conventions §7)")
    return pa


def _start_vector(values: Mapping[str, float], free, lb, ub, arg: str, *, strict: bool) -> np.ndarray:
    x = np.empty(len(free))
    for i, n in enumerate(free):
        if n not in values:
            raise ValueError(f"{arg} is missing free parameter {n!r}")
        v = values[n]
        if strict:
            v = _finite_scalar(v, f"{arg}[{n!r}]")
            if v < lb[i] or v > ub[i]:
                raise ValueError(f"{arg}[{n!r}] = {v!r} is outside the bounds [{lb[i]!r}, {ub[i]!r}]")
        else:
            v = float(v)
            if not math.isfinite(v):
                raise ValueError(f"{arg}[{n!r}] is not finite ({v!r})")
            v = min(max(v, lb[i]), ub[i])
        x[i] = v
    eps = _BOUND_SNAP * (ub - lb)
    return np.minimum(np.maximum(x, lb + eps), ub - eps)


def _validate_x0(x0, problem):
    if x0 is None:
        return None
    if not isinstance(x0, Mapping):
        raise ValueError(f"x0 must be a mapping name -> value, got {type(x0).__name__}")
    unknown = [k for k in x0 if k not in problem.model.param_names]
    if unknown:
        raise ValueError(f"x0 names unknown parameters {unknown}")
    return x0


def calibrate(problem, *, scope="per_slice", x0=None, n_starts=DEFAULT_N_STARTS, seed=DEFAULT_SEED,
              warm_start=None, se="auto", ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=None):
    """Fit ``problem`` (CH2–CH10). ``scope="joint"`` -> ``CalibrationResult`` over every quote;
    ``"per_slice"`` (default) -> ``SliceFits``, one fit per expiry (child seeds ``make_rng(seed)`` ->
    ``spawn(n_slices)``; a slice with fewer quotes than free parameters gets "insufficient_quotes").
    Starts: ``warm_start`` (a CalibrationResult, SliceFits or fit object with ``.result``; asof ≤
    quotes.asof), the model seed (only without warm start and x0), ``x0`` (a mapping of the free
    parameters; fixed names are ignored), then ``n_starts`` Latin-hypercube draws. ``se`` ∈ SE_KINDS.
    Emits one ``IdentifiabilityWarning`` per weakly identified result. Outside R1."""
    if not isinstance(problem, CalibrationProblem):
        raise ValueError(f"problem must be a CalibrationProblem, got {type(problem).__name__}")
    if scope not in SCOPES:
        raise ValueError(f"scope must be one of {SCOPES}, got {scope!r}")
    if se not in SE_KINDS:
        raise ValueError(f"se must be one of {SE_KINDS}, got {se!r}")
    n_starts = _check_int(n_starts, "n_starts", 0)
    tols = {nm: _check_tolerance(v, nm) for nm, v in (("ftol", ftol), ("xtol", xtol), ("gtol", gtol))}
    free = problem.free
    if max_nfev is None:
        max_nfev = 200 * (len(free) + 1)
    max_nfev = _check_int(max_nfev, "max_nfev", 1)
    x0 = _validate_x0(x0, problem)
    lb = np.array([problem.bounds[n][0] for n in free])
    ub = np.array([problem.bounds[n][1] for n in free])
    x0_vec = None if x0 is None else _start_vector(x0, free, lb, ub, "x0", strict=True)
    prior = _unwrap_warm(warm_start)
    prior_asof = None if prior is None else _check_warm(prior, problem, scope)
    opts = dict(tols, max_nfev=max_nfev, se=se)

    if scope == "joint":
        if problem.quotes.n <= len(free):
            raise ValueError(f"quotes: {problem.quotes.n} quotes cannot identify {len(free)} free parameters "
                             "(joint scope needs n > p)")
        warm_vec = None if prior is None else _start_vector(prior.params, free, lb, ub, "warm_start", strict=False)
        res = _fit(problem, problem.quotes, "joint", x0_vec, warm_vec, prior, prior_asof, n_starts, seed, opts)
        _emit(res)
        return res

    q = problem.quotes
    rng, parent_info = make_rng(seed)
    children = rng.spawn(q.n_slices)
    results = []
    for j in range(q.n_slices):
        qj = q.select([j])
        tau_j = float(q.taus[j])
        warm_vec, prior_j = None, None
        if isinstance(prior, SliceFits):
            jj = _snap_tau(prior.taus, tau_j)
            if jj >= 0 and all(math.isfinite(float(prior.results[jj].params[n])) for n in free):
                prior_j = prior.results[jj]
        elif prior is not None:
            prior_j = prior
        if prior_j is not None:
            warm_vec = _start_vector(prior_j.params, free, lb, ub, "warm_start", strict=False)
        if qj.n < len(free):
            res = _insufficient(problem, qj)
        else:
            res = _fit(problem, qj, "per_slice", x0_vec, warm_vec, prior_j, prior_asof, n_starts, children[j], opts,
                       seed_extra={"parent_seed": parent_info["seed"], "child_index": j})
        results.append(res)
        _emit(res)
    names = problem.model.param_names
    table = np.array([[r.params[n] for n in names] for r in results], float)
    status = np.array([r.status for r in results], dtype="<U24")
    label = problem.model.label
    warns = tuple(f"tau={float(r.slice_taus[0])!r}: {w}" for r in results for w in r.warnings)
    diag = {"seed": parent_info["seed"], "seed_drawn": parent_info["seed_drawn"],
            "child_seeds": "make_rng(seed).spawn(n_slices)", "n_slices": q.n_slices,
            "status_counts": {s: int((status == s).sum()) for s in RESULT_STATUS if (status == s).any()}}
    return SliceFits(results=tuple(results), taus=_ro_array(q.taus), status=_ro_array(status, "<U24"),
                     param_names=names, params_table=_ro_array(table), model_id=problem.model.model_id,
                     measures=_ro_map({"params_table": (label,), "results": (label, "traded")}),
                     warnings=warns, diagnostics=_ro_map(diag), model=problem.model)


def _emit(res: CalibrationResult):
    if res.status != "insufficient_quotes" and not res.identified and "weakly_identified" in res.warnings:
        tau_txt = f" at tau {float(res.slice_taus[0])!r}" if res.scope == "per_slice" else ""
        warnings.warn(IdentifiabilityWarning(
            f"{res.model_id} fit{tau_txt} is weakly identified: cond_n {res.cond_n:.3g}, unidentified "
            f"{res.unidentified}, relative SE > 1 for {res.rel_se_gt1}"), stacklevel=3)


def _measures(label: str) -> Mapping[str, tuple[str, ...]]:
    mixed = (label, "traded")
    m = {k: (label,) for k in ("params", "x", "model_iv", "se", "se_classical", "se_sandwich", "cov", "corr",
                               "jacobian", "cond_n", "singular_values", "weakest_direction")}
    m.update({"market_iv": ("traded",), "residuals": mixed, "iv_error": mixed, "cost": mixed, "rmse_iv": mixed,
              "rmse_vol_pts": mixed, "rmse_weighted": mixed})
    for v in m.values():
        for lab in v:
            validate_measure(lab)
    return _ro_map(m)


def _units(space: str) -> Mapping[str, str]:
    res_unit = "currency per share" if space == "price" else "decimal vol per sqrt(year)"
    return MappingProxyType({
        "params": "model units (see the model adapter)", "se": "parameter units",
        "tau": "years (ACT/365F)", "K": "currency per share", "S": "currency per share",
        "slice_F": "currency per share", "slice_DF": "discount factor (unitless)",
        "k": "log-moneyness ln(K/F)", "market_iv": "decimal vol per sqrt(year)",
        "model_iv": "decimal vol per sqrt(year)", "iv_error": "decimal vol per sqrt(year)",
        "residuals": res_unit + " x sqrt(weight)", "cost": "half the sum of squared residuals",
        "rmse_iv": "decimal vol per sqrt(year)", "rmse_vol_pts": "vol points (VOL_POINTS x decimal vol)",
        "rmse_weighted": "decimal vol per sqrt(year)",
        "x": "model units per free parameter (order of free)", "slice_taus": "years (ACT/365F)",
        "weight": "unitless, sums to 1 over the set", "jacobian": "d residual / d parameter (residual units "
        "per parameter unit)", "cond_n": "dimensionless (column-normalized s_max / s_min)",
        "singular_values": "residual units (column-normalized Jacobian)",
        "weakest_direction": "dimensionless (unit vector over free)", "se_classical": "parameter units",
        "se_sandwich": "parameter units", "cov": "parameter units squared", "corr": "dimensionless",
        "n_model_calls": "count", "n_residual_evals": "count", "n_penalized_evals": "count",
    })


def _slice_arrays(q: QuoteSet):
    first = np.array([np.flatnonzero(q.slice_id == j)[0] for j in range(q.n_slices)])
    return q.F[first], q.DF[first]


def _insufficient(problem: CalibrationProblem, q: QuoteSet) -> CalibrationResult:
    m = problem.model
    free = problem.free
    p = len(free)
    nanmap = MappingProxyType({n: float("nan") for n in free})
    params = MappingProxyType({n: float(problem.fixed.get(n, np.nan)) if n in problem.fixed else float("nan")
                               for n in m.param_names})
    sF, sDF = _slice_arrays(q)
    nan_n = np.full(q.n, np.nan)
    return CalibrationResult(
        model_id=m.model_id, param_names=m.param_names, free=free, fixed=problem.fixed, params=params,
        x=_ro_array(np.full(p, np.nan)), status="insufficient_quotes", success=False,
        message=f"{q.n} quotes for {p} free parameters", scope="per_slice", slice_taus=_ro_array(q.taus),
        slice_F=_ro_array(sF), slice_DF=_ro_array(sDF), S=q.S, cost=float("nan"), rmse_iv=float("nan"),
        rmse_vol_pts=float("nan"), rmse_weighted=float("nan"), tau=_ro_array(q.tau), K=_ro_array(q.K),
        k=_ro_array(np.log(q.K / q.F)), right=_ro_array(q.right, "<U4"), weight=_ro_array(q.weight),
        market_iv=_ro_array(q.iv), model_iv=_ro_array(nan_n), iv_error=_ro_array(nan_n),
        residuals=_ro_array(nan_n), space=problem.space, weights_kind=q.weights_kind, loss=problem.loss,
        jacobian=_ro_array(np.full((q.n, p), np.nan)), cond_n=float("nan"),
        singular_values=_ro_array(np.full(0, np.nan)), weakest_direction=EMPTY, se=nanmap, se_kind="none",
        se_classical=nanmap, se_sandwich=nanmap, cov=_ro_array(np.full((p, p), np.nan)),
        corr=_ro_array(np.full((p, p), np.nan)), at_bound=(), unidentified=(), high_corr_pairs=(), rel_se_gt1=(),
        identified=False, starts=(), n_model_calls=0, n_residual_evals=0, n_penalized_evals=0,
        penalized_at_solution=False, seed_info=EMPTY, asof=q.asof, underlying=q.underlying,
        snapshot_id=q.snapshot_id, measures=_measures(m.label), units=_units(problem.space),
        warnings=("insufficient_quotes",),
        diagnostics=_ro_map({"dropped_quote_counts": dict(q.diagnostics.get("dropped_quote_counts", {}))}),
        model=m)


def _fit(problem: CalibrationProblem, q: QuoteSet, scope, x0_vec, warm_vec, prior, prior_asof, n_starts, seed,
         opts, seed_extra=None) -> CalibrationResult:
    m = problem.model
    free = problem.free
    p = len(free)
    lb = np.array([problem.bounds[n][0] for n in free])
    ub = np.array([problem.bounds[n][1] for n in free])
    eng = _Engine(q, m, free, problem.fixed, problem.space)

    starts: list[tuple[str, np.ndarray]] = []
    if warm_vec is not None:
        starts.append(("warm", warm_vec))
    if warm_vec is None and x0_vec is None and m.seed is not None:
        sv = m.seed(q)
        if not isinstance(sv, Mapping):
            raise ValueError(f"model seed must return a mapping, got {type(sv).__name__}")
        starts.append(("seed", _start_vector(sv, free, lb, ub, "model seed", strict=False)))
    if x0_vec is not None:
        starts.append(("x0", x0_vec))
    log_mask = np.array([n in m.log_scale for n in free], bool)
    lhs, seed_info = latin_hypercube(n_starts, lb, ub, seed=seed, log_scale=log_mask)
    seed_info = dict(seed_info, **(seed_extra or {}))
    eps = _BOUND_SNAP * (ub - lb)
    for row in lhs:
        starts.append(("lhs", np.minimum(np.maximum(row, lb + eps), ub - eps)))
    if not starts:
        raise ValueError("n_starts: no start (n_starts=0 without x0, warm_start or a model seed)")

    records: list[StartRecord] = []
    sols = []
    opt_warn: dict[str, int] = {}
    for i, (kind, xs) in enumerate(starts):
        calls0 = eng.n_model_calls
        try:
            with warnings.catch_warnings(record=True) as rec:
                warnings.simplefilter("always")
                with np.errstate(all="ignore"):
                    sol = least_squares(eng.residual, xs, jac="2-point", bounds=(lb, ub), method="trf",
                                        x_scale="jac", loss="linear", f_scale=1.0, ftol=opts["ftol"],
                                        xtol=opts["xtol"], gtol=opts["gtol"], max_nfev=opts["max_nfev"],
                                        diff_step=None, verbose=0)
                    _, bad, _, _ = eng.evaluate(sol.x)
        except Exception as exc:
            exc.add_note(f"dlab.calibration: raised during start {i} ({kind}) of the {m.model_id!r} fit")
            raise
        for w in rec:
            msg = str(w.message)
            opt_warn[msg] = opt_warn.get(msg, 0) + 1
        cost = float(sol.cost) if np.isfinite(sol.cost) and not bad.all() else float("nan")
        records.append(StartRecord(index=i, kind=kind, x0=_ro_array(xs), x=_ro_array(sol.x), cost=cost,
                                   success=bool(sol.success), status=int(sol.status), message=str(sol.message),
                                   nfev=int(sol.nfev), n_model_calls=int(eng.n_model_calls - calls0)))
        sols.append(sol)

    costs = np.array([r.cost for r in records])
    finite = np.isfinite(costs)
    diag: dict[str, Any] = {"optimizer_warnings": opt_warn, "n_starts": len(records),
                            "dropped_quote_counts": dict(q.diagnostics.get("dropped_quote_counts", {}))}
    if prior is not None:
        diag["warm_start"] = {"asof": prior_asof, "snapshot_id": prior.snapshot_id, "model_id": prior.model_id}
    warns: list[str] = []
    label = m.label
    sF, sDF = _slice_arrays(q)
    k = np.log(q.K / q.F)

    if not finite.any():
        nanmap = MappingProxyType({n: float("nan") for n in free})
        params = MappingProxyType({n: float(problem.fixed[n]) if n in problem.fixed else float("nan")
                                   for n in m.param_names})
        warns.append("all_starts_failed")
        nan_n = np.full(q.n, np.nan)
        res_nan = eng.evaluate(sols[0].x)[0] if sols else nan_n
        return CalibrationResult(
            model_id=m.model_id, param_names=m.param_names, free=free, fixed=problem.fixed, params=params,
            x=_ro_array(np.full(p, np.nan)), status="all_starts_failed", success=False,
            message="no start produced a finite model value at its solution", scope=scope,
            slice_taus=_ro_array(q.taus), slice_F=_ro_array(sF), slice_DF=_ro_array(sDF), S=q.S,
            cost=float("nan"), rmse_iv=float("nan"), rmse_vol_pts=float("nan"), rmse_weighted=float("nan"),
            tau=_ro_array(q.tau), K=_ro_array(q.K), k=_ro_array(k), right=_ro_array(q.right, "<U4"),
            weight=_ro_array(q.weight), market_iv=_ro_array(q.iv), model_iv=_ro_array(nan_n),
            iv_error=_ro_array(nan_n), residuals=_ro_array(res_nan), space=problem.space,
            weights_kind=q.weights_kind, loss=problem.loss, jacobian=_ro_array(np.full((q.n, p), np.nan)),
            cond_n=float("nan"), singular_values=_ro_array(np.full(0, np.nan)), weakest_direction=EMPTY,
            se=nanmap, se_kind="none", se_classical=nanmap, se_sandwich=nanmap,
            cov=_ro_array(np.full((p, p), np.nan)), corr=_ro_array(np.full((p, p), np.nan)), at_bound=(),
            unidentified=(), high_corr_pairs=(), rel_se_gt1=(), identified=False, starts=tuple(records),
            n_model_calls=eng.n_model_calls, n_residual_evals=eng.n_residual_evals,
            n_penalized_evals=eng.n_penalized_evals, penalized_at_solution=True, seed_info=_ro_map(seed_info),
            asof=q.asof, underlying=q.underlying, snapshot_id=q.snapshot_id, measures=_measures(label),
            units=_units(problem.space), warnings=tuple(warns), diagnostics=_ro_map(diag), model=m)

    best = int(np.nanargmin(np.where(finite, costs, np.inf)))
    sol = sols[best]
    window = finite & (costs <= (1.0 + _DISPERSION_RTOL) * costs[best])
    xs_win = np.array([records[i].x for i in np.flatnonzero(window)])
    diag["multistart_dispersion"] = {n: float(xs_win[:, j].max() - xs_win[:, j].min()) for j, n in enumerate(free)}
    diag["best_start"] = best
    diag["nfev"] = int(sol.nfev)
    diag["njev"] = None if sol.njev is None else int(sol.njev)
    diag["optimizer_status"] = int(sol.status)
    diag["active_mask"] = [int(a) for a in sol.active_mask]

    # CH5 snap onto bounds
    x = np.array(sol.x, float)
    tol_b = _BOUND_SNAP * (ub - lb)
    am = np.asarray(sol.active_mask)
    near_lo = (x - lb <= tol_b) | (am < 0)
    near_hi = (ub - x <= tol_b) | (am > 0)
    x = np.where(near_lo, lb, np.where(near_hi, ub, x))
    at_bound_mask = near_lo | near_hi

    with warnings.catch_warnings(record=True) as rec:          # model warnings at the solution: recorded
        warnings.simplefilter("always")
        r, bad, model_iv, codes = eng.evaluate(x, want_iv=True)
        J = _jacobian_ch5(eng.residual, x, lb, ub)
    for w in rec:
        msg = str(w.message)
        opt_warn[msg] = opt_warn.get(msg, 0) + 1
    # Quotes penalized at the solution (HP-33) are not fitted observations: their residual is the constant
    # √w·PENALTY_IV, so they leave the SEs, cond_n and the residual dof (review R2-CAL-1).
    good = ~bad
    Jg, rg = J[good], r[good]
    cond, svals, weakest, zero = _ident_core(Jg, free)
    keep = ~at_bound_mask & ~zero
    n = int(good.sum())
    pk = int(keep.sum())
    cov_c = np.full((p, p), np.nan)
    cov_s = np.full((p, p), np.nan)
    rank_def = False
    Jk = Jg[:, keep]
    if keep.any() and n > 0 and np.isfinite(Jk).all():
        _, s, Vt = np.linalg.svd(Jk, full_matrices=False)
        cond_k = _ident_core(Jk, [nm for nm, kk in zip(free, keep) if kk])[0]
        if s.min() < _RANK_TOL * s.max() or not cond_k < _COND_SINGULAR:
            rank_def = True
        else:
            inv = (Vt.T / s**2) @ Vt
            if n > pk:
                ssr = float(rg @ rg)
                ck = ssr / (n - pk) * inv
                hc0 = inv @ (Jk.T @ (rg[:, None] ** 2 * Jk)) @ inv
                sk = hc0 * n / (n - pk)
                if not (np.all(np.diag(ck) > 0.0) and np.all(np.diag(sk) > 0.0)
                        and np.isfinite(ck).all() and np.isfinite(sk).all()):
                    rank_def = True               # numerically singular: a non-positive variance
                else:
                    ix = np.ix_(keep, keep)
                    cov_c[ix] = ck
                    cov_s[ix] = sk
    se_c = {nm: float(np.sqrt(cov_c[j, j])) for j, nm in enumerate(free)}
    se_s = {nm: float(np.sqrt(cov_s[j, j])) for j, nm in enumerate(free)}
    se = opts["se"]
    se_kind = se if se != "auto" else ("sandwich" if q.weights_kind == "vega" else "classical")
    cov = cov_s if se_kind == "sandwich" else cov_c
    se_sel = se_s if se_kind == "sandwich" else se_c
    corr = _corr(cov)
    high = _high_corr(corr, free)
    rel = tuple(nm for j, nm in enumerate(free)
                if math.isfinite(se_sel[nm]) and x[j] != 0.0 and se_sel[nm] / abs(x[j]) > 1.0)
    unidentified = tuple(nm for nm, z in zip(free, zero) if z)
    weak = (not (math.isfinite(cond) and cond <= COND_WARN)) or bool(rel) or bool(unidentified)
    if rank_def:
        warns.append("rank_deficient")
    if pk > 0 and n <= pk:
        warns.append("no_residual_dof")           # CH5: SEs need n > p (review R2-CAL-2)
    if weak:
        warns.append("weakly_identified")
    penalized = bool(bad.any())
    if penalized:
        warns.append("penalized_at_solution")

    params = eng.params(x)
    if m.check is not None:
        out = m.check(MappingProxyType(dict(params)))
        if out is not None:
            if not isinstance(out, Mapping):
                raise ValueError(f"model check must return a mapping, got {type(out).__name__}")
            warns.extend(str(w) for w in out.get("warnings", ()))
            qc = out.get("quad_converged")
            if qc is not None and not bool(np.all(np.asarray(qc))):
                warns.append("quadrature_not_converged_at_solution")
            diag["model"] = {kk: vv for kk, vv in out.items() if kk != "warnings"}
    if not np.isfinite(model_iv).all():
        diag["model_iv_codes"] = {c: int((codes == c).sum()) for c in np.unique(codes)}
    diag["rank_deficient"] = rank_def
    diag["singular_values_raw"] = (np.linalg.svd(Jg[:, ~zero], compute_uv=False).tolist()
                                   if (~zero).any() and n > 0 and np.isfinite(Jg).all() else [])
    diag["se_meta"] = {"classical_dof": int(n - pk), "keep": [nm for nm, kk in zip(free, keep) if kk],
                       "n_penalized_at_solution": int(bad.sum())}

    err = model_iv - q.iv
    w = np.asarray(q.weight, float)
    fin = np.isfinite(err)                        # rmse over the quotes with a finite model IV (R2-CAL-1)
    diag["rmse_n_quotes"] = int(fin.sum())
    if fin.any():
        rmse = float(np.sqrt(np.mean(err[fin] ** 2)))
        rmse_w = float(np.sqrt(np.sum(w[fin] * err[fin] ** 2) / np.sum(w[fin])))
    else:
        rmse = rmse_w = float("nan")
    status = "converged" if sol.success else "not_converged"
    if not sol.success:
        warns.append("not_converged")             # review R2-CAL-4: visible in every wrapper's warnings
    return CalibrationResult(
        model_id=m.model_id, param_names=m.param_names, free=free, fixed=problem.fixed,
        params=MappingProxyType(params), x=_ro_array(x), status=status, success=bool(sol.success),
        message=str(sol.message), scope=scope, slice_taus=_ro_array(q.taus), slice_F=_ro_array(sF),
        slice_DF=_ro_array(sDF), S=q.S, cost=float(0.5 * (r @ r)), rmse_iv=rmse, rmse_vol_pts=VOL_POINTS * rmse,
        rmse_weighted=rmse_w, tau=_ro_array(q.tau), K=_ro_array(q.K), k=_ro_array(k),
        right=_ro_array(q.right, "<U4"), weight=_ro_array(w), market_iv=_ro_array(q.iv),
        model_iv=_ro_array(model_iv), iv_error=_ro_array(err), residuals=_ro_array(r), space=problem.space,
        weights_kind=q.weights_kind, loss=problem.loss, jacobian=_ro_array(J), cond_n=cond,
        singular_values=_ro_array(svals), weakest_direction=MappingProxyType(weakest), se=MappingProxyType(se_sel),
        se_kind=se_kind, se_classical=MappingProxyType(se_c), se_sandwich=MappingProxyType(se_s),
        cov=_ro_array(cov), corr=_ro_array(corr), at_bound=tuple(nm for nm, a in zip(free, at_bound_mask) if a),
        unidentified=unidentified, high_corr_pairs=high, rel_se_gt1=rel, identified=not weak,
        starts=tuple(records), n_model_calls=eng.n_model_calls, n_residual_evals=eng.n_residual_evals,
        n_penalized_evals=eng.n_penalized_evals, penalized_at_solution=penalized, seed_info=_ro_map(seed_info),
        asof=q.asof, underlying=q.underlying, snapshot_id=q.snapshot_id, measures=_measures(label),
        units=_units(problem.space), warnings=tuple(warns), diagnostics=_ro_map(_plain(diag)), model=m)


def _plain(d):
    """Diagnostics with numpy scalars / arrays converted so ``to_record`` is lossless for them."""
    return json.loads(json.dumps(_to_json(d)))


# --------------------------------------------------------------------------------------------- #
# identifiability without fitting
# --------------------------------------------------------------------------------------------- #
def identifiability(problem, params, *, noise_sd=None, noise_space=None) -> IdentifiabilityReport:
    """CH6 diagnostics of ``problem`` at ``params`` (a mapping over the free parameters; fixed names
    ignored) over all its quotes as one joint design (a single slice: build the problem on
    ``quotes.select([i])``). With ``noise_sd`` also the sandwich SEs of the problem's estimator under
    iid noise of sd ``noise_sd`` in ``noise_space`` ∈ {"iv", "price"} (default: the problem's space;
    "iv" for "vega_scaled_price"): Cov = B Aᵀ W Σ W A B, B = (Aᵀ W A)⁻¹, A the unweighted Jacobian of the
    model quantity in the estimator space, W = diag(w). Never warns (``weakly_identified`` flags)."""
    if not isinstance(problem, CalibrationProblem):
        raise ValueError(f"problem must be a CalibrationProblem, got {type(problem).__name__}")
    if not isinstance(params, Mapping):
        raise ValueError(f"params must be a mapping name -> value, got {type(params).__name__}")
    unknown = [k for k in params if k not in problem.model.param_names]
    if unknown:
        raise ValueError(f"params names unknown parameters {unknown}")
    free = problem.free
    lb = np.array([problem.bounds[n][0] for n in free])
    ub = np.array([problem.bounds[n][1] for n in free])
    x = np.empty(len(free))
    for i, n in enumerate(free):
        if n not in params:
            raise ValueError(f"params is missing free parameter {n!r}")
        x[i] = _finite_scalar(params[n], f"params[{n!r}]")
        if x[i] < lb[i] or x[i] > ub[i]:
            raise ValueError(f"params[{n!r}] = {x[i]!r} is outside the bounds [{lb[i]!r}, {ub[i]!r}]")
    est_space = "price" if problem.space == "price" else "iv"
    if noise_sd is not None:
        noise_sd = _finite_scalar(noise_sd, "noise_sd")
        if noise_sd <= 0.0:
            raise ValueError(f"noise_sd must be > 0, got {noise_sd!r}")
        if noise_space is None:
            noise_space = est_space
        if noise_space not in ("iv", "price"):
            raise ValueError(f"noise_space must be 'iv' or 'price', got {noise_space!r}")
    elif noise_space is not None:
        raise ValueError("noise_space needs noise_sd")
    q = problem.quotes
    eng = _Engine(q, problem.model, free, problem.fixed, problem.space)
    with warnings.catch_warnings(record=True) as rec:          # model warnings: recorded, not re-raised
        warnings.simplefilter("always")
        J = _jacobian_ch5(eng.residual, x, lb, ub)
    model_warnings: dict[str, int] = {}
    for w in rec:
        model_warnings[str(w.message)] = model_warnings.get(str(w.message), 0) + 1
    cond, svals, weakest, zero = _ident_core(J, free)
    keep = ~zero
    p = len(free)
    unidentified = tuple(nm for nm, z in zip(free, zero) if z)
    se = {nm: float("nan") for nm in free}
    cov = np.full((p, p), np.nan)
    rel = ()
    Jk = J[:, keep]
    if keep.any() and np.isfinite(Jk).all() and cond < _COND_SINGULAR:      # else (Aᵀ W A)⁻¹ is round-off
        w = np.asarray(q.weight, float)
        A = Jk / np.sqrt(w)[:, None]
        try:
            B = np.linalg.inv(A.T @ (w[:, None] * A))
        except np.linalg.LinAlgError:
            B = None
        if B is not None:
            ix = np.ix_(keep, keep)
            if noise_sd is None:
                cov[ix] = B                       # scale-free: correlations only
            else:
                vega = np.asarray(q.vega, float)
                s2 = np.full(q.n, noise_sd**2)
                if noise_space == "iv" and est_space == "price":
                    s2 = s2 * vega**2
                elif noise_space == "price" and est_space == "iv":
                    s2 = s2 / vega**2
                ck = B @ (A.T @ ((w * w * s2)[:, None] * A)) @ B
                cov[ix] = ck
                for j, nm in enumerate(free):
                    v = float(cov[j, j])
                    se[nm] = math.sqrt(v) if v > 0.0 else float("nan")   # NaN for a singular design
                rel = tuple(nm for j, nm in enumerate(free)
                            if math.isfinite(se[nm]) and x[j] != 0.0 and se[nm] / abs(x[j]) > 1.0)
    corr = _corr(cov)
    weak = (not (math.isfinite(cond) and cond <= COND_WARN)) or bool(unidentified) or bool(rel)
    label = problem.model.label
    diag = {"noise_sd": noise_sd, "noise_space": noise_space, "estimator_space": est_space,
            "rel_se_gt1": rel, "n_quotes": q.n, "n_model_calls": eng.n_model_calls,
            "model_warnings": model_warnings, "n_penalized_evals": eng.n_penalized_evals,
            "covariance": "noise sandwich" if noise_sd is not None else "(A^T W A)^-1 (correlations only)"}
    return IdentifiabilityReport(free=free, cond_n=cond, singular_values=_ro_array(svals),
                                 weakest_direction=MappingProxyType(weakest), corr=_ro_array(corr),
                                 high_corr_pairs=_high_corr(corr, free), se=MappingProxyType(se),
                                 jacobian=_ro_array(J), unidentified=unidentified, weakly_identified=weak,
                                 measure=label, diagnostics=_ro_map(diag))
