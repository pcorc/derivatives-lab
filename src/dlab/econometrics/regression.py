"""Ordinary least squares with classical / HC0 / HC1 / HAC (Newey-West) / cluster covariances, regression
diagnostics (VIF, condition numbers, partial R², Wald test) and a vectorized trailing rolling OLS [M].

Purpose
    The one OLS of the P-measure side (contract EC1; plan §1.5 "econometrics owns OLS"): the robust
    inference of the Track A identification regressions (SPEC_GREEKS §3.7, catalog GV.C09, moved here from
    ``attribution/regression.py``), the levels regression of Engle-Granger, Mincer-Zarnowitz, the rough-vol
    scaling fit, and the trailing spot-vol β (``rolling_ols``). The identification diagnostics of SPEC_GREEKS
    §3.7 R4 (multicollinearity: VIF and the condition number; the share of variance a regressor explains:
    partial R²) and the Wald test of linear restrictions under the fit's own covariance (contract §2.1).

Diagnostics (gate G1)
    vif         VIF_j = 1/(1 − R²_j) for every non-constant column x_j, R²_j the centred R² of the auxiliary
                OLS of x_j on a constant and the other non-constant columns (the constant is always added,
                contract §2.1) = diag(C⁻¹)_j, C the correlation matrix of the non-constant columns, computed
                as the row sums of squares of R⁻¹ from a pivoted QR of the centred unit-norm columns (no
                explicit inverse of C). One non-constant column gives exactly 1. A constant non-zero column is
                the intercept (excluded); an identically zero column (ERRATA GV-12), a second constant
                column, or an exact linear dependency among the non-constant columns (VIF = ∞) raise
                ValueError naming the column(s).
    condition_number  {"belsley": s_max/s_min of X with unit-norm columns (Belsley-Kuh-Welsch scaling,
                invariant to column units), "raw": s_max/s_min of X = √(λmax/λmin) of X'X (statsmodels'
                ``condition_number``; the same SVD as ``OLSResult.diagnostics["condition"]``)}; ∞ when X has
                a zero column, fewer rows than columns or s_min = 0.
    partial_r2  partial R²_j = (SSR_r − SSR_f)/SSR_r, SSR_r the SSR of the restricted fit without column j.
                The increase is computed exactly as SSR_r − SSR_f = β_j²/[(X'X)⁻¹]_jj (Frisch-Waugh-Lovell; no
                difference of two nearly equal refits), so partial R²_j = t_j²/(t_j² + df_resid) with the
                classical t (the identity of contract §2.4). It depends on the design (``result.X``,
                ``result.y``: the rows actually fitted), not on the covariance type. One column without a
                constant gives the uncentred R². NaN where SSR_r = 0 (a perfect fit with β_j = 0).
    wald_test   W = (Rβ − r)'(R V R')⁻¹(Rβ − r) ~ χ²_q, q = rows of R (full row rank), V = ``result.cov``
                (the fit's own classical / HC / HAC / cluster covariance), p = P(χ²_q > W). Computed through
                the eigen-decomposition of R V R'; a non-positive-definite R V R' (possible with the uniform
                HAC kernel, EC4) gives NaN statistic and p with ``diagnostics["code"] =
                "restriction_cov_not_positive_definite"`` and the eigenvalue, never a plausible number. A
                numerically singular R V R' counts as not positive definite (R1-ECON-01): its numerical rank
                ``diagnostics["rvr_rank"]`` counts the eigenvalues of D^-1/2 R V R' D^-1/2, D = diag(|R||V||R|'),
                the rounding scale of each entry, above 100·max(q, k)·eps, capped at G − 1 for a cluster
                covariance (the G score sums add up to X'e = 0, so a joint test of q ≥ G restrictions is
                singular; statsmodels warns and uses a pseudo-inverse there). Limitation: rounding noise
                in V amplified by an ill-conditioned design (of order eps·κ², κ the scaled condition number) can
                exceed this threshold, so a near-collinear design should be checked with ``condition_number``. The
                F form F = W/q with p from F(q, df) is in ``diagnostics`` (df = df_resid = n − k, or G − 1
                for a cluster covariance, the Cameron-Miller / statsmodels convention; exact for the
                classical covariance under normal errors, an approximation for the robust ones). Returns a
                ``StatTestResult`` named "wald" (lags None, regression None, the fit's label).

Equations (y (n,), X (n, k), k columns including any constant)
    β = argmin ‖y − Xβ‖ (pivoted QR on unit-norm columns; never an explicit inverse of X'X for β, EC2);
    e = y − Xβ; SSR = e'e; s² = SSR/(n − k); df_resid = n − k.
    classical  V = s² (X'X)⁻¹                                         p-values from t(n − k)
    HC0        V = (X'X)⁻¹ [Σ_t x_t x_t' e_t²] (X'X)⁻¹                     N(0, 1)
    HC1        V = n/(n − k) · V_HC0                                      N(0, 1)
    HAC        V = (X'X)⁻¹ · n·Ω̂ · (X'X)⁻¹, Ω̂ = ``covariance.long_run_cov``(x_t e_t, L, kernel,
               demean=False), i.e. S = G0 + Σ_{l=1}^{L} w_l (G_l + G_l'), G_l = Σ_{t>l} (x_t e_t)(x_{t−l}
               e_{t−l})'; × n/(n − k) iff ``small_sample``                N(0, 1)
    cluster    V = c·(X'X)⁻¹ [Σ_g X_g'e_g e_g'X_g] (X'X)⁻¹, c = G/(G − 1)·(n − 1)/(n − k) (CR1, the default) or
               1 (CR0, ``small_sample=False``)                              N(0, 1)
    (``use_t`` overrides the reference distribution: True → t(n − k), or t(G − 1) for "cluster" (the
    Cameron-Miller / statsmodels df, also the F-form df of ``wald_test``; R1-ECON-02), False → N(0, 1); the df
    is recorded in ``diagnostics["pvalue_df"]``, None for the normal reference.)
    R² = 1 − SSR/TSS, TSS centred (Σ(y − ȳ)²) when X has a constant column, uncentred (y'y) otherwise
    (statsmodels' rule); adjusted R² = 1 − (n − k_c)/(n − k)·(1 − R²), k_c = 1 with a constant column, else 0.

    HAC lag (EC3): ``lags=None`` → Newey-West (1994) ⌊4(n/100)^{2/9}⌋ (``covariance.nw_lags``);
    ``overlap=h`` (h-step overlapping observations, SPEC_GREEKS §3.7) → L = max(L, h − 1). Bartlett kernel by
    default; the uniform kernel can make V non-PSD: a negative diagonal entry gives NaN SE, t and p for that
    coefficient (named in ``diagnostics["negative_variance"]``; never floored, EC4).

    Small-sample flag (EC3): ``small_sample=None`` means True for "cluster" (CR1) and False otherwise (the
    statsmodels defaults: HAC ``use_correction=False``, cluster ``use_correction=True``). An explicit True
    multiplies HAC by n/(n − k); an explicit False gives CR0 for "cluster". classical / HC0 / HC1 carry their
    own fixed factors, so an explicit True there raises (it would be ignored); False is accepted.

    rolling_ols (window W_t = the pairs (t − window, t], i.e. indices t − window + 1 … t; valid pairs only):
    β_t = Σ(x − x̄)(y − ȳ)/Σ(x − x̄)², α_t = ȳ − β_t x̄ from centred per-window moments over
    ``numpy.lib.stride_tricks.sliding_window_view`` (no raw cumulative sums: they cancel); without intercept
    β_t = Σxy/Σx², α_t = 0. se(β_t) = √(s²/Σ(x − x̄)²) (√(s²/Σx²) without intercept), s² = SSR/(m − p), m the
    valid pairs, p = 2 (1 without intercept). NaN before the first full window, when fewer than ``min_obs``
    valid pairs remain (NaN pairs are dropped per window and counted), or when x is constant over the window's
    valid pairs (all zero without intercept). Each window is summed position by position in a fixed order, so
    an output depends only on its own window (point-in-time: future perturbation and append leave earlier
    outputs bit-identical).

Rank deficiency (EC2; ERRATA GV-12)
    The rank is decided by a pivoted QR (``scipy.linalg.qr(..., pivoting=True)``) of X with unit-norm columns
    (so a legitimate column on a tiny scale is not mistaken for a degenerate one), with tolerance
    max(n, k)·eps·|R₀₀|. A rank-deficient X raises ValueError naming the degenerate column(s), the trailing
    pivots beyond the numerical rank: an identically zero column (a constant-σ BS world's ν·Δσ regressor,
    GV-12), or one of a duplicated pair.

Units
    Regression outputs carry the units of y and X (named by ``names``): params in units of y per unit of
    x_j, bse likewise, cov in products of the params units, resid / fitted / y in units of y, SSR in units of
    y², t-values and R² dimensionless, p-values probabilities. ``rolling_ols``: alpha in units of y, beta and
    se_beta in units of y per unit of x, n_obs a count of pairs. No display scaling here.

Measure (contract §0.5)
    ``OLSResult`` / ``RollingOLS`` carry the ``measure=`` keyword (default "P"), or the label of a
    ``dlab.data`` series passed as y / X / x (all series must agree; a "traded" series or ``measure="traded"``
    gives "P": inference on observed data is P, EC8). An explicit ``measure`` other than "P" must equal a
    series label.

Input policy (contract §0.2 D-inf, EC2)
    y 1-D (n,); X (n,) or (n, k) with k ≥ 1; both real-numeric (bools, strings, None refused). ±inf raises
    naming the argument in every mode. NaN rows raise naming the argument unless ``missing="drop"`` (the
    count and the original row indices go to ``diagnostics["n_dropped"]`` / ``["dropped_rows"]``). n > k
    after dropping. ``groups`` (cluster only): one label per row, no NaN, G ≥ 2. ``lags`` / ``overlap`` /
    a non-default ``kernel`` with a non-HAC ``cov`` and ``groups`` with a non-cluster ``cov`` raise (they
    would be ignored). ``names``: one non-empty, unique string per column of X ("const" is prepended with
    ``add_constant``). ``rolling_ols``: y, x 1-D of equal length, NaN pairs allowed (dropped per window),
    ±inf raises; ``window`` an integer in [p + 1, n]; ``min_obs`` an integer in [p + 1, window] (default
    ``window``). ``vif`` / ``condition_number``: X (n,) or (n, k), finite (NaN raises: drop missing rows
    first), bools refused; ``names`` as for ``ols`` (no "const" prepended). ``partial_r2`` / ``wald_test``:
    ``result`` must be an ``OLSResult`` (ValueError naming ``result``). ``wald_test``: R (q, k) or one
    restriction as (k,), finite real, no zero row, full row rank, 1 ≤ q ≤ k; r (q,) finite real (a scalar
    when q = 1), default 0; each refusal names R or r.

Multi-response OLS (Phase 8 append, builder B5; contract §0.3 SA2, §6.1) [X]
    ols_multi(Y, X, *, add_constant=True, missing="raise", measure="P") -> MultiOLS: the coefficients
    B = argmin ‖Y − XB‖_F (k, m), residuals E = Y − XB (n, m) and per-column R² (m,) of m responses on ONE design,
    by the same pivoted QR on unit-norm columns and the same rank rule as ``ols`` (``_qr_solve_multi``, a
    multi-column twin of ``_qr_solve``, which is unchanged), so each column equals ``ols(Y[:, j], X)`` to
    rounding. R² centred with a constant column, uncentred otherwise (NaN where TSS = 0). Point estimates only
    (no covariance, SE or tests: use ``ols`` per column for inference). ``missing="drop"`` drops every row with a
    NaN in Y or X (recorded); ±inf raises naming the argument; bools refused. Used by
    ``statarb.factors.factor_residuals`` (a per-name ``ols`` loop costs about 0.75 ms per name and call).

Sources: Phase 6 interface contract §0.3 EC1–EC4, EC8, GS7, §0.5, §2.1, §2.4, §3.1 (``StatTestResult``);
    Phase 8 interface contract §0.3 SA2, §6.1, §6.2 SA-G17 (``ols_multi``);
    SPEC_GREEKS §3.7 (Newey-West with the overlapping-observation correction, clustering by date; R4
    multicollinearity diagnostics), §9.1; SPEC_DERIVATIVES_LAB §3.10; catalog GV.C09 (VIF, condition number,
    partial R²); IMPLEMENTATION_PLAN §1.5, §2.2; ERRATA GV-12 (rank deficiency of the BS-world design); Newey
    and West (1987, 1994); White (1980); MacKinnon and White (1985) HC1; Cameron, Gelbach and Miller (2011)
    CR1; Belsley, Kuh and Welsch (1980) scaled condition number. Tag [M].

Limitations
    Dense linear algebra (no sparse / weighted / GLS variants; no fixed-effects absorption). Cluster
    covariance is one-way (no two-way clustering). The HAC kernel is fixed-bandwidth (Bartlett / uniform; no
    prewhitening). ``rolling_ols`` is univariate (one regressor plus an optional intercept) and reports the
    classical slope SE only. ``vif`` takes a design matrix, not a fit (it ignores y and any dropped rows);
    there are no variance-decomposition proportions (Belsley) beyond the condition number. ``wald_test``
    covers linear restrictions only (no nonlinear / delta-method Wald, no LR or LM tests); with a robust
    covariance its χ² reference is asymptotic. Results are outside R1 (result objects with read-only arrays
    and Python-float scalars); ``vif`` / ``partial_r2`` return plain arrays, ``condition_number`` a read-only
    mapping of Python floats.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import linalg, special

from ..core.result import validate_measure
from ._result import StatTestResult
from .covariance import (
    KERNELS, _bool_arg, _freeze, _int_arg, _lrv, _numeric, _refuse_inf, _resolve_measure, _ro_array, _short,
    _unwrap_series, nw_lags,
)

__all__ = ["COV_TYPES", "MISSING_POLICIES", "OLSResult", "ols", "RollingOLS", "rolling_ols", "vif",
           "condition_number", "partial_r2", "wald_test", "MultiOLS", "ols_multi"]

#: covariance types of ``ols``
COV_TYPES: tuple[str, ...] = ("classical", "HC0", "HC1", "HAC", "cluster")
#: NaN-row policies of ``ols``
MISSING_POLICIES: tuple[str, ...] = ("raise", "drop")
#: wald_test: eigenvalues of R V R' scaled by its rounding scale diag(|R||V||R|') at or below
#: _WALD_RANK_RTOL * max(q, k) * eps count as zero (numerical rank; R1-ECON-01)
_WALD_RANK_RTOL = 100.0

_OLS_UNITS: Mapping[str, str] = MappingProxyType({
    "params": "units of y per unit of the column x_j (columns named by `names`)",
    "bse": "units of the matching params",
    "cov": "products of the params units (entry (i, j): units of b_i times units of b_j)",
    "tvalues": "dimensionless",
    "pvalues": "probability",
    "resid": "units of y",
    "fitted": "units of y",
    "y": "units of y",
    "X": "units of each column x_j",
    "r2": "dimensionless",
    "r2_adj": "dimensionless",
    "ssr": "units of y squared",
    "nobs": "observations",
    "k": "columns",
    "df_resid": "observations",
    "lags": "observations",
    "n_groups": "clusters",
})

_ROLL_UNITS: Mapping[str, str] = MappingProxyType({
    "alpha": "units of y",
    "beta": "units of y per unit of x",
    "se_beta": "units of y per unit of x",
    "n_obs": "valid (y, x) pairs in the window",
    "window": "observations (pairs)",
    "min_obs": "pairs",
})

_ROLL_NOTE = ("beta[t] uses the pairs (t - window, t] and is the coefficient to hold from close t; a bar-t "
              "signal uses beta[t - 1] (same-bar leakage otherwise)")


# --------------------------------------------------------------------------------------------- #
# result types
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class OLSResult:
    """One OLS fit (module docstring for the equations, units and labels).

    params, bse, tvalues, pvalues (k,); cov (k, k); pvalue_dist "t" | "normal"; resid, fitted (n,); r2,
    r2_adj, ssr (Python floats); nobs, k, df_resid (ints); cov_type; lags (HAC only); kernel (HAC only);
    small_sample (whether the EC3 factor was applied); n_groups (cluster only); names (k,); measure; units;
    diagnostics (rank, condition (raw √(λmax/λmin) of X'X), n_dropped, dropped_rows, overlap, lag_rule,
    has_constant, r2_kind, r2_undefined, negative_variance, small_sample_factor, s2, missing); y, X: the
    response and design actually fitted (after ``missing="drop"`` and ``add_constant``; ``partial_r2`` and
    ``wald_test`` of gate G1 reuse them). Arrays are read-only copies; eq=False; outside R1.
    """

    params: np.ndarray
    bse: np.ndarray
    cov: np.ndarray
    tvalues: np.ndarray
    pvalues: np.ndarray
    pvalue_dist: str
    resid: np.ndarray
    fitted: np.ndarray
    r2: float
    r2_adj: float
    ssr: float
    nobs: int
    k: int
    df_resid: int
    cov_type: str
    lags: int | None
    kernel: str | None
    small_sample: bool
    n_groups: int | None
    names: tuple[str, ...]
    measure: str = "P"
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    y: np.ndarray = field(repr=False)
    X: np.ndarray = field(repr=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("params", "bse", "cov", "tvalues", "pvalues", "resid", "fitted", "y", "X"):
            put(self, f, _ro_array(getattr(self, f)))
        for f in ("r2", "r2_adj", "ssr"):
            put(self, f, float(getattr(self, f)))
        for f in ("nobs", "k", "df_resid"):
            put(self, f, _int_arg(getattr(self, f), f"OLSResult.{f}", lo=0))
        if self.lags is not None:
            put(self, "lags", _int_arg(self.lags, "OLSResult.lags", lo=0))
        if self.n_groups is not None:
            put(self, "n_groups", _int_arg(self.n_groups, "OLSResult.n_groups", lo=2))
        if self.cov_type not in COV_TYPES:
            raise ValueError(f"OLSResult.cov_type must be one of {COV_TYPES}, got {_short(self.cov_type)}")
        if self.pvalue_dist not in ("t", "normal"):
            raise ValueError(f"OLSResult.pvalue_dist must be 't' or 'normal', got {_short(self.pvalue_dist)}")
        put(self, "small_sample", bool(self.small_sample))
        put(self, "names", tuple(str(s) for s in self.names))
        k = self.k
        if (self.params.shape != (k,) or self.bse.shape != (k,) or self.cov.shape != (k, k)
                or len(self.names) != k):
            raise ValueError("OLSResult: params / bse / names must have k entries and cov must be (k, k)")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(a): str(b) for a, b in self.units.items()}))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


@dataclass(frozen=True, kw_only=True, eq=False)
class RollingOLS:
    """Trailing-window OLS of y on x (module docstring).

    alpha, beta, se_beta, n_obs: (n,) read-only arrays, NaN before the first full window (n_obs holds the
    valid-pair count of every full window); window, min_obs (ints); fit_intercept; point_in_time (True:
    beta[t] uses the pairs (t − window, t]); measure; units; diagnostics (n_nan_pairs, var_x_zero,
    n_insufficient, first_valid_index, window_rule, signal_note). eq=False; outside R1.
    """

    alpha: np.ndarray
    beta: np.ndarray
    se_beta: np.ndarray
    n_obs: np.ndarray
    window: int
    min_obs: int
    fit_intercept: bool
    point_in_time: bool = True
    measure: str = "P"
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("alpha", "beta", "se_beta", "n_obs"):
            put(self, f, _ro_array(getattr(self, f)))
        if not (self.alpha.shape == self.beta.shape == self.se_beta.shape == self.n_obs.shape):
            raise ValueError("RollingOLS: alpha, beta, se_beta and n_obs must have one shape")
        put(self, "window", _int_arg(self.window, "RollingOLS.window", lo=1))
        put(self, "min_obs", _int_arg(self.min_obs, "RollingOLS.min_obs", lo=1))
        put(self, "fit_intercept", bool(self.fit_intercept))
        put(self, "point_in_time", bool(self.point_in_time))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(a): str(b) for a, b in self.units.items()}))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


# --------------------------------------------------------------------------------------------- #
# ols
# --------------------------------------------------------------------------------------------- #
def _names(names: Any, kx: int, add_constant: bool) -> tuple[str, ...]:
    if names is None:
        out = tuple(f"x{j}" for j in range(kx))
    else:
        if isinstance(names, (str, bytes)) or not hasattr(names, "__len__"):
            raise ValueError(f"names must be a sequence of {kx} column names, got {_short(names)}")
        out = tuple(names)
        if len(out) != kx:
            raise ValueError(f"names must hold one name per column of X ({kx}), got {len(out)}")
        if any(not isinstance(s, str) or not s for s in out):
            raise ValueError(f"names must be non-empty strings, got {_short(out)}")
    if add_constant:
        out = ("const",) + out
    if len(set(out)) != len(out):
        raise ValueError(f"names must be unique (add_constant prepends 'const'), got {out}")
    return out


def _groups(groups: Any, n: int) -> np.ndarray:
    g = np.asarray(groups)
    if g.ndim != 1 or g.shape[0] != n:
        raise ValueError(f"groups must hold one label per row of X ({n}), got shape {g.shape}")
    if g.dtype.kind == "f" and not np.isfinite(g).all():
        raise ValueError("groups must not hold NaN / inf labels")
    if g.dtype == object and any(v is None for v in g):
        raise ValueError("groups must not hold None labels")
    return g


def _has_constant(X: np.ndarray) -> bool:
    """True when some column is constant and non-zero (an intercept)."""
    return bool(np.any(np.all(X == X[0], axis=0) & (X[0] != 0.0)))


def _qr_solve(X: np.ndarray, y: np.ndarray, names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    """(β, (X'X)⁻¹) from a pivoted QR of the unit-norm columns; raises on rank deficiency (EC2, GV-12)."""
    n, k = X.shape
    norms = np.sqrt(np.einsum("ij,ij->j", X, X))
    scale = np.where(norms > 0.0, norms, 1.0)
    Q, R, piv = linalg.qr(X / scale, mode="economic", pivoting=True, check_finite=False)
    d = np.abs(np.diag(R))
    tol = max(n, k) * np.finfo(np.float64).eps * (d[0] if d.size else 0.0)
    rank = int(np.count_nonzero(d > tol))
    if rank < k or not np.all(norms > 0.0):
        bad = sorted(set(int(j) for j in piv[rank:]) | set(int(j) for j in np.flatnonzero(norms == 0.0)))
        raise ValueError(
            f"X is rank-deficient (numerical rank {rank} of {k} columns); degenerate column(s): "
            f"{[names[j] for j in bad]} (identically zero or a linear combination of the other columns). "
            "Drop the column (ERRATA GV-12: in a constant-sigma Black-Scholes world the nu*dsigma regressor "
            "is identically zero) or give the design a non-degenerate regressor.")
    eye = np.eye(k)
    Rinv = linalg.solve_triangular(R, eye, lower=False, check_finite=False)
    b_piv = Rinv @ (Q.T @ y)
    beta_s = np.empty(k)
    beta_s[piv] = b_piv
    A = Rinv @ Rinv.T
    inv_s = np.empty((k, k))
    inv_s[np.ix_(piv, piv)] = A
    beta = beta_s / scale
    XtXi = inv_s / np.outer(scale, scale)
    return beta, 0.5 * (XtXi + XtXi.T)


def ols(y: Any, X: Any, *, add_constant: bool = False, cov: str = "classical", lags: Any = None,
        kernel: str = "bartlett", overlap: Any = None, groups: Any = None, small_sample: Any = None,
        use_t: Any = None, missing: str = "raise", names: Any = None, measure: str = "P") -> OLSResult:
    """OLS of ``y`` on ``X`` with the covariance ``cov`` ∈ {"classical", "HC0", "HC1", "HAC", "cluster"}
    (module docstring for the equations, the rank rule, labels and the input policy).

    HAC: ``lags`` L (None → Newey-West 1994), ``kernel`` "bartlett" | "uniform", ``overlap=h`` → L =
    max(L, h − 1). Cluster: ``groups`` (one label per row, G ≥ 2). ``small_sample``: None → True for
    "cluster" (CR1), False otherwise. ``use_t``: None → t(n − k) for "classical", N(0, 1) otherwise; True →
    t(n − k), or t(G − 1) for "cluster" (``diagnostics["pvalue_df"]``).
    ``missing``: "raise" (default) or "drop" (recorded). ``names``: one per column of X ("const" prepended
    with ``add_constant``). Returns an ``OLSResult``.
    """
    # ---- options -----------------------------------------------------------------------------
    if cov not in COV_TYPES:
        raise ValueError(f"cov must be one of {COV_TYPES}, got {_short(cov)}")
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}, got {_short(kernel)}")
    if missing not in MISSING_POLICIES:
        raise ValueError(f"missing must be one of {MISSING_POLICIES}, got {_short(missing)}")
    add_constant = _bool_arg(add_constant, "add_constant")
    if use_t is not None:
        use_t = _bool_arg(use_t, "use_t")
    if small_sample is not None:
        small_sample = _bool_arg(small_sample, "small_sample")
    if cov != "HAC":
        for arg, val in (("lags", lags), ("overlap", overlap)):
            if val is not None:
                raise ValueError(f"{arg} applies to cov='HAC' only (got cov={cov!r}); it would be ignored")
        if kernel != "bartlett":
            raise ValueError(f"kernel applies to cov='HAC' only (got cov={cov!r}); it would be ignored")
    if cov != "cluster" and groups is not None:
        raise ValueError(f"groups applies to cov='cluster' only (got cov={cov!r}); it would be ignored")
    if cov == "cluster" and groups is None:
        raise ValueError("cov='cluster' needs groups (one cluster label per row)")
    if cov in ("classical", "HC0", "HC1") and small_sample is True:
        raise ValueError(f"small_sample=True applies to cov='HAC' / 'cluster' only; cov={cov!r} has its own "
                         "fixed finite-sample factor (use cov='HC1' for n/(n - k) on HC0)")
    L_given = None if lags is None else _int_arg(lags, "lags", lo=0)
    h = None if overlap is None else _int_arg(overlap, "overlap", lo=1)

    # ---- data --------------------------------------------------------------------------------
    y_raw, y_lab = _unwrap_series(y)
    X_raw, X_lab = _unwrap_series(X)
    label = _resolve_measure(measure, [("y", y_lab), ("X", X_lab)])
    yv = _numeric(y_raw, "y")
    if yv.ndim != 1:
        raise ValueError(f"y must be 1-D (n,), got shape {yv.shape}")
    Xv = _numeric(X_raw, "X")
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    if Xv.ndim != 2 or Xv.shape[1] == 0:
        raise ValueError(f"X must be (n,) or (n, k) with k >= 1, got shape {np.shape(X_raw)}")
    if Xv.shape[0] != yv.shape[0]:
        raise ValueError(f"X must have one row per observation of y ({yv.shape[0]}), got {Xv.shape[0]} rows")
    _refuse_inf(yv, "y")
    _refuse_inf(Xv, "X")
    col_names = _names(names, Xv.shape[1], add_constant)
    g = _groups(groups, yv.shape[0]) if cov == "cluster" else None

    y_nan = np.isnan(yv)
    X_nan = np.isnan(Xv).any(axis=1)
    bad = y_nan | X_nan
    dropped = np.flatnonzero(bad)
    if dropped.size:
        if missing == "raise":
            which = " and ".join(a for a, m in (("y", y_nan), ("X", X_nan)) if m.any())
            raise ValueError(f"{which} hold NaN in {dropped.size} row(s) (first at row {int(dropped[0])}); "
                             "pass missing='drop' to drop them (recorded)")
        keep = ~bad
        yv, Xv = yv[keep], Xv[keep]
        if g is not None:
            g = g[keep]
    if add_constant:
        Xv = np.column_stack([np.ones(Xv.shape[0]), Xv])
    n, k = Xv.shape
    if n <= k:
        raise ValueError(f"X has {k} columns but only {n} usable rows: OLS needs more rows than columns")

    # ---- fit ---------------------------------------------------------------------------------
    beta, XtXi = _qr_solve(Xv, yv, col_names)
    fitted = Xv @ beta
    resid = yv - fitted
    ssr = float(resid @ resid)
    df = n - k
    s2 = ssr / df

    L = None
    lag_rule = None
    factor = 1.0
    n_groups = None
    ss = (cov == "cluster") if small_sample is None else small_sample
    if cov == "classical":
        V = s2 * XtXi
        ss = False
    elif cov in ("HC0", "HC1"):
        Xu = Xv * resid[:, None]
        V = XtXi @ (Xu.T @ Xu) @ XtXi
        if cov == "HC1":
            V = V * (n / df)
        ss = False
    elif cov == "HAC":
        if L_given is None:
            L, lag_rule = nw_lags(n, "nw1994"), "nw1994"
        else:
            L, lag_rule = L_given, "given"
        if h is not None:
            L = max(L, h - 1)
        if L > n - 1:
            arg = "overlap" if (h is not None and h - 1 == L and (L_given is None or L_given < L)) else "lags"
            raise ValueError(f"{arg}: the HAC lag {L} must be <= n - 1 = {n - 1}")
        Xu = Xv * resid[:, None]
        V = XtXi @ (n * _lrv(Xu, L, kernel, demean=False)) @ XtXi
        if ss:
            factor = n / df
    else:
        labels, inv = np.unique(g, return_inverse=True)
        n_groups = int(labels.size)
        if n_groups < 2:
            raise ValueError(f"groups must hold at least 2 clusters, got {n_groups}")
        Xu = Xv * resid[:, None]
        sums = np.zeros((n_groups, k))
        np.add.at(sums, np.asarray(inv).reshape(-1), Xu)
        V = XtXi @ (sums.T @ sums) @ XtXi
        if ss:
            factor = n_groups / (n_groups - 1.0) * (n - 1.0) / df
    V = 0.5 * (V + V.T) * factor

    var = np.diag(V).copy()
    ok = var >= 0.0
    bse = np.full(k, np.nan)
    bse[ok] = np.sqrt(var[ok])
    t_dist = (cov == "classical") if use_t is None else use_t
    # t reference df: n - k, or G - 1 for a cluster covariance (Cameron-Miller; statsmodels'
    # df_resid_inference; the F-form df of wald_test) (R1-ECON-02)
    pdf = (n_groups - 1 if cov == "cluster" else df) if t_dist else None
    tv = np.full(k, np.nan)
    pv = np.full(k, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        tv[ok] = beta[ok] / bse[ok]
    fin = ok & ~np.isnan(tv)
    neg_abs = -np.abs(tv[fin])
    # two-sided p = 2 P(T <= -|t|): t(df) by stdtr, N(0, 1) by ndtr (ufuncs; = 2 sf(|t|))
    pv[fin] = 2.0 * (special.stdtr(pdf, neg_abs) if t_dist else special.ndtr(neg_abs))

    const = _has_constant(Xv)
    tss = float(np.sum((yv - yv.mean()) ** 2)) if const else float(yv @ yv)
    if tss > 0.0:
        r2 = 1.0 - ssr / tss
        r2_adj = 1.0 - (n - (1 if const else 0)) / df * (1.0 - r2)
    else:
        r2 = r2_adj = float("nan")
    sv = np.linalg.svd(Xv, compute_uv=False)

    diagnostics = {
        "rank": k,
        "condition": float(sv[0] / sv[-1]),
        "n_dropped": int(dropped.size),
        "dropped_rows": dropped.astype(np.int64),
        "overlap": h,
        "lag_rule": lag_rule,
        "has_constant": const,
        "r2_kind": "centred" if const else "uncentred",
        "r2_undefined": not (tss > 0.0),
        "negative_variance": tuple(col_names[j] for j in np.flatnonzero(~ok)),
        "small_sample_factor": float(factor),
        "pvalue_df": pdf,
        "s2": float(s2),
        "missing": missing,
    }
    return OLSResult(
        params=beta, bse=bse, cov=V, tvalues=tv, pvalues=pv, pvalue_dist="t" if t_dist else "normal",
        resid=resid, fitted=fitted, r2=r2, r2_adj=r2_adj, ssr=ssr, nobs=n, k=k, df_resid=df,
        cov_type=cov, lags=L, kernel=kernel if cov == "HAC" else None, small_sample=ss,
        n_groups=n_groups, names=col_names, measure=label, units=_OLS_UNITS, diagnostics=diagnostics,
        y=yv, X=Xv)


# --------------------------------------------------------------------------------------------- #
# rolling_ols
# --------------------------------------------------------------------------------------------- #
def rolling_ols(y: Any, x: Any, *, window: Any, min_obs: Any = None, fit_intercept: bool = True,
                measure: str = "P") -> RollingOLS:
    """Trailing-window OLS of ``y`` on one regressor ``x`` over the pairs (t − window, t] (module docstring).

    ``window``: integer in [p + 1, n] (p = 2 with intercept, 1 without); ``min_obs``: valid pairs required in
    a window (default ``window``; in [p + 1, window]); ``fit_intercept``: True (default) or False (α = 0).
    NaN pairs are dropped per window and counted; ±inf raises. ``beta[t]`` is the coefficient to hold from
    close t (point-in-time); a bar-t signal uses ``beta[t − 1]``. Returns a ``RollingOLS``.
    """
    fit_intercept = _bool_arg(fit_intercept, "fit_intercept")
    p = 2 if fit_intercept else 1
    y_raw, y_lab = _unwrap_series(y)
    x_raw, x_lab = _unwrap_series(x)
    label = _resolve_measure(measure, [("y", y_lab), ("x", x_lab)])
    yv = _numeric(y_raw, "y")
    xv = _numeric(x_raw, "x")
    if yv.ndim != 1:
        raise ValueError(f"y must be 1-D (n,), got shape {yv.shape}")
    if xv.ndim != 1:
        raise ValueError(f"x must be 1-D (n,) (one regressor), got shape {xv.shape}")
    if xv.shape != yv.shape:
        raise ValueError(f"x must have the length of y ({yv.size}), got {xv.size}")
    _refuse_inf(yv, "y")
    _refuse_inf(xv, "x")
    n = yv.size
    w = _int_arg(window, "window", lo=p + 1)
    if w > n:
        raise ValueError(f"window must be <= len(y) = {n}, got {w}")
    m_req = w if min_obs is None else _int_arg(min_obs, "min_obs", lo=p + 1)
    if m_req > w:
        raise ValueError(f"min_obs must be <= window ({w}), got {m_req}")

    valid_pair = np.isfinite(yv) & np.isfinite(xv)
    xf = np.where(valid_pair, xv, 0.0)
    yf = np.where(valid_pair, yv, 0.0)
    mf = valid_pair.astype(np.float64)
    Xw = sliding_window_view(xf, w)
    Yw = sliding_window_view(yf, w)
    Mw = sliding_window_view(mf, w)
    Lw = sliding_window_view(np.where(valid_pair, xv, np.inf), w)     # invalid pairs never set the range
    Hw = sliding_window_view(np.where(valid_pair, xv, -np.inf), w)
    rows = n - w + 1

    # pass 1: counts, sums and the range of x (position by position: a fixed order per window)
    cnt = np.zeros(rows)
    sx = np.zeros(rows)
    sy = np.zeros(rows)
    xmin = np.full(rows, np.inf)
    xmax = np.full(rows, -np.inf)
    for j in range(w):
        cnt += Mw[:, j]
        sx += Xw[:, j]
        sy += Yw[:, j]
        np.minimum(xmin, Lw[:, j], out=xmin)
        np.maximum(xmax, Hw[:, j], out=xmax)
    enough = cnt >= m_req
    if fit_intercept:
        degenerate = ~(xmax > xmin)
    else:
        degenerate = (xmin == 0.0) & (xmax == 0.0)
    good = enough & ~degenerate
    with np.errstate(divide="ignore", invalid="ignore"):
        if fit_intercept:
            mx = np.where(good, sx / cnt, 0.0)
            my = np.where(good, sy / cnt, 0.0)
        else:
            mx = np.zeros(rows)
            my = np.zeros(rows)
        # pass 2: centred cross-moments
        sxx = np.zeros(rows)
        sxy = np.zeros(rows)
        for j in range(w):
            dx = (Xw[:, j] - mx) * Mw[:, j]
            dy = (Yw[:, j] - my) * Mw[:, j]
            sxx += dx * dx
            sxy += dx * dy
        beta = np.where(good, sxy / np.where(good, sxx, 1.0), np.nan)
        b0 = np.where(good, beta, 0.0)
        # pass 3: residual sum of squares
        ssr = np.zeros(rows)
        for j in range(w):
            r = ((Yw[:, j] - my) - b0 * (Xw[:, j] - mx)) * Mw[:, j]
            ssr += r * r
        se = np.where(good, np.sqrt(ssr / np.where(good, cnt - p, 1.0) / np.where(good, sxx, 1.0)), np.nan)
    alpha_w = np.where(good, (my - b0 * mx) if fit_intercept else 0.0, np.nan)

    out = {name: np.full(n, np.nan) for name in ("alpha", "beta", "se_beta", "n_obs")}
    out["alpha"][w - 1:] = alpha_w
    out["beta"][w - 1:] = beta
    out["se_beta"][w - 1:] = se
    out["n_obs"][w - 1:] = cnt
    first = np.flatnonzero(good)
    diagnostics = {
        "n_nan_pairs": int(np.count_nonzero(~valid_pair)),
        "var_x_zero": int(np.count_nonzero(enough & degenerate)),
        "n_insufficient": int(np.count_nonzero(~enough)),
        "first_valid_index": int(first[0] + w - 1) if first.size else None,
        "window_rule": "(t - window, t]",
        "signal_note": _ROLL_NOTE,
    }
    return RollingOLS(alpha=out["alpha"], beta=out["beta"], se_beta=out["se_beta"], n_obs=out["n_obs"],
                      window=w, min_obs=m_req, fit_intercept=fit_intercept, point_in_time=True,
                      measure=label, units=_ROLL_UNITS, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# regression diagnostics (gate G1): vif, condition_number, partial_r2, wald_test
# --------------------------------------------------------------------------------------------- #
def _design(X: Any, name: str = "X") -> np.ndarray:
    """A validated finite (n, k) float design from a 1-D (n,) or 2-D (n, k) input, k ≥ 1, n ≥ 1."""
    raw, _ = _unwrap_series(X)
    Xv = _numeric(raw, name)
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    if Xv.ndim != 2 or Xv.shape[1] == 0 or Xv.shape[0] == 0:
        raise ValueError(f"{name} must be (n,) or (n, k) with n, k >= 1, got shape {np.shape(raw)}")
    _refuse_inf(Xv, name)
    if np.isnan(Xv).any():
        i = int(np.flatnonzero(np.isnan(Xv).any(axis=1))[0])
        raise ValueError(f"{name} holds NaN (first in row {i}); drop the missing rows first")
    return Xv


def vif(X: Any, *, names: Any = None) -> np.ndarray:
    """Variance inflation factors of the non-constant columns of ``X`` (module docstring, "Diagnostics").

    VIF_j = 1/(1 − R²_j), the auxiliary regressions always including a constant; returns a new (k',) array in
    the column order of X, one entry per non-constant column (a constant non-zero column is the intercept and
    gets none). ``names``: one per column of X (default "x0" … "x{k-1}"), used in the error messages. An
    identically zero column (ERRATA GV-12), a second constant column or an exact linear dependency among the
    non-constant columns raises ValueError naming the column(s); a design without a non-constant column
    raises naming X.
    """
    Xv = _design(X)
    n, k = Xv.shape
    col_names = _names(names, k, False)
    const = np.all(Xv == Xv[0], axis=0)
    zero = const & (Xv[0] == 0.0)
    if zero.any():
        raise ValueError(f"X has identically zero column(s) {[col_names[j] for j in np.flatnonzero(zero)]}: "
                         "the design is rank-deficient (ERRATA GV-12: in a constant-sigma Black-Scholes "
                         "world the nu*dsigma regressor is identically zero); drop it")
    intercepts = np.flatnonzero(const)
    if intercepts.size > 1:
        raise ValueError(f"X has {intercepts.size} constant columns {[col_names[j] for j in intercepts]}: "
                         f"they are collinear with each other (rank-deficient); keep one intercept")
    cols = np.flatnonzero(~const)
    kc = int(cols.size)
    if kc == 0:
        raise ValueError("X has no non-constant column: there is no regressor to compute a VIF for")
    if n < kc + 2:
        raise ValueError(f"X has {kc} non-constant columns but only {n} rows: the auxiliary regressions "
                         f"(with a constant) need at least {kc + 2} rows")
    if kc == 1:
        return np.ones(1)
    Z = Xv[:, cols] - Xv[:, cols].mean(axis=0)
    norms = np.sqrt(np.einsum("ij,ij->j", Z, Z))
    if not np.all(norms > 0.0):                          # spread below the float range: numerically constant
        bad = [col_names[int(cols[j])] for j in np.flatnonzero(~(norms > 0.0))]
        raise ValueError(f"X column(s) {bad} vary too little to centre (numerically constant): drop them")
    Q, R, piv = linalg.qr(Z / norms, mode="economic", pivoting=True, check_finite=False)
    d = np.abs(np.diag(R))
    tol = max(n, kc) * np.finfo(np.float64).eps * d[0]
    rank = int(np.count_nonzero(d > tol))
    if rank < kc:
        bad = [col_names[int(cols[j])] for j in sorted(int(p) for p in piv[rank:])]
        raise ValueError(f"X is rank-deficient among its non-constant columns (numerical rank {rank} of {kc}): "
                         f"column(s) {bad} are perfectly collinear with the others (VIF = inf); drop them")
    Rinv = linalg.solve_triangular(R, np.eye(kc), lower=False, check_finite=False)
    out = np.empty(kc)
    out[piv] = np.einsum("ij,ij->i", Rinv, Rinv)         # diag(C^-1) = row sums of squares of R^-1
    return out


def condition_number(X: Any) -> Mapping[str, float]:
    """Condition numbers of the design ``X`` (module docstring, "Diagnostics"): a read-only mapping
    {"belsley": s_max/s_min of X with unit-norm columns, "raw": s_max/s_min of X = √(λmax/λmin(X'X))},
    Python floats; ∞ for a zero column, fewer rows than columns or s_min = 0."""
    Xv = _design(X)
    n, k = Xv.shape
    norms = np.sqrt(np.einsum("ij,ij->j", Xv, Xv))
    if n < k or np.any(norms == 0.0):
        raw = belsley = math.inf
    else:
        sv = np.linalg.svd(Xv, compute_uv=False)
        sb = np.linalg.svd(Xv / norms, compute_uv=False)
        with np.errstate(divide="ignore", over="ignore"):
            raw = float(sv[0] / sv[-1]) if sv[-1] > 0.0 else math.inf
            belsley = float(sb[0] / sb[-1]) if sb[-1] > 0.0 else math.inf
    return MappingProxyType({"belsley": float(belsley), "raw": float(raw)})


def _check_result(result: Any) -> OLSResult:
    if not isinstance(result, OLSResult):
        raise ValueError(f"result must be an OLSResult (the output of ols), got {type(result).__name__}")
    return result


def partial_r2(result: Any) -> np.ndarray:
    """Partial R² of every column of a fit: (SSR_r − SSR_f)/SSR_r with SSR_r − SSR_f = β_j²/[(X'X)⁻¹]_jj
    (module docstring, "Diagnostics"). Returns a new (k,) array in the order of ``result.names``."""
    res = _check_result(result)
    _, XtXi = _qr_solve(np.asarray(res.X), np.asarray(res.y), res.names)
    beta = np.asarray(res.params)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta = beta * beta / np.diag(XtXi)
        ssr_r = res.ssr + delta
        out = np.where(ssr_r > 0.0, delta / np.where(ssr_r > 0.0, ssr_r, 1.0), np.nan)
    return out


def wald_test(result: Any, R: Any, r: Any = None) -> StatTestResult:
    """Wald test of the linear restrictions Rβ = r with the fit's covariance ``result.cov`` (module
    docstring, "Diagnostics"): W ~ χ²_q, q = rows of R. ``R``: (q, k) or (k,) for one restriction, full row
    rank; ``r``: (q,) (default 0). Returns a ``StatTestResult`` named "wald" carrying the fit's label;
    ``diagnostics``: df, cov_type, f_statistic, f_pvalue, f_df, rvr_min_eig, rvr_rank (numerical rank of
    R V R'), restriction_values (Rβ − r), R, r, nobs_resid; NaN with a reason code when R V R' is not
    positive definite or is numerically singular (rvr_rank < q).
    """
    res = _check_result(result)
    k = res.k
    if R is None:
        raise ValueError("R must be a (q, k) restriction matrix, got None")
    Rm = _numeric(R, "R")
    if Rm.ndim == 1:
        Rm = Rm[None, :]
    if Rm.ndim != 2:
        raise ValueError(f"R must be (q, k) or (k,), got shape {np.shape(Rm)}")
    q = Rm.shape[0]
    if q == 0:
        raise ValueError("R must hold at least one restriction (row)")
    if Rm.shape[1] != k:
        raise ValueError(f"R must have one column per parameter ({k}: {res.names}), got {Rm.shape[1]}")
    if not np.isfinite(Rm).all():
        raise ValueError("R must be finite (no NaN / +-inf)")
    if q > k:
        raise ValueError(f"R has {q} restrictions but the fit has only {k} parameters")
    zero_rows = np.flatnonzero(~np.any(Rm != 0.0, axis=1))
    if zero_rows.size:
        raise ValueError(f"R row {int(zero_rows[0])} is all zero (it restricts nothing)")
    rank = int(np.linalg.matrix_rank(Rm))
    if rank < q:
        raise ValueError(f"R must have full row rank: its {q} rows are linearly dependent (rank {rank})")
    if r is None:
        rv = np.zeros(q)
    else:
        rv = _numeric(r, "r")
        if rv.ndim == 0:
            rv = rv.reshape(1)
        if rv.ndim != 1 or rv.shape[0] != q:
            raise ValueError(f"r must be (q,) = ({q},), one value per row of R, got shape {np.shape(rv)}")
        if not np.isfinite(rv).all():
            raise ValueError("r must be finite (no NaN / +-inf)")
    beta = np.asarray(res.params)
    V = np.asarray(res.cov)
    d = Rm @ beta - rv
    # F-form denominator df: n - k, or G - 1 for a cluster covariance (Cameron-Miller; statsmodels)
    df_resid = int(res.n_groups) - 1 if res.cov_type == "cluster" else int(res.df_resid)
    code = None
    rvr_min = float("nan")
    rvr_rank = None
    W = p = F = pf = float("nan")
    if not np.isfinite(V).all():
        code = "covariance_not_finite"
    else:
        RVR = Rm @ V @ Rm.T
        RVR = 0.5 * (RVR + RVR.T)
        ev, U = np.linalg.eigh(RVR)
        rvr_min = float(ev[0])
        # numerical rank (R1-ECON-01): R V R' is scaled by the rounding scale of its own entries,
        # N = |R| |V| |R|' (rounding in r_i' V r_j is of order eps * N_ij), C = D^-1/2 R V R' D^-1/2 with
        # D = diag(N); eigenvalues of C at or below _WALD_RANK_RTOL * max(q, k) * eps are rounding noise. The
        # scaling is invariant to the units of the parameters and of each restriction row. A cluster
        # covariance also has rank <= G - 1 exactly (the G score sums add up to X'e = 0).
        Ra = np.abs(Rm)
        dn = np.einsum("ij,jk,ik->i", Ra, np.abs(V), Ra)
        tol = _WALD_RANK_RTOL * max(q, k) * np.finfo(float).eps
        if (dn > 0.0).all():
            sc = 1.0 / np.sqrt(dn)
            evc = np.linalg.eigvalsh(RVR * np.outer(sc, sc))
            rvr_rank = int(np.sum(evc > tol))
        else:                                             # an all-zero rounding scale: V is zero there
            rvr_rank = int(np.sum(ev > tol * float(np.max(np.abs(ev)))))
        if res.cov_type == "cluster":
            rvr_rank = min(rvr_rank, int(res.n_groups) - 1)
        if not ev[0] > 0.0 or rvr_rank < q:
            code = "restriction_cov_not_positive_definite"
        else:
            z = U.T @ d
            with np.errstate(over="ignore"):
                W = float(np.sum(z * z / ev))
            if not math.isfinite(W):
                code = "wald_statistic_not_finite"
                W = float("nan")
            else:
                p = float(special.chdtrc(q, W))
                F = W / q
                pf = float(special.fdtrc(q, df_resid, F))
    diagnostics = {
        "df": q,
        "distribution": "chi2",
        "cov_type": res.cov_type,
        "small_sample": res.small_sample,
        "f_statistic": F,
        "f_pvalue": pf,
        "f_df": (q, df_resid),
        "rvr_min_eig": rvr_min,
        "rvr_rank": rvr_rank,
        "restriction_values": d,
        "R": Rm,
        "r": rv,
        "names": res.names,
    }
    if code is not None:
        diagnostics["code"] = code
    return StatTestResult(name="wald", statistic=W, pvalue=p, lags=None, nobs=res.nobs, regression=None,
                          null_hypothesis=f"R beta = r ({q} linear restriction(s) on {res.names})",
                          measure=res.measure, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# ols_multi (Phase 8 append, builder B5; contract §0.3 SA2): m responses on one design
# --------------------------------------------------------------------------------------------- #
_MULTI_UNITS: Mapping[str, str] = MappingProxyType({
    "params": "units of column j of Y per unit of the design column (row = design column named by `names`, "
              "column = response)",
    "resid": "units of the matching column of Y",
    "r2": "dimensionless (per response)",
    "nobs": "observations",
    "k": "design columns",
    "m": "responses",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class MultiOLS:
    """Least-squares fit of m responses on one design (module docstring, "Multi-response OLS").

    params (k, m): column j holds the coefficients of response j (row order = ``names``); resid (n, m); r2 (m,)
    (centred with a constant column, uncentred otherwise; NaN where TSS = 0); nobs, k, m (ints); names (k,);
    measure; units; diagnostics (rank, condition, has_constant, r2_kind, n_dropped, dropped_rows, missing).
    Point estimates only. Arrays are read-only copies; eq=False; outside R1.
    """

    params: np.ndarray
    resid: np.ndarray
    r2: np.ndarray
    nobs: int
    k: int
    m: int
    names: tuple[str, ...]
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _MULTI_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("params", "resid", "r2"):
            put(self, f, _ro_array(getattr(self, f)))
        for f in ("nobs", "k", "m"):
            put(self, f, _int_arg(getattr(self, f), f"MultiOLS.{f}", lo=1))
        put(self, "names", tuple(str(s) for s in self.names))
        if (self.params.shape != (self.k, self.m) or self.resid.shape != (self.nobs, self.m)
                or self.r2.shape != (self.m,) or len(self.names) != self.k):
            raise ValueError("MultiOLS: params must be (k, m), resid (nobs, m), r2 (m,) and names (k,)")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(a): str(b) for a, b in self.units.items()}))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _qr_solve_multi(X: np.ndarray, Y: np.ndarray, names: tuple[str, ...]) -> np.ndarray:
    """B (k, m) from the pivoted QR of the unit-norm columns of X (the ``_qr_solve`` rule, column by column of
    Y in one triangular solve); raises on rank deficiency naming the degenerate design column(s)."""
    n, k = X.shape
    norms = np.sqrt(np.einsum("ij,ij->j", X, X))
    scale = np.where(norms > 0.0, norms, 1.0)
    Q, R, piv = linalg.qr(X / scale, mode="economic", pivoting=True, check_finite=False)
    d = np.abs(np.diag(R))
    tol = max(n, k) * np.finfo(np.float64).eps * (d[0] if d.size else 0.0)
    rank = int(np.count_nonzero(d > tol))
    if rank < k or not np.all(norms > 0.0):
        bad = sorted(set(int(j) for j in piv[rank:]) | set(int(j) for j in np.flatnonzero(norms == 0.0)))
        raise ValueError(
            f"X is rank-deficient (numerical rank {rank} of {k} columns); degenerate column(s): "
            f"{[names[j] for j in bad]} (identically zero, constant next to the intercept, or a linear "
            "combination of the other columns); drop the column")
    Rinv = linalg.solve_triangular(R, np.eye(k), lower=False, check_finite=False)
    B_piv = Rinv @ (Q.T @ Y)
    B = np.empty((k, Y.shape[1]))
    B[piv] = B_piv
    return B / scale[:, None]


def ols_multi(Y: Any, X: Any, *, add_constant: bool = True, missing: str = "raise",
              measure: str = "P") -> MultiOLS:
    """OLS of every column of ``Y`` (n,) or (n, m) on one design ``X`` (n,) or (n, k) (module docstring,
    "Multi-response OLS"). ``add_constant`` (default True) prepends a "const" column; ``missing`` "raise"
    (default) or "drop" (rows with a NaN in Y or X, recorded); ``measure`` as for ``ols``. Returns a
    ``MultiOLS`` with params (k, m), resid (n, m), r2 (m,); a 1-D Y is one response (m = 1)."""
    if missing not in MISSING_POLICIES:
        raise ValueError(f"missing must be one of {MISSING_POLICIES}, got {_short(missing)}")
    add_constant = _bool_arg(add_constant, "add_constant")
    Y_raw, y_lab = _unwrap_series(Y)
    X_raw, x_lab = _unwrap_series(X)
    label = _resolve_measure(measure, [("Y", y_lab), ("X", x_lab)])
    Yv = _numeric(Y_raw, "Y")
    if Yv.ndim == 1:
        Yv = Yv[:, None]
    if Yv.ndim != 2 or Yv.shape[1] == 0:
        raise ValueError(f"Y must be (n,) or (n, m) with m >= 1, got shape {np.shape(Y_raw)}")
    Xv = _numeric(X_raw, "X")
    if Xv.ndim == 1:
        Xv = Xv[:, None]
    if Xv.ndim != 2 or (Xv.shape[1] == 0 and not add_constant):
        raise ValueError(f"X must be (n,) or (n, k) with k >= 1 (k = 0 only with add_constant), got shape "
                         f"{np.shape(X_raw)}")
    if Xv.shape[0] != Yv.shape[0]:
        raise ValueError(f"X must have one row per row of Y ({Yv.shape[0]}), got {Xv.shape[0]} rows")
    _refuse_inf(Yv, "Y")
    _refuse_inf(Xv, "X")
    col_names = _names(None, Xv.shape[1], add_constant)
    y_nan = np.isnan(Yv).any(axis=1)
    x_nan = np.isnan(Xv).any(axis=1)
    bad = y_nan | x_nan
    dropped = np.flatnonzero(bad)
    if dropped.size:
        if missing == "raise":
            which = " and ".join(a for a, msk in (("Y", y_nan), ("X", x_nan)) if msk.any())
            raise ValueError(f"{which} hold NaN in {dropped.size} row(s) (first at row {int(dropped[0])}); "
                             "pass missing='drop' to drop them (recorded)")
        Yv, Xv = Yv[~bad], Xv[~bad]
    if add_constant:
        Xv = np.column_stack([np.ones(Xv.shape[0]), Xv])
    n, k = Xv.shape
    if n <= k:
        raise ValueError(f"X has {k} columns but only {n} usable rows: OLS needs more rows than columns")
    B = _qr_solve_multi(Xv, Yv, col_names)
    E = Yv - Xv @ B
    ssr = np.einsum("ij,ij->j", E, E)
    const = _has_constant(Xv)
    if const:
        Yc = Yv - Yv.mean(axis=0)
        tss = np.einsum("ij,ij->j", Yc, Yc)
    else:
        tss = np.einsum("ij,ij->j", Yv, Yv)
    pos = tss > 0.0
    r2 = np.full(Yv.shape[1], np.nan)
    r2[pos] = 1.0 - ssr[pos] / tss[pos]
    sv = np.linalg.svd(Xv, compute_uv=False)
    diagnostics = {
        "rank": k,
        "condition": float(sv[0] / sv[-1]),
        "has_constant": const,
        "r2_kind": "centred" if const else "uncentred",
        "r2_undefined": tuple(int(j) for j in np.flatnonzero(~pos)),
        "n_dropped": int(dropped.size),
        "dropped_rows": dropped.astype(np.int64),
        "missing": missing,
    }
    return MultiOLS(params=B, resid=E, r2=r2, nobs=n, k=k, m=Yv.shape[1], names=col_names, measure=label,
                    units=_MULTI_UNITS, diagnostics=diagnostics)
