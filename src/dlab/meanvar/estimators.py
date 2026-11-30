"""Mean-variance input estimation: sample moments of a return panel and explicit annualization [R-exact].

Purpose
    Algorithm A of SPEC_markowitz_1952 §6 (catalog MK.C02, MK.C05; contract MV2): μ and Σ from a (T, N) panel of
    decimal returns, and the explicit periodicity transform ``annualize`` (never applied implicitly, MK-10).
    The covariance is ``econometrics.covariance.sample_cov`` (the one covariance substrate, MV1); this module
    adds the mean, the kind conversion, the missing-data policy and the percent guard. ``MeanVarInputs.from_returns``
    calls ``sample_moments``.

Equations
    log → simple:  r = expm1(ℓ) (recorded as ``diagnostics["kind_conversion"]``).
    μ_i = (1/T) Σ_t r_ti;  Σ = (1/(T − ddof)) Σ_t (r_t − μ)(r_t − μ)' (``sample_cov``; exactly symmetric).
    Singularity flag (ERRATA MK-14 and its Phase 6 refinement): a demeaned sample covariance has rank
    ≤ min(N, T − 1), so ``singular_by_size`` = T ≤ N for every ddof; the numerical rank is reported.
    annualize, method "linear" (k periods):   μ_k = kμ, Σ_k = kΣ — exact for summed log returns, a first-order
                                              approximation for simple returns (ERRATA MK-10).
    annualize, method "compound" (i.i.d. simple returns, integer k):
        μ_k,i = (1 + μ_i)^k − 1,  Σ_k,ij = ((1 + μ_i)(1 + μ_j) + σ_ij)^k − ((1 + μ_i)(1 + μ_j))^k  (MK-10).
    Worked example (MK-10): m 4e-4, s 1%, k 252: linear 0.1008 / 0.0252; compound 0.106033 / 0.031192.

Units
    Returns decimal per input period; μ decimal per period; Σ decimal² per period; k a count of input periods per
    target period (supplied by the caller: no 252 / 365 literal here, conventions §1).

Inputs policy (MV2)
    ``returns`` must be a 2-D (T, N) array (a 1-D series or ``data.ReturnSeries`` is refused: stack N series);
    bools refused; ±inf raises naming returns; NaN rows raise (``missing="raise"``) or are dropped listwise
    (``missing="drop"``, count and rows recorded). Percent guard: max|r| > 1 raises naming returns unless
    ``allow_large=True`` (a 5.0 typed for 5% is caught).

Sources: SPEC_markowitz_1952 §3.1, §3.9.3, §6 Algorithm A, §7 Proposed D4; catalog MK.C02, MK.C03, MK.C05;
Phase 8 contract §0.3 MV1, MV2, §4.1; ERRATA MK-10, MK-14 (and its Phase 6 refinement), MK-17.

Limitations
    No shrinkage or factor covariance (MK.C04 Deferred; owner question 10): a precomputed Σ goes through
    ``MeanVarInputs.from_moments``. The compound form assumes i.i.d. simple returns and an integer k.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .types import SURVIVORSHIP_NOTE, int_scalar, real_array, real_scalar

__all__ = ["annualize", "sample_moments", "KINDS", "MISSING_POLICIES", "ANNUALIZE_METHODS"]

KINDS = ("simple", "log")
MISSING_POLICIES = ("raise", "drop")
ANNUALIZE_METHODS = ("linear", "compound")


def sample_moments(returns: Any, *, kind: str = "simple", ddof: Any = 1, missing: str = "raise",
                   allow_large: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """(μ (N,), Σ (N, N), the simple-return panel used (T', N), diagnostics) of a (T, N) return panel.

    Diagnostics: T, N, ddof, kind, kind_conversion, missing, n_dropped, dropped_rows, singular_by_size,
    t_lt_n, rank, cond, min_eig, constant_columns, duplicate_columns (``sample_cov``), survivorship.
    """
    from ..econometrics.covariance import sample_cov

    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    if missing not in MISSING_POLICIES:
        raise ValueError(f"missing must be one of {MISSING_POLICIES}, got {missing!r}")
    if not isinstance(allow_large, (bool, np.bool_)):
        raise ValueError(f"allow_large must be a bool, got {allow_large!r}")
    a = real_array(returns, "returns", allow_nan=True)
    if a.ndim != 2 or a.shape[1] == 0:
        raise ValueError(f"returns must be a 2-D (T, N) array of decimal returns (N >= 1; stack N series), got "
                         f"shape {a.shape}")
    nan_rows = np.isnan(a).any(axis=1)
    dropped = np.flatnonzero(nan_rows)
    if dropped.size and missing == "raise":
        raise ValueError(f"returns holds NaN in {dropped.size} row(s) (first at row {int(dropped[0])}); pass "
                         "missing='drop' to drop them listwise (recorded)")
    a = a[~nan_rows]
    T, N = a.shape
    if T < 2:
        raise ValueError(f"returns needs at least 2 usable rows, got {T}")
    ddof_i = int_scalar(ddof, "ddof", lo=0)
    if ddof_i >= T:
        raise ValueError(f"ddof must be < T = {T}, got {ddof_i}")
    biggest = float(np.max(np.abs(a)))
    if biggest > 1.0 and not allow_large:
        raise ValueError(f"returns must be decimal (0.05 = 5%): max|r| = {biggest!r} > 1 looks like percent "
                         "data; pass allow_large=True if the magnitudes are genuine")
    conversion = None
    if kind == "log":
        a = np.expm1(a)
        conversion = "expm1: log returns converted to simple returns"
    mu = a.mean(axis=0)
    sigma, info = sample_cov(a, ddof=ddof_i, missing="raise", return_info=True)
    diag = {
        "T": int(T), "N": int(N), "ddof": ddof_i, "kind": kind, "kind_conversion": conversion,
        "missing": missing, "n_dropped": int(dropped.size), "dropped_rows": dropped.astype(np.int64),
        "singular_by_size": bool(info["singular_by_size"]), "t_lt_n": bool(info["t_lt_n"]),
        "sample_rank": int(info["rank"]), "sample_cond": float(info["cond"]),
        "constant_columns": tuple(info["constant_columns"]), "duplicate_columns": tuple(info["duplicate_columns"]),
        "survivorship": SURVIVORSHIP_NOTE, "source": "from_returns",
    }
    return mu, np.array(sigma, dtype=np.float64), a, diag


def annualize(mu: Any, sigma: Any, k: Any, *, method: str) -> tuple:
    """Explicit periodicity transform of (μ, Σ) over ``k`` input periods (catalog MK.C05; ERRATA MK-10).

    ``method`` (required; no default): "linear" — (kμ, kΣ), exact for summed log returns, first order for simple
    returns; "compound" — exact i.i.d. compounding of simple returns (integer k ≥ 1): μ_k = (1 + μ)^k − 1,
    Σ_k,ij = ((1 + μ_i)(1 + μ_j) + σ_ij)^k − ((1 + μ_i)(1 + μ_j))^k, evaluated without cancellation as
    expm1(k log1p μ) and G^k expm1(k log1p(σ_ij/G)), G = (1 + μ_i)(1 + μ_j) (≈ eps-accurate; review R2-5).
    ``mu`` (N,) with ``sigma`` (N, N), or
    scalars (a single asset's mean and variance) giving Python floats. Returns a plain tuple of arrays (outside
    the measure-label rule; documented). The weights of the efficient set are invariant to the linear map only.
    """
    if method not in ANNUALIZE_METHODS:
        raise ValueError(f"method must be one of {ANNUALIZE_METHODS} (no default: MK-10), got {method!r}")
    m = real_array(mu, "mu")
    s = real_array(sigma, "sigma")
    scalar = m.ndim == 0
    if scalar:
        if s.ndim != 0:
            raise ValueError(f"sigma must be a scalar variance when mu is a scalar, got shape {s.shape}")
    else:
        if m.ndim != 1:
            raise ValueError(f"mu must be a scalar or 1-D (N,), got shape {m.shape}")
        if s.shape != (m.size, m.size):
            raise ValueError(f"sigma must have shape ({m.size}, {m.size}), got {s.shape}")
    if method == "linear":
        kk = real_scalar(k, "k", lo=0.0, lo_open=True)
        mk, sk = kk * m, kk * s
    else:
        kk = int_scalar(k, "k", lo=1)
        if np.any(m <= -1.0):
            raise ValueError("mu must be > -1 for compounding (a simple return cannot lose more than 100%)")
        # cancellation-free forms (review R2-5): μ_k = expm1(k log1p μ); Σ_k = G^k expm1(k log1p(σ/G)) with
        # G^k = exp(k (log1p μ_i + log1p μ_j)); the direct power difference cancels ~3 digits at k = 252. Where
        # G + σ ≤ 0 (log1p undefined) the power form is kept (exact in rationals for integer k).
        lg = np.log1p(m)
        mk = np.expm1(kk * lg)
        g = 1.0 + m
        G = g * g if scalar else np.outer(g, g)
        LG = 2.0 * lg if scalar else lg[:, None] + lg[None, :]
        ratio = s / G
        ok = ratio > -1.0
        with np.errstate(all="ignore"):
            stable = np.exp(kk * LG) * np.expm1(kk * np.log1p(np.where(ok, ratio, 0.0)))
            power = (G + s) ** kk - G ** kk
        sk = np.where(ok, stable, power)
    if scalar:
        return float(mk), float(sk)
    return np.array(mk, dtype=np.float64), np.array(sk, dtype=np.float64)
