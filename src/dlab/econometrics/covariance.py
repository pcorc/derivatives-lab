"""Covariance substrate: the one long-run covariance kernel, the HAC lag rules, the backcast weight rule, the
sample and EWMA covariance and the eigenvalue-clip PSD repair [M].

Purpose
    The shared covariance building blocks of the P-measure side (contract EC1, EC4, EC9):

    * ``long_run_cov`` — the single long-run (HAC) covariance kernel. It serves the Newey-West covariance of
      ``regression.ols`` (on the scores x_t e_t, not demeaned, times n), the KPSS long-run variance (on the
      residuals) and the Diebold-Mariano variance (on demeaned loss differentials, uniform kernel).
    * ``nw_lags`` — the Newey-West (1994), Stock-Watson and Schwert lag rules, in exact integer arithmetic.
    * ``backcast_weights`` — the ``arch``-package backcast weight rule used by the GARCH / EWMA recursions
      (``volforecast``) and by the EWMA covariance.
    * ``sample_cov`` (with the catalog MK.C02 diagnostics), ``cov_to_corr``, ``ewma_cov`` and ``psd_repair``
      — the covariance substrate of catalog MK.C02 / MK.C03 (EC9: no Ledoit-Wolf, no factor covariance; the
      P8 mean-variance work chooses any shrinkage).

Equations
    long_run_cov  Ω = Γ0 + Σ_{l=1}^{L} w_l (Γ_l + Γ_l'),  Γ_l = (1/n) Σ_{t=l+1}^{n} z_t z_{t−l}'
                  (z_t demeaned when ``demean=True``; every Γ_l is divided by n, not n − l, which keeps the
                  Bartlett estimate PSD), Bartlett w_l = 1 − l/(L + 1), uniform (truncated) w_l = 1.
                  L = 0 gives the population sample covariance (divisor n).
    nw_lags       "nw1994"  ⌊4 (n/100)^{2/9}⌋   the largest m with 10⁴ m⁹ ≤ 4⁹ n²
                  "sw"      ⌊0.75 n^{1/3}⌋      the largest m with 64 m³ ≤ 27 n
                  "schwert" ⌊12 (n/100)^{1/4}⌋  the largest m with 25 m⁴ ≤ 5184 n
                  The integer forms are exact. The literal floating formula 0.75·n ** (1/3) misrounds at
                  n = (4m)³ (64, 512, 1728, …: it returns 3m − 1 instead of 3m); "nw1994" and "schwert" agree
                  with their floating formulas for every n ≤ 20000 (oracle sweep, G0-econ).
    backcast_weights  w_i = λ^i / Σ_{j<m} λ^j, i = 0 … m − 1, m = min(τ, n); τ = 75, λ = 0.94 (``arch``);
                  the backcast of a series ε is Σ_i w_i ε²_{i+1} (its first m observations).
    sample_cov    Σ = (1/(T − ddof)) Σ_t (r_t − r̄)(r_t − r̄)' (exactly symmetric). Diagnostics (catalog MK.C02;
                  ``return_info=True``): T, N, t_lt_n (T < N, the contract flag), singular_by_size (T ≤ N: a
                  demeaned covariance has rank ≤ min(N, T − 1) for every ddof, ERRATA MK-14), rank
                  (the ``numpy.linalg.matrix_rank`` rule on Σ), min_eig, max_eig, cond = λmax/λmin (inf when Σ is
                  numerically singular, rank < N), constant_columns, duplicate_columns (index pairs of
                  identical columns), n_dropped / dropped_rows (``missing="drop"``, listwise), ddof.
    cov_to_corr   sd = √diag Σ, corr_ij = Σ_ij/(sd_i sd_j), the diagonal set to exactly 1.
    ewma_cov      Σ_{1|0} = Σ_{i<τ} w_i r_i r_i' (the backcast weights above: τ = min(75, T), λ_bc = 0.94
                  whatever the EWMA λ, as in ``arch``) or a given PSD (N, N) matrix;
                  Σ_{t+1|t} = λ Σ_{t|t−1} + (1 − λ) r_t r_t' (zero mean, RiskMetrics), t = 1 … T.
    psd_repair    S ← (S + S')/2; S = V diag(λ) V' (eigh); λ ← max(λ, floor) (floor None → 0); C = V diag(λ) V';
                  optional unit-diagonal rescale M = D^{-1/2} C D^{-1/2}, D = diag C (diagonal set to exactly
                  1). Trigger: λmin < floor − tol, tol None → 1e-12·trace(S)/N (0 when the trace is ≤ 0).
                  ``policy="raise"`` raises on the trigger; ``"clip_warn"`` clips and records the warning text in
                  ``diagnostics["warning"]`` only (no Python warning). Rounding negatives (≈ −4e-33 after a
                  unit-diagonal rescale) lie below the floor, so they are clipped and counted (``n_clipped``),
                  but they do not trigger. Nothing below the floor → no rebuild: the result is (S + S')/2 bit
                  for bit. min_eig = λmin before the repair; sum_clipped = Σ(max(λ, floor) − λ);
                  max_abs_change = max|C − S| of the clip step (``diagnostics["max_abs_change_final"]``
                  includes the rescale); rank / cond of the final matrix (cond inf when rank < N).

Positive semi-definiteness (EC4)
    The uniform kernel can give a long-run covariance that is not PSD (a scalar ≤ 0). It is reported as
    computed with ``psd=False`` and never floored: the caller chooses the fallback (e.g. Diebold-Mariano falls
    back to Bartlett, contract VF9 / ERRATA GV-25). ``psd`` means: for a 1-D input, value > 0 (a usable
    variance); for a 2-D input, min eigenvalue ≥ −1e-12·max|eigenvalue| (PSD up to rounding).
    ``diagnostics["positive_definite"]`` records min eigenvalue > 0 in both cases. Repairing a non-PSD matrix
    is an explicit call (``psd_repair``), never a side effect.

Point-in-time (contract §0.5 PIT, VF3)
    ``ewma_cov``: Σ_{t+1|t} uses r_1 … r_t plus the backcast's first min(75, T) observations. The backcast is
    the in-sample look-ahead of the ``arch`` rule, recorded as ``diagnostics["n_backcast_lookahead"]`` =
    min(75, T) (0 with a given ``init``): for T ≥ 75, perturbing or appending data after t₀ ≥ 75 leaves
    Σ_{1|0} … Σ_{t₀+1|t₀} bit-identical (the recursion runs sequentially).

Units
    ``LongRunCov.value`` and ``min_eig``: squared units of Z (the long-run covariance lim n·Var(z̄); for HAC
    scores, units of the score product). Lags and n: observations. Backcast weights: dimensionless (sum 1).
    ``sample_cov`` / ``ewma_cov``: products of the column units (decimal² per period for decimal returns;
    EWMA per period, unannualized); ``cov_to_corr``: corr dimensionless, sd in column units.
    ``psd_repair``: the units of S (dimensionless for a correlation matrix); cond dimensionless. No display
    scaling here (contract §0.5; the package hygiene scan bans unit literals).

Measure (contract §0.5)
    ``LongRunCov``, ``EWMACov``, ``PSDRepair``: the ``measure=`` keyword (default "P"), or the label of a
    ``dlab.data`` series passed as the data (a "traded" series or ``measure="traded"`` gives "P": inference on
    observed data is P, EC8). ``sample_cov`` and ``cov_to_corr`` return plain arrays (no label).

Input policy (contract §0.2 D-inf)
    Z / X: 1-D (n,) or 2-D (n, N) real arrays (or a ``ReturnSeries`` / ``PriceSeries`` / ``RVSeries``); bools,
    strings and None are refused naming the argument. ±inf always raises. NaN raises (``long_run_cov``,
    ``ewma_cov``: no ``missing`` mode; ``sample_cov``: unless ``missing="drop"``, listwise, recorded).
    ``long_run_cov``: n ≥ 2; ``lags`` an integer in [0, n − 1]; ``kernel`` ∈ {"bartlett", "uniform"};
    ``demean`` a bool. ``nw_lags``: n an integer ≥ 1. ``backcast_weights``: n, τ integers ≥ 1; 0 < λ ≤ 1.
    ``sample_cov``: T ≥ 2 rows after dropping, ``ddof`` an integer in [0, T − 1]. ``cov_to_corr``: a finite
    square matrix, symmetric to 1e-12 of its largest entry, with a positive diagonal. ``ewma_cov``: T ≥ 1;
    0 < λ < 1 (λ = 1 would never update); ``init`` "backcast" or a finite symmetric PSD (N, N) matrix.
    ``psd_repair``: a finite square matrix; floor and tol finite and ≥ 0; ``policy`` ∈ ``PSD_POLICIES``;
    ``unit_diagonal`` a bool (a zero diagonal entry after the clip cannot be rescaled and raises naming S).

Sources: Phase 6 interface contract §0.3 EC1, EC3, EC4, EC9, VF3, VF9, §0.5, §2.2, §2.4; SPEC_GREEKS §3.7
    (Newey-West); SPEC_DERIVATIVES_LAB §3.10; catalog GV.C09, MK.C02, MK.C03 (substrate); IMPLEMENTATION_PLAN
    §1.5, §7 (arch-compatible backcast); Newey and West (1987, 1994); J.P. Morgan RiskMetrics (1996) EWMA;
    Higham (1988) eigenvalue clipping; ERRATA GV-25 (uniform kernel non-PSD fallback, consumer side), MK-14
    (rank ≤ min(N, T − 1)). Tag [M].

Limitations
    Fixed-bandwidth Bartlett and uniform kernels only (no Parzen / quadratic-spectral, no prewhitening, no
    automatic Andrews bandwidth). ``long_run_cov`` is O(L·n·N²) by one matrix product per lag: fine for the
    lags of the lag rules; a uniform kernel at L ≈ n is O(n²·N²). No shrinkage (Ledoit-Wolf), factor or
    nearest-correlation (Higham alternating-projection) covariance: ``psd_repair`` is the one-step eigenvalue
    clip, which with ``unit_diagonal=True`` is not the nearest correlation matrix in the Frobenius norm and
    can leave eigenvalues slightly below a positive floor after the rescale. ``ewma_cov`` stores every
    Σ_{t+1|t}: memory (T + 1)·N² floats (about twice that at peak). ``sample_cov`` drops missing rows
    listwise only (no pairwise covariance, which need not be PSD). Result objects (``LongRunCov``,
    ``EWMACov``, ``PSDRepair``) are outside R1; their scalars are Python floats.
"""
from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import signal

from .._util.arrays import as_float_array
from ..core.result import validate_measure

__all__ = [
    "KERNELS", "LAG_RULES", "BACKCAST_TAU", "BACKCAST_LAMBDA", "PSD_POLICIES",
    "LongRunCov", "long_run_cov", "nw_lags", "backcast_weights",
    "sample_cov", "cov_to_corr", "EWMACov", "ewma_cov", "PSDRepair", "psd_repair",
]

#: HAC / long-run kernels (contract EC3, EC4)
KERNELS: tuple[str, ...] = ("bartlett", "uniform")
#: lag rules of ``nw_lags``
LAG_RULES: tuple[str, ...] = ("nw1994", "sw", "schwert")
#: the ``arch`` backcast rule: window τ and decay λ (contract VF3)
BACKCAST_TAU: int = 75
BACKCAST_LAMBDA: float = 0.94
#: policies of ``psd_repair`` (contract §2.2)
PSD_POLICIES: tuple[str, ...] = ("clip_warn", "raise")

#: relative eigenvalue tolerance of the matrix ``psd`` flag
_PSD_RTOL = 1e-12
#: relative symmetry tolerance of ``cov_to_corr`` / a given ``ewma_cov`` init (of the largest |entry|)
_SYM_RTOL = 1e-12
#: default ``psd_repair`` trigger tolerance, relative to trace(S)/N (contract §2.2)
_REPAIR_TOL_REL = 1e-12
_MISSING: tuple[str, ...] = ("raise", "drop")

_LRC_UNITS: Mapping[str, str] = MappingProxyType({
    "value": "squared units of Z (long-run covariance lim n Var(mean z); Gamma_l divided by n)",
    "min_eig": "squared units of Z",
    "lags": "observations",
    "n": "observations",
})

_EWMA_UNITS: Mapping[str, str] = MappingProxyType({
    "cov": "products of the column units of X per period (decimal^2 per session for decimal returns; "
           "unannualized)",
    "lam": "dimensionless decay per period",
})

_PSD_UNITS: Mapping[str, str] = MappingProxyType({
    "matrix": "units of S (dimensionless for a correlation matrix)",
    "min_eig": "units of S (smallest eigenvalue of (S + S')/2 before the repair)",
    "sum_clipped": "units of S (sum of the eigenvalue increases)",
    "max_abs_change": "units of S (largest entry change of the clip step)",
    "rank": "count",
    "cond": "dimensionless (lambda_max / lambda_min of the final matrix; inf when singular)",
})


# --------------------------------------------------------------------------------------------- #
# private helpers shared with regression.py
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ro_array(x: Any, dtype: Any = np.float64) -> np.ndarray:
    """A read-only copy."""
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _freeze(v: Any) -> Any:
    """Read-only deep copy for result mappings: mappings → MappingProxyType, lists / tuples → tuples, arrays →
    read-only copies, numpy scalars → Python scalars."""
    if isinstance(v, np.ndarray):
        out = v.copy()
        out.setflags(write=False)
        return out
    if isinstance(v, Mapping):
        return MappingProxyType({str(k): _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, np.generic):
        return v.item()
    return v


def _int_arg(x: Any, name: str, *, lo: int | None = None) -> int:
    """An integer argument (Python / numpy int; bools and floats refused), optionally ≥ ``lo``."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got the bool {x!r}")
    try:
        v = int(operator.index(x))
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {_short(x)}") from None
    if lo is not None and v < lo:
        raise ValueError(f"{name} must be >= {lo}, got {v}")
    return v


def _bool_arg(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _numeric(x: Any, name: str) -> np.ndarray:
    """``x`` as float64 (no copy when already float64), refusing None, bools, strings and other non-numeric
    input with a ValueError naming ``name``. NaN / inf are left for the caller's policy."""
    if x is None:
        raise ValueError(f"{name} must not be None")
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be real-numeric (a rectangular array of floats), got "
                         f"{_short(x)}") from None
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must be numeric: bool input is refused (pass 0.0 / 1.0 floats)")
    return as_float_array(raw, name)


def _refuse_inf(a: np.ndarray, name: str) -> None:
    """D-inf: ±inf raises naming the argument (inf is never a missing-value marker)."""
    inf = np.isinf(a)
    if inf.any():
        i = int(np.flatnonzero(inf.ravel())[0])
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input), got "
                         f"{float(a.ravel()[i])!r} at flat index {i}")


def _unwrap_series(x: Any) -> tuple[Any, str | None]:
    """(values, label) for a ``dlab.data`` series (``"traded"`` → ``"P"``), else (x, None)."""
    from ..data.schemas import PriceSeries, ReturnSeries, RVSeries   # lazy: arrays do not need dlab.data

    if isinstance(x, (PriceSeries, ReturnSeries, RVSeries)):
        lab = validate_measure(x.measure)
        return x.values, ("P" if lab == "traded" else lab)
    return x, None


def _resolve_measure(measure: Any, inherited: Sequence[tuple[str, str | None]]) -> str:
    """The result label: a series label when one is passed (all series must agree; an explicit ``measure``
    other than the default "P" must equal it), else ``measure`` ("traded" → "P", EC8)."""
    lab = validate_measure(measure)
    if lab == "traded":
        lab = "P"
    seen = [(n, s) for n, s in inherited if s is not None]
    if not seen:
        return lab
    first_name, first = seen[0]
    for n, s in seen[1:]:
        if s != first:
            raise ValueError(f"{n} carries the measure label {s!r} but {first_name} carries {first!r}: "
                             "one regression mixes series of different measures")
    if lab != "P" and lab != first:
        raise ValueError(f"measure={measure!r} contradicts the label {first!r} of the series {first_name} "
                         "(the result inherits the series label)")
    return first


def _kernel_weights(L: int, kernel: str) -> np.ndarray:
    """w_0 … w_L (w_0 = 1)."""
    lag = np.arange(L + 1, dtype=np.float64)
    if kernel == "uniform":
        return np.ones(L + 1)
    return 1.0 - lag / (L + 1.0)


def _lrv(Z2: np.ndarray, L: int, kernel: str, demean: bool) -> np.ndarray:
    """The kernel on a validated (n, N) float array: Ω (N, N), symmetric, not floored."""
    n = Z2.shape[0]
    Zc = Z2 - Z2.mean(axis=0) if demean else Z2
    w = _kernel_weights(L, kernel)
    om = Zc.T @ Zc / n
    for lag in range(1, L + 1):
        g = Zc[lag:].T @ Zc[:-lag] / n
        om = om + w[lag] * (g + g.T)
    return 0.5 * (om + om.T)


# --------------------------------------------------------------------------------------------- #
# long-run covariance
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class LongRunCov:
    """Long-run covariance of a series (module docstring for the equations and the ``psd`` rule).

    value: a Python float for 1-D input, else a read-only (N, N) array; psd (see the module docstring);
    min_eig (the value itself for 1-D input); lags L; kernel; n observations; demeaned; measure; units;
    diagnostics (weights w_0 … w_L, psd_tol, positive_definite, input_ndim, scaling). eq=False; outside R1.
    """

    value: Any
    psd: bool
    min_eig: float
    lags: int
    kernel: str
    n: int
    demeaned: bool
    measure: str = "P"
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        if isinstance(self.value, np.ndarray):
            v = _ro_array(self.value)
            if v.ndim != 2 or v.shape[0] != v.shape[1]:
                raise ValueError(f"LongRunCov.value must be a float or a square matrix, got shape {v.shape}")
            put(self, "value", v)
        else:
            put(self, "value", float(self.value))
        put(self, "psd", bool(self.psd))
        put(self, "min_eig", float(self.min_eig))
        put(self, "lags", _int_arg(self.lags, "LongRunCov.lags", lo=0))
        put(self, "n", _int_arg(self.n, "LongRunCov.n", lo=1))
        if self.kernel not in KERNELS:
            raise ValueError(f"LongRunCov.kernel must be one of {KERNELS}, got {_short(self.kernel)}")
        put(self, "demeaned", bool(self.demeaned))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(k): str(v) for k, v in self.units.items()}))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def long_run_cov(Z: Any, lags: Any, *, kernel: str = "bartlett", demean: bool = True,
                 measure: str = "P") -> LongRunCov:
    """Long-run covariance Ω = Γ0 + Σ_{l=1}^{L} w_l (Γ_l + Γ_l') of ``Z`` (module docstring).

    ``Z``: (n,) or (n, N) finite array (or a ``dlab.data`` series, whose label the result inherits); ``lags``
    L ∈ [0, n − 1]; ``kernel`` "bartlett" (default) or "uniform"; ``demean`` subtracts the column means
    first (HAC scores pass ``demean=False``). 1-D input gives ``value`` as a Python float. A non-PSD /
    non-positive value is reported with ``psd=False``, never floored (EC4).
    """
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}, got {_short(kernel)}")
    demean = _bool_arg(demean, "demean")
    raw, inherited = _unwrap_series(Z)
    label = _resolve_measure(measure, [("Z", inherited)])
    a = _numeric(raw, "Z")
    if a.ndim not in (1, 2):
        raise ValueError(f"Z must be 1-D (n,) or 2-D (n, N), got shape {a.shape}")
    if not np.isfinite(a).all():
        bad = ~np.isfinite(a)
        i = int(np.flatnonzero(bad.ravel())[0])
        raise ValueError(f"Z must be finite (no NaN / +-inf; drop missing values first), got "
                         f"{float(a.ravel()[i])!r} at flat index {i}")
    n = a.shape[0]
    if n < 2 or a.size == 0:
        raise ValueError(f"Z needs at least 2 observations and 1 column, got shape {a.shape}")
    L = _int_arg(lags, "lags", lo=0)
    if L > n - 1:
        raise ValueError(f"lags must be <= n - 1 = {n - 1}, got {L}")
    one_d = a.ndim == 1
    Z2 = a[:, None] if one_d else a
    om = _lrv(Z2, L, kernel, demean)
    if one_d:
        value: Any = float(om[0, 0])
        min_eig = value
        psd = value > 0.0
        tol = 0.0
    else:
        ev = np.linalg.eigvalsh(om)
        value = om
        min_eig = float(ev[0])
        tol = _PSD_RTOL * float(np.max(np.abs(ev)))
        psd = min_eig >= -tol
    diagnostics = {
        "weights": _kernel_weights(L, kernel),
        "psd_tol": tol,
        "positive_definite": bool(min_eig > 0.0),
        "input_ndim": int(a.ndim),
        "scaling": "Gamma_l = (1/n) sum_{t>l} z_t z_{t-l}' (divided by n, not n - l)",
    }
    return LongRunCov(value=value, psd=psd, min_eig=min_eig, lags=L, kernel=kernel, n=n, demeaned=demean,
                      measure=label, units=_LRC_UNITS, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# lag rules and the backcast weight rule
# --------------------------------------------------------------------------------------------- #
def _lag_ok(rule: str, m: int, n: int) -> bool:
    """m ≤ the rule's real-valued lag, in exact integer arithmetic (module docstring)."""
    if m <= 0:
        return True
    if rule == "nw1994":
        return 10_000 * m ** 9 <= 262_144 * n * n          # (m/4)^9 <= (n/100)^2
    if rule == "sw":
        return 64 * m ** 3 <= 27 * n                        # (4m/3)^3 <= n
    return 25 * m ** 4 <= 5_184 * n                         # (m/12)^4 <= n/100


def nw_lags(n: Any, rule: str = "nw1994") -> int:
    """HAC lag of a sample of ``n`` observations by ``rule`` ∈ {"nw1994" (default), "sw", "schwert"} (module
    docstring), as a Python int, computed exactly (no floating misrounding at n = (4m)³ for "sw")."""
    if rule not in LAG_RULES:
        raise ValueError(f"rule must be one of {LAG_RULES}, got {_short(rule)}")
    n = _int_arg(n, "n", lo=1)
    if rule == "nw1994":
        guess = 4.0 * (n / 100.0) ** (2.0 / 9.0)
    elif rule == "sw":
        guess = 0.75 * n ** (1.0 / 3.0)
    else:
        guess = 12.0 * (n / 100.0) ** 0.25
    m = max(int(math.floor(guess)), 0)
    while m > 0 and not _lag_ok(rule, m, n):
        m -= 1
    while _lag_ok(rule, m + 1, n):
        m += 1
    return m


def backcast_weights(n: Any, *, tau: Any = BACKCAST_TAU, lam: Any = BACKCAST_LAMBDA) -> np.ndarray:
    """Backcast weights w_i = λ^i / Σ_{j<m} λ^j, i = 0 … m − 1, m = min(τ, n) (the ``arch`` rule; module
    docstring). Returns a new (m,) float array summing to 1. n, τ: integers ≥ 1; 0 < λ ≤ 1."""
    n = _int_arg(n, "n", lo=1)
    tau = _int_arg(tau, "tau", lo=1)
    if isinstance(lam, (bool, np.bool_)):
        raise ValueError(f"lam must be a real number in (0, 1], got the bool {lam!r}")
    try:
        lam_f = float(lam)
    except (TypeError, ValueError):
        raise ValueError(f"lam must be a real number in (0, 1], got {_short(lam)}") from None
    if not (0.0 < lam_f <= 1.0):
        raise ValueError(f"lam must be in (0, 1], got {lam_f!r}")
    m = min(tau, n)
    w = lam_f ** np.arange(m, dtype=np.float64)
    return w / w.sum()


# --------------------------------------------------------------------------------------------- #
# sample covariance, correlation, EWMA covariance, PSD repair (gate G1; contract §2.2, EC9)
# --------------------------------------------------------------------------------------------- #
def _real_arg(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False,
              hi: float | None = None, hi_open: bool = False) -> float:
    """A finite real scalar argument (bools refused), optionally bounded."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got the bool {x!r}")
    if isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a real number, got the string {_short(x)}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real number, got {_short(x)}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lo is not None and (v <= lo if lo_open else v < lo):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo}, got {v!r}")
    if hi is not None and (v >= hi if hi_open else v > hi):
        raise ValueError(f"{name} must be {'<' if hi_open else '<='} {hi}, got {v!r}")
    return v


def _panel(x: Any, name: str) -> np.ndarray:
    """A validated (T, N) float panel from a 1-D (T,) or 2-D (T, N) input (N ≥ 1); NaN left to the caller."""
    a = _numeric(x, name)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[1] == 0:
        raise ValueError(f"{name} must be 1-D (T,) or 2-D (T, N) with N >= 1, got shape {np.shape(a)}")
    _refuse_inf(a, name)
    return a


def _square(x: Any, name: str) -> np.ndarray:
    """A validated finite square (N, N) float matrix, N ≥ 1."""
    a = _numeric(x, name)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] == 0:
        raise ValueError(f"{name} must be a square (N, N) matrix with N >= 1, got shape {a.shape}")
    if not np.isfinite(a).all():
        i = int(np.flatnonzero(~np.isfinite(a).ravel())[0])
        raise ValueError(f"{name} must be finite (no NaN / +-inf), got {float(a.ravel()[i])!r} at flat "
                         f"index {i}")
    return a


def _symmetric(a: np.ndarray, name: str) -> np.ndarray:
    """(a + a')/2 after checking that a is symmetric to ``_SYM_RTOL`` of its largest |entry|."""
    asym = float(np.max(np.abs(a - a.T)))
    scale = float(np.max(np.abs(a)))
    if asym > _SYM_RTOL * scale:
        raise ValueError(f"{name} must be symmetric: max |{name} - {name}'| = {asym!r} exceeds "
                         f"{_SYM_RTOL:g} x max |{name}| = {_SYM_RTOL * scale!r}")
    return 0.5 * (a + a.T)


def _duplicate_pairs(a: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Index pairs (i, j), i < j, of exactly equal columns (hash of the column bytes; -0.0 == 0.0)."""
    groups: dict[bytes, list[int]] = {}
    cols = np.ascontiguousarray((a + 0.0).T)
    for j in range(cols.shape[0]):
        groups.setdefault(cols[j].tobytes(), []).append(j)
    pairs = [(i, j) for idx in groups.values() if len(idx) > 1
             for p, i in enumerate(idx) for j in idx[p + 1:]]
    return tuple(sorted(pairs))


def _sym_rank(ev: np.ndarray) -> int:
    """Numerical rank of a symmetric matrix from its eigenvalues ``ev``: its singular values are |ev|, so this
    is ``numpy.linalg.matrix_rank``'s default rule (σ > σ_max·N·eps) without a second (SVD) factorization."""
    a = np.abs(ev)
    return int(np.count_nonzero(a > a.max() * ev.size * np.finfo(np.float64).eps))


def _cond(ev: np.ndarray, rank: int) -> float:
    """λmax/λmin of a symmetric matrix with ascending eigenvalues ``ev``; inf when it is numerically singular
    (rank below its size, or λmin ≤ 0)."""
    if rank < ev.size or not ev[0] > 0.0:
        return math.inf
    return float(ev[-1] / ev[0])


def sample_cov(X: Any, *, ddof: Any = 1, missing: str = "raise", return_info: bool = False) -> Any:
    """Sample covariance Σ = (1/(T − ddof)) Σ_t (r_t − r̄)(r_t − r̄)' of the (T, N) panel ``X`` (module
    docstring).

    ``X``: (T,) or (T, N) (a 1-D input is one column: Σ is (1, 1)); ``ddof`` an integer in [0, T − 1]
    (default 1); ``missing``: "raise" (NaN rows raise naming X) or "drop" (listwise, recorded). Returns a new
    (N, N) float array, exactly symmetric; with ``return_info=True`` the pair (Σ, info), info a read-only
    mapping of the catalog MK.C02 diagnostics (T, N, t_lt_n, singular_by_size, rank, cond, min_eig, max_eig,
    constant_columns, duplicate_columns, n_dropped, dropped_rows, ddof, missing).
    """
    if missing not in _MISSING:
        raise ValueError(f"missing must be one of {_MISSING}, got {_short(missing)}")
    return_info = _bool_arg(return_info, "return_info")
    raw, _ = _unwrap_series(X)
    a = _panel(raw, "X")
    nan_rows = np.isnan(a).any(axis=1)
    dropped = np.flatnonzero(nan_rows)
    if dropped.size:
        if missing == "raise":
            raise ValueError(f"X holds NaN in {dropped.size} row(s) (first at row {int(dropped[0])}); pass "
                             "missing='drop' to drop them listwise (recorded)")
        a = a[~nan_rows]
    T, N = a.shape
    if T < 2:
        raise ValueError(f"X needs at least 2 usable rows (observations) for a covariance, got {T}")
    ddof = _int_arg(ddof, "ddof", lo=0)
    if ddof >= T:
        raise ValueError(f"ddof must be < T = {T} (the number of usable rows), got {ddof}")
    Xc = a - a.mean(axis=0)
    S = Xc.T @ Xc / float(T - ddof)
    S = 0.5 * (S + S.T)
    if not return_info:
        return S
    ev = np.linalg.eigvalsh(S)
    rank = _sym_rank(ev)
    const = tuple(int(j) for j in np.flatnonzero(np.all(a == a[0], axis=0)))
    info = {
        "T": int(T),
        "N": int(N),
        "t_lt_n": bool(T < N),
        "singular_by_size": bool(T <= N),
        "rank": rank,
        "cond": _cond(ev, rank),
        "min_eig": float(ev[0]),
        "max_eig": float(ev[-1]),
        "constant_columns": const,
        "duplicate_columns": _duplicate_pairs(a),
        "n_dropped": int(dropped.size),
        "dropped_rows": dropped.astype(np.int64),
        "ddof": int(ddof),
        "missing": missing,
    }
    return S, _freeze(info)


def cov_to_corr(S: Any) -> tuple[np.ndarray, np.ndarray]:
    """(corr, sd) of a covariance matrix: sd = √diag Σ, corr_ij = Σ_ij/(sd_i sd_j), the diagonal exactly 1.

    ``S``: a finite square matrix, symmetric to 1e-12 of its largest |entry| (it is symmetrized), with a
    positive diagonal (a zero or negative variance raises naming S). Returns new arrays; corr is exactly
    symmetric. A non-PSD S gives a non-PSD corr (``psd_repair`` is the explicit repair).
    """
    a = _square(S, "S")
    Ss = _symmetric(a, "S")
    d = np.diag(Ss).copy()
    bad = np.flatnonzero(~(d > 0.0))
    if bad.size:
        raise ValueError(f"S must have a positive diagonal (variances): S[{int(bad[0])}, {int(bad[0])}] = "
                         f"{float(d[bad[0]])!r}")
    sd = np.sqrt(d)
    corr = Ss / np.outer(sd, sd)
    np.fill_diagonal(corr, 1.0)
    return corr, sd


@dataclass(frozen=True, kw_only=True, eq=False)
class EWMACov:
    """EWMA covariance forecasts (module docstring).

    cov: (T + 1, N, N) read-only, Σ_{1|0} … Σ_{T+1|T} (cov[t] uses r_1 … r_t, plus the backcast window);
    lam (Python float); init ("backcast" | "given"); measure; units; diagnostics (n_backcast_lookahead,
    backcast_tau, backcast_lambda, T, N, mean, recursion). eq=False; outside R1.
    """

    cov: np.ndarray
    lam: float
    init: str
    measure: str = "P"
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        c = _ro_array(self.cov)
        if c.ndim != 3 or c.shape[1] != c.shape[2] or c.shape[0] < 2:
            raise ValueError(f"EWMACov.cov must be (T + 1, N, N) with T >= 1, got shape {c.shape}")
        put(self, "cov", c)
        put(self, "lam", float(self.lam))
        if self.init not in ("backcast", "given"):
            raise ValueError(f"EWMACov.init must be 'backcast' or 'given', got {_short(self.init)}")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(k): str(v) for k, v in self.units.items()}))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def ewma_cov(X: Any, *, lam: Any = BACKCAST_LAMBDA, init: Any = "backcast", measure: str = "P") -> EWMACov:
    """EWMA covariance Σ_{t+1|t} = λ Σ_{t|t−1} + (1 − λ) r_t r_t' (zero mean) of the (T, N) panel ``X``
    (module docstring).

    ``lam`` in (0, 1) (default 0.94); ``init``: "backcast" (Σ_{1|0} = Σ_{i<τ} w_i r_i r_i', the ``arch``
    weights with τ = min(75, T), recorded as ``n_backcast_lookahead``) or a finite symmetric PSD (N, N)
    matrix ("given"). ``measure``: the label (default "P"; a ``dlab.data`` series passes its own; "traded" →
    "P"). Returns an ``EWMACov`` with ``cov`` of shape (T + 1, N, N).
    """
    raw, inherited = _unwrap_series(X)
    label = _resolve_measure(measure, [("X", inherited)])
    a = _panel(raw, "X")
    if np.isnan(a).any():
        i = int(np.flatnonzero(np.isnan(a).any(axis=1))[0])
        raise ValueError(f"X must not hold NaN (an EWMA recursion has no missing-value rule; drop or fill "
                         f"rows first), first NaN in row {i}")
    T, N = a.shape
    if T < 1:
        raise ValueError("X needs at least 1 row (observation)")
    lam_f = _real_arg(lam, "lam", lo=0.0, lo_open=True, hi=1.0, hi_open=True)
    if isinstance(init, str):
        if init != "backcast":
            raise ValueError(f"init must be 'backcast' or an (N, N) matrix, got {_short(init)}")
        w = backcast_weights(T)
        m = w.size
        S0 = np.einsum("i,ij,ik->jk", w, a[:m], a[:m])
        S0 = 0.5 * (S0 + S0.T)
        kind, n_look = "backcast", m
    else:
        if init is None or isinstance(init, (bool, np.bool_)):
            raise ValueError(f"init must be 'backcast' or an (N, N) matrix, got {_short(init)}")
        g = _square(init, "init")
        if g.shape != (N, N):
            raise ValueError(f"init must be ({N}, {N}) (one row / column per column of X), got {g.shape}")
        S0 = _symmetric(g, "init")
        ev = np.linalg.eigvalsh(S0)
        if ev[0] < -_PSD_RTOL * float(np.max(np.abs(ev))):
            raise ValueError(f"init must be positive semi-definite, got min eigenvalue {float(ev[0])!r}")
        kind, n_look = "given", 0
    out = np.empty((T + 1, N, N))
    out[0] = S0
    P = np.multiply(a[:, :, None], a[:, None, :], out=out[1:])         # r_t r_t', exactly symmetric
    # y_t = (1 - λ) P_t + λ y_{t-1}, y_0 = Σ_{1|0}: one sequential recursion per entry (prefix-exact)
    rec = signal.lfilter([1.0 - lam_f], [1.0, -lam_f], P.reshape(T, N * N), axis=0,
                         zi=(lam_f * S0).reshape(1, N * N))[0]
    out[1:] = rec.reshape(T, N, N)
    diagnostics = {
        "n_backcast_lookahead": int(n_look),
        "backcast_tau": BACKCAST_TAU,
        "backcast_lambda": BACKCAST_LAMBDA,
        "T": int(T),
        "N": int(N),
        "mean": "zero",
        "recursion": "Sigma_{t+1|t} = lam Sigma_{t|t-1} + (1 - lam) r_t r_t'",
    }
    return EWMACov(cov=out, lam=lam_f, init=kind, measure=label, units=_EWMA_UNITS, diagnostics=diagnostics)


@dataclass(frozen=True, kw_only=True, eq=False)
class PSDRepair:
    """Eigenvalue-clip PSD repair of a symmetric matrix (module docstring).

    matrix (read-only); min_eig (before the repair); sum_clipped; max_abs_change (the clip step); rank and
    cond of the final matrix (Python int / float; cond inf when singular); policy; measure; units;
    diagnostics (eigvals, final_eigvals, n_clipped, floor, tol, triggered, warning, unit_diagonal,
    max_abs_change_final, asymmetry). eq=False; outside R1.
    """

    matrix: np.ndarray
    min_eig: float
    sum_clipped: float
    max_abs_change: float
    rank: int
    cond: float
    policy: str
    measure: str = "P"
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        m = _ro_array(self.matrix)
        if m.ndim != 2 or m.shape[0] != m.shape[1]:
            raise ValueError(f"PSDRepair.matrix must be square, got shape {m.shape}")
        put(self, "matrix", m)
        for f in ("min_eig", "sum_clipped", "max_abs_change", "cond"):
            put(self, f, float(getattr(self, f)))
        put(self, "rank", _int_arg(self.rank, "PSDRepair.rank", lo=0))
        if self.policy not in PSD_POLICIES:
            raise ValueError(f"PSDRepair.policy must be one of {PSD_POLICIES}, got {_short(self.policy)}")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(k): str(v) for k, v in self.units.items()}))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def psd_repair(S: Any, *, floor: Any = None, policy: str = "clip_warn", unit_diagonal: bool = False,
               tol: Any = None, measure: str = "P") -> PSDRepair:
    """Eigenvalue-clip repair of ``S`` to a positive semi-definite matrix (module docstring).

    S ← (S + S')/2; eigenvalues below ``floor`` (None → 0.0) are raised to it and the matrix rebuilt;
    ``unit_diagonal=True`` rescales the result to a unit diagonal (correlation matrices). ``policy``:
    "clip_warn" (default; clips, and records a warning in ``diagnostics["warning"]`` when the trigger fires)
    or "raise" (ValueError naming S when the trigger fires). Trigger: λmin < floor − tol, ``tol`` None →
    1e-12·trace(S)/N, so rounding negatives are clipped and counted but never raise or warn. ``measure``:
    the label (default "P"; "traded" → "P"). Returns a ``PSDRepair``.
    """
    if policy not in PSD_POLICIES:
        raise ValueError(f"policy must be one of {PSD_POLICIES}, got {_short(policy)}")
    unit_diagonal = _bool_arg(unit_diagonal, "unit_diagonal")
    label = _resolve_measure(measure, [])
    a = _square(S, "S")
    fl = 0.0 if floor is None else _real_arg(floor, "floor", lo=0.0)
    N = a.shape[0]
    Ss = 0.5 * (a + a.T)
    asym = float(np.max(np.abs(a - a.T)))
    ev, V = np.linalg.eigh(Ss)
    tr = float(np.trace(Ss))
    if tol is None:
        t = _REPAIR_TOL_REL * tr / N if tr > 0.0 else 0.0
    else:
        t = _real_arg(tol, "tol", lo=0.0)
    min_eig = float(ev[0])
    triggered = bool(min_eig < fl - t)
    message = None
    if triggered:
        message = (f"S is not positive semi-definite above the floor: min eigenvalue {min_eig!r} < floor "
                   f"{fl!r} - tol {t!r}")
        if policy == "raise":
            raise ValueError(message + " (policy='raise'; use policy='clip_warn' to clip)")
        message += f"; {int(np.count_nonzero(ev < fl))} eigenvalue(s) clipped to the floor"
    low = ev < fl
    n_clipped = int(np.count_nonzero(low))
    if n_clipped:
        evc = np.where(low, fl, ev)
        C = (V * evc) @ V.T
        C = 0.5 * (C + C.T)
        sum_clipped = float(np.sum(evc - ev))
        max_change = float(np.max(np.abs(C - Ss)))
    else:
        C = Ss
        sum_clipped = 0.0
        max_change = 0.0
    M = C
    if unit_diagonal:
        d = np.diag(C).copy()
        bad = np.flatnonzero(~(d > 0.0))
        if bad.size:
            raise ValueError(f"S cannot be rescaled to a unit diagonal: the repaired diagonal entry "
                             f"[{int(bad[0])}, {int(bad[0])}] is {float(d[bad[0]])!r} (not positive)")
        sd = np.sqrt(d)
        M = C / np.outer(sd, sd)
        M = 0.5 * (M + M.T)
        np.fill_diagonal(M, 1.0)
    fev = np.linalg.eigvalsh(M)
    rank = _sym_rank(fev)
    diagnostics = {
        "eigvals": ev,
        "final_eigvals": fev,
        "n_clipped": n_clipped,
        "floor": fl,
        "tol": float(t),
        "triggered": triggered,
        "warning": message,
        "unit_diagonal": unit_diagonal,
        "max_abs_change_final": float(np.max(np.abs(M - Ss))),
        "asymmetry": asym,
        "method": "eigenvalue clip (one step; not the nearest correlation matrix)",
    }
    return PSDRepair(matrix=M, min_eig=min_eig, sum_clipped=sum_clipped, max_abs_change=max_change,
                     rank=rank, cond=_cond(fev, rank), policy=policy, measure=label, units=_PSD_UNITS,
                     diagnostics=diagnostics)
