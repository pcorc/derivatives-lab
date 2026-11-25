"""Covariance substrate: the one long-run covariance kernel, the HAC lag rules and the backcast weight rule [M].

Purpose
    The shared covariance building blocks of the P-measure side (contract EC1, EC4, EC9):

    * ``long_run_cov`` — the single long-run (HAC) covariance kernel. It serves the Newey-West covariance of
      ``regression.ols`` (on the scores x_t e_t, not demeaned, times n), the KPSS long-run variance (on the
      residuals) and the Diebold-Mariano variance (on demeaned loss differentials, uniform kernel).
    * ``nw_lags`` — the Newey-West (1994), Stock-Watson and Schwert lag rules, in exact integer arithmetic.
    * ``backcast_weights`` — the ``arch``-package backcast weight rule used by the GARCH / EWMA recursions
      (``volforecast``) and by the EWMA covariance.

    Gate G1 adds ``sample_cov``, ``cov_to_corr``, ``ewma_cov`` and ``psd_repair`` here (contract §2.2).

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

Positive semi-definiteness (EC4)
    The uniform kernel can give a long-run covariance that is not PSD (a scalar ≤ 0). It is reported as
    computed with ``psd=False`` and never floored: the caller chooses the fallback (e.g. Diebold-Mariano falls
    back to Bartlett, contract VF9 / ERRATA GV-25). ``psd`` means: for a 1-D input, value > 0 (a usable
    variance); for a 2-D input, min eigenvalue ≥ −1e-12·max|eigenvalue| (PSD up to rounding).
    ``diagnostics["positive_definite"]`` records min eigenvalue > 0 in both cases.

Units
    ``LongRunCov.value`` and ``min_eig``: squared units of Z (the long-run covariance lim n·Var(z̄); for HAC
    scores, units of the score product). Lags and n: observations. Backcast weights: dimensionless (sum 1).
    No display scaling here (contract §0.5; the package hygiene scan bans unit literals).

Measure (contract §0.5)
    ``LongRunCov.measure``: the ``measure=`` keyword (default "P"), or the label of a ``dlab.data`` series
    passed as Z (a "traded" series gives "P": inference on observed data is P, EC8).

Input policy
    Z: a 1-D (n,) or 2-D (n, N) real array (or a ``ReturnSeries`` / ``PriceSeries`` / ``RVSeries``), n ≥ 2,
    finite: NaN and ±inf raise naming Z (no ``missing`` mode: the callers drop or refuse missing values);
    bools are refused. ``lags``: an integer in [0, n − 1] (bools and floats refused). ``kernel`` ∈
    {"bartlett", "uniform"}; ``demean`` a bool. ``nw_lags``: n an integer ≥ 1. ``backcast_weights``: n, τ
    integers ≥ 1; 0 < λ ≤ 1.

Sources: Phase 6 interface contract §0.3 EC1, EC3, EC4, EC9, VF3, VF9, §0.5, §2.2, §2.4; SPEC_GREEKS §3.7
    (Newey-West); SPEC_DERIVATIVES_LAB §3.10; catalog GV.C09, MK.C03 (substrate); IMPLEMENTATION_PLAN §1.5,
    §7 (arch-compatible backcast); Newey and West (1987, 1994); ERRATA GV-25 (uniform kernel non-PSD
    fallback, consumer side). Tag [M].

Limitations
    Fixed-bandwidth Bartlett and uniform kernels only (no Parzen / quadratic-spectral, no prewhitening, no
    automatic Andrews bandwidth). ``long_run_cov`` is O(L·n·N²) by one matrix product per lag: fine for the
    lags of the lag rules; a uniform kernel at L ≈ n is O(n²·N²). ``LongRunCov`` is outside R1 (a result
    object; its scalars are Python floats).
"""
from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from ..core.result import validate_measure

__all__ = [
    "KERNELS", "LAG_RULES", "BACKCAST_TAU", "BACKCAST_LAMBDA",
    "LongRunCov", "long_run_cov", "nw_lags", "backcast_weights",
]

#: HAC / long-run kernels (contract EC3, EC4)
KERNELS: tuple[str, ...] = ("bartlett", "uniform")
#: lag rules of ``nw_lags``
LAG_RULES: tuple[str, ...] = ("nw1994", "sw", "schwert")
#: the ``arch`` backcast rule: window τ and decay λ (contract VF3)
BACKCAST_TAU: int = 75
BACKCAST_LAMBDA: float = 0.94

#: relative eigenvalue tolerance of the matrix ``psd`` flag
_PSD_RTOL = 1e-12

_LRC_UNITS: Mapping[str, str] = MappingProxyType({
    "value": "squared units of Z (long-run covariance lim n Var(mean z); Gamma_l divided by n)",
    "min_eig": "squared units of Z",
    "lags": "observations",
    "n": "observations",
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
