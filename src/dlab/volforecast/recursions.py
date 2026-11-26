"""Variance recursions of the GARCH family and the ``arch``-compatible backcast [M].

Purpose
    The filters every volatility model of ``dlab.volforecast`` runs on (Phase 6 contract VF1, VF3, §5.2):

    * ``backcast``: the pre-sample variance bc from the series' own first min(τ, n) observations;
    * ``garch_filter``: the general GARCH(p, o, q) recursion in the ``arch`` index convention (ERRATA MS-32),
      which covers ARCH(p) (q = 0), GARCH(p, q) (o = 0) and GJR-GARCH (o ≥ 1);
    * ``ewma_filter``: the RiskMetrics EWMA recursion.

    Both filters run through ``scipy.signal.lfilter`` with the pre-sample state from ``scipy.signal.lfiltic``
    (contract §13.4: a Python-loop likelihood is ≈ 30× slower). The Python-loop reference lives in the test
    oracle (``dlab.tests._p6_oracle.garch``), which pins these filters at rtol 1e-13.

Equations (arch convention, MS-32: p = ARCH ε² lags, o = asymmetric lags, q = GARCH σ² lags)
    σ²_t = ω + Σ_{i=1}^{p} α_i ε²_{t−i} + Σ_{i=1}^{o} γ_i ε²_{t−i}·1(ε_{t−i} < 0) + Σ_{j=1}^{q} β_j σ²_{t−j},  t = 1..n+1
    pre-sample (VF3, the ``arch`` rule): ε²_s = σ²_s = bc and ε²_s·1(ε_s < 0) = bc/2 for s ≤ 0, so
        σ²_1 = ω + (Σα + Σβ)·bc + Σγ·bc/2  (GARCH(1,1): ω + (α + β)·bc)
    EWMA: σ²_1 = bc,  σ²_t = λ σ²_{t−1} + (1 − λ) ε²_{t−1}
    backcast: bc = Σ_{i<m} w_i ε²_{i+1},  w_i = λ_b^i / Σ_{j<m} λ_b^j,  m = min(τ, n),  τ = 75, λ_b = 0.94
        (``dlab.econometrics.covariance.backcast_weights``, the one weight rule; contract VF3)
    lfilter form: x_t = ω + Σ α_i ε²_{t−i} + Σ γ_i ε²_{t−i}1(·) (pre-sample values substituted), then
        σ² = lfilter([1], [1, −β_1, …, −β_q], x) with initial state lfiltic(y = [bc]·q).

Index convention
    Both filters return the (n + 1,) path σ²_1 … σ²_{n+1}: element t − 1 is σ²_t, the variance of ε_t, which uses
    data up to ε_{t−1}; the last element σ²_{n+1} is the one-step forecast at the origin n (data up to and
    including ε_n).

Look-ahead (VF3)
    The backcast uses the first min(75, n) observations of the series it is given, so the first ≈ 75 filtered
    in-sample values depend on later in-window data (perturbing ε_60 ×3 moves σ²_1 by ≈ 1.1%). The in-sample path is
    never a trading signal; the point-in-time path is the sequence of rolling one-step forecasts, each computed on
    a window that ends at its origin (``garch.forecast_with_params``; the evaluator).

Units
    ε decimal per session; ω, bc, σ² decimal² per session; α, γ, β, λ dimensionless.

Input policy (contract §0.2)
    ``eps``: a non-empty 1-D array of finite reals (NaN, ±inf, bools, text raise ValueError naming ``eps``).
    ω finite; α a non-empty 1-D sequence (p ≥ 1, MS-32), γ and β 1-D sequences (possibly empty), all finite;
    bc finite ≥ 0; 0 < λ < 1. The filters do not check stationarity or positivity of the coefficients (callers
    such as ``garch.filter_variance`` validate the parameters); with valid GARCH parameters σ² ≥ ω > 0.
    Outputs are new float64 arrays owned by the caller; outside R1 (a path, not a broadcast kernel).

Sources: Phase 6 interface contract §0.3 VF1, VF3, §5.2, §5.4, §13.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9
    (recursions, EWMA), §6 A11 (backcast), §9.1 (hand recursion); SPEC_DERIVATIVES_LAB §3.10;
    specs/COMPONENT_CATALOG.md GV.C17, GV.C18; IMPLEMENTATION_PLAN.md §7 (arch-compatible backcast);
    ERRATA MS-32 (index convention). Tag [M].

Limitations
    Power-2 recursions only (no EGARCH / APARCH, contract §14). The lfilter rounding order differs from a loop by
    a few ulps per step (measured ≤ 8.2e-16 relative at n 5000; the oracle test allows 1e-13).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

from ..econometrics.covariance import BACKCAST_LAMBDA, BACKCAST_TAU, backcast_weights
from .base import _real, _vector

__all__ = ["BACKCAST_TAU", "BACKCAST_LAMBDA", "RISKMETRICS_LAMBDA", "backcast", "garch_filter", "ewma_filter"]

#: RiskMetrics daily EWMA decay (spec §3.9; contract VF15: fixed, not estimated)
RISKMETRICS_LAMBDA = 0.94


def _series(eps: Any) -> np.ndarray:
    return _vector(eps, "eps")


def _coefs(x: Any, name: str, *, allow_empty: bool) -> np.ndarray:
    return _vector(x, name, allow_empty=allow_empty)


def _backcast_value(x: Any) -> float:
    return _real(x, "backcast", allow_nan=False, lower=0.0)


def _lam(x: Any) -> float:
    v = _real(x, "lam", allow_nan=False)
    if not 0.0 < v < 1.0:
        raise ValueError(f"lam must be in (0, 1) (EWMA decay), got {v!r}")
    return v


def _backcast(e: np.ndarray, tau: Any = BACKCAST_TAU, lam: Any = BACKCAST_LAMBDA) -> float:
    w = backcast_weights(e.size, tau=tau, lam=lam)
    return float(np.sum(e[:w.size] ** 2 * w))


def backcast(eps: Any, *, tau: int = BACKCAST_TAU, lam: float = BACKCAST_LAMBDA) -> float:
    """bc = Σ_{i<m} w_i ε²_{i+1}, w = ``backcast_weights(n, tau=tau, lam=lam)``, m = min(τ, n) (VF3; decimal²)."""
    return _backcast(_series(eps), tau, lam)


def _lagged(v: np.ndarray, i: int, m: int, pre: float) -> np.ndarray:
    """(m,) series v lagged by i, with the pre-sample value ``pre`` in the first min(i, m) cells."""
    out = np.empty(m)
    k = min(i, m)
    out[:k] = pre
    out[k:] = v[:m - k]
    return out


def _garch_path(e: np.ndarray, omega: float, alpha: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
                bc: float) -> np.ndarray:
    """σ²_1 … σ²_{n+1} without validation (the estimation hot path)."""
    n = e.size
    m = n + 1
    e2 = e * e
    x = np.full(m, omega)
    for i, a in enumerate(alpha, start=1):
        x += a * _lagged(e2, i, m, bc)
    if gamma.size:
        neg = np.where(e < 0.0, e2, 0.0)
        for i, g in enumerate(gamma, start=1):
            x += g * _lagged(neg, i, m, 0.5 * bc)
    if beta.size == 0:
        return x
    a_coef = np.concatenate(([1.0], -beta))
    zi = signal.lfiltic([1.0], a_coef, y=np.full(beta.size, bc))
    y, _ = signal.lfilter([1.0], a_coef, x, zi=zi)
    return y


def garch_filter(eps: Any, *, omega: float, alpha: Any, gamma: Any = (), beta: Any = (),
                 backcast: float) -> np.ndarray:
    """GARCH(p, o, q) variance path σ²_1 … σ²_{n+1} (shape (n + 1,); module docstring), pre-sample ε² = σ² = bc and
    ε²·1(ε<0) = bc/2 (VF3, ``arch``)."""
    e = _series(eps)
    w = _real(omega, "omega", allow_nan=False)
    a = _coefs(alpha, "alpha", allow_empty=False)
    g = _coefs(gamma, "gamma", allow_empty=True)
    b = _coefs(beta, "beta", allow_empty=True)
    return _garch_path(e, w, a, g, b, _backcast_value(backcast))


def _ewma_path(e: np.ndarray, lam: float, bc: float) -> np.ndarray:
    x = np.empty(e.size + 1)
    x[0] = bc
    x[1:] = (1.0 - lam) * (e * e)
    return signal.lfilter([1.0], [1.0, -lam], x)


def ewma_filter(eps: Any, *, lam: float = RISKMETRICS_LAMBDA, backcast: float) -> np.ndarray:
    """EWMA path σ²_1 = bc, σ²_t = λ σ²_{t−1} + (1 − λ) ε²_{t−1}, t = 2..n+1 (shape (n + 1,)); 0 < λ < 1."""
    e = _series(eps)
    return _ewma_path(e, _lam(lam), _backcast_value(backcast))
