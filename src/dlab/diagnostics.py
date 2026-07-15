"""Model-free rational-bounds checks (Merton 1973, Part I).

Distribution-free invariants any rational model output or market mark must
satisfy (core-concepts.md §5). Run against every model, every calibration,
and eventually live chain snapshots from the SQL store.
"""
from __future__ import annotations

import numpy as np


def rational_bounds_report(
    K: np.ndarray,
    call_prices: np.ndarray | None = None,
    put_prices: np.ndarray | None = None,
    S: float = np.nan,
    T: float = np.nan,
    r: float = 0.0,
    q: float = 0.0,
    tol: float = 1e-8,
) -> dict:
    """Check no-arbitrage invariants across a strike ladder (K ascending).

    Returns {'passed': bool, 'violations': [...], 'checks_run': [...]}.
    """
    K = np.asarray(K, dtype=float)
    order = np.argsort(K)
    K = K[order]
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)
    violations: list[str] = []
    checks: list[str] = []

    def _check(name, ok):
        checks.append(name)
        if not bool(ok):
            violations.append(name)

    if call_prices is not None:
        C = np.asarray(call_prices, dtype=float)[order]
        _check("call_lower_bound C >= max(0, S e^-qT - K e^-rT)",
               np.all(C >= np.maximum(S * df_q - K * df_r, 0.0) - tol))
        _check("call_upper_bound C <= S e^-qT", np.all(C <= S * df_q + tol))
        if K.size >= 2:
            dCdK = np.diff(C) / np.diff(K)
            _check("call_monotone_decreasing_in_K", np.all(dCdK <= tol))
            _check("call_strike_slope >= -e^-rT", np.all(dCdK >= -df_r - tol))
        if K.size >= 3:
            second = np.diff(C, 2)
            _check("call_convex_in_K (no butterfly arb)", np.all(second >= -tol))
    if put_prices is not None:
        P = np.asarray(put_prices, dtype=float)[order]
        _check("put_lower_bound P >= max(0, K e^-rT - S e^-qT)",
               np.all(P >= np.maximum(K * df_r - S * df_q, 0.0) - tol))
        _check("put_upper_bound P <= K e^-rT", np.all(P <= K * df_r + tol))
        if K.size >= 2:
            dPdK = np.diff(P) / np.diff(K)
            _check("put_monotone_increasing_in_K", np.all(dPdK >= -tol))
            _check("put_strike_slope <= e^-rT", np.all(dPdK <= df_r + tol))
        if K.size >= 3:
            _check("put_convex_in_K", np.all(np.diff(P, 2) >= -tol))
    if call_prices is not None and put_prices is not None:
        C = np.asarray(call_prices, dtype=float)[order]
        P = np.asarray(put_prices, dtype=float)[order]
        parity = C - P - (S * df_q - K * df_r)
        _check("european_put_call_parity", np.all(np.abs(parity) <= max(tol, 1e-6 * S)))

    return {"passed": not violations, "violations": violations, "checks_run": checks}
