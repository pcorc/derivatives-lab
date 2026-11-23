"""Shared validation helpers — the tolerance policy of IMPLEMENTATION_PLAN.md §5.

Rules encoded here:
- never exact float equality: every comparison is |a - e| <= atol + rtol*|e|;
- Monte Carlo checks use a z-threshold that is Bonferroni-adjusted for the number
  of cells tested together (a 3-sigma band over 100 cells fails ~24% of runs);
- convergence is asserted as an order (log-log slope), not a one-sided bias;
- every stochastic cell gets an independent, reproducible seed.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

BASE_SEED = 20261122


def assert_close(actual, expected, *, atol: float = 0.0, rtol: float = 0.0, label: str = "") -> None:
    """Elementwise |actual - expected| <= atol + rtol*|expected|; NaN always fails."""
    if atol <= 0.0 and rtol <= 0.0:
        raise ValueError("assert_close needs a positive atol and/or rtol (no exact equality)")
    a, e = np.broadcast_arrays(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float))
    err = np.abs(a - e)
    tol = atol + rtol * np.abs(e)
    bad = ~(err <= tol)  # NaN-safe: comparisons with NaN are False
    if np.any(bad):
        idx = np.flatnonzero(bad.ravel())
        i = int(idx[0])
        raise AssertionError(
            f"{label or 'assert_close'}: {idx.size}/{a.size} element(s) out of tolerance; "
            f"first at flat index {i}: actual={a.ravel()[i]!r} expected={e.ravel()[i]!r} "
            f"|err|={err.ravel()[i]:.3e} tol={tol.ravel()[i]:.3e} (atol={atol}, rtol={rtol})"
        )


def bonferroni_z(n_tests: int = 1, alpha: float = 0.01) -> float:
    """Two-sided z threshold with family-wise error rate alpha over n_tests cells."""
    if n_tests < 1:
        raise ValueError("n_tests must be >= 1")
    return float(norm.ppf(1.0 - alpha / (2.0 * n_tests)))


def assert_mc_within(estimate, stderr, truth, *, n_tests: int = 1, alpha: float = 0.01,
                     abs_floor: float = 0.0, label: str = "") -> None:
    """MC estimate(s) agree with truth within a Bonferroni-adjusted z band.

    ``abs_floor`` adds a deterministic error budget (e.g. a known discretization
    bias) in quadrature with the standard error; it must be justified where used.
    """
    est, se, tr = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (estimate, stderr, truth)))
    scale = np.sqrt(se**2 + abs_floor**2)
    if np.any(scale <= 0):
        raise ValueError("stderr (or abs_floor) must be positive")
    z = np.abs(est - tr) / scale
    zmax = bonferroni_z(max(n_tests, est.size), alpha)
    if not np.all(z <= zmax):
        i = int(np.argmax(np.where(np.isnan(z), np.inf, z)))
        raise AssertionError(
            f"{label or 'assert_mc_within'}: max |z|={z.ravel()[i]:.2f} > {zmax:.2f} "
            f"(estimate={est.ravel()[i]!r}, truth={tr.ravel()[i]!r}, se={se.ravel()[i]:.3e})"
        )


def loglog_slope(h, err) -> float:
    """Least-squares slope of log|err| on log h — the empirical convergence order."""
    h = np.asarray(h, dtype=float)
    err = np.abs(np.asarray(err, dtype=float))
    if np.any(h <= 0) or np.any(err <= 0):
        raise ValueError("loglog_slope needs positive step sizes and nonzero errors")
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


def independent_seeds(n: int, base: int = BASE_SEED) -> list[np.random.Generator]:
    """n statistically independent, reproducible generators (one per MC test cell)."""
    return [np.random.default_rng(s) for s in np.random.SeedSequence(base).spawn(n)]
