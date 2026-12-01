"""Independent oracle: one step of the log-space theta-scheme American LCP, built densely.

Written from the equations only (Black-Scholes PDE in x = ln S, tau = T - t, central
differences, theta weighting), without importing the finite-difference engine:

  dV/dtau = 1/2 sigma^2 V_xx + nu V_x - r V,   nu = r - q - sigma^2 / 2,
  (A V)_i = a V_{i-1} + b V_i + c V_{i+1},
  a = sigma^2/(2 dx^2) - nu/(2 dx),  b = -sigma^2/dx^2 - r,  c = sigma^2/(2 dx^2) + nu/(2 dx),
  (I - th dt A) V^{n+1} = (I + (1 - th) dt A) V^n   on the interior nodes,
with the wall values V^{n+1}_0, V^{n+1}_{N-1} known (Dirichlet). The American step is the
linear complementarity problem (LCP)

  M v >= f,   v >= g,   (M v - f)'(v - g) = 0,     M = I - th dt A (interior block),

with f the right-hand side after moving the known new wall values across. Its natural-map
residual max_i |min((M v - f)_i, (v - g)_i)| is zero exactly at the LCP solution, which is
unique because M is a P-matrix (strictly diagonally dominant with positive diagonal when the
cell Peclet number is <= 1).

The deterministic (sigma -> 0) American put wall used by the tests is written here too: for
q = 0 and r > 0 the value of exercising at t in [0, tau] is e^{-r t} (K - S e^{r t})^+ =
(K e^{-r t} - S)^+, decreasing in t, so the optimal value is (K - S)^+ (exercise now).
"""
from __future__ import annotations

import numpy as np


def theta_weights(dx: float, r: float, q: float, sigma: float) -> tuple[float, float, float]:
    """Central-difference weights (a, b, c) of the generator A in x = ln S."""
    nu = r - q - 0.5 * sigma**2
    a = 0.5 * sigma**2 / dx**2 - nu / (2.0 * dx)
    b = -(sigma**2) / dx**2 - r
    c = 0.5 * sigma**2 / dx**2 + nu / (2.0 * dx)
    return a, b, c


def lcp_step(v_prev: np.ndarray, wall_lo: float, wall_hi: float, dx: float, dt: float,
             r: float, q: float, sigma: float, th: float):
    """Dense (M, f) of one theta step from the full previous slice ``v_prev`` (walls included)
    to the new interior, given the new wall values. M is (n_int, n_int)."""
    v_prev = np.asarray(v_prev, dtype=float)
    n_int = v_prev.size - 2
    a, b, c = theta_weights(dx, r, q, sigma)
    A = (np.diag(np.full(n_int, b)) + np.diag(np.full(n_int - 1, a), -1)
         + np.diag(np.full(n_int - 1, c), 1))
    M = np.eye(n_int) - th * dt * A
    Av = a * v_prev[:-2] + b * v_prev[1:-1] + c * v_prev[2:]   # explicit side, walls included
    f = v_prev[1:-1] + (1.0 - th) * dt * Av
    f[0] += th * dt * a * wall_lo
    f[-1] += th * dt * c * wall_hi
    return M, f


def natural_residual(M: np.ndarray, f: np.ndarray, v: np.ndarray, g: np.ndarray) -> float:
    """max_i |min((M v - f)_i, (v - g)_i)|: zero iff v solves the LCP."""
    w = M @ v - f
    return float(np.max(np.abs(np.minimum(w, v - g))))


def complementarity(M: np.ndarray, f: np.ndarray, v: np.ndarray, g: np.ndarray):
    """(min (M v - f), min (v - g), max |(M v - f)_i (v - g)_i|): feasibility and
    complementarity of a candidate LCP solution, each separately."""
    w = M @ v - f
    return float(np.min(w)), float(np.min(v - g)), float(np.max(np.abs(w * (v - g))))
