"""Independent oracle: value of a two-step flat-trigger exercise strategy by finite differences.

Third route to the Bjerksund & Stensland (2002) strategy value, sharing nothing with the closed
form (no phi / psi, no bivariate normal): the Black-Scholes PDE in x = ln S,

    dV/dtau = (sigma^2/2) V_xx + (b - sigma^2/2) V_x - r V,   tau = T - t,

on x in [x_min, ln I_hi] with V(tau = 0) = max(e^x - K, 0) for a call, Dirichlet V = 0 at x_min and
V = e^x - K on and above the trigger in force: I1 for t in [t1, T] (tau <= T - t1) and I2 for t in
[0, t1]. Crank-Nicolson with Rannacher start-up (four implicit half steps); the grid is chosen so
that ln I1, ln I2 and the switch time T - t1 fall exactly on nodes, so both barriers are exact and
the scheme is second order. Puts by the put-call transformation P(S, K, T, r, q) = C(K, S, T, q, r)
with the put triggers mapped back to call triggers K S / S**.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_banded


def call_strategy(S, K, T, r, q, sigma, I1, I2, t1, nx_gap=40, n_t=1200, width=8.0, dx_max=None):
    """Call value of "exercise at the first hit of I2 on [0, t1], of I1 on [t1, T]"
    (K <= I1 <= I2, S < I2). At least ``nx_gap`` nodes span [ln I1, ln I2] and the step in x is
    at most ``dx_max`` (default min(0.004, sigma sqrt(T)/200): at low vol the solution bends
    sharply below the trigger, and 0.004 alone leaves a 7e-4 error at sigma sqrt(T) = 0.21);
    ``n_t`` time steps."""
    l1, l2 = math.log(I1), math.log(I2)
    if dx_max is None:
        dx_max = min(0.004, sigma * math.sqrt(T) / 200.0)
    x_lo = min(math.log(S), math.log(K)) - width * sigma * math.sqrt(T) - 0.5
    dx = (l2 - l1) / nx_gap if l2 > l1 else dx_max
    dx = min(dx, dx_max)
    if l2 > l1:
        dx = (l2 - l1) / math.ceil((l2 - l1) / dx)
    n_below = math.ceil((l2 - x_lo) / dx)
    x = l2 - dx * np.arange(n_below, -1, -1)          # x[-1] = ln I2 exactly
    i1 = int(round((l1 - x[0]) / dx))                  # node of ln I1
    mu = r - q - 0.5 * sigma * sigma
    a = 0.5 * sigma * sigma / dx**2
    lo, di, up = a - mu / (2 * dx), -2 * a - r, a + mu / (2 * dx)
    n = x.size
    payoff = np.exp(x) - K
    v = np.maximum(payoff, 0.0)
    tau_switch = T - t1
    n1 = max(4, int(round(n_t * tau_switch / T)))      # steps in tau over [0, T - t1]
    n2 = max(4, n_t - n1)
    taus = np.concatenate([np.linspace(0.0, tau_switch, n1 + 1),
                           np.linspace(tau_switch, T, n2 + 1)[1:]])
    for k in range(taus.size - 1):
        dt = taus[k + 1] - taus[k]
        theta = 1.0 if k < 4 or k == n1 or k == n1 + 1 else 0.5   # Rannacher at both kinks
        top = i1 if taus[k + 1] <= tau_switch * (1 + 1e-14) else n - 1
        lv = np.zeros(n)
        lv[1:-1] = lo * v[:-2] + di * v[1:-1] + up * v[2:]
        rhs = v + (1.0 - theta) * dt * lv
        ab = np.zeros((3, n))
        ab[0, 2:] = -theta * dt * up
        ab[1, 1:-1] = 1.0 - theta * dt * di
        ab[2, :-2] = -theta * dt * lo
        ab[1, 0], ab[0, 1], rhs[0] = 1.0, 0.0, 0.0
        ab[1, top:] = 1.0
        ab[0, top + 1:] = 0.0
        ab[2, top - 1:] = 0.0
        rhs[top:] = payoff[top:]
        v = solve_banded((1, 1), ab, rhs)
    return float(np.interp(math.log(S), x, v))
