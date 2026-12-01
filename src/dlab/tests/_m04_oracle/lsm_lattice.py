"""Independent CRR lattice for American and Bermudan vanilla options (test oracle for ``dlab.models.lsm``).

Plain numpy backward induction written for the M04 LSM tests; it imports nothing from dlab. Cox, Ross and
Rubinstein (1979): u = e^{sigma sqrt(dt)}, d = 1/u, p = (e^{(r - q) dt} - d)/(u - d). ``exercise_every``
controls the exercise dates: 1 = every lattice step (American as steps -> inf), m > 1 = only every m-th step
(a Bermudan with steps/m dates t_j = j m dt, j = 1 .. steps/m; t = 0 is not an exercise date), 0 = never
(European).
"""
from __future__ import annotations

import math

import numpy as np


def crr_price(S, K, T, r, sigma, q=0.0, right="put", steps=2000, exercise_every=1):
    """CRR price; see the module docstring for ``exercise_every``."""
    if exercise_every and steps % exercise_every:
        raise ValueError("steps must be a multiple of exercise_every")
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError("CRR probability outside (0, 1)")
    disc = math.exp(-r * dt)
    w = 1.0 if right == "call" else -1.0
    j = np.arange(steps + 1)
    v = np.maximum(w * (S * u ** (2 * j - steps) - K), 0.0)
    for n in range(steps - 1, -1, -1):
        v = disc * (p * v[1:] + (1.0 - p) * v[:-1])
        if exercise_every and n > 0 and n % exercise_every == 0:
            jj = np.arange(n + 1)
            v = np.maximum(v, w * (S * u ** (2 * jj - n) - K))
    return float(v[0])


def bermudan_price(S, K, T, r, sigma, q=0.0, right="put", n_dates=50, per_date=100):
    """Bermudan with ``n_dates`` equally spaced exercise dates (the last at T), ``per_date`` lattice steps
    between dates. Richardson-free; per_date = 100 puts the lattice error near 1e-3 for the LS Table 1 cells."""
    return crr_price(S, K, T, r, sigma, q, right, steps=n_dates * per_date, exercise_every=per_date)


def american_price(S, K, T, r, sigma, q=0.0, right="put", steps=5000):
    """American (exercise at every step), averaged over steps and steps + 1 to damp the CRR odd-even
    oscillation."""
    return 0.5 * (crr_price(S, K, T, r, sigma, q, right, steps, 1)
                  + crr_price(S, K, T, r, sigma, q, right, steps + 1, 1))
