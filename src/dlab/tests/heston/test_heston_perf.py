"""Performance guards of ``heston.price_grid`` (contract §4.2 "performance"; Phase 6 deferral "Heston surface
performance"). Generous guards on a loaded laptop: 241 spots x 1 strike x 1 tau < 0.2 s (prices) and < 1.0 s
(greeks); the price-only case also as a ratio <= 0.25 x the 241-call scalar loop measured in the same test.
Each guard takes the best of three runs (timing noise only ever adds time).
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams

P = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.03)
S = np.linspace(70.0, 140.0, 241)
ARGS = (100.0, 0.5, 0.03, 0.01)


def _best(fn, n=3):
    best = float("inf")
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


@pytest.mark.performance
def test_241_spots_prices_under_0p2_s_and_ratio_to_scalar_loop():
    K, T, r, q = ARGS
    heston.price_grid(S, K, T, r, q, params=P)                       # warm-up
    t_grid = _best(lambda: heston.price_grid(S, K, T, r, q, params=P))
    kw = P.as_kwargs()
    t_loop = _best(lambda: [heston.price(float(s), K, T, r, q, **kw) for s in S], n=1)
    assert t_grid < 0.2, t_grid
    assert t_grid <= 0.25 * t_loop, (t_grid, t_loop)


@pytest.mark.performance
def test_241_spots_with_greeks_under_1_s():
    K, T, r, q = ARGS
    heston.price_grid(S, K, T, r, q, params=P, greeks=True)
    t = _best(lambda: heston.price_grid(S, K, T, r, q, params=P, greeks=True))
    assert t < 1.0, t
