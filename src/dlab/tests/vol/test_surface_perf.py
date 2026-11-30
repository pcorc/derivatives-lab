"""``dlab.vol.surface``: build-time guard (Phase 7 contract §2.2 row "performance").

5 expiries x 11 strikes (both rights) build in < 0.5 s (generous guard; the IV inversion is ~2 us per
option). Machine-load sensitive: a failure that passes when re-run alone is a flake.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from dlab.data.synthetic import bs_chain
from dlab.vol.surface import build_surface


@pytest.mark.performance
def test_build_5x11_under_half_a_second():
    S = 100.0
    K = np.round(S * np.exp(np.linspace(-0.25, 0.25, 11)), 2)
    snap = bs_chain(S, 0.04, 0.015, lambda K_, t: 0.2 - 0.1 * np.log(K_ / S) + 0.0 * t,
                    [0.1, 0.25, 0.5, 1.0, 2.0], K)
    build_surface(snap)                                # warm-up (imports, first-call costs)
    best = min(_timed(snap) for _ in range(3))
    assert best < 0.5, f"build took {best:.3f} s"


def _timed(snap):
    t0 = time.perf_counter()
    surf = build_surface(snap)
    dt = time.perf_counter() - t0
    assert all(s.status == "ok" for s in surf.slices)
    return dt
