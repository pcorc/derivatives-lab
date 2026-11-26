"""Law-pricer performance (contract §4.4 "performance" row; Appendix A "perf" is Measured, not a golden).

1000 strikes per law at M0 in ≤ 1 s (Normal measured 40 ms by the readers; the library: Normal ≈ 0.1 s,
Laplace closed form ≈ 2 ms, Laplace / truncated t by quadrature ≈ 0.25 s), the mixture in ≤ 4 s (≈ 1.2 s:
N ≈ 29 components per node). Generous guards, best of two runs (concurrent load); the measured times are
recorded in the assertion messages.

Sources: Phase 6 interface contract §4.4, §13.4 ("performance tests assert generous guards and record measured
times"), Appendix A "perf".
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from dlab.distributions.laws import Laplace, Normal, PoissonNormalMixture, TruncatedStudentT
from dlab.distributions.pricing import law_price
from dlab.distributions.smile import law_smile

K = np.linspace(50.0, 200.0, 1000)
CASES = [(Normal(), "auto", 1.0), (Laplace(), "auto", 1.0), (Laplace(), "quad", 1.0),
         (TruncatedStudentT(nu=4.0), "auto", 1.0), (TruncatedStudentT(nu=2.05), "auto", 1.0),
         (PoissonNormalMixture.from_merton(1.0, -0.05, 0.1, 0.2, 0.5), "auto", 4.0)]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _best(fn, n=2):
    best = float("inf")
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


@pytest.mark.performance
@pytest.mark.parametrize("case", CASES, ids=lambda c: f"{c[0].name}-{c[1]}")
def test_1000_strikes_per_law(case):
    law, method, guard = case
    sec = _best(lambda: law_price(100.0, K, 0.5, 0.03, 0.2, 0.01, "call", law=law, method=method))
    assert sec <= guard, f"{law.name} ({method}): 1000 strikes took {sec:.3f} s (guard {guard} s)"


@pytest.mark.performance
def test_greeks_and_smile_cost_stay_bounded():
    """With Greeks (θ, ρ, ε analytic from the masses on the price nodes since the R2-DIST-2 fix; before it, 12
    extra price evaluations) and a 1000-strike smile. Best of two like the other cases (R2-DIST-4: a single
    timed run took 5.2 s under concurrent load against 0.55-0.78 s alone)."""
    law = TruncatedStudentT(nu=4.0)
    sec_g = _best(lambda: law_price(100.0, K[::4], 0.5, 0.03, 0.2, 0.01, law=law, greeks=True))
    sec_s = _best(lambda: law_smile(law, 100.0, K, 0.5, 0.03, 0.2, 0.01))
    assert sec_g <= 3.0, f"250 strikes with Greeks took {sec_g:.3f} s"
    assert sec_s <= 2.0, f"1000-strike smile took {sec_s:.3f} s"
