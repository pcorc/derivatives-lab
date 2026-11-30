"""Regression (review R2-3): ``n_factors(rescale_bulk=True)`` on a short panel (T < N).

``corr_pca`` returns min(N, T) eigenvalues; the N − T structural zero eigenvalues of the correlation matrix must
enter the bulk mean, or σ̂² estimates q·σ² instead of σ² (the non-zero MP eigenvalues average σ²·N/T). Expected
values are independent of the code under test: all N eigenvalues of ``numpy.corrcoef`` by ``numpy.linalg.eigvalsh``
(trace C = N), bulk mean over the N − k0 smallest, with k0 the plain-edge count computed here from
λ+ = (1 + √(N/T))².

Sources: Phase 8 contract §0.3 SA4; ERRATA MS-40.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.statarb.factors import corr_pca, n_factors
from dlab.tests._helpers import assert_close


def _expected_sigma2(R):
    T, N = R.shape
    lam = np.sort(np.linalg.eigvalsh(np.corrcoef(R, rowvar=False)))[::-1]
    lam = np.where(lam < 0.0, 0.0, lam)
    k0 = int(np.count_nonzero(lam > (1.0 + np.sqrt(N / T)) ** 2))
    return float(lam[k0:].mean()), k0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_pure_noise_short_panel_bulk_sigma2(seed):
    R = np.random.default_rng(seed).standard_normal((100, 200))
    pc = corr_pca(R)
    c = n_factors(pc.eigenvalues, 100, n_assets=200, rescale_bulk=True)
    s2, k0 = _expected_sigma2(R)
    assert c.k_plain == k0
    assert_close(c.sigma2, s2, rtol=1e-10)
    assert abs(c.sigma2 - 1.0) < 0.05          # pure noise: σ² = 1 (was 2.0 = q before the fix)


def test_planted_factor_short_panel_not_lost():
    """One planted factor (loading .22, N 200, T 100): the rescaled count must not lose it relative to the
    plain edge (before the fix 12/20 seeds kept k = 1 against 20/20 for the plain edge)."""
    hits = 0
    for seed in range(20):
        rng = np.random.default_rng(seed)
        f = rng.standard_normal((100, 1))
        R = 0.22 * f + rng.standard_normal((100, 200))
        pc = corr_pca(R)
        c = n_factors(pc.eigenvalues, 100, n_assets=200, rescale_bulk=True)
        s2, _ = _expected_sigma2(R)
        assert_close(c.sigma2, s2, rtol=1e-10)
        hits += c.k >= 1
    assert hits == 20


def test_full_spectrum_supplied_is_not_double_counted():
    """All N eigenvalues supplied (T < N, eigvalsh of C): no extra zeros are added."""
    R = np.random.default_rng(5).standard_normal((100, 200))
    lam = np.clip(np.linalg.eigvalsh(np.corrcoef(R, rowvar=False)), 0.0, None)
    c = n_factors(lam, 100, n_assets=200, rescale_bulk=True)
    s2, _ = _expected_sigma2(R)
    assert_close(c.sigma2, s2, rtol=1e-10)
