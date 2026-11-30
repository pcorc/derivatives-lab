"""``statarb.factors.n_factors`` (Phase 8 contract §0.3 SA4, §6.1, §6.2 SA-G3, SA-G4; ERRATA MS-40).

Goldens: the oracle ``mp_count`` (plain edge, one-step bulk rescaling, cap min(N, T − 1)) on hand spectra and on
the planted panels; Monte Carlo counts (exact, on the oracle's planted fixtures): plain edge k = 3 on the
heterogeneous 3-factor model, N 100, T 500, seeds 1000..1019 (20/20, non-slow) and 1000..1199 (200/200, ``slow``);
homogeneous share .4 → 3 (10 seeds non-slow; 60 ``slow``); bulk rescaling over-counts (6–9); the pure-noise false
positive rate is reported (``slow``; oracle 34/400), not asserted tightly.

Sources: Phase 8 interface contract §0.3 SA4, §6.1, §6.2 SA-G3, SA-G4, SA-G18; ERRATA MS-40.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.statarb.factors import FactorCount, corr_pca, n_factors
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O

G4 = O.GOLDENS["SA-G4"].values


def test_hand_spectrum_plain_and_rescaled():
    lam = np.array([5.0, 3.0, 2.2, 2.0, 1.0, 0.5])
    c = n_factors(lam, 500, n_assets=100)
    ref = O.mp_count(lam, 500, n_assets=100)
    assert isinstance(c, FactorCount) and c.k == ref["k"] == 3 and c.k_plain == 3
    assert_close(c.q, 0.2, rtol=1e-15)
    assert_close((c.lambda_minus, c.lambda_plus), (ref["lambda_minus"], ref["lambda_plus"]), rtol=1e-15)
    assert_close(c.margins, ref["margins"], rtol=1e-15, atol=1e-15)
    assert c.rule == "mp" and c.rescaled_bulk is False and c.cap == 100
    assert_close(c.sigma2, 1.0, rtol=1e-15)
    r = n_factors(lam, 500, n_assets=100, rescale_bulk=True)
    rr = O.mp_count(lam, 500, n_assets=100, rescale_bulk=True)
    assert r.k == rr["k"] == 2 and r.k_plain == 3
    assert_close(r.sigma2, rr["sigma2"], rtol=1e-15)
    assert_close(r.lambda_plus, rr["lambda_plus"], rtol=1e-14)


def test_k_zero_is_valid_and_order_does_not_matter():
    assert n_factors(np.array([1.0, 0.9]), 500, n_assets=100).k == 0
    lam = np.array([0.5, 5.0, 2.2, 1.0])
    assert n_factors(lam, 500, n_assets=100).k == 2
    assert_close(n_factors(lam, 500, n_assets=100).margins[0], 5.0 - O.mp_edges(0.2)[1], rtol=1e-15)


def test_t_less_than_n_uses_n_assets_and_caps():
    c = n_factors(np.full(5, 100.0), 5, n_assets=50)
    ref = O.mp_count(np.full(5, 100.0), 5, n_assets=50)
    assert_close(c.q, 10.0, rtol=1e-15)
    assert c.k == ref["k"] == 4 == c.cap
    with pytest.raises(ValueError, match="n_assets"):
        n_factors(np.ones(6), 500, n_assets=5)


def test_threshold_rule():
    lam = np.array([5.0, 3.0, 2.2, 2.0, 1.0])
    c = n_factors(lam, 500, n_assets=100, rule="threshold", threshold=2.1)
    assert c.k == 3 and c.rule == "threshold"
    assert_close(c.margins, lam - 2.1, rtol=1e-15, atol=1e-15)
    with pytest.raises(ValueError, match="threshold"):
        n_factors(lam, 500, n_assets=100, rule="threshold")
    with pytest.raises(ValueError, match="threshold"):
        n_factors(lam, 500, n_assets=100, threshold=2.0)


def _count(gen, seeds, **kw) -> dict[int, int]:
    out: dict[int, int] = {}
    for s in seeds:
        p = corr_pca(gen(s))
        k = n_factors(p.eigenvalues, p.n_obs, n_assets=p.n_assets, **kw).k
        out[k] = out.get(k, 0) + 1
    return out


def test_sa_g4_planted_count_fast():
    c = _count(lambda s: O.planted_factor_returns(500, 100, 3, 0.6, s)[0], range(1000, 1020))
    assert c == {3: G4["planted_k3_fast"]}


def test_sa_g4_homogeneous_and_bulk_rescaling_fast():
    assert _count(lambda s: O.planted_homogeneous(500, 100, 3, 0.4, s)[0], range(3000, 3010)) == {3: 10}
    c = _count(lambda s: O.planted_factor_returns(500, 100, 3, 0.6, s)[0], range(3000, 3010), rescale_bulk=True)
    assert set(c) <= {6, 7, 8, 9} and sum(c.values()) == 10


def test_wiring_counts_equal_the_oracle_on_one_panel():
    R = O.planted_factor_returns(500, 100, 3, 0.6, 1234)[0]
    p = corr_pca(R)
    for kw in ({}, {"rescale_bulk": True}):
        c = n_factors(p.eigenvalues, 500, n_assets=100, **kw)
        ref = O.mp_count(O.corr_pca(R)["eigenvalues"], 500, n_assets=100, **kw)
        assert c.k == ref["k"]
        assert_close(c.sigma2, ref["sigma2"], rtol=1e-12)


@pytest.mark.slow
def test_sa_g4_planted_count_200_seeds():
    c = _count(lambda s: O.planted_factor_returns(500, 100, 3, 0.6, s)[0], range(1000, 1200))
    assert c == {3: G4["planted_k3_slow"]}


@pytest.mark.slow
def test_sa_g4_sixty_seed_ms40_counts():
    assert _count(lambda s: O.planted_homogeneous(500, 100, 3, 0.4, s)[0], range(3000, 3060)) == {3: G4["homog_k3"]}
    het = lambda s: O.planted_factor_returns(500, 100, 3, 0.6, s)[0]          # noqa: E731
    assert _count(het, range(3000, 3060)) == {3: G4["het_plain_k3"]}
    assert _count(het, range(3000, 3060), rescale_bulk=True) == dict(G4["het_bulk_counts"])


@pytest.mark.slow
def test_pure_noise_false_positive_rate_is_reported():
    c = _count(lambda s: O.pure_noise(500, 100, s), range(5000, 5400))
    fp = sum(v for k, v in c.items() if k >= 1)
    print(f"MP plain edge false positives on pure noise (N 100, T 500): {fp}/400 (oracle 34/400)")
    assert fp / 400 < 0.25                                     # reported; only a loose sanity bound
    assert c == dict(G4["noise_counts"])                       # identical arithmetic on the same panels


def test_input_policy():
    lam = np.array([3.0, 1.0])
    with pytest.raises(ValueError, match="rule"):
        n_factors(lam, 500, n_assets=100, rule="laloux")
    with pytest.raises(ValueError, match="n_obs"):
        n_factors(lam, 1, n_assets=100)
    with pytest.raises(ValueError, match="n_obs"):
        n_factors(lam, 500.0, n_assets=100)
    with pytest.raises(ValueError, match="n_assets"):
        n_factors(lam, 500, n_assets=True)
    with pytest.raises(ValueError, match="eigenvalues"):
        n_factors(np.array([3.0, np.inf]), 500, n_assets=100)
    with pytest.raises(ValueError, match="eigenvalues"):
        n_factors(np.array([True, False]), 500, n_assets=100)
    with pytest.raises(ValueError, match="sigma2"):
        n_factors(lam, 500, n_assets=100, sigma2=-1.0)
    with pytest.raises(ValueError, match="rescale_bulk"):
        n_factors(lam, 500, n_assets=100, rescale_bulk=1)
    assert math.isfinite(n_factors(lam, 500, n_assets=100).lambda_plus)
