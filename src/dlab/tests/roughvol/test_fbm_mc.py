"""Monte Carlo checks of the exact fGn samplers (Phase 6 contract §7.2 G04; spec §6.4 validation; gate G6).

Every cell uses an independent seed from ``independent_seeds`` and a Bonferroni z over the cells of its test
(``bonferroni_z`` / ``assert_mc_within``), never a fixed 2- or 3-SE band over many cells. Targets are closed forms
from ``dlab.tests._p6_oracle.roughvol`` (γ(k), ρ(1), K_q) computed in the test.

Sources: SPEC_ROUGH_VOLATILITY §3.1 (E1, E15), §6.4 (validation: sample autocovariance vs E15, lag-1 correlation,
E1 moment scaling), §9.1 test_fbm; catalog RV.C01; Phase 6 contract §7.2 G04, §13.4 (Monte Carlo tests).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg, stats

from dlab.roughvol import fbm
from dlab.tests._helpers import assert_mc_within, independent_seeds
from dlab.tests._p6_oracle import roughvol as O


def test_G04_sample_autocovariance_lags_0_to_3():
    """400 paths × 2000 at H .14: the path-averaged γ̂(k) (known zero mean) within z_B(4, .01) of γ(k)."""
    (g,) = independent_seeds(1, base=6001)
    x = fbm.simulate_fgn(2000, 0.14, n_paths=400, seed=g).increments
    lags = np.arange(4)
    per_path = np.array([[np.mean(x[i, : x.shape[1] - k] * x[i, k:]) for k in lags] for i in range(x.shape[0])])
    est = per_path.mean(axis=0)
    se = per_path.std(axis=0, ddof=1) / np.sqrt(per_path.shape[0])
    assert_mc_within(est, se, O.fgn_autocov(lags, 0.14), n_tests=4, alpha=0.01, label="gamma(0..3)")


def _bartlett_var_rho1(H: float, n: int, kmax: int = 200_000) -> float:
    """Bartlett's large-sample variance of ρ̂(1) for a Gaussian process with autocorrelations ρ(k):
    (1/n) Σ_{k≥1} (ρ(k+1) + ρ(k−1) − 2ρ(1)ρ(k))² (in-test numpy, true ρ from the oracle)."""
    k = np.arange(1, kmax + 1)
    rho = O.fgn_autocov(np.arange(0, kmax + 2), H)
    terms = rho[k + 1] + rho[k - 1] - 2.0 * rho[1] * rho[k]
    return float(np.sum(terms**2) / n)


def test_G04_lag1_correlation_on_a_long_path():
    """ρ̂(1) on one path of n 2e5 at H .14 within 4·SE of ρ(1) = 2^{2H−1} − 1 = −0.39290 (SE by Bartlett)."""
    (g,) = independent_seeds(1, base=6002)
    n = 200_000
    x = fbm.simulate_fgn(n, 0.14, seed=g).increments[0]
    rho_hat = float(np.sum(x[:-1] * x[1:]) / np.sum(x * x))
    se = np.sqrt(_bartlett_var_rho1(0.14, n))
    truth = O.fgn_rho1(0.14)
    assert abs(rho_hat - truth) <= 4.0 * se, (rho_hat, truth, se)


@pytest.mark.parametrize("method", ["davies_harte", "cholesky"])
def test_G04_sample_covariance_matrix_of_each_method(method):
    """n 16, 20000 paths: every entry of the sample covariance within z_B(136·2, .01)·SE of the Toeplitz E15 matrix,
    SE = √((γ_ii γ_jj + γ_ij²)/N) (zero-mean Gaussian); both methods are tested with one Bonferroni family."""
    (g,) = independent_seeds(1, base=6003 if method == "davies_harte" else 6004)
    n, N = 16, 20000
    x = fbm.simulate_fgn(n, 0.14, n_paths=N, method=method, seed=g).increments
    S = x.T @ x / N
    G = linalg.toeplitz(O.fgn_autocov(np.arange(n), 0.14))
    iu = np.triu_indices(n)
    se = np.sqrt((np.outer(np.diag(G), np.diag(G)) + G**2) / N)[iu]
    assert_mc_within(S[iu], se, G[iu], n_tests=2 * iu[0].size, alpha=0.01, label=f"{method} covariance")


def test_G04_n_equals_one_is_normal_with_variance_h_to_2H():
    (g,) = independent_seeds(1, base=6005)
    N, h, H = 20000, 0.25, 0.3
    x = fbm.simulate_fgn(1, H, n_paths=N, h=h, seed=g).increments[:, 0]
    v = h ** (2 * H)
    assert_mc_within(np.mean(x * x), v * np.sqrt(2.0 / N), v, n_tests=2, alpha=0.01, label="Var")
    p = stats.kstest(x / np.sqrt(v), "norm").pvalue
    assert p > 0.01 / 2, p


def test_E1_moment_scaling_q_1_2_3():
    """E1: E|W_{t+Δ} − W_t|^q = K_q Δ^{qH} for q ∈ {1, 2, 3}, Δ ∈ {1, 10} (H .14, 200 paths × 2000; per-path
    means are independent, SE across paths; Bonferroni over the 6 cells)."""
    (g,) = independent_seeds(1, base=6006)
    H = 0.14
    W = fbm.simulate_fgn(2000, H, n_paths=200, seed=g).levels
    est, se, truth = [], [], []
    for q in (1.0, 2.0, 3.0):
        for D in (1, 10):
            per_path = np.mean(np.abs(W[:, D:] - W[:, :-D]) ** q, axis=1)
            est.append(per_path.mean())
            se.append(per_path.std(ddof=1) / np.sqrt(per_path.size))
            truth.append(O.K_q(q) * D ** (q * H))
    assert_mc_within(est, se, truth, n_tests=6, alpha=0.01, label="E1")
