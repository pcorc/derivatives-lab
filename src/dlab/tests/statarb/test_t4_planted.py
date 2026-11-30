"""T4 synthetic recovery for the statarb pipeline (Phase 8 contract §6.2 SA-G16; plan §5 tier T4; ERRATA MS-39).

* OU recovery: an exact OU path (n 20000, κ 25.2, m .02, σ .5, seed 20261129, ``_p8_oracle.statarb.
  simulate_ou_exact``) fitted by ``ou_from_ar1``: b̂ within 4 SE of e^{−κ dt} (observed z 0.63; the oracle's stored
  value), κ̂, m̂ and σ̂ near the truth.
* Window-60 bias (MS-39): the library's ``ou_from_ar1`` slope on the oracle's simulated windows (same stream
  layout as ``ar1_window_bias_mc``) equals the oracle MC (same stream) and, independently, lies within 25% of
  Kendall's −(1 + 3b)/n plus 4 MC SE (reps 1500 non-slow; 4000 ``slow``); κ̂ biased up.
* End-to-end planted pipeline: on a planted 3-factor panel whose idiosyncratic parts are OU, ``corr_pca`` →
  ``n_factors`` (k = 3) → ``eigenportfolios`` → ``factor_residuals`` → ``ou_from_ar1`` on the cumulated residual of
  each name recovers κ within a loose band (reported), and ``rolling_s_score`` runs on it.

Sources: Phase 8 interface contract §6.2 SA-G16 (T4), SA-G4; IMPLEMENTATION_PLAN §5 (tier T4); ERRATA MS-39, MC15.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.statarb.cointegration import ou_from_ar1, rolling_s_score
from dlab.statarb.factors import corr_pca, eigenportfolios, factor_residuals, factor_returns, n_factors
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O

G16 = O.GOLDENS["SA-G16"].values


def test_sa_g16_ou_recovery_within_4_se():
    X = O.simulate_ou_exact(20000, 25.2, 0.02, 0.5, 20261129)
    f = ou_from_ar1(X)
    b = math.exp(-25.2 / 252)
    se = math.sqrt((1 - b * b) / X.size)
    z = (f.b - b) / se
    assert abs(z) < 4.0
    assert_close((f.b, z), (G16["recovery_b"], G16["recovery_z"]), rtol=1e-9, label="vs oracle fit")
    assert abs(f.kappa - 25.2) < 4.0 * se / b * 252             # delta method on κ = −ln b / dt
    assert abs(f.m - 0.02) < 0.05 and abs(f.sigma - 0.5) < 0.02


def _windows(kappa: float, W: int, reps: int, seed: int, scale: float = 0.3, dt: float = 1 / 252):
    """The oracle's stream layout (``ar1_window_bias_mc``): one (reps, W + 2) normal block per κ cell."""
    rng = np.random.default_rng(seed)
    b = math.exp(-kappa * dt)
    sz = math.sqrt((1 - b * b) / (2 * kappa)) * scale
    Z = rng.standard_normal((reps, W + 2))
    x = np.empty((reps, W + 1))
    x[:, 0] = Z[:, 0] * sz / math.sqrt(1 - b * b)
    for t in range(1, W + 1):
        x[:, t] = b * x[:, t - 1] + Z[:, t + 1] * sz
    return x, b


def _bias(kappa: float, reps: int, seed: int):
    x, b = _windows(kappa, 60, reps, seed)
    bs = np.array([ou_from_ar1(row).b for row in x])
    return float(bs.mean() - b), float(bs.std(ddof=1) / math.sqrt(reps)), b, bs


def _check_bias(reps: int):
    seeds = np.random.SeedSequence(20261130).generate_state(3)
    for kappa, seed in zip((8.4, 25.2, 63.0), seeds):
        mean_bias, mc_se, b, bs = _bias(kappa, reps, int(seed))
        kendall = -(1.0 + 3.0 * b) / 60                              # Kendall (1954), mean estimated
        assert_close(O.kendall_bias(b, 60), kendall, rtol=1e-12, label=f"κ {kappa}: oracle Kendall form")
        ref = O.ar1_window_bias_mc((kappa,), reps=reps, seed=int(seed))[kappa]
        assert_close(mean_bias, ref["mean_bias"], rtol=1e-9, atol=1e-12, label=f"κ {kappa}: vs oracle MC")
        # independent cross-check (review R5-DG-05): Kendall's O(1/n) bias to 25% plus 4 MC SE; it no longer
        # has an always-true branch comparing the library with the oracle on the same stream
        assert abs(mean_bias - kendall) <= 0.25 * abs(kendall) + 4.0 * mc_se, (kappa, mean_bias, kendall, mc_se)
        valid = bs[(bs > 0) & (bs < 1)]
        assert np.median(-np.log(valid) * 252) > kappa               # κ̂ biased up (MS-39)


def test_sa_g16_window_bias_vs_kendall_fast():
    _check_bias(1500)


@pytest.mark.slow
def test_sa_g16_window_bias_vs_kendall_4000_reps():
    _check_bias(4000)


def test_planted_pipeline_recovers_factor_count_and_mean_reversion():
    rng = np.random.default_rng(20261130)
    T, N, k = 750, 40, 3
    B = rng.standard_normal((N, k)) * 0.6
    B[:, 0] = np.abs(B[:, 0]) + 0.5
    Fac = rng.standard_normal((T, k)) * 0.01
    kap = rng.uniform(20.0, 60.0, N)
    dt = 1 / 252
    bb = np.exp(-kap * dt)
    sz = 0.02 * np.sqrt(1 - bb * bb)
    Xi = np.zeros((T + 1, N))
    for t in range(1, T + 1):
        Xi[t] = bb * Xi[t - 1] + sz * rng.standard_normal(N)
    R = Fac @ B.T + np.diff(Xi, axis=0)                         # idiosyncratic return = dX (OU increments)
    p = corr_pca(R)
    assert n_factors(p.eigenvalues, p.n_obs, n_assets=p.n_assets).k == k
    F = np.asarray(factor_returns(R, eigenportfolios(p, k)))
    fr = factor_residuals(R, F)
    kh = np.array([ou_from_ar1(np.cumsum(np.asarray(fr.resid)[:, j])).kappa for j in range(N)])
    ratio = np.median(kh / kap)
    print(f"planted pipeline: median kappa_hat / kappa = {ratio:.3f} over {N} names (T {T})")
    assert 0.5 < ratio < 2.0
    rs = rolling_s_score(R[:200], F[:200], window=60)
    assert np.isfinite(rs.s[59:]).mean() > 0.9
