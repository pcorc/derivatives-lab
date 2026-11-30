"""Gamma control variate and regression betas of ``dlab.models.paths.hedge_cv_price`` (contract §9.2 CV-G2).

* CV-G2 (MS-05 clarification; MC): the in-sample OLS betas (``beta="regression"``) against the oracle's
  stored 200k-path values (``GOLDENS["CV-G2"]``: delta-CV beta1 1.02156 / 1.00704 / 1.00156 at N 4 / 12 / 52,
  puts .98057 / .99346 / .99891; delta-gamma (b1, b2) per N and right). The golden is itself one MC estimate,
  so the delta-CV beta1 band is |b1_lib - b1_gold| <= z_B(6, .01) sqrt(SE_lib^2 + SE_gold^2) with SE_lib =
  ``diagnostics["beta_se"]`` and SE_gold the oracle's classical OLS SE; the delta-gamma (b1, b2) band is
  +/- 0.01. Non-slow: N 12 and 52 at 50k paths; ``slow``: N 4 / 12 / 52 at 200k paths.
* The fixed-beta delta-gamma estimator (beta2 = 1/2) is within 10% of the regression estimator's sd at
  N >= 12 (same paths), except the put at N 12 (oracle golden ratio 1.131; allowed 1.20, a reported
  deviation), and the fixed betas (1, 1/2) are the continuous-hedging limit the regression betas approach
  as N grows (b1 -> 1, b2 -> 1/2: distance decreasing from N 4 to N 52 in the goldens).
* The gamma CV is unbiased for any adapted Gamma: E[cv2] = 0 within z_B over cells of both rights, several
  N and K, at the simulation vol and at a different hedge vol.

Measured runtimes (numpy 2.5.5): non-slow tests 0.3-2.5 s; the slow CV-G2 test about 15 s.

Sources: Phase 7 contract §9.2 (CV-G2 row and its Revision 3 band), §0.3 CV3; ERRATA MS-05 and its Phase 7
clarification; catalog MS.C09; SPEC_DERIVATIVES_LAB §3.3 (gamma CV).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import paths as pe
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds
from dlab.tests._p7_oracle import mc as O

C = O.CELL
CELL = (C["S"], C["K"], C["T"], C["r"], C["sigma"], C["q"])
G2 = O.GOLDENS["CV-G2"].values


def _cv_g2(Ns, n_paths, seed_base):
    cells = [(right, N) for right in ("call", "put") for N in Ns]
    seeds = independent_seeds(2 * len(cells), base=seed_base)
    z_b = bonferroni_z(6, 0.01)                            # the contract's z_B(6, .01) for 6 beta1 cells
    for (right, N), g1, g2 in zip(cells, seeds[::2], seeds[1::2]):
        gold = G2[(right, N)]
        d1 = pe.hedge_cv_price(*CELL, right, n_steps=N, n_paths=n_paths, estimator="delta_cv",
                               beta="regression", seed=g1).diagnostics
        b1, se1 = d1["betas"][0], d1["beta_se"][0]
        band = z_b * math.hypot(se1, gold["beta_delta_cv_se"])
        assert abs(b1 - gold["beta_delta_cv"]) <= band, (right, N, b1, gold["beta_delta_cv"], band)
        # SE_lib estimates the same quantity as SE_gold, scaled by sqrt(200k / n_paths)
        assert_close(se1, gold["beta_delta_cv_se"] * math.sqrt(200_000 / n_paths), rtol=0.15,
                     label=f"beta1 SE {right} N {N}")
        d2 = pe.hedge_cv_price(*CELL, right, n_steps=N, n_paths=n_paths, estimator="delta_gamma_cv",
                               beta="regression", seed=g2).diagnostics
        assert_close(np.array(d2["betas"]), gold["beta_delta_gamma_cv"], atol=0.01,
                     label=f"(b1, b2) {right} N {N}")


def test_cv_g2_regression_betas_50k():
    _cv_g2((12, 52), 50_000, 20261221)


@pytest.mark.slow
@pytest.mark.replication
def test_cv_g2_regression_betas_200k():
    """Replication (approximate, MC): the MS-05 regression betas (1.021 / 1.007 / 1.0015) and the
    delta-gamma (b1, b2) -> (0.997, 0.495) at N 52 of the Phase 7 clarification, at 200k paths."""
    _cv_g2((4, 12, 52), 200_000, 20261222)


def test_regression_betas_approach_the_fixed_betas_as_the_hedge_gets_finer():
    """Golden-only documentation check plus the library at N 52: (b1, b2) is closest to (1, 1/2) there."""
    for right in ("call", "put"):
        dist = [math.hypot(G2[(right, N)]["beta_delta_gamma_cv"][0] - 1.0,
                           G2[(right, N)]["beta_delta_gamma_cv"][1] - 0.5) for N in (4, 12, 52)]
        assert dist[0] > dist[1] > dist[2], (right, dist)
    d = pe.hedge_cv_price(*CELL, n_steps=52, n_paths=30_000, beta="regression", seed=31).diagnostics
    assert_close(np.array(d["betas"]), (1.0, 0.5), atol=0.012, label="N 52 regression betas")


#: allowed sd(fixed) / sd(regression): 10% (contract §9.2) except the put at N 12, where the oracle's own
#: 200k golden is 0.76172 / 0.67376 = 1.131 (reported to the lead; this test allows 1.20 there)
SD_RATIO_CAP = {("call", 12): 1.10, ("put", 12): 1.20, ("call", 52): 1.10, ("put", 52): 1.10}


@pytest.mark.parametrize("right, N", sorted(SD_RATIO_CAP))
def test_fixed_beta_delta_gamma_sd_close_to_the_regression_sd(right, N):
    """Same seed, same paths: the fixed (1, 1/2) estimator loses little sd to the in-sample OLS optimum at
    N >= 12 (goldens: 0.735 vs 0.689 call N 12, 0.762 vs 0.674 put N 12, 0.233 vs 0.227 call N 52)."""
    kw = dict(n_steps=N, n_paths=40_000, estimator="delta_gamma_cv", seed=4321 + N)
    fixed = pe.hedge_cv_price(*CELL, right, beta="fixed", **kw)
    reg = pe.hedge_cv_price(*CELL, right, beta="regression", **kw)
    assert reg.stderr <= fixed.stderr * (1.0 + 1e-12)          # OLS minimises the in-sample variance
    cap = SD_RATIO_CAP[(right, N)]
    assert fixed.stderr <= cap * reg.stderr, (fixed.stderr, reg.stderr, cap)
    g = O.GOLDENS["CV-G1"].values[(right, N)]["estimators"]
    assert g["delta_gamma_cv"][1] <= cap * g["delta_gamma_cv_reg"][1]


def test_contract_10pct_claim_fails_for_the_put_at_n12_in_the_oracle_golden():
    """Documentation of the deviation: the contract's 'within 10% at N >= 12' does not hold for the put at
    N 12 even in the oracle's stored golden (ratio 1.131); every other N >= 12 cell holds it."""
    g = O.GOLDENS["CV-G1"].values
    ratio = {k: g[k]["estimators"]["delta_gamma_cv"][1] / g[k]["estimators"]["delta_gamma_cv_reg"][1]
             for k in SD_RATIO_CAP}
    assert ratio[("put", 12)] > 1.12, ratio
    assert all(v <= 1.10 for k, v in ratio.items() if k != ("put", 12)), ratio


def test_gamma_control_has_mean_zero_for_adapted_gammas():
    cells = [("call", 4, 100.0, None), ("put", 4, 100.0, 0.35), ("call", 12, 80.0, 0.15),
             ("put", 26, 120.0, None), ("call", 52, 100.0, 0.20)]
    seeds = independent_seeds(len(cells), base=20261223)
    z_b = bonferroni_z(len(cells), 0.01)
    for (right, N, K, hs), g in zip(cells, seeds):
        d = pe.hedge_cv_price(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], right, n_steps=N,
                              n_paths=30_000, estimator="delta_gamma_cv", hedge_sigma=hs,
                              seed=g).diagnostics
        assert abs(d["cv2_mean"]) <= z_b * d["cv2_se"], (right, N, K, hs, d["cv2_mean"], d["cv2_se"])


def test_gamma_control_matches_the_oracle_on_one_path_by_hand():
    """One two-step path written out in the test (numpy only, scipy normal cdf / pdf via math.erf):
    cv2 = sum_i Gamma_i [(S_{i+1} - S_i)^2 - S_i^2 m2] e^{r(T - t_{i+1})} and cv1 likewise, against the
    oracle loop on the same normals, and the library's cv means on that stream (n_paths 4: with 2
    paths the CV5 guard fires, Phi^-1(1 - 1/2) = 0)."""
    S0, K, T, r, sigma, q, N = 100.0, 95.0, 0.5, 0.04, 0.3, 0.01, 2
    b, dt = r - q, T / N
    z = np.random.default_rng(77).standard_normal((4, N))[0]
    S = [S0]
    for i in range(N):
        S.append(S[-1] * math.exp((b - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * z[i]))
    m2 = math.exp((2 * b + sigma ** 2) * dt) - 2 * math.exp(b * dt) + 1
    cv1 = cv2 = 0.0
    for i in range(N):
        tau = T - i * dt
        d1 = (math.log(S[i] / K) + (b + 0.5 * sigma ** 2) * tau) / (sigma * math.sqrt(tau))
        delta = math.exp(-q * tau) * 0.5 * (1.0 + math.erf(d1 / math.sqrt(2.0)))
        gamma = math.exp(-q * tau) * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi) / (
            S[i] * sigma * math.sqrt(tau))
        fv = math.exp(r * (T - (i + 1) * dt))
        cv1 += delta * (S[i + 1] - S[i] * math.exp(b * dt)) * fv
        cv2 += gamma * ((S[i + 1] - S[i]) ** 2 - S[i] ** 2 * m2) * fv
    Z = np.random.default_rng(77).standard_normal((4, N))          # the library's stream layout
    p = O.hedge_cv_paths(S0, K, T, r, q, sigma, "call", n_steps=N, n_paths=4, Z=Z)
    assert_close(p["cv1"][0], cv1, rtol=1e-12, label="oracle cv1 by hand")
    assert_close(p["cv2"][0], cv2, rtol=1e-12, label="oracle cv2 by hand")
    lib = pe.hedge_cv_price(S0, K, T, r, sigma, q, "call", n_steps=N, n_paths=4, seed=77)
    assert_close(lib.diagnostics["cv1_mean"], p["cv1"].mean(), rtol=1e-11, label="library cv1 mean")
    assert_close(lib.diagnostics["cv2_mean"], p["cv2"].mean(), rtol=1e-11, label="library cv2 mean")
