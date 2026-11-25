"""Merton (1976) jump-diffusion paths (contract §2; catalog MS.C18 simulator, VS.C12; ERRATA MS-04,
MS-17; tiers T0, T2).

Per step: incr = (mu - sigma^2/2 - lam (m - 1)) dt + sigma sqrt(dt) Z + P mu_J + sqrt(P) delta Z',
P ~ Poisson(lam dt), m = e^{mu_J + delta^2/2}, so E[S_t] = S0 e^{mu t} and the grid transitions are
exact. Targets are ``_p5_oracle`` closed forms (``merton_discrete_rv``, ``merton_log_cumulants``,
``merton_series``; Appendix A G22-G24). Realized variance with jumps is heavy-tailed, so those cells
use 1e5 paths (contract §12.4).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import merton as merton_model
from dlab.models import paths as pe
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

BASE = 51_300
J = dict(lam=0.5, mu_j=-0.05, delta=0.15)
G24 = O.GOLDENS["G24"].values


def _rv(b):
    return np.sum(b.log_returns() ** 2, axis=1) / 0.5          # T = 0.5 in every RV cell


RV_CASES = {   # id: (path kwargs, n_steps, oracle mu, Appendix A key)
    "P_n126": (dict(mu=0.0), 126, 0.0, "discrete_rv"),
    "Q_r03_q01_n126": (dict(mu=0.03 - 0.01, measure="Q-model:merton", r=0.03, q=0.01), 126, 0.02,
                       "discrete_rv_r03_q01"),
    "P_n6": (dict(mu=0.0), 6, 0.0, "discrete_rv_n6"),
}


@pytest.mark.crossval
@pytest.mark.parametrize("case", list(RV_CASES))
def test_merton_discrete_realized_variance_g24(case):
    """E[sum x^2]/T = sigma^2 + lam(mu_J^2 + delta^2) + c^2 dt (S0 100, T .5, sigma .2, lam .5,
    mu_J -.05, delta .15): 0.0525026816 (mu 0, n 126), 0.0525001426 (Q-model:merton, r .03, q .01,
    mu = r - q, n 126), 0.0525563142 (mu 0, n 6). 1e5 paths per cell (heavy tails), one test per
    cell for runtime, z <= z_B(3) over the family of three; independent seeds per cell."""
    kw, n, mu_oracle, key = RV_CASES[case]
    target = O.merton_discrete_rv(mu_oracle, 0.2, 0.5, -0.05, 0.15, 0.5, n)
    assert_close(target, G24[key], rtol=1e-12)
    seed = independent_seeds(len(RV_CASES), base=BASE + 1)[list(RV_CASES).index(case)]
    e = pe.path_expectation(_rv, 100.0, 0.5, n, 100_000, model="merton", sigma=0.2, seed=seed,
                            **J, **kw)
    assert e.measure == kw.get("measure", "P")
    assert_mc_within(e.mean, e.stderr, target, n_tests=3, label=f"Merton discrete RV {case}")


@pytest.mark.crossval
def test_merton_martingale_and_log_moments_g24():
    """E[S_T] = S0 e^{mu T}, E[ln S_T] and Var ln S_T = sigma^2 T + lam T(mu_J^2 + delta^2) = 0.02625
    (z <= z_B(3)); the third cumulant lam T(mu_J^3 + 3 mu_J delta^2) = -8.75e-4 is checked by sign
    only. The grid law is exact, so n 6 serves."""
    cum = O.merton_log_cumulants(0.2, 0.5, -0.05, 0.15, 0.5)
    assert_close([cum["var"], cum["k3"]], [G24["var_log"], G24["k3"]], rtol=1e-12)
    m = math.exp(-0.05 + 0.5 * 0.15**2)
    mean_log = math.log(100.0) + (0.0 - 0.5 * 0.2**2 - 0.5 * (m - 1.0) + 0.5 * -0.05) * 0.5
    (seed,) = independent_seeds(1, base=BASE + 2)
    p = pe.simulate_paths(100.0, 0.5, 6, 100_000, model="merton", mu=0.0, sigma=0.2, seed=seed, **J)
    ST = p.paths[:, -1]
    x = np.log(ST)
    d = x - x.mean()
    s2 = float(np.mean(d * d))
    var_se = math.sqrt((np.mean(d**4) - s2 * s2) / x.size)
    assert_mc_within([ST.mean(), x.mean(), x.var(ddof=1)],
                     [ST.std(ddof=1) / math.sqrt(ST.size), x.std(ddof=1) / math.sqrt(x.size), var_se],
                     [100.0 * math.exp(0.0 * 0.5), mean_log, cum["var"]], n_tests=3,
                     label="Merton moments")
    k3 = float(np.mean(d**3))
    assert k3 < 0.0, k3


@pytest.mark.crossval
def test_merton_european_call_from_paths_g24():
    """ATM call (S0 = K = 100, T .5, sigma .2, lam .5, mu_J -.05, delta .15, r = q = 0) priced from
    Q-model:merton paths vs the oracle Poisson series 6.285379 and vs dlab.models.merton.price
    (T2 cross-method), z <= z_B(2)."""
    truth = O.merton_series(100.0, 100.0, 0.5, 0.0, 0.2, 0.0, 0.5, -0.05, 0.15)
    assert_close(truth, G24["atm_call"], rtol=1e-12)
    engine = merton_model.price(100.0, 100.0, 0.5, 0.0, 0.2, 0.0, "call", lam=0.5, mu_j=-0.05,
                                delta=0.15).price
    (seed,) = independent_seeds(1, base=BASE + 3)
    e = pe.path_expectation(lambda b: np.maximum(b.paths[:, -1] - 100.0, 0.0), 100.0, 0.5, 126,
                            100_000, model="merton", mu=0.0, sigma=0.2, measure="Q-model:merton",
                            r=0.0, q=0.0, seed=seed, **J)
    assert_mc_within([e.mean, e.mean], [e.stderr, e.stderr], [truth, engine], n_tests=2,
                     label="Merton call from paths")


@pytest.mark.replication
@pytest.mark.crossval
def test_ms04_merton_call_from_paths():
    """Replication (approximate, MC): ERRATA MS-04 example S = K = 100, T 1, r .02, sigma .2,
    lam 1, mu_J 0, delta .3: series 14.500570 (BS 8.916037), never the tutorial's 14.60."""
    g = O.GOLDENS["G22,G23"].values
    truth = O.merton_series(100.0, 100.0, 1.0, 0.02, 0.2, 0.0, 1.0, 0.0, 0.3)
    assert_close(truth, g["ms04_merton"], rtol=1e-12)
    (seed,) = independent_seeds(1, base=BASE + 4)
    e = pe.path_expectation(lambda b: np.maximum(b.paths[:, -1] - 100.0, 0.0), 100.0, 1.0, 4,
                            200_000, model="merton", mu=0.02, sigma=0.2, lam=1.0, mu_j=0.0, delta=0.3,
                            discount=math.exp(-0.02), measure="Q-model:merton", r=0.02, q=0.0, seed=seed)
    assert_mc_within(e.mean, e.stderr, truth, n_tests=1, label="MS-04")
    assert abs(e.mean - g["ms04_bs"]) > 10.0 * e.stderr


@pytest.mark.replication
@pytest.mark.crossval
def test_ms17_delta_zero_is_a_poisson_mixture_not_bs():
    """Replication (approximate, MC): ERRATA MS-17, delta = 0 with mu_J = -.1 (S = K = 100, T 1,
    r .03, sigma .2, lam 1) is 10.290031 (Poisson-weighted BS sum), not BS 9.413403."""
    g = O.GOLDENS["G22,G23"].values
    truth = O.merton_series(100.0, 100.0, 1.0, 0.03, 0.2, 0.0, 1.0, -0.1, 0.0)
    assert_close(truth, g["ms17_merton_delta0"], rtol=1e-12)
    (seed,) = independent_seeds(1, base=BASE + 5)
    e = pe.path_expectation(lambda b: np.maximum(b.paths[:, -1] - 100.0, 0.0), 100.0, 1.0, 4,
                            200_000, model="merton", mu=0.03, sigma=0.2, lam=1.0, mu_j=-0.1, delta=0.0,
                            discount=math.exp(-0.03), measure="Q", r=0.03, q=0.0, seed=seed)
    assert_mc_within(e.mean, e.stderr, truth, n_tests=1, label="MS-17")
    assert abs(e.mean - g["ms17_bs"]) > 10.0 * e.stderr


@pytest.mark.invariant
def test_merton_without_jumps_equals_gbm_paths():
    """lam = 0 (or mu_J = delta = 0, any lam) leaves the diffusion stream untouched (V3: jumps
    come from spawned child streams), so the paths equal the GBM paths of the same seed."""
    kw = dict(mu=0.04, sigma=0.25, seed=9)
    g = pe.simulate_paths(100.0, 1.0, 12, 40, **kw)
    for jumps in (dict(lam=0.0, mu_j=-0.05, delta=0.15), dict(lam=2.0, mu_j=0.0, delta=0.0)):
        m = pe.simulate_paths(100.0, 1.0, 12, 40, model="merton", **kw, **jumps)
        assert_close(m.paths, g.paths, rtol=1e-15, label=str(jumps))
    for anti in (True,):
        g2 = pe.simulate_paths(100.0, 1.0, 12, 40, antithetic=anti, **kw)
        m2 = pe.simulate_paths(100.0, 1.0, 12, 40, model="merton", antithetic=anti, lam=1.0, mu_j=0.0,
                               delta=0.0, **kw)
        assert_close(m2.paths, g2.paths, rtol=1e-15, label="antithetic")


def test_merton_fields_and_labels():
    p = pe.simulate_paths(100.0, 0.5, 6, 8, model="merton", mu=0.0, sigma=0.2, seed=1, **J)
    assert p.model == "merton" and p.diagnostics["scheme"] == "exact_merton_grid"
    assert_close([p.lam, p.mu_j, p.delta], [0.5, -0.05, 0.15], rtol=1e-15)
    for name in ("lam", "mu_j", "delta", "mu", "sigma", "paths", "times", "dt"):
        assert name in p.units
    assert p.log_returns().shape == (8, 6)
    assert np.all(p.paths > 0)
