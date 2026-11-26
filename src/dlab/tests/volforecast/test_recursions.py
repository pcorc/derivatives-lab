"""Tests of ``dlab.volforecast.recursions`` (Phase 6 contract §5.2, §5.4; VF3; gate G4).

Rows covered (contract §5.4):

* **G-REC** (spec §9.1 hand recursion; ε = [0.01, −0.02, 0.015, −0.005, 0.03], τ = min(75, 5) = 5): the backcast
  3.152806765313539e-4; the GARCH (1e-6, .08, .90), GJR (1e-6, α .04, γ .10, β .88), EWMA .94 and ARCH(1)
  (2e-5, .5) paths, rtol 1e-13, against the ``_p6_oracle.garch`` Python loops (recomputed here) and the oracle's
  stored values;
* **lfilter vs loop** for (p, o, q) ∈ {(2,0,1), (1,0,2), (3,0,2), (2,0,0), (1,1,1)} on 5000 draws, rtol 1e-13
  (the library recursion is ``scipy.signal.lfilter`` with ``lfiltic`` pre-sample state; the oracle is a loop);
* the VF3 pre-sample convention (``arch``): ε² = σ² = bc before the sample, ε²·1(ε<0) = bc/2; σ²_1 = ω + (α+β)·bc
  (GJR adds γ·bc/2), EWMA σ²_1 = bc; the backcast weight rule w_i = 0.94^i/Σ over the first min(75, n)
  observations, from in-test numpy;
* input policy: NaN / ±inf / empty / 2-D series, non-finite coefficients, a negative backcast, λ outside (0, 1).

Sources: Phase 6 interface contract §0.3 VF3, §5.2, §5.4, §13.4 (lfilter, not a Python loop); SPEC_GREEKS §9.1;
ERRATA MS-32 (arch index convention).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import garch as O
from dlab.volforecast import recursions as R

G_REC = O.GOLDENS["G-REC"]
EPS5 = np.array(G_REC.setup["eps"])


def np_backcast(eps, tau=75, lam=0.94):
    """Independent backcast: w_i = lam^i / sum_j lam^j over the first min(tau, n) observations."""
    e = np.asarray(eps, dtype=float)
    m = min(tau, e.size)
    w = lam ** np.arange(m)
    w = w / w.sum()
    return float(np.sum(w * e[:m] ** 2))


# --------------------------------------------------------------------------------------------- #
# backcast
# --------------------------------------------------------------------------------------------- #
def test_g_rec_backcast():
    bc = R.backcast(EPS5)
    assert isinstance(bc, float)
    assert_close(bc, O.backcast(EPS5), rtol=1e-15, label="oracle")
    assert_close(bc, G_REC.values["backcast"], rtol=1e-15, label="stored")
    assert_close(bc, np_backcast(EPS5), rtol=1e-15, label="numpy")


@pytest.mark.parametrize("n", [1, 74, 75, 76, 300])
def test_backcast_uses_the_first_min_75_n_observations(n):
    e = np.random.default_rng(n).standard_normal(n) * 0.01
    assert_close(R.backcast(e), np_backcast(e), rtol=1e-14)
    if n > 75:
        e2 = e.copy()
        e2[75:] *= 7.0
        assert R.backcast(e2) == R.backcast(e)


def test_backcast_tau_and_lam_keywords():
    e = np.random.default_rng(1).standard_normal(50) * 0.01
    assert_close(R.backcast(e, tau=10, lam=0.9), np_backcast(e, 10, 0.9), rtol=1e-14)
    assert R.BACKCAST_TAU == 75 and R.BACKCAST_LAMBDA == 0.94


# --------------------------------------------------------------------------------------------- #
# G-REC paths
# --------------------------------------------------------------------------------------------- #
def test_g_rec_garch_path():
    bc = O.backcast(EPS5)
    path = R.garch_filter(EPS5, omega=1e-6, alpha=(0.08,), beta=(0.90,), backcast=bc)
    assert path.shape == (6,)
    ref = O.garch_loop(EPS5, 1e-6, (0.08,), (), (0.90,), bc=bc, include_next=True)
    assert_close(path, ref, rtol=1e-13, label="GARCH loop")
    assert_close(path[:5], G_REC.values["garch_sigma2"], rtol=1e-13, label="stored GARCH")
    assert_close(path[5], G_REC.values["garch_sigma2_next"], rtol=1e-13, label="stored next")
    assert_close(path[0], 1e-6 + (0.08 + 0.90) * bc, rtol=1e-15, label="sigma2_1 = omega + (a + b) bc")


def test_g_rec_gjr_path():
    bc = O.backcast(EPS5)
    path = R.garch_filter(EPS5, omega=1e-6, alpha=(0.04,), gamma=(0.10,), beta=(0.88,), backcast=bc)
    ref = O.garch_loop(EPS5, 1e-6, (0.04,), (0.10,), (0.88,), bc=bc, include_next=True)
    assert_close(path, ref, rtol=1e-13, label="GJR loop")
    assert_close(path[:5], G_REC.values["gjr_sigma2"], rtol=1e-13, label="stored GJR")
    assert_close(path[0], 1e-6 + 0.04 * bc + 0.10 * bc / 2 + 0.88 * bc, rtol=1e-15,
                 label="GJR pre-sample bc/2")


def test_g_rec_arch1_path():
    bc = O.backcast(EPS5)
    path = R.garch_filter(EPS5, omega=2e-5, alpha=(0.5,), backcast=bc)
    ref = O.garch_loop(EPS5, 2e-5, (0.5,), bc=bc, include_next=True)
    assert_close(path, ref, rtol=1e-13, label="ARCH(1) loop")
    assert_close(path[:5], G_REC.values["arch1_sigma2"], rtol=1e-13, label="stored ARCH(1)")


def test_g_rec_ewma_path():
    bc = O.backcast(EPS5)
    path = R.ewma_filter(EPS5, lam=0.94, backcast=bc)
    ref = O.ewma_loop(EPS5, 0.94, bc=bc, include_next=True)
    assert path.shape == (6,)
    assert path[0] == bc
    assert_close(path, ref, rtol=1e-13, label="EWMA loop")
    assert_close(path[:5], G_REC.values["ewma_sigma2"], rtol=1e-13, label="stored EWMA")


# --------------------------------------------------------------------------------------------- #
# lfilter vs loop
# --------------------------------------------------------------------------------------------- #
CASES = {
    (2, 0, 1): {"omega": 2e-6, "alpha": (0.05, 0.03), "gamma": (), "beta": (0.90,)},
    (1, 0, 2): {"omega": 2e-6, "alpha": (0.08,), "gamma": (), "beta": (0.5, 0.4)},
    (3, 0, 2): {"omega": 2e-6, "alpha": (0.04, 0.03, 0.02), "gamma": (), "beta": (0.5, 0.39)},
    (2, 0, 0): {"omega": 4e-5, "alpha": (0.4, 0.3), "gamma": (), "beta": ()},
    (1, 1, 1): {"omega": 1e-6, "alpha": (0.03,), "gamma": (0.09,), "beta": (0.90,)},
}


@pytest.mark.parametrize("order", list(CASES))
def test_lfilter_matches_the_loop_on_5000_draws(order):
    rng = np.random.default_rng(5)
    eps = rng.standard_normal(5000) * 0.01
    c = CASES[order]
    bc = O.backcast(eps)
    path = R.garch_filter(eps, omega=c["omega"], alpha=c["alpha"], gamma=c["gamma"], beta=c["beta"], backcast=bc)
    ref = O.garch_loop(eps, c["omega"], c["alpha"], c["gamma"], c["beta"], bc=bc, include_next=True)
    assert path.shape == (5001,)
    assert_close(path, ref, rtol=1e-13, label=f"order {order}")


def test_ewma_lfilter_matches_the_loop_on_5000_draws():
    eps = np.random.default_rng(6).standard_normal(5000) * 0.01
    bc = O.backcast(eps)
    assert_close(R.ewma_filter(eps, lam=0.97, backcast=bc), O.ewma_loop(eps, 0.97, bc=bc, include_next=True),
                 rtol=1e-13)


def test_lags_longer_than_the_sample():
    """p, o, q larger than n: every lag beyond the sample takes the pre-sample value (bc, bc/2, bc)."""
    e = np.array([0.01, -0.02])
    alpha, gamma, beta = (0.05, 0.04, 0.03, 0.02), (0.05, 0.01, 0.01), (0.3, 0.2, 0.1)
    path = R.garch_filter(e, omega=1e-6, alpha=alpha, gamma=gamma, beta=beta, backcast=1e-4)
    ref = O.garch_loop(e, 1e-6, alpha, gamma, beta, bc=1e-4, include_next=True)
    assert_close(path, ref, rtol=1e-13)


def test_one_observation():
    path = R.garch_filter(np.array([0.02]), omega=1e-6, alpha=(0.1,), beta=(0.8,), backcast=4e-4)
    assert_close(path, [1e-6 + 0.9 * 4e-4, 1e-6 + 0.1 * 4e-4 + 0.8 * (1e-6 + 0.9 * 4e-4)], rtol=1e-15)


@pytest.mark.performance
def test_filter_speed():
    """Contract §13.4: lfilter recursion ~0.082 ms per call at n 5000 (measured on the reference machine);
    generous guard 5 ms per call."""
    eps = np.random.default_rng(7).standard_normal(5000) * 0.01
    R.garch_filter(eps, omega=1e-6, alpha=(0.08,), beta=(0.9,), backcast=1e-4)
    t0 = time.perf_counter()
    for _ in range(50):
        R.garch_filter(eps, omega=1e-6, alpha=(0.08,), beta=(0.9,), backcast=1e-4)
    per_call = (time.perf_counter() - t0) / 50
    assert per_call < 5e-3, per_call


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad", [[0.01, np.nan], [0.01, np.inf], [], [[0.01, 0.02]], [True, False], "abc", None])
def test_bad_series_raise_naming_eps(bad):
    with pytest.raises(ValueError, match="eps"):
        R.backcast(bad)
    with pytest.raises(ValueError, match="eps"):
        R.garch_filter(bad, omega=1e-6, alpha=(0.1,), beta=(0.8,), backcast=1e-4)
    with pytest.raises(ValueError, match="eps"):
        R.ewma_filter(bad, backcast=1e-4)


def test_bad_coefficients_raise_naming_them():
    e = np.array([0.01, -0.02])
    with pytest.raises(ValueError, match="omega"):
        R.garch_filter(e, omega=np.inf, alpha=(0.1,), backcast=1e-4)
    with pytest.raises(ValueError, match="omega"):
        R.garch_filter(e, omega=True, alpha=(0.1,), backcast=1e-4)
    with pytest.raises(ValueError, match="alpha"):
        R.garch_filter(e, omega=1e-6, alpha=(), backcast=1e-4)
    with pytest.raises(ValueError, match="alpha"):
        R.garch_filter(e, omega=1e-6, alpha=(np.nan,), backcast=1e-4)
    with pytest.raises(ValueError, match="gamma"):
        R.garch_filter(e, omega=1e-6, alpha=(0.1,), gamma=("x",), backcast=1e-4)
    with pytest.raises(ValueError, match="beta"):
        R.garch_filter(e, omega=1e-6, alpha=(0.1,), beta=[[0.8]], backcast=1e-4)
    for bad in (-1e-4, np.nan, np.inf, None, False):
        with pytest.raises(ValueError, match="backcast"):
            R.garch_filter(e, omega=1e-6, alpha=(0.1,), backcast=bad)
        with pytest.raises(ValueError, match="backcast"):
            R.ewma_filter(e, backcast=bad)
    for bad in (0.0, 1.0, 1.2, -0.1, np.nan, True):
        with pytest.raises(ValueError, match="lam"):
            R.ewma_filter(e, lam=bad, backcast=1e-4)
    with pytest.raises(ValueError, match="tau"):
        R.backcast(e, tau=0)
    with pytest.raises(ValueError, match="lam"):
        R.backcast(e, lam=1.5)


def test_recursions_run_warning_free_and_return_fresh_arrays():
    e = np.random.default_rng(8).standard_normal(100) * 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = R.garch_filter(e, omega=1e-6, alpha=(0.1, 0.0), gamma=(0.05,), beta=(0.8,), backcast=1e-4)
        b = R.ewma_filter(e, backcast=1e-4)
    a[0] = -1.0                                         # the caller may own the result
    b[0] = -1.0
    assert R.garch_filter(e, omega=1e-6, alpha=(0.1, 0.0), gamma=(0.05,), beta=(0.8,), backcast=1e-4)[0] > 0
