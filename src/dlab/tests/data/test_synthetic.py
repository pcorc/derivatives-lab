"""Synthetic data generators: a Black-Scholes option chain and exact log-Euler GBM paths.

Acceptance (contract §8, catalog VS.C06): a synthetic chain recovers F and DF to 1e-10 through
``parity_forward``; ``gbm_paths`` takes an explicit physical drift mu (no default) and is exact in
distribution for any step size. Goldens: closed-form BS (Hull) and lognormal moments.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.stats import norm

from dlab.data import OptionChainSnapshot, synthetic
from dlab.data.synthetic import GBMPaths, bs_chain, gbm_paths
from dlab.tests._helpers import assert_close, assert_mc_within


def _bs_oracle(S, K, T, r, q, sig, right):
    """Independent textbook BSM (not dlab code)."""
    d1 = (np.log(S / K) + (r - q + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    if right == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


# ---------------------------------------------------------------- bs_chain

def test_bs_chain_layout_and_prices_match_textbook_bsm():
    taus = [0.25, 1.0]
    strikes = [80.0, 100.0, 120.0]
    snap = bs_chain(100.0, 0.05, 0.02, 0.2, taus, strikes, rel_spread=0.04)
    assert isinstance(snap, OptionChainSnapshot)
    assert snap.n == 12 and snap.F is None and snap.style == "european"
    assert snap.expiries.tolist() == taus
    for i in range(snap.n):
        expect = _bs_oracle(100.0, snap.K[i], snap.tau[i], 0.05, 0.02, 0.2, snap.right[i])
        assert_close(snap.mid[i], expect, rtol=1e-12, atol=1e-13)
    # symmetric relative spread around the model mid
    assert_close(snap.ask - snap.bid, 0.04 * snap.mid, rtol=1e-12, atol=1e-15)
    assert_close(0.5 * (snap.ask + snap.bid), snap.mid, rtol=1e-14, atol=1e-15)


def test_bs_chain_hull_golden():
    """Hull: S = K = 100, T = 1, r = 5%, sigma = 20% -> call 10.450583572."""
    snap = bs_chain(100.0, 0.05, 0.0, 0.2, [1.0], [100.0], rel_spread=0.0)
    call = snap.mid[snap.right == "call"][0]
    assert_close(call, 10.450583572185565, rtol=1e-10)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_synthetic_chain_recovers_forward_and_discount_factor_1e10(q):
    S, r = 100.0, 0.04
    taus = np.array([7 / 365, 0.25, 0.5, 1.0, 2.0])
    strikes = np.linspace(70.0, 140.0, 29)
    snap = bs_chain(S, r, q, 0.25, taus, strikes, rel_spread=0.05)
    fit = snap.parity_forward()
    assert fit.status.tolist() == ["ok"] * taus.size
    assert_close(fit.F, S * np.exp((r - q) * taus), rtol=1e-10)
    assert_close(fit.DF, np.exp(-r * taus), rtol=1e-10)
    assert np.all(fit.n_pairs == strikes.size)


def test_bs_chain_with_smile_callable():
    smile = lambda K, tau: 0.2 + 0.1 * (np.log(K / 100.0)) ** 2 + 0.01 * tau  # noqa: E731
    snap = bs_chain(100.0, 0.03, 0.01, smile, [0.5, 1.5], [80.0, 100.0, 125.0])
    for i in range(snap.n):
        sig = smile(snap.K[i], snap.tau[i])
        expect = _bs_oracle(100.0, snap.K[i], snap.tau[i], 0.03, 0.01, sig, snap.right[i])
        assert_close(snap.mid[i], expect, rtol=1e-12, atol=1e-13)
    # parity holds strike by strike whatever the smile
    fit = snap.parity_forward()
    assert_close(fit.F, 100.0 * np.exp(0.02 * np.array([0.5, 1.5])), rtol=1e-10)


def test_bs_chain_per_expiry_strikes():
    snap = bs_chain(100.0, 0.01, 0.0, 0.2, [0.1, 1.0], [[95.0, 100.0, 105.0], [70.0, 130.0]])
    assert snap.n == 10
    assert sorted(set(snap.K[snap.tau == 1.0].tolist())) == [70.0, 130.0]


def test_bs_chain_min_spread_clips_bid_at_zero():
    snap = bs_chain(100.0, 0.0, 0.0, 0.2, [0.05], [60.0, 100.0], rel_spread=0.0, min_spread=0.10)
    assert np.all(snap.bid >= 0.0)
    assert_close(snap.ask - snap.bid, np.where(snap.mid >= 0.05, 0.10, snap.ask), atol=1e-12)


def test_bs_chain_noise_is_seeded_and_residual_sd_matches():
    kw = dict(rel_spread=0.02, noise=0.01)
    strikes = np.linspace(90.0, 110.0, 41)
    a = bs_chain(100.0, 0.02, 0.0, 0.2, [1.0], strikes, seed=3, **kw)
    b = bs_chain(100.0, 0.02, 0.0, 0.2, [1.0], strikes, seed=3, **kw)
    c = bs_chain(100.0, 0.02, 0.0, 0.2, [1.0], strikes, seed=4, **kw)
    assert np.array_equal(a.mid, b.mid) and not np.array_equal(a.mid, c.mid)
    d = bs_chain(100.0, 0.02, 0.0, 0.2, [1.0], strikes, **kw)       # default seed is fixed
    e = bs_chain(100.0, 0.02, 0.0, 0.2, [1.0], strikes, **kw)
    assert np.array_equal(d.mid, e.mid)
    fit = a.parity_forward()
    # C - P noise is the difference of two independent N(0, 0.01^2): sd 0.01 sqrt(2)
    assert 0.6 * 0.01 * np.sqrt(2) < fit.resid_sd[0] < 1.4 * 0.01 * np.sqrt(2)
    assert abs(fit.F[0] - 100.0 * np.exp(0.02)) < 5 * fit.se_F[0]


def test_bs_chain_default_seed_is_dlab_default():
    sig = inspect.signature(bs_chain)
    from dlab._util.rng import DEFAULT_SEED
    assert sig.parameters["seed"].default == DEFAULT_SEED


@pytest.mark.parametrize("kw, match", [
    (dict(S=-1.0), "S"),
    (dict(sigma=-0.1), "sigma"),
    (dict(sigma=lambda K, tau: -0.1 + 0 * K), "sigma"),
    (dict(sigma=lambda K, tau: np.nan + 0 * K), "sigma"),
    (dict(taus=[0.0, 1.0]), "taus"),
    (dict(taus=[1.0, 1.0]), "taus"),
    (dict(strikes=[100.0, 100.0]), "strikes"),
    (dict(strikes=[-5.0, 100.0]), "strikes"),
    (dict(rel_spread=-0.01), "rel_spread"),
    (dict(rel_spread=2.5), "rel_spread"),
    (dict(min_spread=-1.0), "min_spread"),
    (dict(noise=-1.0), "noise"),
    (dict(r=np.inf), "r"),
    (dict(seed=1.5), "seed"),
])
def test_bs_chain_validation(kw, match):
    args = dict(S=100.0, r=0.02, q=0.0, sigma=0.2, taus=[0.5, 1.0], strikes=[90.0, 110.0])
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        bs_chain(**args)


# ---------------------------------------------------------------- gbm_paths

def test_gbm_paths_requires_explicit_drift():
    sig = inspect.signature(gbm_paths)
    assert sig.parameters["mu"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        gbm_paths(100.0, sigma=0.2, n_steps=10, dt=1 / 252, n_paths=5)  # type: ignore[call-arg]


def test_gbm_paths_shape_times_and_labels():
    out = gbm_paths(100.0, 0.07, 0.2, 10, 1 / 252, 5, seed=1)
    assert isinstance(out, GBMPaths)
    assert out.paths.shape == (5, 11) and out.times.shape == (11,)
    assert_close(out.times, np.arange(11) / 252, rtol=1e-15, atol=1e-18)
    assert np.all(out.paths[:, 0] == 100.0)
    assert out.measure == "P" and out.mu == 0.07 and out.sigma == 0.2
    assert out.diagnostics["seed"] == 1 and out.diagnostics["seed_drawn"] is False
    assert out.diagnostics["scheme"] == "exact_log_euler"
    lr = out.log_returns()
    assert lr.shape == (5, 10)
    assert_close(lr, np.diff(np.log(out.paths), axis=1), rtol=1e-12, atol=1e-15)


def test_gbm_paths_zero_vol_is_deterministic_growth_at_mu():
    out = gbm_paths(50.0, -0.03, 0.0, 12, 1 / 12, 3, seed=0)
    assert_close(out.paths, 50.0 * np.exp(-0.03 * out.times)[None, :], rtol=1e-13)


def test_gbm_paths_reproducible_and_seed_none_replays():
    a = gbm_paths(100.0, 0.05, 0.3, 20, 0.01, 50, seed=11)
    b = gbm_paths(100.0, 0.05, 0.3, 20, 0.01, 50, seed=11)
    assert np.array_equal(a.paths, b.paths)
    d1 = gbm_paths(100.0, 0.05, 0.3, 20, 0.01, 50)                 # default seed
    d2 = gbm_paths(100.0, 0.05, 0.3, 20, 0.01, 50)
    assert np.array_equal(d1.paths, d2.paths) and d1.diagnostics["seed"] == 0
    fresh = gbm_paths(100.0, 0.05, 0.3, 20, 0.01, 50, seed=None)
    assert fresh.diagnostics["seed_drawn"] is True
    replay = gbm_paths(100.0, 0.05, 0.3, 20, 0.01, 50, seed=fresh.diagnostics["seed"])
    assert np.array_equal(fresh.paths, replay.paths)
    g = np.random.default_rng(5)
    assert gbm_paths(100.0, 0.05, 0.3, 2, 0.01, 2, seed=g).diagnostics["seed"] == "generator"


@pytest.mark.parametrize("n_steps, dt", [(1, 1.0), (250, 1.0 / 250)])
def test_gbm_paths_exact_lognormal_moments_for_any_step(n_steps, dt):
    """Exact log-Euler: ln(S_T/S0) ~ N((mu - sigma^2/2) T, sigma^2 T) whatever the step size."""
    S0, mu, sig, T, n = 100.0, 0.08, 0.3, 1.0, 40_000
    out = gbm_paths(S0, mu, sig, n_steps, dt, n, seed=2026)
    x = np.log(out.paths[:, -1] / S0)
    m_true, v_true = (mu - 0.5 * sig**2) * T, sig**2 * T
    assert_mc_within(x.mean(), np.sqrt(v_true / n), m_true, n_tests=3, label="E[ln S_T]")
    # sample variance of a normal: se = v sqrt(2/(n-1))
    assert_mc_within(x.var(ddof=1), v_true * np.sqrt(2 / (n - 1)), v_true, n_tests=3,
                     label="Var[ln S_T]")
    ST = out.paths[:, -1]
    se = ST.std(ddof=1) / np.sqrt(n)
    assert_mc_within(ST.mean(), se, S0 * np.exp(mu * T), n_tests=3, label="E[S_T] = S0 e^{mu T}")


def test_gbm_paths_drift_is_physical_not_r():
    """Two drifts with the same seed differ exactly by exp((mu1 - mu2) t) on every path."""
    a = gbm_paths(100.0, 0.10, 0.2, 5, 0.1, 4, seed=9)
    b = gbm_paths(100.0, 0.02, 0.2, 5, 0.1, 4, seed=9)
    assert_close(a.paths / b.paths, np.exp(0.08 * a.times)[None, :], rtol=1e-12)


def test_gbm_paths_antithetic_pairs():
    out = gbm_paths(100.0, 0.05, 0.2, 3, 0.5, 6, seed=4, antithetic=True)
    lr = out.log_returns() - (0.05 - 0.02) * 0.5
    assert_close(lr[:3], -lr[3:], atol=1e-13)
    with pytest.raises(ValueError, match="even"):
        gbm_paths(100.0, 0.05, 0.2, 3, 0.5, 5, seed=4, antithetic=True)


def test_gbm_paths_as_price_series():
    out = gbm_paths(100.0, 0.05, 0.2, 3, 1 / 365, 2, seed=4)
    ps = out.as_price_series(1, start=np.datetime64("2026-01-01"), step=np.timedelta64(1, "D"))
    assert ps.measure == "P" and ps.n == 4
    assert ps.dates[-1] == np.datetime64("2026-01-04")
    assert_close(ps.values, out.paths[1], rtol=1e-15)


@pytest.mark.parametrize("args, match", [
    ((0.0, 0.05, 0.2, 10, 0.1, 5), "S0"),
    ((100.0, np.nan, 0.2, 10, 0.1, 5), "mu"),
    ((100.0, 0.05, -0.2, 10, 0.1, 5), "sigma"),
    ((100.0, 0.05, 0.2, 0, 0.1, 5), "n_steps"),
    ((100.0, 0.05, 0.2, 2.5, 0.1, 5), "n_steps"),
    ((100.0, 0.05, 0.2, 10, 0.0, 5), "dt"),
    ((100.0, 0.05, 0.2, 10, 0.1, 0), "n_paths"),
    ((100.0, 0.05, 0.2, 10, 0.1, True), "n_paths"),
])
def test_gbm_paths_validation(args, match):
    with pytest.raises(ValueError, match=match):
        gbm_paths(*args)


def test_gbm_paths_measure_label_is_validated():
    assert gbm_paths(100.0, 0.03, 0.2, 2, 0.1, 2, measure="Q").measure == "Q"
    with pytest.raises(ValueError, match="measure"):
        gbm_paths(100.0, 0.03, 0.2, 2, 0.1, 2, measure="physical")


def test_synthetic_module_has_no_default_drift_helpers():
    """No function in dlab.data.synthetic defaults a drift argument (mu) to anything."""
    for name, fn in inspect.getmembers(synthetic, inspect.isfunction):
        if fn.__module__ != synthetic.__name__:
            continue
        p = inspect.signature(fn).parameters.get("mu")
        if p is not None:
            assert p.default is inspect.Parameter.empty, name


# ---------------------------------------------------------------- Phase 2 review fix round

@pytest.mark.parametrize("taus, strikes", [
    ([1.0, 0.5], [[90.0], [100.0, 110.0]]),                       # the review repro (M1)
    ([2.0, 0.25, 1.0], [[70.0], [95.0, 105.0], [80.0, 90.0, 120.0]]),
])
def test_bs_chain_unsorted_taus_keep_their_own_strike_sets(taus, strikes):
    """Review M1: strike set j belongs to taus[j] whatever order the expiries are given in."""
    snap = bs_chain(100.0, 0.05, 0.02, 0.2, taus, strikes)
    expect = sorted((t, k) for t, ks in zip(taus, strikes) for k in ks)
    got = sorted(set(zip(snap.tau.tolist(), snap.K.tolist())))
    assert got == expect
    # rows stay ordered by (tau, K, call then put)
    assert snap.tau.tolist() == [t for t, _ in expect for _ in range(2)]
    assert snap.K.tolist() == [k for _, k in expect for _ in range(2)]
    for i in range(snap.n):
        want = _bs_oracle(100.0, snap.K[i], snap.tau[i], 0.05, 0.02, 0.2, snap.right[i])
        assert_close(snap.mid[i], want, rtol=1e-12, atol=1e-13)


def test_bs_chain_seed_none_with_noise_is_replayable():
    """Review m4 / R3: the entropy drawn for seed=None is recorded so the chain can be replayed."""
    strikes = np.linspace(90.0, 110.0, 9)
    kw = dict(rel_spread=0.02, noise=0.05)
    fresh = bs_chain(100.0, 0.02, 0.0, 0.2, [0.5, 1.0], strikes, seed=None, **kw)
    info = fresh.diagnostics
    assert info["seed_drawn"] is True
    assert isinstance(info["seed"], int) and info["seed"] >= 0
    replay = bs_chain(100.0, 0.02, 0.0, 0.2, [0.5, 1.0], strikes, seed=info["seed"], **kw)
    assert np.array_equal(replay.mid, fresh.mid)
    assert replay.diagnostics["seed"] == info["seed"] and replay.diagnostics["seed_drawn"] is False
    # an integer seed and a Generator are recorded as R3 prescribes
    assert bs_chain(100.0, 0.02, 0.0, 0.2, [1.0], strikes, seed=7, **kw).diagnostics["seed"] == 7
    g = np.random.default_rng(1)
    assert bs_chain(100.0, 0.02, 0.0, 0.2, [1.0], strikes, seed=g,
                    **kw).diagnostics["seed"] == "generator"
    # the provenance survives subsetting and filtering
    assert fresh.subset(fresh.right == "call").diagnostics["seed"] == info["seed"]
    assert fresh.filter_quotes().snapshot.diagnostics["seed"] == info["seed"]
