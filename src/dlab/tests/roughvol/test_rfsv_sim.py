"""``dlab.roughvol.rfsv`` simulation: the Euler fOU / RFSV scheme, price paths, daily proxies (Phase 6 contract §7.1,
§7.2 G29, ``DailyProxy.to_rvseries``, performance; gate G6).

The Euler path is checked stream-exactly against the oracle's Python-loop scheme driven by the RF3 fGn stream
(``rf3_streams(seed)[0]``; rtol 1e-10 because ``lfilter`` and the loop round differently near φ = 1, contract §13.4).
The ensemble variance is compared with the exact variance of the discrete scheme (ERRATA RV-22), not with the
continuous stationary variance.

Sources: SPEC_ROUGH_VOLATILITY §3.3 (E5–E7, Prop 3.1), §3.10, §6.4, §9.1 test_rfsv; catalog RV.C03; ERRATA RV-10,
RV-17, RV-22; Phase 6 contract RF3, RF9, RF12, §7.1, §7.2 (G29, to_rvseries, performance).
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from dlab.data.schemas import RVSeries
from dlab.roughvol import fbm, rfsv
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.tests._p6_oracle import roughvol as O

REF = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)


# --------------------------------------------------------------------------------------------- #
# the Euler scheme vs the oracle loop (stream-exact)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_days, H, nu, alpha, m, X0, spd, n_paths, seed", [
    (300, 0.14, 0.3, 5e-4, -5.0, None, 1, 2, 0),
    (40, 0.30, 0.3, 0.5, -2.0, -1.5, 20, 3, 4),
    (100, 0.53, 0.3, 0.5, 0.0, 0.2, 8, 1, 9),
    (50, 0.14, 0.3, 0.0, -5.0, -4.0, 24, 2, 2),
])
def test_euler_path_is_the_oracle_loop_on_the_rf3_stream(n_days, H, nu, alpha, m, X0, spd, n_paths, seed):
    p = rfsv.simulate_rfsv(n_days, H=H, nu=nu, alpha=alpha, m=m, X0=X0, steps_per_day=spd, n_paths=n_paths,
                           seed=seed)
    ref = O.fou_euler_paths(n_days, H=H, nu=nu, alpha=alpha, m=m, x0=X0, steps_per_day=spd, n_paths=n_paths,
                            rng=O.rf3_streams(seed)[0])
    assert p.log_sigma.shape == (n_paths, n_days * spd + 1)
    assert_close(p.log_sigma, ref, rtol=1e-10, atol=1e-12, label="Euler vs loop")
    assert_close(p.sigma, np.exp(p.log_sigma), rtol=1e-15, atol=1e-300, label="sigma = exp(X)")
    assert_close(p.times, np.arange(n_days * spd + 1) / spd, rtol=1e-15, atol=1e-300, label="times (sessions)")
    assert_close(p.log_sigma[:, 0], m if X0 is None else X0, rtol=1e-15, atol=1e-300, label="X0")


def test_G29_alpha_zero_is_exact_fbm():
    """α = 0: X − X0 = ν W^H on the step grid (W^H from ``simulate_fgn`` with the same seed and spacing; 1e-12)."""
    spd, n_days, seed = 8, 200, 3
    p = rfsv.simulate_rfsv(n_days, H=0.14, nu=0.3, alpha=0.0, m=-5.0, steps_per_day=spd, n_paths=2, seed=seed)
    W = fbm.simulate_fgn(n_days * spd, 0.14, n_paths=2, h=1.0 / spd, seed=seed).levels
    assert_close(p.log_sigma - (-5.0), 0.3 * W, atol=1e-12, label="X - X0 = nu W")
    Wo = O.fbm_levels(O.fgn_davies_harte(n_days * spd, 0.14, n_paths=2, h=1.0 / spd, rng=O.rf3_streams(seed)[0]))
    assert_close(p.log_sigma - (-5.0), 0.3 * Wo, atol=1e-12, label="vs oracle fBM")


def test_G29_prop31_sup_distance_falls_linearly_in_alpha():
    """Prop 3.1: sup_t |X^α_t − X_0 − νW^H_t| over T 3500 (H .14, ν .3, X0 = m = −5, one seed) falls by a factor in
    [5, 12] per decade of α (5e-4 → 5e-5 → 5e-6; reader 0.470 / 0.0818 / 0.00876); α = 0 gives 0 (1e-12)."""
    kw = dict(H=0.14, nu=0.3, m=-5.0, X0=-5.0, steps_per_day=1, seed=0)
    base = rfsv.simulate_rfsv(3500, alpha=0.0, **kw).log_sigma[0]
    sups = []
    for a in (5e-4, 5e-5, 5e-6):
        X = rfsv.simulate_rfsv(3500, alpha=a, **kw).log_sigma[0]
        sups.append(float(np.max(np.abs(X - base))))
    print("Prop 3.1 sup distances:", sups)
    for r in (sups[0] / sups[1], sups[1] / sups[2]):
        assert 5.0 <= r <= 12.0, (sups, r)
    assert_close(rfsv.simulate_rfsv(3500, alpha=0.0, **kw).log_sigma[0], base, atol=1e-12, label="alpha 0")


def test_G29_ensemble_variance_is_the_exact_discrete_scheme_variance():
    """H .3, α .5, ν .3, δt .05 (20 steps per day), t 40 days (step 800), 4000 paths: the ensemble variance of X_800
    (known mean m) within z_B(1, .01) of the exact Euler-scheme variance ν²δt^{2H} b'Γb = 0.061998 (RV-22; the
    continuous stationary 0.060944 is NOT the target)."""
    target = O.fou_euler_variance(800, H=0.3, nu=0.3, alpha=0.5, dt=0.05)
    vals = []
    for g in independent_seeds(4, base=7001):
        p = rfsv.simulate_rfsv(40, H=0.3, nu=0.3, alpha=0.5, m=-1.0, steps_per_day=20, n_paths=1000, seed=g)
        vals.append(p.log_sigma[:, 800] - (-1.0))
    x = np.concatenate(vals)
    est = float(np.mean(x * x))
    assert_mc_within(est, target * np.sqrt(2.0 / x.size), target, n_tests=1, alpha=0.01, label="Var X_800")


def test_G29_step_increment_variance():
    """α = 0, steps_per_day 8: Var(X_{i+1} − X_i) = ν² (1/spd)^{2H} (per-path means, SE across paths)."""
    (g,) = independent_seeds(1, base=7002)
    p = rfsv.simulate_rfsv(50, H=0.14, nu=0.3, alpha=0.0, m=-5.0, steps_per_day=8, n_paths=300, seed=g)
    inc = np.diff(p.log_sigma, axis=1)
    per_path = np.mean(inc * inc, axis=1)
    target = 0.3**2 * (1.0 / 8) ** 0.28
    assert_mc_within(per_path.mean(), per_path.std(ddof=1) / np.sqrt(per_path.size), target, label="step var")


# --------------------------------------------------------------------------------------------- #
# prices (RF12) and stream independence
# --------------------------------------------------------------------------------------------- #
def test_price_stream_is_independent_of_the_fgn_stream():
    kw = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0, steps_per_day=4, n_paths=2, seed=11)
    a = rfsv.simulate_rfsv(60, S0=100.0, mu=0.0, **kw)
    b = rfsv.simulate_rfsv(60, S0=100.0, mu=0.05, **kw)
    c = rfsv.simulate_rfsv(60, **kw)
    assert c.prices is None
    assert_close(a.log_sigma, b.log_sigma, atol=1e-15, label="mu leaves log sigma unchanged")
    assert_close(a.log_sigma, c.log_sigma, atol=1e-15, label="prices leave log sigma unchanged")
    assert a.prices.shape == a.log_sigma.shape


def test_price_recipe_on_the_rf3_price_stream():
    """P_{n+1} = P_n (1 + μ δt + σ_n √δt U_n), U from the RF3 price stream ``rf3_streams(seed)[1]`` (in-test numpy)."""
    spd, n_days, seed, mu = 4, 60, 11, 0.03
    p = rfsv.simulate_rfsv(n_days, H=0.14, nu=0.3, alpha=5e-4, m=-3.0, steps_per_day=spd, n_paths=2, S0=100.0,
                           mu=mu, seed=seed)
    n = n_days * spd
    U = O.rf3_streams(seed)[1].standard_normal((2, n))
    dt = 1.0 / spd
    fac = 1.0 + mu * dt + p.sigma[:, :-1] * np.sqrt(dt) * U
    P = 100.0 * np.concatenate([np.ones((2, 1)), np.cumprod(fac, axis=1)], axis=1)
    assert_close(p.prices, P, rtol=1e-13, label="price recipe")
    assert_close(p.prices[:, 0], 100.0, rtol=1e-15, label="S0")


def test_price_inputs_are_checked():
    kw = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)
    with pytest.raises(ValueError, match=r"\bmu\b"):
        rfsv.simulate_rfsv(10, S0=100.0, **kw)
    with pytest.raises(ValueError, match=r"\bS0\b"):
        rfsv.simulate_rfsv(10, mu=0.0, **kw)
    with pytest.raises(ValueError, match=r"\brho\b"):
        rfsv.simulate_rfsv(10, S0=100.0, mu=0.0, rho=-0.5, **kw)
    with pytest.raises(ValueError, match=r"\bS0\b"):
        rfsv.simulate_rfsv(10, S0=-1.0, mu=0.0, **kw)


def test_nonpositive_price_factor_gives_nan_and_a_diagnostic():
    """A huge σ (X0 = m = 3, σ ≈ 20 per session) makes the Euler price factor negative: that path is NaN from the
    failing step on, counted in the diagnostics (never a negative price)."""
    p = rfsv.simulate_rfsv(30, H=0.14, nu=0.3, alpha=0.0, m=3.0, n_paths=4, S0=100.0, mu=0.0, seed=1)
    bad = p.diagnostics["n_nonpositive_price_paths"]
    assert bad >= 1
    assert np.all((p.prices > 0) | np.isnan(p.prices))
    assert int(np.sum(np.isnan(p.prices[:, -1]))) == bad


def test_sigma_overflow_is_recorded_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = rfsv.simulate_rfsv(5, H=0.14, nu=0.0, alpha=0.0, m=800.0, seed=0)
    assert np.all(np.isinf(p.sigma))
    assert p.diagnostics["n_sigma_nonfinite"] == p.sigma.size


def test_rfsv_paths_object():
    p = rfsv.simulate_rfsv(20, H=0.14, nu=0.3, alpha=5e-4, m=-5.0, steps_per_day=3, n_paths=2, seed=0)
    for a in (p.times, p.log_sigma, p.sigma):
        assert not a.flags.writeable
    assert p.steps_per_day == 3 and p.n_days == 20 and p.measure == "P"
    assert_close([p.H, p.nu, p.alpha, p.m], [0.14, 0.3, 5e-4, -5.0], rtol=1e-15, label="parameters")
    for key in ("seed", "seed_drawn", "min_eig", "dt", "n_steps", "X0"):
        assert key in p.diagnostics, key
    assert {"times", "log_sigma", "sigma", "nu", "alpha"} <= set(p.units)
    with pytest.raises(TypeError):
        p.diagnostics["dt"] = 1.0
    assert rfsv.simulate_rfsv(5, H=0.14, nu=0.3, alpha=0.0, m=0.0, measure="Q").measure == "Q"


def test_euler_overshoot_is_refused():
    with pytest.raises(ValueError, match=r"\balpha\b"):
        rfsv.simulate_rfsv(10, H=0.14, nu=0.3, alpha=2.0, m=0.0, steps_per_day=1)
    rfsv.simulate_rfsv(10, H=0.14, nu=0.3, alpha=2.0, m=0.0, steps_per_day=2)    # α·δt = 1 is allowed


# --------------------------------------------------------------------------------------------- #
# daily proxies (RF9, RV-10) and to_rvseries
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kind, k, tag, delta", [("point", None, "rfsv_point", 0.0),
                                                 ("last_k", 8, "rfsv_last_8", 8 / 24),
                                                 ("full", None, "rfsv_full_day", 1.0)])
def test_daily_proxy_matches_the_oracle(kind, k, tag, delta):
    p = rfsv.simulate_rfsv(30, steps_per_day=24, n_paths=2, seed=5, **REF)
    d = rfsv.daily_proxy(p, kind=kind, k=k)
    ref = O.daily_proxy(p.log_sigma, 24, kind=kind, k=k)
    assert d.values.shape == (2, 30)
    assert_close(d.values, ref, rtol=1e-14, label=kind)
    assert d.kind == kind and d.estimator == tag and d.measure == "P"
    assert_close(d.delta, delta, rtol=1e-15, atol=1e-300, label="delta")
    assert not d.values.flags.writeable
    assert d.units["values"].startswith("decimal")


def test_daily_proxy_with_one_step_per_day_is_a_point_sample():
    """With steps_per_day = 1 there is nothing to average (ERRATA RV-10): every kind equals the point proxy and
    reports δ = 0 (an averaged-proxy δ would make the bias context claim a bias that does not exist)."""
    p = rfsv.simulate_rfsv(30, n_paths=1, seed=5, **REF)
    point = rfsv.daily_proxy(p, kind="point")
    full = rfsv.daily_proxy(p, kind="full")
    assert_close(full.values, point.values, rtol=1e-15, label="full = point")
    assert_close(full.delta, 0.0, atol=1e-300, label="delta")
    assert full.diagnostics["n_avg_steps"] == 1


def test_daily_proxy_options_are_checked():
    p = rfsv.simulate_rfsv(10, steps_per_day=4, seed=0, **REF)
    with pytest.raises(ValueError, match=r"\bk\b"):
        rfsv.daily_proxy(p, kind="last_k")
    with pytest.raises(ValueError, match=r"\bk\b"):
        rfsv.daily_proxy(p, kind="last_k", k=5)
    with pytest.raises(ValueError, match=r"\bk\b"):
        rfsv.daily_proxy(p, kind="full", k=2)
    with pytest.raises(ValueError, match="kind"):
        rfsv.daily_proxy(p, kind="mean")
    with pytest.raises(ValueError, match="paths"):
        rfsv.daily_proxy(p.log_sigma, kind="full")


def test_to_rvseries():
    p = rfsv.simulate_rfsv(25, steps_per_day=8, n_paths=3, seed=2, **REF)
    d = rfsv.daily_proxy(p, kind="full")
    rv = d.to_rvseries(path=1)
    assert isinstance(rv, RVSeries)
    assert rv.estimator == "rfsv_full_day" and rv.measure == "P"
    assert_close(rv.values, d.values[1], rtol=1e-15, atol=1e-300, label="values")
    expected = np.busday_offset(np.datetime64("2000-01-03"), np.arange(25), roll="forward")
    assert rv.dates.dtype == np.dtype("datetime64[D]")
    assert np.all(rv.dates == expected)
    assert np.all(np.is_busday(rv.dates))
    given = np.arange(np.datetime64("2026-01-05"), np.datetime64("2026-01-30"))
    rv2 = d.to_rvseries(path=0, dates=given)
    assert np.all(rv2.dates == given)
    for bad in (3, -4):
        with pytest.raises(ValueError, match="path"):
            d.to_rvseries(path=bad)
    with pytest.raises(ValueError, match="path"):
        d.to_rvseries(path=True)


# --------------------------------------------------------------------------------------------- #
# performance (contract §7.2)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.performance
def test_simulate_rfsv_performance():
    """3500 days × 24 steps (one path) ≤ 0.5 s (contract: lfilter 1.1 ms per path)."""
    rfsv.simulate_rfsv(3500, steps_per_day=24, seed=0, **REF)
    t0 = time.perf_counter()
    rfsv.simulate_rfsv(3500, steps_per_day=24, seed=1, **REF)
    elapsed = time.perf_counter() - t0
    print(f"simulate_rfsv 3500 x 24: {elapsed * 1e3:.1f} ms")
    assert elapsed < 0.5
