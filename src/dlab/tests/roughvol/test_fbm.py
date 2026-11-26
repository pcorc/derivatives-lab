"""``dlab.roughvol.fbm``: fBM covariance (E15), fGn autocovariance, exact simulators (Phase 6 contract §7.1, §7.2
G02, G03, G04 deterministic parts; gate G6).

Goldens come from ``dlab.tests._p6_oracle.roughvol`` computed inside each test (never from the code under test).
The Davies-Harte and Cholesky simulators are checked stream-exactly against the oracle's own samplers driven by the
RF3 stream ``rf3_streams(seed)[0]`` (``make_rng(seed)`` then ``spawn(3)``), so the circulant embedding, the RF3 draw
shape ``(n_paths, 2, m)`` and the spacing scale h^H are all pinned. Monte Carlo checks of the sampled covariance live
in ``test_fbm_mc.py``.

Sources: SPEC_ROUGH_VOLATILITY §3.1 (E1, E15), §3.10, §5.3, §6.4, §9.1 test_fbm; catalog RV.C01; Phase 6 contract
RF2, RF3, §7.1, §7.2 (G02–G04, performance).
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from dlab.roughvol import fbm
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import roughvol as O


# --------------------------------------------------------------------------------------------- #
# E15 covariance and fGn autocovariance (G02)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("H", [0.02, 0.14, 0.5, 0.53, 0.95])
def test_fbm_cov_matches_oracle_on_a_grid(H):
    t = np.array([0.0, 0.25, 1.0, 2.5, 10.0, 3500.0])
    got = fbm.fbm_cov(t[:, None], t[None, :], H)
    assert isinstance(got, np.ndarray) and got.shape == (6, 6)
    assert_close(got, O.fbm_cov(t[:, None], t[None, :], H), rtol=1e-14, atol=1e-15, label="fbm_cov")
    # variance t^{2H} on the diagonal, symmetry
    assert_close(np.diag(got), t ** (2 * H), rtol=1e-14, atol=1e-300, label="Var W_t")
    assert_close(got, got.T, rtol=1e-15, atol=1e-300, label="symmetry")


def test_fbm_cov_R1_shapes():
    v = fbm.fbm_cov(1.0, 2.0, 0.14)
    assert type(v) is float
    assert_close(v, O.fbm_cov(1.0, 2.0, 0.14), rtol=1e-15)
    one = fbm.fbm_cov(np.array([1.0]), 2.0, 0.14)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    nan = fbm.fbm_cov(np.array([1.0, np.nan]), 2.0, 0.14)
    assert np.isnan(nan[1]) and np.isfinite(nan[0])


def test_G02_fgn_autocov_goldens():
    """G02: γ(0..5) at H .14; ρ(1) = 2^{2H−1} − 1 at H .10 / .14 / .30 / .53; E15 double difference = γ(2);
    H = ½ gives δ_{k0} (atol 1e-14)."""
    k = np.arange(6)
    assert_close(fbm.fgn_autocov(k, 0.14), O.fgn_autocov(k, 0.14), atol=1e-14, label="gamma H .14")
    Hs = np.array([0.10, 0.14, 0.30, 0.53])
    assert_close(fbm.fgn_autocov(1, Hs), O.fgn_rho1(Hs), atol=1e-14, label="rho1")
    dd = (fbm.fbm_cov(3.0, 1.0, 0.14) - fbm.fbm_cov(3.0, 0.0, 0.14) - fbm.fbm_cov(2.0, 1.0, 0.14)
          + fbm.fbm_cov(2.0, 0.0, 0.14))
    assert_close(dd, fbm.fgn_autocov(2, 0.14), atol=1e-14, label="E15 double difference")
    assert_close(O.fgn_autocov_via_fbm(2, 0.14), fbm.fgn_autocov(2, 0.14), atol=1e-14, label="oracle dd")
    assert_close(fbm.fgn_autocov(np.arange(4), 0.5), [1.0, 0.0, 0.0, 0.0], atol=1e-14, label="H = 1/2")


def test_fgn_autocov_spacing_and_symmetry():
    k = np.arange(-4, 5)
    assert_close(fbm.fgn_autocov(k, 0.3, h=0.25), 0.25 ** 0.6 * fbm.fgn_autocov(k, 0.3), rtol=1e-14, atol=1e-16)
    assert_close(fbm.fgn_autocov(k, 0.3), fbm.fgn_autocov(-k, 0.3), rtol=1e-15, atol=1e-300)
    assert_close(fbm.fgn_autocov(k, 0.3, h=0.25), O.fgn_autocov(k, 0.3, h=0.25), rtol=1e-14, atol=1e-16)
    assert type(fbm.fgn_autocov(0, 0.3)) is float


# --------------------------------------------------------------------------------------------- #
# Davies-Harte eigenvalues (G03)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("n", [100, 4096])
def test_G03_dh_min_eigenvalue_positive_and_equal_to_the_oracle(n):
    for H in O.GOLDENS["G03"].setup["H"]:
        d = fbm.simulate_fgn(n, H, seed=0).diagnostics
        lam = O.dh_eigenvalues(n, H)
        assert d["min_eig"] > 0.0, (n, H)
        assert d["n_clipped"] == 0
        assert d["m"] == 2 * n
        assert_close(d["min_eig"], lam.min(), rtol=1e-6, label=f"min eig n {n} H {H}")
        assert_close(d["max_eig"], lam.max(), rtol=1e-10, label=f"max eig n {n} H {H}")


def test_G03_dh_min_eigenvalue_n84000():
    """n 84000 (3500 days × 24 steps): λ_min 7.495e-7 at H .02, 7.974e-5 at H .14 (rel 1e-6)."""
    for H in (0.02, 0.14):
        d = fbm.simulate_fgn(84000, H, seed=0).diagnostics
        assert d["min_eig"] > 0.0
        assert_close(d["min_eig"], O.dh_eigenvalues(84000, H).min(), rtol=1e-6, label=f"H {H}")


# --------------------------------------------------------------------------------------------- #
# stream-exact samplers (RF3)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("n, H, n_paths, h, seed", [
    (1, 0.14, 3, 1.0, 0), (2, 0.30, 2, 1.0, 1), (257, 0.14, 3, 1.0, 11), (1000, 0.53, 2, 1.0 / 24.0, 5),
    (2000, 0.02, 1, 0.05, 123), (999, 0.95, 4, 2.0, 7)])
def test_davies_harte_is_the_rf3_stream_of_the_oracle(n, H, n_paths, h, seed):
    got = fbm.simulate_fgn(n, H, n_paths=n_paths, h=h, seed=seed)
    ref = O.fgn_davies_harte(n, H, n_paths=n_paths, h=h, rng=O.rf3_streams(seed)[0])
    assert got.increments.shape == (n_paths, n)
    assert got.method == "davies_harte"
    assert_close(got.increments, ref, rtol=1e-12, atol=1e-14, label="DH vs oracle")


@pytest.mark.parametrize("n, H, n_paths, h, seed", [(1, 0.14, 2, 1.0, 0), (64, 0.14, 3, 1.0, 3),
                                                    (500, 0.30, 2, 0.5, 9), (300, 0.9, 1, 1.0, 4)])
def test_cholesky_is_the_rf3_stream_of_the_oracle(n, H, n_paths, h, seed):
    got = fbm.simulate_fgn(n, H, n_paths=n_paths, h=h, method="cholesky", seed=seed)
    ref = O.fgn_cholesky(n, H, n_paths=n_paths, h=h, rng=O.rf3_streams(seed)[0])
    assert got.method == "cholesky"
    assert got.diagnostics["jitter"] == 0
    assert_close(got.increments, ref, rtol=1e-10, atol=1e-12, label="Cholesky vs oracle")


def test_batch_split_is_bit_identical():
    """G04: n_paths 4 vs 2 from the same seed share their first rows; the last two rows are the continuation of
    the same fGn stream (RF3 draw z of shape (n_paths, 2, m), C order)."""
    four = fbm.simulate_fgn(500, 0.14, n_paths=4, seed=7)
    two = fbm.simulate_fgn(500, 0.14, n_paths=2, seed=7)
    assert_close(four.increments[:2], two.increments, atol=1e-15, label="first rows")
    g = O.rf3_streams(7)[0]
    O.fgn_davies_harte(500, 0.14, n_paths=2, rng=g)                  # advances the stream by the first batch
    second = O.fgn_davies_harte(500, 0.14, n_paths=2, rng=g)
    assert_close(four.increments[2:], second, rtol=1e-12, atol=1e-14, label="continuation")


def test_levels_times_and_result_object():
    r = fbm.simulate_fgn(50, 0.3, n_paths=3, h=0.5, seed=2)
    assert r.increments.shape == (3, 50) and r.levels.shape == (3, 51) and r.times.shape == (51,)
    assert_close(r.levels[:, 0], 0.0, atol=1e-300, label="W_0")
    assert_close(r.levels[:, 1:], np.cumsum(r.increments, axis=1), rtol=1e-15, atol=1e-15, label="levels")
    assert_close(r.times, 0.5 * np.arange(51), rtol=1e-15, atol=1e-300, label="times")
    assert_close([r.H, r.h], [0.3, 0.5], rtol=1e-15, label="H, h")
    assert r.measure == "P"
    for a in (r.increments, r.levels, r.times):
        assert not a.flags.writeable
    with pytest.raises((AttributeError, TypeError)):
        r.H = 0.2                                                     # frozen
    with pytest.raises(TypeError):
        r.diagnostics["seed"] = 3                                     # read-only mapping
    for key in ("seed", "seed_drawn", "min_eig", "m", "n_clipped", "jitter", "fallback_used"):
        assert key in r.diagnostics, key
    assert {"increments", "levels", "times"} <= set(r.units)
    assert fbm.simulate_fgn(5, 0.3, measure="Q").measure == "Q"


def test_seed_policy_R3():
    a = fbm.simulate_fgn(64, 0.14, seed=None)
    assert a.diagnostics["seed_drawn"] is True
    b = fbm.simulate_fgn(64, 0.14, seed=a.diagnostics["seed"])
    assert_close(a.increments, b.increments, atol=1e-15, label="replay")
    g = np.random.default_rng(3)
    c = fbm.simulate_fgn(64, 0.14, seed=g)
    assert c.diagnostics["seed"] == "generator"
    d = fbm.simulate_fgn(64, 0.14)                                   # DEFAULT_SEED = 0
    e = fbm.simulate_fgn(64, 0.14, seed=0)
    assert d.diagnostics["seed"] == 0
    assert_close(d.increments, e.increments, atol=1e-15, label="default seed")


# --------------------------------------------------------------------------------------------- #
# eigenvalue failure path, clipping, Cholesky jitter (G04 deterministic parts)
# --------------------------------------------------------------------------------------------- #
def _injected(lam_min_rel):
    def fake(n, H):
        lam = O.dh_eigenvalues(n, H)
        lam = lam.copy()
        lam[1] = lam_min_rel * lam.max()
        return lam
    return fake


def test_non_psd_embedding_raises_without_fallback_and_routes_to_cholesky(monkeypatch):
    monkeypatch.setattr(fbm, "_dh_eigenvalues", _injected(-1e-6))
    with pytest.raises(ValueError, match="fallback"):
        fbm.simulate_fgn(40, 0.14, seed=1)
    r = fbm.simulate_fgn(40, 0.14, n_paths=2, fallback="cholesky", seed=1)
    assert r.method == "cholesky"
    assert r.diagnostics["fallback_used"] is True
    assert r.diagnostics["min_eig"] < 0.0
    ref = O.fgn_cholesky(40, 0.14, n_paths=2, rng=O.rf3_streams(1)[0])
    assert_close(r.increments, ref, rtol=1e-10, atol=1e-12, label="fallback draw")


def test_tiny_negative_eigenvalues_are_clipped_and_counted(monkeypatch):
    monkeypatch.setattr(fbm, "_dh_eigenvalues", _injected(-1e-12))
    r = fbm.simulate_fgn(40, 0.14, seed=1)
    assert r.method == "davies_harte"
    assert r.diagnostics["n_clipped"] == 1
    assert r.diagnostics["fallback_used"] is False


def test_cholesky_jitter_escalates_and_is_recorded(monkeypatch):
    """A singular (rank-one) covariance needs a jitter; a negative-definite one fails at every level and raises."""
    monkeypatch.setattr(fbm, "_toeplitz_cov", lambda n, H: np.ones((n, n)))
    r = fbm.simulate_fgn(30, 0.14, method="cholesky", seed=0)
    assert r.diagnostics["jitter"] > 0.0
    assert r.diagnostics["jitter"] in fbm._JITTER_LEVELS
    monkeypatch.setattr(fbm, "_toeplitz_cov", lambda n, H: -np.eye(n))
    with pytest.raises(ValueError, match="jitter"):
        fbm.simulate_fgn(30, 0.14, method="cholesky", seed=0)


def test_cholesky_size_limit():
    assert fbm.CHOLESKY_MAX_N == 5000
    with pytest.raises(ValueError, match=r"\bn\b"):
        fbm.simulate_fgn(fbm.CHOLESKY_MAX_N + 1, 0.14, method="cholesky")


def test_option_values_are_checked():
    with pytest.raises(ValueError, match="method"):
        fbm.simulate_fgn(10, 0.14, method="spectral")
    with pytest.raises(ValueError, match="fallback"):
        fbm.simulate_fgn(10, 0.14, fallback="jitter")
    with pytest.raises(ValueError, match="measure"):
        fbm.simulate_fgn(10, 0.14, measure="risk-neutral")


# --------------------------------------------------------------------------------------------- #
# performance (contract §7.2)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.performance
def test_dh_performance_n84000():
    """Davies-Harte n 84000 ≤ 1 s (contract measured 51 ms at 1e5)."""
    fbm.simulate_fgn(84000, 0.14, seed=0)                            # warm-up
    t0 = time.perf_counter()
    fbm.simulate_fgn(84000, 0.14, seed=1)
    elapsed = time.perf_counter() - t0
    print(f"simulate_fgn n 84000: {elapsed * 1e3:.1f} ms")
    assert elapsed < 1.0
