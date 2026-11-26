"""Closed-loop recovery of (H, ν) on exact fBM, the E1 intercept, the simulation SE and ``split_sample_H`` (Phase 6
contract §7.2 G05, G07, RV-23 simulation SE, ``split_sample_H``; ERRATA RV-09, RV-23, RV-27; gate G6).

Synthetic-recovery tests: the inputs are built with the library's own Davies-Harte simulator and the planted
(H, ν) is the golden (contract §13.4). Bands are the contract's (from the readers' 100–400-seed experiments, RV-09
clarification). ``split_sample_H`` is also compared with the oracle's independent implementation.

Sources: SPEC_ROUGH_VOLATILITY §3.2, §6.2 (validation: K_q intercept), §6.3 (split-sample stability), §8 Phase 1,
§9.5 (Table B.2 analogue); catalog RV.C02; ERRATA RV-09, RV-23, RV-27; Phase 6 contract RF13, RF14, §7.1, §7.2.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.roughvol import fbm, scaling
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import roughvol as O

PER_SEED = {0.10: 0.04, 0.14: 0.05, 0.30: 0.07}
MEAN_20 = {0.10: 0.008, 0.14: 0.010, 0.30: 0.014}
SD_400 = {0.10: 0.0087, 0.14: 0.0107, 0.30: 0.0159}


def _paths(H, n_seeds, base, T=3500, nu=0.3):
    """n_seeds independent planted log σ = ν W^H paths of T points (one Generator per seed)."""
    return [nu * fbm.simulate_fgn(T - 1, H, seed=g).levels[0] for g in independent_seeds(n_seeds, base=base)]


def _fit(x, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                   # R² warnings are tested separately
        return scaling.fit_scaling(x, input_scale="log_sigma", **kw)


@pytest.mark.parametrize("H", [0.10, 0.14, 0.30])
def test_G05_closed_loop_per_seed(H):
    """Non-slow G05: 3 seeds per H, |Ĥ − H| ≤ 0.04 / 0.05 / 0.07; ζ_q non-decreasing in q; ν̂ near 0.3."""
    for x in _paths(H, 3, base=8100 + int(H * 100)):
        fit = _fit(x)
        assert abs(fit.H - H) <= PER_SEED[H], (H, fit.H)
        assert np.all(np.diff(fit.zeta) >= 0.0), fit.zeta
        assert abs(fit.nu / 0.3 - 1.0) < 0.15, fit.nu


@pytest.mark.slow
@pytest.mark.parametrize("H", [0.10, 0.14, 0.30])
def test_G05_closed_loop_20_seeds(H):
    """Slow G05: 20 seeds per H, every seed within the per-seed bound and |mean error| ≤ 0.008 / 0.010 / 0.014."""
    errs = np.array([_fit(x).H - H for x in _paths(H, 20, base=8200 + int(H * 100))])
    print(f"H {H}: mean err {errs.mean():+.5f}, sd {errs.std(ddof=1):.5f}, max |err| {np.abs(errs).max():.4f}")
    assert np.all(np.abs(errs) <= PER_SEED[H])
    assert abs(errs.mean()) <= MEAN_20[H]


@pytest.mark.slow
def test_G05_spread_report_100_seeds():
    """Report the 100-seed sd of Ĥ − H (contract: 0.0087 / 0.0107 / 0.0159 at 400 seeds; RV-09 clarification); the
    sd must lie within [0.7, 1.4]× those (≈ ±4 standard errors of an sd from 100 seeds)."""
    for H in (0.10, 0.14, 0.30):
        errs = np.array([_fit(x).H - H for x in _paths(H, 100, base=8300 + int(H * 100))])
        sd = errs.std(ddof=1)
        print(f"H {H}: 100-seed sd {sd:.5f} (400-seed reader {SD_400[H]}), mean {errs.mean():+.5f}, "
              f"99th pct |err| {np.quantile(np.abs(errs), 0.99):.4f}")
        assert 0.7 * SD_400[H] <= sd <= 1.4 * SD_400[H]


@pytest.mark.slow
def test_G07_E1_intercept():
    """G07: the 100-seed mean of m(q, 1)/(K_q ν^q) at H .14, ν .3, T 3500 within 1 ± 0.01 for every q."""
    q = np.array(scaling.DEFAULT_Q_GRID)
    target = O.K_q(q) * 0.3**q
    ratios = np.array([scaling.m_q_delta(x, deltas=(1,))[:, 0] / target for x in _paths(0.14, 100, base=8400)])
    mean = ratios.mean(axis=0)
    print("G07 mean ratios:", mean)
    assert np.all(np.abs(mean - 1.0) <= 0.01), mean


@pytest.mark.slow
def test_RV23_simulation_se_band():
    """RV-23: the parametric-bootstrap SE (50 sims at H .14, T 3500) lies in [0.007, 0.015], 5–9× the descriptive
    OLS SE."""
    (x,) = _paths(0.14, 1, base=8500)
    fit = _fit(x, se_method="simulation", n_sims=50, seed=0)
    ols = _fit(x)
    print(f"simulation SE {fit.H_se:.5f} vs OLS descriptive {ols.H_se:.5f}")
    assert 0.007 <= fit.H_se <= 0.015
    assert fit.H_se > 3.0 * ols.H_se


def test_RV27_low_r2_fits_warn_and_never_raise():
    """At H .06 a share of exact-fBM fits has R² < 0.95 (RV-27): every such fit warns, every other fit does not, and
    every fit returns finite estimates."""
    for x in _paths(0.06, 8, base=8600):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = scaling.fit_scaling(x, input_scale="log_sigma")
        warned = any("R²" in str(w.message) for w in caught if issubclass(w.category, UserWarning))
        assert warned == bool(np.min(fit.r2) < 0.95), (fit.r2, warned)
        assert np.isfinite(fit.H) and np.isfinite(fit.nu)


# --------------------------------------------------------------------------------------------- #
# split_sample_H [X] (spec §6.3, Table B.2 analogue)
# --------------------------------------------------------------------------------------------- #
def test_split_sample_H_on_one_path():
    """One DH fBM path (H .14, ν .3, T 7000): both halves' Ĥ within the per-seed bound 0.05; each equals
    ``fit_scaling`` on its block (wiring, rtol 1e-14); the whole matches ``fit_scaling``; blocks follow
    ``numpy.array_split``; the result equals the oracle's ``split_sample_H`` (rtol 1e-10)."""
    (x,) = _paths(0.14, 1, base=8700, T=7000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        out = scaling.split_sample_H(x, n_splits=2, input_scale="log_sigma")
        bounds = O.split_block_bounds(7000, 2)
        assert tuple(out["block_bounds"]) == bounds
        for i, (a, b) in enumerate(bounds):
            f = scaling.fit_scaling(x[a:b], input_scale="log_sigma")
            assert_close([out["H"][i], out["nu"][i]], [f.H, f.nu], rtol=1e-14, label=f"block {i}")
            assert abs(out["H"][i] - 0.14) <= PER_SEED[0.14]
        full = scaling.fit_scaling(x, input_scale="log_sigma")
    assert_close([out["H_full"], out["nu_full"]], [full.H, full.nu], rtol=1e-14, label="full")
    ref = O.split_sample_H(x, n_splits=2)
    assert_close(out["H"], ref["H"], rtol=1e-10, label="oracle H")
    assert_close(out["nu"], ref["nu"], rtol=1e-10, label="oracle nu")
    assert out["H"].shape == (2,) and not out["H"].flags.writeable
    assert out["measure"] == "P" and "H" in out["units"]
    with pytest.raises(TypeError):
        out["H_full"] = 0.0


def test_split_sample_H_refuses_short_blocks():
    (x,) = _paths(0.14, 1, base=8701, T=7000)
    with pytest.raises(ValueError, match="n_splits"):
        scaling.split_sample_H(x, n_splits=24, input_scale="log_sigma")      # blocks of 291 < 10·30
    with pytest.raises(ValueError, match="n_splits"):
        scaling.split_sample_H(x, n_splits=0, input_scale="log_sigma")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        three = scaling.split_sample_H(x, n_splits=3, input_scale="log_sigma", deltas=tuple(range(1, 11)))
    assert three["H"].shape == (3,)
    assert tuple(three["block_bounds"]) == O.split_block_bounds(7000, 3)
