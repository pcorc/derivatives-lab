"""Long-memory diagnostics of ``dlab.roughvol.longmemory`` (Phase 6 contract §8.1, §8.2 rows G25, G26, G27, "E8
structure"; spec §3.9; gate G7 part B).

Rows covered:

* G25 V(t) (ERRATA RV-08, RV-26): V(t) = sample variance (ddof 1) of the overlapping t-sums of RV, slope of log V on
  log t (OLS) and γ = 2 − slope; on iid input the 20-seed mean slope (N 3500) lies in [0.94, 1.04] and one
  N = 1e5 path has |slope − 1| ≤ 0.05 (the exact expected slope 0.991755 at N 3500 is the oracle's); the RFSV
  daily reference (H .14, ν .3, m −5, α 5e-4, T 3500) 10-seed mean slope lies in [1.70, 1.90] (measured 1.805);
* G26 fractional differencing (ERRATA RV-25): π₀..₆ = 1, −0.4, −0.12, −0.064, −0.0416, −0.029952, −0.0229632;
  Σ_{j=0..100} π_j = Γ(100.6)/(Γ(0.6)Γ(101)) = 0.106298773939; the O(n log n) ``fracdiff`` equals the oracle's
  direct loop; on RFSV simulations the demeaned max |ACF| over lags 1..50 is ≤ 0.2 while the level lag-1 ACF is
  high (spec Fig 4.2; the undemeaned transient is larger, RV-25);
* G27 Bartlett SE (ERRATA RV-20): ρ̂ = (0.5, 0.25, 0.125), N 100 → SE 0.1 / 0.1224744871 / 0.1274754878
  (Σ_{j=1}^{k−1}); ``acf_bartlett`` uses ``econometrics.timeseries_tests.acf``; iid share outside the bands ≈ 0.05
  (within 3 se);
* E8 structure: the empirical autocovariance of log σ regressed on Δ^{2H} (never on log Δ) has R² ≥ 0.90 on RFSV
  simulations (Δ 1..100, H .14; 20 seeds, run in every suite because it is fast; contract measured min
  0.9345), with a negative slope;
  E9 (log E[σ_{t+Δ}σ_t] on Δ^{2H}) is reported.

Golden sources: ``dlab.tests._p6_oracle.roughvol`` (``vt_curve``, ``vt_slope``, ``vt_expected_iid_slope``,
``fracdiff_weights``, ``fracdiff_weights_gamma``, ``fracdiff_partial_sum``, ``fracdiff_direct``, ``acf_biased``,
``bartlett_se``, ``biased_autocov``, ``ols_line``), computed inside each test.

Sources: Phase 6 interface contract §0.5, §8.1, §8.2; SPEC_ROUGH_VOLATILITY §3.9, §6.8, §9.1; catalog RV.C07;
ERRATA RV-08, RV-20, RV-25, RV-26.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data.schemas import RVSeries
from dlab.roughvol import longmemory as L
from dlab.roughvol.rfsv import simulate_rfsv
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import roughvol as O

REF = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)


def reference_log_sigma(n_seeds: int, base: int, n_days: int = 3500) -> list[np.ndarray]:
    """The spec §3.10 daily reference simulations (log σ at the session points)."""
    out = []
    for g in independent_seeds(n_seeds, base=base):
        paths = simulate_rfsv(n_days, steps_per_day=1, seed=g, **REF)
        out.append(np.asarray(paths.log_sigma[0, 1:]))
    return out


# --------------------------------------------------------------------------------------------- #
# V(t) (G25)
# --------------------------------------------------------------------------------------------- #
def test_g25_vt_scan_against_the_oracle():
    rng = independent_seeds(1, base=7601)[0]
    rv = np.exp(math.log(1e-4) + 0.6 * rng.standard_normal(3500))
    scan = L.vt_scan(rv, t_max=100)
    assert scan.t.tolist() == list(range(1, 101)) and scan.V.shape == (100,)
    assert_close(scan.V, O.vt_curve(rv, 100), rtol=1e-10, label="V(t)")
    assert_close(scan.slope, O.vt_slope(rv, 100), rtol=1e-10, label="slope")
    assert_close(scan.gamma, 2.0 - scan.slope, rtol=1e-15)
    line = O.ols_line(np.log(scan.t.astype(float)), np.log(scan.V))
    assert_close(scan.intercept, line["intercept"], rtol=1e-10, atol=1e-12)
    assert scan.measure == "P" and scan.n == 3500 and scan.t_max == 100 and 0.0 < scan.r2 <= 1.0


def test_g25_iid_slope_rv26():
    """ERRATA RV-26: a ±0.05 band on one N 3500 path fails 35–40% of seeds; the 20-seed mean and one N = 1e5 path
    are the stated checks (exact expected slope 0.991755 at N 3500, the oracle's ``vt_expected_iid_slope``)."""
    slopes = [L.vt_scan(np.exp(-9.0 + 0.5 * g.standard_normal(3500))).slope
              for g in independent_seeds(20, base=7602)]
    assert 0.94 <= float(np.mean(slopes)) <= 1.04, np.mean(slopes)
    assert abs(O.vt_expected_iid_slope(3500) - 0.991755) < 5e-7          # documentation of the band's centre
    big = np.exp(-9.0 + 0.5 * independent_seeds(1, base=7603)[0].standard_normal(100_000))
    assert abs(L.vt_scan(big).slope - 1.0) <= 0.05


def test_g25_rfsv_reference_slope_rv08():
    """ERRATA RV-08: on the RFSV daily reference the V(t) slope is ≈ 1.8 (a spurious long-memory γ ≈ 0.2);
    10-seed mean in [1.70, 1.90] (measured 1.805)."""
    slopes = [L.vt_scan(np.exp(2.0 * x)).slope for x in reference_log_sigma(10, 7604)]
    assert 1.70 <= float(np.mean(slopes)) <= 1.90, slopes


def test_vt_scan_input_policy():
    rv = np.full(300, 1e-4)
    with pytest.raises(ValueError, match=r"^rv"):
        L.vt_scan(rv)                                          # a constant series has V(t) = 0
    good = np.exp(-9.0 + 0.3 * np.random.default_rng(0).standard_normal(300))
    for t_max in (1, 0, 299, True, 2.0):
        with pytest.raises(ValueError, match=r"^t_max"):
            L.vt_scan(good, t_max=t_max)
    bad = good.copy()
    bad[3] = -1e-4
    with pytest.raises(ValueError, match=r"^rv"):
        L.vt_scan(bad)
    with pytest.raises(ValueError, match=r"^rv"):
        L.vt_scan(RVSeries(np.busday_offset("2010-01-04", np.arange(300), roll="forward"), good, "x", measure="Q"))
    s = RVSeries(np.busday_offset("2010-01-04", np.arange(300), roll="forward"), good, "x")
    assert_close(L.vt_scan(s, t_max=20).V, L.vt_scan(good, t_max=20).V, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# fractional differencing (G26)
# --------------------------------------------------------------------------------------------- #
def test_g26_fracdiff_weights():
    w = L.fracdiff_weights(0.4, 7)
    assert_close(w, O.fracdiff_weights(0.4, 7), rtol=1e-14, label="recursion")
    assert_close(w, [1.0, -0.4, -0.12, -0.064, -0.0416, -0.029952, -0.0229632], rtol=1e-14, label="printed")
    assert_close(L.fracdiff_weights(0.4, 101).sum(), O.fracdiff_partial_sum(0.4, 100), rtol=1e-12,
                 label="partial sum = Gamma ratio")
    for d in (0.1, 0.25, 0.45, -0.3):
        assert_close(L.fracdiff_weights(d, 300), O.fracdiff_weights_gamma(d, 300), rtol=1e-11, atol=1e-16,
                     label=f"Gamma form d {d}")


def test_fracdiff_weights_r1_over_d():
    out = L.fracdiff_weights(np.array([0.2, 0.4]), 5)
    assert out.shape == (2, 5)
    assert_close(out[1], O.fracdiff_weights(0.4, 5), rtol=1e-14)
    assert L.fracdiff_weights(0.4, 1).tolist() == [1.0]
    with pytest.raises(ValueError, match=r"^n"):
        L.fracdiff_weights(0.4, 0)
    with pytest.raises(ValueError, match=r"^d"):
        L.fracdiff_weights(float("inf"), 4)
    assert np.isnan(L.fracdiff_weights(np.array([np.nan, 0.4]), 3)[0]).all()


@pytest.mark.parametrize("demean", [True, False])
def test_g26_fracdiff_equals_the_direct_loop(demean):
    x = reference_log_sigma(1, 7605, n_days=900)[0]
    got = L.fracdiff(x, 0.4, demean=demean)
    assert_close(got, O.fracdiff_direct(x, 0.4, demean=demean), atol=1e-12, rtol=1e-12)
    assert got.shape == x.shape


def test_g26_whiteness_after_demeaned_fracdiff_rv25():
    """Spec Fig 4.2 qualitatively (ERRATA RV-25): demeaned (1 − L)^0.4 log σ is close to white (max |ACF| over
    lags 1..50 ≤ 0.2) while log σ itself is strongly autocorrelated; without demeaning the transient −m·Σπ_j
    dominates the low lags."""
    for x in reference_log_sigma(3, 7606):
        level = L.acf_bartlett(x, 50)
        white = L.acf_bartlett(L.fracdiff(x, 0.4), 50)
        raw = L.acf_bartlett(L.fracdiff(x, 0.4, demean=False), 50)
        assert level.rho[0] > 0.6, level.rho[0]
        assert white.max_abs_rho <= 0.2, white.max_abs_rho
        assert raw.rho[0] > white.rho[0]


# --------------------------------------------------------------------------------------------- #
# Bartlett bands (G27)
# --------------------------------------------------------------------------------------------- #
def test_g27_bartlett_se():
    rho = [0.5, 0.25, 0.125]
    assert_close(L.bartlett_se(rho, 100), O.bartlett_se(np.array(rho), 100), rtol=1e-12)
    assert_close(L.bartlett_se(rho, 100), [0.1, math.sqrt(1.5 / 100), math.sqrt((1 + 2 * (0.25 + 0.0625)) / 100)],
                 rtol=1e-12, label="printed")


def test_acf_bartlett_wiring_and_bands():
    x = reference_log_sigma(1, 7607, n_days=1200)[0]
    bands = L.acf_bartlett(x, 30)
    from dlab.econometrics.timeseries_tests import acf
    assert_close(bands.rho, acf(x, 30)[1:], rtol=1e-15, label="rho from econometrics acf")
    assert_close(bands.rho, O.acf_biased(x, 30)[1:], rtol=1e-12, label="rho oracle")
    assert_close(bands.se, O.bartlett_se(bands.rho, x.size), rtol=1e-12)
    assert_close(bands.upper, bands.z * bands.se, rtol=1e-15)
    assert_close(bands.lower, -bands.upper, rtol=1e-15)
    assert_close(bands.z, 1.959963984540054, rtol=1e-12)
    assert bands.lags.tolist() == list(range(1, 31)) and bands.n == 1200 and bands.measure == "P"
    assert bands.outside.dtype == bool and bands.share_outside == float(bands.outside.mean())


def test_g27_iid_share_outside_the_bands():
    shares = [L.acf_bartlett(g.standard_normal(3400), 50).outside for g in independent_seeds(20, base=7608)]
    hits = np.concatenate(shares)
    se = math.sqrt(0.05 * 0.95 / hits.size)
    assert abs(hits.mean() - 0.05) <= 3.0 * se, hits.mean()


def test_acf_bartlett_input_policy():
    with pytest.raises(ValueError, match=r"^x"):
        L.acf_bartlett(np.ones(50), 5)
    for bad in (0, 50, True):
        with pytest.raises(ValueError, match=r"^nlags"):
            L.acf_bartlett(np.arange(50.0) % 7, bad)
    with pytest.raises(ValueError, match=r"^rho"):
        L.bartlett_se([0.5, np.nan], 10)
    with pytest.raises(ValueError, match=r"^n"):
        L.bartlett_se([0.5], 0)


# --------------------------------------------------------------------------------------------- #
# E8 / E9 covariance structure
# --------------------------------------------------------------------------------------------- #
def test_covariance_structure_wiring_against_the_oracle():
    x = reference_log_sigma(1, 7609)[0]
    cs = L.covariance_structure(x, H=0.14)
    d = np.arange(1, 101)
    assert cs.deltas.tolist() == d.tolist()
    assert_close(cs.x, d ** 0.28, rtol=1e-15)
    assert_close(cs.autocov, O.biased_autocov(x, 100)[1:], rtol=1e-11, label="autocov")
    e8 = O.ols_line(d ** 0.28, O.biased_autocov(x, 100)[1:])
    assert_close(cs.e8_slope, e8["slope"], rtol=1e-9)
    assert_close(cs.e8_intercept, e8["intercept"], rtol=1e-9)
    sig = np.exp(x)
    mp = np.array([np.mean(sig[k:] * sig[:-k]) for k in d])
    assert_close(cs.mean_product, mp, rtol=1e-12)
    e9 = O.ols_line(d ** 0.28, np.log(mp))
    assert_close(cs.e9_slope, e9["slope"], rtol=1e-9)
    assert cs.measure == "P" and cs.H == 0.14


def check_e8(seeds: list[np.ndarray]) -> list[float]:
    r2 = []
    for x in seeds:
        cs = L.covariance_structure(x, H=0.14)
        assert cs.e8_slope < 0.0 and cs.e9_slope < 0.0
        r2.append(cs.e8_r2)
    return r2


def test_e8_structure_20_seeds():
    """Contract §8.2 lists this row as ``slow``; 20 daily reference paths take about 0.15 s, so it always runs."""
    r2 = check_e8(reference_log_sigma(20, 7611))
    print(f"\nE8 R^2 over 20 seeds: min {min(r2):.4f}, median {np.median(r2):.4f}")
    assert min(r2) >= 0.90, r2


def test_covariance_structure_input_policy():
    x = reference_log_sigma(1, 7612, n_days=400)[0]
    for H in (0.0, 1.0, float("nan"), True):
        with pytest.raises(ValueError, match=r"^H"):
            L.covariance_structure(x, H=H)
    for deltas in ((1, 2), (0, 1, 2), (1, 1, 2), (1, 2, 400)):
        with pytest.raises(ValueError, match=r"^deltas"):
            L.covariance_structure(x, H=0.14, deltas=deltas)
    bad = x.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError, match=r"^log_sigma"):
        L.covariance_structure(bad, H=0.14)
