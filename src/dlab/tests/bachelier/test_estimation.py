"""BL-G11: sigma_n and k estimators with explicit day units (contract §3.2; spec §3.12; ERRATA BA-14, BA-16).

Seeded ABM recovers sigma_n within 4 SE (SE ~ sigma/sqrt(2n)); trading-day differences recover a_1 = 5.4519 with
dt = 1 and k = 5 with dt = 365/307 (the errata MC 5.4493 -> 4.9976 re-run with the oracle's own estimator on the
same data); a drift of 5 c per step biases the undemeaned ratio to 1.0662 (oracle closed form) while the demeaned
estimator does not. Wiring: library estimators equal the oracle's sample statistics on the same increments.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G11; SPEC_bachelier_1900 §3.0, §3.12; catalog BA.C13; ERRATA
BA-06, BA-14, BA-16.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.bachelier import estimation as E
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p8_oracle import bachelier as O

SQ2PI = math.sqrt(2.0 * math.pi)
T2C = 365.0 / 307.0
#: asymptotic sd of the normality ratio sqrt(pi/2) MAD/SD per sqrt(n): sqrt(pi/2 - 1 ... ) (Geary): measured
#: constant 0.3335 (= 0.2661 sqrt(pi/2)); used only to size the 4-sigma bands
RATIO_SD = 0.3335


def _levels(dX):
    return np.concatenate([[0.0], np.cumsum(dX)])


def test_paper_constants_and_converters():
    assert E.TRADING_DAYS_1900 == 307
    assert_close(E.TRADING_TO_CALENDAR_1900, T2C, rtol=1e-15)
    assert_close(E.sigma_n_from_k(5.0), 5.0 * SQ2PI, rtol=1e-15)
    assert_close(E.k_from_sigma_n(E.sigma_n_from_k(np.array([0.0, 1.0, 5.0]))), [0.0, 1.0, 5.0], rtol=1e-15,
                 atol=1e-300)
    assert_close(E.per_sqrt_day_to_per_sqrt_year(5.0), 5.0 * math.sqrt(365.0), rtol=1e-15)
    assert_close(E.per_sqrt_day_to_per_sqrt_year(np.array([2.0]), days_per_year=252), [2.0 * math.sqrt(252.0)],
                 rtol=1e-15)


def test_wiring_estimators_equal_the_oracle_sample_statistics():
    dX = O.simulate_increments(1000, k=5.0, dt=T2C, drift_per_unit=0.3, seed=11)
    X = _levels(dX)
    for dt in (1.0, T2C):
        assert_close(E.sigma_n_hat(X, dt=dt), O.sigma_hat(dX, dt), rtol=1e-13)
        assert_close(E.k_hat(X, dt=dt), O.k_hat(dX, dt), rtol=1e-13)
    assert_close(E.normality_ratio(X, dt=1.0), O.normality_ratio(dX, 1.0), rtol=1e-13)


@pytest.mark.replication
def test_seeded_abm_recovers_sigma_n_within_four_standard_errors():
    """BL-G11 (z <= 4): sigma_n per sqrt(year) on daily ACT/365F steps, three independent cells."""
    sigma_true, dt, n = 20.0, 1.0 / 365.0, 5000
    for rng in independent_seeds(3):
        dX = sigma_true * math.sqrt(dt) * rng.standard_normal(n)
        est = E.sigma_n_hat(_levels(dX), dt=dt)
        assert abs(est - sigma_true) <= 4.0 * sigma_true / math.sqrt(2.0 * n)


@pytest.mark.replication
def test_trading_day_differences_recover_a1_with_dt_one_and_k_with_the_calendar_step():
    """BA-14 / BA-16: k = 5 per sqrt(calendar day); one trading day = 365/307 calendar days."""
    n = 20000
    dX = O.simulate_increments(n, k=5.0, dt=T2C, seed=20261130)
    X = _levels(dX)
    a1 = O.recompute("BL-G11")["a1_undemeaned_target"]
    se_dt1 = a1 * math.sqrt(math.pi / 2.0 - 1.0) / math.sqrt(n)        # sd(|Z|)/E|Z| = sqrt(pi/2 - 1)
    k_dt1 = E.k_hat(X, dt=1.0)
    k_cal = E.k_hat(X, dt=E.TRADING_TO_CALENDAR_1900)
    assert abs(k_dt1 - a1) <= 4.0 * se_dt1
    assert abs(k_cal - 5.0) <= 4.0 * se_dt1 / math.sqrt(T2C)
    assert_close(k_cal * math.sqrt(T2C), k_dt1, rtol=1e-14)           # the unit conversion, exactly
    assert_close(k_cal, O.k_hat(dX, T2C), rtol=1e-13)                 # the errata re-run by the oracle
    assert_close(a1, 5.451892060177881, rtol=1e-12)


@pytest.mark.replication
def test_drift_biases_only_the_undemeaned_ratio():
    """5 c per step: undemeaned ratio -> 1.0662 (oracle closed form), demeaned ratio -> 1 (4-sigma bands)."""
    n = 200000
    sd = 5.0 * SQ2PI * math.sqrt(T2C)
    dX = O.simulate_increments(n, k=5.0, dt=T2C, drift_per_unit=5.0 / T2C, seed=7)
    X = _levels(dX)
    band = 4.0 * RATIO_SD / math.sqrt(n)
    expected_biased = O.undemeaned_ratio_expected(5.0, sd)
    assert_close(expected_biased, 1.06619550600933, rtol=1e-12)
    assert abs(O.normality_ratio(dX, T2C, demean=False) - expected_biased) <= band
    assert abs(E.normality_ratio(X, dt=T2C) - 1.0) <= band
    k_biased = O.k_hat_undemeaned(dX, T2C)
    assert k_biased > E.k_hat(X, dt=T2C) * 1.03


def test_point_in_time_estimates_use_only_the_supplied_history():
    rng = independent_seeds(1)[0]
    X = _levels(rng.standard_normal(400))
    origin = 250
    before = (E.sigma_n_hat(X[:origin + 1], dt=1.0), E.k_hat(X[:origin + 1], dt=1.0))
    Y = X.copy()
    Y[origin + 1:] += 1e3 * rng.standard_normal(Y.size - origin - 1)   # perturb the future only
    after = (E.sigma_n_hat(Y[:origin + 1], dt=1.0), E.k_hat(Y[:origin + 1], dt=1.0))
    assert_close(after, before, rtol=1e-15)


def test_missing_values_propagate_and_dt_is_mandatory():
    X = np.array([0.0, 1.0, np.nan, 2.0])
    assert np.isnan(E.sigma_n_hat(X, dt=1.0)) and np.isnan(E.k_hat(X, dt=1.0))
    with pytest.raises(TypeError):
        E.sigma_n_hat(np.arange(5.0))                                    # keyword-only, no default unit
    with pytest.raises(ValueError, match="dt"):
        E.k_hat(np.arange(5.0), dt=None)
