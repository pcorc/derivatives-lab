"""Tests for the A11 parameter-inference diagnostic ``infer_bs_parameters`` (contract §9.6; GP.C16).

Goldens are independent of the code under test: the closed form (GP-05 step 1) is recomputed here
from its definition; the joint solve (GP-06) is reproduced with scipy ``fsolve`` on the oracle's
gamma and vega (the method of the ERRATA evidence); thetas per calendar / trading day come from the
oracle theta at the joint parameters. Contract values: joint σ = 0.525317, τ = 0.142771; implied Δ
0.53953; θ −0.075605 per calendar day and −0.109507 per trading day; 252-basis step 1 σ = 0.448999,
τ = 0.167038; flags sigma_tau_consistent True, theta_basis "calendar", delta_consistent False.

Sources: Phase 3 interface contract §9.6; SPEC_GREEK_PNL_ATTRIBUTION §4.7, §6 A11; ERRATA GP-05,
GP-06, GP-23, GV-09.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import fsolve
from scipy.stats import norm

from dlab.attribution import infographic as I
from dlab.core.result import validate_measure
from dlab.greeks.units import ConventionSet, DisplayGreeks
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close

F1_VALUES = {"delta_units": 0.50, "gamma_units": 0.02, "vega": 0.15, "theta": -0.08}


def display(values=F1_VALUES, conventions=ConventionSet(), **kw):
    return DisplayGreeks(dict(values), spot=kw.pop("spot", 100.0), quantity=kw.pop("quantity", 1.0),
                         multiplier=kw.pop("multiplier", 1.0), conventions=conventions, **kw)


def joint_solve_fsolve(gamma, vega_raw, S=100.0):
    def eqs(p):
        sig, tau = p
        return [O.gamma(S, S, tau, 0.0, sig) / gamma - 1.0, O.vega(S, S, tau, 0.0, sig) / vega_raw - 1.0]
    sig, tau = fsolve(eqs, [0.5, 0.14], xtol=1e-14)
    return float(sig), float(tau)


def test_infographic_input():
    res = I.infer_bs_parameters(display())
    # closed form (GP-05)
    sig_cf = math.sqrt(2 * 0.08 * 365 / (1e4 * 0.02))
    assert_close(res.sigma_closed_form, sig_cf, rtol=1e-12)
    assert_close(res.tau_closed_form, 15.0 / (1e4 * sig_cf * 0.02), rtol=1e-12)
    assert_close(res.sigma_closed_form, 0.540370243444252, rtol=1e-12)
    assert_close(res.tau_closed_form, 0.138793726912051, rtol=1e-12)
    # joint (GP-06)
    sig_j, tau_j = joint_solve_fsolve(0.02, 15.0)
    assert_close(res.sigma_joint, sig_j, rtol=1e-9)
    assert_close(res.tau_joint, tau_j, rtol=1e-9)
    assert_close(res.sigma_joint, 0.525317, rtol=1e-5)
    assert_close(res.tau_joint, 0.142771, rtol=1e-5)
    # implied deltas N(σ√τ/2) and the oracle delta at r = q = 0, S = K
    assert_close(res.delta_implied_joint, 0.53953, rtol=1e-4)
    assert_close(res.delta_implied_joint, O.delta(100.0, 100.0, tau_j, 0.0, sig_j), rtol=1e-9)
    assert_close(res.delta_implied_closed_form, norm.cdf(sig_cf * math.sqrt(res.tau_closed_form) / 2), rtol=1e-12)
    assert_close(res.delta_quoted, 0.50, rtol=1e-15)
    # theta at the joint parameters, per calendar day and per trading day
    th = O.theta(100.0, 100.0, tau_j, 0.0, sig_j)
    assert_close(res.theta_per_calendar_day, th / 365, rtol=1e-8)
    assert_close(res.theta_per_trading_day, th / 252, rtol=1e-8)
    assert_close(res.theta_per_calendar_day, -0.075605, rtol=1e-4)
    assert_close(res.theta_per_trading_day, -0.109507, rtol=1e-4)
    # step 1 under both display bases
    assert_close(res.sigma_step1[365], 0.540370243444252, rtol=1e-12)
    assert_close(res.tau_step1[365], 0.138793726912051, rtol=1e-12)
    assert_close(res.sigma_step1[252], 0.448999, rtol=1e-5)
    assert_close(res.tau_step1[252], 0.167038, rtol=1e-5)
    assert_close(res.sigma_step1[252], math.sqrt(2 * 0.08 * 252 / 200), rtol=1e-12)
    # flags
    assert res.sigma_tau_consistent is True
    assert res.theta_basis == "calendar"
    assert res.delta_consistent is False
    assert res.note_gp23 == ("Δ = 0.5 at the money needs r = −σ²/2 with q = 0; via q it gives "
                             "e^{−qτ}/2 ≈ 0.490 (GP-23)")


def test_labels_and_premises():
    res = I.infer_bs_parameters(display())
    assert validate_measure(res.measure) == "Q"
    assert res.note == "inferred BS (display input)"
    assert "r = q = 0" in res.premises and "S = K" in res.premises
    assert res.spot == 100.0
    for name in ("sigma_closed_form", "tau_closed_form", "sigma_joint", "tau_joint", "delta_implied_joint",
                 "delta_implied_closed_form", "delta_quoted", "theta_per_calendar_day", "theta_per_trading_day",
                 "sigma_step1", "tau_step1", "sigma_tau_consistent", "theta_basis", "delta_consistent"):
        assert isinstance(res.units[name], str) and res.units[name], name


def test_wrong_vega_units_flagged():
    res = I.infer_bs_parameters(display(dict(F1_VALUES, vega=15.0)))
    assert res.sigma_tau_consistent is False


def test_trading_day_theta_flagged():
    res = I.infer_bs_parameters(display(conventions=ConventionSet(time_basis=252)))
    assert res.sigma_tau_consistent is False
    assert_close(res.sigma_closed_form, 0.448999, rtol=1e-5)


def test_delta_optional():
    vals = {k: v for k, v in F1_VALUES.items() if k != "delta_units"}
    res = I.infer_bs_parameters(display(vals))
    assert res.delta_quoted is None and res.delta_consistent is None
    assert res.sigma_tau_consistent is True


def test_tolerances_are_arguments():
    res = I.infer_bs_parameters(display(), rel_tol=0.01, delta_tol=0.05)
    assert res.sigma_tau_consistent is False          # the gaps are ~2.8%
    assert res.delta_consistent is True               # |0.5395 − 0.50| < 0.05


def test_trading_day_basis_detected():
    # a quote generated per trading session at the joint parameters is detected as "trading"
    sig, tau = joint_solve_fsolve(0.02, 15.0)
    th_session = O.theta(100.0, 100.0, tau, 0.0, sig) / 252
    res = I.infer_bs_parameters(display(dict(F1_VALUES, theta=th_session), conventions=ConventionSet(time_basis=252)))
    assert res.theta_basis == "trading"
    res2 = I.infer_bs_parameters(display(dict(F1_VALUES, theta=-0.5)))
    assert res2.theta_basis == "neither"


def test_invalid_inputs():
    with pytest.raises(ValueError, match="quantity"):
        I.infer_bs_parameters(display(quantity=100.0))
    with pytest.raises(ValueError, match="multiplier"):
        I.infer_bs_parameters(display(multiplier=100.0))
    for key in ("gamma_units", "vega", "theta"):
        with pytest.raises(ValueError, match=key):
            I.infer_bs_parameters(display({k: v for k, v in F1_VALUES.items() if k != key}))
    with pytest.raises(ValueError, match="DisplayGreeks"):
        I.infer_bs_parameters(F1_VALUES)
    with pytest.raises(ValueError, match="scalar"):
        I.infer_bs_parameters(display(dict(F1_VALUES, gamma_units=np.array([0.02, 0.03]))))
    with pytest.raises(ValueError):
        I.infer_bs_parameters(display(), rel_tol=-0.1)


def test_missing_spot_raises():
    """R1-07: the S = K = spot premise needs a spot. DisplayGreeks accepts NaN as 'missing'; the
    inference used to return NaN with two false warnings ('raw theta = -29.2 is not < 0', 'gamma =
    0.02 is not > 0'). A missing input a computation needs raises naming it (contract L10)."""
    with pytest.raises(ValueError, match="spot"):
        I.infer_bs_parameters(display(spot=np.nan))


def test_nan_quoted_delta_is_treated_as_absent():
    """R1-07: a NaN quoted delta is a missing quote: delta_consistent is None (not False) and a
    warning says why; the (σ, τ) inference is unaffected."""
    res = I.infer_bs_parameters(display(dict(F1_VALUES, delta_units=np.nan)))
    assert res.delta_consistent is None
    assert res.delta_quoted is None or math.isnan(res.delta_quoted)
    assert any("delta" in w for w in res.diagnostics["warnings"])
    assert res.sigma_tau_consistent is True and res.theta_basis == "calendar"
    ref = I.infer_bs_parameters(display())
    assert_close([res.sigma_joint, res.tau_joint], [ref.sigma_joint, ref.tau_joint], rtol=1e-15)


def test_unreachable_inputs_give_nan_and_diagnostic():
    res = I.infer_bs_parameters(display(dict(F1_VALUES, theta=0.08)))     # positive theta: no real σ
    assert math.isnan(res.sigma_closed_form) and math.isnan(res.tau_closed_form)
    assert res.sigma_tau_consistent is False
    assert res.diagnostics["warnings"]
    res2 = I.infer_bs_parameters(display(dict(F1_VALUES, gamma_units=-0.02)))
    assert math.isnan(res2.sigma_joint) and math.isnan(res2.sigma_closed_form)
    assert res2.sigma_tau_consistent is False and res2.theta_basis == "neither"
    assert res2.delta_consistent is False
