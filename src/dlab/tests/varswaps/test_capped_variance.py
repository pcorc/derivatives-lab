"""Capped variance expectation ``capped_variance_expectation`` [X] (contract §10.1 VC6, VC-G9).

E min(X, c) by Bromwich inversion of the CIR transform; cap value E[(X - c)+] = E X - E min(X, c).
Goldens: the ``_p7_oracle.varswap`` Bromwich integral (computed in the test), the oracle exact-CIR Monte Carlo
(Bonferroni band), contour independence, the c -> infinity limit E X, and ``mark_variance_swap``'s CAP_REASON
pin (unchanged).

Tolerances (contract §10.2 VC-G9, Appendix C F12): rtol 1e-10 for values >= 1e-6, atol 1e-13 below;
contour agreement atol 1e-12.

Sources: Phase 7 interface contract §0.3 VC6, §10.1, §10.2 VC-G9; ERRATA VS-14 (the (2.5 K)^2 cap level).
"""
from __future__ import annotations

import dataclasses
import math
import types
import warnings

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.tests._p7_oracle import varswap as O
from dlab.varswaps import convexity as C
from dlab.varswaps import mtm

BASE = dict(kappa=2.0, theta=0.04, v0=0.04)
CAP = 0.25                      # (2.5 x 20 vol pts)^2 in decimal variance (VS-14)


def _close(got, ref):
    if abs(ref) >= 1e-6:
        assert_close(got, ref, rtol=1e-10)
    else:
        assert_close(got, ref, atol=1e-13)


@pytest.mark.parametrize("xi", [0.4, 0.8, 1.2])
def test_vc_g9_cap_value_at_the_vs14_cap(xi):
    r = C.capped_variance_expectation(1.0, CAP, xi=xi, **BASE)
    ref = O.cap_value(1.0, CAP, xi=xi, **BASE)
    _close(r.cap_value, ref)
    assert_close(r.cap_value_var_pts, r.cap_value * 1e4, rtol=1e-15, atol=1e-300)
    assert_close(r.e_min, O.capped_mean(1.0, CAP, xi=xi, **BASE), rtol=1e-10)
    assert_close(r.e_x, 0.04, rtol=1e-14)
    assert_close(r.contour, 2.0 / CAP, rtol=1e-15)
    assert r.diagnostics["status"] == "ok"


@pytest.mark.parametrize("xi", [0.4, 0.8, 1.2])
def test_vc_g9_cap_at_the_mean(xi):
    r = C.capped_variance_expectation(1.0, 0.04, xi=xi, **BASE)
    assert_close(r.e_min, O.capped_mean(1.0, 0.04, xi=xi, **BASE), rtol=1e-10)


@pytest.mark.parametrize("cell,cap", [
    (dict(kappa=1.0, theta=0.04, v0=0.09, xi=0.8, T=0.25), 0.2),
    (dict(kappa=3.0, theta=0.06, v0=0.02, xi=0.5, T=2.0), 0.1),
])
def test_other_cells_match_the_oracle(cell, cap):
    T = cell.pop("T")
    r = C.capped_variance_expectation(T, cap, **cell)
    _close(r.cap_value, O.cap_value(T, cap, **cell))


@pytest.mark.parametrize("xi", [0.4, 1.2])
def test_contour_independence(xi):
    vals = [C.capped_variance_expectation(1.0, CAP, xi=xi, contour=a / CAP, **BASE).e_min for a in (1.0, 2.0, 5.0)]
    assert max(vals) - min(vals) <= 1e-12


def test_large_cap_tends_to_e_x_and_cap_value_decreases():
    cv = [C.capped_variance_expectation(1.0, m * 0.04, xi=1.2, **BASE).cap_value for m in (1, 2, 5, 10, 25)]
    assert all(a > b for a, b in zip(cv, cv[1:]))
    assert all(v >= -1e-13 for v in cv)
    r = C.capped_variance_expectation(1.0, 25 * 0.04, xi=0.4, **BASE)
    assert_close(r.e_min, r.e_x, atol=1e-13)
    r = C.capped_variance_expectation(1.0, 25 * 0.04, xi=0.8, **BASE)        # cap value 8.6e-9 here
    _close(r.cap_value, O.cap_value(1.0, 25 * 0.04, xi=0.8, **BASE))
    far = C.capped_variance_expectation(1.0, 100 * 0.04, xi=0.4, **BASE)
    # either a number equal to E X or NaN with a reason: never a silent wrong value
    if far.diagnostics["status"] == "ok":
        assert_close(far.e_min, far.e_x, atol=1e-13)
    else:
        assert math.isnan(far.e_min) and far.diagnostics["integration_warnings"]


def test_xi_zero_is_deterministic():
    r = C.capped_variance_expectation(1.0, 0.03, xi=0.0, kappa=2.0, theta=0.04, v0=0.04)
    assert_close(r.e_min, 0.03, rtol=1e-14)
    assert_close(r.cap_value, 0.01, rtol=1e-12)
    assert r.diagnostics["quadrature"] is False


def test_capped_mean_against_exact_cir_monte_carlo():
    """Oracle exact-CIR paths (noncentral chi^2, Simpson): E min(X, c) at xi 1.2, c = 0.25 and 0.04."""
    seeds = independent_seeds(2)
    for rng, cap in zip(seeds, (CAP, 0.04)):
        X = O.simulate_int_v(1.0, xi=1.2, n_paths=20_000, n_steps=50, seed=rng, **BASE)
        y = np.minimum(X, cap)
        est, se = float(y.mean()), float(y.std(ddof=1)) / math.sqrt(y.size)
        r = C.capped_variance_expectation(1.0, cap, xi=1.2, **BASE)
        # No abs_floor: the 50-step Simpson bias of E min(X, c) is below detection. Measured (review R5-05,
        # 10^6 oracle paths, xi 1.2): mean(50 steps) - exact = 3.8e-5 +/- 5.5e-5 (c = .25) and 6.8e-6 +/- 1.5e-5
        # (c = .04); 200 steps gives 4.0e-5 +/- 5.5e-5 and -4.1e-6 +/- 1.5e-5. Any bias is under 0.3 of the
        # 20,000-path standard errors used here (3.9e-4 and 1.0e-4), so the Bonferroni band alone applies.
        assert_mc_within(est, se, r.e_min, n_tests=2, alpha=0.01)


@pytest.mark.parametrize("n_elapsed", [0, 2])
def test_mark_variance_swap_is_unchanged(n_elapsed):
    """VC6 / VC-G9: Phase 7 adds no capped mid-life mark. mark_variance_swap on a capped swap before expiry
    still returns NaN value and vegas with diagnostics["reason"] == CAP_REASON (as pinned by test_mtm)."""
    from dlab.varswaps.conventions import VarSwapTerms

    terms = VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0, N_exp=4, capped=True)
    m = mtm.mark_variance_swap(terms, realized_elapsed=500.0, n_elapsed=n_elapsed, fair_var_pts_remaining=324.0,
                               discount=0.99)
    for f in ("value", "remaining_leg", "variance_vega", "vol_vega"):
        assert math.isnan(getattr(m, f)), f
    assert m.diagnostics["reason"] == mtm.CAP_REASON == "cap_requires_vol_of_vol_model (P7)"


def test_result_fields_labels_units_and_params_route():
    from dlab.models.heston import HestonParams
    r = C.capped_variance_expectation(1.0, CAP, xi=0.8, **BASE)
    assert r.measure == "Q-model:heston"
    for f in ("cap", "e_min", "cap_value", "cap_value_var_pts", "e_x", "contour"):
        assert type(getattr(r, f)) is float and f in r.units, f
    assert r.diagnostics["tag"] == "[X]"
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.e_min = 0.0                                    # type: ignore[misc]
    hp = HestonParams(kappa=2.0, theta=0.04, xi=0.8, rho=0.3, v0=0.04)
    assert_close(C.capped_variance_expectation(1.0, CAP, params=hp).e_min, r.e_min, rtol=1e-15)


def test_integration_warning_turns_the_result_into_nan(monkeypatch):
    from scipy import integrate as real

    def noisy_quad(*args, **kw):
        warnings.warn("Bad integrand behavior occurs within one or more of the cycles.", IntegrationWarning)
        return real.quad(*args, **kw)

    monkeypatch.setattr(C, "integrate", types.SimpleNamespace(quad=noisy_quad))
    r = C.capped_variance_expectation(1.0, CAP, xi=0.8, **BASE)
    assert math.isnan(r.e_min) and math.isnan(r.cap_value) and math.isnan(r.cap_value_var_pts)
    assert_close(r.e_x, 0.04, rtol=1e-14)
    assert r.diagnostics["status"] == "integration_warning"


@pytest.mark.parametrize("kw,name", [
    (dict(cap=0.0), "cap"), (dict(cap=-0.1), "cap"), (dict(cap=math.inf), "cap"), (dict(cap=math.nan), "cap"),
    (dict(cap=None), "cap"), (dict(cap=True), "cap"), (dict(cap=[0.25]), "cap"),
    (dict(cap=0.25, contour=0.0), "contour"), (dict(cap=0.25, contour=-1.0), "contour"),
    (dict(cap=0.25, contour=math.inf), "contour"), (dict(cap=0.25, contour=math.nan), "contour"),
])
def test_cap_and_contour_input_policy(kw, name):
    with pytest.raises(ValueError, match=name):
        C.capped_variance_expectation(1.0, xi=0.4, **BASE, **kw)
