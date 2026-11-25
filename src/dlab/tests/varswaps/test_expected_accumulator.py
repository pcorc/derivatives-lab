"""Exact E^P of the hedged-P&L ledger accumulator, discrete and continuous (contract §5.1, §5.2; G28).

Goldens come from ``dlab.tests._p5_oracle`` (its own closed form of E[Γ_I S²] from the ERRATA VS-15
clarification and its own quad), never from ``dlab.varswaps``. The library evaluates the same
expectation in an algebraically rewritten form (one Gaussian factor, total variance σ_I²τ + σ_r²t),
so agreement is a cross-check of two transcriptions, and a per-date quadrature check closes it.

Sources: Phase 5 interface contract §5.1, §5.2, Appendix A G28; ERRATA VS-06, VS-15 (and the §0.4
clarification), GV-14; SPEC_variance_swaps §3.5, §6.5, §9.
"""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, loglog_slope
from dlab.varswaps import hedging_sim as hs
from dlab.varswaps.hedging_sim import (
    AccumulatorExpectation,
    continuous_accumulator,
    expected_accumulator,
)

S0, K, T, SIG_I, N_STEPS = 100.0, 100.0, 0.25, 0.2, 252
G28 = O.GOLDENS["G28"].values
CASES = list(enumerate(O.HEDGE_CASES))


def _ea(case, **kw):
    sr, mu, r, q = case
    args = dict(mu=mu, sigma_real=sr, n_steps=N_STEPS)
    args.update(kw)
    return expected_accumulator(S0, K, T, r, q, SIG_I, **args)


def _ca(case, **kw):
    sr, mu, r, q = case
    args = dict(mu=mu, sigma_real=sr)
    args.update(kw)
    return continuous_accumulator(S0, K, T, r, q, SIG_I, **args)


# --------------------------------------------------------------------------------------------- goldens
@pytest.mark.parametrize("i, case", CASES)
def test_g28_discrete_expected_accumulator(i, case):
    sr, mu, r, q = case
    res = _ea(case)
    oracle = O.expected_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=N_STEPS)
    assert_close(res.value, oracle, rtol=1e-10, label=f"E[acc] case {i + 1} vs oracle")
    assert_close(res.value, G28["discrete"][i], rtol=1e-10, label=f"E[acc] case {i + 1} vs G28")


@pytest.mark.parametrize("i, case", CASES)
def test_g28_continuous_accumulator(i, case):
    sr, mu, r, q = case
    res = _ca(case)
    oracle = O.continuous_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr)
    assert_close(res.value, oracle, rtol=1e-8, label=f"continuous case {i + 1} vs oracle")
    assert_close(res.value, G28["continuous"][i], rtol=1e-8, label=f"continuous case {i + 1} vs G28")


def test_per_date_terms_match_oracle_quadrature():
    """Every per-step term equals the oracle's E[Γ_I S²] by quad times the same step factor
    (case 5: μ, r, q all non-zero). ERRATA VS-15 clarification: closed form = quad to ~1e-14."""
    sr, mu, r, q = O.HEDGE_CASES[4]
    res = _ea(O.HEDGE_CASES[4])
    dt = T / N_STEPS
    step = math.expm1((2.0 * mu + sr * sr) * dt) - 2.0 * math.expm1(mu * dt) - SIG_I**2 * dt
    want = np.array([math.exp(r * (T - (i + 1) * dt)) * 0.5
                     * O.E_gamma_S2_quad(i * dt, S0, K, T, r, q, SIG_I, mu, sr) * step
                     for i in range(N_STEPS)])
    assert res.per_step.shape == (N_STEPS,)
    assert_close(res.per_step, want, rtol=1e-11, label="per-step terms vs quad")


# --------------------------------------------------------------------------------------------- identities
@pytest.mark.invariant
def test_single_step_is_dollar_gamma_at_spot():
    """n_steps = 1: the only date is t0, where E[Γ_I S²] is the deterministic Γ_I(S0)·S0²."""
    r, q, mu, sr, N = 0.04, 0.01, 0.07, 0.31, -2.0
    res = expected_accumulator(S0, 95.0, 0.5, r, q, 0.22, mu=mu, sigma_real=sr, n_steps=1, N=N)
    m2 = math.expm1((2.0 * mu + sr * sr) * 0.5) - 2.0 * math.expm1(mu * 0.5)
    want = 0.5 * N * O.bs_gamma(S0, 95.0, 0.5, r, 0.22, q) * S0 * S0 * (m2 - 0.22**2 * 0.5)
    assert_close(res.value, want, rtol=1e-13, label="one-step E[acc]")


@pytest.mark.invariant
@pytest.mark.parametrize("kind", ["discrete", "continuous"])
def test_pv_is_fv_discounted_and_linear_in_N(kind):
    case = O.HEDGE_CASES[4]
    r = case[2]
    f = _ea if kind == "discrete" else _ca
    fv = f(case)
    pv = f(case, discount="pv")
    assert_close(pv.value, fv.value * math.exp(-r * T), rtol=1e-14, label="pv = fv e^(-rT)")
    assert_close(f(case, N=-3.0).value, -3.0 * fv.value, rtol=1e-14, label="linear in N")
    assert_close(f(case, right="put").value, fv.value, rtol=1e-14, label="put = call (same gamma)")
    assert fv.kind == kind


@pytest.mark.invariant
def test_continuous_is_zero_when_vols_match():
    res = continuous_accumulator(S0, K, T, 0.03, 0.01, 0.2, mu=0.05, sigma_real=0.2)
    assert_close(res.value, 0.0, atol=1e-300, label="sigma_real = sigma_implied")


def test_per_step_sums_to_value_and_is_read_only():
    res = _ea(O.HEDGE_CASES[0])
    assert isinstance(res, AccumulatorExpectation)
    assert isinstance(res.value, float)
    assert_close(np.sum(res.per_step), res.value, rtol=1e-14, label="sum of per-step terms")
    assert not res.per_step.flags.writeable
    cont = _ca(O.HEDGE_CASES[0])
    assert cont.per_step is None and isinstance(cont.value, float)


def test_discrete_converges_to_continuous_at_first_order():
    """|E_n[acc] − E_cont| = O(Δt) (the gamma peak is smoothed by σ_r²t > 0 in expectation);
    the continuous reference is the oracle's quad."""
    sr, mu, r, q = O.HEDGE_CASES[4]
    ref = O.continuous_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr)
    ns = (63, 126, 252, 504, 1008)
    err = [expected_accumulator(S0, K, T, r, q, SIG_I, mu=mu, sigma_real=sr, n_steps=n).value - ref
           for n in ns]
    slope = loglog_slope([T / n for n in ns], err)
    assert abs(slope - 1.0) <= 0.05, slope


def test_zero_realized_vol_continuous_matches_oracle():
    """σ_r = 0: the integrand is singular like 1/√(T − t) at the forward-ATM point; the change of
    variable t = T − u² keeps the library's quadrature finite and accurate."""
    res = continuous_accumulator(S0, K, T, 0.0, 0.0, SIG_I, mu=0.0, sigma_real=0.0)
    oracle = O.continuous_accumulator(S0, K, T, 0.0, 0.0, SIG_I, mu=0.0, sigma_real=0.0)
    assert_close(res.value, oracle, rtol=1e-7, label="sigma_real = 0")


@pytest.mark.parametrize("quad_out", [
    (0.98, 1.0e-6, {"neval": 8400}, "The maximum number of subdivisions (400) has been achieved."),
    (math.nan, 0.0, {"neval": 21}),
    (math.inf, 0.0, {"neval": 21}),
])
def test_unconverged_quadrature_gives_nan_with_reason(monkeypatch, quad_out):
    """R2-VS-05: the quadrature gate (abserr above 1e-8 relative, or a non-finite integral) gives a NaN
    value with ``diagnostics["reason"] = "quadrature_not_converged"`` and the quad message, never the
    unverified number. (No ordinary parameter set reaches the gate, so quad is stubbed here.)"""
    clean = _ca(O.HEDGE_CASES[0])
    assert math.isfinite(clean.value) and "reason" not in clean.diagnostics
    assert clean.diagnostics["abserr"] <= 1e-8 * abs(clean.diagnostics["integral"])
    monkeypatch.setattr(hs, "integrate", types.SimpleNamespace(quad=lambda *a, **k: quad_out))
    res = _ca(O.HEDGE_CASES[0])
    assert math.isnan(res.value)
    assert res.diagnostics["reason"] == "quadrature_not_converged"
    if len(quad_out) > 3:
        assert res.diagnostics["quad_message"] == quad_out[3]
    # the gate needs a non-zero integrand: at sigma_real = sigma_implied the value is exactly 0, no quad
    same = continuous_accumulator(S0, K, T, 0.0, 0.0, SIG_I, mu=0.0, sigma_real=SIG_I)
    assert_close(same.value, 0.0, atol=1e-300, label="no quadrature when the vols match")
    assert "reason" not in same.diagnostics


# --------------------------------------------------------------------------------------------- labels
def test_labels_units_and_diagnostics():
    for res in (_ea(O.HEDGE_CASES[2]), _ca(O.HEDGE_CASES[2])):
        assert res.measure == "P"
        assert res.diagnostics["greeks_measure"] == "Q"
        assert {"value", "per_step"} <= set(res.units)
        assert_close(res.diagnostics["mu"], 0.3, rtol=1e-15, label="mu recorded")
        with pytest.raises(TypeError):
            res.units["value"] = "x"          # read-only mapping
    d = _ea(O.HEDGE_CASES[2]).diagnostics
    assert d["n_steps"] == N_STEPS and d["discount"] == "fv"


# --------------------------------------------------------------------------------------------- input policy
@pytest.mark.parametrize("fn", [expected_accumulator, continuous_accumulator])
@pytest.mark.parametrize("name, value", [
    ("S0", 0.0), ("S0", math.inf), ("K", -1.0), ("T", 0.0), ("r", math.nan), ("q", -math.inf),
    ("sigma_implied", 0.0), ("sigma_real", -0.1), ("mu", None), ("mu", math.inf), ("N", math.nan),
    ("S0", np.array([100.0, 101.0])), ("right", "straddle"), ("discount", "npv"), ("sigma_real", True),
])
def test_invalid_input_raises_naming_argument(fn, name, value):
    args = dict(S0=S0, K=K, T=T, r=0.0, q=0.0, sigma_implied=SIG_I, mu=0.0, sigma_real=0.25)
    if fn is expected_accumulator:
        args["n_steps"] = N_STEPS
    args[name] = value
    pos = [args.pop(k) for k in ("S0", "K", "T", "r", "q", "sigma_implied")]
    with pytest.raises(ValueError, match=name):
        fn(*pos, **args)


@pytest.mark.parametrize("n_steps", [0, 2.0, True, -3, "12"])
def test_invalid_n_steps_raises(n_steps):
    with pytest.raises(ValueError, match="n_steps"):
        expected_accumulator(S0, K, T, 0.0, 0.0, SIG_I, mu=0.0, sigma_real=0.25, n_steps=n_steps)


def test_mu_is_required():
    with pytest.raises(TypeError):
        expected_accumulator(S0, K, T, 0.0, 0.0, SIG_I, sigma_real=0.25, n_steps=N_STEPS)  # noqa
    with pytest.raises(TypeError):
        continuous_accumulator(S0, K, T, 0.0, 0.0, SIG_I, sigma_real=0.25)  # noqa
