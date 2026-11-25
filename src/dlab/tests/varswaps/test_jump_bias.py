"""``jump_bias``: Merton jump bias of the model-free variance strip vs expected quadratic variation (§5; VS.C12).

Analytic part: strip = σ² + 2λ(m − 1 − μ_J), E^Q[QV]/T = σ² + λ(μ_J² + δ²),
bias = 2λE[e^Y − 1 − Y − Y²/2] = λ[2(m − 1 − μ_J) − μ_J² − δ²] ≈ λE[Y³]/3 + λE[Y⁴]/12 (ERRATA VS-09).
Goldens: G20 (``_p5_oracle.merton_strip_variance`` at full precision) and an in-test 60-digit
``decimal`` evaluation for tiny jumps (the library avoids the O(Y²) cancellation).

Numerical strip (G21): MFIV on Merton series calls and puts at K = arange(2, 600, .05); goldens are the
oracle's CBOE strip on the oracle's own series prices (``_p5_oracle.strip`` / ``merton_series``), and
the analytic strip (atol 2e-7, the strip's own discretization error is +8.3e-8). Simulated E[RV] (G24):
1e5 Merton Q paths (heavy tails), n 126, against the oracle's discrete target
σ² + λ(μ_J² + δ²) + c²Δt (``_p5_oracle.merton_discrete_rv``), z within the Bonferroni band.

Sources: Phase 5 interface contract §0.3 V15, §5.1, §5.2, Appendix A G20, G21, G24; SPEC_variance_swaps
§3.8, §8 Phase 3; catalog VS.C12; ERRATA VS-09 (and the §0.4 clarification: the catalog's numerical
strips are grid-dependent).
"""
from __future__ import annotations

import decimal
import math

import numpy as np
import pytest

from dlab import measures
from dlab.models import merton
from dlab.models.paths import path_expectation
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.varswaps.jumps import JumpBias, jump_bias

G20 = O.GOLDENS["G20,G21"].values
G24 = O.GOLDENS["G24"].values
SIG, T = 0.2, 0.5
CASES = [(0.5, -0.05, 0.15), (0.5, 0.05, 0.15), (0.5, 0.0, 0.15), (1.0, -0.10, 0.10)]
K_G21 = np.arange(2.0, 600.0, 0.05)
RATES = {"r0q0": (0.0, 0.0), "r03q01": (0.03, 0.01)}
SIM_SEEDS = independent_seeds(2, base=20_241_124)


@pytest.mark.replication
@pytest.mark.parametrize("lam, mu_j, delta", CASES)
def test_g20_analytic_strip_and_bias(lam, mu_j, delta):
    """Exact replication of the VS-09 closed forms (catalog VS.C12)."""
    res = jump_bias(SIG, lam, mu_j, delta, T)
    strip, bias = G20["analytic"][(lam, mu_j, delta)]
    qv = SIG**2 + lam * (mu_j**2 + delta**2)
    assert_close(res.strip_variance, strip, rtol=1e-12, label="strip")
    assert_close(res.strip_variance, O.merton_strip_variance(SIG, lam, mu_j, delta), rtol=1e-12,
                 label="strip vs oracle")
    assert_close(res.qv_variance, qv, rtol=1e-14, label="E[QV]/T")
    # the G20 bias is the oracle's strip − qv: a difference of O(0.05) numbers with m − 1 formed in
    # floating point, so it carries ~3e-16 absolute rounding (1.5e-12 relative at μ_J = 0)
    assert_close(res.bias, bias, rtol=1e-12, atol=1e-15, label="bias vs G20")
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        D = decimal.Decimal
        m = (D(mu_j) + D(delta) * D(delta) / 2).exp()
        ref = float(D(lam) * (2 * (m - 1 - D(mu_j)) - D(mu_j) ** 2 - D(delta) ** 2))
    assert_close(res.bias, ref, rtol=1e-14, label="bias vs 60-digit reference")
    assert_close(res.bias, res.strip_variance - res.qv_variance, rtol=1e-12, atol=1e-17,
                 label="bias = strip - qv")
    ey3 = mu_j**3 + 3.0 * mu_j * delta**2
    ey4 = mu_j**4 + 6.0 * mu_j**2 * delta**2 + 3.0 * delta**4
    assert_close(res.bias_order3, lam * ey3 / 3.0, rtol=1e-14, atol=1e-300, label="order 3")
    assert_close(res.bias_order34, lam * ey3 / 3.0 + lam * ey4 / 12.0, rtol=1e-14, label="order 3+4")


def test_g20_expansion_goldens_case1():
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T)
    assert_close(res.bias_order3, G20["order3"], rtol=1e-14, label="order3 golden")
    assert_close(res.bias_order34, G20["order34"], rtol=1e-14, label="order34 golden")
    assert_close(res.qv_variance, 0.0525, rtol=1e-14, label="E[QV] 0.0525")
    # the 4th-order term brings the expansion closer to the exact bias
    assert abs(res.bias - res.bias_order34) < abs(res.bias - res.bias_order3)


@pytest.mark.invariant
def test_sign_rules():
    """Leading sign follows E[Y³]: negative jumps bias the strip LOW, positive HIGH; symmetric jumps
    (μ_J = 0) bias it HIGH at fourth order (VS-09)."""
    assert jump_bias(SIG, 0.5, -0.05, 0.15, T).bias < 0.0
    assert jump_bias(SIG, 0.5, 0.05, 0.15, T).bias > 0.0
    sym = jump_bias(SIG, 0.5, 0.0, 0.15, T)
    assert sym.bias > 0.0
    assert_close(sym.bias_order3, 0.0, atol=1e-300, label="E[Y^3] = 0")


@pytest.mark.invariant
def test_no_jumps_gives_zero_bias():
    for lam, mu_j, delta in ((0.0, -0.05, 0.15), (0.7, 0.0, 0.0)):
        res = jump_bias(SIG, lam, mu_j, delta, T)
        assert_close(res.bias, 0.0, atol=1e-300, label="no jump variance")
        assert_close(res.strip_variance, SIG**2 + lam * (math.exp(mu_j + 0.5 * delta**2) - 1.0 - mu_j)
                     * 2.0, rtol=1e-14, label="strip")


@pytest.mark.invariant
def test_r_q_T_and_S_independence():
    base = jump_bias(SIG, 0.5, -0.05, 0.15, T)
    other = jump_bias(SIG, 0.5, -0.05, 0.15, 2.0, r=0.03, q=0.01, S=123.0)   # S ignored here
    for f in ("strip_variance", "qv_variance", "bias", "bias_order3", "bias_order34"):
        assert_close(getattr(other, f), getattr(base, f), rtol=1e-15, label=f)
    assert base.diagnostics["r_independent"] is True


@pytest.mark.parametrize("mu_j, delta", [(1e-4, 1e-4), (-3e-4, 2e-4), (0.0, 1e-3), (2e-3, 0.0)])
def test_tiny_jumps_keep_relative_accuracy(mu_j, delta):
    """The bias is O(Y³) while its naive terms are O(Y); the library's remainder form keeps ~1e-13
    relative accuracy (60-digit decimal reference of λ[2(m − 1 − μ_J) − μ_J² − δ²])."""
    lam = 0.8
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        D = decimal.Decimal
        mj, dl, lm = D(mu_j), D(delta), D(lam)
        m = (mj + dl * dl / 2).exp()
        ref = float(lm * (2 * (m - 1 - mj) - mj * mj - dl * dl))
    res = jump_bias(SIG, lam, mu_j, delta, T)
    assert_close(res.bias, ref, rtol=1e-12, label="tiny-jump bias")


# --------------------------------------------------------------------------------------------- optional parts
def test_numerical_and_simulated_fields_nan_without_inputs():
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T)
    for f in ("numerical_strip", "simulated_rv", "simulated_rv_stderr", "discrete_target"):
        assert math.isnan(getattr(res, f)), f
    assert "numerical_strip_reason" in res.diagnostics and "simulation_reason" in res.diagnostics


@pytest.mark.parametrize("kw", [dict(strikes=np.arange(2.0, 600.0, 0.5)), dict(n_steps=126, n_paths=1000)])
def test_spot_required_for_numerical_or_simulated_parts(kw):
    with pytest.raises(ValueError, match="S"):
        jump_bias(SIG, 0.5, -0.05, 0.15, T, **kw)


def test_n_paths_requires_n_steps():
    with pytest.raises(ValueError, match="n_steps"):
        jump_bias(SIG, 0.5, -0.05, 0.15, T, S=100.0, n_paths=1000)


# --------------------------------------------------------------------------------------------- numerical strip
@pytest.fixture(scope="module")
def g21_runs():
    """jump_bias on K = arange(2, 600, .05), S 100, (λ, δ) = (.5, .15), μ_J ±.05, two rate pairs."""
    return {(tag, mj): jump_bias(SIG, 0.5, mj, 0.15, T, r=r, q=q, S=100.0, strikes=K_G21)
            for tag, (r, q) in RATES.items() for mj in (-0.05, 0.05)}


@pytest.mark.replication
@pytest.mark.parametrize("tag", list(RATES))
@pytest.mark.parametrize("mu_j", [-0.05, 0.05])
def test_g21_numerical_strip(g21_runs, tag, mu_j):
    """Corrected catalog VS.C12 values (ERRATA VS-09 §0.4 clarification): the numerical strip is
    within 2e-7 of the analytic strip (its discretization error is +8.3e-8 on this grid) and
    reproduces the oracle's strip on the oracle's own series prices (rtol 1e-10: the two price
    engines agree to ~3e-13, weighted by (2/T)·Σ ΔK/K² ≈ 2)."""
    res = g21_runs[(tag, mu_j)]
    analytic = O.merton_strip_variance(SIG, 0.5, mu_j, 0.15)
    assert_close(res.numerical_strip, analytic, atol=2e-7, label="numerical vs analytic strip")
    assert_close(res.numerical_strip, G20["numerical_dK005"][(tag, mu_j)], rtol=1e-10,
                 label="G21 oracle strip")
    assert res.numerical_strip > analytic          # coarse spacing biases the strip high (VS-14)
    d = res.diagnostics
    assert d["numerical_strip_status"] == "ok" and "numerical_strip_reason" not in d
    r, q = RATES[tag]
    assert_close(d["numerical_strip_F"], 100.0 * math.exp((r - q) * T), rtol=1e-15, label="F")
    assert_close(d["numerical_strip_DF"], math.exp(-r * T), rtol=1e-15, label="DF")
    assert "puts_from_parity" not in d["numerical_strip_flags"]       # puts priced directly
    assert d["numerical_strip_n_strikes"] == K_G21.size


@pytest.mark.invariant
@pytest.mark.parametrize("mu_j", [-0.05, 0.05])
def test_numerical_strip_is_r_independent(g21_runs, mu_j):
    """VS-09: the strip (and so the bias) does not depend on r and q (atol 1e-8 on this grid)."""
    a, b = g21_runs[("r0q0", mu_j)], g21_runs[("r03q01", mu_j)]
    assert_close(a.numerical_strip, b.numerical_strip, atol=1e-8, label="r-independence")


def test_wiring_numerical_strip_is_mfiv_on_merton_prices():
    """Wiring: the numerical strip is ``measures.mfiv_from_prices`` (wing "none") on directly priced
    ``merton.price`` calls and puts, F = S e^{(r−q)T}, DF = e^{−rT} (the values are pinned by G21)."""
    K = np.arange(20.0, 400.0, 0.5)
    r, q, S = 0.04, 0.015, 90.0
    res = jump_bias(SIG, 1.0, -0.1, 0.1, T, r=r, q=q, S=S, strikes=K)
    kw = dict(lam=1.0, mu_j=-0.1, delta=0.1)
    C = merton.price(S, K, T, r, SIG, q, "call", **kw).price
    P = merton.price(S, K, T, r, SIG, q, "put", **kw).price
    ref = measures.mfiv_from_prices(K, C, P, T=T, F=S * math.exp((r - q) * T), DF=math.exp(-r * T))
    assert_close(res.numerical_strip, ref.implied_variance, rtol=1e-15, label="wiring")
    assert_close(res.diagnostics["numerical_strip_K0"], ref.K0, rtol=1e-15, label="K0")
    assert_close(res.diagnostics["numerical_strip_truncation_estimate"], ref.truncation_estimate,
                 rtol=1e-15, label="truncation estimate")


def test_strikes_must_bracket_the_forward():
    with pytest.raises(ValueError, match="strikes"):
        jump_bias(SIG, 0.5, -0.05, 0.15, T, S=100.0, strikes=np.arange(120.0, 300.0, 1.0))
    with pytest.raises(ValueError, match="strikes"):
        jump_bias(SIG, 0.5, -0.05, 0.15, T, S=100.0, strikes=np.arange(20.0, 95.0, 1.0))


def test_unpriceable_strip_is_nan_with_reason():
    """No silent failure: when ``merton.price`` cannot price the strip (series window above its term
    cap) the numerical strip is NaN with the MFIV status and a reason, never a number."""
    res = jump_bias(SIG, 1e9, -0.05, 0.15, T, S=100.0, strikes=np.arange(50.0, 200.0, 1.0))
    assert math.isnan(res.numerical_strip)
    assert res.diagnostics["numerical_strip_status"] == "nan_in_strip"
    assert "numerical_strip_reason" in res.diagnostics
    assert math.isfinite(res.strip_variance)


# --------------------------------------------------------------------------------------------- simulation
@pytest.mark.parametrize("j, key", [(0, "discrete_rv"), (1, "discrete_rv_r03_q01")])
def test_g24_simulated_realized_variance(j, key):
    """1e5 Merton Q paths (μ = r − q), n 126: E[Σx²]/T vs the oracle's discrete target
    σ² + λ(μ_J² + δ²) + c²Δt (G24; ≥ 1e5 paths for the heavy-tailed estimator), z ≤ z_B(2)."""
    r, q = (0.0, 0.0) if j == 0 else (0.03, 0.01)
    target = G24[key]
    assert_close(target, O.merton_discrete_rv(r - q, SIG, 0.5, -0.05, 0.15, T, 126), rtol=1e-13,
                 label="oracle target")
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T, r=r, q=q, S=100.0, n_steps=126, n_paths=100_000,
                    seed=SIM_SEEDS[j])
    assert_close(res.discrete_target, target, rtol=1e-12, label="discrete target")
    assert_mc_within(res.simulated_rv, res.simulated_rv_stderr, target, n_tests=2,
                     label=f"simulated E[RV] ({key})")
    d = res.diagnostics
    assert d["simulation_measure"] == "Q-model:merton" and d["simulation_scheme"] == "exact_merton_grid"
    assert d["n_paths"] == 100_000 and d["n_steps"] == 126 and "simulation_reason" not in d
    assert_close(d["simulation_mu"], r - q, rtol=1e-15, atol=1e-300, label="mu = r - q")


def test_discrete_target_n6():
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T, S=100.0, n_steps=6, n_paths=200, seed=3)
    assert_close(res.discrete_target, G24["discrete_rv_n6"], rtol=1e-12, label="n 6 target")
    assert math.isfinite(res.simulated_rv) and res.simulated_rv_stderr > 0.0


def test_wiring_simulation_is_path_expectation_on_merton_q_paths():
    """Wiring: the simulated RV is ``path_expectation`` of Σx²/T on ``simulate_paths(model="merton",
    mu = r − q, measure "Q-model:merton")`` with the same seed."""
    r, q, n, P = 0.03, 0.01, 20, 4000
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T, r=r, q=q, S=100.0, n_steps=n, n_paths=P, seed=7)
    est = path_expectation(lambda b: np.sum(b.log_returns() ** 2, axis=1) / T, 100.0, T, n, P,
                           model="merton", mu=r - q, sigma=SIG, lam=0.5, mu_j=-0.05, delta=0.15,
                           measure="Q-model:merton", r=r, q=q, seed=7)
    assert_close(res.simulated_rv, est.mean, rtol=1e-14, label="mean")
    assert_close(res.simulated_rv_stderr, est.stderr, rtol=1e-12, label="stderr")
    assert res.diagnostics["seed"] == 7 and res.diagnostics["seed_drawn"] is False


def test_simulation_seed_none_replays():
    kw = dict(S=100.0, n_steps=8, n_paths=300)
    a = jump_bias(SIG, 0.5, -0.05, 0.15, T, seed=None, **kw)
    assert a.diagnostics["seed_drawn"] is True
    b = jump_bias(SIG, 0.5, -0.05, 0.15, T, seed=a.diagnostics["seed"], **kw)
    assert_close(b.simulated_rv, a.simulated_rv, rtol=1e-15, label="replay")
    assert_close(b.simulated_rv_stderr, a.simulated_rv_stderr, rtol=1e-15, label="replay SE")


# --------------------------------------------------------------------------------------------- labels
def test_label_units_types():
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T)
    assert isinstance(res, JumpBias)
    assert res.measure == "Q-model:merton"
    for f in ("strip_variance", "qv_variance", "bias", "bias_order3", "bias_order34", "numerical_strip",
              "simulated_rv", "simulated_rv_stderr", "discrete_target"):
        assert isinstance(getattr(res, f), float), f
        assert f in res.units, f
    with pytest.raises(TypeError):
        res.diagnostics["x"] = 1


# --------------------------------------------------------------------------------------------- input policy
@pytest.mark.parametrize("name, value", [
    ("sigma", -0.1), ("sigma", math.nan), ("lam", -0.5), ("lam", math.inf), ("mu_j", math.nan),
    ("delta", -0.15), ("T", 0.0), ("T", math.inf), ("r", math.inf), ("q", math.nan),
    ("sigma", np.array([0.2])), ("lam", True),
])
def test_invalid_input_raises_naming_argument(name, value):
    args = dict(sigma=SIG, lam=0.5, mu_j=-0.05, delta=0.15, T=T)
    args[name] = value
    pos = [args.pop(k) for k in ("sigma", "lam", "mu_j", "delta", "T")]
    with pytest.raises(ValueError, match=name):
        jump_bias(*pos, **args)


@pytest.mark.parametrize("kw, name", [(dict(S=0.0, strikes=np.arange(2.0, 600.0, 0.5)), "S"),
                                      (dict(S=100.0, n_steps=0, n_paths=10), "n_steps"),
                                      (dict(S=100.0, n_steps=10, n_paths=1.5), "n_paths"),
                                      (dict(S=100.0, n_steps=10, n_paths=1), "n_paths"),
                                      (dict(S=math.inf, n_steps=10, n_paths=10), "S"),
                                      (dict(S=100.0, strikes=np.arange(90.0, 110.0, 5.0)), "strikes"),
                                      (dict(S=100.0, strikes=np.array([[90.0, 100.0, 110.0]])),
                                       "strikes"),
                                      (dict(S=100.0, n_steps=10, n_paths=10, seed=-1), "seed")])
def test_invalid_optional_inputs(kw, name):
    with pytest.raises(ValueError, match=name):
        jump_bias(SIG, 0.5, -0.05, 0.15, T, **kw)


@pytest.mark.parametrize("S", ["abc", -5.0, 0.0, math.inf, math.nan, np.array([100.0]), True])
def test_spot_is_validated_whenever_given(S):
    """R2-VS-07(c): ``S`` is not needed by the analytic fields, but a given ``S`` is validated (finite
    > 0 scalar, ValueError naming ``S``) instead of being recorded unvalidated in the diagnostics."""
    with pytest.raises(ValueError, match="S"):
        jump_bias(SIG, 0.5, -0.05, 0.15, T, S=S)


def test_unused_spot_is_recorded_as_a_validated_float():
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T, S=np.float64(100.0))
    assert type(res.diagnostics["S"]) is float
    assert_close(res.diagnostics["S"], 100.0, rtol=1e-15, label="S recorded")
    assert jump_bias(SIG, 0.5, -0.05, 0.15, T).diagnostics["S"] is None
    ref = jump_bias(SIG, 0.5, -0.05, 0.15, T)
    assert_close(res.bias, ref.bias, rtol=1e-15, label="S does not enter the analytic bias")


def test_non_finite_simulated_estimate_is_nan_with_reason(monkeypatch):
    """R2-VS-05: a non-finite simulated estimate (here one NaN sample injected into the payoff of the
    real ``path_expectation``) gives simulated_rv NaN with ``diagnostics["simulation_reason"]`` and a
    NaN z-score, never a number; the analytic fields are unaffected."""
    from dlab.models import paths as paths_mod

    real = paths_mod.path_expectation

    def nan_sample_expectation(payoff, *args, **kw):
        def poisoned(batch):
            out = np.array(payoff(batch), dtype=float)
            out[0] = np.nan
            return out
        return real(poisoned, *args, **kw)

    monkeypatch.setattr(paths_mod, "path_expectation", nan_sample_expectation)
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T, S=100.0, n_steps=4, n_paths=50, seed=1)
    assert math.isnan(res.simulated_rv)
    reason = res.diagnostics["simulation_reason"]
    assert isinstance(reason, str) and reason
    assert math.isnan(res.diagnostics["simulation_z"])
    assert res.diagnostics["simulation_n_nonfinite_samples"] >= 1
    assert math.isfinite(res.discrete_target) and math.isfinite(res.bias)


def test_diagnostics_are_deeply_read_only():
    """R2-VS-06: the diagnostics tree is read-only at every level (mappings, sequences, arrays)."""
    res = jump_bias(SIG, 0.5, -0.05, 0.15, T, S=100.0, strikes=np.arange(2.0, 600.0, 0.5), n_steps=4,
                    n_paths=50, seed=1)

    def walk(obj, path):
        if isinstance(obj, dict) or isinstance(obj, (list, set)):
            raise AssertionError(f"{path} is a mutable {type(obj).__name__}")
        if isinstance(obj, np.ndarray):
            assert not obj.flags.writeable, path
        if hasattr(obj, "items"):
            for k, v in obj.items():
                walk(v, f"{path}[{k!r}]")
        elif isinstance(obj, tuple):
            for i, v in enumerate(obj):
                walk(v, f"{path}[{i}]")

    walk(res.diagnostics, "diagnostics")
    with pytest.raises(TypeError):
        res.diagnostics["S"] = 1.0  # type: ignore[index]
