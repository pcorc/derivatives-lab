"""Input policy and measure labels of ``dlab.models.paths`` (contract §2 "Input policy", V2, R3).

Every invalid input raises ValueError naming the argument (AGENTS: no silent failure). Simulation
parameters refuse NaN as well as +/-inf (contract §0.2 D-inf: simulation parameters refuse NaN).
The measure rule (V2): ``mu`` is required; a ``"Q"`` / ``"Q-model:<id>"`` label needs ``r`` and
``q`` with ``|mu - (r - q)| <= 1e-15 max(1, |r - q|)``; a P label records ``r`` / ``q`` only.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import paths as pe
from dlab.tests._helpers import assert_close

BASE = dict(S0=100.0, T=1.0, n_steps=4, n_paths=10)
GBM = dict(mu=0.05, sigma=0.2)
MERTON = dict(model="merton", mu=0.0, sigma=0.2, lam=0.5, mu_j=-0.05, delta=0.15)


def _sim(**over):
    kw = {**BASE, **GBM, **over}
    return pe.simulate_paths(kw.pop("S0"), kw.pop("T"), kw.pop("n_steps"), kw.pop("n_paths"), **kw)


@pytest.mark.parametrize("over, name", [
    ({"S0": 0.0}, "S0"), ({"S0": -1.0}, "S0"), ({"S0": math.nan}, "S0"), ({"S0": math.inf}, "S0"),
    ({"S0": 0.0, **MERTON}, "S0"),
    ({"T": 0.0}, "T"), ({"T": -1.0}, "T"), ({"T": math.nan}, "T"), ({"T": -math.inf}, "T"),
    ({"sigma": -0.1}, "sigma"), ({"sigma": math.nan}, "sigma"), ({"sigma": math.inf}, "sigma"),
    ({"mu": None}, "mu"), ({"mu": math.nan}, "mu"), ({"mu": math.inf}, "mu"),
    ({"n_steps": 0}, "n_steps"), ({"n_steps": 1.5}, "n_steps"), ({"n_steps": 4.0}, "n_steps"),
    ({"n_steps": "4"}, "n_steps"), ({"n_steps": True}, "n_steps"), ({"n_steps": None}, "n_steps"),
    ({"n_paths": 0}, "n_paths"), ({"n_paths": 10.0}, "n_paths"), ({"n_paths": -2}, "n_paths"),
    ({"n_paths": 9, "antithetic": True}, "n_paths"),
    ({"antithetic": "yes"}, "antithetic"),
    ({"model": "heston"}, "model"), ({"model": None}, "model"),
    ({"measure": "X"}, "measure"), ({"measure": "Q-model:"}, "measure"),
    ({"measure": "traded"}, "measure"), ({"measure": "Q-model-free"}, "measure"),
    ({"batch_size": 0}, "batch_size"), ({"batch_size": 2.0}, "batch_size"),
    ({"batch_size": 3, "antithetic": True}, "batch_size"),
    ({"seed": -1}, "seed"), ({"seed": 1.5}, "seed"),
    ({"r": math.inf}, "r"), ({"q": math.nan}, "q"),
])
def test_simulate_paths_refuses_invalid_input_naming_the_argument(over, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _sim(**over)


@pytest.mark.parametrize("arg", ["S0", "T", "mu", "sigma", "r", "q"])
def test_array_parameters_are_refused(arg):
    """MC entry points take scalars only (conventions §5), even a one-element array."""
    over = {arg: np.array([0.05 if arg in ("mu", "r", "q") else 1.0])}
    with pytest.raises(ValueError, match=rf"\b{arg}\b"):
        _sim(**over)
    over = {arg: [1.0]}
    with pytest.raises(ValueError, match=rf"\b{arg}\b"):
        _sim(**over)


def test_zero_d_arrays_and_numpy_scalars_are_scalars():
    p = _sim(S0=np.float64(100.0), T=np.array(1.0), n_steps=np.int64(4), n_paths=np.int32(10))
    assert isinstance(p.mu, float) and isinstance(p.sigma, float) and isinstance(p.dt, float)
    assert p.paths.shape == (10, 5)


@pytest.mark.parametrize("over, name", [
    ({"lam": None}, "lam"), ({"mu_j": None}, "mu_j"), ({"delta": None}, "delta"),
    ({"lam": -0.1}, "lam"), ({"delta": -0.1}, "delta"), ({"lam": math.nan}, "lam"),
    ({"mu_j": math.inf}, "mu_j"), ({"delta": math.nan}, "delta"),
    ({"lam": np.array([0.5])}, "lam"),
])
def test_merton_parameters_are_required_and_validated(over, name):
    kw = {**MERTON, **over}
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _sim(**kw)


@pytest.mark.parametrize("model", ["gbm", "abm"])
@pytest.mark.parametrize("name", ["lam", "mu_j", "delta"])
def test_merton_parameters_refused_for_other_models(model, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _sim(model=model, **{name: 0.1})


def test_abm_start_may_be_zero_or_negative():
    p = _sim(model="abm", S0=-3.0, mu=0.0, sigma=1.0)
    assert_close(p.paths[:, 0], -3.0, rtol=1e-15)
    p = _sim(model="abm", S0=0.0, mu=0.0, sigma=1.0)
    assert_close(p.paths[:, 0], 0.0, atol=1e-300)


# ----------------------------------------------------------------------------------- measures (V2)
def test_measure_defaults_to_p_and_records_optional_r_q():
    p = _sim()
    assert p.measure == "P"
    assert p.diagnostics["r"] is None and p.diagnostics["q"] is None
    p = _sim(r=0.03, q=0.01)              # P label: r, q only recorded, mu free
    assert p.measure == "P"
    assert_close([p.diagnostics["r"], p.diagnostics["q"]], [0.03, 0.01], rtol=1e-15)
    p = _sim(measure="P-forecast:garch")
    assert p.measure == "P-forecast:garch"


@pytest.mark.parametrize("label", ["Q", "Q-model:merton"])
def test_q_labels_need_r_q_and_mu_equal_r_minus_q(label):
    kw = MERTON if label.endswith("merton") else GBM
    kw = {**kw, "mu": 0.03 - 0.01}
    p = _sim(**kw, measure=label, r=0.03, q=0.01)
    assert p.measure == label
    with pytest.raises(ValueError, match=r"\br\b"):
        _sim(**kw, measure=label, q=0.01)
    with pytest.raises(ValueError, match=r"\bq\b"):
        _sim(**kw, measure=label, r=0.03)
    with pytest.raises(ValueError, match=r"\bmu\b"):
        _sim(**{**kw, "mu": 0.05}, measure=label, r=0.03, q=0.01)


def test_q_drift_tolerance_is_relative_1e_15():
    r, q = 0.05, 0.02
    ok = (r - q) * (1.0 + 4e-16)
    _sim(mu=ok, measure="Q", r=r, q=q)
    with pytest.raises(ValueError, match=r"\bmu\b"):
        _sim(mu=(r - q) + 1e-14, measure="Q", r=r, q=q)
    big = 50.0                                     # tolerance scales with max(1, |r - q|)
    _sim(mu=big * (1.0 + 5e-16), measure="Q", r=big, q=0.0)


# ----------------------------------------------------------------------------------- barriers
@pytest.mark.parametrize("kw, name", [
    ({"level": math.inf, "side": "down"}, "level"), ({"level": math.nan, "side": "down"}, "level"),
    ({"level": "90", "side": "down"}, "level"), ({"level": np.array([90.0]), "side": "down"}, "level"),
    ({"level": 90.0, "side": "left"}, "side"), ({"level": 90.0, "side": None}, "side"),
    ({"level": 90.0, "side": "down", "growth": math.nan}, "growth"),
    ({"level": 90.0, "side": "down", "growth": math.inf}, "growth"),
    ({"level": 90.0, "side": "down", "bridge": 1}, "bridge"),
])
def test_barrier_spec_validation(kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        pe.BarrierSpec(**kw)


def test_barrier_spec_is_a_value_type():
    a = pe.BarrierSpec(level=90.0, side="down")
    b = pe.BarrierSpec(level=90.0, side="down")
    assert a == b                                   # default eq=True (contract §0.5 value types)
    assert a.bridge is True
    assert_close(a.growth, 0.0, atol=1e-300)
    assert isinstance(a.level, float) and isinstance(a.growth, float)


@pytest.mark.parametrize("model, extra", [("gbm", {}), ("merton", MERTON)])
@pytest.mark.parametrize("level", [0.0, -5.0])
def test_barrier_level_must_be_positive_for_lognormal_models(model, extra, level):
    kw = {**GBM, **extra, "model": model}
    with pytest.raises(ValueError, match=r"\blevel\b"):
        _sim(**kw, barrier=pe.BarrierSpec(level=level, side="down"))


def test_abm_barrier_level_may_be_negative():
    p = _sim(model="abm", S0=0.0, mu=0.0, sigma=1.0, barrier=pe.BarrierSpec(level=-1.0, side="down"))
    assert p.barrier is not None and p.barrier.survival_weight.shape == (10,)


def test_barrier_must_be_a_barrier_spec():
    with pytest.raises(ValueError, match=r"\bbarrier\b"):
        _sim(barrier={"level": 90.0, "side": "down"})


# ----------------------------------------------------------------------------------- path_expectation
def test_path_expectation_validates_payoff_and_discount():
    kw = {**BASE, **GBM}
    args = (kw.pop("S0"), kw.pop("T"), kw.pop("n_steps"), kw.pop("n_paths"))
    with pytest.raises(ValueError, match=r"\bpayoff\b"):
        pe.path_expectation("not callable", *args, **kw)
    with pytest.raises(ValueError, match=r"\bpayoff\b"):
        pe.path_expectation(lambda b: b.paths[:, -1:], *args, **kw)     # (b, 1), not (b,)
    with pytest.raises(ValueError, match=r"\bpayoff\b"):
        pe.path_expectation(lambda b: 1.0, *args, **kw)
    for bad in (0.0, -1.0, math.inf, math.nan, np.array([1.0])):
        with pytest.raises(ValueError, match=r"\bdiscount\b"):
            pe.path_expectation(lambda b: b.paths[:, -1], *args, discount=bad, **kw)
    with pytest.raises(ValueError, match=r"\bmu\b"):
        pe.path_expectation(lambda b: b.paths[:, -1], *args, mu=None, sigma=0.2)


def test_path_expectation_nan_payoff_propagates_with_a_count():
    est = pe.path_expectation(lambda b: np.where(np.arange(b.paths.shape[0]) == 3, np.nan, 1.0),
                              100.0, 1.0, 2, 8, mu=0.0, sigma=0.2)
    assert math.isnan(est.mean) and math.isnan(est.stderr)
    assert est.diagnostics["n_nonfinite_samples"] == 1


def test_path_expectation_infinite_payoff_gives_nan_without_warning():
    """An inf sample in an early batch must not raise an inf - inf RuntimeWarning in the merge of
    later batches (the suite runs with -W error::RuntimeWarning); the estimate is NaN."""
    def payoff(b):
        out = np.ones(b.paths.shape[0])
        if b.diagnostics["batch_index"] == 0:
            out[0] = np.inf
        return out

    for anti in (False, True):
        est = pe.path_expectation(payoff, 100.0, 1.0, 2, 12, mu=0.0, sigma=0.2, batch_size=4,
                                  antithetic=anti)
        assert math.isnan(est.mean) and math.isnan(est.stderr)
        assert est.diagnostics["n_nonfinite_samples"] == 1


def test_path_expectation_payoff_errors_propagate_unchanged():
    class Boom(ValueError):
        pass

    def payoff(b):
        raise Boom("my payoff failed")

    with pytest.raises(Boom, match="my payoff failed"):
        pe.path_expectation(payoff, 100.0, 1.0, 2, 4, mu=0.0, sigma=0.2)


def test_bridge_with_underflowing_variance_has_no_warning():
    """sigma^2 dt underflows to 0 for sigma 1e-200: the crossing probability between two positive
    ends is 0 (a = inf), without a divide-by-zero warning."""
    p = pe.simulate_paths(100.0, 1.0, 4, 3, mu=0.0, sigma=1e-200,
                          barrier=pe.BarrierSpec(level=90.0, side="down"))
    assert not np.any(p.barrier.hit)
    assert_close(p.barrier.survival_weight, 1.0, rtol=1e-15)


def test_path_expectation_single_sample_has_nan_stderr_without_warning():
    est = pe.path_expectation(lambda b: b.paths[:, -1], 100.0, 1.0, 2, 1, mu=0.0, sigma=0.2)
    assert math.isfinite(est.mean) and math.isnan(est.stderr)
    assert est.diagnostics["stderr_reason"] == "n_samples < 2"


# ----------------------------------------------------------------------------------- knock_out_call_mc
KO = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25, q=0.02)


def _ko(**over):
    kw = {**KO, "H": 90.0, "n_steps": 4, "n_paths": 10, **over}
    return pe.knock_out_call_mc(kw.pop("S"), kw.pop("K"), kw.pop("T"), kw.pop("r"), kw.pop("sigma"),
                                kw.pop("q"), **kw)


@pytest.mark.parametrize("over, name", [
    ({"S": 0.0}, "S"), ({"S": math.nan}, "S"), ({"K": 0.0}, "K"), ({"K": math.inf}, "K"),
    ({"T": 0.0}, "T"), ({"r": math.nan}, "r"), ({"sigma": -0.2}, "sigma"), ({"q": math.inf}, "q"),
    ({"H": 0.0}, "H"), ({"H": -1.0}, "H"), ({"H": math.nan}, "H"),
    ({"side": "sideways"}, "side"), ({"growth": math.inf}, "growth"),
    ({"estimator": "mean"}, "estimator"), ({"bridge": "yes"}, "bridge"),
    ({"n_steps": 0}, "n_steps"), ({"n_paths": 0}, "n_paths"),
    ({"n_paths": 9, "antithetic": True}, "n_paths"), ({"batch_size": 0}, "batch_size"),
    ({"K": np.array([100.0])}, "K"), ({"S": np.array([100.0])}, "S"), ({"seed": "x"}, "seed"),
])
def test_knock_out_call_mc_refuses_invalid_input(over, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        _ko(**over)


def test_knock_out_call_mc_has_no_mu_and_no_greeks_arguments():
    import inspect
    params = inspect.signature(pe.knock_out_call_mc).parameters
    assert "mu" not in params and "greeks" not in params and "right" not in params
    assert list(params)[:6] == ["S", "K", "T", "r", "sigma", "q"]


# ----------------------------------------------------------------------------------- ABM under Q
@pytest.mark.parametrize("label", ["Q", "Q-model:bachelier"])
def test_abm_q_label_needs_r_equal_q(label):
    """Review R1-PM-05. Risk-neutral arithmetic dynamics dX = (r - q) X dt + sigma_N dW have a
    state-dependent drift, so no constant ABM drift is risk-neutral unless r = q (mu = 0: a
    forward or futures price, pass q = r). Pre-fix an X0 = 4000 index with mu = 0.04 points/yr was
    labelled "Q" under r .05, q .01 (the Q drift would be (r - q) X ~ 160 points/yr)."""
    abm = dict(model="abm", S0=4000.0, sigma=50.0)
    with pytest.raises(ValueError, match=r"\bmu\b") as exc:
        _sim(**abm, mu=0.04, measure=label, r=0.05, q=0.01)
    assert "measure" in str(exc.value)
    with pytest.raises(ValueError, match=r"\bmu\b"):
        _sim(**abm, mu=0.0, measure=label, r=0.05, q=0.01)
    with pytest.raises(ValueError, match=r"\bmu\b"):
        _sim(**abm, mu=0.1, measure=label, r=0.03, q=0.03)
    p = _sim(**abm, mu=0.0, measure=label, r=0.03, q=0.03)        # futures-style martingale
    assert p.measure == label and p.model == "abm"
    p = _sim(**abm, mu=0.0, measure=label, r=0.0, q=0.0)
    assert p.measure == label
    # P labels keep any explicit drift (r, q recorded only)
    p = _sim(**abm, mu=0.04, measure="P", r=0.05, q=0.01)
    assert p.measure == "P"
