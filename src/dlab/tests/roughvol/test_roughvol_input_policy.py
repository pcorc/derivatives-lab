"""Input policy of the B6 roughvol modules (Phase 6 contract §0.2 D-inf, RF2, RF14, §7.2 "input policy"; gate G6).

* H outside (0, 1) raises in ``fbm`` / ``rfsv`` / ``bias`` (H ∈ (0, ½) strictly is the forecaster's domain only,
  ERRATA RV-19); H = 0.6 / 0.95 are accepted there.
* ±inf, bools and None raise ValueError naming the argument everywhere; estimator and simulation inputs also refuse
  NaN, while the R1 closed forms propagate NaN cell by cell.
* ``fit_scaling`` raises when T < 10·max(Δ) (RF14, the one short-series rule).

Sources: Phase 6 contract §0.1 (R1), §0.2 (D-inf), RF2, RF14, §7.2; ERRATA RV-19; AGENTS.md "no silent failure".
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.roughvol import adapters, bias, fbm, rfsv, scaling
from dlab.tests._helpers import assert_close

_SIM = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)


def _call(fn, base, name, value):
    kw = dict(base)
    kw[name] = value
    return fn(**kw)


# (function, valid keyword call, arguments to poison) — every argument named in the error message
CASES = [
    (fbm.fbm_cov, dict(t=1.0, s=2.0, H=0.14), ("t", "s", "H")),
    (fbm.fgn_autocov, dict(k=1.0, H=0.14, h=1.0), ("k", "H", "h")),
    (fbm.simulate_fgn, dict(n=16, H=0.14, n_paths=1, h=1.0), ("n", "H", "n_paths", "h")),
    (rfsv.simulate_rfsv, dict(n_days=8, steps_per_day=2, n_paths=1, X0=-5.0, S0=100.0, mu=0.0, **_SIM),
     ("n_days", "H", "nu", "alpha", "m", "X0", "steps_per_day", "n_paths", "S0", "mu")),
    (rfsv.fou_variance, dict(H=0.14, nu=0.3, alpha=0.5), ("H", "nu", "alpha")),
    (rfsv.fou_autocov, dict(lag=2.0, H=0.14, nu=0.3, alpha=0.5), ("lag", "H", "nu", "alpha")),
    (rfsv.fou_autocov_closed_form, dict(lag=2.0, H=0.7, nu=0.3, alpha=0.5), ("lag", "H", "nu", "alpha")),
    (rfsv.m2_model, dict(lag=2.0, H=0.14, nu=0.3, alpha=0.5), ("lag", "H", "nu", "alpha")),
    (scaling.K_q, dict(q=2.0), ("q",)),
    (bias.f_theta, dict(theta=0.3, H=0.14), ("theta", "H")),
    (bias.m_delta, dict(lag=2.0, window=0.3, H=0.14, alpha=0.3), ("lag", "window", "H", "alpha")),
    (bias.table_c1, dict(H=0.14, alpha=0.3), ("H", "alpha")),
    (bias.bias_context, dict(window=0.3, deltas=tuple(range(1, 31)), H=0.14, alpha=1.0), ("window", "H", "alpha")),
    (bias.rv_noise_bias, dict(M=78, H=0.14, nu=0.3), ("M", "H", "nu")),
]
POISON = [("inf", np.inf), ("-inf", -np.inf), ("bool", True), ("None", None)]
#: arguments whose frozen default is None (None is a valid value there, not a poison): X0=None means X0 = m
NONE_IS_DEFAULT = {(rfsv.simulate_rfsv, "X0")}


@pytest.mark.parametrize("fn, base, names", CASES, ids=[c[0].__name__ for c in CASES])
def test_inf_bool_none_raise_naming_the_argument(fn, base, names):
    _call(fn, base, names[0], base[names[0]])                          # the base call is valid
    for name in names:
        for tag, value in POISON:
            if value is None and (fn, name) in NONE_IS_DEFAULT:
                continue
            with pytest.raises(ValueError, match=rf"\b{name}\b"):
                _call(fn, base, name, value)


def test_X0_none_is_the_documented_default_m():
    """``X0=None`` (the frozen default) starts the path at the mean level m (contract §7.1)."""
    p = rfsv.simulate_rfsv(8, X0=None, **_SIM)
    assert_close(p.log_sigma[:, 0], _SIM["m"], rtol=1e-15, label="X0 = m")


@pytest.mark.parametrize("fn, base", [
    (fbm.simulate_fgn, dict(n=16)), (rfsv.simulate_rfsv, dict(n_days=8, nu=0.3, alpha=5e-4, m=-5.0)),
    (fbm.fbm_cov, dict(t=1.0, s=2.0)), (fbm.fgn_autocov, dict(k=1.0)),
    (bias.f_theta, dict(theta=0.3)), (rfsv.fou_variance, dict(nu=0.3, alpha=0.5)),
])
def test_H_domain_is_the_open_unit_interval(fn, base):
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match=r"\bH\b"):
            fn(H=bad, **base)
    for ok in (0.02, 0.6, 0.95):                                      # RV-19: H > ½ is valid outside forecast.py
        fn(H=ok, **base)


def test_simulation_parameters_refuse_nan():
    for name in ("H", "nu", "alpha", "m", "X0"):
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            _call(rfsv.simulate_rfsv, dict(n_days=8, X0=-5.0, **_SIM), name, np.nan)
    with pytest.raises(ValueError, match=r"\bH\b"):
        fbm.simulate_fgn(8, np.nan)
    with pytest.raises(ValueError, match=r"\bh\b"):
        fbm.simulate_fgn(8, 0.14, h=np.nan)


def test_integer_arguments():
    for bad in (2.5, 0, -1, "8", np.float64(8.0)):
        with pytest.raises(ValueError, match=r"\bn\b"):
            fbm.simulate_fgn(bad, 0.14)
    with pytest.raises(ValueError, match="steps_per_day"):
        rfsv.simulate_rfsv(8, steps_per_day=0, **_SIM)
    fbm.simulate_fgn(np.int64(8), 0.14)


def test_series_inputs_refuse_nan_inf_none_and_bools():
    x = np.cumsum(np.random.default_rng(0).standard_normal(400)) * 0.05
    for bad in (np.r_[x[:-1], np.nan], np.r_[x[:-1], np.inf], None, np.ones(400, dtype=bool), "x"):
        with pytest.raises(ValueError, match=r"\bx\b"):
            scaling.fit_scaling(bad, input_scale="log_sigma")
        with pytest.raises(ValueError, match="log_sigma"):
            scaling.m_q_delta(bad)
    with pytest.raises(ValueError, match=r"\bx\b"):
        scaling.fit_scaling(x.reshape(20, 20), input_scale="log_sigma")
    for bad in (None, np.array([True, False]), np.array([1e-4, -np.inf])):
        with pytest.raises(ValueError, match=r"\brv\b"):
            adapters.prepare_rv(bad, estimator="rv5")


def test_short_series_rule_RF14():
    x = np.cumsum(np.random.default_rng(1).standard_normal(400)) * 0.05
    with pytest.raises(ValueError, match="10"):
        scaling.fit_scaling(x[:299], input_scale="log_sigma")
    with pytest.raises(ValueError, match="10"):
        scaling.fit_scaling(x[:99], input_scale="log_sigma", deltas=tuple(range(1, 11)))
    scaling.fit_scaling(x[:100], input_scale="log_sigma", deltas=tuple(range(1, 11)))


def test_rho_must_be_none_and_seed_policy():
    with pytest.raises(ValueError, match=r"\brho\b"):
        rfsv.simulate_rfsv(8, rho=0.0, **_SIM)
    for bad in (-1, 1.5, True, "0"):
        with pytest.raises(ValueError, match="seed"):
            fbm.simulate_fgn(8, 0.14, seed=bad)
        with pytest.raises(ValueError, match="seed"):
            rfsv.simulate_rfsv(8, seed=bad, **_SIM)
