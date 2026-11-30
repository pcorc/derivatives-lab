"""VR3 origin conditioning of GARCH shock samples (Phase 8 contract §10.2 VR-G5).

Rules (exact): no ``fit=`` → point_in_time False with "origin_state_unverified"; burn > 0 or an unconditional
start → False with "burn_in_start" (with or without a fit); with ``fit=``: σ²_0 ≠ fit.sigma2_next, another model id
or other parameters (rtol 1e-15) raise naming ``sim``; a full match on a point-in-time fit → True; a fit that is not
point in time (``lookahead="full_sample"``) gives False with "fit_not_point_in_time" and its lookahead propagates;
max lag > 1 (p, o or q > 1) raises naming ``sim``; ``horizon_sessions`` beyond the simulation raises naming it.
The fit is a real ``garch.fit`` on returns drawn by the G0 oracle's own GARCH simulation (never by the code under
test); conditioned simulations use ``params=fit.params`` and ``sigma2_0=fit.sigma2_next``.

Sources: Phase 8 interface contract §0.3 VR3, VR4, §10.2 VR-G5; owner question 16; conventions §7.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.exposure.p_scenarios import shocks_from_garch
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import risk as O
from dlab.tests.risk.test_shock_adapters import ONE_DAY, UND, garch_spec
from dlab.volforecast import garch


def _oracle_returns() -> np.ndarray:
    """1500 daily log returns of a GARCH(1,1) path drawn session by session in-test (μ 3e-4, ω 2e-6, α .08,
    β .90; the G0 oracle's recursion ``O.garch_simulate_logret`` with one path per session)."""
    rng = np.random.default_rng(20261130)
    r = np.empty(1500)
    v = 1.5e-4
    for t in range(r.size):
        r[t] = O.garch_simulate_logret(1, omega=2e-6, alpha_g=0.08, beta=0.90, mu=3e-4, sigma2_1=v, H=1,
                                       seed=rng)[0]
        e = r[t] - 3e-4
        v = 2e-6 + 0.08 * e * e + 0.90 * v
    return r


@pytest.fixture(scope="module")
def returns():
    return _oracle_returns()


@pytest.fixture(scope="module")
def fit(returns):
    return garch.fit(returns, garch_spec())


@pytest.fixture(scope="module")
def fit_full_sample(returns):
    return garch.fit(returns, garch_spec(), lookahead="full_sample")


def _sim(fit, *, burn=0, sigma2_0="fit", params=None, spec=None, n=5, n_paths=16, seed=1):
    s0 = fit.sigma2_next if sigma2_0 == "fit" else sigma2_0
    return garch.simulate(spec or fit.spec, dict(params if params is not None else fit.params), n,
                          n_paths=n_paths, burn=burn, sigma2_0=s0, seed=seed)


def _shocks(sim, fit=None, h=1):
    return shocks_from_garch(sim, underlying=UND, horizon_sessions=h, horizon_years=h * ONE_DAY, fit=fit)


def test_without_fit_the_origin_is_unverified(fit):
    s = _shocks(_sim(fit))
    assert s.point_in_time is False and s.reason == "origin_state_unverified" and s.lookahead is None


@pytest.mark.parametrize("with_fit", [False, True])
def test_burn_in_or_unconditional_start_is_never_point_in_time(fit, with_fit):
    a = _shocks(_sim(fit, burn=10), fit if with_fit else None)
    assert a.point_in_time is False and a.reason == "burn_in_start"
    b = _shocks(_sim(fit, sigma2_0=None), fit if with_fit else None)
    assert b.diagnostics["generator"]["start"] == "unconditional_variance"
    assert b.point_in_time is False and b.reason == "burn_in_start"


def test_full_match_with_a_point_in_time_fit_is_point_in_time(fit):
    assert fit.point_in_time is True
    s = _shocks(_sim(fit), fit, h=3)
    assert s.point_in_time is True and s.reason is None and s.lookahead is None
    assert s.diagnostics["fit"]["model_id"] == "garch11-normal"
    assert_close(s.diagnostics["fit"]["sigma2_next"], fit.sigma2_next, rtol=1e-15)


def test_sigma2_0_other_than_sigma2_next_raises_naming_sim(fit):
    with pytest.raises(ValueError, match="sim"):
        _shocks(_sim(fit, sigma2_0=fit.sigma2_next * (1.0 + 1e-13)), fit)
    # within rtol 1e-15 it matches (one ulp)
    s = _shocks(_sim(fit, sigma2_0=float(np.nextafter(fit.sigma2_next, 1.0))), fit)
    assert s.point_in_time is True


def test_other_params_raise_naming_sim(fit):
    p = dict(fit.params)
    p["beta[1]"] = p["beta[1]"] * (1.0 - 1e-12)
    with pytest.raises(ValueError, match="sim"):
        _shocks(_sim(fit, params=p), fit)


def test_another_model_raises_naming_sim(fit):
    gjr = garch_spec(o=1)
    p = dict(fit.params)
    p["gamma[1]"] = 0.01
    with pytest.raises(ValueError, match="sim"):
        _shocks(_sim(fit, params=p, spec=gjr), fit)
    zero = garch_spec("zero")
    pz = {k: v for k, v in fit.params.items() if k != "mu"}
    with pytest.raises(ValueError, match="sim"):        # same model id, other parameter set
        _shocks(_sim(fit, params=pz, spec=zero), fit)


def test_fit_lookahead_propagates(fit_full_sample):
    f = fit_full_sample
    assert f.point_in_time is False and f.lookahead == "full_sample"
    s = _shocks(_sim(f), f)
    assert s.point_in_time is False and s.reason == "fit_not_point_in_time" and s.lookahead == "full_sample"


@pytest.mark.parametrize("orders", [(2, 0, 1), (1, 0, 2), (2, 1, 1)])
def test_higher_orders_raise_naming_sim(orders):
    p, o, q = orders
    spec = garch.GarchSpec(p=p, o=o, q=q, dist="normal", mean="zero")
    params = {"omega": 2e-6}
    params.update({f"alpha[{i + 1}]": 0.04 for i in range(p)})
    params.update({f"gamma[{i + 1}]": 0.01 for i in range(o)})
    params.update({f"beta[{i + 1}]": 0.45 for i in range(q)})
    sim = garch.simulate(spec, params, 3, n_paths=2, burn=0, sigma2_0=1e-4, seed=1)
    with pytest.raises(ValueError, match="sim"):
        _shocks(sim)


@pytest.mark.parametrize("orders", [(1, 0, 0), (1, 1, 1)])
def test_lag_one_orders_run(orders):
    p, o, q = orders
    spec = garch.GarchSpec(p=p, o=o, q=q, dist="normal", mean="zero")
    params = {"omega": 2e-6, "alpha[1]": 0.05}
    if o:
        params["gamma[1]"] = 0.05
    if q:
        params["beta[1]"] = 0.9
    sim = garch.simulate(spec, params, 3, n_paths=2, burn=0, sigma2_0=1e-4, seed=1)
    assert _shocks(sim, h=3).n_paths == 2


def test_horizon_beyond_the_simulation_raises_naming_horizon_sessions(fit):
    sim = _sim(fit, n=5)
    with pytest.raises(ValueError, match="horizon_sessions"):
        _shocks(sim, h=6)
    assert _shocks(sim, h=5).horizon_sessions == 5
