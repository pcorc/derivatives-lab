"""Seeded GARCH-family simulation ``garch.simulate`` / ``SimulatedGarch`` (Phase 6 contract R3, §0.5, §5.3, §5.4;
gate G4).

Rows covered:

* **draw for draw vs the oracle**: ``simulate(spec, params, n, seed=s)`` (n_paths 1) equals
  ``_p6_oracle.garch.simulate(..., rng=default_rng(s))`` (the readers' loop recipe) for GARCH-normal, GJR,
  GARCH-t, ARCH(2), GARCH(1,2) and a constant mean (rtol 1e-14);
* **structure**: shape (n_paths, n); ``sigma2[:, t]`` is the variance of ``returns[:, t]`` (the standardized
  residuals equal the law's normative draws z of shape (n_paths, n + burn) after the burn-in); path 0 does not
  depend on ``n_paths``; arrays read-only;
* **start**: σ²_0 = σ̄² by default (burn 0: ``sigma2[:, 0]`` = σ̄²), a given ``sigma2_0`` is used, and
  ``sigma2_0`` is required when the persistence is ≥ 1 (ValueError naming ``sigma2_0``);
* **stationarity (MC)**: started at σ̄², E r_t² = σ̄² at every t; the cross-path mean of r_T² at T = 50 within a
  z_B(1, .01) band (4000 paths);
* **labels and R3**: ``measure`` "P" only (``"Q"`` raises naming ``measure``); ``seed=None`` records an integer
  that replays; a Generator is recorded as ``"generator"``; the default seed is 0.

Golden sources: ``dlab.tests._p6_oracle.garch.simulate`` (an independent loop) and in-test numpy draws.

Sources: Phase 6 interface contract §0.1 R3, §0.5 (SimulatedGarch "P" only), §5.3, §5.4; SPEC_GREEKS §3.9; ERRATA
GV-07 (pre-sample asymmetric term κ⁻σ²_0).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.tests._p6_oracle import garch as O
from dlab.tests.volforecast._oracle_b4 import GARCH, GJR, okw
from dlab.volforecast import garch as G


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


CASES = [
    (G.GarchSpec(), GARCH),
    (G.GarchSpec(o=1), GJR),
    (G.GarchSpec(dist="t"), {**GARCH, "nu": 6.0}),
    (G.GarchSpec(p=2, q=0), {"omega": 4e-5, "alpha[1]": 0.4, "alpha[2]": 0.3}),
    (G.GarchSpec(p=1, q=2), {"omega": 2e-6, "alpha[1]": 0.08, "beta[1]": 0.5, "beta[2]": 0.4}),
    (G.GarchSpec(mean="constant"), {"mu": 2e-4, **GARCH}),
]


@pytest.mark.parametrize("spec, params", CASES, ids=lambda x: getattr(x, "model_id", "p"))
def test_simulate_reproduces_the_oracle_draw_for_draw(spec, params):
    d = O.unpack(params, **okw(spec))
    sim = G.simulate(spec, params, 700, burn=300, seed=42)
    eps, s2 = O.simulate(d["omega"], d["alpha"], d["gamma"], d["beta"], 700, rng=np.random.default_rng(42),
                         burn=300, dist=spec.dist, nu=d["nu"])
    assert sim.returns.shape == sim.sigma2.shape == (1, 700)
    assert_close(sim.sigma2[0], s2, rtol=1e-14, label="sigma2")
    assert_close(sim.returns[0], eps + d["mu"], rtol=1e-14, atol=1e-18, label="returns")
    assert sim.measure == "P" and sim.spec == spec and dict(sim.params) == params
    assert sim.diagnostics["seed"] == 42 and sim.diagnostics["burn"] == 300
    assert sim.diagnostics["model_id"] == spec.model_id


def test_sigma2_is_the_variance_of_the_return_it_indexes():
    spec = G.GarchSpec(o=1, dist="t")
    params = {**GJR, "nu": 5.0}
    sim = G.simulate(spec, params, 200, n_paths=3, burn=50, seed=7)
    rng = np.random.default_rng(7)
    z = rng.standard_t(5.0, (3, 250)) * np.sqrt(3.0 / 5.0)
    assert_close(sim.returns / np.sqrt(sim.sigma2), z[:, 50:], rtol=1e-12, atol=1e-15)


def test_path_zero_does_not_depend_on_n_paths():
    one = G.simulate(G.GarchSpec(), GARCH, 300, seed=5)
    many = G.simulate(G.GarchSpec(), GARCH, 300, n_paths=4, seed=5)
    assert many.n_paths == 4 and many.n == 300
    assert_close(many.returns[0], one.returns[0], rtol=1e-15, atol=1e-300)
    assert_close(many.sigma2[0], one.sigma2[0], rtol=1e-15)
    assert not np.allclose(many.returns[1], many.returns[0])


def test_start_values():
    vbar = 1e-6 / (1.0 - 0.98)
    sim = G.simulate(G.GarchSpec(), GARCH, 10, n_paths=2, burn=0)
    assert_close(sim.sigma2[:, 0], vbar, rtol=1e-15)
    assert sim.diagnostics["start"] == "unconditional_variance" and sim.diagnostics["seed"] == 0
    given = G.simulate(G.GarchSpec(), GARCH, 10, burn=0, sigma2_0=3e-4)
    assert_close(given.sigma2[0, 0], 3e-4, rtol=1e-15)
    igarch = {"omega": 1e-6, "alpha[1]": 0.1, "beta[1]": 0.9}
    with pytest.raises(ValueError, match="sigma2_0"):
        G.simulate(G.GarchSpec(), igarch, 10)
    s = G.simulate(G.GarchSpec(), igarch, 10, burn=0, sigma2_0=1e-4)
    eps, s2 = O.simulate(1e-6, (0.1,), (), (0.9,), 10, rng=np.random.default_rng(0), burn=0, sigma2_0=1e-4)
    assert_close(s.sigma2[0], s2, rtol=1e-14)


def test_gjr_presample_uses_kappa_minus_sigma2_0():
    """σ²_1 = ω + α ε_0² + γ ε_0²·1(ε_0 < 0) + β σ²_0 uses the realized first shock; the pre-sample term enters
    only through σ²_0's lag (κ⁻σ²_0 = σ²_0/2 for the symmetric laws, GV-07): checked on a GJR(2,1,1) whose second
    lag reaches the pre-sample at t = 1."""
    spec = G.GarchSpec(p=2, o=1, q=1)
    params = {"omega": 2e-6, "alpha[1]": 0.02, "alpha[2]": 0.03, "gamma[1]": 0.08, "beta[1]": 0.85}
    sim = G.simulate(spec, params, 5, burn=0, seed=3)
    eps, s2 = O.simulate(2e-6, (0.02, 0.03), (0.08,), (0.85,), 5, rng=np.random.default_rng(3), burn=0)
    assert_close(sim.sigma2[0], s2, rtol=1e-14)


def test_stationary_second_moment_monte_carlo():
    """Started at σ̄² with pre-sample ε² = σ² = σ̄², E σ²_t = E r_t² = σ̄² at every t (exactly)."""
    gen = independent_seeds(1, base=20261125)[0]
    sim = G.simulate(G.GarchSpec(o=1), GJR, 50, n_paths=4000, burn=0, seed=gen)
    r2 = sim.returns[:, -1] ** 2
    vbar = 1e-6 / (1.0 - 0.975)
    assert sim.diagnostics["seed"] == "generator"
    assert_mc_within(r2.mean(), r2.std(ddof=1) / np.sqrt(r2.size), vbar, n_tests=1, label="E r_T^2")


def test_measure_is_p_only():
    for bad in ("Q", "P-forecast:garch11-normal", "traded", None):
        with pytest.raises(ValueError, match="measure"):
            G.simulate(G.GarchSpec(), GARCH, 10, measure=bad)


def test_seed_none_records_entropy_that_replays():
    a = G.simulate(G.GarchSpec(), GARCH, 50, seed=None)
    assert a.diagnostics["seed_drawn"] is True and isinstance(a.diagnostics["seed"], int)
    b = G.simulate(G.GarchSpec(), GARCH, 50, seed=a.diagnostics["seed"])
    assert_close(b.returns, a.returns, rtol=1e-15, atol=1e-300)


def test_result_is_read_only_and_labelled():
    sim = G.simulate(G.GarchSpec(), GARCH, 20)
    for arr in (sim.returns, sim.sigma2):
        with pytest.raises(ValueError):
            arr[0, 0] = 1.0
    with pytest.raises(TypeError):
        sim.params["omega"] = 1.0
    assert "decimal^2 per session" in sim.units["sigma2"]
    assert sim != G.simulate(G.GarchSpec(), GARCH, 20)          # eq=False: identity equality
    with pytest.raises(ValueError, match="measure"):
        G.SimulatedGarch(returns=sim.returns, sigma2=sim.sigma2, spec=sim.spec, params=sim.params, measure="Q")


def test_simulate_input_policy():
    for kw, name in (({"n_paths": 0}, "n_paths"), ({"burn": -1}, "burn"), ({"n_paths": True}, "n_paths"),
                     ({"sigma2_0": -1e-4}, "sigma2_0"), ({"sigma2_0": np.inf}, "sigma2_0"),
                     ({"sigma2_0": 0.0}, "sigma2_0"), ({"seed": -1}, "seed"), ({"seed": 1.5}, "seed")):
        with pytest.raises(ValueError, match=name):
            G.simulate(G.GarchSpec(), GARCH, 10, **kw)
    with pytest.raises(ValueError, match="n"):
        G.simulate(G.GarchSpec(), GARCH, 0)
    with pytest.raises(ValueError, match="params"):
        G.simulate(G.GarchSpec(), {"omega": 1e-6, "alpha[1]": 0.1}, 10)
