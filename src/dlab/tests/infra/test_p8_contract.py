"""Phase 8 exit test, written from the interface contract text (lead integration test, gate G10).

Contract §11 ("tests/infra/test_p8_contract.py"):

* **R1 / D-inf / bools** for every kernel of the §0.5 R1 scope: all-0-d input gives a Python float, a (1,) input
  stays (1,), broadcasting gives the broadcast shape, ±inf raises ``ValueError``, a bool raises ``ValueError``
  (no new named exemption in P8: "No new named exemption in P8"), NaN propagates cell by cell;
* **R3** for every seeded Phase 8 function: the default seed 0 is recorded, ``seed=None`` draws and records fresh
  entropy, ``seed=<recorded>`` replays bitwise, a Generator is recorded as ``"generator"``;
* **unchanged frozen signatures** (``inspect``) of ``heston.price``, ``heston.price_grid``, ``vol.implied_vol``,
  ``api.price``, ``option_surface``, ``book_surface``, ``structure_surface``, ``statarb.ols_hedge_ratio``,
  ``statarb.rolling_ols``, ``statarb.half_life``, ``econometrics.ols``, ``econometrics.rolling_ols``,
  ``garch.simulate``, ``exposure.revalue_scenarios``, ``paths.simulate_paths`` (pinned to the Phase 7 close-out
  text, verified against 15e29e9 at G10);
* the **Appendix A goldens re-asserted from ``_p8_oracle``** (the stored-by-recomputation values; the contract's
  printed digits are documentation), one or more library re-computations per domain;
* the **point-in-time checks**: statarb rolling outputs under a future perturbation, the identification R5
  trailing deciles, and the VaR conditioning rules VR3 / VR3b (GARCH point-in-time only with a matching ``fit=``;
  RFSV never; Heston "origin_state_unverified");
* the **new signatures** of §8.1 (``regime_map``, ``regime_timeline``: T-less, frozen relative order) and §10.1
  (``shocks_from_heston`` with ``S0`` and ``horizon_sessions``; ``var_report`` with ``taylor_levels``);
* the **VR5 Heston-row refusal**, the **MK-25 rule** (AST: ``frontier.py`` never calls the target-equality solver
  at E = max μ; plus a behavioural spy), the **Q-label refusals** (meanvar, VaR shock source, Heston P paths) and
  the **BA9 ``market.sigma`` refusal**.

Goldens come from ``dlab.tests._p8_oracle`` (independent numpy / scipy ports of the readers' scripts), never from
the code under test.

Sources: Phase 8 interface contract §0.1 (R1, R3), §0.2 (D-inf, frozen signatures), §0.3 BA9, MV4, MV6, SA6, VR2,
VR3, VR3b, VR4, VR5, ID5, §0.5 (R1 scope, point-in-time), §8.1, §10.1, §11, Appendix A; AGENTS.md hard rules.
"""
from __future__ import annotations

import ast
import inspect
import math
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest

import dlab
from dlab._util.rng import DEFAULT_SEED
from dlab.core.daycount import DAYS_PER_YEAR
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as OB
from dlab.tests._p8_oracle import dgraph as OD
from dlab.tests._p8_oracle import greeks as OG
from dlab.tests._p8_oracle import heston93 as OH
from dlab.tests._p8_oracle import ident as OI
from dlab.tests._p8_oracle import meanvar as OM
from dlab.tests._p8_oracle import risk as OR
from dlab.tests._p8_oracle import statarb as OS

PKG_ROOT = pathlib.Path(dlab.__file__).resolve().parent
A = 252.0
T30 = 30.0 / DAYS_PER_YEAR


def _v(golden_module, gid):
    return golden_module.GOLDENS[gid].values


def _s(golden_module, gid):
    return golden_module.GOLDENS[gid].setup


# --------------------------------------------------------------------------------------------- #
# R1 / D-inf / bools / NaN (contract §0.1 R1, §0.2 D-inf, §0.5 R1 scope)
# --------------------------------------------------------------------------------------------- #
def _kernels():
    from dlab.attribution import identification as ID
    from dlab.bachelier import bridge, carry, estimation, first_passage as fp, primes
    from dlab.greeks import regimes as RE
    from dlab.models import bachelier as MB
    from dlab.statarb import factors as FA
    from dlab.vol.implied import implied_normal_vol

    def price(r):
        return r.price

    return {
        # name: (callable, positional args (first one is varied), keywords, post-processing)
        "price_forward": (MB.price_forward, (100.0, 101.0, 0.5, 12.0), {}, price),
        "price": (MB.price, (100.0, 101.0, 0.5, 0.03, 12.0, 0.01), {}, price),
        "implied_normal_vol": (implied_normal_vol, (3.0, 100.0, 101.0, 0.5), {}, None),
        "touch_prob": (fp.touch_prob, (5.0, 20.0, T30), {}, None),
        "fp_density": (fp.fp_density, (0.05, 5.0, 20.0), {}, None),
        "fp_cdf": (fp.fp_cdf, (0.05, 5.0, 20.0), {}, None),
        "fp_mode": (fp.fp_mode, (5.0, 20.0), {}, None),
        "fp_median": (fp.fp_median, (5.0, 20.0), {}, None),
        "truncated_mean": (fp.truncated_mean, (5.0, 20.0, T30), {}, None),
        "absorbed_density": (fp.absorbed_density, (1.0, 5.0, 20.0, T30), {}, None),
        "no_touch_mass": (fp.no_touch_mass, (5.0, 20.0, T30), {}, None),
        "prime_value": (primes.prime_value, (2.0, 20.0, T30), {}, None),
        "normal_from_lognormal": (bridge.normal_from_lognormal, (0.2, 100.0, 1.0), {}, None),
        "lognormal_from_normal": (bridge.lognormal_from_normal, (20.0, 100.0, 1.0), {}, None),
        "directional_probability": (carry.directional_probability, (2.0, 20.0), {}, None),
        "buyer_advantage": (carry.buyer_advantage, (2.0, 20.0), {}, None),
        "sigma_n_from_k": (estimation.sigma_n_from_k, (5.0,), {}, None),
        "k_from_sigma_n": (estimation.k_from_sigma_n, (100.0,), {}, None),
        "marchenko_pastur_pdf": (FA.marchenko_pastur_pdf, (1.5, 0.2), {}, None),
        "marchenko_pastur_atom": (FA.marchenko_pastur_atom, (2.0,), {}, None),
        "marchenko_pastur_edges": (FA.marchenko_pastur_edges, (0.2,), {}, lambda t: t[1]),
        "flip_ratio": (RE.flip_ratio, (0.001, 10.0, 100.0, 0.2), {"sigma_sigma": 0.3, "dt": 1 / A}, None),
        "flip_tau": (RE.flip_tau, (0.2,), {"sigma_sigma": 0.3, "dt": 1 / A}, None),
        "sigma_sigma_from_d": (RE.sigma_sigma_from_d, (2.25,), {}, None),
        "bonferroni_power": (ID.bonferroni_power, (3.0, 15), {}, None),
    }


KERNELS = sorted(_kernels())


def _call(name, first):
    fn, args, kw, post = _kernels()[name]
    out = fn(first, *args[1:], **kw)
    return post(out) if post else out


@pytest.mark.parametrize("name", KERNELS)
def test_r1_shapes(name):
    first = _kernels()[name][1][0]
    out0 = _call(name, first)
    assert type(out0) is float, (name, type(out0))
    out1 = _call(name, np.array([first]))
    assert isinstance(out1, np.ndarray) and out1.shape == (1,), (name, getattr(out1, "shape", None))
    out2 = _call(name, np.full((2, 3), first))
    assert isinstance(out2, np.ndarray) and out2.shape == (2, 3), name
    assert_close(out2, np.full((2, 3), out0), rtol=1e-15, atol=0.0)


@pytest.mark.parametrize("name", KERNELS)
def test_d_inf_and_bools_raise_with_no_named_exemption(name):
    fn, args, kw, _ = _kernels()[name]
    for bad in (math.inf, -math.inf, True):
        with pytest.raises(ValueError):
            _call(name, bad)
    with pytest.raises(ValueError):
        _call(name, np.array([args[0], math.inf]))


@pytest.mark.parametrize("name", KERNELS)
def test_nan_propagates_cell_by_cell(name):
    first = _kernels()[name][1][0]
    out = _call(name, np.array([first, math.nan]))
    assert np.isfinite(out[0]) and np.isnan(out[1]), (name, out)


# --------------------------------------------------------------------------------------------- #
# R3 seeds (contract §0.1 R3)
# --------------------------------------------------------------------------------------------- #
def _recorded_seed(obj):
    for getter in (lambda o: o.seed, lambda o: o.diagnostics["seed"], lambda o: o["diagnostics"]["seed"],
                   lambda o: o["seed"]):
        try:
            return getter(obj)
        except (AttributeError, KeyError, TypeError):
            continue
    raise AssertionError(f"no recorded seed on {type(obj).__name__}")


def _seeded():
    from dlab.attribution import synthetic as SY
    from dlab.bachelier import replication as RP
    from dlab.distributions import sampling as SM
    return {
        "verify_edge": (lambda seed: SM.verify_edge(14, n=2000, seed=seed), lambda o: np.array([o.statistic])),
        "planted_exposure_panel": (
            lambda seed: SY.planted_exposure_panel(loadings=np.array([[1.0, 0.5]]), n_per_bucket=20,
                                                   noise_sd=0.1, seed=seed),
            lambda o: np.asarray(o.pairs[o.horizons[0]]["y"])),
        "simulate_bs_world": (
            lambda seed: SY.simulate_bs_world(n=30, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.9, 1.1),
                                              taus_sessions=(10, 30), horizons=("1d",), steps_per_session=4,
                                              seed=seed),
            lambda o: np.asarray(o.S)),
        "simulate_linear_spot_vol_world": (
            lambda seed: SY.simulate_linear_spot_vol_world(s=-0.8, sigma0=0.18, eta_sd=0.01, r=0.0, q=0.0, S0=100.0,
                                                           moves=(-0.01, 0.01), moneyness=(1.0,),
                                                           taus_sessions=(10.0,), dt=1 / A, seed=seed),
            lambda o: np.asarray(o.iv)),
        "hedging_illustration": (
            lambda seed: RP.hedging_illustration(sigma_n=20.0, T=0.5, K=100.0, F0=100.0, mu=0.0, financing_rate=0.0,
                                                 n_rebalances=4, n_paths=50, seed=seed),
            lambda o: np.asarray(o["pnl"])),
    }


@pytest.mark.parametrize("name", sorted(_seeded()))
def test_r3_seed_recording_and_replay(name):
    run, values = _seeded()[name]
    default = run(DEFAULT_SEED)
    assert _recorded_seed(default) == DEFAULT_SEED
    fresh = run(None)
    s = _recorded_seed(fresh)
    assert isinstance(s, int) and s != DEFAULT_SEED, s
    replay = run(s)
    np.testing.assert_array_equal(values(replay), values(fresh))        # bitwise replay
    gen = run(np.random.default_rng(5))
    assert _recorded_seed(gen) == "generator"
    np.testing.assert_array_equal(values(run(DEFAULT_SEED)), values(default))


def test_sample_node_is_reproducible_by_seed():
    from dlab.distributions.sampling import sample_node
    a = sample_node("Normal", {}, 500, seed=7)
    b = sample_node("Normal", {}, 500, seed=7)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, sample_node("Normal", {}, 500, seed=8))


# --------------------------------------------------------------------------------------------- #
# frozen signatures (contract §0.2 Phase 7 rules; §11)
# --------------------------------------------------------------------------------------------- #
FROZEN = {
    "dlab.models.heston.price": (
        "(S, K, T, r, q=0.0, right: 'str' = 'call', kappa: 'float' = 2.0, theta: 'float' = 0.04, xi: 'float' = 0.4, "
        "rho: 'float' = -0.7, v0: 'float' = 0.04, greeks: 'bool' = False, u_max: 'float | None' = None, "
        "n_nodes: 'int | None' = None, *, quad_tol: 'float' = 1e-12, max_nodes: 'int' = 262144) -> 'PricingResult'"),
    "dlab.models.heston.price_grid": (
        "(S, K, T, r, q=0.0, right='call', *, params, v0=None, greeks=False, quad_tol=1e-12, max_nodes=262144) "
        "-> 'PricingResult'"),
    "dlab.vol.implied.implied_vol": (
        "(price, S, K, T, r, q=0.0, right='call', *, return_info: 'bool' = False, tol: 'float' = 1e-12, "
        "max_iter: 'int' = 100)"),
    "dlab.api.price": (
        "(option: 'Option', market: 'Market', model: 'str' = 'black_scholes', greeks: 'bool' = False, **params) "
        "-> 'PricingResult'"),
    "dlab.statarb.hedge_ratios.ols_hedge_ratio": (
        "(y, x, cointegration_test: 'bool' = True, adf_lags: 'int' = 1) -> 'OLSResult'"),
    "dlab.statarb.hedge_ratios.rolling_ols": "(y, x, window: 'int' = 60)",
    "dlab.statarb.hedge_ratios.half_life": "(spread) -> 'float'",
    "dlab.econometrics.regression.ols": (
        "(y: 'Any', X: 'Any', *, add_constant: 'bool' = False, cov: 'str' = 'classical', lags: 'Any' = None, "
        "kernel: 'str' = 'bartlett', overlap: 'Any' = None, groups: 'Any' = None, small_sample: 'Any' = None, "
        "use_t: 'Any' = None, missing: 'str' = 'raise', names: 'Any' = None, measure: 'str' = 'P') -> 'OLSResult'"),
    "dlab.econometrics.regression.rolling_ols": (
        "(y: 'Any', x: 'Any', *, window: 'Any', min_obs: 'Any' = None, fit_intercept: 'bool' = True, "
        "measure: 'str' = 'P') -> 'RollingOLS'"),
    "dlab.volforecast.garch.simulate": (
        "(spec: 'GarchSpec', params: 'Mapping[str, float]', n: 'int', *, n_paths: 'int' = 1, burn: 'int' = 500, "
        "sigma2_0: 'float | None' = None, seed: 'Any' = 0, measure: 'str' = 'P') -> 'SimulatedGarch'"),
    "dlab.models.paths.simulate_paths": (
        "(S0: 'float', T: 'float', n_steps: 'int', n_paths: 'int', *, model: 'str' = 'gbm', mu: 'float', "
        "sigma: 'float', lam: 'float | None' = None, mu_j: 'float | None' = None, delta: 'float | None' = None, "
        "barrier: 'BarrierSpec | None' = None, antithetic: 'bool' = False, seed: 'Any' = 0, measure: 'str' = 'P', "
        "r: 'float | None' = None, q: 'float | None' = None, batch_size: 'int | None' = None) -> 'SimulatedPaths'"),
}
#: parameter-name pins for the frozen functions with ConventionSet / PricingPolicy defaults (reprs vary)
FROZEN_PARAMS = {
    "dlab.greeks.surfaces.option_surface": (
        ("S_grid", "K", "T", "r", "sigma", "q", "right"),
        ("y_axis", "y_grid", "quantity", "multiplier", "fields", "kind", "conventions", "tau_min_minutes",
         "sessions_per_year")),
    "dlab.greeks.surfaces.book_surface": (
        ("book", "snapshot"),
        ("spot_grid", "y_axis", "y_grid", "fields", "kind", "conventions", "policy", "tau_min_minutes",
         "allow_large_vol_shocks", "seed", "sessions_per_year")),
    "dlab.greeks.surfaces.structure_surface": (
        ("structure", "pricer"),
        ("as_of", "spot_grid", "y_axis", "y_grid", "fields", "kind", "conventions", "tau_min_minutes",
         "sessions_per_year")),
    "dlab.exposure.scenarios.revalue_scenarios": (
        ("book", "snapshot"),
        ("spot_shocks", "vol_shocks", "policy", "taylor_level", "horizon", "group_by", "shock_source",
         "allow_large_vol_shocks", "chunk_elements", "seed", "tau_source")),
}


def _resolve(dotted):
    mod, name = dotted.rsplit(".", 1)
    import importlib
    return getattr(importlib.import_module(mod), name)


@pytest.mark.parametrize("dotted", sorted(FROZEN))
def test_frozen_signatures_are_unchanged(dotted):
    assert str(inspect.signature(_resolve(dotted))) == FROZEN[dotted]


@pytest.mark.parametrize("dotted", sorted(FROZEN_PARAMS))
def test_frozen_parameter_lists_are_unchanged(dotted):
    sig = inspect.signature(_resolve(dotted))
    pos = tuple(n for n, p in sig.parameters.items() if p.kind is p.POSITIONAL_OR_KEYWORD)
    kwo = tuple(n for n, p in sig.parameters.items() if p.kind is p.KEYWORD_ONLY)
    assert (pos, kwo) == FROZEN_PARAMS[dotted], (pos, kwo)


def test_facade_routes_are_the_frozen_objects():
    from dlab import statarb
    from dlab.statarb import hedge_ratios
    assert statarb.ols_hedge_ratio is hedge_ratios.ols_hedge_ratio
    assert statarb.rolling_ols is hedge_ratios.rolling_ols and statarb.half_life is hedge_ratios.half_life
    assert dlab.econometrics.ols is dlab.econometrics.regression.ols
    assert dlab.econometrics.rolling_ols is dlab.econometrics.regression.rolling_ols
    assert dlab.price is dlab.api.price and dlab.implied_vol is dlab.vol.implied.implied_vol


# --------------------------------------------------------------------------------------------- #
# new signatures (contract §8.1, §10.1)
# --------------------------------------------------------------------------------------------- #
def _kinds(fn):
    sig = inspect.signature(fn)
    pos = tuple(n for n, p in sig.parameters.items() if p.kind is p.POSITIONAL_OR_KEYWORD)
    kwo = tuple(n for n, p in sig.parameters.items() if p.kind is p.KEYWORD_ONLY)
    return pos, kwo, sig


def test_regimes_signatures_are_t_less_in_the_frozen_relative_order():
    from dlab.greeks import regimes as RE
    pos, kwo, sig = _kinds(RE.regime_map)
    assert pos == ("S_grid", "K", "r", "sigma", "q", "right"), pos
    assert {"sessions_grid", "d", "basis"} <= set(kwo) and "T" not in sig.parameters
    assert sig.parameters["q"].default == 0.0 and sig.parameters["right"].default == "call"
    pos, kwo, sig = _kinds(RE.regime_timeline)
    assert pos == ("S", "K", "r", "sigma", "q", "right"), pos
    assert "sessions" in kwo and "T" not in sig.parameters


def test_var_pipeline_signatures():
    from dlab.exposure import p_scenarios as PS
    pos, kwo, sig = _kinds(PS.shocks_from_heston)
    assert pos == ("paths",) and kwo == ("underlying", "S0", "horizon_sessions", "horizon_years"), (pos, kwo)
    for k in kwo:
        assert sig.parameters[k].default is inspect.Parameter.empty, k          # all required (VR4)
    for fn in (PS.shocks_from_garch, PS.shocks_from_rfsv):
        pos, kwo, sig = _kinds(fn)
        for k in ("horizon_sessions", "horizon_years"):
            assert k in kwo and sig.parameters[k].default is inspect.Parameter.empty, (fn.__name__, k)
    pos, kwo, sig = _kinds(PS.var_report)
    assert pos == ("book", "snapshot", "sample"), pos
    assert "taylor_levels" in kwo and tuple(sig.parameters["taylor_levels"].default) == ("A", "B")
    assert sig.parameters["financing"].default is inspect.Parameter.empty      # VR7: financing required


# --------------------------------------------------------------------------------------------- #
# Appendix A goldens re-asserted from _p8_oracle
# --------------------------------------------------------------------------------------------- #
def test_bachelier_kernel_goldens():
    from dlab.models import bachelier as MB
    from dlab.vol.implied import implied_normal_vol
    st = _s(OB, "BA-G1")
    assert_close(MB.price_forward(st["F"], st["K"], st["T"], st["sigma_n"]).price, _v(OB, "BA-G1")["call"],
                 rtol=1e-14)
    st, v = _s(OB, "BA-G2"), _v(OB, "BA-G2")
    for right in ("call", "put"):
        F, K, T, sn = st[right]
        assert_close(MB.price_forward(F, K, T, sn, right).price, v[right], rtol=1e-13)
    st, v = _s(OB, "BA-G3"), _v(OB, "BA-G3")
    for right in ("call", "put"):
        assert_close(MB.price_forward(st["F"], st["K"], st["T"], st["sigma_n"], right).price, v[right], rtol=1e-13)
    pq = _v(OB, "BA-G7")["price_quad"]
    for d, ref in pq.items():
        if d > -37.0:
            assert_close(MB.price_forward(float(d), 0.0, 1.0, 1.0).price, ref, rtol=2.5e-12)
    st, v = _s(OB, "BA-G8"), _v(OB, "BA-G8")
    r = MB.price_forward(st["F"], st["K"], st["T"], st["sigma_n"], st["right"], greeks=True, higher_order=True)
    g = r.greeks
    assert_close(r.price, v["price"], rtol=1e-13)
    for k in ("delta", "gamma", "vega", "theta", "vanna", "volga"):
        assert_close(getattr(g, k), v[k], rtol=1e-12, atol=1e-15)
    assert_close(g.extras["dual_delta"], v["dual_delta"], rtol=1e-12)
    st, v = _s(OB, "BA-G10"), _v(OB, "BA-G10")
    for right in ("call", "put"):
        r = MB.price(st["S"], st["K"], st["T"], st["r"], st["sigma_n"], st["q"], right, greeks=True)
        assert_close(r.price, v[right]["price"], rtol=1e-12)
        for k in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
            assert_close(getattr(r.greeks, k), v[right][k], rtol=1e-11, atol=1e-14)
        assert_close(r.greeks.extras["rho_b"], v[right]["rho_b"], rtol=1e-11)
    st, v = _s(OB, "BA-G13"), _v(OB, "BA-G13")
    p, F, K, T = st["atm"]
    assert_close(implied_normal_vol(p, F, K, T), v["atm_sigma"], rtol=1e-12)
    dsc = st["discounted"]
    DF = math.exp(-dsc["r"] * dsc["T"])
    assert_close(implied_normal_vol(v["discounted_price"], dsc["F"], dsc["K"], dsc["T"], discount_factor=DF),
                 v["discounted_sigma"], rtol=1e-10)


def test_bachelier_lab_goldens():
    from dlab import bachelier as B
    v = _v(OB, "BL-G1")
    r = B.atm_quantities(1.0, 1.0)
    for k, ref in (("sigma_T", v["sigma_T"]), ("a", v["a"]), ("straddle", v["straddle"]),
                   ("p_exceed_a", v["p_exceed_a"]), ("p_abs_exceed_2a", v["p_abs_exceed_2a"]), ("z_75", v["z75"]),
                   ("median_spread", v["median_spread"])):
        assert_close(getattr(r, k), ref, rtol=1e-13)
    v = _v(OB, "BL-G5")
    for n in (2, 3):
        r = B.call_of_more(n, 1.0, 1.0)
        for k in ("u_star", "r_over_a", "p_success"):
            assert_close(getattr(r, k), v[n][k], rtol=1e-10)
    a = 1.0 / math.sqrt(2.0 * math.pi)
    v = _v(OB, "BL-G6")
    for key, c in (("a", a), ("2a", 2.0 * a)):
        assert_close(B.touch_prob(c, 1.0, 1.0), v[key]["p_touch"], rtol=1e-13)
        assert_close(B.fp_mode(c, 1.0), v[key]["mode_over_T"], rtol=1e-13)
        assert_close(B.fp_median(c, 1.0), v[key]["median"], rtol=1e-12)
    v = _v(OB, "BL-G7")
    for T, ref in v["over_sqrt_T"].items():
        assert_close(B.truncated_mean(1.0, 1.0, T) / math.sqrt(T), ref, rtol=1e-12)
    v = _v(OB, "BL-G8")
    for key, c in (("a", a), ("2a", 2.0 * a), ("1.7", 1.7)):
        assert_close(B.no_touch_mass(c, 1.0, 1.0), v[key], rtol=1e-12)
    v = _v(OB, "BL-G9")
    for coa, ref in v.items():
        r = B.take_profit(coa * a, 1.0, 1.0)
        assert_close(r.e_plus_over_a, ref["e_plus_over_a"], rtol=1e-10)
        assert_close(r.p_joint_no_touch_profit, ref["joint"], rtol=1e-9, atol=1e-15)
        assert_close(r.p_conditional, ref["conditional"], rtol=1e-9, atol=1e-15)


def _mv_inputs(setup):
    from dlab import meanvar as MV
    sd = np.asarray(setup["sd"], float)
    return MV.MeanVarInputs.from_moments(np.asarray(setup["mu"], float),
                                         np.asarray(setup["corr"], float) * np.outer(sd, sd))


def test_meanvar_goldens():
    from dlab import meanvar as MV
    st, v = _s(OM, "MV-G3"), _v(OM, "MV-G3")
    for method in ("linear", "compound"):
        E, V = MV.annualize(st["m"], st["s"] ** 2, st["k"], method=method)
        assert_close(E, v[f"{method}_E"], rtol=1e-12)
        assert_close(V, v[f"{method}_V"], rtol=1e-12)
    inp = _mv_inputs(_s(OM, "MV-G7"))
    v = _v(OM, "MV-G7")
    af = MV.unconstrained_frontier(inp)
    for k in ("A", "B", "C", "D"):
        assert_close(getattr(af, k), v[k], rtol=1e-11)
    g = MV.gmv(inp)
    assert_close(g.x, v["x_gmv_long_only"], atol=1e-7)
    assert_close(g.V, v["V_gmv_long_only"], rtol=1e-9)
    v = _v(OM, "MV-G8")
    ex = MV.exact_frontier(inp)
    assert_close(ex.corners_E, v["corners_E"], atol=1e-12)
    assert_close(ex.corners_V, v["corners_V"], atol=1e-12)
    st, v = _s(OM, "MV-G12"), _v(OM, "MV-G12")
    tie = MV.MeanVarInputs.from_moments(np.asarray(st["mu"]), np.asarray(st["sigma"]))
    fr = MV.efficient_frontier(tie, n_points=5)
    assert fr.endpoint.status == "endpoint"
    assert_close(fr.endpoint.x, v["x"], atol=1e-12)
    assert_close(fr.endpoint.V, v["V"], rtol=1e-12)
    st, v = _s(OM, "MV-G15"), _v(OM, "MV-G15")
    for (s1, s2, rho), w, wl in zip(st["cases_s1_s2_rho"], v["w_star"], v["w_long_only"]):
        r = MV.two_asset(s1, s2, rho)
        assert_close(r.w_long_only, wl, atol=1e-12)
        if abs(rho) < 1.0:
            assert_close(r.w_star_unconstrained, w, rtol=1e-12)
    for gid in ("MV-G16", "MV-G17"):
        v = _v(OM, gid)
        g3 = MV.three_asset(_mv_inputs(_s(OM, gid)))
        assert_close(np.asarray(g3.x_bar).ravel(), v["x_bar"], rtol=1e-11)
        assert bool(g3.inside) == v["inside"]


def test_heston93_goldens():
    from dlab.models import heston as H
    base = H.HESTON93_TABLE1
    st, v = _s(OH, "H93-G1"), _v(OH, "H93-G1")
    K = np.asarray(st["K"])
    for case, over in st["cases"].items():
        p = base.replace(**dict(over)) if over else base
        got = H.price_grid(st["S"], K, st["T"], st["r"], st["q"], "call", params=p).price
        assert_close(got, v[case], rtol=1e-9, atol=1e-10 * st["S"])
    st, v = _s(OH, "H93-G2"), _v(OH, "H93-G2")
    for case, over in st["cases"].items():
        p = base.replace(**dict(over)) if over else base
        cu = H.log_return_cumulants(st["T"], params=p, n=st["n"], radius=st["radius"], n_fft=st["n_fft"])
        assert_close(np.asarray(cu.kappa), v[case]["kappa"], rtol=1e-9, atol=1e-13)
    st, v = _s(OH, "H93-G4"), _v(OH, "H93-G4")
    for case, over in st["cases"].items():
        p = base.replace(**dict(over)) if over else base
        de = H.log_return_density(np.asarray(st["x"]), st["T"], params=p)
        assert_close(de.pdf, v[case], atol=1e-9)


def test_statarb_goldens():
    from dlab.statarb import cointegration as CO
    from dlab.statarb import factors as FA
    from dlab.statarb import hedge_ratios as HR
    v = _v(OS, "SA-G1")
    planted = OS.planted_factor_returns(500, 100, 3, 0.6, 77)
    pca = FA.corr_pca(planted[0] if isinstance(planted, tuple) else planted)
    assert_close(float(np.sum(pca.eigenvalues)), v["trace"], rtol=1e-12)
    assert_close(np.asarray(pca.eigenvalues)[:3], v["lambda_top3"], rtol=1e-10)
    v = _v(OS, "SA-G3")
    for (N, T), (lo, hi) in ((k, x) for k, x in v.items() if isinstance(k, tuple)):
        e = FA.marchenko_pastur_edges(N / T)
        assert_close(e[0], lo, rtol=1e-13)
        assert_close(e[1], hi, rtol=1e-13)
    st, v = _s(OS, "SA-G8"), _v(OS, "SA-G8")
    fit = CO.ou_from_ar1(np.asarray(st["X"]), dt=1 / A)
    for k, ref in (("a", v["a"]), ("b", v["b"]), ("kappa", v["kappa"]), ("m", v["m"]),
                   ("half_life_bars", v["half_life_bars"]), ("sigma_eq", v["ddof2"]["sigma_eq"]),
                   ("s_last", v["ddof2"]["s_last"])):
        assert_close(getattr(fit, k), ref, rtol=1e-10)
    st, v = _s(OS, "SA-G9"), _v(OS, "SA-G9")
    bad = CO.ou_from_ar1(np.asarray(st["X"]))
    assert bad.code == v["code"]
    assert_close(bad.b, v["b"], rtol=1e-10)
    v = _v(OS, "SA-G12")
    assert_close(HR.half_life(np.asarray(_s(OS, "SA-G12")["X2"])), v["half_life_X2"], rtol=1e-10)
    st, v = _s(OS, "SA-G14"), _v(OS, "SA-G14")
    pos = CO.band_signals(np.asarray(st["s"])).position
    np.testing.assert_array_equal(np.asarray(pos, dtype=np.int64), np.asarray(v["positions"], dtype=np.int64))


def test_ident_goldens():
    from dlab.attribution import identification as ID
    st, v = _s(OI, "ID-G7"), _v(OI, "ID-G7")
    for (m, alpha), z in v["z_B"].items():
        assert_close(ID.z_bonferroni(m, alpha), z, rtol=1e-13)
    for delta, pw in v["power_m15_a05"].items():
        assert_close(ID.bonferroni_power(delta, 15, 0.05), pw, rtol=1e-12)
    p = np.asarray(st["p_values"])
    for method in ("bonferroni", "holm", "bh"):
        out = ID.adjust_pvalues(p, method=method, alpha=st["alpha"])
        assert_close(np.asarray(out["adjusted"]), v[method]["adjusted"], rtol=1e-12, atol=1e-15)
        assert int(np.sum(out["reject"])) == v[method]["n_reject"], method


def test_greeks_regimes_goldens():
    from dlab.greeks import regimes as RE
    st, v = _s(OG, "GR-G1"), _v(OG, "GR-G1")
    assert_close(RE.sigma_sigma_from_d(np.asarray(st["d"])), v["sigma_sigma"], rtol=1e-13)
    tau = RE.flip_tau(st["sigma"], sigma_sigma=np.asarray(v["sigma_sigma"]), dt=1 / A)
    assert_close(tau, v["tau_star_years_mean"], rtol=1e-12)


def test_dgraph_goldens():
    from dlab.distributions import relationships as REL
    v = _v(OD, "DG-G1")
    g = REL.relationship_graph()
    assert len(g.nodes) == v["n_nodes"] and len(g.edges) == v["n_edges"]
    assert dict(g.type_counts) == dict(v["type_counts"])
    st, v = _s(OD, "DG-G4"), _v(OD, "DG-G4")
    for edge, ks in st["ladder"].items():
        for k, ref in zip(ks, v[edge]):
            assert_close(_limit_distance_for(REL, int(edge), k), ref, rtol=1e-8)
    assert_close(REL.edge39_printed_distance(2.0), _v(OD, "DG-G5")["printed_distance_lam2"], rtol=1e-8)
    st, v = _s(OD, "DG-G8"), _v(OD, "DG-G8")
    for p in st["p"]:
        for n, ref in zip(st["n"], v[f"p{p}"]):
            assert_close(REL.binomial_normal_distance(n, p), ref, rtol=1e-10)


def _limit_distance_for(REL, edge, k):
    """``limit_distance(edge, k)`` takes the ladder index k (10, 100, 1000) and maps it to the edge parameter
    (edge 7: urn size 10 k); the oracle ladder lists the parameter itself."""
    if edge == 7:
        return REL.limit_distance(edge, k // 10)
    return REL.limit_distance(edge, k)


def test_risk_goldens():
    from dlab.exposure.p_scenarios import var_es
    st, v = _s(OR, "VR-G1"), _v(OR, "VR-G1")
    _, lo, hi = st["pnl"]
    pnl = np.arange(lo, hi)
    out = var_es(pnl, alpha=tuple(st["alphas"]))
    for a in st["alphas"]:
        ref = v[f"a{a}"]
        assert_close(out["var"][a], ref["var"], rtol=1e-14)
        assert_close(out["es"][a], ref["es"], rtol=1e-13)


# --------------------------------------------------------------------------------------------- #
# point-in-time (contract §0.5 point-in-time rules; SA6; ID R5; VR3 / VR3b)
# --------------------------------------------------------------------------------------------- #
def test_statarb_rolling_outputs_ignore_a_future_perturbation():
    from dlab.statarb import cointegration as CO
    rng = np.random.default_rng(11)
    R = rng.normal(0.0, 0.01, (200, 4))
    F = rng.normal(0.0, 0.01, (200, 2))
    base = CO.rolling_s_score(R, F, window=60)
    t0 = 150
    R2, F2 = R.copy(), F.copy()
    R2[t0:] += rng.normal(0.0, 0.05, R2[t0:].shape)
    F2[t0:] *= 3.0
    pert = CO.rolling_s_score(R2, F2, window=60)
    np.testing.assert_array_equal(np.asarray(base.s)[:t0], np.asarray(pert.s)[:t0])
    assert base.point_in_time is True
    assert np.isnan(np.asarray(base.s)[:59]).all()
    w = CO.rolling_eigenportfolio_returns(R, window=60, k=2)
    w2 = CO.rolling_eigenportfolio_returns(R2, window=60, k=2)
    np.testing.assert_array_equal(np.asarray(w[0])[:t0], np.asarray(w2[0])[:t0])


def test_identification_r5_deciles_use_trailing_estimates():
    import inspect as _inspect

    from dlab.attribution import identification as ID
    src = _inspect.getsource(ID)
    assert "fixed-shape trailing slice" in src and "sl = slice(int(kk) - W, int(kk))" in src
    rep_src = _inspect.getsource(ID.identify)
    assert "R5" in rep_src


def test_var_conditioning_vr3_vr3b():
    from dlab.exposure.p_scenarios import shocks_from_garch, shocks_from_heston, shocks_from_rfsv
    from dlab.models import heston
    from dlab.roughvol import rfsv
    from dlab.tests.risk.test_garch_conditioning import _oracle_returns
    from dlab.tests.risk.test_shock_adapters import ONE_DAY, UND, garch_sim, garch_spec
    from dlab.volforecast import garch
    s = shocks_from_garch(garch_sim(1, 50), underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    assert s.point_in_time is False and s.reason == "origin_state_unverified"
    burn = shocks_from_garch(garch_sim(1, 50, burn=5), underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    assert burn.point_in_time is False
    fit = garch.fit(_oracle_returns(), garch_spec())
    sim = garch.simulate(fit.spec, dict(fit.params), 1, n_paths=100, burn=0, sigma2_0=fit.sigma2_next, seed=3)
    ok = shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY, fit=fit)
    assert ok.point_in_time is True and ok.reason is None
    other = dict(fit.params)
    other["omega"] = other["omega"] * 1.5
    sim_bad = garch.simulate(fit.spec, other, 1, n_paths=100, burn=0, sigma2_0=fit.sigma2_next, seed=3)
    with pytest.raises(ValueError, match="sim"):
        shocks_from_garch(sim_bad, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY, fit=fit)
    hi = garch.GarchSpec(p=2, o=0, q=1, dist="normal", mean="constant")
    sim2 = garch.simulate(hi, {"mu": 3e-4, "omega": 2e-6, "alpha[1]": 0.05, "alpha[2]": 0.03, "beta[1]": 0.9}, 1,
                          n_paths=10, burn=0, sigma2_0=1.5e-4, seed=1)
    with pytest.raises(ValueError, match="sim"):
        shocks_from_garch(sim2, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    r = rfsv.simulate_rfsv(3, H=0.1, nu=0.3, alpha=0.02, m=-4.4, X0=-4.4, n_paths=4, S0=100.0, mu=0.0, seed=1)
    rs = shocks_from_rfsv(r, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    assert rs.point_in_time is False and rs.reason == "non_markov_no_history"
    hp = heston.HestonParams(kappa=3.0, theta=0.03, xi=0.3, rho=-0.5, v0=0.04, measure="P", lam=0.0)
    hpaths = heston.simulate_paths(hp, 100.0, 3 * ONE_DAY, 3, 4, mu=0.0, seed=1)
    hs = shocks_from_heston(hpaths, underlying=UND, S0=100.0, horizon_sessions=3, horizon_years=3 * ONE_DAY)
    assert hs.point_in_time is False and hs.reason == "origin_state_unverified"


# --------------------------------------------------------------------------------------------- #
# refusals: VR5 Heston rows, Q labels, BA9 market.sigma
# --------------------------------------------------------------------------------------------- #
def test_vr5_heston_rows_are_refused_naming_book():
    from dlab.exposure.p_scenarios import var_report
    from dlab.exposure.pricing import PricerSpec, PricingPolicy
    from dlab.tests.risk.test_shock_adapters import call_book, garch_sample, snapshot
    s = garch_sample(1, 20)
    hes = PricerSpec("heston", params={"kappa": 2.0, "theta": 0.04, "xi": 0.5, "rho": -0.7, "v0": 0.04})
    with pytest.raises(ValueError, match="book"):
        var_report(call_book(), snapshot(), s, financing="none", policy=PricingPolicy(european=hes))


def test_q_labels_are_refused():
    from dlab import meanvar as MV
    from dlab.exposure.p_scenarios import shocks_from_garch, shocks_from_heston
    from dlab.models import heston
    from dlab.tests.risk.test_shock_adapters import ONE_DAY, UND, GARCH_PARAMS, garch_spec
    from dlab.volforecast import garch
    for lab in ("Q", "Q-model:heston", "Q-model-free"):
        with pytest.raises(ValueError, match="measure"):
            MV.MeanVarInputs.from_moments(np.array([0.05, 0.07]), np.eye(2) * 0.04, measure=lab)
    # garch.simulate itself refuses Q (Phase 6); a duck-typed Q-labelled sample must be refused by the adapter
    sim = garch.simulate(garch_spec(), dict(GARCH_PARAMS), 1, n_paths=10, burn=0, sigma2_0=1.5e-4, seed=1)
    simq = SimpleNamespace(**{f: getattr(sim, f) for f in ("returns", "sigma2", "spec", "params", "units",
                                                            "diagnostics")}, measure="Q")
    with pytest.raises(ValueError, match="sim"):
        shocks_from_garch(simq, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    q = heston.HestonParams(kappa=3.0, theta=0.03, xi=0.3, rho=-0.5, v0=0.04)
    pq = heston.simulate_paths(q, 100.0, 0.1, 5, 4, mu=0.03, measure="Q-model:heston", r=0.03, q=0.0, seed=1)
    with pytest.raises(ValueError, match="paths"):
        shocks_from_heston(pq, underlying=UND, S0=100.0, horizon_sessions=1, horizon_years=0.1)


def test_ba9_market_sigma_is_refused():
    from dlab.core import Market, Option
    opt = Option("call", 100.0, 0.5)
    with pytest.raises(ValueError, match=r"market\.sigma"):
        dlab.price(opt, Market(spot=100.0, rate=0.03, sigma=0.2), model="bachelier", sigma_n=12.0)
    ok = dlab.price(opt, Market(spot=100.0, rate=0.03), model="bachelier", sigma_n=12.0)
    assert (ok.measure, ok.model_id) == ("Q-model:bachelier", "bachelier")
    with pytest.raises(ValueError, match="sigma_n"):
        dlab.price(opt, Market(spot=100.0, rate=0.03), model="bachelier")


# --------------------------------------------------------------------------------------------- #
# MK-25: the endpoint E = max mu is never solved with the target equality
# --------------------------------------------------------------------------------------------- #
_TARGET_SOLVERS = ("solve_target", "_iterative_point", "_run_slsqp")


def _calls(node):
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            f = sub.func
            out.append(f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else "")
    return out


def test_mk25_frontier_never_calls_the_target_equality_solver_at_max_mu():
    tree = ast.parse((PKG_ROOT / "meanvar" / "frontier.py").read_text(encoding="utf-8"))
    ef = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "efficient_frontier")
    # (1) the endpoint comes from the analytic route: _endpoint(..., "max", ...)
    ends = [c for c in ast.walk(ef) if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "_endpoint"
            and any(isinstance(a, ast.Constant) and a.value == "max" for a in c.args)]
    assert ends, "efficient_frontier must take the E = max mu point from _endpoint(..., 'max')"
    # (2) in the grid loop, the first branch tests |E - mu_max| and its body calls no target solver
    loops = [n for n in ast.walk(ef) if isinstance(n, ast.For)]
    assert loops
    found = False
    for loop in loops:
        for stmt in loop.body:
            if isinstance(stmt, ast.If) and "mu_max" in ast.unparse(stmt.test):
                found = True
                assert not set(_calls(ast.Module(body=stmt.body, type_ignores=[]))) & set(_TARGET_SOLVERS), \
                    ast.unparse(stmt)
    assert found, "no |E - mu_max| guard in the frontier grid loop"
    # (3) no target-solver call anywhere in frontier.py passes a mu_max expression
    for c in ast.walk(tree):
        if isinstance(c, ast.Call) and _calls(c)[:1] and _calls(c)[0] in _TARGET_SOLVERS:
            assert "mu_max" not in ast.unparse(c), ast.unparse(c)


def test_mk25_behavioural_spy(monkeypatch):
    from dlab import meanvar as MV
    from dlab.meanvar import frontier as FR
    seen = []
    real = FR._iterative_point

    def spy(prob, inp, E, *a, **k):
        if E is not None:                     # E None: the GMV route (no target equality)
            seen.append(float(E))
        return real(prob, inp, E, *a, **k)

    monkeypatch.setattr(FR, "_iterative_point", spy)
    inp = _mv_inputs(_s(OM, "MV-G7"))
    mu_max = float(np.max(inp.mu))
    fr = MV.efficient_frontier(inp, n_points=8)
    assert seen and max(seen) < mu_max - 1e-12, seen
    assert fr.endpoint.status == "endpoint"
    assert_close(fr.endpoint.x, _v(OM, "MV-G8")["corners_x"][-1], atol=1e-12)
