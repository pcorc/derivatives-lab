"""Phase 5 exit criteria, end to end (lead integration acceptance test, gate G10).

IMPLEMENTATION_PLAN.md Phase 5 exit ("Model-free variance, Merton-73, BS-73 corporate"). This file
asserts the exit criteria, the cross-cutting owner decisions (R1, R3) and lead defaults (D-inf,
D-measure, V/M/C rules) of the Phase 5 interface contract from the contract text alone:

A. R1 / D-inf / D-measure for every new vectorized closed form and kernel: all-0-d inputs give
   Python floats; a (1,) input stays (1,); +/-inf raises ValueError naming the argument; NaN
   propagates cell by cell in the closed forms and is refused by the contract-term kernels.
B. R3 for every new stochastic entry point: default ``seed=DEFAULT_SEED``, default runs repeat,
   ``seed=None`` records drawn entropy that replays exactly, invalid seeds raise.
C. Append-only signatures: every new public head equals the contract's (appended keyword-only
   arguments with defaults allowed and listed); the heads Phase 5 touched (MFIV legacy function,
   binomial / FDM / black_scholes / bsm prices, the legacy bounds report) keep their pre-P5 heads.
D. The exit criteria: MFIV recovers sigma^2 in a BS world with separate truncation and
   discretization diagnostics (V5, V6); fair strike x1e4 adapter and basis reconciliation (V8, V10);
   realized variance A/N_exp (V9); MTM identities (V11-V13); hedging-sim mean P&L and accumulator
   vs the exact E[acc] in a Bonferroni band (V14); perpetual put/call/barrier closed forms vs the
   oracle (M2, M5-M7); ``price_generalized`` equals the flat BSM price (M3); the B1-B21 battery
   passes clean chains and flags planted violations (M10); router decisions (M4, ME-26);
   structural E + D = V and spread monotonicity (C2, C3); the warrant fixed point (C5); labels.
E. The deferred wiring tests: the path-engine knock-out MC vs ``barriers.down_and_out_call``
   (contract §2 "Wiring (after G5)"), and the American lattice vs the perpetual closed forms at
   long maturity (ME-02, M11; B6's optional wiring vs ``perpetuals``).
F. Appendix A goldens re-asserted from ``tests/_p5_oracle.py`` (constants recomputed at runtime
   from the oracle where cheap), never from the builders' tests.

Independence: every golden is printed in the contract or computed here from the independent
oracles ``tests/_p5_oracle.py`` / ``tests/_p4_oracle.py``, in-test scipy or exact arithmetic.
Wrapper-vs-wrapped comparisons are named ``test_wiring_*``. Monte Carlo cells use independent
seeds and a Bonferroni z over the comparisons of each test (``assert_mc_within``). The library is
reached through the package exports (``dlab.varswaps``, ``dlab.structural``, ``dlab.diagnostics``,
``dlab.models.*``, ``dlab.measures``, ``dlab.viz``), so the file also checks the G10 wiring. It needs
neither matplotlib nor pandas (plot-data builders are pure numpy).

Replication tags (contract §0.5 / Appendix A): Eq. 38/40, 46, 52, 55, 57, 62, structural E/D,
warrant doubling / equity, BS-73 Figure 1 R-exact; hedging illustration R-approx (chosen
parameters, BS-24); MFIV, varswaps, router, lattice, battery [M]; q-put, warrant [X], spread,
boundary diagnostics [X]; MC targets MC (bands only).

Sources: Phase 5 interface contract §0.1 (R1, R3), §0.2 (D-inf, D-measure), §0.3 (V1-V15, M1-M12,
C1-C8), §0.5, §2-§10, §11, Appendix A; IMPLEMENTATION_PLAN.md §4 Phase 5 exit, §5; ERRATA VS-01,
VS-02, VS-03, VS-04, VS-05, VS-09, VS-11, VS-12, VS-14, VS-15, VS-17, VS-18, HP-09, HP-20, ME-02,
ME-03, ME-04, ME-05, ME-06, ME-07, ME-08, ME-09, ME-10, ME-13, ME-17, ME-19, ME-21, ME-22, ME-25,
ME-26, MS-04, MS-17, MS-28, BS-01, BS-06, BS-12, BS-13, BS-15, BS-18, BS-20, BS-24, BS-25.
"""
from __future__ import annotations

import inspect
import math
import re
import warnings

import numpy as np
import pytest
from scipy import stats

from dlab import diagnostics as D
from dlab import measures as M
from dlab import structural as ST
from dlab import varswaps as VS
from dlab._util.rng import DEFAULT_SEED
from dlab.core.curves import DiscountCurve, DividendSchedule, VarianceSpec
from dlab.core.result import GreekVector
from dlab.greeks import bsm
from dlab.models import barriers, binomial, black_scholes, exercise, finite_difference, paths, \
    perpetuals
from dlab.models.black_scholes import price_generalized
from dlab.tests import _p4_oracle as O4
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds, loglog_slope

GOLD = O.GOLDENS
EPS = float(np.finfo(float).eps)

# market "G11" (contract §3.4)
S11, T11, R11, Q11, SIG11 = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F11 = S11 * math.exp((R11 - Q11) * T11)
DF11 = math.exp(-R11 * T11)


def _bs_chain_prices(K, S=S11, T=T11, r=R11, q=Q11, sigma=SIG11):
    return O.bs(S, K, T, r, sigma, q, "call"), O.bs(S, K, T, r, sigma, q, "put")


def _ostrip(K, C, P, F, T, *, DF) -> float:
    """The oracle CBOE strip variance (``_p5_oracle.strip`` returns (variance, K0, c, atm))."""
    return O.strip(K, C, P, F, T, DF=DF)[0]


def _named(arg: str) -> str:
    """Regex matching ``arg`` as a standalone token of a ValueError message."""
    return rf"(?<![A-Za-z0-9_]){re.escape(arg)}(?![A-Za-z0-9_])"


# ============================================================================ A. R1 / D-inf
#: id -> (call(**kw) -> value, base kwargs, vectorizable args, NaN policy "propagate" | "refuse")
CLOSED_FORMS = {
    "price_generalized": (
        lambda S, K, discount_factor, total_variance, carry_factor, tau:
        price_generalized(S, K, discount_factor, total_variance, "call", carry_factor, tau=tau).price,
        dict(S=100.0, K=105.0, discount_factor=0.95, total_variance=0.04, carry_factor=0.99, tau=1.0),
        ("S", "K", "discount_factor", "total_variance", "carry_factor"), "propagate"),
    "perpetual_american_put": (
        lambda S, K, r, sigma: perpetuals.perpetual_american_put(S, K, r, sigma).price,
        dict(S=100.0, K=100.0, r=0.05, sigma=0.3), ("S", "K", "r", "sigma"), "propagate"),
    "perpetual_american_put_q": (
        lambda S, K, r, sigma, q: perpetuals.perpetual_american_put_q(S, K, r, sigma, q).price,
        dict(S=100.0, K=100.0, r=0.05, sigma=0.3, q=0.02), ("S", "K", "r", "sigma", "q"),
        "propagate"),
    "perpetual_exponent": (
        lambda r, q, sigma: perpetuals.perpetual_exponent(r, q, sigma),
        dict(r=0.05, q=0.02, sigma=0.3), ("r", "q", "sigma"), "propagate"),
    "perpetual_call_constant_dividend": (
        lambda S, K, r, sigma, d: perpetuals.perpetual_call_constant_dividend(S, K, r, sigma, d).price,
        dict(S=100.0, K=100.0, r=0.05, sigma=0.3, d=3.0), ("S", "K", "r", "sigma", "d"),
        "propagate"),
    "callable_warrant_perpetual": (
        lambda S, K, call_price: perpetuals.callable_warrant_perpetual(S, K, call_price).price,
        dict(S=100.0, K=50.0, call_price=50.0), ("S", "K", "call_price"), "propagate"),
    "down_and_out_call": (
        lambda S, K, T, r, sigma, b, eta: barriers.down_and_out_call(S, K, T, r, sigma, b=b,
                                                                     eta=eta).price,
        dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.3, b=0.9, eta=0.1),
        ("S", "K", "T", "r", "sigma", "b", "eta"), "propagate"),
    "perpetual_down_and_out_call": (
        lambda S, K, r, sigma, b: barriers.perpetual_down_and_out_call(S, K, r, sigma, b=b).price,
        dict(S=100.0, K=100.0, r=0.05, sigma=0.3, b=0.7), ("S", "K", "r", "sigma", "b"),
        "propagate"),
    "structural_value": (
        lambda V, F, T, r, sigma: ST.structural_value(V, F, T, r, sigma).debt,
        dict(V=100.0, F=80.0, T=5.0, r=0.05, sigma=0.25), ("V", "F", "T", "r", "sigma"),
        "propagate"),
    "warrant_price": (
        lambda S, K, T, r, sigma: ST.warrant_price(S, K, T, r, sigma, n_shares=1.0,
                                                   n_warrants=3.0).price,
        dict(S=10.0, K=10.0, T=1.0, r=0.05, sigma=0.3), ("S", "K", "T", "r", "sigma"), "propagate"),
    "warrant_price_doubling": (
        lambda S, K, T, r, sigma: ST.warrant_price_doubling(S, K, T, r, sigma).price,
        dict(S=10.0, K=10.0, T=1.0, r=0.05, sigma=0.3), ("S", "K", "T", "r", "sigma"), "propagate"),
    "warrant_price_from_equity": (
        lambda A, K, T, r, sigma: ST.warrant_price_from_equity(A, K, T, r, sigma, n_shares=1.0,
                                                               n_warrants=1.0).price,
        dict(A=22.0, K=10.0, T=1.0, r=0.05, sigma=0.3), ("A", "K", "T", "r", "sigma"), "propagate"),
    "to_var_points": (lambda var_decimal: VS.to_var_points(var_decimal), dict(var_decimal=0.04),
                      ("var_decimal",), None),
    "from_var_points": (lambda var_pts: VS.from_var_points(var_pts), dict(var_pts=400.0),
                        ("var_pts",), None),
    "to_vol_points": (lambda vol_decimal: VS.to_vol_points(vol_decimal), dict(vol_decimal=0.2),
                      ("vol_decimal",), None),
    "from_vol_points": (lambda vol_pts: VS.from_vol_points(vol_pts), dict(vol_pts=20.0),
                        ("vol_pts",), None),
    "vega_to_variance_notional": (
        lambda notional_vega, strike_vol_pts: VS.vega_to_variance_notional(notional_vega,
                                                                           strike_vol_pts),
        dict(notional_vega=1e5, strike_vol_pts=20.0), ("notional_vega", "strike_vol_pts"),
        "refuse"),
    "variance_to_vega_notional": (
        lambda notional_variance, strike_vol_pts: VS.variance_to_vega_notional(notional_variance,
                                                                               strike_vol_pts),
        dict(notional_variance=2500.0, strike_vol_pts=20.0),
        ("notional_variance", "strike_vol_pts"), "refuse"),
    "payoff": (
        lambda realized_vol_pts, strike_vol_pts, notional_variance: VS.payoff(
            realized_vol_pts, strike_vol_pts=strike_vol_pts, notional_variance=notional_variance),
        dict(realized_vol_pts=25.0, strike_vol_pts=20.0, notional_variance=2500.0),
        ("realized_vol_pts", "strike_vol_pts", "notional_variance"), "refuse"),
    "tangent_payoff": (
        lambda realized_vol_pts, strike_vol_pts, notional_variance: VS.tangent_payoff(
            realized_vol_pts, strike_vol_pts=strike_vol_pts, notional_variance=notional_variance),
        dict(realized_vol_pts=25.0, strike_vol_pts=20.0, notional_variance=2500.0),
        ("realized_vol_pts", "strike_vol_pts", "notional_variance"), "refuse"),
    "linearization_gap": (
        lambda realized_vol_pts, strike_vol_pts, notional_variance: VS.linearization_gap(
            realized_vol_pts, strike_vol_pts=strike_vol_pts, notional_variance=notional_variance),
        dict(realized_vol_pts=25.0, strike_vol_pts=20.0, notional_variance=2500.0),
        ("realized_vol_pts", "strike_vol_pts", "notional_variance"), "refuse"),
}
#: scalar-only entry points (MC and the escrowed lattice): +/-inf raises naming the argument
SCALAR_ONLY = {
    "escrowed_binomial_price": (
        lambda S, K, T, r, sigma: exercise.escrowed_binomial_price(
            S, K, T, r, sigma, dividends=DividendSchedule([0.5], [1.0]), steps=51).price,
        dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.3)),
    "knock_out_call_mc": (
        lambda S, K, T, r, sigma, q, H, growth: paths.knock_out_call_mc(
            S, K, T, r, sigma, q, H=H, growth=growth, n_steps=4, n_paths=64).price,
        dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.25, q=0.02, H=90.0, growth=0.0)),
    "simulate_paths": (
        lambda S0, T, mu, sigma: paths.simulate_paths(S0, T, 4, 8, mu=mu, sigma=sigma).paths,
        dict(S0=100.0, T=1.0, mu=0.05, sigma=0.2)),
    "expected_accumulator": (
        lambda S0, K, T, r, q, sigma_implied, mu, sigma_real: VS.expected_accumulator(
            S0, K, T, r, q, sigma_implied, mu=mu, sigma_real=sigma_real, n_steps=12).value,
        dict(S0=100.0, K=100.0, T=0.25, r=0.0, q=0.0, sigma_implied=0.2, mu=0.0, sigma_real=0.25)),
    "jump_bias": (
        lambda sigma, lam, mu_j, delta, T: VS.jump_bias(sigma, lam, mu_j, delta, T).bias,
        dict(sigma=0.2, lam=0.5, mu_j=-0.05, delta=0.15, T=0.5)),
}

_R1_CASES = [(k, a) for k, v in CLOSED_FORMS.items() for a in v[2]]
_INF_CASES = ([(k, a) for k, v in CLOSED_FORMS.items() for a in v[1]]
              + [(k, a) for k, v in SCALAR_ONLY.items() for a in v[1]])
_NAN_CASES = [(k, a) for k, v in CLOSED_FORMS.items() if v[3] for a in v[2]]


@pytest.mark.parametrize("fid", sorted(CLOSED_FORMS) + sorted(SCALAR_ONLY))
def test_r1_all_scalar_inputs_give_python_floats(fid):
    fn, base = (CLOSED_FORMS[fid][:2] if fid in CLOSED_FORMS else SCALAR_ONLY[fid])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = fn(**base)
    if fid == "simulate_paths":
        assert isinstance(out, np.ndarray) and out.shape == (8, 5)
    else:
        assert type(out) is float and np.isfinite(out), (fid, type(out))
    # numpy scalars and 0-d arrays are scalars too (R1)
    if fid in CLOSED_FORMS:
        first = next(iter(base))
        for v in (np.float64(base[first]), np.array(base[first])):
            assert type(fn(**{**base, first: v})) is float, fid


@pytest.mark.parametrize("fid,arg", _R1_CASES, ids=[f"{f}-{a}" for f, a in _R1_CASES])
def test_r1_one_element_input_stays_shape_one_and_vectors_broadcast(fid, arg):
    fn, base, _, _ = CLOSED_FORMS[fid]
    one = fn(**{**base, arg: np.array([base[arg]])})
    assert isinstance(one, np.ndarray) and one.shape == (1,), (fid, arg, getattr(one, "shape", None))
    assert_close(one[0], fn(**base), rtol=1e-15, atol=0.0, label=f"{fid} (1,) {arg}")
    two = fn(**{**base, arg: np.array([base[arg], base[arg]])})
    assert two.shape == (2,) and two.dtype == np.float64


@pytest.mark.parametrize("value", [np.inf, -np.inf])
@pytest.mark.parametrize("fid,arg", _INF_CASES, ids=[f"{f}-{a}" for f, a in _INF_CASES])
def test_d_inf_raises_naming_the_argument(fid, arg, value):
    fn, base = (CLOSED_FORMS[fid][:2] if fid in CLOSED_FORMS else SCALAR_ONLY[fid])
    with pytest.raises(ValueError, match=_named(arg)):
        fn(**{**base, arg: value})


@pytest.mark.parametrize("fid,arg", _NAN_CASES, ids=[f"{f}-{a}" for f, a in _NAN_CASES])
def test_nan_propagates_cell_by_cell_in_closed_forms_and_is_refused_by_contract_terms(fid, arg):
    fn, base, _, policy = CLOSED_FORMS[fid]
    vec = np.array([base[arg], np.nan])
    if policy == "refuse":
        with pytest.raises(ValueError, match=_named(arg)):
            fn(**{**base, arg: vec})
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = fn(**{**base, arg: vec})
    assert out.shape == (2,) and np.isfinite(out[0]) and np.isnan(out[1]), (fid, arg, out)
    assert_close(out[0], fn(**base), rtol=1e-15, atol=0.0)


def test_d_measure_every_new_pricer_and_result_is_labelled():
    """D-measure: labels per contract §0.5 (the full smoke run is tests/infra/test_p5_labels.py)."""
    assert price_generalized(100.0, 100.0, 0.95, 0.04).measure == "Q"
    assert perpetuals.perpetual_american_put(100.0, 100.0, 0.05, 0.3).model_id == (
        "merton73:perpetual_put")
    assert paths.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, H=90.0, n_steps=2,
                                   n_paths=16).measure == "Q"
    assert ST.structural_value(100.0, 80.0, 5.0, 0.05, 0.25).measure == "Q"
    K = np.arange(50.0, 200.0, 5.0)
    C, P = _bs_chain_prices(K)
    assert M.model_free_implied_variance(K, C, S11, T11, R11, Q11, P)["measure"] == "Q-model-free"
    assert VS.realized_variance(np.array([100.0, 101.0, 99.0])).measure == "P"
    assert VS.jump_bias(0.2, 0.5, -0.05, 0.15, 0.5).measure == "Q-model:merton"


# ============================================================================ B. R3
def _diag(x):
    return x.diagnostics


#: id -> (run(seed) -> result, value(result) -> array or float)
STOCHASTIC = {
    "simulate_paths": (lambda seed: paths.simulate_paths(100.0, 1.0, 4, 16, mu=0.05, sigma=0.2,
                                                         seed=seed), lambda r: r.paths),
    "path_expectation": (lambda seed: paths.path_expectation(
        lambda b: b.paths[:, -1], 100.0, 1.0, 4, 16, mu=0.05, sigma=0.2, seed=seed),
        lambda r: np.array([r.mean, r.stderr])),
    "knock_out_call_mc": (lambda seed: paths.knock_out_call_mc(
        100.0, 100.0, 1.0, 0.05, 0.25, H=90.0, n_steps=4, n_paths=64, seed=seed),
        lambda r: np.array([r.price, r.stderr])),
    "option_hedge_sim": (lambda seed: VS.option_hedge_sim(
        100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mu=0.0, sigma_real=0.25, n_steps=4, n_paths=16,
        seed=seed), lambda r: r.ledger.pnl),
    "hedge_error_study": (lambda seed: VS.hedge_error_study(
        100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mus=(0.0,), sigma_real=0.2, n_rebalances=(2, 4),
        n_paths=16, seed=seed), lambda r: r.mean),
    "jump_bias": (lambda seed: VS.jump_bias(0.2, 0.5, -0.05, 0.15, 0.5, S=100.0, n_steps=4,
                                            n_paths=16, seed=seed),
                  lambda r: np.array([r.simulated_rv, r.simulated_rv_stderr])),
}
STOCHASTIC_FNS = {"simulate_paths": paths.simulate_paths, "path_expectation": paths.path_expectation,
                  "knock_out_call_mc": paths.knock_out_call_mc,
                  "option_hedge_sim": VS.option_hedge_sim,
                  "hedge_error_study": VS.hedge_error_study, "jump_bias": VS.jump_bias}


@pytest.mark.parametrize("fid", sorted(STOCHASTIC))
def test_r3_default_seed_repeats_and_none_replays(fid):
    run, value = STOCHASTIC[fid]
    sig = inspect.signature(STOCHASTIC_FNS[fid])
    assert sig.parameters["seed"].default == DEFAULT_SEED == 0
    assert sig.parameters["seed"].kind is inspect.Parameter.KEYWORD_ONLY
    a, b = run(DEFAULT_SEED), run(DEFAULT_SEED)
    assert_close(value(a), value(b), rtol=1e-15, atol=0.0, label=f"{fid} default repeats")
    drawn = run(None)
    d = _diag(drawn)
    assert d["seed_drawn"] is True and isinstance(d["seed"], int) and d["seed"] >= 0
    again = run(d["seed"])
    assert_close(value(again), value(drawn), rtol=1e-15, atol=0.0, label=f"{fid} replay")
    assert _diag(again)["seed_drawn"] is False and _diag(again)["seed"] == d["seed"]
    for bad in (True, -1, 1.5, "0"):
        with pytest.raises(ValueError):
            run(bad)


def test_r3_check_model_and_viz_mc_builders_default_to_the_default_seed():
    from dlab.viz import bs1973 as VB
    from dlab.viz import varswaps as VV
    for fn in (D.check_model, VV.vs_gamma_pnl_data, VV.vs_replication_error_data,
               VB.bs73_hedging_convergence_data):
        assert inspect.signature(fn).parameters["seed"].default == DEFAULT_SEED, fn.__name__


# ============================================================================ C. signatures
_E = inspect.Parameter.empty
_ANY = object()          # contract default given as "..." (not pinned)


def _assert_append_only(actual, contract, *, exact=False, appended=()):
    """``actual`` keeps the contract head: same positional parameters (names, order, defaults), every
    contract keyword-only parameter with its default, and only ``appended`` extra parameters, each
    keyword-only with a default (contract §12.4: never reorder, append keyword-only)."""
    a = list(inspect.signature(actual).parameters.values())
    c = list(inspect.signature(contract).parameters.values())
    pos = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    a_pos, c_pos = [p for p in a if p.kind in pos], [p for p in c if p.kind in pos]
    assert [p.name for p in a_pos] == [p.name for p in c_pos], (actual.__name__, a_pos, c_pos)
    for pa, pc in zip(a_pos, c_pos):
        assert pc.default is _ANY or pa.default == pc.default or (
            pa.default is _E and pc.default is _E), (actual.__name__, pa.name, pa.default)
    a_kw = {p.name: p for p in a if p.kind is inspect.Parameter.KEYWORD_ONLY}
    c_kw = {p.name: p for p in c if p.kind is inspect.Parameter.KEYWORD_ONLY}
    for name, pc in c_kw.items():
        assert name in a_kw, (actual.__name__, "missing keyword-only", name)
        pa = a_kw[name]
        if pc.default is _ANY:
            continue
        if pc.default is _E:
            assert pa.default is _E, (actual.__name__, name, "must stay required")
        else:
            assert pa.default == pc.default, (actual.__name__, name, pa.default, pc.default)
    extra = sorted(set(a_kw) - set(c_kw))
    assert extra == sorted(appended), (actual.__name__, "unexpected appended arguments", extra)
    for name in extra:
        assert a_kw[name].default is not _E, (actual.__name__, name, "appended without default")
    assert not [p for p in a if p.kind in (inspect.Parameter.VAR_POSITIONAL,
                                           inspect.Parameter.VAR_KEYWORD)], actual.__name__
    if exact:
        assert not extra


TP = D.TolerancePolicy


# contract heads (§2, §3.1, §4, §5.1, §6, §7, §8.1, §9.1, §10), verbatim
def c_simulate_paths(S0, T, n_steps, n_paths, *, model="gbm", mu, sigma, lam=None, mu_j=None,
                     delta=None, barrier=None, antithetic=False, seed=DEFAULT_SEED, measure="P",
                     r=None, q=None, batch_size=None): ...
def c_path_expectation(payoff, S0, T, n_steps, n_paths, *, model="gbm", mu, sigma, lam=None,
                       mu_j=None, delta=None, barrier=None, antithetic=False, discount=1.0,
                       seed=DEFAULT_SEED, measure="P", r=None, q=None, batch_size=None): ...
def c_knock_out_call_mc(S, K, T, r, sigma, q=0.0, *, H, side="down", growth=0.0, n_steps, n_paths,
                        bridge=True, estimator="weighted", antithetic=False, seed=DEFAULT_SEED,
                        batch_size=None): ...
def c_mfiv_from_prices(K, call_prices, put_prices=None, *, T, F, DF, wing_extrapolation="none"): ...
def c_model_free_implied_variance(K, call_prices, S, T, r, q=0.0, put_prices=None, *, F=None,
                                  DF=None, wing_extrapolation="none"): ...
def c_mfiv_term_structure(snapshot, *, taus=None, forward="snapshot", filters=None,
                          zero_bid_stop=2, wing_extrapolation="none", allow_american=False,
                          parity_gate="flag", parity_k=1.0, max_rel_spread=None): ...
def c_interpolate_total_variance(term, tau_target): ...
def c_log_contract_variance(otm_price, *, F, T, DF, measure, epsabs=1e-14, epsrel=1e-12): ...
def c_algorithm_e(K, call_prices, *, S, T, r, q=0.0, mu_p, sigma_p, put_prices=None, F=None): ...
def c_to_var_points(var_decimal): ...
def c_from_var_points(var_pts): ...
def c_to_vol_points(vol_decimal): ...
def c_from_vol_points(vol_pts): ...
def c_expected_observations(start, end, holidays=(), *, weekmask="1111100"): ...
def c_vega_to_variance_notional(notional_vega, strike_vol_pts): ...
def c_variance_to_vega_notional(notional_variance, strike_vol_pts): ...
def c_payoff(realized_vol_pts, *, strike_vol_pts, notional_variance, cap_level_var_pts=None): ...
def c_tangent_payoff(realized_vol_pts, *, strike_vol_pts, notional_variance): ...
def c_linearization_gap(realized_vol_pts, *, strike_vol_pts, notional_variance): ...
def c_realized_variance(prices, *, A=252, N_exp=None, divisor="expected"): ...
def c_fair_strike_from_mfiv(mfiv, *, N_rem, A=252): ...
def c_fair_strike_from_prices(K, call_prices, put_prices=None, *, T_cal, F, DF, N_rem, A=252,
                              wing_extrapolation="none"): ...
def c_fair_strike_from_chain(snapshot, *, tau, N_rem, A=252, forward="snapshot", filters=None,
                             zero_bid_stop=2, wing_extrapolation="none", allow_american=False,
                             parity_gate="flag", parity_k=1.0, max_rel_spread=None): ...
def c_mark_variance_swap(terms, *, realized_elapsed, n_elapsed=None, fair_var_pts_remaining,
                         discount, tau_remaining=None, fair_measure="Q-model-free"): ...
def c_expected_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, right="call",
                           N=1.0, discount="fv"): ...
def c_continuous_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, right="call", N=1.0,
                             discount="fv"): ...
def c_option_hedge_sim(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, n_paths,
                       right="call", N=1.0, cost_rate=0.0, discount="fv", model="gbm", lam=None,
                       mu_j=None, delta=None, antithetic=False, seed=DEFAULT_SEED, measure="P",
                       decompose=False): ...
def c_hedge_error_study(S0, K, T, r, q, sigma_implied, *, mus, sigma_real, n_rebalances, n_paths,
                        right="call", N=-1.0, cost_rate=0.0, discount="fv", nested=True,
                        seed=DEFAULT_SEED): ...
def c_log_contract_replication(paths, T, *, forward_adjusted=False, r=None, q=None): ...
def c_jump_bias(sigma, lam, mu_j, delta, T, *, r=0.0, q=0.0, S=None, strikes=None, n_steps=None,
                n_paths=None, seed=DEFAULT_SEED): ...
def c_price_generalized(S, K, discount_factor, total_variance, right="call", carry_factor=1.0,
                        greeks=False, *, tau=None): ...
def c_perpetual_american_put(S, K, r, sigma, greeks=False): ...
def c_perpetual_american_put_q(S, K, r, sigma, q=0.0, greeks=False): ...
def c_perpetual_exponent(r, q, sigma, right="put"): ...
def c_perpetual_call_constant_dividend(S, K, r, sigma, d, greeks=False): ...
def c_callable_warrant_perpetual(S, K, call_price): ...
def c_down_and_out_call(S, K, T, r, sigma, *, b, eta=0.0, greeks=False): ...
def c_perpetual_down_and_out_call(S, K, r, sigma, *, b): ...
def c_route(right, K, T, *, r=None, curve=None, q=0.0, dividends=None, strike_schedule=None): ...
def c_escrowed_binomial_price(S, K, T, r, sigma, right="call", style="american", *, dividends,
                              steps=2001): ...
def c_check_chain(S, strikes, taus, calls=None, puts=None, *, discount=None, r=None, carry=None,
                  q=None, dividends=None, style="european", model_family="lognormal",
                  call_bid=None, call_ask=None, put_bid=None, put_ask=None, call_stderr=None,
                  put_stderr=None, european_calls=None, european_puts=None, policy=TP(),
                  measure="traded"): ...
def c_check_snapshot(snapshot, *, policy=TP(mode="market"), model_family="lognormal"): ...
def c_check_model(pricer, *, grid, style="european", model_family="lognormal", homogeneity=False,
                  policy=TP(), seed=DEFAULT_SEED, bumps=None): ...
def c_check_portfolio(*, spots, weights, strikes, component_prices, portfolio_strike,
                      portfolio_price, tau, discount=None, r=None, policy=TP(), measure="Q"): ...
def c_structural_value(V, F, T, r, sigma, *, coupons=None, greeks=False): ...
def c_warrant_price(S, K, T, r, sigma, *, n_shares, n_warrants): ...
def c_warrant_price_doubling(S, K, T, r, sigma): ...
def c_warrant_price_from_equity(A, K, T, r, sigma, *, n_shares, n_warrants): ...
def c_vs_payoff_data(*, strike_vol_pts=20.0, notional_vega=100_000.0, vol_grid=None): ...
def c_vs_strip_weights_data(*, S=100.0, T=0.5, r=0.0, q=0.0, sigma=0.2, strikes=None): ...
def c_vs_gamma_pnl_data(*, sigma_reals=(0.15, 0.2, 0.25), sigma_implied=0.2, mu=0.0, r=0.0, q=0.0,
                        n_paths=20_000, seed=_ANY): ...
def c_vs_replication_error_data(*, n_grid=(12, 52, 252, 2520), dK_grid=(5, 2.5, 1, .5, .25),
                                n_paths=2_000): ...
def c_bs73_figure1_data(*, K=20.0, r=0.05, sigma=0.30, maturities=(1.5, 0.75, 0.25), S=None): ...
def c_bs73_hedging_illustration(*, S=15.0, K=20.0, r=0.05, T=1.0, moves=(5, -5, 1, -1),
                                dts=(1 / 12, 1 / 52, 1 / 252, 1 / 2520)): ...
def c_bs73_hedging_convergence_data(*, S=100.0, K=100.0, T=0.25, r=0.02, sigma=0.2,
                                    mus=(-0.3, 0.0, 0.3), n_rebalances=(8, 16, 32, 64, 128, 256, 512),
                                    n_paths=20_000, seed=DEFAULT_SEED): ...


def _viz(mod, name):
    import importlib
    return getattr(importlib.import_module(f"dlab.viz.{mod}"), name)


#: (actual, contract head, keyword-only appends reported by the builders at G1-G9)
SIGNATURES = [
    (paths.simulate_paths, c_simulate_paths, ()),
    (paths.path_expectation, c_path_expectation, ()),
    (paths.knock_out_call_mc, c_knock_out_call_mc, ()),
    (M.mfiv_from_prices, c_mfiv_from_prices, ()),
    (M.model_free_implied_variance, c_model_free_implied_variance, ()),
    (M.mfiv_term_structure, c_mfiv_term_structure, ()),
    (M.interpolate_total_variance, c_interpolate_total_variance, ()),
    (M.log_contract_variance, c_log_contract_variance, ()),
    (M.algorithm_e, c_algorithm_e, ()),
    (VS.to_var_points, c_to_var_points, ()), (VS.from_var_points, c_from_var_points, ()),
    (VS.to_vol_points, c_to_vol_points, ()), (VS.from_vol_points, c_from_vol_points, ()),
    (VS.expected_observations, c_expected_observations, ()),
    # B3 deviation: the V8 transposed-units guard on the kernels (appended keyword-only)
    (VS.vega_to_variance_notional, c_vega_to_variance_notional, ("allow_small_strike",)),
    (VS.variance_to_vega_notional, c_variance_to_vega_notional, ("allow_small_strike",)),
    (VS.payoff, c_payoff, ("allow_small_strike",)),
    (VS.tangent_payoff, c_tangent_payoff, ("allow_small_strike",)),
    (VS.linearization_gap, c_linearization_gap, ("allow_small_strike",)),
    (VS.realized_variance, c_realized_variance, ()),
    (VS.fair_strike_from_mfiv, c_fair_strike_from_mfiv, ()),
    (VS.fair_strike_from_prices, c_fair_strike_from_prices, ()),
    (VS.fair_strike_from_chain, c_fair_strike_from_chain, ()),
    (VS.mark_variance_swap, c_mark_variance_swap, ()),
    (VS.expected_accumulator, c_expected_accumulator, ()),
    (VS.continuous_accumulator, c_continuous_accumulator, ()),
    (VS.option_hedge_sim, c_option_hedge_sim, ()),
    (VS.hedge_error_study, c_hedge_error_study, ()),
    (VS.log_contract_replication, c_log_contract_replication, ()),
    (VS.jump_bias, c_jump_bias, ()),
    (price_generalized, c_price_generalized, ()),
    (perpetuals.perpetual_american_put, c_perpetual_american_put, ()),
    (perpetuals.perpetual_american_put_q, c_perpetual_american_put_q, ()),
    (perpetuals.perpetual_exponent, c_perpetual_exponent, ()),
    (perpetuals.perpetual_call_constant_dividend, c_perpetual_call_constant_dividend, ()),
    (perpetuals.callable_warrant_perpetual, c_callable_warrant_perpetual, ()),
    (barriers.down_and_out_call, c_down_and_out_call, ()),
    (barriers.perpetual_down_and_out_call, c_perpetual_down_and_out_call, ()),
    (exercise.route, c_route, ()),
    (exercise.escrowed_binomial_price, c_escrowed_binomial_price, ()),
    (D.check_chain, c_check_chain, ()),
    (D.check_snapshot, c_check_snapshot, ()),
    (D.check_model, c_check_model, ()),
    (D.check_portfolio, c_check_portfolio, ()),
    (ST.structural_value, c_structural_value, ()),
    (ST.warrant_price, c_warrant_price, ()),
    (ST.warrant_price_doubling, c_warrant_price_doubling, ()),
    (ST.warrant_price_from_equity, c_warrant_price_from_equity, ()),
]
VIZ_SIGNATURES = [
    ("varswaps", "vs_payoff_data", c_vs_payoff_data, ()),
    ("varswaps", "vs_strip_weights_data", c_vs_strip_weights_data, ()),
    # B9 deviation: the acceptance row needs n_steps (appended keyword-only with the market)
    ("varswaps", "vs_gamma_pnl_data", c_vs_gamma_pnl_data, ("S0", "K", "T", "n_steps")),
    # the contract leaves the arguments after n_paths as "..." (B9 chose them)
    ("varswaps", "vs_replication_error_data", c_vs_replication_error_data,
     ("sigma", "T", "mu", "seed", "S", "strip_T", "r", "q", "strike_range")),
    ("bs1973", "bs73_figure1_data", c_bs73_figure1_data, ()),
    ("bs1973", "bs73_hedging_illustration", c_bs73_hedging_illustration, ()),
    ("bs1973", "bs73_hedging_convergence_data", c_bs73_hedging_convergence_data, ()),
]


@pytest.mark.parametrize("actual,contract,appended", SIGNATURES,
                         ids=[s[0].__name__ for s in SIGNATURES])
def test_new_public_heads_equal_the_contract(actual, contract, appended):
    _assert_append_only(actual, contract, appended=appended)


@pytest.mark.parametrize("mod,name,contract,appended", VIZ_SIGNATURES,
                         ids=[s[1] for s in VIZ_SIGNATURES])
def test_viz_builder_heads_equal_the_contract(mod, name, contract, appended):
    _assert_append_only(_viz(mod, name), contract, appended=appended)


# pre-Phase-5 heads (captured from the Phase 4 close-out b47adc6) of the functions Phase 5 touched
def p4_model_free_implied_variance(K, call_prices, S, T, r, q=0.0, put_prices=None): ...
def p4_binomial_price(S, K, T, r, sigma, q=0.0, right="call", style="european", steps=501,
                      method="crr", greeks=False): ...
def p4_fdm_price(S, K, T, r, sigma, q=0.0, right="call", style="european", n_space=None,
                 n_time=None, scheme="crank_nicolson", rannacher=True, greeks=False): ...
def p4_bs_price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, higher_order=False): ...
def p4_bsm_price(S, K, T, r, sigma, q=0.0, right="call", greeks=False, *, order=1): ...
def p4_rational_bounds_report(K, call_prices=None, put_prices=None, S=None, T=None, r=0.0, q=0.0,
                              tol=1e-8): ...


@pytest.mark.parametrize("actual,legacy,appended", [
    (M.model_free_implied_variance, p4_model_free_implied_variance,
     ("F", "DF", "wing_extrapolation")),
    (binomial.price, p4_binomial_price, ()),                 # M8: no new engine keyword
    (finite_difference.price, p4_fdm_price, ("american_solver", "psor_tol", "psor_omega", "psor_max_iter")),             # M8, M11: diagnostics only
    (black_scholes.price, p4_bs_price, ()),
    (bsm.price, p4_bsm_price, ()),                           # BS.C18 (v): the Q price has no mu
    (D.rational_bounds_report, p4_rational_bounds_report, ()),
], ids=["model_free_implied_variance", "binomial.price", "finite_difference.price",
        "black_scholes.price", "bsm.price", "rational_bounds_report"])
def test_heads_touched_in_phase5_are_append_only(actual, legacy, appended):
    _assert_append_only(actual, legacy, appended=appended)
    assert "mu" not in inspect.signature(bsm.price).parameters


# ============================================================================ D. exit criteria
# ---------------------------------------------------------------- D1. MFIV in a BS world (V5, V6)
def test_mfiv_recovers_sigma2_in_a_bs_world_with_separate_error_diagnostics():
    """arange(20, 400, .5) on G11: strip - sigma^2 is the O(dK^2) discretization bias (high);
    the truncation estimate is the flat-edge wing (~ -6.6e-26); the Richardson estimate is within
    5% of the oracle's true discretization split; the label is Q-model-free (V5)."""
    K = np.arange(20.0, 400.0, 0.5)
    C, P = _bs_chain_prices(K)
    res = M.mfiv_from_prices(K, C, P, T=T11, F=F11, DF=DF11)
    split = O.mfiv_error_split(K, S11, T11, R11, Q11, SIG11)
    assert_close(res.strip_variance, _ostrip(K, C, P, F11, T11, DF=DF11), rtol=1e-12)
    assert_close(res.strip_variance, split["strip"], rtol=1e-12)
    assert type(res.implied_variance) is float
    assert_close(res.implied_variance, res.strip_variance, rtol=1e-15)   # wing "none"
    assert_close(res.implied_variance, SIG11**2, atol=2e-5)              # bias +8.09e-6 (HIGH)
    assert res.implied_variance > SIG11**2
    assert res.measures["implied_variance"] == ("Q-model-free",)
    # truncation and discretization are reported separately (HP-20)
    assert res.truncation_estimate <= 0.0 and abs(res.truncation_estimate) < 1e-20
    assert_close(res.truncation_estimate, GOLD["G17"].values[(20.0, 400.0, 0.5)]["flat_edge"],
                 rtol=1e-6, atol=1e-30)
    assert abs(res.discretization_estimate - split["discretization"]) <= 0.05 * split[
        "discretization"]
    assert "edge_iv_low_vega" in str(res.diagnostics)                    # V6: low_vega edges usable
    # legacy dict: same strip, label Q-model-free, float implied_variance, "result" key (V5)
    legacy = M.model_free_implied_variance(K, C, S11, T11, R11, Q11, P)
    assert legacy["measure"] == "Q-model-free" and type(legacy["implied_variance"]) is float
    assert legacy["result"].K0 == res.K0


def test_mfiv_truncation_and_discretization_split_on_a_narrow_grid():
    """arange(85, 116, 1) (G17): the flat-edge truncation estimate equals the oracle's true
    truncation (rtol 1e-6); the edge-consistent Richardson estimate equals the oracle estimator
    and has the sign of the true discretization within a factor 2; removing the truncation
    estimate (flat_edge_vol) leaves sigma^2 + discretization."""
    K = np.arange(85.0, 116.0, 1.0)
    C, P = _bs_chain_prices(K)
    split = O.mfiv_error_split(K, S11, T11, R11, Q11, SIG11)
    res = M.mfiv_from_prices(K, C, P, T=T11, F=F11, DF=DF11)
    assert_close(res.truncation_estimate, split["truncation"], rtol=1e-6)
    assert_close(res.truncation_estimate, GOLD["G17"].values[(85.0, 116.0, 1.0)]["truncation"],
                 rtol=1e-6)
    est = O.richardson_discretization(K, C, P, F11, T11, DF=DF11)
    assert_close(res.discretization_estimate, est, rtol=1e-9)
    true_disc = split["discretization"]
    assert np.sign(res.discretization_estimate) == np.sign(true_disc)
    assert 0.5 * true_disc <= res.discretization_estimate <= 2.0 * true_disc
    ext = M.mfiv_from_prices(K, C, P, T=T11, F=F11, DF=DF11, wing_extrapolation="flat_edge_vol")
    assert_close(ext.implied_variance, ext.strip_variance - ext.truncation_estimate, rtol=1e-14)
    assert_close(ext.implied_variance, SIG11**2 + true_disc, rtol=1e-7)
    assert ext.measures["implied_variance"] == ("Q-model:bs_flat_edge",)


def test_mfiv_non_bracketing_grid_raises_naming_the_forward():
    """G19 / ERRATA HP-09: pre-P5 returned -0.003215 with K0 = 110 labelled Q; P5 raises (V5)."""
    K = np.arange(110.0, 300.0, 1.0)
    C, P = _bs_chain_prices(K)
    assert_close(O.legacy_k0_fallback_strip(K, C, P, F11, T11, R11),
                 GOLD["G19"].values["oracle_fallback"], rtol=1e-12)
    with pytest.raises(ValueError, match=_named("F")):
        M.mfiv_from_prices(K, C, P, T=T11, F=F11, DF=DF11)
    with pytest.raises(ValueError, match=_named("F")):
        M.model_free_implied_variance(K, C, S11, T11, R11, Q11, P)


# ---------------------------------------------------------------- D2. fair strike (V8, V10)
def test_fair_strike_is_1e4_times_the_strip_on_the_realized_basis():
    """V10: K^2 = 1e4 sigma^2_MF tau_cal A / N_rem (VS-04, VS-12); the x1e4 adapter (VS-13);
    G08: sigma^2 .04, tau 30/365, N_rem 21 -> 394.5205479452 var pts (-1.369863% vs 400)."""
    T_cal, N_rem, A = 30 / 365, 21, 252
    K = np.arange(50.0, 200.0, 0.5)
    C, P = _bs_chain_prices(K, T=T_cal)
    F, DF = S11 * math.exp((R11 - Q11) * T_cal), math.exp(-R11 * T_cal)
    fs = VS.fair_strike_from_prices(K, C, P, T_cal=T_cal, F=F, DF=DF, N_rem=N_rem, A=A)
    strip = _ostrip(K, C, P, F, T_cal, DF=DF)
    assert_close(fs.variance_decimal, strip, rtol=1e-12)
    assert_close(fs.var_points_strip, 1e4 * fs.mfiv.implied_variance, rtol=1e-14)
    assert_close(fs.var_points_strip, 1e4 * strip, rtol=1e-12)
    assert_close(fs.var_points, O.basis_fair_strike_pts(strip, T_cal, N_rem, A=A), rtol=1e-12)
    assert_close(fs.basis_ratio, T_cal * A / N_rem, rtol=1e-15)
    assert_close(fs.vol_points, math.sqrt(fs.var_points), rtol=1e-15)
    assert_close(fs.tau_cal, T_cal, rtol=1e-15)
    assert (fs.A, fs.N_rem) == (A, N_rem)
    assert fs.measure == "Q-model-free"
    g8 = GOLD["G08"].values
    assert_close(400.0 * fs.basis_ratio, g8["basis_var_pts"], rtol=1e-12)
    assert_close(math.sqrt(400.0 * fs.basis_ratio), g8["basis_vol_pts"], rtol=1e-12)
    assert_close(fs.basis_ratio - 1.0, -0.01369863013698630, rtol=1e-10)
    assert_close(1.0 / fs.basis_ratio - 1.0, 0.01388888888888889, rtol=1e-10)
    # wiring: the adapter on the wrapped MFIV result gives the same strike
    again = VS.fair_strike_from_mfiv(fs.mfiv, N_rem=N_rem, A=A)
    assert_close(again.var_points, fs.var_points, rtol=1e-15)


def test_fair_strike_from_chain_guards_american_snapshots_and_parity_raise():
    """§4.4 / V7: the chain route on a noiseless bs_chain equals the strip on the same BS prices
    (wiring through mfiv_term_structure); an American snapshot raises (allow_american flags it);
    one corrupted call mid (+0.50) with parity_gate="raise" raises naming parity_breach and the
    term structure records the status with NaN."""
    from dlab.data.schemas import OptionChainSnapshot
    from dlab.data.synthetic import bs_chain
    K = np.arange(50.0, 200.0, 2.5)
    snap = bs_chain(S11, R11, Q11, SIG11, [T11], K)
    fs = VS.fair_strike_from_chain(snap, tau=T11, N_rem=126)
    ref = M.mfiv_from_prices(K, *_bs_chain_prices(K), T=T11, F=F11, DF=DF11)
    assert_close(fs.variance_decimal, ref.implied_variance, rtol=1e-12)

    def rebuild(style="european", shift=None):
        sh = np.zeros_like(snap.mid) if shift is None else shift
        return OptionChainSnapshot(snap.asof, snap.underlying, snap.S, snap.tau, snap.K,
                                   snap.right, snap.bid + sh, snap.ask + sh, r=snap.r, q=snap.q,
                                   mid=snap.mid + sh, style=style)

    am = rebuild(style="american")
    with pytest.raises(ValueError, match="allow_american"):
        VS.fair_strike_from_chain(am, tau=T11, N_rem=126)
    with pytest.raises(ValueError, match="allow_american"):
        M.mfiv_term_structure(am)
    ok = VS.fair_strike_from_chain(am, tau=T11, N_rem=126, allow_american=True)
    assert "american_quotes_european_strip" in str(ok.diagnostics)
    bad = rebuild(shift=np.where((snap.K == 110.0) & (snap.right == "call"), 0.5, 0.0))
    with pytest.raises(ValueError, match="parity_breach"):
        VS.fair_strike_from_chain(bad, tau=T11, N_rem=126, parity_gate="raise")
    ts = M.mfiv_term_structure(bad, parity_gate="raise")
    assert ts.status[0] == "parity_breach" and math.isnan(ts.implied_variance[0])
    flag = M.mfiv_term_structure(bad)                     # default "flag": reported, not removed
    assert flag.status[0] == "ok" and 110.0 in flag.results[0].strikes


# ---------------------------------------------------------------- D3. realized variance (V9)
def test_realized_variance_uses_A_over_N_exp_and_flags_the_actual_divisor():
    g = GOLD["G01-G03"].values
    prices = np.array(g["prices"])
    rv = VS.realized_variance(prices, N_exp=3)
    assert_close(rv.var_points, g["realized_N3"], rtol=1e-12)
    assert_close(rv.var_points, O.realized_variance_pts(prices, n_expected=3), rtol=1e-12)
    assert_close(rv.vol_points_elapsed, g["realized_vol_N3"], rtol=1e-12)
    assert_close(rv.accrual, g["accrual_N3"], rtol=1e-12)
    assert (rv.n_obs, rv.N_exp, rv.A, rv.divisor, rv.measure) == (3, 3, 252, "expected", "P")
    four = VS.realized_variance(prices, N_exp=4)
    assert_close(four.var_points, g["realized_N4"], rtol=1e-12)
    assert "n_obs_lt_expected" in four.flags
    act = VS.realized_variance(prices, N_exp=4, divisor="actual")
    assert_close(act.var_points, g["realized_N3"], rtol=1e-12)
    assert "divisor_actual_n" in act.flags
    # elapsed basis A/n_t (VS-04): the contract-basis partial accrual is n_t/N_exp of it
    six = VS.realized_variance(prices, N_exp=6)
    assert_close(six.var_points_elapsed, GOLD["G06,G07"].values["elapsed_A_over_nt"], rtol=1e-12)
    assert_close(six.var_points, GOLD["G06,G07"].values["contract_partial_N6"], rtol=1e-12)
    for bad in (np.array([100.0, -1.0, 99.0]), np.array([100.0, np.nan, 99.0]), np.array([100.0])):
        with pytest.raises(ValueError):
            VS.realized_variance(bad)


def test_realized_variance_additivity_on_the_own_count_weighted_elapsed_basis():
    """G04 (ERRATA VS-01): the 30-return total equals the own-count weighted average of the
    elapsed-basis parts (12 / 18), not the common-divisor average 74.4133789781."""
    i = np.arange(1, 31)
    x = 0.01 * np.sin(0.7 * i) + 0.003 * np.cos(1.3 * i)
    prices = 100.0 * np.exp(np.concatenate([[0.0], np.cumsum(x)]))
    total = VS.realized_variance(prices, N_exp=30)
    a = VS.realized_variance(prices[:13])
    b = VS.realized_variance(prices[12:])
    g = GOLD["G04"].values
    assert_close(total.var_points, g["total"], rtol=1e-12)
    assert_close((12 * a.var_points_elapsed + 18 * b.var_points_elapsed) / 30, g["total"],
                 rtol=1e-12)
    assert abs(total.var_points - g["wrong_common_divisor_average"]) > 60.0
    doubled = VS.realized_variance(100.0 * np.exp(np.concatenate([[0.0], np.cumsum(2 * x)])),
                                   N_exp=30)
    assert_close(doubled.var_points, 4.0 * total.var_points, rtol=1e-14)


# ---------------------------------------------------------------- D4. MTM identities (V11-V13)
def test_mtm_identities_at_inception_mid_life_and_expiry():
    terms = VS.VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0, N_exp=2)
    # inception: V_0 = N_var DF (K^2_{0,T} - K^2); zero at the fair strike
    for fair, df in ((400.0, 1.0), (400.0, math.exp(-0.025)), (324.0, 0.97)):
        mk = VS.mark_variance_swap(terms, realized_elapsed=0.0, n_elapsed=0,
                                   fair_var_pts_remaining=fair, discount=df)
        assert_close(mk.value, 2500.0 * df * (fair - 400.0), rtol=1e-12, atol=1e-9 * 2500.0)
        assert_close(mk.weight_elapsed, 0.0, atol=1e-300)
    # G06: N_var 2500, w .5, sigma^2_{0,t} 625, K^2_{t,T} 324, K^2 400
    g6 = GOLD["G06,G07"].values
    for df, key in ((1.0, "mtm_DF1"), (math.exp(-0.05 * 0.5), "mtm_r5_tau05")):
        mk = VS.mark_variance_swap(terms, realized_elapsed=625.0, n_elapsed=1,
                                   fair_var_pts_remaining=324.0, discount=df)
        assert_close(mk.value, g6[key], rtol=1e-12)
        assert_close(mk.value, O.mtm_value(notional_var=2500.0, sigma2_elapsed=625.0,
                                           K2_remaining=324.0, K2=400.0, w=0.5, DF=df), rtol=1e-12)
        assert_close(mk.value, mk.realized_leg + mk.remaining_leg + mk.strike_leg, rtol=1e-14)
    # G07 mid-life via the RealizedVariance object (elapsed basis) and the curve route
    six = VS.VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0, N_exp=6)
    rv = VS.realized_variance(np.array(GOLD["G01-G03"].values["prices"]), N_exp=6)
    mk0 = VS.mark_variance_swap(six, realized_elapsed=rv, fair_var_pts_remaining=324.0,
                                discount=1.0)
    assert_close(mk0.value, g6["midlife_r0"], rtol=1e-12)
    mkc = VS.mark_variance_swap(six, realized_elapsed=rv, fair_var_pts_remaining=324.0,
                                discount=DiscountCurve.flat(0.04), tau_remaining=5 / 365)
    assert_close(mkc.discount_factor, g6["DF_r4_5d"], rtol=1e-12)
    assert_close(mkc.value, g6["midlife_r4_5d"], rtol=1e-12)
    assert mkc.measures["value"] == ("traded", "Q-model-free")
    # expiry: n_t = N_exp gives the payoff (cap applied when capped, V13)
    capped = VS.VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0, N_exp=2, capped=True)
    end = VS.mark_variance_swap(capped, realized_elapsed=3600.0, n_elapsed=2,
                                fair_var_pts_remaining=0.0, discount=1.0)
    assert_close(end.value, GOLD["G05,G10"].values["capped_payoff_sigma60"], rtol=1e-15)
    mid = VS.mark_variance_swap(capped, realized_elapsed=625.0, n_elapsed=1,
                                fair_var_pts_remaining=324.0, discount=1.0)
    assert math.isnan(mid.value) and math.isnan(mid.vol_vega)
    assert "cap_requires_vol_of_vol_model" in str(mid.diagnostics)


def test_swap_vega_raw_and_display_only_through_greeks_units():
    """G09 / V12: raw vol_vega 9,512,294.2450 = 100 x 95,122.94245 per vol pt (K 20, r 5%, T 1)."""
    from dlab.greeks.units import to_display
    terms = VS.VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0, N_exp=252)
    mk = VS.mark_variance_swap(terms, realized_elapsed=0.0, n_elapsed=0,
                               fair_var_pts_remaining=400.0, discount=math.exp(-0.05))
    g9 = GOLD["G09"].values
    assert_close(mk.vol_vega, g9["vol_vega_raw"], rtol=1e-12)
    assert_close(to_display(GreekVector(vega=mk.vol_vega), spot=1.0)["vega"],
                 g9["vega_per_vol_pt"], rtol=1e-12)
    assert_close(mk.variance_vega, 2500.0 * math.exp(-0.05), rtol=1e-14)
    seasoned = VS.mark_variance_swap(VS.VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0,
                                                     N_exp=2),
                                     realized_elapsed=625.0, n_elapsed=1,
                                     fair_var_pts_remaining=324.0, discount=math.exp(-0.025))
    assert_close(seasoned.vol_vega / 100.0, g9["seasoned_per_vol_pt"], rtol=1e-12)
    assert_close(seasoned.vol_vega / 100.0, O.swap_vega_per_vol_pt(2500.0, 18.0, 0.5,
                                                                   math.exp(-0.025)), rtol=1e-12)


# ---------------------------------------------------------------- D5. hedging sim (V14)
def test_hedging_sim_mean_pnl_and_accumulator_match_the_exact_expected_accumulator():
    """S = K = 100 call, T .25, sigma_I .2, sigma_r .25, mu = r = q = 0, n 252, 1e4 paths: the
    ledger accumulator mean vs the oracle E[acc] (z <= z_B) and the P&L mean vs E[acc] (the
    contract's |mean - E| <= z_B SE + 6e-3); two comparisons, Bonferroni z_B(2)."""
    case = dict(mu=0.0, sigma_real=0.25)
    E = O.expected_accumulator(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, n_steps=252, **case)
    assert_close(E, GOLD["G28"].values["discrete"][0], rtol=1e-12)
    seed = independent_seeds(1, base=2026_11_24)[0]
    res = VS.option_hedge_sim(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, n_steps=252, n_paths=10_000,
                              seed=seed, **case)
    assert_close(res.expected_accumulator, E, rtol=1e-10)
    acc = np.asarray(res.ledger.accumulator)
    se_acc = float(np.std(acc, ddof=1) / math.sqrt(acc.size))
    assert_close(res.ledger.mean["accumulator"], float(np.mean(acc)), rtol=1e-12)
    assert_close(res.ledger.stderr["accumulator"], se_acc, rtol=1e-10)
    assert_mc_within(float(np.mean(acc)), se_acc, E, n_tests=2, label="mean accumulator vs E[acc]")
    assert_mc_within(res.ledger.mean["pnl"], res.ledger.stderr["pnl"], E, n_tests=2,
                     abs_floor=6e-3, label="mean P&L vs E[acc]")
    assert_close(res.accumulator_z, (np.mean(acc) - E) / se_acc, rtol=1e-8)
    assert res.measure == "P" and res.diagnostics["greeks_measure"] == "Q"
    assert "transaction_costs_zero" in res.flags
    with pytest.raises(ValueError, match=_named("model")):
        VS.option_hedge_sim(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, n_steps=4, n_paths=4, model="abm",
                            **case)


# ---------------------------------------------------------------- D6. perpetuals, barriers vs oracle
def test_perpetual_put_call_and_barrier_closed_forms_match_the_oracle():
    S = np.array([20.0, 40.0, 52.0, 60.0, 80.0, 100.0, 150.0, 300.0, 1e3])
    K, r, s = 100.0, 0.05, 0.3
    assert_close(perpetuals.perpetual_american_put(S, K, r, s).price,
                 [O.perpetual_put(x, K, r, s) for x in S], rtol=1e-12, atol=1e-12 * K)
    for q in (0.0, 0.02, 0.05):
        assert_close(perpetuals.perpetual_american_put_q(S, K, r, s, q).price,
                     [O.perpetual_put_q(x, K, r, q, s)["value"] for x in S], rtol=1e-12,
                     atol=1e-12 * K)
    # M2: the [X] q-put equals Eq. 52 at q = 0
    assert_close(perpetuals.perpetual_american_put_q(S, K, r, s, 0.0).price,
                 perpetuals.perpetual_american_put(S, K, r, s).price, rtol=1e-14, atol=1e-14 * K)
    Sd = np.array([0.5, 2.0, 5.0, 20.0, 60.0, 100.0, 400.0, 1e4])
    assert_close(perpetuals.perpetual_call_constant_dividend(Sd, K, r, s, 3.0).price,
                 [O.eq46_call(x, r, s, 3.0) for x in Sd], rtol=2e-12, atol=0.0)
    with pytest.raises(ValueError):                         # Eq. 13 gate: K <= d / r
        perpetuals.perpetual_call_constant_dividend(100.0, 50.0, r, s, 3.0)
    for (Sx, Kx, tau, rx, sx, b, eta) in GOLD["GV-ME-10-13"].values["eq55"]:
        val = barriers.down_and_out_call(Sx, Kx, tau, rx, sx, b=b, eta=eta).price
        assert_close(val, O.eq55_down_and_out(Sx, Kx, tau, rx, sx, b, eta), rtol=1e-10)
    Sb = np.array([75.0, 80.0, 100.0, 150.0, 400.0])
    for b in (0.5, 0.7, 0.9):
        assert_close(barriers.perpetual_down_and_out_call(Sb, K, r, s, b=b).price,
                     [O.eq57_perpetual_doc(x, K, r, s, b) if x > b * K else 0.0 for x in Sb],
                     rtol=1e-12, atol=1e-12 * K)
    for (Sx, Kx, cp), v in ((k, v) for k, v in GOLD["GV-ME-14"].values.items()):
        assert_close(perpetuals.callable_warrant_perpetual(Sx, Kx, cp).price,
                     O.eq62_callable_warrant(Sx, Kx, cp), rtol=1e-15, atol=1e-15 * Sx)
        assert_close(perpetuals.callable_warrant_perpetual(Sx, Kx, cp).price, v, rtol=1e-15,
                     atol=1e-15 * Sx)
    # M7 domain: r <= 0 raises; sigma = 0 is the deterministic limit, flagged
    with pytest.raises(ValueError, match=_named("r")):
        perpetuals.perpetual_american_put(100.0, 100.0, 0.0, 0.3)
    lim = perpetuals.perpetual_american_put(80.0, 100.0, 0.05, 0.0)
    assert_close(lim.price, 20.0, rtol=1e-15)
    assert "sigma_zero_limit" in str(lim.diagnostics)
    # M6: b > 1 raises (ME-19); b = 0 is the vanilla; S <= B(T) knocked out
    with pytest.raises(ValueError, match=_named("b")):
        barriers.down_and_out_call(100.0, 100.0, 1.0, 0.05, 0.3, b=1.2)
    assert_close(barriers.down_and_out_call(100.0, 90.0, 1.0, 0.05, 0.3, b=0.0).price,
                 O.bs(100.0, 90.0, 1.0, 0.05, 0.3), rtol=1e-14)
    ko = barriers.down_and_out_call(80.0, 100.0, 1.0, 0.05, 0.3, b=0.9)
    assert_close(ko.price, 0.0, atol=1e-300)
    assert "knocked_out" in str(ko.diagnostics)


# ---------------------------------------------------------------- D7. price_generalized (M3)
def test_price_generalized_equals_the_flat_bsm_price():
    S = np.array([[50.0], [100.0], [150.0]])
    K = np.array([60.0, 100.0, 140.0])
    for T, r, s, q in ((0.25, 0.05, 0.2, 0.02), (2.0, -0.01, 0.35, 0.0), (5.0, 0.03, 0.1, 0.04)):
        for right in ("call", "put"):
            gen = price_generalized(S, K, math.exp(-r * T), s * s * T, right, math.exp(-q * T),
                                    greeks=True, tau=T)
            flat = black_scholes.price(S, K, T, r, s, q, right, greeks=True)
            scale = float(max(S.max(), K.max()))
            assert_close(gen.price, flat.price, atol=1e-12 * scale, rtol=0.0,
                         label=f"wiring {right} T {T}")
            assert_close(gen.price, O.bs(S, K, T, r, s, q, right), atol=1e-12 * scale, rtol=0.0)
            for g in ("delta", "gamma", "vega", "rho"):
                assert_close(getattr(gen.greeks, g), getattr(flat.greeks, g), rtol=1e-10,
                             atol=1e-12 * scale, label=f"{right} {g}")
    # without tau the clock-dependent Greeks are None (contract §6.1)
    g0 = price_generalized(100.0, 100.0, 0.95, 0.04, greeks=True).greeks
    assert g0.vega is None and g0.theta is None and g0.rho is None
    assert set(g0.extras) >= {"dV_dDF", "dV_dTeff", "dV_dcarry"}


# ---------------------------------------------------------------- D8. bounds battery (M10)
_BS_S, _BS_R, _BS_Q, _BS_SIG = 100.0, 0.05, 0.02, 0.2
_BS_TAUS = [0.25, 1.0]
_BS_K = np.arange(60.0, 150.0, 5.0)


def _bs_marks():
    calls = [O.bs(_BS_S, _BS_K, t, _BS_R, _BS_SIG, _BS_Q, "call") for t in _BS_TAUS]
    puts = [O.bs(_BS_S, _BS_K, t, _BS_R, _BS_SIG, _BS_Q, "put") for t in _BS_TAUS]
    return calls, puts


def _battery(calls, puts, **kw):
    return D.check_chain(_BS_S, [_BS_K, _BS_K], _BS_TAUS, calls, puts, r=_BS_R, q=_BS_Q,
                         measure="Q", **kw)


def test_bounds_battery_passes_a_clean_bs_chain():
    calls, puts = _bs_marks()
    rep = _battery(calls, puts)
    assert rep.passed and rep.n_errors == 0 and rep.n_warnings == 0 and not rep.findings
    for cid in ("B1.nonneg", "B3.call_lower", "B3.put_lower", "B6.call_monotone",
                "B7.call_upper", "B10.call_convex", "B10.put_convex", "B11.call_slope",
                "B16.parity", "B17.put_upper"):
        assert cid in rep.checks_run, cid
        assert cid in D.CHECK_IDS, cid
    assert rep.measure == "Q"
    again = D.BoundsReport.from_dict(rep.to_dict())
    assert again.checks_run == rep.checks_run and again.passed


#: planted violation -> (mutate(calls, puts), expected check id, expiry index, strike index)
PLANTED = {
    "negative call": (lambda c, p: c[0].__setitem__(3, -0.01), "B1.nonneg", 0, 3),
    "call above S": (lambda c, p: c[1].__setitem__(0, _BS_S + 1.0), "B7.call_upper", 1, 0),
    "call convexity bump": (lambda c, p: c[0].__setitem__(8, c[0][8] + 0.5), "B10.call_convex",
                            0, 8),
    "put convexity dip": (lambda c, p: p[1].__setitem__(5, p[1][5] - 0.3), "B10.put_convex", 1, 5),
    "call rising in K": (lambda c, p: c[0].__setitem__(10, c[0][9] + 0.01), "B6.call_monotone",
                         0, 10),
    "parity breach": (lambda c, p: p[0].__setitem__(9, p[0][9] + 0.2), "B16.parity", 0, 9),
    "put below its lower bound": (lambda c, p: p[1].__setitem__(17, 0.0), "B3.put_lower", 1, 17),
}


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_bounds_battery_flags_planted_violations(name):
    mutate, cid, e, k = PLANTED[name]
    calls, puts = _bs_marks()
    calls, puts = [c.copy() for c in calls], [p.copy() for p in puts]
    mutate(calls, puts)
    rep = _battery(calls, puts)
    assert not rep.passed and rep.n_errors >= 1
    hits = [f for f in rep.findings if f.check_id == cid]
    assert hits, (name, sorted({f.check_id for f in rep.findings}))
    assert any(f.expiry_index == e and k in f.strike_indices and f.severity == "ERROR"
               for f in hits), (name, hits)
    for f in hits:
        assert f.magnitude > f.tol_used >= 0.0 and f.reference == D.CHECK_IDS[cid]


def test_bounds_battery_american_lattice_chain_and_planted_intrinsic_violation():
    """CRR American chain with q > r (S = K = 100, T 1, r 1%, q 6%, sigma 20%, GV-ME-21 market):
    zero findings; a put below intrinsic is B2."""
    Ka = np.arange(80.0, 125.0, 5.0)
    am = {right: np.array([binomial.price(100.0, k, 1.0, 0.01, 0.2, 0.06, right,
                                          style="american", steps=301).price for k in Ka])
          for right in ("call", "put")}
    rep = D.check_chain(100.0, [Ka], [1.0], [am["call"]], [am["put"]], r=0.01, q=0.06,
                        style="american", measure="Q")
    assert rep.passed, [(f.check_id, f.strike_indices) for f in rep.findings]
    assert "B16.american_bracket" in rep.checks_run and "B2.american_intrinsic" in rep.checks_run
    bad = am["put"].copy()
    bad[-1] = (Ka[-1] - 100.0) - 0.5
    rep = D.check_chain(100.0, [Ka], [1.0], [am["call"]], [bad], r=0.01, q=0.06,
                        style="american", measure="Q")
    assert any(f.check_id == "B2.american_intrinsic" and f.strike_indices == (len(Ka) - 1,)
               for f in rep.findings)


def test_check_model_passes_bs_and_flags_a_negative_vega_pricer():
    grid = dict(moneyness=np.array([0.8, 0.9, 1.0, 1.1, 1.25]), tau=np.array([0.25, 1.0]),
                sigma=np.array([0.2]), r=np.array([0.03]), q=np.array([0.01]))

    def bs_pricer(S, K, T, r, sigma, q, right):
        return black_scholes.price(S, K, T, r, sigma, q, right)

    rep = D.check_model(bs_pricer, grid=grid)
    assert rep.passed, [(f.check_id, f.detail) for f in rep.findings]
    for cid in ("B20.rate_monotone", "B21.vega_nonneg", "B12.homogeneity"):
        assert cid in rep.checks_run, cid

    def bad_pricer(S, K, T, r, sigma, q, right):
        return black_scholes.price(S, K, T, r, 0.6 - sigma, q, right)

    rep = D.check_model(bad_pricer, grid=grid)
    assert any(f.check_id == "B21.vega_nonneg" for f in rep.findings)


def test_check_portfolio_b15():
    c1 = O.bs(100.0, 100.0, 1.0, 0.05, 0.2)
    c2 = O.bs(100.0, 100.0, 1.0, 0.05, 0.3)
    kw = dict(spots=np.array([100.0, 100.0]), weights=np.array([0.5, 0.5]),
              strikes=np.array([100.0, 100.0]), component_prices=np.array([c1, c2]),
              portfolio_strike=100.0, tau=1.0, r=0.05)
    assert_close(0.5 * (c1 + c2), GOLD["GV-ME-26-28"].values["b15_half_sum"], rtol=1e-10)
    assert D.check_portfolio(portfolio_price=GOLD["GV-ME-26-28"].values["b15_basket"],
                             **kw).passed
    bad = D.check_portfolio(portfolio_price=0.5 * (c1 + c2) + 0.1, **kw)
    assert any(f.check_id == "B15.portfolio" for f in bad.findings)


def test_bounds_battery_normal_mode_allows_bachelier_marks():
    """GV-ME-26: the Bachelier call at F = S = 100, K 1, sigma_n 100 exceeds S (107.49) -- allowed
    in the normal family, flagged as B7.call_upper in lognormal mode; a chain with K <= 0 passes
    in normal mode."""
    K = np.array([1.0, 50.0, 100.0, 150.0])
    C = np.array([O.bachelier(100.0, k, 1.0, 0.0, 100.0, "call") for k in K])
    P = np.array([O.bachelier(100.0, k, 1.0, 0.0, 100.0, "put") for k in K])
    assert_close(C[0], GOLD["GV-ME-26-28"].values["bachelier_call"], rtol=1e-12)
    assert D.check_chain(100.0, [K], [1.0], [C], [P], r=0.0, q=0.0, model_family="normal",
                         measure="Q").passed
    logn = D.check_chain(100.0, [K], [1.0], [C], [P], r=0.0, q=0.0, measure="Q")
    assert any(f.check_id == "B7.call_upper" and f.strike_indices == (0,) for f in logn.findings)
    Kn = np.arange(-50.0, 151.0, 10.0)
    F = 100.0 * math.exp(0.03)
    Cn = np.array([O.bachelier(F, k, 1.0, 0.03, 30.0, "call") for k in Kn])
    Pn = np.array([O.bachelier(F, k, 1.0, 0.03, 30.0, "put") for k in Kn])
    assert D.check_chain(100.0, [Kn], [1.0], [Cn], [Pn], r=0.03, q=0.0, model_family="normal",
                         measure="Q").passed


def test_check_chain_discount_typing():
    calls, puts = _bs_marks()
    base = dict(S=_BS_S, strikes=[_BS_K, _BS_K], taus=_BS_TAUS, calls=calls, puts=puts, q=_BS_Q)
    with pytest.raises(ValueError, match=_named("discount")):
        D.check_chain(**base, discount=0.97)
    with pytest.raises(ValueError):
        D.check_chain(**base, discount=np.exp(-_BS_R * np.array(_BS_TAUS)), r=_BS_R)
    with pytest.raises(ValueError):
        D.check_chain(**base)
    ok = D.check_chain(**base, discount=np.exp(-_BS_R * np.array(_BS_TAUS)), measure="Q")
    assert ok.passed


# ---------------------------------------------------------------- D9. router (M4, ME-26)
EX, NUM, PERP = "EUROPEAN_EXACT", "NUMERICAL_REQUIRED", "PERPETUAL_CLOSED_FORM"


def test_router_decisions_on_the_contract_cases():
    route = exercise.route
    g = GOLD["GV-ME-15-19"].values
    # ME-06 (GV-ME-15): D 3 at .99 fails Eq. 12 just before the ex-date
    res = route("call", 100.0, 1.0, r=0.05, dividends=DividendSchedule([0.99], [3.0]))
    assert (res.route, res.rule) == (NUM, "eq12")
    eq12 = {round(c.t, 12): c for c in res.checks if c.name == "eq12"}
    assert eq12[0.0].passed and not eq12[0.99].passed
    assert_close(eq12[0.0].rhs, g["me06_K_1mP1"], rtol=1e-12)
    assert_close(eq12[0.0].lhs, g["me06_pv"], rtol=1e-12)
    assert route("call", 100.0, 1.0, r=0.05, dividends=DividendSchedule([0.25], [3.0])).route == EX
    # ME-08 (GV-ME-16): forwards 8% then -3% -> P(1, 2) > 1; forwards 8% then 1% -> exact
    from dlab.core.curves import NegativeForwardWarning
    with pytest.warns(NegativeForwardWarning):
        bad = DiscountCurve.from_discount_factors([1.0, 2.0], [math.exp(-0.08), math.exp(-0.05)])
    good = DiscountCurve.from_discount_factors([1.0, 2.0], [math.exp(-0.08), math.exp(-0.09)])
    assert route("call", 100.0, 2.0, curve=bad).route == NUM
    assert route("call", 100.0, 2.0, curve=good).route == EX
    # flat negative rate, q = 0 (GV-ME-17); ME-26 supersedes the ME.C10 wording
    assert route("call", 100.0, 2.0, r=-0.02).route == NUM
    assert route("call", 100.0, 1.0, r=0.0, q=0.0).route == EX
    assert route("call", 100.0, 1.0, r=-0.02, q=-0.03).route == EX
    assert route("put", 100.0, 1.0, r=0.0, q=0.0).route == EX
    assert route("put", 100.0, 1.0, r=0.05, q=0.0).route == NUM
    # Eq. 11 strike schedule (GV-ME-18): threshold P(1) = 0.951229
    for k_early, want in ((95.2, EX), (96.0, EX), (95.0, NUM), (94.0, NUM)):
        sched = exercise.StrikeSchedule(times=(0.0, 1.0), strikes=(k_early, 100.0))
        assert route("call", 100.0, 2.0, r=0.05, strike_schedule=sched).route == want, k_early
    # T = infinity (rule f) and missing dividend data (rule g)
    assert route("put", 100.0, math.inf, r=0.05).route == PERP
    assert route("call", 100.0, math.inf, r=0.05).route == PERP
    assert route("call", 100.0, math.inf, r=0.05,
                 dividends=exercise.ConstantDollarDividend(d=3.0)).route == PERP
    assert route("call", 100.0, math.inf, r=0.05, q=0.02).route == NUM
    miss = route("call", 100.0, 1.0, r=0.05, dividends=DividendSchedule([0.5], [math.nan]))
    assert miss.route == NUM and "dividend data missing" in miss.reason


def test_wiring_router_exact_routes_have_no_early_exercise_premium_on_the_lattice():
    """Wherever the router says EUROPEAN_EXACT, the dlab CRR American equals the European to
    1e-12 S (property over seeded (S, K, T, r, q, sigma) draws; contract §7.5)."""
    rng = np.random.default_rng(2026_11_24)
    n_exact = 0
    for _ in range(60):
        S = float(rng.uniform(60, 160))
        K = float(rng.uniform(60, 160))
        T = float(rng.uniform(0.1, 3.0))
        r = float(rng.uniform(-0.04, 0.06))
        q = float(rng.uniform(-0.04, 0.06))
        sig = float(rng.uniform(0.1, 0.5))
        for right in ("call", "put"):
            if exercise.route(right, K, T, r=r, q=q).route != EX:
                continue
            n_exact += 1
            am = binomial.price(S, K, T, r, sig, q, right, style="american", steps=101).price
            eu = binomial.price(S, K, T, r, sig, q, right, style="european", steps=101).price
            assert am - eu <= 1e-12 * S, (right, S, K, T, r, q, sig, am - eu)
    assert n_exact >= 10, n_exact


def test_escrowed_lattice_matches_the_oracle_and_routes_consistently():
    """GV-ME-15 market with an ex-date at .99 (node-aligned at n 400: .99 = 396/400) and at .25:
    the escrowed CRR equals the oracle's escrowed CRR at the same n (contract §7.3 conventions)."""
    for t_ex in (0.99, 0.25):
        div = DividendSchedule([t_ex], [3.0])
        for style, american in (("american", True), ("european", False)):
            dl = exercise.escrowed_binomial_price(150.0, 100.0, 1.0, 0.05, 0.3, "call", style,
                                                  dividends=div, steps=400).price
            orc = O.crr_escrow(150.0, 100.0, 1.0, 0.05, 0.3, [(t_ex, 3.0)], "call",
                               american=american, n=400)
            assert_close(dl, orc, rtol=1e-10, label=f"escrowed {style} t_ex {t_ex}")
    g = GOLD["GV-ME-15-19"].values
    eu = exercise.escrowed_binomial_price(150.0, 100.0, 1.0, 0.05, 0.3, "call", "european",
                                          dividends=DividendSchedule([0.99], [3.0]), steps=2001)
    assert_close(eu.price, g["escrowed_bs"], atol=1e-3)
    assert_close(eu.diagnostics["escrowed_spot"], g["escrowed_spot"], rtol=1e-14)


# ---------------------------------------------------------------- D10. structural (C2, C3)
def test_structural_identity_bounds_and_spread_monotonicity():
    V = np.geomspace(5.0, 2000.0, 41)[:, None]
    F = np.array([50.0, 80.0, 120.0])
    for T, r, s in ((1.0, 0.05, 0.25), (5.0, -0.01, 0.4), (0.25, 0.03, 0.1)):
        res = ST.structural_value(V, F, T, r, s)
        FD = F * math.exp(-r * T)
        scale = np.maximum(V, FD)
        # E + D = V cell by cell (contract §9.3: |E + D - V| <= 1e-14 max(V, F e^{-rT}))
        assert np.all(np.abs(res.equity + res.debt - V) <= 1e-14 * scale), "E + D = V"
        assert np.all(res.default_discount >= 0.0) and np.all(res.debt >= 0.0)
        assert np.all(res.credit_spread >= 0.0)
        assert np.all(res.debt <= FD * (1.0 + 1e-15))
        assert np.all(res.equity >= np.maximum(V - FD, 0.0) - 1e-12 * scale)
        orc = O.structural(V, F, T, r, s)
        for key in ("equity", "debt", "default_discount"):
            err = np.abs(getattr(res, key) - orc[key])
            assert np.all(err <= 1e-12 * np.abs(orc[key]) + 1e-12 * scale), key
        # spread non-increasing in V, non-decreasing in F (slack 1e-12 relative)
        sp = res.credit_spread
        assert np.all(np.diff(sp, axis=0) <= 1e-12 * np.abs(sp[:-1]) + 1e-15)
        assert np.all(np.diff(sp, axis=1) >= -1e-12 * np.abs(sp[:, :-1]) - 1e-15)
    # spread non-decreasing in sigma_V (debt is short a put)
    sig = np.linspace(0.05, 1.0, 20)
    sp = ST.structural_value(100.0, 80.0, 5.0, 0.05, sig).credit_spread
    assert np.all(np.diff(sp) >= -1e-12 * sp[:-1])
    # C3 limits: V = 0 -> spread +inf flagged, without RuntimeWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = ST.structural_value(0.0, 80.0, 5.0, 0.05, 0.25)
    assert_close([z.equity, z.debt], [0.0, 0.0], atol=1e-300)
    assert math.isinf(z.credit_spread) and z.credit_spread > 0.0
    assert_close(z.default_discount, 80.0 * math.exp(-0.25), rtol=1e-15)
    assert z.diagnostics["n_spread_infinite"] == 1
    with pytest.raises(ST.CompoundOptionError) as ei:
        ST.structural_value(100.0, 80.0, 5.0, 0.05, 0.25, coupons=[(1.0, 2.0)])
    assert isinstance(ei.value, ValueError) and "compound option" in str(ei.value).lower()


# ---------------------------------------------------------------- D11. warrants (C5)
def test_warrant_fixed_point_and_closed_forms():
    S = np.array([1.0, 5.0, 9.5, 10.0, 20.0, 100.0])
    K, T, r, s = 10.0, 1.0, 0.05, 0.3
    for m_over_n in (0.1, 1.0, 3.0, 1e3):
        res = ST.warrant_price(S, K, T, r, s, n_shares=1.0, n_warrants=m_over_n)
        lam = 1.0 / (1.0 + m_over_n)
        assert_close(res.lam, lam, rtol=1e-15)
        fixed = lam * O.bs(S + m_over_n * res.price, K, T, r, s)
        assert np.all(np.abs(res.price - fixed) <= 1e-12 * S * (1.0 + m_over_n)), m_over_n
        brent = np.array([O.warrant_brentq(x, K, T, r, s, m_over_n) for x in S])
        assert np.all(np.abs(res.price - brent) <= 1e-10 * brent + 1e-12 * S * (1.0 + m_over_n)), \
            (m_over_n, res.price, brent)
        assert np.all(res.iterations <= 50) and np.all(res.residual <= 1e-12 * S)
    w = GOLD["BS-warrants"].values
    dbl = ST.warrant_price_doubling(10.0, 10.0, 1.0, 0.05, 0.3)
    assert_close(dbl.price, w["doubling_S10"], rtol=1e-10)
    # BS-01: W = BS((S + W)/2, K/2) = 1/2 BS(S + W, K)
    assert_close(dbl.price, O.bs((10.0 + dbl.price) / 2, 5.0, 1.0, 0.05, 0.3), rtol=1e-12)
    eq = ST.warrant_price_from_equity(10.0 + dbl.price, 10.0, 1.0, 0.05, 0.3, n_shares=1.0,
                                      n_warrants=1.0)
    assert_close(eq.price, dbl.price, rtol=1e-12)
    assert_close(ST.warrant_price(10.0, 10.0, 1.0, 0.05, 0.3, n_shares=1.0, n_warrants=3.0).price,
                 w["bs13_m3"], rtol=1e-10)
    m0 = ST.warrant_price(10.0, 10.0, 1.0, 0.05, 0.3, n_shares=1.0, n_warrants=0.0)
    assert_close(m0.price, O.bs(10.0, 10.0, 1.0, 0.05, 0.3), rtol=1e-12)


# ---------------------------------------------------------------- D12. labels
def test_exit_labels_q_model_free_p_and_q():
    K = np.arange(50.0, 200.0, 5.0)
    C, P = _bs_chain_prices(K)
    mf = M.mfiv_from_prices(K, C, P, T=T11, F=F11, DF=DF11)
    assert mf.measures["implied_variance"] == ("Q-model-free",)
    assert VS.fair_strike_from_mfiv(mf, N_rem=126).measure == "Q-model-free"
    assert VS.realized_variance(np.array([100.0, 101.0, 99.0, 100.0])).measure == "P"
    p = paths.simulate_paths(100.0, 1.0, 4, 8, mu=0.07, sigma=0.2)
    assert p.measure == "P" and VS.log_contract_replication(p, 1.0).measure == "P"
    assert price_generalized(100.0, 100.0, 0.95, 0.04).measure == "Q"
    assert ST.warrant_price_doubling(10.0, 10.0, 1.0, 0.05, 0.3).measure == "Q"


# ============================================================================ E. deferred wiring
_EQ55 = sorted(GOLD["GV-ME-10-13"].values["eq55"].items())


@pytest.mark.parametrize("case", range(len(_EQ55)))
def test_wiring_knock_out_mc_with_growth_matches_eq55(case):
    """Contract §2 "Wiring (after G5)": ``knock_out_call_mc`` with H(0) = b K e^{-eta T} and growth
    eta (log-linear barrier, so the bridge is exact for any n_steps) vs
    ``barriers.down_and_out_call`` and the oracle Eq. 55, z <= z_B over the five GV-ME-10 cases."""
    (S, K, tau, r, s, b, eta), golden = _EQ55[case]
    closed = barriers.down_and_out_call(S, K, tau, r, s, b=b, eta=eta).price
    assert_close(closed, golden, rtol=1e-10)
    seed = independent_seeds(len(_EQ55), base=2026_11_25)[case]
    mc = paths.knock_out_call_mc(S, K, tau, r, s, 0.0, H=b * K * math.exp(-eta * tau), growth=eta,
                                 n_steps=4, n_paths=200_000, seed=seed)
    assert mc.measure == "Q"
    assert_mc_within(mc.price, mc.stderr, closed, n_tests=len(_EQ55),
                     label=f"knock-out MC vs Eq. 55 case {case}")


@pytest.mark.parametrize("q", [0.0, 0.02])
def test_wiring_long_maturity_lattice_converges_to_the_perpetual_closed_form(q):
    """ME-02 / M11: the CRR-5000 American put at 100 y is within 0.1% of the perpetual (Eq. 52 at
    q = 0, the [X] q-put at q 2%), equals the oracle CRR-5000 (GV-ME-05b) and its boundary at the
    earliest resolvable step sits within one node spacing of the perpetual S* from
    ``perpetual_exponent``; the router sends the T = infinity put to the closed form."""
    K, r, s = 100.0, 0.05, 0.3
    am = binomial.price(100.0, K, 100.0, r, s, q, "put", style="american", steps=5000)
    perp = (perpetuals.perpetual_american_put(100.0, K, r, s) if q == 0.0
            else perpetuals.perpetual_american_put_q(100.0, K, r, s, q)).price
    assert abs(am.price / perp - 1.0) < 1e-3, (am.price, perp)
    g5 = GOLD["GV-ME-05,05b"].values
    assert_close(am.price, g5["crr5000_100y" if q == 0.0 else "crr5000_100y_q2"], rtol=1e-6)
    expo = perpetuals.perpetual_exponent(r, q, s, "put")
    s_star = K * expo / (expo - 1.0)
    assert_close(s_star, O.perpetual_put_q(100.0, K, r, q, s)["S_star"], rtol=1e-12)
    bav = am.diagnostics["boundary_at_valuation"]
    curve = am.diagnostics["exercise_boundary_curve"]
    spacing = float(curve["node_spacing"][bav["step"]])
    assert bav["S_star"] >= s_star - spacing                # the put boundary lies above C*
    assert abs(bav["S_star"] - s_star) <= 2.0 * spacing, (bav, s_star, spacing)
    assert exercise.route("put", K, math.inf, r=r, q=q).route == PERP


# ============================================================================ F. Appendix A goldens
def test_golden_g05_g10_notional_payoff_cap():
    g = GOLD["G05,G10"].values
    assert_close(VS.vega_to_variance_notional(1e5, 20.0), g["notional_variance"], rtol=1e-12)
    assert_close(VS.variance_to_vega_notional(2500.0, 20.0), 1e5, rtol=1e-12)
    sig = np.array(sorted(g["payoff_tangent_gap"]))
    want = np.array([g["payoff_tangent_gap"][x] for x in sig])
    kw = dict(strike_vol_pts=20.0, notional_variance=2500.0)
    assert_close(VS.payoff(sig, **kw), want[:, 0], rtol=1e-12, atol=1e-9)
    assert_close(VS.tangent_payoff(sig, **kw), want[:, 1], rtol=1e-12, atol=1e-9)
    assert_close(VS.linearization_gap(sig, **kw), want[:, 2], rtol=1e-12, atol=1e-9)
    assert_close(VS.payoff(sig, **kw), [O.swap_payoff(2500.0, x, 20.0) for x in sig], rtol=1e-12,
                 atol=1e-9)
    terms = VS.VarSwapTerms(strike_vol_pts=20.0, notional_vega=1e5, capped=True)
    assert_close(terms.cap_level_var_pts, g["cap_level_var_pts"], rtol=1e-15)
    assert_close(VS.payoff(60.0, cap_level_var_pts=terms.cap_level_var_pts, **kw),
                 g["capped_payoff_sigma60"], rtol=1e-15)
    assert_close(VS.to_var_points(0.04), 400.0, rtol=1e-15)
    assert_close(VS.to_vol_points(0.2), 20.0, rtol=1e-15)
    assert_close(VS.from_vol_points(VS.to_vol_points(math.sqrt(0.04))) ** 2, 0.04, rtol=1e-15)
    with pytest.raises(ValueError, match=_named("strike_vol_pts")):
        VS.VarSwapTerms(strike_vol_pts=0.2, notional_vega=1e5)            # transposed units (V8)


def test_golden_g11_g12_g18_strips_and_log_contract():
    for (lo, hi, dK), v in ((k, v) for k, v in GOLD["G12"].values.items() if isinstance(k, tuple)):
        K = np.arange(lo, hi, dK)
        C, P = _bs_chain_prices(K)
        res = M.mfiv_from_prices(K, C, P, T=T11, F=F11, DF=DF11)
        assert_close(res.strip_variance, v, rtol=1e-10, label=f"G12 {lo}-{hi}/{dK}")
        assert_close(res.strip_variance, _ostrip(K, C, P, F11, T11, DF=DF11), rtol=1e-12)
        assert_close(np.sum(res.contributions) - res.atm_correction, res.strip_variance,
                     rtol=1e-14)
    q = M.log_contract_variance(lambda k: O.bs(S11, k, T11, R11, SIG11, Q11,
                                               "put" if k < F11 else "call"),
                                F=F11, T=T11, DF=DF11, measure="Q")
    assert_close(q.variance, GOLD["G11"].values["log_contract_quad"], atol=1e-10)
    # G18: monotonicity at fixed F
    K = np.arange(50.0, 200.0, 2.5)
    C, P = _bs_chain_prices(K)
    base = M.mfiv_from_prices(K, C, P, T=T11, F=F11, DF=DF11).strip_variance
    P2 = P.copy()
    P2[np.argmin(np.abs(K - 80.0))] += 0.01
    bumped = M.mfiv_from_prices(K, C, P2, T=T11, F=F11, DF=DF11).strip_variance
    assert_close(bumped - base, GOLD["G18"].values["delta_sigma2"], rtol=1e-9)
    assert_close(bumped - base, (2 / T11) * math.exp(R11 * T11) * 2.5 / 80.0**2 * 0.01, rtol=1e-9)


def test_golden_g13_discretization_order_two():
    dK = np.array(GOLD["G13"].values["dK"])
    bias = []
    for h in dK:
        K = np.arange(50.0, 200.0, h)
        C, P = _bs_chain_prices(K)
        bias.append(M.mfiv_from_prices(K, C, P, T=T11, F=F11, DF=DF11).strip_variance - SIG11**2)
    bias = np.array(bias)
    assert_close(bias, GOLD["G13"].values["strip_minus_sigma2"], rtol=1e-6)
    assert np.all(bias > 0.0)                                   # coarse spacing biases HIGH
    assert abs(loglog_slope(dK, bias) - 2.0) <= 0.15


def test_golden_g14_g16_heston_strips():
    """HP-09 / VS-10: puts priced directly with heston.price (never by parity)."""
    from dlab.models import heston
    kw = dict(kappa=2.0, theta=0.04, xi=0.6, rho=-0.7, v0=0.06)
    K = np.arange(50.0, 200.0, 0.5)
    C = heston.price(100.0, K, 0.5, 0.03, 0.0, "call", **kw).price
    P = heston.price(100.0, K, 0.5, 0.03, 0.0, "put", **kw).price
    mf = M.mfiv_from_prices(K, C, P, T=0.5, F=100.0 * math.exp(0.015), DF=math.exp(-0.015))
    E = O.heston_expected_variance(0.5, 2.0, 0.04, 0.06)
    g = GOLD["G14,G15"].values
    assert_close(E, g["heston_E_int_v"], rtol=1e-12)
    assert_close(mf.strip_variance - E, g["heston_mfiv_minus_E"][(50.0, 200.0)], rtol=0.05)
    K2 = np.arange(20.0, 400.0, 0.5)
    kw2 = dict(kappa=2.0, theta=0.04, xi=0.8, rho=0.0, v0=0.04)
    C2 = heston.price(100.0, K2, 1.0, 0.0, 0.0, "call", **kw2).price
    P2 = heston.price(100.0, K2, 1.0, 0.0, 0.0, "put", **kw2).price
    mf2 = M.mfiv_from_prices(K2, C2, P2, T=1.0, F=100.0, DF=1.0)
    assert_close(mf2.strip_variance, 0.04, atol=1e-5)
    assert_close(mf2.strip_variance, GOLD["G16"].values["strip"], atol=1e-6)
    assert math.sqrt(mf2.strip_variance) > GOLD["G16"].values["atm_iv"] + 0.02


def test_golden_g20_g21_jump_bias():
    g = GOLD["G20,G21"].values
    for (lam, mu_j, delta), (strip, bias) in g["analytic"].items():
        jb = VS.jump_bias(0.2, lam, mu_j, delta, 0.5)
        assert_close(jb.strip_variance, strip, rtol=1e-12)
        assert_close(jb.strip_variance, O.merton_strip_variance(0.2, lam, mu_j, delta), rtol=1e-12)
        assert_close(jb.bias, bias, rtol=1e-11, atol=1e-15)
        assert_close(jb.qv_variance, 0.04 + lam * (mu_j**2 + delta**2), rtol=1e-14)
        assert_close(jb.bias, jb.strip_variance - jb.qv_variance, rtol=1e-12, atol=1e-16)
    jb = VS.jump_bias(0.2, 0.5, -0.05, 0.15, 0.5)
    assert_close(jb.bias_order3, g["order3"], rtol=1e-12)
    assert_close(jb.bias_order34, g["order34"], rtol=1e-12)
    for (rq, mu_j), want in g["numerical_dK005"].items():
        r, q = (0.0, 0.0) if rq == "r0q0" else (0.03, 0.01)
        num = VS.jump_bias(0.2, 0.5, mu_j, 0.15, 0.5, r=r, q=q, S=100.0,
                           strikes=np.arange(2.0, 600.0, 0.05))
        assert_close(num.numerical_strip, want, rtol=1e-10, label=f"G21 {rq} {mu_j}")
        assert abs(num.numerical_strip - num.strip_variance) <= 2e-7
    with pytest.raises(ValueError, match=_named("S")):
        VS.jump_bias(0.2, 0.5, -0.05, 0.15, 0.5, strikes=np.arange(2.0, 600.0, 1.0))


def test_golden_g22_g23_g24_merton_paths():
    """Merton European calls from exact one-step grid paths (Q-model:merton, mu = r - q) and the
    discrete realized variance at n 126 (heavy tails: 1e5 paths); z_B(4)."""
    seeds = independent_seeds(4, base=2026_11_26)
    g = GOLD["G22,G23"].values
    cases = (
        (dict(sigma=0.2, lam=1.0, mu_j=0.0, delta=0.3), 1.0, 0.02, g["ms04_merton"]),
        (dict(sigma=0.2, lam=1.0, mu_j=-0.1, delta=0.0), 1.0, 0.03, g["ms17_merton_delta0"]),
        (dict(sigma=0.2, lam=0.5, mu_j=-0.05, delta=0.15), 0.5, 0.0,
         GOLD["G24"].values["atm_call"]),
    )
    for i, (mp, T, r, want) in enumerate(cases):
        oracle = O.merton_series(100.0, 100.0, T, r, mp["sigma"], 0.0, mp["lam"], mp["mu_j"],
                                 mp["delta"])
        assert_close(oracle, want, rtol=1e-9)
        est = paths.path_expectation(lambda b: np.maximum(b.paths[:, -1] - 100.0, 0.0), 100.0, T,
                                     1, 100_000, model="merton", mu=r, r=r, q=0.0,
                                     measure="Q-model:merton", discount=math.exp(-r * T),
                                     seed=seeds[i], **mp)
        assert est.measure == "Q-model:merton"
        assert_mc_within(est.mean, est.stderr, want, n_tests=4, label=f"Merton call {i}")
        if i == 1:                                   # MS-17: delta = 0 is not BS
            assert abs(est.mean - g["ms17_bs"]) > 10 * est.stderr
    rv = paths.path_expectation(lambda b: np.sum(np.diff(np.log(b.paths), axis=1) ** 2, axis=1)
                                / 0.5, 100.0, 0.5, 126, 100_000, model="merton", mu=0.0,
                                sigma=0.2, lam=0.5, mu_j=-0.05, delta=0.15, seed=seeds[3])
    want = GOLD["G24"].values["discrete_rv"]
    assert_close(O.merton_discrete_rv(0.0, 0.2, 0.5, -0.05, 0.15, 0.5, 126), want, rtol=1e-12)
    assert_mc_within(rv.mean, rv.stderr, want, n_tests=4, label="Merton discrete RV")


def test_golden_g25_g26_g27_gbm_barrier_abm_paths():
    seeds = independent_seeds(6, base=2026_11_27)
    g25 = GOLD["G25"].values
    m = O.gbm_moments(100.0, 0.08, 0.3, 2.0)
    est = paths.path_expectation(lambda b: b.paths[:, -1], 100.0, 2.0, 1, 100_000, mu=0.08,
                                 sigma=0.3, seed=seeds[0])
    assert_close(g25["E_S_t"], 100.0 * math.exp(0.16), rtol=1e-14)
    assert_mc_within(est.mean, est.stderr, g25["E_S_t"], n_tests=6, label="GBM E[S_t]")
    ex2 = paths.path_expectation(lambda b: np.log(b.paths[:, -1] / 100.0) ** 2, 100.0, 2.0, 1,
                                 100_000, mu=0.08, sigma=0.3, seed=seeds[1])
    assert_close(g25["var_log"], 0.18, rtol=1e-14)
    assert_mc_within(ex2.mean, ex2.stderr, 0.18 + (0.08 - 0.045) ** 2 * 4.0, n_tests=6,
                     label="GBM E[(ln S_t/S_0)^2]")
    assert_close(m["mean"], g25["E_S_t"], rtol=1e-12)
    assert_close(m["var_log"], g25["var_log"], rtol=1e-12)
    rv = paths.path_expectation(lambda b: np.sum(np.diff(np.log(b.paths), axis=1) ** 2, axis=1),
                                100.0, 1.0, 252, 40_000, mu=0.05, sigma=0.2, seed=seeds[2])
    assert_close(O.gbm_discrete_rv(0.05, 0.2, 1.0, 252), g25["discrete_rv"], rtol=1e-12)
    assert_mc_within(rv.mean, rv.stderr, g25["discrete_rv"], n_tests=6, label="GBM discrete RV")
    g26 = GOLD["G26"].values
    doc = O.doc_reiner_rubinstein(100.0, 100.0, 90.0, 1.0, 0.05, 0.02, 0.25)
    assert_close(doc, g26["doc_continuous"], rtol=1e-12)
    for i, est_name in ((3, "weighted"), (4, "sampled")):
        ko = paths.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, 0.02, H=90.0, n_steps=12,
                                     n_paths=200_000, estimator=est_name, seed=seeds[i])
        assert_mc_within(ko.price, ko.stderr, doc, n_tests=6, label=f"DOC bridge {est_name}")
    disc = paths.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, 0.02, H=90.0, n_steps=12,
                                   n_paths=200_000, bridge=False, seed=seeds[4])
    assert disc.price - doc > 10.0 * disc.stderr                    # discrete >> continuous
    g27 = GOLD["G27"].values
    touch = paths.path_expectation(lambda b: 1.0 - b.barrier.survival_weight, 0.0, 1.0, 16,
                                   200_000, model="abm", mu=0.0, sigma=1.0,
                                   barrier=paths.BarrierSpec(level=1.0, side="up"), seed=seeds[5])
    assert_close(O.abm_touch_prob_up(0.0, 1.0, 0.0, 1.0, 1.0), g27["touch_mu0"], rtol=1e-12)
    assert_mc_within(touch.mean, touch.stderr, g27["touch_mu0"], n_tests=6, label="ABM touch")


def test_golden_g28_g29_accumulators_and_derman_kamal():
    g = GOLD["G28"].values
    for i, (sr, mu, r, q) in enumerate(O.HEDGE_CASES):
        d = VS.expected_accumulator(100.0, 100.0, 0.25, r, q, 0.2, mu=mu, sigma_real=sr,
                                    n_steps=252)
        assert_close(d.value, g["discrete"][i], rtol=1e-10, label=f"G28 discrete {i}")
        assert_close(d.value, O.expected_accumulator(100.0, 100.0, 0.25, r, q, 0.2, mu=mu,
                                                     sigma_real=sr, n_steps=252), rtol=1e-10)
        c = VS.continuous_accumulator(100.0, 100.0, 0.25, r, q, 0.2, mu=mu, sigma_real=sr)
        assert_close(c.value, g["continuous"][i], rtol=1e-8, label=f"G28 continuous {i}")
        assert d.kind == "discrete" and c.kind == "continuous" and d.measure == "P"
    study = VS.hedge_error_study(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mus=(0.0,), sigma_real=0.2,
                                 n_rebalances=(13, 52, 252), n_paths=4, nested=False)
    dk = GOLD["G29"].values["derman_kamal"]
    for i, n in enumerate((13, 52, 252)):
        assert_close(study.derman_kamal[i], dk[n], rtol=1e-10)
        assert_close(study.derman_kamal[i], O.derman_kamal(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, n),
                     rtol=1e-10)


def test_golden_g30_log_contract_replication():
    """VS-07 / VS-17: MC rms within 10% of the exact Gauss-Hermite values (2e4 paths, mu = 0)."""
    g = GOLD["G30"].values
    seeds = independent_seeds(2, base=2026_11_28)
    for i, n in enumerate((12, 52)):
        assert_close(O.log_contract_rms(0.2, 1.0, n)["rms_vs_rv"], g["rms_vs_rv"][n], rtol=1e-8)
        p = paths.simulate_paths(100.0, 1.0, n, 20_000, mu=0.0, sigma=0.2, seed=seeds[i])
        lc = VS.log_contract_replication(p, 1.0)
        assert abs(lc.rms_vs_rv / g["rms_vs_rv"][n] - 1.0) < 0.10, (n, lc.rms_vs_rv)
        assert abs(lc.rms_vs_sigma2 / g["rms_vs_sigma2"][n] - 1.0) < 0.10, (n, lc.rms_vs_sigma2)
        assert_close(lc.target_sigma2, 0.04, rtol=1e-15)
    with pytest.raises(ValueError, match=_named("paths")):
        VS.log_contract_replication(paths.simulate_paths(100.0, 1.0, 4, 8, model="abm", mu=0.0,
                                                         sigma=1.0), 1.0)


def test_golden_g31_vs_figure2_aggregate_dollar_gamma():
    from dlab.viz import varswaps as VV
    g = GOLD["G31"].values
    for r, q, want in ((0.0, 0.0, g["aggregate_r0"]), (0.05, 0.02, g["aggregate_r05_q02"])):
        d = VV.vs_strip_weights_data(S=100.0, r=r, q=q, strikes=np.arange(10.0, 1000.0, 0.5))
        sel = (d.aggregate_spots >= 50.0) & (d.aggregate_spots <= 200.0)
        assert sel.any()
        assert_close(d.aggregate_discrete[sel], want, rtol=1e-12)
        assert_close(d.aggregate_continuous[sel], want, rtol=1e-10)
        assert_close(want, math.exp(-r * 0.5), rtol=1e-15)
    d = VV.vs_strip_weights_data()
    for spot, v in g["atm_dollar_gamma"].items():
        assert_close(O.bs_gamma(spot, spot, 0.5, 0.0, 0.2) * spot**2, v, rtol=1e-10)
    assert_close(sorted(d.atm_dollar_gamma), sorted(g["atm_dollar_gamma"].values()), rtol=1e-8)


def test_golden_g32_g33_vanilla_vega_and_algorithm_e():
    v = bsm.price(100.0, 105.0, 0.5, 0.05, 0.2, 0.02, greeks=True).greeks.vega
    assert_close(v, GOLD["G32"].values["bs_vega"], rtol=1e-12)
    assert_close(v, O.bs_vega(100.0, 105.0, 0.5, 0.05, 0.2, 0.02), rtol=1e-12)
    S0, r, q = 745.38, 0.042, 0.0118
    K = np.arange(0.05 * S0, 3 * S0, 1.0)
    g = GOLD["G33"].values
    F = S0 * math.exp(r - q)
    assert_close(F, g["F"], rtol=1e-14)
    res = M.algorithm_e(K, O.bs(S0, K, 1.0, r, 0.16, q), S=S0, T=1.0, r=r, q=q, mu_p=0.08,
                        sigma_p=0.16)
    assert_close(res.bl_mass, 1.0, atol=1e-6)
    assert_close(res.bl_mean, g["bl_mean"], atol=1e-6 * F)
    assert_close(res.mfiv.implied_variance, g["mfiv_flat"], rtol=1e-8)
    sk = O4.skew(K, 0.16, 0.55, 0.09, F)
    res = M.algorithm_e(K, O.bs(S0, K, 1.0, r, sk, q), S=S0, T=1.0, r=r, q=q, mu_p=0.08,
                        sigma_p=0.16, put_prices=O.bs(S0, K, 1.0, r, sk, q, "put"))
    assert_close(res.mfiv.implied_variance, g["mfiv_skew"], rtol=1e-8)


def test_golden_g34_batch_invariance_and_replay():
    base = dict(mu=0.03, sigma=0.25, lam=0.5, mu_j=-0.05, delta=0.15, model="merton",
                antithetic=True, barrier=paths.BarrierSpec(level=85.0, side="down"), seed=7)
    ref = paths.simulate_paths(100.0, 1.0, 50, 2_000, **base)
    for bs_ in (1000, 4096):
        alt = paths.simulate_paths(100.0, 1.0, 50, 2_000, batch_size=bs_, **base)
        assert_close(alt.paths, ref.paths, rtol=1e-15, atol=0.0)
        assert_close(alt.barrier.survival_weight, ref.barrier.survival_weight, rtol=1e-15, atol=0.0)
    assert ref.barrier.approximate and "bridge_approximate_with_jumps" in str(ref.diagnostics)
    # V3 wiring: GBM streams equal data.synthetic.gbm_paths
    from dlab.data.synthetic import gbm_paths
    a = paths.simulate_paths(100.0, 1.0, 12, 64, mu=0.05, sigma=0.2, seed=11)
    b = gbm_paths(100.0, 0.05, 0.2, 12, 1.0 / 12, 64, seed=11)
    assert_close(a.paths, b.paths, rtol=1e-15, atol=0.0)
    assert_close(a.times, b.times, rtol=1e-15, atol=0.0)


def test_golden_gv_me_01_04_generalized_bsm():
    g = GOLD["GV-ME-01-03b"].values
    hull = price_generalized(100.0, 100.0, math.exp(-0.05), 0.04).price
    assert_close(hull, g["gen_bsm_hull"], atol=1e-12 * 100.0)
    assert_close(hull, O.gen_bsm_erfc(100.0, 100.0, math.exp(-0.05), 0.04), atol=1e-12 * 100.0)
    times, dfs, knots, sigmas = (0.5, 1.0, 2.0), (0.98, 0.955, 0.90), (0.5, 1.0, 2.0), (0.25, 0.20,
                                                                                         0.22)
    curve, spec = DiscountCurve.from_discount_factors(times, dfs), VarianceSpec.piecewise(knots,
                                                                                          sigmas)
    carry = math.exp(-0.015 * 1.5)
    assert_close(O.curve_df_loglinear(1.5, times, dfs), g["curve_DF_1_5"], rtol=1e-14)
    assert_close(O.piecewise_total_variance(1.5, knots, sigmas), g["T_eff_1_5"], rtol=1e-14)
    call = price_generalized(100.0, 105.0, curve, spec, "call", carry, greeks=True, tau=1.5)
    put = price_generalized(100.0, 105.0, curve, spec, "put", carry, tau=1.5)
    assert_close(call.price, g["curve_call"], atol=1e-12 * 100.0)
    assert_close(put.price, g["curve_put"], atol=1e-12 * 100.0)
    assert_close(call.price - put.price, 100.0 * carry - 105.0 * g["curve_DF_1_5"],
                 atol=1e-12 * 105.0)
    gg = g["greeks"]
    ex = call.greeks.extras
    for key, val in (("dV_dDF", gg["dV_dDF"]), ("dV_dTeff", gg["dV_dTeff"]),
                     ("dV_dcarry", gg["dV_dcarry"])):
        assert_close(ex[key], val, rtol=1e-10, label=key)
    for key in ("vega", "rho", "theta", "delta", "gamma"):
        assert_close(getattr(call.greeks, key), gg[key], rtol=1e-10, label=key)
    assert call.diagnostics["theta_convention"] == "flat_equivalent_constant_zero_rate_roll"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        t0 = price_generalized(100.0, 105.0, g["curve_DF_1_5"], 0.0, "call", carry)
    assert_close(t0.price, g["T_eff0_call"], rtol=1e-12)
    esc = price_generalized(150.0, 100.0, math.exp(-0.05), 0.09, "call",
                            (150.0 - GOLD["GV-ME-15-19"].values["me06_pv"]) / 150.0)
    assert_close(esc.price, g["escrow_link"], rtol=1e-10)
    for (S, K, T, r, s), want in ((k, v) for k, v in GOLD["GV-ME-04"].values.items()
                                  if isinstance(k, tuple)):
        val = price_generalized(S, K, math.exp(-r * T), s * s * T, tau=T).price
        ref = O.call_tail_reference(S, K, T, r, s)
        d1 = abs(math.log(S * math.exp(r * T) / K) / (s * math.sqrt(T)) + 0.5 * s * math.sqrt(T))
        tol = 64 * EPS * max(1.0, d1 / (s * math.sqrt(T)))
        assert abs(val / ref - 1.0) <= tol, (S, K, T, r, s, val, ref)
        assert_close(ref, want, rtol=1e-9)


def test_golden_gv_me_05_09_perpetuals_and_derived_greeks():
    g5 = GOLD["GV-ME-05,05b"].values
    res = perpetuals.perpetual_american_put(100.0, 100.0, 0.05, 0.3, greeks=True)
    assert_close(res.price, g5["G"], rtol=1e-12)
    assert_close(res.diagnostics["exercise_boundary"], g5["C_star"], rtol=1e-12)
    assert_close(res.diagnostics["gamma_exponent"], g5["gamma"], rtol=1e-14)
    cstar = g5["C_star"]
    assert_close(perpetuals.perpetual_american_put(cstar, 100.0, 0.05, 0.3).price, 100.0 - cstar,
                 atol=1e-12 * 100.0)
    assert_close(perpetuals.perpetual_american_put(100.0, 100.0, 0.05, 0.01).price,
                 g5["sigma1pct_G100"], rtol=1e-12)
    assert_close(perpetuals.perpetual_american_put(110.0, 100.0, 0.05, 0.01).price,
                 g5["sigma1pct_G110"], rtol=1e-10)
    assert_close(perpetuals.perpetual_american_put(100.0, 100.0, 1e-6, 0.3).price,
                 g5["r1e-6_G100"], rtol=1e-12)
    dg = GOLD["Derived Greeks"].values
    for key in ("delta", "gamma", "vega", "rho"):
        assert_close(getattr(res.greeks, key), dg["eq52"][key], rtol=1e-10, label=f"eq52 {key}")
    assert_close(res.greeks.theta, 0.0, atol=1e-300)               # Eq. 52: theta = 0 exactly
    g6 = GOLD["GV-ME-06"].values
    for q, key in ((0.0, "q0"), (0.02, "q2"), (0.05, "q5")):
        assert_close(perpetuals.perpetual_exponent(0.05, q, 0.3), g6[key]["root"], rtol=1e-12)
        assert_close(perpetuals.perpetual_american_put_q(100.0, 100.0, 0.05, 0.3, q).price,
                     g6[key]["value"], rtol=1e-12)
    qg = perpetuals.perpetual_american_put_q(100.0, 100.0, 0.05, 0.3, 0.02, greeks=True).greeks
    for key in ("delta", "gamma", "vega", "rho", "epsilon"):
        assert_close(getattr(qg, key), dg["q_put_q2"][key], rtol=1e-10, label=f"q-put {key}")
    g7 = GOLD["GV-ME-07-09"].values
    S = np.array(sorted(g7["W"]))
    W = perpetuals.perpetual_call_constant_dividend(S, 100.0, 0.05, 0.3, 3.0).price
    assert_close(W, [g7["W"][x] for x in S], rtol=2e-12, atol=0.0)
    assert_close(W, [O.eq46_reference(x, 0.05, 0.3, 3.0) for x in S], rtol=2e-12, atol=0.0)
    assert_close(perpetuals.perpetual_call_constant_dividend(400.0, 100.0, 0.05, 0.3, 3.0).price
                 - 340.0, g7["W400_minus_340"], rtol=1e-10)
    assert_close(perpetuals.perpetual_call_constant_dividend(100.0, 100.0, 0.05, 0.3, 1e-3).price,
                 g7["W_d1e-3"], rtol=1e-10)
    eg = perpetuals.perpetual_call_constant_dividend(100.0, 100.0, 0.05, 0.3, 3.0,
                                                     greeks=True).greeks
    assert_close(eg.delta, dg["eq46"]["delta_100"], rtol=1e-10)
    assert_close(eg.gamma, dg["eq46"]["gamma_100"], rtol=1e-10)


def test_golden_gv_me_10_13_barriers():
    g = GOLD["GV-ME-10-13"].values
    for key, want in g["eq55"].items():
        S, K, tau, r, s, b, eta = key
        assert_close(barriers.down_and_out_call(S, K, tau, r, s, b=b, eta=eta).price, want,
                     rtol=1e-10, label=str(key))
    assert_close(barriers.down_and_out_call(100.0, 100.0, 1.0, 0.05, 0.3, b=0.9).price,
                 O.doc_reiner_rubinstein(100.0, 100.0, 90.0, 1.0, 0.05, 0.0, 0.3), rtol=1e-10)
    assert_close(barriers.down_and_out_call(105.0, 100.0, 1e-8, 0.05, 0.3, b=0.9).price,
                 g["tau1e-8"], rtol=1e-12)
    for (b, S), want in g["eq57"].items():
        f = barriers.perpetual_down_and_out_call(S, 100.0, 0.05, 0.3, b=b).price
        assert_close(f, want, rtol=1e-12, label=f"Eq. 57 b {b} S {S}")
        assert f >= S - b * 100.0 - 1e-12 * S
    # Eq. 55 -> Eq. 57 at r tau >= 30 (ME-04 clarification): gap <= K e^{-r tau} + 1e-12 S
    for S in (75.0, 100.0, 200.0):
        gap = abs(barriers.down_and_out_call(S, 100.0, 600.0, 0.05, 0.3, b=0.7).price
                  - barriers.perpetual_down_and_out_call(S, 100.0, 0.05, 0.3, b=0.7).price)
        assert gap <= 100.0 * math.exp(-0.05 * 600.0) + 1e-12 * S


def test_golden_gv_me_20_and_fdm_auto_grid_boundary_diagnostics():
    """GV-ME-20: CRR-5000 American put boundary vs the oracle Kim integral equation at the same
    tau, within one node spacing; the earliest resolvable step is 87 (tau 0.9826). FDM-auto
    (Measured, ME-02): the 100-y auto-grid put carries the auto_grid_long_maturity diagnostic with
    the pre-P5 price unchanged."""
    g = GOLD["GV-ME-20"].values
    res = binomial.price(100.0, 100.0, 1.0, 0.05, 0.3, 0.0, "put", style="american", steps=5000)
    assert_close(res.price, g["crr5000"]["price"], rtol=1e-10)
    bav = res.diagnostics["boundary_at_valuation"]
    assert bav["step"] == g["crr5000"]["earliest_step"]
    assert_close(bav["tau"], g["crr5000"]["earliest_tau"], rtol=1e-12)
    assert_close(bav["S_star"], g["crr5000"]["earliest_S_star"], rtol=1e-10)
    assert abs(bav["S_star"] - g["kim_N1000"][0.9826]) <= 0.6
    curve = res.diagnostics["exercise_boundary_curve"]
    for tau_target in (0.5, 0.1):
        i = int(np.argmin(np.abs(np.asarray(curve["tau"]) - tau_target)))
        assert abs(curve["S_star"][i] - g["kim_N2000"][tau_target]) <= curve["node_spacing"][i]
    f = GOLD["FDM-auto"].values
    fdm = finite_difference.price(100.0, 100.0, 100.0, 0.05, 0.3, 0.0, "put", style="american")
    assert_close(fdm.price, f["am_put_100y_auto"], rtol=1e-12)
    assert fdm.diagnostics.get("auto_grid_long_maturity") is True
    assert any("auto_grid_long_maturity" in w for w in fdm.diagnostics["warnings"])
    inside = finite_difference.price(100.0, 100.0, 1.0, 0.05, 0.3, 0.0, "put", style="american")
    assert not inside.diagnostics.get("auto_grid_long_maturity", False)
    # no early exercise inside the ME-26 gate: no curve, the gate note
    gated = binomial.price(100.0, 100.0, 1.0, 0.0, 0.3, 0.0, "put", style="american", steps=501)
    assert gated.diagnostics["boundary_at_valuation"] is None
    assert "ME-26" in gated.diagnostics["boundary_note"]


def test_golden_gv_me_21_25_brackets_ms28_b9_gates():
    g = GOLD["GV-ME-21-25"].values
    (key, v), = [(k, v) for k, v in g["me09"].items() if k[3] == 0.01]
    S, K, T, r, q, s = key
    assert v["G"] > v["spec_upper"]                       # the undivided bracket is violated
    assert v["lower"] <= v["G"] <= v["adjusted_upper"]
    assert_close(v["adjusted_upper"], v["F"] - S * math.exp(-q * T) + K, rtol=1e-12)
    rep = D.check_chain(S, [np.array([K])], [T], [np.array([v["F"]])], [np.array([v["G"]])],
                        r=r, q=q, style="american", measure="Q")
    assert not [f for f in rep.findings if f.check_id == "B16.american_bracket"], rep.findings
    ms = g["ms28"]
    assert_close(O.bs(100.0, 200.0, 5.0, -0.05, 0.8, 0.0, "put"), ms["eu_put"], rtol=1e-12)
    assert_close(O.bs(100.0, 50.0, 5.0, 0.05, 0.2, -0.10, "call"), ms["eu_call"], rtol=1e-12)
    b9 = g["b9"]
    assert_close(O.bs(100.0, 100.0, 100.0, 0.05, 0.3), b9[(0.0, 100.0)], rtol=1e-12)
    assert_close(O.bs(100.0, 100.0, 1000.0, 0.05, 0.3), b9[(0.0, 1000.0)], rtol=1e-12)
    zs = GOLD["GV-ME-26-28"].values
    assert_close(stats.norm.ppf(1 - 0.01 / 200), zs["z_m100_a01"], rtol=1e-12)
    assert_close(stats.norm.ppf(1 - 0.05 / 200), zs["z_m100_a05"], rtol=1e-12)


def test_golden_bs_structural():
    g = GOLD["BS-structural"].values
    res = ST.structural_value(100.0, 80.0, 5.0, 0.05, 0.25, greeks=True)
    b = g["base"]
    for key in ("equity", "debt", "default_discount", "credit_spread", "riskless_debt"):
        assert_close(getattr(res, key), b[key], rtol=1e-12, label=key)
    gr = res.greeks
    assert_close(gr["dE_dV"], b["N_d1"], rtol=1e-10)
    assert_close(gr["dD_dV"], b["N_minus_d1"], rtol=1e-10)
    assert_close(gr["dD_dF"], b["dD_dF"], rtol=1e-10)
    assert_close(gr["q_default"], b["q_default"], rtol=1e-10)
    assert_close(gr["elasticity_D_F"], b["elasticity_F"], rtol=1e-10)
    tiny = ST.structural_value(100.0, 50.0, 1.0, 0.05, 0.12)
    assert_close(tiny.default_discount, g["tiny_spread"]["put"], rtol=1e-9)
    assert_close(tiny.credit_spread, g["tiny_spread"]["spread"], rtol=1e-9)
    for V, want in g["insolvent_spread"].items():
        ins = ST.structural_value(V, 80.0, 5.0, 0.05, 0.25)
        assert_close(ins.credit_spread, want, rtol=1e-12, label=f"insolvent V {V}")
        assert_close(ins.credit_spread, O.structural(V, 80.0, 5.0, 0.05, 0.25)["credit_spread"],
                     rtol=1e-12)
        assert_close(ins.debt / V, 1.0, rtol=1e-12)


def test_golden_bs_figure1_and_hedging_illustration():
    from dlab.viz import bs1973 as VB
    g = GOLD["BS-figure"].values
    S = np.array(g["S"])
    fig = VB.bs73_figure1_data(S=S)
    for j, T in enumerate((1.5, 0.75, 0.25)):
        assert_close(fig.call[j], g[T], rtol=1e-10, atol=1e-14, label=f"Figure 1 T {T}")
        assert_close(fig.call[j], O.bs(S, 20.0, T, 0.05, 0.3), rtol=1e-10, atol=1e-14)
    assert_close(fig.tighter_offsets, g["tighter_offsets"], rtol=1e-10)
    assert fig.measure == "Q"
    h = GOLD["BS-hedge"].values
    ill = VB.bs73_hedging_illustration()
    assert_close(ill.sigma, h["sigma"], rtol=1e-10)
    assert_close(ill.call, h["C"], rtol=1e-10)
    assert_close(ill.gamma, h["gamma"], rtol=1e-10)
    assert_close(ill.equity, h["equity"], rtol=1e-10)
    moves = (5.0, -5.0, 1.0, -1.0)
    assert_close(ill.instantaneous_pnl, [h["instantaneous"][m] for m in moves], rtol=1e-10)
    assert_close(ill.remainder, [h["remainder"][m] for m in moves], rtol=1e-10)
    dts = sorted(h["one_sd"], reverse=True)
    assert_close(ill.one_sd_up, [h["one_sd"][d][0] for d in dts], rtol=1e-10)
    assert_close(ill.one_sd_down, [h["one_sd"][d][1] for d in dts], rtol=1e-10)
    assert np.all(np.asarray(ill.instantaneous_pnl) < 0.0)
    # the normative one-sd definition (contract §10, C8), recomputed at runtime by the oracle
    orc = O.bs73_illustration()["one_sd"]
    assert_close(ill.one_sd_mean, [orc[d]["mean"] for d in dts], rtol=1e-10)
    assert_close(ill.one_sd_up, [orc[d]["up"] for d in dts], rtol=1e-10)
    ratio = np.abs(np.asarray(ill.one_sd_mean)) / np.maximum(np.abs(ill.one_sd_up),
                                                             np.abs(ill.one_sd_down))
    assert np.all(np.diff(ratio) < 0.0)                    # |mean|/max|leg| decreases as dt -> 0


def test_golden_bsm_sigma0_defect_fixed():
    g = GOLD["bsm defect"].values
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = bsm.price(1e-12, 1e6, 1.0, 0.03, 0.0, 0.0, "put").price
        b = bsm.price(1e-300, 80.0, 1.0, 0.03, 0.0, 0.0, "put").price
    assert_close(a, g["put_1e-12_1e6"], rtol=1e-15)
    assert_close(b, g["put_1e-300_80"], rtol=1e-15)
