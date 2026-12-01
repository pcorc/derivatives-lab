"""Phase 2 engine contract for Monte Carlo, Merton, Heston, ``dlab.price``, ``Market`` and ``Option``.

Owner decisions and lead defaults (Phase 2 interface contract §0, §1, §9):
  R1        return shapes: every numeric input 0-d -> Python floats (price, stderr, every Greek,
            per-cell extras, Monte Carlo Greek SEs); any input with ndim >= 1 -> ndarrays of the
            broadcast shape (a shape-(1,) strike stays shape (1,); a 2-D strike keeps its shape).
  R2        Dirac gamma cells are NaN plus a diagnostics warning (Heston T = 0 at S = K; Merton
            sigma = 0 with a zero-variance leg exactly at its forward kink; delegated
            black_scholes limits in Monte Carlo / Merton).
  R3        default seed ``DEFAULT_SEED`` (= 0) for every stochastic function; explicit ``None``
            draws entropy that is recorded and replays; a Generator is recorded as "generator".
  D-inf     +/-inf in S, K, T, r, q, sigma, model parameters and path / step counts raises a
            ValueError naming the argument; NaN still propagates without raising or warning.
  D-measure ``PricingResult.measure`` / ``model_id`` per engine; legacy diagnostics keys kept.
  Heston    ``GreekVector.vega_kind == "sqrt_v0"`` (diagnostics["vega_kind"] kept).

Golden values are structural (types, shapes, labels, raised errors) or come from the engines'
own raveled-strike calls and closed-form limits, never from a number produced by the code under
test for the same cell.
"""
from __future__ import annotations

import inspect
import math
import warnings

import numpy as np
import pytest

import dlab
from dlab import Market, Option
from dlab._util.rng import DEFAULT_SEED
from dlab.core.result import GREEK_FIELDS
from dlab.models import heston, merton
from dlab.models import monte_carlo as mc
from dlab.tests._helpers import assert_close

S0, T0, R0, Q0, SIG0 = 100.0, 0.5, 0.03, 0.01, 0.2
JUMPS = dict(lam=0.5, mu_j=-0.1, delta=0.15)
HP = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)

# engine -> (callable(K, **overrides), measure, model_id, diagnostics["model"], has_stderr,
#            has_greeks)
ENGINES = {
    "mc": (lambda K, **o: mc.price(**{**dict(S=S0, K=K, T=T0, r=R0, sigma=SIG0, q=Q0,
                                             right="call", n_paths=2000, greeks=True), **o}),
           "Q", "monte_carlo", "monte_carlo", True, True),
    "mc_crn_put": (lambda K, **o: mc.price(**{**dict(S=S0, K=K, T=T0, r=R0, sigma=SIG0, q=Q0,
                                                     right="put", n_paths=2000, greeks=True,
                                                     antithetic=False, gamma_method="crn_fd"),
                                              **o}),
                   "Q", "monte_carlo", "monte_carlo", True, True),
    "asian": (lambda K, **o: mc.asian_price(**{**dict(S=S0, K=K, T=T0, r=R0, sigma=SIG0, q=Q0,
                                                      right="call", n_fixings=4, n_paths=2000),
                                               **o}),
              "Q", "monte_carlo:asian", "monte_carlo_asian", True, False),
    "asian_geo": (lambda K, **o: mc.asian_price(**{**dict(S=S0, K=K, T=T0, r=R0, sigma=SIG0,
                                                          q=Q0, right="put", n_fixings=4,
                                                          n_paths=2000, average="geometric"),
                                                   **o}),
                  "Q", "monte_carlo:asian", "monte_carlo_asian", True, False),
    "merton": (lambda K, **o: merton.price(**{**dict(S=S0, K=K, T=T0, r=R0, sigma=SIG0, q=Q0,
                                                     right="put", greeks=True, **JUMPS), **o}),
               "Q-model:merton", "merton", "merton_jump", False, True),
    "merton_mc": (lambda K, **o: merton.price_mc(**{**dict(S=S0, K=K, T=T0, r=R0, sigma=SIG0,
                                                           q=Q0, right="call", n_paths=2000,
                                                           **JUMPS), **o}),
                  "Q-model:merton", "merton_mc", "merton_jump_mc", True, False),
    "heston": (lambda K, **o: heston.price(**{**dict(S=S0, K=K, T=T0, r=R0, q=Q0, right="call",
                                                     greeks=True, **HP), **o}),
               "Q-model:heston", "heston", "heston_cf", False, True),
    "heston_mc": (lambda K, **o: heston.price_mc(**{**dict(S=S0, K=K, T=T0, r=R0, q=Q0,
                                                           right="put", n_paths=2000, n_steps=8,
                                                           **HP), **o}),
                  "Q-model:heston", "heston_mc", "heston_mc", True, False),
}

# branches that do not simulate / integrate: (engine, overrides)
BRANCHES = [
    ("mc", dict(sigma=0.0)), ("mc", dict(T=0.0)), ("mc", dict(S=0.0)), ("mc", dict(r=np.nan)),
    ("asian", dict(sigma=0.0)), ("asian", dict(T=0.0)), ("asian", dict(q=np.nan)),
    ("merton", dict(lam=0.0)), ("merton", dict(T=0.0)), ("merton", dict(sigma=np.nan)),
    ("merton", dict(lam=1e12, mu_j=0.0, delta=0.01)), ("merton", dict(mu_j=710.0)),
    ("merton", dict(sigma=0.0)),
    ("merton_mc", dict(T=np.nan)), ("merton_mc", dict(mu_j=710.0)),
    ("heston", dict(T=0.0)), ("heston", dict(S=0.0)), ("heston", dict(xi=0.0)),
    ("heston", dict(u_max=200.0)), ("heston", dict(v0=np.nan)), ("heston", dict(S=0.0, right="put")),
    ("heston_mc", dict(S=np.nan)),
]

GREEK_SE_ENGINES = ("mc", "mc_crn_put")


def _call(engine, K, **o):
    return ENGINES[engine][0](K, **o)


def _greek_values(res) -> dict:
    """Every numeric Greek field that is set, plus extras and the Monte Carlo Greek SEs."""
    out = {}
    if res.greeks is not None:
        out.update({f: getattr(res.greeks, f) for f in GREEK_FIELDS
                    if getattr(res.greeks, f) is not None})
        out.update({f"extras.{k}": v for k, v in res.greeks.extras.items()})
    for g, v in res.diagnostics.get("greeks_stderr", {}).items():
        out[f"se.{g}"] = v
    return out


def _all_values(res) -> dict:
    out = {"price": res.price}
    if res.stderr is not None:
        out["stderr"] = res.stderr
    out.update(_greek_values(res))
    return out


# =============================================================================================
# R1: return shapes
# =============================================================================================

@pytest.mark.parametrize("K", [100.0, np.float64(100.0), np.array(100.0)],
                         ids=["float", "np.float64", "0-d array"])
@pytest.mark.parametrize("engine", list(ENGINES))
def test_r1_scalar_inputs_give_python_floats(engine, K):
    res = _call(engine, K)
    _, _, _, _, has_se, has_greeks = ENGINES[engine]
    assert (res.stderr is not None) == has_se
    assert (res.greeks is not None) == has_greeks
    for name, v in _all_values(res).items():
        assert type(v) is float, f"{engine}: {name} is {type(v).__name__}"
    if engine in GREEK_SE_ENGINES:
        assert set(res.diagnostics["greeks_stderr"]) == {"delta", "gamma", "vega", "theta", "rho"}


@pytest.mark.parametrize("engine", list(ENGINES))
def test_r1_shape_one_strike_stays_an_array(engine):
    """A shape-(1,) strike is array input: no collapse to float (Phase 1 collapsed it)."""
    res = _call(engine, np.array([100.0]))
    for name, v in _all_values(res).items():
        assert isinstance(v, np.ndarray) and v.shape == (1,) and v.dtype == np.float64, \
            f"{engine}: {name} = {v!r}"


@pytest.mark.parametrize("engine", list(ENGINES))
def test_r1_two_dimensional_strike_keeps_its_shape_and_values(engine):
    """A (2, 3) strike array gives (2, 3) outputs equal to the raveled-strike call (the engines
    simulate / integrate independently of K, so the cells are the same numbers)."""
    K2 = np.array([[90.0, 100.0, 110.0], [95.0, 105.0, 120.0]])
    res2 = _call(engine, K2)
    res1 = _call(engine, K2.ravel())
    v2, v1 = _all_values(res2), _all_values(res1)
    assert set(v2) == set(v1)
    for name in v2:
        assert np.shape(v2[name]) == (2, 3), f"{engine}: {name} shape {np.shape(v2[name])}"
        assert_close(v2[name], np.reshape(v1[name], (2, 3)), atol=1e-12, rtol=1e-12,
                     label=f"{engine}: {name}")


@pytest.mark.parametrize("engine, over", BRANCHES,
                         ids=[f"{e}-{'-'.join(f'{k}={v}' for k, v in o.items())}"
                              for e, o in BRANCHES])
def test_r1_holds_on_every_branch(engine, over):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        scalar = _call(engine, 100.0, **over)
        one = _call(engine, np.array([100.0]), **over)
        many = _call(engine, np.array([90.0, 100.0, 110.0]), **over)
    for name, v in _all_values(scalar).items():
        assert type(v) is float, f"{engine} {over}: {name} is {type(v).__name__}"
    for res, shape in ((one, (1,)), (many, (3,))):
        for name, v in _all_values(res).items():
            assert isinstance(v, np.ndarray) and v.shape == shape, \
                f"{engine} {over}: {name} = {v!r}"


def test_r1_geometric_asian_closed_form():
    f = lambda K: mc.geometric_asian_closed_form(S0, K, T0, R0, SIG0, Q0, "call", n_fixings=4)
    assert type(f(100.0)) is float
    assert type(f(np.array(100.0))) is float
    one = f(np.array([100.0]))
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    two = f(np.array([[90.0], [110.0]]))
    assert isinstance(two, np.ndarray) and two.shape == (2, 1)
    assert_close(two.ravel(), f(np.array([90.0, 110.0])), rtol=1e-14, atol=1e-14)


def test_r1_monte_carlo_cv_beta_follows_the_strike():
    assert type(_call("mc", 100.0).diagnostics["cv_beta"]) is float
    beta = _call("mc", np.array([100.0])).diagnostics["cv_beta"]
    assert isinstance(beta, np.ndarray) and beta.shape == (1,)


# =============================================================================================
# D-measure
# =============================================================================================

@pytest.mark.parametrize("engine", list(ENGINES))
def test_measure_and_model_id(engine):
    _, measure, model_id, diag_model, _, _ = ENGINES[engine]
    res = _call(engine, np.array([95.0, 105.0]))
    assert res.measure == measure
    assert res.model_id == model_id
    assert res.diagnostics["model"] == diag_model          # legacy key kept
    if "measure" in res.diagnostics:
        assert res.diagnostics["measure"] == res.measure


@pytest.mark.parametrize("engine, over", BRANCHES,
                         ids=[f"{e}-{'-'.join(f'{k}={v}' for k, v in o.items())}"
                              for e, o in BRANCHES])
def test_measure_and_model_id_on_every_branch(engine, over):
    """Including Merton's lam = 0 / T = 0 delegation to black_scholes: the result is still
    labelled as Merton's, and no delegated diagnostics['measure'] contradicts the field."""
    _, measure, model_id, diag_model, _, _ = ENGINES[engine]
    res = _call(engine, 100.0, **over)
    assert (res.measure, res.model_id) == (measure, model_id)
    assert res.diagnostics["model"] == diag_model
    if "measure" in res.diagnostics:
        assert res.diagnostics["measure"] == res.measure


@pytest.mark.parametrize("model, kw, measure, model_id", [
    ("monte_carlo", dict(n_paths=2000), "Q", "monte_carlo"),
    ("merton", JUMPS, "Q-model:merton", "merton"),
    ("heston", HP, "Q-model:heston", "heston"),
])
def test_api_carries_measure_and_model_id(model, kw, measure, model_id):
    res = dlab.price(Option("call", 100.0, 0.5), Market(spot=100.0, rate=0.03, sigma=0.2),
                     model=model, **kw)
    assert (res.measure, res.model_id) == (measure, model_id)


# =============================================================================================
# R3: seeds
# =============================================================================================

SEEDED = {
    "mc": "mc", "asian": "asian", "merton_mc": "merton_mc", "heston_mc": "heston_mc",
}
_SEEDED_FUNCS = {"mc": mc.price, "asian": mc.asian_price, "merton_mc": merton.price_mc,
                 "heston_mc": heston.price_mc}


@pytest.mark.parametrize("engine", list(SEEDED))
def test_r3_signature_default_seed_and_argument_order(engine):
    sig = inspect.signature(_SEEDED_FUNCS[engine])
    assert sig.parameters["seed"].default == DEFAULT_SEED == 0
    names = list(sig.parameters)
    expected_head = {
        "mc": ["S", "K", "T", "r", "sigma", "q", "right", "n_paths", "antithetic",
               "control_variate", "seed", "greeks", "gamma_method",
               "cv_beta"],   # appended at the end in the fix round (E4); order unchanged
        "asian": ["S", "K", "T", "r", "sigma", "q", "right", "average", "n_fixings", "n_paths",
                  "antithetic", "control_variate", "seed"],
        "merton_mc": ["S", "K", "T", "r", "sigma", "q", "right", "lam", "mu_j", "delta",
                      "n_paths", "seed"],
        "heston_mc": ["S", "K", "T", "r", "q", "right", "kappa", "theta", "xi", "rho", "v0",
                      "n_paths", "n_steps", "seed",
                      "scheme", "martingale_correction"],   # M04: appended keyword-only (QE scheme)
    }[engine]
    assert names == expected_head


@pytest.mark.parametrize("engine", list(SEEDED))
def test_r3_default_seed_is_reproducible_and_recorded(engine):
    K = np.array([95.0, 105.0])
    a, b = _call(engine, K), _call(engine, K)
    c = _call(engine, K, seed=0)
    assert_close(a.price, b.price, rtol=1e-15, atol=1e-15, label="default twice")
    assert_close(a.price, c.price, rtol=1e-15, atol=1e-15, label="default == seed=0")
    assert a.diagnostics["seed"] == 0 and type(a.diagnostics["seed"]) is int
    assert a.diagnostics["seed_drawn"] is False
    d = _call(engine, K, seed=7)
    assert d.diagnostics["seed"] == 7 and d.diagnostics["seed_drawn"] is False
    assert not np.allclose(d.price, a.price, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("engine", list(SEEDED))
def test_r3_explicit_none_draws_recorded_replayable_entropy(engine):
    K = np.array([95.0, 105.0])
    a, b = _call(engine, K, seed=None), _call(engine, K, seed=None)
    for res in (a, b):
        assert res.diagnostics["seed_drawn"] is True
        assert type(res.diagnostics["seed"]) is int and res.diagnostics["seed"] >= 0
    assert a.diagnostics["seed"] != b.diagnostics["seed"]
    replay = _call(engine, K, seed=a.diagnostics["seed"])
    assert replay.diagnostics["seed_drawn"] is False
    assert_close(replay.price, a.price, rtol=1e-15, atol=1e-15, label="replay")
    assert_close(replay.stderr, a.stderr, rtol=1e-15, atol=1e-15, label="replay se")


@pytest.mark.parametrize("engine", list(SEEDED))
def test_r3_generator_is_used_and_recorded(engine):
    K = np.array([95.0, 105.0])
    g = np.random.default_rng(5)
    res = _call(engine, K, seed=g)
    assert res.diagnostics["seed"] == "generator" and res.diagnostics["seed_drawn"] is False
    assert_close(res.price, _call(engine, K, seed=5).price, rtol=1e-15, atol=1e-15)
    # the caller's generator was advanced in place
    assert g.bit_generator.state != np.random.default_rng(5).bit_generator.state


@pytest.mark.parametrize("bad", [True, -1, 1.5, "1", np.array(3)])
@pytest.mark.parametrize("engine", list(SEEDED))
def test_r3_invalid_seed_raises(engine, bad):
    with pytest.raises(ValueError, match="seed must be"):
        _call(engine, 100.0, seed=bad)


@pytest.mark.parametrize("engine, over", [("mc", dict(sigma=0.0)), ("mc", dict(S=np.nan)),
                                          ("asian", dict(T=0.0)), ("merton_mc", dict(T=np.nan))])
def test_r3_seed_recorded_on_non_simulating_branches(engine, over):
    res = _call(engine, 100.0, **over)
    assert res.diagnostics["seed"] == 0 and res.diagnostics["seed_drawn"] is False
    res = _call(engine, 100.0, seed=None, **over)
    assert res.diagnostics["seed_drawn"] is True and type(res.diagnostics["seed"]) is int


def test_r3_api_monte_carlo_default_seed():
    opt, mkt = Option("call", 100.0, 1.0), Market(spot=100.0, rate=0.05, sigma=0.2)
    a = dlab.price(opt, mkt, model="monte_carlo", n_paths=2000)
    b = dlab.price(opt, mkt, model="monte_carlo", n_paths=2000, seed=0)
    assert_close(a.price, b.price, rtol=1e-15, atol=1e-15)
    assert a.diagnostics["seed"] == 0
    n = dlab.price(opt, mkt, model="monte_carlo", n_paths=2000, seed=None)
    assert n.diagnostics["seed_drawn"] is True
    replay = dlab.price(opt, mkt, model="monte_carlo", n_paths=2000, seed=n.diagnostics["seed"])
    assert_close(replay.price, n.price, rtol=1e-15, atol=1e-15)


# =============================================================================================
# D-inf
# =============================================================================================

_INF_FUNCS = {
    "mc": lambda **a: mc.price(**a, n_paths=1000),
    "asian": lambda **a: mc.asian_price(**a, n_paths=1000, n_fixings=4),
    "geo_cf": lambda **a: mc.geometric_asian_closed_form(**a, n_fixings=4),
    "merton": lambda **a: merton.price(**a, **JUMPS),
    "merton_mc": lambda **a: merton.price_mc(**a, **JUMPS, n_paths=1000),
    "heston": lambda **a: heston.price(**{k: v for k, v in a.items() if k != "sigma"}, **HP),
    "heston_mc": lambda **a: heston.price_mc(**{k: v for k, v in a.items() if k != "sigma"},
                                             **HP, n_paths=1000, n_steps=4),
}
_LABEL = {"r": "rate r", "q": "dividend yield q"}


@pytest.mark.parametrize("bad", [math.inf, -math.inf])
@pytest.mark.parametrize("name", ["r", "q"])
@pytest.mark.parametrize("fn", list(_INF_FUNCS))
def test_dinf_rate_and_yield(fn, name, bad):
    """Before: mc.price r=inf -> nan / 0.0 or a RuntimeWarning, heston r=inf -> nan, ..."""
    args = dict(S=S0, K=100.0, T=T0, r=R0, sigma=SIG0, q=Q0, right="call")
    args[name] = bad
    with pytest.raises(ValueError, match=rf"{_LABEL[name]} must be finite or NaN"):
        _INF_FUNCS[fn](**args)


_PARAMS = [("merton", p) for p in ("lam", "mu_j", "delta")] + \
          [("merton_mc", p) for p in ("lam", "mu_j", "delta")] + \
          [("heston", p) for p in HP] + [("heston_mc", p) for p in HP]


@pytest.mark.parametrize("bad", [math.inf, -math.inf])
@pytest.mark.parametrize("engine, param", _PARAMS)
def test_dinf_model_parameters(engine, param, bad):
    with pytest.raises(ValueError, match=rf"^{param} must be finite or NaN"):
        _call(engine, 100.0, **{param: bad})


@pytest.mark.parametrize("engine, param", _PARAMS)
def test_nan_model_parameter_propagates_without_raising(engine, param):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _call(engine, np.array([95.0, 105.0]), **{param: np.nan})
    for name, v in _all_values(res).items():
        assert np.all(np.isnan(v)), f"{engine} {param}=nan: {name} = {v!r}"


@pytest.mark.parametrize("engine", ["mc", "asian", "merton_mc", "heston_mc"])
@pytest.mark.parametrize("name", ["r", "q"])
def test_nan_rate_propagates_without_raising(engine, name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _call(engine, np.array([95.0, 105.0]), **{name: np.nan})
    for k, v in _all_values(res).items():
        assert np.all(np.isnan(v)), f"{engine} {name}=nan: {k} = {v!r}"


def _used_inputs(engine):
    names = ["S", "K", "T", "r", "q"]
    if engine.startswith("heston"):
        return names + ["kappa"]
    return names + ["sigma"] + (["lam"] if engine.startswith("merton") else [])


@pytest.mark.parametrize("engine, name", [(e, n) for e in ENGINES for n in _used_inputs(e)])
def test_none_or_text_input_raises_value_error_naming_it(engine, name):
    """conventions §5: None is not a missing-value marker (pass NaN). Before: TypeError from
    float(None) (scalars) or a silent NaN (np.asarray(None, float), strikes)."""
    for bad in (None, "abc"):
        with pytest.raises(ValueError, match=rf"{name}\b"):
            _call(engine, 100.0, **{name: bad}) if name != "K" else _call(engine, bad)


@pytest.mark.parametrize("bad", [math.inf, math.nan, 2.5, "1000", None, 1])
@pytest.mark.parametrize("engine", ["mc", "asian", "merton_mc", "heston_mc"])
def test_path_count_must_be_an_integer(engine, bad):
    """Before: merton.price_mc n_paths=inf -> OverflowError, nan -> numpy's 'cannot convert float
    NaN to integer', 2.5 silently ran 2 paths; heston.price_mc did not validate n_paths at all."""
    with pytest.raises(ValueError, match=r"n_paths must be an integer >= \d"):
        _call(engine, 100.0, n_paths=bad)


@pytest.mark.parametrize("bad", [math.inf, math.nan, 0, 2.5, "8", -3])
def test_heston_mc_step_count_must_be_an_integer(bad):
    """Before: n_steps=0 -> ZeroDivisionError, inf -> 'cannot convert float infinity to integer'
    style errors or a silent run."""
    with pytest.raises(ValueError, match=r"n_steps must be an integer >= 1"):
        _call("heston_mc", 100.0, n_steps=bad)


@pytest.mark.parametrize("bad", [math.inf, math.nan, "4"])
def test_asian_fixing_count_must_be_an_integer(bad):
    with pytest.raises(ValueError, match=r"n_fixings must be an integer >= 1"):
        _call("asian", 100.0, n_fixings=bad)


@pytest.mark.parametrize("kw, match", [
    (dict(u_max=math.inf), "u_max"), (dict(u_max=math.nan), "u_max"),
    (dict(n_nodes=math.inf), "n_nodes"), (dict(n_nodes=2.5), "n_nodes"),
    (dict(max_nodes=math.inf), "max_nodes"), (dict(quad_tol=math.nan), "quad_tol"),
])
def test_heston_quadrature_controls_reject_non_finite(kw, match):
    with pytest.raises(ValueError, match=match):
        _call("heston", 100.0, **kw)


@pytest.mark.parametrize("model, kw, param", [
    ("merton", JUMPS, "lam"), ("heston", HP, "kappa"), ("heston", HP, "v0"),
])
def test_dinf_through_api(model, kw, param):
    with pytest.raises(ValueError, match=rf"{param} must be finite or NaN"):
        dlab.price(Option("call", 100.0, 0.5), Market(spot=100.0, rate=0.03, sigma=0.2),
                   model=model, **{**kw, param: math.inf})


@pytest.mark.parametrize("kw, match", [
    (dict(spot=100.0, rate="abc"), r"Market\.rate must be"),
    (dict(spot=100.0, rate=0.05, div_yield=object()), r"Market\.div_yield must be"),
    (dict(spot=100.0, rate=None), r"Market\.rate must"),
    (dict(spot=100.0, rate=0.05, sigma=-math.inf), r"invalid Market: volatility sigma must be "
                                                   r"finite"),
])
def test_market_rejects_non_numeric_and_infinite_fields(kw, match):
    """Before: Market(rate='abc') raised numpy's raw 'could not convert string to float';
    rate=None became NaN and raised 'Market.rate must be finite ... got None'."""
    with pytest.raises(ValueError, match=match):
        Market(**kw)


def test_market_forward_rejects_non_numeric_T():
    with pytest.raises(ValueError, match="time to expiry T must be numeric"):
        Market(spot=100.0, rate=0.05).forward("abc")


@pytest.mark.parametrize("kw, match", [
    (dict(multiplier=math.inf), "multiplier must be a finite positive scalar"),
    (dict(multiplier="abc"), "multiplier must be a finite positive scalar"),
    (dict(strike=-math.inf), "invalid Option: strike: strike K must be finite"),
    (dict(expiry="x"), "invalid Option: expiry: time to expiry T must be numeric"),
])
def test_option_rejects_non_numeric_and_infinite_fields(kw, match):
    base = dict(right="call", strike=100.0, expiry=1.0)
    with pytest.raises(ValueError, match=match):
        Option(**{**base, **kw})


# =============================================================================================
# Heston vega_kind; Merton / MC vega_kind
# =============================================================================================

@pytest.mark.parametrize("over", [dict(), dict(T=0.0), dict(S=0.0), dict(xi=0.0),
                                  dict(u_max=200.0), dict(v0=np.nan), dict(S=0.0, right="put")])
def test_heston_greekvector_vega_kind_is_sqrt_v0(over):
    res = _call("heston", np.array([95.0, 105.0]), **over)
    assert res.greeks.vega_kind == "sqrt_v0"
    assert res.diagnostics["vega_kind"] == "sqrt_v0"


@pytest.mark.parametrize("engine, over", [("mc", {}), ("mc", dict(T=0.0)), ("merton", {}),
                                          ("merton", dict(lam=0.0))])
def test_lognormal_engines_vega_kind_is_sigma(engine, over):
    assert _call(engine, 100.0, **over).greeks.vega_kind == "sigma"


def test_api_heston_vega_kind():
    res = dlab.price(Option("put", 100.0, 0.5), Market(spot=100.0, rate=0.03), model="heston",
                     greeks=True, **HP)
    assert res.greeks.vega_kind == "sqrt_v0"


# =============================================================================================
# R2: Dirac gamma cells
# =============================================================================================

def test_r2_heston_expiry_gamma_at_the_strike_is_nan_with_warning():
    """Before: gamma 0 at T = 0, S = K (a Dirac mass), no warning."""
    K = np.array([90.0, 100.0, 110.0])
    for right, w in (("call", 1.0), ("put", -1.0)):
        res = _call("heston", K, T=0.0, right=right)
        g = res.greeks
        assert_close(res.price, np.maximum(w * (S0 - K), 0.0), atol=1e-15)
        assert_close(g.delta, w * np.array([[1.0, 0.5, 0.0], [0.0, 0.5, 1.0]][right == "put"]),
                     atol=1e-15)
        assert g.gamma[0] == 0.0 and g.gamma[2] == 0.0 and np.isnan(g.gamma[1])
        assert_close(g.vega, 0.0, atol=1e-300)
        assert any("gamma" in s and "Dirac" in s for s in res.diagnostics["warnings"])
    off = _call("heston", np.array([90.0, 110.0]), T=0.0)
    assert not any("Dirac" in s for s in off.diagnostics["warnings"])
    assert_close(off.greeks.gamma, 0.0, atol=1e-300)


def test_r2_merton_sigma_zero_leg_at_its_forward_kink():
    """sigma = 0 with lam > 0: the no-jump leg (k = 0, weight P'_0 = e^{-lam' T}) is
    deterministic. Where it sits exactly at its forward kink (here m = 1 exactly and r = q, so
    x_0 = ln(S/K) = 0 at K = S) gamma is a Dirac mass: NaN plus a warning (R2). Vega there is the
    one-sided sigma -> 0+ limit P'_0 S e^{-qT} sqrt(T) phi(0) (before: 0)."""
    dlt = 0.2
    jumps = dict(lam=0.5, mu_j=-0.5 * dlt**2, delta=dlt)
    assert merton.m_from_mu_j(jumps["mu_j"], dlt) == 1.0
    K = np.array([90.0, 100.0, 110.0])
    kw = dict(S=S0, T=1.0, r=0.03, q=0.03, right="call", greeks=True, **jumps)
    res = merton.price(K=K, sigma=0.0, **kw)
    g = res.greeks
    assert np.isnan(g.gamma[1]) and np.all(np.isfinite(g.gamma[[0, 2]]))
    assert any("gamma" in s and "Dirac" in s for s in res.diagnostics["warnings"])
    p0 = math.exp(-jumps["lam"] * 1.0)                    # m = 1: lam' = lam
    vega_limit = p0 * S0 * math.exp(-0.03) * 1.0 / math.sqrt(2.0 * math.pi)
    tiny = merton.price(K=K, sigma=1e-9, **kw).greeks
    assert_close(g.vega[1], vega_limit, rtol=1e-6, label="vega one-sided limit at the kink")
    # off the kink vega is O(sigma S) (the jump legs' d sigma_k / d sigma = sigma / sigma_k)
    assert_close(g.vega, tiny.vega, rtol=1e-6, atol=1e-6, label="vega continuous at sigma = 0+")
    assert_close(g.delta, tiny.delta, rtol=1e-6, atol=1e-9, label="delta continuous")
    assert_close(g.gamma[[0, 2]], tiny.gamma[[0, 2]], rtol=1e-6, atol=1e-9,
                 label="gamma continuous off the kink")
    # off the kink (r != q) no leg is at its kink: everything finite, no warning
    off = merton.price(K=K, sigma=0.0, **{**kw, "q": 0.01})
    assert np.all(np.isfinite(off.greeks.gamma))
    assert not any("Dirac" in s for s in off.diagnostics.get("warnings", []))


@pytest.mark.parametrize("engine", ["mc", "merton"])
def test_r2_delegated_expiry_gamma_at_the_strike_is_nan(engine):
    """MC (S_T deterministic at T = 0) and Merton (T = 0 payoff) return black_scholes's
    limits: gamma NaN at S = K (R2, was 0), 0 off the strike; MC's gamma SE is NaN there too."""
    res = _call(engine, np.array([90.0, 100.0, 110.0]), T=0.0)
    g = res.greeks.gamma
    assert np.isnan(g[1]) and g[0] == 0.0 and g[2] == 0.0
    assert any("gamma" in s for s in res.diagnostics.get("warnings", []))
    if engine == "mc":
        se = res.diagnostics["greeks_stderr"]["gamma"]
        assert np.isnan(se[1]) and se[0] == 0.0


def test_r2_mc_sigma_zero_forward_kink_gamma_is_nan():
    """sigma = 0 at a true forward kink (S e^{-qT} == K e^{-rT} with r == q): R2 NaN gamma."""
    res = mc.price(S0, np.array([90.0, 100.0]), 1.0, 0.02, 0.0, 0.02, "call", greeks=True)
    assert np.isnan(res.greeks.gamma[1]) and res.greeks.gamma[0] == 0.0


# =============================================================================================
# dlab.price R1 for every model
# =============================================================================================

_API_MODELS = {
    "black_scholes": ("european", {}), "binomial": ("european", dict(steps=50)),
    "finite_difference": ("european", dict(n_space=41, n_time=20)),
    "monte_carlo": ("european", dict(n_paths=2000)), "baw": ("american", {}),
    "bjs": ("american", {}), "merton": ("european", JUMPS), "heston": ("european", HP),
}


@pytest.mark.parametrize("greeks", [False, True])
@pytest.mark.parametrize("model", list(_API_MODELS))
def test_api_r1_scalar_option_and_market_give_floats(model, greeks):
    style, kw = _API_MODELS[model]
    res = dlab.price(Option("put", 100.0, 0.5, style=style),
                     Market(spot=100.0, rate=0.03, div_yield=0.01, sigma=0.2),
                     model=model, greeks=greeks, **kw)
    for f in ("price", "stderr"):
        v = getattr(res, f)
        assert v is None or type(v) is float, f"{model}: {f} is {type(v).__name__}"
    if greeks:
        for f in GREEK_FIELDS:
            v = getattr(res.greeks, f)
            assert v is None or type(v) is float, f"{model}: {f} is {type(v).__name__}"


@pytest.mark.parametrize("strike", [np.array([100.0]), np.array([95.0, 105.0])])
@pytest.mark.parametrize("model", list(_API_MODELS))
def test_api_r1_array_strike_gives_arrays(model, strike):
    style, kw = _API_MODELS[model]
    res = dlab.price(Option("put", strike, 0.5, style=style),
                     Market(spot=100.0, rate=0.03, div_yield=0.01, sigma=0.2),
                     model=model, greeks=True, **kw)
    for f in ("price", "stderr"):
        v = getattr(res, f)
        assert v is None or (isinstance(v, np.ndarray) and v.shape == strike.shape), (model, f)
    for f in GREEK_FIELDS:
        v = getattr(res.greeks, f)
        assert v is None or (isinstance(v, np.ndarray) and v.shape == strike.shape), (model, f)


@pytest.mark.parametrize("model", ["black_scholes", "binomial", "finite_difference"])
def test_api_r1_broadcast_shape_on_broadcasting_models(model):
    _, kw = _API_MODELS[model]
    S = np.array([[95.0], [105.0]])
    res = dlab.price(Option("call", np.array([90.0, 100.0, 110.0]), 0.5),
                     Market(spot=S, rate=0.03, sigma=0.2), model=model, **kw)
    assert isinstance(res.price, np.ndarray) and res.price.shape == (2, 3)


def test_api_heston_ignores_array_sigma_for_the_shape_rule():
    """Heston does not use market.sigma, so an array sigma does not make the call array-valued."""
    res = dlab.price(Option("call", 100.0, 0.5),
                     Market(spot=100.0, rate=0.03, sigma=np.array([0.1, 0.2])),
                     model="heston", **HP)
    assert type(res.price) is float
