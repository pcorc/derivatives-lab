"""Input policy for the BSM pricer, Market/Option validation and api.price dispatch checks.

Plan Phase 1 (IMPLEMENTATION_PLAN §1.2 rows `api.py, market.py` and "Option/Market validation";
docs/conventions.md §5): ValueError for S < 0, K <= 0, sigma < 0, T < 0; S = 0 returns the limits
without warnings; NaN inputs propagate; Market validates itself; ``dlab.price`` refuses a missing
sigma and refuses to fill Heston / Merton parameters with silent textbook defaults.
Golden values are closed forms written in this file.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

import dlab
from dlab.core.instruments import Option
from dlab.core.market import Market
from dlab.models import black_scholes as bs
from dlab.models import heston, merton
from dlab.tests._helpers import assert_close

RIGHTS = ("call", "put")
HESTON = dict(kappa=2.0, theta=0.05, xi=0.6, rho=-0.7, v0=0.04)
MERTON = dict(lam=0.75, mu_j=-0.05, delta=0.2)


def _call_bs(args, right="call", greeks=False):
    return bs.price(args["S"], args["K"], args["T"], args["r"], args["sigma"], args["q"],
                    right=right, greeks=greeks)


# --------------------------------------------------------------------------- BSM input domain

@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("name, bad", [("S", -1.0), ("K", 0.0), ("K", -5.0), ("sigma", -0.2),
                                       ("T", -1.0)])
def test_bs_rejects_out_of_domain_inputs(name, bad, right):
    """Input policy: ValueError for S<0, K<=0, sigma<0, T<0 (old: K=0 -> 100.0, K<0 -> NaN, sigma<0/T<0 -> intrinsic)."""
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0)
    args[name] = bad
    with pytest.raises(ValueError):
        _call_bs(args, right=right)


@pytest.mark.parametrize("name, bad", [("S", -1.0), ("K", 0.0), ("sigma", -0.2), ("T", -0.5)])
def test_bs_rejects_one_bad_element_in_an_array(name, bad):
    """Input policy applies elementwise: one bad entry in a broadcast array raises (no partial NaN)."""
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0)
    args[name] = np.array([args[name], bad, args[name]])
    with pytest.raises(ValueError):
        _call_bs(args)


def test_bs_rejects_unknown_right():
    """check_right: unknown right raises ValueError."""
    with pytest.raises(ValueError):
        bs.price(100.0, 100.0, 1.0, 0.05, 0.2, right="straddle")


@pytest.mark.parametrize("T", [0.0, 0.5])
@pytest.mark.parametrize("sigma", [0.0, 0.25])
def test_spot_zero_returns_limits_without_warnings(sigma, T):
    """S=0 is allowed (old: ValueError): call 0, put K e^{-rT}, deltas 0 / -e^{-qT}, gamma 0, no warning, no NaN."""
    K, r, q = 100.0, 0.05, 0.02
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = bs.price(0.0, K, T, r, sigma, q, right="call", greeks=True)
        p = bs.price(0.0, K, T, r, sigma, q, right="put", greeks=True)
    dfr, dfq = math.exp(-r * T), math.exp(-q * T)
    # These zeros are structural (closed-form limits, no cancellation), so a few ulps of the
    # problem scale K is a generous bound that still catches any O(1) defect.
    zero_tol = 1e-15 * K
    assert_close(c.price, 0.0, atol=zero_tol, label="call price")
    assert_close(p.price, K * dfr, rtol=1e-14, label="put price")
    assert_close(c.greeks.delta, 0.0, atol=1e-15, label="call delta (dimensionless)")
    assert_close(p.greeks.delta, -dfq, rtol=1e-14, label="put delta")
    for g in (c.greeks, p.greeks):
        assert_close(g.gamma, 0.0, atol=1e-15, label="gamma")
        assert_close(g.vega, 0.0, atol=zero_tol, label="vega")
    assert_close(c.greeks.theta, 0.0, atol=zero_tol, label="call theta")
    assert_close(c.greeks.rho, 0.0, atol=zero_tol, label="call rho")
    assert_close(p.greeks.theta, r * K * dfr, rtol=1e-14, label="put theta = r K e^{-rT}")
    assert_close(p.greeks.rho, -K * T * dfr, atol=zero_tol, rtol=1e-14,
                 label="put rho = -K T e^{-rT}")


@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("sigma", [0.0, 0.25])
@pytest.mark.parametrize("pos", range(6))
def test_nan_inputs_propagate_to_nan_outputs(pos, sigma, right):
    """NaN policy: a NaN in any input gives NaN price and Greeks, no raise, no warning (both branches, both rights)."""
    for S in (100.0, 0.0):
        for T in (1.0, 0.0):
            args = [S, 100.0, T, 0.05, sigma, 0.02]
            args[pos] = math.nan
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                res = bs.price(*args, right=right, greeks=True)
            g = res.greeks
            for name, v in (("price", res.price), ("delta", g.delta), ("gamma", g.gamma),
                            ("vega", g.vega), ("theta", g.theta), ("rho", g.rho)):
                assert np.isnan(v), f"{right} {name} should be NaN with input {pos} = NaN (S={S}, T={T})"


def test_nan_cell_does_not_contaminate_neighbours_and_greeks_flag_keeps_price():
    """NaN policy in arrays: only the NaN cell is NaN, for calls and puts; greeks=False price equals greeks=True price."""
    S = np.array([100.0, math.nan, 0.0, 95.0, 100.0])
    T = np.array([1.0, 1.0, 0.5, 0.0, 0.0])
    sigma = np.array([0.2, 0.2, 0.0, 0.25, 0.0])
    for right in RIGHTS:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            full = bs.price(S, 100.0, T, 0.05, sigma, 0.02, right=right, greeks=True)
            fast = bs.price(S, 100.0, T, 0.05, sigma, 0.02, right=right)
        for name in ("price", "delta", "gamma", "vega", "theta", "rho"):
            v = np.asarray(full.price if name == "price" else getattr(full.greeks, name))
            assert np.isnan(v[1]), f"{right} {name}: the NaN cell must be NaN"
            assert np.all(np.isfinite(np.delete(v, 1))), f"{right} {name}: NaN leaked into a neighbour"
        ok = ~np.isnan(np.asarray(full.price))
        assert_close(np.asarray(fast.price)[ok], np.asarray(full.price)[ok], rtol=1e-15, atol=1e-15,
                     label=f"{right} greeks=False price vs greeks=True price")


# --------------------------------------------------------------------------- None is not NaN

@pytest.mark.parametrize("pos, name", [(0, "S"), (1, "K"), (2, "T"), (3, "r"), (4, "sigma"), (5, "q")])
def test_bs_rejects_none_inputs(pos, name):
    """r1[8]: None is not missing data. np.asarray(None, float) is NaN, so bs.price(..., sigma=None)
    silently priced NaN (old: price nan, no diagnostic). It must raise ValueError naming the input."""
    args = [100.0, 100.0, 1.0, 0.05, 0.2, 0.02]
    args[pos] = None
    with pytest.raises(ValueError, match=rf"\b{name}\b.*None"):
        bs.price(*args)
    with pytest.raises(ValueError, match=rf"\b{name}\b.*None"):
        bs.d1(*args)


def test_bs_rejects_none_inside_a_list():
    """r1[8]: a None element in a list input would also become NaN silently; it raises instead."""
    with pytest.raises(ValueError, match=r"\bS\b.*None"):
        bs.price([100.0, None], 100.0, 1.0, 0.05, 0.2)


@pytest.mark.parametrize("cls, kwargs, field", [
    ("Market", dict(spot=None, rate=0.05), "spot"),
    ("Market", dict(spot=[100.0, None], rate=0.05), "spot"),
    ("Option", dict(right="call", strike=None, expiry=1.0), "strike"),
    ("Option", dict(right="call", strike=100.0, expiry=None), "expiry"),
])
def test_market_and_option_reject_none_fields(cls, kwargs, field):
    """r1[8]: Market(spot=None) and Option(strike/expiry=None) were accepted as NaN; they raise ValueError."""
    ctor = Market if cls == "Market" else Option
    with pytest.raises(ValueError, match=rf"invalid {cls}: .*{field}.*None"):
        ctor(**kwargs)


def test_market_sigma_none_is_still_allowed():
    """Market.sigma is optional (None means 'no Black-Scholes volatility'); only required fields reject None."""
    assert Market(spot=100.0, rate=0.05).sigma is None


# --------------------------------------------------------------------------- d1 / d2 helpers

@pytest.mark.parametrize("fn", ["d1", "d2"])
@pytest.mark.parametrize("name, bad, msg", [("K", 0.0, "strike K"), ("K", -1.0, "strike K"),
                                            ("sigma", -0.1, "volatility sigma"),
                                            ("T", -1.0, "time to expiry T")])
def test_d1_d2_follow_the_input_policy(fn, name, bad, msg):
    """r1[3]: d1/d2 share bs.price's input policy (old: d1(K=0) = inf with a RuntimeWarning, no raise)."""
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0)
    args[name] = bad
    with pytest.raises(ValueError, match=msg):
        getattr(bs, fn)(**args)


def test_d1_d2_values_and_zero_spot_limit_without_warning():
    """r1[3]: closed-form d1/d2 at a live point; S=0 gives d1 = d2 = -inf with no RuntimeWarning
    (old: 'divide by zero encountered in log')."""
    S, K, T, r, sigma, q = 100.0, 100.0, 1.0, 0.05, 0.2, 0.02
    v = sigma * math.sqrt(T)
    d1_exp = (math.log(S / K) + (r - q) * T) / v + 0.5 * v  # = 0.25
    assert_close(bs.d1(S, K, T, r, sigma, q), d1_exp, rtol=1e-14, label="d1")
    assert_close(bs.d2(S, K, T, r, sigma, q), d1_exp - v, rtol=1e-14, label="d2")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a, b = bs.d1(0.0, K, T, r, sigma, q), bs.d2(0.0, K, T, r, sigma, q)
    assert np.isneginf(a) and np.isneginf(b), f"S=0: expected -inf, got d1={a}, d2={b}"


def test_broadcasting_over_all_inputs_with_mixed_regimes():
    """Broadcasting over S, K, T, r, sigma, q with live, sigma=0, T=0 and S=0 cells matches scalar calls."""
    S = np.array([0.0, 90.0, 100.0, 110.0]).reshape(4, 1, 1, 1, 1)
    K = np.array([95.0, 100.0, 105.0]).reshape(1, 3, 1, 1, 1)
    T = np.array([0.0, 0.5]).reshape(1, 1, 2, 1, 1)
    sigma = np.array([0.0, 0.2]).reshape(1, 1, 1, 2, 1)
    r = np.array([0.0, 0.05]).reshape(1, 1, 1, 1, 2)
    q = 0.02
    for right in RIGHTS:
        res = bs.price(S, K, T, r, sigma, q, right=right, greeks=True)
        assert np.shape(res.price) == (4, 3, 2, 2, 2)
        for idx in np.ndindex(4, 3, 2, 2, 2):
            one = bs.price(float(S.ravel()[idx[0]]), float(K.ravel()[idx[1]]),
                           float(T.ravel()[idx[2]]), float(r.ravel()[idx[4]]),
                           float(sigma.ravel()[idx[3]]), q, right=right, greeks=True)
            for name in ("price", "delta", "gamma", "vega", "theta", "rho"):
                a = np.asarray(res.price if name == "price" else getattr(res.greeks, name))[idx]
                b = float(np.asarray(one.price if name == "price" else getattr(one.greeks, name)))
                if np.isnan(b):
                    assert np.isnan(a), f"{name} at {idx}: expected NaN"
                else:
                    assert_close(a, b, atol=1e-13, rtol=1e-13, label=f"{right} {name} at {idx}")
        # spot-check closed forms: S=0 put = K e^{-rT}; sigma=0, T=0.5 call = (S e^{-qT} - K e^{-rT})^+
        if right == "put":
            assert_close(np.asarray(res.price)[0, 1, 1, 1, 1], 100.0 * math.exp(-0.05 * 0.5),
                         rtol=1e-14, label="S=0 put")
        else:
            v = max(110.0 * math.exp(-q * 0.5) - 95.0 * math.exp(-0.05 * 0.5), 0.0)
            assert_close(np.asarray(res.price)[3, 0, 1, 0, 1], v, rtol=1e-14, label="sigma=0 call")


# --------------------------------------------------------------------------- Market / Option validation

@pytest.mark.parametrize("kwargs, match", [
    (dict(spot=-1.0, rate=0.05), r"invalid Market: spot"),
    (dict(spot=np.array([100.0, -1.0]), rate=0.05), r"invalid Market: spot"),
    (dict(spot=100.0, rate=0.05, sigma=-0.1), r"invalid Market: volatility sigma"),
    (dict(spot=100.0, rate=0.05, sigma=np.array([0.2, -0.1])), r"invalid Market: volatility sigma"),
    (dict(spot=100.0, rate=math.nan), r"Market\.rate must be finite"),
    (dict(spot=100.0, rate=math.inf), r"Market\.rate must be finite"),
    (dict(spot=100.0, rate=0.05, div_yield=math.nan), r"Market\.div_yield must be finite"),
    (dict(spot=100.0, rate=0.05, div_yield=-math.inf), r"Market\.div_yield must be finite"),
    # r1[8]: one rule for scalars and arrays (old: NaN/inf entries in an array rate were accepted)
    (dict(spot=100.0, rate=np.array([0.05, math.nan])), r"Market\.rate must be finite"),
    (dict(spot=100.0, rate=[0.05, math.inf]), r"Market\.rate must be finite"),
    (dict(spot=100.0, rate=0.05, div_yield=np.array([0.0, math.nan])), r"Market\.div_yield must be finite"),
])
def test_market_rejects_invalid_state(kwargs, match):
    """Market validation (plan §1.2): spot >= 0, sigma None or >= 0, finite rate/div_yield, scalar or array."""
    with pytest.raises(ValueError, match=match):
        Market(**kwargs)


def test_market_forward():
    """r1[10] (plan §2.2 market.py 'validation, forward'): F(T) = S e^{(r - q) T}, broadcasting over T and
    over array Market fields; F(0) = S; Black-76 (q = r) gives F = S; T < 0 and T = None raise."""
    m = Market(spot=100.0, rate=0.05, div_yield=0.02, sigma=0.2)
    assert_close(m.forward(1.0), 100.0 * math.exp(0.03), rtol=1e-14, label="F(1)")
    assert_close(m.forward(0.0), 100.0, rtol=1e-14, label="F(0) = S")
    Ts = np.array([0.0, 0.25, 2.0])
    assert_close(m.forward(Ts), [100.0 * math.exp(0.03 * t) for t in Ts], rtol=1e-14, label="F(T array)")
    fut = Market(spot=4500.0, rate=0.04, div_yield=0.04)
    assert_close(fut.forward(0.75), 4500.0, rtol=1e-14, label="Black-76: F = S")
    arr = Market(spot=np.array([90.0, 110.0]), rate=np.array([0.01, -0.01]), div_yield=0.0)
    assert_close(arr.forward(2.0), [90.0 * math.exp(0.02), 110.0 * math.exp(-0.02)], rtol=1e-14,
                 label="F with array spot / rate")
    assert np.isnan(Market(spot=math.nan, rate=0.05).forward(1.0)), "NaN spot propagates"
    with pytest.raises(ValueError, match="time to expiry T"):
        m.forward(-0.5)
    with pytest.raises(ValueError, match=r"\bT\b.*None"):
        m.forward(None)


def test_market_accepts_valid_state_and_stays_frozen_slotted():
    """Valid Markets construct; the dataclass stays frozen + slots; carry b = r - q is unchanged."""
    Market(spot=0.0, rate=0.05)
    Market(spot=100.0, rate=-0.01, div_yield=0.02, sigma=0.0)
    Market(spot=np.array([90.0, 100.0]), rate=0.05, sigma=None)
    Market(spot=100.0, rate=np.array([0.01, 0.02]), div_yield=np.array([0.0, 0.01]), sigma=0.2)
    m = Market(spot=100.0, rate=0.05, div_yield=0.02, sigma=0.2)
    assert_close(m.carry, 0.03, rtol=1e-14, label="carry")
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.spot = 1.0  # type: ignore[misc]
    assert not hasattr(m, "__dict__")


def test_market_nan_spot_or_sigma_propagates_through_api():
    """NaN policy: a NaN spot/sigma is accepted by Market and gives a NaN price (missing data stays visible)."""
    opt = Option(right="call", strike=100.0, expiry=1.0)
    for mkt in (Market(spot=math.nan, rate=0.05, sigma=0.2), Market(spot=100.0, rate=0.05, sigma=math.nan)):
        assert np.isnan(dlab.price(opt, mkt).price)


@pytest.mark.parametrize("kwargs, match", [
    (dict(right="call", strike=100.0, expiry=1.0, multiplier=0.0), r"invalid Option: multiplier"),
    (dict(right="call", strike=100.0, expiry=1.0, multiplier=math.nan), r"invalid Option: multiplier"),
    # r1[4]: must be the elementwise expiry-domain error, not numpy's "truth value ... ambiguous"
    (dict(right="call", strike=100.0, expiry=np.array([0.5, -1.0])), r"invalid Option: expiry"),
    (dict(right="call", strike=0.0, expiry=1.0), r"invalid Option: strike"),
    (dict(right="call", strike=np.array([90.0, -1.0]), expiry=1.0), r"invalid Option: strike"),
    (dict(right="call", strike=100.0, expiry=-1.0), r"invalid Option: expiry"),
    (dict(right="straddle", strike=100.0, expiry=1.0), r"invalid Option: right"),
    (dict(right="call", strike=100.0, expiry=1.0, style="bermudan"), r"invalid Option: style"),
])
def test_option_rejects_invalid_contract(kwargs, match):
    """Option validation: positive finite multiplier (old: accepted 0/NaN), K > 0, T >= 0, known right/style.
    Each case is matched on its message so a crash with an unrelated ValueError cannot pass."""
    with pytest.raises(ValueError, match=match):
        Option(**kwargs)


def test_option_accepts_array_expiry():
    """Option validation is elementwise: an expiry array is accepted (old: ambiguous-truth-value error)."""
    opt = Option(right="put", strike=np.array([90.0, 110.0]), expiry=np.array([0.5, 1.0]))
    res = dlab.price(opt, Market(spot=100.0, rate=0.05, sigma=0.2))
    exp = [bs.price(100.0, 90.0, 0.5, 0.05, 0.2, right="put").price,
           bs.price(100.0, 110.0, 1.0, 0.05, 0.2, right="put").price]
    assert_close(res.price, np.asarray(exp, dtype=float), rtol=1e-14, label="array expiry")


# --------------------------------------------------------------------------- api.price dispatch

_SIGMA_MODELS = ["black_scholes", "binomial", "monte_carlo", "finite_difference", "baw", "bjs", "merton"]


_AMERICAN_ONLY = ("baw", "bjs")


@pytest.mark.parametrize("model", _SIGMA_MODELS)
def test_api_requires_sigma_for_models_that_need_it(model):
    """api: market.sigma=None raises ValueError naming the model (old: NaN for BS, TypeError elsewhere)."""
    style = "american" if model in _AMERICAN_ONLY else "european"
    opt = Option(right="call", strike=100.0, expiry=1.0, style=style)
    mkt = Market(spot=100.0, rate=0.05)
    extra = MERTON if model == "merton" else {}
    with pytest.raises(ValueError, match=rf"model '{model}' needs a volatility"):
        dlab.price(opt, mkt, model=model, **extra)


@pytest.mark.parametrize("model", _AMERICAN_ONLY)
def test_api_rejects_european_option_on_american_only_model(model):
    """r1[0]: a European Option on 'baw'/'bjs' silently got the AMERICAN price (put S=K=100, r=8%,
    sigma=20%, T=1: baw 5.2913, bjs 5.1936 vs European BS 4.4175). It must raise, mirroring the
    American-on-European-only check; the American route still prices above the European value."""
    mkt = Market(spot=100.0, rate=0.08, sigma=0.2)
    eu = Option(right="put", strike=100.0, expiry=1.0)
    with pytest.raises(ValueError, match=rf"model '{model}' prices American exercise only"):
        dlab.price(eu, mkt, model=model)
    am = Option(right="put", strike=100.0, expiry=1.0, style="american")
    v_am = float(dlab.price(am, mkt, model=model).price)
    v_eu = float(bs.price(100.0, 100.0, 1.0, 0.08, 0.2, right="put").price)
    assert v_am > v_eu + 0.5, f"{model} American put {v_am} should carry an early-exercise premium over {v_eu}"


_STRIKE_ONLY = ("monte_carlo", "merton", "heston", "baw", "bjs")
_STRIKE_ONLY_KW = {"monte_carlo": dict(n_paths=2000, seed=7), "merton": MERTON, "heston": HESTON}


def _array_case(field):
    """(Option kwargs, Market kwargs) with exactly one non-scalar field."""
    o = dict(right="call", strike=100.0, expiry=1.0)
    m = dict(spot=100.0, rate=0.03, div_yield=0.01, sigma=0.2)
    arr = {"spot": np.array([90.0, 100.0]), "expiry": np.array([0.25, 0.5]),
           "rate": np.array([0.03, 0.04]), "div_yield": np.array([0.0, 0.01]),
           "sigma": np.array([0.2, 0.3])}[field]
    (o if field == "expiry" else m)[field] = arr
    return o, m


@pytest.mark.parametrize("field", ["spot", "expiry", "rate", "div_yield", "sigma"])
@pytest.mark.parametrize("model", _STRIKE_ONLY)
def test_api_rejects_array_inputs_on_strike_only_models(model, field):
    """r7[9]: Option/Market accept array expiry/spot, but MC, Merton and Heston crashed with a raw
    TypeError ('only 0-dimensional arrays can be converted...') and BAW/BjS with a model-internal
    message. dlab.price raises one clean ValueError naming the model, the field and the models that
    do accept arrays. Heston ignores market.sigma, so an array sigma is not an error there."""
    o, m = _array_case(field)
    if model in _AMERICAN_ONLY:
        o["style"] = "american"
    opt, mkt = Option(**o), Market(**m)
    kw = _STRIKE_ONLY_KW.get(model, {})
    if model == "heston" and field == "sigma":
        assert np.ndim(dlab.price(opt, mkt, model=model, **kw).price) == 0
        return
    with pytest.raises(ValueError, match=rf"model '{model}' vectorizes over strike only.*{field}"
                                         r".*'black_scholes', 'binomial', 'finite_difference'"):
        dlab.price(opt, mkt, model=model, **kw)


@pytest.mark.parametrize("model", _STRIKE_ONLY)
def test_api_strike_only_models_still_accept_array_strike(model):
    """r7[9] guard: an array strike remains valid on every strike-vectorized model."""
    style = "american" if model in _AMERICAN_ONLY else "european"
    opt = Option(right="call", strike=np.array([95.0, 105.0]), expiry=0.5, style=style)
    res = dlab.price(opt, Market(spot=100.0, rate=0.03, div_yield=0.01, sigma=0.2), model=model,
                     **_STRIKE_ONLY_KW.get(model, {}))
    assert np.shape(res.price) == (2,)


@pytest.mark.parametrize("model", ["black_scholes", "binomial", "finite_difference"])
def test_api_array_spot_and_expiry_models_match_scalar_calls(model):
    """r7[9] guard: the broadcasting models accept array spot and expiry through dlab.price and each cell
    equals the scalar call through the same functional API."""
    from dlab.models import binomial, finite_difference
    fn = {"black_scholes": bs.price, "binomial": binomial.price,
          "finite_difference": finite_difference.price}[model]
    S, T = np.array([95.0, 105.0]), np.array([0.25, 0.5])
    res = dlab.price(Option(right="put", strike=100.0, expiry=T), Market(spot=S, rate=0.03, sigma=0.2),
                     model=model)
    for i in range(2):
        one = fn(float(S[i]), 100.0, float(T[i]), 0.03, 0.2, 0.0, right="put")
        assert_close(np.asarray(res.price)[i], float(np.asarray(one.price)), rtol=1e-12,
                     label=f"{model} cell {i}")


def test_api_monte_carlo_is_reproducible_with_seed():
    """r1[5] (documented): dlab.price passes seed= through to Monte Carlo; the same seed gives the same price."""
    opt, mkt = Option(right="call", strike=100.0, expiry=1.0), Market(spot=100.0, rate=0.05, sigma=0.2)
    a = dlab.price(opt, mkt, model="monte_carlo", n_paths=2000, seed=11)
    b = dlab.price(opt, mkt, model="monte_carlo", n_paths=2000, seed=11)
    assert_close(a.price, b.price, rtol=1e-15, atol=1e-15, label="same seed, same price")
    assert "seed=" in dlab.api.__doc__ and "reproducib" in dlab.api.__doc__


def _missing_from(msg: str) -> set[str]:
    tail = msg.split("missing:", 1)[1]
    return {t.strip(" .;'\"") for t in tail.split(",")}


@pytest.mark.parametrize("given", [{}, dict(kappa=2.0, theta=0.04), dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.5)])
def test_api_heston_requires_explicit_parameters(given):
    """api: Heston no longer silently uses textbook defaults; ValueError lists the missing parameters."""
    opt = Option(right="call", strike=100.0, expiry=1.0)
    mkt = Market(spot=100.0, rate=0.05)
    with pytest.raises(ValueError, match="heston") as ei:
        dlab.price(opt, mkt, model="heston", **given)
    assert _missing_from(str(ei.value)) == set(HESTON) - set(given)


@pytest.mark.parametrize("given", [{}, dict(lam=0.5), dict(lam=0.5, mu_j=-0.1)])
def test_api_merton_requires_explicit_jump_parameters(given):
    """api: Merton no longer silently uses lam/mu_j/delta defaults; ValueError lists the missing ones."""
    opt = Option(right="call", strike=100.0, expiry=1.0)
    mkt = Market(spot=100.0, rate=0.05, sigma=0.2)
    with pytest.raises(ValueError, match="merton") as ei:
        dlab.price(opt, mkt, model="merton", **given)
    assert _missing_from(str(ei.value)) == set(MERTON) - set(given)


def test_api_heston_and_merton_dispatch_with_full_parameters():
    """api: with every parameter given, dispatch equals the functional API (Heston needs no market.sigma)."""
    opt = Option(right="put", strike=105.0, expiry=0.75)
    mkt = Market(spot=100.0, rate=0.04, div_yield=0.01)
    a = dlab.price(opt, mkt, model="heston", **HESTON)
    b = heston.price(100.0, 105.0, 0.75, 0.04, 0.01, right="put", **HESTON)
    assert_close(a.price, b.price, rtol=1e-14, label="heston dispatch")
    mkt_s = Market(spot=100.0, rate=0.04, div_yield=0.01, sigma=0.2)
    a = dlab.price(opt, mkt_s, model="merton", **MERTON)
    b = merton.price(100.0, 105.0, 0.75, 0.04, 0.2, 0.01, right="put", **MERTON)
    assert_close(a.price, b.price, rtol=1e-14, label="merton dispatch")


def test_api_sigma_zero_market_returns_forward_limit():
    """api + sigma=0: BS returns the forward-moneyness limit (BS-14 point) through the object layer."""
    opt = Option(right="call", strike=100.0, expiry=1.0)
    res = dlab.price(opt, Market(spot=99.0, rate=0.05, sigma=0.0), greeks=True)
    assert_close(res.price, 99.0 - 100.0 * math.exp(-0.05), rtol=1e-13, label="price")
    assert_close(res.greeks.delta, 1.0, atol=1e-14, label="delta")


def test_api_unknown_model_raises():
    """api: an unknown model name raises ValueError (checked before any other validation)."""
    with pytest.raises(ValueError, match="unknown model"):
        dlab.price(Option(right="call", strike=100.0, expiry=1.0), Market(spot=100.0, rate=0.05),
                   model="sabr")
