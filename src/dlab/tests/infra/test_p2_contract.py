"""Cross-engine Phase 2 contract test (integration).

Written from the Phase 2 interface contract text (owner decisions R1, R2, R3; lead defaults D-inf,
D-measure), not from any engine's code. Every public pricer is driven through one table and must
satisfy, with small path counts / grids so the file stays fast:

* R1 return shapes: all-0-d numeric inputs (Python floats, numpy scalars or 0-d arrays) give
  Python ``float`` price / stderr / every Greek field (no 0-d array leaks into extras); a shape-(1,)
  input stays shape (1,); (n,) and broadcast shapes give float64 arrays of that shape.
* D-measure: ``measure`` is a valid label equal to the contract's value, ``model_id`` is the
  contract's string, ``diagnostics["measure"]`` (where present) equals the field; Heston vega is
  labelled ``vega_kind="sqrt_v0"``, every other engine ``"sigma"``.
* R2: gamma at a T = 0, S = K cell (sigma > 0) is NaN with a diagnostics warning naming gamma, the
  neighbouring strikes stay finite; for European engines also at the sigma = 0 forward kink
  (S e^{-qT} == K e^{-rT}), while the smooth sigma = 0 cell (w(r - q) > 0 at S = K) keeps gamma 0.
* R3: every stochastic function defaults to ``seed=DEFAULT_SEED`` (= 0), repeats by default,
  records ``diagnostics["seed"]`` / ``["seed_drawn"]``, replays an explicit ``seed=None`` run from
  the recorded entropy, records a Generator as "generator" and rejects invalid seeds.
* D-inf: +/-inf (and None) in every numeric argument, model parameters included, raises ValueError
  naming the argument; NaN propagates to NaN in its own cell without raising or warning.

Sources: Phase 2 interface contract §0 (R1, R2, R3), §1 (D-inf, D-measure), §2, §9;
AGENTS.md hard rules (no silent failure, reproducible randomness, measure labels).
"""
from __future__ import annotations

import inspect
import re
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pytest

import dlab
from dlab._util.rng import DEFAULT_SEED
from dlab.core.instruments import Option
from dlab.core.market import Market
from dlab.core.result import GREEK_FIELDS, PricingResult, validate_measure
from dlab.models import (
    approximations,
    binomial,
    black_scholes,
    finite_difference,
    heston,
    merton,
    monte_carlo,
)
from dlab.tests._helpers import assert_close

# ---------------------------------------------------------------------------------------------
# engine table
# ---------------------------------------------------------------------------------------------

BASE: dict[str, float] = dict(
    S=100.0, F=100.0, K=100.0, T=0.5, r=0.03, q=0.01, sigma=0.2,
    lam=0.5, mu_j=-0.05, delta=0.15,                          # Merton
    kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04,          # Heston
)
MERTON_P = ("lam", "mu_j", "delta")
HESTON_P = ("kappa", "theta", "xi", "rho", "v0")
GBM = ("S", "K", "T", "r", "sigma", "q")

MC_KW = dict(n_paths=2000)
ASIAN_KW = dict(n_paths=2000, n_fixings=4)
HMC_KW = dict(n_paths=1000, n_steps=4)
BIN_KW = dict(steps=51)

# accepted spellings of each argument's name in a ValueError message
NAME_TOKENS = {
    "S": ("S", "spot"), "F": ("F", "forward"), "K": ("K", "strike"), "T": ("T", "expiry"),
    "r": ("r", "rate"), "q": ("q", "div_yield", "dividend"), "sigma": ("sigma", "volatility"),
}


@dataclass(frozen=True)
class Eng:
    id: str
    call: Callable[..., PricingResult]          # call(p, greeks, **kw)
    numeric: tuple[str, ...]                     # numeric arguments (D-inf and NaN)
    measure: str
    model_id: str
    has_greeks: bool = True
    stochastic: bool = False
    european: bool = True
    broadcasts: bool = False                     # every numeric input broadcasts (not only K)
    vega_kind: str = "sigma"
    nan_args: tuple[str, ...] | None = None      # NaN-propagation args (default: numeric)
    seed_fn: Callable | None = None              # function whose signature carries seed=
    kink: dict[str, float] = field(default_factory=dict)   # extra overrides at the sigma=0 kink


def _gbm(fn, right, **fixed):
    def call(p, greeks, **kw):
        return fn(p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"], right, greeks=greeks,
                  **fixed, **kw)
    return call


def _bs(right):
    return _gbm(black_scholes.price, right)


def _b76(right):
    def call(p, greeks, **kw):
        return black_scholes.black76_price(p["F"], p["K"], p["T"], p["r"], p["sigma"], right,
                                           greeks, **kw)
    return call


def _binomial(method, style, right):
    return _gbm(binomial.price, right, style=style, method=method, **BIN_KW)


def _fdm(scheme, style, right):
    return _gbm(finite_difference.price, right, style=style, scheme=scheme)


def _mc(right):
    return _gbm(monte_carlo.price, right, **MC_KW)


def _asian(right):
    def call(p, greeks, **kw):
        assert not greeks
        return monte_carlo.asian_price(p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"], right,
                                       **ASIAN_KW, **kw)
    return call


def _merton(right):
    def call(p, greeks, **kw):
        return merton.price(p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"], right,
                            greeks=greeks, **{k: p[k] for k in MERTON_P}, **kw)
    return call


def _merton_mc(right):
    def call(p, greeks, **kw):
        assert not greeks
        return merton.price_mc(p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"], right,
                               **{k: p[k] for k in MERTON_P}, **MC_KW, **kw)
    return call


def _heston(right):
    def call(p, greeks, **kw):
        return heston.price(p["S"], p["K"], p["T"], p["r"], p["q"], right, greeks=greeks,
                            **{k: p[k] for k in HESTON_P}, **kw)
    return call


def _heston_mc(right):
    def call(p, greeks, **kw):
        assert not greeks
        return heston.price_mc(p["S"], p["K"], p["T"], p["r"], p["q"], right,
                               **{k: p[k] for k in HESTON_P}, **HMC_KW, **kw)
    return call


def _approx(method, right):
    return _gbm(approximations.price, right, method=method)


def _api(model, right, style, params=()):
    def call(p, greeks, **kw):
        opt = Option(right, p["K"], p["T"], style)
        mkt = Market(p["S"], p["r"], p["q"], None if model == "heston" else p["sigma"])
        extra = {k: p[k] for k in params}
        if model == "monte_carlo":
            extra.update(MC_KW)
        if model == "binomial":
            extra.update(BIN_KW)
        return dlab.price(opt, mkt, model, greeks=greeks, **extra, **kw)
    return call


ENGINES: list[Eng] = [
    Eng("bs_call", _bs("call"), GBM, "Q", "black_scholes", broadcasts=True),
    Eng("bs_put", _bs("put"), GBM, "Q", "black_scholes", broadcasts=True),
    Eng("black76_call", _b76("call"), ("F", "K", "T", "r", "sigma"), "Q", "black76",
        broadcasts=True),
    Eng("crr_eu_call", _binomial("crr", "european", "call"), GBM, "Q", "binomial:crr",
        broadcasts=True),
    Eng("crr_am_put", _binomial("crr", "american", "put"), GBM, "Q", "binomial:crr",
        european=False, broadcasts=True),
    Eng("lr_eu_call", _binomial("lr", "european", "call"), GBM, "Q", "binomial:lr",
        broadcasts=True),
    Eng("lr_am_put", _binomial("lr", "american", "put"), GBM, "Q", "binomial:lr",
        european=False, broadcasts=True),
    *[Eng(f"fdm_{s}_eu_call", _fdm(s, "european", "call"), GBM, "Q", f"finite_difference:{s}",
          broadcasts=True) for s in ("explicit", "implicit", "crank_nicolson")],
    *[Eng(f"fdm_{s}_am_put", _fdm(s, "american", "put"), GBM, "Q", f"finite_difference:{s}",
          european=False, broadcasts=True) for s in ("explicit", "implicit", "crank_nicolson")],
    Eng("mc_call", _mc("call"), GBM, "Q", "monte_carlo", stochastic=True,
        seed_fn=monte_carlo.price),
    Eng("asian_call", _asian("call"), GBM, "Q", "monte_carlo:asian", has_greeks=False,
        stochastic=True, seed_fn=monte_carlo.asian_price),
    Eng("merton_call", _merton("call"), GBM + MERTON_P, "Q-model:merton", "merton",
        kink=dict(lam=0.0)),
    Eng("merton_mc_call", _merton_mc("call"), GBM + MERTON_P, "Q-model:merton", "merton_mc",
        has_greeks=False, stochastic=True, seed_fn=merton.price_mc),
    Eng("heston_call", _heston("call"), ("S", "K", "T", "r", "q") + HESTON_P, "Q-model:heston",
        "heston", vega_kind="sqrt_v0"),
    Eng("heston_mc_call", _heston_mc("call"), ("S", "K", "T", "r", "q") + HESTON_P,
        "Q-model:heston", "heston_mc", has_greeks=False, stochastic=True,
        seed_fn=heston.price_mc),
    Eng("baw_put", _approx("baw", "put"), GBM, "Q", "baw", european=False),
    Eng("bjs_put", _approx("bjs", "put"), GBM, "Q", "bjs", european=False),
    # dlab.price for every model. Market rejects a NaN rate / div_yield at construction
    # (Phase 1 rule), so NaN propagation is checked on the other inputs there.
    Eng("api_black_scholes", _api("black_scholes", "call", "european"), GBM, "Q",
        "black_scholes", broadcasts=True, nan_args=("S", "K", "T", "sigma")),
    Eng("api_binomial", _api("binomial", "put", "american"), GBM, "Q", "binomial:crr",
        european=False, broadcasts=True, nan_args=("S", "K", "T", "sigma")),
    Eng("api_finite_difference", _api("finite_difference", "put", "american"), GBM, "Q",
        "finite_difference:crank_nicolson", european=False, broadcasts=True,
        nan_args=("S", "K", "T", "sigma")),
    Eng("api_monte_carlo", _api("monte_carlo", "call", "european"), GBM, "Q", "monte_carlo",
        stochastic=True, nan_args=("S", "K", "T", "sigma")),
    Eng("api_baw", _api("baw", "put", "american"), GBM, "Q", "baw", european=False,
        nan_args=("S", "K", "T", "sigma")),
    Eng("api_bjs", _api("bjs", "put", "american"), GBM, "Q", "bjs", european=False,
        nan_args=("S", "K", "T", "sigma")),
    Eng("api_merton", _api("merton", "call", "european", MERTON_P), GBM + MERTON_P,
        "Q-model:merton", "merton", nan_args=("S", "K", "T", "sigma") + MERTON_P,
        kink=dict(lam=0.0)),
    Eng("api_heston", _api("heston", "call", "european", HESTON_P),
        ("S", "K", "T", "r", "q") + HESTON_P, "Q-model:heston", "heston", vega_kind="sqrt_v0",
        nan_args=("S", "K", "T") + HESTON_P),
]
BY_ID = {e.id: e for e in ENGINES}
IDS = [e.id for e in ENGINES]
GREEK_ENGINES = [e.id for e in ENGINES if e.has_greeks]
EUROPEAN_GREEK_ENGINES = [e.id for e in ENGINES
                          if e.has_greeks and e.european and "heston" not in e.id]
STOCHASTIC = [e.id for e in ENGINES if e.stochastic]
BROADCASTING = [e.id for e in ENGINES if e.broadcasts]

# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


def _params(**over) -> dict[str, Any]:
    p = dict(BASE)
    p.update(over)
    return p


def _run(eng: Eng, p: dict, greeks: bool = False, **kw) -> PricingResult:
    """Call with every RuntimeWarning turned into an error (no silent numerics)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return eng.call(p, greeks and eng.has_greeks, **kw)


def _numeric_values(res: PricingResult, greeks: bool):
    yield "price", res.price
    if res.stderr is not None:
        yield "stderr", res.stderr
    if greeks:
        for f in GREEK_FIELDS:
            v = getattr(res.greeks, f)
            if v is not None:
                yield f, v


def _leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from _leaves(v, f"{path}[{k!r}]")
    else:
        yield path, x


def _assert_scalar_result(res: PricingResult, greeks: bool) -> None:
    for name, v in _numeric_values(res, greeks):
        assert type(v) is float, f"R1: {name} must be a Python float, got {type(v).__name__}"
    if greeks:
        for path, v in _leaves(res.greeks.extras or {}):
            assert not isinstance(v, np.ndarray), f"R1: extras{path} leaked an ndarray {v!r}"


def _assert_array_result(res: PricingResult, greeks: bool, shape: tuple[int, ...]) -> None:
    for name, v in _numeric_values(res, greeks):
        assert isinstance(v, np.ndarray), f"R1: {name} must be an ndarray, got {type(v).__name__}"
        assert v.shape == shape, f"R1: {name} shape {v.shape} != {shape}"
        assert v.dtype == np.float64, f"R1: {name} dtype {v.dtype}"
    if greeks:
        for path, v in _leaves(res.greeks.extras or {}):
            if isinstance(v, np.ndarray) and v.dtype.kind == "f":
                assert v.shape == shape, f"R1: per-cell extras{path} shape {v.shape} != {shape}"


def _names(arg: str) -> str:
    toks = NAME_TOKENS.get(arg, (arg,))
    return "|".join(rf"(?<![A-Za-z0-9_]){re.escape(t)}(?![A-Za-z0-9_])" for t in toks)


def _gamma_warning(res: PricingResult) -> bool:
    w = res.diagnostics.get("warnings", res.diagnostics.get("warning", []))
    if isinstance(w, str):
        w = [w]
    return any("gamma" in str(s).lower() for s in w)


# ---------------------------------------------------------------------------------------------
# R1 return shapes
# ---------------------------------------------------------------------------------------------

_SCALAR_KINDS = {
    "python": lambda v: float(v),
    "numpy_scalar": lambda v: np.float64(v),
    "zero_d_array": lambda v: np.array(v),
}


@pytest.mark.parametrize("kind", list(_SCALAR_KINDS))
@pytest.mark.parametrize("eid", IDS)
def test_r1_all_scalar_inputs_give_python_floats(eid, kind):
    eng = BY_ID[eid]
    conv = _SCALAR_KINDS[kind]
    p = {k: conv(v) for k, v in BASE.items()}
    res = _run(eng, p, greeks=True)
    _assert_scalar_result(res, eng.has_greeks)
    assert np.isfinite(res.price)
    if eng.stochastic:
        assert res.stderr is not None and res.stderr > 0.0


@pytest.mark.parametrize("eid", IDS)
def test_r1_greeks_are_opt_in(eid):
    res = _run(BY_ID[eid], _params(), greeks=False)
    assert res.greeks is None


@pytest.mark.parametrize("n", [1, 3])
@pytest.mark.parametrize("eid", IDS)
def test_r1_strike_vector_keeps_its_shape(eid, n):
    eng = BY_ID[eid]
    K = np.linspace(90.0, 110.0, n) if n > 1 else np.array([100.0])
    res = _run(eng, _params(K=K), greeks=True)
    _assert_array_result(res, eng.has_greeks, (n,))
    assert np.all(np.isfinite(res.price))
    # each cell equals the scalar call (R1 changes the container, never the number)
    for i, k in enumerate(K):
        one = _run(eng, _params(K=float(k)), greeks=True)
        assert_close(res.price[i], one.price, rtol=1e-12, atol=1e-12, label=f"{eid} K={k}")


@pytest.mark.parametrize("eid", GREEK_ENGINES)
def test_price_does_not_depend_on_the_greeks_flag(eid):
    """Greeks are opt-in (AGENTS.md): asking for them must not change the price."""
    eng = BY_ID[eid]
    K = np.array([90.0, 100.0, 110.0])
    a, b = _run(eng, _params(K=K), greeks=False), _run(eng, _params(K=K), greeks=True)
    assert_close(b.price, a.price, rtol=1e-13, atol=1e-13, label=eid)
    if a.stderr is not None:
        assert_close(b.stderr, a.stderr, rtol=1e-13, atol=1e-13, label=f"{eid} stderr")


@pytest.mark.parametrize("eid", BROADCASTING)
def test_r1_one_element_spot_stays_shape_one(eid):
    eng = BY_ID[eid]
    key = "F" if eid.startswith("black76") else "S"
    res = _run(eng, _params(**{key: np.array([100.0])}), greeks=True)
    _assert_array_result(res, eng.has_greeks, (1,))


@pytest.mark.parametrize("eid", [e for e in BROADCASTING if not e.startswith("api_")])
def test_r1_two_dimensional_broadcast_shape(eid):
    eng = BY_ID[eid]
    key = "F" if eid.startswith("black76") else "S"
    S = np.array([[95.0], [105.0]])
    K = np.array([90.0, 100.0, 110.0])
    res = _run(eng, _params(**{key: S, "K": K}), greeks=True)
    _assert_array_result(res, eng.has_greeks, (2, 3))


def test_r1_black_scholes_higher_order_fields_are_floats_and_arrays():
    res = black_scholes.price(100.0, 100.0, 0.5, 0.03, 0.2, 0.01, greeks=True, higher_order=True)
    for f in GREEK_FIELDS:
        assert type(getattr(res.greeks, f)) is float, f
    assert type(res.greeks.extras["rho_b"]) is float
    res = black_scholes.price(100.0, np.array([95.0, 105.0]), 0.5, 0.03, 0.2, 0.01, greeks=True,
                              higher_order=True)
    for f in GREEK_FIELDS:
        v = getattr(res.greeks, f)
        assert isinstance(v, np.ndarray) and v.shape == (2,), f
    assert res.greeks.extras["rho_b"].shape == (2,)
    # rho_b = -tau V (b-fixed rho, ERRATA GV-02 / MS-15) -- closed-form identity
    assert_close(res.greeks.extras["rho_b"], -0.5 * res.price, rtol=1e-12)


# ---------------------------------------------------------------------------------------------
# D-measure
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("eid", IDS)
def test_measure_and_model_id(eid):
    eng = BY_ID[eid]
    res = _run(eng, _params(), greeks=True)
    assert validate_measure(res.measure) == res.measure
    assert res.measure == eng.measure
    assert res.model_id == eng.model_id
    if "measure" in res.diagnostics:
        assert res.diagnostics["measure"] == res.measure
    if eng.has_greeks:
        assert res.greeks.vega_kind == eng.vega_kind


@pytest.mark.parametrize("eid", [e for e in IDS if e.startswith("api_")])
def test_api_labels_equal_the_functional_pricer(eid):
    """dlab.price passes the pricer's labels through unchanged."""
    eng = BY_ID[eid]
    twin = {"api_black_scholes": "bs_call", "api_binomial": "crr_am_put",
            "api_finite_difference": "fdm_crank_nicolson_am_put", "api_monte_carlo": "mc_call",
            "api_baw": "baw_put", "api_bjs": "bjs_put", "api_merton": "merton_call",
            "api_heston": "heston_call"}[eid]
    a, b = _run(eng, _params()), _run(BY_ID[twin], _params())
    assert (a.measure, a.model_id) == (b.measure, b.model_id)
    assert_close(a.price, b.price, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# R2 Dirac gamma
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("eid", GREEK_ENGINES)
def test_r2_expiry_at_the_strike_gamma_is_nan_with_warning(eid):
    eng = BY_ID[eid]
    res = _run(eng, _params(T=0.0), greeks=True)
    assert type(res.greeks.gamma) is float and np.isnan(res.greeks.gamma)
    assert _gamma_warning(res), res.diagnostics
    # off the strike the T = 0 gamma is the finite payoff value 0
    res = _run(eng, _params(T=0.0, K=np.array([90.0, 100.0, 110.0])), greeks=True)
    g = res.greeks.gamma
    assert np.isnan(g[1]) and np.all(np.isfinite(g[[0, 2]]))
    assert_close(g[[0, 2]], 0.0, atol=1e-12)


@pytest.mark.parametrize("eid", EUROPEAN_GREEK_ENGINES)
def test_r2_zero_vol_forward_kink_gamma_is_nan_with_warning(eid):
    eng = BY_ID[eid]
    # r == q puts the forward kink S e^{-qT} == K e^{-rT} at S = K (F = K for Black-76)
    p = _params(sigma=0.0, T=1.0, r=0.03, q=0.03, **eng.kink)
    res = _run(eng, p, greeks=True)
    assert np.isnan(res.greeks.gamma), res.greeks
    assert _gamma_warning(res), res.diagnostics
    assert np.isfinite(res.price) and np.isfinite(res.greeks.delta)


@pytest.mark.parametrize("eid", [e for e in EUROPEAN_GREEK_ENGINES if "black76" not in e])
def test_r2_zero_vol_smooth_cell_keeps_gamma_zero(eid):
    """sigma = 0, S = K, w(r - q) > 0: not a kink (Phase 1 smoothing), gamma stays 0."""
    eng = BY_ID[eid]
    res = _run(eng, _params(sigma=0.0, T=1.0, r=0.05, q=0.0, **eng.kink), greeks=True)
    assert_close(res.greeks.gamma, 0.0, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# R3 default seed
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("eid", [e for e in STOCHASTIC if BY_ID[e].seed_fn is not None])
def test_r3_signature_default_is_default_seed(eid):
    fn = BY_ID[eid].seed_fn
    assert inspect.signature(fn).parameters["seed"].default == DEFAULT_SEED == 0


@pytest.mark.parametrize("eid", STOCHASTIC)
def test_r3_default_runs_repeat_and_record_the_seed(eid):
    eng = BY_ID[eid]
    a, b = _run(eng, _params()), _run(eng, _params())
    assert_close(a.price, b.price, rtol=1e-15, atol=1e-15)
    assert a.diagnostics["seed"] == DEFAULT_SEED and a.diagnostics["seed_drawn"] is False
    other = _run(eng, _params(), seed=1)
    assert other.diagnostics["seed"] == 1
    assert abs(other.price - a.price) > 1e-12, "seed must change the draws"


@pytest.mark.parametrize("eid", STOCHASTIC)
def test_r3_explicit_none_draws_recorded_entropy_that_replays(eid):
    eng = BY_ID[eid]
    a = _run(eng, _params(), seed=None)
    s = a.diagnostics["seed"]
    assert a.diagnostics["seed_drawn"] is True
    assert isinstance(s, int) and not isinstance(s, bool) and s >= 0
    b = _run(eng, _params(), seed=s)
    assert b.diagnostics["seed_drawn"] is False
    assert_close(b.price, a.price, rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("eid", STOCHASTIC)
def test_r3_generator_is_recorded_and_bad_seeds_raise(eid):
    eng = BY_ID[eid]
    res = _run(eng, _params(), seed=np.random.default_rng(7))
    assert res.diagnostics["seed"] == "generator"
    assert res.diagnostics["seed_drawn"] is False
    for bad in (True, -1, 1.5, "0"):
        with pytest.raises(ValueError):
            _run(eng, _params(), seed=bad)


# ---------------------------------------------------------------------------------------------
# D-inf and NaN propagation
# ---------------------------------------------------------------------------------------------

_INF_CASES = [(e.id, a) for e in ENGINES for a in e.numeric]


@pytest.mark.parametrize("value", [np.inf, -np.inf, None])
@pytest.mark.parametrize("eid,arg", _INF_CASES, ids=[f"{e}-{a}" for e, a in _INF_CASES])
def test_d_inf_and_none_raise_naming_the_argument(eid, arg, value):
    eng = BY_ID[eid]
    with pytest.raises(ValueError, match=_names(arg)):
        _run(eng, _params(**{arg: value}))


@pytest.mark.parametrize("eid", IDS)
def test_d_inf_inside_an_array_strike_raises(eid):
    with pytest.raises(ValueError, match=_names("K")):
        _run(BY_ID[eid], _params(K=np.array([100.0, np.inf])))


_NAN_CASES = [(e.id, a) for e in ENGINES for a in (e.nan_args or e.numeric)]


@pytest.mark.parametrize("eid,arg", _NAN_CASES, ids=[f"{e}-{a}" for e, a in _NAN_CASES])
def test_nan_input_propagates_to_a_nan_price(eid, arg):
    eng = BY_ID[eid]
    res = _run(eng, _params(**{arg: np.nan}), greeks=True)
    assert type(res.price) is float and np.isnan(res.price)
    if eng.has_greeks:
        assert np.isnan(res.greeks.delta)


@pytest.mark.parametrize("eid", IDS)
def test_nan_strike_is_nan_only_in_its_own_cell(eid):
    eng = BY_ID[eid]
    res = _run(eng, _params(K=np.array([90.0, np.nan, 110.0])), greeks=True)
    assert np.isnan(res.price[1]) and np.all(np.isfinite(res.price[[0, 2]]))
    if eng.has_greeks:
        d = res.greeks.delta
        assert np.isnan(d[1]) and np.all(np.isfinite(d[[0, 2]]))


# ---------------------------------------------------------------------------------------------
# regressions found during integration
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("value,expected", [
    (np.array(["ok"], dtype=object), "ok"),          # object array holding a Python str
    (np.array([None], dtype=object), None),
    (np.array([3], dtype=object), 3),
    (np.array(["ok"]), "ok"),                        # unicode array
    (np.array([2.5]), 2.5),
])
def test_finalize_scalar_mode_named_diagnostics_object_arrays(value, expected):
    """finalize(..., diagnostics_keys=) in scalar mode on a size-1 object array: the element is
    a plain Python object (no .item()); it is returned as is (was AttributeError for str)."""
    from dlab._util.arrays import finalize

    res = PricingResult(np.array([1.0]), diagnostics={"status": value})
    out = finalize(res, True, diagnostics_keys=("status",))
    assert out.diagnostics["status"] == expected
    assert type(out.diagnostics["status"]) is type(expected)
