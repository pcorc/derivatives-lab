"""D-inf (Phase 2 lead default): +/-inf in a numeric pricer input raises ValueError naming the
argument; NaN still propagates to NaN in its own cell without raising.

Unit level: ``dlab._util.validate.check_lognormal_inputs`` (S, K, T, sigma and the new keyword-only
r= / q=, which get the inf check only: negative rates and yields stay valid) and the generic
``check_finite_or_nan(name=value, ...)`` for model parameters. Integration level: every pricer and
object that already routes its inputs through ``check_lognormal_inputs`` now rejects inf in those
inputs (the r / q / model-parameter wiring in each pricer is the engine builders' Phase 2 step).
"""
from __future__ import annotations

import importlib
import math
import warnings

import numpy as np
import pytest

from dlab._util.validate import check_finite_or_nan, check_lognormal_inputs

ARG_TEXT = {"S": "spot S", "K": "strike K", "T": "time to expiry T", "sigma": "volatility sigma",
            "r": "rate r", "q": "dividend yield q"}

# ---------------------------------------------------------------------------------------------
# check_lognormal_inputs
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["S", "K", "T", "sigma", "r", "q"])
@pytest.mark.parametrize("bad", [math.inf, -math.inf, np.inf, np.float32(np.inf),
                                 np.array([100.0, np.inf]), [[1.0, 2.0], [-np.inf, np.nan]]])
def test_inf_raises_naming_the_argument(name, bad):
    with pytest.raises(ValueError, match=rf"{ARG_TEXT[name]} must be finite or NaN"):
        check_lognormal_inputs(**{name: bad})


def test_inf_message_describes_the_offending_value():
    with pytest.raises(ValueError, match=r"got inf"):
        check_lognormal_inputs(S=math.inf)
    with pytest.raises(ValueError, match=r"got -inf"):
        check_lognormal_inputs(r=-math.inf)
    with pytest.raises(ValueError, match=r"2 of 4 entries are infinite.*flat index 1"):
        check_lognormal_inputs(K=np.array([90.0, np.inf, np.nan, -np.inf]))


def test_inf_is_checked_alongside_valid_other_arguments():
    """The argument named is the infinite one, not the first one passed."""
    with pytest.raises(ValueError, match=r"dividend yield q"):
        check_lognormal_inputs(S=100.0, K=100.0, T=1.0, sigma=0.2, r=0.05, q=np.inf)
    with pytest.raises(ValueError, match=r"volatility sigma must be finite"):
        check_lognormal_inputs(S=100.0, K=100.0, T=1.0, sigma=np.array([0.2, np.inf]), r=0.05,
                               q=0.0)


def test_nan_still_passes_everywhere():
    nan_arr = np.array([np.nan, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_lognormal_inputs(S=np.nan, K=np.nan, T=np.nan, sigma=np.nan, r=np.nan, q=np.nan)
        check_lognormal_inputs(S=nan_arr, K=nan_arr, T=nan_arr, sigma=nan_arr, r=nan_arr,
                               q=nan_arr)


def test_r_and_q_get_only_the_inf_check():
    """Negative rates and yields are valid (no domain check on r / q)."""
    check_lognormal_inputs(r=-0.05, q=-0.02)
    check_lognormal_inputs(r=np.array([-0.01, 0.0, 0.3]), q=np.array([0.5, -0.5, 0.0]))
    check_lognormal_inputs(S=100.0, K=100.0, T=1.0, sigma=0.2, r=None, q=None)


def test_r_and_q_are_keyword_only_and_positional_order_is_frozen():
    with pytest.raises(TypeError):
        check_lognormal_inputs(100.0, 100.0, 1.0, 0.2, 0.05)   # r is not a fifth positional
    with pytest.raises(ValueError, match="volatility sigma must be >= 0"):
        check_lognormal_inputs(100.0, 100.0, 1.0, -0.2)       # S, K, T, sigma as before


@pytest.mark.parametrize("kw, msg", [
    (dict(S=-1.0), "spot S must be >= 0"), (dict(K=0.0), "strike K must be > 0"),
    (dict(T=-1e-9), "time to expiry T must be >= 0"),
    (dict(sigma=-0.1), "volatility sigma must be >= 0"),
])
def test_phase1_domain_messages_unchanged(kw, msg):
    with pytest.raises(ValueError, match=msg):
        check_lognormal_inputs(**kw)


@pytest.mark.parametrize("name", ["S", "K", "T", "sigma", "r", "q"])
def test_non_numeric_input_raises_value_error_naming_argument(name):
    with pytest.raises(ValueError, match=ARG_TEXT[name]):
        check_lognormal_inputs(**{name: "abc"})
    with pytest.raises(ValueError, match=ARG_TEXT[name]):
        check_lognormal_inputs(**{name: object()})


# ---------------------------------------------------------------------------------------------
# check_finite_or_nan
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [math.inf, -math.inf, np.array([0.1, np.inf]), [np.nan, -np.inf]])
def test_check_finite_or_nan_names_the_parameter(bad):
    with pytest.raises(ValueError, match=r"^lam must be finite or NaN"):
        check_finite_or_nan(kappa=2.0, lam=bad, xi=0.4)


def test_check_finite_or_nan_accepts_finite_nan_and_none():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_finite_or_nan(kappa=2.0, theta=np.nan, xi=np.array([0.1, np.nan]), rho=-0.7,
                            v0=None)
        check_finite_or_nan()   # nothing passed, nothing checked


def test_check_finite_or_nan_non_numeric():
    with pytest.raises(ValueError, match=r"^mu_j must be numeric"):
        check_finite_or_nan(mu_j="x")


def test_check_finite_or_nan_message_compatible_with_merton_legacy_match():
    """test_merton_mc pins 'lam must be finite' for merton's own check; the helper keeps it."""
    with pytest.raises(ValueError, match="lam must be finite"):
        check_finite_or_nan(lam=np.inf)


# ---------------------------------------------------------------------------------------------
# integration: every existing call site of check_lognormal_inputs now rejects inf
# ---------------------------------------------------------------------------------------------

# (module, function, small-run kwargs) per pricer; Heston takes no sigma.
_PRICERS = {
    "black_scholes": ("black_scholes", "price", {}),
    "binomial": ("binomial", "price", dict(steps=50)),
    "finite_difference": ("finite_difference", "price", dict(n_space=41, n_time=20)),
    "monte_carlo": ("monte_carlo", "price", dict(n_paths=1000, seed=1)),
    "asian": ("monte_carlo", "asian_price", dict(n_paths=1000, seed=1)),
    "baw": ("approximations", "price", dict(method="baw")),
    "bjs": ("approximations", "price", dict(method="bjs")),
    "merton": ("merton", "price", {}),
    "merton_mc": ("merton", "price_mc", dict(n_paths=1000, seed=1)),
    "heston": ("heston", "price", {}),
    "heston_mc": ("heston", "price_mc", dict(n_paths=1000, n_steps=8, seed=1)),
}
_CASES = [(m, a) for m in _PRICERS for a in ("S", "K", "T", "sigma")
          if not (m.startswith("heston") and a == "sigma")]


@pytest.mark.parametrize("model, name", _CASES)
@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_pricers_reject_inf_naming_the_argument(model, name, bad):
    mod, fname, kw = _PRICERS[model]
    fn = getattr(importlib.import_module(f"dlab.models.{mod}"), fname)
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0)
    if model.startswith("heston"):
        args.pop("sigma")
    args[name] = bad
    with pytest.raises(ValueError, match=rf"{ARG_TEXT[name]} must be finite or NaN"):
        fn(**args, right="put", **kw)


def test_objects_and_solvers_reject_inf():
    from dlab import Market, Option, implied_vol
    with pytest.raises(ValueError, match=r"invalid Market: spot S must be finite"):
        Market(spot=np.inf, rate=0.05)
    with pytest.raises(ValueError, match=r"invalid Market: volatility sigma must be finite"):
        Market(spot=100.0, rate=0.05, sigma=np.array([0.2, np.inf]))
    with pytest.raises(ValueError, match=r"invalid Option: strike: strike K must be finite"):
        Option("call", np.inf, 1.0)
    with pytest.raises(ValueError,
                       match=r"invalid Option: expiry: time to expiry T must be finite"):
        Option("call", 100.0, np.inf)
    with pytest.raises(ValueError, match=r"time to expiry T must be finite"):
        Market(spot=100.0, rate=0.05).forward(np.inf)
    with pytest.raises(ValueError, match=r"spot S must be finite"):
        implied_vol(10.0, np.inf, 100.0, 1.0, 0.05)


def test_pricer_nan_input_still_propagates():
    from dlab.models import black_scholes
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = black_scholes.price(np.array([100.0, np.nan]), 100.0, 1.0, 0.05, 0.2, greeks=True)
    assert np.isnan(res.price[1]) and np.isfinite(res.price[0])
    assert np.isnan(res.greeks.delta[1]) and np.isfinite(res.greeks.delta[0])
