"""The Bachelier route of ``dlab.price`` (Phase 8 contract §2.2 BA-G16; §0.3 BA9; B1, G1).

``dlab.price(Option(K > 0), Market(sigma=None), model="bachelier", sigma_n=...)`` dispatches to
``dlab.models.bachelier.price`` in discounted spot space. Wiring tests compare the route with the functional
pricer (``test_wiring_*``); every wiring test is paired with an oracle check against the closed forms of
``_p8_oracle.bachelier`` (``price_spot``, ``greeks_spot``) and ``_p5_oracle.bachelier``.

Sources: contract §0.3 BA1, BA9, §2.1 (api.py), §2.2 BA-G16; plan §7 ("api: discounted spot space").
"""
from __future__ import annotations

import math

import numpy as np
import pytest

import dlab
from dlab import api
from dlab.core.instruments import Option
from dlab.core.market import Market
from dlab.models import bachelier
from dlab.tests import _p5_oracle
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

S, K, T, R, Q, SN = 100.0, 95.0, 0.5, 0.05, 0.02, 20.0
_FIELDS = ("delta", "gamma", "vega", "theta", "rho", "epsilon")


def _route(right="call", greeks=False, **kw):
    return dlab.price(Option(right, K, T), Market(S, R, Q), model="bachelier", greeks=greeks,
                      sigma_n=SN, **kw)


@pytest.mark.parametrize("right", ["call", "put"])
def test_wiring_route_equals_functional_pricer(right):
    got = _route(right, greeks=True)
    ref = bachelier.price(S, K, T, R, SN, Q, right, greeks=True)
    assert_close(got.price, ref.price, rtol=1e-14, label="price")
    for f in _FIELDS:
        assert_close(getattr(got.greeks, f), getattr(ref.greeks, f), rtol=1e-14, atol=1e-15, label=f)
    for k in ("dual_delta", "rho_b"):
        assert_close(got.greeks.extras[k], ref.greeks.extras[k], rtol=1e-14, label=k)
    assert got.measure == "Q-model:bachelier" and got.model_id == "bachelier"
    assert got.greeks.vega_kind == "normal_sigma"
    assert got.diagnostics["greek_space"] == "spot" and got.diagnostics["discounted"] is True


@pytest.mark.parametrize("right", ["call", "put"])
def test_route_matches_the_oracle(right):
    got = _route(right, greeks=True)
    F = S * math.exp((R - Q) * T)
    assert_close(got.price, O.price_spot(S, K, T, R, Q, SN, right), rtol=1e-13, label="p8 oracle")
    assert_close(got.price, _p5_oracle.bachelier(F, K, T, R, SN, right), rtol=1e-12, label="p5 oracle")
    g = O.greeks_spot(S, K, T, R, Q, SN, right)
    for f in _FIELDS:
        assert_close(getattr(got.greeks, f), g[f], rtol=1e-11, label=f)


def test_route_broadcasts_array_inputs_and_follows_r1():
    Ks = np.array([90.0, 100.0, 110.0])
    spots = np.array([[95.0], [105.0]])
    sn = np.array([15.0, 20.0, 25.0])
    got = dlab.price(Option("call", Ks, T), Market(spots, R, Q), model="bachelier", sigma_n=sn)
    assert got.price.shape == (2, 3)
    ref = O.price_spot(spots, Ks, T, R, Q, sn, "call")
    assert_close(got.price, ref, rtol=1e-13)
    # R1: all-0-d inputs give a Python float; a (1,) sigma_n alone makes the output (1,)
    assert isinstance(_route().price, float)
    one = dlab.price(Option("call", K, T), Market(S, R, Q), model="bachelier", sigma_n=np.array([SN]))
    assert isinstance(one.price, np.ndarray) and one.price.shape == (1,)
    assert_close(one.price, O.price_spot(S, K, T, R, Q, SN, "call"), rtol=1e-13)


def test_missing_sigma_n_raises_naming_it():
    with pytest.raises(ValueError, match="sigma_n"):
        dlab.price(Option("call", K, T), Market(S, R, Q), model="bachelier")


def test_market_sigma_set_raises_naming_it():
    with pytest.raises(ValueError, match=r"market\.sigma"):
        dlab.price(Option("call", K, T), Market(S, R, Q, sigma=0.2), model="bachelier", sigma_n=SN)


def test_american_style_raises():
    with pytest.raises(ValueError, match="European"):
        dlab.price(Option("put", K, T, style="american"), Market(S, R, Q), model="bachelier", sigma_n=SN)


def test_pass_through_keywords_and_higher_order():
    got = _route(greeks=True, higher_order=True)
    g = O.greeks_spot(S, K, T, R, Q, SN, "call")
    assert_close(got.greeks.vanna, g["vanna"], rtol=1e-11, label="vanna")
    assert_close(got.greeks.volga, g["volga"], rtol=1e-11, label="volga")


def test_invalid_sigma_n_is_refused_by_the_pricer():
    for bad, text in ((-1.0, "sigma_n"), (math.inf, "sigma_n"), (True, "sigma_n")):
        with pytest.raises(ValueError, match=text):
            dlab.price(Option("call", K, T), Market(S, R, Q), model="bachelier", sigma_n=bad)


def test_registration_tables():
    assert api._MODELS[-1] == "bachelier"
    assert "bachelier" in api._EUROPEAN_ONLY and "bachelier" in api._BROADCASTING
    assert "bachelier" not in api._NEEDS_SIGMA
    assert api._REQUIRED_PARAMS["bachelier"] == ("sigma_n",)
    # the earlier registrations are unchanged (contract §0.6)
    assert api._MODELS[:-1] == ("black_scholes", "binomial", "monte_carlo", "finite_difference", "baw",
                                "bjs", "merton", "heston")
    assert api._REQUIRED_PARAMS["heston"] == ("kappa", "theta", "xi", "rho", "v0")
    assert api._REQUIRED_PARAMS["merton"] == ("lam", "mu_j", "delta")


def test_zero_spot_is_priced_in_normal_space():
    """S = 0 is a valid Market (S >= 0) and an ordinary normal-model input (F = 0)."""
    got = dlab.price(Option("put", 5.0, 1.0), Market(0.0, 0.0, 0.0), model="bachelier", sigma_n=3.0)
    assert_close(got.price, O.price_spot(0.0, 5.0, 1.0, 0.0, 0.0, 3.0, "put"), rtol=1e-13)


@pytest.mark.parametrize("bad", [{"sigma": 0.2}, {"seed": 3}, {"n_paths": 10}])
def test_unknown_keyword_raises_value_error_naming_it(bad):
    """Review fix R1-BA-04: an unknown keyword on the route is invalid input (AGENTS.md input policy: ValueError
    naming the argument), not a raw TypeError from the pricer; ``sigma`` points to ``sigma_n``."""
    (name,) = bad
    with pytest.raises(ValueError, match=name) as err:
        _route(**bad)
    if name == "sigma":
        assert "sigma_n" in str(err.value)
