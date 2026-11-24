"""Tests for dlab.exposure.pricing (Phase 3 contract §1.7; L4a, L8, L10, L11, L12).

The book revaluation adapter: PricerSpec / PricingPolicy validation, the vol state per model
(BS IV for GBM engines, params["sigma"] for Merton, v0 for Heston), dispatch (the BS fast path,
broadcasting and per-cell engines, callables), engine-failure isolation, NaN propagation, Dirac
cells, Greek modes, seeds (L12) and snapshot_states / price_snapshot. Goldens come from direct
calls of the public engines (dlab.price, numerical_greeks: the contract's equality checks) or
from the independent closed form ``tests/_p3_oracle.py``.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
import pytest

import dlab
from dlab.core.instruments import Option
from dlab.core.market import Market
from dlab.core.result import FIRST_ORDER, GREEK_FIELDS
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import (
    RESERVED_PARAMS,
    VOL_BASES_BUILTIN,
    BookPrices,
    PricerSpec,
    PricingPolicy,
    position_seed,
    price_positions,
    price_snapshot,
    resolve_book_seed,
    snapshot_states,
)
from dlab.greeks import bsm
from dlab.greeks.numerical import numerical_greeks
from dlab.tests import _p3_books as books
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

T_FRI = books.T_FRI
EXP_6M = books.instant_after(T_FRI, 0.5)
HESTON = dict(books.HESTON_PARAMS)
MERTON = dict(books.MERTON_PARAMS)
ORDER2 = FIRST_ORDER + ("vanna", "volga", "charm", "veta")


def _opt_book(rows, *, as_of=T_FRI):
    """rows: (pid, right, K, tau, style[, underlying])."""
    pid = [r[0] for r in rows]
    return Book.from_arrays(position_id=pid, instrument_id=[f"I-{p}" for p in pid],
                            underlying_id=[r[5] if len(r) > 5 else "U" for r in rows],
                            quantity=1.0, as_of=as_of, right=[r[1] for r in rows],
                            strike=[r[2] for r in rows], expiry=[r[3] for r in rows],
                            style=[r[4] for r in rows])


# ============================================================================ PricerSpec

def test_pricer_spec_derived_labels():
    cases = {
        "black_scholes": ("black_scholes", "Q", "sigma", "bs_iv", False),
        "binomial": ("binomial:crr", "Q", "sigma", "bs_iv", False),
        "finite_difference": ("finite_difference:crank_nicolson", "Q", "sigma", "bs_iv", False),
        "monte_carlo": ("monte_carlo", "Q", "sigma", "bs_iv", True),
        "baw": ("baw", "Q", "sigma", "bs_iv", False),
        "bjs": ("bjs", "Q", "sigma", "bs_iv", False),
    }
    for model, want in cases.items():
        s = PricerSpec(model)
        assert (s.model_id, s.measure, s.vega_kind, s.vol_basis, s.stochastic) == want, model
        assert s.vol_state is None
    lr = PricerSpec("binomial", {"steps": 201, "method": "lr"})
    assert lr.model_id == "binomial:lr"
    m = PricerSpec("merton", MERTON)
    assert (m.model_id, m.measure, m.vega_kind, m.vol_basis) == (
        "merton", "Q-model:merton", "sigma", "model:merton:sigma")
    assert m.vol_state == MERTON["sigma"]
    h = PricerSpec("heston", HESTON)
    assert (h.model_id, h.measure, h.vega_kind, h.vol_basis) == (
        "heston", "Q-model:heston", "sqrt_v0", "model:heston:sqrt_v0")
    assert_close(h.vol_state, math.sqrt(HESTON["v0"]), rtol=1e-15)
    assert set(VOL_BASES_BUILTIN) == {"bs_iv", "model:merton:sigma", "model:heston:sqrt_v0"}
    assert RESERVED_PARAMS == ("S", "K", "T", "r", "q", "right", "style", "greeks", "seed")


def test_pricer_spec_params_are_a_read_only_copy():
    p = {"steps": 201}
    s = PricerSpec("binomial", p)
    p["steps"] = 5
    assert s.params["steps"] == 201
    with pytest.raises(TypeError):
        s.params["steps"] = 3                                # type: ignore[index]


@pytest.mark.parametrize("kwargs, text", [
    (dict(model="black_scholes", params={"seed": 1}), "seed"),
    (dict(model="binomial", params={"S": 100.0}), "S"),
    (dict(model="binomial", params={"right": "call"}), "right"),
    (dict(model="black_scholes", params={"sigma": 0.2}), "sigma"),
    (dict(model="heston", params={**HESTON, "sigma": 0.2}), "sigma"),
    (dict(model="heston", params={k: v for k, v in HESTON.items() if k != "v0"}), "v0"),
    (dict(model="heston", params={k: v for k, v in HESTON.items() if k != "xi"}), "xi"),
    (dict(model="heston", params={**HESTON, "rho": -1.5}), "rho"),
    (dict(model="merton", params={k: v for k, v in MERTON.items() if k != "sigma"}), "sigma"),
    (dict(model="merton", params={k: v for k, v in MERTON.items() if k != "lam"}), "lam"),
    (dict(model="merton", params={**MERTON, "sigma": -0.1}), "sigma"),
    (dict(model="merton", params={**MERTON, "lam": -1.0}), "lam"),
    (dict(model="binomial", params={"stepz": 3}), "stepz"),
    (dict(model="baw", params={"method": "bjs"}), "method"),
    (dict(model="black_scholes", params={"order": 2}), "order"),
    (dict(model="sabr"), "model"),
    (dict(model="black_scholes", greeks="exact"), "greeks"),
    (dict(model="black_scholes", bumps={"spot_rel": 1e-3}), "bumps"),
    (dict(model="black_scholes", measure="Q-model:x"), "measure"),
    (dict(model="heston", params=HESTON, vega_kind="sigma"), "vega_kind"),
    (dict(model="merton", params=MERTON, vol_basis="bs_iv"), "vol_basis"),
    (dict(model="monte_carlo", stochastic=False), "stochastic"),
])
def test_pricer_spec_validation(kwargs, text):
    with pytest.raises(ValueError, match=text):
        PricerSpec(**kwargs)


def _oracle_callable(S, K, T, r, sigma, q, right, **kw):
    return orc.price(S, K, T, r, sigma, q, right)


def test_callable_spec_rules():
    s = PricerSpec(_oracle_callable, model_id="oracle_bs", measure="Q")
    assert (s.vega_kind, s.vol_basis, s.stochastic) == ("sigma", "bs_iv", False)
    with pytest.raises(ValueError, match="model_id"):
        PricerSpec(_oracle_callable, measure="Q")
    with pytest.raises(ValueError, match="measure"):
        PricerSpec(_oracle_callable, model_id="x")
    with pytest.raises(ValueError, match="measure"):
        PricerSpec(_oracle_callable, model_id="x", measure="P")         # a pricer is not P
    with pytest.raises(ValueError, match="traded"):                     # nor a traded quote:
        PricerSpec(_oracle_callable, model_id="x", measure="traded")    # GP-27 (review R1-04)
    for ok in ("Q-model:x", "Q-model-free"):
        assert PricerSpec(_oracle_callable, model_id="x", measure=ok).measure == ok
    with pytest.raises(ValueError, match="sigma"):                       # bs_iv: sigma from IV
        PricerSpec(_oracle_callable, model_id="x", measure="Q", params={"sigma": 0.2})
    with pytest.raises(ValueError, match="sigma"):                       # model basis: required
        PricerSpec(_oracle_callable, model_id="x", measure="Q-model:x", vol_basis="model:x:s")
    with pytest.raises(ValueError, match="vega_kind"):
        PricerSpec(_oracle_callable, model_id="x", measure="Q", vega_kind="sqrt_v0")
    c = PricerSpec(_oracle_callable, model_id="x", measure="Q-model:x", vol_basis="model:x:s",
                   params={"sigma": 0.3})
    assert c.vol_state == 0.3 and c.vol_basis == "model:x:s"


def test_pricing_policy_validation():
    with pytest.raises(ValueError, match="american"):
        PricingPolicy(european=PricerSpec("baw"))
    with pytest.raises(ValueError, match="European"):
        PricingPolicy(american=PricerSpec("black_scholes"))
    with pytest.raises(ValueError, match="PricerSpec"):
        PricingPolicy(by_position={"P1": "black_scholes"})
    with pytest.raises(ValueError, match="by_underlying"):
        PricingPolicy(by_underlying={" U": PricerSpec()})
    pol = PricingPolicy(by_position={"P1": PricerSpec("binomial")})
    assert pol.american is None and pol.european.model == "black_scholes"
    with pytest.raises(TypeError):
        pol.by_position["P2"] = PricerSpec()                            # type: ignore[index]


# ============================================================================ seeds (L12)

def test_resolve_book_seed_table():
    assert resolve_book_seed(7) == (7, {"seed_drawn": False, "seed_from_generator": False})
    assert resolve_book_seed(np.int64(3))[0] == 3
    base, info = resolve_book_seed(None)
    assert isinstance(base, int) and base >= 0 and info["seed_drawn"] is True
    g = np.random.default_rng(5)
    ref = int.from_bytes(np.random.default_rng(5).bytes(16), "little")
    base_g, info_g = resolve_book_seed(g)
    assert base_g == ref and info_g["seed_from_generator"] is True
    for bad in (True, -1, 1.5, "1"):
        with pytest.raises(ValueError):
            resolve_book_seed(bad)


def test_position_seed_is_128_bit_blake2b():
    ref = int.from_bytes(hashlib.blake2b("42\x1fP-7".encode("utf-8"), digest_size=16).digest(),
                         "little")
    assert position_seed(42, "P-7") == ref
    assert position_seed(42, "P-7") != position_seed(43, "P-7") != position_seed(42, "P-8")


# ============================================================================ BS fast path

def test_one_row_bs_book_equals_option_revalue_and_dlab_price():
    snap = books.snapshot_a()
    book = books.book_a()
    one = book.select([0])
    bp = price_snapshot(one, snap, greeks=True)
    opt = books.book_a_options()[0]
    ref = opt.revalue(snap, greeks=True)
    direct = dlab.price(opt.at(snap.as_of), snap.market_for(opt), greeks=True)
    assert isinstance(bp, BookPrices) and bp.value.shape == (1,)
    for r in (ref, direct):
        assert_close(bp.value[0], r.price, rtol=1e-14)
        for f in FIRST_ORDER:
            assert_close(getattr(bp.greeks, f)[0], getattr(r.greeks, f), rtol=1e-14, label=f)
        assert_close(bp.greeks.extras["rho_b"][0], r.greeks.extras["rho_b"], rtol=1e-14)
    assert list(bp.measure) == ["Q"] and list(bp.model_id) == ["black_scholes"]
    assert list(bp.vega_kind) == ["sigma"] and list(bp.vol_basis) == ["bs_iv"]
    assert np.all(np.isnan(bp.stderr))
    assert not bp.flags["engine_error"].any() and not bp.flags["dirac_cell"].any()
    assert bp.greeks.vanna is None                                # order 1: higher fields None


def test_bs_path_equals_per_position_loop_and_the_oracle():
    rng = np.random.default_rng(11)
    n = 40
    K = 100.0 * np.exp(rng.uniform(-0.3, 0.3, n))
    T = rng.uniform(0.05, 2.0, n)
    sig = rng.uniform(0.1, 0.6, n)
    q = rng.uniform(0.0, 0.04, n)
    S = rng.uniform(80.0, 120.0, n)
    right = np.where(rng.random(n) < 0.5, "call", "put")
    book = Book.from_arrays(position_id=[f"P{i}" for i in range(n)],
                            instrument_id=[f"I{i}" for i in range(n)], underlying_id="U",
                            quantity=rng.integers(-5, 6, n).astype(float), as_of=T_FRI,
                            right=right, strike=K, expiry=T)
    bp = price_positions(book, S=S, tau=T, r=0.03, sigma=sig, q=q, greeks=True, order=2)
    for i in range(n):
        ref = bsm.price(S[i], K[i], T[i], 0.03, sig[i], q[i], right[i], greeks=True, order=2)
        assert_close(bp.value[i], ref.price, rtol=1e-13, atol=1e-300)
        for f in ORDER2:
            assert_close(getattr(bp.greeks, f)[i], getattr(ref.greeks, f), rtol=1e-13,
                         atol=1e-300, label=f)
    og = orc.greeks(S, K, T, 0.03, sig, q, right)
    assert_close(bp.value, og["value"], rtol=1e-10, atol=1e-12)
    for f in ORDER2:
        assert_close(getattr(bp.greeks, f), og[f], rtol=1e-8, atol=1e-10, label=f)
    assert_close(bp.greeks.extras["rho_b"], og["rho_b"], rtol=1e-8, atol=1e-10)


def test_cell_axis_broadcasts_and_shapes():
    book = _opt_book([("A", "call", 100.0, 0.5, "european"), ("B", "put", 95.0, 0.25,
                                                               "european")])
    S = np.array([[90.0], [100.0], [110.0]])
    bp = price_positions(book, S=S, tau=book.expiry, r=0.01, sigma=[0.2, 0.3], q=0.0,
                         greeks=True)
    assert bp.value.shape == (3, 2) and bp.greeks.delta.shape == (3, 2)
    assert bp.flags["engine_error"].shape == (3, 2) and bp.measure.shape == (2,)
    ref = orc.price(S, [100.0, 95.0], [0.5, 0.25], 0.01, [0.2, 0.3], 0.0, ["call", "put"])
    assert_close(bp.value, ref, rtol=1e-12)
    with pytest.raises(ValueError):
        price_positions(book, S=np.ones(3), tau=0.5, r=0.0, sigma=0.2, q=0.0)


# ============================================================================ validation

def test_input_validation_raises_before_pricing():
    book = _opt_book([("A", "call", 100.0, 0.5, "european"), ("B", "put", 95.0, 0.25,
                                                               "european")])
    kw = dict(S=100.0, tau=[0.5, 0.25], r=0.01, sigma=0.2, q=0.0)
    with pytest.raises(ValueError, match="B"):
        price_positions(book, **{**kw, "tau": [0.5, -0.01]})
    with pytest.raises(ValueError, match="S"):
        price_positions(book, **{**kw, "S": [100.0, -1.0]})
    with pytest.raises(ValueError, match="sigma"):
        price_positions(book, **{**kw, "sigma": [0.2, -0.1]})
    for name in ("S", "tau", "r", "sigma", "q"):
        with pytest.raises(ValueError, match=name):
            price_positions(book, **{**kw, name: np.inf})
    with pytest.raises(ValueError, match="greeks"):
        price_positions(book, **kw, greeks="yes")
    with pytest.raises(ValueError, match="order"):
        price_positions(book, **kw, greeks=True, order=4)
    with pytest.raises(ValueError, match="Book"):
        price_positions("book", **kw)
    with pytest.raises(ValueError, match="PricingPolicy"):
        price_positions(book, **kw, policy=PricerSpec())


def test_american_row_without_american_spec_raises():
    book = _opt_book([("E", "call", 100.0, 0.5, "european"), ("AM", "put", 100.0, 0.5,
                                                                "american")])
    with pytest.raises(ValueError, match="AM"):
        price_positions(book, S=100.0, tau=0.5, r=0.05, sigma=0.2, q=0.0)
    # a black_scholes spec routed to the American row by position also raises up front
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 51}),
                        by_position={"AM": PricerSpec("black_scholes")})
    with pytest.raises(ValueError, match="AM"):
        price_positions(book, S=100.0, tau=0.5, r=0.05, sigma=0.2, q=0.0, policy=pol)


# ============================================================================ mixed book

def _mixed():
    book = Book.from_arrays(
        position_id=["BS", "AM", "MJ", "EQ"], instrument_id=["I-BS", "I-AM", "I-MJ", "I-EQ"],
        underlying_id="U", quantity=[2.0, -3.0, 1.0, 50.0], as_of=T_FRI,
        kind=["option", "option", "option", "equity"], right=["call", "put", "call", ""],
        style=["european", "american", "european", "european"],
        strike=[100.0, 105.0, 95.0, np.nan], expiry=[0.5, 0.75, 0.4, np.nan])
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}),
                        by_position={"MJ": PricerSpec("merton", MERTON)})
    return book, pol


def test_mixed_book_prices_in_one_call_and_matches_direct_engines():
    book, pol = _mixed()
    S, r, q = 101.0, 0.04, 0.01
    sig = np.array([0.21, 0.27, np.nan, np.nan])          # Merton and equity ignore sigma
    bp = price_positions(book, S=S, tau=book.expiry, r=r, sigma=sig, q=q, policy=pol,
                         greeks=True)
    bs = dlab.price(Option("call", 100.0, 0.5), Market(S, r, q, 0.21), greeks=True)
    am = dlab.price(Option("put", 105.0, 0.75, "american"), Market(S, r, q, 0.27),
                    model="binomial", greeks=True, steps=201)
    mj = dlab.price(Option("call", 95.0, 0.4), Market(S, r, q, MERTON["sigma"]), model="merton",
                    greeks=True, **{k: v for k, v in MERTON.items() if k != "sigma"})
    assert_close(bp.value, [bs.price, am.price, mj.price, S], rtol=1e-14)
    for f in ("delta", "gamma", "vega", "theta", "rho"):
        assert_close(getattr(bp.greeks, f)[:3],
                     [getattr(bs.greeks, f), getattr(am.greeks, f), getattr(mj.greeks, f)],
                     rtol=1e-14, label=f)
    # auto: the engine fields first, epsilon from numerical_greeks for the non-BS rows
    eps_am = numerical_greeks("binomial", S, 105.0, 0.75, r, 0.27, q, "put", style="american",
                              names=("epsilon",), model_kwargs={"steps": 201})
    eps_mj = numerical_greeks("merton", S, 95.0, 0.4, r, MERTON["sigma"], q, "call",
                              names=("epsilon",),
                              model_kwargs={k: v for k, v in MERTON.items() if k != "sigma"})
    assert_close(bp.greeks.epsilon[1], eps_am.epsilon, rtol=1e-12)
    assert_close(bp.greeks.epsilon[2], eps_mj.epsilon, rtol=1e-12)
    assert_close(bp.greeks.extras["rho_b"][:3],
                 [bs.greeks.extras["rho_b"], am.greeks.rho + eps_am.epsilon,
                  mj.greeks.rho + eps_mj.epsilon], rtol=1e-12)
    # equity identities and per-position labels
    assert bp.greeks.delta[3] == 1.0
    for f in FIRST_ORDER[1:]:
        assert getattr(bp.greeks, f)[3] == 0.0
    assert list(bp.measure) == ["Q", "Q", "Q-model:merton", "traded"]
    assert list(bp.model_id) == ["black_scholes", "binomial:crr", "merton", "equity"]
    assert list(bp.vega_kind) == ["sigma", "sigma", "sigma", ""]
    assert list(bp.vol_basis) == ["bs_iv", "bs_iv", "model:merton:sigma", ""]
    assert not any(bp.greeks_missing[f].any() for f in FIRST_ORDER)


def test_analytic_mode_marks_missing_fields_and_numerical_mode_fills_them():
    book = _opt_book([("AM", "put", 105.0, 0.75, "american")])
    an = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}, greeks="analytic"))
    bp = price_positions(book, S=101.0, tau=0.75, r=0.04, sigma=0.27, q=0.01, policy=an,
                         greeks=True, order=2)
    for f in ("epsilon", "vanna", "volga", "charm", "veta"):
        assert bp.greeks_missing[f][0] and np.isnan(getattr(bp.greeks, f)[0]), f
    assert bp.greeks_missing["rho_b"][0] and np.isnan(bp.greeks.extras["rho_b"][0])
    assert not bp.greeks_missing["delta"][0] and np.isfinite(bp.greeks.delta[0])
    assert not bp.flags["engine_error"].any()                     # missing is not an error
    nu = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}, greeks="numerical"))
    bn = price_positions(book, S=101.0, tau=0.75, r=0.04, sigma=0.27, q=0.01, policy=nu,
                         greeks=True, order=2)
    ref = numerical_greeks("binomial", 101.0, 105.0, 0.75, 0.04, 0.27, 0.01, "put",
                           style="american", names=ORDER2, model_kwargs={"steps": 201})
    for f in ORDER2:
        assert_close(getattr(bn.greeks, f)[0], getattr(ref, f), rtol=1e-12, label=f)
        assert not bn.greeks_missing[f][0]


# ============================================================================ Heston / Merton (L4a)

def test_heston_row_prices_without_snapshot_iv_and_ignores_it():
    book = _opt_book([("H1", "call", 105.0, 0.5, "european")])
    pol = PricingPolicy(by_position={"H1": PricerSpec("heston", HESTON)})
    snap = MarketSnapshot(T_FRI, {"U": 100.0}, 0.03, div_yield={"U": 0.01})
    bp = price_snapshot(book, snap, policy=pol, greeks=True)
    opt = Option("call", 105.0, 0.5, instrument_id="I-H1", underlying_id="U")
    ref = opt.revalue(snap, model="heston", greeks=True, **HESTON)
    assert_close(bp.value[0], ref.price, rtol=1e-14)
    assert_close(bp.greeks.vega[0], ref.greeks.vega, rtol=1e-14)
    kw = {k: v for k, v in HESTON.items() if k != "v0"}
    eps = numerical_greeks("heston", 100.0, 105.0, 0.5, 0.03, math.sqrt(HESTON["v0"]), 0.01,
                           "call", names=("epsilon",), model_kwargs=kw)
    assert_close(bp.greeks.epsilon[0], eps.epsilon, rtol=1e-12)
    assert list(bp.vega_kind) == ["sqrt_v0"] and list(bp.vol_basis) == ["model:heston:sqrt_v0"]
    assert bp.greeks.vega_kind == "sqrt_v0" and list(bp.measure) == ["Q-model:heston"]
    st = snapshot_states(book, snap, policy=pol)
    assert_close(st["sigma"][0], math.sqrt(HESTON["v0"]), rtol=1e-15)
    for iv in (0.5, 0.05):                                    # a snapshot IV changes nothing
        snap_iv = MarketSnapshot(T_FRI, {"U": 100.0}, 0.03, div_yield={"U": 0.01},
                                 implied_vol={"I-H1": iv})
        b2 = price_snapshot(book, snap_iv, policy=pol, greeks=True)
        assert_close(b2.value, bp.value, rtol=1e-15)
        assert_close(b2.greeks.epsilon, bp.greeks.epsilon, rtol=1e-15)


def test_merton_vol_state_comes_from_params():
    book = _opt_book([("M1", "put", 95.0, 0.4, "european")])
    pol = PricingPolicy(by_position={"M1": PricerSpec("merton", MERTON)})
    vals = []
    for iv in (None, 0.15, 0.6):
        snap = MarketSnapshot(T_FRI, {"U": 100.0}, 0.03, div_yield={"U": 0.0},
                              implied_vol={} if iv is None else {"I-M1": iv})
        vals.append(price_snapshot(book, snap, policy=pol).value[0])
    assert_close(vals[1:], vals[0], rtol=1e-15)
    ref = dlab.price(Option("put", 95.0, 0.4), Market(100.0, 0.03, 0.0, MERTON["sigma"]),
                     model="merton", **{k: v for k, v in MERTON.items() if k != "sigma"})
    assert_close(vals[0], ref.price, rtol=1e-14)
    with pytest.raises(ValueError, match="sigma"):
        PricerSpec("merton", {k: v for k, v in MERTON.items() if k != "sigma"})


# ============================================================================ failures and NaN

def test_engine_error_isolated_to_its_cell():
    book = _opt_book([("AM", "put", 100.0, 0.5, "american")])
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}))
    sig = np.array([[0.2], [0.05], [0.001]])
    bp = price_positions(book, S=100.0, tau=0.5, r=0.05, sigma=sig, q=0.0, policy=pol)
    assert np.isfinite(bp.value[:2, 0]).all() and np.isnan(bp.value[2, 0])
    assert list(bp.flags["engine_error"][:, 0]) == [False, False, True]
    errs = bp.diagnostics["engine_errors"]
    assert len(errs) == 1 and bp.diagnostics["n_engine_errors"] == 1
    pid, cell, msg = errs[0]
    assert pid == "AM" and cell == (2,) and "no-arbitrage" in msg
    for k in (0, 1):
        ref = dlab.price(Option("put", 100.0, 0.5, "american"), Market(100.0, 0.05, 0.0,
                                                                     float(sig[k, 0])),
                         model="binomial", steps=201)
        assert_close(bp.value[k, 0], ref.price, rtol=1e-14)
    # with Greeks the failing cell is NaN too, and still a single error entry
    bg = price_positions(book, S=100.0, tau=0.5, r=0.05, sigma=sig, q=0.0, policy=pol,
                         greeks=True)
    assert np.isnan(bg.greeks.delta[2, 0]) and np.isfinite(bg.greeks.epsilon[:2, 0]).all()
    assert bg.diagnostics["n_engine_errors"] == 1


def test_nan_input_gives_nan_without_calling_the_engine():
    book = _opt_book([("BS", "call", 100.0, 0.5, "european"),
                      ("AM", "put", 100.0, 0.5, "american")])
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 101}))
    bp = price_positions(book, S=100.0, tau=0.5, r=0.05, sigma=0.2, q=[0.02, np.nan],
                         policy=pol, greeks=True)
    assert np.isfinite(bp.value[0]) and np.isnan(bp.value[1])
    assert np.isnan(bp.greeks.delta[1]) and np.isnan(bp.stderr[1])
    assert not bp.flags["engine_error"].any()
    assert bp.diagnostics["n_engine_errors"] == 0


def test_dirac_cells_are_flagged_not_engine_errors():
    book = _opt_book([("K", "call", 100.0, 0.0, "european"),
                      ("Z", "call", 100.0, 0.5, "european")])
    # T = 0 at S = K (Dirac gamma); sigma = 0 at the forward kink (r = q)
    bp = price_positions(book, S=100.0, tau=[0.0, 0.5], r=0.02, sigma=[0.2, 0.0], q=0.02,
                         greeks=True)
    assert np.isfinite(bp.value).all()
    assert np.isnan(bp.greeks.gamma).all()
    assert list(bp.flags["dirac_cell"]) == [True, True]
    assert not bp.flags["engine_error"].any()


def test_equity_rows_use_spot_only():
    book = Book.from_arrays(position_id=["E1", "E2"], instrument_id=["S1", "S2"],
                            underlying_id=["U", "V"], quantity=[10.0, -3.0], as_of=T_FRI,
                            kind="equity", style="")
    bp = price_positions(book, S=[50.0, np.nan], tau=np.nan, r=np.nan, sigma=np.nan, q=np.nan,
                         greeks=True, order=3)
    assert bp.value[0] == 50.0 and np.isnan(bp.value[1])
    assert bp.greeks.delta[0] == 1.0
    for f in GREEK_FIELDS[1:]:
        assert getattr(bp.greeks, f)[0] == 0.0, f
    assert bp.greeks.extras["rho_b"][0] == 0.0
    assert list(bp.measure) == ["traded", "traded"] and list(bp.model_id) == ["equity"] * 2
    assert list(bp.vega_kind) == ["", ""] and list(bp.vol_basis) == ["", ""]


def test_model_parameter_rows_ignore_the_caller_sigma():
    book = _opt_book([("M1", "put", 95.0, 0.4, "european")])
    pol = PricingPolicy(by_position={"M1": PricerSpec("merton", MERTON)})
    a = price_positions(book, S=100.0, tau=0.4, r=0.03, sigma=np.nan, q=0.0, policy=pol)
    b = price_positions(book, S=100.0, tau=0.4, r=0.03, sigma=-5.0, q=0.0, policy=pol)
    assert np.isfinite(a.value[0])
    assert_close(b.value, a.value, rtol=1e-15)


# ============================================================================ policy precedence

def test_policy_precedence_position_instrument_underlying_style():
    book = Book.from_arrays(
        position_id=["P1", "P2", "P3", "P4", "P5"],
        instrument_id=["I1", "I2", "I3", "I4", "I5"],
        underlying_id=["U", "U", "U", "V", "U"], quantity=1.0, as_of=T_FRI,
        kind=["option"] * 4 + ["equity"], right=["call", "call", "put", "call", ""],
        strike=[100.0, 100.0, 100.0, 100.0, np.nan], expiry=[0.5, 0.5, 0.5, 0.5, np.nan])
    pol = PricingPolicy(by_underlying={"U": PricerSpec("binomial", {"steps": 31,
                                                                    "method": "lr"})},
                        by_instrument={"I2": PricerSpec("binomial", {"steps": 31})},
                        by_position={"P3": PricerSpec("merton", MERTON), "P5": PricerSpec()})
    bp = price_positions(book, S=100.0, tau=0.5, r=0.01, sigma=0.2, q=0.0, policy=pol)
    assert list(bp.model_id) == ["binomial:lr", "binomial:crr", "merton", "black_scholes",
                                 "equity"]
    specs = pol.resolve(book)
    assert specs[0].model_id == "binomial:lr" and specs[4] is None


# ============================================================================ callables

def test_callable_spec_values_and_numerical_greeks():
    book = _opt_book([("C1", "call", 100.0, 0.5, "european"), ("C2", "put", 90.0, 1.0,
                                                                "european")])
    pol = PricingPolicy(european=PricerSpec(_oracle_callable, model_id="oracle_bs",
                                            measure="Q"))
    bp = price_positions(book, S=[[100.0], [105.0]], tau=book.expiry, r=0.02, sigma=0.25,
                         q=0.01, policy=pol, greeks=True)
    S = np.array([[100.0], [105.0]])
    ref = orc.greeks(S, [100.0, 90.0], [0.5, 1.0], 0.02, 0.25, 0.01, ["call", "put"])
    assert_close(bp.value, ref["value"], rtol=1e-15)
    for f in FIRST_ORDER:
        assert_close(getattr(bp.greeks, f), ref[f], rtol=1e-5, atol=1e-7, label=f)
    assert list(bp.model_id) == ["oracle_bs", "oracle_bs"]
    # a model-parameter callable reads its vol state from params, never the caller's sigma
    calls = []

    def f2(S, K, T, r, sigma, q, right, **kw):
        calls.append(np.asarray(sigma).copy())
        return orc.price(S, K, T, r, sigma, q, right)

    pol2 = PricingPolicy(european=PricerSpec(f2, params={"sigma": 0.3}, model_id="m2",
                                             measure="Q-model:m2", vol_basis="model:m2:sigma"))
    b2 = price_positions(book, S=100.0, tau=book.expiry, r=0.02, sigma=np.nan, q=0.01,
                         policy=pol2)
    assert_close(b2.value, orc.price(100.0, [100.0, 90.0], [0.5, 1.0], 0.02, 0.3, 0.01,
                                     ["call", "put"]), rtol=1e-15)
    assert all(np.all(c == 0.3) for c in calls)
    assert list(b2.vol_basis) == ["model:m2:sigma"] * 2 and list(b2.measure) == ["Q-model:m2"] * 2


# ============================================================================ seeds in pricing

def _mc_book(order):
    pids = ["MC-A", "MC-B", "BS-C"]
    idx = order
    return Book.from_arrays(position_id=[pids[i] for i in idx],
                            instrument_id=[f"I{pids[i]}" for i in idx], underlying_id="U",
                            quantity=1.0, as_of=T_FRI,
                            right=[["call", "put", "call"][i] for i in idx],
                            strike=[[100.0, 95.0, 100.0][i] for i in idx], expiry=0.5)


MC_POL = PricingPolicy(by_position={"MC-A": PricerSpec("monte_carlo", {"n_paths": 4000}),
                                    "MC-B": PricerSpec("monte_carlo", {"n_paths": 4000})})


def test_monte_carlo_is_reproducible_and_order_independent():
    b1 = _mc_book([0, 1, 2])
    p1 = price_positions(b1, S=100.0, tau=0.5, r=0.03, sigma=0.2, q=0.0, policy=MC_POL)
    p2 = price_positions(b1, S=100.0, tau=0.5, r=0.03, sigma=0.2, q=0.0, policy=MC_POL)
    assert_close(p2.value, p1.value, rtol=1e-15)
    b3 = _mc_book([2, 1, 0])
    p3 = price_positions(b3, S=100.0, tau=0.5, r=0.03, sigma=0.2, q=0.0, policy=MC_POL)
    assert_close(p3.value[::-1], p1.value, rtol=1e-15)
    seeds = p1.diagnostics["position_seeds"]
    assert set(seeds) == {"MC-A", "MC-B"} and seeds["MC-A"] == position_seed(0, "MC-A")
    assert p1.diagnostics["seed"] == 0 and p1.diagnostics["crn"] is True
    assert np.isfinite(p1.stderr[:2]).all() and np.isnan(p1.stderr[2])
    assert p1.value[0] != p1.value[1]
    ref = dlab.price(Option("call", 100.0, 0.5), Market(100.0, 0.03, 0.0, 0.2),
                     model="monte_carlo", n_paths=4000, seed=position_seed(0, "MC-A"))
    assert_close(p1.value[0], ref.price, rtol=1e-15)


def test_seed_none_replays_and_generator_resolves_once():
    b = _mc_book([0, 1, 2])
    p = price_positions(b, S=100.0, tau=0.5, r=0.03, sigma=0.2, q=0.0, policy=MC_POL,
                        seed=None)
    assert p.diagnostics["seed_drawn"] is True
    replay = price_positions(b, S=100.0, tau=0.5, r=0.03, sigma=0.2, q=0.0, policy=MC_POL,
                             seed=p.diagnostics["seed"])
    assert_close(replay.value, p.value, rtol=1e-15)
    g = np.random.default_rng(3)
    pg = price_positions(b, S=100.0, tau=0.5, r=0.03, sigma=0.2, q=0.0, policy=MC_POL, seed=g)
    base = pg.diagnostics["seed"]
    assert base == int.from_bytes(np.random.default_rng(3).bytes(16), "little")
    assert pg.diagnostics["seed_from_generator"] is True
    again = price_positions(b, S=100.0, tau=0.5, r=0.03, sigma=0.2, q=0.0, policy=MC_POL,
                            seed=base)
    assert_close(again.value, pg.value, rtol=1e-15)
    assert pg.diagnostics["position_seeds"]["MC-B"] == position_seed(base, "MC-B")


# ============================================================================ snapshot states

def test_snapshot_states_and_price_snapshot():
    book, snap = books.book_a(), books.snapshot_a()
    st = snapshot_states(book, snap)
    assert set(st) >= {"S", "tau", "r", "sigma", "q", "tau_source", "vol_basis", "diagnostics"}
    assert_close(st["S"], [100.0, 100.0, 100.0], rtol=1e-15)
    assert_close(st["tau"][:2], [0.5, 0.5], rtol=1e-15)
    assert np.isnan(st["tau"][2])
    assert_close(st["sigma"][:2], [0.20, 0.22], rtol=1e-15)
    assert np.isnan(st["sigma"][2])
    assert_close(st["q"][:2], [0.02, 0.02], rtol=1e-15)
    assert np.isnan(st["q"][2])
    assert_close(st["r"], 0.05, rtol=1e-15)
    assert list(st["tau_source"]) == ["expiry_at", "expiry_at", ""]
    assert list(st["vol_basis"]) == ["bs_iv", "bs_iv", ""]
    bp = price_snapshot(book, snap, greeks=True, order=2)
    for i, opt in enumerate(books.book_a_options()):
        assert_close(bp.value[i], opt.revalue(snap).price, rtol=1e-14)
    assert bp.value[2] == 100.0
    assert list(bp.diagnostics["tau_source"]) == ["expiry_at", "expiry_at", ""]


def test_snapshot_states_missing_inputs():
    book = books.book_a()
    bare = MarketSnapshot(T_FRI, {"A": 100.0}, 0.05, div_yield={"A": 0.02},
                          implied_vol={"A-C-100": 0.2})
    with pytest.raises(ValueError, match="A-P-95"):
        snapshot_states(book, bare)
    st = snapshot_states(book, bare, missing="nan")
    assert np.isnan(st["sigma"][1]) and st["sigma"][0] == 0.2
    assert st["diagnostics"]["missing"]["implied_vol"] == ["A-P-95"]
    no_q = MarketSnapshot(T_FRI, {"A": 100.0}, 0.05, implied_vol={"A-C-100": 0.2,
                                                                   "A-P-95": 0.22})
    with pytest.raises(ValueError, match="A"):
        snapshot_states(book, no_q)
    st2 = snapshot_states(book, no_q, missing="nan")
    assert np.isnan(st2["q"][:2]).all() and st2["diagnostics"]["missing"]["div_yield"] == ["A"]
    no_s = MarketSnapshot(T_FRI, {"Z": 1.0}, 0.05, div_yield={"A": 0.02})
    with pytest.raises(ValueError, match="A"):
        snapshot_states(book, no_s)
    with pytest.raises(ValueError, match="missing"):
        snapshot_states(book, bare, missing="zero")
    # equity rows need no q and no IV: an equity-only book prices with only a spot
    eq = book.select([2])
    pe = price_snapshot(eq, MarketSnapshot(T_FRI, {"A": 99.0}, 0.05))
    assert pe.value[0] == 99.0


def test_expired_row_raises_in_price_snapshot():
    book = books.book_a()
    late = MarketSnapshot("2027-06-01T21:00:00Z", {"A": 100.0}, 0.05, div_yield={"A": 0.02},
                          implied_vol={"A-C-100": 0.2, "A-P-95": 0.22})
    with pytest.raises(ValueError, match="P1"):
        price_snapshot(book, late)
