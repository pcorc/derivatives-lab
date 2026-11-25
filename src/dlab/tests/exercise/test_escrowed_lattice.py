"""Escrowed-dividend CRR lattice ``dlab.models.exercise.escrowed_binomial_price`` (contract §7.3, §7.5;
decision M9; catalog ME.C19; closes the Phase 5 promise of ``core/curves.py`` and TR-P2-14).

Conventions (normative, identical in ``_p5_oracle.crr_escrow``): flat r, q = 0 tree on
S~ = S - PV of dividends going ex in (0, T] (each discounted to its pay time); node times
t_i = i dt; remaining dividends at node i have ex-date > t_i + 1e-15 (a node on an ex-date is
ex-dividend; the cum-dividend exercise decision is taken at the previous node); exercise value
S~_node + sum_remaining D_j e^{-r (pay_j - t_i)} - K (put mirrored).

Goldens: ``_p5_oracle.crr_escrow`` (same n, same conventions: rtol 1e-10 / 1e-12), the oracle BS on
the escrowed spot (European limit), ``GOLDENS["GV-ME-15-19"]``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.curves import DividendSchedule
from dlab.core.result import PricingResult
from dlab.models.exercise import escrowed_binomial_price
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

G = O.GOLDENS["GV-ME-15-19"].values
S, K, T, R, SIG = 150.0, 100.0, 1.0, 0.05, 0.30
ME06 = DividendSchedule([0.99], [3.0])


@pytest.mark.replication
def test_me06_lattice_american_vs_european_vs_oracle():
    """Approximate replication (ME-06): American n 5000 55.7069 vs European 53.1666; escrowed BS
    53.1665 (S~ 147.1448845255906). dlab equals the oracle lattice (same n, same rules)."""
    am = escrowed_binomial_price(S, K, T, R, SIG, "call", "american", dividends=ME06, steps=5000)
    eu = escrowed_binomial_price(S, K, T, R, SIG, "call", "european", dividends=ME06, steps=5000)
    assert isinstance(am, PricingResult) and type(am.price) is float
    assert_close(am.price, G["escrow_crr5000_am"], rtol=1e-10, label="American vs oracle")
    assert_close(eu.price, G["escrow_crr5000_eu"], rtol=1e-10, label="European vs oracle")
    assert_close(am.diagnostics["escrowed_spot"], G["escrowed_spot"], rtol=1e-14)
    assert_close(eu.price, G["escrowed_bs"], atol=1e-3, label="European vs escrowed BS")
    assert_close(G["escrowed_bs"], O.bs(G["escrowed_spot"], K, T, R, SIG), rtol=1e-12)
    assert am.price > eu.price + 2.5


def test_labels_and_diagnostics():
    res = escrowed_binomial_price(S, K, T, R, SIG, dividends=ME06, steps=101)
    assert res.measure == "Q" and res.model_id == "binomial:crr_escrowed"
    assert res.greeks is None and res.stderr is None
    d = res.diagnostics
    assert d["steps"] == 101 and d["n_dividends"] == 1
    assert_close(d["escrowed_spot"], S - 3.0 * math.exp(-R * 0.99), rtol=1e-14)
    assert type(d["escrowed_spot"]) is float


def test_ex_date_exactly_on_a_node_is_ex_dividend():
    """GV-ME-15 at n 5000: 0.99 is node 4950 (up to rounding); the node at the ex-date is
    ex-dividend. Equal to the oracle at rtol 1e-12."""
    res = escrowed_binomial_price(S, K, T, R, SIG, dividends=ME06, steps=5000)
    ref = O.crr_escrow(S, K, T, R, SIG, [(0.99, 3.0)], "call", american=True, n=5000)
    assert_close(res.price, ref, rtol=1e-12)


@pytest.mark.parametrize("shift", [0.0, 1e-13, -1e-13])
def test_ex_date_on_a_node_plus_minus_1e13_matches_the_oracle(shift):
    """n 500: 0.99 is node 495. +1e-13 makes node 495 cum-dividend (exercise there captures D);
    -1e-13 keeps it ex-dividend. dlab follows the oracle rule in each case."""
    n, te = 500, 0.99 + shift
    res = escrowed_binomial_price(S, K, T, R, SIG, dividends=DividendSchedule([te], [3.0]), steps=n)
    ref = O.crr_escrow(S, K, T, R, SIG, [(te, 3.0)], "call", american=True, n=n)
    assert_close(res.price, ref, rtol=1e-12)


def test_node_classification_changes_the_price_across_the_node():
    n = 500
    on = escrowed_binomial_price(S, K, T, R, SIG, dividends=DividendSchedule([0.99], [3.0]), steps=n)
    lo = escrowed_binomial_price(S, K, T, R, SIG, dividends=DividendSchedule([0.99 - 1e-13], [3.0]),
                                 steps=n)
    hi = escrowed_binomial_price(S, K, T, R, SIG, dividends=DividendSchedule([0.99 + 1e-13], [3.0]),
                                 steps=n)
    assert_close(on.price, lo.price, rtol=1e-12)    # both ex at node 495
    assert hi.price > on.price + 1e-3               # cum at node 495: one more exercise date with D


def test_dividend_at_025_american_equals_european():
    """Router EUROPEAN_EXACT case (K(1 - P(.75)) 3.6806 > 3): |Am - Eu| <= 1e-12 S; 53.064867."""
    divs = DividendSchedule([0.25], [3.0])
    am = escrowed_binomial_price(S, K, T, R, SIG, "call", "american", dividends=divs, steps=5000).price
    eu = escrowed_binomial_price(S, K, T, R, SIG, "call", "european", dividends=divs, steps=5000).price
    assert abs(am - eu) <= 1e-12 * S
    assert_close(am, G["div_025_crr5000"], rtol=1e-10)


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("style", ["american", "european"])
def test_several_dividends_pay_dates_and_puts_vs_oracle(right, style):
    sched = [(0.2, 1.5, 0.25), (0.5, 1.5, 0.5), (0.8, 2.0, 0.9)]
    divs = DividendSchedule([s[0] for s in sched], [s[1] for s in sched], pay_times=[s[2] for s in sched])
    for Sx in (80.0, 100.0, 125.0):
        res = escrowed_binomial_price(Sx, K, T, 0.03, 0.25, right, style, dividends=divs, steps=400)
        ref = O.crr_escrow(Sx, K, T, 0.03, 0.25, sched, right, american=style == "american", n=400)
        assert_close(res.price, ref, rtol=1e-12, label=f"{right} {style} S={Sx}")


def test_dividends_after_expiry_are_ignored_and_no_dividend_equals_plain_crr():
    divs = DividendSchedule([1.5], [3.0])
    res = escrowed_binomial_price(S, K, T, R, SIG, "put", dividends=divs, steps=300)
    assert res.diagnostics["n_dividends"] == 0
    assert_close(res.diagnostics["escrowed_spot"], S, rtol=1e-15)
    ref = O.crr(S, K, T, R, SIG, 0.0, "put", american=True, n=300)
    assert_close(res.price, ref, rtol=1e-12)
    empty = escrowed_binomial_price(S, K, T, R, SIG, "put", dividends=DividendSchedule([], []), steps=300)
    assert_close(empty.price, ref, rtol=1e-12)


def test_ex_date_at_expiry_counts_in_the_escrow():
    """An ex-date at T is in (0, T]: escrowed; the terminal payoff is ex-dividend."""
    divs = DividendSchedule([1.0], [2.0])
    res = escrowed_binomial_price(S, K, T, R, SIG, "call", "american", dividends=divs, steps=400)
    ref = O.crr_escrow(S, K, T, R, SIG, [(1.0, 2.0)], "call", american=True, n=400)
    assert_close(res.price, ref, rtol=1e-12)
    assert res.diagnostics["n_dividends"] == 1


def test_negative_rate_is_allowed_without_warning():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = escrowed_binomial_price(S, K, T, -0.01, SIG, "put", dividends=ME06, steps=300)
    ref = O.crr_escrow(S, K, T, -0.01, SIG, [(0.99, 3.0)], "put", american=True, n=300)
    assert_close(res.price, ref, rtol=1e-12)


def test_european_converges_to_escrowed_bs():
    divs = DividendSchedule([0.3, 0.7], [2.0, 2.0])
    St = S - 2.0 * math.exp(-R * 0.3) - 2.0 * math.exp(-R * 0.7)
    for right in ("call", "put"):
        eu = escrowed_binomial_price(S, K, T, R, SIG, right, "european", dividends=divs, steps=4000)
        assert_close(eu.price, O.bs(St, K, T, R, SIG, 0.0, right), atol=2e-3)


def test_missing_dividend_amount_gives_nan_with_a_diagnostic():
    res = escrowed_binomial_price(S, K, T, R, SIG, dividends=DividendSchedule([0.5], [math.nan]), steps=50)
    assert math.isnan(res.price)
    assert "dividend data missing" in res.diagnostics["error"]


def test_nan_market_input_gives_nan():
    for kw in (dict(S=math.nan), dict(r=math.nan), dict(sigma=math.nan)):
        a = dict(S=S, K=K, T=T, r=R, sigma=SIG)
        a.update(kw)
        res = escrowed_binomial_price(a["S"], a["K"], a["T"], a["r"], a["sigma"], dividends=ME06, steps=50)
        assert math.isnan(res.price) and "NaN" in res.diagnostics["note"]


@pytest.mark.parametrize("kw, name", [
    (dict(S=np.array([150.0])), "S"), (dict(K=np.array([100.0, 90.0])), "K"),
    (dict(T=np.array([1.0])), "T"), (dict(r=np.array([0.05])), "r"), (dict(sigma=np.array([0.3])), "sigma"),
    (dict(S=-1.0), "S"), (dict(S=0.0), "S"), (dict(K=0.0), "K"), (dict(K=math.nan), "K"),
    (dict(T=0.0), "T"), (dict(T=math.nan), "T"), (dict(T=math.inf), "T"),
    (dict(sigma=0.0), "sigma"), (dict(sigma=math.inf), "sigma"), (dict(r=math.inf), "r"),
    (dict(S=math.inf), "S"),
    (dict(right="straddle"), "right"), (dict(style="bermudan"), "style"),
    (dict(dividends=None), "dividends"), (dict(dividends=[(0.5, 1.0)]), "dividends"),
    (dict(steps=0), "steps"), (dict(steps=2.5), "steps"), (dict(steps=True), "steps"),
])
def test_invalid_inputs_raise_naming_the_argument(kw, name):
    a = dict(S=S, K=K, T=T, r=R, sigma=SIG, right="call", style="american", dividends=ME06, steps=50)
    a.update(kw)
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        escrowed_binomial_price(a.pop("S"), a.pop("K"), a.pop("T"), a.pop("r"), a.pop("sigma"),
                                a.pop("right"), a.pop("style"), **a)


@pytest.mark.parametrize("r", [0.0, 0.03, 0.05])
def test_wiring_escrowed_spot_equals_dividend_schedule(r):
    """Wiring (contract §7.3: S~ = dividends.escrowed_spot(S, T, r)): the lattice's escrowed spot is
    DividendSchedule's (ex-dates in (0, T], each discounted to its pay date). The lattice computes
    it inline so that a negative flat rate emits no NegativeForwardWarning (r >= 0 here)."""
    divs = DividendSchedule([0.2, 0.5, 1.4], [1.5, 1.0, 2.0], pay_times=[0.25, 0.5, 1.5])
    res = escrowed_binomial_price(S, K, T, r, SIG, dividends=divs, steps=60)
    assert_close(res.diagnostics["escrowed_spot"], divs.escrowed_spot(S, T, r), rtol=1e-15)
    assert_close(res.diagnostics["escrowed_spot"],
                 S - 1.5 * math.exp(-r * 0.25) - 1.0 * math.exp(-r * 0.5), rtol=1e-15)
    assert res.diagnostics["n_dividends"] == 2


def test_numpy_integer_steps_accepted():
    a = escrowed_binomial_price(S, K, T, R, SIG, dividends=ME06, steps=np.int64(120))
    b = escrowed_binomial_price(S, K, T, R, SIG, dividends=ME06, steps=120)
    assert a.diagnostics["steps"] == 120 and type(a.diagnostics["steps"]) is int
    assert_close(a.price, b.price, rtol=1e-15)


def test_dividends_exceeding_the_spot_raise():
    with pytest.raises(ValueError):
        escrowed_binomial_price(5.0, K, T, R, SIG, dividends=DividendSchedule([0.5], [10.0]), steps=50)


def test_signature_matches_the_contract():
    import inspect

    sig = inspect.signature(escrowed_binomial_price)
    assert list(sig.parameters) == ["S", "K", "T", "r", "sigma", "right", "style", "dividends", "steps"]
    p = sig.parameters
    assert p["right"].default == "call" and p["style"].default == "american"
    assert p["dividends"].kind is inspect.Parameter.KEYWORD_ONLY
    assert p["steps"].kind is inspect.Parameter.KEYWORD_ONLY and p["steps"].default == 2001
