"""Property test of the exercise router (contract §7.5; catalog ME.C10 acceptance; SPEC_MERTON §6.3):
wherever ``route`` says EUROPEAN_EXACT, the American price equals the European one on a lattice
(|Am - Eu| <= 1e-12 S), over >= 100 seeded random cases.

Engine per case type (contract §7.5): continuous-q and no-dividend cases on ``binomial.price``
(steps 201, American vs European); DividendSchedule cases on ``exercise.escrowed_binomial_price``
(steps 201, both styles); ConstantDollarDividend cases on ``flow_lattice`` below, an independent
in-test escrowed CRR for a continuous dollar-dividend flow d (never imports dlab):
    S~ = S - d (1 - e^{-rT}) / r,  exercise value at node i: S~_node + d (1 - e^{-r(T - t_i)}) / r - K.
On that lattice, deep in the money, continuation - exercise = (1 - P(t, T)) (K - d / r): Eq. 13
(K > d / r) is exactly the no-exercise condition. Seeds are fixed (``independent_seeds``), so the
suite is deterministic; the router is a sufficient condition, so NUMERICAL_REQUIRED cases are
only counted (they may or may not carry a premium).
"""
from __future__ import annotations

import math

import numpy as np

from dlab.core.curves import DividendSchedule
from dlab.models import binomial
from dlab.models.exercise import ConstantDollarDividend, escrowed_binomial_price, route
from dlab.tests._helpers import independent_seeds

STEPS = 201


def flow_lattice(S, K, T, r, sigma, d, *, american=True, n=400, right="call"):
    """Escrowed CRR for a constant continuous dollar-dividend flow d (currency per year), q = 0.
    Independent of dlab (numpy only): u = e^{sigma sqrt dt}, p = (e^{r dt} - d_)/(u - d_)."""
    w = 1.0 if right == "call" else -1.0
    dt = T / n
    sq = sigma * math.sqrt(dt)
    u = math.exp(sq)
    dn = 1.0 / u
    p = (math.exp(r * dt) - dn) / (u - dn)
    disc = math.exp(-r * dt)

    def pv(tau):
        return d * tau if r == 0.0 else d * (-math.expm1(-r * tau)) / r

    St = S - pv(T)
    if not St > 0.0:
        raise ValueError("escrowed spot <= 0")
    V = np.maximum(w * (St * np.exp((2.0 * np.arange(n + 1) - n) * sq) - K), 0.0)
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            node = St * np.exp((2.0 * np.arange(i + 1) - i) * sq) + pv(T - i * dt)
            V = np.maximum(V, w * (node - K))
    return float(V[0])


def _market(g):
    S = float(g.uniform(60.0, 160.0))
    K = float(g.uniform(70.0, 140.0))
    T = float(g.uniform(0.1, 3.0))
    sigma = float(g.uniform(0.12, 0.6))
    return S, K, T, sigma


def test_continuous_q_cases_exact_on_binomial():
    seeds = independent_seeds(80, base=20261124)
    n_exact = 0
    for g in seeds:
        S, K, T, sigma = _market(g)
        right = "call" if g.random() < 0.5 else "put"
        r = float(g.choice([0.0, g.uniform(-0.05, 0.08)]))
        q = float(g.choice([0.0, r, g.uniform(-0.05, 0.08)]))
        res = route(right, K, T, r=r, q=q)
        if res.route != "EUROPEAN_EXACT":
            continue
        n_exact += 1
        am = binomial.price(S, K, T, r, sigma, q, right, "american", steps=STEPS).price
        eu = binomial.price(S, K, T, r, sigma, q, right, "european", steps=STEPS).price
        assert abs(am - eu) <= 1e-12 * S, (right, S, K, T, r, q, sigma, am - eu, res.rule)
    assert n_exact >= 25, n_exact


def test_discrete_dividend_cases_exact_on_the_escrowed_lattice():
    """Dividends up to 1.2% of S each (1-3 of them, ex-dates in (0.02 T, 0.9 T), 30% paid later):
    measured 44 EUROPEAN_EXACT (41 calls, 3 puts) and 56 NUMERICAL_REQUIRED of 100."""
    seeds = independent_seeds(100, base=20261125)
    n_exact = n_num = 0
    for g in seeds:
        S, K, T, sigma = _market(g)
        right = "call" if g.random() < 0.75 else "put"
        r = float(g.uniform(-0.02, 0.10))
        m = int(g.integers(1, 4))
        times = np.sort(g.uniform(0.02, 0.9, m)) * T
        if np.any(np.diff(times) <= 0):
            continue
        amounts = g.uniform(0.0, 0.012, m) * S
        pay = times + g.uniform(0.0, 0.05, m) * (g.random() < 0.3)
        divs = DividendSchedule(times, amounts, pay_times=pay)
        res = route(right, K, T, r=r, dividends=divs)
        if res.route != "EUROPEAN_EXACT":
            n_num += 1
            continue
        n_exact += 1
        am = escrowed_binomial_price(S, K, T, r, sigma, right, "american", dividends=divs,
                                     steps=STEPS).price
        eu = escrowed_binomial_price(S, K, T, r, sigma, right, "european", dividends=divs,
                                     steps=STEPS).price
        assert abs(am - eu) <= 1e-12 * S, (right, S, K, T, r, sigma, times, amounts, am - eu)
    assert n_exact >= 25 and n_num >= 5, (n_exact, n_num)


def test_constant_dollar_dividend_cases_exact_on_the_flow_lattice():
    seeds = independent_seeds(40, base=20261126)
    n_exact = 0
    for g in seeds:
        S, K, T, sigma = _market(g)
        r = float(g.uniform(0.005, 0.10))
        d = float(g.uniform(0.0, 1.5) * K * r)      # K > d / r about two thirds of the time
        if S <= d * T:
            continue
        res = route("call", K, T, r=r, dividends=ConstantDollarDividend(d=d))
        if res.route != "EUROPEAN_EXACT":
            continue
        n_exact += 1
        am = flow_lattice(S, K, T, r, sigma, d, american=True, n=STEPS)
        eu = flow_lattice(S, K, T, r, sigma, d, american=False, n=STEPS)
        assert abs(am - eu) <= 1e-12 * S, (S, K, T, r, sigma, d, am - eu)
    assert n_exact >= 10, n_exact


def test_flow_lattice_is_the_escrowed_bs_limit():
    """The in-test oracle itself: European flow lattice -> BS on S~ (O(1/n))."""
    from dlab.tests import _p5_oracle as O

    S, K, T, r, sigma, d = 120.0, 100.0, 1.0, 0.05, 0.3, 2.0
    St = S - d * (-math.expm1(-r * T)) / r
    eu = flow_lattice(S, K, T, r, sigma, d, american=False, n=2000)
    assert abs(eu - O.bs(St, K, T, r, sigma, 0.0, "call")) < 5e-3
