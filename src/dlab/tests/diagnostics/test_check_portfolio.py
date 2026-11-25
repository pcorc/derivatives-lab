"""check_portfolio: Merton (1973) Theorem 7, portfolio sub-additivity B15.

Contract §8.1, §8.3 GV-ME-27; catalog ME.C15; decision M12 (optional, single expiry, European
calls).

F(sum w_i S_i; E) <= sum w_i F(S_i; E_i) for weights w_i >= 0 and E >= sum w_i E_i: the payoff
max(sum w_i (S_i - E_i), 0) <= sum w_i max(S_i - E_i, 0) holds path by path, so the inequality
is distribution-free.

Golden (GV-ME-27, ``_p5_oracle.GOLDENS["GV-ME-26-28"]``): S1 = S2 = 100, sigma (.2, .3), rho .5,
r 5%, T 1, w (.5, .5), E 100: basket call 11.113794258511 (exact: ``_p5_oracle.basket_call_2``,
a Black call in asset 2 given asset 1's factor, integrated by quad; the contract's MC
documentation value is 11.1086 +- 0.0115 from 2e6 paths) <= 0.5 (10.4506 + 14.2313) = 12.3409,
with 0 pathwise violations. The tests re-simulate the basket in-test with numpy (2e5 paths, one
``independent_seeds`` stream per test) and price the components with the oracle BS; the MC
basket is compared with the exact golden in a Bonferroni band with no deterministic floor
(review R5-08: it was compared with the 2e6-path MC number under an ad-hoc 0.0115 floor).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve
from dlab.diagnostics.rational_bounds import check_portfolio
from dlab.tests import _p5_oracle as orc
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

R, T = 0.05, 1.0


def _stream(i):
    """Stream i of two independent, reproducible streams (one per MC test; contract §12.4)."""
    return independent_seeds(2)[i]


def _basket_mc(rng, n=200_000, E=(100.0, 100.0)):
    s1, s2, rho = 0.20, 0.30, 0.5
    z1 = rng.standard_normal(n)
    z2 = rho * z1 + math.sqrt(1.0 - rho**2) * rng.standard_normal(n)
    st1 = 100.0 * np.exp((R - 0.5 * s1**2) * T + s1 * math.sqrt(T) * z1)
    st2 = 100.0 * np.exp((R - 0.5 * s2**2) * T + s2 * math.sqrt(T) * z2)
    Eb = 0.5 * E[0] + 0.5 * E[1]
    pay = math.exp(-R * T) * np.maximum(0.5 * st1 + 0.5 * st2 - Eb, 0.0)
    pw = math.exp(-R * T) * (0.5 * np.maximum(st1 - E[0], 0.0) + 0.5 * np.maximum(st2 - E[1], 0.0))
    return float(pay.mean()), float(pay.std() / math.sqrt(n)), int(np.sum(pay > pw + 1e-12))


@pytest.mark.replication
def test_b15_basket_gv_me_27():
    """Replication (MC, approximate): the basket is below the portfolio of options; no finding.
    The in-test MC basket agrees with the exact golden (one comparison, no floor)."""
    g = orc.GOLDENS["GV-ME-26-28"].values
    c1 = orc.bs(100.0, 100.0, T, R, 0.20)
    c2 = orc.bs(100.0, 100.0, T, R, 0.30)
    assert_close(0.5 * (c1 + c2), g["b15_half_sum"], rtol=1e-12, label="half sum")
    basket, se, n_viol = _basket_mc(_stream(0))
    assert n_viol == 0
    assert_mc_within(basket, se, g["b15_basket"], n_tests=1, label="MC basket vs exact")
    rep = check_portfolio(spots=[100.0, 100.0], weights=[0.5, 0.5], strikes=[100.0, 100.0],
                          component_prices=[c1, c2], portfolio_strike=100.0,
                          portfolio_price=basket, tau=T, r=R)
    assert rep.passed and rep.checks_run == ("B15.portfolio",)
    assert rep.measure == "Q" and rep.style == "european"
    assert_close(rep.diagnostics["portfolio_of_options"], g["b15_half_sum"], rtol=1e-12,
                 label="sum w F")


def test_b15_unequal_component_strikes():
    c1 = orc.bs(100.0, 90.0, T, R, 0.20)
    c2 = orc.bs(100.0, 110.0, T, R, 0.30)
    basket, _, n_viol = _basket_mc(_stream(1), E=(90.0, 110.0))
    assert n_viol == 0
    rep = check_portfolio(spots=[100.0, 100.0], weights=[0.5, 0.5], strikes=[90.0, 110.0],
                          component_prices=[c1, c2], portfolio_strike=100.0,
                          portfolio_price=basket, tau=T, discount=[math.exp(-R * T)])
    assert rep.passed


def test_b15_violation_detected():
    c1 = orc.bs(100.0, 100.0, T, R, 0.20)
    c2 = orc.bs(100.0, 100.0, T, R, 0.30)
    rep = check_portfolio(spots=[100.0, 100.0], weights=[0.5, 0.5], strikes=[100.0, 100.0],
                          component_prices=[c1, c2], portfolio_strike=100.0,
                          portfolio_price=0.5 * (c1 + c2) + 0.05, tau=T, r=R)
    assert len(rep.findings) == 1
    f = rep.findings[0]
    assert (f.check_id, f.strike_indices, f.severity, f.unit) == (
        "B15.portfolio", (0, 1), "ERROR", "currency")
    assert_close(f.magnitude, 0.05, rtol=1e-9, label="excess")


def test_b15_curve_and_measure():
    c1 = orc.bs(100.0, 100.0, T, R, 0.20)
    curve = DiscountCurve.flat(R)
    rep = check_portfolio(spots=[100.0], weights=[1.0], strikes=[100.0], component_prices=[c1],
                          portfolio_strike=100.0, portfolio_price=c1, tau=T, discount=curve,
                          measure="traded")
    assert rep.passed and rep.measure == "traded"


@pytest.mark.parametrize("kw, name", [
    ({"weights": [0.5, -0.5]}, "weights"),
    ({"weights": [0.0, 0.0]}, "weights"),
    ({"portfolio_strike": 95.0}, "portfolio_strike"),
    ({"strikes": [100.0]}, "strikes"),
    ({"spots": [100.0, -1.0]}, "spots"),
    ({"tau": 0.0}, "tau"),
    ({"r": None}, "discount"),
    ({"discount": 0.95}, "discount"),
    ({"discount": [0.95]}, "discount"),                      # both discount and r
    ({"portfolio_price": float("inf")}, "portfolio_price"),
])
def test_b15_validation(kw, name):
    base = dict(spots=[100.0, 100.0], weights=[0.5, 0.5], strikes=[100.0, 100.0],
                component_prices=[10.0, 14.0], portfolio_strike=100.0, portfolio_price=11.0,
                tau=T, r=R)
    base.update(kw)
    if base.get("r") is None:
        base.pop("r")
    with pytest.raises(ValueError, match=name):
        check_portfolio(**base)
