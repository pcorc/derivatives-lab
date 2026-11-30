"""``var_report`` on a Black-Scholes call book: full revaluation vs Taylor VaR (Phase 8 contract §10.2 VR-G3).

Setup (VR-G3): long 1 BS call, K 100, T .25, r .03, q 0, sticky-strike IV .20, horizon 1/365 year; one-session
GARCH log-return shocks from σ²_next 1.5e-4 with μ 3e-4 (R ~ N(μ, σ²) exactly).

Rows covered:

* the oracle constants (base 4.3576193335, Δ .5497382248, Γ .0395837687, Θ −9.4352398334 per year) recompute and
  equal ``dlab.greeks.bsm`` (wiring of the library's own Greeks);
* deterministic mapping identity (rtol 1e-12): every scenario's full P&L equals the oracle's own BS revaluation at
  R = log1p(ds) with τ rolled by the horizon; the engine's level "A" Taylor P&L equals the oracle's Δ·dS + ½Γ·dS²
  + Θ·h form and level "B" adds charm·dS·h (charm from an in-test central difference of the oracle Δ in τ); so
  the sample VaR / ES at every level equal the oracle order statistics of the oracle P&L;
* MC band: F(VaR̂_full) of the exact law (oracle ``toy_book_pnl_cdf``) lies in α ± 4√(α(1 − α)/n), and EŜ is
  within z_B·SE of the oracle ES by quadrature;
* the Taylor rule: |VaR_A − VaR_full| ≤ 5e-3 at both α, |VaR_B − VaR_full| ≤ 5e-3, and both are closer than the
  delta + theta form of the oracle (0.157 off, documentation only: the exposure engine has no such level, see the
  module docstring of ``p_scenarios``).

Engine levels (finding recorded in the B9 report): ``attribution.taylor.LEVEL_COMPONENTS["A"]`` already holds the
gamma term, so the engine's "A" is the oracle's "B" (delta-gamma-theta, VaR99 1.4010810718) and the engine's "B" is
that plus charm·dS·h; the contract's reading "A = delta + theta" (1.5540202580) is not an engine level.

Golden sources: ``dlab.tests._p8_oracle.risk`` (own BS, Greeks, toy book, quadrature ES, P&L CDF, loop
estimators); never the code under test.

Sources: Phase 8 interface contract §0.3 VR5, VR6, §10.1, §10.2 VR-G3; ERRATA GP-09, GP-16, GP-24, DO-17.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.exposure.p_scenarios import VaRResult, var_report
from dlab.greeks import bsm
from dlab.tests._helpers import assert_close, assert_mc_within
from dlab.tests._p8_oracle import risk as O
from dlab.tests.risk.test_shock_adapters import call_book, f_band_ok, garch_sample, snapshot

G3 = O.GOLDENS["VR-G3"]
BOOK = dict(O.VR_G3_BOOK)
MU, S2 = O.VR_G3_SETUP["mu"], O.VR_G3_SETUP["sigma2"]
N_PATHS = 40_000


@pytest.fixture(scope="module")
def report():
    s = garch_sample(1, N_PATHS, seed=20261207)
    assert_close(s.horizon_years, BOOK["h"], rtol=1e-15)
    return s, var_report(call_book(), snapshot(), s, financing="none")


def _charm_fd(eps: float = 1e-5) -> float:
    """∂Δ/∂t per calendar year = −∂Δ/∂T, by a central difference of the oracle Δ."""
    b = BOOK
    up = O.bs_greeks(b["S0"], b["K"], b["T"] + eps, b["r"], b["iv"], b["q"])["delta"]
    dn = O.bs_greeks(b["S0"], b["K"], b["T"] - eps, b["r"], b["iv"], b["q"])["delta"]
    return -(up - dn) / (2.0 * eps)


def test_vr_g3_oracle_constants_recompute_and_match_the_library_greeks():
    re = O.recompute_golden("VR-G3")
    for k in ("base", "delta", "gamma", "theta"):
        assert_close(re[k], G3.values[k], rtol=1e-11, label=k)
    b = BOOK
    lib = bsm.price(b["S0"], b["K"], b["T"], b["r"], b["iv"], b["q"], "call", greeks=True)
    assert_close(lib.price, G3.values["base"], rtol=1e-12)
    assert_close([lib.greeks.delta, lib.greeks.gamma, lib.greeks.theta],
                 [G3.values["delta"], G3.values["gamma"], G3.values["theta"]], rtol=1e-11)
    assert_close([G3.values["base"], G3.values["theta"]], [4.3576193335, -9.4352398334], rtol=1e-10)


@pytest.mark.replication
def test_vr_g3_full_pnl_is_the_oracle_revaluation(report):
    s, res = report
    assert isinstance(res, VaRResult)
    R = np.log1p(s.spot_shocks)
    full = O.toy_book_pnl(R, **BOOK)
    assert_close(res.pnl, full, rtol=1e-12, atol=1e-12)
    assert_close(res.base_value, G3.values["base"], rtol=1e-12)
    for a in O.ALPHAS:
        assert_close(res.var[a], O.var_order_stat(full, a), rtol=1e-12)
        assert_close(res.es[a], O.es_acerbi_tasche(full, a), rtol=1e-12)


def test_vr_g3_engine_taylor_levels_are_delta_gamma_theta_and_plus_charm(report):
    s, res = report
    R = np.log1p(s.spot_shocks)
    dS = BOOK["S0"] * np.expm1(R)
    dgt = O.toy_book_pnl(R, level="B", **BOOK)         # oracle "B": Δ dS + ½Γ dS² + Θ h
    assert_close(res.pnl_taylor["A"], dgt, rtol=1e-12, atol=1e-12)
    plus_charm = dgt + _charm_fd() * dS * BOOK["h"]
    assert_close(res.pnl_taylor["B"], plus_charm, rtol=1e-7, atol=1e-9)
    assert res.taylor_levels == ("A", "B")
    for a in O.ALPHAS:
        assert_close(res.var_taylor["A"][a], O.var_order_stat(dgt, a), rtol=1e-12)
        assert_close(res.es_taylor["A"][a], O.es_acerbi_tasche(dgt, a), rtol=1e-12)
        assert_close(res.taylor_error["A"][a], res.var_taylor["A"][a] - res.var[a], rtol=1e-15, atol=1e-300)


def test_vr_g3_mc_band_against_the_exact_law(report):
    s, res = report
    for a in O.ALPHAS:
        F = O.toy_book_pnl_cdf(-res.var[a], mu=MU, sigma2=S2, **BOOK)
        assert f_band_ok(F, a, N_PATHS), (a, F)
        exact = G3.values[f"a{a}"]
        assert_mc_within(res.es[a], res.es_se[a], exact["es_full"], n_tests=len(O.ALPHAS), label=f"ES {a}")
        lo, hi = res.var_ci[a]
        assert lo <= res.var[a] <= hi


def test_vr_g3_taylor_rule(report):
    _, res = report
    for a in O.ALPHAS:
        exact = G3.values[f"a{a}"]
        dA = abs(res.var_taylor["A"][a] - res.var[a])
        dB = abs(res.var_taylor["B"][a] - res.var[a])
        assert dA <= 5e-3 and dB <= 5e-3, (a, dA, dB)
        delta_theta_gap = abs(exact["var_A"] - exact["var_full"])      # oracle documentation (0.157 / 0.111)
        assert dA < delta_theta_gap and dB < delta_theta_gap
        # exact quantile mapping: the oracle's delta-gamma-theta VaR is within 5e-3 of full (VR-G3 rule)
        assert abs(exact["var_B"] - exact["var_full"]) <= 5e-3
        assert abs(exact["var_B"] - exact["var_full"]) < abs(exact["var_A"] - exact["var_full"])


def test_vr_g3_printed_digits_are_the_oracles():
    v = G3.values
    assert_close([v["a0.01"]["S_q"], v["a0.01"]["var_full"], v["a0.01"]["var_A"], v["a0.01"]["var_B"],
                   v["a0.01"]["es_full"]],
                  [97.2201855050, 1.3972965031, 1.5540202580, 1.4010810718, 1.5668278397], rtol=1e-10)
    assert_close([v["a0.025"]["var_full"], v["a0.025"]["var_A"], v["a0.025"]["var_B"], v["a0.025"]["es_full"]],
                 [1.2024287132, 1.3136564136, 1.2050447516, 1.3995389397], rtol=1e-10)


def test_full_only_report_has_no_taylor_fields():
    s = garch_sample(1, 500, seed=3)
    res = var_report(call_book(), snapshot(), s, financing="none", taylor_levels=())
    assert res.taylor_levels == () and dict(res.var_taylor) == {} and dict(res.pnl_taylor) == {}
    assert "var_taylor" not in res.measures
    full = var_report(call_book(), snapshot(), s, financing="none", taylor_levels=("B",))
    assert_close(full.pnl, res.pnl, rtol=1e-15, atol=1e-300)
    assert tuple(full.var_taylor) == ("B",)


def test_put_book_loses_on_up_moves():
    s = garch_sample(1, 2000, seed=4)
    res = var_report(call_book(right="put"), snapshot(), s, financing="none")
    R = np.log1p(s.spot_shocks)
    b = BOOK
    want = (np.asarray(O.bs_price(b["S0"] * np.exp(R), b["K"], b["T"] - b["h"], b["r"], b["iv"], b["q"], "put"))
            - O.bs_price(b["S0"], b["K"], b["T"], b["r"], b["iv"], b["q"], "put"))
    assert_close(res.pnl, want, rtol=1e-12, atol=1e-12)
    worst = int(np.nanargmin(res.pnl))
    assert s.spot_shocks[worst] > 0.0
    assert math.isfinite(res.var[0.01])
