"""RFSV and Heston shock adapters of ``dlab.exposure.p_scenarios`` (Phase 8 contract §10.2 VR-G6, VR-G7).

Rows covered:

* **VR-G6** RFSV, steps_per_day 1, one session from X0 = ln .0125 with simple drift 3e-4: σ_0 = e^{X0} is
  deterministic, so the simple return is exactly N(μ, σ_0²); the sample VaR equals the oracle order statistic of
  the same P&L (rtol 1e-12), F(VaR̂) lies in the binomial band and EŜ within z_B·SE of the oracle closed form
  (VaR99 287.79, ES99 330.15; 97.5% 241.99 / 289.23). ``prices`` None raises naming ``paths``; the sample is never
  point in time ("non_markov_no_history", VR3b); h·steps_per_day beyond the path raises naming
  ``horizon_sessions``; the shock is prices[:, h·s] / prices[:, 0] − 1 at steps_per_day 4 (wiring); Euler prices
  <= 0 are invalid paths, counted.
* **VR-G7** Heston P (κ_P 3, θ_P .03, v0 .04): the sample's v_T has mean E^P[v_h] (oracle CIR closed form) at h
  1/252, 10/252, 1/365 within z_B·SE plus a 2% Euler budget on the mean reversion |E v_h − v0|; Q-labelled paths
  raise naming ``paths``; ``S0`` is required (TypeError when missing, ValueError when not positive) and S0 ≠
  S[:, 0] (store="full") raises naming ``S0``; |horizon_years − times[−1]| > 1e-12 raises naming ``horizon_years``;
  ds = S_T / S0 − 1 (wiring); never point in time ("origin_state_unverified"). A Heston sample on a BS-IV book runs
  (spot shocks only, the "v_T_not_used" note); a book with a Heston-basis row raises naming ``book`` (VR5).

Golden sources: ``dlab.tests._p8_oracle.risk`` (``simple_normal_var_es``, ``heston_p_mean_v``, ``heston_p_var_v``,
estimator loops) and in-test numpy / scipy.

Sources: Phase 8 interface contract §0.3 VR3b, VR4, VR5, §10.2 VR-G6, VR-G7; ERRATA RV-17, RV-22, HP-21, HP-28.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import special

from dlab.exposure.p_scenarios import shocks_from_heston, shocks_from_rfsv, var_report
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.models import heston
from dlab.roughvol import rfsv
from dlab.tests._helpers import assert_close, assert_mc_within
from dlab.tests._p8_oracle import risk as O
from dlab.tests.risk.test_shock_adapters import ONE_DAY, UND, call_book, equity_book, f_band_ok, snapshot

G6 = O.VR_G6_SETUP
G7 = O.VR_G7_SETUP


def _rfsv(n_days=1, n_paths=20_000, *, spd=1, seed=20261204, S0=100.0, mu=None):
    return rfsv.simulate_rfsv(n_days, H=0.12, nu=0.3, alpha=0.02, m=G6["X0"], X0=G6["X0"], steps_per_day=spd,
                              n_paths=n_paths, S0=S0, mu=G6["mu_simple"] if mu is None else mu, seed=seed)


# --------------------------------------------------------------------------------------------- #
# RFSV (VR-G6)
# --------------------------------------------------------------------------------------------- #
def test_vr_g6_stored_oracle_values_recompute():
    re = O.recompute_golden("VR-G6")
    for a in O.ALPHAS:
        for key in ("var", "es"):
            assert_close(re[f"a{a}"][key], O.GOLDENS["VR-G6"].values[f"a{a}"][key], rtol=1e-10)


@pytest.mark.replication
def test_vr_g6_one_session_equity_var_against_the_exact_normal_law():
    n = 40_000
    p = _rfsv(n_paths=n)
    s = shocks_from_rfsv(p, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    assert s.point_in_time is False and s.reason == "non_markov_no_history" and s.lookahead is None
    assert s.drift_convention == "simple_per_session" and s.model_id == "rfsv"
    assert_close(s.drift, G6["mu_simple"], rtol=1e-15)
    assert_close(s.spot_shocks, p.prices[:, 1] / p.prices[:, 0] - 1.0, rtol=1e-15, atol=1e-300)
    res = var_report(equity_book(), snapshot(), s, financing="none", taylor_levels=())
    assert res.point_in_time is False and res.reason == "non_markov_no_history"
    N = G6["S0"] * G6["n_shares"]
    pnl_oracle = N * s.spot_shocks
    assert_close(res.pnl, pnl_oracle, rtol=1e-12, atol=1e-9)
    sig = math.exp(G6["X0"])
    for a in O.ALPHAS:
        assert_close(res.var[a], O.var_order_stat(pnl_oracle, a), rtol=1e-12)
        F = float(special.ndtr((-res.var[a] / N - G6["mu_simple"]) / sig))
        assert f_band_ok(F, a, n), (a, F)
        exact = O.GOLDENS["VR-G6"].values[f"a{a}"]
        assert_mc_within(res.es[a], res.es_se[a], exact["es"], n_tests=len(O.ALPHAS), label=f"ES {a}")


def test_rfsv_shock_at_several_steps_per_day_is_the_price_ratio():
    p = _rfsv(n_days=3, n_paths=32, spd=4, seed=9)
    s = shocks_from_rfsv(p, underlying=UND, horizon_sessions=2, horizon_years=2 * ONE_DAY)
    assert_close(s.spot_shocks, p.prices[:, 8] / p.prices[:, 0] - 1.0, rtol=1e-15, atol=1e-300)
    assert s.diagnostics["step_index"] == 8 and s.seed == 9
    with pytest.raises(ValueError, match="horizon_sessions"):
        shocks_from_rfsv(p, underlying=UND, horizon_sessions=4, horizon_years=4 * ONE_DAY)
    assert shocks_from_rfsv(p, underlying=UND, horizon_sessions=3, horizon_years=3 * ONE_DAY).n_paths == 32


def test_rfsv_without_prices_raises_naming_paths():
    p = rfsv.simulate_rfsv(2, H=0.1, nu=0.3, alpha=0.02, m=-4.0, n_paths=3, seed=1)
    assert p.prices is None
    with pytest.raises(ValueError, match="paths"):
        shocks_from_rfsv(p, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)


def test_rfsv_nonpositive_and_nan_prices_are_invalid_paths():
    p = _rfsv(n_days=1, n_paths=4, seed=3)
    prices = np.array(p.prices, copy=True)
    prices[1, 1] = -5.0
    prices[2, 1] = np.nan
    duck = SimpleNamespace(prices=prices, steps_per_day=1, measure="P", diagnostics=dict(p.diagnostics))
    s = shocks_from_rfsv(duck, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    assert s.n_invalid == 2 and s.diagnostics["n_nonpositive_price"] == 1
    assert np.isnan(s.spot_shocks[[1, 2]]).all() and np.isfinite(s.spot_shocks[[0, 3]]).all()


def test_rfsv_q_label_raises_naming_paths():
    p = _rfsv(n_days=1, n_paths=4)
    duck = SimpleNamespace(prices=p.prices, steps_per_day=1, measure="Q", diagnostics=dict(p.diagnostics))
    with pytest.raises(ValueError, match="paths"):
        shocks_from_rfsv(duck, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)


# --------------------------------------------------------------------------------------------- #
# Heston (VR-G7)
# --------------------------------------------------------------------------------------------- #
XI = 0.4
P_PARAMS = heston.HestonParams(kappa=G7["kappa"], theta=G7["theta"], xi=XI, rho=-0.6, v0=G7["v0"], measure="P",
                               lam=0.0)


def _heston(T, n_steps, n_paths, *, seed=20261205, store="terminal", S0=100.0):
    return heston.simulate_paths(P_PARAMS, S0, T, n_steps, n_paths, mu=0.05, measure="P", store=store, seed=seed)


def test_vr_g7_stored_oracle_values_recompute():
    re = O.recompute_golden("VR-G7")
    assert_close(re["E_v_h"], O.GOLDENS["VR-G7"].values["E_v_h"], rtol=1e-11)
    for h in G7["h"]:
        m, v = O.heston_p_v_moments_ncx2(kappa=G7["kappa"], theta=G7["theta"], xi=XI, v0=G7["v0"], h=h)
        assert_close(m, O.heston_p_mean_v(kappa=G7["kappa"], theta=G7["theta"], v0=G7["v0"], h=h), rtol=1e-11)
        assert_close(v, O.heston_p_var_v(kappa=G7["kappa"], theta=G7["theta"], xi=XI, v0=G7["v0"], h=h),
                     rtol=1e-9)


@pytest.mark.replication
def test_vr_g7_mean_variance_at_the_horizon():
    n = 40_000
    sessions = (1, 10, 1)
    est, se, truth, budget = [], [], [], []
    for i, (h, hs) in enumerate(zip(G7["h"], sessions)):
        p = _heston(h, 4 * hs, n, seed=20261205 + i)
        s = shocks_from_heston(p, underlying=UND, S0=100.0, horizon_sessions=hs, horizon_years=h)
        assert s.v_T is not None and s.v_T.shape == (n,)
        assert_close(s.v_T, p.v_T, rtol=1e-15, atol=1e-300)
        assert_close(s.spot_shocks, p.S_T / 100.0 - 1.0, rtol=1e-15, atol=1e-300)
        assert s.horizon_sessions == hs and s.drift_convention == "continuous_annual"
        assert_close(s.drift, 0.05, rtol=1e-15)
        Ev = O.heston_p_mean_v(kappa=G7["kappa"], theta=G7["theta"], v0=G7["v0"], h=h)
        Vv = O.heston_p_var_v(kappa=G7["kappa"], theta=G7["theta"], xi=XI, v0=G7["v0"], h=h)
        est.append(float(np.mean(s.v_T)))
        se.append(math.sqrt(Vv / n))
        truth.append(Ev)
        budget.append(0.02 * abs(Ev - G7["v0"]))
    for e, s_, t, b in zip(est, se, truth, budget):
        assert_mc_within(e, s_, t, n_tests=len(est), abs_floor=b, label="E^P[v_h]")
    assert_close(truth, O.GOLDENS["VR-G7"].values["E_v_h"], rtol=1e-11)


def test_heston_rules():
    p = _heston(10 * ONE_DAY, 10, 8)
    s = shocks_from_heston(p, underlying=UND, S0=100.0, horizon_sessions=7, horizon_years=10 * ONE_DAY)
    assert s.point_in_time is False and s.reason == "origin_state_unverified" and s.model_id == "heston"
    assert s.horizon_sessions == 7                      # recorded, never converted (VR4)
    # Q-labelled paths
    q = heston.HestonParams(kappa=3.0, theta=0.03, xi=XI, rho=-0.6, v0=0.04)
    pq = heston.simulate_paths(q, 100.0, 0.1, 5, 4, mu=0.03, measure="Q-model:heston", r=0.03, q=0.0, seed=1)
    with pytest.raises(ValueError, match="paths"):
        shocks_from_heston(pq, underlying=UND, S0=100.0, horizon_sessions=1, horizon_years=0.1)
    # S0 required
    with pytest.raises(TypeError):
        shocks_from_heston(p, underlying=UND, horizon_sessions=1, horizon_years=10 * ONE_DAY)  # noqa
    for bad in (None, 0.0, -1.0, float("nan"), True):
        with pytest.raises(ValueError, match="S0"):
            shocks_from_heston(p, underlying=UND, S0=bad, horizon_sessions=1, horizon_years=10 * ONE_DAY)
    # S0 cross-check on stored paths
    pf = _heston(0.05, 5, 4, store="full")
    ok = shocks_from_heston(pf, underlying=UND, S0=100.0, horizon_sessions=1, horizon_years=0.05)
    assert ok.n_paths == 4
    with pytest.raises(ValueError, match="S0"):
        shocks_from_heston(pf, underlying=UND, S0=100.0 * (1.0 + 1e-13), horizon_sessions=1, horizon_years=0.05)
    # horizon clock
    with pytest.raises(ValueError, match="horizon_years"):
        shocks_from_heston(pf, underlying=UND, S0=100.0, horizon_sessions=1, horizon_years=0.05 + 2e-12)
    ok2 = shocks_from_heston(pf, underlying=UND, S0=100.0, horizon_sessions=1, horizon_years=0.05 + 5e-13)
    assert ok2.n_paths == 4


def test_heston_sample_on_a_bs_iv_book_runs_with_the_v_t_note():
    p = _heston(ONE_DAY, 1, 2000)
    s = shocks_from_heston(p, underlying=UND, S0=100.0, horizon_sessions=1, horizon_years=ONE_DAY)
    res = var_report(call_book(), snapshot(), s, financing="none")
    assert "v_T_not_used: joint (S, v) revaluation Deferred" in res.diagnostics["notes"]
    assert res.distribution_measure == "P" and res.pricing_measures == ("Q",)
    assert np.isfinite(res.var[0.01]) and res.point_in_time is False
    # the P&L is a function of the spot shock alone (v_T ignored): the oracle BS revaluation reproduces it
    bk = dict(O.VR_G3_BOOK)
    want = O.toy_book_pnl(s.spot_shocks, shock="simple", **bk)
    assert_close(res.pnl, want, rtol=1e-12, atol=1e-12)


def test_a_book_with_a_heston_basis_row_raises_naming_book():
    p = _heston(ONE_DAY, 1, 50)
    s = shocks_from_heston(p, underlying=UND, S0=100.0, horizon_sessions=1, horizon_years=ONE_DAY)
    spec = PricerSpec("heston", params={"kappa": 2.0, "theta": 0.04, "xi": 0.3, "rho": -0.5, "v0": 0.04})
    with pytest.raises(ValueError, match="book"):
        var_report(call_book(), snapshot(), s, financing="none", policy=PricingPolicy(european=spec))
    pol = PricingPolicy(by_position={"C": spec})
    with pytest.raises(ValueError, match="book"):
        var_report(call_book(), snapshot(), s, financing="none", policy=pol)
