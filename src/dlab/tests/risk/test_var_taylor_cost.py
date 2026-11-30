"""Regression (review finding R3-HV-04): Taylor levels after the first cost no extra full revaluation.

``var_report`` ran one full ``revalue_scenarios`` call per Taylor level and threw away the full P&L of every call
after the first, so the default ("A", "B") about doubled the cost of a report with a per-cell pricer. With vol
shocks 0 and r, q held, the engine's Taylor P&L of a scenario is a quadratic in the relative shock
ds (Δ·S·ds + ½Γ·S²·ds² + Θ·h, plus charm·S·ds·h at level "B"), so a later level is evaluated on all
paths from a few probe shocks. This file checks that

* the full sample is revalued exactly once, whatever the number of levels;
* each level's Taylor P&L equals a direct engine call at that level on the whole sample (rtol 1e-12) for the
  closed-form BS policy and for a per-cell binomial policy, and the BS level "B" also matches the oracle
  Δ-Γ-Θ + charm·dS·h (the oracle in ``_p8_oracle.risk`` and a finite-difference charm written in-test).

Sources: Phase 8 contract §10.1 (var_report), VR-G3; review finding R3-HV-04.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.exposure import p_scenarios as PS
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.exposure.scenarios import revalue_scenarios
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import risk as O
from dlab.tests.risk.test_shock_adapters import call_book, garch_sample, snapshot


def _count_full_calls(monkeypatch, n):
    calls = []
    real = PS.revalue_scenarios

    def spy(*args, **kw):
        calls.append((np.asarray(kw["spot_shocks"]).size, kw["taylor_level"]))
        return real(*args, **kw)

    monkeypatch.setattr(PS, "revalue_scenarios", spy)
    return calls


@pytest.mark.parametrize("levels", [("A", "B"), ("B", "A"), ("B",)])
def test_the_full_sample_is_revalued_once(monkeypatch, levels):
    s = garch_sample(1, 3000, seed=11)
    calls = _count_full_calls(monkeypatch, s.n_paths)
    res = PS.var_report(call_book(), snapshot(), s, financing="none", taylor_levels=levels)
    full = [c for c in calls if c[0] == s.n_paths]
    assert len(full) == 1, calls
    assert res.taylor_levels == levels


def _direct_taylor(book, snap, s, lev, policy=None):
    kw = {} if policy is None else {"policy": policy}
    r = revalue_scenarios(book, snap, spot_shocks=s.spot_shocks, vol_shocks=np.zeros(s.n_paths), taylor_level=lev,
                          horizon=s.horizon_years, shock_source=s.distribution_measure, **kw)
    return np.asarray(r.taylor, dtype=float)


def _charm_fd(S=100.0, K=100.0, T=0.25, r=0.03, iv=0.20, eps=1e-5):
    d = lambda t: O.bs_greeks(S, K, t, r, iv)["delta"]          # noqa: E731
    return -(d(T + eps) - d(T - eps)) / (2 * eps)              # dDelta/dt, calendar time (tau falls)


def test_taylor_levels_match_direct_engine_calls_bs():
    s = garch_sample(1, 3000, seed=11)
    res = PS.var_report(call_book(), snapshot(), s, financing="none")
    for lev in ("A", "B"):
        assert_close(res.pnl_taylor[lev], _direct_taylor(call_book(), snapshot(), s, lev), rtol=1e-12, atol=1e-12,
                     label=lev)
    dS = 100.0 * s.spot_shocks
    dgt = O.toy_book_pnl(np.log1p(s.spot_shocks), level="B", **O.VR_G3_BOOK)
    assert_close(res.pnl_taylor["B"], dgt + _charm_fd() * dS * O.VR_G3_BOOK["h"], rtol=1e-7, atol=1e-9)


def test_taylor_levels_match_direct_engine_calls_binomial():
    pol = PricingPolicy(european=PricerSpec("binomial"))
    s = garch_sample(1, 60, seed=12)
    res = PS.var_report(call_book(), snapshot(), s, financing="none", policy=pol)
    for lev in ("A", "B"):
        assert_close(res.pnl_taylor[lev], _direct_taylor(call_book(), snapshot(), s, lev, pol), rtol=1e-12,
                     atol=1e-12, label=lev)


def test_a_failed_probe_check_falls_back_to_a_full_call(monkeypatch):
    s = garch_sample(1, 500, seed=13)
    ref = PS.var_report(call_book(), snapshot(), s, financing="none")
    monkeypatch.setattr(PS, "_PROBE_RTOL", -1.0)                  # no probe can pass: force the fallback
    calls = _count_full_calls(monkeypatch, s.n_paths)
    res = PS.var_report(call_book(), snapshot(), s, financing="none")
    assert len([c for c in calls if c[0] == s.n_paths]) == 2
    assert "full sample" in res.diagnostics["revaluation"]["calls"][1]
    assert_close(res.pnl_taylor["B"], ref.pnl_taylor["B"], rtol=1e-12, atol=1e-12)
