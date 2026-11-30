"""Bachelier prices against the rational-bounds battery (Phase 8 contract §2.2 BA-G19; catalog BA.C17).

A ladder priced by ``dlab.models.bachelier.price`` passes ``check_chain(model_family="normal")`` (limited
liability disabled; negative strikes and spots allowed); the GV-ME-26 counterexamples (call F 100, K 1,
sigma_n 100; put F = K = 10, sigma_n 100; r 0, T 1) are correct normal prices that the lognormal mode flags
(B7 / B17). The prices are first checked against the oracle closed form, so the policy test runs on correct
marks.

Sources: catalog BA.C17; ERRATA GV-ME-26 (Phase 5); contract §0.6 (check_chain), §2.2 BA-G19; Phase 5
contract §8.2 "Normal mode".
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.diagnostics.rational_bounds import TolerancePolicy, check_chain
from dlab.models import bachelier
from dlab.tests import _p5_oracle
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

_CORE = ("B1.nonneg", "B3.call_lower", "B3.put_lower", "B16.parity", "B6.call_monotone", "B6.put_monotone",
         "B10.call_convex", "B10.put_convex", "B11.call_slope", "B11.put_slope")


def _ladder(S, K, T, r, q, sn):
    C = bachelier.price(S, K, T, r, sn, q, "call", allow_nonpositive_strike=True).price
    P = bachelier.price(S, K, T, r, sn, q, "put", allow_nonpositive_strike=True).price
    assert_close(C, O.price_spot(S, K, T, r, q, sn, "call"), rtol=1e-13, atol=1e-13, label="call marks")
    assert_close(P, O.price_spot(S, K, T, r, q, sn, "put"), rtol=1e-13, atol=1e-13, label="put marks")
    return C, P


@pytest.mark.parametrize("S, r, q, sn, T", [(100.0, 0.03, 0.01, 30.0, 1.0), (100.0, 0.05, 0.02, 20.0, 0.5),
                                            (2.0, 0.0, 0.0, 1.5, 2.0)])
def test_bachelier_ladder_passes_in_normal_mode(S, r, q, sn, T):
    K = np.linspace(-0.5 * S, 1.5 * S, 41)
    C, P = _ladder(S, K, T, r, q, sn)
    rep = check_chain(S, K, T, C, P, r=r, q=q, model_family="normal", policy=TolerancePolicy())
    assert rep.passed, rep.findings[:3]
    assert rep.model_family == "normal"
    for cid in _CORE:
        assert cid in rep.checks_run, cid
    skipped = dict(rep.checks_skipped)
    assert skipped["B7.call_upper"] == "limited_liability" and skipped["B17.put_upper"] == "limited_liability"


def test_negative_spot_ladder_passes_in_normal_mode():
    S, r, q, sn, T = -5.0, 0.02, 0.0, 4.0, 1.0
    K = np.linspace(-15.0, 5.0, 21)
    C, P = _ladder(S, K, T, r, q, sn)
    rep = check_chain(S, K, T, C, P, r=r, q=q, model_family="normal")
    assert rep.passed, rep.findings[:3]


def test_multi_expiry_ladder_passes_in_normal_mode():
    S, r, q, sn = 100.0, 0.03, 0.01, 25.0
    taus = np.array([0.25, 1.0, 3.0])
    strikes = [np.linspace(50.0, 150.0, 21)] * 3
    calls, puts = zip(*(_ladder(S, k, t, r, q, sn) for k, t in zip(strikes, taus)))
    rep = check_chain(S, strikes, taus, list(calls), list(puts), r=r, q=q, model_family="normal")
    assert rep.passed, rep.findings[:3]


def test_gv_me_26_counterexamples_flagged_in_lognormal_mode_only():
    c = bachelier.price(100.0, 1.0, 1.0, 0.0, 100.0, 0.0, "call").price
    p = bachelier.price(10.0, 10.0, 1.0, 0.0, 100.0, 0.0, "put").price
    g = _p5_oracle.GOLDENS["GV-ME-26-28"].values
    assert_close(c, g["bachelier_call"], rtol=1e-12, label="call")
    assert_close(p, g["bachelier_put"], rtol=1e-12, label="put")
    assert c > 100.0 and p > 10.0
    assert check_chain(100.0, [1.0], 1.0, [c], None, r=0.0, model_family="normal").passed
    rep = check_chain(100.0, [1.0], 1.0, [c], None, r=0.0)
    assert {f.check_id for f in rep.findings} == {"B7.call_upper"}
    assert check_chain(10.0, [10.0], 1.0, None, [p], r=0.0, model_family="normal").passed
    rep = check_chain(10.0, [10.0], 1.0, None, [p], r=0.0)
    assert {f.check_id for f in rep.findings} == {"B17.put_upper"}
