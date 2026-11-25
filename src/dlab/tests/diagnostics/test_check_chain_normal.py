"""check_chain in normal-model mode (contract §8.2 "Normal mode", §8.3 GV-ME-26; plan §1.5).

In a normal (Bachelier) world the underlying can go negative, so the limited-liability bounds
B7 (f <= S c), B17 Cor. 1 (g <= K P), B9, B12' and the American S/K upper bounds (MS-28) do not
hold and are disabled (reason "limited_liability"); B1, the forward lower bounds B3, B16 parity,
B6, B10, B11, B2 and B5 stay, and strikes K <= 0 are allowed.

Goldens (GV-ME-26, ``_p5_oracle.bachelier``; r 0, T 1): Bachelier call F = S = 100, K 1,
sigma_n 100 is 107.491416 > S; put F = S = 10, K 10 is 39.894228 > K P. Both are correct normal
prices: not flagged in normal mode, flagged (B7, B17) in lognormal mode. A Bachelier chain
(r 3%, sigma_n 30, K in [-50, 150]) passes in normal mode.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.diagnostics.rational_bounds import check_chain
from dlab.tests import _p5_oracle as orc
from dlab.tests._helpers import assert_close

LL = ("B7.call_upper", "B17.put_upper", "MS28.american_upper", "B16.american_bracket")


def _bach(F, K, T, r, sn, right):
    return np.array([orc.bachelier(F, float(k), T, r, sn, right) for k in np.atleast_1d(K)])


@pytest.mark.replication
def test_gv_me_26_counterexamples():
    """Replication (exact): the two Bachelier counterexamples of GV-ME-26."""
    g = orc.GOLDENS["GV-ME-26-28"].values
    c = _bach(100.0, 1.0, 1.0, 0.0, 100.0, "call")
    p = _bach(10.0, 10.0, 1.0, 0.0, 100.0, "put")
    assert_close(c[0], g["bachelier_call"], rtol=1e-12, label="call")
    assert_close(p[0], g["bachelier_put"], rtol=1e-12, label="put")
    assert c[0] > 100.0 and p[0] > 10.0

    rep = check_chain(100.0, [1.0], 1.0, c, None, r=0.0, model_family="normal")
    assert rep.passed and dict(rep.checks_skipped)["B7.call_upper"] == "limited_liability"
    rep = check_chain(100.0, [1.0], 1.0, c, None, r=0.0)
    assert {f.check_id for f in rep.findings} == {"B7.call_upper"}

    rep = check_chain(10.0, [10.0], 1.0, None, p, r=0.0, model_family="normal")
    assert rep.passed and dict(rep.checks_skipped)["B17.put_upper"] == "limited_liability"
    rep = check_chain(10.0, [10.0], 1.0, None, p, r=0.0)
    assert {f.check_id for f in rep.findings} == {"B17.put_upper"}


def _bachelier_chain(r=0.03, sn=30.0, K=None):
    """F = 100 with r 3%: S c = F P, i.e. S = 100 and carry c = P (q = r)."""
    K = np.linspace(-50.0, 150.0, 41) if K is None else K
    F, T = 100.0, 1.0
    return K, _bach(F, K, T, r, sn, "call"), _bach(F, K, T, r, sn, "put")


def test_bachelier_chain_passes_in_normal_mode():
    K, C, P = _bachelier_chain()
    rep = check_chain(100.0, K, 1.0, C, P, r=0.03, q=0.03, model_family="normal")
    assert rep.passed, rep.findings[:3]
    assert rep.model_family == "normal"
    for cid in ("B1.nonneg", "B3.call_lower", "B3.put_lower", "B16.parity", "B6.call_monotone",
                "B6.put_monotone", "B10.call_convex", "B10.put_convex", "B11.call_slope",
                "B11.put_slope"):
        assert cid in rep.checks_run, cid
    skipped = dict(rep.checks_skipped)
    assert skipped["B7.call_upper"] == "limited_liability"
    assert skipped["B17.put_upper"] == "limited_liability"


def test_negative_strikes_need_normal_mode():
    K, C, P = _bachelier_chain()
    with pytest.raises(ValueError, match="strikes"):
        check_chain(100.0, K, 1.0, C, P, r=0.03, q=0.03)


def test_normal_mode_allows_non_positive_spot():
    """A spread-like underlying at S = -5 with the same Bachelier marks (F = -5 e^{rT})."""
    r, T, sn = 0.01, 0.5, 4.0
    S = -5.0
    F = S * math.exp(r * T)
    K = np.linspace(-15.0, 5.0, 11)
    C, P = _bach(F, K, T, r, sn, "call"), _bach(F, K, T, r, sn, "put")
    rep = check_chain(S, K, T, C, P, r=r, model_family="normal")
    assert rep.passed, rep.findings[:3]
    assert rep.diagnostics["scale"] >= 15.0            # floor scale max(|S|, max |K|)
    with pytest.raises(ValueError, match="S"):
        check_chain(S, K, T, C, P, r=r)


@pytest.mark.parametrize("cid, mutate", [
    ("B16.parity", lambda C, P: (C, P + 1e-3)),
    ("B6.call_monotone", lambda C, P: (np.r_[C[:-1], C[-2] + 1e-3], P)),
    ("B10.put_convex", lambda C, P: (C, np.r_[P[:20], P[20] + 2.0, P[21:]])),
    ("B11.put_slope", lambda C, P: (C, np.r_[P[:-1], P[-2] + 6.0])),
    ("B3.call_lower", lambda C, P: (np.r_[C[0] - 1e-3, C[1:]], P)),
])
def test_normal_mode_still_detects_violations(cid, mutate):
    K, C, P = _bachelier_chain()
    C2, P2 = mutate(C.copy(), P.copy())
    rep = check_chain(100.0, K, 1.0, C2, P2, r=0.03, q=0.03, model_family="normal")
    assert cid in {f.check_id for f in rep.findings}


def test_normal_mode_american_skips_limited_liability_bounds():
    K, C, P = _bachelier_chain()
    rep = check_chain(100.0, K, 1.0, C, P, r=0.03, q=0.03, model_family="normal",
                      style="american", european_calls=C, european_puts=P)
    skipped = dict(rep.checks_skipped)
    for cid in ("MS28.american_upper", "B16.american_bracket"):
        assert skipped[cid] == "limited_liability", cid
    assert "B2.american_intrinsic" in rep.checks_run and "B5.american_ge_european" in rep.checks_run
