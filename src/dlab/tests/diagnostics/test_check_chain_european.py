"""check_chain on European marks, lognormal family (contract §8.2-8.3; SPEC_MERTON §3.2, §6.2).

Covers: one hand-built violating input per European check id, detected with the right id and the
caller's strike indices (strikes are passed unsorted); arbitrage-free BSM chains give zero
findings (q > 0, a non-flat DiscountCurve, the ME-11 non-uniform ladder, S = 1e4, discrete
dividends as an escrowed carry); the ME-11 numbers; the B16 wiring against
``dlab.exposure.quality.parity_quality``; the market-mode half-spread band; skip reasons; and input
validation. B4 is American-only: the European maturity counterexamples (GV-ME-25) are not flagged.

Goldens: every chain is priced by the independent oracle ``dlab.tests._p5_oracle`` (``bs``,
``gen_bsm``) or comes from contract Appendix A constants; never from the code under test.
Sources: contract §8; ERRATA ME-09, ME-11, ME-15, MS-12.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve, DividendSchedule
from dlab.diagnostics.rational_bounds import TolerancePolicy, check_chain, check_snapshot
from dlab.tests import _p5_oracle as orc
from dlab.tests._helpers import assert_close

S, R, Q, SIG = 100.0, 0.05, 0.02, 0.20
EPS = float(np.finfo(float).eps)
EU_IDS = {"B1.nonneg", "B3.call_lower", "B3.put_lower", "B6.call_monotone", "B6.put_monotone",
          "B7.call_upper", "B10.call_convex", "B10.put_convex", "B11.call_slope",
          "B11.put_slope", "B16.parity", "B17.put_upper"}


def _bs_marks(K, T, *, S=S, r=R, q=Q, sigma=SIG):
    K = np.asarray(K, float)
    return orc.bs(S, K, T, r, sigma, q, "call"), orc.bs(S, K, T, r, sigma, q, "put")


def _flagged(rep):
    return {(f.check_id, f.expiry_index, f.strike_indices) for f in rep.findings}


# --------------------------------------------------------------------------------------------- #
# zero findings on arbitrage-free BSM chains
# --------------------------------------------------------------------------------------------- #
def test_bsm_chain_q_positive_multi_expiry_unsorted_input():
    taus = [2.0, 0.25, 1.0]                                   # any order
    K = np.array([130.0, 60.0, 100.0, 95.0, 80.0, 105.0, 120.0, 70.0, 90.0, 110.0])
    Ks = [K, K[::-1].copy(), np.sort(K)]
    calls, puts = zip(*(_bs_marks(k, t) for k, t in zip(Ks, taus)))
    rep = check_chain(S, Ks, taus, list(calls), list(puts), r=R, q=Q)
    assert rep.passed and rep.findings == ()
    assert set(rep.checks_run) == EU_IDS
    skipped = dict(rep.checks_skipped)
    for cid in ("B2.american_intrinsic", "B4.maturity", "B5.american_ge_european",
                "B16.american_bracket", "MS28.american_upper", "B18.american_put_premium",
                "B8.european_exact"):
        assert skipped[cid] == "american_only"


def test_bsm_chain_on_a_non_flat_curve():
    """Generalized BSM (Merton Eq. 38) on a pillar curve: P(tau) from the curve, T_eff = s^2 tau."""
    curve = DiscountCurve.from_zero_rates([0.25, 1.0, 3.0], [0.01, 0.04, 0.035])
    taus = np.array([0.1, 0.5, 1.0, 2.5])
    K = np.linspace(60.0, 150.0, 19)
    Ks, calls, puts = [], [], []
    for t in taus:
        DF, c = float(curve.df(t)), math.exp(-Q * t)
        Ks.append(K)
        calls.append(np.array([orc.gen_bsm(S, k, DF, SIG**2 * t, c, "call") for k in K]))
        puts.append(np.array([orc.gen_bsm(S, k, DF, SIG**2 * t, c, "put") for k in K]))
    rep = check_chain(S, Ks, taus, calls, puts, discount=curve, q=Q)
    assert rep.passed, rep.findings[:3]
    rep_df = check_chain(S, Ks, taus, calls, puts, discount=curve.df(taus), q=Q)
    assert rep_df.passed


@pytest.mark.replication
def test_me11_non_uniform_ladder():
    """Replication (exact; ERRATA ME-11): K = [80, 81, 100, 101, 130], S 100, T 1, r 5%, sigma 20%:
    np.diff(C, 2) = [-12.442, 12.767, -7.765] while the divided-difference slope changes are
    [0.1485, 0.1765, 0.2372] > 0; the chain is arbitrage-free and gets zero findings."""
    K = np.array([80.0, 81.0, 100.0, 101.0, 130.0])
    C, P = _bs_marks(K, 1.0, q=0.0)
    assert_close(np.diff(C, 2), [-12.442, 12.767, -7.765], atol=6e-4, label="raw 2nd diff")
    assert_close(np.diff(np.diff(C) / np.diff(K)), [0.1485, 0.1765, 0.2372], atol=6e-5,
                 label="slope changes")
    rep = check_chain(S, K, 1.0, C, P, r=R, q=0.0)
    assert rep.passed and "B10.call_convex" in rep.checks_run


def test_scale_1e4_chain_and_parity_residual():
    """S = 1e4 (scale-invariant floor 1e-10 S = 1e-6): zero findings; the parity residual of the
    oracle prices stays at rounding level (contract §8.3: <= 4.6e-13 measured)."""
    S4 = 1e4
    K = S4 * np.array([0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3])
    C, P = _bs_marks(K, 1.0, S=S4)
    rep = check_chain(S4, K, 1.0, C, P, r=R, q=Q)
    assert rep.passed
    resid = np.array(rep.diagnostics["parity"]["residual"], dtype=float)
    assert resid.size == K.size
    assert np.max(np.abs(resid)) <= 4.6e-12          # 10x the contract's measured 4.6e-13
    assert_close(rep.diagnostics["floor"], 1e-10 * S4, rtol=1e-12, label="floor")


def test_discrete_dividends_as_escrowed_carry():
    """European marks on the escrowed spot S~ = S - PV(D); DividendSchedule carry = S~/S."""
    divs = DividendSchedule([0.2, 0.45, 0.7, 0.95], [1.0, 1.0, 1.25, 1.25])
    taus = [0.3, 0.8, 1.5]
    K = np.linspace(70.0, 130.0, 13)
    Ks, calls, puts = [], [], []
    for t in taus:
        St = S - float(divs.pv(t, R))
        Ks.append(K)
        calls.append(orc.bs(St, K, t, R, SIG, 0.0, "call"))
        puts.append(orc.bs(St, K, t, R, SIG, 0.0, "put"))
    rep = check_chain(S, Ks, taus, calls, puts, r=R, dividends=divs)
    assert rep.passed, rep.findings[:3]
    # the same marks against a continuous q = 0 carry break parity (missing dividends: ME-15)
    rep0 = check_chain(S, Ks, taus, calls, puts, r=R)
    assert any(f.check_id == "B16.parity" for f in rep0.findings)
    with pytest.raises(ValueError, match="dividends"):
        check_chain(S, Ks, taus, calls, puts, discount=np.exp(-R * np.array(taus)),
                    dividends=divs)


def test_b4_european_counterexamples_not_flagged():
    """GV-ME-25: European call (S 150, K 100, r 1%, q 6%, sigma 20%) T 1 42.6157 > T 5 27.3169 and
    put (S 50, K 100, r 5%) T 1 45.1253 > T 5 30.2086 are correct European prices: B4 is
    American-only (Eq. 4) and is skipped with that reason."""
    g = orc.GOLDENS["GV-ME-21-25"].values["b4_counterexamples"]
    c1, c5 = orc.bs(150.0, 100.0, 1.0, 0.01, 0.2, 0.06), orc.bs(150.0, 100.0, 5.0, 0.01, 0.2, 0.06)
    assert_close([c1, c5], g["call"], rtol=1e-12, label="call counterexample")
    rep = check_chain(150.0, [[100.0], [100.0]], [1.0, 5.0], [[c1], [c5]], None, r=0.01, q=0.06)
    assert rep.passed and dict(rep.checks_skipped)["B4.maturity"] == "american_only"
    p1 = orc.bs(50.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put")
    p5 = orc.bs(50.0, 100.0, 5.0, 0.05, 0.2, 0.0, "put")
    assert_close([p1, p5], g["put"], rtol=1e-12, label="put counterexample")
    rep = check_chain(50.0, [[100.0], [100.0]], [1.0, 5.0], None, [[p1], [p5]], r=0.05)
    assert rep.passed


# --------------------------------------------------------------------------------------------- #
# one violating input per European check id
# --------------------------------------------------------------------------------------------- #
def _one(K, C=None, P=None, T=1.0, **kw):
    kw.setdefault("r", R)
    kw.setdefault("q", Q)
    return check_chain(S, np.asarray(K, float), T, C, P, **kw)


def test_violation_b1_nonneg():
    C, _ = _bs_marks([200.0], 1.0)
    rep = _one([200.0], C=np.array([-1e-6]))
    assert _flagged(rep) == {("B1.nonneg", 0, (0,))}
    assert rep.findings[0].severity == "ERROR"
    assert C[0] > 0


def test_violation_b3_call_lower():
    K = np.array([60.0])
    lower = S * math.exp(-Q) - 60.0 * math.exp(-R)
    rep = _one(K, C=np.array([lower - 1e-4]))
    assert _flagged(rep) == {("B3.call_lower", 0, (0,))}
    assert_close(rep.findings[0].magnitude, 1e-4, rtol=1e-6, label="B3 magnitude")


def test_violation_b3_put_lower():
    lower = 150.0 * math.exp(-R) - S * math.exp(-Q)
    rep = _one([150.0], P=np.array([lower - 1e-4]))
    assert _flagged(rep) == {("B3.put_lower", 0, (0,))}


def test_violation_b7_call_upper():
    rep = _one([1.0], C=np.array([S * math.exp(-Q) + 1e-4]))
    assert _flagged(rep) == {("B7.call_upper", 0, (0,))}


def test_violation_b17_put_upper():
    rep = _one([300.0], P=np.array([300.0 * math.exp(-R) + 1e-4]))
    assert _flagged(rep) == {("B17.put_upper", 0, (0,))}


def test_violation_b16_parity():
    C, P = _bs_marks([100.0], 1.0)
    rep = _one([100.0], C=C, P=P + 1e-3)
    assert _flagged(rep) == {("B16.parity", 0, (0,))}
    assert_close(rep.findings[0].magnitude, 1e-3, rtol=1e-9, label="parity magnitude")


@pytest.mark.parametrize("cid, right, bump, K", [
    ("B6.call_monotone", "call", +1e-3, (110.0, 100.0)),       # C(110) > C(100)
    ("B6.put_monotone", "put", -1e-3, (90.0, 80.0)),           # P(90) < P(80), both OTM
])
def test_violation_b6(cid, right, bump, K):
    K = np.array(K)                             # unsorted: caller index 1 is the lower strike
    C, P = _bs_marks(K, 1.0)
    V = C if right == "call" else P
    V = np.array([V[1] + bump, V[1]])
    rep = _one(K, C=V if right == "call" else None, P=V if right == "put" else None)
    assert _flagged(rep) == {(cid, 0, (1, 0))}
    assert rep.findings[0].unit == "slope"


@pytest.mark.parametrize("cid, right", [("B11.call_slope", "call"), ("B11.put_slope", "put")])
def test_violation_b11(cid, right):
    """Slope -0.99 < -e^{-rT} = -0.951 (call) / +0.99 > e^{-rT} (put) between K = 100 and 101."""
    K = np.array([100.0, 101.0])
    C, P = _bs_marks(K, 1.0)
    if right == "call":
        rep = _one(K, C=np.array([C[0], C[0] - 0.99]))
    else:
        rep = _one(K, P=np.array([P[0], P[0] + 0.99]))
    assert _flagged(rep) == {(cid, 0, (0, 1))}
    assert_close(rep.findings[0].magnitude, 0.99 - math.exp(-R), rtol=1e-9, label="B11 magnitude")


@pytest.mark.parametrize("cid, right", [("B10.call_convex", "call"), ("B10.put_convex", "put")])
def test_violation_b10(cid, right):
    """A 1.5 bump at the middle strike of [90, 100, 110] makes the ladder concave there."""
    K = np.array([100.0, 90.0, 110.0])           # caller order; sorted triple is (1, 0, 2)
    C, P = _bs_marks(K, 1.0)
    V = (C if right == "call" else P).copy()
    V[0] += 1.5
    rep = _one(K, C=V if right == "call" else None, P=V if right == "put" else None)
    assert _flagged(rep) == {(cid, 0, (1, 0, 2))}
    assert rep.findings[0].unit == "slope_change"


def test_findings_carry_reference_style_and_detail():
    C, P = _bs_marks([100.0], 1.0)
    rep = _one([100.0], C=C, P=P + 1e-3)
    f = rep.findings[0]
    assert f.style == "european" and "parity" in f.reference.lower()
    assert "K=100" in f.detail and f.expiry_index == 0


# --------------------------------------------------------------------------------------------- #
# market mode: the half-spread band (tol = max(1e-6 S, k sum |w| hs))
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("shift, flagged", [(0.02, False), (0.05, True)])
def test_market_mode_half_spread_band(shift, flagged):
    C, P = _bs_marks([100.0], 1.0)
    P = P + shift
    hs = 0.015
    rep = _one([100.0], C=C, P=P, call_bid=C - hs, call_ask=C + hs, put_bid=P - hs,
               put_ask=P + hs, policy=TolerancePolicy(mode="market"))
    par = [f for f in rep.findings if f.check_id == "B16.parity"]
    assert bool(par) is flagged
    if flagged:
        assert_close(par[0].tol_used, 2 * hs, rtol=1e-12, label="band = hs_C + hs_P")
        assert par[0].severity == "WARNING"


def test_market_floor_without_spreads():
    C, P = _bs_marks([100.0], 1.0)
    rep = _one([100.0], C=C, P=P + 5e-5, policy=TolerancePolicy(mode="market"))
    assert rep.passed                                   # 5e-5 <= 1e-6 S = 1e-4
    rep = _one([100.0], C=C, P=P + 5e-4, policy=TolerancePolicy(mode="market"))
    assert rep.findings and _flagged(rep) == {("B16.parity", 0, (0,))}
    assert_close(rep.findings[0].tol_used, 1e-6 * S, rtol=1e-12, label="market floor")
    assert rep.findings[0].severity == "WARNING"


def test_engine_band():
    """engine_rel_error e adds sum |w| e S to the band (a two-leg parity: 2 e S)."""
    C, P = _bs_marks([100.0], 1.0)
    rep = _one([100.0], C=C, P=P + 1.5e-4, policy=TolerancePolicy(engine_rel_error=1e-6))
    assert rep.passed
    rep = _one([100.0], C=C, P=P + 2.5e-4, policy=TolerancePolicy(engine_rel_error=1e-6))
    assert_close(rep.findings[0].tol_used, 2e-6 * S, rtol=1e-12, label="engine band")


# --------------------------------------------------------------------------------------------- #
# B16 wiring against exposure.quality.parity_quality
# --------------------------------------------------------------------------------------------- #
def test_wiring_b16_parity_vs_parity_quality():
    """Wiring test: check_snapshot's parity residuals equal parity_quality's (same chain, same
    carry convention) within atol 4 eps (|C| + |P| + S e^{-q tau} + K e^{-r tau}) per pair (the
    two codes may associate the sum differently; contract §8.3)."""
    from dlab.data.synthetic import bs_chain
    from dlab.exposure.quality import parity_quality

    snap = bs_chain(S, R, Q, SIG, [0.25, 0.75, 1.5], np.linspace(70.0, 130.0, 13), noise=0.01,
                    seed=11)
    pq = parity_quality(snap)
    rep = check_snapshot(snap)
    par = rep.diagnostics["parity"]
    mine = {(t, k): v for t, k, v in zip(par["tau"], par["K"], par["residual"])}
    assert len(mine) == pq.n_pairs == 39
    for t, k, c, p, res in zip(pq.tau, pq.K, pq.call_mid, pq.put_mid, pq.residual):
        atol = 4 * EPS * (abs(c) + abs(p) + S * math.exp(-Q * t) + k * math.exp(-R * t))
        assert abs(mine[(float(t), float(k))] - res) <= atol, (t, k)
    # noise 0.01 on each mid with a 2% spread: parity breaches are flagged by both codes alike
    flagged = {(f.expiry_index, f.strike_indices) for f in rep.findings
               if f.check_id == "B16.parity"}
    assert len(flagged) == int(pq.n_breach)


def test_check_snapshot_market_defaults():
    from dlab.data.synthetic import bs_chain

    snap = bs_chain(S, R, Q, SIG, [0.5, 1.0], np.linspace(80.0, 120.0, 9))
    rep = check_snapshot(snap)
    assert rep.passed and rep.measure == "traded" and rep.policy.mode == "market"
    assert rep.style == "european"
    with pytest.raises(ValueError, match="snapshot"):
        check_snapshot({"S": 100.0})


# --------------------------------------------------------------------------------------------- #
# skip reasons
# --------------------------------------------------------------------------------------------- #
def test_missing_puts_or_calls_skip_with_reason():
    K = np.array([90.0, 100.0, 110.0])
    C, P = _bs_marks(K, 1.0)
    rep = _one(K, C=C)
    skipped = dict(rep.checks_skipped)
    assert skipped["B16.parity"] == "missing_puts" and skipped["B17.put_upper"] == "missing_puts"
    rep = _one(K, P=P)
    skipped = dict(rep.checks_skipped)
    assert skipped["B16.parity"] == "missing_calls" and skipped["B7.call_upper"] == "missing_calls"
    with pytest.raises(ValueError, match="calls"):
        _one(K)


def test_single_strike_expiries_skip_difference_checks():
    C, P = _bs_marks([100.0], 1.0)
    rep = check_chain(S, [[100.0], [100.0]], [0.5, 1.0], [C, C], [P, P], r=R, q=Q)
    skipped = dict(rep.checks_skipped)
    for cid in ("B6.call_monotone", "B11.put_slope", "B10.call_convex"):
        assert skipped[cid] == "single_strike_expiries"
    # mixed: one ladder, one single strike -> checks run, the single strike is a partial skip
    K = np.array([90.0, 100.0, 110.0])
    C3, P3 = _bs_marks(K, 1.0)
    rep = check_chain(S, [K, [100.0]], [1.0, 2.0], [C3, _bs_marks([100.0], 2.0)[0]],
                      [P3, _bs_marks([100.0], 2.0)[1]], r=R, q=Q)
    assert rep.passed and "B6.call_monotone" in rep.checks_run
    parts = rep.diagnostics["partial_skips"]
    assert {"check_id": "B6.call_monotone", "expiry_index": 1,
            "reason": "single_strike_expiry"} in [dict(p) for p in parts]


# --------------------------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("args, kw, name", [
    ((S, [100.0, 100.0], 1.0, [1.0, 1.0], None), {}, "strikes"),          # duplicate strikes
    ((S, [0.0, 100.0], 1.0, [1.0, 1.0], None), {}, "strikes"),            # K <= 0 (lognormal)
    ((S, [90.0, 100.0], 1.0, [1.0], None), {}, "calls"),                  # length mismatch
    ((S, [90.0, 100.0], 1.0, [1.0, np.inf], None), {}, "calls"),          # inf mark
    ((S, [[90.0], [100.0]], [1.0, 1.0], [[1.0], [1.0]], None), {}, "taus"),   # duplicate taus
    ((S, [[90.0], [100.0]], [1.0, -1.0], [[1.0], [1.0]], None), {}, "taus"),  # tau <= 0
    ((S, [[90.0]], [1.0, 2.0], [[1.0]], None), {}, "strikes"),            # one ladder, 2 taus
    ((0.0, [100.0], 1.0, [1.0], None), {}, "S"),                          # S <= 0 (lognormal)
    ((S, [100.0], 1.0, [1.0], None), {"style": "bermudan"}, "style"),
    ((S, [100.0], 1.0, [1.0], None), {"model_family": "sabr"}, "model_family"),
    ((S, [100.0], 1.0, [1.0], None), {"european_calls": [1.0]}, "european_calls"),
    ((S, [100.0], 1.0, [1.0], None), {"call_bid": [0.9]}, "call_ask"),
    ((S, [100.0], 1.0, [1.0], None), {"call_stderr": [-1.0]}, "call_stderr"),
    ((S, [100.0], 1.0, [1.0], None), {"policy": "market"}, "policy"),
])
def test_validation(args, kw, name):
    kw = dict(kw)
    kw.setdefault("r", R)
    with pytest.raises(ValueError, match=name):
        check_chain(*args, **kw)
