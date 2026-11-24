"""Tests for dlab.exposure.quality.parity_quality (Phase 3 contract §5; catalog BS.C15, ME.C12
parity).

Goldens come from closed forms (``tests/_p3_oracle.py``, in-test exp arithmetic), never from the
code under test. Tolerances for "residual == 0" follow ERRATA GP-17: |eps| <= 1e-12 (S + K max(tau, 1)).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import bs_chain
from dlab.exposure.quality import QUALITY_STATUS, ParityQuality, parity_quality
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

ASOF = "2026-11-20T21:00:00Z"
S0, R0, Q0 = 100.0, 0.05, 0.02


def _gp17(S, K, tau):
    """ERRATA GP-17 scale: 1e-12 (S + K max(tau, 1))."""
    return 1e-12 * (S + np.asarray(K) * np.maximum(np.asarray(tau), 1.0))


def _model_chain(taus, strikes, *, S=S0, r_price=R0, q_price=Q0, sigma=0.2, r_chain=None,
                 q_chain=None, half_spread=0.01, style="european", F=None, mid_shift=None):
    """Chain whose mids are oracle BSM prices at (r_price, q_price) but that STORES (r_chain,
    q_chain) (defaults: the pricing values). bid / ask = mid -/+ half_spread."""
    taus = np.atleast_1d(np.asarray(taus, float))
    strikes = np.atleast_1d(np.asarray(strikes, float))
    tau = np.repeat(taus, 2 * strikes.size)
    K = np.tile(np.repeat(strikes, 2), taus.size)
    right = np.array(["call", "put"] * (K.size // 2))
    mid = np.asarray(orc.price(S, K, tau, r_price, sigma, q_price, right), float)
    if mid_shift is not None:
        mid = mid + mid_shift
    bid, ask = mid - half_spread, mid + half_spread
    return OptionChainSnapshot(ASOF, "SYN", S, tau, K, right, bid, ask,
                               r=R0 if r_chain is None else r_chain,
                               q=Q0 if q_chain is None else q_chain,
                               mid=mid, F=F, style=style)


# ----------------------------------------------------------------------------- acceptance (§5)

def test_synthetic_bs_chain_zero_residual_no_breach():
    """bs_chain (noise 0, non-clipping spreads), 3 expiries, both rights, q > 0 so b != r."""
    smile = lambda K, tau: 0.2 + 0.15 * (K / 100.0 - 1.0) ** 2 + 0.02 * tau
    chain = bs_chain(S0, R0, Q0, smile, [0.25, 1.0, 2.0], np.linspace(60.0, 140.0, 17),
                     rel_spread=0.02, noise=0.0)
    pq = parity_quality(chain)
    assert isinstance(pq, ParityQuality)
    assert pq.n_pairs == 3 * 17
    assert np.all(np.abs(pq.residual) <= _gp17(S0, pq.K, pq.tau))
    assert pq.n_breach == 0 and not pq.breach.any()
    assert set(pq.status.tolist()) == {"ok"}
    assert pq.n_american == 0 and pq.n_excluded == 0
    assert pq.max_abs <= float(np.max(_gp17(S0, pq.K, pq.tau)))
    assert pq.forward_source == "carry"
    assert pq.measure == "traded"
    # the per-pair r, q, df are the chain's exogenous values (BS v2 §6.2: "report q used")
    assert_close(pq.r, R0, rtol=1e-15)
    assert_close(pq.q, Q0, rtol=1e-15)
    assert_close(pq.df, np.exp(-R0 * pq.tau), rtol=1e-15)


def test_model_pair_golden():
    """K = 110, tau = 1, S = 100, r = .05, q = .02, sigma = .2 (contract §5 constants)."""
    C, P = 5.18858175378017, 11.803951118183186
    # the constants are the independent closed form
    assert_close(orc.price(S0, 110.0, 1.0, R0, 0.2, Q0, "call"), C, rtol=1e-14)
    assert_close(orc.price(S0, 110.0, 1.0, R0, 0.2, Q0, "put"), P, rtol=1e-14)
    chain = OptionChainSnapshot(ASOF, "SYN", S0, [1.0, 1.0], [110.0, 110.0], ["call", "put"],
                                [C - 0.01, P - 0.01], [C + 0.01, P + 0.01], r=R0, q=Q0,
                                mid=[C, P])
    pq = parity_quality(chain)
    assert pq.n_pairs == 1
    assert abs(pq.residual[0]) <= 1e-12 * (S0 + 110.0)
    assert_close(pq.call_mid, C, rtol=1e-15)
    assert_close(pq.put_mid, P, rtol=1e-15)
    assert pq.status[0] == "ok"


def test_wrong_carry_omitted_q_gives_intercept():
    """Quotes priced with q = .02 but the chain says q = 0: eps = -S(1 - e^{-q tau}), flat in K."""
    chain = _model_chain([0.25, 1.0], np.linspace(80.0, 120.0, 9), q_chain=0.0)
    pq = parity_quality(chain)
    expected = {0.25: -0.498752080731768, 1.0: -1.9801326693244747}
    for tau, a in expected.items():
        assert_close(a, -S0 * (1.0 - math.exp(-Q0 * tau)), rtol=1e-14)    # in-test closed form
        e = int(np.flatnonzero(pq.expiry_tau == tau)[0])
        assert_close(pq.expiry_intercept[e], a, rtol=1e-10)
        assert abs(pq.expiry_slope[e]) <= 1e-12
        assert_close(pq.expiry_mean_residual[e], a, rtol=1e-10)
        assert pq.expiry_n[e] == 9
        assert_close(pq.residual[pq.tau == tau], a, rtol=1e-10)
    # the chain's q is what is reported, not the true one
    assert_close(pq.q, 0.0, atol=1e-300)


def test_wrong_rate_gives_slope():
    """Quotes priced with r = 5% but the chain says r = 4%: eps = K (e^{-.04} - e^{-.05}), tau 1."""
    chain = _model_chain([1.0], np.linspace(80.0, 120.0, 9), r_chain=0.04)
    pq = parity_quality(chain)
    b = 0.009560014651609
    assert_close(b, math.exp(-0.04) - math.exp(-0.05), rtol=1e-12)
    assert_close(pq.expiry_slope[0], b, rtol=1e-10)
    assert abs(pq.expiry_intercept[0]) <= 1e-10
    i = int(np.flatnonzero(pq.K == 110.0)[0])
    assert_close(pq.residual[i], 1.0516016116770075, rtol=1e-10)
    assert_close(pq.r, 0.04, rtol=1e-15)


@pytest.mark.parametrize("shift, flagged", [(0.05, True), (0.015, False)])
def test_corrupted_call_mid(shift, flagged):
    """Full spreads of .02 per leg (tol .02): +.05 on one call quote flags only that pair; +.015
    is inside the band."""
    taus, strikes = [0.5, 1.0], np.linspace(90.0, 110.0, 5)
    chain = _model_chain(taus, strikes, half_spread=0.01)
    target = int(np.flatnonzero((chain.tau == 0.5) & (chain.K == 100.0)
                                & (chain.right == "call"))[0])
    bump = np.zeros(chain.n)
    bump[target] = shift
    bad = OptionChainSnapshot(ASOF, "SYN", S0, chain.tau, chain.K, chain.right, chain.bid + bump,
                              chain.ask + bump, r=R0, q=Q0, mid=chain.mid + bump)
    pq = parity_quality(bad)
    assert_close(pq.tol, 0.02, rtol=1e-12)
    hit = (pq.tau == 0.5) & (pq.K == 100.0)
    assert_close(pq.residual[hit], shift, rtol=1e-10)
    if flagged:
        assert pq.breach.tolist() == hit.tolist()
        assert pq.n_breach == 1
        assert pq.status[hit][0] == "breach"
        assert set(pq.status[~hit].tolist()) == {"ok"}
    else:
        assert pq.n_breach == 0 and set(pq.status.tolist()) == {"ok"}


def test_american_chain_all_american_no_breach():
    """A CRR-priced American chain: every pair is 'american' and never a breach (the dividend-
    adjusted bracket of ERRATA ME-09 / MS-28 belongs to Phase 5)."""
    from dlab.models import binomial

    S, r, q, sig = 100.0, 0.05, 0.04, 0.25
    strikes = np.linspace(80.0, 120.0, 9)
    taus = [0.5, 1.0]
    tau = np.repeat(taus, 2 * strikes.size)
    K = np.tile(np.repeat(strikes, 2), len(taus))
    right = np.array(["call", "put"] * (K.size // 2))
    mid = np.empty(K.size)
    for rt in ("call", "put"):
        m = right == rt
        mid[m] = np.asarray(binomial.price(S, K[m], tau[m], r, sig, q, rt, style="american",
                                           steps=301).price, float)
    chain = OptionChainSnapshot(ASOF, "SYN", S, tau, K, right, mid * 0.999, mid * 1.001,
                                r=r, q=q, mid=mid, style="american")
    pq = parity_quality(chain)
    assert pq.n_pairs == 18
    assert set(pq.status.tolist()) == {"american"}
    assert pq.n_american == 18 and pq.n_breach == 0 and not pq.breach.any()
    assert np.all(np.isfinite(pq.residual))
    # the early-exercise premium is visible: as a European check some pairs would have breached
    assert np.any(np.abs(pq.residual) > pq.tol)
    # no evaluated pairs -> summary statistics are NaN (never a plausible number)
    assert math.isnan(pq.max_abs) and math.isnan(pq.median_abs)
    assert np.all(pq.expiry_n == 0)


def _precedence_chain(style="european"):
    """Five strikes at tau = .5 with one data-quality case each (see test bodies)."""
    strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    base = _model_chain([0.5], strikes, half_spread=0.01)
    bid, ask, mid = base.bid.copy(), base.ask.copy(), base.mid.copy()

    def row(K, right):
        return int(np.flatnonzero((base.K == K) & (base.right == right))[0])

    i = row(90.0, "call")                     # missing: NaN mid (and NaN quote)
    bid[i] = ask[i] = mid[i] = np.nan
    i = row(95.0, "put")                      # crossed put quote, finite mids
    bid[i], ask[i] = mid[i] + 0.02, mid[i] - 0.02
    i = row(100.0, "call")                    # spread unavailable (NaN bid), mid supplied
    bid[i] = np.nan
    i = row(105.0, "put")                     # spread unavailable (NaN ask), mid off by .01
    ask[i] = np.nan
    mid[i] += 0.01
    i = row(110.0, "call")                    # crossed call AND NaN put mid -> missing wins
    bid[i], ask[i] = mid[i] + 0.02, mid[i] - 0.02
    j = row(110.0, "put")
    bid[j] = ask[j] = mid[j] = np.nan
    return OptionChainSnapshot(ASOF, "SYN", S0, base.tau, base.K, base.right, bid, ask, r=R0,
                               q=Q0, mid=mid, style=style)


def test_status_precedence_and_counts():
    pq = parity_quality(_precedence_chain(), floor_rel=1e-6)
    assert pq.status.tolist() == ["missing", "crossed", "spread_unavailable",
                                  "spread_unavailable", "missing"]
    assert pq.breach.tolist() == [False, False, False, True, False]
    assert pq.n_pairs == 5 and pq.n_breach == 1 and pq.n_american == 0
    assert pq.n_excluded == 3                          # 2 missing + 1 crossed (data quality)
    counts = pq.diagnostics["status_counts"]
    assert counts == {"ok": 0, "breach": 0, "american": 0, "spread_unavailable": 2,
                      "crossed": 1, "missing": 2}
    assert set(counts) == set(QUALITY_STATUS)
    floor = 1e-6 * S0
    assert_close(pq.tol[2:4], floor, rtol=1e-15)     # NaN bid / ask -> the floor
    assert np.isnan(pq.tol[1])                         # crossed: no band
    assert np.isnan(pq.residual[0]) and np.isnan(pq.residual[4])
    assert_close(pq.residual[3], -0.01, rtol=1e-9)
    # summaries use the evaluated pairs only (explicit mask, count reported; L10)
    assert pq.diagnostics["n_evaluated"] == 2
    assert pq.diagnostics["n_summary_excluded"] == 3
    assert_close(pq.max_abs, 0.01, rtol=1e-9)
    assert_close(pq.median_abs, 0.5 * (0.01 + abs(pq.residual[2])), rtol=1e-9)


def test_american_precedence_over_crossed_but_not_missing():
    pq = parity_quality(_precedence_chain(style="american"))
    assert pq.status.tolist() == ["missing", "american", "american", "american", "missing"]
    assert not pq.breach.any() and pq.n_breach == 0
    assert pq.n_american == 3 and pq.n_excluded == 2


def test_nan_quotes_excluded_and_counted():
    chain = _model_chain([0.5, 1.0], np.linspace(90.0, 110.0, 5))
    bid, ask, mid = chain.bid.copy(), chain.ask.copy(), chain.mid.copy()
    drop = [1, 6, 13]                                  # a put, a call, a put in three pairs
    bid[drop] = ask[drop] = np.nan
    mid[drop] = np.nan
    nanc = OptionChainSnapshot(ASOF, "SYN", S0, chain.tau, chain.K, chain.right, bid, ask,
                               r=R0, q=Q0, mid=mid)
    pq = parity_quality(nanc)
    assert pq.n_pairs == 10                            # NaN pairs are kept (finite_only=False)
    assert pq.n_excluded == 3 and int((pq.status == "missing").sum()) == 3
    assert pq.n_breach == 0
    assert pq.diagnostics["n_evaluated"] == 7
    assert pq.max_abs <= float(np.max(_gp17(S0, pq.K, pq.tau)))
    assert int(pq.expiry_n.sum()) == 7


def test_rq_mismatch_is_missing_and_listed():
    chain = _model_chain([0.5], np.linspace(90.0, 110.0, 5))
    r = np.full(chain.n, R0)
    q = np.full(chain.n, Q0)
    r[int(np.flatnonzero((chain.K == 100.0) & (chain.right == "put"))[0])] = 0.051
    q[int(np.flatnonzero((chain.K == 110.0) & (chain.right == "call"))[0])] = 0.021
    mm = OptionChainSnapshot(ASOF, "SYN", S0, chain.tau, chain.K, chain.right, chain.bid,
                             chain.ask, r=r, q=q, mid=chain.mid)
    pq = parity_quality(mm)
    bad = np.isin(pq.K, [100.0, 110.0])
    assert pq.status[bad].tolist() == ["missing", "missing"]
    assert set(pq.status[~bad].tolist()) == {"ok"}
    assert np.all(np.isnan(pq.residual[bad])) and np.all(np.isnan(pq.r[bad]))
    assert np.all(np.isnan(pq.q[bad])) and np.all(np.isnan(pq.df[bad]))
    listed = pq.diagnostics["rq_mismatch"]
    assert len(listed) == 2
    assert {round(e["K"], 9) for e in listed} == {100.0, 110.0}
    assert pq.n_excluded == 2


def test_forward_chain_uses_F_and_warns_carry_ignores_it():
    taus, strikes = [0.5, 1.0], np.linspace(90.0, 110.0, 5)
    tau_rows = np.repeat(taus, 10)
    F_true = S0 * np.exp((R0 - Q0) * tau_rows)
    good = _model_chain(taus, strikes, F=F_true)
    pq = parity_quality(good, forward="chain")
    assert pq.forward_source == "chain"
    assert np.all(np.abs(pq.residual) <= _gp17(S0, pq.K, pq.tau))
    warn = " ".join(pq.diagnostics["warnings"])
    assert "tautological" in warn and "VS-18" in warn

    off = _model_chain(taus, strikes, F=F_true + 1.0)  # a forward 1.00 too high
    pq_chain = parity_quality(off, forward="chain")
    assert_close(pq_chain.residual, -np.exp(-R0 * pq_chain.tau), rtol=1e-9)
    pq_carry = parity_quality(off)                     # default: F ignored
    assert pq_carry.forward_source == "carry"
    assert np.all(np.abs(pq_carry.residual) <= _gp17(S0, pq_carry.K, pq_carry.tau))
    assert not any("tautological" in w for w in pq_carry.diagnostics["warnings"])


def test_forward_chain_leg_mismatch_is_missing():
    taus, strikes = [0.5], np.linspace(90.0, 110.0, 5)
    F = np.full(10, S0 * math.exp((R0 - Q0) * 0.5))
    F[1] += 0.25                                       # the K = 90 put leg carries another F
    chain = _model_chain(taus, strikes, F=F)
    pq = parity_quality(chain, forward="chain")
    assert pq.status[0] == "missing" and np.isnan(pq.residual[0])
    assert len(pq.diagnostics["f_mismatch"]) == 1
    assert set(pq.status[1:].tolist()) == {"ok"}
    assert parity_quality(chain).status[0] == "ok"    # carry: F is not used at all


def test_tolerance_formula():
    """tol = max(floor_rel S, k (hs_C + hs_P)), hs = (ask - bid)/2."""
    chain = _model_chain([0.5], [100.0], half_spread=0.0)
    mid = chain.mid
    bid = mid - np.array([0.02, 0.01])                 # call hs .02, put hs .01
    ask = mid + np.array([0.02, 0.01])
    c = OptionChainSnapshot(ASOF, "SYN", S0, chain.tau, chain.K, chain.right, bid, ask, r=R0,
                            q=Q0, mid=mid)
    assert_close(parity_quality(c).tol, 0.03, rtol=1e-12)
    assert_close(parity_quality(c, k=2.0).tol, 0.06, rtol=1e-12)
    assert_close(parity_quality(c, floor_rel=1e-3).tol, 0.1, rtol=1e-12)
    assert_close(parity_quality(c, k=0.0).tol, 1e-6 * S0, rtol=1e-12)


def test_per_expiry_ols_needs_two_strikes():
    chain = _model_chain([0.25, 0.5, 1.0], [95.0, 100.0, 105.0])
    bid, ask, mid = chain.bid.copy(), chain.ask.copy(), chain.mid.copy()
    # tau .25: keep one pair; tau .5: no evaluated pair; tau 1: all three
    kill = np.flatnonzero(((chain.tau == 0.25) & (chain.K != 100.0) & (chain.right == "call"))
                          | ((chain.tau == 0.5) & (chain.right == "put")))
    bid[kill] = ask[kill] = mid[kill] = np.nan
    c = OptionChainSnapshot(ASOF, "SYN", S0, chain.tau, chain.K, chain.right, bid, ask, r=R0,
                            q=Q0, mid=mid)
    pq = parity_quality(c)
    assert pq.expiry_tau.tolist() == [0.25, 0.5, 1.0]
    assert pq.expiry_n.tolist() == [1, 0, 3]
    assert np.isnan(pq.expiry_intercept[0]) and np.isnan(pq.expiry_slope[0])
    assert_close(pq.expiry_mean_residual[0],
                 pq.residual[(pq.tau == 0.25) & (pq.K == 100.0)][0], rtol=1e-15, atol=1e-300)
    assert np.isnan(pq.expiry_mean_residual[1])
    assert np.isnan(pq.expiry_intercept[1]) and np.isnan(pq.expiry_slope[1])
    assert np.isfinite(pq.expiry_intercept[2]) and np.isfinite(pq.expiry_slope[2])
    assert pq.expiry_n.dtype == np.int64


def test_mask_restricts_rows():
    chain = _model_chain([0.25, 1.0], np.linspace(90.0, 110.0, 5))
    pq = parity_quality(chain, mask=chain.tau == 0.25)
    assert pq.n_pairs == 5 and np.all(pq.tau == 0.25)
    assert pq.expiry_tau.tolist() == [0.25]
    with pytest.raises(ValueError, match="mask"):
        parity_quality(chain, mask=np.ones(3, bool))


def test_no_pairs_gives_empty_result_with_warning():
    c = OptionChainSnapshot(ASOF, "SYN", S0, [0.5, 0.5], [95.0, 100.0], ["call", "call"],
                            [5.0, 3.0], [5.2, 3.2], r=R0, q=Q0)
    pq = parity_quality(c)
    assert pq.n_pairs == 0 and pq.residual.shape == (0,) and pq.status.shape == (0,)
    assert pq.expiry_tau.shape == (0,)
    assert math.isnan(pq.max_abs) and math.isnan(pq.median_abs)
    assert any("no matched" in w for w in pq.diagnostics["warnings"])
    empty = OptionChainSnapshot(ASOF, "SYN", S0, [], [], [], [], [], r=R0, q=Q0)
    pe = parity_quality(empty, forward="chain")
    assert pe.n_pairs == 0 and pe.n_breach == 0 and pe.expiry_n.shape == (0,)
    assert math.isnan(pe.max_abs)


def test_input_validation():
    chain = _model_chain([0.5], [100.0])
    with pytest.raises(ValueError, match="OptionChainSnapshot"):
        parity_quality({"S": 100.0})
    for bad in (-1.0, np.inf, np.nan, True, None, "1"):
        with pytest.raises(ValueError, match="k"):
            parity_quality(chain, k=bad)
    for bad in (-1e-6, np.inf, np.nan, False):
        with pytest.raises(ValueError, match="floor_rel"):
            parity_quality(chain, floor_rel=bad)
    with pytest.raises(ValueError, match="forward"):
        parity_quality(chain, forward="parity")


def test_result_labels_units_and_immutability():
    pq = parity_quality(_precedence_chain())
    assert pq.measure == "traded"
    arrays = ("tau", "K", "call_mid", "put_mid", "residual", "tol", "r", "q", "df", "status",
              "breach", "expiry_tau", "expiry_mean_residual", "expiry_intercept",
              "expiry_slope", "expiry_n")
    scalars = ("n_pairs", "n_breach", "n_american", "n_excluded", "max_abs", "median_abs")
    for name in arrays + scalars:
        assert name in pq.units and isinstance(pq.units[name], str) and pq.units[name]
    for name in arrays:
        a = getattr(pq, name)
        assert isinstance(a, np.ndarray) and not a.flags.writeable
    for name in ("n_pairs", "n_breach", "n_american", "n_excluded"):
        assert type(getattr(pq, name)) is int
    assert type(pq.max_abs) is float and type(pq.median_abs) is float
    assert pq.status.dtype.kind == "U" and pq.breach.dtype == bool
    with pytest.raises(TypeError):
        pq.units["tau"] = "x"
    with pytest.raises(dataclasses.FrozenInstanceError):
        pq.measure = "Q"
    with pytest.raises(ValueError):
        dataclasses.replace(pq, measure="not-a-measure")
    assert "breach" in QUALITY_STATUS and QUALITY_STATUS[0] == "ok"


def test_pairing_is_the_chain_matched_pairs():
    """Contract §5: pairing uses ``chain.matched_pairs(mask, finite_only=False)`` (no third
    pairing code): on a row-shuffled chain with a NaN-mid pair and a mask, the pairs are exactly
    the chain's, and on finite pairs forward="chain" reproduces ``chain.parity_residuals``."""
    base = _model_chain([0.25, 0.5, 1.0], np.linspace(90.0, 110.0, 5),
                        F=S0 * np.exp((R0 - Q0) * np.repeat([0.25, 0.5, 1.0], 10)))
    perm = np.random.default_rng(7).permutation(base.n)
    mid = base.mid[perm].copy()
    mid[3] = np.nan
    chain = OptionChainSnapshot(ASOF, "SYN", S0, base.tau[perm], base.K[perm],
                                base.right[perm], base.bid[perm], base.ask[perm], r=R0, q=Q0,
                                mid=mid, F=base.F[perm])
    mask = chain.tau != 0.5
    ci, pi = chain.matched_pairs(mask, finite_only=False)
    pq = parity_quality(chain, mask=mask, forward="chain")
    assert pq.diagnostics["call_idx"].tolist() == np.asarray(ci).tolist()
    assert pq.diagnostics["put_idx"].tolist() == np.asarray(pi).tolist()
    assert pq.n_pairs == len(ci) == 10 and pq.n_excluded == 1
    fin = np.isfinite(pq.residual)
    ref = chain.parity_residuals(mask)
    assert_close(pq.residual[fin], ref["residual"], rtol=1e-15, atol=1e-13)
    assert_close(pq.K[fin], ref["K"], rtol=1e-15)
    assert_close(pq.tau[fin], ref["tau"], rtol=1e-15)


def test_quality_module_hygiene():
    """Pure numpy: no pandas / matplotlib, and the pairing goes through matched_pairs."""
    import inspect

    import dlab.exposure.quality as mod

    src = inspect.getsource(mod)
    assert "matched_pairs(" in src and "_matched_pairs(" not in src
    assert "import pandas" not in src and "matplotlib" not in src
