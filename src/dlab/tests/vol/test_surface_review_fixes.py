"""``dlab.vol.surface`` regressions from the Phase 7 independent review (R1-SS-01, R1-SS-03).

R1-SS-01: a natural cubic slice interpolant can undershoot to w <= 0 between nodes. The build must not emit a
RuntimeWarning (§0.5, VF4 pattern), the arbitrage report must flag the region (Durrleman's g is undefined
there), ``VolSurface.iv`` must return NaN with a per-cell diagnostic code, ``OTMPrice`` must stay silent and
``skew_spot_vol_beta`` must raise a ValueError naming K instead of a bare math domain error.
Expected region: an independent natural cubic spline (scipy ``CubicSpline``, bc_type "natural") through the
generating nodes k = ln(K/F), w = sigma^2 tau (F = S because r = q = 0).

R1-SS-03: ``parity_weighting="wls_spread"`` with one locked (bid == ask) call/put pair must not raise for the
whole build (SF2 "the sweep never raises, except for invalid arguments"); the locked pair is excluded from the
WLS and counted. Expected forward: an in-test WLS (v = 1/(h_C^2 + h_P^2)) over the remaining pairs with the known
DF (the SF3 known-DF formula F = sum v [(C - P)/DF + K] / sum v).

Sources: Phase 7 contract §0.3 SF2, SF3, SF8, SF9, SF10, SF11, §0.5; review findings R1-SS-01, R1-SS-03.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import bs_chain
from dlab.tests._helpers import assert_close
from dlab.vol import surface as sf

S0, TAU = 100.0, 0.02
KS = np.array([80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0])
VOLS = np.array([0.9, 0.9, 0.9, 0.9, 0.06, 0.06, 0.06, 0.06, 0.06])


def _undershoot_snapshot():
    return bs_chain(S0, 0.0, 0.0, lambda K, t: np.interp(K, KS, VOLS), [TAU], KS)


def _negative_region():
    """Independent: the k-interval(s) where the natural cubic through the generating nodes is <= 0."""
    k = np.log(KS / S0)
    w = VOLS**2 * TAU
    cs = CubicSpline(k, w, bc_type="natural")
    kg = np.linspace(k[0], k[-1], 200001)
    wg = cs(kg)
    neg = wg <= 0.0
    assert neg.any(), "test design: the natural cubic must undershoot below zero"
    return kg[neg].min(), kg[neg].max(), float(kg[np.argmin(wg)])


def _build_strict(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return sf.build_surface(_undershoot_snapshot(), **kw)


def test_cubic_undershoot_build_emits_no_runtime_warning_and_flags_nonpositive_w():
    lo, hi, _ = _negative_region()
    surf = _build_strict(interpolation="cubic")
    assert surf.slices[0].status == "ok"
    hits = [f for f in surf.arbitrage.findings
            if f.check == "butterfly_durrleman" and "non-positive total variance" in f.detail]
    assert hits, [f.detail for f in surf.arbitrage.findings]
    for f in hits:                                   # every flagged point lies in the true w <= 0 region
        assert lo - 2e-3 <= f.k <= hi + 2e-3, (f.k, lo, hi)
        assert f.magnitude > 0.0 and f.slices == (0,)
    assert not surf.arbitrage.passed
    assert surf.arbitrage.diagnostics["n_nonpositive_w"][0] > 0


def test_cubic_undershoot_iv_is_nan_with_a_diagnostic_code():
    _, _, k_worst = _negative_region()
    surf = _build_strict(interpolation="cubic")
    K = S0 * np.exp(np.array([k_worst, math.log(100.0 / S0)]))      # one w <= 0 cell, one node cell
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        iv, info = surf.iv(K, TAU, return_info=True)
    assert math.isnan(iv[0]) and info["code"][0] == "nonpositive_total_variance"
    assert_close(iv[1], 0.06, atol=1e-10, label="node iv")
    assert info["code"][1] == "ok"
    iv_s, info_s = surf.iv(float(K[0]), TAU, return_info=True)
    assert math.isnan(iv_s) and info_s["code"] == "nonpositive_total_variance"
    _, info_nan = surf.iv(np.array([np.nan]), TAU, return_info=True)
    assert info_nan["code"].tolist() == ["nan_input"]


def test_cubic_undershoot_otm_price_and_skew_beta_do_not_misbehave():
    _, _, k_worst = _negative_region()
    surf = _build_strict(interpolation="cubic", extrapolation="flat")
    Kbad = S0 * math.exp(k_worst)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        p = surf.otm_price(TAU)(np.array([Kbad, 100.0]))
    assert math.isnan(p[0]) and math.isfinite(p[1])
    with pytest.raises(ValueError, match="K"):
        sf.skew_spot_vol_beta(surf, TAU, rule="sticky_strike", K=Kbad)


def test_pchip_on_the_same_chain_has_no_nonpositive_w_finding():
    """Negative control: pchip preserves positivity of the nodes, so no 'non-positive total variance'."""
    surf = _build_strict(interpolation="pchip")
    assert not any("non-positive total variance" in f.detail for f in surf.arbitrage.findings)
    assert surf.arbitrage.diagnostics["n_nonpositive_w"][0] == 0
    assert math.isfinite(surf.arbitrage.min_g[0])


# ---------------------------------------------------------------------------------------------- R1-SS-03
def _locked_snapshot():
    snap = bs_chain(100.0, 0.04, 0.015, 0.2, [0.5, 1.0], np.arange(70.0, 131.0, 5.0), noise=0.05, seed=3,
                    rel_spread=0.05)
    bid, ask = np.array(snap.bid, float), np.array(snap.ask, float)
    lock = (snap.tau == 0.5) & (snap.K == 100.0)
    assert lock.sum() == 2
    bid[lock] = snap.mid[lock]
    ask[lock] = snap.mid[lock]
    return OptionChainSnapshot(snap.asof, snap.underlying, snap.S, snap.tau, snap.K, snap.right, bid, ask,
                               r=snap.r, q=snap.q, mid=snap.mid), lock


def test_wls_spread_with_one_locked_pair_does_not_raise_and_excludes_the_pair():
    snap, lock = _locked_snapshot()
    surf = sf.build_surface(snap, parity_weighting="wls_spread")
    s05, s1 = surf.slices
    assert s05.status == "ok" and s1.status == "ok"
    assert s05.parity["n_pairs_dropped_spread"] == 1 and s1.parity["n_pairs_dropped_spread"] == 0
    # independent known-DF WLS over the remaining pairs of tau .5
    keep = np.asarray(snap.filter_quotes().keep, bool)            # the default filters the build applies
    m = (snap.tau == 0.5) & ~lock & keep
    Ks = np.array([k for k in np.unique(snap.K[m])
                   if np.sum(m & (snap.K == k)) == 2])                 # strikes with both legs kept
    C = np.array([snap.mid[m & (snap.K == k) & (snap.right == "call")][0] for k in Ks])
    P = np.array([snap.mid[m & (snap.K == k) & (snap.right == "put")][0] for k in Ks])
    hC = np.array([0.5 * (snap.ask - snap.bid)[m & (snap.K == k) & (snap.right == "call")][0] for k in Ks])
    hP = np.array([0.5 * (snap.ask - snap.bid)[m & (snap.K == k) & (snap.right == "put")][0] for k in Ks])
    DF = math.exp(-0.04 * 0.5)
    v = 1.0 / (hC**2 + hP**2)
    F_ref = float(np.sum(v * ((C - P) / DF + Ks)) / np.sum(v))
    assert s05.parity["n_pairs"] == Ks.size
    assert_close(s05.F, F_ref, rtol=1e-13, label="WLS forward without the locked pair")


def test_wls_spread_all_pairs_locked_in_one_expiry_gives_forward_unavailable():
    snap0, _ = _locked_snapshot()
    bid, ask = np.array(snap0.bid, float), np.array(snap0.ask, float)
    lock = snap0.tau == 0.5
    bid[lock] = snap0.mid[lock]
    ask[lock] = snap0.mid[lock]
    snap = OptionChainSnapshot(snap0.asof, snap0.underlying, snap0.S, snap0.tau, snap0.K, snap0.right, bid,
                               ask, r=snap0.r, q=snap0.q, mid=snap0.mid)
    surf = sf.build_surface(snap, parity_weighting="wls_spread", filters={"drop_zero_bid": False})
    s05, s1 = surf.slices
    assert s05.status == "forward_unavailable" and math.isnan(s05.F)
    assert s05.parity["status"] == "insufficient_pairs"
    assert s1.status == "ok"
