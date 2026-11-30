"""``dlab.vol.surface.build_surface``: forward and discount routes (Phase 7 contract §2.2 rows SF-G3
"parity weighting (HP-31)" and "forward / discount routes"; SF3).

Goldens: the oracle parity fits ``_p7_oracle.surface.parity_ols`` / ``parity_wls`` /
``parity_known_df`` (independent numpy transcriptions), the closed forms S e^{(r - q) tau} and
e^{-r tau}. Chains: ``data.synthetic.bs_chain`` (a Phase 2 API) or the oracle's SF-G3 noisy quotes
packed into an ``OptionChainSnapshot``.

Sources: SPEC_heston_pq_box_rates §5, §6 A3; catalog HP.C06; contract SF3; ERRATA HP-31, ME-15, VS-23.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve
from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import bs_chain
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import surface as O
from dlab.vol.surface import build_surface

S, R, Q = 100.0, 0.04, 0.015
ASOF = "2026-01-02T21:00:00Z"
#: SF-G3 quotes are noisy and cheap in the wings: keep every positive-bid row (no spread cap)
SFG3_FILTERS = {"drop_zero_bid": False, "max_rel_spread": None}


# ------------------------------------------------------------------------------------------- SF-G3
def _sfg3_snapshot(seed):
    """The oracle's SF-G3 chain for one seed as a snapshot (bid / ask = mid -+ half spread). Pairs
    whose noisy bid would be negative cannot be represented (bid >= 0) and are dropped from both the
    snapshot and the oracle fit (29-33 of the 33 pairs remain)."""
    d = O.sfg3_quotes(seed)
    ok = (d["C"] - 0.5 * d["spread_C"] >= 0.0) & (d["P"] - 0.5 * d["spread_P"] >= 0.0)
    K = d["K"][ok]
    n = K.size
    mid = np.concatenate([d["C"][ok], d["P"][ok]])
    sp = np.concatenate([d["spread_C"][ok], d["spread_P"][ok]])
    snap = OptionChainSnapshot(ASOF, "SYN", O.SFG3["S"], np.full(2 * n, O.SFG3["T"]),
                               np.concatenate([K, K]), np.array(["call"] * n + ["put"] * n),
                               mid - 0.5 * sp, mid + 0.5 * sp, r=O.SFG3["r"], q=O.SFG3["q"], mid=mid)
    sub = {"K": K, "C": d["C"][ok], "P": d["P"][ok],
           "v": 1.0 / ((0.5 * d["spread_C"][ok]) ** 2 + (0.5 * d["spread_P"][ok]) ** 2)}
    return d, sub, snap


def _rmse_ratio(n_seeds):
    err = {"ols": [], "wls_spread": []}
    for seed in range(O.SFG3["seed0"], O.SFG3["seed0"] + n_seeds):
        d, _, snap = _sfg3_snapshot(seed)
        for pw in err:
            s = build_surface(snap, discount="parity", parity_weighting=pw,
                              filters=SFG3_FILTERS).slices[0]
            assert s.status == "ok"
            err[pw].append(s.F - d["F"])
    rmse = {k: math.sqrt(float(np.mean(np.square(v)))) for k, v in err.items()}
    return rmse["wls_spread"] / rmse["ols"]


def test_sfg3_wls_spread_beats_ols_50_seeds():
    """SF-G3 (HP-31), reduced: rmse_F(WLS) < 0.9 rmse_F(OLS) over seeds 1000..1049 (measured 0.566)."""
    assert _rmse_ratio(O.SFG3["n_seeds_short"]) < 0.9


@pytest.mark.slow
def test_sfg3_wls_spread_beats_ols_400_seeds():
    """SF-G3 (HP-31): rmse_F(WLS) < 0.8 rmse_F(OLS) over seeds 1000..1399 (measured 0.666 on the
    representable pairs; the oracle's all-pairs ratio is 0.63; about 5.5 s)."""
    assert _rmse_ratio(O.SFG3["n_seeds"]) < 0.8


@pytest.mark.parametrize("seed", [1000, 1001, 1137])
def test_sfg3_parity_fits_equal_the_oracle_fits(seed):
    """The OLS (snapshot.parity_forward) and spread-WLS fits with unknown DF, and the spread-WLS
    known-DF variant, equal the oracle's independent fits on the same pairs."""
    _, sub, snap = _sfg3_snapshot(seed)
    K, C, P, v = sub["K"], sub["C"], sub["P"], sub["v"]
    ols = build_surface(snap, discount="parity", filters=SFG3_FILTERS).slices[0]
    o = O.parity_ols(K, C, P)
    assert ols.forward_source == "parity_ols" and ols.discount_source == "parity"
    assert_close(ols.F, o["F"], rtol=1e-12)
    assert_close(ols.DF, o["DF"], rtol=1e-12)
    assert ols.parity["n_pairs"] == K.size
    wls = build_surface(snap, discount="parity", parity_weighting="wls_spread",
                        filters=SFG3_FILTERS).slices[0]
    ow = O.parity_wls(K, C, P, v)
    assert wls.forward_source == "parity_wls" and wls.parity["method"] == "wls_spread"
    assert_close(wls.F, ow["F"], rtol=1e-12)
    assert_close(wls.DF, ow["DF"], rtol=1e-12)
    assert_close(wls.parity["r_implied"], -math.log(ow["DF"]) / O.SFG3["T"], rtol=1e-10)
    known = build_surface(snap, parity_weighting="wls_spread", filters=SFG3_FILTERS).slices[0]
    DF = math.exp(-O.SFG3["r"] * O.SFG3["T"])
    assert known.discount_source == "snapshot"
    assert_close(known.DF, DF, rtol=1e-15)
    assert_close(known.F, O.parity_known_df(K, C, P, DF, v), rtol=1e-12)


# ------------------------------------------------------------------------------- routes
def _chain(taus=(0.25, 1.0)):
    K = np.arange(80.0, 121.0, 5.0)
    return bs_chain(S, R, Q, 0.2, list(taus), K, rel_spread=0.02)


def test_forward_snapshot_uses_snapshot_forward():
    """``forward="snapshot"``: F = snapshot.forward() = S e^{(r - q) tau} (F unset), label "Q", no
    parity fit run."""
    surf = build_surface(_chain(), forward="snapshot")
    for s in surf.slices:
        assert s.status == "ok"
        assert_close(s.F, S * math.exp((R - Q) * s.tau), rtol=1e-15)
        assert_close(s.DF, math.exp(-R * s.tau), rtol=1e-15)
        assert s.forward_source == "snapshot" and s.parity["status"] == "not_run"
        assert s.measures["F"] == ("Q",)
        assert_close(s.iv, 0.2, atol=1e-12)


def test_forward_snapshot_uses_a_given_snapshot_F_column():
    snap0 = _chain((0.5,))
    F_given = 101.5
    snap = OptionChainSnapshot(snap0.asof, snap0.underlying, snap0.S, snap0.tau, snap0.K, snap0.right,
                               snap0.bid, snap0.ask, r=R, q=Q, mid=snap0.mid,
                               F=np.full(snap0.n, F_given))
    s = build_surface(snap, forward="snapshot").slices[0]
    assert_close(s.F, F_given, rtol=1e-15)


def test_float_forward_single_expiry_and_multi_expiry_raise():
    """A float F is the forward of a single-expiry snapshot (source "given", label "Q"); on a
    multi-expiry snapshot it raises naming forward."""
    F = S * math.exp((R - Q) * 0.5)
    s = build_surface(_chain((0.5,)), forward=F).slices[0]
    assert s.forward_source == "given" and s.measures["F"] == ("Q",)
    assert_close(s.F, F, rtol=1e-15)
    assert_close(s.iv, 0.2, atol=1e-12)
    with pytest.raises(ValueError, match="forward"):
        build_surface(_chain(), forward=F)


def test_discount_parity_returns_the_fit_df():
    """``discount="parity"``: the slice DF is the OLS fit DF (oracle on the same pairs), labelled
    "Q-model-free"; it needs ``forward="parity"`` (ValueError naming discount otherwise)."""
    snap = _chain()
    surf = build_surface(snap, discount="parity")
    for s in surf.slices:
        m = snap.tau == s.tau
        K = snap.K[m & (snap.right == "call")]
        C = snap.mid[m & (snap.right == "call")]
        P = snap.mid[m & (snap.right == "put")]
        o = O.parity_ols(K, C, P)
        assert s.discount_source == "parity" and s.measures["DF"] == ("Q-model-free",)
        assert_close(s.DF, o["DF"], rtol=1e-12)
        assert_close(s.DF, s.parity["DF"], rtol=1e-15)
        assert_close(s.F, o["F"], rtol=1e-12)
    with pytest.raises(ValueError, match="discount"):
        build_surface(snap, forward="snapshot", discount="parity")


@pytest.mark.parametrize("label", [None, "Q-model-free"])
def test_discount_curve_df_source_and_label(label):
    """``discount=DiscountCurve.flat(r)``: DF = e^{-r tau}, source "curve", labelled
    ``discount_measure`` (default "Q"); the parity F is the known-DF equal-weight variant (oracle)."""
    snap = _chain()
    surf = build_surface(snap, discount=DiscountCurve.flat(R), discount_measure=label)
    for s in surf.slices:
        DF = math.exp(-R * s.tau)
        assert_close(s.DF, DF, rtol=1e-15)
        assert s.discount_source == "curve"
        assert s.measures["DF"] == ((label or "Q"),)
        m = snap.tau == s.tau
        K = snap.K[m & (snap.right == "call")]
        F_or = O.parity_known_df(K, snap.mid[m & (snap.right == "call")],
                                 snap.mid[m & (snap.right == "put")], DF)
        assert_close(s.F, F_or, rtol=1e-12)
        assert_close(s.F, S * math.exp((R - Q) * s.tau), rtol=1e-12)
    assert surf.diagnostics["discount_measure"] == (label or "Q")
    with pytest.raises(ValueError, match="discount_measure"):
        build_surface(snap, discount_measure="Q")             # a label without a curve
    with pytest.raises(ValueError, match="discount_measure"):
        build_surface(snap, discount=DiscountCurve.flat(R), discount_measure="not-a-label")


def test_discount_snapshot_rows_with_different_r_raise_naming_r():
    snap0 = _chain((0.5,))
    r = np.full(snap0.n, R)
    r[0] = R + 0.001
    snap = OptionChainSnapshot(snap0.asof, snap0.underlying, snap0.S, snap0.tau, snap0.K, snap0.right,
                               snap0.bid, snap0.ask, r=r, q=Q, mid=snap0.mid)
    with pytest.raises(ValueError, match=r"\br\b"):
        build_surface(snap)


def test_american_raises_naming_style_and_allow_sets_the_flag():
    snap0 = _chain((0.5,))
    snap = OptionChainSnapshot(snap0.asof, snap0.underlying, snap0.S, snap0.tau, snap0.K, snap0.right,
                               snap0.bid, snap0.ask, r=R, q=Q, mid=snap0.mid, style="american")
    with pytest.raises(ValueError, match="style"):
        build_surface(snap)
    surf = build_surface(snap, allow_american=True)
    assert "american_quotes_european_surface" in surf.flags


def test_wls_spread_without_spreads_raises_naming_parity_weighting():
    """Zero spreads on both legs give infinite WLS weights: ValueError naming parity_weighting."""
    snap = bs_chain(S, R, Q, 0.2, [0.5], np.arange(80.0, 121.0, 5.0), rel_spread=0.0)
    with pytest.raises(ValueError, match="parity_weighting"):
        build_surface(snap, parity_weighting="wls_spread", filters={"drop_zero_bid": False})
