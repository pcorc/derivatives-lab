"""``dlab.vol.surface.build_surface``: smile round trip, node accounting, slice statuses and the snapshot
content id (Phase 7 contract §2.2 rows SF-G2, "accounting and statuses", "snapshot id (CH9)"; gate G1a).

Goldens: the generating smile ``_p7_oracle.surface.sfg2_sigma`` and the Black-76 forward / discount
factor S e^{(r - q) tau}, e^{-r tau} (closed forms); the chains are built with ``data.synthetic.bs_chain``
(a Phase 2 API, not the code under test).

Sources: SPEC_heston_pq_box_rates §5, §6 A3; catalog HP.C06; contract SF2-SF4, CH9; ERRATA HP-09, ME-15,
VS-23.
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
from dlab.vol.surface import SLICE_STATUS, VolSurface, build_surface, snapshot_content_id

S, R, Q = O.SFG2["S"], O.SFG2["r"], O.SFG2["q"]


def _sfg2_chain():
    taus = O.SFG2["taus"]
    strikes = [O.sfg2_slice(t)["K"] for t in taus]

    def sigma(K, tau):
        F = S * np.exp((R - Q) * tau)
        return O.sfg2_sigma(np.log(K / F), tau)

    return bs_chain(S, R, Q, sigma, list(taus), strikes, rel_spread=0.02, noise=0.0), sigma


@pytest.mark.parametrize("discount", ["snapshot", "parity", "curve"])
def test_sfg2_smile_round_trip_node_iv_equals_generating_sigma(discount):
    """SF-G2 (HP.C06): every node IV equals the generating sigma (atol 1e-12) and the OLS parity F the
    true forward (rtol 1e-12), with the snapshot DF, the parity DF and a flat curve DF."""
    snap, sigma = _sfg2_chain()
    disc = DiscountCurve.flat(R) if discount == "curve" else discount
    surf = build_surface(snap, discount=disc)
    assert isinstance(surf, VolSurface)
    assert len(surf.slices) == len(O.SFG2["taus"])
    n_nodes = 0
    for s in surf.slices:
        assert s.status == "ok"
        F_true = S * math.exp((R - Q) * s.tau)
        assert_close(s.F, F_true, rtol=1e-12, label=f"F at tau={s.tau}")
        assert_close(s.DF, math.exp(-R * s.tau), rtol=1e-12, label=f"DF at tau={s.tau}")
        assert_close(s.iv, sigma(s.K, s.tau), atol=1e-12, label=f"node iv at tau={s.tau}")
        assert_close(s.w, sigma(s.K, s.tau) ** 2 * s.tau, atol=1e-12)
        assert_close(s.k, np.log(s.K / s.F), atol=1e-15)
        assert np.all(np.diff(s.K) > 0)
        n_nodes += s.K.size
    assert n_nodes == O.compute_golden("SF-G2")["n_nodes"]


def test_sfg2_oracle_study_is_a_roundoff_bound():
    """The oracle's own round trip (bisection at the OLS parity F) is at roundoff, so the library's
    1e-12 tolerance above is not hiding an oracle error."""
    g = O.compute_golden("SF-G2")
    assert g["max_rel_F"] <= O.ROUNDOFF_BOUNDS[("SF-G2", "max_rel_F")]
    assert g["max_iv_err_parity_df"] <= O.ROUNDOFF_BOUNDS[("SF-G2", "max_iv_err_parity_df")]


def test_default_options_and_slice_fields():
    """G1a: the default build records its options, the slice forward / discount sources, the parity
    record and per-slice diagnostics."""
    snap, _ = _sfg2_chain()
    surf = build_surface(snap)
    assert surf.interpolation == "pchip" and surf.extrapolation is None
    assert surf.time_extrapolation is None and surf.weights == "vega"
    assert surf.model_id == "vol_surface:pchip"
    assert surf.underlying == snap.underlying and surf.S == S
    assert surf.asof == np.datetime64(snap.asof, "us")
    assert surf.snapshot_id == snapshot_content_id(snap)
    assert_close(surf.taus, np.asarray(O.SFG2["taus"]), rtol=1e-15)
    for s in surf.slices:
        assert s.forward_source == "parity_ols" and s.discount_source == "snapshot"
        assert s.parity["status"] == "ok" and s.parity["n_pairs"] == 41
        for key in ("F", "DF", "se_F", "n_pairs", "resid_sd", "r_implied", "status", "method"):
            assert key in s.parity
        assert_close(s.parity["r_implied"], R, atol=1e-12)
        assert s.interpolation == "pchip"
        assert_close(np.sum(s.weight), 1.0, rtol=1e-14)
        assert np.all(s.use_in_fit)
        assert set(s.right.tolist()) <= {"call", "put"}
        assert np.all((s.right == "call") == (s.K >= s.F))
        assert s.k_range == (float(s.k[0]), float(s.k[-1]))
        d = s.diagnostics
        assert d["n_in"] == 82 and d["n_nodes"] == 41 and d["n_itm_leg_unused"] == 41
        assert d["n_no_otm_quote"] == 0
    explicit = build_surface(snap, snapshot_id="my-snapshot")
    assert explicit.snapshot_id == "my-snapshot"


# ------------------------------------------------------------------------------- accounting / statuses
def _bad_chain():
    """Three expiries: tau .25 with injected missing / crossed / zero-bid / no-OTM rows; tau .5 with one
    strike pair only (parity insufficient); tau 1 with every row missing (no quotes)."""
    K = np.array([80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0])
    base = bs_chain(S, R, Q, 0.2, [0.25], K, rel_spread=0.02)
    one = bs_chain(S, R, Q, 0.2, [0.5], np.array([100.0]), rel_spread=0.02)
    empty = bs_chain(S, R, Q, 0.2, [1.0], np.array([95.0, 105.0]), rel_spread=0.02)
    cols = {c: np.concatenate([getattr(x, c) for x in (base, one, empty)])
            for c in ("tau", "K", "right", "bid", "ask", "mid")}
    bid, ask, mid = cols["bid"].copy(), cols["ask"].copy(), cols["mid"].copy()

    def row(tau, k, right):
        return int(np.flatnonzero((cols["tau"] == tau) & (cols["K"] == k) & (cols["right"] == right))[0])

    i_missing = row(0.25, 80.0, "put")             # OTM put, bid missing
    bid[i_missing] = np.nan
    i_crossed = row(0.25, 85.0, "call")            # ITM call crossed: the put stays a node
    bid[i_crossed], ask[i_crossed] = ask[i_crossed] + 1.0, bid[i_crossed]
    i_zero = row(0.25, 120.0, "call")              # OTM call with zero bid -> 120 has no OTM quote
    bid[i_zero] = 0.0
    for right in ("call", "put"):                  # tau 1: everything missing
        for k in (95.0, 105.0):
            ask[row(1.0, k, right)] = np.nan
    mid = np.where(np.isnan(bid) | np.isnan(ask), np.nan, mid)
    snap = OptionChainSnapshot(base.asof, "SYN", S, cols["tau"], cols["K"], cols["right"], bid, ask,
                               r=R, q=Q, mid=mid)
    return snap, {"missing": i_missing, "crossed": i_crossed, "zero": i_zero}


def test_accounting_every_row_counted_once_and_statuses():
    """n_in = n_nodes + sum of exclusions (surface and per slice); a one-pair expiry is
    ``forward_unavailable`` with NaN F (no fallback forward); an all-missing expiry is ``no_quotes``; the
    no-OTM strike is skipped (never filled from the ITM leg)."""
    snap, _ = _bad_chain()
    surf = build_surface(snap)                     # the sweep never raises
    d = surf.diagnostics
    assert d["n_in"] == snap.n
    assert d["n_in"] == d["n_nodes"] + sum(d["exclusions"].values())
    assert d["n_excluded"] == sum(d["exclusions"].values())
    statuses = [s.status for s in surf.slices]
    assert statuses == ["ok", "forward_unavailable", "no_quotes"]
    assert set(statuses) <= set(SLICE_STATUS)
    s0, s1, s2 = surf.slices
    # tau .25: 9 strikes; 80 put missing -> 80 has no OTM quote (its call is ITM); 120 call zero bid ->
    # no OTM quote; nodes 85..115 (7)
    assert s0.diagnostics["n_no_otm_quote"] == 2
    assert s0.K.tolist() == [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0]
    ex = d["exclusions"]
    assert ex["filtered:missing_quote"] == 1 + 4
    assert ex["filtered:crossed"] == 1
    assert ex["filtered:zero_bid"] == 1
    assert ex["no_otm_quote"] == 2                  # the ITM call at 80 and the ITM put at 120
    assert ex["slice_forward_unavailable"] == 2
    assert d["n_nodes"] == 7
    for s in surf.slices:
        sd = s.diagnostics
        assert sd["n_in"] == sum(sd["exclusions"].values())
        assert sd["exclusions"].get("node", 0) == (sd["n_nodes"] if s.status == "ok" else 0)
    # one-pair expiry: parity insufficient_pairs, NaN, no fallback
    assert s1.parity["status"] == "insufficient_pairs"
    assert math.isnan(s1.F) and s1.K.shape == (0,)
    assert s2.diagnostics["n_in"] == 4 and s2.K.size == 0
    assert_close(surf.taus, [0.25], rtol=1e-15)


def test_one_node_expiry_is_too_few_nodes_and_keeps_shape_one():
    """A one-node expiry has status ``too_few_nodes`` and node arrays of shape (1,) (forward from the
    snapshot: under the parity forward every expiry with a fit has >= 2 nodes)."""
    snap = bs_chain(S, R, Q, 0.2, [0.25, 0.5], [np.array([90.0, 100.0, 110.0]), np.array([100.0])],
                    rel_spread=0.02)
    surf = build_surface(snap, forward="snapshot")
    s = surf.slice_at(0.5)
    assert s.status == "too_few_nodes"
    for name in ("K", "k", "iv", "w", "vega", "weight", "iv_half_spread", "right", "code", "row",
                 "use_in_fit"):
        assert getattr(s, name).shape == (1,), name
    assert_close(s.iv, 0.2, atol=1e-12)
    assert surf.slice_at(0.25).status == "ok"
    assert_close(surf.taus, [0.25], rtol=1e-15)
    d = surf.diagnostics
    assert d["n_in"] == d["n_nodes"] + sum(d["exclusions"].values())
    assert d["exclusions"]["slice_too_few_nodes"] == 1
    with pytest.raises(ValueError, match="tau"):
        surf.iv(100.0, 0.5)                          # a failed slice's tau names tau and the status


# ------------------------------------------------------------------------------- snapshot id (CH9)
def _snap(**over):
    base = dict(asof="2026-01-02T21:00:00Z", underlying="SYN", S=100.0, tau=[0.25, 0.25, 0.5, 0.5],
                K=[100.0, 100.0, 100.0, 100.0], right=["call", "put", "call", "put"],
                bid=[4.0, 3.0, np.nan, 5.0], ask=[4.2, 3.2, 6.2, 5.2], r=0.04, q=0.01)
    base.update(over)
    pos = [base.pop(k) for k in ("asof", "underlying", "S", "tau", "K", "right", "bid", "ask")]
    return OptionChainSnapshot(*pos, **base)


def test_snapshot_content_id_canonical_and_sensitive():
    """CH9: equal snapshots hash equal (NaN from np.nan and from 0.0/0.0, -0.0 vs 0.0, asof at second vs
    microsecond unit); r, q, F, mid, style or multiplier of one row changes the id."""
    a = _snap()
    with np.errstate(invalid="ignore"):
        neg_nan = np.float64(0.0) / np.float64(0.0)
    b = _snap(bid=[4.0, 3.0, neg_nan, 5.0])
    c = _snap(asof=np.datetime64("2026-01-02T21:00:00", "s"))
    d = _snap(asof=np.datetime64("2026-01-02T21:00:00.000000", "us"))
    zero_a = _snap(r=0.0)
    zero_b = _snap(r=-0.0)
    ida = snapshot_content_id(a)
    assert ida.startswith("sha256:") and len(ida) == len("sha256:") + 16
    int(ida.split(":")[1], 16)
    assert snapshot_content_id(b) == ida
    assert snapshot_content_id(c) == ida == snapshot_content_id(d)
    assert snapshot_content_id(zero_a) == snapshot_content_id(zero_b)
    changed = [
        _snap(r=[0.04, 0.04, 0.04, 0.041]),
        _snap(q=[0.01, 0.011, 0.01, 0.01]),
        _snap(F=[np.nan, np.nan, 101.0, 101.0]),
        _snap(mid=[4.1, 3.1, np.nan, 5.15]),
        _snap(style="american"),
        _snap(multiplier=10.0),
        _snap(underlying="OTHER"),
        _snap(asof="2026-01-02T21:00:01Z"),
        _snap(bid=[4.0, 3.0, np.nan, 5.01]),
    ]
    ids = [snapshot_content_id(x) for x in changed]
    assert ida not in ids and len(set(ids)) == len(ids)


def test_snapshot_content_id_is_order_sensitive_and_validates():
    a = _snap()
    rev = a.subset(np.array([1, 0, 3, 2]))
    assert snapshot_content_id(rev) != snapshot_content_id(a)
    assert snapshot_content_id(a.subset(np.arange(4))) == snapshot_content_id(a)
    with pytest.raises(ValueError, match="snapshot"):
        snapshot_content_id({"not": "a snapshot"})


# ------------------------------------------------------------------------------- SF5 weights
@pytest.mark.parametrize("kind", ["vega", "unit", "spread"])
def test_weights_three_kinds_equal_the_oracle_formulas(kind):
    """SF5: "vega" w_i = vega_i / sum vega (oracle Black-76 vega per 1.00 sigma at the node IV and the
    slice F, DF); "unit" 1/n; "spread" proportional to 1/h_i^2 with h the oracle IV half spread
    (ask - bid)/(2 vega); the kind is recorded on the surface."""
    snap, sigma = _sfg2_chain()
    surf = build_surface(snap, weights=kind)
    assert surf.weights == kind
    for s in surf.slices:
        vega = O.black76_vega(s.F, s.K, s.tau, sigma(s.K, s.tau), s.DF)
        assert_close(s.vega, vega, rtol=1e-10)
        if kind == "vega":
            expect = vega / vega.sum()
        elif kind == "unit":
            expect = np.full(s.K.size, 1.0 / s.K.size)
        else:
            h = O.iv_half_spread(snap.bid[s.row], snap.ask[s.row], vega)
            expect = (1.0 / h**2) / np.sum(1.0 / h**2)
        assert_close(s.weight, expect, rtol=1e-9, label=f"{kind} weights at tau={s.tau}")
        assert_close(np.sum(s.weight), 1.0, rtol=1e-13)
