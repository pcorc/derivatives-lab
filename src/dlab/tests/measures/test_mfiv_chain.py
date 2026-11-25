"""MFIV chain path and term structure (contract §3.3, §3.4; V7; ERRATA VS-18, VS-23, ME-15).

Order under test (normative, V7): filter_quotes with the spread rule OFF -> parity gate
(``exposure.quality.parity_quality``) -> forward -> K0 / OTM selection -> CBOE zero-bid walk ->
optional spread rule on bid > 0 rows -> strip. Chains come from ``data.synthetic.bs_chain`` or are
hand-built; strip values are checked against ``mfiv_from_prices`` on the same mids (wiring) and
against the ``_p5_oracle`` strip on its own BS prices.
"""
import dataclasses
import math

import numpy as np
import pytest

from dlab import measures
from dlab.data import synthetic
from dlab.data.schemas import OptionChainSnapshot
from dlab.exposure.quality import parity_quality
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)
ASOF = "2026-01-02T21:00:00Z"


def _legs(chain, tau, K):
    """(call mids, put mids) of ``chain`` at expiry ``tau`` for the strikes K (in K's order)."""
    out = []
    for right in ("call", "put"):
        m = (chain.tau == tau) & (chain.right == right)
        lookup = dict(zip(chain.K[m].tolist(), chain.mid[m].tolist()))
        out.append(np.array([lookup[k] for k in np.asarray(K, float).tolist()]))
    return out


def _rebuild(chain, **arrays):
    """A copy of ``chain`` with some per-row arrays replaced (snapshot validation re-runs)."""
    fields = dict(tau=chain.tau, K=chain.K, right=chain.right, bid=chain.bid, ask=chain.ask,
                  mid=chain.mid)
    fields.update(arrays)
    return OptionChainSnapshot(chain.asof, chain.underlying, chain.S, fields["tau"], fields["K"],
                               fields["right"], fields["bid"], fields["ask"], r=chain.r, q=chain.q,
                               mid=fields["mid"], F=chain.F, style=chain.style)


def _same(res, ref, rtol=1e-14):
    for name in ("implied_variance", "strip_variance", "atm_correction", "truncation_estimate",
                 "discretization_estimate", "K0", "F", "DF"):
        assert_close(getattr(res, name), getattr(ref, name), rtol=rtol, label=name)
    assert_close(res.strikes, ref.strikes, rtol=1e-15)
    assert_close(res.contributions, ref.contributions, rtol=rtol)


# --------------------------------------------------------------------------- identity
def test_chain_identity_matches_mfiv_from_prices():
    """bs_chain (no noise) on [50, 200) dK 2.5, one expiry: the chain path equals
    ``mfiv_from_prices`` on the same mids (rtol 1e-14, wiring) and the oracle strip on its own BS
    prices (rtol 1e-10)."""
    K = np.arange(50.0, 200.0, 2.5)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    ts = measures.mfiv_term_structure(chain)
    assert list(ts.status) == ["ok"]
    res = ts.results[0]
    C, P = _legs(chain, T, K)
    F = float(chain.forward()[0])
    ref = measures.mfiv_from_prices(K, C, P, T=T, F=F, DF=float(chain.discount_factor()[0]))
    _same(res, ref)
    assert res.forward_source == "snapshot"
    assert_close(res.F, F_G11, rtol=1e-14)
    assert_close(res.strip_variance, O.bs_strip(K, S, T, R, Q, SIG)[0], rtol=1e-10)
    assert_close(ts.implied_variance[0], res.implied_variance, rtol=1e-15)
    assert_close(ts.total_variance[0], res.implied_variance * T, rtol=1e-15)
    d = ts.diagnostics["expiries"][0]
    assert d["n_zero_bid_excluded"] == {"put": 0, "call": 0}
    assert d["parity_n_breach"] == 0 and d["parity_n_pairs"] == K.size


# --------------------------------------------------------------------------- CBOE zero-bid walk
def _cboe_chain():
    """Hand-built chain (one expiry, G11 BS mids, 1% spreads) with zero OTM bids at put 85 (single),
    puts 75 and 70 (two consecutive: stop), call 120 (single); every zero-bid row has ask > 0 (so
    filter_quotes' default wide_spread rule would delete it). Call 130 is a far-wing 0.05 / 0.10
    quote inside the walk (a 67% relative spread)."""
    K = np.arange(60.0, 141.0, 5.0)
    rows_K = np.repeat(K, 2)
    rows_right = np.array(["call", "put"] * K.size)
    mid = np.where(rows_right == "call", O.bs(S, rows_K, T, R, SIG, Q, "call"),
                   O.bs(S, rows_K, T, R, SIG, Q, "put"))
    bid, ask = 0.99 * mid, 1.01 * mid
    for k, right in ((85.0, "put"), (75.0, "put"), (70.0, "put"), (120.0, "call")):
        i = int(np.flatnonzero((rows_K == k) & (rows_right == right))[0])
        bid[i], ask[i] = 0.0, 2.0 * mid[i]
    i = int(np.flatnonzero((rows_K == 130.0) & (rows_right == "call"))[0])
    bid[i], ask[i] = 0.05, 0.10
    snap = OptionChainSnapshot(ASOF, "SYN", S, np.full(rows_K.size, T), rows_K, rows_right, bid, ask,
                               r=R, q=Q)
    return snap


def test_cboe_zero_bid_walk_drops_exactly_the_rule_strikes():
    """CBOE rule (V7 step 6): moving out from K0 = 100, zero-bid OTM strikes are excluded and after
    two consecutive zero bids everything further out is excluded; the 0.05/0.10 quote survives the
    default ``max_rel_spread=None`` and is dropped only with ``max_rel_spread=0.5`` (step 7, bid > 0
    rows only). Counts per wing in diagnostics; the strip equals ``mfiv_from_prices`` on the
    surviving strikes (wiring)."""
    snap = _cboe_chain()
    # the blocker V7 avoids: filter_quotes' default spread rule flags every zero-bid row
    default = snap.filter_quotes()
    zero = snap.bid == 0.0
    assert np.all(default.flags["wide_spread"][zero])
    ts = measures.mfiv_term_structure(snap)
    res = ts.results[0]
    expected = np.array([80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 125.0, 130.0, 135.0, 140.0])
    assert_close(res.strikes, expected, rtol=1e-15)
    d = res.diagnostics
    assert d["n_zero_bid_excluded"] == {"put": 3, "call": 1}
    assert d["n_truncated_beyond_stop"] == {"put": 2, "call": 0}
    assert d["n_wide_spread_excluded"] == 0
    F, DF = float(snap.forward()[0]), float(snap.discount_factor()[0])
    C, P = _legs(snap, T, expected)
    ref = measures.mfiv_from_prices(expected, C, P, T=T, F=F, DF=DF)
    _same(res, ref)
    # optional spread rule after the walk
    res2 = measures.mfiv_term_structure(snap, max_rel_spread=0.5).results[0]
    expected2 = expected[expected != 130.0]
    assert_close(res2.strikes, expected2, rtol=1e-15)
    assert res2.diagnostics["n_wide_spread_excluded"] == 1
    C2, P2 = _legs(snap, T, expected2)
    _same(res2, measures.mfiv_from_prices(expected2, C2, P2, T=T, F=F, DF=DF))
    # a larger stop lets the walk continue past the pair of zeros
    res3 = measures.mfiv_term_structure(snap, zero_bid_stop=3).results[0]
    assert 65.0 in res3.strikes and 60.0 in res3.strikes
    assert res3.diagnostics["n_truncated_beyond_stop"] == {"put": 0, "call": 0}


@pytest.mark.parametrize("key", ["drop_zero_bid", "max_rel_spread"])
def test_filters_refuse_the_forced_rules(key):
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], np.arange(80.0, 125.0, 5.0))
    with pytest.raises(ValueError, match=key):
        measures.mfiv_term_structure(chain, filters={key: True if key == "drop_zero_bid" else 0.5})


def test_filters_other_keys():
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], np.arange(80.0, 125.0, 5.0))
    with pytest.raises(ValueError, match="filters"):
        measures.mfiv_term_structure(chain, filters={"bogus": 1})
    with pytest.raises(ValueError, match="filters"):
        measures.mfiv_term_structure(chain, filters=[("min_price", 0.1)])
    ts = measures.mfiv_term_structure(chain, filters={"min_price": 0.5})
    d = ts.diagnostics["expiries"][0]
    assert d["filter_counts"]["below_min_price"] > 0
    assert d["filter_n_out"] < d["filter_n_in"]


# --------------------------------------------------------------------------- parity gate
def _corrupted_chain(taus=(T,), K=np.arange(50.0, 200.0, 2.5), bad=(T, 110.0)):
    chain = synthetic.bs_chain(S, R, Q, SIG, list(taus), K)
    i = (chain.tau == bad[0]) & (chain.K == bad[1]) & (chain.right == "call")
    shift = np.where(i, 0.5, 0.0)
    return chain, _rebuild(chain, bid=chain.bid + shift, ask=chain.ask + shift, mid=chain.mid + shift)


def test_parity_gate_flag_drop_raise():
    """One corrupted call mid (+0.50 at K = 110): "flag" reports n_breach 1 and the strip uses the
    corrupted quote; "drop" removes both legs at 110 (n_dropped 1) and equals mfiv_from_prices
    without it; "raise" gives status parity_breach (NaN in the term structure)."""
    K = np.arange(50.0, 200.0, 2.5)
    _, bad = _corrupted_chain()
    F, DF = float(bad.forward()[0]), float(bad.discount_factor()[0])
    C, P = _legs(bad, T, K)
    flag = measures.mfiv_term_structure(bad)
    d = flag.diagnostics["expiries"][0]
    assert d["parity_n_breach"] == 1 and d["parity_n_dropped"] == 0
    _same(flag.results[0], measures.mfiv_from_prices(K, C, P, T=T, F=F, DF=DF))
    drop = measures.mfiv_term_structure(bad, parity_gate="drop")
    res = drop.results[0]
    assert 110.0 not in res.strikes
    assert res.diagnostics["parity_n_dropped"] == 1
    keep = K != 110.0
    _same(res, measures.mfiv_from_prices(K[keep], C[keep], P[keep], T=T, F=F, DF=DF))
    rz = measures.mfiv_term_structure(bad, parity_gate="raise")
    assert list(rz.status) == ["parity_breach"]
    assert math.isnan(rz.implied_variance[0]) and math.isnan(rz.total_variance[0])
    assert rz.results[0] is None


def test_wiring_parity_gate_counts_match_parity_quality():
    """Wiring: the per-expiry parity counts equal ``exposure.quality.parity_quality`` on the same
    rows (the step-2 survivors of that expiry, forward="chain", k = parity_k, floor 1e-6 S)."""
    _, bad = _corrupted_chain(taus=(0.25, T))
    ts = measures.mfiv_term_structure(bad, parity_k=1.5)
    filt = bad.filter_quotes(drop_zero_bid=False, max_rel_spread=None).snapshot
    for e, tau in enumerate(ts.tau):
        pq = parity_quality(filt, k=1.5, floor_rel=1e-6, mask=filt.tau == tau, forward="chain")
        d = ts.diagnostics["expiries"][e]
        assert d["parity_n_pairs"] == pq.n_pairs
        assert d["parity_n_breach"] == pq.n_breach
        assert d["parity_status_counts"] == pq.diagnostics["status_counts"]
        assert_close(d["parity_max_abs"], pq.max_abs, rtol=1e-15)
    assert [d["parity_n_breach"] for d in ts.diagnostics["expiries"]] == [0, 1]
    assert any("VS-18" in w for w in ts.diagnostics["expiries"][0]["parity_warnings"])


# --------------------------------------------------------------------------- term structure
def test_term_structure_flat_bs_and_interpolation():
    """Flat BS, tau .25 / .5 / 1: each expiry matches the oracle strip (rtol 1e-10) and sits within
    its truncation + discretization error of sigma^2; interpolation at tau .75 is the linear
    total-variance interpolation of the two strip values (rtol 1e-14)."""
    K = np.arange(20.0, 400.0, 0.5)
    taus = (0.25, 0.5, 1.0)
    ts = measures.mfiv_term_structure(synthetic.bs_chain(S, R, Q, SIG, list(taus), K))
    assert list(ts.status) == ["ok"] * 3
    assert_close(ts.tau, taus, rtol=1e-15)
    for e, tau in enumerate(taus):
        res = ts.results[e]
        assert_close(res.implied_variance, O.bs_strip(K, S, tau, R, Q, SIG)[0], rtol=1e-10)
        split = O.mfiv_error_split(K, S, tau, R, Q, SIG)
        assert abs(res.implied_variance - SIG**2) <= abs(split["discretization"]) + abs(split["truncation"]) + 1e-12
        assert_close(ts.total_variance[e], ts.implied_variance[e] * tau, rtol=1e-15)
    v1, v2 = ts.implied_variance[1], ts.implied_variance[2]
    w1 = (1.0 - 0.75) / (1.0 - 0.5)
    expected = (w1 * v1 * 0.5 + (1.0 - w1) * v2 * 1.0) / 0.75
    got = measures.interpolate_total_variance(ts, 0.75)
    assert type(got) is float
    assert_close(got, expected, rtol=1e-14)
    assert_close(measures.interpolate_total_variance(ts, 0.5), v1, rtol=1e-15)
    for bad in (0.2, 1.1):
        with pytest.raises(ValueError, match="tau_target"):
            measures.interpolate_total_variance(ts, bad)
    with pytest.raises(ValueError, match="term"):
        measures.interpolate_total_variance(ts.results[0], 0.5)


def test_interpolation_refuses_a_failed_bracketing_expiry():
    chain = synthetic.bs_chain(S, R, Q, SIG, [0.25, 0.5, 1.0],
                               [np.arange(60.0, 150.0, 5.0), np.array([95.0, 100.0, 105.0]),
                                np.arange(60.0, 150.0, 5.0)])
    ts = measures.mfiv_term_structure(chain)
    assert list(ts.status) == ["ok", "too_few_strikes", "ok"]
    with pytest.raises(ValueError, match="too_few_strikes"):
        measures.interpolate_total_variance(ts, 0.75)


def test_failed_expiries_are_nan_with_status_and_never_raise():
    """Sweep rule: not bracketed, < 5 strikes and no quotes are NaN with their status."""
    taus = [0.25, 0.5, 1.0, 2.0]
    strikes = [np.arange(80.0, 125.0, 5.0), np.array([95.0, 100.0, 105.0]),
               np.arange(110.0, 150.0, 5.0), np.arange(80.0, 125.0, 5.0)]
    chain = synthetic.bs_chain(S, R, Q, SIG, taus, strikes)
    dead = chain.tau == 2.0
    nan = np.where(dead, np.nan, 1.0)
    chain = _rebuild(chain, bid=chain.bid * nan, ask=chain.ask * nan, mid=chain.mid * nan)
    ts = measures.mfiv_term_structure(chain)
    assert list(ts.status) == ["ok", "too_few_strikes", "forward_not_bracketed", "no_quotes"]
    assert math.isfinite(ts.implied_variance[0])
    assert np.all(np.isnan(ts.implied_variance[1:])) and np.all(np.isnan(ts.total_variance[1:]))
    assert ts.results[0] is not None and all(r is None for r in ts.results[1:])
    for code in ts.status:
        assert code in measures.MFIV_STATUS


def test_parity_forward_unavailable_is_a_status():
    """forward="parity" on an expiry whose OLS fit is not "ok" (one matched pair:
    insufficient_pairs) gives status forward_unavailable (NaN, no raise; the code is appended to
    the contract's six, reported deviation); the other expiry is unaffected."""
    K = np.arange(60.0, 150.0, 5.0)
    chain = synthetic.bs_chain(S, R, Q, SIG, [0.25, T], K)
    drop = (chain.tau == T) & (chain.right == "put") & (chain.K != 100.0)
    ts = measures.mfiv_term_structure(chain.subset(~drop), forward="parity")
    assert list(ts.status) == ["ok", "forward_unavailable"]
    assert "forward_unavailable" in measures.MFIV_STATUS
    assert math.isnan(ts.implied_variance[1]) and ts.results[1] is None
    d = ts.diagnostics["expiries"][1]
    assert d["parity_fit_status"] == "insufficient_pairs" and d["parity_fit_n_pairs"] == 1
    assert math.isfinite(ts.implied_variance[0])


def test_strikes_without_an_otm_quote_are_skipped_and_counted():
    """A wing strike whose OTM leg is missing after the filter is excluded and counted
    (n_no_otm_quote); it neither counts as a zero bid nor resets the consecutive count."""
    K = np.arange(60.0, 150.0, 5.0)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    gone = (chain.right == "put") & (chain.K == 90.0)
    res = measures.mfiv_term_structure(chain.subset(~gone)).results[0]
    assert 90.0 not in res.strikes
    assert res.diagnostics["n_no_otm_quote"] == {"put": 1, "call": 0}
    assert res.diagnostics["n_zero_bid_excluded"] == {"put": 0, "call": 0}
    keep = K != 90.0
    C, P = _legs(chain, T, K[keep])
    _same(res, measures.mfiv_from_prices(K[keep], C, P, T=T, F=float(chain.forward()[0]),
                                         DF=float(chain.discount_factor()[0])))


def test_k0_one_sided_uses_the_available_mid():
    K = np.arange(80.0, 125.0, 5.0)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    keep = ~((chain.K == 100.0) & (chain.right == "put"))
    res = measures.mfiv_term_structure(chain.subset(keep)).results[0]
    assert "k0_one_sided" in res.diagnostics["flags"]
    i0 = int(np.flatnonzero(res.strikes == 100.0)[0])
    call_mid = float(chain.mid[(chain.K == 100.0) & (chain.right == "call")][0])
    assert_close(res.otm_price[i0], call_mid, rtol=1e-15)


def test_taus_selection():
    chain = synthetic.bs_chain(S, R, Q, SIG, [0.25, 0.5], np.arange(60.0, 150.0, 5.0))
    ts = measures.mfiv_term_structure(chain, taus=[0.5])
    assert_close(ts.tau, [0.5], rtol=1e-15)
    assert len(ts.results) == 1
    with pytest.raises(ValueError, match="taus"):
        measures.mfiv_term_structure(chain, taus=[0.3])
    with pytest.raises(ValueError, match="taus"):
        measures.mfiv_term_structure(chain, taus=[0.5, 0.5])


# --------------------------------------------------------------------------- forward, style, labels
def test_forward_sources():
    """"snapshot" (supplied F else S e^{(r-q)tau}), "parity" (OLS fit; DF reported only) and a
    float (single-expiry calls only)."""
    K = np.arange(60.0, 150.0, 2.5)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    par = measures.mfiv_term_structure(chain, forward="parity").results[0]
    assert par.forward_source == "parity"
    assert_close(par.F, F_G11, rtol=1e-10)
    assert_close(par.DF, DF_G11, rtol=1e-15)                    # the snapshot DF, not the fit's
    assert_close(par.diagnostics["parity_fit_DF"], DF_G11, rtol=1e-9)
    flt = measures.mfiv_term_structure(chain, forward=101.0).results[0]
    assert flt.forward_source == "float"
    assert_close(flt.F, 101.0, rtol=1e-15)
    supplied = dataclasses.replace(chain, F=np.full(chain.n, 101.0))
    sup = measures.mfiv_term_structure(supplied).results[0]
    assert sup.forward_source == "snapshot"
    assert_close(sup.strip_variance, flt.strip_variance, rtol=1e-15)
    two = synthetic.bs_chain(S, R, Q, SIG, [0.25, T], K)
    with pytest.raises(ValueError, match="forward"):
        measures.mfiv_term_structure(two, forward=101.0)
    for bad in ("cboe", -1.0, np.inf, True):
        with pytest.raises(ValueError, match="forward"):
            measures.mfiv_term_structure(chain, forward=bad)


def test_american_snapshot_guard():
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], np.arange(60.0, 150.0, 5.0))
    am = dataclasses.replace(chain, style="american")
    with pytest.raises(ValueError, match="american"):
        measures.mfiv_term_structure(am)
    ts = measures.mfiv_term_structure(am, allow_american=True)
    res = ts.results[0]
    assert "american_quotes_european_strip" in res.diagnostics["flags"]
    assert "parity_gate_not_applicable_american" in res.diagnostics["flags"]
    d = ts.diagnostics["expiries"][0]
    assert d["parity_n_breach"] == 0 and d["parity_status_counts"]["american"] == d["parity_n_pairs"]
    rz = measures.mfiv_term_structure(am, allow_american=True, parity_gate="raise")
    assert list(rz.status) == ["ok"]


def test_term_structure_labels_units_and_types():
    chain = synthetic.bs_chain(S, R, Q, SIG, [0.25, T], np.arange(60.0, 150.0, 5.0))
    ts = measures.mfiv_term_structure(chain)
    assert ts.measures == {"implied_variance": ("Q-model-free",), "total_variance": ("Q-model-free",)}
    ext = measures.mfiv_term_structure(chain, wing_extrapolation="flat_edge_vol")
    assert ext.measures["implied_variance"] == ("Q-model:bs_flat_edge",)
    assert ext.results[0].measures["implied_variance"] == ("Q-model:bs_flat_edge",)
    for name in ("tau", "implied_variance", "total_variance", "status", "results"):
        assert name in ts.units
    for name in ("tau", "implied_variance", "total_variance", "status"):
        assert not getattr(ts, name).flags.writeable
    assert isinstance(ts.results, tuple)


@pytest.mark.parametrize("kwargs, match", [
    (dict(parity_gate="block"), "parity_gate"), (dict(parity_k=-1.0), "parity_k"),
    (dict(zero_bid_stop=0), "zero_bid_stop"), (dict(zero_bid_stop=True), "zero_bid_stop"),
    (dict(zero_bid_stop=1.5), "zero_bid_stop"), (dict(max_rel_spread=-0.1), "max_rel_spread"),
    (dict(wing_extrapolation="flat"), "wing_extrapolation"), (dict(allow_american="yes"), "allow_american"),
])
def test_chain_input_policy(kwargs, match):
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], np.arange(60.0, 150.0, 5.0))
    with pytest.raises(ValueError, match=match):
        measures.mfiv_term_structure(chain, **kwargs)
    with pytest.raises(ValueError, match="snapshot"):
        measures.mfiv_term_structure({"K": [1.0]})
