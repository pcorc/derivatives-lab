"""ID-G1: pair construction on a hand-built 3-contract x 4-timestamp panel (contract §7.2).

The panel: contracts C1 (call K 100), C2 (put K 95), C3 (call K 105) observed at T0 ... T3, one session apart on
the trading clock (trading_time 0..3, trading_tau 30 - t sessions; wall: one day apart). C2 is missing at T2 and C3
has V = NaN at T3. Expected (by hand): 6 pairs at "1d" (C1 x 3, C2 T0->T1, C3 T0->T1 and T1->T2); dropped: C2 T1
(the contract is missing at t1 = T2: "missing_t1", never forward-filled) and C3 T2 (NaN at t1: "missing_value");
the three T3 rows have no end timestamp ("no_t1_timestamp", not a drop). Every pair field is recomputed here from the
panel arrays with the oracle's own generalized BSM (``_p8_oracle.ident.bs_greeks``): dS, dV, dsigma, dt = 1/252,
tau = trading_tau0/252, the t0 Greeks and y = dV - delta dS - r (V0 - delta S0) dt with r = 3% (explicit financing),
b = 1%. Tolerance rtol 1e-12 (third-order Greeks 1e-10: two closed forms in different algebra).

Also: the calendar clock (ACT/365F from the timestamps), the trading clock refused without coordinates, overlap
for overlapping horizons, bucket assignment and the PairSet label map (ID8).

Sources: Phase 8 interface contract §0.3 ID2, ID3, ID8, §7.1, §7.2 (ID-G1, ID-G10); ERRATA GV-14 (financing).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.panel import GREEK_PAIR_FIELDS, AttributionPanel, build_pairs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O

A = 252.0
R, B = 0.03, 0.01
T0 = np.datetime64("2026-03-02T15:00", "ns")
DAY = np.timedelta64(1, "D")
EXPIRY = np.datetime64("2026-04-17T21:00", "ns")
M_EDGES = [0.8, 0.975, 1.025, 1.2]
T_EDGES = [0.0, 0.2, 1.0]


def _hand_panel(*, with_clock=True):
    rows = []   # (t index, contract, cp, K, S, V, iv)
    S = [100.0, 101.3, 99.6, 100.9]
    data = {
        "C1": (1, 100.0, [3.10, 3.75, 2.80, 3.30], [0.200, 0.205, 0.198, 0.201]),
        "C2": (-1, 95.0, [1.20, 0.95, None, 1.05], [0.230, 0.226, None, 0.229]),
        "C3": (1, 105.0, [1.05, 1.40, 0.90, np.nan], [0.190, 0.192, 0.188, 0.191]),
    }
    for t in range(4):
        for c, (cp, K, V, iv) in data.items():
            if V[t] is None:
                continue
            rows.append((t, c, cp, K, S[t], V[t], iv[t]))
    t_idx = np.array([r[0] for r in rows])
    kw = dict(ts=T0 + t_idx * DAY, underlying="XYZ", contract_id=[r[1] for r in rows], cp=[r[2] for r in rows],
              K=[r[3] for r in rows], expiry=np.full(len(rows), EXPIRY), S=[r[4] for r in rows],
              V=[r[5] for r in rows], price_type="mid", iv=[r[6] for r in rows], r=R, b=B)
    if with_clock:
        kw.update(trading_time=t_idx.astype(float), trading_tau=30.0 - t_idx)
    return AttributionPanel.from_arrays(**kw), rows


def _expected(rows, *, clock="trading"):
    """Hand pairs from the row list (no library code): only exact same-contract matches one step later."""
    by = {(r[0], r[1]): r for r in rows}
    out = []
    for c in ("C1", "C2", "C3"):
        for t in range(3):
            a, b_ = by.get((t, c)), by.get((t + 1, c))
            if a is None or b_ is None or np.isnan(a[5]) or np.isnan(b_[5]):
                continue
            out.append((a, b_))
    return out


def test_hand_panel_pairs_are_exact_with_explicit_financing():
    panel, rows = _hand_panel()
    ps = build_pairs(panel, horizons=("1d",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    p = ps.pairs["1d"]
    exp = _expected(rows)
    assert ps.n_pairs("1d") == len(exp) == 6
    assert list(p["contract_id"]) == [a[1] for a, _ in exp]              # ordered by (contract, ts0)
    for i, (a, b_) in enumerate(exp):
        S0, S1, V0, V1, iv0, iv1 = a[4], b_[4], a[5], b_[5], a[6], b_[6]
        tau = (30.0 - a[0]) / A
        dt = 1.0 / A
        g = O.bs_greeks_scalar(S0, a[3], tau, R, B, iv0, a[2])
        y = (V1 - V0) - g["delta"] * (S1 - S0) - R * (V0 - g["delta"] * S0) * dt
        assert_close(p["dS"][i], S1 - S0, rtol=1e-12, label="dS")
        assert_close(p["dV"][i], V1 - V0, rtol=1e-12, label="dV")
        assert_close(p["dsigma"][i], iv1 - iv0, rtol=1e-12, label="dsigma")
        assert_close(p["dt"][i], dt, rtol=1e-12, label="dt")
        assert_close(p["tau"][i], tau, rtol=1e-12, label="tau")
        assert_close(p["y"][i], y, rtol=1e-12, label="y")
        for f in ("delta", "gamma", "vega", "theta", "vanna", "volga"):
            assert_close(p[f][i], g[f], rtol=1e-12, label=f)
        for f in ("charm", "speed", "color"):
            assert_close(p[f][i], g[f], rtol=1e-10, label=f)
        assert p["ts0"][i] == T0 + a[0] * DAY and p["ts1"][i] == T0 + b_[0] * DAY


def test_dropped_rows_are_counted_and_never_forward_filled():
    panel, _ = _hand_panel()
    ps = build_pairs(panel, horizons=("1d",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    d = ps.diagnostics["dropped"]["1d"]
    assert d["missing_t1"] == 1 and d["missing_value"] == 1
    assert d["no_t1_timestamp"] == 3 and d["degenerate_t0"] == 0 and d["past_expiry"] == 0
    assert ps.n_dropped["1d"] == 2
    p = ps.pairs["1d"]
    c2 = p["contract_id"] == "C2"
    assert int(c2.sum()) == 1 and p["ts0"][c2][0] == T0                 # no C2 pair from T1 (missing at T2)
    assert ps.diagnostics["no_forward_fill"] is True


def test_calendar_clock_uses_act365f_and_trading_clock_needs_coordinates():
    panel, rows = _hand_panel(with_clock=False)
    with pytest.raises(ValueError, match="clock"):
        build_pairs(panel, horizons=("1d",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    ps = build_pairs(panel, horizons=("1d",), clock="calendar", moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    p = ps.pairs["1d"]
    assert_close(p["dt"], np.full(6, 1.0 / 365.0), rtol=1e-12)
    for i, (a, _) in enumerate(_expected(rows)):
        days = (EXPIRY - (T0 + a[0] * DAY)) / np.timedelta64(1, "D")
        assert_close(p["tau"][i], days / 365.0, rtol=1e-12)
    assert ps.clock == "calendar"


def test_buckets_overlap_and_labels():
    panel, _ = _hand_panel()
    ps = build_pairs(panel, horizons=("1d", np.timedelta64(2, "D")), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    assert ps.horizons == ("1d", "2880min")
    p = ps.pairs["1d"]
    m = p["K"] / p["S0"]
    assert_close(p["moneyness"], m, rtol=1e-15)
    want_m = np.searchsorted(M_EDGES, m, side="right") - 1
    np.testing.assert_array_equal(p["m_bin"], want_m)
    np.testing.assert_array_equal(p["t_bin"], np.zeros(6, dtype=int))     # tau <= 30/252 < 0.2
    np.testing.assert_array_equal(p["bucket"], want_m * 2)
    assert ps.bucket_keys == ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1))
    assert ps.overlap["1d"] == 1 and ps.overlap["2880min"] == 2           # 2-day pairs overlap their neighbour
    lab = ps.measures
    for f in GREEK_PAIR_FIELDS:
        assert lab[f] == ("Q",), f
    assert lab["dS"] == ("traded",) and lab["dV"] == ("traded",) and lab["dsigma"] == ("traded",)
    assert lab["y"] == ("traded",)
    for h in ps.horizons:
        for name, arr in ps.pairs[h].items():
            assert not arr.flags.writeable, (h, name)


def test_synthetic_labels_map_moves_to_their_source_fields():
    from dlab.attribution.synthetic import simulate_linear_spot_vol_world

    w = simulate_linear_spot_vol_world(s=-0.8, sigma0=0.18, eta_sd=0.0, r=0.0, q=0.0, S0=100.0,
                                       moves=(-0.01, 0.01), moneyness=(1.0,), taus_sessions=(30.0,), dt=1 / A)
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=[0.9, 1.1], maturity_edges=[0.0, 1.0])
    assert ps.measures["dS"] == ("P",) and ps.measures["dV"] == ("Q",) and ps.measures["dsigma"] == ("Q",)
    assert ps.measures["y"] == ("Q", "P") and ps.measures["gamma"] == ("Q",)
