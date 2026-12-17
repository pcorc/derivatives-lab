"""ID-G3: R1 in the constant-sigma Black-Scholes world (contract §7.2; ERRATA GV-12; ID3, ID4).

World: sigma .2, r = q = 0, mu 0, S0 100, K/S0 ~ U(.9, 1.1), tau in {10, 30, 90} sessions, n 20000, trading clock,
78 steps per session, seed 12345. iv = sigma exactly, so dsigma = 0 and the vega column is dropped (ID4 rule;
GV-12). R1 is fitted per horizon by ``identify``; the oracle's own one-step world gives the documented values
(``_p8_oracle.ident`` ID-G3: 7.711e-05 / 2.658e-04 / 1.059e-03). The library world runs on its own R3 streams, so
there is no same-seed comparison with the oracle.

Bands (deviation from the contract's 2e-4 / 1e-3 / 1.5e-2, reported to the lead with evidence): max|beta - 1| is
a sample quantity of the omitted Taylor remainder, not noise that vanishes; over 200 oracle seeds (n 20000) its
median / 99th percentile / maximum are 3.60e-4 / 1.39e-3 / 1.86e-3 (5 min), 1.18e-3 / 4.90e-3 / 6.36e-3 (1 h) and
3.24e-3 / 1.24e-2 / 1.54e-2 (1 d); the oracle's seed 12345 is a low draw (the contract's 5-min and 1-h bands sit
below the seed median). The bands here are 2.5e-3 / 8e-3 / 2e-2 (above every one of the 200 oracle seeds) and
are re-checked below on the oracle itself. The sharper identification statement is asserted with the higher-order
columns (speed, charm, color) in the design: max|beta_{delta, gamma, theta} - 1| <= 1e-4 / 1e-3 / 5e-3 (oracle
maximum over 50 seeds 3.8e-5 / 4.5e-4 / 2.8e-3); the higher-order coefficients themselves are not asserted.

Also: seed replay bitwise and ``seed=None`` replay, a second independent seed within the bands, the "overnight"
horizon (overnight_fraction .25) and half_spread .01 (finiteness and labels; the noise stream never moves the
paths), the trading-clock dt / tau of every horizon and the calendar-clock variant.

Sources: Phase 8 interface contract §0.3 ID3, ID4, §7.1, §7.2 (ID-G3); SPEC_GREEKS §3.7 R1, §6 A6, §9.1;
ERRATA GV-12.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.identification import identify
from dlab.attribution.panel import build_pairs
from dlab.attribution.synthetic import simulate_bs_world
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O

HORIZONS = ("5min", "1h", "1d")
BANDS = {"5min": 2.5e-3, "1h": 8e-3, "1d": 2e-2}
BANDS_HIGHER = {"5min": 1e-4, "1h": 1e-3, "1d": 5e-3}
WORLD = dict(n=20000, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.9, 1.1), taus_sessions=(10, 30, 90),
             horizons=HORIZONS, steps_per_session=78)
M_EDGES = [0.9, 0.95, 1.0, 1.05, 1.1 + 1e-9]
T_EDGES = [0.0, 20 / 252, 60 / 252, 1.0]


def _r1(seed, *, higher=False, **over):
    w = simulate_bs_world(**{**WORLD, **over}, seed=seed)
    ps = build_pairs(w, horizons=over.get("horizons", HORIZONS), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    rep = identify(ps, regressions=("R1",), include_higher_order=higher)
    return w, ps, rep


@pytest.fixture(scope="module")
def main():
    return _r1(12345)


def test_oracle_documents_the_contract_values_and_the_bands_hold_on_the_oracle():
    g = O.GOLDENS["ID-G3"].values
    for h, printed in zip(HORIZONS, (7.711e-05, 2.658e-04, 1.059e-03)):
        res = O.r1_bs_world(horizon=h, seed=12345)
        # round-off of beta = O(1) is absolute: eps S |row of pinv(X)| = 4e-13 at 5 min (measured 2.2e-13)
        assert_close(res["max_abs_dev"], g[h]["max_abs_dev"], atol=1e-12, label=h)
        assert abs(res["max_abs_dev"] - printed) <= 5e-7 * max(1.0, printed / 1e-4)
        assert res["max_abs_dev"] <= BANDS[h]
    for h in HORIZONS:                                   # a few other oracle seeds sit inside the widened bands
        for s in (1, 4, 5):
            assert O.r1_bs_world(horizon=h, seed=s)["max_abs_dev"] <= BANDS[h], (h, s)


def test_r1_recovers_unit_loadings_within_the_per_horizon_bands(main):
    _, ps, rep = main
    for h in HORIZONS:
        r1 = rep.r1[h]
        assert r1["status"] == "ok"
        assert r1["columns"] == ("delta", "gamma", "theta") and r1["dropped_columns"] == ("vega",)
        dev = float(np.max(np.abs(np.asarray(r1["loadings"]) - 1.0)))
        assert dev <= BANDS[h], (h, dev)
        assert r1["nobs"] == 20000 == ps.n_pairs(h)


def test_higher_order_design_identifies_delta_gamma_theta_tightly():
    _, _, rep = _r1(12345, higher=True)
    for h in HORIZONS:
        r1 = rep.r1[h]
        assert r1["columns"] == ("delta", "gamma", "theta", "speed", "charm", "color")
        dev = float(np.max(np.abs(np.asarray(r1["loadings"])[:3] - 1.0)))
        assert dev <= BANDS_HIGHER[h], (h, dev)


def test_seed_replays_bitwise_and_a_second_seed_stays_in_the_bands(main):
    w, _, rep = main
    w2, _, rep2 = _r1(12345)
    for f in ("ts", "S", "V", "K", "trading_time", "trading_tau"):
        np.testing.assert_array_equal(getattr(w, f), getattr(w2, f))
    for h in HORIZONS:
        np.testing.assert_array_equal(rep.r1[h]["loadings"], rep2.r1[h]["loadings"])
    assert w.diagnostics["seed"] == 12345 and w.diagnostics["seed_drawn"] is False
    w3, _, rep3 = _r1(20261130)
    assert not np.array_equal(w3.S, w.S)
    for h in HORIZONS:
        assert float(np.max(np.abs(np.asarray(rep3.r1[h]["loadings"]) - 1.0))) <= BANDS[h], h


def test_seed_none_records_entropy_and_replays():
    small = dict(n=200, horizons=("5min",))
    a = simulate_bs_world(**{**WORLD, **small}, seed=None)
    assert a.diagnostics["seed_drawn"] is True
    b = simulate_bs_world(**{**WORLD, **small}, seed=a.diagnostics["seed"])
    np.testing.assert_array_equal(a.S, b.S)


def test_trading_clock_dt_and_tau_per_horizon(main):
    _, ps, _ = main
    for h, sessions in (("5min", 1 / 78), ("1h", 12 / 78), ("1d", 1.0)):
        assert_close(ps.pairs[h]["dt"], np.full(20000, sessions / 252.0), rtol=1e-12, label=h)
        assert set(np.round(ps.pairs[h]["tau"] * 252.0, 9)) <= {10.0, 30.0, 90.0}
        assert np.all(ps.pairs[h]["dsigma"] == 0.0)
    assert ps.diagnostics["panel_world"] == "bs"


def test_overnight_horizon_and_half_spread_run_and_are_recorded():
    kw = dict(n=400, horizons=("5min", "1d", "overnight"), overnight_fraction=0.25, half_spread=0.01)
    w = simulate_bs_world(**{**WORLD, **kw}, seed=11)
    assert w.diagnostics["overnight_fraction"] == 0.25 and w.diagnostics["half_spread"] == 0.01
    assert w.bid is not None and w.ask is not None
    assert dict(w.measures) == {"S": ("P",), "V": ("Q",), "iv": ("Q",), "bid": ("Q",), "ask": ("Q",)}
    np.testing.assert_array_equal(w.iv, np.full(w.n_rows, 0.2))                      # iv = sigma exactly (ID4)
    ps = build_pairs(w, horizons=("5min", "1d", "overnight"), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    assert_close(ps.pairs["overnight"]["dt"], np.full(400, 0.25 / 252), rtol=1e-12)
    assert_close(ps.pairs["1d"]["dt"], np.full(400, 1.25 / 252), rtol=1e-12)
    rep = identify(ps, regressions=("R1", "R4"))
    for h in ps.horizons:
        assert ps.n_pairs(h) == 400
        assert np.all(np.isfinite(rep.r1[h]["loadings"])), h
        assert rep.r4[h]["corr_dS_dsigma"] == "not_applicable"
    # the noise child never moves the paths (fourth stream)
    w0 = simulate_bs_world(**{**WORLD, **kw, "half_spread": 0.0}, seed=11)
    np.testing.assert_array_equal(w0.S, w.S)
    assert np.all(np.abs(w.V - w0.V) <= 0.01 + 1e-15)
    assert w0.bid is None


def test_overnight_needs_its_declared_fraction_and_calendar_clock_runs():
    with pytest.raises(ValueError, match="overnight_fraction"):
        simulate_bs_world(**{**WORLD, "n": 10, "horizons": ("overnight",)}, seed=1)
    w = simulate_bs_world(**{**WORLD, "n": 300, "horizons": ("5min", "1d"), "clock": "calendar"}, seed=2)
    assert w.trading_time is None and w.diagnostics["clock"] == "calendar"
    ps = build_pairs(w, horizons=("5min", "1d"), clock="calendar", moneyness_edges=M_EDGES, maturity_edges=[0.0, 1.0])
    assert_close(ps.pairs["5min"]["dt"], np.full(300, 5.0 / (1440.0 * 365.0)), rtol=1e-12)
    assert_close(ps.pairs["1d"]["dt"], np.full(300, 1.0 / 365.0), rtol=1e-12)
