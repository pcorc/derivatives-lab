"""ID-G2: point in time (contract §7.2; conventions §7; ID2).

* Greeks are evaluated at t0 only: a pair's Greeks do not move when the t1 row changes, and equal the oracle's BSM at
  (S0, iv0, tau0).
* A perturbation of the panel after time c leaves every pair that ends at or before c bitwise identical (per-pair
  computation; no full-sample quantity enters a pair).
* R5: the exposure ratio of a pair uses trailing estimates only, so perturbing pairs that end after its start leaves
  it bitwise identical (fixed-shape trailing slices, as SA6).

Sources: Phase 8 interface contract §0.3 ID2, §0.5 (point-in-time rule 1), §7.2 (ID-G2); conventions §7.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.identification import identify
from dlab.attribution.panel import AttributionPanel, build_pairs
from dlab.attribution.synthetic import simulate_heston_world
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O

A = 252.0
EDGES = dict(moneyness_edges=[0.8, 0.95, 1.05, 1.25], maturity_edges=[0.0, 20 / A, 1.0])
FIELDS = ("ts", "tz", "underlying", "contract_id", "cp", "K", "expiry", "S", "V", "price_type", "iv", "r", "b",
          "bid", "ask", "trading_time", "trading_tau", "measures", "diagnostics")


def _rebuild(panel, **arrays):
    kw = {f: getattr(panel, f) for f in FIELDS}
    kw.update(arrays)
    return AttributionPanel(**kw)


@pytest.fixture(scope="module")
def base():
    hp = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
    return simulate_heston_world(params=hp, lam=0.0, mu=0.03, r=0.0, q=0.0, S0=100.0, strikes=[90.0, 100.0, 110.0],
                                 taus=np.array([10.0, 30.0]) / A, horizons=("1h", "1d"), n_paths=120, seed=17)


def test_greeks_are_t0_quantities(base):
    ps = build_pairs(base, horizons=("1d",), **EDGES)
    p = ps.pairs["1d"]
    for i in range(0, ps.n_pairs("1d"), 97):
        g = O.bs_greeks_scalar(p["S0"][i], p["K"][i], p["tau"][i], p["r"][i], p["b"][i], p["iv0"][i])
        for f in ("delta", "gamma", "vega", "theta", "vanna", "volga"):
            assert_close(p[f][i], g[f], rtol=1e-11, label=f)
    codes = np.unique(base.contract_id, return_inverse=True)[1].reshape(-1)
    first = np.full(codes.max() + 1, np.inf)
    np.minimum.at(first, codes, base.trading_time)
    t1_rows = base.trading_time > first[codes]                                   # every row after the contract's t0
    changed = _rebuild(base, V=np.where(t1_rows, base.V * 1.1, base.V), iv=np.where(t1_rows, base.iv + 0.02, base.iv))
    q = build_pairs(changed, horizons=("1d",), **EDGES).pairs["1d"]
    for f in ("delta", "gamma", "vega", "theta", "charm", "speed", "color", "S0", "iv0", "tau"):
        np.testing.assert_array_equal(p[f], q[f])


def test_perturbation_after_c_leaves_earlier_pairs_bitwise_identical(base):
    ps = build_pairs(base, horizons=("1h", "1d"), **EDGES)
    cut = np.datetime64("2026-01-12T14:30", "ns")                              # open of session 7
    after = base.ts > cut
    pert = _rebuild(base, S=np.where(after, base.S * 1.07, base.S), V=np.where(after, base.V + 0.5, base.V),
                    iv=np.where(after, base.iv + 0.01, base.iv))
    qs = build_pairs(pert, horizons=("1h", "1d"), **EDGES)
    for h in ("1h", "1d"):
        p, q = ps.pairs[h], qs.pairs[h]
        np.testing.assert_array_equal(p["contract_id"], q["contract_id"])
        early = p["ts1"] <= cut
        assert early.sum() > 50 and (~early).sum() > 50
        for f, arr in p.items():
            np.testing.assert_array_equal(arr[early], q[f][early], err_msg=f"{h}:{f}")
        assert not np.array_equal(p["dV"][~early], q["dV"][~early])


def test_r5_exposure_ratio_uses_trailing_pairs_only(base):
    ps = build_pairs(base, horizons=("1d",), **EDGES)
    rep = identify(ps, regressions=("R5",))
    x = np.asarray(rep.r5["1d"]["exposure_ratio"])
    cut = np.datetime64("2026-01-14T14:30", "ns")
    after = base.ts > cut
    pert = _rebuild(base, iv=np.where(after, base.iv * 1.3, base.iv), S=np.where(after, base.S * 0.95, base.S))
    qs = build_pairs(pert, horizons=("1d",), **EDGES)
    y = np.asarray(identify(qs, regressions=("R5",)).r5["1d"]["exposure_ratio"])
    p = ps.pairs["1d"]
    early = p["ts0"] <= cut                                                       # their trailing pairs end <= ts0
    assert np.isfinite(x[early]).sum() > 30
    np.testing.assert_array_equal(x[early], y[early])
    assert not np.array_equal(x[~early & np.isfinite(x)], y[~early & np.isfinite(x)])
