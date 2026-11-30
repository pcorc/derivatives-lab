"""R3, R4 (ID-G6) and R5 of the identification report (contract §7.2; ID4; spec §3.7).

R3: the model-free regression y/V0 = c0 + c1 (dS/S0)^2 + c2 dsigma; coefficients and partial R^2 against an in-test
numpy least-squares reference (full vs reduced fits); c2 dropped when dsigma has zero variance (ID4 rule).
R4 (ID-G6): BS world dsigma = 0 -> "not_applicable" for both correlations (never a silent NaN) and the vega column
dropped by the ID4 sd rule; linear world Corr(dS, dsigma) = -1, Corr(1/2 Gamma dS^2, vega dsigma) against numpy
corrcoef on the same columns (rtol 1e-12); VIF against ``econometrics.vif`` (wiring) and an in-test numpy VIF
(1/(1 - R^2_j) with a constant), flags above 5; one bucket of the linear world makes delta dS and vega dsigma exactly
collinear: VIF -> inf, flagged; condition numbers against numpy SVDs.
R5: the trailing exposure ratio X_i = vega_i sd^(dsigma)/(1/2 gamma_i S0_i^2 var^(dS/S0)) recomputed here (the last
250 pairs with ts1 <= ts0_i), deciles and per-decile correlations; "not_applicable" in the BS world.

Sources: Phase 8 interface contract §0.3 ID4, §7.1, §7.2 (ID-G6); SPEC_GREEKS §3.7 R3-R5; ERRATA GV-12.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.identification import R5_WINDOW, identify
from dlab.attribution.panel import build_pairs
from dlab.attribution.synthetic import simulate_bs_world, simulate_heston_world, simulate_linear_spot_vol_world
from dlab.econometrics.regression import vif as econ_vif
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O

A = 252.0
M_EDGES = [0.85, 0.925, 0.975, 1.025, 1.075, 1.15]
T_EDGES = np.array([0.0, 20.0, 60.0, 120.0]) / A


def _r1_design(p, cols):
    full = {"delta": p["delta"] * p["dS"], "gamma": 0.5 * p["gamma"] * p["dS"] ** 2, "vega": p["vega"] * p["dsigma"],
            "theta": p["theta"] * p["dt"]}
    return np.column_stack([full[c] for c in cols])


def _np_vif(X):
    out = []
    for j in range(X.shape[1]):
        others = np.column_stack([np.ones(X.shape[0]), np.delete(X, j, axis=1)])
        beta = np.linalg.lstsq(others, X[:, j], rcond=None)[0]
        res = X[:, j] - others @ beta
        r2 = 1.0 - res @ res / np.sum((X[:, j] - X[:, j].mean()) ** 2)
        out.append(1.0 / (1.0 - r2))
    return np.array(out)


@pytest.fixture(scope="module")
def heston():
    from dlab.models.heston import HestonParams

    hp = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
    w = simulate_heston_world(params=hp, lam=0.0, mu=0.05, r=0.01, q=0.0, S0=100.0, strikes=[90, 95, 100, 105, 110],
                              taus=np.array([10, 30, 90]) / A, horizons=("1d",), n_paths=100, seed=21)
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    return ps, identify(ps, spot_vol_beta=-0.8)


@pytest.fixture(scope="module")
def linear():
    w = simulate_linear_spot_vol_world(s=-0.8, sigma0=0.18, eta_sd=0.0, r=0.0, q=0.0, S0=100.0, moves=O.LINEAR_MOVES,
                                       moneyness=O.LINEAR_MONEYNESS, taus_sessions=O.TAUS_SESSIONS, dt=1 / A)
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=[0.875, 0.925, 0.975, 1.025, 1.075, 1.125],
                     maturity_edges=T_EDGES)
    return ps, identify(ps, regressions=("R1", "R4"), cov="classical")


def test_r3_coefficients_and_partial_r2_against_numpy(heston):
    ps, rep = heston
    p = ps.pairs["1d"]
    y = p["y"] / p["V0"]
    X = np.column_stack([np.ones(y.size), (p["dS"] / p["S0"]) ** 2, p["dsigma"]])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    ssr_f = np.sum((y - X @ beta) ** 2)
    pr2 = []
    for j in range(3):
        Xr = np.delete(X, j, axis=1)
        br = np.linalg.lstsq(Xr, y, rcond=None)[0]
        ssr_r = np.sum((y - Xr @ br) ** 2)
        pr2.append((ssr_r - ssr_f) / ssr_r)
    r3 = rep.r3["1d"]
    assert r3["status"] == "ok" and r3["columns"] == ("const", "dS2", "dsigma") and r3["dropped_columns"] == ()
    assert_close(r3["coefficients"], beta, rtol=1e-8, atol=1e-12)
    assert_close(r3["partial_r2"], pr2, rtol=1e-7, atol=1e-12)
    assert "U4" in r3["label"]


def test_r4_bs_world_is_not_applicable_and_drops_vega():
    w = simulate_bs_world(n=600, sigma=0.2, mu=0.0, r=0.0, q=0.0, S0=100.0, moneyness=(0.9, 1.1),
                          taus_sessions=(10, 30, 90), horizons=("1h",), steps_per_session=78, seed=4)
    ps = build_pairs(w, horizons=("1h",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    rep = identify(ps, regressions=("R1", "R3", "R4", "R5"))
    r4 = rep.r4["1h"]
    assert r4["corr_dS_dsigma"] == "not_applicable" and r4["corr_gamma_vega"] == "not_applicable"
    assert r4["vif_columns"] == ("delta", "gamma", "theta")
    assert rep.r1["1h"]["dropped_columns"] == ("vega",)
    assert rep.r3["1h"]["dropped_columns"] == ("dsigma",)
    assert rep.r5["1h"]["status"] == "not_applicable"
    X = _r1_design(ps.pairs["1h"], ("delta", "gamma", "theta"))
    assert_close(r4["vif"], _np_vif(X), rtol=1e-9)


def test_r4_linear_world_correlations_vif_and_condition(linear):
    ps, rep = linear
    p = ps.pairs["1d"]
    r4 = rep.r4["1d"]
    assert_close(r4["corr_dS_dsigma"], -1.0, rtol=1e-12)
    want = np.corrcoef(0.5 * p["gamma"] * p["dS"] ** 2, p["vega"] * p["dsigma"])[0, 1]
    assert_close(r4["corr_gamma_vega"], want, rtol=1e-12, atol=1e-12)   # ~0 here: symmetric +- moves
    cols = ("delta", "gamma", "vega", "theta")
    X = _r1_design(p, cols)
    assert r4["vif_columns"] == cols
    assert_close(r4["vif"], econ_vif(X, names=cols), rtol=1e-12)                    # wiring
    assert_close(r4["vif"], _np_vif(X), rtol=1e-7)
    assert r4["vif_flags"] == tuple(c for c, v in zip(cols, r4["vif"]) if v > 5.0)
    sv = np.linalg.svd(X, compute_uv=False)
    sb = np.linalg.svd(X / np.linalg.norm(X, axis=0), compute_uv=False)
    assert_close(r4["cond"]["raw"], sv[0] / sv[-1], rtol=1e-10)
    assert_close(r4["cond"]["belsley"], sb[0] / sb[-1], rtol=1e-10)


def test_r4_perfect_collinearity_in_one_bucket_is_flagged_inf():
    w = simulate_linear_spot_vol_world(s=-0.8, sigma0=0.18, eta_sd=0.0, r=0.0, q=0.0, S0=100.0, moves=O.LINEAR_MOVES,
                                       moneyness=(1.0,), taus_sessions=(30.0,), dt=1 / A)
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=[0.9, 1.1], maturity_edges=[0.0, 1.0])
    rep = identify(ps, regressions=("R1", "R4"), cov="classical")
    r4 = rep.r4["1d"]
    assert r4["vif_status"] == "perfect_collinearity" and np.all(np.isinf(r4["vif"]))
    assert set(r4["vif_flags"]) == {"delta", "gamma", "vega", "theta"}
    assert rep.r1["1d"]["status"] == "rank_deficient" and np.all(np.isnan(rep.r1["1d"]["loadings"]))


def test_r5_exposure_ratio_is_trailing_and_deciles_are_reported(heston):
    ps, rep = heston
    p = ps.pairs["1d"]
    r5 = rep.r5["1d"]
    ts0, ts1 = p["ts0"].astype(np.int64), p["ts1"].astype(np.int64)
    o = np.argsort(ts1, kind="stable")
    want = np.full(ts0.size, np.nan)
    for i in range(ts0.size):
        k = int(np.searchsorted(ts1[o], ts0[i], side="right"))
        if k < R5_WINDOW:
            continue
        sel = o[k - R5_WINDOW:k]
        assert np.all(ts1[sel] <= ts0[i])                                              # completed before t0
        sd = np.std(p["dsigma"][sel], ddof=1)
        var = np.var((p["dS"] / p["S0"])[sel], ddof=1)
        want[i] = p["vega"][i] * sd / (0.5 * p["gamma"][i] * p["S0"][i] ** 2 * var)
    got = np.asarray(r5["exposure_ratio"])
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    fin = np.isfinite(want)
    assert fin.sum() >= 500
    assert_close(got[fin], want[fin], rtol=1e-12)
    assert r5["status"] == "ok" and int(np.sum(r5["decile_n"])) == int(fin.sum())
    assert np.asarray(r5["decile_corr"]).shape == (10,)
    assert "U4" in r5["label"]
