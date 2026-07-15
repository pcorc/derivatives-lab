"""Cross-validation battery, part 2: American exercise & approximations,
Merton and Heston cross-checks, implied vol round-trips, hedge-ratio ladder,
rational bounds, dispatcher."""
import numpy as np
import pytest

import dlab
from dlab.diagnostics import rational_bounds_report
from dlab.models import approximations as apx
from dlab.models import binomial, black_scholes as bs, finite_difference as fdm
from dlab.models import heston, merton
from dlab.statarb import (
    KalmanHedgeRatio,
    half_life,
    hedge_ratio_report,
    ols_hedge_ratio,
    quantile_hedge_ratio,
    rolling_ols,
    tls_hedge_ratio,
)
from dlab.vol import implied_vol

S, R, Q, SIG = 100.0, 0.06, 0.02, 0.25


# ---------------------------------------------------------------------------
# American exercise
# ---------------------------------------------------------------------------

def test_american_orderings():
    K, T = 110.0, 1.0
    eu = float(np.asarray(bs.price(S, K, T, R, SIG, Q, right="put").price))
    am_tree = float(np.asarray(binomial.price(S, K, T, R, SIG, Q, "put",
                                              style="american", steps=801).price))
    am_fdm = float(np.asarray(fdm.price(S, K, T, R, SIG, Q, "put", style="american",
                                        n_space=401, n_time=400).price))
    assert am_tree >= eu - 1e-9
    assert am_tree >= K - S - 1e-9
    assert abs(am_tree - am_fdm) < 2e-2  # two independent American engines agree


def test_american_call_no_dividend_equals_european():
    # Merton 1973 Th. 2: with b >= r the exercise option is worthless.
    # Compare on the SAME lattice so discretization error cancels exactly.
    K, T = 100.0, 1.0
    eu = float(np.asarray(binomial.price(S, K, T, R, SIG, 0.0, "call",
                                         style="european", steps=501).price))
    am = float(np.asarray(binomial.price(S, K, T, R, SIG, 0.0, "call",
                                         style="american", steps=501).price))
    assert abs(am - eu) < 1e-12


@pytest.mark.parametrize("method", ["baw", "bjs"])
def test_approximations_vs_lattice_grid(method):
    """BAW/BjS vs 1000-step CRR across moneyness x maturity. Tolerances encode
    the DOCUMENTED accuracy envelope (master doc §6): calls near-exact; puts
    good short-dated, degrading long-dated (BAW's known weak cell is the
    long-dated deep-OTM put, ~4% relative there). BjS must additionally
    respect its lower-bound property on puts. This numeric gate stands in for
    a line-by-line source check (DESIGN sign-off note)."""
    for K in (80.0, 100.0, 120.0):
        for T in (0.25, 1.0, 3.0):
            for right in ("call", "put"):
                ap = float(np.asarray(apx.price(S, K, T, R, SIG, Q, right=right,
                                                method=method).price))
                tr = float(np.asarray(binomial.price(S, K, T, R, SIG, Q, right,
                                                     style="american", steps=1000).price))
                rel = abs(ap - tr) / max(tr, 0.5)
                if right == "call":
                    assert rel < 0.005, f"{method} call K={K} T={T}: {rel:.4f}"
                elif T <= 1.0:
                    assert rel < 0.03, f"{method} put K={K} T={T}: {rel:.4f}"
                else:
                    assert rel < 0.05, f"{method} put K={K} T={T}: {rel:.4f}"
                if method == "bjs" and right == "put":
                    assert ap <= tr + 5e-3  # closed-form lower bound


def test_baw_call_b_ge_r_is_european():
    # q = 0 -> b = r >= r -> American call == European call exactly
    K, T = 105.0, 1.0
    ap = float(np.asarray(apx.price(S, K, T, R, SIG, 0.0, right="call", method="baw").price))
    eu = float(np.asarray(bs.price(S, K, T, R, SIG, 0.0, right="call").price))
    assert abs(ap - eu) < 1e-12


# ---------------------------------------------------------------------------
# Merton jump-diffusion
# ---------------------------------------------------------------------------

def test_merton_reduces_to_bs_when_no_jumps():
    KS = np.array([85.0, 100.0, 115.0])
    m0 = np.asarray(merton.price(S, KS, 1.0, R, SIG, Q, "call", lam=0.0).price)
    b0 = np.asarray(bs.price(S, KS, 1.0, R, SIG, Q, right="call").price)
    assert np.max(np.abs(m0 - b0)) < 1e-10


def test_merton_series_vs_exact_mc():
    KS = np.array([85.0, 100.0, 115.0])
    kw = dict(lam=1.0, mu_j=-0.08, delta=0.20)
    ser = np.asarray(merton.price(S, KS, 0.75, R, SIG, Q, "call", **kw).price)
    sim = merton.price_mc(S, KS, 0.75, R, SIG, Q, "call", **kw,
                          n_paths=400_000, seed=42)
    assert np.all(np.abs(ser - np.asarray(sim.price)) < 3.5 * np.asarray(sim.stderr))


def test_merton_parity_and_smile():
    KS = np.array([70.0, 85.0, 100.0, 115.0, 130.0])
    kw = dict(lam=0.75, mu_j=-0.10, delta=0.25)
    c = np.asarray(merton.price(S, KS, 0.5, R, SIG, Q, "call", **kw).price)
    p = np.asarray(merton.price(S, KS, 0.5, R, SIG, Q, "put", **kw).price)
    gap = c - p - (S * np.exp(-Q * 0.5) - KS * np.exp(-R * 0.5))
    assert np.max(np.abs(gap)) < 1e-9
    iv = np.array([implied_vol(c[i], S, KS[i], 0.5, R, Q, "call") for i in range(KS.size)])
    # negative-mean jumps -> fat LEFT tail -> downward skew
    assert iv[0] > iv[2] and iv[0] > iv[-1]
    # symmetric jumps (mu_j = 0) -> smile: BOTH wings above ATM
    c0 = np.asarray(merton.price(S, KS, 0.5, R, SIG, Q, "call",
                                 lam=0.75, mu_j=0.0, delta=0.25).price)
    iv0 = np.array([implied_vol(c0[i], S, KS[i], 0.5, R, Q, "call") for i in range(KS.size)])
    assert iv0[0] > iv0[2] and iv0[-1] > iv0[2]


def test_merton_truncation_mass_reported():
    d = merton.price(S, 100.0, 1.0, R, SIG, Q, "call", lam=3.0, mu_j=0.0,
                     delta=0.3).diagnostics
    assert d["poisson_mass_captured"] > 1 - 1e-9
    assert d["n_terms"] < 400


# ---------------------------------------------------------------------------
# Heston
# ---------------------------------------------------------------------------

HKW = dict(kappa=2.0, theta=0.05, xi=0.6, rho=-0.7, v0=0.04)


def test_heston_parity():
    KS = np.array([80.0, 100.0, 120.0])
    c = np.asarray(heston.price(S, KS, 1.0, R, Q, "call", **HKW).price)
    p = np.asarray(heston.price(S, KS, 1.0, R, Q, "put", **HKW).price)
    gap = c - p - (S * np.exp(-Q) - KS * np.exp(-R))
    assert np.max(np.abs(gap)) < 1e-8


def test_heston_degenerates_to_bs_when_vol_deterministic():
    # xi -> 0, v0 = theta: variance pinned at v0 -> BS with sigma = sqrt(v0)
    KS = np.array([85.0, 100.0, 115.0])
    hv = np.asarray(heston.price(S, KS, 1.0, R, Q, "call",
                                 kappa=2.0, theta=0.04, xi=1e-4, rho=0.0, v0=0.04).price)
    bv = np.asarray(bs.price(S, KS, 1.0, R, 0.2, Q, right="call").price)
    assert np.max(np.abs(hv - bv)) < 5e-4


def test_heston_cf_vs_full_truncation_mc():
    KS = np.array([90.0, 100.0, 110.0])
    cf = np.asarray(heston.price(S, KS, 0.5, R, Q, "call", **HKW).price)
    sim = heston.price_mc(S, KS, 0.5, R, Q, "call", **HKW,
                          n_paths=60_000, n_steps=100, seed=9)
    # Euler carries O(dt) bias on top of MC noise; 4*SE + small absolute slack
    assert np.all(np.abs(cf - np.asarray(sim.price)) <
                  4.0 * np.asarray(sim.stderr) + 0.05)


def test_heston_skew_sign_follows_rho():
    KS = np.array([85.0, 100.0, 115.0])
    c = np.asarray(heston.price(S, KS, 0.5, R, Q, "call",
                                kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04).price)
    iv = np.array([implied_vol(c[i], S, KS[i], 0.5, R, Q, "call") for i in range(3)])
    assert iv[0] > iv[-1]  # rho < 0 -> downward-sloping equity skew


def test_heston_delta_analytic_matches_bump():
    g = heston.price(S, 100.0, 1.0, R, Q, "call", **HKW, greeks=True).greeks
    h = 1e-3 * S
    up = float(np.asarray(heston.price(S + h, 100.0, 1.0, R, Q, "call", **HKW).price))
    dn = float(np.asarray(heston.price(S - h, 100.0, 1.0, R, Q, "call", **HKW).price))
    assert abs(g.delta - (up - dn) / (2 * h)) < 1e-5
    assert set(g.extras) == {"dv0", "dtheta", "dxi", "drho", "dkappa"}
    assert g.extras["dv0"] > 0 and g.extras["dtheta"] > 0


# ---------------------------------------------------------------------------
# implied vol
# ---------------------------------------------------------------------------

def test_implied_vol_round_trip_and_guards():
    KS = np.array([70.0, 100.0, 130.0])
    for right in ("call", "put"):
        px = np.asarray(bs.price(S, KS, 0.75, R, SIG, Q, right=right).price)
        iv = implied_vol(px, S, KS, 0.75, R, Q, right)
        assert np.max(np.abs(np.asarray(iv) - SIG)) < 1e-8
    assert np.isnan(implied_vol(S * np.exp(-Q * 0.75) + 1.0, S, 100.0, 0.75, R, Q, "call"))


# ---------------------------------------------------------------------------
# hedge-ratio ladder
# ---------------------------------------------------------------------------

def _cointegrated_pair(n=1500, beta=1.7, alpha=5.0, seed=1, noise=1.0):
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.standard_normal(n)) + 100.0
    spread = np.zeros(n)
    for t in range(1, n):  # OU spread, phi = 0.92
        spread[t] = 0.92 * spread[t - 1] + rng.standard_normal() * noise
    y = alpha + beta * x + spread
    return y, x, spread


def test_ols_recovers_beta_and_flags_cointegration():
    y, x, _ = _cointegrated_pair()
    res = ols_hedge_ratio(y, x)
    assert abs(res.beta - 1.7) < 0.05
    assert res.engle_granger["cointegrated_5pct"] is True


def test_engle_granger_rejects_independent_walks():
    rng = np.random.default_rng(2)
    y = np.cumsum(rng.standard_normal(1500))
    x = np.cumsum(rng.standard_normal(1500))
    res = ols_hedge_ratio(y, x)
    assert res.engle_granger["adf_stat"] > res.engle_granger["critical_values"]["1%"]


def test_kalman_tracks_drifting_beta():
    rng = np.random.default_rng(3)
    n = 2000
    x = np.cumsum(rng.standard_normal(n)) + 200.0
    beta_path = np.linspace(1.0, 2.0, n)
    y = 3.0 + beta_path * x + rng.standard_normal(n) * 0.5
    # pin the (truly constant) intercept: level-dominated regressor makes
    # (alpha, beta) a ridge under Q = qI — see KalmanHedgeRatio docstring
    kf = KalmanHedgeRatio(q_scale=(1e-9, 1e-4)).fit(y, x)
    tail = kf["beta"][-200:]
    assert abs(tail.mean() - beta_path[-200:].mean()) < 0.15
    static = ols_hedge_ratio(y, x, cointegration_test=False).beta
    assert abs(tail.mean() - 2.0) < abs(static - 2.0)  # KF beats frozen OLS at the end


def test_quantile_median_close_to_ols_symmetric_noise():
    rng = np.random.default_rng(4)
    x = rng.standard_normal(800) * 10 + 50
    y = 2.0 + 0.8 * x + rng.standard_normal(800)
    q50 = quantile_hedge_ratio(y, x, tau=0.5)
    ols = ols_hedge_ratio(y, x, cointegration_test=False)
    assert abs(q50["beta"] - ols.beta) < 0.05
    q10 = quantile_hedge_ratio(y, x, tau=0.1)
    assert 0.5 < q10["beta"] < 1.1


def test_tls_fixes_eiv_attenuation():
    rng = np.random.default_rng(5)
    x_true = rng.standard_normal(3000) * 5
    y = 1.5 * x_true + rng.standard_normal(3000) * 0.5
    x_obs = x_true + rng.standard_normal(3000) * 2.0  # heavy measurement noise
    b_ols = ols_hedge_ratio(y, x_obs, cointegration_test=False).beta
    b_tls = tls_hedge_ratio(y, x_obs)["beta"]
    # attenuation factor var(x)/(var(x)+var(u)) = 25/29 -> beta_OLS ~ 1.29
    assert b_ols < 1.35              # clearly attenuated below the true 1.5
    assert abs(b_tls - 1.5) < abs(b_ols - 1.5)  # TLS closer to truth


def test_half_life_and_report_shape():
    y, x, spread = _cointegrated_pair()
    hl = half_life(spread)          # phi=0.92 -> HL = ln2/-ln(0.92) ~ 8.3 bars
    assert 5.0 < hl < 13.0
    rep = hedge_ratio_report(y, x, window=100)
    for k in ("ols", "rolling_ols_last", "kalman_last", "quantile", "tls",
              "spread_half_life_bars"):
        assert k in rep
    assert abs(rep["tls"]["beta"] - rep["ols"]["beta"]) < 0.2


# ---------------------------------------------------------------------------
# rational bounds + dispatcher + rho-vectorization guards
# ---------------------------------------------------------------------------

def test_rational_bounds_pass_for_bs_and_catch_violation():
    KS = np.linspace(60, 140, 17)
    c = np.asarray(bs.price(S, KS, 1.0, R, SIG, Q, right="call").price)
    p = np.asarray(bs.price(S, KS, 1.0, R, SIG, Q, right="put").price)
    rep = rational_bounds_report(KS, c, p, S=S, T=1.0, r=R, q=Q)
    assert rep["passed"], rep["violations"]
    bad = c.copy()
    bad[8] += 2.5  # inject a butterfly arbitrage
    rep2 = rational_bounds_report(KS, bad, S=S, T=1.0, r=R, q=Q)
    assert not rep2["passed"]
    assert any("convex" in v for v in rep2["violations"])


def test_dispatcher_and_style_routing():
    opt = dlab.Option(right="put", strike=110.0, expiry=1.0, style="american")
    mkt = dlab.Market(spot=S, rate=R, div_yield=Q, sigma=SIG)
    res = dlab.price(opt, mkt, model="binomial", steps=401)
    assert res.price > 110.0 - S - 1e-9
    with pytest.raises(ValueError):
        dlab.price(opt, mkt, model="black_scholes")
    eu = dlab.Option(right="call", strike=100.0, expiry=1.0)
    hres = dlab.price(eu, mkt, model="heston", **HKW)
    assert hres.price > 0
    assert dlab.price(eu, mkt, model="black_scholes").greeks is None
    assert dlab.price(eu, mkt, model="black_scholes", greeks=True).greeks is not None
