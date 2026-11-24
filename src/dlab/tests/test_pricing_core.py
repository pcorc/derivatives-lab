"""Cross-validation battery, part 1: parity, convergence, MC discipline,
Greeks vs bumps, degenerate edges. (DESIGN principle 5: every closed form
tested against an independent implementation.)"""
import numpy as np
import pytest

from dlab.models import (
    binomial,
    black_scholes as bs,
    finite_difference as fdm,
    monte_carlo as mc,
)

S, R, Q, SIG = 100.0, 0.05, 0.02, 0.25
KS = np.array([70.0, 85.0, 100.0, 115.0, 130.0])
T = 0.75


def _parity_gap(call, put, K, T=T):
    return np.asarray(call) - np.asarray(put) - (S * np.exp(-Q * T) - K * np.exp(-R * T))


def test_bs_put_call_parity():
    c = bs.price(S, KS, T, R, SIG, Q, right="call").price
    p = bs.price(S, KS, T, R, SIG, Q, right="put").price
    assert np.max(np.abs(_parity_gap(c, p, KS))) < 1e-10


def test_bs_known_value_hull():
    # Hull-style benchmark: S=42, K=40, r=0.10, sigma=0.20, T=0.5, q=0
    v = float(np.asarray(bs.price(42.0, 40.0, 0.5, 0.10, 0.20, 0.0, right="call").price))
    assert abs(v - 4.759422) < 1e-4


def test_crr_converges_to_bs_and_lr_faster():
    bs_v = float(np.asarray(bs.price(S, 100.0, T, R, SIG, Q, right="call").price))
    crr = float(np.asarray(binomial.price(S, 100.0, T, R, SIG, Q, "call", steps=801).price))
    lr = float(np.asarray(binomial.price(S, 100.0, T, R, SIG, Q, "call", steps=101, method="lr").price))
    assert abs(crr - bs_v) < 5e-3  # CRR O(1/n) oscillatory convergence
    assert abs(lr - bs_v) < abs(crr - bs_v)  # LR at 101 beats CRR at 801
    assert abs(lr - bs_v) < 5e-5


def test_binomial_european_parity():
    c = binomial.price(S, KS, T, R, SIG, Q, "call", steps=501).price
    p = binomial.price(S, KS, T, R, SIG, Q, "put", steps=501).price
    assert np.max(np.abs(_parity_gap(c, p, KS))) < 5e-3


def test_fdm_converges_to_bs_all_schemes_cn_tightest():
    bs_v = np.asarray(bs.price(S, KS, T, R, SIG, Q, right="call").price)
    cn = np.asarray(fdm.price(S, KS, T, R, SIG, Q, "call", n_space=401, n_time=400).price)
    im = np.asarray(fdm.price(S, KS, T, R, SIG, Q, "call", scheme="implicit",
                              n_space=401, n_time=400).price)
    assert np.max(np.abs(cn - bs_v)) < 5e-3
    assert np.max(np.abs(im - bs_v)) < 2e-2


def test_fdm_parity_and_put():
    c = np.asarray(fdm.price(S, KS, T, R, SIG, Q, "call", n_space=401, n_time=300).price)
    p = np.asarray(fdm.price(S, KS, T, R, SIG, Q, "put", n_space=401, n_time=300).price)
    assert np.max(np.abs(_parity_gap(c, p, KS))) < 1e-2


def test_mc_within_3se_and_martingale():
    res = mc.price(S, KS, T, R, SIG, Q, right="call", n_paths=200_000, seed=7)
    bs_v = np.asarray(bs.price(S, KS, T, R, SIG, Q, right="call").price)
    assert np.all(np.abs(np.asarray(res.price) - bs_v) < 3.0 * np.asarray(res.stderr))
    assert res.stderr is not None  # a MC price without an error bar is a rumor


def test_mc_put_branch_too():  # the reference NameError lived here
    res = mc.price(S, 100.0, T, R, SIG, Q, right="put", n_paths=100_000, seed=11)
    bs_v = float(np.asarray(bs.price(S, 100.0, T, R, SIG, Q, right="put").price))
    assert abs(res.price - bs_v) < 3.0 * res.stderr


def test_variance_reduction_actually_reduces():
    plain = mc.price(S, 100.0, T, R, SIG, Q, "call", n_paths=100_000,
                     antithetic=False, control_variate=False, seed=3)
    anti = mc.price(S, 100.0, T, R, SIG, Q, "call", n_paths=100_000,
                    antithetic=True, control_variate=False, seed=3)
    cv = mc.price(S, 100.0, T, R, SIG, Q, "call", n_paths=100_000,
                  antithetic=True, control_variate=True, seed=3)
    assert anti.stderr < plain.stderr
    assert cv.stderr < anti.stderr


def test_asian_arithmetic_cv_and_geometric_cf():
    geo = mc.asian_price(S, 100.0, T, R, SIG, Q, "call", average="geometric",
                         n_fixings=50, n_paths=40_000, seed=5)
    cf = mc.geometric_asian_closed_form(S, 100.0, T, R, SIG, Q, "call", 50)
    assert abs(geo.price - cf) < 4.0 * geo.stderr
    arith = mc.asian_price(S, 100.0, T, R, SIG, Q, "call", average="arithmetic",
                           n_fixings=50, n_paths=40_000, seed=5)
    assert arith.stderr < 0.02  # geometric CV crushes the variance
    assert arith.price > cf  # AM-GM: arithmetic-average call >= geometric


def test_bs_analytic_greeks_match_bumps():
    g = bs.price(S, 100.0, T, R, SIG, Q, right="call", greeks=True).greeks
    h = 1e-4 * S

    def f(S_=S, sig_=SIG, T_=T, r_=R):
        return float(np.asarray(bs.price(S_, 100.0, T_, r_, sig_, Q, right="call").price))

    assert abs(g.delta - (f(S + h) - f(S - h)) / (2 * h)) < 1e-6
    assert abs(g.gamma - (f(S + h) - 2 * f() + f(S - h)) / h**2) < 1e-6
    hv = 1e-5
    assert abs(g.vega - (f(sig_=SIG + hv) - f(sig_=SIG - hv)) / (2 * hv)) < 1e-4
    ht = 1e-6
    assert abs(g.theta - (-(f(T_=T + ht) - f(T_=T - ht)) / (2 * ht))) < 1e-3
    hr = 1e-6
    assert abs(g.rho - (f(r_=R + hr) - f(r_=R - hr)) / (2 * hr)) < 1e-3
    assert g.theta < 0  # calendar decay, trading sign


def test_greeks_opt_in_flag():
    assert bs.price(S, 100.0, T, R, SIG, Q, right="call").greeks is None
    assert bs.price(S, 100.0, T, R, SIG, Q, right="call", greeks=True).greeks is not None


def test_t_to_zero_and_sigma_to_zero_edges():
    px = np.asarray(bs.price(S, KS, 0.0, R, SIG, Q, right="call").price)
    assert np.allclose(px, np.maximum(S - KS, 0.0))
    pz = np.asarray(bs.price(S, KS, T, R, 0.0, Q, right="put").price)
    fwd_intr = np.maximum(KS * np.exp(-R * T) - S * np.exp(-Q * T), 0.0)
    assert np.allclose(pz, fwd_intr)
    g = bs.price(S, 100.0, 0.0, R, SIG, Q, right="call", greeks=True).greeks
    # owner decision R2 (Phase 2): the T = 0, S = K gamma is a Dirac mass -> NaN (Phase 1 pinned 0)
    assert np.isfinite(g.delta) and np.isnan(g.gamma) and g.vega == 0.0
