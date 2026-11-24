"""Black-Scholes degenerate limits: sigma -> 0 (forward moneyness) and T -> 0 (spot moneyness).

Regression tests for ERRATA BS-14 / MS-13 / GP-14 (the sigma = 0 branch used SPOT moneyness for delta
and forced theta = rho = 0, which breaks the BS PDE and makes the Greeks jump between sigma = 1e-11
and 1e-12), plus documentation tests for MS-20 (T -> 0: vega -> 0, only gamma diverges) and MS-21
(theta sign convention). Golden values come from the closed-form limits written out in this file and
from an independent scalar pure-Python BSM (``_ref_price``), never from dlab itself.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import black_scholes as bs
from dlab.tests._helpers import assert_close

RIGHTS = ("call", "put")
_PHI0 = 1.0 / math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------- independent oracles

def _N(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _w(right: str) -> float:
    return 1.0 if right == "call" else -1.0


def _ref_price(S, K, T, r, sigma, q, right) -> float:
    """Independent scalar BSM price (pure Python, math.erfc). Needs S, K, sigma*sqrt(T) > 0."""
    w = _w(right)
    v = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q) * T) / v + 0.5 * v
    d2 = d1 - v
    return w * (S * math.exp(-q * T) * _N(w * d1) - K * math.exp(-r * T) * _N(w * d2))


def _sigma0_limits(S, K, T, r, q, right) -> dict:
    """Closed-form sigma -> 0+ limits for T > 0 (forward moneyness; half convention at the kink)."""
    w = _w(right)
    fq, fr = S * math.exp(-q * T), K * math.exp(-r * T)
    gap = fq - fr
    ind = 1.0 if w * gap > 0 else (0.0 if w * gap < 0 else 0.5)
    return {
        "price": max(w * gap, 0.0),
        "delta": w * math.exp(-q * T) * ind,
        "gamma": math.nan if gap == 0.0 else 0.0,  # R2 (Phase 2): Dirac gamma at the kink is NaN
        "vega": fq * math.sqrt(T) * _PHI0 if gap == 0.0 else 0.0,
        "theta": w * (q * fq - r * fr) * ind,
        "rho": w * K * T * math.exp(-r * T) * ind,
    }


def _expiry_limits(S, K, r, q, right) -> dict:
    """Closed-form T -> 0+ limits for sigma > 0 (spot moneyness). Theta diverges at S = K (NaN)."""
    w = _w(right)
    gap = S - K
    ind = 1.0 if w * gap > 0 else (0.0 if w * gap < 0 else 0.5)
    return {
        "price": max(w * gap, 0.0),
        "delta": w * ind,
        "gamma": 0.0 if gap != 0.0 else math.nan,  # R2 (Phase 2): Dirac gamma at S = K is NaN
        "vega": 0.0,
        "theta": w * (q * S - r * K) * ind if gap != 0.0 else math.nan,
        "rho": 0.0,
    }


def _dlab(S, K, T, r, sigma, q, right) -> dict:
    res = bs.price(S, K, T, r, sigma, q, right=right, greeks=True)
    g = res.greeks
    return {
        "price": np.asarray(res.price, dtype=float),
        "delta": np.asarray(g.delta, dtype=float),
        "gamma": np.asarray(g.gamma, dtype=float),
        "vega": np.asarray(g.vega, dtype=float),
        "theta": np.asarray(g.theta, dtype=float),
        "rho": np.asarray(g.rho, dtype=float),
    }


GREEKS = ("price", "delta", "gamma", "vega", "theta", "rho")


def _assert_limit(actual, expected, **kw):
    """assert_close, except that an expected NaN (R2 Dirac cell) requires NaN."""
    if isinstance(expected, float) and math.isnan(expected):
        assert np.isnan(actual), f"{kw.get('label', '')}: expected NaN (R2 Dirac cell), got {actual}"
    else:
        assert_close(actual, expected, **kw)


# --------------------------------------------------------------------------- sigma = 0, T > 0

@pytest.mark.replication
def test_bs14_sigma0_call_forward_itm_while_spot_otm():
    """BS-14 (exact): S=99<K=100, r=5%, sigma=0, T=1 is forward-ITM; old code gave delta=rho=theta=0."""
    out = _dlab(99.0, 100.0, 1.0, 0.05, 0.0, 0.0, "call")
    kd = 100.0 * math.exp(-0.05)
    assert_close(out["price"], 99.0 - kd, rtol=1e-13, label="BS-14 price")
    assert_close(out["price"], 3.877, atol=5e-4, label="BS-14 price as quoted")
    assert_close(out["delta"], 1.0, atol=1e-14, label="BS-14 delta")
    assert_close(out["rho"], kd, rtol=1e-13, label="BS-14 rho = K T e^{-rT}")
    assert_close(out["rho"], 95.12, atol=5e-3, label="BS-14 rho as quoted")
    assert_close(out["theta"], -0.05 * kd, rtol=1e-13, label="BS-14 theta = -r K e^{-rT}")
    assert_close(out["theta"], -4.76, atol=5e-3, label="BS-14 theta as quoted")
    # structural zeros of the sigma = 0 branch (no cancellation): a few ulps of the scale S = 100
    assert_close(out["gamma"], 0.0, atol=1e-15, label="BS-14 gamma")
    assert_close(out["vega"], 0.0, atol=1e-13, label="BS-14 vega")


@pytest.mark.replication
def test_ms13_sigma0_delta_uses_forward_moneyness():
    """MS-13 (exact): S=100, K=103, T=1, r=.05, q=.02, sigma=0 call: price 0.043237, delta e^{-qT}=0.98020 (old 0)."""
    out = _dlab(100.0, 103.0, 1.0, 0.05, 0.0, 0.02, "call")
    assert_close(out["price"], 100.0 * math.exp(-0.02) - 103.0 * math.exp(-0.05), rtol=1e-12,
                 label="MS-13 price")
    assert_close(out["price"], 0.043237, atol=5e-7, label="MS-13 price as quoted")
    assert_close(out["delta"], math.exp(-0.02), rtol=1e-14, label="MS-13 delta")
    assert_close(out["delta"], 0.98020, atol=5e-6, label="MS-13 delta as quoted")


_SIGMA0_CASES = [
    # (S, K, r, q): forward-ITM/spot-OTM, spot-ITM/forward-OTM, deep ITM/OTM, negative rate
    (99.0, 100.0, 0.05, 0.00),
    (100.0, 103.0, 0.05, 0.02),
    (101.0, 100.0, 0.00, 0.05),
    (120.0, 100.0, 0.03, 0.01),
    (80.0, 100.0, 0.03, 0.01),
    (100.0, 99.0, -0.01, 0.02),
]


@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("T", [0.25, 1.0, 3.0])
@pytest.mark.parametrize("S, K, r, q", _SIGMA0_CASES)
def test_sigma0_greeks_equal_forward_moneyness_limits(S, K, r, q, T, right):
    """BS-14/MS-13/GP-14: at sigma=0, T>0 every Greek equals its forward-moneyness limit."""
    out = _dlab(S, K, T, r, 0.0, q, right)
    exp = _sigma0_limits(S, K, T, r, q, right)
    for name in GREEKS:
        assert_close(out[name], exp[name], atol=1e-12, rtol=1e-12,
                     label=f"{right} {name} S={S} K={K} r={r} q={q} T={T}")


def _pde_residual(out, S, r, q, sigma):
    # at sigma = 0 the gamma term is 0 (sigma^2 x a Dirac gamma -> 0); R2 makes that gamma NaN
    gamma_term = 0.0 if sigma == 0.0 else 0.5 * sigma**2 * S**2 * out["gamma"]
    return out["theta"] + (r - q) * S * out["delta"] + gamma_term - r * out["price"]


@pytest.mark.invariant
def test_gp14_pde_residual_at_quoted_point():
    """GP-14: PDE residual at S=99.5, K=100, r=.05, tau=1, sigma=0 was -0.219; it must vanish."""
    S, K, T, r, q = 99.5, 100.0, 1.0, 0.05, 0.0
    out = _dlab(S, K, T, r, 0.0, q, "call")
    old_residual = -r * (S - K * math.exp(-r * T))  # theta = delta = 0 in the old branch
    assert_close(old_residual, -0.219, atol=5e-4, label="GP-14 quoted old residual (independent)")
    assert_close(_pde_residual(out, S, r, q, 0.0), 0.0, atol=1e-12, label="GP-14 PDE residual")


@pytest.mark.invariant
@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("sigma", [0.0, 1e-12, 1e-9, 0.05, 0.3])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_pde_identity_holds_at_zero_and_positive_vol(sigma, q, right):
    """GP-14: theta + (r-q) S delta + 0.5 sigma^2 S^2 gamma - r V = 0 for sigma = 0 and sigma > 0."""
    S = np.linspace(60.0, 140.0, 81)
    S = np.append(S, 99.5)
    K, r = 100.0, 0.05
    for T in (0.1, 1.0, 2.5):
        out = _dlab(S, K, T, r, sigma, q, right)
        res = _pde_residual(out, S, r, q, sigma)
        assert_close(res, 0.0, atol=1e-9, label=f"PDE residual {right} sigma={sigma} q={q} T={T}")


@pytest.mark.crossval
@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("pair", [(1e-9, 0.0), (1e-11, 1e-12)])
def test_no_jump_across_degenerate_sigma_threshold(pair, right):
    """GP-14: live formula (sigma=1e-9 / 1e-11) agrees with the limit branch (0 / 1e-12) off forward-ATM."""
    s_live, s_dead = pair
    S = np.linspace(50.0, 150.0, 41)
    K, r, q = 100.0, 0.05, 0.02
    for T in (0.05, 1.0, 2.0):
        fwd_logm = np.log(S * np.exp(-q * T) / (K * np.exp(-r * T)))
        keep = np.abs(fwd_logm) > 1e-6
        a = _dlab(S[keep], K, T, r, s_live, q, right)
        b = _dlab(S[keep], K, T, r, s_dead, q, right)
        for name in GREEKS:
            assert_close(a[name], b[name], atol=1e-10, label=f"{name} sigma {s_live} vs {s_dead} T={T}")
        # ... and both equal the independent closed-form limit
        for i, s in enumerate(S[keep]):
            exp = _sigma0_limits(float(s), K, T, r, q, right)
            for name in GREEKS:
                assert_close(a[name][i], exp[name], atol=1e-10,
                             label=f"{name} live sigma={s_live} vs limit, S={s}, T={T}")


@pytest.mark.parametrize("right", RIGHTS)
def test_sigma0_at_forward_atm_kink_conventions(right):
    """sigma=0 exactly at S e^{-qT} = K e^{-rT}: half convention for delta/theta/rho, vega = its sigma->0+ limit."""
    S = K = 100.0
    T, r = 1.0, 0.05
    q = r  # makes S e^{-qT} == K e^{-rT} exactly in floating point
    res = bs.price(S, K, T, r, 0.0, q, right=right, greeks=True)
    out = _dlab(S, K, T, r, 0.0, q, right)
    exp = _sigma0_limits(S, K, T, r, q, right)
    for name in GREEKS:
        _assert_limit(out[name], exp[name], atol=1e-12, rtol=1e-12, label=f"kink {right} {name}")
    w = _w(right)
    assert_close(out["delta"], w * 0.5 * math.exp(-q * T), rtol=1e-14, label="kink delta = half")
    # vega: the one-sided derivative dV/dsigma at sigma = 0+ from the independent oracle
    h = 1e-7
    vega_fd = (_ref_price(S, K, T, r, h, q, right) - 0.0) / h
    assert_close(out["vega"], vega_fd, rtol=1e-6, label="kink vega vs one-sided oracle FD")
    assert_close(out["vega"], S * math.exp(-q * T) * math.sqrt(T) * _PHI0, rtol=1e-14,
                 label="kink vega = S e^{-qT} sqrt(T) phi(0)")
    # the live formula just above zero agrees with the limits for every first-order Greek
    live = _dlab(S, K, T, r, 1e-9, q, right)
    for name in ("price", "delta", "vega", "theta", "rho"):
        assert_close(live[name], out[name], atol=1e-7, label=f"kink {name}: sigma=1e-9 vs 0")
    # gamma diverges there; R2 (Phase 2): NaN (was 0), flagged in the diagnostics
    assert any("forward-ATM" in m for m in res.diagnostics.get("warnings", []))


# --------------------------------------------------------------------------- T -> 0 (spot moneyness)

@pytest.mark.parametrize("right", RIGHTS)
def test_expiry_limits_use_spot_moneyness(right):
    """T=0: payoff, delta w 1[w(S-K)>0] (half at S=K), gamma=vega=rho=0, theta = T->0+ limit, NaN at S=K."""
    K, r, q, sigma = 100.0, 0.05, 0.02, 0.25
    S = np.array([80.0, 95.0, 100.0, 105.0, 120.0])
    out = _dlab(S, K, 0.0, r, sigma, q, right)
    for i, s in enumerate(S):
        exp = _expiry_limits(float(s), K, r, q, right)
        for name in GREEKS:
            if name == "theta" and s == K:
                assert np.isnan(out["theta"][i]), "theta at T=0, S=K must be NaN (diverges)"
                continue
            _assert_limit(out[name][i], exp[name], atol=1e-12, rtol=1e-12,
                          label=f"T=0 {right} {name} S={s}")


def test_diagnostics_count_zero_vol_and_zero_spot_cells_separately():
    """r1[6]: 'n_zero_vol_limit' also counted S=0 cells with sigma>0 (reviewer case: 2 reported, 1 real).
    Each counter now counts exactly its own condition among non-NaN cells; S=0 with sigma=0 is in both."""
    nan = math.nan
    S = np.array([0.0, 80.0, 100.0, 120.0, nan, 100.0, 0.0])
    sigma = np.array([0.2, 0.0, 0.2, 0.2, 0.2, 0.2, 0.0])
    T = np.array([1.0, 1.0, 0.0, 1.0, 1.0, 1e-13, 1.0])
    d = bs.price(S, 100.0, T, 0.05, sigma).diagnostics
    assert d["n_zero_vol_limit"] == 2, d   # cells 1 and 6 (sigma = 0)
    assert d["n_zero_spot_limit"] == 2, d  # cells 0 and 6 (S = 0)
    assert d["n_expiry_limit"] == 2, d     # cells 2 and 5 (sigma > 0, S > 0, T <= 1e-12)


@pytest.mark.parametrize("right", RIGHTS)
def test_dirac_gamma_cells_are_flagged(right):
    """r1[2], owner decision R2 (Phase 2): where gamma is a Dirac mass (T=0 at S=K with sigma>0;
    sigma=0 at the forward-ATM kink) it is NaN (Phase 1: 0), and the cell is flagged in diagnostics."""
    res = bs.price(np.array([90.0, 100.0]), 100.0, 0.0, 0.05, 0.25, 0.02, right=right, greeks=True)
    assert np.isnan(np.asarray(res.greeks.theta)[1]), "T=0, S=K theta diverges -> NaN"
    assert np.isnan(np.asarray(res.greeks.gamma)[1]), "R2: Dirac gamma is NaN"
    assert any("T=0 at S=K" in m and "gamma" in m for m in res.diagnostics.get("warnings", []))
    kink = bs.price(100.0, 100.0, 1.0, 0.05, 0.0, 0.05, right=right, greeks=True)
    assert any("forward-ATM" in m and "gamma" in m for m in kink.diagnostics.get("warnings", []))


@pytest.mark.parametrize("right", RIGHTS)
def test_expiry_theta_is_continuous_from_positive_T(right):
    """T->0: the live theta at T=1e-8 (off strike) tends to the T=0 value w(qS - rK)1[ITM] (old code: 0)."""
    K, r, q, sigma = 100.0, 0.05, 0.02, 0.25
    S = np.array([80.0, 95.0, 105.0, 120.0])
    at0 = _dlab(S, K, 0.0, r, sigma, q, right)
    near = _dlab(S, K, 1e-8, r, sigma, q, right)
    for name in ("price", "delta", "theta", "gamma", "vega", "rho"):
        assert_close(near[name], at0[name], atol=1e-5, label=f"T=1e-8 vs T=0 {right} {name}")
    w = _w(right)
    itm = w * (S - K) > 0
    assert np.all(np.abs(at0["theta"][itm]) > 1.0), "ITM theta at expiry is O(rK), not 0"


def _sigma0_on_strike_limits(S, T, r, q, right) -> dict:
    """Closed-form sigma = 0 values at S = K for T >= 0, written without the float gap.

    At S = K the forward gap is S (e^{-qT} - e^{-rT}), whose sign is sign(r - q) for EVERY T > 0, so
    the T -> 0+ limit of the indicator is I = 1[w (r - q) > 0] (1/2 only when r == q, a true kink
    for all T). Using sign(r - q) directly avoids the gap rounding to 0 at T ~ 1e-15."""
    w = _w(right)
    ind = 1.0 if w * (r - q) > 0 else (0.0 if w * (r - q) < 0 else 0.5)
    fq, fr = S * math.exp(-q * T), S * math.exp(-r * T)
    return {
        "price": max(w * (fq - fr), 0.0),
        "delta": w * math.exp(-q * T) * ind,
        "gamma": math.nan if r == q else 0.0,  # R2 (Phase 2): r == q is a true kink -> NaN
        "vega": fq * math.sqrt(T) * _PHI0 if r == q else 0.0,
        "theta": w * (q * fq - r * fr) * ind,
        "rho": w * S * T * math.exp(-r * T) * ind,
    }


@pytest.mark.parametrize("right", RIGHTS)
@pytest.mark.parametrize("r, q", [(0.05, 0.02), (0.02, 0.05), (0.03, 0.03), (-0.01, 0.0)])
def test_sigma0_on_strike_greeks_are_continuous_as_T_to_0(r, q, right):
    """r1[1]: sigma=0, S=K. At T=0 (and T=1e-15, where the float gap rounds to 0) the old code used the
    half convention (r=5%, q=2% call: delta 0.5, theta -1.5; put: delta -0.5, theta +1.5 for an option
    worth 0 at every T), while T=1e-13 gave delta 1, theta -3.0 (call) and 0, 0 (put): theta jumped in T.
    The T -> 0+ limit I = 1[w(r-q) > 0] (half only when r == q) is used instead; the PDE still holds."""
    S = 100.0
    for T in (0.0, 1e-15, 1e-13, 1e-11, 1e-8):
        out = _dlab(S, S, T, r, 0.0, q, right)
        exp = _sigma0_on_strike_limits(S, T, r, q, right)
        for name in GREEKS:
            # price is O(S |r-q| T) <= 1e-7 here and the float gap may round it to 0: atol 1e-12
            _assert_limit(out[name], exp[name], atol=1e-12, rtol=1e-12,
                          label=f"{right} {name} r={r} q={q} T={T}")
        assert_close(_pde_residual(out, S, r, q, 0.0), 0.0, atol=1e-12, label=f"PDE at S=K, T={T}")
    w = _w(right)
    at0 = _dlab(S, S, 0.0, r, 0.0, q, right)
    if w * (r - q) > 0:
        assert_close(at0["theta"], w * (q - r) * S, rtol=1e-14, label="T=0 theta = w (q - r) S")
    elif r != q:
        assert_close(at0["theta"], 0.0, atol=1e-13, label="T=0 theta of an option worth 0 for all T")


@pytest.mark.replication
def test_ms20_vega_vanishes_and_gamma_diverges_as_T_to_0_at_strike():
    """MS-20 (approximate): ATM, T=1e-6, sigma=0.2: vega ~ S phi(0) sqrt(T) = 0.040 -> 0, gamma ~ 19.9 grows."""
    S = K = 100.0
    sigma = 0.2
    out = _dlab(S, K, 1e-6, 0.0, sigma, 0.0, "call")
    assert_close(out["vega"], S * _PHI0 * 1e-3, rtol=1e-3, label="MS-20 vega")
    assert_close(out["vega"], 0.040, atol=5e-4, label="MS-20 vega as quoted")
    assert_close(out["gamma"], _PHI0 / (S * sigma * 1e-3), rtol=1e-3, label="MS-20 gamma")
    assert_close(out["gamma"], 19.9, atol=0.1, label="MS-20 gamma as quoted")
    vegas = [float(_dlab(S, K, T, 0.0, sigma, 0.0, "call")["vega"]) for T in (1e-2, 1e-4, 1e-6)]
    assert vegas[0] > vegas[1] > vegas[2] > 0.0


# --------------------------------------------------------------------------- sigma > 0 refactor guard + theta sign

@pytest.mark.crossval
@pytest.mark.parametrize("right", RIGHTS)
def test_live_branch_matches_independent_oracle(right):
    """Refactor guard: live-branch price and Greeks match an independent BSM (price) and its central FDs."""
    K = 100.0
    for S, T, r, q, sigma in [(80.0, 0.5, 0.05, 0.02, 0.25), (100.0, 1.0, 0.03, 0.0, 0.2),
                              (125.0, 2.0, -0.01, 0.01, 0.4), (100.0, 0.02, 0.1, 0.03, 0.1)]:
        out = _dlab(S, K, T, r, sigma, q, right)

        def f(S_=S, T_=T, r_=r, s_=sigma):
            return _ref_price(S_, K, T_, r_, s_, q, right)

        # small steps: at T=0.02 speed ~ 0.024, so a delta step of 1e-4*S would leave ~4e-7 truncation
        hS, hG, hs, hT, hr = 1e-5 * S, 1e-4 * S, 1e-5, 1e-6, 1e-6
        assert_close(out["price"], f(), atol=1e-12, rtol=1e-12, label="price")
        assert_close(out["delta"], (f(S_=S + hS) - f(S_=S - hS)) / (2 * hS), atol=1e-7, label="delta")
        assert_close(out["gamma"], (f(S_=S + hG) - 2 * f() + f(S_=S - hG)) / hG**2, atol=1e-6,
                     rtol=1e-4, label="gamma")
        assert_close(out["vega"], (f(s_=sigma + hs) - f(s_=sigma - hs)) / (2 * hs), atol=1e-5,
                     rtol=1e-6, label="vega")
        assert_close(out["theta"], -(f(T_=T + hT) - f(T_=T - hT)) / (2 * hT), atol=1e-4,
                     rtol=1e-5, label="theta")
        assert_close(out["rho"], (f(r_=r + hr) - f(r_=r - hr)) / (2 * hr), atol=1e-4, rtol=1e-6,
                     label="rho")


@pytest.mark.invariant
def test_theta_sign_q0_call_negative_and_equals_minus_dVdT():
    """MS-21: theta < 0 for a q=0 call (r >= 0); for both rights theta = -dV/dT by central FD of an oracle."""
    K, h = 100.0, 1e-5
    for right in RIGHTS:
        for S in (80.0, 100.0, 120.0):
            for T in (0.1, 1.0, 2.0):
                for r in (0.0, 0.05, 0.1):
                    for sigma in (0.1, 0.3):
                        for q in (0.0, 0.03):
                            th = float(_dlab(S, K, T, r, sigma, q, right)["theta"])
                            fd = -(_ref_price(S, K, T + h, r, sigma, q, right)
                                   - _ref_price(S, K, T - h, r, sigma, q, right)) / (2 * h)
                            assert_close(th, fd, atol=1e-6, rtol=1e-6,
                                         label=f"theta vs -dV/dT {right} S={S} T={T} r={r} s={sigma} q={q}")
                            if right == "call" and q == 0.0:
                                assert th < 0.0, f"q=0 call theta must be negative, got {th}"


def test_ms21_atm_put_theta_is_legitimately_positive():
    """MS-21 documented example (not a defect): ATM put, r=10%, sigma=10%, T=1, q=0 has theta = +0.398."""
    th = float(_dlab(100.0, 100.0, 1.0, 0.10, 0.10, 0.0, "put")["theta"])
    h = 1e-5
    fd = -(_ref_price(100.0, 100.0, 1.0 + h, 0.10, 0.10, 0.0, "put")
           - _ref_price(100.0, 100.0, 1.0 - h, 0.10, 0.10, 0.0, "put")) / (2 * h)
    assert_close(th, fd, rtol=1e-6, label="MS-21 theta vs FD")
    assert_close(th, 0.398, atol=5e-4, label="MS-21 theta as quoted")
    assert th > 0.0
