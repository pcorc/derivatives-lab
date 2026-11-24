"""Phase-1 regression and validation tests: Merton jump-diffusion series robustness and
Monte Carlo Greek noise / standard errors.

Golden values come from implementations written in this file (independent of the code
under test): a closed-form Black-Scholes with Greeks, an explicit Poisson-weighted BS
mixture using ``scipy.stats.poisson``, and a Lewis (2001) Fourier pricer built from the
Merton characteristic function and ``scipy.integrate.quad``.

Defects covered (IMPLEMENTATION_PLAN Phase 1, ERRATA MS-03, MS-04, MS-10, MS-17, MS-23):
  Merton 1  Poisson weights started at exp(-lam'T): subnormal from ~708, zero beyond ~745.
  Merton 2  Fixed 400-term cap; the cap must scale with lam'T (MS-03).
  Merton 2b Adaptive stop on the lam'T mass alone drops strike-leg Poisson(lam T) mass
            when m < 1 (new finding; silently wrong puts).
  Merton 3  lam < 0 silently fell back to Black-Scholes; no input validation.
  Merton 4  Theta bump with a clipped T leg was divided by 2h, not the step taken (MS-23).
  Merton 5  MS-04 replication anchor; MS-17 delta -> 0 is a Poisson mixture of BS prices.
  MC 6      CRN gamma with h = 1e-4 S had ~13% sd across seeds at 200k paths (MS-10).
  MC 7      No Greek reported a standard error.
  MC 8      Theta bump with a clipped T leg was divided by 2h.
  MC 9      Price SE scales as n_paths^-1/2.

Phase-1 review fixes (independent review of this component and the cross-model consistency review):
  r2[0]  The lower edge k_lo of the two-leg series window had no test (MS-26): mutants dropping
         either leg's lower bound passed every Merton test.
  r2[1], r2[2], r7[1]  NaN S, K, T, r, sigma or q with greeks=True raised ('bump stencil
         collapsed') or gave plausible zeros (MC delta 0.0 for NaN S; delta/gamma/vega 0.0 for a NaN
         strike) instead of NaN in their own cells.
  r2[3]  The SE-calibration test was too weak to catch pooled-draw antithetic SEs (bug catalog #5).
  r2[4]  m = exp(mu_j + delta^2/2) underflowing to 0 gave NaN with no diagnostic (0 * ln 0).
  r7[4]  asian_price / geometric_asian_closed_form skipped the input policy (conventions §5).
  r7[6]  MC Greeks at T = 0 (and at the sigma = 0 forward kink) differed from the closed-form
         limits every other engine returns.
  r7[9]  Array S, T, r, sigma or q crashed with a raw TypeError (numpy 2) or worked with a
         DeprecationWarning (numpy 1.26) instead of a clean ValueError.
  r7[11] merton.price_mc with NaN T raised numpy's 'lam < 0 or lam is NaN'; with an overflowing
         m (mu_j > ~709.8) it returned a plausible number where the series returns NaN + error.
  MS-27  Theta half-step h_T <= 0.01 T in both engines (reported in diagnostics['theta_h_T']).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import chi2, norm, poisson

from dlab.models import black_scholes as dlab_bs
from dlab.models import merton
from dlab.models import monte_carlo as mc
from dlab.tests._helpers import (
    assert_close,
    assert_mc_within,
    bonferroni_z,
    independent_seeds,
    loglog_slope,
)

GREEKS = ("delta", "gamma", "vega", "theta", "rho")


# ---------------------------------------------------------------------------
# Independent oracles (written here, never calling the code under test)
# ---------------------------------------------------------------------------

def _bs(S, K, T, r, sig, q=0.0, right="call"):
    """Closed-form Black-Scholes-Merton price and raw-calculus Greeks (theta = dV/dt)."""
    K = np.asarray(K, dtype=float)
    sq = np.sqrt(T)
    v = sig * sq
    d1 = (np.log(S / K) + (r - q + 0.5 * sig * sig) * T) / v
    d2 = d1 - v
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    pdf = norm.pdf(d1)
    gamma = dq * pdf / (S * v)
    vega = S * dq * pdf * sq
    if right == "call":
        price = S * dq * norm.cdf(d1) - K * dr * norm.cdf(d2)
        delta = dq * norm.cdf(d1)
        theta = (-S * dq * pdf * sig / (2 * sq) - r * K * dr * norm.cdf(d2)
                 + q * S * dq * norm.cdf(d1))
        rho = K * T * dr * norm.cdf(d2)
    else:
        price = K * dr * norm.cdf(-d2) - S * dq * norm.cdf(-d1)
        delta = -dq * norm.cdf(-d1)
        theta = (-S * dq * pdf * sig / (2 * sq) + r * K * dr * norm.cdf(-d2)
                 - q * S * dq * norm.cdf(-d1))
        rho = -K * T * dr * norm.cdf(-d2)
    return dict(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def _mixture(S, K, T, r, sig, q, lam, mu_j, dl, right="call", n_terms=200):
    """Merton (1976) eq. as an explicit Poisson(lam' T)-weighted sum of BS prices with
    sigma_k^2 = sig^2 + k dl^2 / T and r_k = r - lam (m - 1) + k ln(m) / T (moderate lam'T only)."""
    m = np.exp(mu_j + 0.5 * dl * dl)
    tot = 0.0
    for k in range(n_terms):
        sk = np.sqrt(sig * sig + k * dl * dl / T)
        rk = r - lam * (m - 1.0) + k * np.log(m) / T
        tot = tot + poisson.pmf(k, lam * m * T) * _bs(S, K, T, rk, sk, q, right)["price"]
    return tot


def _lewis(S, K, T, r, sig, q, lam, mu_j, dl, right="call"):
    """Lewis (2001) single-integral Fourier price from the Merton characteristic function.

    C = S e^{-qT} - sqrt(S K) e^{-(r+q)T/2} / pi
        * int_0^inf Re[e^{iuk} phi(u - i/2)] / (u^2 + 1/4) du,
    k = ln(S/K) + (r - q)T, phi(u) = E exp(iu X_T), X_T = ln(S_T/S) - (r - q)T. Puts by parity.
    """
    m = np.exp(mu_j + 0.5 * dl * dl)

    def psi(u):
        return (-1j * u * (0.5 * sig * sig + lam * (m - 1.0)) - 0.5 * sig * sig * u * u
                + lam * (np.exp(1j * u * mu_j - 0.5 * dl * dl * u * u) - 1.0))

    out = []
    for KK in np.atleast_1d(np.asarray(K, dtype=float)):
        k = np.log(S / KK) + (r - q) * T
        umax = np.sqrt(80.0 / (sig * sig * T))  # diffusion factor e^{-sig^2 T u^2 / 2} < e^-40
        val, _ = quad(lambda u: (np.exp(1j * u * k + T * psi(u - 0.5j))).real / (u * u + 0.25),
                      0.0, umax, limit=500, epsabs=1e-13, epsrel=1e-12)
        c = S * np.exp(-q * T) - np.sqrt(S * KK) * np.exp(-0.5 * (r + q) * T) / np.pi * val
        out.append(c if right == "call" else c - S * np.exp(-q * T) + KK * np.exp(-r * T))
    return np.asarray(out)


def _implied_vol(price, S, K, T, r, q):
    return brentq(lambda s: float(_bs(S, K, T, r, s, q)["price"]) - price, 1e-4, 5.0, xtol=1e-14)


def _px(res):
    return np.asarray(res.price, dtype=float)


# ---------------------------------------------------------------------------
# Merton: oracle sanity (guards the oracles themselves)
# ---------------------------------------------------------------------------

@pytest.mark.crossval
def test_oracles_agree_with_each_other_and_bs():
    """The Lewis oracle reduces to BS at lam = 0 and equals the explicit mixture (moderate lam'T)"""
    K = np.array([80.0, 100.0, 125.0])
    assert_close(_lewis(100.0, K, 0.5, 0.03, 0.25, 0.01, 0.0, 0.0, 0.0),
                 _bs(100.0, K, 0.5, 0.03, 0.25, 0.01)["price"], atol=1e-10, label="lewis vs BS")
    for right in ("call", "put"):
        assert_close(_lewis(100.0, K, 0.5, 0.03, 0.25, 0.01, 0.75, -0.1, 0.25, right),
                     _mixture(100.0, K, 0.5, 0.03, 0.25, 0.01, 0.75, -0.1, 0.25, right),
                     atol=1e-9, label=f"lewis vs mixture {right}")


# ---------------------------------------------------------------------------
# Merton defects 1-2: underflow and truncation cap
# ---------------------------------------------------------------------------

@pytest.mark.crossval
def test_merton_log_poisson_weights_match_scipy():
    """Defect 1: the log-space Poisson pmf used for the weights equals scipy's at all scales."""
    for mu in (1e-3, 0.5, 3.0, 50.0, 700.0, 746.0, 1000.0, 2.5e4):
        lo = max(0, int(mu - 12 * np.sqrt(mu)) - 5)
        k = np.arange(lo, int(mu + 12 * np.sqrt(mu)) + 25)
        got = merton._log_poisson_pmf(k, mu)
        assert_close(got, poisson.logpmf(k, mu), atol=1e-9, rtol=1e-12, label=f"logpmf mu={mu}")


@pytest.mark.crossval
def test_merton_large_lam_prime_T_does_not_underflow():
    """Defect 1 (MS-03): exp(-lam'T) underflows to 0 beyond ~745; the old price collapsed to 0."""
    S, T, r, sig, q = 100.0, 1.0, 0.02, 0.2, 0.0
    lam, mu_j, dl = 1000.0, 0.0, 0.03  # lam'T = 1000.45: exp(-1000.45) == 0.0 in float64
    K = np.array([70.0, 100.0, 140.0])
    for right in ("call", "put"):
        ref = _lewis(S, K, T, r, sig, q, lam, mu_j, dl, right)
        got = _px(merton.price(S, K, T, r, sig, q, right, lam=lam, mu_j=mu_j, delta=dl))
        assert_close(got, ref, atol=1e-8, rtol=1e-9, label=f"lam'T=1000 {right}")
    d = merton.price(S, 100.0, T, r, sig, q, "call", lam=lam, mu_j=mu_j, delta=dl).diagnostics
    assert d["poisson_mass_captured"] > 1.0 - 1e-12
    assert "truncation_warning" not in d


@pytest.mark.crossval
def test_merton_truncation_cap_scales_with_lam_prime_T():
    """Defect 2 (MS-03): a fixed 400-term cap keeps only 1.8e-6 of Poisson(500.6) mass."""
    S, T, r, sig, q = 100.0, 1.0, 0.02, 0.2, 0.0
    lam, mu_j, dl = 500.0, 0.0, 0.05  # lam'T = 500.63
    K = np.array([60.0, 100.0, 160.0])
    ref = _lewis(S, K, T, r, sig, q, lam, mu_j, dl)
    res = merton.price(S, K, T, r, sig, q, "call", lam=lam, mu_j=mu_j, delta=dl)
    assert_close(_px(res), ref, atol=1e-8, rtol=1e-9, label="lam'T=500 call")
    lpt = lam * np.exp(mu_j + 0.5 * dl * dl) * T
    k_max = int(np.ceil(lpt + 10.0 * np.sqrt(lpt))) + 20  # MS-03 corrected cap (lam'T, not lam T)
    assert res.diagnostics["k_window"][1] >= k_max
    assert res.diagnostics["poisson_mass_captured"] > 1.0 - 1e-12


@pytest.mark.crossval
def test_merton_ms03_example_mean_jump_above_one():
    """MS-03 example: lam T = 100, mu_j = delta = .5 (m = 1.868, lam'T = 186.8); cap >= 344."""
    S, T, r, sig = 100.0, 1.0, 0.02, 0.2
    res = merton.price(S, 100.0, T, r, sig, 0.0, "call", lam=100.0, mu_j=0.5, delta=0.5)
    assert_close(res.price, _lewis(S, 100.0, T, r, sig, 0.0, 100.0, 0.5, 0.5)[0], atol=1e-8,
                 label="MS-03 example")
    assert res.diagnostics["k_window"][1] >= 344


@pytest.mark.crossval
def test_merton_strike_leg_mass_when_mean_jump_below_one():
    """Defect 2b (new): with m < 1 the strike leg is weighted by Poisson(lam T), right of lam'T.

    lam = 100, mu_j = -.743, delta = .2 (m = .485, lam'T = 48.5): stopping on lam'T mass alone
    priced the ATM put at 69.71 versus 97.86 while reporting mass 0.9999999999993.
    """
    S, T, r, sig, q = 100.0, 1.0, 0.02, 0.2, 0.0
    lam, mu_j, dl = 100.0, -0.743, 0.2
    K = np.array([80.0, 100.0, 120.0])
    for right in ("put", "call"):
        ref = _lewis(S, K, T, r, sig, q, lam, mu_j, dl, right)
        got = _px(merton.price(S, K, T, r, sig, q, right, lam=lam, mu_j=mu_j, delta=dl))
        assert_close(got, ref, atol=1e-8, rtol=1e-9, label=f"m<1 {right}")
    d = merton.price(S, 100.0, T, r, sig, q, "put", lam=lam, mu_j=mu_j, delta=dl).diagnostics
    lt = lam * T
    assert d["k_window"][1] >= int(np.ceil(lt + 10.0 * np.sqrt(lt))) + 20


@pytest.mark.crossval
def test_merton_series_vs_exact_terminal_mc_at_large_lam_prime_T():
    """Defect 2 cross-method: series and exact-terminal MC agree at lam'T ~ 500 (Bonferroni)."""
    S, T, r, sig, q = 100.0, 1.0, 0.02, 0.2, 0.01
    kw = dict(lam=500.0, mu_j=-0.002, delta=0.05)
    K = np.array([80.0, 100.0, 125.0])
    ser = _px(merton.price(S, K, T, r, sig, q, "call", **kw))
    (g,) = independent_seeds(1, base=903)
    sim = merton.price_mc(S, K, T, r, sig, q, "call", **kw, n_paths=200_000, seed=g)
    assert_mc_within(sim.price, sim.stderr, ser, n_tests=K.size, label="series vs MC lam'T~500")


def test_merton_window_too_large_returns_nan_with_diagnostic():
    """Unreachable numerics: an absurd lam'T returns NaN plus a diagnostic, never a number."""
    res = merton.price(100.0, 100.0, 1.0, 0.02, 0.2, 0.0, "call", lam=1e12, mu_j=0.0, delta=0.01)
    assert np.isnan(res.price)
    assert "error" in res.diagnostics


# ---------------------------------------------------------------------------
# Merton defect 3: input validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kw,match", [
    (dict(lam=-0.1), "jump intensity lam must be >= 0"),
    (dict(delta=-0.1), "jump log-size std delta must be >= 0"),
    (dict(S=-1.0), "spot S must be >= 0"),
    (dict(K=0.0), "strike K must be > 0"),
    (dict(T=-0.5), "time to expiry T must be >= 0"),
    (dict(sigma=-0.2), "volatility sigma must be >= 0"),
    (dict(right="straddle"), "right must be 'call' or 'put'"),
    (dict(lam=np.inf), "lam must be finite"),
])
def test_merton_invalid_inputs_raise(kw, match):
    """Defect 3: lam < 0 silently fell back to BS; delta < 0 and domain violations now raise."""
    args = dict(S=100.0, K=100.0, T=1.0, r=0.02, sigma=0.2, q=0.0, right="call",
                lam=0.5, mu_j=-0.05, delta=0.15)
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        merton.price(**args)


def test_merton_mc_invalid_inputs_raise():
    """Defect 3 (MC path): negative intensity and jump std raise in price_mc too."""
    with pytest.raises(ValueError, match="jump intensity lam must be >= 0"):
        merton.price_mc(100.0, 100.0, 1.0, 0.02, 0.2, lam=-1.0, n_paths=1000, seed=1)
    with pytest.raises(ValueError, match="jump log-size std delta must be >= 0"):
        merton.price_mc(100.0, 100.0, 1.0, 0.02, 0.2, delta=-0.1, n_paths=1000, seed=1)


@pytest.mark.invariant
def test_merton_lam_zero_equals_black_scholes():
    """Defect 3: lam = 0 is exactly Black-Scholes (price and Greeks)."""
    K = np.array([80.0, 100.0, 120.0])
    for right in ("call", "put"):
        m = merton.price(100.0, K, 0.7, 0.03, 0.22, 0.01, right, lam=0.0, mu_j=-0.2, delta=0.3,
                         greeks=True)
        b = dlab_bs.price(100.0, K, 0.7, 0.03, 0.22, 0.01, right=right, greeks=True)
        ref = _bs(100.0, K, 0.7, 0.03, 0.22, 0.01, right)
        assert_close(_px(m), _px(b), atol=1e-13, label=f"lam=0 vs dlab BS {right}")
        assert_close(_px(m), ref["price"], atol=1e-10, label=f"lam=0 vs oracle BS {right}")
        for g in GREEKS:
            assert_close(getattr(m.greeks, g), ref[g], atol=1e-8, rtol=1e-8, label=f"lam=0 {g}")


@pytest.mark.invariant
def test_merton_nan_input_propagates():
    """Input policy: NaN inputs propagate to NaN outputs (no raise, no plausible number)."""
    assert np.isnan(merton.price(np.nan, 100.0, 1.0, 0.02, 0.2).price)
    assert np.isnan(merton.price(100.0, 100.0, 1.0, 0.02, 0.2, lam=np.nan).price)
    p = _px(merton.price(100.0, np.array([90.0, np.nan]), 1.0, 0.02, 0.2))
    assert np.isfinite(p[0]) and np.isnan(p[1])


@pytest.mark.invariant
def test_merton_parity_and_zero_spot_limits():
    """Invariants: put-call parity at large lam'T; S = 0 gives call 0 and put K e^{-rT}."""
    K = np.array([60.0, 100.0, 150.0])
    kw = dict(lam=300.0, mu_j=-0.02, delta=0.05)
    c = _px(merton.price(100.0, K, 1.0, 0.02, 0.2, 0.01, "call", **kw))
    p = _px(merton.price(100.0, K, 1.0, 0.02, 0.2, 0.01, "put", **kw))
    assert_close(c - p, 100.0 * np.exp(-0.01) - K * np.exp(-0.02), atol=1e-9, label="parity")
    c0 = merton.price(0.0, K, 1.0, 0.02, 0.2, 0.01, "call", lam=2.0, mu_j=-0.1, delta=0.2,
                      greeks=True)
    p0 = merton.price(0.0, K, 1.0, 0.02, 0.2, 0.01, "put", lam=2.0, mu_j=-0.1, delta=0.2,
                      greeks=True)
    assert_close(_px(c0), 0.0, atol=1e-12, label="S=0 call")
    assert_close(_px(p0), K * np.exp(-0.02), atol=1e-10, label="S=0 put")
    assert_close(p0.greeks.delta, -np.exp(-0.01), atol=1e-10, label="S=0 put delta")
    assert_close(p0.greeks.gamma, 0.0, atol=1e-12, label="S=0 gamma")


# ---------------------------------------------------------------------------
# Merton defect 4: theta / rho bumps; analytic Greeks vs independent mixture
# ---------------------------------------------------------------------------

@pytest.mark.crossval
def test_merton_theta_near_expiry_divides_by_actual_width():
    """Defect 4 (MS-23): at T = 5e-5 < h the old dn leg was clipped but divided by 2h (-14%)."""
    S, K, T, r, sig, q = 100.0, 100.0, 5e-5, 0.03, 0.2, 0.01
    kw = dict(lam=1.0, mu_j=-0.05, delta=0.15)
    h = 1e-4 * T
    ref = -(_mixture(S, K, T + h, r, sig, q, 1.0, -0.05, 0.15)
            - _mixture(S, K, T - h, r, sig, q, 1.0, -0.05, 0.15)) / (2.0 * h)
    got = merton.price(S, K, T, r, sig, q, "call", **kw, greeks=True).greeks.theta
    assert_close(got, ref, rtol=1e-4, label="Merton theta at T=5e-5")


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
def test_merton_greeks_match_independent_mixture(right):
    """Series Greeks (analytic delta/gamma/vega, bumped theta/rho) equal FDs of the oracle."""
    S, T, r, sig, q = 100.0, 0.5, 0.03, 0.25, 0.01
    lam, mu_j, dl = 0.75, -0.10, 0.25
    K = np.array([80.0, 100.0, 120.0])
    res = merton.price(S, K, T, r, sig, q, right, lam=lam, mu_j=mu_j, delta=dl, greeks=True)
    f = lambda **o: _mixture(o.get("S", S), K, o.get("T", T), o.get("r", r), o.get("sig", sig), q,
                             lam, mu_j, dl, right, n_terms=60)
    hS, hs, hT, hr = 0.05, 1e-4, 1e-5, 1e-5
    ref = dict(
        delta=(f(S=S + hS) - f(S=S - hS)) / (2 * hS),
        gamma=(f(S=S + hS) - 2 * f() + f(S=S - hS)) / hS**2,
        vega=(f(sig=sig + hs) - f(sig=sig - hs)) / (2 * hs),
        theta=-(f(T=T + hT) - f(T=T - hT)) / (2 * hT),
        rho=(f(r=r + hr) - f(r=r - hr)) / (2 * hr),
    )
    assert_close(_px(res), f(), atol=1e-10, label=f"{right} price")
    for g in GREEKS:
        assert_close(getattr(res.greeks, g), ref[g], atol=1e-6, rtol=1e-6, label=f"{right} {g}")


# ---------------------------------------------------------------------------
# Merton defect 5: MS-04 anchor and MS-17 Poisson mixture
# ---------------------------------------------------------------------------

@pytest.mark.replication
def test_ms04_codearmo_anchor():
    """MS-04 (approximate: tutorial parameters inferred): series 14.5006, BS 8.9160, MC in 3 SE."""
    S, K, T, r, sig = 100.0, 100.0, 1.0, 0.02, 0.2
    kw = dict(lam=1.0, mu_j=0.0, delta=0.3)
    ser = merton.price(S, K, T, r, sig, 0.0, "call", **kw).price
    assert_close(ser, 14.5006, atol=1e-3, label="MS-04 series")
    assert_close(_lewis(S, K, T, r, sig, 0.0, 1.0, 0.0, 0.3)[0], ser, atol=1e-9, label="Lewis")
    assert_close(_bs(S, K, T, r, sig)["price"], 8.9160, atol=1e-3, label="MS-04 BS")
    (g,) = independent_seeds(1, base=404)
    sim = merton.price_mc(S, K, T, r, sig, 0.0, "call", **kw, n_paths=200_000, seed=g)
    assert_mc_within(sim.price, sim.stderr, ser, alpha=0.0027, label="MS-04 MC within 3 SE")


@pytest.mark.crossval
def test_ms17_zero_jump_vol_is_poisson_mixture_not_shifted_bs():
    """MS-17: delta = 0, mu_j != 0 is a Poisson mixture of BS prices (10.290), not BS (9.413)."""
    S, T, r, sig, q, lam, mu_j = 100.0, 1.0, 0.03, 0.2, 0.0, 1.0, -0.1
    K = np.array([80.0, 100.0, 120.0])
    mix = _mixture(S, K, T, r, sig, q, lam, mu_j, 0.0)
    got = _px(merton.price(S, K, T, r, sig, q, "call", lam=lam, mu_j=mu_j, delta=0.0))
    assert_close(got, mix, atol=1e-10, label="delta=0 mixture")
    assert_close(got[1], 10.290, atol=1e-3, label="MS-17 ATM value")
    assert got[1] - _bs(S, 100.0, T, r, sig)["price"] > 0.8  # BS(sigma) = 9.413
    # no single BS reproduces it across strikes: the implied vols are not flat
    iv = [_implied_vol(got[i], S, K[i], T, r, q) for i in range(K.size)]
    assert max(iv) - min(iv) > 5e-3
    # continuity in delta -> 0
    tiny = _px(merton.price(S, K, T, r, sig, q, "call", lam=lam, mu_j=mu_j, delta=1e-7))
    assert_close(tiny, got, atol=1e-8, label="delta -> 0 continuity")


# ---------------------------------------------------------------------------
# Monte Carlo defects 6-9
# ---------------------------------------------------------------------------

MS, MR, MQ, MSIG = 100.0, 0.05, 0.02, 0.2


@pytest.mark.crossval
def test_mc_gamma_sd_across_seeds_far_below_old_13pct():
    """Defect 6 (MS-10): CRN gamma with h = 1e-4 S had 13% sd at 200k paths (22% at 50k)."""
    T, K = 1.0, 100.0
    gs = np.array([mc.price(MS, K, T, MR, MSIG, 0.0, "call", n_paths=50_000, seed=g,
                            greeks=True).greeks.gamma for g in independent_seeds(20, base=610)])
    truth = float(_bs(MS, K, T, MR, MSIG)["gamma"])
    rel_sd = float(np.std(gs, ddof=1) / truth)
    assert rel_sd < 0.03, f"gamma relative sd across seeds {rel_sd:.3%} (old code ~22% at 50k)"


def test_mc_greeks_report_stderr_shapes():
    """Defect 7: every Greek reports an SE in diagnostics['greeks_stderr'] (scalar for scalar K)."""
    r1 = mc.price(MS, 100.0, 0.5, MR, MSIG, MQ, "call", n_paths=20_000, seed=1, greeks=True)
    se = r1.diagnostics["greeks_stderr"]
    assert set(se) == set(GREEKS)
    for g in GREEKS:
        assert isinstance(se[g], float) and np.isfinite(se[g]) and se[g] > 0.0
    K = np.array([90.0, 100.0, 110.0])
    r3 = mc.price(MS, K, 0.5, MR, MSIG, MQ, "put", n_paths=20_000, seed=1, greeks=True)
    for g in GREEKS:
        assert np.shape(r3.diagnostics["greeks_stderr"][g]) == K.shape
    plain = mc.price(MS, K, 0.5, MR, MSIG, MQ, n_paths=2000, seed=1)
    assert "greeks_stderr" not in plain.diagnostics


@pytest.mark.crossval
@pytest.mark.parametrize("gamma_method", ["pathwise_lr", "crn_fd"])
def test_mc_greeks_within_reported_se_of_bs(gamma_method):
    """Defect 7: each MC Greek agrees with closed-form BS within a Bonferroni band of its own SE."""
    K = np.array([85.0, 100.0, 115.0])
    T = 0.75
    cells = [(right, g) for right in ("call", "put") for g in independent_seeds(3, base=7070)]
    n_tests = len(cells) * K.size * len(GREEKS)
    for right, g in cells:
        res = mc.price(MS, K, T, MR, MSIG, MQ, right, n_paths=100_000, seed=g, greeks=True,
                       gamma_method=gamma_method)
        ref = _bs(MS, K, T, MR, MSIG, MQ, right)
        se = res.diagnostics["greeks_stderr"]
        for name in GREEKS:
            assert_mc_within(getattr(res.greeks, name), se[name], ref[name], n_tests=n_tests,
                             label=f"{gamma_method} {right} {name}")


_SE_SEEDS, _SE_PATHS = 800, 2000
_SE_CELLS = [(anti, name) for anti in (True, False) for name in GREEKS + ("price",)]


@pytest.mark.crossval
@pytest.mark.parametrize("antithetic", [True, False], ids=["antithetic", "plain"])
def test_mc_reported_greek_se_matches_empirical_sd(antithetic):
    """Defect 7 / r2[3]: reported SEs are calibrated: the sd of each estimate across 800
    independent seeds over the mean reported SE lies in a Bonferroni chi^2 band.

    Under a calibrated SE, (n - 1) sd^2 / SE^2 ~ chi^2(n - 1). With 800 seeds and family-wise
    alpha = 0.01 over the 12 cells (6 quantities x antithetic on/off) the band is about
    [0.917, 1.084]. SEs taken over POOLED antithetic draws instead of pair averages (bug catalog
    #5) scale the SE by 1 / sqrt(1 + rho), rho the antithetic correlation of the per-path sample;
    a pooled-SE mutant of monte_carlo.py measured 0.22 (price, delta), 0.23 (rho), 0.75 (theta)
    and 0.82 (gamma, vega) with these seeds, so the old 24-seed [0.6, 1.6] band let gamma, vega
    and theta through. A true ratio of 0.825 lands inside this band with probability ~5e-6."""
    n = _SE_SEEDS
    alpha = 0.01 / len(_SE_CELLS)
    lo = np.sqrt(chi2.ppf(alpha / 2.0, n - 1) / (n - 1))
    hi = np.sqrt(chi2.ppf(1.0 - alpha / 2.0, n - 1) / (n - 1))
    assert 0.9 < lo < 0.93 and 1.07 < hi < 1.1, (lo, hi)  # power guard against pooled SEs
    runs = [mc.price(MS, 100.0, 0.5, MR, MSIG, MQ, "call", n_paths=_SE_PATHS, seed=g, greeks=True,
                     antithetic=antithetic)
            for g in independent_seeds(n, base=2424 if antithetic else 2425)]
    bad = []
    for name in GREEKS + ("price",):
        if name == "price":
            est = np.array([r.price for r in runs])
            se = np.array([r.stderr for r in runs])
        else:
            est = np.array([getattr(r.greeks, name) for r in runs])
            se = np.array([r.diagnostics["greeks_stderr"][name] for r in runs])
        ratio = np.std(est, ddof=1) / np.mean(se)
        if not lo < ratio < hi:
            bad.append(f"{name} {ratio:.3f}")
    assert not bad, (f"empirical sd / reported SE outside [{lo:.3f}, {hi:.3f}] "
                     f"(antithetic={antithetic}): {', '.join(bad)}")


@pytest.mark.crossval
def test_mc_theta_near_expiry_divides_by_actual_width():
    """Defect 8: at T = 5e-5 the old clipped T leg was divided by 2h: theta -485 vs BS -565."""
    K, T = 100.0, 5e-5
    (g,) = independent_seeds(1, base=808)
    res = mc.price(MS, K, T, 0.03, MSIG, 0.01, "call", n_paths=200_000, seed=g, greeks=True)
    ref = float(_bs(MS, K, T, 0.03, MSIG, 0.01)["theta"])
    assert_close(res.greeks.theta, ref, rtol=0.03, label="MC theta at T=5e-5")
    assert_mc_within(res.greeks.theta, res.diagnostics["greeks_stderr"]["theta"], ref,
                     label="MC theta band")


@pytest.mark.invariant
def test_mc_price_se_scales_as_inverse_sqrt_n():
    """Defect 9: log-log slope of the price SE against n_paths is -0.5 +- 0.05."""
    ns = np.array([12_500, 25_000, 50_000, 100_000, 200_000])
    gens = independent_seeds(ns.size, base=909)
    se = [mc.price(MS, 105.0, 1.0, MR, MSIG, MQ, "call", n_paths=int(n), seed=g).stderr
          for n, g in zip(ns, gens)]
    slope = loglog_slope(ns, se)
    assert abs(slope + 0.5) < 0.05, f"price SE slope {slope:.4f}"


@pytest.mark.crossval
def test_mc_gamma_estimators_agree():
    """Pathwise-LR and CRN finite-difference gammas agree within their combined SE (same seed)."""
    K = np.array([90.0, 100.0, 110.0])
    out = {}
    for meth in ("pathwise_lr", "crn_fd"):
        r = mc.price(MS, K, 0.4, MR, MSIG, MQ, "call", n_paths=100_000, seed=5, greeks=True,
                     gamma_method=meth)
        se = r.diagnostics["greeks_stderr"]["gamma"]
        out[meth] = (np.asarray(r.greeks.gamma), np.asarray(se))
    (a, sa), (b, sb) = out["pathwise_lr"], out["crn_fd"]
    z = np.abs(a - b) / np.sqrt(sa**2 + sb**2)
    assert np.all(z < bonferroni_z(K.size)), f"z = {z}"


@pytest.mark.parametrize("kw,match", [
    (dict(right="straddle"), "right must be 'call' or 'put'"),
    (dict(S=-1.0), "spot S must be >= 0"),
    (dict(K=0.0), "strike K must be > 0"),
    (dict(T=-1.0), "time to expiry T must be >= 0"),
    (dict(sigma=-0.1), "volatility sigma must be >= 0"),
    (dict(n_paths=1), "n_paths must be an integer >= 4"),
    (dict(gamma_method="magic", greeks=True), "gamma_method must be one of"),
])
def test_mc_invalid_inputs_raise(kw, match):
    """Input policy: invalid right/domain/n_paths/gamma_method raise ValueError."""
    args = dict(S=100.0, K=100.0, T=1.0, r=0.02, sigma=0.2, q=0.0, right="call", n_paths=1000,
                seed=1)
    args.update(kw)
    with pytest.raises(ValueError, match=match):
        mc.price(**args)


@pytest.mark.invariant
def test_mc_degenerate_limits_are_finite():
    """sigma = 0 and S = 0 give finite limits: gamma 0, put delta -e^{-qT} at S = 0, SEs finite."""
    K = np.array([95.0, 105.0])
    r0 = mc.price(MS, K, 1.0, MR, 0.0, MQ, "call", n_paths=1000, seed=2, greeks=True)
    F = MS * np.exp(MR - MQ)
    assert_close(_px(r0), np.exp(-MR) * np.maximum(F - K, 0.0), atol=1e-10, label="sigma=0 price")
    assert_close(r0.greeks.gamma, 0.0, atol=1e-15, label="sigma=0 gamma")
    assert_close(r0.greeks.delta, np.exp(-MQ) * (F > K), atol=1e-12, label="sigma=0 delta")
    p0 = mc.price(0.0, K, 1.0, MR, MSIG, MQ, "put", n_paths=1000, seed=2, greeks=True)
    assert_close(_px(p0), K * np.exp(-MR), atol=1e-10, label="S=0 put")
    assert_close(p0.greeks.delta, -np.exp(-MQ), rtol=0.05, label="S=0 put delta")
    assert_close(p0.greeks.rho, -K * np.exp(-MR), rtol=1e-6, label="S=0 put rho")
    for g in GREEKS:
        assert np.all(np.isfinite(p0.diagnostics["greeks_stderr"][g]))


# ---------------------------------------------------------------------------
# Phase-1 review fixes
# ---------------------------------------------------------------------------

@pytest.mark.crossval
@pytest.mark.parametrize("mu_j", [0.4, -0.4], ids=["m_above_1", "m_below_1"])
def test_merton_window_lower_edge_covers_both_legs(mu_j):
    """r2[0] (MS-26): the window's LOWER edge must cover both legs when lam T and lam'T differ.

    lam = 1000, T = 1, delta = .1. mu_j = +.4 gives m = 1.50: the strike leg, Poisson(lam T = 1000),
    sits left of lam'T = 1500. mu_j = -.4 gives m = .675: the spot leg, Poisson(lam'T = 675), sits
    left of lam T = 1000. Review mutants: dropping the strike leg's lower bound priced the m > 1 put
    at 0.21 vs 98.02; dropping the spot leg's priced the m < 1 call at 66.48 vs 100.00."""
    S, T, r, sig, q, lam, dl = 100.0, 1.0, 0.02, 0.2, 0.0, 1000.0, 0.1
    K = np.array([80.0, 100.0, 125.0])
    diags = []
    for right in ("put", "call"):
        ref = _lewis(S, K, T, r, sig, q, lam, mu_j, dl, right)
        res = merton.price(S, K, T, r, sig, q, right, lam=lam, mu_j=mu_j, delta=dl)
        assert_close(_px(res), ref, atol=1e-8, rtol=1e-9, label=f"lam=1000 mu_j={mu_j} {right}")
        diags.append(res.diagnostics)
    m = np.exp(mu_j + 0.5 * dl * dl)
    lows = [max(0, int(np.floor(mu - 10.0 * np.sqrt(mu))) - 20) for mu in (lam * T, lam * m * T)]
    for d in diags:
        assert d["k_window"][0] <= min(lows), (d["k_window"], lows)
        assert "truncation_warning" not in d
        assert min(d["poisson_mass_spot_leg"], d["poisson_mass_strike_leg"]) > 1.0 - 1e-12


# --- NaN propagation (r2[1], r2[2], r7[1], r7[11]) ---------------------------------------------

_NAN_BASE = dict(S=100.0, K=np.array([95.0, 105.0]), T=0.5, r=0.03, sigma=0.2, q=0.01)
_JUMPS = dict(lam=0.5, mu_j=-0.1, delta=0.15)


def _call_engine(engine, a, **extra):
    S, K, T, r, sig, q = (a[k] for k in ("S", "K", "T", "r", "sigma", "q"))
    if engine == "mc_pathwise_lr":
        return mc.price(S, K, T, r, sig, q, "call", n_paths=2000, seed=1, greeks=True)
    if engine == "mc_crn_fd_put_plain":
        return mc.price(S, K, T, r, sig, q, "put", n_paths=2000, seed=1, greeks=True,
                        antithetic=False, gamma_method="crn_fd")
    if engine == "merton":
        return merton.price(S, K, T, r, sig, q, "put", **{**_JUMPS, **extra}, greeks=True)
    if engine == "merton_mc":
        return merton.price_mc(S, K, T, r, sig, q, "call", **{**_JUMPS, **extra}, n_paths=2000,
                               seed=1)
    if engine == "asian_arithmetic":
        return mc.asian_price(S, K, T, r, sig, q, "call", n_fixings=6, n_paths=2000, seed=1)
    if engine == "asian_geometric":
        return mc.asian_price(S, K, T, r, sig, q, "put", average="geometric", n_fixings=6,
                              n_paths=2000, seed=1)
    if engine == "geometric_asian_cf":
        return mc.geometric_asian_closed_form(S, K, T, r, sig, q, "call", 6)
    raise AssertionError(engine)


def _outputs(res) -> dict:
    """Every number a result reports: price, stderr, Greeks and Greek SEs."""
    if not hasattr(res, "price"):
        return {"price": res}
    out = {"price": res.price}
    if res.stderr is not None:
        out["stderr"] = res.stderr
    if res.greeks is not None:
        out.update({g: getattr(res.greeks, g) for g in GREEKS})
    for g, v in res.diagnostics.get("greeks_stderr", {}).items():
        out[f"se_{g}"] = v
    return out


_NAN_ENGINES = ["mc_pathwise_lr", "mc_crn_fd_put_plain", "merton", "merton_mc", "asian_arithmetic",
                "asian_geometric", "geometric_asian_cf"]


@pytest.mark.invariant
@pytest.mark.parametrize("field", ["S", "K", "T", "r", "sigma", "q"])
@pytest.mark.parametrize("engine", _NAN_ENGINES)
def test_nan_input_gives_nan_outputs_in_its_own_cells(engine, field):
    """Input policy (conventions §5, _util/validate.py): a NaN input propagates to NaN price,
    stderr, Greeks and Greek SEs in its own cells, with no exception and no RuntimeWarning.
    Before the fix: MC delta 0.0 for NaN S; NaN-strike MC delta/gamma/vega 0.0 with SE 0; MC with
    NaN T or r raised 'bump stencil collapsed'; merton.price_mc with NaN T raised numpy's
    'lam < 0 or lam is NaN'."""
    a = dict(_NAN_BASE)
    if field == "K":
        a["K"] = np.array([95.0, np.nan])
    else:
        a[field] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _call_engine(engine, a)
    must_nan = np.array([field != "K", True])
    outs = _outputs(res)
    assert len(outs) >= (12 if engine.startswith("mc_") else 1)
    for name, v in outs.items():
        v = np.broadcast_to(np.asarray(v, dtype=float), (2,))
        assert np.all(np.isnan(v[must_nan])), f"{engine}, NaN {field}: {name} = {v}"
        assert np.all(np.isfinite(v[~must_nan])), f"{engine}, NaN {field}: {name} = {v}"
    if field != "K" and engine in ("mc_pathwise_lr", "merton", "merton_mc"):
        assert res.diagnostics.get("error") == "NaN input", res.diagnostics


@pytest.mark.invariant
@pytest.mark.parametrize("field", ["lam", "mu_j", "delta"])
@pytest.mark.parametrize("engine", ["merton", "merton_mc"])
def test_merton_nan_jump_parameter_gives_nan_with_greeks(engine, field):
    """Input policy: a NaN jump parameter gives NaN price (and Greeks) plus diagnostics['error']."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _call_engine(engine, _NAN_BASE, **{field: np.nan})
    for name, v in _outputs(res).items():
        assert np.all(np.isnan(np.asarray(v, dtype=float))), f"{engine} NaN {field}: {name} = {v}"
    assert res.diagnostics.get("error") == "NaN input"


# --- Merton: mean gross jump underflow (r2[4]) -------------------------------------------------

@pytest.mark.crossval
@pytest.mark.parametrize("mu_j", [-746.0, -745.0, -700.0])
def test_merton_mean_jump_underflow_gives_killed_stock_limit(mu_j):
    """r2[4]: m = exp(mu_j + delta^2/2) underflows to 0 for mu_j + delta^2/2 < ~-745, and the k = 0
    term computed 0 * ln(0) = NaN: the price was NaN with no diagnostic (mu_j = -746), and
    mu_j = -745 warned 'overflow encountered in divide'. With m -> 0 a jump sends S to 0, so the
    call pays only if no jump occurs: call = S e^{-qT} N(d1) - K e^{-(r+lam)T} N(d2), i.e.
    Black-Scholes at rate r + lam; the put follows by parity, and so do all Greeks."""
    S, T, r, sig, q, lam, dl = 100.0, 1.0, 0.02, 0.2, 0.01, 1.0, 0.1
    K = np.array([90.0, 100.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = merton.price(S, K, T, r, sig, q, "call", lam=lam, mu_j=mu_j, delta=dl, greeks=True)
        p = merton.price(S, K, T, r, sig, q, "put", lam=lam, mu_j=mu_j, delta=dl, greeks=True)
    ref = _bs(S, K, T, r + lam, sig, q, "call")
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    ref_p = dict(price=ref["price"] - S * dq + K * dr, delta=ref["delta"] - dq, gamma=ref["gamma"],
                 vega=ref["vega"], theta=ref["theta"] - q * S * dq + r * K * dr,
                 rho=ref["rho"] - K * T * dr)
    for res, rf, right in ((c, ref, "call"), (p, ref_p, "put")):
        assert "error" not in res.diagnostics
        assert_close(_px(res), rf["price"], atol=1e-10, rtol=1e-10, label=f"{right} m->0 price")
        for g in GREEKS:
            assert_close(getattr(res.greeks, g), rf[g], atol=1e-6, rtol=1e-6,
                         label=f"{right} m->0 {g}")


def test_merton_log_poisson_pmf_degenerate_means_without_warnings():
    """r2[4]: mu = 0 (lam' T when m underflows) and subnormal mu evaluate without RuntimeWarnings:
    Poisson(0) is a unit mass at k = 0, and a subnormal mean matches scipy's logpmf."""
    k = np.arange(0, 40)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z = merton._log_poisson_pmf(k, 0.0)
        t = merton._log_poisson_pmf(k, 1e-320)
    assert_close(z[0], 0.0, atol=1e-15, label="log P(0; 0)")
    assert np.all(np.isneginf(z[1:]))
    assert_close(t, poisson.logpmf(k, 1e-320), atol=1e-9, rtol=1e-12, label="subnormal mean")


# --- Asian input policy (r7[4]) -----------------------------------------------------------------

def _asian(fn, S=100.0, K=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01, right="call", **kw):
    if fn == "asian_price":
        kw = {"n_fixings": 6, "n_paths": 1000, "seed": 1, **kw}
        return mc.asian_price(S, K, T, r, sigma, q, right, **kw)
    return mc.geometric_asian_closed_form(S, K, T, r, sigma, q, right, **kw)


@pytest.mark.parametrize("bad,match", [
    (dict(S=-1.0), "spot S must be >= 0"),
    (dict(K=0.0), "strike K must be > 0"),
    (dict(K=np.array([90.0, -5.0])), "strike K must be > 0"),
    (dict(T=-0.1), "time to expiry T must be >= 0"),
    (dict(sigma=-0.1), "volatility sigma must be >= 0"),
    (dict(right="cal"), "right must be 'call' or 'put'"),
    (dict(n_fixings=0), "n_fixings must be an integer >= 1"),
    (dict(n_fixings=2.5), "n_fixings must be an integer >= 1"),
])
@pytest.mark.parametrize("fn", ["asian_price", "geometric_asian_closed_form"])
def test_asian_invalid_inputs_raise(fn, bad, match):
    """r7[4]: the Asian pricers apply the lognormal input policy (conventions §5). Before: sigma=-0.1
    priced silently (1.99), K = 0 returned 99.05 with a RuntimeWarning, S, K < 0 and T < 0 NaN."""
    with pytest.raises(ValueError, match=match):
        _asian(fn, **bad)


@pytest.mark.parametrize("kw,match", [
    (dict(n_paths=1, antithetic=False), "n_paths must be an integer >= 2"),
    (dict(n_paths=3), "n_paths must be an integer >= 4"),
    (dict(n_paths=2500.5), "n_paths must be an integer"),
    (dict(average="harmonic"), "average must be 'arithmetic' or 'geometric'"),
])
def test_asian_invalid_controls_raise(kw, match):
    """r7[4]: simulation controls are validated before any path is drawn."""
    with pytest.raises(ValueError, match=match):
        _asian("asian_price", **kw)


@pytest.mark.invariant
@pytest.mark.parametrize("right", ["call", "put"])
def test_asian_degenerate_limits_are_exact_without_warnings(right):
    """r7[4]: T = 0 returns the payoff of the spot fixing (was NaN plus 'invalid value' at the money);
    sigma = 0 and S = 0 return the deterministic averages; no RuntimeWarning anywhere."""
    w = 1.0 if right == "call" else -1.0
    S, r, q, n = 100.0, 0.03, 0.01, 12
    K = np.array([90.0, 100.0, 110.0])
    cases = []
    # T = 0: every fixing is today's spot
    pay0 = np.maximum(w * (S - K), 0.0)
    cases += [("T=0 arithmetic", dict(T=0.0), pay0), ("T=0 geometric", dict(T=0.0), pay0)]
    # sigma = 0: fixings S e^{(r - q) t_i}, t_i = i T / n
    T = 0.5
    t = T * np.arange(1, n + 1) / n
    disc = np.exp(-r * T)
    A, G = S * np.mean(np.exp((r - q) * t)), S * np.exp(np.mean((r - q) * t))
    cases += [("sigma=0 arithmetic", dict(T=T, sigma=0.0), disc * np.maximum(w * (A - K), 0.0)),
              ("sigma=0 geometric", dict(T=T, sigma=0.0), disc * np.maximum(w * (G - K), 0.0))]
    # S = 0: the average is 0
    cases += [("S=0 arithmetic", dict(T=T, S=0.0), disc * np.maximum(-w * K, 0.0)),
              ("S=0 geometric", dict(T=T, S=0.0), disc * np.maximum(-w * K, 0.0))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for label, kw, ref in cases:
            avg = label.split()[-1]
            for cv in (True, False):
                res = _asian("asian_price", K=K, right=right, r=r, q=q, n_fixings=n,
                             average=avg, control_variate=cv, **kw)
                assert_close(_px(res), ref, atol=1e-10, label=f"{right} {label} cv={cv}")
                assert_close(res.stderr, 0.0, atol=1e-12, label=f"{right} {label} SE")
            if avg == "geometric":
                cf = mc.geometric_asian_closed_form(kw.get("S", S), K, kw["T"], r,
                                                    kw.get("sigma", 0.2), q, right, n)
                assert_close(cf, ref, atol=1e-10, label=f"{right} {label} closed form")


# --- MC Greeks at the deterministic limits (r7[6]) ----------------------------------------------

@pytest.mark.invariant
@pytest.mark.parametrize("right", ["call", "put"])
def test_mc_expiry_greeks_equal_closed_form_limits(right):
    """r7[6]: at T = 0 MC returned delta 0 at the strike and theta -805.3 (a forward difference
    across the payoff kink), where BS, the lattices, FDM and Merton return the T -> 0+ limits:
    delta w 1[w(S - K) > 0] (1/2 at S = K), gamma = vega = rho = 0, theta w (qS - rK) 1[...] off
    the strike and NaN at S = K (it diverges). The limits are deterministic: SEs are 0 (NaN where
    the Greek is NaN)."""
    w = 1.0 if right == "call" else -1.0
    S, r, q = 100.0, 0.03, 0.01
    K = np.array([90.0, 100.0, 110.0])
    ind = np.where(K == S, 0.5, (w * (S - K) > 0).astype(float))
    for T in (0.0, 1e-13):
        res = mc.price(S, K, T, r, 0.2, q, right, n_paths=1000, seed=1, greeks=True)
        assert_close(_px(res), np.maximum(w * (S - K), 0.0), atol=1e-12, label=f"T={T} payoff")
        assert_close(res.stderr, 0.0, atol=1e-15, label=f"T={T} price SE")
        assert_close(res.greeks.delta, w * ind, atol=1e-12, label=f"T={T} delta")
        for g in ("vega", "rho"):
            assert_close(getattr(res.greeks, g), 0.0, atol=1e-12, label=f"T={T} {g}")
        gm = np.asarray(res.greeks.gamma)   # Phase 2 R2: NaN at the Dirac cell S = K (was 0)
        assert_close(gm[K != S], 0.0, atol=1e-12, label=f"T={T} gamma")
        assert np.all(np.isnan(gm[K == S]))
        th = np.asarray(res.greeks.theta)
        off = K != S
        assert_close(th[off], (w * (q * S - r * K) * ind)[off], atol=1e-10, label=f"T={T} theta")
        assert np.all(np.isnan(th[~off]))
        se = res.diagnostics["greeks_stderr"]
        for g in GREEKS:
            v, s_ = np.asarray(getattr(res.greeks, g)), np.asarray(se[g])
            assert np.array_equal(np.isnan(s_), np.isnan(v)), (g, v, s_)
            assert_close(s_[~np.isnan(v)], 0.0, atol=1e-15, label=f"T={T} SE {g}")


@pytest.mark.invariant
@pytest.mark.parametrize("right", ["call", "put"])
def test_mc_zero_vol_forward_kink_greeks_equal_closed_form_limits(right):
    """r7[6]: at sigma = 0 with S e^{-qT} = K e^{-rT} (r = q, S = K) MC delta was 0 (the ITM
    indicator is 0 at equality); the sigma -> 0+ limits are delta w e^{-qT}/2, theta 0,
    rho w K T e^{-rT}/2, vega S e^{-qT} sqrt(T) phi(0), gamma 0 (black_scholes module docstring)."""
    w = 1.0 if right == "call" else -1.0
    S, T, r, q = 100.0, 0.5, 0.02, 0.02
    res = mc.price(S, 100.0, T, r, 0.0, q, right, n_paths=1000, seed=1, greeks=True)
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    assert_close(res.price, 0.0, atol=1e-12, label="kink price")
    assert_close(res.greeks.delta, 0.5 * w * dq, atol=1e-12, label="kink delta")
    assert np.isnan(res.greeks.gamma)   # Phase 2 R2: Dirac gamma at the forward kink is NaN (was 0)
    assert_close(res.greeks.theta, 0.0, atol=1e-10, label="kink theta")
    assert_close(res.greeks.rho, 0.5 * w * 100.0 * T * dr, atol=1e-10, label="kink rho")
    assert_close(res.greeks.vega, S * dq * np.sqrt(T) * norm.pdf(0.0), atol=1e-10,
                 label="kink vega")


# --- strike-only engines reject array market inputs (r7[9]) -------------------------------------

_STRIKE_ONLY = {
    "mc.price": lambda **a: mc.price(**a, n_paths=1000, seed=1),
    "mc.asian_price": lambda **a: mc.asian_price(**a, n_fixings=4, n_paths=1000, seed=1),
    "mc.geometric_asian_closed_form": lambda **a: mc.geometric_asian_closed_form(**a),
    "merton.price": lambda **a: merton.price(**a, **_JUMPS),
    "merton.price_mc": lambda **a: merton.price_mc(**a, **_JUMPS, n_paths=1000, seed=1),
}


@pytest.mark.parametrize("shape", ["two_elements", "one_element"])
@pytest.mark.parametrize("field", ["S", "T", "r", "sigma", "q"])
@pytest.mark.parametrize("engine", list(_STRIKE_ONLY))
def test_strike_only_engines_reject_array_market_inputs(engine, field, shape):
    """r7[9]: these engines vectorize over K only. An array S, T, r, sigma or q crashed with a raw
    TypeError ('only 0-dimensional arrays can be converted', numpy 2) or, for one element, priced
    with a DeprecationWarning on numpy 1.26; it now raises one clean ValueError."""
    a = dict(_NAN_BASE)
    a[field] = np.full(2 if shape == "two_elements" else 1, a[field])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=rf"{field} must be a scalar.*vectorized over K only"):
            _STRIKE_ONLY[engine](**a)


@pytest.mark.parametrize("field", ["lam", "mu_j", "delta"])
def test_merton_rejects_array_jump_parameters(field):
    """r7[9]: jump parameters are scalars too."""
    kw = {**_JUMPS, field: np.array([_JUMPS[field]] * 2)}
    with pytest.raises(ValueError, match=rf"{field} must be a scalar"):
        merton.price(100.0, 100.0, 0.5, 0.03, 0.2, 0.01, "call", **kw)


def test_strike_only_engines_accept_numpy_scalars():
    """r7[9] guard: 0-d arrays and numpy scalars are scalars."""
    a = dict(S=np.float64(100.0), K=np.array([95.0, 105.0]), T=np.array(0.5), r=np.float32(0.03),
             sigma=0.2, q=np.array(0.01))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for engine, f in _STRIKE_ONLY.items():
            assert np.shape(_outputs(f(**a))["price"]) == (2,), engine


# --- theta step (MS-27) -------------------------------------------------------------------------

@pytest.mark.parametrize("T", [1e-6, 5e-5, 1e-3, 0.02, 0.5, 2.0])
def test_theta_step_is_at_most_one_percent_of_T(T):
    """MS-27 (refining MS-23): a theta step of T/2 leaves a ~3.4% bias on ATM theta; both engines
    keep the half-step h_T <= 0.01 T for T > 0 and report the step taken."""
    r_mc = mc.price(100.0, 100.0, T, 0.03, 0.2, 0.01, "call", n_paths=1000, seed=1, greeks=True)
    r_me = merton.price(100.0, 100.0, T, 0.03, 0.2, 0.01, "call", **_JUMPS, greeks=True)
    for name, res in (("monte_carlo", r_mc), ("merton", r_me)):
        h = res.diagnostics["theta_h_T"]
        assert 0.0 < h <= 0.01 * T * (1.0 + 1e-12), f"{name}: h_T = {h!r} at T = {T}"


@pytest.mark.parametrize("engine", ["merton", "merton_mc"])
def test_merton_mean_jump_overflow_returns_nan_with_error(engine):
    """r7[11] (consistency of price_mc with price): m = exp(mu_j + delta^2/2) overflows for
    mu_j > ~709.8, so lam'T and the drift compensator lam (m - 1) are infinite. The series already
    returned NaN plus diagnostics['error'] (but warned 'overflow encountered in exp'); price_mc
    returned a plausible number (call 0, put K e^{-rT}: every S_T was 0). Both now return NaN plus
    an error, without a RuntimeWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _call_engine(engine, _NAN_BASE, mu_j=710.0)
    for name, v in _outputs(res).items():
        assert np.all(np.isnan(np.asarray(v, dtype=float))), f"{engine}: {name} = {v}"
    assert "non-finite" in res.diagnostics.get("error", ""), res.diagnostics
