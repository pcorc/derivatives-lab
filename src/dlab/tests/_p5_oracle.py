"""Independent golden oracle for the Phase 5 tests (contract §1.4; gate G0).

Purpose
    Every golden value of Phase 5 (model-free variance strips, variance-swap contract math, hedging
    accumulators, the path-engine targets, the Merton (1973) closed forms and lattices, the
    Black-Scholes (1973) corporate liabilities and warrants) comes from this module,
    ``dlab.tests._p3_oracle``, ``dlab.tests._p4_oracle``, the repo's Lewis oracle
    ``dlab.tests.oracles.heston_lewis`` or in-test scipy; never from the code under test and never
    from the engine an adapter wraps. It is a plain textbook transcription on numpy / scipy, ported
    from the Phase 5 design scripts (contract Appendix B) and written separately from ``dlab``:
    own BSM on ``scipy.special.ndtr``, own CBOE strip, own Merton (1976) Poisson series, own
    lattices (CRR with boundary capture, escrowed dividends, time-dependent rate, strike schedule),
    own Kim (1990) integral-equation boundary. The only ``dlab`` import is the Lewis integrator of
    ``dlab.tests.oracles.heston_lewis`` (itself an oracle). Validated in
    ``tests/infra/test_p5_oracle.py``.

Sections and equations (w = +1 call, -1 put; b = r - q; continuous r, q; T in ACT/365F years)
    A. BSM and strips
        bs          V = w [S e^{-qT} N(w d1) - K e^{-rT} N(w d2)]; sigma sqrt T <= 0 gives the
                    discounted forward intrinsic max(w (S e^{-qT} - K e^{-rT}), 0)
        black       V = DF w [F N(w d1) - K N(w d2)] (forward F, discount factor DF)
        strip       CBOE discrete strip: K0 = largest K <= F; Q = put below K0, call above,
                    (C + P)/2 at K0; dK central inside, one-sided full gaps at both ends;
                    sigma^2 = sum (2/T) dK Q / (K^2 DF) - (1/T)(F/K0 - 1)^2
        log_contract_quad   (2/(T DF)) [int_0^F P/K^2 dK + int_F^inf C/K^2 dK] by quad
        merton_series       sum_k Poisson(k; lam' T) BS(S, K, T, r_k, sigma_k, q), lam' = lam m,
                    m = e^{mu_J + delta^2/2}, sigma_k^2 = sigma^2 + k delta^2/T,
                    r_k = r - lam (m - 1) + k ln(m)/T
        heston_lewis        Lewis (2001) call via ``heston_call_lewis``; put by parity (ERRATA
                    VS-10 hazard: parity puts at small K amplify call-price error by 1/K^2)
    B. Variance-swap contract math (contract units: vol pts = 100 x decimal vol, var pts = 1e4 x
       decimal variance)
        realized    sigma_R^2 = 1e4 (A / N) sum ln(S_i/S_{i-1})^2, N = N_exp (or the count);
                    ln(S_i/S_{i-1}) = log1p((S_i - S_{i-1})/S_{i-1}) (no log-difference cancellation)
        notional    N_var = N_vega / (2 K); payoff N_var (sigma_R^2 - K^2); tangent
                    N_vega (sigma_R - K); cap (c K)^2 var pts
        mtm         V_t = N_var DF [w sigma^2_{0,t} + (1 - w) K^2_{t,T} - K^2], w = n_t / N_exp
        basis       K^2 = 1e4 sigma^2_MF tau_cal A / N_rem (VS-04, VS-12)
        vega        dV/dK_{t,T} = 2 K_{t,T} N_var (1 - w) DF per vol pt (raw: x 100)
    C. MFIV error split (flat or smile sigma(K))
        truncation = (covered-cell quad) - (full quad) <= 0; discretization = strip - covered-cell
        quad; covered cells end at K_0 - dK_0/2 and K_n + dK_n/2; edge-consistent Richardson
        estimate [(s2_2h - extra) - s2_h]/3 on the odd sub-grid (contract §3.2); flat-edge-vol
        truncation estimate -(2/(T DF)) [int_0^{K_lo} P(sigma_lo)/K^2 + int_{K_hi}^inf C(sigma_hi)/K^2]
    D. Hedging
        E^P[Gamma_I(S_t, tau) S_t^2] = e^{-q tau} S0 e^{(mu - s_r^2/2) t}
            exp((b^2 - 2 alpha beta b - alpha^2)/(2(1 + beta^2))) / (a sqrt(2 pi (1 + beta^2))),
            a = s_I sqrt tau, b = s_r sqrt t, beta = b/a,
            alpha = [ln(S0/K) + (mu - s_r^2/2) t + (r - q + s_I^2/2) tau]/a   (ERRATA VS-15 clar.)
        E[acc] = sum_i e^{r(T - t_{i+1})} (N/2) E[Gamma S^2](t_i) (e^{(2mu + s_r^2)dt} - 2 e^{mu dt}
            + 1 - s_I^2 dt); continuous (N/2) int_0^T e^{r(T-t)} E[Gamma S^2](t) (s_r^2 - s_I^2) dt
        log-contract error per step e = 2(e^x - 1 - x) - x^2, x ~ N(m, s^2), exact moments by
            Gauss-Hermite quadrature (steps iid)
        Derman-Kamal sd ~ sqrt(pi/4) sigma vega_BS / sqrt(n) [H]
        delta_hedge_ledger: long N options, short Delta shares, cash at r, dividends q on the
            short stock paid in kind and bought back at the step-end price (exactly
            self-financing: E^Q[P&L] = 0 at mu = r - q, sigma_r = sigma_I), rebalanced at
            t_1 .. t_{n-1}; P&L future value at T (or x e^{-rT})
    E. Paths
        bridge crossing p = exp(-2 y0 y1 / (sigma^2 dt)) (1 if y0 <= 0 or y1 <= 0; 0 at sigma = 0);
        Reiner-Rubinstein down-and-out call (H <= K, continuous); BGK shift H e^{-0.5826 sigma
        sqrt dt} [H]; ABM touch probability; GBM / Merton discrete-RV targets and log cumulants
    F. Merton (1973)
        Eq. 38 / 40 generalized BSM: x = S c / (K DF), d1 = ln x / sqrt(T_eff) + sqrt(T_eff)/2,
            C = S c N(d1) - K DF N(d2); y = [x erfc(h1) - erfc(h2)]/2, C = K DF y (carry 1)
        Eq. 52 perpetual put: gamma = 2r/sigma^2, C* = gamma K/(1 + gamma),
            G = (K - C*)(S/C*)^{-gamma} for S > C*, K - S below
        [X] perpetual put with q: the negative root g of s^2 g^2/2 + (r - q - s^2/2) g - r = 0,
            S* = K g/(g - 1), V = (K - S*)(S/S*)^g
        Eq. 46 perpetual call, constant dollar dividend d: W = S Q(gamma+1, x) - (d/r) Q(gamma, x),
            x = 2d/(sigma^2 S), Q the regularized upper incomplete gamma (gammaincc only; ERRATA
            ME-01, ME-12); reference by the positive integrand
            W = (d/r) x^gamma e^{-x} U(2, gamma+2, x)/Gamma(gamma),
            U(2, gamma+2, x) = int_0^inf e^{-xt} t (1+t)^{gamma-1} dt
        Eq. 55 down-and-out call, barrier B(tau) = b K e^{-eta tau}, q = 0 (erfc form; image form
            BS(S) - (S/B)^{1 - dbar} BS(B^2/S), dbar = 2(r - eta)/sigma^2); b = 0 is the vanilla
        Eq. 57 perpetual: f = S - b K (S/(bK))^{-gamma}
        Eq. 62 callable warrant: F = K_c S/(K_c + E) for S <= S_bar = K_c + E, else S - E (ME-05)
        crr: American CRR with boundary capture (contract §7.4: ME-26 gate first; exercised iff
            intrinsic > 0 and intrinsic > continuation + 64 eps max(K, S_node))
        crr_escrow: contract §7.3 conventions (t_i = i dt; remaining dividends have ex-date
            > t_i + 1e-15; S~ = S - sum D e^{-r t_pay} over ex-dates in (0, T])
        kim_boundary: Kim (1990) integral equation by the trapezoid rule
        bachelier, cancellation-free call tail (quad of K expm1(.) phi)
        basket_call_2: two-asset GBM basket call, Black call in asset 2 given asset 1's factor,
            quad over that factor (B15, Theorem 7)
    G. Black-Scholes (1973)
        structural: E = BS_call(V, F); discount = BS_put(V, F); D = F e^{-rT} N(d2) + V N(-d1);
            spread = -log1p(-discount/(F e^{-rT}))/T when discount <= F e^{-rT}/2, else
            -ln(D/(F e^{-rT}))/T (ERRATA BS-15, BS-25)
        warrants: W = lam BS(S + (m/n) W, K), lam = n/(n + m) by brentq on [0, S]; observed-equity
            closed form W = BS(A/(n + m), lam K) (ERRATA BS-01, BS-02, BS-13, BS-18, BS-22)
        hedging illustration (contract §10, C8; ERRATA BS-24): equity S - 2C; instantaneous
            dS - 2[C(S + dS) - C(S)]; one-sd moves +-sigma S sqrt dt revalued at T - dt, minus
            the financing (S - 2C)(e^{r dt} - 1)

Units
    Prices, strikes, spots, firm value, debt face: currency. Rates, vols, variances: decimal
    annualized; T in years. Variance-swap contract quantities: vol pts / var pts (section B only).

Constants
    ``GOLDENS`` maps every contract Appendix A id to its values, provenance label (R-exact,
    Corrected, Derived, MC, Measured, [H]) and ERRATA ids. Closed-form and lattice values were
    computed once with this module (full precision); MC and Measured values are documentation,
    never asserted as exact. ``tests/infra/test_p5_oracle.py`` recomputes the closed-form ones.

Sources: Phase 5 interface contract §1.4, §0.4, Appendix A, Appendix B; SPEC_variance_swaps;
    SPEC_MERTON_1973_RATIONAL_OPTION_PRICING; SPEC_black_scholes_1973 (v1 + v2);
    SPEC_heston_pq_box_rates §6 A7; ERRATA VS-02, VS-03, VS-04, VS-09, VS-10, VS-11, VS-12, VS-14,
    VS-15, VS-17, VS-18, HP-09, HP-20, ME-01, ME-02, ME-03, ME-04, ME-05, ME-06, ME-07, ME-08,
    ME-10, ME-12, ME-13, ME-19, ME-20, ME-22, ME-25, ME-26, MS-03, MS-04, MS-17, MS-26, BS-01,
    BS-02, BS-06, BS-07, BS-12, BS-13, BS-15, BS-18, BS-22, BS-24, BS-25.

Limitations
    Scalar or lightly vectorized and slow by design (a test oracle, not a pricer). The lattices are
    O(n^2) Python-loop rollbacks; ``kim_boundary`` is O(N^2) with one brentq per step (N = 1000 is
    about 0.6 s). ``bs`` loses relative accuracy in far tails (use ``call_tail_reference``).
    ``heston_lewis`` puts come from parity. ``crr`` node values use exp(k sigma sqrt dt), which
    overflows to inf for k sigma sqrt dt > ~709 (only call payoffs at the extreme top nodes of very
    long trees; puts are unaffected). The BGK shift is a [H] approximation (beta = 0.5826).
    ``expected_accumulator`` forms the per-step factor e^{(2mu + s_r^2)dt} - 2 e^{mu dt} + 1 - s_I^2 dt
    with ``exp``, not ``expm1``: at s_r = s_I the factor is ~1.8e-8 and carries ~1e-8 relative error
    (~5e-13 absolute in the contract §5.2 market), so comparisons there need an absolute floor.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, optimize, stats
from scipy.special import erfc, gammaincc, gammaln, ndtr, roots_hermitenorm

from dlab.tests.oracles.heston_lewis import heston_call_lewis

__all__ = [
    # A. BSM and strips
    "bs", "bs_delta", "bs_gamma", "bs_vega", "bs_iv", "black", "strip", "strip_parts", "bs_strip",
    "legacy_k0_fallback_strip", "log_contract_quad", "merton_series", "merton_strip_variance",
    "heston_lewis", "heston_expected_variance",
    # B. contract math
    "VAR_PTS", "VOL_PTS", "SESSIONS", "log_returns", "realized_variance_pts", "realized_accrual_pts",
    "notional_variance", "swap_payoff", "swap_tangent", "capped_payoff", "mtm_value",
    "basis_fair_strike_pts", "swap_vega_per_vol_pt",
    # C. MFIV diagnostics
    "mfiv_error_split", "richardson_discretization", "flat_edge_truncation",
    # D. hedging
    "E_gamma_S2", "E_gamma_S2_quad", "expected_accumulator", "expected_accumulator_quad",
    "continuous_accumulator", "log_contract_rms", "derman_kamal", "delta_hedge_ledger",
    # E. paths
    "bridge_cross_prob", "doc_reiner_rubinstein", "BGK_BETA", "doc_bgk", "abm_touch_prob_up",
    "gbm_moments", "gbm_discrete_rv", "merton_discrete_rv", "merton_log_cumulants",
    # F. Merton (1973)
    "gen_bsm", "gen_bsm_erfc", "gen_bsm_greeks", "curve_df_loglinear", "piecewise_total_variance",
    "perpetual_put", "perpetual_put_boundary", "perpetual_put_greeks", "perpetual_put_q",
    "perpetual_put_q_greeks", "eq46_call", "eq46_greeks", "eq46_reference", "eq46_bvp",
    "eq55_down_and_out", "eq55_image", "eq57_perpetual_doc", "eq62_callable_warrant", "crr",
    "crr_escrow", "crr_time_dependent_rate", "crr_strike_schedule", "kim_boundary", "kim_price",
    "bachelier", "call_tail_reference", "basket_call_2",
    # G. Black-Scholes (1973)
    "structural", "warrant_brentq", "warrant_from_equity", "bs73_illustration",
    # constants
    "Golden", "GOLDENS", "G11", "HEDGE_CASES",
]

_EPS = float(np.finfo(float).eps)
_SQ2PI = math.sqrt(2.0 * math.pi)
_phi = stats.norm.pdf


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(d))


def _w(right: Any) -> float:
    if right in ("call", "c", 1, 1.0):
        return 1.0
    if right in ("put", "p", -1, -1.0):
        return -1.0
    raise ValueError(f"right must be 'call' or 'put', got {right!r}")


def _out(x: np.ndarray, *args) -> Any:
    """Python float when every input is 0-d, else the array."""
    if all(np.ndim(a) == 0 for a in args):
        return float(np.asarray(x).reshape(()))
    return x


# ============================================================================================= #
# A. BSM and strips
# ============================================================================================= #
def _d12(S, K, T, r, sigma, q):
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / v + 0.5 * v
    return d1, d1 - v, v


def bs(S, K, T, r, sigma, q=0.0, right="call"):
    """Black-Scholes-Merton European price (vectorized; floats for scalar inputs)."""
    w = _w(right)
    args = (S, K, T, r, sigma, q)
    S_, K_, T_, r_, s_, q_ = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in args))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d1, d2, v = _d12(S_, K_, T_, r_, s_, q_)
        dq, dr = np.exp(-q_ * T_), np.exp(-r_ * T_)
        val = w * (S_ * dq * ndtr(w * d1) - K_ * dr * ndtr(w * d2))
        flat = ~(v > 0.0)
        if np.any(flat):
            val = np.where(flat, np.maximum(w * (S_ * dq - K_ * dr), 0.0), val)
    return _out(val, *args)


def bs_delta(S, K, T, r, sigma, q=0.0, right="call"):
    w = _w(right)
    d1, _, _ = _d12(np.asarray(S, float), K, T, r, sigma, q)
    return _out(w * np.exp(-q * np.asarray(T, float)) * ndtr(w * d1), S, K, T, r, sigma, q)


def bs_gamma(S, K, T, r, sigma, q=0.0):
    S = np.asarray(S, float)
    d1, _, v = _d12(S, K, T, r, sigma, q)
    return _out(np.exp(-q * np.asarray(T, float)) * _phi(d1) / (S * v), S, K, T, r, sigma, q)


def bs_vega(S, K, T, r, sigma, q=0.0):
    """dV/dsigma per 1.00 of sigma (call = put)."""
    S = np.asarray(S, float)
    d1, _, _ = _d12(S, K, T, r, sigma, q)
    T_ = np.asarray(T, float)
    return _out(S * np.exp(-q * T_) * _phi(d1) * np.sqrt(T_), S, K, T, r, sigma, q)


def bs_iv(price, S, K, T, r, q=0.0, right="call", *, lo=1e-9, hi=10.0) -> float:
    """Black-Scholes implied vol by brentq on [lo, hi] (scalar)."""
    return optimize.brentq(lambda s: bs(S, K, T, r, s, q, right) - price, lo, hi,
                           xtol=1e-15, rtol=4 * _EPS, maxiter=500)


def black(F, K, T, DF, sigma, right="call"):
    """Black (1976) price on forward F with discount factor DF."""
    w = _w(right)
    F_, K_ = np.asarray(F, float), np.asarray(K, float)
    v = sigma * math.sqrt(T)
    with np.errstate(divide="ignore"):
        d1 = np.log(F_ / K_) / v + 0.5 * v
    return _out(DF * w * (F_ * ndtr(w * d1) - K_ * ndtr(w * (d1 - v))), F, K)


def strip_parts(K, C, P, F, T, *, DF) -> dict[str, Any]:
    """CBOE strip with every intermediate: var, K0, i0, Q, dK, contributions, atm."""
    K = np.asarray(K, float)
    C = np.asarray(C, float)
    P = np.asarray(P, float)
    below = np.flatnonzero(K <= F)
    if below.size == 0:
        raise ValueError("no strike <= F")
    i0 = int(below[-1])
    K0 = float(K[i0])
    Q = np.where(K < K0, P, np.where(K > K0, C, 0.5 * (C + P)))
    dK = np.empty_like(K)
    dK[1:-1] = 0.5 * (K[2:] - K[:-2])
    dK[0] = K[1] - K[0]
    dK[-1] = K[-1] - K[-2]
    contrib = (2.0 / T) * dK * Q / (K**2 * DF)
    atm = (1.0 / T) * (F / K0 - 1.0) ** 2
    return {"var": float(contrib.sum() - atm), "K0": K0, "i0": i0, "Q": Q, "dK": dK,
            "contributions": contrib, "atm": float(atm)}


def strip(K, C, P, F, T, r=None, *, DF=None):
    """CBOE discrete strip -> (variance, K0, contributions, atm_correction). DF = e^{-rT} unless
    given."""
    if DF is None:
        if r is None:
            raise ValueError("strip needs r or DF")
        DF = math.exp(-r * T)
    p = strip_parts(K, C, P, F, T, DF=DF)
    return p["var"], p["K0"], p["contributions"], p["atm"]


def bs_strip(K, S, T, r, q, sigma):
    """``strip`` on BS calls and puts (flat sigma, or a callable sigma(K))."""
    K = np.asarray(K, float)
    s = np.array([sigma(k) for k in K]) if callable(sigma) else sigma
    F = S * math.exp((r - q) * T)
    return strip(K, bs(S, K, T, r, s, q, "call"), bs(S, K, T, r, s, q, "put"), F, T, r)


def legacy_k0_fallback_strip(K, C, P, F, T, r) -> float:
    """The pre-Phase-5 ``measures.model_free_implied_variance`` defect (ERRATA HP-09 clarification,
    contract G19): with no strike <= F it used K0 = K[0] silently. Reproduced here for the record
    only (Measured defect, never a golden for correct code)."""
    K = np.asarray(K, float)
    C = np.asarray(C, float)
    P = np.asarray(P, float)
    below = np.flatnonzero(K <= F)
    K0 = K[below[-1]] if below.size else K[0]
    Q = np.where(K < K0, P, np.where(K > K0, C, 0.5 * (C + P)))
    dK = np.empty_like(K)
    dK[1:-1] = 0.5 * (K[2:] - K[:-2])
    dK[0] = K[1] - K[0]
    dK[-1] = K[-1] - K[-2]
    return float((2.0 / T) * math.exp(r * T) * np.sum(dK / K**2 * Q) - (1.0 / T) * (F / K0 - 1.0) ** 2)


def log_contract_quad(otm_fn: Callable[[float], float], F, T, r=None, *, DF=None, lo=0.0,
                      hi=math.inf) -> float:
    """(2/(T DF)) [int_lo^F otm/K^2 + int_F^hi otm/K^2] by adaptive quad (otm_fn returns the OTM
    price: the put below F, the call above)."""
    if DF is None:
        DF = math.exp(-r * T)
    f = lambda k: otm_fn(k) / (k * k)  # noqa: E731
    a = integrate.quad(f, max(lo, 1e-12), F, limit=500, epsabs=1e-14, epsrel=1e-12)[0] if lo < F else 0.0
    b = integrate.quad(f, max(lo, F), hi, limit=500, epsabs=1e-14, epsrel=1e-12)[0] if hi > F else 0.0
    return 2.0 / (T * DF) * (a + b)


def merton_series(S, K, T, r, sigma, q, lam, mu_j, delta, right="call", *, kmax=None):
    """Merton (1976) jump-diffusion price by the Poisson series (vectorized over S, K)."""
    m = math.exp(mu_j + 0.5 * delta * delta)
    lamp = lam * m
    if kmax is None:
        kmax = int(lamp * T + 12.0 * math.sqrt(lamp * T + 1.0) + 60)
    ks = np.arange(kmax + 1)
    wts = stats.poisson.pmf(ks, lamp * T)
    out = 0.0
    for k, wk in zip(ks, wts):
        sk = math.sqrt(sigma * sigma + k * delta * delta / T)
        rk = r - lam * (m - 1.0) + k * math.log(m) / T
        out = out + wk * np.asarray(bs(S, K, T, rk, sk, q, right))
    return _out(np.asarray(out), S, K)


def merton_strip_variance(sigma, lam, mu_j, delta) -> float:
    """Merton Q model-free strip variance sigma^2 + 2 lam (m - 1 - mu_J) (ERRATA VS-09)."""
    m = math.exp(mu_j + 0.5 * delta * delta)
    return sigma**2 + 2.0 * lam * (m - 1.0 - mu_j)


def heston_lewis(S, K, T, r, q, kappa, theta, xi, rho, v0, right="call"):
    """Heston price via the repo Lewis oracle (call; vectorized over K: pass the whole strike
    array in one call); the put by parity (VS-10 hazard)."""
    Ka = np.asarray(K, float)
    c = np.asarray(heston_call_lewis(S, Ka, T, r, q, kappa, theta, xi, rho, v0), float).reshape(Ka.shape)
    if _w(right) < 0:
        c = c - S * math.exp(-q * T) + Ka * math.exp(-r * T)
    return _out(c, K)


def heston_expected_variance(T, kappa, theta, v0) -> float:
    """E^Q[(1/T) int_0^T v dt] = theta + (v0 - theta)(1 - e^{-kappa T})/(kappa T)."""
    return theta + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / (kappa * T)


# ============================================================================================= #
# B. variance-swap contract math (the oracle keeps its own unit constants; it never imports dlab)
# ============================================================================================= #
VAR_PTS = 1e4      # var pts per 1.00 decimal variance
VOL_PTS = 100.0    # vol pts per 1.00 decimal vol
SESSIONS = 252.0   # A, sessions per year


def log_returns(prices) -> np.ndarray:
    """ln(S_i/S_{i-1}) as log1p of the relative change: the log difference ln S_i - ln S_{i-1}
    cancels (about 1e-13 relative on daily moves; review R5-10)."""
    p = np.asarray(prices, float)
    return np.log1p(np.diff(p) / p[:-1])


def realized_variance_pts(prices, *, A=SESSIONS, n_expected=None) -> float:
    """sigma_R^2 = 1e4 (A/N) sum r_i^2 in var pts; N = n_expected, else the return count."""
    rr = log_returns(prices)
    n = rr.size if n_expected is None else n_expected
    return float(VAR_PTS * A / n * np.sum(rr * rr))


def realized_accrual_pts(prices, *, A=SESSIONS, n_expected=None) -> np.ndarray:
    """Per-return contributions 1e4 (A/N) r_i^2 (var pts)."""
    rr = log_returns(prices)
    n = rr.size if n_expected is None else n_expected
    return VAR_PTS * A / n * rr * rr


def notional_variance(notional_vega, strike_vol_pts) -> float:
    return notional_vega / (2.0 * strike_vol_pts)


def swap_payoff(notional_var, sigma_R_vol_pts, strike_vol_pts):
    return notional_var * (np.asarray(sigma_R_vol_pts, float) ** 2 - strike_vol_pts**2)


def swap_tangent(notional_vega, sigma_R_vol_pts, strike_vol_pts):
    return notional_vega * (np.asarray(sigma_R_vol_pts, float) - strike_vol_pts)


def capped_payoff(notional_var, sigma_R_vol_pts, strike_vol_pts, cap_multiple=2.5):
    cap = (cap_multiple * strike_vol_pts) ** 2
    return notional_var * (np.minimum(np.asarray(sigma_R_vol_pts, float) ** 2, cap) - strike_vol_pts**2)


def mtm_value(*, notional_var, sigma2_elapsed, K2_remaining, K2, w, DF=1.0) -> float:
    """V_t = N_var DF [w sigma^2_{0,t} + (1 - w) K^2_{t,T} - K^2] (var pts in, currency out)."""
    return notional_var * DF * (w * sigma2_elapsed + (1.0 - w) * K2_remaining - K2)


def basis_fair_strike_pts(sigma2_strip, tau_cal, n_remaining, *, A=SESSIONS) -> float:
    """Fair strike on the realized basis: 1e4 sigma^2_MF tau_cal A / N_rem (VS-04, VS-12)."""
    return VAR_PTS * sigma2_strip * tau_cal * A / n_remaining


def swap_vega_per_vol_pt(notional_var, K_remaining_vol_pts, w, DF=1.0) -> float:
    """dV/dK_{t,T} per vol pt = 2 K_{t,T} N_var (1 - w) DF (raw per 1.00 decimal vol: x 100)."""
    return 2.0 * K_remaining_vol_pts * notional_var * (1.0 - w) * DF


# ============================================================================================= #
# C. MFIV error split, Richardson and flat-edge truncation estimates
# ============================================================================================= #
def _otm_fn(S, T, r, q, sigfun):
    F = S * math.exp((r - q) * T)

    def f(k):
        s = sigfun(k)
        return bs(S, k, T, r, s, q, "put") if k < F else bs(S, k, T, r, s, q, "call")
    return f


def _quad_otm(otm, a, b, F):
    tot = 0.0
    if a < F:
        tot += integrate.quad(lambda k: otm(k) / k**2, max(a, 1e-9), min(b, F), limit=800,
                              epsabs=1e-15)[0]
    if b > F:
        tot += integrate.quad(lambda k: otm(k) / k**2, max(a, F), b, limit=800, epsabs=1e-15)[0]
    return tot


def mfiv_error_split(K, S, T, r, q, sigma) -> dict[str, float]:
    """True error split of the CBOE strip for BS prices with flat sigma or a callable sigma(K):
    full (quad over (0, inf)), cells (quad over the covered cells), truncation = cells - full
    (<= 0), discretization = strip - cells; strip - full = truncation + discretization."""
    K = np.asarray(K, float)
    sigfun = sigma if callable(sigma) else (lambda k: sigma)
    F = S * math.exp((r - q) * T)
    v = bs_strip(K, S, T, r, q, sigfun)[0]
    otm = _otm_fn(S, T, r, q, sigfun)
    g = 2.0 * math.exp(r * T) / T
    full = g * _quad_otm(otm, 1e-9, math.inf, F)
    lo_e = K[0] - 0.5 * (K[1] - K[0])
    hi_e = K[-1] + 0.5 * (K[-1] - K[-2])
    cells = g * _quad_otm(otm, lo_e, hi_e, F)
    return {"strip": v, "full": full, "cells": cells, "truncation": cells - full,
            "discretization": v - cells}


def _subgrid(K, F):
    """Contract §3.2: Ko = K for odd length; even length drops the last strike if F <= K[-2],
    else the first."""
    if K.size % 2:
        return K
    return K[:-1] if F <= K[-2] else K[1:]


def richardson_discretization(K, C, P, F, T, *, DF) -> float:
    """Edge-consistent Richardson estimate [(s2_2h - extra) - s2_h]/3 (contract §3.2); the coarse
    grid's extra half-cells at both ends are removed with the coarse strip's own edge Q values."""
    K, C, P = (np.asarray(x, float) for x in (K, C, P))
    keep = np.isin(K, _subgrid(K, F))
    Ko, Co, Po = K[keep], C[keep], P[keep]
    fine = strip_parts(Ko, Co, Po, F, T, DF=DF)
    coarse = strip_parts(Ko[::2], Co[::2], Po[::2], F, T, DF=DF)
    h0, h1 = Ko[1] - Ko[0], Ko[-1] - Ko[-2]
    Q2 = coarse["Q"]
    extra = 2.0 / (T * DF) * (Q2[0] * (0.5 * h0) / Ko[0] ** 2 + Q2[-1] * (0.5 * h1) / Ko[-1] ** 2)
    return ((coarse["var"] - extra) - fine["var"]) / 3.0


def flat_edge_truncation(K, F, T, *, DF, sigma_lo, sigma_hi) -> float:
    """-(2/(T DF)) [int_0^{K_lo} P_Black(K; sigma_lo)/K^2 + int_{K_hi}^inf C_Black(K; sigma_hi)/K^2]
    with K_lo = K_0 - dK_0/2, K_hi = K_n + dK_n/2 (contract §3.2, [H]). Relative tolerance only
    (epsabs 0, epsrel 1e-12): the wings can be ~1e-26 (arange(20, 400, .5) on G11), far below any
    absolute tolerance (review R5 fixer: epsabs 1e-16 left that value 3.2e-5 off)."""
    K = np.asarray(K, float)
    lo_e = K[0] - 0.5 * (K[1] - K[0])
    hi_e = K[-1] + 0.5 * (K[-1] - K[-2])
    opts = dict(limit=800, epsabs=0.0, epsrel=1e-12)
    w_lo = 0.0
    if lo_e > 0.0:
        w_lo = integrate.quad(lambda k: black(F, k, T, DF, sigma_lo, "put") / k**2, 1e-9, lo_e,
                              **opts)[0]
    w_hi = integrate.quad(lambda k: black(F, k, T, DF, sigma_hi, "call") / k**2, hi_e, math.inf,
                          **opts)[0]
    return -2.0 / (T * DF) * (w_lo + w_hi)


# ============================================================================================= #
# D. hedging
# ============================================================================================= #
def E_gamma_S2(t, S0, K, T, r, q, sigma_implied, mu, sigma_real) -> float:
    """E^P[Gamma_I(S_t, T - t) S_t^2], S_t GBM with drift mu and vol sigma_real (VS-15 clar.)."""
    tau = T - t
    a = sigma_implied * math.sqrt(tau)
    b = sigma_real * math.sqrt(t)
    alpha = (math.log(S0 / K) + (mu - 0.5 * sigma_real**2) * t
             + (r - q + 0.5 * sigma_implied**2) * tau) / a
    beta = b / a
    integral = (math.exp((b * b - 2.0 * alpha * beta * b - alpha * alpha) / (2.0 * (1.0 + beta * beta)))
                / math.sqrt(2.0 * math.pi * (1.0 + beta * beta)))
    return math.exp(-q * tau) * S0 * math.exp((mu - 0.5 * sigma_real**2) * t) * integral / a


def E_gamma_S2_quad(t, S0, K, T, r, q, sigma_implied, mu, sigma_real) -> float:
    """Same expectation by quad over the standard normal of ln S_t (cross-check)."""
    tau = T - t
    m = math.log(S0) + (mu - 0.5 * sigma_real**2) * t
    s = sigma_real * math.sqrt(t)
    a = sigma_implied * math.sqrt(tau)
    c = math.exp(-q * tau) / (a * _SQ2PI)
    b = (r - q + 0.5 * sigma_implied**2) * tau - math.log(K)

    def gamma_s2(x):                     # Gamma_I(S) S^2 = e^{-q tau} phi(d1) S / a at ln S = x
        d1 = (x + b) / a
        return c * math.exp(x - 0.5 * d1 * d1)

    if s == 0.0:
        return gamma_s2(m)
    f = lambda z: gamma_s2(m + s * z) * math.exp(-0.5 * z * z) / _SQ2PI  # noqa: E731
    return integrate.quad(f, -12.0, 12.0, limit=400, epsabs=1e-14, epsrel=1e-13)[0]


def _expected_acc(eg, S0, K, T, r, q, sigma_implied, mu, sigma_real, n_steps, N, discount):
    dt = T / n_steps
    m2 = math.exp((2.0 * mu + sigma_real**2) * dt) - 2.0 * math.exp(mu * dt) + 1.0
    tot = 0.0
    for i in range(n_steps):
        t = i * dt
        g = eg(t, S0, K, T, r, q, sigma_implied, mu, sigma_real)
        tot += math.exp(r * (T - (i + 1) * dt)) * 0.5 * N * g * (m2 - sigma_implied**2 * dt)
    return tot * (math.exp(-r * T) if discount == "pv" else 1.0)


def expected_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, N=1.0,
                         discount="fv") -> float:
    """Exact E^P of the hedged-P&L ledger accumulator on n_steps equal steps from t0 = 0."""
    return _expected_acc(E_gamma_S2, S0, K, T, r, q, sigma_implied, mu, sigma_real, n_steps, N,
                         discount)


def expected_accumulator_quad(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, N=1.0,
                              discount="fv") -> float:
    """``expected_accumulator`` with E[Gamma S^2] by quad (self-test cross-check)."""
    return _expected_acc(E_gamma_S2_quad, S0, K, T, r, q, sigma_implied, mu, sigma_real, n_steps,
                         N, discount)


def continuous_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, N=1.0,
                           discount="fv") -> float:
    """(N/2) int_0^T e^{r(T - t)} E[Gamma S^2](t) (sigma_real^2 - sigma_implied^2) dt by quad."""
    f = lambda t: (math.exp(r * (T - t)) * 0.5 * N  # noqa: E731
                   * E_gamma_S2(t, S0, K, T, r, q, sigma_implied, mu, sigma_real)
                   * (sigma_real**2 - sigma_implied**2))
    val = integrate.quad(f, 0.0, T, limit=400, points=[T * 0.999])[0]
    return val * (math.exp(-r * T) if discount == "pv" else 1.0)


_HZ, _HW = roots_hermitenorm(120)
_HW = _HW / _HW.sum()


def log_contract_rms(sigma, T, n, *, mu=0.0, r=0.0, q=0.0, forward_adjusted=False) -> dict[str, float]:
    """Exact rms of the log-contract replication error (steps iid; Gauss-Hermite, 120 nodes).

    Spot strategy: replicated = (2/T)[sum R_i - ln(S_T/S_0)], R_i = e^{x_i} - 1, x_i ~
    N((mu - sigma^2/2) dt, sigma^2 dt); error vs discrete RV (1/T) sum x_i^2 and vs sigma^2.
    ``forward_adjusted``: forward returns x_i - (r - q) dt (drift mu = r - q is the caller's
    choice), error vs discrete RV only (G30, ERRATA VS-07, VS-17)."""
    dt = T / n
    m, s = (mu - 0.5 * sigma**2) * dt, sigma * math.sqrt(dt)
    xs = m + s * _HZ
    if forward_adjusted:
        xt = xs - (r - q) * dt
        e = 2.0 * (np.expm1(xt) - xt) - xs * xs
        e1, e2 = float(_HW @ e), float(_HW @ (e * e))
        return {"rms_vs_rv": math.sqrt(n * (e2 - e1 * e1) / T**2 + (n * e1 / T) ** 2)}
    e = 2.0 * (np.expm1(xs) - xs) - xs * xs
    e1, e2 = float(_HW @ e), float(_HW @ (e * e))
    rms_rv = math.sqrt(n * (e2 - e1 * e1) / T**2 + (n * e1 / T) ** 2)
    y = 2.0 * (np.expm1(xs) - xs)
    y1, y2 = float(_HW @ y), float(_HW @ (y * y))
    mean_c = n * y1 / T - sigma**2
    rms_s2 = math.sqrt(n * (y2 - y1 * y1) / T**2 + mean_c**2)
    return {"rms_vs_rv": rms_rv, "rms_vs_sigma2": rms_s2, "bias_vs_rv": n * e1 / T}


def derman_kamal(S0, K, T, r, q, sigma, n) -> float:
    """[H] discrete-hedging P&L sd sqrt(pi/4) sigma vega_BS / sqrt(n)."""
    return math.sqrt(math.pi / 4.0) * sigma * float(bs_vega(S0, K, T, r, sigma, q)) / math.sqrt(n)


def delta_hedge_ledger(paths, K, T, r, q, sigma, *, right="call", N=1.0, discount="fv"):
    """Own self-financed delta hedge on paths (n_paths, n+1) at t_i = i T/n. Long N options
    (N = -1: the BS-73 short-option hedger), short N Delta shares, cash at r, dividends q paid on
    the short stock in kind and bought back at the step end, Delta_i S_{i+1} (e^{q dt} - 1) (review
    R2-VS-01; the left-point S_i form leaves an O(dt) Q-mean when q != 0, r != q), rebalanced at
    t_1 .. t_{n-1}. Returns
    (pnl, accumulator), future value at T ("pv": x e^{-rT}); accumulator
    sum_i e^{r(T - t_{i+1})} (N/2) Gamma_i S_i^2 (R_i^2 - sigma^2 dt), R_i = dS_i/S_i."""
    paths = np.asarray(paths, float)
    n = paths.shape[1] - 1
    dt = T / n
    w = _w(right)
    S0 = paths[:, 0]
    d = np.asarray(bs_delta(S0, K, T, r, sigma, q, right))
    cash = -np.asarray(bs(S0, K, T, r, sigma, q, right)) + d * S0
    acc = np.zeros(paths.shape[0])
    for i in range(n):
        tau = T - i * dt
        si, sn = paths[:, i], paths[:, i + 1]
        g = np.asarray(bs_gamma(si, K, tau, r, sigma, q))
        cash = cash * math.exp(r * dt) - d * sn * math.expm1(q * dt)
        ret = (sn - si) / si
        acc += math.exp(r * (T - (i + 1) * dt)) * 0.5 * g * si * si * (ret * ret - sigma**2 * dt)
        if i + 1 < n:
            dn = np.asarray(bs_delta(sn, K, tau - dt, r, sigma, q, right))
            cash += (dn - d) * sn
            d = dn
    vT = np.maximum(w * (paths[:, -1] - K), 0.0)
    scale = N * (math.exp(-r * T) if discount == "pv" else 1.0)
    return scale * (vT - d * paths[:, -1] + cash), scale * acc


# ============================================================================================= #
# E. paths
# ============================================================================================= #
BGK_BETA = 0.5826   # Broadie-Glasserman-Kou shift constant as used by the design goldens ([H])


def bridge_cross_prob(y0, y1, sigma, dt):
    """Brownian-bridge crossing probability of one step: exp(-2 y0 y1/(sigma^2 dt)); 1 if either
    end is on the knocked side (y <= 0); 0 at sigma = 0."""
    y0, y1 = np.asarray(y0, float), np.asarray(y1, float)
    if sigma == 0.0:
        return np.where((y0 <= 0) | (y1 <= 0), 1.0, 0.0)
    with np.errstate(over="ignore"):
        p = np.exp(-2.0 * y0 * y1 / (sigma**2 * dt))
    return np.where((y0 > 0) & (y1 > 0), p, 1.0)


def doc_reiner_rubinstein(S, K, H, T, r, q, sigma) -> float:
    """Continuously monitored down-and-out call, H <= K, no rebate (Reiner-Rubinstein 1991)."""
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    v = sigma * math.sqrt(T)
    y = math.log(H * H / (S * K)) / v + lam * v
    cdi = (S * math.exp(-q * T) * (H / S) ** (2 * lam) * ndtr(y)
           - K * math.exp(-r * T) * (H / S) ** (2 * lam - 2) * ndtr(y - v))
    return float(bs(S, K, T, r, sigma, q)) - float(cdi)


def doc_bgk(S, K, H, T, r, q, sigma, n) -> float:
    """[H] discrete-monitoring DOC by the BGK barrier shift H e^{-beta sigma sqrt(T/n)}."""
    return doc_reiner_rubinstein(S, K, H * math.exp(-BGK_BETA * sigma * math.sqrt(T / n)), T, r, q,
                                 sigma)


def abm_touch_prob_up(X0, c, mu, sigma, T) -> float:
    """P(max_{[0,T]} X >= c), X ABM with drift mu and vol sigma, X0 < c (reflection)."""
    a = c - X0
    sT = sigma * math.sqrt(T)
    return float(1.0 - ndtr((a - mu * T) / sT) + math.exp(2.0 * mu * a / sigma**2) * ndtr((-a - mu * T) / sT))


def gbm_moments(S0, mu, sigma, t) -> dict[str, float]:
    return {"mean": S0 * math.exp(mu * t), "var_log": sigma**2 * t,
            "mean_log": math.log(S0) + (mu - 0.5 * sigma**2) * t}


def gbm_discrete_rv(mu, sigma, T, n) -> float:
    """E[sum x_k^2]/T = sigma^2 + (mu - sigma^2/2)^2 dt."""
    return sigma**2 + (mu - 0.5 * sigma**2) ** 2 * (T / n)


def merton_discrete_rv(mu, sigma, lam, mu_j, delta, T, n) -> float:
    """E[sum x_k^2]/T = sigma^2 + lam(mu_J^2 + delta^2) + c^2 dt,
    c = mu - sigma^2/2 - lam(m - 1) + lam mu_J."""
    m = math.exp(mu_j + 0.5 * delta * delta)
    c = mu - 0.5 * sigma**2 - lam * (m - 1.0) + lam * mu_j
    return sigma**2 + lam * (mu_j**2 + delta**2) + c * c * (T / n)


def merton_log_cumulants(sigma, lam, mu_j, delta, T) -> dict[str, float]:
    return {"var": sigma**2 * T + lam * T * (mu_j**2 + delta**2),
            "k3": lam * T * (mu_j**3 + 3.0 * mu_j * delta**2),
            "k4": lam * T * (mu_j**4 + 6.0 * mu_j**2 * delta**2 + 3.0 * delta**4)}


# ============================================================================================= #
# F. Merton (1973)
# ============================================================================================= #
def gen_bsm(S, K, DF, T_eff, carry=1.0, right="call") -> float:
    """Eq. 38 generalized BSM (Phi form)."""
    w = _w(right)
    s = math.sqrt(T_eff)
    if s == 0.0:
        return max(w * (S * carry - K * DF), 0.0)
    d1 = math.log(S * carry / (K * DF)) / s + 0.5 * s
    return float(w * (S * carry * ndtr(w * d1) - K * DF * ndtr(w * (d1 - s))))


def gen_bsm_erfc(S, K, DF, T_eff, carry=1.0) -> float:
    """Eq. 40 form: C = K DF y(x, T_eff), y = [x erfc(h1) - erfc(h2)]/2, x = S carry/(K DF)."""
    x = S * carry / (K * DF)
    h1 = -(math.log(x) + 0.5 * T_eff) / math.sqrt(2.0 * T_eff)
    h2 = -(math.log(x) - 0.5 * T_eff) / math.sqrt(2.0 * T_eff)
    return float(K * DF * 0.5 * (x * erfc(h1) - erfc(h2)))


def gen_bsm_greeks(S, K, DF, T_eff, carry=1.0, right="call", *, tau=None) -> dict[str, float]:
    """Analytic Greeks of Eq. 38: dV/dDF, dV/dT_eff, dV/dcarry, delta, gamma; with ``tau`` also
    the flat-equivalent vega, rho and theta (z = -ln DF/tau, sigma_eq = sqrt(T_eff/tau),
    q_eq = -ln(carry)/tau; theta = dV/dt at fixed z, sigma_eq, q_eq)."""
    w = _w(right)
    s = math.sqrt(T_eff)
    d1 = math.log(S * carry / (K * DF)) / s + 0.5 * s
    d2 = d1 - s
    out = {"dV_dDF": -w * K * ndtr(w * d2), "dV_dTeff": S * carry * _phi(d1) / (2.0 * s),
           "dV_dcarry": w * S * ndtr(w * d1), "delta": w * carry * ndtr(w * d1),
           "gamma": carry * _phi(d1) / (S * s)}
    if tau is not None:
        z, seq, qeq = -math.log(DF) / tau, math.sqrt(T_eff / tau), -math.log(carry) / tau
        out["vega"] = 2.0 * seq * tau * out["dV_dTeff"]
        out["rho"] = -tau * DF * out["dV_dDF"]
        out["theta"] = (-S * carry * _phi(d1) * seq / (2.0 * math.sqrt(tau))
                        + w * (qeq * S * carry * ndtr(w * d1) - z * K * DF * ndtr(w * d2)))
    return {k: float(v) for k, v in out.items()}


def curve_df_loglinear(t, times, dfs) -> float:
    """Discount factor log-linear in t between pillars (0, 1), (times, dfs)."""
    x = np.r_[0.0, np.asarray(times, float)]
    y = np.r_[0.0, np.log(np.asarray(dfs, float))]
    return float(np.exp(np.interp(t, x, y)))


def piecewise_total_variance(t, knots, sigmas) -> float:
    """int_0^t sigma(u)^2 du for sigma piecewise constant on (0, k_1], (k_1, k_2], ..."""
    x = np.r_[0.0, np.asarray(knots, float)]
    tot = 0.0
    for i, s in enumerate(sigmas):
        a, b = x[i], min(x[i + 1], t)
        if b > a:
            tot += s * s * (b - a)
    return tot


def perpetual_put_boundary(K, r, sigma) -> float:
    g = 2.0 * r / sigma**2
    return g * K / (1.0 + g)


def perpetual_put(S, K, r, sigma) -> float:
    """Eq. 52: K - S for S <= C*, else (K - C*)(S/C*)^{-gamma} (evaluated in logs)."""
    g = 2.0 * r / sigma**2
    Cs = g * K / (1.0 + g)
    if S <= Cs:
        return K - S
    return math.exp(math.log(K / (1.0 + g)) - g * (math.log(S) + math.log1p(g) - math.log(g) - math.log(K)))


def perpetual_put_greeks(S, K, r, sigma) -> dict[str, float]:
    """Continuation-region Greeks of Eq. 52 (S > C*): delta -gamma G/S, gamma gamma(gamma+1)G/S^2,
    vega 2 gamma G ln(S/C*)/sigma, rho -2 G ln(S/C*)/sigma^2 (envelope: dG/dC* = 0 at C*)."""
    g = 2.0 * r / sigma**2
    G = perpetual_put(S, K, r, sigma)
    L = math.log(S / perpetual_put_boundary(K, r, sigma))
    return {"delta": -g * G / S, "gamma": g * (g + 1.0) * G / S**2, "vega": 2.0 * g * G * L / sigma,
            "rho": -2.0 * G * L / sigma**2}


def _q_root(r, q, sigma) -> float:
    a, b, c = 0.5 * sigma**2, r - q - 0.5 * sigma**2, -r
    return (-b - math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a)


def perpetual_put_q(S, K, r, q, sigma) -> dict[str, float]:
    """[X] perpetual American put with yield q: root g < 0, boundary S*, value V."""
    g = _q_root(r, q, sigma)
    Sb = K * g / (g - 1.0)
    V = K - S if S <= Sb else (K - Sb) * (S / Sb) ** g
    return {"root": g, "S_star": Sb, "value": V}


def perpetual_put_q_greeks(S, K, r, q, sigma) -> dict[str, float]:
    """Continuation-region Greeks of the [X] q-put: delta g V/S, gamma g(g-1)V/S^2, and
    dV/dtheta = V ln(S/S*) dg/dtheta (envelope) with dg/dtheta = -f_theta/f_g for
    f = s^2 g^2/2 + (r - q - s^2/2) g - r."""
    res = perpetual_put_q(S, K, r, q, sigma)
    g, Sb, V = res["root"], res["S_star"], res["value"]
    L = math.log(S / Sb)
    fg = sigma**2 * g + r - q - 0.5 * sigma**2
    dg = {"vega": -(sigma * g * (g - 1.0)) / fg, "rho": -(g - 1.0) / fg, "epsilon": g / fg}
    out = {"delta": g * V / S, "gamma": g * (g - 1.0) * V / S**2}
    out.update({k: V * L * v for k, v in dg.items()})
    return out


def eq46_call(S, r, sigma, d) -> float:
    """Eq. 46 via gammaincc: W = S Q(gamma+1, x) - (d/r) Q(gamma, x), x = 2d/(sigma^2 S)."""
    g = 2.0 * r / sigma**2
    x = 2.0 * d / (sigma**2 * S)
    return float(S * gammaincc(g + 1.0, x) - (d / r) * gammaincc(g, x))


def eq46_greeks(S, r, sigma, d) -> dict[str, float]:
    """delta = Q(gamma+1, x); gamma = x^{gamma+1} e^{-x} / (Gamma(gamma+1) S)."""
    g = 2.0 * r / sigma**2
    x = 2.0 * d / (sigma**2 * S)
    return {"delta": float(gammaincc(g + 1.0, x)),
            "gamma": math.exp((g + 1.0) * math.log(x) - x - gammaln(g + 1.0)) / S}


def eq46_reference(S, r, sigma, d) -> float:
    """Cancellation-free reference W = (d/r) x^gamma e^{-x} U(2, gamma+2, x)/Gamma(gamma) with the
    positive-integrand quad U = int_0^inf e^{-xt} t (1+t)^{gamma-1} dt (ERRATA ME-01, ME-12)."""
    g = 2.0 * r / sigma**2
    x = 2.0 * d / (sigma**2 * S)
    f = lambda t: math.exp(-x * t + math.log(t) + (g - 1.0) * math.log1p(t)) if t > 0 else 0.0  # noqa: E731
    U = integrate.quad(f, 0.0, math.inf, epsabs=0.0, epsrel=1e-13, limit=400)[0]
    return (d / r) * math.exp(g * math.log(x) - x - gammaln(g)) * U


def eq46_bvp(r, sigma, d, *, S_lo=1.0, S_hi=1e5, n_nodes=4001, tol=1e-10):
    """Independent solve of the Eq. 46 ODE on u = ln S (ME-20): 1/2 s^2 (W_uu - W_u)
    + (r - d e^{-u}) W_u - r W = 0, W(S_lo) = 0, Robin S W' - S = -gamma (W - S + d/r) at S_hi.
    Returns the ``scipy.integrate.solve_bvp`` result (``.sol(ln S)[0]`` is W)."""
    g = 2.0 * r / sigma**2
    u_lo, u_hi = math.log(S_lo), math.log(S_hi)

    def fun(u, y):
        W, Wu = y
        return np.vstack([Wu, Wu + (r * W - (r - d * np.exp(-u)) * Wu) / (0.5 * sigma**2)])

    def bc(ya, yb):
        return np.array([ya[0], (yb[1] - S_hi) + g * (yb[0] - S_hi + d / r)])

    u = np.linspace(u_lo, u_hi, n_nodes)
    S_ = np.exp(u)
    y0 = np.vstack([np.maximum(S_ - d / r, 0.0) + 1e-3, np.where(S_ > d / r, S_, 1e-3)])
    return integrate.solve_bvp(fun, bc, u, y0, tol=tol, max_nodes=2_000_000)


def eq55_down_and_out(S, K, tau, r, sigma, b, eta=0.0) -> float:
    """Eq. 55 (erfc form), barrier B = b K e^{-eta tau}, q = 0; b = 0 is the vanilla; S <= B -> 0."""
    if b == 0.0:
        return float(bs(S, K, tau, r, sigma))
    B = b * K * math.exp(-eta * tau)
    if S <= B:
        return 0.0
    den = math.sqrt(2.0 * sigma**2 * tau)
    h1 = -(math.log(S / K) + (r + 0.5 * sigma**2) * tau) / den
    h2 = -(math.log(S / K) + (r - 0.5 * sigma**2) * tau) / den
    h3 = -(2.0 * math.log(B / K) - math.log(S / K) + (r + 0.5 * sigma**2) * tau) / den
    h4 = -(2.0 * math.log(B / K) - math.log(S / K) + (r - 0.5 * sigma**2) * tau) / den
    db = 2.0 * (r - eta) / sigma**2
    van = 0.5 * (S * erfc(h1) - K * math.exp(-r * tau) * erfc(h2))
    img = (S / B) ** (-db) * 0.5 * (B * erfc(h3) - (S / B) * K * math.exp(-r * tau) * erfc(h4))
    return float(van - img)


def eq55_image(S, K, tau, r, sigma, b, eta=0.0) -> float:
    """Image form BS(S) - (S/B)^{1 - dbar} BS(B^2/S), dbar = 2(r - eta)/sigma^2 (ME-03)."""
    B = b * K * math.exp(-eta * tau)
    db = 2.0 * (r - eta) / sigma**2
    return float(bs(S, K, tau, r, sigma)) - (S / B) ** (1.0 - db) * float(bs(B * B / S, K, tau, r, sigma))


def eq57_perpetual_doc(S, K, r, sigma, b) -> float:
    """Eq. 57: S - bK (S/(bK))^{-gamma}, gamma = 2r/sigma^2 (S > bK)."""
    g = 2.0 * r / sigma**2
    return S - b * K * (S / (b * K)) ** (-g)


def eq62_callable_warrant(S, K, call_price) -> float:
    """Eq. 62 with the ME-05 domain: K_c S/(K_c + E) for S <= K_c + E, else S - E."""
    if S <= call_price + K:
        return call_price / (call_price + K) * S
    return S - K


def _gate_no_early_exercise(right_w: float, r: float, q: float) -> bool:
    """ME-26 flat gate: put never exercised early iff r <= min(q, 0); call iff q <= min(r, 0)."""
    return r <= min(q, 0.0) if right_w < 0 else q <= min(r, 0.0)


def crr(S, K, T, r, sigma, q=0.0, right="put", *, american=True, n=1000, boundary=False,
        censor=True):
    """CRR lattice (u = e^{sigma sqrt dt}, d = 1/u, p = (e^{(r-q)dt} - d)/(u - d)). With
    ``boundary`` returns (price, curve) where curve has t, tau, S_star (NaN where no node is
    exercised) and node_spacing 2 S* sigma sqrt dt for steps 0 .. n-1, plus the
    ``boundary_at_valuation`` dict (earliest finite step) or None (contract §7.4 rules).
    ``censor`` (review R3-F1): a step is a boundary reading only when its exercised set is
    bracketed within the step (put: the top node is not exercised; call: the bottom node is not);
    a wholly exercised step (spot inside the exercise region) is NaN. censor=False keeps the raw
    largest (put) / smallest (call) exercised node of every step."""
    w = _w(right)
    dt = T / n
    sq = sigma * math.sqrt(dt)
    u = math.exp(sq)
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    with np.errstate(over="ignore"):
        V = np.maximum(w * (S * np.exp((2.0 * np.arange(n + 1) - n) * sq) - K), 0.0)
    scan = boundary and american and not _gate_no_early_exercise(w, r, q)
    S_star = np.full(n, np.nan)
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            with np.errstate(over="ignore"):
                Si = S * np.exp((2.0 * np.arange(i + 1) - i) * sq)
            ex = np.maximum(w * (Si - K), 0.0)
            if scan:
                hit = (ex > 0.0) & (ex > V + 64.0 * _EPS * np.maximum(K, Si))
                censored = censor and bool(hit[-1] if w < 0 else hit[0])
                if hit.any() and not censored:
                    S_star[i] = Si[hit].max() if w < 0 else Si[hit].min()
            V = np.maximum(V, ex)
    price = float(V[0])
    if not boundary:
        return price
    t = dt * np.arange(n)
    curve = {"t": t, "tau": T - t, "S_star": S_star, "node_spacing": 2.0 * S_star * sq}
    fin = np.flatnonzero(np.isfinite(S_star))
    if fin.size:
        i = int(fin[0])
        curve["boundary_at_valuation"] = {"S_star": float(S_star[i]), "tau": float(T - t[i]),
                                          "distance": math.log(S / S_star[i]), "step": i,
                                          "tau_gap": float(t[i])}
    else:
        curve["boundary_at_valuation"] = None
    return price, curve


def _divs(dividends) -> list[tuple[float, float, float]]:
    out = []
    for item in dividends:
        t_ex, D = float(item[0]), float(item[1])
        t_pay = float(item[2]) if len(item) > 2 else t_ex
        out.append((t_ex, D, t_pay))
    return out


def crr_escrow(S, K, T, r, sigma, dividends, right="call", *, american=True, n=2000) -> float:
    """Escrowed-dividend CRR, contract §7.3 conventions: S~ = S - sum D e^{-r t_pay} over ex-dates
    in (0, T]; node times t_i = i dt; at node i the remaining dividends have t_ex > t_i + 1e-15
    (a node on an ex-date is ex-dividend); exercise value w (S~_node + sum_rem D e^{-r(t_pay -
    t_i)} - K). ``dividends``: (t_ex, D) or (t_ex, D, t_pay)."""
    w = _w(right)
    divs = [dv for dv in _divs(dividends) if 0.0 < dv[0] <= T]
    dt = T / n
    sq = sigma * math.sqrt(dt)
    u = math.exp(sq)
    d = 1.0 / u
    p = (math.exp(r * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    St = S - sum(D * math.exp(-r * tp) for _, D, tp in divs)

    def pv_at(t):
        return sum(D * math.exp(-r * (tp - t)) for te, D, tp in divs if te > t + 1e-15)

    V = np.maximum(w * (St * np.exp((2.0 * np.arange(n + 1) - n) * sq) - K), 0.0)
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            Sfull = St * np.exp((2.0 * np.arange(i + 1) - i) * sq) + pv_at(i * dt)
            V = np.maximum(V, w * (Sfull - K))
    return float(V[0])


def crr_time_dependent_rate(S, K, T, sigma, fwd: Callable[[float], float], right="call", *,
                            american=True, n=2000) -> float:
    """CRR with the step short rate fwd(t_i + dt/2) (fixed u, d), q = 0 (ME-08, ME-16)."""
    w = _w(right)
    dt = T / n
    sq = sigma * math.sqrt(dt)
    u = math.exp(sq)
    d = 1.0 / u
    V = np.maximum(w * (S * np.exp((2.0 * np.arange(n + 1) - n) * sq) - K), 0.0)
    for i in range(n - 1, -1, -1):
        rr = fwd(i * dt + 0.5 * dt)
        p = (math.exp(rr * dt) - d) / (u - d)
        V = math.exp(-rr * dt) * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            V = np.maximum(V, w * (S * np.exp((2.0 * np.arange(i + 1) - i) * sq) - K))
    return float(V[0])


def crr_strike_schedule(S, T, r, sigma, t_switch, K_early, K_late, *, american=True, n=4000) -> float:
    """American call with a calendar strike schedule: K_early on [0, t_switch), K_late after
    (ME-07, Eq. 11)."""
    dt = T / n
    sq = sigma * math.sqrt(dt)
    u = math.exp(sq)
    d = 1.0 / u
    p = (math.exp(r * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    V = np.maximum(S * np.exp((2.0 * np.arange(n + 1) - n) * sq) - K_late, 0.0)
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        if american:
            Kt = K_early if i * dt < t_switch else K_late
            V = np.maximum(V, S * np.exp((2.0 * np.arange(i + 1) - i) * sq) - Kt)
    return float(V[0])


def _put_e(S, K, T, r, s, q):
    v = s * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q) * T) / v + 0.5 * v
    return K * math.exp(-r * T) * ndtr(-(d1 - v)) - S * math.exp(-q * T) * ndtr(-d1)


def kim_boundary(K, T, r, sigma, q, N):
    """American put exercise boundary C(tau) by the Kim (1990) integral equation, trapezoid in u
    on a uniform tau grid, C(0) = K min(1, r/q). Returns (tau, C) arrays of length N + 1."""
    h = T / N
    B = np.empty(N + 1)
    B[0] = K * min(1.0, r / q) if q > 0 else K
    u = h * np.arange(N + 1)
    s = sigma
    for k in range(1, N + 1):
        uu = u[1:k + 1]
        Bp = B[k - 1::-1][:k]
        wts = np.full(k, h)
        wts[-1] = 0.5 * h
        sqv = s * np.sqrt(uu)

        def f(Bk):
            d1 = (np.log(Bk / Bp) + (r - q + 0.5 * s * s) * uu) / sqv
            d2 = d1 - sqv
            integ = r * K * np.exp(-r * uu) * ndtr(-d2) - q * Bk * np.exp(-q * uu) * ndtr(-d1)
            Iv = 0.5 * h * (0.5 * r * K - 0.5 * q * Bk) + np.dot(wts, integ)
            return K - Bk - _put_e(Bk, K, u[k], r, s, q) - Iv
        B[k] = optimize.brentq(f, 1e-6 * K, K * (1.0 - 1e-12), xtol=1e-12)
    return u, B


def kim_price(S, K, T, r, sigma, q, tau, C) -> float:
    """American put value from a Kim boundary (tau, C) on the same uniform grid."""
    h = tau[1] - tau[0]
    sq = sigma * np.sqrt(tau[1:])
    Bp = C[::-1][1:]
    d1 = (np.log(S / Bp) + (r - q + 0.5 * sigma * sigma) * tau[1:]) / sq
    d2 = d1 - sq
    integ = r * K * np.exp(-r * tau[1:]) * ndtr(-d2) - q * S * np.exp(-q * tau[1:]) * ndtr(-d1)
    wts = np.full(tau.size - 1, h)
    wts[-1] = 0.5 * h
    return float(_put_e(S, K, T, r, sigma, q) + np.dot(wts, integ))


def bachelier(F, K, T, r, sigma_n, right="call") -> float:
    """Bachelier (normal) price e^{-rT} [w (F - K) N(w d) + sigma_n sqrt T phi(d)],
    d = (F - K)/(sigma_n sqrt T)."""
    w = _w(right)
    v = sigma_n * math.sqrt(T)
    dd = (F - K) / v
    return math.exp(-r * T) * (w * (F - K) * float(ndtr(w * dd)) + v * float(_phi(dd)))


def call_tail_reference(S, K, T, r, sigma) -> float:
    """Cancellation-free BS call (q = 0) for far-OTM tails: e^{-rT} int_{zK}^{zK+40}
    K expm1(v (z - zK)) phi(z) dz, zK = (ln(K/F) + v^2/2)/v (ME-13)."""
    F = S * math.exp(r * T)
    v = sigma * math.sqrt(T)
    zK = (math.log(K / F) + 0.5 * v * v) / v
    f = lambda z: K * math.expm1(v * (z - zK)) * math.exp(-0.5 * z * z) / _SQ2PI  # noqa: E731
    return math.exp(-r * T) * integrate.quad(f, zK, zK + 40.0, epsabs=0.0, epsrel=2e-14, limit=500)[0]


def basket_call_2(S1, S2, s1, s2, rho, r, T, w1, w2, E) -> float:
    """Two-asset GBM basket call e^{-rT} E^Q[(w1 S1_T + w2 S2_T - E)+] (q = 0, w_i > 0) by
    conditioning on asset 1's factor z: given z, ln S2_T is normal with sd s2 sqrt(T (1 - rho^2)),
    so the inner expectation is a Black call on S2 with strike (E - w1 S1_T)/w2 (linear when that
    strike is <= 0); the outer integral is quad over z split at the strike-zero point (B15, Merton
    1973 Theorem 7; review R5-08)."""
    v = s2 * math.sqrt(T * (1.0 - rho * rho))

    def given(z):
        st1 = S1 * math.exp((r - 0.5 * s1 * s1) * T + s1 * math.sqrt(T) * z)
        m = math.log(S2) + (r - 0.5 * s2 * s2) * T + s2 * math.sqrt(T) * rho * z
        fwd2 = math.exp(m + 0.5 * v * v)
        k = (E - w1 * st1) / w2
        if k <= 0.0:
            return w1 * st1 + w2 * fwd2 - E
        d1 = (m - math.log(k) + v * v) / v
        return w2 * (fwd2 * float(ndtr(d1)) - k * float(ndtr(d1 - v)))

    z0 = (math.log(E / (w1 * S1)) - (r - 0.5 * s1 * s1) * T) / (s1 * math.sqrt(T))
    f = lambda z: given(z) * math.exp(-0.5 * z * z) / _SQ2PI  # noqa: E731
    tot = sum(integrate.quad(f, a, b, epsabs=1e-13, epsrel=1e-13, limit=400)[0]
              for a, b in ((-12.0, z0), (z0, 12.0)))
    return math.exp(-r * T) * tot


# ============================================================================================= #
# G. Black-Scholes (1973) corporate liabilities and warrants
# ============================================================================================= #
def structural(V, F, T, r, sigma) -> dict[str, Any]:
    """E, D, default discount, credit spread (BS-25 numerics), riskless debt, and the extras
    N(d1), N(-d1), dD/dF, D-elasticity in F, N(-d2). Vectorized; floats for scalar inputs."""
    args = (V, F, T, r, sigma)
    V_, F_, T_, r_, s_ = np.broadcast_arrays(*(np.asarray(a, float) for a in args))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d1, d2, _ = _d12(V_, F_, T_, r_, s_, 0.0)
        FD = F_ * np.exp(-r_ * T_)
        E = V_ * ndtr(d1) - FD * ndtr(d2)
        put = FD * ndtr(-d2) - V_ * ndtr(-d1)
        D = FD * ndtr(d2) + V_ * ndtr(-d1)
        spread = np.where(put <= 0.5 * FD, -np.log1p(-put / FD) / T_, -np.log(D / FD) / T_)
        dDdF = np.exp(-r_ * T_) * ndtr(d2)
        out = {"equity": E, "debt": D, "default_discount": put, "credit_spread": spread,
               "riskless_debt": FD, "N_d1": ndtr(d1), "N_minus_d1": ndtr(-d1), "dD_dF": dDdF,
               "elasticity_F": F_ * dDdF / D, "q_default": ndtr(-d2)}
    return {k: _out(v, *args) for k, v in out.items()}


def warrant_brentq(S, K, T, r, sigma, m_over_n) -> float:
    """Dilution fixed point W = lam BS(S + (m/n) W, K), lam = 1/(1 + m/n), by brentq on [0, S]
    (q = 0; sigma = volatility of total equity). m = 0 gives BS(S, K)."""
    a = m_over_n
    if a == 0.0:
        return float(bs(S, K, T, r, sigma))
    lam = 1.0 / (1.0 + a)
    g = lambda W: W - lam * float(bs(S + a * W, K, T, r, sigma))  # noqa: E731
    return optimize.brentq(g, 0.0, S, xtol=1e-15, rtol=4 * _EPS, maxiter=500)


def warrant_from_equity(A, K, T, r, sigma, *, n_shares, n_warrants) -> float:
    """Observed-equity closed form W = BS(A/(n + m), lam K), lam = n/(n + m) (ERRATA BS-02)."""
    n, m = n_shares, n_warrants
    return float(bs(A / (n + m), n / (n + m) * K, T, r, sigma))


def bs73_illustration(*, S=15.0, K=20.0, r=0.05, T=1.0, moves=(5.0, -5.0, 1.0, -1.0),
                      dts=(1 / 12, 1 / 52, 1 / 252, 1 / 2520)) -> dict[str, Any]:
    """BS-73 hedging illustration (contract §10 C8 definition; ERRATA BS-24): sigma with
    Delta = 1/2 (d1 = 0), equity S - 2C, instantaneous and one-sd P&L."""
    sig = math.sqrt(2.0 * (math.log(K / S) - r * T) / T)
    C = float(bs(S, K, T, r, sig))
    G = float(bs_gamma(S, K, T, r, sig))
    eq0 = S - 2.0 * C
    inst = {dS: dS - 2.0 * (float(bs(S + dS, K, T, r, sig)) - C) for dS in moves}
    gamma_term = {dS: -G * dS * dS for dS in moves}
    remainder = {dS: inst[dS] - gamma_term[dS] for dS in moves}
    one_sd = {}
    for dt in dts:
        legs = []
        for sgn in (1.0, -1.0):
            dS = sgn * sig * S * math.sqrt(dt)
            legs.append(dS - 2.0 * (float(bs(S + dS, K, T - dt, r, sig)) - C) - eq0 * math.expm1(r * dt))
        one_sd[dt] = {"up": legs[0], "down": legs[1], "mean": 0.5 * (legs[0] + legs[1])}
    return {"sigma": sig, "C": C, "delta": float(bs_delta(S, K, T, r, sig)), "gamma": G,
            "equity": eq0, "instantaneous": inst, "gamma_term": gamma_term, "remainder": remainder,
            "one_sd": one_sd}


# ============================================================================================= #
# constants: inputs and the contract Appendix A golden index
# ============================================================================================= #
#: market "G11" of contract §3.4 (BS; F = S e^{(r - q)T} = 101.511306461572)
G11 = _ro({"S": 100.0, "T": 0.5, "r": 0.05, "q": 0.02, "sigma": 0.2})

#: hedging market of contract §5.2 (S = K = 100 call, T 0.25, n 252, sigma_I 0.2) and the five G28
#: cases (sigma_real, mu, r, q)
HEDGE_CASES = (
    (0.25, 0.0, 0.0, 0.0), (0.15, 0.0, 0.0, 0.0), (0.25, 0.3, 0.0, 0.0), (0.25, -0.3, 0.0, 0.0),
    (0.25, 0.03, 0.05, 0.02),
)


class Golden:
    """One contract Appendix A entry: ``values`` (read-only mapping), provenance ``label``
    (R-exact / Corrected / Derived / MC / Measured / [H], as in Appendix A), ``errata`` ids and the
    contract section ``where`` its acceptance row lives. Closed-form and lattice values were
    computed once with this module at full precision; MC and Measured values are the contract's
    documentation, never asserted as exact."""

    __slots__ = ("id", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, values: Mapping[str, Any], label: str, errata: Sequence[str] = (),
                 where: str = "", note: str = ""):
        self.id = id
        self.values = _ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


_G = [
    # ----------------------------------------------------------------- variance swaps (§4.6)
    Golden("G01-G03", {
        "prices": (100.0, 101.0, 99.0, 100.0),
        "realized_N3": 504.0378029962497, "realized_vol_N3": 22.45078624450043,
        "accrual_N3": (83.16763063350729, 336.02240171747417, 84.8477706452683),
        "realized_N4": 378.0283522471873,
    }, "R-exact (VS-01) / Derived", ("VS-01",), "§4.6",
           "A = 252, log close-to-close, var pts; 60-digit decimal values (review R5-10)"),
    Golden("G04", {"total": 142.99903679817734, "wrong_common_divisor_average": 74.41337897805958},
           "Corrected", ("VS-01",), "§4.6",
           "r_i = .01 sin(.7 i) + .003 cos(1.3 i), i = 1..30, split 12/18, A 252"),
    Golden("G05,G10", {
        "notional_vega": 100_000.0, "strike_vol_pts": 20.0, "notional_variance": 2500.0,
        "payoff_tangent_gap": {10.0: (-750_000.0, -1_000_000.0, 250_000.0),
                               15.0: (-437_500.0, -500_000.0, 62_500.0), 20.0: (0.0, 0.0, 0.0),
                               25.0: (562_500.0, 500_000.0, 62_500.0),
                               35.0: (2_062_500.0, 1_500_000.0, 562_500.0)},
        "cap_level_var_pts": 2500.0, "capped_payoff_sigma60": 5_250_000.0,
    }, "R-exact (VS1, VS2, VS14)", (), "§4.6", "VS1, VS2, VS14 are spec claim labels, not ERRATA ids"),
    Golden("G06,G07", {
        "mtm_DF1": 186_250.0, "mtm_r5_tau05": 181651.47111527695,
        "elapsed_A_over_nt": 504.0378029962497, "contract_partial_N6": 252.01890149812485,
        "midlife_r0": 35047.253745312155, "DF_r4_5d": 0.9994522048890788,
        "midlife_r4_5d": 35028.05503105926, "retired_rev1_3_252": 35030.568550,
    }, "R-exact (VS-04) / Derived", ("VS-04", "VS-12"), "§4.6",
           "N_var 2500, w .5; mid-life: prices G01, N_exp 6, n_t 3, K 20, K_tT 18; 60-digit decimal "
           "values (review R5-10: the log-difference values were 3.7e-14 / 6.6e-13 off)"),
    Golden("G08", {"basis_var_pts": 394.52054794520546, "basis_vol_pts": 19.86254132645683,
                   "vs_naive": 394.52054794520546 / 400.0 - 1.0,
                   "inverse_mismatch": (21 / 252) / (30 / 365) - 1.0},
           "R-exact (VS-04, VS-12)", ("VS-04", "VS-12"), "§4.6",
           "sigma^2_strip .04, tau_cal 30/365, N_rem 21, A 252"),
    Golden("G09", {"vega_per_vol_pt": 95122.94245007141, "vol_vega_raw": 9512294.24500714,
                   "vega_r0_per_vol_pt": 100_000.0, "bump_plus_1": 102_500.0, "central_1": 100_000.0,
                   "seasoned_per_vol_pt": 43888.94604127497},
           "R-exact (VS-05)", ("VS-05",), "§4.6", "K 20, N_var 2500, r 5%, T 1; seasoned K_tT 18, w .5, tau .5"),
    # ----------------------------------------------------------------- MFIV (§3.4)
    Golden("G11", {"log_contract_quad": 0.04, "F": 101.51130646157189},
           "R-exact (VS-02)", ("VS-02",), "§3.4", "market G11"),
    Golden("G12", {
        (20.0, 400.0, 0.5): 0.04000809058926201, (50.0, 200.0, 5.0): 0.04085333182285992,
        (85.0, 116.0, 1.0): 0.03502052118520386, "85_116_1_r0q0": 0.03525064719285607,
        (85.0, 116.0, 0.5): 0.0350173918208561, (1.0, 1000.0, 0.1): 0.04000032362406291,
    }, "R-exact (VS-03)", ("VS-03",), "§3.4", "CBOE strip on G11 BS prices, K = arange(lo, hi, dK)"),
    Golden("G13", {
        "dK": (5.0, 2.5, 1.0, 0.5, 0.25),
        "strip_minus_sigma2": (0.0008533318228599179, 0.00021003721768459577, 3.283155782771857e-05,
                               8.087981760634966e-06, 2.019995986986267e-06),
        "pure_discretization": (0.0008533346247320411, 0.00021003971163248425, 3.2834099057348076e-05,
                                8.090595188289806e-06, 2.0226585758786886e-06),
    }, "Corrected (clarification)", ("VS-03", "VS-14"), "§3.4", "G11 on [50, 200); slope 2"),
    Golden("G14,G15", {
        "flat_80_125_dK05_error": -0.0014333883055692095,
        "heston_E_int_v": 0.052642411176571154,
        "heston_mfiv_minus_E": {(10.0, 600.0): 8.087434880794941e-06, (50.0, 200.0): -0.0003218366208551163,
                                (80.0, 125.0): -0.007941888805547768},
    }, "R-exact (HP-09, HP-20)", ("HP-09", "HP-20"), "§3.4",
           "flat BS S 100, T .5, r .03, q 0, sigma .2; Heston kappa 2, theta .04, xi .6, rho -.7, v0 .06, "
           "dK .5 (oracle strip uses parity puts from Lewis calls)"),
    Golden("G16", {"strip": 0.0399969665827262, "atm_iv": 0.17481919398643356},
           "R-exact", ("VS-10",), "§3.4", "Heston kappa 2, theta = v0 .04, xi .8, rho 0, T 1, r = q = 0, arange(20, 400, .5)"),
    Golden("G17", {
        (85.0, 116.0, 1.0): {"truncation": -0.005016906166559983, "discretization": 3.742735176415213e-05,
                             "richardson": 2.3286011990146977e-05, "flat_edge": -0.005016906166560311},
        (50.0, 200.0, 5.0): {"truncation": -2.8018718109534824e-09, "discretization": 0.0008533346247320411,
                             "richardson": 0.0008553585016583635, "flat_edge": -2.8018721140612075e-09},
        (60.0, 160.0, 2.0): {"truncation": -3.6322027493276843e-06, "discretization": 0.00013282743708519645,
                             "richardson": 0.00013718346449273036, "flat_edge": -3.6322027496481223e-06},
        (20.0, 400.0, 0.5): {"discretization": 8.090589261995629e-06, "richardson": 8.247829836241968e-06,
                             "flat_edge": -6.58265629552587e-26},
        "skew_85_116_1": {"truncation": -0.006123664065683411, "flat_edge": -0.005373242330370144},
        "even_85_103_1_richardson": 9.918302586029113e-06,
    }, "Derived", ("HP-20",), "§3.4",
           "G11; skew sigma(K) = clip(.2 - .15 ln(K/F), .08, .8); the [20, 400) truncation is below quad "
           "resolution (quad difference +3.3e-16), so only the flat-edge value is pinned there (recomputed "
           "with epsabs 0: the epsabs-1e-16 value -6.582863814e-26 was 3.2e-5 off; "
           "tests/infra/test_p5_oracle_exact.py)"),
    Golden("G18", {"delta_sigma2": 1.602054875819714e-05}, "R-exact (VS-18)", ("VS-18",), "§3.4",
           "arange(50, 200, 2.5) on G11, put at 80 + 0.01, F fixed"),
    Golden("G19", {"oracle_fallback": -0.0032150246943861184, "dlab_pre_p5": -0.0032150246943860802, "K0": 110.0},
           "Measured (defect)", ("HP-09",), "§0.3 V5, §3.4", "arange(110, 300, 1) on G11; pre-P5 label 'Q'"),
    # ----------------------------------------------------------------- jumps, paths (§2, §5.2)
    Golden("G20,G21", {
        "analytic": {(0.5, -0.05, 0.15): (0.05199117688086767, -0.0005088231191323345),
                     (0.5, 0.05, 0.15): (0.05316467213410127, 0.0006646721341012629),
                     (0.5, 0.0, 0.15): (0.051313519223611354, 6.351922361134965e-05),
                     (1.0, -0.10, 0.10): (0.05874586893646286, -0.0012541310635371464)},
        "numerical_dK005": {("r0q0", -0.05): 0.05199126021419171, ("r0q0", 0.05): 0.053164755464163334,
                            ("r03q01", -0.05): 0.05199125858014732, ("r03q01", 0.05): 0.053164753829614234},
        "numerical_dK05_muJ_plus": 0.053173005,
        # lam E[Y^3]/3 and + lam E[Y^4]/12 at (lam, mu_J, delta) = (.5, -.05, .15): -5.833e-4, -5.057e-4
        "order3": 0.5 * ((-0.05) ** 3 + 3.0 * (-0.05) * 0.15**2) / 3.0,
        "order34": (0.5 * ((-0.05) ** 3 + 3.0 * (-0.05) * 0.15**2) / 3.0
                    + 0.5 * ((-0.05) ** 4 + 6.0 * (-0.05) ** 2 * 0.15**2 + 3.0 * 0.15**4) / 12.0),
    }, "R-exact (VS-09) / Corrected (catalog VS.C12)", ("VS-09",), "§5.2",
           "sigma .2, T .5, S 100; numerical strips on K = arange(2, 600, .05) with Merton series prices"),
    Golden("G22,G23", {"ms04_merton": 14.500570058304772, "ms04_bs": 8.916037278572539,
                       "ms17_merton_delta0": 10.290031119254696, "ms17_bs": 9.413403383853016},
           "R-exact", ("MS-04", "MS-17"), "§2", "S = K = 100, T 1"),
    Golden("G24", {"discrete_rv": 0.052502681629437956, "discrete_rv_r03_q01": 0.05250014264714583,
                   "discrete_rv_n6": 0.05255631421819704, "var_log": 0.02625, "k3": -8.75e-4,
                   "k4": 4.65625e-4, "atm_call": 6.2853793614394995},
           "Derived / MC", (), "§2", "S0 100, T .5, n 126, sigma .2, lam .5, mu_J -.05, delta .15, mu 0"),
    Golden("G25", {"E_S_t": 117.35108709918103, "var_log": 0.18, "discrete_rv": 0.04000357142857144},
           "Derived / MC", (), "§2", "S0 100, mu .08, sigma .3, t 2; RV sigma .2, mu .05, T 1, n 252"),
    Golden("G26", {"doc_continuous": 8.138810547624576, "vanilla": 11.123761928058123,
                   "bgk": {12: 9.574007779309735, 52: 8.92328326237682, 252: 8.51903978444832},
                   "discrete_mc_n12": 9.579},
           "R-exact / [H]", (), "§2", "S = K = 100, H 90, T 1, r .05, q .02, sigma .25; BGK beta 0.5826"),
    Golden("G27", {"touch_mu0": 0.31731050786291415, "touch_mu03": 0.4183456350734253},
           "R-exact (BA.C12)", (), "§2", "X0 0, sigma_N 1, T 1, c 1"),
    Golden("G28", {
        "discrete": (0.9963045752622688, -0.9958035225424389, 0.959077996832455, 0.9232081806230703,
                     0.9979531473316111),
        "continuous": (0.9957726381749514, -0.9963951824925371, 0.9529512624877077, 0.9202042266113156,
                       0.9972674015753428),
    }, "Derived (VS-15 clarification)", ("VS-15",), "§5.2", "HEDGE_CASES order; S = K = 100, T .25, n 252, sigma_I .2"),
    Golden("G29", {"derman_kamal": {13: 0.9793557156058598, 52: 0.4896778578029299, 252: 0.22243947839242265},
                   "mc_sd": {13: 0.9228, 52: 0.4797, 252: 0.2211}},
           "[H] / MC", (), "§5.2", "S = K = 100, T .25, r = q = 0, sigma_r = sigma_I = .2"),
    Golden("G30", {
        "rms_vs_rv": {12: 0.0008614516412037545, 52: 0.00019877106997967577, 252: 4.10150022332791e-05,
                      2520: 4.101470970114499e-06},
        "rms_vs_sigma2": {12: 0.016339008845130225, 52: 0.00784565125824947, 252: 0.003563577500036011,
                          2520: 0.0011268753207896607},
    }, "Derived (VS-07)", ("VS-07",), "§5.2", "sigma .2, T 1, Q drift (mu = 0 = r - q)"),
    Golden("G31", {"atm_dollar_gamma": {50.0: 140.69521780325238, 100.0: 281.39043560650475,
                                        200.0: 562.7808712130095},
                   "aggregate_r0": 1.0, "aggregate_r05_q02": math.exp(-0.025)},
           "Corrected (VS-11 clarification)", ("VS-11",), "§10", "sigma .2, T .5"),
    Golden("G32", {"bs_vega": 27.53639997030033}, "R-exact", (), "§6.4",
           "S 100, K 105, T .5, r .05, q .02, sigma .2"),
    Golden("G33", {"F": 768.2338319210043, "bl_mass": 1.0, "bl_mean": 768.233832,
                   "mfiv_flat": 0.025600282496334385, "mfiv_skew": 0.02661797789786791},
           "Derived", (), "§3.4", "P4 mock S0 745.38, r .042, q .0118, T 1, K = arange(.05 S0, 3 S0, 1)"),
    Golden("G34", {"note": "RNG batch invariance and Generator.spawn on numpy 1.26.4 and 2.5.5"},
           "Measured", (), "§0.3 V3"),
    # ----------------------------------------------------------------- Merton (1973) (§6.4, §7.5, §8.3)
    Golden("GV-ME-01-03b", {
        "gen_bsm_hull": 10.45058357218555, "gen_bsm_erfc_hull": 10.450583572185545,
        "curve_DF_1_5": 0.9270922284217467, "T_eff_1_5": 0.07545,
        "curve_call": 10.87389247016604, "curve_put": 10.443452735115805,
        "greeks": {"dV_dDF": -47.432204534554685, "dV_dTeff": 70.17279752797852,
                   "dV_dcarry": 56.095986979781266, "dP_dDF": 57.56779546544532,
                   "vega": 47.21435246713692, "rho": 65.96104230134458, "theta": -4.926260817904527,
                   "delta": 0.5484792067106242, "gamma": 0.014034559505595703},
        "T_eff0_call": 0.4304397350502427, "escrow_link": 53.16649577485701,
    }, "R-exact / Derived", (), "§6.4",
           "curve pillars (.5, .98), (1, .955), (2, .90) log-linear; sigma .25/.20/.22; tau 1.5; S 100, K 105, q 1.5%"),
    Golden("GV-ME-04", {(100.0, 105.0, 1.0, 0.0, 0.005): 4.3847967818753286e-24,
                        (100.0, 110.0, 1.0, 0.0, 0.005): 7.141665083295558e-83,
                        (100.0, 103.0, 0.01, 0.0, 0.05): 1.3794179331157093e-10,
                        (100.0, 300.0, 1.0, 0.05, 0.2): 4.749631265522904e-07, "c_needed": 35.5},
           "Corrected (ME-13 clarification)", ("ME-13",), "§6.4", "cancellation-free tail reference"),
    Golden("GV-ME-05,05b", {"gamma": 2.0 * 0.05 / 0.3**2, "C_star": 52.631578947368425,
                            "G": 23.214679125648107, "slope_at_C_star": -0.9999997942600202,
                            "sigma1pct_C_star": 99.9000999000999, "sigma1pct_G100": 0.036769560868007145,
                            "sigma1pct_G110": 1.4886866197860191e-43, "r1e-6_G100": 99.97397132387061,
                            "crr5000_100y": 23.204933637236486, "crr5000_100y_q2": 26.838689370810588,
                            "crr20000_50y": 23.116086548627955},
           "R-exact (ME-25, ME-02)", ("ME-25", "ME-02"), "§6.4, §7.5", "S = K = 100, r 5%, sigma 30%"),
    Golden("GV-ME-06", {"q0": {"root": -1.1111111111111112, "S_star": 52.631578947368425, "value": 23.2146791256481},
                        "q2": {"root": -0.9005207062388081, "S_star": 47.38284109626817, "value": 26.85452506995361},
                        "q5": {"root": -0.6666666666666666, "S_star": 40.0, "value": 32.573011399138885},
                        "crr20000_200y": {0.02: 26.851847171602895, 0.05: 32.56615855196305}},
           "Derived", (), "§6.4", "S = K = 100, r 5%, sigma 30%"),
    Golden("GV-ME-07-09", {
        "W": {0.5: 1.0180472568487614e-58, 2.0: 9.428507058330838e-15, 3.0: 9.073458273394282e-10,
              5.0: 1.0419619402983097e-05, 20.0: 0.8142124803586119, 50.0: 14.20743081686329,
              60.0: 21.103374403510685, 100.0: 53.732099623675516, 200.0: 147.0964698826678,
              400.0: 343.47872385858125, 1e4: 9940.102952265599},
        "W_d1e-3": 99.98000078572005, "W_d1e-6": 99.99998000000036,
        "asymptote_gap_1e4": 0.10295226559901494, "W400_minus_340": 3.4787238585812474,
    }, "R-exact (ME-01, ME-10, ME-12, ME-20)", ("ME-01", "ME-10", "ME-12", "ME-20"), "§6.4",
           "r 5%, sigma 30%, d 3 (d/r = 60)"),
    Golden("GV-ME-10-13", {
        "eq55": {(100.0, 100.0, 1.0, 0.05, 0.30, 0.9, 0.0): 9.392775306930275,
                 (100.0, 100.0, 1.0, 0.05, 0.30, 0.9, 0.1): 12.19464553868577,
                 (110.0, 100.0, 1.0, 0.05, 0.30, 1.0, 0.0): 12.047826930637077,
                 (95.0, 100.0, 2.0, 0.05, 0.25, 0.9, 0.2): 14.684261684393462,
                 (100.0, 100.0, 1.0, 0.05, 0.30, 0.8, 0.2): 14.085176633818168},
        "vanilla_b0": 14.231254785985826, "S_at_B_plus": 8.848289567708889e-08, "tau1e-8": 5.000000050000011,
        "eq57": {(0.7, 100.0): 52.90392101720359, (0.5, 80.0): 50.340076700634846,
                 (0.5, 100.0): 76.85313219281774, (0.5, 150.0): 135.24853079880899,
                 (0.9, 100.0): 19.942715817624403},
        "eq55_vs_eq57_gap_tau300": 2.3181e-05,
    }, "R-exact (ME-03, ME-04, ME-19, ME-22, ME-25) / Corrected (ME.C08)",
           ("ME-03", "ME-04", "ME-19", "ME-22", "ME-25"), "§6.4", "K 100; eq55 key (S, K, tau, r, sigma, b, eta)"),
    Golden("GV-ME-14", {(100.0, 50.0, 50.0): 50.0, (60.0, 50.0, 50.0): 30.0, (150.0, 50.0, 50.0): 100.0,
                        (80.0, 50.0, 50.0): 40.0, (40.0, 50.0, 0.0): 0.0, (200.0, 100.0, 50.0): 100.0,
                        (120.0, 100.0, 50.0): 40.0, (120.0, 100.0, 100.0): 60.0},
           "R-exact / Corrected (ME-10 clarification)", ("ME-05", "ME-10"), "§6.4", "key (S, E, K_c)"),
    Golden("GV-ME-15-19", {
        "me06_K_1mP1": 4.877057549928598, "me06_pv": 2.8551154744093865, "me06_K_1mP001": 0.0499875020830709,
        "escrowed_spot": 147.1448845255906, "escrowed_bs": 53.16649577485701,
        "escrow_crr5000_am": 55.70689913497605, "escrow_crr5000_eu": 53.166630309721306,
        "div_025_K_1mP075": 3.6805582279178184, "div_025_crr5000": 53.06486662997375,
        "me08_P02": 0.951229424500714, "me08_P12": 1.030454533953517,
        "me08_crr4000": (60.0215, 58.4873), "me08_fwd_8_1_crr2000": 61.539115918873215,
        # (oracle CRR-2000 American, closed-form BS European); the oracle CRR-2000 European is
        # 47.54274642977385 (G10 note: the key names the lattice of the first element only)
        "flat_neg_rate_crr2000": (50.00162164832996, 47.54383646022487),
        "eq11_threshold_P1": 0.951229424500714,
        "eq11_am_minus_eu_S100": {94.0: 5.7606e-02, 95.0: 8.6935e-04, 95.2: 0.0, 96.0: 0.0},
    }, "R-exact / Derived", ("ME-06", "ME-07", "ME-08", "ME-16", "ME-26"), "§7.5",
           "S 150, K 100, T 1, r 5%, sigma 30%, D 3 at .99 (ME-06); curve forwards 8% / -3% (ME-08)"),
    Golden("GV-ME-20", {
        "kim_N1000": {1.0: 69.12405081408924, 0.5: 74.08861227388567, 0.1: 84.20275955739807,
                      0.9826: 69.25072055112277},
        "kim_N2000": {1.0: 69.12409790907752, 0.5: 74.08869908985635, 0.1: 84.20299270397064},
        "kim_N2000_q2": {1.0: 65.89745899934375, 0.5: 71.4595389630688, 0.9804: 66.0575711111964},
        "crr5000": {"price": 9.869797072841878, "earliest_step": 87, "earliest_tau": 0.9826,
                    "earliest_S_star": 69.13495377415127, 0.5: 73.67769124157665, 0.1: 83.67826590163546,
                    "spacing_05": 0.6251759411890506, "spacing_01": 0.7100336310837297},
        "crr5000_q2": {"earliest_step": 98, "earliest_tau": 0.9804, 0.5: 71.2189497384343},
        "crr20000": {0.5: 73.991, 0.1: 84.034},
    }, "Derived", (), "§7.5", "American put K 100, r 5%, sigma 30%, T 1"),
    # worst_inside: re-measured in the Phase 5 review (R3-F2) over 1222 European and 752 American
    # cells inside the validated domain (T <= 10, sigma sqrt(T) <= 2), r in [-1%, 15%], q in [0, 10%],
    # against BS / the CRR-2000/2001 mean: worst 1.0e-3 S (r 15%, sigma .6, T 10), stated as 1.1e-3;
    # the contract's 4.2e-4 was measured at (r, q) in {(5%, 0), (2%, 3%)} only.
    Golden("FDM-auto", {"am_put_100y_auto": 22.89522947681223, "am_put_100y_1601x8000": 23.203030300077913,
                        "eu_call_100y_auto": 99.79839033403935, "eu_call_100y_bs": 99.54140985596587,
                        "eu_call_1000y_auto": 113.63607445001682, "worst_inside": 1.1e-3,
                        "worst_outside": 6.7e-2},
           "Measured (defect)", ("ME-02",), "§0.3 M11, §7.4", "dlab finite_difference.price, read-only, pre-P5"),
    Golden("GV-ME-21-25", {
        "me09": {(100.0, 100.0, 1.0, 0.01, 0.06, 0.20): {"F": 6.056907832471934, "G": 10.346202573945208,
                                                         "lower": 5.06189120738874, "spec_upper": 6.056907832471936,
                                                         "adjusted_upper": 11.88045447404707},
                 (120.0, 100.0, 2.0, 0.02, 0.08, 0.25): {"F": 21.828660424752748, "G": 11.039099780628925,
                                                         "spec_upper": 1.8286604247527407,
                                                         "adjusted_upper": 19.571405748807393}},
        "discrete_bracket": {"F": 6.460751699129851, "G": 9.688129756112698, "PV": 4.477565484613921,
                             "upper_plus_pv": 10.938317183743765, "no_div_upper": 6.460751699129844},
        "weak_slopes": {"put": (50.0, 51.0), "call": (50.0, 49.0)},
        "ms28": {"eu_put": 201.21294047028414, "eu_call": 125.93796160019787},
        "b18_premia": (0.5166933858317524, 0.9227047540120825),
        "b9": {(0.0, 100.0): 99.54140985596587, (0.0, 1000.0): 100.0, (0.02, 100.0): 13.241598683778024},
        "b4_counterexamples": {"call": (42.615748112314435, 27.316878960882825),
                               "put": (45.12534186762472, 30.208607031816882)},
    }, "R-exact (ME-09, MS-28) / Derived", ("ME-09", "MS-28"), "§8.3", "CRR-5000 / escrowed CRR-4000 (oracle)"),
    Golden("GV-ME-26-28", {"bachelier_call": 107.4914161991277, "bachelier_put": 39.89422804014327,
                           "z_m100_a01": 3.8905918864131204, "z_m100_a05": 3.4807564043462422,
                           "three_se_false_alarm_100": 0.23688360375122075,
                           "b15_half_sum": 12.340919179085695, "b15_mc_basket": 11.1086,
                           "b15_basket": 11.113794258511016},
           "Derived", ("ME-21",), "§8.3",
           "Bachelier r 0, T 1, sigma_n 100; B15 basket S1 = S2 = 100, sigma (.2, .3), rho .5, r 5%, "
           "T 1, w (.5, .5), E 100: b15_basket exact (basket_call_2, review R5-08), b15_mc_basket "
           "the contract's 2e6-path MC documentation value"),
    Golden("Derived Greeks", {
        "eq52": {"delta": -0.2579408791738679, "gamma": 0.005445418560337211, "vega": 110.3735704669808,
                 "rho": -331.12071140094235},
        "q_put_q2": {"delta": -0.241830558817024, "gamma": 0.004596039844330562, "vega": 107.22353987843468,
                     "rho": -396.8945934486937, "epsilon": 188.05993453347412},
        "eq46": {"delta_100": 0.8768439257768816, "delta_20": 0.17343309443967725,
                 "gamma_100": 0.002073149176955585},
    }, "Derived (architect, FD-verified)", (), "§6.4", "S = K = 100, r 5%, sigma 30%; Eq. 46 d 3"),
    # ----------------------------------------------------------------- Black-Scholes (1973) (§9.3, §10)
    Golden("BS-structural", {
        "base": {"equity": 42.4669272031425, "debt": 57.53307279685751, "default_discount": 4.770989848854882,
                 "credit_spread": 0.01593333462937541, "riskless_debt": 62.30406264571239,
                 "N_d1": 0.8698946809369, "N_minus_d1": 0.13010531906309997, "dD_dF": 0.5565317611318439,
                 "elasticity_F": 0.7738599509146913, "q_default": 0.28539907351272154},
        "tiny_spread": {"put": 3.75721332121784e-10, "spread": 7.899699535061764e-12},
        "insolvent_spread": {1e-9: 4.971058494324058, 1e-12: 6.352609550120485, 1e-100: 46.87810718681569},
    }, "R-exact (catalog BS.C10) / Corrected (BS-25)", ("BS-06", "BS-12", "BS-15", "BS-25"), "§9.3",
           "base V 100, F 80, T 5, r 5%, sigma .25; tiny V 100, F 50, T 1, sigma .12; insolvent F 80, T 5"),
    Golden("BS-warrants", {"doubling_S10": 1.0842899486583883, "catalog_S15": 1.5715891896903575,
                           "bs13_m3": 0.8155532421756624},
           "R-exact (BS-01, BS-13, BS-18, BS-22) / Derived", ("BS-01", "BS-02", "BS-13", "BS-18", "BS-22"), "§9.3",
           "doubling S = K = 10, T 1, r 5%, sigma 30%; catalog S 15, K 20, T 2, sigma 40%"),
    Golden("BS-figure", {
        1.5: (0.09433288967183628, 1.060373416627323, 3.5901014196897094, 7.368077976952941,
              11.828906338700556, 21.51068558060369),
        0.75: (0.006668885219882736, 0.39257605033534837, 2.4181423460352303, 6.20571298707358,
               10.84824230178205, 20.741341034999888),
        0.25: (1.2132329625782072e-06, 0.03369941542784227, 1.3166168995984933, 5.3312066088673085,
               10.251345272470576, 20.24844504342561),
        "S": (10.0, 15.0, 20.0, 25.0, 30.0, 40.0),
        "tighter_offsets": (1.4451302734289428, 0.7361116455835637, 0.24844399012237117),
    }, "Derived (chosen parameters)", ("BS-20",), "§10", "K 20, r 5%, sigma 30% (chosen, footnote 4)"),
    Golden("BS-hedge", {
        "sigma": 0.6894665654718594, "C": 2.8339370960323897, "gamma": 0.038574969924118394,
        "equity": 9.33212580793522,
        "instantaneous": {5.0: -0.8592469143459969, -5.0: -1.0651817426471282, 1.0: -0.037717455024749214,
                          -1.0: -0.039429369054134966},
        "remainder": {5.0: 0.10512733375696304, -5.0: -0.10080749454416826, 1.0: 0.00085751489936918,
                      -1.0: -0.0008543991300165726},
        "one_sd": {1 / 12: (0.1013949019267798, -0.11582011672392734),
                   1 / 52: (0.011402740579236272, -0.012170089042113273),
                   1 / 252: (0.0010828538097429395, -0.0011154976558720388),
                   1 / 2520: (3.455421936952741e-05, -3.488057739149797e-05)},
        "bs24_r0_max_C": 3.0186481319989023, "bs24_five_dollar_x": 2.023057434529737,
        "bs24_five_dollar_rT": -1.75869861925124,
    }, "Derived / MC (BS-07 clarification)", ("BS-07", "BS-16", "BS-24"), "§5.2, §10",
           "illustration S 15, K 20, r 5%, T 1, Delta = 1/2 (contract §10 C8 definition)"),
    Golden("bsm defect", {"put_1e-12_1e6": 970445.5335485082, "put_1e-300_80": 77.63564268388065},
           "Measured (defect)", (), "§9.3", "sigma = 0, T 1, r .03; fixed at G0 (no warning)"),
]

#: contract Appendix A golden index, keyed by Appendix A id
GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
del _G
