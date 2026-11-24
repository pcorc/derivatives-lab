"""Merton (1976) jump-diffusion — Model 7 (implemented before Heston in file
order; numbering follows the master doc).

Purpose: European call/put prices (vectorized over K) and raw-calculus Greeks under
Merton's lognormal jump-diffusion, plus an exact-terminal Monte Carlo cross-check.

Dynamics under Q: dS/S = (r - q - lam (m - 1)) dt + sigma dW + (J - 1) dN, with
N ~ Poisson(lam), ln J ~ Normal(mu_j, delta^2), mean gross jump m = exp(mu_j + delta^2/2).

Series price (Merton 1976, eq. 19): V = sum_k P'_k BS(S, K, T, r_k, sigma_k, q), with
  sigma_k^2 = sigma^2 + k delta^2 / T,   r_k = r - lam (m - 1) + k ln(m) / T,
  P'_k = Poisson(k; lam' T),   lam' = lam m.
Evaluated in the algebraically identical two-leg form (P'_k e^{-r_k T} = e^{-rT} P_k):
  call = S e^{-qT} sum_k P'_k N(d1_k) - K e^{-rT} sum_k P_k N(d2_k),   P_k = Poisson(k; lam T),
  put  = K e^{-rT} sum_k P_k N(-d2_k) - S e^{-qT} sum_k P'_k N(-d1_k),
so no e^{-r_k T} factor can overflow or underflow for large k |ln m|.

Numerics (plan Phase 1; ERRATA MS-03, MS-26):
- Poisson weights in LOG space with a saddle-point (deviance) form of
  -mu + k ln mu - lgamma(k+1) that avoids cancellation at large mu; never e^{-lam'T}
  (subnormal from ~708, zero beyond ~745) and never factorials or np.math. mu = 0 (lam'T when
  m underflows) is a unit mass at k = 0; a subnormal mu stays finite; no RuntimeWarning.
- ln m enters r_k as mu_j + delta^2/2 directly, so a mean gross jump m that underflows to 0
  (mu_j + delta^2/2 < ~-745) gives the finite "jump kills the stock" limit (call = BS at rate
  r + lam) instead of 0 * ln 0 = NaN.
- Window around the Poisson modes of BOTH legs (MS-26; MS-03 alone uses lam'T): the spot leg is
  weighted by Poisson(lam'T) and the strike leg by Poisson(lam T), which sits to the RIGHT of
  lam'T when m < 1 and to the LEFT when m > 1, so k in [k_lo, k_hi] with
  k_hi = max over mu in {lam'T, lam T} of ceil(mu + 10 sqrt(mu)) + 20 and
  k_lo = min over mu of max(0, floor(mu - 10 sqrt(mu)) - 20). The excluded Poisson mass is below
  2e-23 for 1e-6 <= mu <= 1e6 (checked against scipy.stats.poisson), and the captured weights
  sum to 1 within 5e-15 for every mu up to 2.4e7 tested. Diagnostics report the window and the
  captured mass of both legs (``truncation_warning`` if either is below 1 - 1e-12). The window
  is one contiguous range, so its length k_hi - k_lo + 1 is about
  |lam'T - lam T| + 10 (sqrt(lam'T) + sqrt(lam T)) + 41 (when neither lower bound is floored
  at 0); above 100,000 terms (or for a non-finite lam'T) the price is NaN plus ``error``.
- Inner Black-Scholes legs handle sigma_k sqrt(T) = 0 with forward moneyness (0.5 at the
  money) and S = 0 (call 0, put K e^{-rT}).
- Dual parameterization: the API takes the log-jump mean mu_j; ``m_from_mu_j`` /
  ``mu_j_from_m`` convert; diagnostics echo both.

Phase 2 contract (owner decisions R1-R3, lead defaults D-inf / D-measure):
- R1 return shapes (``dlab._util.arrays.finalize``): a 0-d strike (every other input must be
  0-d) gives Python floats for price, stderr and every Greek; an array strike of any shape
  (including (1,) and 2-D) gives float64 arrays of the strike's shape (Phase 1 collapsed a
  one-element strike to floats and could not take a 2-D strike).
- D-measure: ``measure = "Q-model:merton"`` on every result; ``model_id = "merton"`` (series,
  also on the lam = 0 / T = 0 branches delegated to ``black_scholes.price``, whose delegated
  diagnostics keep ``model = "merton_jump"``) or ``"merton_mc"``.
- R2: T <= 1e-12 delegates to black_scholes, so gamma at S = K is NaN with its warning. In the
  series, a zero-variance leg (sigma = 0 with k = 0, or sigma = delta = 0) sitting exactly at its
  forward kink ln(F_k / K) = 0 puts a Dirac mass into gamma: that strike's gamma is NaN and
  ``diagnostics["warnings"]`` says so (Phase 1: the leg silently contributed 0). Vega there is
  the one-sided sigma -> 0+ limit, which adds P'_k S e^{-qT} sqrt(T) phi(0) for that leg (Phase 1
  dropped it; the change is continuous with sigma = 1e-9, tested). Delta, theta and rho keep the
  half value at the kink.
- R3: ``price_mc`` seeds via ``dlab._util.rng.make_rng`` with default ``DEFAULT_SEED`` (= 0);
  ``seed=None`` draws entropy recorded in ``diagnostics["seed"]`` (``seed_drawn`` True).
- D-inf: +/-inf in S, K, T, r, sigma, q, lam, mu_j or delta raises ValueError naming the argument
  ("lam must be finite or NaN ..."); ``n_paths`` must be an integer >= 2 (inf, NaN, 2.5, strings
  raise; Phase 1 raised OverflowError for inf and silently truncated 2.5 to 2).

Inputs: ValueError for S < 0, K <= 0, T < 0, sigma < 0, lam < 0, delta < 0, non-finite
lam / mu_j / delta, unknown ``right``, and for an array S, T, r, sigma, q, lam, mu_j or delta
(vectorized over K only; a 1-element array is rejected too). lam = 0 returns
``black_scholes.price`` exactly (also for T <= 1e-12, the payoff). NaN in S, T, r, sigma, q,
lam, mu_j or delta gives NaN outputs (price, Greeks; ``price_mc`` also its stderr) plus
``diagnostics["error"] = "NaN input"``, without raising or warning; NaN strikes give NaN in their
own cells. A mean gross jump m that overflows (mu_j + delta^2/2 > ~709.8) makes lam'T and the
drift compensator lam (m - 1) infinite: ``price`` and ``price_mc`` both return NaN plus
``diagnostics["error"]``.

Greeks (raw calculus; vega per 1.00 of the DIFFUSION sigma, theta = dV/dt per calendar
year): delta, gamma, vega series-analytic; theta and rho by central bumps of the series
(they move w_k, sigma_k and r_k together). Theta uses h_T = min(max(1e-4, 1e-3 T), 0.01 T),
so h_T <= 0.01 T (MS-27) and the stencil never crosses expiry (MS-23); the half-step taken is
in ``diagnostics["theta_h_T"]``. Every bump divides by the step actually taken
(``dlab._util.validate.central_bump``).

Units: S, K in currency; T in years (ACT/365F); r, q, lam per year continuously
compounded; sigma, delta annualized / per-jump log std; prices in currency.

Sources: Merton (1976) eq. 19; specs §3.6, §4.15, §6.6, §9; ERRATA MS-03 (cap on lam'T,
log weights), MS-26 (the window must cover both the lam'T spot leg and the lam T strike leg, at
both edges; the m < 1 case), MS-04 (14.5006 anchor), MS-17 (delta -> 0 is a Poisson mixture),
MS-23 and MS-27 (theta step near expiry: never cross T = 0, h_T <= 0.01 T); conventions §5
(input policy); IMPLEMENTATION_PLAN Phase 1 (Merton log-weights, lam'T cap, lam < 0 error,
clipped bumps), Phase 2; Phase 2 interface contract §0 (R1, R2, R3), §1 (D-inf, D-measure), §9.

Limitations: vectorized over K only (S, T, r, sigma, q and the jump parameters are scalars);
European exercise only; theta/rho carry O(h^2) bump error (about 1.2e-5 relative for ATM theta
near expiry, ~1e-8 at T = 1); the series returns NaN (with ``diagnostics["error"]``) once the
two-leg window exceeds 100,000 terms: about lam'T > 2.5e7 when m = 1, but much earlier when m
is far from 1 because the window spans both modes (lam = 1, mu_j = 12: lam'T = 1.6e5,
lam T = 1, 167,636 terms; lam = 2e5, mu_j = -0.7: 107,859 terms); lam = 0 and T <= 1e-12
inherit ``black_scholes.price``'s input policy and degenerate-limit Greeks; the MC cross-check
samples N ~ Poisson(lam T) per path, so its cost does not grow with lam'T but its variance does
with the total jump variance lam T (mu_j^2 + delta^2).
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln
from scipy.stats import norm

from .._util.rng import DEFAULT_SEED, make_rng
from .._util.validate import (
    central_bump,
    check_finite_or_nan,
    check_lognormal_inputs,
    check_right,
)
from ..core.result import GreekVector, PricingResult
from . import black_scholes as bs
from .monte_carlo import _check_count, _r1, _scalars, _strikes

_MEASURE = "Q-model:merton"
_GREEK_NAMES = ("delta", "gamma", "vega", "theta", "rho")
_PHI0 = 1.0 / np.sqrt(2.0 * np.pi)
_MASS_TOL = 1e-12
_MAX_TERMS = 100_000
_T_EPS = 1e-12
_LN_2PI = float(np.log(2.0 * np.pi))
# Stirling-series coefficients for stirlerr(n) = ln n! - [(n + 1/2) ln n - n + ln(2 pi)/2]
_S0, _S1, _S2, _S3, _S4 = 1 / 12, 1 / 360, 1 / 1260, 1 / 1680, 1 / 1188


def m_from_mu_j(mu_j: float, delta: float) -> float:
    """Mean gross jump size E[J] = exp(mu_j + delta^2/2) (inf, without a warning, when it
    overflows; the pricers then return NaN plus ``diagnostics["error"]``)."""
    with np.errstate(over="ignore"):
        return float(np.exp(mu_j + 0.5 * delta**2))


def mu_j_from_m(m: float, delta: float) -> float:
    """Log-jump mean from mean gross jump size."""
    return float(np.log(m) - 0.5 * delta**2)


def _stirlerr(n: np.ndarray) -> np.ndarray:
    """ln n! - [(n + 1/2) ln n - n + ln(2 pi)/2] for n >= 1 (series for n > 15, exact below)."""
    out = np.empty_like(n)
    small = n <= 15.0
    ns = n[small]
    out[small] = gammaln(ns + 1.0) - (ns + 0.5) * np.log(ns) + ns - 0.5 * _LN_2PI
    nl = n[~small]
    n2 = nl * nl
    out[~small] = (_S0 - (_S1 - (_S2 - (_S3 - _S4 / n2) / n2) / n2) / n2) / nl
    return out


def _log_poisson_pmf(k, mu: float) -> np.ndarray:
    """ln Poisson(k; mu) = -mu + k ln mu - lgamma(k+1), evaluated without cancellation.

    For k >= 1 uses the saddle-point form (Loader 2000):
      -ln(2 pi k)/2 - [k ln(k/mu) - k + mu] - stirlerr(k),
    with the deviance term written as mu [(1+t) log1p(t) - t], t = (k - mu)/mu, whose absolute
    error is O(eps |k - mu|) rather than O(eps mu ln mu); for k > 2 mu it is k (ln k - ln mu) - k
    + mu, which stays finite for a subnormal mu. mu = 0 (lam'T when m underflows) is a unit mass
    at k = 0. No RuntimeWarning for any mu >= 0.
    """
    k = np.asarray(k, dtype=float)
    mu = float(mu)
    if mu == 0.0:
        return np.where(k == 0.0, 0.0, -np.inf)
    out = np.empty_like(k)
    zero = k == 0.0
    out[zero] = -mu
    kk = k[~zero]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        t = (kk - mu) / mu
        near = np.abs(t) <= 1.0
        dev = np.where(near, mu * ((1.0 + t) * np.log1p(np.where(near, t, 0.0)) - t),
                       kk * (np.log(kk) - np.log(mu)) - kk + mu)
    out[~zero] = -0.5 * (_LN_2PI + np.log(kk)) - dev - _stirlerr(kk)
    return out


def _window_bounds(mu: float) -> tuple[int, int]:
    sd = np.sqrt(mu)
    return max(0, int(np.floor(mu - 10.0 * sd)) - 20), int(np.ceil(mu + 10.0 * sd)) + 20


def _nan_result(K: np.ndarray, greeks: bool, diag: dict, model_id: str = "merton") -> PricingResult:
    nan = np.full(K.shape, np.nan)
    gv = None
    if greeks:
        gv = GreekVector(delta=nan.copy(), gamma=nan.copy(), vega=nan.copy(),
                         theta=nan.copy(), rho=nan.copy())
    return PricingResult(nan, gv, diagnostics=diag, measure=_MEASURE, model_id=model_id)


def _validate(S, K, T, r, sigma, q, lam, mu_j, delta, right) -> None:
    check_right(right)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma, r=r, q=q)
    check_finite_or_nan(lam=lam, mu_j=mu_j, delta=delta)   # D-inf: "lam must be finite or NaN"
    if lam < 0:
        raise ValueError(f"jump intensity lam must be >= 0, got {lam!r}")
    if delta < 0:
        raise ValueError(f"jump log-size std delta must be >= 0, got {delta!r}")


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    lam: float = 0.5,
    mu_j: float = -0.05,
    delta: float = 0.15,
    greeks: bool = False,
) -> PricingResult:
    """European option under Merton jump-diffusion (series form), vectorized over K.

    lam: jump intensity (per year, >= 0); mu_j: mean of the log jump size; delta: std of the
    log jump size (>= 0). Returns measure ``"Q-model:merton"``, model_id ``"merton"`` (also on
    the lam = 0 / T = 0 branches delegated to black_scholes) and R1 shapes. See the module
    docstring for equations, numerics and limitations.
    """
    S, T, r, sigma, q, lam, mu_j, delta = _scalars(
        "merton.price", S=S, T=T, r=r, sigma=sigma, q=q, lam=lam, mu_j=mu_j, delta=delta)
    K, K_shape = _strikes(K)
    _validate(S, K, T, r, sigma, q, lam, mu_j, delta, right)

    m = m_from_mu_j(mu_j, delta)
    log_m = mu_j + 0.5 * delta**2  # ln m exactly, also where m underflows to 0
    diag = {"model": "merton_jump", "mu_j": mu_j, "mean_gross_jump_m": m, "lam_prime": lam * m}

    if np.isnan([S, T, r, sigma, q, lam, mu_j, delta]).any():
        diag["error"] = "NaN input"
        return _r1(_nan_result(K, greeks, diag), K_shape)

    if lam == 0.0 or T <= _T_EPS:
        # lam = 0 is Black-Scholes exactly; T -> 0 is the payoff (jumps cannot occur).
        return _r1(_delegate_bs(S, K, T, r, sigma, q, right, greeks, lam, m, diag), K_shape)

    mu_s, mu_k = lam * m * T, lam * T  # spot-leg Poisson(lam'T), strike-leg Poisson(lam T)
    diag.update({"lam_T": mu_k, "lam_prime_T": mu_s})
    if not (np.isfinite(mu_s) and np.isfinite(mu_k)):
        diag["error"] = "non-finite lam'T or lam T"
        return _r1(_nan_result(K, greeks, diag), K_shape)
    lo_s, hi_s = _window_bounds(mu_s)
    lo_k, hi_k = _window_bounds(mu_k)
    k_lo, k_hi = min(lo_s, lo_k), max(hi_s, hi_k)  # both legs, both edges (MS-03, MS-26)
    n_terms = k_hi - k_lo + 1
    if n_terms > _MAX_TERMS:
        diag.update({"k_window": (float(k_lo), float(k_hi)), "n_terms": float(n_terms)})
        diag["error"] = (f"series window of {float(n_terms):.4g} terms exceeds {_MAX_TERMS} "
                         f"(lam'T = {mu_s:.4g}, lam T = {mu_k:.4g}); returning NaN")
        return _r1(_nan_result(K, greeks, diag), K_shape)
    diag.update({"k_window": (k_lo, k_hi), "n_terms": n_terms})

    ks = np.arange(k_lo, k_hi + 1, dtype=float)
    w_s = np.exp(_log_poisson_pmf(ks, mu_s))  # P'_k
    w_k = np.exp(_log_poisson_pmf(ks, mu_k))  # P_k
    mass_s, mass_k = float(w_s.sum()), float(w_k.sum())
    mass = min(mass_s, mass_k)
    diag.update({"poisson_mass_captured": mass, "poisson_mass_spot_leg": mass_s,
                 "poisson_mass_strike_leg": mass_k})
    if mass < 1.0 - _MASS_TOL:
        diag["truncation_warning"] = (f"captured Poisson mass {mass:.15f} < 1 - {_MASS_TOL:g} "
                                      f"over k in [{k_lo}, {k_hi}]")

    sqT = np.sqrt(T)
    sigma_k = np.sqrt(sigma**2 + ks * delta**2 / T)  # (nk,)
    v = (sigma_k * sqT)[:, None]  # total std of the k-th leg, (nk, 1)
    live = v > 0.0
    # log forward moneyness ln(F_k / K), F_k = S e^{(r_k - q) T}; r_k T written without 1/T
    rkT = (r - lam * (m - 1.0)) * T + ks * log_m
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(S / K)[None, :] + (rkT - q * T)[:, None]  # (nk, nK); -inf when S = 0
        vs = np.where(live, v, 1.0)
        d1 = np.where(live, (x + 0.5 * v * v) / vs, 0.0)
        d2 = d1 - np.where(live, v, 0.0)
    omega = 1.0 if right == "call" else -1.0
    # sigma_k sqrt(T) = 0: N(omega d) -> 1[omega x > 0] (0.5 at the forward), NaN stays NaN
    step = np.where(np.isnan(x), np.nan, np.where(omega * x > 0, 1.0, np.where(x == 0, 0.5, 0.0)))
    N1 = np.where(live, norm.cdf(omega * d1), step)  # N(omega d1_k)
    N2 = np.where(live, norm.cdf(omega * d2), step)  # N(omega d2_k)
    df_q, df_r = np.exp(-q * T), np.exp(-r * T)
    leg_s = w_s @ N1
    leg_k = w_k @ N2
    px = omega * (S * df_q * leg_s - K * df_r * leg_k)

    gv = None
    if greeks:
        phi = np.where(live, norm.pdf(d1), 0.0)
        delta_ = omega * df_q * leg_s
        if S > 0.0:
            gamma_ = df_q * (w_s @ (phi / (S * vs)))
        else:
            gamma_ = np.zeros_like(px)
        # R2: a zero-variance leg (sigma_k sqrt(T) = 0, i.e. sigma = 0 and k = 0 or delta = 0)
        # exactly at its forward kink x_k = 0 puts a Dirac mass e^{-qT} P'_k delta(x_k) into
        # gamma: NaN plus a warning (before: that leg's contribution was silently 0).
        kink = ~live & (x == 0.0) & (w_s[:, None] > 0.0)            # (nk, nK)
        dirac = np.any(kink, axis=0) & (S > 0.0)
        if np.any(dirac):
            gamma_ = np.where(dirac, np.nan, gamma_)
            diag.setdefault("warnings", []).append(
                f"sigma = 0: at {int(np.count_nonzero(dirac))} strike(s) a zero-variance leg sits "
                "exactly at its forward kink, so gamma is a Dirac mass there and is reported as "
                "NaN (R2); vega is the one-sided sigma -> 0+ limit")
        # vega wrt the DIFFUSION sigma: d sigma_k / d sigma = sigma / sigma_k, whose limit is 1
        # where sigma_k = 0 (then sigma = 0 and sigma_k = sigma); a zero-variance leg at its kink
        # contributes its one-sided sigma -> 0+ limit S e^{-qT} sqrt(T) phi(0) (before: 0)
        dsk = np.where(sigma_k > 0.0, sigma / np.where(sigma_k > 0.0, sigma_k, 1.0), 1.0)
        phi_v = np.where(kink, _PHI0, phi)
        vega_ = S * df_q * sqT * ((w_s * dsk) @ phi_v)
        kw = dict(lam=lam, mu_j=mu_j, delta=delta)
        hT = min(max(1e-4, 1e-3 * T), 0.01 * T)  # h_T <= 0.01 T, never crosses expiry (MS-27)
        t_up, t_dn, t_w = central_bump(T, hT, lower=0.0)
        up_t = np.asarray(price(S, K, t_up, r, sigma, q, right, **kw).price)
        dn_t = np.asarray(price(S, K, t_dn, r, sigma, q, right, **kw).price)
        theta_ = -(up_t - dn_t) / t_w
        r_up, r_dn, r_w = central_bump(r, 1e-4)
        up_r = np.asarray(price(S, K, T, r_up, sigma, q, right, **kw).price)
        dn_r = np.asarray(price(S, K, T, r_dn, sigma, q, right, **kw).price)
        rho_ = (up_r - dn_r) / r_w
        gv = GreekVector(delta=delta_, gamma=gamma_, vega=vega_, theta=theta_, rho=rho_)
        diag["theta_h_T"] = t_w / 2.0
        diag["greeks_method"] = {"delta": "series_analytic", "gamma": "series_analytic",
                                 "vega": "series_analytic",
                                 "theta": f"central_bump(h_T={t_w / 2:.3g})",
                                 "rho": f"central_bump(h_r={r_w / 2:.3g})"}

    res = PricingResult(px, gv, diagnostics=diag, measure=_MEASURE, model_id="merton")
    return _r1(res, K_shape)


def _delegate_bs(S, K, T, r, sigma, q, right, greeks, lam, m, diag) -> PricingResult:
    """lam = 0 or T <= 1e-12: black_scholes.price exactly (incl. its R2 NaN gamma and warning at
    Dirac cells), relabelled as Merton's result. Only the five Greeks the series branch
    computes are kept, so the GreekVector has the same fields on every branch; black_scholes's
    diagnostics are kept under Merton's (``model`` stays "merton_jump"; a delegated
    ``measure`` key is overwritten so it equals the field)."""
    ref = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
    d = dict(ref.diagnostics)
    d.update(diag)
    d.update({"n_terms": 1, "k_window": (0, 0), "poisson_mass_captured": 1.0,
              "lam_T": lam * T, "lam_prime_T": lam * m * T})
    if "measure" in d:
        d["measure"] = _MEASURE
    d.pop("model_id", None)
    gv = None
    if greeks:
        gv = GreekVector(**{g: np.asarray(getattr(ref.greeks, g), dtype=float).reshape(K.shape)
                            for g in _GREEK_NAMES})
    px = np.asarray(ref.price, dtype=float).reshape(K.shape)
    return PricingResult(px, gv, diagnostics=d, measure=_MEASURE, model_id="merton")


def price_mc(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    lam: float = 0.5,
    mu_j: float = -0.05,
    delta: float = 0.15,
    n_paths: int = 200_000,
    seed=DEFAULT_SEED,
) -> PricingResult:
    """Exact-terminal Monte Carlo under Merton dynamics (independent cross-check for the
    series — the two must agree within MC error).

    N ~ Poisson(lam T), aggregate log jump ~ Normal(N mu_j, N delta^2), compensated drift;
    no time discretization. Returns price and stderr (iid paths), measure ``"Q-model:merton"``,
    model_id ``"merton_mc"``, R1 shapes. ``n_paths`` must be an integer >= 2. ``seed`` defaults
    to ``DEFAULT_SEED`` (= 0, reproducible); ``None`` draws fresh entropy recorded in
    ``diagnostics["seed"]``; a Generator is used in place (recorded as "generator").
    """
    S, T, r, sigma, q, lam, mu_j, delta = _scalars(
        "merton.price_mc", S=S, T=T, r=r, sigma=sigma, q=q, lam=lam, mu_j=mu_j, delta=delta)
    K, K_shape = _strikes(K)
    _validate(S, K, T, r, sigma, q, lam, mu_j, delta, right)
    n_paths = _check_count("n_paths", n_paths, 2)
    rng, seed_info = make_rng(seed)
    m = m_from_mu_j(mu_j, delta)
    diag = {"model": "merton_jump_mc", "sampling": "exact_terminal", "n_paths": n_paths,
            "mean_gross_jump_m": m, **seed_info}
    error = None
    if np.isnan([S, T, r, sigma, q, lam, mu_j, delta]).any():
        error = "NaN input"
    elif not np.isfinite(lam * m * T):  # the compensator lam (m - 1) is infinite, as in price
        error = "non-finite lam'T or lam T"
    if error is not None:
        diag["error"] = error
        res = _nan_result(K, False, diag, model_id="merton_mc")
        res.stderr = np.full(K.shape, np.nan)
        return _r1(res, K_shape)
    N = rng.poisson(lam * T, size=n_paths)
    Z1 = rng.standard_normal(n_paths)
    Z2 = rng.standard_normal(n_paths)
    jump = N * mu_j + np.sqrt(N) * delta * Z2
    G = np.exp(
        (r - q - 0.5 * sigma**2 - lam * (m - 1.0)) * T
        + sigma * np.sqrt(T) * Z1
        + jump
    )
    ST = S * G
    sign = 1.0 if right == "call" else -1.0
    pay = np.exp(-r * T) * np.maximum(sign * (ST[:, None] - K[None, :]), 0.0)
    px = pay.mean(axis=0)
    se = pay.std(axis=0, ddof=1) / np.sqrt(n_paths)
    res = PricingResult(px, stderr=se, diagnostics=diag, measure=_MEASURE, model_id="merton_mc")
    return _r1(res, K_shape)
