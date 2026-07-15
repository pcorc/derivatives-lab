"""Merton (1976) jump-diffusion — Model 7 (implemented before Heston in file
order; numbering follows the master doc).

Series price = Poisson-weighted ladder of Black-Scholes prices.

Bug-catalog carry-forwards (#13-15, master doc §8.4):
- Poisson weights computed RECURSIVELY (w_k = w_{k-1} * lam'T / k), never via
  factorials (overflow at k ~ 170) — and never via np.math (removed in numpy
  2.0).
- ADAPTIVE truncation: sum until cumulative Poisson mass >= 1 - 1e-12 (with a
  hard cap), instead of a fixed n=40 that silently fails for large lam*T.
  Truncation diagnostics are returned.
- NAMED dual parameterization: the log-jump mean mu_j vs. the mean gross jump
  size m = exp(mu_j + delta^2/2) is the classic silent-disagreement bug across
  references. The API takes mu_j; converters are exported; diagnostics echo
  both.

MC cross-check: EXACT terminal sampling (N ~ Poisson(lam*T), aggregate jump
~ Normal(N*mu_j, N*delta^2), compensated drift) — no time discretization.
Greeks: delta/gamma/vega series-analytic; theta/rho central bumps (they hit
w_k, sigma_k, r_k simultaneously — bumps are the honest route).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..core.result import GreekVector, PricingResult
from . import black_scholes as bs

_MASS_TOL = 1e-12
_K_CAP = 400


def m_from_mu_j(mu_j: float, delta: float) -> float:
    """Mean gross jump size E[J] = exp(mu_j + delta^2/2)."""
    return float(np.exp(mu_j + 0.5 * delta**2))


def mu_j_from_m(m: float, delta: float) -> float:
    """Log-jump mean from mean gross jump size."""
    return float(np.log(m) - 0.5 * delta**2)


def _weights(lam_prime_T: float):
    w = np.exp(-lam_prime_T)
    k, cum = 0, w
    ws = [w]
    while cum < 1.0 - _MASS_TOL and k < _K_CAP:
        k += 1
        w = w * lam_prime_T / k
        ws.append(w)
        cum += w
    return np.asarray(ws), cum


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
    """European option under Merton jump-diffusion (series form).
    lam: jump intensity (per year); mu_j: mean of log jump size; delta: std of
    log jump size. Vectorized over K."""
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    S, T, r, sigma, q = (float(x) for x in (S, T, r, sigma, q))
    m = m_from_mu_j(mu_j, delta)
    if T <= 1e-12 or lam < 0:
        res = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
        res.diagnostics["model"] = "merton_jump"
        return _maybe_scalar(res, K)

    lamp = lam * m
    ws, mass = _weights(lamp * T)
    ks = np.arange(ws.size, dtype=float)
    sigma_k = np.sqrt(sigma**2 + ks * delta**2 / T)            # (nk,)
    r_k = r - lam * (m - 1.0) + ks * np.log(m) / T             # (nk,)

    # inner BS vectorized over (k, K)
    Sk = S
    Kk = K[None, :]
    Tk = T
    d1 = (np.log(Sk / Kk) + (r_k[:, None] - q + 0.5 * sigma_k[:, None] ** 2) * Tk) / (
        sigma_k[:, None] * np.sqrt(Tk)
    )
    d2 = d1 - sigma_k[:, None] * np.sqrt(Tk)
    df_r = np.exp(-r_k[:, None] * Tk)
    df_q = np.exp(-q * Tk)
    if right == "call":
        inner = Sk * df_q * norm.cdf(d1) - Kk * df_r * norm.cdf(d2)
    else:
        inner = Kk * df_r * norm.cdf(-d2) - Sk * df_q * norm.cdf(-d1)
    px = np.einsum("k,kn->n", ws, inner)

    diag = {
        "model": "merton_jump",
        "n_terms": int(ws.size),
        "poisson_mass_captured": float(mass),
        "mu_j": mu_j,
        "mean_gross_jump_m": m,
        "lam_prime": lamp,
    }
    if mass < 1.0 - 1e-9:
        diag["truncation_warning"] = f"captured mass {mass:.12f} < 1 - 1e-9 (k cap {_K_CAP})"

    gv = None
    if greeks:
        phi1 = norm.pdf(d1)
        if right == "call":
            delta_k = df_q * norm.cdf(d1)
        else:
            delta_k = -df_q * norm.cdf(-d1)
        gamma_k = df_q * phi1 / (Sk * sigma_k[:, None] * np.sqrt(Tk))
        # vega wrt the DIFFUSION sigma: dsigma_k/dsigma = sigma / sigma_k
        vega_k = Sk * df_q * phi1 * np.sqrt(Tk) * (sigma / sigma_k[:, None])
        delta_ = np.einsum("k,kn->n", ws, delta_k)
        gamma_ = np.einsum("k,kn->n", ws, gamma_k)
        vega_ = np.einsum("k,kn->n", ws, vega_k)
        hT_, hr = max(1e-4, 1e-3 * T), 1e-4
        up_t = np.asarray(price(S, K, T + hT_, r, sigma, q, right, lam, mu_j, delta).price)
        dn_t = np.asarray(price(S, K, max(T - hT_, 1e-8), r, sigma, q, right, lam, mu_j, delta).price)
        theta_ = -(up_t - dn_t) / (2 * hT_)
        up_r = np.asarray(price(S, K, T, r + hr, sigma, q, right, lam, mu_j, delta).price)
        dn_r = np.asarray(price(S, K, T, r - hr, sigma, q, right, lam, mu_j, delta).price)
        rho_ = (up_r - dn_r) / (2 * hr)
        gv = GreekVector(delta=delta_, gamma=gamma_, vega=vega_, theta=theta_, rho=rho_)

    res = PricingResult(px, gv, diagnostics=diag)
    return _maybe_scalar(res, K)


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
    seed=None,
) -> PricingResult:
    """Exact-terminal Monte Carlo under Merton dynamics (independent
    cross-check for the series — the two must agree within MC error)."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    S, T, r, sigma, q = (float(x) for x in (S, T, r, sigma, q))
    m = m_from_mu_j(mu_j, delta)
    N = rng.poisson(lam * T, size=n_paths)
    Z1 = rng.standard_normal(n_paths)
    Z2 = rng.standard_normal(n_paths)
    jump = N * mu_j + np.sqrt(N) * delta * Z2
    xT = (
        np.log(S)
        + (r - q - 0.5 * sigma**2 - lam * (m - 1.0)) * T
        + sigma * np.sqrt(T) * Z1
        + jump
    )
    ST = np.exp(xT)
    sign = 1.0 if right == "call" else -1.0
    pay = np.exp(-r * T) * np.maximum(sign * (ST[:, None] - K[None, :]), 0.0)
    px = pay.mean(axis=0)
    se = pay.std(axis=0, ddof=1) / np.sqrt(n_paths)
    res = PricingResult(
        px, stderr=se,
        diagnostics={"model": "merton_jump_mc", "sampling": "exact_terminal",
                     "n_paths": n_paths, "mean_gross_jump_m": m},
    )
    return _maybe_scalar(res, K)


def _maybe_scalar(res: PricingResult, K: np.ndarray) -> PricingResult:
    if K.size == 1:
        res.price = float(np.asarray(res.price).ravel()[0])
        if res.stderr is not None:
            res.stderr = float(np.asarray(res.stderr).ravel()[0])
        if res.greeks is not None:
            for f in ("delta", "gamma", "vega", "theta", "rho"):
                v = getattr(res.greeks, f)
                if v is not None:
                    setattr(res.greeks, f, float(np.asarray(v).ravel()[0]))
    return res
