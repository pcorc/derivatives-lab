"""Monte Carlo engine — Model 3.

Bug-catalog carry-forwards baked in (#4-6, master doc §4.4):
- Every estimator returns (price, stderr, n_effective); a MC price without an
  error bar is a rumor.
- Antithetic SE is computed over PAIR-AVERAGES (effective M/2), never pooled
  draws.
- European GBM uses EXACT terminal sampling (one normal per path) and says so
  — no "Euler" mislabeling; exact-vs-Euler matters enormously off GBM.
- Deterministic: everything takes a seed / numpy Generator.
- Calls AND puts share code paths (the reference NameError lived in an
  untested put branch).

Payoffs: European call/put; arithmetic & geometric Asian (discrete monitoring)
with the geometric closed form doubling as the arithmetic pricer's control
variate — the single most effective CV in the standard toolkit.
Greeks (opt-in): pathwise delta & vega for Europeans under GBM; gamma/theta/
rho by common-random-number central bumps.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..core.result import GreekVector, PricingResult


def _rng(seed) -> np.random.Generator:
    return seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)


def _terminal_exact(S, T, r, q, sigma, Z):
    return S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * Z)


def _payoff(ST, K, right):
    sign = 1.0 if right == "call" else -1.0
    return np.maximum(sign * (ST[:, None] - K[None, :]), 0.0)  # (M, nK)


def _mean_se(samples):  # samples: (M, nK)
    m = samples.mean(axis=0)
    se = samples.std(axis=0, ddof=1) / np.sqrt(samples.shape[0])
    return m, se


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    n_paths: int = 100_000,
    antithetic: bool = True,
    control_variate: bool = True,
    seed=None,
    greeks: bool = False,
) -> PricingResult:
    """European option via exact GBM terminal sampling, vectorized over K."""
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    rng = _rng(seed)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    S, T, r, sigma, q = (float(x) for x in (S, T, r, sigma, q))
    disc = np.exp(-r * T)

    if antithetic:
        M2 = n_paths // 2
        Z = rng.standard_normal(M2)
        ST_p = _terminal_exact(S, T, r, q, sigma, Z)
        ST_m = _terminal_exact(S, T, r, q, sigma, -Z)
        pay = 0.5 * (_payoff(ST_p, K, right) + _payoff(ST_m, K, right))  # pair-averages
        ST_for_cv = 0.5 * (ST_p + ST_m)
        ST_all = np.concatenate([ST_p, ST_m])
        Z_all = np.concatenate([Z, -Z])
        n_eff = M2
    else:
        Z_all = rng.standard_normal(n_paths)
        ST_all = _terminal_exact(S, T, r, q, sigma, Z_all)
        pay = _payoff(ST_all, K, right)
        ST_for_cv = ST_all
        n_eff = n_paths

    samples = disc * pay
    diag = {"model": "monte_carlo", "n_paths": n_paths, "n_effective": n_eff,
            "sampling": "exact_gbm_terminal", "antithetic": antithetic}

    if control_variate:
        # CV: discounted terminal spot, known mean S * e^{-qT} (martingale check
        # for free — its sample mean drifting from that is a drift bug).
        X = disc * ST_for_cv
        EX = S * np.exp(-q * T)
        Xc = X - EX
        varX = Xc.var(ddof=1)
        if varX > 0:
            beta = (Xc[:, None] * (samples - samples.mean(axis=0))).mean(axis=0) / varX
            samples = samples - beta[None, :] * Xc[:, None]
            diag["cv_beta"] = beta if beta.size > 1 else float(beta[0])
        diag["control_variate"] = "discounted_terminal_spot"

    px, se = _mean_se(samples)

    gv = None
    if greeks:
        sign = 1.0 if right == "call" else -1.0
        itm = (sign * (ST_all[:, None] - K[None, :])) > 0
        # Pathwise delta: e^{-rT} E[1_itm * sign * dST/dS], dST/dS = ST/S
        delta = disc * np.mean(itm * sign * (ST_all[:, None] / S), axis=0)
        # Pathwise vega: dST/dsigma = ST * (sqrt(T) Z - sigma T)
        dSTdsig = ST_all * (np.sqrt(T) * Z_all - sigma * T)
        vega = disc * np.mean(itm * sign * dSTdsig[:, None], axis=0)
        # gamma / theta / rho: CRN central bumps (digital pathwise breaks gamma)
        hS, hT_, hr = 1e-4 * S, max(1e-4, 1e-3 * T), 1e-4

        def reval(S_, T_, r_):
            STp = _terminal_exact(S_, T_, r_, q, sigma, Z_all)
            return np.exp(-r_ * T_) * _payoff(STp, K, right).mean(axis=0)

        gamma = (reval(S + hS, T, r) - 2 * reval(S, T, r) + reval(S - hS, T, r)) / hS**2
        theta = -(reval(S, T + hT_, r) - reval(S, max(T - hT_, 1e-8), r)) / (2 * hT_)
        rho_ = (reval(S, T, r + hr) - reval(S, T, r - hr)) / (2 * hr)
        gv = GreekVector(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho_)

    res = PricingResult(px, gv, stderr=se, diagnostics=diag)
    return _maybe_scalar(res, K)


# --------------------------------------------------------------------------
# Path engine + Asians
# --------------------------------------------------------------------------

def gbm_paths(S, T, r, q, sigma, n_paths, n_steps, rng, antithetic=False):
    """Exact log-space stepping (per-step draw is exact for GBM). Returns the
    monitored path S_{t_1..t_n}, shape (n_paths, n_steps)."""
    dt = T / n_steps
    M = n_paths // 2 if antithetic else n_paths
    Z = rng.standard_normal((M, n_steps))
    if antithetic:
        Z = np.concatenate([Z, -Z], axis=0)
    incr = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    return S * np.exp(np.cumsum(incr, axis=1))


def geometric_asian_closed_form(S, K, T, r, sigma, q=0.0, right="call", n_fixings=50):
    """Discrete-monitoring geometric-average Asian under GBM (equally spaced
    fixings t_i = i*T/n, i=1..n). log G is Normal(mu_G, sig_G^2):
      mu_G  = ln S + (r - q - sigma^2/2) * (T + dt)/2
      sig_G^2 = sigma^2 * dt * (n+1)(2n+1) / (6n)
    """
    n = n_fixings
    dt = T / n
    mu = np.log(S) + (r - q - 0.5 * sigma**2) * (T + dt) / 2.0
    s2 = sigma**2 * dt * (n + 1) * (2 * n + 1) / (6.0 * n)
    sg = np.sqrt(s2)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    d1 = (mu + s2 - np.log(K)) / sg
    d2 = d1 - sg
    fwd = np.exp(mu + 0.5 * s2)
    disc = np.exp(-r * T)
    if right == "call":
        v = disc * (fwd * norm.cdf(d1) - K * norm.cdf(d2))
    else:
        v = disc * (K * norm.cdf(-d2) - fwd * norm.cdf(-d1))
    return v if v.size > 1 else float(v[0])


def asian_price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    average: str = "arithmetic",
    n_fixings: int = 50,
    n_paths: int = 50_000,
    antithetic: bool = True,
    control_variate: bool = True,
    seed=None,
) -> PricingResult:
    """Discrete-monitoring average-price Asian. Arithmetic uses the geometric
    closed form as control variate (same fixing dates -> exact CV mean)."""
    rng = _rng(seed)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    S, T, r, sigma, q = (float(x) for x in (S, T, r, sigma, q))
    paths = gbm_paths(S, T, r, q, sigma, n_paths, n_fixings, rng, antithetic)
    disc = np.exp(-r * T)
    sign = 1.0 if right == "call" else -1.0
    A = paths.mean(axis=1)
    G = np.exp(np.log(paths).mean(axis=1))
    pay_A = np.maximum(sign * (A[:, None] - K[None, :]), 0.0)
    pay_G = np.maximum(sign * (G[:, None] - K[None, :]), 0.0)

    if antithetic:  # pair-average before SE
        M2 = n_paths // 2
        pay_A = 0.5 * (pay_A[:M2] + pay_A[M2:])
        pay_G = 0.5 * (pay_G[:M2] + pay_G[M2:])

    diag = {"model": "monte_carlo_asian", "average": average, "n_fixings": n_fixings,
            "n_paths": n_paths, "antithetic": antithetic}
    if average == "geometric":
        px, se = _mean_se(disc * pay_G)
        diag["closed_form_check"] = geometric_asian_closed_form(S, K, T, r, sigma, q, right, n_fixings)
    elif average == "arithmetic":
        if control_variate:
            geo_cf = np.atleast_1d(geometric_asian_closed_form(S, K, T, r, sigma, q, right, n_fixings))
            adj = disc * (pay_A - pay_G) + geo_cf[None, :]
            px, se = _mean_se(adj)
            diag["control_variate"] = "geometric_asian_closed_form"
        else:
            px, se = _mean_se(disc * pay_A)
    else:
        raise ValueError("average must be 'arithmetic' or 'geometric'")
    res = PricingResult(px, stderr=se, diagnostics=diag)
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
