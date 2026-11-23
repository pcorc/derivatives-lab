"""Monte Carlo engine — Model 3.

Purpose: European and discretely monitored Asian options under GBM by simulation, with
standard errors on every estimate, including every Greek.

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

Terminal sampling: S_T = S G, G = exp((r - q - sigma^2/2) T + sigma sqrt(T) Z).

Payoffs: European call/put; arithmetic & geometric Asian (discrete monitoring)
with the geometric closed form doubling as the arithmetic pricer's control
variate — the single most effective CV in the standard toolkit.

Greeks (opt-in, raw calculus: vega per 1.00 sigma, theta = dV/dt per calendar year, rho per
1.00 r), each with a standard error in ``diagnostics["greeks_stderr"]`` (same keys as the
GreekVector; scalars when K is scalar). Per-path estimators, with omega = +1 call / -1 put
and D = e^{-rT}:
- delta (pathwise):  D omega 1[ITM] G
- vega  (pathwise):  D omega 1[ITM] S G (sqrt(T) Z - sigma T)
- gamma, default ``gamma_method="pathwise_lr"`` (Glasserman 2004 §7.3, mixed pathwise /
  likelihood-ratio): D omega 1[ITM] (G / S) (Z / (sigma sqrt(T)) - 1). Chosen as default
  because it is unbiased with no bump and has the lower variance: at S = K = 100, T = 1,
  r = .05, sigma = .2, 200k antithetic paths, its SE is 7.4e-5 versus 2.4e-4 for the CRN
  difference with h = 1e-2 S, whose O(h^2) bias on the ATM gamma is -1.2e-4 relative at T = 1,
  -1.0% at T = 0.02 and -4.9% at T = 0.004.
  ``gamma_method="crn_fd"``: common-random-number second difference with h = 1e-2 S
  (ERRATA MS-10: h = 1e-4 S gave a 13% sd across seeds).
- theta: CRN central difference in T with h_T = min(max(1e-4, 1e-3 T), 0.01 T), so
  h_T <= 0.01 T and the stencil never crosses expiry (MS-23, MS-27: a step of T/2 leaves a ~3.4%
  bias on ATM theta); the half-step taken is in ``diagnostics["theta_h_T"]``.
- rho: CRN central difference with h_r = 1e-4.
Every difference divides by the step actually taken (``dlab._util.validate.central_bump``).
SEs come from per-path samples (per-path differences for the bumped Greeks), pair-averaged
under antithetic sampling; each sample is reduced to (mean, SE) as soon as it is built. Greeks
do not use the price's control variate. A NaN strike gives NaN price, Greeks and SEs in its own
cell (the ITM indicator alone would make them 0).

Deterministic cells: for S = 0, sigma <= 1e-12 or T <= 1e-12 (the thresholds of
``black_scholes``) S_T is deterministic, so ``price`` simulates nothing and returns
``black_scholes.price``'s closed-form limits with SE 0 (NaN where the value is NaN),
``diagnostics["sampling"] = "deterministic_limit"``: T -> 0 uses spot moneyness (payoff;
delta w 1[w(S - K) > 0], 1/2 at S = K; gamma = vega = rho = 0; theta w (qS - rK) 1[...] off the
strike and NaN at S = K, where it diverges); sigma -> 0 and S = 0 use forward moneyness (half
values at the forward kink). Every engine returns these same limits.

Inputs (conventions §5): ValueError for S < 0, K <= 0, T < 0, sigma < 0, an unknown ``right``,
``gamma_method`` or ``average``, n_paths not an integer >= 2 (>= 4 with antithetic),
n_fixings not an integer >= 1, and for an array S, T, r, sigma or q (every function here is
vectorized over K only; a 1-element array is rejected too). A NaN in S, T, r, sigma or q
gives NaN price, stderr, Greeks and Greek SEs plus ``diagnostics["error"] = "NaN input"``,
without raising or warning. ``asian_price`` and ``geometric_asian_closed_form`` apply the same
policy; at S = 0, sigma <= 1e-12 or T <= 1e-12 they return the discounted payoff of the
deterministic average (T = 0: the payoff of the spot fixing).

Units: S, K currency; T years (ACT/365F); r, q, sigma annualized decimals.

Sources: Glasserman (2004) §4.1-4.2 (antithetics, control variates), §7.2-7.3 (pathwise and
likelihood-ratio Greeks); specs §3.0, §3.3, §9; ERRATA MS-10 (MC gamma bump/LR, report SE),
MS-23 and MS-27 (theta step near expiry: never cross T = 0, h_T <= 0.01 T); conventions §2
(degenerate limits) and §5 (input policy); IMPLEMENTATION_PLAN Phase 1 (MC gamma bump and Greek
SE, clipped bumps divided by 2h).

Limitations: GBM only (the pathwise/LR weights use the lognormal density); European Greeks
only (no Asian Greeks); per path the pathwise-LR gamma equals the pathwise vega divided by
S^2 sigma T (the BS vega-gamma identity), so their errors are perfectly correlated and do not
count as independent evidence; the theta and rho bumps carry an O(h^2) bias (about 1e-5
relative near expiry, ~4e-9 for rho) that the SE does not include, which matters only where
the SE itself collapses (e.g. ATM rho with r - q - sigma^2/2 = 0 under antithetic sampling,
whose pair-average is constant: SE 7e-9 against a 1e-7 bump error); an odd n_paths with
antithetic sampling simulates n_paths - 1 paths; a T in (0, 1e-12] or sigma in (0, 1e-12] is
treated as 0 (the black_scholes thresholds); memory with ``greeks=True`` is about twice that of
the price alone (peak 166 MB vs 83 MB at 100k paths x 50 strikes) and scales as n_paths x n_K.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from .._util.validate import central_bump, check_lognormal_inputs, check_right
from ..core.result import GreekVector, PricingResult
from . import black_scholes as bs

_GAMMA_METHODS = ("pathwise_lr", "crn_fd")
_GREEK_NAMES = ("delta", "gamma", "vega", "theta", "rho")
_AVERAGES = ("arithmetic", "geometric")
_TINY = 1e-12  # degenerate thresholds on sigma and T, the same as black_scholes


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


def _check_n_paths(n_paths, antithetic: bool) -> int:
    n = int(n_paths)
    if n != n_paths or n < (4 if antithetic else 2):
        raise ValueError(f"n_paths must be an integer >= {4 if antithetic else 2}, got {n_paths!r}")
    return n


def _scalars(model: str, **kw) -> tuple[float, ...]:
    """Float-convert the non-strike inputs, which must be scalars (0-d): the engine vectorizes
    over K only. A 1-element array is rejected too (numpy 2 raises TypeError on float() of it,
    numpy 1.26 only warns), so the error is the same ValueError on every numpy."""
    out = []
    for name, v in kw.items():
        if np.ndim(v) != 0:
            raise ValueError(f"{name} must be a scalar: {model} is vectorized over K only "
                             f"(got shape {np.shape(v)})")
        out.append(float(v))
    return tuple(out)


def _zero_se(v) -> np.ndarray:
    """Standard error of a deterministic quantity: 0, NaN where the value itself is NaN."""
    v = np.asarray(v, dtype=float)
    return np.where(np.isnan(v), np.nan, 0.0)


def _nan_result(K: np.ndarray, greeks: bool, diag: dict) -> PricingResult:
    nan = np.full(K.shape, np.nan)
    gv = None
    if greeks:
        gv = GreekVector(**{g: nan.copy() for g in _GREEK_NAMES})
        diag["greeks_stderr"] = {g: nan.copy() for g in _GREEK_NAMES}
    return PricingResult(nan.copy(), gv, stderr=nan.copy(), diagnostics=diag)


def _deterministic_limit(S, K, T, r, sigma, q, right, greeks, diag) -> PricingResult:
    """S = 0, sigma <= 1e-12 or T <= 1e-12: S_T is deterministic and every estimator has zero
    variance, so return black_scholes's closed-form limits (the same numbers every engine
    returns there) with SE 0 (NaN where the value is NaN)."""
    ref = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
    px = np.asarray(ref.price, dtype=float)
    diag["sampling"] = "deterministic_limit"
    diag["deterministic_limit"] = (
        "S = 0, sigma <= 1e-12 or T <= 1e-12: S_T is deterministic; price and Greeks are the "
        "black_scholes closed-form limits (T -> 0: spot moneyness; sigma -> 0 or S = 0: forward "
        "moneyness), SE 0")
    if "warnings" in ref.diagnostics:
        diag["warnings"] = list(ref.diagnostics["warnings"])
    gv = None
    if greeks:
        gv = GreekVector(**{g: np.asarray(getattr(ref.greeks, g), dtype=float)
                            for g in _GREEK_NAMES})
        diag["greeks_stderr"] = {g: _zero_se(getattr(gv, g)) for g in _GREEK_NAMES}
        diag["greeks_method"] = {g: "closed_form_limit" for g in _GREEK_NAMES}
    return PricingResult(px, gv, stderr=_zero_se(px), diagnostics=diag)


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
    gamma_method: str = "pathwise_lr",
) -> PricingResult:
    """European option via exact GBM terminal sampling, vectorized over K.

    With ``greeks=True`` the GreekVector is filled and ``diagnostics["greeks_stderr"]`` holds a
    standard error for each Greek; ``gamma_method`` is ``"pathwise_lr"`` (default) or
    ``"crn_fd"`` (see the module docstring).
    """
    check_right(right)
    S, T, r, sigma, q = _scalars("monte_carlo.price", S=S, T=T, r=r, sigma=sigma, q=q)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma)
    if gamma_method not in _GAMMA_METHODS:
        raise ValueError(f"gamma_method must be one of {_GAMMA_METHODS}, got {gamma_method!r}")
    n_paths = _check_n_paths(n_paths, antithetic)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    n_eff = n_paths // 2 if antithetic else n_paths
    diag = {"model": "monte_carlo", "n_paths": n_paths, "n_effective": n_eff,
            "sampling": "exact_gbm_terminal", "antithetic": antithetic}

    if np.isnan([S, T, r, sigma, q]).any():
        diag["error"] = "NaN input"
        return _maybe_scalar(_nan_result(K, greeks, diag), K)
    if S == 0.0 or sigma <= _TINY or T <= _TINY:
        return _maybe_scalar(_deterministic_limit(S, K, T, r, sigma, q, right, greeks, diag), K)

    rng = _rng(seed)
    disc = np.exp(-r * T)

    if antithetic:
        M2 = n_paths // 2
        Z = rng.standard_normal(M2)
        ST_p = _terminal_exact(S, T, r, q, sigma, Z)
        ST_m = _terminal_exact(S, T, r, q, sigma, -Z)
        pay = 0.5 * (_payoff(ST_p, K, right) + _payoff(ST_m, K, right))  # pair-averages
        ST_for_cv = 0.5 * (ST_p + ST_m)
        Z_all = np.concatenate([Z, -Z])
    else:
        Z_all = rng.standard_normal(n_paths)
        ST_all = _terminal_exact(S, T, r, q, sigma, Z_all)
        pay = _payoff(ST_all, K, right)
        ST_for_cv = ST_all

    samples = disc * pay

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
        est, ses = _greeks(S, K, T, r, sigma, q, right, Z_all, antithetic, gamma_method, diag)
        nan_k = np.isnan(K)
        if nan_k.any():  # the ITM indicator is False for a NaN strike: keep that cell NaN
            est = {g: np.where(nan_k, np.nan, v) for g, v in est.items()}
            ses = {g: np.where(nan_k, np.nan, v) for g, v in ses.items()}
        gv = GreekVector(**est)
        diag["greeks_stderr"] = ses

    res = PricingResult(px, gv, stderr=se, diagnostics=diag)
    return _maybe_scalar(res, K)


def _greeks(S, K, T, r, sigma, q, right, Z_all, antithetic, gamma_method, diag):
    """Per-path Greek samples -> (estimates, standard errors), pair-averaged if antithetic.

    Called only for S > 0, sigma > 1e-12 and T > 1e-12 (the deterministic cells go to
    ``_deterministic_limit``). Each per-path sample is reduced to (mean, SE) as soon as it is
    built, so at most a few (n_paths, n_K) arrays are alive at once.
    """
    omega = 1.0 if right == "call" else -1.0
    sqT = np.sqrt(T)
    est, ses = {}, {}

    def reduce(name, x):
        if antithetic:
            M2 = x.shape[0] // 2
            x = 0.5 * (x[:M2] + x[M2:])
        est[name], ses[name] = _mean_se(x)

    def growth(T_, r_):
        return np.exp((r_ - q - 0.5 * sigma**2) * T_ + sigma * np.sqrt(T_) * Z_all)

    def disc_pay(T_, r_):  # per-path discounted payoff, (M, nK)
        return np.exp(-r_ * T_) * _payoff(S * growth(T_, r_), K, right)

    disc = np.exp(-r * T)
    G = growth(T, r)
    ST = S * G
    itm = (omega * (ST[:, None] - K[None, :]) > 0.0).astype(float)
    w = disc * omega * itm  # (M, nK)
    del itm

    reduce("delta", w * G[:, None])
    reduce("vega", w * (ST * (sqT * Z_all - sigma * T))[:, None])
    if gamma_method == "pathwise_lr":
        score = Z_all / (sigma * sqT) - 1.0
        reduce("gamma", w * ((G / S) * score)[:, None])
        gamma_label = "pathwise_lr"
    else:
        s_up, s_dn, s_w = central_bump(S, 1e-2 * S, lower=0.0)
        hs = 0.5 * s_w
        f = lambda s_: disc * _payoff(s_ * G, K, right)
        reduce("gamma", (f(s_up) - 2.0 * f(S) + f(s_dn)) / (hs * hs))
        gamma_label = f"crn_fd(h_S={hs:.4g})"
    del w

    hT = min(max(1e-4, 1e-3 * T), 0.01 * T)  # h_T <= 0.01 T: never crosses expiry (MS-23, MS-27)
    t_up, t_dn, t_w = central_bump(T, hT, lower=0.0)
    reduce("theta", -(disc_pay(t_up, r) - disc_pay(t_dn, r)) / t_w)
    r_up, r_dn, r_w = central_bump(r, 1e-4)
    reduce("rho", (disc_pay(T, r_up) - disc_pay(T, r_dn)) / r_w)

    est = {name: est[name] for name in _GREEK_NAMES}
    ses = {name: ses[name] for name in _GREEK_NAMES}
    diag["theta_h_T"] = t_w / 2.0
    diag["greeks_method"] = {
        "delta": "pathwise", "vega": "pathwise", "gamma": gamma_label,
        "theta": f"crn_fd(T in [{t_dn:.6g}, {t_up:.6g}])", "rho": f"crn_fd(h_r={r_w / 2:.3g})",
    }
    return est, ses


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


def _check_n_fixings(n_fixings) -> int:
    try:
        n = int(n_fixings)
    except (TypeError, ValueError):
        n = None
    if n is None or n != n_fixings or n < 1:
        raise ValueError(f"n_fixings must be an integer >= 1, got {n_fixings!r}")
    return n


def _deterministic_average(S, T, r, q, n, average) -> float:
    """Average of the n fixings S e^{(r - q) t_i}, t_i = i T / n, of a deterministic path
    (sigma = 0; also T = 0, where every fixing is S, and S = 0, where every fixing is 0)."""
    t = T * np.arange(1, n + 1) / n
    if average == "arithmetic":
        return S * float(np.mean(np.exp((r - q) * t)))
    return S * float(np.exp((r - q) * np.mean(t)))


def geometric_asian_closed_form(S, K, T, r, sigma, q=0.0, right="call", n_fixings=50):
    """Discrete-monitoring geometric-average Asian under GBM (equally spaced
    fixings t_i = i*T/n, i=1..n). log G is Normal(mu_G, sig_G^2):
      mu_G  = ln S + (r - q - sigma^2/2) * (T + dt)/2
      sig_G^2 = sigma^2 * dt * (n+1)(2n+1) / (6n)
    Input policy as ``asian_price`` (vectorized over K only). S = 0, sigma <= 1e-12 or
    T <= 1e-12: the geometric average is deterministic, S e^{(r - q)(T + dt)/2}, and the value is
    its discounted payoff (T = 0: the payoff of the spot fixing). NaN inputs give NaN.
    """
    check_right(right)
    S, T, r, sigma, q = _scalars("monte_carlo.geometric_asian_closed_form",
                                 S=S, T=T, r=r, sigma=sigma, q=q)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma)
    n = _check_n_fixings(n_fixings)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    w = 1.0 if right == "call" else -1.0
    if np.isnan([S, T, r, sigma, q]).any():
        v = np.full(K.shape, np.nan)
    elif S == 0.0 or sigma <= _TINY or T <= _TINY:
        avg = _deterministic_average(S, T, r, q, n, "geometric")
        v = np.exp(-r * T) * np.maximum(w * (avg - K), 0.0)
    else:
        dt = T / n
        mu = np.log(S) + (r - q - 0.5 * sigma**2) * (T + dt) / 2.0
        s2 = sigma**2 * dt * (n + 1) * (2 * n + 1) / (6.0 * n)
        sg = np.sqrt(s2)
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
    closed form as control variate (same fixing dates -> exact CV mean).

    Input policy (conventions §5): ValueError for S < 0, K <= 0, T < 0, sigma < 0, an unknown
    ``right`` or ``average``, n_fixings not an integer >= 1, n_paths not an integer >= 2
    (>= 4 with antithetic), and array S, T, r, sigma or q (vectorized over K only). S = 0,
    sigma <= 1e-12 or T <= 1e-12 return the discounted payoff of the deterministic average with
    SE 0 (T = 0: the payoff of the spot fixing); NaN inputs give NaN plus ``diagnostics['error']``
    (a NaN strike: NaN in its own cell).
    """
    check_right(right)
    S, T, r, sigma, q = _scalars("monte_carlo.asian_price", S=S, T=T, r=r, sigma=sigma, q=q)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma)
    if average not in _AVERAGES:
        raise ValueError("average must be 'arithmetic' or 'geometric'")
    n_fixings = _check_n_fixings(n_fixings)
    n_paths = _check_n_paths(n_paths, antithetic)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    diag = {"model": "monte_carlo_asian", "average": average, "n_fixings": n_fixings,
            "n_paths": n_paths, "antithetic": antithetic}
    sign = 1.0 if right == "call" else -1.0

    if np.isnan([S, T, r, sigma, q]).any():
        diag["error"] = "NaN input"
        nan = np.full(K.shape, np.nan)
        return _maybe_scalar(PricingResult(nan, stderr=nan.copy(), diagnostics=diag), K)
    if S == 0.0 or sigma <= _TINY or T <= _TINY:
        avg = _deterministic_average(S, T, r, q, n_fixings, average)
        px = np.exp(-r * T) * np.maximum(sign * (avg - K), 0.0)
        diag["deterministic_limit"] = ("S = 0, sigma <= 1e-12 or T <= 1e-12: the fixings are "
                                       "deterministic; discounted payoff of their average, SE 0")
        return _maybe_scalar(PricingResult(px, stderr=_zero_se(px), diagnostics=diag), K)

    rng = _rng(seed)
    paths = gbm_paths(S, T, r, q, sigma, n_paths, n_fixings, rng, antithetic)
    disc = np.exp(-r * T)
    A = paths.mean(axis=1)
    G = np.exp(np.log(paths).mean(axis=1))
    pay_A = np.maximum(sign * (A[:, None] - K[None, :]), 0.0)
    pay_G = np.maximum(sign * (G[:, None] - K[None, :]), 0.0)

    if antithetic:  # pair-average before SE
        M2 = n_paths // 2
        pay_A = 0.5 * (pay_A[:M2] + pay_A[M2:])
        pay_G = 0.5 * (pay_G[:M2] + pay_G[M2:])

    if average == "geometric":
        px, se = _mean_se(disc * pay_G)
        diag["closed_form_check"] = geometric_asian_closed_form(S, K, T, r, sigma, q, right,
                                                                n_fixings)
    elif control_variate:
        geo_cf = np.atleast_1d(geometric_asian_closed_form(S, K, T, r, sigma, q, right, n_fixings))
        adj = disc * (pay_A - pay_G) + geo_cf[None, :]
        px, se = _mean_se(adj)
        diag["control_variate"] = "geometric_asian_closed_form"
    else:
        px, se = _mean_se(disc * pay_A)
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
        ses = res.diagnostics.get("greeks_stderr")
        if ses is not None:
            res.diagnostics["greeks_stderr"] = {k: float(np.asarray(v).ravel()[0])
                                                for k, v in ses.items()}
    return res
