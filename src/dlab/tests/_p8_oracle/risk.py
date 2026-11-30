"""P-scenario / VaR reference implementations for the Phase 8 tests (sub-gate G0-risk; contract §1.4).

Purpose
    The independent golden source for B9 (``dlab.exposure.p_scenarios``: the shock adapters, ``var_es`` and
    ``var_report``; ``viz.risk``). Ported from the contract reader script ``p8_design/heston93_var/
    var_goldens.py`` (contract Appendix B). numpy, scipy and the standard library only; nothing here imports
    ``dlab``. Contents:

    * the exact conditional-normal quantile mapping of a one-session log-return shock R ~ N(μ, σ²) into equity
      (``n_shares`` × S0) VaR / ES, with ES in closed form and by quadrature (a second method), and the
      simple-return normal case (RFSV with ``steps_per_day`` 1: σ_0 = e^{X0} is deterministic);
    * own Black-Scholes (call / put, continuous yield q) and its delta, gamma and theta (θ = ∂V/∂t per calendar
      year, AGENTS.md); a toy book (long ``n_calls`` calls, sticky-strike IV held, τ rolled by the horizon)
      revalued in full and at Taylor levels A (Δ·dS + Θ·h) and B (Δ·dS + ½Γ·dS² + Θ·h), plus the delta-only
      form (documentation only: ``var_report`` reports no delta-only VaR); VaR by the quantile mapping (the
      full and level-A P&L are increasing in R; level B is increasing for dS > −Δ/Γ, see Limitations), ES of
      every form by quadrature, the P&L CDF at a loss level (for F-band checks of sample VaR) and a vectorized
      revaluation of a scenario sample;
    * GARCH(1,1)-normal from a given origin state (no burn): the closed-form mean and variance of the h-session
      log return R_h = Σ(μ + ε_k), and an own Monte Carlo simulation (session loop) for the non-normal R_h
      reference (VR-G4);
    * the VR6 sample estimators, written as loops over the sorted sample: VaR = −X_(⌈nα⌉) (lower order
      statistic; numpy ``method="inverted_cdf"``), ES Acerbi-Tasche fractional form, the mean-of-worst-k ES and
      numpy-linear VaR (negative controls), a distribution-free VaR CI from binomial ranks with its exact
      coverage, and the asymptotic ES standard error;
    * the binomial F-band α ± z·√(α(1 − α)/n) for an empirical quantile;
    * Heston under P: E^P[v_h] and Var^P[v_h] in closed form (CIR), and the same two moments from the
      scaled noncentral χ² law of v_h (a second method);
    * the VR7 premium-financing component −base·(e^{r h} − 1).

Conventions
    Losses positive: VaR_α = −Q_α(PnL), ES_α = −E[PnL | PnL ≤ Q_α] (α the tail probability, e.g. .01 for 99%).
    Log-return shocks (GARCH, drift "log_return_per_session"): S1 = S0·e^R. Simple-return shocks (RFSV, drift
    "simple_per_session"): S1 = S0·(1 + R). Heston drift "continuous_annual". Horizons: ``h`` / ``horizon_years``
    in ACT/365F years (the τ roll), sessions as integers; nothing converts one into the other.

Equations
    R ~ N(μ, σ²), z_α = Φ⁻¹(α), q_α = μ + σ z_α
    equity (log): VaR = −N(e^{q_α} − 1), ES = −N(e^{μ + σ²/2} Φ(z_α − σ)/α − 1),  N = n_shares·S0
    equity (simple): VaR = −N(μ + σ z_α), ES = −N(μ − σ φ(z_α)/α)
    toy book: P&L(R) = n_calls·[C(S0 e^R, T − h) − C(S0, T)]; VaR = −P&L(q_α) when P&L is increasing in R;
        ES = −(1/α)∫_{−∞}^{q_α} P&L(x) φ((x − μ)/σ)/σ dx
    GARCH(1,1): σ²_{k+1} = ω + α_g ε_k² + β σ²_k, σ̄² = ω/(1 − α_g − β),
        E σ²_k = σ̄² + (α_g + β)^{k−1}(σ²_1 − σ̄²), E R_h = hμ, Var R_h = Σ_{k=1}^h E σ²_k
    VaR̂ = −X_(k), k = ⌈nα⌉ (float ceil, as numpy's inverted_cdf);
    ES_AT = −(Σ_{i≤⌊nα⌋} X_(i) + (nα − ⌊nα⌋) X_(⌊nα⌋+1))/(nα)
    VaR CI ranks: l = max(1, F_B⁻¹((1 − c)/2)), u = min(n, F_B⁻¹((1 + c)/2) + 1), B ~ Bin(n, α);
        P(X_(l) ≤ Q_α < X_(u)) = P(l ≤ B ≤ u − 1); loss CI [−X_(u), −X_(l)]
    ES SE (losses L = −X, v = VaR): √{[Var(L | L ≥ v) + (1 − α)(ES − v)²]/(nα)}
    CIR under P: E v_h = θ + (v0 − θ)e^{−κh};
        Var v_h = v0 ξ²/κ (e^{−κh} − e^{−2κh}) + θ ξ²/(2κ)(1 − e^{−κh})²
        v_h = c·χ'²(d, λ), c = ξ²(1 − e^{−κh})/(4κ), d = 4κθ/ξ², λ = v0 e^{−κh}/c
    financing (premium): −base·expm1(r h)

Units
    VaR, ES, P&L and financing in currency (price units × quantity). Returns decimal per session; variances
    decimal per session (GARCH) or per year (Heston). θ per calendar year.

Constants
    ``GOLDENS`` maps each numeric contract Appendix A id of this domain (VR-G1, VR-G2, VR-G3, VR-G4, VR-G6,
    VR-G7) to its setup, values (computed once with this module on numpy 2.5.5 / scipy 1.18.1; the reader's
    2e6-path GARCH reference and other MC numbers are "documentation", never asserted as exact), provenance
    label, ERRATA ids and contract section. ``recompute_golden(gid)`` regenerates every deterministic value;
    ``tests/infra/test_p8_oracle_risk.py`` compares them (rtol ≥ 1e-11 across venvs) and checks the contract's
    printed digits at their own precision (documentation). VR-G5 and VR-G8 … VR-G12 are rules / wiring rows
    with no oracle numbers (VR-G10's identity is ``financing_premium``).

Limitations
    Scalar parameters (sample estimators take 1-d arrays). Level-B VaR by the quantile mapping assumes the
    tail event {R ≤ q_α} maps to the lower P&L tail. Δ·dS + ½Γ·dS² turns up again below dS = −Δ/Γ (≈ −13.9 at
    the VR-G3 book, R ≈ −12σ) and returns to its q_α level only near dS ≈ −25 (R ≈ −23σ), so the mapping
    error is a probability < 1e-100. The toy book is long calls
    only (monotone P&L); non-monotone books need the sample route. The GARCH simulation is a Python loop over
    sessions (vectorized over paths; ≈ 0.3 s per 2e5 × 10). The float ceil in ⌈nα⌉ follows numpy (e.g. n 100,
    α .07 gives k 8 because 100·0.07 = 7.000000000000001); the estimator functions reproduce that on purpose.

Sources: Phase 8 interface contract §0.3 VR1–VR8, §1.4, §10.1, §10.2 (VR-G1 … VR-G7, VR-G10), Appendix A,
Appendix B; SPEC_heston_pq_box_rates §3.8, §8 Phase 4; catalog HP.C15; conventions §7; ERRATA HP-21, GP-09,
GP-16, GP-24, DO-17, RV-17, RV-22, GV-07.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import integrate, optimize, special, stats

__all__ = [
    "ALPHAS", "z_alpha",
    "normal_logret_quantile", "cn_equity_var_es", "cn_equity_es_quad", "simple_normal_var_es",
    "bs_price", "bs_greeks", "toy_book_pnl", "toy_book_var", "toy_book_es", "toy_book_pnl_cdf",
    "toy_book_report",
    "garch_h_moments", "garch_simulate_logret", "garch_sample_var_es",
    "var_order_stat", "es_acerbi_tasche", "es_mean_worst_k", "var_numpy_linear", "var_es_loop",
    "var_ci_ranks", "var_ci_coverage", "var_ci", "es_se",
    "quantile_band",
    "heston_p_mean_v", "heston_p_var_v", "heston_p_v_moments_ncx2",
    "financing_premium",
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
    "VR_G2_SETUP", "VR_G3_SETUP", "VR_G4_SETUP", "VR_G6_SETUP", "VR_G7_SETUP",
]

#: the contract's default tail probabilities (99%, 97.5%)
ALPHAS: tuple[float, ...] = (0.01, 0.025)


def z_alpha(alpha: float) -> float:
    """Standard normal quantile Φ⁻¹(α)."""
    return float(special.ndtri(alpha))


def _check_alpha(alpha: float) -> float:
    a = float(alpha)
    if not 0.0 < a < 0.5:
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha!r}")
    return a


# --------------------------------------------------------------------------------------------------------- #
# conditional-normal quantile mapping
# --------------------------------------------------------------------------------------------------------- #
def normal_logret_quantile(mu: float, sigma2: float, alpha: float) -> float:
    """q_α = μ + σ Φ⁻¹(α) of R ~ N(μ, σ²)."""
    return mu + math.sqrt(sigma2) * z_alpha(_check_alpha(alpha))


def cn_equity_var_es(mu: float, sigma2: float, alpha: float, *, S0: float = 100.0,
                     n_shares: float = 100.0) -> dict:
    """Exact VaR / ES of a long equity position under a log-return shock R ~ N(μ, σ²) (S1 = S0 e^R)."""
    a = _check_alpha(alpha)
    s = math.sqrt(sigma2)
    z = z_alpha(a)
    q = mu + s * z
    notional = n_shares * S0
    var = -notional * math.expm1(q)
    es = -notional * (math.exp(mu + 0.5 * sigma2) * float(special.ndtr(z - s)) / a - 1.0)
    return {"logret_quantile": q, "S_q": S0 * math.exp(q), "var": var, "es": es}


def cn_equity_es_quad(mu: float, sigma2: float, alpha: float, *, S0: float = 100.0,
                      n_shares: float = 100.0) -> float:
    """The same ES by quadrature of −(1/α)∫_{−∞}^{q} N(e^x − 1) φ dx (second method)."""
    a = _check_alpha(alpha)
    s = math.sqrt(sigma2)
    q = mu + s * z_alpha(a)
    f = lambda x: math.expm1(x) * math.exp(-0.5 * ((x - mu) / s) ** 2) / (s * math.sqrt(2.0 * math.pi))
    val, _ = integrate.quad(f, mu - 14.0 * s, q, epsabs=1e-15, epsrel=1e-13, limit=200)
    return -n_shares * S0 * val / a


def simple_normal_var_es(mu: float, sigma: float, alpha: float, *, S0: float = 100.0,
                         n_shares: float = 100.0) -> dict:
    """Exact VaR / ES of a long equity position under a simple-return shock R ~ N(μ, σ²) (S1 = S0(1 + R))."""
    a = _check_alpha(alpha)
    z = z_alpha(a)
    notional = n_shares * S0
    return {"return_quantile": mu + sigma * z, "var": -notional * (mu + sigma * z),
            "es": -notional * (mu - sigma * float(stats.norm.pdf(z)) / a)}


# --------------------------------------------------------------------------------------------------------- #
# own Black-Scholes and the toy book
# --------------------------------------------------------------------------------------------------------- #
def bs_price(S, K: float, T: float, r: float, sigma: float, q: float = 0.0, right: str = "call"):
    """Black-Scholes price with continuous yield q (array S allowed; T > 0)."""
    S = np.asarray(S, dtype=float)
    sq = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    if right == "call":
        out = S * math.exp(-q * T) * special.ndtr(d1) - K * math.exp(-r * T) * special.ndtr(d2)
    elif right == "put":
        out = K * math.exp(-r * T) * special.ndtr(-d2) - S * math.exp(-q * T) * special.ndtr(-d1)
    else:
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return float(out) if out.ndim == 0 else out


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, right: str = "call") -> dict:
    """Delta, gamma and theta (∂V/∂t per calendar year) of a European BS option."""
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    pdf = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    eq, er = math.exp(-q * T), math.exp(-r * T)
    gamma = eq * pdf / (S * sq)
    common = -S * eq * pdf * sigma / (2.0 * math.sqrt(T))
    if right == "call":
        delta = eq * float(special.ndtr(d1))
        theta = common + q * S * eq * float(special.ndtr(d1)) - r * K * er * float(special.ndtr(d2))
    elif right == "put":
        delta = -eq * float(special.ndtr(-d1))
        theta = common - q * S * eq * float(special.ndtr(-d1)) + r * K * er * float(special.ndtr(-d2))
    else:
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return {"delta": delta, "gamma": gamma, "theta": theta}


_LEVELS = ("full", "A", "B", "delta")


def toy_book_pnl(R, *, S0: float, K: float, T: float, r: float, iv: float, h: float, q: float = 0.0,
                 n_calls: float = 1.0, level: str = "full", shock: str = "log"):
    """P&L of ``n_calls`` long calls for return shock(s) R: full revaluation (sticky-strike IV, τ → T − h) or
    a Taylor level ("A": Δ dS + Θ h; "B": + ½Γ dS²; "delta": Δ dS only)."""
    R = np.asarray(R, dtype=float)
    if shock == "log":
        S1 = S0 * np.exp(R)
    elif shock == "simple":
        S1 = S0 * (1.0 + R)
    else:
        raise ValueError(f"shock must be 'log' or 'simple', got {shock!r}")
    dS = S1 - S0
    if level == "full":
        base = bs_price(S0, K, T, r, iv, q)
        out = np.asarray(bs_price(S1, K, T - h, r, iv, q), dtype=float) - base
    else:
        g = bs_greeks(S0, K, T, r, iv, q)
        if level == "A":
            out = g["delta"] * dS + g["theta"] * h
        elif level == "B":
            out = g["delta"] * dS + 0.5 * g["gamma"] * dS * dS + g["theta"] * h
        elif level == "delta":
            out = g["delta"] * dS
        else:
            raise ValueError(f"level must be one of {_LEVELS}, got {level!r}")
    out = n_calls * np.asarray(out, dtype=float)
    return float(out) if out.ndim == 0 else out


def toy_book_var(alpha: float, *, mu: float, sigma2: float, level: str = "full", **book) -> float:
    """VaR of the toy book by the quantile mapping VaR = −P&L(q_α) (log-return shock R ~ N(μ, σ²))."""
    return -toy_book_pnl(normal_logret_quantile(mu, sigma2, alpha), level=level, **book)


def toy_book_es(alpha: float, *, mu: float, sigma2: float, level: str = "full", **book) -> float:
    """ES of the toy book: −(1/α)∫_{−∞}^{q_α} P&L(x) φ dx by quadrature (log-return shock)."""
    a = _check_alpha(alpha)
    s = math.sqrt(sigma2)
    q = mu + s * z_alpha(a)
    f = lambda x: (toy_book_pnl(x, level=level, **book)
                   * math.exp(-0.5 * ((x - mu) / s) ** 2) / (s * math.sqrt(2.0 * math.pi)))
    val, _ = integrate.quad(f, mu - 12.0 * s, q, epsabs=1e-14, epsrel=1e-12, limit=200)
    return -val / a


def toy_book_pnl_cdf(x: float, *, mu: float, sigma2: float, **book) -> float:
    """P(full P&L ≤ x) for the long-call book (P&L increasing in R): Φ((R*(x) − μ)/σ), R* by brentq."""
    s = math.sqrt(sigma2)
    g = lambda R: toy_book_pnl(R, level="full", **book) - x
    lo, hi = mu - 40.0 * s, mu + 40.0 * s
    if g(lo) > 0.0:
        return 0.0
    if g(hi) < 0.0:
        return 1.0
    R_star = optimize.brentq(g, lo, hi, xtol=1e-15, rtol=4.0 * np.finfo(float).eps, maxiter=200)
    return float(special.ndtr((R_star - mu) / s))


def toy_book_report(alpha: float, *, mu: float, sigma2: float, **book) -> dict:
    """Every VR-G3 quantity at one α: S_q, VaR full / A / B / delta, ES full / A / B."""
    q = normal_logret_quantile(mu, sigma2, alpha)
    out = {"S_q": book["S0"] * math.exp(q)}
    for lev in _LEVELS:
        out[f"var_{lev}"] = toy_book_var(alpha, mu=mu, sigma2=sigma2, level=lev, **book)
    for lev in ("full", "A", "B"):
        out[f"es_{lev}"] = toy_book_es(alpha, mu=mu, sigma2=sigma2, level=lev, **book)
    return out


# --------------------------------------------------------------------------------------------------------- #
# GARCH(1,1)-normal from a given origin state
# --------------------------------------------------------------------------------------------------------- #
def garch_h_moments(*, omega: float, alpha_g: float, beta: float, mu: float, sigma2_1: float, H: int) -> dict:
    """Closed-form E R_H and Var R_H of the H-session log return (normal innovations, origin σ²_1 given)."""
    pers = alpha_g + beta
    if not pers < 1.0:
        raise ValueError("alpha_g + beta must be < 1")
    sbar2 = omega / (1.0 - pers)
    Ev = [sbar2 + pers ** (k - 1) * (sigma2_1 - sbar2) for k in range(1, H + 1)]
    return {"sbar2": sbar2, "mean": H * mu, "var": math.fsum(Ev), "E_sigma2": tuple(Ev)}


def garch_simulate_logret(n_paths: int, *, omega: float, alpha_g: float, beta: float, mu: float,
                          sigma2_1: float, H: int, seed) -> np.ndarray:
    """Own simulation of R_H = Σ_k (μ + ε_k), ε_k = σ_k z_k, σ²_{k+1} = ω + α_g ε_k² + β σ²_k (loop over k)."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    R = np.zeros(n_paths)
    v = np.full(n_paths, float(sigma2_1))
    for _ in range(H):
        e = np.sqrt(v) * rng.standard_normal(n_paths)
        R += mu + e
        v = omega + alpha_g * e * e + beta * v
    return R


def garch_sample_var_es(R, alpha: float, *, S0: float = 100.0, n_shares: float = 100.0) -> dict:
    """Equity VaR / ES of a sample of H-session log returns: VaR from the lower order statistic of R
    (−N expm1(R_(k))), ES as −N·mean(expm1(R)) over R ≤ R_(k) (the reader's estimator)."""
    a = _check_alpha(alpha)
    xs = np.sort(np.asarray(R, dtype=float))
    k = math.ceil(xs.size * a)
    qa = xs[k - 1]
    notional = n_shares * S0
    return {"logret_quantile": float(qa), "var": -notional * math.expm1(qa),
            "es": -notional * float(np.mean(np.expm1(xs[xs <= qa])))}


# --------------------------------------------------------------------------------------------------------- #
# VR6 sample estimators (loop forms)
# --------------------------------------------------------------------------------------------------------- #
def _sorted(pnl) -> list[float]:
    x = np.asarray(pnl, dtype=float).ravel()
    if x.size == 0 or not np.all(np.isfinite(x)):
        raise ValueError("pnl must be a non-empty finite sample")
    return sorted(float(v) for v in x)


def var_order_stat(pnl, alpha: float) -> float:
    """VaR = −X_(k), k = ⌈nα⌉ (float ceil; numpy ``quantile(method="inverted_cdf")``)."""
    a = _check_alpha(alpha)
    xs = _sorted(pnl)
    k = max(1, math.ceil(len(xs) * a))
    return -xs[k - 1]


def es_acerbi_tasche(pnl, alpha: float) -> float:
    """ES Acerbi-Tasche fractional form: −(Σ_{i≤⌊m⌋} X_(i) + (m − ⌊m⌋) X_(⌊m⌋+1))/m, m = nα (loop)."""
    a = _check_alpha(alpha)
    xs = _sorted(pnl)
    m = len(xs) * a
    fl = math.floor(m)
    acc = 0.0
    for i in range(fl):
        acc += xs[i]
    if m > fl:
        acc += (m - fl) * xs[fl]
    return -acc / m


def es_mean_worst_k(pnl, alpha: float) -> float:
    """Negative control: −mean of the k = ⌈nα⌉ worst outcomes (differs from Acerbi-Tasche when nα ∉ ℤ)."""
    a = _check_alpha(alpha)
    xs = _sorted(pnl)
    k = max(1, math.ceil(len(xs) * a))
    return -math.fsum(xs[:k]) / k


def var_numpy_linear(pnl, alpha: float) -> float:
    """Negative control: −numpy's default (linear) quantile."""
    return -float(np.quantile(np.asarray(pnl, dtype=float), _check_alpha(alpha)))


def var_es_loop(pnl, alphas: Sequence[float] = ALPHAS) -> dict:
    """{α: (VaR, ES_AT)} for each α."""
    return {float(a): (var_order_stat(pnl, a), es_acerbi_tasche(pnl, a)) for a in alphas}


def var_ci_ranks(n: int, alpha: float, ci_level: float = 0.95) -> tuple[int, int]:
    """1-based ranks (l, u) of the distribution-free CI [X_(l), X_(u)] for the α-quantile."""
    a = _check_alpha(alpha)
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must be in (0, 1)")
    lo = int(stats.binom.ppf(0.5 * (1.0 - ci_level), n, a))
    hi = int(stats.binom.ppf(0.5 * (1.0 + ci_level), n, a)) + 1
    return max(1, lo), min(n, hi)


def var_ci_coverage(n: int, alpha: float, ranks: tuple[int, int]) -> float:
    """Exact coverage P(l ≤ B ≤ u − 1), B ~ Bin(n, α), of the order-statistic CI with 1-based ranks (l, u)."""
    l, u = ranks
    return float(stats.binom.cdf(u - 1, n, alpha) - stats.binom.cdf(l - 1, n, alpha))


def var_ci(pnl, alpha: float, ci_level: float = 0.95) -> tuple[float, float]:
    """Loss-space VaR CI (−X_(u), −X_(l))."""
    xs = _sorted(pnl)
    l, u = var_ci_ranks(len(xs), alpha, ci_level)
    return -xs[u - 1], -xs[l - 1]


def es_se(pnl, alpha: float) -> float:
    """Asymptotic SE of the ES estimator: √{[Var(L | L ≥ v) + (1 − α)(ES − v)²]/(nα)}, L = −X, v = VaR̂,
    the conditional moments from the k = ⌈nα⌉ worst losses."""
    a = _check_alpha(alpha)
    xs = _sorted(pnl)
    n = len(xs)
    k = max(1, math.ceil(n * a))
    tail = [-x for x in xs[:k]]
    v = tail[-1]
    m = math.fsum(tail) / k
    var_t = math.fsum((t - m) ** 2 for t in tail) / max(k - 1, 1)
    return math.sqrt((var_t + (1.0 - a) * (m - v) ** 2) / (n * a))


def quantile_band(alpha: float, n: int, z: float = 4.0) -> tuple[float, float]:
    """Binomial F-band α ± z√(α(1 − α)/n) for F(VaR̂) of an empirical α-quantile."""
    se = math.sqrt(alpha * (1.0 - alpha) / n)
    return alpha - z * se, alpha + z * se


# --------------------------------------------------------------------------------------------------------- #
# Heston under P, financing
# --------------------------------------------------------------------------------------------------------- #
def heston_p_mean_v(*, kappa: float, theta: float, v0: float, h: float) -> float:
    """E^P[v_h] = θ + (v0 − θ) e^{−κh}."""
    return theta + (v0 - theta) * math.exp(-kappa * h)


def heston_p_var_v(*, kappa: float, theta: float, xi: float, v0: float, h: float) -> float:
    """Var^P[v_h] of the CIR variance."""
    e = math.exp(-kappa * h)
    return v0 * xi * xi / kappa * (e - e * e) + theta * xi * xi / (2.0 * kappa) * (1.0 - e) ** 2


def heston_p_v_moments_ncx2(*, kappa: float, theta: float, xi: float, v0: float, h: float) -> tuple[float, float]:
    """(mean, variance) of v_h from the scaled noncentral χ² law (scipy.stats.ncx2; second method)."""
    c = xi * xi * (-math.expm1(-kappa * h)) / (4.0 * kappa)
    d = 4.0 * kappa * theta / (xi * xi)
    lam = v0 * math.exp(-kappa * h) / c
    m, v = stats.ncx2.stats(d, lam, moments="mv")
    return float(c * m), float(c * c * v)


def financing_premium(base_value: float, r: float, h: float) -> float:
    """VR7 premium-financing component −base·(e^{r h} − 1)."""
    return -base_value * math.expm1(r * h)


# --------------------------------------------------------------------------------------------------------- #
# golden index
# --------------------------------------------------------------------------------------------------------- #
def _ro(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _ro(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_ro(v) for v in obj)
    return obj


class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full precision, computed
    once with this module; MC / reader numbers under "documentation"), provenance ``label``, ``errata`` ids,
    contract section ``where`` and ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[str, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = ""):
        self.id = id
        self.setup = _ro(setup)
        self.values = _ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


VR_G1_PNL = ("arange", -50.0, 50.0)
VR_G1_ALPHAS = (0.025, 0.01, 0.05)
VR_G2_SETUP: Mapping[str, float] = MappingProxyType({"mu": 3e-4, "sigma2": 1.5e-4, "S0": 100.0, "n_shares": 100.0})
VR_G3_BOOK: Mapping[str, float] = MappingProxyType(
    {"S0": 100.0, "K": 100.0, "T": 0.25, "r": 0.03, "iv": 0.20, "h": 1.0 / 365.0, "q": 0.0, "n_calls": 1.0})
VR_G3_SETUP: Mapping[str, Any] = MappingProxyType({"mu": 3e-4, "sigma2": 1.5e-4, "book": VR_G3_BOOK})
VR_G4_SETUP: Mapping[str, float] = MappingProxyType(
    {"omega": 2e-6, "alpha_g": 0.08, "beta": 0.90, "mu": 3e-4, "sigma2_1": 1.5e-4, "H": 10, "S0": 100.0,
     "n_shares": 100.0})
VR_G6_SETUP: Mapping[str, float] = MappingProxyType(
    {"X0": math.log(0.0125), "mu_simple": 3e-4, "S0": 100.0, "n_shares": 100.0, "steps_per_day": 1})
VR_G7_SETUP: Mapping[str, Any] = MappingProxyType(
    {"kappa": 3.0, "theta": 0.03, "v0": 0.04, "h": (1.0 / 252.0, 10.0 / 252.0, 1.0 / 365.0)})


def _t(a) -> tuple:
    return tuple(float(v) for v in np.asarray(a, dtype=float).ravel())


def _rc_VR_G1() -> dict:
    pnl = np.arange(VR_G1_PNL[1], VR_G1_PNL[2])
    return {f"a{a}": {"var": var_order_stat(pnl, a), "es": es_acerbi_tasche(pnl, a),
                      "es_mean_worst_k": es_mean_worst_k(pnl, a), "var_numpy_linear": var_numpy_linear(pnl, a)}
            for a in VR_G1_ALPHAS}


def _rc_VR_G2() -> dict:
    s = VR_G2_SETUP
    out = {}
    for a in ALPHAS:
        r = cn_equity_var_es(s["mu"], s["sigma2"], a, S0=s["S0"], n_shares=s["n_shares"])
        out[f"a{a}"] = {"logret_quantile": r["logret_quantile"], "var": r["var"], "es": r["es"]}
    return out


def _rc_VR_G3() -> dict:
    s = VR_G3_SETUP
    b = dict(s["book"])
    g = bs_greeks(b["S0"], b["K"], b["T"], b["r"], b["iv"], b["q"])
    out = {"base": bs_price(b["S0"], b["K"], b["T"], b["r"], b["iv"], b["q"]), "delta": g["delta"],
           "gamma": g["gamma"], "theta": g["theta"]}
    for a in ALPHAS:
        out[f"a{a}"] = toy_book_report(a, mu=s["mu"], sigma2=s["sigma2"], **b)
    return out


def _rc_VR_G4() -> dict:
    s = VR_G4_SETUP
    m = garch_h_moments(omega=s["omega"], alpha_g=s["alpha_g"], beta=s["beta"], mu=s["mu"],
                        sigma2_1=s["sigma2_1"], H=s["H"])
    notional = s["n_shares"] * s["S0"]
    shortcut = {f"a{a}": -notional * math.expm1(m["mean"] + math.sqrt(m["var"]) * z_alpha(a)) for a in ALPHAS}
    return {"sbar2": m["sbar2"], "mean": m["mean"], "var": m["var"], "normal_shortcut_var": shortcut}


def _rc_VR_G6() -> dict:
    s = VR_G6_SETUP
    sig = math.exp(s["X0"])
    return {f"a{a}": {k: v for k, v in simple_normal_var_es(s["mu_simple"], sig, a, S0=s["S0"],
                                                             n_shares=s["n_shares"]).items()
                      if k in ("var", "es")} for a in ALPHAS}


def _rc_VR_G7() -> dict:
    s = VR_G7_SETUP
    return {"E_v_h": _t([heston_p_mean_v(kappa=s["kappa"], theta=s["theta"], v0=s["v0"], h=h) for h in s["h"]])}


_RECOMPUTE = {"VR-G1": _rc_VR_G1, "VR-G2": _rc_VR_G2, "VR-G3": _rc_VR_G3, "VR-G4": _rc_VR_G4,
              "VR-G6": _rc_VR_G6, "VR-G7": _rc_VR_G7}
#: ids whose deterministic values ``recompute_golden`` regenerates (all numeric ids of this domain)
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute the deterministic part of ``GOLDENS[gid].values`` (everything except "documentation")."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no deterministic values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
_STORED: dict[str, dict] = {'VR-G1': {'a0.025': {'var': 48.0, 'es': 49.2, 'es_mean_worst_k': 49.0, 'var_numpy_linear': 47.525},
           'a0.01': {'var': 50.0, 'es': 50.0, 'es_mean_worst_k': 50.0, 'var_numpy_linear': 49.01},
           'a0.05': {'var': 46.0, 'es': 48.0, 'es_mean_worst_k': 48.0, 'var_numpy_linear': 45.05}},
 'VR-G2': {'a0.01': {'logret_quantile': -0.028191826278042457, 'var': 277.9814495046888, 'es': 318.17644315270564},
           'a0.025': {'logret_quantile': -0.023704558381776552,
                      'var': 234.25812200039937,
                      'es': 279.2603999237742}},
 'VR-G3': {'base': 4.3576193334575635,
           'delta': 0.5497382248301129,
           'gamma': 0.039583768694474955,
           'theta': -9.435239833381603,
           'a0.01': {'S_q': 97.22018550495312,
                     'var_full': 1.3972965031325586,
                     'var_A': 1.5540202580103386,
                     'var_B': 1.4010810718388023,
                     'var_delta': 1.5281702858640875,
                     'es_full': 1.5668278396538537,
                     'es_A': 1.7749875025615547,
                     'es_B': 1.5719429600507009},
           'a0.025': {'S_q': 97.65741877999601,
                      'var_full': 1.2024287132193976,
                      'var_A': 1.3136564135516062,
                      'var_B': 1.205044751620075,
                      'var_delta': 1.2878064414053552,
                      'es_full': 1.3995389397016489,
                      'es_A': 1.5610511373406302,
                      'es_B': 1.4034488160614615}},
 'VR-G4': {'sbar2': 9.999999999999991e-05,
           'mean': 0.0029999999999999996,
           'var': 0.0014573179827811326,
           'normal_shortcut_var': {'a0.01': 822.2952319341259, 'a0.025': 693.028039929445}},
 'VR-G6': {'a0.01': {'var': 287.7934842551052, 'es': 330.1517775432261},
           'a0.025': {'var': 241.9954980675069, 'es': 289.22534902517674}},
 'VR-G7': {'E_v_h': (0.03988165819411015, 0.03887765525206578, 0.039918145070108796)}}
#: GOLDENS_LITERALS_END


def _v(gid: str, documentation: Mapping[str, Any] | None = None) -> dict:
    out = dict(_STORED.get(gid, {}))
    if documentation is not None:
        out["documentation"] = documentation
    return out


_G: list[Golden] = [
    Golden("VR-G1", {"pnl": VR_G1_PNL, "alphas": VR_G1_ALPHAS}, _v("VR-G1"), "Derived [own]", (),
           "§10.2 VR-G1",
           "VR6 conventions on pnl = arange(−50, 50): VaR = −X_(⌈nα⌉), ES Acerbi-Tasche (49.2 at α .025, where "
           "the mean of the worst ⌈nα⌉ = 3 gives 49); numpy's default linear quantile gives 47.525 (negative "
           "control)."),
    Golden("VR-G2", dict(VR_G2_SETUP, alphas=ALPHAS, horizon_sessions=1), _v("VR-G2"),
           "R-exact [own] (conditional-normal mapping)", ("HP-21",), "§10.2 VR-G2",
           "GARCH h = 1 from a given origin: R ~ N(μ, σ²_next) exactly; ES closed form = quad. Sample checks "
           "use the binomial F-band α ± 4√(α(1 − α)/n)."),
    Golden("VR-G3", {"mu": VR_G3_SETUP["mu"], "sigma2": VR_G3_SETUP["sigma2"], **VR_G3_BOOK, "alphas": ALPHAS},
           _v("VR-G3", {"taylor_rule": "|B − full| ≤ 5e-3 (observed 3.8e-3 at 99%) and < |A − full| (0.157)",
                        "delta_only": "oracle documentation only, not a library output"}),
           "R-exact [own] (quantile mapping, own BS)", ("GP-09", "GP-16", "GP-24", "DO-17"), "§10.2 VR-G3",
           "Long 1 BS call, sticky-strike IV .2 held, τ rolled by h = 1/365; θ = ∂V/∂t per year; Taylor levels A "
           "(Δ dS + Θ h) and B (Δ dS + ½Γ dS² + Θ h); ES by quadrature over R ≤ q_α."),
    Golden("VR-G4", dict(VR_G4_SETUP, alphas=ALPHAS),
           _v("VR-G4", {"reader_mc_2e6": {"seed": 20261129, "mean": 2.974552e-3, "var": 1.456548e-3,
                                          "excess_kurtosis": 0.5426,
                                          "a0.01": {"logret_quantile": -0.089734, "var": 858.2536,
                                                    "es": 1013.2931},
                                          "a0.025": {"logret_quantile": -0.072889, "var": 702.9635,
                                                     "es": 867.0900}},
                        "shortcut_understates_by": "≈ 4%"}),
           "Derived [own] (closed-form moments) + MC reference", ("HP-21", "GV-07"), "§10.2 VR-G4",
           "Closed-form E R_10 / Var R_10 (normal innovations; GV-07 is the GJR persistence caveat for skewed laws). "
           "The 2e6-path VaR / ES are the reader's MC reference (documentation; numpy streams are not promised "
           "across versions); tests use the F-band against an oracle sample."),
    Golden("VR-G6", dict(VR_G6_SETUP, alphas=ALPHAS, horizon_sessions=1), _v("VR-G6"),
           "R-exact [own] (simple-return normal)", ("RV-17", "RV-22"), "§10.2 VR-G6",
           "RFSV with steps_per_day 1 and one session: σ_0 = e^{X0} = .0125 is deterministic, so the simple "
           "return is exactly N(μ, σ_0²) and P&L is linear in it."),
    Golden("VR-G7", VR_G7_SETUP, _v("VR-G7", {"mc_budget": "z_B·SE + 2% Euler budget"}),
           "R-exact [own] (CIR mean)", ("HP-21",), "§10.2 VR-G7",
           "E^P[v_h] under κ_P 3, θ_P .03, v0 .04 at h = 1/252, 10/252, 1/365 (the clock is explicit; HP-21 "
           "basis). Var^P[v_h] for SE bands via heston_p_var_v (ξ is the test's choice)."),
]

#: every numeric Appendix A id of this domain (VR-G5 and VR-G8 … VR-G12 are rules / wiring rows)
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)

GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
