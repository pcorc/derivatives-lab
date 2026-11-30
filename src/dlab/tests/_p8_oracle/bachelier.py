"""Independent golden oracle for the Bachelier core and the Bachelier (1900) lab (Phase 8 contract §1.4,
sub-gate G0-bachelier; unblocks B1 ``models.bachelier`` / ``vol.implied.implied_normal_vol`` / the api route and
B2 ``dlab.bachelier``).

Purpose
    Every golden of contract §2.2 (BA-G1 … BA-G21) and §3.2 (BL-G1 … BL-G18) comes from this module (or from
    in-test scipy), never from ``dlab.models.bachelier`` or ``dlab.bachelier``. It is a plain numpy / scipy port
    of the reader scripts ``scratchpad/p8_design/bachelier/goldens.py`` and ``inv_and_table.py``, extended with a
    cancellation-free quadrature reference for the deep tail, closed-form and finite-difference Greeks in both
    spaces, the paper-unit tables, the estimation identities and the vol bridge. Validated by
    ``tests/infra/test_p8_oracle_bachelier.py``.

Model and equations (driftless arithmetic Brownian motion; w = +1 call, -1 put)
    sigma_T = sigma_n sqrt(T)  (sigma_n in price units per sqrt(year), T in ACT/365F years), d = (F - K)/sigma_T.
    Price      c = w (F - K) Phi(w d) + sigma_T phi(d)                     (undiscounted, forward space)
               V = DF c(F), F = S e^{(r - q) T}, DF = e^{-r T}            (discounted spot space; BA1)
    erfcx form with x = w (F - K), a = |x| / sigma_T:
               c = max(x, 0) + sigma_T g(a),  g(a) = phi(a) [1 - a sqrt(pi/2) erfcx(a / sqrt 2)]
               (OTM side directly, ITM side by parity; g(a) = phi(a) - a (1 - Phi(a)); BA-12, contract BA4).
    Quad       c = sigma_T phi(d_w) int_0^inf y exp(d_w y - y^2/2) dy for d_w = w d <= 0 (phi factored out, so
               the integrand never underflows down to d -37), and sigma_T int_0^inf y phi(y - d_w) dy for d_w > 0.
    Greeks     forward space: delta Phi(d) (put Phi(d) - 1), gamma phi(d)/sigma_T, vega sqrt(T) phi(d)
               (vega_kind "normal_sigma"), theta = dV/dt = -sigma_n phi(d)/(2 sqrt T), dual delta -Phi(d)
               (put 1 - Phi(d)), vanna -phi(d) d / sigma_n, volga sqrt(T) phi(d) d^2 / sigma_n.
               spot space (contract §2.1): delta e^{-qT} Phi(w d) w, gamma e^{(r - 2q)T} phi(d)/sigma_T,
               vega DF sqrt(T) phi(d), theta_call = r C - DF (r - q) F Phi(d) - DF sigma_n phi(d)/(2 sqrt T),
               theta_put = r P + DF (r - q) F Phi(-d) - DF sigma_n phi(d)/(2 sqrt T), rho_call = -T C + DF T F Phi(d),
               rho_put = -T P - DF T F Phi(-d), epsilon_call = -DF T F Phi(d), epsilon_put = DF T F Phi(-d),
               rho_b = -T V, dual delta -DF Phi(d) (put DF Phi(-d)), vanna e^{-qT} phi(d)(-d/sigma_n),
               volga DF sqrt(T) phi(d) d^2/sigma_n. BA-27: d2V/dK2 = DF phi(d)/sigma_T = e^{-2(r-q)T} Gamma_S.
    Normal IV  scalar Brent on the OTM time value v = price/DF - max(x, 0): sigma_T g(|x|/sigma_T) = v, bracket
               from the lower bound v sqrt(2 pi / T) (time value <= sigma_T phi(0)) doubled upwards; ATM closed
               form sigma_n = v sqrt(2 pi / T) (BA-18).
    ATM (BA-05) a = sigma_T / sqrt(2 pi); straddle 2a; P(X > a) = 1 - Phi(1/sqrt(2 pi)); P(|X| > 2a);
               median spread alpha = z_.75 sigma_T = z_.75 sqrt(2 pi) k sqrt(t).
    Primes     h(m) = E[(X - m)+] = sigma_T phi(u) - m (1 - Phi(u)), u = m / sigma_T (computed in the erfcx form);
               inversion by Brent on [-h, hi], hi doubled from h (BA-11); h = a gives m = 0 exactly;
               series a - m/2 + m^2/(4 pi a) - m^4/(96 pi^2 a^3) (BA-01; the spec's m^2/(2 pi a) kept as the negative
               control ``prime_series_spec``); law h (m + h) / a^2 (BA-11).
    Calls of more (BA-02, BA-20) u (n - (n - 1) Phi(u)) = (n - 1) phi(u), r = u sigma_T; payoff
               (X - r) + (n - 1)(X - r)+ has expectation 0; positive expectation n r / (n - 1).
    First passage (barrier distance c, reflection for c < 0) P_touch = 2 (1 - Phi(|c|/sigma_T)); density
               f(tau) = |c| / (sigma_n sqrt(2 pi) tau^{3/2}) exp(-c^2 / (2 sigma_n^2 tau)); mode c^2/(3 sigma_n^2);
               median c^2 / (z_.75^2 sigma_n^2); relative median T_rel: F(T_rel) = P_touch(T)/2 (BA-04);
               truncated mean E[tau 1{tau <= T}] = (|c|/sigma_n) 2 sqrt(T) phi(u) - (c/sigma_n)^2 2 (1 - Phi(u)),
               u = |c|/sigma_T (BA-22); absorbed density (1/sigma_T)[phi(x/sigma_T) - phi((2c - x)/sigma_T)] on
               the start side of the barrier, mass 1 - P_touch.
    Take-profit (BA-03, BA-15, BA-21) u = c / sigma_T: E+ = 2c (1 - Phi(2u)) + sigma_T (phi(0) - phi(2u));
               printed c + a (1 - e^{-c^2/(pi a^2)}) - c erf(c/(sqrt(pi) a)); quad c P_touch + int_0^c x p_abs;
               optional stopping c P_touch + int_{-inf}^c x p_abs = 0; joint P(no touch, X_T > 0) =
               2 Phi(u) - Phi(2u) - 1/2; conditional = joint / (2 Phi(u) - 1).
    Carry      directional probability Phi(drift / sigma_T) (BA-07, BA-17, BA-19); advantage exact
               E+ / (2 E+ - mu), E+ = mu Phi(mu/sigma_T) + sigma_T phi(mu/sigma_T); printed (a + mu)/(2a + mu) (BA-09).
    Estimation (BA-14, BA-16) k_hat = mean|dX - mean dX| / (2 sqrt(dt)); sigma_hat = std(dX, ddof 1)/sqrt(dt);
               undemeaned normality ratio expectation e^{-x^2/2} + x sqrt(pi/2) (1 - 2 Phi(-x)), x = drift/sd.
    Vol bridge (BA-10) sigma_n^exact = F sqrt(2 pi / T) (2 Phi(sigma sqrt(T)/2) - 1) = F sigma (1 - sigma^2 T/24 + ...),
               closed-form inverse sigma = 2 Phi^-1((1 + sigma_n sqrt(T) / (F sqrt(2 pi)))/2) / sqrt(T).
    Paper units (BA-06, BA-26) k = 5 centimes per sqrt(calendar day), a = 5 sqrt(t), sigma_T = a sqrt(2 pi), 307
               trading days per 365 calendar days, b = 0.264 c/day, coupon 300 c/yr.

Goldens
    ``GOLDENS`` maps every Bachelier id of contract Appendix A (BA-G1, G2, G3, G7, G8, G10, G12, G13; BL-G1, G3 …
    G9, G12 … G15) plus the BA-27 / BA-28 evidence points to a ``Golden`` with its inputs (``setup``),
    full-precision values computed with this module on numpy 2.5.5 / scipy 1.18.1, the provenance label
    ([spec✓] / [own] / [errata-fix]), the ERRATA ids and the contract section. They are stored by recomputation:
    the self-test replays every value from the functions here on both venvs (rtol 1e-11) and checks the
    contract's printed digits at their own printed precision (documentation). Builders compare against the
    functions (inside the test), not against the stored literals.

Sources: Phase 8 interface contract §0.3 (BA1-BA12), §1.4, §2, §3, Appendix A, Appendix B
    (``p8_design/bachelier/goldens.py``, ``inv_and_table.py``); SPEC_bachelier_1900 §3.0-§3.13, §6, §9;
    catalog BA.C01-BA.C19; ERRATA BA-01 … BA-28.

Limitations
    Scalar functions (quad, Brent, the tables) take Python floats; the closed forms broadcast numpy arrays.
    ``price_quad`` covers |d| <= 37 (the OTM integral factors phi(d) out, so it stays relative down to the
    subnormal threshold; beyond it the price is below 1e-300 sigma_T and has no relative golden). The FD Greeks
    are central differences with steps 1e-4 x scale (first order rtol ~1e-7, second order ~1e-5). The Brent normal
    IV recovers sigma only to the accuracy the time value carries: deep ITM the time value loses its low bits
    against the intrinsic (BA-G12). The estimation helpers are plain sample statistics; their MC use is seeded by
    the caller.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import integrate, optimize
from scipy.special import erf, erfcx, ndtr, ndtri

__all__ = [
    "SQ2PI", "PHI_FLOOR", "K_1900", "B_1900", "COUPON_1900", "TRADING_DAYS_1900", "DAYS_PER_YEAR",
    "IV_LATTICE",
    "phi", "sigma_T", "price_naive", "price_erfcx", "price_quad", "price_spot", "black76",
    "greeks_forward", "greeks_spot", "fd_greeks_forward", "fd_greeks_spot", "underflow_d",
    "implied_normal_vol_brent", "iv_lattice_cells",
    "atm_quantities",
    "h_of_m", "h_of_m_quad", "solve_prime", "prime_quote", "prime_series", "prime_series_spec", "prime_law_ratio",
    "call_of_more_residual", "call_of_more", "call_of_more_expectation_quad",
    "touch_prob", "touch_prob_quad", "fp_density", "fp_cdf", "fp_mode", "fp_median", "relative_median",
    "truncated_mean", "truncated_mean_quad", "absorbed_density", "absorbed_mass_quad", "no_touch_mass",
    "bridge_cross_prob",
    "take_profit",
    "directional_probability", "buyer_advantage_exact", "buyer_advantage_printed",
    "a_1900", "sigma_T_1900", "reproduce_1900_tables",
    "sigma_hat", "k_hat", "k_hat_undemeaned", "normality_ratio", "undemeaned_ratio_expected",
    "simulate_increments",
    "normal_from_lognormal_exact", "normal_from_lognormal_first_order", "lognormal_from_normal_exact",
    "bridge_ratios", "bridge_convergence",
    "density_forward", "spot_strike_gamma_ratio",
    "Golden", "GOLDENS", "APPENDIX_A_ROWS", "recompute",
]

SQ2PI = math.sqrt(2.0 * math.pi)
#: contract BA4: the per-cell "price_underflow" code applies exactly where phi(d) < PHI_FLOOR
PHI_FLOOR = 1e-300
#: Bachelier's coefficient of instability k, centimes per sqrt(calendar day) (paper, 1894-1898 Rente)
K_1900 = 5.0
#: forward carry b, centimes per day (paper)
B_1900 = 0.264
#: Rente coupon, centimes per year (BA-07, BA-17)
COUPON_1900 = 300.0
#: trading days per calendar year in the paper (BA-06, BA-16)
TRADING_DAYS_1900 = 307
#: calendar days per year (ACT/365F; the library uses core.daycount.DAYS_PER_YEAR)
DAYS_PER_YEAR = 365
#: the BA-G12 round-trip lattice: F x d x T x sigma_n x right (K = F - d sigma_n sqrt T)
IV_LATTICE = MappingProxyType({
    "F": (-1.0, 0.0, 0.02, 100.0),
    "d": (-12.0, -6.0, -3.0, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0, 6.0, 12.0),
    "T": (1.0 / 365.0, 0.25, 1.0, 10.0),
    "sigma_n": (0.001, 0.5, 20.0),
    "right": ("call", "put"),
})


def _ro(d: Mapping[Any, Any]) -> Mapping[Any, Any]:
    """Read-only copy, nested mappings included."""
    return MappingProxyType({k: _ro(v) if isinstance(v, Mapping) else v for k, v in d.items()})


def _w(right: str) -> float:
    if right == "call":
        return 1.0
    if right == "put":
        return -1.0
    raise ValueError(f"right must be 'call' or 'put', got {right!r}")


def phi(x):
    """Standard normal pdf (numpy; broadcasts)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / SQ2PI


def sigma_T(sigma_n, T):
    """sigma_T = sigma_n sqrt(T) (price units)."""
    return np.asarray(sigma_n, dtype=float) * np.sqrt(np.asarray(T, dtype=float))


def _g(a):
    """Time value per unit sigma_T at |moneyness| a >= 0: phi(a) [1 - a sqrt(pi/2) erfcx(a/sqrt 2)]."""
    a = np.asarray(a, dtype=float)
    return phi(a) * (1.0 - a * math.sqrt(math.pi / 2.0) * erfcx(a / math.sqrt(2.0)))


def _scalar(x):
    x = np.asarray(x)
    return float(x) if x.ndim == 0 else x


# --------------------------------------------------------------------------------------------- #
# A. Prices: naive, erfcx, quadrature; spot space; Black-76 (for the vol bridge)
# --------------------------------------------------------------------------------------------- #
def price_naive(F, K, T, sigma_n, right: str = "call", DF=1.0):
    """Textbook form DF [w (F - K) Phi(w d) + sigma_T phi(d)] (reader ``bach``); needs sigma_T > 0. Accurate to
    ~eps d^2 relative in the OTM tail (BA-12); the reference for moderate |d|."""
    w = _w(right)
    F, K, DF = (np.asarray(v, dtype=float) for v in (F, K, DF))
    sT = sigma_T(sigma_n, T)
    d = (F - K) / sT
    return _scalar(DF * (w * (F - K) * ndtr(w * d) + sT * phi(d)))


def price_erfcx(F, K, T, sigma_n, right: str = "call", DF=1.0):
    """DF [max(x, 0) + sigma_T g(|x|/sigma_T)], x = w (F - K): the OTM side by the Mills-ratio form, the ITM side
    by parity (contract BA4). sigma_T = 0 gives the intrinsic value. Broadcasts."""
    w = _w(right)
    F, K, DF = (np.asarray(v, dtype=float) for v in (F, K, DF))
    sT = np.asarray(sigma_T(sigma_n, T), dtype=float)
    x = w * (F - K)
    F, K, DF, sT, x = np.broadcast_arrays(F, K, DF, sT, x)
    tv = np.zeros(x.shape)
    pos = sT > 0
    tv[pos] = sT[pos] * _g(np.abs(x[pos]) / sT[pos])
    return _scalar(DF * (np.maximum(x, 0.0) + tv))


def price_quad(F: float, K: float, T: float, sigma_n: float, right: str = "call", DF: float = 1.0) -> float:
    """Quadrature reference (scalar). With d_w = w (F - K)/sigma_T: for d_w <= 0 (OTM / ATM)
    sigma_T phi(d_w) int_0^inf y exp(d_w y - y^2/2) dy (phi factored out: the integral is O(1/d^2) and never
    underflows for |d| <= 37); for d_w > 0 sigma_T int_0^inf y phi(y - d_w) dy, split at the peak. Independent of
    the erfcx identity (it integrates the payoff against the density)."""
    w = _w(right)
    sT = float(sigma_n) * math.sqrt(float(T))
    if not sT > 0:
        raise ValueError("price_quad needs sigma_n sqrt(T) > 0")
    dw = w * (float(F) - float(K)) / sT
    if dw <= 0.0:
        ad = -dw
        upper = 40.0 if ad < 1.5 else min(40.0, 80.0 / ad)
        peak = min(upper / 2.0, 1.0 / max(ad, 1e-3))
        f = lambda y: y * math.exp(dw * y - 0.5 * y * y)  # noqa: E731
        val = integrate.quad(f, 0.0, upper, epsabs=0.0, epsrel=2e-14, limit=400, points=[peak])[0]
        return float(DF) * sT * math.exp(-0.5 * dw * dw) / SQ2PI * val
    f = lambda y: y * math.exp(-0.5 * (y - dw) ** 2) / SQ2PI  # noqa: E731
    lo = integrate.quad(f, 0.0, dw, epsabs=0.0, epsrel=2e-14, limit=400)[0]
    hi = integrate.quad(f, dw, dw + 40.0, epsabs=0.0, epsrel=2e-14, limit=400)[0]
    return float(DF) * sT * (lo + hi)


def price_spot(S, K, T, r, q, sigma_n, right: str = "call"):
    """Discounted spot space V = e^{-rT} c(F), F = S e^{(r - q)T} (erfcx form; broadcasts)."""
    S, T, r, q = (np.asarray(v, dtype=float) for v in (S, T, r, q))
    F = S * np.exp((r - q) * T)
    return price_erfcx(F, K, T, sigma_n, right, np.exp(-r * T))


def black76(F, K, T, sigma, right: str = "call", DF=1.0):
    """Black-76 lognormal price DF [w F Phi(w d1) - w K Phi(w d2)] (F, K > 0, sigma sqrt(T) > 0; broadcasts)."""
    w = _w(right)
    F, K, DF = (np.asarray(v, dtype=float) for v in (F, K, DF))
    v = np.asarray(sigma, dtype=float) * np.sqrt(np.asarray(T, dtype=float))
    d1 = np.log(F / K) / v + 0.5 * v
    d2 = d1 - v
    return _scalar(DF * w * (F * ndtr(w * d1) - K * ndtr(w * d2)))


def underflow_d() -> float:
    """The d < 0 where phi(d) = PHI_FLOOR exactly: -sqrt(2 (-ln PHI_FLOOR - ln sqrt(2 pi))) (~ -37.144)."""
    return -math.sqrt(2.0 * (-math.log(PHI_FLOOR) - math.log(SQ2PI)))


# --------------------------------------------------------------------------------------------- #
# B. Greeks: closed forms and central finite differences in both spaces
# --------------------------------------------------------------------------------------------- #
def greeks_forward(F: float, K: float, T: float, sigma_n: float, right: str = "call") -> dict[str, float]:
    """Forward-space closed forms (contract BA6; sigma_T > 0): price, delta, gamma, vega, theta (= dV/dt per
    year), rho 0, epsilon 0, dual_delta, dual_gamma (= gamma, BA-27), vanna, volga."""
    w = _w(right)
    sT = sigma_n * math.sqrt(T)
    d = (F - K) / sT
    n, N = float(phi(d)), float(ndtr(d))
    return {
        "price": float(price_erfcx(F, K, T, sigma_n, right)),
        "delta": N if w > 0 else N - 1.0,
        "gamma": n / sT,
        "vega": math.sqrt(T) * n,
        "theta": -sigma_n * n / (2.0 * math.sqrt(T)),
        "rho": 0.0,
        "epsilon": 0.0,
        "dual_delta": -N if w > 0 else 1.0 - N,
        "dual_gamma": n / sT,
        "vanna": -n * d / sigma_n,
        "volga": math.sqrt(T) * n * d * d / sigma_n,
    }


def greeks_spot(S: float, K: float, T: float, r: float, q: float, sigma_n: float,
                right: str = "call") -> dict[str, float]:
    """Discounted spot-space closed forms (contract §2.1 ``price``): price, forward, delta, gamma, vega, theta,
    rho (q fixed), epsilon, rho_b (= -T V), dual_delta, dual_gamma (= DF phi/sigma_T, BA-27), vanna, volga."""
    w = _w(right)
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    sT = sigma_n * math.sqrt(T)
    d = (F - K) / sT
    n = float(phi(d))
    Nw = float(ndtr(w * d))
    V = float(price_erfcx(F, K, T, sigma_n, right, DF))
    return {
        "price": V,
        "forward": F,
        "delta": w * math.exp(-q * T) * Nw,
        "gamma": math.exp((r - 2.0 * q) * T) * n / sT,
        "vega": DF * math.sqrt(T) * n,
        "theta": r * V - w * DF * (r - q) * F * Nw - DF * sigma_n * n / (2.0 * math.sqrt(T)),
        "rho": -T * V + w * DF * T * F * Nw,
        "epsilon": -w * DF * T * F * Nw,
        "rho_b": -T * V,
        "dual_delta": -w * DF * Nw,
        "dual_gamma": DF * n / sT,
        "vanna": math.exp(-q * T) * n * (-d / sigma_n),
        "volga": DF * math.sqrt(T) * n * d * d / sigma_n,
    }


def _fd(f, x: float, h: float) -> tuple[float, float]:
    """Central first and second differences of f at x with step h."""
    fp, f0, fm = f(x + h), f(x), f(x - h)
    return (fp - fm) / (2.0 * h), (fp - 2.0 * f0 + fm) / (h * h)


def _mixed(f, x: float, y: float, hx: float, hy: float) -> float:
    return (f(x + hx, y + hy) - f(x - hx, y + hy) - f(x + hx, y - hy) + f(x - hx, y - hy)) / (4.0 * hx * hy)


def _level_scale(x: float, K: float, sT: float) -> float:
    """Step scale for level moves: sigma_T (the price varies on that scale, translation invariance); the level
    max(1, |x|, |K|) only in the degenerate case sigma_T = 0."""
    return sT if sT > 0 else max(1.0, abs(x), abs(K))


def fd_greeks_forward(F: float, K: float, T: float, sigma_n: float, right: str = "call", *,
                      rel_step: float = 1e-4) -> dict[str, float]:
    """Central finite differences of the erfcx price in forward space; steps rel_step x scale (level scale
    sigma_T, sigma scale max(1, sigma_n), T scale T). theta = -dc/dT."""
    p = lambda F_=F, K_=K, T_=T, s_=sigma_n: float(price_erfcx(F_, K_, T_, s_, right))  # noqa: E731
    hx = rel_step * _level_scale(F, K, sigma_n * math.sqrt(T))
    hs = rel_step * max(1.0, sigma_n)
    hT = rel_step * T
    delta, gamma = _fd(lambda x: p(F_=x), F, hx)
    vega, volga = _fd(lambda s: p(s_=s), sigma_n, hs)
    dT, _ = _fd(lambda t: p(T_=t), T, hT)
    dual, dual_gamma = _fd(lambda k: p(K_=k), K, hx)
    vanna = _mixed(lambda x, s: p(F_=x, s_=s), F, sigma_n, hx, hs)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": -dT, "dual_delta": dual,
            "dual_gamma": dual_gamma, "vanna": vanna, "volga": volga}


def fd_greeks_spot(S: float, K: float, T: float, r: float, q: float, sigma_n: float, right: str = "call", *,
                   rel_step: float = 1e-4) -> dict[str, float]:
    """Central finite differences of the discounted spot-space price V(S, K, T, r, q, sigma_n); steps rel_step x
    scale (level sigma_T, sigma max(1, sigma_n), T), rel_step / 10 for r and q; rho at q fixed, rho_b with r and q
    moved together, theta = -dV/dT at S fixed."""
    def V(S_=S, K_=K, T_=T, r_=r, q_=q, s_=sigma_n):
        return float(price_spot(S_, K_, T_, r_, q_, s_, right))

    hx = rel_step * _level_scale(S, K, sigma_n * math.sqrt(T))
    hs = rel_step * max(1.0, sigma_n)
    hT = rel_step * T
    hr = 0.1 * rel_step
    delta, gamma = _fd(lambda x: V(S_=x), S, hx)
    vega, volga = _fd(lambda s: V(s_=s), sigma_n, hs)
    dT, _ = _fd(lambda t: V(T_=t), T, hT)
    rho, _ = _fd(lambda x: V(r_=x), r, hr)
    eps, _ = _fd(lambda x: V(q_=x), q, hr)
    rho_b, _ = _fd(lambda x: V(r_=r + x, q_=q + x), 0.0, hr)
    dual, dual_gamma = _fd(lambda k: V(K_=k), K, hx)
    vanna = _mixed(lambda x, s: V(S_=x, s_=s), S, sigma_n, hx, hs)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": -dT, "rho": rho, "epsilon": eps,
            "rho_b": rho_b, "dual_delta": dual, "dual_gamma": dual_gamma, "vanna": vanna, "volga": volga}


def density_forward(x, F, T, sigma_n):
    """Terminal density of the forward under the driftless ABM: phi((x - F)/sigma_T)/sigma_T (BA.C05)."""
    sT = sigma_T(sigma_n, T)
    return _scalar(phi((np.asarray(x, dtype=float) - F) / sT) / sT)


def spot_strike_gamma_ratio(r: float, q: float, T: float) -> float:
    """BA-27: Gamma_S / (d2V/dK2) = e^{2(r - q)T} = (dF/dS)^2 in discounted spot space."""
    return math.exp(2.0 * (r - q) * T)


# --------------------------------------------------------------------------------------------- #
# C. Scalar Brent normal implied vol (the BA-G12 / BA-G13 reference)
# --------------------------------------------------------------------------------------------- #
def implied_normal_vol_brent(price: float, F: float, K: float, T: float, right: str = "call",
                             DF: float = 1.0) -> tuple[float, str]:
    """(sigma_n, code). Codes: "expired" (T <= 0; NaN), "below_lower_bound" (price/DF below the intrinsic by more
    than 1e-14 scale; NaN), "at_lower_bound" (zero time value; 0.0), "atm" (|F - K| <= 1e-14 scale: closed form
    v sqrt(2 pi / T)), "brent" (root of sigma_T g(|x|/sigma_T) = v)."""
    w = _w(right)
    if not T > 0:
        return math.nan, "expired"
    x = w * (F - K)
    scale = max(1.0, abs(F), abs(K))
    v = price / DF - max(x, 0.0)
    if v < -1e-14 * scale:
        return math.nan, "below_lower_bound"
    if v <= 0.0:
        return 0.0, "at_lower_bound"
    if abs(F - K) <= 1e-14 * scale:
        return v * math.sqrt(2.0 * math.pi / T), "atm"
    ax = abs(x)
    sqT = math.sqrt(T)
    f = lambda s: s * sqT * float(_g(ax / (s * sqT))) - v  # noqa: E731
    lo = v * SQ2PI / sqT
    flo = f(lo)
    if flo >= 0.0:
        return lo, "brent"
    hi = 2.0 * lo
    while f(hi) < 0.0:
        hi *= 2.0
    return optimize.brentq(f, lo, hi, xtol=1e-300, rtol=1e-15, maxiter=500), "brent"


def iv_lattice_cells() -> list[tuple[float, float, float, float, str]]:
    """The BA-G12 lattice as (F, K, T, sigma_n, right) tuples, K = F - d sigma_n sqrt(T) (1056 cells)."""
    L = IV_LATTICE
    return [(F, F - d * s * math.sqrt(T), T, s, right)
            for F in L["F"] for d in L["d"] for T in L["T"] for s in L["sigma_n"] for right in L["right"]]


# --------------------------------------------------------------------------------------------- #
# D. ATM quantities, primes, calls of more
# --------------------------------------------------------------------------------------------- #
def atm_quantities(sigma_n: float, T: float) -> dict[str, float]:
    """BA-05 (BL-G1): a, straddle 2a, P(X > a), P(|X| > 2a), z_.75, median spread alpha, alpha/(k sqrt t)."""
    sT = sigma_n * math.sqrt(T)
    z75 = float(ndtri(0.75))
    return {"sigma_T": sT, "a": sT / SQ2PI, "straddle": 2.0 * sT / SQ2PI,
            "p_exceed_a": float(1.0 - ndtr(1.0 / SQ2PI)),
            "p_abs_exceed_2a": float(2.0 * (1.0 - ndtr(2.0 / SQ2PI))),
            "z75": z75, "median_spread": z75 * sT, "alpha_over_k_sqrt_t": z75 * SQ2PI}


def h_of_m(m, sigma_T_):
    """Prime value h(m) = E[(X - m)+], X ~ N(0, sigma_T^2) (erfcx form: max(-m, 0) + sigma_T g(|m|/sigma_T))."""
    return price_erfcx(0.0, m, 1.0, sigma_T_, "call")


def h_of_m_quad(m: float, sigma_T_: float) -> float:
    """E[(X - m)+] by quadrature in price units (reader ``inv_and_table.py`` form)."""
    f = lambda x: (x - m) * math.exp(-0.5 * (x / sigma_T_) ** 2) / (SQ2PI * sigma_T_)  # noqa: E731
    top = max(m, 0.0) + 40.0 * sigma_T_
    pts = [p for p in (0.0, sigma_T_) if m < p < top]
    return integrate.quad(f, m, top, epsabs=0.0, epsrel=2e-14, limit=400, points=pts or None)[0]


def solve_prime(h: float, sigma_T_: float) -> float:
    """Foot m with h(m) = h: h == a gives 0.0 exactly; otherwise Brent on [-h, hi] with hi doubled from h until
    h(hi) <= h (BA-11: never seeded by a^2/h - h alone)."""
    if not h > 0:
        raise ValueError("h must be > 0")
    if h == sigma_T_ / SQ2PI:
        return 0.0
    f = lambda m: float(h_of_m(m, sigma_T_)) - h  # noqa: E731
    lo, hi = -h, h
    while f(hi) > 0.0:
        hi *= 2.0
    return optimize.brentq(f, lo, hi, xtol=1e-15 * max(1.0, sigma_T_), rtol=1e-15, maxiter=500)


def prime_quote(h: float, sigma_T_: float) -> dict[str, float]:
    """h, m, spread m + h, P_ex = Phi(-m/sigma_T), P_profit = Phi(-(m + h)/sigma_T), sigma_T, a."""
    m = solve_prime(h, sigma_T_)
    return {"h": float(h), "m": m, "spread": m + h, "p_exercise": float(ndtr(-m / sigma_T_)),
            "p_profit": float(ndtr(-(m + h) / sigma_T_)), "sigma_T": sigma_T_, "a": sigma_T_ / SQ2PI}


def prime_series(m, sigma_T_, *, terms: int = 4):
    """Corrected small-m series (BA-01): a - m/2 [+ m^2/(4 pi a)] [- m^4/(96 pi^2 a^3)] for terms 2, 3, 4."""
    if terms not in (2, 3, 4):
        raise ValueError("terms must be 2, 3 or 4")
    m = np.asarray(m, dtype=float)
    a = sigma_T_ / SQ2PI
    out = a - m / 2.0
    if terms >= 3:
        out = out + m * m / (4.0 * math.pi * a)
    if terms == 4:
        out = out - m ** 4 / (96.0 * math.pi ** 2 * a ** 3)
    return _scalar(out)


def prime_series_spec(m, sigma_T_):
    """The spec §3.7 form a - m/2 + m^2/(2 pi a) (wrong quadratic coefficient; BA-01 negative control)."""
    m = np.asarray(m, dtype=float)
    a = sigma_T_ / SQ2PI
    return _scalar(a - m / 2.0 + m * m / (2.0 * math.pi * a))


def prime_law_ratio(m, sigma_T_):
    """BA-11: h(m) (m + h(m)) / a^2 (1 at m = 0, even in m)."""
    h = np.asarray(h_of_m(m, sigma_T_), dtype=float)
    a = sigma_T_ / SQ2PI
    return _scalar(h * (np.asarray(m, dtype=float) + h) / (a * a))


def call_of_more_residual(u: float, n: int) -> float:
    """u (n - (n - 1) Phi(u)) - (n - 1) phi(u) (BA-02's reduced equation, sigma_T = 1)."""
    return u * (n - (n - 1) * float(ndtr(u))) - (n - 1) * float(phi(u))


def call_of_more(n: int) -> dict[str, float]:
    """Root u* of the calls-of-more equation (Brent on (0, hi], hi doubled from 1): u*, r/a = u sqrt(2 pi),
    P(success) = 1 - Phi(u), positive expectation / sigma_T = n u / (n - 1)."""
    if isinstance(n, bool) or int(n) != n or n < 2:
        raise ValueError("n must be an integer >= 2")
    hi = 1.0
    while call_of_more_residual(hi, n) < 0.0:
        hi *= 2.0
    u = optimize.brentq(lambda x: call_of_more_residual(x, n), 0.0, hi, xtol=1e-15, rtol=1e-15, maxiter=500)
    return {"n": int(n), "u_star": u, "r_over_a": u * SQ2PI, "p_success": float(1.0 - ndtr(u)),
            "posexp_over_sigma_T": n * u / (n - 1)}


def call_of_more_expectation_quad(n: int, sigma_T_: float = 1.0) -> float:
    """E[(X - r) + (n - 1)(X - r)+] by quadrature at the root r = u* sigma_T (= 0 by construction)."""
    r = call_of_more(n)["u_star"] * sigma_T_
    dens = lambda x: math.exp(-0.5 * (x / sigma_T_) ** 2) / (SQ2PI * sigma_T_)  # noqa: E731
    lin = lambda x: (x - r) * dens(x)  # noqa: E731
    opt = lambda x: (n - 1) * (x - r) * dens(x)  # noqa: E731
    L = 40.0 * sigma_T_
    a1 = integrate.quad(lin, -L, r, epsabs=1e-15, epsrel=2e-14, limit=400, points=[0.0] if -L < 0.0 < r else None)[0]
    a2 = integrate.quad(lambda x: lin(x) + opt(x), r, L, epsabs=1e-15, epsrel=2e-14, limit=400)[0]
    return a1 + a2


# --------------------------------------------------------------------------------------------- #
# E. First passage, absorbed density, take-profit
# --------------------------------------------------------------------------------------------- #
def touch_prob(c, sigma_n, T):
    """P(max |path to c| reached by T) = 2 (1 - Phi(|c|/sigma_T)) (reflection); 1 at c = 0."""
    c = np.abs(np.asarray(c, dtype=float))
    return _scalar(2.0 * (1.0 - ndtr(c / sigma_T(sigma_n, T))))


def fp_density(tau, c, sigma_n):
    """First-passage density |c| / (sigma_n sqrt(2 pi) tau^{3/2}) exp(-c^2/(2 sigma_n^2 tau)); 0 at tau <= 0."""
    tau = np.asarray(tau, dtype=float)
    c = abs(float(c))
    out = np.zeros(tau.shape)
    pos = tau > 0
    t = tau[pos]
    out[pos] = c / (sigma_n * SQ2PI * t ** 1.5) * np.exp(-c * c / (2.0 * sigma_n * sigma_n * t))
    return _scalar(out)


def fp_cdf(tau, c, sigma_n):
    """First-passage cdf = touch_prob(c, sigma_n, tau) (0 at tau <= 0)."""
    tau = np.asarray(tau, dtype=float)
    out = np.zeros(tau.shape)
    pos = tau > 0
    out[pos] = 2.0 * (1.0 - ndtr(abs(float(c)) / (sigma_n * np.sqrt(tau[pos]))))
    return _scalar(out)


def touch_prob_quad(c: float, sigma_n: float, T: float) -> float:
    """int_0^T f(tau) dtau by quadrature (BL-G6)."""
    return integrate.quad(lambda t: float(fp_density(t, c, sigma_n)), 0.0, T, epsabs=1e-15, epsrel=1e-13,
                          limit=400)[0]


def fp_mode(c: float, sigma_n: float) -> float:
    """Mode of the first-passage density c^2 / (3 sigma_n^2)."""
    return c * c / (3.0 * sigma_n * sigma_n)


def fp_median(c: float, sigma_n: float) -> float:
    """Median c^2 / (z_.75^2 sigma_n^2)."""
    return c * c / (float(ndtri(0.75)) ** 2 * sigma_n * sigma_n)


def relative_median(c: float, sigma_n: float, T: float) -> float:
    """T_rel with fp_cdf(T_rel) = touch_prob(T)/2 (BA-04), Brent on (1e-12 T, T]."""
    target = 0.5 * float(touch_prob(c, sigma_n, T))
    return optimize.brentq(lambda t: float(fp_cdf(t, c, sigma_n)) - target, 1e-12 * T, T,
                           xtol=1e-15 * T, rtol=1e-15, maxiter=500)


def truncated_mean(c, sigma_n, T):
    """E[tau 1{tau <= T}] = (|c|/sigma_n) 2 sqrt(T) phi(u) - (c/sigma_n)^2 2 (1 - Phi(u)), u = |c|/sigma_T."""
    c = np.abs(np.asarray(c, dtype=float))
    T = np.asarray(T, dtype=float)
    u = c / (sigma_n * np.sqrt(T))
    return _scalar((c / sigma_n) * 2.0 * np.sqrt(T) * phi(u) - (c / sigma_n) ** 2 * 2.0 * (1.0 - ndtr(u)))


def truncated_mean_quad(c: float, sigma_n: float, T: float) -> float:
    """int_0^T tau f(tau) dtau by quadrature (BL-G7)."""
    pts = [p for p in (c * c / sigma_n ** 2,) if 0.0 < p < T]
    return integrate.quad(lambda t: t * float(fp_density(t, c, sigma_n)), 0.0, T, epsabs=0.0, epsrel=1e-12,
                          limit=1000, points=pts or None)[0]


def absorbed_density(x, c: float, sigma_n: float, T: float):
    """Density of X_T on the no-touch event (barrier c, start 0): (1/sigma_T)[phi(x/sigma_T) -
    phi((2c - x)/sigma_T)] on the start side (x < c for c > 0, x > c for c < 0), 0 beyond; 0 at c = 0."""
    x = np.asarray(x, dtype=float)
    sT = float(sigma_T(sigma_n, T))
    val = (phi(x / sT) - phi((2.0 * c - x) / sT)) / sT
    side = (x < c) if c > 0 else (x > c) if c < 0 else np.zeros(x.shape, dtype=bool)
    return _scalar(np.where(side, val, 0.0))


def absorbed_mass_quad(c: float, sigma_n: float, T: float) -> float:
    """int absorbed_density by quadrature over the start side (BL-G8)."""
    sT = sigma_n * math.sqrt(T)
    f = lambda x: float(absorbed_density(x, c, sigma_n, T))  # noqa: E731
    if c > 0:
        return integrate.quad(f, -40.0 * sT, c, epsabs=1e-15, epsrel=1e-13, limit=400, points=[0.0])[0]
    return integrate.quad(f, c, 40.0 * sT, epsabs=1e-15, epsrel=1e-13, limit=400, points=[0.0])[0]


def no_touch_mass(c, sigma_n, T):
    """1 - touch_prob."""
    return _scalar(1.0 - np.asarray(touch_prob(c, sigma_n, T), dtype=float))


def bridge_cross_prob(x0, x1, c: float, sigma_n: float, dt: float):
    """BA-13 Brownian-bridge crossing probability of an upper barrier c > endpoints:
    1 if max(x0, x1) >= c, else exp(-2 (c - x0)(c - x1)/(sigma_n^2 dt))."""
    x0, x1 = np.broadcast_arrays(np.asarray(x0, dtype=float), np.asarray(x1, dtype=float))
    out = np.ones(x0.shape)
    below = np.maximum(x0, x1) < c
    out[below] = np.exp(-2.0 * (c - x0[below]) * (c - x1[below]) / (sigma_n * sigma_n * dt))
    return _scalar(out)


def take_profit(c: float, sigma_T_: float) -> dict[str, float]:
    """Take-profit at barrier c > 0 (BA-03, BA-15, BA-21): e_plus (closed), e_plus_printed (paper erf form),
    e_plus_quad, optional_stopping (= 0), joint P(no touch, X_T > 0), conditional, p_touch, a."""
    if not c > 0:
        raise ValueError("c must be > 0")
    sT = sigma_T_
    u = c / sT
    a = sT / SQ2PI
    p_touch = float(2.0 * (1.0 - ndtr(u)))
    e_plus = 2.0 * c * float(1.0 - ndtr(2.0 * u)) + sT * (float(phi(0.0)) - float(phi(2.0 * u)))
    printed = c + a * (1.0 - math.exp(-c * c / (math.pi * a * a))) - c * float(erf(c / (math.sqrt(math.pi) * a)))
    pab = lambda x: x * (float(phi(x / sT)) - float(phi((2.0 * c - x) / sT))) / sT  # noqa: E731
    inner = integrate.quad(pab, 0.0, c, epsabs=1e-16, epsrel=2e-14, limit=400)[0]
    left = integrate.quad(pab, -40.0 * sT, 0.0, epsabs=1e-16, epsrel=2e-14, limit=400)[0]
    joint = float(2.0 * ndtr(u) - ndtr(2.0 * u) - 0.5)
    return {"c": c, "a": a, "u": u, "p_touch": p_touch, "e_plus": e_plus, "e_plus_printed": printed,
            "e_plus_quad": c * p_touch + inner, "optional_stopping": c * p_touch + inner + left,
            "joint": joint, "conditional": joint / float(2.0 * ndtr(u) - 1.0)}


# --------------------------------------------------------------------------------------------- #
# F. Carry, advantage, paper tables
# --------------------------------------------------------------------------------------------- #
def directional_probability(drift, sigma_T_):
    """Phi(drift / sigma_T) (BA-07)."""
    return _scalar(ndtr(np.asarray(drift, dtype=float) / np.asarray(sigma_T_, dtype=float)))


def buyer_advantage_exact(mu, sigma_T_):
    """E+ / (2 E+ - mu), E+ = mu Phi(mu/sigma_T) + sigma_T phi(mu/sigma_T) (BA-09)."""
    mu = np.asarray(mu, dtype=float)
    z = mu / sigma_T_
    ep = mu * ndtr(z) + sigma_T_ * phi(z)
    return _scalar(ep / (2.0 * ep - mu))


def buyer_advantage_printed(mu, a):
    """The paper's first-order form (a + mu)/(2a + mu) (BA-09, as printed)."""
    mu = np.asarray(mu, dtype=float)
    return _scalar((a + mu) / (2.0 * a + mu))


def a_1900(t_days):
    """a = k sqrt(t), k = 5 c per sqrt(calendar day) (BA-06: computed, never the printed 27.38 / 16.13)."""
    return _scalar(K_1900 * np.sqrt(np.asarray(t_days, dtype=float)))


def sigma_T_1900(t_days):
    """sigma_T = a sqrt(2 pi) in centimes."""
    return _scalar(np.asarray(a_1900(t_days), dtype=float) * SQ2PI)


def reproduce_1900_tables() -> dict[str, Any]:
    """The 1900 replication values (all calculated; BA-06 … BA-09, BA-17, BA-19, BA-26): a table, a1, b1, the
    median spreads, the directional cases, the prime tables (t in {10, 20, 30, 45} days, h in {50, 25, 10}) and
    the advantage rows."""
    t2c = DAYS_PER_YEAR / TRADING_DAYS_1900
    z75 = float(ndtri(0.75))
    a30, a365 = float(a_1900(30)), float(a_1900(365))
    directional = {
        "fwd_1m_nb_computed": (30 * B_1900, a30),
        "fwd_1m_as_printed": (7.91, 27.38),
        "cash_30d_drift_25": (25.0, a30),
        "cash_30d_drift_coupon": (COUPON_1900 * 30 / DAYS_PER_YEAR, a30),
        "cash_1y_drift_300": (COUPON_1900, a365),
        "cash_1y_drift_300_a95.5": (COUPON_1900, 95.5),
        "cash_1y_drift_25n_over_30": (25.0 * DAYS_PER_YEAR / 30, a365),
    }
    adv = {"fwd_1m": (30 * B_1900, a30), "cash_30d": (25.0, a30), "cash_1y": (COUPON_1900, a365)}
    return {
        "a_table": {t: float(a_1900(t)) for t in (10, 20, 30, 45)},
        "a1": K_1900 * math.sqrt(t2c),
        "b1": B_1900 * t2c,
        "median_1m": z75 * K_1900 * SQ2PI * math.sqrt(30.0),
        "median_1_trading_day": z75 * K_1900 * SQ2PI * math.sqrt(t2c),
        "directional": {k: float(directional_probability(mu, a * SQ2PI)) for k, (mu, a) in directional.items()},
        "directional_inputs": directional,
        "primes": {(t, h): prime_quote(float(h), float(sigma_T_1900(t))) for t in (10, 20, 30, 45)
                   for h in (50, 25, 10)},
        "advantage": {k: (float(buyer_advantage_exact(mu, a * SQ2PI)), float(buyer_advantage_printed(mu, a)))
                      for k, (mu, a) in adv.items()},
    }


# --------------------------------------------------------------------------------------------- #
# G. Estimation (BA-14, BA-16)
# --------------------------------------------------------------------------------------------- #
def sigma_hat(dX, dt: float) -> float:
    """std(dX, ddof=1)/sqrt(dt)."""
    return float(np.std(np.asarray(dX, dtype=float), ddof=1) / math.sqrt(dt))


def k_hat(dX, dt: float) -> float:
    """Demeaned mean|dX - mean dX| / (2 sqrt(dt)) (BA-14)."""
    dX = np.asarray(dX, dtype=float)
    return float(np.mean(np.abs(dX - dX.mean())) / (2.0 * math.sqrt(dt)))


def k_hat_undemeaned(dX, dt: float) -> float:
    """The spec form mean|dX| / (2 sqrt(dt)) (biased under drift; negative control)."""
    return float(np.mean(np.abs(np.asarray(dX, dtype=float))) / (2.0 * math.sqrt(dt)))


def normality_ratio(dX, dt: float, *, demean: bool = True) -> float:
    """k_hat sqrt(2 pi) / sigma_hat (~ 1 under normality)."""
    k = k_hat(dX, dt) if demean else k_hat_undemeaned(dX, dt)
    return k * SQ2PI / sigma_hat(dX, dt)


def undemeaned_ratio_expected(drift: float, sd: float) -> float:
    """E|X| sqrt(pi/2) / sd for X ~ N(drift, sd^2): e^{-x^2/2} + x sqrt(pi/2) (1 - 2 Phi(-x)), x = drift/sd."""
    x = drift / sd
    return math.exp(-0.5 * x * x) + x * math.sqrt(math.pi / 2.0) * float(1.0 - 2.0 * ndtr(-x))


def simulate_increments(n: int, *, k: float, dt: float, drift_per_unit: float = 0.0, seed=0) -> np.ndarray:
    """n ABM increments drift dt + k sqrt(2 pi) sqrt(dt) Z (k per sqrt(time unit); dt in the same unit);
    ``np.random.default_rng(seed).standard_normal(n)``."""
    z = np.random.default_rng(seed).standard_normal(n)
    return drift_per_unit * dt + k * SQ2PI * math.sqrt(dt) * z


# --------------------------------------------------------------------------------------------- #
# H. Vol bridge (BA-10)
# --------------------------------------------------------------------------------------------- #
def normal_from_lognormal_exact(sigma_ln, F, T):
    """Exact ATM-forward match F sqrt(2 pi / T)(2 Phi(sigma sqrt(T)/2) - 1)."""
    sigma_ln, F, T = (np.asarray(v, dtype=float) for v in (sigma_ln, F, T))
    return _scalar(F * np.sqrt(2.0 * np.pi / T) * (2.0 * ndtr(sigma_ln * np.sqrt(T) / 2.0) - 1.0))


def normal_from_lognormal_first_order(sigma_ln, F):
    """F sigma_ln (BA-10: F, never S)."""
    return _scalar(np.asarray(F, dtype=float) * np.asarray(sigma_ln, dtype=float))


def lognormal_from_normal_exact(sigma_n, F, T):
    """Closed-form inverse 2 Phi^-1((1 + sigma_n sqrt(T)/(F sqrt(2 pi)))/2)/sqrt(T) (needs sigma_n sqrt T <
    F sqrt(2 pi))."""
    sigma_n, F, T = (np.asarray(v, dtype=float) for v in (sigma_n, F, T))
    return _scalar(2.0 * ndtri(0.5 * (1.0 + sigma_n * np.sqrt(T) / (F * SQ2PI))) / np.sqrt(T))


def bridge_ratios(sigma_ln: float, T: float, r: float, S0: float = 100.0) -> dict[str, float]:
    """BL-G14 at K = F = S0 e^{rT}: exact / first-order sigma_n ratio, the series 1 - sigma^2 T/24, and the ATM
    price ratios Bachelier / undiscounted Black-76 with sigma_n = F sigma (F rule) and S0 sigma (S rule)."""
    F = S0 * math.exp(r * T)
    bs = F * float(2.0 * ndtr(sigma_ln * math.sqrt(T) / 2.0) - 1.0)
    return {"F": F, "exact_over_first_order": float(normal_from_lognormal_exact(sigma_ln, F, T)) / (F * sigma_ln),
            "series": 1.0 - sigma_ln ** 2 * T / 24.0,
            "F_rule_ratio": float(price_erfcx(F, F, T, F * sigma_ln)) / bs,
            "S_rule_ratio": float(price_erfcx(F, F, T, S0 * sigma_ln)) / bs}


def bridge_convergence(sigma_sqrt_T: Sequence[float], *, T: float = 1.0) -> dict[str, np.ndarray]:
    """F-rule ATM ratio - 1 and sigma^2 T/24 over a grid of sigma sqrt(T) at fixed T, r = q = 0 (BA.C16)."""
    v = np.asarray(sigma_sqrt_T, dtype=float)
    sig = v / math.sqrt(T)
    ratio = np.array([bridge_ratios(float(s), T, 0.0)["F_rule_ratio"] for s in sig])
    return {"sigma_sqrt_T": v, "ratio_minus_1": ratio - 1.0, "series": v * v / 24.0}


# --------------------------------------------------------------------------------------------- #
# I. Golden index (stored by recomputation; replayed by the self-test)
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One Appendix A row: ``setup`` (inputs), ``values`` (full precision, computed once with this module),
    provenance ``label``, ``errata`` ids, contract section ``where`` and a ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[Any, Any], label: str,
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


def _r_ba_g7() -> dict[str, Any]:
    dz = underflow_d()
    return {"underflow_d": dz, "phi_at_underflow_d": float(phi(dz)),
            "price_quad": {d: price_quad(d, 0.0, 1.0, 1.0) for d in (-8.0, -15.0, -30.0, -37.0)}}


def _r_ba_g13() -> dict[str, Any]:
    DF = math.exp(-0.05 * 2.0)
    C = DF * float(price_erfcx(1.0, 1.0, 2.0, 0.3))
    return {"atm_sigma": implied_normal_vol_brent(0.3989422804014327, 0.0, 0.0, 1.0)[0],
            "discounted_price": C, "discounted_sigma": implied_normal_vol_brent(C, 1.0, 1.0, 2.0, "call", DF)[0]}


def _r_ba27() -> dict[str, Any]:
    g = greeks_spot(100.0, 102.0, 0.5, 0.05, 0.02, 12.0)
    return {"gamma_S": g["gamma"], "d2V_dK2": g["dual_gamma"], "ratio": g["gamma"] / g["dual_gamma"],
            "exp_2_r_minus_q_T": spot_strike_gamma_ratio(0.05, 0.02, 0.5)}


def _r_ba28() -> dict[str, Any]:
    return {"gamma_atm": {k: greeks_forward(1.0, 1.0, 1.0, 10.0 ** -k)["gamma"] for k in (1, 2, 4, 6)},
            "vega_atm_limit": greeks_forward(1.0, 1.0, 1.0, 1e-12)["vega"]}


def _r_bl_g3() -> dict[str, Any]:
    out = {}
    for m in (0.1, 0.3):
        ex = float(h_of_m(m, 1.0))
        out[m] = {"exact": ex, "spec_err": float(prime_series_spec(m, 1.0)) - ex,
                  "err3": float(prime_series(m, 1.0, terms=3)) - ex, "err4": float(prime_series(m, 1.0)) - ex}
    return out


def _r_bl_g5() -> dict[str, Any]:
    return {2: {**call_of_more(2), "residual_at_spec": call_of_more_residual(0.27600, 2)},
            3: {**call_of_more(3), "residual_at_spec": call_of_more_residual(0.43670, 3)}}


def _r_bl_g6() -> dict[str, Any]:
    a = 1.0 / SQ2PI
    out = {}
    for name, c in (("a", a), ("2a", 2.0 * a)):
        out[name] = {"p_touch": float(touch_prob(c, 1.0, 1.0)), "mode_over_T": fp_mode(c, 1.0),
                     "median": fp_median(c, 1.0), "median_over_mode": fp_median(c, 1.0) / fp_mode(c, 1.0),
                     "t_rel_over_T": relative_median(c, 1.0, 1.0)}
    out["median_coefficient"] = 1.0 / float(ndtri(0.75)) ** 2
    return out


def _r_bl_g7() -> dict[str, Any]:
    return {"over_sqrt_T": {T: float(truncated_mean(1.0, 1.0, T)) / math.sqrt(T) for T in (1.0, 10.0, 100.0, 1e4)},
            "limit": 2.0 / SQ2PI}


def _r_bl_g9() -> dict[str, Any]:
    out = {}
    for cr in (1.0, 2.0, 0.3, 5.0):
        tp = take_profit(cr / SQ2PI, 1.0)
        out[cr] = {"e_plus_over_a": tp["e_plus"] / tp["a"], "joint": tp["joint"], "conditional": tp["conditional"]}
    return out


def _r_bl_g11() -> dict[str, Any]:
    t2c = DAYS_PER_YEAR / TRADING_DAYS_1900
    sd = K_1900 * SQ2PI * math.sqrt(t2c)
    return {"a1_undemeaned_target": K_1900 * math.sqrt(t2c), "trading_to_calendar": t2c,
            "undemeaned_ratio_drift5": undemeaned_ratio_expected(5.0, sd),
            "undemeaned_ratio_paper_drift": undemeaned_ratio_expected(B_1900 * t2c, sd)}


def _r_bl_g15() -> dict[str, Any]:
    t = reproduce_1900_tables()
    return {"a_table": t["a_table"], "a1": t["a1"], "b1": t["b1"], "median_1m": t["median_1m"],
            "median_1_trading_day": t["median_1_trading_day"],
            "primes": {k: {f: v[f] for f in ("m", "spread", "p_exercise", "p_profit", "sigma_T")}
                       for k, v in t["primes"].items()}}


#: golden id -> (setup, recipe, label, errata, where, note); the recipe recomputes ``values``
_SPECS: dict[str, tuple[dict[str, Any], Any, str, tuple[str, ...], str, str]] = {
    "BA-G1": ({"F": 0.0, "K": 0.0, "T": 1.0, "sigma_n": 1.0}, lambda: {"call": float(price_erfcx(0.0, 0.0, 1.0, 1.0))},
              "[spec✓ BA.C01]", (), "§2.2", "ATM forward price phi(0) sigma_T"),
    "BA-G2": ({"call": (100.0, 1.0, 1.0, 100.0), "put": (100.0, 100.0, 1.0, 100.0), "keys": "(F, K, T, sigma_n)"},
              lambda: {"call": float(price_erfcx(100.0, 1.0, 1.0, 100.0)),
                       "put": float(price_erfcx(100.0, 100.0, 1.0, 100.0, "put"))},
              "[spec✓ GV-ME-26, _p5_oracle]", (), "§2.2", "equals _p5_oracle.bachelier at r = 0"),
    "BA-G3": ({"F": -0.5, "K": -1.0, "T": 1.0, "sigma_n": 0.8},
              lambda: {"call": float(price_erfcx(-0.5, -1.0, 1.0, 0.8)),
                       "put": float(price_erfcx(-0.5, -1.0, 1.0, 0.8, "put"))},
              "[own]", (), "§2.2", "negative forward and strike"),
    "BA-G7": ({"F": "d", "K": 0.0, "T": 1.0, "sigma_n": 1.0, "phi_floor": PHI_FLOOR}, _r_ba_g7,
              "[spec✓ BA-12]", ("BA-12",), "§0.3 BA4, §2.2",
              "quad reference of the OTM tail (phi factored out) and the price_underflow threshold d with "
              "phi(d) = 1e-300"),
    "BA-G8": ({"F": 0.3, "K": 0.1, "T": 2.0, "sigma_n": 0.5, "right": "call"},
              lambda: greeks_forward(0.3, 0.1, 2.0, 0.5), "[own]", ("BA-27",), "§2.2", "forward-space Greeks"),
    "BA-G10": ({"S": 100.0, "K": 95.0, "T": 0.5, "r": 0.05, "q": 0.02, "sigma_n": 20.0},
               lambda: {"call": greeks_spot(100.0, 95.0, 0.5, 0.05, 0.02, 20.0),
                        "put": greeks_spot(100.0, 95.0, 0.5, 0.05, 0.02, 20.0, "put")},
               "[own]", ("BA-18",), "§2.2", "discounted spot-space prices and Greeks"),
    "BA-G12": (dict(IV_LATTICE), lambda: {"n_cells": len(iv_lattice_cells())}, "[own]", ("BA-18",), "§2.2",
               "round-trip lattice (rule, no value); 1056 cells"),
    "BA-G13": ({"atm": (0.3989422804014327, 0.0, 0.0, 1.0), "discounted": {"F": 1.0, "K": 1.0, "T": 2.0, "r": 0.05,
                                                                          "sigma_n": 0.3}},
               _r_ba_g13, "[own]", ("BA-18",), "§2.2", "ATM closed-form normal IV, undiscounted and discounted"),
    "BA-27": ({"S": 100.0, "K": 102.0, "T": 0.5, "r": 0.05, "q": 0.02, "sigma_n": 12.0}, _r_ba27, "[errata-fix BA-27]",
              ("BA-27",), "§0.4, §2.2 BA-G20", "Gamma_S / d2V/dK2 = e^{2(r-q)T}"),
    "BA-28": ({"F": 1.0, "K": 1.0, "T": 1.0, "sigma_n": "10^-k"}, _r_ba28, "[errata-fix BA-28]", ("BA-28",),
              "§0.4, §2.2 BA-G11", "ATM gamma grows like phi(0)/sigma_T; vega -> sqrt(T) phi(0)"),
    "BL-G1": ({"sigma_n": 1.0, "T": 1.0}, lambda: atm_quantities(1.0, 1.0), "[spec✓ BA-05]", ("BA-05",), "§3.2",
              "ATM quantities per unit sigma_T"),
    "BL-G3": ({"sigma_T": 1.0, "m": (0.1, 0.3)}, _r_bl_g3, "[spec✓ BA-01]", ("BA-01",), "§3.2",
              "prime series errors: spec form, 3-term, 4-term"),
    "BL-G4": ({"sigma_T": 1.0, "m": (0.1, 0.3, 0.6, 1.0)},
              lambda: {m: float(prime_law_ratio(m, 1.0)) for m in (0.1, 0.3, 0.6, 1.0)},
              "[spec✓ BA-11]", ("BA-11",), "§3.2", "h (m + h) / a^2"),
    "BL-G5": ({"n": (2, 3), "spec_u": {2: 0.27600, 3: 0.43670}}, _r_bl_g5, "[spec✓ BA-02, BA-20]",
              ("BA-02", "BA-20"), "§3.2", "calls-of-more roots"),
    "BL-G6": ({"sigma_n": 1.0, "T": 1.0, "c": ("a", "2a")}, _r_bl_g6, "[spec✓ BA-04]", ("BA-04", "BA-25"), "§3.2",
              "first-passage touch, mode, median, relative median"),
    "BL-G7": ({"c": 1.0, "sigma_n": 1.0, "T": (1.0, 10.0, 100.0, 1e4)}, _r_bl_g7, "[spec✓ BA-22]", ("BA-22",),
              "§3.2", "truncated mean / sqrt(T) increasing to 2c/(sigma_n sqrt(2 pi))"),
    "BL-G8": ({"sigma_n": 1.0, "T": 1.0, "c": ("a", "2a", 1.7)},
              lambda: {name: float(no_touch_mass(c, 1.0, 1.0))
                       for name, c in (("a", 1.0 / SQ2PI), ("2a", 2.0 / SQ2PI), ("1.7", 1.7))},
              "[own]", (), "§3.2", "absorbed mass = 1 - P_touch"),
    "BL-G9": ({"sigma_T": 1.0, "c_over_a": (1.0, 2.0, 0.3, 5.0)}, _r_bl_g9, "[spec✓ BA-03, BA-15, BA-21]",
              ("BA-03", "BA-15", "BA-21"), "§3.2", "take-profit E+/a, joint and conditional probabilities"),
    "BL-G11": ({"k": K_1900, "dt_trading_day": "365/307 calendar days", "drift": 5.0}, _r_bl_g11,
               "[spec✓ BA-14, BA-16]", ("BA-14", "BA-16"), "§3.2",
               "estimation targets: a1 from undemeaned trading-day differences, ratio bias 1.066 at 5 c per step"),
    "BL-G12": ({"inputs": "reproduce_1900_tables()['directional_inputs'] (drift, a)"},
               lambda: dict(reproduce_1900_tables()["directional"]), "[spec✓ BA-07, BA-17, BA-19]",
               ("BA-07", "BA-17", "BA-19", "BA-24"), "§3.2", "directional probabilities Phi(drift / (a sqrt(2 pi)))"),
    "BL-G13": ({"rows": "fwd_1m (7.92, 5 sqrt 30), cash_30d (25, 5 sqrt 30), cash_1y (300, 5 sqrt 365)"},
               lambda: dict(reproduce_1900_tables()["advantage"]), "[spec✓ BA-09]", ("BA-09",), "§3.2",
               "(exact, as printed) buyer advantage"),
    "BL-G14": ({"cases": "(sigma_ln, T, r): (.2, 1, 0), (.2, 1, .05), (.05, .25, .05); S0 100, K = F"},
               lambda: {key: bridge_ratios(*key) for key in ((0.2, 1.0, 0.0), (0.2, 1.0, 0.05), (0.05, 0.25, 0.05))},
               "[spec✓ BA-10]", ("BA-10",), "§3.2", "vol bridge ratios"),
    "BL-G15": ({"k": K_1900, "t_days": (10, 20, 30, 45), "h": (50, 25, 10)}, _r_bl_g15,
               "[spec✓ BA-06; errata-fix BA-26]", ("BA-06", "BA-08", "BA-26"), "§3.2",
               "1900 replication: a table, a1, b1, median spreads, prime table (calculated, not as printed)"),
}

#: contract Appendix A rows of this domain -> the GOLDENS ids that carry them
APPENDIX_A_ROWS = _ro({i: (i,) for i in ("BA-G1", "BA-G2", "BA-G3", "BA-G7", "BA-G8", "BA-G10", "BA-G12",
                                         "BA-G13", "BL-G1", "BL-G3", "BL-G4", "BL-G5", "BL-G6", "BL-G7", "BL-G8",
                                         "BL-G9", "BL-G12", "BL-G13", "BL-G14", "BL-G15")})


def recompute(gid: str) -> dict[str, Any]:
    """Recompute the values of golden ``gid`` from this module's functions (the replay of the stored literals)."""
    return _SPECS[gid][1]()


# Values below were computed with the functions above (numpy 2.5.5 / scipy 1.18.1) through ``recompute`` and are
# replayed on both venvs by tests/infra/test_p8_oracle_bachelier.py (rtol 1e-11).
_VALUES = {'BA-G1': {'call': 0.3989422804014327},
 'BA-G2': {'call': 107.4914161991277, 'put': 39.89422804014327},
 'BA-G3': {'call': 0.6295360103159497, 'put': 0.1295360103159498},
 'BA-G7': {'underflow_d': -37.14449055687825,
           'phi_at_underflow_d': 1.0000000000001743e-300,
           'price_quad': {-8.0: 7.550262411946499e-17,
                          -15.0: 2.4260250875289832e-52,
                          -30.0: 1.6319567340914018e-199,
                          -37.0: 1.5451991905122024e-301}},
 'BA-G8': {'price': 0.3933039556972636,
           'delta': 0.6113512946052392,
           'gamma': 0.5420673935524315,
           'vega': 0.5420673935524316,
           'theta': -0.06775842419405394,
           'rho': 0.0,
           'epsilon': 0.0,
           'dual_delta': -0.6113512946052392,
           'dual_gamma': 0.5420673935524315,
           'vanna': -0.21682695742097258,
           'volga': 0.08673078296838903},
 'BA-G10': {'call': {'price': 9.25101455934427,
                     'forward': 101.51130646157189,
                     'delta': 0.6706520475971877,
                     'gamma': 0.02549966418628001,
                     'vega': 0.2474603521656229,
                     'theta': -6.498612458136807,
                     'rho': 28.90709510018724,
                     'epsilon': -33.53260237985938,
                     'rho_b': -4.625507279672135,
                     'dual_delta': -0.660667339407231,
                     'dual_gamma': 0.02474603521656229,
                     'vanna': -0.00817820861397804,
                     'volga': 0.002622901056466883},
            'put': {'price': 2.9004728271190747,
                    'forward': 101.51130646157189,
                    'delta': -0.31939778615198045,
                    'gamma': 0.02549966418628001,
                    'vega': 0.2474603521656229,
                    'theta': -3.8459900435005627,
                    'rho': -17.420125721158556,
                    'epsilon': 15.969889307599018,
                    'rho_b': -1.4502364135595374,
                    'dual_delta': 0.3146425726211016,
                    'dual_gamma': 0.02474603521656229,
                    'vanna': -0.00817820861397804,
                    'volga': 0.002622901056466883}},
 'BA-G12': {'n_cells': 1056},
 'BA-G13': {'atm_sigma': 1.0, 'discounted_price': 0.15314995381804053, 'discounted_sigma': 0.3},
 'BA-27': {'gamma_S': 0.04717316555311661,
           'd2V_dK2': 0.04577898781436636,
           'ratio': 1.0304545339535167,
           'exp_2_r_minus_q_T': 1.030454533953517},
 'BA-28': {'gamma_atm': {1: 3.989422804014327, 2: 39.89422804014327, 4: 3989.4228040143266, 6: 398942.2804014327},
           'vega_atm_limit': 0.3989422804014327},
 'BL-G1': {'sigma_T': 1.0,
           'a': 0.3989422804014327,
           'straddle': 0.7978845608028654,
           'p_exceed_a': 0.3449678672755814,
           'p_abs_exceed_2a': 0.4249374836833619,
           'z75': 0.6744897501960817,
           'median_spread': 0.6744897501960817,
           'alpha_over_k_sqrt_t': 1.6906950787902986},
 'BL-G3': {0.1: {'exact': 0.3509353312047147,
                 'spec_err': 0.001996372000732327,
                 'err3': 1.6605987251949728e-06,
                 'err4': -1.660776460798985e-09},
           0.3: {'exact': 0.26676124211720986,
                 'spec_err': 0.018085843520351808,
                 'err3': 0.0001334409022872851,
                 'err4': -1.2021173482201775e-06}},
 'BL-G4': {0.1: 0.9943086701169058, 0.3: 0.9499543651860266, 0.6: 0.8146409242978431, 1.0: 0.5671010681384868},
 'BL-G5': {2: {'n': 2,
               'u_star': 0.2760298047981433,
               'r_over_a': 0.6919041133479018,
               'p_success': 0.39126258713463435,
               'posexp_over_sigma_T': 0.5520596095962866,
               'residual_at_spec': -4.146647114627866e-05},
           3: {'n': 3,
               'u_star': 0.43632656379365165,
               'r_over_a': 1.0937085017777541,
               'p_success': 0.3312999057064562,
               'posexp_over_sigma_T': 0.6544898456904775,
               'residual_at_spec': 0.0006208243862714236}},
 'BL-G6': {'a': {'p_touch': 0.6899357345511627,
                 'mode_over_T': 0.05305164769729845,
                 'median': 0.34983996664972244,
                 'median_over_mode': 6.594328014953198,
                 't_rel_over_T': 0.17844847074101267},
           '2a': {'p_touch': 0.4249374836833619,
                  'mode_over_T': 0.2122065907891938,
                  'median': 1.3993598665988898,
                  'median_over_mode': 6.594328014953198,
                  't_rel_over_T': 0.40952700888679283},
           'median_coefficient': 2.1981093383177326},
 'BL-G7': {'over_sqrt_T': {1.0: 0.16663094117537258,
                           10.0: 0.5212218659909391,
                           100.0: 0.7018706624094294,
                           10000.0: 0.7879244546984571},
           'limit': 0.7978845608028654},
 'BL-G8': {'a': 0.31006426544883725, '2a': 0.5750625163166381, '1.7': 0.910869074482914},
 'BL-G9': {1.0: {'e_plus_over_a': 0.6975601343881456,
                 'joint': 0.022533007290518214,
                 'conditional': 0.07267205480096292},
           2.0: {'e_plus_over_a': 0.9411573722440809,
                 'joint': 0.13033269117800594,
                 'conditional': 0.2266409085620924},
           0.3: {'e_plus_over_a': 0.27148811412052504,
                 'joint': 0.000676623012854205,
                 'conditional': 0.007102499219914456},
           5.0: {'e_plus_over_a': 0.9999812307578506,
                 'joint': 0.4539587520354049,
                 'conditional': 0.4758848440872447}},
 'BL-G11': {'a1_undemeaned_target': 5.451892060177881,
            'trading_to_calendar': 1.1889250814332248,
            'undemeaned_ratio_drift5': 1.06619550600933,
            'undemeaned_ratio_paper_drift': 1.0002637505529934},
 'BL-G12': {'fwd_1m_nb_computed': 0.54592530582943,
            'fwd_1m_as_printed': 0.5458777958590274,
            'cash_30d_drift_25': 0.6421392488039085,
            'cash_30d_drift_coupon': 0.640275019287767,
            'cash_1y_drift_300': 0.8948781482611958,
            'cash_1y_drift_300_a95.5': 0.894937505024774,
            'cash_1y_drift_25n_over_30': 0.8980105588898478},
 'BL-G13': {'fwd_1m': (0.571821898071045, 0.563165696505782),
            'cash_30d': (0.7141700550084294, 0.6566960828974558),
            'cash_1y': (0.9628494748434412, 0.8054680418352487)},
 'BL-G14': {(0.2, 1.0, 0.0): {'F': 100.0,
                              'exact_over_first_order': 0.998335830360034,
                              'series': 0.9983333333333333,
                              'F_rule_ratio': 1.0016669437170913,
                              'S_rule_ratio': 1.0016669437170913},
            (0.2, 1.0, 0.05): {'F': 105.12710963760242,
                               'exact_over_first_order': 0.9983358303600343,
                               'series': 0.9983333333333333,
                               'F_rule_ratio': 1.0016669437170913,
                               'S_rule_ratio': 0.9528150704133977},
            (0.05, 0.25, 0.05): {'F': 101.25784515406345,
                                 'exact_over_first_order': 0.9999739589436735,
                                 'series': 0.9999739583333334,
                                 'F_rule_ratio': 1.0000260417344808,
                                 'S_rule_ratio': 0.987603518732741}},
 'BL-G15': {'a_table': {10: 15.811388300841898,
                        20: 22.360679774997898,
                        30: 27.386127875258307,
                        45: 33.54101966249685},
            'a1': 5.451892060177881,
            'b1': 0.31387622149837135,
            'median_1m': 46.30159162582103,
            'median_1_trading_day': 9.217487076238646,
            'primes': {(10, 50): {'m': -47.804469474629194,
                                  'spread': 2.195530525370806,
                                  'p_exercise': 0.8861240480501464,
                                  'p_profit': 0.4779114335969103,
                                  'sigma_T': 39.63327297606011},
                       (10, 25): {'m': -15.874125508587216,
                                  'spread': 9.125874491412784,
                                  'p_exercise': 0.6556151453406653,
                                  'p_profit': 0.4089456835069821,
                                  'sigma_T': 39.63327297606011},
                       (10, 10): {'m': 13.417924567926093,
                                  'spread': 23.417924567926093,
                                  'p_exercise': 0.3674736168290139,
                                  'p_profit': 0.27730534863539713,
                                  'sigma_T': 39.63327297606011},
                       (20, 50): {'m': -42.82490918523325,
                                  'spread': 7.175090814766747,
                                  'p_exercise': 0.7775811372634347,
                                  'p_profit': 0.44906953030845015,
                                  'sigma_T': 56.049912163979286},
                       (20, 25): {'m': -5.094068422713311,
                                  'spread': 19.90593157728669,
                                  'p_exercise': 0.5362078180681051,
                                  'p_profit': 0.36123991146735057,
                                  'sigma_T': 56.049912163979286},
                       (20, 10): {'m': 31.680879276397437,
                                  'spread': 41.680879276397434,
                                  'p_exercise': 0.2859599566037436,
                                  'p_profit': 0.2285475664448013,
                                  'sigma_T': 56.049912163979286},
                       (30, 50): {'m': -37.32508276276556,
                                  'spread': 12.674917237234439,
                                  'p_exercise': 0.706685029638731,
                                  'p_profit': 0.4267559092126636,
                                  'sigma_T': 68.64684246478267},
                       (30, 25): {'m': 4.912439834950472,
                                  'spread': 29.912439834950472,
                                  'p_exercise': 0.47147562076954425,
                                  'p_profit': 0.3315112913213579,
                                  'sigma_T': 68.64684246478267},
                       (30, 10): {'m': 47.26601732216813,
                                  'spread': 57.26601732216813,
                                  'p_exercise': 0.24555675995812254,
                                  'p_profit': 0.20208077504124095,
                                  'sigma_T': 68.64684246478267},
                       (45, 50): {'m': -28.973573678112956,
                                  'spread': 21.026426321887044,
                                  'p_exercise': 0.6348085913543078,
                                  'p_profit': 0.4012582191199405,
                                  'sigma_T': 84.07486824596893},
                       (45, 25): {'m': 18.741928862010248,
                                  'spread': 43.74192886201025,
                                  'p_exercise': 0.4117990738336059,
                                  'p_profit': 0.30143646961419057,
                                  'sigma_T': 84.07486824596893},
                       (45, 10): {'m': 67.76422371239701,
                                  'spread': 77.76422371239701,
                                  'p_exercise': 0.21012183636134285,
                                  'p_profit': 0.1774985125469868,
                                  'sigma_T': 84.07486824596893}}}}

GOLDENS = _ro({gid: Golden(gid, setup, _VALUES[gid], label, errata, where, note)
               for gid, (setup, _recipe, label, errata, where, note) in _SPECS.items()})
