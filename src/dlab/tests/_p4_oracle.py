"""Independent golden oracle for the Phase 4 structures tests (contract §1.2).

Purpose
    Every golden value of Phase 4 (plugs, caps, leg values, deep-leg residuals, plateaus, the T3
    grid) comes from this module, ``dlab.tests._p3_oracle``, the repo's Lewis oracle
    ``dlab.tests.oracles.heston_lewis`` or in-test scipy; never from ``dlab.structures`` and never
    from the engine an adapter wraps. This is a plain textbook transcription on numpy / scipy,
    written separately from ``dlab.greeks`` and ``dlab.models``: own BSM on scipy ``ndtr``, own CRR
    and Leisen-Reimer lattices, own log-space Crank-Nicolson PDE, own Merton Poisson series and
    Merton characteristic function, own Gil-Pelaez Heston. The only ``dlab`` import is the Lewis
    integrator of ``dlab.tests.oracles.heston_lewis``, itself an oracle. Validated in
    ``tests/infra/test_p4_oracle.py``.

Models and equations (w = +1 call, -1 put; b = r - q; continuous r, q; T in ACT/365F years)
    BSM         d1 = [ln(S/K) + (b + sigma^2/2) T] / (sigma sqrt T), d2 = d1 - sigma sqrt T,
                V = w [S e^{-qT} N(w d1) - K e^{-rT} N(w d2)]; T <= 0 gives the payoff
                max(w(S - K), 0); sigma <= 0 gives max(w(S e^{-qT} - K e^{-rT}), 0)
    Greeks      delta = w e^{-qT} N(w d1); gamma = e^{-qT} n(d1)/(S sigma sqrt T);
                vega = S e^{-qT} n(d1) sqrt T (per 1.00 sigma); theta = dV/dt per calendar year
                = -S e^{-qT} n(d1) sigma/(2 sqrt T) + w [q S e^{-qT} N(w d1) - r K e^{-rT} N(w d2)];
                rho = w K T e^{-rT} N(w d2) (q fixed); epsilon = -w S T e^{-qT} N(w d1);
                rho_b = -T V = rho + epsilon (ERRATA GV-02)
    Skew marks  sigma(K) = max(atm - slope ln(K/F) atm, floor) with F frozen (ERRATA DO-17, MC8)
    CRR         u = e^{sigma sqrt dt}, d = 1/u, p = (e^{b dt} - d)/(u - d), backward induction
    LR          Leisen-Reimer with the Peizer-Pratt method-2 inversion (odd n only)
    PDE         theta-scheme in x = ln S (Crank-Nicolson after ``rannacher_steps`` implicit
                steps) on n_space nodes centred at ln S, half-width max(5 w, |ln(K/S)| + 3 w),
                w = sigma sqrt T, Dirichlet walls at the discounted forward intrinsic; ONE strike
                per call (the library's published grid recipe, contract §5.1)
    Merton      series sum_k Poisson(k; lam' T) BS(S, K, T, r_k, q, sigma_k) with lam' = lam m_J,
                m_J = e^{mu_J + delta^2/2}, sigma_k^2 = sigma^2 + k delta^2/T,
                r_k = r - lam (m_J - 1) + k ln(m_J)/T; the window covers Poisson(lam' T) and
                Poisson(lam T) (ERRATA MS-03, MS-26). Also the Lewis (2001) single integral with
                the Merton CF of x = ln(S_T/F):
                phi(z) = exp(i z (-sigma^2/2 - lam (m_J - 1)) T - sigma^2 z^2 T/2
                             + lam T (e^{i z mu_J - delta^2 z^2/2} - 1))
    Heston      ``heston_lewis``: Lewis (2001) through ``heston_call_lewis`` (the golden; HP-01).
                ``heston_gp``: an own Gil-Pelaez P1/P2, either with adaptive unit-panel
                quadrature (an independent cross-check) or with the legacy 160-node
                Gauss-Legendre rule on (0, 200], which reproduces the DO-01 artifact
    Plug solve  K_d, K_a, K_b = ratios x L (L = level, default ref);
                fixed = C(K_d) + P(K_a) - P(K_b); budget = m ref; c* = fixed - budget;
                g(K) = fixed - C(K) - budget (increasing); brentq on bracket x L;
                cap_vs_level = K/L - 1, cap_vs_reference = K/ref - 1 (owner decision D6)
    Sleeve      (1 - m) ref e^{(r_s - e) t} per reference share (owner decision D7)
    Payoff      nav_T(S_T) = sum_i side_i payoff_i(S_T) + sleeve_T; plateaus (ERRATA DO-04, D7):
                upside = (K_c - K_d + sleeve_T)/ref - 1, buffer = (K_a - K_d + sleeve_T)/ref - 1,
                shift_below_buffer_end = (K_a - K_b - K_d + sleeve_T)/ref
    T3 grid     pnl[i, j] = sum_k N_k [V_k(S (1 + ds_i), sigma_k + dv_j) - V_k(S, sigma_k)],
                N_k = side_k contracts M; sticky strike: sigma_k frozen at sigma(K_k) (DO-25)

Units
    Strikes, spots and values: currency per share. Caps and returns: decimal. Vols and vol
    shocks: absolute decimal. T: years. USD amounts use N = side x contracts x M, with
    M = ``CONTRACT_MULTIPLIER`` = 100.

Constants
    Inputs, tagged per contract S13: the shared mock (contract §1.4, PROPOSED), the tickets
    (OBSERVED; the Ticket-B strike-setting level INFERRED), F5 (INFERRED), F1 (SPEC) and F2
    (market INFERRED per ERRATA DO-09, model sets SPEC). Goldens: full-precision values computed
    once with the functions of this module; each comment names the computation and the ERRATA
    ids. ``tests/infra/test_p4_oracle.py`` recomputes every golden from the inputs.

Sources: Phase 4 interface contract §1.2, §1.4, §0.3 (S1, S2, S3, S5, S13, S15), §0.4,
    Appendix A; SPEC_DEFINED_OUTCOME_STRUCTURES §3.2-§3.7, §4 (T1-T3, F1-F7), §9;
    specs/COMPONENT_CATALOG.md DO.C01-DO.C13; ERRATA DO-01, DO-02, DO-03, DO-04, DO-05, DO-06,
    DO-08, DO-09, DO-11, DO-13, DO-14, DO-15, DO-16, DO-17, DO-24, DO-25, DO-26, MC8, MC9, MS-03,
    MS-26, HP-01, GV-02.

Limitations
    Scalar, loop-based and slow by design (a test oracle, not a pricer). ``fdm`` mirrors the
    library's published grid recipe, so it measures that discretisation, not the exact BS value;
    its numbers are grid-dependent goldens ("approximate" in contract Appendix A).
    ``heston_gp(..., quad="gl")`` reproduces a quadrature artifact (ERRATA DO-01) on purpose and
    is never a golden for a correct price. Lewis prices are good to about 1e-13 of S e^{-qT}.
    ``oracle_solve_plug`` neither diagnoses existence nor expands the bracket: pass a wider
    ``bracket`` (for example (1.01, 10.0)) for plugs above 3 L.
"""
from __future__ import annotations

import cmath
import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, optimize, stats
from scipy.linalg import solve_banded
from scipy.special import ndtr

from dlab.tests.oracles.heston_lewis import heston_call_lewis, lewis_call_from_cf

__all__ = [
    # pricing
    "bs", "bs_greeks", "bs_iv", "skew", "forward", "forward_intrinsic", "crr", "lr", "fdm",
    "merton_series", "merton_cf", "merton_lewis", "bs_lewis", "heston_lewis", "heston_gp",
    "variance_matched_sigma",
    # structures
    "oracle_solve_plug", "sleeve", "nav_T", "plateaus", "package_value", "package_greeks",
    "t3_grid",
    # input constants
    "CONTRACT_MULTIPLIER", "MOCK", "TICKET_A", "TICKET_B", "F5", "F1", "F2",
    # golden constants
    "MOCK_F0", "MOCK_FORWARD_INTRINSIC", "MOCK_BUDGET", "MOCK_SLEEVE_STATIC", "MOCK_SLEEVE_D7",
    "MERTON_SIGMA_DIFF", "MOCK_MARKS", "T1", "T1_INFORMATIONAL", "T2", "D6",
    "TICKET_B_CAP_VS_REFERENCE", "TICKET_B_CAP_VS_LEVEL", "TICKET_B_OBSERVED_STRIKE_PLUGS",
    "PLATEAUS", "TICKET_B_SLEEVE_60D", "TICKET_B_SLEEVE_STATIC", "INCEPTION_GREEKS", "EXISTENCE",
    "ITEM2", "MONOTONICITY", "F3_POINTS", "CAP_GRIDS", "DEEP_PUT", "SMILES", "SKEW_ATM_PUT_IV",
    "F5_FORWARD", "F5_SIGMAS", "F5_LEG_VALUES", "F5_PACKAGE", "F5_ASYMPTOTES", "T3_PNL",
    "T3_BASE_VALUE_USD", "T3_BASE_VALUE_USD_STAMPED_AT_TRADE", "EDGE_CASES", "T4_M_STAR",
    "TICKET_A_DATES_CAP", "F1_VALUES", "F2_VALUES",
]

_SQ2PI = math.sqrt(2.0 * math.pi)

#: shares per FLEX contract (SPEC §2.1); the oracle keeps its own copy (it never imports dlab)
CONTRACT_MULTIPLIER = 100.0


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _w(cp: Any) -> float:
    """+1 for a call, -1 for a put; accepts +1 / -1 or "call" / "put"."""
    if isinstance(cp, str):
        if cp == "call":
            return 1.0
        if cp == "put":
            return -1.0
    elif isinstance(cp, (int, np.integer)) and not isinstance(cp, bool) and cp in (1, -1):
        return float(cp)
    raise ValueError(f"cp must be +1 / -1 or 'call' / 'put', got {cp!r}")


def forward(S: float, r: float, q: float, T: float) -> float:
    """F = S e^{(r - q) T}."""
    return float(S) * math.exp((r - q) * T)


def forward_intrinsic(S: float, K: float, T: float, r: float, q: float) -> float:
    """S e^{-qT} - K e^{-rT} (a parity value; label "Q-model-free")."""
    return float(S) * math.exp(-q * T) - float(K) * math.exp(-r * T)


# --------------------------------------------------------------------------------------------- #
# Black-Scholes-Merton (scalar)
# --------------------------------------------------------------------------------------------- #
def bs(S, K, T, r, q, sig, cp) -> float:
    """Generalized BSM value per share (scalar), with the T <= 0 and sigma <= 0 limits."""
    w = _w(cp)
    S, K, T, r, q, sig = (float(x) for x in (S, K, T, r, q, sig))
    if T <= 0.0:
        return max(w * (S - K), 0.0)
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    if sig <= 0.0:
        return max(w * (S * dq - K * dr), 0.0)
    v = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / v
    d2 = d1 - v
    return w * (S * dq * float(ndtr(w * d1)) - K * dr * float(ndtr(w * d2)))


def bs_greeks(S, K, T, r, q, sig, cp) -> dict[str, float]:
    """Price and raw Greeks per share (T > 0, sig > 0): price, delta, gamma, vega (per 1.00 sigma),
    theta (dV/dt per calendar year), rho (q fixed), epsilon, rho_b (= -T V), d1, d2."""
    w = _w(cp)
    S, K, T, r, q, sig = (float(x) for x in (S, K, T, r, q, sig))
    if not (T > 0.0 and sig > 0.0 and S > 0.0):
        raise ValueError("bs_greeks needs T > 0, sig > 0 and S > 0")
    rt = math.sqrt(T)
    v = sig * rt
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / v
    d2 = d1 - v
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    n1 = math.exp(-0.5 * d1 * d1) / _SQ2PI
    N1, N2 = float(ndtr(w * d1)), float(ndtr(w * d2))
    price = w * (S * dq * N1 - K * dr * N2)
    return {
        "price": price,
        "delta": w * dq * N1,
        "gamma": dq * n1 / (S * v),
        "vega": S * dq * n1 * rt,
        "theta": -S * dq * n1 * sig / (2.0 * rt) + w * (q * S * dq * N1 - r * K * dr * N2),
        "rho": w * K * T * dr * N2,
        "epsilon": -w * S * T * dq * N1,
        "rho_b": -T * price,
        "d1": d1,
        "d2": d2,
    }


def bs_iv(price, S, K, T, r, q, cp, *, sig_hi: float = 10.0) -> float:
    """Brent inversion of ``bs`` on [0, sig_hi]: exactly 0.0 when ``price`` equals the sigma = 0
    bound, NaN below it, at or above bs(sig_hi), at T <= 0 or for a NaN input."""
    p = float(price)
    if math.isnan(p) or float(T) <= 0.0:
        return math.nan

    def f(s):
        return bs(S, K, T, r, q, s, cp) - p

    lo = f(0.0)
    if lo == 0.0:
        return 0.0
    hi = f(sig_hi)
    if not (lo < 0.0 < hi):
        return math.nan
    return float(optimize.brentq(f, 0.0, sig_hi, xtol=1e-15, rtol=4.0 * np.finfo(float).eps,
                                 maxiter=500))


def skew(K, atm, slope, floor, F):
    """Log-moneyness skew marks sigma(K) = max(atm - slope ln(K/F) atm, floor), F frozen.
    Scalar K gives a float; an array K gives an array."""
    Ka = np.asarray(K, dtype=float)
    out = np.maximum(atm - slope * np.log(Ka / F) * atm, floor)
    return float(out) if Ka.ndim == 0 else out


# --------------------------------------------------------------------------------------------- #
# lattices and PDE (one strike per call)
# --------------------------------------------------------------------------------------------- #
def _rollback(S, K, T, r, w, u, d, p, n) -> float:
    j = np.arange(n + 1)
    ST = S * u ** j * d ** (n - j)
    V = np.maximum(w * (ST - K), 0.0)
    disc = math.exp(-r * T / n)
    for _ in range(n):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
    return float(V[0])


def crr(S, K, T, r, q, sig, n, cp) -> float:
    """Cox-Ross-Rubinstein European value with n steps."""
    dt = T / n
    u = math.exp(sig * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    return _rollback(float(S), float(K), T, r, _w(cp), u, d, p, int(n))


def _pp2(z: float, n: int) -> float:
    """Peizer-Pratt method-2 inversion h^{-1}(z) for n steps."""
    return 0.5 + math.copysign(0.5, z) * math.sqrt(
        1.0 - math.exp(-((z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))) ** 2) * (n + 1.0 / 6.0)))


def lr(S, K, T, r, q, sig, n, cp) -> float:
    """Leisen-Reimer European value (Peizer-Pratt method 2); n must be odd."""
    n = int(n)
    if n % 2 != 1:
        raise ValueError("Leisen-Reimer needs an odd number of steps")
    S, K = float(S), float(K)
    dt = T / n
    v = sig * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / v
    d2 = d1 - v
    pbar = _pp2(d1, n)
    p = _pp2(d2, n)
    g = math.exp((r - q) * dt)
    u = g * pbar / p
    d = (g - p * u) / (1.0 - p)
    return _rollback(S, K, T, r, _w(cp), u, d, p, n)


def fdm(S, K, T, r, q, sig, cp, n_space: int = 301, n_time: int = 200,
        rannacher_steps: int = 2) -> float:
    """Log-space theta-scheme PDE value of ONE strike (Crank-Nicolson after ``rannacher_steps``
    fully implicit steps). Grid: n_space nodes on x = ln S' centred at ln S, half-width
    max(5 w, |ln(K/S)| + 3 w), w = sig sqrt T; Dirichlet walls at the discounted forward intrinsic
    of the remaining time; banded solve per step. Requires odd n_space (ln S on the centre node)."""
    if n_space % 2 != 1 or n_space < 3 or n_time < 1:
        raise ValueError("fdm needs an odd n_space >= 3 and n_time >= 1")
    S, K = float(S), float(K)
    w = _w(cp)
    width = sig * math.sqrt(T)
    half = max(5.0 * width, abs(math.log(K / S)) + 3.0 * width)
    x = np.linspace(math.log(S) - half, math.log(S) + half, n_space)
    dx = x[1] - x[0]
    Sx = np.exp(x)
    dt = T / n_time
    nu = r - q - 0.5 * sig * sig
    a = 0.5 * sig ** 2 / dx ** 2 - nu / (2.0 * dx)
    b = -sig ** 2 / dx ** 2 - r
    c = 0.5 * sig ** 2 / dx ** 2 + nu / (2.0 * dx)
    V = np.maximum(w * (Sx - K), 0.0)
    ni = n_space - 2
    for m in range(n_time):
        th = 1.0 if m < rannacher_steps else 0.5
        tau = (m + 1) * dt
        lo = max(w * (Sx[0] * math.exp(-q * tau) - K * math.exp(-r * tau)), 0.0)
        hi = max(w * (Sx[-1] * math.exp(-q * tau) - K * math.exp(-r * tau)), 0.0)
        Vi = V[1:-1]
        rhs = Vi + (1.0 - th) * dt * (a * V[:-2] + b * Vi + c * V[2:])
        rhs[0] += th * dt * a * lo
        rhs[-1] += th * dt * c * hi
        ab = np.zeros((3, ni))
        ab[0, 1:] = -th * dt * c
        ab[1, :] = 1.0 - th * dt * b
        ab[2, :-1] = -th * dt * a
        V = np.concatenate(([lo], solve_banded((1, 1), ab, rhs), [hi]))
    return float(V[n_space // 2])


# --------------------------------------------------------------------------------------------- #
# Merton jump diffusion
# --------------------------------------------------------------------------------------------- #
def merton_series(S, K, T, r, q, sig, lam, muj, dlt, cp) -> float:
    """Merton (1976) Poisson mixture of BS values (ERRATA MS-03, MS-26 window, scipy weights)."""
    mJ = math.exp(muj + 0.5 * dlt * dlt)
    mu = lam * mJ * T
    top = max(mu, lam * T)
    kmax = int(top + 15.0 * math.sqrt(top) + 60.0)
    terms = []
    for k in range(kmax + 1):
        wk = float(stats.poisson.pmf(k, mu))
        sk = math.sqrt(sig * sig + k * dlt * dlt / T)
        rk = r - lam * (mJ - 1.0) + k * math.log(mJ) / T
        terms.append(wk * bs(S, K, T, rk, q, sk, cp))
    return math.fsum(terms)


def merton_cf(T, sig, lam, muj, dlt) -> Callable[[complex], complex]:
    """Merton CF of x = ln(S_T/F) (E e^x = 1), for ``lewis_call_from_cf``."""
    mJ = math.exp(muj + 0.5 * dlt * dlt)
    drift = (-0.5 * sig * sig - lam * (mJ - 1.0)) * T

    def phi(z: complex) -> complex:
        z = complex(z)
        return cmath.exp(1j * z * drift - 0.5 * sig * sig * z * z * T
                         + lam * T * (cmath.exp(1j * z * muj - 0.5 * dlt * dlt * z * z) - 1.0))
    return phi


def _lewis(cf, S, K, T, r, q, cp, **quad_kw) -> float:
    c = float(lewis_call_from_cf(cf, float(S), float(K), T, r, q, **quad_kw)[0])
    if _w(cp) > 0:
        return c
    return c - forward_intrinsic(S, K, T, r, q)


def merton_lewis(S, K, T, r, q, sig, lam, muj, dlt, cp=1, **quad_kw) -> float:
    """Merton value by the Lewis single integral with the own Merton CF (put by parity)."""
    return _lewis(merton_cf(T, sig, lam, muj, dlt), S, K, T, r, q, cp, **quad_kw)


def bs_lewis(S, K, T, r, q, sig, cp=1, **quad_kw) -> float:
    """BS value by the Lewis single integral with the lognormal CF (oracle self-test only)."""
    def phi(z: complex) -> complex:
        z = complex(z)
        return cmath.exp(-0.5 * sig * sig * T * (z * z + 1j * z))
    return _lewis(phi, S, K, T, r, q, cp, **quad_kw)


# --------------------------------------------------------------------------------------------- #
# Heston
# --------------------------------------------------------------------------------------------- #
def heston_lewis(S, K, T, r, q, kappa, theta, xi, rho, v0, cp=1) -> float:
    """Heston value by the repo Lewis oracle ``heston_call_lewis`` (put by parity). The golden."""
    c = float(heston_call_lewis(float(S), float(K), T, r, q, kappa, theta, xi, rho, v0)[0])
    if _w(cp) > 0:
        return c
    return c - forward_intrinsic(S, K, T, r, q)


def _heston_phi_x(T, kappa, theta, xi, rho, v0) -> Callable[[complex], complex]:
    """Heston CF of x = ln(S_T/F), little-trap form (Albrecher et al. 2007), own transcription."""
    def phi(u: complex) -> complex:
        u = complex(u)
        beta = kappa - rho * xi * 1j * u
        d = cmath.sqrt(beta * beta + xi * xi * (1j * u + u * u))
        if d.real < 0.0:
            d = -d
        g = (beta - d) / (beta + d)
        e = cmath.exp(-d * T)
        C = kappa * theta / xi ** 2 * ((beta - d) * T - 2.0 * cmath.log((1.0 - g * e) / (1.0 - g)))
        D = (beta - d) / xi ** 2 * (1.0 - e) / (1.0 - g * e)
        return cmath.exp(C + D * v0)
    return phi


def heston_gp(S, K, T, r, q, kappa, theta, xi, rho, v0, cp=1, *, quad: str = "adaptive",
              n_nodes: int = 160, u_max: float = 200.0) -> float:
    """Gil-Pelaez P1/P2 Heston value with the CF of ln S_T. ``quad="adaptive"``: scipy quad on unit
    panels until 10 consecutive panels are below 1e-17 (an independent cross-check of
    ``heston_lewis``). ``quad="gl"``: ``n_nodes`` Gauss-Legendre nodes on (0, u_max], the legacy
    rule that misprices the 1%-strike call (ERRATA DO-01); never a golden for a correct price."""
    S, K = float(S), float(K)
    phx = _heston_phi_x(T, kappa, theta, xi, rho, v0)
    lnF = math.log(S) + (r - q) * T
    lnK = math.log(K)
    phi_mi = S * math.exp((r - q) * T)            # phi(-i) = E[S_T]

    def phi(u: complex) -> complex:
        return cmath.exp(1j * u * lnF) * phx(u)

    def f2(u: float) -> float:
        return (cmath.exp(-1j * u * lnK) * phi(u) / (1j * u)).real

    def f1(u: float) -> float:
        return (cmath.exp(-1j * u * lnK) * phi(complex(u, -1.0)) / (1j * u * phi_mi)).real

    if quad == "gl":
        x, wts = np.polynomial.legendre.leggauss(int(n_nodes))
        uu = 0.5 * u_max * (x + 1.0)
        ww = 0.5 * u_max * wts
        I1 = math.fsum(float(wi) * f1(float(ui)) for ui, wi in zip(uu, ww))
        I2 = math.fsum(float(wi) * f2(float(ui)) for ui, wi in zip(uu, ww))
    elif quad == "adaptive":
        # quad's Gauss-Kronrod nodes are interior, so the removable 1/u point at u = 0 is never
        # evaluated; the first panel must start at 0 exactly (starting at 1e-12 drops
        # 1e-12 (E^S ln S_T - ln K), i.e. 1.1e-9 on the 1%-strike call at S = 745.38).
        I1 = I2 = 0.0
        a = 0.0
        hist: list[float] = []
        with warnings.catch_warnings():
            # quad's roundoff heuristic fires on panels far below the absolute floor
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
            while True:
                b = a + 1.0
                v1, _ = integrate.quad(f1, a, b, epsabs=1e-15, epsrel=1e-13, limit=400)
                v2, _ = integrate.quad(f2, a, b, epsabs=1e-15, epsrel=1e-13, limit=400)
                I1 += v1
                I2 += v2
                hist.append(max(abs(v1), abs(v2)))
                a = b
                if (a > 20.0 and max(hist[-10:]) < 1e-17) or a > 5000.0:
                    break
    else:
        raise ValueError("quad must be 'adaptive' or 'gl'")
    P1 = 0.5 + I1 / math.pi
    P2 = 0.5 + I2 / math.pi
    c = S * math.exp(-q * T) * P1 - K * math.exp(-r * T) * P2
    if _w(cp) > 0:
        return c
    return c - forward_intrinsic(S, K, T, r, q)


def variance_matched_sigma(sigma_atm: float, *, lam: float, mu_j: float, delta: float) -> float:
    """Merton diffusion sigma matching total variance: sqrt(sigma_atm^2 - lam (mu_J^2 + delta^2))
    (ERRATA MC9). Raises instead of flooring when the radicand is not positive."""
    v = sigma_atm * sigma_atm - lam * (mu_j * mu_j + delta * delta)
    if not v > 0.0:
        raise ValueError(f"variance matching fails: sigma_atm^2 - lam (mu_J^2 + delta^2) = {v!r}")
    return math.sqrt(v)


# --------------------------------------------------------------------------------------------- #
# structures
# --------------------------------------------------------------------------------------------- #
def oracle_solve_plug(price_fn: Callable[[float, int], float], ref: float, m: float,
                      ratios: Sequence[float] = (0.01, 1.0, 0.9), level: float | None = None,
                      bracket: Sequence[float] = (1.01, 3.0), xtol: float = 1e-12, *,
                      budget: float | None = None) -> dict[str, float]:
    """Plug solve with brentq (no existence diagnosis, no expansion: pass a wider ``bracket``).

    ``price_fn(K, cp)`` returns the per-share value (cp = +1 call, -1 put). Strikes are
    ``ratios`` x L with L = ``level`` (default ``ref``); the budget is m ref unless ``budget`` (per
    share) overrides it (e.g. the D6 "m L" rows). Raises ValueError when g has no sign change on
    the bracket. Returns plug, cap_vs_level, cap_vs_reference, fixed, c_star, C_d, P_a, P_b,
    C_plug, budget, residual (g at the plug), function_calls, iterations, K_d, K_a, K_b, level,
    reference.
    """
    L = float(ref if level is None else level)
    B = float(m) * float(ref) if budget is None else float(budget)
    Kd, Ka, Kb = (float(x) * L for x in ratios)
    Cd, Pa, Pb = price_fn(Kd, 1), price_fn(Ka, -1), price_fn(Kb, -1)
    fixed = Cd + Pa - Pb
    cstar = fixed - B

    def g(K: float) -> float:
        return fixed - price_fn(K, 1) - B

    lo, hi = float(bracket[0]) * L, float(bracket[1]) * L
    glo, ghi = g(lo), g(hi)
    if not (glo < 0.0 < ghi):
        raise ValueError(f"no root on [{lo!r}, {hi!r}]: g(lo) = {glo!r}, g(hi) = {ghi!r}, "
                         f"c* = {cstar!r}")
    K, res = optimize.brentq(g, lo, hi, xtol=xtol, rtol=4.0 * np.finfo(float).eps, maxiter=500,
                             full_output=True)
    Cc = price_fn(K, 1)
    return {
        "plug": float(K), "cap_vs_level": float(K) / L - 1.0,
        "cap_vs_reference": float(K) / ref - 1.0,
        "fixed": fixed, "c_star": cstar, "C_d": Cd, "P_a": Pa, "P_b": Pb, "C_plug": Cc,
        "budget": B, "residual": fixed - Cc - B, "function_calls": res.function_calls,
        "iterations": res.iterations, "K_d": Kd, "K_a": Ka, "K_b": Kb, "level": L,
        "reference": float(ref),
    }


def sleeve(ref: float, m: float, t, rate: float, expense_rate: float = 0.0):
    """Cash sleeve per reference share (D7): (1 - m) ref e^{(rate - expense_rate) t}."""
    ta = np.asarray(t, dtype=float)
    out = (1.0 - m) * ref * np.exp((rate - expense_rate) * ta)
    return float(out) if ta.ndim == 0 else out


def nav_T(S_T, strikes: Sequence[float], rights: Sequence[Any], sides: Sequence[int],
          sleeve_T: float):
    """Expiry NAV per reference share: sum_i side_i max(w_i (S_T - K_i), 0) + sleeve_T."""
    ST = np.asarray(S_T, dtype=float)
    tot = np.zeros_like(ST)
    for K, cp, side in zip(strikes, rights, sides):
        tot = tot + side * np.maximum(_w(cp) * (ST - K), 0.0)
    out = tot + sleeve_T
    return float(out) if ST.ndim == 0 else out


def plateaus(K_d: float, K_a: float, K_b: float, K_c: float, ref: float,
             sleeve_T: float) -> dict[str, float]:
    """Expiry return plateaus (decimal; ERRATA DO-04 generalized by D7)."""
    return {
        "upside": (K_c - K_d + sleeve_T) / ref - 1.0,
        "buffer": (K_a - K_d + sleeve_T) / ref - 1.0,
        "shift_below_buffer_end": (K_a - K_b - K_d + sleeve_T) / ref,
    }


def package_value(S, strikes, rights, sides, T, r, q, sigmas) -> float:
    """Sum_i side_i BS_i per share (sticky strike: sigma_i fixed per leg), math.fsum."""
    return math.fsum(side * bs(S, K, T, r, q, s, cp)
                     for K, cp, side, s in zip(strikes, rights, sides, sigmas))


def package_greeks(S, strikes, rights, sides, T, r, q, sigmas) -> dict[str, float]:
    """Sum_i side_i (price and raw Greeks of ``bs_greeks``) per share, plus "legs": the per-leg
    dicts (unsigned) in input order."""
    legs = [bs_greeks(S, K, T, r, q, s, cp) for K, cp, s in zip(strikes, rights, sigmas)]
    keys = ("price", "delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b")
    out: dict[str, Any] = {k: math.fsum(side * g[k] for g, side in zip(legs, sides)) for k in keys}
    out["legs"] = legs
    return out


def t3_grid(strikes, rights, sides, *, contracts: float, spot: float, T: float, r: float,
            q: float, sigmas: Sequence[float], spot_shocks: Sequence[float],
            vol_shocks: Sequence[float]) -> dict[str, Any]:
    """Full-revaluation P&L grid in USD (rows: relative spot shocks; columns: absolute vol shocks
    added to every leg's frozen sigma). N_i = side_i contracts M. Returns pnl (n_s, n_v), base_value
    (USD), units (per leg), spot_shocks, vol_shocks."""
    units = [side * float(contracts) * CONTRACT_MULTIPLIER for side in sides]

    def value(S, dv):
        return math.fsum(n * bs(S, K, T, r, q, s + dv, cp)
                         for K, cp, n, s in zip(strikes, rights, units, sigmas))

    base = value(spot, 0.0)
    pnl = np.array([[value(spot * (1.0 + ds), dv) - base for dv in vol_shocks]
                    for ds in spot_shocks], dtype=float)
    return {"pnl": pnl, "base_value": base, "units": units,
            "spot_shocks": np.asarray(spot_shocks, dtype=float),
            "vol_shocks": np.asarray(vol_shocks, dtype=float)}


# --------------------------------------------------------------------------------------------- #
# constants: inputs (tags per contract S13) and goldens (computed once by the functions above)
# --------------------------------------------------------------------------------------------- #
def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(d))

# inputs ------------------------------------------------------------------------------------- #
#: shared mock market and engines (contract §1.4; tag PROPOSED: placeholders, not market data)
MOCK = _ro({
    "tag": "PROPOSED",
    "spot": 745.38, "reference": 745.38, "level": 745.38,
    "r": 0.042, "q": 0.0118, "T": 1.0, "multiplier": 0.9889,
    "ratios": (0.01, 1.0, 0.9),
    "skew": _ro({"atm": 0.16, "slope": 0.55, "floor": 0.09}),
    "flat_sigma": 0.16,
    "lattice_steps": 801,
    "fdm": _ro({"n_space": 301, "n_time": 200, "rannacher_steps": 2}),
    "merton": _ro({"lam": 0.5, "mu_j": -0.08, "delta": 0.15}),
    "heston": _ro({"kappa": 2.0, "theta": 0.0256, "xi": 0.5, "rho": -0.7, "v0": 0.0256}),
})
#: Ticket A (OBSERVED; SPEC §2.1): ratio terms, the cap leg is solved ("PLUG"); T by dates 364/365
TICKET_A = _ro({
    "tag": "OBSERVED", "fund": "XFA", "series": "FJUL",
    "trade_date": "2026-07-17", "expiry": "2027-07-16",
    "reference": 745.38, "multiplier": 0.9889, "contracts": 15997,
    "ratios": _ro({"deep": 0.01, "buffer_start": 1.0, "buffer_end": 0.9}),
    "T_dates": 364 / 365,
})
#: Ticket B (OBSERVED; SPEC §2.1), legs in role order (deep, buffer_start, buffer_end, cap); the
#: strike-setting level L = 739.17 is INFERRED (ERRATA DO-11; owner decision D6); T by dates 367/365
TICKET_B = _ro({
    "tag": "OBSERVED", "fund": "WEX", "series": "FMAY",
    "trade_date": "2026-05-19", "expiry": "2027-05-21",
    "reference": 734.53, "multiplier": 0.9889, "contracts": 206,
    "strikes": (7.39, 739.17, 665.25, 865.49),
    "rights": ("call", "put", "put", "call"),
    "sides": (1, 1, -1, -1),
    "strike_setting_level": 739.17, "strike_setting_level_tag": "INFERRED",
    "T_dates": 367 / 365,
})
#: F5 daily mark (INFERRED r, q, slope, floor and F; it mixes the Ticket-B strikes with the Ticket-A
#: spot and date, SPEC §4 F5 / reader flag); T = 307/365 remaining, t = 60/365 elapsed
F5 = _ro({
    "tag": "INFERRED", "valuation": "2026-07-18", "spot": 745.38, "r": 0.042, "q": 0.0118,
    "skew": _ro({"atm": 0.155, "slope": 0.55, "floor": 0.09}),
    "T": 307 / 365, "t_elapsed": 60 / 365, "forward": "frozen at spot exp((r - q) T)",
})
#: F1 synthetic example (SPEC §4 F1)
F1 = _ro({"tag": "SPEC", "S": 100.0, "K": 105.0, "T": 0.5, "r": 0.05, "q": 0.01, "sigma": 0.22})
#: F2 three dynamics: S, K, T, r, q INFERRED (ERRATA DO-09: F2 does not state them); the three model
#: parameter sets are SPEC
F2 = _ro({
    "tag": "INFERRED market (DO-09); SPEC model parameters",
    "S": 100.0, "K": 100.0, "T": 0.5, "r": 0.05, "q": 0.01,
    "bs": _ro({"sigma": 0.22}),
    "merton": _ro({"sigma": 0.22, "lam": 0.75, "mu_j": -0.10, "delta": 0.25}),
    "heston": _ro({"kappa": 2.0, "theta": 0.05, "xi": 0.6, "rho": -0.7, "v0": 0.0484}),
})

# goldens (computed once with this module's functions; recomputed by tests/infra/test_p4_oracle.py)
#: S0 e^{(r - q) T} at the mock: the frozen skew forward (ERRATA DO-17; contract §1.4)
MOCK_F0 = 768.2338319210043
#: forward intrinsic S0 e^{-qT} - K_d e^{-rT}, K_d = 0.01 S0 ("Q-model-free"; DO-14, DO-26)
MOCK_FORWARD_INTRINSIC = 729.4889822720211
#: budget m S0 (contract S1) and the cash sleeve (1 - m) S0 e^{r_s T}: static r_s = 0 (DO-04)
#: and D7 r_s = r = 0.042 (S2)
MOCK_BUDGET = 737.106282
MOCK_SLEEVE_STATIC = 8.273717999999999
MOCK_SLEEVE_D7 = 8.628614820940806
#: Merton diffusion sigma from variance_matched_sigma(0.16, lam .5, mu_J -.08, delta .15) (MC9)
MERTON_SIGMA_DIFF = 0.10559356040971439
#: mock skew marks sigma(x S0) at x = 0.9, 1.0, 1.1568, 0.01 (MC8: 17.2 / 16.3 / 15.0%)
MOCK_MARKS = _ro({
    0.9: 0.17192932537788874,
    1.0: 0.1626576,
    1.1568: 0.14983973362683206,
    0.01: 0.567912576366952,
})
#: T1 anchors on the mock (oracle_solve_plug, xtol 1e-12; cap = plug/S0 - 1, L = ref = S0):
#: BS flat 16% and skew (R-exact), CRR-801 / LR-801 (DO-02), FDM 301x200 one strike per call
#: (approximate), Merton series at MERTON_SIGMA_DIFF and at the plan's 0.1055936 (DO-02),
#: Heston by the Lewis oracle (corrected, DO-01). Keys: plug, cap, c_star, fixed, C_d, P_a, P_b.
T1 = _ro({
    'bs_flat': _ro({
        'plug': 866.2671178302257,
        'cap': 0.1621818640562207,
        'c_star': 16.368483296353702,
        'fixed': 753.4747652963537,
        'C_d': 729.4889822720211,
        'P_a': 36.134353637384606,
        'P_b': 12.148570613052044,
    }),
    'crr801': _ro({
        'plug': 866.1969107248641,
        'cap': 0.16208767437396232,
        'c_star': 16.38110872607615,
        'fixed': 753.4873907260761,
        'C_d': 729.4889822720617,
        'P_a': 36.14797599387215,
        'P_b': 12.149567539857637,
    }),
    'lr801': _ro({
        'plug': 866.2671292328021,
        'cap': 0.1621818793538894,
        'c_star': 16.368480140230076,
        'fixed': 753.47476214023,
        'C_d': 729.4889822720728,
        'P_a': 36.13435017858336,
        'P_b': 12.148570310426107,
    }),
    'fdm301': _ro({
        'plug': 866.2791842373726,
        'cap': 0.16219805231878048,
        'c_star': 16.366283126177905,
        'fixed': 753.4725651261779,
        'C_d': 729.4923429061895,
        'P_a': 36.127855699879206,
        'P_b': 12.147633479890795,
    }),
    'bs_skew': _ro({
        'plug': 862.2231188134665,
        'cap': 0.15675644478449446,
        'c_star': 14.784061764229364,
        'fixed': 751.8903437642293,
        'C_d': 729.4889822720211,
        'P_a': 36.887834340563415,
        'P_b': 14.486472848355106,
    }),
    'merton': _ro({
        'plug': 862.8258722486398,
        'cap': 0.15756509733107915,
        'c_star': 12.629453104791537,
        'fixed': 749.7357351047915,
        'C_d': 729.4889822720211,
        'P_a': 33.395248128636105,
        'P_b': 13.148495295865736,
    }),
    'merton_sigma_0_1055936': _ro({
        'plug': 862.8258886887128,
        'cap': 0.15756511938704132,
        'c_star': 12.629457488102275,
        'fixed': 749.7357394881022,
        'C_d': 729.4889822720211,
        'P_a': 33.395256373381564,
        'P_b': 13.14849915730038,
    }),
    'heston': _ro({
        'plug': 848.3066064306283,
        'cap': 0.13808608552768842,
        'c_star': 9.719668420990388,
        'fixed': 746.8259504209904,
        'C_d': 729.4889822720252,
        'P_a': 32.66415150835921,
        'P_b': 15.327183359393956,
    }),
})
#: informational T1 rows, NEVER pinned as goldens for a correct engine: FDM 401x200, FDM with the
#: deep leg replaced by forward intrinsic (DO-26), and the legacy Heston GL-160 artifact (DO-01)
T1_INFORMATIONAL = _ro({
    'fdm401': _ro({'plug': 866.2817251486504, 'cap': 0.16220146119918755}),
    'fdm301_deep_forward_intrinsic': _ro({'plug': 866.2967026475651, 'cap': 0.16222155497540203}),
    'heston_legacy_gl160': _ro({'plug': 921.4071376417664, 'cap': 0.23615758088728755}),
})
#: T2 leg-bump caps on the mock skew (+0.01 absolute vol; DO-03 semantics: a fixed leg at its own
#: strike only, "cap" for every trial K; "parallel" bumps all four roles). Base 15.675644%.
T2 = _ro({
    'base': 0.15675644478449446,
    'deep': 0.15675644478449446,
    'buffer_start': 0.14015418272978963,
    'buffer_end': 0.17025119370852781,
    'cap': 0.17143854241206413,
    'parallel': 0.16626082492680383,
})
#: Ticket-B terms under D6 (contract §0.4): T 367/365, strikes 0.01 / 1.00 / 0.90 x L (L 739.17),
#: mock skew with F = spot e^{(r - q)T}; keys (pricing spot, budget basis "m*ref" | "m*L")
D6 = _ro({
    (734.53, 'm*ref'): _ro({
        'plug': 845.8980311253894,
        'cap_vs_level': 0.1443890189339252,
        'cap_vs_reference': 0.15161808384325948,
    }),
    (734.53, 'm*L'): _ro({
        'plug': 869.1608122769002,
        'cap_vs_level': 0.175860508782689,
        'cap_vs_reference': 0.18328837797898,
    }),
    (739.17, 'm*ref'): _ro({
        'plug': 836.4706928035597,
        'cap_vs_level': 0.1316350674453235,
        'cap_vs_reference': 0.13878356609472697,
    }),
    (739.17, 'm*L'): _ro({
        'plug': 855.8137457643568,
        'cap_vs_level': 0.15780367948422813,
        'cap_vs_reference': 0.16511748432924023,
    }),
})
#: observed Ticket-B cap 865.49 vs the reference 734.53 and vs L 739.17 (DO-11, D6)
TICKET_B_CAP_VS_REFERENCE = 0.1782908798823739
TICKET_B_CAP_VS_LEVEL = 0.1708943815360473
#: Ticket-B observed-strike terms (K 7.39 / 739.17 / 665.25 = ratio x L to 1e-12; contract §11, G34)
#: vs the spec-ratio terms (7.3917 / 739.17 / 665.253): plugs at pricing spot 734.53 and 739.17
TICKET_B_OBSERVED_STRIKE_PLUGS = _ro({
    734.53: _ro({'observed': 845.8878969283134, 'spec_ratio': 845.8980311253894}),
    739.17: _ro({'observed': 836.4621178907323, 'spec_ratio': 836.4706928035597}),
})
#: expiry plateaus (decimal) and sleeve_T: mock skew plug, Ticket B actual strikes (DO-04, D7)
PLATEAUS = _ro({
    ('mock', 0.0): _ro({
        'sleeve_T': 8.273717999999999,
        'upside': 0.15785644478449457,
        'buffer': 0.001100000000000101,
        'shift_below_buffer_end': 0.10110000000000002,
    }),
    ('mock', 0.042): _ro({
        'sleeve_T': 8.628614820940806,
        'upside': 0.15833257349862806,
        'buffer': 0.0015761287141333735,
        'shift_below_buffer_end': 0.10157612871413349,
    }),
    ('ticket_b', 0.0): _ro({
        'sleeve_T': 8.153282999999998,
        'upside': 0.17933002464160763,
        'buffer': 0.007356109348835238,
        'shift_below_buffer_end': 0.10167492546254062,
    }),
    ('ticket_b', 0.042): _ro({
        'sleeve_T': 8.504970907558453,
        'upside': 0.1798088177576933,
        'buffer': 0.007834902464921134,
        'shift_below_buffer_end': 0.10215371857862636,
    }),
})
#: Ticket-B sleeve at t = 60/365 (F5 mark): r_s = 0.042 ("pricing_rate") and r_s = 0 (static)
TICKET_B_SLEEVE_60D = 8.209768927484488
TICKET_B_SLEEVE_STATIC = 8.153282999999998
#: inception package Greeks per share (raw; vega per 1.00 sigma, theta dV/dt per year), mock
#: skew at the skew plug and flat 16% at the flat plug; "leg_deltas" are side x delta in role
#: order (deep, buffer_start, buffer_end, cap) (DO-05; contract §6, §7 item 9)
INCEPTION_GREEKS = _ro({
    'bs_skew': _ro({
        'price': 737.106282,
        'delta': 0.5463028275043432,
        'gamma': -0.0017329339623617568,
        'vega': -147.68502464915588,
        'theta': 30.122913572395824,
        'rho': -329.9030804348127,
        'epsilon': -407.2032015651873,
        'rho_b': -737.106282,
        'leg_deltas': (
            0.9882693469672547,
            -0.39010603168082425,
            0.18870187153250573,
            -0.2405623593145929,
        ),
        'deep_vega': 9.499609723484301e-14,
    }),
    'bs_flat': _ro({
        'price': 737.1062819999999,
        'delta': 0.5253690191281015,
        'gamma': -0.0016022541051306772,
        'vega': -142.4317619743955,
        'theta': 30.526698105724968,
        'rho': -345.5067225222956,
        'epsilon': -391.59955947770425,
        'rho_b': -737.1062819999999,
        'leg_deltas': (
            0.9882693469672547,
            -0.3894384428634195,
            0.174822413892596,
            -0.2482842988683297,
        ),
        'deep_vega': 1.598247146095011e-181,
    }),
})
#: existence regimes on the mock skew (DO-06 clarification; contract §6, G15): S e^{-qT},
#: C(1.01 S0), C(3 S0) and the m thresholds (c* <= 0 iff m >= m_no_short_call; unattainable iff
#: m <= m_unattainable; plug below 1.01 S0 iff m <= m_plug_below_lower_bracket), plus the
#: worked examples of contract §6 "Existence"
EXISTENCE = _ro({
    'fixed': 751.8903437642293,
    'S_exp_minus_qT': 736.6362058424522,
    'C_lower_bracket': 54.766225078757145,
    'C_3S0': 7.837023749581496e-32,
    'm_no_short_call': 1.0087342614025454,
    'm_unattainable': 0.02046491443529086,
    'm_plug_below_lower_bracket': 0.9352600266783013,
    'atm_0.05_floor_0.05_c_star': -1.4067215069366057,
    'atm_0.05_floor_0.09_c_star': 7.135328054710953,
    'atm_0.05_floor_0.09_cap': 0.1159651158567585,
    'm_0.93_c_star': 58.68694376422934,
    'm_0.93_plug_bracket_1.0001': 745.587695626645,
    'm_0.94_cap': 0.01912347893965638,
    'm_0.01_c_star': 744.4365437642293,
})
#: item 2 (G14): g(1.05 S0), g(1.5 S0) and dC/dK at the skew plug = -e^{-rT} N(d2) + vega sigma'(K)
ITEM2 = _ro({
    'g_1.05': -25.553958158242608,
    'g_1.5': 14.733710690436283,
    'dCdK': -0.21436866624110662,
    'dCdK_carry': -0.19081639778818726,
    'dCdK_smile': -0.02355226845291936,
})
#: item 10 (S6): (max increase, K) of C(K, sigma(K)) between neighbours of the 400-point
#: linspace over [1.01, 3] x S0, by skew slope; K is the right-hand strike of the pair. S6
#: refuses an increase > 1e-12 L: slopes 0 / .55 / 1 / -1 / -2.5 pass, -2.75 and -3 fail
MONOTONICITY = _ro({
    0.0: (-2.592773759865911e-11, 2236.14),
    0.55: (-1.9433676755771278e-32, 2236.14),
    1.0: (-1.9433676755771278e-32, 2236.14),
    -1.0: (-0.0005133822745809757, 2236.14),
    -3.0: (0.010355113173801556, 2236.14),
    -2.75: (0.003813443032790076, 2236.14),
    -2.5: (-0.0006702379087215604, 2236.14),
})
#: F3 cost curve Pi(K) = fixed - C(K) on the mock skew at K = 1.02, 1.1568, 1.5 x S0 (G18)
F3_POINTS = _ro({1.02: 700.9891252950911, 1.1568: 737.1132402741605, 1.5: 751.8399926904362})
#: item 3 cap grids on the mock (DO-13, DO-16): atm (slope .55, floor .09, F frozen), rate with the
#: forward re-anchored (F = S0 e^{(x - q)T}) or frozen (F0), multiplier; floor counter-example
#: (non-monotone) and the constant cap for atm <= floor; slope regression; F7 endpoints
CAP_GRIDS = _ro({
    'atm': _ro({0.12: 0.12552948212392367, 0.16: 0.15675644478449446, 0.2: 0.19587740502352569}),
    'rate_reanchored': _ro({
        0.02: 0.11091271417887971,
        0.042: 0.15675644478449446,
        0.06: 0.19639586410204002,
    }),
    'rate_frozen': _ro({
        0.02: 0.11273248586468076,
        0.042: 0.15675644478449446,
        0.06: 0.19497382353562553,
    }),
    'multiplier': _ro({
        0.98: 0.12081775149413931,
        0.9889: 0.15675644478449446,
        0.995: 0.18935577639138557,
    }),
    'floor_counter_example': _ro({
        0.085: 0.11692264988404388,
        0.09: 0.11782986103744353,
        0.095: 0.11306437020179727,
        0.1: 0.11489760898725909,
    }),
    'atm_below_floor': _ro({
        0.05: 0.1159651158567585,
        0.07: 0.1159651158567585,
        0.08: 0.1159651158567585,
    }),
    'slope': _ro({
        0.0: 0.1621818640562207,
        0.25: 0.1594490057723057,
        0.55: 0.15675644478449446,
        1.0: 0.15369529964719253,
    }),
    'f7_atm_endpoints': _ro({0.1: 0.11489760898725909, 0.25: 0.25150919753754475}),
})
#: genuine deep-put values C(K_d) - forward intrinsic at K_d = 0.01 S0 (DO-26; G30). BS at T 1 by
#: sigma; mock skew with slope 1 and with atm .25 (sigma(K_d) and the value); Heston (Lewis):
#: kappa 1, theta .04, xi 1, rho -.9, v0 .04 at T 1 and T 2, and the mock parameters at T 5
DEEP_PUT = _ro({
    'bs_sigma_0.16': 0.0,
    'bs_sigma_0.5': 0.0,
    'bs_sigma_0.8': 3.02025000564754e-08,
    'bs_sigma_0.9': 1.402200041411561e-06,
    'bs_sigma_1.0': 2.2928292992219212e-05,
    'skew_slope_1_sigma': 0.9016592297580946,
    'skew_slope_1': 1.4794491107750218e-06,
    'skew_atm_0.25_sigma': 0.8873634005733626,
    'skew_atm_0.25': 9.233308446709998e-07,
    'heston_alt_T1': 1.4711808262291015e-05,
    'heston_alt_T2': 0.000888062690478364,
    'heston_mock_T5': 1.800655354600167e-06,
    'fdm301_sigma_0.16': 0.0033606341684162544,
    'fdm301_sigma_0.6': -0.013386411355440941,
})
#: (the two fdm301 keys are PDE-minus-BS residuals at K_d, sigma .16 and .6, not deep puts; DO-26)
#: implied smiles on the mock at K/S0 = 0.70, 1.00, 1.30 (calls inverted with bs_iv; F6, §5.2)
SMILES = _ro({
    'flat': _ro({0.7: 0.16000000000000159, 1.0: 0.16000000000000023, 1.3: 0.16000000000000061}),
    'skew': _ro({0.7: 0.1940449950666083, 1.0: 0.1626575999999996, 1.3: 0.1395695447268605}),
    'merton': _ro({0.7: 0.20092539893214684, 1.0: 0.15032736462429125, 1.3: 0.14374480062718867}),
    'heston': _ro({0.7: 0.23314619176819024, 1.0: 0.1477421747540703, 1.3: 0.10908273371737909}),
})
#: skew ATM put IV (round trip of sigma(S0); contract §5)
SKEW_ATM_PUT_IV = 0.16265759999999985
#: F5 mark (approximate replication, inferred r, q, slope, floor, F): Ticket-B legs at spot 745.38,
#: T 307/365, skew (.155, .55, .09) with F frozen at 745.38 e^{(r - q)T}; per-share leg values and
#: sigmas in role order; package price and raw Greeks per share (DO.C09; contract §3, §7)
F5_FORWARD = 764.5559833075285
F5_SIGMAS = (0.5504890307717311, 0.1578786637108011, 0.16686103211170306, 0.14442895147651463)
F5_LEG_VALUES = (730.8852470244221, 30.765856658994267, 10.384813829375773, 9.758225160546175)
F5_PACKAGE = _ro({
    'price': 741.5080646934945,
    'delta': 0.5841915559412961,
    'gamma': -0.001377852164864754,
    'vega': -93.37325158076337,
    'theta': 26.16449488305134,
    'rho': -257.428636594173,
    'epsilon': -366.2507493261086,
    'rho_b': -623.6793859202816,
})
#: F5 spot asymptotes (model-free closed forms; contract §7 edge cases): S = 3 K_c gives
#: (K_c - K_d) e^{-r tau}; S = 0.3 K_b gives S e^{-q tau} + (K_a - K_b - K_d) e^{-r tau}
F5_ASYMPTOTES = _ro({
    'up': 828.3159099831429,
    'down': 261.82481604442177,
    'package_at_3Kc': 828.3159099831432,
    'package_at_0.3Kb': 261.82481604448515,
})
#: T3 (DERIVED; DO-25): P&L in USD; rows ds = -10/-5/-2/0/+2/+5/+10%, columns dv = -3/0/+3 vol
#: points; Ticket B at F5, 206 contracts. T3_BASE_VALUE_USD is the base options value in USD
#: (= the F5 options NAV)
T3_PNL = (
    (-926618.3847795371, -962191.9354721084, -1015302.6414100043),
    (-442556.4680277165, -466080.35798460245, -522975.4807738345),
    (-153683.70560325496, -182407.22505774722, -247464.9792608209),
    (37869.26851152629, 0.0, -72751.21782465465),
    (226897.6704079155, 176087.3928383626, 94305.27442245744),
    (500925.4516874887, 426194.6791505981, 329580.2222179957),
    (911988.4410838634, 797387.1960285194, 677722.4303390663),
)
T3_BASE_VALUE_USD = 15275066.132685985
#: the same base priced at tau = 367/365 (a book stamped at the trade instant; never a golden)
T3_BASE_VALUE_USD_STAMPED_AT_TRADE = 15183278.866245823
#: solve edge cases (G31): mock terms, marks re-anchored at (r, q, T) (F = S0 e^{(r - q)T}); for
#: T = 7/365 the plug lies below 1.01 S0 (case c: c* > C(1.01 S0))
EDGE_CASES = _ro({
    'r0_q0_T1': _ro({'plug': 788.4641594225742, 'cap': 0.057801603776025834}),
    'r0_q0118_T1': _ro({'plug': 798.615945183498, 'cap': 0.07142121492862419}),
    'r03_q03_T1': _ro({'plug': 887.7325888480855, 'cap': 0.1909798879069542}),
    'T91d': _ro({'plug': 765.5096299335634, 'cap': 0.0270058626922689}),
    'T7d': _ro({'c_star': 7.031180082005108, 'C_lower_bracket': 3.6621227895307698}),
})
#: T4 known-plug recovery inputs (G32): m* = (fixed - C(1.15 L))/ref for the mock skew and for the
#: Ticket-B D6 pricer at spot 739.17; the planted plug 1.15 L is the golden
T4_M_STAR = _ro({'bs_skew': 0.98741104237613, 'ticket_b_d6_739.17': 0.9934165221281676})
#: Ticket A by dates (T 364/365; S3, informational): skew re-anchored at T (pinned) and F frozen at
#: the T = 1 forward (documented only)
TICKET_A_DATES_CAP = _ro({
    'reanchored': 0.1562334178084872,
    'frozen_T1_forward': 0.15624012941436494,
})
#: F1 (SPEC: S 100, K 105, T .5, r .05, q .01, sigma .22): BS and signed lattice errors at n = 201
#: (DO-08); F2 ATM values (S = K = 100, T .5, r .05, q .01 INFERRED per DO-09): BS 22%, Merton
#: (lam .75, mu_J -.10, delta .25, sigma .22), Heston (kappa 2, theta .05, xi .6, rho -.7, v0 .0484)
F1_VALUES = _ro({
    'bs': 4.9125167407093215,
    'lr201_minus_bs': -7.406702328793813e-06,
    'crr201_minus_bs': 0.004043070087037748,
})
F2_VALUES = _ro({'bs': 7.143268427414206, 'merton': 9.15565679533775, 'heston': 6.799271139612413})
