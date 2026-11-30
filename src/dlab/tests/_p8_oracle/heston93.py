"""Heston (1993) replication references for the Phase 8 tests (sub-gate G0-heston93; contract §1.4).

Purpose
    The independent golden source for B4 (``dlab.models.heston`` appends: ``HESTON93_TABLE1``,
    ``log_return_cumulants``, ``log_return_density``; ``viz.heston93`` plot data; the ``heston1993`` notebook).
    Ported from the contract reader scripts ``heston93_var/h93_goldens.py`` and ``h93_mass.py`` (contract
    Appendix B). numpy, scipy and the standard library only; nothing here imports ``dlab``. Contents:

    * the characteristic function of x = ln(S_T/F) in the paper's Eq. 17 form with d → −d (the Albrecher et al.
      2007 "little trap" form), written here from the paper (never the library's ``_log_cf_x``), with the
      ξ = 0 Gaussian branch (HP-24), and the CF of the log spot return x = ln(S_T/S_0);
    * the cumulants κ1 … κn of x by a Cauchy contour integral of K(s) = ln M(s) = ln φ(−is) on |s| = radius
      (an FFT of ``n_fft`` points), the integrated-variance closed forms E∫v, Var∫v, Cov(∫v, ∫√v dW_v) and the
      κ2 closed form κ2 = E∫v + Var∫v/4 − ρ Cov(∫v, ∫√v dW_v) (HP-05), the leading-order excess kurtosis
      3 Var∫v/(E∫v)² (HP-12);
    * Lewis (2001) α = ½ call prices: scalar adaptive ``quad`` (the reader form) and a composite Gauss-Legendre
      form broadcast over (S, K) for the Fig 2 / Fig 4 curves;
    * Black-Scholes call and a ``brentq`` implied vol; the matched-BS anchors (HP-05, HP-06);
    * the density p(x) of x by Fourier inversion, (1/π)∫_0^U Re[e^{−iux} φ(u)] du, on composite 32-point
      Gauss-Legendre panels (vectorized) and by scalar ``quad`` (the check); the CDF by Gil-Pelaez on the same
      nodes; standardized density sd·p(κ1 + sd·z); wide-grid trapezoid mass / mean / variance (HP-34);
      the payoff integral of the density (kink-aligned Gauss-Legendre) that must reproduce the Lewis price;
    * the Fig 1 tail masses, the Fig 2 / Fig 4 Heston − matched-BS difference curves and their features, the
      Fig 3 standardized peaks, the ρ = 0 IV symmetry in k (HP-03, HP-25).

Conventions
    T in years; r, q continuous per year; prices per unit of underlying. Heston parameters κ, θ, ξ (vol of
    variance, never ``sigma``), ρ, v0, all under Q. x = ln(S_T/S_0) (the library's ``centered_on =
    "log_spot_return"``); with F = S_0 e^{(r−q)T}, x = (r − q)T + ln(S_T/F). Table 1 (HP-03 setup): κ 2, θ 0.01,
    v0 0.01, ρ 0, ξ 0.1, T 0.5, r = q = 0, K 100 and S 100 (assumed, contract H93-2).

Equations
    β = κ − iρξu, d = √(β² + ξ²(u² + iu)), g = (β − d)/(β + d), e = e^{−dT}
    D = (β − d)/ξ² · (1 − e)/(1 − g e),  C = κθ/ξ² [(β − d)T − 2 ln((1 − g e)/(1 − g))],  φ_F(u) = exp(C + D v0)
    ξ = 0: φ_F(u) = exp(−v̄T(u² + iu)/2), v̄T = E∫v = θT + (v0 − θ)(1 − e^{−κT})/κ
    φ_x(u) = e^{iu(r−q)T} φ_F(u);  K(s) = ln φ_x(−is) = Σ κ_n s^n/n!,
    κ_n = n!/(2π i) ∮ K(s)/s^{n+1} ds ≈ n! · FFT_M[K(r e^{2πij/M})]_n / r^n
    Var∫v = (2/κ){c0[T − (1 − e)/κ] + c1[(1 − e)/κ − T e] + c2(1 − e)²/(2κ)}, e = e^{−κT},
            c0 = θξ²/(2κ), c1 = ξ²(v0 − θ)/κ, c2 = ξ²(θ/2 − v0)/κ
    Cov(∫v, v_T) = ∫_0^T e^{−κ(T−s)} Var(v_s) ds,  ∫√v dW_v = (v_T − v0 − κθT + κ∫v)/ξ
    Cov(∫v, ∫√v dW_v) = (Cov(∫v, v_T) + κ Var∫v)/ξ  (= ξθ/κ [T − (1 − e^{−κT})/κ] at v0 = θ)
    κ2 = E∫v + Var∫v/4 − ρ Cov(∫v, ∫√v dW_v)
    Lewis: C = S e^{−qT} − √(SK) e^{−(r+q)T/2}/π ∫_0^∞ Re[e^{iuk} φ_F(u − i/2)]/(u² + ¼) du, k = ln(F/K)
    p(x) = (1/π)∫_0^∞ Re[e^{−iux} φ_x(u)] du;  F(x) = ½ − (1/π)∫_0^∞ Im[e^{−iux} φ_x(u)]/u du (Gil-Pelaez)
    C = e^{−rT} ∫_{ln(K/S)}^∞ (S e^x − K) p(x) dx

Units
    Prices per unit of underlying; cumulants of the dimensionless log return; sd(x) is the sd over the life
    (not annualized: the matched BS vol is sd/√T, HP-05); densities per unit of x.

Constants
    ``GOLDENS`` maps each Appendix A id of this domain (H93-G1 … H93-G11) to its setup, its values (computed once
    with this module at full precision on numpy 2.5.5 / scipy 1.18.1; the contract's printed digits are kept
    under "documentation"), provenance label, ERRATA ids and contract section. ``recompute_golden(gid)``
    regenerates every stored value; ``tests/infra/test_p8_oracle_heston93.py`` compares the two on both venvs.

Limitations
    The CF needs ξ > 0 or ξ = 0 exactly (the ξ → 0 form cancels below about 1e-3, HP-24). The Lewis pricers need
    κ − ρξ/2 > 0 (α = ½ strip; true for every Table 1 case). Cumulants assume M(s) analytic and zero-free on
    |s| ≤ radius (true for Table 1 at radius ≤ 1). The Gauss-Legendre density uses panels of width ≤ 0.5 and
    U from the CF decay (|φ(U)| ≤ 1e-17); |x| above about 3 needs narrower panels. Scalar ``quad`` routines are
    slow (tens of ms per call); fine for an oracle.

Sources: Phase 8 interface contract §0.3 H93-1 … H93-5, §1.4, §5.2, Appendix A, Appendix B; Heston (1993) Eq. 17,
Table 1, Figs 1–4; Albrecher, Mayer, Schoutens, Tistaert (2007); Lewis (2001); SPEC_heston_pq_box_rates §4.0–§4.4,
§9 Group 3; ERRATA HP-03, HP-05, HP-06, HP-07, HP-08, HP-11, HP-12, HP-17, HP-24, HP-25, HP-34.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.integrate import IntegrationWarning, quad
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr

__all__ = [
    "PARAM_NAMES", "TABLE1", "MARKET", "CASES", "STRIKES", "FIG_S_GRID", "DENSITY_X", "FIG1_CASES",
    "FIG3_CASES", "FIG4_CASES", "ANCHOR_CASES", "NEGATIVE_CONTROL_VOL", "IV_SYMMETRY_K",
    "case_params", "cf_forward", "cf_log_return", "cumulants", "cumulants_exact_xi0", "cumulant_stats",
    "int_var_mean", "int_var_var", "var_v", "cov_int_var_vT", "cov_int_var_vT_by_integral",
    "cov_int_var_martingale",
    "cov_int_var_martingale_v0_eq_theta", "kappa2_closed_form", "leading_excess_kurtosis",
    "auto_upper_limit", "gl_nodes", "lewis_call_quad", "lewis_call_gl", "bs_call", "bs_implied_vol",
    "density_gl", "density_quad", "density_xi0", "cdf_gl", "standardized_density", "trapezoid_moments",
    "call_from_density", "tail_masses", "standardized_peak", "matched_vol", "anchors", "negative_control",
    "caption_strings", "diff_curve", "curve_features", "iv_symmetry",
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
]

PARAM_NAMES = ("kappa", "theta", "xi", "rho", "v0")
#: Heston (1993) Table 1 (Q-labelled in the library; H93-2)
TABLE1: Mapping[str, float] = MappingProxyType({"kappa": 2.0, "theta": 0.01, "xi": 0.1, "rho": 0.0, "v0": 0.01})
#: Table 1 market; S = 100 assumed (not printed; contract H93-2)
MARKET: Mapping[str, float] = MappingProxyType({"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.0, "q": 0.0})
#: named overrides of Table 1 used by the figures
CASES: Mapping[str, Mapping[str, float]] = MappingProxyType({
    "rho-0.5": MappingProxyType({"rho": -0.5}),
    "rho0": MappingProxyType({}),
    "rho+0.5": MappingProxyType({"rho": 0.5}),
    "xi0.2": MappingProxyType({"xi": 0.2}),
    "xi0.4": MappingProxyType({"xi": 0.4}),
    "xi0": MappingProxyType({"xi": 0.0}),
})
STRIKES = (90.0, 100.0, 110.0)
#: Fig 2 / Fig 4 spot axis: S in [70, 140], step 0.5 (141 points)
FIG_S_GRID = tuple(70.0 + 0.5 * i for i in range(141))
DENSITY_X = (-0.2, -0.1, 0.0, 0.1, 0.2)
FIG1_CASES = ("rho-0.5", "rho0", "rho+0.5")
FIG3_CASES = ("xi0", "xi0.2", "xi0.4")
FIG4_CASES = ("rho0", "xi0.2")
#: matched-BS anchors in the order of the contract's G-H93-ANCH list
ANCHOR_CASES = ("rho-0.5", "rho+0.5", "rho0", "xi0.2", "xi0.4")
#: the Fig 2 caption sd "7.10%" fed to BS as an annual vol (HP-05 negative control)
NEGATIVE_CONTROL_VOL = 0.0710
IV_SYMMETRY_K = (0.05, 0.1, 0.2)


def case_params(case: str = "rho0") -> dict[str, float]:
    """Table 1 with the named case's overrides (``CASES``)."""
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}; expected one of {tuple(CASES)}")
    return {**TABLE1, **CASES[case]}


def _p(params: Mapping[str, float]) -> tuple[float, float, float, float, float]:
    out = []
    for name in PARAM_NAMES:
        val = params[name]
        if isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite number, got {val!r}")
        out.append(float(val))
    kappa, theta, xi, rho, v0 = out
    if not (kappa > 0 and theta > 0 and v0 > 0 and xi >= 0 and -1 < rho < 1):
        raise ValueError("oracle needs kappa, theta, v0 > 0, xi >= 0 and -1 < rho < 1")
    return kappa, theta, xi, rho, v0


# --------------------------------------------------------------------------------------------- #
# characteristic function (paper Eq. 17 with d -> -d)
# --------------------------------------------------------------------------------------------- #
def int_var_mean(kappa, theta, v0, T) -> float:
    """E[∫_0^T v dt] (independent of ξ and ρ)."""
    return theta * T + (v0 - theta) * (-math.expm1(-kappa * T)) / kappa


def cf_forward(u, T, params: Mapping[str, float]):
    """E[exp(i u ln(S_T/F))] at complex u (array OK); ξ = 0 is the exact Gaussian branch (HP-24)."""
    kappa, theta, xi, rho, v0 = _p(params)
    u = np.asarray(u, dtype=complex)
    if xi == 0.0:
        return np.exp(-0.5 * int_var_mean(kappa, theta, v0, T) * (u * u + 1j * u))
    beta = kappa - 1j * rho * xi * u
    d = np.sqrt(beta * beta + xi * xi * (u * u + 1j * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    D = (beta - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e)
    C = kappa * theta / (xi * xi) * ((beta - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    return np.exp(C + D * v0)


def cf_log_return(u, T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0):
    """E[exp(i u x)], x = ln(S_T/S_0) = (r − q)T + ln(S_T/F)."""
    u = np.asarray(u, dtype=complex)
    return np.exp(1j * u * (r - q) * T) * cf_forward(u, T, params)


# --------------------------------------------------------------------------------------------- #
# cumulants
# --------------------------------------------------------------------------------------------- #
def _n_factorial(n: int) -> float:
    return float(math.prod(range(1, n + 1)))


def cumulants_exact_xi0(T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0, n: int = 4) -> np.ndarray:
    """ξ = 0: x ~ N((r − q)T − v̄T/2, v̄T) exactly; κ3 … κn = 0."""
    kappa, theta, _, _, v0 = _p(params)
    w = int_var_mean(kappa, theta, v0, T)
    out = np.zeros(n)
    out[0] = (r - q) * T - 0.5 * w
    if n > 1:
        out[1] = w
    return out


def cumulants(T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0, n: int = 4,
              radius: float = 0.5, n_fft: int = 256) -> np.ndarray:
    """κ1 … κn of x = ln(S_T/S_0) by the Cauchy-FFT contour integral of K(s) = ln φ_x(−is) on |s| = radius.

    ξ = 0 returns the exact Gaussian cumulants."""
    if n < 1 or n >= n_fft // 2:
        raise ValueError("need 1 <= n < n_fft/2")
    if float(params["xi"]) == 0.0:
        return cumulants_exact_xi0(T, params, r, q, n)
    th = 2.0 * np.pi * np.arange(n_fft) / n_fft
    s = radius * np.exp(1j * th)
    K = np.log(cf_log_return(-1j * s, T, params, r, q))
    c = np.fft.fft(K) / n_fft                               # c_k = a_k radius^k
    return np.array([(c[k] / radius**k).real * _n_factorial(k) for k in range(1, n + 1)])


def cumulant_stats(kap) -> dict[str, float]:
    """mean, variance, sd, skewness, excess kurtosis from κ1 … κ4."""
    kap = np.asarray(kap, dtype=float)
    k2 = float(kap[1])
    return {"mean": float(kap[0]), "variance": k2, "sd": math.sqrt(k2),
            "skewness": float(kap[2]) / k2**1.5, "excess_kurtosis": float(kap[3]) / k2**2}


def int_var_var(kappa, theta, xi, v0, T) -> float:
    """Var(∫_0^T v dt), any v0 (ERRATA HP-03's form at v0 = θ)."""
    e = math.exp(-kappa * T)
    om = -math.expm1(-kappa * T)
    c0 = theta * xi * xi / (2 * kappa)
    c1 = xi * xi * (v0 - theta) / kappa
    c2 = xi * xi * (theta / 2 - v0) / kappa
    return 2.0 / kappa * (c0 * (T - om / kappa) + c1 * (om / kappa - T * e) + c2 * om * om / (2 * kappa))


def var_v(s, kappa, theta, xi, v0) -> float:
    """Var(v_s) of the CIR variance."""
    return (v0 * xi * xi / kappa * (math.exp(-kappa * s) - math.exp(-2 * kappa * s))
            + theta * xi * xi / (2 * kappa) * math.expm1(-kappa * s) ** 2)


def cov_int_var_vT(kappa, theta, xi, v0, T) -> float:
    """Cov(∫_0^T v, v_T) = ∫_0^T e^{−κ(T−s)} Var(v_s) ds in closed form: with A = v0ξ²/κ, B = θξ²/(2κ),
    e^{−κT}{A[T − (1 − e^{−κT})/κ] + B[(e^{κT} − 1)/κ − 2T + (1 − e^{−κT})/κ]}."""
    A = v0 * xi * xi / kappa
    B = theta * xi * xi / (2 * kappa)
    om = -math.expm1(-kappa * T)
    return math.exp(-kappa * T) * (A * (T - om / kappa) + B * (math.expm1(kappa * T) / kappa - 2 * T + om / kappa))


def cov_int_var_vT_by_integral(kappa, theta, xi, v0, T) -> float:
    """The same covariance by ``quad`` of e^{−κ(T−s)} Var(v_s) (epsabs 0, epsrel 1e-13; warnings raise)."""
    f = lambda s: math.exp(-kappa * (T - s)) * var_v(s, kappa, theta, xi, v0)  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        return quad(f, 0.0, T, epsabs=0.0, epsrel=1e-13, limit=200)[0]


def cov_int_var_martingale(kappa, theta, xi, v0, T) -> float:
    """Cov(∫v, ∫√v dW_v) = (Cov(∫v, v_T) + κ Var∫v)/ξ (from ∫√v dW_v = (v_T − v0 − κθT + κ∫v)/ξ); ξ > 0."""
    return (cov_int_var_vT(kappa, theta, xi, v0, T) + kappa * int_var_var(kappa, theta, xi, v0, T)) / xi


def cov_int_var_martingale_v0_eq_theta(kappa, theta, xi, T) -> float:
    """The v0 = θ closed form ξθ/κ [T − (1 − e^{−κT})/κ] (the reader's / HP-05's Cov term without ρ)."""
    return xi * theta / kappa * (T + math.expm1(-kappa * T) / kappa)


def kappa2_closed_form(T, params: Mapping[str, float]) -> float:
    """κ2 = E∫v + Var∫v/4 − ρ Cov(∫v, ∫√v dW_v) (HP-05)."""
    kappa, theta, xi, rho, v0 = _p(params)
    EV = int_var_mean(kappa, theta, v0, T)
    if xi == 0.0:
        return EV
    return EV + int_var_var(kappa, theta, xi, v0, T) / 4.0 - rho * cov_int_var_martingale(kappa, theta, xi, v0, T)


def leading_excess_kurtosis(T, params: Mapping[str, float]) -> float:
    """HP-12 leading order at ρ = 0: excess kurtosis ≈ 3 Var∫v/(E∫v)² (∝ ξ²)."""
    kappa, theta, xi, _, v0 = _p(params)
    return 3.0 * int_var_var(kappa, theta, xi, v0, T) / int_var_mean(kappa, theta, v0, T) ** 2


# --------------------------------------------------------------------------------------------- #
# Lewis prices
# --------------------------------------------------------------------------------------------- #
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def auto_upper_limit(T, params: Mapping[str, float], *, shift: complex = 0.0, tol: float = 1e-17,
                     start: float = 50.0, cap: float = 2.0**16) -> float:
    """Smallest U = start·2^j with |φ_F(U + shift)| ≤ tol at U and 2U."""
    U = start
    while U < cap:
        a = abs(complex(cf_forward(U + shift, T, params)))
        b = abs(complex(cf_forward(2 * U + shift, T, params)))
        if a <= tol and b <= tol:
            return U
        U *= 2.0
    return cap


def gl_nodes(U: float, width: float = 0.5, head: int = 12):
    """Composite 32-point Gauss-Legendre nodes / weights on (0, U]: ``head`` geometrically shrinking panels at
    the origin (widths h·4^{-j}), then panels of width h ≤ ``width``."""
    n = max(1, int(math.ceil(U / width)))
    h = U / n
    edges = np.concatenate(([0.0], h * 0.25 ** np.arange(head, 0, -1), h * np.arange(1, n + 1)))
    mid = 0.5 * (edges[1:] + edges[:-1])
    half = 0.5 * (edges[1:] - edges[:-1])
    u = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
    w = (half[:, None] * _GL_W[None, :]).ravel()
    return u, w


def _check_strip(params):
    kappa, _, xi, rho, _ = _p(params)
    if not kappa - 0.5 * rho * xi > 0:
        raise ValueError("Lewis alpha = 1/2 contour needs kappa - rho*xi/2 > 0")


def lewis_call_quad(S, K, T, r, q, params: Mapping[str, float]) -> float:
    """Scalar Lewis α = ½ call by adaptive ``quad`` on fixed breakpoints 0.5 … 2048, then to ∞ (reader form)."""
    _check_strip(params)
    F = S * math.exp((r - q) * T)
    k = math.log(F / K)

    def f(u):
        return (np.exp(1j * u * k) * complex(cf_forward(u - 0.5j, T, params))).real / (u * u + 0.25)

    tot, a = 0.0, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        for b in (0.5, 2.0, 8.0, 32.0, 128.0, 512.0, 2048.0, np.inf):
            tot += quad(f, a, b, limit=2000, epsabs=1e-15, epsrel=1e-13)[0]
            a = b
    return math.exp(-r * T) * (F - math.sqrt(F * K) / math.pi * tot)


def lewis_call_gl(S, K, T, r, q, params: Mapping[str, float], *, U: float | None = None,
                  width: float = 0.5) -> np.ndarray:
    """Lewis α = ½ call(s) on composite Gauss-Legendre nodes; S, K broadcast (array out)."""
    _check_strip(params)
    S, K = np.broadcast_arrays(np.asarray(S, dtype=float), np.asarray(K, dtype=float))
    if U is None:
        U = auto_upper_limit(T, params, shift=-0.5j)
    u, w = gl_nodes(U, width)
    phi = cf_forward(u - 0.5j, T, params)
    F = S * math.exp((r - q) * T)
    k = np.log(F / K).ravel()
    I = (np.real(np.exp(1j * np.outer(k, u)) * phi[None, :]) / (u * u + 0.25)[None, :]) @ w
    return math.exp(-r * T) * (F - np.sqrt(F * K) / math.pi * I.reshape(F.shape))


# --------------------------------------------------------------------------------------------- #
# Black-Scholes
# --------------------------------------------------------------------------------------------- #
def bs_call(S, K, T, r, q, sigma):
    """Black-Scholes call with continuous carry; vectorized; σ > 0, T > 0."""
    S, K, sigma = (np.asarray(v, dtype=float) for v in (S, K, sigma))
    sd = sigma * math.sqrt(T)
    F = S * math.exp((r - q) * T)
    d1 = np.log(F / K) / sd + 0.5 * sd
    return math.exp(-r * T) * (F * ndtr(d1) - K * ndtr(d1 - sd))


def bs_implied_vol(price, S, K, T, r, q, lo: float = 1e-4, hi: float = 2.0) -> float:
    """``brentq`` BS call implied vol (xtol 1e-15, rtol 4·eps)."""
    f = lambda s: float(bs_call(S, K, T, r, q, s)) - price  # noqa: E731
    return brentq(f, lo, hi, xtol=1e-15, maxiter=500)


# --------------------------------------------------------------------------------------------- #
# density, CDF, moments
# --------------------------------------------------------------------------------------------- #
def density_xi0(x, T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0):
    """ξ = 0 exact Gaussian density of x (HP-24)."""
    kap = cumulants_exact_xi0(T, params, r, q, 2)
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * (x - kap[0]) ** 2 / kap[1]) / math.sqrt(2.0 * math.pi * kap[1])


def _fourier_nodes(T, params, U, width):
    if U is None:
        U = auto_upper_limit(T, params)
    return gl_nodes(U, width)


def density_gl(x, T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0, *, U: float | None = None,
               width: float = 0.5, chunk: int = 256):
    """p(x) = (1/π)∫_0^U Re[e^{−iux} φ_x(u)] du on composite GL panels (vectorized over x; shape of x)."""
    x = np.asarray(x, dtype=float)
    u, w = _fourier_nodes(T, params, U, width)
    ph = cf_log_return(u, T, params, r, q)
    a, b = ph.real * w, ph.imag * w
    flat = x.ravel()
    out = np.empty(flat.size)
    for i in range(0, flat.size, chunk):
        ux = np.outer(flat[i:i + chunk], u)
        out[i:i + chunk] = (np.cos(ux) @ a + np.sin(ux) @ b) / math.pi
    return out.reshape(x.shape)


def density_quad(x: float, T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0) -> float:
    """Scalar p(x) by adaptive ``quad`` on [0, ∞) (breakpoints 0.5 … 2048)."""
    x = float(x)

    def f(u):
        return (np.exp(-1j * u * x) * complex(cf_log_return(u, T, params, r, q))).real

    tot, a = 0.0, 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        for b in (0.5, 2.0, 8.0, 32.0, 128.0, 512.0, 2048.0, np.inf):
            tot += quad(f, a, b, limit=2000, epsabs=1e-14, epsrel=1e-13)[0]
            a = b
    return tot / math.pi


def cdf_gl(x, T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0, *, U: float | None = None,
           width: float = 0.5):
    """P(X ≤ x) = ½ − (1/π)∫_0^U Im[e^{−iux} φ_x(u)]/u du (Gil-Pelaez) on composite GL panels."""
    x = np.asarray(x, dtype=float)
    u, w = _fourier_nodes(T, params, U, width)
    ph = cf_log_return(u, T, params, r, q)
    ux = np.outer(x.ravel(), u)
    im = np.cos(ux) * ph.imag[None, :] - np.sin(ux) * ph.real[None, :]
    return (0.5 - (im / u[None, :]) @ w / math.pi).reshape(x.shape)


def standardized_density(z, T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0):
    """sd·p(κ1 + sd·z) (unit-variance density of the standardized log return; H93-4)."""
    kap = cumulants(T, params, r, q, n=2)
    sd = math.sqrt(kap[1])
    z = np.asarray(z, dtype=float)
    if float(params["xi"]) == 0.0:
        return sd * density_xi0(kap[0] + sd * z, T, params, r, q)
    return sd * density_gl(kap[0] + sd * z, T, params, r, q)


def trapezoid_moments(T, params: Mapping[str, float], L: float, n: int = 1201, r: float = 0.0,
                      q: float = 0.0) -> dict[str, float]:
    """Mass, mean and variance of the GL density by the trapezoid rule on linspace(−L, L, n) (HP-34: wide grid),
    plus the end values. The trapezoid rule is spectrally accurate for this smooth, decaying density: n 1201
    and the reader's n 4001 agree to about 1e-13 on the wide grids."""
    xg = np.linspace(-L, L, n)
    dx = xg[1] - xg[0]
    pdf = density_gl(xg, T, params, r, q)

    def trap(f):
        return float(dx * (np.sum(f) - 0.5 * (f[0] + f[-1])))

    mass = trap(pdf)
    mean = trap(xg * pdf)
    var = trap((xg - mean) ** 2 * pdf)
    return {"mass": mass, "mean": mean, "variance": var, "pdf_left": float(pdf[0]), "pdf_right": float(pdf[-1]),
            "min_pdf": float(pdf.min())}


def call_from_density(S, K, T, r, q, params: Mapping[str, float], *, L: float = 2.5, n_panels: int = 40,
                      n_gl: int = 32) -> float:
    """e^{−rT}∫_{ln(K/S)}^{L} (S e^x − K) p(x) dx with Gauss-Legendre panels starting at the kink."""
    a = math.log(K / S)
    if not a < L:
        raise ValueError("upper limit L must exceed ln(K/S)")
    gx, gw = np.polynomial.legendre.leggauss(n_gl)
    edges = np.linspace(a, L, n_panels + 1)
    mid = 0.5 * (edges[1:] + edges[:-1])
    half = 0.5 * (edges[1:] - edges[:-1])
    x = (mid[:, None] + half[:, None] * gx[None, :]).ravel()
    w = (half[:, None] * gw[None, :]).ravel()
    pdf = density_gl(x, T, params, r, q)
    return math.exp(-r * T) * float(np.sum((S * np.exp(x) - K) * pdf * w))


def tail_masses(T, params: Mapping[str, float], c: float = 2.5, r: float = 0.0, q: float = 0.0) -> tuple:
    """(P(z < −c), P(z > c)) for z = (x − κ1)/√κ2, by the Gil-Pelaez CDF."""
    kap = cumulants(T, params, r, q, n=2)
    sd = math.sqrt(kap[1])
    F = cdf_gl(np.array([kap[0] - c * sd, kap[0] + c * sd]), T, params, r, q)
    return float(F[0]), float(1.0 - F[1])


def standardized_peak(T, params: Mapping[str, float], r: float = 0.0, q: float = 0.0) -> tuple[float, float]:
    """(z*, max_z sd·p(κ1 + sd z)) by bounded ``minimize_scalar`` on z ∈ [−2, 2] (xatol 1e-10)."""
    f = lambda z: -float(standardized_density(np.array([z]), T, params, r, q)[0])  # noqa: E731
    res = minimize_scalar(f, bounds=(-2.0, 2.0), method="bounded", options={"xatol": 1e-10})
    return float(res.x), -float(res.fun)


# --------------------------------------------------------------------------------------------- #
# anchors and figure features
# --------------------------------------------------------------------------------------------- #
def matched_vol(T, params: Mapping[str, float]) -> float:
    """Annual BS vol matched to the log-return sd: √κ2/√T (HP-05)."""
    return math.sqrt(cumulants(T, params, n=2)[1] / T)


def anchors(case: str) -> dict[str, float]:
    """Table 1 caption anchors for one case: sd over the life (decimal and percent), the matched annual vol, the
    BS ATM price at the matched vol and the Heston ATM price (Lewis quad)."""
    p = case_params(case)
    m = MARKET
    sd = math.sqrt(cumulants(m["T"], p, n=2)[1])
    sig = sd / math.sqrt(m["T"])
    return {"sd": sd, "sd_percent": 100.0 * sd, "matched_vol": sig,
            "bs_matched_atm": float(bs_call(m["S"], m["K"], m["T"], m["r"], m["q"], sig)),
            "heston_atm": lewis_call_quad(m["S"], m["K"], m["T"], m["r"], m["q"], p)}


def negative_control() -> float:
    """BS ATM at 7.10% read (wrongly) as an annual vol: about $2.00, not $2.83 (HP-05)."""
    m = MARKET
    return float(bs_call(m["S"], m["K"], m["T"], m["r"], m["q"], NEGATIVE_CONTROL_VOL))


def caption_strings() -> dict[str, tuple[str, str]]:
    """(percent, dollar) caption strings of Figs 2 and 4: "7.10"/"2.83" (ρ −.5), "7.04"/"2.81" (ρ .5),
    "7.07"/"2.82" (ρ 0, ξ .1 and .2); Fig 4's printed "12.82" is read as 2.82 (HP-06)."""
    out = {}
    for case in ("rho-0.5", "rho+0.5", "rho0", "xi0.2"):
        a = anchors(case)
        out[case] = (f"{a['sd_percent']:.2f}", f"{a['bs_matched_atm']:.2f}")
    return out


def diff_curve(case: str, S_grid: Sequence[float] = FIG_S_GRID) -> np.ndarray:
    """Heston − matched BS call on the spot grid (K 100, T .5, r = q = 0; Figs 2 and 4)."""
    p = case_params(case)
    m = MARKET
    S = np.asarray(S_grid, dtype=float)
    sig = matched_vol(m["T"], p)
    return lewis_call_gl(S, m["K"], m["T"], m["r"], m["q"], p) - bs_call(S, m["K"], m["T"], m["r"], m["q"], sig)


def curve_features(diff, S_grid: Sequence[float] = FIG_S_GRID) -> dict[str, Any]:
    """min / argmin S, max / argmax S, the value at S = 100, the sign-change intervals (S_i, S_{i+1}] and the
    right-wing max over S ≥ 100."""
    diff = np.asarray(diff, dtype=float)
    S = np.asarray(S_grid, dtype=float)
    i_min, i_max = int(np.argmin(diff)), int(np.argmax(diff))
    sc = np.flatnonzero(np.diff(np.sign(diff)) != 0)
    right = S >= 100.0
    i_r = int(np.flatnonzero(right)[np.argmax(diff[right])])
    i_atm = int(np.argmin(np.abs(S - 100.0)))
    return {"min": float(diff[i_min]), "argmin_S": float(S[i_min]), "max": float(diff[i_max]),
            "argmax_S": float(S[i_max]), "atm": float(diff[i_atm]),
            "sign_changes": tuple((float(S[i]), float(S[i + 1])) for i in sc),
            "right_wing_max": float(diff[i_r]), "right_wing_argmax_S": float(S[i_r])}


def iv_symmetry(case: str = "xi0.4", ks: Sequence[float] = IV_SYMMETRY_K) -> dict[float, tuple[float, float]]:
    """{k: (IV(K = F e^{k}), IV(K = F e^{−k}))} from Lewis quad prices (ρ = 0 cases are symmetric; HP-03, HP-25)."""
    p = case_params(case)
    m = MARKET
    out = {}
    for k in ks:
        ivs = []
        for K in (m["S"] * math.exp(k), m["S"] * math.exp(-k)):
            c = lewis_call_quad(m["S"], K, m["T"], m["r"], m["q"], p)
            ivs.append(bs_implied_vol(c, m["S"], K, m["T"], m["r"], m["q"]))
        out[float(k)] = (ivs[0], ivs[1])
    return out


# --------------------------------------------------------------------------------------------- #
# golden index (contract Appendix A: H93-G1 … H93-G11)
# --------------------------------------------------------------------------------------------- #
def _ro(obj: Any) -> Any:
    """Recursively read-only copy: dict → MappingProxyType, list → tuple."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _ro(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_ro(v) for v in obj)
    return obj


class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision results
    computed once with this module; the contract's printed digits are under "documentation"), provenance
    ``label``, ``errata`` ids, contract section ``where`` and ``note``."""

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


def _t(a) -> tuple:
    return tuple(float(v) for v in np.asarray(a, dtype=float).ravel())


_T = MARKET["T"]
G1_CASES = ("rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4")
G2_CASES = ("rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4", "xi0")
G4_CASES = ("rho-0.5", "rho0", "rho+0.5", "xi0.2", "xi0.4")
G5_WIDE = (("rho-0.5", 1.5), ("xi0.4", 2.5))
G5_PLOT = ("xi0.4", 0.6)
G8_Z = (-4.0, 0.0)
FIG2_CASES = ("rho-0.5", "rho+0.5")


def _rc_H93_G1() -> dict:
    m = MARKET
    return {c: _t([lewis_call_quad(m["S"], K, _T, m["r"], m["q"], case_params(c)) for K in STRIKES])
            for c in G1_CASES}


def _rc_H93_G2() -> dict:
    out = {}
    for c in G2_CASES:
        kap = cumulants(_T, case_params(c))
        st = cumulant_stats(kap)
        out[c] = {"kappa": _t(kap), "kappa2_closed_form": kappa2_closed_form(_T, case_params(c)),
                  "skewness": st["skewness"], "excess_kurtosis": st["excess_kurtosis"]}
    out["xi_ratio_excess_kurtosis_0.2_over_0.1"] = out["xi0.2"]["excess_kurtosis"] / out["rho0"]["excess_kurtosis"]
    out["leading_excess_kurtosis"] = {c: leading_excess_kurtosis(_T, case_params(c))
                                      for c in ("rho0", "xi0.2", "xi0.4")}
    return out


def _rc_H93_G3() -> dict:
    out = {}
    for c in ("rho-0.5", "rho0"):
        out[c] = {str(rad): _t(cumulants(_T, case_params(c), radius=rad)) for rad in (0.25, 0.5, 1.0)}
    return out


def _rc_H93_G4() -> dict:
    out = {c: _t(density_gl(np.array(DENSITY_X), _T, case_params(c))) for c in G4_CASES}
    out["xi0_p0"] = float(density_xi0(0.0, _T, case_params("xi0")))
    return out


def _rc_H93_G5() -> dict:
    out = {f"{c}_L{L}": trapezoid_moments(_T, case_params(c), L) for c, L in G5_WIDE}
    c, L = G5_PLOT
    out[f"{c}_L{L}_plotting_grid"] = trapezoid_moments(_T, case_params(c), L)
    return out


def _rc_H93_G6() -> dict:
    m = MARKET
    out = {}
    for c in ("rho-0.5", "rho0", "rho+0.5"):
        p = case_params(c)
        out[c] = {"from_density": call_from_density(m["S"], m["K"], _T, m["r"], m["q"], p),
                  "lewis": lewis_call_quad(m["S"], m["K"], _T, m["r"], m["q"], p)}
    return out


def _rc_H93_G7() -> dict:
    return {"anchors": {c: anchors(c) for c in ANCHOR_CASES}, "negative_control": negative_control(),
            "captions": {c: list(v) for c, v in caption_strings().items()}}


def _rc_H93_G8() -> dict:
    out = {}
    for c in FIG1_CASES:
        p = case_params(c)
        out[c] = {"tail_left_right": _t(tail_masses(_T, p)),
                  "standardized_at_z": _t(standardized_density(np.array(G8_Z), _T, p))}
    return out


def _rc_H93_G9() -> dict:
    return {c: curve_features(diff_curve(c)) for c in FIG2_CASES}


def _rc_H93_G10() -> dict:
    out = {"standardized_at_z0": {c: float(standardized_density(np.array([0.0]), _T, case_params(c))[0])
                                  for c in FIG3_CASES},
           "mode_and_peak": {c: _t(standardized_peak(_T, case_params(c))) for c in FIG3_CASES},
           "iv_symmetry_xi0.4": {str(k): _t(v) for k, v in iv_symmetry("xi0.4").items()}}
    p0 = case_params("xi0")
    z = np.linspace(-4.5, 4.5, 19)
    out["xi0_standardized_minus_normal_max_abs"] = float(np.max(np.abs(
        standardized_density(z, _T, p0) - np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi))))
    return out


def _rc_H93_G11() -> dict:
    out = {c: curve_features(diff_curve(c)) for c in FIG4_CASES}
    out["matched_sd_percent"] = {c: anchors(c)["sd_percent"] for c in FIG4_CASES}
    return out


_RECOMPUTE = {"H93-G1": _rc_H93_G1, "H93-G2": _rc_H93_G2, "H93-G3": _rc_H93_G3, "H93-G4": _rc_H93_G4,
              "H93-G5": _rc_H93_G5, "H93-G6": _rc_H93_G6, "H93-G7": _rc_H93_G7, "H93-G8": _rc_H93_G8,
              "H93-G9": _rc_H93_G9, "H93-G10": _rc_H93_G10, "H93-G11": _rc_H93_G11}
#: ids whose values ``recompute_golden`` regenerates (all eleven)
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute ``GOLDENS[gid].values`` without the "documentation" entry."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
_STORED: dict[str, dict] = {'H93-G1': {'rho-0.5': (10.287936422272367, 2.784057387279603, 0.20876836074738492),
            'rho0': (10.211803043053223, 2.791162358357795, 0.314461562736156),
            'rho+0.5': (10.130698288370354, 2.796829040687925, 0.412783923717015),
            'xi0.2': (10.238310092114745, 2.7102467154548577, 0.33948921361589157),
            'xi0.4': (10.29434726676044, 2.4744013276050225, 0.39158461798673727)},
 'H93-G2': {'rho-0.5': {'kappa': (-0.002499999999999966,
                                  0.005046510215273661,
                                  -0.00014211207674733907,
                                  1.0486118002416551e-05),
                        'kappa2_closed_form': 0.005046510215273694,
                        'skewness': -0.3964096799314259,
                        'excess_kurtosis': 0.41174888065625664},
            'rho0': {'kappa': (-0.0025000000000001263,
                               0.005000525285127362,
                               -3.1519545103383964e-06,
                               6.306346637492426e-06),
                     'kappa2_closed_form': 0.005000525285127264,
                     'skewness': -0.008913668930799498,
                     'excess_kurtosis': 0.2522008717693421},
            'rho+0.5': {'kappa': (-0.00249999999999995,
                                  0.0049545403549808974,
                                  0.00013386494916470398,
                                  9.902740051728426e-06),
                        'kappa2_closed_form': 0.004954540354980834,
                        'skewness': 0.38385024508782134,
                        'excess_kurtosis': 0.4034118383537752},
            'xi0.2': {'kappa': (-0.0025000000000000066,
                                0.005002101140509165,
                                -1.2610742973223417e-05,
                                2.5260495402580665e-05),
                      'kappa2_closed_form': 0.005002101140509058,
                      'skewness': -0.03564609589146031,
                      'excess_kurtosis': 1.0095711374958354},
            'xi0.4': {'kappa': (-0.00250000000000001,
                                0.005008404562036202,
                                -5.0489770916530385e-05,
                                0.00010160418605710424),
                      'kappa2_closed_form': 0.005008404562036229,
                      'skewness': -0.14244732448208752,
                      'excess_kurtosis': 4.050538795786719},
            'xi0': {'kappa': (-0.0025, 0.005, 0.0, 0.0),
                    'kappa2_closed_form': 0.005,
                    'skewness': 0.0,
                    'excess_kurtosis': 0.0},
            'xi_ratio_excess_kurtosis_0.2_over_0.1': 4.003043805570859,
            'leading_excess_kurtosis': {'rho0': 0.2521368610868675,
                                        'xi0.2': 1.00854744434747,
                                        'xi0.4': 4.03418977738988}},
 'H93-G3': {'rho-0.5': {'0.25': (-0.002500000000000063,
                                 0.005046510215272783,
                                 -0.00014211207675344316,
                                 1.048611822849775e-05),
                        '0.5': (-0.002499999999999966,
                                0.005046510215273661,
                                -0.00014211207674733907,
                                1.0486118002416551e-05),
                        '1.0': (-0.0024999999999999866,
                                0.005046510215273676,
                                -0.0001421120767448965,
                                1.0486118017508498e-05)},
            'rho0': {'0.25': (-0.00249999999999995,
                              0.0050005252851283155,
                              -3.151954508474964e-06,
                              6.3063462919455975e-06),
                     '0.5': (-0.0025000000000001263,
                             0.005000525285127362,
                             -3.1519545103383964e-06,
                             6.306346637492426e-06),
                     '1.0': (-0.0025000000000000447,
                             0.005000525285127252,
                             -3.1519545085876035e-06,
                             6.306346624499871e-06)}},
 'H93-G4': {'rho-0.5': (0.2110513843081081,
                        1.9266266387030815,
                        5.763584060820341,
                        2.026781711873419,
                        0.03464211883222523),
            'rho0': (0.13336324242924638,
                     2.070905487548883,
                     5.820799798057638,
                     1.8738327743502308,
                     0.10918858790701816),
            'rho+0.5': (0.04429632733856788,
                        2.2547980385736373,
                        5.737377148498337,
                        1.7496691365422217,
                        0.17622225026949717),
            'xi0.2': (0.16673114658395366,
                      1.8096197264127403,
                      6.392320976412165,
                      1.637411640874243,
                      0.1365079172042355),
            'xi0.4': (0.19682560963301365,
                      1.2923426640681417,
                      8.445664530075812,
                      1.1693599993731307,
                      0.16114717959987),
            'xi0_p0': 5.638370752283636},
 'H93-G5': {'rho-0.5_L1.5': {'mass': 0.9999999999999787,
                             'mean': -0.002499999999999951,
                             'variance': 0.005046510215273596,
                             'pdf_left': -6.535811277117696e-17,
                             'pdf_right': -7.128082225568309e-17,
                             'min_pdf': -4.113175716525799e-16},
            'xi0.4_L2.5': {'mass': 1.0000000000000495,
                           'mean': -0.002500000000000108,
                           'variance': 0.005008404562036239,
                           'pdf_left': 5.614456628527859e-17,
                           'pdf_right': 5.831110949565505e-17,
                           'min_pdf': -9.350471754006413e-16},
            'xi0.4_L0.6_plotting_grid': {'mass': 0.99998021825501,
                                         'mean': -0.002495844596160326,
                                         'variance': 0.004999804695237093,
                                         'pdf_left': 0.0002214290419038986,
                                         'pdf_right': 0.00012152283476603651,
                                         'min_pdf': 0.00012152283476603651}},
 'H93-G6': {'rho-0.5': {'from_density': 2.7840573872795877, 'lewis': 2.784057387279603},
            'rho0': {'from_density': 2.7911623583578113, 'lewis': 2.791162358357795},
            'rho+0.5': {'from_density': 2.7968290406878658, 'lewis': 2.796829040687925}},
 'H93-G7': {'anchors': {'rho-0.5': {'sd': 0.07103879373464657,
                                    'sd_percent': 7.103879373464657,
                                    'matched_vol': 0.10046402555416202,
                                    'bs_matched_atm': 2.8334420329995567,
                                    'heston_atm': 2.784057387279603},
                        'rho+0.5': {'sd': 0.07038849589940743,
                                    'sd_percent': 7.038849589940743,
                                    'matched_vol': 0.09954436553598497,
                                    'bs_matched_atm': 2.8075151137307017,
                                    'heston_atm': 2.796829040687925},
                        'rho0': {'sd': 0.07071439234786199,
                                 'sd_percent': 7.071439234786199,
                                 'matched_vol': 0.10000525271331863,
                                 'bs_matched_atm': 2.8205084141536645,
                                 'heston_atm': 2.791162358357795},
                        'xi0.2': {'sd': 0.0707255338651407,
                                  'sd_percent': 7.072553386514071,
                                  'matched_vol': 0.1000210091981596,
                                  'bs_matched_atm': 2.8209526185971896,
                                  'heston_atm': 2.7102467154548577},
                        'xi0.4': {'sd': 0.07077008239387744,
                                  'sd_percent': 7.0770082393877445,
                                  'matched_vol': 0.10008401033168286,
                                  'bs_matched_atm': 2.8227287361741347,
                                  'heston_atm': 2.4744013276050225}},
            'negative_control': 2.0026626980806554,
            'captions': {'rho-0.5': ['7.10', '2.83'],
                         'rho+0.5': ['7.04', '2.81'],
                         'rho0': ['7.07', '2.82'],
                         'xi0.2': ['7.07', '2.82']}},
 'H93-G8': {'rho-0.5': {'tail_left_right': (0.013121623298965657, 0.0023698826245209803),
                        'standardized_at_z': (0.0013198231179747742, 0.4066617078138236)},
            'rho0': {'tail_left_right': (0.007674454818476506, 0.007425040278122852),
                     'standardized_at_z': (0.0003943558672209844, 0.4118358202943847)},
            'rho+0.5': {'tail_left_right': (0.002521212887025115, 0.012952224790875988),
                        'standardized_at_z': (1.8206421226563722e-05, 0.40707327063994947)}},
 'H93-G9': {'rho-0.5': {'min': -0.12875174692886304,
                        'argmin_S': 95.0,
                        'max': 0.09782422585836059,
                        'argmax_S': 109.0,
                        'atm': -0.04938464571989698,
                        'sign_changes': ((101.5, 102.0),),
                        'right_wing_max': 0.09782422585836059,
                        'right_wing_argmax_S': 109.0},
            'rho+0.5': {'min': -0.10860067213195634,
                        'argmin_S': 106.5,
                        'max': 0.11003107406737378,
                        'argmax_S': 92.5,
                        'atm': -0.010686073042791122,
                        'sign_changes': ((99.5, 100.0),),
                        'right_wing_max': -1.3100613358574265e-06,
                        'right_wing_argmax_S': 140.0}},
 'H93-G10': {'standardized_at_z0': {'xi0': 0.39894228040143265,
                                    'xi0.2': 0.45219005881021584,
                                    'xi0.4': 0.5967995230670798},
             'mode_and_peak': {'xi0': (-1.0439711468791916e-10, 0.39894228040143265),
                               'xi0.2': (0.014339116751215209, 0.4522682710638845),
                               'xi0.4': (0.027329713188897684, 0.5977849313018972)},
             'iv_symmetry_xi0.4': {'0.05': (0.09496766522077961, 0.09496766522077921),
                                   '0.1': (0.1081502224824241, 0.10815022248242577),
                                   '0.2': (0.13336883230212887, 0.13336883230212815)},
             'xi0_standardized_minus_normal_max_abs': 5.551115123125783e-17},
 'H93-G11': {'rho0': {'min': -0.029346055795727466,
                      'argmin_S': 100.0,
                      'max': 0.01318316760102789,
                      'argmax_S': 113.0,
                      'atm': -0.029346055795727466,
                      'sign_changes': ((93.0, 93.5), (107.0, 107.5)),
                      'right_wing_max': 0.01318316760102789,
                      'right_wing_argmax_S': 113.0},
             'xi0.2': {'min': -0.11070590314221818,
                       'argmin_S': 100.0,
                       'max': 0.044858233848870555,
                       'argmax_S': 113.0,
                       'atm': -0.11070590314221818,
                       'sign_changes': ((93.0, 93.5), (107.0, 107.5)),
                       'right_wing_max': 0.044858233848870555,
                       'right_wing_argmax_S': 113.0},
             'matched_sd_percent': {'rho0': 7.071439234786199, 'xi0.2': 7.072553386514071}}}
#: GOLDENS_LITERALS_END


def _v(gid: str, documentation: Mapping[str, Any] | None = None) -> dict:
    out = dict(_STORED.get(gid, {}))
    if documentation is not None:
        out["documentation"] = documentation
    return out


_MKT = dict(MARKET)
_G: list[Golden] = [
    Golden("H93-G1", {**_MKT, "table1": dict(TABLE1), "cases": {c: dict(CASES[c]) for c in G1_CASES},
                      "K": STRIKES},
           _v("H93-G1", {"contract": {"rho-0.5": (10.2879364223, 2.7840573873, 0.2087683607),
                                      "rho0": (10.2118030431, 2.7911623584, 0.3144615627),
                                      "rho+0.5": (10.1306982884, 2.7968290407, 0.4127839237),
                                      "xi0.2": (10.2383100921, 2.7102467155, 0.3394892136),
                                      "xi0.4": (10.2943472668, 2.4744013276, 0.3915846180)},
                         "feller": "2 kappa theta = 0.04 >= xi^2 = 0.01", "tolerance": "rtol 1e-9 (atol 1e-10*S)"}),
           "spec-check", ("HP-03",), "§5.2 H93-G1 (G-H93-PRICES)",
           "Lewis α = ½ call by adaptive quad with the paper-form CF; also equal to tests/oracles/heston_lewis.py "
           "(self-test, rtol 1e-10)."),
    Golden("H93-G2", {**_MKT, "cases": {c: dict(CASES[c]) for c in G2_CASES}, "n": 4, "radius": 0.5, "n_fft": 256},
           _v("H93-G2", {"contract_kappa1": -2.5e-3,
                         "contract_kappa2": {"rho-0.5": 5.0465102153e-3, "rho0": 5.0005252851e-3,
                                             "rho+0.5": 4.9545403550e-3, "xi0.2": 5.0021011405e-3,
                                             "xi0.4": 5.0084045620e-3, "xi0": 5.0e-3},
                         "contract_skewness": (-0.396410, -0.008914, 0.383850, -0.035646, -0.142447, 0.0),
                         "contract_excess_kurtosis": (0.411749, 0.252201, 0.403412, 1.009571, 4.050539, 0.0),
                         "contract_xi_ratio": 4.003,
                         "tolerance": "kappa1, kappa2 rtol 1e-11; kappa3 1e-8; kappa4 1e-6"}),
           "spec-check", ("HP-05", "HP-12", "HP-24"), "§5.2 H93-G2 (G-H93-CUM)",
           "Cauchy-FFT cumulants of x = ln(S_T/S_0); κ2 also by the integrated-variance closed form; the ξ ratio "
           "of excess kurtosis (HP-12); ξ = 0 exact Gaussian (HP-24)."),
    Golden("H93-G3", {**_MKT, "radii": (0.25, 0.5, 1.0), "n_fft": 256},
           _v("H93-G3", {"rule": "radius .25 -> 1 changes kappa2 < 1e-15 rel (allow a few ulps), kappa4 < 1e-7 rel"}),
           "stability", ("HP-11",), "§5.2 H93-G3",
           "Radius independence of the contour cumulants (the oracle's own; B4 checks its own implementation)."),
    Golden("H93-G4", {**_MKT, "x": DENSITY_X, "cases": {c: dict(CASES[c]) for c in G4_CASES}},
           _v("H93-G4", {"contract": {"rho-0.5": (0.2110513843, 1.9266266387, 5.7635840608, 2.0267817119,
                                                  0.0346421188),
                                      "rho0": (0.1333632424, 2.0709054875, 5.8207997981, 1.8738327744, 0.1091885879),
                                      "rho+0.5": (0.0442963273, 2.2547980386, 5.7373771485, 1.7496691365,
                                                  0.1762222503),
                                      "xi0.2": (0.1667311466, 1.8096197264, 6.3923209764, 1.6374116409,
                                                0.1365079172),
                                      "xi0.4": (0.1968256096, 1.2923426641, 8.4456645301, 1.1693599994,
                                                0.1611471796)},
                         "contract_xi0_p0": 5.638370752284, "tolerance": "atol 1e-9 (oracle GL vs quad 1e-10)"}),
           "spec-check", ("HP-11", "HP-17", "HP-24"), "§5.2 H93-G4 (G-H93-DENS)",
           "Fourier-inverted density of x on composite GL panels (U from the CF decay); ξ = 0 exact Gaussian."),
    Golden("H93-G5", {**_MKT, "wide": G5_WIDE, "plotting": G5_PLOT, "n": 1201, "rule": "trapezoid"},
           _v("H93-G5", {"contract_plotting_grid_mass": 0.99998, "contract_variance_short": "0.17%",
                         "tolerance": "mass 1e-10; moments rtol 1e-9 (vs kappa1, kappa2)"}),
           "errata-fix", ("HP-34",), "§5.2 H93-G5",
           "Wide-grid trapezoid mass / mean / variance equal 1 / κ1 / κ2; the [−0.6, 0.6] plotting grid at ξ .4 "
           "is short (documented, never asserted as a pass)."),
    Golden("H93-G6", {**_MKT, "L": 2.5, "n_panels": 40, "n_gl": 32},
           _v("H93-G6", {"tolerance": "rtol 1e-8"}),
           "derived", ("HP-34",), "§5.2 H93-G6",
           "Kink-aligned GL payoff integral of the density reproduces the Lewis ATM price."),
    Golden("H93-G7", {**_MKT, "cases": ANCHOR_CASES, "negative_control_vol": NEGATIVE_CONTROL_VOL},
           _v("H93-G7", {"contract_sd_percent": (7.103879, 7.038850, 7.071439, 7.072553, 7.077008),
                         "contract_bs_matched_atm": (2.83344203, 2.80751511, 2.82050841, 2.82095262, 2.82272874),
                         "contract_heston_atm": (2.78405739, 2.79682904, 2.79116236, 2.71024672, 2.47440133),
                         "contract_negative_control": 2.002663,
                         "captions": {"rho-0.5": ("7.10", "2.83"), "rho+0.5": ("7.04", "2.81"),
                                      "rho0": ("7.07", "2.82"), "xi0.2": ("7.07", "2.82")},
                         "fig4_print": "12.82 read as 2.82 (UNVERIFIABLE until the clean paper copy)",
                         "tolerance": "sd +-5e-5 (percent units: +-0.005); caption +-5e-3; full values rtol 1e-8"}),
           "spec-check", ("HP-05", "HP-06", "HP-07"), "§5.2 H93-G7 (G-H93-ANCH)",
           "sd(ln S_T/S_0) over the 6-month life, BS ATM at the matched vol sd/√T, Heston ATM; negative control: "
           "7.10% fed to BS as an annual vol gives about $2.00."),
    Golden("H93-G8", {**_MKT, "cases": FIG1_CASES, "c": 2.5, "z": G8_Z},
           _v("H93-G8", {"contract_tails": {"rho-0.5": (0.013112, 0.002366), "rho0": (0.007651, 0.007402),
                                            "rho+0.5": (0.002534, 0.012986)},
                         "contract_standardized_z0": (0.40666, 0.41184, 0.40707),
                         "contract_standardized_zm4": {"rho-0.5": 1.3198e-3, "rho+0.5": 1.82e-5},
                         "contract_tails_are": "reader rectangle sums on linspace(-.6, .6, 4801) with an indicator "
                                               "cut; they differ from the exact Gil-Pelaez tails by up to 2.6e-3 "
                                               "relative (rho +.5 right: 0.012986 vs 0.012952), so B4 compares with "
                                               "the oracle values, never the printed digits",
                         "tolerance": "tail rtol 1e-4; pointwise atol 1e-9"}),
           "own", ("HP-03", "HP-25"), "§5.2 H93-G8",
           "Fig 1 tail masses beyond ±2.5 sd by the Gil-Pelaez CDF (the reader's figures came from Riemann sums "
           "on the plotting grid); standardized density sd·p at z 0 and −4."),
    Golden("H93-G9", {**_MKT, "S_grid": "70 .. 140 step .5", "cases": FIG2_CASES},
           _v("H93-G9", {"contract": {"rho-0.5": {"min": -0.128752, "argmin_S": 95.0, "max": 0.097824,
                                                  "argmax_S": 109.0, "atm": -0.049385, "sign_change": (101.5, 102.0)},
                                      "rho+0.5": {"max": 0.110031, "argmax_S": 92.5, "min": -0.108601,
                                                  "argmin_S": 106.5, "atm": -0.010686, "sign_change": (99.5, 100.0)}},
                         "rules": "|peak| in [.08, .15]; no antisymmetry assertion",
                         "tolerance": "atol 1e-6; locations exact on the .5 grid"}),
           "spec-check", ("HP-08",), "§5.2 H93-G9",
           "Fig 2: Heston − matched BS (GL Lewis) on S ∈ [70, 140]; extremes, ATM gap and sign changes."),
    Golden("H93-G10", {**_MKT, "cases": FIG3_CASES, "iv_k": IV_SYMMETRY_K},
           _v("H93-G10", {"contract_peaks": (0.398942, 0.452190, 0.596800),
                          "contract_peaks_are": "sd*p at z = 0 (standardized_at_z0), not the value at the mode "
                                                "(0.452268 / 0.597785 at z* 0.0143 / 0.0273)",
                          "contract_iv": (0.094967665221, 0.108150222482, 0.133368832302),
                          "tolerance": "pointwise 1e-9; symmetry 1e-10"}),
           "own", ("HP-03", "HP-24", "HP-25"), "§5.2 H93-G10",
           "Fig 3: ξ = 0 is N(−0.0025, 0.005) exactly; standardized density at z = 0 (the contract's 'peak') and "
           "at the mode; ρ = 0 IV symmetry in k at ξ .4 (not density symmetry)."),
    Golden("H93-G11", {**_MKT, "S_grid": "70 .. 140 step .5", "cases": FIG4_CASES},
           _v("H93-G11", {"contract": {"rho0": {"atm_min": -0.029346, "right_wing_max": 0.013183},
                                       "xi0.2": {"atm_min": -0.110706, "right_wing_max": 0.044858},
                                       "sign_changes": ((93.0, 93.5), (107.0, 107.5)), "right_wing_argmax_S": 113.0,
                                       "matched_sd_rounds_to": "7.07"},
                          "tolerance": "atol 1e-6"}),
           "own", ("HP-06", "HP-08"), "§5.2 H93-G11",
           "Fig 4 (ρ 0, ξ .1 / .2): minimum at the money, two symmetric sign changes, right-wing maximum."),
]

#: every Appendix A id of this domain
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)

GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
del _G
