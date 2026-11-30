"""Heston reference implementations for the Phase 7 tests (sub-gate G0-heston; contract §1.4).

Purpose
    The independent golden source for B3 (``dlab.models.heston`` extensions: ``HestonParams``, ``price_grid``,
    grid Greeks, ``vega_report``, ``long_maturity_atm_vol``, ``simulate_paths``, ``price_mc_vr``), B6
    (``dlab.attribution.recalibration``: the RC-G1 / RC-G2 goldens) and the Heston quote data of B4. Ported from
    the contract reader scripts ``p7_design/heston/hlib.py``, ``g1_selfcheck_fj.py``, ``g2_vega.py``,
    ``g3_recal.py``, ``g3b_goldens.py``, ``g4_lib.py``, ``g4b_slice3.py`` (Eq. 27 part), ``g5_vectorize.py``
    (identities only), ``g6_mc.py``, ``g8_dlab_longT_table1.py`` (without its dlab part), ``g9_misc.py``,
    ``g10_trap.py`` and ``g11_calib_taylor.py``, and the critic probes ``critic/c_heston.py``, ``c_dxi0.py``,
    ``c_heston_vr.py``, ``c_recal_fj.py`` and ``r3_fj.py`` (contract Appendix B). numpy, scipy and the
    standard library only; nothing here imports ``dlab``. Contents:

    * the characteristic function of x = ln(S_T/F) in the stable ("little trap", Albrecher et al. 2007)
      closed form, its (C, D) factorization φ = exp(C + D v0), a Riccati-ODE solution (``solve_ivp`` DOP853,
      an algebra-free check) and the original-paper (Heston 1993, "+d") form as the HP-01 / HP-22 negative
      control;
    * a Lewis (2001) α = ½ pricer by composite 32-point Gauss-Legendre on (0, U] (vectorized over K) and the
      same integral by adaptive ``quad`` (scalar; used for the long-maturity Forde-Jacquier IVs), puts by
      parity; analytic ∂V/∂v0 and ∂V/∂θ from the CF derivatives on the same nodes;
    * Black-Scholes price / vega and a ``brentq`` implied vol;
    * the ξ = 0 closed forms (HE-G4): V = BS(σ̄), σ̄² = E[∫v]/τ, and the derived four-way vega; the one-sided
      ∂V/∂ξ at ξ → 0⁺ by a cubic fit of forward differences of the GL pricer (``c_dxi0.py``) and by the
      first-order small-vol-of-vol expansion (Benhamou-Gobet-Miri 2010) as a second method;
    * the central-difference four-way vega set and the time-scaling (Euler) identity at the HE-G5 point,
      ρ_r + ε = −τV;
    * Forde-Jacquier: σ∞ in the cancellation-free closed form and by −8 min Λ(p) (MS-02), long-maturity ATM
      IVs, the quadratic-in-1/T extrapolation and the log-log approach slope;
    * CIR moments of ∫v (E∫v, Var∫v for any v0, Var∫v by integrating Cov(v_s, v_t)), the Laplace transform
      L(s) = E exp(−s∫v) and E∫v = −d ln L/ds at 0;
    * Eq. 27 (Q ↔ P with the vol risk premium λ) and the parametric VRP;
    * the recalibration decomposition goldens (RC-G1) and the order-gap / Taylor-residual ladders (RC-G2);
    * the full-truncation Euler reference loop of HE8 / HE9 on caller-supplied normals (Z_v, Z_⊥), the four
      MC estimators (plain, cv_terminal, conditional, conditional_cv) for calls and puts, the stream layout
      (``default_rng(seed).spawn``: children 0, 1 for the run; 2, 3 for the Brownian-coupled step-bias pair)
      and the coupled pair itself (coarse normals Z_c,k = (Z_2k + Z_2k+1)/√2).

Conventions
    τ, T in ACT/365F years; rates r, q continuous per year; prices per unit of underlying. Heston parameters
    κ, θ, ξ (vol of vol, never ``sigma``), ρ, v0, all under Q unless stated. Lewis: k = ln(F/K) and
    C = S e^{−qT} − √(SK) e^{−(r+q)T/2}/π ∫_0^∞ Re[e^{iuk} φ(u − i/2)]/(u² + ¼) du, which needs the strip
    condition κ − ρξ/2 > 0 (checked; the repository's ``tests/oracles/heston_lewis.py`` covers the other
    contour). Greeks are raw calculus: θ_t = ∂V/∂t = −∂V/∂T per calendar year; ``vega_sqrt_v0`` = ∂V/∂√v0 =
    2√v0·∂V/∂v0; ``parallel_var`` = ∂V/∂v0 + ∂V/∂θ; ``parallel_vol`` = 2√v0 ∂V/∂v0 + 2√θ ∂V/∂θ;
    ``d_sqrt_theta`` = 2√θ ∂V/∂θ; ρ_r = ∂V/∂r (q fixed), ε = ∂V/∂q, ρ_b = ρ_r + ε = −τV.

Equations
    β = κ − iρξz, d = √(β² + ξ²(z² + iz)), g = (β − d)/(β + d), e = e^{−dτ}
    D = (β − d)/ξ² · (1 − e)/(1 − g e),  C = κθ/ξ² [(β − d)τ − 2 ln((1 − g e)/(1 − g))]
    Riccati: dD/dτ = −(z² + iz)/2 − (κ − iρξz)D + ξ²D²/2, dC/dτ = κθD, C(0) = D(0) = 0
    Original form: d → −d (g' = 1/g, e' = e^{+dτ})
    ∂V/∂v0 = −√(SK)e^{−(r+q)T/2}/π ∫ Re[e^{iuk} φ D]/(u² + ¼) du, ∂V/∂θ the same with C/θ for D
    Λ(p) = (κθ/ξ²)(κ − ρξp − √((κ − ρξp)² − ξ²(p² − p))),  σ∞² = −8 min_{p∈[0,1]} Λ(p)
           = 4κθ/(a + √(a² + ξ²(1 − ρ²))), a = 2κ − ρξ   (requires κ − ρξ > 0)
    E∫v = θT + (v0 − θ)(1 − e^{−κT})/κ
    Var∫v = (2/κ){c0[T − (1 − e)/κ] + c1[(1 − e)/κ − T e] + c2(1 − e)²/(2κ)}, e = e^{−κT},
            c0 = θξ²/(2κ), c1 = ξ²(v0 − θ)/κ, c2 = ξ²(θ/2 − v0)/κ
    Var(v_s) = v0 ξ²/κ (e^{−κs} − e^{−2κs}) + θξ²/(2κ)(1 − e^{−κs})², Cov(v_s, v_t) = e^{−κ(t−s)} Var(v_s), t ≥ s
    L(s) = exp(ln A − B v0): γ = √(κ² + 2ξ²s), B = 2s(1 − e^{−γT})/((γ + κ) + (γ − κ)e^{−γT}),
           ln A = (2κθ/ξ²)[ln(2γ) + (κ − γ)T/2 − ln((γ + κ) + (γ − κ)e^{−γT})]
    Eq. 27: κ* = κ_P + λ, θ* = κ_P θ_P/(κ_P + λ) (ξ, ρ, v0 unchanged)
    Time scaling: V(τ, r, q; κ, θ, ξ, ρ, v0) = V(cτ, r/c, q/c; κ/c, θ/c, ξ/c, ρ, v0/c), hence the Euler identity
           −τΘ_t = r ρ_r + q ε + κ ∂_κV + θ ∂_θV + ξ ∂_ξV + v0 ∂_v0V
    Euler loop (HE8): v⁺ = max(v, 0), a = √(v⁺ dt), Z_s = ρZ_v + √(1 − ρ²)Z_⊥,
           ln S += (r − q − v⁺/2)dt + a Z_s, v += κ(θ − v⁺)dt + ξ a Z_v, ∫v += v⁺ dt, ∫√v⁺dW_v += a Z_v
    Conditional (Romano-Touzi mixing): S_eff = S exp(ρ I_W − ρ² I_v/2), σ_eff² T = (1 − ρ²) I_v,
           E[payoff | v] = BS(S_eff, K, T, r, σ_eff, q) of the requested right

Units
    Prices per unit of underlying; all sensitivities per 1.00 of the parameter (variance parameters in decimal
    variance, ξ annualized vol of variance); θ_t per calendar year; IVs decimal; ∫v in decimal variance × years.

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (HE-G1 … HE-G12, RC-G1, RC-G2, SF-G8) to its
    setup, its values (computed once with this module at full precision on numpy 2.5.5 / scipy 1.18.1; MC
    entries and reader / dlab measurements are under "documentation", never asserted as exact), provenance
    label, ERRATA ids and contract section. ``recompute_golden(gid)`` regenerates every deterministic value;
    ``tests/infra/test_p7_oracle_heston.py`` compares the two on both venvs.

Limitations
    The GL pricer needs ξ > 0 and κ − ρξ/2 > 0 (α = ½ strip) and is sized for τ ≥ about 0.05 at the default
    (U, n_panels) = (400, 800); ``U=None`` picks U from the CF decay (short maturities). The original-paper CF
    is a negative control only. The Euler loop holds every path in memory per batch (use ``batch_size``).

Sources: Phase 7 interface contract §0.3 HE2–HE9, RC1, §4.2, §7.2, Appendix A, Appendix B; SPEC_heston_pq_box_rates
§3.1, §3.4, §3.8, §6 A1, A5, A6; SPEC_DERIVATIVES_LAB §6.7; ERRATA HP-01, HP-03, HP-04, HP-11, HP-14, HP-17,
HP-18, HP-22, HP-28, HP-32, MS-02, MS-27, GV-02, DO-01.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy.integrate import IntegrationWarning, quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr

__all__ = [
    "cf_closed", "cd_closed", "cf_ode", "cf_original", "gl_nodes", "auto_upper_limit",
    "heston_call_gl", "heston_price_gl", "heston_call_quad", "heston_price_quad", "lewis_dv0_dtheta",
    "bs_price", "bs_vega", "implied_vol", "xi0_closed_forms", "dxi_at_zero", "dxi_at_zero_first_order",
    "fd_sensitivities", "time_scaled_params", "time_scaled_price",
    "fj_lambda", "fj_sigma_inf", "fj_sigma_inf_by_min", "atm_iv", "fj_extrapolate", "fj_loglog_slope",
    "int_var_mean", "int_var_var", "int_var_var_by_integral", "cir_laplace", "int_var_mean_from_laplace",
    "p_to_q", "q_to_p", "parametric_vrp", "trap_statistics", "rho0_symmetry",
    "recal_values", "recal_decomposition", "order_gap_ladder", "taylor_ladder",
    "spawn_children", "draw_normals", "coarse_normals", "euler_loop", "mc_estimators", "mc_price",
    "step_bias_pair", "quote_grid",
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
    "PARAM_NAMES", "MC_ESTIMATORS",
]

PARAM_NAMES = ("kappa", "theta", "xi", "rho", "v0")
MC_ESTIMATORS = ("plain", "cv_terminal", "conditional", "conditional_cv")
_RIGHTS = ("call", "put")


def _right(right: str) -> str:
    if right not in _RIGHTS:
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return right


# --------------------------------------------------------------------------------------------- #
# characteristic function
# --------------------------------------------------------------------------------------------- #
def cd_closed(z, tau, kappa, theta, xi, rho):
    """(C, D) of the stable closed form, so that φ(z) = exp(C + D v0); z complex (array OK)."""
    z = np.asarray(z, dtype=complex)
    beta = kappa - 1j * rho * xi * z
    d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * tau)
    D = (beta - d) / xi**2 * (1 - e) / (1 - g * e)
    C = kappa * theta / xi**2 * ((beta - d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
    return C, D


def cf_closed(z, tau, kappa, theta, xi, rho, v0):
    """E[exp(i z x)], x = ln(S_T/F), stable ("little trap") closed form."""
    C, D = cd_closed(z, tau, kappa, theta, xi, rho)
    return np.exp(C + D * v0)


def cf_ode(z, tau, kappa, theta, xi, rho, v0):
    """The same CF from the affine Riccati system (``solve_ivp`` DOP853, rtol 1e-12, atol 1e-14); scalar z."""
    z = complex(z)

    def rhs(t, y):
        D = y[0] + 1j * y[1]
        dD = -(z * z + 1j * z) / 2 - (kappa - 1j * rho * xi * z) * D + 0.5 * xi * xi * D * D
        dC = kappa * theta * D
        return [dD.real, dD.imag, dC.real, dC.imag]

    sol = solve_ivp(rhs, (0.0, tau), [0.0, 0.0, 0.0, 0.0], rtol=1e-12, atol=1e-14, method="DOP853")
    D = sol.y[0, -1] + 1j * sol.y[1, -1]
    C = sol.y[2, -1] + 1j * sol.y[3, -1]
    return complex(np.exp(C + D * v0))


def cf_original(z, tau, kappa, theta, xi, rho, v0):
    """The original-paper form (Heston 1993, "+d"): principal-branch log discontinuities (HP-01, HP-22).

    Negative control only; overflow / invalid operations are silenced and give NaN / inf."""
    z = np.asarray(z, dtype=complex)
    beta = kappa - 1j * rho * xi * z
    d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
    with np.errstate(all="ignore"):
        g = (beta + d) / (beta - d)
        e = np.exp(d * tau)
        D = (beta + d) / xi**2 * (1 - e) / (1 - g * e)
        C = kappa * theta / xi**2 * ((beta + d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
        return np.exp(C + D * v0)


# --------------------------------------------------------------------------------------------- #
# Lewis pricing
# --------------------------------------------------------------------------------------------- #
_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def gl_nodes(U: float = 400.0, n_panels: int = 800, head: int = 12):
    """Composite 32-point Gauss-Legendre nodes / weights on (0, U]: ``head`` geometrically shrinking panels
    (widths h·4^{-j}) at the origin, then ``n_panels`` panels of width h = U/n_panels."""
    h = U / n_panels
    edges = np.concatenate(([0.0], h * 0.25 ** np.arange(head, 0, -1), h * np.arange(1, n_panels + 1)))
    mid = 0.5 * (edges[1:] + edges[:-1])
    half = 0.5 * (edges[1:] - edges[:-1])
    u = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
    w = (half[:, None] * _GL_W[None, :]).ravel()
    return u, w


def _check_params(kappa, theta, xi, rho, v0, *, xi_positive=True):
    for name, val in zip(PARAM_NAMES, (kappa, theta, xi, rho, v0)):
        if isinstance(val, bool) or not math.isfinite(float(val)):
            raise ValueError(f"{name} must be a finite number, got {val!r}")
    if not (kappa > 0 and theta > 0 and v0 > 0 and -1 < rho < 1):
        raise ValueError("oracle needs kappa, theta, v0 > 0 and -1 < rho < 1")
    if xi_positive and not xi > 0:
        raise ValueError("this oracle function needs xi > 0 (use xi0_closed_forms at xi = 0)")
    if xi < 0:
        raise ValueError("xi must be >= 0")


def _check_strip(kappa, xi, rho):
    if not kappa - 0.5 * rho * xi > 0:
        raise ValueError("Lewis alpha = 1/2 contour needs kappa - rho*xi/2 > 0 "
                         "(use tests/oracles/heston_lewis.py for the other contour)")


def auto_upper_limit(T, kappa, theta, xi, rho, v0, *, tol: float = 1e-17, start: float = 50.0,
                     cap: float = 2.0**20) -> float:
    """Smallest U = start·2^j with |φ(U − i/2)|/(U² + ¼) ≤ tol (at U and 2U)."""
    U = start
    while U < cap:
        a = abs(complex(cf_closed(U - 0.5j, T, kappa, theta, xi, rho, v0))) / (U * U + 0.25)
        b = abs(complex(cf_closed(2 * U - 0.5j, T, kappa, theta, xi, rho, v0))) / (4 * U * U + 0.25)
        if a <= tol and b <= tol:
            return U
        U *= 2.0
    return cap


def _lewis_integral(S, K, T, r, q, kappa, theta, xi, rho, v0, U, n_panels, weight=None, cf=cf_closed):
    K = np.atleast_1d(np.asarray(K, dtype=float))
    if U is None:
        U = auto_upper_limit(T, kappa, theta, xi, rho, v0)
        n_panels = max(n_panels, int(math.ceil(U / 0.5)))
    u, w = gl_nodes(U, n_panels)
    z = u - 0.5j
    phi = cf(z, T, kappa, theta, xi, rho, v0)
    if weight is not None:
        phi = phi * weight(z)
    k = np.log(S / K) + (r - q) * T
    integrand = np.real(np.exp(1j * np.outer(k, u)) * phi[None, :]) / (u * u + 0.25)
    return K, np.sum(integrand * w[None, :], axis=1)


def heston_call_gl(S, K, T, r, q, kappa, theta, xi, rho, v0, U: float | None = 400.0, n_panels: int = 800):
    """Heston call(s), Lewis α = ½, composite GL on (0, U]; vectorized over K (1-D array out); scalar S."""
    _check_params(kappa, theta, xi, rho, v0)
    _check_strip(kappa, xi, rho)
    K, I = _lewis_integral(S, K, T, r, q, kappa, theta, xi, rho, v0, U, n_panels)
    return S * math.exp(-q * T) - np.sqrt(S * K) * math.exp(-(r + q) * T / 2) / math.pi * I


def heston_price_gl(S, K, T, r, q, right, kappa, theta, xi, rho, v0, U: float | None = 400.0,
                    n_panels: int = 800):
    """Call or put (put by parity on the GL call); vectorized over K."""
    c = heston_call_gl(S, K, T, r, q, kappa, theta, xi, rho, v0, U=U, n_panels=n_panels)
    if _right(right) == "call":
        return c
    K = np.atleast_1d(np.asarray(K, dtype=float))
    return c - S * math.exp(-q * T) + K * math.exp(-r * T)


def heston_call_quad(S, K, T, r, q, kappa, theta, xi, rho, v0, cf=cf_closed) -> float:
    """Scalar Lewis α = ½ call by adaptive ``quad`` on fixed breakpoints 0.5 … 2048 (hlib)."""
    _check_params(kappa, theta, xi, rho, v0)
    _check_strip(kappa, xi, rho)
    k = math.log(S / K) + (r - q) * T

    def f(u):
        return (np.exp(1j * u * k) * cf(u - 0.5j, T, kappa, theta, xi, rho, v0)).real / (u * u + 0.25)

    tot, a = 0.0, 0.0
    for b in (0.5, 2, 8, 32, 128, 512, 2048):
        val, _ = quad(f, a, b, limit=2000, epsabs=1e-15, epsrel=1e-13)
        tot += val
        a = b
    return S * math.exp(-q * T) - math.sqrt(S * K) * math.exp(-(r + q) * T / 2) / math.pi * tot


def heston_price_quad(S, K, T, r, q, right, kappa, theta, xi, rho, v0) -> float:
    c = heston_call_quad(S, K, T, r, q, kappa, theta, xi, rho, v0)
    return c if _right(right) == "call" else c - S * math.exp(-q * T) + K * math.exp(-r * T)


def lewis_dv0_dtheta(S, K, T, r, q, kappa, theta, xi, rho, v0, U: float | None = 400.0, n_panels: int = 800):
    """Analytic (∂V/∂v0, ∂V/∂θ) of the call (= of the put) from ∂ln φ/∂v0 = D, ∂ln φ/∂θ = C/θ."""
    _check_params(kappa, theta, xi, rho, v0)
    _check_strip(kappa, xi, rho)
    pref = -math.exp(-(r + q) * T / 2) / math.pi
    out = []
    for which in ("D", "C"):
        def weight(z, which=which):
            C, D = cd_closed(z, T, kappa, theta, xi, rho)
            return D if which == "D" else C / theta
        Kv, I = _lewis_integral(S, K, T, r, q, kappa, theta, xi, rho, v0, U, n_panels, weight=weight)
        out.append(pref * np.sqrt(S * Kv) * I)
    return out[0], out[1]


# --------------------------------------------------------------------------------------------- #
# Black-Scholes
# --------------------------------------------------------------------------------------------- #
def bs_price(S, K, T, r, q, sigma, right="call"):
    """Black-Scholes with continuous carry; vectorized; σ > 0, T > 0."""
    S, K, sigma = (np.asarray(x, dtype=float) for x in (S, K, sigma))
    sd = sigma * math.sqrt(T)
    F = S * math.exp((r - q) * T)
    d1 = np.log(F / K) / sd + 0.5 * sd
    c = math.exp(-r * T) * (F * ndtr(d1) - K * ndtr(d1 - sd))
    return c if _right(right) == "call" else c - S * math.exp(-q * T) + K * math.exp(-r * T)


def bs_vega(S, K, T, r, q, sigma):
    """∂BS/∂σ per 1.00 of σ."""
    S, K, sigma = (np.asarray(x, dtype=float) for x in (S, K, sigma))
    sd = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / sd + 0.5 * sd
    return S * math.exp(-q * T) * math.sqrt(T) * np.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)


def implied_vol(price, S, K, T, r, q, right="call", lo=1e-6, hi=5.0) -> float:
    """``brentq`` BS implied vol (xtol = rtol = 1e-15); NaN outside (BS(lo), BS(hi))."""
    f = lambda s: float(bs_price(S, K, T, r, q, s, right)) - price  # noqa: E731
    flo, fhi = f(lo), f(hi)
    if not (flo < 0.0 < fhi):
        return float("nan")
    return brentq(f, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500)


# --------------------------------------------------------------------------------------------- #
# xi = 0 closed forms (HE-G4)
# --------------------------------------------------------------------------------------------- #
def int_var_mean(kappa, theta, v0, T) -> float:
    """E[∫_0^T v dt] (CIR mean; independent of ξ)."""
    return theta * T + (v0 - theta) * (-math.expm1(-kappa * T)) / kappa


def xi0_closed_forms(S, K, T, r, q, kappa, theta, v0) -> dict:
    """At ξ = 0 the variance is deterministic: V = BS(σ̄), σ̄² = E∫v/T; the four-way vega by the chain rule
    (∂σ̄²/∂v0 = w0, ∂σ̄²/∂θ = 1 − w0, w0 = (1 − e^{−κT})/(κT)); ∂V/∂ρ = 0. Call."""
    vbar = int_var_mean(kappa, theta, v0, T) / T
    sb = math.sqrt(vbar)
    w0 = -math.expm1(-kappa * T) / (kappa * T)
    dVdvbar = float(bs_vega(S, K, T, r, q, sb)) / (2.0 * sb)
    dw0dk = (kappa * T * T * math.exp(-kappa * T) - T * (-math.expm1(-kappa * T))) / (kappa * T) ** 2
    dv0, dth = dVdvbar * w0, dVdvbar * (1.0 - w0)
    return {"price": float(bs_price(S, K, T, r, q, sb)), "vbar": vbar, "sigma_bar": sb, "w0": w0,
            "dv0": dv0, "dtheta": dth, "parallel_var": dVdvbar,
            "vega_sqrt_v0": 2.0 * math.sqrt(v0) * dv0, "d_sqrt_theta": 2.0 * math.sqrt(theta) * dth,
            "parallel_vol": 2.0 * math.sqrt(v0) * dv0 + 2.0 * math.sqrt(theta) * dth,
            "dkappa": dVdvbar * (v0 - theta) * dw0dk, "drho": 0.0}


def dxi_at_zero(S, K, T, r, q, kappa, theta, rho, v0, hs=(0.04, 0.02, 0.01, 0.005, 0.0025)) -> float:
    """One-sided ∂V/∂ξ at ξ → 0⁺: cubic least-squares fit in h of (V(ξ = h) − V(ξ = 0))/h, value at h = 0
    (``critic/c_dxi0.py``); V(ξ = h) by the GL pricer, V(0) by the closed form. Call."""
    V0 = xi0_closed_forms(S, K, T, r, q, kappa, theta, v0)["price"]
    hs = np.asarray(hs, dtype=float)
    D = np.array([(float(heston_call_gl(S, K, T, r, q, kappa, theta, h, rho, v0)[0]) - V0) / h for h in hs])
    A = np.vander(hs, 4, increasing=True)
    return float(np.linalg.lstsq(A, D, rcond=None)[0][0])


def dxi_at_zero_first_order(S, K, T, r, q, kappa, theta, rho, v0) -> float:
    """First-order small-vol-of-vol term (Benhamou-Gobet-Miri 2010): ∂V/∂ξ|0 = ρ R ∂²C/∂x∂w, with
    R = ∫_0^T ∫_s^T e^{−κ(u−s)} v̄(s) du ds, v̄(s) = θ + (v0 − θ)e^{−κs}, and C(x, w) the BS call in
    log-spot x and total variance w (mixed derivative by central differences, h_x 1e-4, h_w 1e-6). Call; a
    second method for ``dxi_at_zero`` (they agree to about 2e-7 relative at the HE-G4 point).
    (The reader script g3_recal.py printed ρR(C_xw − C_w), which is not the expansion term.)"""
    vs = lambda s: theta + (v0 - theta) * math.exp(-kappa * s)  # noqa: E731
    R = quad(lambda s: vs(s) * (-math.expm1(-kappa * (T - s))) / kappa, 0.0, T, epsabs=1e-14,
             epsrel=1e-13)[0]
    w0 = int_var_mean(kappa, theta, v0, T)
    x0 = math.log(S)

    def C(x, w):
        return float(bs_price(math.exp(x), K, T, r, q, math.sqrt(w / T)))

    hx, hw = 1e-4, 1e-6
    cxw = (C(x0 + hx, w0 + hw) - C(x0 - hx, w0 + hw) - C(x0 + hx, w0 - hw) + C(x0 - hx, w0 - hw)) / (4 * hx * hw)
    return rho * R * cxw


# --------------------------------------------------------------------------------------------- #
# four-way vega by central differences; time-scaling identity (HE-G2, HE-G5)
# --------------------------------------------------------------------------------------------- #
def fd_sensitivities(S, K, T, r, q, kappa, theta, xi, rho, v0, h: float = 1e-5, right: str = "call",
                     U: float | None = 400.0, n_panels: int = 800) -> dict:
    """Central differences (step h on every input) of the GL price: dv0, dtheta, dxi, drho, dkappa, rho_r,
    epsilon, theta_t (= −∂V/∂T), plus vega_sqrt_v0, parallel_var, parallel_vol, d_sqrt_theta, rho_b and the
    two sides of the Euler identity (euler_lhs = −τΘ_t, euler_rhs). Arrays over K."""
    base = {"S": S, "T": T, "r": r, "q": q, "kappa": kappa, "theta": theta, "xi": xi, "rho": rho, "v0": v0}

    def V(**kw):
        a = {**base, **kw}
        return heston_price_gl(a["S"], K, a["T"], a["r"], a["q"], right, a["kappa"], a["theta"], a["xi"],
                               a["rho"], a["v0"], U=U, n_panels=n_panels)

    def cd(name):
        x = base[name]
        return (V(**{name: x + h}) - V(**{name: x - h})) / (2 * h)

    out = {"price": V(), "dv0": cd("v0"), "dtheta": cd("theta"), "dxi": cd("xi"), "drho": cd("rho"),
           "dkappa": cd("kappa"), "rho_r": cd("r"), "epsilon": cd("q"), "theta_t": -cd("T")}
    out["vega_sqrt_v0"] = 2 * math.sqrt(v0) * out["dv0"]
    out["parallel_var"] = out["dv0"] + out["dtheta"]
    out["d_sqrt_theta"] = 2 * math.sqrt(theta) * out["dtheta"]
    out["parallel_vol"] = out["vega_sqrt_v0"] + out["d_sqrt_theta"]
    out["rho_b"] = out["rho_r"] + out["epsilon"]
    out["euler_lhs"] = -T * out["theta_t"]
    out["euler_rhs"] = (r * out["rho_r"] + q * out["epsilon"] + kappa * out["dkappa"] + theta * out["dtheta"]
                        + xi * out["dxi"] + v0 * out["dv0"])
    return out


def time_scaled_params(c, kappa, theta, xi, rho, v0) -> dict:
    """(κ/c, θ/c, ξ/c, ρ, v0/c): with (cτ, r/c, q/c) the price is unchanged."""
    return {"kappa": kappa / c, "theta": theta / c, "xi": xi / c, "rho": rho, "v0": v0 / c}


def time_scaled_price(c, S, K, T, r, q, kappa, theta, xi, rho, v0, right="call"):
    """V(cτ, r/c, q/c; κ/c, θ/c, ξ/c, ρ, v0/c) by GL with U·√c and 1200 panels (g2_vega.py)."""
    p = time_scaled_params(c, kappa, theta, xi, rho, v0)
    return heston_price_gl(S, K, c * T, r / c, q / c, right, **p, U=400.0 * math.sqrt(c), n_panels=1200)


# --------------------------------------------------------------------------------------------- #
# Forde-Jacquier (MS-02, HE-G7)
# --------------------------------------------------------------------------------------------- #
def fj_lambda(p, kappa, theta, xi, rho):
    """Λ(p) = (κθ/ξ²)(κ − ρξp − √((κ − ρξp)² − ξ²(p² − p)))."""
    a = kappa - rho * xi * p
    return kappa * theta / xi**2 * (a - np.sqrt(a * a - xi**2 * (p * p - p)))


def fj_sigma_inf(kappa, theta, xi, rho) -> float:
    """σ∞ = √(4κθ/(a + √(a² + ξ²(1 − ρ²)))), a = 2κ − ρξ; NaN when κ − ρξ ≤ 0."""
    if not kappa - rho * xi > 0:
        return float("nan")
    a = 2.0 * kappa - rho * xi
    return math.sqrt(4.0 * kappa * theta / (a + math.sqrt(a * a + xi * xi * (1.0 - rho * rho))))


def fj_sigma_inf_by_min(kappa, theta, xi, rho) -> tuple[float, float]:
    """(√(−8 min_{p∈[0,1]} Λ(p)), p*) by bounded ``minimize_scalar`` (xatol 1e-13)."""
    res = minimize_scalar(lambda p: float(fj_lambda(p, kappa, theta, xi, rho)), bounds=(0.0, 1.0),
                          method="bounded", options={"xatol": 1e-13})
    return math.sqrt(-8.0 * res.fun), float(res.x)


def atm_iv(T, kappa, theta, xi, rho, v0, S: float = 100.0) -> float:
    """Forward-ATM implied vol (S = K, r = q = 0) of the Heston call by ``heston_call_quad`` + brentq."""
    c = heston_call_quad(S, S, T, 0.0, 0.0, kappa, theta, xi, rho, v0)
    return implied_vol(c, S, S, T, 0.0, 0.0)


def fj_extrapolate(Ts, ivs, t_min: float = 10.0) -> float:
    """√c0 of the least-squares fit IV² ≈ c0 + c1/T + c2/T² over T ≥ t_min (g1_selfcheck_fj.py)."""
    Ts, ivs = np.asarray(Ts, dtype=float), np.asarray(ivs, dtype=float)
    sel = Ts >= t_min
    x, y = 1.0 / Ts[sel], ivs[sel] ** 2
    A = np.vstack([np.ones_like(x), x, x * x]).T
    return math.sqrt(np.linalg.lstsq(A, y, rcond=None)[0][0])


def fj_loglog_slope(Ts, ivs, sigma_inf, t_min: float = 30.0) -> float:
    """Least-squares slope of ln|IV − σ∞| on ln T over T ≥ t_min (critic r3_fj.py)."""
    Ts, ivs = np.asarray(Ts, dtype=float), np.asarray(ivs, dtype=float)
    sel = Ts >= t_min
    return float(np.polyfit(np.log(Ts[sel]), np.log(np.abs(ivs[sel] - sigma_inf)), 1)[0])


# --------------------------------------------------------------------------------------------- #
# CIR moments of the integrated variance (HE-G9)
# --------------------------------------------------------------------------------------------- #
def int_var_var(kappa, theta, xi, v0, T) -> float:
    """Var(∫_0^T v dt), any v0 (contract §10.1; ERRATA HP-03's form at v0 = θ)."""
    e = math.exp(-kappa * T)
    om = -math.expm1(-kappa * T)
    c0 = theta * xi * xi / (2 * kappa)
    c1 = xi * xi * (v0 - theta) / kappa
    c2 = xi * xi * (theta / 2 - v0) / kappa
    return 2.0 / kappa * (c0 * (T - om / kappa) + c1 * (om / kappa - T * e) + c2 * om * om / (2 * kappa))


def _var_v(s, kappa, theta, xi, v0):
    return (v0 * xi * xi / kappa * (math.exp(-kappa * s) - math.exp(-2 * kappa * s))
            + theta * xi * xi / (2 * kappa) * math.expm1(-kappa * s) ** 2)


def int_var_var_by_integral(kappa, theta, xi, v0, T) -> float:
    """Var∫v = 2∫_0^T ∫_s^T Cov(v_s, v_t) dt ds with Cov(v_s, v_t) = e^{−κ(t−s)}Var(v_s): the inner integral
    in closed form, the outer by ``quad`` (epsabs 0, epsrel 1e-13; any IntegrationWarning raises)."""
    f = lambda s: _var_v(s, kappa, theta, xi, v0) * (-math.expm1(-kappa * (T - s))) / kappa  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        return 2.0 * quad(f, 0.0, T, epsabs=0.0, epsrel=1e-13, limit=200)[0]


def cir_laplace(s, kappa, theta, xi, v0, T) -> float:
    """L(s) = E[exp(−s ∫_0^T v dt)] (standard affine form written with e^{−γT} only); s ≥ 0 real."""
    gam = math.sqrt(kappa * kappa + 2 * xi * xi * s)
    e = math.exp(-gam * T)
    den = (gam + kappa) + (gam - kappa) * e
    B = 2.0 * s * (1.0 - e) / den
    lnA = 2 * kappa * theta / xi**2 * (math.log(2 * gam) + (kappa - gam) * T / 2 - math.log(den))
    return math.exp(lnA - B * v0)


def int_var_mean_from_laplace(kappa, theta, xi, v0, T, h: float = 1e-4) -> float:
    """−d ln L/ds at s = 0 by the one-sided 4-point stencil (L is defined for s > −κ²/(2ξ²); central
    differences around 0 are used: [−8 f(−h) + 8 f(h) + f(−2h) − f(2h)]/(12h))."""
    f = lambda s: math.log(cir_laplace(s, kappa, theta, xi, v0, T))  # noqa: E731
    if 2 * h >= kappa * kappa / (2 * xi * xi):
        raise ValueError("h too large for the Laplace transform's domain")
    return -(-8 * f(-h) + 8 * f(h) + f(-2 * h) - f(2 * h)) / (12 * h)


# --------------------------------------------------------------------------------------------- #
# Eq. 27 (HE-G12)
# --------------------------------------------------------------------------------------------- #
def p_to_q(kappa_p, theta_p, lam) -> tuple[float, float]:
    """(κ*, θ*) = (κ_P + λ, κ_P θ_P/(κ_P + λ))."""
    kq = kappa_p + lam
    return kq, kappa_p * theta_p / kq


def q_to_p(kappa_q, theta_q, lam) -> tuple[float, float]:
    """(κ_P, θ_P) = (κ* − λ, κ*θ*/(κ* − λ))."""
    kp = kappa_q - lam
    return kp, kappa_q * theta_q / kp


def parametric_vrp(kappa_p, theta_p, lam, v0, tau) -> dict:
    """E^Q[∫v], E^P[∫v] and the model VRP per year (E^Q − E^P)/τ."""
    kq, tq = p_to_q(kappa_p, theta_p, lam)
    eq = int_var_mean(kq, tq, v0, tau)
    ep = int_var_mean(kappa_p, theta_p, v0, tau)
    return {"kappa_q": kq, "theta_q": tq, "EQ_int_v": eq, "EP_int_v": ep, "vrp_per_year": (eq - ep) / tau}


# --------------------------------------------------------------------------------------------- #
# carry-overs: the original-form trap (HE-G8) and rho = 0 symmetry (SF-G8)
# --------------------------------------------------------------------------------------------- #
TRAP_SETS = ((0.5, 0.04, 1.0, -0.9, 0.04), (1.5, 0.04, 1.5, -0.7, 0.04), (2.0, 0.04, 0.4, -0.7, 0.04))


def _atm_prices_both_forms(taus, kappa, theta, xi, rho, v0, S=100.0, chunk=20):
    """S = K, r = q = 0 Lewis prices on the U 300 / 600-panel GL nodes for many τ at once, with the stable
    and with the original CF (the same algebra as ``cf_closed`` / ``cf_original``, τ-independent parts
    computed once)."""
    u, w = gl_nodes(300.0, 600)
    z = u - 0.5j
    beta = kappa - 1j * rho * xi * z
    d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
    wt = w / (u * u + 0.25)
    out = {"stable": [], "original": []}
    with np.errstate(all="ignore"):
        for i in range(0, len(taus), chunk):
            t = np.asarray(taus[i:i + chunk], dtype=float)[:, None]
            for name, dd in (("stable", -d), ("original", d)):
                bpd = beta + dd                               # beta - d (stable) or beta + d (original)
                g = bpd / (beta - dd)
                e = np.exp(dd * t)
                D = bpd / xi**2 * (1 - e) / (1 - g * e)
                C = kappa * theta / xi**2 * (bpd * t - 2.0 * np.log((1 - g * e) / (1 - g)))
                phi = np.exp(C + D * v0)
                out[name].append(S - S / math.pi * np.sum(np.real(phi) * wt, axis=1))
    return np.concatenate(out["stable"]), np.concatenate(out["original"])


def trap_statistics(kappa, theta, xi, rho, v0, taus=None) -> dict:
    """g10_trap.py: S = K = 100, r = q = 0, the same GL nodes (U 300, 600 panels) for the stable and the
    original CF on 300 τ ∈ [0.1, 15]. Returns NaN / bad counts and the continuity statistics."""
    taus = np.linspace(0.1, 15.0, 300) if taus is None else np.asarray(taus, dtype=float)
    st, og = _atm_prices_both_forms(taus, kappa, theta, xi, rho, v0)
    fin = np.isfinite(og)
    dev = np.abs(np.where(fin, og, 0.0) - st)
    bad = (~fin) | (dev > 1e-3)
    return {"n_nan": int(np.count_nonzero(~fin)), "n_bad": int(np.count_nonzero(bad)),
            "max_abs_first_diff_stable": float(np.max(np.abs(np.diff(st)))),
            "max_abs_second_diff_stable": float(np.max(np.abs(np.diff(st, 2)))),
            "stable": st, "original": og}


def rho0_symmetry(ks=(0.05, 0.1, 0.2), kappa=2.0, theta=0.01, xi=0.4, v0=0.01, T=0.5, F=100.0) -> dict:
    """IV(±k) of the ρ = 0 Heston call at S = F, r = q = 0 (quad + brentq); HP-03 symmetry."""
    out = {}
    for k in ks:
        a = implied_vol(heston_call_quad(F, F * math.exp(k), T, 0, 0, kappa, theta, xi, 0.0, v0), F,
                        F * math.exp(k), T, 0, 0)
        b = implied_vol(heston_call_quad(F, F * math.exp(-k), T, 0, 0, kappa, theta, xi, 0.0, v0), F,
                        F * math.exp(-k), T, 0, 0)
        out[k] = (a, b)
    return out


# --------------------------------------------------------------------------------------------- #
# recalibration decomposition (RC-G1, RC-G2; ERRATA HP-14)
# --------------------------------------------------------------------------------------------- #
RC_K = (90.0, 100.0, 110.0)
RC_R, RC_Q = 0.03, 0.01
RC_M0 = (100.0, 0.5)
RC_M1 = (102.0, 0.5 - 1.0 / 365.0)
RC_P0 = (2.0, 0.04, 0.5, -0.7, 0.04)
RC_P1 = (2.3, 0.04, 0.5, -0.65, 0.045)


def _rc_price(S, T, p, K=RC_K, r=RC_R, q=RC_Q):
    return heston_call_gl(S, np.asarray(K, dtype=float), T, r, q, *p)


def _rc_delta(S, T, p, K=RC_K, r=RC_R, q=RC_Q, h=1e-2):
    """∂V/∂S by the 4-point central stencil [8(V(S+h) − V(S−h)) − (V(S+2h) − V(S−2h))]/(12h), h 1e-2:
    truncation O(h⁴) and roundoff both ≈ 1e-11 (the reader's 2-point h 1e-3 has ≈ 5e-11 roundoff, which the
    order-gap differences amplify)."""
    V = lambda x: _rc_price(x, T, p, K, r, q)  # noqa: E731
    return (8.0 * (V(S + h) - V(S - h)) - (V(S + 2 * h) - V(S - 2 * h))) / (12.0 * h)


def recal_values(m0=RC_M0, m1=RC_M1, p0=RC_P0, p1=RC_P1, K=RC_K, r=RC_R, q=RC_Q, greek="price") -> dict:
    """G(m, p) at the four corners; m = (S, τ), p = (κ, θ, ξ, ρ, v0); greek "price" or "delta" (4-point FD, h 1e-2)."""
    G = _rc_price if greek == "price" else _rc_delta
    if greek not in ("price", "delta"):
        raise ValueError("greek must be 'price' or 'delta'")
    return {(a, b): G(m[0], m[1], p, K, r, q) for a, m in (("m0", m0), ("m1", m1))
            for b, p in (("p0", p0), ("p1", p1))}


def recal_decomposition(V: Mapping) -> dict:
    """Market-first, calibration-first, Shapley and the order gap from the four corners."""
    a, b, c, d = V[("m0", "p0")], V[("m1", "p0")], V[("m0", "p1")], V[("m1", "p1")]
    return {"total": d - a,
            "market_first": {"market": b - a, "calibration": d - b},
            "calibration_first": {"calibration": c - a, "market": d - c},
            "shapley": {"market": 0.5 * ((b - a) + (d - c)), "calibration": 0.5 * ((d - b) + (c - a))},
            "order_gap": (b - a) - (d - c)}


def order_gap_ladder(greek="price", steps=((0.5, 1e-3), (0.25, 5e-4), (0.125, 2.5e-4)), S0=100.0,
                     base=RC_P0, T=RC_M0[1]) -> list[dict]:
    """g3_recal.py: (ΔS, Δv0) moves from (S0, p0); order gap vs −∂²G/∂S∂v0·ΔS·Δv0. The mixed derivative uses
    central steps (h_S, h_v0) = (5e-2, 5e-4) (the reader's (1e-2, 1e-4) amplifies the GL roundoff of the FD
    delta to ~3e-3 relative at K 90; these steps are stable to ~1e-4, measured)."""
    if greek not in ("price", "delta"):
        raise ValueError("greek must be 'price' or 'delta'")
    G = _rc_price if greek == "price" else _rc_delta
    v0 = base[4]

    def at(S, dv):
        p = (*base[:4], v0 + dv)
        return G(S, T, p)

    h, k = 5e-2, 5e-4
    mix = (at(S0 + h, k) - at(S0 - h, k) - at(S0 + h, -k) + at(S0 - h, -k)) / (4 * h * k)
    out = []
    for dS, dv in steps:
        gap = (at(S0 + dS, 0.0) - at(S0, 0.0)) - (at(S0 + dS, dv) - at(S0, dv))
        pred = -mix * dS * dv
        out.append({"dS": dS, "dv0": dv, "gap": gap, "predicted": pred, "rel_err": np.abs(gap / pred - 1.0)})
    return out


def taylor_ladder(scales=(1.0, 0.5, 0.25), dp_full=(0.3, 0.0, 0.0, 0.05, 0.005), m=RC_M1, p0=RC_P0,
                  h: float = 1e-5) -> dict:
    """g11_calib_taylor.py: ∂G/∂p at (m1, p0) by central differences (h 1e-5), the calibration component
    G(m1, p0 + sΔp) − G(m1, p0), its Taylor explanation Σ ∂G/∂p·sΔp, the residual and the residual ratios."""
    p0a = np.asarray(p0, dtype=float)
    dpa = np.asarray(dp_full, dtype=float)
    V = lambda p: _rc_price(m[0], m[1], tuple(p))  # noqa: E731
    g = []
    for i in range(5):
        e = np.zeros(5)
        e[i] = h
        g.append((V(p0a + e) - V(p0a - e)) / (2 * h))
    g = np.array(g)
    rows = []
    for s in scales:
        dp = s * dpa
        calib = V(p0a + dp) - V(p0a)
        taylor = g.T @ dp
        rows.append({"scale": s, "calibration": calib, "taylor": taylor, "residual": calib - taylor,
                     "abs_terms": np.abs(g * dp[:, None]).sum(axis=0)})
    ratios = [rows[i]["residual"] / rows[i + 1]["residual"] for i in range(len(rows) - 1)]
    return {"derivatives": {n: g[i] for i, n in enumerate(PARAM_NAMES)}, "rows": rows, "ratios": ratios}


# --------------------------------------------------------------------------------------------- #
# Monte Carlo reference loop (HE8, HE9; ERRATA HP-32)
# --------------------------------------------------------------------------------------------- #
def spawn_children(seed, n: int = 2) -> list[np.random.Generator]:
    """``np.random.default_rng(seed).spawn(n)`` (``make_rng(int)`` is ``default_rng(int)``); children 0, 1
    carry the run (Z_v, Z_⊥), children 2, 3 the coupled step-bias pair. ``spawn(2)`` twice equals
    ``spawn(4)`` once."""
    gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    return gen.spawn(n)


def draw_normals(child: np.random.Generator, n_paths: int, n_steps: int, batch_size: int | None = None):
    """(n_paths, n_steps) standard normals drawn row-major in batches of ``batch_size`` rows (the same array
    for any batch size)."""
    b = n_paths if batch_size is None else int(batch_size)
    parts, done = [], 0
    while done < n_paths:
        m = min(b, n_paths - done)
        parts.append(child.standard_normal((m, n_steps)))
        done += m
    return np.concatenate(parts, axis=0)


def coarse_normals(z_fine):
    """Z_c,k = (Z_2k + Z_2k+1)/√2: the n-step normals of the Brownian path behind a 2n-step run."""
    z = np.asarray(z_fine, dtype=float)
    if z.shape[-1] % 2:
        raise ValueError("the fine run needs an even number of steps")
    return (z[..., 0::2] + z[..., 1::2]) / math.sqrt(2.0)


def euler_loop(kappa, theta, xi, rho, v0, S0, T, mu, zv, zperp, *, store_full: bool = False) -> dict:
    """Full-truncation Euler (HE8) on given normals (n_paths, n_steps): drift μ in ln S (μ = r − q under Q),
    returns S_T, v_T, int_v = Σ v⁺ dt, int_sqrt_v_dWv = Σ √(v⁺dt) Z_v (and full paths on request)."""
    zv = np.asarray(zv, dtype=float)
    zperp = np.asarray(zperp, dtype=float)
    M, N = zv.shape
    dt = T / N
    x = np.full(M, math.log(S0))
    v = np.full(M, float(v0))
    iv = np.zeros(M)
    iw = np.zeros(M)
    c = math.sqrt(1.0 - rho * rho)
    if store_full:
        Sp, vp_ = np.empty((M, N + 1)), np.empty((M, N + 1))
        Sp[:, 0], vp_[:, 0] = S0, v0
    for k in range(N):
        vp = np.maximum(v, 0.0)
        a = np.sqrt(vp * dt)
        zs = rho * zv[:, k] + c * zperp[:, k]
        x = x + (mu - 0.5 * vp) * dt + a * zs
        iv = iv + vp * dt
        iw = iw + a * zv[:, k]
        v = v + kappa * (theta - vp) * dt + xi * a * zv[:, k]
        if store_full:
            Sp[:, k + 1], vp_[:, k + 1] = np.exp(x), v
    out = {"S_T": np.exp(x), "v_T": v, "int_v": iv, "int_sqrt_v_dWv": iw}
    if store_full:
        out["S"], out["v"] = Sp, vp_
    return out


def _bs_paths(Seff, K, T, r, q, sig, right):
    sig = np.maximum(sig, 1e-300)
    sd = sig * math.sqrt(T)
    d1 = (np.log(Seff / K) + (r - q) * T) / sd + 0.5 * sd
    c = Seff * math.exp(-q * T) * ndtr(d1) - K * math.exp(-r * T) * ndtr(d1 - sd)
    return c if right == "call" else c - Seff * math.exp(-q * T) + K * math.exp(-r * T)


def mc_estimators(paths: Mapping, S0, K, T, r, q, rho, right="call") -> dict:
    """Per-path samples of the four HE9 estimators at one strike K, with the in-sample βs:
    plain e^{−rT}payoff; cv_terminal with control e^{−rT}S_T (mean S0 e^{−qT}); conditional BS(S_eff, σ_eff)
    of the requested right; conditional_cv with control S_eff − S0."""
    _right(right)
    ST, Iv, Iw = paths["S_T"], paths["int_v"], paths["int_sqrt_v_dWv"]
    disc = math.exp(-r * T)
    pay = disc * (np.maximum(ST - K, 0.0) if right == "call" else np.maximum(K - ST, 0.0))
    X = disc * ST
    cX = np.cov(pay, X)
    b1 = cX[0, 1] / cX[1, 1]
    cvt = pay - b1 * (X - S0 * math.exp(-q * T))
    Seff = S0 * np.exp(rho * Iw - 0.5 * rho * rho * Iv)
    sig = np.sqrt((1.0 - rho * rho) * Iv / T)
    cond = _bs_paths(Seff, K, T, r, q, sig, right)
    c2 = np.cov(cond, Seff)
    b2 = c2[0, 1] / c2[1, 1]
    ccv = cond - b2 * (Seff - S0)
    return {"plain": pay, "cv_terminal": cvt, "conditional": cond, "conditional_cv": ccv,
            "beta_cv_terminal": float(b1), "beta_conditional_cv": float(b2), "S_eff": Seff}


def mc_price(samples) -> tuple[float, float]:
    """(mean, standard error with ddof 1)."""
    s = np.asarray(samples, dtype=float)
    return float(s.mean()), float(s.std(ddof=1) / math.sqrt(s.size))


def step_bias_pair(kappa, theta, xi, rho, v0, S0, K, T, r, q, *, n_steps, n_paths, seed,
                   estimator="conditional_cv", right="call", batch_size=None) -> dict:
    """HE9 Brownian-coupled pair on children 2, 3 of ``default_rng(seed).spawn(4)``: a fine run at 2n steps
    and an n-step run on the summed fine normals. Returns P_n, P_2n, d = P_n − P_2n with its paired SE
    (per-path difference of the estimator samples, each leg with its own in-sample β)."""
    if estimator not in MC_ESTIMATORS:
        raise ValueError(f"estimator must be one of {MC_ESTIMATORS}")
    ch = spawn_children(seed, 4)
    zv = draw_normals(ch[2], n_paths, 2 * n_steps, batch_size)
    zp = draw_normals(ch[3], n_paths, 2 * n_steps, batch_size)
    fine = euler_loop(kappa, theta, xi, rho, v0, S0, T, r - q, zv, zp)
    coarse = euler_loop(kappa, theta, xi, rho, v0, S0, T, r - q, coarse_normals(zv), coarse_normals(zp))
    yf = mc_estimators(fine, S0, K, T, r, q, rho, right)[estimator]
    yc = mc_estimators(coarse, S0, K, T, r, q, rho, right)[estimator]
    pn, se_n = mc_price(yc)
    p2n, se_2n = mc_price(yf)
    d, se_d = mc_price(yc - yf)
    return {"P_n": pn, "se_n": se_n, "P_2n": p2n, "se_2n": se_2n, "d": d, "se_d": se_d,
            "se_independent": math.sqrt(se_n**2 + se_2n**2)}


def quote_grid(S, r, q, taus, z, width: float = 0.2) -> list[tuple[float, np.ndarray]]:
    """Per τ the strikes K = F·exp(z·width·√τ), F = S e^{(r−q)τ} (the FT-G2 / g4_lib design)."""
    return [(float(t), S * math.exp((r - q) * t) * np.exp(np.asarray(z, dtype=float) * width * math.sqrt(t)))
            for t in taus]


# --------------------------------------------------------------------------------------------- #
# golden index (contract Appendix A: HE-G1 … HE-G12, RC-G1, RC-G2, SF-G8)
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
    computed once with this module; MC entries and reader / dlab measurements are under "documentation"),
    provenance ``label``, ``errata`` ids, contract section ``where`` and ``note``."""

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


G5_POINT = {"S": 100.0, "K": (80.0, 100.0, 120.0), "T": 0.75, "r": 0.04, "q": 0.015,
            "kappa": 2.0, "theta": 0.04, "xi": 0.5, "rho": -0.7, "v0": 0.03}
G4_POINT = {"S": 100.0, "K": 110.0, "T": 1.0, "r": 0.03, "q": 0.0, "kappa": 1.5, "theta": 0.05, "v0": 0.03,
            "rho_for_dxi": -0.6}
G7_SETS = {"ms02": (2.0, 0.04, 0.4, -0.7, 0.04), "feller_violating": (1.5, 0.06, 0.8, -0.5, 0.03),
           "small_xi": (2.0, 0.04, 0.1, 0.0, 0.04)}
G7_T = (1.0, 5.0, 10.0, 30.0, 60.0, 120.0)
G9_SET = {"kappa": 2.0, "theta": 0.04, "xi": 0.4, "v0": 0.04, "T": 1.0}
G10_SETS = {"feller_boundary": (2.0, 0.04, 0.4, -0.7, 0.04), "feller_violated": (1.0, 0.04, 0.8, -0.7, 0.04)}
G10_MKT = {"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.03, "q": 0.0}
G2_SCALES = (0.25, 3.0, 4.0, 12.0)


def _g5():
    p = G5_POINT
    K = np.asarray(p["K"])
    args = (p["S"], K, p["T"], p["r"], p["q"], p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"])
    return args


def _rc_HE_G2() -> dict:
    S, K, T, r, q, *par = _g5()
    base = heston_call_gl(S, K, T, r, q, *par)
    scaled = {c: _t(time_scaled_price(c, S, K, T, r, q, *par)) for c in G2_SCALES}
    return {"V": _t(base), "V_time_scaled": scaled, "minus_tau_V": _t(-T * base)}


def _rc_HE_G4() -> dict:
    p = G4_POINT
    cf = xi0_closed_forms(p["S"], p["K"], p["T"], p["r"], p["q"], p["kappa"], p["theta"], p["v0"])
    args = (p["S"], p["K"], p["T"], p["r"], p["q"], p["kappa"], p["theta"], p["rho_for_dxi"], p["v0"])
    return {**cf, "dxi_at_zero": dxi_at_zero(*args), "dxi_first_order": dxi_at_zero_first_order(*args)}


def _rc_HE_G5() -> dict:
    S, K, T, r, q, *par = _g5()
    fd = fd_sensitivities(S, K, T, r, q, *par)
    dv0_a, dth_a = lewis_dv0_dtheta(S, K, T, r, q, *par)
    keys = ("price", "dv0", "dtheta", "dxi", "drho", "dkappa", "rho_r", "epsilon", "theta_t", "vega_sqrt_v0",
            "parallel_var", "parallel_vol", "d_sqrt_theta", "rho_b", "euler_lhs", "euler_rhs")
    return {**{k: _t(fd[k]) for k in keys}, "dv0_analytic": _t(dv0_a), "dtheta_analytic": _t(dth_a)}


def _rc_HE_G6() -> dict:
    S, K, T, r, q, *par = _g5()
    c = heston_call_gl(S, K, T, r, q, *par)
    iv = [implied_vol(ci, S, ki, T, r, q) for ci, ki in zip(c, K)]
    return {"model_iv": _t(iv), "bs_vega_at_model_iv": _t([bs_vega(S, ki, T, r, q, s) for ki, s in zip(K, iv)])}


def _rc_HE_G7() -> dict:
    out = {}
    for name, (k, th, xi, rho, v0) in G7_SETS.items():
        s = fj_sigma_inf(k, th, xi, rho)
        smin, pstar = fj_sigma_inf_by_min(k, th, xi, rho)
        ivs = [atm_iv(T, k, th, xi, rho, v0) for T in G7_T]
        out[name] = {"sigma_inf": s, "sigma_inf_by_min": smin, "p_star": pstar, "atm_iv": _t(ivs),
                     "extrapolated": fj_extrapolate(G7_T, ivs), "loglog_slope_30_120": fj_loglog_slope(
                         G7_T, ivs, s)}
    return out


TRAP_NAMES = ("kappa0.5_xi1_rho-0.9", "kappa1.5_xi1.5_rho-0.7", "kappa2_xi0.4_rho-0.7")


def _rc_HE_G8() -> dict:
    """Slow (about 10 s per set on a loaded laptop): the 300-τ negative control on the three stress sets."""
    out = {}
    for name, p in zip(TRAP_NAMES, TRAP_SETS):
        st = trap_statistics(*p)
        out[name] = {**{k: st[k] for k in ("n_nan", "n_bad", "max_abs_first_diff_stable",
                                           "max_abs_second_diff_stable")},
                     "nan_index": tuple(int(i) for i in np.flatnonzero(~np.isfinite(st["original"])))}
    return out


def _rc_HE_G9() -> dict:
    s = G9_SET
    return {"E_int_v": int_var_mean(s["kappa"], s["theta"], s["v0"], s["T"]),
            "Var_int_v": int_var_var(s["kappa"], s["theta"], s["xi"], s["v0"], s["T"]),
            "Var_int_v_by_integral": int_var_var_by_integral(s["kappa"], s["theta"], s["xi"], s["v0"], s["T"])}


def _rc_HE_G10() -> dict:
    m = G10_MKT
    return {name: float(heston_call_gl(m["S"], np.array([m["K"]]), m["T"], m["r"], m["q"], *p)[0])
            for name, p in G10_SETS.items()}


def _rc_HE_G12() -> dict:
    kq, tq = p_to_q(3.0, 0.03, -1.0)
    return {"kappa_q": kq, "theta_q": tq, **{k: v for k, v in parametric_vrp(3.0, 0.03, -1.0, 0.04, 1.0).items()
                                             if k not in ("kappa_q", "theta_q")}}


def _rc_RC_G1() -> dict:
    out = {}
    for greek in ("price", "delta"):
        V = recal_values(greek=greek)
        dec = recal_decomposition(V)
        out[greek] = {"V": {f"{a},{b}": _t(v) for (a, b), v in V.items()},
                      "total": _t(dec["total"]),
                      "market_first": {k: _t(v) for k, v in dec["market_first"].items()},
                      "calibration_first": {k: _t(v) for k, v in dec["calibration_first"].items()},
                      "shapley": {k: _t(v) for k, v in dec["shapley"].items()},
                      "order_gap": _t(dec["order_gap"])}
    return out


def _rc_RC_G2() -> dict:
    tl = taylor_ladder()
    out = {"derivatives_m1_p0": {k: _t(v) for k, v in tl["derivatives"].items()},
           "taylor_rows": [{"scale": r["scale"], "calibration": _t(r["calibration"]), "taylor": _t(r["taylor"]),
                            "residual": _t(r["residual"]), "abs_terms": _t(r["abs_terms"])} for r in tl["rows"]],
           "residual_ratios": [_t(x) for x in tl["ratios"]]}
    for greek in ("price", "delta"):
        out[f"order_gap_{greek}"] = [{"dS": r["dS"], "dv0": r["dv0"], "gap": _t(r["gap"]),
                                      "predicted": _t(r["predicted"]), "rel_err": _t(r["rel_err"])}
                                     for r in order_gap_ladder(greek)]
    return out


def _rc_SF_G8() -> dict:
    return {str(k): {"iv_plus": a, "iv_minus": b} for k, (a, b) in rho0_symmetry().items()}


_RECOMPUTE = {"HE-G2": _rc_HE_G2, "HE-G4": _rc_HE_G4, "HE-G5": _rc_HE_G5, "HE-G6": _rc_HE_G6,
              "HE-G7": _rc_HE_G7, "HE-G8": _rc_HE_G8, "HE-G9": _rc_HE_G9, "HE-G10": _rc_HE_G10,
              "HE-G12": _rc_HE_G12, "RC-G1": _rc_RC_G1, "RC-G2": _rc_RC_G2, "SF-G8": _rc_SF_G8}
#: ids whose deterministic values ``recompute_golden`` regenerates (HE-G1, HE-G3, HE-G11 are documentation)
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute the deterministic part of ``GOLDENS[gid].values`` (everything except "documentation")."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no deterministic values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
_STORED: dict[str, dict] = {'HE-G2': {'V': (22.208227021560404, 6.832826904605156, 0.43936398269046606),
           'V_time_scaled': {0.25: (22.208227021560404, 6.832826904605099, 0.4393639826903808),
                             3.0: (22.20822702156042, 6.8328269046051275, 0.43936398269045185),
                             4.0: (22.20822702156042, 6.832826904605142, 0.43936398269046606),
                             12.0: (22.208227021560404, 6.832826904605156, 0.43936398269046606)},
           'minus_tau_V': (-16.656170266170303, -5.124620178453867, -0.32952298701784954)},
 'HE-G4': {'price': 5.258500920139045,
           'vbar': 0.03964173546864573,
           'sigma_bar': 0.1991023241166354,
           'w0': 0.5179132265677134,
           'dv0': 50.550536867020156,
           'dtheta': 47.053722444961394,
           'parallel_var': 97.60425931198155,
           'vega_sqrt_v0': 17.511219640712515,
           'd_sqrt_theta': 21.043064396268257,
           'parallel_vol': 38.554284036980775,
           'dkappa': 0.38362777140758464,
           'drho': 0.0,
           'dxi_at_zero': -1.5266606223865051,
           'dxi_first_order': -1.5266603033639108},
 'HE-G5': {'price': (22.208227021560404, 6.832826904605156, 0.43936398269046606),
           'dv0': (17.325618092911554, 44.62131987281736, 16.342367911192923),
           'dtheta': (13.872775852519224, 45.4569472040589, 18.31474414046852),
           'dxi': (0.6735584982209275, -1.57528167790133, -0.922526411528679),
           'drho': (-0.5533417997583001, 0.1569731345796299, 1.5910523543993802),
           'dkappa': (-0.031706261438557704, 0.2921128078980928, 0.14668482322122145),
           'rho_r': (52.948703545041546, 44.828644336547534, 7.105613559588163),
           'epsilon': (-69.60487381064695, -49.953264519331235, -7.435136548394893),
           'theta_t': (-3.2292284515733622, -5.329798742792491, -1.6368863249738295),
           'vega_sqrt_v0': (6.001770161891482, 15.4572786241005, 5.661162307633882),
           'parallel_var': (31.19839394543078, 90.07826707687626, 34.65711205166144),
           'parallel_vol': (11.550880502899172, 33.64005750572406, 12.98705996382129),
           'd_sqrt_theta': (5.54911034100769, 18.18277888162356, 7.325897656187408),
           'rho_b': (-16.656170265605404, -5.124620182783701, -0.3295229888067297),
           'euler_lhs': (2.4219213386800216, 3.997349057094368, 1.227664743730372),
           'euler_rhs': (2.4219213377634214, 3.997349066864331, 1.227664737790235),
           'dv0_analytic': (17.325618097756273, 44.621319805242834, 16.342367987247485),
           'dtheta_analytic': (13.872775870720199, 45.456947065156335, 18.31474430259542)},
 'HE-G6': {'model_iv': (0.2310539304343997, 0.17356642916358772, 0.13347027753491889),
           'bs_vega_at_model_iv': (14.505142230570911, 33.48713599883823, 13.598739677142174)},
 'HE-G7': {'ms02': {'sigma_inf': 0.19323984797364072,
                    'sigma_inf_by_min': 0.19323984797363944,
                    'p_star': 0.4836629655182175,
                    'atm_iv': (0.18612844905354634,
                               0.18881563225837575,
                               0.19065222676457924,
                               0.19227997927252155,
                               0.19274679734681244,
                               0.19298997201905704),
                    'extrapolated': 0.19323830079524126,
                    'loglog_slope_30_120': -0.9708124985051787},
           'feller_violating': {'sigma_inf': 0.22891643876013112,
                                'sigma_inf_by_min': 0.2289164387601312,
                                'p_star': 0.47088738425438614,
                                'atm_iv': (0.17545920701408133,
                                           0.20568278441933296,
                                           0.21507929930351613,
                                           0.2235628166368174,
                                           0.2261194894123394,
                                           0.22748496373743726),
                                'extrapolated': 0.22886964204180488,
                                'loglog_slope_30_120': -0.9515064074095779},
           'small_xi': {'sigma_inf': 0.19998437927088805,
                        'sigma_inf_by_min': 0.19998437927093282,
                        'p_star': 0.5000000707141785,
                        'atm_iv': (0.19940374104801814,
                                   0.1997227981541322,
                                   0.19984154495812537,
                                   0.19993406274856607,
                                   0.19995888128110106,
                                   0.19997154523170105),
                        'extrapolated': 0.19998437672866576,
                        'loglog_slope_30_120': -0.9855284594493208}},
 'HE-G8': {'kappa0.5_xi1_rho-0.9': {'n_nan': 193,
                                    'n_bad': 280,
                                    'max_abs_first_diff_stable': 0.34331726991914024,
                                    'max_abs_second_diff_stable': 0.1011579461878398,
                                    'nan_index': (107,
                                                  108,
                                                  109,
                                                  110,
                                                  111,
                                                  112,
                                                  113,
                                                  114,
                                                  115,
                                                  116,
                                                  117,
                                                  118,
                                                  119,
                                                  120,
                                                  121,
                                                  122,
                                                  123,
                                                  124,
                                                  125,
                                                  126,
                                                  127,
                                                  128,
                                                  129,
                                                  130,
                                                  131,
                                                  132,
                                                  133,
                                                  134,
                                                  135,
                                                  136,
                                                  137,
                                                  138,
                                                  139,
                                                  140,
                                                  141,
                                                  142,
                                                  143,
                                                  144,
                                                  145,
                                                  146,
                                                  147,
                                                  148,
                                                  149,
                                                  150,
                                                  151,
                                                  152,
                                                  153,
                                                  154,
                                                  155,
                                                  156,
                                                  157,
                                                  158,
                                                  159,
                                                  160,
                                                  161,
                                                  162,
                                                  163,
                                                  164,
                                                  165,
                                                  166,
                                                  167,
                                                  168,
                                                  169,
                                                  170,
                                                  171,
                                                  172,
                                                  173,
                                                  174,
                                                  175,
                                                  176,
                                                  177,
                                                  178,
                                                  179,
                                                  180,
                                                  181,
                                                  182,
                                                  183,
                                                  184,
                                                  185,
                                                  186,
                                                  187,
                                                  188,
                                                  189,
                                                  190,
                                                  191,
                                                  192,
                                                  193,
                                                  194,
                                                  195,
                                                  196,
                                                  197,
                                                  198,
                                                  199,
                                                  200,
                                                  201,
                                                  202,
                                                  203,
                                                  204,
                                                  205,
                                                  206,
                                                  207,
                                                  208,
                                                  209,
                                                  210,
                                                  211,
                                                  212,
                                                  213,
                                                  214,
                                                  215,
                                                  216,
                                                  217,
                                                  218,
                                                  219,
                                                  220,
                                                  221,
                                                  222,
                                                  223,
                                                  224,
                                                  225,
                                                  226,
                                                  227,
                                                  228,
                                                  229,
                                                  230,
                                                  231,
                                                  232,
                                                  233,
                                                  234,
                                                  235,
                                                  236,
                                                  237,
                                                  238,
                                                  239,
                                                  240,
                                                  241,
                                                  242,
                                                  243,
                                                  244,
                                                  245,
                                                  246,
                                                  247,
                                                  248,
                                                  249,
                                                  250,
                                                  251,
                                                  252,
                                                  253,
                                                  254,
                                                  255,
                                                  256,
                                                  257,
                                                  258,
                                                  259,
                                                  260,
                                                  261,
                                                  262,
                                                  263,
                                                  264,
                                                  265,
                                                  266,
                                                  267,
                                                  268,
                                                  269,
                                                  270,
                                                  271,
                                                  272,
                                                  273,
                                                  274,
                                                  275,
                                                  276,
                                                  277,
                                                  278,
                                                  279,
                                                  280,
                                                  281,
                                                  282,
                                                  283,
                                                  284,
                                                  285,
                                                  286,
                                                  287,
                                                  288,
                                                  289,
                                                  290,
                                                  291,
                                                  292,
                                                  293,
                                                  294,
                                                  295,
                                                  296,
                                                  297,
                                                  298,
                                                  299)},
           'kappa1.5_xi1.5_rho-0.7': {'n_nan': 258,
                                      'n_bad': 277,
                                      'max_abs_first_diff_stable': 0.2952621096564485,
                                      'max_abs_second_diff_stable': 0.062099704481212825,
                                      'nan_index': (42,
                                                    43,
                                                    44,
                                                    45,
                                                    46,
                                                    47,
                                                    48,
                                                    49,
                                                    50,
                                                    51,
                                                    52,
                                                    53,
                                                    54,
                                                    55,
                                                    56,
                                                    57,
                                                    58,
                                                    59,
                                                    60,
                                                    61,
                                                    62,
                                                    63,
                                                    64,
                                                    65,
                                                    66,
                                                    67,
                                                    68,
                                                    69,
                                                    70,
                                                    71,
                                                    72,
                                                    73,
                                                    74,
                                                    75,
                                                    76,
                                                    77,
                                                    78,
                                                    79,
                                                    80,
                                                    81,
                                                    82,
                                                    83,
                                                    84,
                                                    85,
                                                    86,
                                                    87,
                                                    88,
                                                    89,
                                                    90,
                                                    91,
                                                    92,
                                                    93,
                                                    94,
                                                    95,
                                                    96,
                                                    97,
                                                    98,
                                                    99,
                                                    100,
                                                    101,
                                                    102,
                                                    103,
                                                    104,
                                                    105,
                                                    106,
                                                    107,
                                                    108,
                                                    109,
                                                    110,
                                                    111,
                                                    112,
                                                    113,
                                                    114,
                                                    115,
                                                    116,
                                                    117,
                                                    118,
                                                    119,
                                                    120,
                                                    121,
                                                    122,
                                                    123,
                                                    124,
                                                    125,
                                                    126,
                                                    127,
                                                    128,
                                                    129,
                                                    130,
                                                    131,
                                                    132,
                                                    133,
                                                    134,
                                                    135,
                                                    136,
                                                    137,
                                                    138,
                                                    139,
                                                    140,
                                                    141,
                                                    142,
                                                    143,
                                                    144,
                                                    145,
                                                    146,
                                                    147,
                                                    148,
                                                    149,
                                                    150,
                                                    151,
                                                    152,
                                                    153,
                                                    154,
                                                    155,
                                                    156,
                                                    157,
                                                    158,
                                                    159,
                                                    160,
                                                    161,
                                                    162,
                                                    163,
                                                    164,
                                                    165,
                                                    166,
                                                    167,
                                                    168,
                                                    169,
                                                    170,
                                                    171,
                                                    172,
                                                    173,
                                                    174,
                                                    175,
                                                    176,
                                                    177,
                                                    178,
                                                    179,
                                                    180,
                                                    181,
                                                    182,
                                                    183,
                                                    184,
                                                    185,
                                                    186,
                                                    187,
                                                    188,
                                                    189,
                                                    190,
                                                    191,
                                                    192,
                                                    193,
                                                    194,
                                                    195,
                                                    196,
                                                    197,
                                                    198,
                                                    199,
                                                    200,
                                                    201,
                                                    202,
                                                    203,
                                                    204,
                                                    205,
                                                    206,
                                                    207,
                                                    208,
                                                    209,
                                                    210,
                                                    211,
                                                    212,
                                                    213,
                                                    214,
                                                    215,
                                                    216,
                                                    217,
                                                    218,
                                                    219,
                                                    220,
                                                    221,
                                                    222,
                                                    223,
                                                    224,
                                                    225,
                                                    226,
                                                    227,
                                                    228,
                                                    229,
                                                    230,
                                                    231,
                                                    232,
                                                    233,
                                                    234,
                                                    235,
                                                    236,
                                                    237,
                                                    238,
                                                    239,
                                                    240,
                                                    241,
                                                    242,
                                                    243,
                                                    244,
                                                    245,
                                                    246,
                                                    247,
                                                    248,
                                                    249,
                                                    250,
                                                    251,
                                                    252,
                                                    253,
                                                    254,
                                                    255,
                                                    256,
                                                    257,
                                                    258,
                                                    259,
                                                    260,
                                                    261,
                                                    262,
                                                    263,
                                                    264,
                                                    265,
                                                    266,
                                                    267,
                                                    268,
                                                    269,
                                                    270,
                                                    271,
                                                    272,
                                                    273,
                                                    274,
                                                    275,
                                                    276,
                                                    277,
                                                    278,
                                                    279,
                                                    280,
                                                    281,
                                                    282,
                                                    283,
                                                    284,
                                                    285,
                                                    286,
                                                    287,
                                                    288,
                                                    289,
                                                    290,
                                                    291,
                                                    292,
                                                    293,
                                                    294,
                                                    295,
                                                    296,
                                                    297,
                                                    298,
                                                    299)},
           'kappa2_xi0.4_rho-0.7': {'n_nan': 137,
                                    'n_bad': 137,
                                    'max_abs_first_diff_stable': 0.5337925685829674,
                                    'max_abs_second_diff_stable': 0.09138040630624289,
                                    'nan_index': (163,
                                                  164,
                                                  165,
                                                  166,
                                                  167,
                                                  168,
                                                  169,
                                                  170,
                                                  171,
                                                  172,
                                                  173,
                                                  174,
                                                  175,
                                                  176,
                                                  177,
                                                  178,
                                                  179,
                                                  180,
                                                  181,
                                                  182,
                                                  183,
                                                  184,
                                                  185,
                                                  186,
                                                  187,
                                                  188,
                                                  189,
                                                  190,
                                                  191,
                                                  192,
                                                  193,
                                                  194,
                                                  195,
                                                  196,
                                                  197,
                                                  198,
                                                  199,
                                                  200,
                                                  201,
                                                  202,
                                                  203,
                                                  204,
                                                  205,
                                                  206,
                                                  207,
                                                  208,
                                                  209,
                                                  210,
                                                  211,
                                                  212,
                                                  213,
                                                  214,
                                                  215,
                                                  216,
                                                  217,
                                                  218,
                                                  219,
                                                  220,
                                                  221,
                                                  222,
                                                  223,
                                                  224,
                                                  225,
                                                  226,
                                                  227,
                                                  228,
                                                  229,
                                                  230,
                                                  231,
                                                  232,
                                                  233,
                                                  234,
                                                  235,
                                                  236,
                                                  237,
                                                  238,
                                                  239,
                                                  240,
                                                  241,
                                                  242,
                                                  243,
                                                  244,
                                                  245,
                                                  246,
                                                  247,
                                                  248,
                                                  249,
                                                  250,
                                                  251,
                                                  252,
                                                  253,
                                                  254,
                                                  255,
                                                  256,
                                                  257,
                                                  258,
                                                  259,
                                                  260,
                                                  261,
                                                  262,
                                                  263,
                                                  264,
                                                  265,
                                                  266,
                                                  267,
                                                  268,
                                                  269,
                                                  270,
                                                  271,
                                                  272,
                                                  273,
                                                  274,
                                                  275,
                                                  276,
                                                  277,
                                                  278,
                                                  279,
                                                  280,
                                                  281,
                                                  282,
                                                  283,
                                                  284,
                                                  285,
                                                  286,
                                                  287,
                                                  288,
                                                  289,
                                                  290,
                                                  291,
                                                  292,
                                                  293,
                                                  294,
                                                  295,
                                                  296,
                                                  297,
                                                  298,
                                                  299)}},
 'HE-G9': {'E_int_v': 0.04, 'Var_int_v': 0.0006092101976230867, 'Var_int_v_by_integral': 0.0006092101976230866},
 'HE-G10': {'feller_boundary': 9.09872449161486, 'feller_violated': 7.847602580525319},
 'HE-G12': {'kappa_q': 2.0,
            'theta_q': 0.045,
            'EQ_int_v': 0.042838338208091534,
            'EP_int_v': 0.03316737643877379,
            'vrp_per_year': 0.009670961769317747},
 'RC-G1': {'price': {'V': {'m0,p0': (12.775487646912168, 5.729386845230579, 1.4846577285828602),
                           'm0,p1': (12.87383618634992, 5.963684263932279, 1.769210147368014),
                           'm1,p0': (14.482343114540527, 7.053964903915585, 2.139687819788051),
                           'm1,p1': (14.564503276482512, 7.2632316301729105, 2.4421054503433766)},
                     'total': (1.7890156295703434, 1.5338447849423318, 0.9574477217605164),
                     'market_first': {'market': (1.7068554676283583, 1.324578058685006, 0.655030091205191),
                                      'calibration': (0.08216016194198517,
                                                      0.20926672625732579,
                                                      0.30241763055532545)},
                     'calibration_first': {'calibration': (0.09834853943775101,
                                                           0.23429741870170062,
                                                           0.2845524187851538),
                                           'market': (1.6906670901325924, 1.2995473662406312, 0.6728953029753626)},
                     'shapley': {'market': (1.6987612788804753, 1.3120627124628186, 0.6639626970902768),
                                 'calibration': (0.09025435068986809, 0.2217820724795132, 0.2934850246702396)},
                     'order_gap': (0.01618837749576585, 0.025030692444374836, -0.01786521177017164)},
           'delta': {'V': {'m0,p0': (0.8484150278643909, 0.6434531511565922, 0.2941199556899458),
                           'm0,p1': (0.8397833754937523, 0.6314535869368143, 0.3072856340574267),
                           'm1,p0': (0.8711753270130629, 0.6958986664766798, 0.37326783033921157),
                           'm1,p1': (0.8637552097339334, 0.6833194921501473, 0.37871527131171)},
                     'total': (0.015340181869542446, 0.03986634099355513, 0.0845953156217642),
                     'market_first': {'market': (0.022760299148671947, 0.052445515320087566, 0.07914787464926576),
                                      'calibration': (-0.007420117279129501,
                                                      -0.012579174326532438,
                                                      0.005447440972498441)},
                     'calibration_first': {'calibration': (-0.008631652370638676,
                                                           -0.01199956421977788,
                                                           0.013165678367480893),
                                           'market': (0.023971834240181122,
                                                      0.05186590521333301,
                                                      0.0714296372542833)},
                     'shapley': {'market': (0.023366066694426535, 0.05215571026671029, 0.07528875595177453),
                                 'calibration': (-0.008025884824884089,
                                                 -0.01228936927315516,
                                                 0.009306559669989667)},
                     'order_gap': (-0.001211535091509175, 0.0005796101067545578, 0.007718237394982452)}},
 'RC-G2': {'derivatives_m1_p0': {'kappa': (-0.04157152275752196, 0.06409507875559939, 0.17564393743896287),
                                 'theta': (13.895596126900498, 25.718568782195913, 28.178581798243837),
                                 'xi': (0.4091263484440332, -0.9906060050468567, -2.1460191177880006),
                                 'rho': (-0.56599053053219, -0.1126412080054706, 1.2994710054670122),
                                 'v0': (26.183716177285984, 42.459410844486456, 41.38991295050687)},
           'taylor_rows': [{'scale': 1.0,
                            'calibration': (0.08216016194198517, 0.20926672625732579, 0.30241763055532545),
                            'taylor': (0.09014759753256382, 0.22589351744883857, 0.3246162962575738),
                            'residual': (-0.007987435590578656, -0.01662679119151278, -0.022198665702248377),
                            'abs_terms': (0.171689564240296, 0.23715763824938563, 0.3246162962575738)},
                           {'scale': 0.5,
                            'calibration': (0.0430151922810893, 0.10864740977248744, 0.1565858084708367),
                            'taylor': (0.04507379876628191, 0.11294675872441928, 0.1623081481287869),
                            'residual': (-0.002058606485192613, -0.004299348951931847, -0.005722339657950215),
                            'abs_terms': (0.085844782120148, 0.11857881912469281, 0.1623081481287869)},
                           {'scale': 0.25,
                            'calibration': (0.022014184323296604, 0.055379718852933024, 0.07970115770268649),
                            'taylor': (0.022536899383140956, 0.05647337936220964, 0.08115407406439346),
                            'residual': (-0.0005227150598443517, -0.0010936605092766172, -0.0014529163617069685),
                            'abs_terms': (0.042922391060074, 0.05928940956234641, 0.08115407406439346)}],
           'residual_ratios': [(3.8800206100736707, 3.867281157544047, 3.879298858362439),
                               (3.9382957242624728, 3.9311549749342025, 3.938519662086595)],
           'order_gap_price': [{'dS': 0.5,
                                'dv0': 0.001,
                                'gap': (0.0006181763081087865, 0.00024818723881026017, -0.0015508004094328953),
                                'predicted': (0.0006246421013855752,
                                              0.0002217192817255409,
                                              -0.0016107188633185388),
                                'rel_err': (0.010351196729209033, 0.11937598245281666, 0.03719982130351063)},
                               {'dS': 0.25,
                                'dv0': 0.0005,
                                'gap': (0.00015535571395730585, 5.881791510375933e-05, -0.00039528332621330264),
                                'predicted': (0.0001561605253463938,
                                              5.5429820431385224e-05,
                                              -0.0004026797158296347),
                                'rel_err': (0.005153744118769565, 0.06112404200493704, 0.01836792201239479)},
                               {'dS': 0.125,
                                'dv0': 0.00025,
                                'gap': (3.893963355494634e-05, 1.4286206763358678e-05, -9.975104272541557e-05),
                                'predicted': (3.904013133659845e-05,
                                              1.3857455107846306e-05,
                                              -0.00010066992895740867),
                                'rel_err': (0.002574217304384341, 0.030940143927986163, 0.009127713126547032)}],
           'order_gap_delta': [{'dS': 0.5,
                                'dv0': 0.001,
                                'gap': (-9.323573261554863e-06, 0.0001108835359532323, 0.0001657015265740247),
                                'predicted': (-8.62623513397942e-06,
                                              0.00011787972198362695,
                                              0.00015512277803025887),
                                'rel_err': (0.08083922090514006, 0.05935020809911984, 0.06819597146269718)},
                               {'dS': 0.25,
                                'dv0': 0.0005,
                                'gap': (-2.246299265151741e-06, 2.8581824077944518e-05, 4.016856086269671e-05),
                                'predicted': (-2.156558783494855e-06,
                                              2.9469930495906738e-05,
                                              3.878069450756472e-05),
                                'rel_err': (0.04161281498269909, 0.030136020106514172, 0.03578755802996958)},
                               {'dS': 0.125,
                                'dv0': 0.00025,
                                'gap': (-5.505139454298202e-07, 7.2554942203151285e-06, 9.873205305210853e-06),
                                'predicted': (-5.391396958737138e-07, 7.367482623976684e-06, 9.69517362689118e-06),
                                'rel_err': (0.02109703596889423, 0.0152003621015816, 0.018362918001372686)}]},
 'SF-G8': {'0.05': {'iv_plus': 0.09496766522077994, 'iv_minus': 0.09496766522077904},
           '0.1': {'iv_plus': 0.1081502224824248, 'iv_minus': 0.10815022248242558},
           '0.2': {'iv_plus': 0.13336883230212934, 'iv_minus': 0.13336883230213054}}}
#: GOLDENS_LITERALS_END


def _v(gid: str, documentation: Mapping[str, Any] | None = None) -> dict:
    out = dict(_STORED.get(gid, {}))
    if documentation is not None:
        out["documentation"] = documentation
    return out


_P_G5 = {k: G5_POINT[k] for k in PARAM_NAMES}
_G: list[Golden] = [
    Golden("HE-G1", {"S": (80.0, 90.0, 100.0, 110.0, 120.0), "K": tuple(np.linspace(60.0, 140.0, 9).tolist()),
                     "T": (1 / 365, 7 / 365, 0.25, 1.0, 5.0), "v0": (0.01, 0.04, 0.09),
                     "stress_lattice": {"tau": ("1h", "1d", "7d"), "K": "0.01*S", "kappa_minus_rho_xi": "< 0"}},
           _v("HE-G1", {"tolerance_vs_scalar_engine": "2e-12*(S exp(-qT) + K exp(-rT))",
                        "tolerance_vs_lewis_oracle": "1e-11*S",
                        "reference": "heston.price loop (wiring) and tests/oracles/heston_lewis.py (stress)"}),
           "R-exact / Derived", ("HP-11", "HP-17", "HP-18", "DO-01"), "§4.2 HE-G1",
           "Grid vs scalar engine; the stress lattice uses the repository Lewis oracle (contour chosen there). "
           "Documentation only: no oracle value of its own."),
    Golden("HE-G2", {**G5_POINT, "c": G2_SCALES, "homogeneity_spots": "241 in [70, 140], K 100, T .5"},
           _v("HE-G2", {"reader_V": (22.2082270216, 6.8328269046, 0.4393639827),
                        "dlab_homogeneity_max_diff": 1.26e-13,
                        "dlab_rho_r_plus_eps_abs_residual": (2.2e-7, 1.3e-6, 1.9e-6)}),
           "R-exact / Derived", ("GV-02",), "§4.2 HE-G2",
           "Time scaling V(τ, r, q; κ, θ, ξ, ρ, v0) = V(cτ, r/c, q/c; κ/c, θ/c, ξ/c, ρ, v0/c) by the GL pricer "
           "(U·√c); ρ_r + ε = −τV (ρ_b by central differences vs −τV)."),
    Golden("HE-G3", {"grid_prices": "50 K x 41 S x 3 v0, T in {.25, 1}", "grid_greeks": "5 K x 4 S x 3 v0, one T",
                     "bumped_quantities": ("T", "kappa", "theta", "xi", "rho")},
           _v("HE-G3", {"passes_per_T_group": "1 + n_refinements[T]", "extra_passes_per_bumped_quantity": 2,
                        "extra_passes_greeks_per_T_group": 10, "extra_passes_S_r_q_v0_bumps": 0,
                        "dlab_refinements_measured": 1}),
           "Derived (Rev 2 definition)", ("HP-11", "HP-17"), "§4.2 HE-G3",
           "CF-table pass counting rule (an engine property; documentation, no oracle value)."),
    Golden("HE-G4", {k: G4_POINT[k] for k in ("S", "K", "T", "r", "q", "kappa", "theta", "v0", "rho_for_dxi")},
           _v("HE-G4", {"contract_dxi": -1.52666, "dlab_committed_dxi_at_floor": -1.5266634}),
           "R-exact", ("HP-28", "MS-27"), "§4.2 HE-G4",
           "ξ = 0: V = BS(σ̄); dv0, dtheta, parallel_var (= vega_BS/(2σ̄)), vega_sqrt_v0, d_sqrt_theta, "
           "parallel_vol, dkappa closed form, drho 0; one-sided dxi at ξ → 0⁺ by a cubic fit of forward "
           "differences (h .04 … .0025) and by the first-order expansion ρR ∂²C/∂x∂w (agree to 2e-7 rel)."),
    Golden("HE-G5", {**G5_POINT, "h": 1e-5},
           _v("HE-G5", {"euler_residual_dlab_current_extras": 6.6e-7, "euler_residual_independent": 1.8e-8}),
           "Derived", ("HP-28", "GV-02", "MS-27"), "§4.2 HE-G5",
           "Central differences (h 1e-5) of the GL price: the four-way vega, dkappa, rho_r, epsilon, theta_t; "
           "derived vega_sqrt_v0 = 2√v0·dv0, parallel_var, parallel_vol, d_sqrt_theta; analytic dv0 / dtheta "
           "from D and C/θ on the same nodes; Euler identity −τΘ = rρ_r + qε + κ∂κ + θ∂θ + ξ∂ξ + v0∂v0. FD "
           "values carry ~1e-9 relative roundoff: compare across venvs at rtol 1e-8."),
    Golden("HE-G6", {**G5_POINT}, _v("HE-G6"), "Derived", ("HP-28",), "§4.2 HE-G6",
           "Heston-implied vol (brentq) and the BS vega (kind sigma, per 1.00) at that vol."),
    Golden("HE-G7", {"sets": G7_SETS, "T": G7_T, "S": 100.0, "K": 100.0, "r": 0.0, "q": 0.0,
                     "extrapolation": "LS quadratic in 1/T of IV^2 over T >= 10", "slope": "LS over T 30..120"},
           _v("HE-G7", {"contract_ms02_sigma_inf": 0.1932398480, "contract_slope": -0.971}),
           "Corrected (MS-02) / Derived", ("MS-02",), "§0.4, §4.2 HE-G7",
           "σ∞ by the cancellation-free closed form and by −8 min Λ; ATM IVs by adaptive quad + brentq; "
           "|IV(60) − σ∞| < 1e-3 while |IV(60) − √θ| > 5e-3 on the MS-02 set; σ∞ is NaN when κ − ρξ ≤ 0."),
    Golden("HE-G8", {"trap_sets": dict(zip(TRAP_NAMES, TRAP_SETS)), "taus": "linspace(0.1, 15, 300)",
                     "S": 100.0, "K": 100.0, "r": 0.0, "q": 0.0, "nodes": "GL U 300, 600 panels",
                     "deviation_threshold": 1e-3},
           _v("HE-G8", {"contract_nan_counts": (193, 258, 137),
                        "assertion": ">= 50 NaN-or-deviating tau per set for the original form"}),
           "Derived (HP-01, HP-22)", ("HP-01", "HP-22", "HP-03"), "§4.2 HE-G8",
           "Original-paper CF on the stress sets: n_nan per set (n_bad adds |orig − stable| > 1e-3); the "
           "stable prices move up to 0.53 between adjacent τ, so 'no jumps' is not a test. Slow to recompute "
           "in full (the self-test checks every 10th τ in the non-slow tier)."),
    Golden("HE-G9", {**G9_SET, "rho": -0.7, "n_steps": 400},
           _v("HE-G9", {"reader_mc_var": 6.127e-4, "budget": "z_B*SE + 2% Euler"}),
           "R-exact (HP-03 form) / MC", ("HP-03",), "§4.2 HE-G9, §10.2",
           "E∫v and Var∫v closed forms; Var∫v also by integrating Cov(v_s, v_t)."),
    Golden("HE-G10", {"sets": G10_SETS, **G10_MKT, "n_paths": 50_000, "n_steps": 64},
           _v("HE-G10", {"floors": {"call": {"feller_boundary": (2.0, 2.0, 10.0), "feller_violated": (1.5, 5.0, 20.0)},
                                    "put": {"feller_boundary": (2.0, 1.3, 10.0), "feller_violated": (2.0, 1.2, 40.0)}},
                         "order": ("cv_terminal", "conditional", "conditional_cv"),
                         "oracle_vr_seed_2024": {"call": {"feller_boundary": (3.71, 3.64, 23.2),
                                                          "feller_violated": (2.41, 10.79, 47.48)},
                                                 "put": {"feller_boundary": (3.76, 1.83, 23.51),
                                                         "feller_violated": (4.76, 1.55, 93.73)}}}),
           "MC", ("HP-32",), "§4.2 HE-G10",
           "Values: the CF references (9.0987244916 / 7.8476025805). Variance-reduction factors vs plain at "
           "equal paths are MC documentation; the floors are about half the measured ratios."),
    Golden("HE-G11", {"set": G10_SETS["feller_violated"], "boundary_set": G10_SETS["feller_boundary"], **G10_MKT,
                      "estimator": "conditional_cv", "n_paths": 100_000, "coupled_steps": (16, 32, 64)},
           _v("HE-G11", {"hp32_bias_violated": {4: 1.734, 8: 0.974, 16: 0.453, 32: 0.191, 64: 0.0823, 128: 0.0331},
                         "hp32_bias_boundary": {4: 0.212, 8: 0.0623, 16: 0.0127, 32: -0.0010, 64: -0.0038,
                                                128: -0.0128},
                         "contract_d": (0.262, 0.109, 0.049), "ratio_band": (1.5, 3.5),
                         "oracle_coupled_seed_5": {"d": (0.2654, 0.1088, 0.0415), "se_d": (0.0043, 0.0034, 0.0029)}}),
           "MC (HP-32)", ("HP-32",), "§0.4, §4.2 HE-G11",
           "Euler weak-order ladder (documentation); the coupled pair is ``step_bias_pair``."),
    Golden("HE-G12", {"kappa_p": 3.0, "theta_p": 0.03, "lam": -1.0, "v0": 0.04, "tau": 1.0}, _v("HE-G12"),
           "R-exact", (), "§4.2 HE-G12",
           "Eq. 27: κ* = κ_P + λ = 2, θ* = κ_Pθ_P/(κ_P + λ) = .045; parametric VRP (E^Q − E^P)/τ."),
    Golden("RC-G1", {"K": RC_K, "r": RC_R, "q": RC_Q, "m0": RC_M0, "m1": RC_M1, "p0": RC_P0, "p1": RC_P1,
                     "delta_fd": "4-point central stencil, h 1e-2"},
           _v("RC-G1"), "Derived", ("HP-14",), "§7.2 RC-G1",
           "V(m, p) at the four corners (GL pricer), market-first, calibration-first, Shapley, order gap; "
           "delta values by the 4-point central stencil (h 1e-2; about 1e-11 absolute error)."),
    Golden("RC-G2", {"m1": RC_M1, "p0": RC_P0, "dp_full": (0.3, 0.0, 0.0, 0.05, 0.005), "scales": (1.0, 0.5, 0.25),
                     "h": 1e-5, "order_gap_steps": ((0.5, 1e-3), (0.25, 5e-4), (0.125, 2.5e-4))},
           _v("RC-G2", {"contract_order_gap_rel_err": {"price": 0.119, "delta": 0.077},
                        "contract_residual_ratios": ((3.880, 3.867, 3.879), (3.938, 3.931, 3.939)),
                        "residual_atol_rule": "2e-6 * sum_p |dG/dp * dp|"}),
           "Derived (HP-14)", ("HP-14",), "§7.2 RC-G2",
           "Order-gap ladder vs −∂²G/∂S∂v0·ΔS·Δv0 and the Taylor-residual ladder (second order)."),
    Golden("SF-G8", {"kappa": 2.0, "theta": 0.01, "v0": 0.01, "xi": 0.4, "rho": 0.0, "T": 0.5, "F": 100.0,
                     "k": (0.05, 0.1, 0.2)},
           _v("SF-G8"), "R-exact (HP-03)", ("HP-03",), "§2.2, §4.2 SF-G8",
           "ρ = 0 smile symmetry in k = ln(K/F): IV(k) = IV(−k) (Renault-Touzi)."),
]

#: every Appendix A id of this domain
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)

GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
del _G
