"""Vol-swap convexity reference implementations for the Phase 7 tests (sub-gate G0-volswap; contract §1.4).

Purpose
    The independent golden source for B9 (``dlab.varswaps.convexity`` and the VS Figure 5 plot data). Ported
    from the contract reader scripts ``p7_design/box_volswap_cv/g_volswap.py``, ``g_volswap2.py``,
    ``g_volswap3.py`` and ``g_cap.py``, the Lewis ATM pricer of ``p7_design/heston/hlib.py``, and the critic
    probes ``critic/c_volswap2.py`` (the VC2 u-form split at u = 1), ``critic/r3_vc_warn.py`` (the VC2 quad
    settings) and ``critic/r3_bl_sign.py`` / ``r3_bl_sign2.py`` (exact cumulants by a Cauchy integral and the
    leading sign of exact − Brockhaus-Long) (contract Appendix B). numpy, scipy and the standard library
    only; nothing here imports ``dlab``. Contents:

    * the CIR integrated-variance Laplace transform L(s) = E[exp(−s ∫_0^T v dt)] in the cancellation-free
      form of VC2 (real or complex s with Re s ≥ 0; ``log1p(x)/x := 1`` at x = 0, series below 1e-8) and the
      readers' naive form (divides O(ξ²) quantities by ξ²; a second method / negative control);
    * moments of ∫v for any v0: the closed forms of E∫v and Var∫v (VC-G3; the ERRATA HP-03 form at v0 = θ),
      a single quadrature of the exact Var(v_s) (the reader's), a genuine double integral of Cov(v_s, v_t),
      −d ln L/ds at 0 by a complex step, and exact cumulants κ_1 … κ_4 by a Cauchy (FFT) integral of ln L;
    * E√X, X = (1/T)∫v, by E√X = (1/√π)∫_0^∞ −expm1(ln L(u²/T))/u² du with two splittings (VC2's
      [0, 1] ∪ [1, ∞) at epsabs 1e-14, epsrel 1e-12, limit 200; the reader's scale-based panels at
      epsrel 1e-13), and the naive-transform E√X; any ``IntegrationWarning`` raises (the oracle is loud);
    * K_var = 100 √E X and exact K_vol = 100 E√X (vol pts; ξ = 0 gives K_vol = K_var exactly), the
      Brockhaus-Long Taylor strike (vol pts / var pts²), its leading small-ξ error coefficient, the ξ → 0
      limit of gap/ξ², the discrete-monitoring χ floor ratio (VS-24);
    * the capped expectation E[min(X, c)] by Bromwich inversion of the same transform (contour a > 0) and
      the cap value E[(X − c)+] = E X − E min(X, c);
    * an exact-CIR (noncentral χ²) path simulation with Simpson's rule for ∫v, and the K_vol estimators
      (plain and with E X as a control variate);
    * Heston ATM implied vol at ρ = 0 by the Lewis (2001) single integral (closed-form CF, scipy ``quad``)
      and ``brentq`` on Black-Scholes (the Carr-Lee check, VS-10).

Conventions
    T in ACT/365F years. X = (1/T)∫_0^T v_t dt is annualized continuous quadratic variation (decimal variance;
    the library's basis "continuous_qv_act365f"). Heston parameters κ, θ, ξ (vol of vol), v0 under Q; ρ does
    not enter the law of ∫v (VC1). Vol pts = 100 × decimal vol, var pts = 1e4 × decimal variance, so
    Var(σ²_R) in var pts² = 1e8 Var X. Strike outputs named ``k_*`` are vol pts; everything else is decimal.

Equations (contract VC2 / VC4 / VC6, §10.1)
    γ = √(κ² + 2ξ²s), e = e^{−γT}, g = 2ξ²s/(γ + κ)²
    B = 2s(1 − e)/((γ + κ)(1 + g e))
    ln A = 2κθ[(log1p(g)/g)·2s/(γ + κ)² − (log1p(g e)/(g e))·2s e/(γ + κ)² − sT/(γ + κ)]
    ln L(s) = ln A − B v0
    E∫v = θT + (v0 − θ)(1 − e^{−κT})/κ
    Var∫v = (2/κ){c0[T − (1 − e)/κ] + c1[(1 − e)/κ − T e] + c2(1 − e)²/(2κ)}, e = e^{−κT},
            c0 = θξ²/(2κ), c1 = ξ²(v0 − θ)/κ, c2 = ξ²(θ/2 − v0)/κ
    E√X = (1/√π)∫_0^∞ −expm1(ln L(u²/T))/u² du
    Brockhaus-Long: K_vol ≈ K_var − Var(σ²_R)/(8 K_var³)  (vol pts, var pts²)
    exact − BL ≈ ξ⁴[μ3/(16 m^{5/2}) − 15 V²/(128 m^{7/2})]  (decimal vol; m = E X, Var X = Vξ² + O(ξ⁴),
            E(X − m)³ = μ3 ξ⁴ + O(ξ⁶))
    gap/ξ² → 100 V/(8 m^{3/2}) vol pts as ξ → 0
    χ floor: E√(Σr²/T)/σ = √(2/N) Γ((N + 1)/2)/Γ(N/2)
    Bromwich: E[(c − X)+] = (1/π)∫_0^∞ Re[L(z/T) e^{zc}/z²] du, z = a + iu, a > 0 (default 2/c)

Units
    See Conventions. Monte Carlo outputs are (estimate, standard error) pairs in vol pts.

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (VC-G1 … VC-G9) to its setup, its values
    (computed once with this module at full precision on numpy 2.5.5 / scipy 1.18.1; MC values and reader
    measurements are documentation, never asserted as exact), provenance label, ERRATA ids and contract
    section. ``recompute_golden(gid)`` regenerates every deterministic value; ``tests/infra/
    test_p7_oracle_volswap.py`` checks the stored values against it (rtol ≥ 1e-11 across venvs) and the
    contract's printed digits against the stored values (documentation). Tests compare against values these
    functions compute inside the test, never against the printed digits.

Limitations
    Scalar parameters only (no params objects). ``e_sqrt_x`` costs a few ms to tens of ms per cell (adaptive
    quadrature). ``simulate_int_v`` is a Python loop over steps (≈ 1 s per 40k × 200 at ξ .4). The Bromwich
    integral loses relative accuracy on tiny cap values (≈ 5e-15 absolute; contract Appendix C F12). The
    naive transform is kept only as a second method for ξ ≥ 0.4 (it is 1e-6 vol pts off at ξ 0.05 under
    some quadratures; F11). The Lewis pricer is scalar and uses ``quad`` on fixed panels.

Sources: Phase 7 interface contract §0.3 VC1–VC7, §0.4 (VS-24, VS-08 clarification), §1.4, §10.1, §10.2,
Appendix A (VC-G1 … VC-G9), Appendix B, Appendix C F11 / F12; SPEC_variance_swaps §3.7, §6.6; ERRATA HP-03,
VS-08, VS-10, VS-14, VS-19, VS-24.
"""
from __future__ import annotations

import math
import warnings
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import integrate, optimize
from scipy.integrate import IntegrationWarning
from scipy.special import gammaln, ndtr

__all__ = [
    "VOL_PTS", "VAR_PTS", "VC2_QUAD", "LARGE_CAP_MULTIPLE", "SERIES_CUTOFF", "TAYLOR_UNRELIABLE_SD_OVER_MEAN",
    "log_cir_laplace", "cir_laplace", "log_cir_laplace_naive",
    "int_var_mean", "int_var_var", "int_var_var_quad", "int_var_var_dblquad", "mean_from_laplace",
    "cir_cumulants", "moments",
    "e_sqrt_x", "e_sqrt_x_naive", "k_var", "k_vol",
    "brockhaus_long", "brockhaus_long_heston", "bl_leading_coefficient", "gap_over_xi2_limit",
    "discrete_monitoring_ratio", "bl_discrete_floor",
    "capped_put", "capped_mean", "cap_value",
    "simulate_int_v", "k_vol_mc",
    "heston_cf", "lewis_call", "bs_call", "implied_vol_call", "atm_iv",
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
    "VC_G1_XI", "VC_G2_SIGN_GRID",
]

VOL_PTS = 100.0           # vol pts per unit decimal vol
VAR_PTS = 1.0e4           # var pts per unit decimal variance
#: contract VC2 quad settings on both pieces of the u-form split at u = 1
VC2_QUAD: Mapping[str, float] = MappingProxyType({"epsabs": 1e-14, "epsrel": 1e-12, "limit": 200})
SERIES_CUTOFF = 1e-8      # |x| below which log1p(x)/x uses its series
TAYLOR_UNRELIABLE_SD_OVER_MEAN = 0.5
LARGE_CAP_MULTIPLE = 25.0  # capped_put validated for cap <= 25 E X


# --------------------------------------------------------------------------------------------- #
# the CIR integrated-variance transform
# --------------------------------------------------------------------------------------------- #
def _check(kappa, theta, xi, v0, T):
    for name, v in (("kappa", kappa), ("theta", theta), ("xi", xi), ("v0", v0), ("T", T)):
        if v is None or not math.isfinite(float(v)):
            raise ValueError(f"{name} must be a finite number, got {v!r}")
    if kappa <= 0 or theta <= 0 or T <= 0:
        raise ValueError("kappa, theta and T must be > 0")
    if xi < 0 or v0 < 0:
        raise ValueError("xi and v0 must be >= 0")


def _log1p_over(x):
    """log1p(x)/x for real or complex x: 1 at x = 0, 1 − x/2 + x²/3 for |x| < SERIES_CUTOFF."""
    x = np.asarray(x)
    small = np.abs(x) < SERIES_CUTOFF
    safe = np.where(small, 1.0, x)
    with np.errstate(all="ignore"):
        big = np.log1p(safe) / safe
    return np.where(small, 1.0 - x / 2.0 + x * x / 3.0, big)


def log_cir_laplace(s, *, kappa, theta, xi, v0, T):
    """ln L(s), L(s) = E[exp(−s ∫_0^T v dt)], cancellation-free (contract VC2); complex array.

    Valid for real s ≥ 0 and complex s with Re s ≥ 0 (and real s > −κ²/(2ξ²)); ξ = 0 is allowed (the
    deterministic limit, no division by ξ²). ln L(0) = 0 exactly. Real s is evaluated in real arithmetic
    (float result): complex arithmetic on the real axis adds rounding noise that makes ``quad`` report
    roundoff on the E√X integrand (measured: the VC2 settings warn on 7 of 72 VC-G2 sign-grid cells in
    complex arithmetic, on none in real arithmetic).
    """
    _check(kappa, theta, xi, v0, T)
    s = np.asarray(s, dtype=complex if np.iscomplexobj(s) else float)
    with np.errstate(all="ignore"):
        gam = np.sqrt(kappa * kappa + 2.0 * xi * xi * s)
        gp = gam + kappa
        e = np.exp(-gam * T)
        g = 2.0 * xi * xi * s / (gp * gp)
        ge = g * e
        B = 2.0 * s * (1.0 - e) / (gp * (1.0 + ge))
        t1 = _log1p_over(g) * 2.0 * s / (gp * gp)
        t2 = _log1p_over(ge) * 2.0 * s * e / (gp * gp)
        ln_a = 2.0 * kappa * theta * (t1 - t2 - s * T / gp)
        out = ln_a - B * v0
    return np.where(s == 0, 0.0, out)


def cir_laplace(s, *, kappa, theta, xi, v0, T):
    """L(s) = exp(ln L(s)); real float array for real s (L(0) = 1.0 exactly), complex for complex s."""
    return np.exp(log_cir_laplace(s, kappa=kappa, theta=theta, xi=xi, v0=v0, T=T))


def log_cir_laplace_naive(s, *, kappa, theta, xi, v0, T):
    """The readers' "stable e^{−γT}" form (``g_volswap.cir_laplace``): divides by ξ² (ξ > 0 only).

    A second method for ξ ≥ 0.4; at small ξ it loses accuracy to the O(ξ²)/ξ² cancellation (Appendix C F11).
    """
    _check(kappa, theta, xi, v0, T)
    if xi == 0:
        raise ValueError("the naive form divides by xi**2; use log_cir_laplace at xi = 0")
    s = np.asarray(s, dtype=complex)
    with np.errstate(all="ignore"):
        g = np.sqrt(kappa * kappa + 2.0 * xi * xi * s)
        e = np.exp(-g * T)
        den = (g + kappa) * (1.0 - e) + 2.0 * g * e
        B = 2.0 * s * (1.0 - e) / den
        ln_a = (2.0 * kappa * theta / (xi * xi)) * (np.log(2.0 * g) + 0.5 * (kappa - g) * T - np.log(den))
    return ln_a - B * v0


# --------------------------------------------------------------------------------------------- #
# moments of ∫v
# --------------------------------------------------------------------------------------------- #
def int_var_mean(*, kappa, theta, v0, T) -> float:
    """E ∫_0^T v dt = θT + (v0 − θ)(1 − e^{−κT})/κ."""
    return theta * T + (v0 - theta) * (-math.expm1(-kappa * T)) / kappa


def int_var_var(*, kappa, theta, xi, v0, T) -> float:
    """Var ∫_0^T v dt, closed form for any v0 (contract §10.1; ERRATA HP-03's form at v0 = θ)."""
    k = kappa
    e = math.exp(-k * T)
    one_e = -math.expm1(-k * T)
    c0 = theta * xi**2 / (2 * k)
    c1 = xi**2 * (v0 - theta) / k
    c2 = xi**2 * (theta / 2 - v0) / k
    return (2 / k) * (c0 * (T - one_e / k) + c1 * (one_e / k - T * e) + c2 * one_e**2 / (2 * k))


def _var_v(s, kappa, theta, xi, v0):
    """Var(v_s) for CIR started at v0."""
    return (v0 * xi**2 / kappa * (math.exp(-kappa * s) - math.exp(-2 * kappa * s))
            + theta * xi**2 / (2 * kappa) * (1 - math.exp(-kappa * s)) ** 2)


def int_var_var_quad(*, kappa, theta, xi, v0, T) -> float:
    """Var ∫v = 2∫_0^T Var(v_s)(1 − e^{−κ(T−s)})/κ ds by one adaptive quadrature (reader ``g_volswap``)."""
    f = lambda s: 2.0 * _var_v(s, kappa, theta, xi, v0) * (1.0 - math.exp(-kappa * (T - s))) / kappa
    return _quad(f, 0.0, T, epsabs=0.0, epsrel=1e-13, limit=200)


def int_var_var_dblquad(*, kappa, theta, xi, v0, T) -> float:
    """Var ∫v = 2∫_0^T ∫_0^t Cov(v_s, v_t) ds dt, Cov(v_s, v_t) = Var(v_s) e^{−κ(t−s)} (s ≤ t), by dblquad."""
    f = lambda s, t: 2.0 * _var_v(s, kappa, theta, xi, v0) * math.exp(-kappa * (t - s))
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        val, _ = integrate.dblquad(f, 0.0, T, 0.0, lambda t: t, epsabs=0.0, epsrel=1e-13)
    return float(val)


def mean_from_laplace(*, kappa, theta, xi, v0, T, h=1e-20) -> float:
    """−d ln L/ds at s = 0 by a complex step (ln L is analytic at 0): −Im ln L(ih)/h."""
    return float(-np.imag(log_cir_laplace(1j * h, kappa=kappa, theta=theta, xi=xi, v0=v0, T=T)) / h)


def cir_cumulants(*, kappa, theta, xi, v0, T, nmax=4, n_nodes=128, radius=None) -> tuple:
    """Exact cumulants κ_0 … κ_nmax of ∫_0^T v dt from the Taylor coefficients of ln L at 0, by an FFT of
    ln L on a circle (Cauchy integral; reader ``r3_bl_sign.cumulants``). ξ > 0."""
    _check(kappa, theta, xi, v0, T)
    if xi == 0:
        raise ValueError("cir_cumulants needs xi > 0 (the circle radius scales as kappa^2/xi^2)")
    rad = 0.25 * kappa * kappa / (2 * xi * xi) if radius is None else radius
    z = rad * np.exp(2j * np.pi * np.arange(n_nodes) / n_nodes)
    c = np.fft.fft(_ln_l_principal(z, kappa, theta, xi, v0, T)) / n_nodes
    a = c[: nmax + 1] / rad ** np.arange(nmax + 1)
    return tuple((-1) ** n * math.factorial(n) * float(a[n].real) for n in range(nmax + 1))


def _ln_l_principal(s, kappa, theta, xi, v0, T):
    """ln L with principal logs (reader ``r3_bl_sign.lnL``); analytic on |s| < κ²/(2ξ²)."""
    s = np.asarray(s, dtype=complex)
    g = np.sqrt(kappa * kappa + 2 * xi * xi * s)
    e = np.exp(-g * T)
    den = (g + kappa) + (g - kappa) * e
    B = 2 * s * (1 - e) / den
    ln_a = (2 * kappa * theta / xi**2) * (np.log(2 * g) - np.log(den) + (kappa - g) * T / 2)
    return ln_a - B * v0


def moments(*, kappa, theta, xi, v0, T) -> dict:
    """E∫v, Var∫v, E X, Var X (X = ∫v/T) and sd(X)/E(X), closed forms."""
    m = int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T)
    v = int_var_var(kappa=kappa, theta=theta, xi=xi, v0=v0, T=T)
    e_x, var_x = m / T, v / T**2
    return {"mean_int_v": m, "var_int_v": v, "e_x": e_x, "var_x": var_x,
            "sd_over_mean": math.sqrt(max(var_x, 0.0)) / e_x}


# --------------------------------------------------------------------------------------------- #
# E√X, K_var, K_vol, Brockhaus-Long
# --------------------------------------------------------------------------------------------- #
def _quad(f, a, b, **kw) -> float:
    """scipy quad that raises on any IntegrationWarning (the oracle never returns a silent number)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", IntegrationWarning)
        val, _ = integrate.quad(f, a, b, **kw)
    return float(val)


def _u_integrand(log_l, T):
    def f(u):
        return float(-np.expm1(log_l(u * u / T))) / (u * u)
    return f


def e_sqrt_x(*, kappa, theta, xi, v0, T, splitting="unit") -> float:
    """E√X (decimal vol), X = ∫_0^T v dt / T, by the u-form of the cancellation-free transform.

    splitting "unit": [0, 1] ∪ [1, ∞) with the VC2 quad settings (epsabs 1e-14, epsrel 1e-12, limit 200);
    "scaled": the reader's panels 0, .1c, c, 10c, 100c, ∞ with c = 1/√E X (epsabs 0, epsrel 1e-13,
    limit 400). ξ = 0 returns √E X exactly (no quadrature).
    """
    _check(kappa, theta, xi, v0, T)
    m = int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T) / T
    if xi == 0:
        return math.sqrt(m)
    log_l = lambda s: log_cir_laplace(s, kappa=kappa, theta=theta, xi=xi, v0=v0, T=T)
    f = _u_integrand(log_l, T)
    if splitting == "unit":
        tot = _quad(f, 0.0, 1.0, **VC2_QUAD) + _quad(f, 1.0, np.inf, **VC2_QUAD)
    elif splitting == "scaled":
        c = 1.0 / math.sqrt(m)
        pts = [0.0, 0.1 * c, c, 10 * c, 100 * c]
        tot = sum(_quad(f, a, b, epsabs=0.0, epsrel=1e-13, limit=400) for a, b in zip(pts[:-1], pts[1:]))
        tot += _quad(f, pts[-1], np.inf, epsabs=0.0, epsrel=1e-13, limit=400)
    else:
        raise ValueError(f"splitting must be 'unit' or 'scaled', got {splitting!r}")
    return tot / math.sqrt(math.pi)


def e_sqrt_x_naive(*, kappa, theta, xi, v0, T) -> float:
    """E√X from the naive transform, 1 − L(s) formed directly (reader ``g_volswap.e_sqrt_X``); ξ > 0.
    IntegrationWarnings are suppressed here (the naive form provokes roundoff warnings at small ξ)."""
    m = int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T) / T
    L = lambda s: np.exp(log_cir_laplace_naive(s, kappa=kappa, theta=theta, xi=xi, v0=v0, T=T))
    f = lambda u: 2.0 * float((1.0 - L(u * u / T)).real) / (u * u)
    c = 1.0 / math.sqrt(m)
    pts = [0.0, 0.1 * c, c, 10 * c, 100 * c]
    tot = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IntegrationWarning)
        for a, b in zip(pts[:-1], pts[1:]):
            tot += integrate.quad(f, a, b, epsabs=0, epsrel=1e-13, limit=400)[0]
        tot += integrate.quad(f, pts[-1], np.inf, epsabs=0, epsrel=1e-12, limit=400)[0]
    return tot / (2.0 * math.sqrt(math.pi))


def k_var(*, kappa, theta, v0, T, xi=None) -> float:
    """K_var = 100 √(E X) vol pts (continuous QV; ξ does not enter)."""
    return VOL_PTS * math.sqrt(int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T) / T)


def k_vol(*, kappa, theta, xi, v0, T, splitting="unit") -> float:
    """Exact K_vol = 100 E√X vol pts; ξ = 0 returns K_var exactly."""
    if xi == 0:
        return k_var(kappa=kappa, theta=theta, v0=v0, T=T)
    return VOL_PTS * e_sqrt_x(kappa=kappa, theta=theta, xi=xi, v0=v0, T=T, splitting=splitting)


def brockhaus_long(k_var_pts, var_sigma2_pts2) -> float:
    """Brockhaus-Long: K_vol ≈ K_var − Var(σ²_R)/(8 K_var³); K_var in vol pts, Var in var pts²."""
    return k_var_pts - var_sigma2_pts2 / (8.0 * k_var_pts**3)


def brockhaus_long_heston(*, kappa, theta, xi, v0, T) -> dict:
    """Brockhaus-Long with the exact CIR Var X: K_vol_BL, adjustment (vol pts), sd(X)/E(X), the
    ``taylor_unreliable`` flag (sd/mean ≥ 0.5, VS-08) and Var(σ²_R) in var pts²."""
    mo = moments(kappa=kappa, theta=theta, xi=xi, v0=v0, T=T)
    kv = VOL_PTS * math.sqrt(mo["e_x"])
    var_pts2 = VAR_PTS**2 * mo["var_x"]
    bl = brockhaus_long(kv, var_pts2)
    return {"k_var": kv, "k_vol_bl": bl, "adjustment": kv - bl, "var_sigma2_pts2": var_pts2,
            "sd_over_mean": mo["sd_over_mean"],
            "taylor_unreliable": bool(mo["sd_over_mean"] >= TAYLOR_UNRELIABLE_SD_OVER_MEAN)}


def bl_leading_coefficient(*, kappa, theta, v0, T) -> float:
    """Leading small-ξ coefficient c of exact − BL ≈ c ξ⁴ (decimal vol): μ3/(16 m^{5/2}) − 15V²/(128 m^{7/2}),
    from the exact cumulants at ξ = 1 (κ_n(∫v) scales as ξ^{2(n−1)}); reader ``r3_bl_sign.gap_leading``."""
    kap = cir_cumulants(kappa=kappa, theta=theta, xi=1.0, v0=v0, T=T)
    m, c2, c3 = kap[1] / T, kap[2] / T**2, kap[3] / T**3
    return c3 / (16 * m**2.5) - 15 * c2**2 / (128 * m**3.5)


def gap_over_xi2_limit(*, kappa, theta, v0, T) -> float:
    """lim_{ξ→0} (K_var − K_vol)/ξ² = 100 V/(8 m^{3/2}) vol pts, V = Var X at ξ = 1, m = E X."""
    m = int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T) / T
    V = int_var_var(kappa=kappa, theta=theta, xi=1.0, v0=v0, T=T) / T**2
    return VOL_PTS * V / (8.0 * m**1.5)


def discrete_monitoring_ratio(n_obs) -> float:
    """E√(Σ r²/T)/σ for N iid N(0, σ²T/N) returns: √(2/N) Γ((N + 1)/2)/Γ(N/2) (VS-24 χ floor)."""
    N = int(n_obs)
    if N != n_obs or N < 1:
        raise ValueError(f"n_obs must be a positive integer, got {n_obs!r}")
    return math.exp(0.5 * math.log(2.0 / N) + gammaln((N + 1) / 2) - gammaln(N / 2))


def bl_discrete_floor(sigma, n_obs) -> float:
    """Brockhaus-Long at ξ = 0 with the discrete-sampling Var(σ²_R) = 2σ⁴/N (vol pts; VC-G6)."""
    kv = VOL_PTS * sigma
    return brockhaus_long(kv, VAR_PTS**2 * 2.0 * sigma**4 / n_obs)


# --------------------------------------------------------------------------------------------- #
# capped variance (Bromwich)
# --------------------------------------------------------------------------------------------- #
def capped_put(T, cap, *, kappa, theta, xi, v0, contour=None) -> float:
    """E[(c − X)+] = (1/π)∫_0^∞ Re[L(z/T) e^{zc}/z²] du, z = a + iu (reader ``g_volswap2.capped_mean``).

    Panels [0, 1/c, 10/c, 100/c] by ``quad`` (epsabs 1e-15, epsrel 1e-12) and the tail [100/c, ∞) by QAWF
    (``weight="cos"/"sin"``). Validated for c ≤ 25 E X (``LARGE_CAP_MULTIPLE``): at c = 100 E X the QAWF tail
    reports bad integrand behaviour, so larger caps raise ValueError naming cap (the cap value there is
    below 1e-15 on every VC cell; use E X). The reader's plain ``quad`` on [1000/c, ∞) hits the subdivision limit at
    ξ .8 / 1.2 (its contour spread 2.4e-13 at ξ 1.2, c .25, came from that); QAWF gives spreads ≤ 1e-16.
    """
    _check(kappa, theta, xi, v0, T)
    if not cap > 0 or not math.isfinite(cap):
        raise ValueError(f"cap must be a finite number > 0, got {cap!r}")
    a = 2.0 / cap if contour is None else float(contour)
    if a <= 0:
        raise ValueError("contour must be > 0")

    def h(u):                                   # L(z/T) e^{ac}/z²; the integrand is Re[h(u) e^{iuc}]
        z = a + 1j * u
        return complex(np.exp(log_cir_laplace(z / T, kappa=kappa, theta=theta, xi=xi, v0=v0, T=T) + a * cap)
                       / (z * z))

    f = lambda u: (h(u) * complex(math.cos(u * cap), math.sin(u * cap))).real
    if cap > LARGE_CAP_MULTIPLE * int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T) / T:
        raise ValueError(f"cap above {LARGE_CAP_MULTIPLE:g} x E X is outside the validated range of the "
                         "Bromwich panels (QAWF reports bad integrand behaviour)")
    edges = [0.0, 1 / cap, 10 / cap, 100 / cap]
    val = sum(_quad(f, lo, hi, epsabs=1e-15, epsrel=1e-12, limit=800) for lo, hi in zip(edges[:-1], edges[1:]))
    # oscillatory tail by QAWF: Re[h e^{iuc}] = Re h cos(uc) − Im h sin(uc)
    tail = dict(epsabs=1e-15, limlst=200, limit=800)
    val += _quad(lambda u: h(u).real, edges[-1], np.inf, weight="cos", wvar=cap, **tail)
    val -= _quad(lambda u: h(u).imag, edges[-1], np.inf, weight="sin", wvar=cap, **tail)
    return val / math.pi


def capped_mean(T, cap, *, kappa, theta, xi, v0, contour=None) -> float:
    """E[min(X, c)] = c − E[(c − X)+] (decimal variance)."""
    return cap - capped_put(T, cap, kappa=kappa, theta=theta, xi=xi, v0=v0, contour=contour)


def cap_value(T, cap, *, kappa, theta, xi, v0, contour=None) -> float:
    """E[(X − c)+] = E X − E min(X, c) (decimal variance)."""
    e_x = int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T) / T
    return e_x - capped_mean(T, cap, kappa=kappa, theta=theta, xi=xi, v0=v0, contour=contour)


# --------------------------------------------------------------------------------------------- #
# exact-CIR simulation
# --------------------------------------------------------------------------------------------- #
def simulate_int_v(T, *, kappa, theta, xi, v0, n_paths, n_steps, seed):
    """∫_0^T v dt per path: exact noncentral-χ² CIR transitions, Simpson's rule (n_steps even)
    (reader ``g_volswap2.sim_cir_integral``). ``seed`` is an int or a numpy Generator."""
    _check(kappa, theta, xi, v0, T)
    if xi == 0:
        raise ValueError("simulate_int_v needs xi > 0")
    if n_steps % 2 or n_steps < 2:
        raise ValueError("n_steps must be even and >= 2 (Simpson)")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    dt = T / n_steps
    c = xi * xi * (-math.expm1(-kappa * dt)) / (4 * kappa)
    df = 4 * kappa * theta / (xi * xi)
    v = np.full(n_paths, float(v0))
    w = np.ones(n_steps + 1)
    w[1:-1:2] = 4.0
    w[2:-1:2] = 2.0
    I = w[0] * v
    decay = math.exp(-kappa * dt)
    for j in range(1, n_steps + 1):
        v = c * rng.noncentral_chisquare(df, v * decay / c)
        I = I + w[j] * v
    return I * dt / 3.0


def k_vol_mc(T, *, kappa, theta, xi, v0, n_paths=40_000, n_steps=200, seed, control_variate=True):
    """(K_vol estimate, standard error) in vol pts from ``simulate_int_v``; with ``control_variate`` the
    exact E X is the control (reader ``g_volswap3``: β = Cov(√X, X)/Var X)."""
    X = simulate_int_v(T, kappa=kappa, theta=theta, xi=xi, v0=v0, n_paths=n_paths, n_steps=n_steps,
                       seed=seed) / T
    y = np.sqrt(X)
    if control_variate:
        e_x = int_var_mean(kappa=kappa, theta=theta, v0=v0, T=T) / T
        beta = np.cov(y, X)[0, 1] / X.var(ddof=1)
        y = y - beta * (X - e_x)
    return VOL_PTS * float(y.mean()), VOL_PTS * float(y.std(ddof=1)) / math.sqrt(n_paths)


# --------------------------------------------------------------------------------------------- #
# Heston ATM implied vol (Lewis; reader heston/hlib.py)
# --------------------------------------------------------------------------------------------- #
def heston_cf(z, tau, *, kappa, theta, xi, rho, v0):
    """CF of x = ln(S_T/F) under Q (Albrecher "little trap" closed form, hlib ``cf_closed``)."""
    z = np.asarray(z, dtype=complex)
    beta = kappa - 1j * rho * xi * z
    d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * tau)
    D = (beta - d) / xi**2 * (1 - e) / (1 - g * e)
    C = kappa * theta / xi**2 * ((beta - d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
    return np.exp(C + D * v0)


def lewis_call(S, K, T, r, q, *, kappa, theta, xi, rho, v0) -> float:
    """Lewis (2001) α = ½ single integral with ``quad`` on fixed panels (hlib ``heston_call_quad``)."""
    k = math.log(S / K) + (r - q) * T

    def f(u):
        return float((np.exp(1j * u * k) * heston_cf(u - 0.5j, T, kappa=kappa, theta=theta, xi=xi, rho=rho,
                                                     v0=v0)).real) / (u * u + 0.25)

    tot, a = 0.0, 0.0
    for b in (0.5, 2, 8, 32, 128, 512, 2048):
        tot += _quad(f, a, b, limit=2000, epsabs=1e-15, epsrel=1e-13)
        a = b
    return S * math.exp(-q * T) - math.sqrt(S * K) * math.exp(-(r + q) * T / 2) / math.pi * tot


def bs_call(S, K, T, r, q, sigma) -> float:
    sd = sigma * math.sqrt(T)
    F = S * math.exp((r - q) * T)
    d1 = math.log(F / K) / sd + 0.5 * sd
    return math.exp(-r * T) * (F * float(ndtr(d1)) - K * float(ndtr(d1 - sd)))


def implied_vol_call(price, S, K, T, r, q, lo=1e-6, hi=5.0) -> float:
    return optimize.brentq(lambda s: bs_call(S, K, T, r, q, s) - price, lo, hi, xtol=1e-15, rtol=1e-15,
                           maxiter=500)


def atm_iv(*, kappa, theta, xi, v0, T, rho=0.0, S=100.0) -> float:
    """ATM (K = S, r = q = 0) Black-Scholes implied vol of the Heston call (decimal; VC-G8, F5 ``atm_iv``)."""
    C = lewis_call(S, S, T, 0.0, 0.0, kappa=kappa, theta=theta, xi=xi, rho=rho, v0=v0)
    return implied_vol_call(C, S, S, T, 0.0, 0.0)


# --------------------------------------------------------------------------------------------- #
# golden index (contract Appendix A, VC-G1 … VC-G9)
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
    computed once with this module; MC entries and reader measurements are under "documentation"),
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


BASE = {"kappa": 2.0, "theta": 0.04, "v0": 0.04, "T": 1.0}
VC_G1_XI = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2)
#: VC-G2 sign grid: κ ∈ {1, 2}, θ .04, v0 ∈ {.04, .09}, T ∈ {.25, 1}, ξ ∈ VC_G1_XI
VC_G2_SIGN_GRID = tuple((k, 0.04, v0, T) for k in (1.0, 2.0) for v0 in (0.04, 0.09) for T in (0.25, 1.0))
_G4_CELLS = {"v0_0.09": ({**BASE, "v0": 0.09}, (0.1, 0.4, 0.8, 1.2)),
             "T_0.25": ({**BASE, "T": 0.25}, (0.1, 0.4, 0.8, 1.2)),
             "kappa_1": ({**BASE, "kappa": 1.0}, (0.4, 0.8))}
_G5_XI = (0.2, 0.1, 0.05, 0.025)
_G6_N = (21, 63, 252)
_G8_XI = (0.4, 0.8, 1.2)
_G9_XI = (0.4, 0.8, 1.2)
_G9_CAP = 0.25                          # (2.5 × 20 vol pts)² in decimal variance
_G9_CAP_MEAN = 0.04


def _t(a) -> tuple:
    return tuple(float(v) for v in np.asarray(a, dtype=float).ravel())


def _rc_VC_G1() -> dict:
    kv = [k_vol(xi=x, **BASE) for x in VC_G1_XI]
    kvar = k_var(**BASE)
    return {"k_var": kvar, "k_vol": _t(kv), "gap": _t([kvar - v for v in kv])}


def _rc_VC_G2() -> dict:
    bl = [brockhaus_long_heston(xi=x, **BASE) for x in VC_G1_XI]
    worst = []
    for (k, th, v0, T) in VC_G2_SIGN_GRID:
        cell = {"kappa": k, "theta": th, "v0": v0, "T": T}
        worst.append(max(brockhaus_long_heston(xi=x, **cell)["k_vol_bl"] - k_vol(xi=x, **cell)
                         for x in VC_G1_XI))
    return {"k_vol_bl": _t([b["k_vol_bl"] for b in bl]), "sd_over_mean": _t([b["sd_over_mean"] for b in bl]),
            "taylor_unreliable": tuple(b["taylor_unreliable"] for b in bl),
            "max_bl_minus_exact_per_cell": _t(worst),
            "leading_coef_k1_v0.09_T0.25": bl_leading_coefficient(kappa=1.0, theta=0.04, v0=0.09, T=0.25),
            "leading_coef_k2_v0.04_T1": bl_leading_coefficient(kappa=2.0, theta=0.04, v0=0.04, T=1.0)}


def _rc_VC_G3() -> dict:
    return {"var_int_v_xi0.4_v0_theta": int_var_var(xi=0.4, **BASE),
            "var_int_v_xi0.4_v0_0.09": int_var_var(xi=0.4, **{**BASE, "v0": 0.09}),
            "mean_int_v": int_var_mean(kappa=2.0, theta=0.04, v0=0.04, T=1.0),
            "mean_int_v_v0_0.09": int_var_mean(kappa=2.0, theta=0.04, v0=0.09, T=1.0)}


def _rc_VC_G4() -> dict:
    out = {}
    for name, (cell, xis) in _G4_CELLS.items():
        out[name] = {"k_var": k_var(**cell), "k_vol": _t([k_vol(xi=x, **cell) for x in xis])}
    return out


def _rc_VC_G5() -> dict:
    kvar = k_var(**BASE)
    gaps = [kvar - k_vol(xi=x, **BASE) for x in _G5_XI]
    return {"gap": _t(gaps), "gap_over_xi2": _t([g / x**2 for g, x in zip(gaps, _G5_XI)]),
            "limit": gap_over_xi2_limit(**BASE)}


def _rc_VC_G6() -> dict:
    return {"ratio": _t([discrete_monitoring_ratio(n) for n in _G6_N]),
            "k_vol_discrete": _t([20.0 * discrete_monitoring_ratio(n) for n in _G6_N]),
            "bl_2sigma4_over_N": _t([bl_discrete_floor(0.2, n) for n in _G6_N])}


def _rc_VC_G8() -> dict:
    cell = {"kappa": 2.0, "theta": 0.04, "v0": 0.04, "T": 1.0}
    return {"atm_iv_volpts": _t([VOL_PTS * atm_iv(xi=x, **cell) for x in _G8_XI]),
            "k_vol": _t([k_vol(xi=x, **cell) for x in _G8_XI])}


def _rc_VC_G9() -> dict:
    cv = [cap_value(1.0, _G9_CAP, kappa=2.0, theta=0.04, xi=x, v0=0.04) for x in _G9_XI]
    return {"cap_value_c0.25": _t(cv),
            "cap_value_c0.25_var_pts": _t([VAR_PTS * v for v in cv]),
            "e_min_c0.25_xi1.2": capped_mean(1.0, _G9_CAP, kappa=2.0, theta=0.04, xi=1.2, v0=0.04),
            "e_min_c0.04": _t([capped_mean(1.0, _G9_CAP_MEAN, kappa=2.0, theta=0.04, xi=x, v0=0.04)
                               for x in _G9_XI])}


_RECOMPUTE = {"VC-G1": _rc_VC_G1, "VC-G2": _rc_VC_G2, "VC-G3": _rc_VC_G3, "VC-G4": _rc_VC_G4,
              "VC-G5": _rc_VC_G5, "VC-G6": _rc_VC_G6, "VC-G8": _rc_VC_G8, "VC-G9": _rc_VC_G9}
#: ids whose deterministic values ``recompute_golden`` regenerates (VC-G7 is MC documentation only)
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute the deterministic part of ``GOLDENS[gid].values`` (everything except "documentation")."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no deterministic values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
_STORED: dict[str, dict] = {'VC-G1': {'k_var': 20.0,
           'k_vol': (19.985155142530537,
                     19.94096420010191,
                     19.76943149917297,
                     19.162189952602535,
                     18.36081654606342,
                     17.5076365946158,
                     16.674607934318768,
                     15.891340768466097),
           'gap': (0.014844857469462625,
                   0.0590357998980906,
                   0.2305685008270295,
                   0.8378100473974648,
                   1.6391834539365817,
                   2.4923634053842,
                   3.325392065681232,
                   4.108659231533903)},
 'VC-G2': {'k_vol_bl': (19.985126704159594,
                        19.940506816638372,
                        19.76202726655348,
                        19.048109066213925,
                        17.858245398981335,
                        16.192436264855708,
                        14.050681663837043,
                        11.432981595925343),
           'sd_over_mean': (0.07713182440577274,
                            0.15426364881154547,
                            0.30852729762309095,
                            0.6170545952461819,
                            0.9255818928692726,
                            1.2341091904923638,
                            1.5426364881154542,
                            1.8511637857385452),
           'taylor_unreliable': (False, False, False, True, True, True, True, True),
           'max_bl_minus_exact_per_cell': (-8.615851250226569e-07,
                                           -4.660139924439477e-05,
                                           1.9592114597344334e-08,
                                           -1.5765634675091178e-05,
                                           -2.3506286055408054e-06,
                                           -2.8438370943462132e-05,
                                           -4.834384874641273e-07,
                                           -1.5215265893431251e-05),
           'leading_coef_k1_v0.09_T0.25': -3.479404449156093e-05,
           'leading_coef_k2_v0.04_T1': 0.045412732559910074},
 'VC-G3': {'var_int_v_xi0.4_v0_theta': 0.000609210197623087,
           'var_int_v_xi0.4_v0_0.09': 0.0010495534257879018,
           'mean_int_v': 0.04,
           'mean_int_v_v0_0.09': 0.06161661791908468},
 'VC-G4': {'v0_0.09': {'k_var': 24.82269484143184,
                       'k_vol': (24.769330137930908,
                                 24.03240536409976,
                                 22.307794319766945,
                                 20.49367188101293)},
           'T_0.25': {'k_var': 20.0,
                      'k_vol': (19.963636728310668,
                                19.433221402405184,
                                18.03606914037458,
                                16.47295195301423)},
           'kappa_1': {'k_var': 20.0, 'k_vol': (18.56791178874633, 16.145631215854294)}},
 'VC-G5': {'gap': (0.2305685008270295, 0.0590357998980906, 0.014844857469462625, 0.0037165491416288887),
           'gap_over_xi2': (5.764212520675737, 5.903579989809059, 5.937942987785049, 5.946478626606221),
           'limit': 5.949318336162955},
 'VC-G6': {'ratio': (0.9881702533158311, 0.9960397750724231, 0.9990084310412083),
           'k_vol_discrete': (19.763405066316622, 19.920795501448463, 19.980168620824166),
           'bl_2sigma4_over_N': (19.761904761904763, 19.92063492063492, 19.98015873015873)},
 'VC-G8': {'atm_iv_volpts': (19.153792013982724, 17.481919398643388, 15.847031694483796),
           'k_vol': (19.162189952602535, 17.5076365946158, 15.891340768466097)},
 'VC-G9': {'cap_value_c0.25': (3.321539630216086e-07, 0.0006109931327141979, 0.003543399523084377),
           'cap_value_c0.25_var_pts': (0.003321539630216086, 6.109931327141979, 35.43399523084377),
           'e_min_c0.25_xi1.2': 0.036456600476915624,
           'e_min_c0.04': (0.03064743678624774, 0.023757432184104574, 0.019206900881177196)}}
#: GOLDENS_LITERALS_END


def _v(gid: str, documentation: Mapping[str, Any] | None = None) -> dict:
    out = dict(_STORED.get(gid, {}))
    if documentation is not None:
        out["documentation"] = documentation
    return out


_G: list[Golden] = [
    Golden("VC-G1", {**BASE, "xi": VC_G1_XI}, _v("VC-G1"), "R-exact (VS-08)", ("VS-08", "VS-19"),
           "§10.2 VC-G1",
           "Exact K_vol = 100 E√X by the cancellation-free u-form (VC2); K_var = 20; the gap K_var − K_vol is "
           "the VS-19 Jensen gap (≥ 1.4e-2 vol pts on the grid). Architect re-ran ξ .1 / .4 / .8 / 1.2."),
    Golden("VC-G2", {**BASE, "xi": VC_G1_XI, "sign_grid": VC_G2_SIGN_GRID}, _v("VC-G2"),
           "Corrected (VS-08 clarification)", ("VS-08",), "§0.4, §10.2 VC-G2",
           "Brockhaus-Long with the exact Var X; taylor_unreliable when sd/mean ≥ 0.5 (from ξ .4). BL is not a "
           "one-sided bound: max(BL − exact) per sign-grid cell is positive (≈ 2e-8 vol pts) at κ 1, v0 .09, "
           "T .25, where the leading coefficient of exact − BL is negative (−3.5e-5·ξ⁴); +0.0454·ξ⁴ at the base "
           "cell. Tests allow BL ≤ exact + 1e-7 vol pts."),
    Golden("VC-G3", {**BASE, "xi": 0.4, "v0_alt": 0.09}, _v("VC-G3"), "R-exact (HP-03 form)", ("HP-03",),
           "§10.2 VC-G3",
           "Closed-form Var∫v (HP-03's form at v0 = θ) and E∫v; second methods: the quadrature and double "
           "integral of Cov(v_s, v_t), −d ln L/ds at 0, the Cauchy cumulants."),
    Golden("VC-G4", {k: {"cell": c, "xi": x} for k, (c, x) in _G4_CELLS.items()}, _v("VC-G4"), "Derived",
           ("VS-08",), "§10.2 VC-G4", "Exact K_vol on v0 ≠ θ, T .25 and κ 1 cells."),
    Golden("VC-G5", {**BASE, "xi": _G5_XI}, _v("VC-G5"), "Derived", ("VS-24",), "§10.2 VC-G5",
           "gap/ξ² → 100 V/(8 m^{3/2}) = 5.9493 vol pts (V = Var X at ξ 1); slope 2 in ξ; ξ = 0 gives K_vol = "
           "K_var exactly."),
    Golden("VC-G6", {"sigma": 0.2, "n_obs": _G6_N}, _v("VC-G6"), "Corrected (VS-24)", ("VS-24", "VS-08"),
           "§0.4, §10.2 VC-G6",
           "The χ floor of discretely monitored realized vol at ξ = 0 (VS-24) and Brockhaus-Long with "
           "Var(σ²_R) = 2σ⁴/N in var pts² (σ 20%)."),
    Golden("VC-G7", {**BASE, "xi": _G8_XI, "n_paths": 40_000, "n_steps": 200, "seeds": (2001, 2002),
                     "control_variate": "E X"},
           _v("VC-G7", {"reader_k_vol_cv": {0.4: ((19.15473, 0.00534), (19.16661, 0.00523)),
                                            0.8: ((17.50604, 0.01405), (17.51915, 0.01404)),
                                            1.2: ((15.90227, 0.02171), (15.90104, 0.02136))},
                        "band": "z <= z_B(6, .01) vs the exact K_vol"}),
           "MC", ("VS-08",), "§10.2 VC-G7",
           "Exact-CIR noncentral-χ² transitions, Simpson ∫v, E X as control variate; documentation only "
           "(numpy Generator streams are not promised across versions)."),
    Golden("VC-G8", {**BASE, "rho": 0.0, "S": 100.0, "K": 100.0, "r": 0.0, "q": 0.0, "xi": _G8_XI},
           _v("VC-G8", {"carr_lee_bound_volpts": {0.4: 0.05, 0.8: 0.05, 1.2: 0.06},
                        "vs10_atm_iv_xi0.8": 0.1748}),
           "R-exact (VS-10) / Derived", ("VS-10",), "§10.2 VC-G8",
           "ATM IV of the ρ = 0 Heston call (Lewis + brentq) vs exact K_vol (Carr-Lee): |ATM IV − K_vol| ≤ 0.05 "
           "vol pts for ξ ≤ .8, ≤ 0.06 at ξ 1.2."),
    Golden("VC-G9", {**BASE, "xi": _G9_XI, "cap": _G9_CAP, "cap_at_mean": _G9_CAP_MEAN, "contour": "2/c",
                     "contours_checked": ("1/c", "2/c", "5/c")},
           _v("VC-G9", {"reader_mc_e_min_c0.25_xi1.2": (0.03631883, 0.00027291),
                        "contour_spread_readers": 2.4e-13, "contour_spread_critic": 5e-15}),
           "Derived", ("VS-14",), "§10.2 VC-G9",
           "Bromwich E min(X, c) and cap value E X − E min(X, c); cap c = (2.5 × 20 vol pts)² = 0.25 decimal "
           "(the VS-14 cap level). Values < 1e-6 carry ≈ 5e-15 absolute error (F12): compare at atol 1e-13."),
]

#: every Appendix A id of this domain
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)

GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
