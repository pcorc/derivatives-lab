"""SABR reference implementations for the Phase 7 tests (sub-gate G0-sabr; contract §1.4).

Purpose
    The independent golden source for B5 (``dlab.vol.sabr`` and ``dlab.calibration.sabr``). Ported from the
    contract reader scripts ``p7_design/sabr_merton/sabr_ref.py``, ``probe1_formula.py``,
    ``probe2_exact_beta1.py``, ``probe2b_otm.py``, ``probe3_density.py``, ``probe3b_cross.py``,
    ``probe4_risks.py``, ``probe5_fit.py``, ``probe9_cubic_edge.py`` (parts a-c only), ``probe12_misc.py``,
    ``probe13_naive.py`` and the critic probes ``critic/r3_sabr.py``, ``critic/c_sabr.py``,
    ``critic/c_sabr_gamma.py``, ``critic2/t_sabr_w.py`` (contract Appendix B). numpy, scipy and the standard
    library only (``decimal`` for the 60-digit reference; mpmath is absent from both venvs); nothing here
    imports ``dlab``. Contents:

    * the Hagan (2002) lognormal Black vol with the cancellation-free z/x(z) of SB3 (series for
      |Re z| < 1e-6, ``log1p`` form, the rationalized branch for z < −1), complex-step capable; the naive
      log form (negative control); the S3 ATM vol; the correction factor and the SB4 breakdown codes;
    * the same formula, z/x(z), Black-76 and the normal cdf in 60-digit ``decimal.Decimal``;
    * the α-from-σ_ATM cubic with the SB5 / MS-35 branch rule (smallest positive real root below the first
      positive stationary point; NaN with ``"sigma_atm_above_branch_max"`` and the branch maximum, or
      ``"no_positive_root"``);
    * Black-76 (complex-step friendly through ``erfc``), its delta and vega;
    * SABR Greeks by the complex step (through the series branch at K = F, SB3) and, independently, by
      real central differences with the SB3 steps (σ_ATM-held risks by a brentq re-solve of α); the α-fixed
      gamma by a 60-digit ``Decimal`` second difference of the price (contract Appendix C F6: never a
      complex-step Δ differenced through numpy's complex ``log1p``);
    * the Breeden-Litzenberger density by a relative central second difference of the undiscounted call,
      the SB10 log-strike grid, linear zero crossings and negative intervals, the brentq root K* (SB-G11);
    * the backbone OLS (SB11), the Romano-Touzi conditional-mixing Monte Carlo for β = 1 (SB-G16), a
      brentq Black implied vol;
    * the SB-G12 / SB-G13 / SB-G14 reference fits (``scipy.optimize.least_squares`` with every CH3 keyword
      explicit) in ``"atm"`` and ``"free"`` mode with unit or vega weights, and classical / HC1 standard
      errors by the CH5 recipe.

Conventions
    Forward-based: F (forward), K (strike), T (ACT/365F years), r (continuous rate), DF = e^{−rT}. α, β, ρ, ν
    as in Hagan (2002); σ_B decimal vol; prices per unit of the forward's currency. Greeks are raw calculus
    with respect to F (deltas, gamma), σ_B (Black vega, per 1.00 of σ_B), σ_ATM (Hagan vega), α (per 1.00 of
    α, units F^{1−β}), ρ and ν (per 1.00); theta = ∂V/∂t = −∂V/∂T at fixed F and parameters (σ_B's
    T-dependence included); rho = ∂V/∂r at fixed F = −T·V. Calibration residuals r_i = √w_i (σ_model −
    σ_mkt) (CH2 ``"iv"`` space).

Equations (Hagan et al. 2002; spec SPEC_DERIVATIVES_LAB §3.9; contract SB3–SB6)
    σ_B = α / {(FK)^{(1−β)/2} [1 + (1−β)²L²/24 + (1−β)⁴L⁴/1920]} · z/x(z) · c,  L = ln(F/K)
    z = (ν/α)(FK)^{(1−β)/2} L,  x(z) = ln[(√(1 − 2ρz + z²) + z − ρ)/(1 − ρ)]
    c = 1 + [(1−β)²α²/(24(FK)^{1−β}) + ρβνα/(4(FK)^{(1−β)/2}) + (2 − 3ρ²)ν²/24]·T
    SB3: x = log1p([(z² − 2ρz)/(s + 1) + z]/(1 − ρ)), s = √(1 − 2ρz + z²); z < −1: x = ln((1+ρ)/(s − z + ρ));
         |Re z| < 1e-6: z/x = 1 − ρz/2 + (2 − 3ρ²)z²/12
    S3 (ATM): σ_ATM = (α/F^{1−β}) {1 + [(1−β)²α²/(24F^{2−2β}) + ρβνα/(4F^{1−β}) + (2 − 3ρ²)ν²/24]T}
    SB5: c3α³ + c2α² + c1α − σ_ATM F^{1−β} = 0, c3 = (1−β)²T/(24F^{2−2β}), c2 = ρβνT/(4F^{1−β}),
         c1 = 1 + (2 − 3ρ²)ν²T/24
    SB6: Δ_α = ∂B/∂F + vega_B ∂σ_B/∂F;  Δ_atm = Δ_α + vega_B ∂σ_B/∂α · (−(∂σ_ATM/∂F)/(∂σ_ATM/∂α));
         Δ_bartlett = Δ_α + vega_B ∂σ_B/∂α · ρν/F^β [X]
    SB7: vega_hagan = (∂V/∂α)/(∂σ_ATM/∂α); vega_proportional = vega_B σ_B/σ_ATM (MS-36)
    Romano-Touzi (β = 1): ln F_T | α-path ~ N(ln f + ρ(α_T − α_0)/ν − ρ²V/2 − (1−ρ²)V/2, (1−ρ²)V), V = ∫α²dt

Units
    Decimal vols, prices in forward currency units; no annualization or display scaling happens here.

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (SB-G1 … SB-G16) to its setup, its values
    (computed once with this module at full precision on numpy 2.5.5 / scipy 1.18.1; MC entries are
    documentation, never asserted as exact), provenance label, ERRATA ids, contract section and note.
    ``tests/infra/test_p7_oracle_sabr.py`` recomputes every deterministic value; tests compare against values
    these functions compute inside the test, never against the contract's printed digits.

Limitations
    The complex-step Greeks are exact at K = F (series branch) and for |z| ≳ 1e-2; for 1e-6 ≤ |z| ≲ 1e-2
    numpy's complex ``log1p`` is evaluated as log(1 + z) and its real part loses up to ~1e-13 relative at
    |z| 1e-4 (6e-9 at 1e-8; contract SB3), so second differences of complex-step deltas there are not golden
    sources: use ``gamma_alpha_fixed_decimal``. The 60-digit Decimal pricer is scalar and slow (≈ 1 ms per
    price); its normal cdf refuses |x| > 40. ``alpha_from_atm`` is scalar (``np.roots`` per call). The
    Romano-Touzi MC uses the trapezoid rule for V on the α grid (bias O(dt²), invisible at 512 steps) and
    requires ν > 0. The fits use ftol = xtol = gtol = 1e-15 (the reader probes'), not the CH3 defaults.

Sources: contract §1.4, §0.3 SB1–SB11, §6.2 (SB-G1 … SB-G16), Appendix A, Appendix B, Appendix C F6;
SPEC_DERIVATIVES_LAB §3.9, §6.8; Hagan, Kumar, Lesniewski, Woodward (2002) eq. (2.17a), (2.18), S2–S7;
ERRATA MS-09, MS-35, MS-36.
"""
from __future__ import annotations

import math
import warnings
from decimal import Decimal, localcontext
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import erfc, ndtr

__all__ = [
    "Z_SERIES", "DEC_PREC", "NU_MAX", "PENALTY_IV", "CS_STEP", "S1", "S2", "SB_G2_K_OVER_F", "SB_G2_RHOS",
    "SB_G2_Z", "SB_G2_Z_RHOS", "SB_G12_K_OVER_F", "SB_G12_EQUITY_K_OVER_F", "SB_G13_K_OVER_F",
    "zx_stable", "zx_naive", "zx_decimal", "correction_factor", "hagan_vol", "hagan_vol_naive",
    "hagan_vol_coded", "hagan_atm_vol", "hagan_vol_decimal", "hagan_vol_dec", "atm_cubic_coeffs",
    "alpha_from_atm", "black76", "black76_delta", "black76_vega", "black76_decimal", "ncdf_decimal",
    "price_decimal", "gamma_alpha_fixed_decimal", "complex_step", "sabr_greeks_cs", "sabr_greeks_fd",
    "bl_density", "density_grid", "linear_zero_crossings", "negative_intervals", "density_root",
    "backbone_ols", "implied_vol_undiscounted", "romano_touzi_beta1", "atm_iv_from_quotes", "iv_weights",
    "fit_atm_mode", "fit_free_mode", "ls_standard_errors", "sb_g14_noisy_smile",
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
]

#: |Re z| below which z/x(z) is evaluated by its series (contract SB3, ``vol.sabr.Z_SERIES``)
Z_SERIES = 1e-6
#: decimal digits of the high-precision reference (contract §0.1 D2)
DEC_PREC = 60
#: upper bound of ν in the fits (contract SB9)
NU_MAX = 5.0
#: CH2 penalty residual (vol units) for a non-finite model IV or α
PENALTY_IV = 1.0
#: complex-step size
CS_STEP = 1e-30

#: contract §6.2 parameter sets: (F, T, r, alpha, beta, rho, nu)
S1 = (100.0, 1.0, 0.03, 0.2, 1.0, -0.5, 0.5)
S2 = (0.05, 2.0, 0.0, 0.03, 0.5, -0.3, 0.4)

#: SB-G2 design (oracle-chosen; the contract states "a strike grid, |ρ| ≤ 0.999" and "z ∈ ±[1e-12, 3000]")
SB_G2_K_OVER_F = (0.25, 0.5, 0.8, 0.95, 0.999, 1.0, 1.001, 1.05, 1.25, 2.0, 4.0)
SB_G2_RHOS = (-0.999, -0.5, 0.0, 0.5, 0.999)
SB_G2_Z = tuple(s * m for m in (1e-12, 1e-9, 9.99e-7, 1.001e-6, 1e-5, 1e-3, 0.1, 1.0, 5.0, 30.0, 300.0, 3000.0)
                for s in (1.0, -1.0))
SB_G2_Z_RHOS = (-0.999, -0.7, -0.3, 0.0, 0.3, 0.7, 0.999)
#: SB-G12 strikes (K / f), MS-09 smile; SB-G12 equity strikes; SB-G13 narrow strikes
SB_G12_K_OVER_F = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 2.0)
SB_G12_EQUITY_K_OVER_F = (0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3)
SB_G13_K_OVER_F = (0.8, 0.9, 1.0, 1.1, 1.25)

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)


def _out(x):
    """0-d arrays become numpy scalars (float or complex); arrays pass through."""
    x = np.asarray(x)
    return x[()] if x.ndim == 0 else x


# ============================================================================================== #
# Hagan formula (numpy, real or complex)
# ============================================================================================== #
def zx_stable(z, rho):
    """z / x(z) without cancellation (contract SB3). Real or complex z / rho (complex step).

    The series branch is selected on |Re z| < Z_SERIES and evaluated by 1 − ρz/2 + (2 − 3ρ²)z²/12, so a
    complex step at K = F keeps the −ρz/2 term (the log form would drop it)."""
    z = np.asarray(z)
    rho = np.asarray(rho)
    dtype = complex if (np.iscomplexobj(z) or np.iscomplexobj(rho)) else float
    z, rho = np.broadcast_arrays(z.astype(dtype), rho.astype(dtype))
    with np.errstate(all="ignore"):
        small = np.abs(np.real(z)) < Z_SERIES
        zz = np.where(small, 1.0, z)
        s = np.sqrt(1.0 - 2.0 * rho * zz + zz * zz)
        x_pos = np.log1p(((zz * zz - 2.0 * rho * zz) / (s + 1.0) + zz) / (1.0 - rho))
        x_neg = np.log((1.0 + rho) / (s - zz + rho))
        x = np.where(np.real(zz) < -1.0, x_neg, x_pos)
        ratio = zz / x
        series = 1.0 - 0.5 * rho * z + (2.0 - 3.0 * rho * rho) / 12.0 * z * z
        out = np.where(small, series, ratio)
    return _out(out)


def zx_naive(z, rho):
    """The direct form z / ln[(√(1 − 2ρz + z²) + z − ρ)/(1 − ρ)] (negative control; MS-09 clarification)."""
    z = np.asarray(z, dtype=float)
    with np.errstate(all="ignore"):
        x = np.log((np.sqrt(1.0 - 2.0 * rho * z + z * z) + z - rho) / (1.0 - rho))
        return _out(z / x)


def correction_factor(K, F, T, alpha, beta, rho, nu):
    """c = 1 + [(1−β)²α²/(24(FK)^{1−β}) + ρβνα/(4(FK)^{(1−β)/2}) + (2 − 3ρ²)ν²/24]·T (SB4)."""
    K = np.asarray(K)
    omb = 1.0 - beta
    with np.errstate(all="ignore"):
        fkb = (F * K) ** (omb / 2.0)
        c = 1.0 + (omb**2 / 24.0 * alpha**2 / fkb**2 + rho * beta * nu * alpha / (4.0 * fkb)
                   + (2.0 - 3.0 * rho**2) / 24.0 * nu**2) * T
    return _out(c)


def hagan_vol(K, F, T, alpha, beta, rho, nu, *, zx=zx_stable):
    """Hagan (2002) eq. (2.17a) lognormal Black vol, raw (no breakdown guard). Real or complex inputs."""
    K = np.asarray(K)
    omb = 1.0 - beta
    with np.errstate(all="ignore"):
        lfk = np.log(F / K)
        fkb = (F * K) ** (omb / 2.0)
        denom = fkb * (1.0 + omb**2 / 24.0 * lfk**2 + omb**4 / 1920.0 * lfk**4)
        z = nu / alpha * fkb * lfk
        corr = 1.0 + (omb**2 / 24.0 * alpha**2 / fkb**2 + rho * beta * nu * alpha / (4.0 * fkb)
                      + (2.0 - 3.0 * rho**2) / 24.0 * nu**2) * T
        out = alpha / denom * np.asarray(zx(z, rho)) * corr
    return _out(out)


def hagan_vol_naive(K, F, T, alpha, beta, rho, nu):
    """Hagan vol with the naive z/x(z) everywhere, no series branch (the MS-09 negative control of probe1:
    off by ~1e-6 in vol at K = f(1 ± 1e-12); NaN at z = 0 exactly)."""
    return hagan_vol(K, F, T, alpha, beta, rho, nu, zx=zx_naive)


def hagan_vol_coded(K, F, T, alpha, beta, rho, nu):
    """Real Hagan vol with the SB4 guard: (vol, codes). A cell whose correction factor is ≤ 0 or whose σ_B is
    ≤ 0 / non-finite is NaN with ``"hagan_expansion_breakdown"``; NaN input gives ``"nan_input"``."""
    K = np.asarray(K, dtype=float)
    vol = np.asarray(hagan_vol(K, F, T, alpha, beta, rho, nu), dtype=float)
    fac = np.broadcast_to(np.asarray(correction_factor(K, F, T, alpha, beta, rho, nu), dtype=float), vol.shape)
    nan_in = np.broadcast_to(np.isnan(K) | bool(np.isnan([F, T, alpha, beta, rho, nu]).any()), vol.shape)
    with np.errstate(invalid="ignore"):
        bad = ~(fac > 0.0) | ~(vol > 0.0) | ~np.isfinite(vol)
    codes = np.where(nan_in, "nan_input", np.where(bad, "hagan_expansion_breakdown", "ok"))
    out = np.where(nan_in | bad, np.nan, vol)
    return _out(out), _out(codes)


def hagan_atm_vol(F, T, alpha, beta, rho, nu):
    """S3 closed ATM form σ_ATM = (α/F^{1−β}){1 + [...]T}. Real or complex inputs."""
    omb = 1.0 - beta
    with np.errstate(all="ignore"):
        fb = np.asarray(F) ** omb
        out = alpha / fb * (1.0 + (omb**2 / 24.0 * alpha**2 / fb**2 + rho * beta * alpha * nu / (4.0 * fb)
                                   + (2.0 - 3.0 * rho**2) / 24.0 * nu**2) * T)
    return _out(out)


# ============================================================================================== #
# 60-digit Decimal reference
# ============================================================================================== #
def _D(x) -> Decimal:
    """Exact Decimal of a binary float (so the reference sees exactly the numpy input)."""
    return x if isinstance(x, Decimal) else Decimal(float(x))


_PI_CACHE: dict[int, Decimal] = {}


def _dec_pi(prec: int) -> Decimal:
    """π by Machin's formula at ``prec`` digits (+10 guard digits)."""
    if prec not in _PI_CACHE:
        with localcontext() as ctx:
            ctx.prec = prec + 10

            def arctan_inv(n: int) -> Decimal:
                x = Decimal(n)
                x2 = x * x
                t = 1 / x
                s = Decimal(0)
                k = 0
                eps = Decimal(10) ** (-(prec + 12))
                while True:
                    term = t / (2 * k + 1)
                    if term < eps:
                        break
                    s += term if k % 2 == 0 else -term
                    t /= x2
                    k += 1
                return s

            p = 4 * (4 * arctan_inv(5) - arctan_inv(239))
        _PI_CACHE[prec] = p
    return _PI_CACHE[prec]


def zx_decimal(z, rho, *, prec: int = DEC_PREC) -> Decimal:
    """z / x(z) in ``prec``-digit Decimal, direct log form (exact enough at 60 digits); z = 0 gives 1."""
    with localcontext() as ctx:
        ctx.prec = prec
        z, rho = _D(z), _D(rho)
        if z == 0:
            return Decimal(1)
        one = Decimal(1)
        x = (((one - 2 * rho * z + z * z).sqrt() + z - rho) / (one - rho)).ln()
        return z / x


def hagan_vol_decimal(K, F, T, alpha, beta, rho, nu, *, prec: int = DEC_PREC) -> Decimal:
    """Hagan (2.17a) in ``prec``-digit Decimal (the same algebra, direct log form of x(z))."""
    with localcontext() as ctx:
        ctx.prec = prec
        K, F, T, alpha, beta, rho, nu = (_D(v) for v in (K, F, T, alpha, beta, rho, nu))
        one = Decimal(1)
        lfk = (F / K).ln()
        omb = one - beta
        fkb = (omb / 2 * (F * K).ln()).exp()
        denom = fkb * (one + omb**2 / 24 * lfk**2 + omb**4 / 1920 * lfk**4)
        z = nu / alpha * fkb * lfk
        zx = zx_decimal(z, rho, prec=prec)
        corr = one + (omb**2 / 24 * alpha**2 / fkb**2 + rho * beta * nu * alpha / (4 * fkb)
                      + (2 - 3 * rho**2) / 24 * nu**2) * T
        return alpha / denom * zx * corr


def hagan_vol_dec(K, F, T, alpha, beta, rho, nu) -> float:
    """``hagan_vol_decimal`` rounded to float."""
    return float(hagan_vol_decimal(K, F, T, alpha, beta, rho, nu))


def ncdf_decimal(x, *, prec: int = DEC_PREC) -> Decimal:
    """Φ(x) in Decimal: Φ(x) = ½ + φ(x)·Σ x^{2n+1}/(2n+1)!! for x ≥ 0 (positive terms), 1 − Φ(−x) else."""
    with localcontext() as ctx:
        ctx.prec = prec + 10
        x = _D(x)
        if abs(x) > 40:
            raise ValueError("ncdf_decimal: |x| > 40 is outside the reference's range")
        neg = x < 0
        x = -x if neg else x
        x2 = x * x
        term = x
        s = x
        n = 0
        eps = Decimal(10) ** (-(prec + 8))
        while True:
            n += 1
            term = term * x2 / (2 * n + 1)
            s += term
            if term <= eps * s or term == 0:
                break
        pdf = (-x2 / 2).exp() / (2 * _dec_pi(prec)).sqrt()
        p = Decimal(1) / 2 + pdf * s
        p = 1 - p if neg else p
    with localcontext() as ctx:
        ctx.prec = prec
        return +p


def black76_decimal(F, K, T, r, sigma, right: str = "call", *, prec: int = DEC_PREC) -> Decimal:
    """Black-76 present value in Decimal: DF·w·(F Φ(w d1) − K Φ(w d2))."""
    w = _right_sign(right)
    with localcontext() as ctx:
        ctx.prec = prec
        F, K, T, r, sigma = (_D(v) for v in (F, K, T, r, sigma))
        s = sigma * T.sqrt()
        d1 = (F / K).ln() / s + s / 2
        d2 = d1 - s
        df = (-r * T).exp()
        return df * w * (F * ncdf_decimal(w * d1, prec=prec) - K * ncdf_decimal(w * d2, prec=prec))


def price_decimal(F, K, T, r, alpha, beta, rho, nu, right: str = "call", *, prec: int = DEC_PREC) -> Decimal:
    """SABR price in Decimal: Black-76 at the Decimal Hagan σ_B."""
    sig = hagan_vol_decimal(K, F, T, alpha, beta, rho, nu, prec=prec)
    return black76_decimal(F, K, T, r, sig, right, prec=prec)


def gamma_alpha_fixed_decimal(F, K, T, r, alpha, beta, rho, nu, right: str = "call", *,
                              h_rel: float = 1e-5, prec: int = DEC_PREC) -> float:
    """α-fixed gamma ∂²V/∂F² (σ_B moving with F) by a 60-digit central second difference of the price,
    h = h_rel·F (contract SB-G8; Appendix C F6)."""
    with localcontext() as ctx:
        ctx.prec = prec
        F = _D(F)
        h = Decimal(repr(float(h_rel))) * F

        def V(f):
            return price_decimal(f, K, T, r, alpha, beta, rho, nu, right, prec=prec)

        return float((V(F + h) - 2 * V(F) + V(F - h)) / (h * h))


# ============================================================================================== #
# alpha from sigma_ATM (SB5, MS-35)
# ============================================================================================== #
def atm_cubic_coeffs(sigma_atm, F, T, beta, rho, nu) -> np.ndarray:
    """[c3, c2, c1, c0] of c3α³ + c2α² + c1α + c0 = 0, c0 = −σ_ATM F^{1−β} (SB5)."""
    omb = 1.0 - beta
    fb = F**omb
    return np.array([omb**2 * T / (24.0 * fb**2), rho * beta * nu * T / (4.0 * fb),
                     1.0 + (2.0 - 3.0 * rho**2) * nu**2 * T / 24.0, -sigma_atm * fb])


def _strip(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=float)
    while c.size > 1 and c[0] == 0.0:
        c = c[1:]
    return c


def alpha_from_atm(sigma_atm, F, T, beta, rho, nu) -> dict:
    """SB5 / MS-35 root rule (scalar). Returns {alpha, code, roots, alpha_crit, branch_max, coeffs}.

    The root is the smallest positive real root (|Im| ≤ 1e-10·|root|) strictly below α_crit, the smallest
    positive stationary point of g(α) = c3α³ + c2α² + c1α (∞ if none). Otherwise NaN with
    ``"sigma_atm_above_branch_max"`` (α_crit finite; branch_max = g(α_crit)/F^{1−β}) or
    ``"no_positive_root"``. Exactly-zero leading coefficients are dropped (quadratic at β = 1, linear at
    β = 1 and ρν = 0)."""
    coeffs = atm_cubic_coeffs(sigma_atm, F, T, beta, rho, nu)
    c = _strip(coeffs)
    roots = np.roots(c) if c.size > 1 else np.array([], dtype=complex)
    g = coeffs[:3]
    dg = _strip(np.array([3.0 * g[0], 2.0 * g[1], g[2]]))
    stat = np.roots(dg) if dg.size > 1 else np.array([], dtype=complex)
    stat_real = stat[np.abs(stat.imag) <= 1e-10 * np.abs(stat)].real
    stat_pos = stat_real[stat_real > 0.0]
    alpha_crit = float(stat_pos.min()) if stat_pos.size else math.inf
    fb = F ** (1.0 - beta)
    branch_max = (float((g[0] * alpha_crit**3 + g[1] * alpha_crit**2 + g[2] * alpha_crit) / fb)
                  if math.isfinite(alpha_crit) else math.inf)
    real = roots[np.abs(roots.imag) <= 1e-10 * np.abs(roots)].real
    ok = real[(real > 0.0) & (real < alpha_crit)]
    if ok.size:
        alpha, code = float(ok.min()), "ok"
    else:
        alpha = math.nan
        code = "sigma_atm_above_branch_max" if math.isfinite(alpha_crit) else "no_positive_root"
    return {"alpha": alpha, "code": code, "roots": roots, "alpha_crit": alpha_crit, "branch_max": branch_max,
            "coeffs": coeffs}


# ============================================================================================== #
# Black-76
# ============================================================================================== #
def _right_sign(right: str) -> int:
    if right not in ("call", "put"):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return 1 if right == "call" else -1


def _ncdf(x):
    return 0.5 * erfc(-x / _SQRT2)


def black76(F, K, T, r, sigma, right: str = "call"):
    """Black-76 present value DF·w·(F N(w d1) − K N(w d2)); complex-step friendly (N through ``erfc``)."""
    w = _right_sign(right)
    with np.errstate(all="ignore"):
        s = sigma * np.sqrt(T)
        d1 = np.log(F / np.asarray(K)) / s + 0.5 * s
        d2 = d1 - s
        return _out(np.exp(-r * T) * w * (F * _ncdf(w * d1) - K * _ncdf(w * d2)))


def black76_delta(F, K, T, r, sigma, right: str = "call"):
    """∂B/∂F at fixed σ: DF·N(d1) (call), DF·(N(d1) − 1) (put)."""
    w = _right_sign(right)
    s = sigma * np.sqrt(T)
    d1 = np.log(F / np.asarray(K, dtype=float)) / s + 0.5 * s
    return _out(np.exp(-r * T) * (ndtr(d1) - (0.0 if w == 1 else 1.0)))


def black76_vega(F, K, T, r, sigma):
    """∂B/∂σ per 1.00 of σ: DF·F·φ(d1)·√T (call = put)."""
    s = sigma * np.sqrt(T)
    d1 = np.log(F / np.asarray(K, dtype=float)) / s + 0.5 * s
    return _out(np.exp(-r * T) * F * np.exp(-0.5 * d1 * d1) / _SQRT2PI * np.sqrt(T))


# ============================================================================================== #
# Greeks
# ============================================================================================== #
def complex_step(fun, x: float, h: float = CS_STEP) -> float:
    """Im f(x + ih)/h."""
    return float(np.imag(fun(x + 1j * h)) / h)


def sabr_greeks_cs(F, K, T, r, alpha, beta, rho, nu, right: str = "call") -> dict:
    """SABR Greeks by the complex step (probe4_risks / probe9 port; through the series branch at K = F).

    Keys: sigma_B, sigma_atm, price, delta_sticky_strike (Black), delta_alpha_fixed, delta_atm_fixed,
    delta_bartlett, vega_black, vega_alpha (∂V/∂α), vega_hagan, vega_proportional, rho_risk, nu_risk
    (α held), rho_risk_atm, nu_risk_atm (σ_ATM held, implicit-function form), theta (−∂V/∂T at fixed F),
    rho (∂V/∂r at fixed F), dsigma_dF, dsigma_dalpha, datm_dF, datm_dalpha."""
    sB = float(np.real(hagan_vol(K, F, T, alpha, beta, rho, nu)))
    V = float(np.real(black76(F, K, T, r, sB, right)))
    dVdF = complex_step(lambda x: black76(x, K, T, r, sB, right), F)
    vegaB = complex_step(lambda s: black76(F, K, T, r, s, right), sB)
    dsdF = complex_step(lambda x: hagan_vol(K, x, T, alpha, beta, rho, nu), F)
    dsda = complex_step(lambda x: hagan_vol(K, F, T, x, beta, rho, nu), alpha)
    dsdr = complex_step(lambda x: hagan_vol(K, F, T, alpha, beta, x, nu), rho)
    dsdn = complex_step(lambda x: hagan_vol(K, F, T, alpha, beta, rho, x), nu)
    datm_dF = complex_step(lambda x: hagan_atm_vol(x, T, alpha, beta, rho, nu), F)
    datm_da = complex_step(lambda x: hagan_atm_vol(F, T, x, beta, rho, nu), alpha)
    datm_dr = complex_step(lambda x: hagan_atm_vol(F, T, alpha, beta, x, nu), rho)
    datm_dn = complex_step(lambda x: hagan_atm_vol(F, T, alpha, beta, rho, x), nu)
    s_atm = float(np.real(hagan_atm_vol(F, T, alpha, beta, rho, nu)))
    d_alpha = dVdF + vegaB * dsdF
    d_atm = d_alpha + vegaB * dsda * (-datm_dF / datm_da)
    d_bart = d_alpha + vegaB * dsda * rho * nu / F**beta
    vega_alpha = vegaB * dsda

    def V_T(t):
        return black76(F, K, t, r, hagan_vol(K, F, t, alpha, beta, rho, nu), right)

    theta = -complex_step(V_T, T)
    rho_rate = complex_step(lambda x: black76(F, K, T, x, sB, right), r)
    return {"sigma_B": sB, "sigma_atm": s_atm, "price": V, "delta_sticky_strike": dVdF,
            "delta_alpha_fixed": d_alpha, "delta_atm_fixed": d_atm, "delta_bartlett": d_bart,
            "vega_black": vegaB, "vega_alpha": vega_alpha, "vega_hagan": vega_alpha / datm_da,
            "vega_proportional": vegaB * sB / s_atm, "rho_risk": vegaB * dsdr, "nu_risk": vegaB * dsdn,
            "rho_risk_atm": vegaB * (dsdr - dsda * datm_dr / datm_da),
            "nu_risk_atm": vegaB * (dsdn - dsda * datm_dn / datm_da), "theta": theta, "rho": rho_rate,
            "dsigma_dF": dsdF, "dsigma_dalpha": dsda, "datm_dF": datm_dF, "datm_dalpha": datm_da}


def sabr_greeks_fd(F, K, T, r, alpha, beta, rho, nu, right: str = "call") -> dict:
    """The same Greeks by real central differences with the SB3 steps (h_F = 1e-4·F, h_α = 1e-4·α,
    h_ρ = h_ν = 1e-4; ρ ± h kept inside (−1, 1), ν − h ≥ 0 one-sided; the actual step as denominator).
    σ_ATM-held risks re-solve α by brentq at each bumped (ρ, ν) (c_sabr port). Independent of the complex
    step; uses the closed Black-76 delta / vega."""
    def sig(K_=K, F_=F, T_=T, a_=alpha, r_=rho, n_=nu):
        return float(hagan_vol(K_, F_, T_, a_, beta, r_, n_))

    def atm(F_=F, a_=alpha, r_=rho, n_=nu):
        return float(hagan_atm_vol(F_, T, a_, beta, r_, n_))

    def cd(fun, x, h, lo=-math.inf, hi=math.inf):
        xp, xm = min(x + h, hi), max(x - h, lo)
        return (fun(xp) - fun(xm)) / (xp - xm)

    sB = sig()
    V = float(black76(F, K, T, r, sB, right))
    vegaB = float(black76_vega(F, K, T, r, sB))
    dVdF = float(black76_delta(F, K, T, r, sB, right))
    hF, ha, hp = 1e-4 * F, 1e-4 * alpha, 1e-4
    rho_lo, rho_hi = -1.0 + 1e-12, 1.0 - 1e-12
    dsdF = cd(lambda x: sig(F_=x), F, hF)
    dsda = cd(lambda x: sig(a_=x), alpha, ha)
    dsdr = cd(lambda x: sig(r_=x), rho, hp, rho_lo, rho_hi)
    dsdn = cd(lambda x: sig(n_=x), nu, hp, 0.0)
    datm_dF = cd(lambda x: atm(F_=x), F, hF)
    datm_da = cd(lambda x: atm(a_=x), alpha, ha)
    s_atm = atm()
    d_alpha = dVdF + vegaB * dsdF
    d_atm = d_alpha + vegaB * dsda * (-datm_dF / datm_da)
    d_bart = d_alpha + vegaB * dsda * rho * nu / F**beta

    def price_at(a_, r_, n_):
        return float(black76(F, K, T, r, sig(a_=a_, r_=r_, n_=n_), right))

    def solve_alpha(r_, n_):
        return brentq(lambda a_: atm(a_=a_, r_=r_, n_=n_) - s_atm, 0.5 * alpha, 1.5 * alpha, xtol=1e-16,
                      rtol=4 * np.finfo(float).eps, maxiter=500)

    rho_risk = cd(lambda x: price_at(alpha, x, nu), rho, hp, rho_lo, rho_hi)
    nu_risk = cd(lambda x: price_at(alpha, rho, x), nu, hp, 0.0)
    rho_risk_atm = cd(lambda x: price_at(solve_alpha(x, nu), x, nu), rho, hp, rho_lo, rho_hi)
    nu_risk_atm = cd(lambda x: price_at(solve_alpha(rho, x), rho, x), nu, hp, 0.0)
    hT = 1e-5 * T
    theta = -cd(lambda t: float(black76(F, K, t, r, sig(T_=t), right)), T, hT, 0.0)
    return {"sigma_B": sB, "sigma_atm": s_atm, "price": V, "delta_sticky_strike": dVdF,
            "delta_alpha_fixed": d_alpha, "delta_atm_fixed": d_atm, "delta_bartlett": d_bart,
            "vega_black": vegaB, "vega_alpha": vegaB * dsda, "vega_hagan": vegaB * dsda / datm_da,
            "vega_proportional": vegaB * sB / s_atm, "rho_risk": rho_risk, "nu_risk": nu_risk,
            "rho_risk_atm": rho_risk_atm, "nu_risk_atm": nu_risk_atm, "theta": theta, "rho": -T * V,
            "dsigma_dF": dsdF, "dsigma_dalpha": dsda, "datm_dF": datm_dF, "datm_dalpha": datm_da}


# ============================================================================================== #
# density (SB10, SB-G11)
# ============================================================================================== #
def _undiscounted_call(F, K, T, sigma):
    s = sigma * np.sqrt(T)
    with np.errstate(all="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
        return F * ndtr(d1) - K * ndtr(d1 - s)


def bl_density(K, F, T, alpha, beta, rho, nu, *, rel: float = 1e-4):
    """Breeden-Litzenberger density ∂²c/∂K² of the undiscounted call at the Hagan vol (= e^{rT}∂²C/∂K²),
    relative central second difference h = rel·K (probe3 / r3_sabr port)."""
    K = np.asarray(K, dtype=float)
    h = rel * K

    def c(k):
        return _undiscounted_call(F, k, T, np.asarray(hagan_vol(k, F, T, alpha, beta, rho, nu), dtype=float))

    return _out((c(K + h) - 2.0 * c(K) + c(K - h)) / (h * h))


def density_grid(F, T, alpha, beta, rho, nu, *, span: float = 6.0, n: int = 401, rel: float = 1e-4):
    """The SB10 grid K = F·exp(linspace(−span·s, span·s, n)), s = σ_ATM√T, and the density on it."""
    s = float(hagan_atm_vol(F, T, alpha, beta, rho, nu)) * math.sqrt(T)
    K = F * np.exp(np.linspace(-span * s, span * s, n))
    return K, np.asarray(bl_density(K, F, T, alpha, beta, rho, nu, rel=rel), dtype=float)


def linear_zero_crossings(K, d) -> np.ndarray:
    """Linearly interpolated zero crossings of d between adjacent nodes of opposite strict sign."""
    K = np.asarray(K, dtype=float)
    d = np.asarray(d, dtype=float)
    i = np.flatnonzero(np.sign(d[:-1]) * np.sign(d[1:]) < 0)
    return K[i] - d[i] * (K[i + 1] - K[i]) / (d[i + 1] - d[i])


def negative_intervals(K, d) -> tuple[tuple[float, float], ...]:
    """Maximal runs of d < 0, ends at the linear zero crossings (a grid end when the run touches it)."""
    K = np.asarray(K, dtype=float)
    d = np.asarray(d, dtype=float)
    neg = d < 0
    out = []
    i = 0
    n = K.size
    while i < n:
        if not neg[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and neg[j + 1]:
            j += 1
        lo = K[0] if i == 0 else K[i - 1] - d[i - 1] * (K[i] - K[i - 1]) / (d[i] - d[i - 1])
        hi = K[-1] if j == n - 1 else K[j] - d[j] * (K[j + 1] - K[j]) / (d[j + 1] - d[j])
        out.append((float(lo), float(hi)))
        i = j + 1
    return tuple(out)


def density_root(F, T, alpha, beta, rho, nu, lo, hi, *, rel: float = 1e-4) -> float:
    """brentq root of the FD density in [lo, hi] (SB-G11 K*; xtol 1e-14)."""
    return float(brentq(lambda k: float(bl_density(np.array([k]), F, T, alpha, beta, rho, nu, rel=rel)[0]),
                        lo, hi, xtol=1e-14))


# ============================================================================================== #
# backbone (SB11), Romano-Touzi (SB-G16)
# ============================================================================================== #
def backbone_ols(F, sigma_atm) -> dict:
    """OLS of ln σ_ATM on ln F: β̂ = 1 + slope, classical SE of the slope (s² = SSR/(n − 2)), intercept, n."""
    x = np.log(np.asarray(F, dtype=float))
    y = np.log(np.asarray(sigma_atm, dtype=float))
    n = x.size
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    slope = float(((x - xm) * (y - ym)).sum() / sxx)
    icpt = float(ym - slope * xm)
    resid = y - icpt - slope * x
    se = math.sqrt(float(resid @ resid) / (n - 2) / sxx) if n > 2 else math.nan
    return {"beta": 1.0 + slope, "se": se, "intercept": icpt, "n": int(n)}


def implied_vol_undiscounted(price, F, K, T, right: str = "call", *, lo=1e-6, hi=5.0) -> float:
    """Black implied vol of an undiscounted price by brentq (xtol 1e-15)."""
    w = _right_sign(right)

    def f(v):
        c = float(_undiscounted_call(F, K, T, v))
        return (c if w == 1 else c - (F - K)) - price

    return float(brentq(f, lo, hi, xtol=1e-15))


def romano_touzi_beta1(f, T, alpha, rho, nu, K, *, n_paths: int, n_steps: int, seed, batch: int = 20_000) -> dict:
    """Exact β = 1 SABR by conditional mixing (Romano-Touzi; probe2b port): OTM (put for K < f, call
    otherwise) undiscounted prices, antithetic α paths, trapezoid V, pair-averaged SEs, brentq IVs.

    ``seed`` is an int or a Generator; ``n_paths`` must be a multiple of the (even) ``batch``."""
    if nu <= 0:
        raise ValueError("romano_touzi_beta1 needs nu > 0")
    if batch % 2 or n_paths % batch:
        raise ValueError("n_paths must be a multiple of an even batch")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    w = np.where(K < f, -1.0, 1.0)
    dt = T / n_steps
    t = np.arange(1, n_steps + 1) * dt
    acc = np.zeros(K.size)
    acc2 = np.zeros(K.size)
    cnt = 0
    h = batch // 2
    for _ in range(n_paths // batch):
        Z = rng.standard_normal((h, n_steps))
        Z = np.vstack([Z, -Z])
        W = np.cumsum(Z * math.sqrt(dt), axis=1)
        al = np.hstack([np.full((batch, 1), alpha), alpha * np.exp(nu * W - 0.5 * nu**2 * t)])
        a2 = al * al
        V = dt * (a2[:, 1:-1].sum(axis=1) + 0.5 * (a2[:, 0] + a2[:, -1]))
        Feff = f * np.exp(rho * (al[:, -1] - alpha) / nu - 0.5 * rho**2 * V)
        s = np.sqrt((1.0 - rho**2) * V)
        d1 = np.log(Feff[:, None] / K[None, :]) / s[:, None] + 0.5 * s[:, None]
        pay = w * (Feff[:, None] * ndtr(w * d1) - K[None, :] * ndtr(w * (d1 - s[:, None])))
        Y = 0.5 * (pay[:h] + pay[h:])
        acc += Y.sum(axis=0)
        acc2 += (Y * Y).sum(axis=0)
        cnt += h
    mean = acc / cnt
    se = np.sqrt(np.maximum(acc2 / cnt - mean**2, 0.0) / (cnt - 1))
    iv = np.array([implied_vol_undiscounted(m, f, k, T, "call" if wi > 0 else "put")
                   for m, k, wi in zip(mean, K, w)])
    vega = f * np.exp(-0.5 * (np.log(f / K) / (iv * math.sqrt(T)) + 0.5 * iv * math.sqrt(T)) ** 2) / _SQRT2PI \
        * math.sqrt(T)
    return {"price": mean, "se": se, "iv": iv, "se_iv": se / vega, "right": np.where(w > 0, "call", "put")}


# ============================================================================================== #
# fits (SB-G12 … SB-G14)
# ============================================================================================== #
def atm_iv_from_quotes(K, vols, F) -> float:
    """ATM IV from quotes: linear in k = ln(K/F) between the two nodes bracketing k = 0 (an exact node wins)."""
    k = np.log(np.asarray(K, dtype=float) / F)
    v = np.asarray(vols, dtype=float)
    o = np.argsort(k)
    k, v = k[o], v[o]
    exact = np.flatnonzero(np.abs(k) <= 1e-14)
    if exact.size:
        return float(v[exact[0]])
    j = int(np.searchsorted(k, 0.0))
    if j == 0 or j == k.size:
        raise ValueError("k = 0 is not bracketed by the quotes")
    return float(v[j - 1] + (v[j] - v[j - 1]) * (0.0 - k[j - 1]) / (k[j] - k[j - 1]))


def iv_weights(K, F, T, vols, kind: str) -> np.ndarray:
    """SF5 weights: ``"unit"`` 1/n; ``"vega"`` Black vega (per 1.00 σ, at the given vols) / Σ vega."""
    K = np.asarray(K, dtype=float)
    if kind == "unit":
        return np.full(K.size, 1.0 / K.size)
    if kind == "vega":
        v = np.asarray(black76_vega(F, K, T, 0.0, np.asarray(vols, dtype=float)), dtype=float)
        return v / v.sum()
    raise ValueError(f"unknown weights kind {kind!r}")


def _lsq(res, x0, lb, ub, *, max_nfev: int = 2000):
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    x0 = np.asarray(x0, dtype=float).copy()
    span = np.where(np.isfinite(ub - lb), ub - lb, 1.0)
    x0 = np.clip(x0, lb + 1e-10 * span, ub - 1e-10 * span)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        with np.errstate(all="ignore"):
            return least_squares(res, x0, jac="2-point", bounds=(lb, ub), method="trf", x_scale="jac",
                                 loss="linear", f_scale=1.0, ftol=1e-15, xtol=1e-15, gtol=1e-15,
                                 max_nfev=max_nfev, diff_step=None, verbose=0)


def _weights(K, F, T, vols, weights) -> np.ndarray:
    if isinstance(weights, str):
        return iv_weights(K, F, T, vols, weights)
    w = np.asarray(weights, dtype=float)
    return w / w.sum()


def fit_atm_mode(K, vols, F, T, beta, sigma_atm, *, weights="unit", x0=(0.0, 0.5), nu_max: float = NU_MAX) -> dict:
    """``"atm"`` mode reference fit: free (ρ, ν) on [−0.999, 0.999] × [0, ν_max], α = alpha_from_atm(σ_ATM)
    inside the residual r = √w (σ_B − vol); a NaN α or σ_B gives the CH2 penalty √w·1.0 (r3_sabr port)."""
    K = np.asarray(K, dtype=float)
    vols = np.asarray(vols, dtype=float)
    sw = np.sqrt(_weights(K, F, T, vols, weights))

    def model(p):
        a = alpha_from_atm(sigma_atm, F, T, beta, p[0], p[1])["alpha"]
        if not math.isfinite(a):
            return a, np.full(K.shape, np.nan)
        return a, np.asarray(hagan_vol(K, F, T, a, beta, p[0], p[1]), dtype=float)

    def res(p):
        _, m = model(p)
        r = sw * (m - vols)
        return np.where(np.isfinite(r), r, sw * PENALTY_IV)

    sol = _lsq(res, x0, [-0.999, 0.0], [0.999, nu_max])
    a, m = model(sol.x)
    d = m - vols
    return {"alpha": float(a), "rho": float(sol.x[0]), "nu": float(sol.x[1]), "div": d,
            "max_abs_div": float(np.max(np.abs(d))), "residuals": res(sol.x), "success": bool(sol.success)}


def ls_standard_errors(res, x, lb, ub, *, names: Sequence[str] | None = None) -> dict:
    """CH5 standard errors at a least-squares solution of the weighted residual function ``res``.

    Parameters within 1e-10·(ub − lb) of a bound are snapped onto it and get SE NaN. J by central differences
    h_j = 1e-5·max(|x_j|, 1e-3·(ub_j − lb_j)) (one-sided against a bound; the actual step as denominator).
    classical: s² = SSR/(n − p)·(JᵀJ)⁻¹; HC1: (JᵀJ)⁻¹Jᵀdiag(r²)J(JᵀJ)⁻¹·n/(n − p), r the weighted residual."""
    x = np.asarray(x, dtype=float).copy()
    lb = np.asarray(lb, dtype=float)
    ub = np.asarray(ub, dtype=float)
    span = np.where(np.isfinite(ub - lb), ub - lb, np.inf)
    at_lb = x - lb <= 1e-10 * span
    at_ub = ub - x <= 1e-10 * span
    x = np.where(at_lb, lb, np.where(at_ub, ub, x))
    free = ~(at_lb | at_ub)
    r0 = np.asarray(res(x), dtype=float)
    n = r0.size
    cols = []
    for j in np.flatnonzero(free):
        scale = 1e-3 * span[j] if np.isfinite(span[j]) else 1e-3
        h = 1e-5 * max(abs(x[j]), scale)
        xp, xm = x.copy(), x.copy()
        xp[j] = min(x[j] + h, ub[j])
        xm[j] = max(x[j] - h, lb[j])
        cols.append((np.asarray(res(xp)) - np.asarray(res(xm))) / (xp[j] - xm[j]))
    J = np.column_stack(cols) if cols else np.zeros((n, 0))
    p = J.shape[1]
    B = np.linalg.inv(J.T @ J)
    cl = (r0 @ r0) / (n - p) * B if n > p else np.full((p, p), np.nan)
    hc1 = B @ (J.T * r0**2) @ J @ B * n / (n - p) if n > p else np.full((p, p), np.nan)

    def full(cov):
        out = np.full((x.size, x.size), np.nan)
        idx = np.flatnonzero(free)
        out[np.ix_(idx, idx)] = cov
        se = np.sqrt(np.diag(out))
        return out, se, out / np.outer(se, se)

    cov_c, se_c, corr_c = full(cl)
    cov_h, se_h, corr_h = full(hc1)
    return {"x": x, "J": J, "residuals": r0, "free": free, "cov_classical": cov_c, "se_classical": se_c,
            "corr_classical": corr_c, "cov_hc1": cov_h, "se_hc1": se_h, "corr_hc1": corr_h,
            "names": tuple(names) if names is not None else None}


def fit_free_mode(K, vols, F, T, beta, *, weights="unit", x0, sigma_atm=None, nu_max: float = NU_MAX) -> dict:
    """``"free"`` mode reference fit of (α, ρ, ν) with r = √w (σ_B − vol). Bounds (SB9): α in
    [1e-3, 10]·σ_ATM·F^{1−β} (σ_ATM from the quotes when None), ρ [−0.999, 0.999], ν [0, ν_max]. Returns the
    estimate, the unweighted IV errors and the CH5 classical / HC1 SEs and correlations."""
    K = np.asarray(K, dtype=float)
    vols = np.asarray(vols, dtype=float)
    sw = np.sqrt(_weights(K, F, T, vols, weights))
    s_atm = atm_iv_from_quotes(K, vols, F) if sigma_atm is None else float(sigma_atm)
    a_scale = s_atm * F ** (1.0 - beta)
    lb = [1e-3 * a_scale, -0.999, 0.0]
    ub = [10.0 * a_scale, 0.999, nu_max]

    def res(p):
        r = sw * (np.asarray(hagan_vol(K, F, T, p[0], beta, p[1], p[2]), dtype=float) - vols)
        return np.where(np.isfinite(r), r, sw * PENALTY_IV)

    sol = _lsq(res, x0, lb, ub)
    se = ls_standard_errors(res, sol.x, lb, ub, names=("alpha", "rho", "nu"))
    d = np.asarray(hagan_vol(K, F, T, sol.x[0], beta, sol.x[1], sol.x[2]), dtype=float) - vols
    return {"alpha": float(sol.x[0]), "rho": float(sol.x[1]), "nu": float(sol.x[2]), "div": d,
            "max_abs_div": float(np.max(np.abs(d))), "bounds": (tuple(lb), tuple(ub)), "se": se,
            "success": bool(sol.success)}


# ============================================================================================== #
# goldens (contract Appendix A, this domain)
# ============================================================================================== #
def _ro(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _ro(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_ro(v) for v in obj)
    if isinstance(obj, np.ndarray):
        out = obj.copy()
        out.setflags(write=False)
        return out
    return obj


class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision results
    computed once with this module; MC entries are documentation), provenance ``label``, ``errata`` ids,
    contract section ``where``, and ``note``."""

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


def _f(x) -> float:
    return float(np.real(x))


_SET_KEYS = {"S1": (S1, (80.0, 100.0, 120.0)), "S2": (S2, (0.04, 0.05, 0.06))}
_DELTA_KEYS = ("delta_sticky_strike", "delta_alpha_fixed", "delta_atm_fixed", "delta_bartlett")
_VEGA_KEYS = ("vega_hagan", "vega_black", "vega_alpha", "vega_proportional")


def _rc_SB_G1() -> dict:
    K = (50.0, 80.0, 100.0, 125.0, 200.0)
    return {"sigma_B_nu0": _t(hagan_vol(np.array(K), 100.0, 1.0, 0.25, 1.0, -0.4, 0.0)),
            "symmetry_K80": _f(hagan_vol(80.0, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3)),
            "symmetry_K125": _f(hagan_vol(125.0, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3))}


def _rc_SB_G2() -> dict:
    out: dict[str, Any] = {}
    for name, (F, T, _r, a, b, _rho, nu) in (("S1", S1), ("S2", S2)):
        out[f"decimal_vols_{name}"] = {rho: _t([hagan_vol_dec(m * F, F, T, a, b, rho, nu) for m in SB_G2_K_OVER_F])
                                       for rho in SB_G2_RHOS}
    out["zx_decimal"] = {rho: _t([float(zx_decimal(z, rho)) for z in SB_G2_Z]) for rho in SB_G2_Z_RHOS}
    return out


def _rc_SB_G3() -> dict:
    F, T, _r, a, b, rho, nu = S2
    near = (1 - 1e-4, 1 - 1e-6, 1 + 1e-6, 1 + 1e-4)
    tiny = (1 - 1e-12, 1 + 1e-12)
    return {"sigma_atm": _f(hagan_atm_vol(F, T, a, b, rho, nu)),
            "sigma_B_at_F": _f(hagan_vol(F, F, T, a, b, rho, nu)),
            "near_atm": _t(hagan_vol(F * np.array(near), F, T, a, b, rho, nu)),
            "decimal_1e-12": _t([hagan_vol_dec(F * m, F, T, a, b, rho, nu) for m in tiny])}


def _rc_SB_G4() -> dict:
    F, T, a, b, rho, nu = 100.0, 10.0, 0.2, 1.0, -0.9, 1.5
    vol, codes = hagan_vol_coded(np.array([80.0, 100.0, 125.0]), F, T, a, b, rho, nu)
    return {"correction_factor": _f(correction_factor(100.0, F, T, a, b, rho, nu)),
            "sigma_atm_raw": _f(hagan_atm_vol(F, T, a, b, rho, nu)),
            "guarded_vols": _t(vol), "codes": tuple(str(c) for c in codes)}


_SB_G5_BRANCH = {"beta0.5": ((0.05, 10.0, 0.5, -0.9, 1.0), (0.10, 0.155, 0.16)),
                 "beta1": ((100.0, 10.0, 1.0, -0.9, 1.5), (0.02, 0.0263, 0.2))}


def _rc_SB_G5() -> dict:
    F, T, _r, a, b, rho, nu = S2
    s_atm = float(hagan_atm_vol(F, T, a, b, rho, nu))
    sol = alpha_from_atm(s_atm, F, T, b, rho, nu)
    r = sol["roots"]
    re_order = np.argsort(np.abs(r.imag))
    rr = r[re_order]
    out: dict[str, Any] = {
        "coeffs": _t(sol["coeffs"]), "alpha": sol["alpha"], "code": sol["code"],
        "real_root": float(rr[0].real),
        "complex_root_re": float(rr[1].real), "complex_root_im_abs": float(abs(rr[1].imag)),
        "round_trip_alpha": alpha_from_atm(float(hagan_atm_vol(F, T, sol["alpha"], b, rho, nu)), F, T, b, rho,
                                           nu)["alpha"]}
    for key, ((f, TT, bb, rh, n_), sigmas) in _SB_G5_BRANCH.items():
        cases = [alpha_from_atm(s, f, TT, bb, rh, n_) for s in sigmas]
        out[key] = {"sigma_atm": _t(sigmas), "alpha": _t([c["alpha"] for c in cases]),
                    "codes": tuple(c["code"] for c in cases), "branch_max": cases[0]["branch_max"],
                    "alpha_crit": cases[0]["alpha_crit"]}
    return out


def _rc_SB_G6() -> dict:
    out = {}
    for name, (F, T, r, a, b, rho, nu) in (("S1", S1), ("S2", S2)):
        K = F
        sB = _f(hagan_vol(K, F, T, a, b, rho, nu))
        out[name] = {"sigma_B_atm": sB, "call_atm": _f(black76(F, K, T, r, sB, "call")),
                     "put_atm": _f(black76(F, K, T, r, sB, "put"))}
    F, T, r, a, b, rho, nu = S1
    out["S1"]["sigma_B_closed"] = a * (1 + (rho * nu * a / 4 + (2 - 3 * rho**2) * nu**2 / 24) * T)
    return out


def _greeks_table(keys) -> dict:
    out = {}
    for name, (p, Ks) in _SET_KEYS.items():
        F, T, r, a, b, rho, nu = p
        for right in ("call", "put"):
            g = [sabr_greeks_cs(F, K, T, r, a, b, rho, nu, right) for K in Ks]
            out[f"{name}_{right}"] = {k: _t([gi[k] for gi in g]) for k in keys}
    return out


def _rc_SB_G7() -> dict:
    out = _greeks_table(_DELTA_KEYS)
    F, T, r = 100.0, 1.0, 0.03
    ident = {
        "beta1_atm_minus_alpha": (lambda d: d["delta_atm_fixed"] - d["delta_alpha_fixed"])(
            sabr_greeks_cs(F, 90.0, T, r, 0.2, 1.0, -0.5, 0.5)),
        "rho0_bartlett_minus_alpha": (lambda d: d["delta_bartlett"] - d["delta_alpha_fixed"])(
            sabr_greeks_cs(F, 90.0, T, r, 0.2, 1.0, 0.0, 0.5)),
        "nu1e-12_alpha_minus_black": (lambda d: d["delta_alpha_fixed"] - d["delta_sticky_strike"])(
            sabr_greeks_cs(F, 90.0, T, r, 0.2, 1.0, -0.5, 1e-12)),
    }
    out["identities"] = ident
    return out


def _rc_SB_G8() -> dict:
    F, T, r, a, b, rho, nu = S1
    g = sabr_greeks_cs(F, 100.0, T, r, a, b, rho, nu, "call")
    return {"gamma_alpha_fixed_h1e-5": gamma_alpha_fixed_decimal(F, 100.0, T, r, a, b, rho, nu, h_rel=1e-5),
            "gamma_alpha_fixed_h1e-7": gamma_alpha_fixed_decimal(F, 100.0, T, r, a, b, rho, nu, h_rel=1e-7),
            "theta": g["theta"], "rho": g["rho"], "minus_T_V": -T * g["price"], "price": g["price"]}


def _rc_SB_G9() -> dict:
    return _greeks_table(_VEGA_KEYS)


def _rc_SB_G10() -> dict:
    return _greeks_table(("rho_risk", "nu_risk", "rho_risk_atm", "nu_risk_atm"))


_SB_G11 = (0.0325, 10.0, 0.0873, 0.7, -0.48, 0.47)
_SB_G11_EQUITY = {"T1": (100.0, 1.0, 0.2, 1.0, -0.5, 0.5), "T5": (100.0, 5.0, 0.2, 1.0, -0.5, 0.5),
                  "T2_high_nu": (100.0, 2.0, 0.2, 1.0, -0.7, 1.0)}


def _rc_SB_G11() -> dict:
    f, T, a, b, rho, nu = _SB_G11
    K401, d401 = density_grid(f, T, a, b, rho, nu, n=401)
    K2001, d2001 = density_grid(f, T, a, b, rho, nu, n=2001)
    neg401 = K401[d401 < 0]
    pos401 = K401[d401 > 0]
    out = {"sigma_atm": _f(hagan_atm_vol(f, T, a, b, rho, nu)),
           "K_star": density_root(f, T, a, b, rho, nu, 0.005, 0.012),
           "density_at_f": float(bl_density(np.array([f]), f, T, a, b, rho, nu)[0]),
           "n401_last_negative_node": float(neg401.max()), "n401_first_positive_node": float(pos401.min()),
           "n401_intervals": tuple(negative_intervals(K401, d401)),
           "n2001_intervals": tuple(negative_intervals(K2001, d2001)),
           "n401_min_density": float(d401.min())}
    F, T2, _r, a2, b2, rho2, nu2 = S2
    sets = dict(_SB_G11_EQUITY, MS09=(F, T2, a2, b2, rho2, nu2))
    out["no_negative_min_density"] = {k: float(density_grid(*v, n=401)[1].min()) for k, v in sets.items()}
    return out


def _sb_g12_fits() -> dict:
    F, T, _r, a, b, rho, nu = S2
    K = F * np.array(SB_G12_K_OVER_F)
    vols = np.asarray(hagan_vol(K, F, T, a, b, rho, nu), dtype=float)
    s_atm = float(hagan_atm_vol(F, T, a, b, rho, nu))
    out = {}
    for i, x0 in enumerate(((0.0, 0.5), (0.5, 1.5), (-0.9, 0.05))):
        fit = fit_atm_mode(K, vols, F, T, b, s_atm, weights="unit", x0=x0)
        out[f"atm_start{i}"] = (fit["alpha"], fit["rho"], fit["nu"], fit["max_abs_div"])
    fit = fit_free_mode(K, vols, F, T, b, weights="unit", x0=(0.02, 0.0, 0.5))
    out["free"] = (fit["alpha"], fit["rho"], fit["nu"], fit["max_abs_div"])
    Fe, Te, ae, be, rhoe, nue = 100.0, 0.5, 0.2, 1.0, -0.6, 0.8
    Ke = Fe * np.array(SB_G12_EQUITY_K_OVER_F)
    ve = np.asarray(hagan_vol(Ke, Fe, Te, ae, be, rhoe, nue), dtype=float)
    fit = fit_atm_mode(Ke, ve, Fe, Te, be, float(hagan_atm_vol(Fe, Te, ae, be, rhoe, nue)), weights="unit",
                       x0=(0.0, 0.3))
    out["equity_atm"] = (fit["alpha"], fit["rho"], fit["nu"], fit["max_abs_div"])
    return out


def _rc_SB_G12() -> dict:
    return _sb_g12_fits()


def _rc_SB_G13() -> dict:
    F, T, _r, a, b, rho, nu = S2
    s_atm = float(hagan_atm_vol(F, T, a, b, rho, nu))
    out = {}
    for gname, mult in (("narrow5", SB_G13_K_OVER_F), ("wide11", SB_G12_K_OVER_F)):
        K = F * np.array(mult)
        vols = np.asarray(hagan_vol(K, F, T, a, b, rho, nu), dtype=float)
        for wk in ("unit", "vega"):
            for bfit in (0.0, 1.0):
                fit = fit_atm_mode(K, vols, F, T, bfit, s_atm, weights=wk, x0=(0.0, 0.5))
                out[f"{gname}_{wk}_beta{bfit:g}"] = (fit["rho"], fit["nu"], fit["max_abs_div"])
    return out


def sb_g14_noisy_smile() -> tuple[np.ndarray, np.ndarray]:
    """The SB-G14 design: the MS-09 smile on the 11 SB-G12 strikes plus iid N(0, 1e-4) IV noise from
    ``default_rng(0)`` (one ``standard_normal(11)`` draw). Returns (K, noisy vols)."""
    F, T, _r, a, b, rho, nu = S2
    K = F * np.array(SB_G12_K_OVER_F)
    vols = np.asarray(hagan_vol(K, F, T, a, b, rho, nu), dtype=float)
    return K, vols + 1e-4 * np.random.default_rng(0).standard_normal(K.size)


def _rc_SB_G14() -> dict:
    F, T, _r, a, b, rho, nu = S2
    K, noisy = sb_g14_noisy_smile()
    out = {}
    for wk, kind in (("unit", "classical"), ("vega", "hc1")):
        fit = fit_free_mode(K, noisy, F, T, b, weights=wk, x0=(a, rho, nu))
        se = fit["se"]
        out[f"{wk}_{kind}"] = {"est": (fit["alpha"], fit["rho"], fit["nu"]), "se": _t(se[f"se_{kind}"]),
                               "corr_alpha_nu": float(se[f"corr_{kind}"][0, 2])}
    return out


def _rc_SB_G15() -> dict:
    a, rho, nu, T = 0.03, -0.3, 0.4, 2.0
    Fs = np.linspace(0.03, 0.07, 41)
    out = {}
    for b in (0.0, 0.5):
        exact = backbone_ols(Fs, a * Fs ** (b - 1.0))
        corr = backbone_ols(Fs, np.array([float(hagan_atm_vol(x, T, a, b, rho, nu)) for x in Fs]))
        out[f"beta{b:g}"] = {"exact_beta_hat": exact["beta"], "corrected_beta_hat": corr["beta"],
                             "corrected_se": corr["se"]}
    return out


_SB_G16_CASES = {"rho0_nu0.3": ((0.0, 0.3), (70.0, 90.0, 100.0, 110.0, 140.0)),
                 "rho-0.5_nu0.5": ((-0.5, 0.5), (70.0, 100.0, 125.0, 140.0))}


def _rc_SB_G16() -> dict:
    out = {}
    for key, ((rho, nu), Ks) in _SB_G16_CASES.items():
        out[f"hagan_{key}"] = _t(hagan_vol(np.array(Ks), 100.0, 1.0, 0.2, 1.0, rho, nu))
    return out


_RECOMPUTE = {
    "SB-G1": _rc_SB_G1, "SB-G2": _rc_SB_G2, "SB-G3": _rc_SB_G3, "SB-G4": _rc_SB_G4, "SB-G5": _rc_SB_G5,
    "SB-G6": _rc_SB_G6, "SB-G7": _rc_SB_G7, "SB-G8": _rc_SB_G8, "SB-G9": _rc_SB_G9, "SB-G10": _rc_SB_G10,
    "SB-G11": _rc_SB_G11, "SB-G12": _rc_SB_G12, "SB-G13": _rc_SB_G13, "SB-G14": _rc_SB_G14,
    "SB-G15": _rc_SB_G15, "SB-G16": _rc_SB_G16,
}
#: ids whose deterministic values ``recompute_golden`` regenerates
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute the deterministic part of ``GOLDENS[gid].values`` (everything except the
    ``"documentation"`` entry) with this module's functions."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no deterministic values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
nan = math.nan  # literal NaNs below (codes with no root)
_STORED: dict[str, dict] = {'SB-G1': {'sigma_B_nu0': (0.25, 0.25, 0.25, 0.25, 0.25),
           'symmetry_K80': 0.20514947981954254,
           'symmetry_K125': 0.20514947981954254},
 'SB-G2': {'decimal_vols_S1': {-0.999: (0.44674490208962014,
                                        0.3324832477148638,
                                        0.24275087897148193,
                                        0.20504477663500761,
                                        0.193175107633192,
                                        0.19293416041666667,
                                        0.19269325435874626,
                                        0.1809259382328338,
                                        0.13200759330165623,
                                        0.04584626306223087,
                                        0.07862985111483276),
                               -0.5: (0.4135192863390392,
                                      0.3077836203633487,
                                      0.23238555617380355,
                                      0.20683216809274152,
                                      0.20022942452345552,
                                      0.20010416666666667,
                                      0.19997929442715895,
                                      0.19433943376947704,
                                      0.1811978683840836,
                                      0.20386202318349791,
                                      0.27806105950501164),
                               0.0: (0.36170350551710856,
                                     0.26856148322261036,
                                     0.21394778017657531,
                                     0.20472362622540077,
                                     0.20416687955276916,
                                     0.2041666666666667,
                                     0.2041668791274231,
                                     0.20467081401062306,
                                     0.21394778017657531,
                                     0.26856148322261036,
                                     0.36170350551710856),
                               0.5: (0.2850089672906652,
                                     0.20895592069146662,
                                     0.18572545697462814,
                                     0.19891249273506117,
                                     0.20497604632386174,
                                     0.20510416666666667,
                                     0.2052324258832319,
                                     0.21165015499210219,
                                     0.23819217079969765,
                                     0.3154742053594137,
                                     0.42385188693470494),
                               0.999: (0.08270125148758563,
                                       0.0482201514757838,
                                       0.1388428569700264,
                                       0.18963080350788458,
                                       0.2026705267942468,
                                       0.20292416041666667,
                                       0.20317733052472972,
                                       0.21505165670913767,
                                       0.25532035487812194,
                                       0.3496990048285769,
                                       0.4698770501873801)},
           'decimal_vols_S2': {-0.999: (0.3851221650797829,
                                        0.2660152490555405,
                                        0.1778157396700109,
                                        0.142042688301045,
                                        0.1308648669450578,
                                        0.13063806355721014,
                                        0.13041129844320848,
                                        0.1193275680379017,
                                        0.07167791184227008,
                                        0.03373822671372199,
                                        0.05788330433887043),
                               -0.5: (0.35722656257434293,
                                      0.2466814441809256,
                                      0.16952359635930134,
                                      0.1427603291931477,
                                      0.13568537462547678,
                                      0.1355504581569809,
                                      0.13541593263544152,
                                      0.1293181783065932,
                                      0.1152781227885588,
                                      0.13262015872042293,
                                      0.1792627803885976),
                               0.0: (0.3113579312915393,
                                     0.21471160533194047,
                                     0.15433510627077873,
                                     0.14009477387198557,
                                     0.13782679654738966,
                                     0.1377920989434808,
                                     0.13775784985135542,
                                     0.13660591108799597,
                                     0.1397725445991495,
                                     0.17366261221257437,
                                     0.2263459603345566),
                               0.5: (0.24252050435587721,
                                     0.16595798603397538,
                                     0.1309127107428197,
                                     0.13424708880122627,
                                     0.13728276733770187,
                                     0.1373504581569809,
                                     0.13741834108668452,
                                     0.14094032758550862,
                                     0.1566919568628052,
                                     0.20253989448514895,
                                     0.259491551494955),
                               0.999: (0.06627050669860836,
                                       0.03791774177259179,
                                       0.0901757411410861,
                                       0.12545456043411438,
                                       0.13406841228625452,
                                       0.13423446355721014,
                                       0.1344001558239065,
                                       0.1421103622246793,
                                       0.16741564505479073,
                                       0.221951808446028,
                                       0.2815216414061779)},
           'zx_decimal': {-0.999: (1.0000000000004996,
                                   0.9999999999995005,
                                   1.0000000004995,
                                   0.9999999995005,
                                   1.0000004990004174,
                                   0.9999995009994174,
                                   1.000000499999417,
                                   0.999999500000417,
                                   1.0000049949917167,
                                   0.9999950049917166,
                                   1.0004994172075166,
                                   0.999500417125265,
                                   1.049160377879268,
                                   0.9491777616352183,
                                   1.4424348353723593,
                                   0.2616044068831934,
                                   2.7900122916838996,
                                   0.5563295950501358,
                                   8.7350088551325,
                                   2.735171563117224,
                                   52.56143181561275,
                                   22.55410269753898,
                                   374.662773656423,
                                   192.22221537912154),
                          -0.7: (1.00000000000035,
                                 0.99999999999965,
                                 1.00000000035,
                                 0.99999999965,
                                 1.000000349650044,
                                 0.9999996503500441,
                                 1.0000003503500443,
                                 0.9999996496500443,
                                 1.0000035000044165,
                                 0.9999965000044168,
                                 1.0003500441066244,
                                 0.999650044226791,
                                 1.0353855366684253,
                                 0.9655060016424193,
                                 1.3612812106626528,
                                 0.7837493005322168,
                                 2.6220753207704086,
                                 1.4869621481385105,
                                 8.36372889772727,
                                 5.6873590650881605,
                                 51.119226239027284,
                                 39.481124204781956,
                                 367.23662610523604,
                                 302.93072737010954),
                          -0.3: (1.00000000000015,
                                 0.99999999999985,
                                 1.00000000015,
                                 0.99999999985,
                                 1.0000001498501438,
                                 0.9999998501501439,
                                 1.0000001501501445,
                                 0.9999998498501445,
                                 1.0000015000144167,
                                 0.9999985000144167,
                                 1.0001501441108969,
                                 0.9998501442223969,
                                 1.0163842540034527,
                                 0.9864951204113575,
                                 1.2397243602681283,
                                 1.010452244762739,
                                 2.37361446673035,
                                 1.917525054353928,
                                 7.808070681563167,
                                 6.754890063002587,
                                 48.89523327950869,
                                 44.42728806291793,
                                 355.5660696066963,
                                 331.26880312171124),
                          0.0: (1.0,
                                1.0,
                                1.0,
                                1.0,
                                1.0000000000001663,
                                1.0000000000001663,
                                1.000000000000167,
                                1.000000000000167,
                                1.0000000000166667,
                                1.0000000000166667,
                                1.0000001666666194,
                                1.0000001666666194,
                                1.0016619685644614,
                                1.0016619685644614,
                                1.134592657106511,
                                1.134592657106511,
                                2.1622198139337323,
                                2.1622198139337323,
                                7.3266832338617,
                                7.3266832338617,
                                46.897478305884704,
                                46.897478305884704,
                                344.84681930542524,
                                344.84681930542524),
                          0.3: (0.99999999999985,
                                1.00000000000015,
                                0.99999999985,
                                1.00000000015,
                                0.9999998501501439,
                                1.0000001498501438,
                                0.9999998498501445,
                                1.0000001501501445,
                                0.9999985000144167,
                                1.0000015000144167,
                                0.9998501442223969,
                                1.0001501441108969,
                                0.9864951204113575,
                                1.0163842540034527,
                                1.010452244762739,
                                1.2397243602681283,
                                1.917525054353928,
                                2.37361446673035,
                                6.754890063002587,
                                7.808070681563167,
                                44.42728806291793,
                                48.89523327950869,
                                331.26880312171124,
                                355.5660696066963),
                          0.7: (0.99999999999965,
                                1.00000000000035,
                                0.99999999965,
                                1.00000000035,
                                0.9999996503500441,
                                1.000000349650044,
                                0.9999996496500443,
                                1.0000003503500443,
                                0.9999965000044168,
                                1.0000035000044165,
                                0.999650044226791,
                                1.0003500441066244,
                                0.9655060016424193,
                                1.0353855366684253,
                                0.7837493005322168,
                                1.3612812106626528,
                                1.4869621481385105,
                                2.6220753207704086,
                                5.6873590650881605,
                                8.36372889772727,
                                39.481124204781956,
                                51.119226239027284,
                                302.93072737010954,
                                367.23662610523604),
                          0.999: (0.9999999999995005,
                                  1.0000000000004996,
                                  0.9999999995005,
                                  1.0000000004995,
                                  0.9999995009994174,
                                  1.0000004990004174,
                                  0.999999500000417,
                                  1.000000499999417,
                                  0.9999950049917166,
                                  1.0000049949917167,
                                  0.999500417125265,
                                  1.0004994172075166,
                                  0.9491777616352183,
                                  1.049160377879268,
                                  0.2616044068831934,
                                  1.4424348353723593,
                                  0.5563295950501358,
                                  2.7900122916838996,
                                  2.735171563117224,
                                  8.7350088551325,
                                  22.55410269753898,
                                  52.56143181561275,
                                  192.22221537912154,
                                  374.662773656423)}},
 'SB-G3': {'sigma_atm': 0.13676910826034086,
           'sigma_B_at_F': 0.13676910826034083,
           'near_atm': (0.13677863526058254, 0.136769203508004, 0.136769013013129, 0.1367595857731587),
           'decimal_1e-12': (0.1367691082604361, 0.13676910826024558)},
 'SB-G4': {'correction_factor': -0.07812500000000022,
           'sigma_atm_raw': -0.015625000000000045,
           'guarded_vols': (nan, nan, nan),
           'codes': ('hagan_expansion_breakdown', 'hagan_expansion_breakdown', 'hagan_expansion_breakdown')},
 'SB-G5': {'coeffs': (0.4166666666666667, -0.1341640786499874, 1.0230666666666666, -0.030582502329215017),
           'alpha': 0.030000000000000013,
           'code': 'ok',
           'real_root': 0.030000000000000013,
           'complex_root_re': 0.14599689437998492,
           'complex_root_im_abs': 1.5573326854492582,
           'round_trip_alpha': 0.030000000000000027,
           'beta0.5': {'sigma_atm': (0.1, 0.155, 0.16),
                       'alpha': (0.03438521394303203, 0.08294054936444359, nan),
                       'codes': ('ok', 'ok', 'sigma_atm_above_branch_max'),
                       'branch_max': 0.15521235163846306,
                       'alpha_crit': 0.08618918347166346},
           'beta1': {'sigma_atm': (0.02, 0.0263, 0.2),
                     'alpha': (0.04491479574143853, 0.08327308367482408, nan),
                     'codes': ('ok', 'ok', 'sigma_atm_above_branch_max'),
                     'branch_max': 0.026389612268518506,
                     'alpha_crit': 0.0884259259259259}},
 'SB-G6': {'S1': {'sigma_B_atm': 0.20010416666666667,
                  'call_atm': 7.73416206577143,
                  'put_atm': 7.73416206577143,
                  'sigma_B_closed': 0.20010416666666667},
           'S2': {'sigma_B_atm': 0.13676910826034083,
                  'call_atm': 0.0038521795396987205,
                  'put_atm': 0.0038521795396987205}},
 'SB-G7': {'S1_call': {'delta_sticky_strike': (0.8337397058193732, 0.5238935771031116, 0.1774476021232071),
                       'delta_alpha_fixed': (0.867746434065195, 0.5720710089351168, 0.19161199538134818),
                       'delta_atm_fixed': (0.867746434065195, 0.5720710089351168, 0.19161199538134818),
                       'delta_bartlett': (0.8150112053462477, 0.47691995408315024, 0.130279866276319)},
           'S1_put': {'delta_sticky_strike': (-0.13670582772913462, -0.4465519564453967, -0.7929979314253011),
                      'delta_alpha_fixed': (-0.10269909948331282, -0.3983745246133915, -0.7788335381671599),
                      'delta_atm_fixed': (-0.10269909948331282, -0.3983745246133915, -0.7788335381671599),
                      'delta_bartlett': (-0.15543432820226016, -0.493525579465358, -0.8401656672721891)},
           'S2_call': {'delta_sticky_strike': (0.859144929820882, 0.5385217953969872, 0.17614918078258188),
                       'delta_alpha_fixed': (0.8818916494470119, 0.5537302124014123, 0.15909950878721174),
                       'delta_atm_fixed': (0.9039748443340021, 0.5920086930628428, 0.18162848063324585),
                       'delta_bartlett': (0.8423880295048631, 0.48525558453391654, 0.11879845877848277)},
           'S2_put': {'delta_sticky_strike': (-0.1408550701791182, -0.4614782046030128, -0.823850819217418),
                      'delta_alpha_fixed': (-0.11810835055298828, -0.4462697875985877, -0.8409004912127881),
                      'delta_atm_fixed': (-0.09602515566599806, -0.4079913069371572, -0.818371519366754),
                      'delta_bartlett': (-0.15761197049513703, -0.5147444154660835, -0.8812015412215171)},
           'identities': {'beta1_atm_minus_alpha': 0.0,
                          'rho0_bartlett_minus_alpha': 0.0,
                          'nu1e-12_alpha_minus_black': 7.949196856316121e-14}},
 'SB-G8': {'gamma_alpha_fixed_h1e-5': 0.020251596741999094,
           'gamma_alpha_fixed_h1e-7': 0.020251596744388114,
           'theta': -3.6261823806274167,
           'rho': -7.73416206577143,
           'minus_T_V': -7.73416206577143,
           'price': 7.73416206577143},
 'SB-G9': {'S1_call': {'vega_hagan': (21.349844837191128, 38.52188198540342, 24.830297919168377),
                       'vega_black': (21.69081283262531, 38.52188198540342, 25.716312369285866),
                       'vega_alpha': (21.09409148757894, 38.060421940786604, 24.53285164201167),
                       'vega_proportional': (25.19003820829072, 38.52188198540342, 23.52340531997416)},
           'S1_put': {'vega_hagan': (21.349844837191128, 38.52188198540342, 24.830297919168377),
                      'vega_black': (21.69081283262531, 38.52188198540342, 25.716312369285866),
                      'vega_alpha': (21.09409148757894, 38.060421940786604, 24.53285164201167),
                      'vega_proportional': (25.19003820829072, 38.52188198540342, 23.52340531997416)},
           'S2_call': {'vega_hagan': (0.016198370431218873, 0.028077867014767242, 0.01652535483493617),
                       'vega_black': (0.01580375303373767, 0.02807786701476725, 0.018303227666887436),
                       'vega_alpha': (0.07361064962330073, 0.12759493553810167, 0.07509657282011373),
                       'vega_proportional': (0.018986021270675113, 0.028077867014767242, 0.01692204701416297)},
           'S2_put': {'vega_hagan': (0.016198370431218873, 0.028077867014767242, 0.01652535483493617),
                      'vega_black': (0.01580375303373767, 0.02807786701476725, 0.018303227666887436),
                      'vega_alpha': (0.07361064962330073, 0.12759493553810167, 0.07509657282011373),
                      'vega_proportional': (0.018986021270675113, 0.028077867014767242, 0.01692204701416297)}},
 'SB-G10': {'S1_call': {'rho_risk': (-0.6193240428869023, 0.4333711723357885, 1.6452931004752127),
                        'nu_risk': (1.6541224621648918, 0.2086601940876019, -0.38907640049001996),
                        'rho_risk_atm': (-0.8595097973053026, 0.0, 1.3659522488845683),
                        'nu_risk_atm': (1.538477469296773, 0.0, -0.5235738475521821)},
            'S1_put': {'rho_risk': (-0.6193240428869023, 0.4333711723357885, 1.6452931004752127),
                       'nu_risk': (1.6541224621648918, 0.2086601940876019, -0.38907640049001996),
                       'rho_risk_atm': (-0.8595097973053026, 0.0, 1.3659522488845683),
                       'nu_risk_atm': (1.538477469296773, 0.0, -0.5235738475521821)},
            'S2_call': {'rho_risk': (-0.00045615771443194357, 0.00014094914843041593, 0.0007898996626625338),
                        'nu_risk': (0.0012159176239347157, 0.00039656029314293724, 0.00037583536078786625),
                        'rho_risk_atm': (-0.0005374725278769938, 0.0, 0.0007069434078206089),
                        'nu_risk_atm': (0.0009871384747470796, 0.0, 0.00014243801781353322)},
            'S2_put': {'rho_risk': (-0.00045615771443194357, 0.00014094914843041593, 0.0007898996626625338),
                       'nu_risk': (0.0012159176239347157, 0.00039656029314293724, 0.00037583536078786625),
                       'rho_risk_atm': (-0.0005374725278769938, 0.0, 0.0007069434078206089),
                       'nu_risk_atm': (0.0009871384747470796, 0.0, 0.00014243801781353322)}},
 'SB-G11': {'sigma_atm': 0.25046438343801347,
            'K_star': 0.008349463284628251,
            'density_at_f': 21.06701105477497,
            'n401_last_negative_node': 0.008191475995478155,
            'n401_first_positive_node': 0.008388445628936082,
            'n401_intervals': ((0.00028055444945660786, 0.008350001176504179),),
            'n2001_intervals': ((0.00028055444945660786, 0.008349459717450623),),
            'n401_min_density': -168.17676926391175,
            'no_negative_min_density': {'T1': 1.1510794900595862e-08,
                                        'T5': 9.540227495176862e-08,
                                        'T2_high_nu': 5.652057053118753e-07,
                                        'MS09': 8.61098137762926e-05}},
 'SB-G12': {'atm_start0': (0.030000000000000016, -0.29999999999999993, 0.3999999999999997, 8.326672684688674e-17),
            'atm_start1': (0.030000000000000016, -0.3000000000000001, 0.3999999999999997, 1.1102230246251565e-16),
            'atm_start2': (0.030000000000000013, -0.3000000000000002, 0.39999999999999974, 1.1102230246251565e-16),
            'free': (0.030000000000000002, -0.3, 0.3999999999999998, 5.551115123125783e-17),
            'equity_atm': (0.20000000000000007, -0.5999999999999998, 0.8000000000000008, 1.1102230246251565e-16)},
 'SB-G13': {'narrow5_unit_beta0': (-0.124203140418454, 0.370346310244203, 0.0002567138256227286),
            'narrow5_unit_beta1': (-0.4418862133042868, 0.4414710503488936, 0.00028168412894616357),
            'narrow5_vega_beta0': (-0.12560581318007527, 0.3702098278064114, 0.00023089158224984252),
            'narrow5_vega_beta1': (-0.4408206438601462, 0.44126307329486886, 0.0002542811692038405),
            'wide11_unit_beta0': (-0.06059747424512121, 0.378289547728415, 0.0036506518727830173),
            'wide11_unit_beta1': (-0.4939239289162079, 0.4429035123077647, 0.0036657856846098735),
            'wide11_vega_beta0': (-0.10208472156999107, 0.3650546214862296, 0.00859693207631898),
            'wide11_vega_beta1': (-0.45669554237109494, 0.4484210983256952, 0.008685023374754852)},
 'SB-G14': {'unit_classical': {'est': (0.0300131970953165, -0.3005052624773896, 0.39950664555808113),
                               'se': (8.035710210632143e-06, 0.0004043534803986412, 0.00028510832563585233),
                               'corr_alpha_nu': -0.7939040955590299},
            'vega_hc1': {'est': (0.030012058931587437, -0.2996313952695536, 0.39958763111477436),
                         'se': (9.781378708040925e-06, 0.0008231528981261559, 0.0004964547087186611),
                         'corr_alpha_nu': -0.8284714438907299}},
 'SB-G15': {'beta0': {'exact_beta_hat': 0.0,
                      'corrected_beta_hat': -0.06937124792649363,
                      'corrected_se': 0.0024227821403584723},
            'beta0.5': {'exact_beta_hat': 0.4999999999999999,
                        'corrected_beta_hat': 0.5016501426386483,
                        'corrected_se': 1.1345277043358971e-05}},
 'SB-G16': {'hagan_rho0_nu0.3': (0.2104306115989524,
                                 0.2023329460594164,
                                 0.2015,
                                 0.20218247821427218,
                                 0.20950705514975856),
            'hagan_rho-0.5_nu0.5': (0.2536785334236504,
                                    0.20010416666666667,
                                    0.1811978683840836,
                                    0.18027045225379457)}}
#: GOLDENS_LITERALS_END


def _v(gid: str, documentation: Mapping[str, Any] | None = None) -> dict:
    out = dict(_STORED.get(gid, {}))
    if documentation is not None:
        out["documentation"] = documentation
    return out


_G: list[Golden] = [
    Golden("SB-G1", {"F": 100.0, "T": 1.0, "alpha": 0.25, "beta": 1.0, "rho": -0.4, "nu": 0.0,
                     "K": (50.0, 80.0, 100.0, 125.0, 200.0),
                     "symmetry": {"F": 100.0, "T": 1.0, "alpha": 0.2, "beta": 1.0, "rho": 0.0, "nu": 0.3,
                                  "K": (80.0, 125.0)}},
           _v("SB-G1"), "R-exact (MS-09)", ("MS-09",), "§6.2 SB-G1",
           "ν = 0 gives z = 0 (series branch) and σ_B = α exactly; ρ = 0, β = 1 is symmetric in ln(K/F)."),
    Golden("SB-G2", {"sets": ("S1", "S2"), "K_over_F": SB_G2_K_OVER_F, "rho": SB_G2_RHOS, "z": SB_G2_Z,
                     "z_rho": SB_G2_Z_RHOS, "prec": DEC_PREC},
           _v("SB-G2", {"max_rel_err_stable_vs_decimal": "<= 3.2e-13 (contract; this grid re-measured in the "
                                                          "self-test)",
                        "naive_zx_rel_err": "6.7e-11 (rho 0) and 1.6e-7 (rho .999) just above 1e-6; 3.3e-8 at "
                                            "z -3000 (rho .999)"}),
           "R-exact (MS-09)", ("MS-09",), "§6.2 SB-G2",
           "60-digit Decimal Hagan and z/x(z) (direct log form) on an oracle-chosen grid; the stable numpy form "
           "agrees to rtol 1e-12."),
    Golden("SB-G3", {"set": "S2", "near_atm_K_over_F": (1 - 1e-4, 1 - 1e-6, 1 + 1e-6, 1 + 1e-4),
                     "tiny_K_over_F": (1 - 1e-12, 1 + 1e-12)},
           _v("SB-G3", {"naive_error_at_1e-12": "1.6e-6 / 3.4e-6 in vol (contract)"}),
           "R-exact (MS-09; arch-checked ATM)", ("MS-09",), "§6.2 SB-G3",
           "ATM by the S3 closed form; near-ATM by the stable numpy Hagan; K = f(1 ± 1e-12) by Decimal."),
    Golden("SB-G4", {"F": 100.0, "K": (80.0, 100.0, 125.0), "T": 10.0, "alpha": 0.2, "beta": 1.0, "rho": -0.9,
                     "nu": 1.5},
           _v("SB-G4"), "Corrected (MS-35)", ("MS-35",), "§6.2 SB-G4",
           "Correction factor 1 − 1.078125 = −0.078125 (K-independent at β = 1); σ_ATM = α·factor = −0.015625."),
    Golden("SB-G5", {"set": "S2", "branch": {k: {"F_T_beta_rho_nu": v[0], "sigma_atm": v[1]}
                                             for k, v in _SB_G5_BRANCH.items()}},
           _v("SB-G5"), "Corrected (MS-35; cubic arch-checked)", ("MS-09", "MS-35"), "§6.2 SB-G5",
           "Smallest positive real root below the first positive stationary point; NaN otherwise."),
    Golden("SB-G6", {"S1": S1, "S2": S2, "K": "F (ATM)"}, _v("SB-G6"), "R-exact (arch-checked S1)", (),
           "§6.2 SB-G6", "S1 σ_B = α{1 + [ρνα/4 + (2 − 3ρ²)ν²/24]T} at K = F; Black-76 prices."),
    Golden("SB-G7", {"S1_K": (80.0, 100.0, 120.0), "S2_K": (0.04, 0.05, 0.06), "keys": _DELTA_KEYS,
                     "method": "complex step (series branch at K = F)"},
           _v("SB-G7"), "Derived (arch-checked alpha-fixed)", ("MS-09",), "§6.2 SB-G7",
           "Black / α-fixed / σ_ATM-fixed / Bartlett [X] deltas w.r.t. F; identities in 'identities'."),
    Golden("SB-G8", {"set": "S1", "K": 100.0, "gamma": "60-digit Decimal second difference, h_F 1e-5 / 1e-7·F",
                     "theta": "complex step in T at fixed F", "rho": "complex step in r at fixed F"},
           _v("SB-G8", {"revision1_gamma": "0.0202515772 (9.6e-7 low; complex-step delta through log1p, "
                                           "Appendix C F6)"}),
           "Derived (Rev 2 Decimal gamma)", (), "§6.2 SB-G8", "rho = −T·V at fixed F."),
    Golden("SB-G9", {"S1_K": (80.0, 100.0, 120.0), "S2_K": (0.04, 0.05, 0.06), "keys": _VEGA_KEYS},
           _v("SB-G9"), "Derived (MS-36 vega gap)", ("MS-36",), "§6.2 SB-G9",
           "Hagan = (∂V/∂α)/(∂σ_ATM/∂α); Black per 1.00 σ_B; ∂V/∂α; proportional = vega_B σ_B/σ_ATM."),
    Golden("SB-G10", {"S1_K": (80.0, 100.0, 120.0), "S2_K": (0.04, 0.05, 0.06),
                      "keys": ("rho_risk", "nu_risk", "rho_risk_atm", "nu_risk_atm")},
           _v("SB-G10"), "Derived (critic-checked)", ("MS-09",), "§6.2 SB-G10",
           "∂V/∂ρ, ∂V/∂ν with α held and with σ_ATM held (never 'vanna' / 'volga', MS-09)."),
    Golden("SB-G11", {"f": 0.0325, "T": 10.0, "alpha": 0.0873, "beta": 0.7, "rho": -0.48, "nu": 0.47,
                      "span": 6.0, "n": (401, 2001), "rel_h": 1e-4, "no_negative_sets": dict(_SB_G11_EQUITY,
                                                                                            MS09=S2)},
           _v("SB-G11"), "Derived", (), "§6.2 SB-G11",
           "Parameters as commonly cited from Hagan et al. 2014; interval ends are linear zero crossings. The FD "
           "density is flat near its root, so K* is resolved only to ~1e-6 relative (contract 0.0083494725, "
           "critic re-run 0.0083494761, this module 0.0083494633; SB-G11 asserts rtol 1e-3)."),
    Golden("SB-G12", {"S2_K_over_F": SB_G12_K_OVER_F, "atm_starts": ((0.0, 0.5), (0.5, 1.5), (-0.9, 0.05)),
                      "free_start": (0.02, 0.0, 0.5), "weights": "unit",
                      "equity": {"F": 100.0, "T": 0.5, "alpha": 0.2, "beta": 1, "rho": -0.6, "nu": 0.8,
                                 "K_over_F": SB_G12_EQUITY_K_OVER_F, "start": (0.0, 0.3)}},
           _v("SB-G12", {"measured": "recovery <= 6e-16, residual <= 1.1e-16 (contract)"}),
           "Derived", (), "§6.2 SB-G12", "Values are (alpha, rho, nu, max |dIV|) per fit."),
    Golden("SB-G13", {"truth": "S2", "narrow5": SB_G13_K_OVER_F, "wide11": SB_G12_K_OVER_F, "mode": "atm",
                      "sigma_atm": "the beta .5 smile's", "x0": (0.0, 0.5), "n_starts": 0},
           _v("SB-G13"), "Derived (Rev 3 design)", (), "§6.2 SB-G13",
           "Values are (rho_hat, nu_hat, max |dIV|) for beta 0 / 1 fits; spec §3.9 non-identifiability."),
    Golden("SB-G14", {"truth": "S2", "K_over_F": SB_G12_K_OVER_F, "noise": "N(0, 1e-4) IV, default_rng(0)",
                      "mode": "free", "x0": "truth", "rows": ("unit + classical", "vega + HC1")},
           _v("SB-G14"), "Derived / MC (SEs; critic-checked)", (), "§6.2 SB-G14",
           "Deterministic given the seed; asserted at rtol 5e-2 / corr atol 2e-2 in B5's tests."),
    Golden("SB-G15", {"alpha": 0.03, "rho": -0.3, "nu": 0.4, "T": 2.0, "F": "linspace(.03, .07, 41)",
                      "beta": (0.0, 0.5)},
           _v("SB-G15"), "Derived", (), "§6.2 SB-G15", "β̂ = 1 + OLS slope of ln σ_ATM on ln F; label 'P'."),
    Golden("SB-G16", {"f": 100.0, "T": 1.0, "alpha": 0.2, "beta": 1.0,
                      "cases": {k: {"rho_nu": v[0], "K": v[1]} for k, v in _SB_G16_CASES.items()},
                      "mc": "Romano-Touzi mixing, 200k antithetic paths, 512 steps, seed 7"},
           _v("SB-G16", {"exact_iv_rho0_nu0.3": (0.210160, 0.202241, 0.201428, 0.202094, 0.209256),
                         "exact_iv_rho-0.5_nu0.5": (0.250819, 0.199766, 0.181779, 0.180894),
                         "note": "MC (contract printed values); recomputed only in the slow self-test"}),
           "MC (approximate replication)", (), "§6.2 SB-G16",
           "The deterministic values are the Hagan vols at the MC strikes."),
]

GOLDENS: Mapping[str, Golden] = MappingProxyType({g.id: g for g in _G})
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)
