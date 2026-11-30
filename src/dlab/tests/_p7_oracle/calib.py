"""Calibration-harness and model-fit reference implementations for the Phase 7 tests (sub-gate G0-calib;
contract §1.4).

Purpose
    The independent golden source for B2 (``dlab.calibration.least_squares`` / ``synthetic``) and B4
    (``dlab.calibration.heston`` / ``merton``). Ported from the contract readers' scripts (contract
    Appendix B): ``p7_design/surface_calib/common.py``, ``probe3_merton_calib.py``, ``probe3c_bug15.py``,
    ``probe4_heston_ident.py``, ``probe4b_heston_se.py``, ``probe5_lhs_api.py``, ``probe5b_lsq_versions.py``,
    ``probe8_slice_reduced.py``, ``probe10_dlab_heston_rt.py`` (its oracle part only); and
    ``p7_design/sabr_merton/merton_ref.py``, ``probe7_merton_fit.py``, ``probe8_bug15.py``, ``probe8b_se.py``,
    ``probe10_merton_smile.py`` (+ ``probe10b.py``), ``probe11_flat.py``; the Merton conditioning of
    ``critic/c_merton_cond*.py`` / ``p7_rev2/merton_cond.py`` and the FT-G5 sandwich of
    ``critic/r3_merton_bug15.py``; the CH4 LHS order of ``critic/lhs_equiv.py``. The readers inverted prices
    with ``dlab.vol.implied.implied_vol`` as a tool; this port replaces it by an own vectorized Black-76
    bisection (``iv_bisect``), so nothing here touches the code under test. Contents:

    * Black-76 (present value, forward space), its vega and a vectorized bisection implied vol;
    * an own Merton (1976) series (log-space Poisson weights, adaptive window) and a vectorized
      composite-Gauss-Legendre Lewis (2001) Heston call (u − i/2 contour; puts by parity);
    * quote designs and quote-set builders priced by those oracles (CH-G1, Set A, the flat smile, the
      Heston FT-G1 / CH-G4 and FT-G2 designs, the bug-#15 single-expiry designs);
    * the hand Latin hypercube of contract CH4 (bit-for-bit the normative algorithm);
    * a reference least-squares fit with every CH3 keyword explicit, the three CH2 residual spaces and the
      finite IV penalty;
    * standard errors per CH5 (bound snap, central-difference Jacobian with the CH5 step rule, SVD,
      classical s²(JᵀJ)⁻¹ and HC0 / HC1 sandwich on the weighted residual r) and a closed-form WLS
      reference (normal equations) for the linear toy model;
    * identifiability diagnostics per CH6 (column-normalized condition number, weakest direction,
      correlations, the noise sandwich B AᵀWΣWA B);
    * the Heston identifiability study (HP-30 / CH-G4), the Merton identification study (FT-G7), the
      bug-#15 deterministic sandwich (FT-G5) and seeded noise generators (FT-G4), the SE-coverage noise
      (CH-G2), the FT3 starts (variance-matched Merton σ0, Heston v0 / θ* seed) and the MS-37 Merton smile
      concavity table.

Equations
    Black-76: c = DF[F N(d1) − K N(d2)], p = DF[K N(−d2) − F N(−d1)], d1 = ln(F/K)/(σ√T) + σ√T/2,
        d2 = d1 − σ√T; vega = DF F φ(d1) √T (per 1.00 σ).
    Merton: m = e^{μ_J + δ²/2}, λ' = λm, w_n = Poisson(n; λ'T),
        V = Σ_n w_n Black76(F_n, K, T, σ_n, DF_n), σ_n² = σ² + nδ²/T, r_n = r − λ(m − 1) + n ln m / T,
        F_n = S e^{(r_n − q)T}, DF_n = e^{−r_n T}; window n ≤ λ'T + 12√(λ'T) + 40.
    Heston (Lewis): C = DF[F − √(FK)/π ∫₀^∞ Re(e^{iu ln(F/K)} φ(u − i/2))/(u² + 1/4) du], φ the
        Albrecher (little-trap) CF of ln(S_T/F); composite 64-node Gauss-Legendre on [0, 1e-3] and 39
        geometric panels up to u_max = max(200, 60/√(max(v0, θ)T)).
    CH4 LHS: rng = default_rng(seed); perm_j = rng.permutation(n), j = 0..d−1; U = rng.random((n, d));
        u_ij = (perm_j[i] + U_ij)/n; x = lb + u(ub − lb) (log-uniform for the log-scale dimensions).
    CH5: h_j = 1e-5·max(|x_j|, 1e-3(ub_j − lb_j)), central unless a bound is within h (then one-sided
        inward), the actual step as denominator; J = U S Vᵀ; classical cov = SSR/(n − p)·V S⁻² Vᵀ;
        HC0 = (JᵀJ)⁻¹ Jᵀ diag(r²) J (JᵀJ)⁻¹ with r the weighted residual; HC1 = HC0·n/(n − p).
    CH6: cond_n = s_max/s_min of J D⁻¹, D = diag(‖J_j‖) over the non-zero columns
        (‖J_j‖ > 1e-14 max‖J‖); noise sandwich Cov = B Aᵀ W Σ W A B, B = (Aᵀ W A)⁻¹.
    FT3: σ0² = σ_ATM² − λ0(μ0² + δ0²) (λ0, μ0, δ0 = .5, −.05, .15); below 1e-8 the floor
        σ0 = max(σ_ATM/2, lb_σ); σ_ATM linear in k between the nodes bracketing k = 0.

Units
    τ in ACT/365F years; rates continuous; vols decimal per √year; prices per share (present value);
    vega per 1.00 σ; SEs in parameter units. No bp, vol-pt or day-count scaling happens here.

Limitations
    Reference code, not a library: no input validation beyond what a golden needs; the Lewis pricer uses a
    fixed node set (accurate to ~1e-13·S on the designs here, not on 1-day expiries or extreme strikes);
    the bisection IV returns NaN outside the open no-arbitrage band; Monte Carlo studies (CH-G2, FT-G3,
    FT-G4) are provided as generators and reference loops and their summary numbers are documentation (MC).

Sources: Phase 7 interface contract §1.4, §0.3 CH1–CH12 and FT1–FT7, §3.2, §5.2, Appendix A (CH-G1 …
CH-G4, FT-G1 … FT-G7, MS-37 table), Appendix B; ERRATA HP-30, HP-33, MS-04, MS-33, MS-34, MS-37.
"""
from __future__ import annotations

import math
import warnings
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import least_squares
from scipy.special import gammaln, ndtr

__all__ = [
    "SPOT", "MERTON_NAMES", "MERTON_LB", "MERTON_UB", "MERTON_CHG1", "MERTON_SET_A", "MERTON_SET_B",
    "HESTON_NAMES", "HESTON_LB", "HESTON_UB", "HESTON_TRUTH", "HESTON_FTG2_TRUTH", "HESTON_FELLER_VIOLATING",
    "PENALTY_IV", "black", "black_vega", "iv_bisect", "merton_price", "heston_cf_logret", "heston_call_lewis",
    "heston_price", "QuoteDesign", "Quotes", "design_merton_chg1", "design_set_a", "design_flat",
    "design_heston", "design_ftg2", "design_bug15_single", "merton_quotes", "heston_quotes", "flat_quotes",
    "vega_weights", "unit_weights", "lhs_unit", "lhs_points", "lsq_keywords", "nudge_inside",
    "residual_function", "fit_reference", "snap_to_bounds", "jacobian_ch5", "se_from_jacobian",
    "se_report", "wls_linear", "zero_columns", "cond_n", "weakest_direction", "corr_from_cov",
    "sandwich_cov", "jacobian_fd", "merton_iv_function", "heston_iv_function", "heston_identifiability",
    "merton_identifiability", "bug15_sandwich", "bug15_seeded_quotes", "bug15_seeded_study",
    "iid_iv_noise", "se_coverage_study", "atm_iv_linear", "merton_variance_matched_start",
    "heston_seed_v0_theta", "merton_smile_table", "merton_concavity_counts", "Golden", "GOLDENS",
    "APPENDIX_A_IDS",
]


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(d))


def _frozen(a) -> np.ndarray:
    out = np.array(a, copy=True)
    out.setflags(write=False)
    return out


# --------------------------------------------------------------------------------------------- #
# market, parameter sets and bounds (contract §3.2, §5.2; HP §6 A4; MASTER §3.7)
# --------------------------------------------------------------------------------------------- #
SPOT: Mapping[str, float] = _ro({"S": 100.0, "r": 0.03, "q": 0.01})

MERTON_NAMES = ("sigma", "lam", "mu_j", "delta")
MERTON_LB = _frozen([0.01, 0.0, -1.0, 0.01])
MERTON_UB = _frozen([2.0, 5.0, 1.0, 1.0])
MERTON_CHG1 = (0.15, 0.6, -0.12, 0.10)          # CH-G1 / CH-G2 / FT-G4 truth (MS-33, MS-34)
MERTON_SET_A = (0.15, 0.5, -0.10, 0.15)         # FT-G5 / FT-G6 / FT-G7 truth
MERTON_SET_B = (0.2, 1.0, 0.0, 0.3)             # CodeArmo set (MS-04), MS-37 table

HESTON_NAMES = ("kappa", "theta", "xi", "rho", "v0")
HESTON_LB = _frozen([0.01, 1e-4, 0.01, -0.999, 1e-4])
HESTON_UB = _frozen([20.0, 1.0, 3.0, 0.999, 1.0])
HESTON_TRUTH = (1.5, 0.04, 0.6, -0.7, 0.03)     # CH-G4 / FT-G1 / FT-G3 (HP-30)
HESTON_FTG2_TRUTH = (2.0, 0.04, 0.5, -0.7, 0.03)
HESTON_FELLER_VIOLATING = (1.5, 0.06, 0.8, -0.5, 0.03)

PENALTY_IV = 1.0                                # CH2 finite penalty (vol units)


# --------------------------------------------------------------------------------------------- #
# Black-76 and a vectorized bisection IV (forward space; contract SF4 mapping)
# --------------------------------------------------------------------------------------------- #
def black(F, K, T, sigma, DF, call=True):
    """Black-76 present value DF·E[(F_T − K)⁺] (call) or DF·E[(K − F_T)⁺] (put); broadcasts."""
    F, K, T, sigma, DF = np.broadcast_arrays(*(np.asarray(x, float) for x in (F, K, T, sigma, DF)))
    s = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    c = DF * (F * ndtr(d1) - K * ndtr(d2))
    p = DF * (K * ndtr(-d2) - F * ndtr(-d1))
    call = np.broadcast_to(np.asarray(call, bool), c.shape)
    return np.where(call, c, p)


def black_vega(F, K, T, sigma, DF):
    """dV/dσ of Black-76 per 1.00 σ (call = put): DF·F·φ(d1)·√T."""
    F, K, T, sigma, DF = np.broadcast_arrays(*(np.asarray(x, float) for x in (F, K, T, sigma, DF)))
    s = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
    return DF * F * np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) * np.sqrt(T)


def iv_bisect(price, F, K, T, DF, call=True, *, lo=1e-6, hi=5.0, n_iter=200):
    """Vectorized bisection Black-76 implied vol on [lo, hi]; stops when every bracket is within 1e-15
    relative. NaN where the price is outside the open band (intrinsic, upper bound) or not finite."""
    price, F, K, T, DF = np.broadcast_arrays(*(np.asarray(x, float) for x in (price, F, K, T, DF)))
    call = np.broadcast_to(np.asarray(call, bool), price.shape)
    a = np.full(price.shape, float(lo))
    b = np.full(price.shape, float(hi))
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        up = black(F, K, T, m, DF, call) < price
        a = np.where(up, m, a)
        b = np.where(up, b, m)
        if np.all(b - a <= 1e-15 * b):
            break
    out = 0.5 * (a + b)
    lower = np.where(call, DF * np.maximum(F - K, 0.0), DF * np.maximum(K - F, 0.0))
    upper = np.where(call, DF * F, DF * K)
    with np.errstate(invalid="ignore"):
        good = (price > lower) & (price < upper) & np.isfinite(price)
    return np.where(good, out, np.nan)


# --------------------------------------------------------------------------------------------- #
# Merton (1976) series and the Lewis Heston pricer
# --------------------------------------------------------------------------------------------- #
def merton_price(S, K, T, r, q, sigma, lam, mu_j, delta, call=True, *, kmax=None):
    """Merton (1976) present value by the Poisson series (log-space weights over λ'T = λmT), vectorized
    over K and ``call``; returns an array of K's shape (1-D for scalar K)."""
    K = np.atleast_1d(np.asarray(K, float))
    call = np.broadcast_to(np.asarray(call, bool), K.shape)
    m = math.exp(mu_j + 0.5 * delta * delta)
    lp = lam * m * T
    if kmax is None:
        kmax = int(lp + 12.0 * math.sqrt(lp) + 40)
    n = np.arange(kmax + 1)
    if lp > 0.0:
        w = np.exp(-lp + n * math.log(lp) - gammaln(n + 1))
    else:
        w = np.where(n == 0, 1.0, 0.0)
    sn = np.sqrt(sigma * sigma + n * delta * delta / T)
    rn = r - lam * (m - 1.0) + n * math.log(m) / T
    Fn = S * np.exp((rn - q) * T)
    DFn = np.exp(-rn * T)
    px = black(Fn[:, None], K[None, :], T, sn[:, None], DFn[:, None], call[None, :])
    return w @ px


_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def heston_cf_logret(u, T, kappa, theta, xi, rho, v0):
    """E^Q[exp(iuX)], X = ln(S_T/F) (Albrecher 'little trap' form; complex u allowed)."""
    u = np.asarray(u, complex)
    beta = kappa - rho * xi * 1j * u
    d = np.sqrt(beta * beta + xi * xi * (u * u + 1j * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    D = (beta - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e)
    C = kappa * theta / (xi * xi) * ((beta - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    return np.exp(C + D * v0)


def heston_call_lewis(S, K, T, r, q, kappa, theta, xi, rho, v0, *, umax=None, npanel=40):
    """Lewis (2001) Heston call, vectorized over K: C = DF[F − √(FK)/π ∫₀^∞ Re(e^{iu ln(F/K)}
    φ(u − i/2))/(u² + 1/4) du], composite 64-node Gauss-Legendre (see the module docstring)."""
    K = np.atleast_1d(np.asarray(K, float))
    DF = math.exp(-r * T)
    F = S * math.exp((r - q) * T)
    if umax is None:
        umax = max(200.0, 60.0 / math.sqrt(max(v0, theta) * T))
    edges = np.concatenate([[0.0], np.geomspace(1e-3, umax, npanel)])
    a, b = edges[:-1], edges[1:]
    u = ((0.5 * (b - a))[:, None] * _GL_X[None, :] + (0.5 * (a + b))[:, None]).ravel()
    w = ((0.5 * (b - a))[:, None] * _GL_W[None, :]).ravel()
    phi = heston_cf_logret(u - 0.5j, T, kappa, theta, xi, rho, v0)
    kk = np.log(F / K)
    integrand = np.real(np.exp(1j * np.outer(kk, u)) * phi[None, :]) / (u * u + 0.25)[None, :]
    return DF * (F - np.sqrt(F * K) / math.pi * (integrand @ w))


def heston_price(S, K, T, r, q, params, call=True):
    """Heston present value at one T, vectorized over K and ``call`` (puts by parity C − DF(F − K))."""
    K = np.atleast_1d(np.asarray(K, float))
    call = np.broadcast_to(np.asarray(call, bool), K.shape)
    c = heston_call_lewis(S, K, T, r, q, *params)
    DF = math.exp(-r * T)
    F = S * math.exp((r - q) * T)
    return np.where(call, c, c - DF * (F - K))


# --------------------------------------------------------------------------------------------- #
# quote designs and quote sets
# --------------------------------------------------------------------------------------------- #
class QuoteDesign:
    """A strike design: per quote tau, K, F, DF, call (OTM: put for K < F, call for K ≥ F unless stated),
    k = ln(K/F) and slice_id (index into ``taus``). Arrays are read-only."""

    __slots__ = ("tau", "K", "F", "DF", "call", "k", "slice_id", "taus", "S", "r", "q")

    def __init__(self, tau, K, call=None, *, S=100.0, r=0.03, q=0.01):
        tau = np.asarray(tau, float)
        K = np.asarray(K, float)
        F = S * np.exp((r - q) * tau)
        DF = np.exp(-r * tau)
        call = (K >= F) if call is None else np.broadcast_to(np.asarray(call, bool), K.shape)
        taus = np.unique(tau)
        self.tau, self.K, self.F, self.DF = _frozen(tau), _frozen(K), _frozen(F), _frozen(DF)
        self.call = _frozen(call)
        self.k = _frozen(np.log(K / F))
        self.slice_id = _frozen(np.searchsorted(taus, tau))
        self.taus = _frozen(taus)
        self.S, self.r, self.q = float(S), float(r), float(q)

    @property
    def n(self) -> int:
        return int(self.K.size)

    def select(self, mask) -> "QuoteDesign":
        mask = np.asarray(mask)
        return QuoteDesign(self.tau[mask], self.K[mask], self.call[mask], S=self.S, r=self.r, q=self.q)


class Quotes:
    """Model prices, implied vols (``iv_bisect``) and Black vegas on a design."""

    __slots__ = ("design", "price", "iv", "vega")

    def __init__(self, design: QuoteDesign, price):
        d = design
        price = np.asarray(price, float)
        iv = iv_bisect(price, d.F, d.K, d.tau, d.DF, d.call)
        self.design = d
        self.price = _frozen(price)
        self.iv = _frozen(iv)
        self.vega = _frozen(black_vega(d.F, d.K, d.tau, iv, d.DF))


def _design_from_k(taus, kfun, *, S=100.0, r=0.03, q=0.01) -> QuoteDesign:
    T, K = [], []
    for t in taus:
        k = np.asarray(kfun(float(t)), float)
        F = S * math.exp((r - q) * t)
        T.append(np.full(k.size, float(t)))
        K.append(F * np.exp(k))
    return QuoteDesign(np.concatenate(T), np.concatenate(K), S=S, r=r, q=q)


def design_merton_chg1(taus=(0.25, 0.5, 1.0)) -> QuoteDesign:
    """CH-G1 / CH-G2 / MS-34 multi-expiry design: τ .25 / .5 / 1 × 13 k = linspace(−.3, .2, 13), OTM."""
    return _design_from_k(taus, lambda t: np.linspace(-0.30, 0.20, 13))


SET_A_KF = (0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)


def design_set_a(taus=(0.25, 0.5, 1.0), kf=SET_A_KF) -> QuoteDesign:
    """FT-G6 / FT-G7 / FT-G5 multi-expiry design: K/F ∈ {.80, .85, …, 1.20} per τ, OTM (27 quotes)."""
    return _design_from_k(taus, lambda t: np.log(np.asarray(kf, float)))


def design_flat(taus=(0.25, 0.5, 1.0), kf=(0.8, 0.9, 1.0, 1.1, 1.2)) -> QuoteDesign:
    """CH5 / FT2 flat-smile design (``probe11_flat.py``): K/F ∈ {.8, .9, 1, 1.1, 1.2} per τ, OTM."""
    return _design_from_k(taus, lambda t: np.log(np.asarray(kf, float)))


def design_heston(taus=(0.1, 0.25, 0.5, 1.0, 2.0), n=11) -> QuoteDesign:
    """CH-G4 / FT-G1 / FT-G3 design: n strikes k = linspace(−2.5, 1.5, n)·0.2√τ per τ, OTM."""
    return _design_from_k(taus, lambda t: np.linspace(-2.5, 1.5, n) * 0.2 * math.sqrt(t))


FTG2_Z = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5)


def design_ftg2(taus=(0.1, 0.25, 0.5, 1.0, 2.0), z=FTG2_Z) -> QuoteDesign:
    """FT-G2 second design: K = F e^{z·0.2√T}, z ∈ {−2, …, 1.5} (8 strikes), OTM."""
    return _design_from_k(taus, lambda t: np.asarray(z, float) * 0.2 * math.sqrt(t))


def design_bug15_single(K=None, T=0.25) -> QuoteDesign:
    """Bug-#15 single-expiry ITM-heavy call design (all calls). Default K 60..105 step 5 (FT-G5); the
    seeded FT-G4 study uses K 50..105 step 5 (pass ``K=np.arange(50.0, 106.0, 5.0)``)."""
    K = np.arange(60.0, 106.0, 5.0) if K is None else np.asarray(K, float)
    return QuoteDesign(np.full(K.size, float(T)), K, np.ones(K.size, bool))


def merton_quotes(params, design: QuoteDesign) -> Quotes:
    """Quotes priced by ``merton_price`` (one series call per slice)."""
    d = design
    px = np.empty(d.n)
    for t in d.taus:
        sel = d.tau == t
        px[sel] = merton_price(d.S, d.K[sel], float(t), d.r, d.q, *params, call=d.call[sel])
    return Quotes(d, px)


def heston_quotes(params, design: QuoteDesign) -> Quotes:
    """Quotes priced by the Lewis oracle (one vectorized call per slice; puts by parity)."""
    d = design
    px = np.empty(d.n)
    for t in d.taus:
        sel = d.tau == t
        px[sel] = heston_price(d.S, d.K[sel], float(t), d.r, d.q, params, d.call[sel])
    return Quotes(d, px)


def flat_quotes(design: QuoteDesign, sigma=0.2) -> Quotes:
    """A flat Black smile (IV ``sigma``) on the design."""
    d = design
    return Quotes(d, black(d.F, d.K, d.tau, sigma, d.DF, d.call))


def vega_weights(quotes: Quotes) -> np.ndarray:
    """w_i = vega_i / Σ vega (SF5 "vega", joint normalization)."""
    v = np.asarray(quotes.vega, float)
    return v / v.sum()


def unit_weights(n: int) -> np.ndarray:
    return np.full(int(n), 1.0 / int(n))


# --------------------------------------------------------------------------------------------- #
# CH4 Latin hypercube
# --------------------------------------------------------------------------------------------- #
def lhs_unit(n: int, d: int, seed=0) -> tuple[np.ndarray, np.ndarray]:
    """CH4: ``rng = default_rng(seed)`` (or the Generator itself); perm_j = rng.permutation(n) for
    j = 0..d−1; U = rng.random((n, d)); returns (u, perms) with u_ij = (perm_j[i] + U_ij)/n."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(int(seed))
    perms = np.stack([rng.permutation(n) for _ in range(d)], axis=1)
    U = rng.random((n, d))
    return (perms + U) / n, perms


def lhs_points(n: int, lb, ub, seed=0, log_scale=None) -> np.ndarray:
    """CH4 starts: x = lb + u(ub − lb); for dimensions flagged in ``log_scale`` (bool mask, lb > 0)
    x = exp(ln lb + u(ln ub − ln lb))."""
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    u, _ = lhs_unit(n, lb.size, seed)
    x = lb + u * (ub - lb)
    if log_scale is not None:
        ls = np.asarray(log_scale, bool)
        if np.any(ls & ~(lb > 0)):
            raise ValueError("log_scale dimensions need lb > 0")
        xl = np.exp(np.log(np.where(ls, lb, 1.0)) + u * (np.log(np.where(ls, ub, 1.0))
                                                          - np.log(np.where(ls, lb, 1.0))))
        x = np.where(ls, xl, x)
    return x


# --------------------------------------------------------------------------------------------- #
# CH2 / CH3 reference fit
# --------------------------------------------------------------------------------------------- #
def lsq_keywords(p: int, *, ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=None) -> dict[str, Any]:
    """Every CH3 keyword of ``scipy.optimize.least_squares``, explicit."""
    return dict(jac="2-point", method="trf", x_scale="jac", loss="linear", f_scale=1.0, ftol=ftol, xtol=xtol,
                gtol=gtol, max_nfev=200 * (p + 1) if max_nfev is None else max_nfev, diff_step=None, verbose=0)


def nudge_inside(x0, lb, ub) -> np.ndarray:
    """CH3: a start on (or outside) a bound is moved inside by 1e-10·(ub − lb)."""
    x0 = np.asarray(x0, float).copy()
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    eps = 1e-10 * (ub - lb)
    return np.minimum(np.maximum(x0, lb + eps), ub - eps)


def residual_function(model: Callable[[np.ndarray], np.ndarray], target, w, space="iv", *, vega=None,
                      counter: dict | None = None) -> Callable[[np.ndarray], np.ndarray]:
    """CH2 residuals r(x). ``space="iv"``: model(x) returns model IVs, r = √w(IV − target) with the finite
    penalty √w·PENALTY_IV for a non-finite model IV (counted in ``counter["penalized"]``);
    ``"price"``: model(x) returns prices, r = √w(P − target); ``"vega_scaled_price"``: r = √w(P −
    target)/vega (vega = market Black vega at the market IV)."""
    sw = np.sqrt(np.asarray(w, float))
    target = np.asarray(target, float)
    if space not in ("iv", "price", "vega_scaled_price"):
        raise ValueError(f"unknown space {space!r}")
    if space == "vega_scaled_price" and vega is None:
        raise ValueError("vega_scaled_price needs vega")

    def r(x):
        with np.errstate(all="ignore"):
            y = np.asarray(model(np.asarray(x, float)), float)
            if space == "iv":
                res = sw * (y - target)
                bad = ~np.isfinite(res)
                if counter is not None:
                    counter["evals"] = counter.get("evals", 0) + 1
                    counter["penalized"] = counter.get("penalized", 0) + int(bad.any())
                return np.where(bad, sw * PENALTY_IV, res)
            if space == "price":
                return sw * (y - target)
            return sw * (y - target) / np.asarray(vega, float)
    return r


def fit_reference(rfun: Callable[[np.ndarray], np.ndarray], x0, lb, ub, **kw) -> dict[str, Any]:
    """One CH3 ``least_squares`` run from ``nudge_inside(x0)`` (evaluation under errstate, warnings
    recorded, none re-raised). Returns x, cost (½Σr²), fun, active_mask, success, status, nfev (the last
    three are documentation: they differ across scipy versions) and the warning messages."""
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    x0 = nudge_inside(x0, lb, ub)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with np.errstate(all="ignore"):
            sol = least_squares(rfun, x0, bounds=(lb, ub), **lsq_keywords(lb.size, **kw))
    return {"x": np.array(sol.x), "cost": float(sol.cost), "fun": np.array(sol.fun),
            "active_mask": np.array(sol.active_mask), "success": bool(sol.success), "status": int(sol.status),
            "nfev": int(sol.nfev), "x0": x0, "warnings": tuple(str(w.message) for w in rec)}


# --------------------------------------------------------------------------------------------- #
# CH5 standard errors
# --------------------------------------------------------------------------------------------- #
def snap_to_bounds(x, lb, ub, active_mask=None) -> tuple[np.ndarray, np.ndarray]:
    """CH5: a parameter with active_mask ≠ 0 or within 1e-10·(ub − lb) of a bound is put exactly on that
    bound; returns (snapped x, at_bound mask)."""
    x = np.asarray(x, float).copy()
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    tol = 1e-10 * (ub - lb)
    near_lo = x - lb <= tol
    near_hi = ub - x <= tol
    if active_mask is not None:
        am = np.asarray(active_mask)
        near_lo = near_lo | (am < 0)
        near_hi = near_hi | (am > 0)
    x = np.where(near_lo, lb, np.where(near_hi, ub, x))
    return x, near_lo | near_hi


def jacobian_ch5(rfun, x, lb, ub) -> np.ndarray:
    """CH5 Jacobian of r at x: h_j = 1e-5·max(|x_j|, 1e-3(ub_j − lb_j)); central differences, one-sided
    inward when a bound is closer than h (forward at the lower, backward at the upper bound); the
    actual step (x_j ± h) − x_j is the denominator."""
    x = np.asarray(x, float)
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    r0 = None
    cols = []
    for j in range(x.size):
        h = 1e-5 * max(abs(x[j]), 1e-3 * (ub[j] - lb[j]))
        xp, xm = x.copy(), x.copy()
        if x[j] + h > ub[j]:
            xm[j] = x[j] - h
            r0 = rfun(x) if r0 is None else r0
            cols.append((r0 - rfun(xm)) / (x[j] - xm[j]))
        elif x[j] - h < lb[j]:
            xp[j] = x[j] + h
            r0 = rfun(x) if r0 is None else r0
            cols.append((rfun(xp) - r0) / (xp[j] - x[j]))
        else:
            xp[j] = x[j] + h
            xm[j] = x[j] - h
            cols.append((rfun(xp) - rfun(xm)) / (xp[j] - xm[j]))
    return np.column_stack(cols)


def se_from_jacobian(J, r) -> dict[str, Any]:
    """Classical and sandwich SEs over the columns of J (all free, none at a bound) with r the weighted
    residual vector whose Jacobian is J (CH5). Rank deficiency (s < 1e-12·s_max) gives NaN SEs."""
    J = np.asarray(J, float)
    r = np.asarray(r, float)
    n, p = J.shape
    U, s, Vt = np.linalg.svd(J, full_matrices=False)
    nan = np.full(p, np.nan)
    if p == 0 or s.min() < 1e-12 * s.max():
        return {"classical": nan, "hc0": nan.copy(), "hc1": nan.copy(), "cov_classical": np.full((p, p), np.nan),
                "cov_hc1": np.full((p, p), np.nan), "rank_deficient": True, "singular_values": s}
    JtJinv = (Vt.T / s**2) @ Vt
    ssr = float(r @ r)
    cov_c = ssr / (n - p) * JtJinv if n > p else np.full((p, p), np.nan)
    meat = J.T @ (r[:, None] ** 2 * J)
    hc0 = JtJinv @ meat @ JtJinv
    hc1 = hc0 * n / (n - p) if n > p else np.full((p, p), np.nan)
    return {"classical": np.sqrt(np.diag(cov_c)), "hc0": np.sqrt(np.diag(hc0)), "hc1": np.sqrt(np.diag(hc1)),
            "cov_classical": cov_c, "cov_hc1": hc1, "rank_deficient": False, "singular_values": s}


def se_report(rfun, x, lb, ub, active_mask=None) -> dict[str, Any]:
    """The full CH5 recipe at a solution: snap onto bounds, Jacobian (``jacobian_ch5``) at the snapped
    point, zero columns and at-bound parameters removed (SE NaN), SEs over the rest."""
    lb = np.asarray(lb, float)
    ub = np.asarray(ub, float)
    xs, at_bound = snap_to_bounds(x, lb, ub, active_mask)
    J = jacobian_ch5(rfun, xs, lb, ub)
    r = np.asarray(rfun(xs), float)
    zero = zero_columns(J)
    keep = ~at_bound & ~zero
    out = se_from_jacobian(J[:, keep], r)
    p = xs.size
    full = {}
    for key in ("classical", "hc0", "hc1"):
        v = np.full(p, np.nan)
        v[keep] = out[key]
        full[key] = v
    return {"x": xs, "at_bound": at_bound, "zero_columns": zero, "jacobian": J, "r": r, "keep": keep,
            "rank_deficient": out["rank_deficient"], **full}


def wls_linear(X, y, w) -> dict[str, np.ndarray]:
    """Textbook WLS of y on X with weights w by the normal equations (independent of the SVD route):
    β = (XᵀWX)⁻¹XᵀWy, e = y − Xβ, classical cov = Σw e²/(n − p)·(XᵀWX)⁻¹, White HC0 =
    (XᵀWX)⁻¹ Xᵀ diag(w² e²) X (XᵀWX)⁻¹, HC1 = HC0·n/(n − p). Unit w gives OLS / White."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    w = np.asarray(w, float)
    n, p = X.shape
    XtWX = X.T @ (w[:, None] * X)
    beta = np.linalg.solve(XtWX, X.T @ (w * y))
    e = y - X @ beta
    inv = np.linalg.inv(XtWX)
    cov_c = float(np.sum(w * e * e)) / (n - p) * inv
    hc0 = inv @ (X.T @ ((w * w * e * e)[:, None] * X)) @ inv
    hc1 = hc0 * n / (n - p)
    return {"beta": beta, "resid": e, "se_classical": np.sqrt(np.diag(cov_c)), "se_hc0": np.sqrt(np.diag(hc0)),
            "se_hc1": np.sqrt(np.diag(hc1)), "cov_classical": cov_c, "cov_hc1": hc1}


# --------------------------------------------------------------------------------------------- #
# CH6 identifiability
# --------------------------------------------------------------------------------------------- #
def zero_columns(J) -> np.ndarray:
    """Columns with ‖J_j‖ ≤ 1e-14·max‖J‖ (CH5 / CH6)."""
    nrm = np.linalg.norm(np.asarray(J, float), axis=0)
    return nrm <= 1e-14 * nrm.max() if nrm.size and nrm.max() > 0 else np.ones(nrm.size, bool)


def cond_n(J) -> float:
    """Column-normalized condition number s_max/s_min of J D⁻¹ over the non-zero columns."""
    J = np.asarray(J, float)
    J = J[:, ~zero_columns(J)]
    s = np.linalg.svd(J / np.linalg.norm(J, axis=0), compute_uv=False)
    return float(s[0] / s[-1])


def weakest_direction(J) -> np.ndarray:
    """The right-singular vector of the smallest singular value of the column-normalized J (non-zero
    columns), signed so that its largest-magnitude coefficient is positive."""
    J = np.asarray(J, float)
    J = J[:, ~zero_columns(J)]
    _, _, Vt = np.linalg.svd(J / np.linalg.norm(J, axis=0), full_matrices=False)
    v = Vt[-1]
    return v if v[np.argmax(np.abs(v))] > 0 else -v


def corr_from_cov(cov) -> np.ndarray:
    cov = np.asarray(cov, float)
    sd = np.sqrt(np.diag(cov))
    return cov / np.outer(sd, sd)


def sandwich_cov(A, w, sigma2) -> np.ndarray:
    """CH6 / MS-34: Cov = B Aᵀ W Σ W A B, B = (AᵀWA)⁻¹, W = diag(w), Σ = diag(sigma2), A unweighted."""
    A = np.asarray(A, float)
    w = np.broadcast_to(np.asarray(w, float), (A.shape[0],))
    s2 = np.broadcast_to(np.asarray(sigma2, float), (A.shape[0],))
    B = np.linalg.inv(A.T @ (w[:, None] * A))
    meat = A.T @ ((w * w * s2)[:, None] * A)
    return B @ meat @ B


def jacobian_fd(f: Callable[[np.ndarray], np.ndarray], x, *, rel=1e-5, floor=1e-2) -> np.ndarray:
    """Readers' central differences: h_j = rel·max(|x_j|, floor) (``probe4``, ``probe8``,
    ``p7_rev2/merton_cond.py``)."""
    x = np.asarray(x, float)
    cols = []
    for j in range(x.size):
        h = rel * max(abs(x[j]), floor)
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        cols.append((np.asarray(f(xp)) - np.asarray(f(xm))) / (xp[j] - xm[j]))
    return np.column_stack(cols)


def merton_iv_function(design: QuoteDesign) -> Callable[[np.ndarray], np.ndarray]:
    """x = (σ, λ, μ_J, δ) → model IVs on the design (Merton series + ``iv_bisect``)."""
    return lambda x: merton_quotes(tuple(x), design).iv


def heston_iv_function(design: QuoteDesign) -> Callable[[np.ndarray], np.ndarray]:
    """x = (κ, θ, ξ, ρ, v0) → model IVs on the design (Lewis + parity + ``iv_bisect``)."""
    return lambda x: heston_quotes(tuple(x), design).iv


def _ident(f, x, free, noise_sd, names) -> dict[str, Any]:
    x = np.asarray(x, float)
    free = np.asarray(free, int)

    def g(z):
        y = x.copy()
        y[free] = z
        return f(y)
    J = jacobian_fd(g, x[free])
    cov = noise_sd**2 * np.linalg.inv(J.T @ J)
    se = np.sqrt(np.diag(cov))
    return {"free": tuple(names[i] for i in free), "jacobian": J, "cond_n": cond_n(J), "se": se,
            "rel_se": se / np.abs(x[free]), "corr": corr_from_cov(cov), "weakest": weakest_direction(J)}


def heston_identifiability(taus, *, free=(0, 1, 2, 3, 4), params=HESTON_TRUTH, noise_sd=0.002, n=11):
    """CH-G4 / HP-30: unit-weight IV Jacobian of the Heston design at ``params`` (readers' FD rule);
    cond_n, SEs under iid IV noise (noise_sd²(AᵀA)⁻¹), relative SEs, correlations."""
    return _ident(heston_iv_function(design_heston(taus, n)), params, free, noise_sd, HESTON_NAMES)


def merton_identifiability(taus, *, params=MERTON_SET_A, noise_sd=1e-4, kf=SET_A_KF):
    """FT-G7: unit-weight IV Jacobian of the Set A design; cond_n and SEs at ``noise_sd``."""
    return _ident(merton_iv_function(design_set_a(taus, kf)), params, (0, 1, 2, 3), noise_sd, MERTON_NAMES)


# --------------------------------------------------------------------------------------------- #
# bug #15 (MS-34; FT-G4, FT-G5) and the SE-coverage study (MS-33; CH-G2)
# --------------------------------------------------------------------------------------------- #
def _merton_price_jac(params, design, h=1e-6):
    x = np.asarray(params, float)

    def f(z):
        return merton_quotes(tuple(z), design).price
    cols = []
    for j in range(4):
        e = np.zeros(4)
        e[j] = h * max(1.0, abs(x[j]))
        cols.append((f(x + e) - f(x - e)) / (2.0 * e[j]))
    return np.column_stack(cols)


def bug15_sandwich(params=MERTON_SET_A, *, tick=0.05, iv_noise=0.01) -> dict[str, Any]:
    """FT-G5: deterministic sandwich SE(σ) (and all four SEs) of three estimators under iid quote noise:
    single-expiry T .25 calls K 60..105 in price space (unit weights), the same quotes in IV space (vega
    weights), and the 27 Set A OTM quotes in IV space (vega weights). Noise models: iid price noise
    tick/√12 (mapped to IV noise ÷ vega) and iid IV noise ``iv_noise`` (mapped to price × vega).
    dIV/dθ = (dP/dθ)/vega (implicit function theorem; ``probe8b_se.py``, ``critic/r3_merton_bug15.py``)."""
    out: dict[str, Any] = {}
    sd_p = tick / math.sqrt(12.0)
    for name, design in (("single", design_bug15_single()), ("multi", design_set_a())):
        qt = merton_quotes(params, design)
        Jp = _merton_price_jac(params, design)
        Jiv = Jp / qt.vega[:, None]
        wv = qt.vega / qt.vega.sum()
        n = design.n
        for noise in ("price", "iv"):
            s2p = np.full(n, sd_p**2) if noise == "price" else (iv_noise * qt.vega) ** 2
            s2iv = (sd_p / qt.vega) ** 2 if noise == "price" else np.full(n, iv_noise**2)
            out[(name, "price_unit", noise)] = np.sqrt(np.diag(sandwich_cov(Jp, np.full(n, 1.0 / n), s2p)))
            out[(name, "iv_vega", noise)] = np.sqrt(np.diag(sandwich_cov(Jiv, wv, s2iv)))
    return out


def bug15_seeded_quotes(seed: int, params=MERTON_CHG1) -> dict[str, Any]:
    """FT-G4 noisy quotes (``probe3c_bug15.py`` draw order): g = default_rng(seed); single-expiry calls
    (T .25, K 50..105 step 5) first, then the CH-G1 multi-expiry OTM design; noise U(−1, 1)·0.5·max(.05,
    .02P). Market IVs by ``iv_bisect`` (NaN where the noisy price leaves the band)."""
    d1 = design_bug15_single(np.arange(50.0, 106.0, 5.0))
    dm = design_merton_chg1()
    p1 = merton_quotes(params, d1).price
    pm = merton_quotes(params, dm).price
    g = np.random.default_rng(seed)
    n1 = p1 + g.uniform(-1.0, 1.0, p1.size) * 0.5 * np.maximum(0.05, 0.02 * p1)
    nm = pm + g.uniform(-1.0, 1.0, pm.size) * 0.5 * np.maximum(0.05, 0.02 * pm)
    return {"single": d1, "multi": dm, "price_single": n1, "price_multi": nm,
            "iv_single": iv_bisect(n1, d1.F, d1.K, d1.tau, d1.DF, d1.call),
            "iv_multi": iv_bisect(nm, dm.F, dm.K, dm.tau, dm.DF, dm.call)}


FTG4_START = (0.3, 1.0, 0.0, 0.2)


def bug15_seeded_study(seeds: Sequence[int], params=MERTON_CHG1, x0=FTG4_START) -> dict[str, np.ndarray]:
    """FT-G4 reference loop (slow; MC documentation): per seed, the price-space unit-weight fit on the
    single-expiry calls, the IV-space vega-weight fit on the same quotes (NaN IVs dropped) and the IV-space
    vega-weight fit on the multi-expiry OTM quotes; returns the (seed × 4) estimation errors per estimator."""
    errs: dict[str, list] = {"price_1exp_itm": [], "iv_vega_1exp_itm": [], "iv_vega_3exp_otm": []}
    truth = np.asarray(params, float)
    for s in seeds:
        qd = bug15_seeded_quotes(s, params)
        d1, dm = qd["single"], qd["multi"]
        rf = residual_function(lambda x: merton_quotes(tuple(x), d1).price, qd["price_single"],
                               unit_weights(d1.n), "price")
        errs["price_1exp_itm"].append(fit_reference(rf, x0, MERTON_LB, MERTON_UB)["x"] - truth)
        for key, d, iv in (("iv_vega_1exp_itm", d1, qd["iv_single"]), ("iv_vega_3exp_otm", dm, qd["iv_multi"])):
            ok = np.isfinite(iv)
            ds = d.select(ok)
            v = black_vega(ds.F, ds.K, ds.tau, iv[ok], ds.DF)
            rf = residual_function(merton_iv_function(ds), iv[ok], v / v.sum(), "iv")
            errs[key].append(fit_reference(rf, x0, MERTON_LB, MERTON_UB)["x"] - truth)
    return {k: np.array(v) for k, v in errs.items()}


def iid_iv_noise(seed: int, n: int, sd: float) -> np.ndarray:
    """sd·default_rng(seed).standard_normal(n) (CH-G2 seeds 10000.., FT-G3 seeds 30000..)."""
    return sd * np.random.default_rng(seed).standard_normal(n)


CHG2_START_FACTORS = (1.1, 1.1, 0.9, 1.1)


def se_coverage_study(seeds: Sequence[int], weights="vega", *, params=MERTON_CHG1, noise=0.002) -> dict:
    """CH-G2 reference loop (slow; MC documentation): Merton CH-G1 design, iid IV noise, one start at
    truth × (1.1, 1.1, .9, 1.1); per seed the estimate and its classical / HC1 SEs (CH5 recipe)."""
    d = design_merton_chg1()
    qt = merton_quotes(params, d)
    w = vega_weights(qt) if weights == "vega" else unit_weights(d.n)
    f = merton_iv_function(d)
    x0 = np.asarray(params) * np.asarray(CHG2_START_FACTORS)
    est, cl, hc = [], [], []
    for s in seeds:
        y = qt.iv + iid_iv_noise(s, d.n, noise)
        rf = residual_function(f, y, w, "iv")
        fit = fit_reference(rf, x0, MERTON_LB, MERTON_UB)
        rep = se_report(rf, fit["x"], MERTON_LB, MERTON_UB, fit["active_mask"])
        est.append(fit["x"])
        cl.append(rep["classical"])
        hc.append(rep["hc1"])
    return {"estimates": np.array(est), "se_classical": np.array(cl), "se_hc1": np.array(hc)}


# --------------------------------------------------------------------------------------------- #
# FT3 starts and the MS-37 smile table
# --------------------------------------------------------------------------------------------- #
def atm_iv_linear(k, iv) -> float:
    """IV at k = 0, linear in k between the two nodes bracketing 0 (a node at 0 returns its IV)."""
    k = np.asarray(k, float)
    iv = np.asarray(iv, float)
    o = np.argsort(k)
    k, iv = k[o], iv[o]
    hit = np.flatnonzero(k == 0.0)
    if hit.size:
        return float(iv[hit[0]])
    j = int(np.searchsorted(k, 0.0))
    if j == 0 or j == k.size:
        raise ValueError("k = 0 is not bracketed by the nodes")
    return float(iv[j - 1] + (iv[j] - iv[j - 1]) * (0.0 - k[j - 1]) / (k[j] - k[j - 1]))


def merton_variance_matched_start(sigma_atm, *, lam0=0.5, mu0=-0.05, delta0=0.15, lb_sigma=0.01) -> dict:
    """FT3: σ0² = σ_ATM² − λ0(μ0² + δ0²); when that is below 1e-8, σ0 = max(σ_ATM/2, lb_σ) and
    ``fallback`` is True."""
    v = sigma_atm * sigma_atm - lam0 * (mu0 * mu0 + delta0 * delta0)
    if v < 1e-8:
        return {"sigma": max(0.5 * sigma_atm, lb_sigma), "lam": lam0, "mu_j": mu0, "delta": delta0,
                "fallback": True}
    return {"sigma": math.sqrt(v), "lam": lam0, "mu_j": mu0, "delta": delta0, "fallback": False}


def heston_seed_v0_theta(quotes: Quotes) -> dict[str, float]:
    """FT3 formula part: v0 = ATM IV² of the shortest slice, θ* = ATM IV² of the longest (``atm_iv_linear``)."""
    d = quotes.design
    out = {}
    for name, t in (("v0", d.taus[0]), ("theta", d.taus[-1])):
        sel = d.tau == t
        out[name] = atm_iv_linear(d.k[sel], quotes.iv[sel]) ** 2
    return out


MS37_TRIPLES = ((0.20, 0.25, 0.30), (-0.30, -0.25, -0.20), (-0.05, 0.0, 0.05))


def merton_smile_table(params=MERTON_SET_B, T=0.1, triples=MS37_TRIPLES) -> dict[str, Any]:
    """MS-37: IVs at x = ln(K/F) triples (OTM legs) and their second differences v0 − 2v1 + v2."""
    S, r, q = SPOT["S"], SPOT["r"], SPOT["q"]
    rows = []
    for xs in triples:
        x = np.asarray(xs, float)
        F = S * math.exp((r - q) * T)
        d = QuoteDesign(np.full(3, T), F * np.exp(x), S=S, r=r, q=q)
        iv = merton_quotes(params, d).iv
        rows.append({"x": x, "iv": iv, "d2": float(iv[0] - 2.0 * iv[1] + iv[2])})
    return {"F": S * math.exp((r - q) * T), "rows": rows}


def merton_concavity_counts(params=MERTON_SET_B, Ts=(0.1, 0.25, 1.0, 3.0), *, thr=1e-9) -> dict[float, int]:
    """MS-37: number of interior points of x ∈ linspace(−.4, .4, 81) where the IV second difference is
    < −thr (``probe10_merton_smile.py``)."""
    S, r, q = SPOT["S"], SPOT["r"], SPOT["q"]
    x = np.linspace(-0.4, 0.4, 81)
    out = {}
    for T in Ts:
        F = S * math.exp((r - q) * T)
        iv = merton_quotes(params, QuoteDesign(np.full(x.size, T), F * np.exp(x), S=S, r=r, q=q)).iv
        d2 = iv[2:] - 2.0 * iv[1:-1] + iv[:-2]
        out[float(T)] = int(np.sum(np.isfinite(d2) & (d2 < -thr)))
    return out


# --------------------------------------------------------------------------------------------- #
# golden index (contract Appendix A, calib domain)
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision
    results computed once with this module; MC entries are documentation), provenance ``label``,
    ``errata`` ids, contract section ``where``, and ``note``."""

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


#: Appendix A ids of this domain (CH-G5 is Measured scipy behaviour, not an oracle golden)
APPENDIX_A_IDS = ("CH-G1", "CH-G2", "CH-G3", "CH-G4", "FT-G1", "FT-G2", "FT-G3", "FT-G4", "FT-G5", "FT-G6",
                  "FT-G7", "MS-37 table")

# Full-precision constants computed once with this module on numpy 2.5.5 / scipy 1.18.1 (gen script in
# the G0-calib scratch folder); the self-test recomputes every one of them.
_CHG1_LHS = ((1.1472469020818528, 4.033585575305464, -0.7081378214280224, 0.6387798128793066), (1.945545211095255,
    1.5414612202490918, -0.0801152437850462, 0.48969206979713636), (1.2152712291158942, 2.124283276499564,
    0.46824976587745204, 0.13814352329170154), (0.25492327436953904, 0.38367755426188344,
    0.9988839743156845, 0.40220539707769354), (0.6808457098233165, 3.6504592762678163, -0.324621307771624,
    0.8790064419478626))
_CHG1_IV = (0.271664911335852, 0.2610022224508864, 0.24863435773991754, 0.2342201802614271, 0.2183356148699267,
    0.20278866679585916, 0.189685361105083, 0.1799694391575678, 0.17328870840816157, 0.16884871500675763,
    0.16599626112770893, 0.16437531117999682, 0.1639502488888191, 0.23171431187938485, 0.22493805592059052,
    0.21773451045769288, 0.21023799910421842, 0.20274418372629643, 0.19563300623285618,
    0.18923731175363512, 0.18374533002032745, 0.17918899810861189, 0.17549435378964912,
    0.17254281026534113, 0.17021430560455586, 0.1684095484300458, 0.20938278594726928, 0.20586530759074562,
    0.20234763194544014, 0.19886776491922198, 0.1954709561784777, 0.19220411504545204, 0.18910969059452382,
    0.18622080765947663, 0.18355876164585827, 0.18113297337950168, 0.1789427491273351, 0.17697992862222994,
    0.17523164224260052)
_CHG1_VEGA = (1.4908017414534713, 2.459558916346459, 3.902235612017313, 5.958825243748613, 8.815983780923428,
    12.613943814851853, 16.869311087897607, 19.709830062871667, 18.770943901023983, 13.909799743594908,
    7.846950026859203, 3.3643455032698903, 1.1202132061199976, 4.504424152280676, 6.575553529892219,
    9.32917264672298, 12.826617620082684, 16.995145507472895, 21.474798690364178, 25.472730059251088,
    27.83583970615603, 27.514503288236575, 24.230036260134728, 18.80151440935737, 12.765446550323862,
    7.557470444728374, 12.113476638898428, 15.711977757450873, 19.875978885534412, 24.449363452190713,
    29.14110198411457, 33.5169903845835, 37.032966607413144, 39.123720392596844, 39.338285870743796,
    37.483749090718916, 33.71777066903149, 28.53960201835238, 22.670343365231478)
_LHS_5_4_U = ((0.5714808553175139, 0.8067171150610928, 0.1459310892859888, 0.6351311241205118),
    (0.9726357844699773, 0.30829224404981836, 0.4599423781074769, 0.48453744423953166),
    (0.6056639342290926, 0.4248566552999128, 0.734124882938726, 0.12943790231485003),
    (0.12307702229625077, 0.07673551085237669, 0.9994419871578423, 0.396167067755246),
    (0.3371083968961389, 0.7300918552535632, 0.337689346114188, 0.8777842847958208))
_LHS_5_4_P = ((2, 4, 0, 3), (4, 1, 2, 2), (3, 2, 3, 0), (0, 0, 4, 1), (1, 3, 1, 4))
_LHS_7_3_U = ((0.2905122250436377, 0.8185222066328491, 0.3108079458003656), (0.6947398460499838,
    0.3630658886070131, 0.1856731272196264), (0.4889553173139512, 0.5754742387350661,
    0.44632618235708055), (0.952946344956233, 0.9495985016534644, 0.9450550159258935),
    (0.7690967934659833, 0.28531570511274446, 0.14011933411089), (0.09793456921152781,
    0.09292275375254519, 0.6697781043672771), (0.19841734628272908, 0.4478709292889159,
    0.8173554771705831))
_HESTON_LHS = ((8.70827117116903, 0.9726385208915304, 0.3337938097089569, 0.3195648714587388, 0.8845489904951077),
    (16.11522204523956, 0.22493416963438279, 1.607033399986791, 0.05881692882507028,
    0.5231247145940211), (13.537942861939008, 0.5994820429591264, 2.3905395325881855,
    -0.7250574230015144, 0.3301588460680379), (2.762410028822618, 0.07787650636734117,
    2.482787710003402, -0.311093259258445, 0.7051003574086956), (5.248347018484704, 0.6971973550591812,
    1.139913724940702, 0.9726437889761171, 0.07165188343787986))
_CHG4_SLICE = {0.1: (1980.350136658661, -0.9999069207345787, 2.7362824125189187), 0.5: (463.60103995229497,
    -0.9997170133554296, 1.8581819050483155), 2.0: (1363.6107154323151, -0.9999218581243332,
    2.1569263695276617)}
_CHG4_RELSE_05 = (2.5660734766072166, 4.4072831357108, 0.1840017030810153, 0.12134171494717622, 2.194029984682468)
_CHG4_JOINT5 = 4.51114964668172
_CHG4_JOINT5_RELSE = (0.0427290819277639, 0.011482330543336607, 0.016740009634595134, 0.006353136244701601,
    0.006800935365742794)
_CHG4_JOINT2 = 5.469326631979978
_FTG1_IV = (0.24278273089278968, 0.23286044281747584, 0.22231983281648546, 0.2110398313548603, 0.198862269407,
    0.185589376428041, 0.17104899328832432, 0.15557875803697943, 0.14170873629488653, 0.1336168626997487,
    0.1312126657734118, 0.26492412495523043, 0.25185659764971907, 0.23782359031677544, 0.2225902685254285,
    0.2058322718343047, 0.1871420108447509, 0.16630263256217803, 0.14496483646497196, 0.13045216391044817,
    0.12731871922596777, 0.13008074389631127, 0.27919225238380063, 0.2637122221106333, 0.24704919154015265,
    0.22893337381994783, 0.20902699711238407, 0.18699292948945456, 0.16292463102041022, 0.1394535862717346,
    0.1257828519932104, 0.1253231907032196, 0.1305607559650888, 0.28713323479928693, 0.26999522389180125,
    0.2516736778571457, 0.2319627509925831, 0.21064054553636005, 0.18755465065174107, 0.16301634783374103,
    0.1395597936479845, 0.12533937107884913, 0.12428340678066976, 0.12963849996691798, 0.2867711217308445,
    0.2695793119701562, 0.2514159472872429, 0.2321550130672607, 0.21167493190944536, 0.1899320292439413,
    0.16725183357381493, 0.14541415565042687, 0.12978850461433553, 0.12504012552782842,
    0.12766456950471708)
_FTG1_SEED = (0.027949632033281914, 0.02617678525803041)
_FTG2_IV = (0.2228750977592349, 0.21130279133010568, 0.19881340251865506, 0.18522865800758842,
    0.17044875127754452, 0.15505084670615574, 0.1419920132811634, 0.13495192561916303, 0.23944397675588358,
    0.22412881010444088, 0.20731955308198968, 0.1886351274779904, 0.1679462029977772, 0.14734589036485535,
    0.1342477986897807, 0.13148630545608103, 0.24999429932176045, 0.23212802822216796, 0.2125123184594302,
    0.19082239575634627, 0.1672722951970863, 0.1449092719015306, 0.13218494117341095, 0.13107919981829272,
    0.25547686510639966, 0.23636749321047115, 0.21569980987018555, 0.19337425475560766,
    0.16985277403013377, 0.1477595718484746, 0.13382628344418748, 0.1311077445096977, 0.25423219396299757,
    0.23599488261749213, 0.21666220514560514, 0.1962632215929099, 0.1752112777777407, 0.15510862136300116,
    0.13987660888583084, 0.13309153424934705)
_FTG5 = {('single', 'price_unit', 'price'): (0.0061986338805955455, 0.170109929973254, 0.036704175130224614,
    0.009253671482835806), ('single', 'iv_vega', 'price'): (0.00850579136173196, 0.24273605940769724,
    0.0472431935889033, 0.012253706696194258), ('single', 'price_unit', 'iv'): (0.0636902486779064,
    1.6136102768474025, 0.3908585876599251, 0.08679370420558294), ('single', 'iv_vega', 'iv'):
    (0.05200248924043775, 1.2757982776433274, 0.336734465023718, 0.08624756151240426), ('multi', 'price_unit',
    'price'): (0.00227469536252855, 0.06798149296927287, 0.008922931621747185, 0.005890305412308929),
    ('multi', 'iv_vega', 'price'): (0.002818645950824991, 0.08331480789499796, 0.011344098792778206,
    0.007033968406698202), ('multi', 'price_unit', 'iv'): (0.026240330714117986, 0.7995947170746031,
    0.10505972318542767, 0.07305577408044933), ('multi', 'iv_vega', 'iv'): (0.018031171876266117,
    0.5506105594112667, 0.06569009618229131, 0.05261248303654197)}
_FTG6_ATM = (0.1775924832606976, 0.18278907432903302, 0.18689241092345726)
_FTG6_SIGMA0 = 0.14460928633412434
_FTG6_IV = (0.26170947794980287, 0.23357750571144564, 0.20702643487918, 0.1881534987920458, 0.1775924832606976,
    0.17272256153789972, 0.17179273936459155, 0.1745553107088138, 0.18144419373710446, 0.22524153830128785,
    0.2108705375346699, 0.1985644404713845, 0.18924007032875162, 0.18278907432903302, 0.178649372613653,
    0.1762929354380126, 0.17538281460858085, 0.1757572934736012, 0.20697338148814626, 0.20058764570668886,
    0.19509248332329077, 0.19054334237754128, 0.18689241092345726, 0.18403870089220364, 0.1818689995518425,
    0.18028033153717354, 0.17918813072061296)
_FTG6_SETB_IV = (0.36304862393285486, 0.33375408736748724, 0.313634500328158, 0.3047427166360871,
    0.3062971748552077, 0.31679336766425326, 0.3345178019121109, 0.3571095711840627,
    0.3817427845356448, 0.34211270940655214, 0.3318281321507237, 0.32606856392049277,
    0.32473846363702885, 0.32735017263971156, 0.33325229185937044, 0.34171575880961735,
    0.3519671128427255, 0.3632412301484127, 0.34345987338040496, 0.3415285746631468,
    0.3411098469975906, 0.34202976240511207, 0.3440793889167515, 0.34703937047946254,
    0.3506957676914001, 0.35485042264507716, 0.3593279084074421)
_FTG7 = {(0.25,): (23.27513944989146, 0.00017718888394667627, 0.005211963057515219, 0.0005918379591435876,
    0.0005117458107805875), (0.5,): (71.10021150774061, 0.0005388342274423129, 0.015179333515014761,
    0.0019437276462723801, 0.001171435191560391), (1.0,): (328.93054395203626, 0.002591444014059492,
    0.0663749250289427, 0.00887074004516798, 0.0038474897898817333), (0.25, 0.5, 1.0): (38.04122063372414,
    0.0001559180994567459, 0.004716159038805287, 0.0005409883077573634, 0.0004504350945488213)}
_MS37_IV = ((0.46730204507244155, 0.5210145420221706, 0.5682266667074031), (0.515669617609144, 0.4704398081119524,
    0.419330457177573), (0.28206118485333576, 0.27780731698961947, 0.2990347241110045))
_MS37_D2 = (-0.006500372264496512, -0.00587954143718783, 0.025481274985101332)
_MS37_COUNTS = {0.1: 48, 0.25: 35, 1.0: 5, 3.0: 0}

_TAUS3 = (0.25, 0.5, 1.0)
_TAUS5 = (0.1, 0.25, 0.5, 1.0, 2.0)
_MERTON_BOUNDS = {"sigma": (0.01, 2.0), "lam": (0.0, 5.0), "mu_j": (-1.0, 1.0), "delta": (0.01, 1.0)}
_HESTON_BOUNDS = {"kappa": (0.01, 20.0), "theta": (1e-4, 1.0), "xi": (0.01, 3.0), "rho": (-0.999, 0.999),
                  "v0": (1e-4, 1.0)}

_G = [
    Golden("CH-G1",
           {"model": "merton", "truth": MERTON_CHG1, **SPOT, "taus": _TAUS3, "k": "linspace(-0.3, 0.2, 13)",
            "rights": "OTM", "weights": "vega", "bounds": _MERTON_BOUNDS, "lhs_seed": 0, "n_starts": 5,
            "space": "iv"},
           {"lhs_starts": _CHG1_LHS, "iv": _CHG1_IV, "vega": _CHG1_VEGA,
            "measured_max_rel_err": (6.4e-14, 1.4e-9, 7.6e-14, 2.7e-12, 1.1e-11)},
           "Derived", (), "§3.2",
           "Noise-free Merton round trip: every CH4 LHS start recovers the truth (contract rtol 1e-6); the "
           "measured errors (readers, through the library IV solver) are documentation; the oracle's own fit "
           "reaches the same order (fit_reference)."),
    Golden("CH-G2",
           {"model": "merton", "truth": MERTON_CHG1, **SPOT, "taus": _TAUS3, "k": "linspace(-0.3, 0.2, 13)",
            "noise_iv_sd": 0.002, "seeds": (10000, 10039), "x0_factors": CHG2_START_FACTORS, "n_starts": 0},
           {"vega_mc_sd": (0.0038, 0.1788, 0.0351, 0.0168),
            "vega_mean_classical": (0.00578, 0.3420, 0.0687, 0.0289),
            "vega_mean_sandwich": (0.00378, 0.2075, 0.0406, 0.0166), "vega_classical_ratio": (1.52, 1.96),
            "vega_sandwich_ratio": (0.99, 1.16), "unit_classical_ratio": (0.92, 0.86, 0.71, 0.64)},
           "MC", ("MS-33",), "§0.4, §3.2",
           "SE coverage (slow): sandwich/MC-sd in [0.7, 1.45] under vega weights, classical/MC-sd > 1.3 for "
           "sigma; unit weights classical/MC-sd in [0.5, 2.0]. Values are the ERRATA MS-33 documentation; "
           "se_coverage_study is the reference loop."),
    Golden("CH-G3",
           {"algorithm": "CH4", "rng": "numpy.random.default_rng(seed)", "seed": 0},
           {"u_5x4": _LHS_5_4_U, "perms_5x4": _LHS_5_4_P, "u_7x3": _LHS_7_3_U,
            "merton_starts_seed0": _CHG1_LHS, "heston_starts_seed0": _HESTON_LHS},
           "Derived", (), "§3.2",
           "One point per stratum per dimension; perm_j = rng.permutation(n) for j = 0..d-1, then "
           "U = rng.random((n, d)); identical to the readers' Generator.permuted form (critic/lhs_equiv.py)."),
    Golden("CH-G4",
           {"model": "heston", "truth": HESTON_TRUTH, **SPOT, "n_strikes": 11,
            "k": "linspace(-2.5, 1.5, 11)*0.2*sqrt(tau)", "weights": "unit", "noise_iv_sd": 0.002,
            "fd_rule": "h = 1e-5*max(|x|, 1e-2), central", "joint_taus": _TAUS5},
           {"slice": _CHG4_SLICE, "rel_se_tau_0.5": _CHG4_RELSE_05, "joint5_cond_n": _CHG4_JOINT5,
            "joint5_rel_se": _CHG4_JOINT5_RELSE, "joint_0.25_1_cond_n": _CHG4_JOINT2},
           "Derived", ("HP-30",), "§0.4, §3.2",
           "slice[tau] = (cond_n with all five free, corr(theta, v0), cond_n with kappa, theta fixed)."),
    Golden("FT-G1",
           {"model": "heston", "truth": HESTON_TRUTH, **SPOT, "taus": _TAUS5, "n_strikes": 11,
            "k": "linspace(-2.5, 1.5, 11)*0.2*sqrt(tau)", "rights": "OTM", "bounds": _HESTON_BOUNDS,
            "lhs_seed": 0, "n_starts": 5, "nonslow_taus": (0.25, 1.0),
            "nonslow_x0_factors": (1.05, 0.95, 1.05, 0.95, 1.05)},
           {"iv": _FTG1_IV, "seed_v0_theta": _FTG1_SEED, "measured_max_rel_err": (2.78e-13, 1.28e-13)},
           "Derived", (), "§5.2",
           "Noise-free joint Heston data priced by the oracle Lewis pricer; the recovery errors were measured "
           "with the library pricer (documentation). seed_v0_theta is the FT3 formula on these IVs."),
    Golden("FT-G2",
           {"model": "heston", "truth": HESTON_FTG2_TRUTH, **SPOT, "taus": _TAUS5, "z": FTG2_Z,
            "K": "F*exp(z*0.2*sqrt(T))", "rights": "OTM", "x0": (1.0, 0.06, 0.8, -0.3, 0.05), "n_starts": 0},
           {"iv": _FTG2_IV, "measured_max_rel_err": 1.4e-13},
           "Derived", (), "§5.2", "Second noise-free design (contract rtol 1e-8)."),
    Golden("FT-G3",
           {"design": "FT-G1", "noise_iv_sd": 0.005, "seeds": (30000, 30011),
            "x0_factors": (1.3, 1.2, 0.8, 0.9, 1.2), "n_starts": 0},
           {"max_abs_drho": 0.018, "max_rel_v0": 0.026, "max_rel_theta": 0.042, "max_rel_kappa": 0.149,
            "max_rel_xi": 0.078,
            "noise_0.002": {"max_abs_drho": 0.007, "max_rel_v0": 0.010, "max_rel_theta": 0.017}},
           "MC", ("HP-30",), "§5.2",
           "Noisy joint recovery (slow): |drho| <= 0.05, v0 and theta within 10 % relative; iid_iv_noise "
           "generates the noise (default_rng(seed).standard_normal)."),
    Golden("FT-G4",
           {"model": "merton", "truth": MERTON_CHG1, **SPOT, "seeds": (20000, 20024),
            "noise": "U(-1, 1)*0.5*max(0.05, 0.02 P)",
            "single": "T 0.25 calls K 50..105 step 5, price space, unit weights",
            "multi": "CH-G1 design, IV space, vega weights", "x0": FTG4_START, "n_starts": 0},
           {"rms_price_single": (0.0162, 0.759, 0.223, 0.118), "rms_iv_single": (0.0154, 0.546, 0.801, 0.761),
            "rms_iv_multi": (0.0056, 0.294, 0.056, 0.036), "ratio_sigma": 2.9},
           "MC", ("MS-34",), "§0.4, §5.2",
           "Seeded bug-#15 study (slow); bug15_seeded_quotes keeps the probe3c draw order (single first)."),
    Golden("FT-G5",
           {"model": "merton", "truth": MERTON_SET_A, **SPOT, "single": "T 0.25 calls K 60..105 step 5",
            "multi": "Set A, 27 OTM quotes", "price_noise_sd": "0.05/sqrt(12)", "iv_noise_sd": 0.01,
            "keys": "(design, estimator, noise) -> SEs of (sigma, lam, mu_j, delta)"},
           {"se": _FTG5},
           "Derived", ("MS-34",), "§0.4, §5.2",
           "Deterministic sandwich SEs: SE(sigma) price noise 0.0062 (single, price, unit) vs 0.0028 (multi, "
           "IV, vega); IV noise 0.0637 vs 0.0180; IV-vega on the single-expiry quotes 0.0085 / 0.0520."),
    Golden("FT-G6",
           {"model": "merton", "truth": MERTON_SET_A, **SPOT, "taus": _TAUS3, "K/F": SET_A_KF, "rights": "OTM",
            "set_b": MERTON_SET_B, "start": {"lam0": 0.5, "mu0": -0.05, "delta0": 0.15}},
           {"atm_iv": _FTG6_ATM, "sigma0": _FTG6_SIGMA0, "iv": _FTG6_IV, "set_b_iv": _FTG6_SETB_IV,
            "measured_max_err": {"set_a": 3.6e-14, "set_b": 1.35e-7}},
           "Derived", ("MS-04",), "§5.2",
           "Set A quotes, ATM IVs at K = F (the median-slice sigma_ATM gives the variance-matched sigma0) and "
           "the CodeArmo set B IVs (ERRATA MS-04 parameter set)."),
    Golden("FT-G7",
           {"model": "merton", "truth": MERTON_SET_A, **SPOT, "K/F": SET_A_KF, "weights": "unit",
            "noise_iv_sd": 1e-4, "fd_rule": "h = 1e-5*max(|x|, 1e-2), central",
            "keys": "taus -> (cond_n, SE sigma, SE lam, SE mu_j, SE delta)"},
           {"by_taus": _FTG7},
           "Derived", (), "§5.2",
           "Revision 2 values (Appendix C F2): only the tau 1 slice is weakly identified (cond_n > 1e2)."),
    Golden("MS-37 table",
           {"model": "merton", "params": MERTON_SET_B, **SPOT, "T": 0.1, "x_triples": MS37_TRIPLES,
            "count_grid": "linspace(-0.4, 0.4, 81)", "count_threshold": 1e-9,
            "count_T": (0.1, 0.25, 1.0, 3.0)},
           {"iv": _MS37_IV, "second_diff": _MS37_D2, "concave_counts": _MS37_COUNTS},
           "Corrected", ("MS-37",), "§0.4, §5.2",
           "Merton IVs are concave in the wings (second differences -6.50e-3 / -5.88e-3) and convex near the "
           "money (+2.55e-2)."),
]
GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
