"""Independent golden oracle for the Phase 7 implied-vol surface (contract §1.4, sub-gate
G0-surface; unblocks B1 ``vol.surface``).

Purpose
    Every golden of contract §2.2 (SF-G1 ... SF-G9) comes from this module (or from in-test scipy),
    never from ``dlab.vol`` or any other library module. It is a plain numpy / scipy transcription
    ported from the reader scripts ``scratchpad/p7_design/surface_calib/`` (``common.py``,
    ``probe1_fwd_iv.py``, ``probe1b.py``, ``probe2_interp_arb.py``, ``probe2b.py``,
    ``probe7_roundtrip_iv.py``, ``probe9_rho0_sym.py``; contract Appendix B) with the parts that
    imported ``dlab`` removed. Validated by ``tests/infra/test_p7_oracle_surface.py``.

Models and equations (tau, T in ACT/365F years; DF the discount factor to the expiry)
    Black-76     c = DF [F N(d1) - K N(d2)], p = DF [K N(-d2) - F N(-d1)],
                 d1 = ln(F/K)/s + s/2, d2 = d1 - s, s = sigma sqrt(T); vega = DF F n(d1) sqrt(T)
                 (per 1.00 sigma). ``bs_spot`` is the spot form S e^{-qT} N(d1) - K e^{-rT} N(d2),
                 written separately, for the forward-space mapping check.
    Forward      contract SF4 / ``measures._edge_iv``: S' = F DF, r' = -ln(DF)/tau, q' = 0, so
    mapping      S' e^{-q' tau} = F DF and K e^{-r' tau} = K DF (Black-76 in spot form, exact).
    OTM leg      put for K < F, call for K >= F (SF4).
    IV           vectorized bisection on [1e-6, 5] (200 halvings at most, stop at b - a <= 1e-15 b);
                 NaN outside the open no-arbitrage band (DF (F - K)^+, DF F) (call) /
                 (DF (K - F)^+, DF K) (put).
    Parity       C - P = DF (F - K): OLS on centred strikes, y = C - P = a + b (K - K_bar),
                 DF = -b, F = K_bar + a / DF (the ``snapshot.parity_forward`` method, written
                 independently); WLS with weights v_i (the SF3 "wls_spread" fit, v = 1/(h_C^2 + h_P^2),
                 h = half spread; the full-spread form 1/(sp_C^2 + sp_P^2) is proportional); known DF:
                 F = sum v_i [(C_i - P_i)/DF + K_i] / sum v_i; the HP §6 A3 ATM window (|ln K/F| <= 0.1)
                 for the ERRATA HP-31 comparison only.
    Raw SVI      w(k) = a + b [rho (k - m) + sqrt((k - m)^2 + s^2)], w' = b [rho + (k - m)/R],
                 w'' = b s^2 / R^3, R = sqrt((k - m)^2 + s^2).
    Durrleman    g(k) = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2 (w > 0; NaN otherwise).
                 Density of ln K: p_k = g / sqrt(2 pi w) exp(-d_-^2/2), d_- = -k/sqrt(w) - sqrt(w)/2;
                 density in K (F = 1 in the SVI example, K = F e^k): p_K = p_k / K (Appendix C F5:
                 compare like with like).
    FD density   undiscounted Black call c(K) = Black76(F, K, tau, sigma(K), 1); the non-uniform
                 three-point second difference
                 c''(K_0) ~ 2 [c_+ (K_0 - K_-) - c_0 (K_+ - K_-) + c_- (K_+ - K_0)]
                            / ((K_+ - K_-)(K_+ - K_0)(K_0 - K_-)).
    Interpolants of w(k) per slice: "pchip" scipy ``PchipInterpolator``, "cubic"
                 ``CubicSpline(bc_type="natural")``, "linear" piecewise linear (w' the right-segment
                 slope at a node, the last segment's at the right end; w'' = 0).
    SF8 checks   (b) Durrleman g on ``check_points`` = 401 points uniform in k over [k_1, k_n],
                 flagged where g < -1e-8; (c) price convexity: the second difference above on the same
                 grid, flagged where < -1e-8 / F; (d) calendar: w_{i+1}(k) - w_i(k) < -tol.
    Time         SF7: w(tau) linear in tau at fixed k between slices; F, DF log-linear in tau; flat
                 extrapolation below tau_1: w = w_1 tau / tau_1 (constant IV).
    Lee          a wing slope (of w in k) is admissible when <= 2; raw SVI wings b (1 +- rho).
    Smile        GV-30 / SF10: beta = d sigma_K / d ln S = 0 (sticky strike), -skew (sticky
    dynamics     moneyness), +skew (sticky local vol), skew = d sigma / d ln K = w'(k) / (2 sigma tau).
    Heston       Lewis (2001) single integral on the u - i/2 contour with the Albrecher ("little
                 trap") CF of x = ln(S_T/F):
                 C = DF [F - sqrt(F K)/pi Int_0^inf Re(e^{i u ln(F/K)} phi(u - i/2)) / (u^2 + 1/4) du],
                 composite 64-node Gauss-Legendre on [0, 1e-3] and 40 geometric panels up to
                 u_max = max(200, 60 / sqrt(max(v0, theta) T)), vectorized over K (the reader's
                 ``common.heston_call_lewis``); the put by parity P = C - DF (F - K).
    Log contract (2 / (T DF)) Int_0^inf OTM(K) / K^2 dK by adaptive quad (split at F); a flat smile
                 gives sigma^2 (the SF11 / TR-P5-06 check).

Units
    Prices: currency per share (PV unless "undiscounted" is said). Vols decimal per sqrt(year), w
    decimal variance x years, k = ln(K/F) dimensionless. ``vol_pts`` values are 100 x decimal vol
    (display, documentation only). Densities per unit K (p_K) or per unit ln K (p_k).

Constants
    ``GOLDENS`` maps every Appendix A row of this domain (SF-G1 ... SF-G9) to a ``Golden`` with its
    inputs (``setup``), full-precision values computed with this module on numpy 2.5.5 / scipy 1.18.1,
    the provenance label, the ERRATA ids and the contract section. They are stored by recomputation,
    never copied from the contract's printed digits (documentation). ``compute_golden(id)``
    recomputes one entry; ``tests/infra/test_p7_oracle_surface.py`` checks every stored value against
    it on both venvs (rtol 1e-11 for closed forms and deterministic designs; ``ROUNDOFF_BOUNDS`` keys
    are roundoff-level errors, asserted as bounds, never as equalities; ``GOLDEN_TOLERANCES`` lists
    the few values whose last digits depend on second-difference roundoff). MC entries (SF-G3) are
    deterministic functions of their seeds and are recomputed too; builders compare against them
    through the contract's ratio rule, not as exact goldens.

Notes for builders
    * The SF-G8 IVs are computed here from the vectorized GL Lewis pricer and the bisection IV; the
      self-test checks the pricer against ``dlab.tests.oracles.heston_lewis`` (adaptive quad).
    * The SF-G6 density minima depend on the difference grid (the linear interpolant's node kinks
      are Dirac-like): the 4001-point values are documentation, the 401-point check-grid values are
      what the SF8 (c) rule sees. Signs and flagged locations are the asserted facts.
    * The SF-G9 skew from 41 interpolated nodes is grid-dependent; ``sfg9_skew`` reports the
      relative error of the PCHIP / natural-cubic slope at k = 0 on the stated grid (K = F (1 + x),
      x = linspace(-0.2, 0.2, 41)) to support the contract's rtol 2e-3.

Sources: Phase 7 interface contract §0.3 SF3-SF11, §1.4, §2.2, Appendix A (SF-G1 ... SF-G9),
    Appendix B, Appendix C (F5, F9); SPEC_heston_pq_box_rates §5, §6 A3; catalog HP.C06; ERRATA
    HP-03, HP-09, HP-25, HP-31, HP-33, DO-20, GV-30.

Limitations
    Proportional carry only (no discrete dividends). The bisection IV is accurate to about 1e-15
    relative in sigma where the price is well conditioned; it returns NaN outside the no-arbitrage
    band and is not a production solver (no low-vega or near-bound codes). The GL Lewis pricer has a
    fixed node set (no error estimate): it is validated against the adaptive-quad oracle on the SF-G6 /
    SF-G8 points only. Calendar tolerances from quote spreads (SF8 d) are not modelled (tol = 1e-10).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, optimize
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.special import ndtr

__all__ = [
    "black76", "black76_vega", "bs_spot", "forward_space_args", "otm_is_call", "iv_bisect",
    "parity_ols", "parity_wls", "parity_known_df", "parity_atm_window",
    "sfg1_cells", "sfg1_study", "sfg2_sigma", "sfg2_slice", "sfg2_study",
    "sfg3_sigma", "sfg3_quotes", "sfg3_study",
    "svi_raw", "durrleman_g", "durrleman_density_k", "durrleman_density_K", "svi_g_min",
    "svi_negative_interval", "svi_fd_density", "second_difference", "check_grid",
    "w_interpolant", "durrleman_scan", "price_convexity_scan", "svi_chain_study",
    "heston_cf", "heston_call_gl", "heston_put_gl", "sfg6_study", "sfg8_study",
    "total_variance_time", "loglinear_time", "flat_time_extrapolation", "calendar_gap",
    "lee_slope_ok", "svi_wing_slopes", "smile_dynamics_beta", "log_moneyness_skew_sigma",
    "skew_from_w", "sfg9_skew", "otm_black76", "log_contract_variance_quad", "iv_half_spread",
    "Golden", "GOLDENS", "APPENDIX_A_ROWS", "ROUNDOFF_BOUNDS", "GOLDEN_TOLERANCES",
    "compute_golden", "SVI_GJ", "SFG1", "SFG2", "SFG3", "SFG4", "SFG5", "SFG6", "SFG7", "SFG8",
    "SFG9", "SMILE_RULES", "INTERPOLANTS", "CHECK_POINTS", "G_TOL", "PRICE_TOL",
]


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({k: (_ro(v) if isinstance(v, Mapping) else v) for k, v in d.items()})


# --------------------------------------------------------------------------------------------- #
# 1. Black-76, spot form, forward-space mapping, bisection IV
# --------------------------------------------------------------------------------------------- #
def black76(F, K, T, sigma, DF, call=True):
    """Black-76 present value: DF E[(F_T - K)^+] (call) or DF E[(K - F_T)^+] (put); broadcast."""
    F, K, T, sigma, DF = np.broadcast_arrays(*(np.asarray(x, float) for x in (F, K, T, sigma, DF)))
    s = sigma * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = np.log(F / K) / s + 0.5 * s
    d2 = d1 - s
    c = DF * (F * ndtr(d1) - K * ndtr(d2))
    p = DF * (K * ndtr(-d2) - F * ndtr(-d1))
    call = np.broadcast_to(np.asarray(call, bool), c.shape)
    return np.where(call, c, p)


def black76_vega(F, K, T, sigma, DF):
    """Black-76 vega dV/dsigma per 1.00 sigma (same for call and put)."""
    F, K, T, sigma, DF = np.broadcast_arrays(*(np.asarray(x, float) for x in (F, K, T, sigma, DF)))
    s = sigma * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    return DF * F * np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) * np.sqrt(T)


def bs_spot(S, K, T, r, q, sigma, call=True):
    """Generalized Black-Scholes in spot form (written separately from ``black76``)."""
    S, K, T, r, q, sigma = np.broadcast_arrays(*(np.asarray(x, float) for x in (S, K, T, r, q, sigma)))
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / v + 0.5 * v
    d2 = d1 - v
    Sq = S * np.exp(-q * T)
    Kr = K * np.exp(-r * T)
    call = np.broadcast_to(np.asarray(call, bool), d1.shape)
    return np.where(call, Sq * ndtr(d1) - Kr * ndtr(d2), Kr * ndtr(-d2) - Sq * ndtr(-d1))


def forward_space_args(F, DF, tau):
    """The SF4 mapping (S', r', q') = (F DF, -ln(DF)/tau, 0) for a spot-form solver."""
    F, DF, tau = (np.asarray(x, float) for x in (F, DF, tau))
    return F * DF, -np.log(DF) / tau, np.zeros(np.broadcast(F, DF, tau).shape)


def otm_is_call(K, F):
    """True where the OTM leg is the call (K >= F), False for the put (K < F) (SF4)."""
    return np.asarray(K, float) >= np.asarray(F, float)


def iv_bisect(price, F, K, T, DF, call=True, *, lo=1e-6, hi=5.0, n_iter=200):
    """Vectorized bisection Black-76 IV; NaN outside the open band (intrinsic, upper bound)."""
    price, F, K, T, DF = np.broadcast_arrays(*(np.asarray(x, float) for x in (price, F, K, T, DF)))
    call = np.broadcast_to(np.asarray(call, bool), price.shape)
    a = np.full(price.shape, float(lo))
    b = np.full(price.shape, float(hi))
    for _ in range(n_iter):
        m = 0.5 * (a + b)
        up = black76(F, K, T, m, DF, call) < price
        a = np.where(up, m, a)
        b = np.where(up, b, m)
        if np.all(b - a <= 1e-15 * b):
            break
    out = 0.5 * (a + b)
    lower = np.where(call, DF * np.maximum(F - K, 0.0), DF * np.maximum(K - F, 0.0))
    upper = np.where(call, DF * F, DF * K)
    with np.errstate(invalid="ignore"):
        bad = ~((price > lower) & (price < upper))
    return np.where(bad, np.nan, out)


def iv_half_spread(bid, ask, vega):
    """Linearized IV half spread (ask - bid) / (2 vega) (SF4); NaN when bid or ask is NaN."""
    return (np.asarray(ask, float) - np.asarray(bid, float)) / (2.0 * np.asarray(vega, float))


# --------------------------------------------------------------------------------------------- #
# 2. parity fits
# --------------------------------------------------------------------------------------------- #
def parity_wls(K, C, P, w=None) -> dict[str, float]:
    """Weighted LS of y = C - P on centred strikes: y = a + b (K - K_bar_w); DF = -b,
    F = K_bar_w + a/DF. ``w`` None -> OLS. Returns F, DF, n_pairs, resid_sd (unweighted, n - 2 dof)."""
    K, C, P = (np.asarray(x, float) for x in (K, C, P))
    w = np.ones_like(K) if w is None else np.broadcast_to(np.asarray(w, float), K.shape)
    y = C - P
    Kb = float(np.sum(w * K) / np.sum(w))
    x = K - Kb
    b = float(np.sum(w * x * y) / np.sum(w * x * x))
    a = float(np.sum(w * y) / np.sum(w))           # the centred design makes the intercept the mean
    DF = -b
    F = Kb + a / DF
    resid = y - (a + b * x)
    n = K.size
    resid_sd = float(math.sqrt(np.sum(resid * resid) / (n - 2))) if n > 2 else math.nan
    return {"F": F, "DF": DF, "n_pairs": int(n), "resid_sd": resid_sd}


def parity_ols(K, C, P) -> dict[str, float]:
    """OLS parity fit on all pairs (the ``snapshot.parity_forward`` method, SF3)."""
    return parity_wls(K, C, P, None)


def parity_known_df(K, C, P, DF, w=None) -> float:
    """Known-DF forward F = sum v_i [(C_i - P_i)/DF + K_i] / sum v_i (equal weights if ``w`` None)."""
    K, C, P = (np.asarray(x, float) for x in (K, C, P))
    w = np.ones_like(K) if w is None else np.broadcast_to(np.asarray(w, float), K.shape)
    Fk = (C - P) / DF + K
    return float(np.sum(w * Fk) / np.sum(w))


def parity_atm_window(K, C, P, F_ref, width=0.10) -> dict[str, float]:
    """OLS on the pairs with |ln(K/F_ref)| <= width (HP §6 A3; ERRATA HP-31 comparison only)."""
    K = np.asarray(K, float)
    sel = np.abs(np.log(K / F_ref)) <= width
    return parity_wls(K[sel], np.asarray(C, float)[sel], np.asarray(P, float)[sel], None)


# --------------------------------------------------------------------------------------------- #
# 3. SF-G1 forward-space IV design
# --------------------------------------------------------------------------------------------- #
SFG1 = _ro({"n": 4000, "seed": 7, "F0": 100.0, "logF_half_width": 0.1,
            "taus": (1 / 365, 7 / 365, 0.1, 0.5, 1.0, 3.0), "rate_lo": -0.02, "rate_hi": 0.08,
            "sigma_lo": 0.05, "sigma_hi": 1.2, "n_sd": 3.0})


def sfg1_cells(n: int | None = None, seed: int | None = None) -> dict[str, np.ndarray]:
    """The SF-G1 cells (reader ``probe1_fwd_iv`` part a; draw order F, T, DF, sigma, k):
    F = 100 e^{U(-.1, .1)}, T from the six maturities, DF = e^{-U(-.02, .08) T}, sigma ~ U(.05, 1.2),
    k ~ U(-3, 3) sigma sqrt(T), K = F e^k, the OTM leg, its Black-76 PV price."""
    n = SFG1["n"] if n is None else int(n)
    rng = np.random.default_rng(SFG1["seed"] if seed is None else seed)
    F = SFG1["F0"] * np.exp(rng.uniform(-SFG1["logF_half_width"], SFG1["logF_half_width"], n))
    T = rng.choice(np.asarray(SFG1["taus"], float), n)
    DF = np.exp(-rng.uniform(SFG1["rate_lo"], SFG1["rate_hi"], n) * T)
    sig = rng.uniform(SFG1["sigma_lo"], SFG1["sigma_hi"], n)
    k = rng.uniform(-SFG1["n_sd"], SFG1["n_sd"], n) * sig * np.sqrt(T)
    K = F * np.exp(k)
    call = otm_is_call(K, F)
    price = black76(F, K, T, sig, DF, call)
    return {"F": F, "T": T, "DF": DF, "sigma": sig, "k": k, "K": K, "call": call, "price": price}


def sfg1_study() -> dict[str, Any]:
    """Bisection IV on every SF-G1 cell: count of finite IVs and the max |sigma_hat - sigma|."""
    c = sfg1_cells()
    iv = iv_bisect(c["price"], c["F"], c["K"], c["T"], c["DF"], c["call"])
    fin = np.isfinite(iv)
    return {"n_cells": int(iv.size), "n_finite": int(fin.sum()),
            "max_abs_err": float(np.max(np.abs(iv[fin] - c["sigma"][fin])))}


# --------------------------------------------------------------------------------------------- #
# 4. SF-G2 smile round trip, SF-G3 parity weighting (HP-31)
# --------------------------------------------------------------------------------------------- #
SFG2 = _ro({"S": 100.0, "r": 0.04, "q": 0.015, "taus": (7 / 365, 30 / 365, 0.25, 1.0, 3.0),
            "n_strikes": 41, "n_sd": 3.0, "sd_vol": 0.2, "strike_decimals": 2})


def sfg2_sigma(k, tau):
    """SF-G2 smile sigma(k, tau) = 0.2 - 0.3 k / (1 + 2 tau) + 0.5 k^2."""
    k = np.asarray(k, float)
    return 0.2 - 0.3 * k / (1.0 + 2.0 * tau) + 0.5 * k * k


def sfg2_slice(tau: float) -> dict[str, Any]:
    """One SF-G2 expiry: 41 strikes F e^{x 0.2 sqrt(tau)}, x = linspace(-3, 3, 41), rounded to
    cents; calls and puts priced by Black-76 at the true F, DF (noise-free)."""
    S, r, q = SFG2["S"], SFG2["r"], SFG2["q"]
    F = S * math.exp((r - q) * tau)
    DF = math.exp(-r * tau)
    sd = SFG2["sd_vol"] * math.sqrt(tau)
    K = np.round(F * np.exp(np.linspace(-SFG2["n_sd"], SFG2["n_sd"], SFG2["n_strikes"]) * sd),
                 SFG2["strike_decimals"])
    k = np.log(K / F)
    v = sfg2_sigma(k, tau)
    return {"tau": tau, "F": F, "DF": DF, "K": K, "k": k, "sigma": v,
            "C": black76(F, K, tau, v, DF, True), "P": black76(F, K, tau, v, DF, False)}


def sfg2_study() -> dict[str, Any]:
    """Parity OLS F / DF and the OTM bisection IV round trip per expiry, at (F_par, DF_true) and
    (F_par, DF_par): worst |F_par/F - 1|, |DF_par/DF - 1| and max |iv - sigma| over expiries."""
    out = {"max_rel_F": 0.0, "max_rel_DF": 0.0, "max_iv_err_curve_df": 0.0,
           "max_iv_err_parity_df": 0.0, "n_nodes": 0}
    for tau in SFG2["taus"]:
        s = sfg2_slice(tau)
        fit = parity_ols(s["K"], s["C"], s["P"])
        call = otm_is_call(s["K"], fit["F"])
        px = np.where(call, s["C"], s["P"])
        out["max_rel_F"] = max(out["max_rel_F"], abs(fit["F"] / s["F"] - 1.0))
        out["max_rel_DF"] = max(out["max_rel_DF"], abs(fit["DF"] / s["DF"] - 1.0))
        for key, DF in (("max_iv_err_curve_df", s["DF"]), ("max_iv_err_parity_df", fit["DF"])):
            iv = iv_bisect(px, fit["F"], s["K"], tau, DF, call)
            out[key] = max(out[key], float(np.max(np.abs(iv - s["sigma"]))))
        out["n_nodes"] += int(s["K"].size)
    return out


SFG3 = _ro({"S": 100.0, "r": 0.04, "q": 0.015, "T": 0.5, "K_lo": 60.0, "K_hi": 140.0,
            "K_step": 2.5, "rel_spread": 0.04, "min_spread": 0.05, "seed0": 1000, "n_seeds": 400,
            "atm_window": 0.10, "n_seeds_short": 50})


def sfg3_sigma(K, F, slope=0.25):
    """SF-G3 smile sigma = 0.2 - slope ln(K/F) + 0.4 ln^2(K/F) (contract slope 0.25; reader probe1
    (c) effectively used 0.05, see ``GOLDENS["SF-G3"].note``)."""
    x = np.log(np.asarray(K, float) / F)
    return 0.2 - slope * x + 0.4 * x * x


def sfg3_quotes(seed: int, *, slope: float = 0.25) -> dict[str, Any]:
    """One SF-G3 noisy chain: full spread max(.05, 4% of price) per leg; mids = true price + U(-.5,
    .5) x full spread, calls drawn first then puts from ``default_rng(seed)`` (reader probe1 c)."""
    S, r, q, T = SFG3["S"], SFG3["r"], SFG3["q"], SFG3["T"]
    DF = math.exp(-r * T)
    F = S * math.exp((r - q) * T)
    K = np.arange(SFG3["K_lo"], SFG3["K_hi"] + 0.01, SFG3["K_step"])
    vol = sfg3_sigma(K, F, slope)
    C = black76(F, K, T, vol, DF, True)
    P = black76(F, K, T, vol, DF, False)
    spC = np.maximum(SFG3["min_spread"], SFG3["rel_spread"] * C)
    spP = np.maximum(SFG3["min_spread"], SFG3["rel_spread"] * P)
    g = np.random.default_rng(seed)
    Cm = C + g.uniform(-0.5, 0.5, K.size) * spC
    Pm = P + g.uniform(-0.5, 0.5, K.size) * spP
    return {"F": F, "DF": DF, "K": K, "C_true": C, "P_true": P, "C": Cm, "P": Pm,
            "spread_C": spC, "spread_P": spP}


def sfg3_study(n_seeds: int | None = None, *, slope: float = 0.25) -> dict[str, Any]:
    """rmse / bias of F and rmse of DF over seeds seed0 .. seed0 + n_seeds - 1 for the OLS (all
    pairs), ATM-window OLS, spread WLS, known-DF WLS and known-DF equal-weight fits (ERRATA HP-31)."""
    n_seeds = SFG3["n_seeds"] if n_seeds is None else int(n_seeds)
    errs: dict[str, list[tuple[float, float]]] = {
        "ols": [], "atm10": [], "wls_spread": [], "known_df_wls": [], "known_df_equal": []}
    F = DF = math.nan
    for s in range(n_seeds):
        d = sfg3_quotes(SFG3["seed0"] + s, slope=slope)
        F, DF = d["F"], d["DF"]
        w = 1.0 / (d["spread_C"] ** 2 + d["spread_P"] ** 2)
        fits = {"ols": parity_ols(d["K"], d["C"], d["P"]),
                "atm10": parity_atm_window(d["K"], d["C"], d["P"], F, SFG3["atm_window"]),
                "wls_spread": parity_wls(d["K"], d["C"], d["P"], w)}
        for name, f in fits.items():
            errs[name].append((f["F"] - F, f["DF"] - DF))
        errs["known_df_wls"].append((parity_known_df(d["K"], d["C"], d["P"], DF, w) - F, 0.0))
        errs["known_df_equal"].append((parity_known_df(d["K"], d["C"], d["P"], DF) - F, 0.0))
    out: dict[str, Any] = {"F_true": F, "DF_true": DF, "n_seeds": n_seeds}
    for name, v in errs.items():
        a = np.asarray(v)
        out[f"rmse_F_{name}"] = float(math.sqrt(np.mean(a[:, 0] ** 2)))
        out[f"bias_F_{name}"] = float(np.mean(a[:, 0]))
        if not name.startswith("known_df"):
            out[f"rmse_DF_{name}"] = float(math.sqrt(np.mean(a[:, 1] ** 2)))
    out["ratio_wls_ols"] = out["rmse_F_wls_spread"] / out["rmse_F_ols"]
    return out


# --------------------------------------------------------------------------------------------- #
# 5. raw SVI, Durrleman g, densities (SF-G5)
# --------------------------------------------------------------------------------------------- #
#: Gatheral-Jacquier (2014) raw SVI example (parameters quoted from memory; the test is
#: self-validating), tau = 1
SVI_GJ = _ro({"a": -0.0410, "b": 0.1331, "rho": 0.3060, "m": 0.3586, "sigma": 0.4153, "tau": 1.0})
SFG5 = _ro({"k_lo": -1.5, "k_hi": 1.5, "n_grid": 30001, "k_density": 0.8793, "h_rel": 1e-4,
            "chain_k_lo": -1.0, "chain_k_hi": 2.0, "chain_n": 81, "chain_kind": "cubic",
            "findings_inside": (0.55, 1.35), "one_finding_inside": (0.7, 1.2)})
CHECK_POINTS = 401
G_TOL = 1e-8          # SF8 (b): Durrleman finding where g < -G_TOL
PRICE_TOL = 1e-8      # SF8 (c): price-convexity finding where c'' < -PRICE_TOL / F


def svi_raw(k, a=None, b=None, rho=None, m=None, sigma=None):
    """Raw SVI total variance and its analytic first and second k-derivatives (defaults SVI_GJ)."""
    p = dict(SVI_GJ)
    a = p["a"] if a is None else a
    b = p["b"] if b is None else b
    rho = p["rho"] if rho is None else rho
    m = p["m"] if m is None else m
    sigma = p["sigma"] if sigma is None else sigma
    x = np.asarray(k, float) - m
    R = np.sqrt(x * x + sigma * sigma)
    return a + b * (rho * x + R), b * (rho + x / R), b * sigma * sigma / R**3


def durrleman_g(k, w, w1, w2):
    """g = (1 - k w'/(2w))^2 - (w'^2/4)(1/w + 1/4) + w''/2; NaN where w <= 0 (or NaN)."""
    k, w, w1, w2 = np.broadcast_arrays(*(np.asarray(x, float) for x in (k, w, w1, w2)))
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (1.0 - k * w1 / (2.0 * w)) ** 2 - 0.25 * w1 * w1 * (1.0 / w + 0.25) + 0.5 * w2
    return np.where(w > 0.0, g, np.nan)


def durrleman_density_k(k, w, w1, w2):
    """Density of ln K (per unit k): g / sqrt(2 pi w) exp(-d_-^2/2), d_- = -k/sqrt(w) - sqrt(w)/2."""
    k, w = np.asarray(k, float), np.asarray(w, float)
    g = durrleman_g(k, w, w1, w2)
    with np.errstate(invalid="ignore", divide="ignore"):
        dm = -k / np.sqrt(w) - 0.5 * np.sqrt(w)
        return g / np.sqrt(2.0 * math.pi * w) * np.exp(-0.5 * dm * dm)


def durrleman_density_K(k, w, w1, w2, F=1.0):
    """Density in K (per unit strike), K = F e^k: the log-moneyness density divided by K."""
    k = np.asarray(k, float)
    return durrleman_density_k(k, w, w1, w2) / (F * np.exp(k))


def _svi_g(k):
    return durrleman_g(k, *svi_raw(k))


def svi_g_min() -> dict[str, float]:
    """Minimum of g on the SF-G5 grid (linspace(-1.5, 1.5, 30001)) and the bounded-Brent refinement."""
    k = np.linspace(SFG5["k_lo"], SFG5["k_hi"], SFG5["n_grid"])
    g = _svi_g(k)
    i = int(np.argmin(g))
    res = optimize.minimize_scalar(lambda x: float(_svi_g(x)), bounds=(k[i - 1], k[i + 1]),
                                   method="bounded", options={"xatol": 1e-12})
    return {"g_min_grid": float(g[i]), "k_min_grid": float(k[i]), "g_min": float(res.fun),
            "k_min": float(res.x)}


def svi_negative_interval() -> dict[str, float]:
    """The interval where g < 0: grid ends (step 1e-4) and brentq roots of g."""
    k = np.linspace(SFG5["k_lo"], SFG5["k_hi"], SFG5["n_grid"])
    g = _svi_g(k)
    neg = np.flatnonzero(g < 0.0)
    lo, hi = int(neg[0]), int(neg[-1])
    f = lambda x: float(_svi_g(x))  # noqa: E731
    return {"k_lo_grid": float(k[lo]), "k_hi_grid": float(k[hi]),
            "k_lo": optimize.brentq(f, k[lo - 1], k[lo], xtol=1e-14, rtol=1e-15),
            "k_hi": optimize.brentq(f, k[hi], k[hi + 1], xtol=1e-14, rtol=1e-15),
            "n_negative_grid": int(neg.size), "contiguous": bool(neg.size == hi - lo + 1)}


def svi_fd_density(k: float, h_rel: float | None = None) -> float:
    """Undiscounted Black call second difference d^2c/dK^2 at K = e^k (F = 1, tau 1) with
    h = h_rel K and the SVI vol at K +- h (the SF-G5 cross-check of the K-space density)."""
    h_rel = SFG5["h_rel"] if h_rel is None else h_rel
    K0 = math.exp(k)
    h = h_rel * K0
    K = np.array([K0 - h, K0, K0 + h])
    w = svi_raw(np.log(K))[0]
    c = black76(1.0, K, SVI_GJ["tau"], np.sqrt(w / SVI_GJ["tau"]), 1.0, True)
    return float((c[2] - 2.0 * c[1] + c[0]) / (h * h))


def second_difference(x, y):
    """Non-uniform three-point second difference at the interior points x[1:-1]."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    xm, x0, xp = x[:-2], x[1:-1], x[2:]
    return 2.0 * (y[2:] * (x0 - xm) - y[1:-1] * (xp - xm) + y[:-2] * (xp - x0)) / (
        (xp - xm) * (xp - x0) * (x0 - xm))


# --------------------------------------------------------------------------------------------- #
# 6. interpolants of w(k) and the SF8 dense checks
# --------------------------------------------------------------------------------------------- #
INTERPOLANTS = ("pchip", "cubic", "linear")


def check_grid(k_nodes, n_check: int = CHECK_POINTS):
    """SF8 check grid: n_check points uniform in k over [k_1, k_n] (no extrapolation)."""
    k_nodes = np.asarray(k_nodes, float)
    return np.linspace(k_nodes[0], k_nodes[-1], n_check)


def w_interpolant(k_nodes, w_nodes, kind: str) -> Callable[..., np.ndarray]:
    """f(x, nu=0) for "pchip" (PchipInterpolator), "cubic" (natural CubicSpline) or "linear"
    (right-segment slope at a node, the last segment's at the right end; second derivative 0)."""
    k_nodes, w_nodes = np.asarray(k_nodes, float), np.asarray(w_nodes, float)
    if kind == "pchip":
        p = PchipInterpolator(k_nodes, w_nodes)
        return lambda x, nu=0: p(np.asarray(x, float), nu)
    if kind == "cubic":
        c = CubicSpline(k_nodes, w_nodes, bc_type="natural")
        return lambda x, nu=0: c(np.asarray(x, float), nu)
    if kind == "linear":
        slopes = np.diff(w_nodes) / np.diff(k_nodes)

        def lin(x, nu=0):
            x = np.asarray(x, float)
            if nu == 0:
                return np.interp(x, k_nodes, w_nodes)
            j = np.clip(np.searchsorted(k_nodes, x, side="right") - 1, 0, slopes.size - 1)
            return slopes[j] if nu == 1 else np.zeros_like(x)
        return lin
    raise ValueError(f"unknown interpolant {kind!r}")


def durrleman_scan(k_nodes, w_nodes, kind: str, *, n_check: int = CHECK_POINTS,
                   tol: float = G_TOL) -> dict[str, Any]:
    """SF8 (b) on the check grid: g of the interpolant; the k where g < -tol."""
    f = w_interpolant(k_nodes, w_nodes, kind)
    k = check_grid(k_nodes, n_check)
    g = durrleman_g(k, f(k), f(k, 1), f(k, 2))
    return {"k": k, "g": g, "flagged_k": k[g < -tol], "min_g": float(np.nanmin(g))}


def price_convexity_scan(k_nodes, w_nodes, kind: str, *, tau: float, F: float,
                         n_check: int = CHECK_POINTS, tol: float = PRICE_TOL) -> dict[str, Any]:
    """SF8 (c): undiscounted Black call at sigma(K) = sqrt(w(k)/tau) on the check grid; the
    interior k where the non-uniform second difference in K is < -tol / F."""
    f = w_interpolant(k_nodes, w_nodes, kind)
    k = check_grid(k_nodes, n_check)
    K = F * np.exp(k)
    c = black76(F, K, tau, np.sqrt(f(k) / tau), 1.0, True)
    d2 = second_difference(K, c)
    return {"k": k[1:-1], "d2": d2, "flagged_k": k[1:-1][d2 < -tol / F], "min_d2": float(d2.min())}


def svi_chain_study() -> dict[str, Any]:
    """SF-G5 surface level: 81 SVI nodes over k in [-1, 2] (F = 1, tau 1), natural cubic, the
    Durrleman scan on the 401-point check grid."""
    kn = np.linspace(SFG5["chain_k_lo"], SFG5["chain_k_hi"], SFG5["chain_n"])
    wn = svi_raw(kn)[0]
    s = durrleman_scan(kn, wn, SFG5["chain_kind"])
    fk = s["flagged_k"]
    lo, hi = SFG5["one_finding_inside"]
    return {"n_flagged": int(fk.size), "flagged_min_k": float(fk.min()),
            "flagged_max_k": float(fk.max()), "min_g": s["min_g"],
            "n_flagged_inside_core": int(np.sum((fk >= lo) & (fk <= hi)))}


# --------------------------------------------------------------------------------------------- #
# 7. Heston (Lewis, vectorized composite Gauss-Legendre), SF-G6, SF-G8
# --------------------------------------------------------------------------------------------- #
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def heston_cf(u, T, kappa, theta, xi, rho, v0):
    """E[exp(i u x)], x = ln(S_T/F) under Q (Albrecher "little trap" form; complex u allowed)."""
    u = np.asarray(u, complex)
    beta = kappa - rho * xi * 1j * u
    d = np.sqrt(beta * beta + xi * xi * (u * u + 1j * u))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    D = (beta - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e)
    C = kappa * theta / (xi * xi) * ((beta - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    return np.exp(C + D * v0)


def _gl_nodes(T, theta, v0, npanel=40):
    umax = max(200.0, 60.0 / math.sqrt(max(v0, theta) * T))
    edges = np.concatenate([[0.0], np.geomspace(1e-3, umax, npanel)])
    a, b = edges[:-1], edges[1:]
    u = (0.5 * (b - a))[:, None] * _GL_X[None, :] + (0.5 * (a + b))[:, None]
    w = (0.5 * (b - a))[:, None] * _GL_W[None, :]
    return u.ravel(), w.ravel()


def heston_call_gl(S, K, T, r, q, kappa, theta, xi, rho, v0, *, chunk: int = 512):
    """Heston call(s) by the Lewis u - i/2 integral on composite GL panels; vectorized over K."""
    K = np.atleast_1d(np.asarray(K, float))
    DF = math.exp(-r * T)
    F = S * math.exp((r - q) * T)
    u, w = _gl_nodes(T, theta, v0)
    phi = heston_cf(u - 0.5j, T, kappa, theta, xi, rho, v0)
    weight = w / (u * u + 0.25)
    wr, wi = phi.real * weight, phi.imag * weight      # Re(e^{iuk} phi) = cos(uk) Re phi - sin(uk) Im phi
    out = np.empty(K.size)
    for i in range(0, K.size, chunk):
        arg = np.outer(np.log(F / K[i:i + chunk]), u)
        integ = np.cos(arg) @ wr - np.sin(arg) @ wi
        out[i:i + chunk] = DF * (F - np.sqrt(F * K[i:i + chunk]) / math.pi * integ)
    return out


def heston_put_gl(S, K, T, r, q, kappa, theta, xi, rho, v0):
    """Heston put(s) by parity from ``heston_call_gl``: P = C - DF (F - K)."""
    K = np.atleast_1d(np.asarray(K, float))
    c = heston_call_gl(S, K, T, r, q, kappa, theta, xi, rho, v0)
    return c - math.exp(-r * T) * (S * math.exp((r - q) * T) - K)


SFG6 = _ro({"kappa": 1.5, "theta": 0.04, "xi": 0.8, "rho": -0.7, "v0": 0.03, "S": 100.0,
            "r": 0.03, "q": 0.01, "T": 0.25, "k_lo": -0.35, "k_hi": 0.25, "n_nodes": 9,
            "n_true": 4001, "n_check": CHECK_POINTS})


def _heston6():
    return {k: SFG6[k] for k in ("kappa", "theta", "xi", "rho", "v0")}


def sfg6_study() -> dict[str, Any]:
    """SF-G6 (DO-20): 9 Heston nodes (calls, bisection IV), three interpolants of w(k); max IV error
    vs the true smile on a 4001-point grid; minimum undiscounted-call second difference on that grid
    (documentation) and on the 401-point check grid (the SF8 (c) view), the flagged k there, and the
    Durrleman minimum on the check grid."""
    S, r, q, T = SFG6["S"], SFG6["r"], SFG6["q"], SFG6["T"]
    p = _heston6()
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    kn = np.linspace(SFG6["k_lo"], SFG6["k_hi"], SFG6["n_nodes"])
    Kn = F * np.exp(kn)
    wn = iv_bisect(heston_call_gl(S, Kn, T, r, q, **p), F, Kn, T, DF, True) ** 2 * T
    kf = np.linspace(kn[0], kn[-1], SFG6["n_true"])
    Kf = F * np.exp(kf)
    true_iv = iv_bisect(heston_call_gl(S, Kf, T, r, q, **p), F, Kf, T, DF, True)
    out: dict[str, Any] = {"F": F, "DF": DF, "node_w": tuple(float(x) for x in wn)}
    for kind in INTERPOLANTS:
        f = w_interpolant(kn, wn, kind)
        iv = np.sqrt(f(kf) / T)
        c = black76(F, Kf, T, iv, 1.0, True)
        chk = price_convexity_scan(kn, wn, kind, tau=T, F=F, n_check=SFG6["n_check"])
        dur = durrleman_scan(kn, wn, kind, n_check=SFG6["n_check"])
        out[kind] = {
            "max_iv_err_vol_pts": 100.0 * float(np.max(np.abs(iv - true_iv))),
            "min_d2_true_grid": float(second_difference(Kf, c).min()),
            "min_d2_check_grid": chk["min_d2"],
            "flagged_k_check_grid": tuple(float(x) for x in chk["flagged_k"]),
            "min_g_check_grid": dur["min_g"],
        }
    return out


SFG8 = _ro({"kappa": 2.0, "theta": 0.01, "v0": 0.01, "xi": 0.4, "rho": 0.0, "T": 0.5, "S": 100.0,
            "r": 0.0, "q": 0.0, "k": (0.05, 0.1, 0.2)})


def sfg8_study() -> dict[str, Any]:
    """SF-G8 (HP-03, HP-25): rho = 0 smile symmetry in k = ln(K/F). Calls at K = F e^{+-k} (r = q
    = 0, so F = S, DF = 1), bisection IVs, and the OTM-leg IVs (put at -k) for comparison."""
    S, r, q, T = SFG8["S"], SFG8["r"], SFG8["q"], SFG8["T"]
    p = {k: SFG8[k] for k in ("kappa", "theta", "xi", "rho", "v0")}
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    k = np.asarray(SFG8["k"], float)
    Kp, Km = F * np.exp(k), F * np.exp(-k)
    ivp = iv_bisect(heston_call_gl(S, Kp, T, r, q, **p), F, Kp, T, DF, True)
    ivm = iv_bisect(heston_call_gl(S, Km, T, r, q, **p), F, Km, T, DF, True)
    ivm_put = iv_bisect(heston_put_gl(S, Km, T, r, q, **p), F, Km, T, DF, False)
    return {"iv_plus": tuple(float(x) for x in ivp), "iv_minus": tuple(float(x) for x in ivm),
            "iv_minus_put": tuple(float(x) for x in ivm_put),
            "max_asymmetry": float(np.max(np.abs(ivp - ivm)))}


# --------------------------------------------------------------------------------------------- #
# 8. time interpolation, calendar, Lee, smile dynamics, OTM prices
# --------------------------------------------------------------------------------------------- #
SFG4 = _ro({"sigma1": 0.25, "tau1": 0.25, "sigma2": 0.20, "tau2": 1.0, "tau": 0.5})
SFG7 = _ro({"sigma_short": 0.30, "tau_short": 0.25, "sigma_long": 0.14, "tau_long": 1.0,
            "calendar_tol": 1e-10})


def total_variance_time(w1, t1, w2, t2, t):
    """SF7: w(t) = w1 + (w2 - w1)(t - t1)/(t2 - t1) at fixed k."""
    return w1 + (w2 - w1) * (t - t1) / (t2 - t1)


def loglinear_time(x1, t1, x2, t2, t):
    """SF7: F(t), DF(t) log-linear in t between slice values (constant carry / rate)."""
    return x1 * (x2 / x1) ** ((t - t1) / (t2 - t1))


def flat_time_extrapolation(w_edge, t_edge, t):
    """SF7 flat rule: constant IV of the edge slice, w = w_edge t / t_edge."""
    return w_edge * t / t_edge


def calendar_gap(w_short, w_long):
    """w_long - w_short at the same k (negative: calendar arbitrage, SF8 d)."""
    return np.asarray(w_long, float) - np.asarray(w_short, float)


def lee_slope_ok(slope):
    """Lee (2004) moment bound: the asymptotic wing slope of w in k must be <= 2."""
    return np.asarray(slope, float) <= 2.0


def svi_wing_slopes(b=None, rho=None) -> tuple[float, float]:
    """Raw SVI right / left wing slopes b (1 + rho), b (1 - rho)."""
    b = SVI_GJ["b"] if b is None else b
    rho = SVI_GJ["rho"] if rho is None else rho
    return b * (1.0 + rho), b * (1.0 - rho)


SMILE_RULES = ("sticky_strike", "sticky_moneyness", "sticky_local_vol")
SFG9 = _ro({"atm": 0.16, "slope": 0.55, "tau": 0.5, "n_strikes": 41, "half_width": 0.2,
            "skew_input": -0.088})


def smile_dynamics_beta(skew, rule: str):
    """GV-30 / SF10: d sigma_K / d ln S under the named rule."""
    s = np.asarray(skew, float)
    if rule == "sticky_strike":
        return np.zeros_like(s)
    if rule == "sticky_moneyness":
        return -s
    if rule == "sticky_local_vol":
        return s.copy()
    raise ValueError(f"unknown rule {rule!r}")


def log_moneyness_skew_sigma(K, F, atm=None, slope=None):
    """sigma(K) = atm - slope atm ln(K/F) (the LogMoneynessSkew form without its floor)."""
    atm = SFG9["atm"] if atm is None else atm
    slope = SFG9["slope"] if slope is None else slope
    return atm - slope * atm * np.log(np.asarray(K, float) / F)


def skew_from_w(w1, sigma, tau):
    """d sigma / d ln K = w'(k) / (2 sigma tau) (SF10)."""
    return np.asarray(w1, float) / (2.0 * np.asarray(sigma, float) * tau)


def sfg9_skew() -> dict[str, Any]:
    """SF-G9: exact skew -slope atm and the PCHIP / natural-cubic skew at k = 0 from 41 nodes
    K = F (1 + x), x = linspace(-0.2, 0.2, 41) (F = 1 without loss of generality: the smile and the
    skew depend on K/F only), with the betas of each rule."""
    tau = SFG9["tau"]
    exact = -SFG9["slope"] * SFG9["atm"]
    x = np.linspace(-SFG9["half_width"], SFG9["half_width"], SFG9["n_strikes"])
    kn = np.log1p(x)
    wn = log_moneyness_skew_sigma(np.exp(kn), 1.0) ** 2 * tau
    out: dict[str, Any] = {"skew_exact": exact,
                           "beta_exact": {r: float(smile_dynamics_beta(exact, r)) for r in SMILE_RULES},
                           "beta_input": {r: float(smile_dynamics_beta(SFG9["skew_input"], r))
                                          for r in SMILE_RULES}}
    for kind in ("pchip", "cubic"):
        f = w_interpolant(kn, wn, kind)
        sk = float(skew_from_w(f(0.0, 1), math.sqrt(float(f(0.0)) / tau), tau))
        out[f"skew_{kind}"] = sk
        out[f"skew_{kind}_rel_err"] = abs(sk / exact - 1.0)
    return out


def otm_black76(K, F, tau, DF, sigma_fn: Callable[[np.ndarray], np.ndarray]):
    """PV Black-76 OTM price at sigma_fn(K): put for K < F, call for K >= F (SF11)."""
    K = np.asarray(K, float)
    return black76(F, K, tau, sigma_fn(K), DF, otm_is_call(K, F))


def log_contract_variance_quad(otm: Callable[[float], float], F: float, T: float, DF: float) -> float:
    """(2/(T DF)) Int_0^inf OTM(K)/K^2 dK by adaptive quad split at F (flat smile -> sigma^2)."""
    f = lambda K: float(otm(K)) / (K * K)  # noqa: E731
    a = integrate.quad(f, 1e-12 * F, F, limit=500, epsabs=1e-15, epsrel=1e-12)[0]
    b = integrate.quad(f, F, math.inf, limit=500, epsabs=1e-15, epsrel=1e-12)[0]
    return 2.0 / (T * DF) * (a + b)


# --------------------------------------------------------------------------------------------- #
# 9. golden index (Appendix A rows SF-G1 ... SF-G9)
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One Appendix A golden: inputs (``setup``), stored values (recomputed by the self-test), the
    Appendix A provenance ``label``, ``errata`` ids, the contract section ``where`` and a ``note``."""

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


def _sfg4() -> dict[str, Any]:
    s = SFG4
    w1, w2 = s["sigma1"] ** 2 * s["tau1"], s["sigma2"] ** 2 * s["tau2"]
    w = total_variance_time(w1, s["tau1"], w2, s["tau2"], s["tau"])
    return {"w1": w1, "w2": w2, "w": w, "sigma": math.sqrt(w / s["tau"]),
            "flat_below_w_at_0.125": flat_time_extrapolation(w1, s["tau1"], 0.125)}


def _sfg5() -> dict[str, Any]:
    gm = svi_g_min()
    iv = svi_negative_interval()
    kd = SFG5["k_density"]
    w, w1, w2 = svi_raw(kd)
    return {**gm, **iv,
            "density_K_at_k": float(durrleman_density_K(kd, w, w1, w2)),
            "density_k_at_k": float(durrleman_density_k(kd, w, w1, w2)),
            "fd_density_K_at_k": svi_fd_density(kd),
            "w_min": float(svi_raw(np.linspace(SFG5["k_lo"], SFG5["k_hi"], SFG5["n_grid"]))[0].min()),
            "wing_slopes": svi_wing_slopes(),
            "chain": svi_chain_study()}


def _sfg7() -> dict[str, Any]:
    s = SFG7
    ws, wl = s["sigma_short"] ** 2 * s["tau_short"], s["sigma_long"] ** 2 * s["tau_long"]
    return {"w_short": ws, "w_long": wl, "gap": float(calendar_gap(ws, wl)),
            "violation": bool(float(calendar_gap(ws, wl)) < -s["calendar_tol"])}


_COMPUTE: Mapping[str, Callable[[], dict[str, Any]]] = MappingProxyType({
    "SF-G1": sfg1_study, "SF-G2": sfg2_study, "SF-G3": sfg3_study, "SF-G4": _sfg4,
    "SF-G5": _sfg5, "SF-G6": sfg6_study, "SF-G7": _sfg7, "SF-G8": sfg8_study, "SF-G9": sfg9_skew,
})


def compute_golden(gid: str) -> dict[str, Any]:
    """Recompute the values of golden ``gid`` from the functions of this module."""
    return _COMPUTE[gid]()


#: values that are roundoff-level errors: asserted as fresh <= bound (never as equalities)
ROUNDOFF_BOUNDS: Mapping[tuple[str, str], float] = MappingProxyType({
    ("SF-G1", "max_abs_err"): 1e-13,
    ("SF-G2", "max_rel_F"): 1e-14,
    ("SF-G2", "max_rel_DF"): 1e-13,
    ("SF-G2", "max_iv_err_curve_df"): 1e-13,
    ("SF-G2", "max_iv_err_parity_df"): 1e-12,
    ("SF-G8", "max_asymmetry"): 1e-12,
    ("SF-G9", "skew_cubic_rel_err"): 1e-10,
})

#: (rtol, atol) for values whose last digits carry second-difference or optimizer roundoff
GOLDEN_TOLERANCES: Mapping[tuple[str, str], tuple[float, float]] = MappingProxyType({
    ("SF-G5", "k_min"): (0.0, 1e-8),                 # bounded Brent on a flat minimum
    # SF-G3 biases are 400-seed means of fit errors (~1e-4, so cancellation): summation order differs across
    # BLAS builds, Linux CI up to 1.1e-10 relative
    ("SF-G3", "bias_F_ols"): (1e-9, 1e-15),
    ("SF-G3", "bias_F_atm10"): (1e-9, 1e-15),
    ("SF-G3", "bias_F_wls_spread"): (1e-9, 1e-15),
    ("SF-G3", "bias_F_known_df_wls"): (1e-9, 1e-15),
    ("SF-G3", "bias_F_known_df_equal"): (1e-9, 1e-15),
    ("SF-G5", "g_min"): (1e-11, 0.0),
    # second difference at h = 2.4e-4: eps d1^2 F N(d1) / h^2 ~ 2.5e-11 (d1 -3.2, F N(d1) 6.4e-4 amplifies by d1^2);
    # measured 6.0e-11 under 1-ulp noise
    ("SF-G5", "fd_density_K_at_k"): (0.0, 2e-10),
    # SF-G6 / SF-G8 rest on the fixed-node GL Lewis pricer: its prices carry ~1e-13 absolute
    # summation roundoff (cos / sin rounding differs across numpy builds), i.e. ~1e-11 relative in
    # the low-vega node IVs
    ("SF-G6", "node_w"): (1e-10, 0.0),
    ("SF-G6", "max_iv_err_vol_pts"): (1e-9, 0.0),
    ("SF-G6", "min_d2_true_grid"): (1e-6, 1e-10),
    ("SF-G6", "min_d2_check_grid"): (1e-8, 1e-12),
    ("SF-G6", "flagged_k_check_grid"): (0.0, 1e-12),
    ("SF-G6", "min_g_check_grid"): (1e-9, 0.0),
    ("SF-G8", "iv_plus"): (1e-10, 0.0),
    ("SF-G8", "iv_minus"): (1e-10, 0.0),
    ("SF-G8", "iv_minus_put"): (1e-10, 0.0),
    # |skew/exact - 1| = 1.6e-6 is absolute: slopes over dk = 0.01 magnify eps ~100x (measured 1.9e-14, 1-ulp noise)
    ("SF-G9", "skew_pchip_rel_err"): (0.0, 1e-13),
})

#: contract Appendix A rows of this domain -> the GOLDENS ids that carry them
APPENDIX_A_ROWS = _ro({f"SF-G{i}": (f"SF-G{i}",) for i in range(1, 10)})

# Values below were computed with the functions above (numpy 2.5.5 / scipy 1.18.1) and are
# recomputed on both venvs by tests/infra/test_p7_oracle_surface.py.
_G: list[Golden] = [
    Golden('SF-G1', dict(SFG1),
           {'n_cells': 4000, 'n_finite': 4000, 'max_abs_err': 1.8693380177126073e-14},
           'Derived',
           (), '§2.2 SF-G1',
           'OTM leg, forward-space Black-76; the oracle bisection error is a roundoff bound (contract '
           'prints 1.87e-14; the library through the SF4 mapping measured 1.45e-14, the ITM leg only '
           '6.7e-13: Measured, dlab, documentation)'),
    Golden('SF-G2', dict(SFG2),
           {'max_rel_F': 2.220446049250313e-16,
            'max_rel_DF': 4.440892098500626e-16,
            'max_iv_err_curve_df': 5.9119376061289586e-15,
            'max_iv_err_parity_df': 4.884981308350689e-15,
            'n_nodes': 205},
           'Derived (HP.C06 has no number)',
           ('HP-09',), '§2.2 SF-G2',
           'noise-free chain, OLS parity F; the OTM bisection IV at (F_par, DF_true) and (F_par, '
           'DF_par); every value is a roundoff bound (the contract prints the library measurements '
           '3.9e-15 / 3.7e-15 and 2.2e-16)'),
    Golden('SF-G3', {**dict(SFG3), 'smile_slope': 0.25},
           {'F_true': 101.25784515406345,
            'DF_true': 0.9801986733067553,
            'n_seeds': 400,
            'rmse_F_ols': 0.052515154540264855,
            'bias_F_ols': -0.0004263975596863645,
            'rmse_DF_ols': 0.0026814024195421678,
            'rmse_F_atm10': 0.041447470972666406,
            'bias_F_atm10': -0.0010596574417735738,
            'rmse_DF_atm10': 0.007423873552278291,
            'rmse_F_wls_spread': 0.03311276806733756,
            'bias_F_wls_spread': -0.00014154147512865478,
            'rmse_DF_wls_spread': 0.002201445445821366,
            'rmse_F_known_df_wls': 0.03314383610573588,
            'bias_F_known_df_wls': -0.0001525671482387736,
            'rmse_F_known_df_equal': 0.05270884134511683,
            'bias_F_known_df_equal': -0.00045689621832838866,
            'ratio_wls_ols': 0.6305373821560225},
           'MC (HP-31)',
           ('HP-31',), '§0.4, §2.2 SF-G3',
           'with the stated smile 0.2 - 0.25 ln(K/F) + 0.4 ln^2(K/F) the rmse are OLS 0.0525, ATM '
           'window 0.0414, WLS 0.0331, known-DF WLS 0.0331 (DF 2.68e-3 / 7.42e-3 / 2.20e-3). The '
           'contract / HP-31 digits 0.0524 / 0.0416 / 0.0330 come from reader probe1 (c), whose smile '
           'line evaluates to 0.2 - 0.05 ln(K/F) + 0.4 ln^2 (re-run here: 0.0524 / 0.0416 / 0.0330); '
           'the WLS < 0.8 OLS conclusion is unchanged (ratio 0.631)'),
    Golden('SF-G4', dict(SFG4),
           {'w1': 0.015625,
            'w2': 0.04000000000000001,
            'w': 0.02375,
            'sigma': 0.21794494717703367,
            'flat_below_w_at_0.125': 0.0078125},
           'R-exact (arch-checked)',
           (), '§2.2 SF-G4',
           'w linear in tau at fixed k; flat extrapolation keeps the IV (w = w_1 tau / tau_1)'),
    Golden('SF-G5', {**dict(SVI_GJ), **dict(SFG5), 'check_points': CHECK_POINTS, 'g_tol': G_TOL},
           {'g_min_grid': -0.032863572851580355,
            'k_min_grid': 0.8793000000000002,
            'g_min': -0.03286357345362298,
            'k_min': 0.8792625418664268,
            'k_lo_grid': 0.6425000000000001,
            'k_hi_grid': 1.2569000000000004,
            'k_lo': 0.6424078778693805,
            'k_hi': 1.2569129919321271,
            'n_negative_grid': 6145,
            'contiguous': True,
            'density_K_at_k': -4.828657289339567e-05,
            'density_k_at_k': -0.00011633262306828885,
            'fd_density_K_at_k': -4.828653274855189e-05,
            'w_min': 0.011624903267142307,
            'wing_slopes': (0.1738286, 0.09237139999999999),
            'chain': {'n_flagged': 82,
                      'flagged_min_k': 0.6424999999999998,
                      'flagged_max_k': 1.25,
                      'min_g': -0.03292009789121421,
                      'n_flagged_inside_core': 67}},
           'Derived (arch-checked g, interval, densities)',
           (), '§2.2 SF-G5; Appendix C F5',
           'density_K = g/(K sqrt(2 pi w)) e^{-d_-^2/2} at k 0.8793 (F = 1) vs the undiscounted Black '
           'second difference at h = 1e-4 K; density_k is the log-moneyness form (no 1/K). chain: 81 '
           'nodes on [-1, 2], natural cubic, 401-point check grid, g < -1e-8'),
    Golden('SF-G6', dict(SFG6),
           {'F': 100.5012520859401,
            'DF': 0.9925280548191384,
            'node_w': (0.02514118396427786, 0.021166118909162597, 0.017089282213473667,
                       0.0128727112746625, 0.008497401075254448, 0.0044948157658617205,
                       0.003784603949591469, 0.004690165380047103, 0.005763577184354417),
            'pchip': {'max_iv_err_vol_pts': 0.5216301649573568,
                      'min_d2_true_grid': 7.113281540893962e-05,
                      'min_d2_check_grid': 7.458361895162742e-05,
                      'flagged_k_check_grid': (),
                      'min_g_check_grid': 0.17349935666632432},
            'cubic': {'max_iv_err_vol_pts': 0.14602451378137732,
                      'min_d2_true_grid': 7.506941251988812e-05,
                      'min_d2_check_grid': 7.860448320236355e-05,
                      'flagged_k_check_grid': (),
                      'min_g_check_grid': 0.3725475369279298},
            'linear': {'max_iv_err_vol_pts': 0.7451136592532076,
                       'min_d2_true_grid': -0.15151778510566968,
                       'min_d2_check_grid': -0.005703106525472759,
                       'flagged_k_check_grid': (-0.27499999999999997, -0.19999999999999998,
                                                -0.12499999999999997),
                       'min_g_check_grid': 0.3701499035479518}},
           'Derived (DO-20)',
           ('DO-20',), '§2.2 SF-G6; Appendix C F9',
           'second differences of the UNDISCOUNTED call (SF8 c); the contract prints the reader\'s '
           'discounted 4001-point values (x DF 0.99253: -0.150 / +7.06e-5 / +7.45e-5); signs and the '
           'three flagged linear nodes are the asserted facts, magnitudes are grid-dependent'),
    Golden('SF-G7', dict(SFG7),
           {'w_short': 0.0225,
            'w_long': 0.019600000000000003,
            'gap': -0.0028999999999999963,
            'violation': True},
           'R-exact',
           (), '§2.2 SF-G7',
           'w .0225 at tau .25 > w .0196 at tau 1: a calendar violation at the same k'),
    Golden('SF-G8', dict(SFG8),
           {'iv_plus': (0.09496766522077404, 0.10815022248242087, 0.13336883230211607),
            'iv_minus': (0.09496766522077363, 0.10815022248242204, 0.13336883230211857),
            'iv_minus_put': (0.09496766522077413, 0.10815022248242176, 0.13336883230211802),
            'max_asymmetry': 2.4980018054066022e-15},
           'R-exact (HP-03)',
           ('HP-03', 'HP-25'), '§2.2 SF-G8, §4.2 HE-G8',
           'rho = 0: iv(k) = iv(-k) exactly in k = ln(K/F) (Renault-Touzi); the asymmetry is a roundoff '
           'bound; the GL Lewis pricer agrees with oracles.heston_lewis (self-test)'),
    Golden('SF-G9', dict(SFG9),
           {'skew_exact': -0.08800000000000001,
            'beta_exact': {'sticky_strike': 0.0,
                           'sticky_moneyness': 0.08800000000000001,
                           'sticky_local_vol': -0.08800000000000001},
            'beta_input': {'sticky_strike': 0.0, 'sticky_moneyness': 0.088,
                           'sticky_local_vol': -0.088},
            'skew_pchip': -0.0880001411766831,
            'skew_pchip_rel_err': 1.604280489786447e-06,
            'skew_cubic': -0.08799999999999988,
            'skew_cubic_rel_err': 1.4432899320127035e-15},
           'R-exact (GV-30)',
           ('GV-30',), '§2.2 SF-G9; §0.3 SF10',
           'sigma = .16 - .088 ln(K/F): skew -0.088; beta 0 / +0.088 / -0.088 (sticky strike / '
           'moneyness / local vol); the interpolated skews are grid-dependent documentation'),
]

#: every golden of this domain, keyed by its contract row id
GOLDENS: Mapping[str, Golden] = MappingProxyType({g.id: g for g in _G})
del _G
