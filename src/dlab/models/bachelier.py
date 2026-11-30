"""Bachelier (normal-model) European pricer: undiscounted forward space and discounted spot space.

Purpose
    Closed-form European call / put prices and raw-calculus Greeks when the underlying (or its forward) follows
    a driftless arithmetic Brownian motion with normal volatility sigma_n (Bachelier 1900; the modern "normal
    model"). Two spaces (contract BA1, plan §7):

    * research API, **undiscounted forward space** (paper-faithful, no discounting, no spot):
      ``price_forward(F, K, T, sigma_n, right="call", greeks=False, *, higher_order=False)``;
      measure ``"Q-model:bachelier"``, model_id ``"bachelier:forward"``;
    * functional / api route, **discounted spot space** (the frozen functional order with ``sigma_n`` in the
      sigma slot): ``price(S, K, T, r, sigma_n, q=0.0, right="call", greeks=False, *, higher_order=False,
      allow_nonpositive_strike=False)``; F = S e^{(r - q)T}, DF = e^{-rT}, V = DF c(F); measure
      ``"Q-model:bachelier"``, model_id ``"bachelier"``.

    The spec §5 signature ``price(option, mkt, *, discounted)`` is superseded by these two functions (contract
    deviation (1)). [R-exact]

Equations (w = +1 call, -1 put; sigma_T = sigma_n sqrt(T); d = (F - K)/sigma_T; phi, Phi standard normal pdf,
cdf; x = w (F - K); a = |x| / sigma_T)
    c = w (F - K) Phi(w d) + sigma_T phi(d)                                    (spec §3.0 / §3.1, BA.C01)
      = max(x, 0) + sigma_T phi(a) h(a),   h(a) = 1 - a R(a),   R(a) = (1 - Phi(a))/phi(a) (Mills ratio)
    The out-of-the-money (OTM) time value sigma_T phi(a) h(a) is evaluated directly and the in-the-money (ITM)
    side by parity (contract BA4, ERRATA BA-12): no cancellation between (F - K) Phi(d) and sigma_T phi(d).
    h(a) = 1 - a sqrt(pi/2) erfcx(a/sqrt 2) for a < 3 (relative error <= 2e-15 there) and, for a >= 3, the
    cancellation-free form h = c1/(a + c1), c1 = 1/(a + 2/(a + 3/(a + ...))) of Laplace's continued fraction for
    the Mills ratio R = 1/(a + c1), 60 terms evaluated backwards (relative error ~1e-16 for a >= 3, measured
    against adaptive quadrature of h(a) = int_0^inf t e^{-a t - t^2/2} dt). The relative accuracy of the OTM
    price therefore stays at a few eps down to the underflow of phi(a) (the naive form loses ~eps d^2, BA-12).

    Forward-space Greeks (contract BA6; raw calculus, opt-in):
        delta = dc/dF = Phi(d) (put Phi(d) - 1)        gamma = d2c/dF2 = phi(d)/sigma_T
        vega  = dc/dsigma_n = sqrt(T) phi(d)           theta = dc/dt (F fixed) = -sigma_n phi(d)/(2 sqrt T)
        rho = 0.0, epsilon = 0.0 (no rate in forward space)
        extras["dual_delta"] = dc/dK = -Phi(d) (put 1 - Phi(d))
        higher_order: vanna = d2c/dF dsigma_n = -phi(d) d/sigma_n, volga = d2c/dsigma_n2 = sqrt(T) phi(d) d^2/sigma_n
    Spot-space Greeks (DF = e^{-rT}, F = S e^{(r - q)T}; Delta_F, theta_F the forward-space values above):
        delta = e^{-qT} Delta_F                        gamma = e^{(r - 2q)T} phi(d)/sigma_T
        vega  = DF sqrt(T) phi(d)                      theta = r V - DF (r - q) F Delta_F + DF theta_F
        rho   = dV/dr (q fixed) = -T V + DF T F Delta_F   epsilon = dV/dq = -DF T F Delta_F
        extras["dual_delta"] = dV/dK = DF dc/dK; extras["rho_b"] = -T V (b = r - q fixed; conventions §2)
        higher_order: vanna = e^{-qT} phi(d)(-d/sigma_n), volga = DF sqrt(T) phi(d) d^2/sigma_n
    (call theta = r C - DF (r - q) F Phi(d) - DF sigma_n phi(d)/(2 sqrt T); put theta = r P + DF (r - q) F Phi(-d)
    - DF sigma_n phi(d)/(2 sqrt T); call rho = -T C + DF T F Phi(d), put rho = -T P - DF T F Phi(-d).)
    BA-27: d2V/dK2 = DF phi(d)/sigma_T equals gamma only in forward space (spot space: gamma / e^{2(r - q)T}).

Degenerate branch sigma_T = 0 (sigma_n = 0 or T = 0; contract BA5, ERRATA BA-28; code ``"degenerate"``)
    price = intrinsic max(x, 0) (never 0/0); delta = w 1{x > 0}, +/-0.5 at F = K (Black-Scholes precedent);
    dual_delta, rho, epsilon, theta's carry terms use the same indicator; vega = sqrt(T) phi(d) (0 off the
    money, sqrt(T) phi(0) at F = K with T > 0); gamma = 0 and theta = 0 off the money; **at F = K gamma is NaN**
    (a Dirac mass, owner decision R2) and **at T = 0, F = K theta is NaN** as well, each with a
    ``diagnostics["warnings"]`` entry (only when ``greeks=True``); vanna = volga = 0. Gamma that overflows the
    double range at a tiny sigma_T (the 1/sigma_T growth at the money) is NaN with a warning as well.

Per-cell codes (``diagnostics["codes"]``, R1 like the price)
    ``"ok"``; ``"price_underflow"`` exactly where the cell is OTM (x < 0) and phi(d) < 1e-300 (|d| > ~37.14): the
    price there is the computed subnormal-or-zero time value, with absolute error < 1e-300 sigma_T, so never a
    plausible wrong number (contract BA4); ``"degenerate"`` (sigma_T = 0); ``"nan_input"`` (a NaN input: NaN out);
    ``"overflow"`` (finite inputs whose price, forward or discount factor is not representable in double
    precision, e.g. F - K beyond 1.8e308 or r T < -709.78: NaN out, never inf). ``diagnostics["n_underflow"]``,
    ``["n_degenerate"]``, ``["n_overflow"]`` count them.

Units
    Prices, strikes, spots, forwards: currency per share. sigma_n: price units per sqrt(year) (ACT/365F, the dlab
    convention; contract BA10). T: years (ACT/365F). r, q: continuously compounded decimals. Greeks are raw
    calculus and opt-in: vega per 1.00 of sigma_n in price units (``vega_kind="normal_sigma"``; never summed with a
    lognormal ``"sigma"`` vega, L11), theta per calendar year (dV/dt = -dV/dT), rho per 1.00 of r with q fixed,
    epsilon per 1.00 of q. Display scaling only in ``dlab.greeks.units``.

Input policy
    ValueError naming the argument for: +/-inf anywhere (D-inf), bools where a number is required, None or
    non-numeric input, T < 0, sigma_n < 0, an unknown ``right``, flags that are not bools, ``higher_order=True``
    without ``greeks=True``. Forward space: F, K any finite real. Spot space: S any finite real; **K <= 0 raises
    naming K unless ``allow_nonpositive_strike=True``** (contract BA2: guards against lognormal-style inputs).
    NaN propagates cell by cell. ``dlab._util.validate.check_lognormal_inputs`` is never used here. Return shapes
    follow owner decision R1: all-0-d input gives Python floats, any ndim >= 1 input arrays of the broadcast shape
    ((1,) stays (1,)); ``diagnostics["codes"]`` (and spot ``"forward"`` / ``"discount_factor"``) follow R1 too.

Diagnostics
    ``model``, ``greek_space`` ("forward" | "spot"), ``discounted`` (bool), ``codes``, ``n_underflow``,
    ``n_degenerate``, ``n_overflow``, ``units``; spot space also ``forward`` (F) and ``discount_factor`` (DF);
    ``warnings`` (list of str) when a Dirac / divergent Greek cell is NaN.

Normal scenario grid (contract BA8; tag [X], a project extension)
    ``normal_scenario_grid(level, sigma_n, *, level_shifts, vol_shifts, on_negative="raise")`` builds the
    (level, sigma_n) cells level + level_shifts[i], sigma_n + vol_shifts[j] (meshgrid indexing "ij"), both
    shifts ABSOLUTE in price units (relative shifts are ill-posed at a level <= 0). Never floored (GS1: not
    ``core.market.scenario_grid`` with its silent 1e-8 vol floor): a cell with sigma_n + vol_shift < 0 raises
    ValueError naming ``vol_shifts`` unless ``on_negative="nan"`` (then that cell's sigma_n is NaN, counted in
    ``n_negative``); a zero cell stays 0.0 (the degenerate branch prices it at intrinsic). Revaluation is
    elementwise: ``price_forward(grid.level, K, T, grid.sigma_n)`` (or ``price(grid.level, ...)``) prices
    every cell; NaN cells give NaN with code ``"nan_input"``. ``NormalScenarioGrid`` is a deterministic
    scenario specification: it carries no measure label (named exemption, contract §0.5) and is outside R1
    (a result object with read-only (n_l, n_v) arrays).

Sources: SPEC_bachelier_1900 §3.0-§3.5, §5, §6.1, §6.2, §9.1-§9.4; specs/COMPONENT_CATALOG.md BA.C01-BA.C03;
    IMPLEMENTATION_PLAN §4 Phase 8 bullet 1, §7 ("Bachelier Greek space"); Phase 8 interface contract §0.3
    BA1-BA6, BA8, BA10, §2.1; ERRATA BA-12 (tail form), BA-18 (discounted Greeks), BA-23 (translation invariance and
    degree-1 homogeneity), BA-27 (d2C/dK2 = Gamma in forward space only), BA-28 (degenerate-branch Greeks).
    Laplace's continued fraction for the Mills ratio (Abramowitz & Stegun 26.2.14).

Limitations
    * The degenerate branch is exact sigma_T == 0 (after rounding of sigma_n sqrt(T)); the at-the-money gamma
      grows like phi(0)/sigma_T as sigma_T -> 0 (a Dirac mass in the limit), and is NaN once it overflows.
    * OTM prices with phi(d) < 1e-300 are subnormal or zero (code ``price_underflow``); no log-price output.
    * ITM prices carry the rounding of the intrinsic value (eps |F - K|); their time value is not recoverable
      below that level (relevant for normal implied vol, ``dlab.vol.implied.implied_normal_vol``).
    * European exercise only; constant sigma_n, r, q.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from scipy.special import erfcx, ndtr

from .._util.arrays import all_scalar, as_real_array, finalize
from .._util.validate import check_finite_or_nan
from ..core.result import GreekVector, PricingResult

__all__ = ["price_forward", "price", "normal_scenario_grid", "NormalScenarioGrid"]

#: measure label of every Bachelier model price (contract BA3)
MEASURE = "Q-model:bachelier"
#: per-cell codes in ``diagnostics["codes"]``
CODES: tuple[str, ...] = ("ok", "price_underflow", "degenerate", "nan_input", "overflow")

_FWD_ID = "bachelier:forward"
_SPOT_ID = "bachelier"
_RIGHTS = ("call", "put")
_SQ2PI = math.sqrt(2.0 * math.pi)
_LOG_SQ2PI = 0.5 * math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_SQRT_PI_OVER_2 = math.sqrt(math.pi / 2.0)
_PHI0 = 1.0 / _SQ2PI
#: contract BA4: per-cell "price_underflow" exactly where phi(d) < _PHI_FLOOR on the OTM side
_PHI_FLOOR = 1e-300
#: h(a) by erfcx below this |moneyness|, by the continued fraction at or above it
_CF_SWITCH = 3.0
_CF_TERMS = 60
_CODE_DTYPE = "<U15"
_UNITS = {
    "price": "currency per share",
    "sigma_n": "price units per sqrt(year) (ACT/365F)",
    "T": "years (ACT/365F)",
    "vega": "dV/dsigma_n: price units per 1.00 of sigma_n (price units per sqrt(year)); vega_kind normal_sigma",
    "theta": "dV/dt: price units per calendar year",
}


# --------------------------------------------------------------------------------------------- #
# private helpers (also used by dlab.vol.implied.implied_normal_vol, imported inside its function)
# --------------------------------------------------------------------------------------------- #
def _h(a: np.ndarray) -> np.ndarray:
    """h(a) = 1 - a R(a) = g(a)/phi(a) for a >= 0 (R the Mills ratio), cancellation-free (module docstring).
    inf gives 0, NaN gives NaN; no RuntimeWarning."""
    a = np.asarray(a, dtype=np.float64)
    out = np.empty_like(a)
    small = a < _CF_SWITCH
    big = ~small
    with np.errstate(all="ignore"):
        if np.any(small):
            s = a[small]
            out[small] = 1.0 - s * (_SQRT_PI_OVER_2 * erfcx(s / _SQRT2))
        if np.any(big):
            b = a[big]
            t = np.zeros_like(b)
            for k in range(_CF_TERMS, 1, -1):
                t = k / (b + t)
            c1 = 1.0 / (b + t)
            out[big] = c1 / (b + c1)
    return out


def _log_time_value(ax: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For |x| = ``ax`` >= 0 and sigma_T = ``s`` > 0: (ln f, d ln f / ds, a) with f(s) = s phi(a) h(a) the OTM
    time value, a = ax/s. ln f = ln s - a^2/2 - ln sqrt(2 pi) + ln h(a) never underflows; d ln f/ds =
    1/(s h(a)) (because df/ds = phi(a), the normal vega per unit sigma_T). ln f is concave in s."""
    with np.errstate(all="ignore"):
        a = ax / s
        h = _h(a)
        lnf = np.log(s) - 0.5 * a * a - _LOG_SQ2PI + np.log(h)
        dlnf = 1.0 / (s * h)
    return lnf, dlnf, a


def _check_flag(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return bool(value)


def _right_sign(right: Any) -> np.ndarray:
    """+1.0 for 'call', -1.0 for 'put'; ``right`` is a string or an array-like of those strings."""
    if isinstance(right, str):
        if right not in _RIGHTS:
            raise ValueError(f"right must be 'call' or 'put', got {right!r}")
        return np.asarray(1.0 if right == "call" else -1.0)
    try:
        arr = np.asarray(right)
    except (TypeError, ValueError):
        arr = None
    if arr is not None and arr.size == 0 and arr.dtype.kind in "UOf":
        return np.zeros(arr.shape)
    if arr is None or arr.dtype.kind not in "UO":
        ok = False
    elif arr.dtype.kind == "U":
        ok = bool(np.all((arr == "call") | (arr == "put")))
    else:
        ok = all(isinstance(e, str) and e in _RIGHTS for e in arr.ravel())
    if not ok:
        text = repr(right)
        raise ValueError("right must be 'call' or 'put' (or an array-like of those strings), got "
                         f"{text if len(text) <= 80 else text[:77] + '...'}")
    return np.where(arr == "call", 1.0, -1.0)


def _real(x: Any, name: str) -> np.ndarray:
    a = as_real_array(x, name)
    check_finite_or_nan(**{name: a})
    return a


def _nonnegative(a: np.ndarray, name: str, what: str) -> None:
    with np.errstate(invalid="ignore"):
        if np.any(a < 0.0):
            raise ValueError(f"{name} must be >= 0 ({what}), got a negative value")


def _flags(greeks: Any, higher_order: Any) -> tuple[bool, bool]:
    g = _check_flag(greeks, "greeks")
    h = _check_flag(higher_order, "higher_order")
    if h and not g:
        raise ValueError("higher_order=True needs greeks=True (Greeks are opt-in)")
    return g, h


# --------------------------------------------------------------------------------------------- #
# forward-space kernel
# --------------------------------------------------------------------------------------------- #
def _forward_kernel(F, K, T, sig, w, want_greeks: bool, higher: bool, bad: np.ndarray):
    """Forward-space price, codes and (optionally) Greeks on broadcast float arrays. ``bad`` marks cells that
    are already overflow (spot space: F or DF not representable). Returns (price, codes, greeks dict, warns)."""
    nan_in = np.isnan(F) | np.isnan(K) | np.isnan(T) | np.isnan(sig)
    with np.errstate(all="ignore"):
        sqT = np.sqrt(T)
        sT = sig * sqT
        diff = F - K
        x = w * diff
        live = ~nan_in & ~bad & np.isfinite(x) & np.isfinite(sT)
        reg = live & (sT > 0.0)
        degen = live & (sT == 0.0)
        sTs = np.where(reg, sT, 1.0)
        a = np.where(reg, np.abs(x) / sTs, 0.0)
        phia = np.exp(-0.5 * a * a) / _SQ2PI
        tv = np.where(reg, sT * phia * _h(a), 0.0)
        px = np.maximum(x, 0.0) + tv
    over = ~nan_in & (bad | ~live | ~np.isfinite(px))
    live = live & ~over
    reg = reg & live
    degen = degen & live
    px = np.where(live, px, np.nan)
    underflow = reg & (x < 0.0) & (phia < _PHI_FLOOR)

    codes = np.full(px.shape, "ok", dtype=_CODE_DTYPE)
    codes[degen] = "degenerate"
    codes[underflow] = "price_underflow"
    codes[nan_in] = "nan_input"
    codes[over] = "overflow"

    g: dict[str, np.ndarray] = {}
    warns: list[str] = []
    if not want_greeks:
        return px, codes, g, warns, sqT

    atm = diff == 0.0
    with np.errstate(all="ignore"):
        d = np.where(reg, diff / sTs, 0.0)
        # delta = w Phi(w d) (put: -Phi(-d), no 1 - Phi cancellation in the tail); degenerate branch: the
        # indicator of the exercised side 1{x > 0}, 1/2 at F = K
        ind = np.where(x > 0.0, 1.0, np.where(atm, 0.5, 0.0))
        Nw = np.where(reg, ndtr(w * d), ind)
        nd = np.where(reg, phia, np.where(atm, _PHI0, 0.0))
        delta = w * Nw
        gamma_reg = phia / sTs
        gamma = np.where(reg, gamma_reg, 0.0)
        vega = sqT * nd
        sqT_safe = np.where(sqT > 0.0, sqT, 1.0)
        theta = np.where(sqT > 0.0, -sig * nd / (2.0 * sqT_safe), 0.0)
        sig_safe = np.where(sig > 0.0, sig, 1.0)
        has_phi = reg & (phia > 0.0)
        vanna = np.where(has_phi, -phia * d / sig_safe, 0.0)
        volga = np.where(has_phi, sqT * phia * d * d / sig_safe, 0.0)
    dirac_gamma = degen & atm
    gamma_ovf = reg & ~np.isfinite(gamma_reg)
    dirac_theta = degen & atm & (T == 0.0)
    gamma = np.where(dirac_gamma | gamma_ovf, np.nan, gamma)
    theta = np.where(dirac_theta, np.nan, theta)
    if np.any(dirac_gamma):
        warns.append("gamma is NaN at F == K with sigma_n sqrt(T) == 0: the sigma_T -> 0 limit of "
                     "phi(0)/sigma_T is a Dirac mass (owner decision R2; ERRATA BA-28)")
    if np.any(gamma_ovf):
        warns.append("gamma phi(d)/sigma_T overflows the double range at a tiny sigma_T: NaN")
    if np.any(dirac_theta):
        warns.append("theta is NaN at T == 0 with F == K: -sigma_n phi(0)/(2 sqrt T) diverges "
                     "(owner decision R2; ERRATA BA-28)")
    dead = ~live
    for name, val in (("delta", delta), ("gamma", gamma), ("vega", vega), ("theta", theta),
                      ("vanna", vanna), ("volga", volga)):
        g[name] = np.where(dead, np.nan, val)
    g["dual_delta"] = -g["delta"]
    g["zero"] = np.where(dead, np.nan, 0.0)
    return px, codes, g, warns, sqT


def _diag_common(codes: np.ndarray, space: str, discounted: bool, model: str) -> dict[str, Any]:
    return {"model": model, "greek_space": space, "discounted": discounted, "codes": codes,
            "n_underflow": int(np.count_nonzero(codes == "price_underflow")),
            "n_degenerate": int(np.count_nonzero(codes == "degenerate")),
            "n_overflow": int(np.count_nonzero(codes == "overflow")),
            "units": dict(_UNITS)}


def price_forward(F, K, T, sigma_n, right="call", greeks: bool = False, *,
                  higher_order: bool = False) -> PricingResult:
    """Undiscounted forward-space Bachelier price c = w (F - K) Phi(w d) + sigma_T phi(d) (module docstring).

    F, K any finite real; T >= 0 (years); sigma_n >= 0 (price units per sqrt(year)); ``right`` "call" / "put" or
    an array of them (broadcast). ``greeks=True`` attaches delta, gamma, vega (``vega_kind="normal_sigma"``),
    theta (per calendar year, F fixed), rho = epsilon = 0.0 and ``extras["dual_delta"]``; ``higher_order=True``
    adds vanna and volga (other higher orders None). measure ``"Q-model:bachelier"``, model_id
    ``"bachelier:forward"``; ``diagnostics["greek_space"] == "forward"``, ``["discounted"] is False``,
    ``["codes"]`` per cell. R1 shapes; NaN propagates per cell; invalid input raises ValueError naming it."""
    want, higher = _flags(greeks, higher_order)
    w0 = _right_sign(right)
    scalar = all_scalar(F, K, T, sigma_n, right)
    Fa, Ka, Ta, sa = _real(F, "F"), _real(K, "K"), _real(T, "T"), _real(sigma_n, "sigma_n")
    _nonnegative(Ta, "T", "time to expiry in years")
    _nonnegative(sa, "sigma_n", "normal volatility in price units per sqrt(year)")
    shape = np.broadcast_shapes(Fa.shape, Ka.shape, Ta.shape, sa.shape, w0.shape)
    Fb, Kb, Tb, sb, wb = (np.broadcast_to(v, shape) for v in (Fa, Ka, Ta, sa, w0))
    px, codes, g, warns, _ = _forward_kernel(Fb, Kb, Tb, sb, wb, want, higher, np.zeros(shape, dtype=bool))

    diag = _diag_common(codes, "forward", False, _FWD_ID)
    gv = None
    if want:
        gv = GreekVector(delta=g["delta"], gamma=g["gamma"], vega=g["vega"], theta=g["theta"],
                         rho=g["zero"].copy(), extras={"dual_delta": g["dual_delta"]},
                         epsilon=g["zero"].copy(),
                         vanna=g["vanna"] if higher else None, volga=g["volga"] if higher else None,
                         vega_kind="normal_sigma")
    if warns:
        diag["warnings"] = warns
    res = PricingResult(px, gv, diagnostics=diag, measure=MEASURE, model_id=_FWD_ID)
    return finalize(res, scalar, shape=shape, diagnostics_keys=("codes",))


def price(S, K, T, r, sigma_n, q=0.0, right="call", greeks: bool = False, *, higher_order: bool = False,
          allow_nonpositive_strike: bool = False) -> PricingResult:
    """Discounted spot-space Bachelier price V = e^{-rT} c(F), F = S e^{(r - q)T} (module docstring).

    The frozen functional order with ``sigma_n`` (price units per sqrt(year)) in the sigma slot. S any finite
    real; K > 0 unless ``allow_nonpositive_strike=True`` (K <= 0 raises naming K otherwise, contract BA2);
    T >= 0; sigma_n >= 0; r, q any finite real. ``greeks=True`` attaches delta (dV/dS), gamma, vega
    (``"normal_sigma"``), theta (per calendar year), rho (q fixed), epsilon, ``extras["dual_delta"]`` (dV/dK) and
    ``extras["rho_b"]`` (= -T V); ``higher_order=True`` adds vanna and volga. measure ``"Q-model:bachelier"``,
    model_id ``"bachelier"``; ``diagnostics["greek_space"] == "spot"``, ``["discounted"] is True``,
    ``["forward"]`` and ``["discount_factor"]`` per cell (R1). R1 shapes; NaN propagates per cell."""
    want, higher = _flags(greeks, higher_order)
    allow = _check_flag(allow_nonpositive_strike, "allow_nonpositive_strike")
    w0 = _right_sign(right)
    scalar = all_scalar(S, K, T, r, sigma_n, q, right)
    Sa, Ka, Ta = _real(S, "S"), _real(K, "K"), _real(T, "T")
    ra, sa, qa = _real(r, "r"), _real(sigma_n, "sigma_n"), _real(q, "q")
    _nonnegative(Ta, "T", "time to expiry in years")
    _nonnegative(sa, "sigma_n", "normal volatility in price units per sqrt(year)")
    if not allow:
        with np.errstate(invalid="ignore"):
            if np.any(Ka <= 0.0):
                raise ValueError("K must be > 0 in the spot-space Bachelier pricer (a non-positive strike usually "
                                 "means lognormal-style inputs); pass allow_nonpositive_strike=True to price it, "
                                 "or use price_forward")
    shape = np.broadcast_shapes(Sa.shape, Ka.shape, Ta.shape, ra.shape, sa.shape, qa.shape, w0.shape)
    Sb, Kb, Tb, rb, sb, qb, wb = (np.broadcast_to(v, shape) for v in (Sa, Ka, Ta, ra, sa, qa, w0))
    with np.errstate(all="ignore"):
        DF = np.exp(-rb * Tb)
        eqT = np.exp(-qb * Tb)
        gfac = np.exp((rb - 2.0 * qb) * Tb)
        F = Sb * np.exp((rb - qb) * Tb)
    nan_any = np.isnan(Sb) | np.isnan(Kb) | np.isnan(Tb) | np.isnan(rb) | np.isnan(sb) | np.isnan(qb)
    bad = ~nan_any & ~(np.isfinite(F) & np.isfinite(DF))
    Fk = np.where(bad, 0.0, F)
    c, codes, g, warns, sqT = _forward_kernel(Fk, Kb, Tb, sb, wb, want, higher, bad)
    codes = np.where(nan_any, "nan_input", codes).astype(_CODE_DTYPE)
    with np.errstate(all="ignore"):
        V = DF * c
    over_v = ~np.isnan(c) & ~np.isfinite(V)
    if np.any(over_v):
        codes[over_v] = "overflow"
        c = np.where(over_v, np.nan, c)
    with np.errstate(all="ignore"):
        V = np.where(np.isnan(c), np.nan, DF * c)
    dead = np.isnan(V)

    diag = _diag_common(codes, "spot", True, _SPOT_ID)
    diag["forward"] = np.where(bad, np.nan, F).astype(np.float64)
    diag["discount_factor"] = np.where(bad, np.nan, DF).astype(np.float64)
    gv = None
    if want:
        with np.errstate(all="ignore"):
            dF = g["delta"]                                   # forward-space delta dc/dF
            delta = eqT * dF
            gamma = gfac * g["gamma"]                         # e^{(r - 2q)T} phi(d)/sigma_T
            vega = DF * g["vega"]
            theta = rb * V - DF * (rb - qb) * F * dF + DF * g["theta"]
            rho = -Tb * V + DF * Tb * F * dF
            eps = -DF * Tb * F * dF
            rho_b = -Tb * V
            dual = DF * g["dual_delta"]
            vanna = eqT * g["vanna"]
            volga = DF * g["volga"]
        out = {}
        for name, val in (("delta", delta), ("gamma", gamma), ("vega", vega), ("theta", theta), ("rho", rho),
                          ("epsilon", eps), ("rho_b", rho_b), ("dual_delta", dual), ("vanna", vanna),
                          ("volga", volga)):
            val = np.where(dead, np.nan, val)
            nonfinite = ~dead & np.isinf(val)
            if np.any(nonfinite):
                warns.append(f"{name} is not representable in double precision on {int(nonfinite.sum())} "
                             "cell(s): NaN")
                val = np.where(nonfinite, np.nan, val)
            out[name] = val
        gv = GreekVector(delta=out["delta"], gamma=out["gamma"], vega=out["vega"], theta=out["theta"],
                         rho=out["rho"], extras={"dual_delta": out["dual_delta"], "rho_b": out["rho_b"]},
                         epsilon=out["epsilon"],
                         vanna=out["vanna"] if higher else None, volga=out["volga"] if higher else None,
                         vega_kind="normal_sigma")
    if warns:
        diag["warnings"] = warns
    res = PricingResult(V, gv, diagnostics=diag, measure=MEASURE, model_id=_SPOT_ID)
    return finalize(res, scalar, shape=shape, diagnostics_keys=("codes", "forward", "discount_factor"))


# --------------------------------------------------------------------------------------------- #
# normal scenario grid (contract BA8) [X]
# --------------------------------------------------------------------------------------------- #
_ON_NEGATIVE = ("raise", "nan")
_GRID_UNITS = MappingProxyType({
    "level": "price (currency per share; absolute level, forward or spot)",
    "sigma_n": "price/sqrt(year)",
    "level_shifts": "price (absolute shifts)",
    "vol_shifts": "price/sqrt(year) (absolute shifts of sigma_n)",
})


def _short_repr(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ro_array(a: Any) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, kw_only=True, eq=False)
class NormalScenarioGrid:
    """A (level, sigma_n) scenario grid for the Bachelier pricers (contract BA8; module docstring).

    ``level`` and ``sigma_n``: read-only (n_l, n_v) arrays, level[i, j] = base level + level_shifts[i],
    sigma_n[i, j] = base sigma_n + vol_shifts[j] (NaN where negative under ``on_negative="nan"``);
    ``level_shifts`` (n_l,), ``vol_shifts`` (n_v,): the absolute shifts as given; ``n_negative``: the number of
    cells whose sigma_n would be negative (the NaN cells); ``units``; ``diagnostics`` (read-only: base level
    and sigma_n, on_negative, indexing "ij", floored False, shift_kind "absolute", shape,
    negative_vol_columns). No measure label: a deterministic scenario specification, not a model quantity
    (contract §0.5 named exemption). Outside R1."""

    level: np.ndarray
    sigma_n: np.ndarray
    level_shifts: np.ndarray
    vol_shifts: np.ndarray
    n_negative: int
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        lv, sn = _ro_array(self.level), _ro_array(self.sigma_n)
        ls, vs = _ro_array(self.level_shifts), _ro_array(self.vol_shifts)
        if ls.ndim != 1 or vs.ndim != 1:
            raise ValueError("level_shifts and vol_shifts must be one-dimensional")
        if lv.shape != (ls.size, vs.size) or sn.shape != lv.shape:
            raise ValueError(f"level and sigma_n must have shape (len(level_shifts), len(vol_shifts)) = "
                             f"{(ls.size, vs.size)}, got {lv.shape} and {sn.shape}")
        n_neg = self.n_negative
        if isinstance(n_neg, (bool, np.bool_)) or not isinstance(n_neg, (int, np.integer)) or n_neg < 0:
            raise ValueError(f"n_negative must be a non-negative int, got {n_neg!r}")
        for name, val in (("level", lv), ("sigma_n", sn), ("level_shifts", ls), ("vol_shifts", vs),
                          ("n_negative", int(n_neg)), ("units", MappingProxyType(dict(self.units))),
                          ("diagnostics", MappingProxyType(dict(self.diagnostics)))):
            object.__setattr__(self, name, val)

    @property
    def shape(self) -> tuple[int, int]:
        """(n_l, n_v)."""
        n_l, n_v = self.level.shape
        return (int(n_l), int(n_v))


def _scalar_param(x: Any, name: str) -> float:
    a = as_real_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar (0-d), got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _shift_vector(x: Any, name: str) -> np.ndarray:
    a = as_real_array(x, name)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a one-dimensional sequence of absolute shifts, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must hold at least one shift (include 0.0 for the base)")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite (no NaN or +/-inf), got {_short_repr(a)}")
    return a


def normal_scenario_grid(level, sigma_n, *, level_shifts, vol_shifts, on_negative: str = "raise"
                         ) -> NormalScenarioGrid:
    """Absolute (level, sigma_n) scenario grid for Bachelier revaluation (contract BA8; tag [X]).

    ``level``: base level (forward or spot; any finite real, price units); ``sigma_n``: base normal vol >= 0
    (price units per sqrt(year)); both scalars. ``level_shifts`` / ``vol_shifts``: 1-D finite absolute shifts
    in price units (resp. price units per sqrt(year)). Cells: level + level_shifts[i], sigma_n + vol_shifts[j]
    (indexing "ij"). Never floored: a negative sigma_n cell raises ValueError naming ``vol_shifts`` unless
    ``on_negative="nan"`` (NaN cell, counted in ``n_negative``). Returns a ``NormalScenarioGrid`` (no measure;
    outside R1). Invalid input (inf / NaN / bool / non-scalar base, non-1-D or empty shifts, sigma_n < 0, a
    cell beyond the double range, an unknown ``on_negative``) raises ValueError naming the argument."""
    if not (isinstance(on_negative, str) and on_negative in _ON_NEGATIVE):
        raise ValueError(f"on_negative must be one of {_ON_NEGATIVE}, got {_short_repr(on_negative)}")
    lv0 = _scalar_param(level, "level")
    sn0 = _scalar_param(sigma_n, "sigma_n")
    if sn0 < 0.0:
        raise ValueError(f"sigma_n must be >= 0 (normal volatility in price units per sqrt(year)), got {sn0!r}")
    ls = _shift_vector(level_shifts, "level_shifts")
    vs = _shift_vector(vol_shifts, "vol_shifts")
    with np.errstate(all="ignore"):
        lv_1d = lv0 + ls
        sn_1d = sn0 + vs
    if not np.all(np.isfinite(lv_1d)):
        raise ValueError("level_shifts: level + shift is not representable in double precision")
    if not np.all(np.isfinite(sn_1d)):
        raise ValueError("vol_shifts: sigma_n + shift is not representable in double precision")
    neg = sn_1d < 0.0
    n_neg_cols = int(np.count_nonzero(neg))
    if n_neg_cols and on_negative == "raise":
        j = int(np.flatnonzero(neg)[0])
        raise ValueError(f"vol_shifts: sigma_n + vol_shifts[{j}] = {float(sn_1d[j])!r} < 0 on {n_neg_cols} "
                         "column(s); the normal scenario grid is never floored (contract BA8): drop those "
                         "shifts or pass on_negative='nan'")
    sn_1d = np.where(neg, np.nan, sn_1d)
    L, V = np.meshgrid(lv_1d, sn_1d, indexing="ij")
    diag = {"base_level": lv0, "base_sigma_n": sn0, "on_negative": on_negative, "indexing": "ij",
            "floored": False, "shift_kind": "absolute", "shape": (int(ls.size), int(vs.size)),
            "negative_vol_columns": tuple(int(j) for j in np.flatnonzero(neg))}
    return NormalScenarioGrid(level=L, sigma_n=V, level_shifts=ls, vol_shifts=vs,
                              n_negative=n_neg_cols * int(ls.size), units=_GRID_UNITS, diagnostics=diag)
