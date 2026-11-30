"""Box-spread rate reference implementations for the Phase 7 tests (sub-gate G0-rates; contract §1.4).

Purpose
    The independent golden source for B7 (``dlab.rates.box_spreads``). Ported from the contract readers'
    scripts ``p7_design/box_volswap_cv/g_box.py`` and ``g_box2.py`` (contract Appendix B), with the
    critic probes ``critic/c_box.py`` and ``critic2/t_box_prec.py`` as cross-checks. numpy / scipy /
    stdlib only; nothing here imports ``dlab``. Contents:

    * the box payoff and the continuous ACT/365F box rate (NaN for NaN or non-positive B, never a log of
      a value <= 0);
    * rate conventions written from their definitions (continuous, simple ACT/360, simple ACT/365,
      annual, semiannual / "bey"), each in a cancellation-free (expm1 / log1p) form and in the readers'
      direct form;
    * own vectorized Black-Scholes legs and the leg-combined package (BX3): ask = C1a − C2b − P1b + P2a,
      bid = C1b − C2a − P1a + P2b, mid from the leg mids;
    * τ between two UTC cash-flow instants (ACT/365F from integer microseconds), the BX-G3 settlement
      cases (one-day errors, AM vs PM payoff, T+1 premium, the 2-day weekend case) and the exact error
      r (τ_true/τ_read − 1);
    * a log-linear discount-factor curve with the implicit pillar (0, 1) and flat-forward or flat-zero
      extrapolation: zero rates, forward rates, the spot and forward-starting theo deviation (BX-G7);
    * an own Cox-Ross-Rubinstein lattice (European / American) for the BX-G8 early-exercise evidence;
    * a reference waterfall (BX4 QC flags, BX5 tiers, BX6 pair aggregation) on plain quote mappings.

Equations (D = K2 − K1 per share, B the package price per share, τ ACT/365F years)
    payoff  (S − K1)⁺ − (S − K2)⁺ − (K1 − S)⁺ + (K2 − S)⁺ = D
    r_box   = −ln(B/D)/τ (continuous ACT/365F); borrow from the package bid, lend from the ask
    conventions at the same DF: simple ACT/360 (1/DF − 1)·360/days, days = 365 τ; simple ACT/365
            (1/DF − 1)/τ; annual DF^{−1/τ} − 1; semiannual 2 (DF^{−1/(2τ)} − 1)
    τ error r_read − r = r (τ_true/τ_read − 1) for B = D e^{−r τ_true} read with τ_read
    curve   ln P(t) piecewise linear through (0, 0) and (τ_i, ln(B_i/D)); zero(t) = −ln P(t)/t;
            forward(t, T) = −(ln P(T) − ln P(t))/(T − t); flat_forward continues the last segment's
            forward, flat_zero the last pillar's zero rate
    theo    spot Δ = r_box − zero(τ); forward-starting Δ = r_box − forward(t_p, t_T), t_p and t_T the
            premium and payoff settlement measured from the curve origin
    CRR     u = e^{σ√dt}, p = (e^{(r−q)dt} − d)/(u − d), American max(continuation, intrinsic)

Units
    Prices per share; D per share; rates decimal per year; τ ACT/365F years; instants UTC
    ``numpy.datetime64[us]``. Basis points appear only in docstrings (tests scale by 1e4 themselves).

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (BX-G1 … BX-G10) to its setup, its
    values (computed once with this module at full precision), provenance label, ERRATA ids (HP-10,
    HP-15, HP-29) and contract section. ``tests/infra/test_p7_oracle_rates.py`` recomputes every value;
    tests compare against values these functions compute inside the test, never against the contract's
    printed digits (documentation).

Reference-waterfall reading (contract §0.3 BX4–BX6; the oracle's interpretation where the text is
silent; B7's hand cases are the binding tests)
    * quote mappings carry the ``BOX_RECORD_FIELDS`` keys with instants as ``datetime64``; τ is each
      quote's own ``year_fraction(premium_settlement, payoff_settlement)``;
    * quotes with timestamp > asof are ignored and counted (``n_future_dated``); a payoff settlement at
      or before asof raises;
    * per-quote QC: NaN price or the ``missing_leg`` flag → ``missing_leg`` (excluded); non-finite or
      B ≤ 0 → ``invalid_price`` (excluded); B ≥ D → ``nonpositive_rate`` (kept unless
      ``positive_rate_regime``); r < r_min → ``below_r_min`` (excluded); age > ``stale_after_s`` →
      ``stale`` (excluded from the firm tier only); ``american_early_exercise`` passes through from the
      quote flags;
    * tiers: source ``box_index`` → box_index, source ``dealer_run`` → dealer_run, otherwise firmness
      ``firm`` → firm and ``last_sale`` → last_sale; the first tier (``TIERS`` order) with a valid quote
      wins and tiers are never mixed;
    * within a strike pair: firm → best bid (highest price; ties: latest) and best ask (lowest price;
      ties: latest), a pair with best bid > best ask is ``crossed`` and excluded, mid price
      (bid + ask)/2 when both sides exist, else the median of the pair's ``mid`` quotes; last_sale →
      rate_mid = Σ w r / Σ w, w = 2^{−(asof − timestamp)/h}, bid / ask NaN; box_index → the latest
      quote's rate as mid only; dealer_run → the median bid price and the median ask price, mid as for
      firm. These price rules hold at one common τ; every quote's rate uses its own τ (§8.1), so when
      the quotes on a side carry different premium settlements the side combines own-τ rates instead
      (median → the median rate; best bid → the lowest borrow rate; best ask → the highest lend rate),
      a pair is crossed when its borrow rate is below its lend rate, and the mid is the mean of the two
      side rates (review round R4-1 / R4-2);
    * ``crossed`` is counted per quote (every quote of a crossed pair) and ``crossed_pairs`` per pair
      (review round R4-5);
    * ``wide``: rate_bid − rate_ask > ``wide_threshold`` (flag only);
    * pairs: ``"median"`` takes the median of each side across pairs; ``"tightest"`` the pair with the
      smallest finite rate width (pairs without a width fall back to the median rule).

Limitations
    The CRR lattice is a Python loop over steps (≈ 0.1–0.3 s per American leg at 4000 steps). The
    waterfall is a reference for hand cases, not a re-statement of B7's API (it returns plain dicts).
    The T-bill money-market BEY under six months is not implemented (as ``core.curves``).

Sources: Phase 7 interface contract §0.3 BX1–BX9, §1.4, §8.2, Appendix A (BX-G1 … BX-G10), Appendix B;
ERRATA HP-10 (and its Phase 7 clarification), HP-15, HP-29; catalog HP.C13, HP.C14.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.special import ndtr

__all__ = [
    # constants
    "DAYS_PER_YEAR", "ACT360_DAYS", "US_PER_DAY", "CONVENTIONS", "TIERS", "QC_FLAGS",
    "BOX_RECORD_FIELDS", "DEFAULT_CONFIG",
    # payoff, rate, conventions
    "box_payoff", "box_rate", "box_price", "rate_to_df", "df_to_rate", "convert_rate",
    "convert_rate_direct",
    # legs and assembly
    "bs_price", "box_legs", "box_package_from_legs", "leg_combined_box", "leg_combined_width",
    # tau and settlement instants
    "instant", "tau_between", "tau_misread_error", "box_misread_rate", "bx_g3_instants",
    # curves and deviation
    "LogLinearCurve", "theo_deviation_spot", "theo_deviation_forward", "simple_act360_to_continuous",
    # lattice
    "crr_price", "crr_box",
    # waterfall
    "quote", "quote_qc", "reference_waterfall",
    # goldens
    "Golden", "GOLDENS",
]

#: ACT/365F
DAYS_PER_YEAR = 365.0
#: simple money-market day basis
ACT360_DAYS = 360.0
#: microseconds per day (instants are datetime64[us])
US_PER_DAY = 86_400_000_000
CONVENTIONS = ("continuous", "simple_act360", "simple_act365", "annual", "semiannual")
TIERS = ("firm", "last_sale", "box_index", "dealer_run")
QC_FLAGS = ("invalid_price", "crossed", "nonpositive_rate", "below_r_min", "wide", "stale", "missing_leg",
            "american_early_exercise")
BOX_RECORD_FIELDS = ("k1", "k2", "side", "package_price", "source", "firmness", "timestamp",
                     "premium_settlement", "payoff_settlement", "assembly", "style", "multiplier", "flags")
#: BX defaults (contract §8.1 ``BoxConfig``; owner question 20)
DEFAULT_CONFIG = MappingProxyType({
    "half_life_s": 1800.0, "stale_after_s": 86400.0, "wide_threshold": 0.005, "r_min": -0.05,
    "positive_rate_regime": False, "pair_aggregation": "median",
})


# --------------------------------------------------------------------------------------------- #
# 1. payoff, rate, conventions
# --------------------------------------------------------------------------------------------- #
def box_payoff(S_T: Any, k1: float, k2: float) -> np.ndarray:
    """(S − K1)⁺ − (S − K2)⁺ − (K1 − S)⁺ + (K2 − S)⁺ (≡ K2 − K1 for K1 < K2)."""
    S = np.asarray(S_T, dtype=float)
    return (np.maximum(S - k1, 0.0) - np.maximum(S - k2, 0.0)
            - np.maximum(k1 - S, 0.0) + np.maximum(k2 - S, 0.0))


def box_rate(B: Any, D: Any, tau: Any) -> Any:
    """−ln(B/D)/τ continuous ACT/365F; NaN for NaN B or B ≤ 0 (never a log of a value ≤ 0)."""
    b = np.asarray(B, dtype=float)
    d = np.asarray(D, dtype=float)
    t = np.asarray(tau, dtype=float)
    b, d, t = np.broadcast_arrays(b, d, t)
    ok = np.isfinite(b) & (b > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(ok, -np.log(np.where(ok, b, 1.0) / d) / t, np.nan)
    return float(out) if out.ndim == 0 else out


def box_price(r: Any, D: Any, tau: Any) -> Any:
    """B = D e^{−r τ} (inverse of ``box_rate``)."""
    out = np.asarray(D, dtype=float) * np.exp(-np.asarray(r, dtype=float) * np.asarray(tau, dtype=float))
    return float(out) if np.ndim(out) == 0 else out


def _logdf(r: np.ndarray, tau: np.ndarray, conv: str) -> np.ndarray:
    if conv == "continuous":
        return -r * tau
    if conv == "simple_act360":
        return -np.log1p(r * tau * DAYS_PER_YEAR / ACT360_DAYS)
    if conv == "simple_act365":
        return -np.log1p(r * tau)
    if conv == "annual":
        return -tau * np.log1p(r)
    if conv in ("semiannual", "bey"):
        return -2.0 * tau * np.log1p(r / 2.0)
    raise ValueError(f"convention {conv!r} not in {CONVENTIONS}")


def _rate(L: np.ndarray, tau: np.ndarray, conv: str) -> np.ndarray:
    if conv == "continuous":
        return -L / tau
    if conv == "simple_act360":
        return np.expm1(-L) * ACT360_DAYS / (tau * DAYS_PER_YEAR)
    if conv == "simple_act365":
        return np.expm1(-L) / tau
    if conv == "annual":
        return np.expm1(-L / tau)
    if conv in ("semiannual", "bey"):
        return 2.0 * np.expm1(-L / (2.0 * tau))
    raise ValueError(f"convention {conv!r} not in {CONVENTIONS}")


def _f(a: np.ndarray) -> Any:
    return float(a) if np.ndim(a) == 0 else a


def rate_to_df(r: Any, tau: Any, convention: str = "continuous") -> Any:
    """Discount factor for a rate in ``convention`` over τ ACT/365F years."""
    return _f(np.exp(_logdf(np.asarray(r, float), np.asarray(tau, float), convention)))


def df_to_rate(df: Any, tau: Any, convention: str = "continuous") -> Any:
    """Rate in ``convention`` implied by a discount factor over τ > 0."""
    return _f(_rate(np.log(np.asarray(df, float)), np.asarray(tau, float), convention))


def convert_rate(r: Any, tau: Any, from_convention: str, to_convention: str) -> Any:
    """Re-quote at the same discount factor (cancellation-free forms)."""
    t = np.asarray(tau, float)
    return _f(_rate(_logdf(np.asarray(r, float), t, from_convention), t, to_convention))


def convert_rate_direct(r: float, tau: float, to_convention: str) -> float:
    """The readers' direct forms from a continuous rate (g_box.py §3; cross-check of ``convert_rate``)."""
    DF = math.exp(-r * tau)
    days = tau * DAYS_PER_YEAR
    if to_convention == "simple_act360":
        return (1.0 / DF - 1.0) * ACT360_DAYS / days
    if to_convention == "simple_act365":
        return (1.0 / DF - 1.0) / tau
    if to_convention == "annual":
        return DF ** (-1.0 / tau) - 1.0
    if to_convention in ("semiannual", "bey"):
        return 2.0 * (DF ** (-1.0 / (2.0 * tau)) - 1.0)
    if to_convention == "continuous":
        return r
    raise ValueError(f"convention {to_convention!r} not in {CONVENTIONS}")


# --------------------------------------------------------------------------------------------- #
# 2. Black-Scholes legs and the leg-combined package (BX3)
# --------------------------------------------------------------------------------------------- #
def bs_price(S: float, K: Any, T: float, r: float, q: float, sigma: float, right: str) -> Any:
    """Black-Scholes-Merton European price (vectorized over K), on ``scipy.special.ndtr``."""
    K = np.asarray(K, dtype=float)
    sd = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sd
    d2 = d1 - sd
    if right == "call":
        out = S * math.exp(-q * T) * ndtr(d1) - K * math.exp(-r * T) * ndtr(d2)
    elif right == "put":
        out = K * math.exp(-r * T) * ndtr(-d2) - S * math.exp(-q * T) * ndtr(-d1)
    else:
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    return _f(out)


def box_legs(S: float, k1: float, k2: float, tau: float, r: float, q: float, sigma: float) -> dict:
    """The four leg mids C1, C2, P1, P2 and the package mid C1 − C2 − P1 + P2."""
    C1, C2 = bs_price(S, k1, tau, r, q, sigma, "call"), bs_price(S, k2, tau, r, q, sigma, "call")
    P1, P2 = bs_price(S, k1, tau, r, q, sigma, "put"), bs_price(S, k2, tau, r, q, sigma, "put")
    return {"C1": C1, "C2": C2, "P1": P1, "P2": P2, "mid": C1 - C2 - P1 + P2}


def box_package_from_legs(c1_bid: Any, c1_ask: Any, c2_bid: Any, c2_ask: Any, p1_bid: Any, p1_ask: Any,
                          p2_bid: Any, p2_ask: Any) -> tuple[Any, Any, Any]:
    """Executable package (bid, ask, mid): ask = C1a − C2b − P1b + P2a, bid = C1b − C2a − P1a + P2b,
    mid from the leg mids."""
    a = [np.asarray(x, dtype=float) for x in (c1_bid, c1_ask, c2_bid, c2_ask, p1_bid, p1_ask, p2_bid, p2_ask)]
    c1b, c1a, c2b, c2a, p1b, p1a, p2b, p2a = a
    ask = c1a - c2b - p1b + p2a
    bid = c1b - c2a - p1a + p2b
    mid = 0.5 * (c1b + c1a) - 0.5 * (c2b + c2a) - 0.5 * (p1b + p1a) + 0.5 * (p2b + p2a)
    return _f(bid), _f(ask), _f(mid)


def leg_combined_box(S: float, k1: float, k2: float, tau: float, r: float, q: float, sigma: float,
                     half_spread: float = 0.0) -> dict:
    """BS legs with a symmetric per-leg half-spread → package (bid, ask, mid) and the three rates."""
    L = box_legs(S, k1, k2, tau, r, q, sigma)
    h = half_spread
    bid, ask, mid = box_package_from_legs(L["C1"] - h, L["C1"] + h, L["C2"] - h, L["C2"] + h,
                                          L["P1"] - h, L["P1"] + h, L["P2"] - h, L["P2"] + h)
    D = k2 - k1
    return {**L, "bid": bid, "ask": ask, "mid_legs": mid, "D": D,
            "rate_borrow": box_rate(bid, D, tau), "rate_lend": box_rate(ask, D, tau),
            "rate_mid": box_rate(mid, D, tau)}


def leg_combined_width(D: float, r: float, tau: float, half_spread: float, n_legs: int = 4) -> float:
    """Rate width ln((B + n h)/(B − n h))/τ of a leg-combined box at B = D e^{−r τ} (g_box2.py)."""
    B = D * math.exp(-r * tau)
    return math.log((B + n_legs * half_spread) / (B - n_legs * half_spread)) / tau


# --------------------------------------------------------------------------------------------- #
# 3. τ between cash-flow instants (BX2, BX-G3)
# --------------------------------------------------------------------------------------------- #
def instant(text: str) -> np.datetime64:
    """A UTC instant ``datetime64[us]`` from ISO text without an offset (read as UTC)."""
    return np.datetime64(text, "us")


def tau_between(start: Any, end: Any) -> float:
    """ACT/365F year fraction between two instants, from integer microseconds."""
    us = int((np.datetime64(end, "us") - np.datetime64(start, "us")).astype(np.int64))
    return us / US_PER_DAY / DAYS_PER_YEAR


def tau_misread_error(r: float, tau_true: float, tau_read: float) -> float:
    """Exact rate error r (τ_true/τ_read − 1) of a box priced at τ_true and read with τ_read."""
    return r * (tau_true / tau_read - 1.0)


def box_misread_rate(r: float, D: float, tau_true: float, tau_read: float) -> float:
    """The rate read from B = D e^{−r τ_true} with τ_read (through the box price)."""
    return box_rate(box_price(r, D, tau_true), D, tau_read)


def bx_g3_instants() -> dict:
    """Concrete UTC instants for the BX-G3 cases (December: ET = UTC − 5, so 09:30 ET = 14:30Z and
    16:00 ET = 21:00Z).

    * ``am_pm``: a 30-day PM-settled box (premium 2026-11-18T21:00Z → payoff 2026-12-18T21:00Z) whose
      true payoff is the AM settlement 2026-12-18T14:30Z (τ_true = 30 d − 6.5 h);
    * ``t_plus_1``: trade 2026-11-16T21:00Z (Monday), premium settling T+1 2026-11-17T21:00Z, payoff
      2026-12-16T21:00Z: τ from the trade instant 30 d, τ between the cash-flow instants 29 d;
    * ``weekend``: a Monday trade 2026-03-02 on the Friday expiry 2026-03-27 with cash-flow dates
      (premium Tuesday 2026-03-03, payoff cash Monday 2026-03-30, by ``numpy.busday_offset``): the
      cash-flow τ is the instant τ + 2 d (25 d vs 27 d); the contract's stylized 28 vs 30 d case has
      the same 2-day gap.
    """
    trade = np.datetime64("2026-03-02")
    expiry = np.datetime64("2026-03-27")
    prem = np.busday_offset(trade, 1, roll="forward")
    cash = np.busday_offset(expiry, 1, roll="forward")
    return {
        "am_pm": {"premium": instant("2026-11-18T21:00"), "payoff_pm": instant("2026-12-18T21:00"),
                  "payoff_am": instant("2026-12-18T14:30")},
        "t_plus_1": {"trade": instant("2026-11-16T21:00"), "premium": instant("2026-11-17T21:00"),
                     "payoff": instant("2026-12-16T21:00")},
        "weekend": {"trade": np.datetime64(trade, "us"), "expiry": np.datetime64(expiry, "us"),
                    "premium": np.datetime64(prem, "us"), "payoff_cash": np.datetime64(cash, "us")},
    }


# --------------------------------------------------------------------------------------------- #
# 4. log-linear DF curve and the theo deviation (BX8, BX-G6, BX-G7)
# --------------------------------------------------------------------------------------------- #
class LogLinearCurve:
    """ln P piecewise linear through (0, 0) and the pillars; flat-forward or flat-zero beyond."""

    def __init__(self, times: Sequence[float], dfs: Sequence[float], extrapolation: str = "flat_forward"):
        t = np.asarray(times, dtype=float)
        p = np.asarray(dfs, dtype=float)
        if t.ndim != 1 or t.shape != p.shape or t.size == 0 or np.any(np.diff(t) <= 0) or t[0] <= 0:
            raise ValueError("pillar times must be 1-d, > 0 and strictly increasing, one df each")
        if np.any(~(p > 0)):
            raise ValueError("discount factors must be > 0")
        if extrapolation not in ("flat_forward", "flat_zero"):
            raise ValueError(f"extrapolation {extrapolation!r}")
        self.x = np.r_[0.0, t]
        self.y = np.r_[0.0, np.log(p)]
        self.extrapolation = extrapolation

    @classmethod
    def from_zero_rates(cls, times: Sequence[float], zeros: Sequence[float], convention: str = "continuous",
                        extrapolation: str = "flat_forward") -> "LogLinearCurve":
        t = np.asarray(times, dtype=float)
        return cls(t, np.exp(_logdf(np.asarray(zeros, float), t, convention)), extrapolation)

    def logdf(self, t: Any) -> Any:
        t = np.asarray(t, dtype=float)
        x, y = self.x, self.y
        if self.extrapolation == "flat_forward":
            f_last = -(y[-1] - y[-2]) / (x[-1] - x[-2])
            beyond = y[-1] - f_last * (t - x[-1])
        else:
            beyond = (y[-1] / x[-1]) * t
        return _f(np.where(t > x[-1], beyond, np.interp(t, x, y)))

    def df(self, t: Any) -> Any:
        return _f(np.exp(self.logdf(t)))

    def zero(self, t: Any) -> Any:
        t = np.asarray(t, dtype=float)
        return _f(-np.asarray(self.logdf(t)) / t)

    def forward(self, t: float, T: float) -> float:
        """Continuous forward rate on [t, T], T > t."""
        return -(self.logdf(T) - self.logdf(t)) / (T - t)

    @property
    def increasing_segments(self) -> tuple[int, ...]:
        """Indices i of pillar segments [x_i, x_{i+1}] where ln P increases (negative forward)."""
        return tuple(int(i) for i in np.flatnonzero(np.diff(self.y) > 0))


def simple_act360_to_continuous(s: float, days: float) -> float:
    """ln(1 + s days/360) · 365/days (g_box.py §6)."""
    return math.log1p(s * days / ACT360_DAYS) * DAYS_PER_YEAR / days


def theo_deviation_spot(r_box: float, curve: LogLinearCurve, tau: float) -> float:
    """Δ = r_box − zero(τ) (the curve starts at the premium settlement)."""
    return r_box - float(curve.zero(tau))


def theo_deviation_forward(r_box: float, curve: LogLinearCurve, curve_origin: Any,
                           premium_settlement: Any, payoff_settlement: Any) -> float:
    """Δ = r_box − forward(t_p, t_T), t measured from the curve origin (ACT/365F)."""
    t_p = tau_between(curve_origin, premium_settlement)
    t_T = tau_between(curve_origin, payoff_settlement)
    if t_p < 0:
        raise ValueError("curve_origin after the premium settlement")
    return r_box - curve.forward(t_p, t_T)


# --------------------------------------------------------------------------------------------- #
# 5. Cox-Ross-Rubinstein lattice (BX-G8)
# --------------------------------------------------------------------------------------------- #
def crr_price(S: float, K: float, T: float, r: float, q: float, sigma: float, right: str, n: int,
              american: bool) -> float:
    """Own CRR binomial price (g_box.py §8): u = e^{σ√dt}, risk-neutral p, backward induction.

    Node spots S u^{i − 2j}: the readers recompute the power at every step; here level i is level
    i + 1 times d = 1/u (the same nodes to ≤ n·eps relative; 20× faster)."""
    if right not in ("call", "put"):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    a, b = math.exp(-r * dt) * p, math.exp(-r * dt) * (1.0 - p)
    w = 1.0 if right == "call" else -1.0
    s = S * u ** (n - 2.0 * np.arange(n + 1))
    v = np.maximum(w * (s - K), 0.0)
    for _ in range(n):
        v = a * v[:-1] + b * v[1:]
        if american:
            s = s[:-1] * d
            np.maximum(v, w * (s - K), out=v)
    return float(v[0])


def crr_box(S: float, k1: float, k2: float, T: float, r: float, q: float, sigma: float, n: int,
            american: bool) -> float:
    """C1 − C2 − P1 + P2 on the CRR lattice."""
    return (crr_price(S, k1, T, r, q, sigma, "call", n, american)
            - crr_price(S, k2, T, r, q, sigma, "call", n, american)
            - crr_price(S, k1, T, r, q, sigma, "put", n, american)
            + crr_price(S, k2, T, r, q, sigma, "put", n, american))


# --------------------------------------------------------------------------------------------- #
# 6. reference waterfall (BX4, BX5, BX6)
# --------------------------------------------------------------------------------------------- #
def quote(k1: float, k2: float, side: str, package_price: float, *, source: str, firmness: str,
          timestamp: Any, premium_settlement: Any, payoff_settlement: Any, assembly: str = "native_package",
          style: str = "european", multiplier: float = 100.0, flags: Iterable[str] = ()) -> dict:
    """A plain quote mapping with exactly the ``BOX_RECORD_FIELDS`` keys (instants as datetime64[us])."""
    return {"k1": float(k1), "k2": float(k2), "side": side, "package_price": float(package_price),
            "source": source, "firmness": firmness, "timestamp": np.datetime64(timestamp, "us"),
            "premium_settlement": np.datetime64(premium_settlement, "us"),
            "payoff_settlement": np.datetime64(payoff_settlement, "us"), "assembly": assembly,
            "style": style, "multiplier": float(multiplier), "flags": tuple(flags)}


def _tier(q: Mapping[str, Any]) -> str | None:
    if q["source"] == "box_index":
        return "box_index"
    if q["source"] == "dealer_run":
        return "dealer_run"
    if q["firmness"] == "firm":
        return "firm"
    if q["firmness"] == "last_sale":
        return "last_sale"
    return None


def quote_qc(q: Mapping[str, Any], asof: Any, config: Mapping[str, Any] = DEFAULT_CONFIG) -> dict:
    """Per-quote τ, rate, age, flags and exclusion (BX4); ``excluded_firm`` adds the stale rule."""
    D = q["k2"] - q["k1"]
    tau = tau_between(q["premium_settlement"], q["payoff_settlement"])
    B = q["package_price"]
    flags = []
    excluded = False
    if "missing_leg" in q["flags"] or (isinstance(B, float) and math.isnan(B)):
        flags.append("missing_leg")
        excluded = True
        r = math.nan
    elif not math.isfinite(B) or B <= 0:
        flags.append("invalid_price")
        excluded = True
        r = math.nan
    else:
        r = box_rate(B, D, tau)
        if B >= D:
            flags.append("nonpositive_rate")
            excluded = excluded or bool(config["positive_rate_regime"])
        if r < config["r_min"]:
            flags.append("below_r_min")
            excluded = True
    age = int((np.datetime64(asof, "us") - q["timestamp"]).astype(np.int64)) / 1e6
    stale = config["stale_after_s"] is not None and age > config["stale_after_s"]
    if stale:
        flags.append("stale")
    if "american_early_exercise" in q["flags"]:
        flags.append("american_early_exercise")
    return {"tau": tau, "D": D, "rate": r, "age_s": age, "flags": tuple(flags), "excluded": excluded,
            "excluded_firm": excluded or stale}


def _two_sided(bids: list, asks: list, mids: list, D: float, pick: str) -> dict:
    """Per-pair two-sided rates from (price, timestamp, tau) triples; pick "best" or "median".

    Contract §8.1 (review round R4-1 / R4-2): every quote's rate uses its own τ before the tier rule
    combines rates. At one common τ on a side the price rules apply (median price; best bid = highest
    price, best ask = lowest price, ties: latest), which is the same choice as by rate. When the τ on a
    side differ: median → the median of the own-τ rates; best bid → the lowest borrow rate; best ask →
    the highest lend rate (ties: latest). Crossed: bid price > ask price at one τ, else borrow rate <
    lend rate. Mid: the midpoint price at one common τ, else the mean of the two side rates; a mid-only
    pair takes the median mid by the same median rule."""
    def choose(items: list, best: str) -> tuple[float, float, float] | None:
        """(price, tau, rate) of the side; price and tau NaN for a median across different τ."""
        if not items:
            return None
        taus = {t for _, _, t in items}
        if len(taus) == 1:
            t = items[0][2]
            if pick == "median":
                b = float(np.median([p for p, _, _ in items]))
            else:
                key = (lambda it: (it[0], it[1])) if best == "max" else (lambda it: (-it[0], it[1]))
                b = max(items, key=key)[0]
            return b, t, box_rate(b, D, t)
        rated = [(box_rate(p, D, t), ts, p, t) for p, ts, t in items]
        if pick == "median":
            return math.nan, math.nan, float(np.median([x[0] for x in rated]))
        # best bid = the lowest borrow rate, best ask = the highest lend rate; ties: the latest
        key = (lambda x: (-x[0], x[1])) if best == "max" else (lambda x: (x[0], x[1]))
        rr, _, p, t = max(rated, key=key)
        return p, t, rr

    b = choose(bids, "max")
    a = choose(asks, "min")
    out = {"crossed": False}
    one_tau = b is not None and a is not None and b[1] == a[1]
    if b is not None and a is not None:
        out["crossed"] = bool(b[0] > a[0]) if one_tau else bool(b[2] < a[2])
    r_bid = b[2] if b else math.nan
    r_ask = a[2] if a else math.nan
    if b and a:
        r_mid = box_rate(0.5 * (b[0] + a[0]), D, b[1]) if one_tau else 0.5 * (r_bid + r_ask)
    elif mids:          # mid-only pair (either tier): the median mid by the median rule
        if len({t for _, _, t in mids}) == 1:
            r_mid = box_rate(float(np.median([p for p, _, _ in mids])), D, mids[0][2])
        else:
            r_mid = float(np.median([box_rate(p, D, t) for p, _, t in mids]))
    else:
        r_mid = math.nan
    out.update(rate_bid=r_bid, rate_ask=r_ask, rate_mid=r_mid)
    return out


def reference_waterfall(quotes: Sequence[Mapping[str, Any]], asof: Any,
                        config: Mapping[str, Any] = DEFAULT_CONFIG) -> dict:
    """One point per payoff settlement: {payoff_settlement: {tier, rate_bid, rate_mid, rate_ask, pairs,
    flag_counts, ...}} plus ``n_future_dated`` (see the module docstring for the reading)."""
    cfg = {**DEFAULT_CONFIG, **dict(config)}
    asof = np.datetime64(asof, "us")
    n_future = 0
    by_settle: dict = {}
    for i, q in enumerate(quotes):
        if q["timestamp"] > asof:
            n_future += 1
            continue
        if q["payoff_settlement"] <= asof:
            raise ValueError(f"quote {i}: payoff_settlement at or before asof")
        by_settle.setdefault(q["payoff_settlement"], []).append(q)
    points: dict = {}
    for settle in sorted(by_settle):
        qs = by_settle[settle]
        qc = [quote_qc(q, asof, cfg) for q in qs]
        counts = {f: sum(f in c["flags"] for c in qc) for f in QC_FLAGS}
        chosen = None
        for tier in TIERS:
            valid = [(q, c) for q, c in zip(qs, qc) if _tier(q) == tier
                     and not (c["excluded_firm"] if tier == "firm" else c["excluded"])]
            if tier in ("firm", "dealer_run"):
                valid = [(q, c) for q, c in valid if q["side"] in ("bid", "ask", "mid")]
            if valid:
                chosen = (tier, valid)
                break
        if chosen is None:
            points[settle] = {"tier": None, "rate_bid": math.nan, "rate_mid": math.nan, "rate_ask": math.nan,
                              "pairs": {}, "flag_counts": counts, "crossed_pairs": 0}
            continue
        tier, valid = chosen
        crossed_pairs = 0
        pairs: dict = {}
        for q, c in valid:
            pairs.setdefault((q["k1"], q["k2"]), []).append((q, c))
        per_pair = {}
        for key, items in sorted(pairs.items()):
            D = key[1] - key[0]
            if tier in ("firm", "dealer_run"):
                trip = {s: [(q["package_price"], q["timestamp"], c["tau"]) for q, c in items if q["side"] == s]
                        for s in ("bid", "ask", "mid")}
                res = _two_sided(trip["bid"], trip["ask"], trip["mid"], D,
                                 "best" if tier == "firm" else "median")
                if res["crossed"]:
                    counts["crossed"] += len(items)          # per quote (BX4; review round R4-5)
                    crossed_pairs += 1
                    continue
            elif tier == "last_sale":
                ages = np.array([c["age_s"] for _, c in items])
                w = 2.0 ** (-ages / cfg["half_life_s"])
                rates = np.array([c["rate"] for _, c in items])
                res = {"rate_bid": math.nan, "rate_ask": math.nan, "rate_mid": float(np.sum(w * rates) / np.sum(w)),
                       "weights": tuple(float(x) for x in w / np.sum(w))}
            else:   # box_index: the latest level, mid only
                q, c = max(items, key=lambda it: it[0]["timestamp"])
                res = {"rate_bid": math.nan, "rate_ask": math.nan, "rate_mid": c["rate"]}
            width = res["rate_bid"] - res["rate_ask"]
            res["width"] = width
            res["wide"] = bool(math.isfinite(width) and width > cfg["wide_threshold"])
            if res["wide"]:
                counts["wide"] += 1
            per_pair[key] = res
        if not per_pair:
            points[settle] = {"tier": tier, "rate_bid": math.nan, "rate_mid": math.nan, "rate_ask": math.nan,
                              "pairs": {}, "flag_counts": counts, "crossed_pairs": crossed_pairs}
            continue
        widths = {k: v["width"] for k, v in per_pair.items() if math.isfinite(v["width"])}
        if cfg["pair_aggregation"] == "tightest" and widths:
            k = min(widths, key=lambda kk: (widths[kk], kk))
            agg = {s: per_pair[k][s] for s in ("rate_bid", "rate_mid", "rate_ask")}
        elif cfg["pair_aggregation"] in ("median", "tightest"):
            agg = {}
            for s in ("rate_bid", "rate_mid", "rate_ask"):
                vals = [v[s] for v in per_pair.values() if math.isfinite(v[s])]
                agg[s] = float(np.median(vals)) if vals else math.nan
        else:
            raise ValueError(f"pair_aggregation {cfg['pair_aggregation']!r}")
        points[settle] = {"tier": tier, **agg, "pairs": per_pair, "flag_counts": counts,
                          "crossed_pairs": crossed_pairs,
                          "premium_settlements": tuple(sorted({q["premium_settlement"] for q, _ in valid}))}
    return {"points": points, "n_future_dated": n_future}


# --------------------------------------------------------------------------------------------- #
# 7. goldens (contract Appendix A, BX-G1 … BX-G10)
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision
    results computed once with this module), provenance ``label``, ``errata`` ids, contract section
    ``where``, and ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[str, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = ""):
        self.id = id
        self.setup = _deep_ro(setup)
        self.values = _deep_ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


def _deep_ro(d: Mapping[Any, Any]) -> Mapping[Any, Any]:
    return MappingProxyType({k: _deep_ro(v) if isinstance(v, Mapping) else v for k, v in d.items()})


#: the BX-G2 / BX-G4 / BX-G6 tenors in days (ACT/365F: τ = days / 365)
_TENOR_DAYS = (30, 91, 182, 365, 730)
#: BX-G8 lattice cases (S, K1, K2, T, r, q, σ): g_box.py §8 (three) and g_box2.py (three)
_CRR_CASES = ((100.0, 90.0, 110.0, 1.0, 0.05, 0.02, 0.2), (100.0, 80.0, 120.0, 1.0, 0.05, 0.0, 0.2),
              (100.0, 50.0, 150.0, 2.0, 0.05, 0.0, 0.25), (100.0, 95.0, 105.0, 0.25, 0.05, 0.0, 0.2),
              (100.0, 95.0, 105.0, 0.25, 0.05, 0.02, 0.2), (100.0, 95.0, 105.0, 1.0, 0.0, 0.0, 0.2))

_G = [
    Golden("BX-G1", {"D": 20.0, "tau": 0.5, "bid": 19.50, "ask": 19.52, "display": "simple_act360"}, {
        "borrow": 0.050635615968579795, "lend": 0.048585385138089174, "width": 0.002050230830490621,
        "borrow_simple_act360": 0.05057955742887253, "lend_simple_act360": 0.04850662474736138,
    }, "R-exact (HP-10; arch-checked)", ("HP-10",), "§8.2",
        "borrow = -2 ln .975 from the bid, lend = -2 ln .976 from the ask; ACT/360 simple over 182.5 days "
        "(tau .5 x 365) is the display conversion at the same DF; borrow >= lend whenever bid <= ask"),
    Golden("BX-G2", {"rate": 0.05, "from": "continuous", "days": _TENOR_DAYS,
                     "to": ("simple_act360", "simple_act365", "annual", "semiannual")}, {
        ("simple_act360", 30): 0.04941653977981703, ("simple_act360", 91): 0.049623724444695406,
        ("simple_act360", 182): 0.049934958856537696, ("simple_act360", 365): 0.05056875259005112,
        ("simple_act360", 730): 0.05186511028388102,
        ("simple_act365", 30): 0.05010288061009227, ("simple_act365", 91): 0.05031294283976062,
        ("simple_act365", 182): 0.05062849995176738, ("simple_act365", 365): 0.051271096376024054,
        ("simple_act365", 730): 0.052585459037823815,
        ("annual", 365): 0.051271096376024054, ("semiannual", 365): 0.05063024104885769,
    }, "R-exact (HP-10)", ("HP-10",), "§8.2",
        "annual and semiannual ('bey') are tenor-independent from a continuous rate (e^{r} - 1, "
        "2(e^{r/2} - 1)); gaps vs 5%: ACT/360 -5.835 bp (30 d), +5.688 bp (1 y), +18.651 bp (2 y); "
        "semiannual +6.302 bp. The T-bill money-market BEY under six months is not modelled"),
    Golden("BX-G3", {"rate": 0.05, "D": 20.0, "instants": "bx_g3_instants()"}, {
        "read_29d": 0.0017241379310344751, "read_31d": -0.0016129032258064557,
        "am_vs_pm": -0.00045138888888888177, "t_plus_1": -0.001666666666666661,
        "weekend_28_30": -0.003333333333333327, "weekend_calendar": -0.003703703703703709,
    }, "R-exact (HP-10) / Derived (AM / PM, cash-flow instants)", ("HP-10",), "§0.4, §8.2",
        "exact arithmetic r (tau_true / tau_read - 1): a 30-day box read with 29 / 31 days; PM-read box "
        "with an AM payoff (6.5 h); premium T+1 (29 d) read from the trade instant (30 d); the stylized "
        "2-day weekend case 28 vs 30 d; the calendar weekend instance 25 vs 27 d (Mon trade, Fri expiry, "
        "Tue premium, Mon payoff cash; documentation)"),
    Golden("BX-G4", {"S": 100.0, "K1": 90.0, "K2": 110.0, "tau": 0.5, "r": 0.045, "q": 0.015, "sigma": 0.2,
                     "half_spread": 0.05, "q_alt": 0.05, "days": _TENOR_DAYS}, {
        "C1": 12.703659626202324, "C2": 2.5923862137027456, "P1": 1.4484654916887543,
        "P2": 10.892216823055904, "mid": 19.555024743866728, "bid": 19.355024743866725,
        "ask": 19.75502474386673, "rate_borrow": 0.06556042220547234, "rate_lend": 0.02464879430901519,
        "mid_q5": 19.55502474386676,
        ("mid", 30): 19.926164027409143, ("mid", 91): 19.776870443906155, ("mid", 182): 19.556230227752465,
        ("mid", 365): 19.119949636662007, ("mid", 730): 18.278623705424568,
        "rate_abs_err_measured": 4.9e-17,
    }, "R-exact", ("HP-10",), "§8.2",
        "mid = 20 e^{-0.0225}; |r_box - r| <= 1e-13 at tenors >= 30 d (shorter tenors: the four-leg "
        "cancellation, atol 1e-13 + 8 eps max(leg)/(D tau)); q 5% moves the mid by 3.2e-14 (q- and "
        "sigma-independent); bid / ask from four legs x half-spread .05"),
    Golden("BX-G5", {"D": 20.0, "tau": 0.5, "B": (20.05, 20.0, 19.999), "r_neg": -0.005}, {
        "r_20.05": -0.004993760397174292, "r_20": 0.0, "r_19.999": 0.0001000025000835475,
        "B_at_-0.005": 20.050062552115904,
    }, "R-exact (HP-29)", ("HP-29",), "§8.2",
        "B >= D gives a finite non-positive rate: flagged nonpositive_rate, kept unless "
        "positive_rate_regime; B = D gives exactly 0"),
    Golden("BX-G6", {"D": 25.0, "days": _TENOR_DAYS, "zeros": (0.0430, 0.0440, 0.0445, 0.0435, 0.0410),
                     "query_days": 120, "forward_days": (91, 182)}, {
        "box_mids": (24.911799788073218, 24.727252163014924, 24.45138312308723, 23.935813852274173,
                     23.03179896740872),
        "zero_120d": 0.04424166666666667, "forward_91_182": 0.04500000000000007,
        "round_trip_abs_err_measured": 4.2e-16,
    }, "R-exact", ("HP-10",), "§0.3 BX8, §8.2",
        "pillars DF = B/D at tau = days/365 with the implicit (0, 1); log-linear DF between pillars; the "
        "91 -> 182 d forward of a log-linear curve is (z2 t2 - z1 t1)/(t2 - t1) = 0.045 exactly in "
        "real arithmetic"),
    Golden("BX-G7", {"curve_simple_act360": 0.0430, "days": 91, "box_continuous": 0.0440}, {
        "curve_continuous": 0.04336198648254776, "delta": 0.0006380135174522406,
        "naive_delta": 0.0010000000000000009,
    }, "R-exact (HP-10; arch-checked)", ("HP-10", "HP-15"), "§8.2",
        "Delta = r_box - zero(91 d) on one basis: +6.3801 bp; the naive mixed-basis difference (+10 bp) is "
        "a negative control. HP-15: the sign and size of box minus OIS / SOFR are never test targets"),
    Golden("BX-G8", {"cases": _CRR_CASES, "steps": 4000}, {
        _CRR_CASES[0]: {"american": 19.725779245563405, "european": 19.02458849000798,
                        "rate_bias": -0.036194097876125764},
        _CRR_CASES[1]: {"american": 40.754063831325624, "european": 38.049176980024406,
                        "rate_bias": -0.06867610652273737},
        _CRR_CASES[2]: {"american": 100.37806328398284, "european": 90.48374180362464,
                        "rate_bias": -0.05188675210450082},
        _CRR_CASES[3]: {"american": 10.087502963276343, "european": 9.875778004935071,
                        "rate_bias": -0.08484893743694635},
        _CRR_CASES[4]: {"american": 9.99756262352664, "european": 9.875778004935066,
                        "rate_bias": -0.04902493057526444},
        _CRR_CASES[5]: {"american": 9.999999999998014, "european": 9.999999999997762,
                        "rate_bias": 1.9861889910546022e-13},
    }, "Derived (HP-10 clarification)", ("HP-10", "HP-29"), "§0.3 BX1, §0.4, §8.2",
        "American legs bias the rate by -362 to -849 bp at r 5% (the 'rate' of an American box is not a "
        "discount rate); K 95/105, T .25, q 0 prices the box above D = 10 at a positive rate (HP-29's "
        "B >= D flag fires as a style artifact); r = q = 0 has no early-exercise premium; the European "
        "lattice box is D e^{-rT} to rounding (lattice parity)"),
    Golden("BX-G9", {"D": 20.0, "r": 0.045, "half_spread": 0.05, "n_legs": 4, "days": (30, 91, 365)}, {
        30: 0.24424320187883572, 91: 0.08112761347759405, 365: 0.020921320272794055,
    }, "Derived", ("HP-10",), "§8.2",
        "rate widths 2442.4 / 811.3 / 209.2 bp: every leg-combined point is flagged wide at the default "
        "threshold .005"),
    Golden("BX-G10", {"K1": 90.0, "K2": 110.0, "S_T": "linspace(0, 400, 400001)"}, {
        "max_abs_err_measured": 7.105427357601002e-15,
    }, "Derived", ("HP-10",), "§8.2", "payoff identity (S-K1)+ - (S-K2)+ - (K1-S)+ + (K2-S)+ = D on the grid"),
]

#: contract Appendix A golden index for this domain
GOLDENS: Mapping[str, Golden] = MappingProxyType({g.id: g for g in _G})
del _G
