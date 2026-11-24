"""Discounting, rate conventions, integrated variance and discrete dividends (the curve layer).

Purpose
    Replace the scalar ``exp(-r tau)`` / ``sigma^2 tau`` seams with explicit objects that every pricer,
    bounds check and data adapter can share: ``DiscountCurve`` (P(tau)), rate-convention converters,
    ``VarianceSpec`` (T_eff = integral of the variance rate) and ``DividendSchedule`` (cash dividends).

DiscountCurve (catalog ME.C01, HP.C13)
    * ``DiscountCurve.flat(r)``: P(tau) = exp(-r tau) computed directly (bit-for-bit the closed form).
    * ``DiscountCurve.from_discount_factors(times, dfs)`` / ``from_zero_rates(times, rates,
      convention=...)``: pillars 0 < t_1 < ... < t_n with P(0) = 1 implicit. Interpolation is
      LOG-LINEAR in P (piecewise-constant instantaneous forward):
          ln P(t) = ln P_k + (t - t_k)/(t_{k+1} - t_k) * (ln P_{k+1} - ln P_k),   t_k <= t <= t_{k+1}
      so on [0, t_1] the zero rate equals z_1. Extrapolation past t_n (documented choice):
          "flat_forward" (default): ln P(t) = ln P_n - f_n (t - t_n), f_n = last segment's forward;
          "flat_zero":              ln P(t) = -z_n t, z_n = -ln P_n / t_n.
    * ``df(t)`` = P(t); ``zero(t)`` = -ln P(t) / t (continuous, ACT/365F; t = 0 returns the short-rate
      limit f(0)); ``instantaneous_forward(t)`` = -d ln P / dt (right-continuous at pillars);
      ``fwd_df(t, T)`` = P(T)/P(t) (T >= t); ``forward_rate(t, T, convention)`` = the rate in
      ``convention`` that discounts P(t, T) over T - t (T == t returns the instantaneous forward,
      the common tau -> 0 limit of every convention).
    * Negative rates are valid: a pillar set with an increasing segment of P (negative forward), or
      a negative flat rate, emits ``NegativeForwardWarning`` (never raises) and lists the segments in
      ``negative_forward_segments``; ``(t_n, inf)`` is listed when the extrapolated forward past the
      last pillar (f_n for "flat_forward", z_n for "flat_zero") is negative. (Merton 1973 Eq. 9 - P strictly decreasing - holds only under
      positive rates.)

Rate conventions (catalog HP.C13; ERRATA HP-10), tau in ACT/365F years
    continuous:     P = exp(-r tau)
    simple_act360:  P = 1 / (1 + r tau 365/360)   (money market; accrual = actual days / 360)
    simple_act365:  P = 1 / (1 + r tau)
    annual:         P = (1 + r)^(-tau)
    semiannual:     P = (1 + r/2)^(-2 tau)        (alias "bey": the Treasury CMT bond-equivalent basis)
    ``rate_to_df``, ``df_to_rate``, ``convert_rate`` (computed in log space with log1p/expm1 so
    round trips are exact to rounding). At 5% continuous, ACT/360 simple is -5.8bp (30d), +5.7bp (1y),
    +18.7bp (2y) away and BEY +6.3bp: compare rates only after converting them to one basis.

VarianceSpec (catalog ME.C02; Merton 1973 Eq. 38; ERRATA ME-23)
    T_eff(tau) = integral_0^tau V^2(s) ds >= 0, the variance of log(S/P) to expiry (ME-23), with
      flat:       T_eff = sigma^2 tau
      piecewise:  sigma_i on (t_{i-1}, t_i] (t_0 = 0), closed-form sum; past the last knot the last
                  sigma continues
      callable:   V^2(s) integrated by ``scipy.integrate.quad`` (epsabs 1e-13, epsrel 1e-12, limit
                  200, optional ``points`` for kinks); ``with_bond_vol(sigma, delta, rho)`` builds the
                  stochastic-rate case V^2(s) = sigma^2 + delta(s)^2 - 2 rho sigma delta(s), delta(s)
                  the vol of a discount bond with s years to maturity. V^2 >= 0 is checked, not
                  assumed: V^2 is sampled at the midpoints of 256 equal intervals of [0, tau]
                  (plus the ``points``) and at every node quad evaluates; any V^2(s) < -max(1e-14,
                  1e-12 max|V^2|) raises ValueError, even when the integral is >= 0 (ERRATA ME-23:
                  T_eff is a variance). ``sigma_equivalent(0)`` refuses V^2(0) < -1e-14 likewise.
      total:      T_eff given directly (optionally pinned to its tau)
    ``sigma_equivalent(tau)`` = sqrt(T_eff / tau) (the flat sigma with the same total variance; at
    tau = 0 the tau -> 0+ limit: sigma, the first piecewise sigma, sqrt(V^2(0)); NaN for "total").

DividendSchedule (catalog ME.C19, data type only; escrowed-dividend lattice + exercise router: Phase 5)
    Cash dividends D_i with ex-times t_i (optionally paid at pay_times >= t_i):
      PV(tau)              = sum_{0 < t_i <= tau} D_i P(pay_i)    (an ex-date at expiry counts)
      escrowed spot        S~ = S - PV(tau)
      equivalent yield     q  = -ln(S~/S) / tau, so S e^{-q tau} = S~ (0 when no dividend is in (0, tau]).

Units
    times / tau in ACT/365F years; rates as annual decimals in the stated convention; variance in
    decimal^2; dividends in currency per share.

Input policy
    ValueError for: unsorted, duplicate, non-positive or non-finite pillar / knot / ex times;
    non-positive discount factors; negative sigma, T_eff, dividend amounts or query times; +/-inf
    anywhere; None; T > t violated in forward queries. NaN marks a missing value and propagates (a NaN
    pillar DF poisons only the segments that touch it). Outputs follow the R1 shape rule (Python
    float for all-scalar input, float64 ndarray otherwise).

Sources: Phase 2 interface contract §7; IMPLEMENTATION_PLAN.md §2.2 (``core/curves.py``), §3 card
    ``core.curves``; specs/COMPONENT_CATALOG.md ME.C01, ME.C02, ME.C19, HP.C13;
    SPEC_MERTON_1973_RATIONAL_OPTION_PRICING §3.1 (P(tau), Eq. 9), §3.5 (Eq. 36-38, T = integral V^2),
    §3.11 (quad tolerance), §6.1; SPEC_heston_pq_box_rates §3.7; docs/conventions.md §1; ERRATA HP-10
    (convention gaps), ME-23 (V^2 with bond vol; T_eff is the variance of log(S/P)), GV-15 (total
    variance matching); Phase 2 substrate review m7 (extrapolated negative-forward region), m8
    (V^2 < 0 detected on a sub-interval).

Limitations
    * One curve per object (scalar flat rate); no multi-curve / funding-spread machinery, no
      business-day adjusted pillars (convert dates with ``dlab.core.daycount`` first).
    * Log-linear DF interpolation gives a step-function forward curve (not smooth); no monotone-convex
      or spline option.
    * The "bey" alias is semiannual compounding on ACT/365F (coupon-bond basis); the T-bill
      money-market BEY formula for maturities under six months is not implemented.
    * ``VarianceSpec`` callables are integrated per cell in a Python loop (fine for chains, slow
      for 1e6 cells); a callable that quad cannot integrate to tolerance returns NaN with a
      ``VarianceIntegrationWarning``.
    * The V^2 >= 0 check is a sampling check (256 extra samples per cell on top of quad's own
      nodes, which are checked as they are evaluated): a negative excursion narrower than the
      grid spacing (tau / 256) that quad's nodes also miss goes undetected; pass its location in
      ``points`` to have it sampled.
    * ``DividendSchedule`` is a data type: no dividend forecasting, no proportional dividends. The
      escrowed-dividend lattice and the exercise router validated against it (ME.C19) are Phase 5
      (IMPLEMENTATION_PLAN Phase 5 ``exercise`` router); Phase 3 attribution uses a continuous q,
      and discrete ex-date attribution waits for a dividend source (Phase 3 contract §13).
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Callable

import numpy as np
from scipy.integrate import quad

from .._util.arrays import as_float_array, to_output
from .._util.validate import check_finite_or_nan

__all__ = [
    "NegativeForwardWarning", "VarianceIntegrationWarning", "RATE_CONVENTIONS", "EXTRAPOLATIONS",
    "rate_to_df", "df_to_rate", "convert_rate", "DiscountCurve", "VarianceSpec", "DividendSchedule",
]


class NegativeForwardWarning(UserWarning):
    """A discount curve has an increasing segment (negative forward rate); valid, but flagged."""


class VarianceIntegrationWarning(UserWarning):
    """``scipy.integrate.quad`` did not reach tolerance for a callable variance rate (cell -> NaN)."""


RATE_CONVENTIONS = ("continuous", "simple_act360", "simple_act365", "annual", "semiannual")
_CONVENTION_ALIASES = {"bey": "semiannual"}
EXTRAPOLATIONS = ("flat_forward", "flat_zero")

_QUAD_EPSABS = 1e-13
_QUAD_EPSREL = 1e-12
_QUAD_LIMIT = 200
#: V^2 >= 0 check for callables: interval midpoints sampled on [0, tau] besides quad's nodes
_NEG_GRID = 256
#: ... with a rounding tolerance: V^2 < -max(_NEG_ATOL, _NEG_RTOL x max |V^2| seen) raises
#: (1e-14 decimal^2 per year is a variance rate of (1e-7)^2: rounding, not a model)
_NEG_ATOL = 1e-14
_NEG_RTOL = 1e-12


# --------------------------------------------------------------------------------------------- #
# shared validation
# --------------------------------------------------------------------------------------------- #
def _num(x: Any, name: str) -> np.ndarray:
    a = as_float_array(x, name)
    check_finite_or_nan(**{name: a})
    return a


def _nonneg(x: Any, name: str, what: str | None = None) -> np.ndarray:
    a = _num(x, name)
    with np.errstate(invalid="ignore"):
        if np.any(a < 0):
            raise ValueError(f"{what or name} must be >= 0")
    return a


def _out(a: np.ndarray) -> Any:
    a = np.asarray(a, dtype=np.float64)
    return to_output(a, a.ndim == 0)


def _grid(x: Any, name: str) -> np.ndarray:
    """Validate a 1-d strictly increasing grid of times > 0 (curve pillars, variance knots, ex-dates)."""
    t = as_float_array(x, name)
    if t.ndim != 1:
        raise ValueError(f"{name} must be a 1-d sequence, got shape {t.shape}")
    if np.any(np.isinf(t)):
        raise ValueError(f"{name} must be finite (+/-inf is not a valid time)")
    if np.any(np.isnan(t)):
        raise ValueError(f"{name} must not contain NaN (a missing time cannot be ordered)")
    if np.any(t <= 0):
        raise ValueError(f"{name} must be > 0 (time 0 is implicit)")
    d = np.diff(t)
    if np.any(d == 0):
        i = int(np.flatnonzero(d == 0)[0])
        raise ValueError(f"{name} has a duplicate entry {t[i]!r}")
    if np.any(d < 0):
        raise ValueError(f"{name} must be strictly increasing (sort them)")
    return t


def _readonly(a: np.ndarray) -> np.ndarray:
    a = np.array(a, dtype=np.float64)
    a.setflags(write=False)
    return a


def _conv(convention: str) -> str:
    c = _CONVENTION_ALIASES.get(convention, convention) if isinstance(convention, str) else None
    if c not in RATE_CONVENTIONS:
        raise ValueError(f"convention must be one of {RATE_CONVENTIONS} (or 'bey'), got {convention!r}")
    return c


# --------------------------------------------------------------------------------------------- #
# rate conventions (HP.C13)
# --------------------------------------------------------------------------------------------- #
def _rate_to_logdf(r: np.ndarray, tau: np.ndarray, conv: str) -> np.ndarray:
    with np.errstate(invalid="ignore"):
        if conv == "continuous":
            return -r * tau
        if conv in ("simple_act360", "simple_act365"):
            acc = tau * (365.0 / 360.0) if conv == "simple_act360" else tau
            x = r * acc
            if np.any(1.0 + x <= 0):
                raise ValueError(f"1 + r*accrual must be > 0 for {conv} (rate too negative for the tenor)")
            return -np.log1p(x)
        if conv == "annual":
            if np.any(1.0 + r <= 0):
                raise ValueError("1 + r must be > 0 for annual compounding")
            return -tau * np.log1p(r)
        if np.any(1.0 + r / 2.0 <= 0):
            raise ValueError("1 + r/2 must be > 0 for semiannual compounding")
        return -2.0 * tau * np.log1p(r / 2.0)


def _logdf_to_rate(L: np.ndarray, tau: np.ndarray, conv: str) -> np.ndarray:
    """Inverse of ``_rate_to_logdf``; ``tau`` must be > 0 (callers guarantee it)."""
    with np.errstate(invalid="ignore"):
        if conv == "continuous":
            return -L / tau
        if conv == "simple_act360":
            return np.expm1(-L) / (tau * (365.0 / 360.0))
        if conv == "simple_act365":
            return np.expm1(-L) / tau
        if conv == "annual":
            return np.expm1(-L / tau)
        return 2.0 * np.expm1(-L / (2.0 * tau))


def _tau(tau: Any, *, positive: bool) -> np.ndarray:
    t = _num(tau, "tau")
    with np.errstate(invalid="ignore"):
        if positive and np.any(t <= 0):
            raise ValueError("tau > 0 is required to infer a rate from a discount factor")
        if np.any(t < 0):
            raise ValueError("tau must be >= 0")
    return t


def rate_to_df(rate: Any, tau: Any, convention: str = "continuous") -> Any:
    """Discount factor for ``rate`` quoted in ``convention`` over ``tau`` ACT/365F years (tau >= 0)."""
    c = _conv(convention)
    r = _num(rate, "rate")
    t = _tau(tau, positive=False)
    return _out(np.exp(_rate_to_logdf(r, t, c)))


def df_to_rate(df: Any, tau: Any, convention: str = "continuous") -> Any:
    """Rate in ``convention`` implied by discount factor ``df`` over ``tau`` > 0 ACT/365F years."""
    c = _conv(convention)
    p = _num(df, "df")
    with np.errstate(invalid="ignore"):
        if np.any(p <= 0):
            raise ValueError("df must be > 0")
    t = _tau(tau, positive=True)
    return _out(_logdf_to_rate(np.log(p), t, c))


def convert_rate(rate: Any, tau: Any, from_convention: str, to_convention: str) -> Any:
    """Re-quote ``rate`` from one convention to another at the same discount factor over ``tau`` > 0."""
    a, b = _conv(from_convention), _conv(to_convention)
    r = _num(rate, "rate")
    t = _tau(tau, positive=True)
    if a == b:
        return _out(np.broadcast_arrays(r, t)[0] + 0.0)
    return _out(_logdf_to_rate(_rate_to_logdf(r, t, a), t, b))


# --------------------------------------------------------------------------------------------- #
# DiscountCurve (ME.C01 / HP.C13)
# --------------------------------------------------------------------------------------------- #
def _query_times(t: Any, name: str = "t") -> np.ndarray:
    a = _num(t, name)
    with np.errstate(invalid="ignore"):
        if np.any(a < 0):
            raise ValueError(f"{name} must be >= 0 (times are measured from the curve date)")
    return a


class DiscountCurve:
    """P(tau): flat, or log-linear in the discount factor between pillars (see module docstring)."""

    __slots__ = ("_kind", "_rate", "_times", "_dfs", "_x", "_y", "_ext", "_fwd", "_neg")

    def __init__(self, times: Any, dfs: Any, *, extrapolation: str = "flat_forward") -> None:
        if extrapolation not in EXTRAPOLATIONS:
            raise ValueError(f"extrapolation must be one of {EXTRAPOLATIONS}, got {extrapolation!r}")
        t = as_float_array(times, "times")
        p = as_float_array(dfs, "dfs")
        if t.ndim != 1 or p.ndim != 1:
            raise ValueError("pillar times and dfs must be 1-d sequences")
        if t.size == 0:
            raise ValueError("a pillar curve needs at least one pillar (use DiscountCurve.flat for a "
                             "flat rate)")
        if t.shape != p.shape:
            raise ValueError(f"pillar times and dfs must have the same length, got {t.size} and {p.size}")
        t = _grid(t, "pillar times")
        check_finite_or_nan(dfs=p)
        with np.errstate(invalid="ignore"):
            if np.any(p <= 0):
                raise ValueError("discount factors must be > 0")
        x = np.r_[0.0, t]
        y = np.r_[0.0, np.log(p)]
        seg = -np.diff(y) / np.diff(x)
        if extrapolation == "flat_forward":
            f_ext = seg[-1]
        else:
            f_ext = -y[-1] / x[-1]
        self._set(kind="pillars", rate=None, times=_readonly(t), dfs=_readonly(p), x=x, y=y,
                  ext=extrapolation, fwd=np.r_[seg, f_ext])
        with np.errstate(invalid="ignore"):
            up = np.diff(y) > 0
        neg = tuple((float(x[i]), float(x[i + 1])) for i in np.flatnonzero(up))
        if f_ext < 0:                       # the extrapolated forward past t_n is f_ext (both modes)
            neg += ((float(x[-1]), math.inf),)
        object.__setattr__(self, "_neg", neg)
        if neg:
            warnings.warn(f"discount curve is increasing (negative forward rate) on segment(s) {neg}; "
                          "negative rates are allowed - check the input if unintended",
                          NegativeForwardWarning, stacklevel=3)

    def _set(self, **kw: Any) -> None:
        for k, v in kw.items():
            object.__setattr__(self, "_" + k, v)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("DiscountCurve is immutable")

    # ---- constructors ----------------------------------------------------------------------- #
    @classmethod
    def flat(cls, rate: Any) -> "DiscountCurve":
        """Flat continuously compounded curve: P(tau) = exp(-rate * tau) exactly."""
        r = as_float_array(rate, "rate")
        if r.ndim != 0:
            raise ValueError("DiscountCurve.flat takes one scalar rate (one curve per object)")
        check_finite_or_nan(rate=r)
        self = object.__new__(cls)
        rv = float(r)
        self._set(kind="flat", rate=rv, times=_readonly(np.empty(0)), dfs=_readonly(np.empty(0)),
                  x=None, y=None, ext="flat", fwd=None)
        neg = ((0.0, math.inf),) if rv < 0 else ()
        object.__setattr__(self, "_neg", neg)
        if neg:
            warnings.warn(f"flat rate {rv!r} < 0: the discount factor increases with tau (negative rates "
                          "are allowed)", NegativeForwardWarning, stacklevel=2)
        return self

    @classmethod
    def from_discount_factors(cls, times: Any, dfs: Any, *,
                              extrapolation: str = "flat_forward") -> "DiscountCurve":
        """Pillar curve from discount factors P_i at times t_i > 0 (strictly increasing)."""
        return cls(times, dfs, extrapolation=extrapolation)

    @classmethod
    def from_zero_rates(cls, times: Any, rates: Any, *, convention: str = "continuous",
                        extrapolation: str = "flat_forward") -> "DiscountCurve":
        """Pillar curve from zero rates quoted in ``convention`` (default continuous ACT/365F)."""
        c = _conv(convention)
        t = as_float_array(times, "times")
        z = as_float_array(rates, "rates")
        if t.ndim != 1 or z.ndim != 1 or t.shape != z.shape:
            raise ValueError("pillar times and rates must be 1-d sequences of the same length")
        t = _grid(t, "pillar times") if t.size else t
        check_finite_or_nan(rates=z)
        return cls(t, np.exp(_rate_to_logdf(z, t, c)), extrapolation=extrapolation)

    # ---- properties --------------------------------------------------------------------------- #
    @property
    def kind(self) -> str:
        """"flat" or "pillars"."""
        return self._kind

    @property
    def rate(self) -> float | None:
        """The flat continuous rate (None for a pillar curve)."""
        return self._rate

    @property
    def times(self) -> np.ndarray:
        """Pillar times (read-only; empty for a flat curve)."""
        return self._times

    @property
    def dfs(self) -> np.ndarray:
        """Pillar discount factors (read-only; empty for a flat curve)."""
        return self._dfs

    @property
    def extrapolation(self) -> str:
        """"flat_forward", "flat_zero", or "flat" for a flat curve."""
        return self._ext

    @property
    def negative_forward_segments(self) -> tuple[tuple[float, float], ...]:
        """(start, end) of every segment where P increases (negative forward); () if none."""
        return self._neg

    def __repr__(self) -> str:
        if self._kind == "flat":
            return f"DiscountCurve.flat({self._rate!r})"
        return (f"DiscountCurve(times={self._times.tolist()}, dfs={self._dfs.tolist()}, "
                f"extrapolation={self._ext!r})")

    # ---- core math ---------------------------------------------------------------------------- #
    def _logdf(self, t: np.ndarray) -> np.ndarray:
        if self._kind == "flat":
            return -self._rate * t
        x, y = self._x, self._y
        inside = np.interp(t, x, y)
        with np.errstate(invalid="ignore"):
            beyond = t > x[-1]
        if self._ext == "flat_forward":
            ext = y[-1] - self._fwd[-1] * (t - x[-1])
        else:
            ext = (y[-1] / x[-1]) * t
        return np.where(np.isnan(t), np.nan, np.where(beyond, ext, inside))

    def _inst_fwd(self, t: np.ndarray) -> np.ndarray:
        if self._kind == "flat":
            return np.where(np.isnan(t), np.nan, np.full(t.shape, self._rate))
        idx = np.searchsorted(self._x, np.where(np.isnan(t), 0.0, t), side="right") - 1
        idx = np.clip(idx, 0, self._fwd.size - 1)
        return np.where(np.isnan(t), np.nan, self._fwd[idx])

    # ---- public queries ----------------------------------------------------------------------- #
    def df(self, t: Any) -> Any:
        """Discount factor P(t) for t >= 0 years (P(0) = 1)."""
        tt = _query_times(t)
        if self._kind == "flat":
            return _out(np.exp(-self._rate * tt))
        return _out(np.exp(self._logdf(tt)))

    __call__ = df

    def zero(self, t: Any) -> Any:
        """Continuously compounded ACT/365F zero rate -ln P(t)/t; t = 0 gives the short rate f(0)."""
        tt = _query_times(t)
        if self._kind == "flat":
            return _out(self._inst_fwd(tt))
        with np.errstate(invalid="ignore", divide="ignore"):
            z = -self._logdf(tt) / np.where(tt > 0, tt, 1.0)
        return _out(np.where(tt == 0, self._inst_fwd(np.zeros_like(tt)), z))

    def instantaneous_forward(self, t: Any) -> Any:
        """f(t) = -d ln P / dt (piecewise constant; right-continuous at pillars)."""
        return _out(self._inst_fwd(_query_times(t)))

    def _pair(self, t: Any, T: Any) -> tuple[np.ndarray, np.ndarray]:
        a = _query_times(t, "t")
        b = _query_times(T, "T")
        a, b = np.broadcast_arrays(a, b)
        with np.errstate(invalid="ignore"):
            if np.any(b < a):
                raise ValueError("forward period needs T >= t")
        return a, b

    def fwd_df(self, t: Any, T: Any) -> Any:
        """Forward discount factor P(t, T) = P(T) / P(t), T >= t."""
        a, b = self._pair(t, T)
        if self._kind == "flat":
            return _out(np.exp(-self._rate * (b - a)))
        return _out(np.exp(self._logdf(b) - self._logdf(a)))

    def forward_rate(self, t: Any, T: Any, convention: str = "continuous") -> Any:
        """Forward rate for [t, T] quoted in ``convention`` (T == t: instantaneous forward f(t))."""
        c = _conv(convention)
        a, b = self._pair(t, T)
        gap = b - a
        with np.errstate(invalid="ignore"):
            pos = gap > 0
        L = self._logdf(b) - self._logdf(a)
        r = _logdf_to_rate(L, np.where(pos, gap, 1.0), c)
        out = np.where(pos, r, self._inst_fwd(a))
        return _out(np.where(np.isnan(gap), np.nan, out))


def _as_curve(curve: Any) -> DiscountCurve:
    if isinstance(curve, DiscountCurve):
        return curve
    if isinstance(curve, (bool, str)) or np.ndim(curve) != 0:
        raise ValueError("curve must be a DiscountCurve or a scalar continuously compounded rate, got "
                         f"{curve!r}")
    try:
        return DiscountCurve.flat(curve)
    except ValueError as exc:
        raise ValueError(f"curve must be a DiscountCurve or a scalar continuously compounded rate: "
                         f"{exc}") from None


# --------------------------------------------------------------------------------------------- #
# VarianceSpec (ME.C02)
# --------------------------------------------------------------------------------------------- #
class VarianceSpec:
    """Integrated variance T_eff(tau) = int_0^tau V^2(s) ds (flat | piecewise | callable | total)."""

    __slots__ = ("_kind", "_sigma", "_knots", "_sigmas", "_cum", "_fn", "_points", "_quad",
                 "_teff", "_tau")

    def __init__(self) -> None:  # use the classmethod constructors
        raise TypeError("use VarianceSpec.flat / piecewise / from_callable / with_bond_vol / from_total")

    @classmethod
    def _new(cls, **kw: Any) -> "VarianceSpec":
        self = object.__new__(cls)
        for k in cls.__slots__:
            object.__setattr__(self, k, kw.get(k[1:]))
        return self

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("VarianceSpec is immutable")

    # ---- constructors ----------------------------------------------------------------------- #
    @classmethod
    def flat(cls, sigma: Any) -> "VarianceSpec":
        """Constant volatility: T_eff = sigma^2 tau (sigma scalar or array, broadcast with tau)."""
        s = _nonneg(sigma, "sigma")
        return cls._new(kind="flat", sigma=_readonly(s))

    @classmethod
    def piecewise(cls, times: Any, sigmas: Any) -> "VarianceSpec":
        """sigma_i on (t_{i-1}, t_i] with t_0 = 0; the last sigma continues past the last knot."""
        t = as_float_array(times, "knot times")
        s = as_float_array(sigmas, "sigmas")
        if t.ndim != 1 or s.ndim != 1 or t.size == 0:
            raise ValueError("knot times and sigmas must be non-empty 1-d sequences")
        if t.shape != s.shape:
            raise ValueError(f"knot times and sigmas must have the same length, got {t.size} and {s.size}")
        t = _grid(t, "knot times")
        s = _nonneg(s, "sigmas", "piecewise sigma")
        x = np.r_[0.0, t]
        cum = np.r_[0.0, np.cumsum(s * s * np.diff(x))]
        return cls._new(kind="piecewise", knots=_readonly(x), sigmas=_readonly(s), cum=_readonly(cum))

    @classmethod
    def from_callable(cls, v2: Callable[[float], float], *, points: Any = None,
                      epsabs: float = _QUAD_EPSABS, epsrel: float = _QUAD_EPSREL,
                      limit: int = _QUAD_LIMIT) -> "VarianceSpec":
        """Variance rate V^2(s) (decimal^2 per year) integrated with ``scipy.integrate.quad``.

        ``points``: interior kinks / jumps of V^2 passed to quad (those inside (0, tau) are used;
        they are also sampled by the V^2 >= 0 check). A V^2 that is negative anywhere it is sampled
        on [0, tau] raises ValueError at query time (module docstring), even if its integral is >= 0.
        """
        if not callable(v2):
            raise ValueError(f"v2 must be callable V^2(s) -> float, got {v2!r}")
        pts = None if points is None else _readonly(np.sort(_nonneg(points, "points").ravel()))
        if not (epsabs > 0 and epsrel > 0 and int(limit) >= 1):
            raise ValueError("quad tolerances must be > 0 and limit >= 1")
        return cls._new(kind="callable", fn=v2, points=pts,
                        quad=(float(epsabs), float(epsrel), int(limit)))

    @classmethod
    def with_bond_vol(cls, sigma: float, delta: Callable[[float], float], rho: float,
                      **quad_kw: Any) -> "VarianceSpec":
        """Merton (1973) Eq. 38 stochastic-rate case: V^2(s) = sigma^2 + delta(s)^2 - 2 rho sigma delta(s).

        ``sigma`` constant stock vol; ``delta(s)`` vol of a discount bond with s years to maturity
        (delta(0) = 0); ``rho`` stock/bond correlation in [-1, 1] (ERRATA ME-23).
        """
        s = _nonneg(sigma, "sigma")
        if s.ndim != 0:
            raise ValueError("with_bond_vol takes a scalar sigma")
        r = _num(rho, "rho")
        if r.ndim != 0 or not (-1.0 <= float(r) <= 1.0):
            raise ValueError(f"rho must be a scalar in [-1, 1], got {rho!r}")
        if not callable(delta):
            raise ValueError("delta must be callable delta(s) -> bond volatility")
        sv, rv = float(s), float(r)

        def v2(u: float) -> float:
            d = float(delta(u))
            return sv * sv + d * d - 2.0 * rv * sv * d

        return cls.from_callable(v2, **quad_kw)

    @classmethod
    def from_total(cls, T_eff: Any, tau: Any = None) -> "VarianceSpec":
        """T_eff given directly. With ``tau`` it is pinned to that expiry (queries at another tau raise)."""
        v = _nonneg(T_eff, "T_eff")
        t = None
        if tau is not None:
            t = _nonneg(tau, "tau")
            vb, tb = np.broadcast_arrays(v, t)
            if np.any((tb == 0) & (vb > 0)):
                raise ValueError("T_eff > 0 at tau = 0 is inconsistent")
            t = _readonly(t)
        return cls._new(kind="total", teff=_readonly(v), tau=t)

    # ---- properties --------------------------------------------------------------------------- #
    @property
    def kind(self) -> str:
        """"flat", "piecewise", "callable" or "total"."""
        return self._kind

    def __repr__(self) -> str:
        detail = {"flat": lambda: f"sigma={self._sigma.tolist()}",
                  "piecewise": lambda: f"knots={self._knots[1:].tolist()}, sigmas={self._sigmas.tolist()}",
                  "callable": lambda: f"v2={self._fn!r}",
                  "total": lambda: f"T_eff={self._teff.tolist()}, tau="
                                   f"{None if self._tau is None else self._tau.tolist()}"}[self._kind]()
        return f"VarianceSpec({self._kind}: {detail})"

    # ---- math --------------------------------------------------------------------------------- #
    def _negative_rate(self, s: float, value: float) -> ValueError:
        return ValueError(f"variance rate V^2(s) must be >= 0, got V^2({s!r}) = {value!r} (a "
                          "negative variance rate is refused even when its integral is >= 0)")

    def _quad_one(self, t: float) -> float:
        if math.isnan(t):
            return math.nan
        if t == 0.0:
            return 0.0
        epsabs, epsrel, limit = self._quad
        pts = None
        if self._points is not None:
            inner = self._points[(self._points > 0) & (self._points < t)]
            pts = inner.tolist() if inner.size else None
        seen = [math.inf, math.nan, 0.0]          # min V^2, where, max |V^2| (grid + quad nodes)

        def fn(u: float) -> float:
            v = self._fn(u)
            fv = float(v)
            if fv < seen[0]:
                seen[0], seen[1] = fv, u
            if abs(fv) > seen[2]:
                seen[2] = abs(fv)
            return v

        # V^2 >= 0 check, part 1: the midpoints of _NEG_GRID equal intervals of [0, t] (interior
        # points only, like quad's nodes: an integrable singularity at 0 is never evaluated) and
        # the kinks
        grid = (t * (np.arange(_NEG_GRID) + 0.5) / _NEG_GRID).tolist() + (pts or [])
        for u in grid:
            fn(u)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = quad(fn, 0.0, t, points=pts, epsabs=epsabs, epsrel=epsrel, limit=limit,
                       full_output=1)
        # part 2: every node quad evaluated. Rounding-level negatives (e.g. sigma^2 + delta^2
        # - 2 sigma delta at rho = 1) are not flagged.
        if seen[0] < -max(_NEG_ATOL, _NEG_RTOL * seen[2]):
            raise self._negative_rate(seen[1], seen[0])
        y, err = float(res[0]), float(res[1])
        failed = len(res) > 3 or any(issubclass(w.category, Warning) for w in caught) \
            or not math.isfinite(y) or err > max(epsabs, epsrel * abs(y)) * 10.0
        if failed:
            msg = res[3] if len(res) > 3 else (str(caught[0].message) if caught else "non-finite result")
            warnings.warn(f"quad did not integrate V^2 on [0, {t!r}] to tolerance ({msg!s:.120}); "
                          "returning NaN", VarianceIntegrationWarning, stacklevel=4)
            return math.nan
        if y < -max(err, epsabs):
            raise ValueError(f"negative integrated variance {y!r} on [0, {t!r}]: V^2(s) must be >= 0")
        return max(y, 0.0)

    def _total(self, t: np.ndarray) -> np.ndarray:
        if self._kind == "flat":
            return self._sigma * self._sigma * t
        if self._kind == "piecewise":
            x, s, cum = self._knots, self._sigmas, self._cum
            j = np.clip(np.searchsorted(x, np.where(np.isnan(t), 0.0, t), side="right") - 1,
                        0, s.size - 1)
            return np.where(np.isnan(t), np.nan, cum[j] + s[j] * s[j] * (t - x[j]))
        flat = [self._quad_one(float(v)) for v in t.ravel()]
        return np.asarray(flat, dtype=np.float64).reshape(t.shape)

    def total_variance(self, tau: Any = None) -> Any:
        """T_eff(tau) = int_0^tau V^2(s) ds (decimal^2), tau >= 0 years.

        For a "total" spec ``tau`` may be omitted (returns T_eff); if the spec is pinned to a tau, a
        different query tau raises ValueError.
        """
        if self._kind == "total":
            if tau is None:
                return _out(self._teff)
            t = _query_times(tau, "tau")
            if self._tau is not None:
                tb, pin = np.broadcast_arrays(t, self._tau)
                with np.errstate(invalid="ignore"):
                    off = np.abs(tb - pin) > 1e-12 * np.maximum(1.0, np.abs(pin))
                if np.any(off):
                    raise ValueError(f"this spec holds T_eff at tau={self._tau.tolist()}; it is not "
                                     f"defined at tau={t.tolist()}")
            v, _ = np.broadcast_arrays(self._teff, t)
            return _out(np.where(np.isnan(t), np.nan, v))
        if tau is None:
            raise ValueError("tau is required (years to expiry)")
        return _out(self._total(_query_times(tau, "tau")))

    def sigma_equivalent(self, tau: Any = None) -> Any:
        """Flat sigma with the same total variance: sqrt(T_eff(tau) / tau); tau = 0 -> the tau->0+ limit."""
        if self._kind == "total":
            if tau is None:
                if self._tau is None:
                    raise ValueError("tau is required for sigma_equivalent of an unpinned T_eff spec")
                tau = self._tau
            t = _query_times(tau, "tau")
            v = np.asarray(self.total_variance(tau if self._tau is not None else None), dtype=float)
            v, t = np.broadcast_arrays(v, t)
            with np.errstate(invalid="ignore", divide="ignore"):
                return _out(np.where(t > 0, np.sqrt(v / np.where(t > 0, t, 1.0)), np.nan))
        if tau is None:
            raise ValueError("tau is required (years to expiry)")
        t = _query_times(tau, "tau")
        v = self._total(t)
        if self._kind == "flat":
            lim = self._sigma
        elif self._kind == "piecewise":
            lim = self._sigmas[0]
        else:
            v0 = float(self._fn(0.0))
            if v0 < -_NEG_ATOL:
                raise self._negative_rate(0.0, v0)
            lim = math.sqrt(max(v0, 0.0)) if math.isfinite(v0) else math.nan
        v, t, lim = np.broadcast_arrays(v, t, lim)
        with np.errstate(invalid="ignore", divide="ignore"):
            return _out(np.where(t > 0, np.sqrt(v / np.where(t > 0, t, 1.0)),
                                 np.where(np.isnan(t), np.nan, lim)))


# --------------------------------------------------------------------------------------------- #
# DividendSchedule (ME.C19, type only)
# --------------------------------------------------------------------------------------------- #
class DividendSchedule:
    """Discrete cash dividends: ex-times t_i > 0 (years), amounts D_i >= 0, optional pay times >= t_i."""

    __slots__ = ("_times", "_amounts", "_pay")

    def __init__(self, times: Any, amounts: Any, *, pay_times: Any = None) -> None:
        t = as_float_array(times, "ex times")
        a = as_float_array(amounts, "amounts")
        if t.ndim != 1 or a.ndim != 1:
            raise ValueError("ex times and amounts must be 1-d sequences")
        if t.shape != a.shape:
            raise ValueError(f"ex times and amounts must have the same length, got {t.size} and {a.size}")
        if t.size:
            t = _grid(t, "ex times")
        a = _nonneg(a, "amounts", "dividend amounts")
        if pay_times is None:
            p = t
        else:
            p = as_float_array(pay_times, "pay_times")
            if p.shape != t.shape:
                raise ValueError("pay_times must have the same length as the ex times")
            check_finite_or_nan(pay_times=p)
            if np.any(np.isnan(p)) or np.any(p < t):
                raise ValueError("pay_times must be >= the matching ex times (no NaN)")
        for k, v in (("_times", t), ("_amounts", a), ("_pay", p)):
            object.__setattr__(self, k, _readonly(v))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("DividendSchedule is immutable")

    @classmethod
    def from_dates(cls, asof: Any, ex_dates: Any, amounts: Any, *,
                   pay_dates: Any = None) -> "DividendSchedule":
        """Build from calendar dates with ACT/365F year fractions from ``asof`` (ex-dates after asof)."""
        from .daycount import year_fraction

        t = np.atleast_1d(np.asarray(year_fraction(asof, ex_dates, allow_negative=True), dtype=float))
        with np.errstate(invalid="ignore"):
            if np.any(~(t > 0)):
                raise ValueError("ex-dates must be strictly after asof (dividends already ex are in the spot)")
        p = None
        if pay_dates is not None:
            p = np.atleast_1d(np.asarray(year_fraction(asof, pay_dates, allow_negative=True), dtype=float))
        return cls(t, amounts, pay_times=p)

    @property
    def times(self) -> np.ndarray:
        """Ex-dividend times in years (read-only)."""
        return self._times

    @property
    def amounts(self) -> np.ndarray:
        """Cash amounts per share (read-only)."""
        return self._amounts

    @property
    def pay_times(self) -> np.ndarray:
        """Payment times used for discounting (= ex times unless given; read-only)."""
        return self._pay

    def __repr__(self) -> str:
        return f"DividendSchedule(times={self._times.tolist()}, amounts={self._amounts.tolist()})"

    def _pv(self, tau: Any, curve: Any) -> np.ndarray:
        c = _as_curve(curve)
        t = _query_times(tau, "tau")
        if self._times.size == 0:
            return np.where(np.isnan(t), np.nan, np.zeros_like(t))
        disc = np.asarray(c.df(self._pay), dtype=float)
        cash = self._amounts * disc
        with np.errstate(invalid="ignore"):
            inc = self._times <= t[..., None]
        pv = np.where(inc, cash, 0.0).sum(axis=-1)
        return np.where(np.isnan(t), np.nan, pv)

    def pv(self, tau: Any, curve: Any) -> Any:
        """PV of dividends going ex in (0, tau]: sum D_i P(pay_i). ``curve``: DiscountCurve or flat rate."""
        return _out(self._pv(tau, curve))

    def _escrow(self, S: Any, tau: Any, curve: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        s = _nonneg(S, "S", "spot S")
        pv = self._pv(tau, curve)
        s, pv = np.broadcast_arrays(s, pv)
        with np.errstate(invalid="ignore"):
            if np.any((pv > 0) & (s <= pv)):
                raise ValueError("PV of dividends exceeds (or equals) the spot: escrowed spot would be <= 0")
        return s, pv, s - pv

    def escrowed_spot(self, S: Any, tau: Any, curve: Any) -> Any:
        """S~ = S - PV(tau) (ValueError if PV >= S > 0 ... i.e. S~ <= 0 with dividends)."""
        return _out(self._escrow(S, tau, curve)[2])

    def equivalent_yield(self, S: Any, tau: Any, curve: Any) -> Any:
        """Continuous yield q with S e^{-q tau} = S - PV(tau); 0 when no dividend is in (0, tau]."""
        s, pv, _ = self._escrow(S, tau, curve)
        t = np.broadcast_to(_query_times(tau, "tau"), s.shape)
        with np.errstate(invalid="ignore", divide="ignore"):
            q = -np.log1p(-pv / np.where(s > 0, s, 1.0)) / np.where(t > 0, t, 1.0)
        q = np.where(pv == 0, 0.0, q)
        return _out(np.where(np.isnan(s) | np.isnan(t) | np.isnan(pv), np.nan, q))
