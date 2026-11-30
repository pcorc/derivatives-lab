"""Bachelier (1900) ATM results, option premia ("primes") and calls-of-more [R-exact closed forms; M root finding].

Purpose
    The paper's option layer on the driftless arithmetic Brownian motion X_T ~ N(0, sigma_T^2) of the deviation
    from the forward (true) price (spec §3.6, §3.7, §3.13; catalog BA.C06-BA.C08):

    * ``atm_quantities``: the at-the-money call value a, the straddle 2a, the time-invariant probabilities that an
      ATM call / straddle buyer profits, and the median spread alpha (spec §3.6, ERRATA BA-05);
    * ``prime_value`` / ``prime`` / ``PrimeQuote``: the 1900 prime contract with a fixed premium h and a solved
      foot m (strike relative to the forward): h(m) = E[(X - m)+], inverted in strike space by Brent (BA-11);
    * ``prime_series``: the corrected small-m series of h(m) (BA-01), a cross-check near m = 0 only;
    * ``call_of_more`` / ``CallOfMoreResult``: the order-n "call of more" contract (forward at a spread r plus
      (n - 1) embedded calls struck at r) and its fair spread (BA-02, BA-20).

Equations (sigma_T = sigma_n sqrt(T); phi, Phi the standard normal pdf / cdf; a = sigma_T / sqrt(2 pi))
    ATM          a = C_ATM = sigma_T phi(0); straddle 2a; P(X > a) = 1 - Phi(1/sqrt(2 pi)) = 0.3449679;
                 P(|X| > 2a) = 2 (1 - Phi(2/sqrt(2 pi))) = 0.4249375; median spread alpha = z_.75 sigma_T
                 (P(|X| <= alpha) = 1/2), alpha / a = z_.75 sqrt(2 pi) = 1.6906951 (spec §3.6; BA-05).
    Prime        payoff to the buyer (X - m)+ - h; fair game h = E[(X - m)+] = sigma_T phi(u) - m (1 - Phi(u)),
                 u = m / sigma_T (spec §3.7) = the undiscounted Bachelier call on F = 0, K = m, evaluated by the
                 cancellation-free kernel of ``dlab.models.bachelier`` (ERRATA BA-12): h = max(-m, 0) +
                 sigma_T phi(|u|) h_M(|u|), h_M(a) = 1 - a R(a) with R the Mills ratio. dh/dm = -Phi(-u)
                 (= -P(X > m), the exercise probability), d2h/dm2 = phi(u)/sigma_T (the density).
                 spread = m + h; p_exercise = Phi(-m/sigma_T); p_profit = Phi(-(m + h)/sigma_T).
                 h = a gives m = 0 exactly (short-circuit). Otherwise Brent on h(m) - h over [-h, hi]: h(-h) >= h
                 because E[(X + h)+] >= E[X + h] = h, and hi starts at h and doubles until h(hi) <= h (BA-11:
                 never seeded by the paper's law a^2/h - h alone, which overshoots 65 vs 47.27 at 30 days, h 10).
    Law          h (m + h) ~ a^2 (paper; exact at m = 0, even in m: 0.9943, 0.9500, 0.8146, 0.5671 at
                 m/sigma_T .1, .3, .6, 1.0; BA-11) — documentation, reproduced by the tests.
    Series       h = a - m/2 + m^2/(4 pi a) - m^4/(96 pi^2 a^3) + O(m^6) (BA-01: the spec's m^2/(2 pi a) is wrong;
                 there is no m^3 term); 4-term error 1.7e-9 sigma_T at m = 0.1 sigma_T, 1.2e-6 at 0.3.
    Calls of more  r = (n - 1) E[(X - r)+] <=> with u = r/sigma_T: u (n - (n - 1) Phi(u)) = (n - 1) phi(u) (spec
                 §3.13); Brent on u in (0, u_hi], u_hi = 1 doubled until the residual is >= 0 (the residual is
                 -(n - 1) phi(0) < 0 at u = 0). n = 2: u* 0.2760298, r/a = u sqrt(2 pi) 0.6919041, P(X > r)
                 0.3912626; n = 3: u* 0.4363266, r/a 1.0937085, P 0.3312999 (BA-02, BA-20: the spec's 0.43670 /
                 1.0946 a are off). Positive expectation n r/(n - 1); E[payoff] = 0 by construction.

Units
    m, h, r, spreads, a, alpha, sigma_T: price units (the paper: centimes); sigma_n: price units per sqrt(year)
    (ACT/365F); T: years. Probabilities dimensionless. The paper's day units enter only through
    ``bachelier.replication`` (contract BA10).

Measure
    "Q-model:bachelier" (the paper's fair-game measure: driftless ABM; contract BA3). Result objects carry it;
    the R1 kernels return plain floats / arrays (the label is this docstring's).

Input policy and shapes
    ``prime_value`` follows owner decision R1 over (m, sigma_n, T) (all-0-d input: Python float; any ndim >= 1:
    an array of the broadcast shape, (1,) stays (1,)); NaN propagates per cell; +/-inf, bools, None and strings
    raise ValueError naming the argument; sigma_n < 0 or T < 0 raise. ``prime_series`` is R1 over (m, sigma_T).
    ``atm_quantities``, ``prime`` and ``call_of_more`` take scalars (contract terms: NaN refused as well) and
    return result objects (outside R1; result scalars are Python floats). ``prime`` needs h > 0 (raises naming h)
    and sigma_n sqrt(T) > 0; ``call_of_more`` needs an integer n >= 2 (bools and floats refused).

Sources: SPEC_bachelier_1900 §3.6, §3.7, §3.13, §6.3, §9.5; catalog BA.C06, BA.C07, BA.C08; Phase 8 interface
    contract §0.3 BA3, BA10, §0.5, §3.1, §3.2 BL-G1 ... BL-G5; ERRATA BA-01, BA-02, BA-05, BA-11, BA-12, BA-20.
    Tags: [R-exact] ATM quantities, h(m), the series; [M] the prime and calls-of-more root finding.

Limitations
    * The paper's divergent asymptotic tail series is not implemented (spec §3.7); the 4-term series is a
      near-m = 0 cross-check only (its error grows like m^6).
    * ``prime`` resolves m to about 1e-15 sigma_T (Brent); for h >> a (deep in the money) m -> -h and the
      relative accuracy of the time value h(m) + m is limited by the rounding of h.
    * A prime with sigma_n sqrt(T) = 0 (no randomness) is refused rather than given the trivial m = -h.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from scipy import optimize
from scipy.special import ndtr, ndtri

from .._util.arrays import all_scalar, as_real_array, to_output
from .._util.validate import check_finite_or_nan
from ..core.result import validate_measure
from ..models import bachelier as _kernel

__all__ = [
    "AtmResult", "atm_quantities", "prime_value", "PrimeQuote", "prime", "prime_series",
    "CallOfMoreResult", "call_of_more",
]

#: measure label of every driftless (fair-game) Bachelier quantity (contract BA3)
MEASURE = "Q-model:bachelier"
_SQ2PI = math.sqrt(2.0 * math.pi)
_PHI0 = 1.0 / _SQ2PI
_Z75 = float(ndtri(0.75))
_PRICE = "price units (currency per share; the paper: centimes)"
_PROB = "probability (dimensionless)"


# --------------------------------------------------------------------------------------------- #
# shared private helpers of the dlab.bachelier package (imported by the sibling modules)
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _arr(x: Any, name: str) -> np.ndarray:
    """R1 kernel input: a real float64 array; NaN allowed (propagates); +/-inf, bools, None, strings raise."""
    a = as_real_array(x, name)
    check_finite_or_nan(**{name: a})
    return a


def _nonneg(a: np.ndarray, name: str, what: str) -> None:
    with np.errstate(invalid="ignore"):
        if np.any(a < 0.0):
            raise ValueError(f"{name} must be >= 0 ({what}), got a negative value")


def _positive_cells(a: np.ndarray, name: str, what: str) -> None:
    with np.errstate(invalid="ignore"):
        if np.any(a <= 0.0):
            raise ValueError(f"{name} must be > 0 ({what}), got a non-positive value")


def _num(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False) -> float:
    """A contract-term scalar: a finite real Python float (NaN, +/-inf, bools, arrays of size != 1 refused)."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a bool, got {x!r}")
    a = as_real_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +/-inf are refused), got {v!r}")
    if lo is not None and (v < lo or (lo_open and v == lo)):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    return v


def _int(x: Any, name: str, *, lo: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {lo} (bools and floats are refused), got {_short(x)}")
    v = int(x)
    if v < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {v}")
    return v


def _sigma_T(sigma_n: Any, T: Any) -> float:
    """sigma_n sqrt(T) > 0 from contract-term scalars (raises naming sigma_n / T)."""
    s = _num(sigma_n, "sigma_n", lo=0.0)
    t = _num(T, "T", lo=0.0)
    if s == 0.0:
        raise ValueError("sigma_n must be > 0 here (sigma_n sqrt(T) = 0 leaves no randomness)")
    if t == 0.0:
        raise ValueError("T must be > 0 here (sigma_n sqrt(T) = 0 leaves no randomness)")
    sT = s * math.sqrt(t)
    if not (math.isfinite(sT) and sT > 0.0):
        raise ValueError(f"sigma_n sqrt(T) must be a positive finite number, got {sT!r}")
    return sT


def _ro_map(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({k: (_ro_map(v) if isinstance(v, Mapping) else v) for k, v in dict(d).items()})


def _seal(obj: Any, float_names: tuple[str, ...] = (), int_names: tuple[str, ...] = (),
          map_names: tuple[str, ...] = ("units",)) -> None:
    """Freeze a result object in place: Python floats / ints, a validated measure, read-only mappings."""
    put = object.__setattr__
    for n in float_names:
        put(obj, n, float(getattr(obj, n)))
    for n in int_names:
        put(obj, n, int(getattr(obj, n)))
    names = {f.name for f in fields(obj)}
    if "measure" in names:
        put(obj, "measure", validate_measure(obj.measure))
    for n in map_names:
        if n in names:
            put(obj, n, _ro_map(getattr(obj, n)))


def _h_scalar(m: float, sT: float) -> float:
    """h(m) = E[(X - m)+], X ~ N(0, sT^2), sT > 0: max(-m, 0) + sT phi(a) h_M(a), a = |m|/sT (scalar)."""
    a = abs(m) / sT
    tv = sT * math.exp(-0.5 * a * a) * _PHI0 * float(_kernel._h(np.asarray(a)))
    return max(-m, 0.0) + tv


# --------------------------------------------------------------------------------------------- #
# ATM quantities (BA.C06)
# --------------------------------------------------------------------------------------------- #
_ATM_UNITS = {
    "sigma_T": _PRICE + ": sigma_n sqrt(T)", "a": _PRICE + ": ATM call value sigma_T/sqrt(2 pi) (= k sqrt(t))",
    "straddle": _PRICE + ": ATM straddle 2a", "p_exceed_a": _PROB + ": P(X > a), time-invariant",
    "p_abs_exceed_2a": _PROB + ": P(|X| > 2a), time-invariant", "z_75": "standard normal quantile (dimensionless)",
    "median_spread": _PRICE + ": alpha with P(|X| <= alpha) = 1/2",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class AtmResult:
    """ATM results of Bachelier (1900) at one (sigma_n, T) (spec §3.6; ERRATA BA-05).

    ``sigma_T``; ``a`` = sigma_T/sqrt(2 pi) (ATM call = the paper's k sqrt(t)); ``straddle`` 2a; ``p_exceed_a`` =
    1 - Phi(1/sqrt(2 pi)) and ``p_abs_exceed_2a`` = 2 (1 - Phi(2/sqrt(2 pi))) (the same for every T);
    ``z_75``; ``median_spread`` alpha = z_.75 sigma_T. measure "Q-model:bachelier". Python floats, read-only.
    """

    sigma_T: float
    a: float
    straddle: float
    p_exceed_a: float
    p_abs_exceed_2a: float
    z_75: float
    median_spread: float
    measure: str = MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType(_ATM_UNITS))

    def __post_init__(self) -> None:
        _seal(self, ("sigma_T", "a", "straddle", "p_exceed_a", "p_abs_exceed_2a", "z_75", "median_spread"))


def atm_quantities(sigma_n, T) -> AtmResult:
    """ATM call value, straddle, buyer profit probabilities and median spread at (sigma_n, T) (spec §3.6).

    sigma_n >= 0 (price units per sqrt(year)) and T >= 0 (years) are finite real scalars (NaN, +/-inf and bools
    raise naming the argument). sigma_T = 0 gives a = straddle = median_spread = 0 (the probabilities are the
    T-invariant constants of any sigma_T > 0). Deterministic; result object (outside R1)."""
    s = _num(sigma_n, "sigma_n", lo=0.0)
    t = _num(T, "T", lo=0.0)
    sT = s * math.sqrt(t)
    if not math.isfinite(sT):
        raise ValueError(f"sigma_n sqrt(T) must be finite, got {sT!r}")
    a = sT * _PHI0
    return AtmResult(sigma_T=sT, a=a, straddle=2.0 * a, p_exceed_a=float(ndtr(-_PHI0)),
                     p_abs_exceed_2a=float(2.0 * ndtr(-2.0 * _PHI0)), z_75=_Z75, median_spread=_Z75 * sT)


# --------------------------------------------------------------------------------------------- #
# primes (BA.C07)
# --------------------------------------------------------------------------------------------- #
def prime_value(m, sigma_n, T):
    """Prime value h(m) = E[(X - m)+] = sigma_T phi(m/sigma_T) - m (1 - Phi(m/sigma_T)) (spec §3.7) [R-exact].

    m any finite real (price units; the foot relative to the forward), sigma_n >= 0, T >= 0. Evaluated by the
    cancellation-free undiscounted Bachelier kernel (call on F = 0, K = m; ERRATA BA-12); sigma_T = 0 gives
    max(-m, 0). R1 over (m, sigma_n, T); NaN propagates; invalid input raises ValueError naming it."""
    scalar = all_scalar(m, sigma_n, T)
    ma, sa, ta = _arr(m, "m"), _arr(sigma_n, "sigma_n"), _arr(T, "T")
    _nonneg(sa, "sigma_n", "normal volatility in price units per sqrt(year)")
    _nonneg(ta, "T", "years")
    shape = np.broadcast_shapes(ma.shape, sa.shape, ta.shape)
    res = _kernel.price_forward(np.zeros(shape), ma, ta, sa, "call")
    return to_output(np.asarray(res.price, dtype=np.float64), scalar, shape=shape)


_PRIME_UNITS = {
    "h": _PRICE + ": premium (fixed)", "m": _PRICE + ": foot (strike minus forward), solved",
    "spread": _PRICE + ": true spread m + h", "p_exercise": _PROB + ": P(X > m) = Phi(-m/sigma_T)",
    "p_profit": _PROB + ": P(X > m + h) = Phi(-(m + h)/sigma_T)", "sigma_T": _PRICE + ": sigma_n sqrt(T)",
    "a": _PRICE + ": ATM value sigma_T/sqrt(2 pi)",
}


@dataclass(frozen=True, kw_only=True)
class PrimeQuote:
    """A 1900 prime: premium ``h``, solved foot ``m`` (h(m) = h), ``spread`` = m + h, ``p_exercise`` =
    Phi(-m/sigma_T), ``p_profit`` = Phi(-(m + h)/sigma_T), ``sigma_T``, ``a`` (spec §3.7; BA-11). Value type
    (no arrays; eq=True). measure "Q-model:bachelier". ``payoff(x)`` = (x - m)+ - h, R1 over x."""

    h: float
    m: float
    spread: float
    p_exercise: float
    p_profit: float
    sigma_T: float
    a: float
    measure: str = MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType(_PRIME_UNITS))

    def __post_init__(self) -> None:
        _seal(self, ("h", "m", "spread", "p_exercise", "p_profit", "sigma_T", "a"))

    def payoff(self, x):
        """Buyer's payoff at declaration (x - m)+ - h for a deviation x from the forward (price units); R1 over
        x; NaN propagates; +/-inf, bools raise naming x."""
        scalar = all_scalar(x)
        xa = _arr(x, "x")
        return to_output(np.maximum(xa - self.m, 0.0) - self.h, scalar, shape=xa.shape)


def prime(h, sigma_n, T) -> PrimeQuote:
    """Solve the prime with premium h: the foot m with E[(X - m)+] = h (spec §3.7, §6.3; ERRATA BA-11) [M].

    h > 0 (price units; raises naming h otherwise), sigma_n > 0, T > 0 (scalars). h == a = sigma_T/sqrt(2 pi)
    returns m = 0.0 exactly; otherwise Brent (xtol 1e-15 sigma_T, rtol 1e-15) on [-h, hi], hi doubled from h
    until h(hi) <= h. Returns a ``PrimeQuote``. Deterministic."""
    hv = _num(h, "h")
    if not hv > 0.0:
        raise ValueError(f"h must be > 0 (a premium in price units), got {hv!r}")
    sT = _sigma_T(sigma_n, T)
    a = sT * _PHI0
    if hv == a:
        m = 0.0
    else:
        def f(x: float) -> float:
            return _h_scalar(x, sT) - hv

        lo, hi = -hv, hv
        while f(hi) > 0.0:
            hi *= 2.0
            if not math.isfinite(hi):
                raise ValueError(f"no root bracket found for h = {hv!r} (sigma_T {sT!r})")
        if f(lo) <= 0.0:
            m = lo                    # h(-h) = h to rounding: the time value underflows against h
        else:
            m = float(optimize.brentq(f, lo, hi, xtol=1e-15 * sT, rtol=1e-15, maxiter=500))
    return PrimeQuote(h=hv, m=m, spread=m + hv, p_exercise=float(ndtr(-m / sT)),
                      p_profit=float(ndtr(-(m + hv) / sT)), sigma_T=sT, a=a)


def prime_series(m, sigma_T, *, terms: int = 4):
    """Corrected small-m series of h(m) (ERRATA BA-01): a - m/2 [+ m^2/(4 pi a)] [- m^4/(96 pi^2 a^3)] for
    ``terms`` 2, 3, 4, a = sigma_T/sqrt(2 pi). A near-m = 0 cross-check only (never used for pricing; the error
    grows like m^6). R1 over (m, sigma_T); sigma_T must be > 0 (raises naming it); NaN propagates."""
    t = _int(terms, "terms", lo=2)
    if t not in (2, 3, 4):
        raise ValueError(f"terms must be 2, 3 or 4, got {t}")
    scalar = all_scalar(m, sigma_T)
    ma, sa = _arr(m, "m"), _arr(sigma_T, "sigma_T")
    _positive_cells(sa, "sigma_T", "terminal standard deviation in price units")
    a = sa * _PHI0
    out = a - ma / 2.0
    if t >= 3:
        out = out + ma * ma / (4.0 * math.pi * a)
    if t == 4:
        out = out - ma ** 4 / (96.0 * math.pi ** 2 * a ** 3)
    return to_output(out, scalar, shape=np.broadcast_shapes(ma.shape, sa.shape))


# --------------------------------------------------------------------------------------------- #
# calls of more (BA.C08)
# --------------------------------------------------------------------------------------------- #
_COM_UNITS = {
    "n": "order of the contract (count)", "u_star": "r / sigma_T (dimensionless)",
    "r": _PRICE + ": fair spread above the forward", "r_over_a": "r / a = u sqrt(2 pi) (dimensionless)",
    "p_success": _PROB + ": P(X > r) = 1 - Phi(u)", "positive_expectation": _PRICE + ": n r / (n - 1)",
    "sigma_T": _PRICE + ": sigma_n sqrt(T)",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class CallOfMoreResult:
    """Order-n call of more (spec §3.13; ERRATA BA-02, BA-20): ``n``, ``u_star`` (root of u (n - (n - 1) Phi(u))
    = (n - 1) phi(u)), ``r`` = u sigma_T, ``r_over_a`` = u sqrt(2 pi), ``p_success`` = 1 - Phi(u),
    ``positive_expectation`` = n r/(n - 1), ``sigma_T``. measure "Q-model:bachelier". ``payoff(x)`` = (x - r) +
    (n - 1)(x - r)+ (one forward bought at the spread r plus n - 1 calls at r), R1 over x; E[payoff] = 0."""

    n: int
    u_star: float
    r: float
    r_over_a: float
    p_success: float
    positive_expectation: float
    sigma_T: float
    measure: str = MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType(_COM_UNITS))

    def __post_init__(self) -> None:
        _seal(self, ("u_star", "r", "r_over_a", "p_success", "positive_expectation", "sigma_T"), ("n",))

    def payoff(self, x):
        """(x - r) + (n - 1) (x - r)+ for a deviation x from the forward (price units); R1 over x."""
        scalar = all_scalar(x)
        xa = _arr(x, "x")
        y = xa - self.r
        return to_output(y + (self.n - 1) * np.maximum(y, 0.0), scalar, shape=xa.shape)


def _com_residual(u: float, n: int) -> float:
    return u * (n - (n - 1) * float(ndtr(u))) - (n - 1) * math.exp(-0.5 * u * u) * _PHI0


def call_of_more(n, sigma_n, T) -> CallOfMoreResult:
    """Fair spread of the order-n call of more (spec §3.13; ERRATA BA-02, BA-20) [M].

    n an integer >= 2 (bools and floats refused, raises naming n); sigma_n > 0, T > 0 (scalars). Brent on u in
    (0, u_hi], u_hi = 1 doubled until the residual u (n - (n - 1) Phi(u)) - (n - 1) phi(u) is >= 0; xtol 1e-15.
    Deterministic; result object."""
    nv = _int(n, "n", lo=2)
    sT = _sigma_T(sigma_n, T)
    hi = 1.0
    while _com_residual(hi, nv) < 0.0:
        hi *= 2.0
    u = float(optimize.brentq(_com_residual, 0.0, hi, args=(nv,), xtol=1e-15, rtol=1e-15, maxiter=500))
    r = u * sT
    return CallOfMoreResult(n=nv, u_star=u, r=r, r_over_a=u * _SQ2PI, p_success=float(ndtr(-u)),
                            positive_expectation=nv * r / (nv - 1), sigma_T=sT)
