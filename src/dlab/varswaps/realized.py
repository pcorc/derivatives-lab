"""Realized variance of a variance swap from closing prices (market convention) [M].

Purpose
    Accrue the realized leg of a variance swap: log close-to-close returns, no mean subtraction,
    annualized on sessions (A, default 252) and scaled to variance points (decision V9). The
    result keeps both bases a seasoned swap needs: the contract basis (divisor N_exp, the
    "odometer" that settles the swap) and the elapsed basis (divisor n_t, the sigma^2_{0,t} of the
    mark-to-market formula; ERRATA VS-04).

Equations (r_i = ln(S_i / S_{i-1}), i = 1..n; A sessions per year; var pts = 1e4 x decimal)
    contract basis   var_points         = 1e4 (A / N_div) sum r_i^2,  N_div = N_exp ("expected",
                                          the default) or n ("actual", flagged divisor_actual_n);
                                          mid-life this is the PARTIAL accrual (a partial sum)
    accrual          accrual_i          = 1e4 A r_i^2 / N_div  (sum = var_points: each session adds
                                          an additive, separable increment; additive, not
                                          independent, ERRATA VS-22)
    elapsed basis    var_points_elapsed = 1e4 (A / n) sum r_i^2 = sigma^2_{0,t}  (VS-04)
                     vol_points_elapsed = sqrt(var_points_elapsed)
    additivity       sigma^2_[0,T] = sum_k (n_k / N) sigma^2_k with each sub-period on its OWN count
                     n_k (the elapsed basis); with a common divisor N_exp the sub-period values are
                     partial sums that add up (ERRATA VS-01)

Disruption policy (V9; owner question §14 #3)
    With N_exp given and n < N_exp (a disrupted or missing session), the default divides by N_exp
    and sets flag ``n_obs_lt_expected``; ``divisor="actual"`` divides by n and sets
    ``divisor_actual_n``. n > N_exp (more returns than the contract expects) raises: the window
    is longer than the contract period. Without N_exp the contract basis uses n (flag
    ``n_exp_not_given``). Holidays and disruptions are handled upstream: the price series must
    hold exactly the observation closes.

Units
    var_points, var_points_elapsed, accrual: var pts; vol_points_elapsed: vol pts; log_returns:
    decimal.

Measure (V9; conventions §4: a derived quantity inherits its input's label)
    ``"P"`` for an array or a ``PriceSeries`` labelled ``"traded"`` or ``"P"`` (a realized,
    real-world quantity; traded closes in). A ``"P-forecast:<model>"`` series keeps its label (a
    forecast path's realized variance is a forecast). A risk-neutral series (``"Q"``,
    ``"Q-model:<id>"``, ``"Q-model-free"``, e.g. simulated Q paths) is refused with a ValueError
    naming ``prices``: realized variance is a P quantity, and relabelling Q as P would confuse the
    measures (review finding R2-VS-03). The input label is also kept in
    ``diagnostics["series_measure"]``.

Input policy
    ``prices``: a 1-D array-like or a ``dlab.data.PriceSeries`` with >= 2 values, all finite and
    > 0; anything else (NaN, <= 0, +-inf, 2-D, scalar, None, strings) raises ValueError naming
    ``prices`` (no silent drop, L10). ``A`` and ``N_exp`` are integers >= 1 (``N_exp`` may be
    None); ``divisor`` is "expected" or "actual".

Sources: SPEC_variance_swaps §3.0, §3.1, §6.2, §9; specs/COMPONENT_CATALOG.md VS.C03; ERRATA VS-01
    (additivity on own counts), VS-04 (elapsed basis A/n_t), VS-22 (additive, not independent);
    Phase 5 interface contract §0.2 (D-inf, L10), §0.3 V9, §0.5, §4.3, §4.6; IMPLEMENTATION_PLAN
    §4 Phase 5 bullet 3; docs/conventions.md §4 (label inheritance). Tag [M].

Limitations
    Close-to-close only (no open / intraday definitions, no dividend adjustment of the closes: pass
    the contract's observation prices). The weekend / holiday variance is carried by the next
    close-to-close return. The ISDA market-disruption fallbacks beyond the two divisors are not
    modelled.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from ..core.result import validate_measure
from .conventions import (
    DEFAULT_ANNUALIZATION, UNITS, VAR_POINTS_PER_UNIT, _int_param, _short,
)

__all__ = ["DIVISORS", "REALIZED_FLAGS", "RealizedVariance", "realized_variance"]

#: contract-basis divisor choices: N_exp (default) or the actual return count n
DIVISORS = ("expected", "actual")
#: flags a RealizedVariance may carry
REALIZED_FLAGS = ("divisor_actual_n", "n_obs_lt_expected", "n_exp_not_given")

_FLOATS = ("var_points", "var_points_elapsed", "vol_points_elapsed")
_ARRAYS = ("accrual", "log_returns")


def _ro_array(x: Any, name: str) -> np.ndarray:
    a = np.array(x, dtype=np.float64)
    if a.ndim != 1:
        raise ValueError(f"RealizedVariance.{name} must be 1-D, got shape {a.shape}")
    a.setflags(write=False)
    return a


@dataclass(frozen=True, kw_only=True, eq=False)
class RealizedVariance:
    """Realized variance of one observation window (see the module docstring for equations).

    var_points (contract basis, A/N_div), var_points_elapsed (A/n, sigma^2_{0,t}),
    vol_points_elapsed, accrual (per return, var pts), log_returns (decimal), n_obs (n),
    N_exp (int or None), A, divisor, flags (subset of ``REALIZED_FLAGS``), measure ("P", or the
    input's "P-forecast:<model>"; a Q label raises), units, diagnostics. Floats are Python floats,
    arrays read-only copies, mappings read-only; eq=False.
    """

    var_points: float
    var_points_elapsed: float
    vol_points_elapsed: float
    accrual: np.ndarray
    log_returns: np.ndarray
    n_obs: int
    N_exp: int | None
    A: int
    divisor: str
    flags: tuple[str, ...]
    measure: str = "P"
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in _FLOATS:
            put(self, f, float(getattr(self, f)))
        for f in _ARRAYS:
            put(self, f, _ro_array(getattr(self, f), f))
        put(self, "n_obs", _int_param(self.n_obs, "RealizedVariance.n_obs"))
        if self.N_exp is not None:
            put(self, "N_exp", _int_param(self.N_exp, "RealizedVariance.N_exp"))
        put(self, "A", _int_param(self.A, "RealizedVariance.A"))
        if self.divisor not in DIVISORS:
            raise ValueError(f"RealizedVariance.divisor must be one of {DIVISORS}, got "
                             f"{_short(self.divisor)}")
        flags = tuple(self.flags)
        bad = [f for f in flags if f not in REALIZED_FLAGS]
        if bad:
            raise ValueError(f"RealizedVariance.flags {bad} not in {REALIZED_FLAGS}")
        put(self, "flags", flags)
        lab = validate_measure(self.measure)
        if not lab.startswith("P"):
            raise ValueError(f"RealizedVariance.measure must be 'P' or 'P-forecast:<model>' (a realized "
                             f"variance is a P quantity, V9), got {lab!r}")
        put(self, "measure", lab)
        put(self, "units", MappingProxyType({str(k): str(v) for k, v in self.units.items()}))
        put(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


def _result_measure(series_measure: Any) -> str:
    """The RealizedVariance label for an input series label (module docstring, "Measure")."""
    lab = validate_measure(series_measure)
    if lab in ("traded", "P"):
        return "P"
    if lab.startswith("P-forecast:"):
        return lab
    raise ValueError(f"prices: a PriceSeries labelled {lab!r} is refused: realized variance is a P "
                     "quantity (contract V9) and a risk-neutral series must not be relabelled 'P' "
                     "(pass traded closes, a 'P' series or a 'P-forecast:<model>' series)")


def _prices(prices: Any) -> tuple[np.ndarray, dict[str, Any], str]:
    """(1-D float copy, diagnostics about the source, result label) after the input policy."""
    from ..data.schemas import PriceSeries          # lazy: dlab.data is not needed for arrays

    info: dict[str, Any] = {"source": "array"}
    label = "P"
    if isinstance(prices, PriceSeries):
        label = _result_measure(prices.measure)
        info = {"source": "PriceSeries", "series_name": prices.name,
                "series_measure": prices.measure,
                "first_date": str(prices.dates[0]) if prices.n else None,
                "last_date": str(prices.dates[-1]) if prices.n else None}
        raw: Any = prices.values
    else:
        raw = prices
    p = np.array(as_float_array(raw, "prices"), dtype=np.float64)
    if p.ndim != 1:
        raise ValueError(f"prices must be a 1-D series of closes, got shape {p.shape}")
    if p.size < 2:
        raise ValueError(f"prices needs >= 2 closes (one return), got {p.size}")
    if not np.isfinite(p).all():
        i = int(np.flatnonzero(~np.isfinite(p))[0])
        raise ValueError("prices must be finite (no silent drop: handle holidays and disruptions "
                         f"upstream), got {p[i]!r} at index {i}")
    if not (p > 0.0).all():
        i = int(np.flatnonzero(~(p > 0.0))[0])
        raise ValueError(f"prices must be > 0, got {p[i]!r} at index {i}")
    return p, info, label


def realized_variance(prices: Any, *, A: int = DEFAULT_ANNUALIZATION, N_exp: int | None = None,
                      divisor: str = "expected") -> RealizedVariance:
    """Realized variance of the closes ``prices`` in var pts (module docstring; measure "P", or the
    input series' "P-forecast:<model>"; a Q-labelled series raises naming ``prices``).

    ``A``: sessions per year (int >= 1). ``N_exp``: the contract's expected returns (int >= 1) or
    None (the contract basis then uses the count n; flag ``n_exp_not_given``). ``divisor``:
    "expected" (A/N_exp, default) or "actual" (A/n, flag ``divisor_actual_n``). The elapsed basis
    ``var_points_elapsed`` (A/n) is the sigma^2_{0,t} that ``mark_variance_swap`` needs; never pass
    the contract-basis ``var_points`` there (it would double-weight by n/N_exp, VS-04).
    """
    p, info, label = _prices(prices)
    A = _int_param(A, "A")
    if N_exp is not None:
        N_exp = _int_param(N_exp, "N_exp")
    if not isinstance(divisor, str) or divisor not in DIVISORS:
        raise ValueError(f"divisor must be one of {DIVISORS}, got {_short(divisor)}")
    r = np.log1p(np.diff(p) / p[:-1])          # ln(S_i / S_{i-1}) without the log difference
    n = int(r.size)
    flags: list[str] = []
    if N_exp is None:
        flags.append("n_exp_not_given")
    elif n > N_exp:
        raise ValueError(f"prices hold {n} returns but N_exp={N_exp}: the observation window is "
                         "longer than the contract's expected observations (pass only the "
                         "contract's closes)")
    elif n < N_exp:
        flags.append("n_obs_lt_expected")
    if divisor == "actual":
        flags.append("divisor_actual_n")
    use_n_exp = divisor == "expected" and N_exp is not None
    n_div = N_exp if use_n_exp else n
    r2 = r * r
    ss = float(np.sum(r2))
    var_pts = VAR_POINTS_PER_UNIT * A / n_div * ss
    var_el = VAR_POINTS_PER_UNIT * A / n * ss
    accrual = VAR_POINTS_PER_UNIT * A * r2 / n_div
    vp = UNITS["var_pts"]
    units = {
        "var_points": (f"{vp}: contract basis 1e4 (A / N_div) sum r_i^2, N_div = "
                       f"{'N_exp' if use_n_exp else 'n'} (mid-life: the partial accrual)"),
        "var_points_elapsed": f"{vp}: elapsed basis 1e4 (A / n) sum r_i^2 = sigma^2_(0,t) (VS-04)",
        "vol_points_elapsed": f"{UNITS['vol_pts']}: sqrt(var_points_elapsed)",
        "accrual": f"{vp}: per-return increment 1e4 A r_i^2 / N_div (sums to var_points)",
        "log_returns": f"{UNITS['log_return']}, close-to-close, no mean subtraction",
        "n_obs": f"{UNITS['observations']}: n, the returns in the series",
        "N_exp": f"{UNITS['observations']}: the contract's expected returns (None if not given)",
        "A": UNITS["annualization"],
    }
    diagnostics = dict(info)
    diagnostics.update({
        "n_returns": n, "N_div": n_div, "divisor_used": "N_exp" if use_n_exp else "n",
        "sum_squared_log_returns": ss, "max_abs_log_return": float(np.max(np.abs(r))),
        "convention": ("log close-to-close returns, no mean subtraction, annualized by A / N_div "
                       "sessions (SPEC_variance_swaps §3.0-§3.1)"),
    })
    return RealizedVariance(
        var_points=var_pts, var_points_elapsed=var_el, vol_points_elapsed=math.sqrt(var_el),
        accrual=accrual, log_returns=r, n_obs=n, N_exp=N_exp, A=A, divisor=divisor,
        flags=tuple(flags), measure=label, units=units, diagnostics=diagnostics)
