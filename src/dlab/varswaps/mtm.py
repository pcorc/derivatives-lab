"""Mark-to-market of a seasoned variance swap and its vegas [M].

Purpose
    Value a variance swap after n_t of its N_exp observations: the realized-to-date fixing plus
    the remaining fair variance, against the strike (SPEC_variance_swaps §3.6, corrected by ERRATA
    VS-04 / VS-05 / VS-12), with the swap's variance vega and raw vol vega (decision V12).

Equations (contract units: var pts, vol pts; w = n_t / N_exp, w_rem = (N_exp - n_t) / N_exp)
    V_t           = N_var DF [w sigma^2_{0,t} + w_rem K^2_{t,T} - K^2]
    realized_leg  = N_var DF w sigma^2_{0,t}        remaining_leg = N_var DF w_rem K^2_{t,T}
    strike_leg    = -N_var DF K^2                   (V_t = the sum of the three legs)
    variance_vega = dV/dK^2_{t,T} = N_var w_rem DF  (currency per var pt; V is linear in K^2_{t,T})
    vol_vega      = dV/d(decimal fair vol) = 100 x [2 K_{t,T} N_var w_rem DF]   (raw, V12)
    with sigma^2_{0,t} = 1e4 (A / n_t) sum_{i <= n_t} r_i^2 on the ELAPSED basis (VS-04),
    K_{t,T} = sqrt(K^2_{t,T}) and K^2_{t,T} the remaining fair variance on the realized basis
    (1e4 sigma^2_MF tau_cal A / N_rem, e.g. ``FairStrike.var_points``; VS-12). Limits: n_t = 0
    gives N_var DF (K^2_{0,T} - K^2), so V_0 = 0 at the fair strike; n_t = N_exp gives the payoff
    N_var DF (min(sigma^2_{0,T}, cap) - K^2) with the cap applied if ``terms.capped``.

Vega conventions (V12, VS-05)
    ``vol_vega`` is raw calculus per 1.00 of the decimal MODEL-FREE FAIR vol of the remaining
    period, not a Black-Scholes sigma derivative. Display per vol pt only through
    ``dlab.greeks.units.to_display(GreekVector(vega=mark.vol_vega), spot=1.0)["vega"]`` (= 2
    K_{t,T} N_var w_rem DF; the unit text there names the BS ``vega_kind="sigma"``, the number is
    the fair-vol derivative). At inception it is N_vega e^{-rT} (95,122.94 at N_vega 100,000, r 5%,
    T 1), equal to N_vega only at r = 0 or undiscounted (VS-05). A finite +1 vol-pt bump gives
    N_var (2 K + 1) w_rem DF, not the vega; use the analytic value or a central difference. Swap
    vega never enters ``dlab.exposure`` in Phase 5 (VS.C14 deferred to P7).

Measures (V11; contract §0.5)
    Mixed labels (``measures``, no ``measure``): the realized-to-date leg is a fixing of traded
    closes ("traded"); the strike leg is the contract's fixed leg ("traded"); the remaining leg and
    both vegas carry the fair variance's label ``fair_measure`` (default "Q-model-free"; e.g.
    "Q-model:bs_flat_edge" for an extrapolated strip, "traded" for a dealer quote); the value is
    ("traded", fair label) before expiry and ("traded",) at expiry (n_t = N_exp: no fair-variance
    component enters it). P labels are refused: P and Q are never summed (``realized_variance``
    itself stays "P"; inside the mark the same closes are a traded fixing). A RealizedVariance of a
    forecast series ("P-forecast:<model>") is not a fixing of traded closes and is refused.

Input policy and point-in-time warnings
    ``terms``: a ``VarSwapTerms`` with N_exp (``n_expected``) set. ``realized_elapsed``: a
    ``RealizedVariance`` (preferred: its ``var_points_elapsed`` and ``n_obs``; ``n_elapsed`` must
    be None or equal ``n_obs``; its ``A`` must equal ``terms.A`` and its ``N_exp``, when given,
    ``terms.N_exp``; its label must be "P"; its ``flags`` and ``divisor`` are recorded in
    ``diagnostics["realized_flags"]`` / ``["realized_divisor"]``) or a float sigma^2_{0,t} in var
    pts ON THE ELAPSED BASIS A/n_t with
    ``n_elapsed`` required. NEVER pass ``RealizedVariance.var_points`` (the contract-basis partial
    accrual, A/N_exp) as the float: that double-weights by n_t/N_exp (VS-04). The float must be
    finite >= 0 (realized inputs refuse NaN). ``n_elapsed``: an integer in [0, N_exp].
    ``fair_var_pts_remaining``: K^2_{t,T} in var pts, finite >= 0, or NaN (missing market data
    propagates: NaN value, remaining leg and vol vega with reason ``fair_variance_missing``; at
    n_t = N_exp it is not used). ``discount``: a discount factor in (0, inf) for the remaining
    period (then ``tau_remaining`` must be None), or a ``dlab.core.curves.DiscountCurve`` OBSERVED
    AT THE MARK DATE (its clock starts at the valuation date) with ``tau_remaining`` = calendar
    years to expiry (ACT/365F, finite >= 0) required, DF = curve.df(tau_remaining). A curve built
    at inception is stale for a mid-life mark; the function cannot detect that (point-in-time is
    the caller's job, conventions §7). Every refusal is a ValueError naming the argument.

Disruption policy (V9; review finding R2-VS-02)
    The mark weights the elapsed variance by n_t / N_exp and the remaining fair variance by
    (N_exp − n_t) / N_exp: with fair_var_pts_remaining = 0 and n_t < N_exp it equals the
    ``divisor="expected"`` settlement N_var DF (1e4 (A / N_exp) sum r_i^2 − K^2) of a disrupted
    window. It cannot apply the ``divisor="actual"`` policy (A / n on a window that ended short), so
    a RealizedVariance with ``divisor="actual"`` and n_obs < N_exp is refused (ValueError naming
    ``realized_elapsed``): settle such a window with ``notional.payoff`` on
    ``sqrt(realized.var_points)``. With n_obs = N_exp both divisors are the same number and the
    object is accepted.

Cap (V13, VS.C13)
    A capped swap is priced only at expiry (n_t = N_exp). Before expiry (0 <= n_t < N_exp) the cap
    is an option on realized variance and needs a vol-of-vol model (P7): value, remaining leg and
    both vegas are NaN with ``diagnostics["reason"] = "cap_requires_vol_of_vol_model (P7)"``. The
    contract text says 0 < n_t < N_exp; n_t = 0 is included here because the inception value of a
    capped swap is model-dependent too.

Sources: SPEC_variance_swaps §3.6, §3.8, §6.4, §7, §9; specs/COMPONENT_CATALOG.md VS.C07, VS.C13,
    VS.C14; ERRATA VS-04 (elapsed basis, limits), VS-05 (discounted inception vega, central
    differences), VS-12 (realized-basis remaining strike), VS14 (cap, verified claim); Phase 5
    interface contract §0.3 V8, V9 (disruption policy), V11-V13, §0.5, §4.5, §4.6, §14 #3, #4, #11,
    #32. Tag [M].

Limitations
    Scalar marks only (one swap per call). No settlement route for a window that ended short under
    the ``divisor="actual"`` policy (refused; use ``notional.payoff``). One discount factor for the
    whole remaining leg
    (settlement at expiry; no payment lag beyond what the DF encodes). The remaining fair variance
    is an input (``dlab.varswaps.fair_strike`` builds it from an option chain); its basis is not
    checkable from a float. Capped swaps before expiry are NaN (P7). Swap vega is not fed to
    exposure aggregation (P7).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from ..core.curves import DiscountCurve
from ..core.result import validate_measure
from .conventions import (
    UNITS, VOL_POINTS_PER_UNIT, VarSwapTerms, _int_param, _real_scalar, _short,
)
from .realized import RealizedVariance

__all__ = ["CAP_REASON", "FAIR_MISSING_REASON", "VarSwapMark", "mark_variance_swap"]

#: diagnostic reason of a capped swap marked before expiry (decision V13)
CAP_REASON = "cap_requires_vol_of_vol_model (P7)"
#: diagnostic reason of a NaN remaining fair variance (missing market data propagates, L10)
FAIR_MISSING_REASON = "fair_variance_missing"

_FLOATS = ("value", "realized_leg", "remaining_leg", "strike_leg", "variance_vega", "vol_vega",
           "weight_elapsed", "discount_factor")
_NAN = math.nan


@dataclass(frozen=True, kw_only=True, eq=False)
class VarSwapMark:
    """Mark of one variance swap (module docstring): value, realized_leg, remaining_leg,
    strike_leg, variance_vega, vol_vega (raw), weight_elapsed (n_t / N_exp), discount_factor,
    measures (mixed, V11), units, diagnostics. Floats are Python floats; mappings read-only;
    eq=False."""

    value: float
    realized_leg: float
    remaining_leg: float
    strike_leg: float
    variance_vega: float
    vol_vega: float
    weight_elapsed: float
    discount_factor: float
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in _FLOATS:
            put(self, f, float(getattr(self, f)))
        out: dict[str, tuple[str, ...]] = {}
        for k, labels in dict(self.measures).items():
            if k not in self.__dataclass_fields__:
                raise ValueError(f"VarSwapMark.measures key {k!r} does not name a field")
            if not (isinstance(labels, tuple) and labels):
                raise ValueError(f"VarSwapMark.measures[{k!r}] must be a non-empty tuple")
            out[k] = tuple(validate_measure(x) for x in labels)
        put(self, "measures", MappingProxyType(out))
        put(self, "units", MappingProxyType({str(k): str(v) for k, v in self.units.items()}))
        put(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


def _fair_label(label: Any) -> str:
    try:
        lab = validate_measure(label)
    except ValueError as exc:
        raise ValueError(f"fair_measure: {exc}") from None
    if lab.startswith("P"):
        raise ValueError("fair_measure must be a Q label or 'traded' (P and Q are never summed in "
                         f"a mark; contract V11), got {lab!r}")
    return lab


def _realized_input(terms: VarSwapTerms, realized: Any, n_elapsed: Any,
                    n_exp: int) -> tuple[float, int, str, tuple[str, ...], str | None]:
    """(sigma^2_{0,t} in var pts on the elapsed basis, n_t, source, realized flags, divisor)."""
    if isinstance(realized, RealizedVariance):
        if realized.measure != "P":
            raise ValueError(f"realized_elapsed is labelled {realized.measure!r}: the realized leg is a "
                             "fixing of traded closes (label 'P' from realized_variance), not a "
                             "forecast (contract V11)")
        if realized.A != terms.A:
            raise ValueError(f"realized_elapsed was annualized with A={realized.A} but terms.A="
                             f"{terms.A}: the elapsed basis must match the contract's")
        if realized.N_exp is not None and realized.N_exp != n_exp:
            raise ValueError(f"realized_elapsed has N_exp={realized.N_exp} but terms.N_exp="
                             f"{n_exp}: the realized window belongs to another contract")
        n_t = realized.n_obs
        if n_elapsed is not None and _int_param(n_elapsed, "n_elapsed", lo=0) != n_t:
            raise ValueError(f"n_elapsed={n_elapsed} contradicts realized_elapsed.n_obs={n_t} "
                             "(pass None to use the object's count)")
        if n_t > n_exp:
            raise ValueError(f"n_elapsed = realized_elapsed.n_obs = {n_t} exceeds terms.N_exp="
                             f"{n_exp}")
        if realized.divisor == "actual" and n_t < n_exp:
            raise ValueError(f"realized_elapsed uses divisor='actual' with n_obs={n_t} < N_exp={n_exp}: "
                             "that is a final-settlement disruption policy (A / n on a short window) "
                             "the mark cannot apply (it weights by n_t / N_exp); settle with "
                             "notional.payoff on sqrt(realized_elapsed.var_points), or pass a "
                             "divisor='expected' object for a mid-life mark")
        return (realized.var_points_elapsed, n_t, "RealizedVariance", tuple(realized.flags),
                realized.divisor)
    s2 = _real_scalar(realized, "realized_elapsed")
    if s2 < 0.0:
        raise ValueError("realized_elapsed must be >= 0 (var pts on the elapsed basis), got "
                         f"{s2!r}")
    if n_elapsed is None:
        raise ValueError("n_elapsed is required when realized_elapsed is a float (sigma^2_(0,t) in "
                         "var pts on the elapsed basis A/n_t)")
    n_t = _int_param(n_elapsed, "n_elapsed", lo=0)
    if n_t > n_exp:
        raise ValueError(f"n_elapsed={n_t} must be in [0, N_exp={n_exp}]")
    return s2, n_t, "float", (), None


def _discount(discount: Any, tau_remaining: Any) -> tuple[float, str, float | None]:
    """(DF, source, tau) from a DF float or a curve observed at the mark date."""
    if isinstance(discount, DiscountCurve):
        if tau_remaining is None:
            raise ValueError("tau_remaining (calendar years to expiry, ACT/365F) is required "
                             "with a DiscountCurve discount (the curve is observed at the mark "
                             "date)")
        tau = _real_scalar(tau_remaining, "tau_remaining")
        if tau < 0.0:
            raise ValueError(f"tau_remaining must be >= 0, got {tau!r}")
        return float(discount.df(tau)), "curve", tau
    if tau_remaining is not None:
        raise ValueError("tau_remaining is only used with a DiscountCurve discount; a float "
                         "discount is already the remaining-period discount factor")
    try:
        df = _real_scalar(discount, "discount")
    except ValueError:
        raise ValueError("discount must be a finite discount factor in (0, inf) or a "
                         f"DiscountCurve, got {_short(discount)}") from None
    if not df > 0.0:
        raise ValueError(f"discount must be a discount factor in (0, inf), got {df!r}")
    return df, "float", None


def mark_variance_swap(terms: VarSwapTerms, *, realized_elapsed: Any, n_elapsed: Any = None,
                       fair_var_pts_remaining: Any, discount: Any, tau_remaining: Any = None,
                       fair_measure: str = "Q-model-free") -> VarSwapMark:
    """Mark-to-market of a seasoned variance swap (module docstring for equations, labels, the
    input policy and the point-in-time warnings).

    ``realized_elapsed``: a ``RealizedVariance`` (uses ``var_points_elapsed`` and ``n_obs``) or a
    float sigma^2_{0,t} in var pts on the elapsed basis A/n_t with ``n_elapsed``; never the
    contract-basis partial accrual ``RealizedVariance.var_points`` (VS-04).
    ``fair_var_pts_remaining``: K^2_{t,T} in var pts on the realized basis (VS-12).
    ``discount``: a DF float, or a ``DiscountCurve`` observed at the mark date with
    ``tau_remaining`` (calendar years to expiry).
    """
    if not isinstance(terms, VarSwapTerms):
        raise ValueError(f"terms must be a VarSwapTerms, got {_short(terms)}")
    n_exp = terms.n_expected
    if n_exp is None:
        raise ValueError("terms.N_exp is required to mark a swap (give N_exp or start / end dates "
                         "in VarSwapTerms)")
    fair_label = _fair_label(fair_measure)
    s2, n_t, source, realized_flags, realized_divisor = _realized_input(
        terms, realized_elapsed, n_elapsed, n_exp)
    fair = _real_scalar(fair_var_pts_remaining, "fair_var_pts_remaining", allow_nan=True)
    if fair < 0.0:
        raise ValueError(f"fair_var_pts_remaining must be >= 0 (var pts), got {fair!r}")
    df, df_source, tau = _discount(discount, tau_remaining)

    N_var = terms.N_var
    K2 = terms.strike_var_pts
    cap = terms.cap_level_var_pts
    w_el = n_t / n_exp
    w_rem = (n_exp - n_t) / n_exp
    flags: list[str] = []
    reason: str | None = None
    strike_leg = -N_var * df * K2
    if n_t == n_exp:                                   # expiry: the payoff (cap applied)
        s2_pay = s2
        if cap is not None and s2 > cap:
            s2_pay = cap
            flags.append("cap_applied")
        realized_leg = N_var * df * s2_pay
        remaining_leg = 0.0
        value = N_var * df * (s2_pay - K2)
        variance_vega = 0.0
        vol_vega = 0.0
        k_rem = _NAN if math.isnan(fair) else math.sqrt(fair)
    elif terms.capped:                                 # before expiry: needs vol-of-vol (P7)
        reason = CAP_REASON
        flags.append("cap_requires_vol_of_vol_model")
        realized_leg = N_var * df * w_el * s2
        remaining_leg = value = variance_vega = vol_vega = _NAN
        k_rem = _NAN if math.isnan(fair) else math.sqrt(fair)
    else:
        realized_leg = N_var * df * w_el * s2
        variance_vega = N_var * w_rem * df
        if math.isnan(fair):
            reason = FAIR_MISSING_REASON
            flags.append(FAIR_MISSING_REASON)
            remaining_leg = value = vol_vega = k_rem = _NAN
        else:
            k_rem = math.sqrt(fair)
            remaining_leg = N_var * df * w_rem * fair
            value = N_var * df * (w_el * s2 + w_rem * fair - K2)
            vol_vega = VOL_POINTS_PER_UNIT * (2.0 * k_rem * N_var * w_rem * df)

    cur = UNITS["usd"]
    measures = {
        # at expiry no fair-variance component enters the value (R2-VS-07a)
        "value": ("traded",) if n_t == n_exp else tuple(dict.fromkeys(("traded", fair_label))),
        "realized_leg": ("traded",),
        "remaining_leg": (fair_label,),
        "strike_leg": ("traded",),
        "variance_vega": (fair_label,),
        "vol_vega": (fair_label,),
    }
    units = {
        "value": f"{cur}: V_t = N_var DF [w sigma^2_(0,t) + w_rem K^2_(t,T) - K^2]",
        "realized_leg": f"{cur}: N_var DF (n_t / N_exp) sigma^2_(0,t), a traded fixing",
        "remaining_leg": f"{cur}: N_var DF ((N_exp - n_t) / N_exp) K^2_(t,T)",
        "strike_leg": f"{cur}: -N_var DF K^2 (the contract's fixed leg)",
        "variance_vega": (f"{UNITS['var_vega']}: N_var w_rem DF (V is linear in K^2_(t,T))"),
        "vol_vega": (f"{UNITS['vol_vega_raw']}: 100 x 2 K_(t,T) N_var w_rem DF; the derivative is "
                     "with respect to the model-free fair vol of the remaining period, not a "
                     "Black-Scholes sigma (VS-05, contract V12); per vol pt: "
                     "dlab.greeks.units.to_display(GreekVector(vega=vol_vega), spot=1.0)['vega']"),
        "weight_elapsed": f"{UNITS['weight']}: n_t / N_exp",
        "discount_factor": f"{UNITS['discount_factor']} (expiry settlement)",
    }
    diagnostics = {
        "reason": reason, "flags": tuple(flags), "n_elapsed": n_t, "N_exp": n_exp,
        "weight_remaining": w_rem, "realized_elapsed_var_pts": s2, "realized_source": source,
        "realized_flags": realized_flags, "realized_divisor": realized_divisor,
        "fair_var_pts_remaining": fair, "K_remaining_vol_pts": k_rem,
        "strike_var_pts": K2, "notional_variance": N_var, "cap_level_var_pts": cap,
        "discount_source": df_source, "tau_remaining": tau, "fair_measure": fair_label,
        "assumptions": (
            "sigma^2_(0,t) on the elapsed basis A/n_t (VS-04); K^2_(t,T) on the realized basis "
            "1e4 sigma^2_MF tau_cal A / N_rem (VS-12); a curve discount must be observed at the "
            "mark date (point-in-time); weekend and holiday variance is carried by the next "
            "close-to-close return"),
    }
    return VarSwapMark(value=value, realized_leg=realized_leg, remaining_leg=remaining_leg,
                       strike_leg=strike_leg, variance_vega=variance_vega, vol_vega=vol_vega,
                       weight_elapsed=w_el, discount_factor=df, measures=measures, units=units,
                       diagnostics=diagnostics)
