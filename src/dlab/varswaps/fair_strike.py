"""Variance-swap fair strike from the model-free strip, on the realized (session) basis [M].

Purpose
    Turn the model-free implied variance of ``dlab.measures`` (the one strip implementation,
    decision V5: ``mfiv_from_prices`` / ``mfiv_term_structure``; this module never re-implements
    SPEC_variance_swaps §3.4) into a variance-swap strike in contract units. Two steps, both here
    and nowhere else:
      1. the x1e4 adapter (ERRATA VS-13): ``dlab.measures`` returns decimal variance per year of
         the T passed; contract strikes are var pts;
      2. the basis reconciliation (ERRATA VS-04, VS-12; decision V10): the strip annualizes by the
         calendar tenor tau_cal (ACT/365F) while the swap's realized leg annualizes by A / N
         sessions, so the strike a swap should be struck at is the strip's total variance spread
         over the N_rem remaining session returns.

Equations (sigma^2_MF = ``mfiv.implied_variance``, decimal per calendar year of tau_cal)
    var_points_strip = 1e4 sigma^2_MF                         (strip basis, var pts)
    basis_ratio      = tau_cal A / N_rem
    var_points       = 1e4 sigma^2_MF tau_cal A / N_rem       (realized basis, var pts; VS-12)
                     = var_points_strip x basis_ratio
    vol_points       = sqrt(var_points)                       (realized basis, vol pts)
    The strip is sigma^2_MF = (2/T) sum dK_i Q_i / (K_i^2 DF) - (1/T)(F/K0 - 1)^2, so
    sigma^2_MF tau_cal is the strip's TOTAL variance, independent of T's day count: ``var_points``
    depends on the options only through that total and on N_rem. ``variance_decimal`` and
    ``var_points_strip`` are per year of the T given to the strip (calendar years by contract).
    Example (G08): sigma^2 .04, tau_cal 30/365, N_rem 21, A 252 -> 394.5205479452 var pts
    (19.8625413265 vol pts), -1.369863% vs the naive 400; quoting the session tenor as calendar
    years the other way round is the +1.388889% "inverse mismatch".
    ``var_points`` is the K^2_(t,T) that ``dlab.varswaps.mtm.mark_variance_swap`` expects as
    ``fair_var_pts_remaining`` (with ``fair_measure=FairStrike.measure``).

Assumption (V10, stated in ``diagnostics["assumption"]``)
    Variance accrues per session: weekend and holiday variance is carried by the next
    close-to-close return, so the strip's calendar total variance is spread evenly over the N_rem
    remaining returns. N_rem must count the session closes in (valuation date, expiry] from an
    explicit holiday list: ``dlab.varswaps.conventions.expected_observations(start, end,
    holidays)`` (= ``core.daycount.busdays_between(..., inclusive="end")``); no built-in calendar.

Routes
    ``fair_strike_from_mfiv(mfiv, *, N_rem, A)``: the adapter on an existing ``MFIVResult``
        (tau_cal = ``mfiv.T``).
    ``fair_strike_from_prices(K, call_prices, put_prices=None, *, T_cal, F, DF, N_rem, A,
        wing_extrapolation)``: ``mfiv_from_prices(K, C, P, T=T_cal, F=F, DF=DF)`` then the adapter.
        F and DF are exogenous (ERRATA VS-18, VS-23); ``put_prices=None`` synthesizes puts by
        parity (flag ``puts_from_parity``; ERRATA VS-10 hazard: pass directly priced puts).
    ``fair_strike_from_chain(snapshot, *, tau, N_rem, A, forward, filters, zero_bid_stop,
        wing_extrapolation, allow_american, parity_gate, parity_k, max_rel_spread)``:
        ``mfiv_term_structure(snapshot, taus=[tau], ...)`` (the normative chain order V7: quote
        filter with the spread rule off, put-call parity gate, forward, K0 / OTM selection, CBOE
        zero-bid walk, optional spread rule, strip), then the adapter. American guard: an American
        snapshot raises unless ``allow_american=True`` (flag ``american_quotes_european_strip``).
        Any expiry status other than "ok" (``forward_not_bracketed``, ``too_few_strikes``,
        ``nan_in_strip``, ``no_quotes``, ``parity_breach`` under ``parity_gate="raise"``,
        ``forward_unavailable``) raises ValueError naming the status. DF is the snapshot's flat
        e^{-r tau} (owner question §14 #32).

Measures (contract §0.5)
    ``measure`` is the MFIV implied-variance label: "Q-model-free", or "Q-model:bs_flat_edge"
    when ``wing_extrapolation="flat_edge_vol"`` adds the model-dependent flat-edge wing.
    ``diagnostics["error_var_points"]`` converts the strip's two signed error estimates to
    realized-basis var pts (truncation "Q-model:bs_flat_edge", discretization "Q-model-free";
    ERRATA VS-14, HP-20).

NaN and sign policy (L10; no silent failure)
    A NaN strip (MFIV status ``nan_in_strip``) or a NaN extrapolated value propagates: every
    variance field is NaN, flag ``fair_variance_nan`` and ``diagnostics["reason"]`` says why; the
    array routes do not raise, the chain route raises on a non-"ok" status (contract §4.4). A
    negative strip (possible on a coarse or badly centred grid) stays signed in var pts with flag
    ``negative_fair_variance``; ``vol_points`` is then NaN with a reason (never 0 or |x|). A basis
    ratio outside [0.5, 5] sets the heuristic flag ``basis_ratio_unusual`` (a tenor in days, or
    N_rem in another unit; legitimate ratios lie in [252/365, ~4.8] for A = 252 on a Mon-Fri
    calendar, the top end only across multi-day market closures); values are unchanged.

Input policy
    N_rem and A: integers >= 1 (bool, float and None refused). T_cal, F, DF: finite real numbers
    > 0. ``tau`` must equal one of the snapshot's expiries exactly. ``wing_extrapolation`` in
    ``dlab.measures.WING_POLICIES``. Strike and price arrays and the chain keywords are validated
    by ``dlab.measures``. Every refusal is a ValueError naming the argument.

Point-in-time
    A chain snapshot is observed at its ``asof``; N_rem must count the closes after that date
    (recorded in ``diagnostics["snapshot_asof"]``). The fair strike is a Q quantity from traded
    option quotes; it is never mixed with realized (P) variance here (the MTM does that, V11).

Sources: SPEC_variance_swaps §3.3, §3.4, §6.3, §7, §9; specs/COMPONENT_CATALOG.md VS.C04, VS.C06
    (VS.C05's smile-quadrature cross-check waits for vol.surface, P7; model prices use
    ``dlab.measures.log_contract_variance``); ERRATA VS-02, VS-03, VS-04, VS-10, VS-12, VS-13,
    VS-14, VS-18, VS-23, HP-09, HP-20; Phase 5 interface contract §0.3 V5, V7, V8, V10, §0.5, §4.4,
    §4.6, §14 #5, #30, #32; IMPLEMENTATION_PLAN §4 Phase 5 bullet 3. Tag [M].

Limitations
    One expiry per call (no 30-day interpolation; use ``dlab.measures.interpolate_total_variance``
    on a term structure first and build the MFIV for the target). The CBOE minute-based T, its
    min |C - P| forward and the VIX print itself are not reproduced (the CBOE worked example is
    data-gated, runbook §1). The strip is E^Q of continuous quadratic variation; with jumps or
    discrete monitoring it differs from E^Q of the swap's discrete sum (ERRATA VS-09, VS-19). A
    capped swap's fair strike is not the uncapped strip (cap pricing deferred to P7, VS.C13).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import validate_measure
from ..measures import WING_POLICIES, MFIVResult, mfiv_from_prices, mfiv_term_structure
from .conventions import (
    DEFAULT_ANNUALIZATION, UNITS, VAR_POINTS_PER_UNIT, _bool_param, _freeze, _int_param,
    _real_scalar, _short,
)

__all__ = ["FAIR_STRIKE_FLAGS", "FairStrike", "fair_strike_from_mfiv", "fair_strike_from_prices",
           "fair_strike_from_chain"]

#: flags this module adds to the MFIV flags it passes through
FAIR_STRIKE_FLAGS = ("fair_variance_nan", "negative_fair_variance", "basis_ratio_unusual")

#: heuristic band of the basis ratio tau_cal A / N_rem outside which ``basis_ratio_unusual`` is set
_RATIO_BAND = (0.5, 5.0)

_FLOATS = ("variance_decimal", "var_points_strip", "var_points", "vol_points", "tau_cal",
           "basis_ratio")

_ASSUMPTION = (
    "variance accrues per session: weekend and holiday variance is carried by the next "
    "close-to-close return, so the strip's calendar total variance sigma^2_MF tau_cal is spread "
    "evenly over the N_rem remaining returns, each annualized by A (ERRATA VS-04, VS-12; contract "
    "V10); N_rem counts the session closes in (valuation date, expiry] from an explicit holiday "
    "list (expected_observations / busdays_between inclusive='end')")

_UNITS = MappingProxyType({
    "variance_decimal": ("decimal variance per calendar year: sigma^2_MF annualized over tau_cal "
                         "(ACT/365F), as returned by dlab.measures"),
    "var_points_strip": f"{UNITS['var_pts']}; strip basis 1e4 sigma^2_MF (per calendar year)",
    "var_points": (f"{UNITS['var_pts']}; realized (session) basis 1e4 sigma^2_MF tau_cal A / "
                   "N_rem (ERRATA VS-12): the K^2_(t,T) of mark_variance_swap"),
    "vol_points": f"{UNITS['vol_pts']}; realized basis, sqrt(var_points)",
    "tau_cal": f"{UNITS['tau_cal']}: the strip tenor (MFIVResult.T)",
    "A": UNITS["annualization"],
    "N_rem": f"{UNITS['observations']} remaining in (valuation date, expiry]",
    "basis_ratio": "dimensionless: tau_cal A / N_rem (var_points / var_points_strip)",
    "mfiv": "MFIVResult of dlab.measures (decimal variance per year of T; its own units mapping)",
    "measure": "text label: the MFIV implied-variance label",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class FairStrike:
    """Variance-swap fair strike of one expiry (module docstring for the equations).

    variance_decimal (sigma^2_MF per calendar year), var_points_strip (1e4 sigma^2_MF), var_points
    (realized basis 1e4 sigma^2_MF tau_cal A / N_rem), vol_points (sqrt(var_points)), tau_cal, A,
    N_rem, basis_ratio (tau_cal A / N_rem), mfiv (the wrapped ``MFIVResult``), measure (its
    implied-variance label), units, diagnostics (assumption, flags, reason, strip summary, errors
    in var pts; on the chain route the per-expiry filter / parity / CBOE counts). Floats are
    Python floats, A and N_rem ints, mappings read-only; frozen, eq=False.
    """

    variance_decimal: float
    var_points_strip: float
    var_points: float
    vol_points: float
    tau_cal: float
    A: int
    N_rem: int
    basis_ratio: float
    mfiv: MFIVResult
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in _FLOATS:
            put(self, f, float(getattr(self, f)))
        put(self, "A", _int_param(self.A, "FairStrike.A"))
        put(self, "N_rem", _int_param(self.N_rem, "FairStrike.N_rem"))
        if not isinstance(self.mfiv, MFIVResult):
            raise ValueError(f"FairStrike.mfiv must be an MFIVResult, got {_short(self.mfiv)}")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(k): str(v) for k, v in self.units.items()}))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _counts(N_rem: Any, A: Any) -> tuple[int, int]:
    return _int_param(N_rem, "N_rem"), _int_param(A, "A")


def _positive(x: Any, name: str) -> float:
    v = _real_scalar(x, name)
    if not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    return v


def _wing(w: Any) -> str:
    if not (isinstance(w, str) and w in WING_POLICIES):
        raise ValueError(f"wing_extrapolation must be one of {WING_POLICIES}, got {_short(w)}")
    return w


# --------------------------------------------------------------------------------------------- #
# the adapter (the only place the x1e4 factor and the basis conversion are applied)
# --------------------------------------------------------------------------------------------- #
def _build(mfiv: MFIVResult, *, N_rem: int, A: int, source: str,
           extra: Mapping[str, Any] | None = None) -> FairStrike:
    iv = float(mfiv.implied_variance)
    tau = float(mfiv.T)
    label = mfiv.measures["implied_variance"][0]
    ratio = tau * A / N_rem
    vp_strip = VAR_POINTS_PER_UNIT * iv
    vp = vp_strip * ratio
    md = mfiv.diagnostics
    status = str(md.get("status", "ok"))
    flags = list(md.get("flags", ()))
    reason: str | None = None
    if math.isnan(vp):
        flags.append("fair_variance_nan")
        vol = math.nan
        if status != "ok":
            reason = f"{status}: {md.get('nan_reason')}"
        else:
            reason = ("implied_variance is NaN (the extrapolated wing failed: "
                      f"{md.get('truncation_reason')})")
    elif vp < 0.0:
        flags.append("negative_fair_variance")
        vol = math.nan
        reason = (f"negative fair variance {vp!r} var pts (a coarse or badly centred strip): "
                  "vol_points is undefined")
    else:
        vol = math.sqrt(vp)
    lo, hi = _RATIO_BAND
    if not (lo <= ratio <= hi):
        flags.append("basis_ratio_unusual")
    scale = VAR_POINTS_PER_UNIT * ratio
    diagnostics: dict[str, Any] = {
        "source": source,
        "reason": reason,
        "flags": tuple(dict.fromkeys(flags)),
        "mfiv_status": status,
        "assumption": _ASSUMPTION,
        "naive_relative_difference": ratio - 1.0,
        "inverse_mismatch": 1.0 / ratio - 1.0,
        "K0": mfiv.K0, "F": mfiv.F, "DF": mfiv.DF, "forward_source": mfiv.forward_source,
        "strike_min": float(mfiv.strikes[0]), "strike_max": float(mfiv.strikes[-1]),
        "n_strikes": mfiv.n_strikes,
        "coverage_lo": mfiv.coverage_lo, "coverage_hi": mfiv.coverage_hi,
        "edge_share_lo": mfiv.edge_share_lo, "edge_share_hi": mfiv.edge_share_hi,
        "error_var_points": {"truncation": mfiv.truncation_estimate * scale,
                             "discretization": mfiv.discretization_estimate * scale},
        "error_measures": {"truncation": mfiv.measures["truncation_estimate"][0],
                           "discretization": mfiv.measures["discretization_estimate"][0]},
        "wing_extrapolation": mfiv.wing_extrapolation,
        "equation": "var_points = 1e4 sigma^2_MF tau_cal A / N_rem (ERRATA VS-12)",
    }
    if extra:
        diagnostics.update(extra)
    return FairStrike(variance_decimal=iv, var_points_strip=vp_strip, var_points=vp,
                      vol_points=vol, tau_cal=tau, A=A, N_rem=N_rem, basis_ratio=ratio,
                      mfiv=mfiv, measure=label, units=_UNITS, diagnostics=diagnostics)


def fair_strike_from_mfiv(mfiv: MFIVResult, *, N_rem: int,
                          A: int = DEFAULT_ANNUALIZATION) -> FairStrike:
    """The x1e4 adapter and basis reconciliation on an ``MFIVResult`` (module docstring):
    var_points = 1e4 sigma^2_MF tau_cal A / N_rem with tau_cal = ``mfiv.T`` (calendar years).

    ``N_rem``: the remaining session returns in (valuation date, expiry] (int >= 1; e.g.
    ``expected_observations(start, end, holidays)``). ``A``: sessions per year (int >= 1).
    A NaN or negative MFIV propagates as documented (no raise).
    """
    if not isinstance(mfiv, MFIVResult):
        raise ValueError("mfiv must be a dlab.measures.MFIVResult (one expiry), got "
                         f"{type(mfiv).__name__}")
    N_rem, A = _counts(N_rem, A)
    return _build(mfiv, N_rem=N_rem, A=A, source="mfiv")


def fair_strike_from_prices(K: Any, call_prices: Any, put_prices: Any = None, *, T_cal: Any,
                            F: Any, DF: Any, N_rem: int, A: int = DEFAULT_ANNUALIZATION,
                            wing_extrapolation: str = "none") -> FairStrike:
    """Fair strike from one expiry's strike strip: ``dlab.measures.mfiv_from_prices(K,
    call_prices, put_prices, T=T_cal, F=F, DF=DF, wing_extrapolation=...)`` then the adapter.

    ``K``: strictly ascending strikes bracketing F (>= 5). ``call_prices`` / ``put_prices``:
    present-value prices aligned with K (NaN = missing propagates; ``put_prices=None`` uses parity
    puts, flagged; ERRATA VS-10 hazard). ``T_cal``: calendar years to expiry (ACT/365F, > 0).
    ``F``, ``DF``: exogenous forward and discount factor (> 0). ``N_rem``, ``A``: as in
    ``fair_strike_from_mfiv``. ``wing_extrapolation``: "none" (model-free, default) or
    "flat_edge_vol" (label "Q-model:bs_flat_edge").
    """
    N_rem, A = _counts(N_rem, A)
    T_cal = _positive(T_cal, "T_cal")
    F = _positive(F, "F")
    DF = _positive(DF, "DF")
    wing = _wing(wing_extrapolation)
    res = mfiv_from_prices(K, call_prices, put_prices, T=T_cal, F=F, DF=DF,
                           wing_extrapolation=wing)
    return _build(res, N_rem=N_rem, A=A, source="prices")


_STATUS_HINTS = {
    "forward_not_bracketed": "the surviving strikes do not bracket the forward",
    "too_few_strikes": "fewer than 5 strikes survive the filters and the CBOE zero-bid walk",
    "nan_in_strip": "a selected OTM price is NaN",
    "no_quotes": "no quote of the expiry survives the quote filter",
    "parity_breach": ("put-call parity is breached at some strike and parity_gate='raise' "
                      "(use 'flag' to report or 'drop' to remove the breaching strikes)"),
    "forward_unavailable": "the OLS parity forward fit is not 'ok' for this expiry",
    "truncation_unavailable": ("wing_extrapolation='flat_edge_vol' and an edge implied vol failed, "
                               "so the truncation estimate and the extrapolated total are NaN (the "
                               "model-free strip is unaffected: use wing_extrapolation='none')"),
}


def fair_strike_from_chain(snapshot: Any, *, tau: Any, N_rem: int,
                           A: int = DEFAULT_ANNUALIZATION, forward: Any = "snapshot",
                           filters: Any = None, zero_bid_stop: int = 2,
                           wing_extrapolation: str = "none", allow_american: bool = False,
                           parity_gate: str = "flag", parity_k: float = 1.0,
                           max_rel_spread: Any = None) -> FairStrike:
    """Fair strike of one expiry of an ``OptionChainSnapshot``: ``dlab.measures.
    mfiv_term_structure(snapshot, taus=[tau], ...)`` (chain order V7, keywords passed unchanged)
    then the adapter.

    ``tau``: one of ``snapshot.expiries`` exactly (years, ACT/365F). ``N_rem``: session closes in
    (snapshot asof date, expiry] (int >= 1). ``allow_american``: an American snapshot raises
    unless True (then flag ``american_quotes_european_strip``). ``parity_gate``: "flag"
    (default), "drop" or "raise". A non-"ok" expiry status raises ValueError naming the status.
    """
    from ..data.schemas import OptionChainSnapshot   # lazy: dlab.data is a heavier import

    N_rem, A = _counts(N_rem, A)
    if not isinstance(snapshot, OptionChainSnapshot):
        raise ValueError("snapshot must be a dlab.data.OptionChainSnapshot, got "
                         f"{type(snapshot).__name__}")
    allow_american = _bool_param(allow_american, "allow_american")
    wing = _wing(wing_extrapolation)
    if snapshot.style == "american" and not allow_american:
        raise ValueError("snapshot style is 'american': the model-free strip assumes European "
                         "quotes (early-exercise premia bias the fair strike); pass "
                         "allow_american=True to strip them anyway (flag "
                         "american_quotes_european_strip)")
    if np.ndim(tau) != 0 or isinstance(tau, str):
        raise ValueError(f"tau must be one expiry (years) of the snapshot, got {_short(tau)}")
    t = _positive(tau, "tau")
    expiries = snapshot.expiries
    if not np.any(expiries == t):
        raise ValueError(f"tau={t!r} is not an expiry of the snapshot (exact match required; "
                         f"expiries: {expiries.tolist()})")
    ts = mfiv_term_structure(snapshot, taus=[t], forward=forward, filters=filters,
                             zero_bid_stop=zero_bid_stop, wing_extrapolation=wing,
                             allow_american=allow_american, parity_gate=parity_gate,
                             parity_k=parity_k, max_rel_spread=max_rel_spread)
    status = str(ts.status[0])
    chain_diag = ts.diagnostics["expiries"][0]
    if status != "ok":
        detail = _STATUS_HINTS.get(status, "see the term structure diagnostics")
        extra = ""
        if status == "parity_breach":
            extra = (f" ({chain_diag['parity_n_breach']} of {chain_diag['parity_n_pairs']} pairs "
                     f"breach; max |residual| {chain_diag['parity_max_abs']!r})")
        elif status == "truncation_unavailable" and ts.results[0] is not None:
            extra = f" ({ts.results[0].diagnostics.get('nan_reason')})"
        raise ValueError(f"fair_strike_from_chain: expiry tau={t!r} has MFIV status "
                         f"{status!r}: {detail}{extra}; no fair strike is returned")
    res = ts.results[0]
    settings = {k: ts.diagnostics[k] for k in ("forward", "filters", "parity_gate", "parity_k",
                                               "zero_bid_stop", "max_rel_spread",
                                               "wing_extrapolation", "style")}
    extra_diag = {"tau": t, "snapshot_asof": str(snapshot.asof),
                  "underlying": snapshot.underlying, "chain": chain_diag,
                  "chain_settings": settings}
    return _build(res, N_rem=N_rem, A=A, source="chain", extra=extra_diag)
