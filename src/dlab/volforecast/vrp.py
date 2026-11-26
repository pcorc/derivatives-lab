"""The variance risk premium on matched total variance: model-free implied variance minus a P-forecast [M]
(``vrp_constant_maturity`` and ``vrp_rows`` [X]).

Purpose
    The one sanctioned Q-minus-P difference of dlab (contract VF13): the implied leg is the model-free implied
    variance of ``dlab.measures`` (wrapped, never re-implemented: V5), the realized leg the TOTAL forecast
    variance over the same expiry from a ``PForecastProvider`` (VF12). Results carry both labels in ``measures``
    (like Algorithm E's fear ratio); never a single label.

Equations (per expiry e; ERRATA HP-21, GV-15)
    tau_e      = the MFIV tenor (``MFIVTermStructure.tau`` or ``MFIVResult.T``; ACT/365F years), used on BOTH legs
    n_e        = sessions in (asof, expiry_e] (``settlement="pm"``); n_e - 1 for ``"am"`` (settled on the expiry
                 morning: the expiry-day close-to-close session is excluded)
    TV_e       = forecast total variance over the n_e sessions after asof, all from ONE provider forecast
                 (``base.provider_total_variance``; a stale origin g <= ``max_stale_sessions`` is bridged by
                 total_at(g + n) - total_at(g), VF12)
    mfiv_total = mfiv tau;   forecast_annualized = TV / tau
    vrp_total  = mfiv tau - TV;   vrp = mfiv - TV / tau     (same tau on both legs)
    vrp_vol_points = VOL_POINTS (sqrt(mfiv) - sqrt(TV / tau))
    bs_atm_iv2 = iv^2 of optional traded ATM IVs, with the labelled diagnostic vrp_bs = iv^2 - TV / tau.
    Constant maturity [X]: mfiv = ``measures.interpolate_total_variance(term, days / DAYS_PER_YEAR)``, expiry =
    asof + days (calendar), tau = days / DAYS_PER_YEAR.

Checks (ValueError, before any provider call)
    * |tau_e - year_fraction(asof, expiry_e)| > one calendar day raises naming ``expiries`` (and the offending
      ones): a misordered or shifted expiries list can never pair n_e with the wrong tau_e. An instant-based tau
      measured to a settlement time passes within the day.
    * ``mfiv_asof`` (required): the session of the chain snapshot the MFIV came from; ``session_date(mfiv_asof,
      allow_instant=True) != asof`` raises naming ``mfiv_asof`` (a stale strip is never paired with a fresh
      forecast).
    * ``asof`` and ``expiries`` are session dates (an intraday asof raises); an expiry before asof raises naming
      ``expiries``.

Status per expiry
    ``"ok"``; ``"mfiv_<code>"`` (the MFIV status is not ok: implied-leg and VRP values NaN, the P leg reported);
    ``"no_sessions"`` (n_e = 0: TV = 0, flagged); ``"forecast_<code>"`` (a NaN / negative forecast total: P-leg and
    VRP values NaN).

Units
    mfiv, forecast_annualized, vrp, bs_atm_iv2: decimal variance per year of ACT/365F tau; mfiv_total,
    forecast_total, vrp_total: decimal^2 over (asof, expiry]; vrp_vol_points: vol points (VOL_POINTS per unit of
    decimal vol); tau ACT/365F years; n_sessions sessions.

Labels (contract §0.5)
    mfiv, mfiv_total, tau -> the MFIV implied-variance label (``"Q-model-free"`` or ``"Q-model:bs_flat_edge"``);
    forecast_total, forecast_annualized, n_sessions -> (``"P-forecast:<id>"``,); vrp, vrp_total, vrp_vol_points ->
    (MFIV label, P-forecast label); bs_atm_iv2 -> ("traded",). Coordinates carry the label of the leg they come
    from, so every numeric field has a ``measures`` entry (HP.C11 "no row without a measure tag").

Point in time
    The P leg comes only from ``provider.forecast(asof, ...)`` (a ``ModelProvider`` sees data <= asof only);
    ``diagnostics`` records the forecast origin, the gap, ``stale_origin``, ``point_in_time`` and ``lookahead``.

Sources: Phase 6 interface contract §0.1 (V5), §0.3 VF12, VF13, §0.5, §6.2, §6.3; SPEC_heston_pq_box_rates §3.6, §5,
    §6 A7 (VRP, PForecastProvider); SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9 (VRP); specs/COMPONENT_CATALOG.md
    HP.C11 (monitor rows), VS.C15; docs/conventions.md §1, §4; ERRATA HP-21 (matched total variance, same tau),
    GV-15 (sessions vs calendar time), VS-14 / HP-20 (strip discretization bias). Tags [M]; constant maturity and
    rows [X].

Limitations
    * The implied leg's own errors (strike truncation, discretization O(dK^2), parity puts) are those of
      ``dlab.measures``; the VRP adds none and corrects none.
    * ``vrp_bs`` (traded ATM IV^2 minus the forecast) is a labelled diagnostic, not a VRP: ATM IV^2 is not the
      risk-neutral expected variance.
    * The ex-post (realized) leg, SQL persistence and the nightly batch are out of scope (contract §14).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.daycount import DAYS_PER_YEAR, busdays_between, year_fraction
from ..core.result import validate_measure
from ..measures import MFIVResult, MFIVTermStructure, interpolate_total_variance
from .base import VOL_POINTS, _freeze, provider_total_variance, session_date

__all__ = ["SETTLEMENTS", "VRPResult", "VRPRows", "vrp_term_structure", "vrp_constant_maturity", "vrp_rows"]

#: settlement conventions: "pm" (close of the expiry session), "am" (expiry morning; that session excluded)
SETTLEMENTS: tuple[str, ...] = ("pm", "am")
_DAY_SLACK = 1e-12
#: the VF12 default for the stale-origin bridge (``base.expected_total_variance``); used by the constant maturity
_MAX_STALE_DEFAULT = 3

_UNITS: Mapping[str, str] = MappingProxyType({
    "asof": "session date (numpy datetime64[D])",
    "expiry": "session dates (numpy datetime64[D])",
    "tau": "ACT/365F years (the MFIV tenor, used on both legs)",
    "n_sessions": "close-to-close sessions forecast for each expiry",
    "mfiv": "decimal variance per year of tau (model-free implied variance)",
    "mfiv_total": "decimal^2 over (asof, expiry] (mfiv * tau)",
    "forecast_total": "decimal^2 over (asof, expiry] (sum of per-session forecast variances)",
    "forecast_annualized": "decimal variance per year of tau (forecast_total / tau)",
    "vrp": "decimal variance per year of tau (mfiv - forecast_total / tau)",
    "vrp_total": "decimal^2 over (asof, expiry] (mfiv * tau - forecast_total)",
    "vrp_vol_points": "vol points (VOL_POINTS per unit decimal vol: sqrt(mfiv) - sqrt(forecast_total / tau))",
    "bs_atm_iv2": "decimal variance per year (square of the traded ATM Black-Scholes IV)",
    "status": "text code per expiry",
})

_ROW_UNITS: Mapping[str, str] = MappingProxyType({
    "asof": _UNITS["asof"], "expiry": _UNITS["expiry"], "tau": _UNITS["tau"], "n_sessions": _UNITS["n_sessions"],
    "mfiv": _UNITS["mfiv"], "p_forecast_total": _UNITS["forecast_total"], "vrp": _UNITS["vrp"],
    "vrp_vol_points": _UNITS["vrp_vol_points"], "status": _UNITS["status"],
})


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _check_provider(provider: Any) -> str:
    """The provider's id; ValueError naming ``provider`` unless it implements ``PForecastProvider``."""
    pid = getattr(provider, "provider_id", None)
    if not isinstance(pid, str) or not pid or not callable(getattr(provider, "forecast", None)):
        raise ValueError("provider must implement PForecastProvider (a non-empty str provider_id and "
                         f"forecast(asof, horizon_sessions) -> ForecastResult), got {_short(provider)}")
    return pid


def _ro(a: Any, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, kw_only=True, eq=False)
class VRPResult:
    """VRP term structure at one asof (module docstring for the equations, statuses, units and labels).

    Arrays (E,) per expiry, read-only: expiry, tau, n_sessions, mfiv, mfiv_total, forecast_total,
    forecast_annualized, vrp, vrp_total, vrp_vol_points, bs_atm_iv2 (or None), status. ``provider_id``,
    ``forecast_model_id``, ``mfiv_label``; mixed ``measures`` (no single ``measure``); ``diagnostics``:
    settlement, n_sessions_pm, mfiv_asof, tau_mismatch_days, origin, gap_sessions, stale_origin,
    horizon_requested, point_in_time, lookahead, mfiv_status, provider_status, vrp_bs, status_counts.
    """

    asof: Any
    expiry: np.ndarray
    tau: np.ndarray
    n_sessions: np.ndarray
    mfiv: np.ndarray
    mfiv_total: np.ndarray
    forecast_total: np.ndarray
    forecast_annualized: np.ndarray
    vrp: np.ndarray
    vrp_total: np.ndarray
    vrp_vol_points: np.ndarray
    bs_atm_iv2: np.ndarray | None
    status: np.ndarray
    provider_id: str
    forecast_model_id: str
    mfiv_label: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "expiry", _ro(self.expiry, "datetime64[D]"))
        put(self, "n_sessions", _ro(self.n_sessions, np.int64))
        for f in ("tau", "mfiv", "mfiv_total", "forecast_total", "forecast_annualized", "vrp", "vrp_total",
                  "vrp_vol_points"):
            put(self, f, _ro(getattr(self, f)))
        if self.bs_atm_iv2 is not None:
            put(self, "bs_atm_iv2", _ro(self.bs_atm_iv2))
        put(self, "status", _ro([str(s) for s in self.status], str))
        measures = {k: tuple(validate_measure(x) for x in v) for k, v in self.measures.items()}
        put(self, "measures", _freeze(measures))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


@dataclass(frozen=True, kw_only=True, eq=False)
class VRPRows:
    """HP.C11 monitor rows: one row per (asof, expiry) (pure; persistence is application layer, contract §14).

    Columns (m,) read-only: asof, expiry, tau, n_sessions, mfiv, p_forecast_total, vrp, vrp_vol_points, status;
    ``provider_id``, ``forecast_model_id``; mixed ``measures`` per column (the MFIV labels seen, in order of
    first appearance, and the forecast label); ``diagnostics["per_asof"]`` holds each asof's forecast origin,
    gap, stale flag and point-in-time flag.
    """

    asof: np.ndarray
    expiry: np.ndarray
    tau: np.ndarray
    n_sessions: np.ndarray
    mfiv: np.ndarray
    p_forecast_total: np.ndarray
    vrp: np.ndarray
    vrp_vol_points: np.ndarray
    status: np.ndarray
    provider_id: str
    forecast_model_id: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "asof", _ro(self.asof, "datetime64[D]"))
        put(self, "expiry", _ro(self.expiry, "datetime64[D]"))
        put(self, "n_sessions", _ro(self.n_sessions, np.int64))
        for f in ("tau", "mfiv", "p_forecast_total", "vrp", "vrp_vol_points"):
            put(self, f, _ro(getattr(self, f)))
        put(self, "status", _ro([str(s) for s in self.status], str))
        measures = {k: tuple(validate_measure(x) for x in v) for k, v in self.measures.items()}
        put(self, "measures", _freeze(measures))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


# --------------------------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------------------------- #
def _mfiv_leg(mfiv: Any) -> tuple[np.ndarray, np.ndarray, list[str], str]:
    """(tau, implied variance, status codes, label) of a term structure or a sequence of MFIVResult."""
    if isinstance(mfiv, MFIVTermStructure):
        lab = mfiv.measures.get("implied_variance", ())
        if len(lab) != 1:
            raise ValueError(f"mfiv: the term structure must carry one implied-variance label, got {lab!r}")
        return (np.array(mfiv.tau, dtype=np.float64), np.array(mfiv.implied_variance, dtype=np.float64),
                [str(s) for s in mfiv.status], str(lab[0]))
    if isinstance(mfiv, (str, bytes)) or not isinstance(mfiv, Sequence) or len(mfiv) == 0:
        raise ValueError(f"mfiv must be an MFIVTermStructure or a non-empty sequence of MFIVResult, got "
                         f"{_short(mfiv)}")
    taus, ivs, status, labels = [], [], [], set()
    for i, r in enumerate(mfiv):
        if not isinstance(r, MFIVResult):
            raise ValueError(f"mfiv[{i}] must be an MFIVResult, got {_short(r)}")
        taus.append(float(r.T))
        ivs.append(float(r.implied_variance))
        status.append(str(r.diagnostics.get("status", "ok")))
        labels.update(r.measures.get("implied_variance", ()))
    if len(labels) != 1:
        raise ValueError(f"mfiv: the MFIV results must share one implied-variance label (one wing policy), got "
                         f"{sorted(labels)}")
    return np.array(taus), np.array(ivs), status, labels.pop()


def _expiries(expiries: Any, E: int) -> np.ndarray:
    if isinstance(expiries, (str, bytes)) or not hasattr(expiries, "__len__"):
        raise ValueError(f"expiries must be a sequence of session dates (one per MFIV expiry), got {_short(expiries)}")
    if len(expiries) != E:
        raise ValueError(f"expiries must hold one session date per MFIV expiry ({E}), got {len(expiries)}")
    return np.array([session_date(e, "expiries") for e in expiries], dtype="datetime64[D]")


def _settlement(x: Any) -> str:
    if not isinstance(x, str) or x not in SETTLEMENTS:
        raise ValueError(f"settlement must be one of {SETTLEMENTS}, got {_short(x)}")
    return x


def _bs_iv(x: Any, E: int) -> np.ndarray | None:
    if x is None:
        return None
    raw = np.asarray(x)
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"bs_atm_iv must hold real numbers (decimal vols), got {_short(x)}")
    iv = np.atleast_1d(np.array(raw, dtype=np.float64))
    if iv.ndim != 1 or iv.size != E:
        raise ValueError(f"bs_atm_iv must hold one traded ATM IV per expiry ({E}), got shape {raw.shape}")
    if np.isinf(iv).any():
        raise ValueError("bs_atm_iv must not contain +/-inf (contract §0.2 D-inf)")
    if (~np.isnan(iv) & (iv < 0.0)).any():
        raise ValueError("bs_atm_iv must be >= 0 (decimal Black-Scholes vols)")
    return iv


def _max_stale(x: Any) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or int(x) < 0:
        raise ValueError(f"max_stale_sessions must be an int >= 0, got {_short(x)}")
    return int(x)


# --------------------------------------------------------------------------------------------- #
# core
# --------------------------------------------------------------------------------------------- #
def _core(*, asof: np.datetime64, expiry: np.ndarray, tau: np.ndarray, iv: np.ndarray, mstatus: list[str],
          mlabel: str, provider: Any, pid: str, holidays: Any, weekmask: str, settlement: str, max_stale: int,
          bs_iv: np.ndarray | None, extra: dict[str, Any]) -> VRPResult:
    n_pm = np.array([int(busdays_between(asof, e, holidays, weekmask=weekmask, inclusive="end")) for e in expiry],
                    dtype=np.int64)
    n = np.maximum(n_pm - 1, 0) if settlement == "am" else n_pm.copy()
    tv, info = provider_total_variance(provider, asof, n, holidays=holidays, weekmask=weekmask,
                                       max_stale_sessions=max_stale)
    tv = np.array(tv, dtype=np.float64)
    pstatus = list(info["status"])
    model_id = info.get("forecast_model_id")
    flabel = info.get("measure") or ("P-forecast:" + pid)
    if model_id is None:
        model_id = pid
    E = tau.size
    status: list[str] = []
    m_ok = np.array([s == "ok" for s in mstatus]) & np.isfinite(iv)
    p_ok = np.array([s in ("ok", "no_sessions") for s in pstatus])
    for e in range(E):
        if not m_ok[e]:
            status.append("mfiv_" + (mstatus[e] if mstatus[e] != "ok" else "nan_implied_variance"))
        elif pstatus[e] == "no_sessions":
            status.append("no_sessions")
        elif not p_ok[e]:
            status.append("forecast_" + pstatus[e])
        else:
            status.append("ok")
    mf = np.where(m_ok, iv, np.nan)
    tvv = np.where(p_ok, tv, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        fa = tvv / tau
        mtot = mf * tau
        vtot = mtot - tvv
        v = mf - fa
        vp = VOL_POINTS * (np.sqrt(mf) - np.sqrt(fa))
    vrp_bs = None
    iv2 = None
    if bs_iv is not None:
        iv2 = bs_iv * bs_iv
        with np.errstate(invalid="ignore"):
            vrp_bs = iv2 - fa
    both = (mlabel, flabel)
    measures: dict[str, tuple[str, ...]] = {
        "tau": (mlabel,), "mfiv": (mlabel,), "mfiv_total": (mlabel,),
        "n_sessions": (flabel,), "forecast_total": (flabel,), "forecast_annualized": (flabel,),
        "vrp": both, "vrp_total": both, "vrp_vol_points": both,
    }
    if iv2 is not None:
        measures["bs_atm_iv2"] = ("traded",)
    counts: dict[str, int] = {}
    for s in status:
        counts[s] = counts.get(s, 0) + 1
    diag = {
        **extra, "settlement": settlement, "n_sessions_pm": tuple(int(k) for k in n_pm), "origin": info["origin"],
        "gap_sessions": info["gap_sessions"], "stale_origin": info["stale_origin"],
        "horizon_requested": info["horizon_requested"], "point_in_time": info["point_in_time"],
        "lookahead": info["lookahead"], "mfiv_status": tuple(mstatus), "provider_status": tuple(pstatus),
        "status_counts": counts, "forecast_label": flabel,
        "vrp_bs": vrp_bs, "vrp_bs_note": None if vrp_bs is None else
        "traded ATM IV^2 minus the forecast: a labelled diagnostic (('traded',), P-forecast), not a VRP",
        "n_vol_points_nan": int(np.count_nonzero(np.isnan(vp) & np.isfinite(v))),
    }
    return VRPResult(asof=asof, expiry=expiry, tau=tau, n_sessions=n, mfiv=mf, mfiv_total=mtot, forecast_total=tvv,
                     forecast_annualized=fa, vrp=v, vrp_total=vtot, vrp_vol_points=vp, bs_atm_iv2=iv2,
                     status=status, provider_id=pid, forecast_model_id=str(model_id), mfiv_label=mlabel,
                     measures=measures, units=_UNITS, diagnostics=diag)


def _check_mfiv_asof(mfiv_asof: Any, a: np.datetime64) -> np.datetime64:
    m = session_date(mfiv_asof, "mfiv_asof", allow_instant=True)
    if m != a:
        raise ValueError(f"mfiv_asof {m} is not the asof session {a}: the MFIV strip must come from the asof "
                         "chain snapshot (a stale strip is never paired with a fresh forecast; contract §6.2)")
    return m


def vrp_term_structure(mfiv: Any, provider: Any, *, asof: Any, expiries: Any, mfiv_asof: Any, holidays: Any = (),
                       weekmask: str = "1111100", settlement: str = "pm", max_stale_sessions: Any = 3,
                       bs_atm_iv: Any = None) -> VRPResult:
    """VRP per expiry: MFIV minus the provider's total forecast variance on the same tau (module docstring).

    ``mfiv``: an ``MFIVTermStructure`` (tau from it) or a sequence of ``MFIVResult`` (tau = each ``T``; one
    label). ``provider``: a ``PForecastProvider``. ``asof``: the session date; ``expiries``: one session date per
    MFIV expiry, each within one calendar day of its tau (else ValueError naming ``expiries``); ``mfiv_asof``
    (required): the snapshot instant / date, on the asof session (else ValueError naming ``mfiv_asof``).
    ``settlement`` "pm" | "am"; ``max_stale_sessions`` as ``base.expected_total_variance``; ``bs_atm_iv``
    optional traded ATM IVs (one per expiry). Every TV_e comes from one provider forecast. Returns a
    ``VRPResult`` (outside R1).
    """
    tau, iv, mstatus, mlabel = _mfiv_leg(mfiv)
    pid = _check_provider(provider)
    a = session_date(asof, "asof")
    m = _check_mfiv_asof(mfiv_asof, a)
    exp = _expiries(expiries, tau.size)
    before = exp < a
    if before.any():
        raise ValueError(f"expiries {[str(e) for e in exp[before]]} are before asof {a}")
    yf = np.array([float(year_fraction(a, e)) for e in exp])
    gap = np.abs(tau - yf)
    off = gap > 1.0 / DAYS_PER_YEAR + _DAY_SLACK
    if off.any():
        bad = [f"{exp[i]} (tau {tau[i]:.6f} vs year_fraction {yf[i]:.6f})" for i in np.flatnonzero(off)]
        raise ValueError(f"expiries do not match the MFIV tenors within one calendar day: {', '.join(bad)} (a "
                         "misordered or shifted expiries list would pair sessions with the wrong tau)")
    st = _settlement(settlement)
    ms = _max_stale(max_stale_sessions)
    bs_iv = _bs_iv(bs_atm_iv, tau.size)
    extra = {"mfiv_asof": m, "tau_mismatch_days": float(np.max(gap) * DAYS_PER_YEAR) if gap.size else 0.0}
    return _core(asof=a, expiry=exp, tau=tau, iv=iv, mstatus=mstatus, mlabel=mlabel, provider=provider, pid=pid,
                 holidays=holidays, weekmask=weekmask, settlement=st, max_stale=ms, bs_iv=bs_iv, extra=extra)


def vrp_constant_maturity(mfiv_term: Any, provider: Any, *, asof: Any, mfiv_asof: Any, days: Any = 30,
                          holidays: Any = (), weekmask: str = "1111100", settlement: str = "pm") -> VRPResult:
    """Constant-maturity VRP [X]: the implied leg ``measures.interpolate_total_variance(term, days /
    DAYS_PER_YEAR)`` (raises outside the term's expiries: ValueError naming ``days``), the forecast over the
    sessions in (asof, asof + days] (calendar end date; ``"am"`` excludes the last session). One-row
    ``VRPResult`` with tau = days / DAYS_PER_YEAR."""
    if not isinstance(mfiv_term, MFIVTermStructure):
        raise ValueError(f"mfiv_term must be an MFIVTermStructure, got {_short(mfiv_term)}")
    if isinstance(days, (bool, np.bool_)) or not isinstance(days, (int, np.integer)) or int(days) < 1:
        raise ValueError(f"days must be an int >= 1 (calendar days), got {_short(days)}")
    days = int(days)
    pid = _check_provider(provider)
    a = session_date(asof, "asof")
    m = _check_mfiv_asof(mfiv_asof, a)
    st = _settlement(settlement)
    tau = days / DAYS_PER_YEAR
    try:
        iv = interpolate_total_variance(mfiv_term, tau)
    except ValueError as exc:
        raise ValueError(f"days = {days}: the constant-maturity target cannot be interpolated ({exc})") from None
    lab = mfiv_term.measures["implied_variance"]
    expiry = np.array([a + np.timedelta64(days, "D")], dtype="datetime64[D]")
    extra = {"mfiv_asof": m, "days": days, "interpolated": True}
    return _core(asof=a, expiry=expiry, tau=np.array([tau]), iv=np.array([iv]), mstatus=["ok"], mlabel=str(lab[0]),
                 provider=provider, pid=pid, holidays=holidays, weekmask=weekmask, settlement=st, max_stale=_MAX_STALE_DEFAULT,
                 bs_iv=None, extra=extra)


def _by_asof(x: Any, asofs: list[np.datetime64], name: str) -> list[Any]:
    if isinstance(x, Mapping):
        keyed = {session_date(k, name, allow_instant=True): v for k, v in x.items()}
        missing = [str(a) for a in asofs if a not in keyed]
        if missing:
            raise ValueError(f"{name} has no entry for the asof dates {missing}")
        return [keyed[a] for a in asofs]
    if isinstance(x, (str, bytes)) or not isinstance(x, Sequence) or len(x) != len(asofs):
        raise ValueError(f"{name} must be a mapping asof -> value or a sequence aligned with asof_dates "
                         f"({len(asofs)}), got {_short(x)}")
    return list(x)


def vrp_rows(asof_dates: Any, mfiv_terms: Any, provider: Any, *, expiries_by_asof: Any, mfiv_asof_by_asof: Any,
             holidays: Any = (), weekmask: str = "1111100", settlement: str = "pm") -> VRPRows:
    """HP.C11 monitor rows [X]: one ``vrp_term_structure`` per asof (each sees the provider at that asof only),
    flattened to one row per (asof, expiry).

    ``asof_dates``: strictly increasing session dates; ``mfiv_terms``: one MFIV input per asof (aligned);
    ``expiries_by_asof`` / ``mfiv_asof_by_asof``: mappings asof -> value or sequences aligned with
    ``asof_dates``. The provider's forecast model must be the same at every asof (else ValueError naming
    ``provider``). Returns ``VRPRows``.
    """
    if isinstance(asof_dates, (str, bytes)) or not hasattr(asof_dates, "__len__") or len(asof_dates) == 0:
        raise ValueError(f"asof_dates must be a non-empty sequence of session dates, got {_short(asof_dates)}")
    asofs = [session_date(a, "asof_dates") for a in asof_dates]
    if any(asofs[i + 1] <= asofs[i] for i in range(len(asofs) - 1)):
        raise ValueError("asof_dates must be strictly increasing session dates")
    if isinstance(mfiv_terms, (str, bytes)) or not isinstance(mfiv_terms, Sequence) or len(mfiv_terms) != len(asofs):
        raise ValueError(f"mfiv_terms must hold one MFIV input per asof ({len(asofs)}), got {_short(mfiv_terms)}")
    exps = _by_asof(expiries_by_asof, asofs, "expiries_by_asof")
    masofs = _by_asof(mfiv_asof_by_asof, asofs, "mfiv_asof_by_asof")
    cols: dict[str, list[Any]] = {k: [] for k in ("asof", "expiry", "tau", "n_sessions", "mfiv",
                                                  "p_forecast_total", "vrp", "vrp_vol_points", "status")}
    mlabels: list[str] = []
    flabel = model_id = None
    per_asof = []
    pid = _check_provider(provider)
    for a, term, ex, ma in zip(asofs, mfiv_terms, exps, masofs):
        res = vrp_term_structure(term, provider, asof=a, expiries=ex, mfiv_asof=ma, holidays=holidays,
                                 weekmask=weekmask, settlement=settlement)
        if model_id is None:
            model_id, flabel = res.forecast_model_id, res.diagnostics["forecast_label"]
        elif res.forecast_model_id != model_id:
            raise ValueError(f"provider {pid!r}: the forecast model changed from {model_id!r} to "
                             f"{res.forecast_model_id!r} at asof {a} (one model per monitor)")
        if res.mfiv_label not in mlabels:
            mlabels.append(res.mfiv_label)
        E = res.tau.size
        cols["asof"].extend([a] * E)
        cols["expiry"].extend(res.expiry.tolist())
        cols["tau"].extend(res.tau.tolist())
        cols["n_sessions"].extend(res.n_sessions.tolist())
        cols["mfiv"].extend(res.mfiv.tolist())
        cols["p_forecast_total"].extend(res.forecast_total.tolist())
        cols["vrp"].extend(res.vrp.tolist())
        cols["vrp_vol_points"].extend(res.vrp_vol_points.tolist())
        cols["status"].extend(res.status.tolist())
        d = res.diagnostics
        per_asof.append({"asof": a, "origin": d["origin"], "gap_sessions": d["gap_sessions"],
                         "stale_origin": d["stale_origin"], "point_in_time": d["point_in_time"],
                         "lookahead": d["lookahead"], "mfiv_label": res.mfiv_label})
    ml = tuple(mlabels)
    measures = {"tau": ml, "mfiv": ml, "n_sessions": (flabel,), "p_forecast_total": (flabel,),
                "vrp": ml + (flabel,), "vrp_vol_points": ml + (flabel,)}
    return VRPRows(asof=np.array(cols["asof"], dtype="datetime64[D]"),
                   expiry=np.array(cols["expiry"], dtype="datetime64[D]"), tau=cols["tau"],
                   n_sessions=cols["n_sessions"], mfiv=cols["mfiv"], p_forecast_total=cols["p_forecast_total"],
                   vrp=cols["vrp"], vrp_vol_points=cols["vrp_vol_points"], status=cols["status"], provider_id=pid,
                   forecast_model_id=str(model_id), measures=measures, units=_ROW_UNITS,
                   diagnostics={"per_asof": per_asof, "settlement": settlement,
                                "point_in_time": all(p["point_in_time"] is not False for p in per_asof)})
