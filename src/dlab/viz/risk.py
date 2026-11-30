"""P-scenario VaR figures and the HP Phase 4 VRP-history template (Phase 8, builder B9).

Purpose
    Representative outputs of the HP.C15 P-scenario / VaR pipeline (``dlab.exposure.p_scenarios``) and the HP
    Phase 4 report template "VRP history" (SPEC_heston_pq_box_rates §8 Phase 4: render from persisted tables
    without touching model code), as pure-numpy plot data with captions that name every parameter, label and
    unit, plus lazy ``plot_risk_*`` functions. Every plotted number comes from the library: the P&L arrays and
    estimates of a ``VaRResult``, the tail-quantile curves from ``p_scenarios.var_es``, the VRP rows from
    ``volforecast.vrp.vrp_rows`` (or the same rows persisted as JSON). ``notebooks/risk_lab.py`` draws them from
    synthetic generators with fixed seeds. The box-deviation-by-tenor template of HP Phase 4 is Phase 7's
    ``viz.calibration.cal_box_curve_data`` (not repeated here).

API (Phase 8 contract §10.1; prefix ``risk_``; frozen, eq=False data objects)
    risk_var_fan_data(result, *, bins=60, probs=None) -> RiskVarFanData
        P&L histogram (full revaluation and each Taylor level on common edges), the lower-tail loss-quantile
        curves −Q_p(P&L) on a probability grid (full and Taylor), VaR / ES markers and the VaR CI per alpha.
    risk_vrp_records(rows) -> list[dict]
        JSON-ready persisted rows of a ``VRPRows`` (one dict per (asof, expiry) with the column values, the
        provider / model ids and the per-column labels).
    risk_vrp_history_data(rows) -> RiskVrpHistoryData
        ``rows`` is a ``volforecast.vrp.VRPRows`` or a list of plain dicts in the ``risk_vrp_records`` format
        (e.g. after ``json.dumps`` / ``json.loads``); the dict route imports no model code.
    plot_risk_var_fan(d), plot_risk_vrp_history(d): matplotlib through ``require_extra`` inside each call; save
    with ``dlab.viz.attribution.save_figure``.

Equations
    Histogram density on common edges: count / (n_used · bin width) (cells outside the edges are counted in
        diagnostics, never clipped).
    Loss quantile at tail probability p: −X_(⌈np⌉) (the VR6 VaR estimator at alpha = p, via ``var_es``).
    VaR / ES markers: the ``VaRResult`` values; the CI is the distribution-free binomial-rank interval.
    VRP history: vrp_vol_points (vol points) and vrp (variance per year) per row, drawn against asof with one line
        per tenor rank (the k-th expiry listed at each asof).

Units
    P&L, VaR, ES and quantiles in currency for the whole position; densities per currency; probabilities
    dimensionless; tau ACT/365F years; mfiv, vrp decimal variance per year; p_forecast_total decimal² over
    (asof, expiry]; vrp_vol_points vol points; n_sessions sessions. Every data object has a ``units`` entry for
    every numeric field.

Measures
    RiskVarFanData (mixed): every P&L-derived field → (distribution label, *pricing measures) of the
    ``VaRResult``. RiskVrpHistoryData (mixed): the ``VRPRows`` labels per column (MFIV label for tau and mfiv,
    the P-forecast label for n_sessions and p_forecast_total, both for vrp and vrp_vol_points).

Import rules
    Module level: standard library, numpy and private helpers of ``dlab.viz.bs1973``; ``dlab.exposure`` and
    ``dlab.volforecast`` load inside the builders that need them (the dict route of ``risk_vrp_history_data``
    never imports ``dlab.volforecast``); matplotlib only inside the plot functions.

Sources: Phase 8 interface contract §10.1 (viz/risk.py), §10.2 (VR-G12), FG1, FG2, §0.5; SPEC_heston_pq_box_rates
    §3.8, §6 A7, §8 Phase 4; catalog HP.C11, HP.C15; ERRATA HP-21, GV-15. Tags [M] (estimators), [X] (templates).

Limitations
    * Static figures; every plotted number is in the data object.
    * The VRP template draws at most eight tenor ranks (categorical hues are never cycled).
    * The fan's quantile grid is capped below 0.5 (the VaR estimator's alpha domain) and floored at 1/n_used.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .bs1973 import _count, _hues, _plot_kit, _require_data, _ro, _seal

__all__ = [
    "RiskVarFanData", "risk_var_fan_data", "plot_risk_var_fan",
    "RiskVrpHistoryData", "risk_vrp_records", "risk_vrp_history_data", "plot_risk_vrp_history",
]

_CUR = "currency for the whole position"
_VRP_COLUMNS = ("tau", "n_sessions", "mfiv", "p_forecast_total", "vrp", "vrp_vol_points")
_VRP_KEYS = ("asof", "expiry") + _VRP_COLUMNS + ("status", "provider_id", "forecast_model_id", "measures",
                                                 "point_in_time", "lookahead")


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


# --------------------------------------------------------------------------------------------- #
# VaR fan: P&L distribution, tail quantiles, VaR / ES markers, Taylor vs full
# --------------------------------------------------------------------------------------------- #
_FAN_UNITS: Mapping[str, str] = MappingProxyType({
    "edges": f"{_CUR}: common histogram bin edges of the scenario P&L",
    "density_full": "per currency: full-revaluation P&L density (count / (n_used · width))",
    "density_taylor": "per currency: Taylor P&L density per engine level (rows = levels)",
    "probs": "tail probability p of the loss-quantile grid",
    "loss_q_full": f"{_CUR}: −X_(⌈np⌉) of the full-revaluation P&L",
    "loss_q_taylor": f"{_CUR}: −X_(⌈np⌉) of the Taylor P&L per engine level (rows = levels)",
    "alpha": "VaR tail probabilities of the report",
    "var": f"{_CUR}: VaR per alpha (losses positive)",
    "es": f"{_CUR}: ES per alpha (Acerbi-Tasche)",
    "var_ci": f"{_CUR}: (lo, hi) VaR CI per alpha (rows = alpha)",
    "var_taylor": f"{_CUR}: Taylor VaR per level and alpha (rows = levels)",
    "n_used": "count of finite full-revaluation P&L cells",
    "n_scenarios": "count of sample paths",
    "horizon_sessions": "sessions of the generator's clock",
    "horizon_years": "ACT/365F years (tau roll)",
    "ci_level": "probability (confidence of the VaR CI)",
    "point_in_time": "flag (bool): the sample is conditioned on the as-of state (VR3 / VR3b)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RiskVarFanData:
    """Plot data of one ``VaRResult`` (see the module docstring). Arrays read-only; mixed ``measures``."""

    edges: np.ndarray
    density_full: np.ndarray
    levels: tuple[str, ...]
    density_taylor: np.ndarray
    probs: np.ndarray
    loss_q_full: np.ndarray
    loss_q_taylor: np.ndarray
    alpha: np.ndarray
    var: np.ndarray
    es: np.ndarray
    var_ci: np.ndarray
    var_taylor: np.ndarray
    n_used: int
    n_scenarios: int
    horizon_sessions: int
    horizon_years: float
    ci_level: float
    model_id: str
    financing: str
    point_in_time: bool
    caption: str
    footer: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        _seal(self, ("edges", "density_full", "density_taylor", "probs", "loss_q_full", "loss_q_taylor", "alpha",
                     "var", "es", "var_ci", "var_taylor"), ("horizon_years", "ci_level"),
              ("n_used", "n_scenarios", "horizon_sessions"))
        object.__setattr__(self, "levels", tuple(self.levels))
        nb = self.edges.size - 1
        if self.density_full.shape != (nb,) or self.density_taylor.shape != (len(self.levels), nb):
            raise ValueError("RiskVarFanData: densities must match the edges and levels")


def _probs(x: Any, n_used: int) -> np.ndarray:
    if x is None:
        lo = max(1.0 / n_used, 1e-3)
        return np.geomspace(lo, 0.4, 40) if lo < 0.4 else np.array([0.4])
    if isinstance(x, (str, bytes)) or np.ndim(x) != 1 or len(x) == 0:
        raise ValueError(f"probs must be a non-empty 1-D sequence of tail probabilities in (0, 0.5), got {_short(x)}")
    p = np.array([float(v) for v in x], dtype=np.float64)
    if not (np.isfinite(p).all() and (p > 0.0).all() and (p < 0.5).all()) or (np.diff(p) <= 0.0).any():
        raise ValueError(f"probs must be strictly increasing tail probabilities in (0, 0.5), got {p.tolist()}")
    return p


def risk_var_fan_data(result: Any, *, bins: int = 60, probs: Any = None) -> RiskVarFanData:
    """Plot data of a ``p_scenarios.VaRResult``: histogram of the full and Taylor P&L on ``bins`` common equal
    bins over the finite full P&L range, the loss-quantile curves on ``probs`` (default 40 geometric points in
    [max(1/n_used, 1e-3), 0.4]) through ``var_es``, and the report's VaR / ES / CI / Taylor VaR per alpha.
    A report whose full P&L has fewer than two finite cells raises naming ``result``."""
    from ..exposure.p_scenarios import VaRResult, var_es

    _require_data(result, VaRResult, "dlab.exposure.p_scenarios.var_report", "result")
    nb = _count(bins, "bins", 2)
    full = np.asarray(result.pnl, dtype=np.float64)
    fin = full[np.isfinite(full)]
    if fin.size < 2 or float(fin.max()) <= float(fin.min()):
        raise ValueError("result: the full P&L needs at least two distinct finite scenarios to draw")
    edges = np.linspace(float(fin.min()), float(fin.max()), nb + 1)
    width = np.diff(edges)
    dens_full = np.histogram(fin, bins=edges)[0] / (fin.size * width)
    p = _probs(probs, fin.size)
    q_full = var_es(fin, alpha=p)["var"]
    levels = tuple(result.taylor_levels)
    dens_t = np.zeros((len(levels), nb))
    q_t = np.zeros((len(levels), p.size))
    outside = {}
    for i, lev in enumerate(levels):
        t = np.asarray(result.pnl_taylor[lev], dtype=np.float64)
        tf = t[np.isfinite(t)]
        inside = (tf >= edges[0]) & (tf <= edges[-1])
        outside[lev] = int(tf.size - np.count_nonzero(inside))
        dens_t[i] = np.histogram(tf[inside], bins=edges)[0] / (max(tf.size, 1) * width)
        qt = var_es(tf, alpha=p)["var"] if tf.size else {a: math.nan for a in p}
        q_t[i] = [qt[a] for a in p]
    alphas = tuple(result.alpha)
    label = (result.distribution_measure,) + tuple(result.pricing_measures)
    measures = {k: label for k in ("edges", "density_full", "loss_q_full", "var", "es", "var_ci")}
    if levels:
        measures.update({k: label for k in ("density_taylor", "loss_q_taylor", "var_taylor")})
    a_text = ", ".join(f"{(1.0 - a):.4g}: VaR {result.var[a]:.6g}, ES {result.es[a]:.6g}" for a in alphas)
    lev_text = (", ".join(f"level {lev} VaR {result.var_taylor[lev][alphas[0]]:.6g}" for lev in levels)
                if levels else "no Taylor level")
    caption = (f"P&L of the book over {result.horizon_sessions} session(s) / {result.horizon_years:.6g} years "
               f"(ACT/365F τ roll) on {result.n_scenarios} scenarios of {result.model_id} "
               f"({result.distribution_measure} law; revalued under {', '.join(result.pricing_measures)}); "
               f"confidence {a_text}; at alpha {alphas[0]:g}: {lev_text} (exposure-engine Taylor levels: A = Δ dS "
               f"+ ½Γ dS² + Θ h, B = A + charm dS h); financing {result.financing}; sticky-strike IV held; "
               f"point in time {result.point_in_time}"
               + ("" if result.reason is None else f" ({result.reason})") + f". Units: {_CUR}.")
    footer = ("Source: dlab.exposure.p_scenarios.var_report (VR6 estimators: VaR −X_(⌈nα⌉), ES Acerbi-Tasche, "
              "binomial-rank VaR CI). Assumptions: one underlying, spot shocks only, r and q held, transaction "
              "costs 0.")
    return RiskVarFanData(edges=edges, density_full=dens_full, levels=levels, density_taylor=dens_t, probs=p,
                          loss_q_full=np.array([q_full[a] for a in p]), loss_q_taylor=q_t,
                          alpha=np.array(alphas), var=np.array([result.var[a] for a in alphas]),
                          es=np.array([result.es[a] for a in alphas]),
                          var_ci=np.array([result.var_ci[a] for a in alphas]).reshape(len(alphas), 2),
                          var_taylor=np.array([[result.var_taylor[lev][a] for a in alphas] for lev in levels],
                                              dtype=np.float64).reshape(len(levels), len(alphas)),
                          n_used=int(fin.size), n_scenarios=result.n_scenarios,
                          horizon_sessions=result.horizon_sessions, horizon_years=result.horizon_years,
                          ci_level=result.ci_level, model_id=result.model_id, financing=result.financing,
                          point_in_time=result.point_in_time, caption=caption, footer=footer, measures=measures,
                          units=_FAN_UNITS,
                          diagnostics={"source": "dlab.exposure.p_scenarios.var_report / var_es",
                                       "taylor_outside_edges": outside, "reason": result.reason,
                                       "distribution_measure": result.distribution_measure,
                                       "pricing_measures": tuple(result.pricing_measures)})


def plot_risk_var_fan(d, *, ax=None):
    """Two panels: (left) P&L densities, full revaluation as bars (secondary ink) and each Taylor level as a step
    line (series slots in level order), VaR markers as dashed verticals at −VaR; (right) loss quantile −Q_p
    against p on a log axis, full and Taylor, with VaR points and CI bars. With ``ax=None`` a captioned figure
    is created (``ax`` must then be None: the figure has two panels). Returns the Figure."""
    _require_data(d, RiskVarFanData, "risk_var_fan_data")
    if ax is not None:
        raise ValueError("ax must be None: plot_risk_var_fan draws two panels in its own figure")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.levels) + len(d.alpha), "levels and alphas")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.0, 4.4, d.caption + " " + d.footer)
        left, right = main.subplots(1, 2)
        mids = 0.5 * (d.edges[:-1] + d.edges[1:])
        left.bar(mids, d.density_full, width=np.diff(d.edges), color=INK["grid"], edgecolor=INK["muted"],
                 lw=0.4, gid="bar:density_full", label="full revaluation")
        for i, lev in enumerate(d.levels):
            left.step(mids, d.density_taylor[i], where="mid", color=hues[i], lw=1.2, gid=f"line:density:{lev}",
                      label=f"Taylor level {lev}")
        for j, a in enumerate(d.alpha):
            left.axvline(-d.var[j], color=hues[len(d.levels) + j], ls="--", lw=1.0, gid=f"line:var:{a:g}",
                         label=f"−VaR {1.0 - a:.4g}")
        left.set_xlabel(f"P&L ({_CUR})")
        left.set_ylabel("density (per currency)")
        left.set_title("Scenario P&L distribution")
        left.legend(frameon=False, fontsize=7)
        right.plot(d.probs, d.loss_q_full, color=INK["secondary"], lw=1.6, gid="line:loss_q:full",
                   label="full revaluation")
        for i, lev in enumerate(d.levels):
            right.plot(d.probs, d.loss_q_taylor[i], color=hues[i], lw=1.2, ls="-.", gid=f"line:loss_q:{lev}",
                       label=f"Taylor level {lev}")
        for j, a in enumerate(d.alpha):
            c = hues[len(d.levels) + j]
            right.errorbar([a], [d.var[j]], yerr=[[d.var[j] - d.var_ci[j, 0]], [d.var_ci[j, 1] - d.var[j]]],
                           fmt="o", color=c, ms=4, capsize=3, gid=f"point:var:{a:g}", label=f"VaR {1.0 - a:.4g}")
            right.plot([a], [d.es[j]], marker="D", ls="none", color=c, ms=4, gid=f"point:es:{a:g}",
                       label=f"ES {1.0 - a:.4g}")
        right.set_xscale("log")
        right.invert_xaxis()
        right.set_xlabel("tail probability p")
        right.set_ylabel(f"loss quantile −Q_p ({_CUR})")
        right.set_title("Tail: full revaluation vs Taylor")
        right.legend(frameon=False, fontsize=7)
    return fig


# --------------------------------------------------------------------------------------------- #
# VRP history template (HP Phase 4)
# --------------------------------------------------------------------------------------------- #
_VRP_UNITS: Mapping[str, str] = MappingProxyType({
    "asof": "session dates (numpy datetime64[D])",
    "expiry": "session dates (numpy datetime64[D])",
    "tau": "ACT/365F years (the MFIV tenor, used on both legs)",
    "n_sessions": "close-to-close sessions forecast for each expiry",
    "mfiv": "decimal variance per year of tau (model-free implied variance)",
    "p_forecast_total": "decimal^2 over (asof, expiry] (sum of per-session forecast variances)",
    "vrp": "decimal variance per year of tau (mfiv - p_forecast_total / tau)",
    "vrp_vol_points": "vol points (sqrt(mfiv) - sqrt(p_forecast_total / tau))",
    "tenor_rank": "0-based rank of the expiry among the rows of its asof (expiry order)",
    "asof_dates": "distinct asof session dates in order",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RiskVrpHistoryData:
    """VRP history plot data: the ``VRPRows`` columns (one row per (asof, expiry)), ``tenor_rank`` and the
    distinct ``asof_dates``; labels per column from the rows (mixed ``measures``)."""

    asof: np.ndarray
    expiry: np.ndarray
    tau: np.ndarray
    n_sessions: np.ndarray
    mfiv: np.ndarray
    p_forecast_total: np.ndarray
    vrp: np.ndarray
    vrp_vol_points: np.ndarray
    status: tuple[str, ...]
    tenor_rank: np.ndarray
    asof_dates: np.ndarray
    provider_id: str
    forecast_model_id: str
    source: str
    caption: str
    footer: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        for name in ("asof", "expiry", "asof_dates"):
            put(self, name, _ro(getattr(self, name), "datetime64[D]"))
        put(self, "status", tuple(str(s) for s in self.status))
        _seal(self, ("tau", "mfiv", "p_forecast_total", "vrp", "vrp_vol_points"), (), (),
              ("n_sessions", "tenor_rank"))
        m = self.asof.size
        bad = [n for n in ("expiry", "tau", "n_sessions", "mfiv", "p_forecast_total", "vrp", "vrp_vol_points",
                           "tenor_rank") if getattr(self, n).shape != (m,)]
        if bad or len(self.status) != m:
            raise ValueError(f"RiskVrpHistoryData: columns {bad or ['status']} must have shape ({m},)")


def _date_text(x: Any) -> str:
    return str(np.datetime64(x, "D"))


def risk_vrp_records(rows: Any) -> list[dict]:
    """Persisted (JSON-ready) form of a ``VRPRows``: one plain dict per row with ``asof`` / ``expiry`` as
    "YYYY-MM-DD" strings, the numeric columns as Python numbers (NaN as None), ``status``, ``provider_id``,
    ``forecast_model_id``, ``measures`` (column → list of labels, the rows' own labels), and the row's asof
    ``point_in_time`` (bool) and ``lookahead`` (str or None) from ``rows.diagnostics["per_asof"]`` (conventions
    §7: the persisted history keeps its point-in-time status)."""
    from ..volforecast.vrp import VRPRows

    _require_data(rows, VRPRows, "dlab.volforecast.vrp.vrp_rows", "rows")
    meas = {k: list(v) for k, v in rows.measures.items()}
    pit_by_asof = {_date_text(p["asof"]): (p["point_in_time"], p["lookahead"])
                   for p in rows.diagnostics.get("per_asof", ())}
    out = []
    for i in range(rows.asof.size):
        rec: dict[str, Any] = {"asof": _date_text(rows.asof[i]), "expiry": _date_text(rows.expiry[i])}
        for c in _VRP_COLUMNS:
            v = getattr(rows, c)[i]
            if c == "n_sessions":
                rec[c] = int(v)
            else:
                f = float(v)
                rec[c] = f if math.isfinite(f) else None
        if rec["asof"] not in pit_by_asof:
            raise ValueError(f"rows: diagnostics['per_asof'] has no point-in-time entry for asof {rec['asof']}")
        pit, look = pit_by_asof[rec["asof"]]
        rec.update({"status": str(rows.status[i]), "provider_id": rows.provider_id,
                    "forecast_model_id": rows.forecast_model_id, "measures": meas,
                    "point_in_time": None if pit is None else bool(pit),
                    "lookahead": None if look is None else str(look)})
        out.append(rec)
    return out


def _pit_summary(flags: Sequence[Any], looks: Sequence[Any]) -> dict[str, Any]:
    """History-level point-in-time status: False when any asof is not point in time (None = not stated)."""
    return {"point_in_time": all(f is not False for f in flags),
            "lookahead": tuple(sorted({str(x) for x in looks if x is not None}))}


def _columns_from_records(rows: Sequence[Any]) -> tuple[dict[str, Any], dict[str, tuple[str, ...]], str, str]:
    if len(rows) == 0:
        raise ValueError("rows must not be empty")
    cols: dict[str, list] = {k: [] for k in ("asof", "expiry") + _VRP_COLUMNS + ("status", "point_in_time",
                                                                                "lookahead")}
    meas0 = prov = model = None
    for i, r in enumerate(rows):
        if not isinstance(r, Mapping):
            raise ValueError(f"rows[{i}] must be a mapping (a persisted VRP row), got {type(r).__name__}")
        missing = [k for k in _VRP_KEYS if k not in r]
        if missing:
            raise ValueError(f"rows[{i}] lacks the field(s) {missing} (the risk_vrp_records format)")
        meas = {str(k): tuple(str(x) for x in v) for k, v in dict(r["measures"]).items()}
        if meas0 is None:
            meas0, prov, model = meas, str(r["provider_id"]), str(r["forecast_model_id"])
        elif meas != meas0 or str(r["provider_id"]) != prov or str(r["forecast_model_id"]) != model:
            raise ValueError(f"rows[{i}]: every row of one history must carry the same labels, provider and "
                             "forecast model (one monitor)")
        try:
            cols["asof"].append(np.datetime64(r["asof"], "D"))
            cols["expiry"].append(np.datetime64(r["expiry"], "D"))
        except (TypeError, ValueError):
            raise ValueError(f"rows[{i}]: asof / expiry must be session dates") from None
        for c in _VRP_COLUMNS:
            v = r[c]
            if isinstance(v, bool) or not (v is None or isinstance(v, (int, float))):
                raise ValueError(f"rows[{i}][{c!r}] must be a number or None, got {_short(v)}")
            cols[c].append(math.nan if v is None else v)
        cols["status"].append(str(r["status"]))
        pit, look = r["point_in_time"], r["lookahead"]
        if not (pit is None or isinstance(pit, bool)):
            raise ValueError(f"rows[{i}]['point_in_time'] must be true, false or null, got {_short(pit)}")
        if not (look is None or isinstance(look, str)):
            raise ValueError(f"rows[{i}]['lookahead'] must be a string or null, got {_short(look)}")
        cols["point_in_time"].append(pit)
        cols["lookahead"].append(look)
    missing_labels = [c for c in _VRP_COLUMNS if c not in meas0]
    if missing_labels:
        raise ValueError(f"rows: measures has no labels for {missing_labels} (no row without a measure tag)")
    return cols, meas0, prov, model


def risk_vrp_history_data(rows: Any) -> RiskVrpHistoryData:
    """VRP history plot data from a ``volforecast.vrp.VRPRows`` (wiring: the data arrays are its fields) or from
    a list of plain dicts in the ``risk_vrp_records`` format (persisted rows; no model code is imported on this
    route). Rows must be in asof order (as ``vrp_rows`` emits them); ``tenor_rank`` numbers the expiries of each
    asof in expiry order."""
    if isinstance(rows, (list, tuple)):
        cols, meas, prov, model = _columns_from_records(rows)
        source = "persisted rows (risk_vrp_records format)"
        diag_extra: dict[str, Any] = _pit_summary(cols["point_in_time"], cols["lookahead"])
    else:
        from ..volforecast.vrp import VRPRows

        _require_data(rows, VRPRows, "dlab.volforecast.vrp.vrp_rows or a list of persisted row dicts", "rows")
        cols = {c: np.asarray(getattr(rows, c)) for c in ("asof", "expiry") + _VRP_COLUMNS}
        cols["status"] = [str(s) for s in rows.status]
        meas = {k: tuple(v) for k, v in rows.measures.items() if k in _VRP_COLUMNS}
        prov, model = rows.provider_id, rows.forecast_model_id
        source = "dlab.volforecast.vrp.vrp_rows"
        per = rows.diagnostics.get("per_asof", ())
        diag_extra = _pit_summary([p["point_in_time"] for p in per], [p["lookahead"] for p in per])
    asof = np.array(cols["asof"], dtype="datetime64[D]")
    expiry = np.array(cols["expiry"], dtype="datetime64[D]")
    if asof.size and (np.diff(asof.astype(np.int64)) < 0).any():
        raise ValueError("rows must be in asof order (as vrp_rows emits them)")
    rank = np.zeros(asof.size, dtype=np.int64)
    dates = np.unique(asof)
    for d0 in dates:
        idx = np.flatnonzero(asof == d0)
        order = np.argsort(expiry[idx], kind="stable")
        rank[idx[order]] = np.arange(idx.size)
    if int(rank.max(initial=0)) + 1 > 8:
        raise ValueError("rows: at most eight expiries per asof can be drawn (hues are never cycled)")
    measures = {c: tuple(meas[c]) for c in _VRP_COLUMNS}
    vrp_lab = " and ".join(measures["vrp"])
    vp = np.asarray(cols["vrp_vol_points"], dtype=np.float64)
    fin = vp[np.isfinite(vp)]
    rng_text = f"{fin.min():.4g} to {fin.max():.4g}" if fin.size else "no finite value"
    if diag_extra["point_in_time"]:
        pit_text = "point in time (no forecast uses data after its asof)"
    else:
        looks = ", ".join(diag_extra["lookahead"]) or "unstated"
        pit_text = f"not point in time (lookahead: {looks})"
    caption = (f"VRP history from {_date_text(dates[0])} to {_date_text(dates[-1])}: {asof.size} rows "
               f"({dates.size} asof dates, up to {int(rank.max(initial=0)) + 1} expiries each) of provider "
               f"{prov!r} (forecast model {model!r}); vrp_vol_points range {rng_text} vol points; labels "
               f"{vrp_lab} (implied leg minus P forecast on the same tau, ERRATA HP-21); {pit_text}; synthetic "
               "data.")
    footer = (f"Source: {source}. Template rendered from the persisted columns only (HP Phase 4); units: tau "
              "ACT/365F years, vrp decimal variance per year, vrp_vol_points vol points.")
    return RiskVrpHistoryData(asof=asof, expiry=expiry, tau=cols["tau"], n_sessions=cols["n_sessions"],
                              mfiv=cols["mfiv"], p_forecast_total=cols["p_forecast_total"], vrp=cols["vrp"],
                              vrp_vol_points=vp, status=tuple(cols["status"]), tenor_rank=rank, asof_dates=dates,
                              provider_id=prov, forecast_model_id=model, source=source, caption=caption,
                              footer=footer, measures=measures, units=_VRP_UNITS,
                              diagnostics={"source": source, "n_rows": int(asof.size), **diag_extra})


def plot_risk_vrp_history(d, *, ax=None):
    """VRP in vol points against asof, one line per tenor rank (series slots in rank order; non-"ok" rows are
    NaN gaps), with a zero baseline. With ``ax=None`` a captioned figure is created. Returns the Figure."""
    _require_data(d, RiskVrpHistoryData, "risk_vrp_history_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    n_rank = int(d.tenor_rank.max(initial=0)) + 1
    hues = _hues(PALETTE, n_rank, "tenor ranks")
    with plt.rc_context(dict(RC)):
        if ax is None:
            fig, main = figure(plt, 7.6, 4.2, d.caption + " " + d.footer)
            ax = main.add_subplot()
        else:
            fig = ax.figure
        ax.axhline(0.0, color=INK["baseline"], lw=0.8, gid="line:zero")
        for k in range(n_rank):
            sel = d.tenor_rank == k
            y = np.where(np.array([s == "ok" for s in np.array(d.status)[sel]]), d.vrp_vol_points[sel], np.nan)
            ax.plot(d.asof[sel], y, marker="o", ms=3, color=hues[k], lw=1.4, gid=f"line:vrp:{k}",
                    label=f"expiry rank {k + 1}")
        ax.set_xlabel("as-of session")
        ax.set_ylabel("VRP (vol points)")
        ax.set_title("Variance risk premium history")
        ax.legend(frameon=False, fontsize=8)
        for lab in ax.get_xticklabels():
            lab.set_rotation(30)
            lab.set_ha("right")
    return fig
