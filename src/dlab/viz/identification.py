"""Track A identification figures A1, A2, A4, the shadow-gamma scatter and Bonferroni power curves (Phase 8).

Purpose
    Plot data and lazy matplotlib figures for the Greek-P&L identification lab (spec §4.5 A-figures, contract
    §7.1). Every plotted number is read from an ``attribution.identification.IdentificationReport`` (or computed
    by ``identification.bonferroni_power``); nothing is re-estimated here. A3 (the attribution waterfall) is
    the Phase 3 ``viz.attribution.waterfall_data`` / ``plot_waterfall`` (no new builder).

API (prefix ``id_``; frozen, eq=False data objects; contract FG1)
    id_a1_recovery_data(report, *, band_z=1.959963984540054) -> IdA1RecoveryData
        A1: R1 loadings of delta, gamma, vega, theta against the horizon with +- band_z SE bands; a dropped
        column (vega in a constant-sigma world, ID4) is NaN and listed.
    id_a2_decile_data(report, *, horizon) -> IdA2DecileData
        A2: Corr_B(gamma_hat, gamma_bs) per exposure-ratio decile (R5, trailing estimates).
    id_a4_world_compare_data(bs_report, heston_report, *, horizon) -> IdA4WorldCompareData
        A4: the R2 bucket gamma_hat against gamma_bs in the BS world and in the Heston world side by side, with
        the R1 loadings of both; the Heston side is reported as found (ID7).
    id_shadow_scatter_data(report, *, horizon) -> IdShadowScatterData
        R6: bucket gamma_hat against gamma_bs and against the shadow gamma, with both correlations.
    id_power_data(*, ms=(9, 15, 45), alpha=0.05, deltas=None) -> IdPowerData
        Bonferroni power Phi(delta - z_B) + Phi(-delta - z_B) against delta for each family size m.
    plot_id_a1_recovery(d), plot_id_a2_deciles(d), plot_id_a4_world_compare(d), plot_id_shadow_scatter(d),
    plot_id_power(d): matplotlib through ``require_extra`` inside each call; save with
    ``dlab.viz.attribution.save_figure``.

Units
    Loadings, correlations and power dimensionless; gamma per (unit of spot)^2; deltas (standardized effects)
    dimensionless. Every data object has a ``units`` entry for every numeric field.

Measures
    Loadings, bucket gamma_hat, correlations: ("Q", "P") (Q Greeks loaded on P moves; ID8); gamma_bs ("Q",);
    the shadow gamma (Q, beta label) with the report's beta label ("P", or the SkewBeta's
    "Q-model:smile_dynamics:<rule>"); power ("P",) (a sampling property of the test).

Import rules
    Module level: standard library, numpy and private helpers of ``dlab.viz.bs1973``; the attribution modules
    load inside the builders; matplotlib only inside the plot functions.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §4.5 (A1-A4), §3.6, §3.7; catalog GV.C10, GV.C11; Phase 8
    interface contract §0.3 ID5-ID8, FG1, §7.1, §7.2; ERRATA GV-05, GV-12, GV-30. Tag [M].

Limitations
    * Synthetic worlds only (real-data A7 is data-gated); static figures.
    * At most eight series per panel (categorical hues are never cycled).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .bs1973 import EMPTY, _count, _hues, _plot_kit, _require_data, _seal, _vector

__all__ = [
    "IdA1RecoveryData", "id_a1_recovery_data", "plot_id_a1_recovery",
    "IdA2DecileData", "id_a2_decile_data", "plot_id_a2_deciles",
    "IdA4WorldCompareData", "id_a4_world_compare_data", "plot_id_a4_world_compare",
    "IdShadowScatterData", "id_shadow_scatter_data", "plot_id_shadow_scatter",
    "IdPowerData", "id_power_data", "plot_id_power",
]

_QP = ("Q", "P")
_GAMMA = "per (unit of spot)^2 (raw calculus)"
_A1_COLUMNS = ("delta", "gamma", "vega", "theta")
_FOOTER = ("Synthetic world; P paths with explicit drift, Q (model) prices; R2 / R5 approximate S6 (estimator "
           "unknown, U4).")


def _report(x: Any, name: str = "report") -> Any:
    from ..attribution.identification import IdentificationReport

    if not isinstance(x, IdentificationReport):
        raise ValueError(f"{name} must be an IdentificationReport (from attribution.identify), got "
                         f"{type(x).__name__}")
    if x.kind != "options":
        raise ValueError(f"{name} must be a report on option pairs (kind 'options'), got kind {x.kind!r}")
    return x


def _horizon(report: Any, horizon: Any, name: str = "horizon") -> str:
    if not isinstance(horizon, str) or horizon not in report.horizons:
        raise ValueError(f"{name} must be one of the report's horizons {report.horizons}, got {horizon!r}")
    return horizon


def _section(report: Any, field: str, h: str) -> Mapping[str, Any]:
    sec = getattr(report, field).get(h, {})
    if sec.get("status") in ("not_requested", None):
        raise ValueError(f"report has no {field.upper()} result for horizon {h!r} (status "
                         f"{sec.get('status')!r}); run identify with that regression")
    return sec


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


# --------------------------------------------------------------------------------------------- #
# A1
# --------------------------------------------------------------------------------------------- #
_A1_UNITS = MappingProxyType({
    "loadings": "dimensionless R1 loading (1 = the Greek term explains its share); row = horizon, column = Greek",
    "se": "standard error of the loading (the report's covariance), dimensionless",
    "lo": "loading - band_z se", "hi": "loading + band_z se", "band_z": "standard-normal quantile of the band",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class IdA1RecoveryData:
    """A1: R1 loadings (H, 4) of ``columns`` per horizon with SE bands; ``dropped`` the dropped columns per
    horizon. Mixed ``measures``. Read-only."""

    horizons: tuple[str, ...]
    columns: tuple[str, ...]
    loadings: np.ndarray
    se: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    band_z: float
    dropped: tuple[tuple[str, ...], ...]
    caption: str
    footer: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _A1_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("loadings", "se", "lo", "hi"), ("band_z",))
        shape = (len(self.horizons), len(self.columns))
        for f in ("loadings", "se", "lo", "hi"):
            if getattr(self, f).shape != shape:
                raise ValueError(f"IdA1RecoveryData.{f} must have shape {shape}")


def id_a1_recovery_data(report, *, band_z=1.959963984540054) -> IdA1RecoveryData:
    """A1 plot data from ``report.r1`` (module docstring). ``band_z`` > 0 (default the 95% normal quantile)."""
    rep = _report(report)
    bz = float(_vector(band_z, "band_z")[0]) if np.ndim(band_z) == 0 else float("nan")
    if not (bz > 0.0):
        raise ValueError(f"band_z must be a finite number > 0, got {band_z!r}")
    H = len(rep.horizons)
    L = np.full((H, 4), np.nan)
    S = np.full((H, 4), np.nan)
    dropped = []
    for i, h in enumerate(rep.horizons):
        r1 = _section(rep, "r1", h)
        cols = tuple(r1.get("columns", ()))
        for j, c in enumerate(_A1_COLUMNS):
            if c in cols:
                k = cols.index(c)
                L[i, j] = _f(np.asarray(r1["loadings"])[k])
                S[i, j] = _f(np.asarray(r1["se"])[k])
        dropped.append(tuple(r1.get("dropped_columns", ())))
    world = rep.diagnostics.get("pairs_world") or "synthetic"
    cap = (f"A1 Greek recovery: R1 loadings of delta dS, 1/2 gamma dS^2, vega dsigma, theta dt per horizon "
           f"({world} world, cov {rep.cov}); bands +-{bz:.2f} SE; 1 = identified. Dropped columns: "
           + "; ".join(f"{h}: {', '.join(d) or 'none'}" for h, d in zip(rep.horizons, dropped))
           + " (vega is dropped when dsigma has zero variance, ID4 / GV-12).")
    meas = {f: _QP for f in ("loadings", "se", "lo", "hi")}
    return IdA1RecoveryData(horizons=tuple(rep.horizons), columns=_A1_COLUMNS, loadings=L, se=S, lo=L - bz * S,
                            hi=L + bz * S, band_z=bz, dropped=tuple(dropped), caption=cap, footer=_FOOTER,
                            measures=meas, diagnostics={"world": world, "cov": rep.cov})


# --------------------------------------------------------------------------------------------- #
# A2
# --------------------------------------------------------------------------------------------- #
_A2_UNITS = MappingProxyType({
    "decile": "exposure-ratio decile 1 (low vega relative to gamma) ... 10",
    "decile_corr": "Corr_B(gamma_hat, gamma_bs) over the buckets of the decile, dimensionless (NaN: < 3 buckets)",
    "decile_n": "pairs in the decile",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class IdA2DecileData:
    """A2: per exposure-ratio decile the bucket correlation and the pair count; ``status`` of R5."""

    horizon: str
    decile: np.ndarray
    decile_corr: np.ndarray
    decile_n: np.ndarray
    status: str
    caption: str
    footer: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _A2_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("decile_corr",), (), int_arrays=("decile", "decile_n"))
        if self.decile_corr.shape != (10,) or self.decile_n.shape != (10,):
            raise ValueError("IdA2DecileData: ten deciles")


def id_a2_decile_data(report, *, horizon) -> IdA2DecileData:
    """A2 plot data from ``report.r5[horizon]`` (module docstring). A "not_applicable" R5 (dsigma with zero
    variance) gives NaN correlations and zero counts with its status in the caption."""
    rep = _report(report)
    h = _horizon(rep, horizon)
    r5 = _section(rep, "r5", h)
    corr = np.full(10, np.nan)
    cnt = np.zeros(10, dtype=np.int64)
    if "decile_corr" in r5:
        corr = np.asarray(r5["decile_corr"], dtype=np.float64)
        cnt = np.asarray(r5["decile_n"], dtype=np.int64)
    status = str(r5.get("status"))
    cap = (f"A2 Corr_B(gamma_hat, gamma_bs) by exposure-ratio decile, horizon {h}: X = vega sd(dsigma) / "
           f"(1/2 gamma S^2 var(dS/S)) with trailing estimates (last {r5.get('window', 'n/a')} completed pairs; "
           f"point in time). R5 status: {status}. No trend = identified; a falling correlation in high deciles is "
           "vega contamination.")
    return IdA2DecileData(horizon=h, decile=np.arange(1, 11), decile_corr=corr, decile_n=cnt, status=status,
                          caption=cap, footer=_FOOTER, measures={"decile_corr": _QP},
                          diagnostics={"world": rep.diagnostics.get("pairs_world")})


# --------------------------------------------------------------------------------------------- #
# A4
# --------------------------------------------------------------------------------------------- #
_A4_UNITS = MappingProxyType({
    "bs_gamma_hat": f"bucket gamma_hat {_GAMMA} (BS world)", "bs_gamma_bs": f"bucket mean BS gamma {_GAMMA}",
    "heston_gamma_hat": f"bucket gamma_hat {_GAMMA} (Heston world, as found)",
    "heston_gamma_bs": f"bucket mean plug-in BS gamma {_GAMMA} (Heston world)",
    "bs_corr": "Corr_B(gamma_hat, gamma_bs), BS world", "heston_corr": "Corr_B(gamma_hat, gamma_bs), Heston world",
    "bs_loadings": "R1 loadings (delta, gamma, vega, theta), BS world; NaN = dropped",
    "heston_loadings": "R1 loadings (delta, gamma, vega, theta), Heston world",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class IdA4WorldCompareData:
    """A4: BS world vs Heston world R2 bucket estimates and R1 loadings (Heston side as found)."""

    horizon: str
    bs_gamma_hat: np.ndarray
    bs_gamma_bs: np.ndarray
    heston_gamma_hat: np.ndarray
    heston_gamma_bs: np.ndarray
    bs_corr: float
    heston_corr: float
    bs_loadings: np.ndarray
    heston_loadings: np.ndarray
    columns: tuple[str, ...]
    caption: str
    footer: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _A4_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("bs_gamma_hat", "bs_gamma_bs", "heston_gamma_hat", "heston_gamma_bs", "bs_loadings",
                     "heston_loadings"), ("bs_corr", "heston_corr"))
        if self.bs_gamma_hat.shape != self.bs_gamma_bs.shape or \
                self.heston_gamma_hat.shape != self.heston_gamma_bs.shape:
            raise ValueError("IdA4WorldCompareData: gamma_hat and gamma_bs pair up per world")


def _loadings4(rep: Any, h: str) -> np.ndarray:
    r1 = rep.r1.get(h, {})
    out = np.full(4, np.nan)
    cols = tuple(r1.get("columns", ()))
    for j, c in enumerate(_A1_COLUMNS):
        if c in cols and "loadings" in r1:
            out[j] = _f(np.asarray(r1["loadings"])[cols.index(c)])
    return out


def id_a4_world_compare_data(bs_report, heston_report, *, horizon) -> IdA4WorldCompareData:
    """A4 plot data (module docstring): ``horizon`` must be a horizon of both reports, each with R2."""
    bs = _report(bs_report, "bs_report")
    he = _report(heston_report, "heston_report")
    h = _horizon(bs, horizon)
    _horizon(he, horizon, "horizon (heston_report)")
    r2b, r2h = _section(bs, "r2", h), _section(he, "r2", h)
    cap = (f"A4 identification lab, horizon {h}: bucket gamma_hat against the bucket BS gamma in a constant-sigma "
           f"Black-Scholes world (left; Corr {_f(r2b['corr_bs']):.3f}) and in a Heston rho < 0 world with plug-in "
           f"BS Greeks at the model IVs (right; Corr {_f(r2h['corr_bs']):.3f}). The Heston side is reported as found, "
           "never tuned (spec §6 A6, ID7). Dashed: gamma_hat = gamma_bs.")
    meas = {"bs_gamma_hat": _QP, "bs_gamma_bs": ("Q",), "heston_gamma_hat": _QP, "heston_gamma_bs": ("Q",),
            "bs_corr": _QP, "heston_corr": _QP, "bs_loadings": _QP, "heston_loadings": _QP}
    return IdA4WorldCompareData(horizon=h, bs_gamma_hat=np.asarray(r2b["gamma_hat"], float),
                                bs_gamma_bs=np.asarray(r2b["gamma_bs"], float),
                                heston_gamma_hat=np.asarray(r2h["gamma_hat"], float),
                                heston_gamma_bs=np.asarray(r2h["gamma_bs"], float), bs_corr=_f(r2b["corr_bs"]),
                                heston_corr=_f(r2h["corr_bs"]), bs_loadings=_loadings4(bs, h),
                                heston_loadings=_loadings4(he, h), columns=_A1_COLUMNS, caption=cap, footer=_FOOTER,
                                measures=meas, diagnostics={"bs_world": bs.diagnostics.get("pairs_world"),
                                                            "heston_world": he.diagnostics.get("pairs_world"),
                                                            "heston_note": "reported as found (ID7)"})


# --------------------------------------------------------------------------------------------- #
# shadow scatter (R6)
# --------------------------------------------------------------------------------------------- #
_SH_UNITS = MappingProxyType({
    "gamma_hat": f"bucket gamma_hat {_GAMMA}", "gamma_bs": f"bucket mean BS gamma {_GAMMA}",
    "gamma_shadow": f"bucket mean shadow gamma Gamma + 2 (s/S) vanna + (s/S)^2 volga {_GAMMA}",
    "corr_bs": "Corr_B(gamma_hat, gamma_bs)", "corr_shadow": "Corr_B(gamma_hat, gamma_shadow)",
    "beta": "spot-vol beta s, absolute vol per unit simple return",
    "improved": "True when corr_shadow > corr_bs (the R6 statement)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class IdShadowScatterData:
    """R6: bucket gamma_hat against gamma_bs and the shadow gamma; mixed ``measures`` (beta label carried)."""

    horizon: str
    gamma_hat: np.ndarray
    gamma_bs: np.ndarray
    gamma_shadow: np.ndarray
    corr_bs: float
    corr_shadow: float
    beta: float
    beta_label: str
    improved: bool
    caption: str
    footer: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _SH_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("gamma_hat", "gamma_bs", "gamma_shadow"), ("corr_bs", "corr_shadow", "beta"))
        object.__setattr__(self, "improved", bool(self.improved))
        if not (self.gamma_hat.shape == self.gamma_bs.shape == self.gamma_shadow.shape):
            raise ValueError("IdShadowScatterData: one value per bucket in every series")


def id_shadow_scatter_data(report, *, horizon) -> IdShadowScatterData:
    """R6 scatter plot data from ``report.r6[horizon]`` (module docstring)."""
    rep = _report(report)
    h = _horizon(rep, horizon)
    r6 = _section(rep, "r6", h)
    if "gamma_shadow" not in r6:
        raise ValueError(f"report.r6[{h!r}] holds no shadow gamma (status {r6.get('status')!r})")
    lab = rep.measures.get("beta", ("P",))[0]
    cap = (f"R6 shadow-gamma test, horizon {h}: bucket gamma_hat against the BS gamma (Corr "
           f"{_f(r6['corr_bs']):.4f}) and against the shadow gamma with s = {rep.beta:+.3g} ({rep.beta_source}; label "
           f"{lab}) (Corr {_f(r6['corr_shadow']):.4f}). Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga is exact "
           "along dsigma = s dS/S0 (ERRATA GV-05); correlations and relative bands, never z-bands (ID5).")
    meas = {"gamma_hat": _QP, "gamma_bs": ("Q",), "gamma_shadow": ("Q", lab), "corr_bs": _QP,
            "corr_shadow": ("Q", lab), "beta": (lab,)}
    return IdShadowScatterData(horizon=h, gamma_hat=np.asarray(r6["gamma_hat"], float),
                               gamma_bs=np.asarray(r6["gamma_bs"], float),
                               gamma_shadow=np.asarray(r6["gamma_shadow"], float), corr_bs=_f(r6["corr_bs"]),
                               corr_shadow=_f(r6["corr_shadow"]), beta=float(rep.beta), beta_label=lab,
                               improved=bool(r6["improved"]), caption=cap, footer=_FOOTER, measures=meas,
                               diagnostics={"beta_source": rep.beta_source, "rule": rep.rule})


# --------------------------------------------------------------------------------------------- #
# power
# --------------------------------------------------------------------------------------------- #
_PW_UNITS = MappingProxyType({
    "ms": "family size m (number of bucket tests)", "alpha": "family-wise level",
    "deltas": "standardized effect delta = beta / SE", "power": "rejection probability; row = m, column = delta",
    "z_B": "Bonferroni critical value Phi^-1(1 - alpha/(2m)) per m",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class IdPowerData:
    """Bonferroni power curves (len(ms), len(deltas)) and z_B per m."""

    ms: np.ndarray
    alpha: float
    deltas: np.ndarray
    power: np.ndarray
    z_B: np.ndarray
    caption: str
    footer: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _PW_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("deltas", "power", "z_B"), ("alpha",), int_arrays=("ms",))
        if self.power.shape != (self.ms.size, self.deltas.size) or self.z_B.shape != (self.ms.size,):
            raise ValueError("IdPowerData: power is (len(ms), len(deltas)) and z_B (len(ms),)")


def id_power_data(*, ms=(9, 15, 45), alpha=0.05, deltas=None) -> IdPowerData:
    """Power curves of one two-sided Bonferroni test in a family of m (module docstring). ``ms``: distinct
    integers >= 1 (at most eight); ``alpha`` in (0, 1); ``deltas``: finite standardized effects (default 0 ... 6
    in 121 points)."""
    from ..attribution.identification import bonferroni_power, z_bonferroni

    if isinstance(ms, (str, bytes)) or np.ndim(ms) != 1 or len(ms) == 0:
        raise ValueError(f"ms must be a non-empty 1-D sequence of integers >= 1, got {ms!r}")
    m_vals = [_count(m, f"ms[{i}]") for i, m in enumerate(list(ms))]
    if len(set(m_vals)) != len(m_vals) or len(m_vals) > 8:
        raise ValueError(f"ms must hold at most eight distinct values, got {m_vals}")
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)) \
            or not (0.0 < float(alpha) < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {alpha!r}")
    d = np.linspace(0.0, 6.0, 121) if deltas is None else _vector(deltas, "deltas")
    pw = np.vstack([np.asarray(bonferroni_power(d, m, float(alpha)), dtype=float).reshape(-1) for m in m_vals])
    zb = np.array([z_bonferroni(m, float(alpha)) for m in m_vals])
    cap = (f"Bonferroni power Phi(delta - z_B) + Phi(-delta - z_B) at family level alpha = {float(alpha):g} for m = "
           + ", ".join(str(m) for m in m_vals) + " bucket tests (z_B = "
           + ", ".join(f"{z:.3f}" for z in zb) + "); delta = loading / SE. More buckets cost power (ID6).")
    return IdPowerData(ms=np.array(m_vals), alpha=float(alpha), deltas=d, power=pw, z_B=zb, caption=cap,
                       footer="Analytic normal-law power of the two-sided test (contract §7.1).")


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def plot_id_a1_recovery(d):
    """A1: loadings with SE bands against the horizon, one series per Greek (slots 1-4). Returns the Figure."""
    _require_data(d, IdA1RecoveryData, "id_a1_recovery_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.columns), "Greeks")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.2, d.caption)
        ax = main.add_subplot()
        x = np.arange(len(d.horizons), dtype=float)
        off = np.linspace(-0.15, 0.15, len(d.columns))
        ax.axhline(1.0, color=INK["baseline"], lw=1.0, ls="--", zorder=1)
        for j, (c, col) in enumerate(zip(d.columns, hues)):
            y = d.loadings[:, j]
            ok = np.isfinite(y)
            if not ok.any():
                continue
            err = np.vstack([y - d.lo[:, j], d.hi[:, j] - y])[:, ok]
            ax.errorbar(x[ok] + off[j], y[ok], yerr=np.where(np.isfinite(err), err, 0.0), fmt="o", color=col,
                        capsize=3, label=c, gid=f"a1:{c}")
        ax.set_xticks(x)
        ax.set_xticklabels(d.horizons)
        ax.set_xlabel("horizon")
        ax.set_ylabel("R1 loading (1 = identified)")
        ax.legend(frameon=False, loc="best")
    return fig


def plot_id_a2_deciles(d):
    """A2: bucket correlation per exposure-ratio decile (bars; NaN deciles left empty). Returns the Figure."""
    _require_data(d, IdA2DecileData, "id_a2_decile_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.0, d.caption)
        ax = main.add_subplot()
        ok = np.isfinite(d.decile_corr)
        ax.bar(d.decile[ok], d.decile_corr[ok], color=PALETTE[0], gid="a2:corr")
        for x_, y_, n_ in zip(d.decile[ok], d.decile_corr[ok], d.decile_n[ok]):
            ax.text(x_, y_, f"{y_:.2f}\nn={n_}", ha="center", va="bottom", fontsize=7, color=INK["secondary"])
        ax.axhline(0.0, color=INK["baseline"], lw=0.8)
        ax.set_xticks(d.decile)
        ax.set_xlabel("exposure-ratio decile (vega relative to gamma, trailing)")
        ax.set_ylabel("Corr_B(gamma_hat, gamma_BS)")
        if not ok.any():
            ax.text(0.5, 0.5, f"R5 {d.status}", transform=ax.transAxes, ha="center", color=INK["muted"])
    return fig


def plot_id_a4_world_compare(d):
    """A4: two scatter panels (BS world, Heston world) of gamma_hat against gamma_bs. Returns the Figure."""
    _require_data(d, IdA4WorldCompareData, "id_a4_world_compare_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 9.0, 4.2, d.caption)
        axes = main.subplots(1, 2)
        for ax, gh, gb, corr, title, col in (
                (axes[0], d.bs_gamma_hat, d.bs_gamma_bs, d.bs_corr, "Black-Scholes world", PALETTE[0]),
                (axes[1], d.heston_gamma_hat, d.heston_gamma_bs, d.heston_corr, "Heston rho < 0 world (as found)",
                 PALETTE[1])):
            ok = np.isfinite(gh) & np.isfinite(gb)
            ax.scatter(gb[ok], gh[ok], color=col, s=22, gid=f"a4:{title}")
            if ok.any():
                lim = [0.0, float(max(gb[ok].max(), gh[ok].max())) * 1.05]
                ax.plot(lim, lim, color=INK["baseline"], ls="--", lw=1.0)
            ax.set_title(f"{title}\nCorr {corr:.3f}", fontsize=9)
            ax.set_xlabel("bucket BS gamma")
            ax.set_ylabel("bucket gamma_hat (R2)")
    return fig


def plot_id_shadow_scatter(d):
    """R6: gamma_hat against gamma_bs (slot 1) and against the shadow gamma (slot 2). Returns the Figure."""
    _require_data(d, IdShadowScatterData, "id_shadow_scatter_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.6, d.caption)
        ax = main.add_subplot()
        ax.scatter(d.gamma_bs, d.gamma_hat, color=PALETTE[0], s=24, label=f"vs BS gamma (Corr {d.corr_bs:.3f})",
                   gid="r6:bs")
        ax.scatter(d.gamma_shadow, d.gamma_hat, color=PALETTE[1], s=24, marker="D",
                   label=f"vs shadow gamma (Corr {d.corr_shadow:.3f})", gid="r6:shadow")
        allv = np.concatenate([d.gamma_bs, d.gamma_shadow, d.gamma_hat])
        allv = allv[np.isfinite(allv)]
        if allv.size:
            lim = [float(min(0.0, allv.min())), float(allv.max()) * 1.05]
            ax.plot(lim, lim, color=INK["baseline"], ls="--", lw=1.0)
        ax.set_xlabel("bucket gamma (BS or shadow)")
        ax.set_ylabel("bucket gamma_hat (R2)")
        ax.legend(frameon=False, loc="upper left")
    return fig


def plot_id_power(d):
    """Bonferroni power curves, one per m (slots in order). Returns the Figure."""
    _require_data(d, IdPowerData, "id_power_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, d.ms.size, "family sizes")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.2, d.caption)
        ax = main.add_subplot()
        for m, z, row, col in zip(d.ms, d.z_B, d.power, hues):
            ax.plot(d.deltas, row, color=col, lw=1.6, label=f"m = {int(m)} (z_B {z:.2f})", gid=f"power:{int(m)}")
        ax.axhline(d.alpha, color=INK["muted"], lw=0.8, ls=":")
        ax.set_xlabel("standardized effect delta = loading / SE")
        ax.set_ylabel("power")
        ax.set_ylim(0.0, 1.0)
        ax.legend(frameon=False, loc="lower right")
    return fig

