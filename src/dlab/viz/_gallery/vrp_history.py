"""Variance risk premium history: model-free implied variance against the subsequently realized variance (M03
gallery panel ``gl_vrp_history``, tab "labs").

Purpose
    Show the ex-post VRP over time on a seeded synthetic market: at each as-of session t the implied leg is the
    model-free implied variance (``dlab.measures.mfiv_from_prices``, label ``Q-model-free``) of a synthetic option
    strip quoted at t; the realized leg is the close-to-close realized variance of the h sessions AFTER t
    (``dlab.varswaps.realized.realized_variance``, label ``P``); their difference is the VRP (labels
    (Q-model-free, P)). The P expectation of the window variance under the simulated dynamics is drawn as well
    (label ``P-forecast:ar1_logvar``), so the ex-ante premium (implied minus P expectation) and the ex-post noise
    (P expectation minus realized) are both visible.

Synthetic world (seeded; nothing here is market data)
    log-variance x_k AR(1) per session: x_{k+1} = xbar + phi (x_k - xbar) + s sqrt(1 - phi^2) eps_{k+1},
        xbar = ln(vol_mean^2), phi = exp(-kappa / A), s = logvar_sd (stationary sd), x_0 drawn stationary;
    v_k = exp(x_k) (decimal variance per year of A = 252 sessions);
    return r_k = sqrt(v_{k-1} / A) z_k - v_{k-1} / (2 A),  S_k = S_0 exp(r_1 + ... + r_k)  (P path, zero drift).
    One draw (z_k, eps_k) per session from ``seed`` (row-major, so a longer history extends, never changes, the
    earlier path).
    P expectation at t of the window variance (closed form of the lognormal AR(1), j = 0..h-1):
        E_t[v_{t+j}] = exp(xbar + phi^j (x_t - xbar) + s^2 (1 - phi^{2j}) / 2),  pbar_t = mean_j E_t[v_{t+j}].
    Synthetic Q quotes at t: a flat Black-Scholes smile at sigma_q^2 = (1 + premium) pbar_t, forward F = S_t,
    r = q = 0, T = h / A, on ``n_strikes`` strikes F exp(u sigma_q sqrt(T)), u uniform in [-6, 6]; the implied
    leg is the MFIV of that strip (it recovers sigma_q^2 up to the strip discretization, ERRATA VS-14 / HP-20).

Point in time
    The implied leg at t uses x_t and S_t only (data <= t); the realized leg uses the closes S_t .. S_{t+h} only
    (returns in (t, t+h]); as-of sessions are t_i = i * step, i = 0..n_dates-1, and the path is exactly
    (n_dates - 1) step + h sessions long, so every as-of has a complete realized window (no truncated window).

Equations
    vrp_i = mfiv_i - rv_i  (decimal variance per year of A sessions; same window, same annualization A on both legs)
    vrp_vol_points_i = 100 (sqrt(mfiv_i) - sqrt(rv_i))
    rv_i = (A / h) sum_{k=t_i+1}^{t_i+h} ln(S_k / S_{k-1})^2  (var_points / 1e4 of ``realized_variance``, N_exp = h)

Units
    Variances decimal per year of A = 252 sessions (tau = h / A on both legs, ERRATA GV-15: session time, not
    calendar time); vols decimal per sqrt(year); VRP in vol points (100 per unit decimal vol); spot currency per
    share; sessions counts.

Sources: docs/milestones/M03_visualization-complete/PLAN.md (Should chart 8, VRP history); SPEC_variance_swaps
    §3.1, §3.4; SPEC_heston_pq_box_rates §3.6 (VRP); specs/COMPONENT_CATALOG.md VS.C03, VS.C04, HP.C11; ERRATA
    HP-21 (matched variance, same tau on both legs), GV-15 (sessions vs calendar time), VS-14 / HP-20 (strip
    discretization bias); docs/conventions.md §4 (labels), §7 (point in time).

Limitations
    * The ``dlab.viz.risk`` VRP-history template (``risk_vrp_history_data``) draws the ex-ANTE VRP of
      ``volforecast.vrp.vrp_rows`` (MFIV minus a P-forecast provider); the ex-post realized leg is out of that
      contract's scope (contract §14), so this panel builds its own rows from the library legs rather than
      wrapping the template.
    * The Q quotes are synthetic (a flat smile scaled by a constant variance premium); no skew, jumps or
      term-structure effects. The strip's discretization bias (about +0.2% of variance at the defaults) is in the
      implied leg and reported in ``diagnostics``.
    * The squared Ito drift term enters rv (order v^2 / A^2, negligible); no mean subtraction (market convention).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _count, _seal

__all__ = ["GlVrpHistoryData", "gl_vrp_history_data", "plot_gl_vrp_history"]

_VAR = "decimal variance per year of 252 sessions"
_P_FORECAST = "P-forecast:ar1_logvar"

_UNITS = MappingProxyType({
    "asof": "session date (numpy datetime64[D], synthetic business-day calendar)",
    "asof_index": "session index of each as-of date (sessions since the path start)",
    "spot": "currency per share (synthetic P path, sessions 0..N)",
    "variance_state": _VAR + " (spot variance v_k of the simulated path, sessions 0..N-1)",
    "implied_variance": _VAR + " (model-free implied variance of the strip quoted at the as-of)",
    "quote_vol": "decimal per sqrt(year) (flat Black-Scholes vol of the synthetic quotes)",
    "realized_variance": _VAR + " (close-to-close, returns in (asof, asof + horizon])",
    "p_expected_variance": _VAR + " (closed-form P expectation at the as-of of the window variance)",
    "vrp": _VAR + " (implied_variance - realized_variance)",
    "vrp_vol_points": "vol points (100 (sqrt(implied_variance) - sqrt(realized_variance)))",
    "mean_vrp_vol_points": "vol points (sample mean of vrp_vol_points)",
    "mean_vrp_stderr": "vol points (naive standard error of the mean; overlapping windows make it optimistic)",
    "n_dates": "count of as-of sessions", "step": "sessions between as-of dates",
    "horizon": "sessions in each realized window (also the option tenor h)",
    "n_strikes": "count of strikes in each synthetic strip",
    "vol_mean": "decimal per sqrt(year) (sqrt of the median spot variance exp(xbar))",
    "kappa": "per year (mean reversion of log-variance)",
    "logvar_sd": "dimensionless (stationary sd of log-variance)",
    "premium": "dimensionless (implied variance / P expectation - 1 of the synthetic quotes)",
    "S0": "currency per share",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlVrpHistoryData:
    """Implied (Q-model-free) and subsequently realized (P) variance per as-of session, with their difference."""

    asof: np.ndarray
    asof_index: np.ndarray
    spot: np.ndarray
    variance_state: np.ndarray
    implied_variance: np.ndarray
    quote_vol: np.ndarray
    realized_variance: np.ndarray
    p_expected_variance: np.ndarray
    vrp: np.ndarray
    vrp_vol_points: np.ndarray
    mean_vrp_vol_points: float
    mean_vrp_stderr: float
    n_dates: int
    step: int
    horizon: int
    n_strikes: int
    vol_mean: float
    kappa: float
    logvar_sd: float
    premium: float
    S0: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        object.__setattr__(self, "asof", np.array(self.asof, dtype="datetime64[D]"))
        self.asof.setflags(write=False)
        _seal(self, ("spot", "variance_state", "implied_variance", "quote_vol", "realized_variance",
                     "p_expected_variance", "vrp", "vrp_vol_points"),
              ("mean_vrp_vol_points", "mean_vrp_stderr", "vol_mean", "kappa", "logvar_sd", "premium", "S0"),
              ("n_dates", "step", "horizon", "n_strikes"), ("asof_index",))


def _positive(x: Any, name: str, *, lower: float = 0.0) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number > {lower:g}, got {x!r}")
    v = float(x)
    if not math.isfinite(v) or v <= lower:
        raise ValueError(f"{name} must be a finite real number > {lower:g}, got {v!r}")
    return v


def gl_vrp_history_data(*, n_dates: int = 60, step: int = 5, horizon: int = 21, vol_mean: float = 0.18,
                        kappa: float = 4.0, logvar_sd: float = 0.45, premium: float = 0.15, S0: float = 100.0,
                        n_strikes: int = 121, seed: Any = 0) -> GlVrpHistoryData:
    """Ex-post VRP history on a seeded synthetic market (module docstring for the model and equations).

    Implied leg ``dlab.measures.mfiv_from_prices`` on a Black-Scholes strip (``dlab.models.black_scholes``);
    realized leg ``dlab.varswaps.realized.realized_variance``. ValueError on invalid inputs (counts must be
    integers, n_dates >= 2, horizon >= 2, n_strikes >= 11; vol_mean, kappa, logvar_sd, S0 > 0; premium > -1).
    """
    from dlab.core.daycount import SESSIONS_PER_YEAR
    from dlab.measures import mfiv_from_prices
    from dlab.models import black_scholes
    from dlab.varswaps.conventions import VAR_POINTS_PER_UNIT
    from dlab.varswaps.realized import realized_variance
    from dlab.volforecast.base import VOL_POINTS

    n_dates = _count(n_dates, "n_dates", 2)
    step = _count(step, "step", 1)
    horizon = _count(horizon, "horizon", 2)
    n_strikes = _count(n_strikes, "n_strikes", 11)
    vol_mean = _positive(vol_mean, "vol_mean")
    kappa = _positive(kappa, "kappa")
    logvar_sd = _positive(logvar_sd, "logvar_sd")
    premium = _positive(premium, "premium", lower=-1.0)
    S0 = _positive(S0, "S0")
    if isinstance(seed, (bool, np.bool_)) or not (seed is None or isinstance(seed, (int, np.integer,
                                                                                      np.random.Generator))):
        raise ValueError(f"seed must be an int or a numpy Generator, got {seed!r}")
    if seed is None:
        raise ValueError("seed must be an int or a numpy Generator (None is not reproducible)")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(int(seed))

    A = int(SESSIONS_PER_YEAR)
    N = (n_dates - 1) * step + horizon                      # sessions of returns; closes 0..N
    phi = math.exp(-kappa / A)
    xbar = math.log(vol_mean ** 2)
    draws = rng.standard_normal((N + 1, 2))                 # row k: (z_k, eps_k); row 0 seeds x_0
    x = np.empty(N)
    x[0] = xbar + logvar_sd * draws[0, 1]
    innov = logvar_sd * math.sqrt(1.0 - phi * phi)
    for k in range(1, N):
        x[k] = xbar + phi * (x[k - 1] - xbar) + innov * draws[k, 1]
    v = np.exp(x)
    ret = np.sqrt(v / A) * draws[1:, 0] - v / (2.0 * A)
    spot = S0 * np.exp(np.concatenate(([0.0], np.cumsum(ret))))

    idx = np.arange(n_dates, dtype=np.int64) * step
    j = np.arange(horizon, dtype=float)
    T = horizon / A
    u = np.linspace(-6.0, 6.0, n_strikes)
    iv = np.empty(n_dates)
    qv = np.empty(n_dates)
    rv = np.empty(n_dates)
    pe = np.empty(n_dates)
    disc = np.empty(n_dates)
    iv_label, rv_label, statuses = set(), set(), []
    for i, t in enumerate(idx):
        pe[i] = float(np.mean(np.exp(xbar + phi ** j * (x[t] - xbar) + 0.5 * logvar_sd ** 2 * (1.0 - phi ** (2 * j)))))
        sq = math.sqrt((1.0 + premium) * pe[i])
        qv[i] = sq
        F = float(spot[t])
        K = F * np.exp(u * sq * math.sqrt(T))
        C = black_scholes.price(F, K, T, 0.0, sq, 0.0, "call").price
        P = black_scholes.price(F, K, T, 0.0, sq, 0.0, "put").price
        m = mfiv_from_prices(K, C, P, T=T, F=F, DF=1.0)
        iv[i] = m.implied_variance
        disc[i] = m.discretization_estimate
        statuses.append(str(m.diagnostics.get("status", "ok")))
        iv_label.update(m.measures["implied_variance"])
        r = realized_variance(spot[t:t + horizon + 1], A=A, N_exp=horizon)
        rv[i] = r.var_points / VAR_POINTS_PER_UNIT
        rv_label.add(r.measure)
    if len(iv_label) != 1 or len(rv_label) != 1:
        raise ValueError(f"inconsistent leg labels: implied {sorted(iv_label)}, realized {sorted(rv_label)}")
    q_lab, p_lab = iv_label.pop(), rv_label.pop()
    vrp = iv - rv
    vp = VOL_POINTS * (np.sqrt(iv) - np.sqrt(rv))
    mean_vp = float(np.mean(vp))
    se = float(np.std(vp, ddof=1) / math.sqrt(n_dates))
    asof = np.busday_offset(np.datetime64("2025-01-02"), idx, roll="forward")
    ex_ante = float(np.mean(VOL_POINTS * (np.sqrt(iv) - np.sqrt(pe))))
    seed_txt = "Generator" if isinstance(seed, np.random.Generator) else repr(int(seed))
    caption = (f"Synthetic seeded market (seed {seed_txt}): {n_dates} as-of sessions every {step} sessions, "
               f"{horizon}-session window. Implied leg: model-free implied variance of a flat-smile strip at "
               f"(1 + {premium:g}) x the P expectation ({q_lab}); realized leg: close-to-close variance of the "
               f"{horizon} sessions after each as-of ({p_lab}); VRP = implied - realized. Mean VRP {mean_vp:.2f} "
               f"vol points (naive SE {se:.2f}; overlapping windows); ex-ante mean (implied - P expectation) "
               f"{ex_ante:.2f} vol points. Annualized on 252 sessions on both legs.")
    measures = {
        "asof": (q_lab, p_lab), "asof_index": (q_lab, p_lab), "spot": (p_lab,), "variance_state": (p_lab,),
        "implied_variance": (q_lab,), "quote_vol": ("Q-model:black_scholes_flat",),
        "realized_variance": (p_lab,), "p_expected_variance": (_P_FORECAST,), "vrp": (q_lab, p_lab),
        "vrp_vol_points": (q_lab, p_lab), "mean_vrp_vol_points": (q_lab, p_lab),
        "mean_vrp_stderr": (q_lab, p_lab),
    }
    return GlVrpHistoryData(
        asof=asof, asof_index=idx, spot=spot, variance_state=v, implied_variance=iv, quote_vol=qv,
        realized_variance=rv, p_expected_variance=pe, vrp=vrp, vrp_vol_points=vp, mean_vrp_vol_points=mean_vp,
        mean_vrp_stderr=se, n_dates=n_dates, step=step, horizon=horizon, n_strikes=n_strikes, vol_mean=vol_mean,
        kappa=kappa, logvar_sd=logvar_sd, premium=premium, S0=S0, caption=caption, measures=measures,
        diagnostics={"seed": seed_txt,
                     "mfiv_status": tuple(statuses), "discretization_estimate": disc,
                     "ex_ante_mean_vrp_vol_points": ex_ante, "point_in_time": True, "lookahead": False,
                     "sessions_per_year": A, "synthetic": True})


def plot_gl_vrp_history(d: GlVrpHistoryData):
    """Top: implied, realized and P-expected vol per as-of; bottom: VRP in vol points with its mean."""
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 6.0), sharex=True, gridspec_kw={"height_ratios": (3, 2)})
    t = d.asof.astype("datetime64[D]").astype(object)
    ax1.plot(t, 100 * np.sqrt(d.implied_variance), color="#4c72b0", lw=1.6, marker="o", ms=3,
             label="implied, model-free (Q-model-free)")
    ax1.plot(t, 100 * np.sqrt(d.p_expected_variance), color="#8c8c8c", lw=1.0, ls="--",
             label=f"P expectation ({_P_FORECAST})")
    ax1.plot(t, 100 * np.sqrt(d.realized_variance), color="#c44e52", lw=1.4, marker="s", ms=3,
             label=f"subsequently realized, next {d.horizon} sessions (P)")
    ax1.set_ylabel("volatility (% per sqrt(year))")
    ax1.set_xlabel("as-of session (date)")
    ax1.legend(fontsize=8, frameon=False)
    ax1.set_title("Variance risk premium history: implied vs subsequently realized", fontsize=10)
    colors = np.where(d.vrp_vol_points >= 0, "#55a868", "#c44e52")
    width = max(1, int(d.step * 7 // 5) - 1)
    ax2.bar(t, d.vrp_vol_points, width=width, color=colors)
    ax2.axhline(0.0, color="black", lw=0.8)
    ax2.axhline(d.mean_vrp_vol_points, color="#4c72b0", ls="--", lw=1.0,
                label=f"mean {d.mean_vrp_vol_points:.2f} (SE {d.mean_vrp_stderr:.2f})")
    ax2.set_ylabel("VRP (vol points)")
    ax2.set_xlabel("as-of session (date)")
    ax2.set_title("VRP = implied - realized (Q-model-free minus P)", fontsize=9)
    ax2.legend(fontsize=8, frameon=False)
    for lab in ax2.get_xticklabels():
        lab.set_rotation(30)
        lab.set_ha("right")
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig
