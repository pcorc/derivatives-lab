"""MASTER Phase 4 charts (Phase 8): the Monte Carlo SE-ladder chart and the Merton IV-smile generation figure.

Purpose
    The two MASTER Phase 4 charts the Phase 7 close-out pointed to Phase 8 (contract §5.1; SPEC_DERIVATIVES_LAB
    Phase 4 charts): the standard error of each control-variate estimator at equal path count (from a
    ``paths.SELadder``), and the implied-vol smile that Merton jump-diffusion prices generate (``merton.price`` then
    ``vol.implied_vol``). Pure-numpy plot data with captions, plus lazy ``plot_mc_*`` functions;
    ``notebooks/master_charts.py`` builds both figures.

API (contract §5.1; prefix ``mc_``; frozen, eq=False data objects)
    mc_se_ladder_data(ladder) -> McSeLadderData            the ladder's estimators, prices, SEs and VRFs [M]
    mc_merton_smile_data(*, S, K, T, r, q, lam, mu_j, delta, sigma) -> McMertonSmileData
                                                           Merton prices and Black-Scholes IVs on a strike ladder
                                                           per maturity, the ATM skew, the near-money band [M]
    plot_mc_se_ladder(d), plot_mc_merton_smile(d): matplotlib through ``require_extra`` inside each call; save with
    ``dlab.viz.attribution.save_figure``.

Equations
    SE ladder (ERRATA MS-38): VRF_x = (SE_plain / SE_x)^2 at equal n_paths, as ``paths.se_ladder`` computes it; the
        robust ordering is plain > antithetic (ATM / ITM) > delta-CV > delta+gamma-CV, the combined estimator only
        within a band of delta+gamma, and antithetic + delta-CV is not better than delta-CV (the delta-hedge
        residual is even in Z, so antithetic pairs are near duplicates).
    Merton smile (ERRATA MS-37): F = S e^{(r - q)T}, x = ln(K/F); the out-of-the-money option (put for K < F, call
        otherwise) is priced by ``merton.price`` and inverted by ``implied_vol`` (identical IV by parity, better
        conditioned); call prices on the ladder are kept for the convexity-in-K check. ATM skew = (iv(F e^{h}) -
        iv(F e^{-h}))/(2h), h = 0.05 sigma sqrt(T). The smile is convex near the money (|x| <~ sigma sqrt(T)) and
        concave in the wings (every exponential moment is finite, so implied variance grows sublinearly in |x|);
        the ATM skew sign follows sign(mu_J) away from mu_J = 0 (at mu_J = 0 the compensator e^{delta^2/2} > 1
        tilts it).

Units
    Prices per share; strikes and forwards per share; T in years (ACT/365F); implied vols decimal per sqrt(year);
    x dimensionless; skew in vol per unit x; SEs per share; VRFs dimensionless.

Measures
    McSeLadderData "Q" (the ladder's label); McMertonSmileData "Q-model:merton".

Import rules
    Module level: standard library, numpy and private helpers of ``dlab.viz.bs1973``; ``dlab.models`` and
    ``dlab.vol`` load inside the builders; matplotlib only inside the plot functions.

Sources: Phase 8 interface contract §5.1 (viz/mc_lab.py), §5.2 H93-G12, FG1; Phase 7 contract §14 ("Phase 8");
    SPEC_DERIVATIVES_LAB §8 Phase 4 charts (SE ladder, Merton IV smile); catalog MS.C17 (Merton), MS.C10
    (variance reduction); ERRATA MS-37, MS-38. Tag [M].

Limitations
    * The SE ladder is one Monte Carlo sample: the chart shows its SEs, not their sampling error.
    * IVs in the far wings of short maturities can fail (low vega); such cells are NaN with the ``implied_vol``
      reason code in ``iv_code``, never a guessed number.
    * Static figures; every plotted number is in the data object.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .bs1973 import EMPTY, _hues, _plot_kit, _require_data, _scalar, _seal, _vector

__all__ = [
    "McSeLadderData", "mc_se_ladder_data", "plot_mc_se_ladder",
    "McMertonSmileData", "mc_merton_smile_data", "plot_mc_merton_smile",
]

_CUR = "currency per share"
_EST_LABELS = MappingProxyType({
    "plain": "plain", "antithetic": "antithetic", "delta_cv": "Δ control variate",
    "delta_gamma_cv": "Δ + Γ control variates", "combined": "antithetic + Δ + Γ",
})
_SKEW_STEP = 0.05                  # ATM skew finite-difference step, in units of sigma sqrt(T)


# ------------------------------------------------------------------------------------------------ SE ladder
_LADDER_UNITS = MappingProxyType({
    "price": _CUR + " (estimator mean)", "stderr": _CUR + " (standard error at n_paths)",
    "vrf": "dimensionless, (SE_plain / SE_x)^2", "n_paths": "count of paths", "n_steps": "count of time steps",
    "sigma": "Black-Scholes vol, decimal per sqrt(year)", "discount_factor": "dimensionless",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class McSeLadderData:
    """SE-ladder chart data (MASTER Phase 4; ERRATA MS-38): ``estimators`` (m); ``price``, ``stderr``, ``vrf`` as
    the ladder ((m,) for a scalar strike, (m, nK) for a strike vector; read-only copies); ``labels`` (estimator ->
    legend text); n_paths, n_steps, sigma, right, discount_factor; ``caption``. Measure "Q". Read-only."""

    estimators: tuple[str, ...]
    price: np.ndarray
    stderr: np.ndarray
    vrf: np.ndarray
    labels: Mapping[str, str]
    n_paths: int
    n_steps: int
    sigma: float
    right: str
    discount_factor: Any
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _LADDER_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("price", "stderr", "vrf"), ("sigma",), ("n_paths", "n_steps"))
        object.__setattr__(self, "labels", MappingProxyType(dict(self.labels)))
        df = self.discount_factor
        object.__setattr__(self, "discount_factor", float(df) if np.ndim(df) == 0 else
                           np.array(df, dtype=float, copy=True))
        if isinstance(self.discount_factor, np.ndarray):
            self.discount_factor.setflags(write=False)


def mc_se_ladder_data(ladder) -> McSeLadderData:
    """SE-ladder chart data from a ``paths.SELadder`` (contract §5.1, H93-G12): the ladder's arrays copied
    read-only (wiring; nothing recomputed), the estimator labels and a caption with the MS-38 ordering caveat.
    A non-SELadder raises ValueError naming ``ladder``. Deterministic; outside R1."""
    from ..models.paths import SELadder

    if not isinstance(ladder, SELadder):
        raise ValueError(f"ladder must be a paths.SELadder (from paths.se_ladder), got {type(ladder).__name__}")
    diag = ladder.diagnostics
    se = np.atleast_2d(np.asarray(ladder.stderr, dtype=float).T).T
    rows = "; ".join(f"{_EST_LABELS.get(e, e)}: SE {', '.join(f'{v:.4g}' for v in np.atleast_1d(se[j]))}, VRF "
                     f"{', '.join(f'{v:.3g}' for v in np.atleast_1d(np.asarray(ladder.vrf)[j]))}"
                     for j, e in enumerate(ladder.estimators))
    caption = (f"Monte Carlo SE ladder (MASTER Phase 4): standard error of each estimator of a European "
               f"{diag['right']} at equal path count ({ladder.n_paths} paths, {ladder.n_steps} hedge steps, "
               f"σ {diag['sigma']:g}, risk-neutral drift). {rows}. VRF = (SE_plain / SE)². Robust ordering "
               f"(ERRATA MS-38): plain > antithetic (at- and in-the-money) > Δ control variate > Δ + Γ control "
               f"variates; the combined antithetic + Δ + Γ estimator is only within a band of Δ + Γ (not better), "
               f"and antithetic sampling on top of the Δ control variate alone is not better than Δ alone (the hedge "
               f"residual is even in Z). One sample: the SEs are estimates. Measure Q.")
    return McSeLadderData(estimators=tuple(ladder.estimators), price=ladder.price, stderr=ladder.stderr,
                          vrf=ladder.vrf, labels={e: _EST_LABELS.get(e, e) for e in ladder.estimators},
                          n_paths=ladder.n_paths, n_steps=ladder.n_steps, sigma=diag["sigma"], right=diag["right"],
                          discount_factor=diag["discount_factor"], caption=caption,
                          diagnostics={"seed": ladder.seed_info.get("seed"), "beta_source": ladder.beta_source})


# ------------------------------------------------------------------------------------------------ Merton smile
_SMILE_UNITS = MappingProxyType({
    "S": "spot, " + _CUR, "K": "strike, " + _CUR, "T": "years (ACT/365F)", "r": "continuous rate, decimal per year",
    "q": "continuous dividend yield, decimal per year", "lam": "jump intensity per year",
    "mu_j": "mean log jump size, decimal", "delta": "sd of the log jump size, decimal",
    "sigma": "diffusion vol, decimal per sqrt(year)", "F": "forward, " + _CUR, "x": "log-moneyness ln(K/F)",
    "call_price": _CUR + " (Merton call)", "otm_price": _CUR + " (Merton out-of-the-money option)",
    "iv": "Black-Scholes implied vol, decimal per sqrt(year)", "atm_skew": "d iv / d x at x = 0, vol per unit x",
    "near_money": "boolean mask |x| <= sigma sqrt(T)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class McMertonSmileData:
    """Merton IV-smile generation data (MASTER Phase 4; ERRATA MS-37).

    ``K`` (nK,); ``T`` (nT,); ``F`` (nT,); ``x``, ``call_price``, ``otm_price``, ``iv`` (nT, nK); ``iv_code``
    (nT, nK) the ``implied_vol`` reason codes; ``near_money`` (nT, nK) |x| <= sigma sqrt(T); ``atm_skew`` (nT,);
    S, r, q, lam, mu_j, delta, sigma. Measure "Q-model:merton". Read-only.
    """

    S: float
    K: np.ndarray
    T: np.ndarray
    r: float
    q: float
    lam: float
    mu_j: float
    delta: float
    sigma: float
    F: np.ndarray
    x: np.ndarray
    call_price: np.ndarray
    otm_price: np.ndarray
    iv: np.ndarray
    iv_code: np.ndarray
    near_money: np.ndarray
    atm_skew: np.ndarray
    caption: str
    measure: str = "Q-model:merton"
    units: Mapping[str, str] = field(default_factory=lambda: _SMILE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("K", "T", "F", "x", "call_price", "otm_price", "iv", "atm_skew"),
              ("S", "r", "q", "lam", "mu_j", "delta", "sigma"))
        for name, dt in (("iv_code", str), ("near_money", bool)):
            a = np.array(getattr(self, name), dtype=dt, copy=True)
            a.setflags(write=False)
            object.__setattr__(self, name, a)


def _ivs(prices, S, K, T, r, q, rights):
    from ..vol.implied import implied_vol

    iv, info = implied_vol(prices, S, K, T, r, q, rights, return_info=True)
    iv = np.asarray(iv, dtype=float).reshape(np.shape(K))
    code = np.asarray(info["code"]).reshape(np.shape(K))
    return iv, code


def mc_merton_smile_data(*, S, K, T, r, q, lam, mu_j, delta, sigma) -> McMertonSmileData:
    """Merton IV-smile generation data (contract §5.1, H93-G12; ERRATA MS-37).

    For each maturity in ``T`` (scalar or 1-D, each > 0) and the strike ladder ``K`` (1-D, finite, positive):
    Merton calls (``merton.price``, always passing lam, mu_j, delta), the out-of-the-money option (put for
    K < F, call otherwise), its Black-Scholes implied vol (``implied_vol``; reshaped, since it is not R1) with
    reason codes, x = ln(K/F), the |x| <= sigma sqrt(T) band, and the ATM skew by a central difference of IVs at
    K = F e^{+/-h}, h = 0.05 sigma sqrt(T) (recorded as ``diagnostics["skew_step"]`` per maturity). S, r, q, lam,
    mu_j, delta, sigma are finite scalars (bools refused; raises naming the argument; lam, delta >= 0, sigma >
    0, S > 0). Deterministic; outside R1."""
    from ..models import merton

    S = _scalar(S, "S", positive=True)
    r, q, mu_j = _scalar(r, "r"), _scalar(q, "q"), _scalar(mu_j, "mu_j")
    lam, delta = _scalar(lam, "lam"), _scalar(delta, "delta")
    sigma = _scalar(sigma, "sigma", positive=True)
    for name, v in (("lam", lam), ("delta", delta)):
        if v < 0.0:
            raise ValueError(f"{name} must be >= 0, got {v!r}")
    Kv = _vector(K, "K")
    if not np.all(Kv > 0.0):
        raise ValueError(f"K must hold positive strikes, got {Kv.tolist()}")
    Tv = _vector(T, "T")
    if not np.all(Tv > 0.0):
        raise ValueError(f"T must hold positive maturities, got {Tv.tolist()}")
    jumps = dict(lam=lam, mu_j=mu_j, delta=delta)
    F, X, C, OTM, IV, CODE, NEAR, SKEW, STEPS = [], [], [], [], [], [], [], [], []
    for T_ in Tv:
        T_ = float(T_)
        f = S * math.exp((r - q) * T_)
        is_put = Kv < f
        calls = np.asarray(merton.price(S, Kv, T_, r, sigma, q, "call", **jumps).price, dtype=float)
        puts = np.asarray(merton.price(S, Kv, T_, r, sigma, q, "put", **jumps).price, dtype=float)
        otm = np.where(is_put, puts, calls)
        rights = np.where(is_put, "put", "call")
        iv, code = _ivs(otm, S, Kv, T_, r, q, rights)
        h = _SKEW_STEP * sigma * math.sqrt(T_)
        kk = f * np.exp(np.array([-h, h]))
        pk = np.array([float(merton.price(S, kk[0], T_, r, sigma, q, "put", **jumps).price),
                       float(merton.price(S, kk[1], T_, r, sigma, q, "call", **jumps).price)])
        ivk, _ = _ivs(pk, S, kk, T_, r, q, np.array(["put", "call"]))
        x = np.log(Kv / f)
        F.append(f)
        X.append(x)
        C.append(calls)
        OTM.append(otm)
        IV.append(iv)
        CODE.append(code)
        NEAR.append(np.abs(x) <= sigma * math.sqrt(T_))
        SKEW.append((ivk[1] - ivk[0]) / (2.0 * h))
        STEPS.append(h)
    skews = ", ".join(f"T {t:g}: {s:+.3f}" for t, s in zip(Tv, SKEW))
    caption = (f"Merton jump-diffusion implied-vol smile (MASTER Phase 4): Black-Scholes implied vols of Merton "
               f"prices (σ {sigma:g}, λ {lam:g}/year, μ_J {mu_j:g}, δ {delta:g}; S {S:g}, r {r:g}, q {q:g}) against "
               f"x = ln(K/F) for T {', '.join(f'{t:g}' for t in Tv)} years. The smile is convex near the money "
               f"(|x| ≲ σ√T, shaded) but concave in the wings: every exponential moment of the jump law is finite, "
               f"so implied variance grows sublinearly in |x| (ERRATA MS-37; call prices stay convex in K). ATM "
               f"skew d iv/dx: {skews} (its sign follows μ_J away from μ_J = 0). Out-of-the-money options "
               f"inverted (puts below F, calls above). Measure Q-model:merton.")
    return McMertonSmileData(S=S, K=Kv, T=Tv, r=r, q=q, lam=lam, mu_j=mu_j, delta=delta, sigma=sigma,
                             F=np.array(F), x=np.array(X), call_price=np.array(C), otm_price=np.array(OTM),
                             iv=np.array(IV), iv_code=np.array(CODE), near_money=np.array(NEAR),
                             atm_skew=np.array(SKEW), caption=caption,
                             diagnostics={"skew_step": STEPS[0] if len(STEPS) == 1 else tuple(STEPS),
                                          "skew_step_rule": "h = 0.05 sigma sqrt(T) in x"})


# ------------------------------------------------------------------------------------------------ plots
def plot_mc_se_ladder(d):
    """Draw the SE ladder (``McSeLadderData``): horizontal bars of the standard error per estimator (log axis), one
    series slot per strike cell, each bar labelled with its VRF. Returns the Figure (caption = ``d.caption``)."""
    _require_data(d, McSeLadderData, "mc_se_ladder_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    se = np.asarray(d.stderr, dtype=float).reshape(len(d.estimators), -1)
    vrf = np.asarray(d.vrf, dtype=float).reshape(se.shape)
    n_cells = se.shape[1]
    hues = _hues(PALETTE, n_cells, "strike cells")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.6, 1.2 + 0.55 * len(d.estimators) * max(1, n_cells) ** 0.5, d.caption)
        ax = main.add_subplot()
        height = 0.8 / n_cells
        ypos = np.arange(len(d.estimators))
        for c in range(n_cells):
            y = ypos + (c - (n_cells - 1) / 2.0) * height
            bars = ax.barh(y, se[:, c], height=height * 0.92, color=hues[c], gid=f"bar:stderr:{c}",
                           label=f"strike cell {c + 1}" if n_cells > 1 else None)
            for b, v in zip(bars, vrf[:, c]):
                ax.text(b.get_width() * 1.08, b.get_y() + b.get_height() / 2.0, f"VRF {v:,.0f}" if v >= 10 else
                        f"VRF {v:.2f}", va="center", ha="left", fontsize=7.5, color=INK["secondary"])
        ax.set_yticks(ypos, [d.labels[e] for e in d.estimators])
        ax.invert_yaxis()
        ax.set_xscale("log")
        lo, hi = float(np.nanmin(se[se > 0])), float(np.nanmax(se))
        ax.set_xlim(lo / 2.0, hi * 6.0)
        ax.set_xlabel(f"standard error, $ per share ({d.n_paths} paths)")
        ax.set_title("Monte Carlo SE ladder at equal path count", loc="left")
        if n_cells > 1:
            ax.legend(frameon=False, loc="lower right")
    return fig


def plot_mc_merton_smile(d):
    """Draw the Merton smile (``McMertonSmileData``): implied vol against x = ln(K/F), one series slot per maturity,
    the near-money band |x| <= sigma sqrt(T) of the shortest maturity shaded. Returns the Figure."""
    _require_data(d, McMertonSmileData, "mc_merton_smile_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, d.T.size, "maturities")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.4, d.caption)
        ax = main.add_subplot()
        band = d.sigma * math.sqrt(float(d.T.min()))
        ax.axvspan(-band, band, color=INK["neutral"], zorder=0, gid="band:near_money")
        for t in range(d.T.size):
            ax.plot(d.x[t], d.iv[t], color=hues[t], lw=1.5, marker="o", ms=3, gid=f"line:iv:{t}",
                    label=f"T = {d.T[t]:g} years")
        ax.axvline(0.0, color=INK["baseline"], lw=0.8)
        ax.set_xlabel("log-moneyness x = ln(K/F)")
        ax.set_ylabel("Black-Scholes implied vol (decimal per √year)")
        ax.set_title("Merton jump-diffusion: smile generation", loc="left")
        ax.legend(frameon=False)
    return fig
