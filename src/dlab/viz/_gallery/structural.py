"""Structural credit spread and warrant value, Black-Scholes (1973) (M03 gallery chart ``structural``; tab "variance").

Three panels, all risk-neutral model values (measure ``Q-model:<id>``), computed by the library:

* **Credit-spread term structure.** For ``n_levels`` face-to-firm ratios F/V evenly spaced on
  [``lev_low``, ``lev_high``] and debt maturities T on (0, ``T_max``], the spread of pure-discount debt over the
  riskless rate from ``dlab.structural.bs1973.structural_value`` (V fixed, asset volatility ``sigma_V``):
      s = -log1p(-discount / (F e^{-rT})) / T  (discount <= F e^{-rT}/2),  else  -ln(D / (F e^{-rT})) / T,
  discount = BS_put(V, F) (ERRATA BS-25). Shown in basis points (1e4 x decimal per year, continuous).
* **Equity and debt against firm value.** At face ``face`` and maturity ``T``: E = BS_call(V, F) (paper formula
  (13)), D = F e^{-rT} N(d2) + V N(-d1), so E + D = V; the riskless debt F e^{-rT} is drawn for reference.
* **Warrant against a plain call (dilution).** Per-warrant value under dilution m/n = ``dilution`` from
  ``dlab.structural.warrants.warrant_price``: the fixed point W = lam BS(S + (m/n) W, K), lam = n/(n + m)
  (ERRATA BS-02, BS-13; never v1's 1/2 BS((S+W)/2, K/2), BS-01), against the undiluted Black-Scholes call
  BS(S, K) from ``dlab.models.black_scholes.price`` at the same sigma (the volatility of total equity).
  The gap BS(S, K) - W > 0 is the dilution effect.

Sources: SPEC_black_scholes_1973 v1 §3.5, v2 §3.7-§3.8, §6.3-§6.4 (Black & Scholes 1973 pp. 648-652, formula (13));
specs/COMPONENT_CATALOG.md (structural, warrants); ERRATA BS-01, BS-02, BS-13, BS-25;
docs/milestones/M03_visualization-complete/PLAN.md (chart 20, coverage of ``dlab.structural``);
docs/conventions.md §4.

Limitations: pure-discount debt only (coupon debt makes equity a compound option and is refused by the library);
V and sigma_V are model inputs, not observable (the (E, sigma_E) -> (V, sigma_V) inversion is out of scope); no
payouts before maturity; the warrant's sigma is the volatility of total equity (stock + warrants), so the stock is
not lognormal in this construction; spreads are model outputs, not market spreads.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlStructuralData", "gl_structural_data", "plot_gl_structural"]

_M_STRUCT = "Q-model:bs1973-structural"
_M_WARRANT = "Q-model:bs1973-warrant"
_M_BS = "Q-model:bs"
_CUR = "currency (unit of V and F)"
_SH = "currency per share"

_UNITS = MappingProxyType({
    "maturities": "years (ACT/365F)", "leverage": "dimensionless: face value F / firm value V",
    "spread_bp": "basis points per year (1e4 x decimal, continuously compounded over r)",
    "firm_value": _CUR, "equity": _CUR, "debt": _CUR, "riskless_debt": _CUR + ": F e^{-rT}",
    "share_price": _SH, "warrant": "currency per warrant (stock-price units; converts 1:1 at the strike)",
    "plain_call": _SH + " (undiluted Black-Scholes call)", "dilution_gap": _SH + ": plain call - warrant",
    "V": _CUR, "face": _CUR, "T": "years (ACT/365F)", "r": "decimal per year, continuous",
    "sigma_V": "decimal per sqrt(year) (firm asset volatility)", "warrant_strike": _SH,
    "warrant_T": "years (ACT/365F)", "sigma_E": "decimal per sqrt(year) (volatility of total equity)",
    "dilution": "dimensionless: m/n, warrants per share",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlStructuralData:
    """Spread term structure, equity/debt split and diluted warrant values (Black-Scholes 1973)."""

    maturities: np.ndarray
    leverage: np.ndarray
    spread_bp: np.ndarray
    firm_value: np.ndarray
    equity: np.ndarray
    debt: np.ndarray
    riskless_debt: float
    share_price: np.ndarray
    warrant: np.ndarray
    plain_call: np.ndarray
    dilution_gap: np.ndarray
    V: float
    face: float
    T: float
    r: float
    sigma_V: float
    warrant_strike: float
    warrant_T: float
    sigma_E: float
    dilution: float
    caption: str
    measures: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({
        "spread_bp": _M_STRUCT, "equity": _M_STRUCT, "debt": _M_STRUCT, "riskless_debt": _M_STRUCT,
        "warrant": _M_WARRANT, "plain_call": _M_BS, "dilution_gap": (_M_BS, _M_WARRANT)}))
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("maturities", "leverage", "spread_bp", "firm_value", "equity", "debt", "share_price",
                     "warrant", "plain_call", "dilution_gap"),
              ("riskless_debt", "V", "face", "T", "r", "sigma_V", "warrant_strike", "warrant_T", "sigma_E",
               "dilution"))


def _real(x: Any, name: str, *, positive: bool = False, nonneg: bool = False) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    x = float(x)
    if positive and x <= 0.0:
        raise ValueError(f"{name} must be > 0, got {x!r}")
    if nonneg and x < 0.0:
        raise ValueError(f"{name} must be >= 0, got {x!r}")
    return x


def _int(x: Any, name: str, lo: int) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {x!r}")
    return int(x)


def gl_structural_data(*, V: float = 100.0, face: float = 70.0, T: float = 5.0, r: float = 0.03,
                       sigma_V: float = 0.25, lev_low: float = 0.3, lev_high: float = 0.9, n_levels: int = 4,
                       T_max: float = 10.0, n_maturities: int = 60, n_points: int = 121,
                       warrant_strike: float = 100.0, warrant_T: float = 3.0, sigma_E: float = 0.3,
                       dilution: float = 0.5) -> GlStructuralData:
    """Credit-spread term structure, equity/debt against firm value, and warrant against plain call."""
    from dlab.models import black_scholes
    from dlab.structural.bs1973 import structural_value
    from dlab.structural.warrants import warrant_price

    V = _real(V, "V", positive=True)
    face = _real(face, "face", positive=True)
    T = _real(T, "T", positive=True)
    r = _real(r, "r")
    sV = _real(sigma_V, "sigma_V", positive=True)
    lo, hi = _real(lev_low, "lev_low", positive=True), _real(lev_high, "lev_high", positive=True)
    if lo > hi:
        raise ValueError(f"need lev_low <= lev_high, got {lo!r}, {hi!r}")
    n_lv = _int(n_levels, "n_levels", 1)
    T_max = _real(T_max, "T_max", positive=True)
    n_T = _int(n_maturities, "n_maturities", 2)
    n_pt = _int(n_points, "n_points", 3)
    Kw = _real(warrant_strike, "warrant_strike", positive=True)
    Tw = _real(warrant_T, "warrant_T", positive=True)
    sE = _real(sigma_E, "sigma_E", positive=True)
    dil = _real(dilution, "dilution", nonneg=True)

    # 1. spread term structure: rows = leverage levels, columns = maturities
    lev = np.linspace(lo, hi, n_lv)
    mats = np.linspace(T_max / n_T, T_max, n_T)
    term = structural_value(V, (lev * V)[:, None], mats[None, :], r, sV)
    spread_bp = 1e4 * np.asarray(term.credit_spread, dtype=float)

    # 2. equity and debt against firm value at one face and maturity
    Vg = np.linspace(face * 0.02, face * 3.0, n_pt)
    split = structural_value(Vg, face, T, r, sV)
    E, D = np.asarray(split.equity, dtype=float), np.asarray(split.debt, dtype=float)
    riskless = float(np.asarray(split.riskless_debt).reshape(-1)[0])

    # 3. warrant under dilution against the undiluted call at the same sigma
    Sg = np.linspace(0.2 * Kw, 2.0 * Kw, n_pt)
    w = warrant_price(Sg, Kw, Tw, r, sE, n_shares=1.0, n_warrants=dil)
    W = np.asarray(w.price, dtype=float)
    C = np.asarray(black_scholes.price(Sg, Kw, Tw, r, sE, 0.0, "call").price, dtype=float)

    i_mid = n_lv // 2
    return GlStructuralData(
        maturities=mats, leverage=lev, spread_bp=spread_bp, firm_value=Vg, equity=E, debt=D,
        riskless_debt=riskless, share_price=Sg, warrant=W, plain_call=C, dilution_gap=C - W, V=V, face=face, T=T,
        r=r, sigma_V=sV, warrant_strike=Kw, warrant_T=Tw, sigma_E=sE, dilution=dil,
        caption=(f"Black-Scholes (1973) structural model, firm value V {V:g}, asset vol {sV:g}, r {r:g}: spread "
                 f"of pure-discount debt over r for face/V {lo:g}-{hi:g} (at F/V {lev[i_mid]:.2f} and "
                 f"T {mats[-1]:g} y: {spread_bp[i_mid, -1]:.0f} bp). Equity = call on V struck at face {face:g}, "
                 f"debt = V - equity (T {T:g} y). Warrant (m/n {dil:g}, K {Kw:g}, T {Tw:g} y, equity vol {sE:g}) "
                 f"solves W = lam BS(S + (m/n) W, K), lam = n/(n+m) (ERRATA BS-02, BS-13). All Q-model values."),
        diagnostics={"structural_model_id": term.model_id, "warrant_model_id": w.model_id,
                     "warrant_lam": float(w.lam), "warrant_max_iterations": int(np.max(w.iterations)),
                     "spread_n_nonfinite": int(np.sum(~np.isfinite(spread_bp))),
                     "warrant_n_not_ok": int(np.sum(np.asarray(w.diagnostics.get("codes", ())) != "ok")),
                     "model_assumptions": split.diagnostics.get("model_assumptions")})


def plot_gl_structural(d: GlStructuralData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.0, 4.4))
    cmap = plt.get_cmap("viridis")
    n = len(d.leverage)
    for i, lv in enumerate(d.leverage):
        a1.plot(d.maturities, d.spread_bp[i], color=cmap(0.85 * i / max(n - 1, 1)), lw=1.5, label=f"F/V {lv:.2f}")
    a1.set_xlabel("debt maturity T (years)")
    a1.set_ylabel("credit spread over r (bp per year)")
    a1.set_title(f"Spread term structure (V {d.V:g}, asset vol {d.sigma_V:g})", fontsize=9)
    a1.legend(fontsize=7)

    a2.plot(d.firm_value, d.equity, color="#4c72b0", lw=1.6, label="equity E = call on V")
    a2.plot(d.firm_value, d.debt, color="#c44e52", lw=1.6, label="risky debt D")
    a2.plot(d.firm_value, d.equity + d.debt, color="black", lw=0.8, ls=":", label="E + D = V")
    a2.axhline(d.riskless_debt, color="#55a868", lw=1, ls="--", label=f"riskless debt F e^(-rT) {d.riskless_debt:.1f}")
    a2.set_xlabel("firm (asset) value V (currency)")
    a2.set_ylabel("claim value (currency)")
    a2.set_title(f"Equity and debt, face {d.face:g}, T {d.T:g} y", fontsize=9)
    a2.legend(fontsize=7)

    a3.plot(d.share_price, d.plain_call, color="#4c72b0", lw=1.6, label="plain call BS(S, K)")
    a3.plot(d.share_price, d.warrant, color="#c44e52", lw=1.6, label=f"warrant, m/n {d.dilution:g}")
    a3.fill_between(d.share_price, d.warrant, d.plain_call, color="#c44e52", alpha=0.15, label="dilution effect")
    a3.set_xlabel("share price S (currency per share)")
    a3.set_ylabel("value (currency per warrant / call)")
    a3.set_title(f"Warrant vs call, K {d.warrant_strike:g}, T {d.warrant_T:g} y, equity vol {d.sigma_E:g}",
                 fontsize=9)
    a3.legend(fontsize=7)
    fig.suptitle("Structural credit spread and warrant value (Black-Scholes 1973)", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=6.5, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    return fig
