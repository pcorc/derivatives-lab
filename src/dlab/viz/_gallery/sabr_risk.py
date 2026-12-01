"""SABR risk bars (M03 gallery chart ``sabr_risk``; tab "qcal").

For a small set of strikes around the forward, K_i = F (1 + width u_i), u_i evenly spaced on [-1, 1]
(``n_strikes`` of them; one strike is the forward itself), the SABR sensitivities of a European option from
``dlab.vol.sabr.sabr_risks`` (Hagan et al. 2002 lognormal smile, Black-76 at sigma_B; raw calculus):

* deltas dV/dF under the four conventions of ``DELTA_CONVENTIONS``: alpha fixed (Hagan's delta, the default),
  sigma_ATM fixed, sticky strike (the Black delta at fixed sigma_B) and the Bartlett (2006) delta
  Delta_alpha + vega_B (d sigma_B / d alpha) rho nu / F^beta (a project extension, tag [X] in the library);
* vegas: vega_B = dV/d sigma_B (per 1.00 of sigma_B) and the Hagan vega dV/d sigma_ATM (per 1.00 of sigma_ATM);
* the parameter risks dV/d alpha (per 1.00 of alpha, alpha in F^(1 - beta) units), dV/d rho and dV/d nu
  (``hold="alpha"``: the literal partials; ``hold="atm"``: sigma_ATM held, alpha re-solved, so they vanish at K = F).

Nothing is recomputed here: every number is a field of the library's ``SABRRisks``, plus the price and sigma_B of
``dlab.vol.sabr.price``. Measure ``Q-model:sabr``.

Sources: contract SB6-SB8; spec SPEC_DERIVATIVES_LAB §3.9; Hagan et al. (2002) eq. (2.17a) and §3; ERRATA MS-09,
MS-35, MS-36; docs/milestones/M03_visualization-complete/PLAN.md (chart 17, M02 Could tier); docs/conventions.md §4.

Limitations: the Hagan expansion is asymptotic (long expiries and large nu sqrt(T) lose accuracy; a breakdown
cell is NaN with its code in ``diagnostics["codes"]``); forward-based, no dividend yield (a spot caller passes
F = S e^{(r - q) T}); the library's derivatives of sigma_B are central differences (relative step 1e-4); the
Bartlett delta is a project extension not reviewed in the research phase.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlSabrRiskData", "gl_sabr_risk_data", "plot_gl_sabr_risk"]

_CUR = "currency per unit of the forward"
_UNITS = MappingProxyType({
    "K": _CUR, "moneyness": "dimensionless (K / F)", "price": _CUR, "sigma_b": "decimal per sqrt(year)",
    "delta_alpha_fixed": "dV/dF per 1.00 of F, alpha held (dimensionless)",
    "delta_atm_fixed": "dV/dF per 1.00 of F, sigma_ATM held (dimensionless)",
    "delta_sticky_strike": "dV/dF per 1.00 of F, sigma_B held (dimensionless)",
    "delta_bartlett": "dV/dF per 1.00 of F, Bartlett (2006) backbone-adjusted (dimensionless)",
    "vega_black": _CUR + " per 1.00 of sigma_B",
    "vega_hagan": _CUR + " per 1.00 of sigma_ATM",
    "vega_alpha": _CUR + " per 1.00 of alpha (alpha in F^(1 - beta) units)",
    "rho_risk": _CUR + " per 1.00 of rho",
    "nu_risk": _CUR + " per 1.00 of nu (annualized vol-of-vol, decimal)",
    "sigma_atm": "decimal per sqrt(year)",
    "F": _CUR, "T": "years (ACT/365F)", "r": "decimal per year, continuous",
    "alpha": "F^(1 - beta) units", "beta": "dimensionless", "rho": "dimensionless",
    "nu": "decimal per sqrt(year) (vol-of-vol)", "width": "dimensionless (fraction of F)",
    "n_strikes": "count of strikes",
})
_ARRAYS = ("K", "moneyness", "price", "sigma_b", "delta_alpha_fixed", "delta_atm_fixed", "delta_sticky_strike",
           "delta_bartlett", "vega_black", "vega_hagan", "vega_alpha", "rho_risk", "nu_risk")


@dataclass(frozen=True, kw_only=True, eq=False)
class GlSabrRiskData:
    """SABR deltas, vegas and parameter risks of one option type at a few strikes (``vol.sabr.sabr_risks``)."""

    K: np.ndarray
    moneyness: np.ndarray
    price: np.ndarray
    sigma_b: np.ndarray
    delta_alpha_fixed: np.ndarray
    delta_atm_fixed: np.ndarray
    delta_sticky_strike: np.ndarray
    delta_bartlett: np.ndarray
    vega_black: np.ndarray
    vega_hagan: np.ndarray
    vega_alpha: np.ndarray
    rho_risk: np.ndarray
    nu_risk: np.ndarray
    sigma_atm: float
    F: float
    T: float
    r: float
    alpha: float
    beta: float
    rho: float
    nu: float
    width: float
    n_strikes: int
    right: str
    hold: str
    caption: str
    measure: str = "Q-model:sabr"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, _ARRAYS, ("sigma_atm", "F", "T", "r", "alpha", "beta", "rho", "nu", "width"), ("n_strikes",))


def gl_sabr_risk_data(*, F: float = 100.0, T: float = 1.0, r: float = 0.02, alpha: float = 2.0, beta: float = 0.5,
                      rho: float = -0.3, nu: float = 0.5, width: float = 0.1, n_strikes: int = 5,
                      right: str = "call", hold: str = "alpha") -> GlSabrRiskData:
    """SABR risks at K = F (1 + width u), u on [-1, 1] (``n_strikes`` points), from ``vol.sabr.sabr_risks``.

    ``width`` must lie in (0, 1) (strikes stay positive), ``n_strikes`` in [1, 15] (a bar chart, not a smile);
    a single strike is the forward. Every other input follows the ``vol.sabr`` input policy (ValueError on an
    invalid F, T, alpha, beta, rho, nu, right or hold)."""
    from dlab.vol import sabr as _sabr
    if isinstance(n_strikes, bool) or not isinstance(n_strikes, (int, np.integer)) or not 1 <= n_strikes <= 15:
        raise ValueError(f"n_strikes must be an integer in [1, 15], got {n_strikes!r}")
    if isinstance(width, bool) or not isinstance(width, (int, float)) or not math.isfinite(width) \
            or not 0.0 < width < 1.0:
        raise ValueError(f"width must be a finite number in (0, 1), got {width!r}")
    n = int(n_strikes)
    u = np.linspace(-1.0, 1.0, n) if n > 1 else np.zeros(1)
    K = float(F) * (1.0 + float(width) * u)
    risks = _sabr.sabr_risks(F, K, T, r, alpha, beta, rho, nu, right, hold=hold)
    px = _sabr.price(F, K, T, r, alpha, beta, rho, nu, right)
    sig_atm = float(_sabr.hagan_atm_vol(F, T, alpha, beta, rho, nu))
    codes = tuple(str(c) for c in np.atleast_1d(risks.diagnostics["codes"]))
    n_bad = sum(c != "ok" for c in codes)
    caption = (f"SABR (Hagan 2002) {right}s, F {F:g}, T {T:g} y, r {r:g}; alpha {alpha:g}, beta {beta:g}, "
               f"rho {rho:g}, nu {nu:g} (sigma_ATM {sig_atm:.4f}); strikes F x (1 +/- {width:g}). Risks "
               f"{'at fixed alpha' if hold == 'alpha' else 'with sigma_ATM held (alpha re-solved)'}; raw calculus, "
               f"per 1.00 of each variable. Measure Q-model:sabr."
               + (f" {n_bad} strike(s) not computable: {sorted(set(codes) - {'ok'})}." if n_bad else ""))
    dl = risks.deltas
    return GlSabrRiskData(
        K=K, moneyness=K / float(F), price=np.atleast_1d(px.price),
        sigma_b=np.atleast_1d(px.diagnostics["sigma_b"]),
        delta_alpha_fixed=dl["alpha_fixed"], delta_atm_fixed=dl["atm_fixed"],
        delta_sticky_strike=dl["sticky_strike"], delta_bartlett=dl["bartlett"],
        vega_black=risks.vega_black, vega_hagan=risks.vega_hagan, vega_alpha=risks.vega_alpha,
        rho_risk=risks.rho_risk, nu_risk=risks.nu_risk, sigma_atm=sig_atm,
        F=F, T=T, r=r, alpha=alpha, beta=beta, rho=rho, nu=nu, width=width, n_strikes=n, right=right, hold=hold,
        caption=caption,
        diagnostics={"codes": codes, "n_not_ok": n_bad, "risk_measure": risks.measure,
                     "library_units": dict(risks.units), "hold_method": risks.diagnostics["hold_method"]})


def _bars(ax, d: GlSabrRiskData, series, ylabel: str, title: str) -> None:
    n_s = len(series)
    x = np.arange(d.n_strikes)
    w = 0.8 / n_s
    for j, (lab, vals, color) in enumerate(series):
        # a NaN cell (Hagan breakdown) is left as a gap, never drawn as a plausible zero bar
        ax.bar(x + (j - (n_s - 1) / 2) * w, np.asarray(vals, float), w, label=lab, color=color)
    ax.axhline(0.0, color="0.4", lw=0.6)
    ax.set_xticks(x, [f"{k:g}" for k in d.K])
    ax.set_xlabel(f"strike K (currency per unit of forward; F = {d.F:g})")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, loc="best")


def plot_gl_sabr_risk(d: GlSabrRiskData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, axs = plt.subplots(2, 2, figsize=(10.0, 7.0))
    _bars(axs[0, 0], d, [("alpha fixed (Hagan)", d.delta_alpha_fixed, "#4c72b0"),
                         ("sigma_ATM fixed", d.delta_atm_fixed, "#55a868"),
                         ("sticky strike (Black)", d.delta_sticky_strike, "#8172b2"),
                         ("Bartlett (backbone)", d.delta_bartlett, "#c44e52")],
          "delta dV/dF (per 1.00 of F, dimensionless)", "Deltas by convention")
    _bars(axs[0, 1], d, [("vega_B = dV/d sigma_B", d.vega_black, "#4c72b0"),
                         ("Hagan vega = dV/d sigma_ATM", d.vega_hagan, "#dd8452")],
          "vega (currency per 1.00 of vol)", "Vegas")
    _bars(axs[1, 0], d, [("dV/d alpha", d.vega_alpha, "#937860")],
          "dV/d alpha (currency per 1.00 of alpha)", "Alpha risk")
    _bars(axs[1, 1], d, [("dV/d rho", d.rho_risk, "#da8bc3"), ("dV/d nu", d.nu_risk, "#64b5cd")],
          "risk (currency per 1.00 of rho or nu)",
          "Rho and nu risks (" + ("alpha held" if d.hold == "alpha" else "sigma_ATM held") + ")")
    fig.suptitle("SABR risk bars", fontsize=11)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig
