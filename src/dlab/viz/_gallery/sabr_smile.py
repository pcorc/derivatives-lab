"""SABR smile from raw parameters (M03 gallery chart ``sabr_smile``; tab "qcal").

The Hagan et al. (2002) lognormal implied-vol smile sigma_B(K; F, T, alpha, beta, rho, nu) of eq. (2.17a), drawn
across strikes K = F exp(z sigma_ATM sqrt(T)), z evenly spaced on [-span, span] (``n_strikes`` points, odd so
K = F is on the grid), from the raw SABR parameters. Every vol comes from ``dlab.vol.sabr.hagan_vol`` (the
cancellation-free form of contract SB3, with the SB4 breakdown guard: a breakdown cell is NaN and counted in
``diagnostics["n_breakdown"]``); the ATM vol from ``dlab.vol.sabr.hagan_atm_vol`` (S3).

Optional overlays (``overlay`` = "both", "nu0", "beta1" or "none"):

* ``nu0``: the nu = 0 limit at the same alpha, beta (and rho, which then drops out): the pure CEV backbone smile,
  no stochastic vol. With beta = 1 it is flat at alpha (the Black limit).
* ``beta1``: the beta = 1 (lognormal) smile at the same rho and nu with alpha re-solved by
  ``dlab.vol.sabr.alpha_from_atm`` so that its ATM vol equals the main smile's (SB5): what the smile looks like
  when all the skew comes from rho.

All vols are decimal per sqrt(year) under measure ``Q-model:sabr``. Units: F, K currency per unit of the
forward; T years (ACT/365F); alpha in F^(1-beta) units; beta, rho dimensionless; nu decimal per sqrt(year).

Sources: Hagan, Kumar, Lesniewski and Woodward (2002) eq. (2.17a), (2.18); spec SPEC_DERIVATIVES_LAB §3.9;
contract SB3, SB4, SB5; ERRATA MS-09, MS-35; docs/milestones/M03_visualization-complete/PLAN.md (chart 18, M02
Could tier); docs/conventions.md §4.

Limitations: the Hagan expansion is asymptotic in T nu^2 and is known to give negative densities in the low-strike
wing for long expiries or large nu (no density check is drawn here; see ``dlab.vol.sabr.density_check`` and the
``cal_sabr_density`` panel); the strike window scales with sigma_ATM sqrt(T) and is not clipped to the region
where the expansion is accurate; NaN cells (SB4 breakdown) are left as gaps in the curve.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlSabrSmileData", "gl_sabr_smile_data", "plot_gl_sabr_smile"]

_VOL = "decimal per sqrt(year) (Black implied vol)"
_UNITS = MappingProxyType({
    "K": "currency per unit of the forward", "z": "dimensionless (log-moneyness / (sigma_ATM sqrt(T)))",
    "log_moneyness": "dimensionless ln(K/F)", "vol": _VOL, "vol_nu0": _VOL, "vol_beta1": _VOL,
    "atm_vol": _VOL, "atm_vol_nu0": _VOL, "alpha_beta1": "F^0 units (beta = 1): decimal per sqrt(year)",
    "skew_atm": "decimal vol per unit of ln(K/F)", "F": "currency per unit of the forward", "T": "years (ACT/365F)",
    "alpha": "F^(1-beta) units", "beta": "dimensionless", "rho": "dimensionless", "nu": "decimal per sqrt(year)",
    "span": "count of ATM standard deviations sigma_ATM sqrt(T)", "n_strikes": "count of strikes",
})
_OVERLAYS = ("both", "nu0", "beta1", "none")


def _plt():
    from dlab._util.compat import require_extra
    return require_extra("matplotlib.pyplot")


@dataclass(frozen=True, kw_only=True, eq=False)
class GlSabrSmileData:
    """Hagan SABR implied-vol smile across strikes, with the nu = 0 and beta = 1 overlays (NaN when off)."""

    K: np.ndarray
    z: np.ndarray
    log_moneyness: np.ndarray
    vol: np.ndarray
    vol_nu0: np.ndarray
    vol_beta1: np.ndarray
    atm_vol: float
    atm_vol_nu0: float
    alpha_beta1: float
    skew_atm: float
    F: float
    T: float
    alpha: float
    beta: float
    rho: float
    nu: float
    span: float
    n_strikes: int
    overlay: str
    caption: str
    measure: str = "Q-model:sabr"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("K", "z", "log_moneyness", "vol", "vol_nu0", "vol_beta1"),
              ("atm_vol", "atm_vol_nu0", "alpha_beta1", "skew_atm", "F", "T", "alpha", "beta", "rho", "nu", "span"),
              ("n_strikes",))


def gl_sabr_smile_data(*, alpha: float = 0.035, beta: float = 0.5, rho: float = -0.3, nu: float = 0.45,
                       F: float = 0.05, T: float = 1.0, span: float = 2.5, n_strikes: int = 121,
                       overlay: str = "both") -> GlSabrSmileData:
    """Hagan (2002) SABR smile from raw (alpha, beta, rho, nu, F, T), optionally with the nu = 0 / beta = 1 limits.

    Invalid parameters raise ValueError (``dlab.vol.sabr`` checks alpha > 0, 0 <= beta <= 1, -1 < rho < 1,
    nu >= 0, F > 0, T >= 0); ``span`` must be finite with 0 < span <= 10, ``n_strikes`` an integer in [3, 5001]
    (an even count is raised by one so that K = F lies on the grid; the count used is ``n_strikes`` of the result),
    ``overlay`` one of "both", "nu0", "beta1", "none". A non-finite ATM vol (SB4 breakdown at K = F) raises
    ValueError, since the strike window is scaled by it; so does a strike window whose end strikes are not finite
    and positive (|ln(K/F)| > 700). At T = 0 the window half-width is span * sigma_ATM (a 1-year scale) instead of
    zero. If the beta = 1 re-solve has no root (``diagnostics["alpha_beta1_code"]``), that overlay is NaN and the
    caption says so."""
    from dlab.vol import sabr
    if overlay not in _OVERLAYS:
        raise ValueError(f"overlay must be one of {_OVERLAYS}, got {overlay!r}")
    if isinstance(n_strikes, bool) or not isinstance(n_strikes, (int, np.integer)) or not 3 <= n_strikes <= 5001:
        raise ValueError(f"n_strikes must be an integer in [3, 5001], got {n_strikes!r}")
    if isinstance(span, bool) or not isinstance(span, (int, float, np.floating)) or not (
            math.isfinite(span) and 0.0 < span <= 10.0):
        raise ValueError(f"span must be a finite number in (0, 10], got {span!r}")
    n = int(n_strikes) | 1                                         # odd: K = F lies on the grid
    atm = float(sabr.hagan_atm_vol(F, T, alpha, beta, rho, nu))    # validates every parameter
    if not math.isfinite(atm):
        raise ValueError("the Hagan ATM vol is not finite at these parameters (SB4 expansion breakdown)")
    width = atm * math.sqrt(T) if T > 0.0 else atm
    if not span * width <= 700.0:
        raise ValueError(f"strike window |ln(K/F)| = {span * width:.4g} exceeds 700 (ATM vol {atm:.4g}); "
                         "reduce span or the vol level")
    z = np.linspace(-span, span, n)
    lm = z * width
    K = F * np.exp(lm)
    vol, info = sabr.hagan_vol(K, F, T, alpha, beta, rho, nu, return_info=True)
    nan = np.full(n, np.nan)
    vol_nu0, vol_beta1, atm_nu0, alpha1 = nan, nan, math.nan, math.nan
    diag: dict[str, Any] = {"n_breakdown": int(info["n_breakdown"]), "formula": info["formula"],
                            "model_id": info["model_id"], "strike_grid": "K = F exp(z sigma_ATM sqrt(T))"}
    if overlay in ("both", "nu0"):
        vol_nu0, i0 = sabr.hagan_vol(K, F, T, alpha, beta, rho, 0.0, return_info=True)
        atm_nu0 = float(sabr.hagan_atm_vol(F, T, alpha, beta, rho, 0.0))
        diag["n_breakdown_nu0"] = int(i0["n_breakdown"])
    if overlay in ("both", "beta1"):
        alpha1, ia = sabr.alpha_from_atm(atm, F, T, 1.0, rho, nu, return_info=True)
        alpha1 = float(alpha1)
        diag["alpha_beta1_code"] = str(ia["code"])
        if math.isfinite(alpha1):
            vol_beta1, i1 = sabr.hagan_vol(K, F, T, alpha1, 1.0, rho, nu, return_info=True)
            diag["n_breakdown_beta1"] = int(i1["n_breakdown"])
    mid = n // 2
    h = lm[mid + 1] - lm[mid - 1]
    skew = float((vol[mid + 1] - vol[mid - 1]) / h)                # central difference on the grid
    diag["skew_atm_method"] = "central difference of the plotted smile at K = F"
    cap = (f"Hagan (2002) SABR smile, F {F:g}, T {T:g} y, alpha {alpha:g}, beta {beta:g}, rho {rho:g}, nu {nu:g}: "
           f"ATM vol {atm:.4f}, ATM skew {skew:+.4f} per unit ln(K/F). Strikes span +/-{span:g} ATM standard "
           f"deviations.")
    if overlay in ("both", "nu0"):
        cap += f" nu = 0 limit (same alpha, beta): ATM {atm_nu0:.4f}."
    if overlay in ("both", "beta1"):
        if math.isfinite(alpha1):
            cap += f" beta = 1 smile with alpha re-solved to the same ATM vol: alpha {alpha1:.4f}."
        else:
            cap += (f" beta = 1 overlay omitted: no alpha gives the same ATM vol at beta = 1 "
                    f"({diag['alpha_beta1_code']}).")
    if diag["n_breakdown"]:
        cap += f" {diag['n_breakdown']} strike(s) hit the SB4 expansion breakdown (gaps)."
    n_ov = diag.get("n_breakdown_nu0", 0) + diag.get("n_breakdown_beta1", 0)
    if n_ov:
        cap += f" Overlays: {n_ov} breakdown cell(s) (gaps)."
    return GlSabrSmileData(
        K=K, z=z, log_moneyness=lm, vol=np.asarray(vol, dtype=float), vol_nu0=np.asarray(vol_nu0, dtype=float),
        vol_beta1=np.asarray(vol_beta1, dtype=float), atm_vol=atm, atm_vol_nu0=atm_nu0, alpha_beta1=alpha1,
        skew_atm=skew, F=F, T=T, alpha=alpha, beta=beta, rho=rho, nu=nu, span=span, n_strikes=n, overlay=overlay,
        caption=cap, diagnostics=diag)


def plot_gl_sabr_smile(d: GlSabrSmileData):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    ax.plot(d.K, 100.0 * d.vol, color="#4c72b0", lw=2.0,
            label=f"SABR (beta {d.beta:g}, rho {d.rho:g}, nu {d.nu:g})")
    if np.any(np.isfinite(d.vol_nu0)):
        ax.plot(d.K, 100.0 * d.vol_nu0, color="#8c8c8c", ls="--", lw=1.2, label="nu = 0 limit (CEV backbone)")
    if np.any(np.isfinite(d.vol_beta1)):
        ax.plot(d.K, 100.0 * d.vol_beta1, color="#dd8452", ls="-.", lw=1.2,
                label=f"beta = 1, same ATM vol (alpha {d.alpha_beta1:.4f})")
    ax.axvline(d.F, color="#c44e52", lw=0.8, ls=":")
    ax.plot([d.F], [100.0 * d.atm_vol], "o", color="#c44e52", ms=5, label=f"ATM {100.0 * d.atm_vol:.2f}%")
    ax.set_xlabel("strike K (currency per unit of the forward)")
    ax.set_ylabel("Black implied vol (% per sqrt(year))")
    ax.set_title(f"SABR smile from raw parameters (F {d.F:g}, T {d.T:g} y; {d.measure})", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.3)
    fig.text(0.01, 0.02, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig
