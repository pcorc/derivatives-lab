"""GARCH fit diagnostics on a seeded simulated series (M03 gallery chart 16; prefix ``gl_`` / ``Gl``).

Purpose
    Fit a GARCH(1,1) by the library's own QMLE (``dlab.volforecast.garch.fit``) to a path simulated by
    ``dlab.volforecast.garch.simulate`` at known parameters, and show whether the fit is adequate:

    * histogram of the standardized residuals z_t = ε_t / σ_t with the fitted innovation density (the
      unit-variance Student t at the fitted ν, or the standard normal) and the standard normal for reference;
    * QQ plot of the sorted z_t against the fitted law's quantiles at plotting positions (i − ½)/n;
    * ACF of z²_t at lags 1..L with the ±1.96/√n band and the Ljung-Box statistic on z²_t
      (``dlab.econometrics.ljung_box(..., squared_std_resid=True)``; the χ² reference is approximate, Li-Mak 1994);
    * fitted parameters with robust (Bollerslev-Wooldridge) standard errors against the true ones.

    Nothing is recomputed here that the library provides: the residuals, parameters and SEs come from the
    ``FitResult``, the densities and quantiles from ``volforecast.innovations.law`` (``distributions.laws``), the
    ACF and Ljung-Box from ``dlab.econometrics``.

Equations
    r_t = ε_t = σ_t z_t,  σ²_t = ω + α ε²_{t−1} + β σ²_{t−1},  z iid with E z = 0, Var z = 1
    unit-variance t density: f_ν(z) = Γ((ν+1)/2) / (Γ(ν/2) √(π(ν−2))) · (1 + z²/(ν−2))^{−(ν+1)/2}
    ρ_k = Σ_{t>k} (x_t − x̄)(x_{t−k} − x̄) / Σ (x_t − x̄)²,  x_t = z²_t;  Q_LB = n(n+2) Σ_{k≤L} ρ²_k / (n − k)

Units
    Returns decimal log returns per session; ω decimal² per session; α, β, persistence dimensionless; ν degrees of
    freedom; z dimensionless; densities per unit z; ACF dimensionless; lags in sessions.

Measure
    ``"P"``: a physical-measure simulation and a QMLE fit on it (no pricing measure is involved).

Limitations
    The first min(75, n) residuals use the backcast's in-sample look-ahead (``FitResult``; never a signal). The
    Ljung-Box χ² reference on squared standardized residuals is approximate (no Li-Mak correction). Parameter
    recovery is a band statement (ERRATA GV-27): at n = 3000 the α and β SEs are about 0.01-0.02. A fit that
    does not converge is flagged (``converged`` False, ``diagnostics["code"]``, caption and figure title); one whose
    optimizer returns non-finite parameters gives NaN densities, quantiles, ACF and Ljung-Box, never plausible
    numbers.

Sources: docs/milestones/M03_visualization-complete/PLAN.md (chart 16, M02 Could tier); SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
    §3.9 (GARCH family, std-t log-likelihood M9); specs/COMPONENT_CATALOG.md GV.C17; ERRATA MS-32 (arch index
    convention), GV-07 (κ⁻ in the persistence), GV-27 (recovery is a band statement); Ljung and Box (1978);
    Li and Mak (1994).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlGarchDiagnosticsData", "gl_garch_diagnostics_data", "plot_gl_garch_diagnostics"]

_UNITS = MappingProxyType({
    "true_params": "natural units by param_names: omega decimal^2 per session; alpha[1], beta[1] dimensionless; "
                   "nu degrees of freedom",
    "fitted_params": "natural units by param_names (as true_params)",
    "fitted_se": "natural units by param_names (robust Bollerslev-Wooldridge standard errors)",
    "std_resid": "dimensionless (z_t = eps_t / sigma_t)",
    "z_grid": "dimensionless (standardized residual)",
    "density_fitted": "probability density per unit z (fitted innovation law)",
    "density_normal": "probability density per unit z (standard normal)",
    "qq_theoretical": "dimensionless (fitted-law quantile at (i - 0.5)/n)",
    "qq_sample": "dimensionless (sorted standardized residual)",
    "lags": "sessions",
    "acf_sq": "dimensionless (autocorrelation of z_t^2)",
    "acf_band": "dimensionless (1.96 / sqrt(n))",
    "lb_stat": "dimensionless (Ljung-Box Q on z_t^2)",
    "lb_pvalue": "probability (chi-square reference, approximate)",
    "lb_lags": "sessions",
    "resid_mean": "dimensionless", "resid_var": "dimensionless",
    "persistence_true": "dimensionless", "persistence_fitted": "dimensionless",
    "omega": "decimal^2 per session", "alpha": "dimensionless", "beta": "dimensionless",
    "nu": "degrees of freedom", "n": "sessions", "nlags": "sessions",
    "converged": "flag (QMLE optimizer converged)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlGarchDiagnosticsData:
    """Diagnostics of a GARCH(1,1) QMLE fit to a seeded simulated series (measure P)."""

    model_id: str
    param_names: tuple[str, ...]
    true_params: np.ndarray
    fitted_params: np.ndarray
    fitted_se: np.ndarray
    std_resid: np.ndarray
    z_grid: np.ndarray
    density_fitted: np.ndarray
    density_normal: np.ndarray
    qq_theoretical: np.ndarray
    qq_sample: np.ndarray
    lags: np.ndarray
    acf_sq: np.ndarray
    acf_band: float
    lb_stat: float
    lb_pvalue: float
    lb_lags: int
    resid_mean: float
    resid_var: float
    persistence_true: float
    persistence_fitted: float
    omega: float
    alpha: float
    beta: float
    nu: float
    dist: str
    n: int
    nlags: int
    converged: bool
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("true_params", "fitted_params", "fitted_se", "std_resid", "z_grid", "density_fitted",
                     "density_normal", "qq_theoretical", "qq_sample", "acf_sq"),
              ("acf_band", "lb_stat", "lb_pvalue", "resid_mean", "resid_var", "persistence_true",
               "persistence_fitted", "omega", "alpha", "beta", "nu"),
              ("lb_lags", "n", "nlags"), int_arrays=("lags",))


def _finite(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _count(x: Any, name: str) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {x!r}")
    return int(x)


def gl_garch_diagnostics_data(*, omega: float = 2e-6, alpha: float = 0.08, beta: float = 0.90, nu: float = 6.0,
                              dist: str = "t", n: int = 3000, nlags: int = 20,
                              seed: Any = 0) -> GlGarchDiagnosticsData:
    """Simulate a GARCH(1,1) path at (ω, α, β[, ν]), fit it by QMLE and collect the residual diagnostics.

    ``dist`` is "t" (unit-variance Student t with ``nu`` > 2 degrees of freedom) or "normal" (``nu`` ignored).
    Raises ValueError for ω ≤ 0, α < 0, β < 0, α + β ≥ 1 (no unconditional variance), ν ≤ 2 with t, an unknown
    ``dist``, n < 500 or nlags outside [1, n // 5]."""
    from dlab.econometrics import ljung_box
    from dlab.volforecast import garch
    from dlab.volforecast.innovations import law

    omega, alpha, beta = _finite(omega, "omega"), _finite(alpha, "alpha"), _finite(beta, "beta")
    nu = _finite(nu, "nu")
    n, nlags = _count(n, "n"), _count(nlags, "nlags")
    if dist not in ("t", "normal"):
        raise ValueError(f"dist must be 't' or 'normal', got {dist!r}")
    if omega <= 0.0:
        raise ValueError(f"omega must be > 0, got {omega!r}")
    if alpha < 0.0 or beta < 0.0:
        raise ValueError(f"alpha and beta must be >= 0, got alpha={alpha!r}, beta={beta!r}")
    if alpha + beta >= 1.0:
        raise ValueError(f"alpha + beta must be < 1 (stationary, with an unconditional variance), got "
                         f"{alpha + beta!r}")
    if dist == "t" and nu <= 2.0:
        raise ValueError(f"nu must be > 2 for the unit-variance t, got {nu!r}")
    if n < 500:
        raise ValueError(f"n must be >= 500 for a meaningful diagnostic fit, got {n}")
    if not 1 <= nlags <= n // 5:
        raise ValueError(f"nlags must lie in [1, n // 5] = [1, {n // 5}], got {nlags}")

    spec = garch.GarchSpec(p=1, o=0, q=1, dist=dist, mean="zero")
    true = {"omega": omega, "alpha[1]": alpha, "beta[1]": beta}
    if dist == "t":
        true["nu"] = nu
    sim = garch.simulate(spec, true, n, seed=seed)
    fit = garch.fit(sim.returns[0], spec)
    names = spec.param_names
    z = np.asarray(fit.std_resid, dtype=np.float64)

    params_ok = all(math.isfinite(float(fit.params[k])) for k in names) and bool(np.all(np.isfinite(z)))
    grid_pts, probs = 401, (np.arange(1, n + 1, dtype=np.float64) - 0.5) / n
    p_true = alpha + beta
    seed_used = sim.diagnostics["seed"]
    diag = {"seed": seed_used, "seed_drawn": bool(sim.diagnostics.get("seed_drawn", False)),
            "fit_converged": bool(fit.converged), "fit_measure": fit.measure, "sim_measure": sim.measure,
            "chi2_approximate": True, "n_backcast_lookahead": fit.diagnostics.get("n_backcast_lookahead"),
            "loglik": fit.loglik}
    if not fit.converged:
        diag["code"] = fit.diagnostics.get("code", "not_converged")
    if params_ok:
        fitted_law = law(dist, fit.params["nu"]) if dist == "t" else law("normal")
        zmax = max(5.0, float(np.ceil(np.max(np.abs(z)))))
        grid = np.linspace(-zmax, zmax, grid_pts)
        dens = np.asarray(fitted_law.pdf(grid), dtype=np.float64)
        qq_t = np.asarray(fitted_law.ppf(probs), dtype=np.float64)
        lb = ljung_box(z ** 2, lags=nlags, squared_std_resid=True, measure="P")
        acf_sq = np.asarray(lb.diagnostics["acf"], dtype=np.float64)
        lb_stat, lb_p = float(lb.statistic), float(lb.pvalue)
        diag["ljung_box_measure"] = lb.measure
        diag["chi2_approximate"] = bool(lb.diagnostics["chi2_approximate"])
        r_mean, r_var = float(np.mean(z)), float(np.var(z, ddof=1))
    else:
        # the optimizer returned non-finite parameters: NaN diagnostics plus a code, never plausible numbers
        diag.setdefault("code", "optimizer_nonfinite")
        grid = np.linspace(-5.0, 5.0, grid_pts)
        dens = np.full(grid_pts, math.nan)
        qq_t = np.full(n, math.nan)
        acf_sq = np.full(nlags, math.nan)
        lb_stat = lb_p = r_mean = r_var = math.nan
    dens_n = np.asarray(law("normal").pdf(grid), dtype=np.float64)
    qq_s = np.sort(z)
    band = 1.96 / math.sqrt(n)
    nu_txt = f", nu {nu:g}" if dist == "t" else ""
    seed_txt = f"{seed_used}{' drawn' if diag['seed_drawn'] else ''}"
    fit_txt = "QMLE fit, robust SEs" if fit.converged else f"QMLE fit DID NOT CONVERGE ({diag['code']})"
    caption = (f"{spec.model_id}: {n} simulated sessions (seed {seed_txt}) at omega {omega:g}, alpha {alpha:g}, "
               f"beta {beta:g}{nu_txt}; {fit_txt}. Standardized residuals mean {r_mean:+.3f}, "
               f"variance {r_var:.3f}; Ljung-Box on z^2 at {nlags} lags Q {lb_stat:.1f}, "
               f"p {lb_p:.3f} (chi-square approximate, Li-Mak). First "
               f"{diag['n_backcast_lookahead']} residuals use the in-sample backcast. Measure P.")
    return GlGarchDiagnosticsData(
        model_id=spec.model_id, param_names=names,
        true_params=np.array([true[k] for k in names]),
        fitted_params=np.array([fit.params[k] for k in names]),
        fitted_se=np.array([fit.se.get(k, math.nan) for k in names]),
        std_resid=z, z_grid=grid, density_fitted=dens, density_normal=dens_n, qq_theoretical=qq_t,
        qq_sample=qq_s, lags=np.arange(1, nlags + 1), acf_sq=acf_sq, acf_band=band, lb_stat=lb_stat,
        lb_pvalue=lb_p, lb_lags=nlags, resid_mean=r_mean, resid_var=r_var,
        persistence_true=p_true, persistence_fitted=fit.persistence, omega=omega, alpha=alpha, beta=beta,
        nu=nu if dist == "t" else math.nan, dist=dist, n=n, nlags=nlags, converged=bool(fit.converged),
        caption=caption, diagnostics=diag)


def plot_gl_garch_diagnostics(d: GlGarchDiagnosticsData):
    """Four panels: residual histogram with densities, QQ plot, ACF of z^2 with Ljung-Box, fitted vs true."""
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.2))
    (ah, aq), (aa, ap) = axes
    law_txt = f"fitted unit-variance t (nu {d.fitted_params[-1]:.2f})" if d.dist == "t" else "fitted normal"

    zf = d.std_resid[np.isfinite(d.std_resid)]
    if zf.size:
        ah.hist(zf, bins=60, density=True, color="#9fb7d9", edgecolor="white", label="standardized residuals")
    ah.plot(d.z_grid, d.density_fitted, color="#c44e52", lw=1.6, label=law_txt)
    if d.dist == "t":
        ah.plot(d.z_grid, d.density_normal, color="#333333", ls="--", lw=1.0, label="standard normal")
    ah.set_xlim(-6, 6)
    ah.set_xlabel("standardized residual z (dimensionless)")
    ah.set_ylabel("density (per unit z)")
    ah.set_title(f"Residual distribution (mean {d.resid_mean:+.3f}, var {d.resid_var:.3f})", fontsize=9)
    ah.legend(fontsize=7)

    aq.scatter(d.qq_theoretical, d.qq_sample, s=4, color="#4c72b0")
    ends = np.array([d.qq_theoretical[0], d.qq_sample[0], d.qq_theoretical[-1], d.qq_sample[-1]])
    lo, hi = (float(min(ends[0], ends[1])), float(max(ends[2], ends[3]))) if np.all(np.isfinite(ends)) else (-5.0, 5.0)
    aq.plot([lo, hi], [lo, hi], color="#c44e52", lw=1.0, label="45-degree line")
    aq.set_xlabel(f"{law_txt} quantile (dimensionless)")
    aq.set_ylabel("sample quantile of z (dimensionless)")
    aq.set_title("QQ plot against the fitted innovation law", fontsize=9)
    aq.legend(fontsize=7)

    aa.bar(d.lags, d.acf_sq, color="#55a868", width=0.6)
    aa.axhline(d.acf_band, color="#333333", ls="--", lw=0.9, label="+/- 1.96/sqrt(n)")
    aa.axhline(-d.acf_band, color="#333333", ls="--", lw=0.9)
    aa.axhline(0.0, color="#333333", lw=0.6)
    aa.set_xlabel("lag (sessions)")
    aa.set_ylabel("autocorrelation of z^2 (dimensionless)")
    aa.set_title(f"ACF of squared residuals; Ljung-Box({d.lb_lags}) Q {d.lb_stat:.1f}, p {d.lb_pvalue:.3f}",
                 fontsize=9)
    aa.legend(fontsize=7)

    # fitted / true ratio per parameter with 95% error bars from robust SEs (mixed units -> ratios)
    k = len(d.param_names)
    ratio = d.fitted_params / d.true_params
    err = 1.96 * d.fitted_se / d.true_params
    ap.errorbar(np.arange(k), ratio, yerr=err, fmt="o", color="#4c72b0", capsize=4, label="fitted +/- 1.96 SE")
    ap.axhline(1.0, color="#c44e52", lw=1.0, label="true value")
    ap.set_xticks(np.arange(k), list(d.param_names))
    for i in range(k):
        ap.annotate(f"true {d.true_params[i]:.3g}\nfit {d.fitted_params[i]:.3g}", (i, ratio[i]),
                    textcoords="offset points", xytext=(8, -4), fontsize=7)
    ap.set_xlabel("parameter (arch names)")
    ap.set_ylabel("fitted / true (ratio, dimensionless)")
    ap.set_title(f"Fitted vs true; persistence {d.persistence_fitted:.4f} vs {d.persistence_true:.4f}", fontsize=9)
    ap.legend(fontsize=7, loc="upper right")

    warn = "" if d.converged else " - FIT DID NOT CONVERGE"
    fig.suptitle(f"GARCH fit diagnostics ({d.model_id}, measure {d.measure}){warn}", fontsize=11,
                 color="#333333" if d.converged else "#c44e52")
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    return fig
