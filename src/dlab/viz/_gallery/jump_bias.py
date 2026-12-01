"""Jump bias of the variance-swap replication under Merton jumps (M03 gallery chart ``jump_bias``).

The model-free variance strike (the log-contract strip) prices E^Q[-(2/T) ln(S_T/F)], which equals the expected
quadratic variation per year only for continuous paths. Under Merton (1976) log-normal jumps (log jump
Y ~ N(mu_J, delta^2), intensity lambda per year, m = E[e^Y]) the gap is the jump bias

    strip  = sigma^2 + 2 lambda (m - 1 - mu_J),     E^Q[QV]/T = sigma^2 + lambda (mu_J^2 + delta^2),
    bias   = strip - E^Q[QV]/T = 2 lambda E[e^Y - 1 - Y - Y^2/2] ~ lambda E[Y^3]/3 + lambda E[Y^4]/12

(Carr and Wu; Demeterfi, Derman, Kamal and Zou). The sign follows the third moment of the log jump: negative jumps
bias the strip LOW, positive jumps HIGH, symmetric jumps HIGH at fourth order (ERRATA VS-09). The bias is linear in
lambda and independent of S, r, q and T.

``gl_jump_bias_data`` wraps ``dlab.varswaps.jump_bias`` (it computes nothing the library provides): the analytic
bias along a lambda grid for log-jump means (-|mu_J|, 0, +|mu_J|), the bias and its third- and third-plus-fourth-
order expansions along a mu_J grid at the chosen lambda, and one model-free numerical strip at the chosen point
(``dlab.models.merton.price`` calls and puts with ``dlab.measures.mfiv_from_prices``, ERRATA VS-10, VS-14) as an
independent check of the analytic strip. The strike grid is 12,000 log-spaced strikes around F spanning about ten
total log standard deviations (sqrt((sigma^2 + lambda(mu_J^2 + delta^2)) T)) each side, widened by 10 lambda T |mu_J|
on the jump side and capped at 25 log units: a fixed S*[0.02, 6) grid truncated the right tail at the slider corner
sigma .4, lambda 2, mu_J .2, delta .3, T 2 and put the strip 3.4e-3 (34 variance points) low; the adaptive grid is
within 4e-6 of the analytic strip over the slider corners. ``plot_gl_jump_bias`` draws both
panels in variance points (decimal variance per year x 1e4).

Units: every variance field is decimal variance per year; lam jumps per year; mu_j, delta decimals of log jump size;
sigma decimal per sqrt(year); T years; S currency per share; r, q continuous decimal per year. Measure
"Q-model:merton" (Merton risk-neutral quantities, contract V15).

Limitations: Merton log-normal jumps only, constant parameters. The numerical strip is grid-dependent (truncation
biases it low, coarse spacing high; ERRATA VS-14); when ``merton.price`` cannot evaluate its Poisson series the
strip is NaN and ``diagnostics["numerical_strip_reason"]`` says why (the marker is then not drawn).

Sources: SPEC_variance_swaps section 3.8; catalog VS.C12; ERRATA VS-09 (bias formula and sign rule), VS-10 (puts
priced directly), VS-14 (signed strip errors); docs/milestones/M03_visualization-complete/PLAN.md (chart 13);
docs/conventions.md section 4.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlJumpBiasData", "gl_jump_bias_data", "plot_gl_jump_bias"]

_VAR = "decimal variance per year"
_UNITS = MappingProxyType({
    "lam_grid": "jumps per year (Poisson intensity lambda)",
    "mu_set": "decimal log jump size (mean mu_J of each lambda curve: -|mu_j|, 0, +|mu_j|)",
    "bias_vs_lam": f"{_VAR}: strip - E^Q[QV]/T, row i = mu_set[i], column = lam_grid",
    "mu_grid": "decimal log jump size (mean mu_J)",
    "bias_vs_mu": f"{_VAR}: strip - E^Q[QV]/T at lam, column = mu_grid",
    "order3_vs_mu": f"{_VAR}: lambda E[Y^3]/3",
    "order34_vs_mu": f"{_VAR}: lambda E[Y^3]/3 + lambda E[Y^4]/12",
    "strip_variance": f"{_VAR}: sigma^2 + 2 lambda (m - 1 - mu_J) (analytic model-free strip)",
    "qv_variance": f"{_VAR}: E^Q[QV]/T = sigma^2 + lambda (mu_J^2 + delta^2)",
    "bias": f"{_VAR}: strip_variance - qv_variance at (lam, mu_j)",
    "numerical_strip": f"{_VAR}: MFIV (wing 'none') on Merton call and put prices at the strike grid",
    "numerical_bias": f"{_VAR}: numerical_strip - qv_variance",
    "sigma": "decimal per sqrt(year)", "lam": "jumps per year", "mu_j": "decimal log jump size",
    "delta": "decimal log jump size (standard deviation)", "T": "years (ACT/365F)",
    "S": "currency per share", "r": "decimal per year, continuous", "q": "decimal per year, continuous",
    "lam_max": "jumps per year", "mu_j_max": "decimal log jump size", "n_grid": "count of grid points",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlJumpBiasData:
    """Merton jump bias of the model-free variance strip against E^Q[QV]/T (decimal variance per year)."""

    lam_grid: np.ndarray
    mu_set: np.ndarray
    bias_vs_lam: np.ndarray
    mu_grid: np.ndarray
    bias_vs_mu: np.ndarray
    order3_vs_mu: np.ndarray
    order34_vs_mu: np.ndarray
    strip_variance: float
    qv_variance: float
    bias: float
    numerical_strip: float
    numerical_bias: float
    sigma: float
    lam: float
    mu_j: float
    delta: float
    T: float
    S: float
    r: float
    q: float
    lam_max: float
    mu_j_max: float
    n_grid: int
    caption: str
    measure: str = "Q-model:merton"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("lam_grid", "mu_set", "bias_vs_lam", "mu_grid", "bias_vs_mu", "order3_vs_mu", "order34_vs_mu"),
              ("strip_variance", "qv_variance", "bias", "numerical_strip", "numerical_bias", "sigma", "lam", "mu_j",
               "delta", "T", "S", "r", "q", "lam_max", "mu_j_max"), ("n_grid",))


def _pos(x: Any, name: str, *, strict: bool = True) -> float:
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a real scalar, got {x!r}")
    v = float(x)
    if not math.isfinite(v) or v < 0.0 or (strict and v == 0.0):
        raise ValueError(f"{name} must be finite and {'>' if strict else '>='} 0, got {v!r}")
    return v


def _strike_grid(S, sigma, lam, mu_j, delta, T, r, q) -> tuple[np.ndarray, str]:
    """Log-spaced strikes around F sized to the Merton terminal log-price spread (see the module docstring)."""
    from dlab.varswaps.jumps import _real   # validate before using the inputs to size the grid
    sigma, lam, mu_j, delta, T, r, q = (_real(v, n, lower=lo, strict=(n == "T")) for v, n, lo in (
        (sigma, "sigma", 0.0), (lam, "lam", 0.0), (mu_j, "mu_j", None), (delta, "delta", 0.0), (T, "T", 0.0),
        (r, "r", None), (q, "q", None)))
    F = S * math.exp((r - q) * T)
    sd = math.sqrt((sigma * sigma + lam * (mu_j * mu_j + delta * delta)) * T)
    lo = max(-10.0 * sd + 10.0 * lam * T * min(mu_j, 0.0) - 0.5, -25.0)
    hi = min(10.0 * sd + 10.0 * lam * T * max(mu_j, 0.0) + 0.5, 25.0)
    n = 12_000
    return F * np.exp(np.linspace(lo, hi, n)), f"F * exp(linspace({lo:.4g}, {hi:.4g}, {n})) ({n} strikes)"


def gl_jump_bias_data(*, sigma: float = 0.2, lam: float = 0.5, mu_j: float = -0.05, delta: float = 0.15,
                      T: float = 0.5, S: float = 100.0, r: float = 0.0, q: float = 0.0, lam_max: float = 2.0,
                      mu_j_max: float = 0.3, n_grid: int = 61) -> GlJumpBiasData:
    """Jump bias along lambda and mu_J grids (analytic, ``varswaps.jump_bias``) plus one numerical strip check.

    ``lam_max`` (> 0) and ``mu_j_max`` (> 0) bound the grids [0, lam_max] and [-mu_j_max, mu_j_max]; ``n_grid``
    (>= 3) points each. The other arguments go to ``dlab.varswaps.jump_bias``, which validates them (ValueError).
    """
    from dlab.varswaps import jump_bias
    from dlab.viz.bs1973 import _count

    lam_max = _pos(lam_max, "lam_max")
    mu_j_max = _pos(mu_j_max, "mu_j_max")
    n_grid = _count(n_grid, "n_grid", 3)
    S = _pos(S, "S")
    strikes, grid_txt = _strike_grid(S, sigma, lam, mu_j, delta, T, r, q)
    point = jump_bias(sigma, lam, mu_j, delta, T, r=r, q=q, S=S, strikes=strikes)
    sigma, lam, mu_j, delta, T, r, q = (point.diagnostics[k] for k in ("sigma", "lam", "mu_j", "delta", "T", "r", "q"))

    lam_grid = np.linspace(0.0, lam_max, n_grid)
    mu_set = np.array([-abs(mu_j), 0.0, abs(mu_j)])
    bias_vs_lam = np.array([[jump_bias(sigma, la, mu, delta, T).bias for la in lam_grid] for mu in mu_set])
    mu_grid = np.linspace(-mu_j_max, mu_j_max, n_grid)
    along_mu = [jump_bias(sigma, lam, mu, delta, T) for mu in mu_grid]
    bias_vs_mu = np.array([jb.bias for jb in along_mu])
    order3 = np.array([jb.bias_order3 for jb in along_mu])
    order34 = np.array([jb.bias_order34 for jb in along_mu])

    numerical = point.numerical_strip
    num_bias = numerical - point.qv_variance
    diag = {"jump_bias_measure": point.measure, "sign_rule": point.diagnostics["sign_rule"],
            "numerical_strip_status": point.diagnostics.get("numerical_strip_status"),
            "numerical_strip_reason": point.diagnostics.get("numerical_strip_reason"),
            "numerical_strip_n_strikes": point.diagnostics.get("numerical_strip_n_strikes"),
            "strike_grid": grid_txt,
            "numerical_strip_truncation_estimate": point.diagnostics.get("numerical_strip_truncation_estimate"),
            "source": "dlab.varswaps.jump_bias"}
    num_txt = (f"model-free strip on Merton prices {numerical:.6f} (analytic {point.strip_variance:.6f})"
               if math.isfinite(numerical) else "numerical strip unavailable (see diagnostics)")
    caption = (f"Merton Q, sigma {sigma:g}, lambda {lam:g}/y, mu_J {mu_j:g}, delta {delta:g}, T {T:g} y: "
               f"strip {point.strip_variance:.6f} vs E[QV]/T {point.qv_variance:.6f}, bias {point.bias:+.2e} "
               f"decimal variance per year; {num_txt}. Bias = 2 lambda E[e^Y - 1 - Y - Y^2/2] (ERRATA VS-09): "
               f"sign follows E[Y^3]; symmetric jumps bias the strip high at fourth order.")
    return GlJumpBiasData(
        lam_grid=lam_grid, mu_set=mu_set, bias_vs_lam=bias_vs_lam, mu_grid=mu_grid, bias_vs_mu=bias_vs_mu,
        order3_vs_mu=order3, order34_vs_mu=order34, strip_variance=point.strip_variance,
        qv_variance=point.qv_variance, bias=point.bias, numerical_strip=numerical, numerical_bias=num_bias,
        sigma=sigma, lam=lam, mu_j=mu_j, delta=delta, T=T, S=S, r=r, q=q, lam_max=lam_max, mu_j_max=mu_j_max,
        n_grid=n_grid, caption=caption, measure=point.measure, diagnostics=diag)


def plot_gl_jump_bias(d: GlJumpBiasData):
    """Two panels in variance points (decimal variance per year x 1e4): bias vs lambda, bias vs mu_J."""
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    vp = 1e4
    unit = "1e-4 decimal variance/yr"
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.6))
    colors = ("#c44e52", "#55a868", "#4c72b0")
    for mu, row, c in zip(d.mu_set, d.bias_vs_lam, colors):
        a1.plot(d.lam_grid, vp * row, color=c, lw=1.5, label=f"mu_J = {mu:+.3g}")
    a1.axhline(0.0, color="0.5", lw=0.7)
    a1.plot([d.lam], [vp * d.bias], "ko", ms=5, label="chosen point (analytic)")
    if math.isfinite(d.numerical_bias):
        a1.plot([d.lam], [vp * d.numerical_bias], "kx", ms=8, label="model-free strip on Merton prices")
    a1.set_xlabel("jump intensity lambda (jumps per year)")
    a1.set_ylabel(f"bias, strip - E[QV]/T ({unit})", fontsize=9)
    a1.set_title(f"Bias vs intensity (delta {d.delta:g})", fontsize=10)
    a1.legend(fontsize=7)
    a2.plot(d.mu_grid, vp * d.bias_vs_mu, color="k", lw=1.5, label="exact 2 lambda E[e^Y-1-Y-Y^2/2]")
    a2.plot(d.mu_grid, vp * d.order3_vs_mu, color="#dd8452", ls="--", lw=1, label="lambda E[Y^3]/3")
    a2.plot(d.mu_grid, vp * d.order34_vs_mu, color="#8172b3", ls=":", lw=1.2, label="+ lambda E[Y^4]/12")
    a2.axhline(0.0, color="0.5", lw=0.7)
    a2.axvline(0.0, color="0.5", lw=0.7)
    a2.plot([d.mu_j], [vp * d.bias], "ko", ms=5)
    a2.set_xlabel("mean log jump mu_J (decimal log jump size)")
    a2.set_ylabel(f"bias, strip - E[QV]/T ({unit})", fontsize=9)
    a2.set_title(f"Bias vs mean jump (lambda {d.lam:g}/y, delta {d.delta:g})", fontsize=10)
    a2.legend(fontsize=7)
    fig.suptitle("Jump bias of the variance-swap replication (Q-model:merton)", fontsize=11)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    return fig
