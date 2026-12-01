"""Heston Monte Carlo bias by discretisation scheme, and the Bates smile (M04 gallery chart ``heston_schemes``).

Purpose
    Panel 1: the bias of the Heston Monte Carlo price against the characteristic-function price
    (``heston.price``) as the time step shrinks, for full-truncation Euler and Andersen's (2008) QE scheme
    (``heston.price_mc(scheme=...)``), each with a +/- 2 standard-error band. The default parameters break the
    Feller condition (2 kappa theta = 0.12 < xi^2 = 0.64), the regime where Euler is badly biased at coarse
    steps and QE is not (Andersen's case set). Panel 2: the implied-volatility smile of Bates (1996)
    (``bates.price``: the same Heston parameters plus lognormal jumps) against Heston's, through
    ``dlab.vol.implied_vol``, showing how the jumps lift and reshape the short-dated smile (they add
    lam (mu_j^2 + delta^2) of variance per year; a negative mu_j tilts it towards the put wing).

Equations
    bias(dt) = C_MC(dt) - C_CF,  dt = T / n_steps;  band = +/- 2 SE(dt) (MC standard error of C_MC).
    Smile: out-of-the-money prices (puts for K < F, calls for K >= F, F = S e^{(r - q) T_smile}) inverted
    with the Black-Scholes formula; Bates log jump ln J ~ N(mu_j, delta^2) at intensity lam per year.
    Every step count uses an independent child generator (``Generator.spawn``), and the two schemes use
    separate children, so the points are independent and the bands are per point.

Units
    Prices and biases in currency per share; dt and T years (ACT/365F); kappa, lam per year; theta, v0
    decimal variance per year; xi per sqrt(year); mu_j, delta decimal log jump size; implied vols decimal per
    sqrt(year); strikes currency per share.

Measures
    Mixed: Heston CF and both MC schemes "Q-model:heston"; the Bates prices and their implied vols
    "Q-model:bates" (labels as returned by the engines).

Limitations
    * One European call (bias panel); the smile uses one maturity. Sample sizes and the step ladder are not
      live dashboard controls (cost). A smile strike whose Bates or Heston price the CF engine cannot resolve
      (NaN) has a NaN implied vol and is not drawn; ``diagnostics`` counts them.
    * QE uses the library defaults (psi_c = 1.5, martingale correction on).

Sources: docs/milestones/M04_engines/PLAN.md (work packages 4 and 5); catalog MS.C20 (QE), MS.C21 (Bates);
    Andersen (2008) J. Computational Finance 11(3); Bates (1996) Rev. Financial Studies 9(1); Heston (1993);
    docs/conventions.md section 4 (measure labels).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _count, _seal

__all__ = ["GlHestonSchemesData", "gl_heston_schemes_data", "plot_gl_heston_schemes"]

_CUR = "currency per share"
_UNITS = MappingProxyType({
    "n_steps": "count of time steps (column of the bias arrays)",
    "dt": "years per time step (T / n_steps)",
    "euler_price": f"{_CUR}: full-truncation Euler MC call price", "euler_stderr": f"{_CUR}: its MC standard error",
    "euler_bias": f"{_CUR}: euler_price - cf_price",
    "qe_price": f"{_CUR}: Andersen QE MC call price", "qe_stderr": f"{_CUR}: its MC standard error",
    "qe_bias": f"{_CUR}: qe_price - cf_price",
    "cf_price": f"{_CUR}: Heston CF call price (heston.price)",
    "smile_strikes": f"{_CUR} (smile strikes)",
    "heston_iv": "decimal per sqrt(year): Black-Scholes implied vol of the Heston price",
    "bates_iv": "decimal per sqrt(year): Black-Scholes implied vol of the Bates price",
    "S": _CUR, "K": _CUR, "T": "years (ACT/365F)", "T_smile": "years (ACT/365F)",
    "r": "decimal per year, continuous", "q": "decimal per year, continuous", "kappa": "per year",
    "theta": "decimal variance per year", "xi": "per sqrt(year) (vol of variance)", "rho": "correlation",
    "v0": "decimal variance per year", "lam": "jumps per year", "mu_j": "decimal log jump size (mean)",
    "delta": "decimal log jump size (standard deviation)", "feller_margin": "2 kappa theta - xi^2 (per year^2)",
    "n_paths": "count of MC paths per point",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlHestonSchemesData:
    """Heston MC bias by step size (Euler, QE) against the CF price, and Bates vs Heston implied vols."""

    n_steps: np.ndarray
    dt: np.ndarray
    euler_price: np.ndarray
    euler_stderr: np.ndarray
    euler_bias: np.ndarray
    qe_price: np.ndarray
    qe_stderr: np.ndarray
    qe_bias: np.ndarray
    cf_price: float
    smile_strikes: np.ndarray
    heston_iv: np.ndarray
    bates_iv: np.ndarray
    S: float
    K: float
    T: float
    T_smile: float
    r: float
    q: float
    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float
    lam: float
    mu_j: float
    delta: float
    feller_margin: float
    n_paths: int
    caption: str
    measures: Mapping[str, Any]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("dt", "euler_price", "euler_stderr", "euler_bias", "qe_price", "qe_stderr", "qe_bias",
                     "smile_strikes", "heston_iv", "bates_iv"),
              ("cf_price", "S", "K", "T", "T_smile", "r", "q", "kappa", "theta", "xi", "rho", "v0", "lam", "mu_j",
               "delta", "feller_margin"), ("n_paths",), ("n_steps",))


def _real(x: Any, name: str, *, lo: float | None = None, strict: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a real scalar, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real scalar, got {x!r}") from None
    if not math.isfinite(v) or (lo is not None and (v < lo or (strict and v == lo))):
        raise ValueError(f"{name} must be finite{'' if lo is None else (' and > ' if strict else ' and >= ') + f'{lo:g}'}"
                         f", got {v!r}")
    return v


def _steps(x: Any) -> np.ndarray:
    if isinstance(x, (str, bytes)) or np.ndim(x) != 1 or len(x) < 2:
        raise ValueError(f"steps must be a 1-D sequence of at least two step counts, got {x!r}")
    vals = [_count(v, f"steps[{i}]", 1) for i, v in enumerate(list(x))]
    if any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"steps must be strictly increasing, got {vals}")
    return np.array(vals, dtype=np.int64)


def gl_heston_schemes_data(*, S: float = 100.0, K: float = 100.0, T: float = 1.0, r: float = 0.03, q: float = 0.0,
                           kappa: float = 1.5, theta: float = 0.04, xi: float = 0.8, rho: float = -0.7,
                           v0: float = 0.04, lam: float = 0.5, mu_j: float = -0.1, delta: float = 0.15,
                           T_smile: float = 0.5, steps: Any = (1, 2, 4, 8, 16, 32), n_paths: int = 20_000,
                           seed: Any = 0) -> GlHestonSchemesData:
    """Euler and QE call prices at each step count in ``steps`` against ``heston.price``; Bates and Heston smiles.

    ``steps``: strictly increasing integers >= 1; ``n_paths`` an integer >= 100; ``seed`` a non-negative int or a
    ``numpy.random.Generator``. The engines validate the model parameters (ValueError); S, K, T, T_smile must be
    > 0, lam and delta >= 0.
    """
    from dlab._util.rng import make_rng
    from dlab.models import bates, heston
    from dlab.models.heston import HestonParams
    from dlab.vol import implied_vol

    S = _real(S, "S", lo=0.0, strict=True)
    K = _real(K, "K", lo=0.0, strict=True)
    T = _real(T, "T", lo=0.0, strict=True)
    T_smile = _real(T_smile, "T_smile", lo=0.0, strict=True)
    r, q, kappa, theta, xi, rho, v0, mu_j = (_real(v, n) for v, n in (
        (r, "r"), (q, "q"), (kappa, "kappa"), (theta, "theta"), (xi, "xi"), (rho, "rho"), (v0, "v0"), (mu_j, "mu_j")))
    lam = _real(lam, "lam", lo=0.0)
    delta = _real(delta, "delta", lo=0.0)
    n_steps = _steps(steps)
    n_paths = _count(n_paths, "n_paths", 100)
    rng, seed_info = make_rng(seed)
    hp = dict(kappa=kappa, theta=theta, xi=xi, rho=rho, v0=v0)

    cf = heston.price(S, K, T, r, q, "call", **hp)
    children = rng.spawn(2 * len(n_steps))
    out: dict[str, list[float]] = {k: [] for k in ("euler_price", "euler_stderr", "qe_price", "qe_stderr")}
    labels = {"cf_price": cf.measure}
    for j, n in enumerate(n_steps):
        for i, (scheme, key) in enumerate((("full_truncation", "euler"), ("qe", "qe"))):
            res = heston.price_mc(S, K, T, r, q, "call", **hp, n_paths=n_paths, n_steps=int(n),
                                  seed=children[2 * j + i], scheme=scheme)
            out[f"{key}_price"].append(res.price)
            out[f"{key}_stderr"].append(res.stderr)
            labels[f"{key}_price"] = res.measure
    arr = {k: np.array(v, dtype=float) for k, v in out.items()}
    cf_price = float(cf.price)

    F = S * math.exp((r - q) * T_smile)
    strikes = F * np.exp(np.linspace(-0.4, 0.3, 15))
    rights = np.where(strikes < F, "put", "call")
    params = HestonParams(**hp)
    ivs = {}
    for name, fn in (("heston", lambda right: heston.price(S, strikes, T_smile, r, q, right, **hp)),
                     ("bates", lambda right: bates.price(S, strikes, T_smile, r, q, right, params=params, lam=lam,
                                                         mu_j=mu_j, delta=delta))):
        put, call = fn("put"), fn("call")
        px = np.where(rights == "put", np.asarray(put.price), np.asarray(call.price))
        ivs[name] = np.asarray(implied_vol(px, S, strikes, T_smile, r, q, rights), dtype=float)
        labels[f"{name}_iv"] = call.measure

    feller = 2.0 * kappa * theta - xi * xi
    measures = {"euler_price": labels["euler_price"], "euler_stderr": labels["euler_price"],
                "euler_bias": labels["euler_price"], "qe_price": labels["qe_price"],
                "qe_stderr": labels["qe_price"], "qe_bias": labels["qe_price"], "cf_price": labels["cf_price"],
                "heston_iv": labels["heston_iv"], "bates_iv": labels["bates_iv"]}
    euler_bias = arr["euler_price"] - cf_price
    qe_bias = arr["qe_price"] - cf_price
    caption = (f"Heston Q, kappa {kappa:g}, theta {theta:g}, xi {xi:g}, rho {rho:g}, v0 {v0:g}; "
               f"European call S {S:g}, K {K:g}, T {T:g} y: CF {cf_price:.4f}. 2 kappa theta - xi^2 = {feller:+.3g} "
               f"(Feller {'holds' if feller >= 0 else 'fails'}). Coarsest step dt {T / n_steps[0]:g} y: Euler bias "
               f"{euler_bias[0]:+.3f}, QE bias {qe_bias[0]:+.3f} (2 SE {2 * arr['qe_stderr'][0]:.3f}); "
               f"{n_paths} paths per point, independent seeds from {seed_info['seed']}. Smile at T {T_smile:g} y: "
               f"Bates adds lam {lam:g}/y, mu_J {mu_j:g}, delta {delta:g}.")
    diag = {"feller_satisfied": feller >= 0.0, "smile_nan_heston": int(np.sum(~np.isfinite(ivs["heston"]))),
            "smile_nan_bates": int(np.sum(~np.isfinite(ivs["bates"]))), "smile_forward": F, **seed_info,
            "source": "dlab.models.heston.price / price_mc(scheme=...), dlab.models.bates.price, dlab.vol.implied_vol"}
    return GlHestonSchemesData(
        n_steps=n_steps, dt=T / n_steps, euler_price=arr["euler_price"], euler_stderr=arr["euler_stderr"],
        euler_bias=euler_bias, qe_price=arr["qe_price"], qe_stderr=arr["qe_stderr"], qe_bias=qe_bias,
        cf_price=cf_price, smile_strikes=strikes, heston_iv=ivs["heston"], bates_iv=ivs["bates"], S=S, K=K, T=T,
        T_smile=T_smile, r=r, q=q, kappa=kappa, theta=theta, xi=xi, rho=rho, v0=v0, lam=lam, mu_j=mu_j,
        delta=delta, feller_margin=feller, n_paths=n_paths, caption=caption, measures=measures, diagnostics=diag)


def plot_gl_heston_schemes(d: GlHestonSchemesData):
    """Two panels: MC bias against step size with +/- 2 SE bands; Heston and Bates implied-vol smiles."""
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.8))
    for bias, se, color, lab in ((d.euler_bias, d.euler_stderr, "#c44e52", "full-truncation Euler"),
                                 (d.qe_bias, d.qe_stderr, "#4c72b0", "Andersen QE")):
        a1.plot(d.dt, bias, color=color, marker="o", ms=4, lw=1.3, label=lab)
        a1.fill_between(d.dt, bias - 2.0 * se, bias + 2.0 * se, color=color, alpha=0.18, lw=0)
    a1.axhline(0.0, color="0.4", lw=0.7)
    a1.set_xscale("log")
    a1.set_xlabel("time step dt = T / n_steps (years, log scale)")
    a1.set_ylabel("MC price - CF price (currency per share)")
    a1.set_title(f"Heston MC bias (2 kappa theta - xi^2 = {d.feller_margin:+.2f}); bands +/- 2 SE", fontsize=10)
    a1.legend(fontsize=8)
    m = np.log(d.smile_strikes / d.diagnostics["smile_forward"])
    a2.plot(m, d.heston_iv, color="#4c72b0", lw=1.5, marker=".", label="Heston (CF)")
    a2.plot(m, d.bates_iv, color="#dd8452", lw=1.5, marker=".",
            label=f"Bates (lam {d.lam:g}/y, mu_J {d.mu_j:g}, delta {d.delta:g})")
    a2.axvline(0.0, color="0.6", lw=0.7)
    a2.set_xlabel("log-moneyness ln(K / F)")
    a2.set_ylabel("Black-Scholes implied vol (decimal)")
    a2.set_title(f"Implied-vol smile at T {d.T_smile:g} y: Heston and Bates (Heston + jumps)", fontsize=10)
    a2.legend(fontsize=8)
    fig.suptitle("Heston schemes against the CF, and the Bates smile (Q-model:heston, Q-model:bates)", fontsize=11)
    fig.text(0.01, 0.035, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    return fig
