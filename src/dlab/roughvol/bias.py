"""Proxy-averaging bias of the smoothness estimate (paper Appendix C: f(θ), m^δ(Δ), Table C.1) and the RV-noise
extension [R-exact] (f(θ), m^δ, Table C.1, bias context) / [X] (RV-noise closed forms).

Purpose
    A daily realized-variance proxy averages spot variance over a window of δ days; the averaging smooths log σ and
    biases the scaling estimate Ĥ upward (paper Appendix C; ERRATA RV-10: the dominant bias on simulated paths).
    For log σ = αW^H observed through δ-window averages the second moment of increments is
    m^δ(Δ) = α²Δ^{2H} f(δ/Δ); regressing log m^δ on log Δ over a Δ grid gives the biased (α̂, Ĥ) of Table C.1. A
    second, independent source of bias is RV measurement noise: log RV = log IV + ε (``rv_noise_bias``, an [X]
    extension of the paper; it pulls Ĥ down and ν̂ up).

    ``f_theta``        f(θ), the averaging factor of Appendix C                                          (R1)
    ``m_delta``        m^δ(Δ) = α²Δ^{2H} f(δ/Δ)                                                           (R1)
    ``table_c1``       Table C.1: (α̂, Ĥ) for each window on a Δ grid → ``TableC1``
    ``bias_context``   Ĥ − H and α̂/α implied on a given Δ grid for one window (attached to every ``ScalingFit``)
    ``rv_noise_bias``  [X] the closed-form effect of χ²_M RV noise on (Ĥ, ν̂)

Equations (spec §3.8, Appendix C; ERRATA RV-03, RV-04, RV-18)
    f(θ) = [(1+θ)^a − 2 − 2θ^a + |1−θ|^a] / ((2H+1)(2H+2)θ²),  a = 2H + 2,  f(0) = 1   (|1−θ| for θ > 1, RV-03)
        θ < 1e-2: the exact series (RV-18; no cancellation), D = (2H+1)(2H+2) = a(a−1):
            f = 1 − 2θ^{2H}/D + (2/D) Σ_{k≥2} C(a, 2k) θ^{2k−2}
        1e-2 ≤ θ < 1: the closed form with (1±θ)^a − 1 = expm1(a·log1p(±θ)) (two digits lost instead of four);
        θ ≥ 1: the closed form as printed.
        Equivalently f(θ) = ∫_{−θ}^{θ} (θ − |r|)/θ² · ½(|1+r|^{2H} + |1−r|^{2H} − 2|r|^{2H}) dr (RV-03).
    m^δ(Δ) = α²Δ^{2H} f(δ/Δ) (δ = 0 gives α²Δ^{2H}).
    Table C.1: OLS of log m^δ(Δ) on [1, log Δ] over the Δ grid (``econometrics.regression.ols``): Ĥ = slope/2,
        α̂ = exp(intercept/2). The paper's grid is Δ = 1..100 (H .14, α .3: δ 0 → (0.300, 0.140), δ 1/24 →
        (0.263, 0.161), δ 1/3 → (0.230, 0.184)); on the estimation grid Δ = 1..30 the bias is larger (RV-04).
    RV noise [X]: log RV = log IV + ε, ε = log(χ²_M/M) (M Gaussian intraday returns): Var ε = ψ'(M/2),
        E ε = ψ(M/2) − log(M/2); on log σ̂ = ½ log RV, m(2, Δ) = ν²Δ^{2H} + ψ'(M/2)/2; OLS on log Δ gives (Ĥ, ν̂).

Units
    θ = δ/Δ dimensionless; δ (``window``) in days (sessions); Δ in sessions; α (Table C.1) in log σ units per
    session^H, i.e. the ν of the scaling regression on log σ; m^δ in (log σ units)². f is dimensionless.

Labels (contract §0.5)
    ``TableC1`` and the closed forms have no measure label (closed-form specifications: units only).

Validation (contract §0.1 R1, §0.2 D-inf)
    R1 kernels (``f_theta``, ``m_delta``) propagate NaN cell by cell; ±inf, bools and None raise naming the
    argument; θ < 0, window < 0, lag ≤ 0, H outside (0, 1) and α ≤ 0 raise. ``table_c1`` / ``bias_context`` /
    ``rv_noise_bias`` take finite scalars (NaN refused); Δ grids are ≥ 3 distinct positive integers; ``M`` is an
    integer ≥ 1.

Sources: SPEC_ROUGH_VOLATILITY §3.2 (proxy bias), §3.8 (Appendix C, Table C.1), §8 Phase 2, §9.1 (test_bias),
    §9.4; specs/COMPONENT_CATALOG.md RV.C08; Phase 6 interface contract §0.5, §7.1, §7.2 (G20, G21, G23); ERRATA RV-03,
    RV-04, RV-10, RV-18.

Limitations
    * Appendix C assumes log σ is an exact fBM observed through a uniform window (no mean reversion, no RV noise);
      on fOU paths with α > 0 and on real data it gives the order and sign of the bias, not an exact correction.
      Inverting Table C.1 for a bias-corrected Ĥ is deferred (contract §14).
    * The RV-noise model assumes Gaussian intraday returns with constant variance within the day (χ²_M noise) and
      ignores microstructure noise; it is an [X] diagnostic, not a correction.
    * Regressions are unweighted OLS on log m (as in the paper).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import special

from .._util.arrays import all_scalar, to_output
from ..core.snapshot import EMPTY
from .fbm import _check_cells, _freeze_fields, _hurst, _int, _kernel_arg, _open_unit_cells, _real, _short

__all__ = ["F_THETA_SERIES_BELOW", "f_theta", "m_delta", "table_c1", "TableC1", "bias_context", "rv_noise_bias"]

#: f(θ) uses the exact series below this θ (contract §7.1; ERRATA RV-18)
F_THETA_SERIES_BELOW = 1e-2
#: the scaling Δ grid (equals ``roughvol.scaling.DEFAULT_DELTAS``; kept here so this module does not import scaling)
_DEFAULT_DELTAS: tuple[int, ...] = tuple(range(1, 31))
#: terms k = 2 .. _SERIES_TERMS of the small-θ series (θ^{2k−2} < 1e-28 beyond; θ < 1e-2)
_SERIES_TERMS = 10

_TABLE_UNITS: Mapping[str, str] = MappingProxyType({
    "windows": "days (proxy averaging window delta)",
    "alpha_hat": "log sigma units per session^H (exp(intercept / 2) of the log m regression)",
    "H_hat": "dimensionless (slope / 2)",
    "H_bias": "dimensionless (H_hat - H)",
    "alpha_ratio": "dimensionless (alpha_hat / alpha)",
    "deltas": "sessions (regression grid)",
    "H": "dimensionless (true Hurst exponent)",
    "alpha": "log sigma units per session^H (true scale of log sigma = alpha W^H)",
})


# --------------------------------------------------------------------------------------------- #
# f(θ) and m^δ (R1)
# --------------------------------------------------------------------------------------------- #
def _f_series(th: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Exact small-θ series (θ < 1), smallest terms first."""
    a = 2.0 * H + 2.0
    D = (2.0 * H + 1.0) * (2.0 * H + 2.0)
    tail = np.zeros(np.broadcast_shapes(th.shape, H.shape))
    for k in range(_SERIES_TERMS, 1, -1):
        tail = tail + special.binom(a, 2.0 * k) * th ** (2.0 * k - 2.0)
    return 1.0 - 2.0 * th ** (2.0 * H) / D + 2.0 * tail / D


def _f_closed(th: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Closed form for θ > 0: expm1 / log1p below θ = 1 (less cancellation), as printed at and above 1."""
    a = 2.0 * H + 2.0
    D = (2.0 * H + 1.0) * (2.0 * H + 2.0)
    below = th < 1.0
    tb = np.where(below, th, 0.5)
    num_below = np.expm1(a * np.log1p(tb)) + np.expm1(a * np.log1p(-tb)) - 2.0 * tb ** a
    ta = np.where(below, 2.0, th)
    num_above = (1.0 + ta) ** a - 2.0 - 2.0 * ta ** a + np.abs(1.0 - ta) ** a
    num = np.where(below, num_below, num_above)
    return num / (D * th * th)


def f_theta(theta: Any, H: Any) -> Any:
    """Appendix C averaging factor f(θ), θ = δ/Δ ≥ 0, H ∈ (0, 1) [R-exact]; f(0) = 1, decreasing in θ.

    θ < 1e-2: exact series (ERRATA RV-18: the naive closed form loses ≈ 4.8e-9 at θ 1e-4, H .14); otherwise the
    closed form with |1 − θ| (RV-03). R1 over (θ, H); NaN cells propagate. Sources: spec §3.8; catalog RV.C08.
    """
    scalar = all_scalar(theta, H)
    th, Ha = _kernel_arg(theta, "theta"), _kernel_arg(H, "H")
    with np.errstate(invalid="ignore"):
        _check_cells(th, "theta", th < 0.0, ">= 0 (theta = delta / Delta)")
    _open_unit_cells(Ha)
    shape = np.broadcast_shapes(th.shape, Ha.shape)
    t = np.broadcast_to(th, shape)
    Hb = np.broadcast_to(Ha, shape)
    small = t < F_THETA_SERIES_BELOW                                    # NaN cells are False
    with np.errstate(invalid="ignore"):
        series = _f_series(np.where(small, t, 0.0), Hb)
        closed = _f_closed(np.where(small | np.isnan(t), 1.0, t), Hb)
    out = np.where(small, series, closed)
    out = np.where(t == 0.0, 1.0, out)
    out = np.where(np.isnan(t) | np.isnan(Hb), np.nan, out)
    return to_output(out, scalar, shape=shape)


def m_delta(lag: Any, *, window: Any, H: Any, alpha: Any) -> Any:
    """m^δ(Δ) = α²Δ^{2H} f(δ/Δ): the second moment of Δ-increments of δ-window averages of log σ = αW^H [R-exact].

    ``lag`` Δ > 0 sessions, ``window`` δ ≥ 0 days (0 gives α²Δ^{2H}), H ∈ (0, 1), α > 0. R1 over all four; NaN
    cells propagate. Sources: spec §3.8 (Appendix C); catalog RV.C08.
    """
    scalar = all_scalar(lag, window, H, alpha)
    la, wa = _kernel_arg(lag, "lag"), _kernel_arg(window, "window")
    Ha, aa = _kernel_arg(H, "H"), _kernel_arg(alpha, "alpha")
    with np.errstate(invalid="ignore"):
        _check_cells(la, "lag", la <= 0.0, "> 0 (sessions)")
        _check_cells(wa, "window", wa < 0.0, ">= 0 (days)")
        _check_cells(aa, "alpha", aa <= 0.0, "> 0")
    _open_unit_cells(Ha)
    shape = np.broadcast_shapes(la.shape, wa.shape, Ha.shape, aa.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.where(la > 0.0, wa / np.where(la > 0.0, la, 1.0), np.nan)
    f = np.asarray(f_theta(np.where(np.isnan(la), np.nan, theta), np.broadcast_to(Ha, shape)), dtype=float)
    out = aa ** 2 * la ** (2.0 * Ha) * f
    return to_output(out, scalar, shape=shape)


# --------------------------------------------------------------------------------------------- #
# regressions (Table C.1, bias context, RV noise)
# --------------------------------------------------------------------------------------------- #
def _deltas(deltas: Any, name: str = "deltas") -> np.ndarray:
    """≥ 3 distinct positive integers (floats refused), as a float array in the given order."""
    if deltas is None or isinstance(deltas, (str, bytes)) or _is_scalar_like(deltas):
        raise ValueError(f"{name} must be a sequence of >= 3 distinct positive integers, got {_short(deltas)}")
    vals = list(deltas)
    out = []
    for v in vals:
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < 1:
            raise ValueError(f"{name} must hold positive integers (sessions), got {_short(v)}")
        out.append(int(v))
    if len(out) < 3 or len(set(out)) != len(out):
        raise ValueError(f"{name} must hold >= 3 distinct positive integers (a line fit with standard errors), got "
                         f"{_short(deltas)}")
    return np.asarray(out, dtype=float)


def _is_scalar_like(x: Any) -> bool:
    return np.ndim(x) == 0


def _line(log_d: np.ndarray, log_m: np.ndarray) -> tuple[float, float]:
    """(intercept, slope) of the OLS of ``log_m`` on [1, log Δ] (``econometrics.regression.ols``)."""
    from ..econometrics.regression import ols

    fit = ols(log_m, log_d[:, None], add_constant=True)
    return float(fit.params[0]), float(fit.params[1])


@dataclass(frozen=True, kw_only=True, eq=False)
class TableC1:
    """Table C.1 (contract §7.1): for each window δ the (α̂, Ĥ) of the OLS of log m^δ(Δ) on log Δ. No label.

    ``windows`` (W,) days; ``alpha_hat``, ``H_hat``, ``H_bias`` (Ĥ − H), ``alpha_ratio`` (α̂/α) (W,); ``deltas``
    (D,) the regression grid; ``H``, ``alpha`` the true parameters; ``units``; ``diagnostics``. ``table()`` prints
    the paper layout (4 decimals); ``row(window)`` returns one window's values (ValueError naming ``window`` for a
    window not in the table).
    """

    windows: np.ndarray
    alpha_hat: np.ndarray
    H_hat: np.ndarray
    H_bias: np.ndarray
    alpha_ratio: np.ndarray
    deltas: np.ndarray
    H: float
    alpha: float
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _freeze_fields(self)

    def row(self, window: Any) -> Mapping[str, float]:
        """The row of ``window`` (matched to 1e-12 relative): alpha_hat, H_hat, H_bias, alpha_ratio, window."""
        w = _real(window, "window", lower=0.0)
        hit = np.flatnonzero(np.abs(self.windows - w) <= 1e-12 * max(1.0, abs(w)))
        if hit.size == 0:
            raise ValueError(f"window {w!r} is not in the table (windows {tuple(float(v) for v in self.windows)})")
        i = int(hit[0])
        return MappingProxyType({"window": float(self.windows[i]), "alpha_hat": float(self.alpha_hat[i]),
                                 "H_hat": float(self.H_hat[i]), "H_bias": float(self.H_bias[i]),
                                 "alpha_ratio": float(self.alpha_ratio[i])})

    def table(self) -> str:
        """Paper layout: one line per window, δ (days), α̂ and Ĥ to 4 decimals, and the bias Ĥ − H."""
        lo, hi = int(self.deltas.min()), int(self.deltas.max())
        lines = [f"Table C.1 (H {self.H:g}, alpha {self.alpha:g}; OLS of log m^delta on log Delta, Delta {lo}..{hi})",
                 f"{'delta (days)':>14} {'alpha_hat':>10} {'H_hat':>8} {'H_hat - H':>10}"]
        for w, a, h, b in zip(self.windows, self.alpha_hat, self.H_hat, self.H_bias):
            lines.append(f"{float(w):>14.6f} {float(a):>10.4f} {float(h):>8.4f} {float(b):>+10.4f}")
        return "\n".join(lines)


def table_c1(*, H: Any = 0.14, alpha: Any = 0.3, windows: Any = (0.0, 1.0 / 24.0, 1.0 / 3.0),
             deltas: Any = tuple(range(1, 101))) -> TableC1:
    """Table C.1 of the paper [R-exact]: OLS of log m^δ(Δ) = log(α²Δ^{2H} f(δ/Δ)) on log Δ for each window δ.

    Defaults are the paper's (H .14, α .3, δ ∈ {0, 1/24, 1/3} days, Δ = 1..100) and reproduce its printed table
    to 3 decimals: (0.300, 0.140), (0.263, 0.161), (0.230, 0.184) (spec §3.8, §9.5). ``windows``: finite values
    ≥ 0; ``deltas``: ≥ 3 distinct positive integers. Sources: spec §3.8; catalog RV.C08; ERRATA RV-04.
    """
    H = _hurst(H)
    alpha = _real(alpha, "alpha", lower=0.0, lower_open=True)
    if windows is None or isinstance(windows, (str, bytes)) or np.ndim(windows) != 1 or len(windows) == 0:
        raise ValueError(f"windows must be a non-empty sequence of days >= 0, got {_short(windows)}")
    wins = np.asarray([_real(w, "windows", lower=0.0) for w in windows], dtype=float)
    d = _deltas(deltas)
    log_d = np.log(d)
    a_hat, h_hat = [], []
    for w in wins:
        icpt, slope = _line(log_d, np.log(np.asarray(m_delta(d, window=float(w), H=H, alpha=alpha))))
        a_hat.append(math.exp(icpt / 2.0))
        h_hat.append(slope / 2.0)
    a_hat_arr, h_hat_arr = np.asarray(a_hat), np.asarray(h_hat)
    return TableC1(windows=wins, alpha_hat=a_hat_arr, H_hat=h_hat_arr, H_bias=h_hat_arr - H,
                   alpha_ratio=a_hat_arr / alpha, deltas=d, H=H, alpha=alpha, units=_TABLE_UNITS,
                   diagnostics={"regression": "OLS of log m^delta(Delta) on [1, log Delta] (econometrics.ols)",
                                "f_theta_series_below": F_THETA_SERIES_BELOW})


def bias_context(*, window: Any, deltas: Any, H: Any, alpha: Any = 1.0) -> Mapping[str, float]:
    """The proxy-window bias implied on a Δ grid (Appendix C): Ĥ, Ĥ − H, α̂ and α̂/α for one window δ [R-exact].

    The Table C.1 regression for a single window on ``deltas`` (the grid actually used by the scaling fit), as a
    read-only mapping with keys H_hat, H_bias, alpha_hat, alpha_ratio, window, n_deltas. α only scales α̂
    (α̂/α and Ĥ do not depend on it). Sources: spec §3.2, §3.8; catalog RV.C08; ERRATA RV-04, RV-10.
    """
    w = _real(window, "window", lower=0.0)
    t = table_c1(H=H, alpha=alpha, windows=(w,), deltas=deltas)
    return MappingProxyType({"H_hat": float(t.H_hat[0]), "H_bias": float(t.H_bias[0]),
                             "alpha_hat": float(t.alpha_hat[0]), "alpha_ratio": float(t.alpha_ratio[0]),
                             "window": w, "n_deltas": int(t.deltas.size)})


def rv_noise_bias(M: Any, *, H: Any, nu: Any, deltas: Any = _DEFAULT_DELTAS) -> Mapping[str, float]:
    """[X] Closed-form effect of RV measurement noise on the scaling estimates (log RV = log IV + ε).

    ε = log(χ²_M/M) for M Gaussian intraday returns: Var ε = ψ'(M/2), E ε = ψ(M/2) − log(M/2). On log σ̂ = ½ log RV,
    m(2, Δ) = ν²Δ^{2H} + ψ'(M/2)/2; the OLS of log m(2, Δ) on log Δ over ``deltas`` gives Ĥ = slope/2 and
    ν̂ = exp(intercept/2). Returns a read-only mapping: var_eps, mean_eps, H_hat, H_bias (Ĥ − H), nu_hat, M,
    n_deltas. ``M``: an integer ≥ 1 (intraday returns per day). Sources: contract §7.1, §7.2 G23 (an extension of
    spec §3.2's estimator-bias discussion).
    """
    M = _int(M, "M")
    H = _hurst(H)
    nu = _real(nu, "nu", lower=0.0, lower_open=True)
    d = _deltas(deltas)
    var_eps = float(special.polygamma(1, M / 2.0))
    mean_eps = float(special.digamma(M / 2.0) - math.log(M / 2.0))
    icpt, slope = _line(np.log(d), np.log(nu * nu * d ** (2.0 * H) + var_eps / 2.0))
    h_hat = slope / 2.0
    return MappingProxyType({"var_eps": var_eps, "mean_eps": mean_eps, "H_hat": h_hat, "H_bias": h_hat - H,
                             "nu_hat": math.exp(icpt / 2.0), "M": M, "n_deltas": int(d.size)})

