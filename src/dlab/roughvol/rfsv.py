"""The RFSV / fractional Ornstein-Uhlenbeck simulator, daily volatility proxies and the fOU autocovariance (E10)
[M] (Euler simulator, proxies) / [R-exact] (E10 spectral form, Var, m(2, Δ); corrected closed form for H > ½).

Purpose
    Gatheral, Jaisson and Rosenbaum (2014) model log volatility as a fractional OU process,
    dX_t = ν dW^H_t − α (X_t − m) dt, σ_t = exp(X_t) (paper §3, E5–E7). This module simulates it on a step grid
    (several steps per trading session, so daily proxies can average intraday values as realized variance does),
    builds the daily proxies (point, last-k-steps and full-day averages; ERRATA RV-10 makes the averaging window
    the dominant bias of Ĥ), and evaluates the stationary autocovariance of X (E10) by the spectral split
    quadrature mandated by ERRATA RV-24.

    ``simulate_rfsv``            Euler fOU on log σ with exact fGn increments, optional price path → ``RFSVPaths``
    ``daily_proxy``              daily σ² proxies of an ``RFSVPaths`` (point / last_k / full) → ``DailyProxy``
    ``fou_variance``             Var X = ½ν²Γ(2H+1)α^{−2H}                                                 (R1)
    ``fou_autocov``              Cov(X_{t+Δ}, X_t) by the RF4 spectral split quadrature                     (R1)
    ``fou_autocov_closed_form``  the corrected closed form (u^{2H−2}, ERRATA RV-02), H > ½ only (cross-check)
    ``m2_model``                 m(2, Δ) = E(X_{t+Δ} − X_t)² = 2(Var − Cov(Δ))                              (R1)

Equations (spec §3.3–§3.4, E5–E10; contract §7.1, RF3, RF4, RF12; ERRATA RV-02, RV-13, RV-14, RV-17, RV-22, RV-24)
    Euler scheme on the step grid δt = 1/steps_per_day (sessions):
        X_{n+1} = (1 − αδt) X_n + ν ΔW^H_n + αδt m,   ΔW^H exact fGn at spacing δt (Davies-Harte, ``fbm``),
    evaluated with ``scipy.signal.lfilter`` (an AR(1) filter; X_0 = X0, default m). α = 0 is exact fBM:
    X_n − X_0 = ν W^H_{nδt}. αδt > 1 (an overshooting scheme) raises. The scheme's variance at step n is
    ν²δt^{2H} b'Γb, b_k = (1 − αδt)^k, not the continuous Var (ERRATA RV-22: +3.7% at αδt = .05, H .14).
    Optional price path (RF12; explicit drift, leverage deferred):
        P_{n+1} = P_n (1 + μδt + σ_n √δt U_n),  U iid N(0, 1) from the RF3 price stream (independent of the fGn
    stream, so changing μ or adding prices leaves log σ bit-identical). A non-positive (or non-finite) factor sets
    that path to NaN from the failing step on, counted in ``diagnostics["n_nonpositive_price_paths"]``.
    Daily proxy (day d covers the steps 1 + d·spd … (d + 1)·spd of the step path; σ² = exp(2X)):
        "point" σ² at the day's last step (δ = 0); "last_k" mean σ² over the day's last k steps (δ = k/spd);
        "full" mean σ² over the day's spd steps (δ = 1). With a single averaged step δ = 0 (nothing is averaged).
    E10 (spectral form, every H; RF4):
        Cov(Δ) = 2K ∫_0^∞ cos(Δx) x^{1−2H}/(α² + x²) dx,  K = ν²Γ(2H+1) sin(πH)/(2π),  Var = ½ν²Γ(2H+1)α^{−2H};
        ε = min(1, 1/Δ): ``quad(g, 0, ε, weight="alg", wvar=(1 − 2H, 0))`` with g(x) = cos(Δx)/(α² + x²), QAWO
        ``quad(h, ε, 1, weight="cos", wvar=Δ)`` and QAWF ``quad(h, 1, inf, weight="cos", wvar=Δ)`` with
        h(x) = x^{1−2H}/(α² + x²); epsabs = 1e-12·Var on the covariance (1e-12·Var/(2K) on the raw integral; the
        literal raw-integral reading warns at H .02, Δ 1–2); any ``IntegrationWarning`` → NaN plus a diagnostic.
    Corrected closed form (H > ½; the printed u^{2−2H} exponent is wrong, ERRATA RV-02), x = αΔ, s = 2H − 1:
        Cov = pre·{e^{−x}Γ(s) + ∫_0^x e^{−w}(x − w)^{s−1} dw + e^{x}Γ(s, x)},  pre = H(2H − 1)ν²/(2α^{2H}).
    Large-lag behaviour (ERRATA RV-13 clarification): Cov ≈ ν²α^{−2}H(2H − 1)Δ^{2H−2}, negative for H < ½;
    positivity holds only for H > ½.

Units
    Time in trading sessions (spec §3.0); ``times`` in sessions; ``steps_per_day`` steps per session; X = log σ in
    log units with σ per √session (daily, unannualized); σ² and the proxies in decimal² per session; ν per
    session^H on the log σ scale; α per session; m in log units; μ per session (drift of the price); prices in
    currency. Lags Δ in sessions. Nothing here annualizes.

Labels (contract §0.5)
    ``RFSVPaths`` and ``DailyProxy``: ``measure`` (default "P"); ``DailyProxy.to_rvseries`` carries it. The E10 /
    Var / m2 closed forms have no label.

Validation (contract §0.1 R1, §0.2 D-inf, RF2, RF12)
    Simulation inputs refuse NaN, ±inf, bools and None (naming the argument); H ∈ (0, 1) (ERRATA RV-19), ν ≥ 0,
    α ≥ 0 with αδt ≤ 1, integers n_days, steps_per_day, n_paths ≥ 1; ``S0`` (> 0) and ``mu`` come together;
    ``rho`` must be None (leverage deferred, contract §14). Kernels follow R1, propagate NaN lags / parameters cell
    by cell (status ``"nan_input"``) and raise on ±inf, bools, None, H outside (0, 1), ν < 0 and α ≤ 0.

Sources: SPEC_ROUGH_VOLATILITY §3.3 (E5–E7, Prop 3.1), §3.4 (E8–E10), §3.10, §5.2, §6.4, §8 Phases 1–2, §9.1
    (test_rfsv); specs/COMPONENT_CATALOG.md RV.C03; Phase 6 interface contract §0.3 RF2–RF4, RF9, RF12, §0.5, §7.1,
    §7.2 (G15–G19, G29, to_rvseries, performance); ERRATA RV-02, RV-10, RV-13, RV-14, RV-17, RV-19, RV-22, RV-24.

Limitations
    * Euler discretization: the ensemble variance is the discrete scheme's (RV-22), and Prop 3.1's α → 0 limit
      holds on the step grid only. Prices use the simple Euler factor (no log-Euler), so a large σ√δt can make a
      factor non-positive; that path is NaN from that step on, never a negative price.
    * No leverage (``rho`` must be None) and no rough Bergomi / rough Heston dynamics (contract §14).
    * ``fou_autocov`` costs about 1 ms per lag (three QUADPACK calls); it was validated against the continued
      closed form to 1e-9·Var for H ∈ [.02, .95], α ∈ [1e-3, .5], Δ ≤ 200 and against the two-term asymptote for
      αΔ ≤ 2500 (≤ 1e-7 relative); beyond αΔ ≈ 2500 it is unvalidated and any ``IntegrationWarning`` returns NaN.
    * ``fou_autocov_closed_form`` exists for H > ½ only (the integral diverges at u = 0 below ½); it is a
      cross-check of the spectral form, not a second production path.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, signal, special

from .._util.arrays import all_scalar, to_output
from .._util.rng import DEFAULT_SEED, make_rng
from ..core.snapshot import EMPTY
from ..data.schemas import RVSeries
from .fbm import (
    _check_cells, _fgn, _flag, _freeze_fields, _hurst, _int, _kernel_arg, _measure, _open_unit_cells,
    _real, _short,
)

__all__ = ["PROXY_KINDS", "simulate_rfsv", "RFSVPaths", "daily_proxy", "DailyProxy", "fou_variance", "fou_autocov",
           "fou_autocov_closed_form", "m2_model"]

#: daily proxy kinds (contract §7.1)
PROXY_KINDS: tuple[str, ...] = ("point", "last_k", "full")
#: E10 absolute tolerance relative to Var, on the covariance value (contract RF4; oracle reading, see the docstring)
E10_EPSABS_REL = 1e-12
#: first business day of the default proxy dates (contract §7.2 ``DailyProxy.to_rvseries``)
_DEFAULT_START = np.datetime64("2000-01-03")

#: monkeypatchable alias of ``scipy.integrate.quad`` (tests inject an ``IntegrationWarning`` through it)
_quad = integrate.quad

_RFSV_UNITS: Mapping[str, str] = MappingProxyType({
    "times": "sessions (step k at k / steps_per_day)",
    "log_sigma": "log units (X = log sigma, sigma per sqrt(session), daily unannualized)",
    "sigma": "decimal per sqrt(session) (exp(X); daily, unannualized)",
    "prices": "currency (Euler price path; None without S0 / mu)",
    "H": "dimensionless (Hurst exponent)",
    "nu": "per session^H on the log sigma scale (vol of vol)",
    "alpha": "per session (mean-reversion speed)",
    "m": "log units (long-run mean of log sigma)",
    "steps_per_day": "simulation steps per session",
    "n_days": "sessions (simulated days)",
})
_PROXY_UNITS: Mapping[str, str] = MappingProxyType({
    "values": "decimal^2 per session (daily unannualized variance proxy, exp(2X) averaged over the window)",
    "delta": "days (proxy averaging window; 0 = point sample)",
})


# --------------------------------------------------------------------------------------------- #
# the simulator
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class RFSVPaths:
    """Simulated RFSV / fOU paths on the step grid (contract §7.1). Label ``measure`` (default "P"); outside R1.

    ``times`` (n + 1,) sessions, n = n_days·steps_per_day; ``log_sigma`` (n_paths, n + 1) X with X[:, 0] = X0;
    ``sigma`` = exp(X) (non-finite cells counted in ``diagnostics["n_sigma_nonfinite"]``, never a warning);
    ``prices`` (n_paths, n + 1) or None. Parameters ``steps_per_day``, ``n_days``, ``H``, ``nu``, ``alpha``, ``m``.
    ``diagnostics``: seed, seed_drawn (R3), dt, n_steps, n_paths, X0, S0, mu, min_eig / max_eig / n_clipped (the
    Davies-Harte embedding of the fGn), n_sigma_nonfinite, n_nonpositive_price_paths, scheme. Read-only; eq=False.
    """

    times: np.ndarray
    log_sigma: np.ndarray
    sigma: np.ndarray
    prices: np.ndarray | None
    steps_per_day: int
    n_days: int
    H: float
    nu: float
    alpha: float
    m: float
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _freeze_fields(self)


def simulate_rfsv(n_days: Any, *, H: Any, nu: Any, alpha: Any, m: Any, X0: Any = None, steps_per_day: Any = 1,
                  n_paths: Any = 1, S0: Any = None, mu: Any = None, rho: Any = None, seed: Any = DEFAULT_SEED,
                  measure: str = "P") -> RFSVPaths:
    """Simulate log σ = X by the Euler fOU scheme with exact fGn increments (and optionally a price path) [M].

    X_{n+1} = (1 − αδt) X_n + ν ΔW^H_n + αδt m on δt = 1/steps_per_day sessions (``lfilter``), X_0 = X0 (default
    m); α = 0 gives exact fBM. Prices P_{n+1} = P_n(1 + μδt + σ_n√δt U_n) need both ``S0`` > 0 and an explicit
    drift ``mu`` (RF12; the paper replication passes ``mu=0.0``); ``rho`` (leverage) must be None in Phase 6.
    Streams (RF3): ``fgn_rng, price_rng, noise_rng = make_rng(seed)[0].spawn(3)``. Returns ``RFSVPaths``.
    Sources: spec §3.3, §3.10, §5.2; catalog RV.C03; contract RF3, RF12, §7.1; ERRATA RV-17, RV-22.
    """
    n_days = _int(n_days, "n_days")
    H = _hurst(H)
    nu = _real(nu, "nu", lower=0.0)
    alpha = _real(alpha, "alpha", lower=0.0)
    m = _real(m, "m")
    X0 = m if X0 is None else _real(X0, "X0")
    spd = _int(steps_per_day, "steps_per_day")
    n_paths = _int(n_paths, "n_paths")
    if rho is not None:
        raise ValueError(f"rho (leverage) must be None in Phase 6 (deferred, contract RF12 / §14), got {_short(rho)}")
    if S0 is not None and mu is None:
        raise ValueError("mu must be given with S0: the price path needs an explicit drift (contract RF12; the "
                         "paper replication passes mu=0.0)")
    if mu is not None and S0 is None:
        raise ValueError("S0 must be given with mu (the initial price of the optional price path, contract RF12)")
    with_prices = S0 is not None
    if with_prices:
        S0 = _real(S0, "S0", lower=0.0, lower_open=True)
        mu = _real(mu, "mu")
    measure = _measure(measure)
    dt = 1.0 / spd
    if alpha * dt > 1.0:
        raise ValueError(f"alpha * dt = {alpha * dt!r} > 1 overshoots the mean in one Euler step (alpha {alpha!r} per "
                         f"session, {spd} steps per day): use more steps_per_day")
    rng, info = make_rng(seed)
    fgn_rng, price_rng, _noise_rng = rng.spawn(3)
    n = n_days * spd
    dW, fd = _fgn(n, H, n_paths, dt, fgn_rng)
    phi = 1.0 - alpha * dt
    u = nu * dW + alpha * dt * m
    zi = np.full((n_paths, 1), phi * X0)
    y = signal.lfilter([1.0], [1.0, -phi], u, axis=1, zi=zi)[0]
    X = np.concatenate([np.full((n_paths, 1), X0), y], axis=1)
    with np.errstate(over="ignore"):
        sigma = np.exp(X)
    n_sigma_nonfinite = int(np.count_nonzero(~np.isfinite(sigma)))
    prices = None
    n_bad_price = 0
    if with_prices:
        U = price_rng.standard_normal((n_paths, n))
        with np.errstate(over="ignore", invalid="ignore"):
            fac = 1.0 + mu * dt + sigma[:, :-1] * math.sqrt(dt) * U
            bad = ~np.isfinite(fac) | (fac <= 0.0)
            bad = np.logical_or.accumulate(bad, axis=1)
            fac = np.where(bad, np.nan, fac)
            prices = S0 * np.concatenate([np.ones((n_paths, 1)), np.cumprod(fac, axis=1)], axis=1)
        n_bad_price = int(np.count_nonzero(bad[:, -1])) if n else 0
    times = np.arange(n + 1, dtype=float) / spd
    diagnostics = {"seed": info["seed"], "seed_drawn": info["seed_drawn"], "dt": dt, "n_steps": n,
                   "n_paths": n_paths, "X0": X0, "S0": S0, "mu": mu, "min_eig": fd["min_eig"],
                   "max_eig": fd["max_eig"], "n_clipped": fd["n_clipped"], "n_sigma_nonfinite": n_sigma_nonfinite,
                   "n_nonpositive_price_paths": n_bad_price,
                   "scheme": "Euler fOU on log sigma with exact fGn (lfilter); prices P(1 + mu dt + sigma sqrt(dt) U)"}
    return RFSVPaths(times=times, log_sigma=X, sigma=sigma, prices=prices, steps_per_day=spd, n_days=n_days, H=H,
                     nu=nu, alpha=alpha, m=m, measure=measure, units=_RFSV_UNITS, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# daily proxies
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class DailyProxy:
    """Daily variance proxies of an ``RFSVPaths`` (contract §7.1). Label ``measure`` (the paths'); outside R1.

    ``values`` (n_paths, n_days) decimal² per session; ``delta`` the averaging window in days (0 for a point
    sample); ``kind`` ∈ ``PROXY_KINDS``; ``estimator`` the RV tag ("rfsv_point", "rfsv_last_<k>",
    "rfsv_full_day"); ``diagnostics``: n_avg_steps, steps_per_day, k, n_nonfinite, the path parameters and seed.
    ``to_rvseries(path=0, dates=None)`` gives one path as an ``RVSeries``.
    """

    values: np.ndarray
    delta: float
    kind: str
    estimator: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _freeze_fields(self)

    def to_rvseries(self, path: Any = 0, dates: Any = None, *, allow_large: bool = False) -> RVSeries:
        """Path ``path`` as an ``RVSeries`` (estimator = the proxy tag, label = ``measure``).

        ``dates`` default: consecutive business days from 2000-01-03 (``numpy.busday_offset``, Mon–Fri, no
        holidays; synthetic data); given dates are used as is (``RVSeries`` validates them). ``path`` must be an
        int in [0, n_paths) (negative indices and bools refused). ``allow_large`` is passed to ``RVSeries``.
        """
        n_paths, n_days = self.values.shape
        if _is_path_int(path):
            p = int(path)
        else:
            raise ValueError(f"path must be an int in [0, {n_paths}), got {_short(path)}")
        if not 0 <= p < n_paths:
            raise ValueError(f"path must be an int in [0, {n_paths}), got {p}")
        allow_large = _flag(allow_large, "allow_large")
        if dates is None:
            dates = np.busday_offset(_DEFAULT_START, np.arange(n_days), roll="forward")
        return RVSeries(dates, self.values[p], self.estimator, measure=self.measure, allow_large=allow_large)


def _is_path_int(x: Any) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, (bool, np.bool_))


def daily_proxy(paths: Any, *, kind: str = "full", k: Any = None) -> DailyProxy:
    """Daily σ² proxies of simulated RFSV paths [M] (contract §7.1; ERRATA RV-10).

    ``kind="point"``: σ² at the day's last step (δ 0, tag "rfsv_point"); ``"last_k"``: mean σ² over the day's
    last ``k`` steps (1 ≤ k ≤ steps_per_day; δ = k/steps_per_day, tag "rfsv_last_<k>"); ``"full"``: mean σ² over the
    day's steps (δ 1, tag "rfsv_full_day"). With a single averaged step (k = 1, or steps_per_day = 1) the proxy is a
    point sample and δ = 0. ``paths`` must be an ``RFSVPaths``. Returns ``DailyProxy``.
    """
    if not isinstance(paths, RFSVPaths):
        raise ValueError(f"paths must be an RFSVPaths (from simulate_rfsv), got {type(paths).__name__}")
    if not isinstance(kind, str) or kind not in PROXY_KINDS:
        raise ValueError(f"kind must be one of {PROXY_KINDS}, got {_short(kind)}")
    spd, n_days = paths.steps_per_day, paths.n_days
    if kind == "last_k":
        if k is None:
            raise ValueError("k (the number of last steps averaged) is required for kind='last_k'")
        k = _int(k, "k")
        if k > spd:
            raise ValueError(f"k must be in [1, steps_per_day = {spd}], got {k}")
    elif k is not None:
        raise ValueError(f"k is only used with kind='last_k' (got k={_short(k)} with kind={kind!r})")
    X = paths.log_sigma
    with np.errstate(over="ignore"):
        v = np.exp(2.0 * X[:, 1:]).reshape(X.shape[0], n_days, spd)
    if kind == "point":
        values, n_avg, tag = v[:, :, -1], 1, "rfsv_point"
    elif kind == "full":
        values, n_avg, tag = v.mean(axis=2), spd, "rfsv_full_day"
    else:
        values, n_avg, tag = v[:, :, -k:].mean(axis=2), k, f"rfsv_last_{k}"
    delta = 0.0 if n_avg == 1 else n_avg / spd
    d = paths.diagnostics
    diagnostics = {"n_avg_steps": n_avg, "steps_per_day": spd, "k": k, "n_days": n_days,
                   "n_nonfinite": int(np.count_nonzero(~np.isfinite(values))),
                   "source": {"H": paths.H, "nu": paths.nu, "alpha": paths.alpha, "m": paths.m,
                              "seed": d.get("seed"), "seed_drawn": d.get("seed_drawn")},
                   "step_convention": "day d covers steps 1 + d*spd .. (d + 1)*spd of the step path"}
    return DailyProxy(values=values, delta=float(delta), kind=kind, estimator=tag, measure=paths.measure,
                      units=_PROXY_UNITS, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# fOU second-order structure (E10)
# --------------------------------------------------------------------------------------------- #
def _fou_params(H: Any, nu: Any, alpha: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    Ha, na, aa = _kernel_arg(H, "H"), _kernel_arg(nu, "nu"), _kernel_arg(alpha, "alpha")
    _open_unit_cells(Ha)
    with np.errstate(invalid="ignore"):
        _check_cells(na, "nu", na < 0.0, ">= 0 (vol of vol on the log sigma scale)")
        _check_cells(aa, "alpha", aa <= 0.0, "> 0 (mean-reversion speed per session; alpha -> 0 is fBM)")
    return Ha, na, aa


def _var(H: np.ndarray, nu: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    return 0.5 * nu ** 2 * special.gamma(2.0 * H + 1.0) * alpha ** (-2.0 * H)


def fou_variance(*, H: Any, nu: Any, alpha: Any) -> Any:
    """Stationary variance of the fOU: Var X = ½ν²Γ(2H+1)α^{−2H} [R-exact] (= ν²H(2H−1)Γ(2H−1)α^{−2H}, H ≠ ½).

    R1 over (H, ν, α); NaN cells propagate; H ∈ (0, 1), ν ≥ 0, α > 0. Sources: spec §3.4; ERRATA RV-02.
    """
    scalar = all_scalar(H, nu, alpha)
    Ha, na, aa = _fou_params(H, nu, alpha)
    shape = np.broadcast_shapes(Ha.shape, na.shape, aa.shape)
    return to_output(_var(Ha, na, aa), scalar, shape=shape)


def _spectral_cell(lag: float, H: float, nu: float, alpha: float) -> tuple[float, str, tuple[str, ...]]:
    """(Cov, status, warning messages) of one cell by the RF4 split quadrature."""
    V = float(0.5 * nu * nu * math.gamma(2.0 * H + 1.0) * alpha ** (-2.0 * H))
    if lag == 0.0:
        return V, "ok", ()
    if nu == 0.0:
        return 0.0, "ok", ()
    K = nu * nu * math.gamma(2.0 * H + 1.0) * math.sin(math.pi * H) / (2.0 * math.pi)
    ea = E10_EPSABS_REL * V / (2.0 * K)
    a2 = alpha * alpha
    eps = min(1.0, 1.0 / lag)
    e = 1.0 - 2.0 * H

    def g(x: float) -> float:
        return math.cos(lag * x) / (a2 + x * x)

    def h(x: float) -> float:
        return x ** e / (a2 + x * x)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v0 = _quad(g, 0.0, eps, weight="alg", wvar=(e, 0.0), epsabs=ea, epsrel=1e-13, limit=200)[0]
        v1 = (_quad(h, eps, 1.0, weight="cos", wvar=lag, epsabs=ea, epsrel=1e-13, limit=200)[0]
              if eps < 1.0 else 0.0)
        v2 = _quad(h, 1.0, np.inf, weight="cos", wvar=lag, epsabs=ea, limlst=400)[0]
    msgs = tuple(str(w.message) for w in caught if issubclass(w.category, integrate.IntegrationWarning))
    for w in caught:                                                  # anything else goes back to the caller
        if not issubclass(w.category, integrate.IntegrationWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if msgs:
        return float("nan"), "integration_warning", msgs
    return float(2.0 * K * (v0 + v1 + v2)), "ok", ()


def _cells(*arrays: np.ndarray) -> tuple[tuple[int, ...], list[np.ndarray]]:
    shape = np.broadcast_shapes(*(a.shape for a in arrays))
    return shape, [np.broadcast_to(a, shape).ravel() for a in arrays]


def fou_autocov(lag: Any, *, H: Any, nu: Any, alpha: Any, return_info: Any = False) -> Any:
    """Stationary fOU autocovariance Cov(X_{t+Δ}, X_t) by the spectral split quadrature of RF4 [R-exact].

    Every H ∈ (0, 1) (the closed form exists for H > ½ only, ERRATA RV-02); Δ = 0 returns ``fou_variance``; the
    lag is symmetric (|Δ|). R1 over (lag, H, ν, α). NaN cells give NaN with status ``"nan_input"``; an
    ``IntegrationWarning`` in a cell gives NaN with status ``"integration_warning"`` (no warning escapes; ERRATA
    RV-24). ``return_info=True`` returns (value, info) with ``info["status"]`` (a str, or an array of str of the
    output shape), ``"var"``, ``"n_integration_warnings"``, ``"integration_warning"`` (one tuple of messages per
    warned cell) and ``"integration_warning_cells"`` (their flat indices). Sources: spec §3.4 E10; catalog RV.C03;
    contract RF4, §7.1; ERRATA RV-02, RV-13, RV-14, RV-24.
    """
    return_info = _flag(return_info, "return_info")
    scalar = all_scalar(lag, H, nu, alpha)
    la = _kernel_arg(lag, "lag")
    Ha, na, aa = _fou_params(H, nu, alpha)
    shape, (lf, Hf, nf, af) = _cells(la, Ha, na, aa)
    out = np.empty(lf.size)
    status = np.empty(lf.size, dtype=object)
    warned: list[tuple[str, ...]] = []
    warned_cells: list[int] = []
    for i in range(lf.size):
        cell = (lf[i], Hf[i], nf[i], af[i])
        if any(math.isnan(c) for c in cell):
            out[i], status[i] = float("nan"), "nan_input"
            continue
        v, st, msgs = _spectral_cell(abs(float(lf[i])), float(Hf[i]), float(nf[i]), float(af[i]))
        out[i], status[i] = v, st
        if msgs:
            warned.append(msgs)
            warned_cells.append(i)
    value = to_output(out.reshape(shape), scalar, shape=shape)
    if not return_info:
        return value
    with np.errstate(invalid="ignore"):
        var = to_output(_var(Ha, na, aa), scalar, shape=shape)
    st_out: Any = str(status[0]) if scalar else _ro_status(status.reshape(shape))
    info = {"status": st_out, "var": var, "n_integration_warnings": len(warned_cells),
            "integration_warning": warned, "integration_warning_cells": warned_cells,
            "epsabs_rel": E10_EPSABS_REL, "method": "spectral split quadrature (RF4)"}
    return value, info


def _ro_status(a: np.ndarray) -> np.ndarray:
    out = a.astype(str)
    out.setflags(write=False)
    return out


def m2_model(lag: Any, *, H: Any, nu: Any, alpha: Any, return_info: Any = False) -> Any:
    """Model second moment of increments m(2, Δ) = E(X_{t+Δ} − X_t)² = 2(Var − Cov(Δ)) of the stationary fOU
    [R-exact] (Fig 3.4; → ν²Δ^{2H} as α → 0, E8). R1; NaN / integration-warning cells as in ``fou_autocov``
    (whose info ``return_info=True`` returns). Sources: spec §3.4 E8, Fig 3.4; contract §7.1, §7.2 G16, G19.
    """
    return_info = _flag(return_info, "return_info")
    scalar = all_scalar(lag, H, nu, alpha)
    cov, info = fou_autocov(lag, H=H, nu=nu, alpha=alpha, return_info=True)
    var = info["var"]
    out = 2.0 * (np.asarray(var, dtype=float) - np.asarray(cov, dtype=float))
    shape = np.shape(cov)
    value = to_output(out, scalar, shape=None if scalar else shape)
    return (value, info) if return_info else value


# --------------------------------------------------------------------------------------------- #
# the corrected closed form (H > ½; cross-check)
# --------------------------------------------------------------------------------------------- #
def _closed_form_cell(lag: float, H: float, nu: float, alpha: float) -> tuple[float, tuple[str, ...]]:
    x = alpha * lag
    V = float(0.5 * nu * nu * math.gamma(2.0 * H + 1.0) * alpha ** (-2.0 * H))
    if x == 0.0:
        return V, ()
    s = 2.0 * H - 1.0
    pre = H * s * nu * nu / (2.0 * alpha ** (2.0 * H))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t1 = math.exp(-x) * math.gamma(s)
        # e^{-x} ∫_0^x e^u u^{s-1} du = ∫_0^x e^{-w} (x - w)^{s-1} dw (the singular end carried by the weight)
        if x <= 40.0:
            t2 = _quad(lambda w: math.exp(-w), 0.0, x, weight="alg", wvar=(0.0, s - 1.0), epsabs=0.0, epsrel=1e-13,
                       limit=400)[0]
        else:
            t2 = (_quad(lambda w: math.exp(-w) * (x - w) ** (s - 1.0), 0.0, 30.0, epsabs=0.0, epsrel=1e-13,
                        limit=400)[0]
                  + _quad(lambda w: math.exp(-w), 30.0, x, weight="alg", wvar=(0.0, s - 1.0), epsabs=0.0,
                          epsrel=1e-13, limit=400)[0])
        # e^{x} Γ(s, x)
        if x <= 600.0:
            t3 = math.exp(x) * math.gamma(s) * float(special.gammaincc(s, x))
        else:
            t3 = _quad(lambda v: math.exp(-v) * (x + v) ** (s - 1.0), 0.0, np.inf, epsabs=0.0, epsrel=1e-13,
                       limit=400)[0]
    msgs = tuple(str(w.message) for w in caught if issubclass(w.category, integrate.IntegrationWarning))
    for w in caught:
        if not issubclass(w.category, integrate.IntegrationWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    if msgs:
        return float("nan"), msgs
    return float(pre * (t1 + t2 + t3)), ()


def fou_autocov_closed_form(lag: Any, *, H: Any, nu: Any, alpha: Any, return_info: Any = False) -> Any:
    """The corrected E10 closed form (exponent u^{2H−2}; ERRATA RV-02), valid for H ∈ (½, 1) only [R-exact].

    Cov = pre·{e^{−x}Γ(2H−1) + e^{−x}∫_0^x e^u u^{2H−2}du + e^{x}∫_x^∞ e^{−u}u^{2H−2}du}, x = αΔ,
    pre = H(2H−1)ν²/(2α^{2H}); Δ = 0 gives Var. A cross-check of ``fou_autocov`` (H ≤ ½ raises naming H: the
    integral diverges at u = 0). R1; NaN cells propagate; an ``IntegrationWarning`` gives NaN (``return_info=True``
    returns (value, info) with ``"status"`` and the messages). Sources: spec §3.4 E10; ERRATA RV-02; contract §7.1.
    """
    return_info = _flag(return_info, "return_info")
    scalar = all_scalar(lag, H, nu, alpha)
    la = _kernel_arg(lag, "lag")
    Ha, na, aa = _fou_params(H, nu, alpha)
    with np.errstate(invalid="ignore"):
        _check_cells(Ha, "H", ~np.isnan(Ha) & (Ha <= 0.5),
                     "in (1/2, 1) for the closed form (it diverges at u = 0 for H <= 1/2; ERRATA RV-02) - use "
                     "fou_autocov (spectral, every H)")
    shape, (lf, Hf, nf, af) = _cells(la, Ha, na, aa)
    out = np.empty(lf.size)
    status = np.empty(lf.size, dtype=object)
    warned: list[tuple[str, ...]] = []
    for i in range(lf.size):
        cell = (lf[i], Hf[i], nf[i], af[i])
        if any(math.isnan(c) for c in cell):
            out[i], status[i] = float("nan"), "nan_input"
            continue
        v, msgs = _closed_form_cell(abs(float(lf[i])), float(Hf[i]), float(nf[i]), float(af[i]))
        out[i], status[i] = v, ("integration_warning" if msgs else "ok")
        if msgs:
            warned.append(msgs)
    value = to_output(out.reshape(shape), scalar, shape=shape)
    if not return_info:
        return value
    st_out: Any = str(status[0]) if scalar else _ro_status(status.reshape(shape))
    return value, {"status": st_out, "integration_warning": warned, "n_integration_warnings": len(warned),
                   "method": "corrected closed form (RV-02), H > 1/2"}

