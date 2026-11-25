"""Merton jump bias of the model-free variance strip vs expected quadratic variation (catalog VS.C12).

Purpose
    The log-contract identity behind the variance-swap strip assumes continuous paths. Under Merton
    (1976) jumps the model-free strip prices E^Q[−(2/T)ln(S_T/F)] instead of E^Q[QV]/T, and the
    difference is the jump bias (SPEC_variance_swaps §3.8; ERRATA VS-09). ``jump_bias`` reports the
    strip, the expected QV and their gap in closed form, the third- and fourth-order expansions, and
    optionally a numerical strip on Merton prices (``strikes``) and a simulated realized variance on
    Merton Q paths (``n_paths``). Tag: [X] (jump-bias diagnostic).

API
    jump_bias(sigma, lam, mu_j, delta, T, *, r=0.0, q=0.0, S=None, strikes=None, n_steps=None,
              n_paths=None, seed=DEFAULT_SEED) -> JumpBias

Equations (log jump size Y ~ N(μ_J, δ²), intensity λ; m = E[e^Y] = e^{μ_J + δ²/2})
    strip_variance  = σ² + 2λ(m − 1 − μ_J)                     (the Q log contract per year)
    qv_variance     = E^Q[QV]/T = σ² + λ(μ_J² + δ²)
    bias            = strip − qv = 2λE[e^Y − 1 − Y − Y²/2] = λ[2(m − 1 − μ_J) − μ_J² − δ²]
    bias_order3     = λE[Y³]/3,                E[Y³] = μ_J³ + 3μ_Jδ²
    bias_order34    = bias_order3 + λE[Y⁴]/12, E[Y⁴] = μ_J⁴ + 6μ_J²δ² + 3δ⁴
    The leading sign follows E[Y³]: negative jumps bias the strip LOW, positive jumps HIGH; symmetric
    jumps (μ_J = 0) bias it HIGH at fourth order. Every analytic field is independent of S, r, q and
    T (VS-09). Evaluation without cancellation (the bias is O(Y³) while its naive terms are O(Y)):
    with u = μ_J + δ²/2 and R3(u) = e^u − 1 − u − u²/2 (Taylor series for |u| < ½, else expm1),
        m − 1 − μ_J = δ²/2 + u²/2 + R3(u),   bias = λ[μ_Jδ² + δ⁴/4 + 2R3(u)].
    Numerical strip (``strikes`` given; [M] glue): ``dlab.models.merton.price`` calls AND puts priced
    directly at the strikes (lam, mu_j, delta explicit; no parity puts, ERRATA VS-10) and
    ``dlab.measures.mfiv_from_prices`` (wing "none", the CBOE strip) with the exogenous
        F = S e^{(r−q)T},  DF = e^{−rT}.
    It converges to strip_variance as the grid widens and refines (truncation biases it low, coarse
    spacing high, O(ΔK²); ERRATA VS-14); on K = arange(2, 600, .05) it is 0.051991260 vs the analytic
    0.051991177 (ERRATA VS-09 §0.4 clarification: the catalog's strips are grid-dependent). The
    strikes must bracket F (ValueError naming ``strikes``).
    Simulated realized variance (``n_paths`` given): ``dlab.models.paths.path_expectation`` of
    Σx_k²/T, x_k = ln(S_{k+1}/S_k), on ``n_steps`` equal steps of Merton paths with μ = r − q
    (labelled "Q-model:merton", exact grid scheme), against the exact discrete target
        discrete_target = σ² + λ(μ_J² + δ²) + c²Δt,  c = μ − σ²/2 − λ(m − 1 − μ_J),  Δt = T/n_steps
    (E[x] = cΔt, Var x = (σ² + λE[Y²])Δt). This is E^Q[QV]/T plus an O(Δt) drift term, not the strip:
    the jump bias is visible as discrete_target − strip_variance. The realized-variance estimator is
    heavy-tailed under jumps: use n_paths >= 1e5 for a tight standard error.

Units
    Every variance field is decimal variance per year (no contract units here; var pts conversion
    lives in ``varswaps.conventions``). sigma, delta, mu_j: decimals (per √year for sigma); lam: jumps
    per year; T: years; S, strikes: currency.

Measure
    "Q-model:merton" (the strip and E^Q[QV] are Merton risk-neutral quantities; contract V15). The
    numerical strip is the model-free estimator applied to Merton Q prices, hence a Merton Q number;
    the simulation runs on Q-model:merton paths (μ = r − q, r and q recorded).

Randomness (R3)
    ``seed`` is used only with ``n_paths``: default ``DEFAULT_SEED`` (0); ``None`` draws and records
    entropy in ``diagnostics["seed"]`` (``seed_drawn``), which replays the run; a Generator is used
    as given. One ``make_rng(seed)`` generator feeds ``path_expectation`` (its V3 streams).

Sources: Phase 5 interface contract §5.1, §5.2, §0.3 V3, V15; SPEC_variance_swaps §3.8, §8 Phase 3;
    catalog VS.C12; ERRATA VS-09 (and its Phase 5 clarification: the catalog's numerical strips are
    grid-dependent), VS-10 (puts priced directly), VS-14 (signed strip errors).

Limitations
    * Merton log-normal jumps only (no Kou, no stochastic volatility); constant parameters.
    * The numerical strip inherits ``merton.price``'s numerics: when the Poisson series cannot be
      evaluated (window above its term cap) the prices are NaN and the strip is NaN with
      ``diagnostics["numerical_strip_status"] = "nan_in_strip"`` and a reason (never a number).
    * The simulation holds no paths in memory beyond one batch, but costs about 0.8 s per 1e5 × 126
      path cells; it estimates E^Q[Σx²]/T, which differs from the strip by the jump bias plus the
      O(Δt) term c²Δt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.arrays import _short
from .._util.rng import DEFAULT_SEED, make_rng
from .conventions import _freeze

__all__ = ["JumpBias", "jump_bias", "JUMP_BIAS_MEASURE"]

#: label of every JumpBias (contract V15)
JUMP_BIAS_MEASURE = "Q-model:merton"
_SERIES_CUTOFF = 0.5          # |u| below this: Taylor series for R3(u)
_SERIES_TERMS = 30            # u^k/k! up to k = 32: below 1e-40 relative for |u| < 1/2
_MIN_STRIKES = 5              # the MFIV strip needs at least this many strikes
_PATH_ENGINE = "dlab.models.paths.path_expectation (simulate_paths streams, contract V3)"
_STRIP_ENGINE = ("dlab.models.merton.price (calls and puts priced directly) + "
                 "dlab.measures.mfiv_from_prices (wing 'none')")


@dataclass(frozen=True, kw_only=True, eq=False)
class JumpBias:
    """Strip vs expected QV under Merton jumps (decimal variance per year); see the module docstring."""

    strip_variance: float
    qv_variance: float
    bias: float
    bias_order3: float
    bias_order34: float
    numerical_strip: float
    simulated_rv: float
    simulated_rv_stderr: float
    discrete_target: float
    measure: str = JUMP_BIAS_MEASURE
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        if self.measure != JUMP_BIAS_MEASURE:
            raise ValueError(f"JumpBias.measure must be {JUMP_BIAS_MEASURE!r}, got {_short(self.measure)}")
        for name in ("strip_variance", "qv_variance", "bias", "bias_order3", "bias_order34",
                     "numerical_strip", "simulated_rv", "simulated_rv_stderr", "discrete_target"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _real(x: Any, name: str, *, lower: float | None = None, strict: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a real scalar (scalars only), got {_short(x)}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real scalar, got {_short(x)}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and ±inf are refused), got {v!r}")
    if lower is not None and (v < lower or (strict and v == lower)):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {lower:g}, got {v!r}")
    return v


def _count(x: Any, name: str, minimum: int = 1) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or int(x) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {_short(x)}")
    return int(x)


def _exp_remainder3(u: float) -> float:
    """R3(u) = e^u − 1 − u − u²/2 without cancellation."""
    if abs(u) < _SERIES_CUTOFF:
        term = u * u * u / 6.0
        total = term
        for k in range(4, 4 + _SERIES_TERMS):
            term *= u / k
            total += term
        return total
    return math.expm1(u) - u - 0.5 * u * u


def _strikes(x: Any) -> np.ndarray:
    try:
        k = np.asarray(x, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"strikes must be a 1-D array of strikes, got {_short(x)}") from None
    if k.ndim != 1 or k.size < _MIN_STRIKES or not np.all(np.isfinite(k)) or not np.all(k > 0.0) \
            or not np.all(np.diff(k) > 0.0):
        raise ValueError(f"strikes must be a strictly ascending 1-D array of >= {_MIN_STRIKES} finite "
                         f"strikes > 0, got {_short(x)}")
    return k


def _numerical_strip(sigma: float, lam: float, mu_j: float, delta: float, T: float, r: float, q: float,
                     S: float, K: np.ndarray, F: float) -> tuple[float, dict[str, Any]]:
    """MFIV (wing "none") on directly priced Merton calls and puts; (value, diagnostics)."""
    from .. import measures
    from ..models import merton

    kw = {"lam": lam, "mu_j": mu_j, "delta": delta}
    call = merton.price(S, K, T, r, sigma, q, "call", **kw)
    put = merton.price(S, K, T, r, sigma, q, "put", **kw)
    DF = math.exp(-r * T)
    res = measures.mfiv_from_prices(K, np.asarray(call.price, dtype=float),
                                    np.asarray(put.price, dtype=float), T=T, F=F, DF=DF)
    rd = res.diagnostics
    value = float(res.implied_variance)
    d: dict[str, Any] = {
        "numerical_strip_status": rd["status"], "numerical_strip_F": F, "numerical_strip_DF": DF,
        "numerical_strip_K0": float(res.K0), "numerical_strip_n_strikes": int(res.n_strikes),
        "numerical_strip_coverage": (float(res.coverage_lo), float(res.coverage_hi)),
        "numerical_strip_flags": tuple(rd["flags"]),
        "numerical_strip_truncation_estimate": float(res.truncation_estimate),
        "numerical_strip_discretization_estimate": float(res.discretization_estimate),
        "numerical_strip_method": _STRIP_ENGINE,
    }
    if not math.isfinite(value):
        why = [f"MFIV status {rd['status']!r}"]
        if rd.get("nan_reason"):
            why.append(str(rd["nan_reason"]))
        for leg, out in (("call", call), ("put", put)):
            err = (out.diagnostics or {}).get("error")
            if err:
                why.append(f"merton.price {leg}: {err}")
        d["numerical_strip_reason"] = "; ".join(why)
    return value, d


def _simulated_rv(sigma: float, lam: float, mu_j: float, delta: float, T: float, r: float, q: float,
                  S: float, n_steps: int, n_paths: int, rng: np.random.Generator
                  ) -> tuple[float, float, dict[str, Any]]:
    """E^Q[Σx²]/T on Merton Q paths (μ = r − q) by the streaming path engine."""
    from ..models.paths import path_expectation

    def payoff(batch):
        return np.sum(batch.log_returns() ** 2, axis=1) / T

    mu = r - q
    est = path_expectation(payoff, S, T, n_steps, n_paths, model="merton", mu=mu, sigma=sigma,
                           lam=lam, mu_j=mu_j, delta=delta, measure=JUMP_BIAS_MEASURE, r=r, q=q,
                           seed=rng)
    ed = est.diagnostics
    d: dict[str, Any] = {
        "simulation_measure": est.measure, "simulation_scheme": ed["scheme"], "simulation_mu": mu,
        "simulation_engine": _PATH_ENGINE, "simulation_n_samples": est.n_samples,
        "simulation_batch_size": ed["batch_size"], "simulation_n_batches": ed["n_batches"],
        "simulation_streams": ed["streams"],
        "simulation_n_nonfinite_samples": ed["n_nonfinite_samples"],
        "simulation_estimator": "mean over paths of sum_k ln(S_(k+1)/S_k)^2 / T",
    }
    if not math.isfinite(est.mean):
        d["simulation_reason"] = str(ed.get("stderr_reason", "non-finite simulated estimate"))
    return float(est.mean), float(est.stderr), d


def jump_bias(sigma, lam, mu_j, delta, T, *, r=0.0, q=0.0, S=None, strikes=None, n_steps=None,
              n_paths=None, seed=DEFAULT_SEED) -> JumpBias:
    """Merton jump bias of the model-free variance strip (decimal variance per year).

    ``sigma`` diffusive vol >= 0, ``lam`` jump intensity >= 0 per year, ``mu_j`` mean and ``delta``
    sd (>= 0) of the log jump, ``T`` > 0 years; ``r``, ``q`` continuous rates (the analytic bias is
    r-independent, VS-09). ``S`` (spot) is required when ``strikes`` or ``n_paths`` is given and
    unused otherwise (the analytic fields need no spot); a given ``S`` is always validated (finite
    > 0 scalar, ValueError naming ``S``) and recorded as a float in ``diagnostics["S"]``. ``strikes`` (>= 5, strictly ascending,
    bracketing F = S e^{(r−q)T}) adds the numerical strip on ``merton.price`` calls and puts;
    ``n_paths`` (>= 2, with ``n_steps``) adds the simulated E^Q[Σx²]/T on Merton Q paths (μ = r − q)
    and its discrete target; ``seed`` (R3) is used only then. Invalid input raises ValueError naming
    the argument. Label "Q-model:merton". See the module docstring for the equations.
    """
    sigma = _real(sigma, "sigma", lower=0.0)
    lam = _real(lam, "lam", lower=0.0)
    mu_j = _real(mu_j, "mu_j")
    delta = _real(delta, "delta", lower=0.0)
    T = _real(T, "T", lower=0.0, strict=True)
    r = _real(r, "r")
    q = _real(q, "q")
    want_strip = strikes is not None
    want_sim = n_paths is not None
    if S is not None:          # validated whenever given, even when unused (R2-VS-07c)
        S = _real(S, "S", lower=0.0, strict=True)
    F = None
    if want_strip or want_sim:
        if S is None:
            raise ValueError("S (spot) is required when strikes or n_paths is given (the analytic bias "
                             "is S-independent, so S has no default)")
        F = S * math.exp((r - q) * T)
    K = None
    if want_strip:
        K = _strikes(strikes)
        if not (K[0] <= F <= K[-1]):
            raise ValueError(f"strikes must bracket the forward F = S e^((r - q) T) = {F!r} "
                             f"(K[0] <= F <= K[-1]), got [{K[0]!r}, {K[-1]!r}]")
    if want_sim:
        n_paths = _count(n_paths, "n_paths", minimum=2)
        if n_steps is None:
            raise ValueError("n_steps is required when n_paths is given (the discrete target depends on Δt)")
    if n_steps is not None:
        n_steps = _count(n_steps, "n_steps")
    rng = seed_info = None
    if want_sim:
        rng, seed_info = make_rng(seed)    # validates ``seed`` before any pricing or simulation

    var_j = mu_j * mu_j + delta * delta
    u = mu_j + 0.5 * delta * delta
    r3 = _exp_remainder3(u)
    m_minus_1_minus_muj = 0.5 * delta * delta + 0.5 * u * u + r3
    strip = sigma * sigma + 2.0 * lam * m_minus_1_minus_muj
    qv = sigma * sigma + lam * var_j
    bias = lam * (mu_j * delta * delta + 0.25 * delta**4 + 2.0 * r3)
    ey3 = mu_j**3 + 3.0 * mu_j * delta * delta
    ey4 = mu_j**4 + 6.0 * mu_j * mu_j * delta * delta + 3.0 * delta**4
    order3 = lam * ey3 / 3.0
    order34 = order3 + lam * ey4 / 12.0

    diagnostics: dict[str, Any] = {
        "sigma": sigma, "lam": lam, "mu_j": mu_j, "delta": delta, "T": T, "r": r, "q": q, "S": S,
        "m": math.exp(u), "E_Y3": ey3, "E_Y4": ey4, "r_independent": True,
        "sign_rule": "leading sign follows E[Y^3]: negative jumps bias the strip LOW, positive HIGH; "
                     "symmetric jumps bias it HIGH at fourth order (ERRATA VS-09)",
        "n_steps": n_steps, "n_paths": n_paths,
        "seed": None if seed_info is None else seed_info["seed"],
        "seed_drawn": None if seed_info is None else seed_info["seed_drawn"],
    }
    numerical = math.nan
    if want_strip:
        numerical, d_strip = _numerical_strip(sigma, lam, mu_j, delta, T, r, q, S, K, F)
        diagnostics.update(d_strip)
        diagnostics["numerical_bias"] = numerical - qv
    else:
        diagnostics["numerical_strip_reason"] = "strikes not given"
    sim_rv = sim_se = target = math.nan
    if want_sim:
        dt = T / n_steps
        c = (r - q) - 0.5 * sigma * sigma - lam * m_minus_1_minus_muj
        target = qv + c * c * dt
        sim_rv, sim_se, d_sim = _simulated_rv(sigma, lam, mu_j, delta, T, r, q, S, n_steps, n_paths, rng)
        diagnostics.update(d_sim)
        diagnostics.update(
            dt=dt, discrete_drift_c=c,
            simulation_z=(sim_rv - target) / sim_se if (math.isfinite(sim_se) and sim_se > 0.0)
            else math.nan)
    else:
        diagnostics["simulation_reason"] = "n_paths not given"

    var_unit = "decimal variance per year"
    units = {
        "strip_variance": f"{var_unit}: σ² + 2λ(m − 1 − μ_J) (Merton Q model-free strip)",
        "qv_variance": f"{var_unit}: E^Q[QV]/T = σ² + λ(μ_J² + δ²)",
        "bias": f"{var_unit}: strip − qv = 2λE[e^Y − 1 − Y − Y²/2]",
        "bias_order3": f"{var_unit}: λE[Y³]/3",
        "bias_order34": f"{var_unit}: λE[Y³]/3 + λE[Y⁴]/12",
        "numerical_strip": f"{var_unit}: MFIV (CBOE strip, wing 'none') on Merton call and put prices "
                           "priced directly at the strikes, F = S e^((r−q)T), DF = e^(−rT) (NaN unless "
                           "strikes are given)",
        "simulated_rv": f"{var_unit}: Monte Carlo E^Q[Σx²]/T on Merton Q paths, μ = r − q (NaN unless "
                        "n_paths)",
        "simulated_rv_stderr": f"{var_unit}: standard error of simulated_rv (NaN unless n_paths)",
        "discrete_target": f"{var_unit}: σ² + λ(μ_J² + δ²) + c²Δt, c = μ − σ²/2 − λ(m − 1 − μ_J), "
                           "μ = r − q (NaN unless n_paths)",
    }
    return JumpBias(strip_variance=strip, qv_variance=qv, bias=bias, bias_order3=order3,
                    bias_order34=order34, numerical_strip=numerical, simulated_rv=sim_rv,
                    simulated_rv_stderr=sim_se, discrete_target=target, measure=JUMP_BIAS_MEASURE,
                    units=units, diagnostics=diagnostics)
