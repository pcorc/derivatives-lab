"""Path engine: exact GBM, ABM and Merton (1976) paths with an explicit drift, Brownian-bridge barrier
monitoring, batched streaming estimates and a knock-out call by Monte Carlo [M].

Purpose
    One seeded, batch-invariant path generator for the Phase 5 simulations (variance-swap hedging and
    log-contract studies, the jump-bias simulation, the Merton (1973) barrier harness, the bounds
    battery's MC checks) and for later phases (ABM consumers in P8). ``simulate_paths`` returns the
    whole path array; ``path_expectation`` streams a payoff over batches without storing the paths;
    ``knock_out_call_mc`` prices a barrier call under Q with continuous (bridge) or discrete
    monitoring. Every path model takes the drift ``mu`` explicitly (no default: conventions §7).

Models (exact transitions on the grid; dt = T / n_steps, t_k = k dt; Z, Z' iid N(0, 1))
    gbm     ln S_{k+1} = ln S_k + (mu - sigma^2/2) dt + sigma sqrt(dt) Z_k          scheme exact_log_euler
            (the arithmetic of ``dlab.data.synthetic.gbm_paths``: equal draws give equal paths)
            E[S_t] = S0 e^{mu t};  Var ln S_t = sigma^2 t;  E[sum x_k^2]/T = sigma^2 + (mu - sigma^2/2)^2 dt
    abm     X_{k+1} = X_k + mu dt + sigma sqrt(dt) Z_k                             scheme exact_abm
            X_T ~ N(X0 + mu T, sigma^2 T); touch probability of an up barrier c > X0:
            P = 1 - N((c - X0 - mu T)/(sigma sqrt T)) + e^{2 mu (c - X0)/sigma^2} N((-(c - X0) - mu T)/(sigma sqrt T))
    merton  ln S_{k+1} = ln S_k + (mu - sigma^2/2 - lam (m - 1)) dt + sigma sqrt(dt) Z_k
                         + P_k mu_J + sqrt(P_k) delta Z'_k,  P_k ~ Poisson(lam dt),
            m = e^{mu_J + delta^2/2} (computed inline: this module imports nothing from ``merton``)
                                                                                 scheme exact_merton_grid
            E[S_t] = S0 e^{mu t};  Var ln S_T = sigma^2 T + lam T (mu_J^2 + delta^2);
            kappa_3 = lam T (mu_J^3 + 3 mu_J delta^2);
            E[sum x^2]/T = sigma^2 + lam (mu_J^2 + delta^2) + c^2 dt, c = mu - sigma^2/2 - lam (m - 1) + lam mu_J
    The sum of P_k iid N(mu_J, delta^2) jump sizes is drawn as P_k mu_J + sqrt(P_k) delta Z'_k.

Barrier monitoring (``BarrierSpec``; contract V4)
    H(t) = level e^{growth t} (gbm, merton: log-linear) or level + growth t (abm: linear). Per step,
    y_k = ln(S_k / H(t_k)) (down) or ln(H(t_k) / S_k) (up) for gbm/merton, X_k - H(t_k) (down) or
    H(t_k) - X_k (up) for abm. A grid point with y_k <= 0 is on the knocked side ("down": at or below
    the barrier; "up": at or above). Bridge crossing probability of step k:
        p_k = 1                                   if y_k <= 0 or y_{k+1} <= 0
        p_k = exp(-2 y_k y_{k+1} / (sigma^2 dt))  otherwise (p_k = 0 when sigma = 0)
    survival_weight = prod_k (1 - p_k) = exp(sum_k log1p(-p_k)), evaluated as
    exp(sum_k log(-expm1(-a_k))) with a_k = 2 y_k y_{k+1}/(sigma^2 dt), which keeps full relative
    accuracy when 1 - p_k is tiny; it is 0 when any p_k = 1. ``hit`` samples the crossing with one
    bridge uniform per step (U_k < p_k for some k). The weight is exact for any n_steps for gbm and
    abm because the barrier is (log-)linear in t and the bridge law does not depend on the drift.
    For merton paths the bridge ignores jump timing inside a step: allowed, ``approximate=True`` and
    flag ``bridge_approximate_with_jumps``, never exact. ``bridge=False`` monitors the grid dates
    t_0 ... t_n only (hit = any grid point on the knocked side; survival_weight = 1 - hit).

Random streams (contract V3; owner decision R3)
    ``rng, info = make_rng(seed)``, then exactly one ``pois_rng, jump_rng, bridge_rng = rng.spawn(3)``
    per call (spawning does not advance ``rng``). Diffusion normals come from ``rng`` in path order
    with ``standard_normal((b, n_steps))`` per batch, exactly as ``data.synthetic.gbm_paths`` draws
    them; under antithetic sampling ``standard_normal((b_pairs, n_steps))`` gives the members
    (path rows 0 ... n/2 - 1) and their negation the partners (rows n/2 ... n - 1). Poisson counts,
    jump normals and bridge uniforms come from the child streams with shape (b, n_steps), or
    (b_pairs, 2, n_steps) under antithetic sampling (member j, then partner j + n/2). Every result
    is therefore independent of ``batch_size``. ``seed`` defaults to ``DEFAULT_SEED`` (0); ``None``
    draws and records entropy (``diagnostics["seed"]``, ``seed_drawn``), which replays the run; a
    ``numpy.random.Generator`` is used in place (recorded as ``"generator"``).

Batching and the streaming estimator (catalog MS.C08, MS.C10; SPEC_DERIVATIVES_LAB §6.3)
    Default batch rows = max(2, DEFAULT_BATCH_CELLS // (n_steps + 1)), rounded down to an even number
    under antithetic sampling (e.g. n_steps 1001: 2**22 // 1002 = 4185 -> 4184; n_steps 126 gives
    33026, already even), and capped at n_paths. ``simulate_paths`` allocates only the
    output at full size; every temporary is chunked. ``path_expectation`` evaluates
    ``payoff(batch)`` per batch (paths never all stored) and merges batch statistics (Chan et al.):
        n = n_a + n_b, d = m_b - m_a, m = m_a + d n_b / n, M2 = M2_a + M2_b + d^2 n_a n_b / n,
        SE = sqrt(M2 / (n - 1) / n).
    Under antithetic sampling the samples are the pair averages (f(member) + f(partner))/2 and
    SE = sd(pair averages)/sqrt(n_paths/2) (bug #5 stays fixed).

Units
    gbm/merton paths: currency per unit of underlying; abm paths: the caller's absolute units
    (sigma in units per sqrt(year)). T, dt, times: years (ACT/365F calendar years unless the caller
    states otherwise). mu: annualized continuous drift (decimal per year; abm: units per year).
    sigma: decimal per sqrt(year) (abm: units per sqrt(year)). lam: jumps per year; mu_j, delta:
    decimal log-jump mean and sd. Every result carries a ``units`` mapping.

Measure labels (contract §0.5, V2)
    ``SimulatedPaths``, ``BarrierPaths`` and ``PathEstimate`` carry the caller's ``measure``
    (default ``"P"``: a physical drift was given). ``"Q"`` or ``"Q-model:<id>"`` needs the
    keyword-only ``r`` and ``q`` and |mu - (r - q)| <= 1e-15 max(1, |r - q|) (for abm also r = q,
    so mu = 0: review R1-PM-05, see Limitations); with a P label
    (``"P"``, ``"P-forecast:<model>"``) ``r`` / ``q`` are optional and only recorded. ``"traded"``
    (an observed quote) and ``"Q-model-free"`` are not labels of simulated model paths and raise.
    ``knock_out_call_mc`` sets mu = r - q itself: ``"Q"``, model_id
    ``paths:knock_out_call:<bridge|discrete>:<weighted|sampled>``.

Input policy (contract §2)
    ValueError naming the argument for: S0 <= 0 (gbm/merton) or non-finite; T <= 0; sigma < 0;
    lam < 0; delta < 0; NaN or +/-inf in any parameter; array parameters (scalars only, even a
    one-element array; 0-d arrays and numpy scalars are scalars); n_steps / n_paths not an integer
    >= 1 (floats, bools and strings included); odd n_paths with antithetic sampling; ``mu=None``;
    Merton parameters missing for "merton" or given for another model; unknown model / side /
    estimator; an invalid measure or a Q label without r, q or with mu != r - q (abm: or r != q);
    batch_size not an integer >= 1 (or odd under antithetic sampling); barrier level <= 0 for
    gbm/merton; a barrier that is not a ``BarrierSpec``; a payoff that is not callable or does not
    return one value per path; discount not finite and > 0. A NaN payoff value is not refused: it makes the estimate NaN
    (``diagnostics["n_nonfinite_samples"]``), never a plausible number.

Tag [M] (path engine; contract §0.5). Engine home ``dlab.models.paths`` rather than ``monte_carlo.py``
(contract V1: the legacy module's argument heads, its Asian stream and the merton/heston imports
of its helpers stay untouched; nothing re-exports this module from ``monte_carlo``).

Sources: SPEC_DERIVATIVES_LAB §3.3 (path generation, antithetic pair SE), §3.6 (Merton path
    simulation), §6.3 (batching, streaming variance), §6.6 (Merton simulator in the path engine);
    IMPLEMENTATION_PLAN §2.2, §4 Phase 5 bullet 1, §5.3; catalog MS.C08, MS.C10, MS.C18, VS.C09,
    VS.C10, VS.C12, ME.C16 (barrier MC harness), BA.C12 (exact ABM path mode and bridge, engine
    part); ERRATA MS-04 (series target, never the tutorial's 14.60), MS-05 (delta-hedge control
    variate: deferred to P7), MS-10 (MC Greeks by CRN bumps h_S ~ 1e-2 S with a fixed seed),
    MS-17 (delta -> 0 is a Poisson mixture, not BS), VS-06 and VS-15 (explicit P drift; the VS-15
    "default mu = r - q" is overridden by the explicit-drift rule: mu is required, contract V2),
    ME-03 (exact bridge crossing for a log-linear barrier), ME-21 (independent seeds and a
    Bonferroni z in MC acceptance); docs/conventions.md §5, §7; owner decision R3; Phase 5 contract
    §0.3 V1-V4, §2.

Limitations
    * Merton paths with a barrier: the bridge weight is an approximation (jumps inside a step are
      not monitored); refine the grid or treat it as a diagnostic.
    * No control variates (MS-05, MS.C09 -> P7), no LSM, no stochastic volatility paths here (the
      Heston and legacy Merton simulators stay in their modules, V1).
    * MC Greeks: none built in. Use ``dlab.greeks.numerical.numerical_greeks`` with a callable
      wrapper (``lambda S, K, T, r, sigma, q, right, **kw: knock_out_call_mc(S, K, T, r, sigma, q,
      H=..., n_steps=..., n_paths=..., seed=<fixed int>)``), common random numbers (a fixed seed)
      and a spot bump of about 1e-2 S (ERRATA MS-10).
    * ``knock_out_call_mc`` is GBM, call only, a single barrier without rebate. The ABM path mode is
      an engine only: Bachelier pricing and first-passage consumers are P8.
    * ``times = dt * arange(n_steps + 1)``, so ``times[-1]`` can differ from T by one rounding.
    * A Q label on ABM paths needs r = q and mu = 0 (ValueError naming mu otherwise; review
      R1-PM-05): risk-neutral arithmetic dynamics dX = (r - q) X dt + sigma dW have a
      state-dependent drift, so no constant drift in units per year is risk-neutral unless r = q
      (a forward or futures price: pass q = r). Other ABM drifts take a P label.
    * Memory: ``simulate_paths`` stores (n_paths, n_steps + 1) floats (1e5 x 252: 202 MB), plus
      chunked temporaries; use ``path_expectation`` for large runs.
    * float64 range: a log path beyond about +/-700 (extreme sigma^2 T or mu T) overflows or
      underflows the price; numpy warns (nothing is clipped silently).
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.rng import DEFAULT_SEED, make_rng
from ..core.result import PricingResult, validate_measure

__all__ = [
    "PATH_MODELS", "BARRIER_SIDES", "DEFAULT_BATCH_CELLS", "ESTIMATORS", "STREAMS",
    "BarrierSpec", "BarrierPaths", "SimulatedPaths", "PathEstimate",
    "simulate_paths", "path_expectation", "knock_out_call_mc",
]

#: path models of ``simulate_paths``
PATH_MODELS: tuple[str, ...] = ("gbm", "abm", "merton")
#: barrier sides: "down" knocks at or below H(t), "up" at or above
BARRIER_SIDES: tuple[str, ...] = ("down", "up")
#: default batch = max(2, DEFAULT_BATCH_CELLS // (n_steps + 1)) paths (even under antithetic sampling)
DEFAULT_BATCH_CELLS: int = 2**22
#: knock_out_call_mc estimators: survival weight or 1 - sampled hit
ESTIMATORS: tuple[str, ...] = ("weighted", "sampled")
#: the four random streams (contract V3), as recorded in ``diagnostics["streams"]``
STREAMS: tuple[str, ...] = ("root:diffusion", "spawn0:poisson", "spawn1:jump_normal",
                            "spawn2:bridge_uniform")

_SCHEMES: Mapping[str, str] = MappingProxyType(
    {"gbm": "exact_log_euler", "abm": "exact_abm", "merton": "exact_merton_grid"})
_FLAG_BRIDGE_JUMPS = "bridge_approximate_with_jumps"
_NOT_PATH_LABELS = ("traded", "Q-model-free")
_Q_DRIFT_RTOL = 1e-15

_BARRIER_UNITS: Mapping[str, str] = MappingProxyType({
    "survival_weight": "probability (dimensionless, in [0, 1]) that the path did not touch the "
                       "barrier, given its grid points (bridge); 1 - hit under discrete monitoring",
    "hit": "bool: knocked (bridge: sampled with one bridge uniform per step, or a grid point on "
           "the knocked side; discrete: a grid point, t_0 included, on the knocked side)",
})


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 60 else text[:57] + "..."


def _real(x: Any, name: str, *, lower: float | None = None, strict: bool = False,
          why: str = "") -> float:
    """A finite real scalar (Python float). Arrays of any ndim >= 1, NaN, +/-inf, bools, strings and
    None raise ValueError naming ``name``."""
    if x is None:
        raise ValueError(f"{name} is required (a finite real scalar), got None")
    if isinstance(x, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a finite real scalar, got {_short(x)}")
    try:
        a = np.asarray(x)
    except Exception:                                  # pragma: no cover - exotic objects
        raise ValueError(f"{name} must be a finite real scalar, got {_short(x)}") from None
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar (the path engine takes scalars only, "
                         f"conventions §5), got an array of shape {a.shape}")
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite real scalar, got {_short(x)}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +/-inf are refused for simulation "
                         f"inputs), got {v!r}")
    if lower is not None and (v < lower or (strict and v == lower)):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {lower:g}{why}, got {v!r}")
    return v


def _count(x: Any, name: str, minimum: int = 1) -> int:
    """An integer count >= minimum (Python or numpy integer; floats, bools, strings refused)."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or int(x) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {_short(x)}")
    return int(x)


def _flag(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {_short(x)}")
    return bool(x)


def _ro(a: Any, dtype: Any = np.float64) -> np.ndarray:
    """Read-only array; arrays this module builds (read-only, own data) are not copied."""
    arr = np.asarray(a, dtype=dtype)
    if arr.flags.writeable or not arr.flags.owndata:
        arr = np.array(arr, dtype=dtype, copy=True)
        arr.setflags(write=False)
    return arr


def _set(obj: Any, name: str, value: Any) -> None:
    object.__setattr__(obj, name, value)


# --------------------------------------------------------------------------------------------- #
# public types
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class BarrierSpec:
    """A single barrier (value type, ``eq=True``).

    ``level``: H(0), finite (> 0 for gbm/merton paths: checked by the simulation); ``side``:
    ``"down"`` (knocked when the path is at or below H(t)) or ``"up"`` (at or above); ``growth``:
    H(t) = level e^{growth t} for gbm/merton (log-linear), level + growth t for abm (linear);
    ``bridge``: True for Brownian-bridge continuous monitoring, False for the grid dates only.
    """

    level: float
    side: str
    growth: float = 0.0
    bridge: bool = True

    def __post_init__(self) -> None:
        _set(self, "level", _real(self.level, "barrier level"))
        if not (isinstance(self.side, str) and self.side in BARRIER_SIDES):
            raise ValueError(f"barrier side must be one of {BARRIER_SIDES}, got {_short(self.side)}")
        _set(self, "growth", _real(self.growth, "barrier growth"))
        _set(self, "bridge", _flag(self.bridge, "barrier bridge"))


@dataclass(frozen=True, kw_only=True, eq=False)
class BarrierPaths:
    """Per-path barrier outcome of a simulation (arrays read-only, shape (n_paths,)).

    ``survival_weight``: bridge: prod_k (1 - p_k) (0 if any grid point is on the knocked side);
    discrete: 1 - hit. ``hit``: bool; bridge: sampled with the bridge uniforms (U_k < p_k for some
    k, grid hits included); discrete: any grid point (t_0 included) on the knocked side.
    ``approximate``: True only for merton paths with the bridge. ``measure`` (the paths' label) and
    ``units`` are additions to the contract's four fields (defaults keep the four-field
    construction valid).
    """

    survival_weight: np.ndarray
    hit: np.ndarray
    spec: BarrierSpec
    approximate: bool
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _BARRIER_UNITS)

    def __post_init__(self) -> None:
        w = _ro(self.survival_weight)
        h = _ro(self.hit, dtype=bool)
        if w.ndim != 1 or h.shape != w.shape:
            raise ValueError(f"survival_weight and hit must be one-dimensional of equal length, got "
                             f"{w.shape} and {h.shape}")
        if not isinstance(self.spec, BarrierSpec):
            raise ValueError(f"spec must be a BarrierSpec, got {_short(self.spec)}")
        _set(self, "survival_weight", w)
        _set(self, "hit", h)
        _set(self, "approximate", _flag(self.approximate, "approximate"))
        _set(self, "measure", validate_measure(self.measure))
        _set(self, "units", MappingProxyType(dict(self.units)))


@dataclass(frozen=True, kw_only=True, eq=False)
class SimulatedPaths:
    """Simulated paths: ``paths[i, k]`` = S (or X for abm) at ``times[k]`` on path i (read-only).

    Duck-compatible with ``dlab.data.synthetic.GBMPaths`` and ``hedged_pnl_ledger`` (``paths``,
    ``times``, ``measure``, ``mu``, ``sigma``, ``dt``, ``diagnostics``). ``lam``, ``mu_j`` and
    ``delta`` are NaN unless ``model == "merton"``. Under antithetic sampling path i + n/2 is the
    partner of path i. ``diagnostics``: seed, seed_drawn, scheme, model, antithetic, batch_size,
    n_batches, streams, drift, flags, r, q (recorded; None if not given), barrier (spec fields or
    None); a batch handed to a ``path_expectation`` payoff also has batch_index and layout.
    """

    times: np.ndarray
    paths: np.ndarray
    model: str
    mu: float
    sigma: float
    dt: float
    lam: float
    mu_j: float
    delta: float
    measure: str
    barrier: BarrierPaths | None = None
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        if not (isinstance(self.model, str) and self.model in PATH_MODELS):
            raise ValueError(f"model must be one of {PATH_MODELS}, got {_short(self.model)}")
        times, paths = _ro(self.times), _ro(self.paths)
        if times.ndim != 1 or paths.ndim != 2 or paths.shape[1] != times.size:
            raise ValueError(f"paths must be (n_paths, n_steps + 1) and times (n_steps + 1,), got "
                             f"{paths.shape} and {times.shape}")
        _set(self, "times", times)
        _set(self, "paths", paths)
        for name in ("mu", "sigma", "dt", "lam", "mu_j", "delta"):
            _set(self, name, float(getattr(self, name)))
        _set(self, "measure", validate_measure(self.measure))
        if self.barrier is not None:
            if not isinstance(self.barrier, BarrierPaths):
                raise ValueError(f"barrier must be a BarrierPaths or None, got {_short(self.barrier)}")
            if self.barrier.survival_weight.shape != (paths.shape[0],):
                raise ValueError("barrier arrays must have one entry per path")
        _set(self, "units", MappingProxyType(dict(self.units)))
        _set(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))

    def log_returns(self) -> np.ndarray:
        """Per-step decimal log returns ln(S_{k+1}/S_k), shape (n_paths, n_steps); gbm/merton only."""
        if self.model == "abm":
            raise ValueError("log_returns() needs price paths (gbm/merton); model 'abm' paths are "
                             "levels in absolute units: use increments()")
        return np.diff(np.log(self.paths), axis=1)

    def increments(self) -> np.ndarray:
        """Per-step increments paths[:, k + 1] - paths[:, k], shape (n_paths, n_steps)."""
        return np.diff(self.paths, axis=1)

    def running_max(self) -> np.ndarray:
        """Discrete running maximum over the grid points (no bridge), shape (n_paths, n_steps + 1)."""
        return np.maximum.accumulate(self.paths, axis=1)

    def running_min(self) -> np.ndarray:
        """Discrete running minimum over the grid points (no bridge), shape (n_paths, n_steps + 1)."""
        return np.minimum.accumulate(self.paths, axis=1)

    def as_price_series(self, i: int, *, start: Any, step: Any) -> Any:
        """Path ``i`` as a ``dlab.data.schemas.PriceSeries`` dated ``start + k * step`` (numpy
        datetime64 / positive timedelta64; the calendar spacing is the caller's statement); the
        series carries this object's measure. gbm/merton only (prices must be > 0)."""
        if self.model == "abm":
            raise ValueError("as_price_series() needs price paths (gbm/merton); model 'abm' paths "
                             "are levels in absolute units")
        n = self.paths.shape[0]
        if isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) or not -n <= i < n:
            raise ValueError(f"i must be an integer path index in [-{n}, {n}), got {_short(i)}")
        from ..data.schemas import PriceSeries

        start64 = np.datetime64(start)
        if np.isnat(start64):
            raise ValueError("start must be a valid datetime64")
        if not isinstance(step, np.timedelta64) or step <= np.timedelta64(0, "us"):
            raise ValueError("step must be a positive numpy.timedelta64")
        dates = start64 + step * np.arange(self.times.size)
        return PriceSeries(dates, self.paths[int(i)], name=f"{self.model}[{int(i)}]",
                           measure=self.measure)


@dataclass(frozen=True, kw_only=True, eq=False)
class PathEstimate:
    """Streaming Monte Carlo estimate of E[discount * payoff] (Python floats / ints).

    ``n_samples`` = n_paths, or the number of antithetic pairs; ``stderr`` = sd(samples)/sqrt
    (n_samples) (NaN with ``diagnostics["stderr_reason"]`` when n_samples < 2).
    """

    mean: float
    stderr: float
    n_paths: int
    n_samples: int
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        _set(self, "mean", float(self.mean))
        _set(self, "stderr", float(self.stderr))
        _set(self, "n_paths", int(self.n_paths))
        _set(self, "n_samples", int(self.n_samples))
        _set(self, "measure", validate_measure(self.measure))
        _set(self, "units", MappingProxyType(dict(self.units)))
        _set(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


# --------------------------------------------------------------------------------------------- #
# plan: validated inputs of one simulation
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class _Plan:
    model: str
    S0: float
    T: float
    n_steps: int
    n_paths: int
    dt: float
    mu: float
    sigma: float
    lam: float
    mu_j: float
    delta: float
    barrier: BarrierSpec | None
    antithetic: bool
    measure: str
    r: float | None
    q: float | None
    batch: int                     # rows per batch (even under antithetic sampling)
    times: np.ndarray

    @property
    def per(self) -> int:          # sampling units per batch (pairs under antithetic sampling)
        return self.batch // 2 if self.antithetic else self.batch

    @property
    def units_total(self) -> int:
        return self.n_paths // 2 if self.antithetic else self.n_paths

    @property
    def n_batches(self) -> int:
        return -(-self.units_total // self.per)

    @property
    def approximate(self) -> bool:
        return self.model == "merton" and self.barrier is not None and self.barrier.bridge

    @property
    def flags(self) -> tuple[str, ...]:
        return (_FLAG_BRIDGE_JUMPS,) if self.approximate else ()


def _plan(S0: Any, T: Any, n_steps: Any, n_paths: Any, *, model: Any, mu: Any, sigma: Any,
          lam: Any, mu_j: Any, delta: Any, barrier: Any, antithetic: Any, measure: Any, r: Any,
          q: Any, batch_size: Any) -> _Plan:
    if not (isinstance(model, str) and model in PATH_MODELS):
        raise ValueError(f"model must be one of {PATH_MODELS}, got {_short(model)}")
    if model == "abm":
        S0 = _real(S0, "S0")
    else:
        S0 = _real(S0, "S0", lower=0.0, strict=True, why=f" for model {model!r} (a price path)")
    T = _real(T, "T", lower=0.0, strict=True)
    n_steps = _count(n_steps, "n_steps")
    n_paths = _count(n_paths, "n_paths")
    if mu is None:
        raise ValueError("mu (the drift) is required: there is no default drift (conventions §7; "
                         "pass mu = r - q with a Q label for risk-neutral paths)")
    mu = _real(mu, "mu")
    sigma = _real(sigma, "sigma", lower=0.0)
    jump = {"lam": lam, "mu_j": mu_j, "delta": delta}
    if model == "merton":
        for name, v in jump.items():
            if v is None:
                raise ValueError(f"{name} is required for model 'merton' (always pass lam, mu_j "
                                 "and delta)")
        lam = _real(lam, "lam", lower=0.0)
        mu_j = _real(mu_j, "mu_j")
        delta = _real(delta, "delta", lower=0.0)
    else:
        for name, v in jump.items():
            if v is not None:
                raise ValueError(f"{name} is a Merton jump parameter; it must be None for model "
                                 f"{model!r}, got {_short(v)}")
        lam = mu_j = delta = math.nan
    antithetic = _flag(antithetic, "antithetic")
    if antithetic and n_paths % 2:
        raise ValueError(f"n_paths must be even with antithetic=True (path i + n/2 is the partner "
                         f"of path i), got {n_paths}")
    if barrier is not None:
        if not isinstance(barrier, BarrierSpec):
            raise ValueError(f"barrier must be a BarrierSpec or None, got {_short(barrier)}")
        if model != "abm" and not barrier.level > 0.0:
            raise ValueError(f"barrier level must be > 0 for model {model!r} (a log barrier), got "
                             f"{barrier.level!r}")
    label = validate_measure(measure)
    if label in _NOT_PATH_LABELS:
        raise ValueError(f"measure {label!r} is not a label of simulated model paths: use 'P', "
                         "'P-forecast:<model>', 'Q' or 'Q-model:<id>'")
    r = None if r is None else _real(r, "r")
    q = None if q is None else _real(q, "q")
    if label.startswith("Q"):
        if r is None:
            raise ValueError(f"r is required with measure {label!r} (risk-neutral paths need mu = "
                             "r - q; contract V2)")
        if q is None:
            raise ValueError(f"q is required with measure {label!r} (risk-neutral paths need mu = "
                             "r - q; contract V2)")
        b = r - q
        if model == "abm" and abs(b) > _Q_DRIFT_RTOL * max(1.0, abs(r), abs(q)):
            # review R1-PM-05: risk-neutral arithmetic dynamics dX = (r - q) X dt + sigma dW have a
            # state-dependent drift, so a constant mu (units per year) is never r - q (a rate)
            raise ValueError(f"mu: a constant ABM drift is risk-neutral under measure {label!r} "
                             f"only when r = q (then mu = 0: a forward or futures price, pass "
                             f"q = r); got r = {r!r}, q = {q!r}. Use a P label for an arithmetic "
                             "path with an explicit drift")
        if abs(mu - b) > _Q_DRIFT_RTOL * max(1.0, abs(b)):
            raise ValueError(f"mu = {mu!r} must equal r - q = {b!r} under measure {label!r} "
                             f"(|mu - (r - q)| <= 1e-15 max(1, |r - q|))")
    if batch_size is None:
        batch = max(2, DEFAULT_BATCH_CELLS // (n_steps + 1))
        if antithetic:
            batch -= batch % 2
    else:
        batch = _count(batch_size, "batch_size")
        if antithetic and batch % 2:
            raise ValueError(f"batch_size must be even with antithetic=True (whole pairs per "
                             f"batch), got {batch}")
    batch = min(batch, n_paths)
    dt = T / n_steps
    times = dt * np.arange(n_steps + 1)
    times.setflags(write=False)
    return _Plan(model, S0, T, n_steps, n_paths, dt, mu, sigma, lam, mu_j, delta, barrier,
                 antithetic, label, r, q, batch, times)


def _streams(seed: Any) -> tuple[tuple[np.random.Generator, ...], dict[str, Any]]:
    rng, info = make_rng(seed)
    try:
        pois_rng, jump_rng, bridge_rng = rng.spawn(3)
    except (TypeError, ValueError, AttributeError):
        raise ValueError("seed: the Generator cannot spawn child streams (it needs a SeedSequence; "
                         "build it with numpy.random.default_rng)") from None
    return (rng, pois_rng, jump_rng, bridge_rng), info


def _blocks(plan: _Plan) -> Iterator[tuple[int, int]]:
    """(start, stop) in sampling units (pairs under antithetic sampling), in path order."""
    for start in range(0, plan.units_total, plan.per):
        yield start, min(plan.units_total, start + plan.per)


# --------------------------------------------------------------------------------------------- #
# one batch
# --------------------------------------------------------------------------------------------- #
def _pairs_to_rows(a: np.ndarray) -> np.ndarray:
    """(b_pairs, 2, n) member/partner draws -> (2 b_pairs, n) rows [members; partners]."""
    return np.concatenate([a[:, 0, :], a[:, 1, :]], axis=0)


def _draw_block(plan: _Plan, rngs: tuple[np.random.Generator, ...], n_units: int
                ) -> tuple[tuple[np.ndarray, np.ndarray], np.ndarray | None]:
    """((path values, x), bridge uniforms or None) for one batch: values (rows, n_steps + 1);
    x the log-relative path ln(S/S0) (gbm/merton) or X - X0 (abm), x[:, 0] = 0; uniforms
    (rows, n_steps). Rows are [members; partners] under antithetic sampling. Draw order: V3."""
    rng, pois_rng, jump_rng, bridge_rng = rngs
    n = plan.n_steps
    mu, sigma, dt = plan.mu, plan.sigma, plan.dt
    z = rng.standard_normal((n_units, n))
    if plan.antithetic:
        z = np.concatenate([z, -z], axis=0)
        side_shape: tuple[int, ...] = (n_units, 2, n)
    else:
        side_shape = (n_units, n)
    if plan.model == "gbm":
        incr = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    elif plan.model == "abm":
        incr = mu * dt + sigma * np.sqrt(dt) * z
    else:
        lam, mu_j, delta = plan.lam, plan.mu_j, plan.delta
        m = math.exp(mu_j + 0.5 * delta**2)
        counts = pois_rng.poisson(lam * dt, size=side_shape)
        zj = jump_rng.standard_normal(side_shape)
        if plan.antithetic:
            counts, zj = _pairs_to_rows(counts), _pairs_to_rows(zj)
        incr = (mu - 0.5 * sigma**2 - lam * (m - 1.0)) * dt + sigma * np.sqrt(dt) * z
        # jump sums P mu_J + sqrt(P) delta Z' only where P > 0 (all draws are still made with the
        # V3 shapes, so streams and batch invariance are unchanged; lam dt is usually << 1)
        jumped = np.nonzero(counts)
        if jumped[0].size:
            cj = counts[jumped]
            incr[jumped] += cj * mu_j + np.sqrt(cj) * delta * zj[jumped]
        del counts, zj
    del z
    x = np.empty((incr.shape[0], n + 1))
    x[:, 0] = 0.0
    np.cumsum(incr, axis=1, out=x[:, 1:])
    del incr
    if plan.model == "abm":
        vals = plan.S0 + x
    else:
        vals = plan.S0 * np.exp(x)
    uniforms = None
    if plan.barrier is not None and plan.barrier.bridge:
        uniforms = bridge_rng.random(side_shape)
        if plan.antithetic:
            uniforms = _pairs_to_rows(uniforms)
    return (vals, x), uniforms


def _barrier_block(plan: _Plan, vals: np.ndarray, x: np.ndarray,
                   uniforms: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """(survival_weight, hit) of one batch (see the module docstring)."""
    spec = plan.barrier
    t = plan.times
    if plan.model == "abm":
        y = vals - (spec.level + spec.growth * t)
    else:                                              # ln(S/H(t)) from the log path, no exp/log
        y = (math.log(plan.S0 / spec.level) + x) - spec.growth * t
    if spec.side == "up":
        y = -y
    on = y <= 0.0
    grid_hit = on.any(axis=1)
    if not spec.bridge:
        return np.where(grid_hit, 0.0, 1.0), grid_hit
    step_knocked = on[:, :-1] | on[:, 1:]
    if plan.sigma > 0.0:
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            # a = inf (p = 0) when sigma^2 dt underflows: no crossing between positive ends
            a = 2.0 * y[:, :-1] * y[:, 1:] / (plan.sigma**2 * plan.dt)
            a[step_knocked] = 0.0                      # p = exp(-0) = 1 on a knocked step
            p = np.exp(-a)
            log_surv = np.zeros(a.shape)
            np.log(-np.expm1(-a), out=log_surv, where=a > 0.0)
        dead = np.any(~(a > 0.0), axis=1)              # a knocked step (or an underflowed product)
        weight = np.where(dead, 0.0, np.exp(log_surv.sum(axis=1)))
    else:                                              # no diffusion between grid points
        p = np.where(step_knocked, 1.0, 0.0)
        weight = np.where(grid_hit, 0.0, 1.0)
    hit = np.any(uniforms < p, axis=1)
    return weight, hit


def _block(plan: _Plan, rngs: tuple[np.random.Generator, ...], n_units: int):
    (vals, x), uniforms = _draw_block(plan, rngs, n_units)
    if plan.barrier is None:
        return vals, None, None
    weight, hit = _barrier_block(plan, vals, x, uniforms)
    return vals, weight, hit


# --------------------------------------------------------------------------------------------- #
# result helpers
# --------------------------------------------------------------------------------------------- #
def _path_units(model: str) -> dict[str, str]:
    if model == "abm":
        level = "the caller's absolute units (X: ABM levels, may be <= 0)"
        mu = "drift in the caller's units per year (E[X_t] = X0 + mu t)"
        sig = "normal volatility in the caller's units per sqrt(year)"
    else:
        level = "currency per unit of underlying (price paths, > 0)"
        mu = "annualized continuous price drift, decimal per year (E[S_t] = S0 e^{mu t})"
        sig = "lognormal volatility, decimal per sqrt(year)"
    return {
        "times": "years from the simulation start (t_0 = 0; times = dt * arange(n_steps + 1))",
        "paths": level,
        "mu": mu,
        "sigma": sig,
        "dt": "years per step (T / n_steps)",
        "lam": "jump intensity, expected jumps per year (NaN unless model = 'merton')",
        "mu_j": "mean log jump size, decimal (NaN unless model = 'merton')",
        "delta": "standard deviation of the log jump size, decimal (NaN unless model = 'merton')",
        "barrier": "BarrierPaths or None: survival_weight (probability, dimensionless), hit (bool)",
    }


def _drift_text(plan: _Plan) -> str:
    if plan.measure.startswith("Q"):
        return "risk-neutral drift mu = r - q (checked, contract V2)"
    if plan.model == "abm":
        return "explicit drift mu (E[X_t] = X0 + mu t)"
    return "physical mu, explicit (E[S_t] = S0 exp(mu t))"


def _run_diagnostics(plan: _Plan, info: Mapping[str, Any]) -> dict[str, Any]:
    spec = plan.barrier
    return {
        "seed": info["seed"], "seed_drawn": info["seed_drawn"], "model": plan.model,
        "scheme": _SCHEMES[plan.model], "antithetic": plan.antithetic, "batch_size": plan.batch,
        "n_batches": plan.n_batches, "streams": STREAMS, "drift": _drift_text(plan),
        "flags": plan.flags, "r": plan.r, "q": plan.q,
        "barrier": None if spec is None else MappingProxyType(
            {"level": spec.level, "side": spec.side, "growth": spec.growth, "bridge": spec.bridge}),
    }


def _make_paths(plan: _Plan, vals: np.ndarray, weight: np.ndarray | None, hit: np.ndarray | None,
                diagnostics: Mapping[str, Any]) -> SimulatedPaths:
    vals.setflags(write=False)
    barrier = None
    if plan.barrier is not None:
        weight.setflags(write=False)
        hit.setflags(write=False)
        barrier = BarrierPaths(survival_weight=weight, hit=hit, spec=plan.barrier,
                               approximate=plan.approximate, measure=plan.measure)
    return SimulatedPaths(times=plan.times, paths=vals, model=plan.model, mu=plan.mu,
                          sigma=plan.sigma, dt=plan.dt, lam=plan.lam, mu_j=plan.mu_j,
                          delta=plan.delta, measure=plan.measure, barrier=barrier,
                          units=_path_units(plan.model), diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# public functions
# --------------------------------------------------------------------------------------------- #
def simulate_paths(S0: float, T: float, n_steps: int, n_paths: int, *, model: str = "gbm", mu: float,
                   sigma: float, lam: float | None = None, mu_j: float | None = None,
                   delta: float | None = None, barrier: BarrierSpec | None = None,
                   antithetic: bool = False, seed: Any = DEFAULT_SEED, measure: str = "P",
                   r: float | None = None, q: float | None = None,
                   batch_size: int | None = None) -> SimulatedPaths:
    """Simulate ``n_paths`` paths of ``model`` on ``n_steps`` equal steps over [0, T].

    Returns ``SimulatedPaths`` with ``paths`` (n_paths, n_steps + 1) (column 0 = S0, or X0 for abm)
    and ``times = dt * arange(n_steps + 1)``, dt = T / n_steps. ``mu`` is required (no default
    drift). ``barrier`` (a ``BarrierSpec``) adds ``SimulatedPaths.barrier``. ``antithetic=True``
    pairs path i with path i + n_paths/2 (negated diffusion normals; independent jumps and bridge
    uniforms). ``batch_size`` (None: the default batch) chunks every temporary; the output is the
    only full-size allocation and does not depend on it (contract V3). See the module docstring
    for the equations, the measure rule and the input policy.
    """
    plan = _plan(S0, T, n_steps, n_paths, model=model, mu=mu, sigma=sigma, lam=lam, mu_j=mu_j,
                 delta=delta, barrier=barrier, antithetic=antithetic, measure=measure, r=r, q=q,
                 batch_size=batch_size)
    rngs, info = _streams(seed)
    out = np.empty((plan.n_paths, plan.n_steps + 1))
    has_barrier = plan.barrier is not None
    w_out = np.empty(plan.n_paths) if has_barrier else None
    h_out = np.empty(plan.n_paths, dtype=bool) if has_barrier else None
    half = plan.n_paths // 2
    for start, stop in _blocks(plan):
        nb = stop - start
        vals, weight, hit = _block(plan, rngs, nb)
        if plan.antithetic:
            dest = (slice(start, stop), slice(half + start, half + stop))
            src = (slice(0, nb), slice(nb, 2 * nb))
        else:
            dest, src = (slice(start, stop),), (slice(0, nb),)
        for d, s in zip(dest, src):
            out[d] = vals[s]
            if has_barrier:
                w_out[d] = weight[s]
                h_out[d] = hit[s]
    return _make_paths(plan, out, w_out, h_out, _run_diagnostics(plan, info))


def path_expectation(payoff: Callable[[SimulatedPaths], Any], S0: float, T: float, n_steps: int,
                     n_paths: int, *, model: str = "gbm", mu: float, sigma: float,
                     lam: float | None = None, mu_j: float | None = None,
                     delta: float | None = None, barrier: BarrierSpec | None = None,
                     antithetic: bool = False, discount: float = 1.0, seed: Any = DEFAULT_SEED,
                     measure: str = "P", r: float | None = None, q: float | None = None,
                     batch_size: int | None = None) -> PathEstimate:
    """Streaming estimate of E[discount * payoff(paths)] with its standard error.

    ``payoff(batch)`` receives one batch as a ``SimulatedPaths`` (b rows; under antithetic
    sampling the first b/2 rows are members and the last b/2 their partners, in the same order,
    ``batch.diagnostics["layout"]``) and must return one value per row, shape (b,). The paths are
    never all stored. Samples are the discounted payoffs, or pair averages under antithetic
    sampling; batch statistics are merged with the Chan update (module docstring), so the result
    does not depend on ``batch_size`` beyond rounding. ``discount``: a finite multiplier > 0
    (e.g. e^{-rT}). The estimate carries the paths' measure.
    """
    if not callable(payoff):
        raise ValueError(f"payoff must be a callable payoff(batch: SimulatedPaths) -> (b,) array, "
                         f"got {_short(payoff)}")
    plan = _plan(S0, T, n_steps, n_paths, model=model, mu=mu, sigma=sigma, lam=lam, mu_j=mu_j,
                 delta=delta, barrier=barrier, antithetic=antithetic, measure=measure, r=r, q=q,
                 batch_size=batch_size)
    disc = _real(discount, "discount", lower=0.0, strict=True)
    rngs, info = _streams(seed)
    run_diag = _run_diagnostics(plan, info)
    units = _path_units(plan.model)
    n_tot, mean, m2, n_bad = 0, 0.0, 0.0, 0
    for k, (start, stop) in enumerate(_blocks(plan)):
        nb = stop - start
        vals, weight, hit = _block(plan, rngs, nb)
        rows = vals.shape[0]
        batch_diag = dict(run_diag, batch_index=k, batch_rows=rows, layout=(
            "rows [0, b/2) members, [b/2, b) their partners in the same order" if plan.antithetic
            else "independent paths"))
        batch = _make_paths(plan, vals, weight, hit, batch_diag)
        out = payoff(batch)                            # errors raised by the payoff propagate
        try:
            f = np.asarray(out, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"payoff must return a numeric array of shape ({rows},): {exc}") from None
        if f.shape != (rows,):
            raise ValueError(f"payoff must return one value per path of the batch, shape ({rows},), "
                             f"got shape {f.shape}")
        with np.errstate(invalid="ignore", over="ignore"):   # non-finite samples -> NaN below
            f = disc * f
            x = 0.5 * (f[:nb] + f[nb:]) if plan.antithetic else f
            n_bad += int(x.size - np.count_nonzero(np.isfinite(x)))
            mb = float(np.mean(x))
            m2b = float(np.sum((x - mb) ** 2))
            n_new = n_tot + x.size
            d = mb - mean
            mean = mean + d * (x.size / n_new)
            m2 = m2 + m2b + d * d * (n_tot * x.size / n_new)
        n_tot = n_new
    diagnostics = dict(run_diag)
    diagnostics.update(discount=disc, n_nonfinite_samples=n_bad,
                       sample="pair averages (f(member) + f(partner))/2" if plan.antithetic
                       else "discounted payoff per path",
                       merge="Chan et al. pairwise update of (n, mean, M2) across batches")
    if n_bad:
        mean, se = math.nan, math.nan
        diagnostics["stderr_reason"] = "non-finite payoff samples (NaN propagates)"
    elif n_tot < 2:
        se = math.nan
        diagnostics["stderr_reason"] = "n_samples < 2"
    else:
        se = math.sqrt(m2 / (n_tot - 1) / n_tot)
    est_units = {
        "mean": "the payoff's units times discount: estimate of E[discount * payoff] per path",
        "stderr": "same units as mean: standard error of the mean over the samples",
        "n_paths": "count of simulated paths",
        "n_samples": "count of independent samples (antithetic pairs under antithetic sampling)",
    }
    return PathEstimate(mean=mean, stderr=se, n_paths=plan.n_paths, n_samples=n_tot,
                        measure=plan.measure, units=est_units, diagnostics=diagnostics)


def knock_out_call_mc(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, *,
                      H: float, side: str = "down", growth: float = 0.0, n_steps: int,
                      n_paths: int, bridge: bool = True, estimator: str = "weighted",
                      antithetic: bool = False, seed: Any = DEFAULT_SEED,
                      batch_size: int | None = None) -> PricingResult:
    """Knock-out (down-and-out or up-and-out) European call by Monte Carlo under Q [M].

    GBM paths with mu = r - q (measure ``"Q"``), barrier H(t) = H e^{growth t} (``side``), payoff
    e^{-rT} max(S_T - K, 0) w with w = the survival weight (``estimator="weighted"``) or 1 - hit
    (``"sampled"``). ``bridge=True`` monitors continuously (Brownian bridge: unbiased for any
    n_steps, the barrier being log-linear in t); ``bridge=False`` monitors the grid dates
    t_0 ... t_n only. A spot already on the knocked side gives price 0 with flag ``knocked_out``.
    Scalars only; no Greeks (use ``numerical_greeks`` with a fixed seed, ERRATA MS-10). Returns a
    ``PricingResult`` (price, stderr Python floats; ``model_id``
    ``paths:knock_out_call:<bridge|discrete>:<weighted|sampled>``).

    Merton (1973) Eq. 55 (barrier B(tau) = b K e^{-eta tau}, q = 0) is H = b K e^{-eta T},
    growth = eta (catalog ME.C16; ERRATA ME-03).
    """
    S = _real(S, "S", lower=0.0, strict=True)
    K = _real(K, "K", lower=0.0, strict=True)
    T = _real(T, "T", lower=0.0, strict=True)
    r = _real(r, "r")
    sigma = _real(sigma, "sigma", lower=0.0)
    q = _real(q, "q")
    H = _real(H, "H", lower=0.0, strict=True)
    if not (isinstance(estimator, str) and estimator in ESTIMATORS):
        raise ValueError(f"estimator must be one of {ESTIMATORS}, got {_short(estimator)}")
    spec = BarrierSpec(level=H, side=side, growth=growth, bridge=bridge)
    mu = r - q

    if estimator == "weighted":
        def payoff(b: SimulatedPaths) -> np.ndarray:
            return np.maximum(b.paths[:, -1] - K, 0.0) * b.barrier.survival_weight
    else:
        def payoff(b: SimulatedPaths) -> np.ndarray:
            return np.where(b.barrier.hit, 0.0, np.maximum(b.paths[:, -1] - K, 0.0))

    est = path_expectation(payoff, S, T, n_steps, n_paths, model="gbm", mu=mu, sigma=sigma,
                           barrier=spec, antithetic=antithetic, discount=math.exp(-r * T),
                           seed=seed, measure="Q", r=r, q=q, batch_size=batch_size)
    knocked = S <= H if spec.side == "down" else S >= H
    monitoring = "bridge" if spec.bridge else "discrete"
    d = est.diagnostics
    diagnostics = {
        "model": "paths:gbm", "scheme": d["scheme"], "measure": "Q", "mu": mu,
        "drift": "risk-neutral mu = r - q", "monitoring": (
            "continuous: Brownian bridge, exact for GBM with a log-linear barrier" if spec.bridge
            else "discrete: grid dates t_0 ... t_n only (t_0 included)"),
        "estimator": estimator, "barrier": d["barrier"], "n_paths": est.n_paths,
        "n_samples": est.n_samples, "n_steps": int(n_steps), "antithetic": d["antithetic"],
        "batch_size": d["batch_size"], "n_batches": d["n_batches"], "seed": d["seed"],
        "seed_drawn": d["seed_drawn"], "streams": d["streams"],
        "flags": tuple(d["flags"]) + (("knocked_out",) if knocked else ()),
        "discount_factor": d["discount"],
    }
    return PricingResult(price=est.mean, greeks=None, stderr=est.stderr, diagnostics=diagnostics,
                         measure="Q", model_id=f"paths:knock_out_call:{monitoring}:{estimator}")
