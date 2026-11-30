"""P-measure scenario samples and VaR / ES of a book (HP.C15 P-scenario pipeline; Phase 8 B9).

Purpose
    Turns simulated P paths of one underlying into relative spot-shock samples (``PShockSample``) and
    revalues a ``Book`` on them with the single book revaluation engine
    (``dlab.exposure.scenarios.revalue_scenarios``), giving VaR and ES of the book over an explicit horizon
    together with the Taylor-explain VaR of the same scenarios. The distribution of the shocks is a P law
    (a GARCH, RFSV or Heston generator); the revaluation of each scenario stays under the pricing measure
    (HP.C15: Q Greeks and prices on P scenarios). Tags: [M] the VaR / ES estimators and the full
    revaluation; [X] the shock adapters, the financing line and the Taylor VaR.

API (Phase 8 contract §10.1)
    DRIFT_CONVENTIONS = ("log_return_per_session", "simple_per_session", "continuous_annual")
    PShockSample                       one underlying's relative spot shocks (n,) under a P label
    shocks_from_garch(sim, *, underlying, horizon_sessions, horizon_years, fit=None) -> PShockSample
    shocks_from_rfsv(paths, *, underlying, horizon_sessions, horizon_years) -> PShockSample
    shocks_from_heston(paths, *, underlying, S0, horizon_sessions, horizon_years) -> PShockSample
    var_es(pnl, *, alpha=(0.01, 0.025), on_nan="exclude") -> Mapping         VR6 estimators per alpha
    VaRResult                          VaR / ES report of a book on a sample (``to_record()``)
    var_report(book, snapshot, sample, *, financing, alpha=(0.01, 0.025), method="full",
               taylor_levels=("A", "B"), policy=None, ci_level=0.95, on_nan="exclude") -> VaRResult
    Inputs of the adapters are duck-typed (VR1): ``.returns``, ``.spec``, ``.params``, ``.measure``,
    ``.diagnostics`` of a ``volforecast.garch.SimulatedGarch`` (and ``.sigma2_next``, ``.params``, ``.spec``
    or ``.model_id``, ``.point_in_time``, ``.lookahead`` of a ``garch.FitResult``); ``.prices``,
    ``.steps_per_day``, ``.measure``, ``.diagnostics`` of a ``roughvol.rfsv.RFSVPaths``; ``.S_T``, ``.v_T``,
    ``.S``, ``.times``, ``.mu``, ``.measure`` of a ``models.heston.HestonPaths``. This module imports none of
    those packages (the generators' outputs are data here).

Equations (h = ``horizon_sessions``, losses positive, alpha the tail probability)
    GARCH  (log returns per session):  ds = expm1(Σ_{k<h} returns[:, k])
    RFSV   (Euler prices, steps_per_day = s): ds = prices[:, h·s] / prices[:, 0] − 1
    Heston (terminal state):            ds = S_T / S0 − 1   (v_T carried for reporting only)
    P&L_i  = Σ_positions N [V(S(1 + ds_i), τ − horizon_years) − V(S, τ)]   (sticky-strike IV held, r and q
             held; ``revalue_scenarios`` with vol_shocks 0), plus the financing component when booked:
             financing = −base_value·(e^{r·horizon_years} − 1)   ("premium"; r = ``snapshot.rate``)
    VaR_α  = −X_(k),  k = ⌈nα⌉  (lower order statistic; numpy ``quantile(method="inverted_cdf")``)
    ES_α   = −(Σ_{i≤⌊nα⌋} X_(i) + (nα − ⌊nα⌋) X_(⌊nα⌋+1)) / (nα)            (Acerbi-Tasche)
    VaR CI = [−X_(u), −X_(l)],  l = max(1, F_B⁻¹((1 − c)/2)), u = min(n, F_B⁻¹((1 + c)/2) + 1), B ~ Bin(n, α)
             (distribution-free; exact coverage P(l ≤ B ≤ u − 1) recorded)
    ES SE  = √{[Var(L | L ≥ v) + (1 − α)(ES − v)²] / (nα)},  L = −X, v = VaR, the tail moments from the
             k worst losses (asymptotic MC standard error)
    Taylor VaR at engine level L ∈ {"A", "B"}: the same estimators on the ``taylor`` field of
    ``revalue_scenarios(taylor_level=L)`` (the first level from the full call, a later one from the quadratic
    in ds recovered from a 5-shock probe call; see ``var_report``). With vol shocks 0 and r, q held, level "A" is
    Δ·dS + ½Γ·dS² + Θ·h and level "B" adds charm·dS·h (``attribution.taylor.LEVEL_COMPONENTS``; Θ and charm
    per calendar year). No delta-only VaR exists (the engine has no such level).

Point in time (conventions §7; contract VR3, VR3b)
    GARCH: ``point_in_time`` is True only with ``fit=``, burn 0, start "given", σ²_0 = ``fit.sigma2_next``
    (rtol 1e-15), the same model id and parameters (rtol 1e-15), and a point-in-time fit. A model / parameter /
    σ²_0 mismatch raises naming ``sim`` (a conditioned sample of another model is a wrong number). Reasons:
    "burn_in_start" (burn > 0 or an unconditional start), "origin_state_unverified" (no ``fit=``),
    "fit_not_point_in_time" (the fit's own flag; its ``lookahead`` propagates). RFSV: never point in time
    ("non_markov_no_history": the fOU starts at X0 with no history). Heston: never ("origin_state_unverified":
    P8 cannot check that v0 is the as-of state). ``VaRResult`` inherits the sample's flag, reason and
    lookahead, with one check of its own: when the sample's GARCH fit records a session-date origin (a fit
    on a ``ReturnSeries``) later than the snapshot's as-of session (the UTC calendar date of
    ``snapshot.as_of``), the fit used data after the as-of date, and the report is not point in time
    (reason "fit_after_asof", lookahead "fit_origin_after_as_of" unless the fit already carries one). An
    integer-index origin (a fit on a bare array) cannot be dated: the flag is inherited and
    ``diagnostics["fit_origin_check"]["status"]`` is "origin_unverified".

Input guards (ValueError naming the argument)
    * Labels (VR2): the sample's distribution label must be "P" or "P-forecast:<model>"; a Q-labelled or
      unlabelled generator raises naming ``sim`` / ``paths``.
    * Clocks (VR4): ``horizon_sessions`` (int >= 1) and ``horizon_years`` (finite > 0, ACT/365F, the τ roll)
      are both required; one is never derived from the other. GARCH: h > simulated sessions raises; RFSV:
      h·steps_per_day beyond the path raises; Heston: |horizon_years − times[−1]| > 1e-12·max(1, T) raises
      naming ``horizon_years``, and ``S0`` must equal ``S[:, 0]`` (rtol 1e-15) when the paths store it.
    * GARCH orders: max lag 1 only (ARCH(1), GARCH(1,1), GJR(1,1,1)); higher orders raise naming ``sim``.
    * Book (VR5, VR8): every row on the sample's underlying (else raises naming ``book``); every option row
      priced on the "bs_iv" vol basis (a Heston "model:heston:sqrt_v0" or any model-parameter row raises
      naming ``book``: joint (S, v) revaluation is deferred).
    * NaN P&L (VR6): ``on_nan="exclude"`` (default) drops NaN cells and counts them; "propagate" turns every
      estimate NaN when any cell is NaN. Invalid sample paths (non-finite, or an Euler price <= 0) are NaN
      shocks, counted in ``PShockSample.n_invalid`` and treated as NaN P&L cells.
    * ``financing`` is required: "none" (``financing_booked`` False in diagnostics) or "premium".

Units
    spot_shocks relative decimal; v_T annualized variance (Heston); horizon_sessions sessions of the
    generator's clock; horizon_years ACT/365F years; drift per its convention (GARCH: log-return mean per
    session; RFSV: simple Euler drift per session; Heston: continuous per year); VaR, ES, CIs, ES SE, Taylor
    VaR, financing, base value and P&L in currency for the whole position (N = n·M applied); alpha and
    ci_level probabilities.

Labels
    PShockSample: its generator's P label (``distribution_measure``; also the ``measure`` property).
    VaRResult (mixed): var, es, var_ci, es_se, var_taylor, es_taylor, taylor_error, pnl, pnl_taylor →
    (distribution label, *pricing measures); base_value and financing_component → the pricing measures
    (``ScenarioResult.measures``). P and Q are never summed: the P law only selects the scenarios.

Sources: Phase 8 interface contract §0.3 VR1–VR8, §0.5, §10.1, §10.2; SPEC_heston_pq_box_rates §3.8, §5, §8
    Phase 4; specs/COMPONENT_CATALOG.md HP.C15; IMPLEMENTATION_PLAN §4 Phase 8 (from P6 deviation 25), §5.3;
    docs/conventions.md §7; ERRATA HP-21 (explicit clocks), HP-28 (no BS-IV move on model-parameter vols),
    GP-09, GP-16, GP-24 (Taylor truncation), DO-17 (sticky-strike), GV-07 (GJR persistence), RV-17, RV-22
    (RFSV scheme / scale).

Limitations
    * Spot shocks only: the implied vol of every contract is held (sticky-strike; no P-variance → IV map,
      owner question 17). Heston rows are refused; joint (S_T, v_T) revaluation is deferred, and a Heston
      sample's v_T is ignored by ``var_report`` (diagnostics note).
    * One underlying per sample (VR8); joint multi-asset P generators are deferred. r and q are held over
      the horizon; transaction costs are declared 0.
    * GARCH conditioning covers lag-1 orders only; RFSV samples are never conditioned on the as-of state
      and have no leverage (spot and vol shocks independent); Heston samples are not verified as as-of.
    * The ES SE is asymptotic and the VaR CI distribution-free but discrete (its exact coverage is reported).
    * Revaluation cost is one full ``revalue_scenarios`` call; a second Taylor level adds a 5-scenario probe
      call (its Taylor P&L is the engine's quadratic in ds, checked at the probe; ``diagnostics["revaluation"]
      ["calls"]`` records how each level was evaluated).
"""
from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import stats

from .._util.arrays import as_real_array
from ..core.result import validate_measure
from ..core.snapshot import MarketSnapshot
from .book import Book
from .pricing import PricingPolicy
from .scenarios import revalue_scenarios

__all__ = ["DRIFT_CONVENTIONS", "ON_NAN", "FINANCING", "VAR_METHODS", "TAYLOR_LEVELS", "PIT_REASONS",
           "PShockSample", "shocks_from_garch", "shocks_from_rfsv", "shocks_from_heston", "var_es",
           "VaRResult", "var_report"]

#: drift conventions of the generators (GARCH, RFSV, Heston)
DRIFT_CONVENTIONS: tuple[str, ...] = ("log_return_per_session", "simple_per_session", "continuous_annual")
#: NaN P&L policies (VR6)
ON_NAN: tuple[str, ...] = ("exclude", "propagate")
#: financing declarations (VR7)
FINANCING: tuple[str, ...] = ("none", "premium")
#: VaR methods (full revaluation only)
VAR_METHODS: tuple[str, ...] = ("full",)
#: Taylor levels of the exposure engine a VaR report may request
TAYLOR_LEVELS: tuple[str, ...] = ("A", "B")
#: reasons a sample is not point in time
PIT_REASONS: tuple[str, ...] = ("burn_in_start", "origin_state_unverified", "fit_not_point_in_time",
                                "non_markov_no_history", "fit_after_asof")

_DEFAULT_ALPHAS = (0.01, 0.025)
_RTOL_MATCH = 1e-15
_HORIZON_TOL = 1e-12
_V_T_NOTE = "v_T_not_used: joint (S, v) revaluation Deferred"
_CUR = "currency for the whole position (N = n·M applied)"


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ro(x: Any, dtype: Any = np.float64) -> np.ndarray:
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _freeze(x: Any) -> Any:
    """Read-only deep copy: mappings -> MappingProxyType, lists / tuples -> tuples, arrays read-only,
    numpy scalars -> Python scalars."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        return _ro(x, x.dtype)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _jsonable(x: Any) -> Any:
    """JSON-ready copy (NaN / inf -> None; keys as strings; arrays -> lists)."""
    if isinstance(x, Mapping):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if x is None or isinstance(x, str):
        return x
    return str(x)


# ============================================================================ validation helpers

def _attr(obj: Any, name: str, arg: str) -> Any:
    if not hasattr(obj, name):
        raise ValueError(f"{arg} must provide .{name} (got {type(obj).__name__}; the generators' outputs "
                         "are duck-typed, contract VR1)")
    return getattr(obj, name)


def _p_label(label: Any, arg: str) -> str:
    try:
        lab = validate_measure(label)
    except ValueError:
        raise ValueError(f"{arg}: the scenario distribution needs a P label ('P' / 'P-forecast:<model>'), "
                         f"got {_short(label)}") from None
    if not (lab == "P" or lab.startswith("P-forecast:")):
        raise ValueError(f"{arg}: the scenario distribution must be a P law ('P' / 'P-forecast:<model>'), got "
                         f"{lab!r} (a Q-labelled or deterministic shock source is not a P sample; VR2)")
    return lab


def _underlying(x: Any) -> str:
    if not isinstance(x, str) or not x.strip() or x != x.strip():
        raise ValueError(f"underlying must be a non-empty underlying_id string, got {_short(x)}")
    return x


def _sessions(x: Any) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"horizon_sessions must be an integer number of sessions >= 1 (the generator's "
                         f"clock), got {_short(x)}")
    v = int(x)
    if v < 1:
        raise ValueError(f"horizon_sessions must be >= 1, got {v}")
    return v


def _real(x: Any, name: str) -> float:
    if x is None or isinstance(x, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    try:
        a = as_real_array(x, name)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real number, got {_short(x)}") from None
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _years(x: Any) -> float:
    v = _real(x, "horizon_years")
    if not v > 0.0:
        raise ValueError(f"horizon_years must be > 0 (ACT/365F years by which tau is rolled), got {v!r}")
    return v


def _rel_equal(a: float, b: float, rtol: float = _RTOL_MATCH) -> bool:
    return abs(a - b) <= rtol * max(abs(a), abs(b))


def _alphas(x: Any) -> tuple[float, ...]:
    if isinstance(x, (str, bytes, Mapping)) or x is None:
        raise ValueError(f"alpha must be a tail probability in (0, 0.5) or a sequence of them, got {_short(x)}")
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x.reshape(1)
    seq = list(x) if isinstance(x, (list, tuple, np.ndarray)) else [x]
    if not seq:
        raise ValueError("alpha must not be empty")
    out: list[float] = []
    for i, a in enumerate(seq):
        v = _real(a, f"alpha[{i}]" if len(seq) > 1 else "alpha")
        if not 0.0 < v < 0.5:
            raise ValueError(f"alpha must lie in (0, 0.5) (the tail probability, e.g. 0.01 for 99%), got {v!r}")
        out.append(v)
    if len(set(out)) != len(out):
        raise ValueError(f"alpha must hold distinct values, got {out}")
    return tuple(out)


def _ci_level(x: Any) -> float:
    v = _real(x, "ci_level")
    if not 0.0 < v < 1.0:
        raise ValueError(f"ci_level must lie in (0, 1), got {v!r}")
    return v


def _on_nan(x: Any) -> str:
    if x not in ON_NAN:
        raise ValueError(f"on_nan must be one of {ON_NAN}, got {_short(x)}")
    return x


def _pnl_vector(x: Any) -> np.ndarray:
    if x is None or isinstance(x, (str, bytes, Mapping)):
        raise ValueError(f"pnl must be a 1-D array of P&L values, got {_short(x)}")
    try:
        a = as_real_array(x, "pnl")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"pnl must hold real numbers: {exc}") from None
    a = np.array(a, dtype=np.float64, copy=True)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"pnl must be a non-empty 1-D array, got shape {a.shape}")
    if np.isinf(a).any():
        raise ValueError("pnl must not contain +/-inf (D-inf: a scenario P&L is finite or NaN)")
    return a


# ============================================================================ the sample

_SAMPLE_UNITS: Mapping[str, str] = MappingProxyType({
    "spot_shocks": "relative decimal spot shock per path (S_h / S_0 − 1); NaN for an invalid path",
    "v_T": "annualized variance (decimal^2) at the horizon (Heston; reporting only)",
    "horizon_sessions": "sessions of the generator's clock",
    "horizon_years": "ACT/365F years (the tau roll of the revaluation)",
    "drift": "per drift_convention: log-return mean per session (GARCH), simple Euler drift per session "
             "(RFSV), continuous per year (Heston)",
    "n_paths": "count of simulated paths",
    "n_invalid": "count of paths with a non-finite (or non-positive-price) shock",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class PShockSample:
    """Relative spot shocks of one underlying over an explicit horizon under a P law (module docstring).

    spot_shocks (n,) read-only (NaN = invalid path, counted in ``n_invalid``); v_T (n,) or None (Heston);
    distribution_measure the generator's P label (also ``.measure``); model_id; horizon_sessions (int) and
    horizon_years (float), both explicit; drift with its ``drift_convention``; seed (the generator's
    recorded seed); point_in_time, lookahead, reason (VR3 / VR3b); n_paths, n_invalid; units; diagnostics.
    Outside R1 (a result object).
    """

    underlying: str
    spot_shocks: np.ndarray
    v_T: np.ndarray | None
    distribution_measure: str
    model_id: str
    horizon_sessions: int
    horizon_years: float
    drift: float
    drift_convention: str
    seed: Any
    point_in_time: bool
    lookahead: str | None
    reason: str | None
    n_paths: int
    n_invalid: int
    units: Mapping[str, str] = field(default_factory=lambda: _SAMPLE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        put = object.__setattr__
        _underlying(self.underlying)
        put(self, "distribution_measure", _p_label(self.distribution_measure, "distribution_measure"))
        if self.drift_convention not in DRIFT_CONVENTIONS:
            raise ValueError(f"drift_convention must be one of {DRIFT_CONVENTIONS}, got "
                             f"{_short(self.drift_convention)}")
        ds = np.array(self.spot_shocks, dtype=np.float64, copy=True)
        if ds.ndim != 1 or ds.size == 0:
            raise ValueError(f"spot_shocks must be a non-empty 1-D array, got shape {ds.shape}")
        put(self, "spot_shocks", _ro(ds))
        if self.v_T is not None:
            v = _ro(self.v_T)
            if v.shape != ds.shape:
                raise ValueError(f"v_T must have the shape of spot_shocks {ds.shape}, got {v.shape}")
            put(self, "v_T", v)
        put(self, "horizon_sessions", _sessions(self.horizon_sessions))
        put(self, "horizon_years", _years(self.horizon_years))
        d = float(self.drift)
        if not math.isfinite(d):
            raise ValueError(f"drift must be finite (an explicit drift, conventions §7), got {d!r}")
        put(self, "drift", d)
        if not isinstance(self.point_in_time, (bool, np.bool_)):
            raise ValueError(f"point_in_time must be a bool, got {_short(self.point_in_time)}")
        put(self, "point_in_time", bool(self.point_in_time))
        if self.reason is not None and self.reason not in PIT_REASONS:
            raise ValueError(f"reason must be None or one of {PIT_REASONS}, got {_short(self.reason)}")
        if self.point_in_time and self.reason is not None:
            raise ValueError("a point-in-time sample carries no reason")
        if not self.point_in_time and self.reason is None:
            raise ValueError("a sample that is not point in time must state its reason")
        put(self, "n_paths", int(self.n_paths))
        put(self, "n_invalid", int(self.n_invalid))
        if self.n_paths != ds.size:
            raise ValueError(f"n_paths {self.n_paths} != len(spot_shocks) {ds.size}")
        if self.n_invalid != int(np.count_nonzero(~np.isfinite(ds))):
            raise ValueError("n_invalid must count the NaN spot shocks")
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))

    @property
    def measure(self) -> str:
        """The distribution label (alias of ``distribution_measure``)."""
        return self.distribution_measure

    @property
    def valid(self) -> np.ndarray:
        """Boolean mask of the paths with a finite shock."""
        return np.isfinite(self.spot_shocks)


def _clean_shocks(ds: np.ndarray) -> tuple[np.ndarray, int, int]:
    """(shocks with non-finite or < -1 cells set to NaN, n_invalid, n_below_minus_one)."""
    ds = np.array(ds, dtype=np.float64, copy=True)
    with np.errstate(invalid="ignore"):
        below = np.isfinite(ds) & (ds < -1.0)
    ds[below] = np.nan
    bad = ~np.isfinite(ds)
    ds[bad] = np.nan
    return ds, int(np.count_nonzero(bad)), int(np.count_nonzero(below))


def _max_lag(spec: Any) -> int:
    if hasattr(spec, "max_lag"):
        return int(spec.max_lag)
    try:
        return int(max(spec.p, spec.o, spec.q))
    except AttributeError:
        raise ValueError("sim.spec must provide max_lag or p / o / q (the GARCH orders)") from None


def _model_id(obj: Any, arg: str) -> str:
    spec = getattr(obj, "spec", None)
    mid = getattr(spec, "model_id", None) if spec is not None else None
    if mid is None:
        mid = getattr(obj, "model_id", None)
    if not isinstance(mid, str) or not mid:
        raise ValueError(f"{arg} must carry a model id (.spec.model_id or .model_id), got {_short(mid)}")
    return mid


def _float_params(p: Any, arg: str) -> dict[str, float]:
    if not isinstance(p, Mapping):
        raise ValueError(f"{arg}.params must be a mapping of parameter values, got {_short(p)}")
    return {str(k): float(v) for k, v in p.items()}


def _check_fit(sim_model: str, sim_params: dict[str, float], fit: Any) -> dict[str, Any]:
    """VR3: the fit must be of the simulated model with the simulated parameters (raises naming sim)."""
    fit_model = _model_id(fit, "fit")
    if fit_model != sim_model:
        raise ValueError(f"sim: the simulation's model {sim_model!r} is not the fit's {fit_model!r}; a sample "
                         "conditioned on another model is a wrong number, not a flag (VR3)")
    fp = _float_params(_attr(fit, "params", "fit"), "fit")
    if set(fp) != set(sim_params):
        raise ValueError(f"sim: the simulation's parameters {sorted(sim_params)} are not the fit's {sorted(fp)} "
                         "(VR3)")
    bad = [k for k in fp if not _rel_equal(sim_params[k], fp[k])]
    if bad:
        raise ValueError(f"sim: parameter(s) {bad} differ from the fit's at rtol 1e-15 (sim "
                         f"{[sim_params[k] for k in bad]}, fit {[fp[k] for k in bad]}); simulate with "
                         "params=fit.params (VR3)")
    s2n = _attr(fit, "sigma2_next", "fit")
    try:
        s2n = float(s2n)
    except (TypeError, ValueError):
        raise ValueError(f"fit.sigma2_next must be a number, got {_short(s2n)}") from None
    pit = _attr(fit, "point_in_time", "fit")
    look = _attr(fit, "lookahead", "fit")
    return {"model_id": fit_model, "sigma2_next": s2n, "point_in_time": pit, "lookahead": look,
            "origin": getattr(fit, "origin", None)}


def shocks_from_garch(sim: Any, *, underlying: str, horizon_sessions: int, horizon_years: float,
                      fit: Any = None) -> PShockSample:
    """Relative spot shocks ds = expm1(sum of the first ``horizon_sessions`` log returns) of a simulated
    GARCH (``volforecast.garch.SimulatedGarch``; duck-typed) for ``underlying``.

    Lag-1 models only (``sim.spec.max_lag`` > 1 raises naming ``sim``); ``horizon_sessions`` beyond the
    simulated sessions raises naming it; ``horizon_years`` (> 0) is the τ roll of the revaluation and is
    recorded, never derived. ``point_in_time`` per VR3 (module docstring): True only with ``fit=`` and a
    burn-0, given-start simulation at ``fit.sigma2_next`` of the fit's model and parameters (a model /
    parameter / σ²_0 mismatch raises naming ``sim``); the fit's ``lookahead`` propagates. Drift: the
    log-return mean per session (``sim.params["mu"]``, 0 for a zero-mean spec). Returns ``PShockSample``.
    """
    und = _underlying(underlying)
    h = _sessions(horizon_sessions)
    hy = _years(horizon_years)
    label = _p_label(_attr(sim, "measure", "sim"), "sim")
    spec = _attr(sim, "spec", "sim")
    lag = _max_lag(spec)
    if lag > 1:
        raise ValueError(f"sim: GARCH VaR conditioning covers lag-1 models only (ARCH(1), GARCH(1,1), "
                         f"GJR(1,1,1)); got max lag {lag} (owner question 16: higher orders need the history)")
    try:
        R = np.asarray(_attr(sim, "returns", "sim"), dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError("sim.returns must be a numeric (n_paths, n_sessions) array") from None
    if R.ndim != 2 or R.size == 0:
        raise ValueError(f"sim.returns must be a non-empty (n_paths, n_sessions) array, got shape {R.shape}")
    if h > R.shape[1]:
        raise ValueError(f"horizon_sessions {h} exceeds the {R.shape[1]} simulated sessions of sim")
    params = _float_params(_attr(sim, "params", "sim"), "sim")
    diag = dict(_attr(sim, "diagnostics", "sim"))
    model = _model_id(sim, "sim")
    for key in ("burn", "start"):
        if key not in diag:
            raise ValueError(f"sim.diagnostics must record {key!r} (VR3 origin conditioning)")
    with np.errstate(all="ignore"):
        ds = np.expm1(np.sum(R[:, :h], axis=1))
    ds, n_bad, _ = _clean_shocks(ds)
    fit_info: dict[str, Any] | None = None
    lookahead = None
    if fit is not None:
        fit_info = _check_fit(model, params, fit)
        lookahead = fit_info["lookahead"]
    burn, start = diag["burn"], diag["start"]
    if burn != 0 or start != "given":
        pit, reason = False, "burn_in_start"
    elif fit_info is None:
        pit, reason = False, "origin_state_unverified"
    else:
        s0 = diag.get("sigma2_0")
        if s0 is None or not _rel_equal(float(s0), fit_info["sigma2_next"]):
            raise ValueError(f"sim: the simulation starts at sigma2_0 {s0!r}, not at the fit's sigma2_next "
                             f"{fit_info['sigma2_next']!r} (rtol 1e-15); pass sigma2_0=fit.sigma2_next, burn=0 "
                             "(VR3)")
        if fit_info["point_in_time"] is True:
            pit, reason = True, None
        else:
            pit, reason = False, "fit_not_point_in_time"
    out_diag = {"source": "garch", "generator": dict(diag), "n_sessions_simulated": int(R.shape[1]),
                "model_id": model, "max_lag": lag, "shock": "expm1(sum of log returns)",
                "sample_seed_note": "path i of the sample is path i of sim (generator streams, R3)"}
    if fit_info is not None:
        out_diag["fit"] = {k: v for k, v in fit_info.items() if k != "point_in_time"}
        out_diag["fit"]["point_in_time"] = fit_info["point_in_time"]
    return PShockSample(underlying=und, spot_shocks=ds, v_T=None, distribution_measure=label, model_id=model,
                        horizon_sessions=h, horizon_years=hy, drift=params.get("mu", 0.0),
                        drift_convention="log_return_per_session", seed=diag.get("seed"), point_in_time=pit,
                        lookahead=lookahead, reason=reason, n_paths=int(ds.size), n_invalid=n_bad,
                        diagnostics=out_diag)


def shocks_from_rfsv(paths: Any, *, underlying: str, horizon_sessions: int,
                     horizon_years: float) -> PShockSample:
    """Relative spot shocks ds = prices[:, h·s] / prices[:, 0] − 1 of simulated RFSV price paths
    (``roughvol.rfsv.RFSVPaths``; duck-typed), s = ``steps_per_day``.

    ``paths.prices`` None raises naming ``paths``; h·s beyond the simulated steps raises naming
    ``horizon_sessions``. Non-finite shocks and Euler prices <= 0 are invalid paths (NaN, counted). Never
    point in time (VR3b: the fOU starts at X0 with no history; reason "non_markov_no_history"). No leverage:
    spot and vol shocks are independent in the generator. Drift: the simple Euler drift per session
    (``paths.diagnostics["mu"]``). Returns ``PShockSample``.
    """
    und = _underlying(underlying)
    h = _sessions(horizon_sessions)
    hy = _years(horizon_years)
    label = _p_label(_attr(paths, "measure", "paths"), "paths")
    prices = _attr(paths, "prices", "paths")
    if prices is None:
        raise ValueError("paths.prices is None: simulate_rfsv needs S0 and mu to produce prices (RF12)")
    P = np.asarray(prices, dtype=np.float64)
    if P.ndim != 2 or P.shape[1] < 2:
        raise ValueError(f"paths.prices must be an (n_paths, n_steps + 1) array, got shape {P.shape}")
    spd = _attr(paths, "steps_per_day", "paths")
    if isinstance(spd, (bool, np.bool_)) or not isinstance(spd, (int, np.integer)) or int(spd) < 1:
        raise ValueError(f"paths.steps_per_day must be an integer >= 1, got {_short(spd)}")
    spd = int(spd)
    idx = h * spd
    if idx > P.shape[1] - 1:
        raise ValueError(f"horizon_sessions {h} x steps_per_day {spd} = {idx} steps exceeds the {P.shape[1] - 1} "
                         "simulated steps of paths")
    diag = dict(_attr(paths, "diagnostics", "paths"))
    if "mu" not in diag or diag["mu"] is None:
        raise ValueError("paths.diagnostics must record the explicit drift 'mu' (conventions §7)")
    with np.errstate(all="ignore"):
        ds = P[:, idx] / P[:, 0] - 1.0
    ds, n_bad, n_neg = _clean_shocks(ds)
    out_diag = {"source": "rfsv", "generator": diag, "steps_per_day": spd, "step_index": idx,
                "n_nonpositive_price": n_neg,
                "leverage": "absent: spot and vol shocks independent (rho None in simulate_rfsv)",
                "shock": "prices[:, h*steps_per_day] / prices[:, 0] - 1"}
    return PShockSample(underlying=und, spot_shocks=ds, v_T=None, distribution_measure=label, model_id="rfsv",
                        horizon_sessions=h, horizon_years=hy, drift=float(diag["mu"]),
                        drift_convention="simple_per_session", seed=diag.get("seed"), point_in_time=False,
                        lookahead=None, reason="non_markov_no_history", n_paths=int(ds.size), n_invalid=n_bad,
                        diagnostics=out_diag)


def shocks_from_heston(paths: Any, *, underlying: str, S0: float, horizon_sessions: int,
                       horizon_years: float) -> PShockSample:
    """Relative spot shocks ds = S_T / S0 − 1 of Heston P paths (``models.heston.HestonPaths``; duck-typed).

    ``paths.measure`` must be a P label (Q-labelled paths raise naming ``paths``). ``S0`` is required (the
    paths do not record it) and must equal ``paths.S[:, 0]`` at rtol 1e-15 when the paths were stored
    (``store="full"``), else raises naming ``S0``. |horizon_years − paths.times[−1]| > 1e-12·max(1, T)
    raises naming ``horizon_years``; ``horizon_sessions`` is recorded, not converted. ``v_T`` is carried for
    reporting only (VR5). Not point in time ("origin_state_unverified": P8 cannot check that v0 is the as-of
    state). Drift: continuous per year (``paths.mu``). Returns ``PShockSample``.
    """
    und = _underlying(underlying)
    h = _sessions(horizon_sessions)
    hy = _years(horizon_years)
    label = _p_label(_attr(paths, "measure", "paths"), "paths")
    s0 = _real(S0, "S0")
    if not s0 > 0.0:
        raise ValueError(f"S0 must be > 0, got {s0!r}")
    S_T = np.asarray(_attr(paths, "S_T", "paths"), dtype=np.float64)
    if S_T.ndim != 1 or S_T.size == 0:
        raise ValueError(f"paths.S_T must be a non-empty 1-D array, got shape {S_T.shape}")
    times = np.asarray(_attr(paths, "times", "paths"), dtype=np.float64)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("paths.times must be a non-empty 1-D array of years")
    T = float(times[-1])
    if abs(hy - T) > _HORIZON_TOL * max(1.0, abs(T)):
        raise ValueError(f"horizon_years {hy!r} differs from the paths' horizon times[-1] = {T!r} "
                         "(tolerance 1e-12 max(1, T)); one session is never silently 1/252 of a year (VR4)")
    S = _attr(paths, "S", "paths")
    if S is not None:
        S = np.asarray(S, dtype=np.float64)
        first = S[:, 0]
        if not np.all(np.abs(first - s0) <= _RTOL_MATCH * s0):
            raise ValueError(f"S0 {s0!r} is not the paths' initial price S[:, 0] (e.g. {float(first[0])!r}; "
                             "rtol 1e-15)")
    v_T = _attr(paths, "v_T", "paths")
    v_T = None if v_T is None else np.asarray(v_T, dtype=np.float64)
    mu = _real(_attr(paths, "mu", "paths"), "paths.mu")
    with np.errstate(all="ignore"):
        ds = S_T / s0 - 1.0
    ds, n_bad, _ = _clean_shocks(ds)
    diag = dict(getattr(paths, "diagnostics", {}) or {})
    prm = getattr(paths, "params", None)
    p_rec = {k: float(getattr(prm, k)) for k in ("kappa", "theta", "xi", "rho", "v0")
             if prm is not None and hasattr(prm, k)}
    out_diag = {"source": "heston", "generator": diag, "S0": s0, "T": T, "params": p_rec,
                "params_measure": getattr(prm, "measure", None), "scheme": getattr(paths, "scheme", None),
                "v_T": "reporting only (VR5): joint (S, v) revaluation is deferred",
                "shock": "S_T / S0 - 1"}
    return PShockSample(underlying=und, spot_shocks=ds, v_T=v_T, distribution_measure=label, model_id="heston",
                        horizon_sessions=h, horizon_years=hy, drift=mu, drift_convention="continuous_annual",
                        seed=diag.get("seed"), point_in_time=False, lookahead=None,
                        reason="origin_state_unverified", n_paths=int(ds.size), n_invalid=n_bad,
                        diagnostics=out_diag)


# ============================================================================ estimators (VR6)

def _one_alpha(xs: np.ndarray, a: float, c: float) -> dict[str, Any]:
    """Estimates at one alpha on an ascending finite sample xs (n >= 1)."""
    n = int(xs.size)
    k = max(1, math.ceil(n * a))
    var = -float(xs[k - 1])
    m = n * a
    fl = math.floor(m)
    acc = float(np.sum(xs[:fl])) if fl > 0 else 0.0
    if m > fl:
        acc += (m - fl) * float(xs[fl])
    es = -acc / m
    lo = int(stats.binom.ppf(0.5 * (1.0 - c), n, a))
    hi = int(stats.binom.ppf(0.5 * (1.0 + c), n, a)) + 1
    lr, ur = max(1, lo), min(n, hi)
    coverage = float(stats.binom.cdf(ur - 1, n, a) - stats.binom.cdf(lr - 1, n, a))
    tail = -xs[:k]
    v = float(tail[-1])
    tm = float(np.mean(tail))
    var_t = float(np.sum((tail - tm) ** 2)) / max(k - 1, 1)
    es_se = math.sqrt((var_t + (1.0 - a) * (tm - v) ** 2) / (n * a))
    return {"var": var, "es": es, "var_ci": (-float(xs[ur - 1]), -float(xs[lr - 1])), "es_se": es_se,
            "k": k, "ranks": (lr, ur), "coverage": coverage}


def _estimate(pnl: np.ndarray, alphas: tuple[float, ...], on_nan: str, c: float) -> dict[str, Any]:
    n = int(pnl.size)
    finite = np.isfinite(pnl)
    n_nan = n - int(np.count_nonzero(finite))
    nan = float("nan")
    if n_nan and on_nan == "propagate":
        code, xs = "nan_pnl_propagated", None
    elif n_nan == n:
        code, xs = "no_finite_pnl", None
    else:
        code, xs = "ok", np.sort(pnl[finite])
    res: dict[str, Any] = {"alpha": alphas, "var": {}, "es": {}, "var_ci": {}, "es_se": {}, "var_ci_ranks": {},
                           "ci_coverage": {}, "ci_level": c, "n_scenarios": n,
                           "n_used": 0 if xs is None else int(xs.size), "n_invalid": n_nan, "on_nan": on_nan,
                           "code": code,
                           "method": "VaR -X_(ceil(n alpha)) (inverted_cdf); ES Acerbi-Tasche; VaR CI binomial "
                                     "order statistics; ES asymptotic SE"}
    for a in alphas:
        if xs is None:
            res["var"][a] = res["es"][a] = res["es_se"][a] = res["ci_coverage"][a] = nan
            res["var_ci"][a] = (nan, nan)
            res["var_ci_ranks"][a] = None
            continue
        one = _one_alpha(xs, a, c)
        res["var"][a], res["es"][a], res["es_se"][a] = one["var"], one["es"], one["es_se"]
        res["var_ci"][a], res["var_ci_ranks"][a] = one["var_ci"], one["ranks"]
        res["ci_coverage"][a] = one["coverage"]
    return res


def var_es(pnl: Any, *, alpha: Any = _DEFAULT_ALPHAS, on_nan: str = "exclude") -> Mapping[str, Any]:
    """VR6 estimators of a P&L sample (losses positive; alpha the tail probability, each in (0, 0.5)).

    Returns a read-only mapping: ``alpha`` (tuple), and per alpha (keys the alpha floats) ``var``
    (−X_(⌈nα⌉)), ``es`` (Acerbi-Tasche), ``var_ci`` (loss-space (lo, hi) at ``ci_level`` 0.95 from binomial
    order statistics), ``var_ci_ranks`` (1-based (l, u)), ``ci_coverage`` (exact), ``es_se`` (asymptotic
    MC SE); plus ``ci_level``, ``n_scenarios``, ``n_used``, ``n_invalid`` (NaN cells), ``on_nan``, ``code``
    ("ok", "nan_pnl_propagated", "no_finite_pnl": estimates NaN) and ``method``. ``on_nan="exclude"`` drops
    NaN cells and counts them; "propagate" gives NaN estimates when any cell is NaN. ±inf raises (D-inf).
    Outside R1. Units: those of ``pnl``.
    """
    x = _pnl_vector(pnl)
    return _freeze(_estimate(x, _alphas(alpha), _on_nan(on_nan), 0.95))


# ============================================================================ the report

_VAR_UNITS: Mapping[str, str] = MappingProxyType({
    "alpha": "tail probability (0.01 = 99% VaR)",
    "var": f"{_CUR}: VaR per alpha, losses positive",
    "es": f"{_CUR}: expected shortfall per alpha (Acerbi-Tasche), losses positive",
    "var_ci": f"{_CUR}: (lo, hi) distribution-free VaR CI per alpha at ci_level",
    "es_se": f"{_CUR}: asymptotic MC standard error of ES per alpha",
    "ci_level": "probability (confidence of the VaR CI)",
    "n_scenarios": "count of sample paths",
    "n_invalid": "count of scenarios with a NaN P&L (invalid sample paths and revaluation NaN cells)",
    "var_taylor": f"{_CUR}: VaR of the Taylor explain at each engine level, per alpha",
    "es_taylor": f"{_CUR}: ES of the Taylor explain at each engine level, per alpha",
    "taylor_error": f"{_CUR}: var_taylor[L][alpha] − var[alpha]",
    "horizon_sessions": "sessions of the generator's clock",
    "horizon_years": "ACT/365F years (the tau roll)",
    "drift": "per drift_convention (see PShockSample.units)",
    "financing_component": f"{_CUR}: −base_value·(e^(r·horizon_years) − 1) when financing is 'premium', else 0",
    "transaction_costs": f"{_CUR}: declared 0 (not modelled)",
    "base_value": f"{_CUR}: Σ N V(base) at the snapshot",
    "pnl": f"{_CUR}: full-revaluation P&L per scenario incl. the financing component (NaN = invalid)",
    "pnl_taylor": f"{_CUR}: Taylor P&L per scenario per engine level incl. the financing component",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VaRResult:
    """VaR / ES of a book on a P shock sample (module docstring for equations, labels and limitations).

    Per-alpha mappings (keys the alpha floats): var, es, var_ci ((lo, hi)), es_se; var_taylor / es_taylor /
    taylor_error: {level: {alpha: value}} for the requested engine levels. Mixed labels in ``measures``
    (field → (distribution label, *pricing measures)); no single ``measure``. ``pnl`` (n,) and ``pnl_taylor``
    {level: (n,)} are the scenario P&L arrays (read-only; NaN = invalid). ``to_record()`` gives a JSON-ready
    row with its labels. Outside R1.
    """

    alpha: tuple[float, ...]
    var: Mapping[float, float]
    es: Mapping[float, float]
    var_ci: Mapping[float, tuple[float, float]]
    es_se: Mapping[float, float]
    ci_level: float
    n_scenarios: int
    n_invalid: int
    distribution_measure: str
    pricing_measures: tuple[str, ...]
    measures: Mapping[str, tuple[str, ...]]
    method: str
    taylor_levels: tuple[str, ...]
    var_taylor: Mapping[str, Mapping[float, float]]
    es_taylor: Mapping[str, Mapping[float, float]]
    taylor_error: Mapping[str, Mapping[float, float]]
    horizon_sessions: int
    horizon_years: float
    drift: float
    drift_convention: str
    financing: str
    financing_component: float
    transaction_costs: float
    base_value: float
    seed: Any
    point_in_time: bool
    lookahead: str | None
    reason: str | None
    underlying: str
    model_id: str
    pnl: np.ndarray
    pnl_taylor: Mapping[str, np.ndarray]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "distribution_measure", _p_label(self.distribution_measure, "distribution_measure"))
        put(self, "pricing_measures", tuple(validate_measure(m) for m in self.pricing_measures))
        meas = {}
        for k, labs in dict(self.measures).items():
            if not hasattr(self, k):
                raise ValueError(f"VaRResult.measures key {k!r} names no field")
            meas[k] = tuple(validate_measure(x) for x in labs)
        put(self, "measures", MappingProxyType(meas))
        if self.financing not in FINANCING:
            raise ValueError(f"financing must be one of {FINANCING}, got {_short(self.financing)}")
        if self.method not in VAR_METHODS:
            raise ValueError(f"method must be one of {VAR_METHODS}, got {_short(self.method)}")
        for name in ("ci_level", "horizon_years", "drift", "financing_component", "transaction_costs",
                     "base_value"):
            put(self, name, float(getattr(self, name)))
        for name in ("n_scenarios", "n_invalid", "horizon_sessions"):
            put(self, name, int(getattr(self, name)))
        put(self, "alpha", tuple(float(a) for a in self.alpha))
        put(self, "taylor_levels", tuple(self.taylor_levels))
        for name in ("var", "es", "var_ci", "es_se", "var_taylor", "es_taylor", "taylor_error"):
            put(self, name, _freeze(dict(getattr(self, name))))
        put(self, "pnl", _ro(self.pnl))
        put(self, "pnl_taylor", MappingProxyType({k: _ro(v) for k, v in dict(self.pnl_taylor).items()}))
        put(self, "point_in_time", bool(self.point_in_time))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))

    def to_record(self) -> dict[str, Any]:
        """JSON-ready persistence row (alpha keys as strings ``format(alpha, "g")``; NaN -> None; no
        scenario arrays) with its labels (``measures``, ``distribution_measure``, ``pricing_measures``)."""

        def per_alpha(m: Mapping[float, Any]) -> dict[str, Any]:
            return {format(a, "g"): _jsonable(v) for a, v in m.items()}

        def per_level(m: Mapping[str, Mapping[float, Any]]) -> dict[str, Any]:
            return {lev: per_alpha(v) for lev, v in m.items()}

        return {
            "kind": "VaRResult", "underlying": self.underlying, "model_id": self.model_id,
            "alpha": [float(a) for a in self.alpha], "var": per_alpha(self.var), "es": per_alpha(self.es),
            "var_ci": per_alpha(self.var_ci), "es_se": per_alpha(self.es_se), "ci_level": self.ci_level,
            "n_scenarios": self.n_scenarios, "n_invalid": self.n_invalid, "method": self.method,
            "taylor_levels": list(self.taylor_levels), "var_taylor": per_level(self.var_taylor),
            "es_taylor": per_level(self.es_taylor), "taylor_error": per_level(self.taylor_error),
            "horizon_sessions": self.horizon_sessions, "horizon_years": self.horizon_years,
            "drift": self.drift, "drift_convention": self.drift_convention, "financing": self.financing,
            "financing_component": self.financing_component, "transaction_costs": self.transaction_costs,
            "base_value": _jsonable(self.base_value), "seed": _jsonable(self.seed),
            "point_in_time": self.point_in_time, "lookahead": self.lookahead, "reason": self.reason,
            "distribution_measure": self.distribution_measure,
            "pricing_measures": list(self.pricing_measures),
            "measures": {k: list(v) for k, v in self.measures.items()},
            "units": {k: v for k, v in self.units.items() if k not in ("pnl", "pnl_taylor")},
        }


def _taylor_levels(x: Any) -> tuple[str, ...]:
    if isinstance(x, (str, bytes)) or not isinstance(x, (list, tuple)):
        raise ValueError(f"taylor_levels must be a tuple drawn from {TAYLOR_LEVELS} (() = full only), got "
                         f"{_short(x)}")
    out = tuple(x)
    bad = [v for v in out if v not in TAYLOR_LEVELS]
    if bad:
        raise ValueError(f"taylor_levels must be drawn from the exposure engine levels {TAYLOR_LEVELS}, got "
                         f"{bad} (no delta-only level exists)")
    if len(set(out)) != len(out):
        raise ValueError(f"taylor_levels must hold distinct levels, got {out}")
    return out


def _check_book(book: Book, sample: PShockSample, policy: PricingPolicy) -> None:
    unds = sorted(set(book.underlying_id.tolist()))
    if unds != [sample.underlying]:
        others = [u for u in unds if u != sample.underlying]
        raise ValueError(f"book: the sample covers underlying {sample.underlying!r} only, but the book holds "
                         f"positions on {others or unds}; one sample drives one underlying (VR8: no silent "
                         "hold-fixed, joint multi-asset P generators are deferred)")
    specs = policy.resolve(book)
    opt = book.is_option
    for i in np.flatnonzero(opt).tolist():
        s = specs[i]
        if s is not None and s.vol_basis != "bs_iv":
            raise ValueError(f"book: position_id {str(book.position_id[i])!r} is priced on vol basis "
                             f"{s.vol_basis!r} (vega_kind {s.vega_kind!r}); P-scenario VaR revalues BS-IV rows "
                             "only (VR5: a model-parameter vol has no per-scenario state input; joint (S, v) "
                             "Heston revaluation is deferred)")


def _fit_origin_check(sample: PShockSample, snapshot: MarketSnapshot) -> dict[str, Any]:
    """Compare the sample's GARCH fit origin (a session date) with the as-of session (R3-HV-01)."""
    as_of_day = np.datetime64(snapshot.as_of, "D")
    out: dict[str, Any] = {"as_of_session": str(as_of_day),
                           "rule": "fit origin (last data session) <= UTC date of snapshot.as_of"}
    fit_d = sample.diagnostics.get("fit")
    if fit_d is None:
        out.update(status="no_fit", fit_origin=None)
        return out
    origin = fit_d.get("origin")
    if isinstance(origin, (np.datetime64, datetime.date)):
        day = np.datetime64(origin, "D")
        if np.isnat(day):
            out.update(status="origin_unverified", fit_origin=None)
            return out
        out.update(fit_origin=str(day), status="after_as_of" if day > as_of_day else "ok")
        return out
    out.update(status="origin_unverified", fit_origin=None if origin is None else str(origin),
               note="the fit's origin is not a session date (a fit on a bare array has an integer index); "
                    "its data cannot be checked against the as-of date")
    return out


_PROBE_RTOL = 1e-10


def _later_level_taylor(book: Book, snapshot: MarketSnapshot, shocks: np.ndarray, policy: PricingPolicy,
                        level: str, h: float, source: str) -> tuple[Any, np.ndarray, str]:
    """Taylor P&L of a second or later level without a second full revaluation (R3-HV-04).

    With vol shocks 0 and r, q held, every engine Taylor term is a polynomial of degree <= 2 in the relative
    shock ds (Δ·S·ds, ½Γ·S²·ds², Θ·h, charm·S·ds·h), so the book's Taylor P&L is c0 + c1·ds + c2·ds². One
    engine call on the probe shocks (−2a, −a, 0, a, 2a), a = the largest |ds| of the sample clipped to
    [1e-4, 0.45], gives c0, c1, c2 by central differences at (−a, 0, a); the quadratic must reproduce the
    engine at ±2a (rtol 1e-10 of the probe scale), else (or with a non-finite probe value) the whole sample is
    revalued by a direct call at that level. Returns (engine result for diagnostics, Taylor cells, how)."""
    a = float(min(0.45, max(1e-4, np.max(np.abs(shocks)))))
    probe = np.array([-2.0 * a, -a, 0.0, a, 2.0 * a])
    pr = revalue_scenarios(book, snapshot, spot_shocks=probe, vol_shocks=np.zeros(probe.size), policy=policy,
                           taylor_level=level, horizon=h, shock_source=source)
    t = np.asarray(pr.taylor, dtype=np.float64)
    if np.all(np.isfinite(t)):
        c0 = t[2]
        c1 = (t[3] - t[1]) / (2.0 * a)
        c2 = (t[3] + t[1] - 2.0 * t[2]) / (2.0 * a * a)
        fit = c0 + c1 * probe + c2 * probe * probe
        scale = max(float(np.max(np.abs(t))), 1e-300)
        if np.all(np.abs(fit - t) <= _PROBE_RTOL * scale):
            return pr, c0 + shocks * (c1 + c2 * shocks), "quadratic in ds from 5 probe shocks"
    full = revalue_scenarios(book, snapshot, spot_shocks=shocks, vol_shocks=np.zeros(shocks.size), policy=policy,
                             taylor_level=level, horizon=h, shock_source=source)
    return full, np.asarray(full.taylor, dtype=np.float64), "full sample: probe not quadratic or not finite"


def var_report(book: Book, snapshot: MarketSnapshot, sample: PShockSample, *, financing: str,
               alpha: Any = _DEFAULT_ALPHAS, method: str = "full", taylor_levels: Any = TAYLOR_LEVELS,
               policy: PricingPolicy | None = None, ci_level: float = 0.95,
               on_nan: str = "exclude") -> VaRResult:
    """VaR / ES of ``book`` at ``snapshot`` over the sample's horizon (module docstring).

    One ``revalue_scenarios(book, snapshot, spot_shocks=<finite sample shocks>, vol_shocks=0,
    horizon=sample.horizon_years, shock_source=sample.distribution_measure, taylor_level=L)`` call at the
    first level L of ``taylor_levels`` (subset of ("A", "B"); () = one call with no Taylor) gives the full
    P&L and that level's Taylor P&L. A later level's Taylor P&L is the engine's quadratic in ds recovered
    from one 5-shock probe call (``_later_level_taylor``; a direct full-sample call when the probe check
    fails), so the full sample is revalued once. ``financing`` ("none" | "premium", required) adds
    −base_value·(e^{r·h} − 1) to every scenario P&L (r = ``snapshot.rate``); transaction costs are declared 0. A book on another underlying or
    with a non-"bs_iv" row raises naming ``book``; ``sample.v_T`` is ignored (diagnostics note). Returns
    ``VaRResult``.
    """
    if not isinstance(book, Book):
        raise ValueError(f"book must be a dlab.exposure.book.Book, got {type(book).__name__}")
    if not isinstance(snapshot, MarketSnapshot):
        raise ValueError(f"snapshot must be a dlab.core.MarketSnapshot, got {type(snapshot).__name__}")
    if not isinstance(sample, PShockSample):
        raise ValueError(f"sample must be a PShockSample (shocks_from_garch / _rfsv / _heston), got "
                         f"{type(sample).__name__}")
    if financing not in FINANCING:
        raise ValueError(f"financing must be declared: one of {FINANCING} (VR7), got {_short(financing)}")
    if method not in VAR_METHODS:
        raise ValueError(f"method must be one of {VAR_METHODS} (full revaluation), got {_short(method)}")
    levels = _taylor_levels(taylor_levels)
    if policy is None:
        policy = PricingPolicy()
    elif not isinstance(policy, PricingPolicy):
        raise ValueError(f"policy must be a PricingPolicy or None, got {type(policy).__name__}")
    alphas = _alphas(alpha)
    c = _ci_level(ci_level)
    on_nan = _on_nan(on_nan)
    _check_book(book, sample, policy)
    origin_check = _fit_origin_check(sample, snapshot)
    pit, reason, lookahead = sample.point_in_time, sample.reason, sample.lookahead
    if origin_check["status"] == "after_as_of":
        pit, reason = False, "fit_after_asof"
        if lookahead is None:
            lookahead = "fit_origin_after_as_of"
    ds = sample.spot_shocks
    valid = np.isfinite(ds)
    if not valid.any():
        raise ValueError(f"sample: every one of its {ds.size} paths is invalid (no finite spot shock)")
    shocks = ds[valid]
    zero = np.zeros(shocks.size)
    h = sample.horizon_years
    first_level = levels[0] if levels else "none"
    first = revalue_scenarios(book, snapshot, spot_shocks=shocks, vol_shocks=zero, policy=policy,
                              taylor_level=first_level, horizon=h, shock_source=sample.distribution_measure)
    results = {first_level: first}
    taylor_cells = {first_level: None if first.taylor is None else np.asarray(first.taylor, dtype=np.float64)}
    calls = [first_level]
    for lev in levels[1:]:
        results[lev], taylor_cells[lev], how = _later_level_taylor(book, snapshot, shocks, policy, lev, h,
                                                                   sample.distribution_measure)
        calls.append(f"{lev} ({how})")
    base = float(first.base_value)
    if financing == "premium":
        fin = -base * math.expm1(snapshot.rate * h)
    else:
        fin = 0.0
    n = ds.size
    pnl = np.full(n, np.nan)
    pnl[valid] = np.asarray(first.pnl, dtype=np.float64) + fin
    est = _estimate(pnl, alphas, on_nan, c)
    pnl_taylor: dict[str, np.ndarray] = {}
    var_t: dict[str, dict] = {}
    es_t: dict[str, dict] = {}
    err_t: dict[str, dict] = {}
    tay_diag: dict[str, Any] = {}
    for lev in levels:
        r = results[lev]
        t = np.full(n, np.nan)
        t[valid] = taylor_cells[lev] + fin
        pnl_taylor[lev] = t
        e = _estimate(t, alphas, on_nan, c)
        var_t[lev] = dict(e["var"])
        es_t[lev] = dict(e["es"])
        err_t[lev] = {a: e["var"][a] - est["var"][a] for a in alphas}
        tay_diag[lev] = {"n_invalid": e["n_invalid"], "code": e["code"],
                         "truncation": r.diagnostics.get("truncation"),
                         "taylor_nan_positions": list(r.diagnostics.get("taylor_nan_positions", ())),
                         "taylor_missing": list(r.diagnostics.get("taylor_missing", ()))}
    dist = sample.distribution_measure
    pricing = tuple(first.measures)
    mixed = (dist,) + pricing
    measures = {k: mixed for k in ("var", "es", "var_ci", "es_se", "pnl")}
    if levels:
        measures.update({k: mixed for k in ("var_taylor", "es_taylor", "taylor_error", "pnl_taylor")})
    measures.update({"base_value": pricing, "financing_component": pricing})
    notes = ["vol shocks 0: sticky-strike, implied vols held (VR5; no P-variance -> IV map)",
             "r and q held over the horizon; transaction costs declared 0 (VR7)"]
    if sample.v_T is not None:
        notes.append(_V_T_NOTE)
    rd = first.diagnostics
    diagnostics = {
        "notes": notes, "financing_booked": financing == "premium", "rate": float(snapshot.rate),
        "transaction_costs_declared": 0.0, "n_invalid_sample": int(sample.n_invalid),
        "n_nan_pnl_revaluation": int(np.count_nonzero(np.isnan(np.asarray(first.pnl, dtype=np.float64)))),
        "code": est["code"], "on_nan": on_nan, "n_used": est["n_used"],
        "var_ci_ranks": est["var_ci_ranks"], "ci_coverage": est["ci_coverage"],
        "estimators": est["method"], "taylor": tay_diag,
        "taylor_level_components": {"A": "delta, gamma, vega, theta (vega term 0: no vol shock)",
                                    "B": "A + rho, epsilon, vanna, volga, charm (rho, epsilon, vanna, volga "
                                         "terms 0: r, q and vols held)"},
        "revaluation": {"calls": list(calls), "seed": rd.get("seed"), "tau_source": rd.get("tau_source"),
                        "n_engine_errors": int(rd.get("n_engine_errors", 0)),
                        "n_invalid_cells": int(np.sum(first.n_invalid)),
                        "as_of": str(snapshot.as_of), "shock_source": first.shock_source,
                        "vol_move": first.vol_move},
        "sample": {"model_id": sample.model_id, "reason": sample.reason,
                   "generator_source": sample.diagnostics.get("source")},
        "point_in_time_rule": "inherited from the sample (VR3 / VR3b); False with reason 'fit_after_asof' "
                              "when the fit's origin date is after the as-of session",
        "fit_origin_check": origin_check,
    }
    return VaRResult(
        alpha=alphas, var=est["var"], es=est["es"], var_ci=est["var_ci"], es_se=est["es_se"], ci_level=c,
        n_scenarios=n, n_invalid=est["n_invalid"], distribution_measure=dist, pricing_measures=pricing,
        measures=measures, method=method, taylor_levels=levels, var_taylor=var_t, es_taylor=es_t,
        taylor_error=err_t, horizon_sessions=sample.horizon_sessions, horizon_years=h, drift=sample.drift,
        drift_convention=sample.drift_convention, financing=financing, financing_component=fin,
        transaction_costs=0.0, base_value=base, seed=sample.seed, point_in_time=pit,
        lookahead=lookahead, reason=reason, underlying=sample.underlying,
        model_id=sample.model_id, pnl=pnl, pnl_taylor=pnl_taylor, units=_VAR_UNITS, diagnostics=diagnostics)
