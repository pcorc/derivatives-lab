"""Delta-hedged option P&L studies and log-contract replication on the P3 hedged-P&L ledger.

Purpose
    The variance-swap "buy-low-sell-high machine" (SPEC_variance_swaps §3.5, §6.5) and the
    Black-Scholes (1973) discrete-hedge study (v2 §6.5) on one engine: a self-financed, discretely
    rebalanced delta hedge simulated on physical (P-labelled) paths with an EXPLICIT drift μ, run by
    the single hedging ledger ``dlab.attribution.variance.hedged_pnl_ledger`` (decision V14: no
    second ledger). This module adds the exact expectation of the ledger's gamma-theta accumulator,
    an opt-in per-path gamma / allowance split, the rebalance-frequency error study and the
    log-contract replication of realized variance.

API
    expected_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, right="call",
                         N=1.0, discount="fv") -> AccumulatorExpectation                    [M]
    continuous_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, right="call", N=1.0,
                           discount="fv") -> AccumulatorExpectation                         [M]
    option_hedge_sim(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, n_paths,
                     right="call", N=1.0, cost_rate=0.0, discount="fv", model="gbm", lam=None,
                     mu_j=None, delta=None, antithetic=False, seed=DEFAULT_SEED, measure="P",
                     decompose=False) -> HedgeSimResult                                     [M]
    hedge_error_study(S0, K, T, r, q, sigma_implied, *, mus, sigma_real, n_rebalances, n_paths,
                      right="call", N=-1.0, cost_rate=0.0, discount="fv", nested=True,
                      seed=DEFAULT_SEED) -> HedgeErrorStudy                    [X]; Derman-Kamal [H]
    log_contract_replication(paths, T, *, forward_adjusted=False, r=None, q=None)
                      -> LogContractReplication                                             [M]

Equations (t_i = i·Δt, Δt = T/n, t_0 = 0; Γ_I = BS gamma at σ_I and remaining life τ_i = T − t_i;
R_i = (S_{i+1} − S_i)/S_i; x_i = ln(S_{i+1}/S_i); N signed number of options, long N > 0)
    Ledger accumulator (GV-14; the P3 ledger, unchanged):
        acc = Σ_i e^{r(T − t_{i+1})}·½N·Γ_I(S_i, τ_i)·S_i²·[R_i² − σ_I²Δt]
    Exact expectation under GBM with price drift μ and vol σ_r (E[R_i² | S_i] does not depend on S_i):
        E[acc] = Σ_i e^{r(T − t_{i+1})}·½N·E[Γ_I S²](t_i)·(e^{(2μ+σ_r²)Δt} − 2e^{μΔt} + 1 − σ_I²Δt)
        E^P[Γ_I(S_t, τ)S_t²] = e^{−qτ}·S0·e^{μt}·φ(d̃)/s,  s² = σ_I²τ + σ_r²t,
            d̃ = [ln(S0/K) + (μ + σ_r²/2)t + (r − q + σ_I²/2)τ]/s
        (the ERRATA VS-15 clarification form e^{−qτ}S0e^{(μ−σ_r²/2)t}·exp((b² − 2αβb − α²)/(2(1+β²)))
        /(a√(2π(1+β²))), a = σ_I√τ, b = σ_r√t, rewritten by completing the square: a√(1+β²) = s and
        the exponent is b²/2 − (αa + b²)²/(2s²); one Gaussian factor, no overflow-prone pieces.)
        The step factor is evaluated as expm1((2μ+σ_r²)Δt) − 2·expm1(μΔt) − σ_I²Δt.
    Continuous limit: ½N·∫_0^T e^{r(T−t)}E[Γ_I S_t²](σ_r² − σ_I²)dt, by scipy quad after the change of
        variable t = T − u² (removes the integrable 1/√(T − t) peak when σ_r = 0). "pv" multiplies
        either by e^{−rT}.
    Gamma / allowance split (decompose=True; SPEC_variance_swaps §6.5, VS.C09), in the ledger's
        discount mode, Γ_I re-evaluated with ``greeks.bsm`` at exactly the ledger's inputs:
        gamma_term = Σ_i e^{r(t_n − t_{i+1})}·½N·Γ_I,i·S_i²·R_i²
        allowance_term = −Σ_i e^{r(t_n − t_{i+1})}·½N·Γ_I,i·S_i²·σ_I²Δt_i
        gamma_term + allowance_term = ledger.accumulator; residual = ledger.difference. There is no
        separate carry term: the r and q financing is inside the self-financed P&L and absorbed in
        the allowance through the BS theta (PDE), GP-03.
    Hedge-error study (per μ and n): mean and SE of the P&L; sd (ddof 1); SE of the sd
        sd·√((κ − 1)/(4n_paths)), κ the sample kurtosis (non-excess, central moments; asymptotically
        exact; the normal-theory sd/√(2(n_paths − 1)) understates it for the leptokurtic hedge P&L
        and is kept in diagnostics only); slope = least-squares slope of ln sd on ln Δt; Derman-Kamal
        [H] sd ≈ √(π/4)·σ_I·vega_BS·|N|/√n (meaningful at σ_r = σ_I). vega_BS is the present-value
        Black-Scholes vega, so the ``derman_kamal`` field (the contract formula) is on the PV basis
        (value at t0 = 0) whatever ``discount``; ``diagnostics["derman_kamal_on_sd_basis"]`` is the
        same reference on the sd's basis (× e^{rT} for "fv", the ledger's growth from t0 to T).
    C7 invariant (BS-73 short-option hedger, σ_r = σ_I, no costs, μ = r − q): E^Q[P&L] = 0 exactly at
        every Δt, for any r and q. The P3 ledger credits the dividend owed on the short hedge in kind,
        −N·Δ_i·S_{i+1}·expm1(qΔt) (bought back at the step-end price), so the hedge is exactly
        self-financing. (Before the Phase 5 review it used the step-start price S_i, which left
        E^Q[P&L] = N·Σ_i e^{r(T−t_{i+1})}·E^Q[Δ_i S_i]·(e^{(r−q)Δt} − 1)(e^{qΔt} − 1) = O(Δt) for
        q ≠ 0, r ≠ q; review finding R2-VS-01, fixed in the ledger.)
    Log contract (VS.C10): replicated = (2/T)[Σ R_i − ln(S_T/S_0)] (dynamic 2/(T·S_t) shares, left
        point, plus a static short (2/T) log contract); discrete_rv = (1/T)Σx_i². Pathwise
        replicated − discrete_rv = (1/T)Σ[2(e^{x_i} − 1 − x_i) − x_i²] for ANY drift (VS-17).
        forward_adjusted: F_t = S_t e^{(r−q)(T−t)}, R^F_i = (F_{i+1} − F_i)/F_i, static leg
        (2/T)ln(F_T/F_0). Error vs discrete RV is O(Δt); vs the continuous σ² it is O(√Δt) (VS-07).

Units
    Prices, spots, strikes, P&L, accumulators, gamma / allowance terms: currency with N applied
    ("fv": future value at T, the last path time; "pv": value at t0 = 0, × e^{−rT}). Derman-Kamal:
    currency with |N| applied, PV basis (value at t0 = 0) in either mode; its sd-basis copy is in
    the study's diagnostics. T, Δt,
    t: ACT/365F years; r, q, μ, σ: annualized continuous decimals. Log-contract quantities: decimal
    variance per year (the 1/T annualization of the paths' clock). accumulator_z and slope:
    dimensionless. Contract-unit (var pts / vol pts) conversion lives only in
    ``varswaps.conventions`` (decision V8); nothing here is in contract units.

Measures
    Hedge results (HedgeSimResult, HedgeErrorStudy, AccumulatorExpectation) carry the paths' P label
    ("P" default or "P-forecast:<model>"; a Q label raises, because the ledger evaluates a hedge on
    physical paths); the Greeks used are Black-Scholes Q quantities at σ_I, recorded as
    ``diagnostics["greeks_measure"] = "Q"``. LogContractReplication carries the paths' validated label,
    whatever it is: the identity is pathwise and holds under any drift (VS-17).

Randomness (R3)
    ``seed`` follows ``dlab._util.rng.make_rng`` (default 0; None draws and records entropy in
    ``diagnostics["seed"]``; a Generator is used as given). option_hedge_sim passes ``seed`` straight
    to the path engine. hedge_error_study (normative stream derivation, so the study replays):
    ``rng = make_rng(seed)``; nested=True: one child ``base = rng.spawn(1)[0]``, and every μ simulates
    with ``copy.deepcopy(base)`` (common random numbers across μ and, by subsampling, across n);
    nested=False: ``rng.spawn(n_mu·n_n)`` children, child ``a·n_n + b`` for (μ_a, n_b).

Path engine
    Every simulation uses ``dlab.models.paths.simulate_paths`` with the P label and the explicit μ (r
    and q recorded only): model "gbm" (scheme exact_log_euler; its draws equal
    ``dlab.data.synthetic.gbm_paths`` for an equal int seed or Generator, contract V3, so the streams
    documented above replay with either engine) or "merton" (scheme exact_merton_grid; Poisson counts
    and jump normals from the engine's spawned child streams). "abm" is refused here: the P3 ledger
    does not know the path model and would accept strictly positive arithmetic paths (V14).

Sources: Phase 5 interface contract §5 (and §0.3 V2, V3, V4, V14, §0.5, §12.4); SPEC_variance_swaps §3.5, §3.8,
    §4 (F3, F4), §6.5, §8 Phases 2-3, §9; SPEC_black_scholes_1973 v1 §4.2 (iii), v2 §6.5, §8 Phase 4;
    IMPLEMENTATION_PLAN.md §4 Phase 5 bullets 3 and 7, §5.3; catalog VS.C09, VS.C10, GP.C11, BS.C18;
    ERRATA VS-06, VS-07, VS-15 (with the Phase 5 clarification: closed form of E[Γ_I S²]), VS-17 (with
    its clarification), GV-14, BS-07 (with the Phase 5 clarification: E^Q[P&L] = 0 at μ = r with
    q = 0, no μ-invariance at finite Δt; with the ledger's step-end dividend credit it holds at
    μ = r − q for any q, see "C7 invariant" above), BS-16, BS "Claims verified correct" M8
    (sd slope ½);
    docs/conventions.md §7. Deviation (contract V2): ERRATA VS-15's correction says "add μ (default
    μ = r − q)"; the explicit-drift rule (conventions §7) overrides the default, so ``mu`` is required.

Limitations
    * No near-expiry gamma capping (P3 ledger behaviour): pathwise, ledger − accumulator converges like
      Δt^≈0.75, and the hedged P&L mean differs from E[acc] by an O(Δt) discretization term.
    * The E[acc] closed form is GBM-only (constant μ, σ_r, r, q, σ_I); for Merton paths the benchmark
      fields are NaN with ``benchmark_reason`` "gbm_only" (never a GBM number). On Merton paths the
      hedge uses Black-Scholes deltas at σ_I (a diffusion hedge: jumps are not hedged), so the P&L
      carries the jump risk the variance-swap literature attributes to the strip (ERRATA VS-09).
    * hedge_error_study simulates GBM paths only (its frozen signature has no model argument).
    * ``ledger.stderr`` treats paths as independent; under antithetic sampling use
      ``diagnostics["pnl_stderr"]`` / ``["accumulator_stderr"]`` (pair averages), which accumulator_z
      uses. accumulator_z is NaN with ``diagnostics["z_reason"]`` when that SE is zero, undefined or
      at rounding level (<= 64·n_steps·eps·max(|accumulator|, |E[acc]|): deterministic paths, e.g.
      σ_r = 0 at μ = 0, where a ratio of rounding errors would read as a large z).
    * decompose=True re-evaluates Γ_I on every cell (about twice the runtime; opt-in, §14 #35).
    * Constant implied vol, constant r and q, proportional costs only, European exercise; the
      Derman-Kamal sd is a heuristic ([H]) for σ_r = σ_I, on the PV basis.
    * Results are read-only at every level (mappings, sequences, arrays), including the wrapped
      ``LedgerResult``: HedgeSimResult.ledger is a read-only copy of the P3 object (arrays and
      diagnostics frozen; values unchanged).
"""
from __future__ import annotations

import copy
import dataclasses
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
from scipy import integrate

from .._util.arrays import _short
from .._util.rng import DEFAULT_SEED, make_rng
from ..core.result import validate_measure
from ..greeks import bsm as _bsm
from .conventions import _freeze

if TYPE_CHECKING:  # pragma: no cover
    from ..attribution.variance import LedgerResult

__all__ = [
    "AccumulatorExpectation", "expected_accumulator", "continuous_accumulator",
    "HedgeSimResult", "option_hedge_sim",
    "HedgeErrorStudy", "hedge_error_study",
    "LogContractReplication", "log_contract_replication",
    "HEDGE_MODELS",
]

#: path models option_hedge_sim accepts ("abm" is refused: an arithmetic path can go non-positive and
#: the lognormal hedge does not apply; the ledger itself would accept strictly positive ABM paths, V14)
HEDGE_MODELS = ("gbm", "merton")
_RIGHTS = ("call", "put")
_DISCOUNTS = ("fv", "pv")
_SQRT_2PI = math.sqrt(2.0 * math.pi)
_CHUNK_CELLS = 262_144          # Greek blocks of at most this many cells (as the P3 ledger)
_QUAD_RTOL_GATE = 1e-8          # continuous_accumulator: quad abserr above this relative level -> NaN
_SPAN_RTOL = 1e-12              # log_contract_replication: T must equal the path span to this level
_EPS = float(np.finfo(float).eps)
_Z_ROUNDING_FACTOR = 64.0       # accumulator_z: SE <= 64·n·eps·max(|acc|, |E[acc]|) is rounding noise
_WHEN = {"fv": "future value at T (the last path time)",
         "pv": "value at t0 = 0 (future value × e^(−rT))"}
_ENGINE = "dlab.models.paths.simulate_paths"


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _real(x: Any, name: str, *, lower: float | None = None, strict: bool = False) -> float:
    """A finite real scalar (bool, arrays, None, NaN and ±inf refused), optionally bounded below."""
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


def _choice(x: Any, name: str, options: tuple[str, ...]) -> str:
    if not isinstance(x, str) or x not in options:
        raise ValueError(f"{name} must be one of {options}, got {_short(x)}")
    return x


def _flag(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _p_label(label: Any, name: str) -> str:
    try:
        m = validate_measure(label)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None
    if not m.startswith("P"):
        raise ValueError(f"{name} must be a P label ('P' or 'P-forecast:<model>'): a hedge is "
                         f"evaluated on physical paths with an explicit drift (contract V14), got {m!r}")
    return m


def _ro_array(a: Any) -> np.ndarray:
    out = np.array(a, dtype=float, copy=True)
    out.setflags(write=False)
    return out


def _ro_mapping(d: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read-only deep copy (nested mappings, sequences and arrays too; review finding R2-VS-06)."""
    return _freeze(dict(d))


def _frozen_ledger(led: Any) -> Any:
    """A read-only copy of the P3 ``LedgerResult``: arrays copied non-writeable, diagnostics frozen
    deeply; values unchanged (its mean / stderr / units are already read-only mappings)."""
    if not dataclasses.is_dataclass(led):
        return led
    arrays = {name: _ro_array(getattr(led, name)) for name in ("pnl", "accumulator", "difference")}
    return dataclasses.replace(led, diagnostics=_ro_mapping(led.diagnostics), **arrays)


def _model_inputs(model: Any, lam: Any, mu_j: Any, delta: Any) -> tuple[str, dict[str, float]]:
    if model == "abm":
        raise ValueError("model='abm' is refused: arithmetic paths are not lognormal and can go "
                         "non-positive; the lognormal delta hedge and the E[acc] benchmark do not apply "
                         "(contract V14; the ledger itself does not check the path model)")
    model = _choice(model, "model", HEDGE_MODELS)
    given = {"lam": lam, "mu_j": mu_j, "delta": delta}
    if model == "gbm":
        for name, v in given.items():
            if v is not None:
                raise ValueError(f"{name} is a Merton jump parameter and must be None for model='gbm', "
                                 f"got {_short(v)}")
        return model, {}
    jumps = {}
    for name, v in given.items():
        if v is None:
            raise ValueError(f"{name} is required for model='merton' (lam, mu_j and delta explicit)")
        jumps[name] = _real(v, name, lower=None if name == "mu_j" else 0.0)
    return model, jumps


# --------------------------------------------------------------------------------------------- #
# E[accumulator]
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class AccumulatorExpectation:
    """Exact E^P of the ledger accumulator: ``value`` (Python float), ``per_step`` (n_steps,) terms
    for ``kind="discrete"`` (None for "continuous"), the P label, units and diagnostics."""

    value: float
    per_step: np.ndarray | None
    kind: str
    measure: str = "P"
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", _p_label(self.measure, "AccumulatorExpectation.measure"))
        _choice(self.kind, "AccumulatorExpectation.kind", ("discrete", "continuous"))
        object.__setattr__(self, "value", float(self.value))
        if self.per_step is not None:
            object.__setattr__(self, "per_step", _ro_array(self.per_step))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _ro_mapping(self.diagnostics))


def _hedge_market(S0, K, T, r, q, sigma_implied, mu, sigma_real, N, right, discount):
    return dict(
        S0=_real(S0, "S0", lower=0.0, strict=True), K=_real(K, "K", lower=0.0, strict=True),
        T=_real(T, "T", lower=0.0, strict=True), r=_real(r, "r"), q=_real(q, "q"),
        sigma_implied=_real(sigma_implied, "sigma_implied", lower=0.0, strict=True),
        mu=_real(mu, "mu (explicit physical price drift; no default)"),
        sigma_real=_real(sigma_real, "sigma_real", lower=0.0), N=_real(N, "N"),
        right=_choice(right, "right", _RIGHTS), discount=_choice(discount, "discount", _DISCOUNTS))


def _e_gamma_s2(t, S0, K, T, r, q, sig_i, mu, sig_r):
    """E^P[Γ_I(S_t, T − t)·S_t²] for GBM S (drift μ, vol σ_r); vectorized over t in [0, T)."""
    t = np.asarray(t, dtype=float)
    tau = T - t
    s = np.sqrt(sig_i * sig_i * tau + sig_r * sig_r * t)
    d = (math.log(S0 / K) + (mu + 0.5 * sig_r * sig_r) * t + (r - q + 0.5 * sig_i * sig_i) * tau) / s
    return S0 * np.exp(-q * tau + mu * t - 0.5 * d * d) / (s * _SQRT_2PI)


def _acc_units(m: dict[str, Any], kind: str) -> dict[str, str]:
    when = _WHEN[m["discount"]]
    return {"value": f"currency (N applied), {when}: E^P of the ledger accumulator "
                     f"({'Σ over the n_steps rebalancing dates' if kind == 'discrete' else 'Δt → 0 limit'})",
            "per_step": f"currency (N applied), {when}: the term of each date t_i (None if continuous)"}


def _acc_diagnostics(m: dict[str, Any], kind: str, **extra) -> dict[str, Any]:
    d = {"kind": kind, "S0": m["S0"], "K": m["K"], "T": m["T"], "r": m["r"], "q": m["q"],
         "sigma_implied": m["sigma_implied"], "mu": m["mu"], "sigma_real": m["sigma_real"], "N": m["N"],
         "right": m["right"], "discount": m["discount"], "greeks_measure": "Q",
         "drift": "explicit physical price drift mu: E[S_t] = S0 exp(mu t) (conventions §7)",
         "method": "closed form of E[Gamma_I S^2] (ERRATA VS-15 clarification, completed square)"}
    d.update(extra)
    return d


def expected_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, right="call",
                         N=1.0, discount="fv") -> AccumulatorExpectation:
    """Exact E^P of ``hedged_pnl_ledger``'s accumulator on ``n_steps`` equal steps from t0 = 0.

    GBM paths with price drift ``mu`` (required, no default) and vol ``sigma_real``; Black-Scholes
    gamma at ``sigma_implied``; ``N`` signed options; ``discount`` "fv" (at T) or "pv" (× e^{−rT}).
    Gamma does not depend on ``right`` (validated and recorded only). Scalars only; ValueError naming
    the argument for invalid input. See the module docstring for the closed form.
    """
    m = _hedge_market(S0, K, T, r, q, sigma_implied, mu, sigma_real, N, right, discount)
    n = _count(n_steps, "n_steps")
    T, r, mu_, sr, si = m["T"], m["r"], m["mu"], m["sigma_real"], m["sigma_implied"]
    dt = T / n
    t = dt * np.arange(n)
    t_next = dt * np.arange(1, n + 1)
    eg = _e_gamma_s2(t, m["S0"], m["K"], T, r, m["q"], si, mu_, sr)
    step = math.expm1((2.0 * mu_ + sr * sr) * dt) - 2.0 * math.expm1(mu_ * dt) - si * si * dt
    per = np.exp(r * (T - t_next)) * (0.5 * m["N"] * eg * step)
    df = math.exp(-r * T) if m["discount"] == "pv" else 1.0
    per = per * df
    return AccumulatorExpectation(
        value=float(np.sum(per)), per_step=per, kind="discrete", measure="P",
        units=_acc_units(m, "discrete"),
        diagnostics=_acc_diagnostics(m, "discrete", n_steps=n, dt=dt, step_factor=step,
                                     discount_factor=df))


def continuous_accumulator(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, right="call", N=1.0,
                           discount="fv") -> AccumulatorExpectation:
    """½N∫_0^T e^{r(T−t)}E[Γ_I S_t²](σ_r² − σ_I²)dt by scipy quad (t = T − u²); the Δt → 0 limit of
    ``expected_accumulator``. A non-converged quadrature (abserr > 1e-8 relative) gives NaN with
    ``diagnostics["reason"]``."""
    m = _hedge_market(S0, K, T, r, q, sigma_implied, mu, sigma_real, N, right, discount)
    T, r, sr, si = m["T"], m["r"], m["sigma_real"], m["sigma_implied"]
    coef = 0.5 * m["N"] * (sr * sr - si * si)
    df = math.exp(-r * T) if m["discount"] == "pv" else 1.0
    extra: dict[str, Any] = {"discount_factor": df, "quadrature": "scipy quad on u in [0, sqrt(T)], t = T - u^2"}
    if coef == 0.0:
        value = 0.0
        extra.update(integral=None, abserr=0.0, note="sigma_real == sigma_implied or N == 0: exactly 0")
    else:
        args = (m["S0"], m["K"], T, r, m["q"], si, m["mu"], sr)

        def f(u: float) -> float:
            return 2.0 * u * math.exp(r * u * u) * float(_e_gamma_s2(T - u * u, *args))

        out = integrate.quad(f, 0.0, math.sqrt(T), limit=400, epsabs=0.0, epsrel=1e-12, full_output=1)
        integral, abserr = float(out[0]), float(out[1])
        extra.update(integral=integral, abserr=abserr, neval=int(out[2]["neval"]))
        if len(out) > 3:
            extra["quad_message"] = str(out[3])
        if not math.isfinite(integral) or abserr > _QUAD_RTOL_GATE * abs(integral):
            value = math.nan
            extra["reason"] = "quadrature_not_converged"
        else:
            value = coef * integral * df
    return AccumulatorExpectation(value=value, per_step=None, kind="continuous", measure="P",
                                  units=_acc_units(m, "continuous"),
                                  diagnostics=_acc_diagnostics(m, "continuous", **extra))


# --------------------------------------------------------------------------------------------- #
# path engine (dlab.models.paths.simulate_paths, P label, explicit mu)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class _PathView:
    """A duck-typed path set for the ledger (a subsampled grid of a simulated set)."""

    times: np.ndarray
    paths: np.ndarray
    mu: float
    sigma: float
    dt: float
    measure: str
    diagnostics: Mapping[str, Any]
    model: str = "gbm"


def _simulate(*, model: str, S0: float, T: float, n_steps: int, n_paths: int, mu: float, sigma: float,
              jumps: Mapping[str, float], antithetic: bool, seed: Any, measure: str,
              r: float | None = None, q: float | None = None):
    """P-labelled paths from the Phase 5 path engine (``model`` "gbm" or "merton"; validated)."""
    from ..models.paths import simulate_paths

    return simulate_paths(S0, T, n_steps, n_paths, model=model, mu=mu, sigma=sigma,
                          antithetic=antithetic, seed=seed, measure=measure, r=r, q=q, **jumps)


def _pair_se(x: np.ndarray) -> float:
    """SE of the mean from antithetic pair averages (path i with path i + n/2)."""
    h = x.size // 2
    pair = 0.5 * (x[:h] + x[h:])
    return float(np.std(pair, ddof=1) / math.sqrt(h)) if h > 1 else math.nan


def _decompose(S: np.ndarray, times: np.ndarray, *, K: float, T: float, r: float, q: float, sig: float,
               right: str, N: float, df: float) -> tuple[np.ndarray, np.ndarray]:
    """(gamma_term, allowance_term) per path with Γ_I re-evaluated at the ledger's (S_i, T − t_i)."""
    P, n = S.shape[0], S.shape[1] - 1
    t_end = float(times[-1])
    gam = np.zeros(P)
    allow = np.zeros(P)
    block = max(1, _CHUNK_CELLS // P)
    for start in range(0, n, block):
        stop = min(n, start + block)
        g = _bsm.greeks(S[:, start:stop], K, (T - times[start:stop])[None, :], r, sig, q, right)
        G = np.asarray(g.gamma, dtype=float).reshape(P, stop - start)
        for j in range(stop - start):
            i = start + j
            s_i, s_n = S[:, i], S[:, i + 1]
            ret = (s_n - s_i) / s_i
            dti = float(times[i + 1] - times[i])
            base = math.exp(r * (t_end - float(times[i + 1]))) * (0.5 * N * G[:, j] * s_i * s_i)
            gam = gam + base * (ret * ret)
            allow = allow - base * (sig * sig * dti)
    return gam * df, allow * df


# --------------------------------------------------------------------------------------------- #
# option_hedge_sim
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class HedgeSimResult:
    """One hedging simulation: the P3 ``LedgerResult`` (pnl, accumulator, difference = residual, mean,
    stderr, ...), the optional per-path gamma / allowance split, the exact E[acc] benchmarks and the
    accumulator z-score (NaN for non-GBM paths), the paths' P label, flags, units and diagnostics."""

    ledger: LedgerResult
    gamma_term: np.ndarray | None
    allowance_term: np.ndarray | None
    expected_accumulator: float
    continuous_accumulator: float
    accumulator_z: float
    measure: str
    flags: tuple[str, ...]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", _p_label(self.measure, "HedgeSimResult.measure"))
        object.__setattr__(self, "ledger", _frozen_ledger(self.ledger))
        for name in ("gamma_term", "allowance_term"):
            v = getattr(self, name)
            if v is not None:
                object.__setattr__(self, name, _ro_array(v))
        for name in ("expected_accumulator", "continuous_accumulator", "accumulator_z"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "flags", tuple(self.flags))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _ro_mapping(self.diagnostics))


def option_hedge_sim(S0, K, T, r, q, sigma_implied, *, mu, sigma_real, n_steps, n_paths, right="call",
                     N=1.0, cost_rate=0.0, discount="fv", model="gbm", lam=None, mu_j=None, delta=None,
                     antithetic=False, seed=DEFAULT_SEED, measure="P", decompose=False) -> HedgeSimResult:
    """Simulate P paths with explicit drift ``mu`` and run the P3 ``hedged_pnl_ledger`` on them.

    Long ``N`` European options (N < 0: short) hedged with Black-Scholes deltas at ``sigma_implied``,
    rebalanced at every path time t_i = i·T/n_steps, cash at r, dividends q on the hedge,
    proportional ``cost_rate`` (0 is flagged ``transaction_costs_zero``). Paths come from
    ``dlab.models.paths.simulate_paths``: ``model`` "gbm" or "merton" (jump parameters ``lam``,
    ``mu_j``, ``delta`` required there and refused for "gbm"; the E[acc] benchmarks and
    accumulator_z are then NaN with ``diagnostics["benchmark_reason"] = "gbm_only"``); "abm" raises
    ValueError naming ``model``. ``measure`` must be a P label. ``decompose=True`` adds the per-path
    gamma / allowance split (about twice the runtime). ``antithetic=True`` needs an even
    ``n_paths``; standard errors then come from pair averages. ``seed`` per R3, passed to the path
    engine (``diagnostics["seed"]`` replays a ``seed=None`` run).
    """
    model, jumps = _model_inputs(model, lam, mu_j, delta)
    m = _hedge_market(S0, K, T, r, q, sigma_implied, mu, sigma_real, N, right, discount)
    n = _count(n_steps, "n_steps")
    P = _count(n_paths, "n_paths", minimum=2)
    c = _real(cost_rate, "cost_rate", lower=0.0)
    anti = _flag(antithetic, "antithetic")
    dec = _flag(decompose, "decompose")
    label = _p_label(measure, "measure")
    if anti and P % 2:
        raise ValueError(f"n_paths must be even with antithetic=True (pairs), got {P}")
    paths = _simulate(model=model, S0=m["S0"], T=m["T"], n_steps=n, n_paths=P, mu=m["mu"],
                      sigma=m["sigma_real"], jumps=jumps, antithetic=anti, seed=seed, measure=label,
                      r=m["r"], q=m["q"])
    from ..attribution.variance import hedged_pnl_ledger

    led = hedged_pnl_ledger(paths, K=m["K"], T=m["T"], r=m["r"], q=m["q"],
                            sigma_implied=m["sigma_implied"], right=m["right"], N=m["N"], cost_rate=c,
                            discount=m["discount"])
    gamma_term = allowance_term = None
    if dec:
        S = np.asarray(paths.paths, dtype=float)
        gamma_term, allowance_term = _decompose(
            S, np.asarray(paths.times, dtype=float), K=m["K"], T=m["T"], r=m["r"], q=m["q"],
            sig=m["sigma_implied"], right=m["right"], N=m["N"], df=float(led.diagnostics["discount_factor"]))
    if anti:
        se_pnl, se_acc, se_method = _pair_se(led.pnl), _pair_se(led.accumulator), "antithetic_pair_average"
    else:
        se_pnl, se_acc, se_method = led.stderr["pnl"], led.stderr["accumulator"], "iid_paths"
    pd = dict(getattr(paths, "diagnostics", {}) or {})
    diagnostics: dict[str, Any] = {
        "model": model, "path_engine": _ENGINE, "scheme": pd.get("scheme"), "seed": pd.get("seed"),
        "seed_drawn": pd.get("seed_drawn"), "streams": pd.get("streams"), "antithetic": anti,
        "drift": "explicit physical price drift mu: E[S_t] = S0 exp(mu t) (conventions §7)",
        "mu": m["mu"], "sigma_real": m["sigma_real"], "sigma_implied": m["sigma_implied"],
        "r": m["r"], "q": m["q"], "N": m["N"], "right": m["right"], "cost_rate": c,
        "discount": m["discount"], "n_steps": n, "n_paths": P, "dt": m["T"] / n,
        "greeks_measure": "Q", "decompose": dec,
        "pnl_mean": led.mean["pnl"], "accumulator_mean": led.mean["accumulator"],
        "pnl_stderr": se_pnl, "accumulator_stderr": se_acc, "stderr_method": se_method,
        "ledger": "dlab.attribution.variance.hedged_pnl_ledger (V14: the only hedging ledger)",
    }
    diagnostics.update({k: v for k, v in jumps.items()})
    if model == "gbm":
        kw = dict(mu=m["mu"], sigma_real=m["sigma_real"], right=m["right"], N=m["N"],
                  discount=m["discount"])
        ea = expected_accumulator(m["S0"], m["K"], m["T"], m["r"], m["q"], m["sigma_implied"],
                                  n_steps=n, **kw).value
        ca_res = continuous_accumulator(m["S0"], m["K"], m["T"], m["r"], m["q"], m["sigma_implied"], **kw)
        ca = ca_res.value
        if "reason" in ca_res.diagnostics:
            diagnostics["continuous_reason"] = ca_res.diagnostics["reason"]
        # a z-score needs an SE above the rounding noise of the accumulator itself: deterministic
        # paths (e.g. sigma_real = 0 at mu = 0) give an SE of exactly 0 or ~1e-16 by the luck of the
        # summation, and the ratio of two rounding errors would read as a large z (R2-VS-05)
        acc_scale = max(float(np.max(np.abs(led.accumulator))), abs(ea))
        rounding = _Z_ROUNDING_FACTOR * n * _EPS * acc_scale
        diagnostics["accumulator_rounding_level"] = rounding
        if not (math.isfinite(se_acc) and se_acc > 0.0):
            z = math.nan
            diagnostics["z_reason"] = "zero_or_undefined_standard_error"
        elif se_acc <= rounding:
            z = math.nan
            diagnostics["z_reason"] = "standard_error_at_rounding_level"
        else:
            z = (led.mean["accumulator"] - ea) / se_acc
    else:
        ea = ca = z = math.nan
        diagnostics["benchmark_reason"] = "gbm_only"
    when = _WHEN[m["discount"]]
    units = {
        "ledger": "LedgerResult (see ledger.units): currency (N applied)",
        "gamma_term": f"currency (N applied), {when}: Σ e^(r(t_n − t_(i+1)))·½NΓ_I S_i² R_i² (None "
                      "unless decompose=True)",
        "allowance_term": f"currency (N applied), {when}: −Σ e^(r(t_n − t_(i+1)))·½NΓ_I S_i² σ_I²Δt "
                          "(theta / allowance; r and q carry absorbed via the BS theta; None unless "
                          "decompose=True)",
        "expected_accumulator": f"currency (N applied), {when}: exact E^P[accumulator] (GBM)",
        "continuous_accumulator": f"currency (N applied), {when}: Δt → 0 limit of E^P[accumulator]",
        "accumulator_z": "dimensionless: (mean(accumulator) − E[acc]) / SE(accumulator)",
    }
    return HedgeSimResult(ledger=led, gamma_term=gamma_term, allowance_term=allowance_term,
                          expected_accumulator=ea, continuous_accumulator=ca, accumulator_z=z,
                          measure=led.measure, flags=led.flags, units=units, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# hedge_error_study
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class HedgeErrorStudy:
    """Discrete-hedge P&L statistics on a (μ × n) grid: mean, SE, sd, SE of the sd (kurtosis form),
    the log-log slope of sd vs Δt per μ and the Derman-Kamal reference per n ([H])."""

    mus: tuple[float, ...]
    n_rebalances: tuple[int, ...]
    mean: np.ndarray
    stderr_mean: np.ndarray
    sd: np.ndarray
    stderr_sd: np.ndarray
    slope: np.ndarray
    derman_kamal: np.ndarray
    measure: str
    flags: tuple[str, ...]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", _p_label(self.measure, "HedgeErrorStudy.measure"))
        object.__setattr__(self, "mus", tuple(float(v) for v in self.mus))
        object.__setattr__(self, "n_rebalances", tuple(int(v) for v in self.n_rebalances))
        for name in ("mean", "stderr_mean", "sd", "stderr_sd", "slope", "derman_kamal"):
            object.__setattr__(self, name, _ro_array(getattr(self, name)))
        object.__setattr__(self, "flags", tuple(self.flags))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _ro_mapping(self.diagnostics))


def _real_tuple(x: Any, name: str) -> tuple[float, ...]:
    if isinstance(x, (str, bytes)) or np.ndim(x) != 1:
        raise ValueError(f"{name} must be a non-empty 1-D sequence of real numbers, got {_short(x)}")
    vals = tuple(_real(v, f"{name}[{i}]") for i, v in enumerate(list(x)))
    if not vals:
        raise ValueError(f"{name} must not be empty")
    return vals


def _count_tuple(x: Any, name: str) -> tuple[int, ...]:
    if isinstance(x, (str, bytes)) or np.ndim(x) != 1:
        raise ValueError(f"{name} must be a non-empty 1-D sequence of integers >= 1, got {_short(x)}")
    vals = tuple(_count(v, f"{name}[{i}]") for i, v in enumerate(list(x)))
    if not vals:
        raise ValueError(f"{name} must not be empty")
    if len(set(vals)) != len(vals):
        raise ValueError(f"{name} must hold distinct rebalancing counts, got {vals}")
    return vals


def _kurtosis(x: np.ndarray) -> float:
    """Sample kurtosis (non-excess) m4/m2² from central moments; NaN for a constant sample."""
    d = x - np.mean(x)
    m2 = float(np.mean(d * d))
    if not m2 > 0.0:
        return math.nan
    return float(np.mean(d**4)) / (m2 * m2)


def hedge_error_study(S0, K, T, r, q, sigma_implied, *, mus, sigma_real, n_rebalances, n_paths,
                      right="call", N=-1.0, cost_rate=0.0, discount="fv", nested=True,
                      seed=DEFAULT_SEED) -> HedgeErrorStudy:
    """Hedged P&L statistics for every drift in ``mus`` and rebalancing count in ``n_rebalances``.

    Default ``N = -1``: the Black-Scholes (1973) short-option hedger (paper eq. 1; contract C7), P&L
    future value at T; also the variance-swap rebalance-frequency error report. ``nested=True``: one
    path set per μ at n_max = max(n_rebalances), coarser grids subsample every n_max/n-th point (each
    n must divide n_max; common random numbers across μ and n, ``diagnostics["crn"] = True``);
    ``nested=False``: an independent spawned stream per (μ, n). See the module docstring for the
    stream derivation, the statistics and the Derman-Kamal reference. Never asserts μ-invariance:
    at finite Δt the P&L distribution depends on μ (ERRATA BS-07).
    """
    m = _hedge_market(S0, K, T, r, q, sigma_implied, 0.0, sigma_real, N, right, discount)
    mu_list = _real_tuple(mus, "mus")
    ns = _count_tuple(n_rebalances, "n_rebalances")
    P = _count(n_paths, "n_paths", minimum=2)
    c = _real(cost_rate, "cost_rate", lower=0.0)
    nest = _flag(nested, "nested")
    n_max = max(ns)
    if nest:
        bad = [n for n in ns if n_max % n]
        if bad:
            raise ValueError(f"n_rebalances: with nested=True every count must divide max(n_rebalances) = "
                             f"{n_max} (subsampling), got {bad}; pass nested=False for independent paths")
    rng, info = make_rng(seed)
    from ..attribution.variance import hedged_pnl_ledger

    shape = (len(mu_list), len(ns))
    mean, se_mean, sd, se_sd = (np.full(shape, math.nan) for _ in range(4))
    kurt, se_sd_normal, acc_mean = (np.full(shape, math.nan) for _ in range(3))
    flags: list[str] = []
    if nest:
        base = rng.spawn(1)[0]
    else:
        children = rng.spawn(len(mu_list) * len(ns))
    sim = dict(model="gbm", S0=m["S0"], T=m["T"], n_paths=P, sigma=m["sigma_real"], jumps={},
               antithetic=False, measure="P", r=m["r"], q=m["q"])
    for a, mu_a in enumerate(mu_list):
        full = _simulate(n_steps=n_max, mu=mu_a, seed=copy.deepcopy(base), **sim) if nest else None
        for b, n in enumerate(ns):
            if nest:
                step = n_max // n
                times = np.ascontiguousarray(np.asarray(full.times)[::step])
                view = _PathView(times=times, paths=np.ascontiguousarray(np.asarray(full.paths)[:, ::step]),
                                 mu=mu_a, sigma=m["sigma_real"], dt=float(times[1] - times[0]),
                                 measure="P", diagnostics=dict(full.diagnostics))
            else:
                view = _simulate(n_steps=n, mu=mu_a, seed=children[a * len(ns) + b], **sim)
            led = hedged_pnl_ledger(view, K=m["K"], T=m["T"], r=m["r"], q=m["q"],
                                    sigma_implied=m["sigma_implied"], right=m["right"], N=m["N"],
                                    cost_rate=c, discount=m["discount"])
            pnl = led.pnl
            mean[a, b] = led.mean["pnl"]
            se_mean[a, b] = led.stderr["pnl"]
            sd[a, b] = float(np.std(pnl, ddof=1))
            kurt[a, b] = _kurtosis(pnl)
            se_sd[a, b] = sd[a, b] * math.sqrt((kurt[a, b] - 1.0) / (4.0 * P)) if math.isfinite(kurt[a, b]) \
                else math.nan
            se_sd_normal[a, b] = sd[a, b] / math.sqrt(2.0 * (P - 1))
            acc_mean[a, b] = led.mean["accumulator"]
            flags.extend(f for f in led.flags if f not in flags)
    dts = np.array([m["T"] / n for n in ns])
    slope = np.full(len(mu_list), math.nan)
    diagnostics: dict[str, Any] = {}
    if len(ns) < 2:
        diagnostics["slope_reason"] = "fewer than two rebalancing counts"
    else:
        for a in range(len(mu_list)):
            row = sd[a]
            if np.all(np.isfinite(row)) and np.all(row > 0.0):
                slope[a] = float(np.polyfit(np.log(dts), np.log(row), 1)[0])
            else:
                diagnostics.setdefault("slope_reason", "non-positive or undefined sd in a row")
    vega = float(_bsm.price(m["S0"], m["K"], m["T"], m["r"], m["sigma_implied"], m["q"], m["right"],
                            True).greeks.vega)
    dk = np.array([math.sqrt(math.pi / 4.0) * m["sigma_implied"] * vega * abs(m["N"]) / math.sqrt(n)
                   for n in ns])
    # the PV vega makes dk a value at t0 = 0; the ledger's "fv" P&L is its "pv" P&L × e^{r(t_n − t0)}
    dk_sd_basis = dk * (math.exp(m["r"] * m["T"]) if m["discount"] == "fv" else 1.0)
    when = _WHEN[m["discount"]]
    diagnostics.update({
        "crn": nest, "seed": info["seed"], "seed_drawn": info["seed_drawn"],
        "streams": ("nested: base = rng.spawn(1)[0], deepcopy per mu, subsample every n_max/n-th point"
                    if nest else "independent: rng.spawn(n_mu*n_n), child a*n_n + b for (mu_a, n_b)"),
        "path_engine": _ENGINE, "n_paths": P, "n_max": n_max, "dt": tuple(float(v) for v in dts),
        "kurtosis": kurt, "stderr_sd_normal": se_sd_normal, "accumulator_mean": acc_mean,
        "sigma_real": m["sigma_real"], "sigma_implied": m["sigma_implied"], "r": m["r"], "q": m["q"],
        "N": m["N"], "right": m["right"], "cost_rate": c, "discount": m["discount"],
        "greeks_measure": "Q", "vega_bs": vega,
        "derman_kamal_basis": "pv",
        "derman_kamal_on_sd_basis": dk_sd_basis,
        "drift": "explicit physical price drifts mus: E[S_t] = S0 exp(mu t) (conventions §7)",
        "note": "no mu-invariance at finite dt (ERRATA BS-07); E^Q[P&L] = 0 at mu = r - q with "
                "sigma_real = sigma_implied and no costs, at every dt and for any q (the ledger "
                "credits dividends in kind at the step-end price; contract C7)",
    })
    units = {
        "mus": "decimal per year: physical price drift μ of each row",
        "n_rebalances": "count: equal hedge intervals over [0, T] (rebalancing at t_0 … t_(n−1))",
        "mean": f"currency (N applied), {when}: mean hedged P&L",
        "stderr_mean": f"currency (N applied), {when}: SE of the mean (iid paths)",
        "sd": f"currency (N applied), {when}: sample sd of the hedged P&L (ddof 1)",
        "stderr_sd": f"currency (N applied), {when}: sd·√((κ − 1)/(4·n_paths)), κ sample kurtosis",
        "slope": "dimensionless: least-squares slope of ln sd on ln Δt (≈ ½)",
        "derman_kamal": ("currency (|N| applied), PV basis (value at t0 = 0: the PV Black-Scholes "
                         "vega), whatever discount: √(π/4)·σ_I·vega_BS·|N|/√n ([H]; σ_r = σ_I); "
                         "on the sd's basis: diagnostics['derman_kamal_on_sd_basis']"),
    }
    return HedgeErrorStudy(mus=mu_list, n_rebalances=ns, mean=mean, stderr_mean=se_mean, sd=sd,
                           stderr_sd=se_sd, slope=slope, derman_kamal=dk, measure="P", flags=tuple(flags),
                           units=units, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# log_contract_replication
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class LogContractReplication:
    """Per-path log-contract replication vs the swap's discrete realized variance and vs σ²."""

    replicated: np.ndarray
    discrete_rv: np.ndarray
    target_sigma2: float
    error_vs_rv: np.ndarray
    error_vs_sigma2: np.ndarray
    rms_vs_rv: float
    rms_vs_sigma2: float
    forward_adjusted: bool
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", validate_measure(self.measure))
        for name in ("replicated", "discrete_rv", "error_vs_rv", "error_vs_sigma2"):
            object.__setattr__(self, name, _ro_array(getattr(self, name)))
        for name in ("target_sigma2", "rms_vs_rv", "rms_vs_sigma2"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "forward_adjusted", bool(self.forward_adjusted))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _ro_mapping(self.diagnostics))


def log_contract_replication(paths, T, *, forward_adjusted=False, r=None, q=None) -> LogContractReplication:
    """Replicate (1/T)·QV with dynamic 2/(T·S_t) shares and a static short (2/T) log contract.

    ``paths``: a GBM or Merton path set (``models.paths.SimulatedPaths`` or
    ``data.synthetic.GBMPaths``) with ``paths`` (n_paths, n + 1) finite > 0, strictly increasing
    ``times`` and a valid ``measure``; ``getattr(paths, "model", "gbm") == "abm"`` raises ValueError
    naming ``paths``. ``T`` = the variance period in years and must equal the path span
    times[-1] − times[0]. ``forward_adjusted=True`` uses forward returns with F_t = S_t e^{(r−q)(T−t)}
    and requires ``r`` and ``q`` (no defaults); otherwise ``r`` and ``q`` are refused (explicit
    financing, conventions §7). The result carries the paths' label (pathwise identity, any drift).
    """
    for attr in ("paths", "times", "measure"):
        if not hasattr(paths, attr):
            raise ValueError(f"paths must be a path set with .paths, .times and .measure (missing .{attr})")
    model = getattr(paths, "model", "gbm")
    if model == "abm":
        raise ValueError("paths: arithmetic (model 'abm') paths are refused: the log contract needs "
                         "strictly positive lognormal-type prices (contract V14)")
    if model not in HEDGE_MODELS:
        raise ValueError(f"paths.model must be one of {HEDGE_MODELS}, got {_short(model)}")
    try:
        label = validate_measure(paths.measure)
    except ValueError as exc:
        raise ValueError(f"paths.measure: {exc}") from None
    S = np.asarray(paths.paths, dtype=float)
    times = np.asarray(paths.times, dtype=float)
    if S.ndim != 2 or S.shape[0] < 1 or S.shape[1] < 2 or times.shape != (S.shape[1],):
        raise ValueError(f"paths.paths must be (n_paths >= 1, n_steps + 1 >= 2) with paths.times of length "
                         f"n_steps + 1, got {S.shape} and {times.shape}")
    if not (np.all(np.isfinite(S)) and np.all(S > 0.0)):
        raise ValueError("paths.paths must hold finite prices > 0")
    if not (np.all(np.isfinite(times)) and np.all(np.diff(times) > 0.0)):
        raise ValueError("paths.times must be finite and strictly increasing")
    T = _real(T, "T", lower=0.0, strict=True)
    span = float(times[-1] - times[0])
    if abs(T - span) > _SPAN_RTOL * max(1.0, T):
        raise ValueError(f"T = {T!r} must equal the path span times[-1] - times[0] = {span!r} (the variance "
                         "period the 2/T scaling annualizes)")
    fwd = _flag(forward_adjusted, "forward_adjusted")
    if fwd:
        if r is None:
            raise ValueError("r is required with forward_adjusted=True (explicit financing, no default)")
        if q is None:
            raise ValueError("q is required with forward_adjusted=True (explicit carry, no default)")
        r_, q_ = _real(r, "r"), _real(q, "q")
    else:
        if r is not None:
            raise ValueError("r is only used by forward_adjusted=True; pass r=None for the spot strategy")
        if q is not None:
            raise ValueError("q is only used by forward_adjusted=True; pass q=None for the spot strategy")
        r_ = q_ = None
    x = np.diff(np.log(S), axis=1)
    discrete_rv = np.sum(x * x, axis=1) / T
    if fwd:
        Fw = S * np.exp((r_ - q_) * (times[-1] - times))[None, :]
        R = np.diff(Fw, axis=1) / Fw[:, :-1]
        static = np.log(Fw[:, -1] / Fw[:, 0])
    else:
        R = np.diff(S, axis=1) / S[:, :-1]
        static = np.log(S[:, -1] / S[:, 0])
    replicated = (2.0 / T) * (np.sum(R, axis=1) - static)
    sig = getattr(paths, "sigma", None)
    diagnostics: dict[str, Any] = {}
    try:
        target = float(sig)
        target = target * target if math.isfinite(target) else math.nan
    except (TypeError, ValueError):
        target = math.nan
    if not math.isfinite(target):
        diagnostics["target_reason"] = "paths carry no finite sigma"
    err_rv = replicated - discrete_rv
    err_s2 = replicated - target
    diagnostics.update({
        "targets": {
            "rms_vs_rv": "error vs the swap's discrete realized variance (1/T)Σx²: O(Δt) (ERRATA VS-07)",
            "rms_vs_sigma2": "error vs the continuous QV target σ² of the paths: O(√Δt), dominated by "
                             "the discrete-RV sampling noise (ERRATA VS-07)",
        },
        "identity": "replicated − discrete_rv = (1/T)Σ[2(e^x − 1 − x) − x²] pathwise, any drift (VS-17)",
        "model": model, "n_steps": int(S.shape[1] - 1), "n_paths": int(S.shape[0]),
        "dt": float(np.mean(np.diff(times))), "T": T, "mu": getattr(paths, "mu", None),
        "sigma": getattr(paths, "sigma", None), "r": r_, "q": q_,
        "strategy": ("forward-adjusted: 2/(T·F_t) forwards, F_t = S_t e^((r−q)(T−t)), short (2/T)ln(F_T/F_0)"
                     if fwd else "spot: 2/(T·S_t) shares (left point), short (2/T)ln(S_T/S_0); r = q = 0 "
                                 "interpretation of the P&L (VS-17)"),
    })
    if model == "merton":
        diagnostics["jumps_note"] = ("jumps: the identity does not replicate the jump part of QV; "
                                     "target_sigma2 is the diffusive σ² only (ERRATA VS-09)")
    var_unit = "decimal variance per year (1/T annualization of the paths' clock)"
    units = {"replicated": f"{var_unit}: (2/T)[Σ R_i − ln(S_T/S_0)]",
             "discrete_rv": f"{var_unit}: (1/T)Σx_i², x_i = ln(S_(i+1)/S_i)",
             "target_sigma2": f"{var_unit}: the paths' σ²",
             "error_vs_rv": f"{var_unit}: replicated − discrete_rv",
             "error_vs_sigma2": f"{var_unit}: replicated − target_sigma2",
             "rms_vs_rv": f"{var_unit}: root mean square of error_vs_rv over paths",
             "rms_vs_sigma2": f"{var_unit}: root mean square of error_vs_sigma2 over paths",
             "forward_adjusted": "bool: True for forward returns F_t = S_t e^((r−q)(T−t)) and the short "
                                 "(2/T)ln(F_T/F_0); False for the spot strategy"}
    return LogContractReplication(
        replicated=replicated, discrete_rv=discrete_rv, target_sigma2=target, error_vs_rv=err_rv,
        error_vs_sigma2=err_s2, rms_vs_rv=math.sqrt(float(np.mean(err_rv * err_rv))),
        rms_vs_sigma2=math.sqrt(float(np.mean(err_s2 * err_s2))), forward_adjusted=fwd, measure=label,
        units=units, diagnostics=diagnostics)
