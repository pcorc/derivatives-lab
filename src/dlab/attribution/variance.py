"""Gamma–theta (realized vs implied variance) decomposition and the point-in-time hedged-P&L ledger.

Purpose
    ``gamma_theta`` splits the gamma and theta P&L of an option over one period into realized squared
    return against implied variance plus an explicit carry term (SPEC §3.8, ERRATA GP-03), and gives
    the one-period delta-hedged explain of GV.C07 when the end value is supplied. ``hedged_pnl_ledger``
    runs a discretely rebalanced, self-financed delta hedge along simulated paths (point-in-time: each
    rebalance uses only the spot known at that time) and compares the hedged P&L with the classical
    accumulator ½∫e^{r(T−t)} Γ_I S² (σ_R² − σ_I²) dt (ERRATA GV-14). It is the bridge from the Greek
    P&L attribution to the variance-swap material.

API
    gamma_theta(*, gamma, theta, delta, value, S0, sigma0, dS, dt, r, q, N=1.0, value1=None,
                measure="Q") -> GammaTheta                                   (R1 kernel)
    hedged_pnl_ledger(paths, *, K, T, r, q, sigma_implied, right="call", N=1.0, cost_rate=0.0,
                      discount="fv") -> LedgerResult

Equations (N signed units; b = r − q; raw Greeks at t0 per unit of underlying; Θ = dV/dt per year)
    realized_sq_return = (ΔS/S0)²                     implied_var = σ0² Δt
    gamma_pnl          = N ½ Γ ΔS²                    theta_pnl   = N Θ Δt
    gamma_theta_net    = N ½ Γ S0² [(ΔS/S0)² − σ0² Δt]
    carry              = N (r V0 − b S0 Δ0) Δt
    Identity: gamma_pnl + theta_pnl = gamma_theta_net + carry exactly when Θ = rV − bSΔ − ½σ²S²Γ (the
    BS PDE, SPEC §3.5); with r = q = 0 the carry is 0 (GP-03 states the sign: + (rV0 − bS0Δ0)Δt).
    hedged_pnl (GV.C07 [X], only with value1 = V1): long N options, short NΔ0 shares, cash at r, the
    short stock paying q over the period:
        N[(V1 − V0) − Δ0 ΔS] − N(V0 − Δ0 S0)(e^{rΔt} − 1) − N Δ0 S0 (e^{qΔt} − 1)
    and hedged_pnl ≈ gamma_pnl + theta_pnl − carry = gamma_theta_net, with a third-order difference
    under diffusive scaling Δt ∝ ΔS² (charm·ΔS·Δt, speed·ΔS³, O(Δt²) financing).
    Ledger (paths S_{p,i} at times t_0 … t_n, Δt_i = t_{i+1} − t_i; Δ_i, Γ_I = BS delta / gamma at
    (S_i, T − t_i, σ_I); c = cost_rate):
        cash_0 = −N V_0 + N Δ_0 S_0 − c |N| |Δ_0| S_0
        for i = 0 … n−1:  cash ← cash e^{rΔt_i} − N Δ_i S_{i+1} (e^{qΔt_i} − 1)  (dividends owed on the
                          short hedge, paid in kind over the step and bought back at S_{i+1})
                          if i + 1 < n: cash ← cash + N (Δ_{i+1} − Δ_i) S_{i+1} − c |N| |Δ_{i+1} − Δ_i| S_{i+1}
        PnL = N V_T − N Δ_{n−1} S_n + cash_n − c |N| |Δ_{n−1}| S_n,
        V_0 = BS at τ_0 = T − t_0 (the premium paid at the first path time), V_T = payoff when T
        equals the last path time t_n (|T − t_n| <= 1e-12 max(1, T)), else BS at τ = T − t_n (the
        position is closed at t_n, flag "closed_before_expiry"); T < t_n raises.
        accumulator = Σ_i e^{r(t_n − t_{i+1})} ½ N Γ_I(S_i, T − t_i) S_i² [(ΔS_i/S_i)² − σ_I² Δt_i]
        difference = PnL − accumulator. Costs are always a charge (|N|): a short option pays them too.
        discount="pv" multiplies PnL and accumulator by e^{−r(t_n − t_0)}, the value at the first
        path time. With t_0 = 0 and paths that end at expiry this is the contract's e^{−rT}; for a
        ledger closed before expiry (t_n < T) e^{−rT} would discount a t_n value over the wrong span.
        Only the remaining lives τ_i = T − t_i and the step lengths enter, so the ledger does not
        depend on the clock origin: paths.times may start anywhere (e.g. a hedge started mid-path,
        GBMPaths(p.times[k:], p.paths[:, k:], ...)), with T on the same clock.
        Dividend credit: the short Δ_i shares pay the yield in kind (they grow to Δ_i e^{qΔt_i}
        shares) and the extra shares are bought back at S_{i+1} when the hedge is rebalanced, so
        the ledger is exactly self-financing and point-in-time: with σ_real = σ_I, μ = r − q and no
        costs, E^Q[PnL] = 0 at every Δt, for any r and q (Phase 5 contract C7). Until Phase 5 the
        credit used the step-start price S_i (left point); its Q expectation differs from the
        continuous-yield credit S_i(e^{rΔt} − e^{(r−q)Δt}) by S_i(e^{qΔt} − 1)(e^{(r−q)Δt} − 1),
        an O(Δt) mean P&L whenever q ≠ 0 and r ≠ q (Phase 5 review R2-VS-01).

Units
    Currency (N applied) for every P&L, carry, accumulator and difference (future value at t_n for
    "fv", value at the first path time t_0 for "pv"); realized_sq_return and implied_var are
    dimensionless variances over the period; ΔS currency, Δt and t calendar years (ACT/365F),
    r, q, σ decimals.

Measures
    gamma_theta carries the pricer's Q label (``measure``, default "Q"; a real-world label "P" /
    "P-forecast:<model>" or "traded" raises, since its inputs are model Greeks and P and Q are
    never mixed; ERRATA GP-27).
    The ledger's P&L lives under the measure of the paths (``paths.measure`` must be "P" or
    "P-forecast:<model>": hedging is evaluated on physical paths with an explicit drift μ, never a
    defaulted one); its Greeks are Black-Scholes "Q" quantities at σ_I
    (``diagnostics["greeks_measure"]``).

Sources: Phase 3 interface contract §8, §0.4; IMPLEMENTATION_PLAN.md §3 card attribution.variance;
    SPEC_GREEK_PNL_ATTRIBUTION §3.5, §3.8, §6 A8; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.4, §3.5.1;
    specs/COMPONENT_CATALOG.md GP.C11, GV.C07; docs/conventions.md §7 (point-in-time, explicit drift,
    costs declared and flagged); ERRATA GP-03, GP-27, GV-14. Tags: gamma_theta [M]; hedged_pnl and the ledger
    [X] (GV.C07 / GV §3.5.1 extension).

Limitations
    * The identity needs PDE-consistent Greeks (Black-Scholes at σ0); with engine Greeks of another
      model it holds only approximately, and the carry label then is a BS statement.
    * Pathwise, ledger − accumulator converges like Δt^≈0.75 rather than Δt: Γ_I S² blows up near
      expiry at the money (the near-expiry gamma singularity), so the last few rebalances dominate the
      discretization error (contract measured slopes 0.73–0.77). Mean agreement carries an O(Δt)
      discretization bias, allowed for by an explicit floor in the tests.
    * The ledger hedges at a constant implied vol σ_I with constant r and q, rebalances at every path
      time, charges proportional costs only (no fixed or spread-dependent costs) and books dividends on
      the short hedge in kind, bought back at the end of each step. European exercise only.
    * ``gamma_theta``'s one-period ``hedged_pnl`` (GV.C07) keeps its left-point dividend term
      N Δ0 S0 (e^{qΔt} − 1); it differs from the ledger's one-step credit by N Δ0 ΔS (e^{qΔt} − 1),
      a third-order term under diffusive scaling.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.arrays import all_scalar, as_float_array, to_output
from ..core.result import validate_measure
from ..greeks import bsm as _bsm
from .taylor import _pricer_measure

__all__ = ["GammaTheta", "gamma_theta", "LedgerResult", "hedged_pnl_ledger", "GAMMA_THETA_LABEL"]

#: GammaTheta.label (ERRATA GP-03)
GAMMA_THETA_LABEL = ("option-only decomposition (GP-03); for a self-financed delta-hedged book the carry "
                     "term is offset exactly by hedge financing (cash at r, short stock pays q)")

_CUR = "currency (N applied)"
_CHUNK_CELLS = 262_144        # Greeks of the ledger are evaluated on blocks of at most this many cells
_GT_UNITS = {
    "realized_sq_return": "dimensionless: (ΔS/S0)², realized squared return over the period",
    "implied_var": "dimensionless: σ0²·Δt, implied variance over the period",
    "gamma_pnl": f"{_CUR}: N·½Γ·ΔS²",
    "theta_pnl": f"{_CUR}: N·Θ·Δt",
    "gamma_theta_net": f"{_CUR}: N·½Γ·S0²·[(ΔS/S0)² − σ0²Δt]",
    "carry": f"{_CUR}: N·(rV0 − bS0Δ0)·Δt, b = r − q",
    "hedged_pnl": (f"{_CUR}: N[(V1−V0) − Δ0ΔS] − N(V0 − Δ0S0)(e^(rΔt) − 1) − NΔ0S0(e^(qΔt) − 1) "
                   "(None without value1)"),
}


# --------------------------------------------------------------------------------------------- #
# gamma_theta
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GammaTheta:
    """Gamma–theta decomposition of one period (contract §8). Arrays follow R1."""

    realized_sq_return: Any
    implied_var: Any
    gamma_pnl: Any
    theta_pnl: Any
    gamma_theta_net: Any
    carry: Any
    hedged_pnl: Any
    label: str
    measure: str
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", validate_measure(self.measure))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))


def _real(x: Any, name: str) -> np.ndarray:
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got the boolean {x!r}")
    a = as_float_array(x, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input; NaN marks a missing "
                         "value and propagates)")
    return a


def gamma_theta(*, gamma: Any, theta: Any, delta: Any, value: Any, S0: Any, sigma0: Any, dS: Any, dt: Any,
                r: Any, q: Any, N: Any = 1.0, value1: Any = None, measure: str = "Q") -> GammaTheta:
    """Gamma–theta decomposition with explicit carry (GP-03) and, given ``value1``, the hedged explain.

    Raw t0 Greeks (``gamma``, ``theta`` per calendar year, ``delta``) and value V0 per unit of
    underlying; ``S0`` > 0, ``sigma0`` >= 0 (the implied vol at t0), ``dS`` currency, ``dt`` >= 0
    calendar years, ``r`` / ``q`` continuous decimals, ``N`` signed units. ``value1`` = V1 at
    (S0 + dS, t0 + dt) per unit. NaN propagates; ±inf and invalid values raise. R1 shapes.
    ``measure`` is the pricer's Q label of the Greeks (a P label or "traded" raises: contract
    §0.4, ERRATA GP-27).
    """
    measure = _pricer_measure(measure, "gamma_theta")
    raw = {"gamma": gamma, "theta": theta, "delta": delta, "value": value, "S0": S0, "sigma0": sigma0,
           "dS": dS, "dt": dt, "r": r, "q": q, "N": N}
    if value1 is not None:
        raw["value1"] = value1
    a = {k: _real(v, k) for k, v in raw.items()}
    with np.errstate(invalid="ignore"):
        if np.any(a["S0"] <= 0):
            raise ValueError("S0 must be > 0 (NaN marks a missing value)")
        if np.any(a["sigma0"] < 0):
            raise ValueError("sigma0 must be >= 0")
        if np.any(a["dt"] < 0):
            raise ValueError("dt must be >= 0 (calendar years from t0 to t1)")
    scalar = all_scalar(*raw.values())
    try:
        shape = np.broadcast_shapes(*(x.shape for x in a.values()))
    except ValueError:
        raise ValueError(f"gamma_theta inputs do not broadcast: {[x.shape for x in a.values()]}") from None
    G, Th, D, V0, S, sig = a["gamma"], a["theta"], a["delta"], a["value"], a["S0"], a["sigma0"]
    dS_, dt_, r_, q_, N_ = a["dS"], a["dt"], a["r"], a["q"], a["N"]
    with np.errstate(invalid="ignore", over="ignore"):
        ret = dS_ / S
        realized = ret * ret
        implied = sig * sig * dt_
        gamma_pnl = N_ * (0.5 * G * dS_ * dS_)
        theta_pnl = N_ * (Th * dt_)
        net = N_ * (0.5 * G * S * S * (realized - implied))
        carry = N_ * ((r_ * V0 - (r_ - q_) * S * D) * dt_)
        hedged = None
        if value1 is not None:
            V1 = a["value1"]
            hedged = (N_ * ((V1 - V0) - D * dS_) - N_ * (V0 - D * S) * np.expm1(r_ * dt_)
                      - N_ * D * S * np.expm1(q_ * dt_))

    def out(x):
        return to_output(x, scalar, shape=shape)

    units = dict(_GT_UNITS)
    return GammaTheta(out(realized), out(implied), out(gamma_pnl), out(theta_pnl), out(net), out(carry),
                      None if hedged is None else out(hedged), GAMMA_THETA_LABEL, measure, units)


# --------------------------------------------------------------------------------------------- #
# hedged_pnl_ledger
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LedgerResult:
    """Discretely delta-hedged P&L per path vs the GV-14 accumulator (contract §8)."""

    pnl: np.ndarray
    accumulator: np.ndarray
    difference: np.ndarray
    mean: Mapping[str, float]
    stderr: Mapping[str, float]
    discount: str
    measure: str
    flags: tuple[str, ...]
    units: Mapping[str, str]
    diagnostics: dict

    def __post_init__(self) -> None:
        m = validate_measure(self.measure)
        if not m.startswith("P"):
            raise ValueError(f"LedgerResult.measure must be a P label (the paths' measure), got {m!r}")
        for name in ("mean", "stderr", "units"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "flags", tuple(self.flags))


def _scalar_param(x: Any, name: str, *, lower: float | None = None, strict: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a real scalar, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real scalar, got {x!r}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    if lower is not None and (v < lower or (strict and v == lower)):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {lower:g}, got {v!r}")
    return v


def hedged_pnl_ledger(paths: Any, *, K: float, T: float, r: float, q: float, sigma_implied: float,
                      right: str = "call", N: float = 1.0, cost_rate: float = 0.0,
                      discount: str = "fv") -> LedgerResult:
    """Self-financed, discretely rebalanced delta hedge of N European options along ``paths``.

    ``paths`` is a ``dlab.data.synthetic.GBMPaths`` (or any object with ``paths`` (n_paths, n + 1),
    ``times`` (n + 1,), ``measure`` and ``diagnostics``) under a P measure. Rebalancing happens at
    every path time using only the spot at that time (point-in-time). ``T`` is the option expiry in
    years on the same clock as ``paths.times`` (T >= the last path time); the clock may start at any
    t_0 (V_0 is priced at τ_0 = T − t_0 and "pv" discounts by e^{−r(t_n − t_0)}). At least one path.
    See the module docstring for the ledger, the accumulator and the flags.
    """
    for attr in ("paths", "times", "measure"):
        if not hasattr(paths, attr):
            raise ValueError(f"paths must be a GBMPaths-like object with .paths, .times, .measure "
                             f"(missing .{attr})")
    measure = validate_measure(paths.measure)
    if not measure.startswith("P"):
        raise ValueError(f"paths.measure must be 'P' or 'P-forecast:<model>' (a hedge is evaluated on "
                         f"physical paths with an explicit drift), got {measure!r}")
    S = np.asarray(paths.paths, dtype=float)
    times = np.asarray(paths.times, dtype=float)
    if S.ndim != 2 or S.shape[1] < 2 or times.shape != (S.shape[1],):
        raise ValueError(f"paths.paths must be (n_paths, n_steps + 1) with n_steps >= 1 and paths.times "
                         f"(n_steps + 1,), got {S.shape} and {times.shape}")
    if S.shape[0] < 1:
        raise ValueError(f"paths.paths must hold at least one path, got shape {S.shape}")
    if not (np.all(np.isfinite(S)) and np.all(S > 0)):
        raise ValueError("paths.paths must hold finite spots > 0")
    if not (np.all(np.isfinite(times)) and np.all(np.diff(times) > 0)):
        raise ValueError("paths.times must be finite and strictly increasing")
    K = _scalar_param(K, "K", lower=0.0, strict=True)
    T = _scalar_param(T, "T")          # on the clock of paths.times; T >= t_n is checked below
    r = _scalar_param(r, "r")
    q = _scalar_param(q, "q")
    sig = _scalar_param(sigma_implied, "sigma_implied", lower=0.0, strict=True)
    N = _scalar_param(N, "N")
    c = _scalar_param(cost_rate, "cost_rate", lower=0.0)
    if right not in ("call", "put"):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    if discount not in ("fv", "pv"):
        raise ValueError(f"discount must be 'fv' or 'pv', got {discount!r}")
    n = S.shape[1] - 1
    t_start = float(times[0])
    t_end = float(times[-1])
    tol = 1e-12 * max(1.0, T)
    if T < t_end - tol:
        raise ValueError(f"T = {T!r} (option expiry) is before the last path time {t_end!r}: the hedge "
                         "would run past expiry")
    at_expiry = abs(T - t_end) <= tol

    P = S.shape[0]
    block = max(1, _CHUNK_CELLS // P)

    def column_greeks():
        """(Δ_i, Γ_I,i) for i = 0 … n−1, evaluated in blocks of columns; each uses only S_i, T − t_i."""
        for start in range(0, n, block):
            stop = min(n, start + block)
            g = _bsm.greeks(S[:, start:stop], K, (T - times[start:stop])[None, :], r, sig, q, right)
            D = np.asarray(g.delta, dtype=float).reshape(P, stop - start)
            G = np.asarray(g.gamma, dtype=float).reshape(P, stop - start)
            for j in range(stop - start):
                yield D[:, j], G[:, j]

    cols = column_greeks()
    absN = abs(N)
    # premium at the first path time: remaining life T − t_0 (the clock need not start at 0)
    v0 = np.asarray(_bsm.price(S[:, 0], K, T - t_start, r, sig, q, right).price, dtype=float)
    d_i, g_i = next(cols)
    cash = -N * v0 + N * d_i * S[:, 0] - c * absN * np.abs(d_i) * S[:, 0]
    acc = np.zeros(S.shape[0])
    for i in range(n):
        dti = times[i + 1] - times[i]
        s_i, s_n = S[:, i], S[:, i + 1]
        # dividends owed on the short hedge, paid in kind and bought back at the step-end price:
        # exactly self-financing, so E^Q[P&L] = 0 at mu = r - q for any q (Phase 5 review R2-VS-01)
        cash = cash * math.exp(r * dti) - N * d_i * s_n * math.expm1(q * dti)
        ret = (s_n - s_i) / s_i
        growth = math.exp(r * (t_end - times[i + 1]))
        acc = acc + growth * (0.5 * N * g_i * s_i * s_i * (ret * ret - sig * sig * dti))
        if i + 1 < n:
            d_next, g_next = next(cols)
            dd = d_next - d_i
            cash = cash + N * dd * s_n - c * absN * np.abs(dd) * s_n
            d_i, g_i = d_next, g_next
    s_T = S[:, n]
    if at_expiry:
        v_T = np.maximum(s_T - K, 0.0) if right == "call" else np.maximum(K - s_T, 0.0)
    else:
        v_T = np.asarray(_bsm.price(s_T, K, T - t_end, r, sig, q, right).price, dtype=float)
    pnl = N * v_T - N * d_i * s_T + cash - c * absN * np.abs(d_i) * s_T
    df = math.exp(-r * (t_end - t_start)) if discount == "pv" else 1.0
    pnl = pnl * df
    acc = acc * df
    diff = pnl - acc
    mean = {k: float(np.mean(v)) for k, v in (("pnl", pnl), ("accumulator", acc), ("difference", diff))}
    se = {k: (float(np.std(v, ddof=1) / math.sqrt(P)) if P > 1 else math.nan)
          for k, v in (("pnl", pnl), ("accumulator", acc), ("difference", diff))}
    flags = []
    if c == 0.0:
        flags.append("transaction_costs_zero")
    if not at_expiry:
        flags.append("closed_before_expiry")
    when = ("future value at the last path time t_n" if discount == "fv"
            else "value at the first path time t_0 (× e^(−r (t_n − t_0)))")
    units = {"pnl": f"currency (N applied), {when}",
             "accumulator": f"currency (N applied), {when}: Σ e^(r(t_n − t_(i+1)))·½NΓ_I S_i²[(ΔS_i/S_i)² − σ_I²Δt]",
             "difference": f"currency (N applied), {when}: pnl − accumulator",
             "mean": "currency (N applied); sample means of pnl / accumulator / difference",
             "stderr": "currency (N applied); standard errors of the means (ddof = 1)"}
    pd = getattr(paths, "diagnostics", {}) or {}
    diagnostics = {
        "seed": pd.get("seed"), "seed_drawn": pd.get("seed_drawn"),
        "mu": getattr(paths, "mu", None), "sigma_realized": getattr(paths, "sigma", None),
        "sigma_implied": sig, "n_steps": n, "n_paths": P, "dt": getattr(paths, "dt", None), "T": T,
        "t_start": t_start, "t_end": t_end, "terminal": "payoff" if at_expiry else "bs_value",
        "discount_factor": df,
        "cost_rate": c, "greeks_measure": "Q",
        "note": "Black-Scholes Greeks at sigma_implied (Q); P&L under the paths' measure",
    }
    return LedgerResult(pnl, acc, diff, mean, se, discount, measure, tuple(flags), units, diagnostics)
