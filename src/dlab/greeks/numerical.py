"""Model-agnostic finite-difference Greeks over the dlab pricer contract (Phase 2, contract §5).

Purpose
    Raw-calculus Greeks to third order for ANY dlab pricer (closed form, lattice, PDE, American
    approximation, jump-diffusion series, Heston CF, Monte Carlo) or a user callable, by bumping
    the inputs and re-pricing. It is the reference for models without closed-form Greeks and a
    cross-check for those that have them (catalog GP.C12, GV.C02, MS.C12).

API
    numerical_greeks(model, S, K, T, r, sigma, q=0.0, right="call", *, style=None,
                     names=DEFAULT_NAMES, bumps=None, seed=DEFAULT_SEED, model_kwargs=None,
                     vega_kind=None) -> GreekVector
    BumpConfig(...)   frozen step configuration (below);  MODELS;  DEFAULT_NAMES = FIRST_ORDER

    ``model`` is a pricer name in ``MODELS`` ("black_scholes", "binomial", "finite_difference",
    "monte_carlo", "baw", "bjs", "merton", "heston", plus the simulation cross-checks "merton_mc"
    and "heston_mc"), or a callable ``f(S, K, T, r, sigma, q, right, **model_kwargs)`` that
    broadcasts equal-length 1-D float arrays (``right`` a "call"/"put" string; ``style=`` is passed
    when given) and returns the prices (array or a PricingResult, whose measure / model_id are
    then recorded; a bare array is recorded as measure "Q"). ``names`` is a Greek field name, a
    tuple of them, or "all" (every field of ``dlab.core.result.GREEK_FIELDS``). ``model_kwargs``
    go to the pricer (e.g. steps=, method=, n_space=, n_paths=, model parameters); Merton needs
    lam, mu_j, delta and Heston kappa, theta, xi, rho explicitly (as ``dlab.price``).

    Heston has no sigma argument: its sigma slot here is sqrt(v0) (v0 = sigma^2 is passed to the
    pricer, so ``v0`` may not appear in model_kwargs) and every sigma derivative is d/d sqrt(v0),
    labelled ``vega_kind = "sqrt_v0"`` (ERRATA HP-28; not an implied-vol vega). ``vega_kind`` is
    settable only for callables (default "sigma").

    Return (R1): every requested field is a Python float when every numeric input (and
    ``right``) is 0-d, else a float64 array of the broadcast shape; unrequested fields are None.
    extras: "price" (centre price; batch mean for Monte Carlo), "rho_b" (= rho + epsilon, the
    b-fixed rho of ERRATA GV-02 / MS-15, when both are requested), "stderr" (Monte Carlo only:
    {field: standard error, "price": ...} from independent batches) and "diagnostics" (a dict:
    model_id, measure, vega_kind, method, richardson, per-cell steps h_S / h_T, h_sigma / h_r /
    h_q, spot_step rule, n_pricer_calls, warnings; Monte Carlo seed / seed_drawn / n_batches /
    n_paths_per_batch; finite_difference "grid" = the base solve's n_space / n_time / dx).
    "diagnostics" is the only non-numeric extras entry.

Stencils (h_x the step of input x; t = calendar time, tau = T, so every time Greek is
d/dt = -d/dT per calendar year; signs: theta, charm, veta, color carry the minus)
    1-D nodes, central:  order 1 {-1, +1}, order 2 {-1, 0, +1}, order 3 {-2, -1, +1, +2}
               forward:  order 1 {0, 1},   order 2 {0, 1, 2},   order 3 {0, 1, 2, 3}
    Mixed Greeks use the tensor product of the 1-D stencils: vanna (S1 x sigma1) and charm
    (S1 x T1) are the 4-point stencil [V++ - V+- - V-+ + V--] / (4 h_x h_y) (GV.C02); veta
    (sigma1 x T1); zomma (S2 x sigma1) and color (S2 x T1) are 6-point; speed / ultima are the
    4-point third differences [-V(-2) + 2V(-1) - 2V(+1) + V(+2)] / (2 h^3). The weights are
    solved from the offsets ACTUALLY taken, a_k = fl(x + k h) - x (a Vandermonde solve per
    cell), so every first derivative is divided by the step actually taken, exactly as
    ``dlab._util.validate.central_bump`` prescribes (the 2-node weights are 1/(a+ - a-)).
    Error: O(h^2) central, O(h) forward. Richardson (``BumpConfig.richardson``): every Greek is
    also computed with all steps doubled and combined as (2^p D(h) - D(2h)) / (2^p - 1), p = 2
    (central) or 1 (any forward variable), giving O(h^4) / O(h^2).

Steps (``BumpConfig``; defaults follow contract §5)
    S      h_S = spot_rel x S. spot_rel=None selects the model default: 1e-4 (black_scholes, LR
           binomial, baw, bjs, merton, heston, callables); 1e-2 for Monte Carlo with common
           random numbers (ERRATA MS-10: 1e-4 S on a kinked payoff is noise); CRR binomial
           max(1e-4, 2 sigma sqrt(T/steps)) (CRR is piecewise linear in S between node crossings,
           so a 1e-4 S step reads gamma = 0: measured -100% at S = K = 100, sigma = 20%, T = 1);
           finite_difference max(1e-4, 2 dx) with dx the log-spacing of the base solve (sub-grid
           steps read the payoff-node interpolation noise: gamma error 0.93 at 1e-4 S, 0.076 at
           1e-3 S, 4.7e-5 at 2 dx). At S = 0 the step is spot_rel x min K of the cell's market
           and the stencil is forward.
    sigma  h = sigma_abs = 1e-4 (absolute, per 1.00 of volatility); forward when the stencil
           would reach sigma <= 1e-12 (the pricers' zero-vol threshold), i.e. sigma <= 2e-4
           (4e-4 when ultima is requested).
    T      h_T = min(max(t_floor, t_rel T), t_cap T) = min(max(1e-4, 1e-3 T), 0.01 T)
           (ERRATA MS-27, refining MS-23: h_T = T/2 left +3.4% ATM theta at T <= 2/365; the
           1-day forward difference of GP-10 / GP-15 had 1.3e-3..1.6e-2 relative error), so the
           central stencil (even doubled) never reaches T <= 0. One-sided (forward, h = t_floor)
           only at expiry, T <= 1e-12 (where the pricers return the T = 0 limit, so a central
           stencil would read theta = 0).
    r, q   h = rate_abs = div_abs = 1e-4, always central (rho q-fixed, epsilon r-fixed).
    The finite_difference grid (n_space, n_time) of each market's base solve is reused on every
    bump leg unless given in model_kwargs (the automatic grid can change by a node between legs).

Vectorization
    black_scholes and callables are evaluated on all cells at once (black_scholes also takes a
    string-array ``right``). Every other model is driven by the loop adapter: cells are grouped
    by unique (S, T, r, sigma, q, right) market and each pricer call prices that market's strike
    vector (merton, heston, monte_carlo, baw and bjs vectorize over K only; binomial and FDM price
    a whole chain in one rollback / solve). Cost = (number of stencil points) x (number of
    markets) pricer calls: 11 points for the six first-order Greeks, 27 for all fourteen, about
    twice that with Richardson.

Monte Carlo (monte_carlo, merton_mc, heston_mc; catalog MS.C12)
    ``n_paths`` (model_kwargs or the pricer default) is split into ``BumpConfig.mc_batches``
    (default 20) independent batches. Each batch draws one integer seed from
    ``make_rng(seed)`` (R3: seed defaults to DEFAULT_SEED = 0; None draws recorded entropy; a
    Generator is consumed and recorded as "generator") and prices EVERY stencil point with that
    seed: common random numbers, so the per-batch differences are pathwise (measured at S = K =
    100, T = 1, 100k paths: delta SE 5.3e-4, 11x below the independent-stream value
    price SE sqrt(2) / (2 h_S)). The reported Greek is the batch mean and
    extras["stderr"] its standard error std_b / sqrt(B), which is honest even where CRN breaks.
    CRN holds when the draw sequence does not depend on the bumped input: true for monte_carlo
    and heston_mc (fixed n_steps); for merton_mc the Poisson jump counts consume a parameter-
    dependent number of uniforms, so the T bump (theta, charm, veta, color) has no CRN there and
    a much larger SE. SEs carry t(B-1) uncertainty (B = 20: the 99.9% quantile is 3.9, not 3.3).
    ``n_paths`` may be an integral float (as monte_carlo.price accepts; fix round E8).
    Control variate (monte_carlo with control_variate=True, its default): a beta estimated in
    sample inside each batch is an O(1/n_paths_per_batch) bias common to every batch, so the
    batch SE cannot see it (Phase 2 draft, 2000 paths/batch, 200 seeds: price z = +3.0, vega
    +2.8, theta -3.3; 100 paths/batch: z up to 15). The engine therefore runs one independent
    pilot (n_paths_per_batch paths, its own seed ``pilot_seed`` drawn after the batch seeds,
    common random numbers across the stencil) and passes its beta per cell and stencil point
    to every batch as ``monte_carlo.price(cv_beta=...)``: unbiased for any fixed beta, and the
    per-point betas keep the variance of the in-sample scheme (seed study, S = K = 100, T = 1,
    r = 5%, q = 1%, sigma = 20%, 200 seeds at 2000 paths/batch: |z| <= 1.7 for price and all six
    first-order Greeks, empirical sd / mean SE 0.98-1.03; vega SE 0.082 as before the fix, vs
    0.20 with one centre-point beta and 0.32 with the control variate off).
    ``diagnostics["control_variate"]`` says "pilot_beta ...", "off" or "fixed (caller
    cv_beta)". Minimum paths per batch: 2 (4 with antithetic) are enforced; the SEs were
    verified calibrated down to 100 paths per batch (|z| <= 1.0, sd/SE 0.97-1.10 over 100
    seeds); below a few hundred paths per batch the t(B-1) batch SE itself is the binding
    limitation (heavy-tailed per-batch Greeks), so use >= 1000 for reported error bars.

Degenerate and under-resolved cells (owner decision R2; "no plausible-looking wrong numbers")
    "Checked" cells: T <= 1e-12, sigma <= 1e-12, S = 0, any forward stencil, and (except Monte
    Carlo and the grid-derived CRR / FDM spot steps) sigma sqrt(T) <= 10 spot_rel or
    sigma <= 10 h_sigma. There every Greek is also computed with doubled steps; where
    |D(h) - D(2h)| > check_rtol max(|D(h)|, |D(2h)|) + check_atol P / S^k (P = S + K, k = spot
    order; plus 4 SE of the difference for Monte Carlo) the stencil spans a kink, a Dirac mass
    or a scale it cannot resolve, and the cell is NaN with a diagnostics warning. This yields:
    T = 0 at S = K: gamma (Dirac), theta (sqrt(tau) divergence), charm and color are NaN (R2);
    because an odd stencil cancels symmetrically across a Dirac gamma (speed reads 0 there),
    every Greek with spot order >= 2 is also NaN wherever gamma fails the check (gamma is probed
    in the checked cells even when not requested); delta is the symmetric half value w/2 (the
    engines' convention) and vanna / volga / ultima the finite limit 0; a spot stencil
    straddling the expiry kink (|S - K| < 2 h_S) is NaN instead of e.g. delta 0.75 for 1;
    sigma = 0 at the forward kink: gamma NaN (R2), vega the finite one-sided limit
    S e^{-qT} sqrt(T) phi(0); sigma sqrt(T) far below h_S / S (e.g. T = 1e-9): NaN (pass a
    smaller spot_rel to resolve it). Off the kinks the one-sided expiry / zero-vol values equal
    the closed-form limits (theta = w (q S - r K) 1[ITM] at T = 0, ERRATA GP-14
    forward-moneyness Greeks at sigma = 0). A NaN input cell gives NaN without a warning; a NaN
    the pricer returns at the centre or at a bump leg (e.g. an FDM accuracy gate, a Heston
    quadrature failure, a lattice leg outside its no-arbitrage band, which raises and is caught)
    gives NaN for the affected Greeks with a warning.

Accuracy (measured worst case over the test grids; the tolerances in dlab/tests/greeks/
test_numerical_*.py hold these with >= 3x margin)
    black_scholes vs dlab.greeks.bsm (5 S x 4 T x 3 sigma x 2 (r, q) x call/put, b != r), where
    the Greek is not ~0: relative <= 1.4e-5 (first order), 2.6e-5 (second), 3.4e-3 (third);
    log-log slope of the error in h 2.0 +/- 0.15 (4.0 +/- 0.4 with Richardson); 10k cells, all
    14 Greeks: 0.14 s. European engines vs BSM (S 90/100/110, T 0.25/1, sigma 25%, absolute):
    LR binomial 501: delta 1.1e-7, gamma 7.6e-7, vega 1.1e-5, theta 3.3e-6, rho 1.1e-5;
    CRR 501: delta 4.3e-4, gamma 1.4e-4 (0.5%), vega 0.47 (3.3%), theta 0.23 (5.2%) - the CRR
    oscillation itself; FDM default grid: delta 1.1e-4, gamma 4.8e-5, vega 0.13 (0.45%), theta
    3.1e-2 (0.7%) - see Limitations. American calls with q = 0 vs BSM: BAW / BjS ~1e-6 or
    better, LR 1e-5, FDM as European. BAW / BjS American puts vs their own greeks=True: 1e-7
    relative. Merton (series) and Heston (CF) vs their analytic Greeks: delta 1.3e-8, gamma
    6e-10, vega 1.9e-6; Merton at lam = 0 vs BSM as black_scholes. Monte Carlo (200k paths,
    20 batches): inside Student-t / Bonferroni bands of BSM for all six first-order Greeks.

Units
    Raw calculus only (docs/conventions.md §2; display scaling lives in dlab.greeks.units):
    delta per unit S, vega per 1.00 sigma (or sqrt(v0)), theta / charm / veta / color per
    calendar year, rho per 1.00 r (q fixed), epsilon per 1.00 q (r fixed). T in years.

Input policy (docs/conventions.md §5; D-inf)
    ValueError for an unknown model / name / style (European-only models reject "american",
    baw / bjs reject "european"), reserved or unknown model_kwargs, a missing Merton / Heston
    parameter, invalid ``right``, an invalid BumpConfig, None or non-numeric S, K, T, r, sigma, q
    (naming the argument), +/-inf in any of them, S < 0, K <= 0, T < 0, sigma < 0, an invalid
    seed, or too few paths per Monte Carlo batch. Errors of the pricer at the centre point
    propagate unchanged.

Sources: specs/COMPONENT_CATALOG GP.C12, GV.C02, MS.C12; ERRATA GP-10, GP-15 (central tau
differences), MS-23, MS-27 (h_T <= 0.01 T, one-sided only at T = 0), MS-10 (MC gamma step),
GV-02 / MS-15 (rho_b), HP-28 (Heston sqrt(v0) vega); IMPLEMENTATION_PLAN §1.2 (clipped bumps
divided by the width taken), §4 Phase 2, §5; Phase 2 interface contract §0 (R1, R2, R3), §1
(D-inf, D-measure), §5; Glasserman (2004) §7.1 (finite-difference Greeks with common random
numbers), §4.1 (control variates: bias of an in-sample coefficient); Fornberg (1988)
(finite-difference weights on arbitrary nodes).

Limitations
    - Bump Greeks inherit the pricer's own error divided by h^k: lattice / PDE engines need the
      grid-aware spot steps above; CRR Greeks keep its O(1/n) oscillation (prefer method="lr").
      User-supplied spot_rel overrides the grid-aware rule.
    - finite_difference: the engine reuses the base n_space / n_time on every leg, but
      ``finite_difference.price`` sizes its domain half-width from sigma sqrt(T) and exposes no
      way to freeze it, so a sigma or T leg moves every node and the strike's position between
      nodes: vega / theta of off-the-money strikes carry that interpolation oscillation (0.45% /
      0.7% measured; the engine's own greeks=True vega re-solves on a frozen grid and is ~1e-4
      relative). Prefer the FDM's own first-order Greeks there.
    - Third-order Greeks from 1e-4 steps are limited by rounding (eps V / h^3): ~1e-3 relative
      at BS; for noisier pricers use larger steps or Richardson on the second-order Greeks.
    - Monte Carlo second / third order Greeks (especially in sigma, where the default 1e-4 step
      is kept) are noisy; raise sigma_abs / spot_rel and n_paths for them. The O(h^2) bias of the
      1e-2 S gamma stencil (-1.2e-4 relative at T = 1, ~-1% at T = 0.02) is not in the SE.
    - The consistency check costs one more stencil per checked cell and uses fixed tolerances
      (1%); a Greek whose step-h and step-2h values agree to 1% can still carry an O(h) error
      (forward stencils) of that size. American zero-volatility cells are only protected by
      this check (their exercise-time kinks are not located analytically).
    - The loop adapter calls the pricer once per market and stencil point (Python loop); a grid
      of many distinct (S, T, sigma) markets on a lattice / PDE engine is slow.
    - merton_mc time Greeks have no common random numbers (see above).
"""
from __future__ import annotations

import inspect
import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array, finalize
from .._util.rng import DEFAULT_SEED, make_rng
from .._util.validate import check_lognormal_inputs, check_style
from ..core.result import FIRST_ORDER, GREEK_FIELDS, VEGA_KINDS, GreekVector, PricingResult

__all__ = ["numerical_greeks", "BumpConfig", "MODELS", "DEFAULT_NAMES"]

#: named pricers the engine can drive (contract §5 list plus the two simulation cross-checks)
MODELS: tuple[str, ...] = ("black_scholes", "binomial", "finite_difference", "monte_carlo",
                           "baw", "bjs", "merton", "heston", "merton_mc", "heston_mc")
#: Greeks computed when ``names`` is not given
DEFAULT_NAMES: tuple[str, ...] = FIRST_ORDER

_TINY = 1e-12                       # the pricers' zero-vol / expiry thresholds
_MC = frozenset({"monte_carlo", "merton_mc", "heston_mc"})
_EURO_ONLY = frozenset({"black_scholes", "monte_carlo", "merton", "heston", "merton_mc",
                        "heston_mc"})
_AMER_ONLY = frozenset({"baw", "bjs"})
_HESTON = frozenset({"heston", "heston_mc"})
_REQUIRED = {"merton": ("lam", "mu_j", "delta"), "merton_mc": ("lam", "mu_j", "delta"),
             "heston": ("kappa", "theta", "xi", "rho"),
             "heston_mc": ("kappa", "theta", "xi", "rho")}
_RESERVED = ("S", "K", "T", "r", "sigma", "q", "right", "style", "greeks", "seed")
_NEAR_FACTOR = 10.0                 # "checked" when sigma sqrt(T) <= 10 spot_rel (or sigma <= 10 h)

_VARS = ("S", "sigma", "T", "r", "q")
#: field -> ({input: derivative order}, sign); time Greeks are d/dt = -d/dT
_SPEC: dict[str, tuple[dict[str, int], float]] = {
    "delta": ({"S": 1}, 1.0), "gamma": ({"S": 2}, 1.0), "vega": ({"sigma": 1}, 1.0),
    "theta": ({"T": 1}, -1.0), "rho": ({"r": 1}, 1.0), "epsilon": ({"q": 1}, 1.0),
    "vanna": ({"S": 1, "sigma": 1}, 1.0), "volga": ({"sigma": 2}, 1.0),
    "charm": ({"S": 1, "T": 1}, -1.0), "veta": ({"sigma": 1, "T": 1}, -1.0),
    "speed": ({"S": 3}, 1.0), "zomma": ({"S": 2, "sigma": 1}, 1.0),
    "color": ({"S": 2, "T": 1}, -1.0), "ultima": ({"sigma": 3}, 1.0),
}
_CENTRAL = {1: (-1, 1), 2: (-1, 0, 1), 3: (-2, -1, 1, 2)}
_FORWARD = {1: (0, 1), 2: (0, 1, 2), 3: (0, 1, 2, 3)}
_BASE = (0, 0, 0, 0, 0)
_PILOT = object()                   # seed sentinel: the Monte Carlo control-variate pilot run


# --------------------------------------------------------------------------- configuration


def _positive(name: str, v: Any, hi: float | None = None, *, allow_zero: bool = False) -> None:
    ok = (not isinstance(v, (bool, np.bool_)) and isinstance(v, (int, float, np.integer,
                                                                 np.floating))
          and math.isfinite(v) and (v >= 0.0 if allow_zero else v > 0.0)
          and (hi is None or v < hi))
    if not ok:
        rng = f"[0, {hi})" if allow_zero else (f"(0, {hi})" if hi is not None else "> 0")
        raise ValueError(f"BumpConfig.{name} must be a finite number {rng}, got {v!r}")


@dataclass(frozen=True)
class BumpConfig:
    """Finite-difference steps (raw units) and engine options; immutable.

    spot_rel   relative spot step h_S = spot_rel S; None = model default (module docstring)
    sigma_abs  absolute volatility step (per 1.00 of sigma / sqrt(v0))
    rate_abs   absolute step in r;  div_abs  absolute step in q
    t_floor, t_rel, t_cap   h_T = min(max(t_floor, t_rel T), t_cap T) (ERRATA MS-27);
               t_floor is also the forward step at expiry; t_cap < 0.25 keeps T - 4 h_T > 0
    richardson combine steps h and 2h (O(h^4) central)
    mc_batches number of independent Monte Carlo batches for the standard errors (>= 2)
    check_rtol, check_atol  tolerances of the step-h vs step-2h consistency check in
               degenerate / under-resolved cells (module docstring)
    """

    spot_rel: float | None = None
    sigma_abs: float = 1e-4
    rate_abs: float = 1e-4
    div_abs: float = 1e-4
    t_floor: float = 1e-4
    t_rel: float = 1e-3
    t_cap: float = 0.01
    richardson: bool = False
    mc_batches: int = 20
    check_rtol: float = 0.01
    check_atol: float = 1e-6

    def __post_init__(self) -> None:
        if self.spot_rel is not None:
            _positive("spot_rel", self.spot_rel, 0.25)
        for name in ("sigma_abs", "rate_abs", "div_abs", "t_floor", "t_rel"):
            _positive(name, getattr(self, name))
        _positive("t_cap", self.t_cap, 0.25)
        _positive("check_rtol", self.check_rtol, 1.0)
        _positive("check_atol", self.check_atol, allow_zero=True)
        if not isinstance(self.richardson, bool):
            raise ValueError(f"BumpConfig.richardson must be a bool, got {self.richardson!r}")
        b = self.mc_batches
        if isinstance(b, (bool, np.bool_)) or not isinstance(b, (int, np.integer)) or b < 2:
            raise ValueError(f"BumpConfig.mc_batches must be an integer >= 2, got {b!r}")

    def h_T(self, T):
        """Central time step h_T = min(max(t_floor, t_rel T), t_cap T) (ERRATA MS-27)."""
        T = np.asarray(T, dtype=float)
        return np.minimum(np.maximum(self.t_floor, self.t_rel * T), self.t_cap * T)


# --------------------------------------------------------------------------- validation


def _check_names(names: Any) -> tuple[str, ...]:
    if isinstance(names, str):
        if names == "all":
            return GREEK_FIELDS
        names = (names,)
    try:
        seq = tuple(names)
    except TypeError:
        raise ValueError(f"names must be a Greek field name, a tuple of them or 'all', got "
                         f"{names!r}") from None
    bad = [n for n in seq if not (isinstance(n, str) and n in GREEK_FIELDS)]
    if not seq or bad:
        raise ValueError(f"names must be non-empty and drawn from {GREEK_FIELDS} (or 'all'); "
                         f"got {names!r}")
    return tuple(dict.fromkeys(seq))


def _check_right(right: Any) -> np.ndarray:
    msg = f"right must be 'call' or 'put' (or an array-like of those strings), got {right!r}"
    if isinstance(right, str):
        if right not in ("call", "put"):
            raise ValueError(msg)
        return np.asarray(right)
    if right is None:
        raise ValueError(msg)
    try:
        a = np.asarray(right)
    except (TypeError, ValueError):
        raise ValueError(msg) from None
    if a.dtype.kind not in "UO" or a.size == 0:
        raise ValueError(msg)
    if not all(isinstance(x, str) and x in ("call", "put") for x in a.ravel().tolist()):
        raise ValueError(msg)
    return a.astype(str)


def _pricer(name: str):
    from ..models import (approximations, binomial, black_scholes, finite_difference, heston,
                          merton, monte_carlo)
    return {"black_scholes": black_scholes.price, "binomial": binomial.price,
            "finite_difference": finite_difference.price, "monte_carlo": monte_carlo.price,
            "baw": approximations.price, "bjs": approximations.price, "merton": merton.price,
            "heston": heston.price, "merton_mc": merton.price_mc,
            "heston_mc": heston.price_mc}[name]


def _check_kwargs(name: str | None, model_kwargs: Any) -> dict:
    if model_kwargs is None:
        kw: dict = {}
    elif isinstance(model_kwargs, Mapping):
        kw = dict(model_kwargs)
    else:
        raise ValueError(f"model_kwargs must be a mapping (dict) or None, got {model_kwargs!r}")
    for key in kw:
        if key in _RESERVED:
            raise ValueError(f"model_kwargs may not contain {key!r}: pass S, K, T, r, sigma, q, "
                             "right, style and seed as numerical_greeks arguments (greeks are "
                             "computed by bumping, never requested from the pricer)")
    if name is None:
        return kw
    if name in _AMER_ONLY and "method" in kw:
        raise ValueError(f"model_kwargs may not contain 'method' for model {name!r}: the "
                         "approximation is chosen by the model name ('baw' or 'bjs')")
    if name in _HESTON and "v0" in kw:
        raise ValueError("model_kwargs may not contain 'v0' for Heston: its sigma slot is "
                         "sqrt(v0); pass sigma = sqrt(v0) (vega is d/d sqrt(v0), vega_kind "
                         "'sqrt_v0')")
    missing = [p for p in _REQUIRED.get(name, ()) if p not in kw]
    if missing:
        raise ValueError(f"model {name!r} needs explicit model parameters in model_kwargs: "
                         f"missing {', '.join(missing)}")
    params = inspect.signature(_pricer(name)).parameters
    unknown = [k for k in kw if k not in params]
    if unknown:
        raise ValueError(f"model_kwargs {unknown} are not parameters of the {name!r} pricer")
    return kw


def _check_style(name: str | None, style: Any) -> str | None:
    if style is not None:
        check_style(style)
    if name is None:
        return style
    if name in _EURO_ONLY:
        if style == "american":
            raise ValueError(f"model {name!r} prices European exercise only; use 'binomial', "
                             "'finite_difference', 'baw' or 'bjs' for American style")
        return "european"
    if name in _AMER_ONLY:
        if style == "european":
            raise ValueError(f"model {name!r} prices American exercise only; use "
                             "'black_scholes', 'binomial' or 'finite_difference' for European "
                             "style")
        return "american"
    return style or "european"


# --------------------------------------------------------------------------- stencil weights


def _weights(t: np.ndarray, order: int) -> np.ndarray:
    """Finite-difference weights (per unit step) for derivative ``order`` at 0 from the node
    offsets ``t`` (shape (m, N), in units of h): solves sum_k w_k t_k^j / j! = delta_{j,order},
    j = 0..N-1, per row (Fornberg's weights on arbitrary nodes)."""
    m, N = t.shape
    j = np.arange(N)
    fact = np.cumprod(np.maximum(j, 1)).astype(float)       # j! for j = 0..N-1 (N <= 4)
    A = t[:, None, :] ** j[None, :, None] / fact[None, :, None]
    rhs = np.zeros((m, N, 1))
    rhs[:, order, 0] = 1.0
    return np.linalg.solve(A, rhs)[..., 0]


# --------------------------------------------------------------------------- engine


class _Engine:
    """Evaluates the stencils of the requested Greeks on the live (non-NaN) cells."""

    def __init__(self, name, fn, kw, style, bumps, cells, w, names, seed):
        self.name, self.fn, self.kw, self.style, self.bumps = name, fn, kw, style, bumps
        self.S, self.K, self.T, self.r, self.sig, self.q = cells
        self.w, self.names = w, names
        self.n = self.S.size
        self.mc = name in _MC
        self.calls = 0
        self.warnings: list[str] = []
        self.measure: str | None = None
        self.model_id: str | None = None
        self.grid: dict[int, tuple[int, int, float]] = {}
        self.pilot_seed: int | None = None
        self.beta: dict[tuple, np.ndarray] = {}   # stencil point -> per-cell fixed CV beta
        # markets: unique (S, T, r, sigma, q, right) rows -> group id per cell
        rows = np.column_stack([self.S, self.T, self.r, self.sig, self.q,
                                (self.w == "call").astype(float)])
        _, first, inv = np.unique(rows, axis=0, return_index=True, return_inverse=True)
        self.gid = np.asarray(inv).reshape(-1)
        self.n_groups = first.size
        self.minK = np.full(self.n_groups, np.inf)
        np.minimum.at(self.minK, self.gid, self.K)
        # Monte Carlo batches
        self.diag_extra: dict[str, Any] = {}
        if self.mc:
            B = bumps.mc_batches
            rng, info = make_rng(seed)
            self.seeds = [int(s) for s in rng.integers(0, 2**63 - 1, size=B, dtype=np.int64)]
            params = inspect.signature(fn).parameters
            # integral floats accepted exactly as monte_carlo.price does (fix round E8)
            from ..models.monte_carlo import _check_count as _mc_count
            total = _mc_count("n_paths", self.kw.pop("n_paths", params["n_paths"].default), 1)
            npb = total // B
            antithetic = self.kw.get("antithetic", params["antithetic"].default
                                     if "antithetic" in params else False)
            need = 4 if antithetic else 2
            if npb < need:
                raise ValueError(f"n_paths = {total} gives {npb} paths per batch over {B} "
                                 f"batches; each batch needs >= {need} (raise n_paths or lower "
                                 "BumpConfig.mc_batches)")
            self.npb = npb
            self.diag_extra.update(info)
            self.diag_extra.update(n_batches=B, n_paths_per_batch=npb)
            # control variate (monte_carlo only): a beta estimated in sample inside every batch
            # is an O(1/npb) bias shared by all batches and absent from the batch SE (fix round
            # E4); fix beta from an independent pilot run instead (unbiased for any fixed beta)
            if name == "monte_carlo":
                cv_on = self.kw.get("control_variate", params["control_variate"].default)
                if not cv_on:
                    self.diag_extra["control_variate"] = "off"
                elif "cv_beta" in self.kw:
                    self.diag_extra["control_variate"] = "fixed (caller cv_beta)"
                else:
                    self.pilot_seed = int(rng.integers(0, 2**63 - 1, dtype=np.int64))
                    self.diag_extra.update(
                        control_variate=("pilot_beta: fixed per cell and stencil point "
                                         "from an independent pilot run (n_paths_per_batch "
                                         "paths, seed pilot_seed, common random numbers "
                                         "across the stencil), shared by every batch"),
                        pilot_seed=self.pilot_seed)
        else:
            self.seeds = [None]

    # ---- pricer calls -----------------------------------------------------------------

    def _record(self, res: Any) -> np.ndarray:
        if isinstance(res, PricingResult):
            if self.measure is None:
                self.measure, self.model_id = res.measure, res.model_id
            return np.asarray(res.price, dtype=float).reshape(-1)
        return np.asarray(res, dtype=float)

    def _market(self, g, S, K, T, r, s, q, right, seed, is_base, cells=None, pt=_BASE):
        name, kw = self.name, dict(self.kw)
        self.calls += 1
        if name == "binomial":
            return _pricer(name)(S, K, T, r, s, q, right, style=self.style, **kw)
        if name == "finite_difference":
            if not is_base and g in self.grid:
                kw.setdefault("n_space", self.grid[g][0])
                kw.setdefault("n_time", self.grid[g][1])
            res = _pricer(name)(S, K, T, r, s, q, right, style=self.style, **kw)
            if is_base:
                d = res.diagnostics
                if "n_space" in d and "n_time" in d and "dx" in d:
                    self.grid[g] = (int(d["n_space"]), int(d["n_time"]), float(d["dx"]))
            return res
        if name in _AMER_ONLY:
            return _pricer(name)(S, K, T, r, s, q, right, method=name, **kw)
        if name == "merton":
            return _pricer(name)(S, K, T, r, s, q, right, **kw)
        if name == "heston":
            return _pricer(name)(S, K, T, r, q, right, v0=s * s, **kw)
        if name == "monte_carlo":
            if seed is _PILOT:          # pilot run: in-sample beta, independent seed
                seed = self.pilot_seed
            elif pt in self.beta and cells is not None:
                kw["cv_beta"] = self.beta[pt][cells]
            return _pricer(name)(S, K, T, r, s, q, right, seed=seed, n_paths=self.npb, **kw)
        if name == "merton_mc":
            return _pricer(name)(S, K, T, r, s, q, right, seed=seed, n_paths=self.npb, **kw)
        if name == "heston_mc":
            return _pricer(name)(S, K, T, r, q, right, v0=s * s, seed=seed, n_paths=self.npb,
                                 **kw)
        raise AssertionError(name)  # pragma: no cover

    def _price(self, idx, S, T, r, s, q, seed, is_base, pt=_BASE) -> np.ndarray:
        """Prices at bumped inputs for the cells ``idx`` (1-D arrays aligned with idx)."""
        K, w = self.K[idx], self.w[idx]
        out = np.full(idx.size, np.nan)
        if self.name == "black_scholes":
            self.calls += 1
            right = str(w[0]) if np.all(w == w[0]) else w
            return self._record(_pricer("black_scholes")(S, K, T, r, s, q, right))
        if self.name is None:
            for rv in np.unique(w):
                m = w == rv
                kw = dict(self.kw)
                if self.style is not None:
                    kw["style"] = self.style
                self.calls += 1
                res = self.fn(S[m], K[m], T[m], r[m], s[m], q[m], str(rv), **kw)
                if not isinstance(res, PricingResult) and self.measure is None:
                    self.measure = "Q"
                    self.model_id = "callable:" + getattr(self.fn, "__qualname__",
                                                          type(self.fn).__name__)
                arr = self._record(res)
                try:
                    out[m] = np.broadcast_to(arr, (int(m.sum()),))
                except ValueError:
                    raise ValueError(f"callable model returned prices of shape {arr.shape}; "
                                     f"expected shape ({int(m.sum())},) (one price per cell; "
                                     "inputs are equal-length 1-D arrays)") from None
            return out
        gids = self.gid[idx]
        order = np.argsort(gids, kind="stable")
        bounds = np.flatnonzero(np.diff(gids[order])) + 1
        for chunk in np.split(order, bounds):
            i0 = chunk[0]
            res = self._market(int(gids[i0]), float(S[i0]), K[chunk], float(T[i0]),
                               float(r[i0]), float(s[i0]), float(q[i0]), str(w[i0]), seed,
                               is_base, cells=idx[chunk], pt=pt)
            if seed is _PILOT:   # record the pilot's beta for these cells at this point
                b = res.diagnostics.get("cv_beta")
                b = (np.zeros(chunk.size) if b is None
                     else np.asarray(b, dtype=float).reshape(-1))
                self.beta.setdefault(pt, np.zeros(self.n))[idx[chunk]] = np.where(
                    np.isfinite(b), b, 0.0)
            out[chunk] = self._record(res)
        return out

    def _pilot(self, pt, idx, h) -> None:
        """Control-variate beta per cell at stencil point ``pt`` from the independent pilot run
        (``pilot_seed``, one batch of paths, the same seed at every point: common random
        numbers, so the betas vary smoothly across the stencil). Any beta independent of the
        batches leaves them unbiased; 0 (no control variate) where the pilot simulates nothing
        or the pricer raises."""
        self.beta.setdefault(pt, np.zeros(self.n))
        self._leg(pt, idx, _PILOT, h)

    def _leg(self, pt, idx, seed, h):
        """Prices at stencil point ``pt`` (node index per input) for cells ``idx``."""
        x = {v: getattr(self, "sig" if v == "sigma" else v)[idx] for v in _VARS}
        for v, i in zip(_VARS, pt):
            if i:
                x[v] = x[v] + i * h[v][idx]
        is_base = pt == _BASE
        if is_base and seed is not _PILOT:
            return self._price(idx, x["S"], x["T"], x["r"], x["sigma"], x["q"], seed, True, pt)
        try:
            return self._price(idx, x["S"], x["T"], x["r"], x["sigma"], x["q"], seed, False, pt)
        except ValueError as exc:
            if seed is _PILOT:   # the batch legs report it
                return np.full(idx.size, np.nan)
            self.warnings.append(f"the pricer raised at a bump leg ({exc}); the Greeks that "
                                 "use that leg are NaN in those cells")
            return np.full(idx.size, np.nan)

    # ---- steps, modes, plan ------------------------------------------------------------

    def _spot_rel(self) -> tuple[np.ndarray, str]:
        b = self.bumps
        if b.spot_rel is not None:
            return np.full(self.n, float(b.spot_rel)), "user"
        if self.mc:
            return np.full(self.n, 1e-2), "monte_carlo_1e-2"
        if self.name == "binomial":
            params = inspect.signature(_pricer("binomial")).parameters
            method = self.kw.get("method", params["method"].default)
            if method == "crr":
                steps = self.kw.get("steps", params["steps"].default)
                with np.errstate(invalid="ignore"):
                    lat = 2.0 * self.sig * np.sqrt(self.T / float(steps))
                return np.maximum(1e-4, np.nan_to_num(lat)), "crr_lattice"
        if self.name == "finite_difference":
            dx = np.array([self.grid.get(g, (0, 0, 0.0))[2] for g in range(self.n_groups)])
            return np.maximum(1e-4, 2.0 * dx[self.gid]), "fdm_grid"
        return np.full(self.n, 1e-4), "default_1e-4"

    def run(self) -> dict:
        b, n = self.bumps, self.n
        B = len(self.seeds)
        allidx = np.arange(n)
        h = {"sigma": np.full(n, b.sigma_abs), "r": np.full(n, b.rate_abs),
             "q": np.full(n, b.div_abs),
             "T": np.where(self.T > _TINY, b.h_T(self.T), b.t_floor), "S": np.zeros(n)}
        # 0) Monte Carlo control variate: pilot beta at the centre (other points before 4)
        if self.pilot_seed is not None:
            self._pilot(_BASE, allidx, h)
        # 1) centre point (per batch); records the FDM grid used for each market
        vals = [{_BASE: self._leg(_BASE, allidx, sd, h)} for sd in self.seeds]
        rel, rule = self._spot_rel()
        h["S"] = rel * np.where(self.S > 0.0, self.S, self.minK[self.gid])
        # 2) stencil modes: forward where a (doubled) central stencil would leave the domain
        ext = {v: 1 for v in _VARS}
        for g in self.names:
            for v, o in _SPEC[g][0].items():
                ext[v] = max(ext[v], 2 if o == 3 else 1)
        fwd = {"S": self.S - 2 * ext["S"] * h["S"] <= 0.0,
               "sigma": self.sig - 2 * ext["sigma"] * h["sigma"] <= _TINY,
               "T": self.T - 2 * ext["T"] * h["T"] <= _TINY,
               "r": np.zeros(n, bool), "q": np.zeros(n, bool)}
        degenerate = (self.T <= _TINY) | (self.sig <= _TINY) | (self.S == 0.0)
        checked = degenerate | fwd["S"] | fwd["sigma"] | fwd["T"]
        if not self.mc and rule in ("user", "default_1e-4"):
            checked |= (self.sig * np.sqrt(self.T) <= _NEAR_FACTOR * rel)
            checked |= self.sig <= _NEAR_FACTOR * b.sigma_abs
        need2 = np.ones(n, bool) if b.richardson else checked
        # a Dirac gamma makes every higher spot derivative undefined, but odd stencils cancel
        # across it symmetrically (speed reads 0 at a T = 0, S = K kink): probe gamma in the
        # checked cells even when it was not requested (R2)
        fields = list(self.names)
        domain = {g: np.ones(n, bool) for g in fields}
        if (checked.any() and "gamma" not in fields
                and any(_SPEC[g][0].get("S", 0) >= 2 for g in fields)):
            fields.append("gamma")
            domain["gamma"] = checked
        # 3) plan: (field, scale, mask, vars, forward-combo) and the points each needs
        need: dict[tuple, np.ndarray] = {}
        plans = []
        for g in fields:
            spec = _SPEC[g][0]
            vs = list(spec)
            for combo in itertools.product((False, True), repeat=len(vs)):
                m = domain[g].copy()
                for v, c in zip(vs, combo):
                    m &= fwd[v] == c
                for s in (1, 2):
                    ms = m if s == 1 else m & need2
                    if not ms.any():
                        continue
                    nodes = [tuple(s * i for i in (_FORWARD if c else _CENTRAL)[spec[v]])
                             for v, c in zip(vs, combo)]
                    for ks in itertools.product(*nodes):
                        pt = tuple(ks[vs.index(v)] if v in vs else 0 for v in _VARS)
                        need[pt] = need[pt] | ms if pt in need else ms.copy()
                    plans.append((g, s, ms, vs, combo, nodes))
        # 4) evaluate every point (common random numbers: one seed per batch for all points)
        if self.pilot_seed is not None:
            for pt, m in need.items():
                if pt != _BASE:
                    self._pilot(pt, np.flatnonzero(m), h)
        for bi, sd in enumerate(self.seeds):
            for pt, m in need.items():
                if pt == _BASE:
                    continue
                idx = np.flatnonzero(m)
                arr = np.full(n, np.nan)
                arr[idx] = self._leg(pt, idx, sd, h)
                vals[bi][pt] = arr
        # 5) combine
        D = {g: {s: np.full((B, n), np.nan) for s in (1, 2)} for g in fields}
        anyfwd = {g: np.zeros(n, bool) for g in fields}
        for g, s, ms, vs, combo, nodes in plans:
            idx = np.flatnonzero(ms)
            spec, sign = _SPEC[g]
            wts = []
            for v, nd in zip(vs, nodes):
                x0 = (self.sig if v == "sigma" else getattr(self, v))[idx]
                hv = h[v][idx]
                off = np.stack([((x0 + i * hv) - x0) / hv for i in nd], axis=1)
                wts.append(_weights(off, spec[v]) / hv[:, None] ** spec[v])
            if any(combo):
                anyfwd[g][idx] = True
            for bi in range(B):
                acc = np.zeros(idx.size)
                for pos in itertools.product(*(range(len(nd)) for nd in nodes)):
                    ks = [nodes[a][p] for a, p in enumerate(pos)]
                    pt = tuple(ks[vs.index(v)] if v in vs else 0 for v in _VARS)
                    wt = np.ones(idx.size)
                    for a, p in enumerate(pos):
                        wt = wt * wts[a][:, p]
                    acc = acc + wt * vals[bi][pt][idx]
                D[g][s][bi, idx] = sign * acc
        base_b = np.stack([vals[bi][_BASE] for bi in range(B)])
        price = base_b.mean(axis=0)
        out: dict[str, Any] = {"price": price, "h": h, "checked": checked}
        se: dict[str, np.ndarray] = {}
        if B > 1:
            se["price"] = base_b.std(axis=0, ddof=1) / math.sqrt(B)
        P = self.S + self.K
        xs = np.where(self.S > 0.0, self.S, self.K)
        base_nan = ~np.isfinite(price)
        bad_of: dict[str, np.ndarray] = {}
        for g in fields:
            d1, d2 = D[g][1], D[g][2]
            if b.richardson:
                p = np.where(anyfwd[g], 1.0, 2.0)
                f = 2.0 ** p
                with np.errstate(invalid="ignore"):
                    per = np.where(np.isfinite(d2), (f * d1 - d2) / (f - 1.0), d1)
            else:
                per = d1
            val = per.mean(axis=0)
            if B > 1:
                se[g] = per.std(axis=0, ddof=1) / math.sqrt(B)
            # consistency check in degenerate / under-resolved cells
            k = _SPEC[g][0].get("S", 0)
            with np.errstate(invalid="ignore"):
                m1, m2 = d1.mean(axis=0), d2.mean(axis=0)
                tol = (b.check_rtol * np.maximum(np.abs(m1), np.abs(m2))
                       + b.check_atol * P / xs**k)
                if B > 1:
                    tol = tol + 4.0 * (d1 - d2).std(axis=0, ddof=1) / math.sqrt(B)
                bad = checked & np.isfinite(m1) & np.isfinite(m2) & ~(np.abs(m1 - m2) <= tol)
            bad_of[g] = bad
            if g not in self.names:
                continue
            nbad = int(bad.sum())
            if nbad:
                vs = " x ".join(f"{v}" for v in _SPEC[g][0])
                self.warnings.append(
                    f"{g}: NaN at {nbad} cell(s) where the step-h and step-2h differences "
                    f"disagree: the {vs} stencil spans a kink, a Dirac mass or a scale it cannot "
                    "resolve (expiry, zero volatility, S = 0, or sigma sqrt(T) below the spot "
                    "step; owner decision R2: no plausible-looking finite value)")
            val = np.where(bad | base_nan, np.nan, val)
            if B > 1:
                se[g] = np.where(bad | base_nan, np.nan, se[g])
            leg_nan = ~np.isfinite(val) & ~bad & ~base_nan
            if leg_nan.any():
                self.warnings.append(f"{g}: NaN at {int(leg_nan.sum())} cell(s): the pricer "
                                     "returned NaN at a bump leg")
            out[g] = val
        kink = bad_of.get("gamma")
        if kink is not None and kink.any():
            for g in self.names:
                if g == "gamma" or _SPEC[g][0].get("S", 0) < 2:
                    continue
                extra = kink & np.isfinite(out[g])
                if extra.any():
                    out[g] = np.where(extra, np.nan, out[g])
                    if B > 1:
                        se[g] = np.where(extra, np.nan, se[g])
                    self.warnings.append(
                        f"{g}: NaN at {int(extra.sum())} cell(s) where gamma is a Dirac mass or "
                        "unresolved (step-h and step-2h gamma disagree), so every higher spot "
                        "derivative is undefined there (owner decision R2)")
        if base_nan.any():
            self.warnings.append(f"the pricer returned NaN at the centre point in "
                                 f"{int(base_nan.sum())} cell(s); their Greeks are NaN")
        out["stderr"] = se
        out["rule"] = rule
        return out


# --------------------------------------------------------------------------- public API


def numerical_greeks(model, S, K, T, r, sigma, q=0.0, right="call", *, style=None,
                     names=DEFAULT_NAMES, bumps=None, seed=DEFAULT_SEED, model_kwargs=None,
                     vega_kind=None) -> GreekVector:
    """Finite-difference Greeks of ``model`` at (S, K, T, r, sigma, q, right).

    See the module docstring for models, stencils, steps, Monte Carlo batches, degenerate cells,
    accuracy and limitations. Returns a GreekVector with the requested ``names`` filled (R1
    shapes), ``vega_kind`` "sqrt_v0" for Heston, and extras "price", "rho_b" (when rho and
    epsilon are requested), "stderr" (Monte Carlo) and "diagnostics".
    """
    names = _check_names(names)
    if bumps is None:
        bumps = BumpConfig()
    elif not isinstance(bumps, BumpConfig):
        raise ValueError(f"bumps must be a BumpConfig or None, got {bumps!r}")
    if isinstance(model, str):
        if model not in MODELS:
            raise ValueError(f"unknown model {model!r}; choose one of {MODELS} or pass a "
                             "callable f(S, K, T, r, sigma, q, right, **kw)")
        name, fn = model, _pricer(model)
    elif callable(model):
        name, fn = None, model
    else:
        raise ValueError(f"model must be a name in {MODELS} or a callable, got {model!r}")
    style = _check_style(name, style)
    kw = _check_kwargs(name, model_kwargs)
    if name is not None:
        if vega_kind is not None:
            raise ValueError("vega_kind is fixed by a named model ('sqrt_v0' for Heston, "
                             "'sigma' otherwise); it can only be set for a callable")
        vk = "sqrt_v0" if name in _HESTON else "sigma"
    else:
        vk = "sigma" if vega_kind is None else vega_kind
        if vk not in VEGA_KINDS:
            raise ValueError(f"vega_kind must be one of {VEGA_KINDS}, got {vk!r}")

    scalar = all_scalar(S, K, T, r, sigma, q, right)
    arrs = [as_float_array(x, nm) for x, nm in ((S, "S"), (K, "K"), (T, "T"), (r, "r"),
                                                 (sigma, "sigma"), (q, "q"))]
    check_lognormal_inputs(S=arrs[0], K=arrs[1], T=arrs[2], sigma=arrs[4], r=arrs[3],
                           q=arrs[5])
    w = _check_right(right)
    shape = np.broadcast_shapes(*(a.shape for a in arrs), w.shape)
    flat = [np.broadcast_to(a, shape).reshape(-1) for a in arrs]
    wflat = np.broadcast_to(w, shape).reshape(-1)
    live = ~np.isnan(np.stack(flat)).any(axis=0)
    size = int(np.prod(shape, dtype=np.int64))

    full = {g: np.full(size, np.nan) for g in names}
    price = np.full(size, np.nan)
    hS, hT = np.full(size, np.nan), np.full(size, np.nan)
    se_full: dict[str, np.ndarray] = {}
    diag: dict[str, Any] = {"model_id": None, "measure": None, "vega_kind": vk,
                            "method": "central_difference", "richardson": bumps.richardson,
                            "h_sigma": float(bumps.sigma_abs), "h_r": float(bumps.rate_abs),
                            "h_q": float(bumps.div_abs), "n_pricer_calls": 0, "warnings": []}
    mc = name in _MC
    if mc:
        diag.update(seed=None, seed_drawn=False)
    grid_full = None
    if live.any():
        idx = np.flatnonzero(live)
        eng = _Engine(name, fn, kw, style, bumps, [a[idx] for a in flat], wflat[idx], names,
                      seed)
        res = eng.run()
        for g in names:
            full[g][idx] = res[g]
        price[idx] = res["price"]
        hS[idx], hT[idx] = res["h"]["S"], res["h"]["T"]
        if mc:
            for key, v in res["stderr"].items():
                se_full[key] = np.full(size, np.nan)
                se_full[key][idx] = v
        diag.update(model_id=eng.model_id, measure=eng.measure, spot_step=res["rule"],
                    n_pricer_calls=eng.calls, warnings=list(dict.fromkeys(eng.warnings)),
                    **eng.diag_extra)
        if name == "finite_difference" and eng.grid:
            grid_full = {k: np.full(size, np.nan) for k in ("n_space", "n_time", "dx")}
            for j, key in enumerate(("n_space", "n_time", "dx")):
                per = np.array([eng.grid.get(gg, (np.nan,) * 3)[j]
                                for gg in range(eng.n_groups)], dtype=float)
                grid_full[key][idx] = per[eng.gid]
    else:
        if mc:   # validate / record the seed even when nothing is simulated (R3)
            diag.update(make_rng(seed)[1])
        diag.update(spot_step=None)
    if diag["model_id"] is None and name is not None:
        diag["model_id"] = _default_model_id(name, kw)
    if diag["measure"] is None:
        diag["measure"] = _DEFAULT_MEASURE.get(name, "Q")

    shp = lambda a: a.reshape(shape)  # noqa: E731
    diag["h_S"], diag["h_T"] = shp(hS), shp(hT)
    if grid_full is not None:
        diag["grid"] = {k: shp(v) for k, v in grid_full.items()}
    extras: dict[str, Any] = {"price": shp(price)}
    if "rho" in names and "epsilon" in names:
        extras["rho_b"] = shp(full["rho"] + full["epsilon"])
    if mc:
        extras["stderr"] = {k: shp(v) for k, v in se_full.items()} if se_full else \
            {g: shp(np.full(size, np.nan)) for g in (*names, "price")}
    extras["diagnostics"] = diag
    gv = GreekVector(extras=extras, vega_kind=vk, **{g: shp(full[g]) for g in names})
    res_out = finalize(PricingResult(shp(price), gv), scalar, shape=None if scalar else shape)
    return res_out.greeks


def _default_model_id(name: str, kw: dict) -> str:
    """model_id when no cell was priced (every cell NaN): the D-measure string the pricer would
    report for these model_kwargs ("binomial:<method>", "finite_difference:<scheme>"; fix round
    E5), the model name otherwise (monte_carlo, merton, heston, merton_mc, heston_mc, baw, bjs)."""
    if name in ("binomial", "finite_difference"):
        key = "method" if name == "binomial" else "scheme"
        default = inspect.signature(_pricer(name)).parameters[key].default
        return f"{name}:{kw.get(key, default)}"
    return name
_DEFAULT_MEASURE = {"merton": "Q-model:merton", "merton_mc": "Q-model:merton",
                    "heston": "Q-model:heston", "heston_mc": "Q-model:heston"}
