"""Synthetic data: a Black-Scholes option chain and exact geometric-Brownian-motion paths.

Purpose
    Known-truth inputs for tests, notebooks and later phases (MFIV, variance swaps, surface fits,
    hedging simulations): ``bs_chain`` builds an ``OptionChainSnapshot`` whose mids are
    generalized-BSM prices (``dlab.models.black_scholes.price``), so F = S e^{(r - q) tau} and
    DF = e^{-r tau} are known exactly; ``gbm_paths`` simulates GBM price paths with an EXPLICIT
    physical drift ``mu`` (there is no default drift and nothing silently equals r).

Equations
    bs_chain: mid = BSM(S, K, tau, r, sigma(K, tau), q, right) [+ optional N(0, noise^2) price
        noise, floored at 0]; symmetric quotes around the (noisy) mid with half-spread
        h = max(rel_spread * mid, min_spread) / 2: bid = max(mid - h, 0), ask = mid + h.
        Rows are ordered by (tau, K, right = call then put).
    gbm_paths: exact log-Euler (the exact transition of GBM, no discretization bias for any dt):
        ln S_{k+1} = ln S_k + (mu - sigma^2/2) dt + sigma sqrt(dt) Z_k,  Z_k iid N(0, 1),
        so E[S_t] = S0 e^{mu t} and ln(S_t/S0) ~ N((mu - sigma^2/2) t, sigma^2 t).

Units
    S, K, prices in currency per unit of underlying; tau, dt in years (ACT/365F for calendar time;
    pass dt = 1/252 for trading sessions and say so); r, q, mu, sigma annualized continuous
    decimals.
    ``mu`` is the drift of the PRICE (E[S_t] = S0 e^{mu t}); for a total-return drift with dividend
    yield q pass mu - q.

Measure labels
    The chain is a ``"traded"``-schema object built from Q prices (it stands in for market quotes).
    ``GBMPaths.measure`` defaults to ``"P"`` (a physical drift was given); pass ``measure="Q"`` when
    you deliberately simulate with mu = r - q.

Randomness (owner decision R3)
    ``seed`` defaults to ``dlab._util.rng.DEFAULT_SEED`` (= 0), so results repeat by default; an
    explicit ``seed=None`` draws fresh entropy, recorded in ``GBMPaths.diagnostics["seed"]`` so the
    run can be replayed; a ``numpy.random.Generator`` is used as given. ``bs_chain`` draws random
    numbers only when ``noise > 0`` and records the same seed information in the snapshot's
    ``diagnostics`` (``seed``, ``seed_drawn``, ``noise``, ``random_draws``), so a noisy chain built
    with ``seed=None`` is replayed by ``bs_chain(..., seed=snap.diagnostics["seed"])``.

Sources: Phase 2 interface contract §8 (synthetic.bs_chain, gbm_paths with explicit mu);
    IMPLEMENTATION_PLAN.md §2.4, §4 Phase 2; docs/conventions.md §7 (explicit physical drift,
    point-in-time); catalog VS.C06 (synthetic chain for the parity gate); ERRATA VS-06 / VS-15
    (simulations must state the P-drift mu), VS-23 (synthetic F known: S e^{(r-q)T}); Phase 2
    substrate review M1 (per-expiry strike sets follow their expiry), m4 (seed provenance).

Limitations
    * Flat r and q per chain (scalars); no discrete dividends; the smile callable must be
      vectorized over (K, tau) arrays and return volatilities >= 0.
    * Quote noise is additive Gaussian in price units, floored at 0, so very cheap wings are biased
      upward when noise is comparable to their price; spreads are symmetric except where the bid is
      floored at 0.
    * ``gbm_paths`` has constant mu and sigma (no jumps, no stochastic volatility); the Phase 5 path
      engine generalizes it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .._util.rng import DEFAULT_SEED, make_rng
from ..core.result import validate_measure
from .schemas import OptionChainSnapshot, PriceSeries, _scalar, _vec, to_utc_instant

__all__ = ["bs_chain", "gbm_paths", "GBMPaths", "SYNTHETIC_ASOF"]

#: fixed default snapshot time of synthetic chains (a 16:00 New York close, in UTC)
SYNTHETIC_ASOF = np.datetime64("2026-01-02T21:00:00", "us")


def _strike_sets(strikes: Any, n_tau: int) -> list[np.ndarray]:
    """Shared 1-D strikes or one 1-D array per expiry -> list of sorted unique strike arrays."""
    per_expiry = (isinstance(strikes, (list, tuple)) and len(strikes) == n_tau and len(strikes) > 0
                  and all(np.ndim(s) >= 1 for s in strikes))
    sets = list(strikes) if per_expiry else [strikes] * n_tau
    out = []
    for j, s in enumerate(sets):
        k = _vec(s, "strikes", None, allow_nan=False, lower=0.0, strict=True,
                 what="strikes of one expiry")
        if k.size == 0:
            raise ValueError(f"strikes for expiry {j} are empty")
        if np.unique(k).size != k.size:
            raise ValueError(f"strikes must be unique within an expiry (expiry {j})")
        out.append(np.sort(k))
    return out


def bs_chain(S: float, r: float, q: float, sigma: float | Callable[[np.ndarray, np.ndarray], Any],
             taus: Any, strikes: Any, *, rel_spread: float = 0.02, min_spread: float = 0.0,
             noise: float = 0.0, seed: Any = DEFAULT_SEED, asof: Any = SYNTHETIC_ASOF,
             underlying: str = "SYN", multiplier: float = 100.0) -> OptionChainSnapshot:
    """European call + put quotes priced by generalized BSM at every (tau, K).

    ``sigma``: a scalar or a vectorized callable ``sigma(K, tau)`` (arrays of the chain rows ->
    vols). ``taus`` may be given in any order; ``strikes``: one 1-D array shared by every expiry,
    or a list with one 1-D array per expiry in the order of ``taus`` (each set stays with its
    expiry when the rows are sorted). ``rel_spread`` in [0, 2): full bid-ask spread as a fraction of the mid;
    ``min_spread`` >= 0: absolute floor on the full spread; ``noise`` >= 0: sd of additive Gaussian
    price noise on each mid (seeded by ``seed``). F is left unset so a parity fit must recover it.
    Raises ValueError for invalid input.
    """
    from ..models import black_scholes as _bs

    S = _scalar(S, "spot S", lower=0.0, strict=True)
    r = _scalar(r, "rate r")
    q = _scalar(q, "dividend yield q")
    rel_spread = _scalar(rel_spread, "rel_spread", lower=0.0)
    if rel_spread >= 2.0:
        raise ValueError(f"rel_spread must be < 2 (a full spread of 2 x mid puts the bid at 0), "
                         f"got {rel_spread!r}")
    min_spread = _scalar(min_spread, "min_spread", lower=0.0)
    noise = _scalar(noise, "noise", lower=0.0)
    rng, info = make_rng(seed)
    t = _vec(taus, "taus", None, allow_nan=False, lower=0.0, strict=True, what="expiries")
    if t.size == 0 or np.unique(t).size != t.size:
        raise ValueError("taus must be a non-empty array of unique expiries (years)")
    ks = _strike_sets(strikes, t.size)           # ks[j] belongs to taus[j] (input order)
    order = np.argsort(t, kind="stable")         # sort the expiries WITH their strike sets
    t = t[order]
    ks = [ks[j] for j in order]

    tau_rows = np.concatenate([np.full(2 * k.size, tj) for tj, k in zip(t, ks)])
    K_rows = np.concatenate([np.repeat(k, 2) for k in ks])
    right_rows = np.array(["call", "put"] * (K_rows.size // 2), dtype="<U4")

    if callable(sigma):
        sig = np.asarray(sigma(K_rows.copy(), tau_rows.copy()), dtype=float)
        try:
            sig = np.broadcast_to(sig, K_rows.shape).astype(float)
        except ValueError:
            raise ValueError(f"sigma(K, tau) must return one volatility per row "
                             f"({K_rows.size}), got shape {sig.shape}") from None
        if not np.all(np.isfinite(sig)) or np.any(sig < 0.0):
            raise ValueError("sigma(K, tau) must return finite volatilities >= 0")
    else:
        sig = np.full(K_rows.shape, _scalar(sigma, "volatility sigma", lower=0.0))

    mid = np.empty(K_rows.size)
    for right in ("call", "put"):
        m = right_rows == right
        res = _bs.price(S, K_rows[m], tau_rows[m], r, sig[m], q, right)
        mid[m] = np.asarray(res.price, dtype=float).reshape(-1)
    if noise > 0.0:
        mid = np.maximum(mid + noise * rng.standard_normal(mid.size), 0.0)
    half = 0.5 * np.maximum(rel_spread * mid, min_spread)
    bid = np.maximum(mid - half, 0.0)
    ask = mid + half
    diagnostics = {"source": "dlab.data.synthetic.bs_chain", "seed": info["seed"],
                   "seed_drawn": info["seed_drawn"], "noise": noise,
                   "random_draws": bool(noise > 0.0)}
    return OptionChainSnapshot(to_utc_instant(asof, "asof"), underlying, S, tau_rows, K_rows,
                               right_rows, bid, ask, r=r, q=q, mid=mid, multiplier=multiplier,
                               style="european", diagnostics=diagnostics)


@dataclass(frozen=True, slots=True)
class GBMPaths:
    """Simulated GBM price paths: ``paths[i, k]`` = S at ``times[k]`` on path i (read-only)."""

    times: np.ndarray
    paths: np.ndarray
    mu: float
    sigma: float
    dt: float
    measure: str = "P"
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def log_returns(self) -> np.ndarray:
        """Per-step decimal log returns, shape (n_paths, n_steps)."""
        return np.diff(np.log(self.paths), axis=1)

    def as_price_series(self, i: int, *, start: Any, step: Any) -> PriceSeries:
        """Path ``i`` as a ``PriceSeries`` dated ``start + k * step`` (numpy datetime64 /
        timedelta64; the calendar spacing is the caller's statement, independent of ``dt``)."""
        start64 = np.datetime64(start)
        if np.isnat(start64):
            raise ValueError("start must be a valid datetime64")
        if not isinstance(step, np.timedelta64) or step <= np.timedelta64(0, "us"):
            raise ValueError("step must be a positive numpy.timedelta64")
        dates = start64 + step * np.arange(self.times.size)
        return PriceSeries(dates, self.paths[i], name=f"gbm[{i}]", measure=self.measure)


def _count(x: Any, name: str) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or x < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {x!r}")
    return int(x)


def gbm_paths(S0: float, mu: float, sigma: float, n_steps: int, dt: float, n_paths: int, *,
              seed: Any = DEFAULT_SEED, antithetic: bool = False, measure: str = "P") -> GBMPaths:
    """Exact log-Euler GBM paths with explicit physical drift ``mu`` (no default).

    Returns ``GBMPaths`` with ``paths`` of shape (n_paths, n_steps + 1) (column 0 = S0) and
    ``times = dt * arange(n_steps + 1)``. ``antithetic=True`` pairs path i with path
    i + n_paths/2 (negated normals; n_paths must be even). ``diagnostics`` records the seed
    actually used (R3), ``seed_drawn``, the scheme and the antithetic flag.
    """
    S0 = _scalar(S0, "S0", lower=0.0, strict=True)
    mu = _scalar(mu, "mu (physical drift)")
    sigma = _scalar(sigma, "volatility sigma", lower=0.0)
    n_steps = _count(n_steps, "n_steps")
    dt = _scalar(dt, "dt", lower=0.0, strict=True)
    n_paths = _count(n_paths, "n_paths")
    measure = validate_measure(measure)
    if antithetic and n_paths % 2:
        raise ValueError(f"antithetic=True needs an even n_paths, got {n_paths}")
    rng, info = make_rng(seed)
    if antithetic:
        z = rng.standard_normal((n_paths // 2, n_steps))
        z = np.concatenate([z, -z], axis=0)
    else:
        z = rng.standard_normal((n_paths, n_steps))
    incr = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    logrel = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(incr, axis=1)], axis=1)
    paths = S0 * np.exp(logrel)
    times = dt * np.arange(n_steps + 1)
    paths.setflags(write=False)
    times.setflags(write=False)
    diagnostics = {"seed": info["seed"], "seed_drawn": info["seed_drawn"],
                   "scheme": "exact_log_euler", "antithetic": bool(antithetic),
                   "drift": "physical mu, explicit (E[S_t] = S0 exp(mu t))"}
    return GBMPaths(times, paths, mu, sigma, dt, measure, diagnostics)
