"""Synthetic option chains priced by any K-vectorized model pricer (Phase 7, contract CH12; tag [M]).

Purpose
    Known-truth inputs for calibration tests and notebooks: ``model_chain`` builds an
    ``OptionChainSnapshot`` whose mids are a caller-supplied model's present-value prices (Heston,
    Merton, SABR, a smile, ...), with quotes and optional noise exactly as ``data.synthetic.bs_chain``
    (plan §3: "later generators live with their modules"). The forward is left unset, so a put-call
    parity fit must recover it (``snapshot.parity_forward()`` or ``vol.surface.build_surface``).

Equations
    mid = pricer(K, tau, right) per expiry and right [+ optional N(0, noise²) price noise, floored at 0];
    half-spread h = max(rel_spread·mid, min_spread)/2; bid = max(mid − h, 0), ask = mid + h. Rows are
    ordered by (tau, K, right = call then put); the noise draws follow the row order (one
    ``standard_normal(n_rows)`` call, as ``bs_chain``).

Units
    S, K, prices in currency per unit of underlying (present value); tau in ACT/365F years; r, q
    continuous decimals (recorded on the snapshot; the pricer owns its own discounting).

Measures
    The chain is a ``"traded"``-schema object (``OptionChainSnapshot.MEASURE``) built from model prices;
    the pricer's measure (normally Q) is the caller's responsibility.

Randomness (owner decision R3)
    ``seed`` defaults to ``DEFAULT_SEED`` (0); ``seed=None`` draws fresh entropy, recorded in
    ``snapshot.diagnostics["seed"]`` so ``model_chain(..., seed=snap.diagnostics["seed"])`` replays the
    chain; a Generator is used as given (recorded as "generator"). Random numbers are drawn only when
    ``noise > 0``.

Limitations
    * The pricer must be vectorized over K (one call per expiry and right; a 1-D strike array in, one
      price per strike out). A non-finite price raises; a negative price below −1e-8·S raises (a pricer
      error); a negative round-off price (≥ −1e-8·S, e.g. a worthless Heston wing, ERRATA HP-33) is
      floored at 0 and counted in ``diagnostics["n_floored"]``.
    * Flat r and q per chain (scalars); European style only; noise is additive Gaussian in price units,
      floored at 0 (cheap wings are biased upward when the noise is comparable to their price).

Sources: Phase 7 interface contract §0.3 CH12, §3.1 (``model_chain``); IMPLEMENTATION_PLAN §3 (synthetic
generators live with their modules); ``dlab.data.synthetic.bs_chain`` (Phase 2 contract §8, the quote and
noise rules reproduced here); docs/conventions.md §7; ERRATA HP-33 (round-off negative model prices).
"""
from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from .._util.rng import DEFAULT_SEED, make_rng
from ..core.daycount import to_utc_instant
from ..data.schemas import OptionChainSnapshot
from ..data.synthetic import SYNTHETIC_ASOF

__all__ = ["model_chain"]

_NEG_ROUNDOFF = 1e-8                       # relative to S: below -this*S a negative price is an error


def _scalar(x: Any, name: str, *, lower: float | None = None, strict: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lower is not None and (v <= lower if strict else v < lower):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {lower}, got {v!r}")
    return v


def _positive_vector(x: Any, name: str) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == bool or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be numeric, got dtype {a.dtype}")
    a = np.atleast_1d(a.astype(float))
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty scalar or 1-D array, got shape {a.shape}")
    if not np.all(np.isfinite(a)) or np.any(a <= 0.0):
        raise ValueError(f"{name} must be finite and > 0")
    return a


def _strike_sets(strikes: Any, n_tau: int) -> list[np.ndarray]:
    """One 1-D strike array shared by every expiry, or a list / tuple with one array per expiry."""
    per_expiry = (isinstance(strikes, (list, tuple)) and len(strikes) == n_tau and len(strikes) > 0
                  and all(np.ndim(s) >= 1 for s in strikes))
    sets = list(strikes) if per_expiry else [strikes] * n_tau
    out = []
    for j, s in enumerate(sets):
        k = _positive_vector(s, f"strikes (expiry {j})")
        if np.unique(k).size != k.size:
            raise ValueError(f"strikes must be unique within an expiry (expiry {j})")
        out.append(np.sort(k))
    return out


def model_chain(pricer: Callable[[np.ndarray, float, str], Any], *, S, r, q, taus, strikes, rel_spread=0.02,
                min_spread=0.0, noise=0.0, seed=DEFAULT_SEED, asof=SYNTHETIC_ASOF, underlying="SYN",
                multiplier=100.0) -> OptionChainSnapshot:
    """European call + put quotes priced by ``pricer(K, tau, right)`` at every (tau, K) (CH12).

    ``pricer``: K-vectorized present-value pricer, called once per expiry and right with the sorted
    strike array of that expiry (a float64 copy), the expiry (Python float) and "call" / "put";
    returns one price per strike. ``taus`` in any order (unique, > 0); ``strikes``: one 1-D array shared
    by every expiry or a list with one array per expiry in the order of ``taus``. ``rel_spread`` in
    [0, 2), ``min_spread`` ≥ 0, ``noise`` ≥ 0 (sd of additive Gaussian price noise) exactly as
    ``data.synthetic.bs_chain``. F is left unset; ``diagnostics`` records the seed per R3 (``seed``,
    ``seed_drawn``, ``noise``, ``random_draws``) and ``n_floored``. Raises ValueError for invalid input
    (naming the argument) and for a non-finite or materially negative price (naming pricer)."""
    if not callable(pricer):
        raise ValueError(f"pricer must be callable pricer(K, tau, right), got {type(pricer).__name__}")
    S = _scalar(S, "S", lower=0.0, strict=True)
    r = _scalar(r, "r")
    q = _scalar(q, "q")
    rel_spread = _scalar(rel_spread, "rel_spread", lower=0.0)
    if rel_spread >= 2.0:
        raise ValueError(f"rel_spread must be < 2 (a full spread of 2 x mid puts the bid at 0), got {rel_spread!r}")
    min_spread = _scalar(min_spread, "min_spread", lower=0.0)
    noise = _scalar(noise, "noise", lower=0.0)
    multiplier = _scalar(multiplier, "multiplier", lower=0.0, strict=True)
    if not isinstance(underlying, str) or not underlying:
        raise ValueError(f"underlying must be a non-empty string, got {underlying!r}")
    asof = to_utc_instant(asof, "asof")
    rng, info = make_rng(seed)
    t = _positive_vector(taus, "taus")
    if np.unique(t).size != t.size:
        raise ValueError("taus must be unique expiries (years)")
    ks = _strike_sets(strikes, t.size)
    order = np.argsort(t, kind="stable")
    t = t[order]
    ks = [ks[j] for j in order]

    tau_rows = np.concatenate([np.full(2 * k.size, tj) for tj, k in zip(t, ks)])
    K_rows = np.concatenate([np.repeat(k, 2) for k in ks])
    right_rows = np.array(["call", "put"] * (K_rows.size // 2), dtype="<U4")

    mid = np.empty(K_rows.size)
    start = 0
    for tj, k in zip(t, ks):
        m = k.size
        for leg, right in enumerate(("call", "put")):
            px = np.asarray(pricer(k.copy(), float(tj), right), dtype=float)
            if px.ndim > 1 or (px.size != m and not (px.ndim == 0 and m == 1)):
                raise ValueError(f"pricer must return one price per strike ({m}) at tau {float(tj)!r}, "
                                 f"got shape {px.shape}")
            px = np.broadcast_to(px.reshape(-1), (m,))
            if not np.all(np.isfinite(px)):
                raise ValueError(f"pricer returned a non-finite {right} price at tau {float(tj)!r}")
            if np.any(px < -_NEG_ROUNDOFF * S):
                raise ValueError(f"pricer returned a negative {right} price at tau {float(tj)!r} "
                                 f"(min {float(px.min())!r}, beyond round-off)")
            mid[start + leg:start + 2 * m:2] = px
        start += 2 * m
    n_floored = int(np.sum(mid < 0.0))
    mid = np.maximum(mid, 0.0)
    if noise > 0.0:
        mid = np.maximum(mid + noise * rng.standard_normal(mid.size), 0.0)
    half = 0.5 * np.maximum(rel_spread * mid, min_spread)
    bid = np.maximum(mid - half, 0.0)
    ask = mid + half
    diagnostics = {"source": "dlab.calibration.synthetic.model_chain",
                   "pricer": getattr(pricer, "__qualname__", type(pricer).__name__),
                   "seed": info["seed"], "seed_drawn": info["seed_drawn"], "noise": noise,
                   "random_draws": bool(noise > 0.0), "n_floored": n_floored}
    return OptionChainSnapshot(asof, underlying, S, tau_rows, K_rows, right_rows, bid, ask, r=r, q=q, mid=mid,
                               multiplier=multiplier, style="european", diagnostics=diagnostics)
