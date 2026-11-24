"""Seeded random-number generators for every stochastic dlab function (owner decision R3).

R3 (Phase 1 review, 2026-11-23): every stochastic function (``monte_carlo.price``,
``monte_carlo.asian_price``, ``merton.price_mc``, ``heston.price_mc`` and ``dlab.price`` for
those models) defaults to ``seed=DEFAULT_SEED`` (= 0), so results repeat by default.
``make_rng(seed)`` returns ``(generator, info)``; the pricer copies ``info`` into its diagnostics:

    seed passed              generator returned          info["seed"]           info["seed_drawn"]
    DEFAULT_SEED or int n    np.random.default_rng(n)    n (Python int)         False
    None (explicit)          np.random.default_rng(e)    e (fresh 128-bit int)  True
    np.random.Generator g    g itself (caller-owned)     "generator"            False

An explicit ``None`` draws OS entropy through ``np.random.SeedSequence()`` and records the integer,
so ``make_rng(info["seed"])`` replays the run exactly. A passed Generator is used as given and
advanced in place; its state is the caller's responsibility. Anything else raises ValueError:
bool (even though ``bool`` is an ``int`` subclass), negative integers, floats (even integral
ones), strings, 0-d arrays, ``SeedSequence``, ``RandomState`` and bare bit generators.

Sources: Phase 2 interface contract §0 (R3) and §3; AGENTS.md hard rules (randomness via
``seed=``, always reproducible); docs/conventions.md §5 (randomness); DESIGN.md principle 4.

Limitations: the stream for an integer seed is numpy's ``default_rng`` (PCG64 via SeedSequence),
so it is reproducible across platforms but can change if numpy changes its default bit generator.
Independent per-cell streams (e.g. for tests) come from ``dlab.tests._helpers.independent_seeds``.
"""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["DEFAULT_SEED", "make_rng"]

#: the seed every stochastic dlab function uses unless told otherwise (owner decision R3)
DEFAULT_SEED: int = 0


def make_rng(seed: Any = DEFAULT_SEED) -> tuple[np.random.Generator, dict[str, Any]]:
    """Return ``(generator, info)`` for ``seed`` per R3 (see the module docstring for the table).

    ``info = {"seed": <int actually used> | "generator", "seed_drawn": <True only for None>}``.
    Raises ValueError for anything that is not None, a non-negative int (incl. numpy integers)
    or a ``numpy.random.Generator``.
    """
    if isinstance(seed, np.random.Generator):
        return seed, {"seed": "generator", "seed_drawn": False}
    if seed is None:
        entropy = int(np.random.SeedSequence().entropy)
        return np.random.default_rng(entropy), {"seed": entropy, "seed_drawn": True}
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise ValueError(
            "seed must be None (fresh entropy, recorded), a non-negative int or a "
            f"numpy.random.Generator, got {seed!r} (type {type(seed).__name__})"
        )
    value = int(seed)
    if value < 0:
        raise ValueError(f"seed must be a non-negative int, got {value}")
    return np.random.default_rng(value), {"seed": value, "seed_drawn": False}
