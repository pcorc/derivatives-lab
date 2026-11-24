"""Tests for dlab._util.rng — owner decision R3 (default Monte Carlo seed).

R3: every stochastic function defaults to ``seed=DEFAULT_SEED`` (= 0) so results repeat by
default; an explicit ``seed=None`` draws fresh OS entropy and records it so the run can be
replayed; a ``numpy.random.Generator`` is used as given (caller-owned state). ``make_rng(seed)``
returns ``(Generator, info)`` with
``info = {"seed": <int used> | "generator", "seed_drawn": bool}``.
Anything else (bool, negative int, float, string, SeedSequence, RandomState, 0-d array) raises
ValueError.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from dlab._util import rng as rng_mod
from dlab._util.rng import DEFAULT_SEED, make_rng
from dlab.tests._helpers import assert_close


def _draws(g: np.random.Generator) -> np.ndarray:
    return g.standard_normal(16)


def test_default_seed_is_zero_and_is_the_default_argument():
    assert DEFAULT_SEED == 0 and type(DEFAULT_SEED) is int
    assert inspect.signature(make_rng).parameters["seed"].default == DEFAULT_SEED


def test_default_repeats_and_equals_default_rng_zero():
    g1, info1 = make_rng()
    g2, info2 = make_rng(DEFAULT_SEED)
    ref = np.random.default_rng(0)                   # independent reference: numpy's own seeding
    a, b, c = _draws(g1), _draws(g2), _draws(ref)
    assert_close(a, c, atol=1e-15, label="make_rng() == default_rng(0)")
    assert_close(b, c, atol=1e-15, label="make_rng(0) == default_rng(0)")
    assert info1 == info2 == {"seed": 0, "seed_drawn": False}


@pytest.mark.parametrize("seed", [1, 12345, 2**63, np.int64(7), np.uint32(9), np.int8(3),
                                  np.uint64(2**63)])
def test_int_seeds_including_numpy_ints(seed):
    g, info = make_rng(seed)
    assert isinstance(g, np.random.Generator)
    assert info == {"seed": int(seed), "seed_drawn": False} and type(info["seed"]) is int
    assert_close(_draws(g), _draws(np.random.default_rng(int(seed))), atol=1e-15,
                 label=f"seed={seed!r}")


def test_different_seeds_give_different_streams():
    a, _ = make_rng(1)
    b, _ = make_rng(2)
    assert not np.allclose(_draws(a), _draws(b))


def test_generator_is_used_as_given():
    g = np.random.default_rng(42)
    out, info = make_rng(g)
    assert out is g                                  # caller-owned state, advanced in place
    assert info == {"seed": "generator", "seed_drawn": False}
    ref = np.random.default_rng(42)
    assert_close(_draws(out), _draws(ref), atol=1e-15, label="same stream")
    other = np.random.Generator(np.random.Philox(3))  # any bit generator is accepted
    assert make_rng(other)[0] is other


def test_none_draws_entropy_and_records_it_for_replay():
    g, info = make_rng(None)
    assert info["seed_drawn"] is True
    seed = info["seed"]
    assert type(seed) is int and seed >= 0
    first = _draws(g)
    replay, rinfo = make_rng(seed)                   # the recorded int reproduces the run
    assert rinfo == {"seed": seed, "seed_drawn": False}
    assert_close(_draws(replay), first, atol=1e-15, label="replay from the recorded entropy")
    g2, info2 = make_rng(None)
    assert info2["seed"] != seed                     # fresh entropy each call (128-bit)
    assert not np.allclose(_draws(g2), first)


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), -1, np.int64(-5), 1.0, 0.0,
                                 np.float64(3.0), "0", "seed", b"1", [0], (1,), np.array(1),
                                 np.array([1, 2]), np.random.SeedSequence(1),
                                 np.random.RandomState(1), np.random.PCG64(1), 1 + 0j, object()])
def test_everything_else_rejected(bad):
    with pytest.raises(ValueError, match="seed"):
        make_rng(bad)


def test_module_exports():
    assert set(rng_mod.__all__) == {"DEFAULT_SEED", "make_rng"}
