"""Performance of dlab.exposure.aggregation (Phase 3 contract §2, binding target).

``aggregate`` on 1e5 positions in < 1 s best-of-3, with DEFAULT_LEVELS plus one 4-key level
("fund_id", "underlying_id", "structure_id", "position_id"), 500 underlyings, 5 funds and 2e4
structures, order-2 Greeks, net and gross. The timed region excludes ``Book.from_arrays`` and the
Greek computation, and every repetition uses a freshly built Book (no warm group-code cache), so
the bound is the cold-cache time. ``exposure()`` end to end on 1e5 European BS positions is
measured and printed (``-s``), not asserted.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

# Wall-clock guards: deselected in CI (shared runners are 2-5x slower); run locally with -m performance.
pytestmark = pytest.mark.performance

from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.aggregation import DEFAULT_LEVELS, aggregate, exposure
from dlab.exposure.book import Book
from dlab.greeks import bsm

N_POS = 100_000
T_FRI = "2026-11-20T21:00:00Z"


def _inputs(seed=1):
    rng = np.random.default_rng(seed)
    n = N_POS
    cols = dict(
        position_id=np.array([f"P{i:06d}" for i in range(n)]),
        instrument_id=np.array([f"I{i:06d}" for i in range(n)]),
        underlying_id=np.array([f"U{i:03d}" for i in rng.integers(0, 500, n)]),
        fund_id=np.array([f"F{i}" for i in rng.integers(0, 5, n)]),
        structure_id=np.array([f"S{i:05d}" for i in rng.integers(0, 20_000, n)]),
        quantity=rng.integers(-50, 51, n).astype(float),
        right=np.where(rng.random(n) < 0.5, "call", "put"),
    )
    # one spot per underlying (aggregate refuses two spots for one underlying_id, R3-EXP-07)
    und_spot = rng.uniform(50.0, 150.0, 500)
    S = und_spot[np.char.lstrip(cols["underlying_id"], "U").astype(np.int64)]
    K = S * np.exp(rng.uniform(-0.3, 0.3, n))
    T = rng.uniform(0.02, 2.0, n)
    sig = rng.uniform(0.1, 0.5, n)
    cols.update(strike=K, expiry=T)
    return cols, S, sig


def _book(cols):
    return Book.from_arrays(as_of=T_FRI, **cols)


def test_aggregate_1e5_positions_under_one_second():
    cols, S, sig = _inputs()
    t0 = time.perf_counter()
    book = _book(cols)
    t_book = time.perf_counter() - t0
    t0 = time.perf_counter()
    g = bsm.greeks(S, book.strike, book.expiry, 0.03, sig, 0.01, book.right, order=2)
    t_greeks = time.perf_counter() - t0
    levels = dict(DEFAULT_LEVELS)
    levels["fund_underlying_structure_position"] = ("fund_id", "underlying_id", "structure_id",
                                                    "position_id")
    best = np.inf
    for _ in range(3):
        fresh = _book(cols)                                   # cold group-code cache
        t0 = time.perf_counter()
        ex = aggregate(fresh, g, spot=S, measure="Q", levels=levels)
        best = min(best, time.perf_counter() - t0)
    print(f"\n[perf] Book.from_arrays 1e5: {t_book:.3f} s; bsm order 2 1e5: {t_greeks:.3f} s; "
          f"aggregate 1e5 (7 levels, cold cache) best of 3: {best:.3f} s")
    t = ex.table("fund_underlying_structure_position")
    assert t.labels.shape == (N_POS, 4) and ex.table("fund").labels.shape == (5, 1)
    assert ex.table("underlying").labels.shape[0] == 500
    assert best < 1.0, f"aggregate on 1e5 positions took {best:.3f} s (target < 1 s)"


def test_report_exposure_end_to_end_1e5():
    cols, S_row, sig = _inputs(seed=2)
    und = np.unique(cols["underlying_id"])
    rng = np.random.default_rng(4)
    spot = dict(zip(und.tolist(), rng.uniform(50.0, 150.0, und.size).tolist()))
    S = np.array([spot[u] for u in cols["underlying_id"].tolist()])
    cols["strike"] = S * np.exp(rng.uniform(-0.3, 0.3, N_POS))
    book = _book(cols)
    snap = MarketSnapshot(T_FRI, spot, 0.03, div_yield={u: 0.01 for u in spot},
                          implied_vol=dict(zip(cols["instrument_id"].tolist(), sig.tolist())))
    t0 = time.perf_counter()
    ex = exposure(book, snap)
    dt = time.perf_counter() - t0
    print(f"\n[perf] exposure() end to end on 1e5 European BS positions (order 2, DEFAULT_LEVELS):"
          f" {dt:.3f} s")
    assert ex.diagnostics["n_engine_error"] == 0
    assert np.isfinite(ex.table("book").display_net["delta_dollars"][0])
