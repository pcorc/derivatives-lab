"""The windowed exercise-boundary scan equals the full scan (review R3-F3; contract §7.4 overhead target).

To bring the capture cost under the contract's 25% of the American rollback time (the reviewer measured
+37% on the FDM 1601 x 8000 solve), the CRR / LR and FDM scans compare only the in-the-money nodes from
a small window next to the previous step's S* onward and fall back to the rest of the range when the
window holds no exercised node. That is exact by construction (the max / min over the exercised set is
always found); this test pins it by re-running each case with the window made wider than any grid
(``_SCAN_WINDOW`` = 10**9, i.e. the full in-the-money scan) and requiring the same curve, step by step.
The overhead itself is measured in scratch and reported (contract §7.4: "B6 verifies ... reported").
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import binomial, finite_difference as fdm
from dlab.tests._helpers import assert_close

CASES = [  # (S, K, T, r, sigma, q, right)
    (100.0, 100.0, 1.0, 0.05, 0.30, 0.0, "put"),
    (50.0, 100.0, 1.0, 0.05, 0.30, 0.0, "put"),          # spot inside the region (censored steps)
    (120.0, 100.0, 2.0, 0.08, 0.45, 0.03, "put"),
    (100.0, 100.0, 1.0, 0.02, 0.30, 0.05, "call"),
    (200.0, 100.0, 1.0, 0.03, 0.25, 0.08, "call"),        # spot inside the region
    (90.0, 100.0, 0.5, 0.01, 0.60, 0.12, "call"),
]


def _curves(price_fn, case, **kw):
    S, K, T, r, sigma, q, right = case
    res = price_fn(S, K, T, r, sigma, q, right, style="american", **kw)
    return res.price, res.diagnostics["exercise_boundary_curve"]["S_star"], res.diagnostics


def _same(a, b, label):
    fa, fb = np.isfinite(a), np.isfinite(b)
    assert np.array_equal(fa, fb), label
    if fa.any():
        assert_close(a[fa], b[fb], rtol=1e-15, label=label)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("method, steps", [("crr", 400), ("crr", 401), ("lr", 301)])
def test_lattice_window_equals_full_scan(case, method, steps, monkeypatch):
    px, s, d = _curves(binomial.price, case, steps=steps, method=method)
    monkeypatch.setattr(binomial, "_SCAN_WINDOW", 10**9)
    px_full, s_full, d_full = _curves(binomial.price, case, steps=steps, method=method)
    assert_close(px, px_full, rtol=1e-15)
    _same(s, s_full, f"{method} {steps} {case}")
    assert d.get("boundary_note") == d_full.get("boundary_note")


@pytest.mark.parametrize("case", CASES)
def test_fdm_window_equals_full_scan(case, monkeypatch):
    px, s, _ = _curves(fdm.price, case, n_space=401, n_time=400)
    monkeypatch.setattr(fdm, "_SCAN_WINDOW", 10**9)
    px_full, s_full, _ = _curves(fdm.price, case, n_space=401, n_time=400)
    assert_close(px, px_full, rtol=1e-15)
    _same(s, s_full, f"fdm {case}")
    assert np.isfinite(s).sum() > 300
