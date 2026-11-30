"""Heston fit performance (contract §5.2 row "performance"; FT5, CH1 performance contract).

* Exact (non-slow): every residual evaluation of a 5-slice × 8-strike Heston problem makes one
  ``heston.price_grid`` call per slice (calls and puts together) and one ``implied_vol`` call (monkeypatched
  spies on ``dlab.models.heston.price_grid`` and the harness's ``implied_vol``); the spy counts equal the
  harness's own ``n_model_calls`` / ``n_residual_evals``.
* Guard (``slow``, ``performance``): a 5 slices × 11 strikes joint fit from the model seed + 5 LHS starts
  finishes in < 30 s (measured 1.3–1.6 s per start idle, 2.1–3.0 s under concurrent builder load)."""
from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from dlab.calibration import least_squares as ls
from dlab.calibration.heston import fit_heston
from dlab.models import heston as heston_engine
from dlab.models.heston import FellerWarning
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_heston_fit_joint import FTG2_TRUTH, NEAR, heston_quotes, start_from


def test_one_price_grid_call_per_slice_and_one_inversion_per_evaluation(monkeypatch):
    calls = {"price_grid": 0, "implied_vol": 0, "rights": []}
    real_grid, real_iv = heston_engine.price_grid, ls.implied_vol

    def grid_spy(*a, **kw):
        calls["price_grid"] += 1
        calls["rights"].append(tuple(sorted(set(np.asarray(a[5]).tolist()))))
        return real_grid(*a, **kw)

    def iv_spy(*a, **kw):
        calls["implied_vol"] += 1
        return real_iv(*a, **kw)

    q = heston_quotes(oc.design_ftg2(), truth=oc.HESTON_FTG2_TRUTH)
    monkeypatch.setattr(heston_engine, "price_grid", grid_spy)
    monkeypatch.setattr(ls, "implied_vol", iv_spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FellerWarning)
        fit = fit_heston(q, x0=start_from(FTG2_TRUTH, NEAR), n_starts=0)
    res = fit.result
    assert q.n_slices == 5 and q.n == 40
    assert res.n_residual_evals > 0
    assert calls["price_grid"] == 5 * res.n_residual_evals == res.n_model_calls
    assert calls["implied_vol"] == res.n_residual_evals
    assert ("call", "put") in calls["rights"]          # both rights of a slice in one price_grid call


@pytest.mark.slow
@pytest.mark.performance
def test_five_slice_joint_fit_from_six_starts_under_thirty_seconds():
    q = heston_quotes(oc.design_heston())
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FellerWarning)
        fit = fit_heston(q, n_starts=5, seed=0)
    elapsed = time.perf_counter() - t0
    assert len(fit.result.starts) == 6
    assert elapsed < 30.0, f"5 x 11 Heston joint fit from 6 starts took {elapsed:.1f} s"
