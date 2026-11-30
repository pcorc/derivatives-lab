"""Performance contract (contract §3.2 "call counts" row, §3.1 Rules): every residual evaluation calls the
model **once per slice** and ``implied_vol`` **once** on the concatenated prices; the harness's own
counters (``n_model_calls``, ``n_residual_evals``) equal a spy's counts. The spy wraps
``dlab.calibration.least_squares.implied_vol`` (monkeypatched) and a counting toy price model."""
from __future__ import annotations

import numpy as np
import pytest

import dlab.calibration.least_squares as ls
from dlab.calibration.least_squares import CalibrationProblem, ModelSpec, calibrate, identifiability
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration._oracle_b2 import TOY_BOUNDS, counting, toy_iv, toy_price
from dlab.tests.calibration.test_harness_merton import quotes_from

TAUS = (0.1, 0.25, 0.5, 1.0, 2.0)


@pytest.fixture
def spy(monkeypatch):
    counts = {"implied_vol": 0, "sizes": []}
    real = ls.implied_vol

    def wrapped(*args, **kw):
        counts["implied_vol"] += 1
        counts["sizes"].append(int(np.size(args[0])))
        return real(*args, **kw)

    monkeypatch.setattr(ls, "implied_vol", wrapped)
    return counts


def _problem(counter, kind="price", space="iv"):
    d = oc.design_merton_chg1(TAUS)
    iv = 0.2 - 0.1 * np.asarray(d.k)
    fn = ({"price_slice": counting(toy_price, counter, "model")} if kind == "price"
          else {"iv_slice": counting(toy_iv, counter, "model")})
    spec = ModelSpec(model_id="toy", param_names=("a", "b"), bounds=TOY_BOUNDS, **fn)
    return CalibrationProblem(quotes=quotes_from(d, iv), model=spec, space=space), d


def test_one_model_call_per_slice_and_one_inversion_per_evaluation(spy):
    counter = {}
    pr, d = _problem(counter)
    res = calibrate(pr, scope="joint", n_starts=2, seed=0)
    assert pr.quotes.n_slices == 5
    assert res.n_model_calls == counter["model"]
    assert res.n_model_calls == 5 * res.n_residual_evals
    assert spy["implied_vol"] == res.n_residual_evals
    assert set(spy["sizes"]) == {d.n}                           # always the concatenated quote vector
    assert sum(s.n_model_calls for s in res.starts) <= res.n_model_calls
    assert_close(res.x, [0.2, -0.1], rtol=1e-8)


def test_iv_slice_models_and_price_spaces_skip_the_inversion(spy):
    counter = {}
    pr, _ = _problem(counter, kind="iv")
    res = calibrate(pr, scope="joint", n_starts=1)
    assert spy["implied_vol"] == 0
    assert res.n_model_calls == counter["model"] == 5 * res.n_residual_evals
    counter2 = {}
    pr2, _ = _problem(counter2, kind="price", space="vega_scaled_price")
    res2 = calibrate(pr2, scope="joint", n_starts=1)
    # price spaces invert only once, for the reported model IVs at the solution
    assert spy["implied_vol"] == 1
    assert res2.n_model_calls == counter2["model"] == 5 * res2.n_residual_evals


def test_per_slice_scope_counts(spy):
    counter = {}
    pr, _ = _problem(counter)
    fits = calibrate(pr, n_starts=1)
    total = sum(r.n_model_calls for r in fits.results)
    assert total == counter["model"]
    assert spy["implied_vol"] == sum(r.n_residual_evals for r in fits.results)
    for r in fits.results:
        assert r.n_model_calls == r.n_residual_evals            # one slice each


def test_model_smile_and_identifiability_counts(spy):
    counter = {}
    pr, _ = _problem(counter)
    res = calibrate(pr, scope="joint", n_starts=1)
    before_m, before_iv = counter["model"], spy["implied_vol"]
    K = np.array([80.0, 95.0, 100.0, 105.0, 120.0])
    res.model_smile(K[:, None], np.array(TAUS)[None, :])
    assert counter["model"] - before_m == 5 and spy["implied_vol"] - before_iv == 1
    rep = identifiability(pr, {"a": 0.2, "b": -0.1})
    assert rep.diagnostics["n_model_calls"] == 5 * 4             # 2 parameters x central differences
