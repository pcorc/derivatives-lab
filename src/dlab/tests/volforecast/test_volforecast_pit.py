"""Point in time of the real volforecast forecasters through the rolling-origin engine (Phase 6 contract §5.4 row
``test_volforecast_pit.py``, §0.5 PIT rule (6), VF7; owned by B5, part of gate G5).

``GarchForecaster`` (QMLE refits on the window it receives), ``EWMAForecaster`` (λ 0.94) and ``ParamForecaster``
(the true parameters), run together through ``evaluation.rolling_origin`` on a seeded GARCH(1,1) sample
(1e-6, .08, .90) simulated by the G0-garch oracle. Two cases run every check: the contract case (n 1500, W 500,
``refit_every`` 50; marked ``slow``: 1.3–3 s per engine pass measured, five passes) and a reduced non-slow case
(n 700, W 300, ``refit_every`` 50; 0.4–1 s per pass).

(a) **future perturbation**: replacing the returns after t₀ (a refit origin, the origin just before a refit, and
    one between refits) leaves every forecast (per-session path and total) with origin ≤ t₀ unchanged
    (atol 1e-15, rtol 0); later forecasts move (non-vacuity), and the refit schedule is unchanged;
(b) **append**: extending the sample leaves every earlier origin's forecasts unchanged;
(c) **refit ordinals** 0, 50, 100, … anchored to the first origin (the engine's ``refit_log`` and the
    ``GarchForecaster``'s own ``refit_log``), unchanged by appending; between refits the GARCH parameters are
    stale (every forecast of a block carries the parameters of the block's refit), the forecast equals the
    oracle's filter-and-forecast at those parameters on the window (``_p6_oracle.garch.forecast_from_returns``,
    rtol 1e-12), and the refit parameters equal ``garch.fit`` on the refit window (wiring, rtol 1e-15);
(d) a transparent **spy** confirms that every window ends at its origin (last window date = origin date, last
    return = r_t, window [t − W + 1, t]) and that every returned forecast's origin is that session date;
(e) a ``ReturnSeries(measure="Q")`` input makes each forecaster raise ValueError naming ``returns`` (VF7, VF14).

Golden sources: oracle-simulated data (``_p6_oracle.garch.simulate``), the oracle GARCH filter / forecast and
in-test comparisons between runs; ``garch.fit`` only as a labelled wiring reference.

Sources: Phase 6 interface contract §0.3 VF3, VF7, VF12, VF14, §0.5 (PIT rules (1)–(6)), §5.4, §6.1, §6.3,
§13.4 (GARCH rolling evaluations use a refit cadence); plan §5.3 (point in time).
"""
from __future__ import annotations

import functools
import warnings
from typing import Any

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import garch as OG
from dlab.volforecast import evaluation as E
from dlab.volforecast import ewma as EW
from dlab.volforecast import garch as G

TRUE = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
SPEC = G.GarchSpec()
GID, EID, PID = SPEC.model_id, EW.MODEL_ID, "param"            # "garch11-normal", "ewma", "param"
MODELS = (GID, EID, PID)
H = 5

# case -> sample size n, window W, refit cadence k, appended sessions, data seed, t0 as origin ordinals
# (offsets from the first origin W - 1: at a refit, just before one, between refits)
CASES = {
    "reduced": {"n": 700, "W": 300, "k": 50, "ext": 60, "seed": (2026, 601), "t0": (100, 199, 273)},
    "contract": {"n": 1500, "W": 500, "k": 50, "ext": 100, "seed": (2026, 600), "t0": (250, 399, 617)},
}
CASE_PARAMS = [pytest.param("reduced"), pytest.param("contract", marks=pytest.mark.slow)]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _dates(n: int) -> np.ndarray:
    return np.busday_offset("2019-01-02", np.arange(n), roll="forward").astype("datetime64[D]")


@functools.lru_cache(maxsize=None)
def _sample(case: str) -> np.ndarray:
    """n + n_append oracle-simulated GARCH(1,1) returns (read-only); the base run uses the first n."""
    c = CASES[case]
    r = OG.simulate(1e-6, (0.08,), (), (0.90,), c["n"] + c["ext"], rng=np.random.default_rng(list(c["seed"])))[0]
    r = np.array(r, dtype=float)
    r.setflags(write=False)
    return r


class _Spy:
    """A transparent pass-through ``Forecaster``: records the window it receives and the result it returns."""

    def __init__(self, inner: Any):
        self.inner = inner
        self.forecaster_id = inner.forecaster_id
        self.calls: list[dict[str, Any]] = []

    def forecast(self, window, horizon: int, *, refit: bool):
        fr = self.inner.forecast(window, horizon, refit=refit)
        self.calls.append({"origin_index": window.origin_index, "start_index": window.start_index, "n": window.n,
                           "last_date": window.dates[-1], "last_return": float(window.returns[-1]),
                           "refit": bool(refit), "origin": fr.origin, "params": dict(fr.params)})
        return fr


def _forecasters() -> dict[str, Any]:
    return {GID: G.GarchForecaster(SPEC), EID: EW.EWMAForecaster(),
            PID: G.ParamForecaster(SPEC, TRUE, forecaster_id=PID)}


def _run(case: str, r: np.ndarray, *, spy: bool = False):
    c = CASES[case]
    fs = _forecasters()
    run_with = {k: _Spy(f) for k, f in fs.items()} if spy else fs
    rf = E.rolling_origin(run_with, returns=ReturnSeries(_dates(r.size), r), horizon=H,
                          window=c["W"], refit_every=c["k"])
    return rf, fs, run_with


@functools.lru_cache(maxsize=None)
def _base(case: str):
    """The base run (spied) on the first n observations, cached per case."""
    return _run(case, _sample(case)[: CASES[case]["n"]], spy=True)


# --------------------------------------------------------------------------------------------- #
# (a) future perturbation
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("which", [0, 1, 2], ids=["at_refit", "before_refit", "between_refits"])
@pytest.mark.parametrize("case", CASE_PARAMS)
def test_future_perturbation_leaves_earlier_origins_unchanged(case, which):
    c = CASES[case]
    n, W = c["n"], c["W"]
    t0 = W - 1 + c["t0"][which]
    base, _, _ = _base(case)
    r2 = np.array(_sample(case)[:n], dtype=float)
    noise = OG.simulate(1e-6, (0.08,), (), (0.90,), n - t0 - 1, rng=np.random.default_rng([2026, 602, which]))[0]
    r2[t0 + 1:] = 1.5 * noise                                        # a different, more volatile future
    pert, fs, _ = _run(case, r2)
    assert np.array_equal(pert.origins, base.origins)
    assert pert.refit_log == base.refit_log
    keep = base.origins <= t0
    assert keep.any() and (~keep).any()
    for m in MODELS:
        for fld in ("variance", "total"):
            assert_close(getattr(pert, fld)[m][keep], getattr(base, fld)[m][keep], atol=1e-15, rtol=0.0,
                         label=f"{case} t0 {t0}: {m} {fld} with origin <= t0")
        # non-vacuity: the forecasts after t0 do see the new data
        assert not np.allclose(pert.variance[m][~keep], base.variance[m][~keep], rtol=1e-6, atol=0.0), m
    # the GARCH refits up to t0 are the same refits (same origins), all converged
    done = [e["origin_index"] for e in fs[GID].refit_log if e["origin_index"] <= t0]
    assert done == [e["origin_index"] for e in _base(case)[1][GID].refit_log if e["origin_index"] <= t0]


# --------------------------------------------------------------------------------------------- #
# (b) append
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASE_PARAMS)
def test_append_leaves_earlier_origins_unchanged(case):
    c = CASES[case]
    base, _, _ = _base(case)
    ext, fs, _ = _run(case, _sample(case))                      # n + n_append observations
    m = base.origins.size
    assert ext.origins.size == m + c["ext"]
    assert np.array_equal(ext.origins[:m], base.origins)
    assert np.array_equal(ext.origin_dates[:m], base.origin_dates)
    for mod in MODELS:
        for fld in ("variance", "total"):
            assert_close(getattr(ext, fld)[mod][:m], getattr(base, fld)[mod], atol=1e-15, rtol=0.0,
                         label=f"{case}: {mod} {fld}")
        # (c) the refit ordinals are unchanged by appending
        assert ext.refit_log[mod][:len(base.refit_log[mod])] == base.refit_log[mod]
    bg = [e["origin_index"] for e in _base(case)[1][GID].refit_log]
    assert [e["origin_index"] for e in fs[GID].refit_log][:len(bg)] == bg


# --------------------------------------------------------------------------------------------- #
# (c) refit ordinals, stale parameters
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASE_PARAMS)
def test_refit_ordinals_are_anchored_to_the_first_origin(case):
    c = CASES[case]
    base, fs, spies = _base(case)
    m = base.origins.size
    expected = tuple(range(0, m, c["k"]))
    assert base.origins[0] == c["W"] - 1
    for mod in MODELS:
        assert base.refit_log[mod] == expected, mod
        assert tuple(i for i, call in enumerate(spies[mod].calls) if call["refit"]) == expected
    g = fs[GID]
    assert [e["origin_index"] for e in g.refit_log] == [int(base.origins[i]) for i in expected]
    assert all(e["converged"] for e in g.refit_log) and g.refit_failures == []
    assert g.params_origin == base.origin_dates[expected[-1]]
    assert base.point_in_time is True
    assert base.diagnostics["point_in_time_by_model"] == {GID: True, EID: True, PID: True}
    # ParamForecaster shares the GARCH model_id (its label names the model, not the parameter source)
    assert base.measures["variance"] == ("P-forecast:garch11-normal", "P-forecast:ewma",
                                         "P-forecast:garch11-normal")


@pytest.mark.parametrize("case", CASE_PARAMS)
def test_garch_parameters_are_stale_between_refits_and_forecast_like_the_oracle(case):
    c = CASES[case]
    k, W = c["k"], c["W"]
    base, _, spies = _base(case)
    r = _sample(case)[: c["n"]]
    calls = spies[GID].calls
    m = len(calls)
    names = SPEC.param_names
    vec = np.array([[call["params"][nm] for nm in names] for call in calls])
    block_start = (np.arange(m) // k) * k
    assert_close(vec, vec[block_start], rtol=1e-15, label=f"{case}: parameters stale between refits")
    refits = vec[::k]
    for j in range(1, refits.shape[0]):                               # every refit moves the parameters
        assert not np.allclose(refits[j], refits[j - 1], rtol=1e-9, atol=0.0), f"refit {j}"
    for i in sorted({0, 1, k - 1, k, k + 7, 3 * k + 11, m - 1}):
        t = int(base.origins[i])
        win = r[t - W + 1: t + 1]
        oracle = OG.forecast_from_returns(win, calls[i]["params"], H)
        assert_close(base.variance[GID][i], oracle["variance"], rtol=1e-12, label=f"{case} GARCH path {i}")
        assert_close(base.total[GID][i], oracle["total_variance"], rtol=1e-12, label=f"{case} GARCH total {i}")
        true = OG.forecast_from_returns(win, TRUE, H)
        assert_close(base.variance[PID][i], true["variance"], rtol=1e-12, label=f"{case} ParamForecaster {i}")
        e = OG.ewma_loop(win, 0.94, include_next=True)[-1]
        assert_close(base.variance[EID][i], np.full(H, e), rtol=1e-12, label=f"{case} EWMA {i}")
    for call in spies[PID].calls:
        assert_close([call["params"][nm] for nm in names], [TRUE[nm] for nm in names], rtol=1e-15)


def test_wiring_refit_parameters_are_garch_fit_on_the_refit_window():
    """Wiring (paired with the oracle forecast check above and B4's QMLE oracle tests): the parameters of the
    refit at ordinal k are ``garch.fit`` on that window."""
    c = CASES["reduced"]
    k, W = c["k"], c["W"]
    base, _, spies = _base("reduced")
    t = int(base.origins[k])
    ref = G.fit(_sample("reduced")[t - W + 1: t + 1], SPEC).params
    got = spies[GID].calls[k]["params"]
    assert_close([got[nm] for nm in SPEC.param_names], [ref[nm] for nm in SPEC.param_names], rtol=1e-15,
                 label="refit parameters")


# --------------------------------------------------------------------------------------------- #
# (d) spy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", CASE_PARAMS)
def test_every_window_ends_at_its_origin(case):
    c = CASES[case]
    W = c["W"]
    base, _, spies = _base(case)
    r = _sample(case)[: c["n"]]
    dates = _dates(c["n"])
    for mod in MODELS:
        calls = spies[mod].calls
        assert len(calls) == base.origins.size
        for call, t, d in zip(calls, base.origins.tolist(), base.origin_dates):
            assert call["origin_index"] == t and call["last_date"] == d == dates[t] and call["origin"] == d
            assert call["start_index"] == t - W + 1 and call["n"] == W
            assert_close(call["last_return"], r[t], rtol=1e-15, label=f"{mod}: r_t at origin {t}")


# --------------------------------------------------------------------------------------------- #
# (e) a Q-labelled series
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("mod", MODELS)
def test_a_q_labelled_series_makes_each_forecaster_raise_naming_returns(mod):
    c = CASES["reduced"]
    r = _sample("reduced")[: c["n"]]
    f = _forecasters()[mod]
    with pytest.raises(ValueError, match="returns") as ei:
        E.rolling_origin({mod: f}, returns=ReturnSeries(_dates(r.size), r, measure="Q"), horizon=H, window=c["W"],
                         refit_every=c["k"])
    assert any("origin index 299" in note for note in getattr(ei.value, "__notes__", []))
    with pytest.raises(ValueError, match="returns"):                 # the look-ahead path refuses it too
        E.rolling_origin({mod: _forecasters()[mod]}, returns=ReturnSeries(_dates(r.size), r, measure="Q"),
                         horizon=H, window=c["W"], refit_every=c["k"], lookahead="full_sample")
