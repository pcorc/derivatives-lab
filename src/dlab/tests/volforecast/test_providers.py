"""P-forecast providers of ``dlab.volforecast.providers`` (Phase 6 contract §6.2, §6.3 providers; VF12).

Rows covered (contract §6.3 "providers"):

* ``ConstantVarianceProvider`` returns n·v for every n (through ``base.expected_total_variance``), origin = asof,
  label ``P-forecast:<provider_id>``; a frozen value type (eq by value).
* ``ArrayProvider`` round trip for both kinds (``"per_session"`` paths and ``"total"`` cumulative totals), the
  latest row <= asof as origin (VF12), a stale row (asof after the last row) bridged by the VF12 gap rule
  (TV = total_at(g + n) − total_at(g)), a gap above ``max_stale_sessions`` raising naming ``asof``, and the input
  policy.
* ``ModelProvider`` anchor rule with a stub forecaster (``_oracle_b5.TrailingForecaster``: a stale parameter
  theta = mean(r²) fitted at refits): at asof index t the anchor is a = W − 1 + ⌊(t − W + 1)/k⌋·k and the forecast
  equals the parameter fitted on [a − W + 1, a] applied to the window ending at t (``trailing_reference``), at an
  anchor (t = a) and between anchors (t = a + 7); call-order invariance (forward / reversed / shuffled asof
  sequences identical); future perturbation and append (PIT rule (6)); a non-converged anchor fit falls back to
  the previous anchor's fit (NaN + ``no_converged_fit`` when none); a 21:00Z-stamped ``ReturnSeries``: the
  forecast at asof d uses d's return; an intraday asof raises; ``lookahead="full_sample"`` is labelled and never
  point in time.
* ``ModelProvider`` with the real ``garch.GarchForecaster`` (GARCH(1,1), W 500, k 20; gate G4, part of G5): at
  asof index t the forecast equals ``garch.forecast_with_params(returns[t − W + 1 .. t], spec,
  garch.fit(returns[a − W + 1 .. a]).params, n)`` at an anchor (t = a) and between anchors (t = a + 7), rtol 1e-14
  (a wiring reference, paired with the G0-garch oracle's filter-and-forecast at the same parameters, rtol 1e-12);
  a 21:00Z-stamped series uses d's return at asof d; call-order invariance (forward / reversed / shuffled);
  future perturbation and append (atol 1e-15).

Golden sources: hand arithmetic and ``numpy.busday_count`` in-test; ``_oracle_b5.trailing_reference`` (the anchor
/ window selection written out by hand); ``_p6_oracle.garch`` (simulated data, ``forecast_from_returns``).

Sources: Phase 6 interface contract §0.3 VF7, VF12, §0.5 (PIT rules), §6.2, §6.3; SPEC_heston_pq_box_rates §5,
§6 A7 (PForecastProvider); catalog HP.C11; ERRATA HP-21.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import garch as OG
from dlab.tests.volforecast._oracle_b5 import TrailingForecaster, garch_returns, trailing_reference
from dlab.volforecast import garch as G
from dlab.volforecast import providers as P
from dlab.volforecast.base import PForecastProvider, expected_total_variance

D = np.datetime64


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _sessions(start: str, end: str, holidays=()) -> int:
    """Close-to-close sessions in (start, end] by numpy.busday_count (in-test reference)."""
    one = np.timedelta64(1, "D")
    return int(np.busday_count(D(start, "D") + one, D(end, "D") + one, holidays=[D(h, "D") for h in holidays]))


# --------------------------------------------------------------------------------------------- #
# ConstantVarianceProvider
# --------------------------------------------------------------------------------------------- #
def test_constant_provider_returns_n_times_v():
    v = 0.18 ** 2 / 252.0
    prov = P.ConstantVarianceProvider(var_per_session=v)
    assert isinstance(prov, PForecastProvider) and prov.provider_id == "constant"
    for asof, expiry, hol in (("2026-11-24", "2026-12-24", ("2026-11-26",)), ("2026-11-20", "2026-11-23", ()),
                              ("2026-11-24", "2027-11-24", ())):
        tv, n = expected_total_variance(prov, asof, expiry, holidays=hol)
        assert n == _sessions(asof, expiry, hol)
        assert_close(tv, n * v, rtol=1e-13, label=f"{asof} -> {expiry}")
    fr = prov.forecast("2026-11-24", 5)
    assert fr.origin == D("2026-11-24") and fr.measure == "P-forecast:constant" and fr.horizon == 5
    assert_close(fr.variance, np.full(5, v), rtol=1e-15)
    assert fr.point_in_time is True and fr.method == "provider"
    assert_close(expected_total_variance(prov, "2026-11-24", "2026-11-24")[0], 0.0, atol=1e-300)


def test_constant_provider_is_a_frozen_value_type():
    a = P.ConstantVarianceProvider(var_per_session=1e-4, provider_id="flat")
    assert a == P.ConstantVarianceProvider(var_per_session=1e-4, provider_id="flat")
    assert a.forecast("2026-11-24", 1).measure == "P-forecast:flat"
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.var_per_session = 2e-4


@pytest.mark.parametrize("kw,match", [
    ({"var_per_session": -1e-4}, "var_per_session"),
    ({"var_per_session": np.inf}, "var_per_session"),
    ({"var_per_session": np.nan}, "var_per_session"),
    ({"var_per_session": True}, "var_per_session"),
    ({"var_per_session": "1e-4"}, "var_per_session"),
    ({"var_per_session": 1e-4, "provider_id": "has space"}, "provider_id"),
    ({"var_per_session": 1e-4, "provider_id": ""}, "provider_id"),
])
def test_constant_provider_input_policy(kw, match):
    with pytest.raises(ValueError, match=match):
        P.ConstantVarianceProvider(**kw)


def test_constant_provider_forecast_policy():
    prov = P.ConstantVarianceProvider(var_per_session=1e-4)
    with pytest.raises(ValueError, match="asof"):
        prov.forecast("2026-11-24T15:00", 3)
    with pytest.raises(ValueError, match="horizon_sessions"):
        prov.forecast("2026-11-24", 0)
    with pytest.raises(ValueError, match="horizon_sessions"):
        prov.forecast("2026-11-24", 2.0)


# --------------------------------------------------------------------------------------------- #
# ArrayProvider
# --------------------------------------------------------------------------------------------- #
ROW_DATES = np.array(["2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"], dtype="datetime64[D]")
PATHS = 1e-4 * (1.0 + 0.1 * np.arange(5)[:, None] + 0.01 * np.arange(1, 9)[None, :])     # (5 rows, H 8)
TOTALS = np.cumsum(PATHS, axis=1)


@pytest.mark.parametrize("kind", ["per_session", "total"])
def test_array_provider_round_trip(kind):
    prov = P.ArrayProvider(ROW_DATES, PATHS if kind == "per_session" else TOTALS, kind=kind, provider_id="arr")
    assert isinstance(prov, PForecastProvider)
    for i, d in enumerate(ROW_DATES):
        fr = prov.forecast(d, 8)
        assert fr.origin == d and fr.measure == "P-forecast:arr"
        assert_close(fr.variance, PATHS[i], rtol=1e-12, label=f"{kind} row {i} path")
        assert_close(fr.total_variance, TOTALS[i], rtol=1e-14, label=f"{kind} row {i} totals")
        assert_close(fr.total_at(3), TOTALS[i, 2], rtol=1e-14)
    assert prov.forecast(ROW_DATES[2], 3).horizon == 3


def test_array_provider_latest_row_on_or_before_asof_is_the_origin():
    prov = P.ArrayProvider(ROW_DATES[[0, 2, 4]], PATHS[[0, 2, 4]], provider_id="arr")
    fr = prov.forecast("2026-11-17", 4)                  # no row on the 17th: the 16th's row
    assert fr.origin == D("2026-11-16")
    assert_close(fr.variance, PATHS[0, :4], rtol=1e-15)
    with pytest.raises(ValueError, match="asof"):
        prov.forecast("2026-11-13", 2)


def test_array_provider_stale_row_is_bridged_by_the_gap_rule():
    """Rows end Fri 2026-11-20; asof Mon 2026-11-23, expiry Wed 2026-11-25 (n 2): g = 1 and
    TV = total_at(3) - total_at(1) of the Friday row (VF12)."""
    prov = P.ArrayProvider(ROW_DATES, PATHS, provider_id="arr")
    tv, n, info = expected_total_variance(prov, "2026-11-23", "2026-11-25", return_info=True)
    assert n == 2 and info["gap_sessions"] == 1 and info["stale_origin"] is True
    assert_close(tv, PATHS[4, 1] + PATHS[4, 2], rtol=1e-14, label="TV over Tue, Wed")
    with pytest.raises(ValueError, match="asof"):
        expected_total_variance(prov, "2026-11-27", "2026-11-30")          # g = 5 > 3
    with pytest.raises(ValueError, match="horizon_sessions"):
        expected_total_variance(prov, "2026-11-23", "2026-12-03")          # g + n = 9 > H 8


def test_array_provider_maps_21z_stamps_to_sessions():
    stamps = ROW_DATES.astype("datetime64[us]") + np.timedelta64(21, "h")
    prov = P.ArrayProvider(stamps, PATHS, provider_id="arr")
    assert prov.forecast("2026-11-18", 2).origin == D("2026-11-18")


@pytest.mark.parametrize("args,kw,match", [
    ((ROW_DATES, PATHS[:, 0]), {}, "values"),
    ((ROW_DATES, PATHS[:4]), {}, "values"),
    ((ROW_DATES, np.where(PATHS > 1.2e-4, np.nan, PATHS)), {}, "values"),
    ((ROW_DATES, np.where(PATHS > 1.2e-4, np.inf, PATHS)), {}, "values"),
    ((ROW_DATES, -PATHS), {}, "values"),
    ((ROW_DATES, TOTALS[:, ::-1]), {"kind": "total"}, "values"),
    ((ROW_DATES, PATHS > 0), {}, "values"),
    ((ROW_DATES[::-1], PATHS), {}, "asof_dates"),
    ((ROW_DATES, PATHS), {"kind": "cumulative"}, "kind"),
    ((ROW_DATES, PATHS), {"provider_id": "a b"}, "provider_id"),
    ((ROW_DATES, PATHS), {"point_in_time": 1}, "point_in_time"),
])
def test_array_provider_input_policy(args, kw, match):
    kw = {"provider_id": "arr", **kw}
    with pytest.raises(ValueError, match=match):
        P.ArrayProvider(*args, **kw)


def test_array_provider_forecast_policy():
    prov = P.ArrayProvider(ROW_DATES, PATHS, provider_id="arr")
    with pytest.raises(ValueError, match="horizon_sessions"):
        prov.forecast("2026-11-20", 9)
    with pytest.raises(ValueError, match="horizon_sessions"):
        prov.forecast("2026-11-20", 0)
    with pytest.raises(ValueError, match="asof"):
        prov.forecast("2026-11-20T15:30", 1)


# --------------------------------------------------------------------------------------------- #
# ModelProvider (stub forecaster)
# --------------------------------------------------------------------------------------------- #
N, W, K = 300, 100, 20
R = garch_returns(N, seed=(2026, 512))


def _dates(n: int) -> np.ndarray:
    return np.busday_offset("2025-01-02", np.arange(n), roll="forward").astype("datetime64[D]")


DATES = _dates(N)


def _provider(r=R, dates=None, **kw):
    rs = ReturnSeries(_dates(r.size) if dates is None else dates, r)
    f = kw.pop("forecaster", None) or TrailingForecaster()
    return P.ModelProvider(f, returns=rs, window=W, refit_every=K, **kw), f


def _anchor(t: int) -> int:
    return W - 1 + ((t - W + 1) // K) * K


@pytest.mark.parametrize("t", [W - 1, 159, 159 + 7, 250, N - 1])
def test_model_provider_anchor_rule(t):
    prov, _ = _provider()
    a = _anchor(t)
    fr = prov.forecast(DATES[t], 6)
    assert fr.origin == DATES[t] and fr.measure == "P-forecast:trail"
    assert_close(fr.variance, trailing_reference(R, t, a, W, 6), rtol=1e-14, label=f"t {t}, anchor {a}")


def test_model_provider_is_call_order_invariant_and_leaves_the_prototype_untouched():
    rng = np.random.default_rng([2026, 513])
    asofs = DATES[np.arange(W - 1, N, 3)]
    out = {}
    for order in ("forward", "reversed", "shuffled"):
        seq = {"forward": asofs, "reversed": asofs[::-1], "shuffled": rng.permutation(asofs)}[order]
        prov, proto = _provider()
        res = {d: prov.forecast(d, 4).variance for d in seq}
        out[order] = np.array([res[d] for d in asofs])
        assert proto.calls == [] and proto.theta is None              # the caller's object is never fitted
    assert_close(out["reversed"], out["forward"], atol=1e-15, label="reversed")
    assert_close(out["shuffled"], out["forward"], atol=1e-15, label="shuffled")


@pytest.mark.parametrize("t0", [W - 1, 170, 241])
def test_model_provider_future_perturbation(t0):
    base, _ = _provider()
    r2 = R.copy()
    r2[t0 + 1:] = np.random.default_rng([2026, 514]).normal(0.0, 0.03, N - t0 - 1)
    pert, _ = _provider(r2)
    for t in range(W - 1, t0 + 1, 5):
        assert_close(pert.forecast(DATES[t], 5).variance, base.forecast(DATES[t], 5).variance, atol=1e-15,
                     label=f"t {t}")
    later = DATES[min(t0 + 25, N - 1)]
    if t0 + 25 < N:                                                     # non-vacuity: later forecasts move
        assert not np.allclose(pert.forecast(later, 5).variance, base.forecast(later, 5).variance, rtol=1e-6, atol=0)


def test_model_provider_append():
    base, _ = _provider()
    ext, _ = _provider(np.concatenate([R, garch_returns(30, seed=(2026, 515))]))
    for t in range(W - 1, N, 7):
        assert_close(ext.forecast(DATES[t], 5).variance, base.forecast(DATES[t], 5).variance, atol=1e-15)


def test_model_provider_asof_between_sessions_and_the_stale_rule():
    prov, _ = _provider()
    sat = DATES[200] + np.timedelta64(1, "D")
    while np.is_busday(sat):
        sat = sat + np.timedelta64(1, "D")
    fr = prov.forecast(sat, 3)
    t = int(np.searchsorted(DATES, sat, side="right")) - 1
    assert fr.origin == DATES[t] < sat
    tv, n, info = expected_total_variance(prov, sat, sat + np.timedelta64(7, "D"), return_info=True)
    assert info["origin"] == DATES[t] and info["gap_sessions"] == 0          # weekend: no session in (origin, sat]
    assert_close(tv, float(np.sum(trailing_reference(R, t, _anchor(t), W, n))), rtol=1e-14)


def test_model_provider_21z_stamps_use_the_asof_sessions_return():
    stamps = DATES.astype("datetime64[us]") + np.timedelta64(21, "h")
    prov, _ = _provider(dates=stamps)
    t = 222
    fr = prov.forecast(DATES[t], 2)
    assert fr.origin == DATES[t]
    assert_close(fr.variance, trailing_reference(R, t, _anchor(t), W, 2), rtol=1e-14, label="uses r_t of d")


class _FailAtAnchors(TrailingForecaster):
    """A stub whose refit 'does not converge' when the anchor window ends at one of ``bad`` (VF7 (a))."""

    def __init__(self, bad, **kw):
        super().__init__(**kw)
        self.bad = frozenset(bad)

    def forecast(self, window, horizon, *, refit):
        if refit and window.origin_index in self.bad:
            self.fail_refits = (self.n_refits,)
        return super().forecast(window, horizon, refit=refit)


def test_model_provider_falls_back_to_the_previous_anchor():
    a1, a2 = W - 1 + K, W - 1 + 2 * K                          # anchors 119 and 139 fail
    prov, _ = _provider(forecaster=_FailAtAnchors({a1, a2}))
    for t in (a1, a1 + 5, a2 + 3):
        assert_close(prov.forecast(DATES[t], 3).variance, trailing_reference(R, t, W - 1, W, 3), rtol=1e-14,
                     label=f"t {t} uses anchor {W - 1}")
    t = a2 + K
    assert_close(prov.forecast(DATES[t], 3).variance, trailing_reference(R, t, t, W, 3), rtol=1e-14)
    first = _provider(forecaster=_FailAtAnchors({W - 1}))[0]
    fr = first.forecast(DATES[W + 4], 3)
    assert np.isnan(fr.variance).all() and fr.diagnostics["code"] == "no_converged_fit"
    assert_close(first.forecast(DATES[W - 1 + K], 3).variance, trailing_reference(R, W - 1 + K, W - 1 + K, W, 3),
                 rtol=1e-14, label="a converged later anchor")


def test_model_provider_full_sample_lookahead_is_labelled():
    prov, _ = _provider(lookahead="full_sample")
    fr = prov.forecast(DATES[150], 3)
    assert fr.point_in_time is False and fr.lookahead == "full_sample"
    theta = float(np.mean(R * R))
    assert_close(fr.variance[0], theta + 0.9 * (R[150] ** 2 - theta), rtol=1e-14)
    pit, _ = _provider()
    assert pit.forecast(DATES[150], 3).point_in_time is True


def test_model_provider_with_a_q_series_raises_naming_returns():
    prov = P.ModelProvider(TrailingForecaster(), returns=ReturnSeries(DATES, R, measure="Q"), window=W,
                           refit_every=K)
    with pytest.raises(ValueError, match="returns"):
        prov.forecast(DATES[150], 2)


@pytest.mark.parametrize("kw,match", [
    ({"returns": R}, "returns"),
    ({"returns": None}, "returns"),
    ({"window": 0}, "window"),
    ({"window": "expanding"}, "window"),
    ({"refit_every": 0}, "refit_every"),
    ({"lookahead": "future"}, "lookahead"),
    ({"provider_id": "a b"}, "provider_id"),
    ({"forecaster": object()}, "forecaster"),
])
def test_model_provider_input_policy(kw, match):
    args = {"forecaster": TrailingForecaster(), "returns": ReturnSeries(DATES, R), "window": W, "refit_every": K}
    args.update(kw)
    f = args.pop("forecaster")
    with pytest.raises(ValueError, match=match):
        P.ModelProvider(f, **args)


def test_model_provider_forecast_policy():
    prov, _ = _provider()
    assert prov.provider_id == "trail"
    with pytest.raises(ValueError, match="asof"):
        prov.forecast(DATES[150].astype("datetime64[us]") + np.timedelta64(15, "h"), 2)
    with pytest.raises(ValueError, match="asof"):
        prov.forecast(DATES[W - 2], 2)                                   # fewer than W observations
    with pytest.raises(ValueError, match="asof"):
        prov.forecast("2024-12-31", 2)                                   # before the first session
    with pytest.raises(ValueError, match="horizon_sessions"):
        prov.forecast(DATES[150], 0)
    assert math.isfinite(prov.forecast(DATES[150], 2).total_at(2))


# --------------------------------------------------------------------------------------------- #
# ModelProvider with the real GARCH(1,1) forecaster (gate G4; part of G5)
# --------------------------------------------------------------------------------------------- #
GW, GK, GN = 500, 20, 640
GSPEC = G.GarchSpec()
GR = np.array(OG.simulate(1e-6, (0.08,), (), (0.90,), GN + 30, rng=np.random.default_rng([2026, 520]))[0])
GR.setflags(write=False)
GDATES = _dates(GN + 30)


def _garch_provider(r=None, *, stamps=None):
    r = GR[:GN] if r is None else r
    d = _dates(r.size) if stamps is None else stamps
    return P.ModelProvider(G.GarchForecaster(GSPEC), returns=ReturnSeries(d, r), window=GW, refit_every=GK)


def _ganchor(t: int) -> int:
    return GW - 1 + ((t - GW + 1) // GK) * GK


@pytest.mark.parametrize("t", [GW - 1 + 3 * GK, GW - 1 + 3 * GK + 7])
def test_model_provider_garch11_anchor_rule(t):
    """Contract §6.3: at asof index t the expected value is ``garch.forecast_with_params(returns[t − W + 1 .. t],
    spec, garch.fit(returns[a − W + 1 .. a]).params, n)`` with a = W − 1 + ⌊(t − W + 1)/k⌋·k, at an anchor
    (t = a) and between anchors (t = a + 7); W 500, k 20 (rtol 1e-14). The series is stamped 21:00Z and asof is
    the date: the forecast at asof d uses d's return (VF12)."""
    stamps = _dates(GN).astype("datetime64[us]") + np.timedelta64(21, "h")
    prov = _garch_provider(stamps=stamps)
    a = _ganchor(t)
    n = 12
    fr = prov.forecast(GDATES[t], n)
    params = G.fit(GR[a - GW + 1: a + 1], GSPEC).params
    ref = G.forecast_with_params(GR[t - GW + 1: t + 1], GSPEC, params, n)
    assert_close(fr.variance, ref.variance, rtol=1e-14, label=f"t {t}, anchor {a}")
    assert fr.origin == GDATES[t] and fr.measure == "P-forecast:garch11-normal" and fr.point_in_time is True
    pv = fr.diagnostics["provider"]
    assert pv["origin_index"] == t and pv["anchor"] == a and pv["anchor_used"] == a
    assert pv["window_start"] == t - GW + 1 and pv["anchor_fallback"] is False
    assert_close([fr.params[k] for k in GSPEC.param_names], [params[k] for k in GSPEC.param_names], rtol=1e-15)
    # independent check of the forecast arithmetic at those parameters (the G0-garch oracle filter / forecast)
    oracle = OG.forecast_from_returns(GR[t - GW + 1: t + 1], dict(params), n)
    assert_close(fr.variance, oracle["variance"], rtol=1e-12, label="oracle filter and forecast")
    # the 21:00Z stamps change nothing: the same provider on date-only dates
    assert_close(_garch_provider().forecast(GDATES[t], n).variance, fr.variance, atol=1e-15, rtol=0.0)


def test_model_provider_garch11_is_call_order_invariant():
    asofs = GDATES[[GW - 1, GW + 6, GW - 1 + GK, GW - 1 + 2 * GK + 3, GW - 1 + 3 * GK, GN - 1]]
    rng = np.random.default_rng([2026, 521])
    out = {}
    for order in ("forward", "reversed", "shuffled"):
        seq = {"forward": asofs, "reversed": asofs[::-1], "shuffled": rng.permutation(asofs)}[order]
        proto = G.GarchForecaster(GSPEC)
        prov = P.ModelProvider(proto, returns=ReturnSeries(_dates(GN), GR[:GN]), window=GW, refit_every=GK)
        res = {d: prov.forecast(d, 5).variance for d in seq}
        out[order] = np.array([res[d] for d in asofs])
        assert proto.params is None and proto.refit_log == []          # the caller's forecaster is never fitted
    assert_close(out["reversed"], out["forward"], atol=1e-15, rtol=0.0, label="reversed")
    assert_close(out["shuffled"], out["forward"], atol=1e-15, rtol=0.0, label="shuffled")


def test_model_provider_garch11_future_perturbation_and_append():
    t0 = GW - 1 + 3 * GK + 7
    base = _garch_provider()
    r2 = np.array(GR[:GN], dtype=float)
    r2[t0 + 1:] = 1.5 * OG.simulate(1e-6, (0.08,), (), (0.90,), GN - t0 - 1,
                                    rng=np.random.default_rng([2026, 522]))[0]
    pert = _garch_provider(r2)
    ext = _garch_provider(GR)                                           # 30 more sessions
    for t in (GW - 1, GW + 10, GW - 1 + 3 * GK, t0):
        b = base.forecast(GDATES[t], 6).variance
        assert_close(pert.forecast(GDATES[t], 6).variance, b, atol=1e-15, rtol=0.0, label=f"perturbed t {t}")
        assert_close(ext.forecast(GDATES[t], 6).variance, b, atol=1e-15, rtol=0.0, label=f"appended t {t}")
    later = GDATES[GW - 1 + 5 * GK + 2]                                 # non-vacuity: after t0 the data matter
    assert not np.allclose(pert.forecast(later, 6).variance, base.forecast(later, 6).variance, rtol=1e-6, atol=0.0)
    assert_close(ext.forecast(GDATES[GN - 1], 6).variance, base.forecast(GDATES[GN - 1], 6).variance, atol=1e-15,
                 rtol=0.0, label="last common session")
