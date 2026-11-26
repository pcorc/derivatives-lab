"""``RFSVForecaster`` of ``dlab.roughvol.forecast`` on the G4a protocols (Phase 6 contract RF7, VF6, VF7, §8.1, §8.2;
gate G7 part A).

Rows covered (contract §8.2 "RFSV forecaster / provider", G14b wiring, overflow):

* the ``ForecastResult`` label ``P-forecast:rfsv`` validates; with fixed (H .14, ν .3,
  ``params_provenance="given_ex_ante"``) the per-session path is exp(m_h + v_h/2) (VF6) with m_h the E11 kernel
  forecast for horizon h and v_h/2 = 2c(H)ν²h^{2H}, equal to the oracle's per-origin computation; ``log_variance``
  holds m_h; ``total_at(Δ)`` equals ``predict_total_variance`` (G14b wiring, rtol 1e-15); a constant history gives
  the G12 totals (rel 1e-13);
* H and ν without ``params_provenance`` raise naming it; H and ν are given together or not at all;
  ``params_provenance="full_sample"`` gives ``point_in_time=False`` on every result; a **user-supplied** H outside
  the guardrail (0.02, 0.45) raises at construction unless ``allow_h_outside_guardrail=True``; H ≥ ½ always raises
  (RF2);
* ``bias_correction=False`` gives exp(m_h) with ``variance_rule = "exp(m), biased low"`` and the flag
  ``jensen_uncorrected`` (VF6); ``correction="discrete"`` [X] is wired to ``predict_total_variance``;
* the evaluator's ``refit`` flag is ignored (RF7); the window must carry P-labelled RV (VF7, VF14); an E12 overflow
  gives NaN with code ``"overflow"`` (RF10);
* the trailing-H machinery of RF7 (absolute anchors a_j = min_hurst_obs − 1 + j·refresh_every, the fit window
  [max(0, a − L_H + 1), a], ``insufficient_history`` before index 299, ``h_outside_guardrail`` as NaN plus a code,
  the per-anchor cache keyed on the fitted window, and call-order invariance) with the scaling fit replaced by a
  recording stub. The fit itself is ``roughvol.scaling.fit_scaling`` (B6, gate G6); its end-to-end tests are part
  B of G7 (``test_rolling_h.py``);
* the point-in-time pair at the forecaster seam (§0.5 PIT rule 6): one instance driven over a base, a
  future-perturbed and an appended series gives identical forecasts at every origin ≤ t₀ (atol 1e-15), for fixed
  H and for the trailing anchors (data-dependent stub).

Golden sources: ``dlab.tests._p6_oracle.roughvol`` (``kernel_predict_last``, ``predict_total_variance_last``,
``e12_total_constant``, ``c_H``) computed inside each test. Comparisons of the forecaster with
``predict_total_variance`` are wiring tests (named ``test_wiring_*``), paired with the oracle checks here and in
``test_forecast.py``.

Sources: Phase 6 interface contract §0.3 RF2, RF5–RF7, RF10, VF6, VF7, VF14, §0.5 (labels, PIT), §8.1, §8.2;
SPEC_ROUGH_VOLATILITY §3.5–§3.7, §6.5, §6.7; catalog RV.C04; ERRATA RV-01, RV-05, RV-19.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.roughvol import forecast as F
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import roughvol as O
from dlab.volforecast.base import Forecaster, ForecastInput, ForecastResult

S0 = math.log(1e-4)
NU = 0.3


def rough_rv(n: int, seed_index: int = 0) -> np.ndarray:
    rng = independent_seeds(3, base=7202)[seed_index]
    return np.exp(2.0 * O.fbm_levels(NU * O.fgn_davies_harte(n - 1, 0.14, rng=rng))[0] + S0)


def window(rv, *, dates=None, origin_index=None, measure=None, start=0) -> ForecastInput:
    rv = np.asarray(rv, dtype=float)[start:] if origin_index is None else np.asarray(rv, dtype=float)
    idx = start + rv.size - 1 if origin_index is None else origin_index
    return ForecastInput(origin_index=idx, rv=rv, dates=dates, rv_estimator="rfsv_full_day", rv_measure=measure)


def given(**kw) -> F.RFSVForecaster:
    return F.RFSVForecaster(H=0.14, nu=NU, params_provenance="given_ex_ante", **kw)


# --------------------------------------------------------------------------------------------- #
# fixed H: values, label, wiring
# --------------------------------------------------------------------------------------------- #
def test_protocol_and_identity():
    f = given()
    assert isinstance(f, Forecaster)
    assert f.forecaster_id == "rfsv" and f.window == "expanding"
    assert_close([f.H, f.nu], [0.14, NU], rtol=1e-15)
    assert f.params_provenance == "given_ex_ante" and f.K == 1000 and f.correction == "paper"


def test_fixed_H_forecast_matches_the_oracle_and_carries_the_label():
    rv = rough_rv(1300)
    s = np.log(rv)
    fr = given().forecast(window(rv), 20, refit=False)
    assert isinstance(fr, ForecastResult)
    assert fr.measure == "P-forecast:rfsv" and fr.model_id == "rfsv" and fr.method == "kernel"
    assert fr.point_in_time is True and fr.lookahead is None
    assert fr.origin == 1299 and fr.horizon == 20 and fr.n_obs == 1000
    assert_close([fr.params["H"], fr.params["nu"]], [0.14, NU], rtol=1e-15)
    m = np.array([O.kernel_predict_last(s, 0.14, j, 1000) for j in range(1, 21)])
    assert_close(fr.log_variance, m, rtol=1e-13, label="m_h = E11 kernel forecast at horizon h")
    o_path, o_total = O.predict_total_variance_last(s, H=0.14, nu=NU, horizon=20)
    assert_close(fr.variance, o_path, rtol=1e-12, label="exp(m_h + v_h/2) (VF6)")
    assert_close(fr.total_variance, o_total, rtol=1e-12)
    d = fr.diagnostics
    assert_close([d["H"], d["nu"]], [0.14, NU], rtol=1e-15)
    assert d["nu_scale"] == "log_sigma" and d["params_provenance"] == "given_ex_ante" and d["h_anchor"] is None
    assert d["K"] == 1000 and d["K_used"] == 1000 and d["short_history"] is False and d["correction"] == "paper"
    assert d["variance_rule"] == "lognormal: exp(m + v/2)" and d["jensen_uncorrected"] is False
    assert_close(d["raw_mass"], [O.kernel_W(1000 / j, 0.14) for j in range(1, 21)], rtol=1e-12)
    assert_close(d["half_variance"], 2.0 * O.c_H(0.14) * NU**2 * np.arange(1, 21) ** 0.28, rtol=1e-13)
    assert "code" not in d
    assert fr.units["params"]


def test_wiring_total_at_equals_predict_total_variance():
    """G14b wiring: ``ForecastResult.total_at(Δ)`` is ``predict_total_variance``'s cumulative total."""
    rv = rough_rv(1300, 1)
    for correction in ("paper", "discrete"):
        fr = given(correction=correction).forecast(window(rv), 20, refit=False)
        path, total = F.predict_total_variance(np.log(rv), H=0.14, nu_log_sigma=NU, horizon=20, correction=correction)
        assert_close(fr.variance, path, rtol=1e-15)
        for delta in (1, 5, 20):
            assert_close(fr.total_at(delta), total[delta - 1], rtol=1e-15, label=f"{correction} Δ {delta}")
        assert fr.diagnostics["correction"] == correction


@pytest.mark.parametrize("H", [0.14, 0.10])
def test_g12_constant_history_totals(H):
    rv = np.full(60, 1e-4)
    fr = F.RFSVForecaster(H=H, nu=NU, params_provenance="given_ex_ante").forecast(window(rv), 20, refit=True)
    for delta in (1, 5, 20):
        assert_close(fr.total_at(delta), O.e12_total_constant(S0, H=H, nu=NU, horizon=delta), rtol=1e-13)
    assert fr.diagnostics["short_history"] is True and fr.diagnostics["K_used"] == 60 and fr.n_obs == 60


def test_full_sample_provenance_is_never_point_in_time():
    rv = rough_rv(400, 2)
    a = given().forecast(window(rv), 5, refit=False)
    b = F.RFSVForecaster(H=0.14, nu=NU, params_provenance="full_sample").forecast(window(rv), 5, refit=False)
    assert b.point_in_time is False and b.lookahead == "full_sample"
    assert b.diagnostics["params_provenance"] == "full_sample"
    assert_close(b.variance, a.variance, rtol=1e-15)


def test_bias_correction_false_gives_exp_m_with_the_flag():
    rv = rough_rv(500, 0)
    a = given().forecast(window(rv), 10, refit=False)
    b = given(bias_correction=False).forecast(window(rv), 10, refit=False)
    assert_close(b.log_variance, a.log_variance, rtol=1e-15)
    m = np.array([O.kernel_predict_last(np.log(rv), 0.14, j, 1000) for j in range(1, 11)])
    assert_close(b.variance, np.exp(m), rtol=1e-13)
    assert np.all(b.variance < a.variance)
    assert b.diagnostics["variance_rule"] == "exp(m), biased low" and b.diagnostics["jensen_uncorrected"] is True


def test_refit_flag_is_ignored():
    rv = rough_rv(300, 1)
    a = given().forecast(window(rv), 5, refit=True)
    b = given().forecast(window(rv), 5, refit=False)
    assert_close(a.variance, b.variance, rtol=1e-15)


def test_session_dates_give_the_origin():
    rv = rough_rv(30, 2)
    stamps = np.busday_offset("2026-10-01", np.arange(30), roll="forward").astype("datetime64[m]") \
        + np.timedelta64(21 * 60, "m")                              # 21:00Z closes
    fr = given().forecast(window(rv, dates=stamps), 3, refit=False)
    assert fr.origin == np.datetime64(stamps[-1], "D") and fr.origin.dtype == np.dtype("datetime64[D]")


def test_rf10_overflow_gives_nan_with_a_code():
    fr = F.RFSVForecaster(H=0.14, nu=30.0, params_provenance="given_ex_ante").forecast(window(np.full(20, 1e-4)), 5,
                                                                                    refit=False)
    assert np.isnan(fr.variance).all() and fr.diagnostics["code"] == "overflow"
    assert np.isfinite(fr.log_variance).all()


def test_short_window_uses_the_available_history():
    rv = rough_rv(1300, 0)
    w = ForecastInput(origin_index=1299, rv=rv[-400:], rv_measure="P")      # a rolling 400-session window
    fr = given().forecast(w, 5, refit=False)
    o_path, _ = O.predict_total_variance_last(np.log(rv[-400:]), H=0.14, nu=NU, horizon=5)
    assert_close(fr.variance, o_path, rtol=1e-12)
    assert fr.diagnostics["K_used"] == 400 and fr.diagnostics["short_history"] is True and fr.origin == 1299


# --------------------------------------------------------------------------------------------- #
# constructor rules (RF2, RF7)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw,name", [
    ({"H": 0.14, "nu": NU}, "params_provenance"),
    ({"H": 0.14, "nu": NU, "params_provenance": "trailing"}, "params_provenance"),
    ({"H": 0.14, "nu": NU, "params_provenance": "paper"}, "params_provenance"),
    ({"params_provenance": "given_ex_ante"}, "params_provenance"),
    ({"H": 0.14, "params_provenance": "given_ex_ante"}, "nu"),
    ({"nu": NU, "params_provenance": "given_ex_ante"}, "H"),
    ({"H": 0.01, "nu": NU, "params_provenance": "given_ex_ante"}, "H"),
    ({"H": 0.46, "nu": NU, "params_provenance": "given_ex_ante"}, "H"),
    ({"H": 0.45, "nu": NU, "params_provenance": "given_ex_ante"}, "H"),
    ({"H": 0.5, "nu": NU, "params_provenance": "given_ex_ante", "allow_h_outside_guardrail": True}, "H"),
    ({"H": 0.0, "nu": NU, "params_provenance": "given_ex_ante", "allow_h_outside_guardrail": True}, "H"),
    ({"H": np.inf, "nu": NU, "params_provenance": "given_ex_ante"}, "H"),
    ({"H": True, "nu": NU, "params_provenance": "given_ex_ante"}, "H"),
    ({"H": 0.14, "nu": -0.3, "params_provenance": "given_ex_ante"}, "nu"),
    ({"H": 0.14, "nu": np.nan, "params_provenance": "given_ex_ante"}, "nu"),
    ({"K": 0}, "K"), ({"K": 1000.0}, "K"), ({"correction": "exact"}, "correction"),
    ({"hurst_window": 299}, "hurst_window"), ({"min_hurst_obs": 299}, "min_hurst_obs"),
    ({"refresh_every": 0}, "refresh_every"), ({"scaling_deltas": ()}, "scaling_deltas"),
    ({"scaling_deltas": (1,)}, "scaling_deltas"), ({"scaling_deltas": (0, 1, 2)}, "scaling_deltas"),
    ({"scaling_deltas": (1, 3, 2)}, "scaling_deltas"), ({"scaling_deltas": (1.0, 2.0)}, "scaling_deltas"),
    ({"allow_h_outside_guardrail": 1}, "allow_h_outside_guardrail"), ({"bias_correction": "yes"}, "bias_correction"),
])
def test_constructor_refuses_bad_arguments_naming_them(kw, name):
    with pytest.raises(ValueError, match=rf"^{name}"):
        F.RFSVForecaster(**kw)


def test_guardrail_override_for_a_user_supplied_H():
    for H in (0.01, 0.45, 0.49):
        f = F.RFSVForecaster(H=H, nu=NU, params_provenance="given_ex_ante", allow_h_outside_guardrail=True)
        fr = f.forecast(window(np.full(10, 1e-4)), 2, refit=False)
        assert np.isfinite(fr.variance).all()
    assert F.RFSVForecaster(H=0.021, nu=NU, params_provenance="given_ex_ante").H > 0.02
    assert_close(F.RFSVForecaster(H=0.14, nu=0.0, params_provenance="given_ex_ante").nu, 0.0, atol=1e-300)


def test_scaling_deltas_bound_the_minimum_history():
    """RF14: the trailing fit needs min_hurst_obs ≥ 10·max(scaling_deltas)."""
    f = F.RFSVForecaster(scaling_deltas=(1, 2, 3, 4, 5), min_hurst_obs=50, hurst_window=60)
    assert f.scaling_deltas == (1, 2, 3, 4, 5) and f.min_hurst_obs == 50
    with pytest.raises(ValueError, match=r"^min_hurst_obs"):
        F.RFSVForecaster(scaling_deltas=(1, 2, 3, 4, 5), min_hurst_obs=49)


# --------------------------------------------------------------------------------------------- #
# window input policy
# --------------------------------------------------------------------------------------------- #
def test_window_must_carry_p_labelled_positive_rv():
    f = given()
    with pytest.raises(ValueError, match=r"^rv"):
        f.forecast(window([1e-4, 2e-4], measure="Q"), 1, refit=False)
    with pytest.raises(ValueError, match=r"^rv"):
        f.forecast(window([1e-4, 2e-4], measure="P-forecast:ewma"), 1, refit=False)
    with pytest.raises(ValueError, match=r"^rv"):
        f.forecast(ForecastInput(origin_index=1, returns=[0.01, -0.02]), 1, refit=False)
    with pytest.raises(ValueError, match=r"^rv"):
        f.forecast(window([1e-4, 0.0, 2e-4]), 1, refit=False)
    with pytest.raises(ValueError, match=r"^window"):
        f.forecast(np.array([1e-4, 2e-4]), 1, refit=False)
    for bad in (0, -1, 1.5, True, None):
        with pytest.raises(ValueError, match=r"^horizon"):
            f.forecast(window([1e-4, 2e-4]), bad, refit=False)
    with pytest.raises(ValueError, match=r"^refit"):
        f.forecast(window([1e-4, 2e-4]), 1, refit=1)


# --------------------------------------------------------------------------------------------- #
# trailing-H machinery (RF7) with a recording stub of the scaling fit
# --------------------------------------------------------------------------------------------- #
class StubFit:
    """Stands in for ``roughvol.scaling.fit_scaling`` (gate G6): records each call and returns a fixed (H, ν)."""

    def __init__(self, H=0.13, nu=0.25):
        self.H, self.nu, self.calls = H, nu, []

    def __call__(self, log_rv, *, deltas):
        self.calls.append(np.array(log_rv, copy=True))
        return float(self.H), float(self.nu), {"stub": True}


@pytest.fixture
def stub(monkeypatch):
    s = StubFit()
    monkeypatch.setattr(F, "_scaling_fit", s)
    return s


def test_rf7_insufficient_history_before_the_first_anchor(stub):
    rv = rough_rv(400, 0)
    f = F.RFSVForecaster()
    for t in (0, 150, 298):
        fr = f.forecast(window(rv[:t + 1]), 5, refit=False)
        assert np.isnan(fr.variance).all() and np.isnan(fr.log_variance).all()
        assert fr.diagnostics["code"] == "insufficient_history" and fr.diagnostics["h_anchor"] is None
        assert math.isnan(fr.params["H"]) and fr.point_in_time is True
    assert stub.calls == []
    fr = f.forecast(window(rv[:300]), 5, refit=False)
    assert np.isfinite(fr.variance).all() and fr.diagnostics["h_anchor"] == 299
    assert len(stub.calls) == 1


def test_rf7_absolute_anchors_fit_windows_and_the_per_anchor_cache(stub):
    rv = rough_rv(1600, 1)
    s = np.log(rv)
    f = F.RFSVForecaster()
    cases = [(299, 299, 0), (305, 299, 0), (318, 299, 0), (319, 319, 0), (1299, 1299, 300), (1500, 1499, 500)]
    for t, a, lo in cases:
        n_before = len(stub.calls)
        fr = f.forecast(window(rv[:t + 1]), 5, refit=False)
        d = fr.diagnostics
        assert d["h_anchor"] == a and d["h_window"] == (lo, a), (t, d["h_anchor"], d["h_window"])
        assert d["params_provenance"] == "trailing" and fr.point_in_time is True and fr.lookahead is None
        if len(stub.calls) > n_before:
            assert_close(stub.calls[-1], s[lo:a + 1], rtol=1e-15, label=f"fit window at origin {t}")
    assert len(stub.calls) == 4                                     # anchors 299, 319, 1299, 1499
    ref = F.RFSVForecaster(H=stub.H, nu=stub.nu, params_provenance="given_ex_ante")
    fr = f.forecast(window(rv[:1501]), 20, refit=False)
    assert_close(fr.variance, ref.forecast(window(rv[:1501]), 20, refit=False).variance, rtol=1e-15)
    assert fr.n_obs == 1501 - 500


def test_rf7_trailing_forecasts_are_call_order_invariant(stub):
    rv = rough_rv(700, 2)
    origins = [650, 320, 699, 300, 455, 320]
    out = {}
    for order in (origins, origins[::-1], sorted(origins)):
        f = F.RFSVForecaster()
        res = {t: f.forecast(window(rv[:t + 1]), 5, refit=False).variance for t in order}
        for t, v in res.items():
            if t in out:
                assert_close(v, out[t], rtol=1e-15, label=f"origin {t}")
            out[t] = v


@pytest.mark.parametrize("H_hat,allow,code", [(0.47, False, "h_outside_guardrail"), (0.015, False,
                                              "h_outside_guardrail"), (0.47, True, None),
                                              (0.55, True, "h_outside_domain"), (-0.01, True, "h_outside_domain"),
                                              # regression (part B): an Ĥ outside (0, ½) is also outside the
                                              # guardrail, so without the override its code is the guardrail's
                                              (0.55, False, "h_outside_guardrail"),
                                              (-0.01, False, "h_outside_guardrail"),
                                              (0.0, False, "h_outside_guardrail")])
def test_rf7_trailing_H_outside_the_guardrail_is_nan_with_a_code(monkeypatch, H_hat, allow, code):
    monkeypatch.setattr(F, "_scaling_fit", StubFit(H=H_hat))
    rv = rough_rv(400, 0)
    fr = F.RFSVForecaster(allow_h_outside_guardrail=allow).forecast(window(rv), 5, refit=False)
    if code is None:
        assert np.isfinite(fr.variance).all() and "code" not in fr.diagnostics
    else:
        assert np.isnan(fr.variance).all() and fr.diagnostics["code"] == code
        assert_close(fr.params["H"], H_hat, rtol=1e-15)


@pytest.mark.parametrize("nu_hat", [float("nan"), -0.1, float("inf")])
def test_rf7_a_trailing_nu_outside_its_domain_is_nan_with_a_code(monkeypatch, nu_hat):
    """VF7 (b): an out-of-domain trailing estimate gives NaN plus a code for that origin and never raises."""
    monkeypatch.setattr(F, "_scaling_fit", StubFit(H=0.14, nu=nu_hat))
    fr = F.RFSVForecaster().forecast(window(rough_rv(400, 0)), 5, refit=False)
    assert np.isnan(fr.variance).all() and fr.diagnostics["code"] == "nu_outside_domain"


class DataStub:
    """Stand-in for the scaling fit whose (H, ν) depend on every value it is given, so a leak through the window or
    the per-anchor fit cache would change the forecast."""

    def __init__(self):
        self.calls = 0

    def __call__(self, log_rv, *, deltas):
        self.calls += 1
        return (0.14 + 0.02 * math.tanh(float(np.mean(log_rv) - S0)),
                0.3 + 0.05 * math.tanh(float(np.std(log_rv))), {"stub": True})


def test_rf7_fit_cache_is_keyed_on_the_fitted_window(monkeypatch):
    """Two series that share an anchor but differ inside its fit window are fitted separately by one instance;
    the same anchor and window bytes are fitted once."""
    stub = DataStub()
    monkeypatch.setattr(F, "_scaling_fit", stub)
    rv = rough_rv(400, 0)
    other = rv.copy()
    other[100] *= 2.0
    f = F.RFSVForecaster()
    a = f.forecast(window(rv[:310]), 5, refit=False)
    b = f.forecast(window(other[:310]), 5, refit=False)
    assert stub.calls == 2 and a.diagnostics["h_anchor"] == b.diagnostics["h_anchor"] == 299
    assert abs(a.params["H"] - b.params["H"]) > 1e-8
    f.forecast(window(rv[:315]), 5, refit=False)                    # anchor 299, same window bytes: cached
    assert stub.calls == 2
    fresh = F.RFSVForecaster().forecast(window(other[:310]), 5, refit=False)
    assert_close(b.variance, fresh.variance, rtol=1e-15)


@pytest.mark.parametrize("mode", ["fixed", "trailing"])
def test_pit_future_perturbation_and_append_with_one_forecaster_instance(monkeypatch, mode):
    """Contract §0.5 PIT rule (6) at the forecaster seam: one instance (fit cache included) driven like the evaluator
    drives an expanding forecaster (the window ends at each origin) over a base series, a copy perturbed after t₀
    and an appended copy; every forecast at an origin ≤ t₀ is unchanged (atol 1e-15), and the perturbation shows
    after t₀. Trailing origins 299 … 330 use anchors 299 and 319 (RF7)."""
    monkeypatch.setattr(F, "_scaling_fit", DataStub())
    n, t0 = 700, 330
    rv = rough_rv(n + 80, 2)
    base = rv[:n]
    pert = base.copy()
    pert[t0 + 1:] *= 3.0
    f = given() if mode == "fixed" else F.RFSVForecaster()
    origins = (299, 318, 319, 325, t0)
    ref = {t: f.forecast(window(base[:t + 1]), 20, refit=True) for t in origins}
    for series in (pert, rv):
        for t in origins:
            fr = f.forecast(window(series[:t + 1]), 20, refit=True)
            assert_close(fr.variance, ref[t].variance, atol=1e-15, label=f"{mode} origin {t}")
            assert_close(fr.log_variance, ref[t].log_variance, atol=1e-15, label=f"{mode} origin {t} (log)")
            assert fr.diagnostics["h_anchor"] == ref[t].diagnostics["h_anchor"]
    late_base = f.forecast(window(base[:t0 + 31]), 5, refit=False).variance
    late_pert = f.forecast(window(pert[:t0 + 31]), 5, refit=False).variance
    assert not np.allclose(late_base, late_pert)


def test_rf7_a_window_shorter_than_the_fit_range_is_recorded(stub):
    rv = rough_rv(1300, 1)
    w = ForecastInput(origin_index=1050, rv=rv[251:1051], rv_measure="P")      # covers 251..1050
    fr = F.RFSVForecaster().forecast(w, 5, refit=False)
    assert fr.diagnostics["h_anchor"] == 1039 and fr.diagnostics["h_window"] == (251, 1039)
    assert fr.diagnostics["h_window_truncated"] is True
    assert_close(stub.calls[-1], np.log(rv[251:1040]), rtol=1e-15)
    short = ForecastInput(origin_index=1050, rv=rv[900:1051], rv_measure="P")
    fr = F.RFSVForecaster().forecast(short, 5, refit=False)
    assert np.isnan(fr.variance).all() and fr.diagnostics["code"] == "insufficient_history"
