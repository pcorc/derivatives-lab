"""``RFSVProvider`` of ``dlab.roughvol.forecast``: the RFSV forecast as a ``PForecastProvider`` (Phase 6 contract VF12,
RF7, §8.1, §8.2; gate G7 part A).

Rows covered (contract §8.2 "RFSV forecaster / provider", §0.5 PIT rule 6):

* with fixed (H .14, ν .3, ``params_provenance="given_ex_ante"``) on a constant-history RV series the provider's
  totals equal G12 (rel 1e-13), and ``volforecast.base.expected_total_variance`` maps sessions as in §5.4:
  2026-11-24 → 2026-12-24 with the holiday 2026-11-26 is n 21; data ending Fri 2026-11-20 with asof Mon 2026-11-23
  and expiry Wed 2026-11-25 is the stale origin g 1, TV = total_at(3) − total_at(1); a gap of 4 sessions raises
  naming ``asof`` (VF12);
* the origin is the last data session ≤ asof; an asof before the first session or an intraday instant raises
  naming ``asof``; a 21:00Z-stamped RV series uses the asof day's RV (the VF12 instant → session rule);
* ``RFSVProvider`` call-order invariance (asof sequence forward / reversed / shuffled identical) and the
  point-in-time pair (future perturbation after t₀ and append: forecasts at asof ≤ t₀ unchanged, atol 1e-15) for
  fixed H and for the trailing-H anchors (with a data-dependent stub of the scaling fit; the real
  ``fit_scaling`` is gate G6, its end-to-end tests are G7 part B);
* ``lookahead="paper"`` fits once on the whole series and gives ``point_in_time=False`` (RF7), shown with the stub;
* the input policy (an ``RVSeries`` labelled ``"P"`` with positive values; ValueError naming the argument).

Golden sources: ``dlab.tests._p6_oracle.roughvol`` (``e12_point_constant``, ``e12_total_constant``,
``predict_total_variance_last``) computed inside each test, and ``numpy.busday_count`` for session counts; never
the code under test.

Sources: Phase 6 interface contract §0.3 RF7, VF12, §0.5 (PIT rules), §5.1, §8.1, §8.2; SPEC_heston_pq_box_rates §5,
§6 A7 (provider protocol, superseded by VF12); ERRATA HP-21, RV-01.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data import RVSeries
from dlab.roughvol import forecast as F
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import roughvol as O
from dlab.volforecast.base import PForecastProvider, expected_total_variance

S0 = math.log(1e-4)
NU = 0.3
THANKSGIVING = ("2026-11-26",)
FIXED = {"H": 0.14, "nu": NU, "params_provenance": "given_ex_ante"}


def sessions_ending(end: str, n: int) -> np.ndarray:
    """n consecutive Mon-Fri sessions ending at ``end`` (numpy only)."""
    return np.busday_offset(end, -np.arange(n)[::-1], roll="backward")


def rough_values(n: int, seed_index: int = 0) -> np.ndarray:
    rng = independent_seeds(3, base=7303)[seed_index]
    return np.exp(2.0 * O.fbm_levels(NU * O.fgn_davies_harte(n - 1, 0.14, rng=rng))[0] + S0)


def constant_series(end: str, n: int = 40) -> RVSeries:
    return RVSeries(sessions_ending(end, n), np.full(n, 1e-4), estimator="rfsv_full_day")


# --------------------------------------------------------------------------------------------- #
# fixed H: G12 totals and the VF12 session mapping
# --------------------------------------------------------------------------------------------- #
def test_provider_protocol_and_g12_constant_history_totals():
    p = F.RFSVProvider(constant_series("2026-11-24"), **FIXED)
    assert isinstance(p, PForecastProvider) and p.provider_id == "rfsv" and p.lookahead is None
    fr = p.forecast("2026-11-24", 20)
    assert fr.origin == np.datetime64("2026-11-24", "D")
    assert fr.measure == "P-forecast:rfsv" and fr.point_in_time is True
    for delta in (1, 5, 20):
        assert_close(fr.total_at(delta), O.e12_total_constant(S0, H=0.14, nu=NU, horizon=delta), rtol=1e-13)
    assert fr.diagnostics["provider_id"] == "rfsv" and fr.diagnostics["asof"] == np.datetime64("2026-11-24", "D")


def test_expected_total_variance_maps_sessions_through_the_provider():
    p = F.RFSVProvider(constant_series("2026-11-24"), **FIXED)
    tv, n, info = expected_total_variance(p, "2026-11-24", "2026-12-24", holidays=THANKSGIVING, return_info=True)
    n_np = int(np.busday_count("2026-11-25", "2026-12-25", holidays=list(THANKSGIVING)))
    assert n == n_np == 21
    assert_close(tv, O.e12_total_constant(S0, H=0.14, nu=NU, horizon=21), rtol=1e-13)
    assert info["stale_origin"] is False and info["gap_sessions"] == 0
    assert info["provider_id"] == "rfsv" and info["forecast_model_id"] == "rfsv"
    assert info["measure"] == "P-forecast:rfsv" and info["point_in_time"] is True


def test_stale_origin_friday_data_monday_asof():
    p = F.RFSVProvider(constant_series("2026-11-20"), **FIXED)
    tv, n, info = expected_total_variance(p, "2026-11-23", "2026-11-25", return_info=True)
    assert n == 2 and info["gap_sessions"] == 1 and info["stale_origin"] is True
    assert info["origin"] == np.datetime64("2026-11-20", "D")
    expected = float(np.sum(O.e12_point_constant(S0, H=0.14, nu=NU, delta=np.array([2, 3]))))
    assert_close(tv, expected, rtol=1e-13, label="TV = total_at(3) - total_at(1)")


def test_a_gap_above_max_stale_sessions_raises_naming_asof():
    p = F.RFSVProvider(constant_series("2026-11-16"), **FIXED)
    with pytest.raises(ValueError, match=r"^asof.*4 sessions"):
        expected_total_variance(p, "2026-11-20", "2026-11-25")


def test_origin_is_the_last_session_on_or_before_asof():
    p = F.RFSVProvider(constant_series("2026-11-20"), **FIXED)
    assert p.forecast("2026-11-21", 3).origin == np.datetime64("2026-11-20", "D")     # Saturday asof
    assert p.forecast(np.datetime64("2026-11-23"), 3).origin == np.datetime64("2026-11-20", "D")
    first = sessions_ending("2026-11-20", 40)[0]
    assert p.forecast(first, 1).origin == first
    with pytest.raises(ValueError, match=r"^asof"):
        p.forecast(first - np.timedelta64(1, "D"), 1)
    with pytest.raises(ValueError, match=r"^asof"):
        p.forecast("2026-11-20T15:30", 1)


def test_a_21z_stamped_series_uses_the_asof_days_rv():
    v = rough_values(120, 1)
    days = sessions_ending("2026-11-24", 120)
    stamps = days.astype("datetime64[m]") + np.timedelta64(21 * 60, "m")
    p = F.RFSVProvider(RVSeries(stamps, v, estimator="rfsv_full_day"), **FIXED)
    i = 87
    fr = p.forecast(days[i], 5)
    assert fr.origin == days[i]
    o_path, _ = O.predict_total_variance_last(np.log(v[:i + 1]), H=0.14, nu=NU, horizon=5)
    assert_close(fr.variance, o_path, rtol=1e-12, label="the window ends with the asof day's RV")


# --------------------------------------------------------------------------------------------- #
# point in time: call order, future perturbation, append
# --------------------------------------------------------------------------------------------- #
class DataStub:
    """Stand-in for the scaling fit whose (H, ν) depend on every value it is given (a leak would show)."""

    def __init__(self):
        self.calls = 0

    def __call__(self, log_rv, *, deltas):
        self.calls += 1
        x = float(np.mean(log_rv) - S0)
        return 0.14 + 0.02 * math.tanh(x), 0.3 + 0.05 * math.tanh(float(np.std(log_rv))), {"stub": True}


@pytest.mark.parametrize("mode", ["fixed", "trailing"])
def test_call_order_invariance(monkeypatch, mode):
    monkeypatch.setattr(F, "_scaling_fit", DataStub())
    v = rough_values(520, 0)
    days = sessions_ending("2026-11-24", 520)
    series = RVSeries(days, v, estimator="rfsv_full_day")
    kw = FIXED if mode == "fixed" else {}
    asofs = [days[i] for i in (310, 519, 330, 299, 450, 330, 400)]
    rng = np.random.default_rng(11)
    ref = None
    for order in (asofs, asofs[::-1], list(rng.permutation(asofs))):
        p = F.RFSVProvider(series, **kw)
        got = {str(a): p.forecast(a, 5).variance for a in order}
        if ref is None:
            ref = got
        for k, val in got.items():
            assert_close(val, ref[k], rtol=1e-15, label=f"{mode} asof {k}")
    assert np.isfinite(ref[str(days[299])]).all()


@pytest.mark.parametrize("mode", ["fixed", "trailing"])
def test_future_perturbation_and_append_leave_earlier_forecasts_unchanged(monkeypatch, mode):
    monkeypatch.setattr(F, "_scaling_fit", DataStub())
    n, t0 = 600, 420
    v = rough_values(n + 60, 2)
    days = sessions_ending("2026-11-24", n + 60)
    base = RVSeries(days[:n], v[:n], estimator="rfsv_full_day")
    pert = v[:n].copy()
    pert[t0 + 1:] *= 3.0
    perturbed = RVSeries(days[:n], pert, estimator="rfsv_full_day")
    appended = RVSeries(days, v, estimator="rfsv_full_day")
    kw = FIXED if mode == "fixed" else {}
    providers = [F.RFSVProvider(s, **kw) for s in (base, perturbed, appended)]
    for i in (299, 319, 400, t0):
        out = [p.forecast(days[i], 20) for p in providers]
        for fr in out[1:]:
            assert_close(fr.variance, out[0].variance, atol=1e-15, label=f"{mode} origin {i}")
            assert fr.origin == out[0].origin == days[i]
    late = [p.forecast(days[t0 + 30], 5).variance for p in providers[:2]]
    assert not np.allclose(late[0], late[1])                        # the perturbation is visible after t0


def test_lookahead_paper_fits_the_whole_series_once(monkeypatch):
    stub = DataStub()
    monkeypatch.setattr(F, "_scaling_fit", stub)
    v = rough_values(400, 1)
    p = F.RFSVProvider(RVSeries(sessions_ending("2026-11-24", 400), v, estimator="rfsv_full_day"),
                       lookahead="paper")
    assert stub.calls == 1 and p.lookahead == "paper"
    H_hat, nu_hat, _ = DataStub()(np.log(v), deltas=tuple(range(1, 31)))
    assert_close([p.forecaster.H, p.forecaster.nu], [H_hat, nu_hat], rtol=1e-15)
    assert p.forecaster.params_provenance == "full_sample"
    fr = p.forecast("2026-11-24", 5)
    assert fr.point_in_time is False and fr.diagnostics["provider_lookahead"] == "paper"
    p.forecast("2026-10-01", 5)
    assert stub.calls == 1


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
def test_provider_input_policy():
    days = sessions_ending("2026-11-24", 30)
    with pytest.raises(ValueError, match=r"^rv"):
        F.RFSVProvider(np.full(30, 1e-4), **FIXED)
    with pytest.raises(ValueError, match=r"^rv"):
        F.RFSVProvider(RVSeries(days, np.r_[np.full(29, 1e-4), 0.0], estimator="x"), **FIXED)
    with pytest.raises(ValueError, match=r"^rv"):
        F.RFSVProvider(RVSeries(days, np.full(30, 1e-4), estimator="x", measure="Q"), **FIXED)
    with pytest.raises(ValueError, match=r"^rv"):
        F.RFSVProvider(RVSeries(days[:0], np.array([]), estimator="x"), **FIXED)
    series = RVSeries(days, np.full(30, 1e-4), estimator="x")
    for bad in ("full_sample", "trailing", True):
        with pytest.raises(ValueError, match=r"^lookahead"):
            F.RFSVProvider(series, lookahead=bad)
    with pytest.raises(ValueError, match=r"^lookahead"):
        F.RFSVProvider(series, lookahead="paper", **FIXED)
    for bad in ("", "has space", None, 3):
        with pytest.raises(ValueError, match=r"^provider_id"):
            F.RFSVProvider(series, provider_id=bad, **FIXED)
    with pytest.raises(ValueError, match=r"^params_provenance"):
        F.RFSVProvider(series, H=0.14, nu=NU)
    p = F.RFSVProvider(series, provider_id="rfsv-spx", **FIXED)
    assert p.provider_id == "rfsv-spx" and p.forecast("2026-11-24", 2).model_id == "rfsv"
    for bad in (0, -1, 1.5, True, None):
        with pytest.raises(ValueError, match=r"^horizon_sessions"):
            p.forecast("2026-11-24", bad)
