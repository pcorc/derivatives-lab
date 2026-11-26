"""The variance risk premium of ``dlab.volforecast.vrp`` (Phase 6 contract §6.2, §6.3 G-VRP / VRP rows; VF13).

Rows covered (contract §6.3):

* **G-VRP** (MFIV 0.04, constant per-session forecast 0.18²/252): n 21 over Thanksgiving with T 30/365 (VRP_total
  5.87671233e-4, VRP 0.00715, 1.875431 vol points), n 22 (0.00558571, 1.448912), Fri → Mon (0.02435714, 7.492859)
  against the oracle's VRP arithmetic (same tau on both legs, ERRATA HP-21, GV-15); every numeric field has a
  ``measures`` entry (HP.C11 "no row without a measure tag"); the MFIV label ``"Q-model:bs_flat_edge"`` passes
  through when extrapolated.
* **VRP end-to-end**: ``data.synthetic.bs_chain`` flat 20%, S 100, T 30/365, r 4%, q 1%, K in [50, 200] at dK 1 /
  .5 / .25: the implied leg (``measures.mfiv_term_structure``, wrapped, never re-implemented: V5) equals the
  oracle CBOE strip ``_p5_oracle.strip`` (0.0402036511 / 0.0400508225 / 0.0400126143; O(dK²), VS-14 / HP-20) and
  vrp = strip − TV/tau; an expiry with status != "ok" gives NaN values and status ``mfiv_<code>``.
* **VRP point in time**: a ``ModelProvider`` inside ``vrp_term_structure``: perturbing returns after asof and
  appending data leave the result unchanged (atol 1e-15); once with a stub forecaster and once with the real
  ``garch.GarchForecaster`` (gate G4; part of G5), whose P leg the G0-garch oracle's filter-and-forecast at the
  anchor fit's parameters reproduces.
* **VRP input checks**: expiries shifted by one listed expiry raise naming ``expiries``; ``mfiv_asof`` one session
  before ``asof`` raises naming ``mfiv_asof``; ``settlement="am"`` uses n_e − 1 sessions (TV (n_e − 1)·v), recorded;
  a stale provider origin (g = 1) gives TV = total_at(g + n) − total_at(g) with the flag.
* ``vrp_constant_maturity`` [X]: the implied leg equals ``measures.interpolate_total_variance(term, 30/365)``
  (wiring, rtol 1e-15), n = sessions in (asof, asof + 30 calendar days], a target outside the term raises.
* ``vrp_rows`` [X] (HP.C11): three asof dates with a ``ModelProvider``: one row per (asof, expiry), each equal to
  ``vrp_term_structure`` at that asof; perturbing data after asof k leaves the rows <= asof k unchanged; every
  numeric column has a ``measures`` entry.

Golden sources: ``_p6_oracle.evaluation`` (``vrp``, ``mfiv_flat_bs``, ``sessions_between_loop``, stored G-VRP /
G-STRIP values), ``_p6_oracle.garch`` (simulated data, ``forecast_from_returns``), in-test arithmetic,
``_oracle_b5.trailing_reference``; never the code under test.

Sources: Phase 6 interface contract §0.3 VF12, VF13, §0.5 (labels, PIT), §6.2, §6.3; SPEC_heston_pq_box_rates §3.6,
§5, §6 A7 (VRP, PForecastProvider); SPEC_GREEKS §3.9 (VRP); catalog HP.C11, VS.C15; ERRATA HP-21, GV-15, VS-14,
HP-20.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab import measures as M
from dlab.data import ReturnSeries, synthetic
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as O
from dlab.tests._p6_oracle import garch as OG
from dlab.tests.volforecast._oracle_b5 import TrailingForecaster, garch_returns, trailing_reference
from dlab.volforecast import garch as G
from dlab.volforecast import providers as P
from dlab.volforecast import vrp as VR
from dlab.volforecast.base import VOL_POINTS

D = np.datetime64
V = 0.18 ** 2 / 252.0
CONST = P.ConstantVarianceProvider(var_per_session=V)
NUMERIC = ("tau", "n_sessions", "mfiv", "mfiv_total", "forecast_total", "forecast_annualized", "vrp", "vrp_total",
           "vrp_vol_points")
HOL = ("2026-11-26", "2026-12-25")


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _term(tau, iv, status=None, label=M.MODEL_FREE):
    tau = np.asarray(tau, dtype=float)
    iv = np.asarray(iv, dtype=float)
    status = ["ok"] * tau.size if status is None else list(status)
    return M.MFIVTermStructure(tau=tau, implied_variance=iv, total_variance=iv * tau, status=status,
                               results=(None,) * tau.size,
                               measures={"implied_variance": (label,), "total_variance": (label,)},
                               units={}, diagnostics={})


def _yf(a, e) -> float:
    return O.year_fraction(a, e)


# --------------------------------------------------------------------------------------------- #
# G-VRP
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", ["n21_thanksgiving", "n22", "fri_mon"])
def test_g_vrp_matches_the_oracle(key):
    asof, expiry, hol = O.BRIDGE_CASES[key]
    tau = _yf(asof, expiry)
    res = VR.vrp_term_structure(_term([tau], [0.04]), CONST, asof=asof, expiries=[expiry], mfiv_asof=asof,
                                holidays=hol)
    n = O.sessions_between_loop(asof, expiry, hol)
    assert res.n_sessions.tolist() == [n] and res.status.tolist() == ["ok"]
    tv = float(res.forecast_total[0])
    assert_close(tv, n * V, rtol=1e-13, label="TV = n v")
    ref = O.vrp(0.04, tv, tau)
    stored = O.GOLDENS["G-VRP"].values[key]
    for fld in ("mfiv_total", "vrp_total", "vrp", "forecast_annualized", "vrp_vol_points"):
        assert_close(getattr(res, fld)[0], ref[fld], rtol=1e-12, label=f"{fld} vs oracle")
        assert_close(getattr(res, fld)[0], stored[fld], rtol=1e-9, label=f"{fld} stored")
    assert_close(res.mfiv[0], 0.04, rtol=1e-15)
    assert_close(res.tau[0], tau, rtol=1e-15)


def test_every_numeric_field_has_a_measure_entry_and_units():
    res = VR.vrp_term_structure(_term([30 / 365], [0.04]), CONST, asof="2026-11-24", expiries=["2026-12-24"],
                                mfiv_asof="2026-11-24", holidays=HOL, bs_atm_iv=[0.195])
    for fld in NUMERIC + ("bs_atm_iv2",):
        assert fld in res.measures, fld
        assert res.units[fld]
    assert res.measures["mfiv"] == ("Q-model-free",) and res.measures["mfiv_total"] == ("Q-model-free",)
    assert res.measures["forecast_total"] == ("P-forecast:constant",)
    assert res.measures["vrp"] == ("Q-model-free", "P-forecast:constant")
    assert res.measures["vrp_vol_points"] == ("Q-model-free", "P-forecast:constant")
    assert res.measures["bs_atm_iv2"] == ("traded",)
    assert not hasattr(res, "measure")                                    # mixed: never a single label
    assert res.mfiv_label == "Q-model-free" and res.provider_id == "constant"
    assert res.forecast_model_id == "constant"
    assert_close(res.bs_atm_iv2, [0.195 ** 2], rtol=1e-15)
    assert_close(res.diagnostics["vrp_bs"], [0.195 ** 2 - res.forecast_total[0] / res.tau[0]], rtol=1e-14)
    for fld in NUMERIC:
        assert not getattr(res, fld).flags.writeable


def test_flat_edge_label_passes_through():
    res = VR.vrp_term_structure(_term([30 / 365], [0.0401], label=M.FLAT_EDGE), CONST, asof="2026-11-24",
                                expiries=["2026-12-24"], mfiv_asof="2026-11-24", holidays=HOL)
    assert res.mfiv_label == "Q-model:bs_flat_edge"
    assert res.measures["mfiv"] == ("Q-model:bs_flat_edge",)
    assert res.measures["vrp"] == ("Q-model:bs_flat_edge", "P-forecast:constant")


def test_vrp_arithmetic_identities():
    res = VR.vrp_term_structure(_term([30 / 365, 59 / 365], [0.04, 0.0425]), CONST, asof="2026-11-24",
                                expiries=["2026-12-24", "2027-01-22"], mfiv_asof="2026-11-24", holidays=HOL)
    tau, tv = res.tau, res.forecast_total
    assert_close(res.vrp_total, res.mfiv * tau - tv, rtol=1e-14)
    assert_close(res.vrp, res.mfiv - tv / tau, rtol=1e-14)
    assert_close(res.vrp * tau, res.vrp_total, rtol=1e-13, label="same tau on both legs (HP-21)")
    assert_close(res.vrp_vol_points, VOL_POINTS * (np.sqrt(res.mfiv) - np.sqrt(tv / tau)), rtol=1e-14)
    n2 = O.sessions_between_loop("2026-11-24", "2027-01-22", HOL)
    assert res.n_sessions.tolist() == [21, n2]
    assert_close(tv, [21 * V, n2 * V], rtol=1e-13)


# --------------------------------------------------------------------------------------------- #
# end to end on a synthetic chain
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("dK", [1.0, 0.5, 0.25])
def test_end_to_end_implied_leg_is_the_cboe_strip(dK):
    K = np.arange(50.0, 200.0 + 1e-9, dK)
    snap = synthetic.bs_chain(100.0, 0.04, 0.01, 0.2, [30 / 365], K, rel_spread=0.0, asof=D("2026-11-24T21:00"))
    term = M.mfiv_term_structure(snap)
    res = VR.vrp_term_structure(term, CONST, asof="2026-11-24", expiries=["2026-12-24"], mfiv_asof=snap.asof,
                                holidays=HOL)
    strip = O.mfiv_flat_bs(100.0, 0.04, 0.01, 0.2, 30 / 365, K)
    assert_close(res.mfiv[0], strip, rtol=1e-10, label="implied leg = CBOE strip")
    assert_close(res.mfiv[0], O.GOLDENS["G-STRIP"].values[dK], rtol=1e-10, label="stored G-STRIP")
    assert_close(res.vrp[0], strip - res.forecast_total[0] / res.tau[0], rtol=1e-10)
    assert_close(res.forecast_total[0], 21 * V, rtol=1e-13)
    assert res.status.tolist() == ["ok"]


def test_a_failed_mfiv_expiry_is_nan_with_its_code():
    term = _term([30 / 365, 59 / 365], [0.04, np.nan], status=["ok", "forward_not_bracketed"])
    res = VR.vrp_term_structure(term, CONST, asof="2026-11-24", expiries=["2026-12-24", "2027-01-22"],
                                mfiv_asof="2026-11-24", holidays=HOL)
    assert res.status.tolist() == ["ok", "mfiv_forward_not_bracketed"]
    for fld in ("mfiv", "mfiv_total", "vrp", "vrp_total", "vrp_vol_points"):
        assert np.isfinite(getattr(res, fld)[0]) and np.isnan(getattr(res, fld)[1]), fld
    assert np.isfinite(res.forecast_total).all()                    # the P leg is still reported


def test_mfiv_result_sequence_input():
    K = np.arange(50.0, 200.0 + 1e-9, 0.5)
    snap = synthetic.bs_chain(100.0, 0.04, 0.01, 0.2, [30 / 365, 59 / 365], K, rel_spread=0.0,
                              asof=D("2026-11-24T21:00"))
    term = M.mfiv_term_structure(snap)
    seq = [r for r in term.results]
    a = VR.vrp_term_structure(term, CONST, asof="2026-11-24", expiries=["2026-12-24", "2027-01-22"],
                              mfiv_asof=snap.asof, holidays=HOL)
    b = VR.vrp_term_structure(seq, CONST, asof="2026-11-24", expiries=["2026-12-24", "2027-01-22"],
                              mfiv_asof=snap.asof, holidays=HOL)
    for fld in NUMERIC:
        assert_close(getattr(b, fld), getattr(a, fld), rtol=1e-15, label=fld)
    with pytest.raises(ValueError, match="mfiv"):
        VR.vrp_term_structure([seq[0], 0.04], CONST, asof="2026-11-24", expiries=["2026-12-24", "2027-01-22"],
                              mfiv_asof=snap.asof, holidays=HOL)
    fe = M.mfiv_term_structure(snap, wing_extrapolation="flat_edge_vol")
    with pytest.raises(ValueError, match="mfiv"):                   # two wing policies: two labels
        VR.vrp_term_structure([seq[0], fe.results[1]], CONST, asof="2026-11-24",
                              expiries=["2026-12-24", "2027-01-22"], mfiv_asof=snap.asof, holidays=HOL)


def test_a_nan_forecast_total_is_flagged_per_expiry():
    rows = np.array(["2026-11-24"], dtype="datetime64[D]")
    path = np.full((1, 60), 1e-4)
    prov = P.ArrayProvider(rows, path, provider_id="arr")
    res = VR.vrp_term_structure(TERM2, prov, asof="2026-11-24", expiries=EXP2, mfiv_asof="2026-11-24",
                                holidays=HOL)
    assert res.status.tolist() == ["ok", "ok"]

    class _NaNAfter:                                               # a stub provider whose path is NaN after h 25
        provider_id = "nanprov"

        def forecast(self, asof, n):
            v = np.full(n, 1e-4)
            v[25:] = np.nan
            from dlab.volforecast.base import ForecastResult
            return ForecastResult(origin=np.datetime64(asof, "D"), horizons=np.arange(1, n + 1), variance=v,
                                  method="provider", model_id="nanprov", measure="P-forecast:nanprov", n_obs=0,
                                  point_in_time=True, lookahead=None, params={}, diagnostics={"code": "gap_in_path"})

    res = VR.vrp_term_structure(TERM2, _NaNAfter(), asof="2026-11-24", expiries=EXP2, mfiv_asof="2026-11-24",
                                holidays=HOL)
    assert res.status.tolist() == ["ok", "forecast_gap_in_path"]
    assert np.isfinite(res.vrp[0]) and np.isnan(res.vrp[1]) and np.isnan(res.forecast_total[1])
    assert np.isfinite(res.mfiv[1])                                # the implied leg is still reported


# --------------------------------------------------------------------------------------------- #
# point in time with a ModelProvider
# --------------------------------------------------------------------------------------------- #
N, W, KK = 320, 100, 20


def _dates(n: int) -> np.ndarray:
    return np.busday_offset("2025-09-01", np.arange(n), roll="forward", holidays=list(HOL)).astype("datetime64[D]")


R = garch_returns(N, seed=(2026, 516))
DATES = _dates(N)


def _model_provider(r):
    return P.ModelProvider(TrailingForecaster(), returns=ReturnSeries(_dates(r.size), r), window=W, refit_every=KK)


def _vrp_at(prov, t):
    asof = DATES[t]
    exp = [asof + np.timedelta64(30, "D"), asof + np.timedelta64(58, "D")]
    term = _term([30 / 365, 58 / 365], [0.04, 0.042])
    return VR.vrp_term_structure(term, prov, asof=asof, expiries=exp, mfiv_asof=asof, holidays=HOL)


def test_vrp_with_a_model_provider_matches_the_hand_forecast():
    t = 230
    res = _vrp_at(_model_provider(R), t)
    a = W - 1 + ((t - W + 1) // KK) * KK
    for e in range(2):
        n = int(res.n_sessions[e])
        tv = float(np.sum(trailing_reference(R, t, a, W, n)))
        assert_close(res.forecast_total[e], tv, rtol=1e-13, label=f"expiry {e}")
    assert res.forecast_model_id == "trail" and res.measures["vrp"] == ("Q-model-free", "P-forecast:trail")
    assert res.diagnostics["point_in_time"] is True


@pytest.mark.parametrize("t", [W - 1, 200, 280])
def test_vrp_point_in_time_future_perturbation_and_append(t):
    base = _vrp_at(_model_provider(R), t)
    r2 = R.copy()
    r2[t + 1:] = np.random.default_rng([2026, 517]).normal(0.0, 0.03, N - t - 1)
    pert = _vrp_at(_model_provider(r2), t)
    ext = _vrp_at(_model_provider(np.concatenate([R, garch_returns(25, seed=(2026, 518))])), t)
    for fld in NUMERIC:
        assert_close(getattr(pert, fld), getattr(base, fld), atol=1e-15, label=f"perturbed {fld}")
        assert_close(getattr(ext, fld), getattr(base, fld), atol=1e-15, label=f"appended {fld}")


# real GARCH(1,1) forecaster inside the ModelProvider (gate G4; part of G5)
GW, GK = 200, 20
GR = np.array(OG.simulate(1e-6, (0.08,), (), (0.90,), N, rng=np.random.default_rng([2026, 531]))[0])


def _garch_provider(r):
    return P.ModelProvider(G.GarchForecaster(G.GarchSpec()), returns=ReturnSeries(_dates(r.size), r), window=GW,
                           refit_every=GK)


def test_vrp_with_a_garch_model_provider_point_in_time():
    """``vrp_term_structure`` through a ``ModelProvider(GarchForecaster)`` (W 200, k 20) at asof index t (between
    anchors): the P leg is the GARCH total over each expiry's sessions at the anchor fit's parameters, which the
    G0-garch oracle's filter-and-forecast reproduces (rtol 1e-12); perturbing the returns after asof and
    appending data leave every numeric field unchanged (atol 1e-15)."""
    t = GW - 1 + GK + 7
    base = _vrp_at(_garch_provider(GR), t)
    assert base.status.tolist() == ["ok", "ok"] and base.forecast_model_id == "garch11-normal"
    assert base.measures["vrp"] == ("Q-model-free", "P-forecast:garch11-normal")
    a = GW - 1 + ((t - GW + 1) // GK) * GK
    params = G.fit(GR[a - GW + 1: a + 1], G.GarchSpec()).params                  # wiring: the anchor fit
    for e in range(2):
        n = int(base.n_sessions[e])
        oracle = OG.forecast_from_returns(GR[t - GW + 1: t + 1], dict(params), n)
        assert_close(base.forecast_total[e], oracle["total_variance"][-1], rtol=1e-12, label=f"expiry {e} TV")
    r2 = GR.copy()
    r2[t + 1:] = 1.5 * OG.simulate(1e-6, (0.08,), (), (0.90,), N - t - 1, rng=np.random.default_rng([2026, 532]))[0]
    pert = _vrp_at(_garch_provider(r2), t)
    ext = _vrp_at(_garch_provider(np.concatenate([GR, garch_returns(25, seed=(2026, 533))])), t)
    for fld in NUMERIC:
        assert_close(getattr(pert, fld), getattr(base, fld), atol=1e-15, rtol=0.0, label=f"perturbed {fld}")
        assert_close(getattr(ext, fld), getattr(base, fld), atol=1e-15, rtol=0.0, label=f"appended {fld}")
    later = _vrp_at(_garch_provider(r2), t + GK + 3)                              # non-vacuity
    assert not np.allclose(later.forecast_total, _vrp_at(_garch_provider(GR), t + GK + 3).forecast_total,
                           rtol=1e-6, atol=0.0)


# --------------------------------------------------------------------------------------------- #
# input checks
# --------------------------------------------------------------------------------------------- #
TERM2 = _term([30 / 365, 59 / 365], [0.04, 0.0425])
EXP2 = ["2026-12-24", "2027-01-22"]


def test_shifted_expiries_raise_naming_expiries():
    with pytest.raises(ValueError, match="expiries") as ei:
        VR.vrp_term_structure(TERM2, CONST, asof="2026-11-24", expiries=["2027-01-22", "2027-02-22"],
                              mfiv_asof="2026-11-24", holidays=HOL)
    assert "2027-01-22" in str(ei.value)
    with pytest.raises(ValueError, match="expiries"):
        VR.vrp_term_structure(TERM2, CONST, asof="2026-11-24", expiries=EXP2[:1], mfiv_asof="2026-11-24")
    with pytest.raises(ValueError, match="expiries"):
        VR.vrp_term_structure(TERM2, CONST, asof="2026-11-24", expiries=["2026-11-20", EXP2[1]],
                              mfiv_asof="2026-11-24")


def test_expiry_within_one_calendar_day_of_tau_passes():
    term = _term([30.7 / 365], [0.04])                     # an instant-based tau to a settlement time
    res = VR.vrp_term_structure(term, CONST, asof="2026-11-24", expiries=["2026-12-24"], mfiv_asof="2026-11-24",
                                holidays=HOL)
    assert_close(res.vrp, [0.04 - 21 * V / (30.7 / 365)], rtol=1e-13, label="the MFIV tau is used on both legs")


def test_mfiv_asof_must_be_the_asof_session():
    with pytest.raises(ValueError, match="mfiv_asof"):
        VR.vrp_term_structure(TERM2, CONST, asof="2026-11-24", expiries=EXP2, mfiv_asof="2026-11-23",
                              holidays=HOL)
    ok = VR.vrp_term_structure(TERM2, CONST, asof="2026-11-24", expiries=EXP2, mfiv_asof=D("2026-11-24T21:00"),
                               holidays=HOL)
    assert ok.diagnostics["mfiv_asof"] == D("2026-11-24")
    with pytest.raises(TypeError):
        VR.vrp_term_structure(TERM2, CONST, asof="2026-11-24", expiries=EXP2)       # mfiv_asof is required


def test_am_settlement_excludes_the_expiry_session():
    pm = VR.vrp_term_structure(TERM2, CONST, asof="2026-11-24", expiries=EXP2, mfiv_asof="2026-11-24",
                               holidays=HOL)
    am = VR.vrp_term_structure(TERM2, CONST, asof="2026-11-24", expiries=EXP2, mfiv_asof="2026-11-24",
                               holidays=HOL, settlement="am")
    assert am.n_sessions.tolist() == [n - 1 for n in pm.n_sessions.tolist()]
    assert_close(am.forecast_total, (pm.n_sessions - 1) * V, rtol=1e-13)
    assert am.diagnostics["settlement"] == "am" and am.diagnostics["n_sessions_pm"] == tuple(pm.n_sessions.tolist())
    assert_close(am.tau, pm.tau, rtol=1e-15)


def test_stale_provider_origin_is_bridged_and_flagged():
    rows = np.array(["2026-11-18", "2026-11-19", "2026-11-20"], dtype="datetime64[D]")
    path = 1e-4 * (1.0 + 0.05 * np.arange(1, 41))[None, :] * np.ones((3, 1))
    prov = P.ArrayProvider(rows, path, provider_id="arr")
    term = _term([30 / 365], [0.04])
    res = VR.vrp_term_structure(term, prov, asof="2026-11-23", expiries=["2026-12-23"], mfiv_asof="2026-11-23",
                                holidays=HOL)
    n = O.sessions_between_loop("2026-11-23", "2026-12-23", HOL)
    assert res.n_sessions.tolist() == [n]
    assert res.diagnostics["stale_origin"] is True and res.diagnostics["gap_sessions"] == 1
    assert_close(res.forecast_total[0], float(np.sum(path[2, 1:1 + n])), rtol=1e-13,
                 label="TV = total_at(g + n) - total_at(g)")


@pytest.mark.parametrize("kw,match", [
    ({"mfiv": 0.04}, "mfiv"),
    ({"mfiv": []}, "mfiv"),
    ({"provider": object()}, "provider"),
    ({"asof": "2026-11-24T15:00"}, "asof"),
    ({"settlement": "noon"}, "settlement"),
    ({"bs_atm_iv": [0.2]}, "bs_atm_iv"),
    ({"bs_atm_iv": [0.2, -0.1]}, "bs_atm_iv"),
    ({"bs_atm_iv": [0.2, np.inf]}, "bs_atm_iv"),
    ({"max_stale_sessions": -1}, "max_stale_sessions"),
])
def test_input_policy(kw, match):
    args = {"mfiv": TERM2, "provider": CONST, "asof": "2026-11-24", "expiries": EXP2, "mfiv_asof": "2026-11-24",
            "holidays": HOL}
    args.update(kw)
    mfiv, prov = args.pop("mfiv"), args.pop("provider")
    with pytest.raises(ValueError, match=match):
        VR.vrp_term_structure(mfiv, prov, **args)


# --------------------------------------------------------------------------------------------- #
# vrp_constant_maturity [X]
# --------------------------------------------------------------------------------------------- #
def test_constant_maturity_wiring():
    K = np.arange(50.0, 200.0 + 1e-9, 0.25)
    snap = synthetic.bs_chain(100.0, 0.04, 0.01, 0.2, [23 / 365, 37 / 365], K, rel_spread=0.0,
                              asof=D("2026-11-24T21:00"))
    term = M.mfiv_term_structure(snap)
    res = VR.vrp_constant_maturity(term, CONST, asof="2026-11-24", mfiv_asof=snap.asof, holidays=HOL)
    assert_close(res.mfiv, [M.interpolate_total_variance(term, 30 / 365)], rtol=1e-15, label="implied leg wiring")
    assert res.expiry.tolist() == [D("2026-12-24")] and res.n_sessions.tolist() == [21]
    assert_close(res.tau, [30 / 365], rtol=1e-15)
    assert_close(res.forecast_total, [21 * V], rtol=1e-13)
    assert_close(res.vrp, res.mfiv - res.forecast_total / res.tau, rtol=1e-14)
    assert res.measures["vrp"] == ("Q-model-free", "P-forecast:constant")
    with pytest.raises(ValueError, match="days"):
        VR.vrp_constant_maturity(term, CONST, asof="2026-11-24", mfiv_asof=snap.asof, days=60)
    with pytest.raises(ValueError, match="mfiv_asof"):
        VR.vrp_constant_maturity(term, CONST, asof="2026-11-24", mfiv_asof="2026-11-25")
    am = VR.vrp_constant_maturity(term, CONST, asof="2026-11-24", mfiv_asof=snap.asof, holidays=HOL,
                                  settlement="am")
    assert am.n_sessions.tolist() == [20]


# --------------------------------------------------------------------------------------------- #
# vrp_rows [X] (HP.C11 monitor rows)
# --------------------------------------------------------------------------------------------- #
def _rows_inputs(ts):
    asofs = [DATES[t] for t in ts]
    terms = [_term([30 / 365, 58 / 365], [0.04 + 0.001 * i, 0.042]) for i in range(len(ts))]
    exps = {a: [a + np.timedelta64(30, "D"), a + np.timedelta64(58, "D")] for a in asofs}
    return asofs, terms, exps, {a: a for a in asofs}


def test_vrp_rows_flatten_one_row_per_asof_and_expiry():
    ts = (150, 200, 260)
    asofs, terms, exps, masof = _rows_inputs(ts)
    prov = _model_provider(R)
    rows = VR.vrp_rows(asofs, terms, prov, expiries_by_asof=exps, mfiv_asof_by_asof=masof, holidays=HOL)
    assert rows.asof.size == 6 and rows.provider_id == "trail" and rows.forecast_model_id == "trail"
    for i, a in enumerate(asofs):
        one = VR.vrp_term_structure(terms[i], prov, asof=a, expiries=exps[a], mfiv_asof=a, holidays=HOL)
        sl = slice(2 * i, 2 * i + 2)
        assert (rows.asof[sl] == a).all() and np.array_equal(rows.expiry[sl], one.expiry)
        assert_close(rows.mfiv[sl], one.mfiv, rtol=1e-15)
        assert_close(rows.p_forecast_total[sl], one.forecast_total, rtol=1e-15)
        assert_close(rows.vrp[sl], one.vrp, rtol=1e-15)
        assert_close(rows.vrp_vol_points[sl], one.vrp_vol_points, rtol=1e-15)
        assert rows.n_sessions[sl].tolist() == one.n_sessions.tolist()
    for col in ("tau", "n_sessions", "mfiv", "p_forecast_total", "vrp", "vrp_vol_points"):
        assert col in rows.measures and rows.units[col], col
    assert rows.measures["vrp"] == ("Q-model-free", "P-forecast:trail")
    # sequences aligned with asof_dates work as well as mappings
    seq = VR.vrp_rows(asofs, terms, prov, expiries_by_asof=[exps[a] for a in asofs],
                      mfiv_asof_by_asof=list(asofs), holidays=HOL)
    assert_close(seq.vrp, rows.vrp, rtol=1e-15)


def test_vrp_rows_point_in_time():
    ts = (150, 200, 260)
    asofs, terms, exps, masof = _rows_inputs(ts)
    base = VR.vrp_rows(asofs, terms, _model_provider(R), expiries_by_asof=exps, mfiv_asof_by_asof=masof,
                       holidays=HOL)
    r2 = R.copy()
    r2[201:] = np.random.default_rng([2026, 519]).normal(0.0, 0.03, N - 201)
    pert = VR.vrp_rows(asofs, terms, _model_provider(r2), expiries_by_asof=exps, mfiv_asof_by_asof=masof,
                       holidays=HOL)
    keep = slice(0, 4)                                           # rows of the asofs <= index 200
    for col in ("mfiv", "p_forecast_total", "vrp", "vrp_vol_points"):
        assert_close(getattr(pert, col)[keep], getattr(base, col)[keep], atol=1e-15, label=col)
    assert not np.allclose(pert.p_forecast_total[4:], base.p_forecast_total[4:], rtol=1e-6, atol=0)


def test_vrp_rows_input_policy():
    asofs, terms, exps, masof = _rows_inputs((150, 200))
    with pytest.raises(ValueError, match="mfiv_terms"):
        VR.vrp_rows(asofs, terms[:1], CONST, expiries_by_asof=exps, mfiv_asof_by_asof=masof, holidays=HOL)
    with pytest.raises(ValueError, match="expiries_by_asof"):
        VR.vrp_rows(asofs, terms, CONST, expiries_by_asof={asofs[0]: exps[asofs[0]]}, mfiv_asof_by_asof=masof,
                    holidays=HOL)
    with pytest.raises(ValueError, match="asof_dates"):
        VR.vrp_rows(asofs[::-1], terms, CONST, expiries_by_asof=exps, mfiv_asof_by_asof=masof, holidays=HOL)
    assert math.isfinite(float(VR.vrp_rows(asofs, terms, CONST, expiries_by_asof=exps, mfiv_asof_by_asof=masof,
                                           holidays=HOL).vrp[0]))
