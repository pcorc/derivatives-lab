"""The exact interpolant check of ``QuoteLadder`` (Phase 6 contract QL3, §10.1, §10.4 G16, G17,
G17b; ERRATA DO-20, DO-28).

PCHIP on call prices preserves monotone data but neither convexity (DO-20) nor the call-slope bound
dC/dK >= -e^{-rT} (DO-28). The ladder checks the interpolant itself, exactly: f'' is linear on each
interval (its ends bound it) and f' quadratic (ends and vertex). With tol_i = max(1e-6 S,
1/2 max(hs_i, hs_{i+1})) an interval fails "interp.slope" when min f' + e^{-rT} < -tol_i / h_i,
"interp.convexity" when min f'' h_i^2 < -tol_i and "interp.monotone" when max f' > tol_i / h_i. The
refusal reports EVERY failure; ``check_id`` follows the QL3 precedence (node battery, slope,
convexity, monotone).

Goldens: ``dlab.tests._p6_oracle.greeks_ladder`` (own Fritsch-Butland PCHIP with exact interval
extrema, ``interp_report``, ``node_violation``) computed in the test; scipy's
``PchipInterpolator`` in-test for the G17b node slopes. Contract tolerances: rtol 1e-6 on the
G16 / G17 / G17b values (printed to 7 digits), exact ids and intervals.

Rows:
* G16 convexity refusal: node-clean 10% ladder (0.7-1.5 L) -> "interp.convexity" at K 596.304, min
  f'' -1.973966e-4, f'' h^2 -1.096718; 5% 0.5-1.5 L -> -1.414165e-5 at 0.55 L (f'' h^2
  -1.964245e-2); 5% 0.7-1.5 L passes (min f'' +1.374230e-5);
* G17 slope refusal (DO-28): 0.6-1.5 L step 0.1 -> "interp.slope" (precedence), m0 -0.964713 vs
  -0.958870 (excess -5.843101e-3), and the report ALSO lists "interp.convexity" (min f'' h^2
  -1.960209 at 0.7 L); 0.4-1.5 L step 0.2 -> slope -1.261260e-2, report also convexity (-33.65879
  at 0.8 L); 0.7-1.5 L step 0.1 has no slope breach;
* G17b slope-only refusal: K = [100, 200, 300], C = [300, 205, 175], S 380, r .042, q 0, T 1:
  node battery clean, PCHIP m = (-1.275, -0.456, 0), min f'' +2.4e-4 -> "interp.slope" the ONLY
  report entry (excess -0.316130);
* the report of every node-clean mock ladder of a lo x step scan equals the oracle's failure list
  (ids, intervals, magnitudes, thresholds) and the raised check is the oracle's ``first``.

Sources: Phase 6 interface contract §10.1 (interpolant check), §10.4 G16, G17, G17b, QL3, §0.4
DO-28; SPEC_DEFINED_OUTCOME_STRUCTURES §5.2, §6.1; catalog DO.C07, DO.C14; ERRATA DO-20, DO-28.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from dlab.structures.ladder import LadderArbitrageError, QuoteLadder
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

M = O.MOCK
S0, R, Q, T, L = M["spot"], M["r"], M["q"], M["T"], M["level"]
MKT = dict(spot=S0, r=R, q=Q, T=T)
DF = math.exp(-R * T)
ORDER = {"interp.slope": 0, "interp.convexity": 1, "interp.monotone": 2}


def refused(K, C, **kw):
    with pytest.raises(LadderArbitrageError) as ei:
        QuoteLadder(strikes=K, calls=C, **{**MKT, **kw})
    return ei.value


def interp_entries(e):
    return [x for x in e.report if x["source"] == "interpolant"]


# --------------------------------------------------------------------------------------------- #
# the per-interval extremes equal the oracle's exact extrema
# --------------------------------------------------------------------------------------------- #
def test_interval_extremes_equal_the_oracle_on_the_5pct_ladder():
    K, C = O.ladder_nodes(0.70, 1.50, 0.05)
    lad = QuoteLadder(strikes=K, calls=C, **MKT)
    got = lad.diagnostics["interp_report"]
    want = O.interval_extremes(O.Pchip(K, C))
    for key in ("K_left", "K_right", "h", "at_K_min_f2", "at_K_fp_min", "at_K_fp_max"):
        assert_close(got[key], want[key], rtol=1e-12, label=key)
    scale = np.max(np.abs(want["f2_left"]))
    for key in ("f2_left", "f2_right", "min_f2"):
        assert_close(got[key], want[key], rtol=1e-9, atol=1e-9 * scale, label=key)
    assert_close(got["min_f2_h2"], want["min_f2_h2"], rtol=1e-9, atol=1e-12)
    for key in ("fp_min", "fp_max"):
        assert_close(got[key], want[key], rtol=1e-9, atol=1e-12, label=key)
    rep = O.interp_report(K, C, S=S0, r=R, T=T)
    assert_close(got["tol"], rep["tol"], rtol=1e-15)
    assert_close(got["slope_threshold"], rep["tol"] / want["h"], rtol=1e-15)
    assert_close(got["slope_value"], rep["slope_value"], rtol=1e-9, atol=1e-12)
    # the exact minimum bounds the dense-grid minimum from below
    assert lad.diagnostics["dense_min_f2"] >= np.min(got["min_f2"]) - 1e-15
    assert lad.diagnostics["dense_points"] >= 20


# --------------------------------------------------------------------------------------------- #
# G16 convexity refusal
# --------------------------------------------------------------------------------------------- #
def test_g16_node_clean_10pct_ladder_is_refused_by_convexity():
    K, C = O.ladder_nodes(0.70, 1.50, 0.10)
    assert O.node_violation(K, C, S=S0, r=R, q=Q, T=T)["violated"] == ()
    g16 = O.GOLDENS["G16"].values["10pct_0.7"]
    rep = O.interp_report(K, C, S=S0, r=R, T=T)
    e = refused(K, C)
    assert e.check_id == "interp.convexity" and e.unit == "currency"
    assert_close(e.at_K, 596.304, rtol=1e-12)
    assert_close(e.at_K, rep["first"]["at_K"], rtol=1e-15)
    worst = interp_entries(e)[0]
    assert [(x["check_id"], x["interval"]) for x in e.report] == [("interp.convexity", 1)]
    assert_close(worst["value"], rep["first"]["value"], rtol=1e-6)            # f'' h^2
    assert_close(worst["value"], g16["min_f2_h2"], rtol=1e-6)
    h = worst["K_interval"][1] - worst["K_interval"][0]
    assert_close(worst["value"] / h ** 2, g16["min_f2"], rtol=1e-6)            # min f''
    assert_close(e.magnitude, -worst["value"], rtol=1e-15)
    assert_close(e.tol, 1e-6 * S0, rtol=1e-12)
    assert_close(e.threshold, e.tol, rtol=1e-15)                              # currency check


def test_g16_5pct_ladder_from_0p5_is_refused_at_0p55_L():
    K, C = O.ladder_nodes(0.50, 1.50, 0.05)
    g16 = O.GOLDENS["G16"].values["5pct_0.5"]
    rep = O.interp_report(K, C, S=S0, r=R, T=T)
    e = refused(K, C)
    assert e.check_id == "interp.convexity"
    assert_close(e.at_K, 0.55 * L, rtol=1e-12)
    assert [x["interval"] for x in e.report] == [f["interval"] for f in rep["failures"]]
    worst = max(interp_entries(e), key=lambda x: x["magnitude"])
    assert_close(worst["value"], g16["min_f2_h2"], rtol=1e-6)
    h = worst["K_interval"][1] - worst["K_interval"][0]
    assert_close(worst["value"] / h ** 2, g16["min_f2"], rtol=1e-6)


def test_g16_5pct_ladder_from_0p7_passes_with_positive_curvature():
    K, C = O.ladder_nodes(0.70, 1.50, 0.05)
    g16 = O.GOLDENS["G16"].values["5pct_0.7"]
    lad = QuoteLadder(strikes=K, calls=C, **MKT)
    ic = lad.interp_check
    assert ic["passed"] is True
    assert_close(ic["min_f2_h2"], g16["min_f2_h2"], rtol=1e-6)
    assert_close(ic["at_K_convexity"], g16["at_K"], rtol=1e-12)
    i = int(np.argmin(lad.diagnostics["interp_report"]["min_f2_h2"]))
    assert_close(lad.diagnostics["interp_report"]["min_f2"][i], g16["min_f2"], rtol=1e-6)
    assert ic["min_f2_h2"] > 0.0 and ic["slope_excess"] > 0.0 and ic["max_fp"] < 0.0


# --------------------------------------------------------------------------------------------- #
# G17 slope refusal with the full report (DO-28)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key, lo, step", [("0.6_0.1", 0.6, 0.1), ("0.4_0.2", 0.4, 0.2)])
def test_g17_slope_refusal_reports_convexity_too(key, lo, step):
    K, C = O.ladder_nodes(lo, 1.50, step)
    g17 = O.GOLDENS["G17"].values[key]
    assert O.node_violation(K, C, S=S0, r=R, q=Q, T=T)["violated"] == ()
    rep = O.interp_report(K, C, S=S0, r=R, T=T)
    e = refused(K, C)
    assert e.check_id == "interp.slope" == g17["first"]
    assert e.unit == "slope"
    assert_close(e.at_K, g17["slope_at_K"], rtol=1e-12)
    assert_close(e.magnitude, abs(g17["slope_value"]), rtol=1e-6)
    worst_slope = max((x for x in e.report if x["check_id"] == "interp.slope"),
                      key=lambda x: x["magnitude"])
    assert_close(worst_slope["value"], g17["slope_value"], rtol=1e-6)        # min f' + e^{-rT}
    assert_close(worst_slope["value"] - DF, g17["m0"], rtol=1e-6)             # m0 at K_min
    assert_close(-DF, g17["minus_DF"], rtol=1e-15)
    h = worst_slope["K_interval"][1] - worst_slope["K_interval"][0]
    assert_close(e.threshold, 1e-6 * S0 / h, rtol=1e-12)                      # tol_i / h_i
    assert_close(e.tol, 1e-6 * S0, rtol=1e-12)                                # price units
    # the report lists every failure: slope, then convexity, intervals ascending
    assert tuple(x["check_id"] for x in e.report) == g17["check_ids"]
    assert tuple(x["interval"] for x in e.report) == g17["intervals"]
    assert [(f["check_id"], f["interval"]) for f in rep["failures"]] == \
        [(x["check_id"], x["interval"]) for x in e.report]
    conv = max((x for x in e.report if x["check_id"] == "interp.convexity"),
               key=lambda x: x["magnitude"])
    assert_close(conv["value"], g17["convexity_value"], rtol=1e-6)
    assert_close(conv["at_K"], g17["convexity_at_K"], rtol=1e-12)


def test_g17_the_0p7_step_0p1_ladder_has_no_slope_breach():
    K, C = O.ladder_nodes(0.70, 1.50, 0.10)
    e = refused(K, C)
    assert e.check_id == "interp.convexity"
    assert "interp.slope" not in {x["check_id"] for x in e.report}
    assert O.GOLDENS["G17"].values["0.7_0.1"]["slope_value"] is None


def test_g17b_convex_ladder_breaches_the_slope_bound_alone():
    g = O.GOLDENS["G17b"]
    K, C = np.array(g.setup["K"]), np.array(g.setup["C"])
    mkt = dict(spot=g.setup["S"], r=g.setup["r"], q=g.setup["q"], T=g.setup["T"])
    # independent facts: node-feasible, convex secants above -e^{-rT}, PCHIP slopes (scipy)
    assert O.node_violation(K, C, S=mkt["spot"], r=mkt["r"], q=mkt["q"], T=mkt["T"])[
        "violated"] == ()
    sec = np.diff(C) / np.diff(K)
    assert_close(sec, g.values["secants"], rtol=1e-15)
    assert np.all(sec > -math.exp(-mkt["r"] * mkt["T"]))
    m = PchipInterpolator(K, C).derivative()(K)
    assert_close(m, g.values["m"], rtol=1e-12, atol=1e-15)
    with pytest.raises(LadderArbitrageError) as ei:
        QuoteLadder(strikes=K, calls=C, **mkt)
    e = ei.value
    assert e.check_id == "interp.slope"
    assert [x["check_id"] for x in e.report] == ["interp.slope"]           # the ONLY entry
    assert_close(e.report[0]["value"], g.values["slope_value"], rtol=1e-6)  # -0.316130
    assert_close(e.magnitude, abs(g.values["slope_value"]), rtol=1e-6)
    assert_close(e.at_K, 100.0, rtol=1e-15)                                 # m0 at K_min
    assert_close(e.report[0]["value"] - math.exp(-mkt["r"] * mkt["T"]), -1.275, rtol=1e-12)
    assert O.interp_report(K, C, S=mkt["spot"], r=mkt["r"], T=mkt["T"])["extremes"][
        "min_f2"].min() > 0.0                                               # convex interpolant


# --------------------------------------------------------------------------------------------- #
# the whole report equals the oracle's on a scan of mock ladders (precedence and every failure)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("lo", [0.3, 0.4, 0.5, 0.6, 0.7])
@pytest.mark.parametrize("step", [0.025, 0.05, 0.1, 0.2])
def test_report_equals_the_oracle_interp_report(lo, step):
    K, C = O.ladder_nodes(lo, 1.50, step)
    assert K.size >= 3
    assert O.node_violation(K, C, S=S0, r=R, q=Q, T=T)["violated"] == ()
    rep = O.interp_report(K, C, S=S0, r=R, T=T)
    if rep["passed"]:
        lad = QuoteLadder(strikes=K, calls=C, **MKT)
        assert lad.interp_check["passed"]
        return
    e = refused(K, C)
    want = rep["failures"]
    assert [(x["check_id"], x["interval"]) for x in e.report] == \
        [(f["check_id"], f["interval"]) for f in want]
    for got, f in zip(e.report, want):
        assert_close(got["magnitude"], f["magnitude"], rtol=1e-6, atol=1e-12)
        assert_close(got["tol"], f["tol"], rtol=1e-15)
        assert_close(got["threshold"], f["threshold"], rtol=1e-12)
        assert_close(got["K"], f["K"], rtol=1e-12)
        assert got["unit"] == f["unit"]
    assert e.check_id == rep["first"]["check_id"]
    assert_close(e.at_K, rep["first"]["at_K"], rtol=1e-12)
    assert_close(e.magnitude, rep["first"]["magnitude"], rtol=1e-6)
    ranks = [ORDER[x["check_id"]] for x in e.report]
    assert ranks == sorted(ranks)                                         # QL3 precedence


def test_do28_every_mock_slope_breach_comes_with_a_convexity_breach():
    """The architect's co-breach scan (contract QL3 evidence): every slope-breaching mock ladder
    also breaches convexity, so with the QL3 precedence those ladders report interp.slope while
    their report lists interp.convexity as well."""
    scan = O.mock_precedence_scan(lows=(0.3, 0.45, 0.6), steps=(0.05, 0.1, 0.2))
    assert scan["n_slope_only"] == 0 and scan["n_slope"] > 0
    for lo, step in scan["slope_cases"]:
        K, C = O.ladder_nodes(lo, 1.50, step)
        e = refused(K, C)
        ids = {x["check_id"] for x in e.report}
        assert e.check_id == "interp.slope" and "interp.convexity" in ids, (lo, step)


# --------------------------------------------------------------------------------------------- #
# precedence with node failures; the monotone check; the quote band
# --------------------------------------------------------------------------------------------- #
def test_node_battery_comes_first_and_the_interpolant_report_equals_the_oracle():
    K, C = O.ladder_nodes(0.70, 1.50, 0.05)
    C = C.copy()
    C[10] = C[9] + 0.5                                       # call spread: B6 and B10 at nodes
    e = refused(K, C)
    sources = [x["source"] for x in e.report]
    assert sources == sorted(sources, key=lambda s: s != "node_battery")   # nodes first
    assert e.check_id.startswith("B6")
    rep = O.interp_report(K, C, S=S0, r=R, T=T)
    got = interp_entries(e)
    assert [(x["check_id"], x["interval"]) for x in got] == \
        [(f["check_id"], f["interval"]) for f in rep["failures"]]
    mono = [x for x in got if x["check_id"] == "interp.monotone"]
    assert mono and all(x["value"] > x["threshold"] > 0.0 for x in mono)
    for x, f in zip(got, rep["failures"]):
        assert_close(x["value"], f["value"], rtol=1e-6, atol=1e-12)


def test_quote_band_sets_the_tolerance():
    """tol_i = max(1e-6 S, 1/2 max(hs_i, hs_{i+1})), hs = (ask - bid)/2: the 10% ladder's wiggle
    (f'' h^2 = -1.0967) is covered by a +-2.5 band (tol 1.25) and refused with +-2.0 (tol 1.0)."""
    K, C = O.ladder_nodes(0.70, 1.50, 0.10)
    for band, ok in ((2.5, True), (2.0, False)):
        bid, ask = np.maximum(C - band, 0.0), C + band
        hs = 0.5 * (ask - bid)
        tol = np.maximum(1e-6 * S0, 0.5 * np.maximum(hs[:-1], hs[1:]))
        rep = O.interp_report(K, C, S=S0, r=R, T=T, call_bid=bid, call_ask=ask)
        assert rep["passed"] is ok
        if ok:
            lad = QuoteLadder(strikes=K, calls=C, call_bid=bid, call_ask=ask, **MKT)
            assert_close(lad.interp_check["tol"], tol, rtol=1e-15)
            assert_close(lad.interp_check["tol"], rep["tol"], rtol=1e-15)
        else:
            e = refused(K, C, call_bid=bid, call_ask=ask)
            assert e.check_id == "interp.convexity"
            assert_close(e.tol, tol[e.report[0]["interval"]], rtol=1e-15)
