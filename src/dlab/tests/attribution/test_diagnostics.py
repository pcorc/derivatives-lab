"""Tests for the explain diagnostics of ``dlab.attribution.report`` (contract §9.5, §9.7).

- A hand-built result with planted residuals gives the expected outlier set, ratios (NaN where
  |actual| <= abs_floor), missing rows and summary statistics (references computed here with
  math.fsum / numpy on the planted numbers, never by the code under test).
- ``ExplainThresholds()`` without arguments raises TypeError (no defaults: the owner sets the
  production thresholds); ``provisional(abs_floor)`` = rel 5% with the provisional label.
- Cross-check statistics: |Σ explain(Taylor) - Σ explain(Shapley)| per position and in total.
- ``select`` views: a view keeping one method block gives that block's statistics with no
  cross-check entry; cross-checks are aligned by position_id and a position absent from the
  other block counts in n_missing (review R4-2).

Sources: Phase 3 interface contract §9.5, §9.7 (Diagnostics), §14 #2; SPEC_GREEK_PNL_ATTRIBUTION
§1.3 #5, §7.2 #9 (|ε| <= max($X, 5% of |actual|)); specs/COMPONENT_CATALOG.md GP.C17.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.attribution import result as R
from dlab.attribution.report import (PROVISIONAL_LABEL, ExplainDiagnostics, ExplainThresholds, attribute,
                                     explain_diagnostics)
from dlab.attribution.result import AttributionConfig, AttributionResult
from dlab.attribution.taylor import TRUNCATION
from dlab.tests import _p3_books as B
from dlab.tests._helpers import assert_close

T0 = np.datetime64("2026-11-19T21:00:00", "us")
T1 = np.datetime64("2026-11-20T21:00:00", "us")
CFG = AttributionConfig(cross_check=())

#: position -> (actual, explain delta, explain gamma); residual = actual - delta - gamma
PLANTED = {
    "P1": (1000.0, 900.0, 90.0),        # ε = 10   <= max(10, 50): explained, ratio .99
    "P2": (1000.0, 850.0, 50.0),        # ε = 100  >  50: outlier
    "P3": (5.0, 1.5, 0.5),              # |actual| <= floor: ratio NaN; ε = 3 <= 10
    "P4": (5.0, -12.0, 2.0),            # ε = 15   >  10: outlier, ratio NaN
    "P5": (-200.0, -170.0, -10.0),      # ε = -20, |ε| > max(10, 10): outlier
    "P6": (math.nan, 3.0, 1.0),         # missing actual
    "P7": (100.0, math.nan, 1.0),       # missing explain -> residual NaN
    "P8": (400.0, 370.0, 10.0),         # ε = 20 = rel·|actual|: on the boundary, not an outlier
}
FLOOR, REL = 10.0, 0.05


def planted_result() -> AttributionResult:
    cols = {k: [] for k in ("position_id", "component", "role", "value")}
    for pid, (act, d, g) in PLANTED.items():
        resid = act - d - g
        for comp, role, val in (("delta", "explain", d), ("gamma", "explain", g), ("residual", "residual", resid),
                                ("actual", "actual", act)):
            cols["position_id"].append(pid), cols["component"].append(comp)
            cols["role"].append(role), cols["value"].append(val)
    n = len(cols["value"])
    return AttributionResult(
        position_id=cols["position_id"], instrument_id=[p + "-I" for p in cols["position_id"]],
        underlying_id=["U"] * n, fund_id=["F"] * n, structure_id=["<unstructured>"] * n, method=["taylor"] * n,
        role=cols["role"], component=cols["component"], measure=["Q"] * n, model_id=["black_scholes"] * n,
        link_id=[""] * n, value=cols["value"], flags=np.zeros(n, dtype=np.uint32), period_start=T0,
        period_end=T1, dt=1.0 / 365.0, day_count="ACT/365F", tau_source="expiry_at", point_in_time=True,
        config=CFG, truncation=TRUNCATION["B"], units=R.RESULT_UNITS, diagnostics={})


def test_planted_residuals_give_the_expected_outliers():
    d = explain_diagnostics(planted_result(), ExplainThresholds(FLOOR, REL))
    assert isinstance(d, ExplainDiagnostics) and d.method == "taylor"
    assert d.position_id.tolist() == sorted(PLANTED)
    assert d.outliers == ("P2", "P4", "P5")
    assert d.missing.tolist() == [p in ("P6", "P7") for p in sorted(PLANTED)]
    assert (d.n, d.n_outliers, d.n_missing) == (6, 3, 2)
    act = {p: v[0] for p, v in PLANTED.items()}
    expl = {p: v[1] + v[2] for p, v in PLANTED.items()}
    for i, p in enumerate(d.position_id.tolist()):
        if math.isnan(act[p]):
            assert math.isnan(d.actual[i])
        else:
            assert_close(d.actual[i], act[p], rtol=1e-15)
        if p in ("P3", "P4", "P6", "P7"):
            assert math.isnan(d.ratio[i]), p
        else:
            assert_close(d.ratio[i], expl[p] / act[p], rtol=1e-15)
    eps = np.array([PLANTED[p][0] - PLANTED[p][1] - PLANTED[p][2] for p in ("P1", "P2", "P3", "P4", "P5", "P8")])
    acts = np.array([PLANTED[p][0] for p in ("P1", "P2", "P3", "P4", "P5", "P8")])
    assert_close(d.mean, math.fsum(eps.tolist()) / 6, rtol=1e-15)
    assert_close(d.sd, float(np.std(eps, ddof=1)), rtol=1e-13)
    assert_close(d.max_abs, 100.0, rtol=1e-15)
    assert_close(d.total, math.fsum(eps.tolist()), rtol=1e-15)
    assert_close(d.abs_ratio, math.fsum(np.abs(eps).tolist()) / math.fsum(np.abs(acts).tolist()), rtol=1e-15)
    assert d.measures == ("Q",) and "ratio" in d.units


def test_provisional_thresholds_and_no_defaults():
    with pytest.raises(TypeError):
        ExplainThresholds()
    t = ExplainThresholds.provisional(25.0)
    assert (t.abs_floor, t.rel) == (25.0, 0.05)
    assert t.label == PROVISIONAL_LABEL == ("provisional (SPEC §7.2 proposal; calibration on history is "
                                            "deferred)")
    assert ExplainThresholds(1.0, 0.1).label == "owner-set"
    for bad in (dict(abs_floor=-1.0, rel=0.05), dict(abs_floor=1.0, rel=math.nan), dict(abs_floor=True, rel=0.05),
                dict(abs_floor=1.0, rel=0.05, label=""), dict(abs_floor=math.inf, rel=0.05)):
        with pytest.raises(ValueError):
            ExplainThresholds(**bad)


def test_tighter_thresholds_flag_more_positions():
    res = planted_result()
    loose = explain_diagnostics(res, ExplainThresholds(1000.0, 0.5))
    tight = explain_diagnostics(res, ExplainThresholds(0.0, 0.0))
    assert loose.n_outliers == 0
    assert tight.outliers == ("P1", "P2", "P3", "P4", "P5", "P8")


def test_cross_check_statistics_on_a_real_run():
    s0, s1 = B.four_leg_snapshots()
    res = attribute(B.four_leg_book(B.T_THU), s0, s1)
    d = explain_diagnostics(res, ExplainThresholds.provisional(1.0))
    cc = d.diagnostics["cross_check"]["shapley"]
    ref = {}
    for pid in d.position_id.tolist():
        t = math.fsum(res.select(position_id=pid, method="taylor", role="explain").value.tolist())
        s = math.fsum(res.select(position_id=pid, method="shapley", role="explain").value.tolist())
        ref[pid] = (t, s)
    diffs = np.array([abs(t - s) for t, s in ref.values()])
    assert_close(cc["per_position"], diffs, rtol=1e-12, atol=1e-13)
    assert_close(cc["max_abs_diff"], float(diffs.max()), rtol=1e-12)
    total = abs(math.fsum(t for t, _ in ref.values()) - math.fsum(s for _, s in ref.values()))
    assert_close(cc["total_diff"], total, rtol=1e-9, atol=1e-12)
    assert cc["n_missing"] == 0
    assert cc["per_position"][d.position_id.tolist().index("X-SH")] <= 1e-12 * 100.0 * 100.3   # equity: E·ΔS
    assert d.n_outliers == 0 and d.n == 5
    # the Shapley block: residual 0 to rounding, Taylor block as primary
    sh = explain_diagnostics(res, ExplainThresholds.provisional(1.0), method="shapley")
    assert sh.max_abs <= 1e-12 * 1e4
    assert set(sh.diagnostics["cross_check"]) == {"taylor"}


def test_diagnostics_on_select_views_keep_the_block_statistics():
    """A view filtered to one method block gives the same statistics as the full result and no
    cross-check entry for the filtered-out block (it raised "method blocks ... hold different
    positions" before: review R4-2). Views filtered by ids keep the cross-check, aligned by id."""
    s0, s1 = B.four_leg_snapshots()
    res = attribute(B.four_leg_book(B.T_THU), s0, s1)
    thr = ExplainThresholds.provisional(1.0)
    full = explain_diagnostics(res, thr)
    only = explain_diagnostics(res.select(method="taylor"), thr)
    assert only.position_id.tolist() == full.position_id.tolist() == ["L1", "L2", "L3", "L4", "X-SH"]
    assert (only.n, only.n_outliers, only.n_missing) == (5, 0, 0)
    for f in ("actual", "explained", "residual"):
        assert_close(getattr(only, f), getattr(full, f), rtol=1e-15, atol=0.0)
    for f in ("mean", "sd", "max_abs", "total", "abs_ratio"):
        assert_close(getattr(only, f), getattr(full, f), rtol=1e-15, atol=0.0)
    assert only.diagnostics["cross_check"] == {}
    sh = explain_diagnostics(res.select(method="shapley"), thr, method="shapley")
    assert sh.n == 5 and sh.diagnostics["cross_check"] == {}
    one = explain_diagnostics(res.select(position_id="L1"), thr)
    assert one.position_id.tolist() == ["L1"]
    assert_close(one.diagnostics["cross_check"]["shapley"]["per_position"],
                 full.diagnostics["cross_check"]["shapley"]["per_position"][:1], rtol=1e-15, atol=0.0)


def test_cross_check_counts_positions_absent_from_the_other_block_as_missing():
    """Cross-check rows are aligned by position_id: a position whose other-method rows are not in
    the view is counted in n_missing, never compared with another position's numbers."""
    s0, s1 = B.four_leg_snapshots()
    res = attribute(B.four_leg_book(B.T_THU), s0, s1)
    keep = ~((res.method == "shapley") & (res.position_id == "L2"))
    view = AttributionResult(**{k: v[keep] for k, v in res.columns().items() if k in _ROW_FIELDS},
                             **_meta(res))
    d = explain_diagnostics(view, ExplainThresholds.provisional(1.0))
    cc = d.diagnostics["cross_check"]["shapley"]
    full = explain_diagnostics(res, ExplainThresholds.provisional(1.0)).diagnostics["cross_check"]["shapley"]
    i = d.position_id.tolist().index("L2")
    assert math.isnan(cc["per_position"][i]) and cc["n_missing"] == 1
    others = np.arange(d.position_id.size) != i
    assert_close(cc["per_position"][others], full["per_position"][others], rtol=1e-15, atol=0.0)


_ROW_FIELDS = ("position_id", "instrument_id", "underlying_id", "fund_id", "structure_id", "method", "role",
               "component", "measure", "model_id", "link_id", "value", "flags")


def _meta(res) -> dict:
    return dict(period_start=res.period_start, period_end=res.period_end, dt=res.dt, day_count=res.day_count,
                tau_source=res.tau_source, point_in_time=res.point_in_time, config=res.config,
                truncation=res.truncation, units=res.units, diagnostics=res.diagnostics)


def test_explain_diagnostics_validation():
    res = planted_result()
    with pytest.raises(ValueError, match=r"method 'shapley' was not run"):
        explain_diagnostics(res, ExplainThresholds(1.0, 0.05), method="shapley")
    with pytest.raises(ValueError, match=r"thresholds must be"):
        explain_diagnostics(res, (1.0, 0.05))
    with pytest.raises(ValueError, match=r"result must be"):
        explain_diagnostics({"rows": []}, ExplainThresholds(1.0, 0.05))
