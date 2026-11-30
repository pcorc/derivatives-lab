"""Regression (review finding R3-HV-05): the persisted VRP rows keep the point-in-time status.

``risk_vrp_records`` wrote no ``point_in_time`` / ``lookahead`` fields, so a history rendered from JSON had no
point-in-time flag, while the ``VRPRows`` route recorded it in diagnostics (conventions §7: every result that
simulates, forecasts or backtests states it). Each persisted record now carries its asof's ``point_in_time`` and
``lookahead`` (from ``VRPRows.diagnostics["per_asof"]``); the dict route requires them; both routes report the
same flag in diagnostics, and the caption states it.

Expected values: the synthetic monitor's forecasts use no data after their origins, so every row is point in
time with no lookahead; the look-ahead case edits a persisted record in-test.

Sources: Phase 8 contract §0.5 (point-in-time rules); docs/conventions.md §7; review finding R3-HV-05.
"""
from __future__ import annotations

import json

import pytest

from dlab.tests.viz.test_risk_plot_data import vrp_history_rows
from dlab.viz import risk as VR


@pytest.fixture(scope="module")
def rows():
    return vrp_history_rows()


def test_records_carry_point_in_time_and_lookahead(rows):
    recs = json.loads(json.dumps(VR.risk_vrp_records(rows), allow_nan=False))
    assert all(r["point_in_time"] is True and r["lookahead"] is None for r in recs)


def test_both_routes_report_the_same_point_in_time_flag(rows):
    d1 = VR.risk_vrp_history_data(rows).diagnostics
    d2 = VR.risk_vrp_history_data(json.loads(json.dumps(VR.risk_vrp_records(rows)))).diagnostics
    assert d1["point_in_time"] is True and d2["point_in_time"] is True
    assert tuple(d1["lookahead"]) == () and tuple(d2["lookahead"]) == ()


def test_a_lookahead_row_marks_the_persisted_history(rows):
    recs = json.loads(json.dumps(VR.risk_vrp_records(rows)))
    recs[2] = dict(recs[2], point_in_time=False, lookahead="full_sample")
    d = VR.risk_vrp_history_data(recs)
    assert d.diagnostics["point_in_time"] is False
    assert tuple(d.diagnostics["lookahead"]) == ("full_sample",)
    assert "not point in time" in d.caption and "full_sample" in d.caption


def test_records_without_the_point_in_time_fields_raise_naming_rows(rows):
    recs = json.loads(json.dumps(VR.risk_vrp_records(rows)))
    for key in ("point_in_time", "lookahead"):
        bad = [dict(r) for r in recs]
        del bad[0][key]
        with pytest.raises(ValueError, match="rows"):
            VR.risk_vrp_history_data(bad)
    bad = [dict(r) for r in recs]
    bad[1]["point_in_time"] = "yes"
    with pytest.raises(ValueError, match="rows"):
        VR.risk_vrp_history_data(bad)
