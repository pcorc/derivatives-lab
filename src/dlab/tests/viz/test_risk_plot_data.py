"""Plot data and figures of ``dlab.viz.risk`` (Phase 8 contract §10.1, §10.2 VR-G12; FG1).

Rows covered:

* ``risk_var_fan_data``: the histogram densities are count / (n_used · width) of the report's own P&L arrays on
  common edges (in-test numpy, rtol 1e-12), each integrates to the in-range fraction; the loss-quantile curve is
  the oracle order statistic at every grid probability; the VaR / ES / CI / Taylor-VaR arrays are the report's
  (wiring, rtol 1e-15); labels are the report's mixed tuple, every numeric field has a unit, arrays are read-only,
  the caption names horizon, scenarios, model, labels and units; bad inputs raise naming the argument;
* **VR-G12** (HP Phase 4 VRP-history template): ``risk_vrp_history_data`` accepts the ``vrp_rows`` result or a
  list of plain JSON-loaded dicts (``risk_vrp_records`` format) with the same field names and labels; the data
  arrays equal the ``VRPRows`` fields (wiring, exact for dates / ints, rtol 1e-15 for floats) and are equal after
  a ``json.dumps`` / ``json.loads`` round trip; the dict route imports no model code (fresh interpreter: no
  ``dlab.volforecast``); malformed rows raise naming ``rows``;
* figures (skip without the [plot] extra): every artist found by ``gid`` draws its data exactly (rtol 1e-15), the
  caption is the data's, categorical hues in fixed order, the PNG saves to ``tmp_path``; a wrong data type raises
  ValueError naming ``d``.

Golden sources: ``dlab.tests._p8_oracle.risk`` loop estimators, in-test numpy; the ``VRPRows`` fields (wiring).

Sources: Phase 8 interface contract §0.5 (FG1, labels), §10.1 (viz/risk.py), §10.2 VR-G12; SPEC_heston_pq_box_rates
§8 Phase 4; catalog HP.C11, HP.C15.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from dlab import measures as M
from dlab.core.result import validate_measure
from dlab.exposure.p_scenarios import var_report
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import risk as O
from dlab.tests.risk.test_shock_adapters import call_book, garch_sample, snapshot
from dlab.viz import risk as VR

@pytest.fixture(scope="module")
def report():
    s = garch_sample(1, 8000, seed=20261208)
    return var_report(call_book(), snapshot(), s, financing="premium")


@pytest.fixture(scope="module")
def fan(report):
    return VR.risk_var_fan_data(report, bins=40)


def _term(tau, iv):
    tau = np.asarray(tau, dtype=float)
    iv = np.asarray(iv, dtype=float)
    return M.MFIVTermStructure(tau=tau, implied_variance=iv, total_variance=iv * tau, status=["ok"] * tau.size,
                               results=(None,) * tau.size,
                               measures={"implied_variance": (M.MODEL_FREE,), "total_variance": (M.MODEL_FREE,)},
                               units={}, diagnostics={})


def vrp_history_rows(n_asof: int = 6):
    """Synthetic VRP monitor rows: weekly asofs, 30 / 58-day expiries, a constant per-session P forecast."""
    from dlab.core.daycount import DAYS_PER_YEAR, SESSIONS_PER_YEAR
    from dlab.volforecast import providers as P
    from dlab.volforecast import vrp

    asofs = [np.datetime64("2026-09-01") + np.timedelta64(7 * i, "D") for i in range(n_asof)]
    prov = P.ConstantVarianceProvider(var_per_session=0.18 ** 2 / SESSIONS_PER_YEAR)
    terms = [_term([30 / DAYS_PER_YEAR, 58 / DAYS_PER_YEAR], [0.036 + 0.002 * i, 0.04 + 0.001 * i])
             for i in range(n_asof)]
    exps = {a: [a + np.timedelta64(30, "D"), a + np.timedelta64(58, "D")] for a in asofs}
    return vrp.vrp_rows(asofs, terms, prov, expiries_by_asof=exps, mfiv_asof_by_asof={a: a for a in asofs})


@pytest.fixture(scope="module")
def rows():
    return vrp_history_rows()


# --------------------------------------------------------------------------------------------- #
# VaR fan
# --------------------------------------------------------------------------------------------- #
def test_fan_densities_are_histograms_of_the_report(report, fan):
    full = report.pnl[np.isfinite(report.pnl)]
    edges = np.linspace(full.min(), full.max(), 41)
    assert_close(fan.edges, edges, rtol=1e-15, atol=1e-15)
    w = np.diff(edges)
    assert_close(fan.density_full, np.histogram(full, bins=edges)[0] / (full.size * w), rtol=1e-12, atol=1e-15)
    assert_close(np.sum(fan.density_full * w), 1.0, rtol=1e-12)
    assert fan.levels == ("A", "B") and fan.density_taylor.shape == (2, 40)
    for i, lev in enumerate(fan.levels):
        t = report.pnl_taylor[lev]
        inside = (t >= edges[0]) & (t <= edges[-1])
        want = np.histogram(t[inside], bins=edges)[0] / (t.size * w)
        assert_close(fan.density_taylor[i], want, rtol=1e-12, atol=1e-15)
        assert fan.diagnostics["taylor_outside_edges"][lev] == int(t.size - np.count_nonzero(inside))
    assert fan.n_used == full.size == report.n_scenarios


def test_fan_quantiles_and_markers(report, fan):
    full = report.pnl
    for j, p in enumerate(fan.probs):
        assert_close(fan.loss_q_full[j], O.var_order_stat(full, float(p)), rtol=1e-12)
        assert_close(fan.loss_q_taylor[0, j], O.var_order_stat(report.pnl_taylor["A"], float(p)), rtol=1e-12)
    assert fan.probs[0] >= 1.0 / fan.n_used and fan.probs[-1] < 0.5 and (np.diff(fan.probs) > 0).all()
    for j, a in enumerate(report.alpha):
        assert_close(fan.alpha[j], a, rtol=1e-15)
        assert_close([fan.var[j], fan.es[j]], [report.var[a], report.es[a]], rtol=1e-15)
        assert_close(fan.var_ci[j], report.var_ci[a], rtol=1e-15)
        for i, lev in enumerate(fan.levels):
            assert_close(fan.var_taylor[i, j], report.var_taylor[lev][a], rtol=1e-15)


def test_fan_labels_units_and_read_only(report, fan):
    assert fan.measures["var"] == ("P", "Q") and fan.measures["loss_q_taylor"] == ("P", "Q")
    for k, labs in fan.measures.items():
        assert hasattr(fan, k)
        for lab in labs:
            validate_measure(lab)
    for name in ("edges", "density_full", "density_taylor", "probs", "loss_q_full", "loss_q_taylor", "alpha",
                 "var", "es", "var_ci", "var_taylor", "n_used", "n_scenarios", "horizon_sessions",
                 "horizon_years", "ci_level", "point_in_time"):
        assert fan.units[name], name
    assert not fan.var.flags.writeable and isinstance(fan.horizon_years, float)
    for piece in ("1 session(s)", "8000 scenarios", "garch11-normal", "P law", "revalued under Q",
                  "financing premium", "currency"):
        assert piece in fan.caption, piece
    assert "Source:" in fan.footer


def test_fan_custom_probs_and_bad_inputs(report):
    d = VR.risk_var_fan_data(report, probs=[0.01, 0.1, 0.3])
    assert_close(d.loss_q_full, [O.var_order_stat(report.pnl, p) for p in (0.01, 0.1, 0.3)], rtol=1e-12)
    with pytest.raises(ValueError, match="result"):
        VR.risk_var_fan_data(np.zeros(3))
    with pytest.raises(ValueError, match="bins"):
        VR.risk_var_fan_data(report, bins=1)
    for bad in ([0.3, 0.1], [0.0, 0.1], [0.1, 0.6], "0.1", []):
        with pytest.raises(ValueError, match="probs"):
            VR.risk_var_fan_data(report, probs=bad)


def test_fan_without_taylor_levels():
    s = garch_sample(1, 300, seed=4)
    r = var_report(call_book(), snapshot(), s, financing="none", taylor_levels=())
    d = VR.risk_var_fan_data(r)
    assert d.levels == () and d.density_taylor.shape == (0, 60) and d.var_taylor.shape == (0, 2)
    assert "density_taylor" not in d.measures


# --------------------------------------------------------------------------------------------- #
# VRP history template (VR-G12)
# --------------------------------------------------------------------------------------------- #
def _assert_equal_to_rows(d, rows):
    assert np.array_equal(d.asof, rows.asof) and np.array_equal(d.expiry, rows.expiry)
    assert np.array_equal(d.n_sessions, rows.n_sessions)
    for c in ("tau", "mfiv", "p_forecast_total", "vrp", "vrp_vol_points"):
        assert_close(getattr(d, c), getattr(rows, c), rtol=1e-15, atol=1e-300, label=c)
    assert d.status == tuple(str(s) for s in rows.status)
    for c in ("tau", "n_sessions", "mfiv", "p_forecast_total", "vrp", "vrp_vol_points"):
        assert d.measures[c] == tuple(rows.measures[c]), c
    assert d.provider_id == rows.provider_id and d.forecast_model_id == rows.forecast_model_id


def test_vr_g12_vrp_rows_route_is_wiring(rows):
    d = VR.risk_vrp_history_data(rows)
    _assert_equal_to_rows(d, rows)
    assert d.tenor_rank.tolist() == [0, 1] * 6 and d.asof_dates.size == 6
    assert d.measures["vrp"] == ("Q-model-free", "P-forecast:constant")
    for name in ("tau", "n_sessions", "mfiv", "p_forecast_total", "vrp", "vrp_vol_points", "tenor_rank"):
        assert d.units[name], name
    assert "VRP history" in d.caption and "vol points" in d.caption and "HP-21" in d.caption


def test_vr_g12_json_round_trip_route_gives_the_same_data(rows):
    recs = VR.risk_vrp_records(rows)
    assert len(recs) == rows.asof.size
    loaded = json.loads(json.dumps(recs, allow_nan=False))
    assert set(loaded[0]) == {"asof", "expiry", "tau", "n_sessions", "mfiv", "p_forecast_total", "vrp",
                              "vrp_vol_points", "status", "provider_id", "forecast_model_id", "measures",
                              "point_in_time", "lookahead"}                           # R3-HV-05
    d = VR.risk_vrp_history_data(loaded)
    _assert_equal_to_rows(d, rows)
    direct = VR.risk_vrp_history_data(rows)
    assert np.array_equal(d.tenor_rank, direct.tenor_rank) and np.array_equal(d.asof_dates, direct.asof_dates)
    assert d.source.startswith("persisted rows")


def test_vr_g12_dict_route_imports_no_model_code(rows, monkeypatch):
    """With ``dlab.volforecast.vrp`` made unimportable, the persisted-row route still builds the same data
    (``import dlab`` loads every subpackage, so the check blocks the import instead of inspecting sys.modules)."""
    recs = json.loads(json.dumps(VR.risk_vrp_records(rows)))
    want = VR.risk_vrp_history_data(rows)
    monkeypatch.setitem(sys.modules, "dlab.volforecast.vrp", None)
    with pytest.raises(ImportError):
        VR.risk_vrp_history_data(rows)                 # the VRPRows route needs the model module ...
    d = VR.risk_vrp_history_data(recs)                 # ... the dict route does not
    assert np.array_equal(d.asof, want.asof) and np.array_equal(d.tenor_rank, want.tenor_rank)
    assert_close(d.vrp, want.vrp, rtol=1e-15, atol=1e-300)


def test_vr_g12_bad_rows_raise_naming_rows(rows):
    recs = json.loads(json.dumps(VR.risk_vrp_records(rows)))
    with pytest.raises(ValueError, match="rows"):
        VR.risk_vrp_history_data([])
    with pytest.raises(ValueError, match="rows"):
        VR.risk_vrp_history_data("rows")
    r0 = dict(recs[0])
    del r0["measures"]
    with pytest.raises(ValueError, match="rows"):
        VR.risk_vrp_history_data([r0] + recs[1:])
    r1 = dict(recs[1])
    r1["measures"] = {k: ["Q"] for k in r1["measures"]}
    with pytest.raises(ValueError, match="rows"):
        VR.risk_vrp_history_data([recs[0], r1])
    r2 = dict(recs[0])
    r2["vrp"] = "high"
    with pytest.raises(ValueError, match="rows"):
        VR.risk_vrp_history_data([r2])
    with pytest.raises(ValueError, match="rows"):
        VR.risk_vrp_history_data(list(reversed(recs)))
    with pytest.raises(ValueError, match="rows"):
        VR.risk_vrp_records(recs)


# --------------------------------------------------------------------------------------------- #
# figures (the [plot] extra)
# --------------------------------------------------------------------------------------------- #
def _mpl():
    mpl = pytest.importorskip("matplotlib")            # the [plot] extra
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _gid(fig, gid):
    found = [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == gid]
    assert found, gid
    return found[0]


def _saved(fig, d, tmp_path, name):
    from matplotlib.figure import Figure

    from dlab.viz.attribution import save_figure

    assert isinstance(fig, Figure)
    text = " ".join(_gid(fig, "caption").get_text().split())
    assert text == " ".join((d.caption + " " + d.footer).split())
    p = save_figure(fig, tmp_path / name)
    assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" and p.stat().st_size > 10_000


def test_plot_risk_var_fan(fan, tmp_path):
    plt = _mpl()
    from matplotlib.colors import to_hex

    from dlab.viz._style import PALETTE

    try:
        fig = VR.plot_risk_var_fan(fan)
        assert_close(_gid(fig, "line:loss_q:full").get_ydata(), fan.loss_q_full, rtol=1e-15)
        for i, lev in enumerate(fan.levels):
            line = _gid(fig, f"line:loss_q:{lev}")
            assert_close(line.get_ydata(), fan.loss_q_taylor[i], rtol=1e-15)
            assert to_hex(line.get_color()) == PALETTE[i]
        bars = [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == "bar:density_full"]
        assert len(bars) == fan.density_full.size
        assert_close([b.get_height() for b in bars], fan.density_full, rtol=1e-15, atol=1e-300)
        for j, a in enumerate(fan.alpha):
            v = _gid(fig, f"line:var:{a:g}")
            assert_close(v.get_xdata()[0], -fan.var[j], rtol=1e-15)
            assert to_hex(v.get_color()) == PALETTE[len(fan.levels) + j]
            assert_close(_gid(fig, f"point:es:{a:g}").get_ydata()[0], fan.es[j], rtol=1e-15)
        _saved(fig, fan, tmp_path, "fan.png")
    finally:
        plt.close("all")


def test_plot_risk_vrp_history(rows, tmp_path):
    plt = _mpl()
    from matplotlib.colors import to_hex

    from dlab.viz._style import PALETTE

    try:
        d = VR.risk_vrp_history_data(rows)
        fig = VR.plot_risk_vrp_history(d)
        for k in range(2):
            line = _gid(fig, f"line:vrp:{k}")
            assert_close(line.get_ydata(), d.vrp_vol_points[d.tenor_rank == k], rtol=1e-15)
            assert to_hex(line.get_color()) == PALETTE[k]
        _saved(fig, d, tmp_path, "vrp.png")
    finally:
        plt.close("all")


@pytest.mark.parametrize("plot", ["plot_risk_var_fan", "plot_risk_vrp_history"])
def test_wrong_data_type_raises_naming_d(plot):
    _mpl()
    with pytest.raises(ValueError, match="d must be"):
        getattr(VR, plot)(np.zeros(3))
