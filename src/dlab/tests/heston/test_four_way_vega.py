"""HE6 / HE-G5 / HE-G6: ``heston.vega_report`` and ``HestonVegaReport`` (Phase 7 contract §0.3 HE6, §4.1, §4.2).

- The four-way vega {dV/dv0, dV/dtheta*, dV/drho, dV/dxi} plus dkappa, vega_sqrt_v0, d_sqrt_theta,
  parallel_var, parallel_vol, epsilon, rho_r, rho_b at the HE-G5 point against the ``_p7_oracle`` central
  differences of an independent GL Lewis pricer (rtol 2e-6).
- dv0 / dtheta against the analytic CF derivatives (D and C/theta) on the same nodes
  (``diagnostics["dv0_analytic"]``) and the oracle's own analytic Lewis derivatives.
- HE-G6 (opt-in [X]): Heston-implied vol and the BS vega at it (rtol 1e-8); NaN without the flag;
  ``GreekVector.vega`` unchanged; no new VEGA_KINDS entry.
- Units and vega kinds carried in the result (HP-28), labels, R1, read-only fields, P params refused.
"""
from __future__ import annotations

import math
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core.result import VEGA_KINDS
from dlab.models import heston
from dlab.models.heston import HestonParams, HestonVegaReport
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc

PT = orc.G5_POINT
P5 = HestonParams(**{k: PT[k] for k in orc.PARAM_NAMES})
K5 = np.array(PT["K"])
G5 = orc.GOLDENS["HE-G5"].values
G6 = orc.GOLDENS["HE-G6"].values
FIELDS = ("price", "dv0", "dtheta", "drho", "dxi", "dkappa", "vega_sqrt_v0", "d_sqrt_theta", "parallel_var",
          "parallel_vol", "epsilon", "rho_r", "rho_b", "model_iv", "bs_vega_at_model_iv")


def _report(**kw):
    return heston.vega_report(PT["S"], K5, PT["T"], PT["r"], PT["q"], params=P5, **kw)


@pytest.mark.crossval
def test_four_way_vega_matches_oracle_fd():
    rep = _report()
    assert isinstance(rep, HestonVegaReport)
    assert_close(rep.price, G5["price"], rtol=1e-12)
    for name in ("dv0", "dtheta", "drho", "dxi", "dkappa", "vega_sqrt_v0", "d_sqrt_theta", "parallel_var",
                 "parallel_vol", "epsilon", "rho_r", "rho_b"):
        assert_close(getattr(rep, name), G5[name], rtol=2e-6, label=name)
    assert np.all(np.isnan(rep.model_iv)) and np.all(np.isnan(rep.bs_vega_at_model_iv))


@pytest.mark.crossval
def test_analytic_cf_derivatives_cross_check():
    rep = _report()
    d = rep.diagnostics
    # same nodes: analytic vs bumped
    assert_close(d["dv0_analytic"], rep.dv0, rtol=1e-6, label="dv0 analytic vs bump")
    assert_close(d["dtheta_analytic"], rep.dtheta, rtol=1e-6, label="dtheta analytic vs bump")
    # against the oracle's own analytic Lewis derivatives (independent contour and nodes)
    assert_close(d["dv0_analytic"], G5["dv0_analytic"], rtol=1e-9)
    assert_close(d["dtheta_analytic"], G5["dtheta_analytic"], rtol=1e-9)
    assert d["dv0_analytic_max_abs_gap"] < 1e-4 and d["dtheta_analytic_max_abs_gap"] < 1e-4


@pytest.mark.crossval
def test_put_analytic_derivatives_equal_calls():
    rep_c = _report()
    rep_p = heston.vega_report(PT["S"], K5, PT["T"], PT["r"], PT["q"], "put", params=P5)
    assert_close(rep_p.diagnostics["dv0_analytic"], rep_c.diagnostics["dv0_analytic"], rtol=1e-12)
    assert_close(rep_p.dv0, rep_c.dv0, rtol=1e-8)
    assert_close(rep_p.price, rep_c.price - PT["S"] * math.exp(-PT["q"] * PT["T"])
                 + K5 * math.exp(-PT["r"] * PT["T"]), atol=1e-12)


def test_wiring_report_equals_price_grid_greeks():
    rep = _report()
    g = heston.price_grid(PT["S"], K5, PT["T"], PT["r"], PT["q"], params=P5, greeks=True).greeks
    assert_close(rep.vega_sqrt_v0, g.vega, rtol=1e-15, atol=1e-15)
    assert_close(rep.rho_r, g.rho, rtol=1e-15, atol=1e-15)
    assert_close(rep.epsilon, g.epsilon, rtol=1e-15, atol=1e-15)
    for name in ("dv0", "dtheta", "drho", "dxi", "dkappa", "d_sqrt_theta", "parallel_var", "parallel_vol",
                 "rho_b"):
        assert_close(getattr(rep, name), g.extras[name], rtol=1e-15, atol=1e-15, label=name)


@pytest.mark.crossval
def test_he_g6_bs_vega_at_model_iv():
    rep = _report(include_bs_vega=True)
    assert_close(rep.model_iv, G6["model_iv"], rtol=1e-8)
    assert_close(rep.bs_vega_at_model_iv, G6["bs_vega_at_model_iv"], rtol=1e-8)
    # independent check: BS vega of the oracle at the reported vol
    for k, s, v in zip(K5, rep.model_iv, rep.bs_vega_at_model_iv):
        assert_close(v, float(orc.bs_vega(PT["S"], k, PT["T"], PT["r"], PT["q"], s)), rtol=1e-10)
    # GreekVector.vega keeps its kind and value (the BS vega is a separate field)
    g = heston.price_grid(PT["S"], K5, PT["T"], PT["r"], PT["q"], params=P5, greeks=True).greeks
    assert g.vega_kind == "sqrt_v0"
    assert_close(rep.vega_sqrt_v0, g.vega, rtol=1e-15)
    assert rep.vega_kinds["bs_vega_at_model_iv"] == "sigma"
    assert rep.vega_kinds["vega_sqrt_v0"] == "sqrt_v0"
    assert list(np.ravel(rep.diagnostics["model_iv_code"])) == ["ok"] * 3


def test_vega_kinds_pin_unchanged():
    assert VEGA_KINDS == ("sigma", "sqrt_v0", "normal_sigma")
    rep = _report()
    assert set(rep.vega_kinds) == set(FIELDS)
    assert all(v is None or v in VEGA_KINDS for v in rep.vega_kinds.values())


def test_units_labels_and_read_only():
    rep = _report()
    assert rep.measure == "Q-model:heston"
    assert isinstance(rep.units, MappingProxyType) and isinstance(rep.vega_kinds, MappingProxyType)
    for f in FIELDS:
        assert isinstance(rep.units[f], str) and rep.units[f], f
        arr = getattr(rep, f)
        assert arr.shape == (3,) and not arr.flags.writeable, f
    with pytest.raises((AttributeError, TypeError)):
        rep.units["dv0"] = "x"
    with pytest.raises(AttributeError):
        rep.dv0 = 1.0
    assert "per 1.00" in rep.units["dv0"] and "sqrt" in rep.units["vega_sqrt_v0"]


def test_r1_scalar_and_grid():
    s = heston.vega_report(100.0, 100.0, 0.5, 0.03, 0.01, params=P5, include_bs_vega=True)
    for f in FIELDS:
        assert isinstance(getattr(s, f), float), f
    assert isinstance(s.diagnostics["dv0_analytic"], float)
    assert isinstance(s.diagnostics["quad_converged"], bool)
    g = heston.vega_report(np.array([[95.0], [105.0]]), np.array([90.0, 110.0]), 0.5, 0.03, 0.01, params=P5)
    assert all(getattr(g, f).shape == (2, 2) for f in FIELDS)


@pytest.mark.replication
def test_xi_zero_report_closed_forms():
    p = orc.G4_POINT
    want = orc.xi0_closed_forms(p["S"], p["K"], p["T"], p["r"], p["q"], p["kappa"], p["theta"], p["v0"])
    hp = HestonParams(kappa=p["kappa"], theta=p["theta"], xi=0.0, rho=-0.6, v0=p["v0"])
    rep = heston.vega_report(p["S"], p["K"], p["T"], p["r"], p["q"], params=hp, include_bs_vega=True)
    assert_close(rep.diagnostics["dv0_analytic"], want["dv0"], rtol=1e-12)
    assert_close(rep.diagnostics["dtheta_analytic"], want["dtheta"], rtol=1e-12)
    assert_close(rep.dv0, want["dv0"], rtol=1e-6)
    assert_close(rep.model_iv, want["sigma_bar"], rtol=1e-9)


def test_p_labelled_params_raise_naming_params():
    p = P5.to_p(0.5, provenance="test")
    with pytest.raises(ValueError, match="params"):
        heston.vega_report(100.0, 100.0, 0.5, 0.03, 0.01, params=p)
    with pytest.raises(ValueError, match="include_bs_vega"):
        heston.vega_report(100.0, 100.0, 0.5, 0.03, 0.01, params=P5, include_bs_vega=1)
