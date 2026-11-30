"""Plot data of ``dlab.viz.volforecast``: V1-V4 (contract §9.1, §9.2 DG-G9 … DG-G11, DG-G12 labels; ERRATA
GV-07, GV-15, GV-23).

Golden source: ``dlab.tests._p8_oracle.dgraph`` (GARCH long-run variance, half-life and E σ²_{t+h}; EWMA weights
and windows; GJR long-run variance and news-impact curve with κ⁻ = ½; the total-variance bridge and the
A-annualized wrong route) and in-test numpy recursions / scipy Black-Scholes. The V1 filtered paths are checked
against the model recursions applied to the builder's own returns (an identity on the data, not a snapshot).
The library-forecast route (``returns=``) is a wiring test paired with the closed-form oracle.

Sources: SPEC_GREEKS §3.9, §4.5 V1-V4, §6 A13; Phase 8 interface contract §0.3 DG4, FG1, §9.2; ERRATA GV-07,
GV-15, GV-23.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import dgraph as O
from dlab.viz import volforecast as V

G9 = {"omega": 1e-6, "alpha": 0.08, "beta": 0.90}
G10 = {"omega": 1e-6, "alpha": 0.03, "gamma": 0.09, "beta": 0.90}
GARCH = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
GJR = {"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": 0.09, "beta[1]": 0.90}
A = 252.0


def _row(d, mid):
    return d.model_ids.index(mid)


# --------------------------------------------------------------------------------------------- #
# V2 term structure (DG-G9)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def term():
    return V.vf_term_structure_data()


def test_dg_g9_garch_term_structure(term):
    i = _row(term, "garch11-normal")
    h = np.array([1, 5, 22, 63, 252])
    assert_close(term.variance[i, h - 1], O.garch_expected_variance(h, v1=2e-4, **G9), rtol=1e-12)
    assert_close(term.variance[i], O.garch_expected_variance_loop(252, v1=2e-4, **G9), rtol=1e-12)
    assert_close(term.long_run_variance[i], O.garch_long_run_variance(**G9), rtol=1e-12)
    assert_close(term.half_life[i], O.garch_half_life(G9["alpha"], G9["beta"]), rtol=1e-12)
    assert_close(math.sqrt(A * term.long_run_variance[i]), O.GOLDENS["DG-G9"].values["ann_vol"], rtol=1e-12)
    assert_close(term.annualized_vol[i], np.sqrt(A * term.variance[i]), rtol=1e-15)
    assert_close(term.total_variance[i], np.cumsum(term.variance[i]), rtol=1e-14)


def test_gjr_persistence_uses_kappa_minus_one_half(term):
    i = _row(term, "gjr11-normal")
    P = G10["alpha"] + 0.5 * G10["gamma"] + G10["beta"]
    assert_close(term.persistence[i], P, rtol=1e-15)
    assert_close(term.long_run_variance[i], O.gjr_long_run_variance(**G10), rtol=1e-12)
    vbar = O.gjr_long_run_variance(**G10)
    h = np.arange(1, 253)
    assert_close(term.variance[i], vbar + P ** (h - 1.0) * (2e-4 - vbar), rtol=1e-12)


def test_ewma_is_flat_and_integrated(term):
    i = _row(term, "ewma")
    assert_close(term.variance[i], 2e-4, rtol=1e-15)
    assert term.persistence[i] == 1.0 and math.isnan(term.long_run_variance[i]) and math.isnan(term.half_life[i])


def test_dg_g9_ewma_weights_of_the_library_consumed_by_track_v():
    from dlab.volforecast.ewma import ewma_weights, ewma_window_stats

    assert_close(ewma_weights(0.94, np.arange(1, 6)), O.ewma_weights(0.94, 5), rtol=1e-12)
    assert_close(float(np.sum(ewma_weights(0.94, np.arange(1, 101)))), O.ewma_weight_sum(0.94, 100), rtol=1e-12)
    for lam in (0.94, 0.97):
        assert_close(ewma_window_stats(lam)["effective_window"], O.ewma_effective_window(lam), rtol=1e-12)


def test_per_model_sigma2_next_mapping():
    d = V.vf_term_structure_data(sigma2_next={"garch11-normal": 1e-4, "gjr11-normal": 3e-4, "ewma": 5e-5},
                                 horizon=10)
    assert_close(d.sigma2_next, [1e-4, 3e-4, 5e-5], rtol=1e-15)
    assert_close(d.variance[0], O.garch_expected_variance(np.arange(1, 11), v1=1e-4, **G9), rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# V1 paths
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def paths():
    return V.vf_paths_data(n=600, seed=21)


def test_v1_filtered_paths_obey_the_model_recursions(paths):
    r = paths.returns
    g = paths.sigma2[_row(paths, "garch11-normal")]
    assert_close(g[1:], 1e-6 + 0.08 * r[:-1] ** 2 + 0.90 * g[:-1], rtol=1e-12)
    j = paths.sigma2[_row(paths, "gjr11-normal")]
    assert_close(j[1:], 1e-6 + (0.03 + 0.09 * (r[:-1] < 0)) * r[:-1] ** 2 + 0.90 * j[:-1], rtol=1e-12)
    e = paths.sigma2[_row(paths, "ewma")]
    assert_close(e[1:], 0.94 * e[:-1] + 0.06 * r[:-1] ** 2, rtol=1e-12)
    nxt = paths.sigma2_next
    assert_close(nxt[_row(paths, "garch11-normal")], 1e-6 + 0.08 * r[-1] ** 2 + 0.90 * g[-1], rtol=1e-12)
    assert_close(nxt[_row(paths, "ewma")], 0.94 * e[-1] + 0.06 * r[-1] ** 2, rtol=1e-12)


def test_v1_generator_path_is_the_gjr_recursion(paths):
    r, s2 = paths.returns, paths.true_sigma2
    assert s2.shape == r.shape
    assert_close(s2[1:], 1e-6 + (0.03 + 0.09 * (r[:-1] < 0)) * r[:-1] ** 2 + 0.90 * s2[:-1], rtol=1e-12)
    assert paths.diagnostics["seed"] == 21 and paths.diagnostics["generator"] == "gjr11-normal"
    assert paths.diagnostics["point_in_time"] is False
    again = V.vf_paths_data(n=600, seed=21)
    assert_close(again.returns, paths.returns, rtol=1e-15)


def test_v1_labels_units_read_only(paths):
    assert paths.measures["returns"] == ("P",) and paths.measures["true_sigma2"] == ("P",)
    assert paths.measures["sigma2"] == ("P-forecast:garch11-normal", "P-forecast:gjr11-normal", "P-forecast:ewma")
    assert_close(paths.sigma, np.sqrt(A * paths.sigma2), rtol=1e-15)
    for f in ("returns", "sigma2", "sigma", "t"):
        assert not getattr(paths, f).flags.writeable and f in paths.units
    sup = V.vf_paths_data(returns=paths.returns[:100])
    assert sup.true_sigma2.size == 0 and "true_sigma2" not in sup.measures


def test_wiring_library_forecast_route_equals_the_closed_form(paths):
    lib = V.vf_term_structure_data(returns=paths.returns, horizon=60)
    closed = V.vf_term_structure_data(sigma2_next=dict(zip(paths.model_ids, paths.sigma2_next)), horizon=60)
    assert lib.route != closed.route
    assert_close(lib.variance, closed.variance, rtol=1e-12)
    assert_close(lib.sigma2_next, paths.sigma2_next, rtol=1e-15)
    i = _row(lib, "garch11-normal")
    assert_close(lib.variance[i], O.garch_expected_variance(np.arange(1, 61), v1=paths.sigma2_next[i], **G9),
                 rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# V3 news impact (DG-G10)
# --------------------------------------------------------------------------------------------- #
def test_dg_g10_gjr_nic():
    eps = (-0.02, -0.01, 0.0, 0.01, 0.02)
    d = V.vf_nic_data({"gjr11-normal": GJR}, eps=eps)
    assert_close(d.nic[0], O.gjr_nic(eps, **G10), rtol=1e-12)
    assert_close(d.baseline_variance[0], O.gjr_long_run_variance(**G10), rtol=1e-12)
    assert_close(d.asymmetry[0], O.GOLDENS["DG-G10"].values["slope_ratio"], rtol=1e-12)


def test_garch_nic_symmetric_and_ewma_at_the_stated_previous_variance():
    d = V.vf_nic_data()
    i, k = _row(d, "garch11-normal"), _row(d, "ewma")
    assert_close(d.asymmetry[i], 1.0, rtol=1e-12)
    assert d.eps.size == 201
    vbar = O.garch_long_run_variance(**G9)
    assert_close(d.nic[i], 1e-6 + 0.08 * d.eps ** 2 + 0.90 * vbar, rtol=1e-12)
    assert_close(d.nic[k], 0.94 * vbar + 0.06 * d.eps ** 2, rtol=1e-12)          # default s² = σ̄² of GARCH
    assert d.diagnostics["sigma2_prev_source"] == "σ̄² of garch11-normal"
    e = V.vf_nic_data({"ewma": {"lam": 0.94}}, eps=[0.0, 0.01], sigma2_prev=1e-4)
    assert_close(e.nic[0], [0.94e-4, 0.94e-4 + 0.06e-4], rtol=1e-12)
    with pytest.raises(ValueError, match="sigma2_prev"):
        V.vf_nic_data({"ewma": {"lam": 0.94}})
    assert math.isnan(V.vf_nic_data(eps=[0.01, 0.02]).asymmetry[0])                # no zero on the grid


# --------------------------------------------------------------------------------------------- #
# V4 forecast value (DG-G11)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def value():
    models = {"garch11-normal": GARCH, "ewma": {"lam": 0.94}, "constant": {"var_per_session": 0.18 ** 2 / A}}
    return V.vf_forecast_value_data(models, sigma2_next=2e-4, S=100.0, K=100.0, r=0.04, q=0.01, sessions=22,
                                    T_cal=30.0 / 365.0)


@pytest.mark.parametrize("mid, key", [("garch11-normal", "garch"), ("ewma", "ewma"), ("constant", "const")])
def test_dg_g11_bridge(value, mid, key):
    g = O.recompute_golden("DG-G11")[key]
    i = _row(value, mid)
    assert_close(value.total_variance[i], g["tv"], rtol=1e-10)
    assert_close(value.sigma_bs[i], g["sigma_bs"], rtol=1e-10)
    assert_close(value.price[i], g["call"], rtol=1e-10)
    assert_close(value.sigma_a_annualized[i], g["sigma_a_annualized"], rtol=1e-10)
    assert_close(value.price_a_annualized[i], g["call_a_annualized"], rtol=1e-10)
    assert_close(value.sigma_bs[i] ** 2 * value.T_cal, value.total_variance[i], rtol=1e-14)   # GV-23


def test_v4_greeks_are_black_scholes_at_sigma_bs(value):
    S, K, r, q, T = 100.0, 100.0, 0.04, 0.01, 30.0 / 365.0
    s = value.sigma_bs
    d1 = (math.log(S / K) + (r - q + 0.5 * s ** 2) * T) / (s * math.sqrt(T))
    assert_close(value.delta, math.exp(-q * T) * norm.cdf(d1), rtol=1e-12)
    assert_close(value.vega, S * math.exp(-q * T) * norm.pdf(d1) * math.sqrt(T), rtol=1e-12)


def test_v4_labels_are_mixed_with_q(value):
    labs = ("P-forecast:garch11-normal", "P-forecast:ewma", "P-forecast:constant")
    assert value.measures["total_variance"] == labs and value.measures["sigma_bs"] == labs
    assert value.measures["price"] == (*labs, "Q") and value.measures["delta"] == (*labs, "Q")
    assert "GV-15" in value.caption and value.sessions == 22


def test_default_v4_models_and_t_cal():
    d = V.vf_forecast_value_data()
    assert d.model_ids == ("garch11-normal", "gjr11-normal", "ewma", "constant")
    assert_close(d.T_cal, 30.0 / 365.0, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("models", [{"egarch11-normal": {"omega": 1.0}}, {}, "garch", {"ewma": {"lam": 1.2}},
                                    {"garch11-normal": {"omega": 1e-6, "alpha[1]": 0.5, "beta[1]": 0.6}},
                                    {"garch11-normal": {"omega": 1e-6}}])
def test_bad_models(models):
    with pytest.raises(ValueError, match="models|params"):
        V.vf_term_structure_data(models)


def test_bad_settings():
    with pytest.raises(ValueError, match="returns"):
        V.vf_paths_data(returns=[0.01, float("nan"), 0.0])
    with pytest.raises(ValueError, match="horizon"):
        V.vf_term_structure_data(horizon=0)
    with pytest.raises(ValueError, match="sigma2_next"):
        V.vf_term_structure_data(sigma2_next={"garch11-normal": 1e-4})
    with pytest.raises(ValueError, match="sigma2_next"):
        V.vf_term_structure_data(sigma2_next=-1e-4)
    with pytest.raises(ValueError, match="sessions"):
        V.vf_forecast_value_data(sessions=0)
    with pytest.raises(ValueError, match="T_cal"):
        V.vf_forecast_value_data(T_cal=0.0)
    with pytest.raises(ValueError, match="right"):
        V.vf_forecast_value_data(right="both")
    with pytest.raises(ValueError, match="generator"):
        V.vf_paths_data(generator="ewma")
    with pytest.raises(ValueError, match="n"):
        V.vf_paths_data(n=True)
    with pytest.raises(ValueError, match="eps"):
        V.vf_nic_data(eps=[0.0, float("inf")])
    with pytest.raises(ValueError, match="annualization"):
        V.vf_term_structure_data(annualization=0.0)
