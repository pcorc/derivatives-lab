"""Tests of the GARCH fit diagnostics gallery chart (dlab.viz._gallery.garch_diagnostics).

Goldens are independent: densities from the closed-form unit-variance t / normal written here, quantiles from
scipy.stats, the ACF and Ljung-Box statistic from a direct computation in this file; parameter recovery and residual
moments are Monte Carlo band statements (assert_mc_within, Bonferroni).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.viz._gallery.garch_diagnostics import (
    GlGarchDiagnosticsData, gl_garch_diagnostics_data, plot_gl_garch_diagnostics,
)


@pytest.fixture(scope="module")
def default_data() -> GlGarchDiagnosticsData:
    return gl_garch_diagnostics_data()


def _std_t_pdf(z: np.ndarray, nu: float) -> np.ndarray:
    c = math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) / math.sqrt(math.pi * (nu - 2))
    return c * (1.0 + z ** 2 / (nu - 2)) ** (-(nu + 1) / 2)


def _acf(x: np.ndarray, L: int) -> np.ndarray:
    y = x - x.mean()
    den = float(np.sum(y * y))
    return np.array([float(np.sum(y[k:] * y[:-k])) / den for k in range(1, L + 1)])


def test_labels_units_and_shapes(default_data):
    d = default_data
    assert d.measure == "P"
    assert d.model_id == "garch11-t"
    assert d.param_names == ("omega", "alpha[1]", "beta[1]", "nu")
    assert d.std_resid.shape == (d.n,) and d.qq_sample.shape == (d.n,)
    assert d.acf_sq.shape == (d.nlags,) and d.lags.shape == (d.nlags,)
    assert d.converged
    for name in ("std_resid", "fitted_params", "acf_sq", "lb_stat", "omega", "n"):
        assert d.units[name]
    assert not d.std_resid.flags.writeable


def test_density_matches_closed_form(default_data):
    d = default_data
    nu_hat = float(d.fitted_params[-1])
    assert_close(d.density_fitted, _std_t_pdf(d.z_grid, nu_hat), rtol=1e-10, atol=1e-14)
    assert_close(d.density_normal, np.exp(-0.5 * d.z_grid ** 2) / math.sqrt(2 * math.pi), rtol=1e-10, atol=1e-14)
    # the fitted density integrates to ~1 on the grid (trapezoid written out: numpy 1.26 / 2.x neutral)
    y, x = d.density_fitted, d.z_grid
    assert_close(float(np.sum((y[1:] + y[:-1]) * np.diff(x)) / 2), 1.0, atol=5e-3)


def test_qq_quantiles_match_scipy(default_data):
    d = default_data
    nu_hat = float(d.fitted_params[-1])
    p = (np.arange(1, d.n + 1) - 0.5) / d.n
    expected = stats.t.ppf(p, nu_hat) * math.sqrt((nu_hat - 2) / nu_hat)
    assert_close(d.qq_theoretical, expected, rtol=1e-8, atol=1e-10)
    assert np.all(np.diff(d.qq_sample) >= 0)


def test_acf_and_ljung_box_match_independent_computation(default_data):
    d = default_data
    z2 = np.asarray(d.std_resid) ** 2
    rho = _acf(z2, d.nlags)
    assert_close(d.acf_sq, rho, atol=1e-12)
    n = d.n
    q = n * (n + 2) * float(np.sum(rho ** 2 / (n - np.arange(1, d.nlags + 1))))
    assert_close(d.lb_stat, q, rtol=1e-10)
    assert_close(d.lb_pvalue, float(stats.chi2.sf(q, d.nlags)), rtol=1e-8, atol=1e-14)
    assert_close(d.acf_band, 1.96 / math.sqrt(n), rtol=1e-12)


@pytest.mark.parametrize("dist", ["normal", "t"])
def test_parameter_recovery_within_se_bands(dist):
    d = gl_garch_diagnostics_data(dist=dist, seed=11)
    assert d.converged
    # QMLE recovery is a band statement (ERRATA GV-27): Bonferroni over the k parameters
    assert_mc_within(d.fitted_params, d.fitted_se, d.true_params, n_tests=len(d.param_names), alpha=0.01,
                     label=f"garch11-{dist} recovery")
    assert_close(d.persistence_fitted, d.persistence_true, atol=0.03)


def test_std_resid_mean_zero_unit_variance():
    nu = 6.0
    cells = [("normal", 3.0), ("t", 3.0 + 6.0 / (nu - 4.0))]      # kurtosis of z: 3, 3 + 6/(nu - 4)
    gens = independent_seeds(len(cells))
    n_tests = 2 * len(cells)
    for (dist, kurt), g in zip(cells, gens):
        d = gl_garch_diagnostics_data(dist=dist, nu=nu, seed=g)
        n = d.n
        assert_mc_within(d.resid_mean, 1.0 / math.sqrt(n), 0.0, n_tests=n_tests, label=f"{dist} mean")
        # SE of the sample variance of iid z: sqrt((kurt - 1)/n); a small floor for the fit-induced dependence
        assert_mc_within(d.resid_var, math.sqrt((kurt - 1.0) / n), 1.0, n_tests=n_tests, abs_floor=0.01,
                         label=f"{dist} variance")


def test_seed_reproducible_and_seed_sensitive():
    a = gl_garch_diagnostics_data(seed=5, n=1000, nlags=10)
    b = gl_garch_diagnostics_data(seed=5, n=1000, nlags=10)
    c = gl_garch_diagnostics_data(seed=6, n=1000, nlags=10)
    assert_close(a.std_resid, b.std_resid, atol=1e-12)
    assert_close(a.fitted_params, b.fitted_params, rtol=1e-12)
    assert float(np.max(np.abs(a.std_resid - c.std_resid))) > 1e-3


@pytest.mark.parametrize("kw", [
    {"omega": 0.0}, {"omega": -1e-6}, {"alpha": -0.1}, {"beta": -0.1}, {"alpha": 0.2, "beta": 0.8},
    {"nu": 2.0}, {"dist": "skewt"}, {"n": 100}, {"nlags": 0}, {"nlags": 1000}, {"n": 2000.0},
    {"omega": float("nan")}, {"alpha": True},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_garch_diagnostics_data(**kw)


def test_normal_ignores_nu():
    d = gl_garch_diagnostics_data(dist="normal", nu=1.0, n=1000, nlags=10)
    assert d.model_id == "garch11-normal"
    assert math.isnan(d.nu)


def test_render_has_labelled_axes(default_data):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_garch_diagnostics(default_data)
    try:
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == 4
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title().strip()
            assert "(" in ax.get_xlabel() and "(" in ax.get_ylabel()
    finally:
        plt.close(fig)


def test_seed_none_records_the_drawn_seed():
    d = gl_garch_diagnostics_data(seed=None, n=1000, nlags=10)
    assert d.diagnostics["seed_drawn"] is True
    assert isinstance(d.diagnostics["seed"], int)
    assert f"seed {d.diagnostics['seed']} drawn" in d.caption
    # the recorded seed reproduces the run
    e = gl_garch_diagnostics_data(seed=d.diagnostics["seed"], n=1000, nlags=10)
    assert_close(d.std_resid, e.std_resid, atol=1e-12)


def _patched_fit(monkeypatch, *, nonfinite: bool):
    import dataclasses

    from dlab.volforecast import garch
    real_fit = garch.fit

    def fake_fit(returns, spec, **kw):
        f = real_fit(returns, spec, **kw)
        diag = {**dict(f.diagnostics), "code": "optimizer_nonfinite" if nonfinite else "not_converged"}
        if not nonfinite:
            return dataclasses.replace(f, converged=False, diagnostics=diag)
        nan_map = {k: math.nan for k in f.params}
        return dataclasses.replace(f, converged=False, params=nan_map, se=dict(nan_map), se_robust=dict(nan_map),
                                   se_nonrobust=dict(nan_map),
                                   std_resid=np.full(np.shape(f.std_resid), np.nan), persistence=math.nan,
                                   diagnostics=diag)

    monkeypatch.setattr(garch, "fit", fake_fit)


def test_nonconverged_fit_is_flagged(monkeypatch):
    _patched_fit(monkeypatch, nonfinite=False)
    d = gl_garch_diagnostics_data(n=1000, nlags=10)
    assert not d.converged
    assert d.diagnostics["code"] == "not_converged"
    assert "DID NOT CONVERGE" in d.caption


def test_nonfinite_fit_gives_nan_not_plausible_numbers(monkeypatch):
    _patched_fit(monkeypatch, nonfinite=True)
    d = gl_garch_diagnostics_data(n=1000, nlags=10)
    assert not d.converged
    assert d.diagnostics["code"] == "optimizer_nonfinite"
    for arr in (d.density_fitted, d.qq_theoretical, d.acf_sq, d.fitted_params):
        assert np.all(np.isnan(arr))
    for v in (d.lb_stat, d.lb_pvalue, d.resid_mean, d.resid_var):
        assert math.isnan(v)
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_garch_diagnostics(d)
    try:
        assert "DID NOT CONVERGE" in fig._suptitle.get_text()
    finally:
        plt.close(fig)
