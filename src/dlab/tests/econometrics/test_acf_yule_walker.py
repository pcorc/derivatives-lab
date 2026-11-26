"""``timeseries_tests.acovf`` / ``acf`` / ``levinson_durbin`` / ``yule_walker`` (contract EC1, §3.1, §3.2 G-YW;
RF8 consumer rules) [M].

The ACF and Yule-Walker live in econometrics once (EC1); ``dlab.roughvol`` consumes them (the AR benchmark of
RF8 and ``acf_bartlett``; ERRATA RV-06: AR(p) has p lags; RV-20: the Bartlett SE uses rho_1..rho_{k-1}).

Golden G-YW ("Derived"; recomputed by ``_p6_oracle.econ`` in the test, the printed digits are documentation):
* AR(2) phi (0.5, -0.3): the closed-form ACF rho_1 0.384615384615385, rho_2 -0.107692307692308
  (``O.ar2_acf``); Levinson-Durbin on that ACF recovers phi exactly (rtol 1e-12);
* y = [1, 2, 3, 4, 5, 4, 3, 2, 1, 2]: biased acov (1.61, 0.991, 0.072, -0.707); p 1 phi 0.61552795; p 2 phi
  (0.94667082, -0.53798185), sigma2 0.710583914848; p 3 phi (0.76343768, -0.21555189, -0.34059353);
* Levinson-Durbin = ``numpy.linalg.solve`` on the Toeplitz system (in-test scipy), sigma2 = gamma_0 - phi'gamma.

Sources: Phase 6 interface contract §0.3 EC1, §0.5 (label table: YuleWalker "P"), RF8 (YW condition warning),
§3.1, §3.2 (G-YW row); ERRATA RV-06, RV-20; Brockwell and Davis (1991) §5.1-5.2 (Durbin-Levinson).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy import linalg

from dlab.data import ReturnSeries
from dlab.econometrics import timeseries_tests as ts
from dlab.econometrics.timeseries_tests import YuleWalker, acf, acovf, levinson_durbin, yule_walker
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ as O

Y = O.fixture_yw()
G = O.GOLDENS["G-YW"].values


# --------------------------------------------------------------------------------------------- #
# autocovariance and ACF
# --------------------------------------------------------------------------------------------- #
def test_g_yw_biased_acov_and_acf():
    g = acovf(Y, 3)
    assert isinstance(g, np.ndarray) and g.shape == (4,)
    assert_close(g, O.acovf(Y, 3), rtol=1e-12, atol=1e-15, label="acov")
    assert_close(g, G["acov_0_3"], rtol=1e-11, atol=1e-15, label="stored golden")
    r = acf(Y, 3)
    assert_close(r[0], 1.0, rtol=1e-15)
    assert_close(r, O.acf(Y, 3), rtol=1e-12, atol=1e-15, label="acf")


@pytest.mark.parametrize("fixture", ["lb", "archlm", "kpss"])
@pytest.mark.parametrize("demean", [True, False])
def test_acovf_and_acf_equal_the_oracle_loops(fixture, demean):
    x = getattr(O, f"fixture_{fixture}")()
    L = min(12, x.size - 1)
    assert_close(acovf(x, L, demean=demean), O.acovf(x, L, demean=demean), rtol=1e-12, atol=1e-15)
    assert_close(acf(x, L, demean=demean), O.acf(x, L, demean=demean), rtol=1e-12, atol=1e-15)


def test_acf_denominator_is_the_sum_of_squared_deviations():
    """rho_k = sum_{t>k} z_t z_{t-k} / sum z_t^2 with z = x - xbar (contract §3.1), by an in-test numpy route."""
    x = O.fixture_lb()
    z = x - x.mean()
    expect = np.array([1.0] + [float(z[k:] @ z[:-k]) / float(z @ z) for k in range(1, 8)])
    assert_close(acf(x, 7), expect, rtol=1e-13, atol=1e-15)
    assert_close(acf(x, 0), [1.0], rtol=1e-15)


def test_acovf_full_length_and_returns_fresh_arrays():
    x = O.fixture_kpss()
    g = acovf(x, x.size - 1)
    assert g.shape == (x.size,)
    assert_close(g, O.acovf(x, x.size - 1), rtol=1e-11, atol=1e-14)
    g[0] = -1.0
    assert acovf(x, 2)[0] > 0.0


def test_acf_accepts_a_series_and_acovf_of_a_constant_is_zero():
    dates = np.arange("2022-01-03", "2022-02-22", dtype="datetime64[D]")
    x = O.fixture_lb()
    assert_close(acf(ReturnSeries(dates, 0.01 * x), 5), acf(0.01 * x, 5), rtol=1e-15)
    assert_close(acovf(np.full(20, 2.5), 3), np.zeros(4), atol=1e-28)
    # not demeaned, a constant has the biased ACF (n - k)/n (fewer products at lag k, same divisor n)
    assert_close(acf(np.full(20, 2.5), 3, demean=False), (20.0 - np.arange(4.0)) / 20.0, rtol=1e-15)


@pytest.mark.parametrize("func", [acovf, acf])
@pytest.mark.parametrize("x", [np.append(Y[:-1], np.nan), np.append(Y[:-1], np.inf), np.vstack([Y, Y]), Y > 2,
                               None, "abc", np.array([], dtype=float)])
def test_x_refusals(func, x):
    with pytest.raises(ValueError, match="x"):
        func(x, 1)


@pytest.mark.parametrize("func", [acovf, acf])
@pytest.mark.parametrize("nlags", [-1, 10, 1.0, True, None])
def test_nlags_refusals(func, nlags):
    with pytest.raises(ValueError, match="nlags"):
        func(Y, nlags)


@pytest.mark.parametrize("func", [acovf, acf])
def test_demean_must_be_a_bool(func):
    with pytest.raises(ValueError, match="demean"):
        func(Y, 2, demean="yes")


def test_acf_of_a_constant_series_raises():
    with pytest.raises(ValueError, match="x"):
        acf(np.full(30, 1.7), 3)


# --------------------------------------------------------------------------------------------- #
# Levinson-Durbin
# --------------------------------------------------------------------------------------------- #
def test_g_yw_levinson_recovers_the_ar2_coefficients():
    """AR(2) phi (0.5, -0.3): Levinson-Durbin on the closed-form ACF returns phi, sigma2 = 1 - phi'rho and
    the pacf (rho_1, phi_2)."""
    rho = O.ar2_acf(0.5, -0.3, 2)
    assert_close(rho[1:], G["ar2_rho_1_2"], rtol=1e-12, label="oracle ACF (documentation)")
    phi, s2, pacf = levinson_durbin(rho, 2)
    assert_close(phi, [0.5, -0.3], rtol=1e-12, label="phi")
    assert_close(s2, 1.0 - float(phi @ rho[1:]), rtol=1e-12, label="sigma2")
    assert_close(pacf, [rho[1], -0.3], rtol=1e-12, label="pacf")
    assert isinstance(s2, float) and phi.shape == (2,) and pacf.shape == (2,)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_levinson_equals_the_toeplitz_solve(p):
    g = O.acovf(Y, p)
    phi, s2, _ = levinson_durbin(g, p)
    phi_ts = np.linalg.solve(linalg.toeplitz(g[:p]), g[1:p + 1])
    assert_close(phi, phi_ts, rtol=1e-12, atol=1e-15, label="phi vs Toeplitz solve")
    assert_close(s2, float(g[0] - phi_ts @ g[1:p + 1]), rtol=1e-12, label="sigma2 identity")
    ld = O.levinson_durbin(g, p)
    assert_close(phi, ld[0], rtol=1e-12, atol=1e-15, label="oracle recursion")


def test_levinson_ignores_extra_entries_and_matches_the_oracle_on_a_long_ar_fit():
    x = O.fixture_archlm()
    g = O.acovf(x, 12)
    for p in (1, 5, 10, 12):
        phi, s2, pacf = levinson_durbin(g, p)
        o_phi, o_s2, o_pacf = O.levinson_durbin(g, p)
        assert_close(phi, o_phi, rtol=1e-10, atol=1e-13, label=f"phi p {p}")
        assert_close(s2, o_s2, rtol=1e-12, label=f"sigma2 p {p}")
        assert_close(pacf, o_pacf, rtol=1e-10, atol=1e-13, label=f"pacf p {p}")


@pytest.mark.parametrize("acov, p, name", [
    (np.array([[1.0, 0.5]]), 1, "acov"), (np.array([1.0, np.nan, 0.1]), 2, "acov"),
    (np.array([1.0, np.inf]), 1, "acov"), (np.array([1.0, 0.5]), 2, "acov"), (np.array([0.0, 0.0]), 1, "acov"),
    (np.array([-1.0, 0.2]), 1, "acov"), (np.array([1.0, 0.99, 0.0]), 2, "acov"),
    (np.array([1.0, 0.5]), 0, "p"), (np.array([1.0, 0.5]), 1.0, "p"), (np.array([1.0, 0.5]), True, "p"),
    (None, 1, "acov"), (np.array([True, False]), 1, "acov"),
])
def test_levinson_refusals(acov, p, name):
    """Includes a non-positive-definite Toeplitz acov (1, 0.99, 0): reflection kappa_2 = -49.25, sigma2 < 0."""
    with pytest.raises(ValueError, match=name):
        levinson_durbin(acov, p)


# --------------------------------------------------------------------------------------------- #
# Yule-Walker
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("p", [1, 2, 3])
def test_g_yw_fixture_fits(p):
    res = yule_walker(Y, p)
    ora = O.yule_walker(Y, p)
    assert isinstance(res, YuleWalker)
    assert_close(res.phi, ora["phi"], rtol=1e-12, atol=1e-15, label="phi")
    assert_close(res.sigma2, ora["sigma2"], rtol=1e-12, label="sigma2")
    assert_close(res.acov, ora["acov"], rtol=1e-12, atol=1e-15, label="acov")
    assert_close(res.mean, ora["mean"], rtol=1e-15)
    g = G[f"p{p}"]
    assert_close(res.phi, g["phi"], rtol=1e-11, label="stored golden phi")
    assert_close(res.sigma2, g["sigma2"], rtol=1e-11, label="stored golden sigma2")
    assert_close(res.pacf, G["pacf_1_3"][:p], rtol=1e-11, label="pacf")
    assert res.p == p and res.nobs == 10 and res.demean is True
    assert res.phi.shape == (p,)                 # ERRATA RV-06: AR(p) has p lag coefficients


def test_yule_walker_demean_false_and_the_series_label():
    res = yule_walker(Y, 2, demean=False)
    ora = O.yule_walker(Y, 2, demean=False)
    assert_close(res.phi, ora["phi"], rtol=1e-12, atol=1e-15)
    assert res.mean == 0.0 and res.demean is False
    dates = np.arange("2022-01-03", "2022-01-13", dtype="datetime64[D]")
    assert yule_walker(ReturnSeries(dates, 0.01 * Y, measure="Q"), 1).measure == "Q"
    assert yule_walker(Y, 1).measure == "P"
    assert yule_walker(Y, 1, measure="traded").measure == "P"
    with pytest.raises(ValueError, match="measure"):
        yule_walker(ReturnSeries(dates, 0.01 * Y, measure="Q"), 1, measure="P")


def test_yule_walker_result_object():
    res = yule_walker(Y, 2)
    assert dataclasses.is_dataclass(res) and res.__dataclass_params__.frozen
    assert res.__dataclass_params__.eq is False
    for f in ("phi", "acov", "pacf"):
        assert not getattr(res, f).flags.writeable, f
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.sigma2 = 0.0  # type: ignore[misc]
    for f in ("phi", "pacf", "sigma2", "acov", "mean", "p", "nobs"):
        assert f in res.units and res.units[f], f
    assert isinstance(res.sigma2, float) and isinstance(res.mean, float)
    with pytest.raises(TypeError):
        res.diagnostics["x"] = 1  # type: ignore[index]


def test_yule_walker_toeplitz_conditioning_diagnostics():
    """RF8 / spec §6.6: the Toeplitz eigenvalues and condition number of the p x p autocovariance matrix (in-test
    scipy eigvalsh) and the largest |reflection coefficient|."""
    p = 3
    res = yule_walker(Y, p)
    ev = linalg.eigvalsh(linalg.toeplitz(O.acovf(Y, p)[:p]))
    d = res.diagnostics
    assert_close([d["toeplitz_min_eig"], d["toeplitz_max_eig"]], [ev[0], ev[-1]], rtol=1e-12)
    assert_close(d["toeplitz_cond"], ev[-1] / ev[0], rtol=1e-12)
    assert_close(d["max_abs_pacf"], np.max(np.abs(G["pacf_1_3"])), rtol=1e-11)
    assert d["near_unit_root"] is False and "code" not in d


def test_yule_walker_flags_a_near_unit_root_window():
    """x_t = sin(pi t / (n + 1)), t = 1..n, n 3000, not demeaned: rho_1 = cos(pi / (n + 1)) exactly, so
    1 - kappa_1 = 5.5e-7 < 1e-6 (RF8 rule) and the flag is set; the coefficient itself still equals the closed
    form."""
    n = 3000
    t = np.arange(1, n + 1, dtype=float)
    x = np.sin(math.pi * t / (n + 1))
    res = yule_walker(x, 1, demean=False)
    assert_close(res.phi[0], math.cos(math.pi / (n + 1)), rtol=1e-12)
    assert res.diagnostics["near_unit_root"] is True
    assert res.diagnostics["max_abs_pacf"] >= 1.0 - 1e-6


def test_yule_walker_breakdown_gives_nan_with_a_code(monkeypatch):
    """A Levinson-Durbin breakdown (sigma2 <= 0 in rounding) never raises on data: NaN phi / pacf / sigma2 with
    diagnostics code "acov_not_positive_definite" (unreachable numerics -> NaN + diagnostic)."""
    def broken(acov, p):
        raise ValueError("acov is not positive definite (injected)")

    monkeypatch.setattr(ts, "levinson_durbin", broken)
    res = ts.yule_walker(Y, 2)
    assert np.isnan(res.phi).all() and np.isnan(res.pacf).all() and math.isnan(res.sigma2)
    assert res.diagnostics["code"] == "acov_not_positive_definite"
    assert res.diagnostics["near_unit_root"] is True


@pytest.mark.parametrize("kwargs, name", [
    (dict(p=0), "p"), (dict(p=10), "p"), (dict(p=1.0), "p"), (dict(p=True), "p"),
    (dict(p=1, demean=1), "demean"), (dict(p=1, measure="nope"), "measure"),
])
def test_yule_walker_option_refusals(kwargs, name):
    with pytest.raises(ValueError, match=name):
        yule_walker(Y, **kwargs)


@pytest.mark.parametrize("x", [np.append(Y[:-1], np.nan), np.vstack([Y, Y]), Y > 2, None, np.full(12, 3.0),
                               np.array([1.0])])
def test_yule_walker_x_refusals(x):
    with pytest.raises(ValueError, match="x"):
        yule_walker(x, 1)
