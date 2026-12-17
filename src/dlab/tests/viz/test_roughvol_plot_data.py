"""Plot-data tests for ``dlab.viz.roughvol`` (Phase 6 contract §8.3; catalog RV.C11; synthetic data only).

Pure numpy; always runs (the numpy-1.26 venv has no matplotlib and runs these too).

Inputs are built by ``dlab.tests._p6_oracle.roughvol`` (Davies-Harte fGn, the loop Euler fOU), never by the
code under test, except the ``RFSVPaths`` objects that ``rough_proxy_bias_data`` / ``rough_sigma_path_data``
require: there the goldens are recomputed by the oracle from the same step arrays (``O.daily_proxy`` on
``paths.log_sigma``; the oracle module docstring allows this). Asserted:

- every builder's numbers equal the independent oracle (rtol 1e-12 for deterministic closed forms and
  estimators; 1e-11 for ``betainc``-based kernel masses, contract §13.4; E10 within 1e-9·Var):
  Figs 2.4 / 2.6 (``m_q_delta_offset`` + ``scaling_fit``, log σ and log RV input, RV-12), Fig 2.7 (overlapping
  increments, in-test moments), Figs 3.1-3.3 (biased autocovariance, mean products, ``ols_line``), Fig 3.4
  (``fou_m2``, ``fou_variance``), Fig 3.5 (``daily_proxy`` + ``scaling_fit`` + ``bias_context``), Fig 3.6, Fig 4.1
  (``vt_curve`` / ``vt_slope``), Fig 4.2 (``acf_biased``, ``bartlett_se``, ``fracdiff_direct``), Fig C.1
  (``f_theta``), Fig C.2 / Table C.1 (``table_c1``, ``m_delta``), the [X] kernel weights (``kernel_weights``,
  ``kernel_W``) and the split-sample table (``split_sample_H``);
- labels: estimate / simulation objects "P" (inherited from the input), closed-form specifications None;
  every numeric field has a unit; objects are frozen with read-only arrays; captions say "synthetic" (or
  "closed form, no data") and carry the computed numbers;
- input validation (ValueError naming the argument);
- import rules: importing ``dlab.viz.roughvol`` loads neither matplotlib nor pandas.

Sources: Phase 6 interface contract §8.3, §0.5, §7.1, §8.1, §13.4; SPEC_ROUGH_VOLATILITY Phase 4, §3.2, §3.4,
§3.8, §3.9; catalog RV.C11; ERRATA RV-03, RV-04, RV-10, RV-12, RV-18, RV-20, RV-24, RV-25, RV-26.
"""
from __future__ import annotations

import dataclasses
import math
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import dlab.viz.roughvol as VR
from dlab.core.result import validate_measure
from dlab.roughvol.rfsv import simulate_rfsv
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import roughvol as O

REF = dict(H=0.14, nu=0.3, alpha=5e-4, m=-5.0)


def oracle_log_sigma(n: int, seed: int, *, n_paths: int = 1) -> np.ndarray:
    """Daily RFSV log σ by the oracle's loop Euler fOU with exact fGn (spec §3.10 reference setup)."""
    X = O.fou_euler_paths(n, steps_per_day=1, n_paths=n_paths, rng=np.random.default_rng(seed), **REF)
    return X[:, 1:]


@pytest.fixture(scope="module")
def xs():
    return oracle_log_sigma(1200, 20261126, n_paths=2)


@pytest.fixture(scope="module")
def x(xs):
    return xs[0]


def _frozen(d) -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        d.caption = "x"
    for f in dataclasses.fields(d):
        v = getattr(d, f.name)
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f.name
            with pytest.raises(ValueError):
                v.flat[0] = v.flat[0]
        if f.name not in ("units", "diagnostics") and isinstance(v, (float, int, np.ndarray)) \
                and not isinstance(v, bool):
            assert f.name in d.units, f.name
    if d.measure is not None:
        assert validate_measure(d.measure) == d.measure


# --------------------------------------------------------------------------------------------- #
# Figs 2.4 / 2.6
# --------------------------------------------------------------------------------------------- #
def test_scaling_equals_the_oracle_fit_on_log_sigma(x):
    d = VR.rough_scaling_data(x, input_scale="log_sigma")
    ref = O.scaling_fit(x, input_scale="log_sigma")
    assert_close(d.log_m, np.log(ref["m"]), rtol=1e-12)
    assert_close(d.zeta, ref["zeta"], rtol=1e-12)
    assert_close(d.intercept, ref["intercept"], rtol=1e-12, atol=1e-13)
    assert_close(d.r2, ref["r2"], rtol=1e-12)
    assert_close(d.zeta_se, ref["zeta_se"], rtol=1e-10)
    assert_close([d.H, d.nu], [ref["H"], ref["nu"]], rtol=1e-12)
    assert_close(d.qH, ref["q_grid"] * ref["H"], rtol=1e-12)
    assert_close(d.log_delta, np.log(np.arange(1, 31.0)), rtol=1e-15, atol=1e-15)
    assert_close(d.fitted, ref["intercept"][:, None] + ref["zeta"][:, None] * d.log_delta[None, :], rtol=1e-12,
                 atol=1e-12)
    assert d.measure == "P" and d.input_scale == "log_sigma" and d.n == x.size
    assert "synthetic" in d.caption and f"Ĥ = ζ_2/2 = {ref['H']:.4f}" in d.caption
    _frozen(d)


def test_scaling_on_an_rvseries_uses_log_rv_and_the_input_scale_intercepts(x):
    from dlab.data import RVSeries

    dates = np.busday_offset(np.datetime64("2000-01-03"), np.arange(x.size), roll="forward")
    rv = RVSeries(dates, np.exp(2.0 * x), "synthetic_rv")
    d = VR.rough_scaling_data(rv, deltas=tuple(range(1, 21)), data="synthetic RV")
    ref = O.scaling_fit(2.0 * x, input_scale="log_rv", deltas=tuple(range(1, 21)))
    assert d.input_scale == "log_rv" and d.estimator == "synthetic_rv" and d.measure == "P"
    assert_close(d.intercept, ref["intercept"], rtol=1e-12, atol=1e-13)       # input (log RV) scale
    assert_close(d.nu, ref["nu"], rtol=1e-12)                                  # log σ scale (RV-12)
    assert_close(d.fitted[3], ref["intercept"][3] + ref["zeta"][3] * np.log(np.arange(1, 21.0)), rtol=1e-12)
    assert d.caption.startswith("Figs 2.4 / 2.6 analogue (synthetic RV)")


# --------------------------------------------------------------------------------------------- #
# Fig 2.7
# --------------------------------------------------------------------------------------------- #
def test_increments_match_in_test_moments(x):
    d = VR.rough_increments_data(x, lags=(1, 5, 25), bins=30)
    assert d.lags.tolist() == [1, 5, 25] and d.density.shape == (3, 30) and d.edges.shape == (3, 31)
    for j, lag in enumerate((1, 5, 25)):
        inc = x[lag:] - x[:-lag]
        mu, sd = inc.mean(), inc.std(ddof=1)
        z = inc - mu
        h, e = np.histogram(inc, bins=30, density=True)
        assert_close(d.edges[j], e, rtol=1e-15, atol=1e-15)
        assert_close(d.density[j], h, rtol=1e-15, atol=1e-15)
        assert_close([d.mean[j], d.sd[j]], [mu, sd], rtol=1e-13, atol=1e-16)
        assert_close(d.excess_kurtosis[j], np.mean(z**4) / np.mean(z**2) ** 2 - 3.0, rtol=1e-12, atol=1e-13)
        c = 0.5 * (e[:-1] + e[1:])
        assert_close(d.normal_pdf[j], np.exp(-0.5 * ((c - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)),
                     rtol=1e-13)
        assert d.n_increments[j] == x.size - lag
        assert_close(np.sum(d.density[j] * np.diff(d.edges[j])), 1.0, rtol=1e-12)
    assert d.measure == "P" and "synthetic" in d.caption and f"Δ 5: sd {d.sd[1]:.4f}" in d.caption
    _frozen(d)


# --------------------------------------------------------------------------------------------- #
# Figs 3.1-3.3
# --------------------------------------------------------------------------------------------- #
def test_autocov_equals_in_test_e8_e9_and_loglog(x):
    H = 0.14
    deltas = tuple(range(1, 51))
    d = VR.rough_autocov_data(x, H=H, deltas=deltas)
    z = x - x.mean()
    ac = np.array([z[:-k] @ z[k:] / x.size for k in deltas])
    sig = np.exp(x)
    mp = np.array([np.mean(sig[k:] * sig[:-k]) for k in deltas])
    xr = np.asarray(deltas, float) ** (2 * H)
    e8, e9 = O.ols_line(xr, ac), O.ols_line(xr, np.log(mp))
    assert_close(d.autocov, ac, rtol=1e-11, atol=1e-15)
    assert_close(d.log_mean_product, np.log(mp), rtol=1e-12)
    assert_close([d.e8_slope, d.e8_intercept, d.e8_r2], [e8["slope"], e8["intercept"], e8["r2"]], rtol=1e-9)
    assert_close([d.e9_slope, d.e9_intercept, d.e9_r2], [e9["slope"], e9["intercept"], e9["r2"]], rtol=1e-9)
    assert_close(d.e8_fit, e8["intercept"] + e8["slope"] * xr, rtol=1e-9, atol=1e-12)
    assert_close(d.e9_fit, e9["intercept"] + e9["slope"] * xr, rtol=1e-9)
    pos = ac > 0
    assert np.array_equal(d.positive, pos) and d.n_positive == int(pos.sum())
    ll = O.ols_line(np.log(np.asarray(deltas, float))[pos], np.log(ac[pos]))
    assert_close([d.loglog_slope, d.loglog_r2], [ll["slope"], ll["r2"]], rtol=1e-9)
    assert np.isnan(d.log_autocov[~pos]).all() and np.isnan(d.loglog_fit[~pos]).all()
    assert_close(d.log_autocov[pos], np.log(ac[pos]), rtol=1e-11)
    if e8["slope"] < 0:
        assert_close(d.nu_implied, math.sqrt(-2 * e8["slope"]), rtol=1e-9)
    assert d.measure == "P" and f"E8 slope {d.e8_slope:.5g}" in d.caption
    _frozen(d)


def _quad_term(ld: np.ndarray, lac: np.ndarray) -> tuple[float, float]:
    """Coefficient of (log Δ)² in the OLS of log autocov on [1, log Δ, (log Δ)²] and its classical t (in-test
    ``np.linalg.lstsq``; s² = SSR / (n − 3))."""
    X = np.column_stack([np.ones_like(ld), ld, ld * ld])
    beta, *_ = np.linalg.lstsq(X, lac, rcond=None)
    r = lac - X @ beta
    s2 = float(r @ r) / (ld.size - 3)
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(beta[2]), float(beta[2] / math.sqrt(cov[2, 2]))


@pytest.mark.parametrize("deltas", [tuple(range(1, 51)), tuple(range(1, 101))])
def test_autocov_caption_reports_the_computed_curvature_not_a_claim(x, deltas):
    """Review R4-03: the Fig 3.3 caption may only state computed facts. On this data the log-log R² can exceed the
    E8 R², so 'not straight' is not a given; the caption reports the quadratic term in log Δ and its t instead, and
    names the shape from their sign and size."""
    d = VR.rough_autocov_data(x, H=0.14, deltas=deltas)
    pos = d.positive
    c, t = _quad_term(np.log(np.asarray(deltas, float))[pos], d.log_autocov[pos])
    assert_close([d.loglog_curvature, d.loglog_curvature_t], [c, t], rtol=1e-8)
    assert "would be straight here" not in d.caption
    assert f"quadratic term in log Δ {c:.4g} (classical t {t:.1f}" in d.caption
    if abs(t) >= 2.0:
        assert ("concave" if c < 0 else "convex") in d.caption
    else:
        assert "no curvature detectable" in d.caption
    assert "loglog_curvature" in d.units and "loglog_curvature_t" in d.units


# --------------------------------------------------------------------------------------------- #
# Fig 3.4
# --------------------------------------------------------------------------------------------- #
def test_fsv_m2_equals_the_spectral_oracle():
    deltas = (1, 2, 5, 10, 30, 100)
    d = VR.rough_fsv_m2_data(deltas=deltas)
    var = O.fou_variance(0.53, 0.3, 0.5)
    ref = [O.fou_m2(k, 0.53, 0.3, 0.5) for k in deltas]
    assert_close(d.m2, ref, atol=1e-9 * var)
    assert_close(d.two_var, 2 * var, rtol=1e-13)
    assert_close(d.rfsv_line, 0.09 * np.asarray(deltas, float) ** 0.28, rtol=1e-14)
    assert d.n_nan == 0 and d.measure is None
    assert "closed form, no data" in d.caption and f"Δ 100: {ref[-1]:.6f}" in d.caption
    assert np.all(np.diff(d.m2) > 0) and d.m2[-1] < d.two_var      # bends to the plateau
    _frozen(d)


# --------------------------------------------------------------------------------------------- #
# Figs 3.5 / 3.6 (RFSVPaths inputs; goldens from the same step arrays)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def paths24():
    return simulate_rfsv(600, steps_per_day=24, n_paths=2, seed=20261127, **REF)


def test_proxy_bias_equals_the_oracle_on_the_same_steps(paths24):
    d = VR.rough_proxy_bias_data(paths24, path=1)
    X = np.asarray(paths24.log_sigma)
    assert d.kinds == ("rfsv_point", "rfsv_last_8", "rfsv_full_day")
    assert_close(d.delta_days, [0.0, 1.0 / 3.0, 1.0], rtol=1e-15, atol=1e-15)
    for j, (kind, k, delta) in enumerate((("point", None, 0.0), ("last_k", 8, 1.0 / 3.0), ("full", None, 1.0))):
        v = O.daily_proxy(X, 24, kind, k)[1]
        ref = O.scaling_fit(0.5 * np.log(v), input_scale="log_sigma")
        assert_close(d.log_m2[j], np.log(ref["m"][3]), rtol=1e-12)
        assert_close(d.H_hat[j], ref["H"], rtol=1e-12)
        assert_close(d.nu_hat[j], ref["nu"], rtol=1e-12)
        assert_close(d.fitted[j], ref["intercept"][3] + ref["zeta"][3] * d.log_delta, rtol=1e-12, atol=1e-12)
        assert_close(d.H_theory[j], O.bias_context(window=delta, H=0.14)["H_hat"], rtol=1e-12)
    assert_close(d.H_bias, d.H_hat - 0.14, rtol=1e-15, atol=1e-15)
    assert d.H_theory[0] == pytest.approx(0.14, abs=1e-12) and d.H_theory[2] > d.H_theory[1] > d.H_theory[0]
    assert d.path == 1 and d.steps_per_day == 24 and d.measure == "P" and "synthetic" in d.caption
    _frozen(d)
    d3 = VR.rough_proxy_bias_data(paths24, last_k=3)
    assert d3.kinds[1] == "rfsv_last_3"
    with pytest.raises(ValueError, match="path"):
        VR.rough_proxy_bias_data(paths24, path=2)
    with pytest.raises(ValueError, match="paths"):
        VR.rough_proxy_bias_data(np.zeros((2, 10)))


def test_sigma_path_is_exp_of_the_steps(paths24):
    d = VR.rough_sigma_path_data(paths24, path=0)
    X = np.asarray(paths24.log_sigma[0])
    assert_close(d.sigma, np.exp(X), rtol=1e-15)
    assert_close(d.sigma_eod, np.exp(X[24::24]), rtol=1e-15)
    assert d.day.tolist() == list(range(1, 601))
    assert_close(d.times, np.arange(X.size) / 24.0, rtol=1e-15, atol=1e-15)
    assert_close([d.sigma_min, d.sigma_max], [np.exp(X).min(), np.exp(X).max()], rtol=1e-15)
    assert d.measure == "P" and "seed 20261127" in d.caption
    _frozen(d)


# --------------------------------------------------------------------------------------------- #
# Figs 4.1 / 4.2
# --------------------------------------------------------------------------------------------- #
def test_vt_equals_the_oracle(xs):
    rv = np.exp(2.0 * xs[0])
    iid = np.random.default_rng(5).permutation(rv)
    d = VR.rough_vt_data({"rfsv": rv, "iid": iid}, t_max=50)
    assert d.names == ("rfsv", "iid") and d.V.shape == (2, 50)
    for j, s in enumerate((rv, iid)):
        assert_close(d.V[j], O.vt_curve(s, 50), rtol=1e-10)
        assert_close(d.slope[j], O.vt_slope(s, 50), rtol=1e-10)
        fit = O.ols_line(np.log(np.arange(1, 51.0)), np.log(O.vt_curve(s, 50)))
        assert_close(d.fitted[j], np.exp(fit["intercept"]) * np.arange(1, 51.0) ** fit["slope"], rtol=1e-9)
    assert_close(d.gamma, 2.0 - d.slope, rtol=1e-15)
    assert d.slope[0] > d.slope[1]                    # long memory vs the reshuffle
    assert d.measure == "P" and f"rfsv: slope {d.slope[0]:.4f}" in d.caption
    _frozen(d)


def test_acf_and_fracdiff_equal_the_oracle(x):
    d = VR.rough_acf_data(x, d=0.4, nlags=30)
    rho = O.acf_biased(x, 30)[1:]
    fd = O.fracdiff_direct(x, 0.4, demean=True)
    rfd = O.acf_biased(fd, 30)[1:]
    assert_close(d.rho_level, rho, rtol=1e-11, atol=1e-14)
    assert_close(d.se_level, O.bartlett_se(rho, x.size), rtol=1e-11)
    assert_close(d.rho_fd, rfd, rtol=1e-9, atol=1e-12)
    assert_close(d.se_fd, O.bartlett_se(rfd, x.size), rtol=1e-9)
    assert_close(d.max_abs_fd, np.max(np.abs(rfd)), rtol=1e-9)
    assert_close(d.share_outside_fd, np.mean(np.abs(rfd) > d.z * O.bartlett_se(rfd, x.size)), rtol=1e-15,
                 atol=1e-15)
    assert_close(d.iid_band, d.z / math.sqrt(x.size), rtol=1e-15)
    assert_close(d.z, 1.959963984540054, rtol=1e-12)
    assert d.lags.tolist() == list(range(1, 31)) and d.measure == "P"
    _frozen(d)


# --------------------------------------------------------------------------------------------- #
# Appendix C and the kernel (closed forms; no label)
# --------------------------------------------------------------------------------------------- #
def test_f_theta_equals_the_oracle():
    d = VR.rough_f_theta_data(H=0.14)
    assert d.theta.size == 241
    # the oracle's closed form cancels to ~eps / theta^2 just above its 1e-2 switch (8.8e-13 on AVX-512); its series
    # is exact below 0.1 and is the reference there (the library's expm1 form agrees to 3e-14)
    low = d.theta < 0.1
    assert_close(d.f[low], O.f_theta_series(d.theta[low], 0.14), rtol=2e-13)
    assert_close(d.f[~low], O.f_theta(d.theta[~low], 0.14), rtol=2e-13)
    assert_close(d.f_marks, O.f_theta(np.array([1 / 24, 1 / 3, 1.0]), 0.14), rtol=1e-12)
    assert_close(d.f_marks[2], (2**2.28 - 4) / (1.28 * 2.28), rtol=1e-12)
    assert d.measure is None and "closed form, no data" in d.caption
    d2 = VR.rough_f_theta_data(H=0.3, theta=[0.001, 0.5, 2.0], marks=[0.5])
    assert_close(d2.f, O.f_theta(np.array([0.001, 0.5, 2.0]), 0.3), rtol=1e-12)
    _frozen(d)


def test_m_delta_and_table_c1_equal_the_oracle():
    d = VR.rough_m_delta_data()
    ref = O.table_c1()
    dd = np.arange(1, 101.0)
    for j, w in enumerate((0.0, 1 / 24, 1 / 3)):
        assert_close(d.log_m[j], np.log(O.m_delta(dd, window=w, H=0.14, alpha=0.3)), rtol=1e-12)
        r = ref[float(w)]
        assert_close([d.alpha_hat[j], d.H_hat[j]], [r["alpha_hat"], r["H_hat"]], rtol=1e-12)
        assert_close(d.fitted[j], 2 * math.log(r["alpha_hat"]) + 2 * r["H_hat"] * np.log(dd), rtol=1e-11,
                     atol=1e-12)
    assert "Table C.1" in d.table_text and d.measure is None
    assert f"Ĥ {ref[1 / 3]['H_hat']:.6f}" in d.caption
    _frozen(d)


def test_kernel_weights_equal_the_oracle():
    d = VR.rough_kernel_weights_data(H=0.14, deltas=(1, 5, 20), K=1000)
    for j, dd in enumerate((1, 5, 20)):
        ref = O.kernel_weights(0.14, dd, 1000)
        assert_close(d.weights[j], ref["weights"], rtol=1e-11)
        assert_close(d.raw_mass[j], ref["raw_mass"], rtol=1e-11)
        assert_close(d.cum_mass[j], O.kernel_W(np.arange(1, 1001) / dd, 0.14), rtol=1e-11)
        assert d.half_k[j] == int(np.searchsorted(np.cumsum(ref["weights"]), 0.5)) + 1
    assert d.k.tolist() == list(range(1000)) and d.measure is None and d.K == 1000
    with pytest.raises(ValueError):
        VR.rough_kernel_weights_data(H=0.5)
    _frozen(d)


# --------------------------------------------------------------------------------------------- #
# Table B.2 analogue
# --------------------------------------------------------------------------------------------- #
def test_split_sample_equals_the_oracle(xs):
    d = VR.rough_split_sample_data({"path 0": xs[0], "path 1": xs[1]}, n_splits=2, input_scale="log_sigma")
    for a in range(2):
        ref = O.split_sample_H(xs[a], n_splits=2, input_scale="log_sigma")
        assert_close(d.H[a], ref["H"], rtol=1e-12)
        assert_close(d.nu[a], ref["nu"], rtol=1e-12)
        assert_close([d.H_full[a], d.nu_full[a]], [ref["H_full"], ref["nu_full"]], rtol=1e-12)
        assert d.block_bounds[a].tolist() == [list(b) for b in ref["block_bounds"]]
    assert d.n.tolist() == [1200, 1200] and d.n_splits == 2 and d.measure == "P"
    text = VR.format_rough_split_sample(d)
    assert text.splitlines()[0].startswith("Split-sample H (synthetic")
    assert f"{d.H[1, 0]:.4f} ({d.nu[1, 0]:.4f})" in text and len(text.splitlines()) == 4
    with pytest.raises(ValueError, match="n_splits"):
        VR.rough_split_sample_data({"a": xs[0]}, n_splits=5, input_scale="log_sigma")
    with pytest.raises(ValueError, match=r"\bd\b"):
        VR.format_rough_split_sample(VR.rough_f_theta_data())
    _frozen(d)


# --------------------------------------------------------------------------------------------- #
# validation and import rules
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("call,name", [
    (lambda x: VR.rough_scaling_data(x, input_scale="log_sigma", data=""), "data"),
    (lambda x: VR.rough_increments_data(x, lags=(5, 1)), "lags"),
    (lambda x: VR.rough_increments_data(x, lags=(1, 2000)), "log_sigma"),
    (lambda x: VR.rough_increments_data(x, bins=2), "bins"),
    (lambda x: VR.rough_increments_data(np.r_[x[:-1], np.nan]), "log_sigma"),
    (lambda x: VR.rough_autocov_data(x, H=1.2), "H"),
    (lambda x: VR.rough_fsv_m2_data(H=1.5), "H"),
    (lambda x: VR.rough_fsv_m2_data(deltas=(3,)), "deltas"),
    (lambda x: VR.rough_vt_data({}), "series"),
    (lambda x: VR.rough_vt_data([x]), "series"),
    (lambda x: VR.rough_acf_data(x, d=float("inf")), "d"),
    (lambda x: VR.rough_f_theta_data(theta=[1.0, 0.5]), "theta"),
    (lambda x: VR.rough_f_theta_data(H=True), "H"),
    (lambda x: VR.rough_kernel_weights_data(deltas=()), "deltas"),
    (lambda x: VR.rough_sigma_path_data(x), "paths"),
])
def test_invalid_inputs_raise_naming_the_argument(x, call, name):
    with pytest.raises(ValueError, match=name):
        call(x)


def test_import_loads_neither_matplotlib_nor_pandas():
    code = textwrap.dedent("""
        import sys
        import dlab.viz.roughvol as VR
        assert "matplotlib" not in sys.modules, "matplotlib"
        assert "pandas" not in sys.modules, "pandas"
        assert all(n.startswith(("rough_", "Rough", "plot_rough_", "format_rough_")) for n in VR.__all__)
    """)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
