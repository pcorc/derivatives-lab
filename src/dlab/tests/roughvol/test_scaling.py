"""``dlab.roughvol.scaling``: K_q, the m(q, Δ) estimator and the (H, ν) fit (Phase 6 contract §7.1, §7.2 G01, G06,
"scaling exact input", RF13, RF14, RV-27, performance; gate G6).

Goldens: ``dlab.tests._p6_oracle.roughvol`` (K_q and its quadrature, the paper-literal offset estimator, the
overlapping shortcut, the centred-sum simple regression ``ols_line`` and ``scaling_fit``), exact rationals
(``fractions``) for the micro fixture, and planted exact power laws. Closed-loop recovery on simulated fBM is in
``test_scaling_closed_loop.py``.

Sources: SPEC_ROUGH_VOLATILITY §3.0 (factor-of-2 discipline), §3.1 (E1), §3.2 (E3, E4, estimation procedure),
§6.2, §6.3, §9.1 test_scaling, §9.4; catalog RV.C02; ERRATA RV-12, RV-23, RV-27 and the RV.C02 / RV.C04
clarification (offset vs overlap gap ≤ 0.5·Δ/T); Phase 6 contract RF13, RF14, §7.1, §7.2.
"""
from __future__ import annotations

import math
import time
import warnings
from fractions import Fraction

import numpy as np
import pytest

from dlab.data.schemas import RVSeries
from dlab.roughvol import adapters, bias, fbm, scaling
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import roughvol as O


def _fbm_log_sigma(H, T=3500, nu=0.3, seed=0):
    """A planted log σ = ν W^H path of T points (synthetic-recovery input built with the library's own simulator)."""
    return nu * fbm.simulate_fgn(T - 1, H, seed=seed).levels[0]


def _dates(n):
    return np.busday_offset(np.datetime64("2010-01-04"), np.arange(n), roll="forward")


# --------------------------------------------------------------------------------------------- #
# constants and K_q (G01)
# --------------------------------------------------------------------------------------------- #
def test_constants():
    assert scaling.DEFAULT_Q_GRID == (0.5, 1.0, 1.5, 2.0, 3.0) == O.DEFAULT_Q_GRID
    assert scaling.DEFAULT_DELTAS == tuple(range(1, 31)) == O.DEFAULT_DELTAS
    assert bias._DEFAULT_DELTAS == scaling.DEFAULT_DELTAS


def test_G01_K_q():
    """K_q at q .5 / 1 / 1.5 / 2 / 3 = 0.822178958662 / 0.797884560803 / 0.860039987325 / 1 / 1.595769121606."""
    q = np.array(scaling.DEFAULT_Q_GRID)
    got = scaling.K_q(q)
    assert_close(got, O.K_q(q), rtol=1e-12, label="K_q vs oracle")
    assert_close(got, [O.K_q_quad(v) for v in q], rtol=1e-10, label="K_q vs quadrature")
    assert_close(scaling.K_q(2.0), 1.0, rtol=1e-14, label="K_2")
    assert_close(scaling.K_q(1.0), math.sqrt(2.0 / math.pi), rtol=1e-14, label="K_1")
    assert type(scaling.K_q(3.0)) is float
    assert scaling.K_q(np.array([2.0])).shape == (1,)
    assert np.isnan(scaling.K_q(np.array([np.nan, 1.0]))[0])
    with pytest.raises(ValueError, match=r"\bq\b"):
        scaling.K_q(0.0)


# --------------------------------------------------------------------------------------------- #
# m(q, Δ) (G06)
# --------------------------------------------------------------------------------------------- #
def _fraction_m(x, q, D, offset):
    """Exact rational m(q, Δ) of an integer series (q ∈ {1, 2})."""
    x = [Fraction(int(v)) for v in x]
    if offset:
        per = []
        for j in range(D):
            sub = x[j::D]
            inc = [abs(b - a) ** q for a, b in zip(sub[:-1], sub[1:])]
            per.append(sum(inc, Fraction(0)) / len(inc))
        return sum(per, Fraction(0)) / D
    inc = [abs(x[t + D] - x[t]) ** q for t in range(len(x) - D)]
    return sum(inc, Fraction(0)) / len(inc)


def test_G06_micro_fixture():
    x = np.array(O.GOLDENS["G06"].setup["x"])
    for method, offset in (("offset", True), ("overlap", False)):
        got = scaling.m_q_delta(x, q_grid=(1.0, 2.0), deltas=(1, 2, 3), method=method)
        exact = [[float(_fraction_m(x, q, D, offset)) for D in (1, 2, 3)] for q in (1, 2)]
        assert got.shape == (2, 3)
        assert_close(got, exact, rtol=1e-15, label=f"{method} exact")
        ref = (O.m_q_delta_offset if offset else O.m_q_delta_overlap)(x, (1.0, 2.0), (1, 2, 3))
        assert_close(got, ref, rtol=1e-15, label=f"{method} oracle")


@pytest.mark.parametrize("H", [0.10, 0.30])
def test_m_q_delta_matches_the_oracle_on_a_path(H):
    x = _fbm_log_sigma(H, T=2003, seed=4)
    for method, ref in (("offset", O.m_q_delta_offset(x)), ("overlap", O.m_q_delta_overlap(x))):
        assert_close(scaling.m_q_delta(x, method=method), ref, rtol=1e-12, label=method)


def test_G06_offset_vs_overlap_gap():
    """|overlap/offset − 1| ≤ 0.5·Δ/T on fBM paths (T 3500, Δ ≤ 30; RV.C02 / C04 clarification). When Δ divides
    T − Δ every offset has the same count and the two are the same mean (rounding only: rtol 1e-14)."""
    T = 3500
    deltas = np.array(scaling.DEFAULT_DELTAS)
    for seed in (0, 1, 2):
        x = _fbm_log_sigma(0.14, T=T, seed=seed)
        off = scaling.m_q_delta(x, method="offset")
        ovl = scaling.m_q_delta(x, method="overlap")
        gap = np.abs(ovl / off - 1.0)
        assert np.all(gap <= 0.5 * deltas[None, :] / T), float(np.max(gap * T / deltas[None, :]))
        divides = (T % deltas) == 0
        assert_close(ovl[:, divides], off[:, divides], rtol=1e-14, label="Δ divides T")


def test_m_q_delta_input_checks():
    x = np.linspace(0.0, 1.0, 100)
    with pytest.raises(ValueError, match="log_sigma"):
        scaling.m_q_delta(np.r_[x, np.nan])
    with pytest.raises(ValueError, match="log_sigma"):
        scaling.m_q_delta(x[:59])                                     # T < 2·max(Δ)
    with pytest.raises(ValueError, match="deltas"):
        scaling.m_q_delta(x, deltas=(0, 1))
    with pytest.raises(ValueError, match="deltas"):
        scaling.m_q_delta(x, deltas=(1.5, 2))
    with pytest.raises(ValueError, match="q_grid"):
        scaling.m_q_delta(x, q_grid=(-1.0, 2.0))
    with pytest.raises(ValueError, match="method"):
        scaling.m_q_delta(x, method="pairs")


# --------------------------------------------------------------------------------------------- #
# the regression step: exact inputs (contract §7.2 "scaling exact input")
# --------------------------------------------------------------------------------------------- #
def test_scaling_exact_input_power_law(monkeypatch):
    """Exact power-law m = K_q ν^q Δ^{qH} gives ζ_q = qH, b_q = log(K_q ν^q), R² = 1 (1e-12); on log RV input
    (m scaled by 2^q) the slopes and ν̂ are identical after the ½ factor and the log σ intercepts shift by q log 2
    (RV-12)."""
    g = O.GOLDENS["SCALING-EXACT"]
    H, nu = g.setup["H"], g.setup["nu"]
    q = np.array(scaling.DEFAULT_Q_GRID)
    exact = O.scaling_exact_m(H, nu)
    dummy = np.linspace(0.0, 1.0, 400)
    for scale, m, icpt_input in (("log_sigma", exact, g.values["intercept_log_sigma"]),
                                 ("log_rv", exact * (2.0 ** q)[:, None], g.values["intercept_log_rv"])):
        monkeypatch.setattr(scaling, "_m_matrix", lambda x, q_grid, deltas, method, _m=m: _m.copy())
        fit = scaling.fit_scaling(dummy, input_scale=scale)
        assert_close(fit.zeta, g.values["zeta"], rtol=1e-12, atol=1e-14, label=f"{scale} zeta")
        assert_close(fit.intercept, g.values["intercept_log_sigma"], rtol=1e-12, atol=1e-14, label="b_q (log sigma)")
        assert_close(fit.diagnostics["intercept_input_scale"], icpt_input, rtol=1e-12, atol=1e-14, label="b_q input")
        assert_close(fit.r2, 1.0, atol=1e-12, label="R2")
        assert_close([fit.H, fit.nu], [H, nu], rtol=1e-12, label="H, nu")
        assert fit.nu_scale == "log_sigma" and fit.input_scale == scale


def test_linear_series_is_an_exact_power_law_through_the_whole_pipeline():
    """x_t = c·t has |Δx| = cΔ exactly: ζ_q = q, b_q = q log c, R² = 1, Ĥ = 1 (outside the guardrail: forecast_ok
    False with a warning), ν̂ = c."""
    c = 0.01
    x = c * np.arange(400.0)
    with pytest.warns(UserWarning, match="guardrail"):
        fit = scaling.fit_scaling(x, input_scale="log_sigma")
    q = np.array(scaling.DEFAULT_Q_GRID)
    assert_close(fit.zeta, q, rtol=1e-12, label="zeta")
    assert_close(fit.intercept, q * math.log(c), rtol=1e-12, label="intercepts")
    assert_close(fit.r2, 1.0, atol=1e-12, label="R2")
    assert_close([fit.H, fit.nu], [1.0, c], rtol=1e-12, label="H, nu")
    assert fit.forecast_ok is False


def test_log_rv_input_equals_twice_log_sigma():
    """Ĥ invariant to the ½ factor, ν̂ identical after it (spec §3.0, RV-12; 1e-12)."""
    x = _fbm_log_sigma(0.14, seed=3)
    a = scaling.fit_scaling(x, input_scale="log_sigma")
    b = scaling.fit_scaling(2.0 * x, input_scale="log_rv")
    assert_close(b.zeta, a.zeta, rtol=1e-12, label="zeta")
    assert_close(b.intercept, a.intercept, rtol=1e-12, atol=1e-13, label="log sigma intercepts")
    assert_close([b.H, b.nu], [a.H, a.nu], rtol=1e-12, label="H, nu")
    assert_close(b.r2, a.r2, rtol=1e-12, label="R2")


@pytest.mark.parametrize("method", ["offset", "overlap"])
def test_fit_scaling_matches_the_oracle(method):
    x = _fbm_log_sigma(0.10, seed=8)
    fit = scaling.fit_scaling(x, input_scale="log_sigma", method=method)
    ref = O.scaling_fit(x, input_scale="log_sigma", method=method)
    for name, got, exp in (("zeta", fit.zeta, ref["zeta"]), ("intercept", fit.intercept, ref["intercept_log_sigma"]),
                           ("zeta_se", fit.zeta_se, ref["zeta_se"]), ("intercept_se", fit.intercept_se,
                                                                       ref["intercept_se"]),
                           ("r2", fit.r2, ref["r2"]), ("m", fit.m, ref["m"]),
                           ("H, nu", [fit.H, fit.nu], [ref["H"], ref["nu"]])):
        assert_close(got, exp, rtol=1e-10, atol=1e-14, label=name)
    for k in ("slope_through_origin", "zeta_over_q_spread"):
        assert_close(fit.monofractal[k], ref["monofractal"][k], rtol=1e-10, atol=1e-14, label=k)
    assert fit.se_kind == "ols_descriptive"
    assert_close(fit.H_se, ref["H_se_ols"], rtol=1e-10, label="H_se (descriptive)")
    assert "RV-23" in fit.diagnostics["se_note"]


def test_scaling_fit_object():
    x = _fbm_log_sigma(0.14, seed=1)
    fit = scaling.fit_scaling(x, input_scale="log_sigma", proxy_window_days=1.0 / 3.0, steps_per_day=24,
                              estimator="rfsv_last_8")
    Q, D = len(scaling.DEFAULT_Q_GRID), len(scaling.DEFAULT_DELTAS)
    assert fit.m.shape == (Q, D) and fit.zeta.shape == (Q,) and fit.deltas.shape == (D,)
    for a in (fit.m, fit.zeta, fit.intercept, fit.zeta_se, fit.intercept_se, fit.r2, fit.q_grid, fit.deltas):
        assert not a.flags.writeable
    assert fit.n == 3500 and fit.measure == "P" and fit.estimator == "rfsv_last_8" and fit.steps_per_day == 24
    assert_close(fit.proxy_window_days, 1.0 / 3.0, rtol=1e-15, label="window")
    assert fit.forecast_ok is True
    assert {"H", "nu", "zeta", "m", "deltas"} <= set(fit.units)
    with pytest.raises(TypeError):
        fit.diagnostics["x"] = 1


def test_bias_context_is_computed_on_the_grid_actually_used():
    """ScalingFit.bias_context = bias.bias_context(window=δ, deltas=the fit's grid, H=Ĥ) (wiring) = the oracle's
    Appendix C context (rtol 1e-12); no proxy window → empty."""
    x = _fbm_log_sigma(0.14, seed=2)
    deltas = tuple(range(1, 21))
    fit = scaling.fit_scaling(x, input_scale="log_sigma", deltas=deltas, proxy_window_days=1.0 / 3.0)
    lib = bias.bias_context(window=1.0 / 3.0, deltas=deltas, H=fit.H)
    ref = O.bias_context(window=1.0 / 3.0, deltas=deltas, H=fit.H)
    for k in ("H_hat", "H_bias", "alpha_hat", "alpha_ratio"):
        assert_close(fit.bias_context[k], lib[k], rtol=1e-15, atol=1e-300, label=f"wiring {k}")
        assert_close(fit.bias_context[k], ref[k], rtol=1e-12, label=k)
    assert fit.bias_context["H_bias"] > 0.0
    assert len(scaling.fit_scaling(x, input_scale="log_sigma").bias_context) == 0


# --------------------------------------------------------------------------------------------- #
# inputs: RVSeries, PreparedRV, arrays
# --------------------------------------------------------------------------------------------- #
def test_rvseries_and_prepared_rv_inputs():
    x = _fbm_log_sigma(0.14, seed=5) - 5.0
    rv = RVSeries(_dates(x.size), np.exp(2.0 * x), "rv5")
    a = scaling.fit_scaling(rv)
    b = scaling.fit_scaling(np.log(rv.values), input_scale="log_rv", estimator="rv5")
    c = scaling.fit_scaling(adapters.prepare_rv(rv, proxy_window_days=1.0 / 3.0))
    assert a.input_scale == "log_rv" and a.estimator == "rv5" and c.estimator == "rv5"
    for f in (b, c):
        assert_close([f.H, f.nu], [a.H, a.nu], rtol=1e-12, label="wiring")
    assert_close(c.proxy_window_days, 1.0 / 3.0, rtol=1e-15, label="window from PreparedRV")
    with pytest.raises(ValueError, match="input_scale"):
        scaling.fit_scaling(rv, input_scale="log_sigma")
    with pytest.raises(ValueError, match="estimator"):
        scaling.fit_scaling(rv, estimator="other")
    zero = RVSeries(_dates(x.size), np.r_[0.0, np.exp(2.0 * x[1:])], "rv5")
    with pytest.raises(ValueError, match=r"\bx\b"):
        scaling.fit_scaling(zero)
    q = RVSeries(_dates(x.size), np.exp(2.0 * x), "rv5", measure="Q")
    assert scaling.fit_scaling(q).measure == "Q"


def test_array_input_needs_a_scale_and_enough_data():
    x = _fbm_log_sigma(0.14, T=600, seed=6)
    with pytest.raises(ValueError, match="input_scale"):
        scaling.fit_scaling(x)
    with pytest.raises(ValueError, match="input_scale"):
        scaling.fit_scaling(x, input_scale="log_vol")
    with pytest.raises(ValueError, match="10"):                     # RF14: T < 10·max(Δ)
        scaling.fit_scaling(x[:299], input_scale="log_sigma")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)                   # a short path may have R² < 0.95
        scaling.fit_scaling(x[:300], input_scale="log_sigma")         # T = 10·max(Δ) is accepted
    with pytest.raises(ValueError, match="q_grid"):
        scaling.fit_scaling(x, input_scale="log_sigma", q_grid=(0.5, 1.0, 3.0))
    with pytest.raises(ValueError, match=r"\bx\b"):
        scaling.fit_scaling(np.full(600, 1.5), input_scale="log_sigma")   # constant: log m undefined
    with pytest.raises(ValueError, match="se_method"):
        scaling.fit_scaling(x, input_scale="log_sigma", se_method="bootstrap")
    with pytest.raises(ValueError, match="proxy_window_days"):
        scaling.fit_scaling(x, input_scale="log_sigma", proxy_window_days=-1.0)


# --------------------------------------------------------------------------------------------- #
# warnings (RV-27, spec §6.3 guardrail) and the simulation SE (RF13)
# --------------------------------------------------------------------------------------------- #
def test_low_r2_is_a_warning_only():
    """White noise has no scaling law: R² < 0.95 warns (RV-27; never raises) and Ĥ ≈ 0 is outside the guardrail."""
    x = np.random.default_rng(1).standard_normal(1000)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = scaling.fit_scaling(x, input_scale="log_sigma")
    msgs = [str(w.message) for w in caught if issubclass(w.category, UserWarning)]
    assert any("R²" in m or "R2" in m for m in msgs), msgs
    assert fit.diagnostics["r2_below_threshold"]
    assert fit.forecast_ok is False
    assert np.all(np.isfinite(fit.zeta))


def test_simulation_se():
    """se_method="simulation" [X]: a seeded parametric bootstrap on fBM at (Ĥ, ν̂); reproducible from the seed."""
    x = _fbm_log_sigma(0.14, T=600, seed=7)
    a = scaling.fit_scaling(x, input_scale="log_sigma", se_method="simulation", n_sims=8, seed=3)
    b = scaling.fit_scaling(x, input_scale="log_sigma", se_method="simulation", n_sims=8, seed=3)
    assert a.se_kind == "simulation" and np.isfinite(a.H_se) and a.H_se > 0.0
    assert_close(a.H_se, b.H_se, rtol=1e-15, label="reproducible")
    assert a.diagnostics["seed"] == 3 and a.diagnostics["n_sims"] == 8
    with pytest.raises(ValueError, match="n_sims"):
        scaling.fit_scaling(x, input_scale="log_sigma", se_method="simulation", n_sims=1)


# --------------------------------------------------------------------------------------------- #
# performance (contract §7.2)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.performance
def test_m_q_delta_performance():
    """T 3500, Δ ≤ 30, 5 q values ≤ 0.1 s."""
    x = _fbm_log_sigma(0.14, seed=0)
    scaling.m_q_delta(x)
    t0 = time.perf_counter()
    scaling.m_q_delta(x)
    elapsed = time.perf_counter() - t0
    print(f"m_q_delta T 3500: {elapsed * 1e3:.2f} ms")
    assert elapsed < 0.1
