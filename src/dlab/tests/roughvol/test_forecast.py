"""E11 / E12 forecasts of ``dlab.roughvol.forecast`` (Phase 6 contract §8.1, §8.2; gate G7 part A).

Rows covered (contract §8.2):

* **G12 E12 constant history** (s₀ = log 1e-4, ν .3, H .14 / .10) — point forecasts at Δ 1 / 5 / 20 and the
  integrated totals over (t, t + Δ] equal exp(s₀ + 2c(H)ν²Δ^{2H}) and its sum (rel 1e-13); a constant series is a
  fixed point of ``predict_log_var`` (rel 1e-14); every origin agrees with an independent per-origin dot product
  (the oracle's Python loop with the RF5 prefix renormalization).
* **G13 / G14 discrete correction [X]** — the ``"discrete"`` MSE_unit equals the oracle's Toeplitz (FFT) computation
  (rel 1e-10) at full and short history; left K 1000 MSE/Δ^{2H} = 0.7911 / 0.7267 / 0.7070 (H .14, Δ 1 / 5 / 20,
  point-sampled; compared with the oracle's stored values at rel 1e-10); the exact bias of ``"paper"``,
  exp(2ν²(MSE_unit − cΔ^{2H})) = 1.017503 / 1.009086 / 1.005128 (RV-01 clarification; rel 1e-10, tighter than the
  contract's 1e-6).
* **G14b total-variance bias** (integrated target, plan §4 Phase 6) — on the constant history (H .14, ν .3, K 1000)
  ``predict_total_variance(..., correction="discrete")`` equals the exact Gaussian conditional expectation
  Σ_{j≤Δ} exp(s₀ + 2ν²MSE_unit(w_j, j, H)) (rel 1e-10), and (exact total) / (``"paper"`` total) equals
  ``_p6_oracle.roughvol.total_variance_bias`` = 1.017503 / 1.012313 / 1.007600 at Δ 1 / 5 / 20 (rel 1e-10).
* **overflow (RF10)** — an exponent beyond the float range gives NaN plus a diagnostic (code ``"overflow"``), never
  a clipped value and never a RuntimeWarning (VF4).
* the ``KernelPrediction`` schema (label ``"P-forecast:rfsv"``, read-only arrays, units), the input policy
  (NaN raises, D-inf, RF2) and the performance guard (4000 origins of ``predict_log_var`` ≤ 0.1 s; contract
  measured 1.55 ms).

Golden sources: ``dlab.tests._p6_oracle.roughvol`` (``kernel_predict_path``, ``kernel_predict_last``,
``e12_point_constant``, ``e12_total_constant``, ``predict_variance_last``, ``predict_total_variance_last``,
``mse_unit``, ``point_correction_ratio``, ``exact_total_variance_constant``, ``total_variance_bias``), computed
inside each test; the test paths are the oracle's own Davies-Harte fBM. Never the code under test.

Sources: Phase 6 interface contract §0.3 RF2, RF5, RF6, RF10, VF4, VF6, §8.1, §8.2 (G12–G14b), Appendix A;
SPEC_ROUGH_VOLATILITY §3.5, §3.6, §6.5, §9.1, §9.2; catalog RV.C04; ERRATA RV-01, RV-05, RV-15, RV-16, RV-19.
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pytest

from dlab.roughvol import forecast as F
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import roughvol as O

S0 = math.log(1e-4)
NU = 0.3


def rough_log_rv(n: int, seed_index: int = 0, H: float = 0.14) -> np.ndarray:
    """log RV = 2·log σ with log σ = ν·fBM (oracle Davies-Harte) shifted to the 1e-4 level."""
    rng = independent_seeds(4, base=7101)[seed_index]
    return 2.0 * O.fbm_levels(NU * O.fgn_davies_harte(n - 1, H, rng=rng))[0] + S0


# --------------------------------------------------------------------------------------------- #
# E11 log-variance forecasts
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("delta", [1, 5, 20])
def test_predict_log_var_matches_the_per_origin_loop_oracle(delta):
    s = rough_log_rv(1300)
    kp = F.predict_log_var(s, H=0.14, delta=delta)
    assert_close(kp.values, O.kernel_predict_path(s, 0.14, delta), rtol=1e-12, atol=1e-12,
                 label=f"np.convolve route vs per-origin loop, Δ {delta}")
    t = np.arange(s.size)
    assert np.array_equal(kp.short_history, t + 1 < 1000)
    used = np.minimum(t + 1, 1000)
    assert_close(kp.raw_mass, O.kernel_W(used / float(delta), 0.14), rtol=1e-12)


def test_predict_log_var_last_origin_equals_an_independent_dot_product():
    s = rough_log_rv(2500, 1)
    for delta in (1, 5, 20):
        kp = F.predict_log_var(s, H=0.14, delta=delta, K=1000)
        assert_close(kp.values[-1], O.kernel_predict_last(s, 0.14, delta, 1000), rtol=1e-13)
        assert_close(kp.values[700], O.kernel_predict_last(s[:701], 0.14, delta, 1000), rtol=1e-13)
    kp = F.predict_log_var(s, H=0.10, delta=5, K=250)
    assert_close(kp.values[-1], O.kernel_predict_last(s, 0.10, 5, 250), rtol=1e-13)


@pytest.mark.parametrize("delta", [1, 5, 20])
def test_g12_constant_series_is_a_fixed_point(delta):
    s = np.full(1500, S0)
    assert_close(F.predict_log_var(s, H=0.14, delta=delta).values, S0, rtol=1e-14)


# --------------------------------------------------------------------------------------------- #
# E12 point and total forecasts
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("H", [0.14, 0.10])
def test_g12_e12_constant_history_point_and_totals(H):
    s = np.full(1200, S0)
    for delta in (1, 5, 20):
        kp = F.predict_variance(s, H=H, nu_log_sigma=NU, delta=delta)
        assert_close(kp.values, O.e12_point_constant(S0, H=H, nu=NU, delta=delta), rtol=1e-13,
                     label=f"point H {H} Δ {delta}")
        path, total = F.predict_total_variance(s, H=H, nu_log_sigma=NU, horizon=delta)
        assert path.shape == total.shape == (delta,)
        assert_close(path, O.e12_point_constant(S0, H=H, nu=NU, delta=np.arange(1, delta + 1)), rtol=1e-13)
        assert_close(total[-1], O.e12_total_constant(S0, H=H, nu=NU, horizon=delta), rtol=1e-13,
                     label=f"total H {H} Δ {delta}")
        assert_close(total, np.cumsum(path), rtol=1e-15)


@pytest.mark.parametrize("correction,rtol", [("paper", 1e-12), ("discrete", 1e-10)])
def test_e12_on_a_rough_path_matches_the_oracle_at_full_and_short_history(correction, rtol):
    s = rough_log_rv(1300, 2)
    kp = F.predict_variance(s, H=0.14, nu_log_sigma=NU, delta=5, correction=correction)
    for t in (0, 1, 10, 998, 999, 1000, 1299):
        assert_close(kp.values[t], O.predict_variance_last(s[:t + 1], H=0.14, nu=NU, delta=5, correction=correction),
                     rtol=rtol, label=f"{correction} origin {t}")
    for n in (40, 1300):
        path, total = F.predict_total_variance(s[:n], H=0.14, nu_log_sigma=NU, horizon=20, correction=correction)
        o_path, o_total = O.predict_total_variance_last(s[:n], H=0.14, nu=NU, horizon=20, correction=correction)
        assert_close(path, o_path, rtol=rtol, label=f"{correction} path n {n}")
        assert_close(total, o_total, rtol=rtol, label=f"{correction} total n {n}")


@pytest.mark.parametrize("delta", [1, 5, 20])
def test_g13_discrete_mse_equals_the_oracle_toeplitz_computation(delta):
    s = np.full(1000, S0)
    kp = F.predict_variance(s, H=0.14, nu_log_sigma=1.0, delta=delta, correction="discrete")
    mse = kp.diagnostics["mse_unit"]
    assert mse.shape == (1000,)
    ref = O.mse_unit(O.kernel_weights(0.14, delta, 1000)["weights"], delta, 0.14)
    assert_close(mse[-1], ref, rtol=1e-10, label="full history")
    stored = O.GOLDENS["G13"].values["left_K1000"][(1, 5, 20).index(delta)]
    assert_close(mse[-1] / delta ** 0.28, stored, rtol=1e-10, label="MSE/Δ^{2H} (0.7911 / 0.7267 / 0.7070)")
    assert_close(kp.diagnostics["half_variance"], 2.0 * mse, rtol=1e-15)
    for t in (0, 1, 2, 9, 99, 500):
        ref_t = O.mse_unit(O.kernel_weights(0.14, delta, 1000, n_hist=t + 1)["weights"], delta, 0.14)
        assert_close(mse[t], ref_t, rtol=1e-10, label=f"short history origin {t}")
    assert_close(mse[0], delta ** 0.28, rtol=1e-13)                # one lag: MSE = G(Δ) = Δ^{2H}


def test_g14_exact_bias_of_the_paper_point_correction():
    s = np.full(1000, S0)
    for delta in (1, 5, 20):
        disc = F.predict_variance(s, H=0.14, nu_log_sigma=NU, delta=delta, correction="discrete").values[-1]
        paper = F.predict_variance(s, H=0.14, nu_log_sigma=NU, delta=delta, correction="paper").values[-1]
        assert_close(disc / paper, O.point_correction_ratio(H=0.14, nu=NU, delta=delta), rtol=1e-10,
                     label=f"RV-01 ratio Δ {delta}")


def test_g14b_total_variance_bias_of_the_integrated_target():
    s = np.full(1000, S0)
    for delta in (1, 5, 20):
        exact = O.exact_total_variance_constant(S0, H=0.14, nu=NU, horizon=delta)
        _, disc = F.predict_total_variance(s, H=0.14, nu_log_sigma=NU, horizon=delta, correction="discrete")
        _, paper = F.predict_total_variance(s, H=0.14, nu_log_sigma=NU, horizon=delta, correction="paper")
        assert_close(disc[-1], exact, rtol=1e-10, label=f"discrete total = exact, Δ {delta}")
        assert_close(exact / paper[-1], O.total_variance_bias(0.14, NU, delta, "paper"), rtol=1e-10,
                     label=f"paper total bias Δ {delta}")


def test_predict_total_variance_info_reports_the_kernel_state():
    s = rough_log_rv(300, 3)
    path, total, info = F.predict_total_variance(s, H=0.14, nu_log_sigma=NU, horizon=5, K=1000, return_info=True)
    assert info["K"] == 1000 and info["K_used"] == 300 and info["short_history"] is True
    m = np.array([O.kernel_predict_last(s, 0.14, j, 1000) for j in range(1, 6)])
    assert_close(info["log_variance"], m, rtol=1e-13)
    half = 2.0 * O.c_H(0.14) * NU**2 * np.arange(1, 6) ** 0.28
    assert_close(info["half_variance"], half, rtol=1e-13)
    assert_close(info["raw_mass"], [O.kernel_W(300 / j, 0.14) for j in range(1, 6)], rtol=1e-12)
    assert_close(path, np.exp(info["log_variance"] + info["half_variance"]), rtol=1e-15)
    assert info["correction"] == "paper" and info["variance_rule"] == "lognormal: exp(m + v/2)"
    assert "code" not in info


# --------------------------------------------------------------------------------------------- #
# RF10 overflow
# --------------------------------------------------------------------------------------------- #
def test_rf10_overflow_gives_nan_with_a_diagnostic_never_a_clipped_value():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = np.full(50, 800.0)
        assert_close(F.predict_log_var(s, H=0.14, delta=1).values, 800.0, rtol=1e-14)
        kp = F.predict_variance(s, H=0.14, nu_log_sigma=NU, delta=1)
        assert np.isnan(kp.values).all()
        assert kp.diagnostics["code"] == "overflow" and kp.diagnostics["n_overflow"] == 50
        path, total, info = F.predict_total_variance(s, H=0.14, nu_log_sigma=NU, horizon=3, return_info=True)
        assert np.isnan(path).all() and np.isnan(total).all() and info["code"] == "overflow"
        # partial overflow: only the origins whose exponent passes log(max float) ≈ 709.78 become NaN
        s = np.linspace(705.0, 712.0, 60)
        kp = F.predict_variance(s, H=0.14, nu_log_sigma=0.01, delta=1, K=5)
        bad = np.isnan(kp.values)
        assert 0 < bad.sum() < s.size and kp.diagnostics["n_overflow"] == int(bad.sum())
        t = int(np.flatnonzero(~bad)[-1])
        assert_close(kp.values[t], O.predict_variance_last(s[:t + 1], H=0.14, nu=0.01, delta=1, K=5), rtol=1e-12)
        # a vol-of-vol whose square overflows is an overflow, not an OverflowError
        kp = F.predict_variance(np.full(5, S0), H=0.14, nu_log_sigma=1e200, delta=1)
        assert np.isnan(kp.values).all() and kp.diagnostics["code"] == "overflow"


# --------------------------------------------------------------------------------------------- #
# schema, input policy, performance
# --------------------------------------------------------------------------------------------- #
def test_kernel_prediction_schema():
    s = rough_log_rv(64)
    lv = F.predict_log_var(s, H=0.14, delta=5, K=30)
    v = F.predict_variance(s, H=0.14, nu_log_sigma=NU, delta=5, K=30)
    for kp, kind in ((lv, "log_var"), (v, "variance")):
        assert kp.kind == kind and kp.measure == "P-forecast:rfsv" and kp.delta == 5
        assert_close(kp.H, 0.14, rtol=1e-15)
        assert kp.values.shape == kp.short_history.shape == kp.raw_mass.shape == (64,)
        assert kp.short_history.dtype == bool
        for arr in (kp.values, kp.short_history, kp.raw_mass):
            with pytest.raises(ValueError):
                arr[0] = 0
        for field in ("values", "short_history", "raw_mass", "delta", "H"):
            assert kp.units[field], field
        assert kp.diagnostics["K"] == 30 and kp.diagnostics["n_short_history"] == 29
    assert v.diagnostics["correction"] == "paper"
    assert v.diagnostics["variance_rule"] == "lognormal: exp(m + v/2)"
    assert_close(v.diagnostics["half_variance"], 2.0 * O.c_H(0.14) * NU**2 * 5**0.28, rtol=1e-14)
    assert_close(v.values, np.exp(lv.values + v.diagnostics["half_variance"]), rtol=1e-15)
    assert "mse_unit" not in v.diagnostics and "code" not in v.diagnostics


@pytest.mark.parametrize("bad", [[S0, np.nan], [S0, np.inf], [S0, -np.inf], [[S0, S0]], [], [True, False],
                                 ["a", "b"], None, S0, [[S0], [S0, S0]]])
def test_predict_functions_refuse_bad_log_rv_naming_it(bad):
    with pytest.raises(ValueError, match=r"^log_rv"):
        F.predict_log_var(bad, H=0.14, delta=1)
    with pytest.raises(ValueError, match=r"^log_rv"):
        F.predict_variance(bad, H=0.14, nu_log_sigma=NU, delta=1)
    with pytest.raises(ValueError, match=r"^log_rv"):
        F.predict_total_variance(bad, H=0.14, nu_log_sigma=NU, horizon=1)


@pytest.mark.parametrize("kw,name", [
    ({"H": 0.5}, "H"), ({"H": 0.0}, "H"), ({"H": 0.7}, "H"), ({"H": np.nan}, "H"), ({"H": True}, "H"),
    ({"nu_log_sigma": -0.1}, "nu_log_sigma"), ({"nu_log_sigma": np.inf}, "nu_log_sigma"),
    ({"nu_log_sigma": np.nan}, "nu_log_sigma"), ({"nu_log_sigma": True}, "nu_log_sigma"),
    ({"K": 0}, "K"), ({"correction": "exact"}, "correction"),
])
def test_predict_variance_refuses_bad_parameters_naming_them(kw, name):
    args = {"H": 0.14, "nu_log_sigma": NU, "delta": 1, **kw}
    with pytest.raises(ValueError, match=rf"^{name}"):
        F.predict_variance(np.full(10, S0), **args)
    total_args = {k: v for k, v in args.items() if k != "delta"}
    with pytest.raises(ValueError, match=rf"^{name}"):
        F.predict_total_variance(np.full(10, S0), horizon=2, **total_args)


@pytest.mark.parametrize("bad", [0, -1, 1.5, 2.0, True, None])
def test_horizons_must_be_positive_ints(bad):
    with pytest.raises(ValueError, match=r"^delta"):
        F.predict_log_var(np.full(10, S0), H=0.14, delta=bad)
    with pytest.raises(ValueError, match=r"^delta"):
        F.predict_variance(np.full(10, S0), H=0.14, nu_log_sigma=NU, delta=bad)
    with pytest.raises(ValueError, match=r"^horizon"):
        F.predict_total_variance(np.full(10, S0), H=0.14, nu_log_sigma=NU, horizon=bad)


def test_return_info_must_be_a_bool():
    with pytest.raises(ValueError, match=r"^return_info"):
        F.predict_total_variance(np.full(10, S0), H=0.14, nu_log_sigma=NU, horizon=2, return_info=1)


@pytest.mark.performance
def test_performance_predict_log_var_4000_origins():
    """Contract §8.2: 4000 origins of ``predict_log_var`` ≤ 0.1 s (np.convolve, measured 1.55 ms)."""
    s = rough_log_rv(4000)
    F.predict_log_var(s, H=0.14, delta=20)                         # warm the (H, Δ, K) cache
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        F.predict_log_var(s, H=0.14, delta=20)
        times.append(time.perf_counter() - t0)
    assert min(times) <= 0.1, times
