"""The RFSV forecast kernel (E11) and c(H) of ``dlab.roughvol.forecast`` (Phase 6 contract §8.1, §8.2; gate G7 part A).

Rows covered (contract §8.2):

* **G08 kernel identity (MC1)** — ∫_0^∞ du/((u+1)u^{H+½}) = π/cos(Hπ) at H .10 / .14 / .30 / .45 normalizes the
  library's first bucket; the bucket masses match a per-bucket quadrature of the kernel
  c0·∫_{k/Δ}^{(k+1)/Δ} du/((u+1)u^{H+½}), c0 = cos(Hπ)/π, for k ≤ 5 (rel 1e-11: at least the 1.75e-12 cross-scipy
  spread of ``betainc``) and at k = 5000 (the complement form; the cancelling form fails, RV-15); the tail beyond
  r = 1 (0.3386855499 at H .14, 0.3840919345 at H .10; RV-05) equals an in-test quadrature of
  c0·∫_0^1 v^{H−½}/(1+v) dv; the tails at R = 1e2 / 1e4 / 1e6 (RV-15); the 0.95-mass lookback
  r = 30.369698 / 46.498710 (RV-05) is where the library's retained mass crosses 0.95 (K = ⌈rΔ⌉ at Δ 20).
* **G09 weights (H .14)** — raw masses at Δ 1 / 5 / 20, k ≤ 5 equal the oracle's ``betainc`` masses (rel 1e-12);
  the telescoping sum Σ_{k<K} w_k = W(K/Δ) (rel 1e-12); renormalized Σ = 1 (atol 1e-14); strictly positive and
  decreasing; the H → 0 limit W(1) = ½.
* **G10 retained mass** — W(K/Δ) at K 1000 (H .14, .10) and K 500 (H .14), Δ 1 / 5 / 20 (rel 1e-12).
* **G11 c(H)** — H .05 / .10 / .14 / .30 / .4999 vs the oracle's Γ form (rel 1e-12) and its independent
  Mandelbrot-van Ness quadrature (rel 1e-10); c(½ − ε) → 1; the log-space Γ evaluation equals
  ``scipy.special.gamma`` for safe H (spec §9.1 test_forecast).
* **domain (RF2)** — H = ½, 0 and 0.6 raise in ``kernel_weights`` and ``c_H`` (ERRATA RV-19: only forecast.py
  restricts H to (0, ½)).
* RF5 short-history prefix rule and the per-(H, Δ, K) cache; R1 shapes and the D-inf policy of ``c_H``; the
  ``KernelWeights`` schema; the performance guard (betainc weights K 1000 ≤ 10 ms; contract measured 0.30 ms).

Golden sources: ``dlab.tests._p6_oracle.roughvol`` (``kernel_bucket_masses``, ``kernel_bucket_masses_quad``,
``kernel_W``, ``kernel_Wc``, ``kernel_weights``, ``kernel_mass_quantile``, ``c_H``, ``c_H_mvn``) computed inside each
test, and in-test ``scipy.integrate.quad`` / ``scipy.special.gamma``; never the code under test.

Sources: Phase 6 interface contract §0.3 RF2, RF5, §8.1, §8.2 (G08–G11), Appendix A; SPEC_ROUGH_VOLATILITY §3.5,
§6.5, §9.1; catalog RV.C04; ERRATA RV-05, RV-15, RV-19, RV-01.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy import integrate, special

from dlab.roughvol import forecast as F
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import roughvol as O

H_GRID = (0.05, 0.10, 0.14, 0.30, 0.4999)


# --------------------------------------------------------------------------------------------- #
# G11 c(H)
# --------------------------------------------------------------------------------------------- #
def test_g11_c_H_matches_the_oracle_and_the_mandelbrot_van_ness_quadrature():
    got = F.c_H(np.array(H_GRID))
    assert_close(got, O.c_H(np.array(H_GRID)), rtol=1e-12, label="c(H) vs oracle Gamma form")
    for H, c in zip(H_GRID, got):
        assert_close(c, O.c_H_mvn(H), rtol=1e-10, label=f"c({H}) vs Mandelbrot-van Ness quadrature")


def test_c_H_tends_to_one_at_one_half_and_matches_scipy_gamma():
    """Spec §3.6: c(H → ½) = Γ(1)/(Γ(1)Γ(1)) = 1; the gammaln route equals the direct Γ ratio for safe H."""
    for eps in (1e-4, 1e-6, 1e-9):
        assert_close(F.c_H(0.5 - eps), 1.0, atol=10 * eps)
    for H in (0.02, 0.14, 0.3, 0.45):
        direct = special.gamma(1.5 - H) / (special.gamma(H + 0.5) * special.gamma(2.0 - 2.0 * H))
        assert_close(F.c_H(H), direct, rtol=1e-13)


def test_c_H_follows_r1_and_the_d_inf_policy():
    assert type(F.c_H(0.14)) is float
    assert type(F.c_H(np.float64(0.14))) is float
    assert type(F.c_H(np.array(0.14))) is float
    one = F.c_H([0.14])
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    grid = F.c_H(np.full((2, 3), 0.2))
    assert grid.shape == (2, 3)
    cells = F.c_H(np.array([0.1, np.nan, 0.3]))                 # NaN propagates cell by cell
    assert np.isnan(cells[1]) and np.isfinite(cells[[0, 2]]).all()
    assert math.isnan(F.c_H(float("nan")))
    for bad in (np.inf, -np.inf, [0.1, np.inf]):
        with pytest.raises(ValueError, match=r"^H"):
            F.c_H(bad)
    for bad in (True, None, "0.1", [True, False], [[0.1], [0.1, 0.2]]):
        with pytest.raises(ValueError, match=r"^H"):
            F.c_H(bad)


@pytest.mark.parametrize("H", [0.5, 0.0, 0.6, -0.1, 1.0])
def test_domain_rf2_c_H_refuses_H_outside_the_open_interval(H):
    with pytest.raises(ValueError, match=r"^H must lie in \(0, 1/2\)"):
        F.c_H(H)
    with pytest.raises(ValueError, match=r"^H must lie in \(0, 1/2\)"):
        F.c_H([0.1, H])


# --------------------------------------------------------------------------------------------- #
# G09 weights, G10 retained mass
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("delta", [1, 5, 20])
def test_g09_raw_bucket_masses_match_the_oracle_and_per_bucket_quadrature(delta):
    kw = F.kernel_weights(0.14, delta)
    raw = kw.weights * kw.raw_mass
    assert_close(raw[:6], O.kernel_bucket_masses(0.14, delta, 6), rtol=1e-12, label="betainc oracle")
    assert_close(raw[:6], O.kernel_bucket_masses_quad(0.14, delta, range(6)), rtol=1e-11,
                 label="per-bucket quadrature (MC1)")


@pytest.mark.parametrize("delta", [1, 5, 20])
def test_g09_telescoping_renormalization_positivity_and_decay(delta):
    kw = F.kernel_weights(0.14, delta, K=1000)
    assert kw.K == 1000 and kw.K_used == 1000 and kw.renormalized and not kw.short_history
    assert kw.weights.shape == (1000,)
    assert_close(kw.raw_mass, O.kernel_W(1000 / delta, 0.14), rtol=1e-12, label="Σ w_k = W(K/Δ)")
    assert_close(kw.weights.sum(), 1.0, atol=1e-14)
    assert np.all(kw.weights > 0)
    assert np.all(np.diff(kw.weights) < 0)
    assert_close(kw.weights, O.kernel_weights(0.14, delta, 1000)["weights"], rtol=1e-12)
    assert_close(kw.diagnostics["tail_mass"], O.kernel_Wc(1000 / delta, 0.14), rtol=1e-12)


def test_g09_h_to_zero_limit_retains_half_the_mass_in_one_horizon():
    kw = F.kernel_weights(1e-9, 1, K=1)
    assert_close(kw.raw_mass, O.kernel_W(1.0, 1e-9), rtol=1e-12)
    assert_close(kw.raw_mass, 0.5, atol=1e-8)


@pytest.mark.parametrize("H,K,expected_key", [(0.14, 1000, "H0.14_K1000"), (0.10, 1000, "H0.10_K1000"),
                                              (0.14, 500, "H0.14_K500")])
def test_g10_retained_mass(H, K, expected_key):
    got = [F.kernel_weights(H, d, K=K).raw_mass for d in (1, 5, 20)]
    assert_close(got, [O.kernel_W(K / d, H) for d in (1, 5, 20)], rtol=1e-12, label=expected_key)


# --------------------------------------------------------------------------------------------- #
# G08 identity, tails, 0.95-mass lookback
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("H", [0.14, 0.10])
def test_g08_tail_beyond_one_horizon_equals_an_independent_quadrature(H):
    """RV-05: the normalized tail mass beyond r = 1 is c0·∫_1^∞ du/((u+1)u^{H+½}) = c0·∫_0^1 v^{H−½}/(1+v) dv."""
    c0 = math.cos(H * math.pi) / math.pi
    tail = c0 * integrate.quad(lambda v: 1.0 / (1.0 + v), 0.0, 1.0, weight="alg", wvar=(H - 0.5, 0.0),
                               epsabs=0.0, epsrel=1e-13)[0]
    kw = F.kernel_weights(H, 1, K=1)
    assert_close(kw.diagnostics["tail_mass"], tail, rtol=1e-11)
    assert_close(1.0 - kw.raw_mass, tail, rtol=1e-11)
    assert_close(kw.diagnostics["tail_mass"], O.kernel_Wc(1.0, H), rtol=1e-12)


@pytest.mark.parametrize("H", [0.10, 0.14, 0.30, 0.45])
def test_g08_mc1_identity_normalizes_the_kernel(H):
    """MC1: ∫_0^∞ du/((u+1)u^{H+½}) = π/cos(Hπ) (oracle quadrature 3.303265999194 / 3.472036611889 / 5.344796660578 /
    20.082484079080 at H .10 / .14 / .30 / .45). The library's first bucket at Δ 1 is the unnormalized integral over
    [0, 1) (in-test quadrature with the algebraic endpoint weight) divided by that constant, and the bucket mass
    plus its ``betainc`` tail is 1."""
    total = O.kernel_identity_quad(H)
    assert_close(total, math.pi / math.cos(H * math.pi), rtol=1e-12, label="MC1 identity (quadrature)")
    head = integrate.quad(lambda u: 1.0 / (1.0 + u), 0.0, 1.0, weight="alg", wvar=(-H - 0.5, 0.0), epsabs=0.0,
                          epsrel=1e-13)[0]
    kw = F.kernel_weights(H, 1, K=1)
    assert_close(kw.raw_mass * total, head, rtol=1e-11, label="bucket 0 = c0 · ∫_0^1")
    assert_close(kw.raw_mass + kw.diagnostics["tail_mass"], 1.0, rtol=1e-14)


def test_g08_rv15_complement_form_keeps_far_buckets_accurate():
    """RV-15: at k 5000 (Δ 1, H .14) the library's complement-form bucket agrees with a per-bucket quadrature (G08
    documentation: 1.3e-12 relative), while the cancelling form W((k+1)/Δ) − W(k/Δ) is off by 2.3e-10, so the
    tolerance below separates the two forms."""
    kw = F.kernel_weights(0.14, 1, K=5001)
    quad = O.kernel_bucket_masses_quad(0.14, 1, [5000])[0]
    assert_close((kw.weights * kw.raw_mass)[5000], quad, rtol=1e-11, label="complement form, k 5000")
    naive = O.kernel_bucket_masses_naive(0.14, 1, 5001)[5000]
    assert abs(naive / quad - 1.0) > 1e-11


@pytest.mark.parametrize("R", [100, 10_000, 1_000_000])
def test_g08_rv15_truncated_tails(R):
    """Tails Wc(R) beyond R = 1e2 / 1e4 / 1e6 lags at Δ 1 (2.3526e-2 / 1.2394e-3 / 6.5048e-5, H .14; RV-15)."""
    try:
        kw = F.kernel_weights(0.14, 1, K=R)
        assert_close(kw.diagnostics["tail_mass"], O.kernel_Wc(float(R), 0.14), rtol=1e-12)
        assert_close(kw.raw_mass + kw.diagnostics["tail_mass"], 1.0, rtol=1e-14)
        assert_close(kw.raw_mass, O.kernel_W(float(R), 0.14), rtol=1e-12, label="telescoped Σ w_k = W(R)")
    finally:
        if R > 100_000:
            F._kernel_table.cache_clear()                           # do not keep 24 MB of tables for the session


@pytest.mark.parametrize("H", [0.14, 0.10])
def test_g08_rv05_lookback_for_095_mass_at_horizon_20(H):
    """RV-05: 0.95 retained mass needs r = 30.37 (H .14) / 46.50 (H .10), i.e. K = 608 / 930 sessions at Δ 20."""
    r = O.kernel_mass_quantile(H, 0.95)
    k_star = math.ceil(r * 20)
    assert k_star == {0.14: 608, 0.10: 930}[H]
    assert F.kernel_weights(H, 20, K=k_star - 1).raw_mass < 0.95 <= F.kernel_weights(H, 20, K=k_star).raw_mass


# --------------------------------------------------------------------------------------------- #
# RF5 short-history prefix rule, cache
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("n_hist", [1, 37, 999, 1000, 5000])
def test_rf5_short_history_prefix_renormalized_by_its_cumulative_mass(n_hist):
    kw = F.kernel_weights(0.14, 5, K=1000, n_hist=n_hist)
    ref = O.kernel_weights(0.14, 5, 1000, n_hist=n_hist)
    assert kw.K == 1000 and kw.K_used == ref["K_used"] == min(1000, n_hist)
    assert kw.short_history is ref["short_history"] is (n_hist < 1000)
    assert_close(kw.weights, ref["weights"], rtol=1e-12)
    assert_close(kw.weights.sum(), 1.0, atol=1e-14)
    assert_close(kw.raw_mass, O.kernel_W(kw.K_used / 5.0, 0.14), rtol=1e-12)


def test_rf5_cache_is_per_H_delta_K_not_per_K_used():
    F._kernel_table.cache_clear()
    full = F.kernel_weights(0.23, 7, K=400)
    misses = F._kernel_table.cache_info().misses
    for n_hist in (1, 3, 50, 399, 400, 900):
        short = F.kernel_weights(0.23, 7, K=400, n_hist=n_hist)
        assert_close(short.weights * short.raw_mass, (full.weights * full.raw_mass)[:short.K_used], rtol=1e-15)
    assert F._kernel_table.cache_info().misses == misses
    F.kernel_weights(0.23, 7, K=401)
    assert F._kernel_table.cache_info().misses == misses + 1


# --------------------------------------------------------------------------------------------- #
# schema and input policy
# --------------------------------------------------------------------------------------------- #
def test_kernel_weights_schema_is_read_only_with_units_for_every_numeric_field():
    kw = F.kernel_weights(0.14, 5, K=50, n_hist=20)
    assert_close(kw.H, 0.14, rtol=1e-15)
    assert type(kw.H) is float and kw.delta == 5 and type(kw.delta) is int
    assert type(kw.raw_mass) is float and type(kw.K) is int and type(kw.K_used) is int
    with pytest.raises(ValueError):
        kw.weights[0] = 1.0
    with pytest.raises(AttributeError):
        kw.H = 0.2
    for field in ("weights", "raw_mass", "K", "K_used", "H", "delta"):
        assert kw.units[field], field
    assert kw.diagnostics["alignment"] == "left"
    assert kw != F.kernel_weights(0.14, 5, K=50, n_hist=20)        # eq=False: identity equality


@pytest.mark.parametrize("H", [0.5, 0.0, 0.6, -0.1, float("nan"), float("inf"), True, None, "0.1"])
def test_domain_rf2_kernel_weights_refuses_bad_H(H):
    with pytest.raises(ValueError, match=r"^H"):
        F.kernel_weights(H, 1)


@pytest.mark.parametrize("kw,name", [
    ({"delta": 0}, "delta"), ({"delta": -2}, "delta"), ({"delta": 1.5}, "delta"), ({"delta": True}, "delta"),
    ({"delta": 2.0}, "delta"), ({"K": 0}, "K"), ({"K": 10.0}, "K"), ({"n_hist": 0}, "n_hist"),
    ({"n_hist": False}, "n_hist"), ({"alignment": "centered"}, "alignment"),
])
def test_kernel_weights_refuses_bad_arguments_naming_them(kw, name):
    args = {"delta": 1, **kw}
    delta = args.pop("delta")
    with pytest.raises(ValueError, match=rf"^{name}"):
        F.kernel_weights(0.14, delta, **args)


def test_module_constants():
    assert F.DEFAULT_K == 1000
    assert F.HURST_GUARDRAIL == (0.02, 0.45)


@pytest.mark.performance
def test_performance_betainc_weights_k1000():
    """Contract §8.2: betainc weights K 1000 ≤ 10 ms (measured 0.30 ms); fresh H values so nothing is cached."""
    times = []
    for i in range(5):
        H = 0.1 + 0.01 * i + 1e-7
        t0 = time.perf_counter()
        F.kernel_weights(H, 20, K=1000)
        times.append(time.perf_counter() - t0)
    assert min(times) <= 0.010, times
