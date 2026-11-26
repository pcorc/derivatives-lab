"""``dlab.roughvol.bias``: Appendix C f(θ), m^δ(Δ), Table C.1, the bias context and the RV-noise closed forms
(Phase 6 contract §7.1, §7.2 G20, G21, G23 closed forms; gate G6).

Goldens: ``dlab.tests._p6_oracle.roughvol`` computed in the test (f(θ) with the exact small-θ series, the
quadrature definition of f, m^δ, Table C.1 by a centred-sum regression, ψ / ψ' closed forms), and the spec's printed
Table C.1 to 3 decimals (the one exact replication target of the paper, spec §3.8 / §9.5).

Sources: SPEC_ROUGH_VOLATILITY §3.2 (proxy bias), §3.8 (Appendix C, Table C.1), §8 Phase 2, §9.1 test_bias, §9.4;
catalog RV.C08; ERRATA RV-03, RV-04, RV-10, RV-18; Phase 6 contract §7.1, §7.2 G20, G21, G23.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import special

from dlab.roughvol import bias
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import roughvol as O

H14 = 0.14
D14 = (2 * H14 + 1) * (2 * H14 + 2)


# --------------------------------------------------------------------------------------------- #
# f(θ) (G20)
# --------------------------------------------------------------------------------------------- #
def test_G20_f_theta_values():
    """f at θ 1e-6 … 2 (H .14) vs the oracle (rtol 1e-12); f(1) = (2^{2.28} − 4)/(1.28·2.28)."""
    theta = np.array(O.GOLDENS["G20"].setup["theta"])
    got = bias.f_theta(theta, H14)
    assert_close(got, [O.f_theta(t, H14) for t in theta], rtol=1e-12, label="f(theta)")
    assert_close(bias.f_theta(1.0, H14), (2**2.28 - 4.0) / (1.28 * 2.28), rtol=1e-14, label="f(1)")


@pytest.mark.parametrize("H", [0.02, 0.14, 0.30, 0.53, 0.95])
def test_f_theta_equals_its_quadrature_definition(H):
    """f(θ) = ∫_{−θ}^{θ} (θ − |r|)/θ² ·½(|1+r|^{2H} + |1−r|^{2H} − 2|r|^{2H}) dr (RV-03), θ ≤ 1 and θ > 1 (|1−θ|)."""
    for t in (1e-3, 5e-3, 0.05, 1.0 / 3.0, 1.0, 1.5, 2.0, 5.0):
        assert_close(bias.f_theta(t, H), O.f_theta_quad(t, H), rtol=1e-10, label=f"theta {t}")


def test_small_theta_series_avoids_the_cancellation():
    """RV-18: at θ 1e-4 the naive closed form is off by ≈ 4.8e-9; the library is within 1e-14 of the exact series
    and of the oracle, and the leading behaviour is 1 − 2θ^{2H}/((2H+1)(2H+2)) + O(θ²) (RV-03)."""
    naive = O.f_theta_closed(1e-4, H14)
    got = bias.f_theta(1e-4, H14)
    assert_close(got, O.f_theta_series(1e-4, H14), rtol=1e-14, label="series")
    assert abs(naive - got) > 1e-9
    for t in (1e-8, 1e-6, 1e-4):
        assert abs(bias.f_theta(t, H14) - (1.0 - 2.0 * t**0.28 / D14)) <= t**2
    # continuity at the switch θ = 1e-2 (series below, closed form at and above)
    assert_close(bias.f_theta(1e-2 * (1 - 1e-12), H14), bias.f_theta(1e-2, H14), rtol=1e-12, label="switch")


def test_f_theta_properties():
    theta = np.linspace(1e-6, 1.0, 10001)
    f = bias.f_theta(theta, H14)
    assert np.all((f > 0.0) & (f <= 1.0))
    assert np.all(np.diff(f) < 0.0)                                   # monotone decreasing (spec §3.8)
    assert_close(bias.f_theta(0.0, H14), 1.0, rtol=1e-15, label="f(0)")


def test_f_theta_R1_and_domain():
    assert type(bias.f_theta(0.5, H14)) is float
    assert bias.f_theta(np.array([0.5]), H14).shape == (1,)
    grid = bias.f_theta(np.array([[0.1], [0.5]]), np.array([0.1, 0.3]))
    assert grid.shape == (2, 2)
    assert_close(grid[1, 1], O.f_theta(0.5, 0.3), rtol=1e-12, label="broadcast")
    out = bias.f_theta(np.array([np.nan, 0.5]), H14)
    assert np.isnan(out[0]) and np.isfinite(out[1])
    with pytest.raises(ValueError, match="theta"):
        bias.f_theta(-0.1, H14)
    with pytest.raises(ValueError, match=r"\bH\b"):
        bias.f_theta(0.5, 1.0)


def test_m_delta():
    lags = np.array([1.0, 2.0, 10.0, 100.0])
    for w in (0.0, 1.0 / 24.0, 1.0 / 3.0, 1.0):
        got = bias.m_delta(lags, window=w, H=H14, alpha=0.3)
        assert_close(got, O.m_delta(lags, window=w, H=H14, alpha=0.3), rtol=1e-12, label=f"window {w}")
    assert_close(bias.m_delta(5.0, window=0.0, H=H14, alpha=0.3), 0.09 * 5.0**0.28, rtol=1e-14, label="delta 0")
    assert type(bias.m_delta(5.0, window=0.5, H=H14, alpha=0.3)) is float
    with pytest.raises(ValueError, match=r"\blag\b"):
        bias.m_delta(0.0, window=0.5, H=H14, alpha=0.3)
    with pytest.raises(ValueError, match="window"):
        bias.m_delta(1.0, window=-0.5, H=H14, alpha=0.3)


# --------------------------------------------------------------------------------------------- #
# Table C.1 (G21) and the bias context
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_G21_table_c1_reproduces_the_paper_to_3_decimals():
    """Exact replication (spec §3.8, §9.5): H .14, α .3, Δ 1..100 → (0.300, 0.140), (0.263, 0.161), (0.230, 0.184)."""
    t = bias.table_c1()
    printed = {0.0: (0.300, 0.140), 1.0 / 24.0: (0.263, 0.161), 1.0 / 3.0: (0.230, 0.184)}
    for i, w in enumerate(t.windows):
        a, h = printed[float(w)]
        assert round(float(t.alpha_hat[i]), 3) == pytest.approx(a, abs=1e-12)
        assert round(float(t.H_hat[i]), 3) == pytest.approx(h, abs=1e-12)


def test_G21_table_c1_vs_the_oracle_on_both_grids():
    """δ 0 / 1/24 / 1/3 / 1 on Δ 1..100 and 1..30 (RV-04: the estimation grid gives 0.258/0.168, 0.221/0.202)."""
    g = O.GOLDENS["G21"]
    for name, grid in (("grid_1_100", tuple(range(1, 101))), ("grid_1_30", tuple(range(1, 31)))):
        t = bias.table_c1(windows=(0.0, 1.0 / 24.0, 1.0 / 3.0, 1.0), deltas=grid)
        ref = O.table_c1(windows=(0.0, 1.0 / 24.0, 1.0 / 3.0, 1.0), deltas=grid)
        for i, w in enumerate(t.windows):
            r = ref[float(w)]
            assert_close([t.alpha_hat[i], t.H_hat[i]], [r["alpha_hat"], r["H_hat"]], atol=1e-9, label=f"{name} {w}")
            assert_close([t.alpha_hat[i], t.H_hat[i]], g.values[name][float(w)], atol=1e-9, label="stored")
        assert_close(t.H_bias, t.H_hat - 0.14, rtol=1e-15, atol=1e-300, label="H_bias")
        assert_close(t.alpha_ratio, t.alpha_hat / 0.3, rtol=1e-15, label="alpha_ratio")


def test_table_c1_object():
    t = bias.table_c1()
    assert t.windows.shape == t.alpha_hat.shape == t.H_hat.shape == (3,)
    assert t.deltas.shape == (100,)
    for a in (t.windows, t.alpha_hat, t.H_hat, t.deltas):
        assert not a.flags.writeable
    assert not hasattr(t, "measure")                                  # a closed-form specification: units only
    assert {"alpha_hat", "H_hat", "windows", "deltas"} <= set(t.units)
    text = t.table()
    assert "0.2626" in text and "0.1612" in text
    row = t.row(1.0 / 3.0)
    assert_close([row["alpha_hat"], row["H_hat"]], [t.alpha_hat[2], t.H_hat[2]], rtol=1e-15, label="row")
    with pytest.raises(ValueError, match="window"):
        t.row(0.5)
    with pytest.raises(ValueError, match="deltas"):
        bias.table_c1(deltas=(1, 2))
    with pytest.raises(ValueError, match="windows"):
        bias.table_c1(windows=(-0.1,))


def test_bias_context():
    for w, grid in ((1.0 / 3.0, tuple(range(1, 31))), (1.0, tuple(range(1, 31))), (1.0 / 24.0, tuple(range(1, 101)))):
        got = bias.bias_context(window=w, deltas=grid, H=0.14)
        ref = O.bias_context(window=w, deltas=grid, H=0.14)
        for k in ("H_hat", "H_bias", "alpha_hat", "alpha_ratio"):
            assert_close(got[k], ref[k], rtol=1e-12, atol=1e-15, label=f"{w} {k}")
        assert got["n_deltas"] == len(grid)
        assert_close(got["window"], w, rtol=1e-15, label="window")
    ctx = bias.bias_context(window=1.0 / 3.0, deltas=tuple(range(1, 31)), H=0.14)
    assert 0.06 < ctx["H_bias"] < 0.065                                # RV-10: +0.062 on the 1..30 grid
    assert_close(bias.bias_context(window=0.0, deltas=tuple(range(1, 31)), H=0.14)["H_bias"], 0.0, atol=1e-12,
                 label="no window")
    with pytest.raises(TypeError):
        ctx["H_bias"] = 0.0


# --------------------------------------------------------------------------------------------- #
# RV-noise closed forms (G23, [X])
# --------------------------------------------------------------------------------------------- #
def test_G23_rv_noise_closed_forms():
    """ψ'(M/2) 0.025973 / 0.006969 / 0.166285 and ψ(M/2) − log(M/2) −0.012875 / −0.003476 / −0.078891 at M 78 / 288 /
    13; Ĥ on 1..30 0.129035 / 0.136869 / 0.091143, ν̂ 0.319488 / 0.305334 / 0.410635 (H .14, ν .3)."""
    for M in (78, 288, 13):
        got = bias.rv_noise_bias(M, H=0.14, nu=0.3)
        ref = O.rv_noise_bias(M, H=0.14, nu=0.3, deltas=range(1, 31))
        assert_close([got["var_eps"], got["mean_eps"]],
                     [special.polygamma(1, M / 2.0), special.digamma(M / 2.0) - math.log(M / 2.0)],
                     rtol=1e-14, label=f"moments M {M}")
        assert_close([got["H_hat"], got["nu_hat"]], [ref["H_hat"], ref["nu_hat"]], rtol=1e-10, label=f"fit M {M}")
        assert_close(got["H_bias"], got["H_hat"] - 0.14, rtol=1e-15, atol=1e-300, label="H_bias")
        assert got["H_bias"] < 0.0 < got["nu_hat"] - 0.3                # noise biases H down and nu up
        r100 = bias.rv_noise_bias(M, H=0.14, nu=0.3, deltas=tuple(range(1, 101)))
        ref100 = O.rv_noise_bias(M, H=0.14, nu=0.3, deltas=range(1, 101))
        assert_close(r100["H_hat"], ref100["H_hat"], rtol=1e-10, label="1..100")
    with pytest.raises(ValueError, match=r"\bM\b"):
        bias.rv_noise_bias(0, H=0.14, nu=0.3)
    with pytest.raises(ValueError, match=r"\bM\b"):
        bias.rv_noise_bias(7.5, H=0.14, nu=0.3)
