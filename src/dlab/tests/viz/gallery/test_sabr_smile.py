"""Tests of the M03 gallery chart ``sabr_smile`` (Hagan SABR smile from raw parameters)."""
from __future__ import annotations

import math
import time

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.sabr_smile import GlSabrSmileData, gl_sabr_smile_data, plot_gl_sabr_smile


def _hagan_atm_independent(F, T, a, b, p, n):
    """Hagan (2002) eq. (2.18) at K = F, written from the paper."""
    fb = F ** (1.0 - b)
    return a / fb * (1.0 + ((1.0 - b) ** 2 / 24.0 * a * a / fb ** 2 + p * b * n * a / (4.0 * fb)
                            + (2.0 - 3.0 * p * p) / 24.0 * n * n) * T)


def _hagan_independent(K, F, T, a, b, p, n):
    """Hagan (2002) eq. (2.17a) in its textbook form (plain log for x(z)), away from K = F."""
    fk = (F * K) ** ((1.0 - b) / 2.0)
    L = math.log(F / K)
    z = n / a * fk * L
    # nu = 0: z/x(z) is exactly 1 (its limit as z -> 0)
    zx = 1.0 if n == 0.0 else z / math.log((math.sqrt(1.0 - 2.0 * p * z + z * z) + z - p) / (1.0 - p))
    den = fk * (1.0 + (1.0 - b) ** 2 / 24.0 * L * L + (1.0 - b) ** 4 / 1920.0 * L ** 4)
    corr = 1.0 + ((1.0 - b) ** 2 / 24.0 * a * a / fk ** 2 + p * b * n * a / (4.0 * fk)
                  + (2.0 - 3.0 * p * p) / 24.0 * n * n) * T
    return a / den * zx * corr


@pytest.fixture(scope="module")
def default() -> GlSabrSmileData:
    return gl_sabr_smile_data()


def test_defaults_valid_and_labelled(default):
    d = default
    assert d.measure == "Q-model:sabr"
    assert d.n_strikes == d.K.size == d.vol.size
    assert np.all(np.isfinite(d.vol)) and np.all(d.vol > 0.0)
    assert np.all(np.isfinite(d.vol_nu0)) and np.all(np.isfinite(d.vol_beta1))
    assert d.diagnostics["n_breakdown"] == 0 and d.diagnostics["alpha_beta1_code"] == "ok"
    for name in ("K", "vol", "vol_nu0", "vol_beta1", "atm_vol", "alpha", "beta", "rho", "nu", "F", "T", "skew_atm"):
        assert d.units[name]
    assert_close(d.K[d.n_strikes // 2], d.F, rtol=1e-14, label="K = F on the grid")


def test_atm_matches_independent_hagan_atm(default):
    d = default
    ref = _hagan_atm_independent(d.F, d.T, d.alpha, d.beta, d.rho, d.nu)
    assert_close(d.atm_vol, ref, rtol=1e-13, label="ATM vol")
    assert_close(d.vol[d.n_strikes // 2], ref, rtol=1e-12, label="smile at K = F")


def test_smile_matches_independent_hagan(default):
    d = default
    idx = [0, 10, 40, d.n_strikes - 20, d.n_strikes - 1]
    ref = [_hagan_independent(d.K[i], d.F, d.T, d.alpha, d.beta, d.rho, d.nu) for i in idx]
    assert_close(d.vol[idx], np.array(ref), rtol=1e-10, label="Hagan smile")
    ref0 = [_hagan_independent(d.K[i], d.F, d.T, d.alpha, d.beta, d.rho, 0.0) for i in idx]
    assert_close(d.vol_nu0[idx], np.array(ref0), rtol=1e-12, label="nu = 0 overlay")


def test_black_limit_flat_at_alpha():
    d = gl_sabr_smile_data(alpha=0.22, beta=1.0, rho=0.4, nu=0.0, F=100.0, T=2.0)
    assert_close(d.vol, np.full(d.n_strikes, 0.22), rtol=1e-13, label="Black limit")
    assert_close(d.atm_vol, 0.22, rtol=1e-14, label="ATM Black limit")
    assert abs(d.skew_atm) < 1e-10


def test_beta1_overlay_shares_atm_vol(default):
    d = default
    mid = d.n_strikes // 2
    assert_close(d.vol_beta1[mid], d.atm_vol, rtol=1e-9, label="beta = 1 ATM")
    ref = _hagan_atm_independent(d.F, d.T, d.alpha_beta1, 1.0, d.rho, d.nu)
    assert_close(ref, d.atm_vol, rtol=1e-9, label="independent ATM at alpha_beta1")


@pytest.mark.parametrize("beta", [1.0, 0.5])
def test_rho_sign_tilts_skew(beta):
    kw = dict(alpha=0.2 * 0.05 ** (1.0 - beta), beta=beta, nu=0.6, F=0.05, T=1.0)
    neg = gl_sabr_smile_data(rho=-0.6, **kw)
    pos = gl_sabr_smile_data(rho=0.6, **kw)
    assert neg.skew_atm < pos.skew_atm
    if beta == 1.0:     # no backbone skew: the sign of rho is the sign of the skew
        assert neg.skew_atm < 0.0 < pos.skew_atm
        assert neg.vol[0] > neg.vol[-1] and pos.vol[0] < pos.vol[-1]
    # independent finite difference of the textbook formula agrees in sign and size
    h = 1e-3
    ref = (_hagan_independent(0.05 * math.exp(h), 0.05, 1.0, kw["alpha"], beta, 0.6, 0.6)
           - _hagan_independent(0.05 * math.exp(-h), 0.05, 1.0, kw["alpha"], beta, 0.6, 0.6)) / (2 * h)
    assert_close(pos.skew_atm, ref, rtol=5e-3, atol=1e-4, label="ATM skew")


def test_overlay_switch_and_odd_grid():
    d = gl_sabr_smile_data(overlay="none", n_strikes=40)
    assert d.n_strikes == 41 and np.all(np.isnan(d.vol_nu0)) and np.all(np.isnan(d.vol_beta1))
    assert math.isnan(d.alpha_beta1)
    e = gl_sabr_smile_data(overlay="nu0")
    assert np.all(np.isfinite(e.vol_nu0)) and np.all(np.isnan(e.vol_beta1))


def test_deterministic(default):
    d2 = gl_sabr_smile_data()
    assert_close(d2.vol, default.vol, rtol=1e-15, label="repeat")
    assert d2.caption == default.caption


@pytest.mark.parametrize("kw", [
    {"alpha": 0.0}, {"alpha": -0.01}, {"beta": 1.2}, {"beta": -0.1}, {"rho": 1.0}, {"rho": -1.0}, {"nu": -0.1},
    {"F": 0.0}, {"T": -1.0}, {"span": 0.0}, {"span": float("nan")}, {"n_strikes": 2}, {"n_strikes": 10.5},
    {"overlay": "sabr"}, {"alpha": float("nan")},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_sabr_smile_data(**kw)


def test_builder_fast():
    gl_sabr_smile_data()
    t0 = time.perf_counter()
    gl_sabr_smile_data()
    assert time.perf_counter() - t0 < 0.2


def test_render(default):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_sabr_smile(default)
    try:
        for ax in fig.axes:
            if ax.get_visible():
                assert ax.get_xlabel() and ax.get_ylabel()
                assert "(" in ax.get_xlabel() and "(" in ax.get_ylabel()
        assert fig.axes[0].get_title()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("kw", [{"span": 1e6}, {"span": 10.5}, {"n_strikes": 10**7},
                                {"alpha": 5.0, "beta": 0.0, "F": 0.01, "span": 10.0}])
def test_window_and_grid_bounds_raise(kw):
    """Review regression: an unbounded span overflowed exp() into inf strikes; an unbounded grid took ~18 s."""
    with pytest.raises(ValueError):
        gl_sabr_smile_data(**kw)


def test_beta1_resolve_failure_is_reported():
    """Review regression: a failed beta = 1 re-solve printed 'alpha nan' as if it were a value."""
    d = gl_sabr_smile_data(beta=0.0, nu=1.2, T=3.0, rho=-0.9)
    assert d.diagnostics["alpha_beta1_code"] != "ok"
    assert math.isnan(d.alpha_beta1) and np.all(np.isnan(d.vol_beta1))
    assert "nan" not in d.caption and "overlay omitted" in d.caption
