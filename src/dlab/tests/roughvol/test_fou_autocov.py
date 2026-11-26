"""fOU autocovariance E10 (spectral split quadrature, RF4), the corrected closed form (H > ½) and m(2, Δ) (Phase 6
contract §7.1, §7.2 G15–G19; gate G6).

Independent references (``dlab.tests._p6_oracle.roughvol``, computed in the test): the analytically continued closed
form (valid for every H, a second method for H < ½), the corrected u^{2H−2} closed form (H > ½, RV-02), the two-term
Cheridito-Kawaguchi-Maejima asymptote (RV-13 clarification) and the oracle's own split quadrature. Tolerance atol
1e-9·Var (contract G15).

Sources: SPEC_ROUGH_VOLATILITY §3.4 (E8, E10, m(2, Δ)), §8 Phase 2; catalog RV.C03; ERRATA RV-02, RV-13, RV-14, RV-17,
RV-24; Phase 6 contract RF4, §7.1 (E10 split quadrature), §7.2 G15–G19.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import integrate, special

from dlab.roughvol import rfsv
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import roughvol as O

NU = 0.3
LAGS = (0, 1, 5, 20, 100)


# --------------------------------------------------------------------------------------------- #
# Var (Δ = 0) and R1
# --------------------------------------------------------------------------------------------- #
def test_fou_variance_formula_R1_and_the_spec_variance_identity():
    H = np.array([0.02, 0.14, 0.3, 0.53, 0.7, 0.95])
    a = np.array([[1e-3], [0.05], [0.5]])
    got = rfsv.fou_variance(H=H, nu=NU, alpha=a)
    assert got.shape == (3, 6)
    assert_close(got, O.fou_variance(H, NU, a), rtol=1e-14, label="Var")
    # spec / RV-02: ν²H(2H−1)Γ(2H−1)α^{−2H} = ½ν²Γ(2H+1)α^{−2H} (H ≠ ½)
    spec = NU**2 * H * (2 * H - 1) * special.gamma(2 * H - 1) * a ** (-2 * H)
    assert_close(got, spec, rtol=1e-13, label="spec Var form")
    v = rfsv.fou_variance(H=0.14, nu=NU, alpha=0.5)
    assert type(v) is float
    assert rfsv.fou_variance(H=np.array([0.14]), nu=NU, alpha=0.5).shape == (1,)
    assert_close(rfsv.fou_autocov(0.0, H=0.14, nu=NU, alpha=0.5), v, rtol=1e-15, label="Cov(0) = Var")


# --------------------------------------------------------------------------------------------- #
# G15
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("H, a", [(0.53, 0.5), (0.70, 0.3)])
def test_G15_spectral_equals_the_corrected_closed_form_for_H_above_half(H, a):
    V = O.fou_variance(H, NU, a)
    got = rfsv.fou_autocov(np.array(LAGS, dtype=float), H=H, nu=NU, alpha=a)
    cf = [O.fou_autocov_closed_form(D, H, NU, a) for D in LAGS]
    assert_close(got, cf, atol=1e-9 * V, label="spectral vs corrected closed form (oracle)")
    assert_close(got, [O.fou_autocov_spectral(D, H, NU, a) for D in LAGS], atol=1e-9 * V, label="vs oracle split")
    lib_cf = rfsv.fou_autocov_closed_form(np.array(LAGS, dtype=float), H=H, nu=NU, alpha=a)
    assert_close(lib_cf, cf, atol=1e-9 * V, label="library closed form")
    assert np.all(got > 0.0)                                         # positivity only for H > ½ (RV-13)


def test_G15_negative_covariances_for_H_below_half():
    """H < ½ turns negative at large αΔ (RV-13): (H .14, α .5, Δ 5) −0.00149098; (.14, .05, 100) −0.00148693;
    (.30, .2, 20) −0.00357571, equal to the continued closed form (an independent method)."""
    for H, a, D in ((0.14, 0.5, 5), (0.14, 0.05, 100), (0.30, 0.2, 20)):
        V = O.fou_variance(H, NU, a)
        got = rfsv.fou_autocov(D, H=H, nu=NU, alpha=a)
        assert got < 0.0, (H, a, D, got)
        assert_close(got, O.fou_autocov_continued(D, H, NU, a), atol=1e-9 * V, label=f"continued {H, a, D}")
        assert_close(rfsv.fou_variance(H=H, nu=NU, alpha=a), V, rtol=1e-14, label="Var")


def test_G15_the_printed_exponent_form_is_not_what_the_library_computes():
    """RV-02: the printed u^{2−2H} form gives 0.051084 at Δ 0 (H .53, α .5) instead of Var 0.0963427510."""
    printed = O.fou_autocov_printed_form(0.0, 0.53, NU, 0.5)
    got = rfsv.fou_autocov(0.0, H=0.53, nu=NU, alpha=0.5)
    assert_close(got, O.fou_variance(0.53, NU, 0.5), rtol=1e-14, label="Var")
    assert abs(got - printed) > 0.04
    for D in (1.0, 5.0, 20.0):
        assert abs(rfsv.fou_autocov(D, H=0.53, nu=NU, alpha=0.5) - O.fou_autocov_printed_form(D, 0.53, NU, 0.5)) > 1e-3


def test_spectral_equals_the_continued_closed_form_on_a_grid():
    """Independent second method for every H (H < ½ included): ≤ 1e-9·Var over H .02–.95, α 1e-3–.5, Δ ≤ 200."""
    for H in (0.02, 0.14, 0.30, 0.45, 0.53, 0.70, 0.95):
        for a in (1e-3, 0.05, 0.5):
            V = O.fou_variance(H, NU, a)
            lags = np.array([1.0, 7.0, 50.0, 200.0])
            got = rfsv.fou_autocov(lags, H=H, nu=NU, alpha=a)
            ref = [O.fou_autocov_continued(D, H, NU, a) for D in lags]
            assert_close(got, ref, atol=1e-9 * V, label=f"H {H} alpha {a}")


def test_closed_form_domain():
    with pytest.raises(ValueError, match=r"\bH\b"):
        rfsv.fou_autocov_closed_form(5.0, H=0.3, nu=NU, alpha=0.5)
    with pytest.raises(ValueError, match=r"\bH\b"):
        rfsv.fou_autocov_closed_form(5.0, H=0.5, nu=NU, alpha=0.5)
    v = rfsv.fou_autocov_closed_form(5.0, H=0.7, nu=NU, alpha=0.3)
    assert type(v) is float
    assert_close(rfsv.fou_autocov_closed_form(0.0, H=0.7, nu=NU, alpha=0.3), O.fou_variance(0.7, NU, 0.3),
                 rtol=1e-14, label="closed form at 0")


# --------------------------------------------------------------------------------------------- #
# G16 E8 limit, G17 / G18 large lag
# --------------------------------------------------------------------------------------------- #
def test_G16_E8_limit():
    """(Var − Cov)/(½ν²Δ^{2H}) at H .14: α 1e-3 0.99999723 / 0.99995893 / 0.99959837, α 1e-4 0.99999994 /
    0.99999914 / 0.99999111 (Δ 1/5/20), atol 1e-6, against the oracle's ratio; → 1 as α → 0."""
    for a in (1e-3, 1e-4):
        lags = np.array([1.0, 5.0, 20.0])
        V = rfsv.fou_variance(H=0.14, nu=NU, alpha=a)
        ratio = (V - rfsv.fou_autocov(lags, H=0.14, nu=NU, alpha=a)) / (0.5 * NU**2 * lags**0.28)
        assert_close(ratio, [O.e8_limit_ratio(D, 0.14, NU, a) for D in lags], atol=1e-6, label=f"alpha {a}")
        assert np.all(np.abs(ratio - 1.0) < 5e-4)


@pytest.mark.parametrize("H", [0.02, 0.14, 0.30, 0.53, 0.95])
def test_G17_two_term_asymptote_at_large_alpha_delta(H):
    """Spectral / two-term CKM asymptote − 1 within 1e-4 for αΔ ∈ {50, 200, 1000, 2500} (α .5)."""
    a = 0.5
    lags = np.array([50.0, 200.0, 1000.0, 2500.0]) / a
    got = rfsv.fou_autocov(lags, H=H, nu=NU, alpha=a)
    asym = O.fou_autocov_asymptote(lags, H, NU, a)
    assert_close(got, asym, rtol=1e-4, label=f"H {H}")
    if H > 0.5:
        assert np.all(got > 0.0)
    else:
        assert np.all(got < 0.0)


def test_G18_large_lag_has_the_right_sign():
    """RV-24: H .14, α .5, Δ 5000 → ≈ −1.5759e-8 (the unsplit catalog recipe gives +5.8e-6); H .3, α .2, Δ 5000 →
    ≈ −1.7898e-6. The split quadrature matches the two-term asymptote to rel 1e-4."""
    for H, a in ((0.14, 0.5), (0.30, 0.2)):
        got, info = rfsv.fou_autocov(5000.0, H=H, nu=NU, alpha=a, return_info=True)
        assert got < 0.0
        assert info["status"] == "ok"
        assert_close(got, O.fou_autocov_asymptote(5000.0, H, NU, a), rtol=1e-4, label=f"H {H}")
        assert_close(got, O.fou_autocov_spectral(5000.0, H, NU, a), rtol=1e-6, label="oracle split")


# --------------------------------------------------------------------------------------------- #
# G19 Fig 3.4 and m2_model
# --------------------------------------------------------------------------------------------- #
def test_G19_fig34_fsv_m2():
    """FSV (H .53, α .5, ν .3): m2 at Δ 1/2/5/10/30/100 = 0.069021 / 0.114251 / 0.171432 / 0.188522 / 0.191741 /
    0.192383 → 2Var 0.192686 (atol 1e-6 vs the oracle; increasing towards 2Var)."""
    lags = np.array([1.0, 2.0, 5.0, 10.0, 30.0, 100.0])
    got = rfsv.m2_model(lags, H=0.53, nu=NU, alpha=0.5)
    assert_close(got, [O.fou_m2(D, 0.53, NU, 0.5) for D in lags], atol=1e-6, label="m2")
    two_var = 2.0 * O.fou_variance(0.53, NU, 0.5)
    assert np.all(np.diff(got) > 0.0) and np.all(got < two_var)
    assert_close(got[-1], two_var, rtol=2e-3, label="towards 2Var")
    v, info = rfsv.m2_model(5.0, H=0.53, nu=NU, alpha=0.5, return_info=True)
    assert type(v) is float and info["status"] == "ok"


def test_m2_model_alpha_to_zero_is_the_rfsv_line():
    """α → 0: m2(Δ) → ν²Δ^{2H} (E8; the RFSV line of Fig 3.4), H .14, α 1e-4."""
    lags = np.array([1.0, 5.0, 20.0])
    got = rfsv.m2_model(lags, H=0.14, nu=NU, alpha=1e-4)
    assert_close(got, NU**2 * lags**0.28, rtol=2e-5, label="RFSV line")


# --------------------------------------------------------------------------------------------- #
# R1, NaN, symmetry, info, IntegrationWarning → NaN
# --------------------------------------------------------------------------------------------- #
def test_fou_autocov_R1_shapes_nan_and_symmetry():
    v = rfsv.fou_autocov(5.0, H=0.14, nu=NU, alpha=0.5)
    assert type(v) is float
    one = rfsv.fou_autocov(np.array([5.0]), H=0.14, nu=NU, alpha=0.5)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    grid = rfsv.fou_autocov(np.array([[1.0], [5.0]]), H=np.array([0.14, 0.53]), nu=NU, alpha=0.5)
    assert grid.shape == (2, 2)
    assert_close(grid[1, 0], v, rtol=1e-15, label="broadcast cell")
    assert_close(rfsv.fou_autocov(-5.0, H=0.14, nu=NU, alpha=0.5), v, rtol=1e-15, label="symmetric in lag")
    out, info = rfsv.fou_autocov(np.array([1.0, np.nan]), H=0.14, nu=NU, alpha=0.5, return_info=True)
    assert np.isfinite(out[0]) and np.isnan(out[1])
    assert tuple(info["status"]) == ("ok", "nan_input")
    assert info["n_integration_warnings"] == 0


def _warning_quad(real_quad):
    def quad(*args, **kwargs):
        if kwargs.get("weight") == "cos" and args[2] == np.inf:
            warnings.warn("injected roundoff", integrate.IntegrationWarning, stacklevel=2)
        return real_quad(*args, **kwargs)
    return quad


def test_integration_warning_gives_nan_and_a_diagnostic(monkeypatch):
    monkeypatch.setattr(rfsv, "_quad", _warning_quad(integrate.quad))
    with warnings.catch_warnings():
        warnings.simplefilter("error")                              # nothing escapes to the caller
        v, info = rfsv.fou_autocov(5.0, H=0.14, nu=NU, alpha=0.5, return_info=True)
        arr, ainfo = rfsv.fou_autocov(np.array([0.0, 5.0]), H=0.14, nu=NU, alpha=0.5, return_info=True)
    assert np.isnan(v)
    assert info["status"] == "integration_warning"
    assert "injected roundoff" in " ".join(info["integration_warning"][0])
    assert np.isfinite(arr[0]) and np.isnan(arr[1])                  # Δ = 0 needs no quadrature
    assert ainfo["n_integration_warnings"] == 1 and tuple(ainfo["status"]) == ("ok", "integration_warning")
    assert np.isnan(rfsv.m2_model(5.0, H=0.14, nu=NU, alpha=0.5))


def test_fou_inputs_are_checked():
    for kw, name in ((dict(H=1.0, nu=NU, alpha=0.5), "H"), (dict(H=0.0, nu=NU, alpha=0.5), "H"),
                     (dict(H=0.14, nu=-0.1, alpha=0.5), "nu"), (dict(H=0.14, nu=NU, alpha=0.0), "alpha"),
                     (dict(H=0.14, nu=NU, alpha=np.inf), "alpha")):
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            rfsv.fou_autocov(1.0, **kw)
        with pytest.raises(ValueError, match=rf"\b{name}\b"):
            rfsv.fou_variance(**kw)
    with pytest.raises(ValueError, match=r"\blag\b"):
        rfsv.fou_autocov(np.inf, H=0.14, nu=NU, alpha=0.5)
    with pytest.raises(ValueError, match="return_info"):
        rfsv.fou_autocov(1.0, H=0.14, nu=NU, alpha=0.5, return_info="yes")
