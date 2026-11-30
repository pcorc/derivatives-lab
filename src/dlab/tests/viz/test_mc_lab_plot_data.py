"""MASTER Phase 4 charts: ``dlab.viz.mc_lab`` plot data (Phase 8 contract §5.1, §5.2 H93-G12; ERRATA MS-37, MS-38).

* ``mc_se_ladder_data(ladder)``: the SE-ladder chart data equal the ``SELadder`` fields (wiring); the orderings
  asserted are MS-38's robust ones on the data: plain > antithetic (ATM / ITM cells only) > Δ-CV > Δ+Γ-CV with
  every SE ratio ≥ 1.1, the combined estimator only within a band of Δ+Γ (VRF ratio in [0.8, 1.25]); antithetic +
  Δ-CV is never asserted better than Δ-CV. The caption states the caveat.
* ``mc_merton_smile_data``: prices equal ``merton.price`` (wiring); implied vols equal a Brent inversion (oracle
  Black-Scholes) of the independent ``_p5_oracle.merton_series`` prices at 1e-9; per MS-37 the call price is
  convex in K on the ladder, IV convexity is asserted only near the money (|x| ≤ σ√T, x = ln K/F), the ATM skew
  sign equals sign(μ_J) for μ_J = ±0.1 (no sign assertion at μ_J = 0, where the compensator tilts the smile), and
  the caption says the smile is concave in the wings (the wing concavity of MS-37's own example is checked).

Sources: Phase 8 contract §5.1 (viz/mc_lab.py), §5.2 H93-G12; SPEC_DERIVATIVES_LAB Phase 4 charts; ERRATA MS-37,
MS-38.
"""
from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from dlab.models import merton, paths
from dlab.tests import _p5_oracle as P5
from dlab.tests._helpers import assert_close
from dlab.viz import mc_lab as VM

KS = np.array([90.0, 100.0, 110.0])
MS37 = dict(S=100.0, r=0.03, q=0.01, lam=1.0, mu_j=0.0, delta=0.3, sigma=0.2)


@pytest.fixture(scope="module")
def ladder():
    return paths.se_ladder(100.0, KS, 1.0, 0.08, 0.25, 0.03, "call", n_steps=52, n_paths=10_000, seed=1)


@pytest.fixture(scope="module")
def smile():
    F = MS37["S"] * math.exp((MS37["r"] - MS37["q"]) * 0.1)
    K = F * np.exp(np.round(np.arange(-0.30, 0.3001, 0.05), 10))
    return VM.mc_merton_smile_data(K=K, T=np.array([0.1, 1.0]), **MS37)


# ------------------------------------------------------------------ SE ladder
def test_se_ladder_data_equals_the_ladder_fields(ladder):
    d = VM.mc_se_ladder_data(ladder)
    assert d.estimators == ladder.estimators
    for name in ("price", "stderr", "vrf"):
        assert_close(getattr(d, name), getattr(ladder, name), rtol=1e-15, atol=1e-300, label=name)
        assert not getattr(d, name).flags.writeable
    assert d.n_paths == ladder.n_paths and d.n_steps == ladder.n_steps
    assert d.measure == "Q"
    assert "MS-38" in d.caption and "antithetic" in d.caption and "combined" in d.caption
    for name in ("price", "stderr", "vrf"):
        assert name in d.units


def test_se_ladder_ms38_orderings_on_the_data(ladder):
    d = VM.mc_se_ladder_data(ladder)
    i = {e: j for j, e in enumerate(d.estimators)}
    se = d.stderr
    atm_itm = KS <= 100.0                                    # calls: K 90 ITM, K 100 ATM
    assert np.all(se[i["plain"], atm_itm] / se[i["antithetic"], atm_itm] >= 1.1)
    assert np.all(se[i["antithetic"], atm_itm] / se[i["delta_cv"], atm_itm] >= 1.1)
    assert np.all(se[i["plain"]] / se[i["delta_cv"]] >= 1.1)
    assert np.all(se[i["delta_cv"]] / se[i["delta_gamma_cv"]] >= 1.1)
    band = d.vrf[i["combined"]] / d.vrf[i["delta_gamma_cv"]]
    assert np.all((band >= 0.8) & (band <= 1.25)), band


def test_se_ladder_scalar_strike_and_type_check():
    lad = paths.se_ladder(100.0, 100.0, 0.5, 0.03, 0.2, 0.0, "call", n_steps=12, n_paths=2_000,
                          estimators=("plain", "delta_cv"), seed=3)
    d = VM.mc_se_ladder_data(lad)
    assert d.stderr.shape == (2,)
    with pytest.raises(ValueError, match="ladder"):
        VM.mc_se_ladder_data({"stderr": [1.0]})


# ------------------------------------------------------------------ Merton smile
def test_merton_smile_prices_are_wired_to_merton_price(smile):
    d = smile
    for t, T in enumerate(d.T):
        want = merton.price(MS37["S"], d.K, T, MS37["r"], MS37["sigma"], MS37["q"], "call", lam=MS37["lam"],
                            mu_j=MS37["mu_j"], delta=MS37["delta"]).price
        assert_close(d.call_price[t], want, rtol=1e-15, atol=1e-300)
    assert d.measure == "Q-model:merton"


def _oracle_iv(S, K, T, r, q, sigma, lam, mu_j, delta):
    out = []
    for k in np.atleast_1d(K):
        c = float(P5.merton_series(S, k, T, r, sigma, q, lam, mu_j, delta, "call"))
        out.append(brentq(lambda s: float(P5.bs(S, k, T, r, s, q, "call")) - c, 1e-4, 3.0, xtol=1e-15,
                          maxiter=500))
    return np.array(out)


def test_merton_smile_ivs_against_the_oracle_series(smile):
    d = smile
    for t, T in enumerate(d.T):
        ref = _oracle_iv(MS37["S"], d.K, T, MS37["r"], MS37["q"], MS37["sigma"], MS37["lam"], MS37["mu_j"],
                         MS37["delta"])
        assert_close(d.iv[t], ref, rtol=1e-9, label=f"T {T}")
        assert_close(d.x[t], np.log(d.K / d.F[t]), rtol=1e-15, atol=1e-15)


def test_ms37_call_price_convex_in_strike(smile):
    d = smile
    for t in range(d.T.size):
        c, K = d.call_price[t], d.K
        slope = np.diff(c) / np.diff(K)
        assert np.all(np.diff(slope) >= -1e-12), t


def test_ms37_iv_convex_only_near_the_money_and_concave_in_the_wings(smile):
    d = smile
    t = 0                                                     # T 0.1
    band = MS37["sigma"] * math.sqrt(d.T[t])
    x, iv = d.x[t], d.iv[t]
    second = (iv[2:] - iv[1:-1]) / (x[2:] - x[1:-1]) - (iv[1:-1] - iv[:-2]) / (x[1:-1] - x[:-2])
    near = np.abs(x[:-2]) <= band + 1e-12
    near &= np.abs(x[2:]) <= band + 1e-12
    assert near.any() and np.all(second[near] > 0.0)
    assert_close(d.near_money[t], np.abs(x) <= band, rtol=1e-15, atol=1e-15)
    # MS-37's own wing points: concave at x = .20/.25/.30 and -.30/-.25/-.20 (T .1)
    right = second[(x[1:-1] > 0.22) & (x[1:-1] < 0.28)]
    left = second[(x[1:-1] < -0.22) & (x[1:-1] > -0.28)]
    assert right.size == 1 and right[0] < 0.0 and left.size == 1 and left[0] < 0.0
    assert "concave in the wings" in d.caption and "MS-37" in d.caption


@pytest.mark.parametrize("mu_j,sign", ((-0.1, -1.0), (0.1, 1.0)))
def test_ms37_atm_skew_sign_equals_the_sign_of_mu_j(mu_j, sign):
    kw = {**MS37, "mu_j": mu_j, "delta": 0.1}
    d = VM.mc_merton_smile_data(K=np.array([90.0, 100.0, 110.0]), T=0.25, **kw)
    assert d.T.shape == (1,) and d.atm_skew.shape == (1,)
    assert np.sign(d.atm_skew[0]) == sign
    # the finite-difference skew against the oracle IVs at the same two strikes
    F = d.F[0]
    h = d.diagnostics["skew_step"]
    ivs = _oracle_iv(kw["S"], F * np.exp(np.array([-h, h])), 0.25, kw["r"], kw["q"], kw["sigma"], kw["lam"],
                     kw["mu_j"], kw["delta"])
    assert_close(d.atm_skew[0], (ivs[1] - ivs[0]) / (2 * h), rtol=1e-6)


def test_merton_smile_input_policy():
    base = dict(S=100.0, K=np.array([90.0, 110.0]), T=0.5, r=0.03, q=0.0, lam=1.0, mu_j=-0.1, delta=0.2, sigma=0.2)
    for name, bad in (("K", np.array([90.0, np.inf])), ("K", np.array([[90.0, 100.0]])), ("T", -0.5),
                      ("T", np.array([0.5, np.nan])), ("sigma", True), ("S", np.inf), ("lam", np.nan)):
        with pytest.raises(ValueError, match=name):
            VM.mc_merton_smile_data(**{**base, name: bad})
    with pytest.raises(TypeError):
        VM.mc_merton_smile_data(100.0, base["K"], 0.5, 0.03, 0.0, 1.0, -0.1, 0.2, 0.2)  # type: ignore[misc]


# ------------------------------------------------------------------ figures (the [plot] extra)
_HAS_MPL = importlib.util.find_spec("matplotlib") is not None


@pytest.mark.skipif(not _HAS_MPL, reason="missing extra: matplotlib")
def test_plot_mc_se_ladder_draws_the_data(ladder, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dlab.viz.attribution import save_figure

    d = VM.mc_se_ladder_data(ladder)
    fig = VM.plot_mc_se_ladder(d)
    try:
        for c in range(KS.size):
            bars = [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == f"bar:stderr:{c}"]
            assert bars
            widths = [p.get_width() for p in bars[0].patches] if hasattr(bars[0], "patches") else \
                [b.get_width() for b in bars]
            assert_close(widths, d.stderr[:, c], rtol=1e-15)
        cap = [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == "caption"][0]
        assert " ".join(cap.get_text().split()) == " ".join(d.caption.split())
        p = save_figure(fig, tmp_path / "ladder.png")
        assert p.stat().st_size > 10_000
        with pytest.raises(ValueError, match="d must be"):
            VM.plot_mc_se_ladder(ladder)
    finally:
        plt.close("all")


@pytest.mark.skipif(not _HAS_MPL, reason="missing extra: matplotlib")
def test_plot_mc_merton_smile_draws_the_data(smile, tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from dlab.viz.attribution import save_figure

    d = smile
    fig = VM.plot_mc_merton_smile(d)
    try:
        for t in range(d.T.size):
            line = [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == f"line:iv:{t}"][0]
            assert_close(line.get_xdata(), d.x[t], rtol=1e-15, atol=1e-300)
            assert_close(line.get_ydata(), d.iv[t], rtol=1e-15)
        p = save_figure(fig, tmp_path / "smile.png")
        assert p.stat().st_size > 10_000
        with pytest.raises(ValueError, match="d must be"):
            VM.plot_mc_merton_smile(object())
    finally:
        plt.close("all")
