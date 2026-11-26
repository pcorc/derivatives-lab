"""Mincer-Zarnowitz regressions of ``dlab.volforecast.evaluation`` (Phase 6 contract §6.1, §6.3 G-MZ, MZ size; VF10).

Rows covered:

* **G-MZ** (n 10; forecast [1, 1.2, .8, 1.5, 1.1, .9, 1.3, 1, 1.4, .7]e-4, proxy [.8, 1.6, .5, 2.1, .9, 1.2, 1.1,
  .6, 1.9, .4]e-4): the levels form ``"ols"`` (a −1.0575e-4, b 1.9885; Bartlett HAC SEs at L 0 and L 2, the Wald
  test of (a, b) = (0, 1) against χ²₂) and the Patton-Sheppard form ``"gls"`` (h/f on [1/f, 1]) against the oracle
  at rtol 1e-12; the default lag max(NW94(n), h − 1) (= 2 here; = 4 at h 5).
* **MZ size** (``slow``): the true GARCH variance as forecast, squared-return proxy, n 10000, 400 replications
  (the reader's seeded design): GLS rejection within 3 se of 0.05 (measured 0.052); the levels oversize is
  documented, not asserted (ERRATA GV-26). The non-slow reduced version pins the library's per-replication
  GLS / levels p-values to the oracle's on a few n 2000 replications.
* labels (every value field → (forecast label, proxy label)), units, the χ²₂ closed form p = exp(−W/2), and the
  input policy (constant forecast, f ≤ 0 in the GLS form, NaN, ±inf, lengths, lags > n − 1).

Golden sources: ``_p6_oracle.evaluation.mincer_zarnowitz`` / ``ols_hac`` / ``ols_hac_loop`` / ``simulate_garch11``
computed in the test.

Sources: Phase 6 interface contract §0.3 VF10, EC3, §0.5, §6.1, §6.3; SPEC_GREEKS §3.9; catalog GV.C21; ERRATA GV-26;
Mincer and Zarnowitz (1969); Patton and Sheppard (2009).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as O
from dlab.volforecast import evaluation as E

G = O.GOLDENS["G-MZ"]
FC = np.array(G.setup["forecast"])
PX = np.array(G.setup["proxy"])
VALUE_FIELDS = ("a", "b", "se", "cov", "wald", "pvalue")


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.mark.parametrize("form,L", [("ols", 0), ("ols", 2), ("gls", 0), ("gls", 2)])
def test_g_mz_matches_the_oracle(form, L):
    lib = E.mincer_zarnowitz(PX, FC, form=form, lags=L)
    ref = O.mincer_zarnowitz(PX, FC, form=form, lags=L)
    for f in ("a", "b", "wald", "pvalue"):
        assert_close(getattr(lib, f), ref[f], rtol=1e-12, label=f)
    assert_close(lib.se, ref["se"], rtol=1e-12, label="se")
    assert_close(lib.cov, ref["cov"], rtol=1e-12, atol=1e-12 * float(np.max(np.abs(ref["cov"]))), label="cov")
    assert lib.lags == L and lib.nobs == 10 and lib.form == form
    stored = G.values[(form, L)]
    assert_close(lib.a, stored["a"], rtol=1e-11)
    assert_close(lib.b, stored["b"], rtol=1e-11)
    assert_close(lib.wald, stored["wald"], rtol=1e-11)


@pytest.mark.parametrize("form,L", [("ols", 0), ("ols", 2), ("gls", 2)])
def test_g_mz_matches_the_loop_form_hac(form, L):
    """Second, loop-form reference (explicit sums over t and lags)."""
    if form == "ols":
        y, X = PX, np.column_stack([np.ones(10), FC])
    else:
        y, X = PX / FC, np.column_stack([1.0 / FC, np.ones(10)])
    b, V = O.ols_hac_loop(y.tolist(), X.tolist(), L)
    lib = E.mincer_zarnowitz(PX, FC, form=form, lags=L)
    assert_close([lib.a, lib.b], b, rtol=1e-9, label="beta vs loop (normal equations)")
    assert_close(lib.se, np.sqrt(np.diag(V)), rtol=1e-9, label="se vs loop")


def test_default_form_and_lag_rule():
    lib = E.mincer_zarnowitz(PX, FC)
    assert lib.form == "gls" and lib.lags == G.values["default_lags"] == 2
    ref = O.mincer_zarnowitz(PX, FC, form="gls", lags=2)
    assert_close(lib.wald, ref["wald"], rtol=1e-12)
    assert lib.diagnostics["lag_rule"] == "max(nw1994, h - 1)"
    assert E.mincer_zarnowitz(PX, FC, h=5).lags == 4
    assert E.mincer_zarnowitz(PX, FC, h=2).lags == 2
    assert E.mincer_zarnowitz(PX, FC, lags=1, h=5).lags == 1          # an explicit lag wins
    assert E.mincer_zarnowitz(PX, FC, lags=1).diagnostics["lag_rule"] == "given"


def test_wald_pvalue_is_the_chi2_2_closed_form():
    for form in ("ols", "gls"):
        lib = E.mincer_zarnowitz(PX, FC, form=form)
        assert_close(lib.pvalue, math.exp(-0.5 * lib.wald), rtol=1e-13)
        d = np.array([lib.a, lib.b - 1.0])
        assert_close(lib.wald, float(d @ np.linalg.solve(lib.cov, d)), rtol=1e-12)


def test_labels_units_and_result_contract():
    lib = E.mincer_zarnowitz(PX, FC, forecast_label="P-forecast:garch11-normal")
    for f in VALUE_FIELDS:
        assert lib.measures[f] == ("P-forecast:garch11-normal", "P")
    assert E.mincer_zarnowitz(PX, FC).measures["a"] == ("P-forecast:unknown", "P")
    for f in VALUE_FIELDS + ("lags", "nobs"):
        assert isinstance(lib.units[f], str) and lib.units[f]
    for f in ("a", "b", "wald", "pvalue"):
        assert type(getattr(lib, f)) is float
    assert type(lib.lags) is int and type(lib.nobs) is int
    assert lib.se.shape == (2,) and lib.cov.shape == (2, 2)
    assert not lib.se.flags.writeable and not lib.cov.flags.writeable
    with pytest.raises(TypeError):
        lib.measures["a"] = ("P",)


def test_perfect_forecast_gives_unit_slope_and_zero_intercept():
    rng = np.random.default_rng([2026, 502])
    f = rng.uniform(5e-5, 3e-4, 200)
    for form in ("ols", "gls"):
        lib = E.mincer_zarnowitz(f, f, form=form)
        assert_close([lib.a, lib.b], [0.0, 1.0], atol=1e-10, label=form)


# --------------------------------------------------------------------------------------------- #
# size (ERRATA GV-26)
# --------------------------------------------------------------------------------------------- #
def test_mz_per_replication_pvalues_match_the_oracle_nonslow():
    """Reduced design: 4 replications of n 2000 from the reader's simulator; the library's GLS and levels
    p-values equal the oracle's (NW94 lags) on the same draws."""
    E_, S2 = O.simulate_garch11(1e-6, 0.08, 0.90, 2000, np.random.default_rng([2026, 64, 2000]), n_paths=4)
    L = O.nw_lags(2000)
    for i in range(4):
        for form in ("gls", "ols"):
            lib = E.mincer_zarnowitz(E_[i] ** 2, S2[i], form=form)
            ref = O.mincer_zarnowitz(E_[i] ** 2, S2[i], form=form, lags=L)
            assert lib.lags == L
            assert_close(lib.pvalue, ref["pvalue"], rtol=1e-9, atol=1e-14, label=f"{form} p, rep {i}")
            assert_close([lib.a, lib.b], [ref["a"], ref["b"]], rtol=1e-9, label=f"{form} (a, b), rep {i}")


@pytest.mark.slow
def test_mz_gls_size_slow():
    """GV-26: with a squared-return proxy and the true conditional variance as forecast, the GLS Wald test has
    size 0.052 at n 10000 (reader); the levels test is oversized (0.128) and is reported, not asserted."""
    R, n = 400, 10000
    E_, S2 = O.simulate_garch11(1e-6, 0.08, 0.90, n, np.random.default_rng([2026, 64, n]), n_paths=R)
    rej_gls = rej_ols = 0
    for i in range(R):
        rej_gls += E.mincer_zarnowitz(E_[i] ** 2, S2[i], form="gls").pvalue < 0.05
        rej_ols += E.mincer_zarnowitz(E_[i] ** 2, S2[i], form="ols").pvalue < 0.05
    se = math.sqrt(0.05 * 0.95 / R)
    assert abs(rej_gls / R - 0.05) <= 3.0 * se, rej_gls / R
    print(f"MZ size n {n}: GLS {rej_gls / R:.4f}, levels {rej_ols / R:.4f} (documented, GV-26)")


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("kw,match", [
    ({"forecast": np.full(10, 1e-4)}, "forecast"),
    ({"forecast": np.r_[FC[:-1], 0.0]}, "forecast"),
    ({"forecast": np.r_[FC[:-1], -1e-4]}, "forecast"),
    ({"proxy": np.r_[PX[:-1], -1e-6]}, "proxy"),
    ({"proxy": np.r_[PX[:-1], np.nan]}, "proxy"),
    ({"forecast": np.r_[FC[:-1], np.inf]}, "forecast"),
    ({"forecast": FC[:-1]}, "forecast"),
    ({"proxy": PX[:2], "forecast": FC[:2]}, "proxy"),
    ({"form": "wls"}, "form"),
    ({"lags": 10}, "lags"),
    ({"lags": -1}, "lags"),
    ({"lags": 1.5}, "lags"),
    ({"h": 0}, "h"),
    ({"h": 11}, "h"),
    ({"forecast_label": "P"}, "forecast_label"),
    ({"forecast_label": "P-forecast:"}, "forecast_label"),
    ({"proxy_label": "nope"}, "proxy_label"),
])
def test_input_policy(kw, match):
    args = {"proxy": PX, "forecast": FC}
    args.update({k: v for k, v in kw.items() if k in args})
    opts = {k: v for k, v in kw.items() if k not in ("proxy", "forecast")}
    with pytest.raises(ValueError, match=match):
        E.mincer_zarnowitz(args["proxy"], args["forecast"], **opts)


def test_levels_form_accepts_a_nonpositive_forecast():
    f = np.r_[FC[:-1], 0.0]
    lib = E.mincer_zarnowitz(PX, f, form="ols", lags=0)
    ref = O.mincer_zarnowitz(PX, f, form="ols", lags=0)
    assert_close([lib.a, lib.b, lib.wald], [ref["a"], ref["b"], ref["wald"]], rtol=1e-12)
