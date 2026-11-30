"""VR6 estimators of ``dlab.exposure.p_scenarios.var_es`` (Phase 8 contract §10.2 VR-G1, VR-G11 NaN rows).

Rows covered:

* **VR-G1** on pnl = arange(−50, 50): α .025 → VaR 48, ES 49.2; α .01 → 50, 50; α .05 → 46, 48 (exact; the
  oracle's loop estimators and the stored goldens); numpy's default linear quantile (47.525) and the mean of the
  ⌈nα⌉ worst (49) are negative controls the library must not reproduce;
* VaR = −X_(⌈nα⌉) equals numpy ``quantile(method="inverted_cdf")`` and the oracle order statistic on random
  samples, including the float-ceil case n 100, α .07 (k 8);
* ES (Acerbi-Tasche), the binomial-rank VaR CI (ranks, loss bounds, exact coverage ≥ the nominal level) and the
  asymptotic ES SE against the oracle loops (rtol 1e-12);
* the NaN policy (VR6): "exclude" drops and counts NaN cells, "propagate" gives NaN estimates with a code; all-NaN
  gives NaN plus "no_finite_pnl"; ±inf, bools, empty or 2-D P&L and α outside (0, 0.5) raise naming the argument;
* the ES SE is an honest MC SE: over 200 independent normal samples the z-scores of EŜ against the exact normal
  ES have standard deviation within a Bonferroni band of 1.

Golden sources: ``dlab.tests._p8_oracle.risk`` (loop estimators, ``var_ci_ranks``, ``var_ci_coverage``,
``es_se``) and numpy / scipy in-test; never the code under test.

Sources: Phase 8 interface contract §0.3 VR6, §10.2 VR-G1, VR-G11; Acerbi & Tasche (2002) fractional ES.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from dlab.exposure.p_scenarios import var_es
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p8_oracle import risk as O

G1 = O.GOLDENS["VR-G1"]


@pytest.mark.parametrize("alpha", [0.025, 0.01, 0.05])
def test_vr_g1_estimator_conventions(alpha):
    pnl = np.arange(-50.0, 50.0)
    r = var_es(pnl, alpha=alpha)
    want = G1.values[f"a{alpha}"]
    assert_close(r["var"][alpha], want["var"], rtol=1e-15)
    assert_close(r["es"][alpha], want["es"], rtol=1e-15)
    assert_close(r["var"][alpha], O.var_order_stat(pnl, alpha), rtol=1e-15)
    assert_close(r["es"][alpha], O.es_acerbi_tasche(pnl, alpha), rtol=1e-15)
    if alpha == 0.025:      # the negative controls differ here
        assert abs(r["var"][alpha] - want["var_numpy_linear"]) > 0.4
        assert abs(r["es"][alpha] - want["es_mean_worst_k"]) > 0.1


def test_vr_g1_printed_digits():
    r = var_es(np.arange(-50.0, 50.0), alpha=(0.025, 0.01, 0.05))
    assert_close([r["var"][a] for a in (0.025, 0.01, 0.05)], [48.0, 50.0, 46.0], rtol=1e-15)
    assert_close([r["es"][a] for a in (0.025, 0.01, 0.05)], [49.2, 50.0, 48.0], rtol=1e-14)
    assert r["alpha"] == (0.025, 0.01, 0.05) and r["n_scenarios"] == 100 and r["code"] == "ok"


@pytest.mark.parametrize("n", [7, 100, 1001, 20_000])
def test_estimators_equal_the_oracle_loops_and_numpy_inverted_cdf(n):
    rng = independent_seeds(1, base=n)[0]
    pnl = rng.standard_t(4, size=n) * 3.0 + 0.1
    alphas = (0.01, 0.025, 0.05, 0.07, 0.25)
    r = var_es(pnl, alpha=alphas)
    for a in alphas:
        assert_close(r["var"][a], O.var_order_stat(pnl, a), rtol=1e-15, label=f"var {a}")
        assert_close(r["var"][a], -np.quantile(pnl, a, method="inverted_cdf"), rtol=1e-15)
        assert_close(r["es"][a], O.es_acerbi_tasche(pnl, a), rtol=1e-12, label=f"es {a}")
        lo, hi = O.var_ci(pnl, a, 0.95)
        assert_close(r["var_ci"][a], (lo, hi), rtol=1e-15, label=f"ci {a}")
        assert r["var_ci_ranks"][a] == O.var_ci_ranks(n, a, 0.95)
        assert_close(r["ci_coverage"][a], O.var_ci_coverage(n, a, O.var_ci_ranks(n, a, 0.95)), rtol=1e-12)
        assert_close(r["es_se"][a], O.es_se(pnl, a), rtol=1e-12, label=f"es_se {a}")
        assert r["var_ci"][a][0] <= r["var"][a] <= r["var_ci"][a][1]
        if n >= 1001:
            assert r["ci_coverage"][a] >= 0.95


def test_float_ceil_follows_numpy():
    pnl = np.arange(100.0)
    r = var_es(pnl, alpha=0.07)
    assert_close(r["var"][0.07], -7.0, rtol=1e-15)       # k = ceil(100 * 0.07) = 8 (float ceil), X_(8) = 7
    assert_close(r["var"][0.07], -np.quantile(pnl, 0.07, method="inverted_cdf"), rtol=1e-15)


def test_nan_policy_exclude_and_propagate():
    rng = independent_seeds(1, base=31)[0]
    pnl = rng.standard_normal(1000)
    bad = pnl.copy()
    bad[[3, 500, 999]] = np.nan
    ex = var_es(bad)
    assert ex["n_invalid"] == 3 and ex["n_used"] == 997 and ex["n_scenarios"] == 1000 and ex["code"] == "ok"
    clean = np.delete(bad, [3, 500, 999])
    for a in O.ALPHAS:
        assert_close(ex["var"][a], O.var_order_stat(clean, a), rtol=1e-15)
        assert_close(ex["es"][a], O.es_acerbi_tasche(clean, a), rtol=1e-12)
    pr = var_es(bad, on_nan="propagate")
    assert pr["code"] == "nan_pnl_propagated" and pr["n_invalid"] == 3
    assert all(math.isnan(pr[k][a]) for k in ("var", "es", "es_se") for a in O.ALPHAS)
    ok = var_es(pnl, on_nan="propagate")
    assert ok["code"] == "ok" and math.isfinite(ok["var"][0.01])
    allnan = var_es(np.full(5, np.nan))
    assert allnan["code"] == "no_finite_pnl" and math.isnan(allnan["var"][0.01]) and allnan["n_used"] == 0


@pytest.mark.parametrize("bad, name", [
    (np.array([1.0, np.inf]), "pnl"), (np.array([True, False]), "pnl"), (np.array([]), "pnl"),
    (np.zeros((2, 2)), "pnl"), ("abc", "pnl"), (None, "pnl")])
def test_bad_pnl_raises_naming_pnl(bad, name):
    with pytest.raises(ValueError, match=name):
        var_es(bad)


@pytest.mark.parametrize("alpha", [0.0, 0.5, 0.6, -0.01, float("nan"), True, (0.01, 0.01), (), "0.01"])
def test_bad_alpha_raises_naming_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        var_es(np.arange(10.0), alpha=alpha)


def test_bad_on_nan_raises():
    with pytest.raises(ValueError, match="on_nan"):
        var_es(np.arange(10.0), on_nan="drop")


def test_result_is_read_only():
    r = var_es(np.arange(-50.0, 50.0))
    with pytest.raises(TypeError):
        r["var"] = 1.0                                   # type: ignore[index]
    with pytest.raises(TypeError):
        r["var"][0.01] = 1.0                             # type: ignore[index]
    assert isinstance(r["var"][0.01], float)


def test_es_standard_error_is_calibrated():
    """z = (EŜ − ES_exact)/SE over independent normal samples: mean 0, sd 1 (Bonferroni over 2 statistics)."""
    reps, n, a = 200, 4000, 0.025
    es_exact = float(stats.norm.pdf(stats.norm.ppf(a)) / a)      # ES of a standard normal P&L (losses +)
    zs = []
    for rng in independent_seeds(reps, base=20261206):
        r = var_es(rng.standard_normal(n), alpha=a)
        zs.append((r["es"][a] - es_exact) / r["es_se"][a])
    zs = np.array(zs)
    zb = O.z_alpha(1.0 - 0.01 / 4.0)
    assert abs(zs.mean()) <= zb / math.sqrt(reps) + 0.15        # small-sample ES bias budget (O(1/(n α)))
    assert abs(zs.std(ddof=1) - 1.0) <= zb * math.sqrt(1.0 / (2.0 * (reps - 1))) + 0.1
