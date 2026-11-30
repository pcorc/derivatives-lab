"""ID-G7: multiple testing across buckets and Bonferroni power (contract §7.2; ID6).

Goldens from ``_p8_oracle.ident`` (explicit-loop Bonferroni / Holm / BH and the analytic power): z_B(9, .05)
2.7729212946, z_B(15, .05) 2.9351994689, z_B(15, .01) 3.4029328354, z_B(45, .05) 3.2607674884 (rtol 1e-10); power
at m 15, alpha .05, delta 2 / 3 / 4 / 5: 0.1748431564 / 0.5258335922 / 0.8565168976 / 0.9805290612 (rtol 1e-10);
the 20 p-value example: BH 14, Bonferroni 2, Holm 2 rejections (exact counts) and every adjusted p (rtol 1e-10).
Also z_B against ``dlab.tests._helpers.bonferroni_z`` and ``scipy.stats.norm``, the R1 shapes and input policy of
``bonferroni_power`` and ``adjust_pvalues``, and the testing block of ``identify``.

Sources: Phase 8 interface contract §0.3 ID6, §0.5 (R1 scope), §7.1, §7.2 (ID-G7); SPEC_GREEKS §3.7.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from dlab.attribution.identification import MULTIPLE_TESTING, adjust_pvalues, bonferroni_power, z_bonferroni
from dlab.tests._helpers import assert_close, bonferroni_z
from dlab.tests._p8_oracle import ident as O

G7 = O.GOLDENS["ID-G7"].values


@pytest.mark.parametrize("m, alpha, printed", [(9, 0.05, 2.7729212946), (15, 0.05, 2.9351994689),
                                               (15, 0.01, 3.4029328354), (45, 0.05, 3.2607674884)])
def test_z_bonferroni(m, alpha, printed):
    z = z_bonferroni(m, alpha)
    assert_close(z, O.z_B(m, alpha), rtol=1e-10)
    assert_close(z, G7["z_B"][(m, alpha)], rtol=1e-10)
    assert_close(z, bonferroni_z(m, alpha), rtol=1e-12)
    assert_close(z, norm.isf(alpha / (2 * m)), rtol=1e-10)
    assert abs(z - printed) < 1e-10


def test_bonferroni_power_matches_the_analytic_oracle():
    deltas = np.array([2.0, 3.0, 4.0, 5.0])
    got = bonferroni_power(deltas, 15, 0.05)
    assert isinstance(got, np.ndarray) and got.shape == (4,)
    assert_close(got, [G7["power_m15_a05"][d] for d in deltas], rtol=1e-10)
    assert_close(got, O.bonferroni_power(deltas, 15, 0.05), rtol=1e-10)
    assert_close(got, [0.1748431564, 0.5258335922, 0.8565168976, 0.9805290612], atol=5e-11)
    s = bonferroni_power(4.0, 15)
    assert isinstance(s, float)
    assert_close(s, 0.856516897627076, rtol=1e-12)
    one = bonferroni_power([4.0], 15)
    assert isinstance(one, np.ndarray) and one.shape == (1,)              # (1,) stays (1,)
    grid = bonferroni_power(np.array([[0.0, 1.0], [2.0, np.nan]]), 9, 0.05)
    assert grid.shape == (2, 2) and np.isnan(grid[1, 1])
    assert_close(grid[0, 0], 2.0 * norm.sf(O.z_B(9, 0.05)), rtol=1e-12)    # size of one test at delta 0


@pytest.mark.parametrize("method, n_reject", [("bh", 14), ("bonferroni", 2), ("holm", 2)])
def test_twenty_pvalue_example(method, n_reject):
    res = adjust_pvalues(O.P20, method=method, alpha=0.05)
    ref = O.adjust(O.P20, method, 0.05)
    assert res["n_reject"] == ref["n_reject"] == G7[method]["n_reject"] == n_reject
    np.testing.assert_array_equal(res["reject"], ref["reject"])
    assert_close(res["adjusted"], G7[method]["adjusted"], rtol=1e-10)
    assert_close(res["adjusted"], ref["adjusted"], rtol=1e-10)
    assert res["m"] == 20 and res["method"] == method and res["alpha"] == 0.05
    assert_close(res["z_B"], O.z_B(20, 0.05), rtol=1e-12)
    np.testing.assert_array_equal(res["raw"], np.asarray(O.P20))
    assert not res["adjusted"].flags.writeable


def test_bh_adjusted_prefix_as_printed():
    adj = adjust_pvalues(O.P20, method="bh")["adjusted"]
    assert_close(adj[:3], [0.002, 0.008, 0.0168], rtol=1e-12)


def test_procedures_agree_with_the_oracle_on_random_and_tied_pvalues():
    rng = np.random.default_rng(42)
    for trial in range(30):
        m = int(rng.integers(1, 40))
        p = rng.uniform(0, 0.2, m) ** rng.uniform(0.5, 3)
        if trial % 3 == 0:
            p = np.round(p, 3)                                       # ties
        for method in MULTIPLE_TESTING:
            got, ref = adjust_pvalues(p, method=method), O.adjust(p, method, 0.05)
            np.testing.assert_array_equal(got["reject"], ref["reject"])
            assert_close(got["adjusted"], ref["adjusted"], rtol=1e-12, atol=1e-15)


def test_input_policy():
    for bad in ([], [[0.1]], [0.1, np.nan], [0.1, np.inf], [1.2], [-0.1], [True, False], "0.1"):
        with pytest.raises(ValueError, match="p"):
            adjust_pvalues(bad)
    with pytest.raises(ValueError, match="method"):
        adjust_pvalues([0.1], method="fdr")
    for a in (0.0, 1.0, True, np.nan, "0.05"):
        with pytest.raises(ValueError, match="alpha"):
            adjust_pvalues([0.1], alpha=a)
    with pytest.raises(ValueError, match="delta"):
        bonferroni_power(np.inf, 15)
    with pytest.raises(ValueError, match="delta"):
        bonferroni_power(True, 15)
    for m in (0, 1.5, True):
        with pytest.raises(ValueError, match="m"):
            bonferroni_power(2.0, m)


def test_identify_testing_block_uses_the_requested_procedure():
    from dlab.attribution.identification import identify
    from dlab.attribution.synthetic import planted_exposure_panel

    load = np.r_[np.full(3, 6.0 / np.sqrt(300)), np.zeros(5)]
    ps = planted_exposure_panel(loadings=load, n_per_bucket=300, noise_sd=1.0, seed=3)
    for method in MULTIPLE_TESTING:
        rep = identify(ps, regressions=("R2",), cov="classical", multiple_testing=method, alpha=0.05)
        t = rep.testing
        assert t["method"] == method and t["m"] == 8 and t["tests"] == tuple(("planted", b, 0) for b in range(8))
        ref = O.adjust(np.asarray(rep.r2["planted"]["pvalues"]), method, 0.05)
        np.testing.assert_array_equal(t["reject"], ref["reject"])
        assert_close(t["z_B"], O.z_B(8, 0.05), rtol=1e-12)
        assert t["null"].startswith("H0: loading = 0")
