"""CH-G2 standard-error coverage (contract §3.2 "CH-G2 SE coverage" row; ERRATA MS-33).

Merton CH-G1 design, iid IV noise sd .002 (``_p7_oracle.calib.iid_iv_noise``, seeds 10000..10039), one
start at truth × (1.1, 1.1, .9, 1.1) (``n_starts=0``). The MC standard deviation of the 40 estimates is
compared with the mean reported SE:

* vega weights — the HC1 sandwich / MC sd ∈ [0.7, 1.45] for every parameter (measured 1.05 / 1.22 / 1.19 /
  0.99) and the classical / MC sd > 1.3 for σ (1.52): the classical formula is wrong under vega weights;
* unit weights — classical / MC sd ∈ [0.5, 2.0] (measured .92 / .86 / .70 / .54).

Deviation from the contract's printed unit-weight δ ratio (.64): seed 10037 ends with δ on its lower bound
(0.01; SE NaN by CH5), so that seed's SE is excluded from the mean SE while its estimate stays in the MC sd;
the oracle's own ``se_coverage_study`` reproduces the same 0.54 (numpy 2.5.5 / scipy 1.18.1). The band is
the contract's. Under vega weights the harness weights by the vega at the noisy market IV (the oracle study
uses the noise-free vegas; ratios 1.05 / 1.22 / 1.19 / 0.99 here vs 1.05 / 1.22 / 1.22 / 1.04 there). The
non-slow tests check the harness against the oracle recipe on two seeds."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.calibration.least_squares import IdentifiabilityWarning, calibrate
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_harness_merton import MERTON_NAMES, TRUTH, merton_problem

X0 = dict(zip(MERTON_NAMES, TRUTH * np.array(oc.CHG2_START_FACTORS)))
SEEDS = tuple(range(10000, 10040))


def _study(seeds, weights):
    d = oc.design_merton_chg1()
    base = oc.merton_quotes(oc.MERTON_CHG1, d).iv
    est, cl, hc = [], [], []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        for s in seeds:
            iv = base + oc.iid_iv_noise(s, d.n, 0.002)
            res = calibrate(merton_problem(weights=weights, iv=iv), scope="joint", x0=X0, n_starts=0)
            est.append(np.asarray(res.x))
            cl.append([res.se_classical[n] for n in MERTON_NAMES])
            hc.append([res.se_sandwich[n] for n in MERTON_NAMES])
            assert res.se_kind == ("sandwich" if weights == "vega" else "classical")
    return np.array(est), np.array(cl), np.array(hc)


def _mean_finite(a):
    out = np.empty(a.shape[1])
    for j in range(a.shape[1]):
        col = a[:, j][np.isfinite(a[:, j])]
        out[j] = col.mean()
    return out


def test_harness_matches_the_oracle_study_on_two_seeds_unit_weights():
    """Same quotes, start and CH3 keywords as the oracle's ``se_coverage_study`` (unit weights): equal
    estimates and CH5 SEs (the two differ only by the IV inversion: implied_vol vs bisection)."""
    seeds = SEEDS[:2]
    est, cl, hc = _study(seeds, "unit")
    ref = oc.se_coverage_study(seeds, "unit")
    assert_close(est, ref["estimates"], rtol=1e-5)
    assert_close(cl, ref["se_classical"], rtol=1e-4)
    assert_close(hc, ref["se_hc1"], rtol=1e-4)


def test_harness_matches_the_oracle_recipe_on_two_seeds_vega_weights():
    """Vega weights. The harness weights each quote by the Black vega at its (noisy) market IV, as a
    QuoteSet does for real quotes; the oracle's ``se_coverage_study`` uses the noise-free vegas, so the
    reference here is the oracle's fit + CH5 recipe with the market-IV vega weights."""
    seeds = SEEDS[:2]
    est, cl, hc = _study(seeds, "vega")
    d = oc.design_merton_chg1()
    base = oc.merton_quotes(oc.MERTON_CHG1, d).iv
    f = oc.merton_iv_function(d)
    for i, s in enumerate(seeds):
        iv = base + oc.iid_iv_noise(s, d.n, 0.002)
        v = oc.black_vega(d.F, d.K, d.tau, iv, d.DF)
        rf = oc.residual_function(f, iv, v / v.sum(), "iv")
        fit = oc.fit_reference(rf, list(X0.values()), oc.MERTON_LB, oc.MERTON_UB)
        rep = oc.se_report(rf, fit["x"], oc.MERTON_LB, oc.MERTON_UB, fit["active_mask"])
        # two least-squares solves of the same problem stop at the optimizer tolerance, not at
        # roundoff: 1.7e-5 relative apart on Linux CI (numpy 1.26), well inside the SEs compared below
        assert_close(est[i], fit["x"], rtol=1e-4)
        assert_close(cl[i], rep["classical"], rtol=1e-4)
        assert_close(hc[i], rep["hc1"], rtol=1e-4)


@pytest.mark.slow
def test_chg2_vega_weights_sandwich_covers_and_classical_does_not():
    est, cl, hc = _study(SEEDS, "vega")
    sd = est.std(axis=0, ddof=1)
    sandwich = _mean_finite(hc) / sd
    classical = _mean_finite(cl) / sd
    assert np.all((sandwich >= 0.7) & (sandwich <= 1.45)), sandwich
    assert classical[0] > 1.3, classical


@pytest.mark.slow
def test_chg2_unit_weights_classical_covers():
    est, cl, _ = _study(SEEDS, "unit")
    ratio = _mean_finite(cl) / est.std(axis=0, ddof=1)
    assert np.all((ratio >= 0.5) & (ratio <= 2.0)), ratio
