"""Noisy joint Heston fits (contract §5.2 rows FT-G3 and "residual bias (HP §6 A4)"; ERRATA HP-30).

Design FT-G1 (τ .1 / .25 / .5 / 1 / 2 × 11 strikes k = 0.2√τ·linspace(−2.5, 1.5, 11), OTM), truth κ 1.5,
θ .04, ξ .6, ρ −.7, v0 .03, noise-free IVs from the independent ``_p7_oracle.calib`` Lewis pricer plus
iid IV noise ``oc.iid_iv_noise(seed, n, sd)``; unit weights; one start at truth × (1.3, 1.2, .8, .9, 1.2)
(``n_starts=0``).

* Non-slow: seed 30000, noise .002, classical SEs: every parameter within 4 SE of the truth (measured
  |z| ≤ 1.27).
* Slow (12 seeds 30000..30011, noise .005): |Δρ| ≤ 0.05, v0 and θ* within 10% relative (measured with
  numpy 2.5.5 / scipy 1.18.1: max |Δρ| 0.018, v0 2.6%, θ* 4.2%; κ 14.9% and ξ 7.8% are reported, not
  asserted), and the per-slice mean IV residual |mean_slice(ΔIV)| ≤ z_B(60, .01)·σ_noise/√n_slice on every
  (seed, slice) (measured worst ratio 0.50 of the bound)."""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import bonferroni_z
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_heston_fit_joint import NAMES, TRUTH, fit_quiet, heston_quotes, start_from

FACTORS = (1.3, 1.2, 0.8, 0.9, 1.2)
SEEDS = tuple(range(30000, 30012))


def _fit(seed, sd, **kw):
    d = oc.design_heston()
    q = heston_quotes(d, weights="unit", noise=oc.iid_iv_noise(seed, d.n, sd))
    return q, fit_quiet(q, x0=start_from(TRUTH, FACTORS), n_starts=0, **kw)


def test_one_noisy_fit_within_four_se():
    q, fit = _fit(SEEDS[0], 0.002, se="classical")
    res = fit.result
    assert res.se_kind == "classical" and res.weights_kind == "unit"
    for n, t in zip(NAMES, TRUTH):
        se = res.se[n]
        assert np.isfinite(se) and se > 0.0, n
        assert abs(res.params[n] - t) <= 4.0 * se, (n, res.params[n], t, se)
    assert fit.identified is True


@pytest.mark.slow
def test_ftg3_twelve_seeds_and_residual_bias():
    """About 10–20 s (12 one-start 5-slice fits)."""
    sd = 0.005
    zb = bonferroni_z(len(SEEDS) * 5, 0.01)
    rel = []
    for s in SEEDS:
        q, fit = _fit(s, sd)
        p = fit.params
        assert abs(p.rho - TRUTH[3]) <= 0.05, (s, p.rho)
        assert abs(p.v0 / TRUTH[4] - 1.0) <= 0.10, (s, p.v0)
        assert abs(p.theta / TRUTH[1] - 1.0) <= 0.10, (s, p.theta)
        rel.append([getattr(p, n) / t - 1.0 for n, t in zip(NAMES, TRUTH)])
        err = np.asarray(fit.result.iv_error)
        sid = np.asarray(q.slice_id)
        for j in range(q.n_slices):
            m = sid == j
            bound = zb * sd / np.sqrt(m.sum())
            assert abs(err[m].mean()) <= bound, (s, j, err[m].mean(), bound)
    rel = np.abs(np.array(rel))
    assert np.all(np.isfinite(rel))           # kappa / xi errors (≈ 15% / 8%) are documentation only
