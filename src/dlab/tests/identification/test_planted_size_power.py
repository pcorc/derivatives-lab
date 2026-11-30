"""ID-G8: size and power of the bucket tests on planted exposures (contract §7.2; ID6).

Design: 15 buckets, the first 6 with loading delta/sqrt(n) (delta 4), 9 null; n 500 per bucket, unit noise;
``identify(..., regressions=("R2",), cov="classical")`` per replication with Bonferroni at alpha .05 (z_B(15, .05)).
References (normal law, ``_p8_oracle.ident``): FWER over the 9 null buckets 1 - (1 - .05/15)^9 = 0.029603 (the
classical through-origin t-test with df n - 1 is exact under normal errors, so this is the size of the library's
test; the contract's "t(n - k) ~ 0.0308" refers to t statistics compared with the normal z_B, the oracle's
``fwer_t`` = 0.03095), power per planted bucket ``bonferroni_power(4, 15)`` = 0.8565.

* slow: 2000 replications, ``assert_mc_within`` against both references with Bonferroni z over the 2 checks; the
  binomial SE at the reference (the oracle's ``fwer_se_ref``, 0.0038 at 2000 replications).
* non-slow twin: 200 replications with the documented weak band FWER <= 0.05 + z_B SE and power >= 0.8565 - z_B SE.
* wiring: the planted fixture's draws equal the oracle's ``planted_exposure_sample`` on the same seed (layout x
  (B, n, k) then e (B, n)), and its loadings are recovered within z bands.

Replications use independent child generators (``independent_seeds``); the library and the oracle's own MC
(``planted_size_power``, documented 0.0335 / 0.8579) never share a stream.

Sources: Phase 8 interface contract §0.3 ID6, §7.1, §7.2 (ID-G8), §13.4 (Monte Carlo tests).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.attribution.identification import identify
from dlab.attribution.synthetic import planted_exposure_panel
from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z, independent_seeds
from dlab.tests._p8_oracle import ident as O

NB, NOBS, NPL, DELTA, ALPHA = 15, 500, 6, 4.0, 0.05
LOADINGS = np.where(np.arange(NB) < NPL, DELTA / math.sqrt(NOBS), 0.0)


def _mc(reps, base):
    fw = 0
    hits = np.zeros(NB)
    for g in independent_seeds(reps, base=base):
        ps = planted_exposure_panel(loadings=LOADINGS, n_per_bucket=NOBS, noise_sd=1.0, seed=g)
        rep = identify(ps, regressions=("R2",), cov="classical", alpha=ALPHA)
        assert rep.testing["m"] == NB
        rej = np.asarray(rep.testing["reject"])
        fw += bool(rej[NPL:].any())
        hits += rej
    return fw / reps, hits / reps


def test_planted_fixture_draws_equal_the_oracle_layout():
    ps = planted_exposure_panel(loadings=LOADINGS[:, None], n_per_bucket=50, noise_sd=0.7, seed=2026)
    ref = O.planted_exposure_sample(LOADINGS[:, None], 50, 0.7, 2026)
    assert_close(ps.pairs["planted"]["x"], ref["x"].reshape(NB * 50, 1), rtol=1e-15)
    assert_close(ps.pairs["planted"]["y"], ref["y"].reshape(-1), rtol=1e-14, atol=1e-15)
    np.testing.assert_array_equal(ps.pairs["planted"]["bucket"], np.repeat(np.arange(NB), 50))
    assert ps.kind == "planted" and ps.diagnostics["seed"] == 2026
    assert dict(ps.measures) == {"y": ("P",), "x": ("P",)}


def test_planted_loadings_are_recovered_and_labelled_p():
    load = np.array([[0.5, -0.2], [0.0, 0.3], [1.0, 0.0]])
    ps = planted_exposure_panel(loadings=load, n_per_bucket=2000, noise_sd=1.0, seed=9)
    rep = identify(ps, regressions=("R2",), cov="classical")
    r2 = rep.r2["planted"]
    assert r2["tests"] == ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0), (2, 1))
    assert_mc_within(r2["loadings"], r2["se"], load.reshape(-1), n_tests=6)
    assert all(v == ("P",) for v in rep.measures.values())
    for r in ("r1", "r3", "r4", "r5", "r6"):
        assert getattr(rep, r)["planted"]["status"] == "not_applicable"


def test_size_and_power_non_slow_twin():
    reps = 200
    fwer, power = _mc(reps, base=20261)
    zb = bonferroni_z(2, 0.01)
    ref_f = O.fwer_normal(NB - NPL, NB, ALPHA)
    se_f = math.sqrt(ref_f * (1 - ref_f) / reps)
    ref_p = O.bonferroni_power(DELTA, NB, ALPHA)
    se_p = math.sqrt(ref_p * (1 - ref_p) / (reps * NPL))
    assert fwer <= 0.05 + zb * se_f, fwer
    assert float(power[:NPL].mean()) >= ref_p - zb * se_p, power
    assert float(power[NPL:].mean()) <= ALPHA / NB + zb * math.sqrt(ALPHA / NB / (reps * (NB - NPL)))


@pytest.mark.slow
def test_size_and_power_at_2000_replications():
    reps = 2000
    fwer, power = _mc(reps, base=2026)
    ref = O.GOLDENS["ID-G8"].values
    assert_close(ref["fwer_ref"], 1 - (1 - 0.05 / 15) ** 9, rtol=1e-12)
    assert_close(ref["fwer_se_ref"], math.sqrt(ref["fwer_ref"] * (1 - ref["fwer_ref"]) / reps), rtol=1e-12)
    pp = float(power[:NPL].mean())
    se_p = math.sqrt(ref["power_ref"] * (1 - ref["power_ref"]) / (reps * NPL))
    assert_mc_within([fwer, pp], [ref["fwer_se_ref"], se_p], [ref["fwer_ref"], ref["power_ref"]], n_tests=2,
                     label="ID-G8 FWER / power")
    assert ref["fwer_ref"] < ref["fwer_ref_t"] < ref["fwer_ref"] + 3 * ref["fwer_se_ref"]   # contract note
    print(f"ID-G8 library MC: FWER {fwer:.4f} (ref {ref['fwer_ref']:.5f}), power {pp:.4f} (ref "
          f"{ref['power_ref']:.4f})")
