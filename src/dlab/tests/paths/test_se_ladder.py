"""SE ladder ``dlab.models.paths.se_ladder`` (Phase 7 contract §9.2 CV-G3; CV4; ERRATA MS-38).

Measured VRFs (oracle ``GOLDENS["CV-G3"]``, N 52, M 100k; anti / delta-CV / delta-gamma / combined): ATM call
1.8 / 268 / 5762 / 5666; ATM put 1.9 / 92 / 1911 / 1953; K 80 call 5.2 / 1213 / 21936 / 23872; K 120 call
1.2 / 111 / 2463 / 2606; K 80 put 1.1 / 43 / 756 / 862. Asserted only (MS-38): VRF_anti >= 1.05 on the ATM /
ITM cells; VRF_delta-CV >= 20; SE_delta-CV / SE_delta-gamma >= 2; VRF_combined / VRF_delta-gamma in [0.75,
1.35] at 20k (non-slow; the ratio's sampling sd is 0.064 there) and in [0.9, 1.25] at 100k (``slow``),
never "combined < delta-gamma"; the log-log slope of SE vs M for delta-gamma in [-0.55, -0.45]. The library's
SEs at 20k, scaled by sqrt(M / 100k), also agree with the oracle's stored 100k SEs within 15% (each SE is
an MC estimate; documentation-level band).

Wiring: every rung equals ``hedge_cv_price`` run with the recorded child stream (``make_rng(seed).spawn(2)``),
and the structure of ``SELadder`` (shapes (m,) / (m, nK), read-only arrays, sampling, seed_info, labels).

Measured runtimes (numpy 2.5.5): the 20k ladder test about 3 s for the five cells; the slope test about
1.5 s; the slow 100k ladder about 15 s.

Sources: Phase 7 contract §9.1 (SELadder), §9.2 (CV-G3), §0.3 CV4; ERRATA MS-38, MS-05; SPEC_DERIVATIVES_LAB
§4 item 7; catalog MS.C09.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import paths as pe
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds, loglog_slope
from dlab.tests._p7_oracle import mc as O

C = O.CELL
G3 = O.GOLDENS["CV-G3"].values
ATM_ITM = {(100.0, "call"), (100.0, "put"), (80.0, "call")}


def _ladder(K, right, n_paths, seed, **kw):
    return pe.se_ladder(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], right, n_steps=52,
                        n_paths=n_paths, seed=seed, **kw)


def _check_orderings(lad, K, right, combined_band):
    i = {e: j for j, e in enumerate(lad.estimators)}
    vrf, se = lad.vrf, lad.stderr
    assert_close(vrf[i["plain"]], 1.0, rtol=1e-15)
    if (K, right) in ATM_ITM:
        assert vrf[i["antithetic"]] >= 1.05, (K, right, vrf)
    assert vrf[i["delta_cv"]] >= 20.0, (K, right, vrf)
    assert se[i["delta_cv"]] / se[i["delta_gamma_cv"]] >= 2.0, (K, right, se)
    ratio = vrf[i["combined"]] / vrf[i["delta_gamma_cv"]]
    lo, hi = combined_band
    assert lo <= ratio <= hi, (K, right, ratio)


def _ladder_test(n_paths, combined_band, seed_base, se_rtol):
    seeds = independent_seeds(len(O.LADDER_CELLS), base=seed_base)
    z_b = bonferroni_z(len(O.LADDER_CELLS) * len(pe.CV_ESTIMATORS), 0.01)
    for (K, right), g in zip(O.LADDER_CELLS, seeds):
        lad = _ladder(K, right, n_paths, g)
        assert lad.estimators == pe.CV_ESTIMATORS
        _check_orderings(lad, K, right, combined_band)
        bs = O.bs_price(C["S"], K, C["T"], C["r"], C["q"], C["sigma"], right)
        assert_close(G3[(K, right)]["bs"], bs, rtol=1e-14, label="stored BS")
        z = (lad.price - bs) / lad.stderr
        assert np.all(np.abs(z) <= z_b), (K, right, z)
        gold = np.array([G3[(K, right)]["se"][e] for e in lad.estimators])
        assert_close(lad.stderr * math.sqrt(n_paths / 100_000), gold, rtol=se_rtol,
                     label=f"SE vs oracle {K} {right}")


def test_cv_g3_se_ladder_20k():
    _ladder_test(20_000, (0.75, 1.35), 20261231, 0.15)


@pytest.mark.slow
@pytest.mark.replication
def test_cv_g3_se_ladder_100k():
    """Replication (approximate, MC): the MS-38 ladder at N 52, M 100k; combined / delta-gamma in [0.9, 1.25]."""
    _ladder_test(100_000, (0.9, 1.25), 20261232, 0.08)


def test_stored_ladder_goldens_satisfy_the_asserted_orderings():
    """Documentation: the oracle's stored 100k ladder satisfies every asserted ordering, and MS-38's
    'antithetic + delta-CV is worse than delta-CV alone' (ratio about sqrt 2 in SE)."""
    for (K, right), v in G3.items():
        vrf, se = v["vrf"], v["se"]
        if (K, right) in ATM_ITM:
            assert vrf["antithetic"] >= 1.05
        assert vrf["delta_cv"] >= 20.0 and se["delta_cv"] / se["delta_gamma_cv"] >= 2.0
        assert 0.9 <= vrf["combined"] / vrf["delta_gamma_cv"] <= 1.25
        assert se["delta_cv+antithetic"] > se["delta_cv"]


def test_se_scales_as_one_over_sqrt_m_for_delta_gamma():
    Ms = (2_500, 5_000, 10_000, 20_000, 40_000)
    seeds = independent_seeds(len(Ms), base=20261233)
    se = [pe.hedge_cv_price(*(C[k] for k in ("S", "K", "T", "r", "sigma", "q")), n_steps=52,
                            n_paths=M, seed=g).stderr for M, g in zip(Ms, seeds)]
    slope = loglog_slope(Ms, se)
    assert -0.55 <= slope <= -0.45, slope


# --------------------------------------------------------------------------------------------- #
# structure and wiring
# --------------------------------------------------------------------------------------------- #
def test_wiring_each_rung_equals_hedge_cv_price_on_its_recorded_stream():
    kw = dict(n_steps=8, n_paths=4000)
    args = (C["S"], [90.0, 100.0], C["T"], C["r"], C["sigma"], C["q"], "put")
    lad = pe.se_ladder(*args, seed=123, beta="regression", **kw)
    g_ind, g_anti = np.random.default_rng(123).spawn(2)
    ind = {e: pe.hedge_cv_price(*args, estimator=e, beta="regression",
                                seed=np.random.default_rng(g_ind.bit_generator.seed_seq), **kw)
           for e in ("plain", "delta_cv", "delta_gamma_cv")}
    anti = {e: pe.hedge_cv_price(*args, estimator=e, beta="regression",
                                 seed=np.random.default_rng(g_anti.bit_generator.seed_seq), **kw)
            for e in ("antithetic", "combined")}
    runs = {**ind, **anti}
    for j, e in enumerate(lad.estimators):
        assert_close(lad.price[j], runs[e].price, rtol=1e-12, label=f"{e} price")
        assert_close(lad.stderr[j], runs[e].stderr, rtol=1e-9, label=f"{e} stderr")
        b1, b2 = lad.beta[e]
        assert_close(b1, runs[e].diagnostics["betas"][0], rtol=1e-9, atol=1e-14, label=f"{e} b1")
        assert_close(b2, runs[e].diagnostics["betas"][1], rtol=1e-9, atol=1e-14, label=f"{e} b2")
    assert_close(lad.vrf, (ind["plain"].stderr[None, :] / lad.stderr) ** 2, rtol=1e-9, label="vrf")


def test_ladder_structure_scalar_and_vector_strike():
    s = pe.se_ladder(*(C[k] for k in ("S", "K", "T", "r", "sigma", "q")), n_steps=4, n_paths=2000)
    m = len(pe.CV_ESTIMATORS)
    assert isinstance(s, pe.SELadder)
    assert s.price.shape == s.stderr.shape == s.vrf.shape == (m,)
    for a in (s.price, s.stderr, s.vrf):
        assert not a.flags.writeable
    assert s.measure == "Q" and s.n_paths == 2000 and s.n_steps == 4
    assert dict(s.sampling) == {"plain": "independent", "antithetic": "antithetic pairs",
                                "delta_cv": "independent", "delta_gamma_cv": "independent",
                                "combined": "antithetic pairs"}
    assert s.seed_info["seed"] == 0 and s.seed_info["seed_drawn"] is False
    assert set(s.seed_info["streams"]) == {"independent", "antithetic"}
    assert s.beta["delta_gamma_cv"] == (1.0, 0.5) and s.beta["plain"] == (0.0, 0.0)
    assert type(s.beta["delta_cv"][0]) is float
    assert "fixed" in s.beta_source
    assert s.diagnostics["model_ids"]["combined"] == "paths:hedge_cv:combined"
    assert s.diagnostics["code"] is None
    for key in ("price", "stderr", "vrf"):
        assert key in s.units
    with pytest.raises(Exception):
        s.price = None                                   # frozen
    v = pe.se_ladder(C["S"], [80.0, 100.0, 120.0], C["T"], C["r"], C["sigma"], C["q"], "call",
                     n_steps=4, n_paths=2000, estimators=("delta_cv", "plain"), beta="regression")
    assert v.estimators == ("delta_cv", "plain")
    assert v.price.shape == v.stderr.shape == v.vrf.shape == (2, 3)
    assert v.beta["delta_cv"][0].shape == (3,) and not v.beta["delta_cv"][0].flags.writeable
    assert_close(v.vrf[1], 1.0, rtol=1e-15)


def test_subset_without_plain_still_reports_vrf_against_plain():
    full = pe.se_ladder(C["S"], 100.0, C["T"], C["r"], C["sigma"], C["q"], n_steps=6, n_paths=3000,
                        seed=9)
    sub = pe.se_ladder(C["S"], 100.0, C["T"], C["r"], C["sigma"], C["q"], n_steps=6, n_paths=3000,
                       seed=9, estimators=("combined", "delta_cv"))
    i = {e: j for j, e in enumerate(full.estimators)}
    assert_close(sub.vrf, [full.vrf[i["combined"]], full.vrf[i["delta_cv"]]], rtol=1e-10)
    assert_close(sub.diagnostics["plain_stderr"], full.stderr[i["plain"]], rtol=1e-12)


def test_odd_n_paths_allowed_without_antithetic_rungs():
    lad = pe.se_ladder(C["S"], 100.0, C["T"], C["r"], C["sigma"], C["q"], n_steps=4, n_paths=2001,
                       estimators=("plain", "delta_cv"))
    assert lad.n_paths == 2001 and np.all(np.isfinite(lad.price))
    with pytest.raises(ValueError, match="n_paths"):
        pe.se_ladder(C["S"], 100.0, C["T"], C["r"], C["sigma"], C["q"], n_steps=4, n_paths=2001)


def test_ladder_seed_none_replays():
    a = pe.se_ladder(C["S"], 100.0, C["T"], C["r"], C["sigma"], C["q"], n_steps=4, n_paths=2000,
                     seed=None)
    assert a.seed_info["seed_drawn"] is True
    b = pe.se_ladder(C["S"], 100.0, C["T"], C["r"], C["sigma"], C["q"], n_steps=4, n_paths=2000,
                     seed=a.seed_info["seed"])
    assert_close(b.price, a.price, rtol=1e-15)
    assert_close(b.stderr, a.stderr, rtol=1e-15)
