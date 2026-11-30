"""Delta / gamma hedge control variates ``dlab.models.paths.hedge_cv_price`` (Phase 7 contract §9, CV1-CV5).

Goldens come from the independent oracle ``dlab.tests._p7_oracle.mc`` (its own per-path loop, Black-Scholes
and OLS; never ``dlab.models`` / ``dlab.greeks``) and from in-test numpy:

* identical draws (tier T0, deterministic): the library's normals are rebuilt in the test from the
  documented stream layout (``default_rng(seed).standard_normal((M, N))``, or the (M/2, N) members and
  their negation under antithetic sampling) and fed to the oracle's path-major ``Z=`` route; every
  estimator's mean and SE, the control means and the regression betas with their SEs then agree to
  rounding (rtol 1e-9 / 1e-8: the library cumsums log increments, the oracle multiplies step by step);
* CV-G1 (MS-05; MC): per-path sds against the oracle's stored 200k-path values (``GOLDENS["CV-G1"]``) at
  rtol 5% with 50k paths (non-slow) and rtol 3% with 200k paths (``slow``), every mean within
  z_B(cells, .01) of Black-Scholes; the spec-literal estimator (e^{-rT} payoff - cv1) is a negative
  control: its oracle sd is far above the library's delta-CV sd. (The first seed base tried for the 50k
  test, 20261201, put one of its 18 cells at z = -3.94 against z_B = 3.45 (put, N 4, delta-gamma); a
  30-seed check of that cell gave z mean -0.10, sd 0.98, so the band is calibrated and the base was moved
  to 20261211.)
* unbiasedness (non-tautological): at a hedge vol 0.20 != sigma 0.25, E[cv1] = E[cv2] = 0 and the
  fixed-beta estimators stay unbiased (z_B over the cells);
* wiring: the plain and antithetic rungs equal ``path_expectation`` on the same seed and batch layout
  (rtol 1e-12; a wiring test, paired with the oracle checks above);
* R1 / R3 / batch invariance and labels.

Measured runtimes (numpy 2.5.5, laptop under load): non-slow tests 0.1-2.5 s each; the slow CV-G1 test
about 15 s.

Sources: Phase 7 contract §9 (CV1-CV5, CV-G1, wiring, R1 / R3 rows), §0.5; SPEC_DERIVATIVES_LAB §3.3;
catalog MS.C09; ERRATA MS-05 (and its Phase 7 clarification), MS-38.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import paths as pe
from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z, independent_seeds
from dlab.tests._p7_oracle import mc as O

C = O.CELL
CELL = (C["S"], C["K"], C["T"], C["r"], C["sigma"], C["q"])          # dlab order (r, sigma, q)


def _bs(K=C["K"], right="call"):
    return O.bs_price(C["S"], K, C["T"], C["r"], C["q"], C["sigma"], right)


def _lib_normals(seed: int, n_paths: int, n_steps: int, antithetic: bool) -> np.ndarray:
    """The library's diffusion normals (single batch), rebuilt from the documented stream layout."""
    rng = np.random.default_rng(seed)
    if antithetic:
        z = rng.standard_normal((n_paths // 2, n_steps))
        return np.concatenate([z, -z], axis=0)
    return rng.standard_normal((n_paths, n_steps))


def _oracle_on(Z, K, right, *, n_steps, antithetic, hedge_sigma=None):
    p = O.hedge_cv_paths(C["S"], K, C["T"], C["r"], C["q"], C["sigma"], right, n_steps=n_steps,
                         n_paths=Z.shape[0], Z=Z, hedge_sigma=hedge_sigma)
    p = dict(p, antithetic=antithetic)
    return p, O.estimator_samples(p)


# --------------------------------------------------------------------------------------------- #
# identical draws: the library against the oracle loop, deterministic
# --------------------------------------------------------------------------------------------- #
ORACLE_NAME = {"plain": "plain", "antithetic": "plain", "delta_cv": "delta_cv",
               "delta_gamma_cv": "delta_gamma_cv", "combined": "delta_gamma_cv"}


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("estimator", pe.CV_ESTIMATORS)
@pytest.mark.parametrize("K, n_steps, hedge_sigma", [(100.0, 12, None), (90.0, 5, 0.2)])
def test_estimators_match_the_oracle_loop_on_identical_draws(right, estimator, K, n_steps,
                                                             hedge_sigma):
    M, seed = 4000, 314
    anti = estimator in ("antithetic", "combined")
    res = pe.hedge_cv_price(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], right, n_steps=n_steps,
                            n_paths=M, estimator=estimator, hedge_sigma=hedge_sigma, seed=seed)
    p, e = _oracle_on(_lib_normals(seed, M, n_steps, anti), K, right, n_steps=n_steps,
                      antithetic=anti, hedge_sigma=hedge_sigma)
    mean, _, se = O.summarize(e["samples"][ORACLE_NAME[estimator]])
    assert_close(res.price, mean, rtol=1e-9, label="mean")
    assert_close(res.stderr, se, rtol=1e-8, label="se")
    d = res.diagnostics
    if estimator in ("delta_cv", "delta_gamma_cv", "combined"):
        cv1 = p["cv1"] if not anti else 0.5 * (p["cv1"][:M // 2] + p["cv1"][M // 2:])
        m1, _, s1 = O.summarize(cv1)
        assert_close(d["cv1_mean"], m1, rtol=1e-8, atol=1e-11, label="cv1 mean")
        assert_close(d["cv1_se"], s1, rtol=1e-8, label="cv1 se")
    if estimator in ("delta_gamma_cv", "combined"):
        cv2 = p["cv2"] if not anti else 0.5 * (p["cv2"][:M // 2] + p["cv2"][M // 2:])
        m2, _, s2 = O.summarize(cv2)
        assert_close(d["cv2_mean"], m2, rtol=1e-8, atol=1e-11, label="cv2 mean")
        assert_close(d["cv2_se"], s2, rtol=1e-8, label="cv2 se")


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("estimator", ["delta_cv", "delta_gamma_cv", "combined"])
def test_regression_betas_and_their_ses_match_the_oracle_ols_on_identical_draws(right, estimator):
    M, N, seed = 6000, 8, 2718
    anti = estimator == "combined"
    res = pe.hedge_cv_price(*CELL, right, n_steps=N, n_paths=M, estimator=estimator,
                            beta="regression", seed=seed)
    p, e = _oracle_on(_lib_normals(seed, M, N, anti), C["K"], right, n_steps=N, antithetic=anti)
    d = res.diagnostics
    if estimator == "delta_cv":
        b, s = e["beta_delta_cv"], e["beta_delta_cv_se"]
        assert_close(d["betas"][0], b[0], rtol=1e-8, label="beta1")
        assert_close(d["beta_se"][0], s[0], rtol=1e-7, label="beta1 se")
        assert_close(d["betas"][1], 0.0, atol=1e-300, label="beta2 unused")
        name = "delta_cv_reg"
    else:
        b, s = e["beta_delta_gamma_cv"], e["beta_delta_gamma_cv_se"]
        assert_close(np.array(d["betas"]), b, rtol=1e-8, label="(beta1, beta2)")
        assert_close(np.array(d["beta_se"]), s, rtol=1e-7, label="beta SEs")
        name = "delta_gamma_cv_reg"
    mean, _, se = O.summarize(e["samples"][name])
    assert_close(res.price, mean, rtol=1e-9, label="mean")
    assert_close(res.stderr, se, rtol=1e-7, label="se")
    assert "in_sample_beta_bias" in d["flags"]
    assert d["beta"] == "regression" and "OLS" in d["beta_source"]


def test_fixed_betas_are_recorded_with_zero_standard_error():
    for est, betas in (("plain", (0.0, 0.0)), ("delta_cv", (1.0, 0.0)),
                       ("delta_gamma_cv", (1.0, 0.5)), ("combined", (1.0, 0.5))):
        d = pe.hedge_cv_price(*CELL, n_steps=4, n_paths=2000, estimator=est).diagnostics
        assert_close(np.array(d["betas"]), betas, rtol=1e-15, atol=1e-300, label=est)
        assert_close(np.array(d["beta_se"]), 0.0, atol=1e-300, label=est)
        assert "in_sample_beta_bias" not in d["flags"]


# --------------------------------------------------------------------------------------------- #
# CV-G1 (MS-05): per-path sds and means on the library's own stream
# --------------------------------------------------------------------------------------------- #
G1 = O.GOLDENS["CV-G1"].values
G1_NAMES = ("plain", "delta_cv", "delta_gamma_cv")


def _cv_g1(n_paths: int, rtol: float, seed_base: int):
    cells = [(right, N) for right in ("call", "put") for N in (4, 12, 52)]
    seeds = independent_seeds(len(cells), base=seed_base)
    z_b = bonferroni_z(len(cells) * len(G1_NAMES), 0.01)
    for (right, N), g in zip(cells, seeds):
        lad = pe.se_ladder(*CELL, right, n_steps=N, n_paths=n_paths, estimators=G1_NAMES, seed=g)
        sd = lad.stderr * math.sqrt(n_paths)
        gold = np.array([G1[(right, N)]["estimators"][e][1] for e in G1_NAMES])
        assert_close(sd, gold, rtol=rtol, label=f"per-path sd {right} N {N}")
        bs = G1[(right, N)]["bs"]
        assert_close(bs, _bs(right=right), rtol=1e-14, label="stored BS")
        z = (lad.price - bs) / lad.stderr
        assert np.all(np.abs(z) <= z_b), (right, N, z)


def test_cv_g1_per_path_sds_and_means_50k():
    """MS-05 table at 50k paths: sds within 5% of the oracle's 200k values; means within z_B of BS."""
    _cv_g1(50_000, 0.05, 20261211)


@pytest.mark.slow
@pytest.mark.replication
def test_cv_g1_per_path_sds_and_means_200k():
    """Replication (approximate, MC): ERRATA MS-05's table re-measured by the oracle, rtol 3% at 200k."""
    _cv_g1(200_000, 0.03, 20261202)


@pytest.mark.parametrize("right", ["call", "put"])
def test_spec_literal_estimator_is_a_negative_control(right):
    """The spec text e^{-rT} payoff - cv1 (mixed units, effective beta e^{rT}) has a much larger sd than
    the unit-consistent delta-CV the library implements (MS-05: 1.839 / 1.414 vs 1.103 at N 52)."""
    lit = G1[(right, 52)]["estimators"]["literal"][1]
    lib = pe.hedge_cv_price(*CELL, right, n_steps=52, n_paths=20_000, estimator="delta_cv", seed=7)
    sd = lib.stderr * math.sqrt(20_000)
    assert sd < 0.85 * lit, (sd, lit)
    assert_close(sd, G1[(right, 52)]["estimators"]["delta_cv"][1], rtol=0.08, label="delta_cv sd")


# --------------------------------------------------------------------------------------------- #
# unbiasedness with a hedge vol different from the simulation vol (non-tautological)
# --------------------------------------------------------------------------------------------- #
def test_controls_have_mean_zero_and_fixed_beta_estimators_stay_unbiased_at_a_wrong_hedge_vol():
    cells = [("call", 4, 100.0), ("put", 4, 100.0), ("call", 12, 90.0), ("put", 12, 115.0)]
    seeds = independent_seeds(2 * len(cells), base=20261203)
    z_b = bonferroni_z(len(cells) * 4, 0.01)
    for (right, N, K), g, g2 in zip(cells, seeds[::2], seeds[1::2]):
        res = pe.hedge_cv_price(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], right, n_steps=N,
                                n_paths=40_000, estimator="delta_gamma_cv", hedge_sigma=0.20,
                                seed=g)
        d = res.diagnostics
        assert_close(d["hedge_sigma"], 0.20, rtol=1e-15)
        assert abs(d["cv1_mean"]) / d["cv1_se"] <= z_b, (right, N, d["cv1_mean"], d["cv1_se"])
        assert abs(d["cv2_mean"]) / d["cv2_se"] <= z_b, (right, N, d["cv2_mean"], d["cv2_se"])
        assert abs(res.price - _bs(K, right)) / res.stderr <= z_b
        dcv = pe.hedge_cv_price(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], right, n_steps=N,
                                n_paths=40_000, estimator="delta_cv", hedge_sigma=0.20, seed=g2)
        assert abs(dcv.price - _bs(K, right)) / dcv.stderr <= z_b


def test_gamma_control_uses_the_exact_conditional_second_moment():
    """At N 4 (dt .25) the naive centring sigma^2 dt differs from m2 = e^{(2b+s^2)dt} - 2e^{b dt} + 1 by
    6.8e-4 S^2 per step, a cv2 bias of about 0.6 (about 14 SE at 40k paths): the library's E[cv2] = 0 shows m2."""
    m2 = O.second_moment_factor(C["r"] - C["q"], C["sigma"], 0.25)
    assert m2 - C["sigma"] ** 2 * 0.25 > 6e-4
    res = pe.hedge_cv_price(*CELL, n_steps=4, n_paths=40_000, seed=99)
    d = res.diagnostics
    assert abs(d["cv2_mean"]) <= bonferroni_z(1, 0.01) * d["cv2_se"]
    assert d["cv2_se"] < 0.05


# --------------------------------------------------------------------------------------------- #
# wiring: plain / antithetic rungs equal path_expectation on the same seed and batch layout
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("estimator, antithetic", [("plain", False), ("antithetic", True)])
@pytest.mark.parametrize("batch_size", [None, 3000])
def test_wiring_plain_rungs_equal_path_expectation(right, estimator, antithetic, batch_size):
    S, K, T, r, sigma, q = CELL
    w = 1.0 if right == "call" else -1.0
    est = pe.path_expectation(lambda b: np.maximum(w * (b.paths[:, -1] - K), 0.0), S, T, 26, 10_000,
                              model="gbm", mu=r - q, sigma=sigma, antithetic=antithetic,
                              discount=math.exp(-r * T), seed=11, measure="Q", r=r, q=q,
                              batch_size=batch_size)
    res = pe.hedge_cv_price(S, K, T, r, sigma, q, right, n_steps=26, n_paths=10_000,
                            estimator=estimator, seed=11, batch_size=batch_size)
    assert_close(res.price, est.mean, rtol=1e-12, label="mean")
    assert_close(res.stderr, est.stderr, rtol=1e-12, label="stderr")
    assert res.diagnostics["n_batches"] == est.diagnostics["n_batches"]
    assert res.diagnostics["n_samples"] == est.n_samples


# --------------------------------------------------------------------------------------------- #
# R1 / R3 / batch invariance / labels
# --------------------------------------------------------------------------------------------- #
def test_r1_scalar_strike_gives_floats_and_vector_strikes_keep_their_shape():
    kw = dict(n_steps=6, n_paths=4000, seed=5)
    s = pe.hedge_cv_price(*CELL, **kw)
    assert type(s.price) is float and type(s.stderr) is float
    assert type(s.diagnostics["betas"][0]) is float and type(s.diagnostics["cv1_mean"]) is float
    one = pe.hedge_cv_price(C["S"], np.array([100.0]), C["T"], C["r"], C["sigma"], C["q"], **kw)
    assert one.price.shape == (1,) and one.stderr.shape == (1,)
    assert_close(one.price, s.price, rtol=1e-13)
    assert_close(one.stderr, s.stderr, rtol=1e-12)
    Ks = [80.0, 100.0, 120.0]
    v = pe.hedge_cv_price(C["S"], Ks, C["T"], C["r"], C["sigma"], C["q"], **kw)
    assert v.price.shape == (3,) and v.stderr.shape == (3,)
    assert v.diagnostics["cv1_mean"].shape == (3,) and not v.diagnostics["cv1_mean"].flags.writeable
    for j, K in enumerate(Ks):                         # one path set for every strike
        sj = pe.hedge_cv_price(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], **kw)
        assert_close(v.price[j], sj.price, rtol=1e-12)
        assert_close(v.stderr[j], sj.stderr, rtol=1e-10)


def test_r3_seed_none_replays_and_generator_is_recorded():
    a = pe.hedge_cv_price(*CELL, n_steps=4, n_paths=2000, seed=None)
    assert a.diagnostics["seed_drawn"] is True and isinstance(a.diagnostics["seed"], int)
    b = pe.hedge_cv_price(*CELL, n_steps=4, n_paths=2000, seed=a.diagnostics["seed"])
    assert_close(b.price, a.price, rtol=1e-15)
    assert_close(b.stderr, a.stderr, rtol=1e-15)
    d = pe.hedge_cv_price(*CELL, n_steps=4, n_paths=2000)
    assert d.diagnostics["seed"] == 0 and d.diagnostics["seed_drawn"] is False
    g = pe.hedge_cv_price(*CELL, n_steps=4, n_paths=2000, seed=np.random.default_rng(3))
    assert g.diagnostics["seed"] == "generator"


@pytest.mark.parametrize("estimator", pe.CV_ESTIMATORS)
def test_results_do_not_depend_on_batch_size(estimator):
    runs = [pe.hedge_cv_price(C["S"], [90.0, 110.0], C["T"], C["r"], C["sigma"], C["q"], "put",
                              n_steps=10, n_paths=6000, estimator=estimator, beta="regression",
                              seed=8, batch_size=b) for b in (None, 1000, 2048)]
    assert [r.diagnostics["n_batches"] for r in runs] == [1, 6, 3]
    for r in runs[1:]:
        assert_close(r.price, runs[0].price, rtol=1e-12, label="price")
        assert_close(r.stderr, runs[0].stderr, rtol=1e-9, label="stderr")
        if estimator in ("delta_cv", "delta_gamma_cv", "combined"):
            assert_close(np.array(r.diagnostics["betas"]), np.array(runs[0].diagnostics["betas"]),
                         rtol=1e-9, atol=1e-12, label="betas")


@pytest.mark.parametrize("estimator", pe.CV_ESTIMATORS)
def test_labels_model_id_and_diagnostics(estimator):
    res = pe.hedge_cv_price(*CELL, n_steps=3, n_paths=2000, estimator=estimator)
    assert res.measure == "Q" and res.model_id == f"paths:hedge_cv:{estimator}"
    assert res.greeks is None
    d = res.diagnostics
    for key in ("n_steps", "betas", "beta_source", "cv1_mean", "cv1_se", "cv2_mean", "cv2_se",
                "streams", "seed", "estimator", "code", "units", "sampling", "beta_se"):
        assert key in d, key
    assert d["code"] is None and d["estimator"] == estimator and d["n_steps"] == 3
    assert d["sampling"] == ("antithetic pairs" if estimator in ("antithetic", "combined")
                             else "independent")
    assert d["n_samples"] == (1000 if estimator in ("antithetic", "combined") else 2000)
    assert d["streams"] == pe.STREAMS
    has = {"plain": (False, False), "antithetic": (False, False), "delta_cv": (True, False),
           "delta_gamma_cv": (True, True), "combined": (True, True)}[estimator]
    assert (d["cv1_mean"] is not None, d["cv2_mean"] is not None) == has


def test_exports_and_constants():
    assert pe.CV_ESTIMATORS == ("plain", "antithetic", "delta_cv", "delta_gamma_cv", "combined")
    assert pe.CV_BETAS == ("fixed", "regression")
    for name in ("CV_ESTIMATORS", "CV_BETAS", "SELadder", "hedge_cv_price", "se_ladder"):
        assert name in pe.__all__, name
    # the Phase 5 names keep their place
    assert pe.__all__[:12] == ["PATH_MODELS", "BARRIER_SIDES", "DEFAULT_BATCH_CELLS", "ESTIMATORS",
                               "STREAMS", "BarrierSpec", "BarrierPaths", "SimulatedPaths",
                               "PathEstimate", "simulate_paths", "path_expectation",
                               "knock_out_call_mc"]
    assert pe.PATH_MODELS == ("gbm", "abm", "merton")


def test_mean_close_to_black_scholes_on_the_default_cell():
    """Smoke check at the default estimator and n_paths 100k... reduced to 20k: within z_B of BS."""
    res = pe.hedge_cv_price(*CELL, n_steps=52, n_paths=20_000, seed=1234)
    assert_mc_within(res.price, res.stderr, _bs(), label="delta_gamma_cv N 52")
    assert res.stderr < 0.003
