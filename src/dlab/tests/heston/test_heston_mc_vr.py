"""HE9 / HE-G10: ``heston.price_mc_vr`` variance-reduced estimators (contract §0.3 HE9, §4.2; ERRATA HP-32).

- Wiring: every estimator equals the ``_p7_oracle`` reference (Euler loop on the spawned normals + per-path
  estimator samples with in-sample betas) to rtol 1e-12, calls and puts.
- HE-G10 (MC; floors about half the measured ratios): variance reduction VR = (SE_plain / SE_x)^2 at equal
  paths, per right (the conditional put is the BS put at (S_eff, sigma_eff); its floors are lower,
  Appendix C F1). Both sets and rights at 50k paths, 64 steps.
- HE9 coupling (non-slow wiring): ``step_bias=True`` leaves the price bitwise unchanged; the coupled pair
  equals the oracle's ``step_bias_pair`` on children 2 and 3 (rtol 1e-12); paired and independent SEs are
  both reported (documentation).
- Labels, seeds (R3), deterministic limits, NaN, R1 over K, input policy.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc

SETS = {name: HestonParams(**dict(zip(orc.PARAM_NAMES, p))) for name, p in orc.G10_SETS.items()}
MKT = orc.G10_MKT
FLOORS = orc.GOLDENS["HE-G10"].values["documentation"]["floors"]
ORDER = ("cv_terminal", "conditional", "conditional_cv")


def _run(p, estimator, right="call", n_paths=5000, n_steps=16, seed=21, K=None, **kw):
    K = MKT["K"] if K is None else K
    return heston.price_mc_vr(MKT["S"], K, MKT["T"], MKT["r"], MKT["q"], right, params=p, estimator=estimator,
                              n_paths=n_paths, n_steps=n_steps, seed=seed, **kw)


@pytest.mark.parametrize("right", ["call", "put"])
def test_wiring_estimators_equal_oracle(right):
    p = SETS["feller_boundary"]
    K = np.array([80.0, 100.0, 125.0])
    n_paths, n_steps, seed = 4000, 16, 9
    ch = orc.spawn_children(seed, 2)
    zv, zp = orc.draw_normals(ch[0], n_paths, n_steps), orc.draw_normals(ch[1], n_paths, n_steps)
    paths = orc.euler_loop(*p.as_kwargs().values(), MKT["S"], MKT["T"], MKT["r"] - MKT["q"], zv, zp)
    for est in heston.MC_ESTIMATORS:
        res = _run(p, est, right, n_paths=n_paths, n_steps=n_steps, seed=seed, K=K)
        for j, k in enumerate(K):
            ref = orc.mc_estimators(paths, MKT["S"], k, MKT["T"], MKT["r"], MKT["q"], p.rho, right)
            m, se = orc.mc_price(ref[est])
            assert_close(res.price[j], m, rtol=1e-12, atol=1e-12, label=f"{est} {right} K={k}")
            assert_close(res.stderr[j], se, rtol=1e-9, atol=1e-13, label=f"{est} se")
            if est in ("cv_terminal", "conditional_cv"):
                assert_close(res.diagnostics["beta"][j], ref[f"beta_{est}"], rtol=1e-9)


def _vr(p, right, n_paths):
    se = {est: float(_run(p, est, right, n_paths=n_paths, n_steps=64, seed=2024).stderr)
          for est in heston.MC_ESTIMATORS}
    return {est: (se["plain"] / se[est]) ** 2 for est in ORDER}


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("name", list(SETS))
def test_variance_reduction_floors(name, right):
    """50k paths, 64 steps, fixed seed (about 1 s per case)."""
    vr = _vr(SETS[name], right, 50_000)
    for est, floor in zip(ORDER, FLOORS[right][name]):
        assert vr[est] >= floor, (name, right, est, vr[est], floor)


def test_step_bias_coupling_wiring():
    p = SETS["feller_violated"]
    n, M, seed = 8, 5000, 17
    for right in ("call", "put"):
        plain = _run(p, "conditional_cv", right, n_paths=M, n_steps=n, seed=seed)
        sb = _run(p, "conditional_cv", right, n_paths=M, n_steps=n, seed=seed, step_bias=True)
        np.testing.assert_array_equal(np.asarray(sb.price), np.asarray(plain.price))
        np.testing.assert_array_equal(np.asarray(sb.stderr), np.asarray(plain.stderr))
        d = sb.diagnostics["step_bias"]
        assert sb.diagnostics["step_bias_coupling"] == "coupled"
        ref = orc.step_bias_pair(*p.as_kwargs().values(), MKT["S"], MKT["K"], MKT["T"], MKT["r"], MKT["q"],
                                 n_steps=n, n_paths=M, seed=seed, right=right)
        for key in ("P_n", "P_2n", "d"):
            assert_close(d[key], ref[key], rtol=1e-12, atol=1e-12, label=key)
        for key in ("se_n", "se_2n", "se_d", "se_independent"):
            assert_close(d[key], ref[key], rtol=1e-9, label=key)
        assert d["fine_n_steps"] == 2 * n and d["n_steps"] == n


def test_labels_seed_and_diagnostics():
    p = SETS["feller_boundary"]
    for est in heston.MC_ESTIMATORS:
        res = _run(p, est)
        assert res.measure == "Q-model:heston" and res.model_id == f"heston_mc:{est}"
        assert res.diagnostics["estimator"] == est and res.diagnostics["seed"] == 21
        assert isinstance(res.price, float) and isinstance(res.stderr, float)
    cv = _run(p, "conditional_cv").diagnostics
    assert cv["beta_source"].startswith("in_sample") and cv["cv_mean"] == MKT["S"]
    ct = _run(p, "cv_terminal").diagnostics
    assert_close(ct["cv_mean"], MKT["S"] * math.exp(-MKT["q"] * MKT["T"]), rtol=1e-15)
    assert "beta" not in _run(p, "plain").diagnostics
    a, b = _run(p, "conditional", seed=None), None
    b = _run(p, "conditional", seed=a.diagnostics["seed"])
    assert a.price == b.price
    v = _run(SETS["feller_violated"], "plain").diagnostics
    assert v["feller_satisfied"] is False and any("biased" in w for w in v["warnings"])
    assert _run(p, "plain").diagnostics["warnings"] == []


def test_r1_over_k_and_nan_strike():
    p = SETS["feller_boundary"]
    r = _run(p, "conditional_cv", K=np.array([[90.0, np.nan], [100.0, 110.0]]))
    assert r.price.shape == (2, 2) and r.stderr.shape == (2, 2)
    assert np.isnan(r.price[0, 1]) and np.isnan(r.stderr[0, 1])
    assert np.all(np.isfinite(r.price[[0, 1, 1], [0, 0, 1]]))
    one = _run(p, "conditional_cv", K=np.array([100.0]))
    assert one.price.shape == (1,)


def test_deterministic_limits_and_nan_inputs():
    p = SETS["feller_boundary"]
    K = np.array([90.0, 100.0, 110.0])
    for right, sign in (("call", 1.0), ("put", -1.0)):
        r0 = heston.price_mc_vr(100.0, K, 0.0, 0.03, 0.0, right, params=p)
        assert_close(r0.price, np.maximum(sign * (100.0 - K), 0.0), atol=1e-15)
        assert np.all(r0.stderr == 0.0)
        rs = heston.price_mc_vr(0.0, K, 1.0, 0.03, 0.0, right, params=p)
        want = np.zeros(3) if right == "call" else K * math.exp(-0.03)
        assert_close(rs.price, want, rtol=1e-15)
    rn = heston.price_mc_vr(np.nan, K, 1.0, 0.03, 0.0, params=p)
    assert np.all(np.isnan(rn.price)) and rn.diagnostics["error"] == "NaN input"


def test_input_policy():
    p = SETS["feller_boundary"]
    with pytest.raises(ValueError, match="estimator"):
        _run(p, "antithetic")
    with pytest.raises(ValueError, match="params"):
        _run(p.to_p(0.5, provenance="t"), "plain")
    with pytest.raises(ValueError, match=r"\bS\b"):
        heston.price_mc_vr(np.array([100.0, 101.0]), 100.0, 1.0, 0.03, params=p)
    with pytest.raises(ValueError, match="r"):
        heston.price_mc_vr(100.0, 100.0, 1.0, math.inf, params=p)
    with pytest.raises(ValueError, match="K"):
        heston.price_mc_vr(100.0, np.array([100.0, -math.inf]), 1.0, 0.03, params=p)
    with pytest.raises(ValueError, match="n_paths"):
        _run(p, "plain", n_paths=1)
    with pytest.raises(ValueError, match="n_steps"):
        _run(p, "plain", n_steps=0)
    with pytest.raises(ValueError, match="step_bias"):
        _run(p, "plain", step_bias="yes")
    with pytest.raises(ValueError, match="right"):
        _run(p, "plain", right="straddle")
    with pytest.raises(ValueError, match="seed"):
        _run(p, "plain", seed=-1)
