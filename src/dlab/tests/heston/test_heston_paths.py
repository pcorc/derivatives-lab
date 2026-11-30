"""HE8 / HE-G9: ``heston.simulate_paths`` with the integrated variance (contract §0.3 HE8, §4.2).

- E[Int v] = theta T + (v0 - theta)(1 - e^{-kappa T})/kappa within z_B over the tested cells (MC);
  Var(Int v) (oracle closed form, 6.0921020e-4 at kappa 2, theta = v0 .04, xi .4, T 1) within z_B SE plus a
  2% Euler budget (400 steps).
- Wiring: the paths equal the ``_p7_oracle`` Euler loop on the normals of ``default_rng(seed).spawn(2)``
  (children 0: Z_v, 1: Z_perp) to rtol 1e-15.
- Seed replay (bitwise), batch-size invariance, ``seed=None`` replay through ``diagnostics["seed"]``;
  V2 (mu required; a Q label needs r, q and mu = r - q), Eq. 27 under a P label (lam explicit),
  Feller-violating runs finite with the flag and the "biased" warning; store="full".
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams, HestonPaths
from dlab.tests._helpers import assert_close, bonferroni_z
from dlab.tests._p7_oracle import heston as orc

G9 = orc.G9_SET
PQ = HestonParams(kappa=G9["kappa"], theta=G9["theta"], xi=G9["xi"], rho=-0.7, v0=G9["v0"])


def _q(p=PQ, **kw):
    a = dict(mu=0.02, measure="Q-model:heston", r=0.03, q=0.01, seed=11)
    a.update(kw)
    return heston.simulate_paths(p, 100.0, a.pop("T", 1.0), a.pop("n_steps", 16), a.pop("n_paths", 2000), **a)


@pytest.mark.crossval
def test_expected_integrated_variance_within_bonferroni_bands():
    cells = [(0.25, 100), (0.5, 200), (1.0, 400)]
    z = bonferroni_z(len(cells), 0.01)
    for i, (T, n) in enumerate(cells):
        hp = heston.simulate_paths(PQ, 100.0, T, n, 20_000, mu=0.0, measure="P", lam=0.0, seed=1000 + i)
        x = hp.int_v
        mean, se = float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))
        truth = orc.int_var_mean(PQ.kappa, PQ.theta, PQ.v0, T)
        assert abs(mean - truth) <= z * se, (T, mean, truth, se)


@pytest.mark.crossval
def test_variance_of_integrated_variance():
    T = G9["T"]
    hp = heston.simulate_paths(PQ, 100.0, T, 400, 20_000, mu=0.0, measure="P", lam=0.0, seed=2024)
    x = hp.int_v
    var = float(x.var(ddof=1))
    m4 = float(np.mean((x - x.mean()) ** 4))
    se = math.sqrt(max(m4 - var * var, 0.0) / x.size)
    truth = orc.int_var_var(PQ.kappa, PQ.theta, PQ.xi, PQ.v0, T)
    assert_close(truth, orc.GOLDENS["HE-G9"].values["Var_int_v"], rtol=1e-12)
    assert abs(var - truth) <= bonferroni_z(1, 0.01) * se + 0.02 * truth, (var, truth, se)


def test_wiring_paths_equal_oracle_euler_loop():
    n_paths, n_steps, seed = 3000, 24, 5
    hp = heston.simulate_paths(PQ, 100.0, 0.75, n_steps, n_paths, mu=0.02, measure="Q", r=0.03, q=0.01,
                               seed=seed, store="full")
    ch = orc.spawn_children(seed, 2)
    zv = orc.draw_normals(ch[0], n_paths, n_steps)
    zp = orc.draw_normals(ch[1], n_paths, n_steps)
    ref = orc.euler_loop(*PQ.as_kwargs().values(), 100.0, 0.75, 0.02, zv, zp, store_full=True)
    for name in ("S_T", "v_T", "int_v", "int_sqrt_v_dWv", "S", "v"):
        assert_close(getattr(hp, name), ref[name], rtol=1e-15, atol=1e-15, label=name)
    assert_close(hp.times, np.linspace(0.0, 0.75, n_steps + 1), rtol=1e-15)
    assert_close(hp.S[:, -1], hp.S_T, rtol=1e-15)
    assert hp.S.shape == hp.v.shape == (n_paths, n_steps + 1)


def test_seed_replay_batch_invariance_and_entropy_replay():
    a = _q()
    b = _q()
    np.testing.assert_array_equal(a.S_T, b.S_T)
    np.testing.assert_array_equal(a.int_v, b.int_v)
    for bs in (1, 7, 333, 5000):
        c = _q(batch_size=bs)
        np.testing.assert_array_equal(a.S_T, c.S_T)
        np.testing.assert_array_equal(a.int_sqrt_v_dWv, c.int_sqrt_v_dWv)
    d = _q(seed=None)
    assert d.diagnostics["seed_drawn"] is True
    e = _q(seed=d.diagnostics["seed"])
    np.testing.assert_array_equal(d.v_T, e.v_T)
    g = _q(seed=np.random.default_rng(11))
    assert g.diagnostics["seed"] == "generator"
    np.testing.assert_array_equal(g.S_T, a.S_T)          # default_rng(11) is make_rng(11)'s generator


def test_result_type_labels_and_read_only():
    a = _q()
    assert isinstance(a, HestonPaths)
    assert a.measure == "Q-model:heston" and a.scheme == "full_truncation_euler"
    assert a.S is None and a.v is None
    for name in ("times", "S_T", "v_T", "int_v", "int_sqrt_v_dWv"):
        assert not getattr(a, name).flags.writeable
        assert isinstance(a.units[name], str)
    assert a.mu == 0.02 and a.r == 0.03 and a.q == 0.01
    d = a.diagnostics
    for key in ("seed", "streams", "batch_size", "feller_2kt_minus_xi2", "feller_satisfied", "warnings"):
        assert key in d
    assert d["feller_satisfied"] and d["warnings"] == ()
    with pytest.raises(AttributeError):
        a.mu = 1.0


def test_v2_drift_rules():
    with pytest.raises(ValueError, match="mu"):
        _q(mu=0.03)                                  # Q label with mu != r - q
    with pytest.raises(ValueError, match=r"\br\b"):
        heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=0.02, measure="Q", q=0.01)
    with pytest.raises(ValueError, match=r"\bq\b"):
        heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=0.02, measure="Q", r=0.03)
    with pytest.raises(ValueError, match="mu"):
        heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=None, measure="P", lam=0.0)
    with pytest.raises(TypeError):
        heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, measure="P", lam=0.0)     # mu is keyword-required
    with pytest.raises(ValueError, match="measure"):
        heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=0.0, measure="traded")
    with pytest.raises(ValueError, match="measure"):
        heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=0.0, measure="Q-model:merton", r=0.0, q=0.0)


def test_eq27_under_a_p_label():
    with pytest.raises(ValueError, match="lam"):
        heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=0.05)            # Q params, P label, no lam
    hp = heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=0.05, lam=-1.0)
    kp, tp = orc.q_to_p(PQ.kappa, PQ.theta, -1.0)
    assert hp.params.measure == "P" and hp.measure == "P"
    assert_close(hp.params.kappa, kp, rtol=1e-15)
    assert_close(hp.params.theta, tp, rtol=1e-15)
    assert hp.params.xi == PQ.xi and hp.params.v0 == PQ.v0
    # lam = 0 is explicit and leaves the parameters unchanged
    h0 = heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=0.05, lam=0.0)
    assert h0.params.kappa == PQ.kappa and h0.params.theta == PQ.theta
    # lam does not apply to Q paths
    with pytest.raises(ValueError, match="lam"):
        heston.simulate_paths(PQ, 100.0, 1.0, 4, 10, mu=0.02, measure="Q", r=0.03, q=0.01, lam=0.5)
    # P-labelled params under a Q label are converted back with their own lam
    pp = PQ.to_p(-1.0, provenance="t")
    hq = heston.simulate_paths(pp, 100.0, 1.0, 4, 10, mu=0.02, measure="Q", r=0.03, q=0.01)
    assert hq.params.measure == "Q-model:heston"
    assert_close(hq.params.kappa, PQ.kappa, rtol=1e-14)
    assert_close(hq.params.theta, PQ.theta, rtol=1e-14)


def test_feller_violating_set_runs_finite_with_flag():
    p = HestonParams(kappa=1.0, theta=0.04, xi=0.8, rho=-0.7, v0=0.04)
    hp = heston.simulate_paths(p, 100.0, 1.0, 64, 5000, mu=0.03, measure="Q", r=0.03, q=0.0, seed=3)
    assert np.all(np.isfinite(hp.S_T)) and np.all(np.isfinite(hp.int_v))
    assert np.all(hp.int_v >= 0.0)
    d = hp.diagnostics
    assert d["feller_satisfied"] is False and d["feller_2kt_minus_xi2"] < 0
    assert any("biased" in w for w in d["warnings"])
    assert 0.0 < d["mean_negative_variance_fraction"] < 1.0


def test_input_policy():
    for name, kw in (("S0", dict(S0=-1.0)), ("S0", dict(S0=math.inf)), ("T", dict(T=0.0)),
                     ("T", dict(T=math.nan)), ("n_steps", dict(n_steps=0)), ("n_paths", dict(n_paths=0)),
                     ("mu", dict(mu=math.inf)), ("mu", dict(mu=True)), ("batch_size", dict(batch_size=0)),
                     ("store", dict(store="all"))):
        a = dict(S0=100.0, T=1.0, n_steps=4, n_paths=10, mu=0.0, lam=0.0)
        a.update(kw)
        with pytest.raises(ValueError, match=name):
            heston.simulate_paths(PQ, a.pop("S0"), a.pop("T"), a.pop("n_steps"), a.pop("n_paths"), **a)
    with pytest.raises(ValueError, match="params"):
        heston.simulate_paths(object(), 100.0, 1.0, 4, 10, mu=0.0, lam=0.0)
