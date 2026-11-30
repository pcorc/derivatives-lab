"""HE-G8: battery carry-overs through ``price_grid`` (catalog HP.C05; ERRATA HP-01, HP-03, HP-22).

- rho = 0 smile symmetry in k = ln(K/F) (Renault-Touzi; HP-03): IV(k) = IV(-k) to 1e-10, and the values
  against the oracle (SF-G8: adaptive-quad Lewis + brentq).
- Negative control (HP-01, HP-22): the oracle's ORIGINAL-paper CF on 300 tau in [0.1, 15] (S = K = 100,
  r = q = 0, theta = v0 = 0.04) gives NaN or deviates > 1e-3 at >= 50 points on the three stress sets, while
  ``price_grid`` matches the repository Lewis oracle (``tests/oracles/heston_lewis.py``, its own contour) at
  every tau to 1e-11 S. Adjacent smooth prices legitimately move up to 0.53, so "no jumps" is not a test.
  The full 300-tau sweep is ``slow``; the non-slow version uses every 10th tau (>= 5 bad of 30).
- dV/dtheta* > 0 with converged quadrature on a (K, T) grid.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc
from dlab.tests.oracles.heston_lewis import heston_call_lewis
from dlab.vol import implied_vol

TAUS = np.linspace(0.1, 15.0, 300)


@pytest.mark.replication
def test_rho_zero_smile_symmetry():
    """Exact replication of the rho = 0 symmetry IV(k) = IV(-k) (HP-03; SF-G8 values)."""
    p = HestonParams(kappa=2.0, theta=0.01, xi=0.4, rho=0.0, v0=0.01)
    F, T = 100.0, 0.5
    ks = np.array([0.05, 0.1, 0.2])
    K = F * np.exp(np.concatenate([ks, -ks]))
    res = heston.price_grid(F, K, T, 0.0, 0.0, params=p)
    iv = np.asarray(implied_vol(res.price, F, K, T, 0.0, 0.0, "call"), dtype=float).reshape(-1)
    assert_close(iv[:3], iv[3:], atol=1e-10, label="symmetry")
    want = orc.GOLDENS["SF-G8"].values
    for i, k in enumerate(ks):
        assert_close(iv[i], want[str(float(k))]["iv_plus"], atol=1e-10)
        assert_close(iv[3 + i], want[str(float(k))]["iv_minus"], atol=1e-10)


def _trap_case(params, taus):
    st = orc.trap_statistics(*params, taus=taus)
    hp = HestonParams(**dict(zip(orc.PARAM_NAMES, params)))
    res = heston.price_grid(100.0, 100.0, taus, 0.0, 0.0, params=hp)
    assert np.all(res.diagnostics["quad_converged"])
    want = np.array([float(heston_call_lewis(100.0, np.array([100.0]), float(t), 0.0, 0.0, **hp.as_kwargs())[0])
                     for t in taus])
    assert_close(res.price, want, atol=1e-11 * 100.0, label=f"price_grid vs Lewis {params}")
    return st


@pytest.mark.crossval
@pytest.mark.parametrize("params", orc.TRAP_SETS, ids=orc.TRAP_NAMES)
def test_original_form_trap_negative_control_reduced(params):
    st = _trap_case(params, TAUS[::10])
    assert st["n_bad"] >= 5, st["n_bad"]


@pytest.mark.slow
@pytest.mark.crossval
@pytest.mark.parametrize("params", orc.TRAP_SETS, ids=orc.TRAP_NAMES)
def test_original_form_trap_negative_control_full(params):
    st = _trap_case(params, TAUS)
    assert st["n_bad"] >= 50, st["n_bad"]
    assert st["n_nan"] >= 50, st["n_nan"]


@pytest.mark.invariant
def test_dtheta_positive_with_converged_quadrature():
    p = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.03)
    K = np.array([70.0, 85.0, 100.0, 115.0, 130.0])[:, None]
    T = np.array([0.1, 0.5, 2.0, 5.0])[None, :]
    for right in ("call", "put"):
        res = heston.price_grid(100.0, K, T, 0.03, 0.01, right, params=p, greeks=True)
        assert np.all(res.diagnostics["quad_converged"])
        assert np.all(res.greeks.extras["dtheta"] > 0.0)
        assert np.all(res.greeks.extras["dv0"] > 0.0)
        assert math.isfinite(float(np.max(res.greeks.extras["dtheta"])))
