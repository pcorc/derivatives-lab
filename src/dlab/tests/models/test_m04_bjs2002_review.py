"""Review checks for the Bjerksund & Stensland (2002) engine (catalog MS.C17;
``dlab.models.approximations.price(..., method="bjs2002")`` and ``bvn_cdf``).

Goldens are independent of the code under test and of the Haug transcription oracle:
- the strategy value "exercise at the first hit of I2 on [0, t1], of I1 on [t1, T]" by a
  Crank-Nicolson solve of the Black-Scholes PDE with both barriers on grid nodes
  (``dlab.tests._m04_oracle.bjs2002_pde``; no phi, psi or bivariate normal), using the triggers
  the library reports. Measured |closed form - PDE| <= 1e-5 at 1200 time steps; tolerance 1e-4;
- input policy of the public ``bvn_cdf``: invalid input raises ValueError naming the argument.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import approximations as apx
from dlab.tests._helpers import assert_close
from dlab.tests._m04_oracle import bjs2002_pde as pde


def _pde_value(S, K, T, r, q, sigma, right, res):
    """PDE value of the strategy with the library's reported triggers (puts via
    P(S, K, T, r, q) = C(K, S, T, q, r), call triggers K S / S**)."""
    early = float(res.diagnostics["exercise_boundary"])
    late = float(res.diagnostics["exercise_boundary_late"])
    t1 = apx._T1_FRACTION * T
    if right == "call":
        return pde.call_strategy(S, K, T, r, q, sigma, late, early, t1)
    return pde.call_strategy(K, S, T, q, r, sigma, K * S / late, K * S / early, t1)


@pytest.mark.crossval
@pytest.mark.parametrize("S,K,T,r,q,sigma,right", [
    (100.0, 100.0, 1.0, 0.08, 0.02, 0.25, "call"),
    (90.0, 100.0, 3.0, 0.05, 0.02, 0.20, "call"),
    (42.0, 40.0, 0.75, 0.04, 0.08, 0.35, "call"),      # Haug's example, b = -4%
    (276.0, 100.0, 3.0, 0.05, 0.02, 0.20, "call"),     # I1 <= S < I2: inside the late region
    (100.0, 105.0, 1.0, 0.06, 0.02, 0.25, "put"),
    (100.0, 100.0, 4.5, 0.03, 0.12, 0.10, "call"),     # 'flat_t1' (I(t1) > I(T))
])
def test_closed_form_equals_pde_value_of_the_two_step_strategy(S, K, T, r, q, sigma, right):
    res = apx.price(S, K, T, r, sigma, q, right, "bjs2002")
    assert res.diagnostics["status"] == "ok"
    assert_close(res.price, _pde_value(S, K, T, r, q, sigma, right, res), atol=1e-4,
                 label=f"{right} S={S} K={K} T={T} ({res.diagnostics['boundary_solver']})")


@pytest.mark.parametrize("kwargs,match", [
    (dict(rho=None), "rho"), (dict(rho=[0.1, 0.2]), "rho"), (dict(rho="x"), "rho"),
    (dict(a=None), "a must"), (dict(b="x"), "b"), (dict(a=[0.0, None]), "a must"),
])
def test_bvn_cdf_input_policy_raises_value_error(kwargs, match):
    """Regression (review): rho=None or a list raised TypeError and a=None was reported as
    'must be finite'; the policy is ValueError naming the argument."""
    args = dict(a=0.0, b=0.0, rho=0.5)
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        apx.bvn_cdf(**args)


def test_bvn_cdf_accepts_size_one_rho_and_broadcasts():
    got = apx.bvn_cdf(np.array([0.0, -1.0]), 0.0, np.array([0.5]))
    assert got.shape == (2,)
    assert_close(got[0], 0.25 + np.arcsin(0.5) / (2.0 * np.pi), atol=1e-14)
