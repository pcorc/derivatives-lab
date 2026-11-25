"""Merton (1973) Eq. 46 against an independent solve of its ODE (catalog ME.C17; Phase 5 contract
§6.4; the spec's mandatory gate against a transcription error, SPEC_MERTON_1973 §6.5).

The perpetual call with a constant dollar dividend solves 1/2 sigma^2 S^2 W'' + (r S - d) W' - r W = 0
with W(0) = 0 and W ~ S - d/r. The oracle ``_p5_oracle.eq46_bvp`` solves it with
``scipy.integrate.solve_bvp`` on u = ln S in [0, ln 1e5] (W(1) = 0; Robin condition
S W' - S = -gamma (W - S + d/r) at S = 1e5), never touching dlab. The comparison uses the mixed
tolerance |dW| <= 1e-4 max(W, 1e-8 K) of ERRATA ME-20 (W underflows towards 0 as S -> 0, so a pure
relative tolerance is unattainable there).

* ``test_eq46_matches_bvp_contract_grid`` is the contract row verbatim (4001 nodes, tol 1e-10:
  about 11 s measured on the project venv, so @slow).
* ``test_eq46_matches_bvp_reduced`` is its non-slow version (tol 1e-8, 2001 initial nodes; about
  0.01 s per solve; measured worst relative error 2.5e-8) over three (r, sigma, d) sets.
* ``test_eq46_ode_residual_with_analytic_greeks`` checks the ODE pointwise with dlab's own analytic
  delta and gamma (an exact identity of the closed form; the Greeks are checked against the oracle
  and finite differences in ``test_perpetual_call_dividend.py``).

Sources: contract §6.2, §6.4 (Eq. 46 ODE row); SPEC_MERTON_1973 §3.6 Eq. 44, §3.7, §6.5; catalog
ME.C06, ME.C17; ERRATA ME-01, ME-20.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models.perpetuals import perpetual_call_constant_dividend as eq46
from dlab.tests import _p5_oracle as O

S_GRID = (2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 100.0, 200.0, 400.0, 1000.0, 1e4)
K = 100.0


def _check_against(sol, r, sigma, d, K_):
    assert sol.status == 0, sol.message
    W = eq46(np.array(S_GRID), K_, r, sigma, d).price
    Wb = sol.sol(np.log(np.array(S_GRID)))[0]
    err = np.abs(Wb - W)
    bound = 1e-4 * np.maximum(W, 1e-8 * K_)
    assert np.all(err <= bound), (f"Eq. 46 vs ODE (r={r}, sigma={sigma}, d={d}): worst "
                                  f"{float(np.max(err / bound)):.3g} x bound")


@pytest.mark.slow
@pytest.mark.crossval
def test_eq46_matches_bvp_contract_grid():
    sol = O.eq46_bvp(0.05, 0.30, 3.0, S_lo=1.0, S_hi=1e5, n_nodes=4001, tol=1e-10)
    _check_against(sol, 0.05, 0.30, 3.0, K)


@pytest.mark.crossval
@pytest.mark.parametrize("r, sigma, d", [(0.05, 0.30, 3.0), (0.03, 0.20, 1.0), (0.08, 0.50, 5.0)])
def test_eq46_matches_bvp_reduced(r, sigma, d):
    sol = O.eq46_bvp(r, sigma, d, tol=1e-8, n_nodes=2001)
    _check_against(sol, r, sigma, d, max(K, 2.0 * d / r))


@pytest.mark.invariant
@pytest.mark.parametrize("r, sigma, d", [(0.05, 0.30, 3.0), (0.03, 0.20, 1.0), (0.08, 0.50, 5.0),
                                         (0.05, 0.10, 3.0)])
def test_eq46_ode_residual_with_analytic_greeks(r, sigma, d):
    S = np.geomspace(5.0, 1e4, 200)
    res = eq46(S, max(K, 2.0 * d / r), r, sigma, d, True)
    W, De, Ga = res.price, res.greeks.delta, res.greeks.gamma
    terms = (0.5 * sigma**2 * S**2 * Ga, (r * S - d) * De, -r * W)
    resid = sum(terms)
    scale = sum(np.abs(t) for t in terms)
    live = W > 1e-250
    assert np.all(np.abs(resid[live]) <= 1e-10 * scale[live] + 1e-300), \
        float(np.max(np.abs(resid[live]) / scale[live]))
    assert math.isfinite(float(np.max(scale)))
