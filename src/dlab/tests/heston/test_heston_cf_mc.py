"""HE-G11: Heston CF price vs variance-reduced Euler Monte Carlo (ERRATA HP-32; contract §4.2).

(a) Feller-boundary set (kappa 2, theta = v0 .04, xi .4, rho -.7), ATM call S = K = 100, T 1, r 3%:
    ``conditional_cv`` with 100k paths and 64 steps within 4 SE of the CF price, no absolute slack (the Euler
    bias is far below the SE there). The CF reference is the independent ``_p7_oracle`` GL Lewis price; the
    grid engine agrees with it (wiring of the two Q-model prices).
(b) ``slow``: Feller-violated set (kappa 1, xi .8): the Euler bias is NOT below the SE, so the weak order is
    tested instead: Brownian-coupled d_n = P_n - P_2n at n = 16, 32, 64; d_16/d_32 and d_32/d_64 in
    [1.5, 3.5], each asserted only when |d_2n| >= 5 SE(d_2n) (paired SE). MC - CF at 128 steps is reported.
The legacy ``tests/test_models_and_statarb.py::test_heston_cf_vs_full_truncation_mc`` is unchanged.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc

MKT = orc.G10_MKT
CF = orc.GOLDENS["HE-G10"].values
SETS = {name: HestonParams(**dict(zip(orc.PARAM_NAMES, p))) for name, p in orc.G10_SETS.items()}


@pytest.mark.crossval
def test_cf_vs_mc_feller_boundary_within_four_se():
    p = SETS["feller_boundary"]
    res = heston.price_mc_vr(MKT["S"], MKT["K"], MKT["T"], MKT["r"], MKT["q"], params=p,
                             estimator="conditional_cv", n_paths=100_000, n_steps=64, seed=20261122)
    cf = CF["feller_boundary"]
    grid = heston.price_grid(MKT["S"], MKT["K"], MKT["T"], MKT["r"], MKT["q"], params=p).price
    assert_close(grid, cf, atol=1e-11 * MKT["S"])
    assert abs(res.price - cf) <= 4.0 * res.stderr, (res.price, cf, res.stderr)
    assert res.diagnostics["feller_satisfied"] is True


@pytest.mark.slow
@pytest.mark.crossval
def test_weak_order_of_the_euler_bias_feller_violated():
    p = SETS["feller_violated"]
    d, se = {}, {}
    for n in (16, 32, 64):
        res = heston.price_mc_vr(MKT["S"], MKT["K"], MKT["T"], MKT["r"], MKT["q"], params=p,
                                 estimator="conditional_cv", n_paths=100_000, n_steps=n, step_bias=True,
                                 seed=5)
        sb = res.diagnostics["step_bias"]
        assert res.diagnostics["step_bias_coupling"] == "coupled"
        d[n], se[n] = sb["d"], sb["se_d"]
    asserted = 0
    for n in (16, 32):
        if abs(d[2 * n]) >= 5.0 * se[2 * n]:
            ratio = d[n] / d[2 * n]
            assert 1.5 <= ratio <= 3.5, (n, d, se)
            asserted += 1
    assert asserted >= 1, (d, se)
    # documentation: MC - CF at 128 steps (HP-32: about +0.033)
    r128 = heston.price_mc_vr(MKT["S"], MKT["K"], MKT["T"], MKT["r"], MKT["q"], params=p,
                              estimator="conditional_cv", n_paths=100_000, n_steps=128, seed=5)
    assert r128.price - CF["feller_violated"] > 0.0
