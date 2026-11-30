"""Deep out-of-the-money tail and the ``price_underflow`` code (Phase 8 contract §2.2 BA-G7; B1, gate G1a).

The reference is ``_p8_oracle.bachelier.price_quad`` (the payoff integrated against the density with phi(d)
factored out, independent of the Mills-ratio identity) and ``underflow_d`` (the d where phi(d) = 1e-300).

Sources: SPEC_bachelier_1900 §3.3, §6.1; ERRATA BA-12; contract §0.3 BA4, §2.2.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import bachelier
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

_D = np.concatenate([np.linspace(-37.0, -8.0, 59), [-36.5, -25.3, -11.1]])


@pytest.mark.parametrize("sigma_T", [1.0, 0.013, 250.0])
def test_ba_g7_otm_tail_relative_accuracy_against_quadrature(sigma_T):
    for right, sign in (("call", 1.0), ("put", -1.0)):
        F = sign * _D * sigma_T            # K = 0, d_w = w (F - K)/sigma_T = _D
        got = bachelier.price_forward(F, 0.0, 1.0, sigma_T, right).price
        ref = np.array([O.price_quad(float(f), 0.0, 1.0, sigma_T, right) for f in F])
        assert_close(got, ref, rtol=1e-12, label=f"{right} sigma_T {sigma_T}")


def test_ba_g7_naive_form_loses_eps_d_squared_but_ours_does_not():
    # BA-12 evidence: the naive form's relative error grows ~eps d^2; the erfcx / continued-fraction form stays
    d = -30.0
    got = bachelier.price_forward(d, 0.0, 1.0, 1.0).price
    ref = O.price_quad(d, 0.0, 1.0, 1.0)
    assert abs(got - ref) / ref <= 1e-13


def test_ba_g7_underflow_code_exactly_where_phi_is_below_the_floor():
    dz = O.underflow_d()
    near = np.array([dz + 1e-3, dz + 1e-9, dz - 1e-9, dz - 1e-3, -38.5, -40.0, -37.0, -36.0])
    res = bachelier.price_forward(near, 0.0, 1.0, 1.0)
    phi = O.phi(near)
    expected = np.where(phi < O.PHI_FLOOR, "price_underflow", "ok")
    assert list(res.diagnostics["codes"]) == list(expected)
    assert list(expected[:4]) == ["ok", "ok", "price_underflow", "price_underflow"]
    under = phi < O.PHI_FLOOR
    assert np.all(np.abs(res.price[under]) < 1e-300) and np.all(res.price[under] >= 0.0)
    assert res.diagnostics["n_underflow"] == int(under.sum())
    # d = -38.5: phi is subnormal; the price is 0.0 or subnormal, never a plausible number
    assert res.price[4] < 1e-300
    # just above the threshold the price is still relative-accurate against the quadrature
    assert_close(res.price[0], O.price_quad(float(near[0]), 0.0, 1.0, 1.0), rtol=1e-12)


def test_underflow_applies_to_the_otm_put_and_never_to_the_itm_side():
    sT = 3.0
    res = bachelier.price_forward(np.array([40.0, -40.0]) * sT, 0.0, 1.0, sT, "put")
    assert list(res.diagnostics["codes"]) == ["price_underflow", "ok"]
    assert_close(res.price[1], 40.0 * sT, rtol=1e-15)
    call = bachelier.price_forward(40.0 * sT, 0.0, 1.0, sT, "call")
    assert call.diagnostics["codes"] == "ok"
    assert_close(call.price, 40.0 * sT, rtol=1e-15)


def test_tail_is_monotone_and_positive_down_to_the_floor():
    d = np.linspace(-37.1, -1.0, 400)
    c = bachelier.price_forward(d, 0.0, 1.0, 1.0).price
    assert np.all(c > 0.0) and np.all(np.diff(c) > 0.0)
    assert math.isclose(float(O.phi(O.underflow_d())), O.PHI_FLOOR, rel_tol=1e-12)
