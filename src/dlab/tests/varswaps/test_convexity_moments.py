"""Moments of the CIR integrated variance: ``integrated_variance_moments`` (contract §10.1, VC-G3).

Goldens: the ``_p7_oracle.varswap`` closed forms (rtol 1e-12), its single quadrature and genuine double
integral of Cov(v_s, v_t), its complex-step -d ln L/ds at 0 and its Cauchy cumulants (rtol 1e-9); the
ERRATA HP-03 v0 = theta form written in the test; the small-kappa T limits xi^2 v0 T^3 / 3 (v0 part).

Sources: Phase 7 interface contract §10.1, §10.2 VC-G3, §0.5 (labels, dataclasses); ERRATA HP-03.
"""
from __future__ import annotations

import dataclasses
import math

import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import varswap as O
from dlab.varswaps import convexity as C

BASE = dict(kappa=2.0, theta=0.04, v0=0.04, T=1.0)
GRID = [
    dict(BASE, xi=0.4),
    dict(BASE, xi=0.4, v0=0.09),
    dict(BASE, xi=1.2, T=0.25),
    dict(kappa=1.0, theta=0.04, xi=0.8, v0=0.09, T=0.25),
    dict(kappa=5.0, theta=0.02, xi=0.3, v0=0.0, T=2.0),
    dict(kappa=0.3, theta=0.05, xi=0.6, v0=0.02, T=0.5),     # kappa T = 0.15: the series branch
]


@pytest.mark.parametrize("cell", GRID)
def test_closed_forms_match_the_oracle(cell):
    mo = C.integrated_variance_moments(**cell)
    ref = O.moments(**cell)
    for f in ("mean_int_v", "var_int_v", "e_x", "var_x"):
        assert_close(getattr(mo, f), ref[f], rtol=1e-12, atol=1e-300, label=f)


def test_vc_g3_values():
    g = O.recompute_golden("VC-G3")
    assert_close(C.integrated_variance_moments(xi=0.4, **BASE).var_int_v, g["var_int_v_xi0.4_v0_theta"],
                 rtol=1e-12)
    assert_close(C.integrated_variance_moments(**dict(BASE, xi=0.4, v0=0.09)).var_int_v,
                 g["var_int_v_xi0.4_v0_0.09"], rtol=1e-12)
    assert_close(C.integrated_variance_moments(xi=0.4, **BASE).mean_int_v, g["mean_int_v"], rtol=1e-12)


@pytest.mark.parametrize("xi", [0.1, 0.4, 1.2])
@pytest.mark.parametrize("kappa,T", [(2.0, 1.0), (1.0, 0.25), (4.0, 3.0)])
def test_hp03_form_at_v0_equal_theta(xi, kappa, T):
    theta = 0.04
    e1, e2 = math.exp(-kappa * T), math.exp(-2 * kappa * T)
    hp03 = xi**2 * theta / kappa**2 * (T - 2 * (1 - e1) / kappa + (1 - e2) / (2 * kappa))
    got = C.integrated_variance_moments(kappa=kappa, theta=theta, xi=xi, v0=theta, T=T).var_int_v
    assert_close(got, hp03, rtol=1e-12)


@pytest.mark.parametrize("cell", GRID[:4])
def test_closed_form_equals_the_double_integral_and_the_laplace_derivative(cell):
    mo = C.integrated_variance_moments(**cell)
    assert_close(mo.var_int_v, O.int_var_var_dblquad(**cell), rtol=1e-9)
    assert_close(mo.var_int_v, O.int_var_var_quad(**cell), rtol=1e-9)
    assert_close(mo.mean_int_v, O.mean_from_laplace(**cell), rtol=1e-9)
    k = O.cir_cumulants(**cell)
    assert_close(mo.mean_int_v, k[1], rtol=1e-9)
    assert_close(mo.var_int_v, k[2], rtol=1e-9)


@pytest.mark.parametrize("kappa", [1e-3, 1e-2, 0.05])
def test_small_kappa_t_has_no_cancellation(kappa):
    cell = dict(kappa=kappa, theta=0.04, xi=0.5, v0=0.06, T=1.0)
    mo = C.integrated_variance_moments(**cell)
    assert_close(mo.var_int_v, O.int_var_var_quad(**cell), rtol=1e-9)


def test_kappa_to_zero_limit():
    """kappa T -> 0: Var int v -> xi^2 v0 T^3 / 3 (v drifts like a martingale with Var v_s = xi^2 v0 s)
    and E int v -> v0 T; the theta part is O(kappa)."""
    xi, v0, T = 0.5, 0.06, 2.0
    mo = C.integrated_variance_moments(kappa=1e-9, theta=0.04, xi=xi, v0=v0, T=T)
    assert_close(mo.var_int_v, xi**2 * v0 * T**3 / 3.0, rtol=1e-7)
    assert_close(mo.mean_int_v, v0 * T, rtol=1e-8)


def test_xi_zero_has_zero_variance():
    mo = C.integrated_variance_moments(kappa=2.0, theta=0.04, xi=0.0, v0=0.09, T=1.0)
    assert mo.var_int_v == 0.0 and mo.var_x == 0.0


def test_result_type_fields_labels_and_units():
    mo = C.integrated_variance_moments(xi=0.4, **dict(BASE, T=0.5))
    assert_close(mo.e_x, mo.mean_int_v / 0.5, rtol=1e-15)
    assert_close(mo.var_x, mo.var_int_v / 0.25, rtol=1e-15)
    for f in ("mean_int_v", "var_int_v", "e_x", "var_x"):
        assert type(getattr(mo, f)) is float
        assert f in mo.units
    assert mo.measure == "Q-model:heston"
    with pytest.raises(dataclasses.FrozenInstanceError):
        mo.e_x = 1.0                                     # type: ignore[misc]
    with pytest.raises(TypeError):
        mo.units["e_x"] = "x"                            # type: ignore[index]
    other = C.integrated_variance_moments(xi=0.4, **dict(BASE, T=0.5))
    assert mo != other                                   # eq=False: identity comparison
