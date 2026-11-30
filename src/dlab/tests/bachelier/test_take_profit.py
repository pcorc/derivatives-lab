"""BL-G9: Bachelier's take-profit strategy (contract §3.2; spec §3.9; ERRATA BA-03, BA-15, BA-21).

E+/a 0.69756013 (c = a), 0.94115737 (2a), 0.27148811 (0.3a), 0.99998123 (5a); the paper's printed erf form, an
in-test quadrature of the library's absorbed density and the optional-stopping identity agree with the closed form
to rounding; the joint / conditional probabilities 0.02253 / 0.07267 (a), 0.13033 / 0.22664 (2a) (BA-15); the
limits c -> infinity (a) and c -> 0 (0). Goldens from ``_p8_oracle.bachelier.take_profit`` and in-test scipy.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G9; SPEC_bachelier_1900 §3.9, §6.6, §9.5; catalog BA.C11;
ERRATA BA-03, BA-15, BA-21.
"""
from __future__ import annotations

import math

import pytest
from scipy import integrate

from dlab.bachelier.first_passage import absorbed_density, touch_prob
from dlab.bachelier.strategies import TakeProfitResult, take_profit
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

SQ2PI = math.sqrt(2.0 * math.pi)
A = 1.0 / SQ2PI


@pytest.mark.replication
def test_effective_expectation_reproduces_bl_g9():
    """Exact replication: forms 1e-12 against the oracle, targets 1e-7 against the printed digits."""
    targets = {1.0: (0.69756013, 0.02253, 0.07267), 2.0: (0.94115737, 0.13033, 0.22664), 0.3: (0.27148811,),
               5.0: (0.99998123,)}
    g = O.recompute("BL-G9")
    for cr, row in g.items():
        r = take_profit(cr * A, 1.0, 1.0)
        o = O.take_profit(cr * A, 1.0)
        assert_close(r.e_plus_over_a, row["e_plus_over_a"], rtol=1e-12)
        assert_close([r.p_joint_no_touch_profit, r.p_conditional], [row["joint"], row["conditional"]], rtol=1e-12)
        assert_close(r.e_plus, o["e_plus"], rtol=1e-12)
        assert_close(r.p_touch, o["p_touch"], rtol=1e-14)
        t = targets[cr]
        assert_close(r.e_plus_over_a, t[0], atol=1e-7)
        if len(t) > 1:
            assert_close([r.p_joint_no_touch_profit, r.p_conditional], t[1:], atol=5e-6)


@pytest.mark.parametrize("c_over_a", [0.3, 1.0, 2.0, 5.0])
def test_printed_form_quadrature_and_optional_stopping_agree_with_the_closed_form(c_over_a):
    """BA-03: printed - closed and the optional-stopping sum vanish to rounding (<= 2e-15 a); quadrature of the
    library absorbed density agrees to its own accuracy (1e-14 a)."""
    s, T = 20.0, 0.5
    sT = s * math.sqrt(T)
    a = sT / SQ2PI
    c = c_over_a * a
    r = take_profit(c, s, T)
    assert_close(r.e_plus_printed, r.e_plus, atol=2e-15 * a)
    pab = lambda x: x * absorbed_density(x, c, s, T)  # noqa: E731
    inner = integrate.quad(pab, 0.0, c, epsabs=1e-15 * a, epsrel=1e-13, limit=400)[0]
    left = integrate.quad(pab, -40.0 * sT, 0.0, epsabs=1e-15 * a, epsrel=1e-13, limit=400)[0]
    assert_close(c * touch_prob(c, s, T) + inner, r.e_plus, atol=1e-14 * a)          # quadrature accuracy
    assert_close(inner, r.no_resale_profit, atol=1e-14 * a)
    assert_close(left, r.loss_part, atol=1e-14 * a)
    assert_close(r.resale + r.no_resale_profit + r.loss_part, 0.0, atol=2e-15 * a)
    joint = integrate.quad(lambda x: absorbed_density(x, c, s, T), 0.0, c, epsabs=1e-15, epsrel=1e-13)[0]
    assert_close(r.p_joint_no_touch_profit, joint, atol=1e-14)
    loss_p = integrate.quad(lambda x: absorbed_density(x, c, s, T), -40.0 * sT, 0.0, epsabs=1e-15, epsrel=1e-13)[0]
    assert_close(r.p_no_touch_loss, loss_p, atol=1e-14)
    assert_close(r.conditional_loss, left / loss_p, rtol=1e-12)
    assert_close(r.p_no_touch, 1.0 - r.p_touch, atol=1e-15)
    assert_close(r.p_conditional, r.p_joint_no_touch_profit / r.p_no_touch, rtol=1e-15)


def test_limits_c_to_infinity_and_to_zero():
    a = A
    assert_close(take_profit(50.0, 1.0, 1.0).e_plus, a, rtol=1e-12)
    small = take_profit(1e-8 * a, 1.0, 1.0)
    assert 0.0 < small.e_plus <= 1.01e-8 * a
    es = [take_profit(k * a, 1.0, 1.0).e_plus for k in (0.01, 0.1, 0.5, 1.0, 2.0, 4.0, 8.0)]
    assert all(x < y for x, y in zip(es, es[1:])) and es[-1] < a


def test_result_record_labels_and_tags():
    r = take_profit(A, 1.0, 1.0)
    assert isinstance(r, TakeProfitResult) and r.measure == "Q-model:bachelier"
    assert "as printed" in r.tags["e_plus_printed"]
    assert "joint" in r.tags["p_joint_no_touch_profit"] and "BA-15" in r.tags["p_joint_no_touch_profit"]
    numeric = [k for k, v in vars(r).items() if isinstance(v, float)]
    assert set(numeric) <= set(r.units)
    assert all(type(v) is float for k, v in vars(r).items() if k in numeric)
    with pytest.raises(TypeError):
        r.tags["e_plus"] = "x"
