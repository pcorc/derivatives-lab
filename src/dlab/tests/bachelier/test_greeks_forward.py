"""Forward-space Bachelier Greeks (Phase 8 contract §2.2 BA-G8, BA-G9; builder B1, gate G1a).

Goldens: ``_p8_oracle.bachelier.greeks_forward`` (closed forms) and ``fd_greeks_forward`` (central differences
of the oracle's own price, steps 1e-4 x scale), never the code under test.

Sources: SPEC_bachelier_1900 §3.5, §6.1, §9.2; catalog BA.C02, BA.C03; ERRATA BA-27; contract §0.3 BA6, §2.1.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from dlab.core.result import HIGHER_ORDER
from dlab.models import bachelier
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

_FIRST = ("delta", "gamma", "vega", "theta")


def _greeks(F, K, T, s, right="call", higher=True):
    return bachelier.price_forward(F, K, T, s, right, greeks=True, higher_order=higher).greeks


@pytest.mark.parametrize("right", ["call", "put"])
def test_ba_g8_closed_form_and_finite_differences(right):
    g = _greeks(0.3, 0.1, 2.0, 0.5, right)
    ref = O.greeks_forward(0.3, 0.1, 2.0, 0.5, right)
    for name in _FIRST + ("vanna", "volga"):
        assert_close(getattr(g, name), ref[name], rtol=1e-13, label=name)
    assert_close(g.extras["dual_delta"], ref["dual_delta"], rtol=1e-13)
    assert g.rho == 0.0 and g.epsilon == 0.0 and isinstance(g.rho, float)
    assert g.vega_kind == "normal_sigma"
    fd = O.fd_greeks_forward(0.3, 0.1, 2.0, 0.5, right)
    for name in ("delta", "vega", "theta", "dual_delta"):
        got = g.extras["dual_delta"] if name == "dual_delta" else getattr(g, name)
        assert_close(got, fd[name], rtol=1e-7, label=f"FD {name}")
    for name in ("gamma", "vanna", "volga"):
        assert_close(getattr(g, name), fd[name], rtol=1e-5, label=f"FD {name}")


def test_ba_g8_printed_call_digits():
    g = _greeks(0.3, 0.1, 2.0, 0.5)
    printed = {"delta": 0.6113512946052392, "gamma": 0.5420673935524315, "vega": 0.5420673935524316,
               "theta": -0.06775842419405394}
    for name, val in printed.items():
        assert_close(getattr(g, name), val, rtol=1e-13, label=name)
    assert_close(bachelier.price_forward(0.3, 0.1, 2.0, 0.5).price, 0.3933039556972636, rtol=1e-13)


_CELLS = list(itertools.product((-1.0, 0.0, 2.5), (-2.0, -0.4, 0.0, 0.9, 3.0), (0.02, 1.0, 6.0), (0.05, 0.8, 4.0),
                                ("call", "put")))


def test_closed_forms_on_a_lattice():
    F, d, T, s, r = (np.array(c) for c in zip(*_CELLS))
    K = F - d * s * np.sqrt(T)
    g = _greeks(F, K, T, s, r)
    for i, cell in enumerate(zip(F, K, T, s, r)):
        ref = O.greeks_forward(*(float(v) for v in cell[:4]), str(cell[4]))
        for name in _FIRST + ("vanna", "volga"):
            assert_close(getattr(g, name)[i], ref[name], rtol=1e-13, atol=1e-300, label=f"{name} {cell}")
        assert_close(g.extras["dual_delta"][i], ref["dual_delta"], rtol=1e-13, atol=1e-300)
    assert np.all(g.rho == 0.0) and np.all(g.epsilon == 0.0)


def test_ba_g9_identities():
    F = np.linspace(-2.0, 2.0, 17)
    c = _greeks(F, 0.3, 0.7, 1.1, "call")
    p = _greeks(F, 0.3, 0.7, 1.1, "put")
    assert_close(c.delta - p.delta, 1.0, rtol=1e-12)
    assert_close(p.theta, c.theta, rtol=1e-12)
    assert_close(p.gamma, c.gamma, rtol=1e-12)
    assert_close(p.vega, c.vega, rtol=1e-12)
    # BA-27: in forward space d2C/dK2 = Gamma (FD on the oracle price)
    for Fi, gi in zip(F, c.gamma):
        fd = O.fd_greeks_forward(float(Fi), 0.3, 0.7, 1.1)
        assert_close(gi, fd["dual_gamma"], rtol=1e-5)
    assert_close(c.extras["dual_delta"], -c.delta, rtol=1e-15)


def test_higher_order_fields():
    g = _greeks(0.3, 0.1, 2.0, 0.5, higher=False)
    assert g.vanna is None and g.volga is None
    g = _greeks(0.3, 0.1, 2.0, 0.5)
    for name in HIGHER_ORDER:
        if name not in ("vanna", "volga"):
            assert getattr(g, name) is None, name
    assert set(g.extras) == {"dual_delta"}


def test_vanna_volga_vanish_where_phi_underflows_and_stay_finite():
    g = _greeks(np.array([0.0, 0.0]), np.array([60.0, -60.0]), 1.0, 1.0)
    for name in ("vanna", "volga", "gamma", "vega", "theta"):
        assert np.all(np.isfinite(getattr(g, name))) and np.all(getattr(g, name) == 0.0), name
