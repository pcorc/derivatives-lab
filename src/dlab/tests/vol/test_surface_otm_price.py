"""``dlab.vol.surface.VolSurface.otm_price``: the OTM-price callable for the log-contract quadrature
(Phase 7 contract §2.2 row "OTM price (TR-P5-06)"; SF11).

Goldens: sigma^2 of a flat smile (closed form), the oracle's Black-76 OTM prices
(``_p7_oracle.surface.otm_black76``) and its independent adaptive-quad log contract
(``log_contract_variance_quad``). ``measures.log_contract_variance`` is a Phase 5 API (the consumer).

Sources: SPEC_variance_swaps §3.3, §6.3; contract SF11, §3.1 of the Phase 5 contract (TR-P5-06 deferral);
ERRATA VS-02, VS-18.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data.synthetic import bs_chain
from dlab.measures import log_contract_variance
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import surface as O
from dlab.vol.surface import FLAT_WING_LABEL, OTMPrice, build_surface

S, R, Q, SIG, TAU = 100.0, 0.03, 0.01, 0.2, 0.5


def _flat_chain():
    """Flat sigma .2, tau .5, 41 strikes over +-4 sd: K = F e^{x sigma sqrt(tau)}, x in [-4, 4]."""
    F = S * math.exp((R - Q) * TAU)
    K = F * np.exp(np.linspace(-4.0, 4.0, 41) * SIG * math.sqrt(TAU))
    return bs_chain(S, R, Q, SIG, [TAU], K, rel_spread=0.02)


@pytest.fixture(scope="module")
def flat():
    return build_surface(_flat_chain(), extrapolation="flat")


def test_otm_price_log_contract_variance_equals_sigma_squared(flat):
    """TR-P5-06: log_contract_variance(surface.otm_price(.5), F, T .5, DF, "Q-model:flat_wing") =
    sigma^2 (rtol 1e-9); the oracle's own quadrature of the same callable agrees."""
    otm = flat.otm_price(TAU)
    assert isinstance(otm, OTMPrice)
    res = log_contract_variance(otm, F=otm.F, T=TAU, DF=otm.DF, measure=otm.measure)
    assert_close(res.variance, SIG * SIG, rtol=1e-9)
    assert res.measure == FLAT_WING_LABEL
    assert_close(O.log_contract_variance_quad(otm, otm.F, TAU, otm.DF), SIG * SIG, rtol=1e-9)


def test_otm_price_attributes_and_prices_equal_the_oracle(flat):
    otm = flat.otm_price(TAU)
    s = flat.slice_at(TAU)
    assert otm.measure == FLAT_WING_LABEL
    assert_close(otm.tau, TAU, rtol=1e-15)
    assert_close(otm.F, s.F, rtol=1e-15)
    assert_close(otm.DF, s.DF, rtol=1e-15)
    assert_close(otm.F, S * math.exp((R - Q) * TAU), rtol=1e-12)
    K = otm.F * np.array([0.05, 0.5, 0.9, 1.0, 1.1, 2.0, 10.0])     # inside and both flat wings
    expect = O.otm_black76(K, otm.F, TAU, otm.DF, lambda k: np.full(np.shape(k), SIG))
    assert_close(otm(K), expect, rtol=1e-10, atol=1e-14)


def test_otm_price_r1_and_input_policy(flat):
    otm = flat.otm_price(TAU)
    assert isinstance(otm(100.0), float)
    assert otm(np.array([100.0])).shape == (1,)
    assert otm(np.full((2, 3), 100.0)).shape == (2, 3)
    assert math.isnan(otm(np.array([np.nan, 100.0]))[0])
    with pytest.raises(ValueError, match="K"):
        otm(np.inf)
    with pytest.raises(ValueError, match="K"):
        otm(0.0)
    with pytest.raises((AttributeError, TypeError)):
        otm.F = 1.0


def test_otm_price_requires_flat_extrapolation_and_an_exact_slice(flat):
    with pytest.raises(ValueError, match="extrapolation"):
        build_surface(_flat_chain()).otm_price(TAU)
    with pytest.raises(ValueError, match="tau"):
        flat.otm_price(0.4)
