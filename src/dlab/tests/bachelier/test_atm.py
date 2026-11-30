"""BL-G1: Bachelier (1900) ATM results (contract §3.2; spec §3.6; ERRATA BA-05).

Goldens from ``_p8_oracle.bachelier.atm_quantities`` and in-test scipy closed forms; the time-invariance of the
ATM probabilities over T in [1/365, 30]; wiring of a and the straddle to the B1 pricer.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G1; SPEC_bachelier_1900 §3.6, §9.5; catalog BA.C06; ERRATA BA-05.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy.special import ndtr, ndtri

from dlab.bachelier.primes import AtmResult, atm_quantities
from dlab.models.bachelier import price_forward
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

FIELDS = ("sigma_T", "a", "straddle", "p_exceed_a", "p_abs_exceed_2a", "median_spread")


@pytest.mark.replication
@pytest.mark.parametrize("sigma_n, T", [(1.0, 1.0), (20.0, 0.5), (0.3, 2.0), (5.0 * math.sqrt(2 * math.pi), 30.0)])
def test_atm_quantities_match_the_oracle(sigma_n, T):
    """Exact replication (BL-G1, rtol 1e-12)."""
    r = atm_quantities(sigma_n, T)
    o = O.atm_quantities(sigma_n, T)
    for f in FIELDS:
        assert_close(getattr(r, f), o[f], rtol=1e-12, label=f)
    assert_close(r.z_75, o["z75"], rtol=1e-14)


@pytest.mark.replication
def test_atm_ratios_per_unit_sigma_T_are_the_ba05_constants():
    """a/sigma_T = 1/sqrt(2 pi); straddle 2a; P(X > a), P(|X| > 2a); alpha/(k sqrt t) = z_.75 sqrt(2 pi) (BA-05)."""
    r = atm_quantities(1.0, 1.0)
    sq = math.sqrt(2.0 * math.pi)
    assert_close(r.a, 1.0 / sq, rtol=1e-14)
    assert_close(r.a, 0.3989422804014327, rtol=1e-12)
    assert_close(r.straddle, 0.7978845608028654, rtol=1e-12)
    assert_close(r.p_exceed_a, 1.0 - ndtr(1.0 / sq), rtol=1e-14)
    assert_close(r.p_exceed_a, 0.3449678672755814, rtol=1e-12)
    assert_close(r.p_abs_exceed_2a, 2.0 * (1.0 - ndtr(2.0 / sq)), rtol=1e-14)
    assert_close(r.p_abs_exceed_2a, 0.4249374836833619, rtol=1e-12)
    assert_close(r.z_75, ndtri(0.75), rtol=1e-15)
    assert_close(r.median_spread / r.a, 1.6906950787902986, rtol=1e-12)


def test_atm_probabilities_are_time_invariant():
    """P(X > a) and P(|X| > 2a) do not depend on T over [1/365, 30] (invariance 1e-14); a grows like sqrt(T)."""
    Ts = np.geomspace(1.0 / 365.0, 30.0, 25)
    rs = [atm_quantities(12.5, T) for T in Ts]
    assert_close([r.p_exceed_a for r in rs], rs[0].p_exceed_a, rtol=1e-14)
    assert_close([r.p_abs_exceed_2a for r in rs], rs[0].p_abs_exceed_2a, rtol=1e-14)
    assert_close([r.a / math.sqrt(T) for r, T in zip(rs, Ts)], rs[0].a / math.sqrt(Ts[0]), rtol=1e-14)


def test_wiring_a_is_the_atm_bachelier_call_and_the_straddle_is_call_plus_put():
    for F, s, T in ((0.0, 1.0, 1.0), (100.0, 20.0, 0.25), (-3.0, 0.7, 4.0)):
        r = atm_quantities(s, T)
        c = price_forward(F, F, T, s, "call").price
        p = price_forward(F, F, T, s, "put").price
        assert_close(r.a, c, rtol=1e-14)
        assert_close(r.straddle, c + p, rtol=1e-14)


def test_atm_result_is_a_frozen_labelled_record_of_python_floats():
    r = atm_quantities(2.0, 0.5)
    assert isinstance(r, AtmResult)
    assert r.measure == "Q-model:bachelier"
    numeric = [f.name for f in dataclasses.fields(r) if isinstance(getattr(r, f.name), float)]
    assert set(numeric) == set(FIELDS) | {"z_75"}
    assert set(numeric) <= set(r.units)
    assert all(type(getattr(r, n)) is float for n in numeric)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.a = 1.0
    with pytest.raises(TypeError):
        r.units["a"] = "x"


def test_degenerate_sigma_T_zero_gives_zero_values_and_the_constant_probabilities():
    r = atm_quantities(0.0, 1.0)
    assert_close([r.a, r.straddle, r.median_spread, r.sigma_T], 0.0, atol=1e-300)
    assert_close(r.p_exceed_a, 0.3449678672755814, rtol=1e-12)
