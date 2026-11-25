"""Coupon bonds are refused (Phase 5 contract decision C4; catalog BS.C12; SPEC_black_scholes_1973 v2 §3.7,
§7 Confirmed 6).

Black-Scholes (1973) p. 651: with coupon bonds the equity is a compound option and formula (13) cannot be
used even as an approximation (the variance of an option's return is not constant). ``coupons=None`` or an
empty container is a pure-discount bond; anything else raises ``CompoundOptionError`` (a ValueError
subclass) whose message cites the compound-option argument and Merton (1974) / Geske (1979) as out of
scope, and whose ``.coupons`` is the object given.

Sources: catalog BS.C12; SPEC_black_scholes_1973 v1 §3.5, v2 §3.7, §7; Phase 5 interface contract §0.3 C4,
§9.1, §9.3.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.structural.bs1973 import CompoundOptionError, structural_value
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

ARGS = (100.0, 80.0, 5.0, 0.05, 0.25)


def test_error_type_is_a_value_error():
    assert issubclass(CompoundOptionError, ValueError)


@pytest.mark.parametrize("coupons", [[(1.0, 2.0)], np.array([5.0]), 0.05, 0.0, (2.5,),
                                     {"rate": 0.05}, "semiannual"],
                         ids=["schedule", "array", "rate", "zero-rate", "tuple", "mapping", "text"])
def test_any_coupon_specification_is_refused(coupons):
    with pytest.raises(CompoundOptionError, match="(?i)compound option") as info:
        structural_value(*ARGS, coupons=coupons)
    err = info.value
    assert isinstance(err, ValueError)
    assert err.coupons is coupons
    text = str(err)
    assert "Merton (1974)" in text and "Geske (1979)" in text


def test_refusal_comes_before_any_pricing_or_validation():
    with pytest.raises(CompoundOptionError):
        structural_value(-1.0, 80.0, 5.0, 0.05, 0.25, coupons=[(1.0, 2.0)])


@pytest.mark.parametrize("coupons", [None, (), [], np.array([])], ids=["None", "tuple", "list", "array"])
def test_none_or_empty_is_a_pure_discount_bond(coupons):
    res = structural_value(*ARGS, coupons=coupons)
    ref = O.structural(*ARGS)
    for f in ("equity", "debt", "default_discount", "credit_spread"):
        assert_close(getattr(res, f), ref[f], rtol=1e-12, label=f)


def test_coupons_is_keyword_only():
    with pytest.raises(TypeError):
        structural_value(*ARGS, [(1.0, 2.0)])
