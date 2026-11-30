"""Input policy of the Bachelier core (Phase 8 contract §2.2 BA-G21; builder B1, gate G1a).

R1 shapes, D-inf (+/-inf raises naming the argument), bools refused, None / non-numeric refused, K <= 0 without
``allow_nonpositive_strike`` raises in spot space, negative T / sigma_n raise naming them, flags must be bools.

Sources: contract §0.1 R1, §0.2 D-inf, §0.3 BA2, §2.1; docs/conventions.md §5.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import bachelier
from dlab.vol.implied import implied_normal_vol

_FWD = {"F": 1.0, "K": 0.9, "T": 1.0, "sigma_n": 0.2}
_SPOT = {"S": 100.0, "K": 95.0, "T": 0.5, "r": 0.05, "sigma_n": 20.0, "q": 0.02}
_IV = {"price": 0.1, "F": 0.0, "K": 0.0, "T": 1.0, "discount_factor": 1.0}


def _fwd(**kw):
    a = {**_FWD, **kw}
    return bachelier.price_forward(a["F"], a["K"], a["T"], a["sigma_n"], **{k: v for k, v in kw.items()
                                                                           if k not in _FWD})


def _spot(**kw):
    a = {**_SPOT, **kw}
    extra = {k: v for k, v in kw.items() if k not in _SPOT}
    return bachelier.price(a["S"], a["K"], a["T"], a["r"], a["sigma_n"], a["q"], **extra)


def _iv(**kw):
    a = {**_IV, **kw}
    return implied_normal_vol(a["price"], a["F"], a["K"], a["T"], discount_factor=a["discount_factor"])


@pytest.mark.parametrize("name", list(_FWD))
@pytest.mark.parametrize("bad", [np.inf, -np.inf, [1.0, np.inf]])
def test_forward_d_inf_names_the_argument(name, bad):
    with pytest.raises(ValueError, match=name):
        _fwd(**{name: bad})


@pytest.mark.parametrize("name", list(_SPOT))
def test_spot_d_inf_names_the_argument(name):
    with pytest.raises(ValueError, match=name):
        _spot(**{name: np.inf})


@pytest.mark.parametrize("name", list(_IV))
def test_iv_d_inf_names_the_argument(name):
    with pytest.raises(ValueError, match=name):
        _iv(**{name: -np.inf})


@pytest.mark.parametrize("bad", [True, np.bool_(False), [1.0, True], np.array([True, False]), None, "1.0",
                                 [1.0, None], 1j])
def test_bools_none_and_non_numeric_are_refused(bad):
    for name in _FWD:
        with pytest.raises(ValueError, match=name):
            _fwd(**{name: bad})
    for name in ("S", "r", "q"):
        with pytest.raises(ValueError, match=name):
            _spot(**{name: bad})
    for name in _IV:
        with pytest.raises(ValueError, match=name):
            _iv(**{name: bad})


def test_negative_T_and_sigma_n_raise_naming_them():
    with pytest.raises(ValueError, match="T must be >= 0"):
        _fwd(T=-1e-9)
    with pytest.raises(ValueError, match="sigma_n must be >= 0"):
        _fwd(sigma_n=np.array([0.1, -0.2]))
    with pytest.raises(ValueError, match="T must be >= 0"):
        _spot(T=-0.5)
    with pytest.raises(ValueError, match="sigma_n must be >= 0"):
        _spot(sigma_n=-1.0)
    with pytest.raises(ValueError, match="T must be >= 0"):
        _iv(T=-1.0)
    with pytest.raises(ValueError, match="discount_factor must be > 0"):
        _iv(discount_factor=0.0)


def test_nonpositive_strike_needs_the_flag_in_spot_space_only():
    for K in (0.0, -1.0, [1.0, 0.0]):
        with pytest.raises(ValueError, match="K must be > 0"):
            _spot(K=K)
        _spot(K=K, allow_nonpositive_strike=True)
    _fwd(K=-3.0)                                            # forward space: any finite real
    with pytest.raises(ValueError, match="allow_nonpositive_strike"):
        _spot(allow_nonpositive_strike=1)


def test_nan_strike_is_not_refused_by_the_strike_rule():
    res = _spot(K=np.array([np.nan, 95.0]))
    assert np.isnan(res.price[0]) and np.isfinite(res.price[1])


@pytest.mark.parametrize("flags", [{"greeks": 1}, {"greeks": "yes"}, {"higher_order": 1, "greeks": True},
                                   {"higher_order": True}])
def test_flags_must_be_bools_and_higher_order_needs_greeks(flags):
    with pytest.raises(ValueError):
        _fwd(**flags)
    with pytest.raises(ValueError):
        _spot(**flags)


@pytest.mark.parametrize("right", ["Call", "", None, 1, ["call", "straddle"]])
def test_unknown_right_raises(right):
    with pytest.raises(ValueError, match="right"):
        _fwd(right=right)
    with pytest.raises(ValueError, match="right"):
        _spot(right=right)
    with pytest.raises(ValueError, match="right"):
        implied_normal_vol(0.1, 0.0, 0.0, 1.0, right)


def test_r1_scalar_types_and_one_element_arrays():
    for res in (_fwd(greeks=True, higher_order=True), _spot(greeks=True, higher_order=True)):
        assert isinstance(res.price, float)
        g = res.greeks
        for name in ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga"):
            assert isinstance(getattr(g, name), float), name
        assert all(isinstance(v, float) for v in g.extras.values())
        assert isinstance(res.diagnostics["codes"], str)
    for res in (_fwd(F=[1.0], greeks=True), _spot(S=np.array([100.0]), greeks=True)):
        assert res.price.shape == (1,) and res.greeks.theta.shape == (1,)
        assert all(v.shape == (1,) for v in res.greeks.extras.values())
    assert isinstance(_iv(), float) and _iv(price=[0.1]).shape == (1,)


def test_broadcast_shape_mismatch_raises():
    with pytest.raises(ValueError):
        _fwd(F=np.ones(3), K=np.ones(2))
