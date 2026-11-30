"""A Bachelier row in an exposure book (Phase 8 contract §2.2 BA-G17; §0.3 BA9; B1, G1).

Bachelier enters books through a callable ``PricerSpec`` (no registration in ``exposure.pricing.MODELS``):
``PricerSpec(bachelier.price, model_id="bachelier", measure="Q-model:bachelier", vega_kind="normal_sigma",
vol_basis="model:bachelier:sigma_n", params={"sigma": sigma_n})``; the adapter passes the declared vol state
``sigma_n`` in the sigma slot of the frozen functional order. Checks: value = oracle; the adapter's
(numerical, callable) Greeks = oracle closed forms at finite-difference tolerance; the display unit text names
the normal_sigma vol point; aggregating its vega with a BS-IV row raises (L11), and ``on_mixed_vol="nan"``
keeps the sigma-derivatives apart.

Sources: contract §0.2 L11, §0.3 BA9, §2.2 BA-G17; Phase 3 contract L4a, L11; ERRATA HP-28 (vol bases).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.core.snapshot import MarketSnapshot
from dlab.exposure import pricing
from dlab.exposure.aggregation import exposure
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy, price_snapshot
from dlab.greeks import units
from dlab.models import bachelier
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

T_FRI = "2026-11-20T21:00:00Z"
S, K, T, R, Q, SN = 100.0, 95.0, 0.5, 0.05, 0.02, 20.0
BASIS = "model:bachelier:sigma_n"


def _spec(sigma_n=SN):
    return PricerSpec(bachelier.price, model_id="bachelier", measure="Q-model:bachelier",
                      vega_kind="normal_sigma", vol_basis=BASIS, params={"sigma": sigma_n})


def _book(with_bs=False):
    if not with_bs:
        return Book.from_arrays(position_id=["B"], instrument_id=["I-B"], underlying_id="U", quantity=[2.0],
                                as_of=T_FRI, right=["call"], strike=[K], expiry=[T], multiplier=100.0)
    return Book.from_arrays(position_id=["BS", "B"], instrument_id=["I-BS", "I-B"], underlying_id="U",
                            quantity=[1.0, 2.0], as_of=T_FRI, right=["call", "call"], strike=[100.0, K],
                            expiry=[T, T], multiplier=100.0)


def _snap():
    return MarketSnapshot(T_FRI, {"U": S}, R, div_yield={"U": Q}, implied_vol={"I-BS": 0.2})


def test_spec_labels_and_no_named_registration():
    s = _spec()
    assert (s.measure, s.vega_kind, s.vol_basis, s.model_id) == ("Q-model:bachelier", "normal_sigma", BASIS,
                                                                 "bachelier")
    assert s.vol_state == SN
    assert "bachelier" not in pricing.MODELS                    # BA9: no registration, a callable spec


def test_book_row_value_and_greeks_match_the_oracle():
    bp = price_snapshot(_book(), _snap(), policy=PricingPolicy(by_position={"B": _spec()}), greeks=True,
                        order=2)
    assert_close(bp.value[0], O.price_spot(S, K, T, R, Q, SN, "call"), rtol=1e-13, label="value")
    assert list(bp.measure) == ["Q-model:bachelier"] and list(bp.vega_kind) == ["normal_sigma"]
    assert list(bp.vol_basis) == [BASIS] and list(bp.model_id) == ["bachelier"]
    assert bp.greeks.vega_kind == "normal_sigma"
    g = O.greeks_spot(S, K, T, R, Q, SN, "call")
    # callable rows take the adapter's central-difference Greeks (pricing module docstring)
    for f in ("delta", "vega", "theta", "rho", "epsilon"):
        assert_close(getattr(bp.greeks, f)[0], g[f], rtol=1e-5, label=f)
    for f in ("gamma", "vanna", "volga"):
        assert_close(getattr(bp.greeks, f)[0], g[f], rtol=1e-3, label=f)
    assert not bp.flags["engine_error"].any()


def test_display_uses_the_normal_sigma_unit_text():
    g = bachelier.price(S, K, T, R, SN, Q, greeks=True).greeks
    disp = units.to_display(g, spot=S, quantity=2.0, multiplier=100.0)
    txt = units.display_units(vega_kind="normal_sigma")["vega"]
    assert "normal_sigma" in txt and "Bachelier normal vol in price units" in txt
    assert "normal_sigma" not in units.display_units(vega_kind="sigma")["vega"]
    assert disp.vega_kind == "normal_sigma" and disp.units["vega"] == txt
    # one vol point = 0.01 of sigma_n in price units (greeks.units)
    assert_close(disp.values["vega"], 2.0 * 100.0 * O.greeks_spot(S, K, T, R, Q, SN, "call")["vega"] * 0.01,
                 rtol=1e-12)
    ex = exposure(_book(), _snap(), policy=PricingPolicy(by_position={"B": _spec()}), order=1)
    assert ex.vega_kinds == ("normal_sigma",) and ex.vol_bases == (BASIS,)
    assert "normal_sigma" in ex.units["display:vega"] and BASIS in ex.units["display:vega"]
    assert ex.table("book").measures[0] == ("Q-model:bachelier",)


def test_aggregating_with_a_bs_row_raises_l11():
    pol = PricingPolicy(by_position={"B": _spec()})
    with pytest.raises(ValueError) as exc:
        exposure(_book(with_bs=True), _snap(), policy=pol, order=1)
    msg = str(exc.value)
    assert "bs_iv" in msg and BASIS in msg and "normal_sigma" in msg, msg


def test_on_mixed_vol_nan_keeps_the_sigma_derivatives_apart():
    pol = PricingPolicy(by_position={"B": _spec()})
    ex = exposure(_book(with_bs=True), _snap(), policy=pol, order=1, on_mixed_vol="nan")
    book, pos = ex.table("book"), ex.table("position")
    assert np.isnan(book.raw_net["vega"][0])
    assert np.all(np.isfinite(pos.raw_net["vega"]))
    assert np.isfinite(book.raw_net["delta"][0])
    assert book.measures[0] == ("Q", "Q-model:bachelier")
