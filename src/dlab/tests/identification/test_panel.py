"""AttributionPanel: the long-format observation schema of the Track A lab (contract §7.1, ID2, ID8; spec §5.4).

Checks: construction from aligned arrays (scalars broadcast for underlying / price_type / r / b), read-only storage,
datetime64[ns] UTC timestamps, the default observed labels ("traded" for S, V, iv, bid, ask), validation of a
supplied label map field by field, the survivorship note, the trading-clock coordinate pair and the units map.

Sources: Phase 8 interface contract §0.3 ID2, ID8, §0.5 (point-in-time rule 5), §7.1, §7.2 (ID-G10).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.panel import PRICE_TYPES, SURVIVORSHIP_NOTE, AttributionPanel


def _base(**over):
    ts = np.array(["2026-03-02T14:30", "2026-03-02T14:30", "2026-03-03T14:30", "2026-03-03T14:30"],
                  dtype="datetime64[ns]")
    kw = dict(ts=ts, underlying="SPX", contract_id=["A", "B", "A", "B"], cp=[1, -1, 1, -1],
              K=[100.0, 95.0, 100.0, 95.0], expiry=np.full(4, np.datetime64("2026-04-17T21:00", "ns")),
              S=[100.0, 100.0, 101.0, 101.0], V=[3.0, 1.5, 3.4, 1.2], price_type="mid", iv=[0.2, 0.22, 0.21, 0.23],
              r=0.03, b=0.01)
    kw.update(over)
    return kw


def test_from_arrays_builds_a_read_only_panel_with_broadcast_scalars():
    p = AttributionPanel.from_arrays(**_base())
    assert p.n_rows == 4
    assert p.ts.dtype == np.dtype("datetime64[ns]") and p.expiry.dtype == np.dtype("datetime64[ns]")
    assert list(p.underlying) == ["SPX"] * 4 and list(p.price_type) == ["mid"] * 4
    assert p.cp.dtype == np.int8 and list(p.cp) == [1, -1, 1, -1]
    for name in ("ts", "underlying", "contract_id", "cp", "K", "expiry", "S", "V", "price_type", "iv", "r", "b"):
        arr = getattr(p, name)
        assert isinstance(arr, np.ndarray) and not arr.flags.writeable, name
    np.testing.assert_array_equal(p.r, np.full(4, 0.03))
    np.testing.assert_array_equal(p.b, np.full(4, 0.01))
    assert p.bid is None and p.ask is None and p.trading_time is None and p.trading_tau is None
    assert p.tz == "UTC"


def test_default_labels_are_traded_for_every_observed_field():
    p = AttributionPanel.from_arrays(**_base())
    assert dict(p.measures) == {"S": ("traded",), "V": ("traded",), "iv": ("traded",)}
    q = AttributionPanel.from_arrays(**_base(bid=[2.9, 1.4, 3.3, 1.1], ask=[3.1, 1.6, 3.5, 1.3]))
    assert dict(q.measures) == {f: ("traded",) for f in ("S", "V", "iv", "bid", "ask")}
    assert q.bid.flags.writeable is False


def test_supplied_label_map_is_validated_field_by_field():
    p = AttributionPanel.from_arrays(**_base(measures={"S": "P", "V": ("Q",), "iv": ["Q"]}))
    assert dict(p.measures) == {"S": ("P",), "V": ("Q",), "iv": ("Q",)}
    with pytest.raises(ValueError, match="measures"):
        AttributionPanel.from_arrays(**_base(measures={"S": "P", "V": "Q"}))            # iv missing
    with pytest.raises(ValueError, match="measures key 'bid'"):
        AttributionPanel.from_arrays(**_base(measures={"S": "P", "V": "Q", "iv": "Q", "bid": "Q"}))
    with pytest.raises(ValueError, match="measure"):
        AttributionPanel.from_arrays(**_base(measures={"S": "P", "V": "Q", "iv": "risk-neutral"}))


def test_diagnostics_carry_the_survivorship_note_and_units_cover_the_fields():
    p = AttributionPanel.from_arrays(**_base())
    assert p.diagnostics["survivorship"] == SURVIVORSHIP_NOTE
    assert p.diagnostics["n_dropped"] == 0
    for name in ("ts", "K", "S", "V", "iv", "r", "b", "trading_time", "trading_tau"):
        assert name in p.units, name


def test_trading_clock_coordinates_come_together_and_are_stored():
    tt = [0.0, 0.0, 1.0, 1.0]
    tau = [33.0, 33.0, 32.0, 32.0]
    p = AttributionPanel.from_arrays(**_base(trading_time=tt, trading_tau=tau))
    np.testing.assert_array_equal(p.trading_time, tt)
    np.testing.assert_array_equal(p.trading_tau, tau)
    with pytest.raises(ValueError, match="trading_tau"):
        AttributionPanel.from_arrays(**_base(trading_time=tt))


def test_price_types_and_nan_marks_missing():
    assert PRICE_TYPES == ("trade", "mid", "close")
    p = AttributionPanel.from_arrays(**_base(V=[3.0, np.nan, 3.4, 1.2], price_type=["mid", "trade", "close", "mid"]))
    assert np.isnan(p.V[1]) and list(p.price_type) == ["mid", "trade", "close", "mid"]
