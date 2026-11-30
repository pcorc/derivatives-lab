"""``dlab.greeks.regimes.regime_timeline`` (G4 regime timeline; Phase 8 contract §0.3 GR4, §8.2 GR-G4; GV-34).

GR-G4 (fixed spot; K 7500, sigma .18, r = q = 0, quantity -1000 x m_o 100, m_f 50, display per session (A 252),
sessions geomspace(.1, 252, 20001), floor 0.1 = the grid start): argmax sessions of |volga|, |vanna_futures|,
|charm_futures| at S/K .95 and 1.05 equal the oracle's exactly as grid indices, values rtol 1e-9; the band-max
|charm| over S/K in [.95, 1.05] peaks at the session floor (index 0); ``narrative_supported`` is False and only
reported (GV-34: single-option flat-sigma BSM does not put volga at months and vanna at weeks). The oracle is
``dlab.tests._p8_oracle.greeks.timeline`` / ``band_timeline`` (own BSM and display trio).

The floor rule (GR4): curves are normalized over sessions >= floor only; below the floor the normalized value is
NaN and the dominant label "below_floor".

Sources: Phase 8 contract §0.3 GR4, §8.1, §8.2 GR-G4; SPEC_GREEKS §4.5 G4; ERRATA GV-03, GV-34.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.greeks import regimes as R
from dlab.greeks.units import ConventionSet
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import greeks as O

CONV = ConventionSet(time_basis=252, futures_multiplier=50.0)
SESS = np.geomspace(0.1, 252.0, 20001)
KW = dict(quantity=-1000.0, multiplier=100.0, conventions=CONV)


@pytest.mark.parametrize("m", [0.95, 1.05])
def test_gr_g4_fixed_spot_argmax_exact(m):
    t = R.regime_timeline(7500.0 * m, 7500.0, 0.0, 0.18, sessions=SESS, floor_sessions=0.1, **KW)
    ref = O.timeline(7500.0 * m, sessions=SESS)
    assert t.keys == ("volga", "vanna_futures", "charm_futures")
    for name in ("volga", "vanna", "charm"):
        assert t.argmax_index[name] == ref[f"{name}_argmax_index"], name
        assert_close(t.argmax_sessions[name], ref[f"{name}_argmax_sessions"], rtol=1e-12)
        assert_close(t.max_value[name], ref[f"{name}_max"], rtol=1e-9)
        assert_close(t.curves[name], ref[name], rtol=1e-9, atol=1e-300)
        assert_close(t.normalized[name], ref[f"{name}_normalized"], rtol=1e-9, atol=1e-300)
        g = O.GOLDENS["GR-G4"].values[f"{m:.2f}"]
        assert t.argmax_index[name] == g[f"{name}_argmax_index"]
    assert np.array_equal(t.dominant, ref["dominant"])
    assert t.narrative_supported is False
    assert ref["narrative_supported"] is False
    assert_close(t.diagnostics["volga_vanna_argmax_ratio"], ref["volga_vanna_argmax_ratio"], rtol=1e-12)


def test_gr_g4_band_max_charm_at_floor():
    sess = np.geomspace(0.1, 252.0, 4001)
    t = R.regime_timeline(7500.0, 7500.0, 0.0, 0.18, sessions=sess, floor_sessions=0.1, band=0.05, **KW)
    ref = O.band_timeline(0.05, sessions=sess)
    assert t.mode == "band_max"
    assert t.band_spots.size == 401
    assert_close(t.band_spots[[0, -1]], [7125.0, 7875.0], rtol=1e-15)
    for name in ("volga", "vanna", "charm"):
        assert t.argmax_index[name] == ref[f"{name}_argmax_index"], name
        assert_close(t.curves[name], ref[name], rtol=1e-9)
    assert t.argmax_index["charm"] == 0                       # GV-34(a): set by the session floor
    assert_close(t.argmax_sessions["charm"], 0.1, rtol=1e-12)
    assert t.narrative_supported is False


def test_ratio_scan_reported_not_asserted():
    ratios = []
    for m in (0.95, 0.98, 0.99, 1.01, 1.02, 1.05):
        t = R.regime_timeline(7500.0 * m, 7500.0, 0.0, 0.18, sessions=SESS, floor_sessions=0.1, **KW)
        ratios.append(t.diagnostics["volga_vanna_argmax_ratio"])
    assert_close(ratios, O.GOLDENS["GR-G4"].values["ratio_scan"]["ratios"], rtol=1e-11)


def test_default_floor_one_session():
    t = R.regime_timeline(7500.0, 7500.0, 0.0, 0.18, sessions=SESS, **KW)
    assert_close(t.floor_sessions, 1.0, rtol=1e-15)
    below = SESS < 1.0
    assert np.isnan(t.normalized["charm"][below]).all()
    assert np.all(t.dominant[below] == "below_floor")
    assert t.argmax_sessions["charm"] >= 1.0
    above = ~below
    for name in ("volga", "vanna", "charm"):
        assert_close(np.max(t.normalized[name][above]), 1.0, rtol=1e-15)
    assert_close(t.session_range, (1.0, 252.0), rtol=1e-12)


def test_display_keys_without_futures_multiplier():
    t = R.regime_timeline(7400.0, 7500.0, 0.0, 0.18, sessions=np.geomspace(1.0, 60.0, 50),
                          quantity=-1000.0, multiplier=100.0, conventions=ConventionSet())
    assert t.keys == ("volga", "vanna", "charm")
    # argmax is scale-free: same indices as the futures / per-session display
    u = R.regime_timeline(7400.0, 7500.0, 0.0, 0.18, sessions=np.geomspace(1.0, 60.0, 50), **KW)
    assert t.argmax_index == u.argmax_index


def test_labels_and_units():
    t = R.regime_timeline(7500.0, 7500.0, 0.0, 0.18, sessions=np.geomspace(1.0, 60.0, 50), **KW)
    assert t.measure == "Q"
    for key in ("sessions", "volga", "vanna", "charm", "normalized", "floor_sessions"):
        assert isinstance(t.units[key], str) and t.units[key]
    assert "per trading session" in t.units["charm"]
    assert t.tag == "[HEUR]"
    assert "GV-34" in t.diagnostics["narrative_note"]
    assert not t.sessions.flags.writeable and not t.curves["volga"].flags.writeable
