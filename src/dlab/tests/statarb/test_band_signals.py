"""``statarb.cointegration.band_signals`` (Phase 8 contract §0.3 SA3, §6.1, §6.2 SA-G14).

Golden: the oracle state-machine loop ``_p8_oracle.statarb.band_positions`` and the SA-G14 path
s = [0, −1, −1.3, −.9, −.6, −.4, .2, 1.0, 1.3, 1.0, .8, .7, 0, −1.26, −2.0, −.51, −.49] →
[0, 0, 1, 1, 1, 0, 0, 0, −1, −1, −1, 0, 0, 1, 1, 1, 0] under the AL preset (UNVERIFIED); exact boundary values
never trigger (strict inequalities); NaN s → NaN position with the state kept; the κ filter blocks openings only.

Sources: Phase 8 interface contract §0.3 SA3, §6.1, §6.2 SA-G14, SA-G18; §15 q28 (κ filter off by default).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.statarb.cointegration import AL_BANDS, AL_KAPPA_MIN, BandSignals, band_signals
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O


def test_sa_g14_path():
    s = np.array(O._BAND_PATH)
    b = band_signals(s)
    assert isinstance(b, BandSignals) and b.preset == "al2010_unverified" and b.measure == "P"
    assert tuple(int(p) for p in b.position) == O.GOLDENS["SA-G14"].values["positions"]
    assert_close(b.position, O.band_positions(s, **O.AL_BANDS), atol=1e-15)
    assert dict(b.thresholds) == dict(AL_BANDS) == dict(O.AL_BANDS)
    assert b.kappa_filter is False and b.kappa_min is None
    assert not b.position.flags.writeable


def test_boundary_values_never_trigger():
    edge = np.array([AL_BANDS["s_open_long"], AL_BANDS["s_open_short"], -2.0, AL_BANDS["s_close_long"], -0.4, 2.0,
                     AL_BANDS["s_close_short"], 0.7])
    assert tuple(int(p) for p in band_signals(edge).position) == (0, 0, 1, 1, 0, -1, -1, 0)
    assert_close(band_signals(edge).position, O.band_positions(edge), atol=1e-15)


def test_nan_keeps_the_state():
    p = band_signals(np.array([-2.0, np.nan, -1.0, -0.4])).position
    assert p[0] == 1 and math.isnan(p[1]) and p[2] == 1 and p[3] == 0


def test_kappa_filter_blocks_openings_only():
    assert_close(AL_KAPPA_MIN, 8.4, rtol=1e-15)
    s = np.array([-2.0, -2.0, -2.0, 0.0])
    k = np.array([1.0, 9.0, 1.0, 1.0])
    b = band_signals(s, kappa=k, kappa_min=AL_KAPPA_MIN)
    assert tuple(b.position) == (0, 1, 1, 0) == tuple(O.band_positions(s, kappa=k, kappa_min=O.AL_KAPPA_MIN))
    assert b.kappa_filter is True and b.diagnostics["n_blocked_by_kappa"] == 1


def test_two_dimensional_and_random_paths_match_the_oracle():
    s = np.array(O._BAND_PATH)
    S2 = np.column_stack([s, -s])
    assert_close(band_signals(S2).position, O.band_positions(S2), atol=1e-15)
    rng = np.random.default_rng(8)
    S = np.cumsum(rng.standard_normal((300, 4)) * 0.4, axis=0) % 5.0 - 2.5
    S[rng.random(S.shape) < 0.05] = np.nan
    K = rng.uniform(0.0, 20.0, S.shape)
    th = {"s_open_long": -1.0, "s_open_short": 1.5, "s_close_long": 0.1, "s_close_short": 0.2}
    got = np.asarray(band_signals(S, preset=None, kappa=K, kappa_min=5.0, **th).position)
    want = O.band_positions(S, kappa=K, kappa_min=5.0, **th)
    assert np.array_equal(np.isnan(got), np.isnan(want)) and np.isnan(want).any()
    assert_close(got[~np.isnan(want)], want[~np.isnan(want)], atol=1e-15)


def test_overrides_and_validation():
    s = np.array(O._BAND_PATH)
    b = band_signals(s, s_open_long=-1.0)
    assert_close((b.thresholds["s_open_long"], b.thresholds["s_open_short"]), (-1.0, 1.25), rtol=1e-15)
    with pytest.raises(ValueError, match="s_open_short"):
        band_signals(s, preset=None, s_open_long=-1.0, s_close_long=0.0, s_close_short=0.5)
    with pytest.raises(ValueError, match="preset"):
        band_signals(s, preset="al2010")
    with pytest.raises(ValueError, match="s_open_long"):
        band_signals(s, s_open_long=0.0)                          # must be < s_close_long
    with pytest.raises(ValueError, match="s_close_short"):
        band_signals(s, s_close_short=2.0)
    with pytest.raises(ValueError, match="s"):
        band_signals(np.where(s > 1.0, np.inf, s))
    with pytest.raises(ValueError, match="kappa"):
        band_signals(s, kappa_min=8.4)
    with pytest.raises(ValueError, match="kappa"):
        band_signals(s, kappa=np.ones(s.size))
    with pytest.raises(ValueError, match="kappa"):
        band_signals(s, kappa=np.ones(3), kappa_min=1.0)
    with pytest.raises(ValueError, match="s_open_long"):
        band_signals(s, s_open_long=True)
