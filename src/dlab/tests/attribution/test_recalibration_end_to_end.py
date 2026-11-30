"""Recalibration decomposition end to end (Phase 7 contract §7.2 RC-G3; ERRATA HP-14, HP-30).

Quotes on the FT-G2 design (5 slices tau .1 / .25 / .5 / 1 / 2 x 8 strikes K = F e^{z 0.2 sqrt(tau)}, OTM)
are priced by the independent oracle (``_p7_oracle.calib``: Lewis pricer + bisection IVs) and refitted
with ``fit_heston(scope="joint", x0=..., n_starts=0)`` (joint: a single slice leaves the five-parameter
refit unidentified, HP-30):

* quotes at (m1, p0): the refit recovers p0, so the calibration component vanishes (<= 1e-8 |G|);
* quotes at (m0, p0 + dv0 .005): market 0 and calibration = G(m0, p0 + dv0) - G(m0, p0), the latter from
  the independent RC oracle pricer (``_p7_oracle.heston``), to the fit tolerance (rtol 1e-6).

The RC-G1 truth p0 violates Feller (2 kappa theta - xi^2 = -0.09), so each fit emits one FellerWarning
(FT6), asserted here.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.recalibration import MarketState, recalibration_decomposition
from dlab.calibration.heston import fit_heston
from dlab.models.heston import FellerWarning
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests._p7_oracle import heston as oh
from dlab.tests.attribution.test_recalibration import A0, ONE_DAY, rc_markets, rc_params, rc_positions
from dlab.tests.calibration.test_harness_merton import quotes_from

TAUS = (0.1, 0.25, 0.5, 1.0, 2.0)


def _iso(t: np.datetime64) -> str:
    return str(np.datetime_as_string(t, unit="s")) + "Z"


def _refit(S: float, truth: tuple, asof: np.datetime64):
    """FT-G2 design at spot S priced by the oracle at ``truth`` and refitted from x0 = truth."""
    design = oc.QuoteDesign(*_ftg2_arrays(S), S=S, r=oh.RC_R, q=oh.RC_Q)
    iv = np.asarray(oc.heston_quotes(tuple(truth), design).iv, float)
    quotes = quotes_from(design, iv, "vega", asof=_iso(asof), snapshot_id="oracle:rc_g3")
    with pytest.warns(FellerWarning):
        return fit_heston(quotes, scope="joint", x0=dict(zip(oh.PARAM_NAMES, truth)), n_starts=0)


def _ftg2_arrays(S: float):
    T, K = [], []
    for t in TAUS:
        F = S * np.exp((oh.RC_R - oh.RC_Q) * t)
        z = np.asarray(oc.FTG2_Z, float)
        T.append(np.full(z.size, t))
        K.append(F * np.exp(z * 0.2 * np.sqrt(t)))
    return np.concatenate(T), np.concatenate(K)


def test_rc_g3_refit_to_unchanged_parameters_has_no_calibration_component():
    m0, m1 = rc_markets()
    p0, _ = rc_params()
    fit1 = _refit(m1.S, oh.RC_P0, m1.asof)
    assert fit1.asof == m1.asof
    r = recalibration_decomposition(rc_positions(), m0, m1, p0, fit1, greeks=("price", "delta"))
    for g in ("price", "delta"):
        scale = np.abs(np.asarray(r.G11[g]))
        for split in (r.market_first, r.calibration_first, r.shapley):
            assert np.all(np.abs(split[g]["calibration"]) <= 1e-8 * scale), (g, split[g]["calibration"])
    assert r.diagnostics["stale_params"] == ()


def test_rc_g3_refit_to_a_v0_move_is_all_calibration():
    m0, _ = rc_markets()
    p0, _ = rc_params()
    dv0 = 0.005
    truth1 = (*oh.RC_P0[:4], oh.RC_P0[4] + dv0)
    fit1 = _refit(m0.S, truth1, m0.asof)
    same = MarketState(S=m0.S, r=m0.r, q=m0.q, asof=m0.asof)
    r = recalibration_decomposition(rc_positions(), m0, same, p0, fit1, greeks=("price",))
    G = np.asarray(r.G11["price"])
    assert_close(r.market_first["price"]["market"], np.zeros(3), atol=1e-15 * float(np.max(G)))
    assert_close(r.calibration_first["price"]["market"], np.zeros(3), atol=1e-15 * float(np.max(G)))
    K = np.asarray(oh.RC_K)
    ref = (oh.heston_call_gl(m0.S, K, 0.5, oh.RC_R, oh.RC_Q, *truth1)
           - oh.heston_call_gl(m0.S, K, 0.5, oh.RC_R, oh.RC_Q, *oh.RC_P0))
    assert_close(r.market_first["price"]["calibration"], ref, rtol=1e-6)
    assert_close(r.shapley["price"]["calibration"], ref, rtol=1e-6)


def test_rc_g3_stale_fit_is_refused_then_recorded():
    """A fit from market0's date used as market1's parameters needs allow_stale_params (RC2)."""
    m0, m1 = rc_markets()
    p0, _ = rc_params()
    fit0 = _refit(m0.S, oh.RC_P0, m0.asof)
    assert fit0.asof == A0 and m1.asof == A0 + ONE_DAY
    with pytest.raises(ValueError, match="allow_stale_params"):
        recalibration_decomposition(rc_positions(), m0, m1, p0, fit0, greeks="price")
    r = recalibration_decomposition(rc_positions(), m0, m1, fit0, fit0, greeks="price", taylor=False,
                                    allow_stale_params=True)
    assert r.diagnostics["stale_params"] == ("params1",)
