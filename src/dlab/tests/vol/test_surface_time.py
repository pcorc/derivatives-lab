"""``dlab.vol.surface``: time interpolation of total variance, log-linear F / DF, the snap rule and flat
time extrapolation (Phase 7 contract §2.2 row SF-G4; contract SF7, SF9).

Goldens: ``_p7_oracle.surface`` (``total_variance_time``, ``loglinear_time``,
``flat_time_extrapolation``, ``compute_golden("SF-G4")``) and the closed-form forward S e^{(r - q) tau}.

Sources: contract SF7; ``measures.interpolate_total_variance`` (the same formula; not called: it takes an
MFIVTermStructure); ERRATA HP-09.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data.synthetic import bs_chain
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import surface as O
from dlab.vol.surface import FLAT_WING_LABEL, build_surface

G = O.SFG4
S, R, Q = 100.0, 0.03, 0.01


def _two_slice_surface(**kw):
    t1, t2 = G["tau1"], G["tau2"]
    K = np.round(S * np.exp(np.linspace(-0.4, 0.4, 17)), 2)

    def sigma(K_, tau):
        return np.where(tau == t1, G["sigma1"], G["sigma2"]) + 0.0 * K_

    snap = bs_chain(S, R, Q, sigma, [t1, t2], K, rel_spread=0.02)
    return build_surface(snap, **kw)


def test_sfg4_total_variance_linear_in_tau_at_fixed_k():
    """SF-G4: sigma .25 at tau .25 and .20 at tau 1, queried at tau .5: w = 0.02375 and sigma =
    0.2179449472 (oracle formula), at several k inside both slices' ranges."""
    surf = _two_slice_surface()
    g = O.compute_golden("SF-G4")
    k = np.array([-0.1, -0.03, 0.0, 0.02, 0.1])
    w = surf.total_variance(k, G["tau"])
    assert_close(w, g["w"], rtol=1e-12, label="w(k, .5)")
    w_or = O.total_variance_time(G["sigma1"] ** 2 * G["tau1"], G["tau1"], G["sigma2"] ** 2 * G["tau2"],
                                 G["tau2"], G["tau"])
    assert_close(w, w_or, rtol=1e-12)
    Fq = surf.forward(G["tau"])
    iv = surf.iv(Fq * np.exp(k), G["tau"])
    assert_close(iv, g["sigma"], rtol=1e-12, label="iv(K, .5)")
    assert_close(g["sigma"], 0.2179449472, rtol=1e-9)


def test_forward_and_discount_log_linear_between_slices():
    """F(tau), DF(tau) log-linear between the slice values (constant carry and rate on the segment); here
    the true F is S e^{(r - q) tau}, so the interpolant reproduces it."""
    surf = _two_slice_surface()
    s1, s2 = surf.slices
    taus = np.array([0.3, 0.5, 0.75, 0.99])
    F_or = O.loglinear_time(s1.F, s1.tau, s2.F, s2.tau, taus)
    DF_or = O.loglinear_time(s1.DF, s1.tau, s2.DF, s2.tau, taus)
    assert_close(surf.forward(taus), F_or, rtol=1e-13)
    assert_close(surf.discount_factor(taus), DF_or, rtol=1e-13)
    assert_close(surf.forward(taus), S * np.exp((R - Q) * taus), rtol=1e-12)
    assert_close(surf.discount_factor(taus), np.exp(-R * taus), rtol=1e-12)
    assert_close(surf.forward(G["tau1"]), s1.F, rtol=1e-15)
    assert_close(surf.discount_factor(G["tau2"]), s2.DF, rtol=1e-15)


def test_tau_within_1e12_snaps_to_the_slice():
    surf = _two_slice_surface()
    s1 = surf.slices[0]
    t = s1.tau * (1.0 + 5e-13)
    assert surf.slice_at(t) is s1
    K = s1.K[3]
    iv, info = surf.iv(K, t, return_info=True)
    assert info["measure"] == "traded"
    assert_close(iv, s1.iv[3], rtol=1e-15)
    assert_close(surf.forward(t), s1.F, rtol=1e-15)
    with pytest.raises(ValueError, match="tau"):
        surf.slice_at(s1.tau * (1.0 + 1e-9))


def test_tau_outside_raises_naming_tau_without_time_extrapolation():
    surf = _two_slice_surface()
    for t in (0.1, 2.0):
        with pytest.raises(ValueError, match="tau"):
            surf.iv(S, t)
        with pytest.raises(ValueError, match="tau"):
            surf.total_variance(0.0, t)
        with pytest.raises(ValueError, match="tau"):
            surf.forward(t)
        with pytest.raises(ValueError, match="tau"):
            surf.discount_factor(t)


def test_flat_time_extrapolation_constant_iv_and_label():
    """``time_extrapolation="flat"``: constant IV of the edge slice (w = w_edge tau / tau_edge), the
    flat-wing label, F and DF extended at the end segment's carry and rate."""
    surf = _two_slice_surface(time_extrapolation="flat")
    s1, s2 = surf.slices
    for t, s in ((0.125, s1), (2.0, s2)):
        w = surf.total_variance(0.0, t)
        assert_close(w, O.flat_time_extrapolation(s.w[0], s.tau, t), rtol=1e-12)
        F_or = O.loglinear_time(s1.F, s1.tau, s2.F, s2.tau, t)
        assert_close(surf.forward(t), F_or, rtol=1e-13)
        assert_close(surf.discount_factor(t), O.loglinear_time(s1.DF, s1.tau, s2.DF, s2.tau, t),
                     rtol=1e-13)
        iv, info = surf.iv(F_or, t, return_info=True)
        sig = G["sigma1"] if s is s1 else G["sigma2"]
        assert_close(iv, sig, rtol=1e-12)
        assert info["measure"] == FLAT_WING_LABEL and info["extrapolated"]
    assert_close(O.compute_golden("SF-G4")["flat_below_w_at_0.125"],
                 surf.total_variance(0.0, 0.125), rtol=1e-12)


def test_single_slice_flat_time_extrapolation_uses_the_segment_from_spot():
    snap = bs_chain(S, R, Q, 0.2, [0.5], np.round(S * np.exp(np.linspace(-0.3, 0.3, 11)), 2))
    surf = build_surface(snap, time_extrapolation="flat")
    s = surf.slices[0]
    for t in (0.25, 1.0):
        assert_close(surf.forward(t), S * (s.F / S) ** (t / s.tau), rtol=1e-13)
        assert_close(surf.discount_factor(t), s.DF ** (t / s.tau), rtol=1e-13)
        assert_close(surf.iv(surf.forward(t), t), 0.2, atol=1e-12)
    assert math.isclose(surf.forward(s.tau), s.F, rel_tol=1e-15)
