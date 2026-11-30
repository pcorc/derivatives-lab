"""``dlab.vol.surface``: the SF8 arbitrage report (Phase 7 contract §2.2 rows SF-G5 "Durrleman", SF-G7
"calendar", "Lee", "node battery wiring", "node battery on the slice F / DF (SF8 a)").

Goldens: the oracle's raw-SVI closed forms and Durrleman g (``_p7_oracle.surface.svi_raw``,
``durrleman_g``, ``svi_g_min``, ``svi_negative_interval``, ``svi_fd_density``, ``svi_chain_study``), the
oracle's calendar / Lee / Black-76 functions, and an oracle-side negative control
(``diagnostics.check_chain`` at the snapshot r, q: a Phase 5 API, not the code under test).

Sources: SPEC_DERIVATIVES_LAB §3.9; SPEC_heston_pq_box_rates §5; catalog HP.C06; contract SF8;
Gatheral & Jacquier (2014); Lee (2004); ERRATA DO-20, ME-15, DO-28.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import bs_chain
from dlab.diagnostics import TolerancePolicy, check_chain
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import surface as O
from dlab.vol.surface import (
    ArbitrageReport,
    SurfaceArbitrageError,
    build_surface,
    durrleman_g,
    lee_slope_ok,
)

ASOF = "2026-01-02T21:00:00Z"
_RUN = re.compile(r"over k in \[([-+0-9.eE]+), ([-+0-9.eE]+)\]")


def _run_range(finding):
    m = _RUN.search(finding.detail)
    assert m, finding.detail
    return float(m.group(1)), float(m.group(2))


# ------------------------------------------------------------------------------------- SF-G5 kernel
def test_sfg5_durrleman_kernel_on_analytic_svi():
    """SF-G5: ``durrleman_g`` on the analytic raw-SVI w, w', w'' (Gatheral-Jacquier 2014 example):
    min g -0.032864 at k 0.8793 (atol 1e-5; location +-2e-4); g < 0 exactly on [0.6425, 1.2569]
    (grid 1e-4, ends +-2e-4); equal to the oracle's g pointwise."""
    gm = O.svi_g_min()
    iv = O.svi_negative_interval()
    k = np.linspace(O.SFG5["k_lo"], O.SFG5["k_hi"], O.SFG5["n_grid"])
    w, w1, w2 = O.svi_raw(k)
    g = durrleman_g(k, w, w1, w2)
    assert_close(g, O.durrleman_g(k, w, w1, w2), rtol=1e-13, atol=1e-15)
    i = int(np.argmin(g))
    assert_close(g[i], gm["g_min"], atol=1e-5)
    assert abs(k[i] - gm["k_min"]) <= 2e-4
    assert_close(gm["g_min"], -0.032864, atol=1e-5)          # contract digits (documentation)
    neg = np.flatnonzero(g < 0.0)
    assert neg.size == neg[-1] - neg[0] + 1                   # one contiguous interval
    assert abs(k[neg[0]] - iv["k_lo"]) <= 2e-4 and abs(k[neg[-1]] - iv["k_hi"]) <= 2e-4
    assert abs(k[neg[0]] - 0.6425) <= 2e-4 and abs(k[neg[-1]] - 1.2569) <= 2e-4


def test_sfg5_strike_space_density_equals_the_price_second_difference():
    """SF-G5 (Appendix C F5): g/(K sqrt(2 pi w)) e^{-d_-^2/2} at k 0.8793 (F = 1, K = e^k) equals the
    oracle's undiscounted Black-call second difference d2C/dK2 (rtol 1e-5); the log-moneyness
    density (without 1/K) does not."""
    kd = O.SFG5["k_density"]
    w, w1, w2 = O.svi_raw(kd)
    g = durrleman_g(kd, float(w), float(w1), float(w2))
    dm = -kd / math.sqrt(w) - 0.5 * math.sqrt(w)
    p_k = g / math.sqrt(2.0 * math.pi * w) * math.exp(-0.5 * dm * dm)
    p_K = p_k / math.exp(kd)
    fd = O.svi_fd_density(kd)
    assert_close(p_K, fd, rtol=1e-5)
    assert_close(p_K, -4.828657e-5, rtol=1e-5)                # contract digits (documentation)
    assert abs(p_k / fd - 1.0) > 0.5                          # compare like with like


def test_durrleman_kernel_needs_positive_w_and_follows_r1():
    assert math.isnan(durrleman_g(0.1, 0.0, 0.1, 0.0))
    assert math.isnan(durrleman_g(0.1, -0.01, 0.1, 0.0))
    assert math.isnan(durrleman_g(0.1, float("nan"), 0.1, 0.0))
    assert isinstance(durrleman_g(0.0, 0.04, 0.0, 0.0), float)
    assert_close(durrleman_g(0.0, 0.04, 0.0, 0.0), 1.0, rtol=1e-15)   # flat smile at the money
    out = durrleman_g(np.zeros((2, 3)), 0.04, 0.0, 0.0)
    assert out.shape == (2, 3)
    assert durrleman_g(np.array([0.0]), 0.04, 0.0, 0.0).shape == (1,)
    with pytest.raises(ValueError, match="dw"):
        durrleman_g(0.0, 0.04, np.inf, 0.0)


# -------------------------------------------------------------------------------- SF-G5 surface level
def _svi_snapshot():
    """81 raw-SVI strikes over k in [-1, 2] (F = S = 1, r = q = 0, tau 1); bid / ask = mid (1 -+ 1%)."""
    kn = np.linspace(O.SFG5["chain_k_lo"], O.SFG5["chain_k_hi"], O.SFG5["chain_n"])
    K = np.exp(kn)
    sig = np.sqrt(O.svi_raw(kn)[0] / O.SVI_GJ["tau"])
    mid = np.concatenate([O.black76(1.0, K, 1.0, sig, 1.0, True),
                          O.black76(1.0, K, 1.0, sig, 1.0, False)])
    n = K.size
    return OptionChainSnapshot(ASOF, "SYN", 1.0, np.ones(2 * n), np.concatenate([K, K]),
                               np.array(["call"] * n + ["put"] * n), 0.99 * mid, 1.01 * mid,
                               r=0.0, q=0.0, mid=mid)


def test_sfg5_svi_chain_durrleman_findings_only_inside_the_negative_region():
    """SF-G5 surface level: natural cubic through 81 SVI nodes; every ``butterfly_durrleman`` flagged
    point lies inside k in [0.55, 1.35] and a finding lies inside [0.7, 1.2]; the flagged run equals the
    oracle's scan of the same interpolant (ends +-2e-4)."""
    surf = build_surface(_svi_snapshot(), forward="snapshot", interpolation="cubic")
    s = surf.slices[0]
    assert s.status == "ok" and s.K.size == O.SFG5["chain_n"]
    dur = [f for f in surf.arbitrage.findings if f.check == "butterfly_durrleman"]
    assert dur
    lo_in, hi_in = O.SFG5["findings_inside"]
    for f in dur:
        a, b = _run_range(f)
        assert lo_in <= a <= b <= hi_in
        assert lo_in <= f.k <= hi_in and f.magnitude > 1e-8
        assert_close(f.tol, 1e-8, rtol=1e-15)
    c_lo, c_hi = O.SFG5["one_finding_inside"]
    assert any(c_lo <= f.k <= c_hi for f in dur)
    ref = O.compute_golden("SF-G5")["chain"]
    assert abs(min(_run_range(f)[0] for f in dur) - ref["flagged_min_k"]) <= 2e-4
    assert abs(max(_run_range(f)[1] for f in dur) - ref["flagged_max_k"]) <= 2e-4
    assert_close(surf.arbitrage.min_g[0], ref["min_g"], rtol=1e-6)
    assert not surf.arbitrage.passed


# ------------------------------------------------------------------------------------- SF-G7 calendar
def _two_expiries(sig_short, sig_long, rel_spread=0.02):
    """Flat smiles at tau .25 and 1 on the same k grid (strikes F_tau e^x, x in [-.2, .2])."""
    r, q = 0.03, 0.01
    taus = [O.SFG7["tau_short"], O.SFG7["tau_long"]]
    x = np.linspace(-0.2, 0.2, 9)
    strikes = [100.0 * math.exp((r - q) * t) * np.exp(x) for t in taus]
    snap = bs_chain(100.0, r, q, lambda K, t: np.where(t < 0.5, sig_short, sig_long), taus, strikes,
                    rel_spread=rel_spread)
    return snap


@pytest.mark.parametrize("rel_spread", [0.0, 0.02])
def test_sfg7_calendar_finding_when_w_decreases(rel_spread):
    """SF-G7: sigma .30 at tau .25 and .14 at tau 1 (w .0225 > .0196) -> one "calendar" finding on the
    pair, magnitude = the oracle gap |w_long - w_short| (0.0029), tol >= 1e-10 (the node half-bands when
    spreads are quoted)."""
    g = O.compute_golden("SF-G7")
    assert g["violation"]
    surf = build_surface(_two_expiries(O.SFG7["sigma_short"], O.SFG7["sigma_long"], rel_spread),
                         forward="snapshot")
    cal = [f for f in surf.arbitrage.findings if f.check == "calendar"]
    assert len(cal) == 1
    f = cal[0]
    assert f.slices == (0, 1)
    assert_close(f.magnitude, -g["gap"], rtol=1e-10)
    if rel_spread == 0.0:
        assert_close(f.tol, O.SFG7["calendar_tol"], rtol=1e-15)
    else:
        assert 1e-10 < f.tol < f.magnitude
    assert "calendar" in surf.arbitrage.checks_run
    assert not any(x.check.startswith("butterfly") for x in surf.arbitrage.findings)


def test_sfg7_no_calendar_finding_when_w_increases():
    surf = build_surface(_two_expiries(0.2, 0.2), forward="snapshot")
    assert "calendar" in surf.arbitrage.checks_run
    assert surf.arbitrage.findings == () and surf.arbitrage.passed


def test_sfg7_arbitrage_raise_carries_the_report():
    snap = _two_expiries(O.SFG7["sigma_short"], O.SFG7["sigma_long"])
    with pytest.raises(SurfaceArbitrageError) as exc:
        build_surface(snap, forward="snapshot", arbitrage="raise")
    assert isinstance(exc.value, ValueError)
    rep = exc.value.report
    assert isinstance(rep, ArbitrageReport)
    assert rep.policy == "raise" and not rep.passed
    assert [f.check for f in rep.findings] == ["calendar"]
    flagged = build_surface(snap, forward="snapshot")             # default "flag": no raise
    assert flagged.arbitrage.policy == "flag" and not flagged.arbitrage.passed
    clean = build_surface(_two_expiries(0.2, 0.2), forward="snapshot", arbitrage="raise")
    assert clean.arbitrage.passed


# ------------------------------------------------------------------------------------------- Lee
def test_lee_slope_kernel():
    """Lee: the SVI wing slopes b (1 +- rho) = 0.1738 / 0.0924 pass, 2.5 fails, the flat wing (0)
    passes; R1 and NaN -> False."""
    right, left = O.svi_wing_slopes()
    assert_close([right, left], [0.1738, 0.0924], atol=1e-4)
    assert lee_slope_ok(right) is True and lee_slope_ok(left) is True
    assert lee_slope_ok(2.5) is False and lee_slope_ok(0.0) is True and lee_slope_ok(2.0) is True
    out = lee_slope_ok(np.array([right, left, 2.5, np.nan]))
    assert out.dtype == bool and out.tolist() == [True, True, False, False]
    assert out.tolist() == O.lee_slope_ok(np.array([right, left, 2.5, np.nan])).tolist()
    assert lee_slope_ok(np.array([0.5])).shape == (1,)


def test_lee_check_runs_only_with_an_extrapolated_wing():
    snap = bs_chain(100.0, 0.03, 0.01, 0.2, [0.5], np.arange(80.0, 121.0, 5.0))
    flat = build_surface(snap, extrapolation="flat")
    assert "lee" in flat.arbitrage.checks_run
    assert not any(f.check == "lee" for f in flat.arbitrage.findings) and flat.arbitrage.passed
    assert "lee" not in build_surface(snap).arbitrage.checks_run


# ------------------------------------------------------------------------------------- node battery
def test_node_battery_wiring_injected_butterfly():
    """A butterfly injected at a node (+3% of the middle call, its bid / ask moved with it; strikes
    90..110 step 1) yields a "node:B10.call_convex" finding labelled "traded"; the clean BS chain has
    no node finding."""
    K = np.arange(90.0, 110.01, 1.0)
    clean = bs_chain(100.0, 0.04, 0.015, 0.2, [0.5], K, rel_spread=0.02)
    i = int(np.flatnonzero((clean.K == 100.0) & (clean.right == "call"))[0])
    bid, ask, mid = clean.bid.copy(), clean.ask.copy(), clean.mid.copy()
    for a in (bid, ask, mid):
        a[i] *= 1.03
    bumped = OptionChainSnapshot(clean.asof, clean.underlying, clean.S, clean.tau, clean.K, clean.right,
                                 bid, ask, r=0.04, q=0.015, mid=mid)
    for fwd in ("parity", "snapshot"):
        rep = build_surface(bumped, forward=fwd).arbitrage
        conv = [f for f in rep.findings if f.check == "node:B10.call_convex"]
        assert conv, fwd
        assert all(f.slices == (0,) and f.magnitude > 0.0 for f in conv)
        assert rep.measures["node_findings"] == ("traded",)
        base = build_surface(clean, forward=fwd).arbitrage
        assert not any(f.check.startswith("node:") for f in base.findings) and base.passed
        assert "node" in base.checks_run


def test_node_battery_runs_on_the_slice_forward_and_discount():
    """SF8 (a): quotes priced at r 4%, q 1.5% in a snapshot whose rows say r 2%, q 0%. With the parity
    forward and DF the battery reports no parity / bound finding (it runs at the slice DF and
    q_tau = r_tau - ln(F/S)/tau); the same check_chain call at the snapshot r, q (oracle-side negative
    control) reports parity findings."""
    K = np.arange(80.0, 121.0, 5.0)
    b = bs_chain(100.0, 0.04, 0.015, 0.2, [0.5], K, rel_spread=0.02)
    snap = OptionChainSnapshot(b.asof, b.underlying, b.S, b.tau, b.K, b.right, b.bid, b.ask,
                               r=0.02, q=0.0, mid=b.mid)
    surf = build_surface(snap, forward="parity", discount="parity")
    s = surf.slices[0]
    assert_close(s.DF, math.exp(-0.04 * 0.5), rtol=1e-12)
    assert not any(f.check.startswith("node:") for f in surf.arbitrage.findings)
    nb = surf.arbitrage.diagnostics["node_battery"][0]
    assert_close(nb["r_tau"], 0.04, rtol=1e-10)
    assert_close(nb["q_tau"], 0.015, rtol=1e-9)
    c = b.right == "call"
    neg = check_chain(100.0, [K], np.array([0.5]), calls=[b.mid[c]], puts=[b.mid[~c]], r=0.02, q=0.0,
                      call_bid=[b.bid[c]], call_ask=[b.ask[c]], put_bid=[b.bid[~c]],
                      put_ask=[b.ask[~c]], policy=TolerancePolicy(mode="market"), measure="traded")
    assert any(f.check_id == "B16.parity" for f in neg.findings)


def test_report_structure_and_labels():
    snap = bs_chain(100.0, 0.03, 0.01, 0.2, [0.25, 1.0], np.arange(80.0, 121.0, 5.0))
    rep = build_surface(snap).arbitrage
    assert rep.checks_run == ("node", "butterfly_durrleman", "butterfly_price", "calendar")
    assert rep.passed and rep.findings == ()
    assert set(rep.min_g) == {0, 1} and all(v > 0.0 for v in rep.min_g.values())
    assert rep.measures["interpolant_findings"] == ("Q-model-free",)
    assert rep.measures["calendar_findings"] == ("Q-model-free",)
    assert rep.diagnostics["check_points"] == 401
    with pytest.raises((AttributeError, TypeError)):
        rep.passed = False
