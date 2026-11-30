"""``dlab.vol.surface``: forward-space OTM inversion, low-vega nodes and IV half spreads (Phase 7
contract §2.2 rows SF-G1, "low vega and half spread"; contract SF4).

Goldens: Black-76 prices, vegas and half spreads from ``_p7_oracle.surface`` (closed forms written
independently of the library); the SF-G1 cells are the oracle's ``sfg1_cells``.

Sources: contract SF4; ERRATA MS-12, BS-10 (inversion band and near-bound rule).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve, NegativeForwardWarning
from dlab.data.schemas import OptionChainSnapshot
from dlab.data.synthetic import SYNTHETIC_ASOF, bs_chain
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import surface as O
from dlab.vol.surface import build_surface


def _cell_snapshot(F, K, T, DF, sigma):
    """A one-strike chain whose call and put are Black-76 at (F, DF, sigma), quoted +-1% around the mid."""
    C = float(O.black76(F, K, T, sigma, DF, True))
    P = float(O.black76(F, K, T, sigma, DF, False))
    mid = np.array([C, P])
    return OptionChainSnapshot(SYNTHETIC_ASOF, "SYN", 100.0, [T, T], [K, K], ["call", "put"],
                               0.99 * mid, 1.01 * mid, r=0.0, q=0.0, mid=mid)


def _sfg1_check(n):
    c = O.sfg1_cells()
    worst = 0.0
    for i in range(n):
        F, K, T, DF, sig = (float(c[x][i]) for x in ("F", "K", "T", "DF", "sigma"))
        snap = _cell_snapshot(F, K, T, DF, sig)
        with warnings.catch_warnings():            # SF-G1 draws negative rates on purpose
            warnings.simplefilter("ignore", NegativeForwardWarning)
            curve = DiscountCurve.flat(-math.log(DF) / T)
        surf = build_surface(snap, forward=F, discount=curve, min_nodes=2, arbitrage="flag")
        s = surf.slices[0]
        assert s.status == "too_few_nodes" and s.K.shape == (1,)
        assert s.code[0] == "ok", (i, s.code[0])
        assert s.right[0] == ("call" if bool(c["call"][i]) else "put")
        worst = max(worst, abs(float(s.iv[0]) - sig))
    return worst


def test_sfg1_forward_space_otm_inversion_subset():
    """SF-G1 (first 400 cells): the OTM leg inverted through the SF4 mapping (S' = F DF, r' = -ln DF / T,
    q' = 0) recovers sigma to 1e-12 with code "ok"."""
    assert _sfg1_check(400) <= 1e-12


@pytest.mark.slow
def test_sfg1_forward_space_otm_inversion_all_cells():
    """SF-G1, all 4000 cells (slow)."""
    assert _sfg1_check(O.SFG1["n"]) <= 1e-12


def test_low_vega_node_kept_with_use_in_fit_false_and_half_spread():
    """A deep-OTM node with code "low_vega" stays on the surface with ``use_in_fit=False``; the IV half
    spread is (ask - bid)/(2 vega) and vega the Black-76 vega per 1.00 sigma (oracle, rtol 1e-12)."""
    S, r, q, T, sig = 100.0, 0.03, 0.01, 0.5, 0.2
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    K = np.round(F * np.exp(np.array([-0.3, -0.15, -0.05, 0.0, 0.05, 0.15, 0.3, 1.25])), 2)
    snap = bs_chain(S, r, q, sig, [T], K, rel_spread=0.02)
    surf = build_surface(snap, discount=DiscountCurve.flat(r))
    s = surf.slices[0]
    assert s.status == "ok"
    deep = int(np.argmax(s.K))
    assert s.code[deep] == "low_vega"
    assert not s.use_in_fit[deep]
    assert np.all(s.use_in_fit[np.arange(s.K.size) != deep])
    assert np.all(s.code[np.arange(s.K.size) != deep] == "ok")
    vega = O.black76_vega(s.F, s.K, T, s.iv, s.DF)
    assert_close(s.vega, vega, rtol=1e-12, label="node vega")
    rows = s.row
    hs = O.iv_half_spread(snap.bid[rows], snap.ask[rows], vega)
    assert_close(s.iv_half_spread, hs, rtol=1e-12, label="iv half spread")
    ok = s.code == "ok"
    assert_close(s.iv[ok], sig, atol=1e-12)
    assert_close(s.F, F, rtol=1e-12)
    assert_close(s.DF, DF, rtol=1e-15)


def test_half_spread_nan_when_quote_side_missing():
    """With the missing-quote filter disabled a node with a NaN bid keeps a NaN half spread (no
    plausible-looking number)."""
    T = 0.25
    K = np.array([90.0, 95.0, 100.0, 105.0, 110.0])
    base = bs_chain(100.0, 0.02, 0.0, 0.25, [T], K, rel_spread=0.02)
    bid = base.bid.copy()
    i = int(np.flatnonzero((base.K == 110.0) & (base.right == "call"))[0])
    bid[i] = np.nan
    snap = OptionChainSnapshot(base.asof, "SYN", 100.0, base.tau, base.K, base.right, bid, base.ask,
                               r=0.02, q=0.0, mid=base.mid)
    surf = build_surface(snap, filters={"drop_missing": False}, discount=DiscountCurve.flat(0.02),
                         forward="snapshot")
    s = surf.slices[0]
    j = int(np.flatnonzero(s.K == 110.0)[0])
    assert math.isnan(s.iv_half_spread[j])
    assert np.all(np.isfinite(np.delete(s.iv_half_spread, j)))
    assert_close(s.iv, 0.25, atol=1e-12)
