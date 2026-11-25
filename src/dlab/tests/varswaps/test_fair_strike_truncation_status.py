"""Fair strike on an expiry whose flat-edge truncation estimate is unavailable (review R1-PM-08,
cross-area to ``varswaps.fair_strike``).

``dlab.measures`` reports the status "truncation_unavailable" when ``wing_extrapolation=
"flat_edge_vol"`` and an edge implied vol fails: the extrapolated total is NaN while the model-free
strip itself is finite. The chain route of the fair strike raises on any non-"ok" status; its message
must say what went wrong for this status too (not the generic "see the term structure diagnostics").
The prices route returns a NaN fair strike whose reason carries the status and the edge.

Golden: a synthetic ``bs_chain`` (G11 market) with the 122.5 call mid planted above its upper bound
F·DF (so its implied vol has no solution); the default wing "none" on the same chain stays "ok".

Sources: Phase 5 interface contract §3.1 (status "NaN where status != 'ok'"), §4.4, §0.5 sweep rule;
review findings R1-PM-08 and its cross-area note 3.
"""
import math

import numpy as np
import pytest

from dlab.data import synthetic
from dlab.data.schemas import OptionChainSnapshot
from dlab.tests import _p5_oracle as O
from dlab.varswaps import fair_strike_from_chain, fair_strike_from_prices

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)


def _bad_edge_chain():
    """bs_chain with the 122.5 call mid at 200 (> F DF: above its upper bound, edge IV fails)."""
    ch = synthetic.bs_chain(S, R, Q, SIG, [T], np.arange(80.0, 125.0, 2.5))
    i = (ch.K == 122.5) & (ch.right == "call")
    return OptionChainSnapshot(ch.asof, ch.underlying, ch.S, ch.tau, ch.K, ch.right,
                               np.where(i, 199.0, ch.bid), np.where(i, 201.0, ch.ask),
                               r=ch.r, q=ch.q, mid=np.where(i, 200.0, ch.mid))


def test_chain_route_names_the_failed_edge_vol():
    with pytest.raises(ValueError) as err:
        fair_strike_from_chain(_bad_edge_chain(), tau=T, N_rem=126, wing_extrapolation="flat_edge_vol")
    msg = str(err.value)
    assert "truncation_unavailable" in msg
    assert "flat_edge_vol" in msg and "edge implied vol" in msg, msg
    assert "see the term structure diagnostics" not in msg


def test_chain_route_default_wing_is_unaffected():
    fs = fair_strike_from_chain(_bad_edge_chain(), tau=T, N_rem=126)
    assert math.isfinite(fs.var_points) and fs.diagnostics["mfiv_status"] == "ok"


def test_prices_route_reason_carries_the_status_and_the_edge():
    K = np.arange(85.0, 116.0, 1.0)
    C = np.asarray(O.black(F_G11, K, T, DF_G11, SIG, "call"), float)
    P = np.asarray(O.black(F_G11, K, T, DF_G11, SIG, "put"), float)
    C[-1] = F_G11 * DF_G11 + 1.0
    fs = fair_strike_from_prices(K, C, P, T_cal=T, F=F_G11, DF=DF_G11, N_rem=126,
                                 wing_extrapolation="flat_edge_vol")
    assert math.isnan(fs.var_points)
    reason = fs.diagnostics["reason"]
    assert reason.startswith("truncation_unavailable:"), reason
    assert "above_upper_bound" in reason
    assert fs.diagnostics["mfiv_status"] == "truncation_unavailable"
