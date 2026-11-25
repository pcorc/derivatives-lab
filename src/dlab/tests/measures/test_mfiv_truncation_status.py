"""Status of an extrapolated total that is NaN (review R1-PM-08; contract §3.1 "implied_variance NaN
where status != 'ok'", §0.5 sweep rule, V6).

With ``wing_extrapolation="flat_edge_vol"`` an edge implied vol that fails (a NaN code of
``implied_vol``) makes the truncation estimate NaN, hence the extrapolated total NaN. Pre-fix the
status stayed "ok" (term structure: status ["ok"], implied_variance [nan]). The status is now
"truncation_unavailable" (appended to ``MFIV_STATUS``, a reported deviation like
"forward_unavailable"), with a ``nan_reason`` naming the edge; under the default wing "none" the
model-free strip is unaffected and stays "ok".
"""
import math

import numpy as np
import pytest

from dlab import measures
from dlab.data import synthetic
from dlab.data.schemas import OptionChainSnapshot
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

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


def test_status_code_is_listed():
    assert "truncation_unavailable" in measures.MFIV_STATUS
    assert measures.MFIV_STATUS[:7] == ("ok", "forward_not_bracketed", "too_few_strikes",
                                        "nan_in_strip", "no_quotes", "parity_breach",
                                        "forward_unavailable")


def test_term_structure_nan_total_has_a_non_ok_status():
    ts = measures.mfiv_term_structure(_bad_edge_chain(), wing_extrapolation="flat_edge_vol")
    assert list(ts.status) == ["truncation_unavailable"]
    assert math.isnan(ts.implied_variance[0]) and math.isnan(ts.total_variance[0])
    res = ts.results[0]
    assert res is not None                                     # the strip itself is informative
    assert math.isfinite(res.strip_variance) and math.isnan(res.truncation_estimate)
    assert "hi" in res.diagnostics["truncation_reason"]
    assert "hi" in res.diagnostics["nan_reason"]
    assert ts.diagnostics["status_counts"] == {"truncation_unavailable": 1}
    for s in ts.status:
        assert s in measures.MFIV_STATUS


def test_default_wing_keeps_ok_on_the_same_chain():
    ts = measures.mfiv_term_structure(_bad_edge_chain())
    assert list(ts.status) == ["ok"]
    res = ts.results[0]
    assert_close(ts.implied_variance[0], res.strip_variance, rtol=1e-15)
    assert math.isnan(res.truncation_estimate)                 # reported, not used


def test_array_path_status_and_reason():
    K = np.arange(85.0, 116.0, 1.0)
    C = np.asarray(O.black(F_G11, K, T, DF_G11, SIG, "call"), float)
    P = np.asarray(O.black(F_G11, K, T, DF_G11, SIG, "put"), float)
    C[-1] = F_G11 * DF_G11 + 1.0
    ext = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11,
                                    wing_extrapolation="flat_edge_vol")
    assert math.isnan(ext.implied_variance)
    assert ext.diagnostics["status"] == "truncation_unavailable"
    assert "above_upper_bound" in ext.diagnostics["nan_reason"]
    none = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    assert none.diagnostics["status"] == "ok" and none.diagnostics["nan_reason"] is None
    # a NaN strip keeps nan_in_strip (it takes precedence)
    C[3] = np.nan
    P[3] = np.nan
    both = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11,
                                     wing_extrapolation="flat_edge_vol")
    assert both.diagnostics["status"] == "nan_in_strip"


def test_interpolation_refuses_the_status():
    ts = measures.mfiv_term_structure(_bad_edge_chain(), wing_extrapolation="flat_edge_vol")
    with pytest.raises(ValueError, match="truncation_unavailable"):
        measures.interpolate_total_variance(ts, T)
