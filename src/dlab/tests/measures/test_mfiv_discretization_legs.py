"""Discretization estimate when a K0 leg is missing, and its documented phase bound (review
R1-PM-01, R1-PM-03; contract §3.2, V6; ERRATA HP-20, VS-14).

The Richardson pair is the strip on the odd sub-grid Ko and on Ko[::2]. The coarse grid picks its
own K0 (the largest coarse strike <= F). When the fine K0 sits at an odd index of Ko, the coarse
K0 is the strike below it, whose call is in the money: an OTM-only chain (vendor chains, or ITM rows
removed by ``filter_quotes``) has no quote there. Before the fix the chain path averaged nothing
(put alone) and the estimate came out with the wrong sign and no flag; the array path returned NaN
with reason "nan_in_strip" while the strip was finite. A missing leg at a K0 of the Richardson pair
is now completed by parity at the exogenous (F, DF) (for the pair only), and a one-sided fine K0
(chain flag ``k0_one_sided``) adds its exact offset back, so the estimate tracks the signed error
of the reported strip.

Goldens: true split = strip - covered-cell quad (``_p5_oracle.mfiv_error_split``, cross-checked by
the fixer's own scipy-quad script: +8.5334e-4 on arange(55, 201, 5)); the contract Richardson on
full legs is ``_p5_oracle.richardson_discretization``; one-sided strips by
``_p5_oracle.strip_parts``.
"""
import math

import numpy as np
import pytest

from dlab import measures
from dlab.data import synthetic
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)

#: documented phase bound of the estimate (module Limitations): est/true in [LO, HI(dK)] on G11
RATIO_LO = 0.99
RATIO_HI = {5.0: 1.25, 1.0: 1.05}


def _black(K):
    return (np.asarray(O.black(F_G11, K, T, DF_G11, SIG, "call"), float),
            np.asarray(O.black(F_G11, K, T, DF_G11, SIG, "put"), float))


def _true_disc(K):
    return O.mfiv_error_split(K, S, T, R, Q, SIG)["discretization"]


def _otm_only(chain, k0):
    """Drop the ITM legs (calls below K0, puts above K0); both legs at K0 stay."""
    itm = ((chain.right == "call") & (chain.K < k0)) | ((chain.right == "put") & (chain.K > k0))
    return chain.subset(~itm)


# ------------------------------------------------------------------ R1-PM-01: chain path, coarse K0
def test_otm_only_chain_estimate_has_the_right_sign_and_matches_full_legs():
    """arange(55, 201, 5): fine K0 = 100 is at an odd index of Ko = K[:-1], so the coarse K0 is 95,
    whose ITM call is not quoted. Pre-fix: -3.835e-3 (wrong sign), no flag, reason None."""
    K = np.arange(55.0, 201.0, 5.0)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    full = measures.mfiv_term_structure(chain).results[0]
    otm = measures.mfiv_term_structure(_otm_only(chain, 100.0)).results[0]
    assert_close(otm.strip_variance, full.strip_variance, rtol=1e-14, label="same strip")
    assert "k0_one_sided" not in otm.diagnostics["flags"]
    assert otm.diagnostics["discretization_reason"] is None
    true = _true_disc(K)
    assert true > 0.0
    est = otm.discretization_estimate
    assert est > 0.0, est
    C, P = _black(K)
    assert_close(est, O.richardson_discretization(K, C, P, F_G11, T, DF=DF_G11), rtol=1e-9,
                 label="contract Richardson on full legs (oracle)")
    assert RATIO_LO <= est / true <= RATIO_HI[5.0], est / true
    assert_close(est, full.discretization_estimate, rtol=1e-9, label="OTM-only vs full chain")
    legs = otm.diagnostics["discretization_parity_legs"]
    assert len(legs) == 1 and legs[0]["leg"] == "call"
    assert_close(legs[0]["K"], 95.0, rtol=1e-15)
    assert full.diagnostics["discretization_parity_legs"] == ()


def test_otm_only_chain_estimate_unchanged_when_the_coarse_grid_keeps_k0():
    """arange(50, 201, 5): K0 = 100 is on the coarse grid, so no leg is completed."""
    K = np.arange(50.0, 201.0, 5.0)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    full = measures.mfiv_term_structure(chain).results[0]
    otm = measures.mfiv_term_structure(_otm_only(chain, 100.0)).results[0]
    assert_close(otm.discretization_estimate, full.discretization_estimate, rtol=1e-12)
    assert otm.diagnostics["discretization_parity_legs"] == ()
    assert_close(otm.discretization_estimate, _true_disc(K), rtol=0.05, label="contract 5% row")


# ------------------------------------------------------------------ R1-PM-01: array path
@pytest.mark.parametrize("lo", [55.0, 52.5])
def test_otm_only_arrays_give_a_finite_estimate_not_nan_in_strip(lo):
    """mfiv_from_prices with NaN for the ITM legs (allowed: NaN = missing). Pre-fix: estimate NaN
    with reason "nan_in_strip" although status is "ok" and the strip finite."""
    K = np.arange(lo, 201.0, 5.0)
    C, P = _black(K)
    i0 = int(np.searchsorted(K, F_G11, side="right")) - 1
    Cn = np.where(np.arange(K.size) < i0, np.nan, C)
    Pn = np.where(np.arange(K.size) > i0, np.nan, P)
    otm = measures.mfiv_from_prices(K, Cn, Pn, T=T, F=F_G11, DF=DF_G11)
    full = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    assert otm.diagnostics["status"] == "ok" and math.isfinite(otm.strip_variance)
    assert otm.diagnostics["discretization_reason"] is None
    assert math.isfinite(otm.discretization_estimate)
    assert_close(otm.discretization_estimate,
                 O.richardson_discretization(K, C, P, F_G11, T, DF=DF_G11), rtol=1e-9,
                 label="contract Richardson on full legs (oracle)")
    assert_close(otm.discretization_estimate, full.discretization_estimate, rtol=1e-9)
    true = _true_disc(K)
    assert RATIO_LO <= otm.discretization_estimate / true <= RATIO_HI[5.0]
    legs = otm.diagnostics["discretization_parity_legs"]
    assert len(legs) == 1 and legs[0]["leg"] == "call"
    assert_close(legs[0]["K"], K[i0] - 5.0, rtol=1e-15, label="the coarse K0, one strike below")


def test_nan_strip_still_reports_nan_in_strip():
    """A NaN selected price makes the strip NaN: the estimate is NaN with reason nan_in_strip."""
    K = np.arange(50.0, 201.0, 5.0)
    C, P = _black(K)
    P[3] = np.nan
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    assert res.diagnostics["status"] == "nan_in_strip"
    assert math.isnan(res.discretization_estimate)
    assert res.diagnostics["discretization_reason"] == "nan_in_strip"


# ------------------------------------------------------------------ one-sided fine K0 (chain path)
@pytest.mark.parametrize("missing, sign", [("call", -1.0), ("put", +1.0)])
def test_one_sided_fine_k0_estimate_tracks_the_reported_strip(missing, sign):
    """Chain with one K0 leg missing (flag k0_one_sided): the strip uses the other leg alone, which
    shifts it by sign * (dK/T)(F - K0)/K0^2 (= -1.511e-3 put-only, the true error becomes
    -6.58e-4). Pre-fix the estimate was +3.5e-4 (wrong sign) for the put-only case."""
    K = np.arange(50.0, 201.0, 5.0)
    chain = synthetic.bs_chain(S, R, Q, SIG, [T], K)
    gone = (chain.K == 100.0) & (chain.right == missing)
    res = measures.mfiv_term_structure(chain.subset(~gone)).results[0]
    assert "k0_one_sided" in res.diagnostics["flags"]
    C, P = _black(K)
    i0 = int(np.flatnonzero(K == 100.0)[0])
    C1, P1 = C.copy(), P.copy()
    if missing == "call":
        C1[i0] = P[i0]                                     # oracle average = the put alone
    else:
        P1[i0] = C[i0]
    one_sided = O.strip_parts(K, C1, P1, F_G11, T, DF=DF_G11)["var"]
    full = O.strip_parts(K, C, P, F_G11, T, DF=DF_G11)["var"]
    offset = one_sided - full
    assert_close(offset, sign * (5.0 / T) * (F_G11 - 100.0) / 100.0**2, rtol=1e-9, label="offset")
    assert_close(res.strip_variance, one_sided, rtol=1e-12, label="reported strip")
    true = one_sided - O.mfiv_error_split(K, S, T, R, Q, SIG)["cells"]
    expected = O.richardson_discretization(K, C, P, F_G11, T, DF=DF_G11) + offset
    assert_close(res.discretization_estimate, expected, rtol=1e-9, label="Richardson + offset")
    assert np.sign(res.discretization_estimate) == np.sign(true)
    assert abs(res.discretization_estimate - true) <= 0.05 * abs(_true_disc(K))
    legs = res.diagnostics["discretization_parity_legs"]
    assert [d["leg"] for d in legs] == [missing]


# ------------------------------------------------------------------ R1-PM-03: phase bound
@pytest.mark.parametrize("K, dk", [
    (np.arange(55.0, 201.0, 5.0), 5.0),          # reviewer's grid: 1.142
    (np.arange(56.25, 207.0, 5.0), 5.0),         # worst phase of the fixer's sweep: 1.206
    (np.arange(57.5, 198.0, 5.0), 5.0),          # K0 on the coarse grid, F 4.01 above it: 1.102
    (np.arange(50.5, 201.0, 1.0), 1.0),          # dK 1 worst phase: 1.040
])
def test_discretization_estimate_phase_bound_is_pinned(K, dk):
    """The contract Richardson over-states the true error on phase-unfavourable grids (the K0 node
    cell and the second-order ATM term carry a K0-dependent O(dK^3) part). Documented bound on G11:
    0.99 <= est/true <= 1.25 at dK 5 (sweep max 1.206), <= 1.05 at dK 1 (sweep max 1.040)."""
    C, P = _black(K)
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    true = _true_disc(K)
    ratio = res.discretization_estimate / true
    assert RATIO_LO <= ratio <= RATIO_HI[dk], ratio
    assert_close(res.discretization_estimate,
                 O.richardson_discretization(K, C, P, F_G11, T, DF=DF_G11), rtol=1e-9)
