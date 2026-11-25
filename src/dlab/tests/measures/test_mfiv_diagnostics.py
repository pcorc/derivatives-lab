"""MFIV truncation and discretization diagnostics (contract §3.2, §3.4 G17; ERRATA HP-20, VS-14).

The "true" split comes from ``_p5_oracle.mfiv_error_split`` (quad over the covered cells and over
(0, inf) on the oracle's own BS prices); the estimator references from the oracle's independent
``flat_edge_truncation`` and ``richardson_discretization``.
"""
import math

import numpy as np
import pytest
from scipy import integrate

from dlab import measures
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_G11 = O.GOLDENS["G11"].values["F"]
DF_G11 = math.exp(-R * T)
G17 = O.GOLDENS["G17"].values


def _skew(k):
    return float(np.clip(0.2 - 0.15 * math.log(k / F_G11), 0.08, 0.8))


def _prices(K, sigma=SIG):
    K = np.asarray(K, float)
    s = np.array([sigma(k) for k in K]) if callable(sigma) else sigma
    return O.bs(S, K, T, R, s, Q, "call"), O.bs(S, K, T, R, s, Q, "put")


def _mfiv(K, sigma=SIG, **kw):
    C, P = _prices(K, sigma)
    return measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11, **kw)


# --------------------------------------------------------------------------- truncation estimate
@pytest.mark.parametrize("grid", [(85.0, 116.0, 1.0), (50.0, 200.0, 5.0), (60.0, 160.0, 2.0)])
def test_truncation_estimate_flat_equals_true_g17(grid):
    """Flat vol: the flat-edge-IV estimate equals the true truncation (rtol 1e-6; [H] estimator,
    exact under flat vol). True value from the oracle split; estimator reference G17."""
    K = np.arange(*grid)
    res = _mfiv(K)
    split = O.mfiv_error_split(K, S, T, R, Q, SIG)
    assert res.truncation_estimate < 0.0
    assert_close(res.truncation_estimate, split["truncation"], rtol=1e-6, label="vs true")
    assert_close(res.truncation_estimate, G17[grid]["flat_edge"], rtol=1e-6, label="vs oracle estimator")
    assert res.diagnostics["edge_iv"]["lo"]["code"] in ("ok", "low_vega")
    assert_close(res.diagnostics["edge_iv"]["lo"]["sigma"], SIG, rtol=1e-9)
    assert_close(res.diagnostics["edge_iv"]["hi"]["sigma"], SIG, rtol=1e-9)
    assert res.diagnostics["truncation_reason"] is None


def test_edge_iv_low_vega_is_usable():
    """V6: on arange(20, 400, .5) both edge prices (put 4.1e-31, call 4.8e-22) invert as low_vega;
    the estimate is finite (~ -6.6e-26), flagged edge_iv_low_vega, and flat_edge_vol leaves the
    variance equal to the strip (atol 1e-12), relabelled "Q-model:bs_flat_edge"."""
    K = np.arange(20.0, 400.0, 0.5)
    C, P = _prices(K)
    assert P[0] < 1e-30 and C[-1] < 1e-21
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11, wing_extrapolation="flat_edge_vol")
    edge = res.diagnostics["edge_iv"]
    assert edge["lo"]["code"] == "low_vega" and edge["hi"]["code"] == "low_vega"
    assert res.diagnostics["flags"].count("edge_iv_low_vega") == 1        # one entry, both edges
    assert math.isfinite(res.truncation_estimate) and res.truncation_estimate <= 0.0
    assert_close(res.truncation_estimate, G17[(20.0, 400.0, 0.5)]["flat_edge"], atol=1e-12)
    assert_close(res.implied_variance, res.strip_variance, atol=1e-12)
    assert res.measures["implied_variance"] == ("Q-model:bs_flat_edge",)
    assert res.measures["implied_vol"] == ("Q-model:bs_flat_edge",)
    assert res.measures["strip_variance"] == ("Q-model-free",)
    assert res.wing_extrapolation == "flat_edge_vol"


def test_edge_iv_nan_code_gives_nan_estimate_and_reason():
    """An edge price above its no-arbitrage upper bound (call >= F DF): truncation_estimate NaN with
    ``truncation_reason`` naming the edge and the code; the strip itself is still computed."""
    K = np.arange(85.0, 116.0, 1.0)
    C, P = _prices(K)
    C[-1] = F_G11 * DF_G11 + 1.0
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    assert math.isnan(res.truncation_estimate)
    reason = res.diagnostics["truncation_reason"]
    assert "hi" in reason and "above_upper_bound" in reason
    assert_close(res.strip_variance, O.strip(K, C, P, F_G11, T, R)[0], rtol=1e-13)
    assert_close(res.implied_variance, res.strip_variance, rtol=1e-15)   # wing "none": model-free
    ext = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11, wing_extrapolation="flat_edge_vol")
    assert math.isnan(ext.implied_variance)
    # the lower edge: a put above K e^{-rT}
    C2, P2 = _prices(K)
    P2[0] = K[0] * DF_G11 + 1.0
    res2 = measures.mfiv_from_prices(K, C2, P2, T=T, F=F_G11, DF=DF_G11)
    assert math.isnan(res2.truncation_estimate)
    assert "lo" in res2.diagnostics["truncation_reason"]


def test_edge_price_at_lower_bound_zeroes_that_wing():
    """at_lower_bound (an OTM edge price of 0): that wing is 0, flag edge_price_at_bound; the other
    wing is the flat-edge integral (in-test quad on the oracle's Black price)."""
    K = np.arange(85.0, 116.0, 1.0)
    C, P = _prices(K)
    P[0] = 0.0
    res = measures.mfiv_from_prices(K, C, P, T=T, F=F_G11, DF=DF_G11)
    assert res.diagnostics["edge_iv"]["lo"]["code"] == "at_lower_bound"
    assert "edge_price_at_bound" in res.diagnostics["flags"]
    k_hi = K[-1] + 0.5 * (K[-1] - K[-2])
    hi = integrate.quad(lambda k: O.black(F_G11, k, T, DF_G11, SIG, "call") / k**2, k_hi, math.inf,
                        limit=800, epsabs=1e-16)[0]
    assert_close(res.truncation_estimate, -2.0 / (T * DF_G11) * hi, rtol=1e-6)


def test_truncation_skew_sign_and_magnitude():
    """[H] estimator on a skew sigma(K) = clip(.2 - .15 ln(K/F), .08, .8), arange(85, 116, 1): true
    -6.124e-3, estimate -5.373e-3 (documented underestimate): sign and order of magnitude only;
    the estimator itself matches the oracle's flat-edge integral (rtol 1e-6)."""
    K = np.arange(85.0, 116.0, 1.0)
    res = _mfiv(K, _skew)
    true = O.mfiv_error_split(K, S, T, R, Q, _skew)["truncation"]
    assert_close(true, G17["skew_85_116_1"]["truncation"], rtol=1e-6)
    assert res.truncation_estimate < 0.0 and true < 0.0
    assert 0.1 < res.truncation_estimate / true < 10.0
    assert abs(res.truncation_estimate) < abs(true)
    assert_close(res.truncation_estimate, G17["skew_85_116_1"]["flat_edge"], rtol=1e-6)


# --------------------------------------------------------------------------- discretization
@pytest.mark.parametrize("grid", [(50.0, 200.0, 5.0), (60.0, 160.0, 2.0), (20.0, 400.0, 0.5)])
def test_discretization_estimate_within_5pct_of_true_g17(grid):
    """Edge-consistent Richardson [X]: within 5% of the true discretization error (oracle split);
    equal to the oracle's independent Richardson (rtol 1e-9)."""
    K = np.arange(*grid)
    res = _mfiv(K)
    true = G17[grid]["discretization"]
    if grid != (20.0, 400.0, 0.5):
        assert_close(O.mfiv_error_split(K, S, T, R, Q, SIG)["discretization"], true, rtol=1e-6)
    assert res.discretization_estimate > 0.0
    assert_close(res.discretization_estimate, true, rtol=0.05, label="vs true")
    assert_close(res.discretization_estimate, G17[grid]["richardson"], rtol=1e-9, label="vs oracle")
    C, P = _prices(K)
    assert_close(res.discretization_estimate, O.richardson_discretization(K, C, P, F_G11, T, DF=DF_G11),
                 rtol=1e-9)


def test_discretization_narrow_grid_same_sign_factor_two():
    """[85, 116) dK 1: true +3.743e-5 vs estimate +2.33e-5: same sign, within a factor 2. The raw
    Richardson without the edge term (+1.636e-4, mixing in truncation) is never reported."""
    K = np.arange(85.0, 116.0, 1.0)
    res = _mfiv(K)
    true = G17[(85.0, 116.0, 1.0)]["discretization"]
    assert res.discretization_estimate > 0.0
    assert 0.5 < res.discretization_estimate / true < 2.0
    assert_close(res.discretization_estimate, G17[(85.0, 116.0, 1.0)]["richardson"], rtol=1e-9)
    C, P = _prices(K)
    raw = (O.strip(K[::2], C[::2], P[::2], F_G11, T, R)[0] - O.strip(K, C, P, F_G11, T, R)[0]) / 3.0
    assert raw > 1e-4
    assert abs(res.discretization_estimate - raw) > 1e-4


def test_discretization_even_grid_forward_in_last_cell():
    """arange(85, 103, 1) (18 strikes; F = 101.51 > K[-2] = 101): the sub-grid is K[1:] (dropping
    the last strike would remove the only strike >= F); finite estimate; never the bracketing
    ValueError (G17 even-grid value)."""
    K = np.arange(85.0, 103.0, 1.0)
    assert K.size == 18 and K[-2] < F_G11 <= K[-1]
    res = _mfiv(K)
    assert res.diagnostics["discretization_subgrid"] == "K[1:]"
    assert math.isfinite(res.discretization_estimate)
    assert_close(res.discretization_estimate, G17["even_85_103_1_richardson"], rtol=1e-9)
    K2 = np.arange(85.0, 121.0, 1.0)                     # even, F <= K[-2]: K[:-1]
    assert K2.size % 2 == 0
    assert _mfiv(K2).diagnostics["discretization_subgrid"] == "K[:-1]"
    assert _mfiv(np.arange(85.0, 120.0, 1.0)).diagnostics["discretization_subgrid"] == "K"


@pytest.mark.parametrize("n", [5, 6, 7, 8])
def test_discretization_subgrid_too_small(n):
    """Fewer than 5 sub-grid strikes: NaN with reason subgrid_too_small (strip unaffected)."""
    K = 98.0 + 2.0 * np.arange(n)
    res = _mfiv(K)
    assert math.isnan(res.discretization_estimate)
    assert res.diagnostics["discretization_reason"] == "subgrid_too_small"
    assert math.isfinite(res.strip_variance)
    assert math.isfinite(_mfiv(98.0 + 2.0 * np.arange(9)).discretization_estimate)


def test_nonuniform_grid_is_computed_and_flagged():
    K = np.concatenate([np.arange(60.0, 100.0, 2.0), np.arange(100.0, 160.0, 5.0)])
    res = _mfiv(K)
    assert "nonuniform_grid" in res.diagnostics["flags"]
    assert math.isfinite(res.discretization_estimate)
    C, P = _prices(K)
    assert_close(res.discretization_estimate, O.richardson_discretization(K, C, P, F_G11, T, DF=DF_G11),
                 rtol=1e-9)
    assert "nonuniform_grid" not in _mfiv(np.arange(60.0, 160.0, 2.0)).diagnostics["flags"]


def test_diagnostics_reported_separately_under_both_wing_policies():
    """Truncation and discretization estimates are always reported, separately (HP-20, V6);
    flat_edge_vol adds only the truncation estimate and relabels (contract §3.2)."""
    K = np.arange(85.0, 116.0, 1.0)
    none = _mfiv(K)
    ext = _mfiv(K, wing_extrapolation="flat_edge_vol")
    for r in (none, ext):
        assert math.isfinite(r.truncation_estimate) and math.isfinite(r.discretization_estimate)
    assert_close(ext.truncation_estimate, none.truncation_estimate, rtol=1e-15)
    assert_close(ext.discretization_estimate, none.discretization_estimate, rtol=1e-15)
    assert_close(ext.implied_variance, none.strip_variance - none.truncation_estimate, rtol=1e-15)
    assert none.measures["implied_variance"] == ("Q-model-free",)
    assert ext.measures["implied_variance"] == ("Q-model:bs_flat_edge",)
    assert ext.measures["discretization_estimate"] == ("Q-model-free",)
    out = measures.model_free_implied_variance(K, _prices(K)[0], S, T, R, Q,
                                               wing_extrapolation="flat_edge_vol")
    assert out["measure"] == "Q-model:bs_flat_edge"
    assert_close(out["implied_variance"], out["result"].strip_variance - out["result"].truncation_estimate,
                 rtol=1e-15)
