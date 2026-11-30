"""SABR density check: the spec §3.9 wing guard (contract SB10, §6.2 SB-G11; gate G5).

References computed in the test, independently of the library: the oracle's log-strike grid with a relative
central second difference of the undiscounted call at the oracle Hagan vol (``_p7_oracle.sabr.density_grid``),
its linear zero crossings / negative intervals and the brentq root K* of the oracle density; and an in-test
three-point second difference on the library's own grid using oracle prices.

Sources: Phase 7 contract §0.3 SB10, §0.5 (labels, typed warnings), §6.1, §6.2 SB-G11; spec
SPEC_DERIVATIVES_LAB §3.9; Hagan, Kumar, Lesniewski, Woodward (2014) parameters as commonly cited.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

#: SB-G11 negative-density set (f, T, alpha, beta, rho, nu)
NEG = (0.0325, 10.0, 0.0873, 0.7, -0.48, 0.47)
#: SB-G11 sets with no negative density over +/- 6 sd: (F, T, alpha, beta, rho, nu)
CLEAN = {"MS09": (0.05, 2.0, 0.03, 0.5, -0.3, 0.4), "equity_T1": (100.0, 1.0, 0.2, 1.0, -0.5, 0.5),
         "equity_T5": (100.0, 5.0, 0.2, 1.0, -0.5, 0.5), "equity_T2_high_nu": (100.0, 2.0, 0.2, 1.0, -0.7, 1.0)}


def _check(params, r=0.0, **kw):
    f, T, a, b, rho, nu = params
    return sabr.density_check(f, T, r, a, b, rho, nu, **kw)


def _three_point(K, C, r, T):
    hl, hr = np.diff(K)[:-1], np.diff(K)[1:]
    d2 = 2.0 * (hl * C[2:] - (hl + hr) * C[1:-1] + hr * C[:-2]) / (hl * hr * (hl + hr))
    return math.exp(r * T) * d2


@pytest.mark.replication
def test_sb_g11_negative_low_strike_wing_warns_once():
    f, T, a, b, rho, nu = NEG
    with pytest.warns(sabr.SABRDensityWarning) as rec:
        dc = _check(NEG)
    assert len([w for w in rec if issubclass(w.category, sabr.SABRDensityWarning)]) == 1
    assert dc.passed is False and dc.measure == "Q-model:sabr"
    k_star = O.density_root(f, T, a, b, rho, nu, 0.005, 0.012)
    assert np.all(dc.density[dc.K < k_star * (1 - 0.03)] < 0.0)
    assert np.all(dc.density[dc.K > k_star * (1 + 0.03)] > 0.0)
    assert len(dc.negative_intervals) == 1
    lo, hi = dc.negative_intervals[0]
    assert lo == pytest.approx(dc.K[0], rel=1e-15)
    # the upper end is the linear zero crossing between the last negative and first positive node
    neg = dc.K[dc.density < 0].max()
    pos = dc.K[dc.density > 0].min()
    assert neg < hi < pos and (pos - neg) / neg > 0.02
    assert_close(hi, k_star, rtol=1e-2, label="K* on n 401")
    assert dc.min_density < 0.0 and dc.K_at_min < k_star
    assert dc.diagnostics["n_negative"] == int(np.count_nonzero(dc.density < 0))
    assert dc.diagnostics["code"] == "negative_density"
    # density at K = f matches the oracle's FD density (both O(h^2) second differences)
    i = int(np.argmin(np.abs(dc.K - f)))
    assert dc.K[i] == pytest.approx(f, rel=1e-14)
    assert_close(dc.density[i], O.bl_density(np.array([f]), f, T, a, b, rho, nu)[0], rtol=1e-3, label="d(f)")


@pytest.mark.replication
def test_sb_g11_upper_end_on_a_fine_grid_is_the_oracle_root():
    f, T, a, b, rho, nu = NEG
    with pytest.warns(sabr.SABRDensityWarning):
        dc = _check(NEG, n=2001)
    k_star = O.density_root(f, T, a, b, rho, nu, 0.005, 0.012)
    assert_close(dc.negative_intervals[0][1], k_star, rtol=1e-3, label="K* n 2001")
    Ko, do = O.density_grid(f, T, a, b, rho, nu, n=2001)
    oracle_hi = O.negative_intervals(Ko, do)[0][1]
    assert_close(dc.negative_intervals[0][1], oracle_hi, rtol=1e-3, label="oracle interval end")


@pytest.mark.parametrize("name", list(CLEAN))
def test_sb_g11_sets_without_negative_density_pass_silently(name):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dc = _check(CLEAN[name])
    assert dc.passed is True and dc.negative_intervals == () and dc.min_density > 0.0
    Ko, do = O.density_grid(*CLEAN[name], n=401)
    assert do.min() > 0.0                                  # the oracle agrees
    assert dc.diagnostics["code"] == "ok"


def test_density_matches_an_in_test_three_point_difference_on_the_same_grid():
    """BL density e^{rT}∂²C/∂K² with oracle Black-76 prices on the library's own grid (r ≠ 0, quote strikes)."""
    F, T, a, b, rho, nu = CLEAN["equity_T1"]
    r = 0.03
    quotes = np.array([83.3, 97.1, 104.2, 131.0])
    dc = _check(CLEAN["equity_T1"], r=r, strikes=quotes)
    s = O.hagan_atm_vol(F, T, a, b, rho, nu) * math.sqrt(T)
    Kg = np.unique(np.concatenate([F * np.exp(np.linspace(-6 * s, 6 * s, 401)), quotes]))
    C = O.black76(F, Kg, T, r, O.hagan_vol(Kg, F, T, a, b, rho, nu), "call")
    assert_close(dc.K, Kg[1:-1], rtol=1e-15, label="grid")
    ref = _three_point(Kg, C, r, T)
    assert_close(dc.density, ref, rtol=1e-8, atol=1e-10 * ref.max(), label="density")
    assert np.all(np.isin(quotes, dc.K))
    assert dc.diagnostics["n_quote_strikes"] == 4 and dc.diagnostics["n_grid"] == Kg.size
    assert_close(dc.mass, 1.0, atol=5e-3, label="mass over +/- 6 sd")


def test_warn_false_reports_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        dc = _check(NEG, warn=False)
    assert dc.passed is False and dc.negative_intervals


def test_result_arrays_are_read_only_and_scalars_are_floats():
    dc = _check(CLEAN["MS09"])
    assert not dc.K.flags.writeable and not dc.density.flags.writeable
    assert type(dc.min_density) is float and type(dc.mass) is float and type(dc.K_at_min) is float
    with pytest.raises(AttributeError):
        dc.passed = False


def test_breakdown_at_the_money_gives_an_empty_failed_check():
    dc = sabr.density_check(100.0, 10.0, 0.0, 0.2, 1.0, -0.9, 1.5)
    assert dc.passed is False and dc.K.size == 0 and math.isnan(dc.min_density)
    assert dc.diagnostics["code"] == "hagan_expansion_breakdown"


@pytest.mark.parametrize("kw, name", [({"T": 0.0}, "T"), ({"F": -1.0}, "F"), ({"F": math.inf}, "F"),
                                      ({"r": math.nan}, "r"), ({"span": 0.0}, "span"), ({"n": 2}, "n"),
                                      ({"n": 401.0}, "n"), ({"warn": 1}, "warn"), ({"rho": 1.0}, "rho"),
                                      ({"alpha": 0.0}, "alpha"), ({"strikes": [0.05, -1.0]}, "strikes"),
                                      ({"alpha": np.array([0.03, 0.04])}, "alpha")])
def test_invalid_arguments_raise_naming_them(kw, name):
    args = dict(F=0.05, T=2.0, r=0.0, alpha=0.03, beta=0.5, rho=-0.3, nu=0.4)
    extra = {k: kw.pop(k) for k in ("span", "n", "warn", "strikes") if k in kw}
    args.update(kw)
    with pytest.raises(ValueError, match=name):
        sabr.density_check(**args, **extra)


def test_g10_regression_quote_strike_within_rounding_of_a_grid_node_is_merged():
    """G10 regression (defect found by B9 in the q_calibration notebook): a quote strike one ulp from the grid
    node K = F made a near-duplicate node pair whose second difference exploded (density +5062.8 / -5152.7,
    a spurious SABRDensityWarning, passed False). Nodes within rounding of each other are one strike: the
    check must equal the one without the extra strike (MS09 set, clean over +/- 6 sd)."""
    f, T, a, b, rho, nu = CLEAN["MS09"]
    ref = _check(CLEAN["MS09"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", sabr.SABRDensityWarning)
        dc = _check(CLEAN["MS09"], strikes=[np.nextafter(f, 0.0), np.nextafter(f, 1.0)])
    assert dc.passed is True and dc.negative_intervals == ()
    assert_close(dc.min_density, ref.min_density, rtol=1e-9)
    assert_close(dc.mass, ref.mass, rtol=1e-9)
