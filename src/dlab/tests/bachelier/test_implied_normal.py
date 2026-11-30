"""Normal (Bachelier) implied volatility (Phase 8 contract §2.2 BA-G12 … BA-G14; builder B1, gate G1a).

Round trips price -> sigma_n -> price on the BA-G12 lattice (``_p8_oracle.bachelier.iv_lattice_cells``), with the
input prices from the oracle's closed form (``price_erfcx``) and the recovered sigma compared with the generating
sigma and with the oracle's scalar Brent inversion (``implied_normal_vol_brent``); ATM closed forms (BA-G13);
reason codes and R1 shapes (BA-G14).

Sources: SPEC_bachelier_1900 §3.4, §6.2, §9.3; catalog BA.C04; ERRATA BA-18; contract §0.3 BA7, §2.1, §2.2.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O
from dlab.vol import implied
from dlab.vol.implied import NORMAL_REASON_CODES, implied_normal_vol


def _lattice():
    cells = O.iv_lattice_cells()
    F, K, T, s, r = (np.array(c) for c in zip(*cells))
    d = np.array([dd for _F in O.IV_LATTICE["F"] for dd in O.IV_LATTICE["d"]
                  for _T in O.IV_LATTICE["T"] for _s in O.IV_LATTICE["sigma_n"] for _r in O.IV_LATTICE["right"]])
    w = np.where(r == "call", 1.0, -1.0)
    p = np.array([O.price_erfcx(*c) for c in cells])
    return F, K, T, s, r, d, w, p


def test_ba_g12_round_trip_on_the_lattice():
    F, K, T, s, r, d, w, p = _lattice()
    assert p.size == 1056
    iv, info = implied_normal_vol(p, F, K, T, r, return_info=True)
    assert iv.shape == (1056,) and set(np.unique(info["code"])) <= set(NORMAL_REASON_CODES)
    # price round trip (prices from the oracle at the recovered sigma)
    back = np.array([O.price_erfcx(f, k, t, v, rr) for f, k, t, v, rr in zip(F, K, T, iv, r)])
    scale = np.maximum(1.0, np.maximum(np.abs(F), np.abs(K)))
    assert np.all(np.abs(back - p) <= 1e-10 * np.abs(p) + 1e-14 * scale), np.max(np.abs(back - p))
    wd = w * d                                   # > 0 in the money, < 0 out of the money
    otm = (wd <= 0.0) & (np.abs(d) <= 6.0)
    itm3 = (wd > 0.0) & (np.abs(d) <= 3.0)
    itm6 = (wd > 0.0) & (np.abs(d) > 3.0) & (np.abs(d) <= 6.0)
    assert_close(iv[otm], s[otm], rtol=1e-8, label="OTM |d| <= 6")
    assert_close(iv[itm3], s[itm3], rtol=1e-8, label="ITM |d| <= 3")
    assert_close(iv[itm6], s[itm6], rtol=1e-6, label="ITM 3 < |d| <= 6")
    assert np.all(info["code"][np.abs(d) <= 6.0] == "ok")
    far_itm = (wd > 0.0) & (np.abs(d) > 6.0)
    assert set(np.unique(info["code"][far_itm])) <= {"ok", "low_vega", "at_lower_bound"}
    # the deep OTM side keeps relative accuracy (log-space solve)
    far_otm = (wd < 0.0) & (np.abs(d) > 6.0)
    assert_close(iv[far_otm], s[far_otm], rtol=1e-8, label="OTM |d| = 12")
    assert np.all(info["code"][far_otm] == "ok")


def test_ba_g12_agrees_with_the_oracle_brent_inversion():
    F, K, T, s, r, d, w, p = _lattice()
    sel = np.random.default_rng(20261130).permutation(p.size)[:200]
    iv = implied_normal_vol(p[sel], F[sel], K[sel], T[sel], r[sel])
    for j, i in enumerate(sel):
        ref, code = O.implied_normal_vol_brent(float(p[i]), float(F[i]), float(K[i]), float(T[i]), str(r[i]))
        if abs(d[i]) <= 3.0 or w[i] * d[i] <= 0.0:
            assert_close(iv[j], ref, rtol=1e-9, label=f"cell {i} {code}")


def test_ba_g13_atm_closed_forms():
    iv, info = implied_normal_vol(0.3989422804014327, 0.0, 0.0, 1.0, return_info=True)
    assert_close(iv, 1.0, rtol=1e-14)
    assert info["method"] == "atm" and info["code"] == "ok"
    ev = O.recompute("BA-G13")
    DF = math.exp(-0.05 * 2.0)
    iv = implied_normal_vol(ev["discounted_price"], 1.0, 1.0, 2.0, discount_factor=DF)
    assert_close(iv, 0.3, rtol=1e-14)
    assert_close(iv, ev["discounted_sigma"], rtol=1e-14)
    assert_close(ev["discounted_price"], 0.15314995381804053, rtol=1e-14)


def test_discount_factor_round_trip_off_the_money():
    DF = math.exp(-0.03 * 1.7)
    F, K, T, s = 101.0, 97.0, 1.7, 14.0
    for right in ("call", "put"):
        p = O.price_erfcx(F, K, T, s, right, DF)
        iv, info = implied_normal_vol(p, F, K, T, right, discount_factor=DF, return_info=True)
        assert_close(iv, s, rtol=1e-12)
        assert info["code"] == "ok" and info["method"] in ("newton", "brent")
        assert_close(info["vega"], DF * math.sqrt(T) * float(O.phi((F - K) / (s * math.sqrt(T)))), rtol=1e-10)
        assert abs(info["price_residual"]) <= 1e-12 * p


def test_ba_g14_reason_codes():
    F, K, T = 1.0, 0.8, 1.0
    intrinsic = F - K          # the computed intrinsic (0.19999999999999996); "== DF * intrinsic" is exact
    iv, info = implied_normal_vol(np.array([intrinsic - 1e-3, intrinsic, intrinsic - 1e-16, 0.05, np.nan, 0.3]),
                                  F, K, np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0]),
                                  ["call", "call", "call", "put", "call", "call"], return_info=True)
    assert list(info["code"]) == ["below_lower_bound", "at_lower_bound", "at_lower_bound", "ok", "nan_input",
                                  "expired"]
    assert math.isnan(iv[0]) and iv[1] == 0.0 and iv[2] == 0.0 and math.isnan(iv[4]) and math.isnan(iv[5])
    assert [info["method"][i] for i in (0, 1, 2, 4, 5)] == ["none", "bound", "bound", "none", "none"]
    assert info["method"][3] in ("newton", "brent")
    assert info["vega"][1] == 0.0 and math.isnan(info["vega"][0])
    # the put at 0.05 is OTM: recovered against the oracle Brent inversion
    ref, _ = O.implied_normal_vol_brent(0.05, F, K, T, "put")
    assert_close(iv[3], ref, rtol=1e-11)
    assert NORMAL_REASON_CODES == ("ok", "low_vega", "at_lower_bound", "below_lower_bound", "expired", "nan_input",
                                   "no_convergence")
    assert "REASON_CODES" in implied.__all__ and implied.REASON_CODES["ok"]   # implied_vol's table untouched


def test_ba_g14_r1_shapes_incl_info():
    out = implied_normal_vol(0.1, 0.0, 0.0, 1.0)
    assert isinstance(out, float)
    out, info = implied_normal_vol(0.1, 0.0, 0.0, 1.0, return_info=True)
    assert isinstance(info["code"], str) and isinstance(info["iterations"], int)
    assert isinstance(info["vega"], float) and isinstance(info["method"], str)
    one, info = implied_normal_vol([0.1], 0.0, 0.0, 1.0, return_info=True)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    for key in ("code", "iterations", "method", "vega", "price_residual"):
        assert info[key].shape == (1,), key
    grid = implied_normal_vol(np.full((2, 3), 0.3), np.array([0.0, 0.1, -0.1]), 0.0, np.array([[1.0], [2.0]]),
                              ["call", "put", "call"])
    assert grid.shape == (2, 3) and np.all(np.isfinite(grid))
    assert implied_normal_vol(np.array([]), 0.0, 0.0, 1.0).shape == (0,)


def test_vectorized_equals_elementwise():
    F, K, T, s, r, d, w, p = _lattice()
    sel = slice(0, 1056, 37)
    vec = implied_normal_vol(p[sel], F[sel], K[sel], T[sel], r[sel])
    one = np.array([implied_normal_vol(float(a), float(b), float(c), float(e), str(f))
                    for a, b, c, e, f in zip(p[sel], F[sel], K[sel], T[sel], r[sel])])
    assert np.array_equal(np.isnan(vec), np.isnan(one))
    fin = np.isfinite(one)
    assert_close(vec[fin], one[fin], rtol=1e-15, atol=1e-300)


def test_tiny_and_subnormal_time_values_are_solved_or_flagged():
    # deep OTM call: d = -30 is a well-conditioned relative problem; the price is ~1e-199
    p = O.price_quad(-30.0, 0.0, 1.0, 1.0)
    iv, info = implied_normal_vol(p, -30.0, 0.0, 1.0, return_info=True)
    assert_close(iv, 1.0, rtol=1e-11)
    assert info["code"] == "ok"
    iv, info = implied_normal_vol(5e-320, -30.0, 0.0, 1.0, return_info=True)
    assert info["code"] == "low_vega" and np.isfinite(iv) and iv > 0.0


def test_huge_sigma_has_no_cap():
    p = O.price_erfcx(0.0, 1.0, 1.0, 1e6)
    assert_close(implied_normal_vol(p, 0.0, 1.0, 1.0), 1e6, rtol=1e-12)


@pytest.mark.parametrize("bad", [{"tol": 0.0}, {"tol": 1e-3}, {"tol": True}, {"max_iter": 0}, {"max_iter": True},
                                 {"return_info": "yes"}])
def test_bad_options_raise(bad):
    with pytest.raises(ValueError):
        implied_normal_vol(0.1, 0.0, 0.0, 1.0, **bad)


@pytest.mark.parametrize("F, K, sn", [(1e6, 1e6 + 5e-9, 1e-7), (1.0, 1.0 + 1e-14, 1e-13), (1.0, 1.0 - 5e-15, 4e-15),
                                       (-3.0, -3.0 + 2e-14, 3e-14)])
@pytest.mark.parametrize("right", ["call", "put"])
def test_atm_band_does_not_ignore_a_moneyness_comparable_to_sigma_t(F, K, sn, right):
    """Review fix R1-BA-01: inside the absolute ATM band |F - K| <= 1e-14 max(1, |F|, |K|) the closed form
    v sqrt(2 pi) is exact only when |F - K| is negligible against sigma_T (its relative error is ~1.25 |x| /
    sigma_T). With sigma_T of the band's order the moneyness matters: the generating sigma_n is recovered from the
    oracle's erfcx price (never the closed form) and the price round trip closes."""
    p = float(O.price_erfcx(F, K, 1.0, sn, right))
    iv, info = implied_normal_vol(p, F, K, 1.0, right, return_info=True)
    assert_close(iv, sn, rtol=1e-10, label=f"{F} {K} {right}")
    assert info["code"] == "ok"
    assert abs(info["price_residual"]) <= 1e-12 * p


def test_exact_atm_still_takes_the_closed_form():
    # F == K exactly (x = 0): the closed form is exact at any sigma_T, down to tiny ones
    for v in (0.3989422804014327, 1e-17, 1e-300):
        iv, info = implied_normal_vol(v, 1.0, 1.0, 1.0, return_info=True)
        assert info["method"] == "atm" and info["code"] == "ok"
        assert_close(iv, v * math.sqrt(2.0 * math.pi), rtol=1e-15)


@pytest.mark.parametrize("price, F, K, right", [(0.2, 1.2, 1.0, "call"), (0.2, 1.0, 1.2, "put"),
                                                 (1.1, 3.3, 2.2, "call"), (0.9, 4.2, 5.1, "put")])
def test_price_equal_to_the_typed_intrinsic_is_at_lower_bound(price, F, K, right):
    """Review fix R1-BA-03: a price equal to the intrinsic value as typed (0.2 = 1.2 - 1.0 by hand) but a few ulps
    above the rounded F - K is at the lower bound (contract BA7 / BA-G14: price == DF intrinsic -> 0.0), not a
    positive vol solved from rounding noise. The band is symmetric to the rounding of the inputs (in the money
    only: out of the money the intrinsic is exactly 0 and a tiny positive price is a real time value). The band is
    4 eps |price / DF|, the rounding of the price; each case's excess is checked against it by hand."""
    assert 0.0 < price - (F - K if right == "call" else K - F) <= 4.0 * np.finfo(float).eps * price
    iv, info = implied_normal_vol(price, F, K, 1.0, right, return_info=True)
    assert iv == 0.0 and info["code"] == "at_lower_bound" and info["method"] == "bound"
    # discounted: the same price times DF
    DF = math.exp(-0.05)
    iv, info = implied_normal_vol(price * DF, F, K, 1.0, right, discount_factor=DF, return_info=True)
    assert iv == 0.0 and info["code"] == "at_lower_bound"


def test_typed_level_representation_error_beyond_the_price_rounding_stays_flagged():
    # documented limitation: fl(100.3) - 100 falls 2.8e-15 below 0.3, more than the price's own rounding, so the
    # cell is solved from rounding noise; it must never be coded "ok"
    iv, info = implied_normal_vol(0.3, 100.3, 100.0, 1.0, "call", return_info=True)
    assert info["code"] == "low_vega"


def test_lower_bound_band_does_not_swallow_real_time_values():
    # OTM: the intrinsic is exactly 0, so a tiny positive price is solved (the deep-OTM case of the tests above)
    iv, info = implied_normal_vol(1e-20, 0.0, 1.0, 1.0, "call", return_info=True)
    assert info["code"] == "ok" and iv > 0.0
    # ITM with a time value well above the input rounding (1e-12 >> 4 eps * 1.2): still solved, oracle round trip
    p = 0.2 + 1e-12
    iv, info = implied_normal_vol(p, 1.2, 1.0, 1.0, "call", return_info=True)
    assert iv > 0.0 and info["code"] in ("ok", "low_vega")
    ref, _ = O.implied_normal_vol_brent(p, 1.2, 1.0, 1.0, "call")
    assert_close(iv, ref, rtol=1e-6)
