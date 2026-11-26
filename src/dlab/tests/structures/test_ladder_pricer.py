"""``dlab.structures.ladder.LadderPricer``: the PackagePricer of kind "quotes" (Phase 6 contract
§10.1, §10.3, §10.4; QL4, QL5).

At the quote state (the ladder's spot, r, q, T) prices are the ladder's: the PCHIP call C_L, the
parity put, and for role "deep" below K_min the forward intrinsic (negligible deep put). Off the
quote state the pricer is BS sticky-strike at the frozen ladder implied vol sigma_L(K) [H]. ONE label
everywhere on the seam: "Q-model:quote_ladder_sticky_strike" / "quote_ladder:pchip:sticky_strike"
(QL5), with ``diagnostics["quote_state"]``.

Goldens (computed in the test from ``dlab.tests._p6_oracle.greeks_ladder``, never from the code
under test):
* G13 IVs and sticky strike (rtol 1e-9): sigma_L 0.154270304177 at 819.918, 0.149916285976 at the
  plug 862.3117038, 0.148907378936 at 872.0946; prices at S' = 1.02 S0 31.8744586042 /
  18.6839107027 / 16.3145670515; at T' .5: 11.3097946325 / 4.3976550235 / 3.4392951982
  (``ladder_sigma`` = Brent inversion of the oracle's own BSM on the oracle PCHIP price;
  ``sticky_strike_price``); the ladder dC/dK at the plug -0.212257 (the oracle PCHIP's exact
  derivative);
* G18 deep leg: FI 729.4889822720; ``deep_leg_check`` reference "forward_intrinsic", assumption
  "negligible deep put", residual 0, deep-put bounds [0, 0.0144765804] with
  ``bounds_exceed_tolerance`` (rtol 1e-12);
* Book path and labels: the ``pricer_spec()`` Book path reproduces the adapter prices at the quote
  state (|diff| <= 1e-12 S) and passes the bridge label check; labels identical at the quote state
  and after ``with_market``; an exposure scenario grid (``exposure.scenarios.revalue_grid`` through
  ``structure_policy(pricer)``, directly and via ``structure_scenario_grid``) carries the
  sticky-strike label in every bumped cell.
Package Greeks through the Book path are numerical Greeks of the BS callable at sigma_L; they are
compared with the oracle's closed-form BS Greeks at the oracle sigma_L (the deep leg at its
sigma = 0 limits) at finite-difference tolerances.

Sources: Phase 6 interface contract §10.1, §10.3, §10.4 (G13, G18, Book path and labels), QL4,
QL5, §0.5; SPEC_DEFINED_OUTCOME_STRUCTURES §1.2, §3.2, §5.2, §6.1; catalog DO.C03, DO.C07,
DO.C14; ERRATA DO-14, DO-17, DO-26, GP-27.
"""
from __future__ import annotations

import dataclasses
import math
import pickle

import numpy as np
import pytest

from dlab.exposure.pricing import PricerSpec
from dlab.exposure.scenarios import GridResult, revalue_grid
from dlab.structures import _schema as SC
from dlab.structures import fixtures as FX
from dlab.structures.bridge import (price_structure, structure_book, structure_policy,
                                    structure_snapshot)
from dlab.structures.definitions import SetStructure
from dlab.structures.ladder import LadderPricer, QuoteLadder
from dlab.structures.mark import mark_structure
from dlab.structures.pricing import PackagePricer, deep_leg_check, implied_smile
from dlab.structures.scenarios import structure_scenario_grid
from dlab.structures.sensitivity import cap_curve, compare_engines, leg_bump_jacobian
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

M = O.MOCK
S0, R, Q, T, L = M["spot"], M["r"], M["q"], M["T"], M["level"]
MKT = dict(spot=S0, r=R, q=Q, T=T)
LABEL = "Q-model:quote_ladder_sticky_strike"
MODEL_ID = "quote_ladder:pchip:sticky_strike"
K_D = M["ratios"][0] * L
BRACKET = (1.01, 1.50)


def nodes(lo=0.70, hi=1.50, step=0.05):
    return O.ladder_nodes(lo, hi, step)


def pricer(lo=0.70, hi=1.50, step=0.05, name="ladder"):
    K, C = nodes(lo, hi, step)
    return LadderPricer(ladder=QuoteLadder(strikes=K, calls=C, **MKT), name=name)


def terms():
    return FX.ticket_a_terms(term_years=1.0)


def oracle_plug():
    K, C = nodes()
    return O.ladder_plug(K, C, bracket=BRACKET)


def structure(plug=None):
    return SetStructure.from_terms(terms(), oracle_plug()["plug"] if plug is None else plug)


# --------------------------------------------------------------------------------------------- #
# attributes and protocol
# --------------------------------------------------------------------------------------------- #
def test_protocol_attributes_and_labels():
    p = pricer()
    assert isinstance(p, PackagePricer)
    assert p.kind == "quotes" and p.kind in SC.PRICER_KINDS
    assert p.measure == LABEL and p.model_id == MODEL_ID
    assert p.vega_kind == "sigma" and p.vol_basis == "bs_iv" and p.has_marks is True
    assert_close(p.deep_leg_tol, SC.DEEP_LEG_ATOL, rtol=1e-15)
    assert_close((p.spot, p.r, p.q, p.T), (S0, R, Q, T), rtol=1e-15)
    assert_close(p.strike_range, (0.7 * L, 1.5 * L), rtol=1e-15)
    assert p.quote_state is True and p.diagnostics["quote_state"] is True
    assert p.name == "ladder" and p.ladder.name == "quote_ladder"
    assert p.diagnostics["ladder_size"] == 17 and p.diagnostics["label"] == LABEL
    assert "quote_state=True" in repr(p)
    with pytest.raises(ValueError, match="ladder"):
        LadderPricer(ladder={"strikes": [1.0]})
    with pytest.raises(ValueError, match="name"):
        LadderPricer(ladder=p.ladder, name="")
    with pytest.raises(TypeError):
        LadderPricer(p.ladder)                                  # keyword-only


def test_quote_state_prices_are_the_ladder_values():
    p = pricer()
    lad = p.ladder
    K = np.linspace(0.7 * L, 1.5 * L, 101)
    for role in (None, "cap", "buffer_start", "buffer_end", "deep"):
        assert_close(p.price(K, "call", role=role), lad.call(K), rtol=1e-15, atol=1e-300)
        assert_close(p.price(K, "put", role=role), lad.put(K), rtol=1e-15, atol=1e-13)
    assert isinstance(p.price(800.0, "call"), float)
    one = p.price(np.array([800.0]), "put")
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    assert p.price(np.ones((2, 3)) * 800.0, "call").shape == (2, 3)
    assert math.isnan(p.price(float("nan"), "call"))
    with pytest.raises(ValueError, match="right"):
        p.price(800.0, "straddle")
    with pytest.raises(ValueError, match="role"):
        p.price(800.0, "call", role="wing")


def test_deep_leg_below_the_range_is_the_forward_intrinsic():
    p = pricer()
    fi = O.GOLDENS["G18"].values["FI"]
    assert_close(p.price(K_D, "call", role="deep"), fi, rtol=1e-12)
    assert_close(p.price(K_D, "call", role="deep"),
                 S0 * math.exp(-Q * T) - K_D * math.exp(-R * T), rtol=1e-15)
    assert_close(p.price(K_D, "put", role="deep"), 0.0, atol=1e-300)     # negligible deep put
    assert_close(p.leg_sigma(K_D, role="deep"), 0.0, atol=1e-300)
    sig, info = p.leg_sigma(K_D, role="deep", return_info=True)
    assert info["code"] == "deep_leg"
    # a mixed array with role "deep": below-range cells by parity, in-range cells by PCHIP
    got = p.price(np.array([K_D, 800.0]), "call", role="deep")
    assert_close(got, [fi, p.ladder.call(800.0)], rtol=1e-12)
    # no extrapolation for any other role, nor above K_max even for the deep role
    lo, hi = p.strike_range
    for role in (None, "cap", "buffer_start", "buffer_end"):
        with pytest.raises(ValueError) as ei:
            p.price(0.65 * L, "call", role=role)
        assert f"{lo:.10g}" in str(ei.value) and f"{hi:.10g}" in str(ei.value)
        with pytest.raises(ValueError, match="K"):
            p.leg_sigma(np.array([0.65 * L, 800.0]), role=role)
    with pytest.raises(ValueError, match="K"):
        p.price(1.6 * L, "call", role="deep")


# --------------------------------------------------------------------------------------------- #
# G13: ladder implied vols and sticky-strike prices
# --------------------------------------------------------------------------------------------- #
G13_KEYS = ("K_1.10L", "K_plug", "K_1.17L")


def test_g13_ladder_implied_vols():
    K, C = nodes()
    p = pricer()
    g13 = O.GOLDENS["G13"].values
    ks = np.array([g13[k]["K"] for k in G13_KEYS])
    want = np.array([O.ladder_sigma(K, C, k) for k in ks])
    assert_close(p.leg_sigma(ks), want, rtol=1e-9)
    assert_close(want, [g13[k]["sigma_L"] for k in G13_KEYS], rtol=1e-11)
    for k, w in zip(ks, want):
        s = p.leg_sigma(float(k), role="cap")
        assert isinstance(s, float)
        assert_close(s, w, rtol=1e-9)
        # the put of the same strike has the same ladder vol (parity)
        assert_close(O.ladder_sigma(K, C, float(k), right="put"), w, rtol=1e-8)
    sig, info = p.leg_sigma(ks, return_info=True)
    assert list(info["code"]) == ["ok"] * 3
    assert p.leg_sigma(np.array([800.0])).shape == (1,)


def test_failed_inversion_gives_nan_sigma_with_the_engine_code(monkeypatch):
    """Contract §10.1: a failed inversion gives sigma_L NaN plus a diagnostic. A NaN strike reaches
    it through ``implied_vol`` itself (code "nan_input"). The ladder also keeps sigma only for the
    codes whose sigma reproduces the price ("ok", "low_vega", "at_lower_bound"): a stubbed
    inversion that returns a FINITE sigma with a failure code is masked to NaN, its code is reported
    and the off-state price of that cell is NaN (never a plausible-looking number)."""
    import dlab.structures.ladder as mod

    p = pricer()
    sig, info = p.leg_sigma(float("nan"), return_info=True)
    assert math.isnan(sig) and info["code"] == "nan_input"
    sig, info = p.leg_sigma(np.array([np.nan, 800.0]), return_info=True)
    assert math.isnan(sig[0]) and np.isfinite(sig[1])
    assert list(info["code"]) == ["nan_input", "ok"]

    codes = np.array(["ok", "no_convergence", "below_lower_bound", "low_vega", "at_lower_bound"])

    def stub(price, S, K, T, r, q=0.0, right="call", *, return_info=False):
        iv = np.full(np.shape(K), 0.2)
        return iv, {"code": codes[: np.size(K)].reshape(np.shape(K))}

    monkeypatch.setattr(mod, "implied_vol", stub)
    ks = np.array([700.0, 750.0, 800.0, 850.0, 900.0])
    sig, info = p.leg_sigma(ks, return_info=True)
    assert list(info["code"]) == list(codes)
    keep = np.isin(codes, ("ok", "low_vega", "at_lower_bound"))
    assert np.all(np.isnan(sig[~keep]))
    assert_close(sig[keep], np.full(int(keep.sum()), 0.2), rtol=1e-15)
    moved = p.with_market(spot=1.02 * S0).price(ks, "call")
    assert np.all(np.isnan(moved[~keep])) and np.all(np.isfinite(moved[keep]))


def test_g13_ladder_slope_at_the_plug():
    """G13: the ladder dC/dK at the plug, -0.212257 (rtol 1e-9), against the oracle PCHIP's exact
    derivative at the oracle plug. The library exposes C_L only, so its slope is read by a central
    difference with one Richardson step: on one PCHIP interval C_L is a cubic, whose central
    difference is d + h^2 c3 exactly, so (4 D(h/2) - D(h)) / 3 is exact up to rounding (about
    1e-12 relative at h = 1e-2)."""
    K, C = nodes()
    lad = pricer().ladder
    want = O.ladder_plug(K, C, bracket=BRACKET)
    plug = want["plug"]
    assert_close(want["dCdK_plug"], O.GOLDENS["G13"].values["dCdK_plug"], rtol=1e-11)

    def central(h):
        return (lad.call(plug + h) - lad.call(plug - h)) / (2.0 * h)

    h = 1e-2
    slope = (4.0 * central(h / 2.0) - central(h)) / 3.0
    assert_close(slope, want["dCdK_plug"], rtol=1e-9)
    assert -math.exp(-R * T) < slope < 0.0                          # inside the call-slope bounds


@pytest.mark.parametrize("state", ["spot", "T"])
def test_g13_sticky_strike_prices_off_the_quote_state(state):
    K, C = nodes()
    g13 = O.GOLDENS["G13"].values
    base = pricer()
    moved = base.with_market(spot=1.02 * S0) if state == "spot" else base.with_market(T=0.5)
    assert moved.quote_state is False and moved.diagnostics["quote_state"] is False
    assert moved.measure == LABEL and moved.model_id == MODEL_ID
    S1, T1 = (1.02 * S0, T) if state == "spot" else (S0, 0.5)
    for key in G13_KEYS:
        k = g13[key]["K"]
        sig = O.ladder_sigma(K, C, k)
        want = O.sticky_strike_price(sig, k, S=S1, T=T1)
        golden = g13[key]["price_S_1.02" if state == "spot" else "price_T_0.5"]
        assert_close(want, golden, rtol=1e-11)
        assert_close(moved.price(k, "call"), want, rtol=1e-9, label=key)
        assert_close(moved.price(k, "put"), O.sticky_strike_price(sig, k, S=S1, T=T1,
                                                                  right="put"), rtol=1e-9)
        assert_close(moved.leg_sigma(k), base.leg_sigma(k), rtol=1e-15)   # frozen sigma_L
    # deep leg off the state: BS at sigma 0 = the new forward intrinsic
    fi1 = S1 * math.exp(-Q * T1) - K_D * math.exp(-R * T1)
    assert_close(moved.price(K_D, "call", role="deep"), fi1, rtol=1e-12)
    back = moved.with_market(spot=S0, T=T)
    assert back.quote_state is True
    assert_close(back.price(800.0, "call"), base.price(800.0, "call"), rtol=1e-15)


def test_with_market_validation_and_expiry_payoff():
    p = pricer()
    for kw, name in ((dict(spot=0.0), "spot"), (dict(spot=float("nan")), "spot"),
                     (dict(T=-0.1), "T"), (dict(r=float("inf")), "r"), (dict(q=True), "q")):
        with pytest.raises(ValueError, match=name):
            p.with_market(**kw)
    expiry = p.with_market(T=0.0)
    assert_close(expiry.price(800.0, "call"), max(S0 - 800.0, 0.0), atol=1e-12)
    assert_close(expiry.price(700.0, "put"), 0.0, atol=1e-12)
    same = p.with_market()
    assert same.quote_state is True and same.ladder is p.ladder


def test_pickle_round_trip():
    p = pricer().with_market(spot=1.02 * S0)
    back = pickle.loads(pickle.dumps(p))
    assert type(back) is LadderPricer and back.quote_state is False
    assert_close(back.price(850.0, "call"), p.price(850.0, "call"), rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# the seam: pricer_spec, Book path, labels (QL5)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("moved", [False, True])
def test_pricer_spec_carries_the_sticky_strike_label_at_every_state(moved):
    p = pricer()
    if moved:
        p = p.with_market(spot=0.97 * S0, r=0.03)
    spec = p.pricer_spec()
    assert isinstance(spec, PricerSpec) and spec.is_callable
    assert spec.measure == LABEL and spec.model_id == MODEL_ID
    assert spec.vega_kind == "sigma" and spec.vol_basis == "bs_iv"
    assert structure_policy(p).european.measure == LABEL
    res = spec.model(np.array([S0]), np.array([800.0]), np.array([T]), np.array([R]),
                     np.array([0.15]), np.array([Q]), "call")
    assert res.measure == LABEL and res.model_id == MODEL_ID
    assert_close(res.price, O.bs(S0, 800.0, T, R, 0.15, Q, "call"), rtol=1e-12)


def test_book_path_reproduces_the_adapter_prices_at_the_quote_state():
    p = pricer()
    st = structure()
    sp = price_structure(st, p, as_of=terms().trade_instant)
    adapter = np.array([p.price(leg.strike, leg.right, role=leg.role) for leg in st.legs])
    assert np.max(np.abs(np.asarray(sp.values) - adapter)) <= 1e-12 * S0
    assert sp.measure == LABEL and sp.model_id == MODEL_ID
    assert sp.vega_kind == "sigma" and sp.vol_basis == "bs_iv"
    assert all(row.measure == LABEL and row.model_id == MODEL_ID for row in sp.blotter)
    # the deep leg's Book sigma is 0 and its value the forward intrinsic
    assert_close(sp.diagnostics["leg_sigmas"][0], 0.0, atol=1e-300)
    assert_close(sp.values[0], O.GOLDENS["G18"].values["FI"], rtol=1e-12)


def test_book_path_after_with_market_keeps_the_label_and_prices():
    p = pricer().with_market(spot=1.02 * S0)
    st = structure()
    sp = price_structure(st, p, as_of=terms().trade_instant)
    adapter = np.array([p.price(leg.strike, leg.right, role=leg.role) for leg in st.legs])
    assert_close(sp.values, adapter, rtol=1e-12, atol=1e-12)
    assert sp.measure == LABEL and sp.model_id == MODEL_ID
    assert all(row.measure == LABEL for row in sp.blotter)


def test_book_path_greeks_are_bs_sticky_strike_greeks_at_sigma_l():
    K, C = nodes()
    p = pricer()
    st = structure()
    sp = price_structure(st, p, as_of=terms().trade_instant, greeks=True, order=1)
    g = sp.package_greeks
    assert g.vega_kind == "sigma"
    want = {"delta": 0.0, "gamma": 0.0, "vega": 0.0}
    for leg in st.legs:
        if leg.role == "deep":
            z = O.sigma_zero_limits(S0, leg.strike, T, R, Q, "call")
            leg_g = {"delta": z["delta"], "gamma": z["gamma"], "vega": 0.0}
        else:
            s = O.ladder_sigma(K, C, leg.strike)
            leg_g = O.bs_greeks(S0, leg.strike, T, R, s, Q, leg.right)
        for f in want:
            want[f] += leg.side * leg_g[f]
    assert_close(g.delta, want["delta"], rtol=1e-6)
    assert_close(g.gamma, want["gamma"], rtol=1e-4)
    assert_close(g.vega, want["vega"], rtol=1e-5)
    assert sp.measure == LABEL and sp.dollar_greeks is not None


# --------------------------------------------------------------------------------------------- #
# G18: deep_leg_check, quotes branch (QL5)
# --------------------------------------------------------------------------------------------- #
def test_g18_deep_leg_check_reports_forward_intrinsic_and_the_bounds():
    K, C = nodes()
    p = pricer()
    chk = deep_leg_check(p, K_D)
    g18 = O.GOLDENS["G18"].values
    assert chk.reference == "forward_intrinsic"
    assert chk.assumption == "negligible deep put"
    assert_close(chk.residual, 0.0, atol=1e-300)                         # 0 by construction
    assert chk.ok and chk.kind is None and chk.applicable
    assert_close(chk.price, g18["FI"], rtol=1e-12)
    assert_close(chk.forward_intrinsic, g18["FI"], rtol=1e-12)
    assert math.isnan(chk.sigma_ref)
    bounds = chk.diagnostics["deep_put_bounds"]
    assert_close(bounds, O.deep_put_bounds(K, C, K_D), rtol=1e-12, atol=1e-300)
    assert_close(bounds, g18["bounds_0.70"], rtol=1e-12, atol=1e-300)
    assert chk.diagnostics["bounds_exceed_tolerance"] is True
    assert chk.diagnostics["warnings"] and "DEEP_LEG_ATOL" in chk.diagnostics["warnings"][0]
    assert chk.measures["reference_price"] == ("Q-model-free",)
    assert chk.measures["price"] == (LABEL,)


def test_g18_deep_leg_check_within_tolerance_and_off_the_quote_state():
    K, C = nodes(lo=0.2)
    band = 0.05                                    # quotes that cover the deep-ITM PCHIP wiggle
    lad = QuoteLadder(strikes=K, calls=C, call_bid=C - band, call_ask=C + band, **MKT)
    p = LadderPricer(ladder=lad)
    chk = deep_leg_check(p, K_D)
    up = O.mock_deep_put_upper(0.2)["parity"]
    assert_close(chk.diagnostics["deep_put_bounds"][1], up, atol=1e-13, rtol=1e-12)
    assert chk.diagnostics["bounds_exceed_tolerance"] is False
    assert chk.diagnostics["warnings"] == ()
    moved = deep_leg_check(pricer().with_market(spot=1.02 * S0), K_D)
    assert moved.reference == "forward_intrinsic" and moved.ok
    assert_close(moved.residual, 0.0, atol=1e-12 * S0)


# --------------------------------------------------------------------------------------------- #
# the rest of the seam: marks, scenario grids, smiles, engine comparison
# --------------------------------------------------------------------------------------------- #
def test_mark_structure_at_inception_and_after_half_a_year():
    p = pricer()
    st = structure()
    m0 = mark_structure(st, p, t_elapsed=0.0)
    assert m0.model_id == MODEL_ID and m0.pricer_kind == "quotes"
    labels = {lab for v in m0.measures.values() for lab in v}
    assert LABEL in labels and not any(lab.startswith("P") for lab in labels)
    ref = float(st.reference)
    assert abs(m0.package_value_share - M["multiplier"] * ref) <= 1e-8 * ref   # inception
    half = mark_structure(st, p.with_market(T=0.5), t_elapsed=0.5)
    assert half.model_id == MODEL_ID and half.diagnostics is not None
    assert all(row.measure == LABEL for row in half.blotter)
    sig = [O.ladder_sigma(*nodes(), leg.strike) if leg.role != "deep" else 0.0
           for leg in st.legs]
    want = math.fsum(leg.side * O.bs(S0, leg.strike, 0.5, R, s, Q, leg.right)
                     for leg, s in zip(st.legs, sig))
    assert_close(half.package_value_share, want, rtol=1e-9)


def test_scenario_grid_carries_the_sticky_strike_label_in_every_cell():
    p = pricer()
    st = structure()
    grid = structure_scenario_grid(st, p, t_elapsed=0.0, spot_shocks=(-0.05, 0.0, 0.05),
                                   vol_shocks=(0.0, 0.02))
    assert tuple(grid.grid.measures) == (LABEL,)
    assert grid.measures["options"] == (LABEL,)
    assert np.all(np.isfinite(grid.options_pnl_usd))
    assert grid.diagnostics["n_invalid_cells"] == 0
    # base cell (no shock) P&L is 0; a +2% spot move matches a BS sticky-strike revaluation
    i0 = list(grid.spot_shocks).index(0.0)
    assert_close(grid.options_pnl_usd[i0, 0], 0.0, atol=1e-6)
    sig = [O.ladder_sigma(*nodes(), leg.strike) if leg.role != "deep" else 0.0
           for leg in st.legs]

    def value(S):
        return math.fsum(leg.side * O.bs(S, leg.strike, T, R, s, Q, leg.right)
                         for leg, s in zip(st.legs, sig))
    units = st.contracts * SC.CONTRACT_MULTIPLIER
    i5 = list(grid.spot_shocks).index(0.05)
    assert_close(grid.options_pnl_usd[i5, 0], (value(1.05 * S0) - value(S0)) * units, rtol=1e-8)


def test_exposure_revalue_grid_through_structure_policy_carries_the_label_in_every_cell():
    """§10.4 "Book path and labels": a ``dlab.exposure.scenarios`` grid on the structure Book,
    priced through ``structure_policy(pricer)``, carries the sticky-strike label; every bumped cell
    (spot and vol shocks, the pricer's quote state and a moved state) is the oracle BS
    sticky-strike revaluation at sigma_L + dv (the deep leg at sigma 0 + dv)."""
    K, C = nodes()
    st = structure()
    when = terms().trade_instant
    for p in (pricer(), pricer().with_market(spot=1.02 * S0)):
        book = structure_book(st, as_of=when, T=p.T)
        snap = structure_snapshot(st, p, as_of=when)
        ds, dv = np.array([-0.05, 0.0, 0.05]), np.array([0.0, 0.01, 0.02])
        grid = revalue_grid(book, snap, spot_shocks=ds, vol_shocks=dv,
                            policy=structure_policy(p))
        assert isinstance(grid, GridResult)
        assert tuple(grid.measures) == (LABEL,)
        assert set(np.asarray(grid.diagnostics["vol_basis"]).reshape(-1).tolist()) == {"bs_iv"}
        assert grid.pnl.shape == (3, 3) and np.all(np.isfinite(grid.pnl))
        sig = [O.ladder_sigma(K, C, leg.strike) if leg.role != "deep" else 0.0
               for leg in st.legs]

        def value(S, shift):
            return math.fsum(leg.side * O.bs(S, leg.strike, T, R, s + shift, Q, leg.right)
                             for leg, s in zip(st.legs, sig))
        units = st.contracts * SC.CONTRACT_MULTIPLIER
        base = value(p.spot, 0.0)
        want = np.array([[(value(p.spot * (1.0 + a), b) - base) * units for b in dv] for a in ds])
        assert_close(grid.pnl, want, rtol=1e-8, atol=1e-6)


def test_negative_vol_shocks_make_the_deep_leg_cells_nan_documented():
    """Documented limitation: the deep leg's sigma_L is 0, so sigma + dv < 0 for dv < 0 gives NaN
    cells counted in ``n_invalid`` (Phase 3 no-floor rule); the zero and positive columns are
    finite."""
    grid = structure_scenario_grid(structure(), pricer(), t_elapsed=0.0,
                                   spot_shocks=(0.0, 0.05), vol_shocks=(-0.01, 0.0, 0.01))
    pnl = grid.options_pnl_usd
    assert np.all(np.isnan(pnl[:, 0])) and np.all(np.isfinite(pnl[:, 1:]))
    assert grid.diagnostics["n_invalid_cells"] > 0


def test_implied_smile_inherits_the_label():
    K, C = nodes()
    p = pricer()
    ks = np.array([0.75, 1.0, 1.25]) * L
    sm = implied_smile(p, ks)
    assert sm.measure == LABEL
    assert_close(sm.iv, [O.ladder_sigma(K, C, k) for k in ks], rtol=1e-9)
    with pytest.raises(ValueError, match="K"):
        implied_smile(p, np.array([0.6 * L]))


def test_compare_engines_accepts_a_ladder_row_with_an_in_range_bracket():
    lad = pricer()
    bs_skew = FX.mock_pricers()["bs_skew"]
    table = compare_engines(terms(), {"ladder": lad, "bs_skew": bs_skew}, baseline="bs_skew",
                            bracket=BRACKET)
    rows = {row.name: row for row in table.rows}
    row = rows["ladder"]
    assert row.kind == "quotes" and row.measure == LABEL and row.model_id == MODEL_ID
    plug = oracle_plug()
    assert abs(row.cap_vs_level - plug["cap"]) <= 1e-8
    exact = O.exact_skew_plug()
    assert_close(row.dcap_bp_vs_baseline, (plug["cap"] - exact["cap"]) / SC.BP, atol=2e-4)
    assert math.isnan(row.dcap_bp_vs_bs_flat)                  # not a method-check row
    assert "ladder" not in table.diagnostics["method_check_rows"]


def test_bs_marks_only_tools_refuse_a_ladder_pricer():
    p = pricer()
    with pytest.raises(ValueError, match="marks"):
        cap_curve(terms(), p, over="spot", grid=[S0], spot=S0, r=R, q=Q, T=T)
    with pytest.raises(ValueError, match="marks"):
        leg_bump_jacobian(terms(), p, spot=S0, r=R, q=Q, T=T)


def test_ladder_is_immutable_through_the_pricer():
    p = pricer()
    with pytest.raises(AttributeError):
        p.spot = 1.0
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.ladder.T = 2.0
