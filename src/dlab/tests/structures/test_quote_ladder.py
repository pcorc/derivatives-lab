"""``dlab.structures.ladder.QuoteLadder``: nodes, parity, labels, input policy, node refusal (QL2),
deep-put bounds and ``from_snapshot`` (Phase 6 contract §10.1, §10.4).

Mock market (Ticket A): S0 = L = 745.38, r .042, q .0118, T 1; the "5% ladder" is K = L x {0.70,
0.75, ..., 1.50} (17 nodes) with C = BS at the mock skew. Every golden is computed IN THE TEST from
``dlab.tests._p6_oracle.greeks_ladder`` (own BSM, own PCHIP, the lambda-form node battery
``node_violation`` (ERRATA ME-11), the deep-put bounds) or from in-test scipy / numpy; never from
the code under test. Contract rows covered here:
* nodes and parity: nodes reproduced; P(K_a 745.38) 36.88783434056, P(K_b 670.842) 14.48647284836
  (= the Phase 4 skew puts), rtol 1e-12;
* G15 node refusal: +3.0 at K 819.918 -> ``LadderArbitrageError`` "B10.call_convex";
  C(1.20 L) = C(1.15 L) + 0.5 -> "B6.call_monotone"; severity "ERROR", positive magnitudes equal to
  the oracle lambda-form excesses at rtol 1e-9 (both independent ports: ``greeks_ladder.
  node_violation`` and the contract-named ``econ.node_violation``); clean 5% and 10% ladders pass
  the node battery;
* G18 deep-put bounds: from 0.70 L [0, 0.0144765804] (rtol 1e-12); ladders from 0.5 / 0.3 / 0.2 L:
  upper bounds 3.722266e-4 / 1.534560e-6 / 3.029498e-8 compared with an ABSOLUTE tolerance
  (atol 1e-13 currency, the G0-greeks recommendation: the bound is a parity difference of a call
  of about 600, so its rounding is about S eps; contract §10.4 prints rtol 1e-12);
* ``from_snapshot`` [X]: nodes = call mids of one expiry, bid / ask kept; an unknown expiry raises
  naming ``expiry``.
The 0.5 / 0.3 / 0.2 L ladders are refused by the global interpolant check without quotes (G16:
PCHIP is not convex in the deep-ITM wing), so their G18 bounds are read from ladders quoted with a
+-0.05 bid / ask band (tol_i = 0.025 covers the -0.0196 wiggle); the bounds depend on the calls
only.

Sources: Phase 6 interface contract §10.1, §10.4 (nodes and parity, G15, G18, from_snapshot),
QL2-QL5, §0.5 (labels); SPEC_DEFINED_OUTCOME_STRUCTURES §5.2, §6.1; catalog DO.C03, DO.C07;
ERRATA DO-14, DO-20, DO-26, ME-11, ME-15.
"""
from __future__ import annotations

import dataclasses
import math
import pickle

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from dlab.data.synthetic import bs_chain
from dlab.structures import _schema as SC
from dlab.structures.ladder import LadderArbitrageError, QuoteLadder
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ as OE
from dlab.tests._p6_oracle import greeks_ladder as O

M = O.MOCK
S0, R, Q, T, L = M["spot"], M["r"], M["q"], M["T"], M["level"]
MKT = dict(spot=S0, r=R, q=Q, T=T)


def nodes(lo=0.70, hi=1.50, step=0.05):
    return O.ladder_nodes(lo, hi, step)


def ladder(lo=0.70, hi=1.50, step=0.05, **kw):
    K, C = nodes(lo, hi, step)
    return QuoteLadder(strikes=K, calls=C, **MKT, **kw)


# --------------------------------------------------------------------------------------------- #
# nodes, parity, interpolation
# --------------------------------------------------------------------------------------------- #
def test_nodes_reproduced_and_parity_puts_equal_the_phase4_skew_puts():
    K, C = nodes()
    lad = ladder()
    assert lad.ladder_size == 17 and lad.strikes.shape == (17,)
    assert_close(lad.strikes, K, rtol=1e-15)
    assert_close(lad.calls, C, rtol=1e-15)
    assert_close(lad.call(K), C, rtol=1e-14, atol=1e-13)            # interpolant through nodes
    # node calls are the BS skew prices (own BSM, independent of the ladder)
    assert_close(C, O.bs(S0, K, T, R, O.mock_skew(K), Q, "call"), rtol=1e-15)
    g11 = O.GOLDENS["G11"].values
    assert_close(lad.strikes, g11["K"], rtol=1e-12)
    ex = O.exact_skew_plug()                                       # Phase 4 skew puts
    p = O.Pchip(K, C)
    for k, want, ph4 in ((L, O.ladder_put(p, L, S=S0, r=R, q=Q, T=T), ex["P_a"]),
                         (0.9 * L, O.ladder_put(p, 0.9 * L, S=S0, r=R, q=Q, T=T), ex["P_b"])):
        got = lad.put(k)
        assert isinstance(got, float)
        assert_close(got, want, rtol=1e-12, label=f"P({k})")
        assert_close(got, ph4, rtol=1e-12, label=f"P({k}) vs Phase 4")
    assert_close(lad.put(L), g11["P_a"], rtol=1e-12)
    assert_close(lad.put(0.9 * L), g11["P_b"], rtol=1e-12)


def test_call_and_node_derivatives_match_the_oracle_pchip():
    K, C = nodes()
    lad = ladder()
    p = O.Pchip(K, C)
    grid = np.linspace(K[0], K[-1], 2001)
    assert_close(lad.call(grid), p(grid), rtol=1e-12, atol=1e-12)
    assert_close(lad.node_derivatives, O.pchip_derivatives(K, C), rtol=1e-12, atol=1e-15)
    # parity on the whole grid
    put = lad.put(grid)
    assert_close(put, p(grid) - S0 * math.exp(-Q * T) + grid * math.exp(-R * T), rtol=1e-12,
                 atol=1e-11)


def test_call_and_put_follow_r1_and_propagate_nan():
    lad = ladder()
    assert isinstance(lad.call(800.0), float) and isinstance(lad.put(800.0), float)
    one = lad.call(np.array([800.0]))
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    two = lad.call(np.array([[600.0, 700.0], [800.0, 900.0]]))
    assert two.shape == (2, 2)
    assert_close(two.ravel(), [lad.call(k) for k in (600.0, 700.0, 800.0, 900.0)], rtol=1e-15)
    out = lad.put(np.array([np.nan, 800.0]))
    assert np.isnan(out[0]) and np.isfinite(out[1])
    assert math.isnan(lad.call(float("nan")))


@pytest.mark.parametrize("method", ["call", "put"])
def test_no_extrapolation_outside_the_quoted_range(method):
    lad = ladder()
    lo, hi = lad.strike_range
    assert_close(lad.strike_range, (0.7 * L, 1.5 * L), rtol=1e-15)
    fn = getattr(lad, method)
    for bad in (1.6 * L, np.array([800.0, 1.6 * L]), 0.65 * L, np.array([[0.69 * L]])):
        with pytest.raises(ValueError) as ei:
            fn(bad)
        msg = str(ei.value)
        assert "K" in msg and f"{lo:.10g}" in msg and f"{hi:.10g}" in msg, msg
    # the end nodes themselves are inside
    assert np.isfinite(fn(lo)) and np.isfinite(fn(hi))
    for bad in (0.0, -5.0, float("inf")):
        with pytest.raises(ValueError, match="K"):
            fn(bad)


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
def _kw(**changes):
    K, C = nodes()
    kw = dict(strikes=K, calls=C, **MKT)
    kw.update(changes)
    return kw


@pytest.mark.parametrize("changes, name", [
    (dict(strikes=[100.0, 200.0], calls=[50.0, 20.0]), "strikes"),
    (dict(strikes=np.array([600.0, 500.0, 700.0]), calls=np.array([150.0, 200.0, 100.0])),
     "strikes"),
    (dict(strikes=np.array([600.0, 600.0, 700.0]), calls=np.array([150.0, 150.0, 100.0])),
     "strikes"),
    (dict(strikes=np.array([[600.0, 650.0, 700.0]]), calls=np.array([[150.0, 120.0, 100.0]])),
     "strikes"),
    (dict(strikes=np.array([np.nan, 650.0, 700.0]), calls=np.array([150.0, 120.0, 100.0])),
     "strikes"),
    (dict(strikes=np.array([600.0, np.inf, 700.0]), calls=np.array([150.0, 120.0, 100.0])),
     "strikes"),
    (dict(strikes=np.array([-1.0, 650.0, 700.0]), calls=np.array([150.0, 120.0, 100.0])),
     "strikes"),
    (dict(strikes=np.array([600.0, 650.0, 700.0]), calls=np.array([150.0, -1.0, 100.0])),
     "calls"),
    (dict(strikes=np.array([600.0, 650.0, 700.0]), calls=np.array([150.0, np.nan, 100.0])),
     "calls"),
    (dict(strikes=np.array([600.0, 650.0, 700.0]), calls=np.array([150.0, 120.0])), "calls"),
    (dict(strikes=["a", "b", "c"]), "strikes"),
    (dict(spot=0.0), "spot"),
    (dict(spot=float("nan")), "spot"),
    (dict(r=True), "r"),
    (dict(q=float("inf")), "q"),
    (dict(T=0.0), "T"),
    (dict(T=-1.0), "T"),
    (dict(name=""), "name"),
    (dict(name=3), "name"),
])
def test_invalid_input_raises_naming_the_argument(changes, name):
    with pytest.raises(ValueError, match=name):
        QuoteLadder(**_kw(**changes))


def test_quote_bands_are_validated():
    K, C = nodes()
    bid, ask = 0.99 * C, 1.01 * C
    with pytest.raises(ValueError, match="call_bid and call_ask"):
        QuoteLadder(**_kw(call_bid=bid))
    with pytest.raises(ValueError, match="call_bid and call_ask"):
        QuoteLadder(**_kw(call_ask=ask))
    with pytest.raises(ValueError, match="call_ask"):
        QuoteLadder(**_kw(call_bid=ask, call_ask=bid))
    with pytest.raises(ValueError, match="call_bid"):
        QuoteLadder(**_kw(call_bid=bid[:-1], call_ask=ask))
    with pytest.raises(ValueError, match="call_bid"):
        QuoteLadder(**_kw(call_bid=C - 0.1, call_ask=ask))     # a negative bid at 1.5 L
    with pytest.raises(ValueError, match="call_ask"):
        QuoteLadder(**_kw(call_bid=bid, call_ask=np.where(K > 800, np.nan, ask)))
    lad = QuoteLadder(**_kw(call_bid=bid, call_ask=ask))
    assert_close(lad.call_bid, bid, rtol=1e-15)
    assert_close(lad.call_ask, ask, rtol=1e-15)
    assert lad.diagnostics["quotes"] == "bid/ask"


# --------------------------------------------------------------------------------------------- #
# labels, units, value-object rules
# --------------------------------------------------------------------------------------------- #
def test_labels_units_and_read_only_fields():
    lad = ladder()
    assert lad.model_id == "quote_ladder:pchip"
    assert lad.measures["strikes"] == ("traded",) and lad.measures["calls"] == ("traded",)
    assert lad.measures["interpolated"] == ("Q-model-free",)
    assert lad.measures["node_derivatives"] == ("Q-model-free",)
    assert "call_bid" not in lad.measures                       # no quotes on this ladder
    names = {f.name for f in dataclasses.fields(QuoteLadder)}
    for key in lad.measures:                                    # measures keys name fields
        assert key in names, key
    for key in ("strikes", "calls", "spot", "r", "q", "T", "call_bid", "call_ask",
                "node_derivatives", "interp_check", "interpolated"):
        assert key in lad.units and lad.units[key], key
    for arr in (lad.strikes, lad.calls, lad.node_derivatives, lad.interpolated["K"],
                lad.interpolated["call"], lad.interp_check["tol"]):
        assert not arr.flags.writeable
    with pytest.raises(TypeError):
        lad.measures["strikes"] = ("Q",)                        # read-only mapping
    with pytest.raises(dataclasses.FrozenInstanceError):
        lad.spot = 1.0
    assert lad != ladder() and lad == lad                       # eq=False: identity
    assert isinstance(lad.spot, float) and isinstance(lad.T, float)
    quoted = ladder(call_bid=0.99 * nodes()[1], call_ask=1.01 * nodes()[1])
    assert quoted.measures["call_bid"] == ("traded",) == quoted.measures["call_ask"]


def test_interpolated_values_are_the_dense_confirmation_grid():
    K, C = nodes()
    lad = ladder()
    grid = lad.interpolated["K"]
    assert grid.size == 16 * 20 + 1
    assert_close((grid[0], grid[-1]), (K[0], K[-1]), rtol=1e-15)
    assert_close(lad.interpolated["call"], O.Pchip(K, C)(grid), rtol=1e-12, atol=1e-12)
    rep = O.interp_report(K, C, S=S0, r=R, T=T, dense_points=20)
    assert_close(lad.diagnostics["dense_min_f2"], rep["dense_min_f2"], rtol=1e-9)
    assert lad.diagnostics["ladder_size"] == 17
    assert_close(lad.diagnostics["strike_range"], (K[0], K[-1]), rtol=1e-15)


def test_check_chain_is_imported_inside_the_constructor_only():
    """QL2 / contract §11: ``structures.ladder`` imports no ``dlab.diagnostics`` at module level
    (the node battery is imported lazily inside ``QuoteLadder.__post_init__``)."""
    import ast
    import pathlib

    import dlab.structures.ladder as mod

    tree = ast.parse(pathlib.Path(mod.__file__).read_text(encoding="utf-8"))
    top = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    names = [a.name for n in top if isinstance(n, ast.Import) for a in n.names]
    names += [("." * n.level) + (n.module or "") for n in top if isinstance(n, ast.ImportFrom)]
    assert not [x for x in names if "diagnostics" in x], names
    lazy = [n for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)
            and (n.module or "").endswith("diagnostics") and n not in top]
    assert lazy, "check_chain must be imported inside the constructor"


def test_pickle_round_trip():
    for lad in (ladder(), ladder(call_bid=0.99 * nodes()[1], call_ask=1.01 * nodes()[1],
                                 name="quoted")):
        back = pickle.loads(pickle.dumps(lad))
        assert type(back) is QuoteLadder and back.name == lad.name
        assert_close(back.call(800.0), lad.call(800.0), rtol=1e-15)
        assert_close(back.strikes, lad.strikes, rtol=1e-15)
        assert dict(back.measures) == dict(lad.measures) and back.model_id == lad.model_id
        assert (back.call_bid is None) == (lad.call_bid is None)


# --------------------------------------------------------------------------------------------- #
# G15: node refusal (QL2)
# --------------------------------------------------------------------------------------------- #
def _node_oracle(K, C):
    return O.node_violation(K, C, S=S0, r=R, q=Q, T=T)


def _econ_node_oracle(K, C):
    """The contract §10.4 G15 / §1.4 oracle ``_p6_oracle.econ.node_violation`` (the ME-11
    lambda-form, a second independent port): keys "monotone" (B6), "slope" (B11), "convex" (B10)."""
    return OE.node_violation(K, C, right="call", discount=math.exp(-R * T))


def test_g15_injected_butterfly_is_refused_by_b10():
    K, C = nodes()
    C = C.copy()
    C[8] += 3.0                                                 # K 819.918 = 1.10 L
    with pytest.raises(LadderArbitrageError) as ei:
        QuoteLadder(strikes=K, calls=C, **MKT)
    e = ei.value
    assert isinstance(e, SC.StructureError) and isinstance(e, ValueError)
    want = _node_oracle(K, C)
    assert want["violated"] == ("B10.call_convex",)
    assert e.check_id == "B10.call_convex"
    assert e.magnitude > 0.0
    assert_close(e.magnitude, want["magnitude"]["B10.call_convex"], rtol=1e-9)
    econ = _econ_node_oracle(K, C)                              # contract-named oracle agrees
    assert_close(e.magnitude, econ["magnitude"]["convex"], rtol=1e-9)
    assert econ["magnitude"]["monotone"] <= 0.0 and econ["magnitude"]["slope"] <= 0.0
    assert_close(e.at_K, want["at_K"]["B10.call_convex"], rtol=1e-15)
    assert_close(e.at_K, 819.918, rtol=1e-12)
    first = e.report[0]
    assert first["check_id"] == "B10.call_convex" and first["severity"] == "ERROR"
    assert first["source"] == "node_battery" and first["interval"] == (7, 8, 9)
    nodes_ = [x for x in e.report if x["source"] == "node_battery"]
    assert [x["check_id"] for x in nodes_] == ["B10.call_convex"]
    assert_close(e.tol, first["tol"], rtol=1e-15)
    assert first["tol"] > 0.0 and e.unit == first["unit"]


def test_g15_injected_call_spread_is_refused_by_b6_first():
    K, C = nodes()
    C = C.copy()
    C[10] = C[9] + 0.5                                          # C(1.20 L) = C(1.15 L) + 0.5
    with pytest.raises(LadderArbitrageError) as ei:
        QuoteLadder(strikes=K, calls=C, **MKT)
    e = ei.value
    want = _node_oracle(K, C)
    assert want["violated"] == ("B6.call_monotone", "B10.call_convex")
    assert e.check_id == "B6.call_monotone"                     # check_chain order: B6 first
    assert_close(e.magnitude, want["magnitude"]["B6.call_monotone"], rtol=1e-9)
    assert_close(e.at_K, want["at_K"]["B6.call_monotone"], rtol=1e-15)   # 857.187 = 1.15 L
    node = [x for x in e.report if x["source"] == "node_battery"]
    assert [x["check_id"] for x in node] == ["B6.call_monotone", "B10.call_convex"]
    assert all(x["severity"] == "ERROR" and x["magnitude"] > 0.0 for x in node)
    assert_close(node[1]["magnitude"], want["magnitude"]["B10.call_convex"], rtol=1e-9)
    econ = _econ_node_oracle(K, C)                              # contract-named oracle agrees
    assert_close(e.magnitude, econ["magnitude"]["monotone"], rtol=1e-9)
    assert_close(node[1]["magnitude"], econ["magnitude"]["convex"], rtol=1e-9)
    # every failure is reported: the interpolant checks of the injected ladder follow
    ids = [x["check_id"] for x in e.report]
    assert ids.index("interp.convexity") > ids.index("B10.call_convex")
    assert "interp.monotone" in ids


@pytest.mark.parametrize("step", [0.05, 0.1])
def test_g15_clean_ladders_pass_the_node_battery(step):
    K, C = nodes(step=step)
    assert _node_oracle(K, C)["violated"] == ()
    if step == 0.05:
        lad = QuoteLadder(strikes=K, calls=C, **MKT)
        nb = lad.diagnostics["node_battery"]
        assert nb["passed"] and nb["n_errors"] == 0 and nb["measure"] == "traded"
        return
    with pytest.raises(LadderArbitrageError) as ei:            # refused by the interpolant only
        QuoteLadder(strikes=K, calls=C, **MKT)
    assert all(x["source"] == "interpolant" for x in ei.value.report)


def test_ladder_arbitrage_error_attributes_and_pickle():
    K, C = nodes()
    C = C.copy()
    C[8] += 3.0
    with pytest.raises(LadderArbitrageError) as ei:
        QuoteLadder(strikes=K, calls=C, **MKT)
    e = ei.value
    for f in ("at_K", "magnitude", "tol", "threshold"):
        assert isinstance(getattr(e, f), float), f
    for entry in e.report:
        for key in ("check_id", "interval", "K", "magnitude", "tol", "threshold", "unit"):
            assert key in entry, key
        with pytest.raises(TypeError):
            entry["magnitude"] = 0.0                            # read-only entries
    back = pickle.loads(pickle.dumps(e))
    assert type(back) is LadderArbitrageError
    assert back.check_id == e.check_id and back.unit == e.unit
    assert_close(back.magnitude, e.magnitude, rtol=1e-15)
    assert len(back.report) == len(e.report)
    with pytest.raises(ValueError):
        LadderArbitrageError(check_id="", at_K=1.0, magnitude=1.0, tol=1.0)
    with pytest.raises(ValueError, match="missing"):
        LadderArbitrageError(check_id="x", at_K=1.0, magnitude=1.0, tol=1.0,
                             report=({"check_id": "x"},))


# --------------------------------------------------------------------------------------------- #
# G18: deep-put bounds
# --------------------------------------------------------------------------------------------- #
def test_g18_deep_put_bounds_from_0p70():
    K, C = nodes()
    lad = ladder()
    K_d = M["ratios"][0] * L
    lo, hi = lad.deep_put_bounds(K_d)
    want = O.deep_put_bounds(K, C, K_d)
    assert isinstance(lo, float) and isinstance(hi, float)
    assert_close((lo, hi), want, rtol=1e-12, atol=1e-300)
    assert_close(hi, O.GOLDENS["G18"].values["bounds_0.70"][1], rtol=1e-12)
    assert hi > SC.DEEP_LEG_ATOL                                # bounds_exceed_tolerance case
    with pytest.raises(ValueError, match="K_d"):
        lad.deep_put_bounds(0.8 * L)
    with pytest.raises(ValueError, match="K_d"):
        lad.deep_put_bounds(-1.0)


@pytest.mark.parametrize("k_min", [0.5, 0.3, 0.2])
def test_g18_deep_put_upper_bounds_of_deeper_ladders(k_min):
    K, C = nodes(lo=k_min)
    band = 0.05                                                 # quotes that cover the wiggle
    lad = QuoteLadder(strikes=K, calls=C, call_bid=C - band, call_ask=C + band, **MKT)
    K_d = M["ratios"][0] * L
    lo, hi = lad.deep_put_bounds(K_d)
    up = O.mock_deep_put_upper(k_min)
    assert_close(hi, up["parity"], atol=1e-13, rtol=1e-12, label="parity")
    assert_close(hi, up["direct"], atol=1e-13, label="cancellation-free BS put")
    assert_close((lo, hi), O.deep_put_bounds(K, C, K_d), atol=1e-13, rtol=1e-12)
    assert 0.0 <= lo <= hi
    without_quotes = O.interp_report(K, C, S=S0, r=R, T=T)
    assert not without_quotes["passed"]                         # G16: global scope refuses it
    with pytest.raises(LadderArbitrageError) as ei:
        QuoteLadder(strikes=K, calls=C, **MKT)
    assert ei.value.check_id == without_quotes["first"]["check_id"]


# --------------------------------------------------------------------------------------------- #
# from_snapshot [X]
# --------------------------------------------------------------------------------------------- #
def _snapshot():
    K = nodes()[0]
    return bs_chain(S0, R, Q, lambda k, tau: O.mock_skew(k), [0.5, 1.0], K, rel_spread=0.02)


def test_from_snapshot_nodes_are_the_call_mids_with_bid_ask():
    snap = _snapshot()
    lad = QuoteLadder.from_snapshot(snap, 1.0)
    rows = np.flatnonzero((snap.tau == 1.0) & (snap.right == "call"))
    rows = rows[np.argsort(snap.K[rows])]
    assert_close(lad.strikes, snap.K[rows], rtol=1e-15)
    assert_close(lad.calls, snap.mid[rows], rtol=1e-15)
    assert_close(lad.call_bid, snap.bid[rows], rtol=1e-15)
    assert_close(lad.call_ask, snap.ask[rows], rtol=1e-15)
    assert_close((lad.spot, lad.T), (float(snap.S), 1.0), rtol=1e-15)
    assert_close((lad.r, lad.q), (R, Q), rtol=1e-15)
    # the mids are the BS skew calls (own BSM)
    assert_close(lad.calls, nodes()[1], rtol=1e-12)
    assert lad.name == "SYN:tau=1"
    assert QuoteLadder.from_snapshot(snap, 0.5, name="half").name == "half"
    assert lad.measures["call_bid"] == ("traded",)


def test_from_snapshot_refuses_an_unknown_expiry_and_bad_input():
    snap = _snapshot()
    with pytest.raises(ValueError, match="expiry"):
        QuoteLadder.from_snapshot(snap, 0.75)
    with pytest.raises(ValueError, match="expiry"):
        QuoteLadder.from_snapshot(snap, -1.0)
    with pytest.raises(ValueError, match="snapshot"):
        QuoteLadder.from_snapshot({"K": [1.0]}, 1.0)
    bad = dataclasses.replace(snap, mid=np.where(snap.K > 1000.0, np.nan, snap.mid))
    with pytest.raises(ValueError, match="snapshot"):
        QuoteLadder.from_snapshot(bad, 1.0)


def _bs_put_direct(K):
    """BS put at the mock skew from the put formula (in-test scipy; no parity, no ladder)."""
    from scipy.stats import norm
    K = np.asarray(K, dtype=float)
    sig = O.mock_skew(K)
    u = sig * math.sqrt(T)
    d1 = (np.log(S0 / K) + (R - Q + 0.5 * sig * sig) * T) / u
    return K * math.exp(-R * T) * norm.cdf(-(d1 - u)) - S0 * math.exp(-Q * T) * norm.cdf(-d1)


@pytest.mark.parametrize("frac", [0.69, 0.695, 0.70])
def test_g18_deep_put_lower_bound_is_the_positive_chord_just_below_k_min(frac):
    """Review R5-05: every other G18 case has lower bound 0 (the chord is negative at
    0.01 L), so the chord formula was never exercised. Just below K_1 = 0.70 L the chord
    P_1 + (K_d - K_1)(P_2 - P_1)/(K_2 - K_1) is positive. Expected values: puts at 0.70 L / 0.75 L
    from the BS put formula at the mock skew (in-test scipy, not parity), hand chord and ratio."""
    K, C = nodes()
    lad = ladder()
    K1, K2 = float(K[0]), float(K[1])
    P1, P2 = (float(v) for v in _bs_put_direct([K1, K2]))
    K_d = frac * L
    want_lo = P1 + (K_d - K1) * (P2 - P1) / (K2 - K1)
    want_hi = K_d / K1 * P1
    assert want_lo > 0.0                                        # the case the review asked for
    lo, hi = lad.deep_put_bounds(K_d)
    # parity puts vs direct puts differ by rounding of a ~600 call: absolute currency tolerance
    assert_close(lo, want_lo, rtol=1e-12, atol=1e-11, label="lower (chord)")
    assert_close(hi, want_hi, rtol=1e-12, atol=1e-11, label="upper (ratio)")
    assert_close((lo, hi), O.deep_put_bounds(K, C, K_d), rtol=1e-12, atol=1e-13, label="oracle")
    assert 0.0 < lo <= hi
    if frac == 0.70:
        assert_close(lo, hi, rtol=1e-14, label="K_d = K_1 pins the put")
