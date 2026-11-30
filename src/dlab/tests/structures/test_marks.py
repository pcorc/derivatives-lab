"""``dlab.structures.marks``: strike-only vol marks (Phase 4 interface contract §4; gate G2a).

Goldens come from ``dlab.tests._p4_oracle`` (its own ``skew`` transcription and the MOCK_MARKS
constants, ERRATA MC8), from integer arithmetic on the inputs, or from ``numpy`` evaluated in the
test; never from ``dlab.structures``.

Covered: the mock skew values (MC8: 17.2 / 16.3 / 15.0% and the harmless 0.567913 deep-strike
extrapolation), R1 shapes, input policy (K <= 0 or inf raises, NaN propagates), the frozen forward
and sticky-strike invariance under a spot bump (ERRATA DO-17) next to the re-anchoring mutant,
slope 0 = flat, PerLegMarks (exact nodes, declared interpolation, no silent extrapolation, flat
extrapolation; DO-20 PCHIP note), ``shifted`` (S9 vol bumps; negative vols refused), and the
CalibratedSurfaceAdapter stub (plan Phase 7).

Sources: Phase 4 interface contract §4, §0.3 (S9, S11), §0.5; SPEC §3.4, §5.2; catalog DO.C02,
DO.C03 (stub only); ERRATA DO-03, DO-06, DO-17, DO-20, MC8.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
from scipy import optimize
from scipy.interpolate import PchipInterpolator

from dlab.structures import marks as MK
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
ATM, SL, FL = O.MOCK["skew"]["atm"], O.MOCK["skew"]["slope"], O.MOCK["skew"]["floor"]
F0 = O.forward(S0, R, Q, T)


def mock_skew(**kw):
    return MK.LogMoneynessSkew(atm=ATM, slope=SL, floor=FL, forward=F0, **kw)


# --------------------------------------------------------------------------------------------- #
# LogMoneynessSkew: values, frozen forward, R1
# --------------------------------------------------------------------------------------------- #
def test_mock_skew_values_mc8():
    """sigma(x S0) at x = 0.9 / 1.0 / 1.1568 / 0.01 vs the oracle closed form (rtol 1e-12)."""
    assert_close(F0, O.MOCK_F0, rtol=1e-15, label="F0 = S0 e^{(r-q)T}")
    m = mock_skew()
    for x, golden in O.MOCK_MARKS.items():
        got = m(x * S0)
        assert type(got) is float
        assert_close(got, O.skew(x * S0, ATM, SL, FL, O.MOCK_F0), rtol=1e-12, label=f"x={x}")
        assert_close(got, golden, rtol=1e-12, label=f"x={x} constant")
    # the printed 6-dp values (S15: documentation strings, checked alongside the 1e-12 check)
    printed = {0.9: "0.171929", 1.0: "0.162658", 1.1568: "0.149840", 0.01: "0.567913"}
    for x, text in printed.items():
        assert f"{m(x * S0):.6f}" == text


def test_at_forward_computes_the_forward_once():
    m = MK.LogMoneynessSkew.at_forward(atm=ATM, slope=SL, floor=FL, spot=S0, r=R, q=Q, T=T)
    assert_close(m.forward, O.MOCK_F0, rtol=1e-15)
    assert_close([m.atm, m.slope, m.floor], [ATM, SL, FL], rtol=1e-15)
    assert m.name == "log_moneyness_skew"
    # F at T = 364/365 is re-anchored (contract S3: mock_skew(T=364/365))
    m2 = MK.LogMoneynessSkew.at_forward(atm=ATM, slope=SL, floor=FL, spot=S0, r=R, q=Q,
                                        T=364 / 365)
    assert_close(m2.forward, S0 * math.exp((R - Q) * 364 / 365), rtol=1e-15)


def test_with_forward_and_with_params():
    m = mock_skew()
    m2 = m.with_forward(800.0)
    assert_close(m2.forward, 800.0, rtol=1e-15)
    assert_close(m.forward, F0, rtol=1e-15)                         # immutable original
    m3 = m.with_params(atm=0.20, slope=0.0)
    assert_close([m3.atm, m3.slope, m3.floor, m3.forward], [0.20, 0.0, FL, F0], rtol=1e-15,
                 atol=1e-300)
    with pytest.raises(ValueError, match="atm"):
        m.with_params(atm=-0.1)
    with pytest.raises(ValueError, match="bogus"):
        m.with_params(bogus=1.0)
    # R2-F6(d): an explicit re-anchoring is validated like the constructor (forward finite > 0)
    for bad in (0.0, -1.0, np.nan, np.inf, True, "800"):
        with pytest.raises(ValueError, match="forward"):
            m.with_forward(bad)


def test_slope_zero_is_flat():
    m = mock_skew().with_params(slope=0.0)
    K = np.array([0.01, 0.5, 0.9, 1.0, 1.1568, 3.0]) * S0
    assert_close(m(K), np.full(K.shape, ATM), rtol=1e-15)


def test_floor_binds():
    m = mock_skew()
    K_far = 10.0 * S0                       # 0.16 - 0.55 ln(10 S0/F0) 0.16 < 0.09
    assert_close(O.skew(K_far, ATM, SL, FL, F0), FL, rtol=1e-15)
    assert m(K_far) == pytest.approx(FL, rel=1e-15)


@pytest.mark.parametrize("marks", [
    lambda: MK.FlatVol(0.16), mock_skew,
    lambda: MK.PerLegMarks(strikes=[0.5 * S0, S0, 2 * S0], vols=[0.2, 0.16, 0.14],
                           extrapolation="flat"),
    lambda: MK.FlatVol(0.16).shifted(0.01)], ids=["flat", "skew", "per_leg", "shifted"])
def test_r1_shapes(marks):
    m = marks()
    assert type(m(S0)) is float
    assert type(m(np.float64(S0))) is float
    assert type(m(np.array(S0))) is float
    out1 = m(np.array([S0]))
    assert isinstance(out1, np.ndarray) and out1.shape == (1,)
    K23 = np.linspace(0.8, 1.3, 6).reshape(2, 3) * S0
    out23 = m(K23)
    assert out23.shape == (2, 3) and out23.dtype == np.float64
    assert_close(out23.ravel(), [m(float(k)) for k in K23.ravel()], rtol=1e-15)
    assert isinstance(m, MK.VolMarks)                 # runtime-checkable protocol


@pytest.mark.parametrize("marks", [lambda: MK.FlatVol(0.16), mock_skew,
                                   lambda: MK.PerLegMarks(strikes=[1.0, 2.0], vols=[0.2, 0.1],
                                                          extrapolation="flat"),
                                   lambda: MK.FlatVol(0.16).shifted(0.01)],
                         ids=["flat", "skew", "per_leg", "shifted"])
def test_strike_input_policy(marks):
    """K <= 0 or +/-inf raises ValueError naming K; NaN propagates cell by cell."""
    m = marks()
    for bad in (0.0, -1.0, np.inf, -np.inf, np.array([1.0, np.inf])):
        with pytest.raises(ValueError, match="K"):
            m(bad)
    for bad in (None, "100", [1.0, None]):
        with pytest.raises(ValueError, match="K"):
            m(bad)
    out = m(np.array([1.5, np.nan]))
    assert np.isfinite(out[0]) and np.isnan(out[1])
    assert math.isnan(m(float("nan")))


class _NDSub(np.ndarray):
    """A plain ndarray subclass (test-local)."""


@pytest.mark.parametrize("marks", [lambda: MK.FlatVol(0.16), mock_skew,
                                   lambda: MK.PerLegMarks(strikes=[0.5 * S0, 2.0 * S0],
                                                          vols=[0.2, 0.1]),
                                   lambda: mock_skew().shifted(0.01)],
                         ids=["flat", "skew", "per_leg", "shifted"])
def test_masked_and_subclass_strikes(marks):
    """R2-F3: a numpy MaskedArray of float64 strikes used to take the float64 fast path, so the
    marks did masked arithmetic (sigma = atm, 0.16, at the masked 1.1 S0 cell of the skew) while
    the BS engine priced the underlying data strike: an inconsistent, plausible price. A masked
    array is now refused (ValueError naming K: pass NaN to mark a missing strike), and any other
    ndarray subclass is converted to a plain float64 array (same values as the plain input)."""
    m = marks()
    mk = np.ma.masked_array([0.9 * S0, 1.1 * S0], mask=[False, True])
    with pytest.raises(ValueError, match="K"):
        m(mk)
    with pytest.raises(ValueError, match="K"):
        m(np.ma.masked_array([0.9 * S0, 1.1 * S0]))               # no cell masked: still refused
    K = np.array([0.9, 1.1]) * S0
    out = m(K.view(_NDSub))
    assert type(out) is np.ndarray and out.dtype == np.float64
    assert_close(out, m(K), rtol=1e-15)


def test_constructor_validation():
    for kw in (dict(atm=0.0), dict(atm=-0.1), dict(floor=0.0), dict(forward=0.0),
               dict(forward=np.inf), dict(slope=np.nan), dict(atm=True), dict(atm="0.16")):
        args = dict(atm=ATM, slope=SL, floor=FL, forward=F0) | kw
        with pytest.raises(ValueError, match=next(iter(kw))):
            MK.LogMoneynessSkew(**args)
    for bad in (-0.01, np.nan, np.inf, True, "0.16", None):
        with pytest.raises(ValueError, match="sigma"):
            MK.FlatVol(bad)
    assert_close(MK.FlatVol(0.0)(S0), 0.0, atol=1e-300)     # sigma >= 0 is allowed
    for kw in (dict(spot=0.0), dict(spot=np.nan), dict(r=np.inf), dict(q=np.nan), dict(T=-1.0)):
        args = dict(atm=ATM, slope=SL, floor=FL, spot=S0, r=R, q=Q, T=T) | kw
        with pytest.raises(ValueError, match=next(iter(kw))):
            MK.LogMoneynessSkew.at_forward(**args)
    with pytest.raises(ValueError, match="name"):
        MK.FlatVol(0.16, name="")


def test_value_types_compare_by_value_and_hash():
    assert MK.FlatVol(0.16) == MK.FlatVol(0.16)
    assert mock_skew() == mock_skew() and hash(mock_skew()) == hash(mock_skew())
    assert mock_skew() != mock_skew().with_forward(F0 * 1.02)
    assert MK.FlatVol(0.16).shifted(0.01) == MK.FlatVol(0.16).shifted(0.01)
    with pytest.raises(dataclasses.FrozenInstanceError):
        mock_skew().forward = 1.0                                     # type: ignore[misc]


# --------------------------------------------------------------------------------------------- #
# sticky strike (S9; ERRATA DO-17)
# --------------------------------------------------------------------------------------------- #
def test_sticky_strike_invariance_under_spot_bump():
    """Rebuilding the pricer with a +2% spot and the SAME marks object leaves every leg's
    sigma(K_i) unchanged (atol 1e-15): marks never see spot. The re-anchoring mutant (at_forward
    at the bumped spot) moves sigma by 0.55 x 0.16 x ln 1.02 = 1.74263e-3 at unfloored strikes."""
    from dlab.structures.pricing import BSMarksPricer
    m = mock_skew()
    strikes = {"deep": 0.01 * S0, "buffer_start": S0, "buffer_end": 0.9 * S0,
               "cap": O.T1["bs_skew"]["plug"]}
    p0 = BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=m)
    p1 = p0.with_market(spot=1.02 * S0)
    assert p1.marks is m and p1.spot == pytest.approx(1.02 * S0, rel=1e-15)
    base = {role: p0.leg_sigma(K, role=role) for role, K in strikes.items()}
    for role, K in strikes.items():
        assert_close(p1.leg_sigma(K, role=role), base[role], atol=1e-15, label=role)
    # mutant: re-anchor F at the bumped spot (sticky moneyness)
    mutant = MK.LogMoneynessSkew.at_forward(atm=ATM, slope=SL, floor=FL, spot=1.02 * S0, r=R,
                                            q=Q, T=T)
    shift = SL * ATM * math.log(1.02)
    assert_close(shift, 1.74263e-3, atol=5e-9)
    for role, K in strikes.items():
        moved = mutant(K) - base[role]
        assert_close(moved, shift, rtol=1e-9, label=f"mutant {role}")   # all four unfloored


# --------------------------------------------------------------------------------------------- #
# PerLegMarks
# --------------------------------------------------------------------------------------------- #
NODES_K = np.array([0.80, 0.90, 1.00, 1.15, 1.30]) * S0


def _skew_nodes():
    return NODES_K, np.asarray(O.skew(NODES_K, ATM, SL, FL, F0))


@pytest.mark.parametrize("interp", ["linear_logk", "pchip_logk"])
def test_per_leg_marks_exact_nodes_and_interpolation(interp):
    Ks, vols = _skew_nodes()
    m = MK.PerLegMarks(strikes=Ks, vols=vols, interpolation=interp)
    assert_close(m(Ks), vols, rtol=1e-15, label="nodes (array)")
    for k, v in zip(Ks, vols):
        assert_close(m(float(k)), v, rtol=1e-15, label=f"node {k}")
    Kq = np.linspace(Ks[0], Ks[-1], 57)
    if interp == "linear_logk":
        want = np.interp(np.log(Kq), np.log(Ks), vols)
    else:
        want = PchipInterpolator(np.log(Ks), vols)(np.log(Kq))
    assert_close(m(Kq), want, rtol=1e-13, label=interp)


def test_per_leg_marks_pchip_is_monotone_between_nodes():
    """PCHIP preserves monotonicity (not convexity; ERRATA DO-20): no overshoot between nodes."""
    Ks, vols = _skew_nodes()                                   # vols decrease in K
    m = MK.PerLegMarks(strikes=Ks, vols=vols, interpolation="pchip_logk")
    s = m(np.linspace(Ks[0], Ks[-1], 2001))
    assert np.all(np.diff(s) <= 1e-15)
    assert s.min() >= vols.min() - 1e-15 and s.max() <= vols.max() + 1e-15


def test_per_leg_marks_refuses_undeclared_extrapolation():
    Ks, vols = _skew_nodes()
    m = MK.PerLegMarks(strikes=Ks, vols=vols)
    assert m.extrapolation is None and m.interpolation == "linear_logk"
    for K in (0.01 * S0, 0.79 * S0, 1.31 * S0, 3.0 * S0):
        with pytest.raises(ValueError, match="outside") as exc:
            m(K)
        text = str(exc.value)
        assert f"{K!r}" in text or f"{K:.10g}" in text                 # names K
        assert f"{Ks[0]:.10g}" in text and f"{Ks[-1]:.10g}" in text       # names the range
    with pytest.raises(ValueError, match="outside"):
        m(np.array([S0, 1.31 * S0]))                             # one cell out: the call raises
    assert math.isnan(m(float("nan")))                           # NaN is missing, not out of range


def test_per_leg_marks_pchip_refuses_undeclared_extrapolation():
    """R2-F6(d): PCHIP with extrapolation=None refuses out-of-range strikes on both sides (the
    interpolant itself is built with extrapolate=False), naming K and the node range."""
    Ks, vols = _skew_nodes()
    m = MK.PerLegMarks(strikes=Ks, vols=vols, interpolation="pchip_logk")
    assert m.extrapolation is None
    for K in (0.01 * S0, 0.79 * S0, 1.31 * S0, 3.0 * S0):
        with pytest.raises(ValueError, match="outside") as exc:
            m(K)
        text = str(exc.value)
        assert f"{K!r}" in text and f"{Ks[0]:.10g}" in text and f"{Ks[-1]:.10g}" in text
    with pytest.raises(ValueError, match="outside"):
        m(np.array([[S0, 1.0 * S0], [S0, 0.5 * S0]]))
    assert_close(m(np.array([Ks[0], Ks[-1]])), [vols[0], vols[-1]], rtol=1e-15)   # ends: inside


@pytest.mark.parametrize("interp", ["linear_logk", "pchip_logk"])
def test_per_leg_marks_flat_extrapolation(interp):
    Ks, vols = _skew_nodes()
    m = MK.PerLegMarks(strikes=Ks, vols=vols, interpolation=interp, extrapolation="flat")
    assert_close(m(np.array([0.01 * S0, 0.5 * S0])), [vols[0], vols[0]], rtol=1e-15)
    assert_close(m(np.array([1.5 * S0, 10 * S0])), [vols[-1], vols[-1]], rtol=1e-15)


def test_per_leg_marks_validation_and_read_only():
    good = dict(strikes=[100.0, 110.0], vols=[0.2, 0.18])
    bad_cases = [
        (dict(strikes=[100.0], vols=[0.2]), "strikes"),
        (dict(strikes=[110.0, 100.0], vols=[0.2, 0.18]), "strikes"),
        (dict(strikes=[100.0, 100.0], vols=[0.2, 0.18]), "strikes"),
        (dict(strikes=[0.0, 100.0], vols=[0.2, 0.18]), "strikes"),
        (dict(strikes=[100.0, np.inf], vols=[0.2, 0.18]), "strikes"),
        (dict(strikes=[100.0, 110.0], vols=[0.2, -0.1]), "vols"),
        (dict(strikes=[100.0, 110.0], vols=[0.2, np.nan]), "vols"),
        (dict(strikes=[100.0, 110.0], vols=[0.2]), "vols"),
        (dict(strikes=[[100.0, 110.0]], vols=[[0.2, 0.18]]), "strikes"),
        (dict(good, interpolation="cubic"), "interpolation"),
        (dict(good, extrapolation="linear"), "extrapolation"),
        (dict(good, name=""), "name"),
    ]
    for kw, field in bad_cases:
        with pytest.raises(ValueError, match=field):
            MK.PerLegMarks(**kw)
    src_k, src_v = np.array([100.0, 110.0]), np.array([0.2, 0.18])
    m = MK.PerLegMarks(strikes=src_k, vols=src_v)
    src_v[0] = 9.0                                              # a copy is stored
    assert_close(m(100.0), 0.2, rtol=1e-15)
    for arr in (m.strikes, m.vols):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 1.0
    assert m.name == "per_leg"


def test_per_leg_marks_from_skew_reports_cap_distance():
    """PerLegMarks built from the mock skew at 5 strikes solves (in-test brentq on the BS
    marks pricer) to a cap whose distance from the skew cap 15.6756% is REPORTED, not pinned
    (contract §4). Interpolation error between nodes is the only possible difference. Measured
    6.7e-12 bp for both interpolants: the unfloored skew is linear in ln K (the floor binds only
    above 2.28 S0), so linear_logk and PCHIP reproduce it between the nodes 0.80-1.30 S0, and the
    deep leg's flat-extrapolated vol (0.1719 instead of 0.5679) has no value effect (deep vega
    9.5e-14 per share)."""
    from dlab.structures.pricing import BSMarksPricer
    Ks, vols = _skew_nodes()
    out = {}
    for interp in ("linear_logk", "pchip_logk"):
        m = MK.PerLegMarks(strikes=Ks, vols=vols, interpolation=interp, extrapolation="flat")
        p = BSMarksPricer(spot=S0, r=R, q=Q, T=T, marks=m)
        fixed = (p.price(0.01 * S0, "call", role="deep") + p.price(S0, "put", role="buffer_start")
                 - p.price(0.9 * S0, "put", role="buffer_end"))
        budget = O.MOCK["multiplier"] * S0
        plug = optimize.brentq(lambda K: fixed - p.price(K, "call", role="cap") - budget,
                               1.01 * S0, 3.0 * S0, xtol=1e-12)
        out[interp] = (plug / S0 - 1.0 - O.T1["bs_skew"]["cap"]) / 1e-4
    print(f"\nPerLegMarks(5 skew nodes) cap - skew cap, bp: {out}")
    for interp, dbp in out.items():
        assert math.isfinite(dbp) and abs(dbp) < 100.0, (interp, dbp)


# --------------------------------------------------------------------------------------------- #
# shifted (vol bumps; DO-03 bump semantics are applied by the pricer per role)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("marks", [lambda: MK.FlatVol(0.16), mock_skew,
                                   lambda: MK.PerLegMarks(strikes=NODES_K,
                                                          vols=O.skew(NODES_K, ATM, SL, FL, F0),
                                                          extrapolation="flat")],
                         ids=["flat", "skew", "per_leg"])
def test_shifted_adds_dv_everywhere(marks):
    m = marks()
    sm = m.shifted(0.01)
    assert isinstance(sm, MK.ShiftedMarks) and sm.base is m
    assert_close(sm.dv, 0.01, rtol=1e-15)
    assert isinstance(sm, MK.VolMarks) and isinstance(sm.name, str) and sm.name
    K = np.array([0.01, 0.9, 1.0, 1.1568, 1.5, 3.0]) * S0
    assert_close(sm(K), m(K) + 0.01, rtol=1e-15, atol=1e-17)
    assert_close(sm.shifted(-0.01)(K), m(K), atol=1e-15)          # composes


def test_shifted_refuses_negative_vols():
    m = MK.FlatVol(0.16)
    assert_close(m.shifted(-0.16)(S0), 0.0, atol=1e-300)           # sigma = 0 is allowed
    with pytest.raises(ValueError, match="dv") as exc:
        m.shifted(-0.2)(S0)
    assert "K" in str(exc.value)
    skew = mock_skew()
    with pytest.raises(ValueError, match="dv"):
        skew.shifted(-0.1)(np.array([S0, 3.0 * S0]))               # floored 0.09 - 0.1 < 0
    for bad in (np.nan, np.inf, True, "0.01"):
        with pytest.raises(ValueError, match="dv"):
            m.shifted(bad)
    with pytest.raises(ValueError, match="base"):
        MK.ShiftedMarks(base=0.16, dv=0.01)


# --------------------------------------------------------------------------------------------- #
# deferred: calibrated surfaces (plan Phase 7)
# --------------------------------------------------------------------------------------------- #
def test_calibrated_surface_adapter_is_a_stub():
    """Pointer (Phase 7 contract §7.2 "stub test replaced", §13.1 B6-start edit): the Phase 4 stub
    is replaced by the Phase 7 adapter body; its acceptance tests live in
    ``tests/structures/test_calibrated_surface_adapter.py``. Here only the name stays a class in
    ``marks.__all__`` that refuses a call without a source."""
    assert isinstance(MK.CalibratedSurfaceAdapter, type)
    assert "CalibratedSurfaceAdapter" in MK.__all__
    with pytest.raises(TypeError):
        MK.CalibratedSurfaceAdapter()


def test_module_exports():
    assert set(MK.__all__) == {"VolMarks", "FlatVol", "LogMoneynessSkew", "PerLegMarks",
                               "ShiftedMarks", "CalibratedSurfaceAdapter"}
