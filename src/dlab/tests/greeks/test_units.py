"""Tests for dlab.greeks.units — the display layer (catalog GP.C03, GV.C03, GP.C15 display numbers).

Golden values come from the hand formulas of SPEC_GREEK_PNL_ATTRIBUTION §3.10 / §9.4 and
SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.3 (re-typed here, independently of the module), and from
repricing with dlab.models.black_scholes.price (the meaning of each display number), never from
the code under test. Comparisons use rel 1e-12 (ERRATA GP-07, GP-20: 100*(0.50+0.01+0.15-0.08)
is 58.00000000000001 in IEEE doubles).
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import itertools

import numpy as np
import pytest

from dlab.core.result import GREEK_FIELDS, VEGA_KINDS, GreekVector
from dlab.greeks import units
from dlab.greeks.units import (
    ConventionSet,
    DisplayGreeks,
    HedgeFlow,
    cash_gamma_1pct,
    delta_dollars,
    display_units,
    from_display,
    gamma_pnl_1pct,
    hedge_flow,
    to_display,
)
from dlab.models.black_scholes import price as bs_price
from dlab.tests._helpers import assert_close

REL = 1e-12

ALL_CONVENTIONS = [
    ConventionSet(time_basis=tb, vol_point=vp, rate_unit=ru, gamma=g, futures_multiplier=mf)
    for tb, vp, ru, g, mf in itertools.product(
        (365, 252), (0.01, 1.0), (0.01, 1e-4), ("pnl_1pct", "cash_1pct"), (None, 50.0)
    )
]


def _conv_id(c: ConventionSet) -> str:
    return f"A{c.time_basis}-vp{c.vol_point:g}-ru{c.rate_unit:g}-{c.gamma}-mf{c.futures_multiplier}"


def full_vector(shape=(), seed=7, vega_kind="sigma") -> GreekVector:
    """A GreekVector with every field (incl. extras['rho_b']) set to arbitrary nonzero values."""
    rng = np.random.default_rng(seed)

    def draw():
        x = rng.uniform(0.1, 3.0, size=shape) * rng.choice([-1.0, 1.0], size=shape)
        return float(x) if shape == () else x

    kw = {f: draw() for f in GREEK_FIELDS}
    return GreekVector(kw.pop("delta"), kw.pop("gamma"), kw.pop("vega"), kw.pop("theta"),
                       kw.pop("rho"), {"rho_b": draw()}, vega_kind=vega_kind, **kw)


def expected_display(g: GreekVector, S, n, M, c: ConventionSet) -> dict:
    """Hand formulas (GP §3.10, GV §3.3), written independently of the module."""
    N = n * M
    A, vp, ru, mf = c.time_basis, c.vol_point, c.rate_unit, c.futures_multiplier
    out = {
        "delta_units": N * g.delta,
        "delta_dollars": N * g.delta * S,
        "gamma_units": N * g.gamma,
        "vega": N * g.vega * vp,
        "theta": N * g.theta / A,
        "rho": N * g.rho * ru,
        "rho_b": N * g.extras["rho_b"] * ru,
        "epsilon": N * g.epsilon * ru,
        "vanna": N * g.vanna * vp,
        "volga": N * g.volga * vp * vp,
        "charm": N * g.charm / A,
        "veta": N * g.veta * vp / A,
        "speed": N * g.speed,
        "zomma": N * g.zomma * vp,
        "color": N * g.color / A,
        "ultima": N * g.ultima * vp ** 3,
    }
    if c.gamma == "pnl_1pct":
        out["gamma_pnl_1pct"] = N * 0.5 * g.gamma * (0.01 * S) ** 2
    else:
        out["cash_gamma_1pct"] = N * g.gamma * S ** 2 / 100.0
    if mf is not None:
        out["delta_futures"] = N * g.delta / mf
        out["gamma_futures_1pct"] = N * g.gamma * 0.01 * S / mf
        out["vanna_futures"] = N * g.vanna * vp / mf
        out["charm_futures"] = N * g.charm / (A * mf)
    return out


# --------------------------------------------------------------------------------------------
# ConventionSet
# --------------------------------------------------------------------------------------------

def test_convention_set_defaults_are_owner_decision_d5():
    c = ConventionSet()
    assert c.time_basis == 365          # D5: calendar day
    assert c.vol_point == 0.01
    assert c.rate_unit == 0.01
    assert c.gamma == "pnl_1pct"
    assert c.futures_multiplier is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        c.time_basis = 252  # type: ignore[misc]


@pytest.mark.parametrize("kwargs", [
    {"time_basis": 360}, {"time_basis": 0}, {"time_basis": True}, {"time_basis": "365"},
    {"vol_point": 0.1}, {"vol_point": 0.0}, {"vol_point": None},
    {"rate_unit": 0.001}, {"rate_unit": 1.0},
    {"gamma": "usd"}, {"gamma": "PNL_1PCT"}, {"gamma": None},
    {"futures_multiplier": 0.0}, {"futures_multiplier": -50.0}, {"futures_multiplier": np.inf},
    {"futures_multiplier": np.nan}, {"futures_multiplier": True}, {"futures_multiplier": "50"},
])
def test_convention_set_rejects_invalid_options(kwargs):
    with pytest.raises(ValueError):
        ConventionSet(**kwargs)


def test_convention_set_accepts_numpy_scalars():
    c = ConventionSet(time_basis=np.int64(252), vol_point=np.float64(1.0),
                      rate_unit=np.float64(1e-4), futures_multiplier=np.float64(50))
    assert c.time_basis == 252 and isinstance(c.time_basis, int)
    assert isinstance(c.futures_multiplier, float)


# --------------------------------------------------------------------------------------------
# Scaling factors and round trips
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("conv", ALL_CONVENTIONS, ids=_conv_id)
def test_display_values_match_hand_formulas_for_every_option(conv):
    g = full_vector()
    S, n, M = 101.3, -7.0, 100.0
    d = to_display(g, spot=S, quantity=n, multiplier=M, conventions=conv)
    exp = expected_display(g, S, n, M, conv)
    assert set(d.keys()) == set(exp)
    for k, v in exp.items():
        assert_close(d[k], v, rtol=REL, label=k)


@pytest.mark.parametrize("conv", ALL_CONVENTIONS, ids=_conv_id)
@pytest.mark.parametrize("vega_kind", VEGA_KINDS)
def test_round_trip_raw_display_raw_every_field_every_option(conv, vega_kind):
    g = full_vector(shape=(4, 3), seed=11, vega_kind=vega_kind)
    S = np.array([[50.0], [100.0], [4000.0], [7500.0]])
    n = np.array([-1000.0, 1.0, 3.0])
    back = from_display(to_display(g, spot=S, quantity=n, multiplier=100.0, conventions=conv))
    assert isinstance(back, GreekVector)
    assert back.vega_kind == vega_kind
    for f in GREEK_FIELDS:
        assert_close(getattr(back, f), getattr(g, f), rtol=REL, atol=1e-300, label=f)
    assert_close(back.extras["rho_b"], g.extras["rho_b"], rtol=REL, label="rho_b")


@pytest.mark.parametrize("conv", ALL_CONVENTIONS, ids=_conv_id)
def test_round_trip_display_raw_display(conv):
    g = full_vector(seed=3)
    d1 = to_display(g, spot=250.0, quantity=-12.0, multiplier=50.0, conventions=conv)
    d2 = to_display(from_display(d1), spot=250.0, quantity=-12.0, multiplier=50.0,
                    conventions=conv)
    assert set(d1.keys()) == set(d2.keys())
    for k in d1.keys():
        assert_close(d2[k], d1[k], rtol=REL, label=k)
        assert d2.unit(k) == d1.unit(k)


def test_every_greek_field_has_a_display_value():
    sources = set(units.DISPLAY_SOURCES.values())
    assert set(GREEK_FIELDS) | {"rho_b"} == sources
    d = to_display(full_vector(), spot=100.0, conventions=ConventionSet(futures_multiplier=50.0))
    shown = {units.DISPLAY_SOURCES[k] for k in d.keys()}
    assert shown == set(GREEK_FIELDS) | {"rho_b"}


def test_missing_fields_stay_missing_not_zero():
    g = GreekVector(delta=0.4, vega=20.0)
    d = to_display(g, spot=100.0, quantity=2.0)
    assert set(d.keys()) == {"delta_units", "delta_dollars", "vega"}
    back = from_display(d)
    assert back.gamma is None and back.theta is None and back.vanna is None
    assert "rho_b" not in back.extras
    assert_close(back.delta, 0.4, rtol=REL)
    assert_close(back.vega, 20.0, rtol=REL)


def test_theta_per_calendar_day_vs_per_session():
    g = GreekVector(theta=-29.2, charm=-0.73, veta=-12.0, color=0.5)
    day = to_display(g, spot=100.0, conventions=ConventionSet(time_basis=365))
    ses = to_display(g, spot=100.0, conventions=ConventionSet(time_basis=252))
    assert_close(day["theta"], -0.08, rtol=REL)
    assert_close(ses["theta"], -29.2 / 252.0, rtol=REL)
    assert_close(day["charm"], -0.73 / 365.0, rtol=REL)
    assert_close(ses["charm"], -0.73 / 252.0, rtol=REL)
    assert_close(day["veta"], -12.0 * 0.01 / 365.0, rtol=REL)
    assert_close(ses["color"], 0.5 / 252.0, rtol=REL)
    for k in ("theta", "charm", "veta", "color"):
        assert "calendar day" in day.unit(k)
        assert "trading session" in ses.unit(k)
        assert "trading session" not in day.unit(k)


def test_vega_per_vol_point_is_raw_times_001_and_per_unit_option():
    g = GreekVector(vega=24.7366)
    assert_close(to_display(g, spot=100.0)["vega"], 0.247366, rtol=REL)
    assert_close(to_display(g, spot=100.0, conventions=ConventionSet(vol_point=1.0))["vega"],
                 24.7366, rtol=REL)
    assert "vol point" in to_display(g, spot=100.0).unit("vega")
    assert "1.00" in to_display(g, spot=100.0, conventions=ConventionSet(vol_point=1.0)).unit("vega")


def test_rate_unit_percent_and_basis_point():
    g = GreekVector(rho=15.546, epsilon=-17.0, extras={"rho_b": -1.87})
    pct = to_display(g, spot=100.0, conventions=ConventionSet(rate_unit=0.01))
    bp = to_display(g, spot=100.0, conventions=ConventionSet(rate_unit=1e-4))
    for k, raw in (("rho", 15.546), ("epsilon", -17.0), ("rho_b", -1.87)):
        assert_close(pct[k], raw * 0.01, rtol=REL)
        assert_close(bp[k], raw * 1e-4, rtol=REL)
        assert "1%" in pct.unit(k) and "1 bp" in bp.unit(k)
    assert "q fixed" in pct.unit("rho")
    assert "b = r - q fixed" in pct.unit("rho_b")
    assert "r fixed" in pct.unit("epsilon")


# --------------------------------------------------------------------------------------------
# Infographic (SPEC_GREEK_PNL_ATTRIBUTION §9.4; ERRATA GP-07, GP-20) — M = 1, n = 100
# --------------------------------------------------------------------------------------------

S0 = 100.0
PRINTED = {"delta_units": 0.50, "gamma_units": 0.02, "vega": 0.15, "theta": -0.08}  # per option


def _printed_per_option() -> DisplayGreeks:
    """The F1 table as printed: per-option display Greeks (vega per vol pt, theta per day)."""
    return DisplayGreeks(PRINTED, spot=S0, quantity=1.0, multiplier=1.0)


def test_printed_vega_015_means_raw_vega_15():
    raw = from_display(_printed_per_option())
    assert_close(raw.vega, 15.0, rtol=REL)          # finding F-2: 0.15 / 0.01
    assert_close(raw.theta, -29.2, rtol=REL)        # finding F-3: -0.08 * 365
    assert_close(raw.delta, 0.50, rtol=REL)
    assert_close(raw.gamma, 0.02, rtol=REL)


def test_infographic_display_numbers_both_routes():
    raw = from_display(_printed_per_option())
    pos = to_display(raw, spot=S0, quantity=100.0, multiplier=1.0)   # M = 1, n = 100
    per_opt = to_display(raw, spot=S0, quantity=1.0, multiplier=1.0)
    golden = {
        "portfolio delta": (pos["delta_units"], 50.0),
        "P&L S+1 delta only": (pos["delta_units"] * 1.0, 50.0),
        "P&L S-1 delta only": (pos["delta_units"] * -1.0, -50.0),
        "new delta after S+1": (per_opt["delta_units"] + per_opt["gamma_units"] * 1.0, 0.52),
        "new portfolio delta": (pos["delta_units"] + pos["gamma_units"] * 1.0, 52.0),
        "portfolio vega ($/vol pt)": (pos["vega"], 15.0),
        "P&L vol +1pt": (pos["vega"] * 1.0, 15.0),
        "P&L vol -1pt": (pos["vega"] * -1.0, -15.0),
        "portfolio theta ($/day)": (pos["theta"], -8.0),
        "P&L S+1 delta+gamma": (pos["delta_units"] * 1 + 0.5 * pos["gamma_units"] * 1 ** 2, 51.0),
        "P&L S-1 delta+gamma": (pos["delta_units"] * -1 + 0.5 * pos["gamma_units"] * 1 ** 2, -49.0),
        "raw vega per option": (raw.vega, 15.0),
    }
    for label, (got, want) in golden.items():
        assert got == pytest.approx(want, rel=REL), label
    # combined fixture dS = +$1, dsigma = +1 vol pt, dt = 1 day
    display_route = (pos["delta_units"] * 1.0 + 0.5 * pos["gamma_units"] * 1.0 ** 2
                     + pos["vega"] * 1.0 + pos["theta"] * 1.0)
    nu, theta_yr, n = 15.0, -29.2, 100.0                          # GP-07: raw route
    raw_route = n * 1.0 * (0.50 * 1.0 + 0.5 * 0.02 * 1.0 ** 2 + nu * 0.01 + theta_yr * (1 / 365))
    assert display_route == pytest.approx(58.0, rel=REL)
    assert raw_route == pytest.approx(58.0, rel=REL)
    assert display_route == pytest.approx(raw_route, rel=REL)


@pytest.mark.parametrize("conv", ALL_CONVENTIONS, ids=_conv_id)
def test_the_015_trap_is_never_returned(conv):
    trap = 100 * 0.15 * 0.01            # vol-point scaling applied twice (§9.4 last row)
    raw = GreekVector(0.50, 0.02, 15.0, -29.2, 0.0, vega_kind="sigma")
    pos = to_display(raw, spot=S0, quantity=100.0, multiplier=1.0, conventions=conv)
    assert pos["vega"] == pytest.approx(1500.0 if conv.vol_point == 1.0 else 15.0, rel=REL)
    for k in pos.keys():
        assert pos[k] != pytest.approx(trap, rel=1e-9), k
    # a display object cannot be scaled again
    with pytest.raises(ValueError, match="display"):
        to_display(pos, spot=S0, quantity=100.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        hedge_flow(pos, d_vol_points=1.0)  # type: ignore[arg-type]
    # nor can raw Greeks be "un-scaled" as if they were display values
    with pytest.raises(ValueError, match="raw"):
        from_display(raw)  # type: ignore[arg-type]
    # a full display -> raw -> display cycle returns the same 15, not 0.15 or 1500 * 0.01
    again = to_display(from_display(pos), spot=S0, quantity=100.0, multiplier=1.0,
                       conventions=conv)
    assert again["vega"] == pytest.approx(pos["vega"], rel=REL)


# --------------------------------------------------------------------------------------------
# Units, vega_kind, naming
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("conv", ALL_CONVENTIONS, ids=_conv_id)
@pytest.mark.parametrize("vega_kind", VEGA_KINDS)
def test_every_display_value_carries_a_unit_and_vega_kind_is_stated(conv, vega_kind):
    d = to_display(full_vector(vega_kind=vega_kind), spot=100.0, conventions=conv)
    assert d.vega_kind == vega_kind
    assert set(d.units) == set(d.keys())
    for k in d.keys():
        assert isinstance(d.unit(k), str) and len(d.unit(k)) > 10, k
        value, unit = d.with_units()[k]
        assert unit == d.unit(k)
    for k in ("vega", "vanna", "volga", "veta", "zomma", "ultima"):
        assert vega_kind in d.unit(k), (k, d.unit(k))
    assert display_units(conv, vega_kind) == dict(d.units)


def test_cash_gamma_label_is_the_errata_gp12_label():
    d = to_display(GreekVector(gamma=0.02), spot=100.0,
                   conventions=ConventionSet(gamma="cash_1pct"))
    assert "change in delta units x S for +1% (gamma-only)" in d.unit("cash_gamma_1pct")
    assert "gamma_pnl_1pct" not in d
    p = to_display(GreekVector(gamma=0.02), spot=100.0)
    assert "cash_gamma_1pct" not in p
    assert "P&L" in p.unit("gamma_pnl_1pct") and "1%" in p.unit("gamma_pnl_1pct")


def _all_identifiers_and_strings(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            yield node.id
        elif isinstance(node, ast.Attribute):
            yield node.attr
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            yield node.name
        elif isinstance(node, ast.arg):
            yield node.arg
        elif isinstance(node, ast.keyword) and node.arg:
            yield node.arg
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            yield node.value


def test_nothing_in_the_module_is_named_gamma_usd():
    banned = "gamma" + "_usd"
    tree = ast.parse(inspect.getsource(units))
    assert banned not in set(_all_identifiers_and_strings(tree))
    assert banned not in dir(units)
    for cls in (ConventionSet, DisplayGreeks, HedgeFlow):
        assert banned not in dir(cls)
        assert banned not in {f.name for f in dataclasses.fields(cls)}
    assert banned not in units.DISPLAY_KEYS and banned not in units.DISPLAY_SOURCES
    for conv in ALL_CONVENTIONS:
        d = to_display(full_vector(), spot=100.0, conventions=conv)
        assert banned not in d.keys() and banned not in d.units
        assert banned not in dir(d)
        hf = hedge_flow(full_vector(), d_spot=1.0, d_vol_points=1.0, d_periods=1.0,
                        conventions=conv)
        assert banned not in hf.units and banned not in hf.moves and banned not in dir(hf)


# --------------------------------------------------------------------------------------------
# Meaning of the display numbers: repricing with dlab.models.black_scholes.price
# --------------------------------------------------------------------------------------------

BS = dict(S=100.0, K=105.0, T=0.4, r=0.05, sigma=0.25, q=0.02)


def _v(**over) -> float:
    p = {**BS, **over}
    return float(bs_price(p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"], "call").price)


def _delta(**over) -> float:
    p = {**BS, **over}
    return float(bs_price(p["S"], p["K"], p["T"], p["r"], p["sigma"], p["q"], "call",
                          greeks=True).greeks.delta)


def _bs_vector() -> GreekVector:
    gv = bs_price(BS["S"], BS["K"], BS["T"], BS["r"], BS["sigma"], BS["q"], "call",
                  greeks=True).greeks
    return GreekVector(float(gv.delta), float(gv.gamma), float(gv.vega), float(gv.theta),
                       float(gv.rho))


def test_display_numbers_mean_what_their_units_say_black_scholes():
    n, M = -3.0, 100.0
    N = n * M
    S = BS["S"]
    d = to_display(_bs_vector(), spot=S, quantity=n, multiplier=M)
    dg = to_display(_bs_vector(), spot=S, quantity=n, multiplier=M,
                    conventions=ConventionSet(gamma="cash_1pct", rate_unit=1e-4))
    v0 = _v()
    # vega: P&L of +1 vol point (first order; error ~ 1/2 volga 1e-4)
    assert_close(d["vega"], N * (_v(sigma=0.26) - v0), rtol=2e-2)
    # theta: P&L of one calendar day passing (tau shrinks by 1/365)
    assert_close(d["theta"], N * (_v(T=BS["T"] - 1 / 365) - v0), rtol=2e-2)
    # rho per 1%: P&L of r +0.01 with q fixed; per bp: r +1e-4
    assert_close(d["rho"], N * (_v(r=0.06) - v0), rtol=3e-2)
    assert_close(dg["rho"], N * (_v(r=0.0501) - v0), rtol=1e-3)
    # gamma_pnl_1pct: even part of the P&L of a +/-1% spot move (convexity alone)
    even = 0.5 * (_v(S=1.01 * S) + _v(S=0.99 * S)) - v0
    assert_close(d["gamma_pnl_1pct"], N * even, rtol=1e-3)
    # cash_gamma_1pct: change in delta units (x S) for a 1% move, gamma-only (GP-12)
    ddelta = 0.5 * (_delta(S=1.01 * S) - _delta(S=0.99 * S))
    assert_close(dg["cash_gamma_1pct"], N * ddelta * S, rtol=1e-3)
    # delta dollars: notional of the underlying with the same first-order P&L
    assert_close(d["delta_dollars"], N * (_v(S=S + 1e-4) - _v(S=S - 1e-4)) / 2e-4 * S,
                 rtol=1e-6)


def test_futures_equivalents_only_with_a_futures_multiplier():
    g = full_vector()
    plain = to_display(g, spot=5000.0, quantity=-1000.0, multiplier=100.0)
    for k in ("delta_futures", "gamma_futures_1pct", "vanna_futures", "charm_futures"):
        assert k not in plain
    fut = to_display(g, spot=5000.0, quantity=-1000.0, multiplier=100.0,
                     conventions=ConventionSet(futures_multiplier=50.0, time_basis=252))
    assert_close(fut["delta_futures"], fut["delta_units"] / 50.0, rtol=REL)
    assert_close(fut["vanna_futures"], fut["vanna"] / 50.0, rtol=REL)
    assert_close(fut["charm_futures"], fut["charm"] / 50.0, rtol=REL)
    assert_close(fut["gamma_futures_1pct"], fut["gamma_units"] * 0.01 * 5000.0 / 50.0, rtol=REL)
    assert "multiplier 50" in fut.unit("delta_futures")
    assert "trading session" in fut.unit("charm_futures")


# --------------------------------------------------------------------------------------------
# Hedge flow (GV §3.3: Flow_x = -(dD/dx) dx / m_f, + = buy)
# --------------------------------------------------------------------------------------------

def test_hedge_flow_short_otm_call_vol_up_buys_futures():
    """From the definition: D = n M Delta; after vol +1pt a short OTM call is shorter delta."""
    S, K, T, r, sig, q = 100.0, 110.0, 0.25, 0.03, 0.20, 0.0
    n, M, mf = -1000.0, 100.0, 50.0
    h = 1e-4

    def delta(s):
        return float(bs_price(S, K, T, r, s, q, "call", greeks=True).greeks.delta)

    vanna_fd = (delta(sig + h) - delta(sig - h)) / (2 * h)       # independent of the module
    assert vanna_fd > 0                                         # OTM call: d2 < 0
    conv = ConventionSet(futures_multiplier=mf)
    hf = hedge_flow(GreekVector(vanna=vanna_fd), quantity=n, multiplier=M, d_vol_points=1.0,
                    conventions=conv)
    assert isinstance(hf, HedgeFlow)
    assert hf.vol > 0
    assert hf.total > 0
    assert_close(hf.vol, -n * M * vanna_fd * 0.01 / mf, rtol=REL)
    # repricing: the trade that restores neutrality is -(D1 - D0)/m_f
    D0, D1 = n * M * delta(sig), n * M * delta(sig + 0.01)
    actual = -(D1 - D0) / mf
    assert actual > 0
    assert_close(hf.vol, actual, rtol=5e-2)
    assert hf.spot is None and hf.time is None
    assert "+ = buy" in hf.unit and "futures" in hf.unit
    assert hf.moves["dsigma"] == pytest.approx(0.01, rel=REL)


def test_hedge_flow_spot_and_time_components():
    g = GreekVector(gamma=0.02, charm=-0.4, vanna=0.3)
    conv = ConventionSet(time_basis=252)
    hf = hedge_flow(g, quantity=10.0, multiplier=100.0, d_spot=2.0, d_vol_points=-1.0,
                    d_periods=1.0, conventions=conv)
    N = 1000.0
    assert_close(hf.spot, -N * 0.02 * 2.0, rtol=REL)            # long gamma, spot up -> sell
    assert hf.spot < 0
    assert_close(hf.time, -N * -0.4 / 252.0, rtol=REL)
    assert_close(hf.vol, -N * 0.3 * -0.01, rtol=REL)
    assert_close(hf.total, hf.spot + hf.vol + hf.time, rtol=REL)
    assert "underlying" in hf.unit and "+ = buy" in hf.unit
    assert set(hf.units) == {"spot", "vol", "time", "total"}
    assert set(hf.moves) == {"dS", "dsigma", "dt"}
    assert hf.moves["dS"] == pytest.approx(2.0, rel=REL)
    assert hf.moves["dsigma"] == pytest.approx(-0.01, rel=REL)
    assert hf.moves["dt"] == pytest.approx(1.0 / 252.0, rel=REL)
    assert hf.vega_kind == "sigma"


def test_hedge_flow_rejects_missing_inputs():
    with pytest.raises(ValueError, match="move"):
        hedge_flow(GreekVector(gamma=0.02))
    with pytest.raises(ValueError, match="vanna"):
        hedge_flow(GreekVector(gamma=0.02), d_vol_points=1.0)
    with pytest.raises(ValueError, match="charm"):
        hedge_flow(GreekVector(gamma=0.02), d_periods=1.0)
    with pytest.raises(ValueError, match="gamma"):
        hedge_flow(GreekVector(vanna=0.02), d_spot=1.0)
    with pytest.raises(ValueError):
        hedge_flow(GreekVector(gamma=0.02), d_spot=np.inf)
    with pytest.raises(ValueError):
        hedge_flow({"gamma": 0.02}, d_spot=1.0)  # type: ignore[arg-type]


def test_hedge_flow_vectorized_r1():
    g = GreekVector(gamma=np.array([0.01, 0.02]))
    hf = hedge_flow(g, d_spot=1.0)
    assert isinstance(hf.spot, np.ndarray) and hf.spot.shape == (2,)
    hf_s = hedge_flow(GreekVector(gamma=0.01), d_spot=np.float64(1.0))
    assert type(hf_s.spot) is float and type(hf_s.total) is float


# --------------------------------------------------------------------------------------------
# Shapes (R1), NaN, helpers, validation
# --------------------------------------------------------------------------------------------

def test_r1_shapes():
    d = to_display(GreekVector(delta=0.5, gamma=np.float64(0.02)), spot=100.0, quantity=np.int64(3))
    assert type(d["delta_units"]) is float and type(d["gamma_pnl_1pct"]) is float
    d1 = to_display(GreekVector(delta=np.array([0.5])), spot=100.0)
    assert isinstance(d1["delta_units"], np.ndarray) and d1["delta_units"].shape == (1,)
    d2 = to_display(GreekVector(delta=0.5, vega=10.0), spot=np.array([90.0, 100.0, 110.0]))
    assert d2["vega"].shape == (3,) and d2["delta_dollars"].shape == (3,)
    back = from_display(d2)
    assert back.vega.shape == (3,)
    back_s = from_display(d)
    assert type(back_s.delta) is float


def test_nan_propagates_cell_by_cell():
    d = to_display(GreekVector(delta=np.array([0.5, np.nan]), gamma=np.array([np.nan, 0.01])),
                   spot=np.array([100.0, np.nan]))
    assert np.isfinite(d["delta_units"][0]) and np.isnan(d["delta_units"][1])
    assert np.isnan(d["gamma_pnl_1pct"]).all()
    assert np.isnan(d["delta_dollars"][1])


def test_dollar_helpers_match_to_display():
    g = GreekVector(delta=0.43, gamma=0.0247)
    for S, n, M in ((100.0, 1.0, 1.0), (4500.0, -3.0, 100.0)):
        d = to_display(g, spot=S, quantity=n, multiplier=M)
        c = to_display(g, spot=S, quantity=n, multiplier=M,
                       conventions=ConventionSet(gamma="cash_1pct"))
        assert_close(delta_dollars(0.43, spot=S, quantity=n, multiplier=M),
                     n * M * 0.43 * S, rtol=REL)
        assert_close(delta_dollars(0.43, spot=S, quantity=n, multiplier=M), d["delta_dollars"],
                     rtol=REL)
        assert_close(gamma_pnl_1pct(0.0247, spot=S, quantity=n, multiplier=M),
                     n * M * 0.5 * 0.0247 * (0.01 * S) ** 2, rtol=REL)
        assert_close(gamma_pnl_1pct(0.0247, spot=S, quantity=n, multiplier=M),
                     d["gamma_pnl_1pct"], rtol=REL)
        assert_close(cash_gamma_1pct(0.0247, spot=S, quantity=n, multiplier=M),
                     n * M * 0.0247 * S ** 2 / 100, rtol=REL)
        assert_close(cash_gamma_1pct(0.0247, spot=S, quantity=n, multiplier=M),
                     c["cash_gamma_1pct"], rtol=REL)
    assert type(delta_dollars(0.5, spot=100.0)) is float
    assert delta_dollars(np.array([0.5]), spot=100.0).shape == (1,)


def test_display_greeks_mapping_api():
    d = to_display(GreekVector(delta=0.5, vega=15.0), spot=100.0, quantity=100.0)
    assert "vega" in d and "theta" not in d
    assert list(d) == list(d.keys())
    assert d.get("theta") is None
    assert dict(d.items())["vega"] == pytest.approx(15.0, rel=REL)
    with pytest.raises(KeyError):
        d["theta"]
    with pytest.raises(TypeError):
        d.values["vega"] = 1.0  # read-only mapping
    assert d.conventions == ConventionSet()
    assert d.quantity == 100.0 and d.multiplier == 1.0 and d.spot == 100.0
    assert "vega" in repr(d)


@pytest.mark.parametrize("spot", [0.0, -1.0, np.inf, -np.inf, None, "100", np.array([1.0, -1.0])])
def test_to_display_rejects_bad_spot(spot):
    with pytest.raises(ValueError):
        to_display(GreekVector(delta=0.5), spot=spot)


@pytest.mark.parametrize("kw", [
    {"quantity": np.inf}, {"quantity": None}, {"multiplier": 0.0}, {"multiplier": -100.0},
    {"multiplier": np.inf}, {"conventions": {"time_basis": 365}},
])
def test_to_display_rejects_bad_arguments(kw):
    with pytest.raises(ValueError):
        to_display(GreekVector(delta=0.5), spot=100.0, **kw)


def test_to_display_rejects_non_greek_vector_and_bad_values():
    with pytest.raises(ValueError):
        to_display({"delta": 0.5}, spot=100.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="delta"):
        to_display(GreekVector(delta="0.5"), spot=100.0)
    with pytest.raises(ValueError, match="shape"):
        to_display(GreekVector(delta=np.ones(3), gamma=np.ones(2)), spot=100.0)


def test_display_greeks_validation():
    with pytest.raises(ValueError, match="unknown"):
        DisplayGreeks({"gamma_dollars": 1.0}, spot=100.0)
    with pytest.raises(ValueError, match="futures"):
        DisplayGreeks({"delta_futures": 1.0}, spot=100.0)
    with pytest.raises(ValueError, match="cash_1pct"):
        DisplayGreeks({"cash_gamma_1pct": 1.0}, spot=100.0)        # default gamma="pnl_1pct"
    with pytest.raises(ValueError):
        DisplayGreeks({"vega": 1.0}, spot=100.0, vega_kind="implied")
    with pytest.raises(ValueError):
        DisplayGreeks({"vega": None}, spot=100.0)
    with pytest.raises(ValueError):
        DisplayGreeks({"vega": 1.0}, spot=-100.0)
    ok = DisplayGreeks({"cash_gamma_1pct": 2.0}, spot=100.0,        # 0.02 * 100^2 / 100
                       conventions=ConventionSet(gamma="cash_1pct"))
    assert_close(from_display(ok).gamma, 0.02, rtol=REL)


def test_from_display_rejects_zero_position_and_inconsistent_duplicates():
    with pytest.raises(ValueError, match="zero"):
        from_display(DisplayGreeks({"vega": 0.0}, spot=100.0, quantity=0.0))
    with pytest.raises(ValueError, match="zero"):
        from_display(DisplayGreeks({"vega": np.array([1.0, 0.0])}, spot=100.0,
                                   quantity=np.array([1.0, 0.0])))
    with pytest.raises(ValueError, match="inconsistent"):
        from_display(DisplayGreeks({"delta_units": 50.0, "delta_dollars": 4000.0}, spot=100.0))
    both = from_display(DisplayGreeks({"delta_units": 50.0, "delta_dollars": 5000.0,
                                       "gamma_units": 2.0, "gamma_pnl_1pct": 1.0},
                                      spot=100.0, quantity=100.0))
    assert_close(both.delta, 0.5, rtol=REL)
    assert_close(both.gamma, 0.02, rtol=REL)
    alone = from_display(DisplayGreeks({"delta_dollars": 5000.0}, spot=100.0, quantity=100.0))
    assert_close(alone.delta, 0.5, rtol=REL)


# --------------------------------------------------------------------------------------------
# Phase 2 review fix round
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [True, False, np.True_, np.array([True, False])])
def test_boolean_position_inputs_are_rejected(bad):
    """Review m10: a boolean is not a quantity (nor a spot or a multiplier)."""
    with pytest.raises(ValueError, match="quantity"):
        to_display(GreekVector(vega=1.0), spot=100.0, quantity=bad)
    with pytest.raises(ValueError, match="quantity"):
        DisplayGreeks({"vega": 1.0}, spot=100.0, quantity=bad)
    with pytest.raises(ValueError, match="quantity"):
        hedge_flow(GreekVector(gamma=0.1), quantity=bad, d_spot=1.0)
    with pytest.raises(ValueError, match="spot"):
        to_display(GreekVector(vega=1.0), spot=bad)
    with pytest.raises(ValueError, match="multiplier"):
        to_display(GreekVector(vega=1.0), spot=100.0, multiplier=bad)


@pytest.mark.parametrize("kwargs, field, want", [
    ({"vol_point": np.float32(0.01)}, "vol_point", 0.01),
    ({"vol_point": np.float32(1.0)}, "vol_point", 1.0),
    ({"vol_point": np.float64(0.01)}, "vol_point", 0.01),
    ({"rate_unit": np.float32(1e-4)}, "rate_unit", 1e-4),
    ({"rate_unit": np.float32(0.01)}, "rate_unit", 0.01),
    ({"rate_unit": np.float64(1e-4)}, "rate_unit", 1e-4),
    ({"time_basis": np.float32(252.0)}, "time_basis", 252),
    ({"time_basis": np.int32(365)}, "time_basis", 365),
])
def test_convention_set_numpy_scalars_equal_to_an_allowed_value(kwargs, field, want):
    """Review m10: float32 / float64 spellings of the allowed values are accepted on numpy 1.26
    and 2.x alike (NEP 50 changed float32-vs-Python-float comparison) and stored as the exact
    allowed Python value."""
    c = ConventionSet(**kwargs)
    got = getattr(c, field)
    assert got == want and type(got) is type(want)


@pytest.mark.parametrize("kwargs", [
    {"vol_point": np.float32(0.011)}, {"rate_unit": np.float32(2e-4)},
    {"vol_point": np.float64(0.010000001)}, {"time_basis": np.float32(365.5)},
    {"vol_point": np.bool_(True)},
])
def test_convention_set_numpy_scalars_not_equal_to_an_allowed_value_are_rejected(kwargs):
    with pytest.raises(ValueError):
        ConventionSet(**kwargs)


def test_hedge_flow_spot_and_time_legs_match_repricing():
    """Review m11: the spot and time components are the trade that restores the position delta,
    checked by repricing Black-Scholes delta after the move (independently of the module)."""
    n, M, mf = -20.0, 100.0, 50.0
    N = n * M
    S, T = BS["S"], BS["T"]
    h = 1e-3
    gamma_fd = (_delta(S=S + h) - _delta(S=S - h)) / (2 * h)
    charm_fd = -(_delta(T=T + 1e-5) - _delta(T=T - 1e-5)) / 2e-5      # d delta / d t (t = -T)
    conv = ConventionSet(futures_multiplier=mf)
    d_spot = 0.5
    hf = hedge_flow(GreekVector(gamma=gamma_fd, charm=charm_fd), quantity=n, multiplier=M,
                    d_spot=d_spot, d_periods=1.0, conventions=conv)
    D0 = N * _delta()
    spot_actual = -(N * _delta(S=S + d_spot) - D0) / mf
    time_actual = -(N * _delta(T=T - 1.0 / 365.0) - D0) / mf               # one calendar day
    assert_close(hf.spot, spot_actual, rtol=3e-2)
    assert_close(hf.time, time_actual, rtol=1e-2)
    assert np.sign(hf.spot) == np.sign(spot_actual) and np.sign(hf.time) == np.sign(time_actual)
    assert_close(hf.total, hf.spot + hf.time, rtol=REL)


def test_infographic_raw_route_through_the_api():
    """Review m11: the raw route nu = 15, Theta = -29.2/yr goes through to_display (M = 1, n = 100)
    and reproduces every printed number and the combined +58 (GP-07, rel 1e-12)."""
    raw = GreekVector(0.50, 0.02, 15.0, -29.2, None, vega_kind="sigma")
    pos = to_display(raw, spot=S0, quantity=100.0, multiplier=1.0)
    assert pos["delta_units"] == pytest.approx(50.0, rel=REL)
    assert pos["gamma_units"] == pytest.approx(2.0, rel=REL)
    assert pos["vega"] == pytest.approx(15.0, rel=REL)           # $ per vol point
    assert pos["theta"] == pytest.approx(-8.0, rel=REL)          # $ per calendar day
    combined = (pos["delta_units"] * 1.0 + 0.5 * pos["gamma_units"] * 1.0 ** 2
                + pos["vega"] * 1.0 + pos["theta"] * 1.0)        # dS=+1, +1 vol pt, 1 day
    assert combined == pytest.approx(58.0, rel=REL)
    assert pos["vega"] != pytest.approx(100 * 0.15 * 0.01, rel=1e-9)   # never the 0.15 trap
