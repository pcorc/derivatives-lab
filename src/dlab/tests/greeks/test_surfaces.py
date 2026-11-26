"""Acceptance tests of ``dlab.greeks.surfaces.option_surface`` and the ``GreekSurface`` type (Phase 6
contract §9.1, §9.3 G1, G2, G3 / G4, identities; GS1–GS3).

Golden values are computed inside each test with the independent oracle
``dlab.tests._p6_oracle.greeks_ladder`` (own BSM to third order, own transcription of the
``greeks.units`` display table, the Helvia grid and the GV-03 / GV-08 / GV-17 extrema), never with the
code under test. The contract's printed digits are documentation.

Sources: Phase 6 interface contract §0.3 GS1–GS3, §0.5, §9.1, §9.3; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
§3.2, §3.3, §4.2, §6 A4; catalog GV.C04; ERRATA GV-03, GV-08, GV-17.
"""
from __future__ import annotations

import dataclasses
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core.daycount import SESSIONS_PER_YEAR
from dlab.core.result import GREEK_FIELDS, GREEK_UNITS
from dlab.greeks import surfaces as SF
from dlab.greeks.units import ConventionSet, display_units
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

H = O.HELVIA
ALL_RAW = GREEK_FIELDS + ("rho_b",)


def _helvia_surface(fields, kind="display", **kw):
    conv = ConventionSet(time_basis=252, futures_multiplier=H["futures_multiplier"])
    S = np.linspace(H["S_lo"], H["S_hi"], H["n_S"])
    sess = np.geomspace(H["sessions_lo"], H["sessions_hi"], H["n_sessions"])
    kw.setdefault("y_grid", sess)
    return SF.option_surface(S, H["K"], 60.0 / SESSIONS_PER_YEAR, H["r"], H["sigma"], H["q"], "call",
                             y_axis="sessions", quantity=H["contracts"],
                             multiplier=H["option_multiplier"], fields=fields, kind=kind,
                             conventions=conv, sessions_per_year=SESSIONS_PER_YEAR, **kw)


def _scale_close(actual, expected, *, rtol, label):
    """rtol plus an absolute floor at rtol x the field scale (zero crossings)."""
    e = np.asarray(expected, dtype=float)
    assert_close(actual, e, rtol=rtol, atol=rtol * float(np.max(np.abs(e))), label=label)


# --------------------------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------------------------- #
def test_g1_tau_min_is_one_act365f_minute():
    """G1: 1 minute = 1/525600 ACT/365F years = 1.902587519025875e-06 (rel 1e-15)."""
    assert_close(SF.tau_min_years(1.0), O.tau_min_years(1.0), rtol=1e-15)
    assert_close(SF.tau_min_years(1.0), 1.0 / 525600.0, rtol=1e-15)
    assert_close(SF.tau_min_years(SF.TAU_MIN_MINUTES_DEFAULT), O.tau_min_years(1.0), rtol=1e-15)
    assert_close(SF.tau_min_years(30), O.tau_min_years(30.0), rtol=1e-15)
    assert isinstance(SF.tau_min_years(1.0), float)
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "1", None, [1.0]):
        with pytest.raises(ValueError, match="minutes"):
            SF.tau_min_years(bad)


def test_module_constants():
    assert SF.Y_AXES == ("tau", "elapsed", "sessions", "vol_shift", "sigma")
    assert_close(SF.TAU_MIN_MINUTES_DEFAULT, 1.0, rtol=1e-15)
    assert set(SF.__all__) >= {"TAU_MIN_MINUTES_DEFAULT", "Y_AXES", "tau_min_years", "GreekSurface",
                               "option_surface", "book_surface", "structure_surface"}


# --------------------------------------------------------------------------------------------- #
# G2 Helvia trio (GV-08, GV-17)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_g2_helvia_trio_matches_the_oracle_grid():
    """G2 (exact replication of the GV-08 magnitudes on the contract grid): short 1000 x 100, K 7500,
    sigma .18, r = q = 0, m_f 50, A 252, tau = sessions/252, S = linspace(7200, 7800, 241),
    sessions = geomspace(1, 60, 120); volga (USD per vol point per vol point), vanna_futures (ES per vol
    point), charm_futures (ES per session) equal the oracle grid at rtol 1e-9."""
    surf = _helvia_surface(("volga", "vanna_futures", "charm_futures"))
    assert list(surf) == ["volga", "vanna_futures", "charm_futures"]
    g = O.helvia_grid()
    _scale_close(surf["volga"].values, g["volga_usd"], rtol=1e-9, label="volga")
    _scale_close(surf["vanna_futures"].values, g["vanna_futures"], rtol=1e-9, label="vanna_futures")
    _scale_close(surf["charm_futures"].values, g["charm_futures"], rtol=1e-9, label="charm_futures")
    # extremes (the location is grid-dependent, GV-08 clarification)
    v = surf["volga"].values
    i, j = np.unravel_index(int(np.argmin(v)), v.shape)
    assert_close(v[i, j], g["volga_min"], rtol=1e-9)
    assert_close(surf["volga"].x[i], g["volga_min_S"], rtol=1e-15)
    assert_close(surf["volga"].y[j], g["volga_min_sessions"], rtol=1e-15)
    vf = surf["vanna_futures"].values
    assert_close([vf.min(), vf.max()], [g["vanna_futures_min"], g["vanna_futures_max"]], rtol=1e-9)
    cf = surf["charm_futures"].values[:, 0]
    assert_close([cf.min(), cf.max()], [g["charm_futures_first_min"], g["charm_futures_first_max"]],
                 rtol=1e-9)
    # metadata: trading-time mode with A recorded, never from ConventionSet.time_basis (GS3)
    s = surf["volga"]
    assert s.x_name == "spot" and s.y_name == "sessions" and s.kind == "display"
    assert s.greek == "volga"
    assert s.diagnostics["basis"] == "trading_time"
    assert_close(s.diagnostics["A"], 252.0, rtol=1e-15)
    assert "GV-15" in s.diagnostics["gv15_note"]
    conv = ConventionSet(time_basis=252, futures_multiplier=H["futures_multiplier"])
    for key in surf:
        assert surf[key].units == display_units(conv, "sigma")[key]
    assert surf["volga"].values.shape == (241, 120)


@pytest.mark.replication
def test_g2_volga_location_moves_with_the_sessions_grid():
    """GV-08 clarification: the volga minimum sits at 11.908 sessions on 120 points and 11.989 on 240
    (the value -22.39 $k stands)."""
    sess = np.geomspace(1.0, 60.0, 240)
    surf = _helvia_surface(("volga",), y_grid=sess)
    v = surf["volga"].values
    i, j = np.unravel_index(int(np.argmin(v)), v.shape)
    g = O.GOLDENS["G2"].values
    g240 = O.helvia_grid(sessions=sess)
    assert_close(v[i, j], g240["volga_min"], rtol=1e-9)
    assert_close(sess[j], g240["volga_min_sessions"], rtol=1e-15)
    assert_close(sess[j], g["volga_min_sessions_240"], rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# G3 / G4 (GV-03, GV-17)
# --------------------------------------------------------------------------------------------- #
def test_g3_g4_volga_extremes():
    """G3: the continuous volga minimum at S 7800 (11.9414 sessions) and the unbounded-S extremes at
    1/5/10/20/60 sessions (growing like sqrt(tau), GV-17): the surface cell at the oracle's optimum and
    the surface minimum over a 20001-point S grid equal the oracle's polished extremes (rtol 1e-6)."""
    v_star, s_star = O.helvia_volga_min_continuous()
    S = np.array([7799.0, 7800.0])
    surf = SF.option_surface(S, H["K"], 1.0, 0.0, H["sigma"], 0.0, "call", y_axis="sessions",
                             y_grid=[s_star], quantity=H["contracts"],
                             multiplier=H["option_multiplier"], fields=("volga",),
                             conventions=ConventionSet(time_basis=252))
    assert_close(surf["volga"].values[1, 0], v_star, rtol=1e-6)
    sessions = (1.0, 5.0, 10.0, 20.0, 60.0)
    S = np.linspace(H["K"], 1.5 * H["K"], 20001)
    surf = SF.option_surface(S, H["K"], 1.0, 0.0, H["sigma"], 0.0, "call", y_axis="sessions",
                             y_grid=sessions, quantity=H["contracts"],
                             multiplier=H["option_multiplier"], fields=("volga",))
    mins = surf["volga"].values.min(axis=0)
    expected = [O.volga_extreme_unbounded(s)[0] for s in sessions]
    assert_close(mins, expected, rtol=1e-6)
    assert np.all(np.diff(mins) < 0.0)              # the extreme deepens with tau (GV-17)


def test_g3_g4_gv03_bounded_vanna_and_one_over_tau_charm_speed():
    """G4 (GV-03): max_S |vanna| stays bounded and tends to phi(1)/sigma (1.3596 / 1.3491 / 1.3458 at
    1 / .1 / .01 sessions), max_S |charm| and max_S |speed| grow like 1/tau (30.83 / 305.98 / 3052.29);
    at S = K vanna ~ sqrt(tau), charm / gamma / speed ~ tau^-1/2, color ~ tau^-3/2. Raw Greeks of one
    unit (quantity 1, multiplier 1): max over a 20001-point grid vs the oracle's polished maxima at
    rtol 1e-4, the S = K values at rtol 1e-9."""
    sessions = (1.0, 0.1, 0.01)
    S = np.linspace(7000.0, 8000.0, 20001)
    surf = SF.option_surface(S, H["K"], 1.0, 0.0, H["sigma"], 0.0, "call", y_axis="sessions",
                             y_grid=sessions, fields=("vanna", "charm", "speed", "gamma", "color"),
                             kind="raw")
    for field in ("vanna", "charm", "speed"):
        got = np.abs(surf[field].values).max(axis=0)
        want = [O.max_abs_over_S(field, s)[0] for s in sessions]
        assert_close(got, want, rtol=1e-4, label=field)
    vmax = np.abs(surf["vanna"].values).max(axis=0)
    assert_close(vmax[-1], O.PHI_1 / H["sigma"], rtol=2e-3)     # -> phi(1)/sigma (bounded)
    cmax = np.abs(surf["charm"].values).max(axis=0)
    assert_close(cmax[1:] / cmax[:-1], [10.0, 10.0], rtol=0.02)  # ~ 1/tau
    k = int(np.argmin(np.abs(S - H["K"])))
    assert_close(S[k], H["K"], rtol=1e-15)
    for j, s in enumerate(sessions):
        atm = O.gv03_atm(s)
        for field in ("vanna", "charm", "gamma", "color", "speed"):
            assert_close(surf[field].values[k, j], atm[field], rtol=1e-9, label=f"{field}@{s}")


# --------------------------------------------------------------------------------------------- #
# values vs the oracle (raw and display), field selection
# --------------------------------------------------------------------------------------------- #
GRID_S = np.linspace(80.0, 120.0, 9)
GRID_T = np.array([0.05, 0.25, 0.5, 1.0, 2.0])


@pytest.mark.parametrize("right", ["call", "put"])
def test_raw_values_equal_the_oracle_times_signed_units(right):
    """Raw surfaces are N x raw Greek (N = quantity x multiplier) for every GreekVector field and rho_b;
    units = GREEK_UNITS text times the signed units."""
    q, m = -3.0, 100.0
    surf = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, 0.015, right, y_axis="tau",
                             y_grid=GRID_T, quantity=q, multiplier=m, fields=ALL_RAW, kind="raw")
    assert list(surf) == list(ALL_RAW)
    g = O.greek_grid(GRID_S, GRID_T, 100.0, 0.04, 0.22, 0.015, right)
    for f in ALL_RAW:
        s = surf[f]
        _scale_close(s.values, q * m * g[f], rtol=1e-10, label=f)
        assert s.kind == "raw" and s.greek == f
        assert s.values.shape == (GRID_S.size, GRID_T.size)
        if f in GREEK_UNITS:
            assert s.units.startswith(GREEK_UNITS[f])
        assert "signed units" in s.units


def test_display_values_equal_the_oracle_display_table():
    """Display surfaces = units.to_display of N x raw Greeks at the cell's spot (quantity 1 and
    multiplier 1 on the summed vector): every key a ConventionSet with a futures multiplier, per-session
    time and the cash-gamma convention produces."""
    conv = ConventionSet(time_basis=252, vol_point=0.01, rate_unit=1e-4, gamma="cash_1pct",
                         futures_multiplier=50.0)
    keys = tuple(display_units(conv, "sigma"))
    q, m = 7.0, 100.0
    surf = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, 0.015, "put", y_axis="tau",
                             y_grid=GRID_T, quantity=q, multiplier=m, fields=keys,
                             kind="display", conventions=conv)
    assert tuple(surf) == keys
    g = O.greek_grid(GRID_S, GRID_T, 100.0, 0.04, 0.22, 0.015, "put")
    SS = np.broadcast_to(GRID_S[:, None], g["delta"].shape)
    d = O.display(g, spot=SS, units=q * m, time_basis=252.0, vol_point=0.01, rate_unit=1e-4,
                  futures_multiplier=50.0)
    for k in keys:
        _scale_close(surf[k].values, d[k], rtol=1e-10, label=k)
        assert surf[k].units == display_units(conv, "sigma")[k]
        assert surf[k].conventions == conv


def test_display_field_names_expand_delta_and_gamma_only():
    """kind="display": a display key is taken literally; the raw names delta / gamma (not display keys)
    expand to every display key the ConventionSet produces from them, in DISPLAY_KEYS order."""
    surf = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, y_grid=[0.5])
    assert list(surf) == ["delta_units", "delta_dollars", "gamma_units", "gamma_pnl_1pct", "vega"]
    conv = ConventionSet(gamma="cash_1pct", futures_multiplier=50.0)
    surf = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, y_grid=[0.5],
                             fields=("delta", "gamma", "vanna"), conventions=conv)
    assert list(surf) == ["delta_units", "delta_dollars", "delta_futures", "gamma_units",
                          "cash_gamma_1pct", "gamma_futures_1pct", "vanna"]
    surf = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, y_grid=[0.5], kind="raw")
    assert list(surf) == ["delta", "gamma", "vega"]
    surf = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, y_grid=[0.5], fields="theta")
    assert list(surf) == ["theta"]
    surf = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, y_grid=[0.5],
                             fields=("vega", "delta_dollars", "vega"))
    assert list(surf) == ["vega", "delta_dollars"]


def test_display_is_linear_in_quantity_and_multiplier():
    base = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, 0.01, "call", y_grid=GRID_T,
                             fields=("delta", "gamma", "vega", "theta", "vanna", "volga"))
    tri = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, 0.01, "call", y_grid=GRID_T, quantity=3.0,
                            multiplier=50.0,
                            fields=("delta", "gamma", "vega", "theta", "vanna", "volga"))
    zero = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, 0.01, "call", y_grid=GRID_T,
                             quantity=0.0, fields=("delta", "vega"))
    for k in base:
        assert_close(tri[k].values, 150.0 * base[k].values, rtol=1e-14, atol=1e-300, label=k)
    for k in zero:
        assert_close(zero[k].values, 0.0, atol=1e-300)


def test_second_order_call_and_put_surfaces_agree_at_b_equal_r_equal_zero():
    """At r = q = 0 every Greek that does not carry the payoff's intercept agrees between call and
    put: gamma, vega, theta, vanna, volga, charm, veta and the third order."""
    fields = ("gamma", "vega", "theta", "vanna", "volga", "charm", "veta", "speed", "zomma", "color",
              "ultima")
    c = SF.option_surface(GRID_S, 100.0, 0.5, 0.0, 0.25, 0.0, "call", y_grid=GRID_T, fields=fields,
                          kind="raw")
    p = SF.option_surface(GRID_S, 100.0, 0.5, 0.0, 0.25, 0.0, "put", y_grid=GRID_T, fields=fields,
                          kind="raw")
    for f in fields:
        _scale_close(c[f].values, p[f].values, rtol=1e-11, label=f)


# --------------------------------------------------------------------------------------------- #
# the GreekSurface type
# --------------------------------------------------------------------------------------------- #
def test_greek_surface_labels_metadata_and_immutability():
    surf = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, 0.01, "put", y_axis="tau", y_grid=GRID_T,
                             fields=("delta", "vega"), kind="raw")
    s = surf["vega"]
    assert isinstance(surf, MappingProxyType)
    assert isinstance(s, SF.GreekSurface)
    assert s.measure == "Q" and s.measures is None
    assert s.vega_kind == "sigma" and s.vol_basis == "bs_iv" and s.vol_move == "sticky_strike"
    assert s.x_name == "spot" and s.y_name == "tau"
    assert "currency" in s.x_units and "ACT/365F" in s.y_units
    assert_close(s.x, GRID_S, rtol=1e-15)
    assert_close(s.y, GRID_T, rtol=1e-15)
    assert_close(s.tau_min_years, O.tau_min_years(1.0), rtol=1e-15)
    assert s.tau_clamped.dtype == bool and s.tau_clamped.shape == s.values.shape
    assert s.n_clamped == 0 and not s.tau_clamped.any()
    assert s.conventions == ConventionSet()
    assert s.diagnostics["basis"] == "calendar" and s.diagnostics["A"] is None
    assert s.diagnostics["model_id"] == "black_scholes"
    assert dict(s.diagnostics["nan_cells"]) == {}
    for arr in (s.x, s.y, s.values, s.tau_clamped):
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.greek = "delta"
    with pytest.raises(TypeError):
        s.diagnostics["basis"] = "x"
    with pytest.raises(TypeError):
        surf["delta"] = s
    # eq=False: identity semantics, never an elementwise array comparison
    again = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, 0.01, "put", y_axis="tau",
                              y_grid=GRID_T, fields=("vega",), kind="raw")["vega"]
    assert s != again and s == s
    assert dataclasses.fields(SF.GreekSurface)
    params = {f.name for f in dataclasses.fields(SF.GreekSurface)}
    assert params == {"x_name", "x", "x_units", "y_name", "y", "y_units", "greek", "kind", "values",
                      "units", "measure", "measures", "vega_kind", "vol_basis", "vol_move",
                      "tau_min_years", "tau_clamped", "n_clamped", "conventions", "diagnostics"}


def test_greek_surface_validates_its_fields():
    ok = SF.option_surface(GRID_S, 100.0, 0.5, 0.04, 0.22, y_grid=GRID_T, fields=("delta",),
                           kind="raw")["delta"]
    kw = {f.name: getattr(ok, f.name) for f in dataclasses.fields(SF.GreekSurface)}
    SF.GreekSurface(**kw)                                        # round trip
    for name, bad in (("kind", "both"), ("measure", "Q model"), ("vol_move", "sticky_delta"),
                      ("values", np.zeros((2, 2))), ("tau_clamped", np.ones((1, 1), dtype=bool)),
                      ("n_clamped", 3), ("vega_kind", "lognormal")):
        with pytest.raises(ValueError):
            SF.GreekSurface(**{**kw, name: bad})
    with pytest.raises(ValueError, match="measure"):
        SF.GreekSurface(**{**kw, "measures": {"values": ("Q", "traded")}})     # both set
    with pytest.raises(ValueError, match="measure"):
        SF.GreekSurface(**{**kw, "measure": None})                             # neither set


# --------------------------------------------------------------------------------------------- #
# input policy
# --------------------------------------------------------------------------------------------- #
def _ok(**over):
    kw = dict(S_grid=GRID_S, K=100.0, T=0.5, r=0.04, sigma=0.22, q=0.01, right="call", y_axis="tau",
              y_grid=GRID_T)
    kw.update(over)
    args = [kw.pop(k) for k in ("S_grid", "K", "T", "r", "sigma", "q", "right")]
    return SF.option_surface(*args, **kw)


@pytest.mark.parametrize("over, name", [
    ({"S_grid": [100.0]}, "S_grid"),
    ({"S_grid": [100.0, 90.0, 110.0]}, "S_grid"),
    ({"S_grid": [100.0, 100.0]}, "S_grid"),
    ({"S_grid": [0.0, 100.0]}, "S_grid"),
    ({"S_grid": [-1.0, 100.0]}, "S_grid"),
    ({"S_grid": [90.0, np.nan]}, "S_grid"),
    ({"S_grid": [90.0, np.inf]}, "S_grid"),
    ({"S_grid": np.ones((2, 2))}, "S_grid"),
    ({"S_grid": [True, False]}, "S_grid"),
    ({"S_grid": "100"}, "S_grid"),
    ({"K": 0.0}, "K"),
    ({"K": np.nan}, "K"),
    ({"K": [100.0, 110.0]}, "K"),
    ({"T": -0.1}, "T"),
    ({"T": np.inf}, "T"),
    ({"r": np.inf}, "r"),
    ({"r": True}, "r"),
    ({"q": np.nan}, "q"),
    ({"sigma": -0.1}, "sigma"),
    ({"right": "straddle"}, "right"),
    ({"y_axis": "time"}, "y_axis"),
    ({"y_grid": []}, "y_grid"),
    ({"y_grid": [0.1, np.nan]}, "y_grid"),
    ({"y_grid": [[0.1, 0.2]]}, "y_grid"),
    ({"y_grid": [-0.1, 0.5]}, "y_grid"),
    ({"y_axis": "sessions", "y_grid": [-1.0, 5.0]}, "y_grid"),
    ({"y_axis": "sigma", "y_grid": [-0.01, 0.2]}, "y_grid"),
    ({"y_axis": "elapsed", "y_grid": [0.1, 0.6]}, "y_grid"),
    ({"y_axis": "elapsed", "y_grid": [-0.1, 0.2]}, "y_grid"),
    ({"y_axis": "vol_shift", "y_grid": [-0.05, 1.0]}, "y_grid"),
    ({"quantity": np.inf}, "quantity"),
    ({"quantity": [1.0, 2.0]}, "quantity"),
    ({"multiplier": 0.0}, "multiplier"),
    ({"fields": ()}, "fields"),
    ({"fields": ("delta", 3)}, "fields"),
    ({"fields": ("dollar_gamma",)}, "fields"),
    ({"fields": ("gamma_usd",)}, "fields"),
    ({"fields": ("vanna_futures",)}, "fields"),
    ({"fields": ("cash_gamma_1pct",)}, "fields"),
    ({"fields": ("delta_dollars",), "kind": "raw"}, "fields"),
    ({"kind": "both"}, "kind"),
    ({"conventions": {"time_basis": 365}}, "conventions"),
    ({"tau_min_minutes": 0.0}, "tau_min_minutes"),
    ({"tau_min_minutes": -1.0}, "tau_min_minutes"),
    ({"tau_min_minutes": np.nan}, "tau_min_minutes"),
    ({"sessions_per_year": 0}, "sessions_per_year"),
    ({"sessions_per_year": True}, "sessions_per_year"),
    ({"sessions_per_year": np.inf}, "sessions_per_year"),
])
def test_option_surface_refuses_invalid_input(over, name):
    with pytest.raises(ValueError, match=rf"(^|[^\w.]){name}\b"):
        _ok(**over)


def test_option_surface_accepts_numpy_scalars_and_any_y_order():
    a = _ok(K=np.float64(100.0), T=np.float32(0.5), y_grid=GRID_T[::-1], fields=("delta",),
            kind="raw")["delta"]
    b = _ok(fields=("delta",), kind="raw")["delta"]
    assert_close(a.values[:, ::-1], b.values, rtol=1e-6)    # T float32 is unused on the tau axis
    assert_close(a.y, GRID_T[::-1], rtol=1e-15)


def test_module_docstring_states_rates_units_and_sources():
    doc = SF.__doc__
    for text in ("GV-03", "1/tau", "phi(1)/sigma", "GV-18", "GS2", "GS3", "GS8", "Sources:",
                 "Limitations", "[M]", "sticky", "ACT/365F", "tau_min", "sessions_per_year",
                 "dlab.greeks.units", "L11"):
        assert text in doc, text
    for name in ("option_surface", "book_surface", "structure_surface", "tau_min_years"):
        assert getattr(SF, name).__doc__
