"""The y axes of ``dlab.greeks.surfaces`` and their guards (Phase 6 contract §9.1 rules, §9.3 "axes and
guards", "sessions axis (GS3)").

* "tau" replaces every option row's tau (one common expiry required, else ValueError naming y_axis);
* "elapsed" h years gives tau_i - h (h > min tau_i raises naming y_grid);
* "sessions" n gives tau = n / A, A = the ``sessions_per_year`` keyword (default
  ``core.daycount.SESSIONS_PER_YEAR``), never ``ConventionSet.time_basis``; recorded as the
  trading-time mode with A and the GV-15 note;
* "vol_shift" dv moves each bs_iv row's IV (|dv| >= 1 raises unless ``allow_large_vol_shocks``;
  sigma + dv < -1e-12 is NaN with a count; dv != 0 on a non-bs_iv row raises, L11 / HP-28);
* "sigma" overrides every bs_iv row's IV (a model-parameter row with a vol axis raises).
A surface spans the spot of ONE underlying; mixed (vol_basis, vega_kind) pairs raise for a sigma field.

Goldens: ``dlab.tests._p6_oracle.greeks_ladder`` computed in the tests; axis-to-axis comparisons
(sessions vs tau, vol_shift vs sigma) are wiring identities.

Sources: Phase 6 interface contract §0.2 (L4, L7, L11), §0.3 GS3, §9.1, §9.3; ERRATA GV-15, HP-28.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.core.daycount import SESSIONS_PER_YEAR
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.greeks import surfaces as SF
from dlab.greeks.units import ConventionSet
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

AS_OF = np.datetime64("2026-11-24T21:00", "us")
S_GRID = np.array([90.0, 100.0, 110.0])
FIELDS = ("delta", "gamma", "vega", "theta", "vanna")


def _book(days=(30, 90), rights=("call", "put"), strikes=(100.0, 95.0), qty=(2.0, -1.0),
          underlyings=("X", "X"), equity=False):
    n = len(days)
    ids = [f"p{i}" for i in range(n)]
    inst = [f"{u}-{d}-{r[0].upper()}-{k:g}" for u, d, r, k in zip(underlyings, days, rights, strikes)]
    kw = dict(position_id=ids, instrument_id=inst, underlying_id=list(underlyings), quantity=list(qty),
              as_of=AS_OF, kind="option", right=list(rights), strike=list(strikes),
              expiry_at=[AS_OF + np.timedelta64(int(d), "D") for d in days], expiry=np.nan)
    if not equity:
        return Book.from_arrays(**kw), inst
    kw["position_id"] = ids + ["eq"]
    kw["instrument_id"] = inst + [underlyings[0]]
    kw["underlying_id"] = list(underlyings) + [underlyings[0]]
    kw["quantity"] = list(qty) + [50.0]
    kw["kind"] = ["option"] * n + ["equity"]
    kw["right"] = list(rights) + [""]
    kw["style"] = ["european"] * n + [""]
    kw["strike"] = list(strikes) + [np.nan]
    kw["expiry_at"] = kw["expiry_at"] + [None]
    kw["multiplier"] = [100.0] * n + [1.0]
    return Book.from_arrays(**kw), inst


def _snap(inst, ivs=(0.2, 0.25), spot=None, q=0.01):
    spot = spot or {"X": 100.0}
    return MarketSnapshot(as_of=AS_OF, spot=spot, rate=0.03, div_yield={u: q for u in spot},
                          implied_vol=dict(zip(inst, ivs)))


# --------------------------------------------------------------------------------------------- #
# sessions (GS3)
# --------------------------------------------------------------------------------------------- #
def test_sessions_axis_is_tau_equals_n_over_A_and_never_the_convention_time_basis():
    n = np.array([1.0, 5.0, 21.0, 63.0])
    for A, conv in ((SESSIONS_PER_YEAR, ConventionSet()), (SESSIONS_PER_YEAR,
                                                            ConventionSet(time_basis=252)),
                    (260, ConventionSet())):
        s = SF.option_surface(S_GRID, 100.0, 1.0, 0.03, 0.2, 0.01, "call", y_axis="sessions",
                              y_grid=n, fields=FIELDS, kind="raw", conventions=conv,
                              sessions_per_year=A)
        t = SF.option_surface(S_GRID, 100.0, 1.0, 0.03, 0.2, 0.01, "call", y_axis="tau",
                              y_grid=n / A, fields=FIELDS, kind="raw")
        for f in FIELDS:
            assert_close(s[f].values, t[f].values, rtol=1e-15, atol=1e-300, label=f"{f} A={A}")
        assert s["delta"].diagnostics["basis"] == "trading_time"
        assert_close(s["delta"].diagnostics["A"], float(A), rtol=1e-15)
        assert "GV-15" in s["delta"].diagnostics["gv15_note"]
        assert str(A) in s["delta"].y_units
        assert t["delta"].diagnostics["basis"] == "calendar" and t["delta"].diagnostics["A"] is None
    # oracle check at A = 252
    g = O.greek_grid(S_GRID, n / 252.0, 100.0, 0.03, 0.2, 0.01, "call")
    s = SF.option_surface(S_GRID, 100.0, 1.0, 0.03, 0.2, 0.01, "call", y_axis="sessions", y_grid=n,
                          fields=("vega",), kind="raw")
    assert_close(s["vega"].values, g["vega"], rtol=1e-10)


def test_display_time_basis_only_rescales_the_display():
    """ConventionSet.time_basis changes theta's display (per day vs per session), never tau."""
    n = [1.0, 10.0]
    d365 = SF.option_surface(S_GRID, 100.0, 1.0, 0.03, 0.2, y_axis="sessions", y_grid=n,
                             fields=("theta", "vega"))
    d252 = SF.option_surface(S_GRID, 100.0, 1.0, 0.03, 0.2, y_axis="sessions", y_grid=n,
                             fields=("theta", "vega"), conventions=ConventionSet(time_basis=252))
    assert_close(d252["theta"].values, d365["theta"].values * 365.0 / 252.0, rtol=1e-14)
    assert_close(d252["vega"].values, d365["vega"].values, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# tau, elapsed, vol_shift, sigma on one option
# --------------------------------------------------------------------------------------------- #
def test_elapsed_axis_is_tau_minus_h():
    h = np.array([0.0, 0.1, 0.25])
    e = SF.option_surface(S_GRID, 100.0, 0.5, 0.03, 0.2, 0.01, "put", y_axis="elapsed", y_grid=h,
                          fields=FIELDS, kind="raw")
    t = SF.option_surface(S_GRID, 100.0, 0.5, 0.03, 0.2, 0.01, "put", y_axis="tau",
                          y_grid=0.5 - h, fields=FIELDS, kind="raw")
    for f in FIELDS:
        assert_close(e[f].values, t[f].values, rtol=1e-15, atol=1e-300)
    assert "elapsed" in e["delta"].y_units


def test_vol_shift_and_sigma_axes():
    dv = np.array([-0.05, 0.0, 0.1])
    v = SF.option_surface(S_GRID, 100.0, 0.5, 0.03, 0.2, 0.01, "call", y_axis="vol_shift",
                          y_grid=dv, fields=FIELDS, kind="raw")
    s = SF.option_surface(S_GRID, 100.0, 0.5, 0.03, 0.2, 0.01, "call", y_axis="sigma",
                          y_grid=0.2 + dv, fields=FIELDS, kind="raw")
    for f in FIELDS:
        assert_close(v[f].values, s[f].values, rtol=1e-15, atol=1e-300, label=f)
    for j, sig in enumerate(0.2 + dv):
        o = O.bs_greeks(S_GRID, 100.0, 0.5, 0.03, sig, 0.01, "call")
        for f in FIELDS:                         # absolute floor: vanna crosses 0 near d2 = 0
            assert_close(s[f].values[:, j], o[f], rtol=1e-10,
                         atol=1e-10 * float(np.max(np.abs(o[f]))), label=f"{f}@{sig}")
    assert_close(s["vega"].diagnostics["sigma_eff"], 0.2 + dv, rtol=1e-15)
    assert "vol point" in v["delta"].y_units and "implied vol" in s["delta"].y_units


def test_vol_shift_below_zero_is_nan_with_a_count_and_rounding_goes_to_zero():
    """sigma + dv < -1e-12 is NaN (counted, reason invalid_vol); [-1e-12, 0) is set to exactly 0."""
    v = SF.option_surface(S_GRID, 100.0, 0.5, 0.03, 0.2, 0.0, "call", y_axis="vol_shift",
                          y_grid=[-0.3, -0.2 - 5e-13, 0.0], fields=("delta", "gamma"), kind="raw")
    d = v["delta"]
    assert np.isnan(d.values[:, 0]).all()
    assert not np.isnan(d.values[:, 1:]).any()
    assert dict(d.diagnostics["nan_cells"]) == {"invalid_vol": 3}
    assert d.diagnostics["n_vol_invalid"] == 1 and d.diagnostics["n_vol_rounded_to_zero"] == 1
    lim = O.sigma_zero_limits(S_GRID, 100.0, 0.5, 0.03, 0.0, "call")
    assert_close(d.values[:, 1], lim["delta"], rtol=1e-15, atol=1e-300)


# --------------------------------------------------------------------------------------------- #
# books
# --------------------------------------------------------------------------------------------- #
def test_book_tau_and_sessions_axes_need_one_common_expiry():
    book, inst = _book(days=(30, 90))
    snap = _snap(inst)
    for axis in ("tau", "sessions"):
        with pytest.raises(ValueError, match="y_axis"):
            SF.book_surface(book, snap, spot_grid=S_GRID, y_axis=axis, y_grid=[0.1, 0.2])
    book, inst = _book(days=(30, 30))
    surf = SF.book_surface(book, _snap(inst), spot_grid=S_GRID, y_axis="tau", y_grid=[0.1, 0.2],
                           fields=("vega",), kind="raw")["vega"]
    want = (200.0 * O.greek_grid(S_GRID, [0.1, 0.2], 100.0, 0.03, 0.2, 0.01, "call")["vega"]
            - 100.0 * O.greek_grid(S_GRID, [0.1, 0.2], 95.0, 0.03, 0.25, 0.01, "put")["vega"])
    assert_close(surf.values, want, rtol=1e-10)


def test_book_elapsed_axis_moves_every_row_and_refuses_h_past_the_first_expiry():
    book, inst = _book(days=(30, 90))
    snap = _snap(inst)
    h = np.array([0.0, 10.0 / 365.0])
    surf = SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="elapsed", y_grid=h,
                           fields=("gamma",), kind="raw")["gamma"]
    want = (200.0 * O.greek_grid(S_GRID, 30.0 / 365.0 - h, 100.0, 0.03, 0.2, 0.01, "call")["gamma"]
            - 100.0 * O.greek_grid(S_GRID, 90.0 / 365.0 - h, 95.0, 0.03, 0.25, 0.01, "put")["gamma"])
    assert_close(surf.values, want, rtol=1e-9)
    with pytest.raises(ValueError, match="y_grid"):
        SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="elapsed", y_grid=[0.0, 31.0 / 365.0])


def test_book_vol_shift_guards():
    book, inst = _book(days=(30, 90))
    snap = _snap(inst, ivs=(0.2, 0.05))
    with pytest.raises(ValueError, match="allow_large_vol_shocks"):
        SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="vol_shift", y_grid=[0.0, 1.0])
    surf = SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="vol_shift", y_grid=[-0.1, 0.0, 1.0],
                           fields=("delta",), kind="raw", allow_large_vol_shocks=True)["delta"]
    assert np.isnan(surf.values[:, 0]).all() and not np.isnan(surf.values[:, 1:]).any()
    assert dict(surf.diagnostics["nan_cells"]) == {"invalid_vol": 3}
    assert surf.diagnostics["n_vol_invalid"] == 1


def test_book_vol_shift_rounds_the_last_1e_12_to_zero_and_refuses_below():
    """Review R5-06 (b): the Book path applies the option_surface vol rule per row: sigma_i + dv in
    [-1e-12, 0) is set to exactly 0 (counted in n_vol_rounded_to_zero), below -1e-12 the cell is NaN
    (invalid_vol). Row p1 has IV 0.05: dv = -(0.05 + 5e-13) rounds, dv = -(0.05 + 1e-6) is invalid.
    Expected values: row p0 from the oracle BSM at 0.2 + dv, row p1 from the oracle sigma -> 0
    limits (the kink S = 95 e^{-(r - q) tau} = 94.53 is off the grid)."""
    book, inst = _book(days=(30, 90))
    snap = _snap(inst, ivs=(0.2, 0.05))
    dv = np.array([-(0.05 + 5e-13), -(0.05 + 1e-6), 0.0])
    surf = SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="vol_shift", y_grid=dv,
                           fields=("delta", "gamma"), kind="raw")
    d, g = surf["delta"], surf["gamma"]
    assert d.diagnostics["n_vol_rounded_to_zero"] == 1 and d.diagnostics["n_vol_invalid"] == 1
    assert dict(d.diagnostics["nan_cells"]) == {"invalid_vol": 3}
    assert np.isnan(d.values[:, 1]).all() and np.isnan(g.values[:, 1]).all()
    T0, T1 = 30.0 / 365.0, 90.0 / 365.0
    p0 = O.bs_greeks(S_GRID, 100.0, T0, 0.03, 0.2 + dv[0], 0.01, "call")
    lim = O.sigma_zero_limits(S_GRID, 95.0, T1, 0.03, 0.01, "put")
    assert not np.isnan(lim["delta"]).any()
    assert_close(d.values[:, 0], 200.0 * p0["delta"] - 100.0 * lim["delta"], rtol=1e-12)
    assert_close(g.values[:, 0], 200.0 * p0["gamma"] - 100.0 * lim["gamma"], rtol=1e-12,
                 atol=1e-300)
    p1 = O.bs_greeks(S_GRID, 95.0, T1, 0.03, 0.05, 0.01, "put")
    p0 = O.bs_greeks(S_GRID, 100.0, T0, 0.03, 0.2, 0.01, "call")
    assert_close(d.values[:, 2], 200.0 * p0["delta"] - 100.0 * p1["delta"], rtol=1e-12)


def test_book_tau_axis_without_clamp_marks_expiry_at_strike_cells_r2():
    """Review R5-06 (a), contract §9.3 G5 row and owner decision R2 on the Book path: with
    tau_min_minutes=None the tau = 0 column holds the call K = 100 at S = 100 exactly at its strike,
    so gamma and charm there are NaN (reason expiry_at_strike, one cell) with the R2 warning; every
    other tau = 0 cell is the finite expiry limit (gamma 0 off the strike), and delta at the strike
    is the half convention of the call (0.5 x 200 units) plus the OTM put's 0. The tau = 0.1 column
    is the oracle BSM book."""
    book, inst = _book(days=(30, 30))
    surf = SF.book_surface(book, _snap(inst), spot_grid=S_GRID, y_axis="tau", y_grid=[0.0, 0.1],
                           fields=("delta", "gamma", "charm"), kind="raw", tau_min_minutes=None)
    d, g, c = surf["delta"], surf["gamma"], surf["charm"]
    assert g.tau_min_years is None and g.n_clamped == 0
    assert np.isnan(g.values[1, 0]) and np.isnan(c.values[1, 0])
    assert dict(g.diagnostics["nan_cells"]) == {"expiry_at_strike": 1}
    assert dict(c.diagnostics["nan_cells"]) == {"expiry_at_strike": 1}
    assert any("T=0 at S=K" in w and "R2" in w for w in g.diagnostics["warnings"])
    assert_close(g.values[[0, 2], 0], [0.0, 0.0], atol=1e-300)
    assert dict(d.diagnostics["nan_cells"]) == {}
    assert_close(d.values[1, 0], 200.0 * 0.5 - 100.0 * 0.0, rtol=1e-15)
    want = (200.0 * O.greek_grid(S_GRID, [0.1], 100.0, 0.03, 0.2, 0.01, "call")["gamma"][:, 0]
            - 100.0 * O.greek_grid(S_GRID, [0.1], 95.0, 0.03, 0.25, 0.01, "put")["gamma"][:, 0])
    assert_close(g.values[:, 1], want, rtol=1e-10)


def test_two_underlyings_raise_naming_them():
    book, inst = _book(underlyings=("X", "Y"))
    snap = _snap(inst, spot={"X": 100.0, "Y": 50.0})
    with pytest.raises(ValueError, match="underlying") as exc:
        SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="vol_shift", y_grid=[0.0])
    assert "'X'" in str(exc.value) and "'Y'" in str(exc.value)


MERTON = PricerSpec("merton", params={"sigma": 0.15, "lam": 0.5, "mu_j": -0.08, "delta": 0.15})
HESTON = PricerSpec("heston", params={"kappa": 2.0, "theta": 0.04, "xi": 0.5, "rho": -0.7,
                                      "v0": 0.04})


def test_mixed_vol_basis_refuses_sigma_fields_but_not_spot_fields():
    """L11: a sigma-derivative surface over rows of different (vol_basis, vega_kind) raises like
    ``aggregate``; delta / gamma surfaces are fine (vega_kind / vol_basis "mixed")."""
    book, inst = _book(days=(30, 30))
    snap = _snap(inst)
    pol = PricingPolicy(by_position={"p1": MERTON})
    for f in ("vega", "vanna", "volga"):
        with pytest.raises(ValueError, match="vol_basis"):
            SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="tau", y_grid=[0.1], policy=pol,
                            fields=(f,), kind="raw")
    s = SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="tau", y_grid=[0.1], policy=pol,
                        fields=("delta",), kind="raw")["delta"]
    assert s.vega_kind == "mixed" and s.vol_basis == "mixed"
    assert s.measures == {"values": ("Q", "Q-model:merton")} and s.measure is None
    assert sorted(map(tuple, s.diagnostics["vol_pairs"])) == [("bs_iv", "sigma"),
                                                              ("model:merton:sigma", "sigma")]


@pytest.mark.parametrize("y_axis, y_grid", [("sigma", [0.2]), ("vol_shift", [0.0, 0.01])])
def test_model_parameter_rows_refuse_a_vol_axis(y_axis, y_grid):
    """A Heston (sqrt(v0)) or Merton (diffusion sigma) row with a BS-IV vol axis raises before any
    pricing (L11, ERRATA HP-28)."""
    book, inst = _book(days=(30,), rights=("call",), strikes=(100.0,), qty=(1.0,), underlyings=("X",))
    snap = _snap(inst, ivs=(0.2,))
    for spec in (HESTON, MERTON):
        with pytest.raises(ValueError, match="vol_basis"):
            SF.book_surface(book, snap, spot_grid=S_GRID, y_axis=y_axis, y_grid=y_grid,
                            policy=PricingPolicy(european=spec), fields=("delta",), kind="raw")


def test_unknown_axis_and_bad_book_inputs_raise():
    book, inst = _book(days=(30, 30))
    snap = _snap(inst)
    with pytest.raises(ValueError, match="y_axis"):
        SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="moneyness", y_grid=[0.1])
    with pytest.raises(ValueError, match="book"):
        SF.book_surface("book", snap, spot_grid=S_GRID, y_axis="tau", y_grid=[0.1])
    with pytest.raises(ValueError, match="snapshot"):
        SF.book_surface(book, {"X": 100.0}, spot_grid=S_GRID, y_axis="tau", y_grid=[0.1])
    with pytest.raises(ValueError, match="policy"):
        SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="tau", y_grid=[0.1], policy="bs")
    with pytest.raises(ValueError, match="spot_grid"):
        SF.book_surface(book, snap, spot_grid=[100.0], y_axis="tau", y_grid=[0.1])
    with pytest.raises(ValueError, match="allow_large_vol_shocks"):
        SF.book_surface(book, snap, spot_grid=S_GRID, y_axis="vol_shift", y_grid=[0.1],
                        allow_large_vol_shocks="yes")
