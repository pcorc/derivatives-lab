"""Plot data of ``dlab.viz.greeks`` (G1-G4, shadow; Phase 8 contract §8.1, §8.2 GR-G5, GR-G7, FG1).

* GR-G7 (G1 atlas): every field of the atlas - price, every ``GreekVector`` field through order 3, the extras
  ``rho_b`` (b fixed, = -tau V) and the dual delta - at S = K = 100, sigma .18, r = q = 0 for 60 / 20 / 5 / 1
  sessions and at S/K .9 / 1.1, 20 sessions, r .04, b .03 (q .01), calls and puts, against
  ``dlab.tests._p8_oracle.greeks.bsm_greeks`` (cost-of-carry form, values recomputed in-test) at rtol 1e-10;
  ultima against the GV-16 closed form; nu = Gamma S^2 sigma tau and call / put equality of the second-order
  Greeks at b = r (q = 0) per panel.
* GR-G5 (G2 Helvia): volga min -22390.317252 at S 7800, 11.9085 sessions; vanna_futures range
  [-28.005126, 26.580640]; charm_futures at 1 session [-239.225763, 244.715616]; the hedge flow per +1 vol point
  at the grid sessions nearest 5: +20.2069 (S 7200), -20.2615 (S 7800) (oracle ``helvia_trio``; rtol 1e-9).
* G3 / G4 / shadow data wire the library objects (``greeks.regimes``, ``option_shadow_surface``) with the oracle
  checks of tests/regimes and tests/greeks; here: labels, units, captions, read-only arrays, and GV-04(c) on the
  flip map built from legs.

Pure numpy: these tests also run on the numpy 1.26 floor (no matplotlib needed).

Sources: Phase 8 contract §0.3 GR1-GR4, FG1, §8.1, §8.2; ERRATA GV-02, GV-04, GV-08, GV-16, GV-17, GV-34.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.core.result import GREEK_FIELDS
from dlab.greeks import regimes as R
from dlab.greeks import surfaces as SF
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import greeks as O
from dlab.viz import greeks as VG

A = 252.0


def _oracle_key(f):
    return "V" if f == "price" else f


# --------------------------------------------------------------------------------------------- G1
@pytest.mark.parametrize("right", ["call", "put"])
def test_gr_g7_atm_every_field(right):
    d = VG.gk_atlas_data(K=100.0, sigma=0.18, r=0.0, q=0.0, right=right, moneyness=[0.9, 1.0, 1.1])
    assert set(d.fields) == {"price", *GREEK_FIELDS, "rho_b", "dual_delta"}
    assert_close(d.sessions, [60.0, 20.0, 5.0, 1.0], rtol=1e-15)
    ref = O.bsm_greeks(d.S[None, :], 100.0, d.sessions[:, None] / A, 0.0, 0.0, 0.18, right)
    for f in d.fields:
        assert_close(d.values[f], ref[_oracle_key(f)], rtol=1e-10, atol=1e-13, label=f)
    for n in O.G1_SESSIONS:
        stored = O.GOLDENS["GR-G7"].values[f"atm_n{n:g}_{right}"]
        j = int(np.flatnonzero(np.isclose(d.sessions, n))[0])
        for f in d.fields:
            assert_close(d.values[f][j, 1], stored[_oracle_key(f)], rtol=1e-10, atol=1e-14, label=f"{f} n{n:g}")


@pytest.mark.parametrize("right", ["call", "put"])
def test_gr_g7_off_the_money_with_carry(right):
    d = VG.gk_atlas_data(K=100.0, sigma=0.18, r=0.04, q=0.01, right=right, moneyness=[0.9, 1.1], sessions=[20.0])
    for i, m in enumerate((0.9, 1.1)):
        stored = O.GOLDENS["GR-G7"].values[f"SK{m:g}_n20_r.04_b.03_{right}"]
        ref = O.bsm_greeks(100.0 * m, 100.0, 20.0 / A, 0.04, 0.03, 0.18, right)
        for f in d.fields:
            assert_close(d.values[f][0, i], ref[_oracle_key(f)], rtol=1e-10, label=f"{f} S/K {m}")
            assert_close(d.values[f][0, i], stored[_oracle_key(f)], rtol=1e-10, label=f"{f} stored")


def test_gr_g7_identities_per_panel():
    m = np.linspace(0.85, 1.15, 31)
    call = VG.gk_atlas_data(moneyness=m, right="call")
    put = VG.gk_atlas_data(moneyness=m, right="put")
    tau = call.sessions[:, None] / A
    S = call.S[None, :]
    assert_close(call.values["vega"], call.values["gamma"] * S ** 2 * 0.18 * tau, rtol=1e-12)
    for f in ("gamma", "vega", "vanna", "volga", "speed", "zomma", "color", "ultima", "veta"):
        assert_close(put.values[f], call.values[f], rtol=1e-12, atol=1e-15, label=f"call = put at b = r: {f}")
    d1, d2 = O.bsm_greeks(S, 100.0, tau, 0.0, 0.0, 0.18)["d1"], O.bsm_greeks(S, 100.0, tau, 0.0, 0.0, 0.18)["d2"]
    gv16 = call.values["vega"] / 0.18 ** 2 * (d1 ** 2 * d2 ** 2 - d1 ** 2 - d2 ** 2 - d1 * d2)
    assert_close(call.values["ultima"], gv16, rtol=1e-12, atol=1e-15, label="GV-16 ultima")
    assert_close(call.values["rho_b"], -tau * call.values["price"], rtol=1e-14, atol=1e-300, label="rho_b")


def test_atlas_labels_units_readonly():
    d = VG.gk_atlas_data()
    assert d.measure == "Q" and d.badge == "Q"
    for f in d.fields:
        assert isinstance(d.units[f], str) and d.units[f]
        assert not d.values[f].flags.writeable
    assert "GV-02" in d.caption and d.footer


# --------------------------------------------------------------------------------------------- G2
def test_gr_g5_helvia_magnitudes():
    d = VG.gk_helvia_data()
    ref = O.helvia_trio()
    assert d.keys == ("volga", "vanna_futures", "charm_futures")
    ex = d.extremes
    assert_close(ex["volga"]["min"], ref["volga_min"], rtol=1e-9)
    assert_close([ex["volga"]["min_x"], ex["volga"]["min_y"]], [ref["volga_min_S"], ref["volga_min_sessions"]],
                 rtol=1e-12)
    assert_close([ex["vanna_futures"]["min"], ex["vanna_futures"]["max"]],
                 [ref["vanna_futures_min"], ref["vanna_futures_max"]], rtol=1e-9)
    c0 = d.values["charm_futures"][:, 0]
    assert_close([c0.min(), c0.max()], [ref["charm_futures_first_min"], ref["charm_futures_first_max"]], rtol=1e-9)
    j = ref["flow_index"]
    fl = d.flow["vanna_futures"]
    assert_close([fl[0, j], fl[-1, j]], [ref["flow_S_lo"], ref["flow_S_hi"]], rtol=1e-9)
    g = O.GOLDENS["GR-G5"].values
    assert_close(ex["volga"]["min"], g["volga_min"], rtol=1e-9)
    h = O.helvia_grid()
    for k, ok in (("volga", "volga_usd"), ("vanna_futures", "vanna_futures"), ("charm_futures", "charm_futures")):
        assert_close(d.values[k], h[ok], rtol=1e-9, atol=1e-9 * float(np.max(np.abs(h[ok]))), label=k)


def test_helvia_flow_sign_opposite_and_notes():
    d = VG.gk_helvia_data()
    assert d.flow["volga"] is None
    assert_close(d.flow["vanna_futures"], -d.values["vanna_futures"], rtol=1e-15, atol=1e-300)
    assert_close(d.flow["charm_futures"], -d.values["charm_futures"], rtol=1e-15, atol=1e-300)
    assert_close(d.flip_sessions, 4.0, rtol=1e-15)
    text = " ".join(d.notes) + d.caption
    assert "opposite" in text and "U6" in text and "GV-08" in text and "futures_multiplier=50.0" in text
    assert d.measure == "Q"
    assert not d.values["volga"].flags.writeable


def test_helvia_sigma_axis_and_book_route():
    d = VG.gk_helvia_data(y_axis="sigma", y_grid=np.linspace(0.1, 0.4, 7))
    assert d.y_name == "sigma" and d.flip_sessions is None
    surf = SF.option_surface(np.linspace(7200.0, 7800.0, 11), 7500.0, 0.0, 0.0, 0.18, y_axis="sessions",
                             y_grid=[1.0, 5.0, 20.0], quantity=-1000.0, multiplier=100.0,
                             fields=("volga", "vanna_futures"), conventions=VG.GK_HELVIA_CONVENTIONS)
    e = VG.gk_helvia_data_from_surfaces(surf, flip_sessions=4.0, title="test book")
    assert e.keys == ("volga", "vanna_futures")
    assert_close(e.values["volga"], surf["volga"].values, rtol=1e-15)
    with pytest.raises(ValueError, match="flip_sessions"):
        VG.gk_helvia_data_from_surfaces(SF.option_surface(
            [7400.0, 7500.0], 7500.0, 0.1, 0.0, 0.18, y_axis="sigma", y_grid=[0.1, 0.2], fields=("volga",)),
            flip_sessions=4.0)
    with pytest.raises(ValueError, match="surfaces"):
        VG.gk_helvia_data_from_surfaces({})


# --------------------------------------------------------------------------------------------- G3
def test_flip_map_single_option_is_a_plane_at_tau_star():
    S = np.linspace(7200.0, 7800.0, 61)
    d = VG.gk_flip_map_data(S, 7500.0, 0.0, 0.18, sessions_grid=np.geomspace(1.0, 60.0, 80), d=2.25)
    m = R.regime_map(S, 7500.0, 0.0, 0.18, sessions_grid=np.geomspace(1.0, 60.0, 80), d=2.25)
    assert_close(d.R, m.R, rtol=1e-15)
    assert d.is_plane
    assert_close(d.flip_line, 4.0, rtol=1e-6)
    assert dict(d.measures)["R"] == ("Q", "P")
    assert "[HEUR]" in d.caption


def test_flip_map_from_legs_matches_oracle_positions():
    S = np.linspace(7200.0, 7800.0, 241)
    y = np.array([4.0, 5.0])
    for name, plane in (("spread_flat", True), ("spread_per_leg", False)):
        legs = [(K, s, w, n - 4.0) for K, s, w, n in O._G3_POSITIONS[name]]
        d = VG.gk_flip_map_data(S, 7500.0, 0.0, 0.18, sessions_grid=y, d=2.25, legs=legs)
        assert_close(d.R[0], O.position_flip_ratio(S, O._G3_POSITIONS[name], sigma=0.18, d=2.25), rtol=1e-9)
    cal = [(7500.0, 0.18, 1.0, 0.0), (7500.0, 0.18, -1.0, 20.0)]
    d = VG.gk_flip_map_data(S, 7500.0, 0.0, 0.18, sessions_grid=y, d=2.25, legs=cal)
    assert_close(d.R[0], O.position_flip_ratio(S, O._G3_POSITIONS["calendar"], sigma=0.18, d=2.25), rtol=1e-9)
    assert not d.is_plane
    with pytest.raises(ValueError, match="legs"):
        VG.gk_flip_map_data(S, 7500.0, 0.0, 0.18, sessions_grid=y, d=2.25, legs=[(7500.0,)])


# --------------------------------------------------------------------------------------------- G4
def test_timeline_data_wraps_regime_timeline():
    n = np.geomspace(0.1, 252.0, 4001)
    d = VG.gk_timeline_data(7500.0 * 0.95, sessions=n, floor_sessions=0.1)
    ref = O.timeline(7500.0 * 0.95, sessions=n)
    for name in ("volga", "vanna", "charm"):
        assert d.argmax_index[name] == ref[f"{name}_argmax_index"]
    assert d.narrative_supported is False
    assert "reported, not asserted" in d.caption and "GV-34" in d.caption
    assert d.measure == "Q"


# --------------------------------------------------------------------------------------------- shadow
def test_shadow_data_ratio_and_labels():
    d = VG.gk_shadow_data()
    ref = O.shadow_ratio_grid(-0.8)
    assert_close(d.ratio, ref["ratio"], rtol=1e-12)
    assert d.sign_flips == 0
    assert d.measures["gamma_shadow"] == ("Q", "P") and d.measures["gamma"] == ("Q",)
    assert_close(d.gamma_units_shadow, -100000.0 * ref["gamma_shadow"], rtol=1e-12)
    assert d.beta_source == "float" and d.beta_label == "P"
    assert "GV-05" in d.caption
