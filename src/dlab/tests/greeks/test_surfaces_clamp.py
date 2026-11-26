"""The tau_min clamp (GS2) and the sigma = 0 policy (GS8) of ``dlab.greeks.surfaces`` (Phase 6 contract
§9.1, §9.3 G5, the sigma = 0 row).

tau_eff = max(tau, tau_min), tau_min = tau_min_minutes / (365 x 24 x 60) years (ACT/365F; default one
minute). Clamped cells are recorded (``tau_clamped`` mask, ``n_clamped``); ``tau_min_minutes=None``
restores the R2 NaN cells. No sigma floor: the sigma axis may reach 0, where bsm's degenerate branch
gives the forward-moneyness limits except at the forward kink S = K e^{-(r - q) tau} (ERRATA GV-18), the
R2 NaN cells counted with the reason ``sigma_zero_kink``.

Golden values: ``dlab.tests._p6_oracle.greeks_ladder`` (own BSM, ``sigma_zero_limits``,
``tau_min_years``) computed inside the tests; library ``bsm`` comparisons are wiring checks.

Sources: Phase 6 interface contract §0.1 R2, §0.3 GS2, GS8, §9.1, §9.3 G5; plan §4 Phase 6 (tau_min
clamp in ACT/365F minutes); ERRATA GV-03, GV-18; SPEC_GREEKS §7.2 P14 (sigma_min floor not adopted).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.greeks import bsm
from dlab.greeks import surfaces as SF
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

G5 = O.GOLDENS["G5"].setup
FIELDS = ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm", "speed", "color")


def _clamp_surface(**kw):
    tmin = O.tau_min_years(1.0)
    kw.setdefault("y_grid", [0.0, 1.0e-7, tmin, 1.0e-3])
    return SF.option_surface([G5["K"], 1.01 * G5["K"]], G5["K"], 0.0, G5["r"], G5["sigma"], G5["q"],
                             "call", y_axis="tau", fields=FIELDS, kind="raw", **kw)


def test_g5_clamp_cell_equals_the_oracle_at_tau_min():
    """G5: S = K = 7500, sigma .18, r = q = 0; cells with tau below one minute are priced at tau_min:
    Gamma 0.2142416835, charm -13.0151822699 /yr, color 56302.7152798851, vanna 2.751391e-4,
    speed -4.284834e-5 (oracle at rtol 1e-9); at S = 1.01 K gamma underflows to 0.0."""
    surf = _clamp_surface()
    tmin = O.tau_min_years(1.0)
    want = O.bs_greeks(G5["K"], G5["K"], tmin, G5["r"], G5["sigma"], G5["q"], "call")
    for f in FIELDS:
        v = surf[f].values
        for j in (0, 1, 2):                    # 0 and 1e-7 are clamped; tau_min itself is the clamp
            assert_close(v[0, j], want[f], rtol=1e-9, label=f"{f}[{j}]")
        assert_close(v[0, 0], v[0, 2], rtol=1e-15, atol=1e-300, label=f)
        assert_close(v[0, 1], v[0, 2], rtol=1e-15, atol=1e-300, label=f)
    g = O.GOLDENS["G5"].values
    for f in ("gamma", "charm", "color", "vanna", "speed"):
        assert_close(surf[f].values[0, 0], g[f], rtol=1e-9, label=f"golden {f}")
    assert_close(surf["gamma"].values[1, :3], 0.0, atol=1e-300)
    # the clamped cells equal the library bsm at tau_min (wiring)
    ref = bsm.price(G5["K"], G5["K"], tmin, 0.0, G5["sigma"], 0.0, "call", greeks=True, order=3)
    for f in FIELDS:
        assert_close(surf[f].values[0, 0], getattr(ref.greeks, f), rtol=1e-15, atol=1e-300)


def test_clamp_mask_counts_and_metadata():
    surf = _clamp_surface()
    s = surf["gamma"]
    want = np.array([[True, True, False, False], [True, True, False, False]])
    assert s.tau_clamped.dtype == bool
    assert (s.tau_clamped == want).all()
    assert s.n_clamped == 4
    assert_close(s.tau_min_years, 1.0 / (DAYS_PER_YEAR * 24.0 * 60.0), rtol=1e-15)
    assert not np.isnan(s.values).any()
    assert dict(s.diagnostics["nan_cells"]) == {}


def test_tau_min_minutes_sets_the_clamp():
    surf = _clamp_surface(tau_min_minutes=5.0, y_grid=[0.0, 1e-3])
    tmin = O.tau_min_years(5.0)
    assert_close(surf["gamma"].tau_min_years, tmin, rtol=1e-15)
    want = O.bs_greeks(G5["K"], G5["K"], tmin, 0.0, G5["sigma"], 0.0, "call")
    assert_close(surf["gamma"].values[0, 0], want["gamma"], rtol=1e-9)
    assert surf["gamma"].n_clamped == 2


def test_no_clamp_restores_the_r2_nan_cells():
    """``tau_min_minutes=None``: at T = 0 and S = K gamma and charm are NaN (R2), recorded as
    ``expiry_at_strike`` with bsm's warning; away from the strike the expiry limits are finite."""
    surf = _clamp_surface(tau_min_minutes=None, y_grid=[0.0, 1e-3])
    g, c = surf["gamma"], surf["charm"]
    assert g.tau_min_years is None and g.n_clamped == 0 and not g.tau_clamped.any()
    assert np.isnan(g.values[0, 0]) and np.isnan(c.values[0, 0])
    assert_close(g.values[1, 0], 0.0, atol=1e-300)
    assert_close(g.values[:, 1], O.greek_grid([7500.0, 7575.0], [1e-3], 7500.0, 0.0, 0.18)["gamma"][:, 0],
                 rtol=1e-9, atol=1e-300)
    assert dict(g.diagnostics["nan_cells"]) == {"expiry_at_strike": 1}
    assert dict(c.diagnostics["nan_cells"]) == {"expiry_at_strike": 1}
    assert dict(surf["delta"].diagnostics["nan_cells"]) == {}
    assert_close(surf["delta"].values[0, 0], 0.5, rtol=1e-15)          # half convention
    assert any("T=0 at S=K" in w for w in g.diagnostics["warnings"])


@pytest.mark.parametrize("y_axis, y_grid, T", [("tau", [-1e-9, 0.5], 0.5),
                                               ("elapsed", [0.0, 0.5000001], 0.5),
                                               ("sessions", [-0.5], 0.5)])
def test_negative_tau_raises(y_axis, y_grid, T):
    with pytest.raises(ValueError, match="y_grid"):
        SF.option_surface([90.0, 100.0], 100.0, T, 0.03, 0.2, y_axis=y_axis, y_grid=y_grid)
    with pytest.raises(ValueError, match="^T must"):
        SF.option_surface([90.0, 100.0], 100.0, -0.5, 0.03, 0.2, y_axis="sigma", y_grid=[0.2])


def test_elapsed_to_expiry_is_clamped():
    """h = T gives tau = 0 exactly, clamped to tau_min."""
    surf = SF.option_surface([90.0, 100.0], 100.0, 0.5, 0.03, 0.2, y_axis="elapsed",
                             y_grid=[0.0, 0.5], fields=("gamma",), kind="raw")
    assert (surf["gamma"].tau_clamped == np.array([[False, True], [False, True]])).all()
    want = O.bs_greeks(100.0, 100.0, O.tau_min_years(1.0), 0.03, 0.2, 0.0, "call")["gamma"]
    assert_close(surf["gamma"].values[1, 1], want, rtol=1e-9)


# --------------------------------------------------------------------------------------------- #
# sigma = 0 (GS8, ERRATA GV-18)
# --------------------------------------------------------------------------------------------- #
def test_sigma_zero_axis_gives_forward_moneyness_limits_and_nan_only_at_the_forward_kink():
    """y_axis="sigma" reaching 0 with b = r - q != 0: away from the forward kink S = K e^{-b tau} the
    sigma -> 0 limits (delta in {0, e^{-q tau}}, gamma 0; S = K is NOT the kink, GV-18); gamma is NaN
    only at the kink, counted with reason ``sigma_zero_kink`` and bsm's R2 warning; no sigma floor:
    the sigma = 1e-5 column equals bsm and the oracle at 1e-5."""
    K, T, r, q = 100.0, 0.5, 0.05, 0.02
    kink = O.forward_kink(K, T, r, q)
    S = np.array([90.0, kink, 99.5, K, 110.0])
    surf = SF.option_surface(S, K, T, r, 0.2, q, "call", y_axis="sigma", y_grid=[0.0, 1e-5, 0.2],
                             fields=("delta", "gamma", "vega"), kind="raw")
    d, g = surf["delta"].values, surf["gamma"].values
    lim = O.sigma_zero_limits(S, K, T, r, q, "call")
    off = ~lim["kink"]
    assert lim["kink"].tolist() == [False, True, False, False, False]
    assert_close(d[off, 0], lim["delta"][off], rtol=1e-15, atol=1e-300)
    assert_close(g[off, 0], 0.0, atol=1e-300)
    assert np.isnan(g[1, 0])
    assert np.isnan(g).sum() == 1
    assert dict(surf["gamma"].diagnostics["nan_cells"]) == {"sigma_zero_kink": 1}
    assert dict(surf["delta"].diagnostics["nan_cells"]) == {}
    assert any("kink" in w for w in surf["gamma"].diagnostics["warnings"])
    assert_close(d[3, 0], np.exp(-q * T), rtol=1e-15)                 # S = K is ITM-forward here
    ref = bsm.price(S, K, T, r, 1e-5, q, "call", greeks=True)
    assert_close(g[:, 1], ref.greeks.gamma, rtol=1e-12, atol=1e-300)
    assert_close(d[:, 1], ref.greeks.delta, rtol=1e-12, atol=1e-300)
    o = O.bs_greeks(S, K, T, r, 1e-5, q, "call")
    assert_close(d[:, 1], o["delta"], rtol=1e-9, atol=1e-300)
    assert_close(g[:, 2], O.bs_greeks(S, K, T, r, 0.2, q, "call")["gamma"], rtol=1e-10)


def test_vol_shift_to_zero_hits_the_same_limits():
    K, T, r, q = 100.0, 0.5, 0.05, 0.02
    kink = O.forward_kink(K, T, r, q)
    a = SF.option_surface([90.0, kink, 110.0], K, T, r, 0.2, q, "put", y_axis="vol_shift",
                          y_grid=[-0.2, 0.0], fields=("gamma",), kind="raw")["gamma"]
    b = SF.option_surface([90.0, kink, 110.0], K, T, r, 0.2, q, "put", y_axis="sigma",
                          y_grid=[0.0, 0.2], fields=("gamma",), kind="raw")["gamma"]
    assert np.isnan(a.values[1, 0]) and np.isnan(b.values[1, 0])
    keep = ~np.isnan(b.values)
    assert_close(a.values[keep], b.values[keep], rtol=1e-15, atol=1e-300)
    assert dict(a.diagnostics["nan_cells"]) == {"sigma_zero_kink": 1}


# --------------------------------------------------------------------------------------------- #
# the clamp on a Book
# --------------------------------------------------------------------------------------------- #
def test_book_surface_clamps_each_option_row_and_records_the_positions():
    as_of = np.datetime64("2026-11-24T20:00", "us")
    exp = as_of + np.timedelta64(30, "s")                        # 30 seconds to expiry
    book = Book.from_arrays(position_id=["a", "b"], instrument_id=["X-C-100", "X-P-95"],
                            underlying_id="X", quantity=[2.0, -1.0], as_of=as_of, kind="option",
                            right=["call", "put"], strike=[100.0, 95.0],
                            expiry_at=[exp, as_of + np.timedelta64(30, "D")], expiry=np.nan)
    snap = MarketSnapshot(as_of=as_of, spot={"X": 100.0}, rate=0.03, div_yield={"X": 0.0},
                          implied_vol={"X-C-100": 0.2, "X-P-95": 0.25})
    surf = SF.book_surface(book, snap, spot_grid=[95.0, 100.0, 105.0], y_axis="vol_shift",
                           y_grid=[0.0, 0.05], fields=("gamma",), kind="raw")["gamma"]
    assert surf.n_clamped == 6 and surf.tau_clamped.all()
    assert list(surf.diagnostics["clamped_positions"]) == ["a"]
    tmin = O.tau_min_years(1.0)
    S = np.array([95.0, 100.0, 105.0])
    want = (200.0 * O.bs_greeks(S, 100.0, tmin, 0.03, 0.2, 0.0, "call")["gamma"]
            - 100.0 * O.bs_greeks(S, 95.0, 30.0 / 365.0, 0.03, 0.25, 0.0, "put")["gamma"])
    assert_close(surf.values[:, 0], want, rtol=1e-9)
