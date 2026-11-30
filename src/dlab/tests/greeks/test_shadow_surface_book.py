"""``dlab.greeks.surfaces.book_shadow_surface`` (Phase 8 contract §0.3 GR2, §8.1, §8.2 GR-G10).

GR-G10 (identity): one underlying, one beta, so the book's shadow surface equals sum_i N_i shadow(g_i) - the
signed sum of each row's own one-option shadow surface (``option_shadow_surface`` per row; the per-cell shadow
values come from the oracle's ``shadow_greeks`` on ``_p8_oracle.greeks.bsm_greeks`` as well), rtol 1e-12.
Labels: float beta -> ("Q", "P"); a SkewBeta-like object -> ("Q", "Q-model:smile_dynamics:<rule>"); an equity
row adds its "traded" label and its delta (vega 0, so its shadow delta is 1 per unit). A book on two
underlyings raises naming ``book``; a row whose vol basis is a model parameter (Merton) raises naming ``book``;
missing / malformed beta raises naming ``spot_vol_beta``.

Sources: Phase 8 contract §0.3 GR2, ID5, §8.1, §8.2 GR-G10; ERRATA GV-05, GV-30, HP-28.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.greeks import surfaces as SF
from dlab.greeks.units import ConventionSet
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import greeks as O

AS_OF = np.datetime64("2026-11-24T21:00", "us")
DAYS = (30, 90, 90)
ROWS = dict(K=(100.0, 90.0, 110.0), right=("call", "put", "call"), qty=(5.0, -2.0, 3.0),
            sigma=(0.22, 0.30, 0.20))
R_, Q_ = 0.02, 0.01
SKEW_LIKE = types.SimpleNamespace(beta=-0.35, rule="sticky_local_vol",
                                  measures={"beta": ("Q-model:smile_dynamics:sticky_local_vol",)})


def _book(equity=True, second_underlying=False):
    n_opt = 3
    ids = ["a", "b", "c"] + (["eq"] if equity else [])
    und = ["X"] * len(ids)
    if second_underlying:
        und[-1] = "Y"
    kind = ["option"] * n_opt + (["equity"] if equity else [])
    book = Book.from_arrays(
        position_id=ids, instrument_id=["X-30-C", "X-90-P", "X-90-C"] + (["X"] if equity else []),
        underlying_id=und, quantity=list(ROWS["qty"]) + ([40.0] if equity else []), as_of=AS_OF, kind=kind,
        right=list(ROWS["right"]) + ([""] if equity else []),
        style=["european"] * n_opt + ([""] if equity else []),
        strike=list(ROWS["K"]) + ([np.nan] if equity else []),
        expiry_at=[AS_OF + np.timedelta64(d, "D") for d in DAYS] + ([None] if equity else []),
        expiry=np.nan, multiplier=[100.0] * n_opt + ([1.0] if equity else []))
    spot = {"X": 100.0, "Y": 50.0} if second_underlying else {"X": 100.0}
    snap = MarketSnapshot(as_of=AS_OF, spot=spot, rate=R_, div_yield={"X": Q_, "Y": 0.0},
                          implied_vol={"X-30-C": 0.22, "X-90-P": 0.3, "X-90-C": 0.2})
    return book, snap


S = np.array([85.0, 100.0, 115.0])
H = np.array([0.0, 5.0 / DAYS_PER_YEAR, 20.0 / DAYS_PER_YEAR])


@pytest.mark.parametrize("beta", [-0.8, SKEW_LIKE])
def test_gr_g10_linear_aggregation(beta):
    book, snap = _book()
    surf = SF.book_shadow_surface(book, snap, spot_vol_beta=beta, spot_grid=S, y_axis="elapsed", y_grid=H,
                                  kind="raw")
    s = beta if isinstance(beta, float) else beta.beta
    tot = {f: 0.0 for f in SF.SHADOW_FIELDS}
    oracle = {f: 0.0 for f in SF.SHADOW_FIELDS}
    for K, right, qty, sig, days in zip(ROWS["K"], ROWS["right"], ROWS["qty"], ROWS["sigma"], DAYS):
        T = days / DAYS_PER_YEAR
        leg = SF.option_shadow_surface(S, K, T, R_, sig, Q_, right, spot_vol_beta=s, y_axis="elapsed",
                                       y_grid=H, quantity=qty, multiplier=100.0, kind="raw")
        g = O.bsm_greeks(S[:, None], K, T - H[None, :], R_, R_ - Q_, sig, right)
        sh = O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=S[:, None], beta=s)
        for f in SF.SHADOW_FIELDS:
            tot[f] = tot[f] + leg[f].values
            oracle[f] = oracle[f] + qty * 100.0 * sh[f]
    tot["delta_shadow"] = tot["delta_shadow"] + 40.0          # the equity row: delta 1, vega 0
    oracle["delta_shadow"] = oracle["delta_shadow"] + 40.0
    for f in SF.SHADOW_FIELDS:
        assert_close(surf[f].values, tot[f], rtol=1e-12, atol=1e-12 * float(np.max(np.abs(tot[f]))), label=f)
        assert_close(surf[f].values, oracle[f], rtol=1e-10, atol=1e-10 * float(np.max(np.abs(oracle[f]))),
                     label=f"{f} vs oracle")


def test_book_labels_float_and_skew():
    book, snap = _book()
    f = SF.book_shadow_surface(book, snap, spot_vol_beta=-0.8, spot_grid=S, y_axis="elapsed", y_grid=H,
                               kind="raw")["gamma_shadow"]
    assert f.measure is None
    assert set(f.measures["values"]) == {"Q", "traded", "P"}
    assert f.diagnostics["beta_source"] == "float" and f.diagnostics["beta_label"] == "P"
    k = SF.book_shadow_surface(book, snap, spot_vol_beta=SKEW_LIKE, spot_grid=S, y_axis="elapsed", y_grid=H,
                               kind="raw")["gamma_shadow"]
    assert "Q-model:smile_dynamics:sticky_local_vol" in k.measures["values"]
    assert "P" not in k.measures["values"]
    assert k.diagnostics["rule"] == "sticky_local_vol" and k.diagnostics["beta_source"] == "skew"


def test_book_display_matches_raw_through_units():
    book, snap = _book(equity=False)
    conv = ConventionSet(futures_multiplier=50.0)
    raw = SF.book_shadow_surface(book, snap, spot_vol_beta=-0.8, spot_grid=S, y_axis="elapsed", y_grid=H,
                                 kind="raw")
    disp = SF.book_shadow_surface(book, snap, spot_vol_beta=-0.8, spot_grid=S, y_axis="elapsed", y_grid=H,
                                  conventions=conv)
    assert "gamma_futures_1pct_shadow" in disp and "delta_futures_shadow" in disp
    assert_close(disp["gamma_units_shadow"].values, raw["gamma_shadow"].values, rtol=1e-14)
    assert_close(disp["delta_dollars_shadow"].values, raw["delta_shadow"].values * S[:, None], rtol=1e-14)
    assert tuple(disp["gamma_units_shadow"].measures["values"]) == ("Q", "P")


def test_book_on_two_underlyings_raises_naming_book():
    book, snap = _book(second_underlying=True)
    with pytest.raises(ValueError, match="book"):
        SF.book_shadow_surface(book, snap, spot_vol_beta=-0.8, spot_grid=S, y_axis="elapsed", y_grid=H)


def test_model_parameter_vol_basis_raises_naming_book():
    book, snap = _book(equity=False)
    pol = PricingPolicy(european=PricerSpec("merton", params={"sigma": 0.15, "lam": 0.5, "mu_j": -0.08,
                                                              "delta": 0.15}))
    with pytest.raises(ValueError, match="book"):
        SF.book_shadow_surface(book, snap, spot_vol_beta=-0.8, spot_grid=S[:2], y_axis="elapsed", y_grid=H[:1],
                               policy=pol)


def test_book_beta_required():
    book, snap = _book()
    with pytest.raises(ValueError, match="spot_vol_beta"):
        SF.book_shadow_surface(book, snap, spot_vol_beta=None, spot_grid=S, y_axis="elapsed", y_grid=H)
    with pytest.raises(ValueError, match="spot_vol_beta"):
        SF.book_shadow_surface(book, snap, spot_vol_beta=types.SimpleNamespace(beta=-0.2), spot_grid=S,
                               y_axis="elapsed", y_grid=H)


def test_book_seed_recorded():
    book, snap = _book()
    f = SF.book_shadow_surface(book, snap, spot_vol_beta=-0.8, spot_grid=S, y_axis="elapsed", y_grid=H,
                               kind="raw", seed=11)["delta_shadow"]
    assert f.diagnostics["seed"] == 11
