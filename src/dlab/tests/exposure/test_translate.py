"""Tests for dlab.exposure.translate (Phase 3 contract §4; catalog BS.C13, BS.C16).

Part A: the R1 array kernels ``delta_notional`` and ``elasticity``. Part B: the book-level
``translate_priced`` / ``translate`` and ``Translation`` (incl. ``totals``). Goldens are the
contract's constants, checked against the independent closed form ``tests/_p3_oracle.py`` (or
in-test arithmetic on it), never against dlab.greeks / dlab.models.
"""
from __future__ import annotations

import dataclasses
import math
import time

import numpy as np
import pytest

import dlab
from dlab.core.instruments import Option
from dlab.core.market import Market
from dlab.core.result import validate_measure
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure import pricing as pricing_mod
from dlab.exposure.book import Book
from dlab.exposure.pricing import BookPrices, PricerSpec, PricingPolicy, price_positions
from dlab.exposure.translate import (
    Translation,
    delta_notional,
    elasticity,
    translate,
    translate_priced,
)
from dlab.greeks import units
from dlab.greeks.units import ConventionSet
from dlab.tests import _p3_books as fx
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

# Book A (contract §2): S = 100, r = .05, q = .02
S_A, R_A, Q_A = 100.0, 0.05, 0.02
V1, D1 = 6.307635154954198, 0.5644849344925215            # P1: long 10 calls K 100 T .5 s .20
V2, D2 = 3.2961583878719267, -0.30409862660233183         # P2: short 5 puts K 95 T .5 s .22


def test_book_a_constants_are_the_closed_form():
    assert_close(orc.price(S_A, 100.0, 0.5, R_A, 0.20, Q_A, "call"), V1, rtol=1e-14)
    assert_close(orc.delta(S_A, 100.0, 0.5, R_A, 0.20, Q_A, "call"), D1, rtol=1e-14)
    assert_close(orc.price(S_A, 95.0, 0.5, R_A, 0.22, Q_A, "put"), V2, rtol=1e-14)
    assert_close(orc.delta(S_A, 95.0, 0.5, R_A, 0.22, Q_A, "put"), D2, rtol=1e-14)


# ----------------------------------------------------------------------------- delta_notional

def test_delta_notional_book_a():
    dn = delta_notional([D1, D2, 1.0], spot=S_A, quantity=[10.0, -5.0, 300.0],
                        multiplier=[100.0, 100.0, 1.0])
    assert isinstance(dn, np.ndarray) and dn.shape == (3,)
    assert_close(dn, [56448.49344925214, 15204.931330116591, 30000.0], rtol=1e-12)


def test_delta_notional_long_put_is_negative():
    d_put = orc.delta(S_A, 95.0, 0.5, R_A, 0.22, Q_A, "put")
    assert delta_notional(d_put, spot=S_A, quantity=5.0, multiplier=100.0) < 0.0
    assert delta_notional(d_put, spot=S_A, quantity=-5.0, multiplier=100.0) > 0.0


def test_delta_notional_equals_units_delta_dollars(rng):
    d = rng.uniform(-1.0, 1.0, 50)
    S = rng.uniform(1.0, 5000.0, 50)
    n = rng.integers(-50, 50, 50).astype(float)
    M = rng.choice([1.0, 10.0, 100.0], 50)
    assert_close(delta_notional(d, spot=S, quantity=n, multiplier=M),
                 units.delta_dollars(d, spot=S, quantity=n, multiplier=M), rtol=1e-15,
                 atol=1e-300)


def test_delta_notional_spot_zero_and_nan():
    out = delta_notional([0.3, -0.7, np.nan, 0.5], spot=[0.0, 0.0, 0.0, np.nan], quantity=2.0,
                         multiplier=100.0)
    assert_close(out[:2], 0.0, atol=1e-300)            # n M delta S at S = 0 (no spot exposure)
    assert np.isnan(out[2]) and np.isnan(out[3])       # missing propagates, never filled
    assert np.isnan(delta_notional(np.nan, spot=100.0))


def test_delta_notional_r1_shapes():
    out = delta_notional(0.5, spot=100.0, quantity=2.0, multiplier=100.0)
    assert type(out) is float
    assert_close(out, 10000.0, rtol=1e-15)
    one = delta_notional(np.array([0.5]), spot=100.0)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    grid = delta_notional(np.full((2, 1), 0.5), spot=np.array([90.0, 100.0, 110.0]))
    assert grid.shape == (2, 3)
    assert type(delta_notional(np.float64(0.5), spot=np.float64(100.0))) is float


@pytest.mark.parametrize("kwargs, match", [
    ({"delta": np.inf, "spot": 100.0}, "delta"),
    ({"delta": 0.5, "spot": -1.0}, "spot"),
    ({"delta": 0.5, "spot": np.inf}, "spot"),
    ({"delta": 0.5, "spot": 100.0, "multiplier": 0.0}, "multiplier"),
    ({"delta": 0.5, "spot": 100.0, "multiplier": -100.0}, "multiplier"),
    ({"delta": 0.5, "spot": 100.0, "quantity": np.inf}, "quantity"),
    ({"delta": True, "spot": 100.0}, "delta"),
    ({"delta": 0.5, "spot": 100.0, "quantity": False}, "quantity"),
    ({"delta": None, "spot": 100.0}, "delta"),
    ({"delta": 0.5, "spot": "100"}, "spot"),
    ({"delta": [0.5, 0.4], "spot": [100.0, 90.0, 80.0]}, "broadcast"),
])
def test_delta_notional_validation(kwargs, match):
    delta = kwargs.pop("delta")
    with pytest.raises(ValueError, match=match):
        delta_notional(delta, **kwargs)


# ----------------------------------------------------------------------------- elasticity

def test_elasticity_book_a():
    om, masked = elasticity([V1, V2], [D1, D2], spot=S_A)
    assert_close(om, [8.949232487696419, -9.225849938560286], rtol=1e-12)
    assert masked.tolist() == [False, False]


def test_elasticity_hull_49_50_20wk():
    T = 20.0 / 52.0
    for right, golden in (("call", 10.647089139322603), ("put", -9.575037479941718)):
        V = orc.price(49.0, 50.0, T, 0.05, 0.2, 0.0, right)
        D = orc.delta(49.0, 50.0, T, 0.05, 0.2, 0.0, right)
        om, masked = elasticity(V, D, spot=49.0)
        assert type(om) is float and masked is False
        assert_close(om, golden, rtol=1e-12)


def test_elasticity_bs17_cell_is_masked():
    """S = 90, K = 100, T = 1/365, r = .05, sigma = .05: V underflows to 0 (ERRATA BS-17)."""
    V = orc.price(90.0, 100.0, 1.0 / 365.0, 0.05, 0.05, 0.0, "call")
    D = orc.delta(90.0, 100.0, 1.0 / 365.0, 0.05, 0.05, 0.0, "call")
    assert_close(V, 0.0, atol=1e-300)
    om, masked = elasticity(V, D, spot=90.0)
    assert masked is True and np.isnan(om)


def _property_grid():
    Sg, Tg, sg, qg, rg = (np.asarray(x, float).ravel() for x in np.meshgrid(
        np.array([0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 2.0]) * 100.0,
        [1.0 / 365.0, 0.1, 0.5, 1.0, 3.0], [0.05, 0.2, 0.6], [0.0, 0.03], [-0.01, 0.0, 0.05],
        indexing="ij"))
    return Sg, Tg, sg, qg, rg


def test_elasticity_property_grid():
    """Unmasked calls have Omega > 1 (min 1.4109); unmasked puts Omega < 0. |Omega_put| > 1 is NOT
    asserted: deep-ITM puts reach |Omega| = 0.421."""
    Sg, Tg, sg, qg, rg = _property_grid()
    for right in ("call", "put"):
        V = orc.price(Sg, 100.0, Tg, rg, sg, qg, right)
        D = orc.delta(Sg, 100.0, Tg, rg, sg, qg, right)
        om, masked = elasticity(V, D, spot=Sg)
        assert masked.tolist() == (~(V > 1e-12 * Sg)).tolist()   # masked where V <= 1e-12 S
        assert np.all(np.isnan(om[masked])) and np.all(np.isfinite(om[~masked]))
        assert_close(om[~masked], Sg[~masked] * D[~masked] / V[~masked], rtol=1e-14)
        if right == "call":
            assert np.all(om[~masked] > 1.0)
            assert_close(om[~masked].min(), 1.410906934011326, rtol=1e-9)
        else:
            assert np.all(om[~masked] < 0.0)
            assert_close(om[~masked].max(), -0.4210088397967577, rtol=1e-9)
        assert masked.sum() > 0                          # the BS-17 cells exist on this grid


def test_elasticity_equity_identity():
    S = np.array([1.0, 37.5, 100.0, 4321.123])
    om, masked = elasticity(S, np.ones_like(S), spot=S)
    assert_close(om, 1.0, rtol=1e-15)
    assert not masked.any()


def test_elasticity_mask_rules():
    V = np.array([np.nan, 5.0, 5.0, -1e-17, 5.0, 1e-13, 2e-12, 0.0])
    D = np.array([0.5, 0.5, 0.5, 0.0, np.nan, 0.5, 0.5, 0.5])
    S = np.array([100.0, np.nan, 0.0, 100.0, 100.0, 1.0, 1.0, 100.0])
    om, masked = elasticity(V, D, spot=S)
    #            NaN V  NaN S  S = 0  V < 0  NaN delta  V <= 1e-12 S  V > 1e-12 S  V = 0
    assert masked.tolist() == [True, True, True, True, False, True, False, True]
    assert np.all(np.isnan(om[masked]))
    assert np.isnan(om[4])                              # missing delta propagates, not masked
    assert_close(om[6], 1.0 * 0.5 / 2e-12, rtol=1e-15)
    # mask_rel = 0: only V <= 0 (or NaN / S = 0) is masked
    om0, m0 = elasticity([0.0, 1e-300], [0.5, 0.5], spot=100.0, mask_rel=0.0)
    assert m0.tolist() == [True, False] and np.isfinite(om0[1])


def test_elasticity_r1_shapes():
    om, masked = elasticity(V1, D1, spot=S_A)
    assert type(om) is float and type(masked) is bool
    om, masked = elasticity(np.array([V1]), D1, spot=S_A)
    assert om.shape == (1,) and masked.shape == (1,) and masked.dtype == bool
    om, masked = elasticity(np.full((2, 1), V1), D1, spot=np.array([99.0, 100.0, 101.0]))
    assert om.shape == (2, 3) and masked.shape == (2, 3)
    res = elasticity(V1, D1, spot=S_A)
    assert isinstance(res, tuple) and len(res) == 2


@pytest.mark.parametrize("args, kwargs, match", [
    ((np.inf, 0.5), {"spot": 100.0}, "value"),
    ((5.0, -np.inf), {"spot": 100.0}, "delta"),
    ((5.0, 0.5), {"spot": -100.0}, "spot"),
    ((5.0, 0.5), {"spot": np.inf}, "spot"),
    ((5.0, 0.5), {"spot": 100.0, "mask_rel": -1e-12}, "mask_rel"),
    ((5.0, 0.5), {"spot": 100.0, "mask_rel": np.inf}, "mask_rel"),
    ((5.0, 0.5), {"spot": 100.0, "mask_rel": np.nan}, "mask_rel"),
    ((5.0, 0.5), {"spot": 100.0, "mask_rel": True}, "mask_rel"),
    ((5.0, 0.5), {"spot": 100.0, "mask_rel": [1e-12]}, "mask_rel"),
    ((True, 0.5), {"spot": 100.0}, "value"),
    ((None, 0.5), {"spot": 100.0}, "value"),
    (([5.0, 4.0], [0.5, 0.4, 0.3]), {"spot": 100.0}, "broadcast"),
])
def test_elasticity_validation(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        elasticity(*args, **kwargs)


# ----------------------------------------------------------------------------- vectorization

def test_kernels_scalar_loop_equals_vector_call():
    Sg, Tg, sg, qg, rg = _property_grid()
    right = np.where(np.arange(Sg.size) % 2 == 0, "call", "put")
    V = orc.price(Sg, 100.0, Tg, rg, sg, qg, right)
    D = orc.delta(Sg, 100.0, Tg, rg, sg, qg, right)
    n = np.linspace(-20.0, 20.0, Sg.size)
    om_v, m_v = elasticity(V, D, spot=Sg)
    dn_v = delta_notional(D, spot=Sg, quantity=n, multiplier=100.0)
    om_s, m_s, dn_s = [], [], []
    for i in range(Sg.size):
        o, m = elasticity(float(V[i]), float(D[i]), spot=float(Sg[i]))
        om_s.append(o)
        m_s.append(m)
        dn_s.append(delta_notional(float(D[i]), spot=float(Sg[i]), quantity=float(n[i]),
                                   multiplier=100.0))
    assert m_v.tolist() == m_s
    assert_close(om_v[~m_v], np.array(om_s)[~m_v], rtol=1e-13)
    assert_close(dn_v, dn_s, rtol=1e-13, atol=1e-300)


def test_translate_module_hygiene():
    import inspect

    import dlab.exposure.translate as mod

    src = inspect.getsource(mod)
    assert "import pandas" not in src and "matplotlib" not in src
    assert "nansum" not in src and "nanmean" not in src


# =============================================================================================
# Part B: translate_priced / translate / Translation (contract §4)
# =============================================================================================

T_FRI, T_THU = fx.T_FRI, fx.T_THU
N_A = np.array([1000.0, -500.0, 300.0])                    # N = n M of P1, P2, P3
DN_A = [56448.49344925214, 15204.931330116591, 30000.0]
OM_A = [8.949232487696419, -9.225849938560286, 1.0]
GP1PCT_A = [13.747897205982195, -5.590564149623622, 0.0]
BETA = 1.10
BETA_OPT_A = [9.844155736466062, -10.148434932416315, 1.10]
BETA_ADJ_A = [62093.34279417736, 16725.424463128253, 33000.0]
BETA_ADJ_NET_A = 111818.76725730562
FIELDS = ("position_id", "underlying_id", "fund_id", "structure_id", "delta_notional", "omega",
          "omega_masked", "beta_opt", "beta_adjusted_notional", "gamma_pnl_1pct",
          "cash_gamma_1pct", "vega_per_vol_point", "theta_per_day", "measure", "beta_measure",
          "beta_source", "vega_kind", "vol_basis")
FLOAT_FIELDS = ("delta_notional", "omega", "beta_opt", "beta_adjusted_notional",
                "gamma_pnl_1pct", "cash_gamma_1pct", "vega_per_vol_point", "theta_per_day")
LABEL_FIELDS = ("position_id", "underlying_id", "fund_id", "structure_id", "measure",
                "beta_measure", "vega_kind", "vol_basis")


def _assert_same(actual, expected, *, rtol, label=""):
    """Same NaN pattern, and close (rtol) wherever the expected value is a number."""
    a, e = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert np.isnan(a).tolist() == np.isnan(e).tolist(), f"{label}: NaN pattern differs"
    ok = ~np.isnan(e)
    if ok.any():
        assert_close(a[ok], e[ok], rtol=rtol, atol=1e-300, label=label)


def _oracle_a(name):
    """Per-unit oracle value of ``name`` for the Book A options P1, P2 (contract §2)."""
    f = getattr(orc, name)
    return np.array([f(S_A, 100.0, 0.5, R_A, 0.20, Q_A, "call"),
                     f(S_A, 95.0, 0.5, R_A, 0.22, Q_A, "put")])


def _with_beta(book, beta, measure="P", source="test: 2y weekly OLS vs index"):
    """The same rows with beta_u / beta_source / beta_measure replaced (Book re-validates)."""
    cols = book.columns()
    b = np.broadcast_to(np.asarray(beta, dtype=float), (book.n,)).copy()
    src = np.array([None if np.isnan(x) else source for x in b.tolist()], dtype=object)
    cols.update(beta_u=b, beta_source=src, beta_measure=measure)
    return Book(**cols)


def _snap(spot, iv, *, r=0.05, q=None, as_of=T_FRI, marks=None):
    q = {u: 0.0 for u in spot} if q is None else q
    return MarketSnapshot(as_of, spot, r, div_yield=q, implied_vol=iv,
                          option_mark={} if marks is None else marks)


def _book(rows, *, und="U", as_of=T_FRI):
    """rows: (pid, kind, right, K, tau, qty, style); equity rows pass right "" and NaN K / tau."""
    pid = [r[0] for r in rows]
    return Book.from_arrays(position_id=pid, instrument_id=[f"I-{p}" for p in pid],
                            underlying_id=und, quantity=[r[5] for r in rows], as_of=as_of,
                            kind=[r[1] for r in rows], right=[r[2] for r in rows],
                            strike=[r[3] for r in rows], expiry=[r[4] for r in rows],
                            style=[r[6] for r in rows])


# ----------------------------------------------------------------------------- Book A goldens

def test_translate_book_a_goldens():
    tr = translate(fx.book_a(), fx.snapshot_a())
    assert isinstance(tr, Translation)
    assert tr.position_id.tolist() == ["P1", "P2", "P3"]
    assert tr.underlying_id.tolist() == ["A", "A", "A"] and tr.fund_id.tolist() == ["F1"] * 3
    assert tr.structure_id.tolist() == ["S-A", "S-A", "<unstructured>"]
    assert_close(tr.delta_notional, DN_A, rtol=1e-12)
    assert_close(tr.omega, OM_A, rtol=1e-12)
    assert tr.omega_masked.tolist() == [False, False, False]
    assert tr.measure.tolist() == ["Q", "Q", "traded"]
    assert tr.vega_kind.tolist() == ["sigma", "sigma", ""]
    assert tr.vol_basis.tolist() == ["bs_iv", "bs_iv", ""]
    assert tr.diagnostics["n_masked"] == 0
    bp = tr.diagnostics["prices"]                             # the one pricing call, kept
    assert isinstance(bp, BookPrices) and tr.diagnostics["seed"] == bp.diagnostics["seed"]
    assert tr.diagnostics["model_id"].tolist() == ["black_scholes", "black_scholes", "equity"]


def test_translate_book_a_delta_notional_from_oracle():
    """delta notional = n M delta S (independent: the oracle delta)."""
    tr = translate(fx.book_a(), fx.snapshot_a())
    assert_close(tr.delta_notional[:2], N_A[:2] * _oracle_a("delta") * S_A, rtol=1e-12)
    assert_close(tr.delta_notional[2], 300.0 * S_A, rtol=1e-15)


def test_book_level_long_put_has_negative_delta_notional():
    book = _book([("LP", "option", "put", 95.0, 0.5, 5.0, "european"),
                  ("SP", "option", "put", 95.0, 0.5, -5.0, "european")])
    tr = translate(book, _snap({"U": 100.0}, {"I-LP": 0.22, "I-SP": 0.22}, q={"U": 0.02}))
    assert tr.delta_notional[0] < 0.0 < tr.delta_notional[1]
    assert_close(tr.delta_notional[0], -tr.delta_notional[1], rtol=1e-15)


def test_book_a_beta_goldens_and_identity():
    book = _with_beta(fx.book_a(), BETA)
    tr = translate(book, fx.snapshot_a())
    assert_close(tr.beta_opt, BETA_OPT_A, rtol=1e-12)
    assert_close(tr.beta_adjusted_notional, BETA_ADJ_A, rtol=1e-12)
    # independent: beta_opt = S delta / V x beta_u from the oracle
    assert_close(tr.beta_opt[:2], S_A * _oracle_a("delta") / _oracle_a("price") * BETA,
                 rtol=1e-12)
    # identity N V beta_opt = N delta S beta_u (beta_adjusted is computed directly)
    V = np.r_[_oracle_a("price"), S_A]
    assert_close(N_A * V * tr.beta_opt, tr.beta_adjusted_notional, rtol=1e-12)
    assert_close(math.fsum(tr.beta_adjusted_notional.tolist()), BETA_ADJ_NET_A, rtol=1e-12)
    assert tr.beta_measure.tolist() == ["P", "P", "P"]
    assert tr.beta_source.tolist() == ["test: 2y weekly OLS vs index"] * 3
    assert tr.diagnostics["n_beta_missing"] == 0


def test_missing_beta_gives_nan_never_zero():
    book = _with_beta(fx.book_a(), [BETA, np.nan, np.nan])
    tr = translate(book, fx.snapshot_a())
    assert_close(tr.beta_opt[0], BETA_OPT_A[0], rtol=1e-12)
    assert_close(tr.beta_adjusted_notional[0], BETA_ADJ_A[0], rtol=1e-12)
    assert np.isnan(tr.beta_opt[1:]).all() and np.isnan(tr.beta_adjusted_notional[1:]).all()
    assert tr.beta_measure.tolist() == ["P", "", ""]
    assert tr.beta_source.tolist() == ["test: 2y weekly OLS vs index", None, None]
    assert tr.diagnostics["n_beta_missing"] == 2
    assert np.isfinite(tr.delta_notional).all()           # pricing fields unaffected
    tot = tr.totals(by=("underlying_id",))
    assert np.isnan(tot["beta"]["net"]["beta_adjusted_notional"][0])
    assert tot["beta"]["n_missing"]["beta_adjusted_notional"].tolist() == [2]


def test_book_a_gamma_vega_theta_dollars():
    tr = translate(fx.book_a(), fx.snapshot_a())
    assert_close(tr.gamma_pnl_1pct, GP1PCT_A, rtol=1e-12, atol=1e-300)
    G = _oracle_a("gamma")
    assert_close(tr.gamma_pnl_1pct[:2], N_A[:2] * 0.5 * G * (0.01 * S_A) ** 2, rtol=1e-12)
    assert_close(tr.cash_gamma_1pct[:2], N_A[:2] * G * S_A ** 2 / 100.0, rtol=1e-12)
    assert_close(tr.cash_gamma_1pct[2], 0.0, atol=1e-300)
    # MS-11 clarification: cash_gamma_1pct = 200 x gamma_pnl_1pct
    assert_close(math.fsum(tr.cash_gamma_1pct.tolist()),
                 200.0 * math.fsum(tr.gamma_pnl_1pct.tolist()), rtol=1e-12)
    assert_close(tr.vega_per_vol_point[:2], N_A[:2] * _oracle_a("vega") * 0.01, rtol=1e-12)
    assert_close(tr.theta_per_day[:2], N_A[:2] * _oracle_a("theta") / 365.0, rtol=1e-12)
    assert_close(tr.vega_per_vol_point[2], 0.0, atol=1e-300)
    assert_close(tr.theta_per_day[2], 0.0, atol=1e-300)
    assert_close(math.fsum(tr.vega_per_vol_point.tolist()), 151.96553282792428, rtol=1e-12)
    assert_close(math.fsum(tr.theta_per_day.tolist()), -12.903974737822455, rtol=1e-12)


def test_hull_49_50_20wk_elasticity():
    tr = translate(fx.hull_book(), fx.hull_snapshot())
    assert_close(tr.omega, [10.647089139322603, -9.575037479941718], rtol=1e-12)
    assert not tr.omega_masked.any()


def test_bs17_cell_is_masked_at_book_level():
    """S = 90, K = 100, T = 1/365, r = .05, sigma = .05: V = 0 (ERRATA BS-17)."""
    book = _with_beta(_book([("C", "option", "call", 100.0, 1.0 / 365.0, 1.0, "european")]),
                      1.2)
    tr = translate(book, _snap({"U": 90.0}, {"I-C": 0.05}))
    assert tr.omega_masked.tolist() == [True] and np.isnan(tr.omega[0])
    assert np.isnan(tr.beta_opt[0])                          # masked omega -> NaN beta_opt
    assert np.isfinite(tr.beta_adjusted_notional[0])         # computed directly: n M delta S b
    assert_close(tr.beta_adjusted_notional[0], 0.0, atol=1e-300)
    assert tr.diagnostics["n_masked"] == 1


def test_property_grid_at_book_level():
    """Unmasked calls Omega > 1, unmasked puts Omega < 0 on the contract grid, masked exactly
    where V <= 1e-12 S (the book's own V); Omega agrees with the oracle where V is not tiny."""
    S, T, sig, q, r = _property_grid()
    m = S.size
    for right in ("call", "put"):
        pid = [f"G{i}" for i in range(m)]
        book = Book.from_arrays(position_id=pid, instrument_id=pid,
                                underlying_id=[f"U{i}" for i in range(m)], quantity=1.0,
                                as_of=T_FRI, right=right, strike=100.0, expiry=T)
        bp = price_positions(book, S=S, tau=T, r=r, sigma=sig, q=q, greeks=True)
        tr = translate_priced(book, bp, spot=S)
        assert tr.omega_masked.tolist() == (~(bp.value > 1e-12 * S)).tolist()
        ok = ~tr.omega_masked
        assert np.isfinite(tr.omega[ok]).all() and np.isnan(tr.omega[~ok]).all()
        assert (tr.omega[ok] > 1.0).all() if right == "call" else (tr.omega[ok] < 0.0).all()
        V = orc.price(S, 100.0, T, r, sig, q, right)
        good = V > 1e-6 * S
        ref = S[good] * orc.delta(S, 100.0, T, r, sig, q, right)[good] / V[good]
        assert_close(tr.omega[good], ref, rtol=1e-9)


# ----------------------------------------------------------------------------- edge cases

def test_spot_zero_rows():
    """S = 0: display fields NaN and listed; delta notional 0; Omega masked (contract §4)."""
    book = _book([("c", "option", "call", 100.0, 0.5, 2.0, "european"),
                  ("p", "option", "put", 100.0, 0.5, -3.0, "european"),
                  ("e", "equity", "", np.nan, np.nan, 50.0, "")])
    book = _with_beta(book, 0.9)
    tr = translate(book, _snap({"U": 0.0}, {"I-c": 0.2, "I-p": 0.2}, q={"U": 0.02}))
    assert_close(tr.delta_notional, 0.0, atol=1e-300)
    assert tr.omega_masked.all() and np.isnan(tr.omega).all() and np.isnan(tr.beta_opt).all()
    assert_close(tr.beta_adjusted_notional, 0.0, atol=1e-300)
    for f in ("gamma_pnl_1pct", "cash_gamma_1pct", "vega_per_vol_point", "theta_per_day"):
        assert np.isnan(getattr(tr, f)).all(), f
    assert tr.diagnostics["display_spot_zero"] == ["c", "p", "e"]
    assert tr.diagnostics["n_masked"] == 3


def test_nan_spot_propagates_as_missing():
    book = _book([("c", "option", "call", 100.0, 0.5, 2.0, "european"),
                  ("e", "equity", "", np.nan, np.nan, 50.0, "")])
    tr = translate(book, _snap({"U": np.nan}, {"I-c": 0.2}))
    for f in FLOAT_FIELDS:
        assert np.isnan(getattr(tr, f)).all(), f
    assert tr.omega_masked.all()
    assert tr.diagnostics["display_spot_zero"] == []


def test_equity_rows_are_identities():
    book = _book([("e1", "equity", "", np.nan, np.nan, 300.0, ""),
                  ("e2", "equity", "", np.nan, np.nan, -120.0, "")])
    tr = translate(_with_beta(book, 0.8), _snap({"U": 37.5}, {}))
    assert_close(tr.omega, 1.0, rtol=1e-15)
    assert_close(tr.delta_notional, [300.0 * 37.5, -120.0 * 37.5], rtol=1e-15)
    assert_close(tr.beta_opt, 0.8, rtol=1e-15)
    assert_close(tr.beta_adjusted_notional, [300.0 * 37.5 * 0.8, -120.0 * 37.5 * 0.8],
                 rtol=1e-15)
    for f in ("gamma_pnl_1pct", "cash_gamma_1pct", "vega_per_vol_point", "theta_per_day"):
        assert_close(getattr(tr, f), 0.0, atol=1e-300)
    assert tr.measure.tolist() == ["traded", "traded"]
    assert tr.vega_kind.tolist() == ["", ""] and tr.vol_basis.tolist() == ["", ""]


def test_engine_error_cell_is_nan_and_counted():
    """CRR at sigma = .001 fails in the engine (§1.7): NaN fields, Omega masked, counted."""
    book = _book([("AM", "option", "put", 100.0, 0.5, 1.0, "american"),
                  ("EU", "option", "call", 100.0, 0.5, 1.0, "european")])
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}))
    tr = translate(book, _snap({"U": 100.0}, {"I-AM": 0.001, "I-EU": 0.2}), policy=pol)
    assert np.isnan(tr.delta_notional[0]) and np.isfinite(tr.delta_notional[1])
    assert tr.omega_masked.tolist() == [True, False]
    assert tr.diagnostics["n_engine_error"] == 1


def test_american_row_without_american_spec_raises():
    book = _book([("AM", "option", "put", 100.0, 0.5, 1.0, "american")])
    with pytest.raises(ValueError, match="American"):
        translate(book, _snap({"U": 100.0}, {"I-AM": 0.2}))


def test_any_engine_through_translate_priced():
    """A CRR American put and a Merton call translate with their own engine's delta; labels
    are per position."""
    book = _book([("AM", "option", "put", 105.0, 0.75, -3.0, "american"),
                  ("MJ", "option", "call", 95.0, 0.4, 2.0, "european"),
                  ("EQ", "equity", "", np.nan, np.nan, 40.0, "")])
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}),
                        by_position={"MJ": fx.merton_spec()})
    S, r, q = 101.0, 0.04, 0.01
    snap = _snap({"U": S}, {"I-AM": 0.27}, r=r, q={"U": q})
    tr = translate(book, snap, policy=pol)
    am = dlab.price(Option("put", 105.0, 0.75, "american"), Market(S, r, q, 0.27),
                    model="binomial", greeks=True, steps=201)
    mp = dict(fx.MERTON_PARAMS)
    mj = dlab.price(Option("call", 95.0, 0.4), Market(S, r, q, mp.pop("sigma")), model="merton",
                    greeks=True, **mp)
    assert_close(tr.delta_notional[:2], [-300.0 * am.greeks.delta * S, 200.0 * mj.greeks.delta * S],
                 rtol=1e-12)
    assert_close(tr.omega[:2], [S * am.greeks.delta / am.price, S * mj.greeks.delta / mj.price],
                 rtol=1e-12)
    assert tr.measure.tolist() == ["Q", "Q-model:merton", "traded"]
    assert tr.vol_basis.tolist() == ["bs_iv", "model:merton:sigma", ""]
    assert tr.vega_kind.tolist() == ["sigma", "sigma", ""]


def test_heston_row_labels():
    book = _book([("H1", "option", "call", 105.0, 0.5, 1.0, "european")])
    pol = PricingPolicy(by_position={"H1": fx.heston_spec()})
    tr = translate(book, _snap({"U": 100.0}, {}, r=0.03, q={"U": 0.01}), policy=pol)
    assert tr.measure.tolist() == ["Q-model:heston"]
    assert tr.vega_kind.tolist() == ["sqrt_v0"]
    assert tr.vol_basis.tolist() == ["model:heston:sqrt_v0"]
    assert "sqrt(v0)" in tr.units["vega_per_vol_point"]
    assert np.isfinite(tr.vega_per_vol_point).all()


def test_mixed_rights_take_one_vectorized_bsm_call(monkeypatch):
    calls = []
    real = pricing_mod._bsm.price

    def counting(*args, **kwargs):
        calls.append(np.asarray(args[6]).tolist())
        return real(*args, **kwargs)

    monkeypatch.setattr(pricing_mod._bsm, "price", counting)
    translate(fx.book_a(), fx.snapshot_a())
    assert len(calls) == 1 and sorted(calls[0]) == ["call", "put"]


# ----------------------------------------------------------------------------- conventions

def test_conventions_scale_vega_and_theta_only():
    base = translate(fx.book_a(), fx.snapshot_a())
    c = ConventionSet(vol_point=1.0, time_basis=252, gamma="cash_1pct")
    tr = translate(fx.book_a(), fx.snapshot_a(), conventions=c)
    assert_close(tr.vega_per_vol_point[:2], N_A[:2] * _oracle_a("vega"), rtol=1e-12)
    assert_close(tr.theta_per_day[:2], N_A[:2] * _oracle_a("theta") / 252.0, rtol=1e-12)
    for f in ("delta_notional", "omega", "gamma_pnl_1pct", "cash_gamma_1pct"):
        _assert_same(getattr(tr, f), getattr(base, f), rtol=1e-15, label=f)
    assert "1.00 of the vol" in tr.units["vega_per_vol_point"]
    assert "trading session" in tr.units["theta_per_day"]
    assert "vol point" in base.units["vega_per_vol_point"]
    assert "calendar day" in base.units["theta_per_day"]


# ----------------------------------------------------------------------------- tau / as_of

def test_expiry_at_rows_are_repriced_at_the_snapshot_instant():
    """A Thursday book (expiry_at set) translated at Friday's snapshot equals the Friday book;
    the as_of mismatch is recorded."""
    fri = translate(fx.book_a(T_FRI), fx.snapshot_a(T_FRI))
    thu = translate(fx.book_a(T_THU), fx.snapshot_a(T_FRI))
    for f in FLOAT_FIELDS:
        _assert_same(getattr(thu, f), getattr(fri, f), rtol=1e-15, label=f)
    assert thu.diagnostics["as_of_mismatch"] == ["P1", "P2", "P3"]
    assert fri.diagnostics["as_of_mismatch"] == []
    assert thu.diagnostics["tau_source"].tolist() == ["expiry_at", "expiry_at", ""]


def test_stale_year_fraction_raises():
    """An option whose tau is the stored year fraction (no expiry_at) must be priced at its own
    as_of: a different snapshot instant would silently use a stale tau."""
    with pytest.raises(ValueError, match="as_of"):
        translate(fx.hull_book(T_THU), fx.hull_snapshot(T_FRI))
    with pytest.raises(ValueError, match="as_of"):
        translate(fx.book_a(T_THU), fx.snapshot_a(T_FRI), tau_source="option.expiry")
    tr = translate(fx.book_a(T_FRI), fx.snapshot_a(T_FRI), tau_source="option.expiry")
    assert_close(tr.delta_notional, DN_A, rtol=1e-12)


# ----------------------------------------------------------------------------- seeds

def _mc_case():
    book = _book([("MC", "option", "call", 100.0, 0.5, 1.0, "european"),
                  ("BS", "option", "put", 100.0, 0.5, 1.0, "european")])
    pol = PricingPolicy(by_position={"MC": PricerSpec("monte_carlo", {"n_paths": 2000})})
    return book, _snap({"U": 100.0}, {"I-MC": 0.2, "I-BS": 0.2}), pol


def test_seed_is_resolved_once_and_reproducible():
    book, snap, pol = _mc_case()
    a = translate(book, snap, policy=pol, seed=11)
    b = translate(book, snap, policy=pol, seed=11)
    for f in FLOAT_FIELDS:
        _assert_same(getattr(a, f), getattr(b, f), rtol=1e-15, label=f)
    assert a.diagnostics["seed"] == 11 and "MC" in a.diagnostics["position_seeds"]
    drawn = translate(book, snap, policy=pol, seed=None)
    assert drawn.diagnostics["seed_drawn"] is True
    replay = translate(book, snap, policy=pol, seed=drawn.diagnostics["seed"])
    assert_close(replay.delta_notional, drawn.delta_notional, rtol=1e-15)
    gen = translate(book, snap, policy=pol, seed=np.random.default_rng(3))
    assert gen.diagnostics["seed_from_generator"] is True
    assert isinstance(gen.diagnostics["seed"], int)


# ----------------------------------------------------------------------------- validation

def _book_a_prices(**kw):
    book, snap = fx.book_a(), fx.snapshot_a()
    bp = price_positions(book, S=100.0, tau=[0.5, 0.5, np.nan], r=0.05,
                         sigma=[0.20, 0.22, np.nan], q=[0.02, 0.02, np.nan], **kw)
    return book, snap, bp


def test_translate_priced_equals_translate():
    book, snap, bp = _book_a_prices(greeks=True)
    a = translate_priced(book, bp, spot=100.0)
    b = translate(book, snap)
    for f in FLOAT_FIELDS:
        _assert_same(getattr(a, f), getattr(b, f), rtol=1e-15, label=f)
    for f in LABEL_FIELDS:
        assert getattr(a, f).tolist() == getattr(b, f).tolist(), f


@pytest.mark.parametrize("case, match", [
    ("not_book", "Book"),
    ("not_prices", "BookPrices"),
    ("no_greeks", "greeks"),
    ("cell_axis", "one market state"),
    ("wrong_n", "positions"),
    ("spot_inf", "spot"),
    ("spot_neg", "spot"),
    ("spot_shape", "spot"),
    ("spot_bool", "spot"),
    ("conventions", "ConventionSet"),
    ("equity_measure", "traded"),
    ("p_measure", "P labels"),
])
def test_translate_priced_validation(case, match):
    book, snap, bp = _book_a_prices(greeks=True)
    kw = {"spot": 100.0}
    if case == "not_book":
        book = fx.book_a_rows()
    elif case == "not_prices":
        bp = bp.value
    elif case == "no_greeks":
        bp = _book_a_prices()[2]
    elif case == "cell_axis":
        bp = price_positions(book, S=np.array([[99.0], [101.0]]), tau=[0.5, 0.5, np.nan],
                             r=0.05, sigma=[0.20, 0.22, np.nan], q=[0.02, 0.02, np.nan],
                             greeks=True)
    elif case == "wrong_n":
        book = book.select([0, 1])
    elif case == "spot_inf":
        kw["spot"] = np.inf
    elif case == "spot_neg":
        kw["spot"] = -1.0
    elif case == "spot_shape":
        kw["spot"] = [100.0, 100.0]
    elif case == "spot_bool":
        kw["spot"] = True
    elif case == "conventions":
        kw["conventions"] = "365"
    elif case == "equity_measure":
        bp = dataclasses.replace(bp, measure=np.array(["Q", "Q", "Q"]))
    elif case == "p_measure":
        bp = dataclasses.replace(bp, measure=np.array(["P", "Q", "traded"]))
    with pytest.raises(ValueError, match=match):
        translate_priced(book, bp, **kw)


def test_translate_validation():
    with pytest.raises(ValueError, match="MarketSnapshot"):
        translate(fx.book_a(), {"A": 100.0})
    with pytest.raises(ValueError, match="Book"):
        translate(fx.book_a_rows(), fx.snapshot_a())
    with pytest.raises(ValueError, match="tau_source"):
        translate(fx.book_a(), fx.snapshot_a(), tau_source="roll")
    with pytest.raises(ValueError, match="A-C-100"):                  # missing IV names the id
        translate(fx.book_a(), MarketSnapshot(T_FRI, {"A": 100.0}, 0.05,
                                              div_yield={"A": 0.02}))


# ----------------------------------------------------------------------------- vectorization

def _random_book(seed=5, n=40):
    rng = np.random.default_rng(seed)
    kind = np.where(rng.random(n) < 0.2, "equity", "option")
    opt = kind == "option"
    und = rng.choice(["U1", "U2", "U3"], n)
    right = np.where(opt, np.where(rng.random(n) < 0.5, "call", "put"), "")
    K = np.where(opt, 100.0 * np.exp(rng.uniform(-0.3, 0.3, n)), np.nan)
    T = np.where(opt, rng.uniform(0.02, 2.0, n), np.nan)
    beta = np.where(rng.random(n) < 0.25, np.nan, rng.uniform(0.5, 1.5, n))
    pid = [f"R{i:02d}" for i in range(n)]
    book = Book.from_arrays(position_id=pid, instrument_id=pid, underlying_id=und,
                            quantity=rng.integers(-20, 21, n).astype(float), as_of=T_FRI,
                            kind=kind, right=right, strike=K, expiry=T,
                            structure_id=rng.choice(["S1", "S2"], n), beta_u=beta,
                            beta_source=np.where(np.isnan(beta), None, "test beta"),
                            beta_measure=np.where(und == "U3", "P-forecast:garch", "P"))
    snap = MarketSnapshot(T_FRI, {"U1": 95.0, "U2": 100.0, "U3": 112.0}, 0.03,
                          div_yield={"U1": 0.0, "U2": 0.01, "U3": 0.02},
                          implied_vol=dict(zip(pid, rng.uniform(0.1, 0.5, n).tolist())))
    return book, snap


def test_scalar_loop_equals_vector_call():
    book, snap = _random_book()
    vec = translate(book, snap)
    assert np.isnan(vec.beta_opt).any() and (vec.measure == "traded").any()   # both cases occur
    for i in range(book.n):
        one = translate(book.select([i]), snap)
        for f in FLOAT_FIELDS:
            v, o = getattr(vec, f)[i], getattr(one, f)
            if np.isnan(v):
                assert np.isnan(o).tolist() == [True], f"{f}[{i}]"
            else:
                assert_close(o, [v], rtol=1e-13, atol=1e-300, label=f"{f}[{i}]")
        assert one.omega_masked.tolist() == vec.omega_masked[i:i + 1].tolist()
        for f in LABEL_FIELDS + ("beta_source",):
            assert getattr(one, f).tolist() == getattr(vec, f)[i:i + 1].tolist(), f


def _perf_inputs(seed=1, n=100_000):
    """The contract §2 timing setup (500 underlyings, 5 funds, 2e4 structures)."""
    rng = np.random.default_rng(seed)
    cols = dict(
        position_id=np.array([f"P{i:06d}" for i in range(n)]),
        instrument_id=np.array([f"I{i:06d}" for i in range(n)]),
        underlying_id=np.array([f"U{i:03d}" for i in rng.integers(0, 500, n)]),
        fund_id=np.array([f"F{i}" for i in rng.integers(0, 5, n)]),
        structure_id=np.array([f"S{i:05d}" for i in rng.integers(0, 20_000, n)]),
        quantity=rng.integers(-50, 51, n).astype(float),
        right=np.where(rng.random(n) < 0.5, "call", "put"),
        beta_u=rng.uniform(0.5, 1.5, n), beta_source="perf beta",
    )
    # one spot per underlying (translate_priced refuses two spots for one underlying_id,
    # review R3-EXP-07)
    und_spot = rng.uniform(50.0, 150.0, 500)
    S = und_spot[np.char.lstrip(cols["underlying_id"], "U").astype(np.int64)]
    cols.update(strike=S * np.exp(rng.uniform(-0.3, 0.3, n)), expiry=rng.uniform(0.02, 2.0, n))
    return cols, S, rng.uniform(0.1, 0.5, n)


def test_translate_priced_1e5_positions_under_one_second():
    cols, S, sig = _perf_inputs()
    book = Book.from_arrays(as_of=T_FRI, **cols)
    bp = price_positions(book, S=S, tau=book.expiry, r=0.03, sigma=sig, q=0.01, greeks=True)
    best = np.inf
    for _ in range(3):
        t0 = time.perf_counter()
        tr = translate_priced(book, bp, spot=S)
        best = min(best, time.perf_counter() - t0)
    t0 = time.perf_counter()
    tot = tr.totals(by=("fund_id", "underlying_id"))
    t_tot = time.perf_counter() - t0
    print(f"\n[perf] translate_priced 1e5 best of 3: {best:.3f} s; totals by (fund, underlying):"
          f" {t_tot:.3f} s")
    assert tr.delta_notional.shape == (100_000,)
    assert tot["labels"].shape[1] == 2
    assert best < 1.0, f"translate_priced on 1e5 positions took {best:.3f} s (target < 1 s)"


def test_report_translate_end_to_end_1e5():
    cols, _, sig = _perf_inputs(seed=2)
    und = np.unique(cols["underlying_id"])
    rng = np.random.default_rng(4)
    spot = dict(zip(und.tolist(), rng.uniform(50.0, 150.0, und.size).tolist()))
    book = Book.from_arrays(as_of=T_FRI, **cols)
    snap = MarketSnapshot(T_FRI, spot, 0.03, div_yield={u: 0.01 for u in spot},
                          implied_vol=dict(zip(cols["instrument_id"].tolist(), sig.tolist())))
    t0 = time.perf_counter()
    tr = translate(book, snap)
    dt = time.perf_counter() - t0
    print(f"\n[perf] translate() end to end on 1e5 European BS positions: {dt:.3f} s")
    assert tr.diagnostics["n_engine_error"] == 0 and np.isfinite(tr.delta_notional).all()


# ----------------------------------------------------------------------------- labels

def test_labels_units_types_and_immutability():
    tr = translate(_with_beta(fx.book_a(), BETA), fx.snapshot_a())
    names = {f.name for f in dataclasses.fields(Translation)}
    assert names == set(FIELDS) | {"units", "diagnostics"}
    assert set(tr.units) == set(FIELDS)
    for f in FIELDS:
        assert isinstance(tr.units[f], str) and tr.units[f], f
        a = getattr(tr, f)
        assert isinstance(a, np.ndarray) and a.shape == (3,) and not a.flags.writeable, f
    for f in FLOAT_FIELDS:
        assert getattr(tr, f).dtype == np.float64, f
    for f in LABEL_FIELDS:
        assert getattr(tr, f).dtype.kind == "U", f
    assert tr.omega_masked.dtype == bool and tr.beta_source.dtype == object
    for f in ("delta_notional", "omega", "gamma_pnl_1pct", "cash_gamma_1pct",
              "vega_per_vol_point", "theta_per_day"):
        assert "pricing measure" in tr.units[f], f
    for f in ("beta_opt", "beta_adjusted_notional"):
        assert "beta_measure" in tr.units[f] and "P" in tr.units[f], f
    for lab in set(tr.measure.tolist()):
        assert validate_measure(lab) == lab and not lab.startswith("P")
    assert set(tr.beta_measure.tolist()) == {"P"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        tr.measure = np.array(["Q"] * 3)
    with pytest.raises(TypeError):
        tr.units["omega"] = "x"
    with pytest.raises(ValueError):
        dataclasses.replace(tr, measure=np.array(["Q", "bogus", "traded"]))
    with pytest.raises(ValueError):
        dataclasses.replace(tr, beta_measure=np.array(["P", "Q", "P"]))


def test_one_position_book_returns_arrays():
    book = fx.book_a().select([0])
    tr = translate(book, fx.snapshot_a())
    for f in FIELDS:
        assert getattr(tr, f).shape == (1,), f


# ----------------------------------------------------------------------------- totals

def test_totals_book_a_and_fund_b_goldens():
    tot = translate(fx.book_a(), fx.snapshot_a()).totals()
    assert tot["by"] == ("underlying_id",) and tot["labels"].tolist() == [["A"]]
    net, gross = tot["pricing"]["net"], tot["pricing"]["gross"]
    assert_close(net["delta_notional"], [101653.42477936874], rtol=1e-12)
    assert_close(net["gamma_pnl_1pct"], [8.157333056358574], rtol=1e-12)
    assert_close(gross["gamma_pnl_1pct"], [19.338461355605816], rtol=1e-12)
    assert_close(net["cash_gamma_1pct"], [1631.4666112717146], rtol=1e-12)
    assert_close(net["vega_per_vol_point"], [151.96553282792428], rtol=1e-12)
    assert_close(gross["vega_per_vol_point"], [397.95035541136366], rtol=1e-12)
    assert_close(net["theta_per_day"], [-12.903974737822455], rtol=1e-12)
    assert tot["pricing"]["measures"].tolist() == [("Q", "traded")]
    assert tot["n_positions"].tolist() == [3]
    fund = translate(fx.fund_b(), fx.snapshot_fund_b()).totals(by=("fund_id",))
    fn = fund["pricing"]["net"]
    assert_close(fn["delta_notional"], [134444.83104725348], rtol=1e-12)
    assert_close(fn["gamma_pnl_1pct"], [20.596449933225784], rtol=1e-12)
    assert_close(fn["vega_per_vol_point"], [307.4544937887644], rtol=1e-12)
    assert_close(fn["theta_per_day"], [-38.31883113006907], rtol=1e-12)


def test_totals_structure_keys_and_gross():
    tr = translate(_with_beta(fx.fund_b(), BETA), fx.snapshot_fund_b())
    by_u = tr.totals(by=("underlying_id",))
    assert by_u["labels"].tolist() == [["A"], ["B"]] and by_u["n_positions"].tolist() == [3, 1]
    dn = tr.delta_notional
    assert_close(by_u["pricing"]["net"]["delta_notional"],
                 [math.fsum(dn[:3].tolist()), dn[3]], rtol=1e-13)
    assert_close(by_u["pricing"]["gross"]["theta_per_day"],
                 [math.fsum(np.abs(tr.theta_per_day[:3]).tolist()), abs(tr.theta_per_day[3])],
                 rtol=1e-13)
    book = tr.totals(by=())
    assert book["labels"].shape == (1, 0) and book["n_positions"].tolist() == [4]
    assert_close(book["beta"]["net"]["beta_adjusted_notional"],
                 [math.fsum(tr.beta_adjusted_notional.tolist())], rtol=1e-13)
    assert book["beta"]["measure"].tolist() == ["P"]
    pos = tr.totals(by="position_id")
    assert pos["labels"][:, 0].tolist() == sorted(tr.position_id.tolist())
    two = tr.totals(by=("fund_id", "structure_id"))
    assert two["labels"].tolist() == [["F1", "<unstructured>"], ["F1", "S-A"], ["F1", "S-B"]]
    # Q (pricing) and P (beta) fields live in separate dicts
    assert "beta_adjusted_notional" not in by_u["pricing"]["net"]
    assert set(by_u["beta"]["net"]) == {"beta_adjusted_notional"}
    assert "omega" not in by_u["pricing"]["net"] and "beta_opt" not in by_u["beta"]["net"]
    for k in ("labels", "n_positions", "pricing", "beta", "units", "by"):
        assert k in by_u
    with pytest.raises(ValueError, match="by"):
        tr.totals(by=("strike",))


def test_totals_mixed_p_labels_raise():
    book = fx.fund_b()
    beta_m = np.where(book.underlying_id == "B", "P-forecast:garch", "P")
    cols = book.columns()
    cols.update(beta_u=np.full(4, 1.1), beta_source=np.array(["src"] * 4, dtype=object),
                beta_measure=beta_m)
    tr = translate(Book(**cols), fx.snapshot_fund_b())
    ok = tr.totals(by=("underlying_id",))
    assert ok["beta"]["measure"].tolist() == ["P", "P-forecast:garch"]
    with pytest.raises(ValueError, match="P-forecast:garch"):
        tr.totals(by=("fund_id",))


def test_totals_vol_basis_rule():
    """L11: a vega total across differing vol bases raises; separate keys make it legal."""
    book = _book([("BS", "option", "call", 100.0, 0.5, 1.0, "european"),
                  ("MJ", "option", "call", 95.0, 0.4, 2.0, "european"),
                  ("EQ", "equity", "", np.nan, np.nan, 40.0, "")])
    pol = PricingPolicy(by_position={"MJ": fx.merton_spec()})
    tr = translate(book, _snap({"U": 100.0}, {"I-BS": 0.2}, q={"U": 0.01}), policy=pol)
    with pytest.raises(ValueError, match="model:merton:sigma") as exc:
        tr.totals(by=("underlying_id",))
    assert "bs_iv" in str(exc.value)
    sep = tr.totals(by=("underlying_id", "vol_basis"))
    assert sep["labels"].tolist() == [["U", ""], ["U", "bs_iv"], ["U", "model:merton:sigma"]]
    eq_bs = translate(fx.book_a(), fx.snapshot_a()).totals()            # equity is exempt
    assert np.isfinite(eq_bs["pricing"]["net"]["vega_per_vol_point"]).all()


def test_totals_missing_propagates_with_counts():
    book = _book([("c", "option", "call", 100.0, 0.5, 2.0, "european"),
                  ("e", "equity", "", np.nan, np.nan, 50.0, "")], und="Z")
    book2 = _book([("d", "option", "call", 100.0, 0.5, 1.0, "european")], und="Y")
    cols = {k: np.concatenate([book.columns()[k], book2.columns()[k]]) for k in book.columns()}
    both = Book(**cols)
    snap = _snap({"Z": 0.0, "Y": 100.0}, {"I-c": 0.2, "I-d": 0.2})
    tot = translate(both, snap).totals(by=("underlying_id",))
    assert tot["labels"].tolist() == [["Y"], ["Z"]]
    assert np.isfinite(tot["pricing"]["net"]["gamma_pnl_1pct"][0])
    assert np.isnan(tot["pricing"]["net"]["gamma_pnl_1pct"][1])
    assert tot["pricing"]["n_missing"]["gamma_pnl_1pct"].tolist() == [0, 2]
    assert_close(tot["pricing"]["net"]["delta_notional"][1], 0.0, atol=1e-300)
