"""Input policy and frozen signatures of ``dlab.greeks.regimes`` (Phase 8 contract §8.2 GR-G12, §0.1 R1, §0.2 D-inf).

* R1 for the flip kernels ``flip_ratio``, ``flip_tau``, ``sigma_sigma_from_d``: all-0-d input gives a Python
  float; any ndim >= 1 input gives an array of the broadcast shape ((1,) stays (1,)).
* D-inf: +/-inf raises ValueError naming the argument; NaN propagates per cell in the kernels; bools are refused.
* Unknown ``basis`` raises naming ``basis``; non-positive ``dt`` / ``sigma_sigma`` / ``S`` raise.
* Signatures: ``regime_map`` / ``regime_timeline`` exactly as contract §8.1 (deviation (18): no T slot, the
  frozen relative order (S, K, r, sigma, q, right) kept); the frozen Phase 6 surface signatures are unchanged.

Sources: Phase 8 contract §0.1, §0.2, §8.1, §8.2 GR-G12.
"""
from __future__ import annotations

import inspect
import math

import numpy as np
import pytest

from dlab.core.daycount import SESSIONS_PER_YEAR
from dlab.greeks import regimes as R
from dlab.greeks import surfaces as SF
from dlab.greeks.units import ConventionSet
from dlab.tests._helpers import assert_close

DT = 1.0 / float(SESSIONS_PER_YEAR)
KW = dict(sigma_sigma=0.3, dt=DT)


# --------------------------------------------------------------------------------------------- R1
def test_r1_scalar_in_float_out():
    assert type(R.flip_ratio(0.01, 5.0, 100.0, 0.2, **KW)) is float
    assert type(R.flip_tau(0.2, **KW)) is float
    assert type(R.sigma_sigma_from_d(2.0)) is float
    assert type(R.flip_ratio(np.float64(0.01), np.float64(5.0), 100, 0.2, sigma_sigma=np.float64(0.3),
                             dt=DT)) is float


def test_r1_one_element_stays_array():
    for out in (R.flip_ratio([0.01], 5.0, 100.0, 0.2, **KW), R.flip_tau([0.2], **KW),
                R.sigma_sigma_from_d([2.0]), R.flip_tau(0.2, sigma_sigma=[0.3], dt=DT)):
        assert isinstance(out, np.ndarray) and out.shape == (1,)


def test_r1_broadcast_shape():
    out = R.flip_ratio(np.full((3, 1), 0.01), np.full((1, 4), 5.0), 100.0, 0.2, **KW)
    assert out.shape == (3, 4)
    assert R.flip_tau(np.array([0.1, 0.2]), sigma_sigma=np.array([[0.3], [0.4], [0.5]]), dt=DT).shape == (3, 2)
    assert R.sigma_sigma_from_d(np.ones((2, 2))).shape == (2, 2)


def test_nan_propagates_per_cell():
    out = R.flip_ratio([0.01, np.nan, 0.01], [5.0, 5.0, np.nan], 100.0, 0.2, **KW)
    assert np.isfinite(out[0]) and np.isnan(out[1]) and np.isnan(out[2])
    assert math.isnan(R.flip_tau(np.nan, **KW))
    assert np.isnan(R.sigma_sigma_from_d([np.nan, 1.0])[0])
    assert np.isnan(R.flip_ratio(0.01, 5.0, [np.nan, 100.0], 0.2, **KW)[0])


# --------------------------------------------------------------------------------------------- D-inf, bools
@pytest.mark.parametrize("arg", ["gamma", "vega", "S", "sigma", "sigma_sigma"])
def test_flip_ratio_inf_raises_naming_argument(arg):
    kw = dict(gamma=0.01, vega=5.0, S=100.0, sigma=0.2, sigma_sigma=0.3, dt=DT)
    kw[arg] = np.inf
    with pytest.raises(ValueError, match=arg):
        R.flip_ratio(**kw)


@pytest.mark.parametrize("arg", ["gamma", "vega", "S", "sigma", "sigma_sigma", "dt"])
def test_flip_ratio_bools_refused(arg):
    kw = dict(gamma=0.01, vega=5.0, S=100.0, sigma=0.2, sigma_sigma=0.3, dt=DT)
    kw[arg] = True
    with pytest.raises(ValueError, match=arg):
        R.flip_ratio(**kw)


@pytest.mark.parametrize("bad", [0.0, -DT, np.nan, np.inf, [DT, DT]])
def test_dt_must_be_positive_finite_scalar(bad):
    with pytest.raises(ValueError, match="dt"):
        R.flip_tau(0.2, sigma_sigma=0.3, dt=bad)


@pytest.mark.parametrize("bad", [0.0, -0.1])
def test_sigma_sigma_must_be_positive(bad):
    with pytest.raises(ValueError, match="sigma_sigma"):
        R.flip_ratio(0.01, 5.0, 100.0, 0.2, sigma_sigma=bad, dt=DT)
    with pytest.raises(ValueError, match="sigma_sigma"):
        R.flip_tau(0.2, sigma_sigma=[0.3, bad], dt=DT)


def test_spot_and_sigma_domain():
    with pytest.raises(ValueError, match="S"):
        R.flip_ratio(0.01, 5.0, 0.0, 0.2, **KW)
    with pytest.raises(ValueError, match="sigma"):
        R.flip_ratio(0.01, 5.0, 100.0, -0.2, **KW)
    with pytest.raises(ValueError, match="sigma"):
        R.flip_tau(-0.2, **KW)


def test_sigma_sigma_from_d_policy():
    with pytest.raises(ValueError, match="d"):
        R.sigma_sigma_from_d(np.inf)
    with pytest.raises(ValueError, match="d"):
        R.sigma_sigma_from_d(True)
    with pytest.raises(ValueError, match="d"):
        R.sigma_sigma_from_d(-1.0)
    with pytest.raises(ValueError, match="sessions_per_year"):
        R.sigma_sigma_from_d(1.0, sessions_per_year=0.0)
    with pytest.raises(ValueError, match="conventions"):
        R.sigma_sigma_from_d(1.0, conventions="0.01")


@pytest.mark.parametrize("bad", ["mean", "sd", None, 1])
def test_unknown_basis_raises(bad):
    with pytest.raises(ValueError, match="basis"):
        R.flip_ratio(0.01, 5.0, 100.0, 0.2, basis=bad, **KW)
    with pytest.raises(ValueError, match="basis"):
        R.flip_tau(0.2, basis=bad, **KW)
    with pytest.raises(ValueError, match="basis"):
        R.regime_map([7400.0, 7500.0], 7500.0, 0.0, 0.18, sessions_grid=[1.0, 2.0], d=2.25, basis=bad)


# --------------------------------------------------------------------------------------------- regime_map
GOOD_MAP = dict(S_grid=[7400.0, 7500.0], K=7500.0, r=0.0, sigma=0.18, sessions_grid=[1.0, 2.0], d=2.25)


@pytest.mark.parametrize("arg,bad", [
    ("S_grid", [7500.0, 7400.0]), ("S_grid", [0.0, 7400.0]), ("S_grid", [7400.0, np.inf]), ("S_grid", 7400.0),
    ("K", 0.0), ("K", np.inf), ("K", True), ("r", np.inf), ("r", np.nan), ("sigma", 0.0), ("sigma", np.inf),
    ("sessions_grid", [0.0, 1.0]), ("sessions_grid", [2.0, 1.0]), ("sessions_grid", [1.0, np.nan]),
    ("d", 0.0), ("d", np.inf), ("d", True), ("d", [1.0, 2.0]),
])
def test_regime_map_refuses(arg, bad):
    kw = dict(GOOD_MAP)
    kw[arg] = bad
    with pytest.raises(ValueError, match=arg):
        R.regime_map(**kw)


@pytest.mark.parametrize("arg,bad", [("q", np.inf), ("right", "straddle"), ("quantity", np.inf),
                                     ("quantity", True), ("multiplier", 0.0), ("sessions_per_year", -1.0)])
def test_regime_map_refuses_keywords(arg, bad):
    kw = dict(GOOD_MAP)
    kw[arg] = bad
    with pytest.raises(ValueError, match=arg):
        R.regime_map(**kw)


# --------------------------------------------------------------------------------------------- regime_timeline
GOOD_TL = dict(S=7500.0, K=7500.0, r=0.0, sigma=0.18, sessions=np.geomspace(1.0, 60.0, 20))


@pytest.mark.parametrize("arg,bad", [
    ("S", 0.0), ("S", np.inf), ("S", [7500.0]), ("K", -1.0), ("sigma", 0.0), ("r", np.nan),
    ("sessions", [1.0]), ("sessions", [2.0, 1.0]), ("sessions", [0.0, 1.0]),
    ("floor_sessions", 0.0), ("floor_sessions", 100.0), ("floor_sessions", np.inf), ("floor_sessions", True),
    ("band", 0.0), ("band", 1.0), ("band", True), ("band", [7500.0]), ("band", "5%"),
    ("quantity", 0.0), ("quantity", np.inf), ("multiplier", -1.0), ("conventions", None), ("right", "c"),
])
def test_regime_timeline_refuses(arg, bad):
    kw = dict(GOOD_TL)
    kw[arg] = bad
    with pytest.raises(ValueError, match=arg):
        R.regime_timeline(**kw)


def test_regime_timeline_band_as_spot_grid():
    spots = np.linspace(7300.0, 7700.0, 41)
    t = R.regime_timeline(**GOOD_TL, band=spots)
    assert t.mode == "band_max"
    assert_close(t.band_spots, spots, rtol=1e-15)


# --------------------------------------------------------------------------------------------- signatures
def _sig(f):
    return [(p.name, p.kind, p.default) for p in inspect.signature(f).parameters.values()]


P = inspect.Parameter


def test_regime_map_signature_frozen():
    names = [n for n, _, _ in _sig(R.regime_map)]
    assert names == ["S_grid", "K", "r", "sigma", "q", "right", "sessions_grid", "d", "quantity", "multiplier",
                     "basis", "sessions_per_year"]
    sig = inspect.signature(R.regime_map).parameters
    assert [sig[n].kind for n in names[:6]] == [P.POSITIONAL_OR_KEYWORD] * 6
    assert all(sig[n].kind == P.KEYWORD_ONLY for n in names[6:])
    assert sig["sessions_grid"].default is P.empty and sig["d"].default is P.empty
    assert sig["right"].default == "call" and sig["basis"].default == "mean_vs_sd"
    assert_close([sig["q"].default, sig["quantity"].default, sig["multiplier"].default,
                  sig["sessions_per_year"].default], [0.0, 1.0, 1.0, SESSIONS_PER_YEAR], rtol=1e-15, atol=1e-300)


def test_regime_timeline_signature_frozen():
    names = [n for n, _, _ in _sig(R.regime_timeline)]
    assert names == ["S", "K", "r", "sigma", "q", "right", "sessions", "floor_sessions", "band", "quantity",
                     "multiplier", "conventions"]
    sig = inspect.signature(R.regime_timeline).parameters
    assert [sig[n].kind for n in names[:6]] == [P.POSITIONAL_OR_KEYWORD] * 6
    assert all(sig[n].kind == P.KEYWORD_ONLY for n in names[6:])
    assert sig["sessions"].default is P.empty and sig["band"].default is None
    assert_close(sig["floor_sessions"].default, 1.0, rtol=1e-15)
    assert isinstance(sig["conventions"].default, ConventionSet)


def test_kernel_signatures_frozen():
    assert [n for n, _, _ in _sig(R.flip_ratio)] == ["gamma", "vega", "S", "sigma", "sigma_sigma", "dt", "basis"]
    assert [n for n, _, _ in _sig(R.flip_tau)] == ["sigma", "sigma_sigma", "dt", "basis"]
    assert [n for n, _, _ in _sig(R.sigma_sigma_from_d)] == ["d", "sessions_per_year", "conventions"]


def test_phase6_surface_signatures_unchanged():
    assert [n for n, _, _ in _sig(SF.option_surface)] == [
        "S_grid", "K", "T", "r", "sigma", "q", "right", "y_axis", "y_grid", "quantity", "multiplier", "fields",
        "kind", "conventions", "tau_min_minutes", "sessions_per_year"]
    assert [n for n, _, _ in _sig(SF.book_surface)] == [
        "book", "snapshot", "spot_grid", "y_axis", "y_grid", "fields", "kind", "conventions", "policy",
        "tau_min_minutes", "allow_large_vol_shocks", "seed", "sessions_per_year"]
    assert [n for n, _, _ in _sig(SF.structure_surface)] == [
        "structure", "pricer", "as_of", "spot_grid", "y_axis", "y_grid", "fields", "kind", "conventions",
        "tau_min_minutes", "sessions_per_year"]
