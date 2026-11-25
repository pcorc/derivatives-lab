"""Plot-data tests for ``dlab.viz.varswaps`` (Phase 5 contract §10; catalog VS.C16).

Pure numpy; always runs (the numpy-1.26 venv has no matplotlib and runs these too).

Wave 1 (builder B9, part A) covers Figure 1 (``vs_payoff_data``): the variance-swap expiry payoff
N_var(σ_R² − K²) against its vega-notional tangent N_vega(σ_R − K) and the convexity gap
N_var(σ_R − K)² over realized vol (contract units, vol pts; K 20, N_vega 100,000, chosen).
Asserted: the §4.6 table values at σ_R 10/15/20/25/35 and the notional 2,500 (G05) against the
oracle, payoff ≥ tangent with equality only at K (long; reversed for a short), the identity
payoff − tangent = gap, wiring to ``dlab.varswaps.notional`` (the kernels it wraps), the caption,
labels (single label "Q-model-free": a contractual expiry payoff profile, as the P4 structures
payoff, conventions §4), units, immutability, input validation and the import rule.

Part B (gate G9) covers Figures 2-4:
- F2 ``vs_strip_weights_data`` (G31, ERRATA VS-11): ATM ΓS² 140.6952 / 281.3904 / 562.7809 at
  S = K = 50 / 100 / 200 (rtol 1e-8, ∝ K); the aggregate ∫ΓS²/K² dK = e^{−rT} by quadrature
  (rtol 1e-10) and as the strike-grid sum on arange(10, 1000, .5) (rtol 1e-12), at r 0 and at
  r .05, q .02; ΔK, weights, contributions and σ²_MF vs the oracle CBOE strip; mixed labels.
- F3 ``vs_gamma_pnl_data`` (reduced: 2,000 paths, n 52): the E[acc] lines equal
  ``expected_accumulator`` (wiring, rtol 1e-12) and the oracle (G28 at the default n 252, rtol
  1e-10); the accumulator mean is unbiased (Bonferroni bands); the caption says "chosen" and
  names μ, r, q; R3 replay.
- F4 ``vs_replication_error_data``: the exact rms line equals G30 (rtol 1e-6; 1e-9 vs the oracle
  function); the strip error equals G13 (rtol 1e-8) with slope 2 ± 0.15; MC slopes 1 ± 0.1 and
  0.5 ± 0.05; wiring to ``log_contract_replication``; mixed labels.

Goldens come from ``dlab.tests._p5_oracle`` (contract math section B, the hedging and strip
sections, and the Appendix A constants "G05,G10", G13, G17, G28, G30, G31); never from the
library code the module under test calls (the wiring tests compare against it explicitly and are
labelled as such).

Sources: Phase 5 interface contract §10 (VS F1-F4 rows), §4.2, §4.6, §5.2, §0.5, §12.4;
SPEC_variance_swaps §4 Figures 1-4, §3.2-§3.5; specs/COMPONENT_CATALOG.md VS.C16; ERRATA VS-03,
VS-07, VS-11, VS-14, VS-15, HP-20; verified spec claims VS1, VS2 (ERRATA VS "claims verified
correct").
"""
from __future__ import annotations

import ast
import dataclasses
import math
import pathlib
import subprocess
import sys
import textwrap
from types import MappingProxyType

import numpy as np
import pytest

import dlab.viz.varswaps as VV
from dlab.core.result import validate_measure
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, loglog_slope

MODULE_PATH = pathlib.Path(VV.__file__).resolve()
SRC_ROOT = MODULE_PATH.parents[2]
G05 = O.GOLDENS["G05,G10"].values
K_VOL, N_VEGA = 20.0, 100_000.0


@pytest.fixture(scope="module")
def f1():
    return VV.vs_payoff_data()


def _is_numeric(v) -> bool:
    if isinstance(v, (bool, int, float, np.number)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "biuf"
    if isinstance(v, (MappingProxyType, dict)):
        return any(_is_numeric(x) for x in v.values())
    return False


def _check_labels_units_frozen(obj) -> None:
    params = type(obj).__dataclass_params__
    assert params.frozen and not params.eq, "plot data must be frozen with eq=False (§0.5)"
    assert all(f.kw_only for f in dataclasses.fields(obj))
    assert not hasattr(obj, "measures"), "a single-label object carries measure only"
    validate_measure(obj.measure)
    assert isinstance(obj.units, MappingProxyType)
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if f.name not in ("units", "diagnostics") and _is_numeric(v):
            assert f.name in obj.units, f"no units entry for numeric field {f.name!r}"
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f"{f.name} must be read-only"
        if isinstance(v, dict):
            raise AssertionError(f"{f.name} must be a read-only mapping, got dict")
        if isinstance(v, (float, np.floating)):
            assert type(v) is float, f"{f.name} must be a Python float"
    assert isinstance(obj.diagnostics, MappingProxyType)
    assert isinstance(obj.caption, str) and obj.caption
    with pytest.raises(dataclasses.FrozenInstanceError):
        obj.caption = "x"


# --------------------------------------------------------------------------------------------- #
# Figure 1: payoff convexity
# --------------------------------------------------------------------------------------------- #
def test_figure1_table_values_match_the_goldens():
    """G05 / §4.6: payoff / tangent / gap at σ_R 10, 15, 20, 25, 35 vol pts (K 20, N_vega 100,000)."""
    grid = np.array(sorted(G05["payoff_tangent_gap"]))
    d = VV.vs_payoff_data(vol_grid=grid)
    gold = np.array([G05["payoff_tangent_gap"][s] for s in grid])
    assert_close(d.payoff, gold[:, 0], rtol=1e-12, atol=1e-9)
    assert_close(d.tangent, gold[:, 1], rtol=1e-12, atol=1e-9)
    assert_close(d.gap, gold[:, 2], rtol=1e-12, atol=1e-9)
    n_var = O.notional_variance(N_VEGA, K_VOL)
    assert_close(d.notional_variance, G05["notional_variance"], rtol=1e-12)
    assert_close(d.notional_variance, n_var, rtol=1e-15)
    assert_close(d.payoff, np.array([O.swap_payoff(n_var, s, K_VOL) for s in grid]), rtol=1e-12, atol=1e-9)
    assert_close(d.tangent, np.array([O.swap_tangent(N_VEGA, s, K_VOL) for s in grid]), rtol=1e-12, atol=1e-9)


def test_figure1_default_grid_and_shape(f1):
    """σ_R ∈ [0, 2.5K] with K on the grid; payoff ≥ tangent, gap ≥ 0, equality only at K (VS2)."""
    g = f1.vol_grid
    assert g[0] == 0.0 and g[-1] == pytest.approx(2.5 * K_VOL, rel=1e-15)
    assert g.ndim == 1 and g.size >= 501 and np.all(np.diff(g) > 0.0)
    at_k = np.flatnonzero(g == K_VOL)
    assert at_k.size == 1, "the default grid contains the strike exactly"
    off = np.ones(g.size, dtype=bool)
    off[at_k] = False
    assert np.all(f1.gap[off] > 0.0) and abs(f1.gap[at_k[0]]) <= 1e-9 * N_VEGA
    assert np.all(f1.payoff[off] > f1.tangent[off])
    assert_close(f1.payoff[at_k], f1.tangent[at_k], atol=1e-9 * N_VEGA)
    assert_close(f1.payoff - f1.tangent, f1.gap, rtol=1e-12, atol=1e-9 * N_VEGA)
    n_var = O.notional_variance(N_VEGA, K_VOL)
    assert_close(f1.payoff, n_var * (g * g - K_VOL**2), rtol=1e-12, atol=1e-9 * N_VEGA)
    assert_close(f1.tangent, N_VEGA * (g - K_VOL), rtol=1e-12, atol=1e-9 * N_VEGA)
    assert_close(f1.gap, n_var * (g - K_VOL) ** 2, rtol=1e-12, atol=1e-9 * N_VEGA)


def test_figure1_short_side_reverses_the_gap():
    d = VV.vs_payoff_data(notional_vega=-50_000.0, vol_grid=[10.0, 20.0, 30.0])
    assert d.notional_variance < 0.0
    assert d.gap[0] < 0.0 and d.gap[2] < 0.0 and np.all(d.payoff[[0, 2]] < d.tangent[[0, 2]])
    assert "short" in d.caption


def test_wiring_vs_payoff_data_uses_the_notional_kernels(f1):
    """Wiring test (wrapper vs wrapped): every series equals ``dlab.varswaps.notional`` exactly."""
    from dlab.varswaps import notional as N
    n_var = N.vega_to_variance_notional(N_VEGA, K_VOL)
    kw = dict(strike_vol_pts=K_VOL, notional_variance=n_var)
    assert_close(f1.notional_variance, n_var, rtol=1e-15)
    assert_close(f1.payoff, N.payoff(f1.vol_grid, **kw), rtol=1e-15, atol=1e-300)
    assert_close(f1.tangent, N.tangent_payoff(f1.vol_grid, **kw), rtol=1e-15, atol=1e-300)
    assert_close(f1.gap, N.linearization_gap(f1.vol_grid, **kw), rtol=1e-15, atol=1e-300)


def test_figure1_caption_names_every_parameter(f1):
    c = f1.caption
    for s in ("Figure 1", "K 20 vol pts", "400 var pts", "N_vega 100,000", "N_var", "2,500",
              "chosen", "long", "tangent", "gap", "[0, 50]", "uncapped"):
        assert s in c, (s, c)


def test_figure1_labels_units_and_immutability(f1):
    _check_labels_units_frozen(f1)
    assert f1.measure == "Q-model-free"
    for name in ("strike_vol_pts", "strike_var_pts", "notional_vega", "notional_variance"):
        assert type(getattr(f1, name)) is float, name
    assert_close(f1.strike_var_pts, K_VOL**2, rtol=1e-15)
    assert "chosen" in f1.diagnostics["parameters"]
    assert set(f1.series_labels) >= {"payoff", "tangent", "gap"}


def test_figure1_is_deterministic(f1):
    d = VV.vs_payoff_data()
    assert_close(d.payoff, f1.payoff, rtol=1e-15, atol=1e-300)
    assert d.caption == f1.caption


@pytest.mark.parametrize("kwargs, name", [
    ({"strike_vol_pts": 0.0}, "strike_vol_pts"), ({"strike_vol_pts": -20.0}, "strike_vol_pts"),
    ({"strike_vol_pts": 0.2}, "strike_vol_pts"),            # transposed units (V8)
    ({"strike_vol_pts": math.nan}, "strike_vol_pts"), ({"strike_vol_pts": math.inf}, "strike_vol_pts"),
    ({"strike_vol_pts": [20.0, 25.0]}, "strike_vol_pts"), ({"strike_vol_pts": True}, "strike_vol_pts"),
    ({"notional_vega": 0.0}, "notional_vega"), ({"notional_vega": math.nan}, "notional_vega"),
    ({"notional_vega": math.inf}, "notional_vega"), ({"notional_vega": "1e5"}, "notional_vega"),
    ({"vol_grid": [-1.0, 10.0]}, "vol_grid"), ({"vol_grid": [10.0, 5.0]}, "vol_grid"),
    ({"vol_grid": [10.0, math.nan]}, "vol_grid"), ({"vol_grid": []}, "vol_grid"),
    ({"vol_grid": [[10.0, 20.0]]}, "vol_grid"), ({"vol_grid": [True, 20.0]}, "vol_grid"),
])
def test_figure1_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VV.vs_payoff_data(**kwargs)


# --------------------------------------------------------------------------------------------- #
# Part B. Figure 2: strip weights, per-strike and aggregate dollar gamma (G31, ERRATA VS-11)
# --------------------------------------------------------------------------------------------- #
G31 = O.GOLDENS["G31"].values
G13 = O.GOLDENS["G13"].values
G17 = O.GOLDENS["G17"].values
G28 = O.GOLDENS["G28"].values
G30 = O.GOLDENS["G30"].values
WIDE = np.arange(10.0, 1000.0, 0.5)


@pytest.fixture(scope="module")
def f2():
    return VV.vs_strip_weights_data()


@pytest.fixture(scope="module")
def f2_wide():
    """r = q = 0 and (r .05, q .02) on the contract's wide grid arange(10, 1000, .5)."""
    return {(0.0, 0.0): VV.vs_strip_weights_data(strikes=WIDE),
            (0.05, 0.02): VV.vs_strip_weights_data(r=0.05, q=0.02, strikes=WIDE)}


def _index(grid, x):
    i = int(np.argmin(np.abs(grid - x)))
    assert abs(grid[i] - x) <= 1e-12 * x, (x, grid[i])
    return i


def test_figure2_atm_dollar_gamma_matches_g31(f2):
    """G31: ATM ΓS² at S = K = 50 / 100 / 200 is 140.6952 / 281.3904 / 562.7809, ∝ K (VS-11)."""
    assert_close(f2.gamma_strikes, [50.0, 100.0, 200.0], rtol=1e-15)
    gold = [G31["atm_dollar_gamma"][k] for k in (50.0, 100.0, 200.0)]
    assert_close(f2.atm_dollar_gamma, gold, rtol=1e-8)
    assert_close(f2.atm_dollar_gamma / f2.gamma_strikes, gold[1] / 100.0, rtol=1e-12)
    # the profiles pass through the ATM points and equal the oracle Γ·S² everywhere
    for j, k in enumerate(f2.gamma_strikes):
        assert_close(f2.dollar_gamma[j, _index(f2.gamma_spots, k)], gold[j], rtol=1e-8)
        oracle = O.bs_gamma(f2.gamma_spots, k, 0.5, 0.0, 0.2, 0.0) * f2.gamma_spots**2
        assert_close(f2.dollar_gamma[j], oracle, rtol=1e-11, atol=1e-300)


@pytest.mark.parametrize("rq, key", [((0.0, 0.0), "aggregate_r0"), ((0.05, 0.02), "aggregate_r05_q02")])
def test_figure2_continuous_aggregate_is_exp_minus_rT(f2_wide, rq, key):
    """G31 / VS-11 clarification: ∫ΓS²/K² dK = e^{−rT} (1 at r 0; 0.9753099120 at r .05, q .02)
    at S 50 / 100 / 200, rtol 1e-10 (quadrature)."""
    d = f2_wide[rq]
    assert_close(d.aggregate_target, G31[key], rtol=1e-15)
    for S in (50.0, 100.0, 200.0):
        assert_close(d.aggregate_continuous[_index(d.aggregate_spots, S)], G31[key], rtol=1e-10)
    assert_close(d.aggregate_continuous, G31[key], rtol=1e-10)


@pytest.mark.parametrize("rq, key", [((0.0, 0.0), "aggregate_r0"), ((0.05, 0.02), "aggregate_r05_q02")])
def test_figure2_discrete_aggregate_on_the_wide_grid(f2_wide, rq, key):
    """Σ ΓS²/K² ΔK on arange(10, 1000, .5) (≥ 11 sd each side for S ∈ [50, 200]) equals e^{−rT}
    at S 50 / 100 / 200 to rtol 1e-12 (contract §10)."""
    d = f2_wide[rq]
    for S in (50.0, 100.0, 200.0):
        assert_close(d.aggregate_discrete[_index(d.aggregate_spots, S)], G31[key], rtol=1e-12)


def test_figure2_default_grid_truncation_is_visible_and_bounded(f2):
    """On the default [0.2S, 4S] grid the strike-grid sum misses at S = 2·S0 by wing truncation
    (≈ 3e-7, below 1e-6) while the quadrature stays at rounding level."""
    i = _index(f2.aggregate_spots, 200.0)
    miss = abs(f2.aggregate_discrete[i] - 1.0)
    assert 1e-8 < miss < 1e-6
    assert f2.aggregate_discrete[i] < 1.0                     # truncation removes mass
    assert_close(f2.aggregate_continuous, 1.0, rtol=1e-12)
    assert_close(f2.diagnostics["max_rel_deviation_discrete"],
                 np.max(np.abs(f2.aggregate_discrete - 1.0)), rtol=1e-12)


def test_figure2_default_grid(f2):
    K = f2.strikes
    assert K.size == 153
    assert_close(K, 2.5 * np.arange(8, 161), rtol=1e-15)
    assert_close(f2.gamma_spots[[0, -1]], [25.0, 400.0], rtol=1e-15)
    assert f2.gamma_spots.size == 121 and f2.aggregate_spots.size == 61
    assert_close(f2.aggregate_spots[[0, 30, 60]], [50.0, 100.0, 200.0], rtol=1e-15)
    assert np.all(np.diff(f2.gamma_spots) > 0.0) and np.all(np.diff(f2.aggregate_spots) > 0.0)


def test_figure2_weights_and_strip_match_the_oracle(f2):
    """ΔK (CBOE spacing), weights ΔK/K², the strip contributions and σ²_MF equal the oracle's CBOE
    strip on its own BS prices (``_p5_oracle.strip_parts``)."""
    S, T, r, q, sig = 100.0, 0.5, 0.0, 0.0, 0.2
    K = f2.strikes
    F, DF = S * math.exp((r - q) * T), math.exp(-r * T)
    parts = O.strip_parts(K, O.bs(S, K, T, r, sig, q, "call"), O.bs(S, K, T, r, sig, q, "put"), F,
                          T, DF=DF)
    assert_close(f2.dK, parts["dK"], rtol=1e-15)
    assert_close(f2.weight_density, 1.0 / K**2, rtol=1e-15)
    assert_close(f2.weights, parts["dK"] / K**2, rtol=1e-15)
    assert_close(f2.otm_price, parts["Q"], rtol=1e-10, atol=1e-15 * S)
    assert_close(f2.contributions, parts["contributions"], rtol=1e-10, atol=1e-18)
    assert_close(f2.strip_variance, parts["var"], rtol=1e-12)
    assert_close(f2.K0, parts["K0"], rtol=1e-15)
    assert_close(f2.F, F, rtol=1e-15)
    assert_close(f2.DF, DF, rtol=1e-15)
    assert_close(f2.sigma2, 0.04, rtol=1e-15)


def test_wiring_figure2_uses_mfiv_from_prices(f2):
    """Wiring test: ΔK, OTM prices, contributions and σ²_MF are exactly the MFIV result's."""
    from dlab import measures
    from dlab.greeks import bsm
    K = f2.strikes
    C = np.asarray(bsm.price(100.0, K, 0.5, 0.0, 0.2, 0.0, "call").price)
    P = np.asarray(bsm.price(100.0, K, 0.5, 0.0, 0.2, 0.0, "put").price)
    mf = measures.mfiv_from_prices(K, C, P, T=0.5, F=100.0, DF=1.0)
    assert_close(f2.dK, mf.dK, rtol=1e-15)
    assert_close(f2.contributions, mf.contributions, rtol=1e-15, atol=1e-300)
    assert_close(f2.strip_variance, mf.strip_variance, rtol=1e-15)
    assert f2.measures["strip_variance"] == mf.measures["strip_variance"]


def test_figure2_labels_units_and_immutability(f2):
    """Mixed object (§0.5): ``measures`` and no ``measure``; strip weights / prices / gamma "Q",
    the MFIV contributions and strip "Q-model-free"; every numeric field has units."""
    params = type(f2).__dataclass_params__
    assert params.frozen and not params.eq
    assert not hasattr(f2, "measure")
    assert isinstance(f2.measures, MappingProxyType)
    fields = {f.name for f in dataclasses.fields(f2)}
    for key, labels in f2.measures.items():
        assert key in fields and isinstance(labels, tuple) and labels
        for lab in labels:
            validate_measure(lab)
    for key in ("weight_density", "weights", "otm_price", "dollar_gamma", "atm_dollar_gamma",
                "aggregate_continuous", "aggregate_discrete", "aggregate_target"):
        assert f2.measures[key] == ("Q",), key
    assert f2.measures["contributions"] == ("Q-model-free",)
    assert f2.measures["strip_variance"] == ("Q-model-free",)
    for f in dataclasses.fields(f2):
        v = getattr(f2, f.name)
        if f.name not in ("units", "diagnostics", "measures") and _is_numeric(v):
            assert f.name in f2.units, f.name
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f.name
        if isinstance(v, (float, np.floating)):
            assert type(v) is float, f.name
    with pytest.raises(dataclasses.FrozenInstanceError):
        f2.caption = "x"


def test_figure2_caption_names_every_parameter(f2):
    c = f2.caption
    for s in ("Figure 2", "S 100", "T 0.5 y", "r 0", "q 0", "σ 0.2", "chosen", "VS-11",
              "e^(−rT)", "1/K²", "ΔK/K²", "153 strikes", "∝ K", "140.6952", "281.3904",
              "562.7809"):
        assert s in c, (s, c)


@pytest.mark.parametrize("kwargs, name", [
    ({"strikes": np.arange(110.0, 300.0, 1.0)}, "strikes"),      # does not bracket F (G19 grid)
    ({"strikes": [80.0, 90.0, 100.0, 110.0]}, "strikes"),       # < 5 strikes
    ({"strikes": [80.0, 90.0, 100.0, 95.0, 120.0]}, "strikes"),
    ({"strikes": [-1.0, 50.0, 100.0, 150.0, 200.0]}, "strikes"),
    ({"strikes": [50.0, 80.0, math.nan, 120.0, 150.0]}, "strikes"),
    ({"S": 0.0}, "S"), ({"S": math.inf}, "S"), ({"T": 0.0}, "T"), ({"sigma": 0.0}, "sigma"),
    ({"r": math.nan}, "r"), ({"q": "0"}, "q"),
])
def test_figure2_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VV.vs_strip_weights_data(**kwargs)


# --------------------------------------------------------------------------------------------- #
# Part B. Figure 3: delta-hedged gamma P&L with the exact E[accumulator] (G28)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def f3():
    """Reduced arguments (contract §10: n_paths 2000, n 52)."""
    return VV.vs_gamma_pnl_data(n_paths=2000, n_steps=52)


def test_figure3_expected_accumulator_lines_equal_the_oracle_and_the_library(f3):
    """The E[acc] lines equal ``varswaps.expected_accumulator`` (wiring, rtol 1e-12) and the
    oracle's exact closed form (rtol 1e-10 plus an absolute 1e-11: at σ_real = σ_I the per-step
    factor e^{σ²Δt} − 1 − σ²Δt ≈ 1.8e-8 and the oracle forms it with ``exp``, so its own rounding
    is ≈ 1e-8 relative there, 5e-13 absolute; the library uses ``expm1``); the continuous limits
    equal the oracle quad (1e-8)."""
    from dlab.varswaps.hedging_sim import expected_accumulator
    for i, s in enumerate(f3.sigma_reals):
        lib = expected_accumulator(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mu=0.0, sigma_real=float(s),
                                   n_steps=52).value
        assert_close(f3.expected_accumulator[i], lib, rtol=1e-12, atol=1e-15)
        ora = O.expected_accumulator(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mu=0.0,
                                     sigma_real=float(s), n_steps=52)
        assert_close(f3.expected_accumulator[i], ora, rtol=1e-10, atol=1e-11)
        cont = O.continuous_accumulator(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mu=0.0,
                                        sigma_real=float(s))
        assert_close(f3.continuous_accumulator[i], cont, rtol=1e-8, atol=1e-12)


def test_figure3_default_market_matches_g28():
    """At the default n_steps 252 the σ_real 0.25 and 0.15 lines are G28 cases 1 and 2
    (0.996305 / −0.995804); E[acc] does not depend on n_paths (2 paths suffice)."""
    d = VV.vs_gamma_pnl_data(sigma_reals=(0.25, 0.15), n_paths=2)
    assert_close(d.expected_accumulator, G28["discrete"][:2], rtol=1e-10)
    assert_close(d.continuous_accumulator, G28["continuous"][:2], rtol=1e-8)


def test_figure3_accumulator_mean_is_unbiased_for_e_acc(f3):
    """The ledger accumulator mean equals E[acc] within Bonferroni MC bands (3 cells); the P&L
    mean has the sign of σ_real² − σ_I² (variance-denominated)."""
    assert_mc_within(f3.accumulator_mean, f3.accumulator_stderr, f3.expected_accumulator,
                     n_tests=3, label="Figure 3 accumulator")
    assert f3.pnl_mean[0] < -0.5 and f3.pnl_mean[2] > 0.5


def test_figure3_pnl_mean_is_unbiased_for_the_exact_expected_pnl(f3):
    """Review R5-09: at μ = r = q = 0 the stock is a P-martingale, so the delta-hedge gains have
    mean zero at any rebalancing count and E[P&L] = E^P[(S_T − K)⁺] − C_BS(σ_I) =
    C_BS(σ_real) − C_BS(σ_I) exactly (oracle BS, r = 0, T 0.25; FV = PV at r 0). The P&L means
    agree within Bonferroni bands over the 3 cells, with no deterministic floor (the
    replaced hand-rolled band at σ_real = σ_I was 5·SE + 0.02, about 13 SE wide)."""
    truth = (O.bs(100.0, 100.0, 0.25, 0.0, f3.sigma_reals)
             - O.bs(100.0, 100.0, 0.25, 0.0, 0.2))
    assert_close(truth[1], 0.0, atol=1e-15)
    assert_mc_within(f3.pnl_mean, f3.pnl_stderr, truth, n_tests=3, label="Figure 3 P&L mean")


def test_figure3_histograms_cover_every_path(f3):
    edges = f3.bin_edges
    assert edges.size == 61 and np.all(np.diff(edges) > 0.0)
    assert f3.counts.shape == (3, 60) and f3.counts.dtype == np.int64
    assert np.all(f3.counts.sum(axis=1) == f3.n_paths)
    assert_close(edges[[0, -1]], [f3.pnl.min(), f3.pnl.max()], rtol=1e-15)
    for i in range(3):
        assert_close(np.histogram(f3.pnl[i], bins=edges)[0], f3.counts[i], atol=0.5)
        assert_close(f3.pnl_mean[i], np.mean(f3.pnl[i]), rtol=1e-12)
        assert_close(f3.pnl_sd[i], np.std(f3.pnl[i], ddof=1), rtol=1e-12)
    assert f3.diagnostics["n_nonfinite_pnl"] == 0


def test_figure3_caption_and_chosen_parameters(f3):
    c = f3.caption
    for s in ("Figure 3", "chosen", "μ 0", "r 0", "q 0", "σ_I 0.2", "52 times", "S0 100", "K 100",
              "T 0.25 y", "2,000 paths", "E[accumulator]", "VS-15"):
        assert s in c, (s, c)
    assert dict(f3.diagnostics["chosen"]) == {"mu": 0.0, "r": 0.0, "q": 0.0}
    assert f3.measure == "P" and f3.diagnostics["greeks_measure"] == "Q"
    assert "transaction_costs_zero" in f3.diagnostics["flags"]
    _check_labels_units_frozen(f3)
    assert type(f3.n_paths) is int and type(f3.n_steps) is int


def test_figure3_chosen_drift_and_financing_are_recorded():
    d = VV.vs_gamma_pnl_data(sigma_reals=(0.25,), mu=0.03, r=0.05, q=0.02, n_paths=2)
    assert dict(d.diagnostics["chosen"]) == {"mu": 0.03, "r": 0.05, "q": 0.02}
    assert "μ 0.03" in d.caption and "r 0.05" in d.caption and "q 0.02" in d.caption
    assert_close(d.expected_accumulator[0],
                 O.expected_accumulator(100.0, 100.0, 0.25, 0.05, 0.02, 0.2, mu=0.03,
                                        sigma_real=0.25, n_steps=252), rtol=1e-10)
    assert_close(d.expected_accumulator[0], G28["discrete"][4], rtol=1e-10)


def test_figure3_seed_replays_r3():
    a = VV.vs_gamma_pnl_data(sigma_reals=(0.25,), n_paths=50, n_steps=8, seed=None)
    s = a.diagnostics["seed"]
    assert a.diagnostics["seed_drawn"] is True and isinstance(s, int)
    b = VV.vs_gamma_pnl_data(sigma_reals=(0.25,), n_paths=50, n_steps=8, seed=s)
    assert_close(b.pnl, a.pnl, rtol=1e-15, atol=0.0)
    c = VV.vs_gamma_pnl_data(sigma_reals=(0.25,), n_paths=50, n_steps=8)
    assert c.diagnostics["seed"] == 0
    assert_close(VV.vs_gamma_pnl_data(sigma_reals=(0.25,), n_paths=50, n_steps=8).pnl, c.pnl,
                 rtol=1e-15, atol=0.0)


def test_wiring_figure3_streams_are_the_spawned_children():
    """Wiring test (review R5-01): σ_real i is driven by child i of ``make_rng(seed).spawn(k)``
    (the docstring, the caption's "independent streams" and ``diagnostics["streams"]``), so the
    rows are independent and a Bonferroni band over them is valid. Each row equals
    ``option_hedge_sim`` replayed on its own child (rtol 1e-15), and two equal σ_reals give
    different rows (no common random numbers)."""
    from dlab._util.rng import make_rng
    from dlab.varswaps.hedging_sim import option_hedge_sim
    sig = (0.15, 0.2, 0.2)
    d = VV.vs_gamma_pnl_data(sigma_reals=sig, n_paths=40, n_steps=6, seed=7)
    kids = make_rng(7)[0].spawn(len(sig))
    for i, s in enumerate(sig):
        res = option_hedge_sim(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mu=0.0, sigma_real=s, n_steps=6,
                               n_paths=40, right="call", N=1.0, cost_rate=0.0, discount="fv",
                               seed=kids[i])
        assert_close(d.pnl[i], res.ledger.pnl, rtol=1e-15, atol=0.0, label=f"row {i}")
    assert np.max(np.abs(d.pnl[1] - d.pnl[2])) > 1e-3, "equal σ_reals share one stream"
    assert "child i drives σ_real i" in d.diagnostics["streams"]


@pytest.mark.parametrize("kwargs, name", [
    ({"sigma_reals": (0.0, 0.2)}, "sigma_reals"), ({"sigma_reals": (math.nan,)}, "sigma_reals"),
    ({"sigma_reals": ()}, "sigma_reals"), ({"sigma_implied": 0.0}, "sigma_implied"),
    ({"mu": math.inf}, "mu"), ({"r": math.nan}, "r"), ({"q": None}, "q"),
    ({"n_paths": 1}, "n_paths"), ({"n_paths": 100.0}, "n_paths"), ({"n_paths": True}, "n_paths"),
    ({"n_steps": 0}, "n_steps"), ({"S0": -1.0}, "S0"), ({"K": 0.0}, "K"), ({"T": 0.0}, "T"),
    ({"seed": -1}, "seed"), ({"seed": 1.5}, "seed"),
])
def test_figure3_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VV.vs_gamma_pnl_data(**{"n_paths": 4, "n_steps": 2, **kwargs})


# --------------------------------------------------------------------------------------------- #
# Part B. Figure 4: replication error vs rebalancing (G30) and strip error vs ΔK (G13)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def f4_exact():
    """The full n grid (12 … 2520) with 2 paths: the exact lines and the strip do not depend on
    the path count."""
    return VV.vs_replication_error_data(n_paths=2)


@pytest.fixture(scope="module")
def f4_mc():
    return VV.vs_replication_error_data(n_grid=(12, 52, 252), dK_grid=(5.0, 2.5, 1.0),
                                        n_paths=2000)


def test_figure4_exact_rms_line_equals_g30(f4_exact):
    """Contract §10: the exact rms line equals the oracle (G30) to rtol 1e-6 (measured ≤ 1e-9:
    the oracle uses 120-node Gauss-Hermite with expm1, the module 96 nodes with a Taylor tail)."""
    ns = [int(n) for n in f4_exact.n_grid]
    assert ns == [12, 52, 252, 2520]
    assert_close(f4_exact.exact_rms_vs_rv, [G30["rms_vs_rv"][n] for n in ns], rtol=1e-6)
    assert_close(f4_exact.exact_rms_vs_sigma2, [G30["rms_vs_sigma2"][n] for n in ns], rtol=1e-6)
    for i, n in enumerate(ns):
        ora = O.log_contract_rms(0.2, 1.0, n)
        assert_close(f4_exact.exact_rms_vs_rv[i], ora["rms_vs_rv"], rtol=1e-9)
        assert_close(f4_exact.exact_rms_vs_sigma2[i], ora["rms_vs_sigma2"], rtol=1e-9)
    assert_close(f4_exact.exact_slope_rv, 1.0, atol=0.01)
    assert_close(f4_exact.exact_slope_sigma2, 0.5, atol=0.01)


def test_figure4_exact_rms_with_drift_matches_the_oracle():
    d = VV.vs_replication_error_data(n_grid=(12, 52), dK_grid=(5.0, 2.5), n_paths=2, mu=0.3)
    for i, n in enumerate((12, 52)):
        ora = O.log_contract_rms(0.2, 1.0, n, mu=0.3)
        assert_close(d.exact_rms_vs_rv[i], ora["rms_vs_rv"], rtol=1e-9)
        assert_close(d.exact_rms_vs_sigma2[i], ora["rms_vs_sigma2"], rtol=1e-9)


def test_figure4_strip_error_matches_g13_and_has_slope_two(f4_exact):
    """G13: σ²_MF − σ² on arange(50, 200, ΔK) (G11 market) is +8.533e-4 … +2.020e-6 (biased
    HIGH, ERRATA VS-03 / VS-14); slope 2 ± 0.15 (contract §10)."""
    assert_close(f4_exact.dK_grid, G13["dK"], rtol=1e-15)
    assert_close(f4_exact.strip_error, G13["strip_minus_sigma2"], rtol=1e-8)
    assert np.all(f4_exact.strip_error > 0.0)
    assert abs(f4_exact.strip_slope - 2.0) <= 0.15
    assert_close(f4_exact.strip_slope, loglog_slope(f4_exact.dK_grid, f4_exact.strip_error),
                 rtol=1e-12)
    assert_close(f4_exact.discretization_estimate[0], G17[(50.0, 200.0, 5.0)]["richardson"],
                 rtol=1e-8)
    assert_close(f4_exact.truncation_estimate[0], G17[(50.0, 200.0, 5.0)]["flat_edge"], rtol=1e-6)
    assert_close(f4_exact.strip_reference, f4_exact.strip_error[0] * (f4_exact.dK_grid / 5.0) ** 2,
                 rtol=1e-15)
    assert [int(n) for n in f4_exact.n_strikes] == [30, 60, 150, 300, 600]


def test_figure4_monte_carlo_rms_and_slopes(f4_mc):
    """MC rms (2,000 paths) within 15% of the exact line, slopes 1 ± 0.1 (vs RV) and 0.5 ± 0.05
    (vs σ²) (ERRATA VS-07)."""
    assert_close(f4_mc.rms_vs_rv, f4_mc.exact_rms_vs_rv, rtol=0.15)
    assert_close(f4_mc.rms_vs_sigma2, f4_mc.exact_rms_vs_sigma2, rtol=0.15)
    assert abs(f4_mc.rms_slope_rv - 1.0) <= 0.1
    assert abs(f4_mc.rms_slope_sigma2 - 0.5) <= 0.05


def test_wiring_figure4_rms_comes_from_log_contract_replication():
    """Wiring test: the MC rms equals ``log_contract_replication`` on ``simulate_paths`` driven by
    the documented stream (make_rng(seed).spawn(len(n_grid)))."""
    from dlab._util.rng import make_rng
    from dlab.models.paths import simulate_paths
    from dlab.varswaps.hedging_sim import log_contract_replication
    d = VV.vs_replication_error_data(n_grid=(12, 52), dK_grid=(5.0, 2.5), n_paths=200, seed=7)
    kids = make_rng(7)[0].spawn(2)
    for i, n in enumerate((12, 52)):
        p = simulate_paths(100.0, 1.0, n, 200, model="gbm", mu=0.0, sigma=0.2, seed=kids[i],
                           measure="P")
        lc = log_contract_replication(p, 1.0)
        assert_close(d.rms_vs_rv[i], lc.rms_vs_rv, rtol=1e-15)
        assert_close(d.rms_vs_sigma2[i], lc.rms_vs_sigma2, rtol=1e-15)


def test_figure4_labels_units_and_caption(f4_exact):
    d = f4_exact
    assert not hasattr(d, "measure")
    fields = {f.name for f in dataclasses.fields(d)}
    for key, labels in d.measures.items():
        assert key in fields
        for lab in labels:
            validate_measure(lab)
    for key in ("rms_vs_rv", "rms_vs_sigma2", "exact_rms_vs_rv", "exact_rms_vs_sigma2"):
        assert d.measures[key] == ("P",), key
    assert d.measures["strip_error"] == ("Q-model-free",)
    assert d.measures["truncation_estimate"] == ("Q-model:bs_flat_edge",)
    for f in dataclasses.fields(d):
        v = getattr(d, f.name)
        if f.name not in ("units", "diagnostics", "measures") and _is_numeric(v):
            assert f.name in d.units, f.name
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f.name
    for s in ("Figure 4", "σ 0.2", "T 1 y", "μ 0", "chosen", "O(Δt)", "O(√Δt)", "VS-07",
              "O(ΔK²)", "VS-03", "VS-14", "S 100", "T 0.5 y", "r 0.05", "q 0.02",
              "arange(50, 200, ΔK)"):
        assert s in d.caption, (s, d.caption)


@pytest.mark.parametrize("kwargs, name", [
    ({"n_grid": (52, 12)}, "n_grid"), ({"n_grid": (12, 12)}, "n_grid"), ({"n_grid": (0, 12)}, "n_grid"),
    ({"n_grid": (12.0, 52)}, "n_grid"), ({"dK_grid": (5.0, -1.0)}, "dK_grid"),
    ({"dK_grid": (5.0, 5.0)}, "dK_grid"), ({"n_paths": 1}, "n_paths"), ({"sigma": 0.0}, "sigma"),
    ({"T": -1.0}, "T"), ({"mu": math.nan}, "mu"), ({"strip_T": 0.0}, "strip_T"),
    ({"strike_range": (200.0, 50.0)}, "strike_range"), ({"strike_range": (50.0,)}, "strike_range"),
    ({"strike_range": (110.0, 300.0)}, "strike_range"),           # does not bracket F
])
def test_figure4_invalid_inputs_raise_naming_the_argument(kwargs, name):
    base = {"n_grid": (2, 4), "dK_grid": (5.0, 2.5), "n_paths": 2}
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VV.vs_replication_error_data(**{**base, **kwargs})


# --------------------------------------------------------------------------------------------- #
# import rules and export names
# --------------------------------------------------------------------------------------------- #
def test_module_exports():
    assert set(VV.__all__) >= {"VsPayoffData", "vs_payoff_data"}
    for name in VV.__all__:
        assert hasattr(VV, name), name
        assert name.lower().startswith(("vs", "plot_vs", "format_vs")), name


def test_importing_the_module_loads_no_matplotlib():
    code = textwrap.dedent("""
        import sys
        import dlab.viz.varswaps
        bad = sorted(m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas"))
        assert not bad, bad
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(SRC_ROOT)})
    assert out.returncode == 0, out.stdout + out.stderr


def test_module_level_imports_exclude_optional_packages():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                assert n.split(".")[0] not in ("matplotlib", "pandas"), n
