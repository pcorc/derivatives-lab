"""Plot-data tests for ``dlab.viz.attribution`` (contract §11; catalog GP.C18): pure numpy, always run.

- Colours (``dlab.viz._style``): ``COMPONENT_COLORS`` covers delta, gamma, vega, theta + rho, epsilon,
  cross terms, residual and total, in the fixed categorical order of a validated palette; every
  explain component of ``attribution._schema.COMPONENTS`` resolves to one of them.
- F3 ``sign_table_data``: the exact Black-Scholes sign of EVERY computed cell (not only the "typical"
  region) equals the sign of the independent oracle ``tests/_p3_oracle.py``; cells whose sign differs
  from the printed "Typical Sign (Long Call)" column are marked; the counterexample cells of SPEC §4.3
  (deep-ITM call with q > r, deep-ITM put with r > 0) have Θ > 0 at the contract values.
- F4 ``value_curve_data``: the curve, Δ, Γ and the tangents V_i + Δ_i (S − S_i) match the oracle at
  the GP-05 inferred parameters; the caption is generated from the inputs and carries the contract's
  "illustrative; original is schematic (...)" text.
- F5 ``waterfall_data``: bars are the explain components of ONE method block in row order, then the
  residual, then the total (= actual); every bar is the sum of the result rows it stands for (checked
  against math.fsum of the rows and against ``AttributionResult.totals``, an independent reduceat
  implementation); Σ bars + residual = total (rel 1e-12) for positions, groups and the whole book,
  for every method; NaN rows propagate (never filled); the measure labels are copied from the source
  rows; every bar has its component colour.
- Import rules: ``import dlab.viz.attribution`` works with matplotlib blocked and imports no
  matplotlib; ``import dlab`` does not import viz; no viz source has a matplotlib import statement.

Goldens come from ``_p3_oracle`` or in-test scipy and the contract's printed values, never from
``dlab.greeks.bsm`` (which the code under test calls). Waterfall goldens are the result rows
themselves (or planted values in a synthetic ``AttributionResult``).

Sources: Phase 3 interface contract §11, §9.1, §0.4 (measure and units), §12.4;
SPEC_GREEK_PNL_ATTRIBUTION §4.3, §4.4, §4.5, §4.7; specs/COMPONENT_CATALOG.md GP.C18; ERRATA GP-05,
GP-06.
"""
from __future__ import annotations

import ast
import math
import os
import pathlib
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy.stats import norm

import dlab.viz._style as St
import dlab.viz.attribution as VA
from dlab.attribution import _schema
from dlab.attribution.infographic import INFERRED_SIGMA, INFERRED_TAU
from dlab.attribution.report import attribute
from dlab.attribution.result import RESULT_UNITS, AttributionConfig, AttributionResult
from dlab.attribution.taylor import TRUNCATION
from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.result import GREEK_UNITS, validate_measure
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close

F3 = ("delta", "gamma", "vega", "theta")
HEX = re.compile(r"^#[0-9a-f]{6}$")
VIZ_DIR = pathlib.Path(VA.__file__).resolve().parent
SRC_ROOT = VIZ_DIR.parents[1]          # the directory that contains the dlab package

# contract §11 printed values (typed from the contract, cross-checked against the oracle below)
ATM_CALL = {"delta": 0.569460, "gamma": 0.039288, "vega": 19.644000, "theta": -10.474151}
THETA_DEEP_ITM_CALL = 8.587432     # S 150, K 100, τ 1, r .01, q .08, σ .2  (per year)
THETA_DEEP_ITM_PUT = 4.738419      # S 50, K 100, τ 1, r .05, q 0, σ .2     (per year)
F4_CAPTION = ("illustrative; original is schematic (σ = 0.54037, τ = 0.13879 y inferred per §4.7, "
              "r = q = 0)")


def _oracle(name, S, K, T, r, sigma, q, right):
    return getattr(O, name)(S, K, T, r, sigma, q, right)


def _theta_term_scale(S, K, T, r, sigma, q, right):
    """|θ| term magnitudes (in-test scipy): the scale against which θ's computed sign is resolvable."""
    w = 1.0 if right == "call" else -1.0
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / v
    d2 = d1 - v
    eq, er = np.exp(-q * T), np.exp(-r * T)
    return (np.abs(S * eq * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T)))
            + np.abs(q * S * eq * norm.cdf(w * d1)) + np.abs(r * K * er * norm.cdf(w * d2)))


# --------------------------------------------------------------------------------------------- #
# colours (_style)
# --------------------------------------------------------------------------------------------- #
def test_component_colors_keys_and_values():
    keys = ("delta", "gamma", "vega", "theta", "rho", "epsilon", "cross_terms", "residual", "total")
    assert tuple(St.COMPONENT_COLORS) == keys
    vals = list(St.COMPONENT_COLORS.values())
    assert all(HEX.match(v) for v in vals), vals
    assert len(set(vals)) == len(vals), "component colours must be distinct"
    with pytest.raises(TypeError):
        St.COMPONENT_COLORS["delta"] = "#000000"      # read-only mapping


def test_component_colors_follow_fixed_palette_order():
    """Series slots 1..7 in order (the order is the CVD-safety mechanism; never cycled)."""
    series = ("delta", "gamma", "vega", "theta", "rho", "epsilon", "cross_terms")
    assert tuple(St.COMPONENT_COLORS[k] for k in series) == tuple(St.PALETTE)[:7]
    # residual and total are neutral inks, not series hues
    assert St.COMPONENT_COLORS["residual"] in St.INK.values()
    assert St.COMPONENT_COLORS["total"] in St.INK.values()


def test_component_colors_reexported_identically():
    assert VA.COMPONENT_COLORS is St.COMPONENT_COLORS


def test_component_color_resolves_every_schema_component():
    names = _schema.COMPONENTS["explain"] + _schema.COMPONENTS["residual"] + _schema.COMPONENTS["actual"]
    for name in names:
        assert St.component_color(name) in St.COMPONENT_COLORS.values(), name
    c = St.COMPONENT_COLORS
    for cross in ("vanna", "volga", "charm", "veta", "theta_tt", "other"):
        assert St.component_color(cross) == c["cross_terms"]
    pairs = {"time": "theta", "spot": "delta", "vol": "vega", "rate": "rho", "div": "epsilon",
             "spot_delta": "delta", "spot_gamma_higher": "gamma", "actual": "total",
             "residual": "residual", "total": "total"}
    for name, base in pairs.items():
        assert St.component_color(name) == c[base], name


@pytest.mark.parametrize("bad", ["", "Delta", "fees", None, 3])
def test_component_color_rejects_unknown(bad):
    with pytest.raises(ValueError, match="component"):
        St.component_color(bad)


def test_sign_colors_and_symbols():
    assert dict(St.SIGN_SYMBOLS) == {1: "+", -1: "−", 0: "0"}
    keys = ("+", "−", "0", St.MISSING_SYMBOL)
    assert set(St.SIGN_COLORS) == set(keys)
    assert all(HEX.match(St.SIGN_COLORS[k]) for k in keys)
    assert len({St.SIGN_COLORS[k] for k in keys}) == 4
    # entity-consistent colours: Δ is the delta hue and Γ the gamma hue in every figure
    assert St.CURVE_COLORS["delta"] == St.COMPONENT_COLORS["delta"]
    assert St.CURVE_COLORS["gamma"] == St.COMPONENT_COLORS["gamma"]
    assert St.CURVE_COLORS["tangent"] == St.COMPONENT_COLORS["delta"]
    assert all(HEX.match(v) for v in St.CURVE_COLORS.values())


def test_rc_params_is_plain_data():
    """Styling is data the plot functions apply (rc_context); _style imports no matplotlib."""
    assert isinstance(St.RC_PARAMS["axes.facecolor"], str)
    assert St.RC_PARAMS["axes.facecolor"] == St.INK["surface"]
    with pytest.raises(TypeError):
        St.RC_PARAMS["axes.facecolor"] = "#000000"


# --------------------------------------------------------------------------------------------- #
# F3 sign table
# --------------------------------------------------------------------------------------------- #
def test_sign_table_default_layout():
    t = VA.sign_table_data()
    assert t.greeks == F3
    assert t.right == "call"
    assert_close(t.moneyness, [0.8, 0.9, 1.0, 1.1, 1.2], rtol=1e-15)
    assert_close(t.maturities, [1 / 12, 0.25, 0.5, 1.0], rtol=1e-15)
    assert_close(t.K, 100.0, rtol=1e-15)
    assert_close(t.spot, 100.0 * t.moneyness, rtol=1e-15)
    assert_close([t.r, t.q, t.sigma], [0.05, 0.0, 0.2], rtol=1e-15, atol=1e-300)
    for g in F3:
        assert t.values[g].shape == (5, 4) and t.values[g].dtype == np.float64
        assert t.signs[g].shape == (5, 4)
        assert t.atypical[g].shape == (5, 4) and t.atypical[g].dtype == bool


def test_sign_table_values_match_oracle_default():
    t = VA.sign_table_data()
    S, T = t.spot[:, None], t.maturities[None, :]
    for g in F3:
        ref = _oracle(g, S, 100.0, T, 0.05, 0.2, 0.0, "call")
        assert_close(t.values[g], ref, rtol=1e-12, atol=1e-15, label=g)


GRID_M = (0.5, 0.8, 0.95, 1.0, 1.05, 1.25, 2.0)
GRID_T = (0.02, 1 / 12, 0.25, 1.0, 3.0)
PARAM_SETS = [(0.05, 0.0, 0.2), (0.01, 0.08, 0.2), (-0.01, 0.03, 0.6), (0.10, 0.0, 0.25)]


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("r,q,sigma", PARAM_SETS)
def test_sign_of_every_cell_is_the_exact_bs_sign(right, r, q, sigma):
    """Wide grid (deep ITM / OTM, 1 week to 3 years, q > r, r < 0): sign = oracle sign, every cell."""
    t = VA.sign_table_data(moneyness=GRID_M, maturities=GRID_T, r=r, q=q, sigma=sigma, right=right,
                           counterexamples=False)
    S, T = t.spot[:, None], t.maturities[None, :]
    for g in F3:
        ref = _oracle(g, S, 100.0, T, r, sigma, q, right)
        assert np.all(np.isfinite(ref)) and np.all(ref != 0.0), g
        if g == "theta":   # θ is a sum of terms: assert its sign is resolvable in floats (no cancellation)
            scale = _theta_term_scale(S, 100.0, T, r, sigma, q, right)
            assert np.all(np.abs(ref) > 1e-9 * scale), "test grid has a θ cell at a zero crossing"
        assert np.array_equal(np.asarray(t.signs[g], dtype=int), np.sign(ref).astype(int)), (g, right)
        assert_close(t.values[g], ref, rtol=1e-9, atol=1e-300, label=g)


def test_typical_atm_call_cell_contract_values():
    t = VA.sign_table_data()
    i = int(np.flatnonzero(np.isclose(t.moneyness, 1.0))[0])
    j = int(np.flatnonzero(np.isclose(t.maturities, 0.25))[0])
    for g in F3:
        assert_close(t.values[g][i, j], ATM_CALL[g], rtol=1e-6, label=g)
        assert_close(t.values[g][i, j], _oracle(g, 100.0, 100.0, 0.25, 0.05, 0.2, 0.0, "call"),
                     rtol=1e-12, label=g)
    assert tuple(int(t.signs[g][i, j]) for g in F3) == (1, 1, 1, -1)
    assert t.symbols("theta")[i, j] == "−" and t.symbols("delta")[i, j] == "+"


def test_typical_columns():
    call, put = VA.sign_table_data(), VA.sign_table_data(right="put")
    assert dict(call.typical) == {"delta": 1, "gamma": 1, "vega": 1, "theta": -1}
    assert "F3" in call.typical_source and "OBSERVED" in call.typical_source
    assert dict(put.typical) == {"delta": -1, "gamma": 1, "vega": 1, "theta": -1}
    assert "ESTABLISHED" in put.typical_source
    assert dict(VA.TYPICAL_SIGNS["call"]) == dict(call.typical)


def test_default_call_grid_has_no_atypical_cell():
    t = VA.sign_table_data()
    for g in F3:
        assert not t.atypical[g].any(), g
        assert np.all(t.signs[g] == t.typical[g])
    assert t.n_atypical == 0


def test_put_grid_marks_exactly_the_positive_theta_cells():
    """Deep-ITM puts with r > 0 have Θ > 0 (SPEC §4.3 caveat): marked where the oracle says so."""
    t = VA.sign_table_data(right="put")
    S, T = t.spot[:, None], t.maturities[None, :]
    ref = O.theta(S, 100.0, T, 0.05, 0.2, 0.0, "put")
    assert np.array_equal(t.atypical["theta"], ref > 0)
    assert t.atypical["theta"].sum() == 5          # measured on the default grid (oracle)
    for g in ("delta", "gamma", "vega"):
        assert not t.atypical[g].any()
    assert t.n_atypical == 5
    assert t.diagnostics["n_atypical"]["theta"] == 5


def test_high_dividend_call_grid_marks_positive_theta():
    t = VA.sign_table_data(moneyness=(0.9, 1.0, 1.2, 1.5, 2.0), maturities=(0.25, 1.0, 2.0), r=0.01,
                           q=0.08)
    ref = O.theta(t.spot[:, None], 100.0, t.maturities[None, :], 0.01, 0.2, 0.08, "call")
    assert np.array_equal(t.atypical["theta"], ref > 0)
    assert t.atypical["theta"].any() and not t.atypical["theta"].all()


def test_counterexample_cells():
    t = VA.sign_table_data()
    assert len(t.counterexamples) == 2
    call, put = t.counterexamples
    assert (call.right, put.right) == ("call", "put")
    assert_close([call.S, call.K, call.tau, call.r, call.q, call.sigma], [150, 100, 1, 0.01, 0.08, 0.2],
                 rtol=1e-15)
    assert_close([put.S, put.K, put.tau, put.r, put.q, put.sigma], [50, 100, 1, 0.05, 0.0, 0.2],
                 rtol=1e-15, atol=1e-300)
    assert_close(call.values["theta"], THETA_DEEP_ITM_CALL, rtol=1e-6)
    assert_close(put.values["theta"], THETA_DEEP_ITM_PUT, rtol=1e-6)
    for cell in (call, put):
        for g in F3:
            ref = _oracle(g, cell.S, cell.K, cell.tau, cell.r, cell.sigma, cell.q, cell.right)
            assert_close(cell.values[g], ref, rtol=1e-12, label=g)
            assert int(cell.signs[g]) == int(np.sign(ref))
        assert cell.atypical == ("theta",)
        assert cell.signs["theta"] == 1.0 and cell.typical["theta"] == -1
        assert cell.label and cell.note
    assert VA.sign_table_data(counterexamples=False).counterexamples == ()


def test_sign_table_caption_states_parameters():
    t = VA.sign_table_data()
    for text in ("F3", "call", "K = 100", "σ = 0.2", "r = 0.05", "q = 0", "0.8", "1.2", "0.08333",
                 "counterexample"):
        assert text in t.caption, text
    u = VA.sign_table_data(sigma=0.35, r=0.02, q=0.01, right="put", counterexamples=False)
    for text in ("put", "σ = 0.35", "r = 0.02", "q = 0.01"):
        assert text in u.caption, text
    assert "counterexample" not in u.caption


def test_sign_table_measure_units_and_immutability():
    t = VA.sign_table_data()
    assert validate_measure(t.measure) == "Q"
    for key in ("values", "signs", "atypical", "moneyness", "maturities", "spot", "K", "sigma", "r", "q",
                *F3):
        assert key in t.units and t.units[key], key
    assert t.units["theta"] == GREEK_UNITS["theta"]
    with pytest.raises(TypeError):
        t.units["delta"] = "x"
    with pytest.raises(TypeError):
        t.values["delta"] = None
    with pytest.raises(ValueError):
        t.values["delta"][0, 0] = 1.0                   # read-only arrays
    with pytest.raises(ValueError):
        t.moneyness[0] = 2.0
    for cell in t.counterexamples:
        with pytest.raises(TypeError):
            cell.values["theta"] = 0.0


def test_sign_table_one_cell_stays_an_array():
    t = VA.sign_table_data(moneyness=(1.0,), maturities=(0.5,))
    assert t.values["delta"].shape == (1, 1)
    assert t.symbols("gamma").shape == (1, 1)


def test_sign_table_symbols():
    t = VA.sign_table_data(right="put")
    sym = t.symbols("theta")
    assert sym.shape == (5, 4)
    assert set(sym.ravel()) <= {"+", "−"}
    assert np.array_equal(sym == "+", t.signs["theta"] > 0)
    with pytest.raises(ValueError, match="greek"):
        t.symbols("vanna")


@pytest.mark.parametrize("kwargs, name", [
    ({"moneyness": (0.0, 1.0)}, "moneyness"),
    ({"moneyness": (-1.0,)}, "moneyness"),
    ({"moneyness": (np.inf,)}, "moneyness"),
    ({"moneyness": (np.nan, 1.0)}, "moneyness"),
    ({"moneyness": ()}, "moneyness"),
    ({"moneyness": [[0.9, 1.0], [1.1, 1.2]]}, "moneyness"),
    ({"moneyness": "abc"}, "moneyness"),
    ({"moneyness": None}, "moneyness"),
    ({"maturities": (0.0, 1.0)}, "maturities"),
    ({"maturities": (-0.25,)}, "maturities"),
    ({"maturities": (np.inf,)}, "maturities"),
    ({"maturities": (np.nan,)}, "maturities"),
    ({"sigma": 0.0}, "sigma"),
    ({"sigma": -0.1}, "sigma"),
    ({"sigma": np.inf}, "sigma"),
    ({"sigma": np.nan}, "sigma"),
    ({"sigma": True}, "sigma"),
    ({"sigma": np.array([0.2, 0.3])}, "sigma"),
    ({"r": np.inf}, "r"),
    ({"r": np.nan}, "r"),
    ({"r": None}, "r"),
    ({"r": "0.05"}, "r"),
    ({"q": -np.inf}, "q"),
    ({"right": "Call"}, "right"),
    ({"right": None}, "right"),
    ({"right": ["call", "put"]}, "right"),
    ({"counterexamples": "yes"}, "counterexamples"),
    ({"counterexamples": 1}, "counterexamples"),
])
def test_sign_table_invalid_inputs(kwargs, name):
    with pytest.raises(ValueError, match=name):
        VA.sign_table_data(**kwargs)


# --------------------------------------------------------------------------------------------- #
# F4 value curve
# --------------------------------------------------------------------------------------------- #
def test_value_curve_defaults_use_the_inferred_parameters():
    c = VA.value_curve_data()
    assert_close([c.sigma, c.tau], [INFERRED_SIGMA, INFERRED_TAU], rtol=1e-15)
    assert_close([c.sigma, c.tau], [math.sqrt(0.292), 0.075 / math.sqrt(0.292)], rtol=1e-12)  # GP-05
    assert_close([c.K, c.r, c.q], [100.0, 0.0, 0.0], rtol=1e-15, atol=1e-300)
    assert c.right == "call"
    assert c.S.shape == (241,)
    assert_close([c.S[0], c.S[-1]], [60.0, 140.0], rtol=1e-15)
    assert np.all(np.diff(c.S) > 0)
    assert_close(c.spots, [85.0, 100.0, 115.0], rtol=1e-15)
    assert c.tangents.shape == (3, 241)
    for arr in (c.value, c.delta, c.gamma, c.intrinsic):
        assert arr.shape == (241,) and arr.dtype == np.float64


@pytest.mark.parametrize("kw", [{}, {"K": 120.0, "sigma": 0.25, "tau": 0.75, "r": 0.04, "q": 0.03,
                                     "spots": (100.0, 130.0), "s_range": (0.5, 1.5), "n": 101}])
def test_value_curve_matches_oracle(kw):
    c = VA.value_curve_data(**kw)
    args = (c.K, c.tau, c.r, c.sigma, c.q, "call")
    for name, arr in (("price", c.value), ("delta", c.delta), ("gamma", c.gamma)):
        ref = getattr(O, name)(c.S, c.K, c.tau, c.r, c.sigma, c.q, "call")
        assert_close(arr, ref, rtol=1e-12, atol=1e-13, label=name)
    assert_close(c.spot_value, O.price(c.spots, *args), rtol=1e-12, atol=1e-13)
    assert_close(c.spot_delta, O.delta(c.spots, *args), rtol=1e-12)
    assert_close(c.spot_gamma, O.gamma(c.spots, *args), rtol=1e-12)


def test_value_curve_at_the_money_reproduces_errata_gp05():
    """ERRATA GP-05 evidence: at the inferred (σ, τ), BS gives Γ = 0.019717, Δ = 0.54009 at S = K = 100
    (so the printed Γ 0.02 and Δ 0.50 are stylized). Printed to 5 significant figures."""
    c = VA.value_curve_data()
    i = int(np.flatnonzero(np.isclose(c.spots, 100.0))[0])
    assert_close(c.spot_gamma[i], 0.019717, rtol=5e-5)
    assert_close(c.spot_delta[i], 0.54009, rtol=5e-5)


def test_value_curve_tangents():
    c = VA.value_curve_data()
    args = (100.0, c.tau, 0.0, c.sigma, 0.0, "call")
    for i, s in enumerate(c.spots):
        v, d = O.price(s, *args), O.delta(s, *args)
        assert_close(c.tangents[i], v + d * (c.S - s), rtol=1e-12, atol=1e-12 * c.K, label=f"tangent {i}")
        # the slope is the derivative of the value curve: central FD of the oracle price
        h = 1e-4 * s
        fd = (O.price(s + h, *args) - O.price(s - h, *args)) / (2.0 * h)
        slope = (c.tangents[i, -1] - c.tangents[i, 0]) / (c.S[-1] - c.S[0])
        assert_close(slope, fd, rtol=1e-7, label=f"slope {i}")
        # convex curve: on or above every tangent, touching at S_i
        assert np.all(c.value - c.tangents[i] >= -1e-12 * c.K)
        assert_close(c.spot_value[i], v, rtol=1e-12)


def test_value_curve_f4_statements_and_labels():
    """F4 (OBSERVED text): lower Δ at the low point, higher Δ after a price rise, positive Γ."""
    c = VA.value_curve_data()
    assert np.all(np.diff(c.spot_delta) > 0)
    assert np.all(c.spot_gamma > 0) and np.all(c.gamma > 0)
    assert np.all(np.diff(c.delta) > 0)
    assert c.labels == ("Lower Δ (less sensitivity)", "Positive Γ (Δ increases as S rises)",
                        "Higher Δ (after a price rise)")
    assert VA.F4_LABELS == ("Lower Δ (less sensitivity)", "Higher Δ (after a price rise)",
                            "Positive Γ (Δ increases as S rises)")
    two = VA.value_curve_data(spots=(90.0, 110.0))
    assert two.labels == ("Lower Δ (less sensitivity)", "Higher Δ (after a price rise)")
    one = VA.value_curve_data(spots=(100.0,))
    assert len(one.labels) == 1 and "Δ" in one.labels[0]
    assert one.tangents.shape == (1, 241)
    five = VA.value_curve_data(spots=(70.0, 85.0, 100.0, 115.0, 130.0))
    assert five.labels[0].startswith("Lower Δ") and five.labels[-1].startswith("Higher Δ")
    assert all(lab.startswith("Positive Γ") for lab in five.labels[1:-1])


def test_value_curve_intrinsic_and_asymptote():
    c = VA.value_curve_data(r=0.03, q=0.05, tau=1.0, s_range=(0.6, 3.0))
    expected = np.maximum(c.S * math.exp(-0.05) - 100.0 * math.exp(-0.03), 0.0)
    assert_close(c.intrinsic, expected, rtol=1e-14, atol=1e-14)
    assert np.all(c.value >= c.intrinsic - 1e-12 * c.K)
    assert_close(c.asymptotic_slope, math.exp(-0.05), rtol=1e-15)
    assert np.all(c.delta < c.asymptotic_slope)          # Δ → e^{-qτ} from below, never beyond


def test_value_curve_caption_default_is_the_contract_text():
    c = VA.value_curve_data()
    assert F4_CAPTION in c.caption
    for text in ("F4", "call", "K = 100", "85", "100", "115", "60", "140"):
        assert text in c.caption, text
    assert c.parameter_source == "inferred per §4.7"


def test_value_curve_caption_is_generated_from_inputs():
    """No hand-entered numbers: other parameters change the caption and drop the 'inferred' claim."""
    c = VA.value_curve_data(sigma=0.3, tau=0.5, r=0.05, q=0.02)
    assert "σ = 0.30000 (assumed)" in c.caption and "τ = 0.50000 y (assumed)" in c.caption
    assert "r = 0.05, q = 0.02" in c.caption
    assert "inferred" not in c.caption and "illustrative; original is schematic" in c.caption
    assert c.parameter_source == "assumed"
    m = VA.value_curve_data(sigma=0.3)
    assert "σ = 0.30000 (assumed)" in m.caption
    assert "τ = 0.13879 y (inferred per §4.7)" in m.caption
    assert m.parameter_source == "mixed"


def test_value_curve_measure_units_and_immutability():
    c = VA.value_curve_data()
    assert validate_measure(c.measure) == "Q"
    for key in ("S", "value", "delta", "gamma", "intrinsic", "spots", "spot_value", "spot_delta",
                "spot_gamma", "tangents", "K", "sigma", "tau", "r", "q", "asymptotic_slope"):
        assert key in c.units and c.units[key], key
    assert c.units["delta"] == GREEK_UNITS["delta"] and c.units["gamma"] == GREEK_UNITS["gamma"]
    with pytest.raises(TypeError):
        c.units["S"] = "x"
    for arr in (c.S, c.value, c.delta, c.gamma, c.tangents, c.spots):
        with pytest.raises(ValueError):
            arr[0] = 0.0


@pytest.mark.parametrize("kwargs, name", [
    ({"K": 0.0}, "K"),
    ({"K": -100.0}, "K"),
    ({"K": np.inf}, "K"),
    ({"K": np.nan}, "K"),
    ({"sigma": 0.0}, "sigma"),
    ({"sigma": -0.2}, "sigma"),
    ({"sigma": np.nan}, "sigma"),
    ({"tau": 0.0}, "tau"),
    ({"tau": -1.0}, "tau"),
    ({"tau": np.inf}, "tau"),
    ({"r": np.inf}, "r"),
    ({"r": np.nan}, "r"),
    ({"q": np.inf}, "q"),
    ({"q": "0"}, "q"),
    ({"spots": ()}, "spots"),
    ({"spots": [[85.0, 100.0]]}, "spots"),
    ({"spots": (100.0, 85.0)}, "spots"),
    ({"spots": (100.0, 100.0)}, "spots"),
    ({"spots": (50.0, 100.0)}, "spots"),
    ({"spots": (100.0, 150.0)}, "spots"),
    ({"spots": (np.nan,)}, "spots"),
    ({"spots": (np.inf,)}, "spots"),
    ({"s_range": (1.4, 0.6)}, "s_range"),
    ({"s_range": (0.0, 1.4)}, "s_range"),
    ({"s_range": (-0.5, 1.4)}, "s_range"),
    ({"s_range": (0.6,)}, "s_range"),
    ({"s_range": (0.6, np.inf)}, "s_range"),
    ({"s_range": 1.4}, "s_range"),
    ({"n": 2}, "n"),
    ({"n": 0}, "n"),
    ({"n": 2.5}, "n"),
    ({"n": True}, "n"),
    ({"n": "241"}, "n"),
])
def test_value_curve_invalid_inputs(kwargs, name):
    with pytest.raises(ValueError, match=name):
        VA.value_curve_data(**kwargs)


def test_plot_data_is_deterministic():
    a, b = VA.value_curve_data(), VA.value_curve_data()
    assert_close(a.tangents, b.tangents, rtol=1e-15, atol=1e-300)
    s, t = VA.sign_table_data(), VA.sign_table_data()
    for g in F3:
        assert_close(s.values[g], t.values[g], rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# F5 waterfall
# --------------------------------------------------------------------------------------------- #
HELD_ROLES = ("explain", "residual", "actual")
T0, T1 = B.T_THU, B.T_FRI


@pytest.fixture(scope="module")
def four_leg():
    """The §7 four-leg structure + 100 shares, Thu -> Fri: Taylor B + Shapley + full."""
    s0, s1 = B.four_leg_snapshots()
    return attribute(B.four_leg_book(B.T_THU), s0, s1,
                     config=AttributionConfig(cross_check=("shapley", "full")))


@pytest.fixture(scope="module")
def book_a():
    """Book A Fri -> Mon (default config: Taylor B + Shapley cross-check)."""
    s0, s1 = B.book_a_snapshots()
    return attribute(B.book_a(B.T_FRI), s0, s1)


def _rows(res, method, **eq):
    """Mask of the held rows (explain, residual, actual) of one method block matching ``eq``."""
    m = (res.method == method) & np.isin(res.role, HELD_ROLES)
    for k, v in eq.items():
        m &= getattr(res, k) == v
    return m


def _expected(res, method, **eq):
    """(components in row order, values, residual, actual) summed with math.fsum over the rows."""
    sel = _rows(res, method, **eq)
    ex = sel & (res.role == "explain")
    comps = tuple(dict.fromkeys(res.component[ex].tolist()))
    vals = [math.fsum(res.value[ex & (res.component == c)].tolist()) for c in comps]
    resid = math.fsum(res.value[sel & (res.role == "residual")].tolist())
    act = math.fsum(res.value[sel & (res.role == "actual")].tolist())
    return comps, np.array(vals), resid, act


def _identity_scale(wf):
    return math.fsum(np.abs(wf.values).tolist()) + abs(wf.residual) + abs(wf.total)


def test_waterfall_position_bars_are_the_rows_in_row_order(four_leg):
    wf = VA.waterfall_data(four_leg, position_id="L1")
    assert wf.components == ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm")
    comps, vals, resid, act = _expected(four_leg, "taylor", position_id="L1")
    assert wf.components == comps
    assert_close(wf.values, vals, rtol=1e-15, atol=1e-300)
    assert_close([wf.residual, wf.total], [resid, act], rtol=1e-15, atol=1e-300)
    assert wf.bars == comps + ("residual", "total")
    assert_close(wf.bar_values, np.r_[vals, resid, act], rtol=1e-15, atol=1e-300)
    assert wf.method == "taylor" and wf.level == "B" and wf.greek_eval == "t0"
    assert wf.position_ids == ("L1",) and wf.n_positions == 1
    assert wf.values.shape == (9,) and wf.cumulative.shape == (10,)
    assert np.array_equal(wf.n_rows, np.ones(11, dtype=np.int64))
    assert np.array_equal(wf.n_missing, np.zeros(11, dtype=np.int64))
    assert wf.complete


SELECTIONS = [
    {"position_id": "L1"}, {"position_id": "L3"}, {"position_id": "X-SH"},
    {"by": ("structure_id",), "group": ("4LEG",)}, {"by": "fund_id", "group": "F4"},
    {"by": ("fund_id", "underlying_id"), "group": ("F4", "X")}, {},
]


@pytest.mark.parametrize("method", ["taylor", "shapley", "full"])
@pytest.mark.parametrize("sel", SELECTIONS, ids=lambda s: "-".join(f"{k}={v}" for k, v in s.items()) or "book")
def test_waterfall_bars_plus_residual_equal_the_total(four_leg, method, sel):
    """Contract §11: Σ bars + residual = total (rel 1e-12), for every selection and method."""
    wf = VA.waterfall_data(four_leg, method=method, **sel)
    assert wf.method == method
    scale = _identity_scale(wf)
    assert abs(math.fsum(wf.values.tolist()) + wf.residual - wf.total) <= 1e-12 * scale
    assert abs(wf.cumulative[-1] + wf.residual - wf.total) <= 1e-12 * scale
    assert_close(wf.cumulative[0], 0.0, atol=1e-300)
    assert_close(wf.explained, wf.cumulative[-1], rtol=1e-15, atol=1e-300)
    assert abs(wf.diagnostics["identity_gap"]) <= 1e-12 * scale


@pytest.mark.parametrize("by, group", [(("structure_id",), ("4LEG",)), (("fund_id",), ("F4",)), ((), ())])
@pytest.mark.parametrize("method", ["taylor", "shapley"])
def test_waterfall_group_equals_the_sum_of_its_rows(four_leg, by, group, method):
    """A group bar is the fsum of its rows and matches AttributionResult.totals (rel 1e-12)."""
    eq = dict(zip(by, group))
    wf = VA.waterfall_data(four_leg, by=by, group=group, method=method)
    comps, vals, resid, act = _expected(four_leg, method, **eq)
    assert wf.components == comps
    assert_close(wf.values, vals, rtol=1e-14, atol=1e-13)
    assert_close([wf.residual, wf.total], [resid, act], rtol=1e-14, atol=1e-13)
    pv = four_leg.totals(by=by, method=method, roles=HELD_ROLES)
    ref = pv.row(group) if by else {c: float(pv.values[0, j]) for j, c in enumerate(pv.columns)}
    for c, v in zip(wf.components, wf.values):
        assert_close(v, ref[c], rtol=1e-12, atol=1e-12 * _identity_scale(wf), label=c)
    assert_close(wf.total, ref["actual"], rtol=1e-12)
    n_pos = len(set(four_leg.position_id[_rows(four_leg, method, **eq)].tolist()))
    assert wf.n_positions == n_pos == 5
    assert np.array_equal(wf.n_rows[-1:], [5])


def test_waterfall_book_default_is_every_held_position(four_leg):
    a = VA.waterfall_data(four_leg)
    b = VA.waterfall_data(four_leg, by=(), group=())
    assert a.position_ids == b.position_ids == ("L1", "L2", "L3", "L4", "X-SH")
    assert_close(a.bar_values, b.bar_values, rtol=1e-15, atol=1e-300)
    assert a.label == b.label and "all held positions" in a.label
    # the structure is the whole book here: same bars
    s = VA.waterfall_data(four_leg, by="structure_id", group="4LEG")
    assert_close(a.bar_values, s.bar_values, rtol=1e-15, atol=1e-300)


def test_waterfall_revaluation_methods_components(four_leg):
    assert VA.waterfall_data(four_leg, method="shapley").components == ("time", "spot", "vol", "rate", "div")
    full = VA.waterfall_data(four_leg, method="full", position_id="L2")
    assert full.components == ("other",)
    assert full.level is None and full.greek_eval is None
    # full books the whole model revaluation as "other": residual 0 under a model actual
    assert_close(full.values[0], full.total, rtol=1e-15)
    assert abs(full.residual) <= 1e-12 * abs(full.total)


def test_waterfall_stepwise_bars_follow_the_step_order():
    s0, s1 = B.four_leg_snapshots()
    cfg = AttributionConfig(method="stepwise", step_order=("S", "sigma", "t", "r", "q"))
    res = attribute(B.four_leg_book(B.T_THU), s0, s1, config=cfg)
    wf = VA.waterfall_data(res, position_id="L1")
    assert wf.components == ("spot", "vol", "time", "rate", "div")
    split = attribute(B.four_leg_book(B.T_THU), s0, s1, config=AttributionConfig(method="stepwise", split_spot=True))
    ws = VA.waterfall_data(split, by="structure_id", group="4LEG")
    comps, vals, resid, act = _expected(split, "stepwise", structure_id="4LEG")
    assert ws.components == comps
    assert "spot_delta" in ws.components and "spot_gamma_higher" in ws.components and "spot" not in ws.components
    assert ws.components.index("spot_delta") < ws.components.index("spot_gamma_higher")
    assert_close(ws.values, vals, rtol=1e-14, atol=1e-13)


def test_waterfall_cross_check_block(book_a):
    """A cross-check method block has its own bars (held positions only)."""
    wf = VA.waterfall_data(book_a, method="shapley", position_id="P2")
    comps, vals, resid, act = _expected(book_a, "shapley", position_id="P2")
    assert wf.components == comps == ("time", "spot", "vol", "rate", "div")
    assert_close(wf.values, vals, rtol=1e-15, atol=1e-300)


def test_waterfall_measures_copy_the_source_row_labels(book_a):
    p1 = VA.waterfall_data(book_a, position_id="P1")
    assert p1.measures == ("Q",)
    assert all(m == ("Q",) for m in p1.bar_measures)
    p3 = VA.waterfall_data(book_a, position_id="P3")            # 300 shares
    assert p3.measures == ("traded",)
    book = VA.waterfall_data(book_a)
    assert book.measures == ("Q", "traded")
    assert book.bar_measures[0] == ("Q", "traded")             # delta: options (Q) + equity (traded)
    for m in book.measures:
        validate_measure(m)
    s0, s1 = B.book_a_snapshots()
    marks = attribute(B.book_a(B.T_FRI), s0, s1, config=AttributionConfig(actual_source="marks"))
    wm = VA.waterfall_data(marks, position_id="P1")
    assert wm.measures == ("Q", "traded")
    assert wm.bar_measures[0] == ("Q",) and wm.bar_measures[-1] == ("traded",)
    assert wm.actual_source == "marks"
    assert "marks" in wm.caption


def test_waterfall_colours(four_leg):
    wf = VA.waterfall_data(four_leg, position_id="L1")
    expected = tuple(St.component_color(c) for c in wf.components) + (
        St.COMPONENT_COLORS["residual"], St.COMPONENT_COLORS["total"])
    assert wf.colors == expected
    assert wf.colors[0] == St.COMPONENT_COLORS["delta"] and wf.colors[3] == St.COMPONENT_COLORS["theta"]
    sh = VA.waterfall_data(four_leg, method="shapley")
    assert sh.colors[:5] == tuple(St.COMPONENT_COLORS[k] for k in ("theta", "delta", "vega", "rho", "epsilon"))


def _synthetic(rows, *, level="A", flags=None):
    """A validated AttributionResult with planted rows (position_id, structure_id, role, component, value)."""
    n = len(rows)
    pid = [r[0] for r in rows]
    return AttributionResult(
        position_id=pid, instrument_id=[p + "-I" for p in pid], underlying_id=["U"] * n, fund_id=["F"] * n,
        structure_id=[r[1] for r in rows], method=["taylor"] * n, role=[r[2] for r in rows],
        component=[r[3] for r in rows], measure=["Q"] * n, model_id=["black_scholes"] * n, link_id=[""] * n,
        value=[r[4] for r in rows], flags=np.zeros(n, np.uint32) if flags is None else flags,
        period_start=T0, period_end=T1, dt=1.0 / DAYS_PER_YEAR, day_count="ACT/365F", tau_source="expiry_at",
        point_in_time=True, config=AttributionConfig(level=level, cross_check=()), truncation=TRUNCATION[level],
        units=RESULT_UNITS, diagnostics={})


def _infographic_rows(pid, scale, structure="S"):
    """The SPEC §9.4 combined fixture (Δ 50, Γ 1, ν 15, Θ −8 -> 58) scaled to one position."""
    terms = (("delta", 50.0), ("gamma", 1.0), ("vega", 15.0), ("theta", -8.0))
    rows = [(pid, structure, "explain", c, scale * v) for c, v in terms]
    return rows + [(pid, structure, "residual", "residual", 0.0), (pid, structure, "actual", "actual", scale * 58.0)]


def test_waterfall_synthetic_infographic_combined_example():
    """Planted F5 example: Δ 50 + Γ 1 + ν 15 + Θ −8 = 58, split over two positions (0.5 each)."""
    res = _synthetic(_infographic_rows("INF-A", 0.5) + _infographic_rows("INF-B", 0.5))
    wf = VA.waterfall_data(res)
    assert wf.components == ("delta", "gamma", "vega", "theta")
    assert_close(wf.values, [50.0, 1.0, 15.0, -8.0], rtol=1e-15)
    assert_close([wf.explained, wf.total], [58.0, 58.0], rtol=1e-15)
    assert_close(wf.residual, 0.0, atol=1e-300)
    assert_close(wf.cumulative, [0.0, 50.0, 51.0, 66.0, 58.0], rtol=1e-15, atol=1e-300)
    one = VA.waterfall_data(res, position_id="INF-B")
    assert_close(one.values, [25.0, 0.5, 7.5, -4.0], rtol=1e-15)
    assert wf.truncation == TRUNCATION["A"] and wf.level == "A"


def test_waterfall_nan_rows_propagate_and_are_counted():
    """L10: a NaN component row makes its bar, the explained sum and the residual NaN; never filled."""
    rows = _infographic_rows("P-OK", 1.0) + [
        ("P-NAN", "S", "explain", "delta", 10.0), ("P-NAN", "S", "explain", "gamma", float("nan")),
        ("P-NAN", "S", "explain", "vega", 1.0), ("P-NAN", "S", "explain", "theta", -1.0),
        ("P-NAN", "S", "residual", "residual", float("nan")), ("P-NAN", "S", "actual", "actual", 11.0)]
    flags = np.zeros(len(rows), np.uint32)
    flags[7] = _schema.flags_of("dirac_cell")
    res = _synthetic(rows, flags=flags)
    wf = VA.waterfall_data(res)
    assert wf.components == ("delta", "gamma", "vega", "theta")
    assert_close(wf.values[[0, 2, 3]], [60.0, 16.0, -9.0], rtol=1e-15)
    assert np.isnan(wf.values[1]) and np.isnan(wf.explained) and np.isnan(wf.residual)
    assert_close(wf.total, 69.0, rtol=1e-15)
    assert np.array_equal(wf.n_missing, [0, 1, 0, 0, 1, 0])
    assert np.array_equal(wf.n_rows, [2, 2, 2, 2, 2, 2])
    assert_close(wf.cumulative[:2], [0.0, 60.0], rtol=1e-15, atol=1e-300)
    assert np.all(np.isnan(wf.cumulative[2:]))
    assert not wf.complete
    assert "dirac_cell" in wf.flag_names
    assert "missing" in wf.caption
    ok = VA.waterfall_data(res, position_id="P-OK")
    assert ok.complete and ok.flag_names == ()


def test_waterfall_caption_states_its_parameters(four_leg):
    wf = VA.waterfall_data(four_leg, by="structure_id", group="4LEG")
    for text in ("structure_id = 4LEG", "taylor", "Level B", "t0", "2026-11-19T21:00Z", "2026-11-20T21:00Z",
                 "Δt = 1 calendar day", "ACT/365F", "model", "5 position", "Q", "traded", "residual"):
        assert text in wf.caption, text
    assert wf.truncation == four_leg.truncation and wf.truncation in wf.caption
    sh = VA.waterfall_data(four_leg, by="structure_id", group="4LEG", method="shapley")
    assert "shapley" in sh.caption and "Level" not in sh.caption and sh.truncation is None


def test_waterfall_metadata_units_and_immutability(four_leg):
    wf = VA.waterfall_data(four_leg, position_id="L4")
    assert wf.period_start == np.datetime64("2026-11-19T21:00:00", "us")
    assert wf.period_end == np.datetime64("2026-11-20T21:00:00", "us")
    assert_close(wf.dt, 1.0 / 365.0, rtol=1e-15)
    for key in ("values", "residual", "total", "explained", "cumulative", "bar_values", "n_rows", "n_missing",
                "dt", "flags"):
        assert key in wf.units and wf.units[key], key
    with pytest.raises(TypeError):
        wf.units["values"] = "x"
    for arr in (wf.values, wf.cumulative, wf.bar_values, wf.n_rows, wf.n_missing):
        with pytest.raises(ValueError):
            arr[0] = 0
    assert isinstance(wf.residual, float) and isinstance(wf.total, float) and isinstance(wf.explained, float)


@pytest.mark.parametrize("kwargs, match", [
    ({"position_id": "L1", "by": "structure_id", "group": "4LEG"}, "position_id"),
    ({"by": "structure_id"}, "group"),
    ({"group": "4LEG"}, "by"),
    ({"by": ("structure_id", "fund_id"), "group": "4LEG"}, "group"),
    ({"by": "component", "group": "delta"}, "by"),
    ({"by": "value", "group": "1"}, "by"),
    ({"by": ("fund_id", "fund_id"), "group": ("F4", "F4")}, "by"),
    ({"by": "structure_id", "group": "NOPE"}, "NOPE"),
    ({"position_id": "NOPE"}, "NOPE"),
    ({"position_id": "<cash>"}, "<cash>"),
    ({"position_id": 3}, "position_id"),
    ({"position_id": ""}, "position_id"),
    ({"method": "stepwise"}, "method"),
    ({"method": "bogus"}, "method"),
    ({"by": "structure_id", "group": 4}, "group"),
])
def test_waterfall_invalid_selection(four_leg, kwargs, match):
    with pytest.raises(ValueError, match=re.escape(match) if match.startswith("<") else match):
        VA.waterfall_data(four_leg, **kwargs)


def test_waterfall_rejects_positions_that_were_not_held():
    """Opened-from-flat and expiring positions have only event rows: no waterfall."""
    case = B.events_case()
    res = attribute(case.book0, case.snap0, case.snap1, book1=case.book1, trades=case.trades)
    for pid in ("EV-OPEN", "EV-EXP"):
        with pytest.raises(ValueError, match="not held"):
            VA.waterfall_data(res, position_id=pid)
    held = VA.waterfall_data(res, position_id="EV-HELD")
    assert held.n_positions == 1 and held.complete


@pytest.mark.parametrize("bad", [None, "result", {"value": [1.0]}])
def test_waterfall_requires_an_attribution_result(bad):
    with pytest.raises(ValueError, match="AttributionResult"):
        VA.waterfall_data(bad)


# --------------------------------------------------------------------------------------------- #
# import rules (contract §11): no matplotlib at import, dlab never imports viz
# --------------------------------------------------------------------------------------------- #
def _run(code: str, cwd) -> subprocess.CompletedProcess:
    """Run ``code`` in a fresh interpreter from ``cwd``, with the source root of this dlab on the path
    (the numpy-1.26 run uses a relative PYTHONPATH=src, which would not resolve from ``cwd``)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC_ROOT), env.get("PYTHONPATH", "")) if p)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(cwd), capture_output=True,
                          text=True, timeout=120, env=env)


def test_import_and_plot_data_work_with_matplotlib_blocked(tmp_path):
    code = """
        import importlib.abc, sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "matplotlib" or name.startswith("matplotlib."):
                    raise ImportError("matplotlib blocked by the test")
                return None
        sys.meta_path.insert(0, Block())
        import dlab
        assert "dlab.viz" not in sys.modules, "import dlab must not import dlab.viz"
        import dlab.viz.attribution as VA
        VA.sign_table_data(); VA.value_curve_data()
        assert not [m for m in sys.modules if m.split(".")[0] == "matplotlib"]
        from dlab._util.compat import require_extra
        try:
            require_extra("matplotlib.pyplot")
        except ImportError as exc:
            assert "[plot]" in str(exc), str(exc)
        else:
            raise SystemExit("matplotlib was not blocked")
        print("OK")
    """
    res = _run(code, tmp_path)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-2000:]


def test_importing_viz_loads_no_matplotlib(tmp_path):
    code = """
        import sys
        import dlab.viz, dlab.viz._style, dlab.viz.attribution
        bad = [m for m in sys.modules if m.split(".")[0] == "matplotlib"]
        assert not bad, bad
        print("OK")
    """
    res = _run(code, tmp_path)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-2000:]


def test_viz_sources_never_import_matplotlib_directly():
    """matplotlib is reached only through require_extra inside functions (no import statement at all).

    Subpackages count too (M03: the private chart modules of dlab.viz.gallery in viz/_gallery/)."""
    offenders = []
    for path in sorted(p for p in VIZ_DIR.rglob("*.py") if "__pycache__" not in p.parts):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                roots = [(node.module or "").split(".")[0]]
            else:
                continue
            if "matplotlib" in roots:
                offenders.append(f"{path.name}:{node.lineno}")
        offenders += [f"{path.name}:{ln} module-level require_extra call" for ln in _module_level_calls(tree)]
    assert not offenders, offenders


def _module_level_calls(tree: ast.Module, name: str = "require_extra") -> list[int]:
    """Line numbers of calls to ``name`` that run at import time (outside function bodies)."""
    found: list[int] = []

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return                      # runs only when called
        if isinstance(node, ast.Call):
            f = node.func
            called = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else ""
            if called == name:
                found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return found


def test_module_level_call_detector():
    """The scan above must catch an import-time call and ignore one inside a function."""
    bad = ast.parse("from dlab._util.compat import require_extra\nplt = require_extra('matplotlib.pyplot')\n")
    good = ast.parse("def f():\n    return require_extra('matplotlib.pyplot')\n")
    assert _module_level_calls(bad) == [2] and _module_level_calls(good) == []


def test_public_names():
    for name in ("COMPONENT_COLORS", "F3_GREEKS", "TYPICAL_SIGNS", "COUNTEREXAMPLE_CELLS", "F4_LABELS",
                 "SignCell", "SignTable", "sign_table_data", "ValueCurve", "value_curve_data",
                 "Waterfall", "waterfall_data", "plot_sign_table", "plot_value_curve", "plot_waterfall",
                 "plot_taylor_error_heatmap", "save_figure"):
        assert name in VA.__all__ and hasattr(VA, name), name
    assert VA.F3_GREEKS == F3


def test_plot_functions_without_matplotlib_raise_an_actionable_error(tmp_path):
    """With matplotlib absent every plot function raises ImportError naming the [plot] extra."""
    code = """
        import importlib.abc, sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "matplotlib" or name.startswith("matplotlib."):
                    raise ImportError("matplotlib blocked by the test")
                return None
        sys.meta_path.insert(0, Block())
        import dlab.viz.attribution as VA
        calls = [lambda: VA.plot_sign_table(VA.sign_table_data()),
                 lambda: VA.plot_value_curve(VA.value_curve_data()),
                 lambda: VA.plot_waterfall(None), lambda: VA.plot_taylor_error_heatmap(None),
                 lambda: VA.save_figure(None, "x.png")]
        for f in calls:
            try:
                f()
            except ImportError as exc:
                assert "[plot]" in str(exc), str(exc)
            else:
                raise SystemExit("no ImportError")
        print("OK")
    """
    res = _run(code, tmp_path)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-2000:]
