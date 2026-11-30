"""``dlab.greeks.regimes.regime_map`` (G3 vega-vs-gamma dominance map; Phase 8 contract §8.1, §8.2; [HEUR]).

The single-option map R(sessions, S) is checked against ``dlab.tests._p8_oracle.greeks.regime_map`` (its own
cost-of-carry BSM, b = r - q; rtol 1e-12 where the Greeks are not underflowed), the flip line against the closed
form tau* = sigma sqrt(dt) / (2 sigma_sigma) in sessions, and the result object for its labels (mixed ("Q", "P"):
Q Greeks, the declared sigma_sigma a P assumption), units, read-only arrays and the zero-vega NaN diagnostic.

Sources: Phase 8 contract §0.3 GR1, §0.5 (labels), §8.1, §8.2 GR-G1 / GR-G2; SPEC_GREEKS §3.5.3, §4.5 G3;
ERRATA GV-04.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dlab.core.daycount import SESSIONS_PER_YEAR
from dlab.greeks import regimes as R
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import greeks as O

A = float(SESSIONS_PER_YEAR)
S_GRID = np.linspace(7200.0, 7800.0, 61)
SESS = np.geomspace(1.0, 60.0, 30)


@pytest.mark.parametrize("basis", ["mean_vs_sd", "sd_vs_sd"])
@pytest.mark.parametrize("right", ["call", "put"])
def test_map_matches_oracle(basis, right):
    m = R.regime_map(S_GRID, 7500.0, 0.03, 0.18, 0.01, right, sessions_grid=SESS, d=2.25, basis=basis)
    ref = O.regime_map(S_GRID, 7500.0, 0.03, 0.02, 0.18, right, sessions_grid=SESS, d=2.25, basis=basis)
    assert m.R.shape == (SESS.size, S_GRID.size) == ref["R"].shape
    assert_close(m.R, ref["R"], rtol=1e-12)
    assert_close(m.flip_sessions, ref["flip_sessions"], rtol=1e-12)
    assert_close(m.flip_line, np.full(S_GRID.size, ref["flip_sessions"]), rtol=1e-12)
    assert np.array_equal(m.dominance == 1, ref["gamma_dominates"])
    assert np.array_equal(m.dominance == -1, ref["R"] < 1.0)
    assert m.basis == basis


def test_map_axes_and_quantity_invariance():
    a = R.regime_map(S_GRID, 7500.0, 0.0, 0.18, sessions_grid=SESS, d=2.25)
    b = R.regime_map(S_GRID, 7500.0, 0.0, 0.18, sessions_grid=SESS, d=2.25, quantity=-1000.0, multiplier=100.0)
    assert_close(a.R, b.R, rtol=1e-13)
    assert_close(a.S_grid, S_GRID, rtol=1e-15)
    assert_close(a.y_grid, SESS, rtol=1e-15)
    assert_close(b.diagnostics["signed_units"], -100000.0, rtol=1e-15)


def test_map_gamma_dominates_below_flip_only():
    m = R.regime_map(S_GRID, 7500.0, 0.0, 0.18, sessions_grid=SESS, d=2.25)
    tau_star = m.flip_sessions
    assert_close(tau_star, 4.0, rtol=1e-12)
    below = SESS < tau_star - 1e-9
    above = SESS > tau_star + 1e-9
    assert np.all(m.dominance[below] == 1)
    assert np.all(m.dominance[above] == -1)


def test_map_labels_units_and_read_only():
    m = R.regime_map(S_GRID, 7500.0, 0.0, 0.18, sessions_grid=SESS, d=2.25)
    assert m.measures["R"] == ("Q", "P")
    assert set(m.measures) >= {"R", "flip_line", "dominance"}
    for arr in (m.R, m.S_grid, m.y_grid, m.flip_line, m.dominance):
        assert not arr.flags.writeable
    for key in ("S_grid", "y_grid", "R", "flip_line", "dominance", "sigma_sigma", "d"):
        assert isinstance(m.units[key], str) and m.units[key]
    assert m.tag == "[HEUR]"
    assert "GV-04" in m.diagnostics["heuristic_note"]
    assert isinstance(m.sigma_sigma, float) and isinstance(m.flip_sessions, float)
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.basis = "sd_vs_sd"
    with pytest.raises(ValueError):
        m.R[0, 0] = 1.0


def test_map_zero_vega_cells_are_nan_with_diagnostic():
    # far wings at 1 session: Gamma and nu underflow to 0 (nu == 0 -> NaN plus a count, never a number)
    S = np.array([2000.0, 7500.0, 30000.0])
    m = R.regime_map(S, 7500.0, 0.0, 0.18, sessions_grid=[1.0, 2.0], d=2.25)
    assert np.isnan(m.R[:, 0]).all() and np.isnan(m.R[:, 2]).all()
    assert np.isfinite(m.R[:, 1]).all()
    assert m.diagnostics["nan_cells"] == {"zero_vega": 4}
    assert np.all(m.dominance[:, 0] == 0)


def test_map_zero_quantity_all_nan():
    m = R.regime_map(S_GRID, 7500.0, 0.0, 0.18, sessions_grid=SESS, d=2.25, quantity=0.0)
    assert np.isnan(m.R).all()
    assert m.diagnostics["nan_cells"] == {"zero_vega": m.R.size}


def test_map_records_closed_form_check():
    m = R.regime_map(S_GRID, 7500.0, 0.0, 0.18, sessions_grid=SESS, d=2.25)
    closed = 0.18 * np.sqrt(1.0 / A) / (2.0 * (SESS / A) * m.sigma_sigma)
    assert_close(m.diagnostics["R_closed_form"], closed, rtol=1e-13)
    assert m.diagnostics["max_rel_dev_from_closed_form"] < 1e-12


def test_map_zero_quantity_has_no_flip_line():
    """Review finding R4-IG-04: N = 0 has no Greeks, so no flip line (NaN plus a diagnostic, never 4.0)."""
    S = np.linspace(7200.0, 7800.0, 7)
    m = R.regime_map(S, 7500.0, 0.0, 0.18, sessions_grid=np.array([2.0, 4.0]), d=2.25, quantity=0.0)
    assert np.isnan(m.R).all()
    assert np.isnan(m.flip_line).all()
    assert np.isnan(m.flip_sessions)
    assert m.diagnostics["flip_line_undefined_columns"] == S.size
    assert "flip_line_note" in m.diagnostics


def test_map_flip_line_is_nan_only_in_all_nan_columns():
    """Review finding R4-IG-04: underflowed wing columns (R all NaN) get no flip line; the defined column keeps
    the closed form tau* = sigma sqrt(dt) / (2 sigma_sigma) in sessions (oracle)."""
    S = np.array([2000.0, 7500.0, 30000.0])
    m = R.regime_map(S, 7500.0, 0.0, 0.18, sessions_grid=[1.0, 2.0], d=2.25)
    assert np.isnan(m.flip_line[0]) and np.isnan(m.flip_line[2])
    ref = float(O.flip_tau_sessions(0.18, 2.25))
    assert_close(m.flip_line[1], ref, rtol=1e-12)
    assert_close(m.flip_sessions, ref, rtol=1e-12)
    assert m.diagnostics["flip_line_undefined_columns"] == 2


def test_map_flip_line_unchanged_where_defined():
    m = R.regime_map(S_GRID, 7500.0, 0.0, 0.18, sessions_grid=SESS, d=2.25)
    ref = float(O.flip_tau_sessions(0.18, 2.25))
    assert_close(m.flip_line, np.full(S_GRID.size, ref), rtol=1e-12)
    assert m.diagnostics["flip_line_undefined_columns"] == 0
