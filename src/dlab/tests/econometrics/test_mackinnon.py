"""MacKinnon (1994) p-values and MacKinnon (2010) critical values embedded in ``timeseries_tests`` (contract EC5,
§3.1, §3.2 G-MACK) [R-exact].

* The library's transcription equals the oracle's separate transcription (``_p6_oracle.econ``, itself equal to
  statsmodels' ``adfvalues`` to 9e-16) coefficient by coefficient, and its p-values / critical values equal the
  oracle's on a dense tau grid and at finite T.
* Self-consistency (G-MACK): p(tau_inf(level)) = level within 2e-4 for every embedded (regression, N); the jump of
  the Phi argument at tau* is at most 0.0116 in magnitude.
* Finite T (G-MACK): ``c`` N 1 at T 250 and the EG table N 2 at T 250 (contract printed digits are
  documentation; the comparison is with the oracle computed in the test).
* Monte Carlo (G-MACK): DF / EG null statistics from the oracle's vectorized generators (independent seeds per
  table): non-slow 20k replications at T 500, |p - p_MC| <= 0.012 on tau in [-4.5, 1]; ``slow`` 200k
  replications, |p - p_MC| <= 0.005 except (n, 1), whose 1994 surface is itself off by 0.003-0.006 near
  tau in [-1, -0.5] (G0-econ measurement at T 500 and 2000, 4.9-5.4 SE): its band is 0.0075 (recorded
  deviation); crit(T = 500) inside the Bonferroni binomial band of the MC quantiles (15 cells; the contract's
  "2-se band" would fail by chance over 15 cells, §13.4).
* R1 (scalar -> float, (1,) stays (1,), broadcast shapes, NaN propagates) and the input policy.

Sources: Phase 6 interface contract §0.1 R1, §0.2 D-inf, §0.3 EC5, §0.5 R1 scope / tags, §3.1, §3.2 (G-MACK
rows), §13.4; MacKinnon (1994) Tables 3-4 (p-value surfaces), MacKinnon (2010) Table 2 (response surfaces);
ERRATA MS stale-claims clarification (MacKinnon 1991 for statarb's ``_EG_CRIT``).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.econometrics import timeseries_tests as ts
from dlab.econometrics.timeseries_tests import mackinnon_crit, mackinnon_pvalue
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds
from dlab.tests._p6_oracle import econ as O

TABLES = (("n", 1), ("c", 1), ("ct", 1), ("c", 2), ("ct", 2))
IDS = [f"{r}{n}" for r, n in TABLES]
TAU_GRID = np.linspace(-25.0, 4.0, 2901)


# --------------------------------------------------------------------------------------------- #
# transcription vs the oracle's separate transcription
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("table", TABLES, ids=IDS)
def test_1994_surface_coefficients_equal_the_oracle_transcription(table):
    lib = ts.MACKINNON_1994[table]
    ora = O.MACKINNON_1994[table]
    for key in ("star", "min", "max"):
        if math.isinf(ora[key]):
            assert math.isinf(lib[key]) and lib[key] > 0, key
        else:
            assert_close(lib[key], ora[key], rtol=1e-15, label=f"{table} {key}")
    assert_close(lib["small"], ora["small"], rtol=1e-14, label=f"{table} small")
    assert_close(lib["large"], ora["large"], rtol=1e-14, label=f"{table} large")


@pytest.mark.parametrize("table", TABLES, ids=IDS)
def test_2010_surface_coefficients_equal_the_oracle_transcription(table):
    lib = ts.MACKINNON_2010[table]
    ora = O.MACKINNON_2010[table]
    assert tuple(lib) == ("1%", "5%", "10%")
    for lev in ("1%", "5%", "10%"):
        assert len(lib[lev]) == 4
        assert_close(lib[lev], ora[lev], rtol=1e-15, atol=1e-300, label=f"{table} {lev}")


def test_printed_contract_coefficients():
    """EC5's printed examples: 1994 ``c`` N 1 small-p (2.1659, 1.4412, 0.038269), large-p (1.7339, 0.93202,
    -0.12745, -0.010368), tau* -1.61; 2010 ``c`` N 1 5% (-2.86154, -2.8903, -4.234, -40.040), ``c`` N 2 5%
    (-3.33613, -6.1101, -6.823, 0)."""
    d = ts.MACKINNON_1994[("c", 1)]
    assert_close(d["small"], (2.1659, 1.4412, 0.038269), rtol=1e-14)
    assert_close(d["large"], (1.7339, 0.93202, -0.12745, -0.010368), rtol=1e-14)
    assert_close(d["star"], -1.61, rtol=1e-15)
    assert_close(ts.MACKINNON_2010[("c", 1)]["5%"], (-2.86154, -2.8903, -4.234, -40.040), rtol=1e-15)
    assert_close(ts.MACKINNON_2010[("c", 2)]["5%"], (-3.33613, -6.1101, -6.823, 0.0), rtol=1e-15, atol=1e-300)


@pytest.mark.parametrize("table", TABLES, ids=IDS)
def test_pvalue_equals_the_oracle_on_a_dense_grid(table):
    reg, N = table
    lib = mackinnon_pvalue(TAU_GRID, regression=reg, n_vars=N)
    ora = O.mackinnon_pvalue(TAU_GRID, regression=reg, n_vars=N)
    assert_close(lib, ora, rtol=1e-12, atol=1e-300, label=f"p {table}")
    # the switch points: 0 below tau_min, 1 above tau_max, small-p polynomial at tau <= tau*
    d = O.MACKINNON_1994[table]
    assert_close(mackinnon_pvalue(d["min"] - 1e-9, regression=reg, n_vars=N), 0.0, atol=1e-300)
    if math.isfinite(d["max"]):
        assert_close(mackinnon_pvalue(d["max"] + 1e-9, regression=reg, n_vars=N), 1.0, rtol=1e-15)
    for tau in (d["star"], d["min"], d["max"] if math.isfinite(d["max"]) else 5.0):
        assert_close(mackinnon_pvalue(tau, regression=reg, n_vars=N),
                     O.mackinnon_pvalue(tau, regression=reg, n_vars=N), rtol=1e-13, atol=1e-300)


@pytest.mark.parametrize("table", TABLES, ids=IDS)
@pytest.mark.parametrize("nobs", [10, 25, 100, 199, 250, 1000, 1e6, math.inf])
def test_crit_equals_the_oracle_at_finite_and_infinite_T(table, nobs):
    reg, N = table
    lib = mackinnon_crit(regression=reg, n_vars=N, nobs=nobs)
    ora = O.mackinnon_crit(regression=reg, n_vars=N, nobs=nobs)
    assert list(lib) == ["1%", "5%", "10%"]
    for lev in ("1%", "5%", "10%"):
        assert isinstance(lib[lev], float)
        assert_close(lib[lev], ora[lev], rtol=1e-14, label=f"{table} T {nobs} {lev}")


def test_crit_default_is_tau_inf_and_result_is_read_only():
    c = mackinnon_crit()
    assert_close([c["1%"], c["5%"], c["10%"]], [-3.43035, -2.86154, -2.56677], rtol=1e-15)
    with pytest.raises(TypeError):
        c["5%"] = 0.0  # type: ignore[index]


# --------------------------------------------------------------------------------------------- #
# G-MACK goldens
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("table", TABLES, ids=IDS)
def test_g_mack_self_consistency(table):
    """p(tau_inf(level)) = level within 2e-4 (atol) for every embedded (regression, N) and level."""
    reg, N = table
    tau_inf = mackinnon_crit(regression=reg, n_vars=N)
    for lev, q in (("1%", 0.01), ("5%", 0.05), ("10%", 0.10)):
        p = mackinnon_pvalue(tau_inf[lev], regression=reg, n_vars=N)
        assert_close(p, q, atol=2e-4, label=f"{table} {lev}")
        assert_close(p, O.GOLDENS["G-MACK"].values["self_consistency"][table][lev], rtol=1e-11)


@pytest.mark.parametrize("table", TABLES, ids=IDS)
def test_g_mack_continuity_jump_at_tau_star(table):
    """The Phi-argument jump at tau* (small-p minus large-p polynomial, the oracle's ``jump_phi_arg``
    definition) is <= 0.0116 in magnitude and equals the oracle's stored value."""
    d = ts.MACKINNON_1994[table]
    s = d["star"]
    small = sum(c * s ** i for i, c in enumerate(d["small"]))
    large = sum(c * s ** i for i, c in enumerate(d["large"]))
    assert abs(small - large) <= 0.0116
    assert_close(small - large, O.GOLDENS["G-MACK"].values["jump_phi_arg"][table], rtol=1e-9, atol=1e-15)


def test_g_mack_finite_T_goldens():
    """``c`` N 1 T 250 {-3.45678, -2.87317, -2.57297}; EG N 2 T 250 {-3.94078, -3.36068, -3.06146} (atol 5e-6;
    the printed digits; the oracle comparison is exact to rtol 1e-14)."""
    c1 = mackinnon_crit(regression="c", n_vars=1, nobs=250)
    c2 = mackinnon_crit(regression="c", n_vars=2, nobs=250)
    assert_close([c1[k] for k in ("1%", "5%", "10%")], [-3.45678, -2.87317, -2.57297], atol=5e-6)
    assert_close([c2[k] for k in ("1%", "5%", "10%")], [-3.94078, -3.36068, -3.06146], atol=5e-6)
    g = O.GOLDENS["G-MACK"].values
    assert_close([c1[k] for k in ("1%", "5%", "10%")], [g["crit_c1_T250"][k] for k in ("1%", "5%", "10%")],
                 rtol=1e-12)
    assert_close([c2[k] for k in ("1%", "5%", "10%")], [g["crit_c2_T250"][k] for k in ("1%", "5%", "10%")],
                 rtol=1e-12)


def test_legacy_statarb_values_are_mackinnon_1991_not_2010():
    """ERRATA MS stale-claims clarification: the 2010 tau_inf (N 2, c) 10% value -3.04445 rounds to -3.04, not
    statarb's -3.05; the 1991 value -3.0462 does."""
    c = mackinnon_crit(regression="c", n_vars=2)
    assert_close(round(c["10%"], 2), -3.04, atol=1e-12)
    assert_close(round(O.MACKINNON_1991_TAU_INF[("c", 2)]["10%"], 2), -3.05, atol=1e-12)


# --------------------------------------------------------------------------------------------- #
# R1 and input policy
# --------------------------------------------------------------------------------------------- #
def test_pvalue_r1_shapes_and_nan_propagation():
    assert isinstance(mackinnon_pvalue(-2.0), float)
    assert isinstance(mackinnon_pvalue(np.float64(-2.0)), float)
    assert isinstance(mackinnon_pvalue(np.array(-2.0)), float)
    one = mackinnon_pvalue(np.array([-2.0]))
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    grid = mackinnon_pvalue(np.full((2, 3), -2.5), regression="ct")
    assert grid.shape == (2, 3)
    out = mackinnon_pvalue(np.array([-3.0, np.nan, 0.5]))
    assert np.isnan(out[1]) and np.isfinite(out[[0, 2]]).all()
    assert math.isnan(mackinnon_pvalue(float("nan")))
    assert_close(mackinnon_pvalue(-3), mackinnon_pvalue(-3.0), rtol=1e-15)


@pytest.mark.parametrize("kwargs, name", [
    (dict(regression="nc"), "regression"),
    (dict(regression="ctt"), "regression"),
    (dict(regression=None), "regression"),
    (dict(regression="n", n_vars=2), "n_vars"),
    (dict(n_vars=3), "n_vars"),
    (dict(n_vars=0), "n_vars"),
    (dict(n_vars=True), "n_vars"),
    (dict(n_vars=1.0), "n_vars"),
])
def test_pvalue_and_crit_refuse_unsupported_tables(kwargs, name):
    with pytest.raises(ValueError, match=name):
        mackinnon_pvalue(-2.0, **kwargs)
    with pytest.raises(ValueError, match=name):
        mackinnon_crit(**kwargs)


@pytest.mark.parametrize("stat", [np.inf, -np.inf, np.array([1.0, -np.inf]), True, None, "x", 1j])
def test_pvalue_refuses_inf_bool_and_non_numeric(stat):
    with pytest.raises(ValueError, match="stat"):
        mackinnon_pvalue(stat)


@pytest.mark.parametrize("nobs", [0, -5, np.nan, -np.inf, True, "250", None, 0.0])
def test_crit_refuses_bad_nobs(nobs):
    with pytest.raises(ValueError, match="nobs"):
        mackinnon_crit(nobs=nobs)


def test_positional_misuse_is_refused():
    with pytest.raises(TypeError):
        mackinnon_pvalue(-2.0, "c")  # type: ignore[misc]
    with pytest.raises(TypeError):
        mackinnon_crit("c")  # type: ignore[misc]


# --------------------------------------------------------------------------------------------- #
# Monte Carlo (the oracle's vectorized null generators; the library's surfaces evaluated on them)
# --------------------------------------------------------------------------------------------- #
MC_TAUS = np.arange(-4.5, 1.0001, 0.25)


def _mc_stats(table, reps, rng, chunk=4000):
    reg, N = table
    parts = [O.df_tstats(reg, 500, chunk, rng) if N == 1 else O.eg_tstats(500, chunk, rng, trend=reg)
             for _ in range(reps // chunk)]
    return np.concatenate(parts)


def _p_gap(st, table):
    reg, N = table
    p_lib = mackinnon_pvalue(MC_TAUS, regression=reg, n_vars=N)
    p_mc = np.array([np.mean(st <= t) for t in MC_TAUS])
    return float(np.max(np.abs(p_lib - p_mc)))


def _crit_inside_quantile_band(st, table, n_cells):
    reg, N = table
    crit = mackinnon_crit(regression=reg, n_vars=N, nobs=500)
    z = bonferroni_z(n_cells, 0.01)
    M = st.size
    for lev, q in (("1%", 0.01), ("5%", 0.05), ("10%", 0.10)):
        s = math.sqrt(q * (1.0 - q) / M)
        lo, hi = np.quantile(st, [q - z * s, q + z * s])
        assert lo <= crit[lev] <= hi, (table, lev, lo, crit[lev], hi)


@pytest.mark.parametrize("i", range(len(TABLES)), ids=IDS)
def test_g_mack_monte_carlo_nonslow(i):
    """20k replications at T 500 per table (independent seeds): |p - p_MC| <= 0.012 on tau in [-4.5, 1]
    (contract non-slow band) and crit(500) inside the Bonferroni quantile band (15 cells)."""
    table = TABLES[i]
    st = _mc_stats(table, 20_000, independent_seeds(len(TABLES), base=20261126)[i])
    assert _p_gap(st, table) <= 0.012, table
    _crit_inside_quantile_band(st, table, 3 * len(TABLES))


@pytest.mark.slow
@pytest.mark.parametrize("i", range(len(TABLES)), ids=IDS)
def test_g_mack_monte_carlo_slow(i):
    """200k replications at T 500: |p - p_MC| <= 0.005 (0.0075 for (n, 1), the surface's own accuracy near
    tau* = -1.04, measured 0.0060-0.0061 at G0-econ) and crit(500) inside the Bonferroni quantile band."""
    table = TABLES[i]
    st = _mc_stats(table, 200_000, independent_seeds(2 * len(TABLES), base=20261126)[len(TABLES) + i])
    band = 0.0075 if table == ("n", 1) else 0.005
    gap = _p_gap(st, table)
    print(f"G-MACK MC {table}: max |p - p_MC| = {gap:.4f} (band {band})")
    assert gap <= band, table
    _crit_inside_quantile_band(st, table, 3 * len(TABLES))
