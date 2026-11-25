"""``dlab.econometrics.covariance.long_run_cov`` and ``nw_lags`` (Phase 6 contract §0.3 EC4, §2.2, §2.4;
gate G1a).

Equations: Ω = Γ0 + Σ_{l=1}^{L} w_l (Γ_l + Γ_l'), Γ_l = (1/n) Σ_{t=l+1}^{n} z_t z_{t−l}' (z demeaned unless
``demean=False``), Bartlett w_l = 1 − l/(L + 1), uniform w_l = 1. A uniform-kernel value that is not PSD (a
matrix) or not positive (a scalar) is reported with ``psd=False``, never floored (EC4). Lag rules: NW (1994)
⌊4(n/100)^{2/9}⌋, Stock-Watson ⌊0.75 n^{1/3}⌋, Schwert ⌊12(n/100)^{1/4}⌋, all in exact integer arithmetic.

Goldens: G-COV long-run covariance at L 3 and the lrv(x0 − x1) identity (contract §2.4), G-NWLAGS (exact
integers), recomputed with ``_p6_oracle.econ`` (``long_run_cov`` matrix form, ``long_run_cov_loop`` double
loop, ``nw_lags`` exact integers); the L = 0 demeaned value is also checked against ``np.cov(ddof=0)``.
Every literal float formula ``⌊0.75 n ** (1/3)⌋`` misrounds at n = (4m)³ (64, 512, …); the exact form does not.

Sources: Phase 6 contract §0.3 EC3, EC4, §2.2, §2.4; Newey and West (1994); Stock and Watson (2007);
Schwert (1989); catalog GV.C09, MK.C03 (substrate).
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.econometrics.covariance import LongRunCov, long_run_cov, nw_lags
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ

PANEL = econ.fixture_cov_panel()


def _mtol(m: np.ndarray, rtol: float = 1e-12) -> dict:
    return {"rtol": rtol, "atol": rtol * 1e-2 * float(np.max(np.abs(m)))}


def test_g_cov_long_run_cov_bartlett_lag3():
    res = long_run_cov(PANEL, 3)
    o = econ.long_run_cov(PANEL, 3, kernel="bartlett", demean=True)
    assert_close(res.value, o, **_mtol(o))
    assert_close(res.value, econ.long_run_cov_loop(PANEL, 3, kernel="bartlett", demean=True), **_mtol(o))
    assert res.lags == 3 and res.kernel == "bartlett" and res.n == 30 and res.demeaned is True
    assert res.psd is True
    assert_close(res.min_eig, float(np.linalg.eigvalsh(o)[0]), rtol=1e-10)


def test_g_cov_difference_identity():
    """lrv(x0 − x1) = Ω00 + Ω11 − 2Ω01 (a linear combination of the columns, the same kernel)."""
    om = long_run_cov(PANEL, 3).value
    d = long_run_cov(PANEL[:, 0] - PANEL[:, 1], 3)
    assert type(d.value) is float
    assert_close(d.value, om[0, 0] + om[1, 1] - 2.0 * om[0, 1], rtol=1e-13)
    assert_close(d.value, econ.long_run_cov(PANEL[:, 0] - PANEL[:, 1], 3), rtol=1e-12)


@pytest.mark.parametrize("kernel", ["bartlett", "uniform"])
@pytest.mark.parametrize("demean", [True, False])
@pytest.mark.parametrize("L", [0, 1, 4, 29])
def test_matches_the_double_loop_oracle(kernel, demean, L):
    """rtol 1e-12 plus an atol at 1e-13 of the data scale max|Γ0|: the uniform kernel at L = n − 1 on
    demeaned data sums every cross product, (Σz)(Σz)' = 0, so both routes return pure rounding (≈ 1e-20)."""
    scale = float(np.max(np.abs(PANEL.T @ PANEL))) / PANEL.shape[0]
    res = long_run_cov(PANEL, L, kernel=kernel, demean=demean)
    o = econ.long_run_cov_loop(PANEL, L, kernel=kernel, demean=demean)
    assert_close(res.value, o, rtol=1e-12, atol=1e-13 * scale)
    one = long_run_cov(PANEL[:, 2], L, kernel=kernel, demean=demean)
    assert_close(one.value, econ.long_run_cov_loop(PANEL[:, 2], L, kernel=kernel, demean=demean),
                 rtol=1e-12, atol=1e-13 * scale)


def test_lag_zero_is_the_population_sample_covariance():
    assert_close(long_run_cov(PANEL, 0).value, np.cov(PANEL, rowvar=False, ddof=0), rtol=1e-13)


def test_uniform_kernel_not_psd_is_reported_not_floored():
    """An alternating column makes Γ1 ≈ −Γ0, so the uniform Ω has a negative eigenvalue (2×2) and the
    scalar a negative value; Bartlett stays PSD on the same data."""
    t = np.arange(1, 41, dtype=float)
    Z = np.column_stack([(-1.0) ** t, 0.3 * np.cos(0.4 * t)])
    o = econ.long_run_cov(Z, 1, kernel="uniform", demean=True)
    assert np.linalg.eigvalsh(o)[0] < 0.0          # fixture sanity, from the oracle
    res = long_run_cov(Z, 1, kernel="uniform")
    assert res.psd is False and res.min_eig < 0.0
    assert_close(res.value, o, **_mtol(o))
    s = long_run_cov(Z[:, 0], 1, kernel="uniform")
    assert s.psd is False and s.value < 0.0
    assert_close(s.min_eig, s.value, rtol=1e-15)
    assert_close(s.value, econ.long_run_cov(Z[:, 0], 1, kernel="uniform"), rtol=1e-12)
    assert long_run_cov(Z, 1).psd is True           # Bartlett


def test_scalar_psd_means_positive():
    """For a 1-D series ``psd`` is the usable-variance flag value > 0 (a demeaned constant gives 0)."""
    z = long_run_cov(np.full(10, 3.0), 2)
    assert_close(z.value, 0.0, atol=1e-300)
    assert z.psd is False


def test_result_object_contract():
    res = long_run_cov(PANEL, 2)
    assert isinstance(res, LongRunCov)
    assert LongRunCov.__dataclass_params__.frozen and not LongRunCov.__dataclass_params__.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.psd = False
    assert not res.value.flags.writeable and res.value.shape == (3, 3)
    assert type(res.min_eig) is float and type(res.lags) is int and type(res.n) is int
    assert res.measure == "P"
    for name in ("value", "min_eig", "lags", "n"):
        assert name in res.units
    with pytest.raises(TypeError):
        res.diagnostics["x"] = 1
    assert_close(res.diagnostics["weights"], [1.0, 2.0 / 3.0, 1.0 / 3.0], rtol=1e-15)
    one = long_run_cov(PANEL[:, 0], 2)
    assert type(one.value) is float and type(one.min_eig) is float
    assert long_run_cov(PANEL, 2, measure="Q").measure == "Q"


def test_series_input_inherits_the_label():
    from dlab.data import ReturnSeries

    dates = np.datetime64("2026-01-01") + np.arange(30)
    rs = ReturnSeries(dates, PANEL[:, 0], measure="Q")
    res = long_run_cov(rs, 2)
    assert res.measure == "Q"
    assert_close(res.value, long_run_cov(PANEL[:, 0], 2).value, rtol=1e-15)


@pytest.mark.parametrize("args, kw, name", [
    ((PANEL, 30), {}, "lags"),
    ((PANEL, -1), {}, "lags"),
    ((PANEL, True), {}, "lags"),
    ((PANEL, 1.5), {}, "lags"),
    ((PANEL, 2), {"kernel": "parzen"}, "kernel"),
    ((PANEL, 2), {"demean": "yes"}, "demean"),
    ((np.where(PANEL > 0.009, np.nan, PANEL), 2), {}, "Z"),
    ((np.where(PANEL > 0.009, np.inf, PANEL), 2), {}, "Z"),
    ((PANEL[:1], 0), {}, "Z"),
    ((PANEL.reshape(30, 3, 1), 1), {}, "Z"),
    ((PANEL > 0, 1), {}, "Z"),
    ((PANEL, 2), {"measure": "R"}, "measure"),
])
def test_refusals_name_the_argument(args, kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        long_run_cov(*args, **kw)


# --------------------------------------------------------------------------------------------- #
# nw_lags
# --------------------------------------------------------------------------------------------- #
G_N = (20, 100, 252, 500, 1000, 2500, 5000)


@pytest.mark.parametrize("rule, table", [
    ("nw1994", (2, 4, 4, 5, 6, 8, 9)),
    ("sw", (2, 3, 4, 5, 7, 10, 12)),
    ("schwert", (8, 12, 15, 17, 21, 26, 31)),
])
def test_g_nwlags_table(rule, table):
    got = tuple(nw_lags(n, rule) for n in G_N)
    assert got == tuple(econ.nw_lags(n, rule) for n in G_N) == table
    assert all(type(v) is int for v in got)


def test_default_rule_is_nw1994():
    assert nw_lags(252) == nw_lags(252, "nw1994") == 4


@pytest.mark.parametrize("rule", ["nw1994", "sw", "schwert"])
def test_exact_integer_form_over_a_sweep(rule):
    ns = np.r_[np.arange(1, 3001), [4096, 8000, 13824, 10 ** 6, 10 ** 9]]
    assert [nw_lags(int(n), rule) for n in ns] == [econ.nw_lags(int(n), rule) for n in ns]


def test_stock_watson_at_perfect_cubes_of_four_m():
    """0.75·(4m) = 3m exactly, but the floating n ** (1/3) at n = (4m)³ rounds below 4m."""
    assert nw_lags(64, "sw") == 3 and nw_lags(512, "sw") == 6 and nw_lags(1728, "sw") == 9
    assert nw_lags(63, "sw") == 2 and nw_lags(511, "sw") == 5
    assert econ.nw_lags_float(64, "sw") == 2       # the literal formula's misrounding (documentation)
    assert math.floor(0.75 * 64 ** (1.0 / 3.0)) == 2


@pytest.mark.parametrize("n, rule, name", [
    (0, "nw1994", "n"), (-5, "sw", "n"), (10.0, "nw1994", "n"), (True, "nw1994", "n"),
    ("100", "nw1994", "n"), (100, "andrews", "rule"),
])
def test_nw_lags_refusals(n, rule, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        nw_lags(n, rule)


def test_nw_lags_accepts_numpy_integers():
    assert nw_lags(np.int64(500)) == 5
