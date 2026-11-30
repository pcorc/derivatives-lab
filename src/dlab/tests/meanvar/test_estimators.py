"""MV-G2 and MV-G3: sample moments of a return panel and the explicit annualization.

MV-G2 (numpy; rtol 1e-12): ``from_returns`` μ, Σ vs ``np.mean`` / ``np.cov`` (ddof honoured); N 5, T 4 / 5 / 6 →
rank 3 / 4 / 5 for ddof 0 and 1 (ERRATA MK-14 and its Phase 6 refinement: singular_by_size = T ≤ N); the
``psd_policy="clip_warn"`` record; a percent panel raises. MV-G3 (closed form; rtol 1e-12): m 4e-4, s .01, k 252 →
linear .1008 / .0252, compound 0.10603311665110604 / 0.031192247903151126 (ERRATA MK-10), recomputed by the oracle
in exact rational arithmetic (review R2-5: the contract's drafting digits 0.10603311665109372 / 0.031192247903120363
came from the cancelling float form and are 9.9e-13 off).

Sources: Phase 8 contract §0.3 MV2, §4.2 MV-G2, MV-G3; catalog MK.C02, MK.C03, MK.C05; ERRATA MK-10, MK-14.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.meanvar.estimators import annualize
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


def _panel(T=60, N=4, seed=11, scale=0.01):
    return np.random.default_rng(seed).normal(0.0005, scale, (T, N))


@pytest.mark.parametrize("ddof", [0, 1])
def test_from_returns_matches_numpy_mean_and_cov(ddof):
    R = _panel()
    inp = MeanVarInputs.from_returns(R, ddof=ddof)
    assert_close(inp.mu, R.mean(axis=0), rtol=1e-12)
    assert_close(inp.sigma, np.cov(R, rowvar=False, ddof=ddof), rtol=1e-12)
    assert inp.diagnostics["ddof"] == ddof and inp.diagnostics["T"] == 60 and inp.diagnostics["N"] == 4
    assert np.array_equal(inp.returns, R)
    assert inp.measure == "P"


@pytest.mark.parametrize("T, rank", [(4, 3), (5, 4), (6, 5)])
@pytest.mark.parametrize("ddof", [0, 1])
def test_rank_and_singular_by_size_mk14(T, rank, ddof):
    R = 0.01 * np.random.default_rng(7).standard_normal((T, 5))       # the oracle's panel, decimal-scaled
    inp = MeanVarInputs.from_returns(R, ddof=ddof)
    assert inp.diagnostics["rank"] == rank == om.sample_cov_rank(T, 5, ddof)
    assert inp.diagnostics["sample_rank"] == rank
    assert inp.diagnostics["singular_by_size"] is (T <= 5)


def test_log_returns_are_converted_with_expm1_and_recorded():
    L = _panel(scale=0.02)
    inp = MeanVarInputs.from_returns(L, kind="log")
    simple = np.expm1(L)
    assert_close(inp.mu, simple.mean(axis=0), rtol=1e-13)
    assert_close(inp.sigma, np.cov(simple, rowvar=False), rtol=1e-12)
    assert "expm1" in inp.diagnostics["kind_conversion"]
    assert MeanVarInputs.from_returns(L).diagnostics["kind_conversion"] is None


def test_missing_rows_raise_or_are_dropped_and_counted():
    R = _panel()
    R[[3, 17], 1] = np.nan
    with pytest.raises(ValueError, match="returns holds NaN"):
        MeanVarInputs.from_returns(R)
    inp = MeanVarInputs.from_returns(R, missing="drop")
    keep = np.delete(R, [3, 17], axis=0)
    assert_close(inp.mu, keep.mean(axis=0), rtol=1e-12)
    assert inp.diagnostics["n_dropped"] == 2 and tuple(inp.diagnostics["dropped_rows"]) == (3, 17)
    with pytest.raises(ValueError, match="missing"):
        MeanVarInputs.from_returns(R, missing="ffill")


def test_percent_panel_raises_unless_allow_large():
    R = 100.0 * _panel()
    with pytest.raises(ValueError, match="returns must be decimal"):
        MeanVarInputs.from_returns(R)
    inp = MeanVarInputs.from_returns(R, allow_large=True)
    assert_close(inp.mu, R.mean(axis=0), rtol=1e-12)


@pytest.mark.parametrize("bad", [np.zeros(10), np.zeros((10, 0)), np.zeros((1, 3)), [[True, False]] * 5,
                                 np.array([[0.01, np.inf], [0.0, 0.01]])])
def test_from_returns_refuses_bad_panels(bad):
    with pytest.raises(ValueError, match="returns"):
        MeanVarInputs.from_returns(bad)


def test_return_series_is_refused():
    days = np.array(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"], dtype="datetime64[D]")
    rs = ReturnSeries(days, [0.01, -0.02, 0.0, 0.005])
    with pytest.raises(ValueError, match="ReturnSeries"):
        MeanVarInputs.from_returns(rs)


def test_clip_warn_records_the_psd_repair_and_raise_refuses():
    mu = np.array([0.05, 0.06, 0.07])
    S = np.array([[0.04, 0.05, 0.0], [0.05, 0.04, 0.0], [0.0, 0.0, 0.04]])
    with pytest.raises(ValueError, match="psd_repair"):
        MeanVarInputs.from_moments(mu, S, psd_policy="raise")
    inp = MeanVarInputs.from_moments(mu, S, psd_policy="clip_warn")
    rec = inp.diagnostics["psd_repair"]
    assert rec["triggered"] is True and rec["n_clipped"] == 1
    assert_close(rec["min_eig"], -0.01, rtol=1e-12)
    assert "not positive semi-definite" in inp.diagnostics["warnings"][0]
    assert np.linalg.eigvalsh(inp.sigma)[0] >= -1e-15
    floor = MeanVarInputs.from_moments(mu, S, psd_policy="clip_warn", psd_floor=1e-4)
    assert_close(np.linalg.eigvalsh(floor.sigma)[0], 1e-4, rtol=1e-10)
    with pytest.raises(ValueError, match="psd_floor"):
        MeanVarInputs.from_moments(mu, S, psd_floor=1e-4)
    with pytest.raises(ValueError, match="psd_policy"):
        MeanVarInputs.from_moments(mu, S, psd_policy="nearest")


def test_clip_warn_on_a_psd_sample_is_a_no_op_record():
    R = _panel()
    inp = MeanVarInputs.from_returns(R, psd_policy="clip_warn")
    assert inp.diagnostics["psd_repair"]["triggered"] is False
    assert "warnings" not in inp.diagnostics
    assert_close(inp.sigma, np.cov(R, rowvar=False), rtol=1e-12)


def test_annualize_scalar_mk10_golden():
    g = om.recompute_golden("MV-G3")
    lm, lv = annualize(4e-4, 0.01 ** 2, 252, method="linear")
    cm, cv = annualize(4e-4, 0.01 ** 2, 252, method="compound")
    assert isinstance(lm, float) and isinstance(cv, float)
    assert_close([lm, lv, cm, cv], [g["linear_E"], g["linear_V"], g["compound_E"], g["compound_V"]], rtol=1e-12)
    # exact MV-G3 (Fraction arithmetic; review R2-5: the drafting golden 0.031192247903120363 is 9.9e-13 off)
    assert_close([cm, cv], [0.10603311665110604, 0.031192247903151126], rtol=1e-12)


def test_annualize_matrix_matches_the_oracle():
    mu, S = om.universe("U4")
    md, Sd = mu / 252.0, S / 252.0
    # ground truth: exact rational arithmetic (review R2-5); the oracle's annualize_compound is exact too since
    # the integrator's cross-area fix (it used to evaluate the cancelling power difference, ~2e-12 off)
    from dlab.tests.meanvar.test_annualize_exact import _exact

    em, eS = _exact(md, Sd, 252)
    om_m, om_S = om.annualize_compound(md, Sd, 252)
    assert_close(om_m, em, rtol=1e-12)
    assert_close(om_S, eS, rtol=1e-12)
    am, aS = annualize(md, Sd, 252, method="compound")
    assert_close(am, em, rtol=1e-12)
    assert_close(aS, eS, rtol=1e-12)
    lm, lS = annualize(md, Sd, 252, method="linear")
    assert_close(lm, mu, rtol=1e-14)
    assert_close(lS, S, rtol=1e-14)


def test_annualize_has_no_default_method_and_validates():
    with pytest.raises(TypeError):
        annualize(4e-4, 1e-4, 252)                         # noqa: the keyword is required (MK-10)
    with pytest.raises(ValueError, match="method"):
        annualize(4e-4, 1e-4, 252, method="sqrt")
    with pytest.raises(ValueError, match="k"):
        annualize(4e-4, 1e-4, 2.5, method="compound")
    with pytest.raises(ValueError, match="k"):
        annualize(4e-4, 1e-4, 0, method="linear")
    with pytest.raises(ValueError, match="sigma"):
        annualize(np.zeros(3), np.zeros((2, 2)), 4, method="linear")
    with pytest.raises(ValueError, match="mu"):
        annualize(-1.5, 1e-4, 4, method="compound")
