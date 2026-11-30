"""Merton fits (contract §5.2 rows FT-G6, "variance-matched start (FT3)", "Merton smile shape (MS-37)";
ERRATA MS-04, MS-37; catalog MS.C18).

Quotes: the independent ``_p7_oracle.calib`` Merton series + bisection IVs (S 100, r 3%, q 1%; τ .25 /
.5 / 1; K/F = .80, .85, …, 1.20; OTM; 27 quotes), never the code under test. ``structures.pricing`` is
imported **in this test only** for the variance-matched wiring check; ``calibration/merton.py`` itself
must not import ``dlab.structures`` at any level (AST scan)."""
from __future__ import annotations

import ast
import json
import math
import pathlib

import numpy as np
import pytest

from dlab.calibration import merton as cm
from dlab.calibration.least_squares import CalibrationResult, IdentifiabilityWarning, SliceFits
from dlab.calibration.merton import (MERTON_BOUNDS, MertonFit, fit_merton, jump_mean_multiplier, merton_model,
                                     merton_start)
from dlab.models import merton as merton_engine
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_harness_merton import ASOF, quotes_from

NAMES = oc.MERTON_NAMES
SET_A = np.array(oc.MERTON_SET_A)
SET_B = np.array(oc.MERTON_SET_B)


def set_quotes(truth=oc.MERTON_SET_A, design=None, weights="vega", **kw):
    d = oc.design_set_a() if design is None else design
    kw.setdefault("asof", ASOF)
    kw.setdefault("snapshot_id", "oracle:merton")
    return d, quotes_from(d, oc.merton_quotes(tuple(truth), d).iv, weights, **kw)


def _vec(m):
    return np.array([m[n] for n in NAMES])


@pytest.fixture(scope="module")
def set_a_fit():
    d, q = set_quotes()
    return d, q, fit_merton(q)


# --------------------------------------------------------------------------------------------- #
# FT-G6
# --------------------------------------------------------------------------------------------- #
def test_ftg6_set_a_every_start_recovers_the_truth(set_a_fit):
    """Variance-matched start + 5 LHS starts of seed 0: each start recovers Set A (atol 1e-6; measured
    ≤ 7e-13 relative); model IVs at the quotes equal the oracle IVs (atol 1e-9)."""
    d, q, fit = set_a_fit
    assert isinstance(fit, MertonFit) and isinstance(fit.result, CalibrationResult)
    assert [s.kind for s in fit.result.starts] == ["seed"] + ["lhs"] * 5
    for s in fit.result.starts:
        assert_close(np.asarray(s.x), SET_A, atol=1e-6, label=f"start {s.index} ({s.kind})")
    assert_close(_vec(fit.params), SET_A, atol=1e-6)
    assert_close(np.asarray(fit.result.model_iv), np.asarray(q.iv), atol=1e-9)
    assert_close(fit.model_smile(np.asarray(q.K), np.asarray(q.tau)), np.asarray(q.iv), atol=1e-9)


def test_ftg6_oracle_atm_ivs_and_start(set_a_fit):
    """The oracle ATM IVs at K = F per slice (documentation goldens 0.17759 / 0.18279 / 0.18689) and the
    start's σ_ATM (median slice τ .5) equal to the oracle's IV at K = F."""
    d, q, fit = set_a_fit
    atm = [float(oc.merton_quotes(oc.MERTON_SET_A, oc.design_set_a((t,), (1.0,))).iv[0]) for t in (0.25, 0.5, 1.0)]
    assert_close(atm, [0.17759248326069704, 0.1827890743290332, 0.1868924109234577], atol=1e-9)
    assert fit.start["tau_atm"] == 0.5
    assert_close(fit.start["sigma_atm"], atm[1], rtol=1e-12)


def test_ftg6_set_b_codearmo():
    """CodeArmo set B (σ .2, λ 1, μ_J 0, δ .3; MS-04) on the Set A design (atol 1e-6)."""
    _, q = set_quotes(oc.MERTON_SET_B)
    with pytest.warns(IdentifiabilityWarning):           # joint cond_n ≈ 104 > COND_WARN (vega weights)
        fit = fit_merton(q, n_starts=2)
    assert_close(_vec(fit.params), SET_B, atol=1e-6)
    assert_close(fit.jump_mean_multiplier, math.exp(0.0 + 0.5 * 0.3**2), rtol=1e-6)


def test_jump_mean_multiplier():
    """m = e^{μ_J + δ²/2} (bug #13: μ_J is the log-jump mean, not m − 1); alias of m_from_mu_j."""
    for mu, d in ((-0.10, 0.15), (0.0, 0.3), (0.2, 0.0)):
        assert_close(jump_mean_multiplier(mu, d), math.exp(mu + 0.5 * d * d), rtol=1e-15)
        assert_close(jump_mean_multiplier(mu, d), merton_engine.m_from_mu_j(mu, d), rtol=1e-15)
    assert isinstance(jump_mean_multiplier(-0.1, 0.15), float)
    for bad, name in (((math.inf, 0.1), "mu_j"), ((0.0, math.nan), "delta"), ((0.0, -0.1), "delta"),
                      ((True, 0.1), "mu_j")):
        with pytest.raises(ValueError, match=name):
            jump_mean_multiplier(*bad)


# --------------------------------------------------------------------------------------------- #
# FT3 variance-matched start
# --------------------------------------------------------------------------------------------- #
def test_variance_matched_start_set_a():
    """σ_ATM 0.18278907432903 (median slice) -> σ0 0.14460928633412 (oracle formula, rtol 1e-12)."""
    _, q = set_quotes()
    st = merton_start(q)
    sigma_atm = oc.atm_iv_linear(np.log(np.asarray(q.K)[np.asarray(q.slice_id) == 1]
                                        / np.asarray(q.F)[np.asarray(q.slice_id) == 1]),
                                 np.asarray(q.iv)[np.asarray(q.slice_id) == 1])
    ref = oc.merton_variance_matched_start(sigma_atm)
    assert_close(st["sigma_atm"], sigma_atm, rtol=1e-12)
    for n in NAMES:
        assert_close(st[n], ref[n], rtol=1e-12, label=n)
    assert st["fallback"] is False and ref["fallback"] is False
    assert_close(st["sigma"], 0.14460928633412456, rtol=1e-9)


def test_median_slice_rule_even_count_takes_lower_middle():
    """Four slices: the lower middle (index 1) is the median-τ slice; ATM linear between bracketing nodes."""
    d = oc.design_set_a((0.25, 0.5, 1.0, 2.0), kf=(0.9, 0.97, 1.04, 1.1))      # k = 0 is not a node
    _, q = set_quotes(design=d)
    st = merton_start(q)
    assert st["tau_atm"] == 0.5
    sel = np.asarray(q.slice_id) == 1
    ref = oc.atm_iv_linear(np.log(np.asarray(q.K)[sel] / np.asarray(q.F)[sel]), np.asarray(q.iv)[sel])
    assert_close(st["sigma_atm"], ref, rtol=1e-12)


def test_variance_matched_floor_case():
    """σ_ATM² < λ0(μ0² + δ0²): σ0 = max(σ_ATM/2, lb_σ), fallback True, no exception."""
    d = oc.design_flat()
    q = quotes_from(d, oc.flat_quotes(d, 0.1).iv, "vega")
    st = merton_start(q)
    assert st["fallback"] is True
    assert_close(st["sigma"], max(0.5 * 0.1, MERTON_BOUNDS["sigma"][0]), rtol=1e-12)
    ref = oc.merton_variance_matched_start(st["sigma_atm"])
    assert ref["fallback"] is True and st["sigma"] == pytest.approx(ref["sigma"], rel=1e-12, abs=0.0)
    q2 = quotes_from(d, oc.flat_quotes(d, 0.012).iv, "vega")
    assert_close(merton_start(q2)["sigma"], MERTON_BOUNDS["sigma"][0], rtol=1e-15)      # lb floor


def test_wiring_variance_matched_sigma_equals_structures_formula():
    """Wiring: the local σ0 equals ``structures.pricing.variance_matched_sigma`` wherever the latter does
    not raise (imported here only)."""
    from dlab.structures.pricing import variance_matched_sigma
    d = oc.design_flat()
    for s_atm in (0.13, 0.16, 0.2, 0.35, 0.8):
        q = quotes_from(d, oc.flat_quotes(d, s_atm).iv, "vega")
        st = merton_start(q, lam0=0.4, mu_j0=-0.08, delta0=0.12)
        ref = variance_matched_sigma(st["sigma_atm"], lam=0.4, mu_j=-0.08, delta=0.12)
        assert st["fallback"] is False
        assert_close(st["sigma"], ref, rtol=1e-14, label=f"sigma_atm {s_atm}")


def test_merton_module_never_imports_structures():
    path = pathlib.Path(cm.__file__)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            assert "structures" not in mod, (node.lineno, mod)
            assert all("structures" not in a.name for a in node.names), node.lineno
        elif isinstance(node, ast.Import):
            assert all("structures" not in a.name for a in node.names), node.lineno


def test_merton_start_validation():
    _, q = set_quotes()
    with pytest.raises(ValueError, match="quotes"):
        merton_start([0.2])
    with pytest.raises(ValueError, match="lam0"):
        merton_start(q, lam0=-0.1)
    with pytest.raises(ValueError, match="delta0"):
        merton_start(q, delta0=math.inf)
    with pytest.raises(ValueError, match="mu_j0"):
        merton_start(q, mu_j0=None)


# --------------------------------------------------------------------------------------------- #
# MS-37 smile shape
# --------------------------------------------------------------------------------------------- #
def test_ms37_fitted_slice_prices_convex_and_skew_negative(set_a_fit):
    """A fitted Set A slice (τ .5): call prices from the model smile are convex in K on a dense grid
    (second differences ≥ −1e-9) and the ATM skew dIV/dk is negative (μ_J < 0). No IV wing-convexity
    claim (MS-37: Merton IVs are concave in the far wings)."""
    _, q, fit = set_a_fit
    tau = 0.5
    F = fit.forward(tau)
    DF = math.exp(-0.03 * tau)
    K = np.linspace(F * math.exp(-0.4), F * math.exp(0.4), 161)          # equal K steps
    iv = fit.model_smile(K, tau)
    assert np.isfinite(iv).all()
    c = oc.black(F, K, tau, iv, DF, True)
    d2 = c[2:] - 2.0 * c[1:-1] + c[:-2]
    assert d2.min() >= -1e-9
    h = 1e-3
    skew = (fit.model_smile(F * math.exp(h), tau) - fit.model_smile(F * math.exp(-h), tau)) / (2 * h)
    assert skew < 0.0 and fit.params["mu_j"] < 0.0


def test_ms37_oracle_table_documented():
    """The MS-37 set-B table (T .1) recomputed by the oracle: second differences −6.50e-3 / −5.88e-3 /
    +2.55e-2 (documentation; the adapter docstring carries the same numbers)."""
    tab = oc.merton_smile_table()
    assert_close([r["d2"] for r in tab["rows"]], [-6.50e-3, -5.88e-3, 2.55e-2], rtol=2e-3)   # 3 digits
    doc = cm.__doc__
    assert "−6.50e-3" in doc and "−5.88e-3" in doc and "+2.55e-2" in doc


# --------------------------------------------------------------------------------------------- #
# MertonFit fields, scopes, warm start, persistence, validation
# --------------------------------------------------------------------------------------------- #
def test_merton_fit_fields_and_record(set_a_fit):
    _, q, fit = set_a_fit
    assert fit.measure == "Q-model:merton" and fit.scope == "joint" and fit.slice_params == ()
    assert fit.result.measures["params"] == ("Q-model:merton",)
    assert fit.asof == q.asof and fit.snapshot_id == "oracle:merton"
    assert_close(fit.jump_mean_multiplier, math.exp(-0.10 + 0.5 * 0.15**2), rtol=1e-9)
    assert fit.result.model is not None and fit.result.model.model_id == "merton"
    assert_close(fit.forward(0.25), float(np.asarray(q.F)[0]), rtol=1e-15)
    rec = json.loads(json.dumps(fit.to_record()))
    assert rec["record_type"] == "MertonFit" and rec["measure"] == "Q-model:merton"
    assert rec["start"]["fallback"] is False
    assert_close([rec["params"][n] for n in NAMES], _vec(fit.params), rtol=1e-15)
    with pytest.raises(Exception):
        fit.scope = "per_slice"


def test_merton_per_slice_scope():
    """FT1: per-slice available with diagnostics: one result per slice, Set A recovered on each (from the
    per-slice variance-matched seed + one LHS start)."""
    _, q = set_quotes()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)        # tau 1: cond_n 329 > COND_WARN
        fit = fit_merton(q, scope="per_slice", n_starts=1)
    assert isinstance(fit.result, SliceFits) and fit.params is None and fit.jump_mean_multiplier is None
    assert len(fit.slice_params) == 3
    for sp in fit.slice_params:
        assert_close(_vec(sp), SET_A, atol=1e-5)
    assert isinstance(fit.identified, np.ndarray) and not fit.identified.flags.writeable
    assert len(fit.diagnostics["slice_jump_mean_multiplier"]) == 3


def test_merton_warm_start_and_x0(set_a_fit):
    _, q, fit = set_a_fit
    w = fit_merton(q, warm_start=fit, n_starts=0)
    assert [s.kind for s in w.result.starts] == ["warm"]
    assert_close(_vec(w.params), _vec(fit.params), rtol=1e-8)
    x = fit_merton(q, x0=dict(zip(NAMES, SET_A * 1.1)), n_starts=0)
    assert [s.kind for s in x.result.starts] == ["x0"]
    assert_close(_vec(x.params), SET_A, atol=1e-6)


def test_merton_model_spec_and_validation():
    spec = merton_model()
    assert spec.model_id == "merton" and spec.param_names == NAMES
    assert dict(spec.bounds) == {"sigma": (0.01, 2.0), "lam": (0.0, 5.0), "mu_j": (-1.0, 1.0),
                                 "delta": (0.01, 1.0)}
    _, q = set_quotes()
    assert set(spec.seed(q)) == set(NAMES)
    with pytest.raises(ValueError, match="quotes"):
        fit_merton(None)
    with pytest.raises(ValueError, match="scope"):
        fit_merton(q, scope="both")
    with pytest.raises(ValueError, match="bounds"):
        fit_merton(q, bounds={"lam": (1.0, 0.0)})
    with pytest.raises(ValueError, match="se"):
        fit_merton(q, se="robust")
