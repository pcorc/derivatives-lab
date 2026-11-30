"""Joint Heston fits (contract §5.2 rows FT-G1, FT-G2, "seed rule (FT3)", "HP-33 policy"; ERRATA HP-30,
HP-33, MS-02).

Noise-free quotes come from the independent ``_p7_oracle.calib`` Lewis pricer + bisection IVs, never from
the code under test. The FT-G1 truth (κ 1.5, θ .04, ξ .6, ρ −.7, v0 .03) and the FT-G2 truth violate Feller
(margins −0.24 / −0.09), so every fit of them emits exactly one ``FellerWarning`` (FT6).

``heston_quotes`` / ``start_from`` / ``fit_quiet`` are shared with the other B4 test files (imported by
name)."""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from dlab.calibration import least_squares as ls
from dlab.calibration.heston import (HESTON_BOUNDS, HESTON_BOUNDS_EQUITY, HestonFit, fit_heston, heston_model,
                                     heston_seed)
from dlab.calibration.least_squares import CalibrationResult, IdentifiabilityWarning, QuoteSet
from dlab.models.heston import FellerWarning, HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.calibration.test_harness_merton import ASOF, quotes_from

NAMES = oc.HESTON_NAMES
TRUTH = np.array(oc.HESTON_TRUTH)
FTG2_TRUTH = np.array(oc.HESTON_FTG2_TRUTH)
NEAR = np.array([1.05, 0.95, 1.05, 0.95, 1.05])          # contract FT-G1 non-slow start factors


def heston_quotes(design, truth=oc.HESTON_TRUTH, weights="vega", noise=None, **kw) -> QuoteSet:
    """Oracle (Lewis + bisection) IVs on ``design``, optionally plus additive IV noise."""
    iv = np.asarray(oc.heston_quotes(tuple(truth), design).iv, float)
    if noise is not None:
        iv = iv + noise
    kw.setdefault("asof", ASOF)
    kw.setdefault("snapshot_id", "oracle:heston")
    return quotes_from(design, iv, weights, **kw)


def start_from(x, factors=None) -> dict[str, float]:
    x = np.asarray(x, float) * (1.0 if factors is None else np.asarray(factors, float))
    return dict(zip(NAMES, x.tolist()))


def fit_quiet(quotes, **kw) -> HestonFit:
    """fit_heston with Feller / identifiability warnings silenced (tests that do not assert them)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FellerWarning)
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        return fit_heston(quotes, **kw)


def _vec(p: HestonParams) -> np.ndarray:
    return np.array([getattr(p, n) for n in NAMES])


# --------------------------------------------------------------------------------------------- #
# FT-G1
# --------------------------------------------------------------------------------------------- #
def test_ftg1_two_slices_from_near_truth():
    """Non-slow FT-G1: slices (.25, 1), one start at truth × (1.05, .95, 1.05, .95, 1.05) (n_starts=0)."""
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    with pytest.warns(FellerWarning) as rec:
        fit = fit_heston(q, x0=start_from(TRUTH, NEAR), n_starts=0)
    assert sum(isinstance(w.message, FellerWarning) for w in rec) == 1
    assert isinstance(fit, HestonFit) and isinstance(fit.result, CalibrationResult)
    assert [s.kind for s in fit.result.starts] == ["x0"]
    assert isinstance(fit.params, HestonParams) and fit.params.measure == "Q-model:heston"
    assert_close(_vec(fit.params), TRUTH, rtol=1e-6)
    assert fit.result.rmse_iv < 1e-9
    assert fit.scope == "joint" and fit.free == NAMES and fit.slice_params == ()
    assert fit.feller_ok is False and fit.feller_margin < 0.0
    assert_close(fit.feller_margin, 2 * 1.5 * 0.04 - 0.36, rtol=1e-6)
    assert "feller_violated" in fit.warnings


@pytest.mark.slow
def test_ftg1_five_slices_lhs_multistart():
    """FT-G1: 5 slices × 11 strikes, HP bounds, model seed + LHS seed 0 × 5 starts (≈ 8–15 s): the best start
    recovers the truth (rtol 1e-6; measured 2.8e-13) with RMSE IV ≤ 1e-12."""
    q = heston_quotes(oc.design_heston())
    with pytest.warns(FellerWarning):
        fit = fit_heston(q, n_starts=5, seed=0)
    assert [s.kind for s in fit.result.starts] == ["seed"] + ["lhs"] * 5
    lb, ub = oc.HESTON_LB, oc.HESTON_UB
    lhs = oc.nudge_inside(oc.lhs_points(5, lb, ub, seed=0), lb, ub)
    assert_close(np.array([s.x0 for s in fit.result.starts[1:]]), lhs, atol=1e-15, rtol=1e-15)
    assert_close(_vec(fit.params), TRUTH, rtol=1e-6)
    assert fit.result.rmse_iv <= 1e-12


# --------------------------------------------------------------------------------------------- #
# FT-G2
# --------------------------------------------------------------------------------------------- #
def test_ftg2_second_design_from_far_start():
    """FT-G2: 5 slices × 8 strikes K = F e^{z·0.2√T}; truth (2, .04, .5, −.7, .03) from x0 = (1, .06, .8,
    −.3, .05), n_starts=0 (rtol 1e-8; measured 1.4e-13)."""
    q = heston_quotes(oc.design_ftg2(), truth=oc.HESTON_FTG2_TRUTH)
    with pytest.warns(FellerWarning):
        fit = fit_heston(q, x0=start_from([1.0, 0.06, 0.8, -0.3, 0.05]), n_starts=0)
    assert_close(_vec(fit.params), FTG2_TRUTH, rtol=1e-8)
    assert fit.identified is True


# --------------------------------------------------------------------------------------------- #
# FT3 seed rule
# --------------------------------------------------------------------------------------------- #
def test_seed_rule_v0_theta_from_atm_ivs():
    """v0 seed = shortest slice's ATM IV², θ* seed = longest slice's ATM IV² (oracle formula, rtol 1e-12);
    every seed inside the bounds; κ* seed 2."""
    d = oc.design_heston()
    q = heston_quotes(d)
    s = heston_seed(q)
    ref = oc.heston_seed_v0_theta(oc.heston_quotes(oc.HESTON_TRUTH, d))
    assert set(s) == set(NAMES)
    assert_close(s["v0"], ref["v0"], rtol=1e-12)
    assert_close(s["theta"], ref["theta"], rtol=1e-12)
    assert_close(s["kappa"], 2.0, rtol=1e-15)
    for n in NAMES:
        lb, ub = HESTON_BOUNDS[n]
        assert lb <= s[n] <= ub, n
    assert s["rho"] < 0.0                       # negative skew -> negative rho seed


def test_seed_is_the_first_start_and_clips_into_equity_bounds():
    """CH4: without x0 / warm_start the model seed is start #0; a spec built on the equity preset clips
    the seed into it (κ ≥ 0.1, ρ ≤ 0.5)."""
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    spec = heston_model(bounds=HESTON_BOUNDS_EQUITY)
    s = spec.seed(q)
    for n in NAMES:
        lb, ub = HESTON_BOUNDS_EQUITY[n]
        assert lb <= s[n] <= ub
    fit = fit_quiet(q, n_starts=0)
    assert [st.kind for st in fit.result.starts] == ["seed"]
    seed = heston_seed(q)
    assert_close(np.asarray(fit.result.starts[0].x0), [seed[n] for n in NAMES], rtol=1e-9)


# --------------------------------------------------------------------------------------------- #
# HestonFit fields, labels, delegation, persistence, warm start
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def two_slice_fit():
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    return q, fit_quiet(q, x0=start_from(TRUTH, NEAR), n_starts=0)


def test_heston_fit_fields_and_labels(two_slice_fit):
    q, fit = two_slice_fit
    assert fit.measure == "Q-model:heston"
    assert fit.result.measures["params"] == ("Q-model:heston",)
    assert fit.result.measures["market_iv"] == ("traded",)
    assert fit.asof == q.asof and fit.snapshot_id == q.snapshot_id
    assert fit.identified is True and fit.result.model_id == "heston"
    m = fit.result.diagnostics["model"]
    assert m["quad_converged"] is True and m["feller_ok"] is False
    assert_close(m["feller_margin"], fit.feller_margin, rtol=1e-15)
    assert_close(m["kappa_minus_rho_xi"], fit.params.kappa_minus_rho_xi, rtol=1e-15)
    with pytest.raises(Exception):
        fit.scope = "per_slice"                                   # frozen


def test_heston_fit_delegates_model_smile_and_forward(two_slice_fit):
    """model_smile / forward delegate to the result; at the quotes the model smile equals the oracle IVs
    (noise-free fit; atol 1e-9)."""
    q, fit = two_slice_fit
    sel = np.asarray(q.slice_id) == 1
    K = np.asarray(q.K)[sel]
    iv = fit.model_smile(K, 1.0)
    assert_close(iv, np.asarray(q.iv)[sel], atol=1e-9)
    assert_close(iv, fit.result.model_smile(K, 1.0), rtol=1e-15)
    assert_close(fit.forward(0.25), float(np.asarray(q.F)[np.asarray(q.slice_id) == 0][0]), rtol=1e-15)
    v, info = fit.model_smile(float(K[0]), 1.0, return_info=True)
    assert isinstance(v, float) and info["measure"] == "Q-model:heston"


def test_heston_fit_to_record_is_json(two_slice_fit):
    _, fit = two_slice_fit
    rec = json.loads(json.dumps(fit.to_record()))
    assert rec["record_type"] == "HestonFit" and rec["measure"] == "Q-model:heston"
    assert rec["result"]["record_type"] == "CalibrationResult"
    assert_close([rec["params"][n] for n in NAMES], _vec(fit.params), rtol=1e-15)
    assert rec["feller_ok"] is False and rec["scope"] == "joint"
    back = CalibrationResult.from_record(rec["result"], model=fit.result.model)
    assert_close(back.x, fit.result.x, rtol=1e-15)


def test_warm_start_from_a_heston_fit(two_slice_fit):
    """CH10: a HestonFit warm start is unwrapped (.result) and runs as the only start with n_starts=0."""
    q, fit = two_slice_fit
    fit2 = fit_quiet(q, warm_start=fit, n_starts=0)
    assert [s.kind for s in fit2.result.starts] == ["warm"]
    assert_close(_vec(fit2.params), _vec(fit.params), rtol=1e-8)
    assert fit2.result.diagnostics["warm_start"]["model_id"] == "heston"


def test_x0_accepts_heston_params_as_kwargs():
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    p = HestonParams(**start_from(TRUTH, NEAR))
    fit = fit_quiet(q, x0=p.as_kwargs(), n_starts=0)
    assert_close(_vec(fit.params), TRUTH, rtol=1e-6)
    with pytest.raises(ValueError, match="x0"):
        fit_heston(q, x0=p, n_starts=0)


def test_input_validation_names_the_argument():
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    with pytest.raises(ValueError, match="quotes"):
        fit_heston({"tau": 1.0})
    with pytest.raises(ValueError, match="scope"):
        fit_heston(q, scope="global")
    with pytest.raises(ValueError, match="from_joint"):
        fit_heston(q, from_joint=object())
    with pytest.raises(ValueError, match="allow_unidentified"):
        fit_heston(q, allow_unidentified=True)
    with pytest.raises(ValueError, match="allow_unidentified"):
        fit_heston(q, scope="per_slice", allow_unidentified=1)
    with pytest.raises(ValueError, match="quad_tol"):
        heston_model(quad_tol=0.0)
    with pytest.raises(ValueError, match="fixed"):
        fit_heston(q, fixed=HestonParams(**start_from(TRUTH)))
    with pytest.raises(ValueError, match="bounds"):
        fit_heston(q, bounds={"kappa": (2.0, 1.0)})
    with pytest.raises(ValueError, match="space"):
        fit_heston(q, space="vol")


def test_bounds_override_and_fixed_in_joint_scope():
    """A partial ``bounds`` mapping overrides the named parameters (the rest stay HESTON_BOUNDS); fixed
    parameters never move in a joint fit."""
    q = heston_quotes(oc.design_heston((0.25, 1.0)))
    fit = fit_quiet(q, bounds={"kappa": (0.5, 5.0)}, fixed={"kappa": 1.5}, x0=start_from(TRUTH, NEAR),
                    n_starts=0)
    assert fit.free == ("theta", "xi", "rho", "v0")
    assert fit.params.kappa == pytest.approx(1.5, rel=1e-15, abs=0.0)
    assert_close(_vec(fit.params), TRUTH, rtol=1e-6)
    assert fit.diagnostics["bounds"]["kappa"] == [0.5, 5.0]
    assert fit.diagnostics["bounds"]["rho"] == list(HESTON_BOUNDS["rho"])


# --------------------------------------------------------------------------------------------- #
# HP-33 policy
# --------------------------------------------------------------------------------------------- #
def test_hp33_short_slice_with_worthless_wings_fits_without_error():
    """HP-33: a 7-day slice with deep-OTM strikes (oracle IVs NaN beyond the bisection band are dropped and
    counted) plus deep-OTM quotes whose model prices round to ≈ 0 / negative: the fit finishes, the
    dropped-quote counts and ``n_penalized_evals`` are reported, and nothing raises."""
    S, r, q_ = 100.0, 0.03, 0.01
    t7 = 7.0 / 365.0
    k7 = np.linspace(-0.6, 0.45, 15)
    k25 = np.linspace(-0.5, 0.3, 9)
    F7, F25 = S * math.exp((r - q_) * t7), S * math.exp((r - q_) * 0.25)
    d = oc.QuoteDesign(np.concatenate([np.full(k7.size, t7), np.full(k25.size, 0.25)]),
                       np.concatenate([F7 * np.exp(k7), F25 * np.exp(k25)]), S=S, r=r, q=q_)
    iv = np.array(oc.heston_quotes(oc.HESTON_TRUTH, d).iv, float)
    n_nan = int(np.isnan(iv).sum())
    assert n_nan > 0                                  # the design really has unpriceable wings
    # give two of the worthless wing quotes a plausible market IV: the model's ~0 price cannot match it
    wing = np.flatnonzero(np.isnan(iv))[:2]
    iv[wing] = 0.6
    q = quotes_from(d, iv, "unit", asof=ASOF)
    assert q.diagnostics["dropped_quote_counts"]["nan_iv"] == n_nan - wing.size
    fit = fit_quiet(q, x0=start_from(TRUTH), n_starts=0)
    res = fit.result
    # the planted wing quotes' model prices are ~0 / round below the bound: NaN model IV -> penalty
    # (measured: 39 penalized evaluations, codes below_lower_bound at the solution)
    assert isinstance(res.n_penalized_evals, int) and res.n_penalized_evals > 0
    assert res.penalized_at_solution and "penalized_at_solution" in res.warnings
    assert res.diagnostics["dropped_quote_counts"]["nan_iv"] == n_nan - wing.size
    assert all(math.isfinite(res.params[n]) for n in NAMES)
    assert np.isfinite(res.residuals).all()
    assert res.diagnostics["model"]["nan_model_prices"] == 0      # prices are finite; only their IVs are not


def test_harness_constants_are_shared():
    """The adapter goes through the one harness (no second optimizer): its result type and constants."""
    assert ls.DEFAULT_N_STARTS == 5
    assert dict(HESTON_BOUNDS) == {"kappa": (0.01, 20.0), "theta": (1e-4, 1.0), "xi": (0.01, 3.0),
                                   "rho": (-0.999, 0.999), "v0": (1e-4, 1.0)}
    assert dict(HESTON_BOUNDS_EQUITY)["rho"] == (-0.999, 0.5) and dict(HESTON_BOUNDS_EQUITY)["kappa"] == (0.1, 15.0)
