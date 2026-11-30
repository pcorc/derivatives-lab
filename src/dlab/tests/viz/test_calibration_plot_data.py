"""Phase 7 calibration plot data: ``dlab.viz.calibration`` (contract §10.1, §10.2 "calibration plot data and figures").

Every ``cal_*_data`` equals the library values it plots (wiring checks, rtol 1e-12: the fit result's own per-quote
arrays, ``model_smile``, ``identifiability``, ``vol.sabr.density_check``, ``vol.sabr.price``, ``box_curves`` /
``theo_deviation``) and, separately, the independent ``_p7_oracle`` values (noise-free quotes from the oracle
pricers; the oracle CH5 Jacobian and MS-34 sandwich; the oracle Hagan formula, finite-difference SABR deltas and
Breeden-Litzenberger density; the FT-G5 ``bug15_sandwich``; the oracle log-linear curve and box price). Labels,
units and read-only arrays follow contract §0.5; invalid input raises ValueError naming the argument; building
the data loads no matplotlib. No matplotlib is needed here (the figures are in ``test_calibration_figures.py``).

The fixtures (``merton_fit``, ``sabr_fit``, ``heston_qs``, ``bug15_qs``, ``box_inputs``) are imported by name by
``test_calibration_figures.py``.

Sources: Phase 7 interface contract §10.1 (viz/calibration.py), §10.2, §3, §5.2 (FT-G5), §6.2 (SB-G7, SB-G11), §8.2
(BX-G6, BX-G7), §0.5; ERRATA HP-10, HP-30, MS-09, MS-33, MS-34.
"""
from __future__ import annotations

import math
import os
import pathlib
import subprocess
import sys
import textwrap
import warnings

import numpy as np
import pytest

from dlab.calibration.heston import heston_model
from dlab.calibration.least_squares import (
    COND_WARN,
    CalibrationProblem,
    IdentifiabilityWarning,
    QuoteSet,
    identifiability,
)
from dlab.calibration.merton import fit_merton, merton_model
from dlab.calibration.sabr import fit_smile
from dlab.core.curves import DiscountCurve
from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.result import validate_measure
from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import calib as oc
from dlab.tests._p7_oracle import rates as orr
from dlab.tests._p7_oracle import sabr as osb
from dlab.viz import calibration as VC
from dlab.vol import sabr

ASOF = "2026-11-20T21:00:00Z"
MERTON_NAMES = oc.MERTON_NAMES
SET_A = dict(zip(MERTON_NAMES, oc.MERTON_SET_A))
HESTON_TRUTH = dict(zip(oc.HESTON_NAMES, oc.HESTON_TRUTH))
S2 = {"alpha": 0.03, "beta": 0.5, "rho": -0.3, "nu": 0.4}
S2_F, S2_TAUS = 0.05, (1.0, 2.0)
SB_KF = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 2.0)


# --------------------------------------------------------------------------------------------- #
# fixtures (noise-free inputs from the oracle pricers)
# --------------------------------------------------------------------------------------------- #
def quoteset(design, iv, weights="vega") -> QuoteSet:
    return QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                                right=np.where(design.call, "call", "put"), iv=iv, S=design.S, weights=weights,
                                asof=ASOF, underlying="SYN", snapshot_id="oracle")


def sabr_quotes() -> QuoteSet:
    tau = np.repeat(S2_TAUS, len(SB_KF))
    K = S2_F * np.tile(SB_KF, len(S2_TAUS))
    iv = np.array([float(osb.hagan_vol(k, S2_F, t, **S2)) for k, t in zip(K, tau)])
    return QuoteSet.from_arrays(tau=tau, K=K, F=np.full(K.size, S2_F), DF=np.ones(K.size),
                                right=np.where(K >= S2_F, "call", "put"), iv=iv, S=S2_F, weights="unit", asof=ASOF)


@pytest.fixture(scope="module")
def merton_fit():
    q = quoteset(oc.design_set_a(), oc.merton_quotes(oc.MERTON_SET_A, oc.design_set_a()).iv)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        return fit_merton(q, x0=SET_A, n_starts=0)


@pytest.fixture(scope="module")
def sabr_fit():
    # density=False: the figure runs its own density_check on the model grid (cal_sabr_density_data); fit_smile's
    # check adds the quote strikes, and a quote at K = F next to the grid node F·exp(±1e-17) gives a spurious
    # negative second difference there (reported to the lead; vol/sabr.py is not this builder's file)
    return fit_smile(sabr_quotes(), beta=0.5, x0={"rho": -0.25, "nu": 0.45}, n_starts=0, density=False)


@pytest.fixture(scope="module")
def heston_qs():
    d = oc.design_heston(taus=(0.25, 1.0))
    return quoteset(d, oc.heston_quotes(oc.HESTON_TRUTH, d).iv, weights="unit"), d


@pytest.fixture(scope="module")
def heston_ident(heston_qs):
    return VC.cal_identifiability_data(heston_qs[0], HESTON_TRUTH, noise_sd=0.005)


@pytest.fixture(scope="module")
def bug15_qs():
    d1, dm = oc.design_bug15_single(), oc.design_set_a()
    return (quoteset(d1, oc.merton_quotes(oc.MERTON_SET_A, d1).iv, "unit"),
            quoteset(dm, oc.merton_quotes(oc.MERTON_SET_A, dm).iv, "vega"))


BOX_ASOF = orr.instant("2026-11-20T21:00")
BOX_PREM = BOX_ASOF + np.timedelta64(1, "D")
BOX_DAYS = (30, 91, 182, 365, 730)
BOX_ZEROS = (0.0430, 0.0440, 0.0445, 0.0435, 0.0410)
BOX_SPREAD, BOX_HALF, BOX_D = 0.0030, 0.0005, 25.0


@pytest.fixture(scope="module")
def box_inputs():
    quotes = []
    for days, z in zip(BOX_DAYS, BOX_ZEROS):
        tau = days / DAYS_PER_YEAR
        for side, r in (("bid", z + BOX_SPREAD + BOX_HALF), ("ask", z + BOX_SPREAD - BOX_HALF)):
            quotes.append(bx.BoxQuote(k1=100.0, k2=100.0 + BOX_D, side=side,
                                      package_price=orr.box_price(r, BOX_D, tau), source="complex_order_book",
                                      firmness="firm", timestamp=BOX_ASOF, premium_settlement=BOX_PREM,
                                      payoff_settlement=BOX_PREM + np.timedelta64(days, "D")))
    points = bx.box_rate_points(quotes, asof=BOX_ASOF)
    taus = np.array(BOX_DAYS) / DAYS_PER_YEAR
    curves = {"ois": DiscountCurve.from_zero_rates(taus, BOX_ZEROS),
              "tbill": DiscountCurve.from_zero_rates(taus, BOX_ZEROS, convention="simple_act360")}
    return points, curves


def _labels_ok(d) -> None:
    labels = d.measures.values() if hasattr(d, "measures") else [(d.measure,)]
    for labs in labels:
        for lab in labs:
            assert validate_measure(lab) == lab


# --------------------------------------------------------------------------------------------- #
# smile fit
# --------------------------------------------------------------------------------------------- #
def test_wiring_smile_quote_fields_equal_the_merton_fit_result(merton_fit):
    d = VC.cal_smile_fit_data(merton_fit)
    res = merton_fit.result
    assert_close(d.taus, res.slice_taus, rtol=1e-15)
    assert_close(d.F, res.slice_F, rtol=1e-15)
    for name in ("K", "k", "market_iv", "model_iv"):
        assert_close(getattr(d, name), getattr(res, name), rtol=1e-15, label=name)
    assert_close(d.iv_error, res.iv_error, atol=1e-15)
    assert_close(d.taus[d.slice_id], res.tau, rtol=1e-15)
    for j in range(d.taus.size):
        e = res.iv_error[np.isclose(res.tau, d.taus[j], rtol=1e-12)]
        assert_close(d.rmse_iv[j], math.sqrt(float(np.mean(e * e))), rtol=1e-12, atol=1e-18)
        assert_close(d.grid_iv[j], merton_fit.model_smile(d.grid_K[j], d.taus[j]), rtol=1e-12)
        assert_close(d.grid_K[j], d.F[j] * np.exp(d.grid_k[j]), rtol=1e-15)
    assert d.model_id == "merton" and d.scope == "joint" and d.fit_type == "MertonFit"
    assert d.grid_iv.shape == (3, 61)


def test_smile_against_the_oracle_merton_smile(merton_fit):
    """Noise-free Set A quotes from the oracle: market IVs are the oracle IVs; the fitted model smile on the grid
    equals the oracle Merton smile at the truth (the fit recovers it)."""
    d = VC.cal_smile_fit_data(merton_fit, n_grid=9)
    assert_close(d.market_iv, oc.merton_quotes(oc.MERTON_SET_A, oc.design_set_a()).iv, rtol=1e-15)
    for j, t in enumerate(d.taus):
        K = d.grid_K[j]
        F = float(d.F[j])
        design = oc.QuoteDesign(np.full(K.size, t), K)
        assert_close(design.F, F, rtol=1e-14)
        ref = oc.merton_quotes(oc.MERTON_SET_A, design).iv
        assert_close(d.grid_iv[j], ref, atol=1e-7, label=f"tau {t}")
    assert np.max(np.abs(d.iv_error)) <= 1e-8


def test_wiring_smile_per_slice_sabr_and_raw_results(sabr_fit):
    d = VC.cal_smile_fit_data(sabr_fit, n_grid=21)
    assert d.scope == "per_slice" and d.model_id == "sabr"
    assert_close(d.taus, S2_TAUS, rtol=1e-15)
    for j, child in enumerate(sabr_fit.result.results):
        sel = d.slice_id == j
        assert_close(d.K[sel], child.K, rtol=1e-15)
        assert_close(d.model_iv[sel], child.model_iv, rtol=1e-15)
        ref = np.array([float(osb.hagan_vol(k, S2_F, d.taus[j], **S2)) for k in d.grid_K[j]])
        assert_close(d.grid_iv[j], ref, atol=1e-9, label="oracle Hagan at the truth")
    for raw in (sabr_fit.result, sabr_fit.result.results[1]):
        r = VC.cal_smile_fit_data(raw, n_grid=21)
        assert r.fit_type == type(raw).__name__
    one = VC.cal_smile_fit_data(sabr_fit.result.results[1], n_grid=21)
    assert_close(one.grid_iv[0], d.grid_iv[1], rtol=1e-15)


def test_smile_labels_units_read_only(merton_fit):
    d = VC.cal_smile_fit_data(merton_fit)
    _labels_ok(d)
    assert d.measures["market_iv"] == ("traded",)
    assert d.measures["model_iv"] == ("Q-model:merton",) == d.measures["grid_iv"]
    assert d.measures["iv_error"] == ("Q-model:merton", "traded")
    for name in ("taus", "F", "slice_id", "K", "k", "market_iv", "model_iv", "iv_error", "rmse_iv", "grid_k",
                 "grid_K", "grid_iv"):
        assert name in d.units, name
        assert not getattr(d, name).flags.writeable, name
    for text in ("merton", "joint", "0.25 / 0.5 / 1", "27 quotes", "traded", "Q-model:merton"):
        assert text in d.caption, text


@pytest.mark.parametrize("bad", [object(), None, {"a": 1}])
def test_smile_rejects_non_fit_inputs(bad):
    with pytest.raises(ValueError, match="fit"):
        VC.cal_smile_fit_data(bad)


@pytest.mark.parametrize("bad", [1, 0, True, 2.0, "5"])
def test_smile_rejects_bad_n_grid(merton_fit, bad):
    with pytest.raises(ValueError, match="n_grid"):
        VC.cal_smile_fit_data(merton_fit, n_grid=bad)


# --------------------------------------------------------------------------------------------- #
# identifiability (HP-30)
# --------------------------------------------------------------------------------------------- #
def test_wiring_identifiability_equals_the_harness_reports(heston_qs, heston_ident):
    q = heston_qs[0]
    d = heston_ident
    spec = heston_model()
    names = d.param_names
    joint = identifiability(CalibrationProblem(quotes=q, model=spec), HESTON_TRUTH, noise_sd=0.005)
    assert_close(d.cond_joint, joint.cond_n, rtol=1e-12)
    assert_close(d.se_joint, [joint.se[n] for n in names], rtol=1e-12)
    for j in range(q.n_slices):
        qj = q.select([j])
        rf = identifiability(CalibrationProblem(quotes=qj, model=spec), HESTON_TRUTH, noise_sd=0.005)
        rx = identifiability(CalibrationProblem(quotes=qj, model=spec, fixed={"kappa": 1.5, "theta": 0.04}),
                             HESTON_TRUTH, noise_sd=0.005)
        assert_close(d.cond_slice_free[j], rf.cond_n, rtol=1e-12)
        assert_close(d.cond_slice_fixed[j], rx.cond_n, rtol=1e-12)
        assert_close(d.se_slice_free[j], [rf.se[n] for n in names], rtol=1e-12)
        assert_close(d.se_slice_fixed[j, 2:], [rx.se[n] for n in names[2:]], rtol=1e-12)
    assert np.all(np.isnan(d.se_slice_fixed[:, :2])) and np.all(np.isnan(d.rel_se_slice_fixed[:, :2]))
    assert_close(d.rel_se_joint, d.se_joint / np.abs(d.params), rtol=1e-15)
    assert_close(d.params, oc.HESTON_TRUTH, rtol=1e-15)


def test_identifiability_against_the_oracle_jacobian_and_sandwich(heston_qs, heston_ident):
    """Oracle CH5 Jacobian of the oracle Lewis IVs (unit weights): cond_n of J D⁻¹ and the MS-34 sandwich SEs
    under iid IV noise 0.005, joint design; HP-30 shape: one slice with five free parameters is weakly
    identified, κ and θ held make it well conditioned."""
    design = heston_qs[1]
    n = design.n
    w = np.full(n, 1.0 / n)
    lb, ub = oc.HESTON_LB, oc.HESTON_UB
    A = oc.jacobian_ch5(lambda x: oc.heston_quotes(tuple(x), design).iv, oc.HESTON_TRUTH, lb, ub)
    J = np.sqrt(w)[:, None] * A
    assert_close(heston_ident.cond_joint, oc.cond_n(J), rtol=1e-3)
    se = np.sqrt(np.diag(oc.sandwich_cov(A, w, 0.005**2)))
    assert_close(heston_ident.se_joint, se, rtol=1e-3)
    d = heston_ident
    assert d.cond_joint < COND_WARN
    assert np.all(d.cond_slice_free > COND_WARN)
    assert np.all(d.cond_slice_fixed < 10.0)
    assert_close(d.cond_warn, COND_WARN, rtol=1e-15)
    assert d.diagnostics["weakly_identified_slice_free"] == (True, True)
    assert d.diagnostics["weakly_identified_slice_fixed"] == (False, False)


def test_identifiability_labels_units_and_caption(heston_ident):
    d = heston_ident
    assert d.measure == "Q-model:heston"
    for name in ("params", "taus", "cond_joint", "cond_slice_free", "cond_slice_fixed", "se_joint", "se_slice_free",
                 "se_slice_fixed", "rel_se_joint", "rel_se_slice_free", "rel_se_slice_fixed", "cond_warn",
                 "noise_sd"):
        assert name in d.units, name
    for text in ("κ 1.5", "θ 0.04", "ξ 0.6", "ρ -0.7", "v0 0.03", "0.25 / 1", "0.005", "HP-30", "kappa, theta held"):
        assert text in d.caption, text
    assert not d.se_slice_free.flags.writeable


def test_identifiability_accepts_heston_params_and_refuses_p(heston_qs):
    from dlab.models.heston import HestonParams

    q = heston_qs[0].select([1])
    p = HestonParams(**HESTON_TRUTH)
    d = VC.cal_identifiability_data(q, p, noise_sd=0.01, fixed_per_slice=("kappa",))
    assert d.taus.size == 1 and np.isnan(d.se_slice_fixed[0, 0]) and np.isfinite(d.se_slice_fixed[0, 1])
    with pytest.raises(ValueError, match="params"):
        VC.cal_identifiability_data(q, p.to_p(0.5, provenance="test"), noise_sd=0.01)


@pytest.mark.parametrize("kw,name", [({"noise_sd": 0.0}, "noise_sd"), ({"noise_sd": math.inf}, "noise_sd"),
                                     ({"noise_space": "vol"}, "noise_space"),
                                     ({"fixed_per_slice": ("kappa", "beta")}, "fixed_per_slice"),
                                     ({"fixed_per_slice": ()}, "fixed_per_slice")])
def test_identifiability_input_policy(heston_qs, kw, name):
    with pytest.raises(ValueError, match=name):
        VC.cal_identifiability_data(heston_qs[0], HESTON_TRUTH, **kw)


def test_identifiability_rejects_bad_quotes_and_params(heston_qs):
    with pytest.raises(ValueError, match="quotes"):
        VC.cal_identifiability_data("quotes", HESTON_TRUTH)
    with pytest.raises(ValueError, match="params"):
        VC.cal_identifiability_data(heston_qs[0], {"kappa": 1.5})


# --------------------------------------------------------------------------------------------- #
# SABR density and deltas
# --------------------------------------------------------------------------------------------- #
def test_wiring_sabr_density_equals_density_check(sabr_fit):
    d = VC.cal_sabr_density_data(sabr_fit, span=5.0, n=201)
    assert d.K.shape == (2, 199) == d.density.shape
    for j, (child, prm) in enumerate(zip(sabr_fit.result.results, sabr_fit.params)):
        t = float(child.slice_taus[0])
        dc = sabr.density_check(S2_F, t, 0.0, prm.alpha, prm.beta, prm.rho, prm.nu, span=5.0, n=201, warn=False)
        assert_close(d.K[j], dc.K, rtol=1e-15)
        assert_close(d.density[j], dc.density, rtol=1e-12)
        assert_close([d.min_density[j], d.mass[j]], [dc.min_density, dc.mass], rtol=1e-12)
        assert bool(d.passed[j]) is dc.passed is True
        assert_close([d.alpha[j], d.rho[j], d.nu[j]], [prm.alpha, prm.rho, prm.nu], rtol=1e-15)
    assert_close(d.smile.grid_iv, VC.cal_smile_fit_data(sabr_fit).grid_iv, rtol=1e-15)


def test_sabr_density_against_the_oracle(sabr_fit):
    """Noise-free S2 quotes: the fit recovers (α, ρ, ν); the density equals the oracle's Breeden-Litzenberger
    density of the Hagan smile at the truth (a different finite-difference rule: 1e-3 of the peak)."""
    d = VC.cal_sabr_density_data(sabr_fit)
    assert_close(d.alpha, S2["alpha"], atol=1e-9)
    assert_close(d.rho, S2["rho"], atol=1e-7)
    assert_close(d.nu, S2["nu"], atol=1e-7)
    for j, t in enumerate(d.taus):
        ref = osb.bl_density(d.K[j], S2_F, t, **S2)
        assert_close(d.density[j], ref, atol=1e-3 * float(np.max(ref)))
    assert np.all(d.passed)
    assert_close(d.mass, 1.0, atol=1e-2)
    assert d.measure == "Q-model:sabr"
    for text in ("β 0.5", "'atm'", "1 / 2", "±6", "401"):
        assert text in d.caption, text


@pytest.mark.parametrize("kw,name", [({"span": 0.0}, "span"), ({"span": math.nan}, "span"), ({"n": 2}, "n"),
                                     ({"n": 10.0}, "n")])
def test_sabr_density_input_policy(sabr_fit, kw, name):
    with pytest.raises(ValueError, match=name):
        VC.cal_sabr_density_data(sabr_fit, **kw)


def test_sabr_density_needs_a_sabr_fit(merton_fit):
    with pytest.raises(ValueError, match="fit"):
        VC.cal_sabr_density_data(merton_fit)


def test_wiring_sabr_deltas_equal_sabr_price_per_convention():
    d = VC.cal_sabr_deltas_data()
    assert d.conventions == sabr.DELTA_CONVENTIONS and d.deltas.shape == (4, 101)
    assert_close(d.K, 0.05 * np.linspace(0.6, 1.6, 101), rtol=1e-15)
    for c, name in enumerate(d.conventions):
        ref = sabr.price(0.05, d.K, 2.0, 0.0, 0.03, 0.5, -0.3, 0.4, "call", greeks=True, delta_convention=name)
        assert_close(d.deltas[c], ref.greeks.delta, rtol=1e-12, atol=1e-15, label=name)
    assert_close(d.sigma_b, [float(osb.hagan_vol(k, 0.05, 2.0, **S2)) for k in d.K], rtol=1e-12)


@pytest.mark.parametrize("right", ["call", "put"])
def test_sabr_deltas_against_the_oracle_fd(right):
    """SB-G7 cells (S1 and S2) against the oracle's real central differences (rtol 1e-7); call − put = e^{−rT}."""
    for F, T, r, prm, Ks in ((0.05, 2.0, 0.0, S2, (0.04, 0.05, 0.06)),
                             (100.0, 1.0, 0.03, {"alpha": 0.2, "beta": 1.0, "rho": -0.5, "nu": 0.5}, (80.0, 100.0,
                                                                                                      120.0))):
        d = VC.cal_sabr_deltas_data(F=F, T=T, r=r, K=Ks, right=right, **prm)
        for i, K in enumerate(Ks):
            ref = osb.sabr_greeks_fd(F, K, T, r, prm["alpha"], prm["beta"], prm["rho"], prm["nu"], right)
            want = [ref[f"delta_{c}"] for c in d.conventions]
            assert_close(d.deltas[:, i], want, rtol=1e-7, label=f"{F} {K} {right}")
        if right == "put":
            call = VC.cal_sabr_deltas_data(F=F, T=T, r=r, K=Ks, right="call", **prm)
            assert_close(call.deltas - d.deltas, math.exp(-r * T), atol=1e-12)


def test_sabr_deltas_caption_labels_and_input_policy():
    d = VC.cal_sabr_deltas_data(F=100.0, T=1.0, r=0.03, alpha=0.2, beta=1.0, rho=-0.5, nu=0.5)
    for text in ("F 100", "T 1", "r 0.03", "α 0.2", "β 1", "ρ -0.5", "ν 0.5", "Q-model:sabr", "101 points"):
        assert text in d.caption, text
    assert d.measure == "Q-model:sabr"
    for name in ("K", "deltas", "sigma_b", "F", "T", "r", "alpha", "beta", "rho", "nu"):
        assert name in d.units
    for kw, name in (({"F": 0.0}, "F"), ({"T": -1.0}, "T"), ({"alpha": math.inf}, "alpha"), ({"rho": None}, "rho"),
                     ({"K": (0.06, 0.05)}, "K"), ({"K": (-0.01, 0.05)}, "K"), ({"right": "straddle"}, "right")):
        with pytest.raises(ValueError, match=name):
            VC.cal_sabr_deltas_data(**kw)


# --------------------------------------------------------------------------------------------- #
# bug #15 (FT-G5)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def bug15(bug15_qs):
    return VC.cal_bug15_data(*bug15_qs, SET_A)


def test_bug15_equals_the_oracle_sandwich(bug15):
    ref = oc.bug15_sandwich()
    keys = {"single_price_unit": ("single", "price_unit"), "single_iv_vega": ("single", "iv_vega"),
            "multi_iv_vega": ("multi", "iv_vega")}
    for i, est in enumerate(bug15.estimators):
        for j, kind in enumerate(bug15.noise_kinds):
            assert_close(bug15.se[i, j], ref[keys[est] + (kind,)], rtol=1e-2, label=f"{est} {kind}")
    assert np.all(bug15.ratio_sigma >= 2.0)
    assert_close(bug15.noise_sd, [0.05 / math.sqrt(12.0), 0.01], rtol=1e-15)
    assert bug15.n_single == 10 and bug15.n_multi == 27


def test_wiring_bug15_equals_identifiability(bug15, bug15_qs):
    single, multi = bug15_qs
    spec = merton_model()
    prob = CalibrationProblem(quotes=single, model=spec, space="price")
    rep = identifiability(prob, SET_A, noise_sd=0.05 / math.sqrt(12.0), noise_space="price")
    assert_close(bug15.se[0, 0], [rep.se[n] for n in MERTON_NAMES], rtol=1e-12)
    prob = CalibrationProblem(quotes=multi, model=spec, space="iv")
    rep = identifiability(prob, SET_A, noise_sd=0.01, noise_space="iv")
    assert_close(bug15.se[2, 1], [rep.se[n] for n in MERTON_NAMES], rtol=1e-12)
    assert_close(bug15.se_sigma, bug15.se[:, :, 0], rtol=1e-15)
    assert bug15.measure == "Q-model:merton"
    for text in ("σ 0.15", "λ 0.5", "μ_J -0.1", "δ 0.15", "tick 0.05", "0.01", "MS-34"):
        assert text in bug15.caption, text


def test_bug15_input_policy(bug15_qs):
    single, multi = bug15_qs
    with pytest.raises(ValueError, match="single"):
        VC.cal_bug15_data(None, multi, SET_A)
    with pytest.raises(ValueError, match="multi"):
        VC.cal_bug15_data(single, [1, 2], SET_A)
    with pytest.raises(ValueError, match="params"):
        VC.cal_bug15_data(single, multi, {"sigma": 0.15})
    with pytest.raises(ValueError, match="tick"):
        VC.cal_bug15_data(single, multi, SET_A, tick=0.0)
    with pytest.raises(ValueError, match="iv_noise"):
        VC.cal_bug15_data(single, multi, SET_A, iv_noise=-0.01)


# --------------------------------------------------------------------------------------------- #
# box curve (BX8, HP-10)
# --------------------------------------------------------------------------------------------- #
def test_box_curve_against_the_oracle(box_inputs):
    points, curves = box_inputs
    d = VC.cal_box_curve_data(points, curves, n_grid=41)
    taus = np.array(BOX_DAYS) / DAYS_PER_YEAR
    z = np.array(BOX_ZEROS)
    assert_close(d.tau, taus, rtol=1e-15)
    assert_close(d.rate_bid, z + BOX_SPREAD + BOX_HALF, rtol=1e-12)
    assert_close(d.rate_ask, z + BOX_SPREAD - BOX_HALF, rtol=1e-12)
    for side in ("bid", "mid", "ask"):
        rates = getattr(d, f"rate_{side}")
        ref = orr.LogLinearCurve(taus, np.exp(-rates * taus))
        assert_close(getattr(d, f"curve_{side}"), ref.zero(d.grid_tau), rtol=1e-12, label=side)
    ois = orr.LogLinearCurve.from_zero_rates(taus, z)
    tbill = orr.LogLinearCurve.from_zero_rates(taus, z, convention="simple_act360")
    assert d.ref_names == ("ois", "tbill")
    assert_close(d.ref_zero, [ois.zero(d.grid_tau), tbill.zero(d.grid_tau)], rtol=1e-12)
    assert_close(d.delta_mid[0], d.rate_mid - ois.zero(taus), atol=1e-14)
    assert_close(d.delta_mid[1], d.rate_mid - tbill.zero(taus), atol=1e-14)
    assert_close(d.delta_bid[0], BOX_SPREAD + BOX_HALF, rtol=1e-9)
    assert_close(d.grid_tau, np.linspace(0.5 * taus[0], taus[-1], 41), rtol=1e-15)


def test_wiring_box_curve_equals_box_curves_and_theo_deviation(box_inputs):
    points, curves = box_inputs
    d = VC.cal_box_curve_data(points, curves, curve_measures={"tbill": "Q-model-free"})
    bc = bx.box_curves(points)
    dev = bx.theo_deviation(points, curves, curve_measures={"tbill": "Q-model-free"})
    assert_close(d.curve_mid, bc.mid.zero(d.grid_tau), rtol=1e-15)
    for s in ("bid", "mid", "ask"):
        assert_close(getattr(d, f"delta_{s}"), getattr(dev, f"delta_{s}"), rtol=1e-15, atol=1e-18)
        assert_close(getattr(d, f"rate_{s}"), getattr(dev, f"rate_{s}"), rtol=1e-15)
    assert d.measures["rate_mid"] == ("traded",) and d.measures["curve_mid"] == ("Q-model-free",)
    assert d.measures["delta_mid"] == tuple(dev.measures["delta_mid"])
    assert set(d.measures["ref_zero"]) == {"traded", "Q-model-free"}
    _labels_ok(d)
    for name in ("tau", "rate_bid", "rate_mid", "rate_ask", "grid_tau", "curve_bid", "curve_mid", "curve_ask",
                 "ref_zero", "delta_bid", "delta_mid", "delta_ask"):
        assert name in d.units and not getattr(d, name).flags.writeable
    for text in ("5 tenors", "ois, tbill", "HP-10", "traded", "Q-model-free"):
        assert text in d.caption, text


def test_box_curve_input_policy(box_inputs):
    points, curves = box_inputs
    with pytest.raises(ValueError, match="points"):
        VC.cal_box_curve_data((), curves)
    with pytest.raises(ValueError, match="n_grid"):
        VC.cal_box_curve_data(points, curves, n_grid=1)
    with pytest.raises(ValueError, match="curves"):
        VC.cal_box_curve_data(points, {})


# --------------------------------------------------------------------------------------------- #
# module rules
# --------------------------------------------------------------------------------------------- #
def test_every_data_type_is_frozen_and_eq_false():
    import dataclasses

    for name in ("CalSmileFitData", "CalIdentifiabilityData", "CalSabrDensityData", "CalSabrDeltasData",
                 "CalBug15Data", "CalBoxCurveData"):
        cls = getattr(VC, name)
        params = cls.__dataclass_params__
        assert params.frozen and not params.eq, name
        assert dataclasses.is_dataclass(cls)
    assert all(n.startswith(("cal_", "Cal", "plot_cal_")) for n in VC.__all__)


def test_import_and_data_build_load_no_matplotlib(tmp_path):
    code = textwrap.dedent("""
        import sys
        import dlab.viz.calibration as VC
        d = VC.cal_sabr_deltas_data()
        bad = [m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas")]
        assert not bad, bad
        print("OK")
    """)
    env = dict(os.environ)
    src = str(pathlib.Path(__file__).resolve().parents[3])          # the directory holding the dlab package
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(tmp_path),
                         timeout=300, env=env)
    assert res.returncode == 0 and res.stdout.strip().endswith("OK"), res.stderr[-2000:]
