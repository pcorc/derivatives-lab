"""SABR smile fits through the calibration harness (contract SB1, SB9, §6.1, §6.2 SB-G12 … SB-G14; gate G5).

``dlab.calibration.sabr``: ``sabr_model`` (a ``ModelSpec`` with ``iv_slice``: Hagan vols, no inversion; ``"atm"``
mode frees (ρ, ν) and solves α from σ_ATM inside the residual; ``"free"`` mode frees (α, ρ, ν)), ``fit_smile``
(per expiry always) and ``SABRFit``. Noise-free quotes come from the oracle Hagan formula; the reference fits,
standard errors and ATM interpolation are the oracle's (``_p7_oracle.sabr.fit_atm_mode`` / ``fit_free_mode`` /
``atm_iv_from_quotes``), computed in the test. Noisy quotes use the oracle's SB-G14 design.

Sources: Phase 7 contract §0.3 SB1, SB5, SB9, SB10, CH2, CH4, CH5, CH9, CH10, §0.5 (labels, records), §6.1, §6.2
SB-G12 … SB-G14; spec SPEC_DERIVATIVES_LAB §3.9 (β and ρ never co-fitted), §6.8; ERRATA MS-09, MS-33, MS-35.
"""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from dlab.calibration import sabr as cs
from dlab.calibration.least_squares import (CalibrationProblem, IdentifiabilityWarning, ModelSpec, QuoteSet,
                                            SliceFits, calibrate)
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

F2, T2, _R2, A2, B2, RHO2, NU2 = O.S2
ASOF = np.datetime64("2026-11-20T21:00:00", "us")


def _quotes(K, vols, F, T, *, weights="unit", DF=1.0, asof=ASOF):
    K = np.asarray(K, float)
    right = np.where(K < F, "put", "call")
    return QuoteSet.from_arrays(tau=np.full(K.size, T), K=K, F=np.full(K.size, F), DF=np.full(K.size, DF),
                                right=right, iv=np.asarray(vols, float), S=F, weights=weights, asof=asof)


def _ms09(mult=O.SB_G12_K_OVER_F, **kw):
    K = F2 * np.array(mult)
    return K, _quotes(K, O.hagan_vol(K, F2, T2, A2, B2, RHO2, NU2), F2, T2, **kw)


def _quiet(fn, *a, **kw):
    """Run a fit with IdentifiabilityWarning silenced (asserted separately where it matters)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", IdentifiabilityWarning)
        return fn(*a, **kw)


# ------------------------------------------------------------------------------------------------ SB-G12
@pytest.mark.replication
@pytest.mark.parametrize("x0", [(0.0, 0.5), (0.5, 1.5), (-0.9, 0.05)])
def test_sb_g12_atm_mode_round_trip(x0):
    """Exact replication: the MS-09 smile on 11 strikes is recovered from every (ρ, ν) start."""
    _, q = _ms09()
    fit = _quiet(cs.fit_smile, q, beta=B2, x0={"rho": x0[0], "nu": x0[1]}, n_starts=0)
    p = fit.params[0]
    assert isinstance(p, sabr.SABRParams) and p.beta == B2
    assert_close([p.alpha, p.rho, p.nu], [A2, RHO2, NU2], atol=1e-10, label=f"atm start {x0}")
    assert np.max(np.abs(fit.result.results[0].iv_error)) <= 1e-12
    assert fit.mode == "atm" and fit.beta == B2 and fit.measure == "Q-model:sabr"
    assert fit.diagnostics["sigma_atm_source"] == "quotes"
    assert_close(fit.diagnostics["sigma_atm"][0][1], O.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2), rtol=1e-14,
                 label="sigma_atm from the K = f node")


@pytest.mark.replication
def test_sb_g12_free_mode_round_trip():
    _, q = _ms09()
    fit = _quiet(cs.fit_smile, q, beta=B2, mode="free", x0={"alpha": 0.02, "rho": 0.0, "nu": 0.5}, n_starts=0)
    p = fit.params[0]
    assert_close([p.alpha, p.rho, p.nu], [A2, RHO2, NU2], atol=1e-10, label="free mode")
    assert fit.result.results[0].free == ("alpha", "rho", "nu")


@pytest.mark.replication
def test_sb_g12_equity_beta_one_given_as_int():
    Fe, Te, ae, rhoe, nue = 100.0, 0.5, 0.2, -0.6, 0.8
    K = Fe * np.array(O.SB_G12_EQUITY_K_OVER_F)
    q = _quotes(K, O.hagan_vol(K, Fe, Te, ae, 1.0, rhoe, nue), Fe, Te)
    fit = _quiet(cs.fit_smile, q, beta=1, x0={"rho": 0.0, "nu": 0.3}, n_starts=0)
    p = fit.params[0]
    assert type(fit.beta) is float and fit.beta == 1.0
    assert_close([p.alpha, p.rho, p.nu], [ae, rhoe, nue], atol=1e-10, label="equity beta 1")


def test_default_multistart_recovers_the_smile():
    """Default path: model seed + 5 LHS starts (CH4), vega weights, density check after the fit."""
    K = F2 * np.array(O.SB_G12_K_OVER_F)
    q = _quotes(K, O.hagan_vol(K, F2, T2, A2, B2, RHO2, NU2), F2, T2, weights="vega")
    fit = _quiet(cs.fit_smile, q, beta=B2)
    p = fit.params[0]
    assert_close([p.alpha, p.rho, p.nu], [A2, RHO2, NU2], atol=1e-8, label="default fit")
    kinds = [s.kind for s in fit.result.results[0].starts]
    assert kinds == ["seed"] + ["lhs"] * 5
    dc = fit.density[0]
    assert isinstance(dc, sabr.DensityCheck) and dc.passed and np.all(np.isin(K, dc.K))


# ------------------------------------------------------------------------------------------------ beta / sigma_atm
@pytest.mark.parametrize("beta", [None, True, False, "0.5", "free", 1.5, -0.1, math.nan, math.inf, [0.5]])
def test_invalid_beta_raises_naming_beta(beta):
    _, q = _ms09()
    with pytest.raises(ValueError, match="beta"):
        cs.fit_smile(q, beta=beta)
    with pytest.raises(ValueError, match="beta"):
        cs.sabr_model(beta=beta, sigma_atm=0.1)


def test_missing_beta_raises():
    _, q = _ms09()
    with pytest.raises(TypeError, match="beta"):
        cs.fit_smile(q)                                       # keyword-only, required
    with pytest.raises(TypeError, match="beta"):
        sabr.fit_smile(q)


def test_sabr_model_needs_sigma_atm():
    with pytest.raises(ValueError, match="sigma_atm"):
        cs.sabr_model(beta=0.5)
    with pytest.raises(ValueError, match="sigma_atm"):
        cs.sabr_model(beta=0.5, mode="free")
    for bad in (0.0, -0.1, math.nan, math.inf, {1.0: -0.2}, {1.0: math.nan}, {-1.0: 0.2}, "0.2", True):
        with pytest.raises(ValueError, match="sigma_atm"):
            cs.sabr_model(beta=0.5, sigma_atm=bad)


@pytest.mark.parametrize("kw, name", [({"mode": "joint"}, "mode"), ({"nu_max": 6.0}, "nu_max"),
                                      ({"nu_max": 0.0}, "nu_max"), ({"nu_max": math.nan}, "nu_max")])
def test_sabr_model_argument_checks(kw, name):
    with pytest.raises(ValueError, match=name):
        cs.sabr_model(beta=0.5, sigma_atm=0.1, **kw)


def test_sabr_model_spec_shape():
    m = cs.sabr_model(beta=0.5, sigma_atm={2.0: 0.137})
    assert isinstance(m, ModelSpec) and m.model_id == "sabr" and m.param_names == ("rho", "nu")
    assert m.bounds["rho"] == (-0.999, 0.999) and m.bounds["nu"] == (0.0, sabr.NU_MAX)
    assert m.iv_slice is not None and m.price_slice is None
    mf = cs.sabr_model(beta=1, mode="free", sigma_atm={0.5: 0.2, 1.0: 0.25}, nu_max=2.0)
    assert mf.param_names == ("alpha", "rho", "nu") and mf.bounds["nu"] == (0.0, 2.0)
    assert_close(mf.bounds["alpha"], (1e-3 * 0.2, 10.0 * 0.25), rtol=1e-15, label="beta 1 alpha box")
    assert cs.FIT_MODES == ("atm", "free")


def test_wiring_iv_slice_is_the_hagan_vol_at_alpha_from_atm():
    """Wiring: the atm-mode ``iv_slice`` = ``hagan_vol`` at ``alpha_from_atm(σ_ATM)`` (oracle checks elsewhere)."""
    s_atm = O.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2)
    m = cs.sabr_model(beta=B2, sigma_atm={T2: s_atm})
    K = F2 * np.array([0.7, 1.0, 1.3])
    got = m.iv_slice({"rho": RHO2, "nu": NU2}, tau=T2, K=K, F=F2, DF=1.0, S=F2)
    assert_close(got, O.hagan_vol(K, F2, T2, A2, B2, RHO2, NU2), rtol=1e-12, label="iv_slice")
    with pytest.raises(ValueError, match="sigma_atm"):
        m.iv_slice({"rho": RHO2, "nu": NU2}, tau=1.0, K=K, F=F2, DF=1.0, S=F2)


def test_unreachable_sigma_atm_is_penalized_not_raised():
    """σ_ATM above the branch maximum (SB5): α NaN inside the residual → CH2 penalty, counted."""
    m = cs.sabr_model(beta=0.5, sigma_atm={10.0: 0.16})
    vols = m.iv_slice({"rho": -0.9, "nu": 1.0}, tau=10.0, K=np.array([0.04, 0.05]), F=0.05, DF=1.0, S=0.05)
    assert np.all(np.isnan(vols))


def test_sigma_atm_from_quotes_interpolates_linearly_in_k():
    K = F2 * np.array([0.8, 0.95, 1.07, 1.25])
    vols = O.hagan_vol(K, F2, T2, A2, B2, RHO2, NU2)
    q = _quotes(K, vols, F2, T2)
    fit = _quiet(cs.fit_smile, q, beta=B2, x0={"rho": RHO2, "nu": NU2}, n_starts=0, density=False)
    assert_close(fit.diagnostics["sigma_atm"][0][1], O.atm_iv_from_quotes(K, vols, F2), rtol=1e-14,
                 label="ATM interpolation")
    assert fit.density == (None,)


def test_sigma_atm_not_bracketed_raises():
    K = F2 * np.array([1.05, 1.1, 1.2, 1.3])
    q = _quotes(K, O.hagan_vol(K, F2, T2, A2, B2, RHO2, NU2), F2, T2)
    with pytest.raises(ValueError, match="sigma_atm"):
        cs.fit_smile(q, beta=B2)


def test_given_sigma_atm_float_and_mapping():
    _, q = _ms09()
    s_atm = O.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2)
    f1 = _quiet(cs.fit_smile, q, beta=B2, sigma_atm=s_atm, x0={"rho": 0.0, "nu": 0.5}, n_starts=0)
    f2 = _quiet(cs.fit_smile, q, beta=B2, sigma_atm={T2: s_atm}, x0={"rho": 0.0, "nu": 0.5}, n_starts=0)
    assert f1.diagnostics["sigma_atm_source"] == "given"
    assert_close(f1.params[0].rho, f2.params[0].rho, rtol=1e-15, label="float = mapping")
    with pytest.raises(ValueError, match="sigma_atm"):
        cs.fit_smile(q, beta=B2, sigma_atm={1.0: s_atm})


# ------------------------------------------------------------------------------------------------ SB-G13
@pytest.mark.replication
@pytest.mark.parametrize("beta_fit", [0.0, 1.0])
def test_sb_g13_beta_is_not_identified_on_a_narrow_grid(beta_fit):
    """β .5 truth on 5 strikes; fits at β 0 / 1 with σ_ATM held: different (ρ, ν), max |ΔIV| ≤ 3 bp."""
    K = F2 * np.array(O.SB_G13_K_OVER_F)
    vols = O.hagan_vol(K, F2, T2, A2, B2, RHO2, NU2)
    s_atm = O.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2)
    q = _quotes(K, vols, F2, T2)
    fit = _quiet(cs.fit_smile, q, beta=beta_fit, sigma_atm=s_atm, x0={"rho": 0.0, "nu": 0.5}, n_starts=0,
                 density=False)
    ref = O.fit_atm_mode(K, vols, F2, T2, beta_fit, s_atm, weights="unit", x0=(0.0, 0.5))
    p = fit.params[0]
    assert_close([p.rho, p.nu], [ref["rho"], ref["nu"]], atol=1e-3, label=f"beta {beta_fit}")
    err = np.max(np.abs(fit.result.results[0].iv_error))
    assert_close(err, ref["max_abs_div"], rtol=1e-2, label="max |dIV|")
    assert err <= 3e-4                                         # 3 bp


@pytest.mark.replication
@pytest.mark.parametrize("beta_fit", [0.0, 1.0])
def test_sb_g13_wide_grid_reveals_beta(beta_fit):
    K = F2 * np.array(O.SB_G12_K_OVER_F)
    vols = O.hagan_vol(K, F2, T2, A2, B2, RHO2, NU2)
    s_atm = O.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2)
    fit = _quiet(cs.fit_smile, _quotes(K, vols, F2, T2), beta=beta_fit, sigma_atm=s_atm,
                 x0={"rho": 0.0, "nu": 0.5}, n_starts=0, density=False)
    assert np.max(np.abs(fit.result.results[0].iv_error)) >= 3e-3      # >= 30 bp


# ------------------------------------------------------------------------------------------------ SB-G14
@pytest.mark.replication
@pytest.mark.parametrize("weights, se, key", [("unit", "classical", "classical"), ("vega", "auto", "hc1")])
def test_sb_g14_standard_errors(weights, se, key):
    K, noisy = O.sb_g14_noisy_smile()
    q = _quotes(K, noisy, F2, T2, weights=weights)
    fit = _quiet(cs.fit_smile, q, beta=B2, mode="free", x0={"alpha": A2, "rho": RHO2, "nu": NU2}, n_starts=0,
                 se=se)
    ref = O.fit_free_mode(K, noisy, F2, T2, B2, weights=weights, x0=(A2, RHO2, NU2))
    r = fit.result.results[0]
    assert r.se_kind == ("classical" if key == "classical" else "sandwich")
    got = np.array([r.se[n] for n in ("alpha", "rho", "nu")])
    assert_close(got, ref["se"][f"se_{key}"], rtol=5e-2, label=f"SE {weights}")
    assert_close(r.corr[0, 2], ref["se"][f"corr_{key}"][0, 2], atol=2e-2, label="corr(alpha, nu)")
    p = fit.params[0]
    assert_close([p.alpha, p.rho, p.nu], [ref["alpha"], ref["rho"], ref["nu"]], rtol=1e-6, atol=1e-9,
                 label="estimate")


# ------------------------------------------------------------------------------------------------ result type
def test_sabr_fit_result_type_smile_forward_and_record():
    _, q = _ms09()
    fit = _quiet(cs.fit_smile, q, beta=B2, x0={"rho": 0.0, "nu": 0.5}, n_starts=0)
    assert isinstance(fit, cs.SABRFit) and isinstance(fit.result, SliceFits)
    assert fit.forward(T2) == F2
    K = np.array([0.04, 0.05, 0.06])
    assert_close(fit.model_smile(K, T2), O.hagan_vol(K, F2, T2, A2, B2, RHO2, NU2), rtol=1e-9, label="smile")
    iv, info = fit.model_smile(0.045, T2, return_info=True)
    assert type(iv) is float and info["measure"] == "Q-model:sabr"
    rec = fit.to_record()
    text = json.dumps(rec)                                   # plain JSON data
    back = json.loads(text)
    assert back["record_type"] == "SABRFit" and back["measure"] == "Q-model:sabr"
    assert back["beta"] == B2 and back["mode"] == "atm"
    assert_close(back["params"][0]["alpha"], A2, atol=1e-10, label="record alpha")
    rebuilt = SliceFits.from_record(back["result"], model=fit.result.model)
    assert_close(rebuilt.model_smile(K, T2), fit.model_smile(K, T2), rtol=1e-15, label="rebuilt smile")
    with pytest.raises(AttributeError):
        fit.beta = 0.0


def test_multi_slice_fit_is_per_expiry():
    taus = (0.5, 2.0)
    Ks, Ts, vs, Fs = [], [], [], []
    for t, F in zip(taus, (0.045, 0.05)):
        K = F * np.array(O.SB_G12_K_OVER_F)
        Ks.append(K), Ts.append(np.full(K.size, t)), Fs.append(np.full(K.size, F))
        vs.append(O.hagan_vol(K, F, t, A2, B2, RHO2, NU2))
    K, T, F, v = (np.concatenate(x) for x in (Ks, Ts, Fs, vs))
    q = QuoteSet.from_arrays(tau=T, K=K, F=F, DF=np.ones(K.size), right=np.where(K < F, "put", "call"), iv=v,
                             S=0.05, weights="unit", asof=ASOF)
    fit = _quiet(cs.fit_smile, q, beta=B2, x0={"rho": 0.0, "nu": 0.5}, n_starts=0)
    assert len(fit.params) == 2 and len(fit.density) == 2
    for p in fit.params:
        assert_close([p.alpha, p.rho, p.nu], [A2, RHO2, NU2], atol=1e-9, label="slice")
    assert [t for t, _ in fit.diagnostics["sigma_atm"]] == list(taus)
    assert fit.forward(0.5) == 0.045
    with pytest.raises(ValueError, match="sigma_atm"):
        cs.fit_smile(q, beta=B2, sigma_atm=0.137)             # one float for several slices


def test_scope_joint_raises_naming_scope():
    _, q = _ms09()
    with pytest.raises(ValueError, match="scope"):
        sabr.fit_smile(q, beta=B2, scope="joint")
    with pytest.raises(TypeError):
        cs.fit_smile(q, beta=B2, scope="per_slice")           # the calibration entry point has no scope


def test_wiring_vol_delegate_equals_calibration_fit():
    _, q = _ms09()
    a = _quiet(sabr.fit_smile, q, beta=B2, x0={"rho": 0.0, "nu": 0.5}, n_starts=0, density=False)
    b = _quiet(cs.fit_smile, q, beta=B2, x0={"rho": 0.0, "nu": 0.5}, n_starts=0, density=False)
    assert_close(a.result.params_table, b.result.params_table, rtol=1e-15, label="delegate")


def test_density_warning_after_a_fit_on_the_negative_density_set():
    f, T, a, b, rho, nu = 0.0325, 10.0, 0.0873, 0.7, -0.48, 0.47
    K = f * np.array([0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0])
    q = _quotes(K, O.hagan_vol(K, f, T, a, b, rho, nu), f, T)
    with pytest.warns(sabr.SABRDensityWarning):
        fit = _quiet(cs.fit_smile, q, beta=b, x0={"rho": rho, "nu": nu}, n_starts=0)
    assert fit.density[0].passed is False
    assert any("negative_density" in w for w in fit.warnings)


def test_warm_start_from_a_sabr_fit_and_look_ahead():
    _, q = _ms09()
    prior = _quiet(cs.fit_smile, q, beta=B2, x0={"rho": 0.0, "nu": 0.5}, n_starts=0, density=False)
    fit = _quiet(cs.fit_smile, q, beta=B2, warm_start=prior, n_starts=0, density=False)
    assert fit.result.results[0].starts[0].kind == "warm"
    assert_close(fit.params[0].nu, NU2, atol=1e-10, label="warm")
    _, early = _ms09(asof=ASOF - np.timedelta64(1, "D"))
    with pytest.raises(ValueError, match="warm_start"):
        cs.fit_smile(early, beta=B2, warm_start=prior)


def test_x0_accepts_sabr_params_and_checks_beta():
    _, q = _ms09()
    p0 = sabr.SABRParams(alpha=0.02, beta=B2, rho=0.0, nu=0.5)
    fit = _quiet(cs.fit_smile, q, beta=B2, x0=p0, n_starts=0, density=False)
    assert_close(fit.params[0].rho, RHO2, atol=1e-10, label="x0 SABRParams")
    with pytest.raises(ValueError, match="x0"):
        cs.fit_smile(q, beta=B2, x0=sabr.SABRParams(alpha=0.02, beta=1.0, rho=0.0, nu=0.5))


def test_invalid_quotes_mode_and_bounds():
    _, q = _ms09()
    with pytest.raises(ValueError, match="quotes"):
        cs.fit_smile({"K": [1.0]}, beta=B2)
    with pytest.raises(ValueError, match="mode"):
        cs.fit_smile(q, beta=B2, mode="joint")
    with pytest.raises(ValueError, match="bounds"):
        cs.fit_smile(q, beta=B2, bounds={"beta": (0.0, 1.0)})
    with pytest.raises(ValueError, match="density"):
        cs.fit_smile(q, beta=B2, density="yes")


def test_wiring_problem_through_the_harness():
    """Wiring: ``sabr_model`` in a ``CalibrationProblem`` fitted by ``calibrate`` directly."""
    _, q = _ms09()
    s_atm = O.hagan_atm_vol(F2, T2, A2, B2, RHO2, NU2)
    prob = CalibrationProblem(quotes=q, model=cs.sabr_model(beta=B2, sigma_atm=s_atm))
    res = _quiet(calibrate, prob, x0={"rho": 0.0, "nu": 0.5}, n_starts=0)
    assert_close(res.params_table[0], [RHO2, NU2], atol=1e-10, label="harness")
